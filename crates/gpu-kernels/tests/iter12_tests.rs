// Iteration-12 Step 1B unit tests (< 64 MB VRAM) & microbenches (< 260 MB VRAM while :8080 is live).
// Covers:
// 1. S8_K_W32 pipelined WMMA: b16n64_pipe (26), b32n64_pipe (27), b16n16_pipe (28) parity (1T/2T).
// 2. Deterministic RDNA4 BF16x2 WMMA (b16n16_kw4=6, b16n16_kw8=7) parity vs FP32 ref + determinism.
// 3. Unified single-launch MoE W32 w1_all + w2_all (mode=6) vs split mode=2 parity (S2_K/S3_K, 1T/2T).
// 4. Sum-GPU-y_pairs-before-cpu_wait (k_reduce_moe_pairs_wait_cpu_rmsnorm_q8{,_multi}) parity & timeout.
// 5. GpuSuffixIndex 1-gram identifier recency (tok >= 1024) + 2-gram grafting & strong_suf (3,3) at N=6,8,12.
// 6. Ignored bench: cold-GDDR6 (>= 192 MiB ring) S8_K_W32 2T, BF16x2 512x3072, MoE mode=6 vs mode=2.

use gpu_kernels::*;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let exp = ((u >> 23) & 0xFF) as i32;
    let mant = u & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - e + 13);
        return sign | (m as u16);
    }
    let rounded = (mant + 0x1000) >> 13;
    if rounded >= 0x400 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (rounded as u16)
}

fn make_synthetic_sk_matrix(fmt: WeightFmt, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nsb = cols / 256;
    let sb_bytes = fmt.sk_superblock_bytes();
    let mut out = vec![0u8; rows * nsb * sb_bytes];
    for r in 0..rows {
        for sb in 0..nsb {
            let off = (r * nsb + sb) * sb_bytes;
            let d = f32_to_f16_bits(rng.next_f32(0.01, 0.08));
            out[off] = (d & 0xFF) as u8;
            out[off + 1] = (d >> 8) as u8;
            for g in 0..4 {
                out[off + 2 + g] = ((rng.next_u64() % 200) + 32) as u8;
            }
            for i in 6..sb_bytes {
                out[off + i] = (rng.next_u64() & 0xFF) as u8;
            }
        }
    }
    out
}

fn repack_w32(fmt: WeightFmt, src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    assert!(repack_sk_matrix_w32(fmt, src, &mut dst, rows, cols));
    dst
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xd, yd) = (x as f64, y as f64);
        ab += xd * yd;
        aa += xd * xd;
        bb += yd * yd;
    }
    if aa == 0.0 && bb == 0.0 {
        1.0
    } else if aa == 0.0 || bb == 0.0 {
        0.0
    } else {
        ab / (aa.sqrt() * bb.sqrt())
    }
}

fn time_us<F: FnMut()>(st: &HipStream, ev0: &HipEvent, ev1: &HipEvent, warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    st.synchronize().unwrap();
    ev0.record(st).unwrap();
    for _ in 0..iters {
        f();
    }
    ev1.record(st).unwrap();
    st.synchronize().unwrap();
    (ev1.elapsed_ms(ev0).unwrap() as f64) * 1000.0 / (iters as f64)
}

#[test]
fn test_iter12_s8k_pipe_n64_n16_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1200_0001_CAFE_BEEF);

    let k_dim = 512usize;
    for &n_dim in &[128usize, 256usize] {
        let w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng);
        let w_w32 = repack_w32(WeightFmt::S8K, &w_nat, n_dim, k_dim);
        let d_w = DevBuf::from_slice(&w_w32).unwrap();

        for &m in &[2usize, 4, 8, 12, 16, 27] {
            let x: Vec<f32> = (0..m * k_dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();
            let d_x = DevBuf::from_slice(&x).unwrap();
            let d_q0 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
            let d_q1 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
            let d_d0 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
            let d_d1 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
            let q8 = SkQ8ActScratch {
                q0: d_q0.as_u64(), q1: d_q1.as_u64(),
                d0: d_d0.as_u64(), d1: d_d1.as_u64(),
                cap_elems: m * k_dim,
            };
            let d_ref = DevBuf::<f32>::alloc_zeroed(m * n_dim).unwrap();
            let d_got = DevBuf::<f32>::alloc_zeroed(m * n_dim).unwrap();

            for &two_term in &[false, true] {
                k.quant_x_q8_g64(d_x.as_u64(), &q8, m as i32, k_dim as i32, two_term, &st).unwrap();
                let v_ref = if m <= 16 { 8 } else { 7 };
                k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_ref.as_u64(), m as i32, two_term, v_ref, &st).unwrap();
                let mut h_ref = vec![0.0f32; m * n_dim];
                st.synchronize().unwrap();
                d_ref.copy_to_host(&mut h_ref).unwrap();

                let vars: &[u32] = if m <= 16 { &[24, 26, 28] } else { &[25, 27] };
                for &var in vars {
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_got.as_u64(), m as i32, two_term, var, &st).unwrap();
                    let mut h_got = vec![0.0f32; m * n_dim];
                    st.synchronize().unwrap();
                    d_got.copy_to_host(&mut h_got).unwrap();
                    let diff = max_abs_diff(&h_ref, &h_got);
                    assert!(diff < 1e-4, "s8k pipe var={var} n={n_dim} m={m} 2t={two_term} max_abs={diff}");
                }
            }
        }
    }
}

#[test]
fn test_iter12_bf16x2_wmma_b16n16_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1200_0002_DEAD_BEEF);

    let (n, kk) = (512usize, 3072usize);
    let wf32: Vec<f32> = (0..n * kk).map(|_| rng.next_f32(-0.08, 0.08)).collect();
    let mut wraw = vec![0u8; n * kk * 4];
    for (dst, &f) in wraw.chunks_exact_mut(4).zip(wf32.iter()) {
        dst.copy_from_slice(&f.to_le_bytes());
    }
    assert!(pack_f32_to_bf16x2_inplace(&mut wraw, n, kk));
    let d_wbf = DevBuf::from_slice(&wraw).unwrap();

    for &m in &[2usize, 4, 6, 8, 12, 16, 27] {
        let x: Vec<f32> = (0..m * kk).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_ref = DevBuf::<f32>::alloc_zeroed(m * n).unwrap();
        let d_a = DevBuf::<f32>::alloc_zeroed(m * n).unwrap();
        let d_b = DevBuf::<f32>::alloc_zeroed(m * n).unwrap();

        // Compare against deterministic FP32-act LDS/GEMV baseline
        if m <= 8 {
            k.linear_bf16x2_gemv(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_ref.as_u64(), m as i32, &st).unwrap();
        } else {
            let v_lds = if m <= 16 { 4 } else { 5 };
            k.linear_bf16x2_wmma_variant(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_ref.as_u64(), m as i32, v_lds, &st).unwrap();
        }
        let mut h_ref = vec![0.0f32; m * n];
        st.synchronize().unwrap();
        d_ref.copy_to_host(&mut h_ref).unwrap();

        for &var in &[6u32, 7u32] {
            k.linear_bf16x2_wmma_variant(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_a.as_u64(), m as i32, var, &st).unwrap();
            k.linear_bf16x2_wmma_variant(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_b.as_u64(), m as i32, var, &st).unwrap();
            let mut h_a = vec![0.0f32; m * n];
            let mut h_b = vec![0.0f32; m * n];
            st.synchronize().unwrap();
            d_a.copy_to_host(&mut h_a).unwrap();
            d_b.copy_to_host(&mut h_b).unwrap();
            let det = max_abs_diff(&h_a, &h_b);
            let cos = cosine_sim(&h_ref, &h_a);
            let diff = max_abs_diff(&h_ref, &h_a);
            assert_eq!(det, 0.0, "bf16x2 var={var} m={m} non-deterministic det={det}");
            assert!(cos > 0.99998 && diff < 0.05, "bf16x2 var={var} m={m} cos={cos:.6} diff={diff:.5}");
        }
    }
}

#[test]
fn test_iter12_moe_w32_all_unified_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1200_0003_1234_5678);

    let (e_tot, e_gpu, topk, latent, inter, max_tc) = (16usize, 10usize, 4usize, 768usize, 512usize, 16usize);
    let max_p = max_tc * topk;

    for &fmt in &[WeightFmt::S2K, WeightFmt::S3K] {
        let sb_b = fmt.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb_b;
        let w2_b = latent * (inter / 256) * sb_b;
        let exp_b = w1_b + w2_b;
        let mut arena_w32 = vec![0u8; e_gpu * exp_b];
        let mut descs = Vec::with_capacity(e_tot);
        for eid in 0..e_tot {
            if eid < e_gpu {
                let w1 = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
                let w2 = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
                let base = eid * exp_b;
                arena_w32[base..base + w1_b].copy_from_slice(&w1);
                arena_w32[base + w1_b..base + exp_b].copy_from_slice(&w2);
                assert!(repack_sk_expert_w32(fmt, &mut arena_w32[base..base + exp_b], 0, w1_b, latent, inter));
                descs.push(GpuExpertDescDev {
                    w1_off: base as u64, w2_off: (base + w1_b) as u64,
                    w1_scale_off: 0, w2_scale_off: 0,
                    code: fmt as u8, resident: 1, layout_flags: 1, pad: 0,
                });
            } else {
                descs.push(GpuExpertDescDev {
                    w1_off: 0, w2_off: 0, w1_scale_off: 0, w2_scale_off: 0,
                    code: fmt as u8, resident: 0, layout_flags: 0, pad: 0,
                });
            }
        }
        let d_aw32 = DevBuf::from_slice(&arena_w32).unwrap();
        let d_dw32 = DevBuf::from_slice(&descs).unwrap();
        let z_all: Vec<f32> = (0..max_tc * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_z = DevBuf::from_slice(&z_all).unwrap();
        let d_groups = DevBuf::<GpuActiveGroup>::alloc_zeroed(e_tot).unwrap();
        let d_tids = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
        let d_pw = DevBuf::<f32>::alloc_zeroed(max_p).unwrap();
        let d_opid = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
        let mut d_yp_ref = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
        let mut d_yp_a = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
        let mut d_yp_b = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
        let d_sg = DevBuf::<i32>::alloc_zeroed(e_tot).unwrap();
        let d_wt = DevBuf::<[i32; 2]>::alloc_zeroed(max_p + 16).unwrap();
        let d_cnt = DevBuf::<i32>::alloc_zeroed(8).unwrap();
        let d_ccnt = DevBuf::<i32>::alloc_zeroed(4).unwrap();
        let d_zq0 = DevBuf::<i8>::alloc_zeroed(max_tc * latent).unwrap();
        let d_zq1 = DevBuf::<i8>::alloc_zeroed(max_tc * latent).unwrap();
        let d_zd0 = DevBuf::<f32>::alloc_zeroed(max_tc * (latent / 64)).unwrap();
        let d_zd1 = DevBuf::<f32>::alloc_zeroed(max_tc * (latent / 64)).unwrap();
        let d_hq0 = DevBuf::<i8>::alloc_zeroed(max_p * inter).unwrap();
        let d_hq1 = DevBuf::<i8>::alloc_zeroed(max_p * inter).unwrap();
        let d_hd0 = DevBuf::<f32>::alloc_zeroed(max_p * (inter / 64)).unwrap();
        let d_hd1 = DevBuf::<f32>::alloc_zeroed(max_p * (inter / 64)).unwrap();
        let d_zout = DevBuf::<f32>::alloc_zeroed(max_tc * latent).unwrap();
        let mk_bufs = |yp: u64, opid: u64| GroupedMoeBuffers {
            groups: d_groups.as_u64(), tok_ids: d_tids.as_u64(), pair_w: d_pw.as_u64(),
            orig_pair_ids: opid, y_pairs: yp, sdot_grps: d_sg.as_u64(),
            wmma_tiles: d_wt.as_u64(), counts: d_cnt.as_u64(), cpu_cnt_opt: d_ccnt.as_u64(),
            z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: max_tc * latent },
            h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: max_p * inter },
            h_pairs_f32: 0,
        };

        for &tc in &[6usize, 8, 12, 16] {
            let p = tc * topk;
            let mut topk_idx = vec![0i32; p];
            let mut topk_w = vec![0.0f32; p];
            for t in 0..tc {
                for s in 0..topk {
                    // Mix cv==1 (e=0), cv==2 (e=1), cv>=3 (e=2,3), and CPU experts (>=10)
                    let eid = match s {
                        0 if t == 0 => 0,
                        1 if t < 2 => 1,
                        2 if t < 5 => 2,
                        _ => 3 + ((t + s) % 9),
                    } as i32;
                    topk_idx[t * topk + s] = eid;
                    topk_w[t * topk + s] = rng.next_f32(0.05, 0.4);
                }
            }
            let d_ti = DevBuf::from_slice(&topk_idx).unwrap();
            let d_tw = DevBuf::from_slice(&topk_w).unwrap();
            for &two_term in &[false, true] {
                // y_pairs path (deterministic!)
                let br = mk_bufs(d_yp_ref.as_u64(), d_opid.as_u64());
                let ba = mk_bufs(d_yp_a.as_u64(), d_opid.as_u64());
                let bb = mk_bufs(d_yp_b.as_u64(), d_opid.as_u64());
                st.memset_async(&mut d_yp_ref, 0, p * latent).unwrap();
                st.memset_async(&mut d_yp_a, 0, p * latent).unwrap();
                st.memset_async(&mut d_yp_b, 0, p * latent).unwrap();
                k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &br, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, true, true, false, false, Some(2), &st).unwrap();
                k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &ba, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, true, true, false, false, Some(6), &st).unwrap();
                k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bb, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, true, true, false, false, Some(6), &st).unwrap();
                st.synchronize().unwrap();
                let mut hr = vec![0.0f32; p * latent];
                let mut ha = vec![0.0f32; p * latent];
                let mut hb = vec![0.0f32; p * latent];
                d_yp_ref.copy_to_host(&mut hr).unwrap();
                d_yp_a.copy_to_host(&mut ha).unwrap();
                d_yp_b.copy_to_host(&mut hb).unwrap();
                let det = max_abs_diff(&ha, &hb);
                let diff = max_abs_diff(&hr, &ha);
                let max_mag = hr.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
                let rel = diff / max_mag;
                let cos = cosine_sim(&hr, &ha);
                assert_eq!(det, 0.0, "moe w32 all {fmt:?} tc={tc} 2t={two_term} non-det={det}");
                if diff >= 1e-4 {
                    let mut op = vec![0i32; p];
                    d_opid.copy_to_host(&mut op).unwrap();
                    println!("  [info] moe w32 all {fmt:?} tc={tc} 2t={two_term} yp max_abs={diff:.6} rel={rel:.2e} cos={cos:.9} max_mag={max_mag:.3}");
                }
                assert!(rel < 1e-3 && cos > 0.9999999, "moe w32 all {fmt:?} tc={tc} 2t={two_term} yp max_abs={diff} rel={rel} cos={cos}");

                // z_out_gpu atomicAdd fallback path
                let d_zr = DevBuf::<f32>::alloc_zeroed(tc * latent).unwrap();
                let d_za = DevBuf::<f32>::alloc_zeroed(tc * latent).unwrap();
                let bz = mk_bufs(0, 0);
                k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bz, d_zr.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, true, true, false, false, Some(2), &st).unwrap();
                k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bz, d_za.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, true, true, false, false, Some(6), &st).unwrap();
                st.synchronize().unwrap();
                let mut hzr = vec![0.0f32; tc * latent];
                let mut hza = vec![0.0f32; tc * latent];
                d_zr.copy_to_host(&mut hzr).unwrap();
                d_za.copy_to_host(&mut hza).unwrap();
                let zdiff = max_abs_diff(&hzr, &hza);
                if zdiff >= 1e-4 {
                    let (mut bi, mut bv) = (0usize, 0.0f32);
                    for i in 0..hzr.len() {
                        let d = (hzr[i] - hza[i]).abs();
                        if d > bv { bv = d; bi = i; }
                    }
                    let (mut nz_r, mut nz_a) = (0usize, 0usize);
                    for i in 0..hzr.len() {
                        if (hzr[i] - hza[i]).abs() >= 1e-4 { nz_r += 1; }
                        if hza[i] != 0.0 { nz_a += 1; }
                    }
                    let mut yp_sum = 0.0f32;
                    let tok_d = bi / latent;
                    let col_d = bi % latent;
                    for s in 0..topk {
                        let eid = topk_idx[tok_d * topk + s];
                        if eid >= 0 && (eid as usize) < e_gpu {
                            yp_sum += topk_w[tok_d * topk + s] * ha[(tok_d * topk + s) * latent + col_d];
                        }
                    }
                    eprintln!("DEBUG zdiff tok={tok_d} col={col_d} ref={} got={} yp_sum={yp_sum} n_diff={nz_r} nz_a={nz_a}", hzr[bi], hza[bi]);
                }
                let zmax = hzr.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
                let zrel = zdiff / zmax;
                let zcos = cosine_sim(&hzr, &hza);
                assert!(zrel < 1e-3 && zcos > 0.9999999, "moe w32 all {fmt:?} tc={tc} 2t={two_term} zout max_abs={zdiff} rel={zrel} cos={zcos}");
            }
        }
    }
}

#[test]
fn test_iter12_reduce_pairs_wait_cpu_sum_before_spin_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1200_0004_9876_5432);

    let (e_tot, e_gpu, topk, latent) = (16usize, 10usize, 4usize, 768usize);
    let mut descs = Vec::with_capacity(e_tot);
    for eid in 0..e_tot {
        descs.push(GpuExpertDescDev {
            w1_off: 0, w2_off: 0, w1_scale_off: 0, w2_scale_off: 0,
            code: WeightFmt::S2K as u8, resident: if eid < e_gpu { 1 } else { 0 }, layout_flags: 1, pad: 0,
        });
    }
    let d_descs = DevBuf::from_slice(&descs).unwrap();
    let norm_w: Vec<f32> = (0..latent).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let d_nw = DevBuf::from_slice(&norm_w).unwrap();
    let mut seq_buf = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();

    for &t in &[8usize, 27usize] {
        let p = t * topk;
        let topk_idx: Vec<i32> = (0..p).map(|i| (i % e_tot) as i32).collect();
        let topk_w: Vec<f32> = (0..p).map(|_| rng.next_f32(0.05, 0.4)).collect();
        let y_pairs: Vec<f32> = (0..p * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let cpu_vals: Vec<f32> = (0..t * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect();

        let d_ti = DevBuf::from_slice(&topk_idx).unwrap();
        let d_tw = DevBuf::from_slice(&topk_w).unwrap();
        let d_yp = DevBuf::from_slice(&y_pairs).unwrap();
        let mut cpu_buf = PinnedMappedBuf::<f32>::alloc_mapped(t * latent).unwrap();
        cpu_buf.as_mut_slice().copy_from_slice(&cpu_vals);
        seq_buf.as_mut_slice()[0] = 42;

        // Expected exact (gpu_sum + cpu_val) order
        let mut ref_z = vec![0.0f32; t * latent];
        for tok in 0..t {
            for c in 0..latent {
                let mut acc = 0.0f32;
                for s in 0..topk {
                    let pair = tok * topk + s;
                    let e = topk_idx[pair];
                    if e >= 0 && (e as usize) < e_gpu {
                        acc = topk_w[pair].mul_add(y_pairs[pair * latent + c], acc);
                    }
                }
                ref_z[tok * latent + c] = acc + cpu_vals[tok * latent + c];
            }
        }

        for &max_spins in &[0u64, 1_000_000u64] {
            for &two_term in &[false, true] {
                let d_zout = DevBuf::<f32>::alloc_zeroed(t * latent).unwrap();
                let d_of32 = DevBuf::<f32>::alloc_zeroed(t * latent).unwrap();
                let d_q0 = DevBuf::<i8>::alloc_zeroed(t * latent).unwrap();
                let d_q1 = DevBuf::<i8>::alloc_zeroed(t * latent).unwrap();
                let d_d0 = DevBuf::<f32>::alloc_zeroed(t * (latent / 64)).unwrap();
                let d_d1 = DevBuf::<f32>::alloc_zeroed(t * (latent / 64)).unwrap();
                let d_to = DevBuf::<i32>::alloc_zeroed(1).unwrap();
                let q8 = SkQ8ActScratch {
                    q0: d_q0.as_u64(), q1: d_q1.as_u64(),
                    d0: d_d0.as_u64(), d1: d_d1.as_u64(),
                    cap_elems: t * latent,
                };
                k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                    d_yp.as_u64(), d_descs.as_u64(), d_ti.as_u64(), d_tw.as_u64(),
                    e_tot as i32, topk as i32,
                    d_zout.as_u64(), cpu_buf.dev_ptr(), seq_buf.dev_ptr(), 42, max_spins, d_to.as_u64(), 0,
                    d_nw.as_u64(), d_of32.as_u64(), &q8, t as i32, latent as i32, 1e-6, true, two_term, &st,
                ).unwrap();
                st.synchronize().unwrap();
                let mut h_z = vec![0.0f32; t * latent];
                let mut h_of32 = vec![0.0f32; t * latent];
                let mut h_to = [0i32; 1];
                d_zout.copy_to_host(&mut h_z).unwrap();
                d_of32.copy_to_host(&mut h_of32).unwrap();
                d_to.copy_to_host(&mut h_to).unwrap();
                assert_eq!(h_to[0], 0);
                let zdiff = max_abs_diff(&ref_z, &h_z);
                assert!(zdiff <= 1e-6, "reduce wait_cpu t={t} max_spins={max_spins} 2t={two_term} zdiff={zdiff}");

                // Verify norm output matches ref_z
                for tok in 0..t {
                    let ss: f32 = ref_z[tok * latent..(tok + 1) * latent].iter().map(|v| v * v).sum();
                    let inv = 1.0f32 / (ss / (latent as f32) + 1e-6).sqrt();
                    for c in 0..latent {
                        let exp = ref_z[tok * latent + c] * inv * norm_w[c];
                        assert!((h_of32[tok * latent + c] - exp).abs() < 1e-5);
                    }
                }
            }
        }

        // Timeout check: seq_val=99 > 42 with bounded max_spins=64 sets timed_out=1 and skips writing z_out_gpu
        let d_zout = DevBuf::from_slice(&vec![-7.0f32; t * latent]).unwrap();
        let d_to = DevBuf::<i32>::alloc_zeroed(1).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(t * latent).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(t * (latent / 64)).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: 0, d0: d_d0.as_u64(), d1: 0, cap_elems: t * latent };
        k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
            d_yp.as_u64(), d_descs.as_u64(), d_ti.as_u64(), d_tw.as_u64(),
            e_tot as i32, topk as i32,
            d_zout.as_u64(), cpu_buf.dev_ptr(), seq_buf.dev_ptr(), 99, 64, d_to.as_u64(), 0,
            d_nw.as_u64(), 0, &q8, t as i32, latent as i32, 1e-6, true, false, &st,
        ).unwrap();
        st.synchronize().unwrap();
        let mut h_to = [0i32; 1];
        let mut h_z = vec![0.0f32; t * latent];
        d_to.copy_to_host(&mut h_to).unwrap();
        d_zout.copy_to_host(&mut h_z).unwrap();
        assert_eq!(h_to[0], 1, "timeout flag must be set t={t}");
        assert!(h_z.iter().all(|&v| v == -7.0), "z_out_gpu must stay untouched on timeout t={t}");
    }
}

#[test]
fn test_iter12_suffix_1gram_ident_and_2gram_tree_graft() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();

    assert_eq!(SUFFIX_INDEX_BYTES, 8_520_192);
    assert_eq!(suffix_index_bytes(), 8_520_192);

    // 1. 1-gram identifier recency (tok >= 8192), avail >= 3 preference, ignore tok < 8192, bulk + keep + wraparound
    let sfx = GpuSuffixIndex::alloc(&k, &st).unwrap();
    let d_ot = DevBuf::<i32>::alloc_zeroed(16).unwrap();
    let d_ol = DevBuf::<i32>::alloc_zeroed(1).unwrap();
    let d_oo = DevBuf::<i32>::alloc_zeroed(1).unwrap();

    // tok 500 and tok 1044 (< 8192) must NOT trigger 1-gram fallback
    for &low in &[500i32, 1044i32] {
        let low_toks = [low, 11, 12, 13, 14, 15, low];
        let d_low = DevBuf::from_slice(&low_toks).unwrap();
        sfx.reset(&k, &st).unwrap();
        sfx.ingest_tokens(&k, d_low.as_u64(), 0, low_toks.len() as i32, &st).unwrap();
        sfx.query(&k, 6, d_ot.as_u64(), d_ol.as_u64(), d_oo.as_u64(), &st).unwrap();
        st.synchronize().unwrap();
        let (mut gl, mut go) = ([0i32; 1], [0i32; 1]);
        d_ol.copy_to_host(&mut gl).unwrap();
        d_oo.copy_to_host(&mut go).unwrap();
        assert_eq!((gl[0], go[0]), (0, 0), "tok {low} < 8192 must not hit 1-gram");
    }
    let (mut gl, mut go, mut gt) = ([0i32; 1], [0i32; 1], [0i32; 16]);

    // tok 12272 (>= 8192): older occurrence at pos=0 has avail >= 3 ([12272, 31, 32, 33, 34]),
    // newer occurrence at pos=5 has avail == 2 ([12272, 41], query token appended at pos=7) -> prefers avail >= 3!
    let mut id_toks = vec![12272i32, 31, 32, 33, 34, 12272, 41];
    let d_id = DevBuf::from_slice(&id_toks).unwrap();
    sfx.reset(&k, &st).unwrap();
    sfx.ingest_tokens(&k, d_id.as_u64(), 0, id_toks.len() as i32, &st).unwrap();
    // Append query token 12272 via ingest_keep (single-step)
    let d_q1 = DevBuf::from_slice(&[12272i32, 999]).unwrap();
    let d_k1 = DevBuf::from_slice(&[1i32]).unwrap();
    sfx.ingest_tokens(&k, d_q1.as_u64(), d_k1.as_u64(), 2, &st).unwrap();
    id_toks.push(12272);
    sfx.query(&k, 4, d_ot.as_u64(), d_ol.as_u64(), d_oo.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_ol.copy_to_host(&mut gl).unwrap();
    d_oo.copy_to_host(&mut go).unwrap();
    d_ot.copy_to_host(&mut gt).unwrap();
    assert_eq!((gl[0], go[0]), (4, 1));
    assert_eq!(&gt[..4], &[31, 32, 33, 34], "1-gram must prefer avail >= 3");

    // Rolling wraparound (> 32768 tokens): old 1-gram evicted, fresh 1-gram matches
    let mut wrap = Vec::with_capacity(33000);
    wrap.push(17777i32);
    wrap.push(111);
    wrap.push(112);
    wrap.push(113);
    for i in 0..32900 {
        wrap.push(10_000 + (i % 5000));
    }
    wrap.extend_from_slice(&[17777, 221, 222, 223, 224, 999, 17777]);
    let d_wrap = DevBuf::from_slice(&wrap).unwrap();
    sfx.reset(&k, &st).unwrap();
    sfx.ingest_tokens(&k, d_wrap.as_u64(), 0, wrap.len() as i32, &st).unwrap();
    sfx.query(&k, 4, d_ot.as_u64(), d_ol.as_u64(), d_oo.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_ol.copy_to_host(&mut gl).unwrap();
    d_oo.copy_to_host(&mut go).unwrap();
    d_ot.copy_to_host(&mut gt).unwrap();
    assert_eq!((gl[0], go[0]), (4, 1));
    assert_eq!(&gt[..4], &[221, 222, 223, 224]);

    // 2. Hybrid tree (Iter-15): 3..5-gram sibling branch, 2-gram and 1g_8k+ after prim+fork0+cont0+fork1 at N = 6, 8, 12
    let ids: Vec<i32> = vec![10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42];
    let vals: Vec<f32> = vec![5.0, 4.9, 1.0, 5.0, 4.8, 1.0, 5.0, 4.7, 1.0, 5.0, 4.6, 1.0];
    let sfx_t: Vec<i32> = vec![900, 901, 902, 903, 904];
    let d_ids = DevBuf::from_slice(&ids).unwrap();
    let d_vals = DevBuf::from_slice(&vals).unwrap();
    let d_sfx = DevBuf::from_slice(&sfx_t).unwrap();
    let d_fc = DevBuf::from_slice(&[701i32, -1, -1, 702, -1, -1, 703, -1, -1]).unwrap();
    let d_vtok = DevBuf::<i32>::alloc_zeroed(16).unwrap();
    let d_ctrl = DevBuf::from_slice(&[DevStepCtrl::default()]).unwrap();
    let d_sl3 = DevBuf::from_slice(&[3i32]).unwrap();
    let d_so3 = DevBuf::from_slice(&[3i32]).unwrap();
    let d_so2 = DevBuf::from_slice(&[2i32]).unwrap();
    let d_so1 = DevBuf::from_slice(&[1i32]).unwrap();
    let mut vt = [0i32; 16];

    // (3, 3) at N=6 -> prim [10,20,30] + 3..5-gram sibling [900,901]
    k.build_hybrid_tree(6, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_sl3.as_u64(), d_so3.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..6], &[0, 10, 20, 30, 900, 901]);

    // N=6, k_mtp=3, 2-gram (suf_ctx=2, suf_l=3) -> prob0(0)<0.85 so fork0+cont0 fill remaining 2 slots
    k.build_hybrid_tree(6, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_sl3.as_u64(), d_so2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..6], &[0, 10, 20, 30, 11, 701], "N=6 2-gram Iter-15 failed: {:?}", &vt[..6]);

    // N=6, k_mtp=3, 1-gram (suf_ctx=1, suf_l=3) -> prob0(0)<0.85 so fork0+cont0 fill remaining 2 slots
    k.build_hybrid_tree(6, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_sl3.as_u64(), d_so1.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..6], &[0, 10, 20, 30, 11, 701], "N=6 1-gram Iter-15 failed: {:?}", &vt[..6]);

    // N=8, k_mtp=3, 2-gram -> fork0 + cont0 + fork1 + 1 suffix tok
    k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_sl3.as_u64(), d_so2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..8], &[0, 10, 20, 30, 11, 701, 21, 900], "N=8 2-gram failed: {:?}", &vt[..8]);

    // N=8, k_mtp=3, 1-gram -> fork0 + cont0 + fork1 + 1 suffix tok
    k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_sl3.as_u64(), d_so1.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..8], &[0, 10, 20, 30, 11, 701, 21, 900], "N=8 1-gram failed: {:?}", &vt[..8]);

    // N=12, k_mtp=4, 2-gram -> prim[0..4] + fork0 + cont0 + fork1 + cont1 + 2 suffix toks [900,901] + fork0_r2
    k.build_hybrid_tree(12, 0, d_ids.as_u64(), d_vals.as_u64(), 4, d_sfx.as_u64(), d_sl3.as_u64(), d_so2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..12], &[0, 10, 20, 30, 40, 11, 701, 21, 702, 900, 901, 12], "N=12 2-gram failed: {:?}", &vt[..12]);

    // N=12, k_mtp=4, 1-gram -> prim[0..4] + fork0 + cont0 + fork1 + cont1 + 2 suffix toks [900,901] + fork0_r2
    k.build_hybrid_tree(12, 0, d_ids.as_u64(), d_vals.as_u64(), 4, d_sfx.as_u64(), d_sl3.as_u64(), d_so1.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..12], &[0, 10, 20, 30, 40, 11, 701, 21, 702, 900, 901, 12], "N=12 1-gram failed: {:?}", &vt[..12]);
}

#[test]
#[ignore]
fn bench_iter12_all_kernels() {
    let dev = HipDevice::init(0).unwrap();
    let (free_b, _) = dev.mem_info().unwrap();
    println!("\n=== Iter-12 Microbenches (GPU free: {:.1} MiB) ===", free_b as f64 / (1024.0 * 1024.0));
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let (ev0, ev1) = (HipEvent::new().unwrap(), HipEvent::new().unwrap());
    let mut rng = Rng(0x1212_AAAA_BBBB_CCCC);

    // 1. Cold-GDDR6 (>= 192 MiB ring) S8_K_W32 2T across all 8 NemoChonk trunk shapes
    if free_b > 280 * 1024 * 1024 {
        println!("\n--- Cold-GDDR6 (>=192 MiB ring) S8_K_W32 2T (us) ---");
        let shapes: &[(usize, usize)] = &[
            (3072, 18528),
            (3072, 12288),
            (12288, 3072),
            (3072, 5248),
            (4096, 3072),
            (3072, 4096),
            (1536, 3072),
            (3072, 768),
        ];
        let ms: &[i32] = &[2, 4, 6, 8, 12, 27, 304];
        let min_ring = 192usize * 1024 * 1024;
        for &(k_dim, n_dim) in shapes {
            let mat_bytes = n_dim * (k_dim / 256) * WeightFmt::S8K.sk_superblock_bytes();
            let slots = ((min_ring + mat_bytes - 1) / mat_bytes).clamp(4, 100);
            let ring_bytes = slots * mat_bytes;
            let max_m = 304usize;
            let ng = k_dim / 64;

            let mut w_one = make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng);
            assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_one, n_dim, k_dim));
            let d_ring = DevBuf::<u8>::alloc(ring_bytes).unwrap();
            for s in 0..slots {
                let off = (s * mat_bytes) as u64;
                dev.memcpy_h2d_async(d_ring.as_u64() + off, w_one.as_ptr(), mat_bytes, &st).unwrap();
            }
            let d_x = DevBuf::from_slice(&(0..max_m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
            let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
            let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
            let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
            let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
            let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
            k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, k_dim as i32, true, &st).unwrap();
            let d_y = DevBuf::<f32>::alloc_zeroed(max_m * n_dim).unwrap();
            st.synchronize().unwrap();

            println!("  Shape K={k_dim:5} N={n_dim:5} ({:.1} MB x {slots} = {:.1} MiB ring):", mat_bytes as f64 / (1024.0 * 1024.0), ring_bytes as f64 / (1024.0 * 1024.0));
            for &m in ms {
                let iters = if m <= 27 { slots.max(12) } else { slots.max(8) };
                let cands: &[(u32, &str)] = match m {
                    2 | 4 => &[(0, "sdot"), (9, "kw2"), (10, "kw4"), (11, "hiocc"), (28, "b16n16p"), (24, "b16n32p"), (26, "b16n64p")],
                    6 | 8 => &[(0, "sdot"), (9, "kw2"), (10, "kw4"), (11, "hiocc"), (28, "b16n16p"), (8, "b16n32"), (24, "b16n32p"), (26, "b16n64p")],
                    12 => &[(28, "b16n16p"), (8, "b16n32"), (24, "b16n32p"), (26, "b16n64p"), (6, "b16n128")],
                    27 => &[(7, "b32n32"), (25, "b32n32p"), (27, "b32n64p"), (5, "b32n128")],
                    _ => &[(3, "b64n128"), (2, "b64n64"), (5, "b32n128"), (27, "b32n64p"), (25, "b32n32p")],
                };
                print!("    M={m:3}:");
                let (mut best_us, mut best_nm) = (f64::INFINITY, "");
                for &(var, name) in cands {
                    let mut idx = 0usize;
                    let us = time_us(&st, &ev0, &ev1, 2, iters, || {
                        let w_ptr = d_ring.as_u64() + ((idx % slots) * mat_bytes) as u64;
                        idx += 1;
                        k.linear_s8k_w32_preq_variant(w_ptr, n_dim as i32, k_dim as i32, &q8, d_y.as_u64(), m, true, var, &st).unwrap();
                    });
                    if us < best_us {
                        best_us = us;
                        best_nm = name;
                    }
                    print!(" {name}={us:5.1}");
                }
                println!("  | BEST={best_nm} ({best_us:.1})");
            }
            drop(d_ring);
        }
    } else {
        println!("\nSkipping cold-GDDR6 ring (free {:.1} MiB <= 280 MiB)", free_b as f64 / (1024.0 * 1024.0));
    }

    // 2. BF16x2 router gate [512, 3072]
    {
        println!("\n--- BF16x2 Router Gate N=512 K=3072 (us) ---");
        let (n, kk, max_m) = (512usize, 3072usize, 27usize);
        let wf32: Vec<f32> = (0..n * kk).map(|_| rng.next_f32(-0.05, 0.05)).collect();
        let mut wraw = vec![0u8; n * kk * 4];
        for (dst, &f) in wraw.chunks_exact_mut(4).zip(wf32.iter()) {
            dst.copy_from_slice(&f.to_le_bytes());
        }
        assert!(pack_f32_to_bf16x2_inplace(&mut wraw, n, kk));
        let d_wbf = DevBuf::from_slice(&wraw).unwrap();
        let d_x = DevBuf::from_slice(&(0..max_m * kk).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<f32>>()).unwrap();
        let d_y = DevBuf::<f32>::alloc_zeroed(max_m * n).unwrap();
        for &m in &[2i32, 4, 6, 8, 12, 16, 27] {
            let us_gemv = time_us(&st, &ev0, &ev1, 8, 60, || {
                k.linear_bf16x2_gemv(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_y.as_u64(), m, &st).unwrap();
            });
            print!("  M={m:2}: gemv={us_gemv:5.2}");
            for &(var, name) in &[(4u32, "lds512"), (5, "lds256"), (6, "w16kw4"), (7, "w16kw8"), (1, "b16n32"), (0, "b16n64"), (2, "b32n64")] {
                let us = time_us(&st, &ev0, &ev1, 8, 60, || {
                    k.linear_bf16x2_wmma_variant(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_y.as_u64(), m, var, &st).unwrap();
                });
                print!("  {name}={us:5.2}");
            }
            println!();
        }
    }

    // 3. MoE W32 unified (mode=6) vs split (mode=2) for S2_K & S3_K (E_gpu=64, ~140 MB peak)
    {
        let (e_tot, e_gpu, topk, latent, inter, max_tc) = (512usize, 64usize, 8usize, 768usize, 4096usize, 27usize);
        let max_p = max_tc * topk;
        for &fmt in &[WeightFmt::S2K, WeightFmt::S3K] {
            let sb_b = fmt.sk_superblock_bytes();
            let w1_b = inter * (latent / 256) * sb_b;
            let w2_b = latent * (inter / 256) * sb_b;
            let exp_b = w1_b + w2_b;
            let arena_b = e_gpu * exp_b;
            let (free_now, _) = dev.mem_info().unwrap();
            if free_now < arena_b + 64 * 1024 * 1024 {
                println!("\nSkipping MoE {fmt:?} (free {:.1} MiB)", free_now as f64 / (1024.0 * 1024.0));
                continue;
            }
            let mut arena_w32 = vec![0u8; arena_b];
            let proto_w1 = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
            let proto_w2 = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
            let mut descs = Vec::with_capacity(e_tot);
            for eid in 0..e_tot {
                if eid < e_gpu {
                    let base = eid * exp_b;
                    arena_w32[base..base + w1_b].copy_from_slice(&proto_w1);
                    arena_w32[base + w1_b..base + exp_b].copy_from_slice(&proto_w2);
                    assert!(repack_sk_expert_w32(fmt, &mut arena_w32[base..base + exp_b], 0, w1_b, latent, inter));
                    descs.push(GpuExpertDescDev {
                        w1_off: base as u64, w2_off: (base + w1_b) as u64, w1_scale_off: 0, w2_scale_off: 0,
                        code: fmt as u8, resident: 1, layout_flags: 1, pad: 0,
                    });
                } else {
                    descs.push(GpuExpertDescDev { w1_off: 0, w2_off: 0, w1_scale_off: 0, w2_scale_off: 0, code: fmt as u8, resident: 0, layout_flags: 0, pad: 0 });
                }
            }
            let d_aw32 = DevBuf::from_slice(&arena_w32).unwrap();
            let d_dw32 = DevBuf::from_slice(&descs).unwrap();
            let d_z = DevBuf::from_slice(&vec![0.1f32; max_tc * latent]).unwrap();
            let d_groups = DevBuf::<GpuActiveGroup>::alloc_zeroed(e_tot).unwrap();
            let d_tids = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
            let d_pw = DevBuf::<f32>::alloc_zeroed(max_p).unwrap();
            let d_opid = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
            let d_yp = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
            let d_sg = DevBuf::<i32>::alloc_zeroed(e_tot).unwrap();
            let d_wt = DevBuf::<[i32; 2]>::alloc_zeroed(max_p + 16).unwrap();
            let d_cnt = DevBuf::<i32>::alloc_zeroed(8).unwrap();
            let d_ccnt = DevBuf::<i32>::alloc_zeroed(4).unwrap();
            let d_zq0 = DevBuf::<i8>::alloc_zeroed(max_tc * latent).unwrap();
            let d_zq1 = DevBuf::<i8>::alloc_zeroed(max_tc * latent).unwrap();
            let d_zd0 = DevBuf::<f32>::alloc_zeroed(max_tc * (latent / 64)).unwrap();
            let d_zd1 = DevBuf::<f32>::alloc_zeroed(max_tc * (latent / 64)).unwrap();
            let d_hq0 = DevBuf::<i8>::alloc_zeroed(max_p * inter).unwrap();
            let d_hq1 = DevBuf::<i8>::alloc_zeroed(max_p * inter).unwrap();
            let d_hd0 = DevBuf::<f32>::alloc_zeroed(max_p * (inter / 64)).unwrap();
            let d_hd1 = DevBuf::<f32>::alloc_zeroed(max_p * (inter / 64)).unwrap();
            let d_zout = DevBuf::<f32>::alloc_zeroed(max_tc * latent).unwrap();
            let bufs = GroupedMoeBuffers {
                groups: d_groups.as_u64(), tok_ids: d_tids.as_u64(), pair_w: d_pw.as_u64(),
                orig_pair_ids: d_opid.as_u64(), y_pairs: d_yp.as_u64(), sdot_grps: d_sg.as_u64(),
                wmma_tiles: d_wt.as_u64(), counts: d_cnt.as_u64(), cpu_cnt_opt: d_ccnt.as_u64(),
                z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: max_tc * latent },
                h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: max_p * inter },
                h_pairs_f32: 0,
            };
            println!("\n--- MoE W32 {fmt:?} Unified (mode=6) vs Split (mode=2) [E_gpu=64, 1T, {:.1} MiB] ---", arena_b as f64 / (1024.0 * 1024.0));
            for &tc in &[6usize, 8, 12, 27] {
                let p = tc * topk;
                let mut topk_idx = vec![0i32; p];
                let topk_w = vec![0.125f32; p];
                for i in 0..p {
                    let r = (rng.next_u64() % 100) as usize;
                    topk_idx[i] = if r < 35 {
                        (rng.next_u64() as usize % 12) as i32
                    } else if r < 70 {
                        (rng.next_u64() as usize % e_gpu) as i32
                    } else {
                        (e_gpu + (rng.next_u64() as usize % (e_tot - e_gpu))) as i32
                    };
                }
                let d_ti = DevBuf::from_slice(&topk_idx).unwrap();
                let d_tw = DevBuf::from_slice(&topk_w).unwrap();
                let us_m2 = time_us(&st, &ev0, &ev1, 5, 30, || {
                    k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, false, true, true, false, false, Some(2), &st).unwrap();
                });
                let us_m6 = time_us(&st, &ev0, &ev1, 5, 30, || {
                    k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, false, true, true, false, false, Some(6), &st).unwrap();
                });
                println!("  tc={tc:2}: mode2(split)={us_m2:6.1} us  mode6(all)={us_m6:6.1} us  ({:.2}x)", us_m2 / us_m6);
            }
        }
    }
}
