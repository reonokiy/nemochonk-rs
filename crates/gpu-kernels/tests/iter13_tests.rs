// Iteration-13 Step 1B unit tests (< 64 MB VRAM) & microbenches (< 260 MB VRAM while :8080 is live).
// Covers:
// 1. xpose_relu2_fwht_q8_b16_pipe_{1t,2t} parity vs unfused (M=2,3,4,6,8,12,16).
// 2. moe_pro_down_fwht_and_gate_w32 parity vs standalone down_proj+fwht64 & bf16x2_lds (M=6,8,10,12,16,27, 1T/2T).
// 3. Unified MoE W32 mode=6 (eff_wmma==6, b16-only, 3 launches/layer) vs mode=2 parity at tc=6,8,12,16,27,32.
// 4. Full-262144 draft GEMV m3_k3072 (nv=3) + 512-CTA scaling + VHEAD_DRAFT_CAND_STRIDE=2176 + mtp_{pack,unpack}_3beam.
// 5. Hybrid tree stride-3 d_fork0_cont (cont0, fork0_alt, cont0_r2, cont1, cont2) at N=8,10,12.
// 6. Ignored microbench: xpose_pipe vs old/relu2, pro_gate fused vs separate, MoE mode=6 vs mode=2 @ tc=27.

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
fn test_iter13_xpose_relu2_fwht_q8_pipe_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1300_0001_CAFE_BABE);

    let (k_dim, n_dim) = (512usize, 256usize);
    let w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng);
    let w_w32 = repack_w32(WeightFmt::S8K, &w_nat, n_dim, k_dim);
    let d_w = DevBuf::from_slice(&w_w32).unwrap();

    for &m in &[2usize, 3, 4, 6, 8, 12, 16] {
        let x: Vec<f32> = (0..m * k_dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
        let q8_in = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: m * k_dim };
        let d_yf_r = DevBuf::<f32>::alloc_zeroed(m * n_dim).unwrap();
        let d_yf_g = DevBuf::<f32>::alloc_zeroed(m * n_dim).unwrap();
        let d_yq0_r = DevBuf::<i8>::alloc_zeroed(m * n_dim).unwrap();
        let d_yq1_r = DevBuf::<i8>::alloc_zeroed(m * n_dim).unwrap();
        let d_yd0_r = DevBuf::<f32>::alloc_zeroed(m * (n_dim / 64)).unwrap();
        let d_yd1_r = DevBuf::<f32>::alloc_zeroed(m * (n_dim / 64)).unwrap();
        let yq_r = SkQ8ActScratch { q0: d_yq0_r.as_u64(), q1: d_yq1_r.as_u64(), d0: d_yd0_r.as_u64(), d1: d_yd1_r.as_u64(), cap_elems: m * n_dim };
        let d_yq0_g = DevBuf::<i8>::alloc_zeroed(m * n_dim).unwrap();
        let d_yq1_g = DevBuf::<i8>::alloc_zeroed(m * n_dim).unwrap();
        let d_yd0_g = DevBuf::<f32>::alloc_zeroed(m * (n_dim / 64)).unwrap();
        let d_yd1_g = DevBuf::<f32>::alloc_zeroed(m * (n_dim / 64)).unwrap();
        let yq_g = SkQ8ActScratch { q0: d_yq0_g.as_u64(), q1: d_yq1_g.as_u64(), d0: d_yd0_g.as_u64(), d1: d_yd1_g.as_u64(), cap_elems: m * n_dim };

        for &two_in in &[false, true] {
            for &two_out in &[false, true] {
                for &do_fwht in &[false, true] {
                    k.quant_x_q8_g64(d_x.as_u64(), &q8_in, m as i32, k_dim as i32, two_in, &st).unwrap();
                    k.linear_s8k_w32_xpose_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8_in, &yq_r, d_yf_r.as_u64(), m as i32, 7.0, do_fwht, two_in, two_out, &st).unwrap();
                    k.linear_s8k_w32_xpose_relu2_fwht_q8_pipe(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8_in, &yq_g, d_yf_g.as_u64(), m as i32, 7.0, do_fwht, two_in, two_out, &st).unwrap();
                    st.synchronize().unwrap();

                    let (mut hr, mut hg) = (vec![0.0f32; m * n_dim], vec![0.0f32; m * n_dim]);
                    d_yf_r.copy_to_host(&mut hr).unwrap();
                    d_yf_g.copy_to_host(&mut hg).unwrap();
                    let fdiff = max_abs_diff(&hr, &hg);
                    assert!(fdiff < 1e-3, "xpose_pipe f32 m={m} 2i={two_in} 2o={two_out} fwht={do_fwht} diff={fdiff}");

                    let (mut qr, mut qg) = (vec![0i8; m * n_dim], vec![0i8; m * n_dim]);
                    let (mut dr, mut dg) = (vec![0.0f32; m * (n_dim / 64)], vec![0.0f32; m * (n_dim / 64)]);
                    d_yq0_r.copy_to_host(&mut qr).unwrap();
                    d_yq0_g.copy_to_host(&mut qg).unwrap();
                    d_yd0_r.copy_to_host(&mut dr).unwrap();
                    d_yd0_g.copy_to_host(&mut dg).unwrap();
                    let ur: Vec<f32> = (0..m * n_dim).map(|i| qr[i] as f32 * dr[i / 64]).collect();
                    let ug: Vec<f32> = (0..m * n_dim).map(|i| qg[i] as f32 * dg[i / 64]).collect();
                    let cos = cosine_sim(&ur, &ug);
                    assert!(cos > 0.99999, "xpose_pipe q8 cos={cos} m={m}");
                    if two_out {
                        d_yq1_r.copy_to_host(&mut qr).unwrap();
                        d_yq1_g.copy_to_host(&mut qg).unwrap();
                        d_yd1_r.copy_to_host(&mut dr).unwrap();
                        d_yd1_g.copy_to_host(&mut dg).unwrap();
                        let ur1: Vec<f32> = (0..m * n_dim).map(|i| qr[i] as f32 * dr[i / 64]).collect();
                        let ug1: Vec<f32> = (0..m * n_dim).map(|i| qg[i] as f32 * dg[i / 64]).collect();
                        assert!(max_abs_diff(&ur1, &ug1) < 1e-2, "xpose_pipe q1 diff");
                    }
                }
            }
        }
    }
}

#[test]
fn test_iter13_moe_pro_down_fwht_and_gate_w32_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1300_0002_DEAD_C0DE);

    let (k_dim, latent, e_tot) = (3072usize, 768usize, 512usize);
    let w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, latent, k_dim, &mut rng);
    let w_down = repack_w32(WeightFmt::S8K, &w_nat, latent, k_dim);
    let d_wdown = DevBuf::from_slice(&w_down).unwrap();

    let wf32: Vec<f32> = (0..e_tot * k_dim).map(|_| rng.next_f32(-0.05, 0.05)).collect();
    let mut wraw = vec![0u8; e_tot * k_dim * 4];
    for (dst, &f) in wraw.chunks_exact_mut(4).zip(wf32.iter()) {
        dst.copy_from_slice(&f.to_le_bytes());
    }
    assert!(pack_f32_to_bf16x2_inplace(&mut wraw, e_tot, k_dim));
    let d_wgate = DevBuf::from_slice(&wraw).unwrap();

    for &m in &[6usize, 8, 10, 12, 16, 27] {
        let x: Vec<f32> = (0..m * k_dim).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: m * k_dim };
        let d_z_tmp = DevBuf::<f32>::alloc_zeroed(m * latent).unwrap();
        let mut d_z_ref = DevBuf::<f32>::alloc_zeroed(m * latent).unwrap();
        let d_z_got = DevBuf::<f32>::alloc_zeroed(m * latent).unwrap();
        let d_g_ref = DevBuf::<f32>::alloc_zeroed(m * e_tot).unwrap();
        let d_g_got = DevBuf::<f32>::alloc_zeroed(m * e_tot).unwrap();

        for &two_term in &[false, true] {
            for &do_fwht in &[false, true] {
                k.quant_x_q8_g64(d_x.as_u64(), &q8, m as i32, k_dim as i32, two_term, &st).unwrap();
                let v_down = if m <= 16 { 26u32 } else { 27u32 };
                k.linear_s8k_w32_preq_variant(d_wdown.as_u64(), latent as i32, k_dim as i32, &q8, d_z_tmp.as_u64(), m as i32, two_term, v_down, &st).unwrap();
                if do_fwht {
                    k.fwht64_f32(d_z_tmp.as_u64(), d_z_ref.as_u64(), m as i32, latent as i32, &st).unwrap();
                } else {
                    st.memcpy_d2d_async(&mut d_z_ref, &d_z_tmp, m * latent).unwrap();
                }
                let v_gate = if m <= 16 { 4u32 } else { 5u32 };
                k.linear_bf16x2_wmma_variant(d_wgate.as_u64(), e_tot as i32, k_dim as i32, d_x.as_u64(), d_g_ref.as_u64(), m as i32, v_gate, &st).unwrap();

                k.moe_pro_down_fwht_and_gate_w32(
                    d_wdown.as_u64(), latent as i32, k_dim as i32, &q8,
                    d_z_got.as_u64(), do_fwht, d_wgate.as_u64(), e_tot as i32,
                    d_x.as_u64(), d_g_got.as_u64(), m as i32, two_term, &st,
                ).unwrap();
                st.synchronize().unwrap();

                let (mut zr, mut zg) = (vec![0.0f32; m * latent], vec![0.0f32; m * latent]);
                let (mut gr, mut gg) = (vec![0.0f32; m * e_tot], vec![0.0f32; m * e_tot]);
                d_z_ref.copy_to_host(&mut zr).unwrap();
                d_z_got.copy_to_host(&mut zg).unwrap();
                d_g_ref.copy_to_host(&mut gr).unwrap();
                d_g_got.copy_to_host(&mut gg).unwrap();
                assert!(max_abs_diff(&zr, &zg) < 1e-4, "pro_gate down m={m} 2t={two_term} fwht={do_fwht} diff={}", max_abs_diff(&zr, &zg));
                assert_eq!(max_abs_diff(&gr, &gg), 0.0, "pro_gate gate MUST be bit-identical m={m}");
            }
        }
    }
}

#[test]
fn test_iter13_moe_w32_mode6_tc27_tc32_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1300_0003_8888_7777);

    let (e_tot, e_gpu, topk, latent, inter, max_tc) = (16usize, 10usize, 4usize, 768usize, 512usize, 32usize);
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
        let d_z = DevBuf::from_slice(&(0..max_tc * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<f32>>()).unwrap();
        let d_groups = DevBuf::<GpuActiveGroup>::alloc_zeroed(e_tot).unwrap();
        let d_tids = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
        let d_pw = DevBuf::<f32>::alloc_zeroed(max_p).unwrap();
        let d_opid = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
        let mut d_yp_ref = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
        let mut d_yp_got = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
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
        let mk_bufs = |yp: u64| GroupedMoeBuffers {
            groups: d_groups.as_u64(), tok_ids: d_tids.as_u64(), pair_w: d_pw.as_u64(),
            orig_pair_ids: d_opid.as_u64(), y_pairs: yp, sdot_grps: d_sg.as_u64(),
            wmma_tiles: d_wt.as_u64(), counts: d_cnt.as_u64(), cpu_cnt_opt: d_ccnt.as_u64(),
            z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: max_tc * latent },
            h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: max_p * inter },
            h_pairs_f32: 0,
        };
        for &tc in &[6usize, 12, 16, 27, 32] {
            let p = tc * topk;
            let mut topk_idx = vec![0i32; p];
            let mut topk_w = vec![0.0f32; p];
            for t in 0..tc {
                for s in 0..topk {
                    // Hit cv==1 (e=0), cv==2 (e=1), cv>=17 (e=2,3!) at tc=27,32
                    let eid = match s {
                        0 if t == 0 => 0,
                        1 if t < 2 => 1,
                        2 => 2,
                        3 if t < 20 => 3,
                        _ => 4 + ((t + s) % 8),
                    } as i32;
                    topk_idx[t * topk + s] = eid;
                    topk_w[t * topk + s] = rng.next_f32(0.05, 0.4);
                }
            }
            let d_ti = DevBuf::from_slice(&topk_idx).unwrap();
            let d_tw = DevBuf::from_slice(&topk_w).unwrap();
            for &two_term in &[false, true] {
                st.memset_async(&mut d_yp_ref, 0, p * latent).unwrap();
                st.memset_async(&mut d_yp_got, 0, p * latent).unwrap();
                let br = mk_bufs(d_yp_ref.as_u64());
                let bg = mk_bufs(d_yp_got.as_u64());
                k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &br, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, true, true, false, false, Some(2), &st).unwrap();
                k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bg, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, true, true, false, false, Some(6), &st).unwrap();
                st.synchronize().unwrap();
                let (mut hr, mut hg) = (vec![0.0f32; p * latent], vec![0.0f32; p * latent]);
                d_yp_ref.copy_to_host(&mut hr).unwrap();
                d_yp_got.copy_to_host(&mut hg).unwrap();
                let diff = max_abs_diff(&hr, &hg);
                let max_mag = hr.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
                let rel = diff / max_mag;
                let cos = cosine_sim(&hr, &hg);
                if diff >= 1e-4 {
                    println!("  [info] moe mode6 {fmt:?} tc={tc} 2t={two_term} max_abs={diff:.6} rel={rel:.2e} cos={cos:.9} max_mag={max_mag:.3}");
                }
                assert!(rel < 5e-4 && cos > 0.9999999, "moe mode6 {fmt:?} tc={tc} 2t={two_term} max_abs={diff} rel={rel} cos={cos}");
            }
        }
    }
}

#[test]
fn test_iter13_vhead_m3_3beam_and_stride3_tree() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1300_0004_1122_3344);

    // 1. nv=3 draft GEMV (k_vhead_bp_draft_gemv_m3_k3072) vs exact bitplane full
    {
        let (v, dim, shortlist) = (12288usize, 3072usize, 8192usize);
        let mut w_bp = make_synthetic_sk_matrix(WeightFmt::S8K, v, dim, &mut rng);
        assert!(repack_s8k_bitplane_inplace(&mut w_bp, v, dim));
        let d_w = DevBuf::from_slice(&w_bp).unwrap();
        let x: Vec<f32> = (0..3 * dim).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_extra = DevBuf::from_slice(&[9001i32, 9500, 11000, 12287]).unwrap();
        let d_scr = DevBuf::<u8>::alloc_zeroed(vhead_draft_top3_shortlist_scratch_bytes(3, dim)).unwrap();
        let d_vals = DevBuf::<f32>::alloc_zeroed(9).unwrap();
        let d_ids = DevBuf::<i32>::alloc_zeroed(9).unwrap();
        k.vhead_bitplane_draft_top3(
            d_w.as_u64(), v as i32, dim as i32, shortlist as i32,
            d_extra.as_u64(), 4, d_x.as_u64(), 3, false, d_scr.as_u64(),
            d_vals.as_u64(), d_ids.as_u64(), &st,
        ).unwrap();
        let d_full_y = DevBuf::<f32>::alloc_zeroed(3 * v).unwrap();
        k.linear_s8k_bitplane_full(d_w.as_u64(), v as i32, dim as i32, d_x.as_u64(), d_full_y.as_u64(), 3, &st).unwrap();
        st.synchronize().unwrap();
        let (mut gv, mut gi, mut fy) = (vec![0.0f32; 9], vec![0i32; 9], vec![0.0f32; 3 * v]);
        d_vals.copy_to_host(&mut gv).unwrap();
        d_ids.copy_to_host(&mut gi).unwrap();
        d_full_y.copy_to_host(&mut fy).unwrap();
        for b in 0..3 {
            let mut best = (f32::NEG_INFINITY, -1i32);
            for r in 0..shortlist {
                if fy[b * v + r] > best.0 { best = (fy[b * v + r], r as i32); }
            }
            for &r in &[9001usize, 9500, 11000, 12287] {
                if fy[b * v + r] > best.0 { best = (fy[b * v + r], r as i32); }
            }
            assert_eq!(gi[b * 3], best.1, "m3_k3072 beam={b} top1 mismatch got {:?} exp {:?}", &gi[b * 3..b * 3 + 3], best);
            assert!((gv[b * 3] - best.0).abs() < 1e-3, "m3_k3072 beam={b} val mismatch");
        }
    }

    // 2. mtp_pack_3beam + mtp_unpack_3beam
    {
        let dim = 256usize;
        let prev_ids = [101i32, 202, 303];
        let last_h: Vec<f32> = (0..dim).map(|i| i as f32 * 0.25).collect();
        let d_prev = DevBuf::from_slice(&prev_ids).unwrap();
        let d_h = DevBuf::from_slice(&last_h).unwrap();
        let d_bt = DevBuf::<i32>::alloc_zeroed(3).unwrap();
        let d_bh = DevBuf::<f32>::alloc_zeroed(3 * dim).unwrap();
        k.mtp_pack_3beam(d_prev.as_u64(), d_h.as_u64(), d_bt.as_u64(), d_bh.as_u64(), dim as i32, &st).unwrap();
        let in_ids = [10i32, 11, 12, 20, 21, 22, 30, 31, 32];
        let in_vals = [9.0f32, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let d_ii = DevBuf::from_slice(&in_ids).unwrap();
        let d_iv = DevBuf::from_slice(&in_vals).unwrap();
        let d_oi = DevBuf::<i32>::alloc_zeroed(3).unwrap();
        let d_ov = DevBuf::<f32>::alloc_zeroed(3).unwrap();
        let d_fc = DevBuf::from_slice(&[-1i32; 3]).unwrap();
        k.mtp_unpack_3beam(d_ii.as_u64(), d_iv.as_u64(), d_oi.as_u64(), d_ov.as_u64(), d_fc.as_u64(), &st).unwrap();
        st.synchronize().unwrap();
        let (mut bt, mut bh, mut oi, mut ov, mut fc) = ([0i32; 3], vec![0.0f32; 3 * dim], [0i32; 3], [0.0f32; 3], [0i32; 3]);
        d_bt.copy_to_host(&mut bt).unwrap();
        d_bh.copy_to_host(&mut bh).unwrap();
        d_oi.copy_to_host(&mut oi).unwrap();
        d_ov.copy_to_host(&mut ov).unwrap();
        d_fc.copy_to_host(&mut fc).unwrap();
        assert_eq!(bt, prev_ids);
        for b in 0..3 {
            assert_eq!(&bh[b * dim..(b + 1) * dim], &last_h[..]);
        }
        assert_eq!(oi, [10, 11, 12]);
        assert_eq!(ov, [9.0, 8.0, 7.0]);
        assert_eq!(fc, [20, 21, 30]);
    }

    // 3. Hybrid tree stride-3 d_fork0_cont at N=8, 10, 12
    {
        let ids: Vec<i32> = vec![10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42];
        let vals: Vec<f32> = vec![5.0, 4.9, 1.0, 5.0, 4.8, 1.0, 5.0, 4.7, 1.0, 5.0, 4.6, 1.0];
        let fc9 = [701i32, 702, 703, 711, -1, -1, 721, -1, -1];
        let d_ids = DevBuf::from_slice(&ids).unwrap();
        let d_vals = DevBuf::from_slice(&vals).unwrap();
        let d_fc = DevBuf::from_slice(&fc9).unwrap();
        let d_sl0 = DevBuf::from_slice(&[0i32]).unwrap();
        let d_so0 = DevBuf::from_slice(&[0i32]).unwrap();
        let d_vtok = DevBuf::<i32>::alloc_zeroed(16).unwrap();
        let d_ctrl = DevBuf::from_slice(&[DevStepCtrl::default()]).unwrap();
        let mut vt = [0i32; 16];
        let mut ctrl = [DevStepCtrl::default()];

        // N=12, k_mtp=4, no suffix (Iter-15):
        // [0, 10, 20, 30, 40, 11(p=0), 701(p=5), 21(p=1), 711(p=7), 12(p=0), 703(p=9), 31(p=2)]
        k.build_hybrid_tree(12, 0, d_ids.as_u64(), d_vals.as_u64(), 4, 0, d_sl0.as_u64(), d_so0.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
        st.synchronize().unwrap();
        d_vtok.copy_to_host(&mut vt).unwrap();
        d_ctrl.copy_to_host(&mut ctrl).unwrap();
        assert_eq!(&vt[..12], &[0, 10, 20, 30, 40, 11, 701, 21, 711, 12, 703, 31], "N=12 stride-3 failed: {:?}", &vt[..12]);
        assert_eq!(&ctrl[0].tree_parents[..12], &[-1, 0, 1, 2, 3, 0, 5, 1, 7, 0, 9, 2]);

        // N=10, k_mtp=3, no suffix (Iter-15): fork0_alt (702) deferred after fork0_r2 + cont0_r2
        k.build_hybrid_tree(10, 0, d_ids.as_u64(), d_vals.as_u64(), 3, 0, d_sl0.as_u64(), d_so0.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
        st.synchronize().unwrap();
        d_vtok.copy_to_host(&mut vt).unwrap();
        assert_eq!(&vt[..10], &[0, 10, 20, 30, 11, 701, 21, 711, 12, 703], "N=10 stride-3 failed: {:?}", &vt[..10]);
    }
}

#[test]
fn test_iter14_compact_n4_n5_n6_stride3_2beam() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();

    // Stride-3 2-beam unpack writes [in_ids[3], in_ids[4], -1] at fc[(d-1)*3..]
    let beam_ids = [10i32, 11, 12, 701, 702, 703];
    let beam_vals = [5.0f32, 4.9, 1.0, 4.0, 3.0, 2.0];
    let d_b_ids = DevBuf::from_slice(&beam_ids).unwrap();
    let d_b_vals = DevBuf::from_slice(&beam_vals).unwrap();
    let d_out_i = DevBuf::<i32>::alloc_zeroed(3).unwrap();
    let d_out_v = DevBuf::<f32>::alloc_zeroed(3).unwrap();
    let d_fc = DevBuf::from_slice(&[-1i32; 9]).unwrap();
    k.mtp_unpack_2beam_d1(d_b_ids.as_u64(), d_b_vals.as_u64(), d_out_i.as_u64(), d_out_v.as_u64(), d_fc.as_u64(), &st).unwrap();
    // d=2 writes offset 3 (12 bytes) -> [711, 712, -1]
    let beam_ids2 = [20i32, 21, 22, 711, 712, 713];
    let d_b_ids2 = DevBuf::from_slice(&beam_ids2).unwrap();
    k.mtp_unpack_2beam_d1(d_b_ids2.as_u64(), d_b_vals.as_u64(), d_out_i.as_u64(), d_out_v.as_u64(), d_fc.as_u64() + 12, &st).unwrap();
    st.synchronize().unwrap();
    let mut h_fc = [0i32; 9];
    d_fc.copy_to_host(&mut h_fc).unwrap();
    assert_eq!(h_fc, [701, 702, -1, 711, 712, -1, -1, -1, -1]);

    // Hybrid trees at N=4, 5, 6 (K_mtp=2, 3) with stride-3 2-beam d_fork0_cont
    let ids = [10i32, 11, 12, 20, 21, 22, 30, 31, 32];
    let vals = [5.0f32, 4.9, 1.0, 5.0, 4.8, 1.0, 5.0, 4.7, 1.0];
    let sfx = [900i32, 901, 902];
    let d_ids = DevBuf::from_slice(&ids).unwrap();
    let d_vals = DevBuf::from_slice(&vals).unwrap();
    let d_sfx = DevBuf::from_slice(&sfx).unwrap();
    let d_sl0 = DevBuf::from_slice(&[0i32]).unwrap();
    let d_sl3 = DevBuf::from_slice(&[3i32]).unwrap();
    let d_so2 = DevBuf::from_slice(&[2i32]).unwrap();
    let d_vtok = DevBuf::<i32>::alloc_zeroed(16).unwrap();
    let d_ctrl = DevBuf::from_slice(&[DevStepCtrl::default()]).unwrap();
    let mut vt = [0i32; 16];

    // N=4, K_mtp=2, no suffix: [0, 10, 20, 11] (keeps p0, p1 + fork0)
    k.build_hybrid_tree(4, 0, d_ids.as_u64(), d_vals.as_u64(), 2, 0, d_sl0.as_u64(), d_sl0.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..4], &[0, 10, 20, 11], "N=4 K=2 no-suf failed: {:?}", &vt[..4]);

    // N=4, K_mtp=3, suf_l=3 (2-gram, Iter-15): full primary chain [0, 10, 20, 30]
    k.build_hybrid_tree(4, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_sl3.as_u64(), d_so2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..4], &[0, 10, 20, 30], "N=4 K=3 2-gram failed: {:?}", &vt[..4]);

    // N=5, K_mtp=3, no suffix: [0, 10, 20, 30, 11] (keeps p0, p1, p2 + fork0)
    k.build_hybrid_tree(5, 0, d_ids.as_u64(), d_vals.as_u64(), 3, 0, d_sl0.as_u64(), d_sl0.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..5], &[0, 10, 20, 30, 11], "N=5 K=3 no-suf failed: {:?}", &vt[..5]);

    // N=5, K_mtp=2, suf_l=3 (2-gram, Iter-15): prim [10,20] + fork0(11) + cont0(701) (prob0<0.85)
    k.build_hybrid_tree(5, 0, d_ids.as_u64(), d_vals.as_u64(), 2, d_sfx.as_u64(), d_sl3.as_u64(), d_so2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..5], &[0, 10, 20, 11, 701], "N=5 K=2 2-gram failed: {:?}", &vt[..5]);

    // N=6, K_mtp=3, no suffix: [0, 10, 20, 30, 11, 701] (keeps p0,p1,p2 + fork0 + cont0)
    k.build_hybrid_tree(6, 0, d_ids.as_u64(), d_vals.as_u64(), 3, 0, d_sl0.as_u64(), d_sl0.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..6], &[0, 10, 20, 30, 11, 701], "N=6 K=3 no-suf failed: {:?}", &vt[..6]);

    // N=6, K_mtp=3, suf_l=3 (2-gram, Iter-15): prob0<0.85 -> [0, 10, 20, 30, 11, 701]
    k.build_hybrid_tree(6, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_sl3.as_u64(), d_so2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..6], &[0, 10, 20, 30, 11, 701], "N=6 K=3 2-gram failed: {:?}", &vt[..6]);
}

#[test]
#[ignore]
fn bench_iter13_all_kernels() {
    let dev = HipDevice::init(0).unwrap();
    let (free_b, _) = dev.mem_info().unwrap();
    println!("\n=== Iter-13 Microbenches (GPU free: {:.1} MiB) ===", free_b as f64 / (1024.0 * 1024.0));
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let (ev0, ev1) = (HipEvent::new().unwrap(), HipEvent::new().unwrap());
    let mut rng = Rng(0x1313_AAAA_BBBB_CCCC);

    // 1. xpose_relu2_fwht_q8_b16_pipe vs old xpose_b16 / relu2_fwht_q8_2t (cold 3072x5248)
    {
        let (k_dim, n_dim, max_m) = (3072usize, 5248usize, 16usize);
        let w = repack_w32(WeightFmt::S8K, &make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng), n_dim, k_dim);
        let d_w = DevBuf::from_slice(&w).unwrap();
        let d_x = DevBuf::from_slice(&(0..max_m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
        let d_yq0 = DevBuf::<i8>::alloc_zeroed(max_m * n_dim).unwrap();
        let d_yq1 = DevBuf::<i8>::alloc_zeroed(max_m * n_dim).unwrap();
        let d_yd0 = DevBuf::<f32>::alloc_zeroed(max_m * (n_dim / 64)).unwrap();
        let d_yd1 = DevBuf::<f32>::alloc_zeroed(max_m * (n_dim / 64)).unwrap();
        let qo = SkQ8ActScratch { q0: d_yq0.as_u64(), q1: d_yq1.as_u64(), d0: d_yd0.as_u64(), d1: d_yd1.as_u64(), cap_elems: max_m * n_dim };
        k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, k_dim as i32, true, &st).unwrap();
        println!("\n--- xpose_relu2_fwht_q8 K={k_dim} N={n_dim} (2T->1T, warm L2) ---");
        for &m in &[2i32, 3, 4, 6, 8, 12, 16] {
            let us_old = time_us(&st, &ev0, &ev1, 6, 40, || {
                k.linear_s8k_w32_xpose_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, &qo, 0, m, 7.0, true, true, false, &st).unwrap();
            });
            let us_pipe = time_us(&st, &ev0, &ev1, 6, 40, || {
                k.linear_s8k_w32_xpose_relu2_fwht_q8_pipe(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, &qo, 0, m, 7.0, true, true, false, &st).unwrap();
            });
            let s_r2 = if m <= 4 {
                time_us(&st, &ev0, &ev1, 6, 40, || {
                    k.linear_s8k_w32_preq_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, &qo, 0, m, 7.0, true, true, false, &st).unwrap();
                })
            } else {
                0.0
            };
            println!("  M={m:2}: old_xpose={us_old:5.1}  pipe_xpose={us_pipe:5.1} ({:.2}x)  cur_preq={s_r2:5.1}", us_old / us_pipe);
        }
    }

    // 2. Fused pro_gate vs separate (K=3072, latent=768, E=512)
    {
        let (k_dim, latent, e_tot, max_m) = (3072usize, 768usize, 512usize, 27usize);
        let d_wd = DevBuf::from_slice(&repack_w32(WeightFmt::S8K, &make_synthetic_sk_matrix(WeightFmt::S8K, latent, k_dim, &mut rng), latent, k_dim)).unwrap();
        let wf32: Vec<f32> = (0..e_tot * k_dim).map(|_| rng.next_f32(-0.05, 0.05)).collect();
        let mut wraw = vec![0u8; e_tot * k_dim * 4];
        for (dst, &f) in wraw.chunks_exact_mut(4).zip(wf32.iter()) { dst.copy_from_slice(&f.to_le_bytes()); }
        assert!(pack_f32_to_bf16x2_inplace(&mut wraw, e_tot, k_dim));
        let d_wg = DevBuf::from_slice(&wraw).unwrap();
        let d_x = DevBuf::from_slice(&(0..max_m * k_dim).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<f32>>()).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
        let d_zt = DevBuf::<f32>::alloc_zeroed(max_m * latent).unwrap();
        let d_zr = DevBuf::<f32>::alloc_zeroed(max_m * latent).unwrap();
        let d_g = DevBuf::<f32>::alloc_zeroed(max_m * e_tot).unwrap();
        k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, k_dim as i32, true, &st).unwrap();
        println!("\n--- Fused pro_gate K={k_dim} latent={latent} E={e_tot} (2T) ---");
        for &m in &[6i32, 8, 10, 12, 27] {
            let us_sep = time_us(&st, &ev0, &ev1, 8, 50, || {
                k.linear_sk_preq_w32(WeightFmt::S8K, d_wd.as_u64(), latent as i32, k_dim as i32, &q8, d_zt.as_u64(), m, true, true, &st).unwrap();
                k.fwht64_f32(d_zt.as_u64(), d_zr.as_u64(), m, latent as i32, &st).unwrap();
                k.linear_bf16x2_wmma(d_wg.as_u64(), e_tot as i32, k_dim as i32, d_x.as_u64(), d_g.as_u64(), m, &st).unwrap();
            });
            let us_fus = time_us(&st, &ev0, &ev1, 8, 50, || {
                k.moe_pro_down_fwht_and_gate_w32(d_wd.as_u64(), latent as i32, k_dim as i32, &q8, d_zr.as_u64(), true, d_wg.as_u64(), e_tot as i32, d_x.as_u64(), d_g.as_u64(), m, true, &st).unwrap();
            });
            println!("  M={m:2}: separate={us_sep:5.1} us  fused={us_fus:5.1} us  ({:.2}x)", us_sep / us_fus);
        }
    }

    // 3. MoE W32 mode=6 (eff_wmma==6, b16-only, 3 launches) vs mode=2 at tc=8, 12, 27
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
            if free_now < arena_b + 64 * 1024 * 1024 { continue; }
            let mut arena_w32 = vec![0u8; arena_b];
            let pw1 = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
            let pw2 = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
            let mut descs = Vec::with_capacity(e_tot);
            for eid in 0..e_tot {
                if eid < e_gpu {
                    let base = eid * exp_b;
                    arena_w32[base..base + w1_b].copy_from_slice(&pw1);
                    arena_w32[base + w1_b..base + exp_b].copy_from_slice(&pw2);
                    assert!(repack_sk_expert_w32(fmt, &mut arena_w32[base..base + exp_b], 0, w1_b, latent, inter));
                    descs.push(GpuExpertDescDev { w1_off: base as u64, w2_off: (base + w1_b) as u64, w1_scale_off: 0, w2_scale_off: 0, code: fmt as u8, resident: 1, layout_flags: 1, pad: 0 });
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
            println!("\n--- MoE W32 {fmt:?} mode=6 (b16-only, 3 launches) vs mode=2 (split) [E_gpu=64, 1T] ---");
            for &tc in &[8usize, 12, 27] {
                let p = tc * topk;
                let mut topk_idx = vec![0i32; p];
                let topk_w = vec![0.125f32; p];
                for i in 0..p {
                    let r = (rng.next_u64() % 100) as usize;
                    topk_idx[i] = if r < 35 { (rng.next_u64() as usize % 8) as i32 }
                                  else if r < 70 { (rng.next_u64() as usize % e_gpu) as i32 }
                                  else { (e_gpu + (rng.next_u64() as usize % (e_tot - e_gpu))) as i32 };
                }
                let d_ti = DevBuf::from_slice(&topk_idx).unwrap();
                let d_tw = DevBuf::from_slice(&topk_w).unwrap();
                let m2 = time_us(&st, &ev0, &ev1, 5, 30, || {
                    k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, false, true, true, false, false, Some(2), &st).unwrap();
                });
                let m6 = time_us(&st, &ev0, &ev1, 5, 30, || {
                    k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, false, true, true, false, false, Some(6), &st).unwrap();
                });
                println!("  tc={tc:2}: mode2={m2:6.1} us  mode6={m6:6.1} us  ({:.2}x)", m2 / m6);
            }
        }
    }
}
