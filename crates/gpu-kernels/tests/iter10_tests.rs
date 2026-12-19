// Iteration-10 Step 1 unit tests (< 48 MB VRAM) & microbenches (< 512 MB VRAM while :8080 is live).
// Covers:
// 1. MoE W32: 64-bit moe_arena_ptr (arena==0 + full device ptrs), cv1 restored, low-VGPR cv2 (eff_wmma_i=3),
//    fused_zq8 tc<=32, gy_b32=0 for tc<=32, determinism & parity vs native + eff_wmma_i=2 vs 3 bench.
// 2. S8_K_W32 xpose WMMA (shfl & wave-private LDS, KC=512/1024, b16/b32) + fused xpose_relu2_fwht_q8_b16.
// 3. GDP single-launch fused tree scan + RMSNorm(d_v=128)*silu(og) (w32 vs w16 vs unfused).
// 4. k_build_hybrid_tree updated strong_suf & root-priority 2-beam non-strong_suf rules.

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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn reduce_pairs_host(y_pairs: &[f32], topk_idx: &[i32], topk_w: &[f32], tc: usize, topk: usize, e_gpu: usize, latent: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; tc * latent];
    for t in 0..tc {
        for s in 0..topk {
            let eid = topk_idx[t * topk + s];
            if eid >= 0 && (eid as usize) < e_gpu {
                let w = topk_w[t * topk + s];
                let p = t * topk + s;
                for c in 0..latent {
                    out[t * latent + c] += w * y_pairs[p * latent + c];
                }
            }
        }
    }
    out
}

fn cpu_silu_rmsnorm_128(o: &[f32], og: &[f32], nw: &[f32], t: usize, h_v: usize, og_stride: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; t * h_v * 128];
    for ti in 0..t {
        for hi in 0..h_v {
            let base = (ti * h_v + hi) * 128;
            let og_base = ti * og_stride + hi * 128;
            let mut ss = 0.0f32;
            for d in 0..128 {
                let g = og[og_base + d];
                let sg = g / (1.0 + (-g).exp());
                let v = o[base + d] * sg;
                out[base + d] = v;
                ss += v * v;
            }
            let inv = 1.0 / (ss / 128.0 + eps).sqrt();
            for d in 0..128 {
                out[base + d] = out[base + d] * inv * nw[hi * 128 + d];
            }
        }
    }
    out
}

#[test]
fn test_iter10_moe_w32_cv2_ptr64_and_zq8_tc32_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1001_CAFE_BABE_2026);

    let (e_tot, e_gpu, topk, latent, inter, max_tc) = (16usize, 10usize, 4usize, 256usize, 512usize, 32usize);
    let max_p = max_tc * topk;

    for &fmt in &[WeightFmt::S2K, WeightFmt::S3K] {
        let sb_b = fmt.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb_b;
        let w2_b = latent * (inter / 256) * sb_b;
        let exp_b = w1_b + w2_b;
        let mut arena_nat = vec![0u8; e_gpu * exp_b];
        let mut arena_w32 = vec![0u8; e_gpu * exp_b];
        let mut descs_nat = Vec::with_capacity(e_tot);
        let mut descs_w32 = Vec::with_capacity(e_tot);
        for eid in 0..e_tot {
            if eid < e_gpu {
                let w1 = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
                let w2 = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
                let base = eid * exp_b;
                arena_nat[base..base + w1_b].copy_from_slice(&w1);
                arena_nat[base + w1_b..base + exp_b].copy_from_slice(&w2);
                arena_w32[base..base + exp_b].copy_from_slice(&arena_nat[base..base + exp_b]);
                assert!(repack_sk_expert_w32(fmt, &mut arena_w32[base..base + exp_b], 0, w1_b, latent, inter));
                descs_nat.push(GpuExpertDescDev {
                    w1_off: base as u64, w2_off: (base + w1_b) as u64,
                    w1_scale_off: 0, w2_scale_off: 0,
                    code: fmt as u8, resident: 1, layout_flags: 0, pad: 0,
                });
                descs_w32.push(GpuExpertDescDev { layout_flags: 1, ..descs_nat[eid] });
            } else {
                let d = GpuExpertDescDev {
                    w1_off: 0, w2_off: 0, w1_scale_off: 0, w2_scale_off: 0,
                    code: fmt as u8, resident: 0, layout_flags: 0, pad: 0,
                };
                descs_nat.push(d);
                descs_w32.push(d);
            }
        }
        let d_anat = DevBuf::from_slice(&arena_nat).unwrap();
        let d_aw32 = DevBuf::from_slice(&arena_w32).unwrap();
        let d_dnat = DevBuf::from_slice(&descs_nat).unwrap();
        // Full 64-bit device pointers with arena == 0 (verifies moe_arena_ptr UB-free addressing!)
        let descs_ptr64: Vec<GpuExpertDescDev> = descs_w32.iter().map(|d| {
            if d.resident == 1 {
                GpuExpertDescDev {
                    w1_off: d_aw32.as_u64() + d.w1_off,
                    w2_off: d_aw32.as_u64() + d.w2_off,
                    ..*d
                }
            } else {
                *d
            }
        }).collect();
        let d_dw32_ptr64 = DevBuf::from_slice(&descs_ptr64).unwrap();

        let z_all: Vec<f32> = (0..max_tc * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_z = DevBuf::from_slice(&z_all).unwrap();
        let d_groups = DevBuf::<GpuActiveGroup>::alloc_zeroed(e_tot).unwrap();
        let d_tids = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
        let d_pw = DevBuf::<f32>::alloc_zeroed(max_p).unwrap();
        let d_opid = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
        let d_yp_ref = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
        let d_yp_got = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
        let d_yp_got2 = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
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

        // Craft tc=12 & tc=32 to hit cv==1, cv==2, cv in 3..=16, and cv>=17 simultaneously!
        for &tc in &[6usize, 12, 27, 32] {
            let p = tc * topk;
            let mut topk_idx = vec![0i32; p];
            let mut topk_w = vec![0.0f32; p];
            for t in 0..tc {
                for s in 0..topk {
                    let eid = match (tc, s) {
                        (_, 0) if t == 0 => 0,             // expert 0: cv == 1 (cv1!)
                        (_, 1) if t < 2 => 1,              // expert 1: cv == 2 (cv2!)
                        (_, 2) if t < 4 => 2,              // expert 2: cv == 4 (b16!)
                        (32, 3) => if t < 20 { 3 } else { 4 + (t % 5) }, // expert 3: cv==20 (b16, gy_b32=0!)
                        (27, 3) => if t < 18 { 3 } else { 4 + (t % 5) }, // expert 3: cv==18 (b16, gy_b32=0!)
                        _ => 4 + ((t + s) % 6),
                    } as i32;
                    topk_idx[t * topk + s] = eid;
                    topk_w[t * topk + s] = rng.next_f32(0.05, 0.5);
                }
            }
            let d_ti = DevBuf::from_slice(&topk_idx).unwrap();
            let d_tw = DevBuf::from_slice(&topk_w).unwrap();
            for &two_term in &[false, true] {
                for &mode in &[2i32, 3i32] {
                    k.gpu_moe_grouped_w32_mode(
                        fmt, d_anat.as_u64(), d_dnat.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                        &mk_bufs(d_yp_ref.as_u64()), d_zout.as_u64(),
                        tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32,
                        7.0, true, two_term, false, false, false, false, None, &st,
                    ).unwrap();
                    k.gpu_moe_grouped_w32_mode(
                        fmt, 0u64, d_dw32_ptr64.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                        &mk_bufs(d_yp_got.as_u64()), d_zout.as_u64(),
                        tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32,
                        7.0, true, two_term, true, true, false, false, Some(mode), &st,
                    ).unwrap();
                    k.gpu_moe_grouped_w32_mode(
                        fmt, 0u64, d_dw32_ptr64.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                        &mk_bufs(d_yp_got2.as_u64()), d_zout.as_u64(),
                        tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32,
                        7.0, true, two_term, true, true, false, false, Some(mode), &st,
                    ).unwrap();
                    st.synchronize().unwrap();

                    if mode == 3 {
                        let mut cnt = [0i32; 4];
                        d_cnt.copy_to_host(&mut cnt).unwrap();
                        assert!(cnt[1] >= 1 && cnt[3] >= 1 && cnt[2] >= 1, "expected cv1+cv2+wmma_b16 active at tc={tc}: {cnt:?}");
                    }

                    let (mut yp_r, mut yp_g, mut yp_g2) = (vec![0.0f32; p * latent], vec![0.0f32; p * latent], vec![0.0f32; p * latent]);
                    d_yp_ref.copy_to_host(&mut yp_r).unwrap();
                    d_yp_got.copy_to_host(&mut yp_g).unwrap();
                    d_yp_got2.copy_to_host(&mut yp_g2).unwrap();
                    let o_r = reduce_pairs_host(&yp_r, &topk_idx, &topk_w, tc, topk, e_gpu, latent);
                    let o_g = reduce_pairs_host(&yp_g, &topk_idx, &topk_w, tc, topk, e_gpu, latent);
                    let o_g2 = reduce_pairs_host(&yp_g2, &topk_idx, &topk_w, tc, topk, e_gpu, latent);
                    assert_eq!(max_abs_diff(&o_g, &o_g2), 0.0, "non-deterministic MoE mode={mode} {fmt:?} tc={tc} 2t={two_term}");
                    let cos = cosine_sim(&o_r, &o_g);
                    let diff = max_abs_diff(&o_r, &o_g);
                    assert!(cos >= 0.999999 && diff <= 2e-3, "MoE ptr64 mode={mode} {fmt:?} tc={tc} 2t={two_term}: cos={cos} diff={diff}");
                }
            }
        }
    }
}

#[test]
fn test_iter10_linear_xpose_and_fused_relu2_fwht_q8_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1002_DEAD_BEEF_4321);

    let max_m = 32usize;
    for &(k_dim, n_dim) in &[(768usize, 3072usize), (256usize, 5632usize), (256usize, 12512usize)] {
        let ng = k_dim / 64;
        let d_x = DevBuf::from_slice(&(0..max_m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
        let mut w_w32 = make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng);
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_w32, n_dim, k_dim));
        let d_w = DevBuf::from_slice(&w_w32).unwrap();
        let d_y_ref = DevBuf::<f32>::alloc_zeroed(max_m * n_dim).unwrap();
        let d_y_got = DevBuf::<f32>::alloc_zeroed(max_m * n_dim).unwrap();

        for &two_term in &[false, true] {
            k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, k_dim as i32, two_term, &st).unwrap();
            for &m in &[6usize, 8, 12, 16] {
                k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_y_ref.as_u64(), m as i32, two_term, 8, &st).unwrap();
                for &var in &[17u32, 18, 19, 20] {
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_y_got.as_u64(), m as i32, two_term, var, &st).unwrap();
                    st.synchronize().unwrap();
                    let (mut hr, mut hg) = (vec![0.0f32; m * n_dim], vec![0.0f32; m * n_dim]);
                    d_y_ref.copy_to_host(&mut hr).unwrap();
                    d_y_got.copy_to_host(&mut hg).unwrap();
                    let cos = cosine_sim(&hr, &hg);
                    let diff = max_abs_diff(&hr, &hg);
                    assert!(cos >= 0.999999 && diff <= 2e-3, "xpose var={var} K={k_dim} N={n_dim} M={m} 2t={two_term}: cos={cos} diff={diff}");
                }
            }
            for &m in &[17usize, 27, 32] {
                k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_y_ref.as_u64(), m as i32, two_term, 7, &st).unwrap();
                for &var in &[21u32, 22, 23] {
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_y_got.as_u64(), m as i32, two_term, var, &st).unwrap();
                    st.synchronize().unwrap();
                    let (mut hr, mut hg) = (vec![0.0f32; m * n_dim], vec![0.0f32; m * n_dim]);
                    d_y_ref.copy_to_host(&mut hr).unwrap();
                    d_y_got.copy_to_host(&mut hg).unwrap();
                    let cos = cosine_sim(&hr, &hg);
                    let diff = max_abs_diff(&hr, &hg);
                    assert!(cos >= 0.999999 && diff <= 2e-3, "xpose var={var} K={k_dim} N={n_dim} M={m} 2t={two_term}: cos={cos} diff={diff}");
                }
            }
            if n_dim % 64 != 0 {
                continue;
            }
            // Fused xpose_relu2_fwht_q8_b16 (M=6, 8)
            let ng_o = n_dim / 64;
            let d_yq0_r = DevBuf::<i8>::alloc_zeroed(8 * n_dim).unwrap();
            let d_yq1_r = DevBuf::<i8>::alloc_zeroed(8 * n_dim).unwrap();
            let d_yd0_r = DevBuf::<f32>::alloc_zeroed(8 * ng_o).unwrap();
            let d_yd1_r = DevBuf::<f32>::alloc_zeroed(8 * ng_o).unwrap();
            let d_yq0_g = DevBuf::<i8>::alloc_zeroed(8 * n_dim).unwrap();
            let d_yq1_g = DevBuf::<i8>::alloc_zeroed(8 * n_dim).unwrap();
            let d_yd0_g = DevBuf::<f32>::alloc_zeroed(8 * ng_o).unwrap();
            let d_yd1_g = DevBuf::<f32>::alloc_zeroed(8 * ng_o).unwrap();
            let qo_r = SkQ8ActScratch { q0: d_yq0_r.as_u64(), q1: d_yq1_r.as_u64(), d0: d_yd0_r.as_u64(), d1: d_yd1_r.as_u64(), cap_elems: 8 * n_dim };
            let qo_g = SkQ8ActScratch { q0: d_yq0_g.as_u64(), q1: d_yq1_g.as_u64(), d0: d_yd0_g.as_u64(), d1: d_yd1_g.as_u64(), cap_elems: 8 * n_dim };
            for &m in &[6usize, 8] {
                k.linear_s8k_w32_preq_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, &qo_r, d_y_ref.as_u64(), m as i32, 7.0, true, two_term, two_term, &st).unwrap();
                k.linear_s8k_w32_xpose_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, &qo_g, d_y_got.as_u64(), m as i32, 7.0, true, two_term, two_term, &st).unwrap();
                st.synchronize().unwrap();
                let (mut r0, mut g0) = (vec![0i8; m * n_dim], vec![0i8; m * n_dim]);
                let (mut dr, mut dg) = (vec![0.0f32; m * ng_o], vec![0.0f32; m * ng_o]);
                d_yq0_r.copy_to_host(&mut r0).unwrap();
                d_yq0_g.copy_to_host(&mut g0).unwrap();
                d_yd0_r.copy_to_host(&mut dr).unwrap();
                d_yd0_g.copy_to_host(&mut dg).unwrap();
                let mut fr = vec![0.0f32; m * n_dim];
                let mut fg = vec![0.0f32; m * n_dim];
                for i in 0..m * n_dim {
                    fr[i] = r0[i] as f32 * dr[i / 64];
                    fg[i] = g0[i] as f32 * dg[i / 64];
                }
                let cos = cosine_sim(&fr, &fg);
                assert!(cos >= 0.9999, "xpose_relu2_fwht_q8 K={k_dim} N={n_dim} M={m} 2t={two_term}: cos={cos}");
            }
        }
    }
}

#[test]
fn test_iter10_gdp_gated_tree_dv128_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1003_AAAA_5555_1234);

    let (h_qk, h_v, k_hh, d_k, d_v) = (4usize, 8usize, 3usize, 128usize, 128usize);
    let logit_stride = h_v * (k_hh + 1);
    let og_stride = h_v * d_v;
    let s_elems = h_v * d_v * d_k;
    let dt_bias: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let a_log: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-2.0, 0.2)).collect();
    let norm_w: Vec<f32> = (0..h_v * d_v).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let s_init: Vec<f32> = (0..s_elems).map(|_| rng.next_f32(-0.1, 0.1)).collect();
    let d_dtb = DevBuf::from_slice(&dt_bias).unwrap();
    let d_alog = DevBuf::from_slice(&a_log).unwrap();
    let d_nw = DevBuf::from_slice(&norm_w).unwrap();
    let parents12 = [-1i32, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 9];

    for &t in &[6usize, 12] {
        let q: Vec<f32> = (0..t * h_qk * d_k).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let kk: Vec<f32> = (0..t * h_qk * k_hh * d_k).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let vv: Vec<f32> = (0..t * h_v * k_hh * d_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let dl: Vec<f32> = (0..t * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let og: Vec<f32> = (0..t * og_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let (d_q, d_kb, d_vb) = (DevBuf::from_slice(&q).unwrap(), DevBuf::from_slice(&kk).unwrap(), DevBuf::from_slice(&vv).unwrap());
        let (d_dl, d_og) = (DevBuf::from_slice(&dl).unwrap(), DevBuf::from_slice(&og).unwrap());
        let d_s_ref = DevBuf::from_slice(&s_init).unwrap();
        let d_o_raw = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
        let d_br_ref = DevBuf::<f32>::alloc_zeroed(t * s_elems).unwrap();
        let d_ck_ref = DevBuf::<f32>::alloc_zeroed(4 * s_elems).unwrap();
        let [plo, phi] = pack_tree_parents_u64x2(&parents12[..t]);

        k.gdp_recurrent_scan_tree_t16(
            d_q.as_u64(), d_kb.as_u64(), d_vb.as_u64(),
            d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(),
            d_s_ref.as_u64(), d_o_raw.as_u64(), d_br_ref.as_u64(),
            t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
            logit_stride as i32, true, -4.0, d_ck_ref.as_u64(), s_elems, 4, plo, phi, 0, &st,
        ).unwrap();
        st.synchronize().unwrap();
        let mut h_raw = vec![0.0f32; t * og_stride];
        let mut h_s_ref = vec![0.0f32; s_elems];
        let mut h_ck_ref = vec![0.0f32; 4 * s_elems];
        d_o_raw.copy_to_host(&mut h_raw).unwrap();
        d_s_ref.copy_to_host(&mut h_s_ref).unwrap();
        d_ck_ref.copy_to_host(&mut h_ck_ref).unwrap();
        let h_o_ref = cpu_silu_rmsnorm_128(&h_raw, &og, &norm_w, t, h_v, og_stride, 1e-6);

        for &use_w32 in &[false, true] {
            let d_s_got = DevBuf::from_slice(&s_init).unwrap();
            let d_o_got = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
            let d_br_got = DevBuf::<f32>::alloc_zeroed(t * s_elems).unwrap();
            let d_ck_got = DevBuf::<f32>::alloc_zeroed(4 * s_elems).unwrap();
            k.gdp_recurrent_scan_gated_tree_t16_variant(
                d_q.as_u64(), d_kb.as_u64(), d_vb.as_u64(),
                d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(),
                d_s_got.as_u64(), d_o_got.as_u64(), 0, d_br_got.as_u64(), d_og.as_u64(), d_nw.as_u64(),
                t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
                logit_stride as i32, og_stride as i32, true, -4.0, 1e-6,
                d_ck_got.as_u64(), s_elems, 4, plo, phi, 0, use_w32, &st,
            ).unwrap();
            st.synchronize().unwrap();
            let mut h_o_got = vec![0.0f32; t * og_stride];
            let mut h_s_got = vec![0.0f32; s_elems];
            let mut h_ck_got = vec![0.0f32; 4 * s_elems];
            d_o_got.copy_to_host(&mut h_o_got).unwrap();
            d_s_got.copy_to_host(&mut h_s_got).unwrap();
            d_ck_got.copy_to_host(&mut h_ck_got).unwrap();
            let diff_o = max_abs_diff(&h_o_ref, &h_o_got);
            let diff_s = max_abs_diff(&h_s_ref, &h_s_got);
            let diff_ck = max_abs_diff(&h_ck_ref, &h_ck_got);
            assert!(diff_o <= 1e-5 && diff_s <= 1e-6 && diff_ck <= 1e-6, "dv128 tree w32={use_w32} T={t}: o={diff_o:.2e} s={diff_s:.2e} ck={diff_ck:.2e}");
        }
    }
}

#[test]
fn test_iter10_hybrid_tree_root_priority_2beam() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();

    // Step 0 has HIGHER prob0 (0.80 < 0.94) than step 2 (0.40) -> new root-priority rule must STILL pick root fork0 (11) + fork0_cont (701, 702)!
    let ids: Vec<i32> = vec![10, 11, 12, 20, 21, 22, 30, 31, 32];
    let vals: Vec<f32> = vec![5.0, 3.0, 1.0, 5.0, 4.9, 1.0, 5.0, 5.0, 4.9];
    let sfx: Vec<i32> = vec![900, 901, 902, 903, 904];
    let d_ids = DevBuf::from_slice(&ids).unwrap();
    let d_vals = DevBuf::from_slice(&vals).unwrap();
    let d_sfx = DevBuf::from_slice(&sfx).unwrap();
    let d_fc = DevBuf::from_slice(&[701i32, -1, -1, 702, -1, -1]).unwrap();
    let d_vtok = DevBuf::<i32>::alloc_zeroed(16).unwrap();
    let d_ctrl = DevBuf::from_slice(&[DevStepCtrl::default()]).unwrap();

    // 1. (suf_ctx=4, suf_l=3) -> Iter-15 3..5-gram sibling branch (NOT strong_suf): prim [10,20,30] + suf [900,901] + fork0(11) + cont0(701)
    let d_sl3 = DevBuf::from_slice(&[3i32]).unwrap();
    let d_so4 = DevBuf::from_slice(&[4i32]).unwrap();
    k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_sl3.as_u64(), d_so4.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    let mut vt = [0i32; 16];
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..8], &[0, 10, 20, 30, 900, 901, 11, 701], "Iter-15 (4,3) sibling branch failed: {:?}", &vt[..8]);

    // 2. Non-strong (suf_ctx=2, suf_l=3), N=8: prim=[10,20,30], root fork0=11 + d_fc[0]=701 + fork1=21 + 2-gram graft=[900]!
    let d_so2 = DevBuf::from_slice(&[2i32]).unwrap();
    k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_sl3.as_u64(), d_so2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..8], &[0, 10, 20, 30, 11, 701, 21, 900], "Iter-15 2-beam + fork1 + 2-gram graft failed: {:?}", &vt[..8]);

    // 3. mtp_prob0(0) >= 0.98 skips root fork0 -> picks fork1=21 (deferred cont1), grafts [900,901], then deferred cont1=702!
    let vals_hi: Vec<f32> = vec![10.0, 0.0, 0.0, 5.0, 4.9, 1.0, 5.0, 5.0, 4.9];
    let d_vals_hi = DevBuf::from_slice(&vals_hi).unwrap();
    k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_vals_hi.as_u64(), 3, d_sfx.as_u64(), d_sl3.as_u64(), d_so2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..8], &[0, 10, 20, 30, 21, 900, 901, 702], "high-prob0 skip + fork1 + 2-gram graft failed: {:?}", &vt[..8]);
}

#[test]
#[ignore]
fn bench_iter10_all_kernels() {
    let dev = HipDevice::init(0).unwrap();
    let (free_b, _) = dev.mem_info().unwrap();
    println!("\n=== Iter-10 Microbenches (GPU free: {:.1} MiB) ===", free_b as f64 / (1024.0 * 1024.0));
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let (ev0, ev1) = (HipEvent::new().unwrap(), HipEvent::new().unwrap());
    let mut rng = Rng(0x1010_AAAA_BBBB_CCCC);

    // 1. S8_K_W32 xpose WMMA vs current routing across all 6 Iter-10 shapes
    {
        println!("\n--- S8_K_W32 xpose WMMA (2T) ---");
        let max_m = 32usize;
        for &(k_dim, n_dim) in &[
            (3072usize, 12512usize),
            (3072, 5632),
            (3072, 4096),
            (3072, 3072),
            (4096, 3072),
            (768, 3072),
        ] {
            let ng = k_dim / 64;
            let d_x = DevBuf::from_slice(&(0..max_m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
            let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
            let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
            let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
            let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
            let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
            k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, k_dim as i32, true, &st).unwrap();
            let mut w_w32 = make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng);
            assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_w32, n_dim, k_dim));
            let d_w = DevBuf::from_slice(&w_w32).unwrap();
            let d_y = DevBuf::<f32>::alloc_zeroed(max_m * n_dim).unwrap();
            let bench_v = |m: i32, var: u32| -> f32 {
                for _ in 0..8 {
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_y.as_u64(), m, true, var, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..40 {
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_y.as_u64(), m, true, var, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 40.0
            };
            for &m in &[6i32, 8, 12] {
                println!(
                    "  K={k_dim:4} N={n_dim:5} M={m:2}: b16n32={:5.1}  shfl512={:5.1}  lds512={:5.1}  shfl1024={:5.1}  n128shfl={:5.1}",
                    bench_v(m, 8), bench_v(m, 17), bench_v(m, 18), bench_v(m, 19), bench_v(m, 20)
                );
            }
            println!(
                "  K={k_dim:4} N={n_dim:5} M=27: b32n32={:5.1}  b32n128={:5.1}  x32n64s={:5.1}  x32n64l={:5.1}  x32n128l={:5.1}",
                bench_v(27, 7), bench_v(27, 5), bench_v(27, 21), bench_v(27, 22), bench_v(27, 23)
            );
            if k_dim == 3072 && n_dim == 5632 {
                let ng_o = n_dim / 64;
                let d_yq0 = DevBuf::<i8>::alloc_zeroed(8 * n_dim).unwrap();
                let d_yq1 = DevBuf::<i8>::alloc_zeroed(8 * n_dim).unwrap();
                let d_yd0 = DevBuf::<f32>::alloc_zeroed(8 * ng_o).unwrap();
                let d_yd1 = DevBuf::<f32>::alloc_zeroed(8 * ng_o).unwrap();
                let qo = SkQ8ActScratch { q0: d_yq0.as_u64(), q1: d_yq1.as_u64(), d0: d_yd0.as_u64(), d1: d_yd1.as_u64(), cap_elems: 8 * n_dim };
                for &m in &[6i32, 8] {
                    ev0.record(&st).unwrap();
                    for _ in 0..40 {
                        k.linear_s8k_w32_preq_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, &qo, 0, m, 7.0, true, true, true, &st).unwrap();
                    }
                    ev1.record(&st).unwrap();
                    ev1.synchronize().unwrap();
                    let us_old = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 40.0;
                    ev0.record(&st).unwrap();
                    for _ in 0..40 {
                        k.linear_s8k_w32_xpose_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, &qo, 0, m, 7.0, true, true, true, &st).unwrap();
                    }
                    ev1.record(&st).unwrap();
                    ev1.synchronize().unwrap();
                    let us_new = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 40.0;
                    println!("  RELU2_FWHT_Q8 K={k_dim} N={n_dim:5} M={m}: kw2_old={us_old:5.1}  xpose_lds={us_new:5.1}  ({:.2}x)", us_old / us_new);
                }
            }
        }
    }

    // 2. GDP dv=128 gated tree w32 (1024) vs w16 (512)
    {
        let (h_qk, h_v, k_hh, d_k, d_v) = (4usize, 16usize, 3usize, 128usize, 128usize);
        let logit_stride = h_v * (k_hh + 1);
        let og_stride = h_v * d_v;
        let s_elems = h_v * d_v * d_k;
        let d_dtb = DevBuf::from_slice(&vec![0.0f32; h_v]).unwrap();
        let d_alog = DevBuf::from_slice(&vec![-1.0f32; h_v]).unwrap();
        let d_nw = DevBuf::from_slice(&vec![1.0f32; h_v * d_v]).unwrap();
        let parents12 = [-1i32, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 9];
        println!("\n--- GDP Gated Tree D_k=128 D_v=128 (H_qk={h_qk}, H_v={h_v}) ---");
        for &t in &[6usize, 8, 12] {
            let [plo, phi] = pack_tree_parents_u64x2(&parents12[..t]);
            let d_q = DevBuf::from_slice(&vec![0.1f32; t * h_qk * d_k]).unwrap();
            let d_kb = DevBuf::from_slice(&vec![0.05f32; t * h_qk * k_hh * d_k]).unwrap();
            let d_vb = DevBuf::from_slice(&vec![0.1f32; t * h_v * k_hh * d_v]).unwrap();
            let d_dl = DevBuf::from_slice(&vec![0.0f32; t * logit_stride]).unwrap();
            let d_og = DevBuf::from_slice(&vec![0.1f32; t * og_stride]).unwrap();
            let d_s = DevBuf::<f32>::alloc_zeroed(s_elems).unwrap();
            let d_br = DevBuf::<f32>::alloc_zeroed(t * s_elems).unwrap();
            let d_o = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
            for &use_w32 in &[false, true] {
                for _ in 0..8 {
                    k.gdp_recurrent_scan_gated_tree_t16_variant(d_q.as_u64(), d_kb.as_u64(), d_vb.as_u64(), d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_o.as_u64(), 0, d_br.as_u64(), d_og.as_u64(), d_nw.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, og_stride as i32, false, 0.0, 1e-6, 0, 0, 0, plo, phi, 0, use_w32, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..40 {
                    k.gdp_recurrent_scan_gated_tree_t16_variant(d_q.as_u64(), d_kb.as_u64(), d_vb.as_u64(), d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_o.as_u64(), 0, d_br.as_u64(), d_og.as_u64(), d_nw.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, og_stride as i32, false, 0.0, 1e-6, 0, 0, 0, plo, phi, 0, use_w32, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                print!("  T={t:2} {}: {:5.1} us", if use_w32 { "w32(1024)" } else { "w16( 512)" }, ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 40.0);
            }
            println!();
        }
    }

    // 3. MoE W32 eff_wmma_i=3 (cv1+cv2+b16) vs 2 (cv1+b16) at E=512, E_gpu=214, inter=4096, latent=768, topk=8 (S2_K ~ 368 MB)
    let (free_now, _) = dev.mem_info().unwrap();
    if free_now > 430 * 1024 * 1024 {
        let (e_tot, e_gpu, topk, latent, inter, max_tc) = (512usize, 214usize, 8usize, 768usize, 4096usize, 27usize);
        let fmt = WeightFmt::S2K;
        let sb_b = fmt.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb_b;
        let w2_b = latent * (inter / 256) * sb_b;
        let exp_b = w1_b + w2_b;
        let mut arena_w32 = vec![0u8; e_gpu * exp_b];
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
        let max_p = max_tc * topk;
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
        println!("\n--- MoE W32 S2_K (E=512, E_gpu=214, inter=4096, latent=768, topk=8, {:.1} MB arena) ---", (e_gpu * exp_b) as f64 / (1024.0 * 1024.0));
        for &tc in &[6usize, 8, 12, 27] {
            let p = tc * topk;
            // Realistic Zipf-like routing hitting cv=1, cv=2, cv>=3 across GPU experts
            let mut topk_idx = vec![0i32; p];
            let topk_w = vec![0.125f32; p];
            for i in 0..p {
                let r = (rng.next_u64() % 100) as usize;
                let eid = if r < 30 {
                    rng.next_u64() as usize % 20
                } else if r < 65 {
                    rng.next_u64() as usize % e_gpu
                } else {
                    e_gpu + (rng.next_u64() as usize % (e_tot - e_gpu))
                };
                topk_idx[i] = eid as i32;
            }
            let d_ti = DevBuf::from_slice(&topk_idx).unwrap();
            let d_tw = DevBuf::from_slice(&topk_w).unwrap();
            let run_m = |mode: i32| -> f32 {
                for _ in 0..5 {
                    k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, false, true, true, false, false, Some(mode), &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..20 {
                    k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, false, true, true, false, false, Some(mode), &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 20.0
            };
            let us_m3 = run_m(3);
            let us_m2 = run_m(2);
            let us_m4 = run_m(4);
            println!("  tc={tc:2} (1T): mode3(cv1+cv2+b16)={us_m3:6.1} us  mode2(cv1+b16)={us_m2:6.1} us  mode4(sdot_m4)={us_m4:6.1} us");
        }
    } else {
        println!("\nSkipping 368MB MoE bench (free VRAM {:.1} MiB < 430 MiB)", free_now as f64 / (1024.0 * 1024.0));
    }
}
