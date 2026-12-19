// Iteration-9 Step 1B unit tests & microbenches (< 64 MB VRAM for unit tests, 0 external deps).
// Covers:
// 1. S8_K_W32 wmma_ver_b16n64 (M<=16) & wmma_ver_b32n64 (M=17..32) across N in {768,3072,4096,5696,12288,18528}
// 2. MoE W32 sdot_m4 (1<=tok_cnt<=4) & eff_wmma_i=4 (tok_cnt>=5 -> wmma b16/b32) parity + determinism
// 3. GDP fused tree gated scan (T<=16) + chunkwise WY parallel gated scan (T>=16, B_t=8 -> M_u=24)
// 4. k_build_hybrid_tree (suf_ctx>=3, N>=8 fork0_cont) + nv=2 sdot4 Draft GEMV + mtp_{pack,unpack}_2beam_d1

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
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_iter9_linear_b16n64_and_b32n64_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x9001_BEEF_1234_5678);

    let k_dim = 256usize;
    let ng = k_dim / 64;
    let max_m = 32usize;
    let x_all: Vec<f32> = (0..max_m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let d_x = DevBuf::from_slice(&x_all).unwrap();
    let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
    let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
    let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
    let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
    let q8 = SkQ8ActScratch {
        q0: d_q0.as_u64(),
        q1: d_q1.as_u64(),
        d0: d_d0.as_u64(),
        d1: d_d1.as_u64(),
        cap_elems: max_m * k_dim,
    };

    for &n in &[768usize, 3072, 4096, 5696, 12288, 18528] {
        let w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, n, k_dim, &mut rng);
        let mut w_w32 = w_nat.clone();
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_w32, n, k_dim));
        let d_wnat = DevBuf::from_slice(&w_nat).unwrap();
        let d_ww32 = DevBuf::from_slice(&w_w32).unwrap();
        let d_y_ref = DevBuf::<f32>::alloc_zeroed(max_m * n).unwrap();
        let d_y_got = DevBuf::<f32>::alloc_zeroed(max_m * n).unwrap();

        for &m in &[6usize, 8, 12, 16, 17, 27, 32] {
            for &two_term in &[false, true] {
                k.linear_sk(
                    WeightFmt::S8K,
                    d_wnat.as_u64(),
                    n as i32,
                    k_dim as i32,
                    d_x.as_u64(),
                    Some(&q8),
                    d_y_ref.as_u64(),
                    m as i32,
                    two_term,
                    false,
                    &st,
                )
                .unwrap();
                k.linear_sk_w32(
                    WeightFmt::S8K,
                    d_ww32.as_u64(),
                    n as i32,
                    k_dim as i32,
                    d_x.as_u64(),
                    Some(&q8),
                    d_y_got.as_u64(),
                    m as i32,
                    two_term,
                    true,
                    &st,
                )
                .unwrap();
                st.synchronize().unwrap();
                let mut h_ref = vec![0.0f32; m * n];
                let mut h_got = vec![0.0f32; m * n];
                d_y_ref.copy_to_host(&mut h_ref).unwrap();
                d_y_got.copy_to_host(&mut h_got).unwrap();
                let cos = cosine_sim(&h_ref, &h_got);
                let diff = max_abs_diff(&h_ref, &h_got);
                assert!(
                    cos >= 0.999999 && diff <= 1e-3,
                    "linear_sk_w32 N={n} M={m} 2t={two_term}: cos={cos} diff={diff}"
                );
                if m <= 16 {
                    k.linear_s8k_w32_preq_variant(
                        d_ww32.as_u64(),
                        n as i32,
                        k_dim as i32,
                        &q8,
                        d_y_got.as_u64(),
                        m as i32,
                        two_term,
                        15,
                        &st,
                    )
                    .unwrap();
                    st.synchronize().unwrap();
                    d_y_got.copy_to_host(&mut h_got).unwrap();
                    let cos15 = cosine_sim(&h_ref, &h_got);
                    let diff15 = max_abs_diff(&h_ref, &h_got);
                    assert!(
                        cos15 >= 0.999999 && diff15 <= 1e-3,
                        "ver_b16n64 N={n} M={m} 2t={two_term}: cos={cos15} diff={diff15}"
                    );
                } else if (17..=32).contains(&m) {
                    k.linear_s8k_w32_preq_variant(
                        d_ww32.as_u64(),
                        n as i32,
                        k_dim as i32,
                        &q8,
                        d_y_got.as_u64(),
                        m as i32,
                        two_term,
                        16,
                        &st,
                    )
                    .unwrap();
                    st.synchronize().unwrap();
                    d_y_got.copy_to_host(&mut h_got).unwrap();
                    let cos16 = cosine_sim(&h_ref, &h_got);
                    let diff16 = max_abs_diff(&h_ref, &h_got);
                    assert!(
                        cos16 >= 0.999999 && diff16 <= 1e-3,
                        "ver_b32n64 N={n} M={m} 2t={two_term}: cos={cos16} diff={diff16}"
                    );
                }
            }
        }
    }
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

#[test]
fn test_iter9_moe_w32_sdot_m4_and_eff_wmma4_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x9002_CAFE_BABE_1111);

    let (e_tot, e_gpu, topk, latent, inter, max_tc) = (12usize, 8usize, 4usize, 256usize, 512usize, 27usize);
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
                    w1_off: base as u64,
                    w2_off: (base + w1_b) as u64,
                    w1_scale_off: 0,
                    w2_scale_off: 0,
                    code: fmt as u8,
                    resident: 1,
                    layout_flags: 0,
                    pad: 0,
                });
                descs_w32.push(GpuExpertDescDev {
                    layout_flags: 1,
                    ..descs_nat[eid]
                });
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
        let d_dw32 = DevBuf::from_slice(&descs_w32).unwrap();

        let z_all: Vec<f32> = (0..max_tc * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_z = DevBuf::from_slice(&z_all).unwrap();

        let d_groups = DevBuf::<GpuActiveGroup>::alloc_zeroed(e_gpu + 4).unwrap();
        let d_tids = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
        let d_pw = DevBuf::<f32>::alloc_zeroed(max_p).unwrap();
        let d_opid = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
        let d_yp_ref = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
        let d_yp_got = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
        let d_yp_got2 = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
        let d_sg = DevBuf::<i32>::alloc_zeroed(e_gpu + 4).unwrap();
        let d_wt = DevBuf::<[i32; 2]>::alloc_zeroed(max_p + 8).unwrap();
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
            groups: d_groups.as_u64(),
            tok_ids: d_tids.as_u64(),
            pair_w: d_pw.as_u64(),
            orig_pair_ids: d_opid.as_u64(),
            y_pairs: yp,
            sdot_grps: d_sg.as_u64(),
            wmma_tiles: d_wt.as_u64(),
            counts: d_cnt.as_u64(),
            cpu_cnt_opt: d_ccnt.as_u64(),
            z_q8: SkQ8ActScratch {
                q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(),
                cap_elems: max_tc * latent,
            },
            h_q8: SkQ8ActScratch {
                q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(),
                cap_elems: max_p * inter,
            },
            h_pairs_f32: 0,
        };

        for &tc in &[2usize, 3, 4, 6, 12, 27] {
            let p = tc * topk;
            // Craft routing so tc=4 hits tok_cnt in {1,2,3,4} and tc=27 hits <=4, 5..16, and >=17!
            let mut topk_idx = vec![0i32; p];
            let mut topk_w = vec![0.0f32; p];
            for t in 0..tc {
                for s in 0..topk {
                    let eid = match (tc, s) {
                        (27, 0) => 0,              // expert 0 gets 27 hits (b32!)
                        (27, 1) => if t < 9 { 1 } else { 2 + (t % 5) }, // expert 1 gets 9 hits (b16!)
                        (27, 2) => 3 + (t % 4),    // experts 3..6
                        (27, 3) => if t < 2 { 7 } else { 8 + (t % 4) }, // expert 7 gets 2 hits (sdot_m4!), 8..11 CPU
                        _ => (t + s) % (e_tot - 2),
                    } as i32;
                    topk_idx[t * topk + s] = eid;
                    topk_w[t * topk + s] = rng.next_f32(0.05, 0.5);
                }
            }
            // Enforce unique expert per token row (shift collisions to CPU expert 10/11 or unused GPU)
            for t in 0..tc {
                let mut used = [false; 12];
                for s in 0..topk {
                    let mut eid = topk_idx[t * topk + s] as usize;
                    while used[eid] {
                        eid = (eid + 1) % e_tot;
                    }
                    used[eid] = true;
                    topk_idx[t * topk + s] = eid as i32;
                }
            }
            let d_ti = DevBuf::from_slice(&topk_idx).unwrap();
            let d_tw = DevBuf::from_slice(&topk_w).unwrap();

            for &two_term in &[false, true] {
                for &do_fwht in &[false, true] {
                    k.gpu_moe_grouped(
                        fmt, d_anat.as_u64(), d_dnat.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                        &mk_bufs(d_yp_ref.as_u64()), d_zout.as_u64(),
                        tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32,
                        7.0, do_fwht, two_term, false, false, false, &st,
                    ).unwrap();
                    k.gpu_moe_grouped(
                        fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                        &mk_bufs(d_yp_got.as_u64()), d_zout.as_u64(),
                        tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32,
                        7.0, do_fwht, two_term, true, true, false, &st,
                    ).unwrap();
                    k.gpu_moe_grouped(
                        fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                        &mk_bufs(d_yp_got2.as_u64()), d_zout.as_u64(),
                        tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32,
                        7.0, do_fwht, two_term, true, true, false, &st,
                    ).unwrap();
                    st.synchronize().unwrap();

                    let mut yp_ref = vec![0.0f32; p * latent];
                    let mut yp_got = vec![0.0f32; p * latent];
                    let mut yp_got2 = vec![0.0f32; p * latent];
                    d_yp_ref.copy_to_host(&mut yp_ref).unwrap();
                    d_yp_got.copy_to_host(&mut yp_got).unwrap();
                    d_yp_got2.copy_to_host(&mut yp_got2).unwrap();

                    let out_ref = reduce_pairs_host(&yp_ref, &topk_idx, &topk_w, tc, topk, e_gpu, latent);
                    let out_got = reduce_pairs_host(&yp_got, &topk_idx, &topk_w, tc, topk, e_gpu, latent);
                    let out_got2 = reduce_pairs_host(&yp_got2, &topk_idx, &topk_w, tc, topk, e_gpu, latent);

                    let det_diff = max_abs_diff(&out_got, &out_got2);
                    assert_eq!(det_diff, 0.0, "non-deterministic W32 MoE {fmt:?} tc={tc} 2t={two_term} fwht={do_fwht}");
                    let cos = cosine_sim(&out_ref, &out_got);
                    let diff = max_abs_diff(&out_ref, &out_got);
                    assert!(
                        cos >= 0.999999 && diff <= 2e-3,
                        "MoE W32 {fmt:?} tc={tc} 2t={two_term} fwht={do_fwht}: cos={cos} diff={diff}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_iter9_gdp_tree_gated_and_chunk_wy_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x9003_ABCD_EF01_2345);

    let (h_qk, h_v, k_hh, d_k, d_v) = (4usize, 8usize, 3usize, 128usize, 64usize);
    let logit_stride = h_v * (k_hh + 1);
    let og_stride = h_v * d_v;
    let s_elems = h_v * d_v * d_k;

    let dt_bias: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let a_log: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-2.0, 0.2)).collect();
    let norm_w: Vec<f32> = (0..h_v * d_v).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let s_init: Vec<f32> = (0..s_elems).map(|_| rng.next_f32(-0.2, 0.2)).collect();
    let d_dtb = DevBuf::from_slice(&dt_bias).unwrap();
    let d_alog = DevBuf::from_slice(&a_log).unwrap();
    let d_nw = DevBuf::from_slice(&norm_w).unwrap();

    // 1. Fused tree gated scan vs tree_t16 + rmsnorm_gated (T = 6, 12, 16)
    let parents16 = [-1i32, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 9, 10, 11, 12, 0];
    for &t in &[6usize, 12, 16] {
        let q: Vec<f32> = (0..t * h_qk * d_k).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let kk: Vec<f32> = (0..t * h_qk * k_hh * d_k).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let vv: Vec<f32> = (0..t * h_v * k_hh * d_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let dl: Vec<f32> = (0..t * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let og: Vec<f32> = (0..t * og_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let (d_q, d_kb, d_v_b) = (DevBuf::from_slice(&q).unwrap(), DevBuf::from_slice(&kk).unwrap(), DevBuf::from_slice(&vv).unwrap());
        let (d_dl, d_og) = (DevBuf::from_slice(&dl).unwrap(), DevBuf::from_slice(&og).unwrap());
        let d_s_ref = DevBuf::from_slice(&s_init).unwrap();
        let d_s_got = DevBuf::from_slice(&s_init).unwrap();
        let d_ck_ref = DevBuf::<f32>::alloc_zeroed(4 * s_elems).unwrap();
        let d_ck_got = DevBuf::<f32>::alloc_zeroed(4 * s_elems).unwrap();
        let d_br_ref = DevBuf::<f32>::alloc_zeroed(t * s_elems).unwrap();
        let d_br_got = DevBuf::<f32>::alloc_zeroed(t * s_elems).unwrap();
        let d_o_scr = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
        let d_o_ref = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
        let d_o_got = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();

        let [plo, phi] = pack_tree_parents_u64x2(&parents16[..t]);
        k.gdp_recurrent_scan_tree_t16(
            d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(),
            d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(),
            d_s_ref.as_u64(), d_o_scr.as_u64(), d_br_ref.as_u64(),
            t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
            logit_stride as i32, true, -4.0, d_ck_ref.as_u64(), s_elems, 4, plo, phi, 0, &st,
        ).unwrap();
        k.gdp_rmsnorm_gated(
            d_o_scr.as_u64(), d_og.as_u64(), d_nw.as_u64(), d_o_ref.as_u64(),
            t as i32, h_v as i32, d_v as i32, og_stride as i32, 1e-6, &st,
        ).unwrap();
        k.gdp_recurrent_scan_tree_gated(
            d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(),
            d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(),
            d_s_got.as_u64(), d_o_got.as_u64(), 0, d_br_got.as_u64(), d_og.as_u64(), d_nw.as_u64(),
            t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
            logit_stride as i32, og_stride as i32, true, -4.0, 1e-6,
            d_ck_got.as_u64(), s_elems, 4, plo, phi, 0, &st,
        ).unwrap();
        st.synchronize().unwrap();

        let (mut ho_r, mut ho_g) = (vec![0.0f32; t * og_stride], vec![0.0f32; t * og_stride]);
        let (mut hs_r, mut hs_g) = (vec![0.0f32; s_elems], vec![0.0f32; s_elems]);
        let (mut hc_r, mut hc_g) = (vec![0.0f32; 4 * s_elems], vec![0.0f32; 4 * s_elems]);
        d_o_ref.copy_to_host(&mut ho_r).unwrap();
        d_o_got.copy_to_host(&mut ho_g).unwrap();
        d_s_ref.copy_to_host(&mut hs_r).unwrap();
        d_s_got.copy_to_host(&mut hs_g).unwrap();
        d_ck_ref.copy_to_host(&mut hc_r).unwrap();
        d_ck_got.copy_to_host(&mut hc_g).unwrap();
        assert!(max_abs_diff(&ho_r, &ho_g) <= 1e-5, "tree_gated o T={t}");
        assert!(max_abs_diff(&hs_r, &hs_g) <= 1e-6, "tree_gated S T={t}");
        assert!(max_abs_diff(&hc_r, &hc_g) <= 1e-6, "tree_gated ck_S T={t}");
    }

    // 2. Chunkwise WY parallel gated scan vs sequential scan (T = 16, 27, 304, incl. steep negative decay!)
    for &t in &[16usize, 27, 304] {
        for &has_lb in &[false, true] {
            let q: Vec<f32> = (0..t * h_qk * d_k).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let kk: Vec<f32> = (0..t * h_qk * k_hh * d_k).map(|_| rng.next_f32(-0.12, 0.12)).collect();
            let vv: Vec<f32> = (0..t * h_v * k_hh * d_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let dl: Vec<f32> = (0..t * logit_stride).map(|i| {
                if i % 17 == 0 { -5.0 } else { rng.next_f32(-2.0, 2.5) }
            }).collect();
            let og: Vec<f32> = (0..t * og_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
            let (d_q, d_kb, d_v_b) = (DevBuf::from_slice(&q).unwrap(), DevBuf::from_slice(&kk).unwrap(), DevBuf::from_slice(&vv).unwrap());
            let (d_dl, d_og) = (DevBuf::from_slice(&dl).unwrap(), DevBuf::from_slice(&og).unwrap());
            let d_s_ref = DevBuf::from_slice(&s_init).unwrap();
            let d_s_got = DevBuf::from_slice(&s_init).unwrap();
            let d_o_scr = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
            let d_o_ref = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
            let d_o_got = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();

            k.gdp_recurrent_scan(
                d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(),
                d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(),
                d_s_ref.as_u64(), d_o_scr.as_u64(),
                t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
                logit_stride as i32, has_lb, -4.0, 0, 0, 0, &st,
            ).unwrap();
            k.gdp_rmsnorm_gated(
                d_o_scr.as_u64(), d_og.as_u64(), d_nw.as_u64(), d_o_ref.as_u64(),
                t as i32, h_v as i32, d_v as i32, og_stride as i32, 1e-6, &st,
            ).unwrap();
            let d_s_wy = DevBuf::from_slice(&s_init).unwrap();
            let d_o_wy = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
            // 1) Default fast dispatch (rw1_f4 + rmsnorm_gated_inplace)
            k.gdp_recurrent_scan_gated(
                d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(),
                d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(),
                d_s_got.as_u64(), d_o_got.as_u64(), 0, d_og.as_u64(), d_nw.as_u64(),
                t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
                logit_stride as i32, og_stride as i32, has_lb, -4.0, 1e-6, 0, 0, 0, &st,
            ).unwrap();
            // 2) Experimental no-scratch chunk_wy (B_t=4) parity check
            k.gdp_recurrent_scan_chunk_wy_noscratch(
                d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(),
                d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(),
                d_s_wy.as_u64(), d_o_wy.as_u64(), d_og.as_u64(), d_nw.as_u64(),
                t as i32, h_qk as i32, h_v as i32, d_v as i32,
                logit_stride as i32, og_stride as i32, has_lb, -4.0, 1e-6, &st,
            ).unwrap();
            st.synchronize().unwrap();

            let (mut ho_r, mut ho_g, mut ho_w) = (vec![0.0f32; t * og_stride], vec![0.0f32; t * og_stride], vec![0.0f32; t * og_stride]);
            let (mut hs_r, mut hs_g, mut hs_w) = (vec![0.0f32; s_elems], vec![0.0f32; s_elems], vec![0.0f32; s_elems]);
            d_o_ref.copy_to_host(&mut ho_r).unwrap();
            d_o_got.copy_to_host(&mut ho_g).unwrap();
            d_o_wy.copy_to_host(&mut ho_w).unwrap();
            d_s_ref.copy_to_host(&mut hs_r).unwrap();
            d_s_got.copy_to_host(&mut hs_g).unwrap();
            d_s_wy.copy_to_host(&mut hs_w).unwrap();

            let (cos_o, diff_o) = (cosine_sim(&ho_r, &ho_g), max_abs_diff(&ho_r, &ho_g));
            let (cos_s, diff_s) = (cosine_sim(&hs_r, &hs_g), max_abs_diff(&hs_r, &hs_g));
            assert!(
                cos_o >= 0.9999999 && diff_o < 5e-5 && cos_s >= 0.9999999 && diff_s < 5e-5,
                "rw1_f4 T={t} lb={has_lb}: cos_o={cos_o:.9} diff_o={diff_o:.2e} cos_s={cos_s:.9} diff_s={diff_s:.2e}"
            );
            let (cos_ow, diff_ow) = (cosine_sim(&ho_r, &ho_w), max_abs_diff(&ho_r, &ho_w));
            let (cos_sw, diff_sw) = (cosine_sim(&hs_r, &hs_w), max_abs_diff(&hs_r, &hs_w));
            assert!(
                cos_ow >= 0.9999999 && diff_ow < 5e-5 && cos_sw >= 0.9999999 && diff_sw < 5e-5,
                "chunk_wy T={t} lb={has_lb}: cos_o={cos_ow:.9} diff_o={diff_ow:.2e} cos_s={cos_sw:.9} diff_s={diff_sw:.2e}"
            );
        }
    }
}

fn top3_from_logits_subset(logits: &[f32], allowed: impl IntoIterator<Item = usize>) -> ([i32; 3], [f32; 3]) {
    let mut best_i = [-1i32; 3];
    let mut best_v = [-3.402823e38f32; 3];
    for id in allowed {
        let v = logits[id];
        let id_i = id as i32;
        if v > best_v[0] || (v == best_v[0] && id_i < best_i[0]) {
            best_v[2] = best_v[1]; best_i[2] = best_i[1];
            best_v[1] = best_v[0]; best_i[1] = best_i[0];
            best_v[0] = v; best_i[0] = id_i;
        } else if v > best_v[1] || (v == best_v[1] && id_i < best_i[1]) {
            best_v[2] = best_v[1]; best_i[2] = best_i[1];
            best_v[1] = v; best_i[1] = id_i;
        } else if v > best_v[2] || (v == best_v[2] && id_i < best_i[2]) {
            best_v[2] = v; best_i[2] = id_i;
        }
    }
    (best_i, best_v)
}

#[test]
fn test_iter9_hybrid_tree_rules_and_2beam_draft_helpers() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x9004_7777_8888_9999);

    // 1. k_build_hybrid_tree: (suf_ctx=2, suf_l=5) fork-first, (suf_ctx=3, suf_l=3) suffix-first, N=8 fork0_cont
    {
        let ids: Vec<i32> = vec![10, 11, 12, 20, 21, 22, 30, 31, 32];
        let vals: Vec<f32> = vec![5.0, 4.9, 1.0, 5.0, 4.8, 1.0, 5.0, 4.7, 1.0];
        let sfx: Vec<i32> = vec![900, 901, 902, 903, 904];
        let d_ids = DevBuf::from_slice(&ids).unwrap();
        let d_vals = DevBuf::from_slice(&vals).unwrap();
        let d_sfx = DevBuf::from_slice(&sfx).unwrap();
        let d_fc = DevBuf::from_slice(&[701i32, -1, -1, -1, -1, -1]).unwrap();
        let d_vtok = DevBuf::<i32>::alloc_zeroed(16).unwrap();
        let d_ctrl = DevBuf::from_slice(&[DevStepCtrl::default()]).unwrap();

        // Case A: N=8, suf_ctx=2, suf_l=5, no fork0_cont -> Iter-15: prim(10,20,30) + fork0(11) + fork1(21) + 2-gram(900,901)
        let d_slen = DevBuf::from_slice(&[5i32]).unwrap();
        let d_sord = DevBuf::from_slice(&[2i32]).unwrap();
        k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_slen.as_u64(), d_sord.as_u64(), 0, d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
        st.synchronize().unwrap();
        let mut vt = [0i32; 16];
        d_vtok.copy_to_host(&mut vt).unwrap();
        assert_eq!(&vt[..8], &[0, 10, 20, 30, 11, 21, 900, 901], "expected Iter-15 fork0+fork1+2-gram graft: {:?}", &vt[..8]);

        // Case A2: N=8 with d_fork0_cont=[701,-1] -> prim + fork0(11) + cont0(701) + fork1(21) + 2-gram(900)
        k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_slen.as_u64(), d_sord.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
        st.synchronize().unwrap();
        d_vtok.copy_to_host(&mut vt).unwrap();
        assert_eq!(&vt[..8], &[0, 10, 20, 30, 11, 701, 21, 900], "expected Iter-15 fork0+cont0+fork1+2-gram: {:?}", &vt[..8]);

        // Case B: N=8, suf_ctx=3, suf_l=3 -> Iter-15 sibling branch (not strong_suf): prim + 2 suf + fork0 + cont0!
        let d_slen2 = DevBuf::from_slice(&[3i32]).unwrap();
        let d_sord2 = DevBuf::from_slice(&[3i32]).unwrap();
        k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_sfx.as_u64(), d_slen2.as_u64(), d_sord2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
        st.synchronize().unwrap();
        d_vtok.copy_to_host(&mut vt).unwrap();
        assert_eq!(&vt[..8], &[0, 10, 20, 30, 900, 901, 11, 701], "suf_ctx=3, suf_l=3 must be sibling branch in Iter-15: {:?}", &vt[..8]);
    }

    // 2. nv=2 sdot4 Draft GEMV (k_vhead_bp_draft_gemv_m2_k3072) + mtp_pack_2beam_d1 + mtp_unpack_2beam_d1
    {
        let (v, dim, shortlist) = (12288usize, 3072usize, 8192usize);
        let mut w_bp = make_synthetic_sk_matrix(WeightFmt::S8K, v, dim, &mut rng);
        assert!(repack_s8k_bitplane_inplace(&mut w_bp, v, dim));
        let d_w = DevBuf::from_slice(&w_bp).unwrap();
        let x: Vec<f32> = (0..2 * dim).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_extra = DevBuf::from_slice(&[9001i32, 9500, 11000, 12287]).unwrap();
        let d_scr = DevBuf::<u8>::alloc_zeroed(vhead_draft_top3_shortlist_scratch_bytes(2, dim)).unwrap();
        let d_vals = DevBuf::<f32>::alloc_zeroed(6).unwrap();
        let d_ids = DevBuf::<i32>::alloc_zeroed(6).unwrap();

        k.vhead_bitplane_draft_top3(
            d_w.as_u64(), v as i32, dim as i32, shortlist as i32,
            d_extra.as_u64(), 4, d_x.as_u64(), 2, false, d_scr.as_u64(),
            d_vals.as_u64(), d_ids.as_u64(), &st,
        ).unwrap();
        st.synchronize().unwrap();
        let mut got_ids = [0i32; 6];
        let mut got_vals = [0.0f32; 6];
        d_ids.copy_to_host(&mut got_ids).unwrap();
        d_vals.copy_to_host(&mut got_vals).unwrap();
        drop(d_scr);

        let d_logits = DevBuf::<f32>::alloc_zeroed(2 * v).unwrap();
        k.linear_s8k_bitplane_full(d_w.as_u64(), v as i32, dim as i32, d_x.as_u64(), d_logits.as_u64(), 2, &st).unwrap();
        st.synchronize().unwrap();
        let mut logits = vec![0.0f32; 2 * v];
        d_logits.copy_to_host(&mut logits).unwrap();
        for b in 0..2 {
            let allowed = (0..shortlist).chain([9001usize, 9500, 11000, 12287]);
            let (ref_i, ref_v) = top3_from_logits_subset(&logits[b * v..(b + 1) * v], allowed);
            assert_eq!(&got_ids[b * 3..b * 3 + 3], &ref_i[..], "gemv_m2 beam {b} ids mismatch");
            for r in 0..3 {
                assert!((got_vals[b * 3 + r] - ref_v[r]).abs() < 1e-4);
            }
        }

        // Pack & unpack 2-beam helpers
        let d0_ids = DevBuf::from_slice(&[42i32, 99, 123]).unwrap();
        let d0_h: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.001 - 1.5).collect();
        let d_d0_h = DevBuf::from_slice(&d0_h).unwrap();
        let d_btoks = DevBuf::<i32>::alloc_zeroed(2).unwrap();
        let d_bh = DevBuf::<f32>::alloc_zeroed(2 * dim).unwrap();
        k.mtp_pack_2beam_d1(d0_ids.as_u64(), d_d0_h.as_u64(), d_btoks.as_u64(), d_bh.as_u64(), dim as i32, &st).unwrap();

        let d_out_ids = DevBuf::<i32>::alloc_zeroed(3).unwrap();
        let d_out_vals = DevBuf::<f32>::alloc_zeroed(3).unwrap();
        let d_fc_out = DevBuf::from_slice(&[-77i32, -88, -99, 555]).unwrap();
        k.mtp_unpack_2beam_d1(d_ids.as_u64(), d_vals.as_u64(), d_out_ids.as_u64(), d_out_vals.as_u64(), d_fc_out.as_u64(), &st).unwrap();
        st.synchronize().unwrap();

        let mut bt = [0i32; 2];
        let mut bh = vec![0.0f32; 2 * dim];
        let mut oi = [0i32; 3];
        let mut ov = [0.0f32; 3];
        let mut fc = [0i32; 4];
        d_btoks.copy_to_host(&mut bt).unwrap();
        d_bh.copy_to_host(&mut bh).unwrap();
        d_out_ids.copy_to_host(&mut oi).unwrap();
        d_out_vals.copy_to_host(&mut ov).unwrap();
        d_fc_out.copy_to_host(&mut fc).unwrap();
        assert_eq!(bt, [42, 99]);
        assert_eq!(&bh[..dim], &d0_h[..]);
        assert_eq!(&bh[dim..], &d0_h[..]);
        assert_eq!(&oi[..], &got_ids[0..3]);
        assert_eq!(&ov[..], &got_vals[0..3]);
        assert_eq!(fc, [got_ids[3], got_ids[4], -1, 555]);
    }
}

#[test]
#[ignore]
fn bench_iter9_all_kernels() {
    let dev = HipDevice::init(0).unwrap();
    let (free_b, _) = dev.mem_info().unwrap();
    println!("\n=== Iter-9 Microbenches (GPU free: {:.1} MiB) ===", free_b as f64 / (1024.0 * 1024.0));
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let (ev0, ev1) = (HipEvent::new().unwrap(), HipEvent::new().unwrap());
    let mut rng = Rng(0x9999_AAAA_BBBB_CCCC);

    // 1. Linear M=6, 8 (sdot4 vs b16n64) and M=27 (b32n64) at K=3072
    {
        let k_dim = 3072usize;
        let ng = k_dim / 64;
        let max_m = 32usize;
        let d_x = DevBuf::from_slice(&(0..max_m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
        println!("\n--- Linear S8_K_W32 2T (K=3072) ---");
        for &n in &[768usize, 3072, 4096, 5696, 12288] {
            let mut w_w32 = make_synthetic_sk_matrix(WeightFmt::S8K, n, k_dim, &mut rng);
            assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_w32, n, k_dim));
            let d_w = DevBuf::from_slice(&w_w32).unwrap();
            let d_y = DevBuf::<f32>::alloc_zeroed(max_m * n).unwrap();
            for &m in &[6usize, 8, 12, 27] {
                for _ in 0..10 {
                    k.linear_sk_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, k_dim as i32, d_x.as_u64(), Some(&q8), d_y.as_u64(), m as i32, true, true, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..50 {
                    k.linear_sk_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, k_dim as i32, d_x.as_u64(), Some(&q8), d_y.as_u64(), m as i32, true, true, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us_wmma = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0;
                if m <= 8 {
                    let bench_var = |var: u32| -> f32 {
                        for _ in 0..10 {
                            k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, k_dim as i32, &q8, d_y.as_u64(), m as i32, true, var, &st).unwrap();
                        }
                        st.synchronize().unwrap();
                        ev0.record(&st).unwrap();
                        for _ in 0..50 {
                            k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, k_dim as i32, &q8, d_y.as_u64(), m as i32, true, var, &st).unwrap();
                        }
                        ev1.record(&st).unwrap();
                        ev1.synchronize().unwrap();
                        ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0
                    };
                    let us_b16n64 = bench_var(15);
                    let us_b16n32 = bench_var(8);
                    for _ in 0..10 {
                        k.linear_sk_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, k_dim as i32, d_x.as_u64(), Some(&q8), d_y.as_u64(), m as i32, true, false, &st).unwrap();
                    }
                    st.synchronize().unwrap();
                    ev0.record(&st).unwrap();
                    for _ in 0..50 {
                        k.linear_sk_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, k_dim as i32, d_x.as_u64(), Some(&q8), d_y.as_u64(), m as i32, true, false, &st).unwrap();
                    }
                    ev1.record(&st).unwrap();
                    ev1.synchronize().unwrap();
                    let us_sdot = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0;
                    println!("  N={n:5} M={m:2}: ver_b16n64={us_b16n64:6.1} us  b16n32={us_b16n32:6.1} us  sdot={us_sdot:6.1} us");
                } else if m == 12 {
                    let bench_var = |var: u32| -> f32 {
                        for _ in 0..10 {
                            k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, k_dim as i32, &q8, d_y.as_u64(), m as i32, true, var, &st).unwrap();
                        }
                        st.synchronize().unwrap();
                        ev0.record(&st).unwrap();
                        for _ in 0..50 {
                            k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, k_dim as i32, &q8, d_y.as_u64(), m as i32, true, var, &st).unwrap();
                        }
                        ev1.record(&st).unwrap();
                        ev1.synchronize().unwrap();
                        ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0
                    };
                    println!("  N={n:5} M=12 (2T): ver_b16n64={us_wmma:6.1} us  b16n32={:6.1} us  b16n128={:6.1} us", bench_var(8), bench_var(6));
                    let bench_var_1t = |var: u32| -> f32 {
                        for _ in 0..10 {
                            k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, k_dim as i32, &q8, d_y.as_u64(), m as i32, false, var, &st).unwrap();
                        }
                        st.synchronize().unwrap();
                        ev0.record(&st).unwrap();
                        for _ in 0..50 {
                            k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, k_dim as i32, &q8, d_y.as_u64(), m as i32, false, var, &st).unwrap();
                        }
                        ev1.record(&st).unwrap();
                        ev1.synchronize().unwrap();
                        ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0
                    };
                    println!("  N={n:5} M=12 (1T): ver_b16n64={:6.1} us  b16n32={:6.1} us  b16n128={:6.1} us", bench_var_1t(15), bench_var_1t(8), bench_var_1t(6));
                } else if m == 27 {
                    let bench_var = |var: u32| -> f32 {
                        for _ in 0..10 {
                            k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, k_dim as i32, &q8, d_y.as_u64(), m as i32, true, var, &st).unwrap();
                        }
                        st.synchronize().unwrap();
                        ev0.record(&st).unwrap();
                        for _ in 0..50 {
                            k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, k_dim as i32, &q8, d_y.as_u64(), m as i32, true, var, &st).unwrap();
                        }
                        ev1.record(&st).unwrap();
                        ev1.synchronize().unwrap();
                        ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0
                    };
                    let us_b32n64 = bench_var(16);
                    let us_b32n32 = bench_var(7);
                    let us_b32n128 = bench_var(5);
                    let us_b32n128_nt = bench_var(13);
                    println!("  N={n:5} M=27: ver_b32n64={us_b32n64:6.1} us  b32n32={us_b32n32:6.1} us  b32n128={us_b32n128:6.1} us  b32n128_nt={us_b32n128_nt:6.1} us");
                } else {
                    println!("  N={n:5} M={m:2}: wmma_ver={us_wmma:6.1} us");
                }
            }
        }
    }

    // 1b. MoE W32 sdot_m4 vs wmma_b16 / native (S2_K & S3_K, 1T & 2T, tc=4, 6, 12; < 48 MB VRAM)
    {
        let (e_tot, e_gpu, topk, latent, inter, max_tc) = (16usize, 8usize, 4usize, 768usize, 1536usize, 12usize);
        let max_p = max_tc * topk;
        println!("\n--- MoE W32 sdot_m4 / eff_wmma_i=4 (E_gpu={e_gpu}, topk={topk}, latent={latent}, inter={inter}) ---");
        for &fmt in &[WeightFmt::S2K, WeightFmt::S3K] {
            let sb_b = fmt.sk_superblock_bytes();
            let w1_b = inter * (latent / 256) * sb_b;
            let w2_b = latent * (inter / 256) * sb_b;
            let exp_b = w1_b + w2_b;
            let mut arena_w32 = vec![0u8; e_gpu * exp_b];
            let mut descs_w32 = Vec::with_capacity(e_tot);
            for eid in 0..e_tot {
                if eid < e_gpu {
                    let w1 = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
                    let w2 = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
                    let base = eid * exp_b;
                    arena_w32[base..base + w1_b].copy_from_slice(&w1);
                    arena_w32[base + w1_b..base + exp_b].copy_from_slice(&w2);
                    assert!(repack_sk_expert_w32(fmt, &mut arena_w32[base..base + exp_b], 0, w1_b, latent, inter));
                    descs_w32.push(GpuExpertDescDev {
                        w1_off: base as u64, w2_off: (base + w1_b) as u64, w1_scale_off: 0, w2_scale_off: 0,
                        code: fmt as u8, resident: 1, layout_flags: 1, pad: 0,
                    });
                } else {
                    descs_w32.push(GpuExpertDescDev {
                        w1_off: 0, w2_off: 0, w1_scale_off: 0, w2_scale_off: 0,
                        code: fmt as u8, resident: 0, layout_flags: 0, pad: 0,
                    });
                }
            }
            let d_aw32 = DevBuf::from_slice(&arena_w32).unwrap();
            let d_dw32 = DevBuf::from_slice(&descs_w32).unwrap();
            let d_z = DevBuf::from_slice(&(0..max_tc * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<f32>>()).unwrap();
            let d_groups = DevBuf::<GpuActiveGroup>::alloc_zeroed(e_gpu + 4).unwrap();
            let d_tids = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
            let d_pw = DevBuf::<f32>::alloc_zeroed(max_p).unwrap();
            let d_opid = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
            let d_yp = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
            let d_sg = DevBuf::<i32>::alloc_zeroed(e_gpu + 4).unwrap();
            let d_wt = DevBuf::<[i32; 2]>::alloc_zeroed(max_p + 8).unwrap();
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
            for &tc in &[4usize, 6, 12] {
                let mut topk_idx = vec![0i32; tc * topk];
                let mut topk_w = vec![0.25f32; tc * topk];
                for t in 0..tc {
                    for s in 0..topk {
                        topk_idx[t * topk + s] = ((t + s) % e_gpu) as i32;
                        topk_w[t * topk + s] = 0.25;
                    }
                }
                let d_ti = DevBuf::from_slice(&topk_idx).unwrap();
                let d_tw = DevBuf::from_slice(&topk_w).unwrap();
                for &two_term in &[false, true] {
                    let run = |use_wmma: bool| -> f32 {
                        for _ in 0..8 {
                            k.gpu_moe_grouped(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, use_wmma, true, false, &st).unwrap();
                        }
                        st.synchronize().unwrap();
                        ev0.record(&st).unwrap();
                        for _ in 0..30 {
                            k.gpu_moe_grouped(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, use_wmma, true, false, &st).unwrap();
                        }
                        ev1.record(&st).unwrap();
                        ev1.synchronize().unwrap();
                        ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 30.0
                    };
                    let us_sdot = run(false);
                    let us_wmma = run(true);
                    println!("  {fmt:?} 2t={two_term:5} tc={tc:2}: w32_sdot_m4={us_sdot:6.1} us  w32_auto_wmma={us_wmma:6.1} us");
                }
            }
        }
    }

    // 2. GDP chunk_wy vs sequential (T=16, 27, 304) and tree_gated vs unfused (T=6, 12)
    {
        let (h_qk, h_v, k_hh, d_k, d_v) = (4usize, 16usize, 3usize, 128usize, 64usize);
        let logit_stride = h_v * (k_hh + 1);
        let og_stride = h_v * d_v;
        let s_elems = h_v * d_v * d_k;
        let d_dtb = DevBuf::from_slice(&vec![0.0f32; h_v]).unwrap();
        let d_alog = DevBuf::from_slice(&vec![-1.0f32; h_v]).unwrap();
        let d_nw = DevBuf::from_slice(&vec![1.0f32; h_v * d_v]).unwrap();
        println!("\n--- GDP Chunkwise WY (H_qk={h_qk}, H_v={h_v}, D_k={d_k}, D_v={d_v}) ---");
        for &t in &[16usize, 27, 304] {
            let d_q = DevBuf::from_slice(&(0..t * h_qk * d_k).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<f32>>()).unwrap();
            let d_kb = DevBuf::from_slice(&(0..t * h_qk * k_hh * d_k).map(|_| rng.next_f32(-0.1, 0.1)).collect::<Vec<f32>>()).unwrap();
            let d_v_b = DevBuf::from_slice(&(0..t * h_v * k_hh * d_v).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<f32>>()).unwrap();
            let d_dl = DevBuf::from_slice(&(0..t * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
            let d_og = DevBuf::from_slice(&(0..t * og_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
            let d_s = DevBuf::<f32>::alloc_zeroed(s_elems).unwrap();
            let d_o = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
            let d_scr = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();

            for _ in 0..5 {
                k.gdp_recurrent_scan_gated(d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(), d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_o.as_u64(), 0, d_og.as_u64(), d_nw.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, og_stride as i32, false, 0.0, 1e-6, 0, 0, 0, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..25 {
                k.gdp_recurrent_scan_gated(d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(), d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_o.as_u64(), 0, d_og.as_u64(), d_nw.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, og_stride as i32, false, 0.0, 1e-6, 0, 0, 0, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_f4 = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 25.0;

            ev0.record(&st).unwrap();
            for _ in 0..25 {
                k.gdp_recurrent_scan_chunk_wy_noscratch(d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(), d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_o.as_u64(), d_og.as_u64(), d_nw.as_u64(), t as i32, h_qk as i32, h_v as i32, d_v as i32, logit_stride as i32, og_stride as i32, false, 0.0, 1e-6, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_wy = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 25.0;

            ev0.record(&st).unwrap();
            for _ in 0..25 {
                k.gdp_recurrent_scan(d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(), d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_scr.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, false, 0.0, 0, 0, 0, &st).unwrap();
                k.gdp_rmsnorm_gated(d_scr.as_u64(), d_og.as_u64(), d_nw.as_u64(), d_o.as_u64(), t as i32, h_v as i32, d_v as i32, og_stride as i32, 1e-6, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_seq = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 25.0;
            ev0.record(&st).unwrap();
            for _ in 0..25 {
                k.gdp_recurrent_scan_with_rw(d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(), d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_scr.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, false, 0.0, 0, 0, 0, 1, &st).unwrap();
                k.gdp_rmsnorm_gated(d_scr.as_u64(), d_og.as_u64(), d_nw.as_u64(), d_o.as_u64(), t as i32, h_v as i32, d_v as i32, og_stride as i32, 1e-6, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_rw1 = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 25.0;
            println!("  T={t:3}: rw1_f4+norm={us_f4:6.1} us  chunk_wy={us_wy:6.1} us  seq_auto+norm={us_seq:6.1} us  seq_rw1+norm={us_rw1:6.1} us");
        }
        println!("\n--- GDP Tree Gated Fused ---");
        let parents12 = [-1i32, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 9];
        for &t in &[6usize, 12] {
            let [plo, phi] = pack_tree_parents_u64x2(&parents12[..t]);
            let d_q = DevBuf::from_slice(&vec![0.1f32; t * h_qk * d_k]).unwrap();
            let d_kb = DevBuf::from_slice(&vec![0.05f32; t * h_qk * k_hh * d_k]).unwrap();
            let d_v_b = DevBuf::from_slice(&vec![0.1f32; t * h_v * k_hh * d_v]).unwrap();
            let d_dl = DevBuf::from_slice(&vec![0.0f32; t * logit_stride]).unwrap();
            let d_og = DevBuf::from_slice(&vec![0.1f32; t * og_stride]).unwrap();
            let d_s = DevBuf::<f32>::alloc_zeroed(s_elems).unwrap();
            let d_br = DevBuf::<f32>::alloc_zeroed(t * s_elems).unwrap();
            let d_o = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
            let d_scr = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();

            ev0.record(&st).unwrap();
            for _ in 0..50 {
                k.gdp_recurrent_scan_tree_gated(d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(), d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_o.as_u64(), 0, d_br.as_u64(), d_og.as_u64(), d_nw.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, og_stride as i32, false, 0.0, 1e-6, 0, 0, 0, plo, phi, 0, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_f = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0;

            ev0.record(&st).unwrap();
            for _ in 0..50 {
                k.gdp_recurrent_scan_tree_t16(d_q.as_u64(), d_kb.as_u64(), d_v_b.as_u64(), d_dl.as_u64(), d_dl.as_u64() + (h_v * 4) as u64, d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_scr.as_u64(), d_br.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, false, 0.0, 0, 0, 0, plo, phi, 0, &st).unwrap();
                k.gdp_rmsnorm_gated(d_scr.as_u64(), d_og.as_u64(), d_nw.as_u64(), d_o.as_u64(), t as i32, h_v as i32, d_v as i32, og_stride as i32, 1e-6, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_u = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0;
            println!("  T={t:2}: fused={us_f:6.1} us  vs  unfused={us_u:6.1} us  (speedup={:.2}x)", us_u / us_f);
        }
    }

    // 3. nv=2 gemv_m2_k3072 vs scan_tc (131k x 3072 if VRAM allows)
    let (free_now, _) = dev.mem_info().unwrap();
    if free_now > 512 * 1024 * 1024 {
        let (v, dim) = (131_072usize, 3072usize);
        let mut w_bp = make_synthetic_sk_matrix(WeightFmt::S8K, v, dim, &mut rng);
        assert!(repack_s8k_bitplane_inplace(&mut w_bp, v, dim));
        let d_w = DevBuf::from_slice(&w_bp).unwrap();
        let d_x = DevBuf::from_slice(&vec![0.1f32; 3 * dim]).unwrap();
        let d_scr = DevBuf::<u8>::alloc_zeroed(vhead_draft_top3_shortlist_scratch_bytes(3, dim)).unwrap();
        let d_ov = DevBuf::<f32>::alloc_zeroed(9).unwrap();
        let d_oi = DevBuf::<i32>::alloc_zeroed(9).unwrap();
        println!("\n--- Vhead Draft GEMV m2 vs scan_tc ---");
        for &(label, sl, nd) in &[
            ("65536x3072 nv=1 (gemv_m1)", 65_536i32, 1i32),
            ("65536x3072 nv=2 (gemv_m2)", 65_536i32, 2i32),
            ("131072x3072 nv=2 (gemv_m2)", 131_072i32, 2i32),
            ("131072x3072 nv=3 (scan_tc)", 131_072i32, 3i32),
        ] {
            for _ in 0..10 {
                k.vhead_bitplane_draft_top3(d_w.as_u64(), v as i32, dim as i32, sl, 0, 0, d_x.as_u64(), nd, false, d_scr.as_u64(), d_ov.as_u64(), d_oi.as_u64(), &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..40 {
                k.vhead_bitplane_draft_top3(d_w.as_u64(), v as i32, dim as i32, sl, 0, 0, d_x.as_u64(), nd, false, d_scr.as_u64(), d_ov.as_u64(), d_oi.as_u64(), &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            println!("  {label:28}: {:6.1} us", ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 40.0);
        }
    }
}
