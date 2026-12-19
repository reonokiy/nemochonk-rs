// Iteration-11 Step 1B unit tests (< 64 MB VRAM) & microbenches (< 256 MB VRAM while :8080 is live).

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

fn repack_w32(fmt: WeightFmt, src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    assert!(repack_sk_matrix_w32(fmt, src, &mut dst, rows, cols), "repack_sk_matrix_w32 failed");
    dst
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
fn test_iter11_s8k_pipe_and_xpose_b32_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1100_0001_AAAA_BBBB);

    let k_dim = 512usize;
    let n_dim = 256usize;
    let w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng);
    let w_w32 = repack_w32(WeightFmt::S8K, &w_nat, n_dim, k_dim);
    let d_w = DevBuf::from_slice(&w_w32).unwrap();

    for &m in &[8usize, 12, 16, 27] {
        let x: Vec<f32> = (0..m * k_dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: m * k_dim };
        let d_ref = DevBuf::<f32>::alloc_zeroed(m * n_dim).unwrap();
        let d_got = DevBuf::<f32>::alloc_zeroed(m * n_dim).unwrap();

        for &two_term in &[false, true] {
            k.quant_x_q8_g64(d_x.as_u64(), &q8, m as i32, k_dim as i32, two_term, &st).unwrap();
            let (v_old, v_new) = if m <= 16 { (8, 24) } else { (7, 25) };
            k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_ref.as_u64(), m as i32, two_term, v_old, &st).unwrap();
            k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_got.as_u64(), m as i32, two_term, v_new, &st).unwrap();
            st.synchronize().unwrap();
            let mut h_ref = vec![0.0f32; m * n_dim];
            let mut h_got = vec![0.0f32; m * n_dim];
            d_ref.copy_to_host(&mut h_ref).unwrap();
            d_got.copy_to_host(&mut h_got).unwrap();
            let diff = max_abs_diff(&h_ref, &h_got);
            assert!(diff < 1e-4, "s8k pipe m={m} 2t={two_term} max_abs={diff}");
        }
    }

    // Fused xpose_relu2_fwht_q8 BMT=32 (m=27) vs unfused baseline
    let m = 27usize;
    let x: Vec<f32> = (0..m * k_dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();
    let d_x = DevBuf::from_slice(&x).unwrap();
    let d_q0 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
    let d_q1 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
    let d_d0 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
    let d_d1 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
    let q8_in = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: m * k_dim };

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
    let d_yf = DevBuf::<f32>::alloc_zeroed(m * n_dim).unwrap();

    for &two_in in &[false, true] {
        for &two_out in &[false, true] {
            for &do_fwht in &[false, true] {
                k.quant_x_q8_g64(d_x.as_u64(), &q8_in, m as i32, k_dim as i32, two_in, &st).unwrap();
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n_dim as i32, k_dim as i32, &q8_in, d_yf.as_u64(), m as i32, two_in, true, &st).unwrap();
                k.clamped_relu2_fwht_q8(d_yf.as_u64(), 0, &yq_r, m as i32, n_dim as i32, 0.25, do_fwht, two_out, &st).unwrap();
                k.linear_s8k_w32_xpose_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8_in, &yq_g, 0, m as i32, 0.25, do_fwht, two_in, two_out, &st).unwrap();
                st.synchronize().unwrap();

                let mut qr = vec![0i8; m * n_dim];
                let mut qg = vec![0i8; m * n_dim];
                let mut dr = vec![0.0f32; m * (n_dim / 64)];
                let mut dg = vec![0.0f32; m * (n_dim / 64)];
                d_yq0_r.copy_to_host(&mut qr).unwrap();
                d_yq0_g.copy_to_host(&mut qg).unwrap();
                d_yd0_r.copy_to_host(&mut dr).unwrap();
                d_yd0_g.copy_to_host(&mut dg).unwrap();
                let mut ur = vec![0.0f32; m * n_dim];
                let mut ug = vec![0.0f32; m * n_dim];
                for i in 0..m * n_dim {
                    ur[i] = (qr[i] as f32) * dr[i / 64];
                    ug[i] = (qg[i] as f32) * dg[i / 64];
                }
                if two_out {
                    let mut qr1 = vec![0i8; m * n_dim];
                    let mut qg1 = vec![0i8; m * n_dim];
                    let mut dr1 = vec![0.0f32; m * (n_dim / 64)];
                    let mut dg1 = vec![0.0f32; m * (n_dim / 64)];
                    d_yq1_r.copy_to_host(&mut qr1).unwrap();
                    d_yq1_g.copy_to_host(&mut qg1).unwrap();
                    d_yd1_r.copy_to_host(&mut dr1).unwrap();
                    d_yd1_g.copy_to_host(&mut dg1).unwrap();
                    for i in 0..m * n_dim {
                        ur[i] += (qr1[i] as f32) * dr1[i / 64];
                        ug[i] += (qg1[i] as f32) * dg1[i / 64];
                    }
                }
                let cos = cosine_sim(&ur, &ug);
                assert!(cos > 0.99999, "xpose_relu2_fwht_q8_b32 two_in={two_in} two_out={two_out} fwht={do_fwht} cos={cos}");
            }
        }
    }
}

#[test]
fn test_iter11_wide_write_rmsnorm_q8_s3_d3072_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1100_0002_CCCC_DDDD);

    let s = 3usize;
    let d = 3072usize;
    let ng = d / 64;
    let w_logit = vec![0.2f32, -0.3, 0.5];
    let ret_logit = vec![1.0f32, 0.4, -0.2];
    let r_logit = vec![0.3f32, 0.1, -0.4];
    let sc_r_logit = vec![-0.2f32, 0.6, 0.1];
    let norm_w: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let sc_norm_w: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let d_wl = DevBuf::from_slice(&w_logit).unwrap();
    let d_rl = DevBuf::from_slice(&ret_logit).unwrap();
    let d_rm = DevBuf::from_slice(&r_logit).unwrap();
    let d_rsc = DevBuf::from_slice(&sc_r_logit).unwrap();
    let d_nw = DevBuf::from_slice(&norm_w).unwrap();
    let d_sc_nw = DevBuf::from_slice(&sc_norm_w).unwrap();

    for &t in &[8usize, 12, 27, 64] {
        let src: Vec<f32> = (0..t * s * d).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let ua: Vec<f32> = (0..t * d).map(|_| rng.next_f32(-0.8, 0.8)).collect();
        let ub: Vec<f32> = (0..t * d).map(|_| rng.next_f32(-0.4, 0.4)).collect();
        let d_src = DevBuf::from_slice(&src).unwrap();
        let d_ua = DevBuf::from_slice(&ua).unwrap();
        let d_ub = DevBuf::from_slice(&ub).unwrap();
        let d_dst_r = DevBuf::<f32>::alloc_zeroed(t * s * d).unwrap();
        let d_dst_g = DevBuf::<f32>::alloc_zeroed(t * s * d).unwrap();
        let d_out_r = DevBuf::<f32>::alloc_zeroed(t * d).unwrap();
        let d_out_g = DevBuf::<f32>::alloc_zeroed(t * d).unwrap();
        let d_sc_out_r = DevBuf::<f32>::alloc_zeroed(t * d).unwrap();
        let d_sc_out_g = DevBuf::<f32>::alloc_zeroed(t * d).unwrap();
        let d_q0_r = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
        let d_q1_r = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
        let d_d0_r = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
        let d_d1_r = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
        let d_q0_g = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
        let d_q1_g = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
        let d_d0_g = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
        let d_d1_g = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
        let d_sq0_r = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
        let d_sq1_r = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
        let d_sd0_r = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
        let d_sd1_r = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
        let d_sq0_g = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
        let d_sq1_g = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
        let d_sd0_g = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
        let d_sd1_g = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();

        let q8_r = SkQ8ActScratch { q0: d_q0_r.as_u64(), q1: d_q1_r.as_u64(), d0: d_d0_r.as_u64(), d1: d_d1_r.as_u64(), cap_elems: t * d };
        let q8_g = SkQ8ActScratch { q0: d_q0_g.as_u64(), q1: d_q1_g.as_u64(), d0: d_d0_g.as_u64(), d1: d_d1_g.as_u64(), cap_elems: t * d };
        let sq8_r = SkQ8ActScratch { q0: d_sq0_r.as_u64(), q1: d_sq1_r.as_u64(), d0: d_sd0_r.as_u64(), d1: d_sd1_r.as_u64(), cap_elems: t * d };
        let sq8_g = SkQ8ActScratch { q0: d_sq0_g.as_u64(), q1: d_sq1_g.as_u64(), d0: d_sd0_g.as_u64(), d1: d_sd1_g.as_u64(), cap_elems: t * d };

        for &(fwht, two_t) in &[(false, false), (true, true)] {
            k.wide_write_rmsnorm_q8_variant(
                d_src.as_u64(), d_dst_r.as_u64(), d_ua.as_u64(), d_ub.as_u64(),
                d_wl.as_u64(), d_rl.as_u64(), 0.9,
                d_rm.as_u64(), d_nw.as_u64(), d_out_r.as_u64(), &q8_r, fwht, two_t,
                d_rsc.as_u64(), d_sc_nw.as_u64(), d_sc_out_r.as_u64(), Some(&sq8_r), fwht, two_t,
                t as i32, s as i32, d as i32, 1e-6, false, &st,
            ).unwrap();
            k.wide_write_rmsnorm_q8_variant(
                d_src.as_u64(), d_dst_g.as_u64(), d_ua.as_u64(), d_ub.as_u64(),
                d_wl.as_u64(), d_rl.as_u64(), 0.9,
                d_rm.as_u64(), d_nw.as_u64(), d_out_g.as_u64(), &q8_g, fwht, two_t,
                d_rsc.as_u64(), d_sc_nw.as_u64(), d_sc_out_g.as_u64(), Some(&sq8_g), fwht, two_t,
                t as i32, s as i32, d as i32, 1e-6, true, &st,
            ).unwrap();
            st.synchronize().unwrap();

            let mut dst_r = vec![0.0f32; t * s * d];
            let mut dst_g = vec![0.0f32; t * s * d];
            let mut out_r = vec![0.0f32; t * d];
            let mut out_g = vec![0.0f32; t * d];
            let mut sc_r = vec![0.0f32; t * d];
            let mut sc_g = vec![0.0f32; t * d];
            d_dst_r.copy_to_host(&mut dst_r).unwrap();
            d_dst_g.copy_to_host(&mut dst_g).unwrap();
            d_out_r.copy_to_host(&mut out_r).unwrap();
            d_out_g.copy_to_host(&mut out_g).unwrap();
            d_sc_out_r.copy_to_host(&mut sc_r).unwrap();
            d_sc_out_g.copy_to_host(&mut sc_g).unwrap();
            assert!(max_abs_diff(&dst_r, &dst_g) < 1e-6, "dst t={t}");
            assert!(max_abs_diff(&out_r, &out_g) < 1e-5, "out t={t} fwht={fwht} two_t={two_t}");
            assert!(max_abs_diff(&sc_r, &sc_g) < 1e-5, "sc_out t={t} fwht={fwht} two_t={two_t}");

            let mut q0r = vec![0i8; t * d];
            let mut q0g = vec![0i8; t * d];
            let mut sq0r = vec![0i8; t * d];
            let mut sq0g = vec![0i8; t * d];
            d_q0_r.copy_to_host(&mut q0r).unwrap();
            d_q0_g.copy_to_host(&mut q0g).unwrap();
            d_sq0_r.copy_to_host(&mut sq0r).unwrap();
            d_sq0_g.copy_to_host(&mut sq0g).unwrap();
            let q0_diff = q0r.iter().zip(q0g.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
            let sq0_diff = sq0r.iter().zip(sq0g.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
            assert!(q0_diff <= 1, "q0 max LSB diff={q0_diff} t={t} fwht={fwht} two_t={two_t}");
            assert!(sq0_diff <= 1, "sc_q0 max LSB diff={sq0_diff} t={t} fwht={fwht} two_t={two_t}");
        }
    }
}

#[test]
fn test_iter11_gdp_dv64_tree_and_wy_2phase_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1100_0003_1234_5678);

    let (h_qk, h_v, k_hh, d_k, d_v) = (4usize, 12usize, 3usize, 128usize, 64usize);
    let logit_stride = h_v * (1 + k_hh);
    let og_stride = h_v * d_v;
    let s_elems = h_v * d_v * d_k;

    // 3A: Fused dv64_k3_w16 tree scan vs unfused gdp_recurrent_scan_tree_gated
    let parents: &[i32] = &[-1, 0, 1, 2, 0, 4, 1, 6, 2, 8, 4, 10];
    for &t in &[6usize, 8, 12] {
        let q: Vec<f32> = (0..t * h_qk * d_k).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let kk: Vec<f32> = (0..t * h_qk * k_hh * d_k).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let v: Vec<f32> = (0..t * h_v * k_hh * d_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let dl: Vec<f32> = (0..t * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let dtb: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let alog: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-2.5, -0.5)).collect();
        let og: Vec<f32> = (0..t * og_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let nw: Vec<f32> = (0..h_v * d_v).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let s0: Vec<f32> = (0..s_elems).map(|_| rng.next_f32(-0.2, 0.2)).collect();

        let d_q = DevBuf::from_slice(&q).unwrap();
        let dk_buf = DevBuf::from_slice(&kk).unwrap();
        let dv_buf = DevBuf::from_slice(&v).unwrap();
        let d_dl = DevBuf::from_slice(&dl).unwrap();
        let d_bl = DevBuf::from_slice(&dl[h_v..]).unwrap();
        let d_dtb = DevBuf::from_slice(&dtb).unwrap();
        let d_alog = DevBuf::from_slice(&alog).unwrap();
        let d_og = DevBuf::from_slice(&og).unwrap();
        let d_nw = DevBuf::from_slice(&nw).unwrap();
        let d_sr = DevBuf::from_slice(&s0).unwrap();
        let d_sg = DevBuf::from_slice(&s0).unwrap();
        let d_or = DevBuf::<f32>::alloc_zeroed(t * h_v * d_v).unwrap();
        let d_og_out = DevBuf::<f32>::alloc_zeroed(t * h_v * d_v).unwrap();
        let d_oscr = DevBuf::<f32>::alloc_zeroed(t * h_v * d_v).unwrap();
        let d_br_r = DevBuf::<f32>::alloc_zeroed(t * s_elems).unwrap();
        let d_br_g = DevBuf::<f32>::alloc_zeroed(t * s_elems).unwrap();
        let d_ck_r = DevBuf::<f32>::alloc_zeroed(4 * s_elems).unwrap();
        let d_ck_g = DevBuf::<f32>::alloc_zeroed(4 * s_elems).unwrap();
        let [p_lo, p_hi] = pack_tree_parents_u64x2(&parents[..t]);

        k.gdp_recurrent_scan_tree_gated(
            d_q.as_u64(), dk_buf.as_u64(), dv_buf.as_u64(), d_dl.as_u64(), d_bl.as_u64(),
            d_dtb.as_u64(), d_alog.as_u64(), d_sr.as_u64(), d_or.as_u64(), d_oscr.as_u64(),
            d_br_r.as_u64(), d_og.as_u64(), d_nw.as_u64(),
            t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
            logit_stride as i32, og_stride as i32, true, -2.0, 1e-6,
            d_ck_r.as_u64(), s_elems, 4, p_lo, p_hi, 0, &st,
        ).unwrap();
        k.gdp_recurrent_scan_gated_tree_dv64_w16(
            d_q.as_u64(), dk_buf.as_u64(), dv_buf.as_u64(), d_dl.as_u64(), d_bl.as_u64(),
            d_dtb.as_u64(), d_alog.as_u64(), d_sg.as_u64(), d_og_out.as_u64(),
            d_br_g.as_u64(), d_og.as_u64(), d_nw.as_u64(),
            t as i32, h_qk as i32, h_v as i32,
            logit_stride as i32, og_stride as i32, true, -2.0, 1e-6,
            d_ck_g.as_u64(), s_elems, 4, p_lo, p_hi, 0, &st,
        ).unwrap();
        st.synchronize().unwrap();

        let (mut or_h, mut og_h) = (vec![0.0f32; t * h_v * d_v], vec![0.0f32; t * h_v * d_v]);
        let (mut sr_h, mut sg_h) = (vec![0.0f32; s_elems], vec![0.0f32; s_elems]);
        let (mut ckr_h, mut ckg_h) = (vec![0.0f32; 4 * s_elems], vec![0.0f32; 4 * s_elems]);
        d_or.copy_to_host(&mut or_h).unwrap();
        d_og_out.copy_to_host(&mut og_h).unwrap();
        d_sr.copy_to_host(&mut sr_h).unwrap();
        d_sg.copy_to_host(&mut sg_h).unwrap();
        d_ck_r.copy_to_host(&mut ckr_h).unwrap();
        d_ck_g.copy_to_host(&mut ckg_h).unwrap();
        assert!(max_abs_diff(&or_h, &og_h) < 1e-5, "dv64 tree out t={t}");
        assert!(max_abs_diff(&sr_h, &sg_h) < 1e-5, "dv64 tree S t={t}");
        assert!(max_abs_diff(&ckr_h, &ckg_h) < 1e-5, "dv64 tree ck_S t={t}");
    }

    // 3B: 2-phase Chunkwise WY vs sequential gdp_recurrent_scan_gated at T = 64, 304, 512
    let wy_bytes = Rdna4Kernels::gdp_wy_scratch_bytes(h_v);
    let d_wy = DevBuf::<u8>::alloc_zeroed(wy_bytes).unwrap();
    for &t in &[64usize, 304, 512] {
        let q: Vec<f32> = (0..t * h_qk * d_k).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let kk: Vec<f32> = (0..t * h_qk * k_hh * d_k).map(|_| rng.next_f32(-0.15, 0.15)).collect();
        let v: Vec<f32> = (0..t * h_v * k_hh * d_v).map(|_| rng.next_f32(-0.4, 0.4)).collect();
        let dl: Vec<f32> = (0..t * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let dtb: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let alog: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-2.5, -0.5)).collect();
        let og: Vec<f32> = (0..t * og_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let nw: Vec<f32> = (0..h_v * d_v).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let s0: Vec<f32> = (0..s_elems).map(|_| rng.next_f32(-0.2, 0.2)).collect();

        let d_q = DevBuf::from_slice(&q).unwrap();
        let dk_buf = DevBuf::from_slice(&kk).unwrap();
        let dv_buf = DevBuf::from_slice(&v).unwrap();
        let d_dl = DevBuf::from_slice(&dl).unwrap();
        let d_bl = DevBuf::from_slice(&dl[h_v..]).unwrap();
        let d_dtb = DevBuf::from_slice(&dtb).unwrap();
        let d_alog = DevBuf::from_slice(&alog).unwrap();
        let d_og = DevBuf::from_slice(&og).unwrap();
        let d_nw = DevBuf::from_slice(&nw).unwrap();

        for &has_lb in &[false, true] {
            let d_sr = DevBuf::from_slice(&s0).unwrap();
            let d_sg = DevBuf::from_slice(&s0).unwrap();
            let d_or = DevBuf::<f32>::alloc_zeroed(t * h_v * d_v).unwrap();
            let d_og_out = DevBuf::<f32>::alloc_zeroed(t * h_v * d_v).unwrap();

            k.gdp_recurrent_scan_gated(
                d_q.as_u64(), dk_buf.as_u64(), dv_buf.as_u64(), d_dl.as_u64(), d_bl.as_u64(),
                d_dtb.as_u64(), d_alog.as_u64(), d_sr.as_u64(), d_or.as_u64(), 0,
                d_og.as_u64(), d_nw.as_u64(),
                t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
                logit_stride as i32, og_stride as i32, has_lb, -1.5, 1e-6, 0, 0, 0, &st,
            ).unwrap();
            k.gdp_recurrent_scan_chunk_wy_2phase(
                d_q.as_u64(), dk_buf.as_u64(), dv_buf.as_u64(), d_dl.as_u64(), d_bl.as_u64(),
                d_dtb.as_u64(), d_alog.as_u64(), d_sg.as_u64(), d_og_out.as_u64(),
                d_og.as_u64(), d_nw.as_u64(), d_wy.as_u64(), wy_bytes,
                t as i32, h_qk as i32, h_v as i32,
                logit_stride as i32, og_stride as i32, has_lb, -1.5, 1e-6, &st,
            ).unwrap();
            st.synchronize().unwrap();

            let (mut or_h, mut og_h) = (vec![0.0f32; t * h_v * d_v], vec![0.0f32; t * h_v * d_v]);
            let (mut sr_h, mut sg_h) = (vec![0.0f32; s_elems], vec![0.0f32; s_elems]);
            d_or.copy_to_host(&mut or_h).unwrap();
            d_og_out.copy_to_host(&mut og_h).unwrap();
            d_sr.copy_to_host(&mut sr_h).unwrap();
            d_sg.copy_to_host(&mut sg_h).unwrap();
            let o_diff = max_abs_diff(&or_h, &og_h);
            let o_cos = cosine_sim(&or_h, &og_h);
            let s_diff = max_abs_diff(&sr_h, &sg_h);
            let s_cos = cosine_sim(&sr_h, &sg_h);
            assert!(o_diff < 1e-4 && o_cos > 0.999999, "WY out t={t} has_lb={has_lb}: diff={o_diff} cos={o_cos}");
            assert!(s_diff < 1e-4 && s_cos > 0.999999, "WY S t={t} has_lb={has_lb}: diff={s_diff} cos={s_cos}");
        }
    }
}

#[test]
fn test_iter11_batched_replay_gdp_and_compact_kv_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1100_0004_9999_8888);

    // 1. Batched GDP replay (3 layers) vs individual replay
    let (n_layers, h_qk, h_v, k_hh, d_k, d_v) = (3usize, 4usize, 8usize, 3usize, 128usize, 64usize);
    let c_q = h_qk * d_k;
    let c_k = h_qk * k_hh * d_k;
    let c_v = h_v * k_hh * d_v;
    let logit_stride = h_v * (1 + k_hh);
    let src_stride = c_q + c_k + c_v + logit_stride;
    let s_elems = h_v * d_v * d_k;
    let layer_qkv_stride = 16 * (c_q + c_k + c_v);

    let mut ctrl = DevStepCtrl::default();
    ctrl.set_compact_offs(&[0, 2, 5, 6, 9]);
    let d_ctrl = DevBuf::from_slice(&[ctrl]).unwrap();

    // Keep owned device buffers per layer
    #[allow(dead_code)]
    struct LayerBufs {
        src: DevBuf<f32>,
        snap_q: DevBuf<f32>, snap_k: DevBuf<f32>, snap_v: DevBuf<f32>, snap_s: DevBuf<f32>,
        st_q_r: DevBuf<f32>, st_k_r: DevBuf<f32>, st_v_r: DevBuf<f32>, st_s_r: DevBuf<f32>,
        st_q_g: DevBuf<f32>, st_k_g: DevBuf<f32>, st_v_g: DevBuf<f32>, st_s_g: DevBuf<f32>,
        w_q: DevBuf<f32>, w_k: DevBuf<f32>, w_v: DevBuf<f32>,
        logits: DevBuf<f32>, dtb: DevBuf<f32>, alog: DevBuf<f32>,
    }
    let mut layers = Vec::new();
    let mut descs = Vec::new();
    for _ in 0..n_layers {
        let mk = |n: usize, lo: f32, hi: f32, r: &mut Rng| -> Vec<f32> { (0..n).map(|_| r.next_f32(lo, hi)).collect() };
        let lb = LayerBufs {
            src: DevBuf::from_slice(&mk(16 * src_stride, -0.4, 0.4, &mut rng)).unwrap(),
            snap_q: DevBuf::from_slice(&mk(3 * c_q, -0.3, 0.3, &mut rng)).unwrap(),
            snap_k: DevBuf::from_slice(&mk(3 * c_k, -0.3, 0.3, &mut rng)).unwrap(),
            snap_v: DevBuf::from_slice(&mk(3 * c_v, -0.3, 0.3, &mut rng)).unwrap(),
            snap_s: DevBuf::from_slice(&mk(s_elems, -0.2, 0.2, &mut rng)).unwrap(),
            st_q_r: DevBuf::<f32>::alloc_zeroed(3 * c_q).unwrap(),
            st_k_r: DevBuf::<f32>::alloc_zeroed(3 * c_k).unwrap(),
            st_v_r: DevBuf::<f32>::alloc_zeroed(3 * c_v).unwrap(),
            st_s_r: DevBuf::<f32>::alloc_zeroed(s_elems).unwrap(),
            st_q_g: DevBuf::<f32>::alloc_zeroed(3 * c_q).unwrap(),
            st_k_g: DevBuf::<f32>::alloc_zeroed(3 * c_k).unwrap(),
            st_v_g: DevBuf::<f32>::alloc_zeroed(3 * c_v).unwrap(),
            st_s_g: DevBuf::<f32>::alloc_zeroed(s_elems).unwrap(),
            w_q: DevBuf::from_slice(&mk(c_q * 4, -0.3, 0.3, &mut rng)).unwrap(),
            w_k: DevBuf::from_slice(&mk(c_k * 4, -0.3, 0.3, &mut rng)).unwrap(),
            w_v: DevBuf::from_slice(&mk(c_v * 4, -0.3, 0.3, &mut rng)).unwrap(),
            logits: DevBuf::from_slice(&mk(16 * logit_stride, -0.8, 0.8, &mut rng)).unwrap(),
            dtb: DevBuf::from_slice(&mk(h_v, -0.2, 0.2, &mut rng)).unwrap(),
            alog: DevBuf::from_slice(&mk(h_v, -2.0, -0.5, &mut rng)).unwrap(),
        };
        descs.push(GdpReplayLayerDesc {
            src_q_addr: lb.src.as_u64(),
            src_k_addr: lb.src.as_u64() + (c_q * 4) as u64,
            src_v_addr: lb.src.as_u64() + ((c_q + c_k) * 4) as u64,
            snap_q_addr: lb.snap_q.as_u64(),
            snap_k_addr: lb.snap_k.as_u64(),
            snap_v_addr: lb.snap_v.as_u64(),
            state_q_addr: lb.st_q_g.as_u64(),
            state_k_addr: lb.st_k_g.as_u64(),
            state_v_addr: lb.st_v_g.as_u64(),
            w_q_addr: lb.w_q.as_u64(),
            w_k_addr: lb.w_k.as_u64(),
            w_v_addr: lb.w_v.as_u64(),
            decay_logit_addr: lb.src.as_u64() + ((c_q + c_k + c_v) * 4) as u64,
            beta_logit_addr: lb.src.as_u64() + ((c_q + c_k + c_v + h_v) * 4) as u64,
            dt_bias_addr: lb.dtb.as_u64(),
            a_log_addr: lb.alog.as_u64(),
            snap_s_addr: lb.snap_s.as_u64(),
            state_s_addr: lb.st_s_g.as_u64(),
            src_stride: src_stride as i32,
            logit_stride: src_stride as i32,
            h_qk: h_qk as i32,
            h_v: h_v as i32,
            k_hh: k_hh as i32,
            d_k: d_k as i32,
            d_v: d_v as i32,
            has_lb: 1,
            q_scale: (d_k as f32).powf(-0.5),
            eps: 1e-6,
            lb: -1.5,
            pad: 0,
        });
        layers.push(lb);
    }
    let d_descs = DevBuf::from_slice(&descs).unwrap();
    let d_scr = DevBuf::<f32>::alloc_zeroed(n_layers * layer_qkv_stride).unwrap();
    let d_oq = DevBuf::<f32>::alloc_zeroed(16 * c_q).unwrap();
    let d_ok = DevBuf::<f32>::alloc_zeroed(16 * c_k).unwrap();
    let d_ov = DevBuf::<f32>::alloc_zeroed(16 * c_v).unwrap();

    for lb in &layers {
        k.replay_gdp_from_proj_cache_tree(
            lb.src.as_u64(),
            lb.src.as_u64() + (c_q * 4) as u64,
            lb.src.as_u64() + ((c_q + c_k) * 4) as u64,
            lb.src.as_u64() + ((c_q + c_k + c_v) * 4) as u64,
            lb.src.as_u64() + ((c_q + c_k + c_v + h_v) * 4) as u64,
            src_stride as i32,
            lb.snap_q.as_u64(), lb.snap_k.as_u64(), lb.snap_v.as_u64(), lb.snap_s.as_u64(),
            lb.st_q_r.as_u64(), lb.st_k_r.as_u64(), lb.st_v_r.as_u64(), lb.st_s_r.as_u64(),
            lb.w_q.as_u64(), lb.w_k.as_u64(), lb.w_v.as_u64(),
            lb.dtb.as_u64(), lb.alog.as_u64(),
            d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), 0,
            h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
            true, -1.5, (d_k as f32).powf(-0.5), 1e-6, d_ctrl.as_u64(), &st,
        ).unwrap();
    }
    let max_conv_blocks = (h_qk * (1 + k_hh) + (c_v + 127) / 128) as u32;
    let max_dv_blocks = ((d_v + 3) / 4) as u32;
    k.replay_gdp_all_layers_tree(
        d_descs.as_u64(), n_layers as i32, max_conv_blocks, max_dv_blocks, h_v as u32,
        d_scr.as_u64(), layer_qkv_stride as u64, d_ctrl.as_u64(), &st,
    ).unwrap();
    st.synchronize().unwrap();

    for (li, lb) in layers.iter().enumerate() {
        let (mut sr, mut sg) = (vec![0.0f32; s_elems], vec![0.0f32; s_elems]);
        lb.st_s_r.copy_to_host(&mut sr).unwrap();
        lb.st_s_g.copy_to_host(&mut sg).unwrap();
        assert_eq!(sr, sg, "batched gdp replay state_S layer {li} mismatch");
        let (mut qr, mut qg) = (vec![0.0f32; 3 * c_q], vec![0.0f32; 3 * c_q]);
        lb.st_q_r.copy_to_host(&mut qr).unwrap();
        lb.st_q_g.copy_to_host(&mut qg).unwrap();
        assert_eq!(qr, qg, "batched gdp replay state_q layer {li} mismatch");
    }

    // 2. Batched KV compaction across page boundary (base_pos=4092, 4 layers: target & mtp, with & without idx_k)
    let kv_dim = 256usize;
    let idx_dim = 128usize;
    let mut k_pages_all = Vec::new();
    let mut cdescs = Vec::new();
    let mut cctrl = DevStepCtrl::default();
    cctrl.target_pos = 4092;
    cctrl.mtp_pos = 4091;
    cctrl.set_compact_offs(&[0, 3, 5, 8, 9]);
    let d_cctrl = DevBuf::from_slice(&[cctrl]).unwrap();
    #[allow(dead_code)]
    struct KvPair {
        kq_r: [DevBuf<u8>; 2], ks_r: [DevBuf<f32>; 2], vq_r: [DevBuf<u8>; 2], vs_r: [DevBuf<f32>; 2],
        kq_g: [DevBuf<u8>; 2], ks_g: [DevBuf<f32>; 2], vq_g: [DevBuf<u8>; 2], vs_g: [DevBuf<f32>; 2],
        ikq_r: [DevBuf<u8>; 2], iks_r: [DevBuf<f32>; 2], ikq_g: [DevBuf<u8>; 2], iks_g: [DevBuf<f32>; 2],
        tkq_r: DevBuf<u64>, tks_r: DevBuf<u64>, tvq_r: DevBuf<u64>, tvs_r: DevBuf<u64>, tikq_r: DevBuf<u64>, tiks_r: DevBuf<u64>,
        tkq_g: DevBuf<u64>, tks_g: DevBuf<u64>, tvq_g: DevBuf<u64>, tvs_g: DevBuf<u64>, tikq_g: DevBuf<u64>, tiks_g: DevBuf<u64>,
        has_idx: bool, use_mtp: bool,
    }
    for li in 0..4usize {
        let mk_u8 = |r: &mut Rng| -> Vec<u8> { (0..16 * kv_dim).map(|_| (r.next_u64() & 0xFF) as u8).collect() };
        let mk_f = |r: &mut Rng| -> Vec<f32> { (0..16 * (kv_dim / 128)).map(|_| r.next_f32(0.01, 1.0)).collect() };
        let p0_kq = vec![0u8; (4096 - 16) * kv_dim];
        let mut p0_kq_full = p0_kq; p0_kq_full.extend_from_slice(&mk_u8(&mut rng));
        let p1_kq = mk_u8(&mut rng);
        let mut p0_vq_full = vec![0u8; (4096 - 16) * kv_dim]; p0_vq_full.extend_from_slice(&mk_u8(&mut rng));
        let p1_vq = mk_u8(&mut rng);
        let mut p0_ks_full = vec![0.0f32; (4096 - 16) * (kv_dim / 128)]; p0_ks_full.extend_from_slice(&mk_f(&mut rng));
        let p1_ks = mk_f(&mut rng);
        let mut p0_vs_full = vec![0.0f32; (4096 - 16) * (kv_dim / 128)]; p0_vs_full.extend_from_slice(&mk_f(&mut rng));
        let p1_vs = mk_f(&mut rng);
        let p0_ikq_full = { let mut v = vec![0u8; (4096 - 16) * idx_dim]; v.extend((0..16 * idx_dim).map(|_| (rng.next_u64() & 0xFF) as u8)); v };
        let p1_ikq: Vec<u8> = (0..16 * idx_dim).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
        let p0_iks_full = { let mut v = vec![0.0f32; 4096 - 16]; v.extend((0..16).map(|_| rng.next_f32(0.01, 1.0))); v };
        let p1_iks: Vec<f32> = (0..16).map(|_| rng.next_f32(0.01, 1.0)).collect();

        let kq_r = [DevBuf::from_slice(&p0_kq_full).unwrap(), DevBuf::from_slice(&p1_kq).unwrap()];
        let ks_r = [DevBuf::from_slice(&p0_ks_full).unwrap(), DevBuf::from_slice(&p1_ks).unwrap()];
        let vq_r = [DevBuf::from_slice(&p0_vq_full).unwrap(), DevBuf::from_slice(&p1_vq).unwrap()];
        let vs_r = [DevBuf::from_slice(&p0_vs_full).unwrap(), DevBuf::from_slice(&p1_vs).unwrap()];
        let kq_g = [DevBuf::from_slice(&p0_kq_full).unwrap(), DevBuf::from_slice(&p1_kq).unwrap()];
        let ks_g = [DevBuf::from_slice(&p0_ks_full).unwrap(), DevBuf::from_slice(&p1_ks).unwrap()];
        let vq_g = [DevBuf::from_slice(&p0_vq_full).unwrap(), DevBuf::from_slice(&p1_vq).unwrap()];
        let vs_g = [DevBuf::from_slice(&p0_vs_full).unwrap(), DevBuf::from_slice(&p1_vs).unwrap()];
        let ikq_r = [DevBuf::from_slice(&p0_ikq_full).unwrap(), DevBuf::from_slice(&p1_ikq).unwrap()];
        let iks_r = [DevBuf::from_slice(&p0_iks_full).unwrap(), DevBuf::from_slice(&p1_iks).unwrap()];
        let ikq_g = [DevBuf::from_slice(&p0_ikq_full).unwrap(), DevBuf::from_slice(&p1_ikq).unwrap()];
        let iks_g = [DevBuf::from_slice(&p0_iks_full).unwrap(), DevBuf::from_slice(&p1_iks).unwrap()];
        let tkq_r = DevBuf::from_slice(&[kq_r[0].as_u64(), kq_r[1].as_u64()]).unwrap();
        let tks_r = DevBuf::from_slice(&[ks_r[0].as_u64(), ks_r[1].as_u64()]).unwrap();
        let tvq_r = DevBuf::from_slice(&[vq_r[0].as_u64(), vq_r[1].as_u64()]).unwrap();
        let tvs_r = DevBuf::from_slice(&[vs_r[0].as_u64(), vs_r[1].as_u64()]).unwrap();
        let tikq_r = DevBuf::from_slice(&[ikq_r[0].as_u64(), ikq_r[1].as_u64()]).unwrap();
        let tiks_r = DevBuf::from_slice(&[iks_r[0].as_u64(), iks_r[1].as_u64()]).unwrap();
        let tkq_g = DevBuf::from_slice(&[kq_g[0].as_u64(), kq_g[1].as_u64()]).unwrap();
        let tks_g = DevBuf::from_slice(&[ks_g[0].as_u64(), ks_g[1].as_u64()]).unwrap();
        let tvq_g = DevBuf::from_slice(&[vq_g[0].as_u64(), vq_g[1].as_u64()]).unwrap();
        let tvs_g = DevBuf::from_slice(&[vs_g[0].as_u64(), vs_g[1].as_u64()]).unwrap();
        let tikq_g = DevBuf::from_slice(&[ikq_g[0].as_u64(), ikq_g[1].as_u64()]).unwrap();
        let tiks_g = DevBuf::from_slice(&[iks_g[0].as_u64(), iks_g[1].as_u64()]).unwrap();
        let has_idx = li % 2 == 0;
        let use_mtp = li == 3;
        cdescs.push(AttnCompactLayerDesc {
            k_q_pages_addr: tkq_g.as_u64(), k_s_pages_addr: tks_g.as_u64(),
            v_q_pages_addr: tvq_g.as_u64(), v_s_pages_addr: tvs_g.as_u64(),
            ik_q_pages_addr: if has_idx { tikq_g.as_u64() } else { 0 },
            ik_s_pages_addr: if has_idx { tiks_g.as_u64() } else { 0 },
            kv_dim: kv_dim as i32,
            idx_k_dim: if has_idx { idx_dim as i32 } else { 0 },
            use_mtp_pos: if use_mtp { 1 } else { 0 },
            pad: 0,
        });
        k_pages_all.push(KvPair { kq_r, ks_r, vq_r, vs_r, kq_g, ks_g, vq_g, vs_g, ikq_r, iks_r, ikq_g, iks_g, tkq_r, tks_r, tvq_r, tvs_r, tikq_r, tiks_r, tkq_g, tks_g, tvq_g, tvs_g, tikq_g, tiks_g, has_idx, use_mtp });
    }
    let d_cdescs = DevBuf::from_slice(&cdescs).unwrap();
    for kp in &k_pages_all {
        let kv_r = PagedKvPtrs { k_q_pages: kp.tkq_r.as_u64(), k_s_pages: kp.tks_r.as_u64(), v_q_pages: kp.tvq_r.as_u64(), v_s_pages: kp.tvs_r.as_u64() };
        k.compact_paged_kv_rows_fp8_t16(
            &kv_r,
            if kp.has_idx { kp.tikq_r.as_u64() } else { 0 },
            if kp.has_idx { kp.tiks_r.as_u64() } else { 0 },
            0, 0, 0, 0, kv_dim as i32, if kp.has_idx { idx_dim as i32 } else { 0 },
            d_cctrl.as_u64(), kp.use_mtp, &st,
        ).unwrap();
    }
    k.compact_paged_kv_all_layers_fp8_ctrl(d_cdescs.as_u64(), 4, kv_dim as i32, 0, 0, 0, 0, d_cctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    for (li, kp) in k_pages_all.iter().enumerate() {
        let (mut r0, mut g0) = (vec![0u8; 4096 * kv_dim], vec![0u8; 4096 * kv_dim]);
        kp.kq_r[0].copy_to_host(&mut r0).unwrap();
        kp.kq_g[0].copy_to_host(&mut g0).unwrap();
        assert_eq!(r0[(4096 - 16) * kv_dim..], g0[(4096 - 16) * kv_dim..], "kv compact p0 layer {li}");
        let (mut r1, mut g1) = (vec![0u8; 16 * kv_dim], vec![0u8; 16 * kv_dim]);
        kp.kq_r[1].copy_to_host(&mut r1).unwrap();
        kp.kq_g[1].copy_to_host(&mut g1).unwrap();
        assert_eq!(r1, g1, "kv compact p1 layer {li}");
        let (mut sr1, mut sg1) = (vec![0.0f32; 16 * (kv_dim / 128)], vec![0.0f32; 16 * (kv_dim / 128)]);
        kp.vs_r[1].copy_to_host(&mut sr1).unwrap();
        kp.vs_g[1].copy_to_host(&mut sg1).unwrap();
        assert_eq!(sr1, sg1, "vs compact p1 layer {li}");
        if kp.has_idx {
            let (mut ir1, mut ig1) = (vec![0u8; 16 * idx_dim], vec![0u8; 16 * idx_dim]);
            kp.ikq_r[1].copy_to_host(&mut ir1).unwrap();
            kp.ikq_g[1].copy_to_host(&mut ig1).unwrap();
            assert_eq!(ir1, ig1, "idx compact p1 layer {li}");
        }
    }
}

#[test]
fn test_iter11_moe_cv1_pipe_doorbell_nt_and_multidepth_tree() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1100_0005_FEDC_BA98);

    // 1. MoE cv1_pipe (mode=5) vs cv1 (mode=2) parity on S2_K & S3_K
    let (e, e_gpu, topk, latent, inter) = (32usize, 16usize, 8usize, 512usize, 512usize);
    for &fmt in &[WeightFmt::S2K, WeightFmt::S3K] {
        let sb = fmt.sk_superblock_bytes();
        let w1_nat = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
        let w2_nat = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
        let w1_w32 = repack_w32(fmt, &w1_nat, inter, latent);
        let w2_w32 = repack_w32(fmt, &w2_nat, latent, inter);
        let w1_bytes = w1_w32.len();
        let w2_bytes = w2_w32.len();
        assert_eq!(w1_bytes, inter * (latent / 256) * sb);
        let mut arena = vec![0u8; e_gpu * (w1_bytes + w2_bytes)];
        let mut descs = vec![GpuExpertDescDev::default(); e];
        for i in 0..e_gpu {
            let off1 = i * (w1_bytes + w2_bytes);
            let off2 = off1 + w1_bytes;
            arena[off1..off2].copy_from_slice(&w1_w32);
            arena[off2..off2 + w2_bytes].copy_from_slice(&w2_w32);
            descs[i] = GpuExpertDescDev { w1_off: off1 as u64, w2_off: off2 as u64, w1_scale_off: 0, w2_scale_off: 0, code: fmt as u8, resident: 1, layout_flags: 1, pad: 0 };
        }
        let d_arena = DevBuf::from_slice(&arena).unwrap();
        let d_descs = DevBuf::from_slice(&descs).unwrap();

        for &tc in &[8usize, 12, 14, 27] {
            let p = tc * topk;
            let z: Vec<f32> = (0..tc * latent).map(|_| rng.next_f32(-0.8, 0.8)).collect();
            let mut tidx = vec![0i32; p];
            let mut tw = vec![0.0f32; p];
            for t in 0..tc {
                for kk in 0..topk {
                    tidx[t * topk + kk] = ((t * 3 + kk * 2) % e_gpu) as i32;
                    tw[t * topk + kk] = 1.0 / (topk as f32);
                }
            }
            let d_z = DevBuf::from_slice(&z).unwrap();
            let d_tidx = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();
            let d_groups = DevBuf::<GpuActiveGroup>::alloc_zeroed(e).unwrap();
            let d_tok_ids = DevBuf::<i32>::alloc_zeroed(p).unwrap();
            let d_pair_w = DevBuf::<f32>::alloc_zeroed(p).unwrap();
            let d_sdot = DevBuf::<i32>::alloc_zeroed(e).unwrap();
            let d_wtiles = DevBuf::<MoeWmmaTile>::alloc_zeroed(p).unwrap();
            let d_counts = DevBuf::<i32>::alloc_zeroed(8).unwrap();
            let d_zq0 = DevBuf::<i8>::alloc_zeroed(tc * latent).unwrap();
            let d_zq1 = DevBuf::<i8>::alloc_zeroed(tc * latent).unwrap();
            let d_zd0 = DevBuf::<f32>::alloc_zeroed(tc * (latent / 64)).unwrap();
            let d_zd1 = DevBuf::<f32>::alloc_zeroed(tc * (latent / 64)).unwrap();
            let d_hq0 = DevBuf::<i8>::alloc_zeroed(p * inter).unwrap();
            let d_hq1 = DevBuf::<i8>::alloc_zeroed(p * inter).unwrap();
            let d_hd0 = DevBuf::<f32>::alloc_zeroed(p * (inter / 64)).unwrap();
            let d_hd1 = DevBuf::<f32>::alloc_zeroed(p * (inter / 64)).unwrap();
            let bufs = GroupedMoeBuffers {
                groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
                orig_pair_ids: 0, y_pairs: 0, sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wtiles.as_u64(),
                counts: d_counts.as_u64(), cpu_cnt_opt: 0,
                z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: tc * latent },
                h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: p * inter },
                h_pairs_f32: 0,
            };
            let d_out_r = DevBuf::<f32>::alloc_zeroed(tc * latent).unwrap();
            let d_out_g = DevBuf::<f32>::alloc_zeroed(tc * latent).unwrap();
            for &two_term in &[false, true] {
                k.gpu_moe_grouped_w32_mode(fmt, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out_r.as_u64(), tc as i32, e as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 0.25, true, two_term, true, true, false, false, Some(2), &st).unwrap();
                k.gpu_moe_grouped_w32_mode(fmt, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out_g.as_u64(), tc as i32, e as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 0.25, true, two_term, true, true, false, false, Some(5), &st).unwrap();
                st.synchronize().unwrap();
                let (mut hr, mut hg) = (vec![0.0f32; tc * latent], vec![0.0f32; tc * latent]);
                d_out_r.copy_to_host(&mut hr).unwrap();
                d_out_g.copy_to_host(&mut hg).unwrap();
                let cos = cosine_sim(&hr, &hg);
                let diff = max_abs_diff(&hr, &hg);
                assert!(cos > 0.999999 && diff < 1e-4, "moe cv1_pipe {fmt:?} tc={tc} 2t={two_term}: diff={diff} cos={cos}");
            }
        }
    }

    // 2. Non-temporal doorbell write parity
    let (n_pairs, n_z) = (128usize, 8 * 768usize);
    let tot = 2 * n_pairs + n_z;
    let tidx: Vec<i32> = (0..n_pairs).map(|i| (i % 512) as i32).collect();
    let tw: Vec<f32> = (0..n_pairs).map(|i| (i as f32) * 0.01).collect();
    let z: Vec<f32> = (0..n_z).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let d_tidx = DevBuf::from_slice(&tidx).unwrap();
    let d_tw = DevBuf::from_slice(&tw).unwrap();
    let d_z = DevBuf::from_slice(&z).unwrap();
    let mut pay_r = PinnedMappedBuf::<u32>::alloc_mapped(tot).unwrap();
    let mut pay_g = PinnedMappedBuf::<u32>::alloc_mapped(tot).unwrap();
    let mut seq_r = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
    let mut seq_g = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
    pay_r.as_mut_slice().fill(0);
    pay_g.as_mut_slice().fill(0);
    seq_r.as_mut_slice()[0] = 0;
    seq_g.as_mut_slice()[0] = 0;
    k.write_moe_doorbell(d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), pay_r.dev_ptr(), seq_r.dev_ptr(), n_pairs as i32, n_z as i32, 42, &st).unwrap();
    k.write_moe_doorbell_nt(d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), pay_g.dev_ptr(), seq_g.dev_ptr(), n_pairs as i32, n_z as i32, 42, &st).unwrap();
    st.synchronize().unwrap();
    assert_eq!(pay_r.as_slice(), pay_g.as_slice(), "doorbell_nt payload mismatch");
    assert_eq!(seq_r.as_slice()[0], 42);
    assert_eq!(seq_g.as_slice()[0], 42);

    // 3. Multi-depth 2-beam hybrid tree (fork0 + fork1 + fork2 with d_fork_cont[0..3], prob0=0.955 < 0.97, MAX_GDN_SAVE=12)
    let ids: Vec<i32> = vec![10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42];
    let vals: Vec<f32> = vec![3.1, 0.0, -10.0, 5.0, 4.9, 1.0, 5.0, 4.9, 1.0, 5.0, 4.8, 1.0]; // prob0(0) ~= 0.9569 < 0.97
    let d_ids = DevBuf::from_slice(&ids).unwrap();
    let d_vals = DevBuf::from_slice(&vals).unwrap();
    let d_fc = DevBuf::from_slice(&[701i32, -1, -1, 702, -1, -1, 703, -1, -1]).unwrap();
    let d_sl0 = DevBuf::from_slice(&[0i32]).unwrap();
    let d_so0 = DevBuf::from_slice(&[0i32]).unwrap();
    let d_vtok = DevBuf::<i32>::alloc_zeroed(16).unwrap();
    let d_ctrl = DevBuf::from_slice(&[DevStepCtrl::default()]).unwrap();
    k.build_hybrid_tree(12, 0, d_ids.as_u64(), d_vals.as_u64(), 4, 0, d_sl0.as_u64(), d_so0.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    let mut vt = [0i32; 16];
    let mut ctrl = [DevStepCtrl::default()];
    d_vtok.copy_to_host(&mut vt).unwrap();
    d_ctrl.copy_to_host(&mut ctrl).unwrap();
    assert_eq!(&vt[..12], &[0, 10, 20, 30, 40, 11, 701, 21, 702, 12, 31, 703], "multi-depth 2-beam tree: {:?}", &vt[..12]);
    assert_eq!(ctrl[0].tree_parents[6], 5); // 701 -> fork0 (slot 5)
    assert_eq!(ctrl[0].tree_parents[8], 7); // 702 -> fork1 (slot 7)
    assert_eq!(ctrl[0].tree_parents[11], 10); // 703 -> fork2 (slot 10)

    // Verify unpack_2beam_d1 writes stride-3 [in_ids[3], in_ids[4], -1]
    let d_out_i = DevBuf::<i32>::alloc_zeroed(3).unwrap();
    let d_out_v = DevBuf::<f32>::alloc_zeroed(3).unwrap();
    let d_fc_s = DevBuf::from_slice(&[-5i32, -777i32, -888i32, -999i32]).unwrap();
    k.mtp_unpack_2beam_d1(d_ids.as_u64(), d_vals.as_u64(), d_out_i.as_u64(), d_out_v.as_u64(), d_fc_s.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    let mut fcs = [0i32; 4];
    d_fc_s.copy_to_host(&mut fcs).unwrap();
    assert_eq!(fcs, [20, 21, -1, -999]);
}

#[test]
#[ignore]
fn bench_iter11_all_kernels() {
    let dev = HipDevice::init(0).unwrap();
    let (free_b, _) = dev.mem_info().unwrap();
    println!("\n=== Iter-11 Microbenches (GPU free: {:.1} MiB) ===", free_b as f64 / (1024.0 * 1024.0));
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let (ev0, ev1) = (HipEvent::new().unwrap(), HipEvent::new().unwrap());
    let mut rng = Rng(0x1111_AAAA_BBBB_CCCC);

    // 1. S8_K_W32 b16n32_pipe / b32n32_pipe vs old b16n32 / b32n32
    println!("\n--- 1. S8_K_W32 Pipe (2T) ---");
    for &(k_dim, n_dim) in &[(3072usize, 12512usize), (3072, 4096), (5632, 3072), (12288, 3072)] {
        let w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng);
        let w_w32 = repack_w32(WeightFmt::S8K, &w_nat, n_dim, k_dim);
        let d_w = DevBuf::from_slice(&w_w32).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(32 * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(32 * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(32 * (k_dim / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(32 * (k_dim / 64)).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: 32 * k_dim };
        let d_y = DevBuf::<f32>::alloc_zeroed(32 * n_dim).unwrap();
        for &m in &[8usize, 12, 16, 27] {
            let (v_old, v_new) = if m <= 16 { (8, 24) } else { (7, 25) };
            for &two_t in &[false, true] {
                let us_old = time_us(&st, &ev0, &ev1, 5, 40, || {
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_y.as_u64(), m as i32, two_t, v_old, &st).unwrap();
                });
                let us_new = time_us(&st, &ev0, &ev1, 5, 40, || {
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_y.as_u64(), m as i32, two_t, v_new, &st).unwrap();
                });
                println!("  K={k_dim:5} N={n_dim:5} M={m:2} 2t={two_t}: old={us_old:6.2} us | pipe={us_new:6.2} us ({:.2}x)", us_old / us_new);
            }
        }
    }

    // 2. xpose_relu2_fwht_q8_b32 vs unfused (K=3072, N=5632, M=27)
    println!("\n--- 2. S8_K_W32 xpose_relu2_fwht_q8 BMT=32 (K=3072, N=5632, M=27) ---");
    {
        let (k_dim, n_dim, m) = (3072usize, 5632usize, 27usize);
        let w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng);
        let w_w32 = repack_w32(WeightFmt::S8K, &w_nat, n_dim, k_dim);
        let d_w = DevBuf::from_slice(&w_w32).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: m * k_dim };
        let d_yq0 = DevBuf::<i8>::alloc_zeroed(m * n_dim).unwrap();
        let d_yq1 = DevBuf::<i8>::alloc_zeroed(m * n_dim).unwrap();
        let d_yd0 = DevBuf::<f32>::alloc_zeroed(m * (n_dim / 64)).unwrap();
        let d_yd1 = DevBuf::<f32>::alloc_zeroed(m * (n_dim / 64)).unwrap();
        let yq = SkQ8ActScratch { q0: d_yq0.as_u64(), q1: d_yq1.as_u64(), d0: d_yd0.as_u64(), d1: d_yd1.as_u64(), cap_elems: m * n_dim };
        let d_yf = DevBuf::<f32>::alloc_zeroed(m * n_dim).unwrap();
        for &two_in in &[false, true] {
            let us_unfused = time_us(&st, &ev0, &ev1, 5, 40, || {
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, d_yf.as_u64(), m as i32, two_in, true, &st).unwrap();
                k.clamped_relu2_fwht_q8(d_yf.as_u64(), 0, &yq, m as i32, n_dim as i32, 0.25, true, two_in, &st).unwrap();
            });
            let us_fused = time_us(&st, &ev0, &ev1, 5, 40, || {
                k.linear_s8k_w32_xpose_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &q8, &yq, 0, m as i32, 0.25, true, two_in, two_in, &st).unwrap();
            });
            println!("  2t={two_in}: unfused={us_unfused:6.2} us | b32_fused={us_fused:6.2} us ({:.2}x)", us_unfused / us_fused);
        }
    }

    // 3. wide_write_rmsnorm_q8_s3_d3072 vs old block=256
    println!("\n--- 3. wide_write_rmsnorm_q8_s3_d3072 ---");
    {
        let (s, d, ng) = (3usize, 3072usize, 48usize);
        let d_wl = DevBuf::from_slice(&[0.2f32, -0.3, 0.5]).unwrap();
        let d_rl = DevBuf::from_slice(&[1.0f32, 0.4, -0.2]).unwrap();
        let d_rm = DevBuf::from_slice(&[0.3f32, 0.1, -0.4]).unwrap();
        let d_rsc = DevBuf::from_slice(&[-0.2f32, 0.6, 0.1]).unwrap();
        let d_nw = DevBuf::from_slice(&vec![1.0f32; d]).unwrap();
        let d_sc_nw = DevBuf::from_slice(&vec![1.0f32; d]).unwrap();
        for &t in &[8usize, 12, 27, 304] {
            let d_src = DevBuf::<f32>::alloc_zeroed(t * s * d).unwrap();
            let d_dst = DevBuf::<f32>::alloc_zeroed(t * s * d).unwrap();
            let d_ua = DevBuf::<f32>::alloc_zeroed(t * d).unwrap();
            let d_ub = DevBuf::<f32>::alloc_zeroed(t * d).unwrap();
            let d_q0 = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
            let d_q1 = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
            let d_d0 = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
            let d_d1 = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
            let d_sq0 = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
            let d_sq1 = DevBuf::<i8>::alloc_zeroed(t * d).unwrap();
            let d_sd0 = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
            let d_sd1 = DevBuf::<f32>::alloc_zeroed(t * ng).unwrap();
            let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: t * d };
            let sq8 = SkQ8ActScratch { q0: d_sq0.as_u64(), q1: d_sq1.as_u64(), d0: d_sd0.as_u64(), d1: d_sd1.as_u64(), cap_elems: t * d };
            let us_old = time_us(&st, &ev0, &ev1, 10, 80, || {
                k.wide_write_rmsnorm_q8_variant(d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), d_ub.as_u64(), d_wl.as_u64(), d_rl.as_u64(), 0.9, d_rm.as_u64(), d_nw.as_u64(), 0, &q8, true, true, d_rsc.as_u64(), d_sc_nw.as_u64(), 0, Some(&sq8), true, true, t as i32, s as i32, d as i32, 1e-6, false, &st).unwrap();
            });
            let us_new = time_us(&st, &ev0, &ev1, 10, 80, || {
                k.wide_write_rmsnorm_q8_variant(d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), d_ub.as_u64(), d_wl.as_u64(), d_rl.as_u64(), 0.9, d_rm.as_u64(), d_nw.as_u64(), 0, &q8, true, true, d_rsc.as_u64(), d_sc_nw.as_u64(), 0, Some(&sq8), true, true, t as i32, s as i32, d as i32, 1e-6, true, &st).unwrap();
            });
            println!("  T={t:3}: old_256={us_old:6.2} us | s3_d3072_512={us_new:6.2} us ({:.2}x)", us_old / us_new);
        }
    }

    // 4. GDP dv=64, H_qk=4, H_v=24: tree fused vs unfused, AND 2-phase WY vs rw1_f4+norm
    println!("\n--- 4. GDP dv=64 (H_qk=4, H_v=24, K_hh=3) ---");
    {
        let (h_qk, h_v, k_hh, d_k, d_v) = (4usize, 24usize, 3usize, 128usize, 64usize);
        let logit_stride = h_v * 4;
        let og_stride = h_v * d_v;
        let s_elems = h_v * d_v * d_k;
        let d_s = DevBuf::<f32>::alloc_zeroed(s_elems).unwrap();
        let d_br = DevBuf::<f32>::alloc_zeroed(12 * s_elems).unwrap();
        let d_ck = DevBuf::<f32>::alloc_zeroed(4 * s_elems).unwrap();
        let d_dtb = DevBuf::from_slice(&vec![0.0f32; h_v]).unwrap();
        let d_alog = DevBuf::from_slice(&vec![-1.0f32; h_v]).unwrap();
        let d_nw = DevBuf::from_slice(&vec![1.0f32; h_v * d_v]).unwrap();
        let parents: [i32; 12] = [-1, 0, 1, 2, 0, 4, 1, 6, 2, 8, 4, 10];
        for &t in &[6usize, 8, 12] {
            let d_q = DevBuf::<f32>::alloc_zeroed(t * h_qk * d_k).unwrap();
            let dk_buf = DevBuf::<f32>::alloc_zeroed(t * h_qk * k_hh * d_k).unwrap();
            let dv_buf = DevBuf::<f32>::alloc_zeroed(t * h_v * k_hh * d_v).unwrap();
            let d_dl = DevBuf::<f32>::alloc_zeroed(t * logit_stride).unwrap();
            let d_og = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
            let d_out = DevBuf::<f32>::alloc_zeroed(t * h_v * d_v).unwrap();
            let [p_lo, p_hi] = pack_tree_parents_u64x2(&parents[..t]);
            let us_old = time_us(&st, &ev0, &ev1, 5, 40, || {
                k.gdp_recurrent_scan_tree_gated(d_q.as_u64(), dk_buf.as_u64(), dv_buf.as_u64(), d_dl.as_u64(), d_dl.as_u64(), d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_out.as_u64(), 0, d_br.as_u64(), d_og.as_u64(), d_nw.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, og_stride as i32, true, -2.0, 1e-6, d_ck.as_u64(), s_elems, 4, p_lo, p_hi, 0, &st).unwrap();
            });
            let us_new = time_us(&st, &ev0, &ev1, 5, 40, || {
                k.gdp_recurrent_scan_gated_tree_dv64_w16(d_q.as_u64(), dk_buf.as_u64(), dv_buf.as_u64(), d_dl.as_u64(), d_dl.as_u64(), d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_out.as_u64(), d_br.as_u64(), d_og.as_u64(), d_nw.as_u64(), t as i32, h_qk as i32, h_v as i32, logit_stride as i32, og_stride as i32, true, -2.0, 1e-6, d_ck.as_u64(), s_elems, 4, p_lo, p_hi, 0, &st).unwrap();
            });
            println!("  Tree T={t:2}: unfused={us_old:6.2} us | dv64_w16={us_new:6.2} us ({:.2}x)", us_old / us_new);
        }
        let wy_bytes = Rdna4Kernels::gdp_wy_scratch_bytes(h_v);
        let d_wy = DevBuf::<u8>::alloc_zeroed(wy_bytes).unwrap();
        for &t in &[64usize, 304, 512] {
            let d_q = DevBuf::<f32>::alloc_zeroed(t * h_qk * d_k).unwrap();
            let dk_buf = DevBuf::<f32>::alloc_zeroed(t * h_qk * k_hh * d_k).unwrap();
            let dv_buf = DevBuf::<f32>::alloc_zeroed(t * h_v * k_hh * d_v).unwrap();
            let d_dl = DevBuf::<f32>::alloc_zeroed(t * logit_stride).unwrap();
            let d_og = DevBuf::<f32>::alloc_zeroed(t * og_stride).unwrap();
            let d_out = DevBuf::<f32>::alloc_zeroed(t * h_v * d_v).unwrap();
            let us_seq = time_us(&st, &ev0, &ev1, 5, 30, || {
                k.gdp_recurrent_scan_gated(d_q.as_u64(), dk_buf.as_u64(), dv_buf.as_u64(), d_dl.as_u64(), d_dl.as_u64(), d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_out.as_u64(), 0, d_og.as_u64(), d_nw.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, og_stride as i32, false, 0.0, 1e-6, 0, 0, 0, &st).unwrap();
            });
            let us_wy = time_us(&st, &ev0, &ev1, 5, 30, || {
                k.gdp_recurrent_scan_chunk_wy_2phase(d_q.as_u64(), dk_buf.as_u64(), dv_buf.as_u64(), d_dl.as_u64(), d_dl.as_u64(), d_dtb.as_u64(), d_alog.as_u64(), d_s.as_u64(), d_out.as_u64(), d_og.as_u64(), d_nw.as_u64(), d_wy.as_u64(), wy_bytes, t as i32, h_qk as i32, h_v as i32, logit_stride as i32, og_stride as i32, false, 0.0, 1e-6, &st).unwrap();
            });
            println!("  WY   T={t:3}: rw1_f4+norm={us_seq:6.2} us | wy_2phase={us_wy:6.2} us ({:.2}x)", us_seq / us_wy);
        }
    }

    // 5. MoE cv1_pipe vs cv1 (S2_K & S3_K, 1T, 128 MB arena <= 256 MB)
    println!("\n--- 5. MoE cv1_pipe (mode=5) vs cv1 (mode=2), 1T ---");
    for &fmt in &[WeightFmt::S2K, WeightFmt::S3K] {
        let (e, e_gpu, topk, latent, inter) = (512usize, 64usize, 8usize, 768usize, 4096usize);
        let w1_nat = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
        let w2_nat = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
        let w1_w32 = repack_w32(fmt, &w1_nat, inter, latent);
        let w2_w32 = repack_w32(fmt, &w2_nat, latent, inter);
        let (w1b, w2b) = (w1_w32.len(), w2_w32.len());
        let mut arena = vec![0u8; e_gpu * (w1b + w2b)];
        let mut descs = vec![GpuExpertDescDev::default(); e];
        for i in 0..e_gpu {
            let off1 = i * (w1b + w2b);
            let off2 = off1 + w1b;
            arena[off1..off2].copy_from_slice(&w1_w32);
            arena[off2..off2 + w2b].copy_from_slice(&w2_w32);
            descs[i] = GpuExpertDescDev { w1_off: off1 as u64, w2_off: off2 as u64, w1_scale_off: 0, w2_scale_off: 0, code: fmt as u8, resident: 1, layout_flags: 1, pad: 0 };
        }
        let d_arena = DevBuf::from_slice(&arena).unwrap();
        let d_descs = DevBuf::from_slice(&descs).unwrap();
        for &tc in &[8usize, 12, 14, 27] {
            let p = tc * topk;
            let mut tidx = vec![0i32; p];
            let mut tw = vec![1.0 / (topk as f32); p];
            for t in 0..tc {
                for kk in 0..topk {
                    tidx[t * topk + kk] = ((t * 5 + kk * 3) % e_gpu) as i32;
                }
            }
            let d_z = DevBuf::<f32>::alloc_zeroed(tc * latent).unwrap();
            let d_tidx = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();
            let d_groups = DevBuf::<GpuActiveGroup>::alloc_zeroed(e).unwrap();
            let d_tok_ids = DevBuf::<i32>::alloc_zeroed(p).unwrap();
            let d_pair_w = DevBuf::<f32>::alloc_zeroed(p).unwrap();
            let d_sdot = DevBuf::<i32>::alloc_zeroed(e).unwrap();
            let d_wtiles = DevBuf::<MoeWmmaTile>::alloc_zeroed(p).unwrap();
            let d_counts = DevBuf::<i32>::alloc_zeroed(8).unwrap();
            let d_zq0 = DevBuf::<i8>::alloc_zeroed(tc * latent).unwrap();
            let d_zd0 = DevBuf::<f32>::alloc_zeroed(tc * (latent / 64)).unwrap();
            let d_hq0 = DevBuf::<i8>::alloc_zeroed(p * inter).unwrap();
            let d_hd0 = DevBuf::<f32>::alloc_zeroed(p * (inter / 64)).unwrap();
            let d_out = DevBuf::<f32>::alloc_zeroed(tc * latent).unwrap();
            let bufs = GroupedMoeBuffers {
                groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
                orig_pair_ids: 0, y_pairs: 0, sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wtiles.as_u64(),
                counts: d_counts.as_u64(), cpu_cnt_opt: 0,
                z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: 0, d0: d_zd0.as_u64(), d1: 0, cap_elems: tc * latent },
                h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: 0, d0: d_hd0.as_u64(), d1: 0, cap_elems: p * inter },
                h_pairs_f32: 0,
            };
            tw[0] = 1.0 / (topk as f32);
            let us_m2 = time_us(&st, &ev0, &ev1, 5, 30, || {
                k.gpu_moe_grouped_w32_mode(fmt, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 0.25, true, false, true, true, false, false, Some(2), &st).unwrap();
            });
            let us_m5 = time_us(&st, &ev0, &ev1, 5, 30, || {
                k.gpu_moe_grouped_w32_mode(fmt, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 0.25, true, false, true, true, false, false, Some(5), &st).unwrap();
            });
            println!("  {fmt:?} tc={tc:2}: cv1(m2)={us_m2:6.2} us | cv1_pipe(m5)={us_m5:6.2} us ({:.2}x)", us_m2 / us_m5);
        }
    }

    // 6. Doorbell NT vs cached store
    println!("\n--- 6. Doorbell NT vs cached ---");
    for &tc in &[8usize, 27] {
        let (np, nz) = (tc * 8, tc * 768);
        let d_tidx = DevBuf::<i32>::alloc_zeroed(np).unwrap();
        let d_tw = DevBuf::<f32>::alloc_zeroed(np).unwrap();
        let d_z = DevBuf::<f32>::alloc_zeroed(nz).unwrap();
        let pay = PinnedMappedBuf::<u32>::alloc_mapped(2 * np + nz).unwrap();
        let seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
        let us_c = time_us(&st, &ev0, &ev1, 10, 100, || {
            k.write_moe_doorbell_cached(d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), pay.dev_ptr(), seq.dev_ptr(), np as i32, nz as i32, 7, &st).unwrap();
        });
        let us_nt = time_us(&st, &ev0, &ev1, 10, 100, || {
            k.write_moe_doorbell_nt(d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), pay.dev_ptr(), seq.dev_ptr(), np as i32, nz as i32, 7, &st).unwrap();
        });
        println!("  tc={tc:2}: cached={us_c:6.2} us | nt={us_nt:6.2} us ({:.2}x)", us_c / us_nt);
    }
}
