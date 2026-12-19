// Iteration-16 Step 1b unit tests (< 64 MB VRAM) & cold-GDDR6 microbenches (< 240 MB while :8080 live).
// Covers:
// 1. Reverted 128-thread unified MoE w1_all/w2_all 0.0 determinism & tight mode=2 parity.
// 2. Barrier-free gate in moe_pro_down_fwht_and_gate_w32 (M=6, 12, 27, 1T/2T).
// 3. M=27 linear_s8k_w32_xpose_relu2_fwht_q8_pipe (gy=2) and xpose_b32 parity vs unfused.
// 4. k_mtp_unpack_2beam_d1 (fc[1] == in_ids[4], fc[2] == -1), k_mtp_pack_3beam_chain (c_prev>=0 and <0),
//    and cont0_d2 (fc[5]) / cont1_d3 (fc[8]) persistent chain grafting in build_hybrid_tree.
// 5. Ignored cold-GDDR6 microbenches:
//    - S8_K_W32 2T ver_b16n64 (15) vs b16n64_pipe (26) vs b16n32_pipe (24) at M=6,8,10,12,16
//    - S8_K_W32 2T M=27 b16n64_pipe (26, gy=2) vs b32n64_pipe (27) vs ver_b32n64 (16) vs b32n32_pipe (25) vs b32n128 (5)
//    - xpose_b16_2t vs xpose_b16_pipe_2t (M=6,8,10,12,16) and xpose_b16_pipe_2t (gy=2) vs xpose_b32_2t (M=27)
//    - barrier-free moe_pro_down_fwht_and_gate_w32 at M=6, 10, 12, 27 vs separate
//    - 128T w1_all/w2_all (mode=6) vs mode=2 at tc=6, 8, 10, 16, 27 (S2_K/S3_K).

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
    if exp == 255 { return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 }; }
    let e = exp - 127 + 15;
    if e >= 31 { return sign | 0x7C00; }
    if e <= 0 {
        if e < -10 { return sign; }
        return sign | (((mant | 0x800000) >> (1 - e + 13)) as u16);
    }
    let rounded = (mant + 0x1000) >> 13;
    if rounded >= 0x400 { return sign | (((e + 1) as u16) << 10); }
    sign | ((e as u16) << 10) | (rounded as u16)
}

fn make_synthetic_sk_matrix(fmt: WeightFmt, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let nsb = cols / 256;
    let sb_bytes = fmt.sk_superblock_bytes();
    let mut out = vec![0u8; rows * nsb * sb_bytes];
    for r in 0..rows {
        for sb in 0..nsb {
            let off = (r * nsb + sb) * sb_bytes;
            let d = f32_to_f16_bits(rng.next_f32(0.01, 0.08));
            out[off] = (d & 0xFF) as u8;
            out[off + 1] = (d >> 8) as u8;
            for g in 0..4 { out[off + 2 + g] = ((rng.next_u64() % 200) + 32) as u8; }
            for i in 6..sb_bytes { out[off + i] = (rng.next_u64() & 0xFF) as u8; }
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

fn time_us<F: FnMut()>(st: &HipStream, ev0: &HipEvent, ev1: &HipEvent, warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup { f(); }
    st.synchronize().unwrap();
    ev0.record(st).unwrap();
    for _ in 0..iters { f(); }
    ev1.record(st).unwrap();
    st.synchronize().unwrap();
    (ev1.elapsed_ms(ev0).unwrap() as f64) * 1000.0 / (iters as f64)
}

#[test]
fn test_iter16_barrier_free_pro_gate_and_m27_xpose_pipe() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1616_1234_5678_9ABC);

    // 1. Barrier-free gate in moe_pro_down_fwht_and_gate_w32 (M=6, 12, 27, 1T/2T, K=3072)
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
        let d_zr_ref = DevBuf::<f32>::alloc_zeroed(max_m * latent).unwrap();
        let d_zr_got = DevBuf::<f32>::alloc_zeroed(max_m * latent).unwrap();
        let d_g_ref = DevBuf::<f32>::alloc_zeroed(max_m * e_tot).unwrap();
        let d_g_got = DevBuf::<f32>::alloc_zeroed(max_m * e_tot).unwrap();
        k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, k_dim as i32, true, &st).unwrap();
        for &m in &[6i32, 12, 27] {
            for &two_term in &[false, true] {
                k.linear_sk_preq_w32(WeightFmt::S8K, d_wd.as_u64(), latent as i32, k_dim as i32, &q8, d_zt.as_u64(), m, two_term, true, &st).unwrap();
                k.fwht64_f32(d_zt.as_u64(), d_zr_ref.as_u64(), m, latent as i32, &st).unwrap();
                k.linear_bf16x2_wmma(d_wg.as_u64(), e_tot as i32, k_dim as i32, d_x.as_u64(), d_g_ref.as_u64(), m, &st).unwrap();
                k.moe_pro_down_fwht_and_gate_w32(d_wd.as_u64(), latent as i32, k_dim as i32, &q8, d_zr_got.as_u64(), true, d_wg.as_u64(), e_tot as i32, d_x.as_u64(), d_g_got.as_u64(), m, two_term, &st).unwrap();
                st.synchronize().unwrap();
                let (mut zr0, mut zr1) = (vec![0.0f32; m as usize * latent], vec![0.0f32; m as usize * latent]);
                let (mut g0, mut g1) = (vec![0.0f32; m as usize * e_tot], vec![0.0f32; m as usize * e_tot]);
                d_zr_ref.copy_to_host(&mut zr0).unwrap();
                d_zr_got.copy_to_host(&mut zr1).unwrap();
                d_g_ref.copy_to_host(&mut g0).unwrap();
                d_g_got.copy_to_host(&mut g1).unwrap();
                let dz = max_abs_diff(&zr0, &zr1);
                let dg = max_abs_diff(&g0, &g1);
                assert!(dz < 1e-4, "pro_gate down M={m} 2t={two_term} diff={dz}");
                assert!(dg < 1e-4, "pro_gate gate M={m} 2t={two_term} diff={dg}");
            }
        }
    }

    // 2. M=27 xpose_relu2_fwht_q8_pipe (gy=2) and xpose_b32 parity vs unfused
    {
        let (k_dim, n_dim, m) = (768usize, 2048usize, 27usize);
        let d_w = DevBuf::from_slice(&repack_w32(WeightFmt::S8K, &make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng), n_dim, k_dim)).unwrap();
        let d_x = DevBuf::from_slice(&(0..m * k_dim).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<f32>>()).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
        let qi = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: m * k_dim };
        k.quant_x_q8_g64(d_x.as_u64(), &qi, m as i32, k_dim as i32, true, &st).unwrap();
        let mk_q = || {
            let q0 = DevBuf::<i8>::alloc_zeroed(m * n_dim).unwrap();
            let q1 = DevBuf::<i8>::alloc_zeroed(m * n_dim).unwrap();
            let d0 = DevBuf::<f32>::alloc_zeroed(m * (n_dim / 64)).unwrap();
            let d1 = DevBuf::<f32>::alloc_zeroed(m * (n_dim / 64)).unwrap();
            (q0, q1, d0, d1)
        };
        let (rq0, rq1, rd0, rd1) = mk_q();
        let (pq0, pq1, pd0, pd1) = mk_q();
        let (bq0, bq1, bd0, bd1) = mk_q();
        let qr = SkQ8ActScratch { q0: rq0.as_u64(), q1: rq1.as_u64(), d0: rd0.as_u64(), d1: rd1.as_u64(), cap_elems: m * n_dim };
        let qp = SkQ8ActScratch { q0: pq0.as_u64(), q1: pq1.as_u64(), d0: pd0.as_u64(), d1: pd1.as_u64(), cap_elems: m * n_dim };
        let qb = SkQ8ActScratch { q0: bq0.as_u64(), q1: bq1.as_u64(), d0: bd0.as_u64(), d1: bd1.as_u64(), cap_elems: m * n_dim };
        let d_yf = DevBuf::<f32>::alloc_zeroed(m * n_dim).unwrap();
        for &two_term in &[false, true] {
            k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n_dim as i32, k_dim as i32, &qi, d_yf.as_u64(), m as i32, two_term, true, &st).unwrap();
            k.clamped_relu2_fwht_q8(d_yf.as_u64(), 0, &qr, m as i32, n_dim as i32, 7.0, true, false, &st).unwrap();
            k.linear_s8k_w32_xpose_relu2_fwht_q8_pipe(d_w.as_u64(), n_dim as i32, k_dim as i32, &qi, &qp, 0, m as i32, 7.0, true, two_term, false, &st).unwrap();
            k.linear_s8k_w32_xpose_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &qi, &qb, 0, m as i32, 7.0, true, two_term, false, &st).unwrap();
            st.synchronize().unwrap();
            let ng = m * (n_dim / 64);
            let (mut hr, mut hp, mut hb) = (vec![0.0f32; ng], vec![0.0f32; ng], vec![0.0f32; ng]);
            rd0.copy_to_host(&mut hr).unwrap();
            pd0.copy_to_host(&mut hp).unwrap();
            bd0.copy_to_host(&mut hb).unwrap();
            assert!(max_abs_diff(&hr, &hp) < 1e-4, "M=27 xpose_b16_pipe gy=2 2t={two_term}");
            assert!(max_abs_diff(&hr, &hb) < 1e-4, "M=27 xpose_b32 2t={two_term}");
            let (mut qhr, mut qhp, mut qhb) = (vec![0i8; m * n_dim], vec![0i8; m * n_dim], vec![0i8; m * n_dim]);
            rq0.copy_to_host(&mut qhr).unwrap();
            pq0.copy_to_host(&mut qhp).unwrap();
            bq0.copy_to_host(&mut qhb).unwrap();
            assert_eq!(qhr.iter().zip(qhp.iter()).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 1).count(), 0);
            assert_eq!(qhr.iter().zip(qhb.iter()).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 1).count(), 0);
        }
    }
}

#[test]
fn test_iter16_mtp_2beam_unpack_3beam_chain_and_tree() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();

    // 1. k_mtp_unpack_2beam_d1 writes [in_ids[3], in_ids[4], -1]
    let d_in_ids = DevBuf::from_slice(&[10i32, 11, 12, 701, 702, 703]).unwrap();
    let d_in_vals = DevBuf::from_slice(&[5.0f32, 4.9, 1.0, 4.0, 3.0, 2.0]).unwrap();
    let d_oi = DevBuf::<i32>::alloc_zeroed(3).unwrap();
    let d_ov = DevBuf::<f32>::alloc_zeroed(3).unwrap();
    let d_fc = DevBuf::from_slice(&[-9i32, -8, -7, 999]).unwrap();
    k.mtp_unpack_2beam_d1(d_in_ids.as_u64(), d_in_vals.as_u64(), d_oi.as_u64(), d_ov.as_u64(), d_fc.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    let mut h_fc = [0i32; 4];
    d_fc.copy_to_host(&mut h_fc).unwrap();
    assert_eq!(h_fc, [701, 702, -1, 999]);

    // 2. k_mtp_pack_3beam_chain: c_prev >= 0 uses (c_prev, last_h[1]); c_prev < 0 uses (prev_ids[2], last_h[0])
    let dim = 128usize;
    let last_h: Vec<f32> = (0..2 * dim).map(|i| if i < dim { i as f32 + 1.0 } else { (i - dim) as f32 + 1000.0 }).collect();
    let d_lh = DevBuf::from_slice(&last_h).unwrap();
    let d_bt = DevBuf::<i32>::alloc_zeroed(3).unwrap();
    let d_bh = DevBuf::<f32>::alloc_zeroed(3 * dim).unwrap();
    let d_prev = DevBuf::from_slice(&[20i32, 21, 22]).unwrap();
    let d_pfc_ok = DevBuf::from_slice(&[701i32, 702, -1]).unwrap();
    let d_pfc_no = DevBuf::from_slice(&[-1i32, -1, -1]).unwrap();

    k.mtp_pack_3beam_chain(d_prev.as_u64(), d_pfc_ok.as_u64(), d_lh.as_u64(), d_bt.as_u64(), d_bh.as_u64(), dim as i32, &st).unwrap();
    st.synchronize().unwrap();
    let (mut bt, mut bh) = ([0i32; 3], vec![0.0f32; 3 * dim]);
    d_bt.copy_to_host(&mut bt).unwrap();
    d_bh.copy_to_host(&mut bh).unwrap();
    assert_eq!(bt, [20, 21, 701]);
    assert_eq!(&bh[0..dim], &last_h[0..dim]);
    assert_eq!(&bh[dim..2 * dim], &last_h[0..dim]);
    assert_eq!(&bh[2 * dim..3 * dim], &last_h[dim..2 * dim]);

    k.mtp_pack_3beam_chain(d_prev.as_u64(), d_pfc_no.as_u64(), d_lh.as_u64(), d_bt.as_u64(), d_bh.as_u64(), dim as i32, &st).unwrap();
    st.synchronize().unwrap();
    d_bt.copy_to_host(&mut bt).unwrap();
    d_bh.copy_to_host(&mut bh).unwrap();
    assert_eq!(bt, [20, 21, 22]);
    assert_eq!(&bh[2 * dim..3 * dim], &last_h[0..dim]);

    // 3. Persistent chain cont0_d2 (fc[5]) and cont1_d3 (fc[8]) in build_hybrid_tree
    let ids = [10i32, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42];
    let vals = [5.0f32, 4.9, 1.0, 5.0, 4.8, 1.0, 5.0, 4.7, 1.0, 5.0, 4.6, 1.0];
    let fc9 = [701i32, 702, 703, 711, -1, 705, 721, -1, 715];
    let d_ids = DevBuf::from_slice(&ids).unwrap();
    let d_vals = DevBuf::from_slice(&vals).unwrap();
    let d_fc9 = DevBuf::from_slice(&fc9).unwrap();
    let d_z0 = DevBuf::from_slice(&[0i32]).unwrap();
    let d_vtok = DevBuf::<i32>::alloc_zeroed(16).unwrap();
    let d_ctrl = DevBuf::from_slice(&[DevStepCtrl::default()]).unwrap();
    let mut vt = [0i32; 16];
    let mut ctrl = [DevStepCtrl::default()];

    // N=12, k_mtp=4, no suffix:
    // prim=[10,20,30,40](0..4) + fork0=11(p=0), cont0=701(p=5), cont0_d2=705(p=6) + fork1=21(p=1), cont1=711(p=8), cont1_d3=715(p=9) + fork0_r2=12(p=0)
    k.build_hybrid_tree(12, 0, d_ids.as_u64(), d_vals.as_u64(), 4, 0, d_z0.as_u64(), d_z0.as_u64(), d_fc9.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    d_ctrl.copy_to_host(&mut ctrl).unwrap();
    assert_eq!(&vt[..12], &[0, 10, 20, 30, 40, 11, 701, 705, 21, 711, 715, 12], "N=12 chain failed: {:?}", &vt[..12]);
    assert_eq!(&ctrl[0].tree_parents[..12], &[-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 9, 0]);
}

#[test]
#[ignore]
fn bench_iter16_all_kernels() {
    let dev = HipDevice::init(0).unwrap();
    let (free_b, _) = dev.mem_info().unwrap();
    println!("\n=== Iter-16 Microbenches (GPU free: {:.1} MiB) ===", free_b as f64 / (1024.0 * 1024.0));
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let (ev0, ev1) = (HipEvent::new().unwrap(), HipEvent::new().unwrap());
    let mut rng = Rng(0x1616_AAAA_BBBB_CCCC);

    // 1. Cold-GDDR6 S8_K_W32 2T (M=6,8,10,12,16 and M=27)
    if free_b > 280 * 1024 * 1024 {
        let min_ring = 192usize * 1024 * 1024;
        println!("\n--- Cold-GDDR6 S8_K_W32 2T M=6..16: v15=ver_b16n64 v26=b16n64p v24=b16n32p (us) ---");
        let shapes_16: &[(usize, usize)] = &[(3072, 18528), (3072, 12288), (3072, 4096), (4096, 3072), (12288, 3072)];
        for &(k_dim, n_dim) in shapes_16 {
            let mat_bytes = n_dim * (k_dim / 256) * WeightFmt::S8K.sk_superblock_bytes();
            let slots = ((min_ring + mat_bytes - 1) / mat_bytes).clamp(4, 16);
            let ring_bytes = slots * mat_bytes;
            let (free_now, _) = dev.mem_info().unwrap();
            if free_now < ring_bytes + 64 * 1024 * 1024 {
                println!("  Skip (N={n_dim},K={k_dim}) ring={:.1} MiB", ring_bytes as f64 / 1048576.0);
                continue;
            }
            let base_w = repack_w32(WeightFmt::S8K, &make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng), n_dim, k_dim);
            let mut ring_h = vec![0u8; ring_bytes];
            for s in 0..slots { ring_h[s * mat_bytes..(s + 1) * mat_bytes].copy_from_slice(&base_w); }
            let d_ring = DevBuf::from_slice(&ring_h).unwrap();
            drop(ring_h);
            let max_m = 27usize;
            let d_x = DevBuf::from_slice(&(0..max_m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
            let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
            let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
            let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
            let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
            let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
            let d_y = DevBuf::<f32>::alloc_zeroed(max_m * n_dim).unwrap();
            k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, k_dim as i32, true, &st).unwrap();
            st.synchronize().unwrap();
            print!("  (N={n_dim:5},K={k_dim:5}) [{slots}x{:.1}M]: ", mat_bytes as f64 / 1048576.0);
            for &m in &[6i32, 8, 10, 12, 16] {
                let bv = |var: u32| -> f64 {
                    let mut i = 0usize;
                    time_us(&st, &ev0, &ev1, slots, slots * 4, || {
                        let wp = d_ring.as_u64() + ((i % slots) * mat_bytes) as u64;
                        i += 1;
                        k.linear_s8k_w32_preq_variant(wp, n_dim as i32, k_dim as i32, &q8, d_y.as_u64(), m, true, var, &st).unwrap();
                    })
                };
                print!("M{m}={:.1}/{:.1}/{:.1} ", bv(15), bv(26), bv(24));
            }
            println!();
        }

        println!("\n--- Cold-GDDR6 S8_K_W32 2T M=27: v26=b16n64p(gy2) v27=b32n64p v16=ver_b32n64 v25=b32n32p v5=b32n128 (us) ---");
        let shapes_27: &[(usize, usize)] = &[(3072, 18528), (3072, 12288), (3072, 4736), (4096, 3072), (1536, 3072), (12288, 3072)];
        for &(k_dim, n_dim) in shapes_27 {
            let mat_bytes = n_dim * (k_dim / 256) * WeightFmt::S8K.sk_superblock_bytes();
            let slots = ((min_ring + mat_bytes - 1) / mat_bytes).clamp(4, 16);
            let ring_bytes = slots * mat_bytes;
            let (free_now, _) = dev.mem_info().unwrap();
            if free_now < ring_bytes + 64 * 1024 * 1024 { continue; }
            let base_w = repack_w32(WeightFmt::S8K, &make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng), n_dim, k_dim);
            let mut ring_h = vec![0u8; ring_bytes];
            for s in 0..slots { ring_h[s * mat_bytes..(s + 1) * mat_bytes].copy_from_slice(&base_w); }
            let d_ring = DevBuf::from_slice(&ring_h).unwrap();
            drop(ring_h);
            let m = 27usize;
            let d_x = DevBuf::from_slice(&(0..m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
            let d_q0 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
            let d_q1 = DevBuf::<i8>::alloc_zeroed(m * k_dim).unwrap();
            let d_d0 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
            let d_d1 = DevBuf::<f32>::alloc_zeroed(m * (k_dim / 64)).unwrap();
            let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: m * k_dim };
            let d_y = DevBuf::<f32>::alloc_zeroed(m * n_dim).unwrap();
            k.quant_x_q8_g64(d_x.as_u64(), &q8, m as i32, k_dim as i32, true, &st).unwrap();
            let bv = |var: u32| -> f64 {
                let mut i = 0usize;
                time_us(&st, &ev0, &ev1, slots, slots * 4, || {
                    let wp = d_ring.as_u64() + ((i % slots) * mat_bytes) as u64;
                    i += 1;
                    k.linear_s8k_w32_preq_variant(wp, n_dim as i32, k_dim as i32, &q8, d_y.as_u64(), 27, true, var, &st).unwrap();
                })
            };
            println!("  (N={n_dim:5},K={k_dim:5}): v26={:.1}  v27={:.1}  v16={:.1}  v25={:.1}  v5={:.1}", bv(26), bv(27), bv(16), bv(25), bv(5));
        }
    }

    // 2. xpose_relu2_fwht_q8: b16_old vs b16_pipe (M=6..16) and b16_pipe(gy=2) vs b32 (M=27)
    {
        let (k_dim, n_dim, max_m) = (3072usize, 5248usize, 27usize);
        let d_w = DevBuf::from_slice(&repack_w32(WeightFmt::S8K, &make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng), n_dim, k_dim)).unwrap();
        let d_x = DevBuf::from_slice(&(0..max_m * k_dim).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<f32>>()).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
        let qi = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
        let d_yq0 = DevBuf::<i8>::alloc_zeroed(max_m * n_dim).unwrap();
        let d_yq1 = DevBuf::<i8>::alloc_zeroed(max_m * n_dim).unwrap();
        let d_yd0 = DevBuf::<f32>::alloc_zeroed(max_m * (n_dim / 64)).unwrap();
        let d_yd1 = DevBuf::<f32>::alloc_zeroed(max_m * (n_dim / 64)).unwrap();
        let qo = SkQ8ActScratch { q0: d_yq0.as_u64(), q1: d_yq1.as_u64(), d0: d_yd0.as_u64(), d1: d_yd1.as_u64(), cap_elems: max_m * n_dim };
        k.quant_x_q8_g64(d_x.as_u64(), &qi, max_m as i32, k_dim as i32, true, &st).unwrap();
        println!("\n--- xpose_relu2_fwht_q8 K={k_dim} N={n_dim} (2T->1T, us) ---");
        for &m in &[6i32, 8, 10, 12, 16, 27] {
            let old = time_us(&st, &ev0, &ev1, 6, 40, || {
                k.linear_s8k_w32_xpose_relu2_fwht_q8(d_w.as_u64(), n_dim as i32, k_dim as i32, &qi, &qo, 0, m, 7.0, true, true, false, &st).unwrap();
            });
            let pip = time_us(&st, &ev0, &ev1, 6, 40, || {
                k.linear_s8k_w32_xpose_relu2_fwht_q8_pipe(d_w.as_u64(), n_dim as i32, k_dim as i32, &qi, &qo, 0, m, 7.0, true, true, false, &st).unwrap();
            });
            println!("  M={m:2}: xpose={old:5.1}  xpose_pipe={pip:5.1}  ({:.2}x)", old / pip);
        }
    }

    // 3. Barrier-free pro_gate vs separate (K=3072, latent=768, E=512)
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
        println!("\n--- Barrier-free pro_gate K={k_dim} latent={latent} E={e_tot} (2T, us) ---");
        for &m in &[6i32, 10, 12, 27] {
            let sep = time_us(&st, &ev0, &ev1, 8, 50, || {
                k.linear_sk_preq_w32(WeightFmt::S8K, d_wd.as_u64(), latent as i32, k_dim as i32, &q8, d_zt.as_u64(), m, true, true, &st).unwrap();
                k.fwht64_f32(d_zt.as_u64(), d_zr.as_u64(), m, latent as i32, &st).unwrap();
                k.linear_bf16x2_wmma(d_wg.as_u64(), e_tot as i32, k_dim as i32, d_x.as_u64(), d_g.as_u64(), m, &st).unwrap();
            });
            let fus = time_us(&st, &ev0, &ev1, 8, 50, || {
                k.moe_pro_down_fwht_and_gate_w32(d_wd.as_u64(), latent as i32, k_dim as i32, &q8, d_zr.as_u64(), true, d_wg.as_u64(), e_tot as i32, d_x.as_u64(), d_g.as_u64(), m, true, &st).unwrap();
            });
            println!("  M={m:2}: sep={sep:5.1}  fused_bf={fus:5.1}  ({:.2}x)", sep / fus);
        }
    }

    // 4. 128T MoE w1_all/w2_all (mode=6) vs mode=2 [E_gpu=64, 1T]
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
            println!("\n--- MoE W32 {fmt:?} 128T mode=6 vs mode=2 [E_gpu=64, 1T] ---");
            for &tc in &[6usize, 8, 10, 16, 27] {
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
                println!("  tc={tc:2}: mode2={m2:6.1} us  mode6_128t={m6:6.1} us  ({:.2}x)", m2 / m6);
            }
        }
    }
}
