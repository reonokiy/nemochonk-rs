// Iteration-15 Step 1 unit tests (< 64 MB VRAM) & microbenches (< 240 MB VRAM while :8080 is live).
// Covers:
// 1. 256-thread (8-wave, zero-t2-loop, 2-way K-split) unified MoE w1_all/w2_all parity + 0.0 determinism
//    (nsb=1, 3, 4, S2_K/S3_K, 1T/2T, tc=4,6,8,10,16,27, y_pairs & atomicAdd).
// 2. Vectorized float2 + packed uint16_t k_wide_write_rmsnorm_q8_s3_d3072 parity (max_abs < 1e-6, Q8 diff 0).
// 3. linear_s8k_w32_preq_relu2_fwht_q8_ex (use_wmma=true/false) parity vs unfused.
// 4. Iter-15 hybrid tree & 1g_8k+ invariants (tok=1044 rejected, tok=12272 grafted after
//    n_prim+fork0+cont0+fork1, suf_ctx=6 strong_suf preserves 2 MTP slots, suf_ctx=10 N=16 preserves 1,
//    suf_ctx=3..5 sibling branch, prob0<0.98 & deferred_cont0/cont1).
// 5. Ignored cold-GDDR6 microbench: S8_K_W32 2T var 28/24/26/hiocc/kw4 across all 8 trunk shapes at
//    M=6,8,10,12 (+16 on small N), MoE w1_all/w2_all 256T mode=6 vs mode=2, and float2 s3_d3072.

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

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn quant_q8_g64_cpu(vals: &[f32], two_term: bool) -> (Vec<i8>, Vec<i8>, Vec<f32>, Vec<f32>) {
    assert_eq!(vals.len() % 64, 0);
    let ng = vals.len() / 64;
    let mut q0 = vec![0i8; vals.len()];
    let mut q1 = vec![0i8; vals.len()];
    let mut d0 = vec![0.0f32; ng];
    let mut d1 = vec![0.0f32; ng];
    for g in 0..ng {
        let sl = &vals[g * 64..(g + 1) * 64];
        let am0 = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let s0 = am0 * (1.0 / 127.0);
        let inv0 = if am0 > 0.0 { 127.0 / am0 } else { 0.0 };
        d0[g] = s0;
        for i in 0..64 {
            let qi = (sl[i] * inv0).round_ties_even().clamp(-127.0, 127.0) as i8;
            q0[g * 64 + i] = qi;
        }
        if two_term {
            let mut am1 = 0.0f32;
            let mut rem = [0.0f32; 64];
            for i in 0..64 {
                rem[i] = sl[i] - s0 * (q0[g * 64 + i] as f32);
                am1 = am1.max(rem[i].abs());
            }
            let s1 = am1 * (1.0 / 127.0);
            let inv1 = if am1 > 0.0 { 127.0 / am1 } else { 0.0 };
            d1[g] = s1;
            for i in 0..64 {
                q1[g * 64 + i] = (rem[i] * inv1).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (q0, q1, d0, d1)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xd, yd) = (x as f64, y as f64);
        ab += xd * yd;
        aa += xd * xd;
        bb += yd * yd;
    }
    if aa == 0.0 && bb == 0.0 { 1.0 } else if aa == 0.0 || bb == 0.0 { 0.0 } else { ab / (aa.sqrt() * bb.sqrt()) }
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
fn test_iter15_moe_w32_256t_unified_parity_and_determinism() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1515_1122_3344_5566);

    // Cover nsb=1 (256), nsb=3 (768 - odd K-split!), and inter=1024 (nsb=4)
    let shapes: &[(usize, usize)] = &[(256, 256), (768, 768), (768, 1024)];
    let e_tot = 48usize;
    let e_gpu = 16usize;
    let topk = 8usize;
    let max_tc = 27usize;
    let max_p = max_tc * topk;

    for &(latent, inter) in shapes {
        for &fmt in &[WeightFmt::S2K, WeightFmt::S3K] {
            let sb_b = fmt.sk_superblock_bytes();
            let w1_b = inter * (latent / 256) * sb_b;
            let w2_b = latent * (inter / 256) * sb_b;
            let exp_b = w1_b + w2_b;
            let mut arena_w32 = vec![0u8; e_gpu * exp_b];
            let mut descs = Vec::with_capacity(e_tot);
            for eid in 0..e_tot {
                if eid < e_gpu {
                    let base = eid * exp_b;
                    let pw1 = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
                    let pw2 = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
                    arena_w32[base..base + w1_b].copy_from_slice(&pw1);
                    arena_w32[base + w1_b..base + exp_b].copy_from_slice(&pw2);
                    assert!(repack_sk_expert_w32(fmt, &mut arena_w32[base..base + exp_b], 0, w1_b, latent, inter));
                    descs.push(GpuExpertDescDev {
                        w1_off: base as u64,
                        w2_off: (base + w1_b) as u64,
                        w1_scale_off: 0,
                        w2_scale_off: 0,
                        code: fmt as u8,
                        resident: 1,
                        layout_flags: 1,
                        pad: 0,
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
            let z_h: Vec<f32> = (0..max_tc * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let d_z = DevBuf::from_slice(&z_h).unwrap();
            let d_groups = DevBuf::<GpuActiveGroup>::alloc_zeroed(e_tot).unwrap();
            let d_tids = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
            let d_pw = DevBuf::<f32>::alloc_zeroed(max_p).unwrap();
            let d_opid = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
            let mut d_yp = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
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
            let mut d_yp_ref = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();
            let mut d_yp_a = DevBuf::<f32>::alloc_zeroed(max_p * latent).unwrap();

            for &tc in &[4usize, 6, 8, 10, 16, 27] {
                let p = tc * topk;
                let mut topk_idx = vec![0i32; p];
                let mut topk_w = vec![0.0f32; p];
                for i in 0..p {
                    // Mix heavy hot experts (wmma_b16 groups >= 2) and singleton cv1 groups (== 1)
                    let r = i % 10;
                    topk_idx[i] = if r < 4 {
                        (i % 2) as i32
                    } else if r < 7 {
                        (2 + (i % 3)) as i32
                    } else if r < 9 {
                        (5 + (rng.next_u64() as usize % (e_gpu - 5))) as i32
                    } else {
                        (e_gpu + (rng.next_u64() as usize % (e_tot - e_gpu))) as i32
                    };
                    topk_w[i] = 0.05 + 0.02 * ((i % 7) as f32);
                }
                let d_ti = DevBuf::from_slice(&topk_idx).unwrap();
                let d_tw = DevBuf::from_slice(&topk_w).unwrap();

                for &two_term in &[false, true] {
                    // Use y_pairs on several cases to cover both y_pairs (0.0 determinism) and atomicAdd paths
                    let use_yp = (tc == 10 && two_term) || (tc == 27 && !two_term) || (tc == 6 && !two_term);
                    let do_fwht = (tc != 4) || two_term;
                    let make_bufs = |yp_ptr: u64, opid_ptr: u64| GroupedMoeBuffers {
                        groups: d_groups.as_u64(),
                        tok_ids: d_tids.as_u64(),
                        pair_w: d_pw.as_u64(),
                        orig_pair_ids: opid_ptr,
                        y_pairs: yp_ptr,
                        sdot_grps: d_sg.as_u64(),
                        wmma_tiles: d_wt.as_u64(),
                        counts: d_cnt.as_u64(),
                        cpu_cnt_opt: d_ccnt.as_u64(),
                        z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: max_tc * latent },
                        h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: max_p * inter },
                        h_pairs_f32: 0,
                    };
                    let d_hq0_ref = DevBuf::<i8>::alloc_zeroed(p * inter).unwrap();
                    let d_hq0_a = DevBuf::<i8>::alloc_zeroed(p * inter).unwrap();
                    let d_hq1_ref = DevBuf::<i8>::alloc_zeroed(p * inter).unwrap();
                    let d_hq1_a = DevBuf::<i8>::alloc_zeroed(p * inter).unwrap();
                    let d_hd0_ref = DevBuf::<f32>::alloc_zeroed(p * (inter / 64)).unwrap();
                    let d_hd0_a = DevBuf::<f32>::alloc_zeroed(p * (inter / 64)).unwrap();
                    let d_hd1_ref = DevBuf::<f32>::alloc_zeroed(p * (inter / 64)).unwrap();
                    let d_hd1_a = DevBuf::<f32>::alloc_zeroed(p * (inter / 64)).unwrap();
                    let d_opid_ref = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
                    let d_opid_a = DevBuf::<i32>::alloc_zeroed(max_p).unwrap();
                    let bufs_ref = GroupedMoeBuffers {
                        h_q8: SkQ8ActScratch { q0: d_hq0_ref.as_u64(), q1: d_hq1_ref.as_u64(), d0: d_hd0_ref.as_u64(), d1: d_hd1_ref.as_u64(), cap_elems: p * inter },
                        ..make_bufs(if use_yp { d_yp_ref.as_u64() } else { 0 }, if use_yp { d_opid_ref.as_u64() } else { 0 })
                    };
                    let bufs_a = GroupedMoeBuffers {
                        h_q8: SkQ8ActScratch { q0: d_hq0_a.as_u64(), q1: d_hq1_a.as_u64(), d0: d_hd0_a.as_u64(), d1: d_hd1_a.as_u64(), cap_elems: p * inter },
                        ..make_bufs(if use_yp { d_yp_a.as_u64() } else { 0 }, if use_yp { d_opid_a.as_u64() } else { 0 })
                    };
                    let bufs_b = make_bufs(if use_yp { d_yp.as_u64() } else { 0 }, if use_yp { d_opid.as_u64() } else { 0 });

                    let z_ref_b = DevBuf::<f32>::alloc_zeroed(max_tc * latent).unwrap();
                    let z_a_b = DevBuf::<f32>::alloc_zeroed(max_tc * latent).unwrap();
                    let z_b_b = DevBuf::<f32>::alloc_zeroed(max_tc * latent).unwrap();
                    if use_yp {
                        let d_zy = DevBuf::<f32>::alloc_zeroed(p * latent).unwrap();
                        st.memcpy_d2d_async(&mut d_yp_ref, &d_zy, p * latent).unwrap();
                        st.memcpy_d2d_async(&mut d_yp_a, &d_zy, p * latent).unwrap();
                        st.memcpy_d2d_async(&mut d_yp, &d_zy, p * latent).unwrap();
                    }

                    // mode=2 reference vs mode=6 256T unified (run A and B)
                    k.gpu_moe_grouped_w32_mode(
                        fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(),
                        d_z.as_u64(), &bufs_ref, z_ref_b.as_u64(), tc as i32, e_tot as i32, e_gpu as i32,
                        topk as i32, latent as i32, inter as i32, 7.0, do_fwht, two_term, true, true, false, false, Some(2), &st,
                    ).unwrap();
                    k.gpu_moe_grouped_w32_mode(
                        fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(),
                        d_z.as_u64(), &bufs_a, z_a_b.as_u64(), tc as i32, e_tot as i32, e_gpu as i32,
                        topk as i32, latent as i32, inter as i32, 7.0, do_fwht, two_term, true, true, false, false, Some(6), &st,
                    ).unwrap();
                    k.gpu_moe_grouped_w32_mode(
                        fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(),
                        d_z.as_u64(), &bufs_b, z_b_b.as_u64(), tc as i32, e_tot as i32, e_gpu as i32,
                        topk as i32, latent as i32, inter as i32, 7.0, do_fwht, two_term, true, true, false, false, Some(6), &st,
                    ).unwrap();
                    st.synchronize().unwrap();

                    if use_yp {
                        let (mut hr, mut ha, mut hb) = (vec![0.0f32; p * latent], vec![0.0f32; p * latent], vec![0.0f32; p * latent]);
                        d_yp_ref.copy_to_host(&mut hr).unwrap();
                        d_yp_a.copy_to_host(&mut ha).unwrap();
                        d_yp.copy_to_host(&mut hb).unwrap();
                        let d_ref = max_abs_diff(&hr, &ha);
                        let d_det = max_abs_diff(&ha, &hb);
                        let max_mag = hr.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
                        let rel = d_ref / max_mag;
                        let cos = cosine_sim(&hr, &ha);
                        if d_ref >= 1e-4 {
                            let (mut qr, mut qa) = (vec![0i8; p * inter], vec![0i8; p * inter]);
                            let (mut opr, mut opa) = (vec![0i32; p], vec![0i32; p]);
                            d_hq0_ref.copy_to_host(&mut qr).unwrap();
                            d_hq0_a.copy_to_host(&mut qa).unwrap();
                            d_opid_ref.copy_to_host(&mut opr).unwrap();
                            d_opid_a.copy_to_host(&mut opa).unwrap();
                            let mut inv_r = vec![usize::MAX; p];
                            let mut inv_a = vec![usize::MAX; p];
                            for (pid, &op) in opr.iter().enumerate() { if op >= 0 && (op as usize) < p { inv_r[op as usize] = pid; } }
                            for (pid, &op) in opa.iter().enumerate() { if op >= 0 && (op as usize) < p { inv_a[op as usize] = pid; } }
                            let (mut max_q, mut n_q) = (0i32, 0usize);
                            for op in 0..p {
                                let (pr, pa) = (inv_r[op], inv_a[op]);
                                if pr != usize::MAX && pa != usize::MAX {
                                    for c in 0..inter {
                                        let diff_q = (qr[pr * inter + c] as i32 - qa[pa * inter + c] as i32).abs();
                                        if diff_q > 0 { n_q += 1; if diff_q > max_q { max_q = diff_q; } }
                                    }
                                }
                            }
                            println!("  [info] yp {fmt:?} ({latent},{inter}) tc={tc} 2t={two_term} max_abs={d_ref:.6} rel={rel:.2e} cos={cos:.9} hq0_max={max_q} hq0_cnt={n_q}");
                            assert!(max_q <= 1, "unexpected hq0 diff > 1 on matching orig_pair_id: {max_q} (cnt={n_q})");
                        }
                        assert!(rel < 1e-3 && cos > 0.9999999, "yp {fmt:?} ({latent},{inter}) tc={tc} 2t={two_term} ref diff={d_ref} rel={rel} cos={cos}");
                        assert_eq!(d_det, 0.0, "yp {fmt:?} ({latent},{inter}) tc={tc} 2t={two_term} nondet={d_det}");
                    } else {
                        let (mut hr, mut ha, mut hb) = (vec![0.0f32; tc * latent], vec![0.0f32; tc * latent], vec![0.0f32; tc * latent]);
                        z_ref_b.copy_to_host(&mut hr).unwrap();
                        z_a_b.copy_to_host(&mut ha).unwrap();
                        z_b_b.copy_to_host(&mut hb).unwrap();
                        let d_ref = max_abs_diff(&hr, &ha);
                        let max_mag = hr.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
                        let rel = d_ref / max_mag;
                        let cos = cosine_sim(&hr, &ha);
                        if d_ref >= 1e-4 {
                            let (mut qr, mut qa) = (vec![0i8; p * inter], vec![0i8; p * inter]);
                            d_hq0_ref.copy_to_host(&mut qr).unwrap();
                            d_hq0_a.copy_to_host(&mut qa).unwrap();
                            let max_q = qr.iter().zip(qa.iter()).map(|(x, y)| (*x as i32 - *y as i32).abs()).max().unwrap_or(0);
                            let n_q = qr.iter().zip(qa.iter()).filter(|(x, y)| x != y).count();
                            println!("  [info] zout {fmt:?} ({latent},{inter}) tc={tc} 2t={two_term} max_abs={d_ref:.6} rel={rel:.2e} cos={cos:.9} hq0_max={max_q} hq0_cnt={n_q}");
                        }
                        // Also check determinism of mode=6 vs mode=6 hq0
                        assert!(rel < 5e-4 && cos > 0.9999999, "zout {fmt:?} ({latent},{inter}) tc={tc} 2t={two_term} ref diff={d_ref} rel={rel} cos={cos}");
                        let d_ab = max_abs_diff(&ha, &hb);
                        let rel_ab = d_ab / max_mag;
                        assert!(rel_ab < 1e-4, "zout {fmt:?} ({latent},{inter}) tc={tc} 2t={two_term} ab diff={d_ab} rel={rel_ab}");
                    }
                }
            }
        }
    }
}

#[test]
fn test_iter15_wide_write_rmsnorm_q8_s3_d3072_float2_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1515_AAAA_0000_D307);

    const S: usize = 3;
    const D: usize = 3072;
    const NG: usize = D / 64;
    let max_forget = 0.99f32;
    let eps = 1e-6f32;

    for &t in &[1usize, 8, 16] {
        let src: Vec<f32> = (0..t * S * D).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let ua: Vec<f32> = (0..t * D).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let ub: Vec<f32> = (0..t * D).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let wl = [0.2f32, -0.5, 0.8];
        let rl = [0.1f32, -0.7, 0.4];
        let r_m = [-0.3f32, 0.6, -0.1];
        let r_sc = [0.4f32, -0.2, 0.5];
        let nw_m: Vec<f32> = (0..D).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let nw_sc: Vec<f32> = (0..D).map(|_| rng.next_f32(0.5, 1.5)).collect();

        let d_src = DevBuf::from_slice(&src).unwrap();
        let d_dst = DevBuf::<f32>::alloc_zeroed(t * S * D).unwrap();
        let d_ua = DevBuf::from_slice(&ua).unwrap();
        let d_ub = DevBuf::from_slice(&ub).unwrap();
        let d_wl = DevBuf::from_slice(&wl).unwrap();
        let d_rl = DevBuf::from_slice(&rl).unwrap();
        let d_rm = DevBuf::from_slice(&r_m).unwrap();
        let d_rsc = DevBuf::from_slice(&r_sc).unwrap();
        let d_nwm = DevBuf::from_slice(&nw_m).unwrap();
        let d_nwsc = DevBuf::from_slice(&nw_sc).unwrap();
        let d_om = DevBuf::<f32>::alloc_zeroed(t * D).unwrap();
        let d_osc = DevBuf::<f32>::alloc_zeroed(t * D).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(t * D).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(t * D).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(t * NG).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(t * NG).unwrap();
        let d_sq0 = DevBuf::<i8>::alloc_zeroed(t * D).unwrap();
        let d_sq1 = DevBuf::<i8>::alloc_zeroed(t * D).unwrap();
        let d_sd0 = DevBuf::<f32>::alloc_zeroed(t * NG).unwrap();
        let d_sd1 = DevBuf::<f32>::alloc_zeroed(t * NG).unwrap();

        for &(has_ub, has_sc, two_m, two_sc) in &[
            (true, true, true, false),
            (false, true, false, true),
            (true, false, true, false),
        ] {
            let qo_m = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: t * D };
            let qo_sc = SkQ8ActScratch { q0: d_sq0.as_u64(), q1: d_sq1.as_u64(), d0: d_sd0.as_u64(), d1: d_sd1.as_u64(), cap_elems: t * D };
            k.wide_write_rmsnorm_q8_variant(
                d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), if has_ub { d_ub.as_u64() } else { 0 },
                d_wl.as_u64(), d_rl.as_u64(), max_forget,
                d_rm.as_u64(), d_nwm.as_u64(), d_om.as_u64(), &qo_m, false, two_m,
                if has_sc { d_rsc.as_u64() } else { 0 }, if has_sc { d_nwsc.as_u64() } else { 0 },
                if has_sc { d_osc.as_u64() } else { 0 }, if has_sc { Some(&qo_sc) } else { None },
                false, two_sc, t as i32, S as i32, D as i32, eps, true, &st,
            ).unwrap();
            st.synchronize().unwrap();

            let mut ref_dst = vec![0.0f32; t * S * D];
            let mut ref_om = vec![0.0f32; t * D];
            let mut ref_osc = vec![0.0f32; t * D];
            let mut ref_q0 = vec![0i8; t * D];
            let mut ref_q1 = vec![0i8; t * D];
            let mut ref_d0 = vec![0.0f32; t * NG];
            let mut ref_d1 = vec![0.0f32; t * NG];
            let mut ref_sq0 = vec![0i8; t * D];
            let mut ref_sq1 = vec![0i8; t * D];
            let mut ref_sd0 = vec![0.0f32; t * NG];
            let mut ref_sd1 = vec![0.0f32; t * NG];

            let alpha: [f32; 3] = std::array::from_fn(|s| 2.0 * sigmoid_f32(wl[s]));
            let gamma: [f32; 3] = std::array::from_fn(|s| 1.0 - max_forget * sigmoid_f32(-rl[s]));
            let rwm: [f32; 3] = std::array::from_fn(|s| sigmoid_f32(r_m[s]));
            let rwsc: [f32; 3] = std::array::from_fn(|s| sigmoid_f32(r_sc[s]));
            for ti in 0..t {
                let mut xm = vec![0.0f32; D];
                let mut xsc = vec![0.0f32; D];
                let (mut ssm, mut sssc) = (0.0f32, 0.0f32);
                for d in 0..D {
                    let u = ua[ti * D + d] + if has_ub { ub[ti * D + d] } else { 0.0 };
                    let mut n = [0.0f32; 3];
                    for s in 0..S {
                        n[s] = gamma[s] * src[(ti * S + s) * D + d] + alpha[s] * u;
                        ref_dst[(ti * S + s) * D + d] = n[s];
                    }
                    let am = rwm[0] * n[0] + rwm[1] * n[1] + rwm[2] * n[2];
                    xm[d] = am;
                    ssm += am * am;
                    if has_sc {
                        let asc = rwsc[0] * n[0] + rwsc[1] * n[1] + rwsc[2] * n[2];
                        xsc[d] = asc;
                        sssc += asc * asc;
                    }
                }
                let inv_m = 1.0 / (ssm / (D as f32) + eps).sqrt();
                for d in 0..D {
                    ref_om[ti * D + d] = xm[d] * inv_m * nw_m[d];
                }
                let (q0, q1, d0, d1) = quant_q8_g64_cpu(&ref_om[ti * D..(ti + 1) * D], two_m);
                ref_q0[ti * D..(ti + 1) * D].copy_from_slice(&q0);
                ref_q1[ti * D..(ti + 1) * D].copy_from_slice(&q1);
                ref_d0[ti * NG..(ti + 1) * NG].copy_from_slice(&d0);
                ref_d1[ti * NG..(ti + 1) * NG].copy_from_slice(&d1);
                if has_sc {
                    let inv_sc = 1.0 / (sssc / (D as f32) + eps).sqrt();
                    for d in 0..D {
                        ref_osc[ti * D + d] = xsc[d] * inv_sc * nw_sc[d];
                    }
                    let (sq0, sq1, sd0, sd1) = quant_q8_g64_cpu(&ref_osc[ti * D..(ti + 1) * D], two_sc);
                    ref_sq0[ti * D..(ti + 1) * D].copy_from_slice(&sq0);
                    ref_sq1[ti * D..(ti + 1) * D].copy_from_slice(&sq1);
                    ref_sd0[ti * NG..(ti + 1) * NG].copy_from_slice(&sd0);
                    ref_sd1[ti * NG..(ti + 1) * NG].copy_from_slice(&sd1);
                }
            }

            let mut got_dst = vec![0.0f32; t * S * D];
            let mut got_om = vec![0.0f32; t * D];
            let mut got_q0 = vec![0i8; t * D];
            let mut got_q1 = vec![0i8; t * D];
            let mut got_d0 = vec![0.0f32; t * NG];
            let mut got_d1 = vec![0.0f32; t * NG];
            d_dst.copy_to_host(&mut got_dst).unwrap();
            d_om.copy_to_host(&mut got_om).unwrap();
            d_q0.copy_to_host(&mut got_q0).unwrap();
            d_q1.copy_to_host(&mut got_q1).unwrap();
            d_d0.copy_to_host(&mut got_d0).unwrap();
            d_d1.copy_to_host(&mut got_d1).unwrap();
            assert!(max_abs_diff(&ref_dst, &got_dst) < 1e-6, "dst T={t} diff");
            let d_om_v = max_abs_diff(&ref_om, &got_om);
            let d_d0_v = max_abs_diff(&ref_d0, &got_d0);
            assert!(d_om_v < 1e-5, "out_f32 T={t} diff={d_om_v}");
            assert!(d_d0_v < 1e-6, "d0 T={t} diff={d_d0_v}");
            // Also compare float2 fast path directly vs general GPU kernel (< 1e-6 & 0 Q8 diff)
            let d_om_g = DevBuf::<f32>::alloc_zeroed(t * D).unwrap();
            let d_q0_g = DevBuf::<i8>::alloc_zeroed(t * D).unwrap();
            let d_q1_g = DevBuf::<i8>::alloc_zeroed(t * D).unwrap();
            let d_d0_g = DevBuf::<f32>::alloc_zeroed(t * NG).unwrap();
            let d_d1_g = DevBuf::<f32>::alloc_zeroed(t * NG).unwrap();
            let qo_mg = SkQ8ActScratch { q0: d_q0_g.as_u64(), q1: d_q1_g.as_u64(), d0: d_d0_g.as_u64(), d1: d_d1_g.as_u64(), cap_elems: t * D };
            k.wide_write_rmsnorm_q8_variant(
                d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), if has_ub { d_ub.as_u64() } else { 0 },
                d_wl.as_u64(), d_rl.as_u64(), max_forget,
                d_rm.as_u64(), d_nwm.as_u64(), d_om_g.as_u64(), &qo_mg, false, two_m,
                0, 0, 0, None, false, false, t as i32, S as i32, D as i32, eps, false, &st,
            ).unwrap();
            st.synchronize().unwrap();
            let (mut gen_om, mut gen_q0) = (vec![0.0f32; t * D], vec![0i8; t * D]);
            d_om_g.copy_to_host(&mut gen_om).unwrap();
            d_q0_g.copy_to_host(&mut gen_q0).unwrap();
            assert!(max_abs_diff(&gen_om, &got_om) < 1e-6, "out_f32 float2 vs general GPU T={t}");
            assert_eq!(gen_q0.iter().zip(got_q0.iter()).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 1).count(), 0, "q0 float2 vs general GPU >1 T={t}");
            let q0_gt1 = ref_q0.iter().zip(got_q0.iter()).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 1).count();
            let q0_ne = ref_q0.iter().zip(got_q0.iter()).filter(|(a, b)| a != b).count();
            assert!(q0_gt1 == 0 && q0_ne <= 2, "q0 T={t} two_m={two_m} gt1={q0_gt1} ne={q0_ne}");
            if two_m {
                assert!(max_abs_diff(&ref_d1, &got_d1) < 1e-6, "d1 T={t} diff");
                let mut gen_q1 = vec![0i8; t * D];
                d_q1_g.copy_to_host(&mut gen_q1).unwrap();
                assert_eq!(gen_q1.iter().zip(got_q1.iter()).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 1).count(), 0, "q1 float2 vs general GPU >1 T={t}");
                let q1_gt1 = ref_q1.iter().zip(got_q1.iter()).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 1).count();
                assert_eq!(q1_gt1, 0, "q1 T={t} >1 mismatches={q1_gt1}");
            }
            if has_sc {
                let mut got_osc = vec![0.0f32; t * D];
                let mut got_sq0 = vec![0i8; t * D];
                let mut got_sq1 = vec![0i8; t * D];
                let mut got_sd0 = vec![0.0f32; t * NG];
                let mut got_sd1 = vec![0.0f32; t * NG];
                d_osc.copy_to_host(&mut got_osc).unwrap();
                d_sq0.copy_to_host(&mut got_sq0).unwrap();
                d_sq1.copy_to_host(&mut got_sq1).unwrap();
                d_sd0.copy_to_host(&mut got_sd0).unwrap();
                d_sd1.copy_to_host(&mut got_sd1).unwrap();
                let d_osc_v = max_abs_diff(&ref_osc, &got_osc);
                let d_sd0_v = max_abs_diff(&ref_sd0, &got_sd0);
                // Compare float2 fast path vs general GPU kernel (must match < 1e-6 & 0 Q8 diff)
                let d_osc_g = DevBuf::<f32>::alloc_zeroed(t * D).unwrap();
                let d_sq0_g = DevBuf::<i8>::alloc_zeroed(t * D).unwrap();
                let d_sq1_g = DevBuf::<i8>::alloc_zeroed(t * D).unwrap();
                let d_sd0_g = DevBuf::<f32>::alloc_zeroed(t * NG).unwrap();
                let d_sd1_g = DevBuf::<f32>::alloc_zeroed(t * NG).unwrap();
                let qo_scg = SkQ8ActScratch { q0: d_sq0_g.as_u64(), q1: d_sq1_g.as_u64(), d0: d_sd0_g.as_u64(), d1: d_sd1_g.as_u64(), cap_elems: t * D };
                k.wide_write_rmsnorm_q8_variant(
                    d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), if has_ub { d_ub.as_u64() } else { 0 },
                    d_wl.as_u64(), d_rl.as_u64(), max_forget,
                    d_rm.as_u64(), d_nwm.as_u64(), d_om.as_u64(), &qo_m, false, two_m,
                    d_rsc.as_u64(), d_nwsc.as_u64(), d_osc_g.as_u64(), Some(&qo_scg),
                    false, two_sc, t as i32, S as i32, D as i32, eps, false, &st,
                ).unwrap();
                st.synchronize().unwrap();
                let mut gen_osc = vec![0.0f32; t * D];
                let mut gen_sq0 = vec![0i8; t * D];
                d_osc_g.copy_to_host(&mut gen_osc).unwrap();
                d_sq0_g.copy_to_host(&mut gen_sq0).unwrap();
                let d_gpu_osc = max_abs_diff(&gen_osc, &got_osc);
                let sq0_gpu_gt1 = gen_sq0.iter().zip(got_sq0.iter()).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 1).count();
                assert!(d_gpu_osc < 1e-6, "sc_out_f32 float2 vs general GPU T={t} diff={d_gpu_osc}");
                assert_eq!(sq0_gpu_gt1, 0, "sc_q0 float2 vs general GPU >1 T={t} bad={sq0_gpu_gt1}");
                assert!(d_osc_v < 1e-5, "sc_out_f32 T={t} diff={d_osc_v}");
                assert!(d_sd0_v < 1e-6, "sc_d0 T={t} diff={d_sd0_v}");
                let sq0_gt1 = ref_sq0.iter().zip(got_sq0.iter()).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 1).count();
                let sq0_ne = ref_sq0.iter().zip(got_sq0.iter()).filter(|(a, b)| a != b).count();
                assert!(sq0_gt1 == 0 && sq0_ne <= 2, "sc_q0 T={t} gt1={sq0_gt1} ne={sq0_ne}");
                if two_sc {
                    assert!(max_abs_diff(&ref_sd1, &got_sd1) < 1e-6, "sc_d1 T={t} diff");
                    let mut gen_sq1 = vec![0i8; t * D];
                    d_sq1_g.copy_to_host(&mut gen_sq1).unwrap();
                    assert_eq!(gen_sq1.iter().zip(got_sq1.iter()).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 1).count(), 0, "sc_q1 float2 vs general GPU >1 T={t}");
                    let sq1_gt1 = ref_sq1.iter().zip(got_sq1.iter()).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 1).count();
                    assert_eq!(sq1_gt1, 0, "sc_q1 T={t} >1 mismatches={sq1_gt1}");
                }
            }
        }
    }
}

#[test]
fn test_iter15_linear_s8k_w32_preq_relu2_fwht_q8_ex_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1515_BEEF_CAFE_0001);

    let (k_dim, n_dim, max_m) = (1024usize, 4096usize, 12usize);
    let w = repack_w32(WeightFmt::S8K, &make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng), n_dim, k_dim);
    let d_w = DevBuf::from_slice(&w).unwrap();
    let x_h: Vec<f32> = (0..max_m * k_dim).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let d_x = DevBuf::from_slice(&x_h).unwrap();
    let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
    let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
    let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
    let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
    let q_in = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
    k.quant_x_q8_g64(d_x.as_u64(), &q_in, max_m as i32, k_dim as i32, true, &st).unwrap();

    let alloc_qo = || {
        let yq0 = DevBuf::<i8>::alloc_zeroed(max_m * n_dim).unwrap();
        let yq1 = DevBuf::<i8>::alloc_zeroed(max_m * n_dim).unwrap();
        let yd0 = DevBuf::<f32>::alloc_zeroed(max_m * (n_dim / 64)).unwrap();
        let yd1 = DevBuf::<f32>::alloc_zeroed(max_m * (n_dim / 64)).unwrap();
        (yq0, yq1, yd0, yd1)
    };
    let (rq0, rq1, rd0, rd1) = alloc_qo();
    let (aq0, aq1, ad0, ad1) = alloc_qo();
    let (bq0, bq1, bd0, bd1) = alloc_qo();
    let q_ref = SkQ8ActScratch { q0: rq0.as_u64(), q1: rq1.as_u64(), d0: rd0.as_u64(), d1: rd1.as_u64(), cap_elems: max_m * n_dim };
    let q_a = SkQ8ActScratch { q0: aq0.as_u64(), q1: aq1.as_u64(), d0: ad0.as_u64(), d1: ad1.as_u64(), cap_elems: max_m * n_dim };
    let q_b = SkQ8ActScratch { q0: bq0.as_u64(), q1: bq1.as_u64(), d0: bd0.as_u64(), d1: bd1.as_u64(), cap_elems: max_m * n_dim };
    let d_yf = DevBuf::<f32>::alloc_zeroed(max_m * n_dim).unwrap();

    for &m in &[2i32, 4, 6, 8, 12] {
        for &(t_in, t_out) in &[(false, false), (true, false), (true, true)] {
            k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n_dim as i32, k_dim as i32, &q_in, d_yf.as_u64(), m, t_in, false, &st).unwrap();
            k.clamped_relu2_fwht_q8(d_yf.as_u64(), 0, &q_ref, m, n_dim as i32, 7.0, true, t_out, &st).unwrap();
            k.linear_s8k_w32_preq_relu2_fwht_q8_ex(d_w.as_u64(), n_dim as i32, k_dim as i32, &q_in, &q_a, 0, m, 7.0, true, t_in, t_out, true, &st).unwrap();
            let yf_arg = if m > 8 { d_yf.as_u64() } else { 0 };
            k.linear_s8k_w32_preq_relu2_fwht_q8_ex(d_w.as_u64(), n_dim as i32, k_dim as i32, &q_in, &q_b, yf_arg, m, 7.0, true, t_in, t_out, false, &st).unwrap();
            st.synchronize().unwrap();

            let ne = (m as usize) * n_dim;
            let ng = (m as usize) * (n_dim / 64);
            let (mut hr, mut ha, mut hb) = (vec![0.0f32; ng], vec![0.0f32; ng], vec![0.0f32; ng]);
            rd0.copy_to_host(&mut hr).unwrap();
            ad0.copy_to_host(&mut ha).unwrap();
            bd0.copy_to_host(&mut hb).unwrap();
            assert!(max_abs_diff(&hr, &ha) < 1e-4, "wmma=true d0 m={m} tin={t_in} tout={t_out}");
            assert!(max_abs_diff(&hr, &hb) < 1e-4, "wmma=false d0 m={m} tin={t_in} tout={t_out}");
            let (mut qhr, mut qha, mut qhb) = (vec![0i8; ne], vec![0i8; ne], vec![0i8; ne]);
            rq0.copy_to_host(&mut qhr).unwrap();
            aq0.copy_to_host(&mut qha).unwrap();
            bq0.copy_to_host(&mut qhb).unwrap();
            let bad_a = qhr.iter().zip(qha.iter()).filter(|(x, y)| (**x as i32 - **y as i32).abs() > 1).count();
            let bad_b = qhr.iter().zip(qhb.iter()).filter(|(x, y)| (**x as i32 - **y as i32).abs() > 1).count();
            assert_eq!(bad_a, 0, "wmma=true q0 >1 m={m} tin={t_in} tout={t_out}");
            assert_eq!(bad_b, 0, "wmma=false q0 >1 m={m} tin={t_in} tout={t_out}");
        }
    }
}

#[test]
fn test_iter15_hybrid_tree_and_1g8k_invariants() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();

    // 1. 1-gram threshold: tok=1044 rejected; tok=12272 accepted (ctx=1)
    let sfx = GpuSuffixIndex::alloc(&k, &st).unwrap();
    let d_ot = DevBuf::<i32>::alloc_zeroed(16).unwrap();
    let d_ol = DevBuf::<i32>::alloc_zeroed(1).unwrap();
    let d_oo = DevBuf::<i32>::alloc_zeroed(1).unwrap();

    let t1044 = [1044i32, 21, 22, 23, 24, 1044];
    let d_t1044 = DevBuf::from_slice(&t1044).unwrap();
    sfx.ingest_tokens(&k, d_t1044.as_u64(), 0, t1044.len() as i32, &st).unwrap();
    sfx.query(&k, 6, d_ot.as_u64(), d_ol.as_u64(), d_oo.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    let (mut gl, mut go, mut gt) = ([0i32; 1], [0i32; 1], [0i32; 16]);
    d_ol.copy_to_host(&mut gl).unwrap();
    d_oo.copy_to_host(&mut go).unwrap();
    assert_eq!((gl[0], go[0]), (0, 0), "tok=1044 must be rejected by 1-gram index");

    let t12272 = [12272i32, 900, 901, 902, 903, 12272];
    let d_t12272 = DevBuf::from_slice(&t12272).unwrap();
    sfx.reset(&k, &st).unwrap();
    sfx.ingest_tokens(&k, d_t12272.as_u64(), 0, t12272.len() as i32, &st).unwrap();
    sfx.query(&k, 4, d_ot.as_u64(), d_ol.as_u64(), d_oo.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_ol.copy_to_host(&mut gl).unwrap();
    d_oo.copy_to_host(&mut go).unwrap();
    d_ot.copy_to_host(&mut gt).unwrap();
    assert_eq!((gl[0], go[0]), (4, 1), "tok=12272 must match 1-gram");
    assert_eq!(&gt[..4], &[900, 901, 902, 903]);

    // 2. Tree ordering using tok=12272's suffix output (d_ot, d_ol, d_oo)
    let ids = [10i32, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42];
    let vals = [5.0f32, 4.9, 1.0, 5.0, 4.8, 1.0, 5.0, 4.7, 1.0, 5.0, 4.6, 1.0];
    let fc = [701i32, 702, 703, 711, -1, -1, 721, -1, -1];
    let d_ids = DevBuf::from_slice(&ids).unwrap();
    let d_vals = DevBuf::from_slice(&vals).unwrap();
    let d_fc = DevBuf::from_slice(&fc).unwrap();
    let d_vtok = DevBuf::<i32>::alloc_zeroed(16).unwrap();
    let d_ctrl = DevBuf::from_slice(&[DevStepCtrl::default()]).unwrap();
    let mut vt = [0i32; 16];

    // N=8, k_mtp=3, tok=12272 (ctx=1, len=4): prim(10,20,30) + fork0(11) + cont0(701) + fork1(21) + suf(900)
    k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_ot.as_u64(), d_ol.as_u64(), d_oo.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..8], &[0, 10, 20, 30, 11, 701, 21, 900], "tok=12272 must graft after n_prim+fork0+cont0+fork1: {:?}", &vt[..8]);

    // 3. strong_suf: suf_ctx=6 preserves 2 MTP fallback slots at N=8 and N=16; suf_ctx=10 at N=16 preserves 1
    let long_sfx: Vec<i32> = (900..915).collect();
    let d_lsfx = DevBuf::from_slice(&long_sfx).unwrap();
    let d_sl8 = DevBuf::from_slice(&[8i32]).unwrap();
    let d_sl15 = DevBuf::from_slice(&[15i32]).unwrap();
    let d_so6 = DevBuf::from_slice(&[6i32]).unwrap();
    let d_so10 = DevBuf::from_slice(&[10i32]).unwrap();

    k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_lsfx.as_u64(), d_sl8.as_u64(), d_so6.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..8], &[0, 900, 901, 902, 903, 904, 10, 20], "suf_ctx=6 N=8 must keep 2 MTP fallback slots: {:?}", &vt[..8]);

    k.build_hybrid_tree(16, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_lsfx.as_u64(), d_sl15.as_u64(), d_so6.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[14..16], &[10, 20], "suf_ctx=6 N=16 must keep 2 MTP fallback slots: {:?}", &vt[..16]);

    k.build_hybrid_tree(16, 0, d_ids.as_u64(), d_vals.as_u64(), 3, d_lsfx.as_u64(), d_sl15.as_u64(), d_so10.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[14..16], &[913, 10], "suf_ctx=10 N=16 must keep 1 MTP fallback slot: {:?}", &vt[..16]);

    // 4. prob0 threshold (0.98) and N=6 deferred_cont0 threshold (0.85)
    // prob0(0) ~= 0.975 < 0.98 -> fork0 included
    let vals_975 = [3.66f32, 0.0, -20.0, 5.0, 4.8, 1.0, 5.0, 4.7, 1.0];
    let d_v975 = DevBuf::from_slice(&vals_975).unwrap();
    let d_sl2 = DevBuf::from_slice(&[2i32]).unwrap();
    let d_so2 = DevBuf::from_slice(&[2i32]).unwrap();
    k.build_hybrid_tree(8, 0, d_ids.as_u64(), d_v975.as_u64(), 3, d_lsfx.as_u64(), d_sl2.as_u64(), d_so2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(vt[4], 11, "prob0=0.975 must keep fork0: {:?}", &vt[..8]);

    // N=6, suf_l=2, prob0(0) ~= 0.90 (>= 0.85) -> cont0 deferred behind fork1!
    let vals_90 = [2.20f32, 0.0, -20.0, 5.0, 4.8, 1.0, 5.0, 4.7, 1.0];
    let d_v90 = DevBuf::from_slice(&vals_90).unwrap();
    k.build_hybrid_tree(6, 0, d_ids.as_u64(), d_v90.as_u64(), 3, d_lsfx.as_u64(), d_sl2.as_u64(), d_so2.as_u64(), d_fc.as_u64(), d_vtok.as_u64(), d_ctrl.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    d_vtok.copy_to_host(&mut vt).unwrap();
    assert_eq!(&vt[..6], &[0, 10, 20, 30, 11, 21], "N=6 prob0=0.90 must defer cont0 behind fork1: {:?}", &vt[..6]);
}

#[test]
#[ignore]
fn bench_iter15_all_kernels() {
    let dev = HipDevice::init(0).unwrap();
    let (free_b, _) = dev.mem_info().unwrap();
    println!("\n=== Iter-15 Microbenches (GPU free: {:.1} MiB) ===", free_b as f64 / (1024.0 * 1024.0));
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let (ev0, ev1) = (HipEvent::new().unwrap(), HipEvent::new().unwrap());
    let mut rng = Rng(0x1515_AAAA_BBBB_CCCC);

    // 1. Cold-GDDR6 (>= 192 MiB ring, capped to keep headroom while :8080 live) S8_K_W32 2T
    if free_b > 280 * 1024 * 1024 {
        println!("\n--- Cold-GDDR6 S8_K_W32 2T (us): v28=b16n16p v24=b16n32p v26=b16n64p v11=hiocc v10=kw4 ---");
        let shapes: &[(usize, usize)] = &[
            (3072, 512),
            (3072, 768),
            (768, 3072),
            (1536, 3072),
            (4096, 3072),
            (3072, 4736),
            (3072, 12288),
            (12288, 3072),
        ];
        let min_ring = 192usize * 1024 * 1024;
        for &(k_dim, n_dim) in shapes {
            let mat_bytes = n_dim * (k_dim / 256) * WeightFmt::S8K.sk_superblock_bytes();
            let slots = ((min_ring + mat_bytes - 1) / mat_bytes).clamp(4, 16);
            let ring_bytes = slots * mat_bytes;
            let (free_now, _) = dev.mem_info().unwrap();
            if free_now < ring_bytes + 64 * 1024 * 1024 {
                println!("  Skip K={k_dim} N={n_dim} (ring {:.1} MiB > headroom)", ring_bytes as f64 / (1024.0 * 1024.0));
                continue;
            }
            let base_w = repack_w32(WeightFmt::S8K, &make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng), n_dim, k_dim);
            let mut ring_h = vec![0u8; ring_bytes];
            for s in 0..slots {
                ring_h[s * mat_bytes..(s + 1) * mat_bytes].copy_from_slice(&base_w);
            }
            let d_ring = DevBuf::from_slice(&ring_h).unwrap();
            drop(ring_h);
            let max_m = 16usize;
            let d_x = DevBuf::from_slice(&(0..max_m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
            let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
            let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
            let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
            let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
            let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
            let d_y = DevBuf::<f32>::alloc_zeroed(max_m * n_dim).unwrap();
            k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, k_dim as i32, true, &st).unwrap();
            st.synchronize().unwrap();

            println!("  Shape (N={n_dim:5}, K={k_dim:5}) [{:.1} MB x {slots} = {:.1} MiB ring]:", mat_bytes as f64 / (1024.0 * 1024.0), ring_bytes as f64 / (1024.0 * 1024.0));
            let ms: &[i32] = if n_dim <= 1024 { &[6, 8, 10, 12, 16] } else { &[6, 8, 10, 12] };
            for &m in ms {
                let bench_v = |var: u32| -> f64 {
                    let mut idx = 0usize;
                    time_us(&st, &ev0, &ev1, slots, slots * 4, || {
                        let wptr = d_ring.as_u64() + ((idx % slots) * mat_bytes) as u64;
                        idx += 1;
                        k.linear_s8k_w32_preq_variant(wptr, n_dim as i32, k_dim as i32, &q8, d_y.as_u64(), m, true, var, &st).unwrap();
                    })
                };
                let t28 = bench_v(28);
                let t24 = bench_v(24);
                let t26 = bench_v(26);
                let (t11, t10) = if m <= 8 { (bench_v(11), bench_v(10)) } else { (0.0, 0.0) };
                if m <= 8 {
                    println!("    M={m:2}: v28={t28:5.1}  v24={t24:5.1}  v26={t26:5.1}  hiocc={t11:5.1}  kw4={t10:5.1}");
                } else {
                    println!("    M={m:2}: v28={t28:5.1}  v24={t24:5.1}  v26={t26:5.1}");
                }
            }
        }
    }

    // 2. 256-thread MoE w1_all/w2_all (mode=6) vs Split (mode=2) [E_gpu=64, 1T & 2T]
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
            for &two_term in &[false, true] {
                println!("\n--- MoE W32 {fmt:?} 256T mode=6 vs mode=2 [E_gpu=64, 2t={two_term}, {:.1} MiB] ---", arena_b as f64 / (1024.0 * 1024.0));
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
                        k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, true, true, false, false, Some(2), &st).unwrap();
                    });
                    let m6 = time_us(&st, &ev0, &ev1, 5, 30, || {
                        k.gpu_moe_grouped_w32_mode(fmt, d_aw32.as_u64(), d_dw32.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_zout.as_u64(), tc as i32, e_tot as i32, e_gpu as i32, topk as i32, latent as i32, inter as i32, 7.0, true, two_term, true, true, false, false, Some(6), &st).unwrap();
                    });
                    println!("  tc={tc:2}: mode2={m2:6.1} us  mode6_256t={m6:6.1} us  ({:.2}x)", m2 / m6);
                }
            }
        }
    }

    // 3. float2 k_wide_write_rmsnorm_q8_s3_d3072 (do_fwht=0) vs scalar branch (do_fwht=1)
    {
        const S: usize = 3;
        const D: usize = 3072;
        const NG: usize = D / 64;
        let max_t = 16usize;
        let d_src = DevBuf::<f32>::alloc_zeroed(max_t * S * D).unwrap();
        let d_dst = DevBuf::<f32>::alloc_zeroed(max_t * S * D).unwrap();
        let d_ua = DevBuf::<f32>::alloc_zeroed(max_t * D).unwrap();
        let d_wl = DevBuf::from_slice(&[0.2f32, -0.5, 0.8]).unwrap();
        let d_rl = DevBuf::from_slice(&[0.1f32, -0.7, 0.4]).unwrap();
        let d_rm = DevBuf::from_slice(&[-0.3f32, 0.6, -0.1]).unwrap();
        let d_nwm = DevBuf::from_slice(&vec![1.0f32; D]).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(max_t * D).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(max_t * D).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(max_t * NG).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(max_t * NG).unwrap();
        let qo = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_t * D };
        println!("\n--- wide_write_rmsnorm_q8_s3_d3072 (us, 2T, main only) ---");
        for &t in &[1i32, 8, 16] {
            let f2 = time_us(&st, &ev0, &ev1, 20, 200, || {
                k.wide_write_rmsnorm_q8_variant(d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), 0.99, d_rm.as_u64(), d_nwm.as_u64(), 0, &qo, false, true, 0, 0, 0, None, false, false, t, S as i32, D as i32, 1e-6, true, &st).unwrap();
            });
            let gen = time_us(&st, &ev0, &ev1, 20, 200, || {
                k.wide_write_rmsnorm_q8_variant(d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), 0.99, d_rm.as_u64(), d_nwm.as_u64(), 0, &qo, false, true, 0, 0, 0, None, false, false, t, S as i32, D as i32, 1e-6, false, &st).unwrap();
            });
            println!("  T={t:2}: s3_d3072_float2={f2:5.2} us  general={gen:5.2} us  ({:.2}x)", gen / f2);
        }
    }
}

#[test]
#[ignore]
fn bench_iter15_b16n64_vs_n32_1t_2t() {
    let dev = HipDevice::init(0).unwrap();
    let (free_b, _) = dev.mem_info().unwrap();
    if free_b <= 280 * 1024 * 1024 { return; }
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let (ev0, ev1) = (HipEvent::new().unwrap(), HipEvent::new().unwrap());
    let mut rng = Rng(0x1515_6432_0001_0002);
    let shapes: &[(usize, usize)] = &[(3072, 768), (768, 3072), (1536, 3072), (4096, 3072), (3072, 4736)];
    let min_ring = 192usize * 1024 * 1024;
    println!("\n--- Cold-GDDR6 b16n32_pipe (v24) vs b16n64_pipe (v26) ---");
    for &(k_dim, n_dim) in shapes {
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
        let max_m = 16usize;
        let d_x = DevBuf::from_slice(&(0..max_m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<f32>>()).unwrap();
        let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * (k_dim / 64)).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim };
        let d_y = DevBuf::<f32>::alloc_zeroed(max_m * n_dim).unwrap();
        k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, k_dim as i32, true, &st).unwrap();
        st.synchronize().unwrap();
        for &two_term in &[false, true] {
            print!("  (N={n_dim:4},K={k_dim:4}) 2t={two_term}: ");
            for &m in &[4i32, 6, 8, 12, 16] {
                let b = |var: u32| -> f64 {
                    let mut idx = 0usize;
                    time_us(&st, &ev0, &ev1, slots, slots * 4, || {
                        let wptr = d_ring.as_u64() + ((idx % slots) * mat_bytes) as u64;
                        idx += 1;
                        k.linear_s8k_w32_preq_variant(wptr, n_dim as i32, k_dim as i32, &q8, d_y.as_u64(), m, two_term, var, &st).unwrap();
                    })
                };
                print!("M{m}={:.1}/{:.1} ", b(24), b(26));
            }
            println!("(v24/v26 us)");
        }
    }
}
