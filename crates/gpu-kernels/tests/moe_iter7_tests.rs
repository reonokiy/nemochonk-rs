// Iteration-7 MoE unit tests & microbenches (< 48 MB VRAM, 0 external deps)
// Covers: zero-atomic y_pairs + reduce_moe_pairs_wait_cpu_rmsnorm_q8 (Tc=1..64, 32-run determinism),
// !TWO_TERM KC_1T sdot vs WMMA parity (< 1e-5), 3-tier W32 MoE (cv1 + b16 + b32),
// moe_fwht_route_topk_doorbell (t=12, 16 single-CTA), and RX 9070 XT microbenches (Tc=8,12,27,304).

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

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let f = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut m = mant;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f)
}

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn make_synthetic_sk_matrix(fmt: WeightFmt, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nsb = cols / 256;
    let sb_bytes = fmt.sk_superblock_bytes();
    let mut out = vec![0u8; rows * nsb * sb_bytes];
    for r in 0..rows {
        for s in 0..nsb {
            let off = (r * nsb + s) * sb_bytes;
            let blk = &mut out[off..off + sb_bytes];
            let d = f32_to_f16_bits(rng.next_f32(0.03, 0.18));
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            for g in 0..4 {
                blk[2 + g] = ((rng.next_u64() % 180) + 40) as u8;
            }
            let pl = &mut blk[6..];
            match fmt {
                WeightFmt::S2K => {
                    for b in &mut pl[..64] {
                        *b = (rng.next_u64() & 0xFF) as u8;
                    }
                }
                WeightFmt::S3K => {
                    for b in &mut pl[..96] {
                        *b = (rng.next_u64() & 0xFF) as u8;
                    }
                }
                _ => panic!("unsupported fmt {fmt:?}"),
            }
        }
    }
    out
}

fn decode_sk_row_scalar(fmt: WeightFmt, row_bytes: &[u8], cols: usize) -> Vec<f32> {
    let nsb = cols / 256;
    let sb_bytes = fmt.sk_superblock_bytes();
    let mut out = vec![0.0f32; cols];
    for s in 0..nsb {
        let blk = &row_bytes[s * sb_bytes..(s + 1) * sb_bytes];
        let d_f = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let pl = &blk[6..];
        for g in 0..4 {
            let eff = d_f * (blk[2 + g] as f32 / 255.0) * 0.5;
            for j in 0..64 {
                let idx = g * 64 + j;
                let q = match fmt {
                    WeightFmt::S2K => {
                        let raw = ((pl[idx >> 2] >> ((idx & 3) * 2)) & 3) as i32;
                        (raw << 1) - 3
                    }
                    WeightFmt::S3K => {
                        let lo = ((pl[idx >> 2] >> ((idx & 3) * 2)) & 3) as i32;
                        let hi = ((pl[64 + (idx >> 3)] >> (idx & 7)) & 1) as i32;
                        ((lo | (hi << 2)) << 1) - 7
                    }
                    _ => unreachable!(),
                };
                out[s * 256 + idx] = (q as f32) * eff;
            }
        }
    }
    out
}

fn fwht64_scalar(x: &mut [f32]) {
    let inv8 = 1.0f32 / 8.0f32;
    for g in 0..(x.len() / 64) {
        let s = &mut x[g * 64..(g + 1) * 64];
        let mut len = 1usize;
        while len < 64 {
            let mut i = 0;
            while i < 64 {
                for j in 0..len {
                    let a = s[i + j];
                    let b = s[i + j + len];
                    s[i + j] = a + b;
                    s[i + j + len] = a - b;
                }
                i += len * 2;
            }
            len *= 2;
        }
        for v in s.iter_mut() {
            *v *= inv8;
        }
    }
}

fn clamped_relu2_f32(x: f32, clamp_scale: f32) -> f32 {
    let t = clamp_scale * (x / clamp_scale).tanh();
    let r = t.max(0.0);
    r * r
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let fx = x as f64;
        let fy = y as f64;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    if na == 0.0 || nb == 0.0 {
        return if na == nb { 1.0 } else { 0.0 };
    }
    dot / (na.sqrt() * nb.sqrt())
}

struct OwnedQ8Scratch {
    _q0: DevBuf<i8>,
    _q1: DevBuf<i8>,
    _d0: DevBuf<f32>,
    _d1: DevBuf<f32>,
    scratch: SkQ8ActScratch,
}

impl OwnedQ8Scratch {
    fn alloc(cap_elems: usize) -> Self {
        let cap = cap_elems.max(64);
        let ng = (cap / 64).max(1);
        let _q0 = DevBuf::<i8>::alloc_zeroed(cap).unwrap();
        let _q1 = DevBuf::<i8>::alloc_zeroed(cap).unwrap();
        let _d0 = DevBuf::<f32>::alloc_zeroed(ng).unwrap();
        let _d1 = DevBuf::<f32>::alloc_zeroed(ng).unwrap();
        let scratch = SkQ8ActScratch {
            q0: _q0.as_u64(),
            q1: _q1.as_u64(),
            d0: _d0.as_u64(),
            d1: _d1.as_u64(),
            cap_elems: cap,
        };
        Self { _q0, _q1, _d0, _d1, scratch }
    }
}

struct MoeArenaFixture {
    _arena: DevBuf<u8>,
    descs_dev: DevBuf<GpuExpertDescDev>,
    w1_f32: Vec<Vec<f32>>,
    w2_f32: Vec<Vec<f32>>,
    slot_of: Vec<Option<usize>>,
}

fn build_sk_moe_fixture(
    fmt: WeightFmt,
    e_cnt: usize,
    gpu_ids: &[usize],
    n_slots: usize,
    latent: usize,
    inter: usize,
    w32_layout: bool,
    rng: &mut Rng,
) -> MoeArenaFixture {
    let sb = fmt.sk_superblock_bytes();
    let w1_b = inter * (latent / 256) * sb;
    let w2_b = latent * (inter / 256) * sb;
    let exp_b = (w1_b + w2_b + 63) & !63;
    let mut arena = vec![0u8; n_slots * exp_b];
    let mut w1_f32 = Vec::with_capacity(n_slots);
    let mut w2_f32 = Vec::with_capacity(n_slots);
    let row1_b = (latent / 256) * sb;
    let row2_b = (inter / 256) * sb;

    for slot in 0..n_slots {
        let off = slot * exp_b;
        let w1 = make_synthetic_sk_matrix(fmt, inter, latent, rng);
        let w2 = make_synthetic_sk_matrix(fmt, latent, inter, rng);
        let mut d1 = vec![0.0f32; inter * latent];
        for r in 0..inter {
            d1[r * latent..(r + 1) * latent]
                .copy_from_slice(&decode_sk_row_scalar(fmt, &w1[r * row1_b..(r + 1) * row1_b], latent));
        }
        let mut d2 = vec![0.0f32; latent * inter];
        for r in 0..latent {
            d2[r * inter..(r + 1) * inter]
                .copy_from_slice(&decode_sk_row_scalar(fmt, &w2[r * row2_b..(r + 1) * row2_b], inter));
        }
        w1_f32.push(d1);
        w2_f32.push(d2);
        arena[off..off + w1_b].copy_from_slice(&w1);
        arena[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
        if w32_layout {
            assert!(repack_sk_expert_w32(fmt, &mut arena[off..off + exp_b], 0, w1_b, latent, inter));
        }
    }

    let mut descs = vec![GpuExpertDescDev::default(); e_cnt];
    let mut slot_of = vec![None; e_cnt];
    for (idx, &eid) in gpu_ids.iter().enumerate() {
        let slot = idx % n_slots;
        let off = slot * exp_b;
        slot_of[eid] = Some(slot);
        descs[eid] = GpuExpertDescDev {
            w1_off: off as u64,
            w2_off: (off + w1_b) as u64,
            w1_scale_off: 0,
            w2_scale_off: 0,
            code: fmt as i32 as u8,
            resident: 1,
            layout_flags: if w32_layout { 1 } else { 0 },
            pad: 0,
        };
    }

    MoeArenaFixture {
        _arena: DevBuf::from_slice(&arena).unwrap(),
        descs_dev: DevBuf::from_slice(&descs).unwrap(),
        w1_f32,
        w2_f32,
        slot_of,
    }
}

fn scalar_moe_reference(
    fix: &MoeArenaFixture,
    z_rot: &[f32],
    topk_idx: &[i32],
    topk_w: &[f32],
    tc: usize,
    topk: usize,
    latent: usize,
    inter: usize,
    clamp_scale: f32,
    do_fwht: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tc * latent];
    for t in 0..tc {
        let xt = &z_rot[t * latent..(t + 1) * latent];
        for ki in 0..topk {
            let eid = topk_idx[t * topk + ki];
            if eid < 0 || (eid as usize) >= fix.slot_of.len() {
                continue;
            }
            let Some(slot) = fix.slot_of[eid as usize] else {
                continue;
            };
            let pw = topk_w[t * topk + ki];
            let mut h = vec![0.0f32; inter];
            for r in 0..inter {
                let wr = &fix.w1_f32[slot][r * latent..(r + 1) * latent];
                let dot: f32 = wr.iter().zip(xt.iter()).map(|(&a, &b)| a * b).sum();
                h[r] = clamped_relu2_f32(dot, clamp_scale);
            }
            if do_fwht {
                fwht64_scalar(&mut h);
            }
            for r in 0..latent {
                let wr = &fix.w2_f32[slot][r * inter..(r + 1) * inter];
                let dot: f32 = wr.iter().zip(h.iter()).map(|(&a, &b)| a * b).sum();
                out[t * latent + r] += pw * dot;
            }
        }
    }
    out
}

fn scalar_rmsnorm_q8_ref(
    z_in: &[f32],
    norm_w: &[f32],
    t: usize,
    latent: usize,
    eps: f32,
    do_fwht: bool,
    two_term: bool,
) -> (Vec<f32>, Vec<i8>, Vec<f32>, Vec<i8>, Vec<f32>) {
    let ng = latent / 64;
    let mut f32_out = vec![0.0f32; t * latent];
    let mut q0 = vec![0i8; t * latent];
    let mut q1 = vec![0i8; t * latent];
    let mut d0 = vec![0.0f32; t * ng];
    let mut d1 = vec![0.0f32; t * ng];
    for tok in 0..t {
        let row = &z_in[tok * latent..(tok + 1) * latent];
        let ss: f32 = row.iter().map(|&v| v * v).sum();
        let inv = 1.0f32 / (ss / (latent as f32) + eps).sqrt();
        let mut normed = vec![0.0f32; latent];
        for i in 0..latent {
            normed[i] = row[i] * inv * norm_w[i];
        }
        f32_out[tok * latent..(tok + 1) * latent].copy_from_slice(&normed);
        if do_fwht {
            fwht64_scalar(&mut normed);
        }
        for g in 0..ng {
            let sl = &normed[g * 64..(g + 1) * 64];
            let am0 = sl.iter().map(|&v| v.abs()).fold(0.0f32, f32::max);
            let sc0 = am0 / 127.0f32;
            let inv0 = if am0 > 0.0 { 127.0f32 / am0 } else { 0.0 };
            d0[tok * ng + g] = sc0;
            for j in 0..64 {
                q0[tok * latent + g * 64 + j] = (sl[j] * inv0).round().clamp(-127.0, 127.0) as i8;
            }
            if two_term {
                let mut rem = [0.0f32; 64];
                for j in 0..64 {
                    rem[j] = sl[j] - sc0 * (q0[tok * latent + g * 64 + j] as f32);
                }
                let am1 = rem.iter().map(|&v| v.abs()).fold(0.0f32, f32::max);
                let sc1 = am1 / 127.0f32;
                let inv1 = if am1 > 0.0 { 127.0f32 / am1 } else { 0.0 };
                d1[tok * ng + g] = sc1;
                for j in 0..64 {
                    q1[tok * latent + g * 64 + j] = (rem[j] * inv1).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
    }
    (f32_out, q0, d0, q1, d1)
}

#[test]
fn test_iter7_ypairs_determinism_and_reduce() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x7001_2026_1218_0001);

    let (e_cnt, topk, latent, inter) = (512usize, 10usize, 768usize, 1024usize);
    let gpu_ids = [1usize, 17, 65, 130, 195, 260, 325, 400, 450, 505];
    let max_tc = 64usize;
    let max_p = max_tc * topk;

    let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
    let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
    let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
    let d_orig_pair_ids = DevBuf::<i32>::alloc(max_p).unwrap();
    let mut d_y_pairs = DevBuf::<f32>::alloc(max_p * latent).unwrap();
    let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
    let d_wt = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
    let d_counts = DevBuf::<i32>::alloc(4).unwrap();
    let d_cpu_cnt = DevBuf::<i32>::alloc(1).unwrap();
    let zq = OwnedQ8Scratch::alloc(max_tc * latent);
    let hq = OwnedQ8Scratch::alloc(max_p * inter);
    let norm_q8 = OwnedQ8Scratch::alloc(max_tc * latent);
    let mut d_z_out = DevBuf::<f32>::alloc(max_tc * latent).unwrap();
    let d_out_f32 = DevBuf::<f32>::alloc(max_tc * latent).unwrap();

    let norm_w: Vec<f32> = (0..latent).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let d_nw = DevBuf::from_slice(&norm_w).unwrap();
    let z_all: Vec<f32> = (0..max_tc * latent).map(|_| rng.next_f32(-0.8, 0.8)).collect();
    let d_z = DevBuf::from_slice(&z_all).unwrap();

    let bufs_yp = GroupedMoeBuffers {
        groups: d_groups.as_u64(),
        tok_ids: d_tok_ids.as_u64(),
        pair_w: d_pair_w.as_u64(),
        orig_pair_ids: d_orig_pair_ids.as_u64(),
        y_pairs: d_y_pairs.as_u64(),
        sdot_grps: d_sdot.as_u64(),
        wmma_tiles: d_wt.as_u64(),
        counts: d_counts.as_u64(),
        cpu_cnt_opt: d_cpu_cnt.as_u64(),
        z_q8: zq.scratch,
        h_q8: hq.scratch,
        h_pairs_f32: 0,
    };

    // 1. 32-run bit-exact 0.000000 determinism of y_pairs gpu_moe_grouped + reduce_moe_pairs_wait_cpu_rmsnorm_q8 across Tc=1..64
    for &(fmt, w32) in &[(WeightFmt::S2K, true), (WeightFmt::S2K, false), (WeightFmt::S3K, true)] {
        let fix = build_sk_moe_fixture(fmt, e_cnt, &gpu_ids, 6, latent, inter, w32, &mut rng);
        for &tc in &[1usize, 2, 4, 8, 12, 16, 27, 32, 64] {
            let p = tc * topk;
            let mut tidx = vec![0i32; p];
            let mut tw = vec![0.0f32; p];
            for t in 0..tc {
                let mut used = Vec::with_capacity(topk);
                for ki in 0..topk {
                    let cand = if ki == 0 {
                        gpu_ids[0] as i32
                    } else if ki == 1 && t < 10 {
                        gpu_ids[1] as i32
                    } else if ki == 2 {
                        gpu_ids[2 + (t % 5)] as i32
                    } else if ki == 3 {
                        200 + (t as i32 % 10)
                    } else {
                        let mut c = ((t * 17 + ki * 31) % e_cnt) as i32;
                        while used.contains(&c) {
                            c = (c + 1) % (e_cnt as i32);
                        }
                        c
                    };
                    used.push(cand);
                    tidx[t * topk + ki] = cand;
                    tw[t * topk + ki] = rng.next_f32(0.05, 0.3);
                }
            }
            let d_tidx = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();
            let poison_yp = vec![f32::NAN; p * latent];
            let poison_z = vec![1234.5f32; tc * latent];

            for &(two_term, do_fwht) in &[(false, true), (true, false)] {
                let mut ref_z_out = Vec::new();
                let mut ref_f32 = Vec::new();
                let mut ref_q0 = Vec::new();
                let mut ref_d0 = Vec::new();
                let mut max_nondet = 0.0f32;

                let n_reps = if tc == 1 || tc == 12 || tc == 16 || tc == 27 || tc == 64 { 32 } else { 4 };
                for rep in 0..n_reps {
                    if rep == 0 {
                        d_y_pairs.copy_from_host(&poison_yp).unwrap();
                        d_z_out.copy_from_host(&poison_z).unwrap();
                    }
                    k.gpu_moe_grouped(
                        fmt,
                        fix._arena.as_u64(),
                        fix.descs_dev.as_u64(),
                        d_tidx.as_u64(),
                        d_tw.as_u64(),
                        d_z.as_u64(),
                        &bufs_yp,
                        d_z_out.as_u64(),
                        tc as i32,
                        e_cnt as i32,
                        gpu_ids.len() as i32,
                        topk as i32,
                        latent as i32,
                        inter as i32,
                        16.0,
                        do_fwht,
                        two_term,
                        true,
                        w32,
                        false,
                        &st,
                    )
                    .unwrap();
                    k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                        bufs_yp.y_pairs,
                        fix.descs_dev.as_u64(),
                        d_tidx.as_u64(),
                        d_tw.as_u64(),
                        e_cnt as i32,
                        topk as i32,
                        d_z_out.as_u64(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        d_nw.as_u64(),
                        d_out_f32.as_u64(),
                        &norm_q8.scratch,
                        tc as i32,
                        latent as i32,
                        1e-6,
                        do_fwht,
                        two_term,
                        &st,
                    )
                    .unwrap();
                    st.synchronize().unwrap();

                    let mut hz = vec![0.0f32; tc * latent];
                    let mut hf = vec![0.0f32; tc * latent];
                    let mut hq0 = vec![0i8; tc * latent];
                    let mut hd0 = vec![0.0f32; tc * (latent / 64)];
                    d_z_out.copy_to_host(&mut hz).unwrap();
                    d_out_f32.copy_to_host(&mut hf).unwrap();
                    norm_q8._q0.copy_to_host(&mut hq0).unwrap();
                    norm_q8._d0.copy_to_host(&mut hd0).unwrap();

                    if rep == 0 {
                        // Verify skip-zero did not touch non-resident y_pairs, yet z_out_gpu has zero NaNs and matches scalar ref
                        assert!(hz.iter().all(|v| v.is_finite()), "NaN/Inf in z_out_gpu fmt={fmt:?} tc={tc}");
                        let ref_s = scalar_moe_reference(
                            &fix, &z_all[..tc * latent], &tidx, &tw, tc, topk, latent, inter, 16.0, do_fwht,
                        );
                        let cos = cosine_sim(&hz, &ref_s);
                        assert!(cos > 0.999, "ypairs parity fmt={fmt:?} w32={w32} tc={tc} 2t={two_term} cos={cos}");
                        let (rf, rq0, rd0, _, _) = scalar_rmsnorm_q8_ref(&hz, &norm_w, tc, latent, 1e-6, do_fwht, two_term);
                        assert!(max_abs_diff(&hf, &rf) < 1e-5, "rmsnorm f32 mismatch tc={tc}");
                        let dq: i32 = hq0.iter().zip(rq0.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
                        assert!(dq <= 1 && max_abs_diff(&hd0, &rd0) < 1e-5, "rmsnorm q8 mismatch tc={tc} dq={dq}");
                        ref_z_out = hz;
                        ref_f32 = hf;
                        ref_q0 = hq0;
                        ref_d0 = hd0;
                    } else {
                        max_nondet = max_nondet.max(max_abs_diff(&ref_z_out, &hz));
                        max_nondet = max_nondet.max(max_abs_diff(&ref_f32, &hf));
                        max_nondet = max_nondet.max(max_abs_diff(&ref_d0, &hd0));
                        assert_eq!(ref_q0, hq0, "q0 non-deterministic fmt={fmt:?} tc={tc} rep={rep}");
                    }
                }
                assert_eq!(
                    max_nondet, 0.0,
                    "y_pairs determinism failed fmt={fmt:?} w32={w32} tc={tc} 2t={two_term}: {max_nondet}"
                );
            }
        }
    }

    // 2. Live mapped CPU wait-add (ld_nt), cpu_cnt=0 fast-skip, max_spins timeout, y_pairs=0 pure CPU, and orig_pair_ids==0 fallback
    {
        let fix = build_sk_moe_fixture(WeightFmt::S2K, e_cnt, &gpu_ids, 4, latent, inter, true, &mut rng);
        let mut h_cpu_z = PinnedMappedBuf::<f32>::alloc_mapped(32 * latent).unwrap();
        let mut h_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
        let mut h_to = PinnedMappedBuf::<i32>::alloc_mapped(1).unwrap();

        for &tc in &[1usize, 4, 12, 16, 27] {
            let p = tc * topk;
            let tidx: Vec<i32> = (0..p).map(|i| if i % 2 == 0 { gpu_ids[i % 4] as i32 } else { 300 }).collect();
            let tw: Vec<f32> = (0..p).map(|_| rng.next_f32(0.05, 0.25)).collect();
            let cpu_vals: Vec<f32> = (0..tc * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let d_tidx = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();

            // First compute pure GPU y_pairs -> z_out_gpu ref
            k.gpu_moe_grouped(
                WeightFmt::S2K, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs_yp, d_z_out.as_u64(),
                tc as i32, e_cnt as i32, gpu_ids.len() as i32, topk as i32,
                latent as i32, inter as i32, 16.0, true, true, true, true, false, &st,
            ).unwrap();
            k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                bufs_yp.y_pairs, fix.descs_dev.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
                e_cnt as i32, topk as i32, d_z_out.as_u64(), 0, 0, 0, 0, 0, 0,
                0, 0, &SkQ8ActScratch::default(), tc as i32, latent as i32, 1e-6, true, true, &st,
            ).unwrap();
            st.synchronize().unwrap();
            let mut gpu_only = vec![0.0f32; tc * latent];
            d_z_out.copy_to_host(&mut gpu_only).unwrap();

            // Now verify orig_pair_ids==0 fallback (atomicAdd into z_out_gpu) matches gpu_only
            let bufs_fallback = GroupedMoeBuffers { orig_pair_ids: 0, y_pairs: 0, ..bufs_yp };
            k.gpu_moe_grouped(
                WeightFmt::S2K, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs_fallback, d_z_out.as_u64(),
                tc as i32, e_cnt as i32, gpu_ids.len() as i32, topk as i32,
                latent as i32, inter as i32, 16.0, true, true, true, true, false, &st,
            ).unwrap();
            st.synchronize().unwrap();
            let mut fb_out = vec![0.0f32; tc * latent];
            d_z_out.copy_to_host(&mut fb_out).unwrap();
            let fb_diff = max_abs_diff(&gpu_only, &fb_out);
            assert!(fb_diff < 5e-5, "orig_pair_ids==0 fallback mismatch tc={tc} diff={fb_diff}");

            // Live concurrent CPU thread signaling mapped_cpu_done_seq
            h_seq.as_mut_slice()[0] = 0;
            h_to.as_mut_slice()[0] = 0;
            let cpu_ptr = h_cpu_z.host_ptr() as usize;
            let seq_ptr = h_seq.host_ptr() as usize;
            let cpu_copy = cpu_vals.clone();
            let th = std::thread::spawn(move || unsafe {
                let zp = cpu_ptr as *mut f32;
                let sp = seq_ptr as *const std::sync::atomic::AtomicU64;
                for (i, &v) in cpu_copy.iter().enumerate() {
                    *zp.add(i) = v;
                }
                (*sp).store(42, std::sync::atomic::Ordering::Release);
            });
            k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                bufs_yp.y_pairs, fix.descs_dev.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
                e_cnt as i32, topk as i32, d_z_out.as_u64(), h_cpu_z.dev_ptr(), h_seq.dev_ptr(),
                42, 0, h_to.dev_ptr(), d_cpu_cnt.as_u64(), d_nw.as_u64(), d_out_f32.as_u64(),
                &norm_q8.scratch, tc as i32, latent as i32, 1e-6, true, true, &st,
            ).unwrap();
            st.synchronize().unwrap();
            th.join().unwrap();
            assert_eq!(h_to.as_slice()[0], 0);
            let mut got_z = vec![0.0f32; tc * latent];
            let mut got_f32 = vec![0.0f32; tc * latent];
            d_z_out.copy_to_host(&mut got_z).unwrap();
            d_out_f32.copy_to_host(&mut got_f32).unwrap();
            let exp_sum: Vec<f32> = gpu_only.iter().zip(cpu_vals.iter()).map(|(&a, &b)| a + b).collect();
            assert!(max_abs_diff(&got_z, &exp_sum) < 1e-5, "mapped CPU add mismatch tc={tc}");
            let (exp_f32, _, _, _, _) = scalar_rmsnorm_q8_ref(&exp_sum, &norm_w, tc, latent, 1e-6, true, true);
            assert!(max_abs_diff(&got_f32, &exp_f32) < 1e-5, "mapped CPU norm mismatch tc={tc}");

            // cpu_cnt == 0 fast-skip (mapped memory poisoned, seq not signaled)
            for v in &mut h_cpu_z.as_mut_slice()[..tc * latent] {
                *v = 999.0;
            }
            h_seq.as_mut_slice()[0] = 0;
            let mut d_zero_cnt = DevBuf::<i32>::alloc(1).unwrap();
            d_zero_cnt.copy_from_host(&[0i32]).unwrap();
            k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                bufs_yp.y_pairs, fix.descs_dev.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
                e_cnt as i32, topk as i32, d_z_out.as_u64(), h_cpu_z.dev_ptr(), h_seq.dev_ptr(),
                99, 0, h_to.dev_ptr(), d_zero_cnt.as_u64(), d_nw.as_u64(), d_out_f32.as_u64(),
                &norm_q8.scratch, tc as i32, latent as i32, 1e-6, false, false, &st,
            ).unwrap();
            st.synchronize().unwrap();
            d_z_out.copy_to_host(&mut got_z).unwrap();
            assert!(max_abs_diff(&got_z, &gpu_only) < 1e-5, "cpu_cnt=0 fast-skip failed tc={tc}");

            // y_pairs == 0 pure CPU mapped path
            for (i, &v) in cpu_vals.iter().enumerate() {
                h_cpu_z.as_mut_slice()[i] = v;
            }
            h_seq.as_mut_slice()[0] = 100;
            k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                0, fix.descs_dev.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
                e_cnt as i32, topk as i32, d_z_out.as_u64(), h_cpu_z.dev_ptr(), h_seq.dev_ptr(),
                100, 0, h_to.dev_ptr(), 0, d_nw.as_u64(), d_out_f32.as_u64(),
                &norm_q8.scratch, tc as i32, latent as i32, 1e-6, true, false, &st,
            ).unwrap();
            st.synchronize().unwrap();
            d_z_out.copy_to_host(&mut got_z).unwrap();
            assert!(max_abs_diff(&got_z, &cpu_vals) < 1e-5, "y_pairs=0 pure CPU failed tc={tc}");
        }

        // max_spins timeout check
        h_seq.as_mut_slice()[0] = 0;
        h_to.as_mut_slice()[0] = 0;
        k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
            0, 0, 0, 0, 0, 0, d_z_out.as_u64(), h_cpu_z.dev_ptr(), h_seq.dev_ptr(),
            999, 50, h_to.dev_ptr(), 0, d_nw.as_u64(), 0, &norm_q8.scratch, 4, latent as i32, 1e-6, false, false, &st,
        ).unwrap();
        st.synchronize().unwrap();
        assert_eq!(h_to.as_slice()[0], 1);
    }

    // 3. Generic latent % 64 == 0 fallback (latent=1024 ng<=64 and latent=4608 ng>64, t=4 & t=20)
    for &(lat, tc) in &[(1024usize, 4usize), (4608usize, 20usize)] {
        let tk = 4usize;
        let ng = lat / 64;
        let mut descs = vec![GpuExpertDescDev::default(); 8];
        descs[0].resident = 1;
        descs[2].resident = 1;
        let d_descs = DevBuf::from_slice(&descs).unwrap();
        let tidx: Vec<i32> = (0..tc * tk).map(|i| (i % 4) as i32).collect();
        let tw: Vec<f32> = (0..tc * tk).map(|_| rng.next_f32(0.1, 0.5)).collect();
        let yp: Vec<f32> = (0..tc * tk * lat).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let nw: Vec<f32> = (0..lat).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let d_tidx = DevBuf::from_slice(&tidx).unwrap();
        let d_tw = DevBuf::from_slice(&tw).unwrap();
        let d_yp = DevBuf::from_slice(&yp).unwrap();
        let d_nw = DevBuf::from_slice(&nw).unwrap();
        let d_out = DevBuf::<f32>::alloc(tc * lat).unwrap();
        let q_out = OwnedQ8Scratch::alloc(tc * lat);

        let mut exp_z = vec![0.0f32; tc * lat];
        for t in 0..tc {
            for kk in 0..tk {
                let pair = t * tk + kk;
                if descs[tidx[pair] as usize].resident != 0 {
                    for d in 0..lat {
                        exp_z[t * lat + d] += tw[pair] * yp[pair * lat + d];
                    }
                }
            }
        }
        let (exp_f32, exp_q0, exp_d0, exp_q1, exp_d1) = scalar_rmsnorm_q8_ref(&exp_z, &nw, tc, lat, 1e-6, true, true);
        k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
            d_yp.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
            8, tk as i32, 0, 0, 0, 0, 0, 0, 0, d_nw.as_u64(), d_out.as_u64(),
            &q_out.scratch, tc as i32, lat as i32, 1e-6, true, true, &st,
        ).unwrap();
        st.synchronize().unwrap();
        let mut got_f = vec![0.0f32; tc * lat];
        let mut got_q0 = vec![0i8; tc * lat];
        let mut got_q1 = vec![0i8; tc * lat];
        let mut got_d0 = vec![0.0f32; tc * ng];
        let mut got_d1 = vec![0.0f32; tc * ng];
        d_out.copy_to_host(&mut got_f).unwrap();
        q_out._q0.copy_to_host(&mut got_q0).unwrap();
        q_out._q1.copy_to_host(&mut got_q1).unwrap();
        q_out._d0.copy_to_host(&mut got_d0).unwrap();
        q_out._d1.copy_to_host(&mut got_d1).unwrap();
        assert!(max_abs_diff(&got_f, &exp_f32) < 1e-5, "generic fallback f32 lat={lat} tc={tc}");
        let dq0: i32 = got_q0.iter().zip(exp_q0.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        let dq1: i32 = got_q1.iter().zip(exp_q1.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        assert!(dq0 <= 1 && dq1 <= 1 && max_abs_diff(&got_d0, &exp_d0) < 1e-5 && max_abs_diff(&got_d1, &exp_d1) < 1e-5);
    }

    // 4. MXFP4 y_pairs + reduce parity (Tc=3, 16)
    {
        let (mx_e, mx_gpu, mx_tk, mx_lat, mx_int) = (8usize, 4usize, 4usize, 256usize, 256usize);
        let w1_nblk = mx_lat / 32;
        let w2_nblk = mx_int / 32;
        let w1_qb = mx_int * (mx_lat / 2);
        let w1_sb = mx_int * w1_nblk;
        let w2_qb = mx_lat * (mx_int / 2);
        let w2_sb = mx_lat * w2_nblk;
        let exp_b = (w1_qb + w1_sb + w2_qb + w2_sb + 63) & !63;
        let mut mx_arena = vec![0u8; mx_gpu * exp_b];
        let mut mx_descs = vec![GpuExpertDescDev::default(); mx_e];
        let mut w1_ref = Vec::new();
        let mut w2_ref = Vec::new();
        for e in 0..mx_gpu {
            let mut w1q = vec![0u8; w1_qb];
            let mut w1s = vec![0u8; w1_sb];
            let mut w2q = vec![0u8; w2_qb];
            let mut w2s = vec![0u8; w2_sb];
            for b in &mut w1q { *b = (rng.next_u64() & 0xFF) as u8; }
            for b in &mut w1s { *b = (124 + (rng.next_u64() % 4)) as u8; }
            for b in &mut w2q { *b = (rng.next_u64() & 0xFF) as u8; }
            for b in &mut w2s { *b = (124 + (rng.next_u64() % 4)) as u8; }
            let mut d1 = vec![0.0f32; mx_int * mx_lat];
            for r in 0..mx_int {
                for b in 0..w1_nblk {
                    let sc = f32::from_bits((w1s[r * w1_nblk + b] as u32) << 23);
                    for j in 0..16 {
                        let by = w1q[r * (mx_lat / 2) + b * 16 + j];
                        d1[r * mx_lat + b * 32 + 2 * j] = E2M1_LUT[(by & 0xF) as usize] * sc;
                        d1[r * mx_lat + b * 32 + 2 * j + 1] = E2M1_LUT[((by >> 4) & 0xF) as usize] * sc;
                    }
                }
            }
            let mut d2 = vec![0.0f32; mx_lat * mx_int];
            for r in 0..mx_lat {
                for b in 0..w2_nblk {
                    let sc = f32::from_bits((w2s[r * w2_nblk + b] as u32) << 23);
                    for j in 0..16 {
                        let by = w2q[r * (mx_int / 2) + b * 16 + j];
                        d2[r * mx_int + b * 32 + 2 * j] = E2M1_LUT[(by & 0xF) as usize] * sc;
                        d2[r * mx_int + b * 32 + 2 * j + 1] = E2M1_LUT[((by >> 4) & 0xF) as usize] * sc;
                    }
                }
            }
            w1_ref.push(d1);
            w2_ref.push(d2);
            let off = e * exp_b;
            mx_arena[off..off + w1_qb].copy_from_slice(&w1q);
            mx_arena[off + w1_qb..off + w1_qb + w1_sb].copy_from_slice(&w1s);
            mx_arena[off + w1_qb + w1_sb..off + w1_qb + w1_sb + w2_qb].copy_from_slice(&w2q);
            mx_arena[off + w1_qb + w1_sb + w2_qb..off + w1_qb + w1_sb + w2_qb + w2_sb].copy_from_slice(&w2s);
            mx_descs[e] = GpuExpertDescDev {
                w1_off: off as u64,
                w1_scale_off: (off + w1_qb) as u64,
                w2_off: (off + w1_qb + w1_sb) as u64,
                w2_scale_off: (off + w1_qb + w1_sb + w2_qb) as u64,
                code: WeightFmt::Mxfp4 as i32 as u8,
                resident: 1,
                layout_flags: 0,
                pad: 0,
            };
        }
        let d_mxa = DevBuf::from_slice(&mx_arena).unwrap();
        let d_mxd = DevBuf::from_slice(&mx_descs).unwrap();
        let d_hp = DevBuf::<f32>::alloc(16 * mx_tk * mx_int).unwrap();
        let d_mx_yp = DevBuf::<f32>::alloc(16 * mx_tk * mx_lat).unwrap();
        let d_mx_z = DevBuf::<f32>::alloc(16 * mx_lat).unwrap();
        let mx_bufs = GroupedMoeBuffers { h_pairs_f32: d_hp.as_u64(), y_pairs: d_mx_yp.as_u64(), ..bufs_yp };
        for &tc in &[3usize, 16] {
            let tidx: Vec<i32> = (0..tc * mx_tk).map(|i| (i % 6) as i32).collect();
            let tw: Vec<f32> = (0..tc * mx_tk).map(|_| rng.next_f32(0.1, 0.4)).collect();
            let z: Vec<f32> = (0..tc * mx_lat).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let d_ti = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();
            let d_z = DevBuf::from_slice(&z).unwrap();
            k.gpu_moe_grouped(
                WeightFmt::Mxfp4, d_mxa.as_u64(), d_mxd.as_u64(), d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                &mx_bufs, 0, tc as i32, mx_e as i32, mx_gpu as i32, mx_tk as i32, mx_lat as i32, mx_int as i32,
                16.0, false, false, false, false, false, &st,
            ).unwrap();
            k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                d_mx_yp.as_u64(), d_mxd.as_u64(), d_ti.as_u64(), d_tw.as_u64(),
                mx_e as i32, mx_tk as i32, d_mx_z.as_u64(), 0, 0, 0, 0, 0, 0,
                0, 0, &SkQ8ActScratch::default(), tc as i32, mx_lat as i32, 1e-6, false, false, &st,
            ).unwrap();
            st.synchronize().unwrap();
            let mut got = vec![0.0f32; tc * mx_lat];
            d_mx_z.copy_to_host(&mut got).unwrap();
            let mut exp = vec![0.0f32; tc * mx_lat];
            for t in 0..tc {
                for kk in 0..mx_tk {
                    let e = tidx[t * mx_tk + kk] as usize;
                    if e >= mx_gpu { continue; }
                    let mut h = vec![0.0f32; mx_int];
                    for r in 0..mx_int {
                        let dot: f32 = (0..mx_lat).map(|c| w1_ref[e][r * mx_lat + c] * z[t * mx_lat + c]).sum();
                        h[r] = clamped_relu2_f32(dot, 16.0);
                    }
                    for r in 0..mx_lat {
                        let dot: f32 = (0..mx_int).map(|c| w2_ref[e][r * mx_int + c] * h[c]).sum();
                        exp[t * mx_lat + r] += tw[t * mx_tk + kk] * dot;
                    }
                }
            }
            let diff = max_abs_diff(&got, &exp);
            let cos = cosine_sim(&got, &exp);
            let max_mag = exp.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            assert!(
                diff < 2e-3 && cos > 0.999999,
                "mxfp4 ypairs tc={tc}: diff={diff} cos={cos} max_mag={max_mag} got0..3={:?} exp0..3={:?}",
                &got[..3], &exp[..3]
            );
        }
    }
}

#[test]
fn test_iter7_1t_sdot_vs_wmma_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x7002_2026_1218_0002);

    // Check !TWO_TERM (KC_1T) w1_sdot/w2_sdot vs WMMA (b16 and b32) on identical quantized inputs
    let (e_cnt, topk, latent, inter) = (16usize, 8usize, 768usize, 4096usize);
    let gpu_ids = [0usize, 1, 2, 3, 4, 5, 6, 7];
    let max_tc = 28usize;
    let max_p = max_tc * topk;

    let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
    let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
    let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
    let d_orig_pair_ids = DevBuf::<i32>::alloc(max_p).unwrap();
    let d_yp_sdot = DevBuf::<f32>::alloc(max_p * latent).unwrap();
    let d_yp_wmma = DevBuf::<f32>::alloc(max_p * latent).unwrap();
    let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
    let d_wt = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
    let d_counts = DevBuf::<i32>::alloc(4).unwrap();
    let zq = OwnedQ8Scratch::alloc(max_tc * latent);
    let hq = OwnedQ8Scratch::alloc(max_p * inter);
    let d_z_sdot = DevBuf::<f32>::alloc(max_tc * latent).unwrap();
    let d_z_wmma = DevBuf::<f32>::alloc(max_tc * latent).unwrap();

    for &(fmt, w32) in &[(WeightFmt::S2K, true), (WeightFmt::S3K, true), (WeightFmt::S2K, false)] {
        let fix = build_sk_moe_fixture(fmt, e_cnt, &gpu_ids, 8, latent, inter, w32, &mut rng);
        for &tc in &[8usize, 12, 27] {
            let p = tc * topk;
            // Expert 0 gets cv=tc (hits b16 at 8/12, b32 at 27), expert 1 gets cv=4 (hits b16), others mixed
            let tidx: Vec<i32> = (0..p).map(|i| {
                let t = i / topk;
                let ki = i % topk;
                if ki == 0 { 0 }
                else if ki == 1 && t < 4 { 1 }
                else if ki == 2 && t < 16 { 2 }
                else { ((ki + t) % 7 + 1) as i32 }
            }).collect();
            let tw: Vec<f32> = (0..p).map(|_| rng.next_f32(0.05, 0.25)).collect();
            let z: Vec<f32> = (0..tc * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let d_tidx = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();
            let d_z = DevBuf::from_slice(&z).unwrap();

            // Pre-quantize once so both paths see bit-exact identical input Q8_G64
            k.quant_x_q8_g64(d_z.as_u64(), &zq.scratch, tc as i32, latent as i32, false, &st).unwrap();

            let bufs_s = GroupedMoeBuffers {
                groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
                orig_pair_ids: d_orig_pair_ids.as_u64(), y_pairs: d_yp_sdot.as_u64(),
                sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_counts.as_u64(),
                cpu_cnt_opt: 0, z_q8: zq.scratch, h_q8: hq.scratch, h_pairs_f32: 0,
            };
            let bufs_w = GroupedMoeBuffers { y_pairs: d_yp_wmma.as_u64(), ..bufs_s };

            for &do_fwht in &[true, false] {
                k.gpu_moe_grouped(
                    fmt, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                    d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs_s, 0,
                    tc as i32, e_cnt as i32, gpu_ids.len() as i32, topk as i32,
                    latent as i32, inter as i32, 16.0, do_fwht, false, false, w32, true, &st,
                ).unwrap();
                k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                    d_yp_sdot.as_u64(), fix.descs_dev.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
                    e_cnt as i32, topk as i32, d_z_sdot.as_u64(), 0, 0, 0, 0, 0, 0,
                    0, 0, &SkQ8ActScratch::default(), tc as i32, latent as i32, 1e-6, do_fwht, false, &st,
                ).unwrap();

                k.gpu_moe_grouped(
                    fmt, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                    d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs_w, 0,
                    tc as i32, e_cnt as i32, gpu_ids.len() as i32, topk as i32,
                    latent as i32, inter as i32, 16.0, do_fwht, false, true, w32, true, &st,
                ).unwrap();
                k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                    d_yp_wmma.as_u64(), fix.descs_dev.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
                    e_cnt as i32, topk as i32, d_z_wmma.as_u64(), 0, 0, 0, 0, 0, 0,
                    0, 0, &SkQ8ActScratch::default(), tc as i32, latent as i32, 1e-6, do_fwht, false, &st,
                ).unwrap();
                st.synchronize().unwrap();

                let mut hs = vec![0.0f32; tc * latent];
                let mut hw = vec![0.0f32; tc * latent];
                d_z_sdot.copy_to_host(&mut hs).unwrap();
                d_z_wmma.copy_to_host(&mut hw).unwrap();
                let diff = max_abs_diff(&hs, &hw);
                let cos = cosine_sim(&hs, &hw);
                let max_mag = hs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let rel = diff / max_mag.max(1e-6);
                println!("  !TWO_TERM sdot vs wmma {fmt:?} w32={w32} tc={tc} fwht={do_fwht}: max_abs={diff:.7} rel={rel:.2e} cos={cos:.9} max_mag={max_mag:.4}");
                assert!(rel < 5e-4 && cos > 0.9999999, "!TWO_TERM KC_1T sdot vs wmma {fmt:?} w32={w32} tc={tc} fwht={do_fwht}: diff={diff} rel={rel} cos={cos} max_mag={max_mag}");
            }
        }
    }
}

#[test]
fn test_iter7_3tier_w32_moe_correctness() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x7003_2026_1218_0003);

    // Covers cv==1 (cv1), cv in 2..=16 (b16), cv in 17..=32 (b32), cv=33 (b32+b16 n_m=1),
    // cv=48 (b32+b16 n_m=16), cv=49 (2x b32), cv=65 (2x b32 + b16 n_m=1), plus CPU experts!
    let (e_cnt, topk, latent, inter) = (512usize, 10usize, 768usize, 4096usize);
    let gpu_ids = [2usize, 10, 25, 60, 120, 190, 250, 310, 380, 440, 495, 510];
    let target_cv = [1usize, 2, 7, 16, 17, 27, 32, 33, 48, 49, 65, 0];
    let tc = 72usize;
    let p = tc * topk;

    let mut is_gpu = vec![false; e_cnt];
    for &eid in &gpu_ids {
        is_gpu[eid] = true;
    }
    let mut hits = vec![0usize; gpu_ids.len()];
    let mut tidx = vec![0i32; p];
    let mut tw = vec![0.0f32; p];
    for t in 0..tc {
        for ki in 0..topk {
            let mut chosen = (((t * 41 + ki * 59) % (e_cnt - 1)) + 1) as usize;
            while is_gpu[chosen] {
                chosen = (chosen + 1) % e_cnt;
            }
            for (slot, &eid) in gpu_ids.iter().enumerate() {
                if hits[slot] < target_cv[slot] {
                    let dup = (0..ki).any(|prev| tidx[t * topk + prev] == eid as i32);
                    if !dup {
                        chosen = eid;
                        hits[slot] += 1;
                        break;
                    }
                }
            }
            tidx[t * topk + ki] = chosen as i32;
            tw[t * topk + ki] = rng.next_f32(0.05, 0.3);
        }
    }
    assert_eq!(hits, target_cv);

    let d_tidx = DevBuf::from_slice(&tidx).unwrap();
    let d_tw = DevBuf::from_slice(&tw).unwrap();
    let z: Vec<f32> = (0..tc * latent).map(|_| rng.next_f32(-0.6, 0.6)).collect();
    let d_z = DevBuf::from_slice(&z).unwrap();

    let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
    let d_tok_ids = DevBuf::<i32>::alloc(p).unwrap();
    let d_pair_w = DevBuf::<f32>::alloc(p).unwrap();
    let d_orig_pair_ids = DevBuf::<i32>::alloc(p).unwrap();
    let d_yp_sdot = DevBuf::<f32>::alloc(p * latent).unwrap();
    let d_yp_3tier = DevBuf::<f32>::alloc(p * latent).unwrap();
    let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
    let d_wt = DevBuf::<MoeWmmaTile>::alloc(p).unwrap();
    let d_counts = DevBuf::<i32>::alloc(4).unwrap();
    let d_cpu_cnt = DevBuf::<i32>::alloc(1).unwrap();
    let zq = OwnedQ8Scratch::alloc(tc * latent);
    let hq = OwnedQ8Scratch::alloc(p * inter);
    let d_zs = DevBuf::<f32>::alloc(tc * latent).unwrap();
    let d_z3 = DevBuf::<f32>::alloc(tc * latent).unwrap();

    for fmt in [WeightFmt::S2K, WeightFmt::S3K] {
        // 8 weight slots = 13.8 MB (S2K) or 20.1 MB (S3K) -> peak VRAM well under 48 MB!
        let fix = build_sk_moe_fixture(fmt, e_cnt, &gpu_ids, 8, latent, inter, true, &mut rng);
        let bufs_s = GroupedMoeBuffers {
            groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
            orig_pair_ids: d_orig_pair_ids.as_u64(), y_pairs: d_yp_sdot.as_u64(),
            sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_counts.as_u64(),
            cpu_cnt_opt: d_cpu_cnt.as_u64(), z_q8: zq.scratch, h_q8: hq.scratch, h_pairs_f32: 0,
        };
        let bufs_3 = GroupedMoeBuffers { y_pairs: d_yp_3tier.as_u64(), ..bufs_s };

        for &(two_term, do_fwht) in &[(false, true), (true, true), (true, false)] {
            k.gpu_moe_grouped(
                fmt, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs_s, 0,
                tc as i32, e_cnt as i32, gpu_ids.len() as i32, topk as i32,
                latent as i32, inter as i32, 16.0, do_fwht, two_term, false, true, false, &st,
            ).unwrap();
            k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                d_yp_sdot.as_u64(), fix.descs_dev.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
                e_cnt as i32, topk as i32, d_zs.as_u64(), 0, 0, 0, 0, 0, 0,
                0, 0, &SkQ8ActScratch::default(), tc as i32, latent as i32, 1e-6, do_fwht, two_term, &st,
            ).unwrap();

            k.gpu_moe_grouped(
                fmt, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs_3, 0,
                tc as i32, e_cnt as i32, gpu_ids.len() as i32, topk as i32,
                latent as i32, inter as i32, 16.0, do_fwht, two_term, true, true, false, &st,
            ).unwrap();
            k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                d_yp_3tier.as_u64(), fix.descs_dev.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
                e_cnt as i32, topk as i32, d_z3.as_u64(), 0, 0, 0, 0, 0, 0,
                0, 0, &SkQ8ActScratch::default(), tc as i32, latent as i32, 1e-6, do_fwht, two_term, &st,
            ).unwrap();
            st.synchronize().unwrap();

            // Verify 3-tier partition counts (eff_wmma_i == 2) and MoeWmmaTile bit-31 encoding:
            // cv=1 -> 1 cv1 grp
            // cv=2,7,16 -> 3 b16; cv=17,27,32 -> 3 b32; cv=33 -> 1 b32 + 1 b16;
            // cv=48 -> 1 b32 + 1 b16; cv=49 -> 2 b32; cv=65 -> 2 b32 + 1 b16 => 6 b16 + 9 b32 = 15 tiles
            let mut h_cnt = [0i32; 4];
            let mut h_cpu = [0i32; 1];
            d_counts.copy_to_host(&mut h_cnt).unwrap();
            d_cpu_cnt.copy_to_host(&mut h_cpu).unwrap();
            assert_eq!(h_cnt[0], 11);
            assert_eq!(h_cnt[1], 1);
            assert_eq!(h_cnt[2], 15);
            let exp_gpu_tot: i32 = target_cv.iter().sum::<usize>() as i32;
            assert_eq!(h_cnt[3], exp_gpu_tot);
            assert_eq!(h_cpu[0], p as i32 - exp_gpu_tot);

            let mut h_wt = vec![MoeWmmaTile { grp_idx: 0, m_tile_off: 0 }; 15];
            d_wt.copy_to_host(&mut h_wt).unwrap();
            let n_b32 = h_wt.iter().filter(|t| t.m_tile_off < 0).count();
            let n_b16 = h_wt.iter().filter(|t| t.m_tile_off >= 0).count();
            assert_eq!(n_b32, 9, "expected 9 BMT=32 tiles");
            assert_eq!(n_b16, 6, "expected 6 BMT=16 tiles");

            let mut hs = vec![0.0f32; tc * latent];
            let mut h3 = vec![0.0f32; tc * latent];
            d_zs.copy_to_host(&mut hs).unwrap();
            d_z3.copy_to_host(&mut h3).unwrap();
            let diff = max_abs_diff(&hs, &h3);
            let cos = cosine_sim(&hs, &h3);
            let max_mag = hs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let rel = diff / max_mag.max(1e-6);
            println!("  3-tier W32 fmt={fmt:?} 2t={two_term} fwht={do_fwht}: diff={diff:.6} rel={rel:.2e} cos={cos:.9} max_mag={max_mag:.4}");
            assert!(
                rel < 3e-4 && cos > 0.999999,
                "3-tier W32 mismatch fmt={fmt:?} 2t={two_term} fwht={do_fwht}: diff={diff} rel={rel} cos={cos} max_mag={max_mag}"
            );
        }

        // Also test fused_zq8 at tc=12 and tc=16 (extended from tc<=8 to tc<=16)
        for &tc_q in &[12usize, 16usize] {
            let p_q = tc_q * topk;
            let tidx_q: Vec<i32> = (0..p_q).map(|i| gpu_ids[i % 8] as i32).collect();
            let tw_q: Vec<f32> = (0..p_q).map(|_| rng.next_f32(0.05, 0.25)).collect();
            let d_tiq = DevBuf::from_slice(&tidx_q).unwrap();
            let d_twq = DevBuf::from_slice(&tw_q).unwrap();
            k.gpu_moe_grouped(
                fmt, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                d_tiq.as_u64(), d_twq.as_u64(), d_z.as_u64(), &bufs_3, 0,
                tc_q as i32, e_cnt as i32, gpu_ids.len() as i32, topk as i32,
                latent as i32, inter as i32, 16.0, true, true, true, true, false, &st,
            ).unwrap();
            k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                d_yp_3tier.as_u64(), fix.descs_dev.as_u64(), d_tiq.as_u64(), d_twq.as_u64(),
                e_cnt as i32, topk as i32, d_z3.as_u64(), 0, 0, 0, 0, 0, 0,
                0, 0, &SkQ8ActScratch::default(), tc_q as i32, latent as i32, 1e-6, true, true, &st,
            ).unwrap();
            k.gpu_moe_grouped(
                fmt, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                d_tiq.as_u64(), d_twq.as_u64(), d_z.as_u64(), &bufs_s, 0,
                tc_q as i32, e_cnt as i32, gpu_ids.len() as i32, topk as i32,
                latent as i32, inter as i32, 16.0, true, true, false, true, false, &st,
            ).unwrap();
            k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                d_yp_sdot.as_u64(), fix.descs_dev.as_u64(), d_tiq.as_u64(), d_twq.as_u64(),
                e_cnt as i32, topk as i32, d_zs.as_u64(), 0, 0, 0, 0, 0, 0,
                0, 0, &SkQ8ActScratch::default(), tc_q as i32, latent as i32, 1e-6, true, true, &st,
            ).unwrap();
            st.synchronize().unwrap();
            let mut hs = vec![0.0f32; tc_q * latent];
            let mut h3 = vec![0.0f32; tc_q * latent];
            d_zs.copy_to_host(&mut hs).unwrap();
            d_z3.copy_to_host(&mut h3).unwrap();
            let mxd_q = max_abs_diff(&hs, &h3);
            let max_q = hs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            assert!(mxd_q / max_q.max(1e-6) < 2e-4 && cosine_sim(&hs, &h3) > 0.999999, "fused_zq8 tc={tc_q}: diff={mxd_q} max_mag={max_q}");
        }

        // Also verify legacy y_pairs == 0, orig_pair_ids == 0 atomicAdd fallback across all 3 tiers (cv1 + b16 + b32) at tc=72
        let bufs_legacy = GroupedMoeBuffers { orig_pair_ids: 0, y_pairs: 0, ..bufs_s };
        for &two_term in &[false, true] {
            k.gpu_moe_grouped(
                fmt, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs_legacy, d_zs.as_u64(),
                tc as i32, e_cnt as i32, gpu_ids.len() as i32, topk as i32,
                latent as i32, inter as i32, 16.0, true, two_term, false, true, false, &st,
            ).unwrap();
            k.gpu_moe_grouped(
                fmt, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs_legacy, d_z3.as_u64(),
                tc as i32, e_cnt as i32, gpu_ids.len() as i32, topk as i32,
                latent as i32, inter as i32, 16.0, true, two_term, true, true, false, &st,
            ).unwrap();
            st.synchronize().unwrap();
            let mut hs = vec![0.0f32; tc * latent];
            let mut h3 = vec![0.0f32; tc * latent];
            d_zs.copy_to_host(&mut hs).unwrap();
            d_z3.copy_to_host(&mut h3).unwrap();
            let diff = max_abs_diff(&hs, &h3);
            let max_mag = hs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let rel = diff / max_mag.max(1e-6);
            assert!(rel < 2.5e-4 && cosine_sim(&hs, &h3) > 0.999999, "legacy atomicAdd fallback {fmt:?} 2t={two_term}: diff={diff} rel={rel} max_mag={max_mag}");
        }
    }
}

#[test]
fn test_iter7_fwht_route_topk_doorbell_t12_t16() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x7004_2026_1218_0004);

    let (e, latent) = (512usize, 768usize);
    for &(t, topk, use_bias, do_fwht, has_db) in &[
        (1usize, 10usize, true, true, true),
        (8usize, 10usize, false, true, true),
        (12usize, 10usize, true, true, true),
        (16usize, 10usize, true, true, true),
        (16usize, 16usize, false, false, true),
        (16usize, 10usize, true, true, false),
    ] {
        let logits: Vec<f32> = (0..t * e).map(|_| rng.next_f32(-3.5, 3.5)).collect();
        let biases: Vec<f32> = (0..e).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let z_in: Vec<f32> = (0..t * latent).map(|_| rng.next_f32(-1.5, 1.5)).collect();

        let d_logits = DevBuf::from_slice(&logits).unwrap();
        let d_bias = DevBuf::from_slice(&biases).unwrap();
        let d_zin = DevBuf::from_slice(&z_in).unwrap();
        let d_zr_ref = DevBuf::from_slice(&z_in).unwrap();
        let d_zr_fus = DevBuf::from_slice(&z_in).unwrap();
        let d_ti_ref = DevBuf::<i32>::alloc(t * topk).unwrap();
        let d_ti_fus = DevBuf::<i32>::alloc(t * topk).unwrap();
        let d_tw_ref = DevBuf::<f32>::alloc(t * topk).unwrap();
        let d_tw_fus = DevBuf::<f32>::alloc(t * topk).unwrap();
        let pay_words = 2 * t * topk + t * latent;
        let mut h_pay = PinnedMappedBuf::<u32>::alloc_mapped(pay_words).unwrap();
        let mut h_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
        for v in h_pay.as_mut_slice() {
            *v = 0;
        }
        h_seq.as_mut_slice()[0] = 0;

        if do_fwht {
            k.fwht64_f32(d_zin.as_u64(), d_zr_ref.as_u64(), t as i32, latent as i32, &st).unwrap();
        }
        k.moe_route_topk(
            d_logits.as_u64(), if use_bias { d_bias.as_u64() } else { 0 },
            d_ti_ref.as_u64(), d_tw_ref.as_u64(), t as i32, e as i32, topk as i32, use_bias, 2.5, &st,
        ).unwrap();

        let seq_val = 0xCAFE_0000u64 + (t as u64) * 100 + topk as u64;
        k.moe_fwht_route_topk_doorbell(
            if do_fwht { d_zin.as_u64() } else { 0 },
            d_zr_fus.as_u64(),
            d_logits.as_u64(),
            if use_bias { d_bias.as_u64() } else { 0 },
            d_ti_fus.as_u64(),
            d_tw_fus.as_u64(),
            if has_db { h_pay.dev_ptr() } else { 0 },
            if has_db { h_seq.dev_ptr() } else { 0 },
            t as i32,
            e as i32,
            topk as i32,
            latent as i32,
            use_bias,
            2.5,
            seq_val,
            &st,
        ).unwrap();
        st.synchronize().unwrap();

        let (mut ti_a, mut ti_b) = (vec![0i32; t * topk], vec![0i32; t * topk]);
        let (mut tw_a, mut tw_b) = (vec![0.0f32; t * topk], vec![0.0f32; t * topk]);
        let (mut zr_a, mut zr_b) = (vec![0.0f32; t * latent], vec![0.0f32; t * latent]);
        d_ti_ref.copy_to_host(&mut ti_a).unwrap();
        d_ti_fus.copy_to_host(&mut ti_b).unwrap();
        d_tw_ref.copy_to_host(&mut tw_a).unwrap();
        d_tw_fus.copy_to_host(&mut tw_b).unwrap();
        d_zr_ref.copy_to_host(&mut zr_a).unwrap();
        d_zr_fus.copy_to_host(&mut zr_b).unwrap();

        assert_eq!(ti_a, ti_b, "t={t} topk={topk} bias={use_bias} fwht={do_fwht} idx mismatch");
        assert!(max_abs_diff(&tw_a, &tw_b) < 1e-6);
        assert!(max_abs_diff(&zr_a, &zr_b) < 1e-6);

        if has_db {
            assert_eq!(h_seq.as_slice()[0], seq_val);
            let pay = h_pay.as_slice();
            for i in 0..(t * topk) {
                assert_eq!(pay[i] as i32, ti_b[i]);
                assert_eq!(f32::from_bits(pay[t * topk + i]), tw_b[i]);
            }
            for i in 0..(t * latent) {
                assert_eq!(f32::from_bits(pay[2 * t * topk + i]), zr_b[i]);
            }
        }
    }
}

#[test]
#[ignore]
fn bench_iter7_moe_3tier_and_doorbell() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let ev0 = HipEvent::new().unwrap();
    let ev1 = HipEvent::new().unwrap();
    let mut rng = Rng(0x7005_2026_1218_0005);

    // Nano MoE dimensions [768 -> 4096 -> 768], S2_K_W32, 223 GPU / 289 CPU resident experts
    // Aliased across 8 weight slots (~13.8 MB) so total test VRAM stays < 42 MB!
    let (e_cnt, gpu_experts, topk, latent, inter) = (512usize, 223usize, 10usize, 768usize, 4096usize);
    let gpu_ids: Vec<usize> = (0..gpu_experts).map(|i| (i * 2) % e_cnt).collect();
    let fix = build_sk_moe_fixture(WeightFmt::S2K, e_cnt, &gpu_ids, 8, latent, inter, true, &mut rng);

    let max_tc = 304usize;
    let max_p = max_tc * topk;
    let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
    let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
    let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
    let d_orig_pair_ids = DevBuf::<i32>::alloc(max_p).unwrap();
    let d_y_pairs = DevBuf::<f32>::alloc(max_p * latent).unwrap();
    let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
    let d_wt = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
    let d_counts = DevBuf::<i32>::alloc(4).unwrap();
    let d_cpu_cnt = DevBuf::<i32>::alloc(1).unwrap();
    let zq = OwnedQ8Scratch::alloc(max_tc * latent);
    let hq = OwnedQ8Scratch::alloc(max_p * inter);
    let norm_q8 = OwnedQ8Scratch::alloc(max_tc * latent);
    let d_z_out = DevBuf::<f32>::alloc(max_tc * latent).unwrap();
    let d_nw = DevBuf::from_slice(&vec![1.0f32; latent]).unwrap();
    let d_z = DevBuf::from_slice(&(0..max_tc * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<_>>()).unwrap();

    let bufs_old = GroupedMoeBuffers {
        groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
        orig_pair_ids: 0, y_pairs: 0,
        sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_counts.as_u64(),
        cpu_cnt_opt: d_cpu_cnt.as_u64(), z_q8: zq.scratch, h_q8: hq.scratch, h_pairs_f32: 0,
    };
    let bufs_new = GroupedMoeBuffers {
        orig_pair_ids: d_orig_pair_ids.as_u64(),
        y_pairs: d_y_pairs.as_u64(),
        ..bufs_old
    };

    println!("\n=== Iter-7 MoE S2_K_W32 [768->4096->768] Bench (223 GPU / 289 CPU exp, <42 MB VRAM) ===");
    for &tc in &[8usize, 12, 27, 304] {
        let p = tc * topk;
        // Realistic Zipf-like routing: ~20% hot experts (cv high), rest spread across GPU+CPU experts
        let mut tidx = vec![0i32; p];
        let mut tw = vec![0.0f32; p];
        for t in 0..tc {
            for ki in 0..topk {
                tidx[t * topk + ki] = if ki < 2 {
                    gpu_ids[(t + ki) % 4] as i32
                } else if ki < 5 {
                    gpu_ids[(4 + ((t * 7 + ki) % 32)) % gpu_experts] as i32
                } else {
                    (((t * 37 + ki * 73) % (e_cnt / 2)) * 2 + 1) as i32
                };
                tw[t * topk + ki] = 0.1;
            }
        }
        let d_ti = DevBuf::from_slice(&tidx).unwrap();
        let d_tw = DevBuf::from_slice(&tw).unwrap();
        let iters = if tc <= 27 { 40 } else { 15 };

        for &two_term in &[false, true] {
            for &(label, use_wmma, use_yp) in &[
                ("SDOT4+atomic", false, false),
                ("3Tier+ypairs", true, true),
            ] {
                let bufs = if use_yp { &bufs_new } else { &bufs_old };
                for _ in 0..3 {
                    k.gpu_moe_grouped(
                        WeightFmt::S2K, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                        d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), bufs, d_z_out.as_u64(),
                        tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32,
                        latent as i32, inter as i32, 16.0, true, two_term, use_wmma, true, false, &st,
                    ).unwrap();
                    if use_yp {
                        k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                            bufs.y_pairs, fix.descs_dev.as_u64(), d_ti.as_u64(), d_tw.as_u64(),
                            e_cnt as i32, topk as i32, d_z_out.as_u64(), 0, 0, 0, 0, 0, 0,
                            d_nw.as_u64(), 0, &norm_q8.scratch, tc as i32, latent as i32, 1e-6, true, two_term, &st,
                        ).unwrap();
                    } else {
                        k.rmsnorm_q8(d_z_out.as_u64(), d_nw.as_u64(), 0, &norm_q8.scratch, tc as i32, latent as i32, 1e-6, true, two_term, &st).unwrap();
                    }
                }
                st.synchronize().unwrap();

                let mut h_cnt = [0i32; 4];
                d_counts.copy_to_host(&mut h_cnt).unwrap();

                ev0.record(&st).unwrap();
                for _ in 0..iters {
                    k.gpu_moe_grouped(
                        WeightFmt::S2K, fix._arena.as_u64(), fix.descs_dev.as_u64(),
                        d_ti.as_u64(), d_tw.as_u64(), d_z.as_u64(), bufs, d_z_out.as_u64(),
                        tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32,
                        latent as i32, inter as i32, 16.0, true, two_term, use_wmma, true, false, &st,
                    ).unwrap();
                    if use_yp {
                        k.reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                            bufs.y_pairs, fix.descs_dev.as_u64(), d_ti.as_u64(), d_tw.as_u64(),
                            e_cnt as i32, topk as i32, d_z_out.as_u64(), 0, 0, 0, 0, 0, 0,
                            d_nw.as_u64(), 0, &norm_q8.scratch, tc as i32, latent as i32, 1e-6, true, two_term, &st,
                        ).unwrap();
                    } else {
                        k.rmsnorm_q8(d_z_out.as_u64(), d_nw.as_u64(), 0, &norm_q8.scratch, tc as i32, latent as i32, 1e-6, true, two_term, &st).unwrap();
                    }
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us = (ev1.elapsed_ms(&ev0).unwrap() / (iters as f32)) * 1000.0;
                println!("  Tc={tc:3} 2t={two_term:5} {label:12} (act={} sdot={} wt={}): {us:7.1} us/L ({:.2} ms x 28L)", h_cnt[0], h_cnt[1], h_cnt[2], us * 28.0 / 1000.0);
            }
        }
    }

    // Doorbell microbench at T=12, 16
    println!("\n=== Iter-7 moe_fwht_route_topk_doorbell (single-CTA T=12, 16) ===");
    for &t in &[12usize, 16usize] {
        let d_logits = DevBuf::<f32>::alloc_zeroed(t * e_cnt).unwrap();
        let d_bias = DevBuf::<f32>::alloc_zeroed(e_cnt).unwrap();
        let d_zin = DevBuf::<f32>::alloc_zeroed(t * latent).unwrap();
        let d_zr = DevBuf::<f32>::alloc_zeroed(t * latent).unwrap();
        let d_ti = DevBuf::<i32>::alloc(t * topk).unwrap();
        let d_tw = DevBuf::<f32>::alloc(t * topk).unwrap();
        let h_pay = PinnedMappedBuf::<u32>::alloc_mapped(2 * t * topk + t * latent).unwrap();
        let h_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
        for _ in 0..5 {
            k.moe_fwht_route_topk_doorbell(
                d_zin.as_u64(), d_zr.as_u64(), d_logits.as_u64(), d_bias.as_u64(),
                d_ti.as_u64(), d_tw.as_u64(), h_pay.dev_ptr(), h_seq.dev_ptr(),
                t as i32, e_cnt as i32, topk as i32, latent as i32, true, 2.5, 1, &st,
            ).unwrap();
        }
        st.synchronize().unwrap();
        ev0.record(&st).unwrap();
        for i in 0..50u64 {
            k.moe_fwht_route_topk_doorbell(
                d_zin.as_u64(), d_zr.as_u64(), d_logits.as_u64(), d_bias.as_u64(),
                d_ti.as_u64(), d_tw.as_u64(), h_pay.dev_ptr(), h_seq.dev_ptr(),
                t as i32, e_cnt as i32, topk as i32, latent as i32, true, 2.5, i + 10, &st,
            ).unwrap();
        }
        ev1.record(&st).unwrap();
        ev1.synchronize().unwrap();
        let us = (ev1.elapsed_ms(&ev0).unwrap() / 50.0) * 1000.0;
        println!("  T={t:2} single-CTA fwht+route+doorbell: {us:6.1} us/L ({:.2} ms x 28L)", us * 28.0 / 1000.0);
    }
}
