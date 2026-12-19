use gpu_kernels::{
    repack_s8k_bitplane, repack_s8k_bitplane_inplace, s8k_bitplane_region1_bytes,
    suffix_index_bytes, suffix_out_len_ptr, suffix_out_order_ptr, suffix_out_toks_ptr,
    vhead_bitplane_scratch_bytes, vhead_draft_top3_shortlist_scratch_bytes, DevBuf, DevStepCtrl,
    GpuSuffixIndex, HipDevice, HipEvent, HipStream, PinnedMappedBuf, Rdna4Kernels, WeightFmt,
    SUFFIX_INDEX_BYTES,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        lo + u * (hi - lo)
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7e00 | ((mant >> 13) as u16).max(1);
        }
        return sign | 0x7c00;
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7c00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = mant | 0x800000;
        let shift = (14 - exp16) as u32;
        let half = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && (half & 1) != 0);
        return sign | (half + u16::from(round_up));
    }
    let h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0);
    sign | (((exp16 as u16) << 10) + h_mant + u16::from(round_up))
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn zero_step_ctrl() -> DevStepCtrl {
    DevStepCtrl {
        target_pos: 0,
        mtp_pos: 0,
        db_base_seq: 0,
        db_ring_mask: 0,
        db_slot_floats: 0,
        n_keep: 0,
        next_root_tok: 0,
        tree_parents: [-1; 16],
        tree_anc_mask: [0; 16],
        compact_offs: [0; 16],
    }
}

fn make_synthetic_s8k(rows: usize, cols: usize, seed: u64, d_lo: f32, d_hi: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nsb = cols / 256;
    let mut out = vec![0u8; rows * nsb * 262];
    let mut rng = Rng::new(seed);
    for blk in out.chunks_exact_mut(262) {
        let d = f32_to_f16_bits(rng.next_f32(d_lo, d_hi));
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        for g in 0..4 {
            let sc = ((rng.next_u32() % 236) + 20) as u8;
            blk[2 + g] = sc;
        }
        for q in &mut blk[6..262] {
            *q = ((rng.next_u32() % 255) as i32 - 127) as i8 as u8;
        }
    }
    out
}

fn cpu_s8k_dot_row(src: &[u8], row: usize, cols: usize, x: &[f32]) -> f32 {
    let nsb = cols / 256;
    let mut acc = 0.0f32;
    for sb in 0..nsb {
        let off = (row * nsb + sb) * 262;
        let blk = &src[off..off + 262];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut sb_acc = 0.0f32;
        for g in 0..4 {
            let sc = (blk[2 + g] as f32) * (1.0 / 255.0);
            let mut g_acc = 0.0f32;
            for j in 0..64 {
                let k = g * 64 + j;
                g_acc += ((blk[6 + k] as i8) as f32) * x[sb * 256 + k];
            }
            sb_acc += sc * g_acc;
        }
        acc += d * sb_acc;
    }
    acc
}

fn decode_s8k_bitplane_row(bp: &[u8], rows: usize, cols: usize, row: usize) -> (Vec<u16>, Vec<u8>, Vec<i8>) {
    let nsb = cols / 256;
    let r1_bytes = s8k_bitplane_region1_bytes(rows, cols);
    let (plane_hi, plane_lo) = bp.split_at(r1_bytes);
    let n_full = rows / 16;
    let is_full = row < n_full * 16;
    let rem = rows - n_full * 16;
    let rt = row / 16;
    let rl = row % 16;

    let mut d_vec = Vec::with_capacity(nsb);
    let mut sc_vec = Vec::with_capacity(nsb * 4);
    let mut q_vec = vec![0i8; cols];

    for sb in 0..nsb {
        let (d16, sc4) = if is_full {
            let tile = &plane_hi[(rt * nsb + sb) * 2144..(rt * nsb + sb + 1) * 2144];
            let d = u16::from_le_bytes([tile[rl * 2], tile[rl * 2 + 1]]);
            let sc = [
                tile[32 + rl * 4],
                tile[32 + rl * 4 + 1],
                tile[32 + rl * 4 + 2],
                tile[32 + rl * 4 + 3],
            ];
            for g in 0..4 {
                for hi in 0..2 {
                    let lane = hi * 16 + rl;
                    let dst_u_off = 96 + g * 512 + lane * 16;
                    for sub in 0..4 {
                        let k0 = g * 64 + sub * 16 + hi * 8;
                        for m in 0..4 {
                            let packed_hi = tile[dst_u_off + sub * 4 + m];
                            let packed_lo = plane_lo[(row * nsb + sb) * 128 + (k0 >> 1) + m];
                            let u0 = ((packed_hi & 0x0F) << 4) | (packed_lo & 0x0F);
                            let u1 = (packed_hi & 0xF0) | (packed_lo >> 4);
                            q_vec[sb * 256 + k0 + 2 * m] = (u0 as i32 - 128) as i8;
                            q_vec[sb * 256 + k0 + 2 * m + 1] = (u1 as i32 - 128) as i8;
                        }
                    }
                }
            }
            (d, sc)
        } else {
            let tile_stride = rem * 134;
            let base = n_full * nsb * 2144 + sb * tile_stride;
            let tile = &plane_hi[base..base + tile_stride];
            let d = u16::from_le_bytes([tile[rl * 2], tile[rl * 2 + 1]]);
            let sc = [
                tile[rem * 2 + rl * 4],
                tile[rem * 2 + rl * 4 + 1],
                tile[rem * 2 + rl * 4 + 2],
                tile[rem * 2 + rl * 4 + 3],
            ];
            let uh_off = rem * 6 + rl * 128;
            let lo_off = (row * nsb + sb) * 128;
            for j2 in 0..128 {
                let packed_hi = tile[uh_off + j2];
                let packed_lo = plane_lo[lo_off + j2];
                let u0 = ((packed_hi & 0x0F) << 4) | (packed_lo & 0x0F);
                let u1 = (packed_hi & 0xF0) | (packed_lo >> 4);
                q_vec[sb * 256 + 2 * j2] = (u0 as i32 - 128) as i8;
                q_vec[sb * 256 + 2 * j2 + 1] = (u1 as i32 - 128) as i8;
            }
            (d, sc)
        };
        d_vec.push(d16);
        sc_vec.extend_from_slice(&sc4);
    }

    (d_vec, sc_vec, q_vec)
}

fn argmax_from_logits(logits: &[f32]) -> (i32, f32) {
    let mut best_i = 0i32;
    let mut best_v = logits[0];
    for (idx, &v) in logits.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = idx as i32;
        }
    }
    (best_i, best_v)
}

fn top3_from_logits_subset(logits: &[f32], indices: impl Iterator<Item = usize>) -> ([i32; 3], [f32; 3]) {
    let mut bv = [-3.402823e38f32; 3];
    let mut bi = [-1i32; 3];
    for r in indices {
        let v = logits[r];
        let id = r as i32;
        if bi.contains(&id) {
            continue;
        }
        if bi[0] < 0 || v > bv[0] || (v == bv[0] && id < bi[0]) {
            bv[2] = bv[1];
            bi[2] = bi[1];
            bv[1] = bv[0];
            bi[1] = bi[0];
            bv[0] = v;
            bi[0] = id;
        } else if bi[1] < 0 || v > bv[1] || (v == bv[1] && id < bi[1]) {
            bv[2] = bv[1];
            bi[2] = bi[1];
            bv[1] = v;
            bi[1] = id;
        } else if bi[2] < 0 || v > bv[2] || (v == bv[2] && id < bi[2]) {
            bv[2] = v;
            bi[2] = id;
        }
    }
    (bi, bv)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn make_random_x(n: usize, dim: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n * dim).map(|_| rng.next_f32(-scale, scale)).collect()
}

fn make_heavy_tail_x(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut x = vec![0.0f32; n * dim];
    for t in 0..n {
        for j in 0..dim {
            let mut v = rng.next_f32(-0.5, 0.5);
            if rng.next_u32() % 47 == 0 {
                v *= 35.0;
            }
            if j % 64 == 7 {
                v += rng.next_f32(-12.0, 12.0);
            }
            x[t * dim + j] = v;
        }
    }
    x
}

fn make_llm_aligned_x(bp: &[u8], v: usize, dim: usize, n: usize, seed: u64, align: f32) -> Vec<f32> {
    let mut x = make_random_x(n, dim, seed, 0.35);
    let nsb = dim / 256;
    for t in 0..n {
        let target_row = (t * 7919 + 42) % v;
        let (d_bp, sc_bp, q_bp) = decode_s8k_bitplane_row(bp, v, dim, target_row);
        for sb in 0..nsb {
            let d = f16_bits_to_f32(d_bp[sb]);
            for g in 0..4 {
                let sc = d * (sc_bp[sb * 4 + g] as f32) * (1.0 / 255.0);
                for j in 0..64 {
                    let col = sb * 256 + g * 64 + j;
                    x[t * dim + col] += align * sc * (q_bp[col] as f32);
                }
            }
        }
    }
    x
}

fn run_bp_logits_and_argmax(
    k: &Rdna4Kernels,
    st: &HipStream,
    w_bp_bytes: &[u8],
    v: usize,
    dim: usize,
    x_host: &[f32],
    n: usize,
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let d_w_bp = DevBuf::from_slice(w_bp_bytes).unwrap();
    let d_x = DevBuf::from_slice(x_host).unwrap();
    let scratch_bytes = vhead_bitplane_scratch_bytes(n.max(1), v, dim);
    let d_scratch = DevBuf::<u8>::alloc_zeroed(scratch_bytes).unwrap();
    let d_argmax = DevBuf::<i32>::alloc_zeroed(n).unwrap();
    let d_surv_cnt = DevBuf::<i32>::alloc_zeroed(n).unwrap();
    let d_logits = DevBuf::<f32>::alloc_zeroed(n * v).unwrap();

    k.vhead_bitplane_argmax(
        d_w_bp.as_u64(),
        v as i32,
        dim as i32,
        d_x.as_u64(),
        n as i32,
        d_scratch.as_u64(),
        d_argmax.as_u64(),
        d_surv_cnt.as_u64(),
        st,
    )
    .unwrap();
    k.linear_s8k_bitplane_full(
        d_w_bp.as_u64(),
        v as i32,
        dim as i32,
        d_x.as_u64(),
        d_logits.as_u64(),
        n as i32,
        st,
    )
    .unwrap();
    st.synchronize().unwrap();

    let mut argmax = vec![0i32; n];
    let mut surv = vec![0i32; n];
    let mut logits = vec![0.0f32; n * v];
    d_argmax.copy_to_host(&mut argmax).unwrap();
    d_surv_cnt.copy_to_host(&mut surv).unwrap();
    d_logits.copy_to_host(&mut logits).unwrap();
    (argmax, surv, logits)
}

fn check_extrapolated_survivors(label: &str, v: usize, surv: &[i32], fail_on_excess: bool) {
    let max_s = *surv.iter().max().unwrap_or(&0);
    let sum_s: i64 = surv.iter().map(|&s| s as i64).sum();
    let mean_s = (sum_s as f64) / (surv.len().max(1) as f64);
    let extrap_mean = (mean_s / (v as f64)) * 262_144.0;
    let extrap_max = ((max_s as f64) / (v as f64)) * 262_144.0;
    println!(
        "[survivors] {label}: V={v}, surv={surv:?}, mean={mean_s:.1}, max={max_s}, extrapolated@262144 mean={extrap_mean:.1}, max={extrap_max:.1}"
    );
    if fail_on_excess && extrap_max > 4096.0 {
        println!(
            "FLAG: extrapolated survivor count > 4096 at V=262144 for {label}: max={extrap_max:.1}"
        );
    }
}

#[test]
fn test_repack_s8k_bitplane_bijective_and_inplace() {
    for &(rows, cols) in &[
        (1usize, 256usize),
        (7, 512),
        (16, 256),
        (17, 512),
        (33, 3072),
        (64, 3072),
        (1024, 256),
    ] {
        let nsb = cols / 256;
        let expected_len = rows * nsb * 262;
        let src = make_synthetic_s8k(rows, cols, (rows as u64) * 131 + (cols as u64), 0.01, 0.2);

        let mut dst = vec![0u8; expected_len];
        assert!(repack_s8k_bitplane(&src, &mut dst, rows, cols));

        let mut inplace = src.clone();
        assert!(repack_s8k_bitplane_inplace(&mut inplace, rows, cols));
        assert_eq!(
            dst, inplace,
            "inplace must be byte-exact identical to out-of-place for ({rows}, {cols})"
        );

        for r in 0..rows {
            let (d_bp, sc_bp, q_bp) = decode_s8k_bitplane_row(&dst, rows, cols, r);
            for sb in 0..nsb {
                let off = (r * nsb + sb) * 262;
                let orig_d = u16::from_le_bytes([src[off], src[off + 1]]);
                assert_eq!(d_bp[sb], orig_d, "D mismatch row={r} sb={sb}");
                for g in 0..4 {
                    assert_eq!(sc_bp[sb * 4 + g], src[off + 2 + g], "sc mismatch");
                }
                for j in 0..256 {
                    let orig_q = src[off + 6 + j] as i8;
                    assert_eq!(q_bp[sb * 256 + j], orig_q, "q mismatch r={r} sb={sb} j={j}");
                }
            }
        }
    }

    let mut bad = vec![0u8; 262];
    assert!(!repack_s8k_bitplane(&bad, &mut bad.clone(), 0, 256));
    assert!(!repack_s8k_bitplane(&bad, &mut bad.clone(), 1, 128));
    assert!(!repack_s8k_bitplane(&bad, &mut [0u8; 10], 1, 256));
    assert!(!repack_s8k_bitplane_inplace(&mut bad, 2, 256));
}

#[test]
fn test_vhead_bitplane_argmax_and_linear_full_under_48mb() {
    let dev = HipDevice::init(0).expect("GPU 0 must exist");
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();

    // 1. Tail V=275 (not multiple of 16), K=512: compare bit-plane full & argmax vs CPU S8_K & GPU linear_sk
    {
        let (v, dim) = (275usize, 512usize);
        let w_sk = make_synthetic_s8k(v, dim, 1001, 0.01, 0.15);
        let mut w_bp = vec![0u8; w_sk.len()];
        assert!(repack_s8k_bitplane(&w_sk, &mut w_bp, v, dim));

        for &n in &[1usize, 8, 12, 16] {
            let x = make_random_x(n, dim, 500 + n as u64, 1.5);
            let d_w_sk = DevBuf::from_slice(&w_sk).unwrap();
            let d_x = DevBuf::from_slice(&x).unwrap();
            let d_y_sk = DevBuf::<f32>::alloc_zeroed(n * v).unwrap();
            k.linear_sk(
                WeightFmt::S8K,
                d_w_sk.as_u64(),
                v as i32,
                dim as i32,
                d_x.as_u64(),
                None,
                d_y_sk.as_u64(),
                n as i32,
                false,
                false,
                &st,
            )
            .unwrap();
            st.synchronize().unwrap();
            let mut y_sk = vec![0.0f32; n * v];
            d_y_sk.copy_to_host(&mut y_sk).unwrap();
            drop(d_w_sk);
            drop(d_x);
            drop(d_y_sk);

            let (argmax, surv, y_bp) = run_bp_logits_and_argmax(&k, &st, &w_bp, v, dim, &x, n);
            for t in 0..n {
                let row_bp = &y_bp[t * v..(t + 1) * v];
                let row_sk = &y_sk[t * v..(t + 1) * v];
                let cos = cosine_sim(row_bp, row_sk);
                let diff = max_abs_diff(row_bp, row_sk);
                assert!(cos > 0.9999999 && diff < 5e-4, "V=275 N={n} t={t}: cos={cos} diff={diff}");
                let (ref_id, _) = argmax_from_logits(row_bp);
                assert_eq!(argmax[t], ref_id, "argmax mismatch V=275 N={n} t={t}");
                for r in 0..v {
                    let cpu_v = cpu_s8k_dot_row(&w_sk, r, dim, &x[t * dim..(t + 1) * dim]);
                    assert!((row_bp[r] - cpu_v).abs() < 5e-4);
                }
            }
            check_extrapolated_survivors(&format!("tail_rand N={n}"), v, &surv, false);
        }
    }

    // 2. V=12288, K=3072 (~38.6 MB weight): keep single W allocation live at a time (< 42 MB peak!)
    {
        let (v, dim) = (12288usize, 3072usize);
        let nsb = dim / 256;
        let mut w_sk = make_synthetic_s8k(v, dim, 2026, 0.008, 0.08);
        // Inject heavy-tail outlier subblocks on select rows
        for r in [17usize, 513, 4099, 12287] {
            let off = r * nsb * 262;
            w_sk[off..off + 2].copy_from_slice(&f32_to_f16_bits(0.55).to_le_bytes());
            w_sk[off + 2] = 16i8 as u8;
        }
        // Inject adversarial 1e-5 near-ties:
        // Pair A: row 101 vs row 102 (same u_h, l differs by 1 -> ~1e-5 diff when x[0..256]=1.0)
        // Pair B: row 7000 vs row 7001 (cross nibble uq=127->128, u_h 7->8, l 15->0 -> ~1e-5 diff)
        for &(r_base, r_win, uq_lo, uq_hi, big_j) in &[
            (101usize, 102usize, 128u8, 129u8, 1usize),
            (7000, 7001, 127, 128, 10),
        ] {
            for sb in 0..nsb {
                let s0 = (r_base * nsb + sb) * 262;
                let s1 = (r_win * nsb + sb) * 262;
                w_sk.copy_within(s0..s0 + 262, s1);
            }
            let s0 = r_base * nsb * 262;
            let s1 = r_win * nsb * 262;
            let d_tiny = f32_to_f16_bits(0.0005); // subblock 0: d=0.0005, sc=255 -> eff=0.0005
            for s in [s0, s1] {
                w_sk[s..s + 2].copy_from_slice(&d_tiny.to_le_bytes());
                w_sk[s + 2..s + 6].copy_from_slice(&[255u8; 4]);
                w_sk[s + 6..s + 262].fill(0u8);
            }
            w_sk[s0 + 6] = uq_lo ^ 0x80;
            w_sk[s1 + 6] = uq_hi ^ 0x80;
            // Make subblocks 1..nsb give total logit ~6.6 (ULP ~4.8e-7 << 1e-5) while beating random rows (~2.4)
            for sb in 1..nsb {
                let d_big = f32_to_f16_bits(0.02);
                for s in [(r_base * nsb + sb) * 262, (r_win * nsb + sb) * 262] {
                    w_sk[s..s + 2].copy_from_slice(&d_big.to_le_bytes());
                    w_sk[s + 2..s + 6].copy_from_slice(&[255u8; 4]);
                    w_sk[s + 6..s + 262].fill(0u8);
                    for d_j in 0..5 {
                        w_sk[s + 6 + big_j + d_j] = 120i8 as u8;
                    }
                }
            }
        }
        // Exact tie pair: row 50 == row 500 dominating on dim j = sb*256 + 20..25
        for sb in 1..nsb {
            let s0 = (50 * nsb + sb) * 262;
            w_sk[s0..s0 + 2].copy_from_slice(&f32_to_f16_bits(0.02).to_le_bytes());
            w_sk[s0 + 2..s0 + 6].copy_from_slice(&[255u8; 4]);
            w_sk[s0 + 6..s0 + 262].fill(0u8);
            for d_j in 0..5 {
                w_sk[s0 + 6 + 20 + d_j] = 120i8 as u8;
            }
        }
        for sb in 0..nsb {
            let s0 = (50 * nsb + sb) * 262;
            let s1 = (500 * nsb + sb) * 262;
            w_sk.copy_within(s0..s0 + 262, s1);
        }

        // First verify linear_sk parity on M=16 random while d_w_sk is alive, then drop it!
        let x_check = make_random_x(16, dim, 3333, 1.0);
        let y_sk_check = {
            let d_w_sk = DevBuf::from_slice(&w_sk).unwrap();
            let d_x = DevBuf::from_slice(&x_check).unwrap();
            let d_y = DevBuf::<f32>::alloc_zeroed(16 * v).unwrap();
            k.linear_sk(
                WeightFmt::S8K,
                d_w_sk.as_u64(),
                v as i32,
                dim as i32,
                d_x.as_u64(),
                None,
                d_y.as_u64(),
                16,
                false,
                false,
                &st,
            )
            .unwrap();
            st.synchronize().unwrap();
            let mut y = vec![0.0f32; 16 * v];
            d_y.copy_to_host(&mut y).unwrap();
            y
        };

        assert!(repack_s8k_bitplane_inplace(&mut w_sk, v, dim));

        for &n in &[1usize, 8, 12, 16] {
            // 2a. Random vectors
            let x_rand = if n == 16 {
                x_check.clone()
            } else {
                make_random_x(n, dim, 3333 + n as u64, 1.0)
            };
            let (am_r, surv_r, y_bp_r) = run_bp_logits_and_argmax(&k, &st, &w_sk, v, dim, &x_rand, n);
            for t in 0..n {
                let row = &y_bp_r[t * v..(t + 1) * v];
                let (ref_id, _) = argmax_from_logits(row);
                assert_eq!(am_r[t], ref_id, "V=12288 rand N={n} t={t}");
                if n == 16 {
                    let sk_row = &y_sk_check[t * v..(t + 1) * v];
                    assert!(cosine_sim(row, sk_row) > 0.999999);
                    assert!(max_abs_diff(row, sk_row) < 1e-3);
                }
            }
            check_extrapolated_survivors(&format!("V12288_K3072_rand N={n}"), v, &surv_r, true);

            // 2b. Heavy-tail vectors
            let x_ht = make_heavy_tail_x(n, dim, 7777 + n as u64);
            let (am_ht, surv_ht, y_bp_ht) = run_bp_logits_and_argmax(&k, &st, &w_sk, v, dim, &x_ht, n);
            for t in 0..n {
                let (ref_id, _) = argmax_from_logits(&y_bp_ht[t * v..(t + 1) * v]);
                assert_eq!(am_ht[t], ref_id, "V=12288 heavy-tail N={n} t={t}");
            }
            check_extrapolated_survivors(&format!("V12288_K3072_heavy_tail N={n}"), v, &surv_ht, true);

            // 2b-ii. Realistic LLM-aligned hidden states (winner correlation align=0.35 -> ~10-15 sigma gap)
            let x_llm = make_llm_aligned_x(&w_sk, v, dim, n, 8800 + n as u64, 0.35);
            let (am_llm, surv_llm, y_bp_llm) = run_bp_logits_and_argmax(&k, &st, &w_sk, v, dim, &x_llm, n);
            for t in 0..n {
                let (ref_id, _) = argmax_from_logits(&y_bp_llm[t * v..(t + 1) * v]);
                assert_eq!(am_llm[t], ref_id, "V=12288 llm_aligned N={n} t={t}");
            }
            check_extrapolated_survivors(&format!("V12288_K3072_llm_aligned N={n}"), v, &surv_llm, true);

            // 2c. Adversarial near-ties (~1e-5 margin) + exact ties + zero vector
            let mut x_adv = vec![0.0f32; n * dim];
            for t in 0..n {
                let slot = t % 4;
                if slot == 0 {
                    for sb in 1..nsb {
                        for d_j in 0..5 {
                            x_adv[t * dim + sb * 256 + 1 + d_j] = 0.05;
                        }
                    }
                    x_adv[t * dim] = 0.02;
                } else if slot == 1 {
                    for sb in 1..nsb {
                        for d_j in 0..5 {
                            x_adv[t * dim + sb * 256 + 10 + d_j] = 0.05;
                        }
                    }
                    x_adv[t * dim] = 0.02;
                } else if slot == 2 {
                    for sb in 1..nsb {
                        for d_j in 0..5 {
                            x_adv[t * dim + sb * 256 + 20 + d_j] = 0.05;
                        }
                    }
                }
            }
            let (am_adv, surv_adv, y_bp_adv) = run_bp_logits_and_argmax(&k, &st, &w_sk, v, dim, &x_adv, n);
            for t in 0..n {
                let row = &y_bp_adv[t * v..(t + 1) * v];
                let (ref_id, _) = argmax_from_logits(row);
                assert_eq!(am_adv[t], ref_id, "V=12288 adversarial N={n} t={t}");
                match t % 4 {
                    0 => {
                        assert_eq!(am_adv[t], 102);
                        assert!((row[102] - row[101] - 1e-5).abs() < 1e-6);
                    }
                    1 => {
                        assert_eq!(am_adv[t], 7001);
                        assert!((row[7001] - row[7000] - 1e-5).abs() < 1e-6);
                    }
                    2 => assert_eq!(am_adv[t], 50, "exact tie must pick smaller id 50 over 500"),
                    3 => assert_eq!(am_adv[t], 0, "zero vector must break tie to row 0"),
                    _ => unreachable!(),
                }
            }
            check_extrapolated_survivors(&format!("V12288_K3072_adv N={n}"), v, &surv_adv, false);
        }
    }

    // 3. V=65536, K=256 (~17.2 MB weight, ~30 MB total VRAM)
    {
        let (v, dim) = (65536usize, 256usize);
        let mut w_sk = make_synthetic_s8k(v, dim, 9090, 0.01, 0.12);
        // Inject 1e-5 near tie on rows 12345 vs 54321
        let off_a = 12345 * 262;
        let off_b = 54321 * 262;
        w_sk.copy_within(off_a..off_a + 262, off_b);
        w_sk[off_a..off_a + 2].copy_from_slice(&f32_to_f16_bits(0.1).to_le_bytes());
        w_sk[off_b..off_b + 2].copy_from_slice(&f32_to_f16_bits(0.1).to_le_bytes());
        w_sk[off_a + 2..off_a + 6].copy_from_slice(&[255u8; 4]);
        w_sk[off_b + 2..off_b + 6].copy_from_slice(&[255u8; 4]);
        w_sk[off_a + 6] = (127u8) ^ 0x80; // q = -1 (cross-nibble 127 -> 128)
        w_sk[off_b + 6] = (128u8) ^ 0x80; // q = 0
        for j in 1..64 {
            w_sk[off_a + 6 + j] = 0;
            w_sk[off_b + 6 + j] = 0;
        }
        for j in 64..256 {
            w_sk[off_a + 6 + j] = 127i8 as u8;
            w_sk[off_b + 6 + j] = 127i8 as u8;
        }
        assert!(repack_s8k_bitplane_inplace(&mut w_sk, v, dim));

        for &n in &[1usize, 8, 12, 16] {
            let x_rand = make_random_x(n, dim, 4242 + n as u64, 1.2);
            let (am, surv, y_bp) = run_bp_logits_and_argmax(&k, &st, &w_sk, v, dim, &x_rand, n);
            for t in 0..n {
                let (ref_id, _) = argmax_from_logits(&y_bp[t * v..(t + 1) * v]);
                assert_eq!(am[t], ref_id, "V=65536 rand N={n} t={t}");
            }
            check_extrapolated_survivors(&format!("V65536_K256_rand N={n}"), v, &surv, true);

            let mut x_near = vec![0.0f32; n * dim];
            for t in 0..n {
                x_near[t * dim] = 0.0001; // diff = 0.1 * 1.0 * 0.0001 = 1e-5 on base ~12.19 (ULP ~9.5e-7)
                for j in 64..256 {
                    x_near[t * dim + j] = 0.005;
                }
            }
            let (am_n, surv_n, y_n) = run_bp_logits_and_argmax(&k, &st, &w_sk, v, dim, &x_near, n);
            for t in 0..n {
                let (ref_id, _) = argmax_from_logits(&y_n[t * v..(t + 1) * v]);
                assert_eq!(am_n[t], ref_id, "V=65536 near-tie N={n} t={t}");
                assert_eq!(am_n[t], 54321, "near-tie winner must be 54321");
                let rdiff = y_n[t * v + 54321] - y_n[t * v + 12345];
                assert!((rdiff - 1e-5).abs() < 2e-6, "diff was {rdiff}");
            }
            check_extrapolated_survivors(&format!("V65536_K256_neartie N={n}"), v, &surv_n, false);
        }
    }
}

#[test]
fn test_vhead_bitplane_draft_top3_shortlist_and_full_vocab() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();

    // Test across V=4096, K=512 and tail V=275, K=512
    for &(v, dim, shortlist) in &[(4096usize, 512usize, 1024usize), (275, 512, 128)] {
        let mut w_sk = make_synthetic_s8k(v, dim, 8888 + v as u64, 0.01, 0.12);
        // Make top candidates distinct and cleanly separated in shortlist and extra_ids
        let planted_short = [7usize, 63, shortlist - 5];
        let planted_extra = [v - 1, (shortlist + 50).min(v - 2)];
        let d_hi = f32_to_f16_bits(0.45).to_le_bytes();
        for &r in planted_short.iter().chain(planted_extra.iter()) {
            let off = r * (dim / 256) * 262;
            w_sk[off..off + 2].copy_from_slice(&d_hi);
            w_sk[off + 2..off + 6].copy_from_slice(&[24i8 as u8; 4]);
            for q in &mut w_sk[off + 6..off + 262] {
                *q = 90i8 as u8;
            }
        }
        // Row strictly outside shortlist & NOT in extra_ids with huge weight -> must NOT appear in shortlist mode!
        let forbidden = (shortlist + 11).min(v - 3);
        if !planted_extra.contains(&forbidden) {
            let off = forbidden * (dim / 256) * 262;
            w_sk[off..off + 2].copy_from_slice(&f32_to_f16_bits(0.9).to_le_bytes());
            w_sk[off + 2..off + 6].copy_from_slice(&[30i8 as u8; 4]);
            for q in &mut w_sk[off + 6..off + 262] {
                *q = 120i8 as u8;
            }
        }

        assert!(repack_s8k_bitplane_inplace(&mut w_sk, v, dim));
        let d_w_bp = DevBuf::from_slice(&w_sk).unwrap();

        for &ndraft in &[1usize, 8, 12, 16, 19] {
            let mut x = make_random_x(ndraft, dim, 5151 + ndraft as u64, 0.8);
            for t in 0..ndraft {
                for j in 0..64 {
                    x[t * dim + j] = 1.5 + 0.05 * (t as f32);
                }
            }
            let d_x = DevBuf::from_slice(&x).unwrap();
            let d_logits = DevBuf::<f32>::alloc_zeroed(ndraft * v).unwrap();
            k.linear_s8k_bitplane_full(
                d_w_bp.as_u64(),
                v as i32,
                dim as i32,
                d_x.as_u64(),
                d_logits.as_u64(),
                ndraft as i32,
                &st,
            )
            .unwrap();
            let mut full_logits = vec![0.0f32; ndraft * v];
            st.synchronize().unwrap();
            d_logits.copy_to_host(&mut full_logits).unwrap();

            // A. Full-V exact mode (both full_vocab=true and shortlist_rows=0)
            let full_scratch = DevBuf::<u8>::alloc_zeroed(vhead_bitplane_scratch_bytes(ndraft.min(16), v, dim)).unwrap();
            let d_vals = DevBuf::<f32>::alloc_zeroed(ndraft * 3).unwrap();
            let d_ids = DevBuf::<i32>::alloc_zeroed(ndraft * 3).unwrap();

            for &(fv, sl) in &[(true, shortlist), (false, 0usize)] {
                k.vhead_bitplane_draft_top3(
                    d_w_bp.as_u64(),
                    v as i32,
                    dim as i32,
                    sl as i32,
                    0,
                    0,
                    d_x.as_u64(),
                    ndraft as i32,
                    fv,
                    full_scratch.as_u64(),
                    d_vals.as_u64(),
                    d_ids.as_u64(),
                    &st,
                )
                .unwrap();
                st.synchronize().unwrap();
                let mut got_ids = vec![0i32; ndraft * 3];
                let mut got_vals = vec![0.0f32; ndraft * 3];
                d_ids.copy_to_host(&mut got_ids).unwrap();
                d_vals.copy_to_host(&mut got_vals).unwrap();
                for t in 0..ndraft {
                    let (ref_i, ref_v) = top3_from_logits_subset(&full_logits[t * v..(t + 1) * v], 0..v);
                    assert_eq!(&got_ids[t * 3..t * 3 + 3], &ref_i, "full-V top3 IDs mismatch v={v} nd={ndraft} t={t}");
                    for m in 0..3 {
                        assert!((got_vals[t * 3 + m] - ref_v[m]).abs() < 1e-5);
                    }
                }
            }

            // B. Shortlist + extra_ids mode
            let sl_scratch = DevBuf::<u8>::alloc_zeroed(vhead_draft_top3_shortlist_scratch_bytes(ndraft.min(16), dim)).unwrap();
            let extra_i32: Vec<i32> = planted_extra.iter().map(|&r| r as i32).collect();
            let d_extra = DevBuf::from_slice(&extra_i32).unwrap();
            k.vhead_bitplane_draft_top3(
                d_w_bp.as_u64(),
                v as i32,
                dim as i32,
                shortlist as i32,
                d_extra.as_u64(),
                extra_i32.len() as i32,
                d_x.as_u64(),
                ndraft as i32,
                false,
                sl_scratch.as_u64(),
                d_vals.as_u64(),
                d_ids.as_u64(),
                &st,
            )
            .unwrap();
            st.synchronize().unwrap();
            let mut sl_ids = vec![0i32; ndraft * 3];
            let mut sl_vals = vec![0.0f32; ndraft * 3];
            d_ids.copy_to_host(&mut sl_ids).unwrap();
            d_vals.copy_to_host(&mut sl_vals).unwrap();
            for t in 0..ndraft {
                let row_logits = &full_logits[t * v..(t + 1) * v];
                let allowed = (0..shortlist).chain(planted_extra.iter().copied());
                let (ref_i, ref_v) = top3_from_logits_subset(row_logits, allowed);
                assert_eq!(&sl_ids[t * 3..t * 3 + 3], &ref_i, "shortlist top3 IDs mismatch v={v} nd={ndraft} t={t}");
                for m in 0..3 {
                    assert!(!sl_ids.contains(&(forbidden as i32)));
                    assert!((sl_vals[t * 3 + m] - ref_v[m]).abs() < 1e-5);
                }
            }
        }
    }
}

// ---- Exact CPU reference for SuffixIndex + build_hybrid_tree + tree_accept ----
const SFX_BUCKETS: usize = 65536;
const SFX_MASK: usize = SFX_BUCKETS - 1;
const SFX_RING_CAP: usize = 32768;
const SFX_RING_MASK: usize = SFX_RING_CAP - 1;
const SFX_WAYS16: usize = 4;
const SFX_WAYS6: usize = 4;
const SFX_WAYS4: usize = 4;
const SFX_WAYS3: usize = 8;
const SFX_WAYS2: usize = 4;
const SFX_MAX_CTX_SC: usize = 64;

fn sfx_hash6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> usize {
    let mut h = (a as u32).wrapping_mul(0x9E37_79B1);
    h ^= (b as u32)
        .wrapping_mul(0x85EB_CA77)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= (c as u32)
        .wrapping_mul(0xC2B2_AE3D)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= (d as u32)
        .wrapping_mul(0x27D4_EB2F)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= (e as u32)
        .wrapping_mul(0x1656_67B1)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= (f as u32)
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    ((h ^ (h >> 16)) as usize) & SFX_MASK
}

fn sfx_hash4(a: i32, b: i32, c: i32, d: i32) -> usize {
    let mut h = (a as u32).wrapping_mul(0x9E37_79B1);
    h ^= (b as u32)
        .wrapping_mul(0x85EB_CA77)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= (c as u32)
        .wrapping_mul(0xC2B2_AE3D)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= (d as u32)
        .wrapping_mul(0x27D4_EB2F)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    ((h ^ (h >> 16)) as usize) & SFX_MASK
}

fn sfx_hash3(a: i32, b: i32, c: i32) -> usize {
    let mut h = (a as u32).wrapping_mul(0x9E37_79B1);
    h ^= (b as u32)
        .wrapping_mul(0x85EB_CA77)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= (c as u32)
        .wrapping_mul(0xC2B2_AE3D)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    ((h ^ (h >> 16)) as usize) & SFX_MASK
}

fn sfx_hash2(a: i32, b: i32) -> usize {
    let mut h = (a as u32).wrapping_mul(0x9E37_79B1);
    h ^= (b as u32)
        .wrapping_mul(0x85EB_CA77)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    ((h ^ (h >> 16)) as usize) & SFX_MASK
}

fn sfx_hash_ngram(ring: &[i32], end_pos: i32, order: i32) -> usize {
    let mut h = 0x517c_c1b7_2722_0a95u64 ^ ((order as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for i in (0..order).rev() {
        let tk = ring[((end_pos - i) as usize) & SFX_RING_MASK] as u32 as u64;
        h ^= tk
            .wrapping_add(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(h << 6)
            .wrapping_add(h >> 2);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    }
    h ^= h >> 33;
    (h as u32 as usize) & SFX_MASK
}

struct CpuSuffixIndex {
    ring: Vec<i32>,
    ring_len: i32,
    tab16: Vec<i32>,
    tab6: Vec<i32>,
    tab4: Vec<i32>,
    tab3: Vec<i32>,
    tab2: Vec<i32>,
    cnt16: Vec<u32>,
    cnt6: Vec<u32>,
    cnt4: Vec<u32>,
    cnt3: Vec<u32>,
    cnt2: Vec<u32>,
}

impl CpuSuffixIndex {
    fn new() -> Self {
        Self {
            ring: vec![0; SFX_RING_CAP],
            ring_len: 0,
            tab16: vec![-1; SFX_BUCKETS * SFX_WAYS16],
            tab6: vec![-1; SFX_BUCKETS * SFX_WAYS6],
            tab4: vec![-1; SFX_BUCKETS * SFX_WAYS4],
            tab3: vec![-1; SFX_BUCKETS * SFX_WAYS3],
            tab2: vec![-1; SFX_BUCKETS * SFX_WAYS2],
            cnt16: vec![0; SFX_BUCKETS],
            cnt6: vec![0; SFX_BUCKETS],
            cnt4: vec![0; SFX_BUCKETS],
            cnt3: vec![0; SFX_BUCKETS],
            cnt2: vec![0; SFX_BUCKETS],
        }
    }

    fn insert_at(&mut self, pos: i32, min_idx: i32) {
        if pos - 1 >= min_idx {
            let h2 = sfx_hash2(
                self.ring[((pos - 1) as usize) & SFX_RING_MASK],
                self.ring[(pos as usize) & SFX_RING_MASK],
            );
            let c = self.cnt2[h2];
            self.cnt2[h2] = c.wrapping_add(1);
            let slot = (c as usize) & (SFX_WAYS2 - 1);
            self.tab2[h2 * SFX_WAYS2 + slot] = pos;
        }
        if pos - 2 >= min_idx {
            let h3 = sfx_hash3(
                self.ring[((pos - 2) as usize) & SFX_RING_MASK],
                self.ring[((pos - 1) as usize) & SFX_RING_MASK],
                self.ring[(pos as usize) & SFX_RING_MASK],
            );
            let c = self.cnt3[h3];
            self.cnt3[h3] = c.wrapping_add(1);
            let slot = (c as usize) & (SFX_WAYS3 - 1);
            self.tab3[h3 * SFX_WAYS3 + slot] = pos;
        }
        if pos - 3 >= min_idx {
            let h4 = sfx_hash4(
                self.ring[((pos - 3) as usize) & SFX_RING_MASK],
                self.ring[((pos - 2) as usize) & SFX_RING_MASK],
                self.ring[((pos - 1) as usize) & SFX_RING_MASK],
                self.ring[(pos as usize) & SFX_RING_MASK],
            );
            let c = self.cnt4[h4];
            self.cnt4[h4] = c.wrapping_add(1);
            let slot = (c as usize) & (SFX_WAYS4 - 1);
            self.tab4[h4 * SFX_WAYS4 + slot] = pos;
        }
        if pos - 5 >= min_idx {
            let h6 = sfx_hash6(
                self.ring[((pos - 5) as usize) & SFX_RING_MASK],
                self.ring[((pos - 4) as usize) & SFX_RING_MASK],
                self.ring[((pos - 3) as usize) & SFX_RING_MASK],
                self.ring[((pos - 2) as usize) & SFX_RING_MASK],
                self.ring[((pos - 1) as usize) & SFX_RING_MASK],
                self.ring[(pos as usize) & SFX_RING_MASK],
            );
            let c = self.cnt6[h6];
            self.cnt6[h6] = c.wrapping_add(1);
            let slot = (c as usize) & (SFX_WAYS6 - 1);
            self.tab6[h6 * SFX_WAYS6 + slot] = pos;
        }
        if pos - 15 >= min_idx {
            let h16 = sfx_hash_ngram(&self.ring, pos, 16);
            let c = self.cnt16[h16];
            self.cnt16[h16] = c.wrapping_add(1);
            let slot = (c as usize) & (SFX_WAYS16 - 1);
            self.tab16[h16 * SFX_WAYS16 + slot] = pos;
        }
    }

    fn ingest_bulk(&mut self, toks: &[i32]) {
        for chunk in toks.chunks(16384) {
            let prev = self.ring_len;
            for (i, &tk) in chunk.iter().enumerate() {
                self.ring[((prev + i as i32) as usize) & SFX_RING_MASK] = tk;
            }
            let new_len = prev + chunk.len() as i32;
            let min_idx = (new_len - SFX_RING_CAP as i32).max(0);
            let start_p = if prev > 0 { prev - 1 } else { 0 };
            let end_p = new_len - 1;
            for pos in start_p..end_p {
                self.insert_at(pos, min_idx);
            }
            self.ring_len = new_len;
        }
    }

    fn ingest_keep(&mut self, toks: &[i32]) {
        let prev = self.ring_len;
        let new_len = prev + toks.len() as i32;
        for (i, &tk) in toks.iter().enumerate() {
            self.ring[((prev + i as i32) as usize) & SFX_RING_MASK] = tk;
        }
        let min_idx = (new_len - SFX_RING_CAP as i32).max(0);
        let start_p = if prev > 0 { (prev - 1).max(min_idx) } else { 0 };
        let end_p = new_len - 1;
        for pos in start_p..end_p {
            self.insert_at(pos, min_idx);
        }
        self.ring_len = new_len;
    }

    fn query(&self, max_draft: usize) -> (Vec<i32>, i32) {
        let cur_end = self.ring_len - 1;
        let min_valid = (self.ring_len - SFX_RING_CAP as i32).max(0);
        let active_len = self.ring_len - min_valid;
        let mut best_pos = -1i32;
        let mut best_ctx = 0i32;
        let mut best_score = -1i32;

        let score_cand = |p: i32,
                          ord: i32,
                          best_score: &mut i32,
                          best_ctx: &mut i32,
                          best_pos: &mut i32| {
            let mut ctx = ord;
            let max_p_ctx = p - min_valid + 1;
            let max_e_ctx = cur_end - min_valid + 1;
            let lim_ctx = max_p_ctx.min(max_e_ctx).min(SFX_MAX_CTX_SC as i32);
            while ctx < lim_ctx
                && self.ring[((p - ctx) as usize) & SFX_RING_MASK]
                    == self.ring[((cur_end - ctx) as usize) & SFX_RING_MASK]
            {
                ctx += 1;
            }
            let avail = cur_end - p;
            let av_bonus = if avail >= 8 { 16 } else { avail * 2 };
            let rec_bonus = if avail <= 1024 {
                12
            } else if avail <= 4096 {
                8
            } else if avail <= 16384 {
                4
            } else {
                0
            };
            let sc = ctx * 64 + av_bonus + rec_bonus;
            if sc > *best_score || (sc == *best_score && p > *best_pos) {
                *best_score = sc;
                *best_ctx = ctx;
                *best_pos = p;
            }
        };

        if active_len >= 17 {
            let h16 = sfx_hash_ngram(&self.ring, cur_end, 16);
            for w in 0..SFX_WAYS16 {
                let p = self.tab16[h16 * SFX_WAYS16 + w];
                if p - 15 < min_valid || p >= cur_end {
                    continue;
                }
                if (0..16).all(|j| {
                    self.ring[((p - j) as usize) & SFX_RING_MASK]
                        == self.ring[((cur_end - j) as usize) & SFX_RING_MASK]
                }) {
                    score_cand(p, 16, &mut best_score, &mut best_ctx, &mut best_pos);
                }
            }
        }
        if best_ctx < 16 && active_len >= 7 {
            let h6 = sfx_hash6(
                self.ring[((cur_end - 5) as usize) & SFX_RING_MASK],
                self.ring[((cur_end - 4) as usize) & SFX_RING_MASK],
                self.ring[((cur_end - 3) as usize) & SFX_RING_MASK],
                self.ring[((cur_end - 2) as usize) & SFX_RING_MASK],
                self.ring[((cur_end - 1) as usize) & SFX_RING_MASK],
                self.ring[(cur_end as usize) & SFX_RING_MASK],
            );
            for w in 0..SFX_WAYS6 {
                let p = self.tab6[h6 * SFX_WAYS6 + w];
                if p - 5 < min_valid || p >= cur_end {
                    continue;
                }
                if (0..6).all(|j| {
                    self.ring[((p - j) as usize) & SFX_RING_MASK]
                        == self.ring[((cur_end - j) as usize) & SFX_RING_MASK]
                }) {
                    score_cand(p, 6, &mut best_score, &mut best_ctx, &mut best_pos);
                }
            }
        }
        if best_ctx < 6 && active_len >= 5 {
            let a = self.ring[((cur_end - 3) as usize) & SFX_RING_MASK];
            let b = self.ring[((cur_end - 2) as usize) & SFX_RING_MASK];
            let c = self.ring[((cur_end - 1) as usize) & SFX_RING_MASK];
            let d = self.ring[(cur_end as usize) & SFX_RING_MASK];
            let h4 = sfx_hash4(a, b, c, d);
            for w in 0..SFX_WAYS4 {
                let p = self.tab4[h4 * SFX_WAYS4 + w];
                if p - 3 < min_valid || p >= cur_end {
                    continue;
                }
                if self.ring[(p as usize) & SFX_RING_MASK] == d
                    && self.ring[((p - 1) as usize) & SFX_RING_MASK] == c
                    && self.ring[((p - 2) as usize) & SFX_RING_MASK] == b
                    && self.ring[((p - 3) as usize) & SFX_RING_MASK] == a
                {
                    score_cand(p, 4, &mut best_score, &mut best_ctx, &mut best_pos);
                }
            }
        }
        if best_ctx < 4 && active_len >= 4 {
            let a = self.ring[((cur_end - 2) as usize) & SFX_RING_MASK];
            let b = self.ring[((cur_end - 1) as usize) & SFX_RING_MASK];
            let c = self.ring[(cur_end as usize) & SFX_RING_MASK];
            let h3 = sfx_hash3(a, b, c);
            for w in 0..SFX_WAYS3 {
                let p = self.tab3[h3 * SFX_WAYS3 + w];
                if p - 2 < min_valid || p >= cur_end {
                    continue;
                }
                if self.ring[(p as usize) & SFX_RING_MASK] == c
                    && self.ring[((p - 1) as usize) & SFX_RING_MASK] == b
                    && self.ring[((p - 2) as usize) & SFX_RING_MASK] == a
                {
                    score_cand(p, 3, &mut best_score, &mut best_ctx, &mut best_pos);
                }
            }
        }
        if best_pos < 0 && active_len >= 3 {
            let b = self.ring[((cur_end - 1) as usize) & SFX_RING_MASK];
            let c = self.ring[(cur_end as usize) & SFX_RING_MASK];
            let h2 = sfx_hash2(b, c);
            for w in 0..SFX_WAYS2 {
                let p = self.tab2[h2 * SFX_WAYS2 + w];
                if p - 1 < min_valid || p >= cur_end {
                    continue;
                }
                if self.ring[(p as usize) & SFX_RING_MASK] == c
                    && self.ring[((p - 1) as usize) & SFX_RING_MASK] == b
                {
                    let avail = cur_end - p;
                    let good_av = avail >= 4;
                    let best_good = best_pos >= 0 && (cur_end - best_pos) >= 4;
                    if best_pos < 0 || (if good_av != best_good { good_av } else { p > best_pos }) {
                        best_ctx = 2;
                        best_pos = p;
                    }
                }
            }
        }
        if best_pos < 0 || max_draft == 0 {
            return (Vec::new(), 0);
        }
        let lim = max_draft.min(16).min((cur_end - best_pos) as usize);
        let toks = (0..lim)
            .map(|k| self.ring[((best_pos + 1 + k as i32) as usize) & SFX_RING_MASK])
            .collect();
        (toks, best_ctx)
    }
}

fn tree_find_child(tokens: &[i32; 16], parent: &[i8; 16], cnt: usize, p: usize, tok: i32) -> Option<usize> {
    (1..cnt).find(|&s| parent[s] == p as i8 && tokens[s] == tok)
}

fn cpu_build_hybrid_tree(
    n: usize,
    root_tok: i32,
    mtp_ids: &[i32],
    mtp_vals: &[f32],
    k_mtp_in: usize,
    sfx_toks: &[i32],
    sfx_order: i32,
    fork0_cont: Option<[i32; 15]>,
) -> ([i32; 16], [i8; 16], [u16; 16]) {
    let mut tokens = [0i32; 16];
    let mut parent = [-1i8; 16];
    tokens[0] = root_tok;
    let mut cnt = 1usize;

    let suf_l = sfx_toks.len().min(15);
    let suf_ctx = sfx_order.max(0);
    let strong_suf = suf_ctx >= 6 && suf_l >= 3;
    let k_mtp = k_mtp_in.min(15);
    const MAX_GDN_SAVE: usize = 12;

    let mtp_tok = |i: usize, rank: usize| -> i32 { mtp_ids[i * 3 + rank] };
    let mtp_prob0 = |i: usize| -> f32 {
        let v0 = mtp_vals[i * 3];
        let v1 = mtp_vals[i * 3 + 1];
        let v2 = mtp_vals[i * 3 + 2];
        let e1 = if mtp_ids[i * 3 + 1] >= 0 { (v1 - v0).min(0.0).exp() } else { 0.0 };
        let e2 = if mtp_ids[i * 3 + 2] >= 0 { (v2 - v0).min(0.0).exp() } else { 0.0 };
        1.0 / (1.0 + e1 + e2)
    };

    if strong_suf {
        let max_suf = if k_mtp > 0 && n >= 8 {
            if n >= 16 && suf_ctx >= 10 { n - 2 } else { n - 3 }
        } else {
            n - 1
        };
        let take_suf = suf_l.min(max_suf);
        for &tk in &sfx_toks[..take_suf] {
            tokens[cnt] = tk;
            parent[cnt] = (cnt - 1) as i8;
            cnt += 1;
        }
        if cnt < n && k_mtp > 0 {
            let mut cur = 0usize;
            let mut mi = 0usize;
            while mi < k_mtp {
                if let Some(ch) = tree_find_child(&tokens, &parent, cnt, cur, mtp_tok(mi, 0)) {
                    cur = ch;
                    mi += 1;
                } else {
                    break;
                }
            }
            while mi < k_mtp && cnt < n {
                tokens[cnt] = mtp_tok(mi, 0);
                parent[cnt] = cur as i8;
                cur = cnt;
                cnt += 1;
                mi += 1;
            }
        }
    } else if k_mtp > 0 {
        let n_prim = k_mtp.min(n - 1);
        for i in 0..n_prim {
            if cnt >= n {
                break;
            }
            tokens[cnt] = mtp_tok(i, 0);
            parent[cnt] = (cnt - 1) as i8;
            cnt += 1;
        }
        let count_saves = |parent: &[i8; 16], cnt: usize, par_i: isize| -> (usize, bool) {
            let mut cur_saves = 0usize;
            let mut par_counted = false;
            for s in 1..cnt {
                if parent[s] as usize != s - 1 {
                    let seen = (1..s).any(|q| (parent[q] as usize) != q - 1 && parent[q] == parent[s]);
                    if !seen {
                        cur_saves += 1;
                    }
                    if par_i >= 0 && parent[s] == par_i as i8 {
                        par_counted = true;
                    }
                }
            }
            (cur_saves, par_counted)
        };
        let graft_suffix = |tokens: &mut [i32; 16], parent: &mut [i8; 16], cnt: &mut usize, max_add: usize| {
            if suf_l == 0 || max_add == 0 || *cnt >= n {
                return;
            }
            let mut cur = 0usize;
            let mut si = 0usize;
            while si < suf_l {
                if let Some(ch) = tree_find_child(tokens, parent, *cnt, cur, sfx_toks[si]) {
                    cur = ch;
                    si += 1;
                } else {
                    break;
                }
            }
            if si >= suf_l {
                return;
            }
            let (cur_saves, par_counted) = count_saves(parent, *cnt, cur as isize);
            if !par_counted && cur != *cnt - 1 && cur_saves >= MAX_GDN_SAVE {
                return;
            }
            let mut added = 0usize;
            while si < suf_l && added < max_add && *cnt < n {
                tokens[*cnt] = sfx_toks[si];
                parent[*cnt] = cur as i8;
                cur = *cnt;
                *cnt += 1;
                si += 1;
                added += 1;
            }
        };
        let try_add_fork = |tokens: &mut [i32; 16], parent: &mut [i8; 16], cnt: &mut usize, par_i: usize, tok: i32| -> Option<usize> {
            if par_i >= *cnt || *cnt >= n || tok < 0 || tree_find_child(tokens, parent, *cnt, par_i, tok).is_some() {
                return None;
            }
            let (cur_saves, par_counted) = count_saves(parent, *cnt, par_i as isize);
            if par_counted || cur_saves < MAX_GDN_SAVE {
                let slot = *cnt;
                tokens[*cnt] = tok;
                parent[*cnt] = par_i as i8;
                *cnt += 1;
                Some(slot)
            } else {
                None
            }
        };

        if suf_ctx >= 3 && suf_l >= 2 && cnt < n {
            graft_suffix(&mut tokens, &mut parent, &mut cnt, if n >= 10 { 3 } else { 2 });
        }

        let mut fork0: Option<usize> = None;
        let mut deferred_cont0 = false;
        if cnt < n && mtp_tok(0, 1) >= 0 && mtp_prob0(0) < 0.98 && tree_find_child(&tokens, &parent, cnt, 0, mtp_tok(0, 1)).is_none() {
            if let Some(f0) = try_add_fork(&mut tokens, &mut parent, &mut cnt, 0, mtp_tok(0, 1)) {
                fork0 = Some(f0);
                if let Some(fc) = fork0_cont {
                    if fc[0] >= 0 {
                        if n >= 7 || suf_l == 0 || mtp_prob0(0) < 0.85 {
                            if let Some(c0) = try_add_fork(&mut tokens, &mut parent, &mut cnt, f0, fc[0]) {
                                if k_mtp >= 3 && n >= 9 && fc[5] >= 0 {
                                    try_add_fork(&mut tokens, &mut parent, &mut cnt, c0, fc[5]);
                                }
                            }
                        } else {
                            deferred_cont0 = true;
                        }
                    }
                }
            }
        }

        let mut fork1: Option<usize> = None;
        let mut deferred_cont1 = false;
        if n_prim >= 2 && cnt < n && mtp_tok(1, 1) >= 0 && mtp_prob0(1) < 0.98 && tree_find_child(&tokens, &parent, cnt, 1, mtp_tok(1, 1)).is_none() {
            if let Some(f1) = try_add_fork(&mut tokens, &mut parent, &mut cnt, 1, mtp_tok(1, 1)) {
                fork1 = Some(f1);
                if k_mtp >= 3 {
                    if let Some(fc) = fork0_cont {
                        if fc[3] >= 0 {
                            if n >= 9 || suf_l == 0 {
                                if let Some(c1) = try_add_fork(&mut tokens, &mut parent, &mut cnt, f1, fc[3]) {
                                    if k_mtp >= 4 && n >= 11 && fc[8] >= 0 {
                                        try_add_fork(&mut tokens, &mut parent, &mut cnt, c1, fc[8]);
                                    }
                                }
                            } else {
                                deferred_cont1 = true;
                            }
                        }
                    }
                }
            }
        }

        if suf_ctx <= 2 && suf_l >= 2 && cnt < n {
            graft_suffix(&mut tokens, &mut parent, &mut cnt, 2);
        }

        if deferred_cont0 && cnt < n {
            if let (Some(f0), Some(fc)) = (fork0, fork0_cont) {
                if let Some(c0) = try_add_fork(&mut tokens, &mut parent, &mut cnt, f0, fc[0]) {
                    if k_mtp >= 3 && n >= 9 && fc[5] >= 0 {
                        try_add_fork(&mut tokens, &mut parent, &mut cnt, c0, fc[5]);
                    }
                }
            }
        }
        if deferred_cont1 && cnt < n {
            if let (Some(f1), Some(fc)) = (fork1, fork0_cont) {
                if let Some(c1) = try_add_fork(&mut tokens, &mut parent, &mut cnt, f1, fc[3]) {
                    if k_mtp >= 4 && n >= 11 && fc[8] >= 0 {
                        try_add_fork(&mut tokens, &mut parent, &mut cnt, c1, fc[8]);
                    }
                }
            }
        }
        if let Some(fork0_r2) = try_add_fork(&mut tokens, &mut parent, &mut cnt, 0, mtp_tok(0, 2)) {
            if n >= 10 {
                if let Some(fc) = fork0_cont {
                    if cnt < n && fc[2] >= 0 {
                        try_add_fork(&mut tokens, &mut parent, &mut cnt, fork0_r2, fc[2]);
                    }
                }
            }
        }
        if n_prim >= 3 {
            if let Some(fork2) = try_add_fork(&mut tokens, &mut parent, &mut cnt, 2, mtp_tok(2, 1)) {
                if k_mtp >= 4 {
                    if let Some(fc) = fork0_cont {
                        if cnt < n && fc[6] >= 0 {
                            try_add_fork(&mut tokens, &mut parent, &mut cnt, fork2, fc[6]);
                        }
                    }
                }
            }
        }
        if let (Some(f0), Some(fc)) = (fork0, fork0_cont) {
            if cnt < n && fc[1] >= 0 {
                try_add_fork(&mut tokens, &mut parent, &mut cnt, f0, fc[1]);
            }
        }
        if n_prim >= 2 {
            try_add_fork(&mut tokens, &mut parent, &mut cnt, 1, mtp_tok(1, 2));
        }

        for i in 0..n_prim {
            if cnt >= n {
                break;
            }
            try_add_fork(&mut tokens, &mut parent, &mut cnt, i, mtp_tok(i, 1));
        }
        for i in 0..n_prim {
            if cnt >= n {
                break;
            }
            try_add_fork(&mut tokens, &mut parent, &mut cnt, i, mtp_tok(i, 2));
        }
        if suf_l > 0 && suf_ctx >= 2 && cnt < n {
            graft_suffix(&mut tokens, &mut parent, &mut cnt, 1);
        }
    } else if suf_l > 0 {
        let take_suf = suf_l.min(n - 1);
        for &tk in &sfx_toks[..take_suf] {
            tokens[cnt] = tk;
            parent[cnt] = (cnt - 1) as i8;
            cnt += 1;
        }
    }

    while cnt < n {
        tokens[cnt] = tokens[cnt - 1];
        parent[cnt] = (cnt - 1) as i8;
        cnt += 1;
    }

    let mut anc_masks = [0u16; 16];
    for s in 0..n {
        let mut m = 1u16 << s;
        let p = parent[s];
        if p >= 0 && (p as usize) < s {
            m |= anc_masks[p as usize];
        }
        anc_masks[s] = m;
    }
    (tokens, parent, anc_masks)
}

fn cpu_tree_accept(
    tokens: &[i32; 16],
    parent: &[i8; 16],
    target_argmax: &[i32],
    n: usize,
) -> (usize, Vec<u8>, Vec<i32>, i32) {
    let mut best_len = [1i32; 16];
    let mut best_next = [-1i32; 16];
    for u in (0..n).rev() {
        let want = target_argmax[u];
        let mut bl = 1;
        let mut bn = -1i32;
        for v in (u + 1)..n {
            if parent[v] == u as i8 && tokens[v] == want && 1 + best_len[v] > bl {
                bl = 1 + best_len[v];
                bn = v as i32;
            }
        }
        best_len[u] = bl;
        best_next[u] = bn;
    }
    let mut cur = 0i32;
    let mut offs = Vec::new();
    let mut accepted = Vec::new();
    while cur >= 0 && accepted.len() < n {
        offs.push(cur as u8);
        accepted.push(target_argmax[cur as usize]);
        cur = best_next[cur as usize];
    }
    let last_tok = *accepted.last().unwrap();
    (accepted.len(), offs, accepted, last_tok)
}

#[test]
fn test_suffix_index_and_rolling_wraparound() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();

    assert_eq!(suffix_index_bytes(), SUFFIX_INDEX_BYTES);
    assert_eq!(SUFFIX_INDEX_BYTES, 8_520_192);

    let sfx = GpuSuffixIndex::alloc(&k, &st).unwrap();
    let mut cpu = CpuSuffixIndex::new();
    let d_out_toks = DevBuf::<i32>::alloc_zeroed(16).unwrap();
    let d_out_len = DevBuf::<i32>::alloc_zeroed(1).unwrap();
    let d_out_ord = DevBuf::<i32>::alloc_zeroed(1).unwrap();

    // Build synthetic sequence exercising 2-gram, 3-gram, 6-gram, 16-gram + recency tie-breaks
    let mut toks = Vec::new();
    for i in 0..400 {
        toks.push(1000 + (i % 97));
    }
    // 6-gram at pos ~400..406 and repeated later at end
    let g6 = [10, 20, 30, 40, 50, 60];
    let c6_a = [701, 702, 703, 704];
    toks.extend_from_slice(&g6);
    toks.extend_from_slice(&c6_a);
    for i in 0..100 {
        toks.push(2000 + i);
    }
    // 16-gram pattern + continuation
    let g16: Vec<i32> = (5000..5016).collect();
    let c16 = [9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008];
    toks.extend_from_slice(&g16);
    toks.extend_from_slice(&c16);
    for i in 0..40 {
        toks.push(3000 + i);
    }
    toks.extend_from_slice(&g16);

    cpu.ingest_bulk(&toks);
    let d_toks = DevBuf::from_slice(&toks).unwrap();
    sfx.ingest_tokens(&k, d_toks.as_u64(), 0, toks.len() as i32, &st).unwrap();
    sfx.query(&k, 15, d_out_toks.as_u64(), d_out_len.as_u64(), d_out_ord.as_u64(), &st)
        .unwrap();
    st.synchronize().unwrap();

    let (cpu_toks, cpu_ctx) = cpu.query(15);
    let mut got_len = [0i32; 1];
    let mut got_ord = [0i32; 1];
    let mut got_toks = [0i32; 16];
    d_out_len.copy_to_host(&mut got_len).unwrap();
    d_out_ord.copy_to_host(&mut got_ord).unwrap();
    d_out_toks.copy_to_host(&mut got_toks).unwrap();
    assert_eq!(got_len[0] as usize, cpu_toks.len());
    assert_eq!(got_ord[0], cpu_ctx);
    assert_eq!(&got_toks[..cpu_toks.len()], &cpu_toks[..]);

    // Check internal sfx output pointers directly
    let mut int_len = [0i32; 1];
    let mut int_ord = [0i32; 1];
    let mut int_toks = [0i32; 16];
    dev.memcpy_d2h_async(int_len.as_mut_ptr() as *mut u8, sfx.out_len_ptr(), 4, &st).unwrap();
    dev.memcpy_d2h_async(int_ord.as_mut_ptr() as *mut u8, sfx.out_order_ptr(), 4, &st).unwrap();
    dev.memcpy_d2h_async(int_toks.as_mut_ptr() as *mut u8, sfx.out_toks_ptr(), 64, &st).unwrap();
    st.synchronize().unwrap();
    assert_eq!(int_len[0], got_len[0]);
    assert_eq!(int_ord[0], got_ord[0]);
    assert_eq!(int_toks[..cpu_toks.len()], got_toks[..cpu_toks.len()]);

    // Also verify suffix_out_*_ptr helper consistency
    assert_eq!(sfx.out_len_ptr(), suffix_out_len_ptr(sfx.as_u64()));
    assert_eq!(sfx.out_order_ptr(), suffix_out_order_ptr(sfx.as_u64()));
    assert_eq!(sfx.out_toks_ptr(), suffix_out_toks_ptr(sfx.as_u64()));

    // Dynamic d_keep ingest matching g6
    let step_toks = [8888, 10, 20, 30, 40, 50, 60, 9999];
    let keep = 7i32; // excludes 9999!
    let d_step = DevBuf::from_slice(&step_toks).unwrap();
    let d_keep = DevBuf::from_slice(&[keep]).unwrap();
    cpu.ingest_keep(&step_toks[..keep as usize]);
    sfx.ingest_tokens(&k, d_step.as_u64(), d_keep.as_u64(), step_toks.len() as i32, &st)
        .unwrap();
    sfx.query(&k, 15, d_out_toks.as_u64(), d_out_len.as_u64(), d_out_ord.as_u64(), &st)
        .unwrap();
    st.synchronize().unwrap();
    d_out_len.copy_to_host(&mut got_len).unwrap();
    d_out_ord.copy_to_host(&mut got_ord).unwrap();
    d_out_toks.copy_to_host(&mut got_toks).unwrap();
    let (cpu_toks2, cpu_ctx2) = cpu.query(15);
    assert_eq!(got_len[0] as usize, cpu_toks2.len());
    assert_eq!(got_ord[0], cpu_ctx2);
    assert_eq!(&got_toks[..cpu_toks2.len()], &cpu_toks2[..]);
    assert_eq!(&got_toks[..4], &c6_a);

    // Ring wraparound (> 32768 tokens): old g16 from early prefix falls below min_valid, fresh 2-gram hits!
    let mut wrap = Vec::with_capacity(34000);
    for i in 0..33994 {
        wrap.push(100_000 + (i % 199));
    }
    wrap.extend_from_slice(&g16[..3]);
    let d_wrap = DevBuf::from_slice(&wrap).unwrap();
    cpu.ingest_bulk(&wrap);
    sfx.ingest_tokens(&k, d_wrap.as_u64(), 0, wrap.len() as i32, &st).unwrap();
    sfx.query(&k, 12, d_out_toks.as_u64(), d_out_len.as_u64(), d_out_ord.as_u64(), &st)
        .unwrap();
    st.synchronize().unwrap();
    let (cpu_toks3, cpu_ctx3) = cpu.query(12);
    d_out_len.copy_to_host(&mut got_len).unwrap();
    d_out_ord.copy_to_host(&mut got_ord).unwrap();
    d_out_toks.copy_to_host(&mut got_toks).unwrap();
    assert_eq!(got_len[0] as usize, cpu_toks3.len());
    assert_eq!(got_ord[0], cpu_ctx3);
    assert_eq!(&got_toks[..cpu_toks3.len()], &cpu_toks3[..]);

    // 4-gram lookup test after reset + dynamic ingest_keep
    sfx.reset(&k, &st).unwrap();
    cpu = CpuSuffixIndex::new();
    let g4_seq = [41, 42, 43, 44, 45, 46, 47, 48, 90, 91, 41, 42, 43, 44];
    cpu.ingest_keep(&g4_seq);
    let d_g4 = DevBuf::from_slice(&g4_seq).unwrap();
    sfx.ingest_tokens(&k, d_g4.as_u64(), 0, g4_seq.len() as i32, &st).unwrap();
    sfx.query(&k, 8, d_out_toks.as_u64(), d_out_len.as_u64(), d_out_ord.as_u64(), &st)
        .unwrap();
    st.synchronize().unwrap();
    let (cpu_toks4, cpu_ctx4) = cpu.query(8);
    d_out_len.copy_to_host(&mut got_len).unwrap();
    d_out_ord.copy_to_host(&mut got_ord).unwrap();
    d_out_toks.copy_to_host(&mut got_toks).unwrap();
    assert_eq!(cpu_ctx4, 4);
    assert_eq!(got_ord[0], 4);
    assert_eq!(got_len[0] as usize, cpu_toks4.len());
    assert_eq!(&got_toks[..4], &[45, 46, 47, 48]);

    // Reset clears ring & outputs zero
    sfx.reset(&k, &st).unwrap();
    sfx.query(&k, 12, d_out_toks.as_u64(), d_out_len.as_u64(), d_out_ord.as_u64(), &st)
        .unwrap();
    st.synchronize().unwrap();
    d_out_len.copy_to_host(&mut got_len).unwrap();
    assert_eq!(got_len[0], 0);
}

#[test]
fn test_build_hybrid_tree_and_tree_accept_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();

    for &n in &[8usize, 12, 16] {
        // Test scenarios:
        // 0: weak suffix (order=2), confident+uncertain MTP + fork0_cont
        // 1: strong suffix (order=6, len=10) + MTP extension
        // 2: empty suffix + MTP only (padding if K_mtp < N-1)
        // 3: empty MTP (K_mtp=0) + suffix only
        let cases: Vec<(i32, Vec<i32>, Vec<f32>, usize, Vec<i32>, i32, Option<[i32; 15]>, bool)> = vec![
            (
                42,
                vec![
                    100, 101, 102, // pos 0 (low confidence: v0 ~ v1 -> best fork)
                    200, 201, 202,
                    300, 301, 302,
                    400, 401, 402,
                    500, 501, 502,
                    600, 601, 602,
                ],
                vec![
                    1.0, 0.9, 0.1,
                    5.0, 1.0, 0.0,
                    2.0, 1.8, 0.0,
                    4.0, 2.0, 1.0,
                    3.0, 2.5, 0.5,
                    6.0, 0.5, 0.1,
                ],
                6,
                vec![800, 801, 802, 803],
                2,
                Some([910, 911, 912, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
                true,
            ),
            (
                77,
                vec![11, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42, 43],
                vec![4.0, 1.0, 0.0, 4.0, 1.0, 0.0, 4.0, 1.0, 0.0, 4.0, 1.0, 0.0],
                4,
                vec![11, 21, 702, 703, 704, 705, 706, 707, 708, 709],
                6,
                None,
                false, // read root_tok from ctrl.next_root_tok!
            ),
            (
                55,
                vec![10, 11, 12, 20, 21, 22],
                vec![2.0, 1.5, 0.0, 3.0, 2.0, 0.0],
                2,
                vec![],
                0,
                None,
                true,
            ),
            (
                99,
                vec![0; 6],
                vec![0.0; 6],
                0,
                vec![111, 112, 113, 114, 115],
                3,
                None,
                true,
            ),
            // 4: strong suffix 3/6 & 6/3 & 4/4 thresholds
            (
                88,
                vec![10, 11, 12, 20, 21, 22, 30, 31, 32],
                vec![3.0, 1.0, 0.1, 3.0, 1.0, 0.1, 3.0, 1.0, 0.1],
                3,
                vec![10, 701, 702],
                6,
                None,
                true,
            ),
            (
                89,
                vec![10, 11, 12, 20, 21, 22, 30, 31, 32],
                vec![3.0, 1.0, 0.1, 3.0, 1.0, 0.1, 3.0, 1.0, 0.1],
                3,
                vec![701, 702, 703, 704],
                4,
                None,
                true,
            ),
            (
                90,
                vec![10, 11, 12, 20, 21, 22, 30, 31, 32],
                vec![3.0, 1.0, 0.1, 3.0, 1.0, 0.1, 3.0, 1.0, 0.1],
                3,
                vec![701, 702, 703, 704, 705, 706],
                3,
                None,
                true,
            ),
            // 7: weak suffix (order=1, len=4) -> forks go BEFORE 1 suffix token
            (
                91,
                vec![100, 101, 102, 200, 201, 202, 300, 301, 302],
                vec![1.0, 0.95, 0.0, 2.0, 1.9, 0.0, 5.0, 0.5, 0.0],
                3,
                vec![800, 801, 802, 803],
                1,
                Some([910, 911, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
                true,
            ),
        ];

        for (case_idx, (root_tok, mtp_ids, mtp_vals, k_mtp, sfx_toks, sfx_ord, fork0, use_d_root)) in cases.iter().enumerate() {
            let (ref_toks, ref_par, ref_anc) = cpu_build_hybrid_tree(
                n,
                *root_tok,
                mtp_ids,
                mtp_vals,
                *k_mtp,
                sfx_toks,
                *sfx_ord,
                *fork0,
            );

            let mut ctrl_init = zero_step_ctrl();
            ctrl_init.next_root_tok = *root_tok;
            let d_ctrl = DevBuf::from_slice(&[ctrl_init]).unwrap();
            let d_root = DevBuf::from_slice(&[*root_tok]).unwrap();
            let d_mtp_ids = DevBuf::from_slice(mtp_ids).unwrap();
            let d_mtp_vals = DevBuf::from_slice(mtp_vals).unwrap();
            let d_sfx_toks = if sfx_toks.is_empty() {
                None
            } else {
                Some(DevBuf::from_slice(sfx_toks).unwrap())
            };
            let d_sfx_len = DevBuf::from_slice(&[sfx_toks.len() as i32]).unwrap();
            let d_sfx_ord = DevBuf::from_slice(&[*sfx_ord]).unwrap();
            let d_fork0 = fork0.map(|c| DevBuf::from_slice(&c).unwrap());
            let d_verify = DevBuf::<i32>::alloc_zeroed(16).unwrap();

            k.build_hybrid_tree(
                n as i32,
                if *use_d_root { d_root.as_u64() } else { 0 },
                d_mtp_ids.as_u64(),
                d_mtp_vals.as_u64(),
                *k_mtp as i32,
                d_sfx_toks.as_ref().map_or(0, |b| b.as_u64()),
                d_sfx_len.as_u64(),
                d_sfx_ord.as_u64(),
                d_fork0.as_ref().map_or(0, |b| b.as_u64()),
                d_verify.as_u64(),
                d_ctrl.as_u64(),
                &st,
            )
            .unwrap();
            st.synchronize().unwrap();

            let mut got_toks = [0i32; 16];
            let mut got_ctrl = [zero_step_ctrl()];
            d_verify.copy_to_host(&mut got_toks).unwrap();
            d_ctrl.copy_to_host(&mut got_ctrl).unwrap();
            assert_eq!(&got_toks[..n], &ref_toks[..n], "N={n} case={case_idx} verify_tok_ids");
            assert_eq!(&got_ctrl[0].tree_parents[..n], &ref_par[..n], "N={n} case={case_idx} parents");
            assert_eq!(&got_ctrl[0].tree_anc_mask[..n], &ref_anc[..n], "N={n} case={case_idx} anc_mask");

            // Test tree_accept across multiple argmax patterns:
            // a) full reject (only slot 0 kept)
            // b) fork0 branch if fork0 present (accept along deeper branch!)
            // c) greedy longest chain along non-adjacent path / tie breaking
            let mut patterns: Vec<Vec<i32>> = Vec::new();
            patterns.push(vec![-999; n]); // full reject -> n_keep = 1
            let mut full_primary = vec![9999; n];
            for s in 1..n {
                let p = ref_par[s] as usize;
                full_primary[p] = ref_toks[s];
            }
            patterns.push(full_primary);
            if *use_d_root && case_idx == 0 {
                // Force fork0 branch (slot 0 -> alt_tok at slot p=0 -> fork0_cont)
                let mut fork_argmax = vec![-1; n];
                for s in 1..n {
                    if ref_par[s] == 0 && ref_toks[s] == 101 {
                        fork_argmax[0] = 101;
                        // Follow fork slot children too
                        for s2 in (s + 1)..n {
                            if ref_par[s2] == s as i8 {
                                fork_argmax[s] = ref_toks[s2];
                                for s3 in (s2 + 1)..n {
                                    if ref_par[s3] == s2 as i8 {
                                        fork_argmax[s2] = ref_toks[s3];
                                    }
                                }
                            }
                        }
                    }
                }
                fork_argmax[n - 1] = 12345;
                patterns.push(fork_argmax);
            }

            let h_step_out = PinnedMappedBuf::<i32>::alloc_mapped(16).unwrap();
            let d_accepted = DevBuf::<i32>::alloc_zeroed(16).unwrap();
            for argmax in patterns {
                let d_am = DevBuf::from_slice(&argmax).unwrap();
                k.tree_accept(
                    d_verify.as_u64(),
                    d_am.as_u64(),
                    n as i32,
                    d_ctrl.as_u64(),
                    h_step_out.dev_ptr(),
                    d_accepted.as_u64(),
                    &st,
                )
                .unwrap();
                st.synchronize().unwrap();

                let (ref_keep, ref_offs, ref_acc, ref_next) =
                    cpu_tree_accept(&ref_toks, &ref_par, &argmax, n);
                let mut got_c = [zero_step_ctrl()];
                let mut got_acc = [0i32; 16];
                d_ctrl.copy_to_host(&mut got_c).unwrap();
                d_accepted.copy_to_host(&mut got_acc).unwrap();
                assert_eq!(got_c[0].n_keep as usize, ref_keep, "n_keep N={n}");
                assert_eq!(got_c[0].next_root_tok, ref_next, "next_root_tok N={n}");
                assert_eq!(&got_c[0].compact_offs[..ref_keep], &ref_offs[..], "compact_offs N={n}");
                assert_eq!(&h_step_out.as_slice()[..ref_keep], &ref_acc[..], "h_step_out N={n}");
                assert_eq!(&got_acc[..ref_keep], &ref_acc[..], "d_accepted N={n}");
            }
        }

        // Duplicate-child DP tie-break test: root(0) has two children 1 & 2 with SAME token 500;
        // child 2 has deeper valid continuation 3 (tok 600), child 1 is dead end!
        // Exact DP must pick path 0 -> 2 -> 3 (`n_keep = 3`), NOT greedy first-child 1 (`n_keep = 2`).
        let mut dp_ctrl = zero_step_ctrl();
        dp_ctrl.tree_parents[1] = 0;
        dp_ctrl.tree_parents[2] = 0;
        dp_ctrl.tree_parents[3] = 2;
        let mut dp_toks = [0i32; 16];
        dp_toks[0] = 10;
        dp_toks[1] = 500;
        dp_toks[2] = 500;
        dp_toks[3] = 600;
        let mut dp_argmax = [-1i32; 16];
        dp_argmax[0] = 500;
        dp_argmax[2] = 600;
        dp_argmax[3] = 700;
        let d_ctrl = DevBuf::from_slice(&[dp_ctrl]).unwrap();
        let d_toks = DevBuf::from_slice(&dp_toks).unwrap();
        let d_am = DevBuf::from_slice(&dp_argmax[..n]).unwrap();
        let h_out = PinnedMappedBuf::<i32>::alloc_mapped(16).unwrap();
        k.tree_accept(d_toks.as_u64(), d_am.as_u64(), n as i32, d_ctrl.as_u64(), h_out.dev_ptr(), 0, &st)
            .unwrap();
        st.synchronize().unwrap();
        let mut out_ctrl = [zero_step_ctrl()];
        d_ctrl.copy_to_host(&mut out_ctrl).unwrap();
        assert_eq!(out_ctrl[0].n_keep, 3);
        assert_eq!(&out_ctrl[0].compact_offs[..3], &[0u8, 2u8, 3u8]);
        assert_eq!(&h_out.as_slice()[..3], &[500, 600, 700]);
        assert_eq!(out_ctrl[0].next_root_tok, 700);
    }
}

#[test]
#[ignore]
fn bench_vhead_bitplane_and_sfx_tree_under_48mb() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let ev0 = HipEvent::new().unwrap();
    let ev1 = HipEvent::new().unwrap();
    let warmup = 15;
    let iters = 50;

    // 1. V=12288, K=3072 (~38.6 MB) — drop before V=65536 allocation
    {
        let (v, dim) = (12288usize, 3072usize);
        let mut w_bp = make_synthetic_s8k(v, dim, 4040, 0.01, 0.08);
        assert!(repack_s8k_bitplane_inplace(&mut w_bp, v, dim));
        let d_w = DevBuf::from_slice(&w_bp).unwrap();
        let scratch_bytes = vhead_bitplane_scratch_bytes(16, v, dim);
        let d_scratch = DevBuf::<u8>::alloc_zeroed(scratch_bytes).unwrap();
        let d_argmax = DevBuf::<i32>::alloc_zeroed(16).unwrap();
        let d_surv = DevBuf::<i32>::alloc_zeroed(16).unwrap();
        let d_vals = DevBuf::<f32>::alloc_zeroed(16 * 3).unwrap();
        let d_ids = DevBuf::<i32>::alloc_zeroed(16 * 3).unwrap();
        let d_y = DevBuf::<f32>::alloc_zeroed(16 * v).unwrap();

        for &n in &[1usize, 8, 12, 16] {
            for (x_kind, x_vec) in &[
                ("rand", make_random_x(n, dim, 100 + n as u64, 1.0)),
                ("llm_aligned", make_llm_aligned_x(&w_bp, v, dim, n, 8800 + n as u64, 0.35)),
            ] {
                let d_x = DevBuf::from_slice(x_vec).unwrap();
                for _ in 0..warmup {
                    k.vhead_bitplane_argmax(
                        d_w.as_u64(), v as i32, dim as i32, d_x.as_u64(), n as i32,
                        d_scratch.as_u64(), d_argmax.as_u64(), d_surv.as_u64(), &st,
                    ).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..iters {
                    k.vhead_bitplane_argmax(
                        d_w.as_u64(), v as i32, dim as i32, d_x.as_u64(), n as i32,
                        d_scratch.as_u64(), d_argmax.as_u64(), d_surv.as_u64(), &st,
                    ).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us_argmax = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / (iters as f32);
                let mut h_surv = vec![0i32; n];
                d_surv.copy_to_host(&mut h_surv).unwrap();
                check_extrapolated_survivors(&format!("bench V=12288 K=3072 {x_kind} N={n}"), v, &h_surv, false);

                for _ in 0..warmup {
                    k.linear_s8k_bitplane_full(d_w.as_u64(), v as i32, dim as i32, d_x.as_u64(), d_y.as_u64(), n as i32, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..iters {
                    k.linear_s8k_bitplane_full(d_w.as_u64(), v as i32, dim as i32, d_x.as_u64(), d_y.as_u64(), n as i32, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us_full = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / (iters as f32);
                println!(
                    "[bench] V={v} K={dim} ({x_kind}) N={n}: argmax={us_argmax:.1} us, full_linear={us_full:.1} us"
                );
            }
        }

        // draft_top3 shortlist + full-V
        let d_x15 = DevBuf::from_slice(&make_random_x(15, dim, 515, 1.0)).unwrap();
        let d_x15_llm = DevBuf::from_slice(&make_llm_aligned_x(&w_bp, v, dim, 15, 8815, 0.35)).unwrap();
        let d_extra = DevBuf::from_slice(&(0..16).map(|i| 5000 + i * 17).collect::<Vec<i32>>()).unwrap();
        let sl_scratch = DevBuf::<u8>::alloc_zeroed(vhead_draft_top3_shortlist_scratch_bytes(15, dim)).unwrap();
        for &(label, fv, sl, scr_ptr, x_ptr) in &[
            ("shortlist_4096", false, 4096i32, sl_scratch.as_u64(), d_x15.as_u64()),
            ("full_vocab_rand", true, 0i32, d_scratch.as_u64(), d_x15.as_u64()),
            ("full_vocab_llm", true, 0i32, d_scratch.as_u64(), d_x15_llm.as_u64()),
        ] {
            for &nd in &[3usize, 15] {
                for _ in 0..warmup {
                    k.vhead_bitplane_draft_top3(
                        d_w.as_u64(), v as i32, dim as i32, sl, d_extra.as_u64(), 16,
                        x_ptr, nd as i32, fv, scr_ptr, d_vals.as_u64(), d_ids.as_u64(), &st,
                    ).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..iters {
                    k.vhead_bitplane_draft_top3(
                        d_w.as_u64(), v as i32, dim as i32, sl, d_extra.as_u64(), 16,
                        x_ptr, nd as i32, fv, scr_ptr, d_vals.as_u64(), d_ids.as_u64(), &st,
                    ).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / (iters as f32);
                println!("[bench] V={v} K={dim} draft_top3 {label} nd={nd}: {us:.1} us");
            }
        }
    }

    // 2. V=65536, K=256 (~17.2 MB)
    {
        let (v, dim) = (65536usize, 256usize);
        let mut w_bp = make_synthetic_s8k(v, dim, 6060, 0.01, 0.12);
        assert!(repack_s8k_bitplane_inplace(&mut w_bp, v, dim));
        let d_w = DevBuf::from_slice(&w_bp).unwrap();
        let d_scratch = DevBuf::<u8>::alloc_zeroed(vhead_bitplane_scratch_bytes(16, v, dim)).unwrap();
        let d_argmax = DevBuf::<i32>::alloc_zeroed(16).unwrap();
        let d_surv = DevBuf::<i32>::alloc_zeroed(16).unwrap();

        for &n in &[1usize, 8, 12, 16] {
            let d_x = DevBuf::from_slice(&make_random_x(n, dim, 700 + n as u64, 1.0)).unwrap();
            for _ in 0..warmup {
                k.vhead_bitplane_argmax(
                    d_w.as_u64(), v as i32, dim as i32, d_x.as_u64(), n as i32,
                    d_scratch.as_u64(), d_argmax.as_u64(), d_surv.as_u64(), &st,
                ).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..iters {
                k.vhead_bitplane_argmax(
                    d_w.as_u64(), v as i32, dim as i32, d_x.as_u64(), n as i32,
                    d_scratch.as_u64(), d_argmax.as_u64(), d_surv.as_u64(), &st,
                ).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / (iters as f32);
            let mut h_surv = vec![0i32; n];
            d_surv.copy_to_host(&mut h_surv).unwrap();
            check_extrapolated_survivors(&format!("bench V=65536 K=256 argmax N={n}"), v, &h_surv, false);
            println!("[bench] V={v} K={dim} argmax N={n}: {us:.1} us");
        }
    }

    // 3. SuffixIndex + build_hybrid_tree + tree_accept microbench
    {
        let sfx = GpuSuffixIndex::alloc(&k, &st).unwrap();
        let prompt: Vec<i32> = (0..4096).map(|i| i % 251).collect();
        let d_prompt = DevBuf::from_slice(&prompt).unwrap();
        let d_step = DevBuf::from_slice(&[10i32, 20, 30, 40]).unwrap();
        let d_keep = DevBuf::from_slice(&[4i32]).unwrap();
        sfx.ingest_tokens(&k, d_prompt.as_u64(), 0, prompt.len() as i32, &st).unwrap();
        st.synchronize().unwrap();

        ev0.record(&st).unwrap();
        for _ in 0..iters {
            sfx.ingest_tokens(&k, d_step.as_u64(), d_keep.as_u64(), 16, &st).unwrap();
            sfx.query(&k, 15, 0, 0, 0, &st).unwrap();
        }
        ev1.record(&st).unwrap();
        ev1.synchronize().unwrap();
        let us_sfx = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / (iters as f32);

        let d_mtp_ids = DevBuf::from_slice(&[10i32, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42]).unwrap();
        let d_mtp_vals = DevBuf::from_slice(&[3.0f32, 2.0, 0.5, 3.0, 2.0, 0.5, 3.0, 2.0, 0.5, 3.0, 2.0, 0.5]).unwrap();
        let d_verify = DevBuf::<i32>::alloc_zeroed(16).unwrap();
        let d_argmax = DevBuf::<i32>::alloc_zeroed(16).unwrap();
        let d_ctrl = DevBuf::from_slice(&[zero_step_ctrl()]).unwrap();
        let h_out = PinnedMappedBuf::<i32>::alloc_mapped(16).unwrap();

        ev0.record(&st).unwrap();
        for _ in 0..iters {
            k.build_hybrid_tree(
                16, 0, d_mtp_ids.as_u64(), d_mtp_vals.as_u64(), 4,
                sfx.out_toks_ptr(), sfx.out_len_ptr(), sfx.out_order_ptr(),
                0, d_verify.as_u64(), d_ctrl.as_u64(), &st,
            ).unwrap();
            k.tree_accept(d_verify.as_u64(), d_argmax.as_u64(), 16, d_ctrl.as_u64(), h_out.dev_ptr(), 0, &st).unwrap();
        }
        ev1.record(&st).unwrap();
        ev1.synchronize().unwrap();
        let us_tree = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / (iters as f32);
        println!("[bench] suffix_ingest+query={us_sfx:.1} us, build_hybrid_tree+tree_accept(N=16)={us_tree:.1} us");
    }
}

#[test]
fn test_iter8_vhead_draft_gemv_m1_k3072() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();

    // K=3072, V=12288 (~38.6 MB < 48 MB), shortlist=8192, ndraft=1 -> exercises k_vhead_bp_draft_gemv_m1<12>!
    let (v, dim, shortlist) = (12288usize, 3072usize, 8192usize);
    let mut w_bp = make_synthetic_s8k(v, dim, 8081, 0.01, 0.08);
    assert!(repack_s8k_bitplane_inplace(&mut w_bp, v, dim));
    let d_w = DevBuf::from_slice(&w_bp).unwrap();
    let mut x = make_llm_aligned_x(&w_bp, v, dim, 1, 9091, 0.35);
    for (idx, val) in x.iter_mut().enumerate() {
        *val += ((idx % 13) as f32 - 6.0) * 0.01;
    }
    let d_x = DevBuf::from_slice(&x).unwrap();
    let d_extra = DevBuf::from_slice(&[9001i32, 9500, 11000, 12287]).unwrap();
    let sl_scr = DevBuf::<u8>::alloc_zeroed(vhead_draft_top3_shortlist_scratch_bytes(1, dim)).unwrap();
    let d_vals = DevBuf::<f32>::alloc_zeroed(3).unwrap();
    let d_ids = DevBuf::<i32>::alloc_zeroed(3).unwrap();

    k.vhead_bitplane_draft_top3(
        d_w.as_u64(),
        v as i32,
        dim as i32,
        shortlist as i32,
        d_extra.as_u64(),
        4,
        d_x.as_u64(),
        1,
        false,
        sl_scr.as_u64(),
        d_vals.as_u64(),
        d_ids.as_u64(),
        &st,
    )
    .unwrap();
    st.synchronize().unwrap();

    let mut got_ids = [0i32; 3];
    let mut got_vals = [0.0f32; 3];
    d_ids.copy_to_host(&mut got_ids).unwrap();
    d_vals.copy_to_host(&mut got_vals).unwrap();
    drop(sl_scr);

    let d_logits = DevBuf::<f32>::alloc_zeroed(v).unwrap();
    k.linear_s8k_bitplane_full(d_w.as_u64(), v as i32, dim as i32, d_x.as_u64(), d_logits.as_u64(), 1, &st).unwrap();
    st.synchronize().unwrap();
    let mut logits = vec![0.0f32; v];
    d_logits.copy_to_host(&mut logits).unwrap();
    let allowed = (0..shortlist).chain([9001usize, 9500, 11000, 12287]);
    let (ref_i, ref_v) = top3_from_logits_subset(&logits, allowed);
    assert_eq!(&got_ids[..], &ref_i[..], "gemv_m1 K=3072 top3 ids mismatch");
    for r in 0..3 {
        assert!((got_vals[r] - ref_v[r]).abs() < 1e-4);
    }
}

#[test]
#[ignore]
fn bench_iter8_vhead_65k_vs_131k() {
    let dev = HipDevice::init(0).unwrap();
    let (free_b, _) = dev.mem_info().unwrap();
    println!("[vhead-65k-bench] GPU free before alloc: {:.1} MiB", free_b as f64 / (1024.0 * 1024.0));
    assert!(free_b > 512 * 1024 * 1024, "insufficient free VRAM for 131k x 3072 bench");
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let ev0 = HipEvent::new().unwrap();
    let ev1 = HipEvent::new().unwrap();
    let warmup = 15;
    let iters = 50;

    let (v, dim) = (131_072usize, 3072usize);
    let mut w_bp = make_synthetic_s8k(v, dim, 65001, 0.01, 0.08);
    assert!(repack_s8k_bitplane_inplace(&mut w_bp, v, dim));
    let d_w = DevBuf::from_slice(&w_bp).unwrap();
    let d_x = DevBuf::from_slice(&make_random_x(2, dim, 777, 1.0)).unwrap();
    let d_scr = DevBuf::<u8>::alloc_zeroed(vhead_draft_top3_shortlist_scratch_bytes(2, dim)).unwrap();
    let d_vals = DevBuf::<f32>::alloc_zeroed(2 * 3).unwrap();
    let d_ids = DevBuf::<i32>::alloc_zeroed(2 * 3).unwrap();

    for &(label, sl, nd) in &[
        ("16x3072 nv=1 (quant+merge_exact)", 16i32, 1i32),
        ("65536x3072 nv=1 (gemv_m1)", 65_536i32, 1i32),
        ("131072x3072 nv=1 (gemv_m1)", 131_072i32, 1i32),
        ("131072x3072 nv=2 (scan_tc wmma)", 131_072i32, 2i32),
    ] {
        for _ in 0..warmup {
            k.vhead_bitplane_draft_top3(
                d_w.as_u64(), v as i32, dim as i32, sl, 0, 0,
                d_x.as_u64(), nd, false, d_scr.as_u64(), d_vals.as_u64(), d_ids.as_u64(), &st,
            ).unwrap();
        }
        st.synchronize().unwrap();
        ev0.record(&st).unwrap();
        for _ in 0..iters {
            k.vhead_bitplane_draft_top3(
                d_w.as_u64(), v as i32, dim as i32, sl, 0, 0,
                d_x.as_u64(), nd, false, d_scr.as_u64(), d_vals.as_u64(), d_ids.as_u64(), &st,
            ).unwrap();
        }
        ev1.record(&st).unwrap();
        ev1.synchronize().unwrap();
        let us = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / (iters as f32);
        println!("[bench-vhead-iter8] {label}: {us:.1} us");
    }
}
