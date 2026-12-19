use core::sync::atomic::{AtomicU64, Ordering};
use std::fs::OpenOptions;
use std::io::Write;
use std::thread;
use std::time::{Duration, Instant};

use crate::*;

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
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 24) as u8
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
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
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | (m as u16);
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

fn gen_sk_weights(rng: &mut Rng, code: i32, nrows: usize, ncols: usize) -> Vec<u8> {
    let sb = superblock_bytes(code);
    assert!(sb > 0 && ncols % QK_S == 0);
    let n_sb = ncols / QK_S;
    let mut out = vec![0u8; nrows * n_sb * sb];
    for r in 0..nrows {
        for s in 0..n_sb {
            let blk = &mut out[(r * n_sb + s) * sb..(r * n_sb + s + 1) * sb];
            let d = rng.next_f32(0.05, 0.35);
            let dh = f32_to_f16_bits(d).to_le_bytes();
            blk[0] = dh[0];
            blk[1] = dh[1];
            for g in 0..4 {
                blk[2 + g] = 64u8.saturating_add(rng.next_u8() % 190);
            }
            for b in &mut blk[6..] {
                let mut v = rng.next_u8();
                if code == F_S1_5 {
                    v %= 243;
                }
                *b = v;
            }
        }
    }
    out
}

fn gen_mxfp4_expert(rng: &mut Rng, latent: usize, inter: usize) -> (Vec<u8>, u32, u32, u32) {
    let w1_w_bytes = inter * (latent >> 1);
    let w1_s_bytes = inter * (latent >> 5);
    let w2_w_bytes = latent * (inter >> 1);
    let w2_s_bytes = latent * (inter >> 5);

    let aux0 = ((w1_w_bytes + 63) & !63) as u32;
    let dn_off = aux0 + (((w1_s_bytes + 63) & !63) as u32);
    let aux1 = dn_off + (((w2_w_bytes + 63) & !63) as u32);
    let total = (aux1 as usize) + ((w2_s_bytes + 63) & !63);

    let mut body = vec![0u8; total];
    for b in &mut body[..w1_w_bytes] {
        *b = rng.next_u8();
    }
    for b in &mut body[aux0 as usize..aux0 as usize + w1_s_bytes] {
        *b = 122 + (rng.next_u8() % 10);
    }
    for b in &mut body[dn_off as usize..dn_off as usize + w2_w_bytes] {
        *b = rng.next_u8();
    }
    for b in &mut body[aux1 as usize..aux1 as usize + w2_s_bytes] {
        *b = 122 + (rng.next_u8() % 10);
    }
    (body, dn_off, aux0, aux1)
}

fn gen_sk_expert(
    rng: &mut Rng,
    code: i32,
    latent: usize,
    inter: usize,
) -> (Vec<u8>, u32) {
    let sb = superblock_bytes(code);
    let w1 = gen_sk_weights(rng, code, inter, latent);
    let w2 = gen_sk_weights(rng, code, latent, inter);
    assert_eq!(w1.len(), inter * (latent / 256) * sb);
    let dn_off = ((w1.len() + 63) & !63) as u32;
    let mut body = vec![0u8; (dn_off as usize) + w2.len()];
    body[..w1.len()].copy_from_slice(&w1);
    body[dn_off as usize..].copy_from_slice(&w2);
    (body, dn_off)
}

fn max_abs_and_rel(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite: {} vs {}", x, y);
        let d = (x - y).abs();
        max_abs = max_abs.max(d);
        let denom = x.abs().max(y.abs()).max(1e-6);
        max_rel = max_rel.max(d / denom);
    }
    (max_abs, max_rel)
}

#[test]
fn test_zen5_feature_flag_and_sizes() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CpuExpertPool>();
    assert!(has_zen5_avx512(), "Expected Ryzen 9 9950X Zen 5 AVX-512 features");
    assert_eq!(core::mem::size_of::<ActSB>(), 384);
    assert_eq!(core::mem::size_of::<ActSBHi>(), 704);
    assert_eq!(core::mem::align_of::<ActSB>(), 64);
    assert_eq!(core::mem::align_of::<ActSBHi>(), 64);
    let cores = CpuExpertPool::probe_physical_cores();
    assert_eq!(cores.len(), 16, "Expected 16 physical cores on 9950X, got {:?}", cores);
}

#[test]
fn test_fwht64_and_clamped_relu2_parity() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let n = 4096;
    let mut inp = vec![0.0f32; n];
    for x in &mut inp {
        *x = rng.next_f32(-25.0, 25.0);
    }

    let mut out_sc = vec![0.0f32; n];
    let mut out_512 = vec![0.0f32; n];
    scalar::fwht64_f32_scalar(&inp, &mut out_sc);
    fwht64_f32(&inp, &mut out_512);
    let (ma, _) = max_abs_and_rel(&out_sc, &out_512);
    assert!(ma <= 1e-5, "fwht64 parity max_abs={}", ma);

    // Involutive check: FWHT64(FWHT64(x)) == x
    let mut rt = vec![0.0f32; n];
    fwht64_f32(&out_512, &mut rt);
    let (ma_rt, _) = max_abs_and_rel(&inp, &rt);
    assert!(ma_rt <= 1e-4, "fwht64 round-trip max_abs={}", ma_rt);

    // clamped_relu2 across full domain including negative, 0..0.5c, 0.5c..10c, >10c
    let mut r_sc = vec![0.0f32; n];
    let mut r_512 = vec![0.0f32; n];
    let clamp = 16.0f32;
    inp[0] = -100.0;
    inp[1] = 0.0;
    inp[2] = 0.01;
    inp[3] = 7.99;
    inp[4] = 8.01;
    inp[5] = 200.0;
    scalar::clamped_relu2_f32_scalar(&inp, &mut r_sc, clamp);
    clamped_relu2_f32(&inp, &mut r_512, clamp);
    let (ma_r, mr_r) = max_abs_and_rel(&r_sc, &r_512);
    assert!(ma_r <= 1e-3 && mr_r <= 1e-5, "clamped_relu2 ma={} mr={}", ma_r, mr_r);
}

#[test]
fn test_dequant_all_sk_and_decode_embedding_rows() {
    let mut rng = Rng(0xCAFE_BABE_1122_3344);
    let codes = [F_S1_25, F_S1_5, F_S2_K, F_S3_K, F_S4_K, F_S5_K, F_S6_K, F_S8_K];
    let dim = 3072usize;
    let vocab = 16usize;

    for &code in &codes {
        let raw = gen_sk_weights(&mut rng, code, vocab, dim);
        let mut sc = vec![0.0f32; dim];
        let mut v512 = vec![0.0f32; dim];
        let row_bytes = (dim / QK_S) * superblock_bytes(code);
        for id in [0usize, 3, 15] {
            let row = &raw[id * row_bytes..(id + 1) * row_bytes];
            scalar::dequant_sk_row_scalar(row, code, &mut sc);
            dequant_sk_row(row, code, &mut v512);
            let (ma, mr) = max_abs_and_rel(&sc, &v512);
            assert!(ma <= 1e-6 && mr <= 1e-6, "dequant code={} ma={} mr={}", code, ma, mr);
        }

        let ids = [2i32, 0, 14, 7];
        let mut emb_sc = vec![0.0f32; ids.len() * dim];
        let mut emb_512 = vec![0.0f32; ids.len() * dim];
        unsafe {
            scalar::decode_embedding_rows_scalar(raw.as_ptr(), code, vocab, dim, &ids, emb_sc.as_mut_ptr());
        }
        decode_embedding_rows(&raw, code, vocab, dim, &ids, &mut emb_512);
        let (ma, _) = max_abs_and_rel(&emb_sc, &emb_512);
        assert!(ma <= 1e-6, "decode_embedding_rows S_K code={} ma={}", code, ma);
    }

    // F32
    let mut f32_tbl = vec![0u8; vocab * dim * 4];
    for i in 0..vocab * dim {
        let v = rng.next_f32(-3.0, 3.0).to_le_bytes();
        f32_tbl[i * 4..i * 4 + 4].copy_from_slice(&v);
    }
    let ids = [5i32, 1, 11, 0];
    let mut out_sc = vec![0.0f32; ids.len() * dim];
    let mut out_512 = vec![0.0f32; ids.len() * dim];
    unsafe {
        scalar::decode_embedding_rows_scalar(f32_tbl.as_ptr(), F_F32, vocab, dim, &ids, out_sc.as_mut_ptr());
    }
    decode_embedding_rows(&f32_tbl, F_F32, vocab, dim, &ids, &mut out_512);
    assert_eq!(out_sc, out_512);

    // BF16
    let mut bf16_tbl = vec![0u8; vocab * dim * 2];
    for i in 0..vocab * dim {
        let v = ((rng.next_f32(-3.0, 3.0).to_bits() >> 16) as u16).to_le_bytes();
        bf16_tbl[i * 2..i * 2 + 2].copy_from_slice(&v);
    }
    unsafe {
        scalar::decode_embedding_rows_scalar(bf16_tbl.as_ptr(), F_BF16, vocab, dim, &ids, out_sc.as_mut_ptr());
    }
    decode_embedding_rows(&bf16_tbl, F_BF16, vocab, dim, &ids, &mut out_512);
    assert_eq!(out_sc, out_512);

    // F16
    let mut f16_tbl = vec![0u8; vocab * dim * 2];
    for i in 0..vocab * dim {
        let v = f32_to_f16_bits(rng.next_f32(-3.0, 3.0)).to_le_bytes();
        f16_tbl[i * 2..i * 2 + 2].copy_from_slice(&v);
    }
    unsafe {
        scalar::decode_embedding_rows_scalar(f16_tbl.as_ptr(), F_F16, vocab, dim, &ids, out_sc.as_mut_ptr());
    }
    decode_embedding_rows(&f16_tbl, F_F16, vocab, dim, &ids, &mut out_512);
    let (ma_f16, _) = max_abs_and_rel(&out_sc, &out_512);
    assert!(ma_f16 == 0.0, "F16 mismatch max_abs={}", ma_f16);

    // Q8_ROW
    let mut q8_tbl = vec![0u8; vocab * (4 + dim)];
    for r in 0..vocab {
        let sc = rng.next_f32(0.01, 0.25).to_le_bytes();
        q8_tbl[r * 4..r * 4 + 4].copy_from_slice(&sc);
        for d in 0..dim {
            q8_tbl[vocab * 4 + r * dim + d] = rng.next_u8();
        }
    }
    unsafe {
        scalar::decode_embedding_rows_scalar(q8_tbl.as_ptr(), F_Q8ROW, vocab, dim, &ids, out_sc.as_mut_ptr());
    }
    decode_embedding_rows(&q8_tbl, F_Q8ROW, vocab, dim, &ids, &mut out_512);
    let (ma_q8, _) = max_abs_and_rel(&out_sc, &out_512);
    assert!(ma_q8 <= 1e-6, "Q8_ROW mismatch max_abs={}", ma_q8);
}

fn scalar_reference_expert_ffn(
    body: &[u8],
    dn_off: usize,
    aux0: usize,
    aux1: usize,
    code: i32,
    fwht: bool,
    hi_precision: bool,
    clamp_scale: f32,
    latent: usize,
    inter: usize,
    z_rot: &[f32],
) -> Vec<f32> {
    if code == F_MXFP4 {
        let w1_w = &body[..];
        let w1_s = &body[aux0..];
        let w2_w = &body[dn_off..];
        let w2_s = &body[aux1..];
        let mut h = vec![0.0f32; inter];
        let inv_c = 1.0f32 / clamp_scale;
        let row_w1 = latent >> 1;
        let row_s1 = latent >> 5;
        for r in 0..inter {
            let v = scalar::dot_mxfp4_scalar(
                &w1_w[r * row_w1..(r + 1) * row_w1],
                &w1_s[r * row_s1..(r + 1) * row_s1],
                z_rot,
            );
            let tv = clamp_scale * (v * inv_c).tanh();
            let rv = if tv > 0.0 { tv } else { 0.0 };
            h[r] = rv * rv;
        }
        let mut y = vec![0.0f32; latent];
        let row_w2 = inter >> 1;
        let row_s2 = inter >> 5;
        for r in 0..latent {
            y[r] = scalar::dot_mxfp4_scalar(
                &w2_w[r * row_w2..(r + 1) * row_w2],
                &w2_s[r * row_s2..(r + 1) * row_s2],
                &h,
            );
        }
        return y;
    }

    let sb = superblock_bytes(code);
    let hi_z = hi_precision || code == F_S8_K;
    let hi_h = hi_precision || code == F_S8_K;
    let row_bytes1 = (latent / 256) * sb;
    let row_bytes2 = (inter / 256) * sb;

    let mut zq0 = vec![BlockQ8_1_G64::default(); latent / 64];
    let mut zq1 = vec![BlockQ8_1_G64::default(); latent / 64];
    if hi_z {
        scalar::quantize_q8_1_2term(z_rot, &mut zq0, &mut zq1);
    } else {
        scalar::quantize_q8_1_g64(z_rot, &mut zq0);
    }

    let mut h = vec![0.0f32; inter];
    let inv_c = 1.0f32 / clamp_scale;
    for r in 0..inter {
        let row = &body[r * row_bytes1..(r + 1) * row_bytes1];
        let mut val = scalar::dot_sk_q8_1_row_scalar(row, code, &zq0, latent);
        if hi_z {
            val += scalar::dot_sk_q8_1_row_scalar(row, code, &zq1, latent);
        }
        let tv = clamp_scale * (val * inv_c).tanh();
        let rv = if tv > 0.0 { tv } else { 0.0 };
        h[r] = rv * rv;
    }

    if fwht {
        let h_copy = h.clone();
        scalar::fwht64_f32_scalar(&h_copy, &mut h);
    }

    let mut hq0 = vec![BlockQ8_1_G64::default(); inter / 64];
    let mut hq1 = vec![BlockQ8_1_G64::default(); inter / 64];
    if hi_h {
        scalar::quantize_q8_1_2term(&h, &mut hq0, &mut hq1);
    } else {
        scalar::quantize_q8_1_g64(&h, &mut hq0);
    }

    let mut y = vec![0.0f32; latent];
    for r in 0..latent {
        let row = &body[dn_off + r * row_bytes2..dn_off + (r + 1) * row_bytes2];
        let mut val = scalar::dot_sk_q8_1_row_scalar(row, code, &hq0, inter);
        if hi_h {
            val += scalar::dot_sk_q8_1_row_scalar(row, code, &hq1, inter);
        }
        y[r] = val;
    }
    y
}

#[test]
fn test_phase2_sk_exact_1e5_parity_all_sk_codes() {
    let mut rng = Rng(0x9876_5432_10AB_CDEF);
    let nrows = 256usize;
    let ncols = 512usize;
    let n_sb_h = ncols / 256;
    let sk_codes = [F_S1_25, F_S2_K, F_S3_K, F_S4_K, F_S5_K, F_S6_K, F_S8_K];

    for &code in &sk_codes {
        let w = gen_sk_weights(&mut rng, code, nrows, ncols);
        let row_bytes = n_sb_h * superblock_bytes(code);
        for &hi_h in &[false, true] {
            for &m_e in &[1usize, 2, 3, 4, 5, 6, 7, 16] {
                let mut h_f32 = vec![0.0f32; m_e * ncols];
                for x in &mut h_f32 {
                    *x = rng.next_f32(-1.0, 1.0);
                }

                let mut sb = vec![ActSB::default(); m_e * n_sb_h];
                let mut sb_hi = vec![ActSBHi::default(); m_e * n_sb_h];
                let mut q0 = vec![BlockQ8_1_G64::default(); m_e * (ncols / 64)];
                let mut q1 = vec![BlockQ8_1_G64::default(); m_e * (ncols / 64)];

                for t in 0..m_e {
                    let sl = &h_f32[t * ncols..(t + 1) * ncols];
                    if hi_h {
                        prep_act_sb_hi(sl, &mut sb_hi[t * n_sb_h..(t + 1) * n_sb_h], false);
                        scalar::quantize_q8_1_2term(
                            sl,
                            &mut q0[t * (ncols / 64)..(t + 1) * (ncols / 64)],
                            &mut q1[t * (ncols / 64)..(t + 1) * (ncols / 64)],
                        );
                    } else {
                        prep_act_sb(sl, &mut sb[t * n_sb_h..(t + 1) * n_sb_h], false);
                        scalar::quantize_q8_1_g64(sl, &mut q0[t * (ncols / 64)..(t + 1) * (ncols / 64)]);
                    }
                }

                let mut y_512 = vec![0.0f32; m_e * nrows];
                unsafe {
                    phase2_sk(
                        code,
                        w.as_ptr(),
                        0,
                        nrows,
                        ncols,
                        if hi_h { sb_hi.as_ptr() as *const u8 } else { sb.as_ptr() as *const u8 },
                        n_sb_h,
                        0,
                        m_e,
                        hi_h,
                        y_512.as_mut_ptr(),
                        nrows,
                        0,
                    );
                }

                let mut y_ref = vec![0.0f32; m_e * nrows];
                for t in 0..m_e {
                    let xq0 = &q0[t * (ncols / 64)..(t + 1) * (ncols / 64)];
                    let xq1 = &q1[t * (ncols / 64)..(t + 1) * (ncols / 64)];
                    for r in 0..nrows {
                        let row = &w[r * row_bytes..(r + 1) * row_bytes];
                        let mut val = scalar::dot_sk_q8_1_row_scalar(row, code, xq0, ncols);
                        if hi_h {
                            val += scalar::dot_sk_q8_1_row_scalar(row, code, xq1, ncols);
                        }
                        y_ref[t * nrows + r] = val;
                    }
                }

                let (ma, mr) = max_abs_and_rel(&y_ref, &y_512);
                let mut err2 = 0.0f64;
                let mut norm2 = 0.0f64;
                for (&a, &b) in y_ref.iter().zip(y_512.iter()) {
                    let d = (a - b) as f64;
                    err2 += d * d;
                    norm2 += (a as f64) * (a as f64);
                }
                let rel_l2 = (err2 / norm2.max(1e-30)).sqrt();
                assert!(
                    rel_l2 <= 1e-4 && (ma <= 1e-4 || rel_l2 <= 2e-5),
                    "phase2_sk exact parity failed code={} hi={} m_e={}: ma={} mr={} rel_l2={}",
                    code, hi_h, m_e, ma, mr, rel_l2
                );

                // Also verify multi-token r4 x mt (m_e=2..5, 16) matches m_e=1 to <= 1e-5
                if m_e > 1 {
                    let mut y_m1 = vec![0.0f32; m_e * nrows];
                    for t in 0..m_e {
                        unsafe {
                            phase2_sk(
                                code,
                                w.as_ptr(),
                                0,
                                nrows,
                                ncols,
                                if hi_h {
                                    sb_hi[t * n_sb_h..].as_ptr() as *const u8
                                } else {
                                    sb[t * n_sb_h..].as_ptr() as *const u8
                                },
                                n_sb_h,
                                0,
                                1,
                                hi_h,
                                y_m1[t * nrows..].as_mut_ptr(),
                                nrows,
                                0,
                            );
                        }
                    }
                    let (ma_mt, _) = max_abs_and_rel(&y_m1, &y_512);
                    assert!(
                        ma_mt <= 1e-5,
                        "r4 x mt vs m_e=1 mismatch code={} hi={} m_e={}: ma={}",
                        code, hi_h, m_e, ma_mt
                    );
                }
            }
        }
    }
}

#[test]
fn test_all_9_formats_fused_parity_m1_to_5_and_m16() {
    let mut rng = Rng(0xDEAD_BEEF_4242_1337);
    let latent = 512usize;
    let inter = 512usize;
    let n_experts = 4usize;
    let topk = 2usize;
    let clamp_scale = 16.0f32;

    let formats = [F_S1_25, F_S1_5, F_S2_K, F_S3_K, F_S4_K, F_S5_K, F_S6_K, F_S8_K, F_MXFP4];

    for &code in &formats {
        for &fwht in &[false, true] {
            if code == F_MXFP4 && fwht {
                continue;
            }
            for &hi_precision in &[false, true] {
                if (code == F_S1_5 || code == F_MXFP4) && hi_precision {
                    continue;
                }

                let mut bodies: Vec<Vec<u8>> = Vec::with_capacity(n_experts);
                let mut slots = Vec::with_capacity(n_experts);
                for _ in 0..n_experts {
                    let (body, dn_off, aux0, aux1) = if code == F_MXFP4 {
                        gen_mxfp4_expert(&mut rng, latent, inter)
                    } else {
                        let (b, dn) = gen_sk_expert(&mut rng, code, latent, inter);
                        (b, dn, 0, 0)
                    };
                    slots.push(CpuExpertSlot {
                        body: body.as_ptr(),
                        dn_off,
                        aux0,
                        aux1,
                        body_bytes: body.len() as u32,
                        code,
                        fwht,
                        resident: true,
                        prefill_gpu_mapped: false,
                    });
                    bodies.push(body);
                }

                let cfg = CpuExpertPoolConfig {
                    n_experts_per_layer: n_experts,
                    topk,
                    latent,
                    inter,
                    clamp_scale,
                    n_threads: 4,
                    use_mmap: false,
                    hi_precision,
                };
                let pool = unsafe { CpuExpertPool::from_in_memory_slots(slots, cfg) }
                    .expect("init pool");

                // Test M = 1..=5 and M = 16 (ensuring expert bucket collisions m_e = 1..=5 and m_e > 5)
                for &m in &[1usize, 2, 3, 4, 5, 16] {
                    let mut z_rot = vec![0.0f32; m * latent];
                    for x in &mut z_rot {
                        *x = rng.next_f32(-0.25, 0.25);
                    }
                    let mut topk_idx = vec![0i32; m * topk];
                    let mut topk_w = vec![0.0f32; m * topk];
                    for t in 0..m {
                        // Force collisions on expert 0 across all tokens in slot 0 so m_e == m!
                        topk_idx[t * topk] = 0;
                        topk_idx[t * topk + 1] = ((t % (n_experts - 1)) + 1) as i32;
                        topk_w[t * topk] = rng.next_f32(0.2, 0.9);
                        topk_w[t * topk + 1] = rng.next_f32(0.2, 0.9);
                    }

                    let mut z_out_pool = vec![0.0f32; m * latent];
                    pool.submit_and_wait_slices(0, m, &z_rot, &topk_idx, &topk_w, &mut z_out_pool);

                    // Compute scalar reference
                    let mut z_out_ref = vec![0.0f32; m * latent];
                    for t in 0..m {
                        for s in 0..topk {
                            let e = topk_idx[t * topk + s] as usize;
                            let w = topk_w[t * topk + s];
                            let y = scalar_reference_expert_ffn(
                                &bodies[e],
                                pool_dn_off(code, &bodies[e], latent, inter),
                                pool_aux0(code, latent, inter),
                                pool_aux1(code, latent, inter),
                                code,
                                fwht,
                                hi_precision,
                                clamp_scale,
                                latent,
                                inter,
                                &z_rot[t * latent..(t + 1) * latent],
                            );
                            for d in 0..latent {
                                z_out_ref[t * latent + d] += w * y[d];
                            }
                        }
                    }

                    let (ma, mr) = max_abs_and_rel(&z_out_ref, &z_out_pool);
                    let mut dot_ab = 0.0f64;
                    let mut n_a = 0.0f64;
                    let mut n_b = 0.0f64;
                    let mut err2 = 0.0f64;
                    for (&x, &y) in z_out_ref.iter().zip(z_out_pool.iter()) {
                        let d = (x - y) as f64;
                        err2 += d * d;
                        dot_ab += (x as f64) * (y as f64);
                        n_a += (x as f64) * (x as f64);
                        n_b += (y as f64) * (y as f64);
                    }
                    let cos = dot_ab / (n_a.sqrt() * n_b.sqrt()).max(1e-30);
                    let rel_l2 = (err2 / n_a.max(1e-30)).sqrt();
                    assert!(
                        cos >= 0.99999 && rel_l2 <= 5e-4,
                        "Parity failed code={} fwht={} hi={} M={}: ma={} mr={} rel_l2={} cos={}",
                        code, fwht, hi_precision, m, ma, mr, rel_l2, cos
                    );
                }
                drop(pool);
                drop(bodies);
            }
        }
    }
}

fn pool_dn_off(code: i32, _body: &[u8], latent: usize, inter: usize) -> usize {
    if code == F_MXFP4 {
        let w1_w = inter * (latent >> 1);
        let w1_s = inter * (latent >> 5);
        ((w1_w + 63) & !63) + ((w1_s + 63) & !63)
    } else {
        let sb = superblock_bytes(code);
        (inter * (latent / 256) * sb + 63) & !63
    }
}

fn pool_aux0(code: i32, latent: usize, inter: usize) -> usize {
    if code == F_MXFP4 {
        (inter * (latent >> 1) + 63) & !63
    } else {
        0
    }
}

fn pool_aux1(code: i32, latent: usize, inter: usize) -> usize {
    if code == F_MXFP4 {
        let w1_w = inter * (latent >> 1);
        let w1_s = inter * (latent >> 5);
        let w2_w = latent * (inter >> 1);
        ((w1_w + 63) & !63) + ((w1_s + 63) & !63) + ((w2_w + 63) & !63)
    } else {
        0
    }
}

#[test]
fn test_thp_pread_and_mmap_loading_plus_autonomous_doorbell_roundtrip() {
    let mut rng = Rng(0x7777_8888_9999_AAAA);
    let n_moe = 2usize;
    let n_exp = 6usize;
    let topk = 4usize;
    let latent = 256usize;
    let inter = 256usize;
    let clamp_scale = 16.0f32;
    let code = F_S2_K;

    // Build synthetic Section 4 file in /tmp
    let sec4_offset = 4096u64;
    let mut file_bytes = vec![0u8; sec4_offset as usize];
    let mut dir = Vec::with_capacity(n_moe * n_exp);
    let mut gpu_resident = vec![0u8; n_moe * n_exp];

    for m in 0..n_moe {
        for e in 0..n_exp {
            if e == 0 || e == 1 {
                gpu_resident[m * n_exp + e] = 1;
            }
            let (body, dn_off) = gen_sk_expert(&mut rng, code, latent, inter);
            let body_offset = (file_bytes.len() as u64) - sec4_offset;
            dir.push(CpuExpertEntryMeta {
                expert_id: e as u16,
                gu_code_id: code as u8,
                dn_code_id: code as u8,
                body_offset,
                body_bytes: body.len() as u32,
                dn_offset: dn_off,
                aux_offsets: [0, 0],
            });
            file_bytes.extend_from_slice(&body);
            while file_bytes.len() % 64 != 0 {
                file_bytes.push(0);
            }
        }
    }
    let sec4_len = (file_bytes.len() as u64) - sec4_offset;

    let tmp_path = "/tmp/cpu_kernels_test_sec4.bin";
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(tmp_path)
            .unwrap();
        f.write_all(&file_bytes).unwrap();
    }

    let src_meta = CpuExpertSourceMeta {
        strata_path: tmp_path,
        sec4_file_offset: sec4_offset,
        sec4_byte_length: sec4_len,
        n_moe_layers: n_moe,
        expert_fwht: true,
        directory: &dir,
        gpu_resident: &gpu_resident,
    };

    let cfg_pread = CpuExpertPoolConfig {
        n_experts_per_layer: n_exp,
        topk,
        latent,
        inter,
        clamp_scale,
        n_threads: 0, // auto 16 physical cores
        use_mmap: false,
        hi_precision: false,
    };
    let cfg_mmap = CpuExpertPoolConfig {
        use_mmap: true,
        ..cfg_pread
    };

    let pool_pread = CpuExpertPool::init_single(&src_meta, cfg_pread).expect("pread init");
    let pool_mmap = CpuExpertPool::init_single(&src_meta, cfg_mmap).expect("mmap init");

    assert_eq!(pool_pread.resident_count(), 8);
    assert!(pool_pread.arena_bytes() > 0);
    assert_eq!(pool_mmap.resident_count(), 8);
    assert_eq!(pool_mmap.arena_bytes(), 0);
    assert_eq!(pool_pread.n_threads(), CpuExpertPool::default_threads());
    if pool_pread.physical_cores().len() >= 16 {
        assert_eq!(pool_pread.n_threads(), pool_pread.physical_cores().len() - 1);
        assert_eq!(pool_pread.spare_physical_cores().len(), 1);
    }

    // Verify pread == mmap synchronously
    let tc = 3usize;
    let mut z_rot = vec![0.0f32; tc * latent];
    for x in &mut z_rot {
        *x = rng.next_f32(-1.0, 1.0);
    }
    let topk_idx = vec![
        0, 2, 3, 4,
        1, 2, 5, 0,
        3, 4, 5, 2,
    ];
    let topk_w = vec![0.4f32; tc * topk];
    let mut out_pread = vec![0.0f32; tc * latent];
    let mut out_mmap = vec![0.0f32; tc * latent];
    pool_pread.submit_and_wait_slices(1, tc, &z_rot, &topk_idx, &topk_w, &mut out_pread);
    pool_mmap.submit_and_wait_slices(1, tc, &z_rot, &topk_idx, &topk_w, &mut out_mmap);
    assert_eq!(out_pread, out_mmap);

    // Autonomous zero-copy doorbell round-trip across >32 sequences (wrapping ring) + Tc=1..=8 + all-GPU case
    let max_spec_batch = 8usize;
    let slot_words = 2 * max_spec_batch * topk + max_spec_batch * latent;
    let mut in_payload = vec![0u32; DOORBELL_SLOTS * slot_words];
    let in_seq = AtomicU64::new(0);
    let mut out_z_ring = vec![99.0f32; DOORBELL_SLOTS * max_spec_batch * latent];
    let out_done_seq = AtomicU64::new(0);

    unsafe {
        pool_pread.bind_doorbell_rings(
            in_payload.as_ptr(),
            in_seq.as_ptr() as *const u64,
            out_z_ring.as_mut_ptr(),
            out_done_seq.as_ptr(),
            slot_words,
            max_spec_batch,
            latent,
            topk,
        );
    }

    for seq in 1u64..=36 {
        let moe_idx = (seq as usize) % n_moe;
        let tc_cur = ((seq as usize - 1) % max_spec_batch) + 1;
        let all_gpu = seq == 17; // Test total_pairs == 0 zeroing path

        let mut z_cur = vec![0.0f32; tc_cur * latent];
        for x in &mut z_cur {
            *x = rng.next_f32(-1.2, 1.2);
        }
        let mut idx_cur = vec![0i32; tc_cur * topk];
        let mut w_cur = vec![0.0f32; tc_cur * topk];
        for t in 0..tc_cur {
            for s in 0..topk {
                idx_cur[t * topk + s] = if all_gpu {
                    (s % 2) as i32 // GPU resident experts 0, 1
                } else {
                    ((t + s + seq as usize) % n_exp) as i32
                };
                w_cur[t * topk + s] = rng.next_f32(0.1, 0.9);
            }
        }

        // Reference sync output
        let mut sync_ref = vec![0.0f32; tc_cur * latent];
        pool_pread.submit_and_wait_slices(moe_idx, tc_cur, &z_cur, &idx_cur, &w_cur, &mut sync_ref);

        // Arm BEFORE simulated GPU doorbell writer fires!
        pool_pread.arm_autonomous_layer(moe_idx, tc_cur, seq);

        let slot = (seq as usize) & (DOORBELL_SLOTS - 1);
        let pkt_base = slot * slot_words;
        let n_pairs = tc_cur * topk;
        let payload_ptr = &mut in_payload[pkt_base..pkt_base + 2 * n_pairs + tc_cur * latent];
        let in_seq_ref = &in_seq;
        let idx_ref = &idx_cur;
        let w_ref = &w_cur;
        let z_ref = &z_cur;

        thread::scope(|s| {
            s.spawn(move || {
                // Simulate GPU Mixer delay before k_write_moe_doorbell releases in_seq
                thread::sleep(Duration::from_micros(30));
                for i in 0..n_pairs {
                    payload_ptr[i] = idx_ref[i] as u32;
                    payload_ptr[n_pairs + i] = w_ref[i].to_bits();
                }
                for i in 0..tc_cur * latent {
                    payload_ptr[2 * n_pairs + i] = z_ref[i].to_bits();
                }
                in_seq_ref.store(seq, Ordering::Release);
            });

            // Host waits for autonomous completion
            pool_pread.wait_autonomous_done(seq);
        });

        assert_eq!(out_done_seq.load(Ordering::Acquire), seq);
        let ring_out = &out_z_ring[slot * max_spec_batch * latent..slot * max_spec_batch * latent + tc_cur * latent];
        assert_eq!(ring_out, &sync_ref[..], "Autonomous doorbell mismatch at seq={}", seq);
    }

    // Test deep non-blocking pipelining: push 32 layers onto the 128-slot ring in ONE burst
    // BEFORE GPU fires any doorbell, then verify all 32 execute sequentially and match sync!
    let burst_n = 32usize;
    let burst_base_seq = 37u64;
    let mut burst_refs = Vec::with_capacity(burst_n);
    let mut burst_inputs = Vec::with_capacity(burst_n);

    for k in 0..burst_n {
        let seq = burst_base_seq + k as u64;
        let moe_idx = k % n_moe;
        let tc_cur = (k % max_spec_batch) + 1;
        let mut z_cur = vec![0.0f32; tc_cur * latent];
        for x in &mut z_cur {
            *x = rng.next_f32(-1.0, 1.0);
        }
        let mut idx_cur = vec![0i32; tc_cur * topk];
        let mut w_cur = vec![0.0f32; tc_cur * topk];
        for t in 0..tc_cur {
            for s in 0..topk {
                idx_cur[t * topk + s] = ((t + s + k) % n_exp) as i32;
                w_cur[t * topk + s] = rng.next_f32(0.1, 0.8);
            }
        }
        let mut sync_ref = vec![0.0f32; tc_cur * latent];
        pool_pread.submit_and_wait_slices(moe_idx, tc_cur, &z_cur, &idx_cur, &w_cur, &mut sync_ref);
        burst_refs.push((seq, tc_cur, sync_ref));
        burst_inputs.push((seq, moe_idx, tc_cur, z_cur, idx_cur, w_cur));
    }

    // Host pushes ALL 32 layers without waiting between layers
    let t_arm = Instant::now();
    for &(seq, moe_idx, tc_cur, _, _, _) in &burst_inputs {
        pool_pread.arm_autonomous_ring_push(moe_idx, tc_cur, seq);
    }
    let arm_us = t_arm.elapsed().as_micros();
    assert!(arm_us < 5000, "arm_autonomous_ring_push 32x burst stalled ({} us)", arm_us);

    let in_payload_ptr_usize = in_payload.as_mut_ptr() as usize;
    let in_seq_ref = &in_seq;
    thread::scope(|s| {
        s.spawn(move || {
            let base_ptr = in_payload_ptr_usize as *mut u32;
            for (seq, _moe_idx, tc_cur, z_cur, idx_cur, w_cur) in &burst_inputs {
                thread::sleep(Duration::from_micros(15));
                let slot = (*seq as usize) & (DOORBELL_SLOTS - 1);
                let n_pairs = tc_cur * topk;
                unsafe {
                    let pkt = base_ptr.add(slot * slot_words);
                    for i in 0..n_pairs {
                        *pkt.add(i) = idx_cur[i] as u32;
                        *pkt.add(n_pairs + i) = w_cur[i].to_bits();
                    }
                    for i in 0..tc_cur * latent {
                        *pkt.add(2 * n_pairs + i) = z_cur[i].to_bits();
                    }
                }
                in_seq_ref.store(*seq, Ordering::Release);
            }
        });
        pool_pread.wait_autonomous_done(burst_base_seq + burst_n as u64 - 1);
    });

    assert!(out_done_seq.load(Ordering::Acquire) >= burst_base_seq + burst_n as u64 - 1);
    for (seq, tc_cur, sync_ref) in &burst_refs {
        let slot = (*seq as usize) & (DOORBELL_SLOTS - 1);
        let ring_out = &out_z_ring[slot * max_spec_batch * latent..slot * max_spec_batch * latent + tc_cur * latent];
        assert_eq!(ring_out, &sync_ref[..], "Pipelined burst mismatch at seq={}", seq);
    }

    // Test disarm_autonomous() when doorbell never fires
    pool_pread.arm_autonomous_layer(0, 1, 999);
    thread::sleep(Duration::from_micros(50));
    pool_pread.disarm_autonomous();

    // Ensure subsequent synchronous call works cleanly after disarm
    let mut after_disarm = vec![0.0f32; tc * latent];
    pool_pread.submit_and_wait_slices(1, tc, &z_rot, &topk_idx, &topk_w, &mut after_disarm);
    assert_eq!(after_disarm, out_pread);

    drop(pool_pread);
    drop(pool_mmap);
    let _ = std::fs::remove_file(tmp_path);

    // Verify fused Phase1+Phase2 per-expert path AND sparse Tc<=4 cur_p2_combine_fused vs 1-thread reference
    let fused_n_exp = 64usize;
    let fused_tc = 24usize;
    let mut fused_bodies = Vec::with_capacity(fused_n_exp);
    let mut fused_slots = Vec::with_capacity(fused_n_exp);
    for _ in 0..fused_n_exp {
        let (body, dn_off) = gen_sk_expert(&mut rng, F_S2_K, latent, inter);
        fused_slots.push(CpuExpertSlot {
            body: body.as_ptr(),
            dn_off,
            aux0: 0,
            aux1: 0,
            body_bytes: body.len() as u32,
            code: F_S2_K,
            fwht: true,
            resident: true,
            prefill_gpu_mapped: false,
        });
        fused_bodies.push(body);
    }
    let fused_cfg_16 = CpuExpertPoolConfig {
        n_experts_per_layer: fused_n_exp,
        topk,
        latent,
        inter,
        clamp_scale,
        n_threads: 0, // auto 14T on 16-core host
        use_mmap: false,
        hi_precision: false,
    };
    let fused_cfg_1 = CpuExpertPoolConfig { n_threads: 1, ..fused_cfg_16 };
    let pool_16 = unsafe { CpuExpertPool::from_in_memory_slots(fused_slots.clone(), fused_cfg_16) }.unwrap();
    let pool_1 = unsafe { CpuExpertPool::from_in_memory_slots(fused_slots, fused_cfg_1) }.unwrap();
    let fz: Vec<f32> = (0..fused_tc * latent).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let mut fidx = vec![0i32; fused_tc * topk];
    for t in 0..fused_tc {
        for s in 0..topk {
            fidx[t * topk + s] = ((t * 7 + s * 11) % fused_n_exp) as i32;
        }
    }
    let fw = vec![1.0f32 / (topk as f32); fused_tc * topk];
    let mut out_16 = vec![0.0f32; fused_tc * latent];
    let mut out_1 = vec![0.0f32; fused_tc * latent];
    pool_16.submit_and_wait_slices(0, fused_tc, &fz, &fidx, &fw, &mut out_16);
    pool_1.submit_and_wait_slices(0, fused_tc, &fz, &fidx, &fw, &mut out_1);
    let (ma_fused, _) = max_abs_and_rel(&out_1, &out_16);
    assert!(ma_fused <= 1e-5, "fused_p12 auto-T vs 1T mismatch: ma={}", ma_fused);

    // Sparse Tc=1..=8 with <= 28 total pairs (cur_p2_combine_fused) + all-GPU token (*tok_used == 0) + Tc=8 > 28 pairs
    for tc_m in 1usize..=8 {
        let mut sp_idx = vec![-1i32; tc_m * topk];
        let mut active_pairs = 0usize;
        for t in 0..tc_m {
            if tc_m >= 3 && t == 1 {
                continue; // leave token 1 with all-GPU experts (*tok_used == 0)
            }
            for s in 0..3 {
                sp_idx[t * topk + s] = ((t * 5 + s * 3) % fused_n_exp) as i32;
                active_pairs += 1;
            }
        }
        assert!(active_pairs <= 28);
        let mut sp_auto = vec![99.0f32; tc_m * latent];
        let mut sp_1 = vec![88.0f32; tc_m * latent];
        pool_16.submit_and_wait_slices(0, tc_m, &fz[..tc_m * latent], &sp_idx, &fw[..tc_m * topk], &mut sp_auto);
        pool_1.submit_and_wait_slices(0, tc_m, &fz[..tc_m * latent], &sp_idx, &fw[..tc_m * topk], &mut sp_1);
        let (ma_sp, _) = max_abs_and_rel(&sp_1, &sp_auto);
        assert!(ma_sp <= 1e-5, "p2_combine_fused auto-T vs 1T mismatch tc={}: ma={}", tc_m, ma_sp);
        if tc_m >= 3 {
            assert!(sp_auto[latent..2 * latent].iter().all(|&v| v == 0.0));
        }
    }
    // Verify Tc=8 with > 28 total pairs (32 pairs) also matches 1T
    let mut sp_idx_gt28 = vec![0i32; 8 * topk];
    for t in 0..8 {
        for s in 0..topk {
            sp_idx_gt28[t * topk + s] = ((t * 7 + s * 2) % fused_n_exp) as i32;
        }
    }
    let mut out8_auto = vec![0.0f32; 8 * latent];
    let mut out8_1 = vec![0.0f32; 8 * latent];
    pool_16.submit_and_wait_slices(0, 8, &fz[..8 * latent], &sp_idx_gt28, &fw[..8 * topk], &mut out8_auto);
    pool_1.submit_and_wait_slices(0, 8, &fz[..8 * latent], &sp_idx_gt28, &fw[..8 * topk], &mut out8_1);
    let (ma_8, _) = max_abs_and_rel(&out8_1, &out8_auto);
    assert!(ma_8 <= 1e-5, "Tc=8 (>28 pairs) auto-T vs 1T mismatch: ma={}", ma_8);

    drop(pool_16);
    drop(pool_1);
    drop(fused_bodies);
}

#[test]
fn bench_s2k_s3k_16core_gemv_ryzen_9950x() {
    let mut rng = Rng(0x5555_6666_7777_8888);
    let latent = 768usize;
    let inter = 4096usize;
    let n_experts = 160usize; // >270 MB (S2_K) / >400 MB (S3_K) > 64 MiB L3
    let topk = 10usize;
    let clamp_scale = 16.0f32;

    for &(code, name) in &[(F_S2_K, "S2_K"), (F_S3_K, "S3_K")] {
        let mut bodies = Vec::with_capacity(n_experts);
        let mut slots = Vec::with_capacity(n_experts);
        for _ in 0..n_experts {
            let (body, dn_off) = gen_sk_expert(&mut rng, code, latent, inter);
            slots.push(CpuExpertSlot {
                body: body.as_ptr(),
                dn_off,
                aux0: 0,
                aux1: 0,
                body_bytes: body.len() as u32,
                code,
                fwht: true,
                resident: true,
                prefill_gpu_mapped: false,
            });
            bodies.push(body);
        }

        let cfg = CpuExpertPoolConfig {
            n_experts_per_layer: n_experts,
            topk,
            latent,
            inter,
            clamp_scale,
            n_threads: 16,
            use_mmap: false,
            hi_precision: false,
        };
        let pool = unsafe { CpuExpertPool::from_in_memory_slots(slots.clone(), cfg) }.unwrap();
        let bytes_per_expert = bodies[0].len();

        let z_rot = vec![0.25f32; 5 * latent];
        let mut topk_idx = vec![0i32; 5 * topk];
        let topk_w = vec![0.1f32; 5 * topk];
        let mut z_out = vec![0.0f32; 5 * latent];

        // Warmup
        for it in 0..16 {
            for s in 0..topk {
                topk_idx[s] = ((it * topk + s) % n_experts) as i32;
            }
            pool.submit_and_wait_slices(0, 1, &z_rot[..latent], &topk_idx[..topk], &topk_w[..topk], &mut z_out[..latent]);
        }

        // L3-hot working set (16 experts)
        let iters_l3 = 128usize;
        let t_l3 = Instant::now();
        for it in 0..iters_l3 {
            for s in 0..topk {
                topk_idx[s] = ((it * 3 + s) % 16) as i32;
            }
            pool.submit_and_wait_slices(0, 1, &z_rot[..latent], &topk_idx[..topk], &topk_w[..topk], &mut z_out[..latent]);
        }
        let e_l3 = t_l3.elapsed().as_secs_f64();
        let b_l3 = (iters_l3 as f64) * (topk as f64) * (bytes_per_expert as f64);

        // DRAM-streaming working set (160 experts > 64 MiB L3)
        let iters_dram = 128usize;
        let t_dram = Instant::now();
        for it in 0..iters_dram {
            for s in 0..topk {
                topk_idx[s] = ((it * topk + s) % n_experts) as i32;
            }
            pool.submit_and_wait_slices(0, 1, &z_rot[..latent], &topk_idx[..topk], &topk_w[..topk], &mut z_out[..latent]);
        }
        let e_dram = t_dram.elapsed().as_secs_f64();
        let b_dram = (iters_dram as f64) * (topk as f64) * (bytes_per_expert as f64);

        // M=4 spec-verify batch
        let iters_m4 = 64usize;
        let t_m4 = Instant::now();
        for it in 0..iters_m4 {
            for t in 0..4 {
                for s in 0..topk {
                    topk_idx[t * topk + s] = ((it * 7 + t * 3 + s) % n_experts) as i32;
                }
            }
            pool.submit_and_wait_slices(0, 4, &z_rot[..4 * latent], &topk_idx[..4 * topk], &topk_w[..4 * topk], &mut z_out[..4 * latent]);
        }
        let e_m4 = t_m4.elapsed().as_secs_f64();

        println!(
            "[BENCH 16-core {}] L3 M=1: {:.1} us/layer ({:.2} GB/s) | DRAM({:.0}MB) M=1: {:.1} us/layer ({:.2} GB/s) | M=4: {:.1} us/layer ({:.1} us/tok)",
            name,
            (e_l3 / iters_l3 as f64) * 1e6,
            b_l3 / e_l3 / 1e9,
            (n_experts * bytes_per_expert) as f64 / (1024.0 * 1024.0),
            (e_dram / iters_dram as f64) * 1e6,
            b_dram / e_dram / 1e9,
            (e_m4 / iters_m4 as f64) * 1e6,
            (e_m4 / (iters_m4 * 4) as f64) * 1e6,
        );

        // Prefill Tc=512 (343/512 simulated CPU experts -> ~67% pairs on CPU)
        if code == F_S2_K {
            let tc_pf = 512usize;
            let z_pf = vec![0.25f32; tc_pf * latent];
            let mut idx_pf = vec![0i32; tc_pf * topk];
            let w_pf = vec![0.1f32; tc_pf * topk];
            let mut out_pf = vec![0.0f32; tc_pf * latent];
            for t in 0..tc_pf {
                for s in 0..topk {
                    idx_pf[t * topk + s] = ((t * 17 + s * 13) % n_experts) as i32;
                }
            }
            // Warmup
            pool.submit_and_wait_slices(0, tc_pf, &z_pf, &idx_pf, &w_pf, &mut out_pf);
            let t_pf = Instant::now();
            let pf_iters = 5usize;
            for _ in 0..pf_iters {
                pool.submit_and_wait_slices(0, tc_pf, &z_pf, &idx_pf, &w_pf, &mut out_pf);
            }
            let e_pf = t_pf.elapsed().as_secs_f64();
            let sb_z = vec![ActSB::default(); tc_pf * (latent / 256)];
            let mut sb_h = vec![ActSB::default(); tc_pf * topk * (inter / 256)];
            let mut y_pf = vec![0.0f32; tc_pf * topk * latent];
            let pair_tok_tmp: Vec<i32> = (0..10i32).collect();
            let t_p1 = Instant::now();
            unsafe {
                for b_e in 0..n_experts {
                    let b = &bodies[b_e];
                    phase1_sk_fused(
                        code, b.as_ptr(), 0, inter, latent,
                        sb_z.as_ptr() as *const u8, latent / 256,
                        pair_tok_tmp.as_ptr(), 10, false,
                        sb_h.as_mut_ptr() as *mut u8, inter / 256, 0, false, true, clamp_scale,
                    );
                }
            }
            let e_p1_1t = t_p1.elapsed().as_secs_f64();
            let t_p2 = Instant::now();
            unsafe {
                for b_e in 0..n_experts {
                    let b = &bodies[b_e];
                    phase2_sk(
                        code, b.as_ptr().add(pool_dn_off(code, b, latent, inter)), 0, latent, inter,
                        sb_h.as_ptr() as *const u8, inter / 256, 0, 10, false,
                        y_pf.as_mut_ptr(), latent, 0,
                    );
                }
            }
            let e_p2_1t = t_p2.elapsed().as_secs_f64();
            println!(
                "[BENCH 16-core {} Prefill Tc=512] {:.2} ms/layer ({:.2} GB/s across {} unique experts) | 1-thread P1={:.1}ms P2={:.1}ms",
                name,
                (e_pf / pf_iters as f64) * 1000.0,
                (pf_iters as f64 * (n_experts as f64) * (bytes_per_expert as f64)) / e_pf / 1e9,
                n_experts,
                e_p1_1t * 1000.0,
                e_p2_1t * 1000.0,
            );
        }
        assert!(z_out[0].is_finite());
        drop(pool);

        // 14T (default_threads on 9950X) DRAM sparse cold-expert latency for M=4 (8p), M=6 (12p), M=8 (18p)
        let pool_auto = unsafe {
            CpuExpertPool::from_in_memory_slots(
                slots,
                CpuExpertPoolConfig {
                    n_threads: 0,
                    ..cfg
                },
            )
        }
        .unwrap();
        let z_sp = vec![0.25f32; 8 * latent];
        let w_sp = vec![0.1f32; 8 * topk];
        let mut out_sp = vec![0.0f32; 8 * latent];
        let mut idx_sp = vec![-1i32; 8 * topk];
        let mut sp_us = [0.0f64; 3];
        for (ci, &(m_tok, pairs_tot)) in [(4usize, 8usize), (6, 12), (8, 18)].iter().enumerate() {
            let iters_sp = 64usize;
            // Warmup
            for t in 0..m_tok {
                for s in 0..topk {
                    idx_sp[t * topk + s] = -1;
                }
            }
            for p_i in 0..pairs_tot {
                let t = p_i % m_tok;
                let s = p_i / m_tok;
                idx_sp[t * topk + s] = (p_i % n_experts) as i32;
            }
            pool_auto.submit_and_wait_slices(0, m_tok, &z_sp[..m_tok * latent], &idx_sp[..m_tok * topk], &w_sp[..m_tok * topk], &mut out_sp[..m_tok * latent]);
            let t_sp = Instant::now();
            for it in 0..iters_sp {
                for p_i in 0..pairs_tot {
                    let t = p_i % m_tok;
                    let s = p_i / m_tok;
                    idx_sp[t * topk + s] = ((it * 13 + p_i * 7) % n_experts) as i32;
                }
                pool_auto.submit_and_wait_slices(0, m_tok, &z_sp[..m_tok * latent], &idx_sp[..m_tok * topk], &w_sp[..m_tok * topk], &mut out_sp[..m_tok * latent]);
            }
            sp_us[ci] = t_sp.elapsed().as_secs_f64() / (iters_sp as f64) * 1e6;
        }
        println!(
            "[BENCH {}T {} DRAM sparse] M=4(8p): {:.1} us/layer | M=6(12p): {:.1} us/layer | M=8(18p): {:.1} us/layer",
            pool_auto.n_threads(),
            name,
            sp_us[0],
            sp_us[1],
            sp_us[2],
        );
        drop(pool_auto);
        drop(bodies);
    }
}

#[test]
fn test_iter9_prefill_53_s3k_and_225_s2k_14t() {
    let mut rng = Rng(0x2026_1219_0009_1400);
    let latent = 768usize;
    let inter = 4096usize;
    let topk = 10usize;
    let clamp_scale = 16.0f32;

    // 1. Verify exact zero-superblock skip in gemv_m1_sk / dot_r4_m2_nohi (!HI ActSB)
    {
        let ncols = 4096usize;
        let nrows = 64usize;
        let n_sb = ncols / 256;
        let w = gen_sk_weights(&mut rng, F_S2_K, nrows, ncols);
        let mut h_f32 = vec![0.0f32; 2 * ncols];
        for t in 0..2 {
            for s in 0..n_sb {
                if (s & 1) == 0 {
                    for i in 0..256 {
                        h_f32[t * ncols + s * 256 + i] = rng.next_f32(-1.0, 1.0);
                    }
                }
            }
        }
        let mut sb = vec![ActSB::default(); 2 * n_sb];
        let mut q0 = vec![BlockQ8_1_G64::default(); 2 * (ncols / 64)];
        for t in 0..2 {
            prep_act_sb(&h_f32[t * ncols..(t + 1) * ncols], &mut sb[t * n_sb..(t + 1) * n_sb], false);
            scalar::quantize_q8_1_g64(&h_f32[t * ncols..(t + 1) * ncols], &mut q0[t * (ncols / 64)..(t + 1) * (ncols / 64)]);
        }
        for &m_e in &[1usize, 2usize] {
            let mut y_512 = vec![0.0f32; m_e * nrows];
            unsafe {
                phase2_sk(
                    F_S2_K,
                    w.as_ptr(),
                    0,
                    nrows,
                    ncols,
                    sb.as_ptr() as *const u8,
                    n_sb,
                    0,
                    m_e,
                    false,
                    y_512.as_mut_ptr(),
                    nrows,
                    0,
                );
            }
            let row_bytes = n_sb * superblock_bytes(F_S2_K);
            for t in 0..m_e {
                let xq = &q0[t * (ncols / 64)..(t + 1) * (ncols / 64)];
                for r in 0..nrows {
                    let yref = scalar::dot_sk_q8_1_row_scalar(&w[r * row_bytes..(r + 1) * row_bytes], F_S2_K, xq, ncols);
                    let diff = (yref - y_512[t * nrows + r]).abs();
                    assert!(diff <= 1e-4 || diff / yref.abs().max(1.0) <= 2e-5, "zero-sb skip mismatch m_e={} t={} r={}: {} vs {}", m_e, t, r, yref, y_512[t * nrows + r]);
                }
            }
        }
    }

    // 2. Deterministic parity + throughput: 53 S3_K experts @ tc=27 (head_nb=0 fine tail),
    //    and 225 S2_K experts @ tc=304 (head_nb=197 fused head + 28 fine tail), both on 14 threads.
    for &(code, name, n_exp, tc, iters) in &[
        (F_S3_K, "S3_K", 53usize, 27usize, 24usize),
        (F_S2_K, "S2_K", 225usize, 304usize, 8usize),
    ] {
        let mut bodies = Vec::with_capacity(n_exp);
        let mut slots = Vec::with_capacity(n_exp);
        for _ in 0..n_exp {
            let (body, dn_off) = gen_sk_expert(&mut rng, code, latent, inter);
            slots.push(CpuExpertSlot {
                body: body.as_ptr(),
                dn_off,
                aux0: 0,
                aux1: 0,
                body_bytes: body.len() as u32,
                code,
                fwht: true,
                resident: true,
                prefill_gpu_mapped: false,
            });
            bodies.push(body);
        }
        let body_bytes = bodies[0].len();
        let cfg14 = CpuExpertPoolConfig {
            n_experts_per_layer: n_exp,
            topk,
            latent,
            inter,
            clamp_scale,
            n_threads: 14,
            use_mmap: false,
            hi_precision: false,
        };
        let cfg1 = CpuExpertPoolConfig { n_threads: 1, ..cfg14 };
        let pool14 = unsafe { CpuExpertPool::from_in_memory_slots(slots.clone(), cfg14) }.unwrap();
        let pool1 = unsafe { CpuExpertPool::from_in_memory_slots(slots, cfg1) }.unwrap();

        let z: Vec<f32> = (0..tc * latent)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.04)
            .collect();
        let mut idx = vec![0i32; tc * topk];
        let mut seen = vec![false; n_exp];
        for t in 0..tc {
            for s in 0..topk {
                let e = (t * topk + s) % n_exp;
                idx[t * topk + s] = e as i32;
                seen[e] = true;
            }
        }
        assert!(seen.iter().all(|&b| b), "all {} experts must be active", n_exp);
        let w = vec![1.0f32 / (topk as f32); tc * topk];

        let mut out_14a = vec![0.0f32; tc * latent];
        let mut out_14b = vec![0.0f32; tc * latent];
        let mut out_1 = vec![0.0f32; tc * latent];
        pool14.submit_and_wait_slices(0, tc, &z, &idx, &w, &mut out_14a);
        pool14.submit_and_wait_slices(0, tc, &z, &idx, &w, &mut out_14b);
        pool1.submit_and_wait_slices(0, tc, &z, &idx, &w, &mut out_1);

        assert_eq!(out_14a, out_14b, "{} tc={} 14T determinism mismatch", name, tc);
        let (ma, _) = max_abs_and_rel(&out_1, &out_14a);
        assert!(ma <= 1e-5, "{} tc={} 14T vs 1T parity mismatch: ma={}", name, tc, ma);

        // Timed 14T runs
        let t0 = Instant::now();
        for _ in 0..iters {
            pool14.submit_and_wait_slices(0, tc, &z, &idx, &w, &mut out_14a);
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let ms = (elapsed / iters as f64) * 1000.0;
        let uniq_bytes = (n_exp * body_bytes) as f64;
        let eff_gbs = (uniq_bytes * iters as f64) / elapsed / 1e9;
        println!(
            "[ITER9 14T {} n_exp={} tc={}] {:.2} ms/layer ({:.2} GB/s effective across {:.1} MB unique) | ma_vs_1T={:.2e}",
            name,
            n_exp,
            tc,
            ms,
            eff_gbs,
            uniq_bytes / (1024.0 * 1024.0),
            ma,
        );

        drop(pool14);
        drop(pool1);
        drop(bodies);
    }
}

#[test]
fn test_iter10_prefill_mapped_mask_and_p2_combine_widened() {
    let mut rng = Rng(0x2026_1219_0010_0001);
    let latent = 256usize;
    let inter = 256usize;
    let n_moe = 2usize;
    let n_exp = 16usize;
    let topk = 8usize;
    let clamp_scale = 16.0f32;

    let mut bodies = Vec::with_capacity(n_moe * n_exp);
    let mut slots = Vec::with_capacity(n_moe * n_exp);
    for _ in 0..n_moe * n_exp {
        let (body, dn_off) = gen_sk_expert(&mut rng, F_S3_K, latent, inter);
        slots.push(CpuExpertSlot {
            body: body.as_ptr(),
            dn_off,
            aux0: 0,
            aux1: 0,
            body_bytes: body.len() as u32,
            code: F_S3_K,
            fwht: true,
            resident: true,
            prefill_gpu_mapped: false,
        });
        bodies.push(body);
    }

    let cfg = CpuExpertPoolConfig {
        n_experts_per_layer: n_exp,
        topk,
        latent,
        inter,
        clamp_scale,
        n_threads: 0,
        use_mmap: false,
        hi_precision: false,
    };
    let mut pool = unsafe { CpuExpertPool::from_in_memory_slots(slots.clone(), cfg) }.unwrap();
    let pool_1t = unsafe {
        CpuExpertPool::from_in_memory_slots(
            slots,
            CpuExpertPoolConfig { n_threads: 1, ..cfg },
        )
    }
    .unwrap();

    // Mark even experts on layer 1 (global slots 16..32) as prefill_gpu_mapped with min_tc = 16.
    let mut mask = vec![0u8; n_moe * n_exp];
    for e in (0..n_exp).step_by(2) {
        mask[n_exp + e] = 1;
    }
    pool.set_prefill_mapped_mask(&mask, 16);

    // 1. At tc = 8 (< min_tc = 16), ALL experts (including mapped even slots) execute.
    let tc_dec = 8usize;
    let z_dec: Vec<f32> = (0..tc_dec * latent).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
    let mut idx_dec = vec![0i32; tc_dec * topk];
    for t in 0..tc_dec {
        for s in 0..topk {
            idx_dec[t * topk + s] = ((t * 3 + s) % n_exp) as i32;
        }
    }
    let w_dec = vec![0.125f32; tc_dec * topk];
    let mut out_dec = vec![0.0f32; tc_dec * latent];
    let mut ref_dec = vec![0.0f32; tc_dec * latent];
    pool.submit_and_wait_slices(1, tc_dec, &z_dec, &idx_dec, &w_dec, &mut out_dec);
    pool_1t.submit_and_wait_slices(1, tc_dec, &z_dec, &idx_dec, &w_dec, &mut ref_dec);
    let (ma_dec, _) = max_abs_and_rel(&ref_dec, &out_dec);
    assert!(ma_dec <= 1e-5, "tc=8 should NOT skip mapped slots: ma={}", ma_dec);

    // 2. At tc = 27 (>= min_tc = 16), mapped even slots MUST be skipped (matching unmasked pool with -1).
    let tc_pf = 27usize;
    let z_pf: Vec<f32> = (0..tc_pf * latent).map(|i| ((i % 31) as f32 - 15.0) * 0.04).collect();
    let mut idx_pf = vec![0i32; tc_pf * topk];
    let mut idx_pf_odd_only = vec![0i32; tc_pf * topk];
    for t in 0..tc_pf {
        for s in 0..topk {
            let e = (t * 5 + s * 3) % n_exp;
            let e = if t == 26 { (s * 2) % n_exp } else { e };
            idx_pf[t * topk + s] = e as i32;
            idx_pf_odd_only[t * topk + s] = if (e & 1) == 0 { -1 } else { e as i32 };
        }
    }
    let w_pf = vec![0.125f32; tc_pf * topk];
    let mut out_pf = vec![99.0f32; tc_pf * latent];
    let mut ref_pf = vec![88.0f32; tc_pf * latent];
    pool.submit_and_wait_slices(1, tc_pf, &z_pf, &idx_pf, &w_pf, &mut out_pf);
    pool_1t.submit_and_wait_slices(1, tc_pf, &z_pf, &idx_pf_odd_only, &w_pf, &mut ref_pf);
    let (ma_pf, _) = max_abs_and_rel(&ref_pf, &out_pf);
    assert!(ma_pf <= 1e-5, "tc=27 mapped-slot skip mismatch: ma={}", ma_pf);
    assert!(out_pf[26 * latent..27 * latent].iter().all(|&v| v == 0.0), "all-mapped token must zero");

    // 3. Clearing mask with min_tc=0 restores all experts at tc=27.
    pool.set_prefill_mapped_mask(&mask, 0);
    pool.submit_and_wait_slices(1, tc_pf, &z_pf, &idx_pf, &w_pf, &mut out_pf);
    pool_1t.submit_and_wait_slices(1, tc_pf, &z_pf, &idx_pf, &w_pf, &mut ref_pf);
    let (ma_rst, _) = max_abs_and_rel(&ref_pf, &out_pf);
    assert!(ma_rst <= 1e-5, "min_tc=0 restore mismatch: ma={}", ma_rst);

    // 4. All-masked layer at tc=27 returns all zeros cleanly.
    pool.set_prefill_mapped_mask(&vec![1u8; n_moe * n_exp], 16);
    out_pf.fill(77.0);
    pool.submit_and_wait_slices(1, tc_pf, &z_pf, &idx_pf, &w_pf, &mut out_pf);
    assert!(out_pf.iter().all(|&v| v == 0.0));

    // 5. Verify widened p2_combine_fused at tc = 12, total_pairs = 32 (and unfused tc = 12, 48p) vs 1T.
    pool.set_prefill_mapped_mask(&[], 0);
    let tc12 = 12usize;
    let z12: Vec<f32> = (0..tc12 * latent).map(|i| ((i % 17) as f32 - 8.0) * 0.06).collect();
    let w12 = vec![0.25f32; tc12 * topk];
    let mut out12 = vec![0.0f32; tc12 * latent];
    let mut ref12 = vec![0.0f32; tc12 * latent];
    for &pairs_tot in &[32usize, 48usize] {
        let mut idx12 = vec![-1i32; tc12 * topk];
        for p_i in 0..pairs_tot {
            let t = p_i % tc12;
            let s = p_i / tc12;
            idx12[t * topk + s] = ((t * 3 + s * 5) % n_exp) as i32;
        }
        pool.submit_and_wait_slices(0, tc12, &z12, &idx12, &w12, &mut out12);
        pool_1t.submit_and_wait_slices(0, tc12, &z12, &idx12, &w12, &mut ref12);
        let (ma12, _) = max_abs_and_rel(&ref12, &out12);
        assert!(ma12 <= 1e-5, "tc=12 ({}p) mismatch: ma={}", pairs_tot, ma12);
    }

    drop(pool);
    drop(pool_1t);
    drop(bodies);
}

#[test]
fn test_iter11_tc12_14_16_parity() {
    let mut rng = Rng(0x2026_1219_0011_0001);
    let topk = 10usize;
    let clamp_scale = 16.0f32;

    // Parity + 14T determinism for tc = 12, 14, 16 across p2_combine_fused (<= 32p),
    // unfused serial combine (33..=48p), parallel combine (60p), and tc=16 all-GPU token zeroing.
    let latent = 768usize;
    let inter = 256usize;
    let n_exp = 24usize;
    let mut bodies = Vec::with_capacity(n_exp);
    let mut slots = Vec::with_capacity(n_exp);
    for _ in 0..n_exp {
        let (body, dn_off) = gen_sk_expert(&mut rng, F_S3_K, latent, inter);
        slots.push(CpuExpertSlot {
            body: body.as_ptr(),
            dn_off,
            aux0: 0,
            aux1: 0,
            body_bytes: body.len() as u32,
            code: F_S3_K,
            fwht: true,
            resident: true,
            prefill_gpu_mapped: false,
        });
        bodies.push(body);
    }
    let pool14 = unsafe {
        CpuExpertPool::from_in_memory_slots(
            slots.clone(),
            CpuExpertPoolConfig {
                n_experts_per_layer: n_exp,
                topk,
                latent,
                inter,
                clamp_scale,
                n_threads: 14,
                use_mmap: false,
                hi_precision: false,
            },
        )
    }
    .unwrap();
    let pool1 = unsafe {
        CpuExpertPool::from_in_memory_slots(
            slots,
            CpuExpertPoolConfig {
                n_experts_per_layer: n_exp,
                topk,
                latent,
                inter,
                clamp_scale,
                n_threads: 1,
                use_mmap: false,
                hi_precision: false,
            },
        )
    }
    .unwrap();

    let z: Vec<f32> = (0..16 * latent).map(|i| ((i % 29) as f32 - 14.0) * 0.04).collect();
    let w = vec![0.2f32; 16 * topk];
    for &(tc, pairs_tot) in &[
        (12usize, 24usize),
        (12, 32),
        (12, 33),
        (12, 40),
        (12, 48),
        (14, 32),
        (14, 34),
        (14, 48),
        (16, 32),
        (16, 36),
        (16, 48),
        (16, 60),
    ] {
        let mut idx = vec![-1i32; tc * topk];
        for p_i in 0..pairs_tot {
            let mut t = p_i % tc;
            if tc == 16 && t == 7 {
                t = 6; // leave token 7 all-GPU (*tok_used == 0)
            }
            let s = p_i / tc;
            idx[t * topk + s] = ((p_i * 7 + t * 3) % n_exp) as i32;
        }
        let mut out14 = vec![99.0f32; tc * latent];
        let mut out14b = vec![77.0f32; tc * latent];
        let mut out1 = vec![88.0f32; tc * latent];
        pool14.submit_and_wait_slices(0, tc, &z[..tc * latent], &idx, &w[..tc * topk], &mut out14);
        pool14.submit_and_wait_slices(0, tc, &z[..tc * latent], &idx, &w[..tc * topk], &mut out14b);
        pool1.submit_and_wait_slices(0, tc, &z[..tc * latent], &idx, &w[..tc * topk], &mut out1);
        assert_eq!(out14, out14b, "iter11 14T determinism mismatch tc={} pairs={}", tc, pairs_tot);
        let (ma, mr) = max_abs_and_rel(&out1, &out14);
        let out_scale = out1.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(
            ma <= 1e-5 || (out_scale > 0.0 && ma / out_scale <= 1e-6),
            "iter11 parity mismatch tc={} pairs={}: ma={} mr={} out_scale={}",
            tc, pairs_tot, ma, mr, out_scale
        );
        if tc == 16 {
            assert!(out14[7 * latent..8 * latent].iter().all(|&v| v == 0.0));
        }
    }
    drop(pool14);
    drop(pool1);
    drop(bodies);
}

#[test]
fn test_iter16_p2_combine_tc32_and_relaxed_fused_15t() {
    let mut rng = Rng(0x2026_1219_0016_0001);
    let latent = 768usize;
    let inter = 4096usize;
    let topk = 10usize;
    let clamp_scale = 16.0f32;
    let n_exp = 160usize; // >260 MB (S2_K) / >380 MB (S3_K) > 64 MiB L3

    for &(code, name) in &[(F_S2_K, "S2_K"), (F_S3_K, "S3_K")] {
        let mut bodies = Vec::with_capacity(n_exp);
        let mut slots = Vec::with_capacity(n_exp);
        for _ in 0..n_exp {
            let (body, dn_off) = gen_sk_expert(&mut rng, code, latent, inter);
            slots.push(CpuExpertSlot {
                body: body.as_ptr(),
                dn_off,
                aux0: 0,
                aux1: 0,
                body_bytes: body.len() as u32,
                code,
                fwht: true,
                resident: true,
                prefill_gpu_mapped: false,
            });
            bodies.push(body);
        }
        let pool15 = unsafe {
            CpuExpertPool::from_in_memory_slots(
                slots.clone(),
                CpuExpertPoolConfig {
                    n_experts_per_layer: n_exp,
                    topk,
                    latent,
                    inter,
                    clamp_scale,
                    n_threads: 15,
                    use_mmap: false,
                    hi_precision: false,
                },
            )
        }
        .unwrap();
        let pool1 = unsafe {
            CpuExpertPool::from_in_memory_slots(
                slots,
                CpuExpertPoolConfig {
                    n_experts_per_layer: n_exp,
                    topk,
                    latent,
                    inter,
                    clamp_scale,
                    n_threads: 1,
                    use_mmap: false,
                    hi_precision: false,
                },
            )
        }
        .unwrap();

        let z: Vec<f32> = (0..32 * latent)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.04)
            .collect();
        let w = vec![0.1f32; 32 * topk];

        // Cover requested matrix: tc = 10, 12, 27 with n_buckets = 16, 24 and total_pairs = 36, 55
        // (n_buckets=16 hits p2_combine_fused at tc=10/12/27; n_buckets=24, max_m_e<=4 hits relaxed fused_ok on 15T).
        let cases = [
            (10usize, 16usize, 36usize),
            (12usize, 16usize, 36usize),
            (12usize, 24usize, 36usize),
            (27usize, 16usize, 55usize),
            (27usize, 24usize, 55usize),
        ];
        for &(tc, nb, pairs_tot) in &cases {
            let mut idx = vec![-1i32; tc * topk];
            let fill_case = |idx: &mut [i32], it: usize| {
                idx.fill(-1);
                for p_i in 0..pairs_tot {
                    let t = p_i % tc;
                    let s = p_i / tc;
                    let u = p_i % nb;
                    idx[t * topk + s] = ((it * 19 + u) % n_exp) as i32;
                }
            };
            fill_case(&mut idx, 0);
            let mut out15 = vec![99.0f32; tc * latent];
            let mut out15b = vec![77.0f32; tc * latent];
            let mut out1 = vec![88.0f32; tc * latent];
            pool15.submit_and_wait_slices(0, tc, &z[..tc * latent], &idx, &w[..tc * topk], &mut out15);
            pool15.submit_and_wait_slices(0, tc, &z[..tc * latent], &idx, &w[..tc * topk], &mut out15b);
            pool1.submit_and_wait_slices(0, tc, &z[..tc * latent], &idx, &w[..tc * topk], &mut out1);
            assert_eq!(out15, out15b, "iter16 15T determinism fail {} tc={} nb={} p={}", name, tc, nb, pairs_tot);
            let (ma, mr) = max_abs_and_rel(&out1, &out15);
            let out_scale = out1.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            assert!(
                ma <= 1e-5 || (out_scale > 0.0 && ma / out_scale <= 1e-6),
                "iter16 parity fail {} tc={} nb={} p={}: ma={} mr={} out_scale={}",
                name, tc, nb, pairs_tot, ma, mr, out_scale
            );

            // Quick DRAM-cold timing on 15T
            let iters = 48usize;
            for it in 0..8 {
                fill_case(&mut idx, it);
                pool15.submit_and_wait_slices(0, tc, &z[..tc * latent], &idx, &w[..tc * topk], &mut out15);
            }
            let t0 = Instant::now();
            for it in 0..iters {
                fill_case(&mut idx, it);
                pool15.submit_and_wait_slices(0, tc, &z[..tc * latent], &idx, &w[..tc * topk], &mut out15);
            }
            let us = t0.elapsed().as_secs_f64() / (iters as f64) * 1e6;
            let uniq_b = (nb * bodies[0].len()) as f64;
            println!(
                "[IT16 15T {} tc={} nb={} pairs={}] {:.1} us/layer ({:.2} GB/s) | ma={:.2e}",
                name, tc, nb, pairs_tot, us, uniq_b / (us / 1e6) / 1e9, ma
            );
        }

        // Also check tc=32 boundary (max_m_e = 32 on expert 0)
        let tc32 = 32usize;
        let mut idx32 = vec![-1i32; tc32 * topk];
        for t in 0..tc32 {
            idx32[t * topk] = 0; // expert 0 gets m_e = 32
            idx32[t * topk + 1] = ((t % 4) + 4) as i32;
        }
        let mut out32 = vec![99.0f32; tc32 * latent];
        let mut out32_1 = vec![88.0f32; tc32 * latent];
        pool15.submit_and_wait_slices(0, tc32, &z, &idx32, &w, &mut out32);
        pool1.submit_and_wait_slices(0, tc32, &z, &idx32, &w, &mut out32_1);
        let (ma32, mr32) = max_abs_and_rel(&out32_1, &out32);
        let os32 = out32_1.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(
            ma32 <= 1e-5 || (os32 > 0.0 && ma32 / os32 <= 1e-6),
            "iter16 tc=32 parity fail {}: ma={} mr={} os={}",
            name, ma32, mr32, os32
        );

        drop(pool15);
        drop(pool1);
        drop(bodies);
    }
}
