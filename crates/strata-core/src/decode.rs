//! Scalar reference decoders (`S_K`, `MXFP4`, `FWHT64`, `Q8_ROW`/`F32`/`BF16`/`F16`)
//! matching `sk_codecs.cpp`, `nemo_cpu_experts.cpp`, and `nemo_engine.hip.cpp`.

use crate::fmt::{WFmt, NUM_SUB, QK_S, SUB_G};

#[rustfmt::skip]
const S125_CODEBOOK: [[i8; 4]; 32] = [
    [-1, -1, -1, -1], [-1, -1, -1,  1], [-1, -1,  1, -1], [-1, -1,  1,  1],
    [-1,  1, -1, -1], [-1,  1, -1,  1], [-1,  1,  1, -1], [-1,  1,  1,  1],
    [ 1, -1, -1, -1], [ 1, -1, -1,  1], [ 1, -1,  1, -1], [ 1, -1,  1,  1],
    [ 1,  1, -1, -1], [ 1,  1, -1,  1], [ 1,  1,  1, -1], [ 1,  1,  1,  1],
    [ 2,  0,  0,  0], [-2,  0,  0,  0], [ 0,  2,  0,  0], [ 0, -2,  0,  0],
    [ 0,  0,  2,  0], [ 0,  0, -2,  0], [ 0,  0,  0,  2], [ 0,  0,  0, -2],
    [ 0,  0,  0,  0], [ 2,  2,  0,  0], [-2, -2,  0,  0], [ 0,  0,  2,  2],
    [ 0,  0, -2, -2], [ 2, -2,  0,  0], [ 0,  0,  2, -2], [ 2,  0,  2,  0],
];

const T5_DECODE: [[i8; 5]; 256] = {
    let mut tab = [[0i8; 5]; 256];
    let mut b = 0usize;
    while b < 243 {
        let mut x = b;
        let mut j = 0usize;
        while j < 5 {
            tab[b][j] = (x % 3) as i8 - 1;
            x /= 3;
            j += 1;
        }
        b += 1;
    }
    tab
};

#[rustfmt::skip]
const E2M1_LUT: [f32; 16] = [
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
pub fn fp16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let f = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 127u32 - 14;
            let mut m = mant;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F800000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f)
}

#[inline]
pub fn f32_to_fp16(f: f32) -> u16 {
    let scale_to_inf = f32::from_bits(0x7780_0000);
    let scale_to_zero = f32::from_bits(0x0880_0000);
    let mut base = (f.abs() * scale_to_inf) * scale_to_zero;
    let w = f.to_bits();
    let shl1_w = w.wrapping_add(w);
    let sign = w & 0x8000_0000;
    let mut bias = shl1_w & 0xFF00_0000;
    if bias < 0x7100_0000 {
        bias = 0x7100_0000;
    }
    base = f32::from_bits((bias >> 1) + 0x0780_0000) + base;
    let bits = base.to_bits();
    let exp_bits = (bits >> 13) & 0x0000_7C00;
    let mantissa_bits = bits & 0x0000_0FFF;
    let nonsign = exp_bits + mantissa_bits;
    ((sign >> 16) | if shl1_w > 0xFF00_0000 { 0x7E00 } else { nonsign }) as u16
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 255 {
        0.0
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

/// Normalized 64-wide Block Walsh-Hadamard Transform (`H64 / 8`) in-place.
pub fn fwht64_inplace(x: &mut [f32]) -> Result<(), String> {
    if x.len() % 64 != 0 {
        return Err(format!(
            "fwht64_inplace requires length divisible by 64, got {}",
            x.len()
        ));
    }
    const INV8: f32 = 0.125;
    for blk in x.chunks_exact_mut(64) {
        let mut len = 1usize;
        while len < 64 {
            let step = len << 1;
            let mut i = 0usize;
            while i < 64 {
                for j in 0..len {
                    let u = blk[i + j];
                    let v = blk[i + j + len];
                    blk[i + j] = u + v;
                    blk[i + j + len] = u - v;
                }
                i += step;
            }
            len <<= 1;
        }
        for v in blk.iter_mut() {
            *v *= INV8;
        }
    }
    Ok(())
}

/// Normalized 64-wide Block Walsh-Hadamard Transform (`H64 / 8`) out-of-place.
pub fn fwht64_f32(inp: &[f32], out: &mut [f32]) -> Result<(), String> {
    if inp.len() != out.len() {
        return Err(format!(
            "fwht64_f32 slice length mismatch ({} vs {})",
            inp.len(),
            out.len()
        ));
    }
    out.copy_from_slice(inp);
    fwht64_inplace(out)
}

fn unpack_s2k_sb(pl: &[u8], q: &mut [u8; QK_S]) {
    for i in 0..64 {
        let b = pl[i];
        q[4 * i] = b & 0x03;
        q[4 * i + 1] = (b >> 2) & 0x03;
        q[4 * i + 2] = (b >> 4) & 0x03;
        q[4 * i + 3] = (b >> 6) & 0x03;
    }
}

fn unpack_s3k_sb(pl: &[u8], q: &mut [u8; QK_S]) {
    unpack_s2k_sb(&pl[..64], q);
    let p_hi = &pl[64..96];
    for (i, &h) in p_hi.iter().enumerate() {
        for b in 0..8 {
            q[8 * i + b] |= ((h >> b) & 1) << 2;
        }
    }
}

fn unpack_s4k_sb(pl: &[u8], q: &mut [u8; QK_S]) {
    for i in 0..128 {
        let b = pl[i];
        q[2 * i] = b & 0x0F;
        q[2 * i + 1] = (b >> 4) & 0x0F;
    }
}

fn unpack_s5k_sb(pl: &[u8], q: &mut [u8; QK_S]) {
    unpack_s4k_sb(&pl[..128], q);
    let p_hi = &pl[128..160];
    for (i, &h) in p_hi.iter().enumerate() {
        for b in 0..8 {
            q[8 * i + b] |= ((h >> b) & 1) << 4;
        }
    }
}

fn unpack_s6k_sb(pl: &[u8], q: &mut [u8; QK_S]) {
    unpack_s4k_sb(&pl[..128], q);
    let p_hi = &pl[128..192];
    for (i, &h) in p_hi.iter().enumerate() {
        q[4 * i] |= (h & 0x03) << 4;
        q[4 * i + 1] |= ((h >> 2) & 0x03) << 4;
        q[4 * i + 2] |= ((h >> 4) & 0x03) << 4;
        q[4 * i + 3] |= ((h >> 6) & 0x03) << 4;
    }
}

fn unpack_s15_sb(pl: &[u8], q: &mut [i8; QK_S]) {
    for i in 0..51 {
        let t = T5_DECODE[pl[i] as usize];
        q[5 * i] = t[0];
        q[5 * i + 1] = t[1];
        q[5 * i + 2] = t[2];
        q[5 * i + 3] = t[3];
        q[5 * i + 4] = t[4];
    }
    q[255] = T5_DECODE[pl[51] as usize][0];
}

fn unpack_s125_sb(pl: &[u8], q: &mut [i8; QK_S], fine: &mut [f32; 4]) {
    for g in 0..8 {
        let p = &pl[g * 5..g * 5 + 5];
        let bits40 = (p[0] as u64)
            | ((p[1] as u64) << 8)
            | ((p[2] as u64) << 16)
            | ((p[3] as u64) << 24)
            | ((p[4] as u64) << 32);
        for j in 0..8 {
            let idx = ((bits40 >> (5 * j)) & 0x1F) as usize;
            let c = S125_CODEBOOK[idx];
            let base = (g * 8 + j) * 4;
            q[base] = c[0];
            q[base + 1] = c[1];
            q[base + 2] = c[2];
            q[base + 3] = c[3];
        }
    }
    let f0 = pl[40];
    let f1 = pl[41];
    fine[0] = 0.5 + (f0 & 0x0F) as f32 / 15.0;
    fine[1] = 0.5 + ((f0 >> 4) & 0x0F) as f32 / 15.0;
    fine[2] = 0.5 + (f1 & 0x0F) as f32 / 15.0;
    fine[3] = 0.5 + ((f1 >> 4) & 0x0F) as f32 / 15.0;
}

/// Scalar reference dequantization of `out.len()` weights (must be divisible by 256)
/// from `.strata` v1.0 `S_K` wire bytes matching `strata::quant::sk::dequant_sk_row`.
pub fn dequant_sk_row(raw: &[u8], fmt: WFmt, out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    if n % QK_S != 0 {
        return Err(format!(
            "dequant_sk_row requires output length divisible by {QK_S}, got {n}"
        ));
    }
    let sb_b = fmt.sk_superblock_bytes();
    if sb_b == 0 {
        return Err(format!("Format {} is not an S_K codec", fmt.name()));
    }
    let n_sb = n / QK_S;
    if raw.len() < n_sb * sb_b {
        return Err(format!(
            "dequant_sk_row input too short ({} < {} bytes)",
            raw.len(),
            n_sb * sb_b
        ));
    }

    for s in 0..n_sb {
        let blk = &raw[s * sb_b..(s + 1) * sb_b];
        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let u = &blk[2..6];
        let pl = &blk[6..];
        let dst = &mut out[s * QK_S..(s + 1) * QK_S];

        match fmt {
            WFmt::S8_K => {
                for g in 0..NUM_SUB {
                    let eff = d * (u[g] as f32 / 255.0);
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = (pl[g * SUB_G + i] as i8 as f32) * eff;
                    }
                }
            }
            WFmt::S1_5 => {
                let mut q = [0i8; QK_S];
                unpack_s15_sb(pl, &mut q);
                for g in 0..NUM_SUB {
                    let eff = d * (u[g] as f32 / 255.0);
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = (q[g * SUB_G + i] as f32) * eff;
                    }
                }
            }
            WFmt::S1_25 => {
                let mut q = [0i8; QK_S];
                let mut fine = [0.0f32; 4];
                unpack_s125_sb(pl, &mut q, &mut fine);
                for g in 0..NUM_SUB {
                    let eff = d * (u[g] as f32 / 255.0) * fine[g];
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = (q[g * SUB_G + i] as f32) * eff;
                    }
                }
            }
            WFmt::S2_K | WFmt::S3_K | WFmt::S4_K | WFmt::S5_K | WFmt::S6_K => {
                let mut q = [0u8; QK_S];
                let half = match fmt {
                    WFmt::S2_K => {
                        unpack_s2k_sb(pl, &mut q);
                        1.5f32
                    }
                    WFmt::S3_K => {
                        unpack_s3k_sb(pl, &mut q);
                        3.5f32
                    }
                    WFmt::S4_K => {
                        unpack_s4k_sb(pl, &mut q);
                        7.5f32
                    }
                    WFmt::S5_K => {
                        unpack_s5k_sb(pl, &mut q);
                        15.5f32
                    }
                    WFmt::S6_K => {
                        unpack_s6k_sb(pl, &mut q);
                        31.5f32
                    }
                    _ => unreachable!(),
                };
                for g in 0..NUM_SUB {
                    let eff = d * (u[g] as f32 / 255.0);
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = (q[g * SUB_G + i] as f32 - half) * eff;
                    }
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

/// Scalar reference decoder for OCP planar MXFP4 (`w_u8` packed E2M1 nibbles, `s_u8` UE8M0 scales).
pub fn dequant_mxfp4_row(w_u8: &[u8], s_u8: &[u8], out: &mut [f32]) -> Result<(), String> {
    let k = out.len();
    if k % 32 != 0 {
        return Err(format!(
            "dequant_mxfp4_row requires length divisible by 32, got {k}"
        ));
    }
    let nblk = k >> 5;
    if w_u8.len() < nblk * 16 {
        return Err(format!(
            "dequant_mxfp4_row weights too short ({} < {})",
            w_u8.len(),
            nblk * 16
        ));
    }
    if s_u8.len() < nblk {
        return Err(format!(
            "dequant_mxfp4_row scales too short ({} < {})",
            s_u8.len(),
            nblk
        ));
    }
    for b in 0..nblk {
        let sc = ue8m0_to_f32(s_u8[b]);
        for j in 0..16 {
            let by = w_u8[b * 16 + j];
            out[b * 32 + 2 * j] = E2M1_LUT[(by & 0x0F) as usize] * sc;
            out[b * 32 + 2 * j + 1] = E2M1_LUT[((by >> 4) & 0x0F) as usize] * sc;
        }
    }
    Ok(())
}

/// Host embedding lookup decoder supporting `Q8_ROW`, `F32`, `BF16`, `F16`, and `S_K`.
pub fn decode_embedding_rows(
    w: &[u8],
    fmt: WFmt,
    vocab_size: usize,
    dim: usize,
    ids: &[i32],
    out: &mut [f32],
) -> Result<(), String> {
    if out.len() < ids.len() * dim {
        return Err(format!(
            "decode_embedding_rows output buffer too small ({} < {})",
            out.len(),
            ids.len() * dim
        ));
    }
    if dim == 0 || ids.is_empty() {
        return Ok(());
    }

    match fmt {
        WFmt::Q8Row => {
            let scales_bytes = vocab_size * 4;
            let need = scales_bytes + vocab_size * dim;
            if w.len() < need {
                return Err(format!(
                    "Q8_ROW embedding buffer too small ({} < {need})",
                    w.len()
                ));
            }
            for (t, &id_i32) in ids.iter().enumerate() {
                if id_i32 < 0 || (id_i32 as usize) >= vocab_size {
                    return Err(format!(
                        "Embedding token id {id_i32} out of bounds [0..{vocab_size})"
                    ));
                }
                let id = id_i32 as usize;
                let sc = f32::from_le_bytes(w[id * 4..(id + 1) * 4].try_into().unwrap());
                let rq = &w[scales_bytes + id * dim..scales_bytes + (id + 1) * dim];
                let dst = &mut out[t * dim..(t + 1) * dim];
                for d in 0..dim {
                    dst[d] = (rq[d] as i8 as f32) * sc;
                }
            }
        }
        WFmt::F32 => {
            let row_bytes = dim * 4;
            for (t, &id_i32) in ids.iter().enumerate() {
                if id_i32 < 0 || (vocab_size > 0 && (id_i32 as usize) >= vocab_size) {
                    return Err(format!("Embedding token id {id_i32} out of bounds"));
                }
                let id = id_i32 as usize;
                let off = id * row_bytes;
                if off + row_bytes > w.len() {
                    return Err("F32 embedding read out of bounds".to_string());
                }
                let dst = &mut out[t * dim..(t + 1) * dim];
                for d in 0..dim {
                    let b = &w[off + d * 4..off + (d + 1) * 4];
                    dst[d] = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
        WFmt::BF16 => {
            let row_bytes = dim * 2;
            for (t, &id_i32) in ids.iter().enumerate() {
                if id_i32 < 0 || (vocab_size > 0 && (id_i32 as usize) >= vocab_size) {
                    return Err(format!("Embedding token id {id_i32} out of bounds"));
                }
                let id = id_i32 as usize;
                let off = id * row_bytes;
                if off + row_bytes > w.len() {
                    return Err("BF16 embedding read out of bounds".to_string());
                }
                let dst = &mut out[t * dim..(t + 1) * dim];
                for d in 0..dim {
                    let b = &w[off + d * 2..off + (d + 1) * 2];
                    dst[d] = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                }
            }
        }
        WFmt::F16 => {
            let row_bytes = dim * 2;
            for (t, &id_i32) in ids.iter().enumerate() {
                if id_i32 < 0 || (vocab_size > 0 && (id_i32 as usize) >= vocab_size) {
                    return Err(format!("Embedding token id {id_i32} out of bounds"));
                }
                let id = id_i32 as usize;
                let off = id * row_bytes;
                if off + row_bytes > w.len() {
                    return Err("F16 embedding read out of bounds".to_string());
                }
                let dst = &mut out[t * dim..(t + 1) * dim];
                for d in 0..dim {
                    let b = &w[off + d * 2..off + (d + 1) * 2];
                    dst[d] = fp16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                }
            }
        }
        WFmt::S1_25
        | WFmt::S1_5
        | WFmt::S2_K
        | WFmt::S3_K
        | WFmt::S4_K
        | WFmt::S5_K
        | WFmt::S6_K
        | WFmt::S8_K => {
            if dim % QK_S != 0 {
                return Err(format!(
                    "S_K embedding requires dim divisible by {QK_S}, got {dim}"
                ));
            }
            let row_bytes = (dim / QK_S) * fmt.sk_superblock_bytes();
            for (t, &id_i32) in ids.iter().enumerate() {
                if id_i32 < 0 || (vocab_size > 0 && (id_i32 as usize) >= vocab_size) {
                    return Err(format!("Embedding token id {id_i32} out of bounds"));
                }
                let id = id_i32 as usize;
                let off = id * row_bytes;
                if off + row_bytes > w.len() {
                    return Err("S_K embedding read out of bounds".to_string());
                }
                dequant_sk_row(
                    &w[off..off + row_bytes],
                    fmt,
                    &mut out[t * dim..(t + 1) * dim],
                )?;
            }
        }
        WFmt::MXFP4 => {
            return Err("MXFP4 is not supported as an embedding table format".to_string());
        }
    }
    Ok(())
}
