use core::ptr;
use crate::{
    BlockQ8_1_G64, F_BF16, F_F16, F_F32, F_Q8ROW, F_S1_25, F_S1_5, F_S2_K, F_S3_K, F_S4_K, F_S5_K,
    F_S6_K, F_S8_K, QK_S, SUB_G, NUM_SUB, superblock_bytes,
};

pub const S125_CODEBOOK: [[i8; 4]; 32] = [
    [-1, -1, -1, -1], [-1, -1, -1,  1], [-1, -1,  1, -1], [-1, -1,  1,  1],
    [-1,  1, -1, -1], [-1,  1, -1,  1], [-1,  1,  1, -1], [-1,  1,  1,  1],
    [ 1, -1, -1, -1], [ 1, -1, -1,  1], [ 1, -1,  1, -1], [ 1, -1,  1,  1],
    [ 1,  1, -1, -1], [ 1,  1, -1,  1], [ 1,  1,  1, -1], [ 1,  1,  1,  1],
    [ 2,  0,  0,  0], [-2,  0,  0,  0], [ 0,  2,  0,  0], [ 0, -2,  0,  0],
    [ 0,  0,  2,  0], [ 0,  0, -2,  0], [ 0,  0,  0,  2], [ 0,  0,  0, -2],
    [ 0,  0,  0,  0], [ 2,  2,  0,  0], [-2, -2,  0,  0], [ 0,  0,  2,  2],
    [ 0,  0, -2, -2], [ 2, -2,  0,  0], [ 0,  0,  2, -2], [ 2,  0,  2,  0],
];

pub const E2M1_LUT: [f32; 16] = [
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const fn build_trit5_table() -> [[i8; 5]; 256] {
    let mut t = [[0i8; 5]; 256];
    let mut b = 0usize;
    while b < 243 {
        let mut x = b;
        let mut j = 0usize;
        while j < 5 {
            t[b][j] = ((x % 3) as i8) - 1;
            x /= 3;
            j += 1;
        }
        b += 1;
    }
    t
}

pub static TRIT5_TABLE: [[i8; 5]; 256] = build_trit5_table();

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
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
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f)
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

#[inline]
pub fn unpack_s2k_sb(pl: &[u8], q: &mut [u8; 256]) {
    for i in 0..64 {
        let b = pl[i];
        q[4 * i] = b & 0x03;
        q[4 * i + 1] = (b >> 2) & 0x03;
        q[4 * i + 2] = (b >> 4) & 0x03;
        q[4 * i + 3] = (b >> 6) & 0x03;
    }
}

#[inline]
pub fn unpack_s3k_sb(pl: &[u8], q: &mut [u8; 256]) {
    unpack_s2k_sb(pl, q);
    let p_hi = &pl[64..96];
    for (i, &h) in p_hi.iter().enumerate() {
        for b in 0..8 {
            q[8 * i + b] |= ((h >> b) & 1) << 2;
        }
    }
}

#[inline]
pub fn unpack_s4k_sb(pl: &[u8], q: &mut [u8; 256]) {
    for i in 0..128 {
        let b = pl[i];
        q[2 * i] = b & 0x0F;
        q[2 * i + 1] = (b >> 4) & 0x0F;
    }
}

#[inline]
pub fn unpack_s5k_sb(pl: &[u8], q: &mut [u8; 256]) {
    unpack_s4k_sb(pl, q);
    let p_hi = &pl[128..160];
    for (i, &h) in p_hi.iter().enumerate() {
        for b in 0..8 {
            q[8 * i + b] |= ((h >> b) & 1) << 4;
        }
    }
}

#[inline]
pub fn unpack_s6k_sb(pl: &[u8], q: &mut [u8; 256]) {
    unpack_s4k_sb(pl, q);
    let p_hi = &pl[128..192];
    for (i, &h) in p_hi.iter().enumerate() {
        q[4 * i] |= (h & 0x03) << 4;
        q[4 * i + 1] |= ((h >> 2) & 0x03) << 4;
        q[4 * i + 2] |= ((h >> 4) & 0x03) << 4;
        q[4 * i + 3] |= ((h >> 6) & 0x03) << 4;
    }
}

#[inline]
pub fn unpack_s15_sb(pl: &[u8], q: &mut [i8; 256]) {
    for i in 0..51 {
        let t = &TRIT5_TABLE[pl[i] as usize];
        q[5 * i] = t[0];
        q[5 * i + 1] = t[1];
        q[5 * i + 2] = t[2];
        q[5 * i + 3] = t[3];
        q[5 * i + 4] = t[4];
    }
    q[255] = TRIT5_TABLE[pl[51] as usize][0];
}

#[inline]
pub fn unpack_s125_sb(pl: &[u8], q: &mut [i8; 256], fine: &mut [f32; 4]) {
    for g in 0..8 {
        let p = &pl[g * 5..g * 5 + 5];
        let bits40 = (p[0] as u64)
            | ((p[1] as u64) << 8)
            | ((p[2] as u64) << 16)
            | ((p[3] as u64) << 24)
            | ((p[4] as u64) << 32);
        for j in 0..8 {
            let idx = ((bits40 >> (5 * j)) & 0x1F) as usize;
            let c = &S125_CODEBOOK[idx];
            let base = (g * 8 + j) * 4;
            q[base] = c[0];
            q[base + 1] = c[1];
            q[base + 2] = c[2];
            q[base + 3] = c[3];
        }
    }
    let f0 = pl[40];
    let f1 = pl[41];
    fine[0] = 0.5 + ((f0 & 0x0F) as f32) / 15.0;
    fine[1] = 0.5 + (((f0 >> 4) & 0x0F) as f32) / 15.0;
    fine[2] = 0.5 + ((f1 & 0x0F) as f32) / 15.0;
    fine[3] = 0.5 + (((f1 >> 4) & 0x0F) as f32) / 15.0;
}

pub fn quantize_q8_1_g64(x: &[f32], out: &mut [BlockQ8_1_G64]) {
    let nb = x.len() / SUB_G;
    debug_assert!(x.len() % SUB_G == 0 && out.len() >= nb);
    for b in 0..nb {
        let xb = &x[b * SUB_G..(b + 1) * SUB_G];
        let mut amax = 0.0f32;
        for &v in xb {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0f32;
        let inv = if d > 0.0 { 1.0f32 / d } else { 0.0f32 };
        let mut sum = 0i32;
        for i in 0..SUB_G {
            let v = (xb[i] * inv).round_ties_even() as i32;
            let vc = v.clamp(-127, 127);
            out[b].qs[i] = vc as i8;
            sum += vc;
        }
        out[b].d = d;
        out[b].s = d * (sum as f32);
    }
}

pub fn quantize_q8_1_2term(x: &[f32], q0: &mut [BlockQ8_1_G64], q1: &mut [BlockQ8_1_G64]) {
    let nb = x.len() / SUB_G;
    quantize_q8_1_g64(x, q0);
    let mut res = [0.0f32; SUB_G];
    for b in 0..nb {
        let d0 = q0[b].d;
        for i in 0..SUB_G {
            res[i] = x[b * SUB_G + i] - d0 * (q0[b].qs[i] as f32);
        }
        quantize_q8_1_g64(&res, &mut q1[b..b + 1]);
    }
}

pub fn fwht64_f32_scalar(input: &[f32], output: &mut [f32]) {
    let nb = input.len() / 64;
    debug_assert!(input.len() % 64 == 0 && output.len() >= input.len());
    const INV8: f32 = 0.125;
    for b in 0..nb {
        let mut tmp = [0.0f32; 64];
        tmp.copy_from_slice(&input[b * 64..(b + 1) * 64]);
        let mut len = 1usize;
        while len < 64 {
            let step = len << 1;
            let mut i = 0usize;
            while i < 64 {
                for j in 0..len {
                    let u = tmp[i + j];
                    let v = tmp[i + j + len];
                    tmp[i + j] = u + v;
                    tmp[i + j + len] = u - v;
                }
                i += step;
            }
            len <<= 1;
        }
        let dst = &mut output[b * 64..(b + 1) * 64];
        for i in 0..64 {
            dst[i] = tmp[i] * INV8;
        }
    }
}

pub fn clamped_relu2_f32_scalar(input: &[f32], output: &mut [f32], clamp_scale: f32) {
    let inv_c = 1.0f32 / clamp_scale;
    for (&x, y) in input.iter().zip(output.iter_mut()) {
        let t = clamp_scale * (x * inv_c).tanh();
        let r = if t > 0.0 { t } else { 0.0 };
        *y = r * r;
    }
}

pub fn dequant_sk_row_scalar(raw: &[u8], code: i32, out: &mut [f32]) {
    let n = out.len();
    let n_sb = n / QK_S;
    let sb_b = superblock_bytes(code);
    if sb_b == 0 {
        return;
    }
    for s in 0..n_sb {
        let blk = &raw[s * sb_b..(s + 1) * sb_b];
        let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
        let d_val = f16_to_f32(d_bits);
        let u = &blk[2..6];
        let pl = &blk[6..];
        let dst = &mut out[s * QK_S..(s + 1) * QK_S];

        match code {
            F_S8_K => {
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0);
                    for i in 0..SUB_G {
                        let q = pl[g * SUB_G + i] as i8;
                        dst[g * SUB_G + i] = (q as f32) * eff;
                    }
                }
            }
            F_S1_5 => {
                let mut q = [0i8; 256];
                unpack_s15_sb(pl, &mut q);
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0);
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = (q[g * SUB_G + i] as f32) * eff;
                    }
                }
            }
            F_S1_25 => {
                let mut q = [0i8; 256];
                let mut fine = [0.0f32; 4];
                unpack_s125_sb(pl, &mut q, &mut fine);
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0) * fine[g];
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = (q[g * SUB_G + i] as f32) * eff;
                    }
                }
            }
            _ => {
                let mut q = [0u8; 256];
                let half = match code {
                    F_S2_K => { unpack_s2k_sb(pl, &mut q); 1.5f32 }
                    F_S3_K => { unpack_s3k_sb(pl, &mut q); 3.5f32 }
                    F_S4_K => { unpack_s4k_sb(pl, &mut q); 7.5f32 }
                    F_S5_K => { unpack_s5k_sb(pl, &mut q); 15.5f32 }
                    F_S6_K => { unpack_s6k_sb(pl, &mut q); 31.5f32 }
                    _ => return,
                };
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0);
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = ((q[g * SUB_G + i] as f32) - half) * eff;
                    }
                }
            }
        }
    }
}

#[inline]
fn dot_u8_i8_64_scalar(w: &[u8], x: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..64 {
        s += (w[i] as i32) * (x[i] as i32);
    }
    s
}

#[inline]
fn dot_i8_i8_64_scalar(w: &[i8], x: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..64 {
        s += (w[i] as i32) * (x[i] as i32);
    }
    s
}

pub fn dot_sk_q8_1_row_scalar(raw: &[u8], code: i32, x: &[BlockQ8_1_G64], n: usize) -> f32 {
    let n_sb = n / QK_S;
    let sb_b = superblock_bytes(code);
    if sb_b == 0 {
        return 0.0;
    }
    let mut total = 0.0f32;
    for s in 0..n_sb {
        let blk = &raw[s * sb_b..(s + 1) * sb_b];
        let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
        let d_val = f16_to_f32(d_bits);
        let u = &blk[2..6];
        let pl = &blk[6..];
        let xb = &x[s * NUM_SUB..];

        match code {
            F_S8_K => {
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0);
                    let mut isum = 0i32;
                    for i in 0..SUB_G {
                        isum += (pl[g * SUB_G + i] as i8 as i32) * (xb[g].qs[i] as i32);
                    }
                    total += eff * xb[g].d * (isum as f32);
                }
            }
            F_S1_5 => {
                let mut q = [0i8; 256];
                unpack_s15_sb(pl, &mut q);
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0);
                    let isum = dot_i8_i8_64_scalar(&q[g * SUB_G..(g + 1) * SUB_G], &xb[g].qs);
                    total += eff * xb[g].d * (isum as f32);
                }
            }
            F_S1_25 => {
                let mut q = [0i8; 256];
                let mut fine = [0.0f32; 4];
                unpack_s125_sb(pl, &mut q, &mut fine);
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0) * fine[g];
                    let isum = dot_i8_i8_64_scalar(&q[g * SUB_G..(g + 1) * SUB_G], &xb[g].qs);
                    total += eff * xb[g].d * (isum as f32);
                }
            }
            _ => {
                let mut q = [0u8; 256];
                let half = match code {
                    F_S2_K => { unpack_s2k_sb(pl, &mut q); 1.5f32 }
                    F_S3_K => { unpack_s3k_sb(pl, &mut q); 3.5f32 }
                    F_S4_K => { unpack_s4k_sb(pl, &mut q); 7.5f32 }
                    F_S5_K => { unpack_s5k_sb(pl, &mut q); 15.5f32 }
                    F_S6_K => { unpack_s6k_sb(pl, &mut q); 31.5f32 }
                    _ => return 0.0,
                };
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0);
                    let isum = dot_u8_i8_64_scalar(&q[g * SUB_G..(g + 1) * SUB_G], &xb[g].qs);
                    total += eff * (xb[g].d * (isum as f32) - half * xb[g].s);
                }
            }
        }
    }
    total
}

pub unsafe fn gemm_sk_q8_1_raw(
    weights: *const u8,
    code: i32,
    xs: *const BlockQ8_1_G64,
    out: *mut f32,
    nrows: usize,
    ncols: usize,
    m: usize,
    use_avx512: bool,
) {
    let n_sb = ncols / QK_S;
    let sb_b = superblock_bytes(code);
    if sb_b == 0 {
        return;
    }
    let row_bytes = n_sb * sb_b;
    let x_stride = ncols / SUB_G;

    let mut t0 = 0usize;
    while t0 < m {
        let m_tile = (m - t0).min(16);
        for r in 0..nrows {
            let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
            if m_tile == 1 {
                let x_slice = std::slice::from_raw_parts(xs.add(t0 * x_stride), n_sb * NUM_SUB);
                let val = if use_avx512 {
                    crate::k512::dot_sk_q8_1_row_avx512(row, code, x_slice, ncols)
                } else {
                    dot_sk_q8_1_row_scalar(row, code, x_slice, ncols)
                };
                *out.add(t0 * nrows + r) = val;
                continue;
            }
            let mut acc = [0.0f32; 16];
            for s in 0..n_sb {
                let blk = &row[s * sb_b..(s + 1) * sb_b];
                let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                let d_val = f16_to_f32(d_bits);
                let u = &blk[2..6];
                let pl = &blk[6..];

                if code == F_S8_K {
                    let q = pl.as_ptr() as *const i8;
                    for g in 0..NUM_SUB {
                        let eff = d_val * ((u[g] as f32) / 255.0);
                        let qg = q.add(g * SUB_G);
                        for t in 0..m_tile {
                            let xb = &*xs.add((t0 + t) * x_stride + s * NUM_SUB + g);
                            let isum = if use_avx512 {
                                crate::k512::dot_i8_i8_64_avx512(qg, xb.qs.as_ptr())
                            } else {
                                dot_i8_i8_64_scalar(std::slice::from_raw_parts(qg, 64), &xb.qs)
                            };
                            acc[t] += eff * xb.d * (isum as f32);
                        }
                    }
                } else if code == F_S1_5 || code == F_S1_25 {
                    let mut q = [0i8; 256];
                    let mut fine = [1.0f32; 4];
                    if code == F_S1_5 {
                        unpack_s15_sb(pl, &mut q);
                    } else {
                        unpack_s125_sb(pl, &mut q, &mut fine);
                    }
                    for g in 0..NUM_SUB {
                        let eff = d_val * ((u[g] as f32) / 255.0) * fine[g];
                        let qg = q.as_ptr().add(g * SUB_G);
                        for t in 0..m_tile {
                            let xb = &*xs.add((t0 + t) * x_stride + s * NUM_SUB + g);
                            let isum = if use_avx512 {
                                crate::k512::dot_i8_i8_64_avx512(qg, xb.qs.as_ptr())
                            } else {
                                dot_i8_i8_64_scalar(&q[g * SUB_G..(g + 1) * SUB_G], &xb.qs)
                            };
                            acc[t] += eff * xb.d * (isum as f32);
                        }
                    }
                } else {
                    let mut q = [0u8; 256];
                    let half = match code {
                        F_S2_K => { unpack_s2k_sb(pl, &mut q); 1.5f32 }
                        F_S3_K => { unpack_s3k_sb(pl, &mut q); 3.5f32 }
                        F_S4_K => { unpack_s4k_sb(pl, &mut q); 7.5f32 }
                        F_S5_K => { unpack_s5k_sb(pl, &mut q); 15.5f32 }
                        F_S6_K => { unpack_s6k_sb(pl, &mut q); 31.5f32 }
                        _ => 0.0f32,
                    };
                    for g in 0..NUM_SUB {
                        let eff = d_val * ((u[g] as f32) / 255.0);
                        let qg = q.as_ptr().add(g * SUB_G);
                        for t in 0..m_tile {
                            let xb = &*xs.add((t0 + t) * x_stride + s * NUM_SUB + g);
                            let isum = if use_avx512 {
                                crate::k512::dot_u8_i8_64_avx512(qg, xb.qs.as_ptr())
                            } else {
                                dot_u8_i8_64_scalar(&q[g * SUB_G..(g + 1) * SUB_G], &xb.qs)
                            };
                            acc[t] += eff * (xb.d * (isum as f32) - half * xb.s);
                        }
                    }
                }
            }
            for t in 0..m_tile {
                *out.add((t0 + t) * nrows + r) = acc[t];
            }
        }
        t0 += 16;
    }
}

pub fn dot_mxfp4_scalar(w_u8: &[u8], s_u8: &[u8], x: &[f32]) -> f32 {
    let k = x.len();
    let nblk = k >> 5;
    let mut acc = 0.0f32;
    for b in 0..nblk {
        let sc = ue8m0_to_f32(s_u8[b]);
        for j in 0..16 {
            let by = w_u8[b * 16 + j];
            acc += (E2M1_LUT[(by & 0x0F) as usize] * sc) * x[b * 32 + 2 * j];
            acc += (E2M1_LUT[((by >> 4) & 0x0F) as usize] * sc) * x[b * 32 + 2 * j + 1];
        }
    }
    acc
}

pub unsafe fn phase1_mxfp4_scalar(
    w1_w: *const u8,
    w1_s: *const u8,
    row_begin: usize,
    nrows: usize,
    ncols: usize,
    z_base: *const f32,
    pair_tok: *const i32,
    pair_off: usize,
    m_e: usize,
    h_base: *mut f32,
    h_stride: usize,
    clamp_scale: f32,
) {
    let row_w_bytes = ncols >> 1;
    let row_s_bytes = ncols >> 5;
    let inv_c = 1.0f32 / clamp_scale;
    for r in 0..nrows {
        let rr = row_begin + r;
        let wp = std::slice::from_raw_parts(w1_w.add(rr * row_w_bytes), row_w_bytes);
        let sp = std::slice::from_raw_parts(w1_s.add(rr * row_s_bytes), row_s_bytes);
        for ti in 0..m_e {
            let tok = *pair_tok.add(ti) as usize;
            let zp = std::slice::from_raw_parts(z_base.add(tok * ncols), ncols);
            let val = dot_mxfp4_scalar(wp, sp, zp);
            let tv = clamp_scale * (val * inv_c).tanh();
            let rv = if tv > 0.0 { tv } else { 0.0 };
            *h_base.add((pair_off + ti) * h_stride + rr) = rv * rv;
        }
    }
}

pub unsafe fn phase2_mxfp4_scalar(
    w2_w: *const u8,
    w2_s: *const u8,
    row_begin: usize,
    nrows: usize,
    ncols: usize,
    h_base: *const f32,
    h_stride: usize,
    pair_off: usize,
    m_e: usize,
    y_base: *mut f32,
    y_stride: usize,
) {
    let row_w_bytes = ncols >> 1;
    let row_s_bytes = ncols >> 5;
    for r in 0..nrows {
        let rr = row_begin + r;
        let wp = std::slice::from_raw_parts(w2_w.add(rr * row_w_bytes), row_w_bytes);
        let sp = std::slice::from_raw_parts(w2_s.add(rr * row_s_bytes), row_s_bytes);
        for ti in 0..m_e {
            let hp = std::slice::from_raw_parts(h_base.add((pair_off + ti) * h_stride), ncols);
            *y_base.add((pair_off + ti) * y_stride + rr) = dot_mxfp4_scalar(wp, sp, hp);
        }
    }
}

pub unsafe fn combine_weighted_scalar(
    t_begin: usize,
    t_end: usize,
    topk: usize,
    latent: usize,
    tok_slot_pair: *const i32,
    topk_w: *const f32,
    y_base: *const f32,
    z_out: *mut f32,
) {
    for t in t_begin..t_end {
        let dst = std::slice::from_raw_parts_mut(z_out.add(t * latent), latent);
        dst.fill(0.0);
        for s in 0..topk {
            let p = *tok_slot_pair.add(t * topk + s);
            if p < 0 {
                continue;
            }
            let wt = *topk_w.add(t * topk + s);
            let yp = std::slice::from_raw_parts(y_base.add((p as usize) * latent), latent);
            for d in 0..latent {
                dst[d] += wt * yp[d];
            }
        }
    }
}

pub unsafe fn decode_embedding_rows_scalar(
    w: *const u8,
    fmt: i32,
    vocab_size: usize,
    dim: usize,
    ids: &[i32],
    out: *mut f32,
) {
    let t_count = ids.len();
    match fmt {
        F_Q8ROW => {
            let scales = w as *const f32;
            let qs = w.add(vocab_size * 4) as *const i8;
            for (t, &id) in ids.iter().enumerate() {
                let dst = out.add(t * dim);
                if id < 0 || (vocab_size > 0 && (id as usize) >= vocab_size) {
                    ptr::write_bytes(dst, 0, dim);
                    continue;
                }
                let idu = id as usize;
                let sc = *scales.add(idu);
                let rq = qs.add(idu * dim);
                for d in 0..dim {
                    *dst.add(d) = (*rq.add(d) as f32) * sc;
                }
            }
        }
        F_F32 => {
            let wf = w as *const f32;
            for (t, &id) in ids.iter().enumerate() {
                let dst = out.add(t * dim);
                if id < 0 || (vocab_size > 0 && (id as usize) >= vocab_size) {
                    ptr::write_bytes(dst, 0, dim);
                    continue;
                }
                ptr::copy_nonoverlapping(wf.add((id as usize) * dim), dst, dim);
            }
        }
        F_BF16 => {
            let wb = w as *const u16;
            for (t, &id) in ids.iter().enumerate() {
                let dst = out.add(t * dim);
                if id < 0 || (vocab_size > 0 && (id as usize) >= vocab_size) {
                    ptr::write_bytes(dst, 0, dim);
                    continue;
                }
                let src = wb.add((id as usize) * dim);
                for d in 0..dim {
                    *dst.add(d) = bf16_to_f32(*src.add(d));
                }
            }
        }
        F_F16 => {
            let wh = w as *const u16;
            for (t, &id) in ids.iter().enumerate() {
                let dst = out.add(t * dim);
                if id < 0 || (vocab_size > 0 && (id as usize) >= vocab_size) {
                    ptr::write_bytes(dst, 0, dim);
                    continue;
                }
                let src = wh.add((id as usize) * dim);
                for d in 0..dim {
                    *dst.add(d) = f16_to_f32(*src.add(d));
                }
            }
        }
        _ => {
            let sb_b = superblock_bytes(fmt);
            if sb_b == 0 {
                ptr::write_bytes(out, 0, t_count * dim);
                return;
            }
            let row_bytes = (dim / QK_S) * sb_b;
            for (t, &id) in ids.iter().enumerate() {
                let dst = std::slice::from_raw_parts_mut(out.add(t * dim), dim);
                if id < 0 || (vocab_size > 0 && (id as usize) >= vocab_size) {
                    dst.fill(0.0);
                    continue;
                }
                let raw = std::slice::from_raw_parts(w.add((id as usize) * row_bytes), row_bytes);
                dequant_sk_row_scalar(raw, fmt, dst);
            }
        }
    }
}
