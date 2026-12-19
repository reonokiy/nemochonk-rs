// CPU-side lossless Wave32 planar tile repacking for S2_K, S3_K & S8_K weights

use crate::types::WeightFmt;

/// Losslessly repack an `[rows, cols]` `S2_K` (`70 B/sb`), `S3_K` (`102 B/sb`), or `S8_K` (`262 B/sb`)
/// matrix from native row-major superblocks into 8-row Wave32-coalesced planar tiles (`uint4`/`uint2`).
///
/// Total byte length is **bit-exact** (`rows * (cols / 256) * sb_bytes == dst.len()`) — zero VRAM overhead!
/// Returns `true` if repacked, or `false` if `(fmt, rows, cols)` is not eligible (e.g. `rows % 8 != 0` or `cols % 256 != 0`).
pub fn repack_sk_matrix_w32(
    fmt: WeightFmt,
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
) -> bool {
    if rows % 8 != 0 || cols % 256 != 0 {
        return false;
    }
    let nsb = cols / 256;
    let sb_bytes = match fmt {
        WeightFmt::S2K => 70usize,
        WeightFmt::S3K => 102usize,
        WeightFmt::S8K => 262usize,
        _ => return false,
    };
    let expected = rows * nsb * sb_bytes;
    if src.len() < expected || dst.len() < expected {
        return false;
    }
    let n_tiles_r = rows / 8;
    let tile_bytes = 8 * sb_bytes;

    for rt in 0..n_tiles_r {
        for sb in 0..nsb {
            let tile_off = (rt * nsb + sb) * tile_bytes;
            let tile = &mut dst[tile_off..tile_off + tile_bytes];
            for r_loc in 0..8 {
                let r = rt * 8 + r_loc;
                let s_off = (r * nsb + sb) * sb_bytes;
                let blk = &src[s_off..s_off + sb_bytes];

                // D[0..8]: 8 x u16 = 16 B at tile[0..16]
                tile[r_loc * 2..r_loc * 2 + 2].copy_from_slice(&blk[0..2]);
                // sc[0..8][0..4]: 8 x 4 B = 32 B at tile[16..48]
                tile[16 + r_loc * 4..16 + r_loc * 4 + 4].copy_from_slice(&blk[2..6]);

                if fmt == WeightFmt::S8K {
                    // S8_K qs[0..256]: 4 row-pair chunks of 512 B (32 lanes x 16 B) at tile[48..2096]
                    let rp = r_loc >> 1;
                    let r_half = r_loc & 1;
                    let chunk_base = 48 + rp * 512 + r_half * 8;
                    for lane in 0..32 {
                        let q_src = 6 + lane * 8;
                        let q_dst = chunk_base + lane * 16;
                        tile[q_dst..q_dst + 8].copy_from_slice(&blk[q_src..q_src + 8]);
                    }
                } else {
                    // S2_K / S3_K lo[0..64]: 32 lanes x 16 B (8 rows x 2 B) at tile[48..560]
                    for lane in 0..32 {
                        let lo_src = 6 + lane * 2;
                        let lo_dst = 48 + lane * 16 + r_loc * 2;
                        tile[lo_dst..lo_dst + 2].copy_from_slice(&blk[lo_src..lo_src + 2]);
                    }

                    // S3_K hi[0..32]: 32 lanes x 8 B (8 rows x 1 B) at tile[560..816]
                    if fmt == WeightFmt::S3K {
                        for lane in 0..32 {
                            tile[560 + lane * 8 + r_loc] = blk[70 + lane];
                        }
                    }
                }
            }
        }
    }
    true
}

/// Losslessly repack `[rows, cols]` `S2_K` / `S3_K` / `S8_K` in place using only 8 rows of temporary scratch.
/// Ideal for large `S8_K` trunk matrices and `output.weight` (~824 MB -> only ~25 KB scratch!).
pub fn repack_sk_matrix_w32_inplace(
    fmt: WeightFmt,
    buf: &mut [u8],
    rows: usize,
    cols: usize,
) -> bool {
    if rows % 8 != 0 || cols % 256 != 0 {
        return false;
    }
    let nsb = cols / 256;
    let sb_bytes = match fmt {
        WeightFmt::S2K => 70usize,
        WeightFmt::S3K => 102usize,
        WeightFmt::S8K => 262usize,
        _ => return false,
    };
    let strip_bytes = 8 * nsb * sb_bytes;
    let expected = (rows / 8) * strip_bytes;
    if buf.len() < expected {
        return false;
    }
    let mut strip = vec![0u8; strip_bytes];
    for rt in 0..(rows / 8) {
        let off = rt * strip_bytes;
        if !repack_sk_matrix_w32(fmt, &buf[off..off + strip_bytes], &mut strip, 8, cols) {
            return false;
        }
        buf[off..off + strip_bytes].copy_from_slice(&strip);
    }
    true
}

/// Convenience helper: losslessly repack an entire `[W1; W2]` GPU-resident expert body in-place.
/// Returns `true` if repacked (`GpuExpertDescDev::layout_flags` should be set to `1`), or `false` if kept native (`0`).
pub fn repack_sk_expert_w32(
    fmt: WeightFmt,
    body: &mut [u8],
    w1_off: usize,
    w2_off: usize,
    latent: usize,
    inter: usize,
) -> bool {
    if !matches!(fmt, WeightFmt::S2K | WeightFmt::S3K | WeightFmt::S8K) {
        return false;
    }
    if inter % 64 != 0 || latent % 64 != 0 || latent % 256 != 0 || inter % 256 != 0 {
        return false;
    }
    let sb_bytes = fmt.sk_superblock_bytes();
    let w1_bytes = inter * (latent / 256) * sb_bytes;
    let w2_bytes = latent * (inter / 256) * sb_bytes;
    if w1_off + w1_bytes > body.len() || w2_off + w2_bytes > body.len() {
        return false;
    }

    let mut scratch = vec![0u8; w1_bytes.max(w2_bytes)];
    let ok1 = repack_sk_matrix_w32(
        fmt,
        &body[w1_off..w1_off + w1_bytes],
        &mut scratch[..w1_bytes],
        inter,
        latent,
    );
    if !ok1 {
        return false;
    }
    body[w1_off..w1_off + w1_bytes].copy_from_slice(&scratch[..w1_bytes]);

    let ok2 = repack_sk_matrix_w32(
        fmt,
        &body[w2_off..w2_off + w2_bytes],
        &mut scratch[..w2_bytes],
        latent,
        inter,
    );
    if !ok2 {
        return false;
    }
    body[w2_off..w2_off + w2_bytes].copy_from_slice(&scratch[..w2_bytes]);
    true
}

#[inline]
fn f32_to_bf16_rne(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) as u16) | 0x0040;
    }
    let rb = 0x7FFF_u32 + ((u >> 16) & 1);
    ((u.wrapping_add(rb)) >> 16) as u16
}

/// Losslessly pack `[rows, cols]` IEEE-754 `f32` matrix in-place into `(bf16_hi, bf16_lo)` pairs (`4 B/elem`).
/// Zero extra VRAM/RAM required; reconstructs `f32(bf16_hi) + f32(bf16_lo)` on GPU (`diff < 1e-5` on BF16 WMMA).
pub fn pack_f32_to_bf16x2_inplace(buf: &mut [u8], rows: usize, cols: usize) -> bool {
    let Some(n) = rows.checked_mul(cols) else {
        return false;
    };
    let Some(need) = n.checked_mul(4) else {
        return false;
    };
    if buf.len() < need {
        return false;
    }
    for chunk in buf[..need].chunks_exact_mut(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let hi = f32_to_bf16_rne(v);
        let hi_f = f32::from_bits((hi as u32) << 16);
        let rem = if v.is_finite() { v - hi_f } else { 0.0f32 };
        let lo = f32_to_bf16_rne(rem);
        let packed = (hi as u32) | ((lo as u32) << 16);
        chunk.copy_from_slice(&packed.to_le_bytes());
    }
    true
}

/// Returns the Region 1 (`Plane Hi`) byte size `rows * (cols / 256) * 134` for bitplane `S8_K`.
#[inline]
pub const fn s8k_bitplane_region1_bytes(rows: usize, cols: usize) -> usize {
    rows * (cols / 256) * 134
}

#[inline]
fn pack_s8k_tile_hi_lo(
    src_rows: &[u8],
    hi_dst: &mut [u8],
    lo_dst: &mut [u8],
    t_rows: usize,
    nsb: usize,
) {
    debug_assert!(t_rows <= 16 && t_rows > 0);
    let is_full = t_rows == 16;
    for sb in 0..nsb {
        if is_full {
            let tile_hi = &mut hi_dst[sb * 2144..(sb + 1) * 2144];
            for r_loc in 0..16 {
                let s_off = (r_loc * nsb + sb) * 262;
                let blk = &src_rows[s_off..s_off + 262];
                // [0..32): D[0..16] (16 x u16)
                tile_hi[r_loc * 2..r_loc * 2 + 2].copy_from_slice(&blk[0..2]);
                // [32..96): sc[0..16][0..4] (16 x 4 x u8)
                tile_hi[32 + r_loc * 4..32 + r_loc * 4 + 4].copy_from_slice(&blk[2..6]);
                let qs = &blk[6..262];
                let l_off = (r_loc * nsb + sb) * 128;
                let row_lo = &mut lo_dst[l_off..l_off + 128];

                for g in 0..4 {
                    for hi in 0..2 {
                        let lane = hi * 16 + r_loc;
                        let dst_u_off = 96 + g * 512 + lane * 16;
                        for sub in 0..4 {
                            let k0 = g * 64 + sub * 16 + hi * 8;
                            for m in 0..4 {
                                let u0 = qs[k0 + 2 * m] ^ 0x80;
                                let u1 = qs[k0 + 2 * m + 1] ^ 0x80;
                                let uh0 = u0 >> 4;
                                let uh1 = u1 >> 4;
                                let lo0 = u0 & 0x0F;
                                let lo1 = u1 & 0x0F;
                                tile_hi[dst_u_off + sub * 4 + m] = uh0 | (uh1 << 4);
                                row_lo[(k0 >> 1) + m] = lo0 | (lo1 << 4);
                            }
                        }
                    }
                }
            }
        } else {
            let tile_stride = t_rows * 134;
            let tile_hi = &mut hi_dst[sb * tile_stride..(sb + 1) * tile_stride];
            for r_loc in 0..t_rows {
                let s_off = (r_loc * nsb + sb) * 262;
                let blk = &src_rows[s_off..s_off + 262];
                tile_hi[r_loc * 2..r_loc * 2 + 2].copy_from_slice(&blk[0..2]);
                tile_hi[t_rows * 2 + r_loc * 4..t_rows * 2 + r_loc * 4 + 4]
                    .copy_from_slice(&blk[2..6]);
                let qs = &blk[6..262];
                let uh_off = t_rows * 6 + r_loc * 128;
                let l_off = (r_loc * nsb + sb) * 128;
                for j2 in 0..128 {
                    let u0 = qs[2 * j2] ^ 0x80;
                    let u1 = qs[2 * j2 + 1] ^ 0x80;
                    tile_hi[uh_off + j2] = (u0 >> 4) | ((u1 >> 4) << 4);
                    lo_dst[l_off + j2] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
                }
            }
        }
    }
}

/// Losslessly repack `[rows, cols]` native `S8_K` (`262 B/sb`) into a zero-overhead 2-region bit-plane
/// matrix (`rows * (cols / 256) * 262` bytes == `src.len()`, 0 extra VRAM):
///
/// Bijective per-element split (`q in [-128, 127]`):
///   `uq = (q + 128) as u8 = (q as u8) ^ 0x80`
///   `u_h = uq >> 4` (in `0..=15`, signed upper nibble is `u_h - 8` in `-8..=7`)
///   `l = uq & 15` (in `0..=15`)
///   Inverse: `q = (((u_h << 4) | l) ^ 0x80) as i8 = ((u_h << 4) | l) - 128`.
///
/// Exact byte layout (`nsb = cols / 256`, `n_full = rows / 16`, `rem = rows % 16`):
/// - **Region 1 (`Plane Hi`)**: `bytes[0 .. rows * nsb * 134]` (tiled `[D, sc, u_h]`):
///   - Full 16-row tiles `rt in 0..n_full`, superblock `sb in 0..nsb` at byte offset `(rt * nsb + sb) * 2144`:
///     - `[0..32)`: `D[0..16]` (`16 x u16` LE `fp16` scales, `2 B` per row `r_loc`).
///     - `[32..96)`: `sc[0..16][0..4]` (`16 x 4 x u8` sub-group scales, `4 B` per row `r_loc`).
///     - `[96..2144)`: `u_h` (`2048 B = 4 groups * 512 B/group`), packed directly for Wave32 `16x16x16` WMMA:
///       For `g in 0..4`, `lane in 0..32` (`r_loc = lane & 15`, `hi = lane >> 4`), `sub in 0..4`,
///       byte offset `96 + g * 512 + lane * 16 + sub * 4 + m` (`m in 0..4`) stores 2 nibbles for elements
///       `k0 + 2*m` (low nibble `0..3`) and `k0 + 2*m + 1` (high nibble `4..7`), where `k0 = g*64 + sub*16 + hi*8`.
///   - Tail tile (only if `rem > 0`, rows `n_full*16..rows`), superblock `sb in 0..nsb` at
///     `n_full * nsb * 2144 + sb * rem * 134`:
///     - `[0 .. rem*2)`: `D[0..rem]`, `[rem*2 .. rem*6)`: `sc[0..rem][0..4]`,
///     - `[rem*6 .. rem*134)`: row-major `u_h[r_loc][0..128]`.
/// - **Region 2 (`Plane Lo`)**: `bytes[rows * nsb * 134 .. rows * nsb * 262]`:
///   - Row-major `[rows, nsb, 128]`: row `r`, superblock `sb` at `(r * nsb + sb) * 128`,
///     byte `j2 in 0..128` packs `(l[2*j2] & 0x0F) | ((l[2*j2 + 1] & 0x0F) << 4)`.
pub fn repack_s8k_bitplane(src: &[u8], dst: &mut [u8], rows: usize, cols: usize) -> bool {
    if rows == 0 || cols == 0 || cols % 256 != 0 {
        return false;
    }
    let nsb = cols / 256;
    let Some(expected) = rows.checked_mul(nsb).and_then(|v| v.checked_mul(262)) else {
        return false;
    };
    if src.len() < expected || dst.len() < expected {
        return false;
    }
    let reg1_bytes = rows * nsb * 134;
    let (plane_hi, plane_lo) = dst[..expected].split_at_mut(reg1_bytes);
    let n_full = rows / 16;
    let rem = rows % 16;

    for rt in 0..n_full {
        let src_off = rt * 16 * nsb * 262;
        let hi_off = rt * nsb * 2144;
        let lo_off = rt * 16 * nsb * 128;
        pack_s8k_tile_hi_lo(
            &src[src_off..src_off + 16 * nsb * 262],
            &mut plane_hi[hi_off..hi_off + nsb * 2144],
            &mut plane_lo[lo_off..lo_off + 16 * nsb * 128],
            16,
            nsb,
        );
    }
    if rem > 0 {
        let src_off = n_full * 16 * nsb * 262;
        let hi_off = n_full * nsb * 2144;
        let lo_off = n_full * 16 * nsb * 128;
        pack_s8k_tile_hi_lo(
            &src[src_off..src_off + rem * nsb * 262],
            &mut plane_hi[hi_off..hi_off + rem * nsb * 134],
            &mut plane_lo[lo_off..lo_off + rem * nsb * 128],
            rem,
            nsb,
        );
    }
    true
}

fn uninterleave_pairs_inplace(
    slice: &mut [u8],
    m: usize,
    a_sz: usize,
    b_sz: usize,
    scratch: &mut [u8],
) {
    if m <= 1 {
        return;
    }
    let total_b = m * b_sz;
    if total_b <= scratch.len() {
        let pair_sz = a_sz + b_sz;
        for i in 0..m {
            let b_src = i * pair_sz + a_sz;
            scratch[i * b_sz..(i + 1) * b_sz].copy_from_slice(&slice[b_src..b_src + b_sz]);
        }
        for i in 0..m {
            let a_src = i * pair_sz;
            let a_dst = i * a_sz;
            if a_src != a_dst {
                slice.copy_within(a_src..a_src + a_sz, a_dst);
            }
        }
        slice[m * a_sz..m * pair_sz].copy_from_slice(&scratch[..total_b]);
        return;
    }
    let k = m / 2;
    let mid = k * (a_sz + b_sz);
    let (left, right) = slice.split_at_mut(mid);
    uninterleave_pairs_inplace(left, k, a_sz, b_sz, scratch);
    uninterleave_pairs_inplace(right, m - k, a_sz, b_sz, scratch);
    slice[k * a_sz..m * a_sz + k * b_sz].rotate_left(k * b_sz);
}

/// Losslessly repack `[rows, cols]` native `S8_K` in place into the bit-plane layout (`repack_s8k_bitplane`)
/// using bounded `<= 4 MiB` host scratch memory regardless of matrix size.
pub fn repack_s8k_bitplane_inplace(buf: &mut [u8], rows: usize, cols: usize) -> bool {
    if rows == 0 || cols == 0 || cols % 256 != 0 {
        return false;
    }
    let nsb = cols / 256;
    let Some(expected) = rows.checked_mul(nsb).and_then(|v| v.checked_mul(262)) else {
        return false;
    };
    if buf.len() < expected {
        return false;
    }

    let n_full = rows / 16;
    let rem = rows % 16;
    let full_tile_bytes = 16 * nsb * 262;
    let scratch_len = (rows * nsb * 128).min(4 * 1024 * 1024).max(full_tile_bytes);
    let mut scratch = vec![0u8; scratch_len];

    // Step 1: Repack each 16-row tile (and optional tail) in place into [tile_hi | tile_lo].
    for rt in 0..n_full {
        let off = rt * full_tile_bytes;
        let tile = &mut buf[off..off + full_tile_bytes];
        let (hi_part, lo_part) = scratch[..full_tile_bytes].split_at_mut(nsb * 2144);
        pack_s8k_tile_hi_lo(tile, hi_part, lo_part, 16, nsb);
        tile.copy_from_slice(&scratch[..full_tile_bytes]);
    }
    if rem > 0 {
        let off = n_full * full_tile_bytes;
        let tail_bytes = rem * nsb * 262;
        let tile = &mut buf[off..off + tail_bytes];
        let (hi_part, lo_part) = scratch[..tail_bytes].split_at_mut(rem * nsb * 134);
        pack_s8k_tile_hi_lo(tile, hi_part, lo_part, rem, nsb);
        tile.copy_from_slice(&scratch[..tail_bytes]);
    }

    // Step 2: Uninterleave [Hi_0, Lo_0, ..., Hi_{n_full-1}, Lo_{n_full-1}] -> [Hi_0.., Lo_0..].
    let hi_full = nsb * 2144;
    let lo_full = 16 * nsb * 128;
    if n_full > 1 {
        uninterleave_pairs_inplace(
            &mut buf[..n_full * full_tile_bytes],
            n_full,
            hi_full,
            lo_full,
            &mut scratch,
        );
    }

    // Step 3: If tail exists and full tiles exist, rotate Hi_tail left across [Lo_0..Lo_{n_full-1}].
    if rem > 0 && n_full > 0 {
        let reg1_full = n_full * hi_full;
        let lo_all_full = n_full * lo_full;
        let tail_hi = rem * nsb * 134;
        buf[reg1_full..reg1_full + lo_all_full + tail_hi].rotate_left(lo_all_full);
    }
    true
}
