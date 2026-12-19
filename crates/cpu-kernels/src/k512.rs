use core::arch::x86_64::*;
use core::ptr;

use crate::{
    ActSB, ActSBHi, BlockQ8_1_G64, F_BF16, F_F16, F_F32, F_Q8ROW, F_S1_25, F_S1_5, F_S2_K, F_S3_K,
    F_S4_K, F_S5_K, F_S6_K, F_S8_K, NUM_SUB, QK_S, SUB_G, superblock_bytes,
};

#[inline(always)]
const fn sb_bytes_const(fmt: i32) -> usize {
    match fmt {
        F_S1_25 => 48,
        F_S2_K => 70,
        F_S3_K => 102,
        F_S4_K => 134,
        F_S5_K => 166,
        F_S6_K => 198,
        F_S8_K => 262,
        _ => 0,
    }
}

#[inline(always)]
const fn fmt_half(fmt: i32) -> f32 {
    match fmt {
        F_S1_25 => 2.0,
        F_S2_K => 1.5,
        F_S3_K => 3.5,
        F_S4_K => 7.5,
        F_S5_K => 15.5,
        F_S6_K => 31.5,
        F_S8_K => 128.0,
        _ => 0.0,
    }
}

#[repr(C, align(64))]
struct FastConsts {
    idx4: [[u8; 64]; 4],
    ctrl3: [[u8; 64]; 4],
    ctrl5: [[u8; 64]; 4],
    tr: [u8; 64],
    effidx: [i32; 16],
    qidx: [i64; 8],
    cb125: [[u8; 64]; 4],
    ctrl125: [u8; 64],
    perm125: [u8; 64],
    fine125: [f32; 16],
    flip1: [u32; 16],
    flip2: [u32; 16],
    flip4: [u32; 16],
    flip8: [u32; 16],
    e2m1: [f32; 16],
    mx_even: [i32; 16],
    mx_odd: [i32; 16],
}

const fn build_fast_consts() -> FastConsts {
    let cbk: [[i8; 4]; 32] = [
        [-1, -1, -1, -1], [-1, -1, -1,  1], [-1, -1,  1, -1], [-1, -1,  1,  1],
        [-1,  1, -1, -1], [-1,  1, -1,  1], [-1,  1,  1, -1], [-1,  1,  1,  1],
        [ 1, -1, -1, -1], [ 1, -1, -1,  1], [ 1, -1,  1, -1], [ 1, -1,  1,  1],
        [ 1,  1, -1, -1], [ 1,  1, -1,  1], [ 1,  1,  1, -1], [ 1,  1,  1,  1],
        [ 2,  0,  0,  0], [-2,  0,  0,  0], [ 0,  2,  0,  0], [ 0, -2,  0,  0],
        [ 0,  0,  2,  0], [ 0,  0, -2,  0], [ 0,  0,  0,  2], [ 0,  0,  0, -2],
        [ 0,  0,  0,  0], [ 2,  2,  0,  0], [-2, -2,  0,  0], [ 0,  0,  2,  2],
        [ 0,  0, -2, -2], [ 2, -2,  0,  0], [ 0,  0,  2, -2], [ 2,  0,  2,  0],
    ];
    let mut kc = FastConsts {
        idx4: [[0; 64]; 4],
        ctrl3: [[0; 64]; 4],
        ctrl5: [[0; 64]; 4],
        tr: [0; 64],
        effidx: [0; 16],
        qidx: [0; 8],
        cb125: [[0; 64]; 4],
        ctrl125: [0; 64],
        perm125: [0; 64],
        fine125: [0.0; 16],
        flip1: [0; 16],
        flip2: [0; 16],
        flip4: [0; 16],
        flip8: [0; 16],
        e2m1: [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ],
        mx_even: [0; 16],
        mx_odd: [0; 16],
    };

    let mut c = 0usize;
    while c < 4 {
        let mut e = 0usize;
        while e < 32 {
            kc.cb125[c][e] = (cbk[e][c] + 2) as u8;
            e += 1;
        }
        c += 1;
    }

    let mut b = 0usize;
    while b < 64 {
        kc.ctrl125[b] = (5 * (b & 7)) as u8;
        let p = (b >> 3) * 5 + (b & 7);
        kc.perm125[b] = if p < 40 { p as u8 } else { 0 };
        b += 1;
    }

    let mut j = 0usize;
    while j < 4 {
        let mut b = 0usize;
        while b < 64 {
            let l = b >> 4;
            let k = b & 15;
            let q = k >> 3;
            let kk = k & 7;
            kc.idx4[j][b] = (32 * l + 2 * k + (j >> 1)) as u8;
            kc.ctrl3[j][b] = (((32 * q + 4 * kk + j) as isize - 2) & 63) as u8;
            kc.ctrl5[j][b] = (((32 * q + 4 * kk + j) as isize - 4) & 63) as u8;
            b += 1;
        }
        j += 1;
    }

    let mut j = 0usize;
    while j < 4 {
        let mut k = 0usize;
        while k < 16 {
            kc.tr[16 * j + k] = (4 * k + j) as u8;
            k += 1;
        }
        j += 1;
    }

    let mut i = 0usize;
    while i < 16 {
        kc.effidx[i] = (i >> 2) as i32;
        kc.fine125[i] = 0.5f32 + (i as f32) / 15.0f32;
        kc.flip1[i] = if (i & 1) != 0 { 0x8000_0000 } else { 0 };
        kc.flip2[i] = if (i & 2) != 0 { 0x8000_0000 } else { 0 };
        kc.flip4[i] = if (i & 4) != 0 { 0x8000_0000 } else { 0 };
        kc.flip8[i] = if (i & 8) != 0 { 0x8000_0000 } else { 0 };
        kc.mx_even[i] = (2 * i) as i32;
        kc.mx_odd[i] = (2 * i + 1) as i32;
        i += 1;
    }

    let mut i = 0usize;
    while i < 8 {
        kc.qidx[i] = (i >> 1) as i64;
        i += 1;
    }
    kc
}

static KC: FastConsts = build_fast_consts();

#[repr(C, align(64))]
struct AlignedTile8([[f32; 64]; 8]);

#[repr(C, align(64))]
struct Aligned64F32([f32; 64]);

#[inline]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn cvt_f16_f32(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn prefetch_l2_span(ptr: *const u8, bytes: usize) {
    let cap = bytes.min(16384);
    let mut o = 0usize;
    while o < cap {
        _mm_prefetch::<_MM_HINT_T1>(ptr.add(o) as *const i8);
        o += 64;
    }
}

/// Division-free superblock sub-group scale loader.
/// `1.0f / 255.0f` is folded once per token into `ActSB`/`ActSBHi` (`xd`, `xdb`, `xs4`),
/// eliminating inner-loop `VDIVPS(..., 255.0f)` completely.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn read_eff_nodiv<const FMT: i32>(blk: *const u8) -> __m512 {
    let dh = ptr::read_unaligned(blk as *const u16);
    let u32_val = ptr::read_unaligned(blk.add(2) as *const i32);
    let d_f32 = cvt_f16_f32(dh);
    let u4 = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(u32_val)));
    let mut eff4 = _mm_mul_ps(u4, _mm_set1_ps(d_f32));
    if FMT == F_S1_25 {
        let fn_bits = ptr::read_unaligned(blk.add(46) as *const u16) as i32;
        let fv = _mm_and_si128(
            _mm_srlv_epi32(_mm_set1_epi32(fn_bits), _mm_setr_epi32(0, 4, 8, 12)),
            _mm_set1_epi32(15),
        );
        let fine_lut = _mm512_load_ps(KC.fine125.as_ptr());
        let fine4 = _mm512_castps512_ps128(_mm512_permutexvar_ps(
            _mm512_castsi128_si512(fv),
            fine_lut,
        ));
        eff4 = _mm_mul_ps(eff4, fine4);
    }
    _mm512_permutexvar_ps(
        _mm512_load_si512(KC.effidx.as_ptr() as *const __m512i),
        _mm512_castps128_ps512(eff4),
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn read_eff_div255<const FMT: i32>(blk: *const u8) -> __m512 {
    let dh = ptr::read_unaligned(blk as *const u16);
    let u32_val = ptr::read_unaligned(blk.add(2) as *const i32);
    let d_f32 = cvt_f16_f32(dh);
    let u4 = _mm_div_ps(
        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(u32_val))),
        _mm_set1_ps(255.0f32),
    );
    let mut eff4 = _mm_mul_ps(_mm_set1_ps(d_f32), u4);
    if FMT == F_S1_25 {
        let fn_bits = ptr::read_unaligned(blk.add(46) as *const u16) as i32;
        let fv = _mm_and_si128(
            _mm_srlv_epi32(_mm_set1_epi32(fn_bits), _mm_setr_epi32(0, 4, 8, 12)),
            _mm_set1_epi32(15),
        );
        let fine_lut = _mm512_load_ps(KC.fine125.as_ptr());
        let fine4 = _mm512_castps512_ps128(_mm512_permutexvar_ps(
            _mm512_castsi128_si512(fv),
            fine_lut,
        ));
        eff4 = _mm_mul_ps(eff4, fine4);
    }
    _mm512_permutexvar_ps(
        _mm512_load_si512(KC.effidx.as_ptr() as *const __m512i),
        _mm512_castps128_ps512(eff4),
    )
}

#[repr(C)]
#[derive(Copy, Clone)]
struct UnpackConsts512 {
    m3: __m512i,
    m4: __m512i,
    qidx: __m512i,
    ctrl3_0: __m512i,
    ctrl3_1: __m512i,
    ctrl3_2: __m512i,
    ctrl3_3: __m512i,
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn load_unpack_consts<const FMT: i32>() -> UnpackConsts512 {
    if FMT == F_S3_K {
        UnpackConsts512 {
            m3: _mm512_set1_epi8(3),
            m4: _mm512_set1_epi8(4),
            qidx: _mm512_load_si512(KC.qidx.as_ptr() as *const __m512i),
            ctrl3_0: _mm512_load_si512(KC.ctrl3[0].as_ptr() as *const __m512i),
            ctrl3_1: _mm512_load_si512(KC.ctrl3[1].as_ptr() as *const __m512i),
            ctrl3_2: _mm512_load_si512(KC.ctrl3[2].as_ptr() as *const __m512i),
            ctrl3_3: _mm512_load_si512(KC.ctrl3[3].as_ptr() as *const __m512i),
        }
    } else if FMT == F_S2_K {
        let z = _mm512_setzero_si512();
        UnpackConsts512 {
            m3: _mm512_set1_epi8(3),
            m4: z,
            qidx: z,
            ctrl3_0: z,
            ctrl3_1: z,
            ctrl3_2: z,
            ctrl3_3: z,
        }
    } else {
        let z = _mm512_setzero_si512();
        UnpackConsts512 {
            m3: z,
            m4: z,
            qidx: if FMT == F_S5_K {
                _mm512_load_si512(KC.qidx.as_ptr() as *const __m512i)
            } else {
                z
            },
            ctrl3_0: z,
            ctrl3_1: z,
            ctrl3_2: z,
            ctrl3_3: z,
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn unpack_planes_hoisted<const FMT: i32>(
    pl: *const u8,
    planes: &mut [__m512i; 4],
    uc: &UnpackConsts512,
) {
    if FMT == F_S1_25 {
        let raw = _mm512_maskz_loadu_epi8(0xFF_FFFF_FFFFu64, pl as *const i8);
        let q40 = _mm512_maskz_permutexvar_epi8(
            0x1F1F_1F1F_1F1F_1F1Fu64,
            _mm512_load_si512(KC.perm125.as_ptr() as *const __m512i),
            raw,
        );
        let idx = _mm512_and_si512(
            _mm512_multishift_epi64_epi8(
                _mm512_load_si512(KC.ctrl125.as_ptr() as *const __m512i),
                q40,
            ),
            _mm512_set1_epi8(31),
        );
        planes[0] = _mm512_permutexvar_epi8(idx, _mm512_load_si512(KC.cb125[0].as_ptr() as *const __m512i));
        planes[1] = _mm512_permutexvar_epi8(idx, _mm512_load_si512(KC.cb125[1].as_ptr() as *const __m512i));
        planes[2] = _mm512_permutexvar_epi8(idx, _mm512_load_si512(KC.cb125[2].as_ptr() as *const __m512i));
        planes[3] = _mm512_permutexvar_epi8(idx, _mm512_load_si512(KC.cb125[3].as_ptr() as *const __m512i));
    } else if FMT == F_S2_K || FMT == F_S3_K {
        let w = _mm512_loadu_si512(pl as *const __m512i);
        if FMT == F_S2_K {
            planes[0] = _mm512_and_si512(w, uc.m3);
            planes[1] = _mm512_and_si512(_mm512_srli_epi16::<2>(w), uc.m3);
            planes[2] = _mm512_and_si512(_mm512_srli_epi16::<4>(w), uc.m3);
            planes[3] = _mm512_and_si512(_mm512_srli_epi16::<6>(w), uc.m3);
        } else {
            let src = _mm512_permutexvar_epi64(
                uc.qidx,
                _mm512_castsi256_si512(_mm256_loadu_si256(pl.add(64) as *const __m256i)),
            );
            let hi0 = _mm512_and_si512(_mm512_multishift_epi64_epi8(uc.ctrl3_0, src), uc.m4);
            let hi1 = _mm512_and_si512(_mm512_multishift_epi64_epi8(uc.ctrl3_1, src), uc.m4);
            let hi2 = _mm512_and_si512(_mm512_multishift_epi64_epi8(uc.ctrl3_2, src), uc.m4);
            let hi3 = _mm512_and_si512(_mm512_multishift_epi64_epi8(uc.ctrl3_3, src), uc.m4);
            planes[0] = _mm512_ternarylogic_epi32::<0xEC>(w, hi0, uc.m3);
            planes[1] = _mm512_ternarylogic_epi32::<0xEC>(_mm512_srli_epi16::<2>(w), hi1, uc.m3);
            planes[2] = _mm512_ternarylogic_epi32::<0xEC>(_mm512_srli_epi16::<4>(w), hi2, uc.m3);
            planes[3] = _mm512_ternarylogic_epi32::<0xEC>(_mm512_srli_epi16::<6>(w), hi3, uc.m3);
        }
    } else if FMT == F_S8_K {
        let tr = _mm512_load_si512(KC.tr.as_ptr() as *const __m512i);
        let x80 = _mm512_set1_epi8(0x80u8 as i8);
        let q0 = _mm512_permutexvar_epi8(tr, _mm512_loadu_si512(pl as *const __m512i));
        let q1 = _mm512_permutexvar_epi8(tr, _mm512_loadu_si512(pl.add(64) as *const __m512i));
        let q2 = _mm512_permutexvar_epi8(tr, _mm512_loadu_si512(pl.add(128) as *const __m512i));
        let q3 = _mm512_permutexvar_epi8(tr, _mm512_loadu_si512(pl.add(192) as *const __m512i));
        let t0 = _mm512_shuffle_i32x4::<0x44>(q0, q1);
        let t1 = _mm512_shuffle_i32x4::<0xEE>(q0, q1);
        let t2 = _mm512_shuffle_i32x4::<0x44>(q2, q3);
        let t3 = _mm512_shuffle_i32x4::<0xEE>(q2, q3);
        planes[0] = _mm512_xor_si512(_mm512_shuffle_i32x4::<0x88>(t0, t2), x80);
        planes[1] = _mm512_xor_si512(_mm512_shuffle_i32x4::<0xDD>(t0, t2), x80);
        planes[2] = _mm512_xor_si512(_mm512_shuffle_i32x4::<0x88>(t1, t3), x80);
        planes[3] = _mm512_xor_si512(_mm512_shuffle_i32x4::<0xDD>(t1, t3), x80);
    } else {
        let m15 = _mm512_set1_epi8(15);
        let m16 = _mm512_set1_epi8(16);
        let m30 = _mm512_set1_epi8(0x30);
        let n0 = _mm512_loadu_si512(pl as *const __m512i);
        let n1 = _mm512_loadu_si512(pl.add(64) as *const __m512i);
        let v0 = _mm512_permutex2var_epi8(n0, _mm512_load_si512(KC.idx4[0].as_ptr() as *const __m512i), n1);
        let v1 = _mm512_srli_epi16::<4>(_mm512_permutex2var_epi8(
            n0,
            _mm512_load_si512(KC.idx4[1].as_ptr() as *const __m512i),
            n1,
        ));
        let v2 = _mm512_permutex2var_epi8(n0, _mm512_load_si512(KC.idx4[2].as_ptr() as *const __m512i), n1);
        let v3 = _mm512_srli_epi16::<4>(_mm512_permutex2var_epi8(
            n0,
            _mm512_load_si512(KC.idx4[3].as_ptr() as *const __m512i),
            n1,
        ));
        if FMT == F_S4_K {
            planes[0] = _mm512_and_si512(v0, m15);
            planes[1] = _mm512_and_si512(v1, m15);
            planes[2] = _mm512_and_si512(v2, m15);
            planes[3] = _mm512_and_si512(v3, m15);
        } else if FMT == F_S5_K {
            let src = _mm512_permutexvar_epi64(
                uc.qidx,
                _mm512_castsi256_si512(_mm256_loadu_si256(pl.add(128) as *const __m256i)),
            );
            let hi0 = _mm512_and_si512(
                _mm512_multishift_epi64_epi8(_mm512_load_si512(KC.ctrl5[0].as_ptr() as *const __m512i), src),
                m16,
            );
            let hi1 = _mm512_and_si512(
                _mm512_multishift_epi64_epi8(_mm512_load_si512(KC.ctrl5[1].as_ptr() as *const __m512i), src),
                m16,
            );
            let hi2 = _mm512_and_si512(
                _mm512_multishift_epi64_epi8(_mm512_load_si512(KC.ctrl5[2].as_ptr() as *const __m512i), src),
                m16,
            );
            let hi3 = _mm512_and_si512(
                _mm512_multishift_epi64_epi8(_mm512_load_si512(KC.ctrl5[3].as_ptr() as *const __m512i), src),
                m16,
            );
            planes[0] = _mm512_ternarylogic_epi32::<0xEC>(v0, hi0, m15);
            planes[1] = _mm512_ternarylogic_epi32::<0xEC>(v1, hi1, m15);
            planes[2] = _mm512_ternarylogic_epi32::<0xEC>(v2, hi2, m15);
            planes[3] = _mm512_ternarylogic_epi32::<0xEC>(v3, hi3, m15);
        } else {
            let w6 = _mm512_loadu_si512(pl.add(128) as *const __m512i);
            planes[0] = _mm512_ternarylogic_epi32::<0xEC>(v0, _mm512_and_si512(_mm512_slli_epi16::<4>(w6), m30), m15);
            planes[1] = _mm512_ternarylogic_epi32::<0xEC>(v1, _mm512_and_si512(_mm512_slli_epi16::<2>(w6), m30), m15);
            planes[2] = _mm512_ternarylogic_epi32::<0xEC>(v2, _mm512_and_si512(w6, m30), m15);
            planes[3] = _mm512_ternarylogic_epi32::<0xEC>(v3, _mm512_and_si512(_mm512_srli_epi16::<2>(w6), m30), m15);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn unpack_planes<const FMT: i32>(pl: *const u8, planes: &mut [__m512i; 4]) {
    let uc = load_unpack_consts::<FMT>();
    unpack_planes_hoisted::<FMT>(pl, planes, &uc);
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn hsum4_ps(f0: __m512, f1: __m512, f2: __m512, f3: __m512) -> __m128 {
    let h0 = _mm256_add_ps(_mm512_castps512_ps256(f0), _mm512_extractf32x8_ps::<1>(f0));
    let h1 = _mm256_add_ps(_mm512_castps512_ps256(f1), _mm512_extractf32x8_ps::<1>(f1));
    let h2 = _mm256_add_ps(_mm512_castps512_ps256(f2), _mm512_extractf32x8_ps::<1>(f2));
    let h3 = _mm256_add_ps(_mm512_castps512_ps256(f3), _mm512_extractf32x8_ps::<1>(f3));
    let q0 = _mm_add_ps(_mm256_castps256_ps128(h0), _mm256_extractf128_ps::<1>(h0));
    let q1 = _mm_add_ps(_mm256_castps256_ps128(h1), _mm256_extractf128_ps::<1>(h1));
    let q2 = _mm_add_ps(_mm256_castps256_ps128(h2), _mm256_extractf128_ps::<1>(h2));
    let q3 = _mm_add_ps(_mm256_castps256_ps128(h3), _mm256_extractf128_ps::<1>(h3));
    let t0 = _mm_unpacklo_ps(q0, q1);
    let t2 = _mm_unpacklo_ps(q2, q3);
    let t1 = _mm_unpackhi_ps(q0, q1);
    let t3 = _mm_unpackhi_ps(q2, q3);
    let r0 = _mm_movelh_ps(t0, t2);
    let r1 = _mm_movehl_ps(t2, t0);
    let r2 = _mm_movelh_ps(t1, t3);
    let r3 = _mm_movehl_ps(t3, t1);
    _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3))
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn exp_ps_512(mut x: __m512) -> __m512 {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0)), _mm512_set1_ps(88.0));
    let t = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341));
    let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(t);
    let mut r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4), r);
    let mut p = _mm512_fmadd_ps(_mm512_set1_ps(1.9875691500e-4), r, _mm512_set1_ps(1.3981999507e-3));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0)));
    let ni = _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127));
    let s = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(ni));
    _mm512_mul_ps(p, s)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn clamped_relu2_ps(x: __m512, clamp_scale: f32, inv_clamp: f32) -> __m512 {
    let zero = _mm512_setzero_ps();
    let m_pos = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, zero);
    let u = _mm512_min_ps(
        _mm512_maskz_mul_ps(m_pos, x, _mm512_set1_ps(inv_clamp)),
        _mm512_set1_ps(10.0),
    );
    let m_small = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(u, _mm512_set1_ps(0.5));

    let u2 = _mm512_mul_ps(u, u);
    let mut p_num = _mm512_add_ps(_mm512_set1_ps(378.0), u2);
    p_num = _mm512_fmadd_ps(p_num, u2, _mm512_set1_ps(17325.0));
    p_num = _mm512_fmadd_ps(p_num, u2, _mm512_set1_ps(135135.0));
    p_num = _mm512_mul_ps(u, p_num);

    let mut p_den = _mm512_fmadd_ps(_mm512_set1_ps(28.0), u2, _mm512_set1_ps(3150.0));
    p_den = _mm512_fmadd_ps(p_den, u2, _mm512_set1_ps(62370.0));
    p_den = _mm512_fmadd_ps(p_den, u2, _mm512_set1_ps(135135.0));

    let e2u = exp_ps_512(_mm512_add_ps(u, u));
    let e_num = _mm512_sub_ps(e2u, _mm512_set1_ps(1.0));
    let e_den = _mm512_add_ps(e2u, _mm512_set1_ps(1.0));

    let num = _mm512_mask_blend_ps(m_small, e_num, p_num);
    let den = _mm512_mask_blend_ps(m_small, e_den, p_den);
    let r0 = _mm512_rcp14_ps(den);
    let r1 = _mm512_mul_ps(r0, _mm512_fnmadd_ps(den, r0, _mm512_set1_ps(2.0)));
    let tv = _mm512_mul_ps(_mm512_set1_ps(clamp_scale), _mm512_mul_ps(num, r1));
    _mm512_maskz_mul_ps(m_pos, tv, tv)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn fwht64_4regs(v0: &mut __m512, v1: &mut __m512, v2: &mut __m512, v3: &mut __m512) {
    let f1 = _mm512_load_si512(KC.flip1.as_ptr() as *const __m512i);
    let f2 = _mm512_load_si512(KC.flip2.as_ptr() as *const __m512i);
    let f4 = _mm512_load_si512(KC.flip4.as_ptr() as *const __m512i);
    let f8 = _mm512_load_si512(KC.flip8.as_ptr() as *const __m512i);

    macro_rules! bfly {
        ($x:expr, $flp:expr, 1) => {{
            let s = _mm512_permute_ps::<0xB1>($x);
            let xf = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512($x), $flp));
            $x = _mm512_add_ps(s, xf);
        }};
        ($x:expr, $flp:expr, 2) => {{
            let s = _mm512_permute_ps::<0x4E>($x);
            let xf = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512($x), $flp));
            $x = _mm512_add_ps(s, xf);
        }};
        ($x:expr, $flp:expr, 4) => {{
            let s = _mm512_shuffle_f32x4::<0xB1>($x, $x);
            let xf = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512($x), $flp));
            $x = _mm512_add_ps(s, xf);
        }};
        ($x:expr, $flp:expr, 8) => {{
            let s = _mm512_shuffle_f32x4::<0x4E>($x, $x);
            let xf = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512($x), $flp));
            $x = _mm512_add_ps(s, xf);
        }};
    }

    bfly!(*v0, f1, 1); bfly!(*v1, f1, 1); bfly!(*v2, f1, 1); bfly!(*v3, f1, 1);
    bfly!(*v0, f2, 2); bfly!(*v1, f2, 2); bfly!(*v2, f2, 2); bfly!(*v3, f2, 2);
    bfly!(*v0, f4, 4); bfly!(*v1, f4, 4); bfly!(*v2, f4, 4); bfly!(*v3, f4, 4);
    bfly!(*v0, f8, 8); bfly!(*v1, f8, 8); bfly!(*v2, f8, 8); bfly!(*v3, f8, 8);

    let t0 = _mm512_add_ps(*v0, *v1);
    let t1 = _mm512_sub_ps(*v0, *v1);
    let t2 = _mm512_add_ps(*v2, *v3);
    let t3 = _mm512_sub_ps(*v2, *v3);
    let k_inv8 = _mm512_set1_ps(0.125);
    *v0 = _mm512_mul_ps(_mm512_add_ps(t0, t2), k_inv8);
    *v2 = _mm512_mul_ps(_mm512_sub_ps(t0, t2), k_inv8);
    *v1 = _mm512_mul_ps(_mm512_add_ps(t1, t3), k_inv8);
    *v3 = _mm512_mul_ps(_mm512_sub_ps(t1, t3), k_inv8);
}

/// Quantize 64 floats in 4 ZMM registers to transposed Q8_1 and store into ActSB/ActSBHi sub-block `l`.
/// Folds `1.0 / 255.0` into `xd`, `xdb`, and `xs4` ONCE per 64-element sub-block.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn quantize_store_64<const HI_OUT: bool>(
    v0: __m512,
    v1: __m512,
    v2: __m512,
    v3: __m512,
    dst_sb_base: *mut u8,
    l: usize,
) {
    const INV255: f32 = 1.0f32 / 255.0f32;
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
    let abs_ps = |v: __m512| -> __m512 {
        _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask))
    };

    let m01 = _mm512_max_ps(abs_ps(v0), abs_ps(v1));
    let m23 = _mm512_max_ps(abs_ps(v2), abs_ps(v3));
    let amax0 = _mm512_reduce_max_ps(_mm512_max_ps(m01, m23));
    let d0 = amax0 / 127.0f32;
    let inv0 = if d0 > 0.0f32 { 1.0f32 / d0 } else { 0.0f32 };
    let vinv0 = _mm512_set1_ps(inv0);
    let lo127 = _mm512_set1_epi32(-127);
    let hi127 = _mm512_set1_epi32(127);
    let qclamp0 = |v: __m512| -> __m512i {
        _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v, vinv0)), lo127), hi127)
    };
    let qi0 = qclamp0(v0);
    let qi1 = qclamp0(v1);
    let qi2 = qclamp0(v2);
    let qi3 = qclamp0(v3);

    let isum0 = _mm512_reduce_add_epi32(_mm512_add_epi32(
        _mm512_add_epi32(qi0, qi1),
        _mm512_add_epi32(qi2, qi3),
    ));
    let s0 = d0 * (isum0 as f32);

    let tr = _mm512_load_si512(KC.tr.as_ptr() as *const __m512i);
    let mut q64 = _mm512_castsi128_si512(_mm512_cvtepi32_epi8(qi0));
    q64 = _mm512_inserti32x4::<1>(q64, _mm512_cvtepi32_epi8(qi1));
    q64 = _mm512_inserti32x4::<2>(q64, _mm512_cvtepi32_epi8(qi2));
    q64 = _mm512_inserti32x4::<3>(q64, _mm512_cvtepi32_epi8(qi3));
    let r0_t = _mm512_permutexvar_epi8(tr, q64);

    if !HI_OUT {
        let dst = &mut *(dst_sb_base as *mut ActSB);
        _mm_store_si128(dst.xj[0].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_castsi512_si128(r0_t));
        _mm_store_si128(dst.xj[1].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_extracti32x4_epi32::<1>(r0_t));
        _mm_store_si128(dst.xj[2].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_extracti32x4_epi32::<2>(r0_t));
        _mm_store_si128(dst.xj[3].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_extracti32x4_epi32::<3>(r0_t));
        _mm_store_ps(dst.xd.as_mut_ptr().add(l * 4), _mm_set1_ps(d0 * INV255));
        _mm_store_ps(dst.xs4.as_mut_ptr().add(l * 4), _mm_set1_ps((0.25f32 * s0) * INV255));
    } else {
        let vd0 = _mm512_set1_ps(d0);
        let res0 = _mm512_fnmadd_ps(vd0, _mm512_cvtepi32_ps(qi0), v0);
        let res1 = _mm512_fnmadd_ps(vd0, _mm512_cvtepi32_ps(qi1), v1);
        let res2 = _mm512_fnmadd_ps(vd0, _mm512_cvtepi32_ps(qi2), v2);
        let res3 = _mm512_fnmadd_ps(vd0, _mm512_cvtepi32_ps(qi3), v3);

        let rm01 = _mm512_max_ps(abs_ps(res0), abs_ps(res1));
        let rm23 = _mm512_max_ps(abs_ps(res2), abs_ps(res3));
        let amax1 = _mm512_reduce_max_ps(_mm512_max_ps(rm01, rm23));
        let d1 = amax1 / 127.0f32;
        let inv1 = if d1 > 0.0f32 { 1.0f32 / d1 } else { 0.0f32 };
        let vinv1 = _mm512_set1_ps(inv1);
        let qclamp1 = |v: __m512| -> __m512i {
            _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v, vinv1)), lo127), hi127)
        };
        let ri0 = qclamp1(res0);
        let ri1 = qclamp1(res1);
        let ri2 = qclamp1(res2);
        let ri3 = qclamp1(res3);

        let isum1 = _mm512_reduce_add_epi32(_mm512_add_epi32(
            _mm512_add_epi32(ri0, ri1),
            _mm512_add_epi32(ri2, ri3),
        ));
        let s1 = d1 * (isum1 as f32);

        let mut rq64 = _mm512_castsi128_si512(_mm512_cvtepi32_epi8(ri0));
        rq64 = _mm512_inserti32x4::<1>(rq64, _mm512_cvtepi32_epi8(ri1));
        rq64 = _mm512_inserti32x4::<2>(rq64, _mm512_cvtepi32_epi8(ri2));
        rq64 = _mm512_inserti32x4::<3>(rq64, _mm512_cvtepi32_epi8(ri3));
        let r1_t = _mm512_permutexvar_epi8(tr, rq64);

        let dst = &mut *(dst_sb_base as *mut ActSBHi);
        _mm_store_si128(dst.xj[0].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_castsi512_si128(r0_t));
        _mm_store_si128(dst.xj[1].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_extracti32x4_epi32::<1>(r0_t));
        _mm_store_si128(dst.xj[2].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_extracti32x4_epi32::<2>(r0_t));
        _mm_store_si128(dst.xj[3].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_extracti32x4_epi32::<3>(r0_t));
        _mm_store_si128(dst.xjb[0].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_castsi512_si128(r1_t));
        _mm_store_si128(dst.xjb[1].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_extracti32x4_epi32::<1>(r1_t));
        _mm_store_si128(dst.xjb[2].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_extracti32x4_epi32::<2>(r1_t));
        _mm_store_si128(dst.xjb[3].as_mut_ptr().add(l * 16) as *mut __m128i, _mm512_extracti32x4_epi32::<3>(r1_t));
        _mm_store_ps(dst.xd.as_mut_ptr().add(l * 4), _mm_set1_ps(d0 * INV255));
        _mm_store_ps(dst.xdb.as_mut_ptr().add(l * 4), _mm_set1_ps(d1 * INV255));
        _mm_store_ps(dst.xs4.as_mut_ptr().add(l * 4), _mm_set1_ps((0.25f32 * (s0 + s1)) * INV255));
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn sb_dot_step_hoisted<const FMT: i32, const HI: bool>(
    blk: *const u8,
    x0: __m512i,
    x1: __m512i,
    x2: __m512i,
    x3: __m512i,
    xd: __m512,
    xs4: __m512,
    xb0: __m512i,
    xb1: __m512i,
    xb2: __m512i,
    xb3: __m512i,
    xdb: __m512,
    halfv: __m512,
    uc: &UnpackConsts512,
    mut facc: __m512,
) -> __m512 {
    let mut p = [_mm512_setzero_si512(); 4];
    unpack_planes_hoisted::<FMT>(blk.add(6), &mut p, uc);
    let effv = read_eff_nodiv::<FMT>(blk);
    let effh = _mm512_mul_ps(effv, halfv);
    let mut acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], x0);
    acc = _mm512_dpbusd_epi32(acc, p[1], x1);
    acc = _mm512_dpbusd_epi32(acc, p[2], x2);
    acc = _mm512_dpbusd_epi32(acc, p[3], x3);
    facc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(effv, xd), facc);
    if HI {
        let mut accb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], xb0);
        accb = _mm512_dpbusd_epi32(accb, p[1], xb1);
        accb = _mm512_dpbusd_epi32(accb, p[2], xb2);
        accb = _mm512_dpbusd_epi32(accb, p[3], xb3);
        facc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb), _mm512_mul_ps(effv, xdb), facc);
    }
    _mm512_fnmadd_ps(effh, xs4, facc)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn gemv_m1_sk<const FMT: i32, const HI: bool>(
    w: *const u8,
    nrows: usize,
    n_sb: usize,
    x_sb_ptr: *const u8,
    out: *mut f32,
) {
    let sb = sb_bytes_const(FMT);
    let row_bytes = n_sb * sb;
    let halfv = _mm512_set1_ps(fmt_half(FMT));
    let uc = load_unpack_consts::<FMT>();
    let mut r = 0usize;

    if !HI && row_bytes <= 512 {
        let ax = x_sb_ptr as *const ActSB;
        while r + 8 <= nrows {
            let w0 = w.add(r * row_bytes);
            let w1 = w0.add(row_bytes);
            let w2 = w1.add(row_bytes);
            let w3 = w2.add(row_bytes);
            let w4 = w3.add(row_bytes);
            let w5 = w4.add(row_bytes);
            let w6 = w5.add(row_bytes);
            let w7 = w6.add(row_bytes);
            if r + 16 <= nrows {
                prefetch_l2_span(w.add((r + 8) * row_bytes), 8 * row_bytes);
            }
            let mut f0 = _mm512_setzero_ps();
            let mut f1 = _mm512_setzero_ps();
            let mut f2 = _mm512_setzero_ps();
            let mut f3 = _mm512_setzero_ps();
            let mut f4 = _mm512_setzero_ps();
            let mut f5 = _mm512_setzero_ps();
            let mut f6 = _mm512_setzero_ps();
            let mut f7 = _mm512_setzero_ps();
            let z0 = _mm512_setzero_si512();
            let zf = _mm512_setzero_ps();
            for s in 0..n_sb {
                let a = &*ax.add(s);
                let xd = _mm512_load_ps(a.xd.as_ptr());
                if _mm512_test_epi32_mask(_mm512_castps_si512(xd), _mm512_castps_si512(xd)) == 0 {
                    continue;
                }
                let x0 = _mm512_load_si512(a.xj[0].as_ptr() as *const __m512i);
                let x1 = _mm512_load_si512(a.xj[1].as_ptr() as *const __m512i);
                let x2 = _mm512_load_si512(a.xj[2].as_ptr() as *const __m512i);
                let x3 = _mm512_load_si512(a.xj[3].as_ptr() as *const __m512i);
                let xs4 = _mm512_load_ps(a.xs4.as_ptr());
                let off = s * sb;
                f0 = sb_dot_step_hoisted::<FMT, false>(w0.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f0);
                f1 = sb_dot_step_hoisted::<FMT, false>(w1.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f1);
                f2 = sb_dot_step_hoisted::<FMT, false>(w2.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f2);
                f3 = sb_dot_step_hoisted::<FMT, false>(w3.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f3);
                f4 = sb_dot_step_hoisted::<FMT, false>(w4.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f4);
                f5 = sb_dot_step_hoisted::<FMT, false>(w5.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f5);
                f6 = sb_dot_step_hoisted::<FMT, false>(w6.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f6);
                f7 = sb_dot_step_hoisted::<FMT, false>(w7.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f7);
            }
            _mm_storeu_ps(out.add(r), hsum4_ps(f0, f1, f2, f3));
            _mm_storeu_ps(out.add(r + 4), hsum4_ps(f4, f5, f6, f7));
            r += 8;
        }
    }

    while r + 4 <= nrows {
        let w0 = w.add(r * row_bytes);
        let w1 = w0.add(row_bytes);
        let w2 = w1.add(row_bytes);
        let w3 = w2.add(row_bytes);
        if r + 8 <= nrows {
            prefetch_l2_span(w.add((r + 4) * row_bytes), 4 * row_bytes);
        }
        let mut f0 = _mm512_setzero_ps();
        let mut f1 = _mm512_setzero_ps();
        let mut f2 = _mm512_setzero_ps();
        let mut f3 = _mm512_setzero_ps();
        for s in 0..n_sb {
            let off = s * sb;
            if HI {
                let a = &*(x_sb_ptr as *const ActSBHi).add(s);
                let x0 = _mm512_load_si512(a.xj[0].as_ptr() as *const __m512i);
                let x1 = _mm512_load_si512(a.xj[1].as_ptr() as *const __m512i);
                let x2 = _mm512_load_si512(a.xj[2].as_ptr() as *const __m512i);
                let x3 = _mm512_load_si512(a.xj[3].as_ptr() as *const __m512i);
                let xd = _mm512_load_ps(a.xd.as_ptr());
                let xs4 = _mm512_load_ps(a.xs4.as_ptr());
                let xb0 = _mm512_load_si512(a.xjb[0].as_ptr() as *const __m512i);
                let xb1 = _mm512_load_si512(a.xjb[1].as_ptr() as *const __m512i);
                let xb2 = _mm512_load_si512(a.xjb[2].as_ptr() as *const __m512i);
                let xb3 = _mm512_load_si512(a.xjb[3].as_ptr() as *const __m512i);
                let xdb = _mm512_load_ps(a.xdb.as_ptr());
                f0 = sb_dot_step_hoisted::<FMT, true>(w0.add(off), x0, x1, x2, x3, xd, xs4, xb0, xb1, xb2, xb3, xdb, halfv, &uc, f0);
                f1 = sb_dot_step_hoisted::<FMT, true>(w1.add(off), x0, x1, x2, x3, xd, xs4, xb0, xb1, xb2, xb3, xdb, halfv, &uc, f1);
                f2 = sb_dot_step_hoisted::<FMT, true>(w2.add(off), x0, x1, x2, x3, xd, xs4, xb0, xb1, xb2, xb3, xdb, halfv, &uc, f2);
                f3 = sb_dot_step_hoisted::<FMT, true>(w3.add(off), x0, x1, x2, x3, xd, xs4, xb0, xb1, xb2, xb3, xdb, halfv, &uc, f3);
            } else {
                let a = &*(x_sb_ptr as *const ActSB).add(s);
                let xd = _mm512_load_ps(a.xd.as_ptr());
                if _mm512_test_epi32_mask(_mm512_castps_si512(xd), _mm512_castps_si512(xd)) == 0 {
                    continue;
                }
                let x0 = _mm512_load_si512(a.xj[0].as_ptr() as *const __m512i);
                let x1 = _mm512_load_si512(a.xj[1].as_ptr() as *const __m512i);
                let x2 = _mm512_load_si512(a.xj[2].as_ptr() as *const __m512i);
                let x3 = _mm512_load_si512(a.xj[3].as_ptr() as *const __m512i);
                let xs4 = _mm512_load_ps(a.xs4.as_ptr());
                let z0 = _mm512_setzero_si512();
                let zf = _mm512_setzero_ps();
                f0 = sb_dot_step_hoisted::<FMT, false>(w0.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f0);
                f1 = sb_dot_step_hoisted::<FMT, false>(w1.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f1);
                f2 = sb_dot_step_hoisted::<FMT, false>(w2.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f2);
                f3 = sb_dot_step_hoisted::<FMT, false>(w3.add(off), x0, x1, x2, x3, xd, xs4, z0, z0, z0, z0, zf, halfv, &uc, f3);
            }
        }
        _mm_storeu_ps(out.add(r), hsum4_ps(f0, f1, f2, f3));
        r += 4;
    }

    while r < nrows {
        let w0 = w.add(r * row_bytes);
        let mut f0 = _mm512_setzero_ps();
        for s in 0..n_sb {
            let off = s * sb;
            if HI {
                let a = &*(x_sb_ptr as *const ActSBHi).add(s);
                f0 = sb_dot_step_hoisted::<FMT, true>(
                    w0.add(off),
                    _mm512_load_si512(a.xj[0].as_ptr() as *const __m512i),
                    _mm512_load_si512(a.xj[1].as_ptr() as *const __m512i),
                    _mm512_load_si512(a.xj[2].as_ptr() as *const __m512i),
                    _mm512_load_si512(a.xj[3].as_ptr() as *const __m512i),
                    _mm512_load_ps(a.xd.as_ptr()),
                    _mm512_load_ps(a.xs4.as_ptr()),
                    _mm512_load_si512(a.xjb[0].as_ptr() as *const __m512i),
                    _mm512_load_si512(a.xjb[1].as_ptr() as *const __m512i),
                    _mm512_load_si512(a.xjb[2].as_ptr() as *const __m512i),
                    _mm512_load_si512(a.xjb[3].as_ptr() as *const __m512i),
                    _mm512_load_ps(a.xdb.as_ptr()),
                    halfv,
                    &uc,
                    f0,
                );
            } else {
                let a = &*(x_sb_ptr as *const ActSB).add(s);
                let xd = _mm512_load_ps(a.xd.as_ptr());
                if _mm512_test_epi32_mask(_mm512_castps_si512(xd), _mm512_castps_si512(xd)) == 0 {
                    continue;
                }
                let z0 = _mm512_setzero_si512();
                f0 = sb_dot_step_hoisted::<FMT, false>(
                    w0.add(off),
                    _mm512_load_si512(a.xj[0].as_ptr() as *const __m512i),
                    _mm512_load_si512(a.xj[1].as_ptr() as *const __m512i),
                    _mm512_load_si512(a.xj[2].as_ptr() as *const __m512i),
                    _mm512_load_si512(a.xj[3].as_ptr() as *const __m512i),
                    xd,
                    _mm512_load_ps(a.xs4.as_ptr()),
                    z0, z0, z0, z0, _mm512_setzero_ps(),
                    halfv,
                    &uc,
                    f0,
                );
            }
        }
        *out.add(r) = _mm512_reduce_add_ps(f0);
        r += 1;
    }
}

/// 4-row x 2-token (!HI) kernel: holds both tokens' ActSB and 8 ZMM accumulators simultaneously.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn dot_r4_m2_nohi<const FMT: i32>(
    w: *const u8,
    row_bytes: usize,
    n_sb: usize,
    xp0: *const u8,
    xp1: *const u8,
    out0: *mut f32,
    out1: *mut f32,
) {
    let sb = sb_bytes_const(FMT);
    let halfv = _mm512_set1_ps(fmt_half(FMT));
    let w0 = w;
    let w1 = w0.add(row_bytes);
    let w2 = w1.add(row_bytes);
    let w3 = w2.add(row_bytes);

    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut b0 = _mm512_setzero_ps();
    let mut b1 = _mm512_setzero_ps();
    let mut b2 = _mm512_setzero_ps();
    let mut b3 = _mm512_setzero_ps();

    let ax0 = xp0 as *const ActSB;
    let ax1 = xp1 as *const ActSB;
    let uc = load_unpack_consts::<FMT>();
    for s in 0..n_sb {
        let off = s * sb;
        let sa0 = &*ax0.add(s);
        let sa1 = &*ax1.add(s);
        let xd0 = _mm512_load_ps(sa0.xd.as_ptr());
        let xd1 = _mm512_load_ps(sa1.xd.as_ptr());
        let nz0 = _mm512_test_epi32_mask(_mm512_castps_si512(xd0), _mm512_castps_si512(xd0));
        let nz1 = _mm512_test_epi32_mask(_mm512_castps_si512(xd1), _mm512_castps_si512(xd1));
        if (nz0 | nz1) == 0 {
            continue;
        }
        let x00 = _mm512_load_si512(sa0.xj[0].as_ptr() as *const __m512i);
        let x01 = _mm512_load_si512(sa0.xj[1].as_ptr() as *const __m512i);
        let x02 = _mm512_load_si512(sa0.xj[2].as_ptr() as *const __m512i);
        let x03 = _mm512_load_si512(sa0.xj[3].as_ptr() as *const __m512i);
        let xs0 = _mm512_load_ps(sa0.xs4.as_ptr());

        let x10 = _mm512_load_si512(sa1.xj[0].as_ptr() as *const __m512i);
        let x11 = _mm512_load_si512(sa1.xj[1].as_ptr() as *const __m512i);
        let x12 = _mm512_load_si512(sa1.xj[2].as_ptr() as *const __m512i);
        let x13 = _mm512_load_si512(sa1.xj[3].as_ptr() as *const __m512i);
        let xs1 = _mm512_load_ps(sa1.xs4.as_ptr());

        macro_rules! step_row {
            ($wp:expr, $fa:expr, $fb:expr) => {{
                let mut p = [_mm512_setzero_si512(); 4];
                unpack_planes_hoisted::<FMT>($wp.add(6), &mut p, &uc);
                let effv = read_eff_nodiv::<FMT>($wp);
                let effh = _mm512_mul_ps(effv, halfv);
                let mut ia = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], x00);
                ia = _mm512_dpbusd_epi32(ia, p[1], x01);
                ia = _mm512_dpbusd_epi32(ia, p[2], x02);
                ia = _mm512_dpbusd_epi32(ia, p[3], x03);
                $fa = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia), _mm512_mul_ps(effv, xd0), $fa);
                $fa = _mm512_fnmadd_ps(effh, xs0, $fa);

                let mut ib = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], x10);
                ib = _mm512_dpbusd_epi32(ib, p[1], x11);
                ib = _mm512_dpbusd_epi32(ib, p[2], x12);
                ib = _mm512_dpbusd_epi32(ib, p[3], x13);
                $fb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib), _mm512_mul_ps(effv, xd1), $fb);
                $fb = _mm512_fnmadd_ps(effh, xs1, $fb);
            }};
        }
        step_row!(w0.add(off), a0, b0);
        step_row!(w1.add(off), a1, b1);
        step_row!(w2.add(off), a2, b2);
        step_row!(w3.add(off), a3, b3);
    }
    _mm_storeu_ps(out0, hsum4_ps(a0, a1, a2, a3));
    _mm_storeu_ps(out1, hsum4_ps(b0, b1, b2, b3));
}

/// 2-row x MT-token (!HI) zero-spill kernel (`MT = 2..=7`):
/// Unpacks 2 weight rows ONCE per superblock and dots against `MT` tokens from L1D.
/// Keeps all `2 * MT <= 14` accumulators + `8` weight planes + `4` eff scales = `<= 26` ZMMs live,
/// leaving 6 ZMMs for activation streaming with zero register spills.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn dot_r2_mt_nohi<const FMT: i32, const MT: usize>(
    w0: *const u8,
    w1: *const u8,
    n_sb: usize,
    x_ptrs: &[*const u8; 8],
    out0: &mut [f32; 8],
    out1: &mut [f32; 8],
) {
    let sb = sb_bytes_const(FMT);
    let halfv = _mm512_set1_ps(fmt_half(FMT));
    let uc = load_unpack_consts::<FMT>();
    let mut f0 = [_mm512_setzero_ps(); 7];
    let mut f1 = [_mm512_setzero_ps(); 7];

    for s in 0..n_sb {
        let off = s * sb;
        let mut p0 = [_mm512_setzero_si512(); 4];
        let mut p1 = [_mm512_setzero_si512(); 4];
        unpack_planes_hoisted::<FMT>(w0.add(off + 6), &mut p0, &uc);
        unpack_planes_hoisted::<FMT>(w1.add(off + 6), &mut p1, &uc);
        let effv0 = read_eff_nodiv::<FMT>(w0.add(off));
        let effv1 = read_eff_nodiv::<FMT>(w1.add(off));
        let effh0 = _mm512_mul_ps(effv0, halfv);
        let effh1 = _mm512_mul_ps(effv1, halfv);

        for t in 0..MT {
            let a = &*(x_ptrs[t] as *const ActSB).add(s);
            let xj = a.xj[0].as_ptr();
            let x0 = _mm512_load_si512(xj as *const __m512i);
            let x1 = _mm512_load_si512(xj.add(64) as *const __m512i);
            let mut ia = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p0[0], x0);
            let mut ib = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p1[0], x0);
            ia = _mm512_dpbusd_epi32(ia, p0[1], x1);
            ib = _mm512_dpbusd_epi32(ib, p1[1], x1);

            let x2 = _mm512_load_si512(xj.add(128) as *const __m512i);
            let x3 = _mm512_load_si512(xj.add(192) as *const __m512i);
            ia = _mm512_dpbusd_epi32(ia, p0[2], x2);
            ib = _mm512_dpbusd_epi32(ib, p1[2], x2);
            ia = _mm512_dpbusd_epi32(ia, p0[3], x3);
            ib = _mm512_dpbusd_epi32(ib, p1[3], x3);

            let xd = _mm512_load_ps(a.xd.as_ptr());
            let xs4 = _mm512_load_ps(a.xs4.as_ptr());
            f0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia), _mm512_mul_ps(effv0, xd), f0[t]);
            f1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib), _mm512_mul_ps(effv1, xd), f1[t]);
            f0[t] = _mm512_fnmadd_ps(effh0, xs4, f0[t]);
            f1[t] = _mm512_fnmadd_ps(effh1, xs4, f1[t]);
        }
    }

    let z = _mm512_setzero_ps();
    _mm_storeu_ps(
        out0.as_mut_ptr(),
        hsum4_ps(
            f0[0],
            f0[1],
            if MT >= 3 { f0[2] } else { z },
            if MT >= 4 { f0[3] } else { z },
        ),
    );
    _mm_storeu_ps(
        out1.as_mut_ptr(),
        hsum4_ps(
            f1[0],
            f1[1],
            if MT >= 3 { f1[2] } else { z },
            if MT >= 4 { f1[3] } else { z },
        ),
    );
    if MT >= 5 {
        _mm_storeu_ps(
            out0.as_mut_ptr().add(4),
            hsum4_ps(
                f0[4],
                if MT >= 6 { f0[5] } else { z },
                if MT >= 7 { f0[6] } else { z },
                z,
            ),
        );
        _mm_storeu_ps(
            out1.as_mut_ptr().add(4),
            hsum4_ps(
                f1[4],
                if MT >= 6 { f1[5] } else { z },
                if MT >= 7 { f1[6] } else { z },
                z,
            ),
        );
    }
}

/// 4-row x MT-token ZMM-tiled kernel (`MT = 1..5`):
/// Keeps all `4 * MT <= 20` accumulators in ZMMs across `s`, unpacks each weight row ONCE per superblock,
/// dots against all `MT` tokens from L1D, and finishes each token with a 4-way `hsum4_ps`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn dot_r4_mt<const FMT: i32, const MT: usize, const HI: bool>(
    w: *const u8,
    row_bytes: usize,
    n_sb: usize,
    x_ptrs: &[*const u8; 5],
    outs: &mut [[f32; 4]; 5],
) {
    let sb = sb_bytes_const(FMT);
    let halfv = _mm512_set1_ps(fmt_half(FMT));
    let uc = load_unpack_consts::<FMT>();
    let wrows = [w, w.add(row_bytes), w.add(2 * row_bytes), w.add(3 * row_bytes)];

    let mut f = [[_mm512_setzero_ps(); 5]; 4];

    for s in 0..n_sb {
        let off = s * sb;
        for ri in 0..4 {
            let wp = wrows[ri].add(off);
            let mut p = [_mm512_setzero_si512(); 4];
            unpack_planes_hoisted::<FMT>(wp.add(6), &mut p, &uc);
            let effv = read_eff_nodiv::<FMT>(wp);
            let effh = _mm512_mul_ps(effv, halfv);

            for t in 0..MT {
                let xp = x_ptrs[t];
                let (xj_ptr, xd_ptr, xs4_ptr) = if HI {
                    let a = &*(xp as *const ActSBHi).add(s);
                    (a.xj[0].as_ptr(), a.xd.as_ptr(), a.xs4.as_ptr())
                } else {
                    let a = &*(xp as *const ActSB).add(s);
                    (a.xj[0].as_ptr(), a.xd.as_ptr(), a.xs4.as_ptr())
                };
                let x0 = _mm512_load_si512(xj_ptr as *const __m512i);
                let x1 = _mm512_load_si512(xj_ptr.add(64) as *const __m512i);
                let mut acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], x0);
                acc = _mm512_dpbusd_epi32(acc, p[1], x1);
                let x2 = _mm512_load_si512(xj_ptr.add(128) as *const __m512i);
                let x3 = _mm512_load_si512(xj_ptr.add(192) as *const __m512i);
                acc = _mm512_dpbusd_epi32(acc, p[2], x2);
                acc = _mm512_dpbusd_epi32(acc, p[3], x3);

                let xd = _mm512_load_ps(xd_ptr);
                let xs4 = _mm512_load_ps(xs4_ptr);
                let mut ft = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(effv, xd), f[ri][t]);
                if HI {
                    let a = &*(xp as *const ActSBHi).add(s);
                    let xb0 = _mm512_load_si512(a.xjb[0].as_ptr() as *const __m512i);
                    let xb1 = _mm512_load_si512(a.xjb[1].as_ptr() as *const __m512i);
                    let mut bacc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], xb0);
                    bacc = _mm512_dpbusd_epi32(bacc, p[1], xb1);
                    let xb2 = _mm512_load_si512(a.xjb[2].as_ptr() as *const __m512i);
                    let xb3 = _mm512_load_si512(a.xjb[3].as_ptr() as *const __m512i);
                    bacc = _mm512_dpbusd_epi32(bacc, p[2], xb2);
                    bacc = _mm512_dpbusd_epi32(bacc, p[3], xb3);
                    let xdb = _mm512_load_ps(a.xdb.as_ptr());
                    ft = _mm512_fmadd_ps(_mm512_cvtepi32_ps(bacc), _mm512_mul_ps(effv, xdb), ft);
                }
                f[ri][t] = _mm512_fnmadd_ps(effh, xs4, ft);
            }
        }
    }

    for t in 0..MT {
        _mm_storeu_ps(outs[t].as_mut_ptr(), hsum4_ps(f[0][t], f[1][t], f[2][t], f[3][t]));
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn dot_r2_mt<const FMT: i32, const MT: usize, const HI: bool>(
    w0: *const u8,
    w1: *const u8,
    n_sb: usize,
    x_ptrs: &[*const u8; 5],
    out0: &mut [f32; 5],
    out1: &mut [f32; 5],
) {
    let sb = sb_bytes_const(FMT);
    let halfv = _mm512_set1_ps(fmt_half(FMT));
    let uc = load_unpack_consts::<FMT>();
    let mut f0 = [_mm512_setzero_ps(); 5];
    let mut f1 = [_mm512_setzero_ps(); 5];

    for s in 0..n_sb {
        let off = s * sb;
        let mut p0 = [_mm512_setzero_si512(); 4];
        let mut p1 = [_mm512_setzero_si512(); 4];
        unpack_planes_hoisted::<FMT>(w0.add(off + 6), &mut p0, &uc);
        unpack_planes_hoisted::<FMT>(w1.add(off + 6), &mut p1, &uc);
        let effv0 = read_eff_nodiv::<FMT>(w0.add(off));
        let effv1 = read_eff_nodiv::<FMT>(w1.add(off));
        let effh0 = _mm512_mul_ps(effv0, halfv);
        let effh1 = _mm512_mul_ps(effv1, halfv);

        for t in 0..MT {
            let xp = x_ptrs[t];
            let (xj_ptr, xd_ptr, xs4_ptr) = if HI {
                let a = &*(xp as *const ActSBHi).add(s);
                (a.xj[0].as_ptr(), a.xd.as_ptr(), a.xs4.as_ptr())
            } else {
                let a = &*(xp as *const ActSB).add(s);
                (a.xj[0].as_ptr(), a.xd.as_ptr(), a.xs4.as_ptr())
            };
            let x0 = _mm512_load_si512(xj_ptr as *const __m512i);
            let x1 = _mm512_load_si512(xj_ptr.add(64) as *const __m512i);
            let mut acc0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p0[0], x0);
            let mut acc1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p1[0], x0);
            acc0 = _mm512_dpbusd_epi32(acc0, p0[1], x1);
            acc1 = _mm512_dpbusd_epi32(acc1, p1[1], x1);
            let x2 = _mm512_load_si512(xj_ptr.add(128) as *const __m512i);
            let x3 = _mm512_load_si512(xj_ptr.add(192) as *const __m512i);
            acc0 = _mm512_dpbusd_epi32(acc0, p0[2], x2);
            acc1 = _mm512_dpbusd_epi32(acc1, p1[2], x2);
            acc0 = _mm512_dpbusd_epi32(acc0, p0[3], x3);
            acc1 = _mm512_dpbusd_epi32(acc1, p1[3], x3);

            let xd = _mm512_load_ps(xd_ptr);
            let xs4 = _mm512_load_ps(xs4_ptr);
            f0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0), _mm512_mul_ps(effv0, xd), f0[t]);
            f1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc1), _mm512_mul_ps(effv1, xd), f1[t]);
            if HI {
                let a = &*(xp as *const ActSBHi).add(s);
                let xb0 = _mm512_load_si512(a.xjb[0].as_ptr() as *const __m512i);
                let xb1 = _mm512_load_si512(a.xjb[1].as_ptr() as *const __m512i);
                let mut b0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p0[0], xb0);
                let mut b1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p1[0], xb0);
                b0 = _mm512_dpbusd_epi32(b0, p0[1], xb1);
                b1 = _mm512_dpbusd_epi32(b1, p1[1], xb1);
                let xb2 = _mm512_load_si512(a.xjb[2].as_ptr() as *const __m512i);
                let xb3 = _mm512_load_si512(a.xjb[3].as_ptr() as *const __m512i);
                b0 = _mm512_dpbusd_epi32(b0, p0[2], xb2);
                b1 = _mm512_dpbusd_epi32(b1, p1[2], xb2);
                b0 = _mm512_dpbusd_epi32(b0, p0[3], xb3);
                b1 = _mm512_dpbusd_epi32(b1, p1[3], xb3);
                let xdb = _mm512_load_ps(a.xdb.as_ptr());
                f0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(b0), _mm512_mul_ps(effv0, xdb), f0[t]);
                f1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(b1), _mm512_mul_ps(effv1, xdb), f1[t]);
            }
            f0[t] = _mm512_fnmadd_ps(effh0, xs4, f0[t]);
            f1[t] = _mm512_fnmadd_ps(effh1, xs4, f1[t]);
        }
    }

    let z = _mm512_setzero_ps();
    if MT >= 4 {
        let s0 = hsum4_ps(f0[0], f0[1], f0[2], f0[3]);
        let s1 = hsum4_ps(f1[0], f1[1], f1[2], f1[3]);
        _mm_storeu_ps(out0.as_mut_ptr(), s0);
        _mm_storeu_ps(out1.as_mut_ptr(), s1);
        if MT == 5 {
            let mut t0 = [0.0f32; 4];
            let mut t1 = [0.0f32; 4];
            _mm_storeu_ps(t0.as_mut_ptr(), hsum4_ps(f0[4], z, z, z));
            _mm_storeu_ps(t1.as_mut_ptr(), hsum4_ps(f1[4], z, z, z));
            out0[4] = t0[0];
            out1[4] = t1[0];
        }
    } else {
        let mut t0 = [0.0f32; 4];
        let mut t1 = [0.0f32; 4];
        _mm_storeu_ps(t0.as_mut_ptr(), hsum4_ps(f0[0], f0[1], if MT == 3 { f0[2] } else { z }, z));
        _mm_storeu_ps(t1.as_mut_ptr(), hsum4_ps(f1[0], f1[1], if MT == 3 { f1[2] } else { z }, z));
        for t in 0..MT {
            out0[t] = t0[t];
            out1[t] = t1[t];
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn dot_r1_mt<const FMT: i32, const MT: usize, const HI: bool>(
    w0: *const u8,
    n_sb: usize,
    x_ptrs: &[*const u8; 5],
    out0: &mut [f32; 5],
) {
    let sb = sb_bytes_const(FMT);
    let halfv = _mm512_set1_ps(fmt_half(FMT));
    let uc = load_unpack_consts::<FMT>();
    let mut f0 = [_mm512_setzero_ps(); 5];
    for s in 0..n_sb {
        let off = s * sb;
        let mut p0 = [_mm512_setzero_si512(); 4];
        unpack_planes_hoisted::<FMT>(w0.add(off + 6), &mut p0, &uc);
        let effv0 = read_eff_nodiv::<FMT>(w0.add(off));
        let effh0 = _mm512_mul_ps(effv0, halfv);
        for t in 0..MT {
            let xp = x_ptrs[t];
            let (xj_ptr, xd_ptr, xs4_ptr) = if HI {
                let a = &*(xp as *const ActSBHi).add(s);
                (a.xj[0].as_ptr(), a.xd.as_ptr(), a.xs4.as_ptr())
            } else {
                let a = &*(xp as *const ActSB).add(s);
                (a.xj[0].as_ptr(), a.xd.as_ptr(), a.xs4.as_ptr())
            };
            let mut acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p0[0], _mm512_load_si512(xj_ptr as *const __m512i));
            acc = _mm512_dpbusd_epi32(acc, p0[1], _mm512_load_si512(xj_ptr.add(64) as *const __m512i));
            acc = _mm512_dpbusd_epi32(acc, p0[2], _mm512_load_si512(xj_ptr.add(128) as *const __m512i));
            acc = _mm512_dpbusd_epi32(acc, p0[3], _mm512_load_si512(xj_ptr.add(192) as *const __m512i));
            f0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(effv0, _mm512_load_ps(xd_ptr)), f0[t]);
            if HI {
                let a = &*(xp as *const ActSBHi).add(s);
                let mut b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p0[0], _mm512_load_si512(a.xjb[0].as_ptr() as *const __m512i));
                b = _mm512_dpbusd_epi32(b, p0[1], _mm512_load_si512(a.xjb[1].as_ptr() as *const __m512i));
                b = _mm512_dpbusd_epi32(b, p0[2], _mm512_load_si512(a.xjb[2].as_ptr() as *const __m512i));
                b = _mm512_dpbusd_epi32(b, p0[3], _mm512_load_si512(a.xjb[3].as_ptr() as *const __m512i));
                f0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(b), _mm512_mul_ps(effv0, _mm512_load_ps(a.xdb.as_ptr())), f0[t]);
            }
            f0[t] = _mm512_fnmadd_ps(effh0, _mm512_load_ps(xs4_ptr), f0[t]);
        }
    }
    let z = _mm512_setzero_ps();
    let mut t0 = [0.0f32; 4];
    _mm_storeu_ps(
        t0.as_mut_ptr(),
        hsum4_ps(
            f0[0],
            f0[1],
            if MT >= 3 { f0[2] } else { z },
            if MT >= 4 { f0[3] } else { z },
        ),
    );
    let n4 = MT.min(4);
    out0[..n4].copy_from_slice(&t0[..n4]);
    if MT == 5 {
        let mut t4 = [0.0f32; 4];
        _mm_storeu_ps(t4.as_mut_ptr(), hsum4_ps(f0[4], z, z, z));
        out0[4] = t4[0];
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn phase1_sk_impl<const FMT: i32, const HI_X: bool>(
    w1_rows: *const u8,
    row_begin: usize,
    nrows: usize,
    ncols: usize,
    z_base: *const u8,
    z_sb_stride: usize,
    pair_tok: *const i32,
    m_e: usize,
    h_base: *mut u8,
    h_sb_stride: usize,
    h_pair_off: usize,
    hi_h: bool,
    apply_fwht: bool,
    clamp_scale: f32,
) {
    if nrows == 0 || m_e == 0 || ncols == 0 {
        return;
    }
    let n_sb_z = ncols / 256;
    let row_bytes = n_sb_z * sb_bytes_const(FMT);
    let inv_clamp = 1.0f32 / clamp_scale;
    let n_b64 = nrows >> 6;

    let finish_64 = |raw64: *const f32, dst_sb: *mut u8, l: usize| {
        let mut v0 = clamped_relu2_ps(_mm512_load_ps(raw64), clamp_scale, inv_clamp);
        let mut v1 = clamped_relu2_ps(_mm512_load_ps(raw64.add(16)), clamp_scale, inv_clamp);
        let mut v2 = clamped_relu2_ps(_mm512_load_ps(raw64.add(32)), clamp_scale, inv_clamp);
        let mut v3 = clamped_relu2_ps(_mm512_load_ps(raw64.add(48)), clamp_scale, inv_clamp);
        if apply_fwht {
            fwht64_4regs(&mut v0, &mut v1, &mut v2, &mut v3);
        }
        if hi_h {
            quantize_store_64::<true>(v0, v1, v2, v3, dst_sb, l);
        } else {
            quantize_store_64::<false>(v0, v1, v2, v3, dst_sb, l);
        }
    };

    let sb_ptr_z = |t: usize| -> *const u8 {
        let off_sb = (*pair_tok.add(t) as usize) * z_sb_stride;
        if HI_X {
            (z_base as *const ActSBHi).add(off_sb) as *const u8
        } else {
            (z_base as *const ActSB).add(off_sb) as *const u8
        }
    };
    let sb_ptr_h = |pair_idx: usize, sb_idx: usize| -> *mut u8 {
        let off_sb = pair_idx * h_sb_stride + sb_idx;
        if hi_h {
            (h_base as *mut ActSBHi).add(off_sb) as *mut u8
        } else {
            (h_base as *mut ActSB).add(off_sb) as *mut u8
        }
    };

    if m_e == 1 {
        let xp0 = sb_ptr_z(0);
        let mut h_raw = Aligned64F32([0.0; 64]);
        for b64 in 0..n_b64 {
            let w_blk = w1_rows.add(b64 * 64 * row_bytes);
            if b64 + 1 < n_b64 {
                prefetch_l2_span(w1_rows.add((b64 + 1) * 64 * row_bytes), 8 * row_bytes);
            }
            gemv_m1_sk::<FMT, HI_X>(w_blk, 64, n_sb_z, xp0, h_raw.0.as_mut_ptr());
            let b = (row_begin >> 6) + b64;
            finish_64(h_raw.0.as_ptr(), sb_ptr_h(h_pair_off, b >> 2), b & 3);
        }
        return;
    }

    let mut h_tile = AlignedTile8([[0.0; 64]; 8]);
    for b64 in 0..n_b64 {
        let w_blk = w1_rows.add(b64 * 64 * row_bytes);
        let b = (row_begin >> 6) + b64;
        let sb_idx = b >> 2;
        let l = b & 3;
        let mut t0 = 0usize;
        while t0 < m_e {
            let mt = if !HI_X {
                let rem = m_e - t0;
                if rem >= 7 && rem != 8 {
                    7
                } else if rem >= 6 {
                    6
                } else {
                    rem
                }
            } else {
                (m_e - t0).min(5)
            };
            if mt == 1 {
                gemv_m1_sk::<FMT, HI_X>(w_blk, 64, n_sb_z, sb_ptr_z(t0), h_tile.0[0].as_mut_ptr());
                finish_64(h_tile.0[0].as_ptr(), sb_ptr_h(h_pair_off + t0, sb_idx), l);
                t0 += mt;
                continue;
            }
            if !HI_X && mt == 2 {
                let xp0 = sb_ptr_z(t0);
                let xp1 = sb_ptr_z(t0 + 1);
                let mut r = 0usize;
                while r < 64 {
                    if r + 4 < 64 {
                        prefetch_l2_span(w_blk.add((r + 4) * row_bytes), 4 * row_bytes);
                    }
                    dot_r4_m2_nohi::<FMT>(
                        w_blk.add(r * row_bytes),
                        row_bytes,
                        n_sb_z,
                        xp0,
                        xp1,
                        h_tile.0[0].as_mut_ptr().add(r),
                        h_tile.0[1].as_mut_ptr().add(r),
                    );
                    r += 4;
                }
                finish_64(h_tile.0[0].as_ptr(), sb_ptr_h(h_pair_off + t0, sb_idx), l);
                finish_64(h_tile.0[1].as_ptr(), sb_ptr_h(h_pair_off + t0 + 1, sb_idx), l);
                t0 += mt;
                continue;
            }
            if !HI_X {
                let mut xps = [ptr::null::<u8>(); 8];
                for t in 0..mt {
                    xps[t] = sb_ptr_z(t0 + t);
                }
                let mut r = 0usize;
                while r < 64 {
                    let wr0 = w_blk.add(r * row_bytes);
                    let wr1 = wr0.add(row_bytes);
                    if t0 == 0 && r + 4 < 64 {
                        prefetch_l2_span(w_blk.add((r + 2) * row_bytes), 2 * row_bytes);
                    }
                    let mut o0 = [0.0f32; 8];
                    let mut o1 = [0.0f32; 8];
                    match mt {
                        3 => dot_r2_mt_nohi::<FMT, 3>(wr0, wr1, n_sb_z, &xps, &mut o0, &mut o1),
                        4 => dot_r2_mt_nohi::<FMT, 4>(wr0, wr1, n_sb_z, &xps, &mut o0, &mut o1),
                        5 => dot_r2_mt_nohi::<FMT, 5>(wr0, wr1, n_sb_z, &xps, &mut o0, &mut o1),
                        6 => dot_r2_mt_nohi::<FMT, 6>(wr0, wr1, n_sb_z, &xps, &mut o0, &mut o1),
                        _ => dot_r2_mt_nohi::<FMT, 7>(wr0, wr1, n_sb_z, &xps, &mut o0, &mut o1),
                    }
                    for t in 0..mt {
                        let hp = h_tile.0[t].as_mut_ptr().add(r);
                        *hp = o0[t];
                        *hp.add(1) = o1[t];
                    }
                    r += 2;
                }
                for t in 0..mt {
                    finish_64(h_tile.0[t].as_ptr(), sb_ptr_h(h_pair_off + t0 + t, sb_idx), l);
                }
                t0 += mt;
                continue;
            }
            let mut xps = [ptr::null::<u8>(); 5];
            for t in 0..mt {
                xps[t] = sb_ptr_z(t0 + t);
            }
            let mut r = 0usize;
            while r < 64 {
                let wr = w_blk.add(r * row_bytes);
                if r + 4 < 64 {
                    prefetch_l2_span(w_blk.add((r + 4) * row_bytes), 4 * row_bytes);
                }
                let mut outs = [[0.0f32; 4]; 5];
                match mt {
                    2 => dot_r4_mt::<FMT, 2, HI_X>(wr, row_bytes, n_sb_z, &xps, &mut outs),
                    3 => dot_r4_mt::<FMT, 3, HI_X>(wr, row_bytes, n_sb_z, &xps, &mut outs),
                    4 => dot_r4_mt::<FMT, 4, HI_X>(wr, row_bytes, n_sb_z, &xps, &mut outs),
                    _ => dot_r4_mt::<FMT, 5, HI_X>(wr, row_bytes, n_sb_z, &xps, &mut outs),
                }
                for t in 0..mt {
                    _mm_store_ps(h_tile.0[t].as_mut_ptr().add(r), _mm_loadu_ps(outs[t].as_ptr()));
                }
                r += 4;
            }
            for t in 0..mt {
                finish_64(h_tile.0[t].as_ptr(), sb_ptr_h(h_pair_off + t0 + t, sb_idx), l);
            }
            t0 += mt;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn phase2_sk_impl<const FMT: i32, const HI_H: bool>(
    w2_rows: *const u8,
    row_begin: usize,
    nrows: usize,
    ncols: usize,
    h_base: *const u8,
    h_sb_stride: usize,
    h_pair_off: usize,
    m_e: usize,
    y_base: *mut f32,
    y_stride: usize,
    y_pair_off: usize,
) {
    if nrows == 0 || m_e == 0 || ncols == 0 {
        return;
    }
    let n_sb_h = ncols / 256;
    let row_bytes = n_sb_h * sb_bytes_const(FMT);

    let sb_ptr_h = |ti: usize| -> *const u8 {
        let off_sb = (h_pair_off + ti) * h_sb_stride;
        if HI_H {
            (h_base as *const ActSBHi).add(off_sb) as *const u8
        } else {
            (h_base as *const ActSB).add(off_sb) as *const u8
        }
    };

    if m_e == 1 {
        gemv_m1_sk::<FMT, HI_H>(
            w2_rows,
            nrows,
            n_sb_h,
            sb_ptr_h(0),
            y_base.add(y_pair_off * y_stride + row_begin),
        );
        return;
    }

    if !HI_H && m_e == 2 && (nrows & 3) == 0 {
        let xp0 = sb_ptr_h(0);
        let xp1 = sb_ptr_h(1);
        let yp0 = y_base.add(y_pair_off * y_stride + row_begin);
        let yp1 = y_base.add((y_pair_off + 1) * y_stride + row_begin);
        let mut r = 0usize;
        while r < nrows {
            if r + 4 < nrows {
                prefetch_l2_span(w2_rows.add((r + 4) * row_bytes), 4 * row_bytes);
            }
            dot_r4_m2_nohi::<FMT>(
                w2_rows.add(r * row_bytes),
                row_bytes,
                n_sb_h,
                xp0,
                xp1,
                yp0.add(r),
                yp1.add(r),
            );
            r += 4;
        }
        return;
    }

    if !HI_H && (nrows & 1) == 0 {
        let r_blk = if m_e >= 8 {
            ((24 * 1024) / row_bytes.max(1)).clamp(4, 64) & !3
        } else {
            nrows
        };
        let mut r0_blk = 0usize;
        while r0_blk < nrows {
            let r_end_blk = (r0_blk + r_blk).min(nrows);
            let mut t0 = 0usize;
            while t0 < m_e {
                let rem = m_e - t0;
                let mt = if rem >= 7 && rem != 8 {
                    7
                } else if rem >= 6 {
                    6
                } else {
                    rem
                };
                if mt == 1 {
                    gemv_m1_sk::<FMT, false>(
                        w2_rows.add(r0_blk * row_bytes),
                        r_end_blk - r0_blk,
                        n_sb_h,
                        sb_ptr_h(t0),
                        y_base.add((y_pair_off + t0) * y_stride + row_begin + r0_blk),
                    );
                    t0 += 1;
                    continue;
                }
                if mt == 2 && ((r_end_blk - r0_blk) & 3) == 0 {
                    let xp0 = sb_ptr_h(t0);
                    let xp1 = sb_ptr_h(t0 + 1);
                    let yp0 = y_base.add((y_pair_off + t0) * y_stride + row_begin);
                    let yp1 = y_base.add((y_pair_off + t0 + 1) * y_stride + row_begin);
                    let mut r = r0_blk;
                    while r < r_end_blk {
                        if r + 4 < r_end_blk {
                            prefetch_l2_span(w2_rows.add((r + 4) * row_bytes), 4 * row_bytes);
                        }
                        dot_r4_m2_nohi::<FMT>(
                            w2_rows.add(r * row_bytes),
                            row_bytes,
                            n_sb_h,
                            xp0,
                            xp1,
                            yp0.add(r),
                            yp1.add(r),
                        );
                        r += 4;
                    }
                    t0 += 2;
                    continue;
                }
                let mut xps = [ptr::null::<u8>(); 8];
                for t in 0..mt {
                    xps[t] = sb_ptr_h(t0 + t);
                }
                let mut r = r0_blk;
                while r < r_end_blk {
                    let wr0 = w2_rows.add(r * row_bytes);
                    let wr1 = wr0.add(row_bytes);
                    if t0 == 0 && r + 4 <= r_end_blk {
                        prefetch_l2_span(w2_rows.add((r + 2) * row_bytes), 2 * row_bytes);
                    }
                    let mut o0 = [0.0f32; 8];
                    let mut o1 = [0.0f32; 8];
                    match mt {
                        2 => dot_r2_mt_nohi::<FMT, 2>(wr0, wr1, n_sb_h, &xps, &mut o0, &mut o1),
                        3 => dot_r2_mt_nohi::<FMT, 3>(wr0, wr1, n_sb_h, &xps, &mut o0, &mut o1),
                        4 => dot_r2_mt_nohi::<FMT, 4>(wr0, wr1, n_sb_h, &xps, &mut o0, &mut o1),
                        5 => dot_r2_mt_nohi::<FMT, 5>(wr0, wr1, n_sb_h, &xps, &mut o0, &mut o1),
                        6 => dot_r2_mt_nohi::<FMT, 6>(wr0, wr1, n_sb_h, &xps, &mut o0, &mut o1),
                        _ => dot_r2_mt_nohi::<FMT, 7>(wr0, wr1, n_sb_h, &xps, &mut o0, &mut o1),
                    }
                    for t in 0..mt {
                        let yp = y_base.add((y_pair_off + t0 + t) * y_stride + row_begin + r);
                        *yp = o0[t];
                        *yp.add(1) = o1[t];
                    }
                    r += 2;
                }
                t0 += mt;
            }
            r0_blk = r_end_blk;
        }
        return;
    }

    let mut t0 = 0usize;
    while t0 < m_e {
        let mt = (m_e - t0).min(5);
        if mt == 1 {
            gemv_m1_sk::<FMT, HI_H>(
                w2_rows,
                nrows,
                n_sb_h,
                sb_ptr_h(t0),
                y_base.add((y_pair_off + t0) * y_stride + row_begin),
            );
            t0 += mt;
            continue;
        }
        if !HI_H && mt == 2 && (nrows & 3) == 0 {
            let xp0 = sb_ptr_h(t0);
            let xp1 = sb_ptr_h(t0 + 1);
            let yp0 = y_base.add((y_pair_off + t0) * y_stride + row_begin);
            let yp1 = y_base.add((y_pair_off + t0 + 1) * y_stride + row_begin);
            let mut r = 0usize;
            while r < nrows {
                if r + 4 < nrows {
                    prefetch_l2_span(w2_rows.add((r + 4) * row_bytes), 4 * row_bytes);
                }
                dot_r4_m2_nohi::<FMT>(
                    w2_rows.add(r * row_bytes),
                    row_bytes,
                    n_sb_h,
                    xp0,
                    xp1,
                    yp0.add(r),
                    yp1.add(r),
                );
                r += 4;
            }
            t0 += mt;
            continue;
        }

        let mut xps = [ptr::null::<u8>(); 5];
        for t in 0..mt {
            xps[t] = sb_ptr_h(t0 + t);
        }
        let mut r = 0usize;
        while r + 4 <= nrows {
            let wr = w2_rows.add(r * row_bytes);
            if r + 8 <= nrows {
                prefetch_l2_span(w2_rows.add((r + 4) * row_bytes), 4 * row_bytes);
            }
            let mut outs = [[0.0f32; 4]; 5];
            match mt {
                2 => dot_r4_mt::<FMT, 2, HI_H>(wr, row_bytes, n_sb_h, &xps, &mut outs),
                3 => dot_r4_mt::<FMT, 3, HI_H>(wr, row_bytes, n_sb_h, &xps, &mut outs),
                4 => dot_r4_mt::<FMT, 4, HI_H>(wr, row_bytes, n_sb_h, &xps, &mut outs),
                _ => dot_r4_mt::<FMT, 5, HI_H>(wr, row_bytes, n_sb_h, &xps, &mut outs),
            }
            for t in 0..mt {
                let yp = y_base.add((y_pair_off + t0 + t) * y_stride + row_begin + r);
                _mm_storeu_ps(yp, _mm_loadu_ps(outs[t].as_ptr()));
            }
            r += 4;
        }
        while r + 2 <= nrows {
            let wr0 = w2_rows.add(r * row_bytes);
            let wr1 = wr0.add(row_bytes);
            let mut o0 = [0.0f32; 5];
            let mut o1 = [0.0f32; 5];
            match mt {
                2 => dot_r2_mt::<FMT, 2, HI_H>(wr0, wr1, n_sb_h, &xps, &mut o0, &mut o1),
                3 => dot_r2_mt::<FMT, 3, HI_H>(wr0, wr1, n_sb_h, &xps, &mut o0, &mut o1),
                4 => dot_r2_mt::<FMT, 4, HI_H>(wr0, wr1, n_sb_h, &xps, &mut o0, &mut o1),
                _ => dot_r2_mt::<FMT, 5, HI_H>(wr0, wr1, n_sb_h, &xps, &mut o0, &mut o1),
            }
            for t in 0..mt {
                let yp = y_base.add((y_pair_off + t0 + t) * y_stride + row_begin + r);
                *yp = o0[t];
                *yp.add(1) = o1[t];
            }
            r += 2;
        }
        while r < nrows {
            let wr0 = w2_rows.add(r * row_bytes);
            let mut o0 = [0.0f32; 5];
            match mt {
                2 => dot_r1_mt::<FMT, 2, HI_H>(wr0, n_sb_h, &xps, &mut o0),
                3 => dot_r1_mt::<FMT, 3, HI_H>(wr0, n_sb_h, &xps, &mut o0),
                4 => dot_r1_mt::<FMT, 4, HI_H>(wr0, n_sb_h, &xps, &mut o0),
                _ => dot_r1_mt::<FMT, 5, HI_H>(wr0, n_sb_h, &xps, &mut o0),
            }
            for t in 0..mt {
                *y_base.add((y_pair_off + t0 + t) * y_stride + row_begin + r) = o0[t];
            }
            r += 1;
        }
        t0 += mt;
    }
}

#[inline]
fn ue8m0_f32(e: u8) -> f32 {
    if e == 255 {
        0.0
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,fma")]
unsafe fn dot_mxfp4_r4_m1(
    w0: *const u8,
    s0: *const u8,
    w1: *const u8,
    s1: *const u8,
    w2: *const u8,
    s2: *const u8,
    w3: *const u8,
    s3: *const u8,
    x: *const f32,
    nblk: usize,
    out: *mut f32,
) {
    let lut = _mm512_load_ps(KC.e2m1.as_ptr());
    let m0f = _mm512_set1_epi32(0x0F);
    let peven = _mm512_load_si512(KC.mx_even.as_ptr() as *const __m512i);
    let podd = _mm512_load_si512(KC.mx_odd.as_ptr() as *const __m512i);

    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();

    let step_row = |wp: *const u8, s: u8, xe: __m512, xo: __m512, acc: __m512| -> __m512 {
        let sc = _mm512_set1_ps(ue8m0_f32(s));
        let bytes = _mm512_cvtepu8_epi32(_mm_loadu_si128(wp as *const __m128i));
        let we = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(bytes, m0f), lut), sc);
        let wo = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<4>(bytes), lut), sc);
        let mut t = _mm512_fmadd_ps(we, xe, acc);
        t = _mm512_fmadd_ps(wo, xo, t);
        t
    };

    for b in 0..nblk {
        let x0 = _mm512_loadu_ps(x.add(b * 32));
        let x1 = _mm512_loadu_ps(x.add(b * 32 + 16));
        let xe = _mm512_permutex2var_ps(x0, peven, x1);
        let xo = _mm512_permutex2var_ps(x0, podd, x1);
        a0 = step_row(w0.add(b * 16), *s0.add(b), xe, xo, a0);
        a1 = step_row(w1.add(b * 16), *s1.add(b), xe, xo, a1);
        a2 = step_row(w2.add(b * 16), *s2.add(b), xe, xo, a2);
        a3 = step_row(w3.add(b * 16), *s3.add(b), xe, xo, a3);
    }
    _mm_storeu_ps(out, hsum4_ps(a0, a1, a2, a3));
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn dot_mxfp4_ocp_f32_avx512(
    w_u8: *const u8,
    s_u8: *const u8,
    x: *const f32,
    k: usize,
) -> f32 {
    let lut = _mm512_load_ps(KC.e2m1.as_ptr());
    let m0f = _mm512_set1_epi32(0x0F);
    let peven = _mm512_load_si512(KC.mx_even.as_ptr() as *const __m512i);
    let podd = _mm512_load_si512(KC.mx_odd.as_ptr() as *const __m512i);
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let nblk = k >> 5;
    for b in 0..nblk {
        let sc = _mm512_set1_ps(ue8m0_f32(*s_u8.add(b)));
        let raw16 = _mm_loadu_si128(w_u8.add(b * 16) as *const __m128i);
        let bytes = _mm512_cvtepu8_epi32(raw16);
        let w_even = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(bytes, m0f), lut), sc);
        let w_odd = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<4>(bytes), lut), sc);
        let x0 = _mm512_loadu_ps(x.add(b * 32));
        let x1 = _mm512_loadu_ps(x.add(b * 32 + 16));
        acc0 = _mm512_fmadd_ps(w_even, _mm512_permutex2var_ps(x0, peven, x1), acc0);
        acc1 = _mm512_fmadd_ps(w_odd, _mm512_permutex2var_ps(x0, podd, x1), acc1);
    }
    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn clamped_relu2_f32_avx512(input: *const f32, output: *mut f32, n: usize, clamp_scale: f32) {
    let inv_c = 1.0f32 / clamp_scale;
    let mut i = 0usize;
    while i + 16 <= n {
        let x = _mm512_loadu_ps(input.add(i));
        _mm512_storeu_ps(output.add(i), clamped_relu2_ps(x, clamp_scale, inv_c));
        i += 16;
    }
    while i < n {
        let t = clamp_scale * ((*input.add(i)) * inv_c).tanh();
        let r = if t > 0.0 { t } else { 0.0 };
        *output.add(i) = r * r;
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn fwht64_f32_avx512(input: *const f32, output: *mut f32, n: usize) {
    let nb = n / 64;
    for b in 0..nb {
        let mut v0 = _mm512_loadu_ps(input.add(b * 64));
        let mut v1 = _mm512_loadu_ps(input.add(b * 64 + 16));
        let mut v2 = _mm512_loadu_ps(input.add(b * 64 + 32));
        let mut v3 = _mm512_loadu_ps(input.add(b * 64 + 48));
        fwht64_4regs(&mut v0, &mut v1, &mut v2, &mut v3);
        _mm512_storeu_ps(output.add(b * 64), v0);
        _mm512_storeu_ps(output.add(b * 64 + 16), v1);
        _mm512_storeu_ps(output.add(b * 64 + 32), v2);
        _mm512_storeu_ps(output.add(b * 64 + 48), v3);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn prep_act_sb_avx512(x: *const f32, out: *mut ActSB, ncols: usize, apply_fwht: bool) {
    let n_b64 = ncols / 64;
    for b in 0..n_b64 {
        let mut v0 = _mm512_loadu_ps(x.add(b * 64));
        let mut v1 = _mm512_loadu_ps(x.add(b * 64 + 16));
        let mut v2 = _mm512_loadu_ps(x.add(b * 64 + 32));
        let mut v3 = _mm512_loadu_ps(x.add(b * 64 + 48));
        if apply_fwht {
            fwht64_4regs(&mut v0, &mut v1, &mut v2, &mut v3);
        }
        quantize_store_64::<false>(v0, v1, v2, v3, out.add(b >> 2) as *mut u8, b & 3);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn prep_act_sb_hi_avx512(x: *const f32, out: *mut ActSBHi, ncols: usize, apply_fwht: bool) {
    let n_b64 = ncols / 64;
    for b in 0..n_b64 {
        let mut v0 = _mm512_loadu_ps(x.add(b * 64));
        let mut v1 = _mm512_loadu_ps(x.add(b * 64 + 16));
        let mut v2 = _mm512_loadu_ps(x.add(b * 64 + 32));
        let mut v3 = _mm512_loadu_ps(x.add(b * 64 + 48));
        if apply_fwht {
            fwht64_4regs(&mut v0, &mut v1, &mut v2, &mut v3);
        }
        quantize_store_64::<true>(v0, v1, v2, v3, out.add(b >> 2) as *mut u8, b & 3);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn phase1_sk_fused_avx512(
    code: i32,
    w1_rows: *const u8,
    row_begin: usize,
    nrows: usize,
    ncols: usize,
    z_base: *const u8,
    z_sb_stride: usize,
    pair_tok: *const i32,
    m_e: usize,
    hi_x: bool,
    h_base: *mut u8,
    h_sb_stride: usize,
    h_pair_off: usize,
    hi_h: bool,
    apply_fwht: bool,
    clamp_scale: f32,
) {
    macro_rules! dispatch {
        ($hi:expr) => {
            match code {
                F_S1_25 => phase1_sk_impl::<F_S1_25, $hi>(w1_rows, row_begin, nrows, ncols, z_base, z_sb_stride, pair_tok, m_e, h_base, h_sb_stride, h_pair_off, hi_h, apply_fwht, clamp_scale),
                F_S2_K => phase1_sk_impl::<F_S2_K, $hi>(w1_rows, row_begin, nrows, ncols, z_base, z_sb_stride, pair_tok, m_e, h_base, h_sb_stride, h_pair_off, hi_h, apply_fwht, clamp_scale),
                F_S3_K => phase1_sk_impl::<F_S3_K, $hi>(w1_rows, row_begin, nrows, ncols, z_base, z_sb_stride, pair_tok, m_e, h_base, h_sb_stride, h_pair_off, hi_h, apply_fwht, clamp_scale),
                F_S4_K => phase1_sk_impl::<F_S4_K, $hi>(w1_rows, row_begin, nrows, ncols, z_base, z_sb_stride, pair_tok, m_e, h_base, h_sb_stride, h_pair_off, hi_h, apply_fwht, clamp_scale),
                F_S5_K => phase1_sk_impl::<F_S5_K, $hi>(w1_rows, row_begin, nrows, ncols, z_base, z_sb_stride, pair_tok, m_e, h_base, h_sb_stride, h_pair_off, hi_h, apply_fwht, clamp_scale),
                F_S6_K => phase1_sk_impl::<F_S6_K, $hi>(w1_rows, row_begin, nrows, ncols, z_base, z_sb_stride, pair_tok, m_e, h_base, h_sb_stride, h_pair_off, hi_h, apply_fwht, clamp_scale),
                F_S8_K => phase1_sk_impl::<F_S8_K, $hi>(w1_rows, row_begin, nrows, ncols, z_base, z_sb_stride, pair_tok, m_e, h_base, h_sb_stride, h_pair_off, hi_h, apply_fwht, clamp_scale),
                _ => {}
            }
        };
    }
    if hi_x {
        dispatch!(true);
    } else {
        dispatch!(false);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn phase2_sk_avx512(
    code: i32,
    w2_rows: *const u8,
    row_begin: usize,
    nrows: usize,
    ncols: usize,
    h_base: *const u8,
    h_sb_stride: usize,
    h_pair_off: usize,
    m_e: usize,
    hi_h: bool,
    y_base: *mut f32,
    y_stride: usize,
    y_pair_off: usize,
) {
    macro_rules! dispatch {
        ($hi:expr) => {
            match code {
                F_S1_25 => phase2_sk_impl::<F_S1_25, $hi>(w2_rows, row_begin, nrows, ncols, h_base, h_sb_stride, h_pair_off, m_e, y_base, y_stride, y_pair_off),
                F_S2_K => phase2_sk_impl::<F_S2_K, $hi>(w2_rows, row_begin, nrows, ncols, h_base, h_sb_stride, h_pair_off, m_e, y_base, y_stride, y_pair_off),
                F_S3_K => phase2_sk_impl::<F_S3_K, $hi>(w2_rows, row_begin, nrows, ncols, h_base, h_sb_stride, h_pair_off, m_e, y_base, y_stride, y_pair_off),
                F_S4_K => phase2_sk_impl::<F_S4_K, $hi>(w2_rows, row_begin, nrows, ncols, h_base, h_sb_stride, h_pair_off, m_e, y_base, y_stride, y_pair_off),
                F_S5_K => phase2_sk_impl::<F_S5_K, $hi>(w2_rows, row_begin, nrows, ncols, h_base, h_sb_stride, h_pair_off, m_e, y_base, y_stride, y_pair_off),
                F_S6_K => phase2_sk_impl::<F_S6_K, $hi>(w2_rows, row_begin, nrows, ncols, h_base, h_sb_stride, h_pair_off, m_e, y_base, y_stride, y_pair_off),
                F_S8_K => phase2_sk_impl::<F_S8_K, $hi>(w2_rows, row_begin, nrows, ncols, h_base, h_sb_stride, h_pair_off, m_e, y_base, y_stride, y_pair_off),
                _ => {}
            }
        };
    }
    if hi_h {
        dispatch!(true);
    } else {
        dispatch!(false);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn phase1_mxfp4_avx512(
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
    let nblk = row_s_bytes;
    let inv_c = 1.0f32 / clamp_scale;
    let lut = _mm512_load_ps(KC.e2m1.as_ptr());
    let m0f = _mm512_set1_epi32(0x0F);
    let peven = _mm512_load_si512(KC.mx_even.as_ptr() as *const __m512i);
    let podd = _mm512_load_si512(KC.mx_odd.as_ptr() as *const __m512i);

    if m_e == 1 {
        let xp = z_base.add((*pair_tok as usize) * ncols);
        let hp = h_base.add(pair_off * h_stride + row_begin);
        let mut r = 0usize;
        while r + 4 <= nrows {
            let rr = row_begin + r;
            let mut vals = [0.0f32; 4];
            dot_mxfp4_r4_m1(
                w1_w.add((rr + 0) * row_w_bytes), w1_s.add((rr + 0) * row_s_bytes),
                w1_w.add((rr + 1) * row_w_bytes), w1_s.add((rr + 1) * row_s_bytes),
                w1_w.add((rr + 2) * row_w_bytes), w1_s.add((rr + 2) * row_s_bytes),
                w1_w.add((rr + 3) * row_w_bytes), w1_s.add((rr + 3) * row_s_bytes),
                xp, nblk, vals.as_mut_ptr(),
            );
            let v = _mm512_maskz_loadu_ps(0xFu16, vals.as_ptr());
            _mm_storeu_ps(hp.add(r), _mm512_castps512_ps128(clamped_relu2_ps(v, clamp_scale, inv_c)));
            r += 4;
        }
        while r < nrows {
            let rr = row_begin + r;
            let val = dot_mxfp4_ocp_f32_avx512(w1_w.add(rr * row_w_bytes), w1_s.add(rr * row_s_bytes), xp, ncols);
            let tv = clamp_scale * (val * inv_c).tanh();
            let rv = if tv > 0.0 { tv } else { 0.0 };
            *hp.add(r) = rv * rv;
            r += 1;
        }
        return;
    }

    let mut t0 = 0usize;
    while t0 < m_e {
        let mt = (m_e - t0).min(4);
        let mut r = 0usize;
        while r + 4 <= nrows {
            let rr = row_begin + r;
            let mut a = [[_mm512_setzero_ps(); 4]; 4];
            for b in 0..nblk {
                let mut we = [_mm512_setzero_ps(); 4];
                let mut wo = [_mm512_setzero_ps(); 4];
                for ri in 0..4 {
                    let sc = _mm512_set1_ps(ue8m0_f32(*w1_s.add((rr + ri) * row_s_bytes + b)));
                    let bytes = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        w1_w.add((rr + ri) * row_w_bytes + b * 16) as *const __m128i,
                    ));
                    we[ri] = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(bytes, m0f), lut), sc);
                    wo[ri] = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<4>(bytes), lut), sc);
                }
                for t in 0..mt {
                    let xp = z_base.add((*pair_tok.add(t0 + t) as usize) * ncols + b * 32);
                    let x0 = _mm512_loadu_ps(xp);
                    let x1 = _mm512_loadu_ps(xp.add(16));
                    let xe = _mm512_permutex2var_ps(x0, peven, x1);
                    let xo = _mm512_permutex2var_ps(x0, podd, x1);
                    for ri in 0..4 {
                        a[t][ri] = _mm512_fmadd_ps(we[ri], xe, a[t][ri]);
                        a[t][ri] = _mm512_fmadd_ps(wo[ri], xo, a[t][ri]);
                    }
                }
            }
            for t in 0..mt {
                let s4 = hsum4_ps(a[t][0], a[t][1], a[t][2], a[t][3]);
                let hp = h_base.add((pair_off + t0 + t) * h_stride + rr);
                _mm_storeu_ps(
                    hp,
                    _mm512_castps512_ps128(clamped_relu2_ps(_mm512_castps128_ps512(s4), clamp_scale, inv_c)),
                );
            }
            r += 4;
        }
        while r < nrows {
            let rr = row_begin + r;
            let wp = w1_w.add(rr * row_w_bytes);
            let sp = w1_s.add(rr * row_s_bytes);
            for t in 0..mt {
                let xp = z_base.add((*pair_tok.add(t0 + t) as usize) * ncols);
                let val = dot_mxfp4_ocp_f32_avx512(wp, sp, xp, ncols);
                let tv = clamp_scale * (val * inv_c).tanh();
                let rv = if tv > 0.0 { tv } else { 0.0 };
                *h_base.add((pair_off + t0 + t) * h_stride + rr) = rv * rv;
            }
            r += 1;
        }
        t0 += mt;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn phase2_mxfp4_avx512(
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
    let nblk = row_s_bytes;
    let lut = _mm512_load_ps(KC.e2m1.as_ptr());
    let m0f = _mm512_set1_epi32(0x0F);
    let peven = _mm512_load_si512(KC.mx_even.as_ptr() as *const __m512i);
    let podd = _mm512_load_si512(KC.mx_odd.as_ptr() as *const __m512i);

    if m_e == 1 {
        let hp = h_base.add(pair_off * h_stride);
        let yp = y_base.add(pair_off * y_stride + row_begin);
        let mut r = 0usize;
        while r + 4 <= nrows {
            let rr = row_begin + r;
            dot_mxfp4_r4_m1(
                w2_w.add((rr + 0) * row_w_bytes), w2_s.add((rr + 0) * row_s_bytes),
                w2_w.add((rr + 1) * row_w_bytes), w2_s.add((rr + 1) * row_s_bytes),
                w2_w.add((rr + 2) * row_w_bytes), w2_s.add((rr + 2) * row_s_bytes),
                w2_w.add((rr + 3) * row_w_bytes), w2_s.add((rr + 3) * row_s_bytes),
                hp, nblk, yp.add(r),
            );
            r += 4;
        }
        while r < nrows {
            let rr = row_begin + r;
            *yp.add(r) = dot_mxfp4_ocp_f32_avx512(w2_w.add(rr * row_w_bytes), w2_s.add(rr * row_s_bytes), hp, ncols);
            r += 1;
        }
        return;
    }

    let mut t0 = 0usize;
    while t0 < m_e {
        let mt = (m_e - t0).min(4);
        let mut r = 0usize;
        while r + 4 <= nrows {
            let rr = row_begin + r;
            let mut a = [[_mm512_setzero_ps(); 4]; 4];
            for b in 0..nblk {
                let mut we = [_mm512_setzero_ps(); 4];
                let mut wo = [_mm512_setzero_ps(); 4];
                for ri in 0..4 {
                    let sc = _mm512_set1_ps(ue8m0_f32(*w2_s.add((rr + ri) * row_s_bytes + b)));
                    let bytes = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        w2_w.add((rr + ri) * row_w_bytes + b * 16) as *const __m128i,
                    ));
                    we[ri] = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(bytes, m0f), lut), sc);
                    wo[ri] = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<4>(bytes), lut), sc);
                }
                for t in 0..mt {
                    let hp = h_base.add((pair_off + t0 + t) * h_stride + b * 32);
                    let x0 = _mm512_loadu_ps(hp);
                    let x1 = _mm512_loadu_ps(hp.add(16));
                    let xe = _mm512_permutex2var_ps(x0, peven, x1);
                    let xo = _mm512_permutex2var_ps(x0, podd, x1);
                    for ri in 0..4 {
                        a[t][ri] = _mm512_fmadd_ps(we[ri], xe, a[t][ri]);
                        a[t][ri] = _mm512_fmadd_ps(wo[ri], xo, a[t][ri]);
                    }
                }
            }
            for t in 0..mt {
                let yp = y_base.add((pair_off + t0 + t) * y_stride + rr);
                _mm_storeu_ps(yp, hsum4_ps(a[t][0], a[t][1], a[t][2], a[t][3]));
            }
            r += 4;
        }
        while r < nrows {
            let rr = row_begin + r;
            let wp = w2_w.add(rr * row_w_bytes);
            let sp = w2_s.add(rr * row_s_bytes);
            for t in 0..mt {
                let hp = h_base.add((pair_off + t0 + t) * h_stride);
                *y_base.add((pair_off + t0 + t) * y_stride + rr) = dot_mxfp4_ocp_f32_avx512(wp, sp, hp, ncols);
            }
            r += 1;
        }
        t0 += mt;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn combine_weighted_avx512(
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
        let dst = z_out.add(t * latent);
        let ps = tok_slot_pair.add(t * topk);
        let ws = topk_w.add(t * topk);
        let mut d = 0usize;
        while d + 16 <= latent {
            let mut acc = _mm512_setzero_ps();
            for s in 0..topk {
                let p = *ps.add(s);
                if p < 0 {
                    continue;
                }
                let wv = _mm512_set1_ps(*ws.add(s));
                let yv = _mm512_loadu_ps(y_base.add((p as usize) * latent + d));
                acc = _mm512_fmadd_ps(wv, yv, acc);
            }
            _mm512_storeu_ps(dst.add(d), acc);
            d += 16;
        }
        while d < latent {
            let mut acc = 0.0f32;
            for s in 0..topk {
                let p = *ps.add(s);
                if p >= 0 {
                    acc += (*ws.add(s)) * (*y_base.add((p as usize) * latent + d));
                }
            }
            *dst.add(d) = acc;
            d += 1;
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn dot_u8_i8_64_avx512(w: *const u8, x: *const i8) -> i32 {
    let vw = _mm512_loadu_si512(w as *const __m512i);
    let vx = _mm512_loadu_si512(x as *const __m512i);
    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), vw, vx);
    _mm512_reduce_add_epi32(acc)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn dot_i8_i8_64_avx512(w: *const i8, x: *const i8) -> i32 {
    let vw = _mm512_loadu_si512(w as *const __m512i);
    let vx = _mm512_loadu_si512(x as *const __m512i);
    let bias = _mm512_set1_epi8(0x80u8 as i8);
    let vwu = _mm512_xor_si512(vw, bias);
    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), vwu, vx);
    let sumx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(1), vx);
    _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, _mm512_slli_epi32::<7>(sumx)))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn dot_sk_q8_1_row_avx512(raw: &[u8], code: i32, x: &[BlockQ8_1_G64], n: usize) -> f32 {
    let n_sb = n / QK_S;
    let sb_b = superblock_bytes(code);
    if sb_b == 0 {
        return 0.0;
    }
    let mut total = 0.0f32;
    for s in 0..n_sb {
        let blk = &raw[s * sb_b..(s + 1) * sb_b];
        let d_val = cvt_f16_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let u = &blk[2..6];
        let pl = &blk[6..];
        let xb = &x[s * NUM_SUB..];

        match code {
            F_S8_K => {
                let q = pl.as_ptr() as *const i8;
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0);
                    let isum = dot_i8_i8_64_avx512(q.add(g * SUB_G), xb[g].qs.as_ptr());
                    total += eff * xb[g].d * (isum as f32);
                }
            }
            F_S1_5 => {
                let mut q = [0i8; 256];
                crate::scalar::unpack_s15_sb(pl, &mut q);
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0);
                    let isum = dot_i8_i8_64_avx512(q.as_ptr().add(g * SUB_G), xb[g].qs.as_ptr());
                    total += eff * xb[g].d * (isum as f32);
                }
            }
            F_S1_25 => {
                let mut q = [0i8; 256];
                let mut fine = [0.0f32; 4];
                crate::scalar::unpack_s125_sb(pl, &mut q, &mut fine);
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0) * fine[g];
                    let isum = dot_i8_i8_64_avx512(q.as_ptr().add(g * SUB_G), xb[g].qs.as_ptr());
                    total += eff * xb[g].d * (isum as f32);
                }
            }
            _ => {
                let mut q = [0u8; 256];
                let half = match code {
                    F_S2_K => { crate::scalar::unpack_s2k_sb(pl, &mut q); 1.5f32 }
                    F_S3_K => { crate::scalar::unpack_s3k_sb(pl, &mut q); 3.5f32 }
                    F_S4_K => { crate::scalar::unpack_s4k_sb(pl, &mut q); 7.5f32 }
                    F_S5_K => { crate::scalar::unpack_s5k_sb(pl, &mut q); 15.5f32 }
                    F_S6_K => { crate::scalar::unpack_s6k_sb(pl, &mut q); 31.5f32 }
                    _ => return 0.0,
                };
                for g in 0..NUM_SUB {
                    let eff = d_val * ((u[g] as f32) / 255.0);
                    let isum = dot_u8_i8_64_avx512(q.as_ptr().add(g * SUB_G), xb[g].qs.as_ptr());
                    total += eff * (xb[g].d * (isum as f32) - half * xb[g].s);
                }
            }
        }
    }
    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
unsafe fn dequant_sk_sb_avx512<const FMT: i32>(blk: *const u8, dst: *mut f32) {
    let eff = read_eff_div255::<FMT>(blk);
    if FMT == F_S8_K {
        let pl = blk.add(6) as *const i8;
        let mut eff_arr = [0.0f32; 16];
        _mm512_storeu_ps(eff_arr.as_mut_ptr(), eff);
        for g in 0..4 {
            let eg = _mm512_set1_ps(eff_arr[g * 4]);
            let base = pl.add(g * 64);
            for k in 0..4 {
                let raw16 = _mm_loadu_si128(base.add(k * 16) as *const __m128i);
                let vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw16));
                _mm512_storeu_ps(dst.add(g * 64 + k * 16), _mm512_mul_ps(vf, eg));
            }
        }
        return;
    }

    let mut p = [_mm512_setzero_si512(); 4];
    unpack_planes::<FMT>(blk.add(6), &mut p);
    let lo01 = _mm512_unpacklo_epi8(p[0], p[1]);
    let hi01 = _mm512_unpackhi_epi8(p[0], p[1]);
    let lo23 = _mm512_unpacklo_epi8(p[2], p[3]);
    let hi23 = _mm512_unpackhi_epi8(p[2], p[3]);
    let qa = _mm512_unpacklo_epi16(lo01, lo23);
    let qb = _mm512_unpackhi_epi16(lo01, lo23);
    let qc = _mm512_unpacklo_epi16(hi01, hi23);
    let qd = _mm512_unpackhi_epi16(hi01, hi23);

    let halfv = _mm512_set1_ps(fmt_half(FMT));
    let mut eff_arr = [0.0f32; 16];
    _mm512_storeu_ps(eff_arr.as_mut_ptr(), eff);

    macro_rules! store_lane {
        ($lane:expr) => {{
            let eg = _mm512_set1_ps(eff_arr[$lane * 4]);
            let a = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$lane>(qa)));
            let b = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$lane>(qb)));
            let c = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$lane>(qc)));
            let d = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$lane>(qd)));
            let base = dst.add($lane * 64);
            _mm512_storeu_ps(base.add(0), _mm512_mul_ps(_mm512_sub_ps(a, halfv), eg));
            _mm512_storeu_ps(base.add(16), _mm512_mul_ps(_mm512_sub_ps(b, halfv), eg));
            _mm512_storeu_ps(base.add(32), _mm512_mul_ps(_mm512_sub_ps(c, halfv), eg));
            _mm512_storeu_ps(base.add(48), _mm512_mul_ps(_mm512_sub_ps(d, halfv), eg));
        }};
    }
    store_lane!(0);
    store_lane!(1);
    store_lane!(2);
    store_lane!(3);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn dequant_sk_row_avx512(raw: *const u8, code: i32, out: *mut f32, n: usize) {
    let n_sb = n / QK_S;
    let sb_b = superblock_bytes(code);
    if sb_b == 0 {
        return;
    }
    if code == F_S1_5 {
        crate::scalar::dequant_sk_row_scalar(
            std::slice::from_raw_parts(raw, n_sb * sb_b),
            code,
            std::slice::from_raw_parts_mut(out, n),
        );
        return;
    }
    for s in 0..n_sb {
        let blk = raw.add(s * sb_b);
        let dst = out.add(s * QK_S);
        match code {
            F_S1_25 => dequant_sk_sb_avx512::<F_S1_25>(blk, dst),
            F_S2_K => dequant_sk_sb_avx512::<F_S2_K>(blk, dst),
            F_S3_K => dequant_sk_sb_avx512::<F_S3_K>(blk, dst),
            F_S4_K => dequant_sk_sb_avx512::<F_S4_K>(blk, dst),
            F_S5_K => dequant_sk_sb_avx512::<F_S5_K>(blk, dst),
            F_S6_K => dequant_sk_sb_avx512::<F_S6_K>(blk, dst),
            F_S8_K => dequant_sk_sb_avx512::<F_S8_K>(blk, dst),
            _ => {}
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,fma,f16c")]
pub unsafe fn decode_embedding_rows_avx512(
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
                let scv = _mm512_set1_ps(sc);
                let rq = qs.add(idu * dim);
                let mut d = 0usize;
                while d + 16 <= dim {
                    let v8 = _mm_loadu_si128(rq.add(d) as *const __m128i);
                    let vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v8));
                    _mm512_storeu_ps(dst.add(d), _mm512_mul_ps(vf, scv));
                    d += 16;
                }
                while d < dim {
                    *dst.add(d) = (*rq.add(d) as f32) * sc;
                    d += 1;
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
                let mut d = 0usize;
                while d + 16 <= dim {
                    let v16 = _mm256_loadu_si256(src.add(d) as *const __m256i);
                    let v32 = _mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(v16));
                    _mm512_storeu_ps(dst.add(d), _mm512_castsi512_ps(v32));
                    d += 16;
                }
                while d < dim {
                    *dst.add(d) = f32::from_bits((*src.add(d) as u32) << 16);
                    d += 1;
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
                let mut d = 0usize;
                while d + 16 <= dim {
                    let v16 = _mm256_loadu_si256(src.add(d) as *const __m256i);
                    _mm512_storeu_ps(dst.add(d), _mm512_cvtph_ps(v16));
                    d += 16;
                }
                while d < dim {
                    *dst.add(d) = cvt_f16_f32(*src.add(d));
                    d += 1;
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
                let dst = out.add(t * dim);
                if id < 0 || (vocab_size > 0 && (id as usize) >= vocab_size) {
                    ptr::write_bytes(dst, 0, dim);
                    continue;
                }
                dequant_sk_row_avx512(w.add((id as usize) * row_bytes), fmt, dst, dim);
            }
        }
    }
}
