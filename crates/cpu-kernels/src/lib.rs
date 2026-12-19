pub mod k512;
pub mod pool;
pub mod scalar;
pub mod sys;
#[cfg(test)]
mod tests;

pub use pool::CpuExpertPool;

pub const QK_S: usize = 256;
pub const SUB_G: usize = 64;
pub const NUM_SUB: usize = 4;
pub const DOORBELL_SLOTS: usize = 128;

// Format IDs matching .strata Section 1/3/4 and nemo_manifest.hpp
pub const F_S1_25: i32 = 0;
pub const F_S1_5: i32 = 1;
pub const F_S2_K: i32 = 2;
pub const F_S3_K: i32 = 3;
pub const F_S4_K: i32 = 4;
pub const F_S5_K: i32 = 5;
pub const F_S6_K: i32 = 6;
pub const F_S8_K: i32 = 8;
pub const F_MXFP4: i32 = 39;
pub const F_Q8ROW: i32 = 100;
pub const F_F32: i32 = 101;
pub const F_BF16: i32 = 102;
pub const F_F16: i32 = 103;

#[inline]
pub const fn superblock_bytes(code: i32) -> usize {
    match code {
        F_S1_25 => 48,
        F_S1_5 => 58,
        F_S2_K => 70,
        F_S3_K => 102,
        F_S4_K => 134,
        F_S5_K => 166,
        F_S6_K => 198,
        F_S8_K => 262,
        _ => 0,
    }
}

/// Plain POD metadata describing one Section 3 expert directory entry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuExpertEntryMeta {
    pub expert_id: u16,
    pub gu_code_id: u8,
    pub dn_code_id: u8,
    pub body_offset: u64,
    pub body_bytes: u32,
    pub dn_offset: u32,
    pub aux_offsets: [u32; 2],
}

/// Plain POD source descriptor for one `.strata` file (Target or MTP companion).
#[derive(Clone, Debug)]
pub struct CpuExpertSourceMeta<'a> {
    pub strata_path: &'a str,
    pub sec4_file_offset: u64,
    pub sec4_byte_length: u64,
    pub n_moe_layers: usize,
    pub expert_fwht: bool,
    pub directory: &'a [CpuExpertEntryMeta],
    pub gpu_resident: &'a [u8],
}

/// Configuration for `CpuExpertPool::init_multi` / `init_single`.
#[derive(Clone, Copy, Debug)]
pub struct CpuExpertPoolConfig {
    pub n_experts_per_layer: usize,
    pub topk: usize,
    pub latent: usize,
    pub inter: usize,
    pub clamp_scale: f32,
    pub n_threads: usize, // 0 => auto physical core count
    pub use_mmap: bool,
    pub hi_precision: bool,
}

/// Runtime slot descriptor for one `(moe_layer, expert)` pair.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CpuExpertSlot {
    pub body: *const u8,
    pub dn_off: u32,
    pub aux0: u32,
    pub aux1: u32,
    pub body_bytes: u32,
    pub code: i32,
    pub fwht: bool,
    pub resident: bool,
    pub prefill_gpu_mapped: bool,
}

impl Default for CpuExpertSlot {
    fn default() -> Self {
        Self {
            body: core::ptr::null(),
            dn_off: 0,
            aux0: 0,
            aux1: 0,
            body_bytes: 0,
            code: 0,
            fwht: false,
            resident: false,
            prefill_gpu_mapped: false,
        }
    }
}

unsafe impl Send for CpuExpertSlot {}
unsafe impl Sync for CpuExpertSlot {}

/// Transposed 256-element activation superblock (4 x 64-element Q8_1_G64 sub-groups, 384 B).
/// `xd` and `xs4` store scales pre-multiplied by `1.0 / 255.0` so inner S_K kernels have zero `VDIVPS`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct ActSB {
    pub xj: [[i8; 64]; 4],
    pub xd: [f32; 16],
    pub xs4: [f32; 16],
}

impl Default for ActSB {
    fn default() -> Self {
        Self {
            xj: [[0; 64]; 4],
            xd: [0.0; 16],
            xs4: [0.0; 16],
        }
    }
}

const _: () = assert!(core::mem::size_of::<ActSB>() == 384);

/// 2-term residual activation superblock (704 B) for `S8_K` or `--hi-act`.
/// `xd`, `xdb`, and `xs4` store scales pre-multiplied by `1.0 / 255.0`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct ActSBHi {
    pub xj: [[i8; 64]; 4],
    pub xd: [f32; 16],
    pub xs4: [f32; 16],
    pub xjb: [[i8; 64]; 4],
    pub xdb: [f32; 16],
}

impl Default for ActSBHi {
    fn default() -> Self {
        Self {
            xj: [[0; 64]; 4],
            xd: [0.0; 16],
            xs4: [0.0; 16],
            xjb: [[0; 64]; 4],
            xdb: [0.0; 16],
        }
    }
}

const _: () = assert!(core::mem::size_of::<ActSBHi>() == 704);

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_1_G64 {
    pub qs: [i8; 64],
    pub d: f32,
    pub s: f32,
}

impl Default for BlockQ8_1_G64 {
    fn default() -> Self {
        Self {
            qs: [0; 64],
            d: 0.0,
            s: 0.0,
        }
    }
}

/// Runtime check for full Zen 5 AVX-512 VNNI+VBMI+FMA+F16C ISA support.
#[inline]
pub fn has_zen5_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| {
            std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512vnni")
                && std::is_x86_feature_detected!("avx512vbmi")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Decode `ids.len()` token embedding rows from host table `w` into `out` (`[ids.len() * dim]`).
/// Supports `F_Q8ROW` (100), `F_F32` (101), `F_BF16` (102), `F_F16` (103), and `S_K` (`0,1,2,3,4,5,6,8`).
pub fn decode_embedding_rows(
    w: &[u8],
    fmt: i32,
    vocab_size: usize,
    dim: usize,
    ids: &[i32],
    out: &mut [f32],
) {
    assert!(out.len() >= ids.len() * dim, "output buffer too small");
    if ids.is_empty() || dim == 0 {
        return;
    }
    let min_bytes = match fmt {
        F_Q8ROW => vocab_size * (4 + dim),
        F_F32 => vocab_size * dim * 4,
        F_BF16 | F_F16 => vocab_size * dim * 2,
        _ => {
            let sb = superblock_bytes(fmt);
            if sb == 0 {
                out[..ids.len() * dim].fill(0.0);
                return;
            }
            vocab_size * (dim / QK_S) * sb
        }
    };
    if vocab_size > 0 {
        assert!(w.len() >= min_bytes, "embedding weight slice too small");
    }
    unsafe {
        decode_embedding_rows_raw(w.as_ptr(), fmt, vocab_size, dim, ids, out.as_mut_ptr());
    }
}

/// Raw-pointer version of `decode_embedding_rows`.
///
/// # Safety
/// `w` must point to valid embedding table bytes for `vocab_size` rows of dimension `dim` in format `fmt`,
/// and `out` must be valid for `ids.len() * dim` floats.
pub unsafe fn decode_embedding_rows_raw(
    w: *const u8,
    fmt: i32,
    vocab_size: usize,
    dim: usize,
    ids: &[i32],
    out: *mut f32,
) {
    if has_zen5_avx512() {
        k512::decode_embedding_rows_avx512(w, fmt, vocab_size, dim, ids, out);
    } else {
        scalar::decode_embedding_rows_scalar(w, fmt, vocab_size, dim, ids, out);
    }
}

pub fn fwht64_f32(input: &[f32], output: &mut [f32]) {
    assert!(input.len() % 64 == 0 && output.len() >= input.len());
    if has_zen5_avx512() {
        unsafe {
            k512::fwht64_f32_avx512(input.as_ptr(), output.as_mut_ptr(), input.len());
        }
    } else {
        scalar::fwht64_f32_scalar(input, output);
    }
}

pub fn fwht64_f32_inplace(buf: &mut [f32]) {
    assert!(buf.len() % 64 == 0);
    if has_zen5_avx512() {
        unsafe {
            k512::fwht64_f32_avx512(buf.as_ptr(), buf.as_mut_ptr(), buf.len());
        }
    } else {
        let copy = buf.to_vec();
        scalar::fwht64_f32_scalar(&copy, buf);
    }
}

pub fn clamped_relu2_f32(input: &[f32], output: &mut [f32], clamp_scale: f32) {
    assert!(output.len() >= input.len());
    if has_zen5_avx512() {
        unsafe {
            k512::clamped_relu2_f32_avx512(input.as_ptr(), output.as_mut_ptr(), input.len(), clamp_scale);
        }
    } else {
        scalar::clamped_relu2_f32_scalar(input, output, clamp_scale);
    }
}

pub fn dequant_sk_row(raw: &[u8], code: i32, out: &mut [f32]) {
    let sb = superblock_bytes(code);
    assert!(sb > 0 && out.len() % QK_S == 0);
    assert!(raw.len() >= (out.len() / QK_S) * sb);
    if has_zen5_avx512() && code != F_S1_5 {
        unsafe {
            k512::dequant_sk_row_avx512(raw.as_ptr(), code, out.as_mut_ptr(), out.len());
        }
    } else {
        scalar::dequant_sk_row_scalar(raw, code, out);
    }
}

pub fn dot_mxfp4_f32(w: &[u8], s: &[u8], x: &[f32]) -> f32 {
    assert!(x.len() % 32 == 0 && w.len() >= x.len() / 2 && s.len() >= x.len() / 32);
    if has_zen5_avx512() {
        unsafe { k512::dot_mxfp4_ocp_f32_avx512(w.as_ptr(), s.as_ptr(), x.as_ptr(), x.len()) }
    } else {
        scalar::dot_mxfp4_scalar(w, s, x)
    }
}

/// Prepare transposed `ActSB` activation superblocks (with `1.0 / 255.0` folded into scales).
pub fn prep_act_sb(x: &[f32], out: &mut [ActSB], apply_fwht: bool) {
    assert!(x.len() % 256 == 0 && out.len() >= x.len() / 256);
    if has_zen5_avx512() {
        unsafe {
            k512::prep_act_sb_avx512(x.as_ptr(), out.as_mut_ptr(), x.len(), apply_fwht);
        }
    } else {
        let mut x_work;
        let x_src = if apply_fwht {
            x_work = vec![0.0f32; x.len()];
            scalar::fwht64_f32_scalar(x, &mut x_work);
            &x_work[..]
        } else {
            x
        };
        let n_sb = x.len() / 256;
        let mut q0 = [BlockQ8_1_G64::default(); 4];
        for sb in 0..n_sb {
            scalar::quantize_q8_1_g64(&x_src[sb * 256..(sb + 1) * 256], &mut q0);
            for l in 0..4 {
                for k in 0..16 {
                    for j in 0..4 {
                        out[sb].xj[j][l * 16 + k] = q0[l].qs[4 * k + j];
                    }
                }
                let d_scaled = q0[l].d / 255.0f32;
                let xs4_scaled = (0.25f32 * q0[l].s) / 255.0f32;
                for i in 0..4 {
                    out[sb].xd[l * 4 + i] = d_scaled;
                    out[sb].xs4[l * 4 + i] = xs4_scaled;
                }
            }
        }
    }
}

/// Prepare transposed 2-term `ActSBHi` activation superblocks (with `1.0 / 255.0` folded into scales).
pub fn prep_act_sb_hi(x: &[f32], out: &mut [ActSBHi], apply_fwht: bool) {
    assert!(x.len() % 256 == 0 && out.len() >= x.len() / 256);
    if has_zen5_avx512() {
        unsafe {
            k512::prep_act_sb_hi_avx512(x.as_ptr(), out.as_mut_ptr(), x.len(), apply_fwht);
        }
    } else {
        let mut x_work;
        let x_src = if apply_fwht {
            x_work = vec![0.0f32; x.len()];
            scalar::fwht64_f32_scalar(x, &mut x_work);
            &x_work[..]
        } else {
            x
        };
        let n_sb = x.len() / 256;
        let mut q0 = [BlockQ8_1_G64::default(); 4];
        let mut q1 = [BlockQ8_1_G64::default(); 4];
        for sb in 0..n_sb {
            scalar::quantize_q8_1_2term(&x_src[sb * 256..(sb + 1) * 256], &mut q0, &mut q1);
            for l in 0..4 {
                for k in 0..16 {
                    for j in 0..4 {
                        out[sb].xj[j][l * 16 + k] = q0[l].qs[4 * k + j];
                        out[sb].xjb[j][l * 16 + k] = q1[l].qs[4 * k + j];
                    }
                }
                let d0_scaled = q0[l].d / 255.0f32;
                let d1_scaled = q1[l].d / 255.0f32;
                let xs4_scaled = (0.25f32 * (q0[l].s + q1[l].s)) / 255.0f32;
                for i in 0..4 {
                    out[sb].xd[l * 4 + i] = d0_scaled;
                    out[sb].xdb[l * 4 + i] = d1_scaled;
                    out[sb].xs4[l * 4 + i] = xs4_scaled;
                }
            }
        }
    }
}

/// Fused Phase 1 S_K kernel (supports `S1_25`, `S2_K`, `S3_K`, `S4_K`, `S5_K`, `S6_K`, `S8_K`).
///
/// # Safety
/// All pointers must be valid for the given dimensions and alignments (`ActSB`/`ActSBHi` 64-byte aligned).
#[allow(clippy::too_many_arguments)]
pub unsafe fn phase1_sk_fused(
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
    if has_zen5_avx512() {
        k512::phase1_sk_fused_avx512(
            code, w1_rows, row_begin, nrows, ncols, z_base, z_sb_stride, pair_tok, m_e, hi_x,
            h_base, h_sb_stride, h_pair_off, hi_h, apply_fwht, clamp_scale,
        );
    } else {
        panic!("phase1_sk_fused requires Zen 5 AVX-512; use CpuExpertPool for scalar fallback");
    }
}

/// Phase 2 S_K kernel (supports `S1_25`, `S2_K`, `S3_K`, `S4_K`, `S5_K`, `S6_K`, `S8_K`).
///
/// # Safety
/// All pointers must be valid for the given dimensions and alignments (`ActSB`/`ActSBHi` 64-byte aligned).
#[allow(clippy::too_many_arguments)]
pub unsafe fn phase2_sk(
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
    if has_zen5_avx512() {
        k512::phase2_sk_avx512(
            code, w2_rows, row_begin, nrows, ncols, h_base, h_sb_stride, h_pair_off, m_e, hi_h,
            y_base, y_stride, y_pair_off,
        );
    } else {
        panic!("phase2_sk requires Zen 5 AVX-512; use CpuExpertPool for scalar fallback");
    }
}

/// # Safety
/// Caller guarantees pointers and strides are valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn phase1_mxfp4(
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
    if has_zen5_avx512() {
        k512::phase1_mxfp4_avx512(
            w1_w, w1_s, row_begin, nrows, ncols, z_base, pair_tok, pair_off, m_e, h_base, h_stride,
            clamp_scale,
        );
    } else {
        scalar::phase1_mxfp4_scalar(
            w1_w, w1_s, row_begin, nrows, ncols, z_base, pair_tok, pair_off, m_e, h_base, h_stride,
            clamp_scale,
        );
    }
}

/// # Safety
/// Caller guarantees pointers and strides are valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn phase2_mxfp4(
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
    if has_zen5_avx512() {
        k512::phase2_mxfp4_avx512(
            w2_w, w2_s, row_begin, nrows, ncols, h_base, h_stride, pair_off, m_e, y_base, y_stride,
        );
    } else {
        scalar::phase2_mxfp4_scalar(
            w2_w, w2_s, row_begin, nrows, ncols, h_base, h_stride, pair_off, m_e, y_base, y_stride,
        );
    }
}

/// # Safety
/// Caller guarantees pointers and dimensions are valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn combine_weighted(
    t_begin: usize,
    t_end: usize,
    topk: usize,
    latent: usize,
    tok_slot_pair: *const i32,
    topk_w: *const f32,
    y_base: *const f32,
    z_out: *mut f32,
) {
    if has_zen5_avx512() {
        k512::combine_weighted_avx512(
            t_begin, t_end, topk, latent, tok_slot_pair, topk_w, y_base, z_out,
        );
    } else {
        scalar::combine_weighted_scalar(
            t_begin, t_end, topk, latent, tok_slot_pair, topk_w, y_base, z_out,
        );
    }
}
