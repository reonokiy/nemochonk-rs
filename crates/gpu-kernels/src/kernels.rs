// Embedded HSACO loader and zero-allocation RDNA4 kernel launchers

use crate::ffi::*;
use crate::runtime::{hip_check, DevBuf, HipDevice, HipError, HipStream};
use crate::types::{PagedKvF32Ptrs, PagedKvPtrs, SkQ8ActScratch, WeightFmt};
use std::ffi::{c_void, CString};
use std::ptr;

static KERNELS_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.hsaco"));

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct SkKernelBank {
    lin_f32_m4: hipFunction_t,
    lin_f32_m8: hipFunction_t,
    lin_1t_m1_rw2: hipFunction_t,
    lin_1t_m1_rw4: hipFunction_t,
    lin_1t_m2_rw2: hipFunction_t,
    lin_1t_m4_rw2: hipFunction_t,
    lin_1t_m5_rw2: hipFunction_t,
    lin_1t_m8_rw2: hipFunction_t,
    lin_2t_m1_rw2: hipFunction_t,
    lin_2t_m1_rw4: hipFunction_t,
    lin_2t_m2_rw2: hipFunction_t,
    lin_2t_m4_rw2: hipFunction_t,
    lin_2t_m5_rw2: hipFunction_t,
    lin_2t_m8_rw2: hipFunction_t,
    hiocc_1t_m1: hipFunction_t,
    hiocc_1t_m8: hipFunction_t,
    hiocc_2t_m1: hipFunction_t,
    hiocc_2t_m8: hipFunction_t,
    wmma_1t_b16: hipFunction_t,
    wmma_1t_b64: hipFunction_t,
    wmma_1t_b128: hipFunction_t,
    wmma_2t_b16: hipFunction_t,
    wmma_2t_b64: hipFunction_t,
    wmma_2t_b128: hipFunction_t,
    moe_w1_1t: hipFunction_t,
    moe_w1_2t: hipFunction_t,
    moe_w2_1t: hipFunction_t,
    moe_w2_2t: hipFunction_t,
    moe_w1_wmma_1t: hipFunction_t,
    moe_w1_wmma_2t: hipFunction_t,
    moe_w2_wmma_1t: hipFunction_t,
    moe_w2_wmma_2t: hipFunction_t,
    moe_tc1_w1_1t: hipFunction_t,
    moe_tc1_w1_2t: hipFunction_t,
    moe_tc1_w1_f32_1t: hipFunction_t,
    moe_tc1_w1_f32_2t: hipFunction_t,
    moe_tc1_w2_1t: hipFunction_t,
    moe_tc1_w2_2t: hipFunction_t,
    shortlist_1t: hipFunction_t,
    shortlist_2t: hipFunction_t,
    embed_gather: hipFunction_t,
}

#[derive(Clone, Copy)]
struct MoeW32Bank {
    w1_1t: hipFunction_t,
    w1_2t: hipFunction_t,
    w2_1t: hipFunction_t,
    w2_2t: hipFunction_t,
    w1_wmma_b16_1t: hipFunction_t,
    w1_wmma_b16_2t: hipFunction_t,
    w2_wmma_b16_1t: hipFunction_t,
    w2_wmma_b16_2t: hipFunction_t,
    w1_wmma_b32_1t: hipFunction_t,
    w1_wmma_b32_2t: hipFunction_t,
    w2_wmma_b32_1t: hipFunction_t,
    w2_wmma_b32_2t: hipFunction_t,
    w1_sdot_m4_1t: hipFunction_t,
    w1_sdot_m4_2t: hipFunction_t,
    w2_sdot_m4_1t: hipFunction_t,
    w2_sdot_m4_2t: hipFunction_t,
    w1_cv1_1t: hipFunction_t,
    w1_cv1_2t: hipFunction_t,
    w2_cv1_1t: hipFunction_t,
    w2_cv1_2t: hipFunction_t,
    w1_cv1_pipe_1t: hipFunction_t,
    w1_cv1_pipe_2t: hipFunction_t,
    w2_cv1_pipe_1t: hipFunction_t,
    w2_cv1_pipe_2t: hipFunction_t,
    w1_all_1t: hipFunction_t,
    w1_all_2t: hipFunction_t,
    w2_all_1t: hipFunction_t,
    w2_all_2t: hipFunction_t,
    w1_cv2_1t: hipFunction_t,
    w1_cv2_2t: hipFunction_t,
    w2_cv2_1t: hipFunction_t,
    w2_cv2_2t: hipFunction_t,
    tc1_w1_1t: hipFunction_t,
    tc1_w1_2t: hipFunction_t,
    tc1_w1_f32_1t: hipFunction_t,
    tc1_w1_f32_2t: hipFunction_t,
    tc1_w2_1t: hipFunction_t,
    tc1_w2_2t: hipFunction_t,
    w1_1t_nt: hipFunction_t,
    w1_2t_nt: hipFunction_t,
    w2_1t_nt: hipFunction_t,
    w2_2t_nt: hipFunction_t,
    tc1_w1_1t_nt: hipFunction_t,
    tc1_w1_2t_nt: hipFunction_t,
    tc1_w1_f32_1t_nt: hipFunction_t,
    tc1_w1_f32_2t_nt: hipFunction_t,
    tc1_w2_1t_nt: hipFunction_t,
    tc1_w2_2t_nt: hipFunction_t,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct S8kW32Bank {
    m1_1t: hipFunction_t,
    m2_1t: hipFunction_t,
    m4_1t: hipFunction_t,
    m5_1t: hipFunction_t,
    m8_1t: hipFunction_t,
    m1_nt_1t: hipFunction_t,
    m2_nt_1t: hipFunction_t,
    m4_nt_1t: hipFunction_t,
    m5_nt_1t: hipFunction_t,
    m8_nt_1t: hipFunction_t,
    m1_2t: hipFunction_t,
    m2_2t: hipFunction_t,
    m4_2t: hipFunction_t,
    m5_2t: hipFunction_t,
    m6_1t: hipFunction_t,
    m6_2t: hipFunction_t,
    m8_2t: hipFunction_t,
    m1_nt_2t: hipFunction_t,
    m2_nt_2t: hipFunction_t,
    m4_nt_2t: hipFunction_t,
    m5_nt_2t: hipFunction_t,
    m6_nt_1t: hipFunction_t,
    m6_nt_2t: hipFunction_t,
    m8_nt_2t: hipFunction_t,
    kw2_1t: [hipFunction_t; 5],
    kw2_2t: [hipFunction_t; 5],
    kw4_1t: [hipFunction_t; 5],
    kw4_2t: [hipFunction_t; 5],
    hiocc_m1_1t: hipFunction_t,
    hiocc_m2_1t: hipFunction_t,
    hiocc_m4_1t: hipFunction_t,
    hiocc_m6_1t: hipFunction_t,
    hiocc_m8_1t: hipFunction_t,
    hiocc_m1_2t: hipFunction_t,
    hiocc_m2_2t: hipFunction_t,
    hiocc_m4_2t: hipFunction_t,
    hiocc_m6_2t: hipFunction_t,
    hiocc_m8_2t: hipFunction_t,
    hiocc_m1_nt_1t: hipFunction_t,
    hiocc_m8_nt_1t: hipFunction_t,
    hiocc_m1_nt_2t: hipFunction_t,
    hiocc_m8_nt_2t: hipFunction_t,
    wmma_b16n32_1t: hipFunction_t,
    wmma_b16n32_2t: hipFunction_t,
    wmma_b32n32_1t: hipFunction_t,
    wmma_b32n32_2t: hipFunction_t,
    wmma_b16n32_pipe_1t: hipFunction_t,
    wmma_b16n32_pipe_2t: hipFunction_t,
    wmma_b32n32_pipe_1t: hipFunction_t,
    wmma_b32n32_pipe_2t: hipFunction_t,
    wmma_b16n64_pipe_1t: hipFunction_t,
    wmma_b16n64_pipe_2t: hipFunction_t,
    wmma_b32n64_pipe_1t: hipFunction_t,
    wmma_b32n64_pipe_2t: hipFunction_t,
    wmma_b16n16_pipe_1t: hipFunction_t,
    wmma_b16n16_pipe_2t: hipFunction_t,
    wmma_b32n64_1t: hipFunction_t,
    wmma_b32n64_2t: hipFunction_t,
    wmma_b64n64_1t: hipFunction_t,
    wmma_b64n64_2t: hipFunction_t,
    wmma_b16n128_1t: hipFunction_t,
    wmma_b16n128_2t: hipFunction_t,
    wmma_b16n128_nt_1t: hipFunction_t,
    wmma_b16n128_nt_2t: hipFunction_t,
    wmma_b32n128_1t: hipFunction_t,
    wmma_b32n128_2t: hipFunction_t,
    wmma_b32n128_nt_1t: hipFunction_t,
    wmma_b32n128_nt_2t: hipFunction_t,
    wmma_b64n128_1t: hipFunction_t,
    wmma_b64n128_2t: hipFunction_t,
    wmma_b64n128_nt_1t: hipFunction_t,
    wmma_b64n128_nt_2t: hipFunction_t,
    wmma_ver_b16n64_1t: hipFunction_t,
    wmma_ver_b16n64_2t: hipFunction_t,
    wmma_ver_b32n64_1t: hipFunction_t,
    wmma_ver_b32n64_2t: hipFunction_t,
    wmma_xpose_b16n64_kc512_shfl_1t: hipFunction_t,
    wmma_xpose_b16n64_kc512_shfl_2t: hipFunction_t,
    wmma_xpose_b16n64_kc512_lds_1t: hipFunction_t,
    wmma_xpose_b16n64_kc512_lds_2t: hipFunction_t,
    wmma_xpose_b16n64_kc1024_shfl_1t: hipFunction_t,
    wmma_xpose_b16n64_kc1024_shfl_2t: hipFunction_t,
    wmma_xpose_b16n128_kc512_shfl_1t: hipFunction_t,
    wmma_xpose_b16n128_kc512_shfl_2t: hipFunction_t,
    wmma_xpose_b32n64_kc512_shfl_1t: hipFunction_t,
    wmma_xpose_b32n64_kc512_shfl_2t: hipFunction_t,
    wmma_xpose_b32n64_kc512_lds_1t: hipFunction_t,
    wmma_xpose_b32n64_kc512_lds_2t: hipFunction_t,
    wmma_xpose_b32n128_kc512_lds_1t: hipFunction_t,
    wmma_xpose_b32n128_kc512_lds_2t: hipFunction_t,
    xpose_relu2_fwht_q8_b16_1t: hipFunction_t,
    xpose_relu2_fwht_q8_b16_2t: hipFunction_t,
    xpose_relu2_fwht_q8_b16_pipe_1t: hipFunction_t,
    xpose_relu2_fwht_q8_b16_pipe_2t: hipFunction_t,
    xpose_relu2_fwht_q8_b32_1t: hipFunction_t,
    xpose_relu2_fwht_q8_b32_2t: hipFunction_t,
    shortlist_1t: hipFunction_t,
    shortlist_2t: hipFunction_t,
    shortlist_1t_gated: hipFunction_t,
    shortlist_2t_gated: hipFunction_t,
    embed_gather: hipFunction_t,
    relu2_fwht_q8_1t: [hipFunction_t; 5],
    relu2_fwht_q8_2t: [hipFunction_t; 5],
    relu2_fwht_q8_kw2_1t: [hipFunction_t; 5],
    relu2_fwht_q8_kw2_2t: [hipFunction_t; 5],
}

pub use crate::types::GroupedMoeBuffers;

pub struct Rdna4Kernels {
    module: hipModule_t,

    // Norms & wide residual
    k_init_streams: hipFunction_t,
    k_init_streams_f4: hipFunction_t,
    k_wide_read_rmsnorm: hipFunction_t,
    k_wide_read_rmsnorm_q8: hipFunction_t,
    k_wide_write: hipFunction_t,
    k_wide_write_f4: hipFunction_t,
    k_wide_write_rmsnorm_q8: hipFunction_t,
    k_wide_write_rmsnorm_q8_s3_d3072: hipFunction_t,
    k_rmsnorm_f32: hipFunction_t,
    k_rmsnorm_q8: hipFunction_t,
    k_add_rmsnorm_f32: hipFunction_t,
    k_add_rmsnorm_q8: hipFunction_t,
    k_mtp_concat_rmsnorm: hipFunction_t,
    k_mtp_concat_rmsnorm_q8: hipFunction_t,
    k_layernorm_f32: hipFunction_t,
    k_add3_f32: hipFunction_t,
    k_add_f32: hipFunction_t,
    k_clamped_relu2_f32: hipFunction_t,
    k_clamped_relu2_fwht_q8: hipFunction_t,
    k_fwht64_f32: hipFunction_t,
    k_quant_x_q8_g64: hipFunction_t,
    k_fwht64_quant_q8_g64: hipFunction_t,

    // GDP
    k_gdp_conv_silu_update_all: hipFunction_t,
    k_gdp_l2_norm_qk: hipFunction_t,
    k_gdp_conv_silu_l2norm: hipFunction_t,
    k_gdp_conv_silu_l2norm_tree: hipFunction_t,
    k_gdp_conv_silu_l2norm_replay_tree: hipFunction_t,
    k_gdp_recurrent_scan_dk128_k3: hipFunction_t,
    k_gdp_recurrent_scan_dk128_k3_rw1: hipFunction_t,
    k_gdp_recurrent_scan_dk64_k3: hipFunction_t,
    k_gdp_recurrent_scan_dk128_k3_gated: hipFunction_t,
    k_gdp_recurrent_scan_dk64_k3_gated: hipFunction_t,
    k_gdp_recurrent_scan_dk128_k3_rw1_f4: hipFunction_t,
    k_gdp_recurrent_scan_dk128_k3_rw1_silu_gate: hipFunction_t,
    k_gdp_chunk_wy_dk128_k3_gated: hipFunction_t,
    k_gdp_rmsnorm_inplace: hipFunction_t,
    k_gdp_rmsnorm_gated_inplace: hipFunction_t,
    k_gdp_recurrent_scan_gated_tree_dk128_dv128_k3_w32: hipFunction_t,
    k_gdp_recurrent_scan_gated_tree_dk128_dv128_k3_w16: hipFunction_t,
    k_gdp_recurrent_scan_gated_tree_dk128_dv64_k3_w16: hipFunction_t,
    k_gdp_chunk_wy_p1_dk128_dv64_k3: hipFunction_t,
    k_gdp_chunk_wy_p2_dk128_dv64_k3: hipFunction_t,
    k_replay_gdp_conv_all_layers_tree: hipFunction_t,
    k_replay_gdp_scan_all_layers_tree: hipFunction_t,
    k_gdp_recurrent_scan_generic: hipFunction_t,
    k_gdp_recurrent_scan_tree_dk128_k3: hipFunction_t,
    k_gdp_recurrent_scan_tree_generic: hipFunction_t,
    k_gdp_recurrent_scan_replay_tree_dk128_k3: hipFunction_t,
    k_gdp_recurrent_scan_replay_tree_generic: hipFunction_t,
    k_gdp_rmsnorm_gated: hipFunction_t,

    // Paged Attn + DSA
    k_quant_kv_paged_fp8: hipFunction_t,
    k_copy_kv_paged_f32: hipFunction_t,
    k_qdq_fp8_128_inplace: hipFunction_t,
    k_quant_idxk_paged_fp8: hipFunction_t,
    k_copy_idxk_paged_f32: hipFunction_t,
    k_dsa_idx_scores_paged_fp8: hipFunction_t,
    k_dsa_idx_scores_paged_f32: hipFunction_t,
    k_dsa_idx_scores_paged_fp8_tree: hipFunction_t,
    k_dsa_idx_scores_paged_f32_tree: hipFunction_t,
    k_dsa_topk_select: hipFunction_t,
    k_sparse_mqa_attn_paged_fp8: hipFunction_t,
    k_sparse_mqa_attn_paged_f32: hipFunction_t,
    k_sparse_mqa_attn_paged_fp8_tree: hipFunction_t,
    k_sparse_mqa_attn_paged_f32_tree: hipFunction_t,
    k_compact_paged_kv_rows_fp8: hipFunction_t,
    k_compact_paged_kv_rows_f32: hipFunction_t,
    k_compact_paged_kv_all_layers_fp8_ctrl: hipFunction_t,
    k_flash_mqa_paged_dense_fp8: hipFunction_t,
    k_flash_mqa_paged_dense_f32: hipFunction_t,
    k_flash_mqa_paged_sparse_fp8: hipFunction_t,
    k_flash_mqa_paged_sparse_f32: hipFunction_t,
    k_flash_mqa_paged_fp8_tree_t8: hipFunction_t,
    k_flash_mqa_paged_fp8_tree_t16: hipFunction_t,
    k_mqa_reduce_splits: hipFunction_t,

    // Linear non-S_K
    k_linear_q8row_m4: hipFunction_t,
    k_linear_q8row_m8: hipFunction_t,
    k_linear_f32_m4: hipFunction_t,
    k_linear_f32_m8: hipFunction_t,
    k_linear_f32_hiocc_m4: hipFunction_t,
    k_linear_f32_hiocc_m8: hipFunction_t,
    k_linear_bf16_m4: hipFunction_t,
    k_linear_bf16_m8: hipFunction_t,
    k_linear_f16_m4: hipFunction_t,
    k_linear_f16_m8: hipFunction_t,
    k_linear_mxfp4_m4: hipFunction_t,
    k_linear_mxfp4_m8: hipFunction_t,
    k_linear_bf16x2_gemv: [hipFunction_t; 5],
    k_linear_bf16x2_hiocc: [hipFunction_t; 5],
    k_linear_bf16x2_wmma_b16n64: hipFunction_t,
    k_linear_bf16x2_wmma_b16n32: hipFunction_t,
    k_linear_bf16x2_wmma_b16n32_splitk: hipFunction_t,
    k_linear_bf16x2_lds_b16n4_k512: hipFunction_t,
    k_linear_bf16x2_lds_b16n4_k256: hipFunction_t,
    k_linear_bf16x2_wmma_b32n64: hipFunction_t,
    k_linear_bf16x2_wmma_b16n16_kw4: hipFunction_t,
    k_linear_bf16x2_wmma_b16n16_kw8: hipFunction_t,
    k_moe_pro_down_fwht_and_gate_w32_1t_b16: hipFunction_t,
    k_moe_pro_down_fwht_and_gate_w32_2t_b16: hipFunction_t,
    k_moe_pro_down_fwht_and_gate_w32_1t_b32: hipFunction_t,
    k_moe_pro_down_fwht_and_gate_w32_2t_b32: hipFunction_t,
    k_layernorm_fwht_q8: hipFunction_t,
    k_attn_prep_kv_idx_paged_fp8: hipFunction_t,

    // MoE common + MXFP4 + W32
    k_moe_route_topk: hipFunction_t,
    k_pack_moe_d2h: hipFunction_t,
    k_write_moe_doorbell: hipFunction_t,
    k_write_moe_doorbell_nt: hipFunction_t,
    k_copy_moe_doorbell_payload: hipFunction_t,
    k_signal_moe_doorbell_seq: hipFunction_t,
    k_moe_fwht_route_topk_doorbell: hipFunction_t,
    k_wait_add_mapped_cpu_moe: hipFunction_t,
    k_wait_add_or_write_mapped_cpu_moe: hipFunction_t,
    k_wait_add_or_write_mapped_cpu_moe_skip: hipFunction_t,
    k_wait_add_cpu_moe_rmsnorm_q8: hipFunction_t,
    k_reduce_moe_pairs_wait_cpu_rmsnorm_q8: hipFunction_t,
    k_reduce_moe_pairs_wait_cpu_rmsnorm_q8_multi: hipFunction_t,
    #[allow(dead_code)]
    k_moe_build_gpu_groups: hipFunction_t,
    k_moe_build_gpu_groups_z: hipFunction_t,
    k_moe_build_gpu_groups_zq8: hipFunction_t,
    k_moe_build_gpu_groups_yp_zq8: hipFunction_t,
    k_moe_grouped_w1_mxfp4: hipFunction_t,
    k_moe_grouped_w2_mxfp4: hipFunction_t,

    // Logits & Embed
    k_logits_top256_stage1: hipFunction_t,
    k_logits_top256_stage1_gated: hipFunction_t,
    k_logits_top256_stage2: hipFunction_t,
    k_logits_top256_stage2_gated: hipFunction_t,
    k_logits_shortlist_q8row: hipFunction_t,
    k_logits_shortlist_f32: hipFunction_t,
    k_logits_shortlist_bf16: hipFunction_t,
    k_logits_shortlist_f16: hipFunction_t,
    k_embed_gather_q8row: hipFunction_t,
    k_embed_gather_f32: hipFunction_t,
    k_embed_gather_bf16: hipFunction_t,
    k_embed_gather_f16: hipFunction_t,
    k_assemble_verify_ids: hipFunction_t,

    // Bit-plane vhead & SuffixIndex + Hybrid Tree
    k_vhead_bp_prep_tc: hipFunction_t,
    k_vhead_bp_stage1_tc: hipFunction_t,
    k_vhead_bp_seed_exact: hipFunction_t,
    k_vhead_bp_filter: hipFunction_t,
    k_vhead_bp_stage2_exact: hipFunction_t,
    k_vhead_bp_seed_top3_exact: hipFunction_t,
    k_vhead_bp_stage2_top3_exact: hipFunction_t,
    k_vhead_bp_draft_quant: hipFunction_t,
    k_vhead_bp_draft_scan_tc: hipFunction_t,
    k_vhead_bp_draft_gemv_m1: hipFunction_t,
    k_vhead_bp_draft_gemv_m1_k3072: hipFunction_t,
    k_vhead_bp_draft_gemv_m2_k3072: hipFunction_t,
    k_vhead_bp_draft_gemv_m3_k3072: hipFunction_t,
    k_mtp_pack_2beam_d1: hipFunction_t,
    k_mtp_unpack_2beam_d1: hipFunction_t,
    k_mtp_pack_3beam: hipFunction_t,
    k_mtp_pack_3beam_chain: hipFunction_t,
    k_mtp_unpack_3beam: hipFunction_t,
    k_vhead_bp_draft_extra_scan: hipFunction_t,
    k_vhead_bp_draft_select32: hipFunction_t,
    k_vhead_bp_draft_rescore32: hipFunction_t,
    k_vhead_bp_draft_top3_from32: hipFunction_t,
    k_linear_s8k_bitplane_full_m1: hipFunction_t,
    k_linear_s8k_bitplane_full_m8: hipFunction_t,
    k_suffix_reset: hipFunction_t,
    k_suffix_ingest_bulk_write: hipFunction_t,
    k_suffix_ingest_bulk_index: hipFunction_t,
    k_suffix_advance_len: hipFunction_t,
    k_suffix_ingest_keep: hipFunction_t,
    k_suffix_query: hipFunction_t,
    k_build_hybrid_tree: hipFunction_t,
    k_tree_accept: hipFunction_t,

    // S_K banks indexed 0..8 (0=S1_25,1=S1_5,2=S2_K,3=S3_K,4=S4_K,5=S5_K,6=S6_K,7=S8_K)
    sk_banks: [SkKernelBank; 8],
    moe_w32_s2k: MoeW32Bank,
    moe_w32_s3k: MoeW32Bank,
    s8k_w32: S8kW32Bank,
}

unsafe impl Send for Rdna4Kernels {}
unsafe impl Sync for Rdna4Kernels {}

fn get_fn(module: hipModule_t, name: &str) -> Result<hipFunction_t, HipError> {
    let cname = CString::new(name).unwrap();
    let mut f: hipFunction_t = ptr::null_mut();
    let rc = unsafe { hipModuleGetFunction(&mut f, module, cname.as_ptr()) };
    if rc != HIP_SUCCESS || f.is_null() {
        return Err(HipError {
            code: rc,
            context: "hipModuleGetFunction",
            message: format!("failed to resolve kernel '{name}'"),
        });
    }
    Ok(f)
}

#[inline]
unsafe fn launch(
    func: hipFunction_t,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_bytes: u32,
    stream: &HipStream,
    params: &mut [*mut c_void],
) -> Result<(), HipError> {
    hip_check(
        hipModuleLaunchKernel(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            shared_bytes,
            stream.raw(),
            params.as_mut_ptr(),
            ptr::null_mut(),
        ),
        "hipModuleLaunchKernel",
    )
}

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

#[inline]
fn sk_bank_idx(fmt: WeightFmt) -> Option<usize> {
    match fmt {
        WeightFmt::S1_25 => Some(0),
        WeightFmt::S1_5 => Some(1),
        WeightFmt::S2K => Some(2),
        WeightFmt::S3K => Some(3),
        WeightFmt::S4K => Some(4),
        WeightFmt::S5K => Some(5),
        WeightFmt::S6K => Some(6),
        WeightFmt::S8K => Some(7),
        _ => None,
    }
}

pub fn mqa_partial_floats(t: usize, n_heads: usize, head_dim: usize) -> usize {
    t * n_heads * 32 * (head_dim + 2)
}

/// Pack `<= 8` signed tree parent indices (`-1` for root or `0..7`) into a single `u64` scalar (`byte t = parent[t] as i8 as u8`).
pub fn pack_tree_parents_u64(parents: &[i32]) -> u64 {
    let mut out = 0u64;
    for (i, &p) in parents.iter().take(8).enumerate() {
        out |= ((p as i8 as u8) as u64) << (i * 8);
    }
    out
}

/// Pack `<= 8` node ancestor bitmasks (`bit j` set iff node `j` is self or ancestor of node `i`) into `u64` (`byte i = mask[i]`).
pub fn pack_tree_anc_masks_u64(parents: &[i32]) -> u64 {
    let mut masks = [0u8; 8];
    let n = parents.len().min(8);
    let mut out = 0u64;
    for i in 0..n {
        let p = parents[i];
        let mut m = 1u8 << i;
        if p >= 0 && (p as usize) < i {
            m |= masks[p as usize];
        }
        masks[i] = m;
        out |= (m as u64) << (i * 8);
    }
    out
}

/// Pack `<= 8` row offsets (`0..=255`) into `u64` (`byte i = offsets[i] as u8`) for `compact_paged_kv_rows*`.
pub fn pack_u8_path_u64(offsets: &[usize]) -> u64 {
    let mut out = 0u64;
    for (i, &o) in offsets.iter().take(8).enumerate() {
        out |= ((o as u8) as u64) << (i * 8);
    }
    out
}

/// Pack `<= 16` parent indices (`-1..=15`) into `[lo, hi]` `u64` pair for `T <= 16` tree kernels.
pub fn pack_tree_parents_u64x2(parents: &[i32]) -> [u64; 2] {
    let mut out = [0u64; 2];
    for (i, &p) in parents.iter().take(16).enumerate() {
        out[i >> 3] |= ((p as i8 as u8) as u64) << ((i & 7) * 8);
    }
    out
}

/// Pack `<= 16` ancestor bitmasks (`16` bits per node) into `[u64; 4]` for `T <= 16` DSA/MQA tree kernels.
pub fn pack_tree_anc_masks_u16_u64x4(parents: &[i32]) -> [u64; 4] {
    let mut masks = [0u16; 16];
    let n = parents.len().min(16);
    let mut out = [0u64; 4];
    for i in 0..n {
        let p = parents[i];
        let mut m = 1u16 << i;
        if p >= 0 && (p as usize) < i {
            m |= masks[p as usize];
        }
        masks[i] = m;
        out[i >> 2] |= (m as u64) << ((i & 3) * 16);
    }
    out
}

/// Pack `<= 16` row offsets (`0..=255`) into `[lo, hi]` `u64` pair for `compact_paged_kv_rows*_t16`.
pub fn pack_u8_path_u64x2(offsets: &[usize]) -> [u64; 2] {
    let mut out = [0u64; 2];
    for (i, &o) in offsets.iter().take(16).enumerate() {
        out[i >> 3] |= ((o as u8) as u64) << ((i & 7) * 8);
    }
    out
}

#[inline]
fn unpack_anc_u8_to_u16_u64x2(packed_u8: u64) -> (u64, u64) {
    let mut lo = 0u64;
    let mut hi = 0u64;
    for i in 0..4usize {
        let b = (packed_u8 >> (i * 8)) & 0xFF;
        lo |= b << (i * 16);
    }
    for i in 0..4usize {
        let b = (packed_u8 >> ((i + 4) * 8)) & 0xFF;
        hi |= b << (i * 16);
    }
    (lo, hi)
}

impl Rdna4Kernels {
    pub fn load(dev: &HipDevice) -> Result<Self, HipError> {
        dev.set_current()?;
        let mut module: hipModule_t = ptr::null_mut();
        hip_check(
            unsafe { hipModuleLoadData(&mut module, KERNELS_HSACO.as_ptr() as *const c_void) },
            "hipModuleLoadData",
        )?;

        let res = (|| -> Result<Self, HipError> {
            let load_bank = |tag: &str| -> Result<SkKernelBank, HipError> {
                Ok(SkKernelBank {
                    lin_f32_m4: get_fn(module, &format!("k_lin_f32_{tag}_m4"))?,
                    lin_f32_m8: get_fn(module, &format!("k_lin_f32_{tag}_m8"))?,
                    lin_1t_m1_rw2: get_fn(module, &format!("k_lin_1t_{tag}_m1_rw2"))?,
                    lin_1t_m1_rw4: get_fn(module, &format!("k_lin_1t_{tag}_m1_rw4"))?,
                    lin_1t_m2_rw2: get_fn(module, &format!("k_lin_1t_{tag}_m2_rw2"))?,
                    lin_1t_m4_rw2: get_fn(module, &format!("k_lin_1t_{tag}_m4_rw2"))?,
                    lin_1t_m5_rw2: get_fn(module, &format!("k_lin_1t_{tag}_m5_rw2"))?,
                    lin_1t_m8_rw2: get_fn(module, &format!("k_lin_1t_{tag}_m8_rw2"))?,
                    lin_2t_m1_rw2: get_fn(module, &format!("k_lin_2t_{tag}_m1_rw2"))?,
                    lin_2t_m1_rw4: get_fn(module, &format!("k_lin_2t_{tag}_m1_rw4"))?,
                    lin_2t_m2_rw2: get_fn(module, &format!("k_lin_2t_{tag}_m2_rw2"))?,
                    lin_2t_m4_rw2: get_fn(module, &format!("k_lin_2t_{tag}_m4_rw2"))?,
                    lin_2t_m5_rw2: get_fn(module, &format!("k_lin_2t_{tag}_m5_rw2"))?,
                    lin_2t_m8_rw2: get_fn(module, &format!("k_lin_2t_{tag}_m8_rw2"))?,
                    hiocc_1t_m1: get_fn(module, &format!("k_lin_hiocc_1t_{tag}_m1"))?,
                    hiocc_1t_m8: get_fn(module, &format!("k_lin_hiocc_1t_{tag}_m8"))?,
                    hiocc_2t_m1: get_fn(module, &format!("k_lin_hiocc_2t_{tag}_m1"))?,
                    hiocc_2t_m8: get_fn(module, &format!("k_lin_hiocc_2t_{tag}_m8"))?,
                    wmma_1t_b16: get_fn(module, &format!("k_wmma_1t_{tag}_b16"))?,
                    wmma_1t_b64: get_fn(module, &format!("k_wmma_1t_{tag}_b64"))?,
                    wmma_1t_b128: get_fn(module, &format!("k_wmma_1t_{tag}_b128"))?,
                    wmma_2t_b16: get_fn(module, &format!("k_wmma_2t_{tag}_b16"))?,
                    wmma_2t_b64: get_fn(module, &format!("k_wmma_2t_{tag}_b64"))?,
                    wmma_2t_b128: get_fn(module, &format!("k_wmma_2t_{tag}_b128"))?,
                    moe_w1_1t: get_fn(module, &format!("k_moe_w1_1t_{tag}"))?,
                    moe_w1_2t: get_fn(module, &format!("k_moe_w1_2t_{tag}"))?,
                    moe_w2_1t: get_fn(module, &format!("k_moe_w2_1t_{tag}"))?,
                    moe_w2_2t: get_fn(module, &format!("k_moe_w2_2t_{tag}"))?,
                    moe_w1_wmma_1t: get_fn(module, &format!("k_moe_w1_wmma_1t_{tag}"))?,
                    moe_w1_wmma_2t: get_fn(module, &format!("k_moe_w1_wmma_2t_{tag}"))?,
                    moe_w2_wmma_1t: get_fn(module, &format!("k_moe_w2_wmma_1t_{tag}"))?,
                    moe_w2_wmma_2t: get_fn(module, &format!("k_moe_w2_wmma_2t_{tag}"))?,
                    moe_tc1_w1_1t: get_fn(module, &format!("k_moe_tc1_w1_1t_{tag}"))?,
                    moe_tc1_w1_2t: get_fn(module, &format!("k_moe_tc1_w1_2t_{tag}"))?,
                    moe_tc1_w1_f32_1t: get_fn(module, &format!("k_moe_tc1_w1_f32_1t_{tag}"))?,
                    moe_tc1_w1_f32_2t: get_fn(module, &format!("k_moe_tc1_w1_f32_2t_{tag}"))?,
                    moe_tc1_w2_1t: get_fn(module, &format!("k_moe_tc1_w2_1t_{tag}"))?,
                    moe_tc1_w2_2t: get_fn(module, &format!("k_moe_tc1_w2_2t_{tag}"))?,
                    shortlist_1t: get_fn(module, &format!("k_logits_shortlist_1t_{tag}"))?,
                    shortlist_2t: get_fn(module, &format!("k_logits_shortlist_2t_{tag}"))?,
                    embed_gather: get_fn(module, &format!("k_embed_gather_{tag}"))?,
                })
            };

            let load_w32 = |tag: &str| -> Result<MoeW32Bank, HipError> {
                Ok(MoeW32Bank {
                    w1_1t: get_fn(module, &format!("k_moe_w1_1t_{tag}_w32"))?,
                    w1_2t: get_fn(module, &format!("k_moe_w1_2t_{tag}_w32"))?,
                    w2_1t: get_fn(module, &format!("k_moe_w2_1t_{tag}_w32"))?,
                    w2_2t: get_fn(module, &format!("k_moe_w2_2t_{tag}_w32"))?,
                    w1_wmma_b16_1t: get_fn(module, &format!("k_moe_w32_w1_wmma_b16_1t_{tag}"))?,
                    w1_wmma_b16_2t: get_fn(module, &format!("k_moe_w32_w1_wmma_b16_2t_{tag}"))?,
                    w2_wmma_b16_1t: get_fn(module, &format!("k_moe_w32_w2_wmma_b16_1t_{tag}"))?,
                    w2_wmma_b16_2t: get_fn(module, &format!("k_moe_w32_w2_wmma_b16_2t_{tag}"))?,
                    w1_wmma_b32_1t: get_fn(module, &format!("k_moe_w32_w1_wmma_b32_1t_{tag}"))?,
                    w1_wmma_b32_2t: get_fn(module, &format!("k_moe_w32_w1_wmma_b32_2t_{tag}"))?,
                    w2_wmma_b32_1t: get_fn(module, &format!("k_moe_w32_w2_wmma_b32_1t_{tag}"))?,
                    w2_wmma_b32_2t: get_fn(module, &format!("k_moe_w32_w2_wmma_b32_2t_{tag}"))?,
                    w1_sdot_m4_1t: get_fn(module, &format!("k_moe_w32_w1_sdot_m4_1t_{tag}"))?,
                    w1_sdot_m4_2t: get_fn(module, &format!("k_moe_w32_w1_sdot_m4_2t_{tag}"))?,
                    w2_sdot_m4_1t: get_fn(module, &format!("k_moe_w32_w2_sdot_m4_1t_{tag}"))?,
                    w2_sdot_m4_2t: get_fn(module, &format!("k_moe_w32_w2_sdot_m4_2t_{tag}"))?,
                    w1_cv1_1t: get_fn(module, &format!("k_moe_w32_w1_cv1_1t_{tag}"))?,
                    w1_cv1_2t: get_fn(module, &format!("k_moe_w32_w1_cv1_2t_{tag}"))?,
                    w2_cv1_1t: get_fn(module, &format!("k_moe_w32_w2_cv1_1t_{tag}"))?,
                    w2_cv1_2t: get_fn(module, &format!("k_moe_w32_w2_cv1_2t_{tag}"))?,
                    w1_cv1_pipe_1t: get_fn(module, &format!("k_moe_w32_w1_cv1_pipe_1t_{tag}"))?,
                    w1_cv1_pipe_2t: get_fn(module, &format!("k_moe_w32_w1_cv1_pipe_2t_{tag}"))?,
                    w2_cv1_pipe_1t: get_fn(module, &format!("k_moe_w32_w2_cv1_pipe_1t_{tag}"))?,
                    w2_cv1_pipe_2t: get_fn(module, &format!("k_moe_w32_w2_cv1_pipe_2t_{tag}"))?,
                    w1_all_1t: get_fn(module, &format!("k_moe_w32_w1_all_1t_{tag}"))?,
                    w1_all_2t: get_fn(module, &format!("k_moe_w32_w1_all_2t_{tag}"))?,
                    w2_all_1t: get_fn(module, &format!("k_moe_w32_w2_all_1t_{tag}"))?,
                    w2_all_2t: get_fn(module, &format!("k_moe_w32_w2_all_2t_{tag}"))?,
                    w1_cv2_1t: get_fn(module, &format!("k_moe_w32_w1_cv2_1t_{tag}"))?,
                    w1_cv2_2t: get_fn(module, &format!("k_moe_w32_w1_cv2_2t_{tag}"))?,
                    w2_cv2_1t: get_fn(module, &format!("k_moe_w32_w2_cv2_1t_{tag}"))?,
                    w2_cv2_2t: get_fn(module, &format!("k_moe_w32_w2_cv2_2t_{tag}"))?,
                    tc1_w1_1t: get_fn(module, &format!("k_moe_tc1_w1_1t_{tag}_w32"))?,
                    tc1_w1_2t: get_fn(module, &format!("k_moe_tc1_w1_2t_{tag}_w32"))?,
                    tc1_w1_f32_1t: get_fn(module, &format!("k_moe_tc1_w1_f32_1t_{tag}_w32"))?,
                    tc1_w1_f32_2t: get_fn(module, &format!("k_moe_tc1_w1_f32_2t_{tag}_w32"))?,
                    tc1_w2_1t: get_fn(module, &format!("k_moe_tc1_w2_1t_{tag}_w32"))?,
                    tc1_w2_2t: get_fn(module, &format!("k_moe_tc1_w2_2t_{tag}_w32"))?,
                    w1_1t_nt: get_fn(module, &format!("k_moe_w1_1t_{tag}_w32_nt"))?,
                    w1_2t_nt: get_fn(module, &format!("k_moe_w1_2t_{tag}_w32_nt"))?,
                    w2_1t_nt: get_fn(module, &format!("k_moe_w2_1t_{tag}_w32_nt"))?,
                    w2_2t_nt: get_fn(module, &format!("k_moe_w2_2t_{tag}_w32_nt"))?,
                    tc1_w1_1t_nt: get_fn(module, &format!("k_moe_tc1_w1_1t_{tag}_w32_nt"))?,
                    tc1_w1_2t_nt: get_fn(module, &format!("k_moe_tc1_w1_2t_{tag}_w32_nt"))?,
                    tc1_w1_f32_1t_nt: get_fn(module, &format!("k_moe_tc1_w1_f32_1t_{tag}_w32_nt"))?,
                    tc1_w1_f32_2t_nt: get_fn(module, &format!("k_moe_tc1_w1_f32_2t_{tag}_w32_nt"))?,
                    tc1_w2_1t_nt: get_fn(module, &format!("k_moe_tc1_w2_1t_{tag}_w32_nt"))?,
                    tc1_w2_2t_nt: get_fn(module, &format!("k_moe_tc1_w2_2t_{tag}_w32_nt"))?,
                })
            };

            let s8k_w32 = S8kW32Bank {
                m1_1t: get_fn(module, "k_lin_w32_1t_s8_k_m1")?,
                m2_1t: get_fn(module, "k_lin_w32_1t_s8_k_m2")?,
                m4_1t: get_fn(module, "k_lin_w32_1t_s8_k_m4")?,
                m5_1t: get_fn(module, "k_lin_w32_1t_s8_k_m5")?,
                m8_1t: get_fn(module, "k_lin_w32_1t_s8_k_m8")?,
                m1_nt_1t: get_fn(module, "k_lin_w32_1t_s8_k_m1_nt")?,
                m2_nt_1t: get_fn(module, "k_lin_w32_1t_s8_k_m2_nt")?,
                m4_nt_1t: get_fn(module, "k_lin_w32_1t_s8_k_m4_nt")?,
                m5_nt_1t: get_fn(module, "k_lin_w32_1t_s8_k_m5_nt")?,
                m8_nt_1t: get_fn(module, "k_lin_w32_1t_s8_k_m8_nt")?,
                m1_2t: get_fn(module, "k_lin_w32_2t_s8_k_m1")?,
                m2_2t: get_fn(module, "k_lin_w32_2t_s8_k_m2")?,
                m4_2t: get_fn(module, "k_lin_w32_2t_s8_k_m4")?,
                m5_2t: get_fn(module, "k_lin_w32_2t_s8_k_m5")?,
                m6_1t: get_fn(module, "k_lin_w32_1t_s8_k_m6")?,
                m6_2t: get_fn(module, "k_lin_w32_2t_s8_k_m6")?,
                m8_2t: get_fn(module, "k_lin_w32_2t_s8_k_m8")?,
                m1_nt_2t: get_fn(module, "k_lin_w32_2t_s8_k_m1_nt")?,
                m2_nt_2t: get_fn(module, "k_lin_w32_2t_s8_k_m2_nt")?,
                m4_nt_2t: get_fn(module, "k_lin_w32_2t_s8_k_m4_nt")?,
                m5_nt_2t: get_fn(module, "k_lin_w32_2t_s8_k_m5_nt")?,
                m6_nt_1t: get_fn(module, "k_lin_w32_1t_s8_k_m6_nt")?,
                m6_nt_2t: get_fn(module, "k_lin_w32_2t_s8_k_m6_nt")?,
                m8_nt_2t: get_fn(module, "k_lin_w32_2t_s8_k_m8_nt")?,
                kw2_1t: [
                    get_fn(module, "k_lin_w32_1t_s8_k_kw2_m1")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_kw2_m2")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_kw2_m4")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_kw2_m6")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_kw2_m8")?,
                ],
                kw2_2t: [
                    get_fn(module, "k_lin_w32_2t_s8_k_kw2_m1")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_kw2_m2")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_kw2_m4")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_kw2_m6")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_kw2_m8")?,
                ],
                kw4_1t: [
                    get_fn(module, "k_lin_w32_1t_s8_k_kw4_m1")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_kw4_m2")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_kw4_m4")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_kw4_m6")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_kw4_m8")?,
                ],
                kw4_2t: [
                    get_fn(module, "k_lin_w32_2t_s8_k_kw4_m1")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_kw4_m2")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_kw4_m4")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_kw4_m6")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_kw4_m8")?,
                ],
                hiocc_m1_1t: get_fn(module, "k_lin_w32_hiocc_1t_s8_k_m1")?,
                hiocc_m2_1t: get_fn(module, "k_lin_w32_hiocc_1t_s8_k_m2")?,
                hiocc_m4_1t: get_fn(module, "k_lin_w32_hiocc_1t_s8_k_m4")?,
                hiocc_m6_1t: get_fn(module, "k_lin_w32_hiocc_1t_s8_k_m6")?,
                hiocc_m8_1t: get_fn(module, "k_lin_w32_hiocc_1t_s8_k_m8")?,
                hiocc_m1_2t: get_fn(module, "k_lin_w32_hiocc_2t_s8_k_m1")?,
                hiocc_m2_2t: get_fn(module, "k_lin_w32_hiocc_2t_s8_k_m2")?,
                hiocc_m4_2t: get_fn(module, "k_lin_w32_hiocc_2t_s8_k_m4")?,
                hiocc_m6_2t: get_fn(module, "k_lin_w32_hiocc_2t_s8_k_m6")?,
                hiocc_m8_2t: get_fn(module, "k_lin_w32_hiocc_2t_s8_k_m8")?,
                hiocc_m1_nt_1t: get_fn(module, "k_lin_w32_hiocc_1t_s8_k_m1_nt")?,
                hiocc_m8_nt_1t: get_fn(module, "k_lin_w32_hiocc_1t_s8_k_m8_nt")?,
                hiocc_m1_nt_2t: get_fn(module, "k_lin_w32_hiocc_2t_s8_k_m1_nt")?,
                hiocc_m8_nt_2t: get_fn(module, "k_lin_w32_hiocc_2t_s8_k_m8_nt")?,
                wmma_b16n32_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b16n32")?,
                wmma_b16n32_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b16n32")?,
                wmma_b32n32_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b32n32")?,
                wmma_b32n32_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b32n32")?,
                wmma_b16n32_pipe_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b16n32_pipe")?,
                wmma_b16n32_pipe_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b16n32_pipe")?,
                wmma_b32n32_pipe_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b32n32_pipe")?,
                wmma_b32n32_pipe_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b32n32_pipe")?,
                wmma_b16n64_pipe_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b16n64_pipe")?,
                wmma_b16n64_pipe_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b16n64_pipe")?,
                wmma_b32n64_pipe_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b32n64_pipe")?,
                wmma_b32n64_pipe_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b32n64_pipe")?,
                wmma_b16n16_pipe_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b16n16_pipe")?,
                wmma_b16n16_pipe_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b16n16_pipe")?,
                wmma_b32n64_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b32n64")?,
                wmma_b32n64_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b32n64")?,
                wmma_b64n64_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b64n64")?,
                wmma_b64n64_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b64n64")?,
                wmma_b16n128_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b16n128")?,
                wmma_b16n128_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b16n128")?,
                wmma_b16n128_nt_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b16n128_nt")?,
                wmma_b16n128_nt_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b16n128_nt")?,
                wmma_b32n128_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b32n128")?,
                wmma_b32n128_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b32n128")?,
                wmma_b32n128_nt_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b32n128_nt")?,
                wmma_b32n128_nt_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b32n128_nt")?,
                wmma_b64n128_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b64n128")?,
                wmma_b64n128_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b64n128")?,
                wmma_b64n128_nt_1t: get_fn(module, "k_wmma_w32_1t_s8_k_b64n128_nt")?,
                wmma_b64n128_nt_2t: get_fn(module, "k_wmma_w32_2t_s8_k_b64n128_nt")?,
                wmma_ver_b16n64_1t: get_fn(module, "k_wmma_w32_1t_s8_k_ver_b16n64")?,
                wmma_ver_b16n64_2t: get_fn(module, "k_wmma_w32_2t_s8_k_ver_b16n64")?,
                wmma_ver_b32n64_1t: get_fn(module, "k_wmma_w32_1t_s8_k_ver_b32n64")?,
                wmma_ver_b32n64_2t: get_fn(module, "k_wmma_w32_2t_s8_k_ver_b32n64")?,
                wmma_xpose_b16n64_kc512_shfl_1t: get_fn(module, "k_wmma_w32_1t_s8_k_xpose_b16n64_kc512_shfl")?,
                wmma_xpose_b16n64_kc512_shfl_2t: get_fn(module, "k_wmma_w32_2t_s8_k_xpose_b16n64_kc512_shfl")?,
                wmma_xpose_b16n64_kc512_lds_1t: get_fn(module, "k_wmma_w32_1t_s8_k_xpose_b16n64_kc512_lds")?,
                wmma_xpose_b16n64_kc512_lds_2t: get_fn(module, "k_wmma_w32_2t_s8_k_xpose_b16n64_kc512_lds")?,
                wmma_xpose_b16n64_kc1024_shfl_1t: get_fn(module, "k_wmma_w32_1t_s8_k_xpose_b16n64_kc1024_shfl")?,
                wmma_xpose_b16n64_kc1024_shfl_2t: get_fn(module, "k_wmma_w32_2t_s8_k_xpose_b16n64_kc1024_shfl")?,
                wmma_xpose_b16n128_kc512_shfl_1t: get_fn(module, "k_wmma_w32_1t_s8_k_xpose_b16n128_kc512_shfl")?,
                wmma_xpose_b16n128_kc512_shfl_2t: get_fn(module, "k_wmma_w32_2t_s8_k_xpose_b16n128_kc512_shfl")?,
                wmma_xpose_b32n64_kc512_shfl_1t: get_fn(module, "k_wmma_w32_1t_s8_k_xpose_b32n64_kc512_shfl")?,
                wmma_xpose_b32n64_kc512_shfl_2t: get_fn(module, "k_wmma_w32_2t_s8_k_xpose_b32n64_kc512_shfl")?,
                wmma_xpose_b32n64_kc512_lds_1t: get_fn(module, "k_wmma_w32_1t_s8_k_xpose_b32n64_kc512_lds")?,
                wmma_xpose_b32n64_kc512_lds_2t: get_fn(module, "k_wmma_w32_2t_s8_k_xpose_b32n64_kc512_lds")?,
                wmma_xpose_b32n128_kc512_lds_1t: get_fn(module, "k_wmma_w32_1t_s8_k_xpose_b32n128_kc512_lds")?,
                wmma_xpose_b32n128_kc512_lds_2t: get_fn(module, "k_wmma_w32_2t_s8_k_xpose_b32n128_kc512_lds")?,
                xpose_relu2_fwht_q8_b16_1t: get_fn(module, "k_lin_w32_1t_s8_k_xpose_relu2_fwht_q8_b16")?,
                xpose_relu2_fwht_q8_b16_2t: get_fn(module, "k_lin_w32_2t_s8_k_xpose_relu2_fwht_q8_b16")?,
                xpose_relu2_fwht_q8_b16_pipe_1t: get_fn(module, "k_lin_w32_1t_s8_k_xpose_relu2_fwht_q8_b16_pipe")?,
                xpose_relu2_fwht_q8_b16_pipe_2t: get_fn(module, "k_lin_w32_2t_s8_k_xpose_relu2_fwht_q8_b16_pipe")?,
                xpose_relu2_fwht_q8_b32_1t: get_fn(module, "k_lin_w32_1t_s8_k_xpose_relu2_fwht_q8_b32")?,
                xpose_relu2_fwht_q8_b32_2t: get_fn(module, "k_lin_w32_2t_s8_k_xpose_relu2_fwht_q8_b32")?,
                shortlist_1t: get_fn(module, "k_logits_shortlist_1t_s8_k_w32")?,
                shortlist_2t: get_fn(module, "k_logits_shortlist_2t_s8_k_w32")?,
                shortlist_1t_gated: get_fn(module, "k_logits_shortlist_1t_s8_k_w32_gated")?,
                shortlist_2t_gated: get_fn(module, "k_logits_shortlist_2t_s8_k_w32_gated")?,
                embed_gather: get_fn(module, "k_embed_gather_s8_k_w32")?,
                relu2_fwht_q8_1t: [
                    get_fn(module, "k_lin_w32_1t_s8_k_relu2_fwht_q8_m1")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_relu2_fwht_q8_m2")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_relu2_fwht_q8_m4")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_relu2_fwht_q8_m6")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_relu2_fwht_q8_m8")?,
                ],
                relu2_fwht_q8_2t: [
                    get_fn(module, "k_lin_w32_2t_s8_k_relu2_fwht_q8_m1")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_relu2_fwht_q8_m2")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_relu2_fwht_q8_m4")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_relu2_fwht_q8_m6")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_relu2_fwht_q8_m8")?,
                ],
                relu2_fwht_q8_kw2_1t: [
                    get_fn(module, "k_lin_w32_1t_s8_k_relu2_fwht_q8_kw2_m1")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_relu2_fwht_q8_kw2_m2")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_relu2_fwht_q8_kw2_m4")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_relu2_fwht_q8_kw2_m6")?,
                    get_fn(module, "k_lin_w32_1t_s8_k_relu2_fwht_q8_kw2_m8")?,
                ],
                relu2_fwht_q8_kw2_2t: [
                    get_fn(module, "k_lin_w32_2t_s8_k_relu2_fwht_q8_kw2_m1")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_relu2_fwht_q8_kw2_m2")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_relu2_fwht_q8_kw2_m4")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_relu2_fwht_q8_kw2_m6")?,
                    get_fn(module, "k_lin_w32_2t_s8_k_relu2_fwht_q8_kw2_m8")?,
                ],
            };

            let sk_banks = [
                load_bank("s1_25")?,
                load_bank("s1_5")?,
                load_bank("s2_k")?,
                load_bank("s3_k")?,
                load_bank("s4_k")?,
                load_bank("s5_k")?,
                load_bank("s6_k")?,
                load_bank("s8_k")?,
            ];

            Ok(Self {
                module,
                k_init_streams: get_fn(module, "k_init_streams")?,
                k_init_streams_f4: get_fn(module, "k_init_streams_f4")?,
                k_wide_read_rmsnorm: get_fn(module, "k_wide_read_rmsnorm")?,
                k_wide_read_rmsnorm_q8: get_fn(module, "k_wide_read_rmsnorm_q8")?,
                k_wide_write: get_fn(module, "k_wide_write")?,
                k_wide_write_f4: get_fn(module, "k_wide_write_f4")?,
                k_wide_write_rmsnorm_q8: get_fn(module, "k_wide_write_rmsnorm_q8")?,
                k_wide_write_rmsnorm_q8_s3_d3072: get_fn(module, "k_wide_write_rmsnorm_q8_s3_d3072")?,
                k_rmsnorm_f32: get_fn(module, "k_rmsnorm_f32")?,
                k_rmsnorm_q8: get_fn(module, "k_rmsnorm_q8")?,
                k_add_rmsnorm_f32: get_fn(module, "k_add_rmsnorm_f32")?,
                k_add_rmsnorm_q8: get_fn(module, "k_add_rmsnorm_q8")?,
                k_mtp_concat_rmsnorm: get_fn(module, "k_mtp_concat_rmsnorm")?,
                k_mtp_concat_rmsnorm_q8: get_fn(module, "k_mtp_concat_rmsnorm_q8")?,
                k_layernorm_f32: get_fn(module, "k_layernorm_f32")?,
                k_add3_f32: get_fn(module, "k_add3_f32")?,
                k_add_f32: get_fn(module, "k_add_f32")?,
                k_clamped_relu2_f32: get_fn(module, "k_clamped_relu2_f32")?,
                k_clamped_relu2_fwht_q8: get_fn(module, "k_clamped_relu2_fwht_q8")?,
                k_fwht64_f32: get_fn(module, "k_fwht64_f32")?,
                k_quant_x_q8_g64: get_fn(module, "k_quant_x_q8_g64")?,
                k_fwht64_quant_q8_g64: get_fn(module, "k_fwht64_quant_q8_g64")?,
                k_gdp_conv_silu_update_all: get_fn(module, "k_gdp_conv_silu_update_all")?,
                k_gdp_l2_norm_qk: get_fn(module, "k_gdp_l2_norm_qk")?,
                k_gdp_conv_silu_l2norm: get_fn(module, "k_gdp_conv_silu_l2norm")?,
                k_gdp_conv_silu_l2norm_tree: get_fn(module, "k_gdp_conv_silu_l2norm_tree")?,
                k_gdp_conv_silu_l2norm_replay_tree: get_fn(module, "k_gdp_conv_silu_l2norm_replay_tree")?,
                k_gdp_recurrent_scan_dk128_k3: get_fn(module, "k_gdp_recurrent_scan_dk128_k3")?,
                k_gdp_recurrent_scan_dk128_k3_rw1: get_fn(module, "k_gdp_recurrent_scan_dk128_k3_rw1")?,
                k_gdp_recurrent_scan_dk64_k3: get_fn(module, "k_gdp_recurrent_scan_dk64_k3")?,
                k_gdp_recurrent_scan_dk128_k3_gated: get_fn(module, "k_gdp_recurrent_scan_dk128_k3_gated")?,
                k_gdp_recurrent_scan_dk64_k3_gated: get_fn(module, "k_gdp_recurrent_scan_dk64_k3_gated")?,
                k_gdp_recurrent_scan_dk128_k3_rw1_f4: get_fn(module, "k_gdp_recurrent_scan_dk128_k3_rw1_f4")?,
                k_gdp_recurrent_scan_dk128_k3_rw1_silu_gate: get_fn(module, "k_gdp_recurrent_scan_dk128_k3_rw1_silu_gate")?,
                k_gdp_chunk_wy_dk128_k3_gated: get_fn(module, "k_gdp_chunk_wy_dk128_k3_gated")?,
                k_gdp_rmsnorm_inplace: get_fn(module, "k_gdp_rmsnorm_inplace")?,
                k_gdp_rmsnorm_gated_inplace: get_fn(module, "k_gdp_rmsnorm_gated_inplace")?,
                k_gdp_recurrent_scan_gated_tree_dk128_dv128_k3_w32: get_fn(module, "k_gdp_recurrent_scan_gated_tree_dk128_dv128_k3_w32")?,
                k_gdp_recurrent_scan_gated_tree_dk128_dv128_k3_w16: get_fn(module, "k_gdp_recurrent_scan_gated_tree_dk128_dv128_k3_w16")?,
                k_gdp_recurrent_scan_gated_tree_dk128_dv64_k3_w16: get_fn(module, "k_gdp_recurrent_scan_gated_tree_dk128_dv64_k3_w16")?,
                k_gdp_chunk_wy_p1_dk128_dv64_k3: get_fn(module, "k_gdp_chunk_wy_p1_dk128_dv64_k3")?,
                k_gdp_chunk_wy_p2_dk128_dv64_k3: get_fn(module, "k_gdp_chunk_wy_p2_dk128_dv64_k3")?,
                k_replay_gdp_conv_all_layers_tree: get_fn(module, "k_replay_gdp_conv_all_layers_tree")?,
                k_replay_gdp_scan_all_layers_tree: get_fn(module, "k_replay_gdp_scan_all_layers_tree")?,
                k_gdp_recurrent_scan_generic: get_fn(module, "k_gdp_recurrent_scan_generic")?,
                k_gdp_recurrent_scan_tree_dk128_k3: get_fn(module, "k_gdp_recurrent_scan_tree_dk128_k3")?,
                k_gdp_recurrent_scan_tree_generic: get_fn(module, "k_gdp_recurrent_scan_tree_generic")?,
                k_gdp_recurrent_scan_replay_tree_dk128_k3: get_fn(module, "k_gdp_recurrent_scan_replay_tree_dk128_k3")?,
                k_gdp_recurrent_scan_replay_tree_generic: get_fn(module, "k_gdp_recurrent_scan_replay_tree_generic")?,
                k_gdp_rmsnorm_gated: get_fn(module, "k_gdp_rmsnorm_gated")?,
                k_quant_kv_paged_fp8: get_fn(module, "k_quant_kv_paged_fp8")?,
                k_copy_kv_paged_f32: get_fn(module, "k_copy_kv_paged_f32")?,
                k_qdq_fp8_128_inplace: get_fn(module, "k_qdq_fp8_128_inplace")?,
                k_quant_idxk_paged_fp8: get_fn(module, "k_quant_idxk_paged_fp8")?,
                k_copy_idxk_paged_f32: get_fn(module, "k_copy_idxk_paged_f32")?,
                k_dsa_idx_scores_paged_fp8: get_fn(module, "k_dsa_idx_scores_paged_fp8")?,
                k_dsa_idx_scores_paged_f32: get_fn(module, "k_dsa_idx_scores_paged_f32")?,
                k_dsa_idx_scores_paged_fp8_tree: get_fn(module, "k_dsa_idx_scores_paged_fp8_tree")?,
                k_dsa_idx_scores_paged_f32_tree: get_fn(module, "k_dsa_idx_scores_paged_f32_tree")?,
                k_dsa_topk_select: get_fn(module, "k_dsa_topk_select")?,
                k_sparse_mqa_attn_paged_fp8: get_fn(module, "k_sparse_mqa_attn_paged_fp8")?,
                k_sparse_mqa_attn_paged_f32: get_fn(module, "k_sparse_mqa_attn_paged_f32")?,
                k_sparse_mqa_attn_paged_fp8_tree: get_fn(module, "k_sparse_mqa_attn_paged_fp8_tree")?,
                k_sparse_mqa_attn_paged_f32_tree: get_fn(module, "k_sparse_mqa_attn_paged_f32_tree")?,
                k_compact_paged_kv_rows_fp8: get_fn(module, "k_compact_paged_kv_rows_fp8")?,
                k_compact_paged_kv_rows_f32: get_fn(module, "k_compact_paged_kv_rows_f32")?,
                k_compact_paged_kv_all_layers_fp8_ctrl: get_fn(module, "k_compact_paged_kv_all_layers_fp8_ctrl")?,
                k_flash_mqa_paged_dense_fp8: get_fn(module, "k_flash_mqa_paged_dense_fp8")?,
                k_flash_mqa_paged_dense_f32: get_fn(module, "k_flash_mqa_paged_dense_f32")?,
                k_flash_mqa_paged_sparse_fp8: get_fn(module, "k_flash_mqa_paged_sparse_fp8")?,
                k_flash_mqa_paged_sparse_f32: get_fn(module, "k_flash_mqa_paged_sparse_f32")?,
                k_flash_mqa_paged_fp8_tree_t8: get_fn(module, "k_flash_mqa_paged_fp8_tree_t8")?,
                k_flash_mqa_paged_fp8_tree_t16: get_fn(module, "k_flash_mqa_paged_fp8_tree_t16")?,
                k_mqa_reduce_splits: get_fn(module, "k_mqa_reduce_splits")?,
                k_linear_q8row_m4: get_fn(module, "k_linear_q8row_m4")?,
                k_linear_q8row_m8: get_fn(module, "k_linear_q8row_m8")?,
                k_linear_f32_m4: get_fn(module, "k_linear_f32_m4")?,
                k_linear_f32_m8: get_fn(module, "k_linear_f32_m8")?,
                k_linear_f32_hiocc_m4: get_fn(module, "k_linear_f32_hiocc_m4")?,
                k_linear_f32_hiocc_m8: get_fn(module, "k_linear_f32_hiocc_m8")?,
                k_linear_bf16_m4: get_fn(module, "k_linear_bf16_m4")?,
                k_linear_bf16_m8: get_fn(module, "k_linear_bf16_m8")?,
                k_linear_f16_m4: get_fn(module, "k_linear_f16_m4")?,
                k_linear_f16_m8: get_fn(module, "k_linear_f16_m8")?,
                k_linear_mxfp4_m4: get_fn(module, "k_linear_mxfp4_m4")?,
                k_linear_mxfp4_m8: get_fn(module, "k_linear_mxfp4_m8")?,
                k_linear_bf16x2_gemv: [
                    get_fn(module, "k_linear_bf16x2_gemv_m1")?,
                    get_fn(module, "k_linear_bf16x2_gemv_m2")?,
                    get_fn(module, "k_linear_bf16x2_gemv_m4")?,
                    get_fn(module, "k_linear_bf16x2_gemv_m6")?,
                    get_fn(module, "k_linear_bf16x2_gemv_m8")?,
                ],
                k_linear_bf16x2_hiocc: [
                    get_fn(module, "k_linear_bf16x2_hiocc_m1")?,
                    get_fn(module, "k_linear_bf16x2_hiocc_m2")?,
                    get_fn(module, "k_linear_bf16x2_hiocc_m4")?,
                    get_fn(module, "k_linear_bf16x2_hiocc_m6")?,
                    get_fn(module, "k_linear_bf16x2_hiocc_m8")?,
                ],
                k_linear_bf16x2_wmma_b16n64: get_fn(module, "k_linear_bf16x2_wmma_b16n64")?,
                k_linear_bf16x2_wmma_b16n32: get_fn(module, "k_linear_bf16x2_wmma_b16n32")?,
                k_linear_bf16x2_wmma_b16n32_splitk: get_fn(module, "k_linear_bf16x2_wmma_b16n32_splitk")?,
                k_linear_bf16x2_lds_b16n4_k512: get_fn(module, "k_linear_bf16x2_lds_b16n4_k512")?,
                k_linear_bf16x2_lds_b16n4_k256: get_fn(module, "k_linear_bf16x2_lds_b16n4_k256")?,
                k_linear_bf16x2_wmma_b32n64: get_fn(module, "k_linear_bf16x2_wmma_b32n64")?,
                k_linear_bf16x2_wmma_b16n16_kw4: get_fn(module, "k_linear_bf16x2_wmma_b16n16_kw4")?,
                k_linear_bf16x2_wmma_b16n16_kw8: get_fn(module, "k_linear_bf16x2_wmma_b16n16_kw8")?,
                k_moe_pro_down_fwht_and_gate_w32_1t_b16: get_fn(module, "k_moe_pro_down_fwht_and_gate_w32_1t_b16")?,
                k_moe_pro_down_fwht_and_gate_w32_2t_b16: get_fn(module, "k_moe_pro_down_fwht_and_gate_w32_2t_b16")?,
                k_moe_pro_down_fwht_and_gate_w32_1t_b32: get_fn(module, "k_moe_pro_down_fwht_and_gate_w32_1t_b32")?,
                k_moe_pro_down_fwht_and_gate_w32_2t_b32: get_fn(module, "k_moe_pro_down_fwht_and_gate_w32_2t_b32")?,
                k_layernorm_fwht_q8: get_fn(module, "k_layernorm_fwht_q8")?,
                k_attn_prep_kv_idx_paged_fp8: get_fn(module, "k_attn_prep_kv_idx_paged_fp8")?,
                k_moe_route_topk: get_fn(module, "k_moe_route_topk")?,
                k_pack_moe_d2h: get_fn(module, "k_pack_moe_d2h")?,
                k_write_moe_doorbell: get_fn(module, "k_write_moe_doorbell")?,
                k_write_moe_doorbell_nt: get_fn(module, "k_write_moe_doorbell_nt")?,
                k_copy_moe_doorbell_payload: get_fn(module, "k_copy_moe_doorbell_payload")?,
                k_signal_moe_doorbell_seq: get_fn(module, "k_signal_moe_doorbell_seq")?,
                k_moe_fwht_route_topk_doorbell: get_fn(module, "k_moe_fwht_route_topk_doorbell")?,
                k_wait_add_mapped_cpu_moe: get_fn(module, "k_wait_add_mapped_cpu_moe")?,
                k_wait_add_or_write_mapped_cpu_moe: get_fn(module, "k_wait_add_or_write_mapped_cpu_moe")?,
                k_wait_add_or_write_mapped_cpu_moe_skip: get_fn(module, "k_wait_add_or_write_mapped_cpu_moe_skip")?,
                k_wait_add_cpu_moe_rmsnorm_q8: get_fn(module, "k_wait_add_cpu_moe_rmsnorm_q8")?,
                k_reduce_moe_pairs_wait_cpu_rmsnorm_q8: get_fn(module, "k_reduce_moe_pairs_wait_cpu_rmsnorm_q8")?,
                k_reduce_moe_pairs_wait_cpu_rmsnorm_q8_multi: get_fn(module, "k_reduce_moe_pairs_wait_cpu_rmsnorm_q8_multi")?,
                k_moe_build_gpu_groups: get_fn(module, "k_moe_build_gpu_groups")?,
                k_moe_build_gpu_groups_z: get_fn(module, "k_moe_build_gpu_groups_z")?,
                k_moe_build_gpu_groups_zq8: get_fn(module, "k_moe_build_gpu_groups_zq8")?,
                k_moe_build_gpu_groups_yp_zq8: get_fn(module, "k_moe_build_gpu_groups_yp_zq8")?,
                k_moe_grouped_w1_mxfp4: get_fn(module, "k_moe_grouped_w1_mxfp4")?,
                k_moe_grouped_w2_mxfp4: get_fn(module, "k_moe_grouped_w2_mxfp4")?,
                k_logits_top256_stage1: get_fn(module, "k_logits_top256_stage1")?,
                k_logits_top256_stage1_gated: get_fn(module, "k_logits_top256_stage1_gated")?,
                k_logits_top256_stage2: get_fn(module, "k_logits_top256_stage2")?,
                k_logits_top256_stage2_gated: get_fn(module, "k_logits_top256_stage2_gated")?,
                k_logits_shortlist_q8row: get_fn(module, "k_logits_shortlist_q8row")?,
                k_logits_shortlist_f32: get_fn(module, "k_logits_shortlist_f32")?,
                k_logits_shortlist_bf16: get_fn(module, "k_logits_shortlist_bf16")?,
                k_logits_shortlist_f16: get_fn(module, "k_logits_shortlist_f16")?,
                k_embed_gather_q8row: get_fn(module, "k_embed_gather_q8row")?,
                k_embed_gather_f32: get_fn(module, "k_embed_gather_f32")?,
                k_embed_gather_bf16: get_fn(module, "k_embed_gather_bf16")?,
                k_embed_gather_f16: get_fn(module, "k_embed_gather_f16")?,
                k_assemble_verify_ids: get_fn(module, "k_assemble_verify_ids")?,
                k_vhead_bp_prep_tc: get_fn(module, "k_vhead_bp_prep_tc")?,
                k_vhead_bp_stage1_tc: get_fn(module, "k_vhead_bp_stage1_tc")?,
                k_vhead_bp_seed_exact: get_fn(module, "k_vhead_bp_seed_exact")?,
                k_vhead_bp_filter: get_fn(module, "k_vhead_bp_filter")?,
                k_vhead_bp_stage2_exact: get_fn(module, "k_vhead_bp_stage2_exact")?,
                k_vhead_bp_seed_top3_exact: get_fn(module, "k_vhead_bp_seed_top3_exact")?,
                k_vhead_bp_stage2_top3_exact: get_fn(module, "k_vhead_bp_stage2_top3_exact")?,
                k_vhead_bp_draft_quant: get_fn(module, "k_vhead_bp_draft_quant")?,
                k_vhead_bp_draft_scan_tc: get_fn(module, "k_vhead_bp_draft_scan_tc")?,
                k_vhead_bp_draft_gemv_m1: get_fn(module, "k_vhead_bp_draft_gemv_m1")?,
                k_vhead_bp_draft_gemv_m1_k3072: get_fn(module, "k_vhead_bp_draft_gemv_m1_k3072")?,
                k_vhead_bp_draft_gemv_m2_k3072: get_fn(module, "k_vhead_bp_draft_gemv_m2_k3072")?,
                k_vhead_bp_draft_gemv_m3_k3072: get_fn(module, "k_vhead_bp_draft_gemv_m3_k3072")?,
                k_mtp_pack_2beam_d1: get_fn(module, "k_mtp_pack_2beam_d1")?,
                k_mtp_unpack_2beam_d1: get_fn(module, "k_mtp_unpack_2beam_d1")?,
                k_mtp_pack_3beam: get_fn(module, "k_mtp_pack_3beam")?,
                k_mtp_pack_3beam_chain: get_fn(module, "k_mtp_pack_3beam_chain")?,
                k_mtp_unpack_3beam: get_fn(module, "k_mtp_unpack_3beam")?,
                k_vhead_bp_draft_extra_scan: get_fn(module, "k_vhead_bp_draft_extra_scan")?,
                k_vhead_bp_draft_select32: get_fn(module, "k_vhead_bp_draft_select32")?,
                k_vhead_bp_draft_rescore32: get_fn(module, "k_vhead_bp_draft_rescore32")?,
                k_vhead_bp_draft_top3_from32: get_fn(module, "k_vhead_bp_draft_top3_from32")?,
                k_linear_s8k_bitplane_full_m1: get_fn(module, "k_linear_s8k_bitplane_full_m1")?,
                k_linear_s8k_bitplane_full_m8: get_fn(module, "k_linear_s8k_bitplane_full_m8")?,
                k_suffix_reset: get_fn(module, "k_suffix_reset")?,
                k_suffix_ingest_bulk_write: get_fn(module, "k_suffix_ingest_bulk_write")?,
                k_suffix_ingest_bulk_index: get_fn(module, "k_suffix_ingest_bulk_index")?,
                k_suffix_advance_len: get_fn(module, "k_suffix_advance_len")?,
                k_suffix_ingest_keep: get_fn(module, "k_suffix_ingest_keep")?,
                k_suffix_query: get_fn(module, "k_suffix_query")?,
                k_build_hybrid_tree: get_fn(module, "k_build_hybrid_tree")?,
                k_tree_accept: get_fn(module, "k_tree_accept")?,
                sk_banks,
                moe_w32_s2k: load_w32("s2_k")?,
                moe_w32_s3k: load_w32("s3_k")?,
                s8k_w32,
            })
        })();

        if res.is_err() {
            unsafe {
                let _ = hipModuleUnload(module);
            }
        }
        res
    }

    // ---- 1. Wide Residual & Norms & Quant ----

    pub fn init_streams(
        &self,
        mut emb: u64,
        mut streams: u64,
        mut t: i32,
        mut s: i32,
        mut d: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || d <= 0 || s <= 0 {
            return Ok(());
        }
        if (d & 3) == 0 && (emb & 15) == 0 && (streams & 15) == 0 {
            let mut d4 = d >> 2;
            let gx = ((d4 as u32) + 255) / 256;
            let mut args = [arg(&mut emb), arg(&mut streams), arg(&mut t), arg(&mut s), arg(&mut d4)];
            unsafe { launch(self.k_init_streams_f4, (gx, t as u32, 1), (256, 1, 1), 0, st, &mut args) }
        } else {
            let gx = ((d as u32) + 255) / 256;
            let mut args = [arg(&mut emb), arg(&mut streams), arg(&mut t), arg(&mut s), arg(&mut d)];
            unsafe { launch(self.k_init_streams, (gx, t as u32, 1), (256, 1, 1), 0, st, &mut args) }
        }
    }

    pub fn wide_read_rmsnorm(
        &self,
        mut streams: u64,
        mut r_logit: u64,
        mut norm_w: u64,
        mut out: u64,
        mut t: i32,
        mut s: i32,
        mut d: i32,
        mut eps: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        let mut args = [
            arg(&mut streams),
            arg(&mut r_logit),
            arg(&mut norm_w),
            arg(&mut out),
            arg(&mut t),
            arg(&mut s),
            arg(&mut d),
            arg(&mut eps),
        ];
        unsafe { launch(self.k_wide_read_rmsnorm, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_read_rmsnorm_q8(
        &self,
        mut streams: u64,
        mut r_logit: u64,
        mut norm_w: u64,
        mut out_f32_or_zero: u64,
        q8: &SkQ8ActScratch,
        mut t: i32,
        mut s: i32,
        mut d: i32,
        mut eps: f32,
        do_fwht: bool,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        assert_eq!(d % 64, 0, "wide_read_rmsnorm_q8 requires d % 64 == 0");
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_i: i32 = if two_term { 1 } else { 0 };
        let mut args = [
            arg(&mut streams),
            arg(&mut r_logit),
            arg(&mut norm_w),
            arg(&mut out_f32_or_zero),
            arg(&mut q0),
            arg(&mut q1),
            arg(&mut d0),
            arg(&mut d1),
            arg(&mut t),
            arg(&mut s),
            arg(&mut d),
            arg(&mut eps),
            arg(&mut fwht_i),
            arg(&mut two_i),
        ];
        unsafe { launch(self.k_wide_read_rmsnorm_q8, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    pub fn rmsnorm(
        &self,
        mut x: u64,
        mut weight: u64,
        mut out: u64,
        mut t: i32,
        mut d: i32,
        mut eps: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        let mut args = [
            arg(&mut x),
            arg(&mut weight),
            arg(&mut out),
            arg(&mut t),
            arg(&mut d),
            arg(&mut eps),
        ];
        unsafe { launch(self.k_rmsnorm_f32, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_q8(
        &self,
        mut x: u64,
        mut weight: u64,
        mut out_f32_or_zero: u64,
        q8: &SkQ8ActScratch,
        mut t: i32,
        mut d: i32,
        mut eps: f32,
        do_fwht: bool,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        assert_eq!(d % 64, 0, "rmsnorm_q8 requires d % 64 == 0");
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_i: i32 = if two_term { 1 } else { 0 };
        let mut args = [
            arg(&mut x),
            arg(&mut weight),
            arg(&mut out_f32_or_zero),
            arg(&mut q0),
            arg(&mut q1),
            arg(&mut d0),
            arg(&mut d1),
            arg(&mut t),
            arg(&mut d),
            arg(&mut eps),
            arg(&mut fwht_i),
            arg(&mut two_i),
        ];
        unsafe { launch(self.k_rmsnorm_q8, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm(
        &self,
        mut a: u64,
        mut b: u64,
        mut weight: u64,
        mut sum_out: u64,
        mut norm_out: u64,
        mut t: i32,
        mut d: i32,
        mut eps: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        let mut args = [
            arg(&mut a),
            arg(&mut b),
            arg(&mut weight),
            arg(&mut sum_out),
            arg(&mut norm_out),
            arg(&mut t),
            arg(&mut d),
            arg(&mut eps),
        ];
        unsafe { launch(self.k_add_rmsnorm_f32, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_q8(
        &self,
        mut a: u64,
        mut b: u64,
        mut weight: u64,
        mut sum_out: u64,
        mut norm_out_f32_or_zero: u64,
        q8: &SkQ8ActScratch,
        mut t: i32,
        mut d: i32,
        mut eps: f32,
        do_fwht: bool,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        assert_eq!(d % 64, 0, "add_rmsnorm_q8 requires d % 64 == 0");
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_i: i32 = if two_term { 1 } else { 0 };
        let mut args = [
            arg(&mut a),
            arg(&mut b),
            arg(&mut weight),
            arg(&mut sum_out),
            arg(&mut norm_out_f32_or_zero),
            arg(&mut q0),
            arg(&mut q1),
            arg(&mut d0),
            arg(&mut d1),
            arg(&mut t),
            arg(&mut d),
            arg(&mut eps),
            arg(&mut fwht_i),
            arg(&mut two_i),
        ];
        unsafe { launch(self.k_add_rmsnorm_q8, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mtp_concat_rmsnorm(
        &self,
        mut emb: u64,
        mut h_prev: u64,
        mut w_e: u64,
        mut w_h: u64,
        mut out_cat: u64,
        mut t: i32,
        mut d: i32,
        mut eps: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        let mut args = [
            arg(&mut emb),
            arg(&mut h_prev),
            arg(&mut w_e),
            arg(&mut w_h),
            arg(&mut out_cat),
            arg(&mut t),
            arg(&mut d),
            arg(&mut eps),
        ];
        unsafe { launch(self.k_mtp_concat_rmsnorm, (t as u32, 2, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mtp_concat_rmsnorm_q8(
        &self,
        mut emb: u64,
        mut h_prev: u64,
        mut w_e: u64,
        mut w_h: u64,
        mut out_cat_f32_or_zero: u64,
        q8: &SkQ8ActScratch,
        mut t: i32,
        mut d: i32,
        mut eps: f32,
        do_fwht: bool,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        assert_eq!(d % 64, 0, "mtp_concat_rmsnorm_q8 requires d % 64 == 0");
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_i: i32 = if two_term { 1 } else { 0 };
        let mut args = [
            arg(&mut emb),
            arg(&mut h_prev),
            arg(&mut w_e),
            arg(&mut w_h),
            arg(&mut out_cat_f32_or_zero),
            arg(&mut q0),
            arg(&mut q1),
            arg(&mut d0),
            arg(&mut d1),
            arg(&mut t),
            arg(&mut d),
            arg(&mut eps),
            arg(&mut fwht_i),
            arg(&mut two_i),
        ];
        unsafe { launch(self.k_mtp_concat_rmsnorm_q8, (t as u32, 2, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(
        &self,
        mut x: u64,
        mut weight: u64,
        mut bias: u64,
        mut out: u64,
        mut t: i32,
        mut d: i32,
        mut x_stride: i32,
        mut eps: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        let mut args = [
            arg(&mut x),
            arg(&mut weight),
            arg(&mut bias),
            arg(&mut out),
            arg(&mut t),
            arg(&mut d),
            arg(&mut x_stride),
            arg(&mut eps),
        ];
        unsafe { launch(self.k_layernorm_f32, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_fwht_q8(
        &self,
        mut x: u64,
        mut weight: u64,
        mut bias: u64,
        mut out_f32_or_zero: u64,
        q8: &SkQ8ActScratch,
        mut t: i32,
        mut d: i32,
        mut x_stride: i32,
        mut eps: f32,
        do_fwht: bool,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || d <= 0 {
            return Ok(());
        }
        assert!(d % 64 == 0, "layernorm_fwht_q8 requires d % 64 == 0");
        assert!(
            q8.cap_elems == 0 || q8.cap_elems >= (t as usize) * (d as usize),
            "layernorm_fwht_q8 Q8 scratch too small"
        );
        let (mut q0, mut q1, mut d0, mut d1) = (q8.q0, q8.q1, q8.d0, q8.d1);
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_i: i32 = if two_term { 1 } else { 0 };
        let mut args = [
            arg(&mut x),
            arg(&mut weight),
            arg(&mut bias),
            arg(&mut out_f32_or_zero),
            arg(&mut q0),
            arg(&mut q1),
            arg(&mut d0),
            arg(&mut d1),
            arg(&mut t),
            arg(&mut d),
            arg(&mut x_stride),
            arg(&mut eps),
            arg(&mut fwht_i),
            arg(&mut two_i),
        ];
        unsafe { launch(self.k_layernorm_fwht_q8, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_write(
        &self,
        mut src_streams: u64,
        mut dst_streams: u64,
        mut u_a: u64,
        mut u_b_or_zero: u64,
        mut write_logit: u64,
        mut ret_logit: u64,
        mut t: i32,
        mut s: i32,
        mut d: i32,
        mut max_forget: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || d <= 0 || s <= 0 {
            return Ok(());
        }
        if (d & 3) == 0
            && (src_streams & 15) == 0
            && (dst_streams & 15) == 0
            && (u_a & 15) == 0
            && (u_b_or_zero == 0 || (u_b_or_zero & 15) == 0)
        {
            let mut d4 = d >> 2;
            let gx = ((d4 as u32) + 255) / 256;
            let mut args = [
                arg(&mut src_streams),
                arg(&mut dst_streams),
                arg(&mut u_a),
                arg(&mut u_b_or_zero),
                arg(&mut write_logit),
                arg(&mut ret_logit),
                arg(&mut t),
                arg(&mut s),
                arg(&mut d4),
                arg(&mut max_forget),
            ];
            unsafe { launch(self.k_wide_write_f4, (gx, t as u32, 1), (256, 1, 1), 0, st, &mut args) }
        } else {
            let gx = ((d as u32) + 255) / 256;
            let mut args = [
                arg(&mut src_streams),
                arg(&mut dst_streams),
                arg(&mut u_a),
                arg(&mut u_b_or_zero),
                arg(&mut write_logit),
                arg(&mut ret_logit),
                arg(&mut t),
                arg(&mut s),
                arg(&mut d),
                arg(&mut max_forget),
            ];
            unsafe { launch(self.k_wide_write, (gx, t as u32, 1), (256, 1, 1), 0, st, &mut args) }
        }
    }

    /// Fuses `wide_write` + next block's `wide_read_rmsnorm_q8` + optional `do_early_moe` (`q8_sc` / `sc_out_f32`) in 1 launch (`T <= 8`).
    /// Falls back cleanly to separate launches when `t > 8`.
    #[allow(clippy::too_many_arguments)]
    pub fn wide_write_rmsnorm_q8(
        &self,
        src_streams: u64,
        dst_streams: u64,
        u_a: u64,
        u_b_or_zero: u64,
        write_logit: u64,
        ret_logit: u64,
        max_forget: f32,
        r_logit: u64,
        norm_w: u64,
        out_f32_or_zero: u64,
        q8: &SkQ8ActScratch,
        do_fwht: bool,
        two_term: bool,
        sc_r_logit_or_zero: u64,
        sc_norm_w_or_zero: u64,
        sc_out_f32_or_zero: u64,
        q8_sc: Option<&SkQ8ActScratch>,
        do_fwht_sc: bool,
        two_term_sc: bool,
        t: i32,
        s: i32,
        d: i32,
        eps: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || d <= 0 || s <= 0 {
            return Ok(());
        }
        assert_eq!(d % 64, 0, "wide_write_rmsnorm_q8 requires d % 64 == 0");
        if s == 3 && d == 3072 {
            return self.wide_write_rmsnorm_q8_variant(
                src_streams, dst_streams, u_a, u_b_or_zero, write_logit, ret_logit, max_forget,
                r_logit, norm_w, out_f32_or_zero, q8, do_fwht, two_term,
                sc_r_logit_or_zero, sc_norm_w_or_zero, sc_out_f32_or_zero, q8_sc,
                do_fwht_sc, two_term_sc, t, s, d, eps, true, st,
            );
        }
        self.wide_write_rmsnorm_q8_variant(
            src_streams, dst_streams, u_a, u_b_or_zero, write_logit, ret_logit, max_forget,
            r_logit, norm_w, out_f32_or_zero, q8, do_fwht, two_term,
            sc_r_logit_or_zero, sc_norm_w_or_zero, sc_out_f32_or_zero, q8_sc,
            do_fwht_sc, two_term_sc, t, s, d, eps, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_write_rmsnorm_q8_variant(
        &self,
        mut src_streams: u64,
        mut dst_streams: u64,
        mut u_a: u64,
        mut u_b_or_zero: u64,
        mut write_logit: u64,
        mut ret_logit: u64,
        mut max_forget: f32,
        mut r_logit: u64,
        mut norm_w: u64,
        mut out_f32_or_zero: u64,
        q8: &SkQ8ActScratch,
        do_fwht: bool,
        two_term: bool,
        mut sc_r_logit_or_zero: u64,
        mut sc_norm_w_or_zero: u64,
        mut sc_out_f32_or_zero: u64,
        q8_sc: Option<&SkQ8ActScratch>,
        do_fwht_sc: bool,
        two_term_sc: bool,
        mut t: i32,
        mut s: i32,
        mut d: i32,
        mut eps: f32,
        use_s3_d3072: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || d <= 0 || s <= 0 {
            return Ok(());
        }
        assert_eq!(d % 64, 0, "wide_write_rmsnorm_q8 requires d % 64 == 0");
        if s > 16 {
            self.wide_write(
                src_streams, dst_streams, u_a, u_b_or_zero, write_logit, ret_logit,
                t, s, d, max_forget, st,
            )?;
            if r_logit != 0 && norm_w != 0 {
                if q8.q0 != 0 {
                    self.wide_read_rmsnorm_q8(
                        dst_streams, r_logit, norm_w, out_f32_or_zero, q8,
                        t, s, d, eps, do_fwht, two_term, st,
                    )?;
                } else if out_f32_or_zero != 0 {
                    self.wide_read_rmsnorm(dst_streams, r_logit, norm_w, out_f32_or_zero, t, s, d, eps, st)?;
                }
            }
            if sc_r_logit_or_zero != 0 && sc_norm_w_or_zero != 0 {
                if let Some(sc) = q8_sc.filter(|sq| sq.q0 != 0) {
                    self.wide_read_rmsnorm_q8(
                        dst_streams, sc_r_logit_or_zero, sc_norm_w_or_zero, sc_out_f32_or_zero, sc,
                        t, s, d, eps, do_fwht_sc, two_term_sc, st,
                    )?;
                } else if sc_out_f32_or_zero != 0 {
                    self.wide_read_rmsnorm(
                        dst_streams, sc_r_logit_or_zero, sc_norm_w_or_zero, sc_out_f32_or_zero,
                        t, s, d, eps, st,
                    )?;
                }
            }
            return Ok(());
        }
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_i: i32 = if two_term { 1 } else { 0 };
        let (mut sc_q0, mut sc_q1, mut sc_d0, mut sc_d1) = match q8_sc {
            Some(sc) => (sc.q0, sc.q1, sc.d0, sc.d1),
            None => (0, 0, 0, 0),
        };
        let mut fwht_sc_i: i32 = if do_fwht_sc { 1 } else { 0 };
        let mut two_sc_i: i32 = if two_term_sc { 1 } else { 0 };
        if use_s3_d3072 && s == 3 && d == 3072 {
            let mut args = [
                arg(&mut src_streams), arg(&mut dst_streams), arg(&mut u_a), arg(&mut u_b_or_zero),
                arg(&mut write_logit), arg(&mut ret_logit), arg(&mut max_forget),
                arg(&mut r_logit), arg(&mut norm_w), arg(&mut out_f32_or_zero),
                arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
                arg(&mut fwht_i), arg(&mut two_i),
                arg(&mut sc_r_logit_or_zero), arg(&mut sc_norm_w_or_zero), arg(&mut sc_out_f32_or_zero),
                arg(&mut sc_q0), arg(&mut sc_q1), arg(&mut sc_d0), arg(&mut sc_d1),
                arg(&mut fwht_sc_i), arg(&mut two_sc_i),
                arg(&mut t), arg(&mut eps),
            ];
            return unsafe { launch(self.k_wide_write_rmsnorm_q8_s3_d3072, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args) };
        }
        let mut args = [
            arg(&mut src_streams), arg(&mut dst_streams), arg(&mut u_a), arg(&mut u_b_or_zero),
            arg(&mut write_logit), arg(&mut ret_logit), arg(&mut max_forget),
            arg(&mut r_logit), arg(&mut norm_w), arg(&mut out_f32_or_zero),
            arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
            arg(&mut fwht_i), arg(&mut two_i),
            arg(&mut sc_r_logit_or_zero), arg(&mut sc_norm_w_or_zero), arg(&mut sc_out_f32_or_zero),
            arg(&mut sc_q0), arg(&mut sc_q1), arg(&mut sc_d0), arg(&mut sc_d1),
            arg(&mut fwht_sc_i), arg(&mut two_sc_i),
            arg(&mut t), arg(&mut s), arg(&mut d), arg(&mut eps),
        ];
        unsafe { launch(self.k_wide_write_rmsnorm_q8, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    pub fn add3(
        &self,
        mut out: u64,
        mut a: u64,
        mut b: u64,
        mut c: u64,
        n: usize,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let gx = ((n + 255) / 256) as u32;
        let mut args = [arg(&mut out), arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut n_u64)];
        unsafe { launch(self.k_add3_f32, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    pub fn add_f32(
        &self,
        mut dst: u64,
        mut src: u64,
        n: usize,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let gx = ((n + 255) / 256) as u32;
        let mut args = [arg(&mut dst), arg(&mut src), arg(&mut n_u64)];
        unsafe { launch(self.k_add_f32, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    pub fn clamped_relu2(
        &self,
        mut inp: u64,
        mut out: u64,
        n: usize,
        mut clamp_scale: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let gx = ((n + 255) / 256) as u32;
        let mut args = [arg(&mut inp), arg(&mut out), arg(&mut n_u64), arg(&mut clamp_scale)];
        unsafe { launch(self.k_clamped_relu2_f32, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn clamped_relu2_fwht_q8(
        &self,
        mut inp: u64,
        mut out_f32_or_zero: u64,
        q8: &SkQ8ActScratch,
        mut t: i32,
        mut d: i32,
        mut clamp_scale: f32,
        do_fwht: bool,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || d <= 0 {
            return Ok(());
        }
        assert_eq!(d % 64, 0, "clamped_relu2_fwht_q8 requires d % 64 == 0");
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_i: i32 = if two_term { 1 } else { 0 };
        let ng = d >> 6;
        let gx = ((ng + 7) / 8) as u32;
        let mut args = [
            arg(&mut inp),
            arg(&mut out_f32_or_zero),
            arg(&mut q0),
            arg(&mut q1),
            arg(&mut d0),
            arg(&mut d1),
            arg(&mut t),
            arg(&mut d),
            arg(&mut clamp_scale),
            arg(&mut fwht_i),
            arg(&mut two_i),
        ];
        unsafe { launch(self.k_clamped_relu2_fwht_q8, (gx, t as u32, 1), (256, 1, 1), 0, st, &mut args) }
    }

    pub fn fwht64_f32(
        &self,
        mut inp: u64,
        mut out: u64,
        mut m: i32,
        mut k: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || k <= 0 {
            return Ok(());
        }
        assert_eq!(k % 64, 0, "fwht64_f32 requires k % 64 == 0");
        let gx = (k >> 6) as u32;
        let mut args = [arg(&mut inp), arg(&mut out), arg(&mut m), arg(&mut k)];
        unsafe { launch(self.k_fwht64_f32, (gx, m as u32, 1), (32, 1, 1), 0, st, &mut args) }
    }

    fn quant_q8_g64_launch(
        func: hipFunction_t,
        mut x: u64,
        q8: &SkQ8ActScratch,
        mut m: i32,
        mut k: i32,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || k <= 0 {
            return Ok(());
        }
        assert_eq!(k % 64, 0, "Q8_G64 quant requires k % 64 == 0");
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let mut two_i: i32 = if two_term { 1 } else { 0 };
        let ng = k >> 6;
        let gx = ((ng + 7) / 8) as u32;
        let mut args = [
            arg(&mut x),
            arg(&mut q0),
            arg(&mut q1),
            arg(&mut d0),
            arg(&mut d1),
            arg(&mut m),
            arg(&mut k),
            arg(&mut two_i),
        ];
        unsafe { launch(func, (gx, m as u32, 1), (256, 1, 1), 0, st, &mut args) }
    }

    pub fn quant_x_q8_g64(
        &self,
        x: u64,
        q8: &SkQ8ActScratch,
        m: i32,
        k: i32,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        Self::quant_q8_g64_launch(self.k_quant_x_q8_g64, x, q8, m, k, two_term, st)
    }

    /// Fused `fwht64 + quant_x_q8_g64` in one launch (`8` waves/block, `64`-elem groups, `x` is read-only).
    pub fn fwht64_quant_q8_g64(
        &self,
        x: u64,
        q8: &SkQ8ActScratch,
        m: i32,
        k: i32,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        Self::quant_q8_g64_launch(self.k_fwht64_quant_q8_g64, x, q8, m, k, two_term, st)
    }

    // ---- 2. Linear GEMV / WMMA ----

    #[allow(clippy::too_many_arguments)]
    pub fn linear_sk_preq(
        &self,
        fmt: WeightFmt,
        mut w: u64,
        mut n: i32,
        mut k: i32,
        q8: &SkQ8ActScratch,
        mut y: u64,
        m: i32,
        two_term: bool,
        use_wmma: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        let bidx = sk_bank_idx(fmt).ok_or_else(|| HipError {
            code: -1,
            context: "linear_sk_preq",
            message: format!("format {fmt:?} is not S_K"),
        })?;
        assert_eq!(k % 256, 0, "S_K linear requires k % 256 == 0");
        let bank = &self.sk_banks[bidx];

        if m <= 8 && n < 32 {
            let func = match (two_term, m == 1) {
                (false, true) => bank.hiocc_1t_m1,
                (false, false) => bank.hiocc_1t_m8,
                (true, true) => bank.hiocc_2t_m1,
                (true, false) => bank.hiocc_2t_m8,
            };
            let mut q0 = q8.q0;
            let mut q1 = q8.q1;
            let mut d0 = q8.d0;
            let mut d1 = q8.d1;
            let mut mm = m;
            let mut args = [
                arg(&mut w),
                arg(&mut n),
                arg(&mut k),
                arg(&mut q0),
                arg(&mut q1),
                arg(&mut d0),
                arg(&mut d1),
                arg(&mut y),
                arg(&mut mm),
            ];
            return unsafe { launch(func, (n as u32, 1, 1), (256, 1, 1), 0, st, &mut args) };
        }

        if m <= 8 || !use_wmma {
            let ng = (k >> 6) as u64;
            let mut m0 = 0i32;
            while m0 < m {
                let bm = (m - m0).min(8);
                let (func, rw): (hipFunction_t, i32) = match (two_term, bm) {
                    (false, 1) if n <= 1024 => (bank.lin_1t_m1_rw2, 2),
                    (false, 1) => (bank.lin_1t_m1_rw4, 4),
                    (false, 2) => (bank.lin_1t_m2_rw2, 2),
                    (false, 3..=4) => (bank.lin_1t_m4_rw2, 2),
                    (false, 5) => (bank.lin_1t_m5_rw2, 2),
                    (false, _) => (bank.lin_1t_m8_rw2, 2),
                    (true, 1) if n <= 1024 => (bank.lin_2t_m1_rw2, 2),
                    (true, 1) => (bank.lin_2t_m1_rw4, 4),
                    (true, 2) => (bank.lin_2t_m2_rw2, 2),
                    (true, 3..=4) => (bank.lin_2t_m4_rw2, 2),
                    (true, 5) => (bank.lin_2t_m5_rw2, 2),
                    (true, _) => (bank.lin_2t_m8_rw2, 2),
                };
                let gx = ((n + 8 * rw - 1) / (8 * rw)) as u32;
                let mut q0 = q8.q0 + (m0 as u64) * (k as u64);
                let mut q1 = if q8.q1 != 0 { q8.q1 + (m0 as u64) * (k as u64) } else { 0 };
                let mut d0 = q8.d0 + (m0 as u64) * ng * 4;
                let mut d1 = if q8.d1 != 0 { q8.d1 + (m0 as u64) * ng * 4 } else { 0 };
                let mut ym = y + (m0 as u64) * (n as u64) * 4;
                let mut bm_i = bm;
                let mut args = [
                    arg(&mut w),
                    arg(&mut n),
                    arg(&mut k),
                    arg(&mut q0),
                    arg(&mut q1),
                    arg(&mut d0),
                    arg(&mut d1),
                    arg(&mut ym),
                    arg(&mut bm_i),
                ];
                unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)? };
                m0 += bm;
            }
            return Ok(());
        }

        let (func, bmt): (hipFunction_t, i32) = if m <= 32 {
            (if two_term { bank.wmma_2t_b16 } else { bank.wmma_1t_b16 }, 16)
        } else {
            (if two_term { bank.wmma_2t_b64 } else { bank.wmma_1t_b64 }, 64)
        };
        let gx = ((n + 127) / 128) as u32;
        let gy = ((m + bmt - 1) / bmt) as u32;
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let mut mm = m;
        let mut args = [
            arg(&mut w),
            arg(&mut n),
            arg(&mut k),
            arg(&mut q0),
            arg(&mut q1),
            arg(&mut d0),
            arg(&mut d1),
            arg(&mut y),
            arg(&mut mm),
        ];
        unsafe { launch(func, (gx, gy, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Wave32-repacked `S8_K` pre-quantized linear (`repack_sk_matrix_w32(WeightFmt::S8K, ...)`).
    /// Falls back cleanly to `linear_sk_preq` if `fmt != WeightFmt::S8K` or `(n % 8 != 0)`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_sk_preq_w32(
        &self,
        fmt: WeightFmt,
        mut w: u64,
        mut n: i32,
        mut k: i32,
        q8: &SkQ8ActScratch,
        mut y: u64,
        m: i32,
        two_term: bool,
        use_wmma: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        if fmt != WeightFmt::S8K || (n & 7) != 0 || (k & 255) != 0 {
            return self.linear_sk_preq(fmt, w, n, k, q8, y, m, two_term, use_wmma, st);
        }

        if m <= 8 && n <= 512 && k >= 2048 {
            let func = match (two_term, m) {
                (false, 1) => self.s8k_w32.hiocc_m1_1t,
                (false, 2) => self.s8k_w32.hiocc_m2_1t,
                (false, 3..=4) => self.s8k_w32.hiocc_m4_1t,
                (false, 5..=6) => self.s8k_w32.hiocc_m6_1t,
                (false, _) => self.s8k_w32.hiocc_m8_1t,
                (true, 1) => self.s8k_w32.hiocc_m1_2t,
                (true, 2) => self.s8k_w32.hiocc_m2_2t,
                (true, 3..=4) => self.s8k_w32.hiocc_m4_2t,
                (true, 5..=6) => self.s8k_w32.hiocc_m6_2t,
                (true, _) => self.s8k_w32.hiocc_m8_2t,
            };
            let gx = (n / 8) as u32;
            let mut q0 = q8.q0;
            let mut q1 = q8.q1;
            let mut d0 = q8.d0;
            let mut d1 = q8.d1;
            let mut mm = m;
            let mut args = [
                arg(&mut w), arg(&mut n), arg(&mut k),
                arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
                arg(&mut y), arg(&mut mm),
            ];
            return unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) };
        }

        if !use_wmma || m <= 2 || (m <= 8 && n <= 1024 && k >= 2048) {
            let ng = (k >> 6) as u64;
            let nsb = k / 256;
            let max_kw = if nsb < 2 {
                1
            } else if nsb < 4 {
                2
            } else if nsb < 8 {
                4
            } else {
                8
            };
            let use_nt = false;
            let kw: i32 = if m <= 8 && ((n + 63) / 64) < 128 && (!use_nt || ((n + 63) / 64) < 64) {
                let raw_kw = if n <= 1024 {
                    8
                } else if n <= 3072 {
                    4
                } else {
                    2
                };
                raw_kw.min(max_kw)
            } else {
                1
            };
            let gx = match kw {
                8 => (n / 8) as u32,
                4 => ((n + 15) / 16) as u32,
                2 => ((n + 31) / 32) as u32,
                _ => ((n + 63) / 64) as u32,
            };
            let mut m0 = 0i32;
            while m0 < m {
                let bm = (m - m0).min(8);
                let slot = match bm {
                    1 => 0usize,
                    2 => 1,
                    3..=4 => 2,
                    5..=6 => 3,
                    _ => 4,
                };
                let func = match kw {
                    8 => match (two_term, bm) {
                        (false, 1) => self.s8k_w32.hiocc_m1_1t,
                        (false, 2) => self.s8k_w32.hiocc_m2_1t,
                        (false, 3..=4) => self.s8k_w32.hiocc_m4_1t,
                        (false, 5..=6) => self.s8k_w32.hiocc_m6_1t,
                        (false, _) => self.s8k_w32.hiocc_m8_1t,
                        (true, 1) => self.s8k_w32.hiocc_m1_2t,
                        (true, 2) => self.s8k_w32.hiocc_m2_2t,
                        (true, 3..=4) => self.s8k_w32.hiocc_m4_2t,
                        (true, 5..=6) => self.s8k_w32.hiocc_m6_2t,
                        (true, _) => self.s8k_w32.hiocc_m8_2t,
                    },
                    4 => if two_term { self.s8k_w32.kw4_2t[slot] } else { self.s8k_w32.kw4_1t[slot] },
                    2 => if two_term { self.s8k_w32.kw2_2t[slot] } else { self.s8k_w32.kw2_1t[slot] },
                    _ if use_nt => match (two_term, bm) {
                        (false, 1) => self.s8k_w32.m1_nt_1t,
                        (false, 2) => self.s8k_w32.m2_nt_1t,
                        (false, 3..=4) => self.s8k_w32.m4_nt_1t,
                        (false, 5) => self.s8k_w32.m5_nt_1t,
                        (false, 6) => self.s8k_w32.m6_nt_1t,
                        (false, _) => self.s8k_w32.m8_nt_1t,
                        (true, 1) => self.s8k_w32.m1_nt_2t,
                        (true, 2) => self.s8k_w32.m2_nt_2t,
                        (true, 3..=4) => self.s8k_w32.m4_nt_2t,
                        (true, 5) => self.s8k_w32.m5_nt_2t,
                        (true, 6) => self.s8k_w32.m6_nt_2t,
                        (true, _) => self.s8k_w32.m8_nt_2t,
                    },
                    _ => match (two_term, bm) {
                        (false, 1) => self.s8k_w32.m1_1t,
                        (false, 2) => self.s8k_w32.m2_1t,
                        (false, 3..=4) => self.s8k_w32.m4_1t,
                        (false, 5) => self.s8k_w32.m5_1t,
                        (false, 6) => self.s8k_w32.m6_1t,
                        (false, _) => self.s8k_w32.m8_1t,
                        (true, 1) => self.s8k_w32.m1_2t,
                        (true, 2) => self.s8k_w32.m2_2t,
                        (true, 3..=4) => self.s8k_w32.m4_2t,
                        (true, 5) => self.s8k_w32.m5_2t,
                        (true, 6) => self.s8k_w32.m6_2t,
                        (true, _) => self.s8k_w32.m8_2t,
                    },
                };
                let mut q0 = q8.q0 + (m0 as u64) * (k as u64);
                let mut q1 = if q8.q1 != 0 { q8.q1 + (m0 as u64) * (k as u64) } else { 0 };
                let mut d0 = q8.d0 + (m0 as u64) * ng * 4;
                let mut d1 = if q8.d1 != 0 { q8.d1 + (m0 as u64) * ng * 4 } else { 0 };
                let mut ym = y + (m0 as u64) * (n as u64) * 4;
                let mut bm_i = bm;
                let mut args = [
                    arg(&mut w), arg(&mut n), arg(&mut k),
                    arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
                    arg(&mut ym), arg(&mut bm_i),
                ];
                unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)? };
                m0 += bm;
            }
            return Ok(());
        }

        let use_nt = false;
        let (func, bmt, bnw, bx): (hipFunction_t, i32, i32, u32) = if m <= 16 {
            if !two_term && (9216..=16384).contains(&n) {
                (self.s8k_w32.wmma_ver_b16n64_1t, 16, 64, 128)
            } else if two_term || n > 8192 || k <= 3072 {
                (if two_term { self.s8k_w32.wmma_b16n64_pipe_2t } else { self.s8k_w32.wmma_b16n64_pipe_1t }, 16, 64, 256)
            } else {
                (if two_term { self.s8k_w32.wmma_b16n32_pipe_2t } else { self.s8k_w32.wmma_b16n32_pipe_1t }, 16, 32, 128)
            }
        } else if m <= 32 {
            if two_term {
                if n > 16384 {
                    (self.s8k_w32.wmma_ver_b32n64_2t, 32, 64, 128)
                } else {
                    (self.s8k_w32.wmma_b32n64_pipe_2t, 32, 64, 256)
                }
            } else if n <= 8192 {
                (self.s8k_w32.wmma_b32n32_pipe_1t, 32, 32, 128)
            } else {
                (self.s8k_w32.wmma_b32n128_1t, 32, 128, 256)
            }
        } else if use_nt {
            (if two_term { self.s8k_w32.wmma_b64n128_nt_2t } else { self.s8k_w32.wmma_b64n128_nt_1t }, 64, 128, 256)
        } else {
            (if two_term { self.s8k_w32.wmma_b64n128_2t } else { self.s8k_w32.wmma_b64n128_1t }, 64, 128, 256)
        };
        let gx = ((n + bnw - 1) / bnw) as u32;
        let gy = ((m + bmt - 1) / bmt) as u32;
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let mut mm = m;
        let mut args = [
            arg(&mut w), arg(&mut n), arg(&mut k),
            arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
            arg(&mut y), arg(&mut mm),
        ];
        unsafe { launch(func, (gx, gy, 1), (bx, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_sk_w32(
        &self,
        fmt: WeightFmt,
        w: u64,
        n: i32,
        k: i32,
        x: u64,
        q8: Option<&SkQ8ActScratch>,
        y: u64,
        m: i32,
        two_term: bool,
        use_wmma: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        if fmt == WeightFmt::S8K && (n & 7) == 0 && (k & 255) == 0 {
            if let Some(q8s) = q8 {
                let need = (m as usize) * (k as usize);
                if q8s.q0 != 0 && (q8s.cap_elems == 0 || q8s.cap_elems >= need) {
                    self.quant_x_q8_g64(x, q8s, m, k, two_term, st)?;
                    return self.linear_sk_preq_w32(fmt, w, n, k, q8s, y, m, two_term, use_wmma, st);
                }
            }
        }
        self.linear_sk(fmt, w, n, k, x, q8, y, m, two_term, use_wmma, st)
    }

    /// Diagnostic/tuning launcher for S8_K W32 kernel variants (`0..=6` existing + `7=wmma_b32n32_k256`, `8=wmma_b16n32_k256`, `9=kw2`, `10=kw4`, `11=hiocc`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_s8k_w32_preq_variant(
        &self,
        mut w: u64,
        mut n: i32,
        mut k: i32,
        q8: &SkQ8ActScratch,
        mut y: u64,
        mut m: i32,
        two_term: bool,
        variant: u32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let slot = match m {
            1 => 0usize,
            2 => 1,
            3..=4 => 2,
            5..=6 => 3,
            _ => 4,
        };
        let (func, gx, gy, bx): (hipFunction_t, u32, u32, u32) = match variant {
            0 => (
                match (two_term, m) {
                    (false, 1) => self.s8k_w32.m1_1t,
                    (false, 2) => self.s8k_w32.m2_1t,
                    (false, 3..=4) => self.s8k_w32.m4_1t,
                    (false, 5) => self.s8k_w32.m5_1t,
                    (false, 6) => self.s8k_w32.m6_1t,
                    (false, _) => self.s8k_w32.m8_1t,
                    (true, 1) => self.s8k_w32.m1_2t,
                    (true, 2) => self.s8k_w32.m2_2t,
                    (true, 3..=4) => self.s8k_w32.m4_2t,
                    (true, 5) => self.s8k_w32.m5_2t,
                    (true, 6) => self.s8k_w32.m6_2t,
                    (true, _) => self.s8k_w32.m8_2t,
                },
                ((n + 63) / 64) as u32,
                1,
                256,
            ),
            1 => (
                match (two_term, m) {
                    (false, 1) => self.s8k_w32.m1_nt_1t,
                    (false, 2) => self.s8k_w32.m2_nt_1t,
                    (false, 3..=4) => self.s8k_w32.m4_nt_1t,
                    (false, 5) => self.s8k_w32.m5_nt_1t,
                    (false, 6) => self.s8k_w32.m6_nt_1t,
                    (false, _) => self.s8k_w32.m8_nt_1t,
                    (true, 1) => self.s8k_w32.m1_nt_2t,
                    (true, 2) => self.s8k_w32.m2_nt_2t,
                    (true, 3..=4) => self.s8k_w32.m4_nt_2t,
                    (true, 5) => self.s8k_w32.m5_nt_2t,
                    (true, 6) => self.s8k_w32.m6_nt_2t,
                    (true, _) => self.s8k_w32.m8_nt_2t,
                },
                ((n + 63) / 64) as u32,
                1,
                256,
            ),
            2 => (
                if two_term { self.s8k_w32.wmma_b64n64_2t } else { self.s8k_w32.wmma_b64n64_1t },
                ((n + 63) / 64) as u32,
                ((m + 63) / 64) as u32,
                256,
            ),
            3 => (
                if two_term { self.s8k_w32.wmma_b64n128_2t } else { self.s8k_w32.wmma_b64n128_1t },
                ((n + 127) / 128) as u32,
                ((m + 63) / 64) as u32,
                256,
            ),
            4 => (
                if two_term { self.s8k_w32.wmma_b32n64_2t } else { self.s8k_w32.wmma_b32n64_1t },
                ((n + 63) / 64) as u32,
                ((m + 31) / 32) as u32,
                256,
            ),
            5 => (
                if two_term { self.s8k_w32.wmma_b32n128_2t } else { self.s8k_w32.wmma_b32n128_1t },
                ((n + 127) / 128) as u32,
                ((m + 31) / 32) as u32,
                256,
            ),
            6 => (
                if two_term { self.s8k_w32.wmma_b16n128_2t } else { self.s8k_w32.wmma_b16n128_1t },
                ((n + 127) / 128) as u32,
                ((m + 15) / 16) as u32,
                256,
            ),
            7 => (
                if two_term { self.s8k_w32.wmma_b32n32_2t } else { self.s8k_w32.wmma_b32n32_1t },
                ((n + 31) / 32) as u32,
                ((m + 31) / 32) as u32,
                128,
            ),
            8 => (
                if two_term { self.s8k_w32.wmma_b16n32_2t } else { self.s8k_w32.wmma_b16n32_1t },
                ((n + 31) / 32) as u32,
                ((m + 15) / 16) as u32,
                128,
            ),
            9 => (
                if two_term { self.s8k_w32.kw2_2t[slot] } else { self.s8k_w32.kw2_1t[slot] },
                ((n + 31) / 32) as u32,
                1,
                256,
            ),
            10 => (
                if two_term { self.s8k_w32.kw4_2t[slot] } else { self.s8k_w32.kw4_1t[slot] },
                ((n + 15) / 16) as u32,
                1,
                256,
            ),
            12 => (
                if two_term { self.s8k_w32.wmma_b16n128_nt_2t } else { self.s8k_w32.wmma_b16n128_nt_1t },
                ((n + 127) / 128) as u32,
                ((m + 15) / 16) as u32,
                256,
            ),
            13 => (
                if two_term { self.s8k_w32.wmma_b32n128_nt_2t } else { self.s8k_w32.wmma_b32n128_nt_1t },
                ((n + 127) / 128) as u32,
                ((m + 31) / 32) as u32,
                256,
            ),
            14 => (
                if two_term { self.s8k_w32.wmma_b64n128_nt_2t } else { self.s8k_w32.wmma_b64n128_nt_1t },
                ((n + 127) / 128) as u32,
                ((m + 63) / 64) as u32,
                256,
            ),
            15 => (
                if two_term { self.s8k_w32.wmma_ver_b16n64_2t } else { self.s8k_w32.wmma_ver_b16n64_1t },
                ((n + 63) / 64) as u32,
                ((m + 15) / 16) as u32,
                128,
            ),
            16 => (
                if two_term { self.s8k_w32.wmma_ver_b32n64_2t } else { self.s8k_w32.wmma_ver_b32n64_1t },
                ((n + 63) / 64) as u32,
                ((m + 31) / 32) as u32,
                128,
            ),
            17 => (
                if two_term { self.s8k_w32.wmma_xpose_b16n64_kc512_shfl_2t } else { self.s8k_w32.wmma_xpose_b16n64_kc512_shfl_1t },
                ((n + 63) / 64) as u32,
                ((m + 15) / 16) as u32,
                128,
            ),
            18 => (
                if two_term { self.s8k_w32.wmma_xpose_b16n64_kc512_lds_2t } else { self.s8k_w32.wmma_xpose_b16n64_kc512_lds_1t },
                ((n + 63) / 64) as u32,
                ((m + 15) / 16) as u32,
                128,
            ),
            19 => (
                if two_term { self.s8k_w32.wmma_xpose_b16n64_kc1024_shfl_2t } else { self.s8k_w32.wmma_xpose_b16n64_kc1024_shfl_1t },
                ((n + 63) / 64) as u32,
                ((m + 15) / 16) as u32,
                128,
            ),
            20 => (
                if two_term { self.s8k_w32.wmma_xpose_b16n128_kc512_shfl_2t } else { self.s8k_w32.wmma_xpose_b16n128_kc512_shfl_1t },
                ((n + 127) / 128) as u32,
                ((m + 15) / 16) as u32,
                256,
            ),
            21 => (
                if two_term { self.s8k_w32.wmma_xpose_b32n64_kc512_shfl_2t } else { self.s8k_w32.wmma_xpose_b32n64_kc512_shfl_1t },
                ((n + 63) / 64) as u32,
                ((m + 31) / 32) as u32,
                128,
            ),
            22 => (
                if two_term { self.s8k_w32.wmma_xpose_b32n64_kc512_lds_2t } else { self.s8k_w32.wmma_xpose_b32n64_kc512_lds_1t },
                ((n + 63) / 64) as u32,
                ((m + 31) / 32) as u32,
                128,
            ),
            23 => (
                if two_term { self.s8k_w32.wmma_xpose_b32n128_kc512_lds_2t } else { self.s8k_w32.wmma_xpose_b32n128_kc512_lds_1t },
                ((n + 127) / 128) as u32,
                ((m + 31) / 32) as u32,
                256,
            ),
            24 => (
                if two_term { self.s8k_w32.wmma_b16n32_pipe_2t } else { self.s8k_w32.wmma_b16n32_pipe_1t },
                ((n + 31) / 32) as u32,
                ((m + 15) / 16) as u32,
                128,
            ),
            25 => (
                if two_term { self.s8k_w32.wmma_b32n32_pipe_2t } else { self.s8k_w32.wmma_b32n32_pipe_1t },
                ((n + 31) / 32) as u32,
                ((m + 31) / 32) as u32,
                128,
            ),
            26 => (
                if two_term { self.s8k_w32.wmma_b16n64_pipe_2t } else { self.s8k_w32.wmma_b16n64_pipe_1t },
                ((n + 63) / 64) as u32,
                ((m + 15) / 16) as u32,
                256,
            ),
            27 => (
                if two_term { self.s8k_w32.wmma_b32n64_pipe_2t } else { self.s8k_w32.wmma_b32n64_pipe_1t },
                ((n + 63) / 64) as u32,
                ((m + 31) / 32) as u32,
                256,
            ),
            28 => (
                if two_term { self.s8k_w32.wmma_b16n16_pipe_2t } else { self.s8k_w32.wmma_b16n16_pipe_1t },
                ((n + 15) / 16) as u32,
                ((m + 15) / 16) as u32,
                64,
            ),
            _ => (
                match (two_term, m) {
                    (false, 1) => self.s8k_w32.hiocc_m1_1t,
                    (false, 2) => self.s8k_w32.hiocc_m2_1t,
                    (false, 3..=4) => self.s8k_w32.hiocc_m4_1t,
                    (false, 5..=6) => self.s8k_w32.hiocc_m6_1t,
                    (false, _) => self.s8k_w32.hiocc_m8_1t,
                    (true, 1) => self.s8k_w32.hiocc_m1_2t,
                    (true, 2) => self.s8k_w32.hiocc_m2_2t,
                    (true, 3..=4) => self.s8k_w32.hiocc_m4_2t,
                    (true, 5..=6) => self.s8k_w32.hiocc_m6_2t,
                    (true, _) => self.s8k_w32.hiocc_m8_2t,
                },
                (n / 8) as u32,
                1,
                256,
            ),
        };
        let mut args = [
            arg(&mut w), arg(&mut n), arg(&mut k),
            arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
            arg(&mut y), arg(&mut m),
        ];
        unsafe { launch(func, (gx, gy, 1), (bx, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_sk(
        &self,
        fmt: WeightFmt,
        mut w: u64,
        mut n: i32,
        mut k: i32,
        mut x: u64,
        q8: Option<&SkQ8ActScratch>,
        mut y: u64,
        mut m: i32,
        two_term: bool,
        use_wmma: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        if let Some(bidx) = sk_bank_idx(fmt) {
            if let Some(q8s) = q8 {
                let need = (m as usize) * (k as usize);
                if q8s.q0 != 0 && (q8s.cap_elems == 0 || q8s.cap_elems >= need) {
                    self.quant_x_q8_g64(x, q8s, m, k, two_term, st)?;
                    return self.linear_sk_preq(fmt, w, n, k, q8s, y, m, two_term, use_wmma, st);
                }
            }
            let bank = &self.sk_banks[bidx];
            let gx = ((n + 7) / 8) as u32;
            let func = if m <= 4 { bank.lin_f32_m4 } else { bank.lin_f32_m8 };
            let mut args = [
                arg(&mut w),
                arg(&mut n),
                arg(&mut k),
                arg(&mut x),
                arg(&mut y),
                arg(&mut m),
            ];
            return unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) };
        }

        let gx = ((n + 7) / 8) as u32;
        match fmt {
            WeightFmt::Q8Row => {
                let func = if m <= 4 { self.k_linear_q8row_m4 } else { self.k_linear_q8row_m8 };
                let mut args = [arg(&mut w), arg(&mut n), arg(&mut k), arg(&mut x), arg(&mut y), arg(&mut m)];
                unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
            }
            WeightFmt::F32 => {
                if n < 32 && m <= 8 {
                    let func = if m <= 4 { self.k_linear_f32_hiocc_m4 } else { self.k_linear_f32_hiocc_m8 };
                    let mut args = [arg(&mut w), arg(&mut n), arg(&mut k), arg(&mut x), arg(&mut y), arg(&mut m)];
                    unsafe { launch(func, (n as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
                } else {
                    let func = if m <= 4 { self.k_linear_f32_m4 } else { self.k_linear_f32_m8 };
                    let mut args = [arg(&mut w), arg(&mut n), arg(&mut k), arg(&mut x), arg(&mut y), arg(&mut m)];
                    unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
                }
            }
            WeightFmt::Bf16 => {
                let func = if m <= 4 { self.k_linear_bf16_m4 } else { self.k_linear_bf16_m8 };
                let mut args = [arg(&mut w), arg(&mut n), arg(&mut k), arg(&mut x), arg(&mut y), arg(&mut m)];
                unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
            }
            WeightFmt::F16 => {
                let func = if m <= 4 { self.k_linear_f16_m4 } else { self.k_linear_f16_m8 };
                let mut args = [arg(&mut w), arg(&mut n), arg(&mut k), arg(&mut x), arg(&mut y), arg(&mut m)];
                unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
            }
            WeightFmt::Mxfp4 => self.linear_mxfp4_split(w, 0, n, k, x, y, m, st),
            _ => Err(HipError {
                code: -1,
                context: "linear_sk",
                message: format!("unsupported weight format {fmt:?}"),
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_mxfp4_split(
        &self,
        mut w: u64,
        mut s_or_zero: u64,
        mut n: i32,
        mut k: i32,
        mut x: u64,
        mut y: u64,
        mut m: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        assert_eq!(k % 32, 0, "MXFP4 linear requires k % 32 == 0");
        let gx = ((n + 7) / 8) as u32;
        let func = if m <= 4 { self.k_linear_mxfp4_m4 } else { self.k_linear_mxfp4_m8 };
        let mut args = [
            arg(&mut w),
            arg(&mut s_or_zero),
            arg(&mut n),
            arg(&mut k),
            arg(&mut x),
            arg(&mut y),
            arg(&mut m),
        ];
        unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Exact 2-term BF16 GEMV (`bf16x2` packed `(lo << 16) | hi`, 4 B/elem via `pack_f32_to_bf16x2_inplace`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16x2_gemv(
        &self,
        mut w: u64,
        mut n: i32,
        mut k: i32,
        x: u64,
        y: u64,
        m: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        let hiocc = n <= 512;
        let gx = if hiocc { ((n + 3) / 4) as u32 } else { ((n + 7) / 8) as u32 };
        let mut m0 = 0i32;
        while m0 < m {
            let mut bm = (m - m0).min(8);
            let slot = match bm {
                1 => 0usize,
                2 => 1,
                3..=4 => 2,
                5..=6 => 3,
                _ => 4,
            };
            let func = if hiocc { self.k_linear_bf16x2_hiocc[slot] } else { self.k_linear_bf16x2_gemv[slot] };
            let mut xm = x + (m0 as u64) * (k as u64) * 4;
            let mut ym = y + (m0 as u64) * (n as u64) * 4;
            let mut args = [arg(&mut w), arg(&mut n), arg(&mut k), arg(&mut xm), arg(&mut ym), arg(&mut bm)];
            unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)? };
            m0 += bm;
        }
        Ok(())
    }

    /// Exact 2-term BF16 WMMA prefill (`x_hi*w_hi + x_hi*w_lo + x_lo*w_hi`, `diff < 1e-5` vs FP32).
    /// Delegates `m <= 8` or `(k & 15) != 0` cleanly to `linear_bf16x2_gemv`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16x2_wmma(
        &self,
        mut w: u64,
        mut n: i32,
        mut k: i32,
        mut x: u64,
        mut y: u64,
        mut m: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        if m <= 4 || (k & 15) != 0 || (m <= 8 && n > 1024) {
            return self.linear_bf16x2_gemv(w, n, k, x, y, m, st);
        }
        let (func, gx, gy, bx): (hipFunction_t, u32, u32, u32) = if m <= 32 {
            if n <= 1024 {
                if m <= 16 {
                    // Deterministic FP32-activation LDS BF16x2 beats GEMV for M=2..16 (1.69x at M=8) with zero atomicAdd flips.
                    (self.k_linear_bf16x2_lds_b16n4_k512, ((n + 3) / 4) as u32, ((m + 15) / 16) as u32, 256)
                } else {
                    // Keep deterministic FP32-activation LDS at M=17..32 (within 0.46 us of BF16 WMMA, avoids BF16 activation error on router gates).
                    (self.k_linear_bf16x2_lds_b16n4_k256, ((n + 3) / 4) as u32, ((m + 15) / 16) as u32, 256)
                }
            } else {
                (self.k_linear_bf16x2_wmma_b16n32, ((n + 31) / 32) as u32, ((m + 15) / 16) as u32, 128)
            }
        } else {
            (self.k_linear_bf16x2_wmma_b32n64, ((n + 63) / 64) as u32, ((m + 31) / 32) as u32, 256)
        };
        let mut args = [arg(&mut w), arg(&mut n), arg(&mut k), arg(&mut x), arg(&mut y), arg(&mut m)];
        unsafe { launch(func, (gx, gy, 1), (bx, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16x2_wmma_variant(
        &self,
        mut w: u64,
        mut n: i32,
        mut k: i32,
        mut x: u64,
        mut y: u64,
        mut m: i32,
        variant: u32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        assert!(k % 16 == 0);
        let (func, gx, gy, gz, bx): (hipFunction_t, u32, u32, u32, u32) = match variant {
            0 => (self.k_linear_bf16x2_wmma_b16n64, ((n + 63) / 64) as u32, ((m + 15) / 16) as u32, 1, 128),
            1 => (self.k_linear_bf16x2_wmma_b16n32, ((n + 31) / 32) as u32, ((m + 15) / 16) as u32, 1, 128),
            3 => (self.k_linear_bf16x2_wmma_b16n32_splitk, ((n + 31) / 32) as u32, ((m + 15) / 16) as u32, ((k + 63) / 64 / 6).clamp(1, 8) as u32, 128),
            4 => (self.k_linear_bf16x2_lds_b16n4_k512, ((n + 3) / 4) as u32, ((m + 15) / 16) as u32, 1, 256),
            5 => (self.k_linear_bf16x2_lds_b16n4_k256, ((n + 3) / 4) as u32, ((m + 15) / 16) as u32, 1, 256),
            6 => (self.k_linear_bf16x2_wmma_b16n16_kw4, ((n + 15) / 16) as u32, ((m + 15) / 16) as u32, 1, 128),
            7 => (self.k_linear_bf16x2_wmma_b16n16_kw8, ((n + 15) / 16) as u32, ((m + 15) / 16) as u32, 1, 256),
            _ => (self.k_linear_bf16x2_wmma_b32n64, ((n + 63) / 64) as u32, ((m + 31) / 32) as u32, 1, 256),
        };
        if gz > 1 {
            hip_check(
                unsafe { hipMemsetAsync(y as *mut c_void, 0, (m as usize) * (n as usize) * 4, st.raw()) },
                "hipMemsetAsync",
            )?;
        }
        let mut args = [arg(&mut w), arg(&mut n), arg(&mut k), arg(&mut x), arg(&mut y), arg(&mut m)];
        unsafe { launch(func, (gx, gy, gz), (bx, 1, 1), 0, st, &mut args) }
    }

    /// Fused `S8_K_W32` zero-barrier wave-private-LDS WMMA (`BMT=16, BN=64, KC=512`) + `clamped_relu2` + `FWHT64` + `Q8_G64`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_s8k_w32_xpose_relu2_fwht_q8(
        &self,
        mut w: u64,
        mut n: i32,
        mut k: i32,
        q8_in: &SkQ8ActScratch,
        y_q8_out: &SkQ8ActScratch,
        mut y_f32_scratch_or_zero: u64,
        mut m: i32,
        mut clamp_scale: f32,
        do_fwht: bool,
        two_term_in: bool,
        two_term_out: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        assert!(m <= 32 && n % 64 == 0 && k % 256 == 0);
        let func = if m <= 16 {
            if two_term_in { self.s8k_w32.xpose_relu2_fwht_q8_b16_2t } else { self.s8k_w32.xpose_relu2_fwht_q8_b16_1t }
        } else if two_term_in {
            self.s8k_w32.xpose_relu2_fwht_q8_b32_2t
        } else {
            self.s8k_w32.xpose_relu2_fwht_q8_b32_1t
        };
        let (mut xq0, mut xq1, mut xd0, mut xd1) = (q8_in.q0, q8_in.q1, q8_in.d0, q8_in.d1);
        let (mut yq0, mut yq1, mut yd0, mut yd1) = (y_q8_out.q0, y_q8_out.q1, y_q8_out.d0, y_q8_out.d1);
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_out_i: i32 = if two_term_out { 1 } else { 0 };
        let mut args = [
            arg(&mut w), arg(&mut n), arg(&mut k),
            arg(&mut xq0), arg(&mut xq1), arg(&mut xd0), arg(&mut xd1),
            arg(&mut yq0), arg(&mut yq1), arg(&mut yd0), arg(&mut yd1),
            arg(&mut y_f32_scratch_or_zero), arg(&mut m), arg(&mut clamp_scale),
            arg(&mut fwht_i), arg(&mut two_out_i),
        ];
        unsafe { launch(func, ((n / 64) as u32, 1, 1), (128, 1, 1), 0, st, &mut args) }
    }

    /// Pipelined 8-wave `S8_K_W32` WMMA (`BMT=16, BN=64, BK=256`) + `clamped_relu2` + `FWHT64` + `Q8_G64`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_s8k_w32_xpose_relu2_fwht_q8_pipe(
        &self,
        mut w: u64,
        mut n: i32,
        mut k: i32,
        q8_in: &SkQ8ActScratch,
        y_q8_out: &SkQ8ActScratch,
        mut y_f32_scratch_or_zero: u64,
        mut m: i32,
        mut clamp_scale: f32,
        do_fwht: bool,
        two_term_in: bool,
        two_term_out: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        assert!(m <= 32 && n % 64 == 0 && k % 256 == 0);
        let func = if two_term_in {
            self.s8k_w32.xpose_relu2_fwht_q8_b16_pipe_2t
        } else {
            self.s8k_w32.xpose_relu2_fwht_q8_b16_pipe_1t
        };
        let (mut xq0, mut xq1, mut xd0, mut xd1) = (q8_in.q0, q8_in.q1, q8_in.d0, q8_in.d1);
        let (mut yq0, mut yq1, mut yd0, mut yd1) = (y_q8_out.q0, y_q8_out.q1, y_q8_out.d0, y_q8_out.d1);
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_out_i: i32 = if two_term_out { 1 } else { 0 };
        let gy = ((m + 15) / 16) as u32;
        let mut args = [
            arg(&mut w), arg(&mut n), arg(&mut k),
            arg(&mut xq0), arg(&mut xq1), arg(&mut xd0), arg(&mut xd1),
            arg(&mut yq0), arg(&mut yq1), arg(&mut yd0), arg(&mut yd1),
            arg(&mut y_f32_scratch_or_zero), arg(&mut m), arg(&mut clamp_scale),
            arg(&mut fwht_i), arg(&mut two_out_i),
        ];
        unsafe { launch(func, ((n / 64) as u32, gy, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Fused single-launch MoE `pro_gate`: runs pipelined `S8_K_W32` `down_proj` (+ optional `FWHT64` -> `z_rot`)
    /// concurrently with deterministic FP32-activation LDS `BF16x2` router gate (`x_f32` -> `gate_logits`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_pro_down_fwht_and_gate_w32(
        &self,
        mut w_down: u64,
        mut latent: i32,
        mut k: i32,
        q8_in: &SkQ8ActScratch,
        mut z_rot: u64,
        do_fwht: bool,
        mut w_gate: u64,
        mut e: i32,
        mut x_f32: u64,
        mut gate_logits: u64,
        mut m: i32,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || latent <= 0 || k <= 0 || e <= 0 {
            return Ok(());
        }
        assert!(
            (5..=32).contains(&m) && (latent % 64 == 0) && (k % 256 == 0) && e <= 1024,
            "moe_pro_down_fwht_and_gate_w32 requires m in 5..=32, latent%64==0, k%256==0, e<=1024"
        );
        let (func, bmt) = if m <= 16 {
            (if two_term { self.k_moe_pro_down_fwht_and_gate_w32_2t_b16 } else { self.k_moe_pro_down_fwht_and_gate_w32_1t_b16 }, 16i32)
        } else {
            (if two_term { self.k_moe_pro_down_fwht_and_gate_w32_2t_b32 } else { self.k_moe_pro_down_fwht_and_gate_w32_1t_b32 }, 32i32)
        };
        let gx = ((latent / 64) + ((e + 3) / 4)) as u32;
        let gy = ((m + bmt - 1) / bmt) as u32;
        let (mut xq0, mut xq1, mut xd0, mut xd1) = (q8_in.q0, q8_in.q1, q8_in.d0, q8_in.d1);
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut args = [
            arg(&mut w_down), arg(&mut latent), arg(&mut k),
            arg(&mut xq0), arg(&mut xq1), arg(&mut xd0), arg(&mut xd1),
            arg(&mut z_rot), arg(&mut fwht_i),
            arg(&mut w_gate), arg(&mut e), arg(&mut x_f32), arg(&mut gate_logits), arg(&mut m),
        ];
        unsafe { launch(func, (gx, gy, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Fuses `S8_K_W32` pre-quantized linear (`M <= 4` `KW=1`; `M = 5..8` unfused if `y_f32 != 0` or `KW=2` when `y_f32 == 0`) + clamped `ReLU^2` + optional `FWHT64` + `Q8_G64` quant.
    /// Pass `0` for `y_f32_scratch_or_zero` on fused path (`m <= 8, n >= 4096`) to skip F32 writes.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_s8k_w32_preq_relu2_fwht_q8(
        &self,
        w: u64,
        n: i32,
        k: i32,
        q8_in: &SkQ8ActScratch,
        y_q8_out: &SkQ8ActScratch,
        y_f32_scratch_or_zero: u64,
        m: i32,
        clamp_scale: f32,
        do_fwht: bool,
        two_term_in: bool,
        two_term_out: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.linear_s8k_w32_preq_relu2_fwht_q8_ex(
            w, n, k, q8_in, y_q8_out, y_f32_scratch_or_zero, m, clamp_scale, do_fwht, two_term_in, two_term_out, true, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_s8k_w32_preq_relu2_fwht_q8_ex(
        &self,
        mut w: u64,
        mut n: i32,
        mut k: i32,
        q8_in: &SkQ8ActScratch,
        y_q8_out: &SkQ8ActScratch,
        mut y_f32_scratch_or_zero: u64,
        mut m: i32,
        mut clamp_scale: f32,
        do_fwht: bool,
        two_term_in: bool,
        two_term_out: bool,
        use_wmma: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        assert!(n % 64 == 0 && k % 256 == 0, "linear_s8k_w32_preq_relu2_fwht_q8 requires n%64==0 && k%256==0");
        if use_wmma && (3..=32).contains(&m) {
            return self.linear_s8k_w32_xpose_relu2_fwht_q8_pipe(
                w, n, k, q8_in, y_q8_out, y_f32_scratch_or_zero, m, clamp_scale, do_fwht, two_term_in, two_term_out, st,
            );
        }
        let use_fused = n >= 4096 && if use_wmma { m <= 4 } else { m <= 8 };
        if use_fused {
            let slot = match m {
                1 => 0usize,
                2 => 1,
                3..=4 => 2,
                5..=6 => 3,
                _ => 4,
            };
            let use_kw2 = m > 4;
            let func = match (use_kw2, two_term_in) {
                (false, false) => self.s8k_w32.relu2_fwht_q8_1t[slot],
                (false, true) => self.s8k_w32.relu2_fwht_q8_2t[slot],
                (true, false) => self.s8k_w32.relu2_fwht_q8_kw2_1t[slot],
                (true, true) => self.s8k_w32.relu2_fwht_q8_kw2_2t[slot],
            };
            let gx = (n / 64) as u32;
            let bx = if use_kw2 { 512 } else { 256 };
            let (mut xq0, mut xq1, mut xd0, mut xd1) = (q8_in.q0, q8_in.q1, q8_in.d0, q8_in.d1);
            let (mut yq0, mut yq1, mut yd0, mut yd1) = (y_q8_out.q0, y_q8_out.q1, y_q8_out.d0, y_q8_out.d1);
            let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
            let mut two_out_i: i32 = if two_term_out { 1 } else { 0 };
            let mut args = [
                arg(&mut w), arg(&mut n), arg(&mut k),
                arg(&mut xq0), arg(&mut xq1), arg(&mut xd0), arg(&mut xd1),
                arg(&mut yq0), arg(&mut yq1), arg(&mut yd0), arg(&mut yd1),
                arg(&mut y_f32_scratch_or_zero), arg(&mut m), arg(&mut clamp_scale),
                arg(&mut fwht_i), arg(&mut two_out_i),
            ];
            return unsafe { launch(func, (gx, 1, 1), (bx, 1, 1), 0, st, &mut args) };
        }
        if y_f32_scratch_or_zero != 0 {
            self.linear_sk_preq_w32(WeightFmt::S8K, w, n, k, q8_in, y_f32_scratch_or_zero, m, two_term_in, use_wmma, st)?;
            return self.clamped_relu2_fwht_q8(
                y_f32_scratch_or_zero, 0, y_q8_out, m, n, clamp_scale, do_fwht, two_term_out, st,
            );
        }
        Err(HipError {
            code: -1,
            context: "linear_s8k_w32_preq_relu2_fwht_q8",
            message: format!("m={m}, n={n} needs y_f32_scratch_or_zero != 0 for unfused fallback"),
        })
    }

    // ---- 3. Fused GDP (M) Kernels ----

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv_silu_update_all(
        &self,
        mut src_q: u64,
        mut src_k: u64,
        mut src_v: u64,
        mut src_stride: i32,
        mut state_q: u64,
        mut state_k: u64,
        mut state_v: u64,
        mut w_q: u64,
        mut w_k: u64,
        mut w_v: u64,
        mut out_q: u64,
        mut out_k: u64,
        mut out_v: u64,
        mut t: i32,
        mut c_q: i32,
        mut c_k: i32,
        mut c_v: i32,
        mut ck_q: u64,
        mut ck_k: u64,
        mut ck_v: u64,
        ck_slot_stride: usize,
        mut ck_slots: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let c_tot = c_q + c_k + c_v;
        if t <= 0 || c_tot <= 0 {
            return Ok(());
        }
        let mut stride_u64 = ck_slot_stride as u64;
        let gx = ((c_tot + 255) / 256) as u32;
        let mut args = [
            arg(&mut src_q),
            arg(&mut src_k),
            arg(&mut src_v),
            arg(&mut src_stride),
            arg(&mut state_q),
            arg(&mut state_k),
            arg(&mut state_v),
            arg(&mut w_q),
            arg(&mut w_k),
            arg(&mut w_v),
            arg(&mut out_q),
            arg(&mut out_k),
            arg(&mut out_v),
            arg(&mut t),
            arg(&mut c_q),
            arg(&mut c_k),
            arg(&mut c_v),
            arg(&mut ck_q),
            arg(&mut ck_k),
            arg(&mut ck_v),
            arg(&mut stride_u64),
            arg(&mut ck_slots),
        ];
        unsafe {
            launch(
                self.k_gdp_conv_silu_update_all,
                (gx, 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_l2_norm_qk(
        &self,
        mut q: u64,
        mut k: u64,
        mut n_q_rows: i32,
        mut n_k_rows: i32,
        mut d: i32,
        mut q_scale: f32,
        mut eps: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let rows = n_q_rows + n_k_rows;
        if rows <= 0 {
            return Ok(());
        }
        let mut args = [
            arg(&mut q),
            arg(&mut k),
            arg(&mut n_q_rows),
            arg(&mut n_k_rows),
            arg(&mut d),
            arg(&mut q_scale),
            arg(&mut eps),
        ];
        unsafe { launch(self.k_gdp_l2_norm_qk, (rows as u32, 1, 1), (32, 1, 1), 0, st, &mut args) }
    }

    /// Fused conv1d(`k=4`) + SiLU + state/checkpoint update + per-head L2 norm (`q`, `k`) supporting `k_hh` (`1`, `3`, etc.).
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv_silu_l2norm(
        &self,
        mut src_q: u64,
        mut src_k: u64,
        mut src_v: u64,
        mut src_stride: i32,
        mut state_q: u64,
        mut state_k: u64,
        mut state_v: u64,
        mut w_q: u64,
        mut w_k: u64,
        mut w_v: u64,
        mut out_q: u64,
        mut out_k: u64,
        mut out_v: u64,
        mut t: i32,
        mut h_qk: i32,
        k_hh: i32,
        mut d_k: i32,
        mut c_v: i32,
        mut q_scale: f32,
        mut eps: f32,
        mut ck_q: u64,
        mut ck_k: u64,
        mut ck_v: u64,
        ck_slot_stride: usize,
        mut ck_slots: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || (h_qk <= 0 && c_v <= 0) {
            return Ok(());
        }
        assert!(d_k <= 256, "gdp_conv_silu_l2norm requires d_k <= 256");
        let khh = k_hh.max(1);
        let mut stride_u64 = ck_slot_stride as u64;
        let gx = (h_qk * (1 + khh) + ((c_v + 127) / 128)) as u32;
        if gx == 0 {
            return Ok(());
        }
        let mut khh_i = khh;
        let mut args = [
            arg(&mut src_q), arg(&mut src_k), arg(&mut src_v), arg(&mut src_stride),
            arg(&mut state_q), arg(&mut state_k), arg(&mut state_v),
            arg(&mut w_q), arg(&mut w_k), arg(&mut w_v),
            arg(&mut out_q), arg(&mut out_k), arg(&mut out_v),
            arg(&mut t), arg(&mut h_qk), arg(&mut khh_i), arg(&mut d_k), arg(&mut c_v),
            arg(&mut q_scale), arg(&mut eps),
            arg(&mut ck_q), arg(&mut ck_k), arg(&mut ck_v),
            arg(&mut stride_u64), arg(&mut ck_slots),
        ];
        unsafe { launch(self.k_gdp_conv_silu_l2norm, (gx, 1, 1), (128, 1, 1), 0, st, &mut args) }
    }

    /// Tree-structured (`T <= 8`) fused conv1d(`k=4`) + SiLU + per-head L2 norm (`q`, `k`) writing checkpoints for every node `t`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv_silu_l2norm_tree(
        &self,
        src_q: u64,
        src_k: u64,
        src_v: u64,
        src_stride: i32,
        state_q: u64,
        state_k: u64,
        state_v: u64,
        w_q: u64,
        w_k: u64,
        w_v: u64,
        out_q: u64,
        out_k: u64,
        out_v: u64,
        t: i32,
        h_qk: i32,
        k_hh: i32,
        d_k: i32,
        c_v: i32,
        q_scale: f32,
        eps: f32,
        ck_q: u64,
        ck_k: u64,
        ck_v: u64,
        ck_slot_stride: usize,
        ck_slots: i32,
        tree_parent_packed: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.gdp_conv_silu_l2norm_tree_t16(
            src_q, src_k, src_v, src_stride, state_q, state_k, state_v,
            w_q, w_k, w_v, out_q, out_k, out_v, t, h_qk, k_hh, d_k, c_v,
            q_scale, eps, ck_q, ck_k, ck_v, ck_slot_stride, ck_slots,
            tree_parent_packed, 0, 0, st,
        )
    }

    /// Tree-structured (`T <= 16`, optional `d_ctrl`) fused conv1d(`k=4`) + SiLU + per-head L2 norm (`q`, `k`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv_silu_l2norm_tree_t16(
        &self,
        mut src_q: u64,
        mut src_k: u64,
        mut src_v: u64,
        mut src_stride: i32,
        mut state_q: u64,
        mut state_k: u64,
        mut state_v: u64,
        mut w_q: u64,
        mut w_k: u64,
        mut w_v: u64,
        mut out_q: u64,
        mut out_k: u64,
        mut out_v: u64,
        mut t: i32,
        mut h_qk: i32,
        k_hh: i32,
        mut d_k: i32,
        mut c_v: i32,
        mut q_scale: f32,
        mut eps: f32,
        mut ck_q: u64,
        mut ck_k: u64,
        mut ck_v: u64,
        ck_slot_stride: usize,
        mut ck_slots: i32,
        mut tree_parent_lo: u64,
        mut tree_parent_hi: u64,
        mut d_ctrl: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || (h_qk <= 0 && c_v <= 0) {
            return Ok(());
        }
        assert!(t <= 16 && d_k <= 256, "gdp_conv_silu_l2norm_tree_t16 requires t <= 16 && d_k <= 256");
        let khh = k_hh.max(1);
        let mut stride_u64 = ck_slot_stride as u64;
        let gx = (h_qk * (1 + khh) + ((c_v + 127) / 128)) as u32;
        if gx == 0 {
            return Ok(());
        }
        let mut khh_i = khh;
        let mut args = [
            arg(&mut src_q), arg(&mut src_k), arg(&mut src_v), arg(&mut src_stride),
            arg(&mut state_q), arg(&mut state_k), arg(&mut state_v),
            arg(&mut w_q), arg(&mut w_k), arg(&mut w_v),
            arg(&mut out_q), arg(&mut out_k), arg(&mut out_v),
            arg(&mut t), arg(&mut h_qk), arg(&mut khh_i), arg(&mut d_k), arg(&mut c_v),
            arg(&mut q_scale), arg(&mut eps),
            arg(&mut ck_q), arg(&mut ck_k), arg(&mut ck_v),
            arg(&mut stride_u64), arg(&mut ck_slots),
            arg(&mut tree_parent_lo), arg(&mut tree_parent_hi), arg(&mut d_ctrl),
        ];
        unsafe { launch(self.k_gdp_conv_silu_l2norm_tree, (gx, 1, 1), (128, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    /// GDP recurrent scan (`force_rw`: `0` = auto `R_WAVE=1` at `d_k==128 && k_hh==3 && t>=16`, `1` = force `R_WAVE=1`, `2` = force `R_WAVE=2`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_with_rw(
        &self,
        mut q: u64,
        mut k: u64,
        mut v: u64,
        mut decay_logit: u64,
        mut beta_logit: u64,
        mut dt_bias: u64,
        mut a_log: u64,
        mut state_s: u64,
        mut o_out: u64,
        mut t: i32,
        mut h_qk: i32,
        mut h_v: i32,
        mut k_hh: i32,
        mut d_k: i32,
        mut d_v: i32,
        mut logit_stride: i32,
        has_lb: bool,
        mut lb: f32,
        mut ck_s: u64,
        ck_slot_stride: usize,
        mut ck_slots: i32,
        force_rw: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || h_v <= 0 || d_v <= 0 {
            return Ok(());
        }
        let mut has_lb_i: i32 = if has_lb { 1 } else { 0 };
        let mut stride_u64 = ck_slot_stride as u64;
        let gy = h_v as u32;
        if (d_k == 128 || d_k == 64) && k_hh == 3 {
            let use_rw1 = d_k == 128 && (force_rw == 1 || (force_rw == 0 && t >= 16));
            let (func, gx): (hipFunction_t, u32) = if use_rw1 {
                (self.k_gdp_recurrent_scan_dk128_k3_rw1, ((d_v + 3) / 4) as u32)
            } else if d_k == 128 {
                (self.k_gdp_recurrent_scan_dk128_k3, ((d_v + 7) / 8) as u32)
            } else {
                (self.k_gdp_recurrent_scan_dk64_k3, ((d_v + 7) / 8) as u32)
            };
            let mut args = [
                arg(&mut q), arg(&mut k), arg(&mut v),
                arg(&mut decay_logit), arg(&mut beta_logit),
                arg(&mut dt_bias), arg(&mut a_log),
                arg(&mut state_s), arg(&mut o_out),
                arg(&mut t), arg(&mut h_qk), arg(&mut h_v), arg(&mut d_v), arg(&mut logit_stride),
                arg(&mut has_lb_i), arg(&mut lb),
                arg(&mut ck_s), arg(&mut stride_u64), arg(&mut ck_slots),
            ];
            unsafe { launch(func, (gx, gy, 1), (128, 1, 1), 0, st, &mut args) }
        } else {
            let gx = ((d_v + 7) / 8) as u32;
            let mut args = [
                arg(&mut q), arg(&mut k), arg(&mut v),
                arg(&mut decay_logit), arg(&mut beta_logit),
                arg(&mut dt_bias), arg(&mut a_log),
                arg(&mut state_s), arg(&mut o_out),
                arg(&mut t), arg(&mut h_qk), arg(&mut h_v), arg(&mut k_hh),
                arg(&mut d_k), arg(&mut d_v), arg(&mut logit_stride),
                arg(&mut has_lb_i), arg(&mut lb),
                arg(&mut ck_s), arg(&mut stride_u64), arg(&mut ck_slots),
            ];
            unsafe {
                launch(
                    self.k_gdp_recurrent_scan_generic,
                    (gx, gy, 1),
                    (128, 1, 1),
                    0,
                    st,
                    &mut args,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan(
        &self,
        q: u64,
        k: u64,
        v: u64,
        decay_logit: u64,
        beta_logit: u64,
        dt_bias: u64,
        a_log: u64,
        state_s: u64,
        o_out: u64,
        t: i32,
        h_qk: i32,
        h_v: i32,
        k_hh: i32,
        d_k: i32,
        d_v: i32,
        logit_stride: i32,
        has_lb: bool,
        lb: f32,
        ck_s: u64,
        ck_slot_stride: usize,
        ck_slots: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.gdp_recurrent_scan_with_rw(
            q, k, v, decay_logit, beta_logit, dt_bias, a_log, state_s, o_out,
            t, h_qk, h_v, k_hh, d_k, d_v, logit_stride, has_lb, lb, ck_s, ck_slot_stride, ck_slots,
            0, st,
        )
    }

    /// Tree-structured (`T <= 8`) GDP recurrent scan supporting branching via `d_branch_s_scratch` (`[T, H_v, D_v, D_k]`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_tree(
        &self,
        q: u64,
        k: u64,
        v: u64,
        decay_logit: u64,
        beta_logit: u64,
        dt_bias: u64,
        a_log: u64,
        state_s: u64,
        o_out: u64,
        d_branch_s_scratch: u64,
        t: i32,
        h_qk: i32,
        h_v: i32,
        k_hh: i32,
        d_k: i32,
        d_v: i32,
        logit_stride: i32,
        has_lb: bool,
        lb: f32,
        ck_s: u64,
        ck_slot_stride: usize,
        ck_slots: i32,
        tree_parent_packed: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.gdp_recurrent_scan_tree_t16(
            q, k, v, decay_logit, beta_logit, dt_bias, a_log, state_s, o_out, d_branch_s_scratch,
            t, h_qk, h_v, k_hh, d_k, d_v, logit_stride, has_lb, lb,
            ck_s, ck_slot_stride, ck_slots, tree_parent_packed, 0, 0, st,
        )
    }

    /// Tree-structured (`T <= 16`, optional `d_ctrl`) GDP recurrent scan via `d_branch_s_scratch` (`[T, H_v, D_v, D_k]`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_tree_t16(
        &self,
        mut q: u64,
        mut k: u64,
        mut v: u64,
        mut decay_logit: u64,
        mut beta_logit: u64,
        mut dt_bias: u64,
        mut a_log: u64,
        mut state_s: u64,
        mut o_out: u64,
        mut d_branch_s_scratch: u64,
        mut t: i32,
        mut h_qk: i32,
        mut h_v: i32,
        mut k_hh: i32,
        mut d_k: i32,
        mut d_v: i32,
        mut logit_stride: i32,
        has_lb: bool,
        mut lb: f32,
        mut ck_s: u64,
        ck_slot_stride: usize,
        mut ck_slots: i32,
        mut tree_parent_lo: u64,
        mut tree_parent_hi: u64,
        mut d_ctrl: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || h_v <= 0 || d_v <= 0 {
            return Ok(());
        }
        assert!(t <= 16, "gdp_recurrent_scan_tree_t16 requires t <= 16");
        let mut has_lb_i: i32 = if has_lb { 1 } else { 0 };
        let mut stride_u64 = ck_slot_stride as u64;
        let gy = h_v as u32;
        let (func, gx): (hipFunction_t, u32) = if d_k == 128 && k_hh == 3 {
            (self.k_gdp_recurrent_scan_tree_dk128_k3, ((d_v + 3) / 4) as u32)
        } else {
            (self.k_gdp_recurrent_scan_tree_generic, ((d_v + 7) / 8) as u32)
        };
        let mut args = [
            arg(&mut q), arg(&mut k), arg(&mut v),
            arg(&mut decay_logit), arg(&mut beta_logit),
            arg(&mut dt_bias), arg(&mut a_log),
            arg(&mut state_s), arg(&mut o_out), arg(&mut d_branch_s_scratch),
            arg(&mut t), arg(&mut h_qk), arg(&mut h_v), arg(&mut k_hh),
            arg(&mut d_k), arg(&mut d_v), arg(&mut logit_stride),
            arg(&mut has_lb_i), arg(&mut lb),
            arg(&mut ck_s), arg(&mut stride_u64), arg(&mut ck_slots),
            arg(&mut tree_parent_lo), arg(&mut tree_parent_hi), arg(&mut d_ctrl),
        ];
        unsafe { launch(func, (gx, gy, 1), (128, 1, 1), 0, st, &mut args) }
    }

    /// Replay committed accepted tree path `d_ctrl->compact_offs[0..d_ctrl->n_keep]` from snapshot `snap_*` + projection cache
    /// (`proj_*`, row stride `proj_stride`) directly into `state_*` without host sync or D2D compaction copies.
    /// `snap_* == 0` reads initial state from `state_*`. `o_out_or_zero == 0` skips writing `O`.
    #[allow(clippy::too_many_arguments)]
    pub fn replay_gdp_from_proj_cache_tree(
        &self,
        mut proj_q: u64,
        mut proj_k: u64,
        mut proj_v: u64,
        mut proj_decay: u64,
        mut proj_beta: u64,
        mut proj_stride: i32,
        mut snap_q: u64,
        mut snap_k: u64,
        mut snap_v: u64,
        mut snap_s: u64,
        mut state_q: u64,
        mut state_k: u64,
        mut state_v: u64,
        mut state_s: u64,
        mut w_q: u64,
        mut w_k: u64,
        mut w_v: u64,
        mut dt_bias: u64,
        mut a_log: u64,
        mut scratch_q: u64,
        mut scratch_k: u64,
        mut scratch_v: u64,
        mut o_out_or_zero: u64,
        mut h_qk: i32,
        mut h_v: i32,
        k_hh: i32,
        mut d_k: i32,
        mut d_v: i32,
        has_lb: bool,
        mut lb: f32,
        mut q_scale: f32,
        mut eps: f32,
        mut d_ctrl: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if d_ctrl == 0 || h_v <= 0 || d_v <= 0 || (h_qk <= 0 && d_v <= 0) {
            return Ok(());
        }
        assert!(d_k <= 256, "replay_gdp_from_proj_cache_tree requires d_k <= 256");
        let khh = k_hh.max(1);
        let mut khh_i = khh;
        let mut c_v = h_v * khh * d_v;
        let gx_conv = (h_qk * (1 + khh) + ((c_v + 127) / 128)) as u32;
        if gx_conv > 0 {
            let mut cargs = [
                arg(&mut proj_q), arg(&mut proj_k), arg(&mut proj_v), arg(&mut proj_stride),
                arg(&mut snap_q), arg(&mut snap_k), arg(&mut snap_v),
                arg(&mut state_q), arg(&mut state_k), arg(&mut state_v),
                arg(&mut w_q), arg(&mut w_k), arg(&mut w_v),
                arg(&mut scratch_q), arg(&mut scratch_k), arg(&mut scratch_v),
                arg(&mut h_qk), arg(&mut khh_i), arg(&mut d_k), arg(&mut c_v),
                arg(&mut q_scale), arg(&mut eps), arg(&mut d_ctrl),
            ];
            unsafe {
                launch(
                    self.k_gdp_conv_silu_l2norm_replay_tree,
                    (gx_conv, 1, 1),
                    (128, 1, 1),
                    0,
                    st,
                    &mut cargs,
                )?;
            }
        }
        let mut has_lb_i: i32 = if has_lb { 1 } else { 0 };
        let gy = h_v as u32;
        let (func, gx): (hipFunction_t, u32) = if d_k == 128 && khh == 3 {
            (self.k_gdp_recurrent_scan_replay_tree_dk128_k3, ((d_v + 3) / 4) as u32)
        } else {
            (self.k_gdp_recurrent_scan_replay_tree_generic, ((d_v + 7) / 8) as u32)
        };
        let mut sargs = [
            arg(&mut scratch_q), arg(&mut scratch_k), arg(&mut scratch_v),
            arg(&mut proj_decay), arg(&mut proj_beta),
            arg(&mut dt_bias), arg(&mut a_log),
            arg(&mut snap_s), arg(&mut state_s), arg(&mut o_out_or_zero),
            arg(&mut h_qk), arg(&mut h_v), arg(&mut khh_i), arg(&mut d_k), arg(&mut d_v),
            arg(&mut proj_stride), arg(&mut has_lb_i), arg(&mut lb), arg(&mut d_ctrl),
        ];
        unsafe { launch(func, (gx, gy, 1), (128, 1, 1), 0, st, &mut sargs) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_rmsnorm_gated(
        &self,
        mut o: u64,
        mut og: u64,
        mut norm_w: u64,
        mut out: u64,
        mut t: i32,
        mut h_v: i32,
        mut d_v: i32,
        mut og_stride: i32,
        mut eps: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || h_v <= 0 {
            return Ok(());
        }
        let mut args = [
            arg(&mut o),
            arg(&mut og),
            arg(&mut norm_w),
            arg(&mut out),
            arg(&mut t),
            arg(&mut h_v),
            arg(&mut d_v),
            arg(&mut og_stride),
            arg(&mut eps),
        ];
        unsafe {
            launch(
                self.k_gdp_rmsnorm_gated,
                (h_v as u32, t as u32, 1),
                (64, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    /// Fused `gdp_recurrent_scan` + `gdp_rmsnorm_gated` (`o_norm = rmsnorm(o * silu(og)) * norm_w`).
    /// For `d_k in {64, 128}`, `k_hh == 3`, `d_v <= 64`, executes in a single kernel launch without writing `d_o`.
    /// Falls back cleanly to `gdp_recurrent_scan` + `gdp_rmsnorm_gated` using `d_o_scratch_or_zero` for other shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_gated(
        &self,
        mut q: u64,
        mut k: u64,
        mut v: u64,
        mut decay_logit: u64,
        mut beta_logit: u64,
        mut dt_bias: u64,
        mut a_log: u64,
        mut state_s: u64,
        mut o_norm_out: u64,
        d_o_scratch_or_zero: u64,
        mut og: u64,
        mut norm_w: u64,
        mut t: i32,
        mut h_qk: i32,
        mut h_v: i32,
        k_hh: i32,
        d_k: i32,
        mut d_v: i32,
        mut logit_stride: i32,
        mut og_stride: i32,
        has_lb: bool,
        mut lb: f32,
        mut eps: f32,
        mut ck_s: u64,
        ck_slot_stride: usize,
        mut ck_slots: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || h_v <= 0 || d_v <= 0 {
            return Ok(());
        }
        if t > 1 && ck_s == 0 && d_k == 128 && k_hh == 3 && d_v <= 64 {
            let mut has_lb_i: i32 = if has_lb { 1 } else { 0 };
            let gx = ((d_v + 3) / 4) as u32;
            if ((q | k | state_s) & 15) == 0 {
                let mut args = [
                    arg(&mut q), arg(&mut k), arg(&mut v),
                    arg(&mut decay_logit), arg(&mut beta_logit),
                    arg(&mut dt_bias), arg(&mut a_log),
                    arg(&mut state_s), arg(&mut o_norm_out),
                    arg(&mut t), arg(&mut h_qk), arg(&mut h_v), arg(&mut d_v),
                    arg(&mut logit_stride), arg(&mut has_lb_i), arg(&mut lb),
                ];
                unsafe {
                    launch(self.k_gdp_recurrent_scan_dk128_k3_rw1_f4, (gx, h_v as u32, 1), (128, 1, 1), 0, st, &mut args)?;
                }
                let mut nargs = [
                    arg(&mut o_norm_out), arg(&mut og), arg(&mut norm_w),
                    arg(&mut t), arg(&mut h_v), arg(&mut d_v), arg(&mut og_stride), arg(&mut eps),
                ];
                return unsafe {
                    launch(self.k_gdp_rmsnorm_gated_inplace, (h_v as u32, t as u32, 1), (64, 1, 1), 0, st, &mut nargs)
                };
            }
            let mut args = [
                arg(&mut q), arg(&mut k), arg(&mut v),
                arg(&mut decay_logit), arg(&mut beta_logit),
                arg(&mut dt_bias), arg(&mut a_log),
                arg(&mut state_s), arg(&mut o_norm_out), arg(&mut og),
                arg(&mut t), arg(&mut h_qk), arg(&mut h_v), arg(&mut d_v),
                arg(&mut logit_stride), arg(&mut og_stride),
                arg(&mut has_lb_i), arg(&mut lb),
            ];
            unsafe {
                launch(self.k_gdp_recurrent_scan_dk128_k3_rw1_silu_gate, (gx, h_v as u32, 1), (128, 1, 1), 0, st, &mut args)?;
            }
            let mut nargs = [
                arg(&mut o_norm_out), arg(&mut norm_w),
                arg(&mut t), arg(&mut h_v), arg(&mut d_v), arg(&mut eps),
            ];
            return unsafe {
                launch(self.k_gdp_rmsnorm_inplace, (t as u32, h_v as u32, 1), (64, 1, 1), 0, st, &mut nargs)
            };
        }
        if (t == 1 || d_o_scratch_or_zero == 0) && (d_k == 128 || d_k == 64) && k_hh == 3 && d_v <= 64 {
            let mut has_lb_i: i32 = if has_lb { 1 } else { 0 };
            let mut stride_u64 = ck_slot_stride as u64;
            let func = if d_k == 128 {
                self.k_gdp_recurrent_scan_dk128_k3_gated
            } else {
                self.k_gdp_recurrent_scan_dk64_k3_gated
            };
            let mut args = [
                arg(&mut q),
                arg(&mut k),
                arg(&mut v),
                arg(&mut decay_logit),
                arg(&mut beta_logit),
                arg(&mut dt_bias),
                arg(&mut a_log),
                arg(&mut state_s),
                arg(&mut o_norm_out),
                arg(&mut og),
                arg(&mut norm_w),
                arg(&mut t),
                arg(&mut h_qk),
                arg(&mut h_v),
                arg(&mut d_v),
                arg(&mut logit_stride),
                arg(&mut og_stride),
                arg(&mut has_lb_i),
                arg(&mut lb),
                arg(&mut eps),
                arg(&mut ck_s),
                arg(&mut stride_u64),
                arg(&mut ck_slots),
            ];
            return unsafe { launch(func, (1, h_v as u32, 1), (512, 1, 1), 0, st, &mut args) };
        }
        if d_o_scratch_or_zero == 0 {
            return Err(HipError {
                code: -1,
                context: "gdp_recurrent_scan_gated",
                message: format!("d_o_scratch_or_zero required for d_k={d_k}, k_hh={k_hh}, d_v={d_v}"),
            });
        }
        self.gdp_recurrent_scan(
            q, k, v, decay_logit, beta_logit, dt_bias, a_log, state_s, d_o_scratch_or_zero,
            t, h_qk, h_v, k_hh, d_k, d_v, logit_stride, has_lb, lb, ck_s, ck_slot_stride, ck_slots, st,
        )?;
        self.gdp_rmsnorm_gated(d_o_scratch_or_zero, og, norm_w, o_norm_out, t, h_v, d_v, og_stride, eps, st)
    }

    /// Experimental no-scratch Chunkwise WY Gated DeltaNet scan (`B_t=4, grid=(8, H_v, 1)`).
    /// Benchmarked slower than `gdp_recurrent_scan_gated`'s `rw1_f4 + rmsnorm_gated_inplace` on RX 9070 XT
    /// without a caller-owned inter-chunk workspace buffer; exposed for parity testing and benchmarking.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_chunk_wy_noscratch(
        &self,
        mut q: u64,
        mut k: u64,
        mut v: u64,
        mut decay_logit: u64,
        mut beta_logit: u64,
        mut dt_bias: u64,
        mut a_log: u64,
        mut state_s: u64,
        mut o_norm_out: u64,
        mut og: u64,
        mut norm_w: u64,
        mut t: i32,
        mut h_qk: i32,
        mut h_v: i32,
        mut d_v: i32,
        mut logit_stride: i32,
        mut og_stride: i32,
        has_lb: bool,
        mut lb: f32,
        mut eps: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut has_lb_i: i32 = if has_lb { 1 } else { 0 };
        let mut args = [
            arg(&mut q), arg(&mut k), arg(&mut v),
            arg(&mut decay_logit), arg(&mut beta_logit),
            arg(&mut dt_bias), arg(&mut a_log),
            arg(&mut state_s), arg(&mut o_norm_out),
            arg(&mut og), arg(&mut norm_w),
            arg(&mut t), arg(&mut h_qk), arg(&mut h_v),
            arg(&mut logit_stride), arg(&mut og_stride),
            arg(&mut has_lb_i), arg(&mut lb), arg(&mut eps),
        ];
        unsafe {
            launch(self.k_gdp_chunk_wy_dk128_k3_gated, (8, h_v as u32, 1), (256, 1, 1), 0, st, &mut args)?;
        }
        let mut nargs = [
            arg(&mut o_norm_out), arg(&mut norm_w),
            arg(&mut t), arg(&mut h_v), arg(&mut d_v), arg(&mut eps),
        ];
        unsafe {
            launch(self.k_gdp_rmsnorm_inplace, (t as u32, h_v as u32, 1), (64, 1, 1), 0, st, &mut nargs)
        }
    }

    /// Single-launch fused tree Gated DeltaNet scan + `RMSNorm(d_v=128) * silu(og)` epilogue (`d_k == 128 && d_v == 128 && k_hh == 3 && t <= 16`).
    /// Falls back to `gdp_recurrent_scan_tree_gated` for other shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_gated_tree_t16(
        &self,
        q: u64,
        k: u64,
        v: u64,
        decay_logit: u64,
        beta_logit: u64,
        dt_bias: u64,
        a_log: u64,
        state_s: u64,
        o_norm_out: u64,
        d_o_scratch_or_zero: u64,
        d_branch_s_scratch: u64,
        og: u64,
        norm_w: u64,
        t: i32,
        h_qk: i32,
        h_v: i32,
        k_hh: i32,
        d_k: i32,
        d_v: i32,
        logit_stride: i32,
        og_stride: i32,
        has_lb: bool,
        lb: f32,
        eps: f32,
        ck_s: u64,
        ck_slot_stride: usize,
        ck_slots: i32,
        tree_parent_lo: u64,
        tree_parent_hi: u64,
        d_ctrl: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.gdp_recurrent_scan_gated_tree_t16_impl(
            q, k, v, decay_logit, beta_logit, dt_bias, a_log, state_s, o_norm_out,
            d_o_scratch_or_zero, d_branch_s_scratch, og, norm_w,
            t, h_qk, h_v, k_hh, d_k, d_v, logit_stride, og_stride,
            has_lb, lb, eps, ck_s, ck_slot_stride, ck_slots,
            tree_parent_lo, tree_parent_hi, d_ctrl, true, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_gated_tree_t16_variant(
        &self,
        q: u64, k: u64, v: u64, decay_logit: u64, beta_logit: u64, dt_bias: u64, a_log: u64,
        state_s: u64, o_norm_out: u64, d_o_scratch_or_zero: u64, d_branch_s_scratch: u64,
        og: u64, norm_w: u64, t: i32, h_qk: i32, h_v: i32, k_hh: i32, d_k: i32, d_v: i32,
        logit_stride: i32, og_stride: i32, has_lb: bool, lb: f32, eps: f32,
        ck_s: u64, ck_slot_stride: usize, ck_slots: i32,
        tree_parent_lo: u64, tree_parent_hi: u64, d_ctrl: u64, use_w32: bool, st: &HipStream,
    ) -> Result<(), HipError> {
        self.gdp_recurrent_scan_gated_tree_t16_impl(
            q, k, v, decay_logit, beta_logit, dt_bias, a_log, state_s, o_norm_out,
            d_o_scratch_or_zero, d_branch_s_scratch, og, norm_w,
            t, h_qk, h_v, k_hh, d_k, d_v, logit_stride, og_stride,
            has_lb, lb, eps, ck_s, ck_slot_stride, ck_slots,
            tree_parent_lo, tree_parent_hi, d_ctrl, use_w32, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gdp_recurrent_scan_gated_tree_t16_impl(
        &self,
        mut q: u64,
        mut k: u64,
        mut v: u64,
        mut decay_logit: u64,
        mut beta_logit: u64,
        mut dt_bias: u64,
        mut a_log: u64,
        mut state_s: u64,
        mut o_norm_out: u64,
        d_o_scratch_or_zero: u64,
        mut d_branch_s_scratch: u64,
        mut og: u64,
        mut norm_w: u64,
        mut t: i32,
        mut h_qk: i32,
        mut h_v: i32,
        k_hh: i32,
        d_k: i32,
        d_v: i32,
        mut logit_stride: i32,
        mut og_stride: i32,
        has_lb: bool,
        mut lb: f32,
        mut eps: f32,
        mut ck_s: u64,
        ck_slot_stride: usize,
        mut ck_slots: i32,
        mut tree_parent_lo: u64,
        mut tree_parent_hi: u64,
        mut d_ctrl: u64,
        use_w32: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || h_v <= 0 || d_v <= 0 {
            return Ok(());
        }
        assert!(t <= 16, "gdp_recurrent_scan_gated_tree_t16 requires t <= 16");
        let aligned = ((q | k | state_s | d_branch_s_scratch) & 15) == 0
            && (ck_s == 0 || ((ck_s & 15) == 0 && (ck_slot_stride & 3) == 0));
        if d_k == 128 && d_v == 128 && k_hh == 3 && aligned {
            let mut has_lb_i: i32 = if has_lb { 1 } else { 0 };
            let mut stride_u64 = ck_slot_stride as u64;
            let (func, bx) = if use_w32 {
                (self.k_gdp_recurrent_scan_gated_tree_dk128_dv128_k3_w32, 1024u32)
            } else {
                (self.k_gdp_recurrent_scan_gated_tree_dk128_dv128_k3_w16, 512u32)
            };
            let mut args = [
                arg(&mut q), arg(&mut k), arg(&mut v),
                arg(&mut decay_logit), arg(&mut beta_logit),
                arg(&mut dt_bias), arg(&mut a_log),
                arg(&mut state_s), arg(&mut o_norm_out), arg(&mut d_branch_s_scratch),
                arg(&mut og), arg(&mut norm_w),
                arg(&mut t), arg(&mut h_qk), arg(&mut h_v),
                arg(&mut logit_stride), arg(&mut og_stride),
                arg(&mut has_lb_i), arg(&mut lb), arg(&mut eps),
                arg(&mut ck_s), arg(&mut stride_u64), arg(&mut ck_slots),
                arg(&mut tree_parent_lo), arg(&mut tree_parent_hi), arg(&mut d_ctrl),
            ];
            return unsafe { launch(func, (1, h_v as u32, 1), (bx, 1, 1), 0, st, &mut args) };
        }
        self.gdp_recurrent_scan_tree_gated(
            q, k, v, decay_logit, beta_logit, dt_bias, a_log, state_s, o_norm_out,
            d_o_scratch_or_zero, d_branch_s_scratch, og, norm_w,
            t, h_qk, h_v, k_hh, d_k, d_v, logit_stride, og_stride,
            has_lb, lb, eps, ck_s, ck_slot_stride, ck_slots,
            tree_parent_lo, tree_parent_hi, d_ctrl, st,
        )
    }

    /// Fused tree-attention Gated DeltaNet scan + SiLU-gate per-head RMSNorm (`d_k == 128 && k_hh == 3 && d_v <= 64`).
    /// Falls back to `gdp_recurrent_scan_tree_t16` + `gdp_rmsnorm_gated` using `d_o_scratch_or_zero` for other shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_tree_gated(
        &self,
        q: u64,
        k: u64,
        v: u64,
        decay_logit: u64,
        beta_logit: u64,
        dt_bias: u64,
        a_log: u64,
        state_s: u64,
        mut o_norm_out: u64,
        d_o_scratch_or_zero: u64,
        d_branch_s_scratch: u64,
        mut og: u64,
        mut norm_w: u64,
        mut t: i32,
        h_qk: i32,
        mut h_v: i32,
        k_hh: i32,
        d_k: i32,
        mut d_v: i32,
        logit_stride: i32,
        mut og_stride: i32,
        has_lb: bool,
        lb: f32,
        mut eps: f32,
        ck_s: u64,
        ck_slot_stride: usize,
        ck_slots: i32,
        tree_parent_lo: u64,
        tree_parent_hi: u64,
        d_ctrl: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || h_v <= 0 || d_v <= 0 {
            return Ok(());
        }
        assert!(t <= 16, "gdp_recurrent_scan_tree_gated requires t <= 16");
        if d_k == 128 && k_hh == 3 && d_v <= 64 {
            if d_o_scratch_or_zero != 0 {
                self.gdp_recurrent_scan_tree_t16(
                    q, k, v, decay_logit, beta_logit, dt_bias, a_log, state_s, d_o_scratch_or_zero,
                    d_branch_s_scratch, t, h_qk, h_v, k_hh, d_k, d_v, logit_stride, has_lb, lb,
                    ck_s, ck_slot_stride, ck_slots, tree_parent_lo, tree_parent_hi, d_ctrl, st,
                )?;
                return self.gdp_rmsnorm_gated(d_o_scratch_or_zero, og, norm_w, o_norm_out, t, h_v, d_v, og_stride, eps, st);
            }
            self.gdp_recurrent_scan_tree_t16(
                q, k, v, decay_logit, beta_logit, dt_bias, a_log, state_s, o_norm_out,
                d_branch_s_scratch, t, h_qk, h_v, k_hh, d_k, d_v, logit_stride, has_lb, lb,
                ck_s, ck_slot_stride, ck_slots, tree_parent_lo, tree_parent_hi, d_ctrl, st,
            )?;
            let mut nargs = [
                arg(&mut o_norm_out), arg(&mut og), arg(&mut norm_w),
                arg(&mut t), arg(&mut h_v), arg(&mut d_v), arg(&mut og_stride), arg(&mut eps),
            ];
            return unsafe {
                launch(self.k_gdp_rmsnorm_gated_inplace, (h_v as u32, t as u32, 1), (64, 1, 1), 0, st, &mut nargs)
            };
        }
        if d_o_scratch_or_zero == 0 {
            return Err(HipError {
                code: -1,
                context: "gdp_recurrent_scan_tree_gated",
                message: format!("d_o_scratch_or_zero required for d_k={d_k}, k_hh={k_hh}, d_v={d_v}"),
            });
        }
        self.gdp_recurrent_scan_tree_t16(
            q, k, v, decay_logit, beta_logit, dt_bias, a_log, state_s, d_o_scratch_or_zero,
            d_branch_s_scratch, t, h_qk, h_v, k_hh, d_k, d_v, logit_stride, has_lb, lb,
            ck_s, ck_slot_stride, ck_slots, tree_parent_lo, tree_parent_hi, d_ctrl, st,
        )?;
        self.gdp_rmsnorm_gated(d_o_scratch_or_zero, og, norm_w, o_norm_out, t, h_v, d_v, og_stride, eps, st)
    }

    // ---- 4. Paged Sparse MQA + DSA Indexer ----

    #[allow(clippy::too_many_arguments)]
    pub fn quant_kv_paged_fp8(
        &self,
        src_k: u64,
        src_v: u64,
        src_stride: i32,
        kv: &PagedKvPtrs,
        rows: i32,
        kv_dim: i32,
        dst_row_offset: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.quant_kv_paged_fp8_ctrl(src_k, src_v, src_stride, kv, rows, kv_dim, dst_row_offset, 0, false, st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quant_kv_paged_fp8_ctrl(
        &self,
        mut src_k: u64,
        mut src_v: u64,
        mut src_stride: i32,
        kv: &PagedKvPtrs,
        mut rows: i32,
        mut kv_dim: i32,
        mut dst_row_offset: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if rows <= 0 {
            return Ok(());
        }
        let ng = ((kv_dim + 127) / 128) as u32;
        let mut kq = kv.k_q_pages;
        let mut ks = kv.k_s_pages;
        let mut vq = kv.v_q_pages;
        let mut vs = kv.v_s_pages;
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut src_k),
            arg(&mut src_v),
            arg(&mut src_stride),
            arg(&mut kq),
            arg(&mut ks),
            arg(&mut vq),
            arg(&mut vs),
            arg(&mut rows),
            arg(&mut kv_dim),
            arg(&mut dst_row_offset),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        unsafe {
            launch(
                self.k_quant_kv_paged_fp8,
                (rows as u32, 2 * ng, 1),
                (128, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_prep_kv_idx_paged_fp8(
        &self,
        d_ak: u64,
        d_av: u64,
        attn_stride: i32,
        kv: &PagedKvPtrs,
        kv_dim: i32,
        d_raw_idxk: u64,
        idxk_norm_w: u64,
        idxk_norm_b: u64,
        idx_eps: f32,
        ikq_pages: u64,
        iks_pages: u64,
        d_idx_q: u64,
        dsa_heads: i32,
        dsa_hdim: i32,
        t: i32,
        start_pos: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.attn_prep_kv_idx_paged_fp8_ctrl(
            d_ak, d_av, attn_stride, kv, kv_dim, d_raw_idxk, idxk_norm_w, idxk_norm_b,
            idx_eps, ikq_pages, iks_pages, d_idx_q, dsa_heads, dsa_hdim, t, start_pos,
            0, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_prep_kv_idx_paged_fp8_ctrl(
        &self,
        mut d_ak: u64,
        mut d_av: u64,
        mut attn_stride: i32,
        kv: &PagedKvPtrs,
        mut kv_dim: i32,
        mut d_raw_idxk: u64,
        mut idxk_norm_w: u64,
        mut idxk_norm_b: u64,
        mut idx_eps: f32,
        mut ikq_pages: u64,
        mut iks_pages: u64,
        mut d_idx_q: u64,
        mut dsa_heads: i32,
        mut dsa_hdim: i32,
        mut t: i32,
        mut start_pos: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        assert!(dsa_hdim > 0 && dsa_hdim <= 256, "attn_prep_kv_idx_paged_fp8 requires dsa_hdim <= 256");
        let kv_ng = (kv_dim + 127) / 128;
        let idx_ng = (dsa_hdim + 127) / 128;
        let gy = if d_idx_q == 0 {
            (2 * kv_ng + 1) as u32
        } else {
            (2 * kv_ng + 1 + dsa_heads * idx_ng) as u32
        };
        let mut kq = kv.k_q_pages;
        let mut ks = kv.k_s_pages;
        let mut vq = kv.v_q_pages;
        let mut vs = kv.v_s_pages;
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut d_ak),
            arg(&mut d_av),
            arg(&mut attn_stride),
            arg(&mut kq),
            arg(&mut ks),
            arg(&mut vq),
            arg(&mut vs),
            arg(&mut kv_dim),
            arg(&mut d_raw_idxk),
            arg(&mut idxk_norm_w),
            arg(&mut idxk_norm_b),
            arg(&mut idx_eps),
            arg(&mut ikq_pages),
            arg(&mut iks_pages),
            arg(&mut d_idx_q),
            arg(&mut dsa_heads),
            arg(&mut dsa_hdim),
            arg(&mut t),
            arg(&mut start_pos),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        unsafe {
            launch(
                self.k_attn_prep_kv_idx_paged_fp8,
                (t as u32, gy, 1),
                (128, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_kv_paged_f32(
        &self,
        src_k: u64,
        src_v: u64,
        src_stride: i32,
        kv: &PagedKvF32Ptrs,
        rows: i32,
        kv_dim: i32,
        dst_row_offset: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.copy_kv_paged_f32_ctrl(src_k, src_v, src_stride, kv, rows, kv_dim, dst_row_offset, 0, false, st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_kv_paged_f32_ctrl(
        &self,
        mut src_k: u64,
        mut src_v: u64,
        mut src_stride: i32,
        kv: &PagedKvF32Ptrs,
        mut rows: i32,
        mut kv_dim: i32,
        mut dst_row_offset: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if rows <= 0 || kv_dim <= 0 {
            return Ok(());
        }
        let gx = ((kv_dim + 255) / 256) as u32;
        let mut kp = kv.k_pages;
        let mut vp = kv.v_pages;
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut src_k),
            arg(&mut src_v),
            arg(&mut src_stride),
            arg(&mut kp),
            arg(&mut vp),
            arg(&mut rows),
            arg(&mut kv_dim),
            arg(&mut dst_row_offset),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        unsafe {
            launch(
                self.k_copy_kv_paged_f32,
                (gx, rows as u32, 1),
                (256, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    pub fn qdq_fp8_128_inplace(
        &self,
        mut data: u64,
        mut rows: i32,
        mut dim: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if rows <= 0 || dim <= 0 {
            return Ok(());
        }
        let ng = ((dim + 127) / 128) as u32;
        let mut args = [arg(&mut data), arg(&mut rows), arg(&mut dim)];
        unsafe {
            launch(
                self.k_qdq_fp8_128_inplace,
                (rows as u32, ng, 1),
                (128, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    pub fn quant_idxk_paged_fp8(
        &self,
        src: u64,
        dst_q_pages: u64,
        dst_s_pages: u64,
        rows: i32,
        dim: i32,
        dst_row_offset: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.quant_idxk_paged_fp8_ctrl(src, dst_q_pages, dst_s_pages, rows, dim, dst_row_offset, 0, false, st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quant_idxk_paged_fp8_ctrl(
        &self,
        mut src: u64,
        mut dst_q_pages: u64,
        mut dst_s_pages: u64,
        mut rows: i32,
        mut dim: i32,
        mut dst_row_offset: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if rows <= 0 || dim <= 0 {
            return Ok(());
        }
        let ng = ((dim + 127) / 128) as u32;
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut src),
            arg(&mut dst_q_pages),
            arg(&mut dst_s_pages),
            arg(&mut rows),
            arg(&mut dim),
            arg(&mut dst_row_offset),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        unsafe {
            launch(
                self.k_quant_idxk_paged_fp8,
                (rows as u32, ng, 1),
                (128, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    pub fn copy_idxk_paged_f32(
        &self,
        src: u64,
        dst_pages: u64,
        rows: i32,
        dim: i32,
        dst_row_offset: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.copy_idxk_paged_f32_ctrl(src, dst_pages, rows, dim, dst_row_offset, 0, false, st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_idxk_paged_f32_ctrl(
        &self,
        mut src: u64,
        mut dst_pages: u64,
        mut rows: i32,
        mut dim: i32,
        mut dst_row_offset: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if rows <= 0 || dim <= 0 {
            return Ok(());
        }
        let gx = ((dim + 255) / 256) as u32;
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut src),
            arg(&mut dst_pages),
            arg(&mut rows),
            arg(&mut dim),
            arg(&mut dst_row_offset),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        unsafe {
            launch(
                self.k_copy_idxk_paged_f32,
                (gx, rows as u32, 1),
                (256, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_scores_paged_fp8(
        &self,
        q_idx: u64,
        w_idx: u64,
        k_idx_q_pages: u64,
        k_idx_s_pages: u64,
        scores: u64,
        t: i32,
        s_total: i32,
        start_pos: i32,
        h_idx: i32,
        d_idx: i32,
        w_scale: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.dsa_idx_scores_paged_fp8_ctrl(
            q_idx, w_idx, k_idx_q_pages, k_idx_s_pages, scores, t, s_total, start_pos,
            h_idx, d_idx, w_scale, 0, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_scores_paged_fp8_ctrl(
        &self,
        mut q_idx: u64,
        mut w_idx: u64,
        mut k_idx_q_pages: u64,
        mut k_idx_s_pages: u64,
        mut scores: u64,
        mut t: i32,
        mut max_s_bucket: i32,
        mut start_pos: i32,
        mut h_idx: i32,
        mut d_idx: i32,
        mut w_scale: f32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || max_s_bucket <= 0 {
            return Ok(());
        }
        let gx = ((max_s_bucket + 7) / 8) as u32;
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut q_idx),
            arg(&mut w_idx),
            arg(&mut k_idx_q_pages),
            arg(&mut k_idx_s_pages),
            arg(&mut scores),
            arg(&mut t),
            arg(&mut max_s_bucket),
            arg(&mut start_pos),
            arg(&mut h_idx),
            arg(&mut d_idx),
            arg(&mut w_scale),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        unsafe {
            launch(
                self.k_dsa_idx_scores_paged_fp8,
                (gx, t as u32, 1),
                (256, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_scores_paged_f32(
        &self,
        q_idx: u64,
        w_idx: u64,
        k_idx_pages: u64,
        scores: u64,
        t: i32,
        s_total: i32,
        start_pos: i32,
        h_idx: i32,
        d_idx: i32,
        w_scale: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.dsa_idx_scores_paged_f32_ctrl(
            q_idx, w_idx, k_idx_pages, scores, t, s_total, start_pos, h_idx, d_idx, w_scale,
            0, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_scores_paged_f32_ctrl(
        &self,
        mut q_idx: u64,
        mut w_idx: u64,
        mut k_idx_pages: u64,
        mut scores: u64,
        mut t: i32,
        mut max_s_bucket: i32,
        mut start_pos: i32,
        mut h_idx: i32,
        mut d_idx: i32,
        mut w_scale: f32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || max_s_bucket <= 0 {
            return Ok(());
        }
        let gx = ((max_s_bucket + 7) / 8) as u32;
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut q_idx),
            arg(&mut w_idx),
            arg(&mut k_idx_pages),
            arg(&mut scores),
            arg(&mut t),
            arg(&mut max_s_bucket),
            arg(&mut start_pos),
            arg(&mut h_idx),
            arg(&mut d_idx),
            arg(&mut w_scale),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        unsafe {
            launch(
                self.k_dsa_idx_scores_paged_f32,
                (gx, t as u32, 1),
                (256, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_scores_paged_fp8_tree(
        &self,
        q_idx: u64,
        w_idx: u64,
        k_idx_q_pages: u64,
        k_idx_s_pages: u64,
        scores: u64,
        t: i32,
        s_total: i32,
        start_pos: i32,
        h_idx: i32,
        d_idx: i32,
        w_scale: f32,
        tree_anc_mask: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        assert!(t <= 8, "dsa_idx_scores_paged_fp8_tree requires t <= 8");
        let (a0, a1) = unpack_anc_u8_to_u16_u64x2(tree_anc_mask);
        self.dsa_idx_scores_paged_fp8_tree_t16(
            q_idx, w_idx, k_idx_q_pages, k_idx_s_pages, scores, t, s_total, start_pos,
            h_idx, d_idx, w_scale, [a0, a1, 0, 0], 0, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_scores_paged_fp8_tree_t16(
        &self,
        mut q_idx: u64,
        mut w_idx: u64,
        mut k_idx_q_pages: u64,
        mut k_idx_s_pages: u64,
        mut scores: u64,
        mut t: i32,
        mut max_s_bucket: i32,
        mut start_pos: i32,
        mut h_idx: i32,
        mut d_idx: i32,
        mut w_scale: f32,
        anc: [u64; 4],
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || max_s_bucket <= 0 {
            return Ok(());
        }
        assert!(t <= 16, "dsa_idx_scores_paged_fp8_tree_t16 requires t <= 16");
        let gx = ((max_s_bucket + 7) / 8) as u32;
        let (mut a0, mut a1, mut a2, mut a3) = (anc[0], anc[1], anc[2], anc[3]);
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut q_idx), arg(&mut w_idx), arg(&mut k_idx_q_pages), arg(&mut k_idx_s_pages), arg(&mut scores),
            arg(&mut t), arg(&mut max_s_bucket), arg(&mut start_pos), arg(&mut h_idx), arg(&mut d_idx),
            arg(&mut w_scale), arg(&mut a0), arg(&mut a1), arg(&mut a2), arg(&mut a3),
            arg(&mut d_ctrl), arg(&mut mtp_i),
        ];
        unsafe { launch(self.k_dsa_idx_scores_paged_fp8_tree, (gx, t as u32, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_scores_paged_f32_tree(
        &self,
        q_idx: u64,
        w_idx: u64,
        k_idx_pages: u64,
        scores: u64,
        t: i32,
        s_total: i32,
        start_pos: i32,
        h_idx: i32,
        d_idx: i32,
        w_scale: f32,
        tree_anc_mask: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        assert!(t <= 8, "dsa_idx_scores_paged_f32_tree requires t <= 8");
        let (a0, a1) = unpack_anc_u8_to_u16_u64x2(tree_anc_mask);
        self.dsa_idx_scores_paged_f32_tree_t16(
            q_idx, w_idx, k_idx_pages, scores, t, s_total, start_pos, h_idx, d_idx, w_scale,
            [a0, a1, 0, 0], 0, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_scores_paged_f32_tree_t16(
        &self,
        mut q_idx: u64,
        mut w_idx: u64,
        mut k_idx_pages: u64,
        mut scores: u64,
        mut t: i32,
        mut max_s_bucket: i32,
        mut start_pos: i32,
        mut h_idx: i32,
        mut d_idx: i32,
        mut w_scale: f32,
        anc: [u64; 4],
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || max_s_bucket <= 0 {
            return Ok(());
        }
        assert!(t <= 16, "dsa_idx_scores_paged_f32_tree_t16 requires t <= 16");
        let gx = ((max_s_bucket + 7) / 8) as u32;
        let (mut a0, mut a1, mut a2, mut a3) = (anc[0], anc[1], anc[2], anc[3]);
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut q_idx), arg(&mut w_idx), arg(&mut k_idx_pages), arg(&mut scores),
            arg(&mut t), arg(&mut max_s_bucket), arg(&mut start_pos), arg(&mut h_idx), arg(&mut d_idx),
            arg(&mut w_scale), arg(&mut a0), arg(&mut a1), arg(&mut a2), arg(&mut a3),
            arg(&mut d_ctrl), arg(&mut mtp_i),
        ];
        unsafe { launch(self.k_dsa_idx_scores_paged_f32_tree, (gx, t as u32, 1), (256, 1, 1), 0, st, &mut args) }
    }

    pub fn dsa_topk_select(
        &self,
        scores: u64,
        topk_idx: u64,
        t: i32,
        s_total: i32,
        start_pos: i32,
        topk: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || start_pos + t <= topk {
            return Ok(());
        }
        self.dsa_topk_select_ctrl(scores, topk_idx, t, s_total, start_pos, topk, 0, false, st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_topk_select_ctrl(
        &self,
        mut scores: u64,
        mut topk_idx: u64,
        mut t: i32,
        mut max_s_bucket: i32,
        mut start_pos: i32,
        mut topk: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut scores),
            arg(&mut topk_idx),
            arg(&mut t),
            arg(&mut max_s_bucket),
            arg(&mut start_pos),
            arg(&mut topk),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        unsafe { launch(self.k_dsa_topk_select, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mqa_attn_paged_fp8(
        &self,
        q: u64,
        kv: &PagedKvPtrs,
        topk_idx: u64,
        out: u64,
        partial_buf: u64,
        t: i32,
        start_pos: i32,
        n_heads: i32,
        head_dim: i32,
        q_stride: i32,
        topk: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.sparse_mqa_attn_paged_fp8_ctrl(
            q, kv, topk_idx, out, partial_buf, t, start_pos, n_heads, head_dim, q_stride, topk,
            0, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mqa_attn_paged_fp8_ctrl(
        &self,
        mut q: u64,
        kv: &PagedKvPtrs,
        mut topk_idx: u64,
        mut out: u64,
        mut partial_buf: u64,
        mut t: i32,
        mut start_pos: i32,
        mut n_heads: i32,
        mut head_dim: i32,
        mut q_stride: i32,
        mut topk: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || n_heads <= 0 {
            return Ok(());
        }
        assert!(head_dim <= 256, "head_dim > 256 unsupported");
        let fixed_cap: i32 = if t == 1 { 32 } else { 16 };
        let mut n_splits = if d_ctrl != 0 {
            fixed_cap
        } else {
            let max_attend = (start_pos + t).min(topk);
            if max_attend <= 64 || partial_buf == 0 {
                1
            } else {
                ((max_attend + 63) / 64).min(fixed_cap).max(1)
            }
        };

        let mut kq = kv.k_q_pages;
        let mut ks = kv.k_s_pages;
        let mut vq = kv.v_q_pages;
        let mut vs = kv.v_s_pages;
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let gz = ((n_heads + 7) / 8) as u32;
        let mut args = [
            arg(&mut q),
            arg(&mut kq),
            arg(&mut ks),
            arg(&mut vq),
            arg(&mut vs),
            arg(&mut topk_idx),
            arg(&mut out),
            arg(&mut partial_buf),
            arg(&mut t),
            arg(&mut start_pos),
            arg(&mut n_heads),
            arg(&mut head_dim),
            arg(&mut q_stride),
            arg(&mut topk),
            arg(&mut n_splits),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        unsafe {
            launch(
                self.k_sparse_mqa_attn_paged_fp8,
                (n_splits as u32, t as u32, gz),
                (256, 1, 1),
                0,
                st,
                &mut args,
            )?;
        }
        if d_ctrl != 0 || n_splits > 1 {
            let mut max_grid = n_splits;
            let mut rargs = [
                arg(&mut partial_buf),
                arg(&mut out),
                arg(&mut t),
                arg(&mut n_heads),
                arg(&mut head_dim),
                arg(&mut n_splits),
                arg(&mut topk),
                arg(&mut d_ctrl),
                arg(&mut mtp_i),
                arg(&mut max_grid),
            ];
            unsafe {
                launch(
                    self.k_mqa_reduce_splits,
                    (n_heads as u32, t as u32, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &mut rargs,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mqa_attn_paged_f32(
        &self,
        q: u64,
        kv: &PagedKvF32Ptrs,
        topk_idx: u64,
        out: u64,
        partial_buf: u64,
        t: i32,
        start_pos: i32,
        n_heads: i32,
        head_dim: i32,
        q_stride: i32,
        topk: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.sparse_mqa_attn_paged_f32_ctrl(
            q, kv, topk_idx, out, partial_buf, t, start_pos, n_heads, head_dim, q_stride, topk,
            0, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mqa_attn_paged_f32_ctrl(
        &self,
        mut q: u64,
        kv: &PagedKvF32Ptrs,
        mut topk_idx: u64,
        mut out: u64,
        mut partial_buf: u64,
        mut t: i32,
        mut start_pos: i32,
        mut n_heads: i32,
        mut head_dim: i32,
        mut q_stride: i32,
        mut topk: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || n_heads <= 0 {
            return Ok(());
        }
        assert!(head_dim <= 256, "head_dim > 256 unsupported");
        let fixed_cap: i32 = if t == 1 { 32 } else { 16 };
        let mut n_splits = if d_ctrl != 0 {
            fixed_cap
        } else {
            let max_attend = (start_pos + t).min(topk);
            if max_attend <= 64 || partial_buf == 0 {
                1
            } else {
                ((max_attend + 63) / 64).min(fixed_cap).max(1)
            }
        };

        let mut kp = kv.k_pages;
        let mut vp = kv.v_pages;
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let gz = ((n_heads + 7) / 8) as u32;
        let mut args = [
            arg(&mut q),
            arg(&mut kp),
            arg(&mut vp),
            arg(&mut topk_idx),
            arg(&mut out),
            arg(&mut partial_buf),
            arg(&mut t),
            arg(&mut start_pos),
            arg(&mut n_heads),
            arg(&mut head_dim),
            arg(&mut q_stride),
            arg(&mut topk),
            arg(&mut n_splits),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        unsafe {
            launch(
                self.k_sparse_mqa_attn_paged_f32,
                (n_splits as u32, t as u32, gz),
                (256, 1, 1),
                0,
                st,
                &mut args,
            )?;
        }
        if d_ctrl != 0 || n_splits > 1 {
            let mut max_grid = n_splits;
            let mut rargs = [
                arg(&mut partial_buf),
                arg(&mut out),
                arg(&mut t),
                arg(&mut n_heads),
                arg(&mut head_dim),
                arg(&mut n_splits),
                arg(&mut topk),
                arg(&mut d_ctrl),
                arg(&mut mtp_i),
                arg(&mut max_grid),
            ];
            unsafe {
                launch(
                    self.k_mqa_reduce_splits,
                    (n_heads as u32, t as u32, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &mut rargs,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mqa_attn_paged_fp8_tree(
        &self,
        q: u64,
        kv: &PagedKvPtrs,
        topk_idx: u64,
        out: u64,
        partial_buf: u64,
        t: i32,
        start_pos: i32,
        n_heads: i32,
        head_dim: i32,
        q_stride: i32,
        topk: i32,
        tree_anc_mask: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        assert!(t <= 8, "sparse_mqa_attn_paged_fp8_tree requires t <= 8");
        let (a0, a1) = unpack_anc_u8_to_u16_u64x2(tree_anc_mask);
        self.sparse_mqa_attn_paged_fp8_tree_t16(
            q, kv, topk_idx, out, partial_buf, t, start_pos, n_heads, head_dim, q_stride, topk,
            [a0, a1, 0, 0], 0, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mqa_attn_paged_fp8_tree_t16(
        &self,
        mut q: u64,
        kv: &PagedKvPtrs,
        mut topk_idx: u64,
        mut out: u64,
        mut partial_buf: u64,
        mut t: i32,
        mut start_pos: i32,
        mut n_heads: i32,
        mut head_dim: i32,
        mut q_stride: i32,
        mut topk: i32,
        anc: [u64; 4],
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || n_heads <= 0 {
            return Ok(());
        }
        assert!(t <= 16 && head_dim <= 256, "sparse_mqa_attn_paged_fp8_tree_t16 requires t <= 16 && head_dim <= 256");
        let fixed_cap: i32 = if t == 1 { 32 } else { 16 };
        let mut n_splits = if d_ctrl != 0 {
            fixed_cap
        } else {
            let max_attend = (start_pos + t).min(topk);
            if max_attend <= 64 || partial_buf == 0 {
                1
            } else {
                ((max_attend + 63) / 64).min(fixed_cap).max(1)
            }
        };
        let (mut kq, mut ks, mut vq, mut vs) = (kv.k_q_pages, kv.k_s_pages, kv.v_q_pages, kv.v_s_pages);
        let (mut a0, mut a1, mut a2, mut a3) = (anc[0], anc[1], anc[2], anc[3]);
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let gz = ((n_heads + 7) / 8) as u32;
        let mut args = [
            arg(&mut q), arg(&mut kq), arg(&mut ks), arg(&mut vq), arg(&mut vs),
            arg(&mut topk_idx), arg(&mut out), arg(&mut partial_buf),
            arg(&mut t), arg(&mut start_pos), arg(&mut n_heads), arg(&mut head_dim),
            arg(&mut q_stride), arg(&mut topk), arg(&mut n_splits),
            arg(&mut a0), arg(&mut a1), arg(&mut a2), arg(&mut a3),
            arg(&mut d_ctrl), arg(&mut mtp_i),
        ];
        unsafe { launch(self.k_sparse_mqa_attn_paged_fp8_tree, (n_splits as u32, t as u32, gz), (256, 1, 1), 0, st, &mut args)? };
        if d_ctrl != 0 || n_splits > 1 {
            self.sparse_mqa_reduce_ctrl(
                partial_buf, out, t, n_heads, head_dim, n_splits, topk, d_ctrl, use_mtp_pos, n_splits, st,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mqa_reduce_ctrl(
        &self,
        mut partial_buf: u64,
        mut out: u64,
        mut t: i32,
        mut n_heads: i32,
        mut head_dim: i32,
        mut n_splits: i32,
        mut topk: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        mut max_splits_grid: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut rargs = [
            arg(&mut partial_buf),
            arg(&mut out),
            arg(&mut t),
            arg(&mut n_heads),
            arg(&mut head_dim),
            arg(&mut n_splits),
            arg(&mut topk),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
            arg(&mut max_splits_grid),
        ];
        unsafe {
            launch(
                self.k_mqa_reduce_splits,
                (n_heads as u32, t as u32, 1),
                (256, 1, 1),
                0,
                st,
                &mut rargs,
            )
        }
    }

    /// Shared-KV Wave32 F32 Dense Tree MQA (`head_dim == 256, n_heads == 16, t in 1..=16, start_pos + t <= topk`, `d_ctrl` compatible).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_mqa_paged_fp8_tree_t16(
        &self,
        mut q: u64,
        kv: &PagedKvPtrs,
        mut out: u64,
        mut partial_buf: u64,
        mut t: i32,
        mut start_pos: i32,
        n_heads: i32,
        head_dim: i32,
        mut q_stride: i32,
        mut topk: i32,
        anc: [u64; 4],
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || n_heads <= 0 {
            return Ok(());
        }
        assert!(
            t <= 16 && n_heads == 16 && head_dim == 256,
            "flash_mqa_paged_fp8_tree_t16 requires t in 1..=16, n_heads == 16, head_dim == 256"
        );
        let fixed_cap: i32 = if t == 1 { 32 } else { 16 };
        let mut n_splits = if d_ctrl != 0 {
            fixed_cap
        } else {
            let max_attend = if topk > 0 { (start_pos + t).min(topk) } else { start_pos + t };
            if max_attend <= 64 || partial_buf == 0 {
                1
            } else {
                ((max_attend + 63) / 64).min(fixed_cap).max(1)
            }
        };
        let (mut kq, mut ks, mut vq, mut vs) = (kv.k_q_pages, kv.k_s_pages, kv.v_q_pages, kv.v_s_pages);
        let (mut a0, mut a1, mut a2, mut a3) = (anc[0], anc[1], anc[2], anc[3]);
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let mut args = [
            arg(&mut q),
            arg(&mut kq),
            arg(&mut ks),
            arg(&mut vq),
            arg(&mut vs),
            arg(&mut out),
            arg(&mut partial_buf),
            arg(&mut t),
            arg(&mut start_pos),
            arg(&mut q_stride),
            arg(&mut topk),
            arg(&mut n_splits),
            arg(&mut a0),
            arg(&mut a1),
            arg(&mut a2),
            arg(&mut a3),
            arg(&mut d_ctrl),
            arg(&mut mtp_i),
        ];
        let k_mqa = if t <= 8 {
            self.k_flash_mqa_paged_fp8_tree_t8
        } else {
            self.k_flash_mqa_paged_fp8_tree_t16
        };
        unsafe {
            launch(
                k_mqa,
                (n_splits as u32, 4, 1),
                (256, 1, 1),
                0,
                st,
                &mut args,
            )?;
        }
        if d_ctrl != 0 || n_splits > 1 {
            self.sparse_mqa_reduce_ctrl(
                partial_buf, out, t, n_heads, head_dim, n_splits, topk, d_ctrl, use_mtp_pos, n_splits, st,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mqa_attn_paged_f32_tree(
        &self,
        q: u64,
        kv: &PagedKvF32Ptrs,
        topk_idx: u64,
        out: u64,
        partial_buf: u64,
        t: i32,
        start_pos: i32,
        n_heads: i32,
        head_dim: i32,
        q_stride: i32,
        topk: i32,
        tree_anc_mask: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        assert!(t <= 8, "sparse_mqa_attn_paged_f32_tree requires t <= 8");
        let (a0, a1) = unpack_anc_u8_to_u16_u64x2(tree_anc_mask);
        self.sparse_mqa_attn_paged_f32_tree_t16(
            q, kv, topk_idx, out, partial_buf, t, start_pos, n_heads, head_dim, q_stride, topk,
            [a0, a1, 0, 0], 0, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mqa_attn_paged_f32_tree_t16(
        &self,
        mut q: u64,
        kv: &PagedKvF32Ptrs,
        mut topk_idx: u64,
        mut out: u64,
        mut partial_buf: u64,
        mut t: i32,
        mut start_pos: i32,
        mut n_heads: i32,
        mut head_dim: i32,
        mut q_stride: i32,
        mut topk: i32,
        anc: [u64; 4],
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || n_heads <= 0 {
            return Ok(());
        }
        assert!(t <= 16 && head_dim <= 256, "sparse_mqa_attn_paged_f32_tree_t16 requires t <= 16 && head_dim <= 256");
        let fixed_cap: i32 = if t == 1 { 32 } else { 16 };
        let mut n_splits = if d_ctrl != 0 {
            fixed_cap
        } else {
            let max_attend = (start_pos + t).min(topk);
            if max_attend <= 64 || partial_buf == 0 {
                1
            } else {
                ((max_attend + 63) / 64).min(fixed_cap).max(1)
            }
        };
        let (mut kp, mut vp) = (kv.k_pages, kv.v_pages);
        let (mut a0, mut a1, mut a2, mut a3) = (anc[0], anc[1], anc[2], anc[3]);
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let gz = ((n_heads + 7) / 8) as u32;
        let mut args = [
            arg(&mut q), arg(&mut kp), arg(&mut vp),
            arg(&mut topk_idx), arg(&mut out), arg(&mut partial_buf),
            arg(&mut t), arg(&mut start_pos), arg(&mut n_heads), arg(&mut head_dim),
            arg(&mut q_stride), arg(&mut topk), arg(&mut n_splits),
            arg(&mut a0), arg(&mut a1), arg(&mut a2), arg(&mut a3),
            arg(&mut d_ctrl), arg(&mut mtp_i),
        ];
        unsafe { launch(self.k_sparse_mqa_attn_paged_f32_tree, (n_splits as u32, t as u32, gz), (256, 1, 1), 0, st, &mut args)? };
        if d_ctrl != 0 || n_splits > 1 {
            self.sparse_mqa_reduce_ctrl(
                partial_buf, out, t, n_heads, head_dim, n_splits, topk, d_ctrl, use_mtp_pos, n_splits, st,
            )?;
        }
        Ok(())
    }

    /// Compact up to `8` non-contiguous accepted tree rows at `base_pos + path_offsets[0..n_keep]` into contiguous `base_pos + [0..n_keep-1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn compact_paged_kv_rows_fp8(
        &self,
        kv: &PagedKvPtrs,
        idx_k_q_pages: u64,
        idx_k_s_pages: u64,
        base_pos: i32,
        path_offsets_packed: u64,
        n_keep: i32,
        kv_dim: i32,
        idx_k_dim: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        assert!(n_keep <= 8, "compact_paged_kv_rows_fp8 requires n_keep <= 8");
        self.compact_paged_kv_rows_fp8_t16(
            kv, idx_k_q_pages, idx_k_s_pages, base_pos, path_offsets_packed, 0, n_keep, kv_dim, idx_k_dim,
            0, false, st,
        )
    }

    /// Compact up to `16` accepted tree rows (or read `d_ctrl->n_keep` / `d_ctrl->compact_offs`).
    #[allow(clippy::too_many_arguments)]
    pub fn compact_paged_kv_rows_fp8_t16(
        &self,
        kv: &PagedKvPtrs,
        mut idx_k_q_pages: u64,
        mut idx_k_s_pages: u64,
        mut base_pos: i32,
        mut offs_lo: u64,
        mut offs_hi: u64,
        mut n_keep: i32,
        mut kv_dim: i32,
        mut idx_k_dim: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let max_d = kv_dim.max(idx_k_dim);
        if max_d <= 0 || (d_ctrl == 0 && n_keep <= 0) {
            return Ok(());
        }
        assert!(d_ctrl != 0 || n_keep <= 16, "compact_paged_kv_rows_fp8_t16 requires n_keep <= 16");
        let (mut kq, mut ks, mut vq, mut vs) = (kv.k_q_pages, kv.k_s_pages, kv.v_q_pages, kv.v_s_pages);
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let gx = ((max_d + 255) / 256) as u32;
        let mut args = [
            arg(&mut kq), arg(&mut ks), arg(&mut vq), arg(&mut vs),
            arg(&mut idx_k_q_pages), arg(&mut idx_k_s_pages),
            arg(&mut base_pos), arg(&mut offs_lo), arg(&mut offs_hi), arg(&mut n_keep),
            arg(&mut kv_dim), arg(&mut idx_k_dim),
            arg(&mut d_ctrl), arg(&mut mtp_i),
        ];
        unsafe { launch(self.k_compact_paged_kv_rows_fp8, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Batched all-layer FP8 paged KV compaction (`grid.z = descs.len()`).
    #[allow(clippy::too_many_arguments)]
    pub fn compact_paged_kv_all_layers_fp8_ctrl(
        &self,
        mut d_descs: u64,
        mut n_layers: i32,
        max_kv_or_idx_dim: i32,
        mut base_pos: i32,
        mut offs_lo: u64,
        mut offs_hi: u64,
        mut n_keep: i32,
        mut d_ctrl: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if n_layers <= 0 || max_kv_or_idx_dim <= 0 || (d_ctrl == 0 && n_keep <= 0) {
            return Ok(());
        }
        let gx = ((max_kv_or_idx_dim + 255) / 256) as u32;
        let mut args = [
            arg(&mut d_descs), arg(&mut n_layers),
            arg(&mut base_pos), arg(&mut offs_lo), arg(&mut offs_hi), arg(&mut n_keep),
            arg(&mut d_ctrl),
        ];
        unsafe { launch(self.k_compact_paged_kv_all_layers_fp8_ctrl, (gx, 1, n_layers as u32), (256, 1, 1), 0, st, &mut args) }
    }

    /// Batched all-layer GDP tree replay (2 launches: conv + scan, `grid.z = n_layers`).
    #[allow(clippy::too_many_arguments)]
    pub fn replay_gdp_all_layers_tree(
        &self,
        mut d_descs: u64,
        mut n_layers: i32,
        max_conv_blocks: u32,
        max_dv_blocks: u32,
        max_hv: u32,
        mut d_scratch_qkv: u64,
        mut scratch_layer_stride_elems: u64,
        mut d_ctrl: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if n_layers <= 0 || d_ctrl == 0 {
            return Ok(());
        }
        let mut cargs = [
            arg(&mut d_descs), arg(&mut n_layers),
            arg(&mut d_scratch_qkv), arg(&mut scratch_layer_stride_elems),
            arg(&mut d_ctrl),
        ];
        unsafe {
            launch(
                self.k_replay_gdp_conv_all_layers_tree,
                (max_conv_blocks, 1, n_layers as u32),
                (128, 1, 1),
                0,
                st,
                &mut cargs,
            )?;
        }
        let mut sargs = [
            arg(&mut d_descs), arg(&mut n_layers),
            arg(&mut d_scratch_qkv), arg(&mut scratch_layer_stride_elems),
            arg(&mut d_ctrl),
        ];
        unsafe {
            launch(
                self.k_replay_gdp_scan_all_layers_tree,
                (max_dv_blocks, max_hv, n_layers as u32),
                (128, 1, 1),
                0,
                st,
                &mut sargs,
            )
        }
    }

    /// Scratch bytes required by `gdp_recurrent_scan_gated_with_wy_scratch` (`C_TILE = 8`, `D_k = 128, D_v = 64, K_hh = 3`).
    pub const fn gdp_wy_scratch_bytes(h_v: usize) -> usize {
        8 * h_v * 12352 * 4
    }

    /// Direct 2-phase parallel Chunkwise WY scan (`D_k=128, D_v=64, K_hh=3`, tiled in `C_TILE=8` chunks of 16 tokens).
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_chunk_wy_2phase(
        &self,
        mut q: u64,
        mut k: u64,
        mut v: u64,
        mut decay_logit: u64,
        mut beta_logit: u64,
        mut dt_bias: u64,
        mut a_log: u64,
        mut state_s: u64,
        mut o_norm_out: u64,
        mut og: u64,
        mut norm_w: u64,
        mut d_wy_scratch: u64,
        wy_scratch_bytes: usize,
        mut t: i32,
        mut h_qk: i32,
        mut h_v: i32,
        mut logit_stride: i32,
        mut og_stride: i32,
        has_lb: bool,
        mut lb: f32,
        mut eps: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || h_v <= 0 {
            return Ok(());
        }
        let max_chunks = (wy_scratch_bytes / ((h_v as usize) * 12352 * 4)).min(8);
        assert!(max_chunks >= 1, "wy_scratch_bytes too small for even 1 chunk");
        let total_chunks = (t + 15) / 16;
        let mut has_lb_i: i32 = if has_lb { 1 } else { 0 };
        let mut chunk_off = 0i32;
        while chunk_off < total_chunks {
            let mut nc = (total_chunks - chunk_off).min(max_chunks as i32);
            let mut p1_args = [
                arg(&mut q), arg(&mut k), arg(&mut v),
                arg(&mut decay_logit), arg(&mut beta_logit),
                arg(&mut dt_bias), arg(&mut a_log),
                arg(&mut d_wy_scratch),
                arg(&mut t), arg(&mut chunk_off), arg(&mut nc),
                arg(&mut h_qk), arg(&mut h_v), arg(&mut logit_stride),
                arg(&mut has_lb_i), arg(&mut lb),
            ];
            unsafe {
                launch(
                    self.k_gdp_chunk_wy_p1_dk128_dv64_k3,
                    (nc as u32, h_v as u32, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &mut p1_args,
                )?;
            }
            let mut p2_args = [
                arg(&mut k), arg(&mut state_s), arg(&mut o_norm_out),
                arg(&mut og), arg(&mut norm_w), arg(&mut d_wy_scratch),
                arg(&mut t), arg(&mut chunk_off), arg(&mut nc),
                arg(&mut h_qk), arg(&mut h_v), arg(&mut og_stride), arg(&mut eps),
            ];
            unsafe {
                launch(
                    self.k_gdp_chunk_wy_p2_dk128_dv64_k3,
                    (1, h_v as u32, 1),
                    (512, 1, 1),
                    0,
                    st,
                    &mut p2_args,
                )?;
            }
            chunk_off += nc;
        }
        Ok(())
    }

    /// Direct single-CTA/head fused `D_v=64` tree scan (`d_k==128, d_v==64, k_hh==3, t<=16`).
    /// Kept separate because `gdp_recurrent_scan_tree_gated` (`grid=(16, H_v)`, 0 barriers) measured faster on `H_v=24`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_gated_tree_dv64_w16(
        &self,
        mut q: u64, mut k: u64, mut v: u64,
        mut decay_logit: u64, mut beta_logit: u64, mut dt_bias: u64, mut a_log: u64,
        mut state_s: u64, mut o_norm_out: u64, mut d_branch_s_scratch: u64,
        mut og: u64, mut norm_w: u64,
        mut t: i32, mut h_qk: i32, mut h_v: i32,
        mut logit_stride: i32, mut og_stride: i32, has_lb: bool, mut lb: f32, mut eps: f32,
        mut ck_s: u64, ck_slot_stride: usize, mut ck_slots: i32,
        mut tree_parent_lo: u64, mut tree_parent_hi: u64, mut d_ctrl: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut has_lb_i: i32 = if has_lb { 1 } else { 0 };
        let mut stride_u64 = ck_slot_stride as u64;
        let mut args = [
            arg(&mut q), arg(&mut k), arg(&mut v),
            arg(&mut decay_logit), arg(&mut beta_logit),
            arg(&mut dt_bias), arg(&mut a_log),
            arg(&mut state_s), arg(&mut o_norm_out), arg(&mut d_branch_s_scratch),
            arg(&mut og), arg(&mut norm_w),
            arg(&mut t), arg(&mut h_qk), arg(&mut h_v),
            arg(&mut logit_stride), arg(&mut og_stride),
            arg(&mut has_lb_i), arg(&mut lb), arg(&mut eps),
            arg(&mut ck_s), arg(&mut stride_u64), arg(&mut ck_slots),
            arg(&mut tree_parent_lo), arg(&mut tree_parent_hi), arg(&mut d_ctrl),
        ];
        unsafe {
            launch(self.k_gdp_recurrent_scan_gated_tree_dk128_dv64_k3_w16, (1, h_v as u32, 1), (512, 1, 1), 0, st, &mut args)
        }
    }

    /// Prefill GDP gated scan using 2-phase Chunkwise WY when beneficial and scratch fits, else `gdp_recurrent_scan_gated`.
    /// Note: on RX 9070 XT (`D_k=128, D_v=64, H_v=24`), `rw1_f4 + rmsnorm_gated_inplace` measured 3.2x-3.6x faster
    /// than 2-phase WY at `T=64..512`, so this wrapper always dispatches to `gdp_recurrent_scan_gated`.
    /// Use `gdp_recurrent_scan_chunk_wy_2phase` directly for testing/benchmarking.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_scan_gated_with_wy_scratch(
        &self,
        q: u64,
        k: u64,
        v: u64,
        decay_logit: u64,
        beta_logit: u64,
        dt_bias: u64,
        a_log: u64,
        state_s: u64,
        o_norm_out: u64,
        d_o_scratch_or_zero: u64,
        og: u64,
        norm_w: u64,
        _d_wy_scratch: u64,
        _wy_scratch_bytes: usize,
        t: i32,
        h_qk: i32,
        h_v: i32,
        k_hh: i32,
        d_k: i32,
        d_v: i32,
        logit_stride: i32,
        og_stride: i32,
        has_lb: bool,
        lb: f32,
        eps: f32,
        ck_s: u64,
        ck_slot_stride: usize,
        ck_slots: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.gdp_recurrent_scan_gated(
            q, k, v, decay_logit, beta_logit, dt_bias, a_log, state_s, o_norm_out,
            d_o_scratch_or_zero, og, norm_w,
            t, h_qk, h_v, k_hh, d_k, d_v, logit_stride, og_stride,
            has_lb, lb, eps, ck_s, ck_slot_stride, ck_slots, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compact_paged_kv_rows_f32(
        &self,
        kv: &PagedKvF32Ptrs,
        idx_k_pages: u64,
        base_pos: i32,
        path_offsets_packed: u64,
        n_keep: i32,
        kv_dim: i32,
        idx_k_dim: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        assert!(n_keep <= 8, "compact_paged_kv_rows_f32 requires n_keep <= 8");
        self.compact_paged_kv_rows_f32_t16(
            kv, idx_k_pages, base_pos, path_offsets_packed, 0, n_keep, kv_dim, idx_k_dim,
            0, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compact_paged_kv_rows_f32_t16(
        &self,
        kv: &PagedKvF32Ptrs,
        mut idx_k_pages: u64,
        mut base_pos: i32,
        mut offs_lo: u64,
        mut offs_hi: u64,
        mut n_keep: i32,
        mut kv_dim: i32,
        mut idx_k_dim: i32,
        mut d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let max_d = kv_dim.max(idx_k_dim);
        if max_d <= 0 || (d_ctrl == 0 && n_keep <= 0) {
            return Ok(());
        }
        assert!(d_ctrl != 0 || n_keep <= 16, "compact_paged_kv_rows_f32_t16 requires n_keep <= 16");
        let (mut kp, mut vp) = (kv.k_pages, kv.v_pages);
        let mut mtp_i: i32 = if use_mtp_pos { 1 } else { 0 };
        let gx = ((max_d + 255) / 256) as u32;
        let mut args = [
            arg(&mut kp), arg(&mut vp), arg(&mut idx_k_pages),
            arg(&mut base_pos), arg(&mut offs_lo), arg(&mut offs_hi), arg(&mut n_keep),
            arg(&mut kv_dim), arg(&mut idx_k_dim),
            arg(&mut d_ctrl), arg(&mut mtp_i),
        ];
        unsafe { launch(self.k_compact_paged_kv_rows_f32, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Unified paged KV row compaction helper dispatching FP8 or F32 caches (`<= 8` legacy).
    #[allow(clippy::too_many_arguments)]
    pub fn compact_paged_kv_rows(
        &self,
        kv_fp8: Option<&PagedKvPtrs>,
        idx_k_q_pages: u64,
        idx_k_s_pages: u64,
        kv_f32: Option<&PagedKvF32Ptrs>,
        idx_k_pages: u64,
        base_pos: i32,
        path_offsets_packed: u64,
        n_keep: i32,
        kv_dim: i32,
        idx_k_dim: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if let Some(kv) = kv_fp8 {
            return self.compact_paged_kv_rows_fp8(kv, idx_k_q_pages, idx_k_s_pages, base_pos, path_offsets_packed, n_keep, kv_dim, idx_k_dim, st);
        }
        if let Some(kv) = kv_f32 {
            return self.compact_paged_kv_rows_f32(kv, idx_k_pages, base_pos, path_offsets_packed, n_keep, kv_dim, idx_k_dim, st);
        }
        Ok(())
    }

    /// Unified paged KV row compaction (`<= 16` nodes or `d_ctrl` driven).
    #[allow(clippy::too_many_arguments)]
    pub fn compact_paged_kv_rows_ctrl(
        &self,
        kv_fp8: Option<&PagedKvPtrs>,
        idx_k_q_pages: u64,
        idx_k_s_pages: u64,
        kv_f32: Option<&PagedKvF32Ptrs>,
        idx_k_pages: u64,
        base_pos: i32,
        offs_lo: u64,
        offs_hi: u64,
        n_keep: i32,
        kv_dim: i32,
        idx_k_dim: i32,
        d_ctrl: u64,
        use_mtp_pos: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if let Some(kv) = kv_fp8 {
            return self.compact_paged_kv_rows_fp8_t16(
                kv, idx_k_q_pages, idx_k_s_pages, base_pos, offs_lo, offs_hi, n_keep,
                kv_dim, idx_k_dim, d_ctrl, use_mtp_pos, st,
            );
        }
        if let Some(kv) = kv_f32 {
            return self.compact_paged_kv_rows_f32_t16(
                kv, idx_k_pages, base_pos, offs_lo, offs_hi, n_keep,
                kv_dim, idx_k_dim, d_ctrl, use_mtp_pos, st,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_mqa_paged_dispatch(
        &self,
        is_fp8: bool,
        q: u64,
        kv_fp8: Option<&PagedKvPtrs>,
        kv_f32: Option<&PagedKvF32Ptrs>,
        topk_idx: u64,
        out: u64,
        partial_buf: u64,
        t: i32,
        start_pos: i32,
        n_heads: i32,
        head_dim: i32,
        q_stride: i32,
        topk: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || n_heads <= 0 {
            return Ok(());
        }
        let fallback = |q_p: u64, idx_p: u64, out_p: u64, sub_t: i32, sub_start: i32| -> Result<(), HipError> {
            if is_fp8 {
                self.sparse_mqa_attn_paged_fp8(
                    q_p, kv_fp8.unwrap(), idx_p, out_p, partial_buf,
                    sub_t, sub_start, n_heads, head_dim, q_stride, topk, st,
                )
            } else {
                self.sparse_mqa_attn_paged_f32(
                    q_p, kv_f32.unwrap(), idx_p, out_p, partial_buf,
                    sub_t, sub_start, n_heads, head_dim, q_stride, topk, st,
                )
            }
        };

        if t < 8 || head_dim != 256 || n_heads != 16 {
            return fallback(q, topk_idx, out, t, start_pos);
        }

        let dense_t = (topk - start_pos).clamp(0, t);
        if dense_t > 0 {
            if dense_t >= 8 {
                let mut qd = q;
                let mut outd = out;
                let mut dt = dense_t;
                let mut sp = start_pos;
                let mut qs = q_stride;
                let gy = ((dense_t + 3) / 4) as u32;
                if is_fp8 {
                    let kv = kv_fp8.unwrap();
                    let (mut kq, mut ks, mut vq, mut vs) = (kv.k_q_pages, kv.k_s_pages, kv.v_q_pages, kv.v_s_pages);
                    let mut args = [
                        arg(&mut qd), arg(&mut kq), arg(&mut ks), arg(&mut vq), arg(&mut vs),
                        arg(&mut outd), arg(&mut dt), arg(&mut sp), arg(&mut qs),
                    ];
                    unsafe { launch(self.k_flash_mqa_paged_dense_fp8, (1, gy, 1), (256, 1, 1), 0, st, &mut args)? };
                } else {
                    let kv = kv_f32.unwrap();
                    let (mut kp, mut vp) = (kv.k_pages, kv.v_pages);
                    let mut args = [
                        arg(&mut qd), arg(&mut kp), arg(&mut vp),
                        arg(&mut outd), arg(&mut dt), arg(&mut sp), arg(&mut qs),
                    ];
                    unsafe { launch(self.k_flash_mqa_paged_dense_f32, (1, gy, 1), (256, 1, 1), 0, st, &mut args)? };
                }
            } else {
                fallback(q, topk_idx, out, dense_t, start_pos)?;
            }
        }

        let sparse_t = t - dense_t;
        if sparse_t > 0 {
            let mut q_sp = q + (dense_t as u64) * (q_stride as u64) * 4;
            let mut idx_sp = topk_idx + (dense_t as u64) * (topk as u64) * 4;
            let mut out_sp = out + (dense_t as u64) * 16 * 256 * 4;
            let mut sp_start = start_pos + dense_t;
            if sparse_t >= 8 {
                let max_attend = (sp_start + sparse_t).min(topk);
                let mut n_splits = if max_attend <= 64 || partial_buf == 0 {
                    1
                } else {
                    ((max_attend + 63) / 64).min(if sparse_t >= 64 { 8 } else { 16 }).max(1)
                };
                let mut st_i = sparse_t;
                let mut qs = q_stride;
                let mut tk = topk;
                let mut pb = partial_buf;
                if is_fp8 {
                    let kv = kv_fp8.unwrap();
                    let (mut kq, mut ks, mut vq, mut vs) = (kv.k_q_pages, kv.k_s_pages, kv.v_q_pages, kv.v_s_pages);
                    let mut args = [
                        arg(&mut q_sp), arg(&mut kq), arg(&mut ks), arg(&mut vq), arg(&mut vs),
                        arg(&mut idx_sp), arg(&mut out_sp), arg(&mut pb),
                        arg(&mut st_i), arg(&mut sp_start), arg(&mut qs), arg(&mut tk), arg(&mut n_splits),
                    ];
                    unsafe { launch(self.k_flash_mqa_paged_sparse_fp8, (n_splits as u32, sparse_t as u32, 1), (128, 1, 1), 0, st, &mut args)? };
                } else {
                    let kv = kv_f32.unwrap();
                    let (mut kp, mut vp) = (kv.k_pages, kv.v_pages);
                    let mut args = [
                        arg(&mut q_sp), arg(&mut kp), arg(&mut vp),
                        arg(&mut idx_sp), arg(&mut out_sp), arg(&mut pb),
                        arg(&mut st_i), arg(&mut sp_start), arg(&mut qs), arg(&mut tk), arg(&mut n_splits),
                    ];
                    unsafe { launch(self.k_flash_mqa_paged_sparse_f32, (n_splits as u32, sparse_t as u32, 1), (128, 1, 1), 0, st, &mut args)? };
                }
                if n_splits > 1 {
                    let mut nh = n_heads;
                    let mut hd = head_dim;
                    let mut tk2 = topk;
                    let mut z_ctrl: u64 = 0;
                    let mut z_mtp: i32 = 0;
                    let mut max_g = n_splits;
                    let mut rargs = [
                        arg(&mut pb), arg(&mut out_sp), arg(&mut st_i),
                        arg(&mut nh), arg(&mut hd), arg(&mut n_splits),
                        arg(&mut tk2), arg(&mut z_ctrl), arg(&mut z_mtp), arg(&mut max_g),
                    ];
                    unsafe { launch(self.k_mqa_reduce_splits, (16, sparse_t as u32, 1), (256, 1, 1), 0, st, &mut rargs)? };
                }
            } else {
                fallback(q_sp, idx_sp, out_sp, sparse_t, sp_start)?;
            }
        }
        Ok(())
    }

    /// Tiled FP16 WMMA Flash-MQA (`T >= 8, head_dim == 256, n_heads == 16`) over paged FP8 E4M3 KV cache.
    /// Falls back cleanly to `sparse_mqa_attn_paged_fp8` for `T < 8` or other shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_mqa_paged_fp8(
        &self,
        q: u64,
        kv: &PagedKvPtrs,
        topk_idx: u64,
        out: u64,
        partial_buf: u64,
        t: i32,
        start_pos: i32,
        n_heads: i32,
        head_dim: i32,
        q_stride: i32,
        topk: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.flash_mqa_paged_dispatch(
            true, q, Some(kv), None, topk_idx, out, partial_buf,
            t, start_pos, n_heads, head_dim, q_stride, topk, st,
        )
    }

    /// Tiled FP16 WMMA Flash-MQA (`T >= 8, head_dim == 256, n_heads == 16`) over paged F32 KV cache.
    /// Falls back cleanly to `sparse_mqa_attn_paged_f32` for `T < 8` or other shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_mqa_paged_f32(
        &self,
        q: u64,
        kv: &PagedKvF32Ptrs,
        topk_idx: u64,
        out: u64,
        partial_buf: u64,
        t: i32,
        start_pos: i32,
        n_heads: i32,
        head_dim: i32,
        q_stride: i32,
        topk: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.flash_mqa_paged_dispatch(
            false, q, None, Some(kv), topk_idx, out, partial_buf,
            t, start_pos, n_heads, head_dim, q_stride, topk, st,
        )
    }

    // ---- 5. MoE Routing, Doorbell, Mapped Wait-Add & Grouped GPU MoE ----

    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_topk(
        &self,
        mut logits: u64,
        mut biases_or_zero: u64,
        mut topk_idx: u64,
        mut topk_w: u64,
        mut t: i32,
        mut e: i32,
        mut topk: i32,
        use_bias: bool,
        mut routed_scale: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        assert!(e <= 512 && topk <= 16);
        let mut use_bias_i: i32 = if use_bias { 1 } else { 0 };
        let mut args = [
            arg(&mut logits),
            arg(&mut biases_or_zero),
            arg(&mut topk_idx),
            arg(&mut topk_w),
            arg(&mut t),
            arg(&mut e),
            arg(&mut topk),
            arg(&mut use_bias_i),
            arg(&mut routed_scale),
        ];
        unsafe { launch(self.k_moe_route_topk, (t as u32, 1, 1), (32, 1, 1), 0, st, &mut args) }
    }

    /// Fuses `fwht64(z_in -> z_rot)` (optional if `z_in_or_zero == 0`) + fast warp-register `moe_route_topk`
    /// + optional `uint4` mapped PCIe doorbell + release `seq_val` store in 1 launch (`t <= 64` single-CTA; multi-CTA fallback for `t > 64`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fwht_route_topk_doorbell(
        &self,
        mut z_in_or_zero: u64,
        mut z_rot: u64,
        mut logits: u64,
        mut biases_or_zero: u64,
        mut topk_idx: u64,
        mut topk_w: u64,
        mut mapped_payload_or_zero: u64,
        mut mapped_seq_or_zero: u64,
        mut t: i32,
        mut e: i32,
        mut topk: i32,
        mut latent: i32,
        use_bias: bool,
        mut routed_scale: f32,
        mut seq_val: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 {
            return Ok(());
        }
        assert!(e <= 512 && topk <= 16);
        let has_db = mapped_payload_or_zero != 0 && mapped_seq_or_zero != 0;
        if t > 64 {
            if z_in_or_zero != 0 && latent > 0 {
                self.fwht64_f32(z_in_or_zero, z_rot, t, latent, st)?;
            }
            self.moe_route_topk(logits, biases_or_zero, topk_idx, topk_w, t, e, topk, use_bias, routed_scale, st)?;
            if has_db {
                self.write_moe_doorbell(
                    topk_idx, topk_w, z_rot, mapped_payload_or_zero, mapped_seq_or_zero,
                    t * topk, t * latent, seq_val, st,
                )?;
            }
            return Ok(());
        }
        let mut use_bias_i: i32 = if use_bias { 1 } else { 0 };
        let mut args = [
            arg(&mut z_in_or_zero),
            arg(&mut z_rot),
            arg(&mut logits),
            arg(&mut biases_or_zero),
            arg(&mut topk_idx),
            arg(&mut topk_w),
            arg(&mut mapped_payload_or_zero),
            arg(&mut mapped_seq_or_zero),
            arg(&mut t),
            arg(&mut e),
            arg(&mut topk),
            arg(&mut latent),
            arg(&mut use_bias_i),
            arg(&mut routed_scale),
            arg(&mut seq_val),
        ];
        unsafe { launch(self.k_moe_fwht_route_topk_doorbell, (1, 1, 1), (512, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_moe_d2h(
        &self,
        mut topk_idx: u64,
        mut topk_w: u64,
        mut z_rot: u64,
        mut packed_out: u64,
        mut n_pairs: i32,
        mut n_z: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let tot = 2 * n_pairs + n_z;
        if tot <= 0 {
            return Ok(());
        }
        let gx = ((tot + 255) / 256) as u32;
        let mut args = [
            arg(&mut topk_idx),
            arg(&mut topk_w),
            arg(&mut z_rot),
            arg(&mut packed_out),
            arg(&mut n_pairs),
            arg(&mut n_z),
        ];
        unsafe { launch(self.k_pack_moe_d2h, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_moe_doorbell(
        &self,
        mut topk_idx: u64,
        mut topk_w: u64,
        mut z_rot: u64,
        mut mapped_payload: u64,
        mut mapped_seq: u64,
        mut n_pairs: i32,
        mut n_z: i32,
        mut seq_val: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if 2 * n_pairs + n_z > 16384 {
            let mut pargs = [
                arg(&mut topk_idx),
                arg(&mut topk_w),
                arg(&mut z_rot),
                arg(&mut mapped_payload),
                arg(&mut n_pairs),
                arg(&mut n_z),
            ];
            unsafe {
                launch(self.k_copy_moe_doorbell_payload, (16, 1, 1), (256, 1, 1), 0, st, &mut pargs)?;
            }
            let mut sargs = [arg(&mut mapped_seq), arg(&mut seq_val)];
            return unsafe { launch(self.k_signal_moe_doorbell_seq, (1, 1, 1), (32, 1, 1), 0, st, &mut sargs) };
        }
        let mut args = [
            arg(&mut topk_idx),
            arg(&mut topk_w),
            arg(&mut z_rot),
            arg(&mut mapped_payload),
            arg(&mut mapped_seq),
            arg(&mut n_pairs),
            arg(&mut n_z),
            arg(&mut seq_val),
        ];
        unsafe { launch(self.k_write_moe_doorbell_nt, (1, 1, 1), (512, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_moe_doorbell_cached(
        &self,
        mut topk_idx: u64,
        mut topk_w: u64,
        mut z_rot: u64,
        mut mapped_payload: u64,
        mut mapped_seq: u64,
        mut n_pairs: i32,
        mut n_z: i32,
        mut seq_val: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut topk_idx), arg(&mut topk_w), arg(&mut z_rot),
            arg(&mut mapped_payload), arg(&mut mapped_seq),
            arg(&mut n_pairs), arg(&mut n_z), arg(&mut seq_val),
        ];
        unsafe { launch(self.k_write_moe_doorbell, (1, 1, 1), (512, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_moe_doorbell_nt(
        &self,
        mut topk_idx: u64,
        mut topk_w: u64,
        mut z_rot: u64,
        mut mapped_payload: u64,
        mut mapped_seq: u64,
        mut n_pairs: i32,
        mut n_z: i32,
        mut seq_val: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut topk_idx), arg(&mut topk_w), arg(&mut z_rot),
            arg(&mut mapped_payload), arg(&mut mapped_seq),
            arg(&mut n_pairs), arg(&mut n_z), arg(&mut seq_val),
        ];
        unsafe { launch(self.k_write_moe_doorbell_nt, (1, 1, 1), (512, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wait_add_mapped_cpu_moe(
        &self,
        mut z_out_gpu: u64,
        mut mapped_z_out_cpu: u64,
        mut mapped_cpu_done_seq: u64,
        mut seq_val: u64,
        mut n_elems: i32,
        mut max_spins: u64,
        mut timed_out_or_zero: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut z_out_gpu),
            arg(&mut mapped_z_out_cpu),
            arg(&mut mapped_cpu_done_seq),
            arg(&mut seq_val),
            arg(&mut n_elems),
            arg(&mut max_spins),
            arg(&mut timed_out_or_zero),
        ];
        unsafe { launch(self.k_wait_add_mapped_cpu_moe, (1, 1, 1), (512, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wait_add_or_write_mapped_cpu_moe(
        &self,
        mut z_out_gpu: u64,
        mut mapped_z_out_cpu: u64,
        mut mapped_cpu_done_seq: u64,
        mut seq_val: u64,
        mut n_elems: i32,
        overwrite: bool,
        mut max_spins: u64,
        mut timed_out_or_zero: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut ov_i: i32 = if overwrite { 1 } else { 0 };
        let mut args = [
            arg(&mut z_out_gpu),
            arg(&mut mapped_z_out_cpu),
            arg(&mut mapped_cpu_done_seq),
            arg(&mut seq_val),
            arg(&mut n_elems),
            arg(&mut ov_i),
            arg(&mut max_spins),
            arg(&mut timed_out_or_zero),
        ];
        unsafe { launch(self.k_wait_add_or_write_mapped_cpu_moe, (1, 1, 1), (512, 1, 1), 0, st, &mut args) }
    }

    /// Vectorized `wait_add_or_write_mapped_cpu_moe` that fast-skips both PCIe polling and mapped reads
    /// whenever `!overwrite && cpu_cnt_or_zero != 0 && *cpu_cnt == 0` (set by `gpu_moe_grouped`).
    #[allow(clippy::too_many_arguments)]
    pub fn wait_add_or_write_mapped_cpu_moe_skip(
        &self,
        mut z_out_gpu: u64,
        mut mapped_z_out_cpu: u64,
        mut mapped_cpu_done_seq: u64,
        mut seq_val: u64,
        mut n_elems: i32,
        overwrite: bool,
        mut max_spins: u64,
        mut timed_out_or_zero: u64,
        mut cpu_cnt_or_zero: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut ov_i: i32 = if overwrite { 1 } else { 0 };
        let mut args = [
            arg(&mut z_out_gpu),
            arg(&mut mapped_z_out_cpu),
            arg(&mut mapped_cpu_done_seq),
            arg(&mut seq_val),
            arg(&mut n_elems),
            arg(&mut ov_i),
            arg(&mut max_spins),
            arg(&mut timed_out_or_zero),
            arg(&mut cpu_cnt_or_zero),
        ];
        unsafe { launch(self.k_wait_add_or_write_mapped_cpu_moe_skip, (1, 1, 1), (512, 1, 1), 0, st, &mut args) }
    }

    /// Fuses waiting/adding mapped CPU MoE output + RMSNorm (+ optional `out_f32`, `FWHT64`, `Q8_G64`) in 1 launch (`T <= 8, latent == 768`).
    /// Falls back cleanly to `wait_add_or_write_mapped_cpu_moe_skip` + `rmsnorm_q8` for other shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn wait_add_cpu_moe_rmsnorm_q8(
        &self,
        mut z_out_gpu: u64,
        mut mapped_z_out_cpu: u64,
        mut mapped_cpu_done_seq: u64,
        mut seq_val: u64,
        overwrite: bool,
        mut max_spins: u64,
        mut timed_out_or_zero: u64,
        mut cpu_cnt_or_zero: u64,
        mut norm_w: u64,
        mut out_f32_or_zero: u64,
        q8: &SkQ8ActScratch,
        mut t: i32,
        latent: i32,
        mut eps: f32,
        do_fwht: bool,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || latent <= 0 {
            return Ok(());
        }
        assert_eq!(latent % 64, 0, "wait_add_cpu_moe_rmsnorm_q8 requires latent % 64 == 0");
        if t > 8 || latent != 768 {
            self.wait_add_or_write_mapped_cpu_moe_skip(
                z_out_gpu, mapped_z_out_cpu, mapped_cpu_done_seq, seq_val,
                t * latent, overwrite, max_spins, timed_out_or_zero, cpu_cnt_or_zero, st,
            )?;
            if q8.q0 != 0 {
                return self.rmsnorm_q8(z_out_gpu, norm_w, out_f32_or_zero, q8, t, latent, eps, do_fwht, two_term, st);
            } else if out_f32_or_zero != 0 {
                return self.rmsnorm(z_out_gpu, norm_w, out_f32_or_zero, t, latent, eps, st);
            }
            return Ok(());
        }
        let mut ov_i: i32 = if overwrite { 1 } else { 0 };
        let (mut q0, mut q1, mut d0, mut d1) = (q8.q0, q8.q1, q8.d0, q8.d1);
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_i: i32 = if two_term { 1 } else { 0 };
        let mut args = [
            arg(&mut z_out_gpu), arg(&mut mapped_z_out_cpu), arg(&mut mapped_cpu_done_seq), arg(&mut seq_val),
            arg(&mut ov_i), arg(&mut max_spins), arg(&mut timed_out_or_zero), arg(&mut cpu_cnt_or_zero),
            arg(&mut norm_w), arg(&mut out_f32_or_zero),
            arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
            arg(&mut t), arg(&mut eps), arg(&mut fwht_i), arg(&mut two_i),
        ];
        unsafe { launch(self.k_wait_add_cpu_moe_rmsnorm_q8, (1, 1, 1), (512, 1, 1), 0, st, &mut args) }
    }

    /// Deterministic zero-atomic reduction over `y_pairs[pair * latent + d]` + optional mapped CPU MoE wait-add (`ld_nt`)
    /// + optional `z_out_gpu` write + fused RMSNorm (`norm_w`) + optional `out_f32`, `FWHT64`, and `Q8_G64` (`1-term` or `2-term`).
    /// Single-CTA for `t <= 16 && latent == 768`; multi-CTA fallback for any `t >= 1` and `latent % 64 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_moe_pairs_wait_cpu_rmsnorm_q8(
        &self,
        mut y_pairs_or_zero: u64,
        mut descs: u64,
        mut topk_idx: u64,
        mut topk_w: u64,
        mut e: i32,
        mut topk: i32,
        mut z_out_gpu_or_zero: u64,
        mut mapped_z_out_cpu_or_zero: u64,
        mut mapped_cpu_done_seq_or_zero: u64,
        mut seq_val: u64,
        mut max_spins: u64,
        mut timed_out_or_zero: u64,
        mut cpu_cnt_or_zero: u64,
        mut norm_w_or_zero: u64,
        mut out_f32_or_zero: u64,
        q8: &SkQ8ActScratch,
        mut t: i32,
        mut latent: i32,
        mut eps: f32,
        do_fwht: bool,
        two_term: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || latent <= 0 {
            return Ok(());
        }
        assert_eq!(latent % 64, 0, "reduce_moe_pairs_wait_cpu_rmsnorm_q8 requires latent % 64 == 0");
        let (mut q0, mut q1, mut d0, mut d1) = (q8.q0, q8.q1, q8.d0, q8.d1);
        let mut fwht_i: i32 = if do_fwht { 1 } else { 0 };
        let mut two_i: i32 = if two_term { 1 } else { 0 };
        if t <= 16 && latent == 768 {
            let mut args = [
                arg(&mut y_pairs_or_zero), arg(&mut descs), arg(&mut topk_idx), arg(&mut topk_w),
                arg(&mut e), arg(&mut topk),
                arg(&mut z_out_gpu_or_zero), arg(&mut mapped_z_out_cpu_or_zero),
                arg(&mut mapped_cpu_done_seq_or_zero), arg(&mut seq_val),
                arg(&mut max_spins), arg(&mut timed_out_or_zero), arg(&mut cpu_cnt_or_zero),
                arg(&mut norm_w_or_zero), arg(&mut out_f32_or_zero),
                arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
                arg(&mut t), arg(&mut eps), arg(&mut fwht_i), arg(&mut two_i),
            ];
            return unsafe {
                launch(self.k_reduce_moe_pairs_wait_cpu_rmsnorm_q8, (1, 1, 1), (512, 1, 1), 0, st, &mut args)
            };
        }
        let has_cpu = mapped_z_out_cpu_or_zero != 0 && mapped_cpu_done_seq_or_zero != 0;
        let mut do_spin: i32 = if has_cpu { 1 } else { 0 };
        let mut args = [
            arg(&mut y_pairs_or_zero), arg(&mut descs), arg(&mut topk_idx), arg(&mut topk_w),
            arg(&mut e), arg(&mut topk),
            arg(&mut z_out_gpu_or_zero), arg(&mut mapped_z_out_cpu_or_zero),
            arg(&mut mapped_cpu_done_seq_or_zero), arg(&mut seq_val),
            arg(&mut max_spins), arg(&mut timed_out_or_zero), arg(&mut cpu_cnt_or_zero),
            arg(&mut norm_w_or_zero), arg(&mut out_f32_or_zero),
            arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
            arg(&mut t), arg(&mut latent), arg(&mut eps), arg(&mut fwht_i), arg(&mut two_i),
            arg(&mut do_spin),
        ];
        unsafe {
            launch(
                self.k_reduce_moe_pairs_wait_cpu_rmsnorm_q8_multi,
                (t as u32, 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut args,
            )
        }
    }

    /// Unified grouped/deduplicated GPU MoE supporting BOTH `Tc = 1..5` (single-read `sdot4` + 2-launch `Tc=1` fast path)
    /// AND `Tc > 5` (`sdot4` + `wmma`), native `.strata` OR Wave32 `S2_K`/`S3_K`, 1-term OR 2-term `Q8_G64`, plus `MXFP4`.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_moe_grouped(
        &self,
        fmt: WeightFmt,
        expert_arena: u64,
        descs: u64,
        topk_idx: u64,
        topk_w: u64,
        z_rot: u64,
        bufs: &GroupedMoeBuffers,
        z_out_gpu: u64,
        tc: i32,
        e: i32,
        gpu_experts: i32,
        topk: i32,
        latent: i32,
        inter: i32,
        clamp_scale: f32,
        do_fwht: bool,
        two_term: bool,
        use_wmma: bool,
        w32_layout: bool,
        z_already_quantized: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.gpu_moe_grouped_with_nt(
            fmt, expert_arena, descs, topk_idx, topk_w, z_rot, bufs, z_out_gpu,
            tc, e, gpu_experts, topk, latent, inter, clamp_scale,
            do_fwht, two_term, use_wmma, w32_layout, z_already_quantized, false, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gpu_moe_grouped_with_nt(
        &self,
        fmt: WeightFmt,
        expert_arena: u64,
        descs: u64,
        topk_idx: u64,
        topk_w: u64,
        z_rot: u64,
        bufs: &GroupedMoeBuffers,
        z_out_gpu: u64,
        tc: i32,
        e: i32,
        gpu_experts: i32,
        topk: i32,
        latent: i32,
        inter: i32,
        clamp_scale: f32,
        do_fwht: bool,
        two_term: bool,
        use_wmma: bool,
        w32_layout: bool,
        z_already_quantized: bool,
        use_nt: bool,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.gpu_moe_grouped_w32_mode(
            fmt, expert_arena, descs, topk_idx, topk_w, z_rot, bufs, z_out_gpu,
            tc, e, gpu_experts, topk, latent, inter, clamp_scale, do_fwht, two_term,
            use_wmma, w32_layout, z_already_quantized, use_nt, None, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gpu_moe_grouped_w32_mode(
        &self,
        fmt: WeightFmt,
        mut expert_arena: u64,
        mut descs: u64,
        mut topk_idx: u64,
        mut topk_w: u64,
        mut z_rot: u64,
        bufs: &GroupedMoeBuffers,
        mut z_out_gpu: u64,
        mut tc: i32,
        mut e: i32,
        gpu_experts: i32,
        mut topk: i32,
        mut latent: i32,
        mut inter: i32,
        mut clamp_scale: f32,
        do_fwht: bool,
        two_term: bool,
        use_wmma: bool,
        w32_layout: bool,
        z_already_quantized: bool,
        use_nt: bool,
        w32_mode_override: Option<i32>,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if tc <= 0 || gpu_experts <= 0 {
            return Ok(());
        }

        let use_w32 = w32_layout && matches!(fmt, WeightFmt::S2K | WeightFmt::S3K);
        let w32_bank = if fmt == WeightFmt::S2K { &self.moe_w32_s2k } else { &self.moe_w32_s3k };

        // Fast 2-launch Tc == 1 path for S_K (eliminates build_gpu_groups, hipMemsetAsync, and optional quant_x)
        if fmt != WeightFmt::Mxfp4 && tc == 1 && topk <= 32 {
            let bidx = sk_bank_idx(fmt).ok_or_else(|| HipError {
                code: -1,
                context: "gpu_moe_grouped",
                message: format!("unsupported MoE format {fmt:?}"),
            })?;
            let bank = &self.sk_banks[bidx];
            let (w1_k, w2_k, w2_rw) = if use_w32 && use_nt {
                let w1 = match (z_already_quantized, two_term) {
                    (false, false) => w32_bank.tc1_w1_f32_1t_nt,
                    (false, true) => w32_bank.tc1_w1_f32_2t_nt,
                    (true, false) => w32_bank.tc1_w1_1t_nt,
                    (true, true) => w32_bank.tc1_w1_2t_nt,
                };
                let w2 = if two_term { w32_bank.tc1_w2_2t_nt } else { w32_bank.tc1_w2_1t_nt };
                (w1, w2, 64i32)
            } else if use_w32 {
                let w1 = match (z_already_quantized, two_term) {
                    (false, false) => w32_bank.tc1_w1_f32_1t,
                    (false, true) => w32_bank.tc1_w1_f32_2t,
                    (true, false) => w32_bank.tc1_w1_1t,
                    (true, true) => w32_bank.tc1_w1_2t,
                };
                let w2 = if two_term { w32_bank.tc1_w2_2t } else { w32_bank.tc1_w2_1t };
                (w1, w2, 64i32)
            } else {
                let w1 = match (z_already_quantized, two_term) {
                    (false, false) => bank.moe_tc1_w1_f32_1t,
                    (false, true) => bank.moe_tc1_w1_f32_2t,
                    (true, false) => bank.moe_tc1_w1_1t,
                    (true, true) => bank.moe_tc1_w1_2t,
                };
                let w2 = if two_term { bank.moe_tc1_w2_2t } else { bank.moe_tc1_w2_1t };
                (w1, w2, 16i32)
            };

            let mut zq0 = bufs.z_q8.q0;
            let mut zq1 = bufs.z_q8.q1;
            let mut zd0 = bufs.z_q8.d0;
            let mut zd1 = bufs.z_q8.d1;
            let mut hq0 = bufs.h_q8.q0;
            let mut hq1 = bufs.h_q8.q1;
            let mut hd0 = bufs.h_q8.d0;
            let mut hd1 = bufs.h_q8.d1;
            let mut counts = bufs.counts;
            let mut cpu_cnt = bufs.cpu_cnt_opt;
            let mut do_fwht_i: i32 = if do_fwht { 1 } else { 0 };
            let mut z_out_w1 = if bufs.y_pairs != 0 { 0 } else { z_out_gpu };
            let mut y_pairs_ptr = bufs.y_pairs;

            let gx1 = (inter / 64) as u32;
            let mut w1args = [
                arg(&mut expert_arena), arg(&mut descs), arg(&mut topk_idx), arg(&mut e), arg(&mut topk),
                arg(&mut z_rot), arg(&mut zq0), arg(&mut zq1), arg(&mut zd0), arg(&mut zd1),
                arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                arg(&mut z_out_w1), arg(&mut counts), arg(&mut cpu_cnt),
                arg(&mut latent), arg(&mut inter), arg(&mut clamp_scale), arg(&mut do_fwht_i),
            ];
            unsafe { launch(w1_k, (gx1, topk as u32, 1), (256, 1, 1), 0, st, &mut w1args)? };

            let gx2 = ((latent + w2_rw - 1) / w2_rw) as u32;
            let mut w2args = [
                arg(&mut expert_arena), arg(&mut descs), arg(&mut topk_idx), arg(&mut topk_w),
                arg(&mut e), arg(&mut topk),
                arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                arg(&mut z_out_gpu), arg(&mut y_pairs_ptr), arg(&mut latent), arg(&mut inter),
            ];
            return unsafe { launch(w2_k, (gx2, topk as u32, 1), (256, 1, 1), 0, st, &mut w2args) };
        }

        let mut p = tc * topk;
        if p <= 0 {
            return Ok(());
        }
        let use_unified_all = use_w32
            && use_wmma
            && tc >= 2
            && (inter % 64 == 0)
            && (latent % 64 == 0)
            && match w32_mode_override {
                Some(6) => true,
                None => tc <= 16 || (!two_term && tc <= 32),
                _ => false,
            };
        let use_cv1_pipe = use_w32
            && (w32_mode_override == Some(5)
                || (w32_mode_override.unwrap_or(2) == 2 && !two_term && tc <= 12));
        let mut eff_wmma_i: i32 = if use_w32 {
            if use_wmma && tc >= 2 && (inter % 64 == 0) && (latent % 64 == 0) {
                match w32_mode_override {
                    Some(5) => 2,
                    Some(6) => 6,
                    Some(m) => m,
                    None if use_unified_all => 6,
                    None => 2,
                }
            } else {
                0
            }
        } else if use_wmma && tc >= 8 && (inter % 128 == 0) && (latent % 128 == 0) {
            1
        } else {
            0
        };
        let mut max_wmma_tiles: i32 = if eff_wmma_i == 4 {
            (p / 5 + 1).min(p).max(1)
        } else if eff_wmma_i == 3 {
            (p / 3 + 1).min(p).max(1)
        } else if eff_wmma_i == 2 || eff_wmma_i == 6 {
            (p / 2 + 1).min(p).max(1)
        } else if eff_wmma_i == 1 {
            ((p / 16) + gpu_experts.min(p / 5) + 1).min(p).max(1)
        } else {
            1
        };
        let use_ypairs = bufs.y_pairs != 0 && bufs.orig_pair_ids != 0;
        let mut zero_floats: i32 = if use_ypairs { 0 } else { tc * latent };
        let mut orig_pair_ids_ptr = bufs.orig_pair_ids;
        let mut y_pairs_ptr = if use_ypairs { bufs.y_pairs } else { 0 };

        let mut groups = bufs.groups;
        let mut tok_ids = bufs.tok_ids;
        let mut pair_w = bufs.pair_w;
        let mut sdot_grps = bufs.sdot_grps;
        let mut wmma_tiles = bufs.wmma_tiles;
        let mut counts = bufs.counts;
        let mut cpu_cnt = bufs.cpu_cnt_opt;

        let fused_zq8 = fmt != WeightFmt::Mxfp4 && !z_already_quantized && tc <= 32 && (latent & 63) == 0;
        let mut zq0 = bufs.z_q8.q0;
        let mut zq1 = bufs.z_q8.q1;
        let mut zd0 = bufs.z_q8.d0;
        let mut zd1 = bufs.z_q8.d1;
        if orig_pair_ids_ptr != 0 || use_ypairs {
            let mut z_rot_arg = if fused_zq8 { z_rot } else { 0 };
            let mut two_i: i32 = if two_term { 1 } else { 0 };
            let mut bargs = [
                arg(&mut descs),
                arg(&mut topk_idx),
                arg(&mut topk_w),
                arg(&mut e),
                arg(&mut p),
                arg(&mut topk),
                arg(&mut eff_wmma_i),
                arg(&mut max_wmma_tiles),
                arg(&mut groups),
                arg(&mut tok_ids),
                arg(&mut pair_w),
                arg(&mut orig_pair_ids_ptr),
                arg(&mut sdot_grps),
                arg(&mut wmma_tiles),
                arg(&mut counts),
                arg(&mut cpu_cnt),
                arg(&mut z_out_gpu),
                arg(&mut zero_floats),
                arg(&mut z_rot_arg),
                arg(&mut zq0),
                arg(&mut zq1),
                arg(&mut zd0),
                arg(&mut zd1),
                arg(&mut latent),
                arg(&mut tc),
                arg(&mut two_i),
            ];
            unsafe { launch(self.k_moe_build_gpu_groups_yp_zq8, (1, 1, 1), (512, 1, 1), 0, st, &mut bargs)? };
        } else if fused_zq8 {
            let mut two_i: i32 = if two_term { 1 } else { 0 };
            let mut bargs = [
                arg(&mut descs),
                arg(&mut topk_idx),
                arg(&mut topk_w),
                arg(&mut e),
                arg(&mut p),
                arg(&mut topk),
                arg(&mut eff_wmma_i),
                arg(&mut max_wmma_tiles),
                arg(&mut groups),
                arg(&mut tok_ids),
                arg(&mut pair_w),
                arg(&mut sdot_grps),
                arg(&mut wmma_tiles),
                arg(&mut counts),
                arg(&mut cpu_cnt),
                arg(&mut z_out_gpu),
                arg(&mut zero_floats),
                arg(&mut z_rot),
                arg(&mut zq0),
                arg(&mut zq1),
                arg(&mut zd0),
                arg(&mut zd1),
                arg(&mut latent),
                arg(&mut tc),
                arg(&mut two_i),
            ];
            unsafe { launch(self.k_moe_build_gpu_groups_zq8, (1, 1, 1), (512, 1, 1), 0, st, &mut bargs)? };
        } else {
            let mut bargs = [
                arg(&mut descs),
                arg(&mut topk_idx),
                arg(&mut topk_w),
                arg(&mut e),
                arg(&mut p),
                arg(&mut topk),
                arg(&mut eff_wmma_i),
                arg(&mut max_wmma_tiles),
                arg(&mut groups),
                arg(&mut tok_ids),
                arg(&mut pair_w),
                arg(&mut sdot_grps),
                arg(&mut wmma_tiles),
                arg(&mut counts),
                arg(&mut cpu_cnt),
                arg(&mut z_out_gpu),
                arg(&mut zero_floats),
            ];
            unsafe { launch(self.k_moe_build_gpu_groups_z, (1, 1, 1), (512, 1, 1), 0, st, &mut bargs)? };
        }

        if fmt == WeightFmt::Mxfp4 {
            let max_groups = gpu_experts.min(p) as u32;
            if max_groups == 0 {
                return Ok(());
            }
            let mut hp = bufs.h_pairs_f32;
            let gx1 = ((inter + 7) / 8) as u32;
            let gx2 = ((latent + 7) / 8) as u32;
            let mut w1args = [
                arg(&mut expert_arena),
                arg(&mut descs),
                arg(&mut groups),
                arg(&mut tok_ids),
                arg(&mut counts),
                arg(&mut z_rot),
                arg(&mut hp),
                arg(&mut latent),
                arg(&mut inter),
                arg(&mut clamp_scale),
            ];
            unsafe {
                launch(
                    self.k_moe_grouped_w1_mxfp4,
                    (gx1, max_groups, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &mut w1args,
                )?;
            }
            let mut w2args = [
                arg(&mut expert_arena),
                arg(&mut descs),
                arg(&mut groups),
                arg(&mut tok_ids),
                arg(&mut pair_w),
                arg(&mut counts),
                arg(&mut hp),
                arg(&mut z_out_gpu),
                arg(&mut orig_pair_ids_ptr),
                arg(&mut y_pairs_ptr),
                arg(&mut latent),
                arg(&mut inter),
            ];
            return unsafe {
                launch(
                    self.k_moe_grouped_w2_mxfp4,
                    (gx2, max_groups, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &mut w2args,
                )
            };
        }

        let bidx = sk_bank_idx(fmt).ok_or_else(|| HipError {
            code: -1,
            context: "gpu_moe_grouped",
            message: format!("unsupported MoE format {fmt:?}"),
        })?;
        let bank = &self.sk_banks[bidx];

        if !z_already_quantized && !fused_zq8 {
            self.quant_x_q8_g64(z_rot, &bufs.z_q8, tc, latent, two_term, st)?;
        }

        let max_sdot_grps = gpu_experts.min(p) as u32;
        let mut hq0 = bufs.h_q8.q0;
        let mut hq1 = bufs.h_q8.q1;
        let mut hd0 = bufs.h_q8.d0;
        let mut hd1 = bufs.h_q8.d1;
        let mut do_fwht_i: i32 = if do_fwht { 1 } else { 0 };

        if use_w32 && use_unified_all && eff_wmma_i == 6 {
            let mut gy_b16_cap = ((p / 4) + 4).clamp(8, 32).min(max_sdot_grps as i32);
            let cv1_target: u32 = if tc <= 8 { 56 } else if tc <= 12 { 68 } else if tc <= 16 { 80 } else { 96 };
            let mut gy_cv1_cap = max_sdot_grps.min(p as u32).min(cv1_target).max(1) as i32;
            let gy_tot = (gy_b16_cap + gy_cv1_cap) as u32;
            let gx1 = (inter / 64) as u32;
            let gx2 = ((latent + 63) / 64) as u32;
            let w1_all = if two_term { w32_bank.w1_all_2t } else { w32_bank.w1_all_1t };
            let w2_all = if two_term { w32_bank.w2_all_2t } else { w32_bank.w2_all_1t };
            let mut w1args = [
                arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                arg(&mut sdot_grps), arg(&mut wmma_tiles), arg(&mut tok_ids), arg(&mut counts),
                arg(&mut zq0), arg(&mut zq1), arg(&mut zd0), arg(&mut zd1),
                arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                arg(&mut latent), arg(&mut inter), arg(&mut clamp_scale), arg(&mut do_fwht_i),
                arg(&mut gy_b16_cap), arg(&mut gy_cv1_cap),
            ];
            unsafe { launch(w1_all, (gx1, gy_tot, 1), (128, 1, 1), 0, st, &mut w1args)? };
            let mut w2args = [
                arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                arg(&mut sdot_grps), arg(&mut wmma_tiles), arg(&mut tok_ids), arg(&mut pair_w), arg(&mut counts),
                arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                arg(&mut z_out_gpu), arg(&mut orig_pair_ids_ptr), arg(&mut y_pairs_ptr),
                arg(&mut latent), arg(&mut inter),
                arg(&mut gy_b16_cap), arg(&mut gy_cv1_cap),
            ];
            unsafe { launch(w2_all, (gx2, gy_tot, 1), (128, 1, 1), 0, st, &mut w2args)? };
            return Ok(());
        } else if use_w32 && (eff_wmma_i == 2 || eff_wmma_i == 3) {
            let gy_cv1_w1 = max_sdot_grps.min(48);
            let gy_cv1_w2 = max_sdot_grps.min(48);
            let gy_cv2_w1 = if eff_wmma_i == 3 { (p / 2).max(1).min(gpu_experts).min(48) as u32 } else { 0 };
            let gy_cv2_w2 = if eff_wmma_i == 3 { (p / 2).max(1).min(gpu_experts).min(48) as u32 } else { 0 };
            let gy_b16_w1 = if tc <= 16 { ((p / 3) + 2).min(24) as u32 } else { (max_wmma_tiles as u32).min(48) };
            let gy_b16_w2 = if tc <= 16 { ((p / 3) + 2).min(24) as u32 } else { (max_wmma_tiles as u32).min(48) };
            let allow_b32 = (eff_wmma_i == 3 && tc >= 33) || (eff_wmma_i == 2 && tc > 16);
            let gy_b32_w1 = if allow_b32 { (p / 17).max(1).min(64) as u32 } else { 0 };
            let gy_b32_w2 = if allow_b32 { (p / 17).max(1).min(64) as u32 } else { 0 };

            let (w1_cv1, w2_cv1, w1_cv2, w2_cv2, w1_b16, w2_b16, w1_b32, w2_b32) = if two_term {
                (
                    if use_cv1_pipe { w32_bank.w1_cv1_pipe_2t } else { w32_bank.w1_cv1_2t },
                    if use_cv1_pipe { w32_bank.w2_cv1_pipe_2t } else { w32_bank.w2_cv1_2t },
                    w32_bank.w1_cv2_2t, w32_bank.w2_cv2_2t,
                    w32_bank.w1_wmma_b16_2t, w32_bank.w2_wmma_b16_2t,
                    w32_bank.w1_wmma_b32_2t, w32_bank.w2_wmma_b32_2t,
                )
            } else {
                (
                    if use_cv1_pipe { w32_bank.w1_cv1_pipe_1t } else { w32_bank.w1_cv1_1t },
                    if use_cv1_pipe { w32_bank.w2_cv1_pipe_1t } else { w32_bank.w2_cv1_1t },
                    w32_bank.w1_cv2_1t, w32_bank.w2_cv2_1t,
                    w32_bank.w1_wmma_b16_1t, w32_bank.w2_wmma_b16_1t,
                    w32_bank.w1_wmma_b32_1t, w32_bank.w2_wmma_b32_1t,
                )
            };

            if gy_cv1_w1 > 0 {
                let gx1 = (inter / 64) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut sdot_grps), arg(&mut tok_ids), arg(&mut counts),
                    arg(&mut zq0), arg(&mut zq1), arg(&mut zd0), arg(&mut zd1),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut latent), arg(&mut inter), arg(&mut clamp_scale), arg(&mut do_fwht_i),
                ];
                unsafe { launch(w1_cv1, (gx1, gy_cv1_w1, 1), (256, 1, 1), 0, st, &mut args)? };
            }
            if gy_cv2_w1 > 0 {
                let gx1 = (inter / 64) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut sdot_grps), arg(&mut tok_ids), arg(&mut counts),
                    arg(&mut zq0), arg(&mut zq1), arg(&mut zd0), arg(&mut zd1),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut latent), arg(&mut inter), arg(&mut clamp_scale), arg(&mut do_fwht_i), arg(&mut e),
                ];
                unsafe { launch(w1_cv2, (gx1, gy_cv2_w1, 1), (256, 1, 1), 0, st, &mut args)? };
            }
            if gy_b16_w1 > 0 {
                let gx1_b16 = (inter / 64) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut wmma_tiles), arg(&mut tok_ids), arg(&mut counts),
                    arg(&mut zq0), arg(&mut zq1), arg(&mut zd0), arg(&mut zd1),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut latent), arg(&mut inter), arg(&mut clamp_scale), arg(&mut do_fwht_i),
                ];
                unsafe { launch(w1_b16, (gx1_b16, gy_b16_w1, 1), (128, 1, 1), 0, st, &mut args)? };
            }
            if gy_b32_w1 > 0 {
                let gx1_b32 = (inter / 64) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut wmma_tiles), arg(&mut tok_ids), arg(&mut counts),
                    arg(&mut zq0), arg(&mut zq1), arg(&mut zd0), arg(&mut zd1),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut latent), arg(&mut inter), arg(&mut clamp_scale), arg(&mut do_fwht_i),
                ];
                unsafe { launch(w1_b32, (gx1_b32, gy_b32_w1, 1), (256, 1, 1), 0, st, &mut args)? };
            }
            if gy_cv1_w2 > 0 {
                let gx2_cv1 = ((latent + 31) / 32) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut sdot_grps), arg(&mut tok_ids), arg(&mut pair_w), arg(&mut counts),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut z_out_gpu), arg(&mut orig_pair_ids_ptr), arg(&mut y_pairs_ptr),
                    arg(&mut latent), arg(&mut inter),
                ];
                unsafe { launch(w2_cv1, (gx2_cv1, gy_cv1_w2, 1), (128, 1, 1), 0, st, &mut args)? };
            }
            if gy_cv2_w2 > 0 {
                let gx2_cv2 = ((latent + 31) / 32) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut sdot_grps), arg(&mut tok_ids), arg(&mut pair_w), arg(&mut counts),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut z_out_gpu), arg(&mut orig_pair_ids_ptr), arg(&mut y_pairs_ptr),
                    arg(&mut latent), arg(&mut inter), arg(&mut e),
                ];
                unsafe { launch(w2_cv2, (gx2_cv2, gy_cv2_w2, 1), (128, 1, 1), 0, st, &mut args)? };
            }
            if gy_b16_w2 > 0 {
                let gx2_b16 = ((latent + 63) / 64) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut wmma_tiles), arg(&mut tok_ids), arg(&mut pair_w), arg(&mut counts),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut z_out_gpu), arg(&mut orig_pair_ids_ptr), arg(&mut y_pairs_ptr),
                    arg(&mut latent), arg(&mut inter),
                ];
                unsafe { launch(w2_b16, (gx2_b16, gy_b16_w2, 1), (128, 1, 1), 0, st, &mut args)? };
            }
            if gy_b32_w2 > 0 {
                let gx2_b32 = ((latent + 31) / 32) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut wmma_tiles), arg(&mut tok_ids), arg(&mut pair_w), arg(&mut counts),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut z_out_gpu), arg(&mut orig_pair_ids_ptr), arg(&mut y_pairs_ptr),
                    arg(&mut latent), arg(&mut inter),
                ];
                unsafe { launch(w2_b32, (gx2_b32, gy_b32_w2, 1), (128, 1, 1), 0, st, &mut args)? };
            }
            return Ok(());
        }

        if use_w32 && (eff_wmma_i == 4 || (tc <= 4 && (inter % 64 == 0) && (latent % 64 == 0))) {
            let gy_sdot_w1 = max_sdot_grps.min(48);
            let gy_sdot_w2 = max_sdot_grps.min(48);
            let gy_b16_w1 = if eff_wmma_i == 4 { (p / 5).max(1).min(32) as u32 } else { 0 };
            let gy_b16_w2 = if eff_wmma_i == 4 { (p / 5).max(1).min(48) as u32 } else { 0 };
            let gy_b32_w1 = if eff_wmma_i == 4 && tc > 16 { (p / 17).max(1).min(64) as u32 } else { 0 };
            let gy_b32_w2 = if eff_wmma_i == 4 && tc > 16 { (p / 17).max(1).min(64) as u32 } else { 0 };

            let (w1_m4, w2_m4, w1_b16, w2_b16, w1_b32, w2_b32) = if two_term {
                (
                    w32_bank.w1_sdot_m4_2t,
                    w32_bank.w2_sdot_m4_2t,
                    w32_bank.w1_wmma_b16_2t,
                    w32_bank.w2_wmma_b16_2t,
                    w32_bank.w1_wmma_b32_2t,
                    w32_bank.w2_wmma_b32_2t,
                )
            } else {
                (
                    w32_bank.w1_sdot_m4_1t,
                    w32_bank.w2_sdot_m4_1t,
                    w32_bank.w1_wmma_b16_1t,
                    w32_bank.w2_wmma_b16_1t,
                    w32_bank.w1_wmma_b32_1t,
                    w32_bank.w2_wmma_b32_1t,
                )
            };

            if gy_sdot_w1 > 0 {
                let gx1 = (inter / 64) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut sdot_grps), arg(&mut tok_ids), arg(&mut counts),
                    arg(&mut zq0), arg(&mut zq1), arg(&mut zd0), arg(&mut zd1),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut latent), arg(&mut inter), arg(&mut clamp_scale), arg(&mut do_fwht_i),
                ];
                unsafe { launch(w1_m4, (gx1, gy_sdot_w1, 1), (256, 1, 1), 0, st, &mut args)? };
            }
            if gy_b16_w1 > 0 {
                let gx1_b16 = (inter / 64) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut wmma_tiles), arg(&mut tok_ids), arg(&mut counts),
                    arg(&mut zq0), arg(&mut zq1), arg(&mut zd0), arg(&mut zd1),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut latent), arg(&mut inter), arg(&mut clamp_scale), arg(&mut do_fwht_i),
                ];
                unsafe { launch(w1_b16, (gx1_b16, gy_b16_w1, 1), (128, 1, 1), 0, st, &mut args)? };
            }
            if gy_b32_w1 > 0 {
                let gx1_b32 = (inter / 64) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut wmma_tiles), arg(&mut tok_ids), arg(&mut counts),
                    arg(&mut zq0), arg(&mut zq1), arg(&mut zd0), arg(&mut zd1),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut latent), arg(&mut inter), arg(&mut clamp_scale), arg(&mut do_fwht_i),
                ];
                unsafe { launch(w1_b32, (gx1_b32, gy_b32_w1, 1), (256, 1, 1), 0, st, &mut args)? };
            }
            if gy_sdot_w2 > 0 {
                let gx2_sdot = ((latent + 31) / 32) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut sdot_grps), arg(&mut tok_ids), arg(&mut pair_w), arg(&mut counts),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut z_out_gpu), arg(&mut orig_pair_ids_ptr), arg(&mut y_pairs_ptr),
                    arg(&mut latent), arg(&mut inter),
                ];
                unsafe { launch(w2_m4, (gx2_sdot, gy_sdot_w2, 1), (128, 1, 1), 0, st, &mut args)? };
            }
            if gy_b16_w2 > 0 {
                let gx2_b16 = ((latent + 63) / 64) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut wmma_tiles), arg(&mut tok_ids), arg(&mut pair_w), arg(&mut counts),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut z_out_gpu), arg(&mut orig_pair_ids_ptr), arg(&mut y_pairs_ptr),
                    arg(&mut latent), arg(&mut inter),
                ];
                unsafe { launch(w2_b16, (gx2_b16, gy_b16_w2, 1), (128, 1, 1), 0, st, &mut args)? };
            }
            if gy_b32_w2 > 0 {
                let gx2_b32 = ((latent + 31) / 32) as u32;
                let mut args = [
                    arg(&mut expert_arena), arg(&mut descs), arg(&mut groups),
                    arg(&mut wmma_tiles), arg(&mut tok_ids), arg(&mut pair_w), arg(&mut counts),
                    arg(&mut hq0), arg(&mut hq1), arg(&mut hd0), arg(&mut hd1),
                    arg(&mut z_out_gpu), arg(&mut orig_pair_ids_ptr), arg(&mut y_pairs_ptr),
                    arg(&mut latent), arg(&mut inter),
                ];
                unsafe { launch(w2_b32, (gx2_b32, gy_b32_w2, 1), (128, 1, 1), 0, st, &mut args)? };
            }
            return Ok(());
        }

        let (w1_sdot, w2_sdot, w1_wmma, w2_wmma, w2_rw) = if use_w32 && use_nt {
            (
                if two_term { w32_bank.w1_2t_nt } else { w32_bank.w1_1t_nt },
                if two_term { w32_bank.w2_2t_nt } else { w32_bank.w2_1t_nt },
                bank.moe_w1_wmma_1t,
                bank.moe_w2_wmma_1t,
                32i32,
            )
        } else if use_w32 {
            (
                if two_term { w32_bank.w1_2t } else { w32_bank.w1_1t },
                if two_term { w32_bank.w2_2t } else { w32_bank.w2_1t },
                bank.moe_w1_wmma_1t,
                bank.moe_w2_wmma_1t,
                32i32,
            )
        } else {
            (
                if two_term { bank.moe_w1_2t } else { bank.moe_w1_1t },
                if two_term { bank.moe_w2_2t } else { bank.moe_w2_1t },
                if two_term { bank.moe_w1_wmma_2t } else { bank.moe_w1_wmma_1t },
                if two_term { bank.moe_w2_wmma_2t } else { bank.moe_w2_wmma_1t },
                16i32,
            )
        };

        if max_sdot_grps > 0 {
            let gx1 = (inter / 64) as u32;
            let mut w1s_args = [
                arg(&mut expert_arena),
                arg(&mut descs),
                arg(&mut groups),
                arg(&mut sdot_grps),
                arg(&mut tok_ids),
                arg(&mut counts),
                arg(&mut zq0),
                arg(&mut zq1),
                arg(&mut zd0),
                arg(&mut zd1),
                arg(&mut hq0),
                arg(&mut hq1),
                arg(&mut hd0),
                arg(&mut hd1),
                arg(&mut latent),
                arg(&mut inter),
                arg(&mut clamp_scale),
                arg(&mut do_fwht_i),
            ];
            unsafe {
                launch(w1_sdot, (gx1, max_sdot_grps, 1), (256, 1, 1), 0, st, &mut w1s_args)?;
            }
        }
        if eff_wmma_i == 1 && p >= 2 {
            let gx1w = (inter / 128) as u32;
            let mut w1w_args = [
                arg(&mut expert_arena),
                arg(&mut descs),
                arg(&mut groups),
                arg(&mut wmma_tiles),
                arg(&mut tok_ids),
                arg(&mut counts),
                arg(&mut zq0),
                arg(&mut zq1),
                arg(&mut zd0),
                arg(&mut zd1),
                arg(&mut hq0),
                arg(&mut hq1),
                arg(&mut hd0),
                arg(&mut hd1),
                arg(&mut latent),
                arg(&mut inter),
                arg(&mut clamp_scale),
                arg(&mut do_fwht_i),
            ];
            let gy1w = (max_wmma_tiles as u32).min(256);
            unsafe {
                launch(w1_wmma, (gx1w, gy1w, 1), (256, 1, 1), 0, st, &mut w1w_args)?;
            }
        }
        if max_sdot_grps > 0 {
            let gx2 = ((latent + w2_rw - 1) / w2_rw) as u32;
            let mut w2s_args = [
                arg(&mut expert_arena),
                arg(&mut descs),
                arg(&mut groups),
                arg(&mut sdot_grps),
                arg(&mut tok_ids),
                arg(&mut pair_w),
                arg(&mut counts),
                arg(&mut hq0),
                arg(&mut hq1),
                arg(&mut hd0),
                arg(&mut hd1),
                arg(&mut z_out_gpu),
                arg(&mut orig_pair_ids_ptr),
                arg(&mut y_pairs_ptr),
                arg(&mut latent),
                arg(&mut inter),
            ];
            let w2_bx = if use_w32 { 128 } else { 256 };
            unsafe {
                launch(w2_sdot, (gx2, max_sdot_grps, 1), (w2_bx, 1, 1), 0, st, &mut w2s_args)?;
            }
        }
        if eff_wmma_i == 1 && p >= 2 {
            let gx2w = ((latent + 127) / 128) as u32;
            let mut w2w_args = [
                arg(&mut expert_arena),
                arg(&mut descs),
                arg(&mut groups),
                arg(&mut wmma_tiles),
                arg(&mut tok_ids),
                arg(&mut pair_w),
                arg(&mut counts),
                arg(&mut hq0),
                arg(&mut hq1),
                arg(&mut hd0),
                arg(&mut hd1),
                arg(&mut z_out_gpu),
                arg(&mut orig_pair_ids_ptr),
                arg(&mut y_pairs_ptr),
                arg(&mut latent),
                arg(&mut inter),
            ];
            let gy2w = (max_wmma_tiles as u32).min(256);
            unsafe {
                launch(w2_wmma, (gx2w, gy2w, 1), (256, 1, 1), 0, st, &mut w2w_args)?;
            }
        }
        Ok(())
    }

    // ---- 6. Shortlist + Full Top-256 Logits & Device-Chained Embed Gather ----

    #[allow(clippy::too_many_arguments)]
    pub fn logits_full_top256(
        &self,
        mut d_logits: u64,
        mut d_stage1: u64,
        mut d_top256: u64,
        mut d_best_ids_or_zero: u64,
        mut d_margins_or_zero: u64,
        mut vocab: i32,
        n_rows: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if n_rows <= 0 || vocab <= 0 {
            return Ok(());
        }
        let mut k_out = vocab.min(256);
        let mut zero_ids: u64 = 0;
        let mut zero_second: u64 = 0;
        if vocab <= 256 {
            let mut n_cand = vocab;
            let mut from_raw: i32 = 1;
            let mut args = [
                arg(&mut d_stage1),
                arg(&mut d_logits),
                arg(&mut zero_ids),
                arg(&mut d_top256),
                arg(&mut d_best_ids_or_zero),
                arg(&mut zero_second),
                arg(&mut d_margins_or_zero),
                arg(&mut vocab),
                arg(&mut n_cand),
                arg(&mut k_out),
                arg(&mut from_raw),
            ];
            return unsafe {
                launch(
                    self.k_logits_top256_stage2,
                    (1, n_rows as u32, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &mut args,
                )
            };
        }
        let mut n_blk = (vocab + 4095) / 4096;
        let mut args1 = [
            arg(&mut d_logits),
            arg(&mut zero_ids),
            arg(&mut d_stage1),
            arg(&mut vocab),
            arg(&mut n_blk),
        ];
        unsafe {
            launch(
                self.k_logits_top256_stage1,
                (n_blk as u32, n_rows as u32, 1),
                (256, 1, 1),
                0,
                st,
                &mut args1,
            )?;
        }
        let mut n_cand = n_blk * 256;
        let mut from_raw: i32 = 0;
        let mut args2 = [
            arg(&mut d_stage1),
            arg(&mut d_logits),
            arg(&mut zero_ids),
            arg(&mut d_top256),
            arg(&mut d_best_ids_or_zero),
            arg(&mut zero_second),
            arg(&mut d_margins_or_zero),
            arg(&mut vocab),
            arg(&mut n_cand),
            arg(&mut k_out),
            arg(&mut from_raw),
        ];
        unsafe {
            launch(
                self.k_logits_top256_stage2,
                (1, n_rows as u32, 1),
                (256, 1, 1),
                0,
                st,
                &mut args2,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn logits_shortlist_top256(
        &self,
        fmt: WeightFmt,
        mut w_out: u64,
        mut vocab_size: i32,
        mut dim: i32,
        shortlist_n: i32,
        mut d_extra_ids: u64,
        mut n_extra: i32,
        mut d_h: u64,
        q8: &SkQ8ActScratch,
        h_already_quantized: bool,
        two_term: bool,
        mut d_short_vals: u64,
        mut d_short_ids: u64,
        d_stage1: u64,
        d_top256: u64,
        d_best_id_or_zero: u64,
        d_margin_or_zero: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut sn = shortlist_n.min(vocab_size).max(0);
        if n_extra < 0 {
            n_extra = 0;
        }
        let m_tot = sn + n_extra;
        if m_tot <= 0 {
            return Ok(());
        }

        if let Some(bidx) = sk_bank_idx(fmt) {
            if !h_already_quantized {
                self.quant_x_q8_g64(d_h, q8, 1, dim, two_term, st)?;
            }
            let bank = &self.sk_banks[bidx];
            let func = if two_term { bank.shortlist_2t } else { bank.shortlist_1t };
            let gx = ((m_tot + 31) / 32) as u32;
            let mut q0 = q8.q0;
            let mut q1 = q8.q1;
            let mut d0 = q8.d0;
            let mut d1 = q8.d1;
            let mut args = [
                arg(&mut w_out),
                arg(&mut vocab_size),
                arg(&mut dim),
                arg(&mut sn),
                arg(&mut d_extra_ids),
                arg(&mut n_extra),
                arg(&mut q0),
                arg(&mut q1),
                arg(&mut d0),
                arg(&mut d1),
                arg(&mut d_short_vals),
                arg(&mut d_short_ids),
            ];
            unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)? };
        } else {
            let gx = ((m_tot + 7) / 8) as u32;
            let func = match fmt {
                WeightFmt::Q8Row => self.k_logits_shortlist_q8row,
                WeightFmt::F32 => self.k_logits_shortlist_f32,
                WeightFmt::Bf16 => self.k_logits_shortlist_bf16,
                WeightFmt::F16 => self.k_logits_shortlist_f16,
                _ => {
                    return Err(HipError {
                        code: -1,
                        context: "logits_shortlist_top256",
                        message: format!("unsupported output weight format {fmt:?}"),
                    })
                }
            };
            let mut args = [
                arg(&mut w_out),
                arg(&mut vocab_size),
                arg(&mut dim),
                arg(&mut sn),
                arg(&mut d_extra_ids),
                arg(&mut n_extra),
                arg(&mut d_h),
                arg(&mut d_short_vals),
                arg(&mut d_short_ids),
            ];
            unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)? };
        }

        self.logits_top256_stage12_1row(
            d_short_vals, d_short_ids, d_stage1, d_top256,
            d_best_id_or_zero, 0, d_margin_or_zero, m_tot, 0, 0.0, st,
        )
    }

    /// Wave32-repacked `S8_K` shortlist top-256 (`output.weight` repacked via `repack_sk_matrix_w32`).
    /// Falls back cleanly to `logits_shortlist_top256` for non-`S8_K` formats or unaligned `vocab_size < 8`.
    #[allow(clippy::too_many_arguments)]
    pub fn logits_shortlist_top256_w32(
        &self,
        fmt: WeightFmt,
        mut w_out: u64,
        mut vocab_size: i32,
        mut dim: i32,
        shortlist_n: i32,
        mut d_extra_ids: u64,
        mut n_extra: i32,
        d_h: u64,
        q8: &SkQ8ActScratch,
        h_already_quantized: bool,
        two_term: bool,
        mut d_short_vals: u64,
        mut d_short_ids: u64,
        d_stage1: u64,
        d_top256: u64,
        d_best_id_or_zero: u64,
        d_margin_or_zero: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if fmt != WeightFmt::S8K || (dim & 255) != 0 || vocab_size < 8 {
            return self.logits_shortlist_top256(
                fmt, w_out, vocab_size, dim, shortlist_n, d_extra_ids, n_extra, d_h, q8,
                h_already_quantized, two_term, d_short_vals, d_short_ids, d_stage1, d_top256,
                d_best_id_or_zero, d_margin_or_zero, st,
            );
        }
        let mut sn = shortlist_n.min(vocab_size).max(0);
        if n_extra < 0 {
            n_extra = 0;
        }
        let m_tot = sn + n_extra;
        if m_tot <= 0 {
            return Ok(());
        }
        if !h_already_quantized {
            self.quant_x_q8_g64(d_h, q8, 1, dim, two_term, st)?;
        }
        let sn8 = sn & !7;
        let n_w32_waves = sn8 >> 3;
        let tail_cnt = (sn - sn8) + n_extra;
        let n_tail_waves = (tail_cnt + 3) >> 2;
        let tot_waves = n_w32_waves + n_tail_waves;
        let gx = ((tot_waves + 7) / 8) as u32;
        let func = if two_term { self.s8k_w32.shortlist_2t } else { self.s8k_w32.shortlist_1t };
        let mut q0 = q8.q0;
        let mut q1 = q8.q1;
        let mut d0 = q8.d0;
        let mut d1 = q8.d1;
        let mut args = [
            arg(&mut w_out), arg(&mut vocab_size), arg(&mut dim), arg(&mut sn),
            arg(&mut d_extra_ids), arg(&mut n_extra),
            arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
            arg(&mut d_short_vals), arg(&mut d_short_ids),
        ];
        unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)? };

        self.logits_top256_stage12_1row(
            d_short_vals, d_short_ids, d_stage1, d_top256,
            d_best_id_or_zero, 0, d_margin_or_zero, m_tot, 0, 0.0, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn logits_top256_stage12_1row(
        &self,
        mut d_short_vals: u64,
        mut d_short_ids: u64,
        mut d_stage1: u64,
        mut d_top256: u64,
        mut d_best_id_or_zero: u64,
        mut d_second_id_or_zero: u64,
        mut d_margin_or_zero: u64,
        mut m_tot: i32,
        mut d_draft_stop_or_zero: u64,
        mut margin_thresh: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut k_out = m_tot.min(256);
        let gated = d_draft_stop_or_zero != 0;
        if m_tot <= 256 {
            let mut n_cand = m_tot;
            let mut from_raw: i32 = 1;
            if gated {
                let mut args2 = [
                    arg(&mut d_stage1), arg(&mut d_short_vals), arg(&mut d_short_ids), arg(&mut d_top256),
                    arg(&mut d_best_id_or_zero), arg(&mut d_second_id_or_zero), arg(&mut d_margin_or_zero),
                    arg(&mut m_tot), arg(&mut n_cand), arg(&mut k_out), arg(&mut from_raw),
                    arg(&mut d_draft_stop_or_zero), arg(&mut margin_thresh),
                ];
                return unsafe { launch(self.k_logits_top256_stage2_gated, (1, 1, 1), (256, 1, 1), 0, st, &mut args2) };
            }
            let mut args2 = [
                arg(&mut d_stage1), arg(&mut d_short_vals), arg(&mut d_short_ids), arg(&mut d_top256),
                arg(&mut d_best_id_or_zero), arg(&mut d_second_id_or_zero), arg(&mut d_margin_or_zero),
                arg(&mut m_tot), arg(&mut n_cand), arg(&mut k_out), arg(&mut from_raw),
            ];
            return unsafe { launch(self.k_logits_top256_stage2, (1, 1, 1), (256, 1, 1), 0, st, &mut args2) };
        }
        let mut n_blk = (m_tot + 4095) / 4096;
        if gated {
            let mut args1 = [
                arg(&mut d_short_vals), arg(&mut d_short_ids), arg(&mut d_stage1),
                arg(&mut m_tot), arg(&mut n_blk), arg(&mut d_draft_stop_or_zero),
            ];
            unsafe { launch(self.k_logits_top256_stage1_gated, (n_blk as u32, 1, 1), (256, 1, 1), 0, st, &mut args1)? };
            let mut n_cand = n_blk * 256;
            let mut from_raw: i32 = 0;
            let mut args2 = [
                arg(&mut d_stage1), arg(&mut d_short_vals), arg(&mut d_short_ids), arg(&mut d_top256),
                arg(&mut d_best_id_or_zero), arg(&mut d_second_id_or_zero), arg(&mut d_margin_or_zero),
                arg(&mut m_tot), arg(&mut n_cand), arg(&mut k_out), arg(&mut from_raw),
                arg(&mut d_draft_stop_or_zero), arg(&mut margin_thresh),
            ];
            unsafe { launch(self.k_logits_top256_stage2_gated, (1, 1, 1), (256, 1, 1), 0, st, &mut args2) }
        } else {
            let mut args1 = [
                arg(&mut d_short_vals), arg(&mut d_short_ids), arg(&mut d_stage1),
                arg(&mut m_tot), arg(&mut n_blk),
            ];
            unsafe { launch(self.k_logits_top256_stage1, (n_blk as u32, 1, 1), (256, 1, 1), 0, st, &mut args1)? };
            let mut n_cand = n_blk * 256;
            let mut from_raw: i32 = 0;
            let mut args2 = [
                arg(&mut d_stage1), arg(&mut d_short_vals), arg(&mut d_short_ids), arg(&mut d_top256),
                arg(&mut d_best_id_or_zero), arg(&mut d_second_id_or_zero), arg(&mut d_margin_or_zero),
                arg(&mut m_tot), arg(&mut n_cand), arg(&mut k_out), arg(&mut from_raw),
            ];
            unsafe { launch(self.k_logits_top256_stage2, (1, 1, 1), (256, 1, 1), 0, st, &mut args2) }
        }
    }

    /// Confidence-gated `logits_shortlist_top256_w32` for async multi-step MTP chaining.
    /// Existing signature preserved; delegates to `logits_shortlist_top256_w32_top2_gated` with `d_second_id_or_zero = 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn logits_shortlist_top256_w32_gated(
        &self,
        fmt: WeightFmt,
        w_out: u64,
        vocab_size: i32,
        dim: i32,
        shortlist_n: i32,
        d_extra_ids: u64,
        n_extra: i32,
        d_h: u64,
        q8: &SkQ8ActScratch,
        h_already_quantized: bool,
        two_term: bool,
        d_short_vals: u64,
        d_short_ids: u64,
        d_stage1: u64,
        d_top256: u64,
        d_best_id_or_zero: u64,
        d_margin_or_zero: u64,
        d_draft_stop_or_zero: u64,
        margin_thresh: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        self.logits_shortlist_top256_w32_top2_gated(
            fmt, w_out, vocab_size, dim, shortlist_n, d_extra_ids, n_extra, d_h, q8,
            h_already_quantized, two_term, d_short_vals, d_short_ids, d_stage1, d_top256,
            d_best_id_or_zero, 0, d_margin_or_zero, d_draft_stop_or_zero, margin_thresh, st,
        )
    }

    /// Top-2 + confidence-gated shortlist top-256 (`(A1, margin0, B1)` in 1 pass, optional `d_second_id_or_zero`).
    #[allow(clippy::too_many_arguments)]
    pub fn logits_shortlist_top256_w32_top2_gated(
        &self,
        fmt: WeightFmt,
        mut w_out: u64,
        mut vocab_size: i32,
        mut dim: i32,
        shortlist_n: i32,
        mut d_extra_ids: u64,
        mut n_extra: i32,
        d_h: u64,
        q8: &SkQ8ActScratch,
        h_already_quantized: bool,
        two_term: bool,
        d_short_vals: u64,
        d_short_ids: u64,
        d_stage1: u64,
        d_top256: u64,
        d_best_id_or_zero: u64,
        d_second_id_or_zero: u64,
        d_margin_or_zero: u64,
        mut d_draft_stop_or_zero: u64,
        margin_thresh: f32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if d_draft_stop_or_zero == 0 && d_second_id_or_zero == 0 {
            return self.logits_shortlist_top256_w32(
                fmt, w_out, vocab_size, dim, shortlist_n, d_extra_ids, n_extra, d_h, q8,
                h_already_quantized, two_term, d_short_vals, d_short_ids, d_stage1, d_top256,
                d_best_id_or_zero, d_margin_or_zero, st,
            );
        }
        let mut sn = shortlist_n.min(vocab_size).max(0);
        if n_extra < 0 {
            n_extra = 0;
        }
        let m_tot = sn + n_extra;
        if m_tot <= 0 {
            return Ok(());
        }
        if fmt != WeightFmt::S8K || (dim & 255) != 0 || vocab_size < 8 {
            // Compute shortlist GEMV on non-S8K formats, then run gated stage1/stage2
            let mut vals_only = d_short_vals;
            let mut ids_only = d_short_ids;
            if let Some(bidx) = sk_bank_idx(fmt) {
                if !h_already_quantized {
                    self.quant_x_q8_g64(d_h, q8, 1, dim, two_term, st)?;
                }
                let func = if two_term { self.sk_banks[bidx].shortlist_2t } else { self.sk_banks[bidx].shortlist_1t };
                let gx = ((m_tot + 31) / 32) as u32;
                let (mut q0, mut q1, mut d0, mut d1) = (q8.q0, q8.q1, q8.d0, q8.d1);
                let mut args = [
                    arg(&mut w_out), arg(&mut vocab_size), arg(&mut dim), arg(&mut sn),
                    arg(&mut d_extra_ids), arg(&mut n_extra),
                    arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
                    arg(&mut vals_only), arg(&mut ids_only),
                ];
                unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)? };
            } else {
                let gx = ((m_tot + 7) / 8) as u32;
                let func = match fmt {
                    WeightFmt::Q8Row => self.k_logits_shortlist_q8row,
                    WeightFmt::F32 => self.k_logits_shortlist_f32,
                    WeightFmt::Bf16 => self.k_logits_shortlist_bf16,
                    WeightFmt::F16 => self.k_logits_shortlist_f16,
                    _ => return Err(HipError { code: -1, context: "logits_shortlist_top256_w32_top2_gated", message: format!("unsupported {fmt:?}") }),
                };
                let mut dh = d_h;
                let mut args = [
                    arg(&mut w_out), arg(&mut vocab_size), arg(&mut dim), arg(&mut sn),
                    arg(&mut d_extra_ids), arg(&mut n_extra), arg(&mut dh),
                    arg(&mut vals_only), arg(&mut ids_only),
                ];
                unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)? };
            }
            return self.logits_top256_stage12_1row(
                d_short_vals, d_short_ids, d_stage1, d_top256,
                d_best_id_or_zero, d_second_id_or_zero, d_margin_or_zero, m_tot, d_draft_stop_or_zero, margin_thresh, st,
            );
        }

        if !h_already_quantized {
            self.quant_x_q8_g64(d_h, q8, 1, dim, two_term, st)?;
        }
        let sn8 = sn & !7;
        let tot_waves = (sn8 >> 3) + (((sn - sn8) + n_extra + 3) >> 2);
        let gx = ((tot_waves + 7) / 8) as u32;
        let (mut q0, mut q1, mut d0, mut d1) = (q8.q0, q8.q1, q8.d0, q8.d1);
        let (mut vals_o, mut ids_o) = (d_short_vals, d_short_ids);
        if d_draft_stop_or_zero != 0 {
            let func = if two_term { self.s8k_w32.shortlist_2t_gated } else { self.s8k_w32.shortlist_1t_gated };
            let mut args = [
                arg(&mut w_out), arg(&mut vocab_size), arg(&mut dim), arg(&mut sn),
                arg(&mut d_extra_ids), arg(&mut n_extra),
                arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
                arg(&mut vals_o), arg(&mut ids_o), arg(&mut d_draft_stop_or_zero),
            ];
            unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)? };
        } else {
            let func = if two_term { self.s8k_w32.shortlist_2t } else { self.s8k_w32.shortlist_1t };
            let mut args = [
                arg(&mut w_out), arg(&mut vocab_size), arg(&mut dim), arg(&mut sn),
                arg(&mut d_extra_ids), arg(&mut n_extra),
                arg(&mut q0), arg(&mut q1), arg(&mut d0), arg(&mut d1),
                arg(&mut vals_o), arg(&mut ids_o),
            ];
            unsafe { launch(func, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)? };
        }
        self.logits_top256_stage12_1row(
            d_short_vals, d_short_ids, d_stage1, d_top256,
            d_best_id_or_zero, d_second_id_or_zero, d_margin_or_zero, m_tot, d_draft_stop_or_zero, margin_thresh, st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_gather_mapped_w32(
        &self,
        mut d_tok_ids: u64,
        mut t: i32,
        mut d_emb_mapped: u64,
        emb_fmt: WeightFmt,
        mut emb_vocab: i32,
        mut dim: i32,
        mut d_out_f32: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || dim <= 0 {
            return Ok(());
        }
        if emb_fmt != WeightFmt::S8K || (dim & 255) != 0 {
            return self.embed_gather_mapped(d_tok_ids, t, d_emb_mapped, emb_fmt, emb_vocab, dim, d_out_f32, st);
        }
        let mut args = [
            arg(&mut d_tok_ids), arg(&mut t), arg(&mut d_emb_mapped),
            arg(&mut emb_vocab), arg(&mut dim), arg(&mut d_out_f32),
        ];
        unsafe { launch(self.s8k_w32.embed_gather, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_gather_mapped(
        &self,
        mut d_tok_ids: u64,
        mut t: i32,
        mut d_emb_mapped: u64,
        emb_fmt: WeightFmt,
        mut emb_vocab: i32,
        mut dim: i32,
        mut d_out_f32: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if t <= 0 || dim <= 0 {
            return Ok(());
        }
        let func = if let Some(bidx) = sk_bank_idx(emb_fmt) {
            assert_eq!(dim % 256, 0, "S_K embed_gather requires dim % 256 == 0");
            self.sk_banks[bidx].embed_gather
        } else {
            match emb_fmt {
                WeightFmt::Q8Row => self.k_embed_gather_q8row,
                WeightFmt::F32 => self.k_embed_gather_f32,
                WeightFmt::Bf16 => self.k_embed_gather_bf16,
                WeightFmt::F16 => self.k_embed_gather_f16,
                _ => {
                    return Err(HipError {
                        code: -1,
                        context: "embed_gather_mapped",
                        message: format!("unsupported embedding format {emb_fmt:?}"),
                    })
                }
            }
        };
        let mut args = [
            arg(&mut d_tok_ids),
            arg(&mut t),
            arg(&mut d_emb_mapped),
            arg(&mut emb_vocab),
            arg(&mut dim),
            arg(&mut d_out_f32),
        ];
        unsafe { launch(func, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    pub fn assemble_verify_ids(
        &self,
        mut first_tok: i32,
        mut d_draft_ids: u64,
        mut k_draft: i32,
        mut d_verify_ids: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut first_tok),
            arg(&mut d_draft_ids),
            arg(&mut k_draft),
            arg(&mut d_verify_ids),
        ];
        unsafe { launch(self.k_assemble_verify_ids, (1, 1, 1), (32, 1, 1), 0, st, &mut args) }
    }
    // ---- 7. Bit-Plane S8_K vhead (Argmax, Draft Top-3, Full Linear) & SuffixIndex + Hybrid Tree ----

    /// Exact lossless 2-stage Cauchy-Schwarz bit-plane `S8_K` greedy argmax (`N = 1..=16`, or chunked by 16).
    /// `w_bp` must be repacked via `repack_s8k_bitplane[_inplace]`; `d_scratch` must be at least
    /// `vhead_bitplane_scratch_bytes(n.min(16), vocab_size, dim)` bytes (caller-owned, aliasable into `d_stage_scratch`).
    #[allow(clippy::too_many_arguments)]
    pub fn vhead_bitplane_argmax(
        &self,
        mut w_bp: u64,
        mut vocab_size: i32,
        mut dim: i32,
        x_f32: u64,
        n: i32,
        d_scratch: u64,
        d_argmax: u64,
        d_surv_cnt_or_zero: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if n <= 0 || vocab_size <= 0 || dim <= 0 {
            return Ok(());
        }
        assert_eq!(dim % 256, 0, "vhead_bitplane_argmax requires dim % 256 == 0");
        let max_n = (n as usize).min(16);
        let lay = VheadScratchLayout::new(max_n, vocab_size as usize, dim as usize, d_scratch);
        let mut max_surv = lay.max_surv;

        for off in (0..n as usize).step_by(16) {
            let mut nv = ((n as usize) - off).min(16) as i32;
            let mut xo = x_f32 + (off * (dim as usize) * 4) as u64;
            let mut ao = d_argmax + (off * 4) as u64;
            let mut surv_cnt_addr = if d_surv_cnt_or_zero != 0 {
                d_surv_cnt_or_zero + (off * 4) as u64
            } else {
                lay.surv_cnt
            };

            let (mut xq1, mut xq2, mut xs) = (lay.xq1, lay.xq2, lay.xs);
            let (mut p_pos, mut p_neg) = (lay.p_pos, lay.p_neg);
            let (mut seed_pack, mut max_lb) = (lay.seed_pack, lay.max_lb);
            let (mut part_ctr, mut zero_sbk) = (lay.part_ctr, 0u64);
            let mut args0 = [
                arg(&mut xo), arg(&mut nv), arg(&mut vocab_size), arg(&mut dim),
                arg(&mut xq1), arg(&mut xq2), arg(&mut xs), arg(&mut p_pos), arg(&mut p_neg),
                arg(&mut seed_pack), arg(&mut max_lb), arg(&mut surv_cnt_addr), arg(&mut part_ctr),
                arg(&mut zero_sbk),
            ];
            unsafe { launch(self.k_vhead_bp_prep_tc, (nv as u32, 1, 1), (256, 1, 1), 0, st, &mut args0)? };

            let mut ub = lay.ub;
            let gx1 = ((vocab_size + 63) / 64) as u32;
            let mut args1 = [
                arg(&mut w_bp), arg(&mut xq1), arg(&mut xq2), arg(&mut xs),
                arg(&mut p_pos), arg(&mut p_neg), arg(&mut vocab_size), arg(&mut dim), arg(&mut nv),
                arg(&mut ub), arg(&mut seed_pack), arg(&mut max_lb), arg(&mut zero_sbk),
            ];
            unsafe { launch(self.k_vhead_bp_stage1_tc, (gx1, 1, 1), (128, 1, 1), 0, st, &mut args1)? };

            let (mut thresh, mut best_pack) = (lay.thresh, lay.best_pack);
            let mut args15 = [
                arg(&mut w_bp), arg(&mut xo), arg(&mut seed_pack), arg(&mut max_lb),
                arg(&mut nv), arg(&mut vocab_size), arg(&mut dim),
                arg(&mut thresh), arg(&mut best_pack),
            ];
            unsafe { launch(self.k_vhead_bp_seed_exact, (nv as u32, 1, 1), (64, 1, 1), 0, st, &mut args15)? };

            let mut surv_idx = lay.surv_idx;
            let gx2a = ((vocab_size + 255) / 256) as u32;
            let mut args2a = [
                arg(&mut ub), arg(&mut thresh), arg(&mut vocab_size), arg(&mut max_surv),
                arg(&mut surv_idx), arg(&mut surv_cnt_addr),
            ];
            unsafe { launch(self.k_vhead_bp_filter, (gx2a, nv as u32, 1), (256, 1, 1), 0, st, &mut args2a)? };

            let mut args2b = [
                arg(&mut w_bp), arg(&mut xo), arg(&mut surv_idx), arg(&mut surv_cnt_addr),
                arg(&mut best_pack), arg(&mut part_ctr), arg(&mut vocab_size), arg(&mut dim),
                arg(&mut max_surv), arg(&mut ao),
            ];
            unsafe { launch(self.k_vhead_bp_stage2_exact, (64, nv as u32, 1), (128, 1, 1), 0, st, &mut args2b)? };
        }
        Ok(())
    }

    /// Bit-plane `S8_K` draft top-3 (`ndraft = 1..=16`, or chunked):
    /// - Shortlist mode (`!full_vocab && shortlist_rows > 0`): Plane-Hi WMMA scan over `shortlist_rows` +
    ///   `extra_ids[0..n_extra]`, then top-32 exact `S8_K` rescore outputting top-3 values & token IDs.
    /// - Full-V exact mode (`full_vocab || shortlist_rows <= 0`): certified lossless full-vocabulary top-3.
    #[allow(clippy::too_many_arguments)]
    pub fn vhead_bitplane_draft_top3(
        &self,
        mut w_bp: u64,
        mut vocab_size: i32,
        mut dim: i32,
        mut shortlist_rows: i32,
        mut d_extra_ids_or_zero: u64,
        mut n_extra: i32,
        x_rot: u64,
        ndraft: i32,
        full_vocab: bool,
        d_scratch: u64,
        d_out_vals: u64,
        d_out_ids: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if ndraft <= 0 || vocab_size <= 0 || dim <= 0 {
            return Ok(());
        }
        assert_eq!(dim % 256, 0, "vhead_bitplane_draft_top3 requires dim % 256 == 0");
        let use_full = full_vocab || shortlist_rows <= 0;
        let max_n = (ndraft as usize).min(16);
        let lay_vocab = if use_full { vocab_size as usize } else { VHEAD_DRAFT_CAND_STRIDE as usize };
        let lay = VheadScratchLayout::new(max_n, lay_vocab, dim as usize, d_scratch);

        for off in (0..ndraft as usize).step_by(16) {
            let mut nv = ((ndraft as usize) - off).min(16) as i32;
            let mut xo = x_rot + (off * (dim as usize) * 4) as u64;
            let mut ov = d_out_vals + (off * 3 * 4) as u64;
            let mut oi = d_out_ids + (off * 3 * 4) as u64;

            if use_full {
                let mut max_surv = lay.max_surv;
                let (mut xq1, mut xq2, mut xs) = (lay.xq1, lay.xq2, lay.xs);
                let (mut p_pos, mut p_neg) = (lay.p_pos, lay.p_neg);
                let (mut seed_pack, mut max_lb) = (lay.seed_pack, lay.max_lb);
                let (mut surv_cnt, mut part_ctr) = (lay.surv_cnt, lay.part_ctr);
                let mut seed_buckets = lay.seed_buckets;
                let mut args0 = [
                    arg(&mut xo), arg(&mut nv), arg(&mut vocab_size), arg(&mut dim),
                    arg(&mut xq1), arg(&mut xq2), arg(&mut xs), arg(&mut p_pos), arg(&mut p_neg),
                    arg(&mut seed_pack), arg(&mut max_lb), arg(&mut surv_cnt), arg(&mut part_ctr),
                    arg(&mut seed_buckets),
                ];
                unsafe { launch(self.k_vhead_bp_prep_tc, (nv as u32, 1, 1), (256, 1, 1), 0, st, &mut args0)? };

                let mut ub = lay.ub;
                let gx1 = ((vocab_size + 63) / 64) as u32;
                let mut args1 = [
                    arg(&mut w_bp), arg(&mut xq1), arg(&mut xq2), arg(&mut xs),
                    arg(&mut p_pos), arg(&mut p_neg), arg(&mut vocab_size), arg(&mut dim), arg(&mut nv),
                    arg(&mut ub), arg(&mut seed_pack), arg(&mut max_lb), arg(&mut seed_buckets),
                ];
                unsafe { launch(self.k_vhead_bp_stage1_tc, (gx1, 1, 1), (128, 1, 1), 0, st, &mut args1)? };

                let mut thresh = lay.thresh;
                let mut args15 = [
                    arg(&mut w_bp), arg(&mut xo), arg(&mut seed_buckets),
                    arg(&mut nv), arg(&mut vocab_size), arg(&mut dim), arg(&mut thresh),
                ];
                unsafe { launch(self.k_vhead_bp_seed_top3_exact, (nv as u32, 1, 1), (256, 1, 1), 0, st, &mut args15)? };

                let mut surv_idx = lay.surv_idx;
                let gx2a = ((vocab_size + 255) / 256) as u32;
                let mut args2a = [
                    arg(&mut ub), arg(&mut thresh), arg(&mut vocab_size), arg(&mut max_surv),
                    arg(&mut surv_idx), arg(&mut surv_cnt),
                ];
                unsafe { launch(self.k_vhead_bp_filter, (gx2a, nv as u32, 1), (256, 1, 1), 0, st, &mut args2a)? };

                let (mut part_v3, mut part_i3) = (lay.part_v3, lay.part_i3);
                let mut args2b = [
                    arg(&mut w_bp), arg(&mut xo), arg(&mut surv_idx), arg(&mut surv_cnt),
                    arg(&mut part_v3), arg(&mut part_i3), arg(&mut part_ctr),
                    arg(&mut vocab_size), arg(&mut dim), arg(&mut max_surv),
                    arg(&mut ov), arg(&mut oi),
                ];
                unsafe { launch(self.k_vhead_bp_stage2_top3_exact, (64, nv as u32, 1), (128, 1, 1), 0, st, &mut args2b)? };
            } else {
                let mut cand_stride = VHEAD_DRAFT_CAND_STRIDE;
                let (mut xq1, mut xs, mut xbias) = (lay.xq1, lay.xs, lay.p_pos);
                let (mut cand_v, mut cand_i) = (lay.ub, lay.surv_idx);
                let mut args_q = [
                    arg(&mut xo), arg(&mut nv), arg(&mut dim),
                    arg(&mut xq1), arg(&mut xs), arg(&mut xbias),
                    arg(&mut cand_v), arg(&mut cand_i), arg(&mut cand_stride),
                ];
                unsafe { launch(self.k_vhead_bp_draft_quant, (nv as u32, 1, 1), (256, 1, 1), 0, st, &mut args_q)? };

                let sn = shortlist_rows.min(vocab_size);
                let n_tiles = (sn + 15) / 16;
                let cap_gemv: u32 = if sn >= 131072 { 512 } else { 304 };
                if nv == 1 {
                    let gx_gemv = (((n_tiles + 7) / 8) as u32).clamp(1, cap_gemv);
                    let mut args_g = [
                        arg(&mut w_bp), arg(&mut xq1), arg(&mut xs), arg(&mut xbias),
                        arg(&mut vocab_size), arg(&mut dim), arg(&mut shortlist_rows),
                        arg(&mut cand_v), arg(&mut cand_i),
                    ];
                    let k_gemv = if dim == 3072 {
                        self.k_vhead_bp_draft_gemv_m1_k3072
                    } else {
                        self.k_vhead_bp_draft_gemv_m1
                    };
                    unsafe { launch(k_gemv, (gx_gemv, 1, 1), (256, 1, 1), 0, st, &mut args_g)? };
                } else if nv == 2 && dim == 3072 {
                    let gx_gemv = (((n_tiles + 7) / 8) as u32).clamp(1, cap_gemv);
                    let mut args_g = [
                        arg(&mut w_bp), arg(&mut xq1), arg(&mut xs), arg(&mut xbias),
                        arg(&mut vocab_size), arg(&mut dim), arg(&mut shortlist_rows),
                        arg(&mut cand_v), arg(&mut cand_i), arg(&mut cand_stride),
                    ];
                    unsafe { launch(self.k_vhead_bp_draft_gemv_m2_k3072, (gx_gemv, 1, 1), (256, 1, 1), 0, st, &mut args_g)? };
                } else if nv == 3 && dim == 3072 {
                    let gx_gemv = (((n_tiles + 7) / 8) as u32).clamp(1, cap_gemv);
                    let mut args_g = [
                        arg(&mut w_bp), arg(&mut xq1), arg(&mut xs), arg(&mut xbias),
                        arg(&mut vocab_size), arg(&mut dim), arg(&mut shortlist_rows),
                        arg(&mut cand_v), arg(&mut cand_i), arg(&mut cand_stride),
                    ];
                    unsafe { launch(self.k_vhead_bp_draft_gemv_m3_k3072, (gx_gemv, 1, 1), (256, 1, 1), 0, st, &mut args_g)? };
                } else {
                    let cap_scan: u32 = if sn >= 131072 { 512 } else { 128 };
                    let gx_scan = (((n_tiles + 3) / 4) as u32).clamp(1, cap_scan);
                    let mut args_s = [
                        arg(&mut w_bp), arg(&mut xq1), arg(&mut xs), arg(&mut xbias),
                        arg(&mut vocab_size), arg(&mut dim), arg(&mut shortlist_rows), arg(&mut nv),
                        arg(&mut cand_v), arg(&mut cand_i), arg(&mut cand_stride),
                    ];
                    unsafe { launch(self.k_vhead_bp_draft_scan_tc, (gx_scan, 1, 1), (128, 1, 1), 0, st, &mut args_s)? };
                }

                if d_extra_ids_or_zero != 0 && n_extra > 0 {
                    let gx_ext = (((n_extra + 7) / 8) as u32).min(32).max(1);
                    let mut args_e = [
                        arg(&mut w_bp), arg(&mut xo), arg(&mut d_extra_ids_or_zero),
                        arg(&mut vocab_size), arg(&mut dim), arg(&mut shortlist_rows), arg(&mut n_extra),
                        arg(&mut nv), arg(&mut cand_v), arg(&mut cand_i), arg(&mut cand_stride),
                    ];
                    unsafe {
                        launch(
                            self.k_vhead_bp_draft_extra_scan,
                            (gx_ext, nv as u32, 1),
                            (256, 1, 1),
                            0,
                            st,
                            &mut args_e,
                        )?;
                    }
                }

                let (mut top32_ids, mut scores, mut ntop) = (lay.part_i3, lay.part_v3, lay.surv_cnt);
                let mut args_sel = [
                    arg(&mut cand_v), arg(&mut cand_i),
                    arg(&mut vocab_size), arg(&mut nv), arg(&mut cand_stride),
                    arg(&mut top32_ids), arg(&mut ntop),
                ];
                unsafe { launch(self.k_vhead_bp_draft_select32, (nv as u32, 1, 1), (256, 1, 1), 0, st, &mut args_sel)? };

                let mut args_res = [
                    arg(&mut w_bp), arg(&mut xo), arg(&mut top32_ids), arg(&mut ntop),
                    arg(&mut vocab_size), arg(&mut dim), arg(&mut nv), arg(&mut scores),
                ];
                unsafe { launch(self.k_vhead_bp_draft_rescore32, (32, nv as u32, 1), (64, 1, 1), 0, st, &mut args_res)? };

                let mut args_top = [
                    arg(&mut scores), arg(&mut top32_ids), arg(&mut ntop), arg(&mut nv),
                    arg(&mut ov), arg(&mut oi),
                ];
                unsafe { launch(self.k_vhead_bp_draft_top3_from32, (nv as u32, 1, 1), (32, 1, 1), 0, st, &mut args_top)? };
            }
        }
        Ok(())
    }

    /// Pack 1-CTA graph-safe inputs for a 2-beam `d1` MTP draft step from `d0_top3_ids[0..2]` and `d0_h[0..dim]`.
    pub fn mtp_pack_2beam_d1(
        &self,
        mut d0_top3_ids: u64,
        mut d0_h: u64,
        mut beam_toks_out: u64,
        mut beam_h_out: u64,
        mut dim: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut d0_top3_ids), arg(&mut d0_h),
            arg(&mut beam_toks_out), arg(&mut beam_h_out), arg(&mut dim),
        ];
        unsafe { launch(self.k_mtp_pack_2beam_d1, (1, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Unpack 1-CTA graph-safe outputs from a 2-beam `d1` MTP draft step:
    /// beam 0 top-3 -> `mtp_d1_top3_{ids,vals}_out`; beam 1 top-2 -> `fork0_cont_out[0..2]`, `-1` -> `fork0_cont_out[2]`.
    pub fn mtp_unpack_2beam_d1(
        &self,
        mut d1_2beam_top3_ids: u64,
        mut d1_2beam_top3_vals: u64,
        mut mtp_d1_top3_ids_out: u64,
        mut mtp_d1_top3_vals_out: u64,
        mut fork0_cont_out: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut d1_2beam_top3_ids), arg(&mut d1_2beam_top3_vals),
            arg(&mut mtp_d1_top3_ids_out), arg(&mut mtp_d1_top3_vals_out),
            arg(&mut fork0_cont_out),
        ];
        unsafe { launch(self.k_mtp_unpack_2beam_d1, (1, 1, 1), (32, 1, 1), 0, st, &mut args) }
    }

    /// Packs 3-beam MTP continuation: `beam_toks_out[0..3] = prev_top3_ids[0..3]`,
    /// `beam_h_out[0..3*dim] = repeat(d_last_h, 3)`.
    pub fn mtp_pack_3beam(
        &self,
        mut prev_top3_ids: u64,
        mut d_last_h: u64,
        mut beam_toks_out: u64,
        mut beam_h_out: u64,
        mut dim: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut prev_top3_ids), arg(&mut d_last_h),
            arg(&mut beam_toks_out), arg(&mut beam_h_out), arg(&mut dim),
        ];
        unsafe { launch(self.k_mtp_pack_3beam, (1, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Packs 3-beam persistent MTP chain (`d >= 2`):
    /// beam 0 = `(prev_ids[0], last_h[0])`, beam 1 = `(prev_ids[1], last_h[0])`,
    /// beam 2 = `(prev_fc[0] >= 0 ? prev_fc[0] : prev_ids[2], prev_fc[0] >= 0 ? last_h[1] : last_h[0])`.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_pack_3beam_chain(
        &self,
        mut prev_top3_ids: u64,
        mut prev_fork_cont: u64,
        mut last_h: u64,
        mut beam_toks_out: u64,
        mut beam_h_out: u64,
        mut dim: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut prev_top3_ids), arg(&mut prev_fork_cont), arg(&mut last_h),
            arg(&mut beam_toks_out), arg(&mut beam_h_out), arg(&mut dim),
        ];
        unsafe { launch(self.k_mtp_pack_3beam_chain, (1, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Unpacks 3-beam MTP step: beam 0 top-3 -> `out_{ids,vals}[0..3]`;
    /// `fork_cont_out[0] = in_ids[3]`, `fork_cont_out[1] = in_ids[4]`, `fork_cont_out[2] = in_ids[6]`.
    pub fn mtp_unpack_3beam(
        &self,
        mut in_ids: u64,
        mut in_vals: u64,
        mut out_ids: u64,
        mut out_vals: u64,
        mut fork_cont_out: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut in_ids), arg(&mut in_vals),
            arg(&mut out_ids), arg(&mut out_vals), arg(&mut fork_cont_out),
        ];
        unsafe { launch(self.k_mtp_unpack_3beam, (1, 1, 1), (32, 1, 1), 0, st, &mut args) }
    }

    /// Reconstruct exact `S8_K` logits (`M x V`) directly from a bit-plane matrix (`--logits-dump` / `temp > 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_s8k_bitplane_full(
        &self,
        mut w_bp: u64,
        mut vocab_size: i32,
        mut dim: i32,
        mut x_f32: u64,
        mut y_out: u64,
        mut m: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if m <= 0 || vocab_size <= 0 || dim <= 0 {
            return Ok(());
        }
        assert_eq!(dim % 256, 0, "linear_s8k_bitplane_full requires dim % 256 == 0");
        let gx = ((vocab_size + 3) / 4) as u32;
        let (func, gy) = if m == 1 {
            (self.k_linear_s8k_bitplane_full_m1, 1u32)
        } else {
            (self.k_linear_s8k_bitplane_full_m8, ((m + 7) / 8) as u32)
        };
        let mut args = [
            arg(&mut w_bp),
            arg(&mut vocab_size),
            arg(&mut dim),
            arg(&mut x_f32),
            arg(&mut y_out),
            arg(&mut m),
        ];
        unsafe { launch(func, (gx, gy, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Reset a device-resident `SuffixIndex` buffer (`suffix_index_bytes()` bytes) on the stream.
    pub fn suffix_index_reset(&self, mut d_sfx: u64, st: &HipStream) -> Result<(), HipError> {
        let mut args = [arg(&mut d_sfx)];
        unsafe { launch(self.k_suffix_reset, (256, 1, 1), (256, 1, 1), 0, st, &mut args) }
    }

    /// Ingest `n` tokens (or `*d_keep <= max_n` when `d_keep_or_zero != 0`) into GPU `SuffixIndex`.
    /// 100% HIP-Graph safe when `d_keep_or_zero != 0` or `n_or_max_n <= 64`.
    pub fn suffix_ingest_tokens(
        &self,
        mut d_sfx: u64,
        d_toks: u64,
        mut d_keep_or_zero: u64,
        n_or_max_n: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        if n_or_max_n <= 0 || d_toks == 0 {
            return Ok(());
        }
        if d_keep_or_zero == 0 && n_or_max_n > 64 {
            let total = n_or_max_n as usize;
            for off in (0..total).step_by(16384) {
                let mut chunk = (total - off).min(16384) as i32;
                let mut toks_ptr = d_toks + (off * 4) as u64;
                let gx = ((chunk + 255) / 256) as u32;
                let mut w_args = [arg(&mut d_sfx), arg(&mut toks_ptr), arg(&mut chunk)];
                unsafe { launch(self.k_suffix_ingest_bulk_write, (gx, 1, 1), (256, 1, 1), 0, st, &mut w_args)? };
                let gx_idx = ((chunk + 1 + 255) / 256) as u32;
                let mut i_args = [arg(&mut d_sfx), arg(&mut chunk)];
                unsafe { launch(self.k_suffix_ingest_bulk_index, (gx_idx, 1, 1), (256, 1, 1), 0, st, &mut i_args)? };
                let mut a_args = [arg(&mut d_sfx), arg(&mut chunk)];
                unsafe { launch(self.k_suffix_advance_len, (1, 1, 1), (32, 1, 1), 0, st, &mut a_args)? };
            }
            return Ok(());
        }
        let mut toks_ptr = d_toks;
        let mut max_n = n_or_max_n;
        let mut args = [arg(&mut d_sfx), arg(&mut toks_ptr), arg(&mut d_keep_or_zero), arg(&mut max_n)];
        unsafe { launch(self.k_suffix_ingest_keep, (1, 1, 1), (32, 1, 1), 0, st, &mut args) }
    }

    /// Query GPU `SuffixIndex` for up to `max_draft` continuation tokens (`16/6/3/2`-gram).
    /// Always updates `d_sfx`'s internal outputs (`suffix_out_toks_ptr` / `len` / `order`) and optionally
    /// copies to non-zero `d_out_toks_or_zero`, `d_out_len_or_zero`, `d_out_order_or_zero`.
    #[allow(clippy::too_many_arguments)]
    pub fn suffix_query(
        &self,
        mut d_sfx: u64,
        mut max_draft: i32,
        mut d_out_toks_or_zero: u64,
        mut d_out_len_or_zero: u64,
        mut d_out_order_or_zero: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut d_sfx),
            arg(&mut max_draft),
            arg(&mut d_out_toks_or_zero),
            arg(&mut d_out_len_or_zero),
            arg(&mut d_out_order_or_zero),
        ];
        unsafe { launch(self.k_suffix_query, (1, 1, 1), (32, 1, 1), 0, st, &mut args) }
    }

    /// Build topo-sorted hybrid verify tree (`N in {8, 12, 16}`) in 1 CTA from `root_tok`, `mtp_top3`, and
    /// `sfx_toks`/`sfx_len`/`sfx_order`, populating `d_verify_tok_ids` & `d_ctrl->tree_parents`/`tree_anc_mask`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_hybrid_tree(
        &self,
        mut n: i32,
        mut d_root_tok_or_zero: u64,
        mut d_mtp_top3_ids: u64,
        mut d_mtp_top3_vals: u64,
        mut k_mtp: i32,
        mut d_sfx_toks_or_zero: u64,
        mut d_sfx_len_or_zero: u64,
        mut d_sfx_order_or_zero: u64,
        mut d_fork0_cont_or_zero: u64,
        mut d_verify_tok_ids: u64,
        mut d_ctrl: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut n),
            arg(&mut d_root_tok_or_zero),
            arg(&mut d_mtp_top3_ids),
            arg(&mut d_mtp_top3_vals),
            arg(&mut k_mtp),
            arg(&mut d_sfx_toks_or_zero),
            arg(&mut d_sfx_len_or_zero),
            arg(&mut d_sfx_order_or_zero),
            arg(&mut d_fork0_cont_or_zero),
            arg(&mut d_verify_tok_ids),
            arg(&mut d_ctrl),
        ];
        unsafe { launch(self.k_build_hybrid_tree, (1, 1, 1), (32, 1, 1), 0, st, &mut args) }
    }

    /// 1-CTA exact DP longest-path greedy tree verification (`k_tree_accept`):
    /// updates `d_ctrl->n_keep`, `d_ctrl->compact_offs`, `d_ctrl->next_root_tok`, and writes accepted
    /// tokens to mapped `h_step_out_dev_or_zero` (and optionally `d_accepted_toks_or_zero`).
    #[allow(clippy::too_many_arguments)]
    pub fn tree_accept(
        &self,
        mut d_verify_tok_ids: u64,
        mut d_target_argmax: u64,
        mut n: i32,
        mut d_ctrl: u64,
        mut h_step_out_dev_or_zero: u64,
        mut d_accepted_toks_or_zero: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        let mut args = [
            arg(&mut d_verify_tok_ids),
            arg(&mut d_target_argmax),
            arg(&mut n),
            arg(&mut d_ctrl),
            arg(&mut h_step_out_dev_or_zero),
            arg(&mut d_accepted_toks_or_zero),
        ];
        unsafe { launch(self.k_tree_accept, (1, 1, 1), (32, 1, 1), 0, st, &mut args) }
    }
}

const VHEAD_DRAFT_CAND_STRIDE: i32 = 2176;

#[derive(Clone, Copy)]
struct VheadScratchLayout {
    max_surv: i32,
    ub: u64,
    surv_idx: u64,
    surv_cnt: u64,
    p_pos: u64,
    p_neg: u64,
    xs: u64,
    seed_pack: u64,
    max_lb: u64,
    part_ctr: u64,
    thresh: u64,
    best_pack: u64,
    seed_buckets: u64,
    part_v3: u64,
    part_i3: u64,
    xq1: u64,
    xq2: u64,
    total_bytes: usize,
}

impl VheadScratchLayout {
    #[inline]
    fn new(max_n: usize, vocab_size: usize, dim: usize, base: u64) -> Self {
        let al = |sz: usize| (sz + 255) & !255;
        let mn = max_n.clamp(1, 16);
        let ng = dim / 64;
        let max_surv = vocab_size.min(65536);

        let b_ub = al(mn * vocab_size.max(VHEAD_DRAFT_CAND_STRIDE as usize) * 4);
        let b_sidx = al(mn * max_surv.max(VHEAD_DRAFT_CAND_STRIDE as usize) * 4);
        let b_scnt = al(mn * 4);
        let b_p = al(mn * ng * 4);
        let b_seed = al(mn * 8);
        let b_u32 = al(mn * 4);
        let b_thr = al(mn * 4);
        let b_best = al(mn * 8);
        let b_sbk = al(mn * 64 * 8);
        let b_pv3 = al(mn * 64 * 3 * 4);
        let b_pi3 = al(mn * 64 * 3 * 4);
        let b_xq = al(mn * dim);

        let mut cur = base;
        let mut take = |sz: usize| -> u64 {
            let p = cur;
            cur += sz as u64;
            p
        };

        let ub = take(b_ub);
        let surv_idx = take(b_sidx);
        let surv_cnt = take(b_scnt);
        let p_pos = take(b_p);
        let p_neg = take(b_p);
        let xs = take(b_p);
        let seed_pack = take(b_seed);
        let max_lb = take(b_u32);
        let part_ctr = take(b_u32);
        let thresh = take(b_thr);
        let best_pack = take(b_best);
        let seed_buckets = take(b_sbk);
        let part_v3 = take(b_pv3);
        let part_i3 = take(b_pi3);
        let xq1 = take(b_xq);
        let xq2 = take(b_xq);

        Self {
            max_surv: max_surv as i32,
            ub,
            surv_idx,
            surv_cnt,
            p_pos,
            p_neg,
            xs,
            seed_pack,
            max_lb,
            part_ctr,
            thresh,
            best_pack,
            seed_buckets,
            part_v3,
            part_i3,
            xq1,
            xq2,
            total_bytes: (cur - base) as usize,
        }
    }
}

/// Exact scratch byte requirement for `vhead_bitplane_argmax` and `vhead_bitplane_draft_top3`
/// (`max_n` clamped to `1..=16`). Callers can alias this inside `d_stage_scratch`.
pub fn vhead_bitplane_scratch_bytes(max_n: usize, vocab_size: usize, dim: usize) -> usize {
    VheadScratchLayout::new(max_n, vocab_size, dim, 0).total_bytes
}

/// Minimal scratch byte requirement when using ONLY shortlist `vhead_bitplane_draft_top3`.
pub fn vhead_draft_top3_shortlist_scratch_bytes(max_n: usize, dim: usize) -> usize {
    VheadScratchLayout::new(max_n, VHEAD_DRAFT_CAND_STRIDE as usize, dim, 0).total_bytes
}

/// Total contiguous device byte size of `GpuSuffixIndex` (`ring_tokens[32768]` + `16/6/4/3/2/1`-gram tables = `8,520,192` bytes).
pub const SUFFIX_INDEX_BYTES: usize = 512
    + 32768 * 4
    + 65536 * (4 + 4 + 4 + 8 + 4) * 4
    + 65536 * 5 * 4
    + 65536 * 2 * 4
    + 65536 * 4;

pub const fn suffix_index_bytes() -> usize {
    SUFFIX_INDEX_BYTES
}

#[inline]
pub const fn suffix_out_len_ptr(d_sfx: u64) -> u64 {
    d_sfx + 4
}

#[inline]
pub const fn suffix_out_order_ptr(d_sfx: u64) -> u64 {
    d_sfx + 8
}

#[inline]
pub const fn suffix_out_toks_ptr(d_sfx: u64) -> u64 {
    d_sfx + 16
}

/// Device-resident GPU SuffixIndex (`ring_tokens[32768]` + `16/6/4/3/2`-gram hash tables, `~7.38 MiB`).
pub struct GpuSuffixIndex {
    buf: DevBuf<u8>,
}

impl GpuSuffixIndex {
    pub fn alloc(k: &Rdna4Kernels, st: &HipStream) -> Result<Self, HipError> {
        let buf = DevBuf::<u8>::alloc(SUFFIX_INDEX_BYTES)?;
        k.suffix_index_reset(buf.as_u64(), st)?;
        Ok(Self { buf })
    }

    pub const fn bytes() -> usize {
        SUFFIX_INDEX_BYTES
    }

    pub fn as_u64(&self) -> u64 {
        self.buf.as_u64()
    }

    pub fn ring_len_ptr(&self) -> u64 {
        self.buf.as_u64()
    }

    pub fn out_len_ptr(&self) -> u64 {
        suffix_out_len_ptr(self.buf.as_u64())
    }

    pub fn out_order_ptr(&self) -> u64 {
        suffix_out_order_ptr(self.buf.as_u64())
    }

    pub fn out_toks_ptr(&self) -> u64 {
        suffix_out_toks_ptr(self.buf.as_u64())
    }

    pub fn reset(&self, k: &Rdna4Kernels, st: &HipStream) -> Result<(), HipError> {
        k.suffix_index_reset(self.buf.as_u64(), st)
    }

    pub fn ingest_tokens(
        &self,
        k: &Rdna4Kernels,
        d_toks: u64,
        d_keep_or_zero: u64,
        n_or_max_n: i32,
        st: &HipStream,
    ) -> Result<(), HipError> {
        k.suffix_ingest_tokens(self.buf.as_u64(), d_toks, d_keep_or_zero, n_or_max_n, st)
    }

    pub fn query(
        &self,
        k: &Rdna4Kernels,
        max_draft: i32,
        d_out_toks_or_zero: u64,
        d_out_len_or_zero: u64,
        d_out_order_or_zero: u64,
        st: &HipStream,
    ) -> Result<(), HipError> {
        k.suffix_query(
            self.buf.as_u64(),
            max_draft,
            d_out_toks_or_zero,
            d_out_len_or_zero,
            d_out_order_or_zero,
            st,
        )
    }
}

impl Drop for Rdna4Kernels {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = hipModuleUnload(self.module);
            }
            self.module = ptr::null_mut();
        }
    }
}
