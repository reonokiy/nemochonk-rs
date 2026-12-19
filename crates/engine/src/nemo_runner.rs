//! Full GPU (RDNA4) + CPU (Zen 5 AVX-512) NemoChonk inference engine implementation.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use cpu_kernels::{CpuExpertEntryMeta, CpuExpertPool, CpuExpertPoolConfig, CpuExpertSourceMeta};
use gpu_kernels::{
    mqa_partial_floats, pack_f32_to_bf16x2_inplace, pack_tree_anc_masks_u16_u64x4,
    pack_tree_parents_u64x2, pack_u8_path_u64, repack_s8k_bitplane_inplace,
    repack_sk_expert_w32, repack_sk_matrix_w32_inplace, vhead_bitplane_scratch_bytes,
    AttnCompactLayerDesc, DevBuf, DevStepCtrl, GdpReplayLayerDesc, GpuActiveGroup,
    GpuExpertDescDev, GpuSuffixIndex, GroupedMoeBuffers, HipDevice, HipEvent, HipGraphExec,
    HipStream, LogitCand, MoeWmmaTile, PagedKvF32Ptrs, PagedKvPtrs, PinnedMappedBuf,
    Rdna4Kernels, RegisteredMappedHost, SkQ8ActScratch, WeightFmt,
};
use strata_core::{
    load_routing_profile_checked, parse_manifest, save_routing_profile, BlockSpec, NemoManifest,
    RoutingProfile, StrataExpertEntry, StrataReader, WFmt,
};

use crate::engine::{
    DynamicDepthCtrl, EngineApi, EngineOpts, EngineStats, GenStats, DEFAULT_AUTO_MAX_MTP_DEPTH,
    DEFAULT_MTP_MARGIN_THRESH, DOORBELL_SLOTS, MAX_DOORBELL_TC, MAX_MTP_DEPTH,
    MAX_PREFILL_DOORBELL_TC, MAX_SPEC_BATCH, PREFILL_DOORBELL_SLOTS,
};
use crate::paged_kv::{KvLayerShape, KvPagePtrs, PagedKvDirectory, KV_PAGE_SIZE};
use crate::paths::{candidate_mtp_paths, candidate_routing_paths};
use crate::placement::{align64, plan_joint_vram_placement, ExpertFootprint, ExpertOrder, PlacementRequest};
use crate::sampling::{
    build_truncated_dist, lkm_verify_drafts, sample_top256, SampleParams, TruncatedDist,
};
use crate::shortlist::{ExtraVocabTracker, MAX_EXTRA_VOCAB_IDS};

#[inline]
fn count_moe_hits_raw(
    record_routing: bool,
    routing_counts: &mut [Vec<u64>],
    moe_idx: usize,
    h_idx: &[i32],
    descs: &[GpuExpertDescDev],
) -> u64 {
    let n_exp = descs.len();
    let mut hits = 0u64;
    if record_routing && moe_idx < routing_counts.len() {
        let row = &mut routing_counts[moe_idx];
        for &e in h_idx {
            if e >= 0 && (e as usize) < n_exp {
                let eu = e as usize;
                hits += descs[eu].resident as u64;
                row[eu] += 1;
            }
        }
    } else {
        for &e in h_idx {
            if e >= 0 && (e as usize) < n_exp {
                hits += descs[e as usize].resident as u64;
            }
        }
    }
    hits
}

#[inline]
fn to_gpu_fmt(f: WFmt) -> WeightFmt {
    WeightFmt::from_i32(f as i32).expect("WFmt maps 1:1 to WeightFmt")
}

fn read_mem_available_bytes() -> u64 {
    let Ok(txt) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<u64>() {
                    return kb.saturating_mul(1024);
                }
            }
        }
    }
    0
}

#[inline]
fn use_two_term(opts: &EngineOpts, fmt: WeightFmt) -> bool {
    opts.hi_precision
        || (opts.full_mtp_vocab && fmt == WeightFmt::S8K)
        || (fmt == WeightFmt::S8K && !opts.s8k_1term)
}

#[inline]
fn use_two_term_m(opts: &EngineOpts, fmt: WeightFmt, m: usize) -> bool {
    if opts.hi_precision || (opts.full_mtp_vocab && fmt == WeightFmt::S8K) {
        return true;
    }
    if fmt == WeightFmt::S8K {
        return !(opts.s8k_1term || (opts.s8k_1term_prefill && m > 8));
    }
    false
}

#[inline]
fn check_hip(code: gpu_kernels::ffi::hipError_t, ctx: &str) -> Result<(), String> {
    if code == gpu_kernels::ffi::HIP_SUCCESS {
        Ok(())
    } else {
        Err(format!("HIP error {code} in {ctx}"))
    }
}

fn wait_doorbell_seq(h_seq_ptr: *const u64, target: u64, stream: &HipStream) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    let atom = unsafe { &*(h_seq_ptr as *const AtomicU64) };
    let mut spins = 0u32;
    while atom.load(Ordering::Acquire) < target {
        std::hint::spin_loop();
        spins = spins.wrapping_add(1);
        if (spins & 0xFFFFF) == 0 {
            match stream.query() {
                Ok(_) => {}
                Err(e) => return Err(format!("HIP stream error while waiting doorbell: {e}")),
            }
        }
    }
    Ok(())
}

pub fn cmd_info(model_path: &str) -> i32 {
    let rd = match StrataReader::open(model_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("open error: {e}");
            return 1;
        }
    };
    let man = match parse_manifest(rd.manifest_json(), true) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("manifest error: {e}");
            return 1;
        }
    };
    println!(
        "arch={} format={} expert_fmt={} expert_xform={} trunk_xform={} blocks={} moe_layers={} \
         experts={} dim={} vocab={} trunk_tensors={}",
        man.arch,
        man.format,
        man.expert_fmt,
        man.expert_xform,
        man.trunk_xform,
        man.blocks.len(),
        man.n_moe_layers,
        man.n_experts_per_layer,
        man.c.dim,
        man.c.vocab_size,
        man.trunk.len()
    );
    0
}

struct DevTensor {
    ptr: u64,
    _byte_len: usize,
    _owner: Arc<DevBuf<u8>>,
    fmt: WeightFmt,
    rows: i64,
    cols: i64,
    w32: bool,
    bf16x2: bool,
    bitplane: bool,
}

impl DevTensor {
    #[inline]
    fn ptr(&self) -> u64 {
        self.ptr
    }
}

struct HostEmbeddings {
    _raw_backing: Vec<u8>,
    slice_ptr: *const u8,
    byte_len: usize,
    fmt: WeightFmt,
    vocab: usize,
    dim: usize,
    _registered: Option<RegisteredMappedHost>,
    mapped_dev_ptr: u64,
    w32: bool,
}

unsafe impl Send for HostEmbeddings {}
unsafe impl Sync for HostEmbeddings {}

impl HostEmbeddings {
    fn from_sec1(
        sec1_slice: &[u8],
        fmt: WeightFmt,
        vocab: usize,
        dim: usize,
        allow_w32: bool,
    ) -> Self {
        let len = sec1_slice.len();
        // Pad to full 4 KiB page boundaries exclusively owned by `_raw_backing` so
        // `hipHostRegister(..., hipHostRegisterMapped)` never overlaps adjacent heap objects.
        let mut backing = vec![0u8; len + 8192];
        let base_addr = backing.as_ptr() as usize;
        let aligned_addr = (base_addr + 4095) & !4095usize;
        let off = aligned_addr - base_addr;
        backing[off..off + len].copy_from_slice(sec1_slice);
        let mut w32 = false;
        if allow_w32 && fmt == WeightFmt::S8K && vocab % 8 == 0 && dim % 256 == 0 {
            w32 = repack_sk_matrix_w32_inplace(fmt, &mut backing[off..off + len], vocab, dim);
        }
        let slice_ptr = unsafe { backing.as_ptr().add(off) };
        let aligned_reg_len = ((len + 4095) & !4095usize).max(4096);
        let registered = unsafe { RegisteredMappedHost::register(slice_ptr, aligned_reg_len) }.ok();
        let mapped_dev_ptr = registered.as_ref().map(|r| r.dev_ptr()).unwrap_or(0);
        if w32 && mapped_dev_ptr == 0 {
            backing[off..off + len].copy_from_slice(sec1_slice);
            w32 = false;
        }
        Self {
            _raw_backing: backing,
            slice_ptr,
            byte_len: len,
            fmt,
            vocab,
            dim,
            _registered: registered,
            mapped_dev_ptr,
            w32,
        }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.slice_ptr, self.byte_len) }
    }

    fn decode_host(&self, ids: &[i32], dst: &mut [f32]) {
        cpu_kernels::decode_embedding_rows(
            self.as_slice(),
            self.fmt as i32,
            self.vocab,
            self.dim,
            ids,
            dst,
        );
    }
}

struct KvPageAlloc {
    _k_q_or_f32: DevBuf<u8>,
    _k_s: Option<DevBuf<f32>>,
    _v_q_or_f32: DevBuf<u8>,
    _v_s: Option<DevBuf<f32>>,
    _idxk_q_or_f32: DevBuf<u8>,
    _idxk_s: Option<DevBuf<f32>>,
}

struct GpuPagedKvLayer {
    dir: PagedKvDirectory,
    pages: Vec<KvPageAlloc>,
    d_kq_tbl: DevBuf<u64>,
    d_ks_tbl: DevBuf<u64>,
    d_vq_tbl: DevBuf<u64>,
    d_vs_tbl: DevBuf<u64>,
    d_ikq_tbl: DevBuf<u64>,
    d_iks_tbl: DevBuf<u64>,
}

impl GpuPagedKvLayer {
    fn new(shape: KvLayerShape) -> Result<Self, String> {
        let max_pages = shape.max_pages().max(1);
        let dir = PagedKvDirectory::new(shape);
        let alloc_u64 = || {
            DevBuf::<u64>::alloc_zeroed(max_pages).map_err(|e| format!("KV page table alloc: {e}"))
        };
        Ok(Self {
            dir,
            pages: Vec::with_capacity(max_pages),
            d_kq_tbl: alloc_u64()?,
            d_ks_tbl: alloc_u64()?,
            d_vq_tbl: alloc_u64()?,
            d_vs_tbl: alloc_u64()?,
            d_ikq_tbl: alloc_u64()?,
            d_iks_tbl: alloc_u64()?,
        })
    }

    fn ensure_pages(&mut self, end_pos: usize) -> Result<usize, String> {
        let pages_vec = &mut self.pages;
        let new_cnt = self.dir.ensure_pages(end_pos, |_, sh| {
            let (kq, ks, vq, vs, ks_ptr, vs_ptr) = if sh.fp8_kv {
                let kq = DevBuf::<u8>::alloc(KV_PAGE_SIZE * sh.kv_dim)
                    .map_err(|e| format!("KV page Kq alloc: {e}"))?;
                let ks = DevBuf::<f32>::alloc(KV_PAGE_SIZE * sh.kv_ng())
                    .map_err(|e| format!("KV page Ks alloc: {e}"))?;
                let vq = DevBuf::<u8>::alloc(KV_PAGE_SIZE * sh.kv_dim)
                    .map_err(|e| format!("KV page Vq alloc: {e}"))?;
                let vs = DevBuf::<f32>::alloc(KV_PAGE_SIZE * sh.kv_ng())
                    .map_err(|e| format!("KV page Vs alloc: {e}"))?;
                let ks_p = ks.as_u64();
                let vs_p = vs.as_u64();
                (kq, Some(ks), vq, Some(vs), ks_p, vs_p)
            } else {
                let k = DevBuf::<u8>::alloc(KV_PAGE_SIZE * sh.kv_dim * 4)
                    .map_err(|e| format!("KV page Kf32 alloc: {e}"))?;
                let v = DevBuf::<u8>::alloc(KV_PAGE_SIZE * sh.kv_dim * 4)
                    .map_err(|e| format!("KV page Vf32 alloc: {e}"))?;
                (k, None, v, None, 0u64, 0u64)
            };

            let (ikq, iks, iks_ptr) = if sh.fp8_idx {
                let ikq = DevBuf::<u8>::alloc(KV_PAGE_SIZE * sh.dsa_hdim)
                    .map_err(|e| format!("DSA page IdxKq alloc: {e}"))?;
                let iks = DevBuf::<f32>::alloc(KV_PAGE_SIZE * sh.idx_ng())
                    .map_err(|e| format!("DSA page IdxKs alloc: {e}"))?;
                let p = iks.as_u64();
                (ikq, Some(iks), p)
            } else {
                let ik = DevBuf::<u8>::alloc(KV_PAGE_SIZE * sh.dsa_hdim * 4)
                    .map_err(|e| format!("DSA page IdxKf32 alloc: {e}"))?;
                (ik, None, 0u64)
            };

            let ptrs = KvPagePtrs {
                k_q_or_f32: kq.as_u64(),
                k_s: ks_ptr,
                v_q_or_f32: vq.as_u64(),
                v_s: vs_ptr,
                idxk_q_or_f32: ikq.as_u64(),
                idxk_s: iks_ptr,
            };
            pages_vec.push(KvPageAlloc {
                _k_q_or_f32: kq,
                _k_s: ks,
                _v_q_or_f32: vq,
                _v_s: vs,
                _idxk_q_or_f32: ikq,
                _idxk_s: iks,
            });
            Ok::<KvPagePtrs, String>(ptrs)
        })?;

        if self.dir.dirty_table {
            let n = self.dir.allocated_pages;
            self.d_kq_tbl
                .copy_from_host_at(0, &self.dir.k_q_or_f32_pages[..n])
                .map_err(|e| format!("KV table sync kq: {e}"))?;
            self.d_vq_tbl
                .copy_from_host_at(0, &self.dir.v_q_or_f32_pages[..n])
                .map_err(|e| format!("KV table sync vq: {e}"))?;
            self.d_ikq_tbl
                .copy_from_host_at(0, &self.dir.idxk_q_or_f32_pages[..n])
                .map_err(|e| format!("KV table sync ikq: {e}"))?;
            if self.dir.shape.fp8_kv {
                self.d_ks_tbl
                    .copy_from_host_at(0, &self.dir.k_s_pages[..n])
                    .map_err(|e| format!("KV table sync ks: {e}"))?;
                self.d_vs_tbl
                    .copy_from_host_at(0, &self.dir.v_s_pages[..n])
                    .map_err(|e| format!("KV table sync vs: {e}"))?;
            }
            if self.dir.shape.fp8_idx {
                self.d_iks_tbl
                    .copy_from_host_at(0, &self.dir.idxk_s_pages[..n])
                    .map_err(|e| format!("KV table sync iks: {e}"))?;
            }
            self.dir.dirty_table = false;
        }
        Ok(new_cnt)
    }

    #[inline]
    fn kv_fp8_ptrs(&self) -> PagedKvPtrs {
        PagedKvPtrs {
            k_q_pages: self.d_kq_tbl.as_u64(),
            k_s_pages: self.d_ks_tbl.as_u64(),
            v_q_pages: self.d_vq_tbl.as_u64(),
            v_s_pages: self.d_vs_tbl.as_u64(),
        }
    }

    #[inline]
    fn kv_f32_ptrs(&self) -> PagedKvF32Ptrs {
        PagedKvF32Ptrs {
            k_pages: self.d_kq_tbl.as_u64(),
            v_pages: self.d_vq_tbl.as_u64(),
        }
    }
}

struct GdpDev {
    attn_r: usize,
    attn_w: usize,
    attn_ret: usize,
    attn_norm: usize,
    stacked_qkvobd: Option<DevTensor>,
    wq: usize,
    wk: usize,
    wv: usize,
    wo_gate: usize,
    w_beta: usize,
    w_decay: usize,
    wo: usize,
    q_conv: usize,
    k_conv: usize,
    v_conv: usize,
    a_log: usize,
    dt_bias: usize,
    o_norm: usize,
    d_conv_q: u64,
    d_conv_k: u64,
    d_conv_v: u64,
    d_s: u64,
    off_conv_q_bytes: u64,
    off_conv_k_bytes: u64,
    off_conv_v_bytes: u64,
    off_s_bytes: u64,
}

struct AttnDev {
    attn_r: usize,
    attn_w: usize,
    attn_ret: usize,
    attn_norm: usize,
    stacked_qkvk: Option<DevTensor>,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    idx_q_norm_w: usize,
    idx_q_norm_b: usize,
    idx_wq_b: usize,
    idx_wk: usize,
    idx_k_norm_w: usize,
    idx_k_norm_b: usize,
    idx_weights_proj: usize,
    kv: GpuPagedKvLayer,
}

struct DenseFfnDev {
    ffn_r: usize,
    ffn_w: usize,
    ffn_ret: usize,
    ffn_norm: usize,
    w1: usize,
    w2: usize,
}

struct MoeDev {
    sc_r: usize,
    sc_norm: usize,
    gate: usize,
    router_biases: usize,
    down_proj: usize,
    routed_norm: usize,
    up_proj: usize,
    ffn_r: usize,
    ffn_w: usize,
    ffn_ret: usize,
    ffn_norm: usize,
    sh_w1: usize,
    sh_w2: usize,
    d_descs: DevBuf<GpuExpertDescDev>,
    h_descs: Vec<GpuExpertDescDev>,
    n_gpu_resident: usize,
    d_descs_decode: Option<DevBuf<GpuExpertDescDev>>,
    h_descs_decode: Vec<GpuExpertDescDev>,
    n_decode_gpu_resident: usize,
    decode_w32_layout: bool,
    exp_fmt: WeightFmt,
    w32_layout: bool,
}

struct MtpLayerDev {
    attn_norm: usize,
    stacked_qkvk: Option<DevTensor>,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    idx_q_norm_w: usize,
    idx_q_norm_b: usize,
    idx_wq_b: usize,
    idx_wk: usize,
    idx_k_norm_w: usize,
    idx_k_norm_b: usize,
    idx_weights_proj: usize,
    kv: GpuPagedKvLayer,
    sc_norm: Option<usize>,
    gate: usize,
    router_biases: usize,
    down_proj: usize,
    routed_norm: usize,
    up_proj: usize,
    ffn_norm: usize,
    sh_w1: usize,
    sh_w2: usize,
    d_descs: DevBuf<GpuExpertDescDev>,
    h_descs: Vec<GpuExpertDescDev>,
    n_gpu_resident: usize,
    exp_fmt: WeightFmt,
    w32_layout: bool,
}

fn try_stack_manifest_tensors(
    man: &NemoManifest,
    names: &[String],
    expected_cols: i64,
    sec1: &[u8],
    consumed: &mut std::collections::HashSet<String>,
    allow_w32: bool,
) -> Result<Option<DevTensor>, String> {
    let mut common_fmt: Option<WFmt> = None;
    let mut total_rows = 0i64;
    let mut total_bytes = 0u64;
    for name in names {
        let Some(ti) = man.find_trunk(name) else {
            return Ok(None);
        };
        if ti.cols() != expected_cols
            || ti.rows() <= 0
            || ti.off + ti.bytes > sec1.len() as u64
            || ti.fmt == WFmt::Q8Row
        {
            return Ok(None);
        }
        match common_fmt {
            None => common_fmt = Some(ti.fmt),
            Some(cf) if cf != ti.fmt => return Ok(None),
            _ => {}
        }
        total_rows += ti.rows();
        total_bytes += ti.bytes;
    }
    let Some(cf) = common_fmt else {
        return Ok(None);
    };
    let gpu_fmt = to_gpu_fmt(cf);
    let can_w32 =
        allow_w32 && gpu_fmt == WeightFmt::S8K && total_rows % 8 == 0 && expected_cols % 256 == 0;
    let (buf, w32) = if can_w32 {
        let mut host = vec![0u8; total_bytes as usize];
        let mut off = 0usize;
        for name in names {
            let ti = man.find_trunk(name).unwrap();
            let s = ti.off as usize;
            let e = s + ti.bytes as usize;
            host[off..off + ti.bytes as usize].copy_from_slice(&sec1[s..e]);
            off += ti.bytes as usize;
            consumed.insert(name.clone());
        }
        let w32 = repack_sk_matrix_w32_inplace(
            gpu_fmt,
            &mut host,
            total_rows as usize,
            expected_cols as usize,
        );
        let buf = DevBuf::from_slice(&host)
            .map_err(|e| format!("H2D stacked w32 tensor: {e}"))?;
        (buf, w32)
    } else {
        let mut buf = DevBuf::<u8>::alloc(total_bytes as usize)
            .map_err(|e| format!("GPU alloc stacked tensor: {e}"))?;
        let mut off = 0usize;
        for name in names {
            let ti = man.find_trunk(name).unwrap();
            let s = ti.off as usize;
            let e = s + ti.bytes as usize;
            buf.copy_from_host_at(off, &sec1[s..e])
                .map_err(|er| format!("H2D stacked tensor {name}: {er}"))?;
            off += ti.bytes as usize;
            consumed.insert(name.clone());
        }
        (buf, false)
    };
    let byte_len = total_bytes as usize;
    Ok(Some(DevTensor {
        ptr: buf.as_u64(),
        _byte_len: byte_len,
        _owner: Arc::new(buf),
        fmt: gpu_fmt,
        rows: total_rows,
        cols: expected_cols,
        w32,
        bf16x2: false,
        bitplane: false,
    }))
}

fn upload_trunk_tensors(
    man: &NemoManifest,
    sec1: &[u8],
    consumed: &std::collections::HashSet<String>,
    skip_emb: bool,
    use_bf16x2_gate: bool,
    allow_pack: bool,
    allow_bitplane: bool,
) -> Result<(Vec<DevTensor>, HashMap<String, usize>, Option<HostEmbeddings>, u64), String> {
    let mut index = HashMap::with_capacity(man.trunk.len());
    let mut emb_out = None;
    let mut ram_used = 0u64;
    let mut w32_scratch = Vec::<u8>::new();
    let mut arena_host = Vec::<u8>::new();
    let mut pending: Vec<(String, usize, usize, WeightFmt, i64, i64, bool, bool, bool)> =
        Vec::with_capacity(man.trunk.len());

    for ti in man.trunk.values() {
        let end = ti.off + ti.bytes;
        if end > sec1.len() as u64 {
            return Err(format!("Trunk tensor out of Section 1 bounds: {}", ti.name));
        }
        let slice = &sec1[ti.off as usize..end as usize];
        if skip_emb && ti.name == "tok_embeddings.weight" {
            let vocab = ti.rows() as usize;
            let dim = ti.cols() as usize;
            ram_used += slice.len() as u64;
            emb_out = Some(HostEmbeddings::from_sec1(
                slice,
                to_gpu_fmt(ti.fmt),
                vocab,
                dim,
                allow_pack,
            ));
            continue;
        }
        if consumed.contains(&ti.name) {
            continue;
        }
        let gpu_fmt = to_gpu_fmt(ti.fmt);
        let is_router_gate = !ti.name.ends_with("wo_gate.weight") && ti.name.ends_with(".gate.weight");
        let is_output_bitplane = allow_bitplane
            && allow_pack
            && skip_emb
            && ti.name == "output.weight"
            && gpu_fmt == WeightFmt::S8K
            && ti.rows() > 0
            && ti.rows() % 16 == 0
            && ti.cols() > 0
            && ti.cols() % 256 == 0;
        let (bytes_ref, w32, bf16x2, bitplane): (&[u8], bool, bool, bool) = if is_output_bitplane {
            w32_scratch.resize(slice.len(), 0);
            w32_scratch.copy_from_slice(slice);
            let bp_ok = repack_s8k_bitplane_inplace(
                &mut w32_scratch,
                ti.rows() as usize,
                ti.cols() as usize,
            );
            if !bp_ok {
                return Err(format!("repack_s8k_bitplane_inplace failed on {}", ti.name));
            }
            (&w32_scratch, false, false, true)
        } else if allow_pack && gpu_fmt == WeightFmt::S8K && ti.rows() > 0 && ti.rows() % 8 == 0 && ti.cols() > 0 && ti.cols() % 256 == 0 {
            w32_scratch.resize(slice.len(), 0);
            w32_scratch.copy_from_slice(slice);
            let ok = repack_sk_matrix_w32_inplace(
                gpu_fmt,
                &mut w32_scratch,
                ti.rows() as usize,
                ti.cols() as usize,
            );
            (&w32_scratch, ok, false, false)
        } else if use_bf16x2_gate
            && gpu_fmt == WeightFmt::F32
            && is_router_gate
            && ti.rows() >= 16
            && ti.cols() >= 64
            && (ti.cols() % 16) == 0
        {
            w32_scratch.resize(slice.len(), 0);
            w32_scratch.copy_from_slice(slice);
            let ok = pack_f32_to_bf16x2_inplace(
                &mut w32_scratch,
                ti.rows() as usize,
                ti.cols() as usize,
            );
            (&w32_scratch[..slice.len()], false, ok, false)
        } else {
            (slice, false, false, false)
        };
        let off = (arena_host.len() + 255) & !255usize;
        arena_host.resize(off + bytes_ref.len(), 0);
        arena_host[off..off + bytes_ref.len()].copy_from_slice(bytes_ref);
        pending.push((
            ti.name.clone(),
            off,
            bytes_ref.len(),
            gpu_fmt,
            ti.rows(),
            ti.cols(),
            w32,
            bf16x2,
            bitplane,
        ));
    }

    if arena_host.is_empty() {
        arena_host.resize(256, 0);
    }
    let owner = Arc::new(
        DevBuf::from_slice(&arena_host).map_err(|e| format!("H2D trunk arena: {e}"))?,
    );
    let base = owner.as_u64();
    let mut tensors = Vec::with_capacity(pending.len());
    for (name, off, byte_len, fmt, rows, cols, w32, bf16x2, bitplane) in pending {
        let idx = tensors.len();
        tensors.push(DevTensor {
            ptr: base + off as u64,
            _byte_len: byte_len,
            _owner: Arc::clone(&owner),
            fmt,
            rows,
            cols,
            w32,
            bf16x2,
            bitplane,
        });
        index.insert(name, idx);
    }

    Ok((tensors, index, emb_out, ram_used))
}

fn lookup_tensor(index: &HashMap<String, usize>, name: &str) -> Result<usize, String> {
    index
        .get(name)
        .copied()
        .ok_or_else(|| format!("missing GPU trunk tensor '{name}'"))
}

fn to_cpu_meta(dir: &[StrataExpertEntry]) -> Vec<CpuExpertEntryMeta> {
    dir.iter()
        .map(|e| CpuExpertEntryMeta {
            expert_id: e.expert_id,
            gu_code_id: e.gu_code_id,
            dn_code_id: e.dn_code_id,
            body_offset: e.body_offset,
            body_bytes: e.body_bytes,
            dn_offset: e.dn_offset,
            aux_offsets: e.aux_offsets,
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum ProfStage {
    TrunkS8k = 0,
    MoeProGate = 1,
    GpuMoe = 2,
    CpuMoeWait = 3,
    GdpScan = 4,
    AttnDsa = 5,
    OutputHead = 6,
    MtpDraft = 7,
}

#[derive(Default)]
struct ProfAccum {
    stages_ms: [f64; 8],
    host_enqueue_ms: f64,
    launches: u64,
    chunks_or_steps: usize,
    tokens: usize,
    wall_ms: f64,
}

struct StageProfiler {
    enabled: bool,
    in_decode: bool,
    pool: Vec<(HipEvent, HipEvent)>,
    active: Vec<(usize, ProfStage, bool)>,
    prefill: ProfAccum,
    decode: ProfAccum,
    launches_cell: Cell<u64>,
}

impl StageProfiler {
    fn from_env() -> Self {
        let enabled = std::env::var("NEMO_PROFILE").ok().as_deref() == Some("1");
        Self {
            enabled,
            in_decode: false,
            pool: Vec::new(),
            active: Vec::new(),
            prefill: ProfAccum::default(),
            decode: ProfAccum::default(),
            launches_cell: Cell::new(0),
        }
    }

    fn reset_run(&mut self) {
        self.active.clear();
        self.in_decode = false;
        self.prefill = ProfAccum::default();
        self.decode = ProfAccum::default();
        self.launches_cell.set(0);
    }

    #[inline(always)]
    fn add_launches(&self, n: u64) {
        if self.enabled {
            self.launches_cell.set(self.launches_cell.get() + n);
        }
    }

    #[inline(always)]
    fn begin(&mut self, stage: ProfStage, stream: &HipStream) -> Option<usize> {
        if !self.enabled {
            return None;
        }
        let idx = self.active.len();
        if idx >= self.pool.len() {
            let Ok(s) = HipEvent::new() else { return None };
            let Ok(e) = HipEvent::new() else { return None };
            self.pool.push((s, e));
        }
        if self.pool[idx].0.record(stream).is_err() {
            return None;
        }
        self.active.push((idx, stage, self.in_decode));
        Some(idx)
    }

    #[inline(always)]
    fn end(&mut self, tok: Option<usize>, stream: &HipStream) {
        if !self.enabled {
            return;
        }
        if let Some(idx) = tok {
            let _ = self.pool[idx].1.record(stream);
        }
    }

    fn flush_synced(&mut self) {
        if !self.enabled {
            return;
        }
        let l = self.launches_cell.replace(0);
        if self.in_decode {
            self.decode.launches += l;
        } else {
            self.prefill.launches += l;
        }
        if self.active.is_empty() {
            return;
        }
        for &(idx, stg, is_dec) in &self.active {
            if let Ok(ms) = self.pool[idx].1.elapsed_ms(&self.pool[idx].0) {
                let dst = if is_dec {
                    &mut self.decode.stages_ms[stg as usize]
                } else {
                    &mut self.prefill.stages_ms[stg as usize]
                };
                *dst += ms as f64;
            }
        }
        self.active.clear();
    }

    fn flush_with_stream(&mut self, stream: &HipStream) {
        if !self.enabled {
            return;
        }
        if let Some(&(idx, _, _)) = self.active.last() {
            let _ = self.pool[idx].1.synchronize();
        } else {
            let _ = stream.synchronize();
        }
        self.flush_synced();
    }

    fn add_host_enqueue_ms(&mut self, ms: f64) {
        if !self.enabled {
            return;
        }
        if self.in_decode {
            self.decode.host_enqueue_ms += ms;
        } else {
            self.prefill.host_enqueue_ms += ms;
        }
    }

    fn print_report(&self, accepted_avg: f64) {
        if !self.enabled {
            return;
        }
        let fmt_acc = |tag: &str, a: &ProfAccum, extra: String| {
            eprintln!(
                "[nemo_profile] {tag} tok={} count={} wall={:.2}ms {} | trunk_s8k={:.2} moe_pro_gate={:.2} gpu_moe={:.2} cpu_moe_wait={:.2} gdp_scan={:.2} attn_dsa={:.2} output_head={:.2} mtp_draft={:.2} | host_enqueue_ms={:.2} launches={}",
                a.tokens,
                a.chunks_or_steps,
                a.wall_ms,
                extra,
                a.stages_ms[ProfStage::TrunkS8k as usize],
                a.stages_ms[ProfStage::MoeProGate as usize],
                a.stages_ms[ProfStage::GpuMoe as usize],
                a.stages_ms[ProfStage::CpuMoeWait as usize],
                a.stages_ms[ProfStage::GdpScan as usize],
                a.stages_ms[ProfStage::AttnDsa as usize],
                a.stages_ms[ProfStage::OutputHead as usize],
                a.stages_ms[ProfStage::MtpDraft as usize],
                a.host_enqueue_ms,
                a.launches,
            );
        };
        if self.prefill.tokens > 0 {
            fmt_acc(
                "PREFILL",
                &self.prefill,
                format!(
                    "tok/s={:.1}",
                    if self.prefill.wall_ms > 0.0 {
                        (self.prefill.tokens as f64) * 1000.0 / self.prefill.wall_ms
                    } else {
                        0.0
                    }
                ),
            );
        }
        if self.decode.chunks_or_steps > 0 {
            let per_step = self.decode.wall_ms / (self.decode.chunks_or_steps as f64);
            fmt_acc(
                "DECODE ",
                &self.decode,
                format!("per_step={per_step:.2}ms avg_accept={accepted_avg:.2}"),
            );
        }
    }
}

const TARGET_GRAPH_SEQ_OFFSET: u64 = 32;
const CPU_SFX_ORDERS: [usize; 4] = [16, 6, 4, 3];
const CPU_SFX_CAP: usize = 16_384;
const CPU_SFX_MASK: usize = CPU_SFX_CAP - 1;
const CPU_SFX_WINDOW: usize = 32_768;

struct CpuSuffixMatcher {
    buckets: Vec<[i32; 4]>,
    last_tokens: Vec<i32>,
    indexed_len: usize,
}

impl CpuSuffixMatcher {
    fn new(cap_hint: usize) -> Self {
        Self {
            buckets: vec![[-1i32; 4]; CPU_SFX_ORDERS.len() * CPU_SFX_CAP],
            last_tokens: Vec::with_capacity(cap_hint),
            indexed_len: 0,
        }
    }

    #[inline]
    fn hash_ngram(toks: &[i32]) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ (toks.len() as u64);
        for &t in toks {
            h = (h ^ (t as u32 as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 27;
        }
        h ^ (h >> 31)
    }

    fn reset(&mut self) {
        if self.indexed_len > 0 {
            self.buckets.fill([-1i32; 4]);
            self.last_tokens.clear();
            self.indexed_len = 0;
        }
    }

    fn sync(&mut self, ctx: &[i32]) {
        if self.indexed_len > 0
            && (ctx.len() < self.indexed_len
                || &ctx[..self.indexed_len] != &self.last_tokens[..self.indexed_len])
        {
            self.reset();
        }
        self.observe_tail(ctx);
    }

    fn observe_tail(&mut self, ctx: &[i32]) {
        if self.indexed_len >= ctx.len() {
            return;
        }
        for i in self.indexed_len..ctx.len() {
            for (ti, &ord) in CPU_SFX_ORDERS.iter().enumerate() {
                if i + 1 >= ord {
                    let h = (Self::hash_ngram(&ctx[i + 1 - ord..=i]) as usize) & CPU_SFX_MASK;
                    let b = &mut self.buckets[ti * CPU_SFX_CAP + h];
                    b[3] = b[2];
                    b[2] = b[1];
                    b[1] = b[0];
                    b[0] = i as i32;
                }
            }
        }
        self.last_tokens.extend_from_slice(&ctx[self.indexed_len..]);
        self.indexed_len = ctx.len();
    }

    fn query(&self, ctx: &[i32]) -> (usize, usize) {
        let n = ctx.len();
        if n <= 1 {
            return (0, 0);
        }
        let min_pos = n.saturating_sub(CPU_SFX_WINDOW);
        for (ti, &ord) in CPU_SFX_ORDERS.iter().enumerate() {
            if n <= ord {
                continue;
            }
            let tail = &ctx[n - ord..];
            let h = (Self::hash_ngram(tail) as usize) & CPU_SFX_MASK;
            let b = self.buckets[ti * CPU_SFX_CAP + h];
            let mut best_p: Option<usize> = None;
            for &raw_p in &b {
                if raw_p < 0 {
                    break;
                }
                let p = raw_p as usize;
                if p < min_pos || p + 1 < ord || p + 1 >= n {
                    continue;
                }
                if best_p.is_some_and(|bp| p <= bp) {
                    continue;
                }
                if &ctx[p + 1 - ord..=p] == tail {
                    best_p = Some(p);
                }
            }
            if let Some(p) = best_p {
                return (ord, (n - 1 - p).min(15));
            }
        }
        (0, 0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MtpGraphKey {
    pt_len: usize,
    k_mtp: usize,
    n_tree: usize,
    mtp_page_epoch: u64,
    mtp_s_bucket: usize,
    dense_window: bool,
    full_mtp_vocab: bool,
    extra_bucket: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TargetGraphKey {
    n_tree: usize,
    target_page_epoch: u64,
    target_s_bucket: usize,
    dense_window: bool,
}

pub struct NemoEngine {
    dev: HipDevice,
    k: Rdna4Kernels,
    stream: HipStream,
    d2h_stream: HipStream,
    ev_pack_ready: HipEvent,
    ev_d2h: HipEvent,
    ev_emb_h2d: HipEvent,

    man: NemoManifest,
    opts: EngineOpts,
    st: EngineStats,
    cur_pos: usize,
    trunk_fwht: bool,
    expert_fwht: bool,

    emb: HostEmbeddings,
    trunk: Vec<DevTensor>,
    t_readout_r: usize,
    t_final_norm: usize,
    t_output: usize,
    output_bitplane: bool,

    gdps: Vec<GdpDev>,
    attns: Vec<AttnDev>,
    dense_ffns: Vec<DenseFfnDev>,
    moes: Vec<MoeDev>,

    d_gdp_state: Option<DevBuf<f32>>,
    d_gdp_snap: Option<DevBuf<f32>>,
    d_gdp_proj_cache: Option<DevBuf<f32>>,
    gdp_state_floats: usize,
    gdp_proj_slot_floats: usize,

    live_tokens: Vec<i32>,
    ngram_ctx: Vec<i32>,
    cpu_sfx: CpuSuffixMatcher,
    live_mtp_valid: bool,
    live_mtp_pos: usize,
    live_mtp_pending_len: usize,
    gdp_state_dirty: bool,
    prof: StageProfiler,

    mtp_loaded: bool,
    mtp_tmax: usize,
    mtp_cur_pos: usize,
    mtp_trunk_fwht: bool,
    mtp_expert_fwht: bool,
    mtp_fp8_kv: bool,
    mtp_man: NemoManifest,
    mtp_trunk: Vec<DevTensor>,
    t_mtp_norm_e: usize,
    t_mtp_norm_h: usize,
    t_mtp_linear: usize,
    t_mtp_norm: usize,
    mtp_layers: Vec<MtpLayerDev>,
    d_sfx: Option<GpuSuffixIndex>,
    sfx_in_sync: bool,
    target_kv_page_epoch: u64,
    mtp_kv_page_epoch: u64,
    mtp_graphs: HashMap<MtpGraphKey, HipGraphExec>,
    target_graphs: HashMap<TargetGraphKey, HipGraphExec>,
    capturing_graph: bool,

    _d_expert_arena: Option<DevBuf<u8>>,
    _h_warm_expert_arena: Option<PinnedMappedBuf<u8>>,
    _h_mtp_mapped_arena: Option<PinnedMappedBuf<u8>>,
    use_ptr64_moe_arena: bool,
    mtp_use_ptr64: bool,
    prefill_warm_in_pool: bool,
    prefill_warm_min_tc: usize,
    target_exp_fmt: WeightFmt,
    d_gdp_replay_descs: Option<DevBuf<GdpReplayLayerDesc>>,
    d_attn_compact_descs: Option<DevBuf<AttnCompactLayerDesc>>,
    attn_compact_desc_epoch: u64,
    cpu_experts: Option<CpuExpertPool>,
    hip_spare_cpu: Option<usize>,
    pinned_tid: Option<std::thread::ThreadId>,

    record_routing: bool,
    routed_tokens_profiled: u64,
    routing_counts: Vec<Vec<u64>>,

    // Zero-copy PCIe mapped host doorbell & CPU output ring (up to MAX_PREFILL_DOORBELL_TC = 512)
    h_doorbell_payload: PinnedMappedBuf<u32>,
    h_doorbell_seq: PinnedMappedBuf<u64>,
    h_z_out_cpu_ring: PinnedMappedBuf<f32>,
    h_cpu_done_seq: PinnedMappedBuf<u64>,
    doorbell_slots: usize,
    max_doorbell_tc: usize,
    doorbell_slot_words: usize,
    doorbell_seq_issued: u64,
    d2h_in_flight: bool,

    // Reusable GPU scratch buffers
    d_streams_a: DevBuf<f32>,
    d_streams_b: DevBuf<f32>,
    d_x_norm: DevBuf<f32>,
    d_x_sc: DevBuf<f32>,
    d_x_tmp: DevBuf<f32>,
    d_y_mix: DevBuf<f32>,
    d_y_ffn: DevBuf<f32>,
    d_y_shared: DevBuf<f32>,
    d_h_final: DevBuf<f32>,
    // Aliased inside d_ffn_h (used only during GDP mixer / replay, disjoint from FFN)
    d_q0_addr: u64,
    d_k0_addr: u64,
    d_v0_addr: u64,
    d_o_addr: u64,
    d_o_norm: DevBuf<f32>,

    // MTP scratch
    d_mtp_emb_addr: u64,
    d_mtp_res0_addr: u64,
    d_mtp_res1_addr: u64,
    _d_mtp_scratch: Option<DevBuf<f32>>,
    d_mtp_cat: Option<DevBuf<f32>>,
    d_mtp_pending_h: Option<DevBuf<f32>>,
    d_mtp_last_h: Option<DevBuf<f32>>,

    // Attn scratch + dynamic d_idx_scores
    d_idx_qin: DevBuf<f32>,
    d_idx_q: DevBuf<f32>,
    d_idx_k: DevBuf<f32>,
    d_idx_w: DevBuf<f32>,
    d_idx_scores: DevBuf<f32>,
    idx_scores_cap: usize,
    d_idx_topk: DevBuf<i32>,

    // Shared disjoint stage scratch (GDP proj / Attn proj+ctx+splitK / MoE h_q8 / Mxfp4 h_pairs)
    d_stage_scratch: DevBuf<u8>,

    // FFN / MoE scratch
    d_ffn_h: DevBuf<f32>,
    d_gate_logits: DevBuf<f32>,
    d_topk_idx: DevBuf<i32>,
    d_topk_w: DevBuf<f32>,
    d_z: DevBuf<f32>,
    d_z_rot: DevBuf<f32>,
    d_z_out_gpu: DevBuf<f32>,
    d_z_out_cpu: DevBuf<f32>,
    d_gpu_groups: DevBuf<GpuActiveGroup>,
    d_moe_tok_ids: DevBuf<i32>,
    d_moe_pair_w: DevBuf<f32>,
    d_moe_orig_pair_ids: DevBuf<i32>,
    d_moe_sdot_grps: DevBuf<i32>,
    d_moe_wmma_tiles: DevBuf<MoeWmmaTile>,
    d_moe_counts: DevBuf<i32>,
    d_moe_d2h_pack: DevBuf<u32>,

    q8_act_q0: DevBuf<i8>,
    q8_act_q1: DevBuf<i8>,
    q8_act_d0: DevBuf<f32>,
    q8_act_d1: DevBuf<f32>,
    q8_act_cap: usize,
    q8_aux_q0: DevBuf<i8>,
    q8_aux_q1: DevBuf<i8>,
    q8_aux_d0: DevBuf<f32>,
    q8_aux_d1: DevBuf<f32>,
    q8_aux_cap: usize,

    // Logits & shortlist & device-chained draft IDs
    d_logits: DevBuf<f32>,
    d_logits_stage1: DevBuf<LogitCand>,
    d_logits_top256: DevBuf<LogitCand>,
    d_extra_vocab_ids: DevBuf<i32>,
    d_short_vals: DevBuf<f32>,
    d_short_ids: DevBuf<i32>,
    d_draft_ids: DevBuf<i32>,
    d_draft_second_ids: DevBuf<i32>,
    d_draft_margins: DevBuf<f32>,
    d_draft_stop: DevBuf<i32>,
    d_verify_tok_ids: DevBuf<i32>,
    d_prompt_tok_ids: DevBuf<i32>,
    d_ctrl: DevBuf<DevStepCtrl>,
    d_mtp_ctrls: DevBuf<DevStepCtrl>,
    d_target_argmax: DevBuf<i32>,
    d_mtp_top3_ids: DevBuf<i32>,
    d_mtp_top3_vals: DevBuf<f32>,
    d_mtp_3beam_toks: DevBuf<i32>,
    d_mtp_3beam_h_in: DevBuf<f32>,
    d_mtp_3beam_top3_ids: DevBuf<i32>,
    d_mtp_3beam_top3_vals: DevBuf<f32>,
    d_fork0_cont: DevBuf<i32>,
    d_accepted_toks: DevBuf<i32>,
    extra_vocab: ExtraVocabTracker,

    // Reusable buffers for lock-free deep doorbell pipelining & decode-cap masking
    pending_auto_jobs: Vec<(u64, usize, usize, usize, bool, bool)>,
    h_idx_masked: Vec<i32>,

    // Pinned host staging buffers
    h_emb_pinned: PinnedMappedBuf<f32>,
    h_prompt_tok_ids_pinned: PinnedMappedBuf<i32>,
    h_prompt_tok_stage_cursor: usize,
    h_moe_d2h_pinned: PinnedMappedBuf<u32>,
    h_z_out_cpu_pinned: PinnedMappedBuf<f32>,
    h_logits_top256_pinned: PinnedMappedBuf<LogitCand>,
    h_draft_ids_pinned: PinnedMappedBuf<i32>,
    h_draft_second_ids_pinned: PinnedMappedBuf<i32>,
    h_draft_margins_pinned: PinnedMappedBuf<f32>,
    h_verify_tok0_pinned: PinnedMappedBuf<i32>,
    h_ctrl_in_pinned: PinnedMappedBuf<DevStepCtrl>,
    h_ctrl_out_pinned: PinnedMappedBuf<DevStepCtrl>,
    h_mtp_ctrls_pinned: PinnedMappedBuf<DevStepCtrl>,
    h_step_out: PinnedMappedBuf<i32>,
    h_target_argmax_pinned: PinnedMappedBuf<i32>,
}

impl Drop for NemoEngine {
    fn drop(&mut self) {
        if let Some(pool) = &self.cpu_experts {
            pool.disarm_autonomous();
        }
        let _ = self.d2h_stream.synchronize();
        let _ = self.stream.synchronize();
        self.mtp_graphs.clear();
        self.target_graphs.clear();
    }
}

#[derive(Clone, Copy)]
struct WideNextRead {
    r_logit: u64,
    norm_w: u64,
    out_f32: u64,
    use_q8: bool,
    two_term: bool,
}

#[derive(Clone, Copy, Default)]
struct PreReadState {
    main_q8_two: Option<bool>,
    main_f32_ready: bool,
    sc_q8_two: Option<bool>,
    sc_f32_ready: bool,
}

impl NemoEngine {
    pub fn init(strata_path: &str, mut opts: EngineOpts) -> Result<Self, String> {
        if opts.cpu_threads <= 0 {
            opts.cpu_threads = CpuExpertPool::default_threads() as i32;
        }
        let dev = HipDevice::init(opts.device_id).map_err(|e| format!("HIP init failed: {e}"))?;
        let k = Rdna4Kernels::load(&dev).map_err(|e| format!("HSACO kernel load failed: {e}"))?;
        let stream = HipStream::new().map_err(|e| format!("HipStream::new: {e}"))?;
        let d2h_stream =
            HipStream::new_nonblocking().map_err(|e| format!("HipStream::new_nonblocking: {e}"))?;
        let ev_pack_ready =
            HipEvent::new_disable_timing().map_err(|e| format!("HipEvent: {e}"))?;
        let ev_d2h = HipEvent::new_disable_timing().map_err(|e| format!("HipEvent: {e}"))?;
        let ev_emb_h2d = HipEvent::new_disable_timing().map_err(|e| format!("HipEvent: {e}"))?;

        let (vram_free0, vram_tot) = dev.mem_info().map_err(|e| format!("hipMemGetInfo: {e}"))?;

        let rd = StrataReader::open(strata_path)?;
        let man = parse_manifest(rd.manifest_json(), false)?;
        if opts.s8k_2term {
            opts.s8k_1term = false;
        }
        let allow_pack = !opts.full_mtp_vocab;
        let c = &man.c;
        let trunk_fwht = man.trunk_xform == "fwht64";
        let expert_fwht = man.expert_xform == "fwht64";

        let mut st = EngineStats {
            vram_total_bytes: vram_tot as u64,
            vram_free_before: vram_free0 as u64,
            gpu_name: dev.name().to_string(),
            gcn_arch: dev.gcn_arch().to_string(),
            cpu_isa: if cpu_kernels::has_zen5_avx512() {
                "avx512-vnni-vbmi".to_string()
            } else {
                "scalar".to_string()
            },
            arch: man.arch.clone(),
            blocks: man.blocks.len(),
            vocab_size: c.vocab_size,
            tekken_file: man.tekken_file.clone(),
            ..Default::default()
        };

        let record_routing =
            !opts.dump_routing_path.is_empty() && man.n_moe_layers > 0 && man.n_experts_per_layer > 0;
        let routing_counts = if record_routing {
            vec![vec![0u64; man.n_experts_per_layer]; man.n_moe_layers]
        } else {
            Vec::new()
        };

        // 1. Load Target Section 1: stack GDP & Attn families, keep tok_embeddings in host RAM
        let sec1 = rd.read_section(1)?;
        let mut consumed_trunk = std::collections::HashSet::new();
        let mut stacked_gdps: Vec<Option<DevTensor>> = Vec::with_capacity(man.n_gdp_layers);
        let mut stacked_attns: Vec<Option<DevTensor>> = Vec::with_capacity(man.n_attn_layers);
        for blk in &man.blocks {
            let mp = format!("layers.{}", blk.mixer_sublayer);
            if blk.mixer_type == 'M' {
                let names = [
                    format!("{mp}.attention.wq.weight"),
                    format!("{mp}.attention.wk.weight"),
                    format!("{mp}.attention.wv.weight"),
                    format!("{mp}.attention.wo_gate.weight"),
                    format!("{mp}.attention.w_beta.weight"),
                    format!("{mp}.attention.w_decay.weight"),
                ];
                stacked_gdps.push(try_stack_manifest_tensors(
                    &man,
                    &names,
                    c.dim as i64,
                    &sec1,
                    &mut consumed_trunk,
                    allow_pack,
                )?);
            } else {
                let names = [
                    format!("{mp}.attention.wq.weight"),
                    format!("{mp}.attention.wk.weight"),
                    format!("{mp}.attention.wv.weight"),
                    format!("{mp}.attention.indexer.wk.weight"),
                ];
                stacked_attns.push(try_stack_manifest_tensors(
                    &man,
                    &names,
                    c.dim as i64,
                    &sec1,
                    &mut consumed_trunk,
                    allow_pack,
                )?);
            }
        }

        let (trunk, trunk_idx, emb_opt, emb_ram) = upload_trunk_tensors(
            &man,
            &sec1,
            &consumed_trunk,
            true,
            opts.use_wmma && allow_pack && !opts.full_mtp_vocab,
            allow_pack,
            !opts.full_mtp_vocab,
        )?;
        drop(sec1);
        st.ram_used_bytes += emb_ram;
        let emb = emb_opt.ok_or_else(|| "Missing tok_embeddings.weight in Section 1".to_string())?;

        let t_readout_r = lookup_tensor(&trunk_idx, "wide_residual_readout.read_logit")?;
        let t_final_norm = lookup_tensor(&trunk_idx, "norm.weight")?;
        let t_output = lookup_tensor(&trunk_idx, "output.weight")?;
        let output_bitplane = trunk[t_output].bitplane;

        // 2. Bind Target blocks + Paged KV (1 initial page per layer)
        let c_q = (c.gdp_n_qk_heads * c.gdp_qk_head_dim) as usize;
        let c_k = (c.gdp_n_qk_heads * c.gdp_num_householder * c.gdp_qk_head_dim) as usize;
        let c_v = (c.gdp_n_v_heads * c.gdp_num_householder * c.gdp_v_head_dim) as usize;
        let c_o = (c.gdp_n_v_heads * c.gdp_v_head_dim) as usize;
        let c_beta = (c.gdp_n_v_heads * c.gdp_num_householder) as usize;
        let c_decay = c.gdp_n_v_heads as usize;
        let km1 = (c.gdp_conv_kernel_size - 1).max(1) as usize;
        let per_gdp_floats = (c_q + c_k + c_v) * km1
            + (c.gdp_n_v_heads as usize) * (c.gdp_v_head_dim as usize) * (c.gdp_qk_head_dim as usize);
        let gdp_state_floats = man.n_gdp_layers * per_gdp_floats;
        let d_gdp_state = if gdp_state_floats > 0 {
            Some(
                DevBuf::<f32>::alloc_zeroed(gdp_state_floats)
                    .map_err(|e| format!("d_gdp_state alloc: {e}"))?,
            )
        } else {
            None
        };
        let gdp_state_base = d_gdp_state.as_ref().map(|b| b.as_u64()).unwrap_or(0);

        let kv_dim = (c.n_kv_heads * c.head_dim) as usize;
        let q_dim = (c.n_heads * c.head_dim) as usize;
        let mut gdp_off_cursor = 0usize;
        let mut gdps = Vec::with_capacity(man.n_gdp_layers);
        let mut attns = Vec::with_capacity(man.n_attn_layers);
        let mut dense_ffns = Vec::new();
        let mut moes = Vec::with_capacity(man.n_moe_layers);

        let mut gdp_stack_iter = stacked_gdps.into_iter();
        let mut attn_stack_iter = stacked_attns.into_iter();

        for blk in &man.blocks {
            let mp = format!("layers.{}", blk.mixer_sublayer);
            if blk.mixer_type == 'M' {
                let stacked = gdp_stack_iter.next().flatten();
                let (wq, wk, wv, wo_gate, w_beta, w_decay) = if stacked.is_none() {
                    (
                        lookup_tensor(&trunk_idx, &format!("{mp}.attention.wq.weight"))?,
                        lookup_tensor(&trunk_idx, &format!("{mp}.attention.wk.weight"))?,
                        lookup_tensor(&trunk_idx, &format!("{mp}.attention.wv.weight"))?,
                        lookup_tensor(&trunk_idx, &format!("{mp}.attention.wo_gate.weight"))?,
                        lookup_tensor(&trunk_idx, &format!("{mp}.attention.w_beta.weight"))?,
                        lookup_tensor(&trunk_idx, &format!("{mp}.attention.w_decay.weight"))?,
                    )
                } else {
                    (0, 0, 0, 0, 0, 0)
                };
                let off_conv_q = gdp_off_cursor;
                gdp_off_cursor += c_q * km1;
                let off_conv_k = gdp_off_cursor;
                gdp_off_cursor += c_k * km1;
                let off_conv_v = gdp_off_cursor;
                gdp_off_cursor += c_v * km1;
                let off_s = gdp_off_cursor;
                gdp_off_cursor += (c.gdp_n_v_heads as usize)
                    * (c.gdp_v_head_dim as usize)
                    * (c.gdp_qk_head_dim as usize);

                gdps.push(GdpDev {
                    attn_r: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention_connection.reader.read_logit"),
                    )?,
                    attn_w: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention_connection.writer.write_logit"),
                    )?,
                    attn_ret: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention_connection.writer.discount.retention_logit"),
                    )?,
                    attn_norm: lookup_tensor(&trunk_idx, &format!("{mp}.attention_norm.weight"))?,
                    stacked_qkvobd: stacked,
                    wq,
                    wk,
                    wv,
                    wo_gate,
                    w_beta,
                    w_decay,
                    wo: lookup_tensor(&trunk_idx, &format!("{mp}.attention.wo.weight"))?,
                    q_conv: lookup_tensor(&trunk_idx, &format!("{mp}.attention.q_conv1d.weight"))?,
                    k_conv: lookup_tensor(&trunk_idx, &format!("{mp}.attention.k_conv1d.weight"))?,
                    v_conv: lookup_tensor(&trunk_idx, &format!("{mp}.attention.v_conv1d.weight"))?,
                    a_log: lookup_tensor(&trunk_idx, &format!("{mp}.attention.decay.A_log"))?,
                    dt_bias: lookup_tensor(&trunk_idx, &format!("{mp}.attention.decay.dt_bias"))?,
                    o_norm: lookup_tensor(&trunk_idx, &format!("{mp}.attention.o_norm.weight"))?,
                    d_conv_q: gdp_state_base + (off_conv_q * 4) as u64,
                    d_conv_k: gdp_state_base + (off_conv_k * 4) as u64,
                    d_conv_v: gdp_state_base + (off_conv_v * 4) as u64,
                    d_s: gdp_state_base + (off_s * 4) as u64,
                    off_conv_q_bytes: (off_conv_q * 4) as u64,
                    off_conv_k_bytes: (off_conv_k * 4) as u64,
                    off_conv_v_bytes: (off_conv_v * 4) as u64,
                    off_s_bytes: (off_s * 4) as u64,
                });
            } else {
                let stacked = attn_stack_iter.next().flatten();
                let (wq, wk, wv, idx_wk) = if stacked.is_none() {
                    (
                        lookup_tensor(&trunk_idx, &format!("{mp}.attention.wq.weight"))?,
                        lookup_tensor(&trunk_idx, &format!("{mp}.attention.wk.weight"))?,
                        lookup_tensor(&trunk_idx, &format!("{mp}.attention.wv.weight"))?,
                        lookup_tensor(&trunk_idx, &format!("{mp}.attention.indexer.wk.weight"))?,
                    )
                } else {
                    (0, 0, 0, 0)
                };
                let mut kv = GpuPagedKvLayer::new(KvLayerShape {
                    kv_dim,
                    dsa_hdim: c.dsa_head_dim as usize,
                    fp8_kv: c.dsa_fp8_kv_cache,
                    fp8_idx: c.dsa_fp8_indexer,
                    max_ctx: opts.max_ctx as usize,
                })?;
                kv.ensure_pages(KV_PAGE_SIZE)?;
                attns.push(AttnDev {
                    attn_r: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention_connection.reader.read_logit"),
                    )?,
                    attn_w: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention_connection.writer.write_logit"),
                    )?,
                    attn_ret: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention_connection.writer.discount.retention_logit"),
                    )?,
                    attn_norm: lookup_tensor(&trunk_idx, &format!("{mp}.attention_norm.weight"))?,
                    stacked_qkvk: stacked,
                    wq,
                    wk,
                    wv,
                    wo: lookup_tensor(&trunk_idx, &format!("{mp}.attention.wo.weight"))?,
                    idx_q_norm_w: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention.indexer.q_input_norm.weight"),
                    )?,
                    idx_q_norm_b: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention.indexer.q_input_norm.bias"),
                    )?,
                    idx_wq_b: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention.indexer.wq_b.weight"),
                    )?,
                    idx_wk,
                    idx_k_norm_w: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention.indexer.k_norm.weight"),
                    )?,
                    idx_k_norm_b: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention.indexer.k_norm.bias"),
                    )?,
                    idx_weights_proj: lookup_tensor(
                        &trunk_idx,
                        &format!("{mp}.attention.indexer.weights_proj.weight"),
                    )?,
                    kv,
                });
            }

            match blk.ffn_type {
                Some('-') => {
                    let fp = format!("layers.{}", blk.ffn_storage_sublayer.unwrap());
                    dense_ffns.push(DenseFfnDev {
                        ffn_r: lookup_tensor(
                            &trunk_idx,
                            &format!("{fp}.ffn_connection.reader.read_logit"),
                        )?,
                        ffn_w: lookup_tensor(
                            &trunk_idx,
                            &format!("{fp}.ffn_connection.writer.write_logit"),
                        )?,
                        ffn_ret: lookup_tensor(
                            &trunk_idx,
                            &format!("{fp}.ffn_connection.writer.discount.retention_logit"),
                        )?,
                        ffn_norm: lookup_tensor(&trunk_idx, &format!("{fp}.ffn_norm.weight"))?,
                        w1: lookup_tensor(&trunk_idx, &format!("{fp}.ffn.ffn.w1.weight"))?,
                        w2: lookup_tensor(&trunk_idx, &format!("{fp}.ffn.ffn.w2.weight"))?,
                    });
                }
                Some('E') => {
                    let ep = format!("layers.{}", blk.ffn_storage_sublayer.unwrap());
                    let n_exp = man.n_experts_per_layer;
                    let d_descs = DevBuf::<GpuExpertDescDev>::alloc_zeroed(n_exp.max(1))
                        .map_err(|e| format!("d_descs alloc: {e}"))?;
                    moes.push(MoeDev {
                        sc_r: lookup_tensor(
                            &trunk_idx,
                            &format!("{ep}.shortcut_moe_reader.read_logit"),
                        )?,
                        sc_norm: lookup_tensor(
                            &trunk_idx,
                            &format!("{ep}.shortcut_moe_pre_norm.weight"),
                        )?,
                        gate: lookup_tensor(&trunk_idx, &format!("{ep}.gate.weight"))?,
                        router_biases: lookup_tensor(&trunk_idx, &format!("{ep}.router_biases"))?,
                        down_proj: lookup_tensor(
                            &trunk_idx,
                            &format!("{ep}.routed_expert_down_proj.weight"),
                        )?,
                        routed_norm: lookup_tensor(
                            &trunk_idx,
                            &format!("{ep}.routed_expert_norm.weight"),
                        )?,
                        up_proj: lookup_tensor(
                            &trunk_idx,
                            &format!("{ep}.routed_expert_up_proj.weight"),
                        )?,
                        ffn_r: lookup_tensor(
                            &trunk_idx,
                            &format!("{ep}.ffn_connection.reader.read_logit"),
                        )?,
                        ffn_w: lookup_tensor(
                            &trunk_idx,
                            &format!("{ep}.ffn_connection.writer.write_logit"),
                        )?,
                        ffn_ret: lookup_tensor(
                            &trunk_idx,
                            &format!("{ep}.ffn_connection.writer.discount.retention_logit"),
                        )?,
                        ffn_norm: lookup_tensor(&trunk_idx, &format!("{ep}.ffn_norm.weight"))?,
                        sh_w1: lookup_tensor(&trunk_idx, &format!("{ep}.shared_experts.w1.weight"))?,
                        sh_w2: lookup_tensor(&trunk_idx, &format!("{ep}.shared_experts.w2.weight"))?,
                        d_descs,
                        h_descs: vec![GpuExpertDescDev::default(); n_exp],
                        n_gpu_resident: 0,
                        d_descs_decode: None,
                        h_descs_decode: Vec::new(),
                        n_decode_gpu_resident: 0,
                        decode_w32_layout: false,
                        exp_fmt: WeightFmt::S2K,
                        w32_layout: false,
                    });
                }
                _ => {}
            }
        }

        // 2b. Optional companion MTP module (loaded BEFORE joint expert VRAM budgeting!)
        let mut mtp_rd_opt: Option<StrataReader> = None;
        let mut mtp_man = NemoManifest::default();
        let mut resolved_mtp_path = String::new();
        if opts.enable_mtp && opts.mtp_depth != 0 {
            if !opts.mtp_path.is_empty() {
                let mrd = StrataReader::open(&opts.mtp_path)?;
                let mman = parse_manifest(mrd.manifest_json(), true)?;
                if mman.arch != "nemochonk_mtp"
                    || mman.c.dim != c.dim
                    || mman.c.vocab_size != c.vocab_size
                    || mman.c.mtp_n_layers <= 0
                {
                    return Err(format!("Incompatible MTP companion pack: {}", opts.mtp_path));
                }
                resolved_mtp_path = opts.mtp_path.clone();
                mtp_man = mman;
                mtp_rd_opt = Some(mrd);
            } else {
                for cand in candidate_mtp_paths(strata_path) {
                    if let Ok(mrd) = StrataReader::open(&cand) {
                        if let Ok(mman) = parse_manifest(mrd.manifest_json(), true) {
                            if mman.arch == "nemochonk_mtp"
                                && mman.c.dim == c.dim
                                && mman.c.vocab_size == c.vocab_size
                                && mman.c.mtp_n_layers > 0
                                && mman.n_experts_per_layer == man.n_experts_per_layer
                            {
                                resolved_mtp_path = cand;
                                mtp_man = mman;
                                mtp_rd_opt = Some(mrd);
                                break;
                            }
                        }
                    }
                }
            }
        }

        let mut mtp_loaded = false;
        let mut mtp_trunk_fwht = false;
        let mut mtp_expert_fwht = false;
        let mut mtp_fp8_kv = opts.mtp_fp8_kv.unwrap_or(true);
        let mut mtp_trunk = Vec::new();
        let mut t_mtp_norm_e = 0usize;
        let mut t_mtp_norm_h = 0usize;
        let mut t_mtp_linear = 0usize;
        let mut t_mtp_norm = 0usize;
        let mut mtp_layers = Vec::new();

        if let Some(mrd) = mtp_rd_opt.as_ref() {
            let mc = &mtp_man.c;
            let req_depth = if opts.mtp_depth < 0 {
                if opts.full_mtp_vocab {
                    mc.mtp_depth.clamp(0, 3) as usize
                } else if mc.mtp_depth > 0 {
                    mc.mtp_depth
                        .max(DEFAULT_AUTO_MAX_MTP_DEPTH as i32)
                        .min(MAX_MTP_DEPTH as i32) as usize
                } else {
                    0
                }
            } else {
                (opts.mtp_depth as usize).clamp(0, MAX_MTP_DEPTH)
            };
            if req_depth > 0 {
                mtp_trunk_fwht = mtp_man.trunk_xform == "fwht64";
                mtp_expert_fwht = mtp_man.expert_xform == "fwht64";
                mtp_fp8_kv = opts.mtp_fp8_kv.unwrap_or(if opts.full_mtp_vocab {
                    mc.mtp_dsa_fp8_kv_cache
                } else {
                    true
                });

                let msec1 = mrd.read_section(1)?;
                let mut consumed_mtp = std::collections::HashSet::new();
                let mut stacked_mtp = Vec::with_capacity(mc.mtp_n_layers as usize);
                for l in 0..mc.mtp_n_layers as usize {
                    let lp = format!("mtp_layers.{l}");
                    let names = [
                        format!("{lp}.attention.wq.weight"),
                        format!("{lp}.attention.wk.weight"),
                        format!("{lp}.attention.wv.weight"),
                        format!("{lp}.attention.indexer.wk.weight"),
                    ];
                    stacked_mtp.push(try_stack_manifest_tensors(
                        &mtp_man,
                        &names,
                        c.dim as i64,
                        &msec1,
                        &mut consumed_mtp,
                        allow_pack,
                    )?);
                }

                let (mt_vec, mt_idx, _, _) = upload_trunk_tensors(
                    &mtp_man,
                    &msec1,
                    &consumed_mtp,
                    false,
                    opts.use_wmma && allow_pack && !opts.full_mtp_vocab,
                    allow_pack,
                    !opts.full_mtp_vocab,
                )?;
                drop(msec1);
                mtp_trunk = mt_vec;

                t_mtp_norm_e = lookup_tensor(&mt_idx, "mtp_norm_e.weight")?;
                t_mtp_norm_h = lookup_tensor(&mt_idx, "mtp_norm_h.weight")?;
                t_mtp_linear = lookup_tensor(&mt_idx, "mtp_linear.weight")?;
                t_mtp_norm = lookup_tensor(&mt_idx, "mtp_norm.weight")?;

                let mdir = mrd.expert_directory();
                let n_m_exp = mtp_man.n_experts_per_layer;
                for (l, stacked) in stacked_mtp.into_iter().enumerate() {
                    let lp = format!("mtp_layers.{l}");
                    let (wq, wk, wv, idx_wk) = if stacked.is_none() {
                        (
                            lookup_tensor(&mt_idx, &format!("{lp}.attention.wq.weight"))?,
                            lookup_tensor(&mt_idx, &format!("{lp}.attention.wk.weight"))?,
                            lookup_tensor(&mt_idx, &format!("{lp}.attention.wv.weight"))?,
                            lookup_tensor(&mt_idx, &format!("{lp}.attention.indexer.wk.weight"))?,
                        )
                    } else {
                        (0, 0, 0, 0)
                    };
                    let mut kv = GpuPagedKvLayer::new(KvLayerShape {
                        kv_dim,
                        dsa_hdim: mc.mtp_dsa_head_dim as usize,
                        fp8_kv: mtp_fp8_kv,
                        fp8_idx: mc.mtp_dsa_fp8_indexer,
                        max_ctx: opts.max_ctx as usize,
                    })?;
                    kv.ensure_pages(KV_PAGE_SIZE)?;
                    let sc_norm = if mc.mtp_shortcut_moe {
                        Some(lookup_tensor(
                            &mt_idx,
                            &format!("{lp}.shortcut_moe_pre_norm.weight"),
                        )?)
                    } else {
                        None
                    };
                    let exp_fmt = mdir
                        .get(l * n_m_exp)
                        .and_then(|e| WeightFmt::from_i32(e.gu_code_id as i32))
                        .unwrap_or(WeightFmt::S2K);
                    let d_descs = DevBuf::<GpuExpertDescDev>::alloc_zeroed(n_m_exp.max(1))
                        .map_err(|e| format!("mtp d_descs alloc: {e}"))?;

                    mtp_layers.push(MtpLayerDev {
                        attn_norm: lookup_tensor(&mt_idx, &format!("{lp}.attention_norm.weight"))?,
                        stacked_qkvk: stacked,
                        wq,
                        wk,
                        wv,
                        wo: lookup_tensor(&mt_idx, &format!("{lp}.attention.wo.weight"))?,
                        idx_q_norm_w: lookup_tensor(
                            &mt_idx,
                            &format!("{lp}.attention.indexer.q_input_norm.weight"),
                        )?,
                        idx_q_norm_b: lookup_tensor(
                            &mt_idx,
                            &format!("{lp}.attention.indexer.q_input_norm.bias"),
                        )?,
                        idx_wq_b: lookup_tensor(
                            &mt_idx,
                            &format!("{lp}.attention.indexer.wq_b.weight"),
                        )?,
                        idx_wk,
                        idx_k_norm_w: lookup_tensor(
                            &mt_idx,
                            &format!("{lp}.attention.indexer.k_norm.weight"),
                        )?,
                        idx_k_norm_b: lookup_tensor(
                            &mt_idx,
                            &format!("{lp}.attention.indexer.k_norm.bias"),
                        )?,
                        idx_weights_proj: lookup_tensor(
                            &mt_idx,
                            &format!("{lp}.attention.indexer.weights_proj.weight"),
                        )?,
                        kv,
                        sc_norm,
                        gate: lookup_tensor(&mt_idx, &format!("{lp}.gate.weight"))?,
                        router_biases: lookup_tensor(&mt_idx, &format!("{lp}.router_biases"))?,
                        down_proj: lookup_tensor(
                            &mt_idx,
                            &format!("{lp}.routed_expert_down_proj.weight"),
                        )?,
                        routed_norm: lookup_tensor(
                            &mt_idx,
                            &format!("{lp}.routed_expert_norm.weight"),
                        )?,
                        up_proj: lookup_tensor(
                            &mt_idx,
                            &format!("{lp}.routed_expert_up_proj.weight"),
                        )?,
                        ffn_norm: lookup_tensor(&mt_idx, &format!("{lp}.ffn_norm.weight"))?,
                        sh_w1: lookup_tensor(&mt_idx, &format!("{lp}.shared_experts.w1.weight"))?,
                        sh_w2: lookup_tensor(&mt_idx, &format!("{lp}.shared_experts.w2.weight"))?,
                        d_descs,
                        h_descs: vec![GpuExpertDescDev::default(); n_m_exp],
                        n_gpu_resident: 0,
                        exp_fmt,
                        w32_layout: false,
                    });
                }

                mtp_loaded = true;
                st.mtp_enabled = true;
                st.mtp_depth = req_depth as i32;
                st.mtp_path = resolved_mtp_path.clone();
            }
        }

        let n_gdp_stack = c_q + c_k + c_v + c_o + c_beta + c_decay;
        let gdp_proj_slot_floats = MAX_SPEC_BATCH * n_gdp_stack;
        let (d_gdp_snap, d_gdp_proj_cache) = if mtp_loaded && gdp_state_floats > 0 {
            let snap = DevBuf::<f32>::alloc(gdp_state_floats)
                .map_err(|e| format!("d_gdp_snap alloc: {e}"))?;
            let pcache = if man.n_gdp_layers > 0 && gdp_proj_slot_floats > 0 {
                Some(
                    DevBuf::<f32>::alloc(man.n_gdp_layers * gdp_proj_slot_floats)
                        .map_err(|e| format!("d_gdp_proj_cache alloc: {e}"))?,
                )
            } else {
                None
            };
            (Some(snap), pcache)
        } else {
            (None, None)
        };

        // 3. Allocate shared GPU scratch buffers BEFORE budgeting Target experts
        let tmax = MAX_SPEC_BATCH.max(opts.chunk_size as usize);
        let dim = c.dim as usize;
        let hidden_dim = c.hidden_dim as usize;
        let inter = c.moe_expert_hidden_dim as usize;
        let latent = c.moe_expert_latent_dim as usize;
        let topk = c.moe_topk.max(1) as usize;
        let max_dsa_heads = if mtp_loaded {
            c.dsa_n_heads.max(mtp_man.c.mtp_dsa_n_heads)
        } else {
            c.dsa_n_heads
        } as usize;
        let max_dsa_hdim = if mtp_loaded {
            c.dsa_head_dim.max(mtp_man.c.mtp_dsa_head_dim)
        } else {
            c.dsa_head_dim
        } as usize;
        let max_dsa_topk = if mtp_loaded {
            c.dsa_topk.max(mtp_man.c.mtp_dsa_topk)
        } else {
            c.dsa_topk
        } as usize;

        let n_attn_stack = q_dim + 2 * kv_dim + max_dsa_hdim;
        let max_act = [
            dim,
            2 * dim,
            hidden_dim,
            inter,
            latent,
            c_q,
            c_k,
            c_v,
            c_o,
            q_dim,
            max_dsa_heads * max_dsa_hdim,
        ]
        .into_iter()
        .max()
        .unwrap();
        let max_moe_pairs = tmax * topk;

        let alloc_f32 = |n: usize| DevBuf::<f32>::alloc(n).map_err(|e| format!("GPU alloc f32: {e}"));
        let alloc_i32 = |n: usize| DevBuf::<i32>::alloc(n).map_err(|e| format!("GPU alloc i32: {e}"));

        let need_x_tmp = (trunk_fwht && trunk.iter().any(|t| t.fmt.is_sk() && (t.cols % 64) != 0))
            || (mtp_loaded
                && mtp_trunk_fwht
                && mtp_trunk.iter().any(|t| t.fmt.is_sk() && (t.cols % 64) != 0));
        let d_streams_a = alloc_f32(tmax * (c.num_residuals as usize) * dim)?;
        let d_streams_b = alloc_f32(tmax * (c.num_residuals as usize) * dim)?;
        let d_x_norm = alloc_f32(tmax * dim.max(latent))?;
        let d_x_sc = alloc_f32(tmax * dim)?;
        let d_x_tmp = alloc_f32(if need_x_tmp { tmax * max_act } else { 1 })?;
        let d_y_mix = alloc_f32(tmax * dim)?;
        let d_y_ffn = alloc_f32(tmax * dim)?;
        let d_y_shared = alloc_f32(tmax * dim)?;
        let d_h_final = alloc_f32(tmax * dim)?;
        let d_o_norm = alloc_f32(tmax * c_o)?;

        let mtp_tmax = tmax;
        let (
            d_mtp_emb_addr,
            d_mtp_res0_addr,
            d_mtp_res1_addr,
            _d_mtp_scratch,
            d_mtp_cat,
            d_mtp_pending_h,
            d_mtp_last_h,
        ) = if mtp_loaded {
            let cat_elems = if mtp_trunk[t_mtp_linear].fmt.is_sk() {
                1
            } else {
                mtp_tmax * 2 * dim
            };
            let (e_addr, r0_addr, r1_addr, owned_scratch) = if c.num_residuals >= 3 {
                let stride_bytes = (tmax * dim * 4) as u64;
                let base = d_streams_b.as_u64();
                (base, base + stride_bytes, base + 2 * stride_bytes, None)
            } else {
                let stride_bytes = (mtp_tmax * dim * 4) as u64;
                let buf = alloc_f32(3 * mtp_tmax * dim)?;
                let base = buf.as_u64();
                (base, base + stride_bytes, base + 2 * stride_bytes, Some(buf))
            };
            (
                e_addr,
                r0_addr,
                r1_addr,
                owned_scratch,
                Some(alloc_f32(cat_elems)?),
                Some(alloc_f32((MAX_SPEC_BATCH + 1) * dim)?),
                Some(alloc_f32(MAX_SPEC_BATCH * dim)?),
            )
        } else {
            (0, 0, 0, None, None, None, None)
        };

        let d_idx_qin = alloc_f32(tmax * dim)?;
        let d_idx_q = alloc_f32(tmax * max_dsa_heads * max_dsa_hdim)?;
        let d_idx_k = alloc_f32(tmax * max_dsa_hdim)?;
        let d_idx_w = alloc_f32(tmax * max_dsa_heads)?;
        let idx_scores_cap =
            (tmax * (opts.max_ctx as usize).min(8192)).max(MAX_SPEC_BATCH * (opts.max_ctx as usize));
        let d_idx_scores = alloc_f32(idx_scores_cap)?;
        let d_idx_topk = alloc_i32(tmax * max_dsa_topk)?;

        // Check whether any MoE layer needs 2-term h_q8 or MXFP4 h_pairs_f32
        let target_exp_fmt = rd
            .expert_directory()
            .first()
            .and_then(|e| WeightFmt::from_i32(e.gu_code_id as i32))
            .unwrap_or(WeightFmt::S2K);
        let any_moe_two_term = use_two_term(&opts, target_exp_fmt)
            || mtp_layers
                .iter()
                .any(|ml| use_two_term(&opts, ml.exp_fmt));
        let any_moe_mxfp4 = target_exp_fmt == WeightFmt::Mxfp4
            || mtp_layers.iter().any(|ml| ml.exp_fmt == WeightFmt::Mxfp4);

        let gdp_stage_bytes = tmax * n_gdp_stack * 4;
        let nh = c.n_heads as usize;
        let hd = c.head_dim as usize;
        let attn_base = |t_val: usize| t_val * (n_attn_stack + q_dim);
        let flash_partial = |t_val: usize, splits: usize| t_val * nh * splits * (hd + 2);
        let attn_stage_bytes = [
            (attn_base(16.min(tmax)) + mqa_partial_floats(16.min(tmax), nh, hd)) * 4,
            (attn_base(63.min(tmax)) + flash_partial(63.min(tmax), 16)) * 4,
            (attn_base(tmax) + flash_partial(tmax, 8)) * 4,
        ]
        .into_iter()
        .max()
        .unwrap();
        let attn_prefill_bytes = tmax * (n_attn_stack + q_dim) * 4;
        let ng_inter = (inter / 64).max(1);
        let hq_term_bytes = align64((max_moe_pairs * inter) as u64) as usize
            + align64((max_moe_pairs * ng_inter * 4) as u64) as usize;
        let sk_h_bytes = hq_term_bytes * if any_moe_two_term { 2 } else { 1 };
        let mxfp4_h_bytes = if any_moe_mxfp4 {
            align64((max_moe_pairs * inter * 4) as u64) as usize
        } else {
            0
        };
        let y_pairs_bytes = if (latent & 63) == 0 {
            align64((max_moe_pairs * latent * 4) as u64) as usize
        } else {
            0
        };
        let moe_stage_bytes = sk_h_bytes.max(mxfp4_h_bytes) + y_pairs_bytes;
        let vocab = c.vocab_size as usize;
        let vhead_bp_bytes = if output_bitplane {
            vhead_bitplane_scratch_bytes(MAX_SPEC_BATCH, vocab.max(2176), dim)
        } else {
            0
        };
        let gdp_tree_branch_bytes = if mtp_loaded && c.gdp_n_v_heads > 0 {
            MAX_SPEC_BATCH
                * (c.gdp_n_v_heads as usize)
                * (c.gdp_qk_head_dim as usize)
                * (c.gdp_v_head_dim as usize)
                * 4
        } else {
            0
        };
        let gdp_replay_all_bytes = if mtp_loaded && !gdps.is_empty() {
            gdps.len() * 16 * (c_q + c_k + c_v) * 4
        } else {
            0
        };
        let stage_scratch_bytes = [
            gdp_stage_bytes,
            gdp_tree_branch_bytes,
            gdp_replay_all_bytes,
            attn_stage_bytes,
            attn_prefill_bytes,
            moe_stage_bytes,
            vhead_bp_bytes,
        ]
        .into_iter()
        .max()
        .unwrap()
        .max(4096);
        let d_stage_scratch = DevBuf::<u8>::alloc(stage_scratch_bytes)
            .map_err(|e| format!("d_stage_scratch alloc: {e}"))?;

        let d_ffn_h = alloc_f32(tmax * hidden_dim.max(inter).max(c_q + c_k + c_v + c_o))?;
        let d_q0_addr = d_ffn_h.as_u64();
        let d_k0_addr = d_q0_addr + (tmax * c_q * 4) as u64;
        let d_v0_addr = d_k0_addr + (tmax * c_k * 4) as u64;
        let d_o_addr = d_v0_addr + (tmax * c_v * 4) as u64;
        let d_gate_logits = alloc_f32(tmax * (c.moe_num_experts.max(1) as usize))?;
        let d_topk_idx = alloc_i32(max_moe_pairs)?;
        let d_topk_w = alloc_f32(max_moe_pairs)?;
        let d_z = alloc_f32(tmax * latent)?;
        let d_z_rot = alloc_f32(tmax * latent)?;
        let d_z_out_gpu = alloc_f32(tmax * latent)?;
        let d_z_out_cpu = alloc_f32(tmax * latent)?;

        let d_gpu_groups = DevBuf::<GpuActiveGroup>::alloc((c.moe_num_experts as usize).max(1))
            .map_err(|e| format!("d_gpu_groups: {e}"))?;
        let d_moe_tok_ids = alloc_i32(max_moe_pairs)?;
        let d_moe_pair_w = alloc_f32(max_moe_pairs)?;
        let d_moe_orig_pair_ids = alloc_i32(max_moe_pairs)?;
        let d_moe_sdot_grps = alloc_i32((c.moe_num_experts as usize).max(1))?;
        let d_moe_wmma_tiles =
            DevBuf::<MoeWmmaTile>::alloc(max_moe_pairs.max(1))
                .map_err(|e| format!("d_moe_wmma_tiles: {e}"))?;
        let d_moe_counts = alloc_i32(8)?;
        let d_moe_d2h_pack = DevBuf::<u32>::alloc(2 * max_moe_pairs + tmax * latent)
            .map_err(|e| format!("d_moe_d2h_pack: {e}"))?;

        let any_two_term = use_two_term(&opts, WeightFmt::S8K);
        let q8_act_cap = tmax * max_act;
        let q8_groups = (q8_act_cap + 63) / 64;
        let q8_act_q0 = DevBuf::<i8>::alloc(q8_act_cap).map_err(|e| format!("q8_q0: {e}"))?;
        let q8_act_q1 = DevBuf::<i8>::alloc(if any_two_term { q8_act_cap } else { 1 })
            .map_err(|e| format!("q8_q1: {e}"))?;
        let q8_act_d0 = alloc_f32(q8_groups)?;
        let q8_act_d1 = alloc_f32(if any_two_term { q8_groups } else { 1 })?;

        let q8_aux_cap = (tmax * dim.max(latent)).max(MAX_SPEC_BATCH.max(8) * max_act);
        let q8_aux_groups = (q8_aux_cap + 63) / 64;
        let q8_aux_q0 = DevBuf::<i8>::alloc(q8_aux_cap).map_err(|e| format!("q8_aux_q0: {e}"))?;
        let q8_aux_q1 = DevBuf::<i8>::alloc(if any_two_term { q8_aux_cap } else { 1 })
            .map_err(|e| format!("q8_aux_q1: {e}"))?;
        let q8_aux_d0 = alloc_f32(q8_aux_groups)?;
        let q8_aux_d1 = alloc_f32(if any_two_term { q8_aux_groups } else { 1 })?;

        let logit_rows = if opts.alloc_all_logits {
            tmax
        } else if output_bitplane && !opts.full_mtp_vocab {
            1
        } else if mtp_loaded {
            MAX_SPEC_BATCH
        } else {
            1
        };
        let d_logits = alloc_f32(logit_rows * vocab)?;
        let n_logits_blk = if vocab <= 4096 {
            1
        } else {
            (vocab + 4095) / 4096
        };
        let top256_rows = if mtp_loaded { MAX_SPEC_BATCH } else { 1 };
        let d_logits_stage1 = DevBuf::<LogitCand>::alloc(top256_rows * n_logits_blk * 256)
            .map_err(|e| format!("d_logits_stage1: {e}"))?;
        let d_logits_top256 = DevBuf::<LogitCand>::alloc(top256_rows * 256)
            .map_err(|e| format!("d_logits_top256: {e}"))?;
        let eff_shortlist = if opts.shortlist_vocab == crate::engine::DEFAULT_SHORTLIST_VOCAB as i32 {
            std::env::var("NEMO_SHORTLIST_VOCAB")
                .ok()
                .and_then(|v| v.trim().parse::<i32>().ok())
                .filter(|&v| v >= 256)
                .unwrap_or(opts.shortlist_vocab)
        } else {
            opts.shortlist_vocab
        };
        let shortlist_base = (eff_shortlist.max(256) as usize).min(vocab);
        let short_cap = shortlist_base + MAX_EXTRA_VOCAB_IDS;
        let d_extra_vocab_ids = alloc_i32(MAX_EXTRA_VOCAB_IDS)?;
        let d_short_vals = alloc_f32(short_cap)?;
        let d_short_ids = alloc_i32(short_cap)?;
        let d_draft_ids = alloc_i32(MAX_SPEC_BATCH)?;
        let d_draft_second_ids = alloc_i32(MAX_SPEC_BATCH)?;
        let d_draft_margins = alloc_f32(MAX_SPEC_BATCH)?;
        let d_draft_stop = alloc_i32(1)?;
        let d_verify_tok_ids = alloc_i32(MAX_SPEC_BATCH + 1)?;
        let d_prompt_tok_ids = alloc_i32(tmax)?;
        let d_sfx = if mtp_loaded {
            Some(
                GpuSuffixIndex::alloc(&k, &stream)
                    .map_err(|e| format!("GpuSuffixIndex::alloc: {e}"))?,
            )
        } else {
            None
        };
        let d_ctrl = DevBuf::<DevStepCtrl>::alloc_zeroed(1)
            .map_err(|e| format!("d_ctrl alloc: {e}"))?;
        let d_mtp_ctrls = DevBuf::<DevStepCtrl>::alloc_zeroed(MAX_MTP_DEPTH + 1)
            .map_err(|e| format!("d_mtp_ctrls alloc: {e}"))?;
        let d_target_argmax = alloc_i32(MAX_SPEC_BATCH)?;
        let d_mtp_top3_ids = alloc_i32(MAX_SPEC_BATCH * 3)?;
        let d_mtp_top3_vals = alloc_f32(MAX_SPEC_BATCH * 3)?;
        let d_mtp_3beam_toks = alloc_i32(3)?;
        let d_mtp_3beam_h_in = alloc_f32(3 * dim)?;
        let d_mtp_3beam_top3_ids = alloc_i32(9)?;
        let d_mtp_3beam_top3_vals = alloc_f32(9)?;
        let d_fork0_cont = DevBuf::from_slice(&[-1i32; 3 * MAX_MTP_DEPTH])
            .map_err(|e| format!("d_fork0_cont: {e}"))?;
        let d_accepted_toks = alloc_i32(MAX_SPEC_BATCH)?;

        // Pinned / mapped doorbell buffers (sized up to min(chunk_size, 512) for async prefill + decode overlap)
        let max_doorbell_tc = (opts.chunk_size as usize).clamp(MAX_DOORBELL_TC, MAX_PREFILL_DOORBELL_TC);
        let doorbell_slots = if max_doorbell_tc > MAX_DOORBELL_TC {
            PREFILL_DOORBELL_SLOTS
        } else {
            DOORBELL_SLOTS
        };
        let doorbell_slot_words = 2 * max_doorbell_tc * topk + max_doorbell_tc * latent;
        let h_doorbell_payload =
            PinnedMappedBuf::<u32>::alloc_mapped(doorbell_slots * doorbell_slot_words)
                .map_err(|e| format!("h_doorbell_payload: {e}"))?;
        let h_doorbell_seq = PinnedMappedBuf::<u64>::alloc_mapped(1)
            .map_err(|e| format!("h_doorbell_seq: {e}"))?;
        let h_z_out_cpu_ring =
            PinnedMappedBuf::<f32>::alloc_mapped(doorbell_slots * max_doorbell_tc * latent)
                .map_err(|e| format!("h_z_out_cpu_ring: {e}"))?;
        let h_cpu_done_seq = PinnedMappedBuf::<u64>::alloc_mapped(1)
            .map_err(|e| format!("h_cpu_done_seq: {e}"))?;

        let h_emb_pinned = PinnedMappedBuf::<f32>::alloc_pinned(tmax * dim)
            .map_err(|e| format!("h_emb_pinned: {e}"))?;
        let h_prompt_tok_ids_pinned = PinnedMappedBuf::<i32>::alloc_pinned(8 * MAX_SPEC_BATCH)
            .map_err(|e| format!("h_prompt_tok_ids_pinned: {e}"))?;
        let h_moe_d2h_pinned = PinnedMappedBuf::<u32>::alloc_pinned(2 * max_moe_pairs + tmax * latent)
            .map_err(|e| format!("h_moe_d2h_pinned: {e}"))?;
        let h_z_out_cpu_pinned = PinnedMappedBuf::<f32>::alloc_pinned(tmax * latent)
            .map_err(|e| format!("h_z_out_cpu_pinned: {e}"))?;
        let h_logits_top256_pinned =
            PinnedMappedBuf::<LogitCand>::alloc_pinned(top256_rows * 256)
                .map_err(|e| format!("h_logits_top256_pinned: {e}"))?;
        let h_draft_ids_pinned = PinnedMappedBuf::<i32>::alloc_pinned(MAX_SPEC_BATCH)
            .map_err(|e| format!("h_draft_ids_pinned: {e}"))?;
        let h_draft_second_ids_pinned = PinnedMappedBuf::<i32>::alloc_pinned(MAX_SPEC_BATCH)
            .map_err(|e| format!("h_draft_second_ids_pinned: {e}"))?;
        let h_draft_margins_pinned = PinnedMappedBuf::<f32>::alloc_pinned(MAX_SPEC_BATCH)
            .map_err(|e| format!("h_draft_margins_pinned: {e}"))?;
        let h_verify_tok0_pinned = PinnedMappedBuf::<i32>::alloc_pinned(1)
            .map_err(|e| format!("h_verify_tok0_pinned: {e}"))?;
        let h_ctrl_in_pinned = PinnedMappedBuf::<DevStepCtrl>::alloc_pinned(1)
            .map_err(|e| format!("h_ctrl_in_pinned: {e}"))?;
        let h_ctrl_out_pinned = PinnedMappedBuf::<DevStepCtrl>::alloc_pinned(1)
            .map_err(|e| format!("h_ctrl_out_pinned: {e}"))?;
        let h_mtp_ctrls_pinned = PinnedMappedBuf::<DevStepCtrl>::alloc_pinned(MAX_MTP_DEPTH + 1)
            .map_err(|e| format!("h_mtp_ctrls_pinned: {e}"))?;
        let h_step_out = PinnedMappedBuf::<i32>::alloc_mapped(MAX_SPEC_BATCH)
            .map_err(|e| format!("h_step_out: {e}"))?;
        let h_target_argmax_pinned = PinnedMappedBuf::<i32>::alloc_pinned(MAX_SPEC_BATCH)
            .map_err(|e| format!("h_target_argmax_pinned: {e}"))?;

        // 4. Joint Target + 100%-GPU MTP Hot-Expert VRAM Placement (tight 256 MB reserve)
        let n_moe = man.n_moe_layers;
        let n_exp = man.n_experts_per_layer;
        let mut _d_expert_arena: Option<DevBuf<u8>> = None;
        let mut _h_warm_expert_arena: Option<PinnedMappedBuf<u8>> = None;
        let mut _h_mtp_mapped_arena: Option<PinnedMappedBuf<u8>> = None;
        let mut use_ptr64_moe_arena = false;
        let mut mtp_use_ptr64 = false;
        let mut prefill_warm_in_pool = false;
        let mut prefill_warm_min_tc = MAX_SPEC_BATCH + 1;
        let mut cpu_experts: Option<CpuExpertPool> = None;

        if (n_moe > 0 && n_exp > 0) || (mtp_loaded && !mtp_layers.is_empty()) {
            let order = ExpertOrder::parse(&opts.expert_order)?;
            let mut prof_opt: Option<RoutingProfile> = None;
            if order != ExpertOrder::Linear && n_moe > 0 && n_exp > 0 {
                if !opts.routing_profile_path.is_empty() {
                    prof_opt = Some(load_routing_profile_checked(
                        &opts.routing_profile_path,
                        n_moe,
                        n_exp,
                    )?);
                } else {
                    for cand in candidate_routing_paths(strata_path) {
                        if let Ok(rp) = load_routing_profile_checked(&cand, n_moe, n_exp) {
                            prof_opt = Some(rp);
                            break;
                        }
                    }
                }
                if prof_opt.is_none()
                    && (order == ExpertOrder::Profile || order == ExpertOrder::ProfileLayer)
                {
                    return Err(format!(
                        "--expert-order {} requested, but no matching .routing.json found",
                        order.as_str()
                    ));
                }
            }

            let (vram_free_now, _) = dev
                .mem_info()
                .map_err(|e| format!("hipMemGetInfo before experts: {e}"))?;
            let eff_vram_reserve_mb = if opts.full_mtp_vocab
                && opts.vram_reserve_mb == 192
                && opts.max_ctx <= 32768
            {
                64
            } else {
                opts.vram_reserve_mb
            };
            let min_reserve = if opts.max_ctx > 32768 {
                224
            } else if opts.full_mtp_vocab {
                64
            } else if target_exp_fmt == WeightFmt::S3K {
                256
            } else {
                192
            };
            let reserve_mb = if let Ok(v) = std::env::var("NEMO_VRAM_RESERVE_MB") {
                v.trim()
                    .parse::<i32>()
                    .unwrap_or(eff_vram_reserve_mb.max(min_reserve))
                    .max(32)
            } else {
                eff_vram_reserve_mb.max(min_reserve)
            };
            let reserve = (reserve_mb as u64) * 1024 * 1024;
            let exp_budget = (vram_free_now as u64).saturating_sub(reserve);

            let t_dir = rd.expert_directory();
            if t_dir.len() < n_moe * n_exp {
                return Err("Target Section 3 expert directory incomplete".to_string());
            }
            let t_fp: Vec<ExpertFootprint> = t_dir
                .iter()
                .take(n_moe * n_exp)
                .map(|e| ExpertFootprint {
                    body_bytes: e.body_bytes as u64,
                })
                .collect();

            let m_dir = mtp_rd_opt
                .as_ref()
                .map(|r| r.expert_directory())
                .unwrap_or(&[]);
            let m_moe = if mtp_loaded { mtp_layers.len() } else { 0 };
            let m_exp = if mtp_loaded {
                mtp_man.n_experts_per_layer
            } else {
                0
            };
            let m_fp: Vec<ExpertFootprint> = m_dir
                .iter()
                .take(m_moe * m_exp)
                .map(|e| ExpertFootprint {
                    body_bytes: e.body_bytes as u64,
                })
                .collect();

            let total_target_exp_bytes: u64 = t_fp.iter().map(|e| align64(e.body_bytes)).sum();
            let total_mtp_exp_bytes: u64 = m_fp.iter().map(|e| align64(e.body_bytes)).sum();
            let eff_mtp_gpu_experts = if opts.mtp_gpu_experts >= 0 {
                opts.mtp_gpu_experts
            } else if opts.full_mtp_vocab
                || total_target_exp_bytes.saturating_add(total_mtp_exp_bytes) <= exp_budget
            {
                -1
            } else if let Ok(v) = std::env::var("NEMO_MTP_GPU_EXP") {
                v.trim().parse::<i32>().unwrap_or(512)
            } else {
                512
            };

            let eff_gpu_experts_per_layer = if opts.full_mtp_vocab
                && opts.gpu_experts_per_layer < 0
                && target_exp_fmt == WeightFmt::S2K
                && n_moe == 28
            {
                214
            } else {
                opts.gpu_experts_per_layer
            };

            let plan = plan_joint_vram_placement(&PlacementRequest {
                exp_budget_bytes: exp_budget,
                gpu_experts_per_layer: eff_gpu_experts_per_layer,
                mtp_gpu_experts: eff_mtp_gpu_experts,
                order,
                target_moe_layers: n_moe,
                n_experts_per_layer: n_exp,
                target_dir: &t_fp,
                target_profile: prof_opt.as_ref().map(|p| p.counts.as_slice()),
                mtp_moe_layers: m_moe,
                mtp_n_experts: m_exp,
                mtp_dir: &m_fp,
            });
            let has_decode_override = opts.decode_gpu_experts >= 0 && n_moe > 0 && n_exp > 0;
            let dec_mask: Vec<Vec<bool>> = if has_decode_override {
                let dec_plan = plan_joint_vram_placement(&PlacementRequest {
                    exp_budget_bytes: exp_budget,
                    gpu_experts_per_layer: opts.decode_gpu_experts,
                    mtp_gpu_experts: eff_mtp_gpu_experts,
                    order,
                    target_moe_layers: n_moe,
                    n_experts_per_layer: n_exp,
                    target_dir: &t_fp,
                    target_profile: prof_opt.as_ref().map(|p| p.counts.as_slice()),
                    mtp_moe_layers: m_moe,
                    mtp_n_experts: m_exp,
                    mtp_dir: &m_fp,
                });
                (0..n_moe)
                    .map(|m| {
                        (0..n_exp)
                            .map(|e| plan.target_gpu_mask[m][e] && dec_plan.target_gpu_mask[m][e])
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let dec_mask_differs = has_decode_override && dec_mask != plan.target_gpu_mask;

            st.expert_placement = if dec_mask_differs {
                format!("{} (decode={})", plan.placement_label, opts.decode_gpu_experts)
            } else {
                plan.placement_label.clone()
            };
            st.gpu_experts_total = plan.target_gpu_total as i32;
            if n_moe > 0 {
                st.gpu_experts_per_layer = ((plan.target_gpu_total + n_moe / 2) / n_moe) as i32;
                st.cpu_experts_per_layer = (n_exp as i32) - st.gpu_experts_per_layer;
            }
            st.mtp_gpu_experts = plan.mtp_gpu_total as i32;
            st.mtp_total_experts = (m_moe * m_exp) as i32;

            if plan.arena_bytes > 0 {
                let mut arena = DevBuf::<u8>::alloc(plan.arena_bytes as usize)
                    .map_err(|e| format!("GPU expert arena alloc ({} B): {e}", plan.arena_bytes))?;
                let mut arena_off = 0usize;
                let mut tmp = Vec::<u8>::new();

                // Upload MTP experts into arena first (100% GPU MTP!)
                if let Some(mrd) = mtp_rd_opt.as_ref() {
                    let msec4_off = mrd
                        .section_offset_len(4)
                        .map(|(o, _)| o)
                        .ok_or_else(|| "Missing Section 4 in MTP .strata".to_string())?;
                    for l in 0..m_moe {
                        let ml = &mut mtp_layers[l];
                        let mut n_gpu = 0usize;
                        let mut all_w32 = true;
                        for e in 0..m_exp {
                            let ent = &m_dir[l * m_exp + e];
                            let fmt = WeightFmt::from_i32(ent.gu_code_id as i32)
                                .unwrap_or(WeightFmt::S2K);
                            let mut gd = GpuExpertDescDev {
                                code: ent.gu_code_id,
                                ..Default::default()
                            };
                            if plan.mtp_gpu_mask[l][e] {
                                tmp.resize(ent.body_bytes as usize, 0);
                                mrd.pread_at(msec4_off + ent.body_offset, &mut tmp)?;
                                let w32 = allow_pack
                                    && matches!(fmt, WeightFmt::S2K | WeightFmt::S3K)
                                    && repack_sk_expert_w32(
                                        fmt,
                                        &mut tmp,
                                        0,
                                        ent.dn_offset as usize,
                                        latent,
                                        inter,
                                    );
                                all_w32 &= w32;
                                arena
                                    .copy_from_host_at(arena_off, &tmp)
                                    .map_err(|er| format!("H2D MTP expert: {er}"))?;
                                gd.w1_off = arena_off as u64;
                                gd.w2_off = (arena_off + ent.dn_offset as usize) as u64;
                                gd.w1_scale_off = (arena_off + ent.aux_offsets[0] as usize) as u64;
                                gd.w2_scale_off = (arena_off + ent.aux_offsets[1] as usize) as u64;
                                gd.resident = 1;
                                gd.layout_flags = if w32 { 1 } else { 0 };
                                n_gpu += 1;
                                arena_off += align64(ent.body_bytes as u64) as usize;
                            }
                            ml.h_descs[e] = gd;
                        }
                        ml.n_gpu_resident = n_gpu;
                        ml.w32_layout = n_gpu > 0 && all_w32;
                        ml.d_descs
                            .copy_from_host(&ml.h_descs)
                            .map_err(|er| format!("H2D MTP descs: {er}"))?;
                    }
                }

                // Upload Target experts next
                if n_moe > 0 && n_exp > 0 {
                    let tsec4_off = rd
                        .section_offset_len(4)
                        .map(|(o, _)| o)
                        .ok_or_else(|| "Missing Section 4 in Target .strata".to_string())?;
                    for m in 0..n_moe {
                        let md = &mut moes[m];
                        let mut n_gpu = 0usize;
                        let mut all_w32 = true;
                        let first_fmt = WeightFmt::from_i32(t_dir[m * n_exp].gu_code_id as i32)
                            .unwrap_or(WeightFmt::S2K);
                        md.exp_fmt = first_fmt;
                        for e in 0..n_exp {
                            let ent = &t_dir[m * n_exp + e];
                            let fmt = WeightFmt::from_i32(ent.gu_code_id as i32)
                                .unwrap_or(WeightFmt::S2K);
                            let mut gd = GpuExpertDescDev {
                                code: ent.gu_code_id,
                                ..Default::default()
                            };
                            if plan.target_gpu_mask[m][e] {
                                tmp.resize(ent.body_bytes as usize, 0);
                                rd.pread_at(tsec4_off + ent.body_offset, &mut tmp)?;
                                let w32 = allow_pack
                                    && matches!(fmt, WeightFmt::S2K | WeightFmt::S3K)
                                    && repack_sk_expert_w32(
                                        fmt,
                                        &mut tmp,
                                        0,
                                        ent.dn_offset as usize,
                                        latent,
                                        inter,
                                    );
                                all_w32 &= w32;
                                arena
                                    .copy_from_host_at(arena_off, &tmp)
                                    .map_err(|er| format!("H2D Target expert: {er}"))?;
                                gd.w1_off = arena_off as u64;
                                gd.w2_off = (arena_off + ent.dn_offset as usize) as u64;
                                gd.w1_scale_off = (arena_off + ent.aux_offsets[0] as usize) as u64;
                                gd.w2_scale_off = (arena_off + ent.aux_offsets[1] as usize) as u64;
                                gd.resident = 1;
                                gd.layout_flags = if w32 { 1 } else { 0 };
                                n_gpu += 1;
                                arena_off += align64(ent.body_bytes as u64) as usize;
                            }
                            md.h_descs[e] = gd;
                        }
                        md.n_gpu_resident = n_gpu;
                        md.w32_layout = n_gpu > 0 && all_w32;
                        md.d_descs
                            .copy_from_host(&md.h_descs)
                            .map_err(|er| format!("H2D Target descs: {er}"))?;
                        if dec_mask_differs {
                            let mut h_dec = md.h_descs.clone();
                            let mut n_dec_gpu = 0usize;
                            let mut all_dec_w32 = true;
                            for e in 0..n_exp {
                                if dec_mask[m][e] {
                                    n_dec_gpu += 1;
                                    all_dec_w32 &= h_dec[e].layout_flags != 0;
                                } else {
                                    h_dec[e].resident = 0;
                                }
                            }
                            let mut d_dec = DevBuf::<GpuExpertDescDev>::alloc(n_exp)
                                .map_err(|er| format!("d_descs_decode alloc: {er}"))?;
                            d_dec
                                .copy_from_host(&h_dec)
                                .map_err(|er| format!("H2D Target decode descs: {er}"))?;
                            md.d_descs_decode = Some(d_dec);
                            md.h_descs_decode = h_dec;
                            md.n_decode_gpu_resident = n_dec_gpu;
                            md.decode_w32_layout = n_dec_gpu > 0 && all_dec_w32;
                        }
                    }
                }
                _d_expert_arena = Some(arena);
            } else {
                for m in 0..n_moe {
                    let md = &mut moes[m];
                    md.exp_fmt = WeightFmt::from_i32(t_dir[m * n_exp].gu_code_id as i32)
                        .unwrap_or(WeightFmt::S2K);
                    for e in 0..n_exp {
                        md.h_descs[e].code = t_dir[m * n_exp + e].gu_code_id;
                    }
                    md.d_descs
                        .copy_from_host(&md.h_descs)
                        .map_err(|er| format!("H2D zero Target descs: {er}"))?;
                }
            }

            // 100%-GPU MTP via VRAM hot experts + zero-copy W32 PCIe mapped-host arena for remaining MTP experts.
            let mem_avail = read_mem_available_bytes();
            let has_unplaced_mtp = mtp_loaded
                && m_moe > 0
                && m_exp > 0
                && (0..m_moe).any(|l| (0..m_exp).any(|e| !plan.mtp_gpu_mask[l][e]));
            if allow_pack
                && has_unplaced_mtp
                && !opts.full_mtp_vocab
                && opts.mtp_gpu_experts < 0
                && mem_avail > (6u64 << 30)
            {
                if let Some(mrd) = mtp_rd_opt.as_ref() {
                    let mut mtp_pcie_bytes: u64 = 0;
                    let mut mtp_pcie_count = 0usize;
                    let mut all_pcie_sk = true;
                    for l in 0..m_moe {
                        for e in 0..m_exp {
                            if !plan.mtp_gpu_mask[l][e] {
                                let ent = &m_dir[l * m_exp + e];
                                let fmt = WeightFmt::from_i32(ent.gu_code_id as i32)
                                    .unwrap_or(WeightFmt::S2K);
                                if !matches!(fmt, WeightFmt::S2K | WeightFmt::S3K) {
                                    all_pcie_sk = false;
                                    break;
                                }
                                mtp_pcie_bytes += align64(ent.body_bytes as u64);
                                mtp_pcie_count += 1;
                            }
                        }
                        if !all_pcie_sk {
                            break;
                        }
                    }
                    if all_pcie_sk && mtp_pcie_bytes > 0 && mem_avail > mtp_pcie_bytes.saturating_add(4u64 << 30) {
                        if let Ok(mut mtp_buf) =
                            PinnedMappedBuf::<u8>::alloc_mapped(mtp_pcie_bytes as usize)
                        {
                            let msec4_off = mrd.section_offset_len(4).map(|(o, _)| o).unwrap_or(0);
                            let mut mtp_off = 0usize;
                            let mut tmp = Vec::<u8>::new();
                            let mut placed_mtp: Vec<Vec<(usize, u8, u64, usize, u64, u64)>> =
                                vec![Vec::new(); m_moe];
                            let mut load_ok = true;
                            'mtp_pcie_load: for l in 0..m_moe {
                                for e in 0..m_exp {
                                    if plan.mtp_gpu_mask[l][e] {
                                        continue;
                                    }
                                    let ent = &m_dir[l * m_exp + e];
                                    let fmt = WeightFmt::from_i32(ent.gu_code_id as i32)
                                        .unwrap_or(WeightFmt::S2K);
                                    let bsz = ent.body_bytes as usize;
                                    tmp.resize(bsz, 0);
                                    if mrd.pread_at(msec4_off + ent.body_offset, &mut tmp).is_err() {
                                        load_ok = false;
                                        break 'mtp_pcie_load;
                                    }
                                    let w32 = repack_sk_expert_w32(
                                        fmt,
                                        &mut tmp,
                                        0,
                                        ent.dn_offset as usize,
                                        latent,
                                        inter,
                                    );
                                    if !w32 {
                                        load_ok = false;
                                        break 'mtp_pcie_load;
                                    }
                                    mtp_buf.as_mut_slice()[mtp_off..mtp_off + bsz]
                                        .copy_from_slice(&tmp);
                                    placed_mtp[l].push((
                                        e,
                                        ent.gu_code_id,
                                        mtp_off as u64,
                                        ent.dn_offset as usize,
                                        ent.aux_offsets[0] as u64,
                                        ent.aux_offsets[1] as u64,
                                    ));
                                    mtp_off += align64(ent.body_bytes as u64) as usize;
                                }
                            }
                            if load_ok {
                                let arena_base = _d_expert_arena
                                    .as_ref()
                                    .map(|a| a.as_u64())
                                    .unwrap_or(0);
                                let mtp_dev_base = mtp_buf.dev_ptr();
                                for (l, ml) in mtp_layers.iter_mut().enumerate() {
                                    let mut all_w32 = true;
                                    for gd in &mut ml.h_descs {
                                        if gd.resident != 0 {
                                            gd.w1_off = gd.w1_off.wrapping_add(arena_base);
                                            gd.w2_off = gd.w2_off.wrapping_add(arena_base);
                                            gd.w1_scale_off =
                                                gd.w1_scale_off.wrapping_add(arena_base);
                                            gd.w2_scale_off =
                                                gd.w2_scale_off.wrapping_add(arena_base);
                                            all_w32 &= gd.layout_flags != 0;
                                        }
                                    }
                                    for &(e, code_id, w_off, dn_off, s1_off, s2_off) in
                                        &placed_mtp[l]
                                    {
                                        let gd = &mut ml.h_descs[e];
                                        gd.code = code_id;
                                        gd.w1_off = mtp_dev_base + w_off;
                                        gd.w2_off = mtp_dev_base + w_off + dn_off as u64;
                                        gd.w1_scale_off = mtp_dev_base + w_off + s1_off;
                                        gd.w2_scale_off = mtp_dev_base + w_off + s2_off;
                                        gd.resident = 1;
                                        gd.layout_flags = 1;
                                    }
                                    ml.n_gpu_resident = m_exp;
                                    ml.w32_layout = all_w32;
                                    ml.d_descs
                                        .copy_from_host(&ml.h_descs)
                                        .map_err(|er| format!("H2D MTP pcie ptr64 descs: {er}"))?;
                                }
                                mtp_use_ptr64 = true;
                                st.ram_used_bytes += mtp_pcie_bytes;
                                st.expert_placement
                                    .push_str(&format!("+mtp_pcie{mtp_pcie_count}"));
                                _h_mtp_mapped_arena = Some(mtp_buf);
                            }
                        }
                    }
                }
            }

            // Build Target CPU residency mask (1 = skip on CPU in both decode & prefill).
            let t_meta = to_cpu_meta(t_dir);
            let cpu_skip_src = if dec_mask_differs {
                &dec_mask
            } else {
                &plan.target_gpu_mask
            };
            let mut t_mask_u8: Vec<u8> = cpu_skip_src
                .iter()
                .flat_map(|r| r.iter().map(|&b| u8::from(b)))
                .collect();

            // Zero-copy PCIe 5.0 x16 mapped-host W32 warm experts (loaded before CpuExpertPool so
            // optional s3k_dec_warm experts can set t_mask_u8 = 1 and skip CPU in decode + prefill).
            let mut pending_pf_warm_mask: Option<(Vec<u8>, usize)> = None;
            if !opts.full_mtp_vocab
                && opts.decode_gpu_experts < 0
                && matches!(target_exp_fmt, WeightFmt::S2K | WeightFmt::S3K)
                && n_moe > 0
                && n_exp > 0
                && plan.target_gpu_total < n_moe * n_exp
            {
                let (mut k_warm, mut warm_min_tc) = if target_exp_fmt == WeightFmt::S2K {
                    (24usize, 65usize)
                } else {
                    (40usize, MAX_SPEC_BATCH + 1)
                };
                let mut s3k_dec_warm = 0usize;
                if let Ok(cfg) = std::env::var("NEMO_WARM_CFG") {
                    let parts: Vec<usize> = cfg
                        .split(',')
                        .filter_map(|s| s.trim().parse::<usize>().ok())
                        .collect();
                    if parts.len() == 4 || parts.len() == 5 {
                        if target_exp_fmt == WeightFmt::S2K {
                            k_warm = parts[0];
                            warm_min_tc = parts[1].max(MAX_SPEC_BATCH + 1);
                        } else {
                            k_warm = parts[2];
                            warm_min_tc = parts[3].max(MAX_SPEC_BATCH + 1);
                            if parts.len() == 5 {
                                s3k_dec_warm = parts[4];
                            }
                        }
                    }
                }
                let mut warm_lists: Vec<Vec<usize>> = Vec::with_capacity(n_moe);
                let mut warm_bytes: u64 = 0;
                if k_warm > 0 {
                    for m in 0..n_moe {
                        let mut cands: Vec<usize> = (0..n_exp)
                            .filter(|&e| !plan.target_gpu_mask[m][e])
                            .collect();
                        if let Some(ref prof) = prof_opt {
                            cands.sort_by(|&a, &b| {
                                let ca = prof.counts.get(m).and_then(|r| r.get(a)).copied().unwrap_or(0);
                                let cb = prof.counts.get(m).and_then(|r| r.get(b)).copied().unwrap_or(0);
                                cb.cmp(&ca).then_with(|| a.cmp(&b))
                            });
                        }
                        cands.truncate(k_warm);
                        for &e in &cands {
                            warm_bytes += align64(t_dir[m * n_exp + e].body_bytes as u64);
                        }
                        warm_lists.push(cands);
                    }
                }
                if k_warm > 0
                    && warm_bytes > 0
                    && mem_avail > (10u64 << 30)
                    && mem_avail > warm_bytes.saturating_add(4u64 << 30)
                {
                    if let Ok(mut warm_buf) =
                        PinnedMappedBuf::<u8>::alloc_mapped(warm_bytes as usize)
                    {
                        let tsec4_off = rd
                            .section_offset_len(4)
                            .map(|(o, _)| o)
                            .unwrap_or(0);
                        let mut warm_off = 0usize;
                        let mut tmp = Vec::<u8>::new();
                        let mut global_warm_mask = vec![0u8; n_moe * n_exp];
                        let mut placed_warm: Vec<Vec<(usize, u64, usize, u64, u64)>> =
                            vec![Vec::new(); n_moe];
                        let mut warm_total = 0usize;
                        let mut read_ok = true;
                        'warm_load: for (m, list) in warm_lists.iter().enumerate() {
                            for &e in list {
                                let ent = &t_dir[m * n_exp + e];
                                let fmt = WeightFmt::from_i32(ent.gu_code_id as i32)
                                    .unwrap_or(WeightFmt::S2K);
                                let bsz = ent.body_bytes as usize;
                                tmp.resize(bsz, 0);
                                if rd.pread_at(tsec4_off + ent.body_offset, &mut tmp).is_err() {
                                    read_ok = false;
                                    break 'warm_load;
                                }
                                let w32 = matches!(fmt, WeightFmt::S2K | WeightFmt::S3K)
                                    && repack_sk_expert_w32(
                                        fmt,
                                        &mut tmp,
                                        0,
                                        ent.dn_offset as usize,
                                        latent,
                                        inter,
                                    );
                                if !w32 {
                                    continue;
                                }
                                warm_buf.as_mut_slice()[warm_off..warm_off + bsz]
                                    .copy_from_slice(&tmp);
                                placed_warm[m].push((
                                    e,
                                    warm_off as u64,
                                    ent.dn_offset as usize,
                                    ent.aux_offsets[0] as u64,
                                    ent.aux_offsets[1] as u64,
                                ));
                                global_warm_mask[m * n_exp + e] = 1;
                                warm_off += align64(ent.body_bytes as u64) as usize;
                                warm_total += 1;
                            }
                        }
                        if read_ok && warm_total > 0 {
                            let arena_base = _d_expert_arena
                                .as_ref()
                                .map(|a| a.as_u64())
                                .unwrap_or(0);
                            let warm_dev_base = warm_buf.dev_ptr();
                            if !mtp_use_ptr64 {
                                for ml in &mut mtp_layers {
                                    for gd in &mut ml.h_descs {
                                        if gd.resident != 0 {
                                            gd.w1_off = gd.w1_off.wrapping_add(arena_base);
                                            gd.w2_off = gd.w2_off.wrapping_add(arena_base);
                                            gd.w1_scale_off =
                                                gd.w1_scale_off.wrapping_add(arena_base);
                                            gd.w2_scale_off =
                                                gd.w2_scale_off.wrapping_add(arena_base);
                                        }
                                    }
                                    ml.d_descs
                                        .copy_from_host(&ml.h_descs)
                                        .map_err(|er| format!("H2D MTP ptr64 descs: {er}"))?;
                                }
                            }
                            for (m, md) in moes.iter_mut().enumerate() {
                                let mut h_dec = md.h_descs.clone();
                                let mut n_dec_res = md.n_gpu_resident;
                                let mut all_dec_w32 = md.n_gpu_resident == 0 || md.w32_layout;
                                for gd in &mut h_dec {
                                    if gd.resident != 0 {
                                        gd.w1_off = gd.w1_off.wrapping_add(arena_base);
                                        gd.w2_off = gd.w2_off.wrapping_add(arena_base);
                                        gd.w1_scale_off = gd.w1_scale_off.wrapping_add(arena_base);
                                        gd.w2_scale_off = gd.w2_scale_off.wrapping_add(arena_base);
                                    }
                                }
                                let dec_take = if target_exp_fmt == WeightFmt::S3K {
                                    s3k_dec_warm.min(placed_warm[m].len())
                                } else {
                                    0
                                };
                                for &(e, w_off, dn_off, s1_off, s2_off) in
                                    &placed_warm[m][..dec_take]
                                {
                                    let gd = &mut h_dec[e];
                                    gd.w1_off = warm_dev_base + w_off;
                                    gd.w2_off = warm_dev_base + w_off + dn_off as u64;
                                    gd.w1_scale_off = warm_dev_base + w_off + s1_off;
                                    gd.w2_scale_off = warm_dev_base + w_off + s2_off;
                                    gd.resident = 1;
                                    gd.layout_flags = 1;
                                    n_dec_res += 1;
                                    all_dec_w32 &= true;
                                    // CpuExpertPool::init_multi skips entries with gpu_resident[idx] == 1.
                                    t_mask_u8[m * n_exp + e] = 1;
                                    global_warm_mask[m * n_exp + e] = 0;
                                }
                                let mut d_dec = DevBuf::<GpuExpertDescDev>::alloc(n_exp)
                                    .map_err(|er| format!("d_descs_decode(warm) alloc: {er}"))?;
                                d_dec
                                    .copy_from_host(&h_dec)
                                    .map_err(|er| format!("H2D Target decode(warm) descs: {er}"))?;
                                md.d_descs_decode = Some(d_dec);
                                md.h_descs_decode = h_dec;
                                md.n_decode_gpu_resident = n_dec_res;
                                md.decode_w32_layout = n_dec_res > 0 && all_dec_w32;

                                let mut all_pf_w32 = md.n_gpu_resident == 0 || md.w32_layout;
                                for gd in &mut md.h_descs {
                                    if gd.resident != 0 {
                                        gd.w1_off = gd.w1_off.wrapping_add(arena_base);
                                        gd.w2_off = gd.w2_off.wrapping_add(arena_base);
                                        gd.w1_scale_off = gd.w1_scale_off.wrapping_add(arena_base);
                                        gd.w2_scale_off = gd.w2_scale_off.wrapping_add(arena_base);
                                    }
                                }
                                for &(e, w_off, dn_off, s1_off, s2_off) in &placed_warm[m] {
                                    let gd = &mut md.h_descs[e];
                                    gd.w1_off = warm_dev_base + w_off;
                                    gd.w2_off = warm_dev_base + w_off + dn_off as u64;
                                    gd.w1_scale_off = warm_dev_base + w_off + s1_off;
                                    gd.w2_scale_off = warm_dev_base + w_off + s2_off;
                                    gd.resident = 1;
                                    gd.layout_flags = 1;
                                    md.n_gpu_resident += 1;
                                    all_pf_w32 &= true;
                                }
                                md.w32_layout = md.n_gpu_resident > 0 && all_pf_w32;
                                md.d_descs
                                    .copy_from_host(&md.h_descs)
                                    .map_err(|er| format!("H2D Target warm descs: {er}"))?;
                            }
                            use_ptr64_moe_arena = true;
                            prefill_warm_in_pool = true;
                            prefill_warm_min_tc = warm_min_tc;
                            st.ram_used_bytes += warm_bytes as u64;
                            st.expert_placement
                                .push_str(&format!("+warm{k_warm}@tc{warm_min_tc}"));
                            if target_exp_fmt == WeightFmt::S3K && s3k_dec_warm > 0 {
                                st.expert_placement
                                    .push_str(&format!("+dec{s3k_dec_warm}"));
                            }
                            pending_pf_warm_mask = Some((global_warm_mask, warm_min_tc));
                            _h_warm_expert_arena = Some(warm_buf);
                        }
                    }
                }
            }

            // Initialize unified CPU Expert Pool for any non-GPU Target & MTP experts
            let m_meta = to_cpu_meta(m_dir);
            let m_mask_u8: Vec<u8> = plan
                .mtp_gpu_mask
                .iter()
                .flat_map(|r| r.iter().map(|&b| u8::from(b)))
                .collect();

            let (t_s4_off, t_s4_len) = rd.section_offset_len(4).unwrap_or((0, 0));
            let mut sources = Vec::new();
            if n_moe > 0 {
                sources.push(CpuExpertSourceMeta {
                    strata_path,
                    sec4_file_offset: t_s4_off,
                    sec4_byte_length: t_s4_len,
                    n_moe_layers: n_moe,
                    expert_fwht,
                    directory: &t_meta,
                    gpu_resident: &t_mask_u8,
                });
            }
            let m_path_owned;
            if !mtp_use_ptr64 {
                if let Some(mrd) = mtp_rd_opt.as_ref() {
                    if m_moe > 0 {
                        let (m_s4_off, m_s4_len) = mrd.section_offset_len(4).unwrap_or((0, 0));
                        m_path_owned = resolved_mtp_path.clone();
                        sources.push(CpuExpertSourceMeta {
                            strata_path: &m_path_owned,
                            sec4_file_offset: m_s4_off,
                            sec4_byte_length: m_s4_len,
                            n_moe_layers: m_moe,
                            expert_fwht: mtp_expert_fwht,
                            directory: &m_meta,
                            gpu_resident: &m_mask_u8,
                        });
                    }
                }
            }
            if !sources.is_empty() {
                let mut pool = CpuExpertPool::init_multi(
                    &sources,
                    CpuExpertPoolConfig {
                        n_experts_per_layer: n_exp,
                        topk,
                        latent,
                        inter,
                        clamp_scale: c.squared_relu_clamp_scale,
                        n_threads: opts.cpu_threads as usize,
                        use_mmap: opts.use_mmap,
                        hi_precision: opts.hi_precision,
                    },
                )?;
                if let Some((ref pf_mask, min_tc)) = pending_pf_warm_mask {
                    pool.set_prefill_mapped_mask(pf_mask, min_tc);
                }
                st.ram_used_bytes += pool.arena_bytes() as u64;
                if opts.use_doorbell && pool.resident_count() > 0 {
                    unsafe {
                        pool.bind_doorbell_rings_with_slots(
                            h_doorbell_payload.host_ptr(),
                            h_doorbell_seq.host_ptr(),
                            h_z_out_cpu_ring.host_ptr() as *mut f32,
                            h_cpu_done_seq.host_ptr() as *mut u64,
                            doorbell_slot_words,
                            doorbell_slots,
                            max_doorbell_tc,
                            latent,
                            topk,
                        );
                    }
                }
                cpu_experts = Some(pool);
            }
        }

        let d_gdp_replay_descs = if let (Some(_), Some(ref d_snap), Some(ref proj_cache)) =
            (&d_gdp_state, &d_gdp_snap, &d_gdp_proj_cache)
        {
            if gdp_state_floats > 0 && !gdps.is_empty() && c.gdp_qk_head_dim <= 256 {
                let n_gdp_stack = c_q + c_k + c_v + c_o + c_beta + c_decay;
                let off_k = c_q;
                let off_v = off_k + c_k;
                let off_beta = off_v + c_v + c_o;
                let off_decay = off_beta + c_beta;
                let slot_bytes = (gdp_proj_slot_floats * 4) as u64;
                let proj_base = proj_cache.as_u64();
                let snap_base = d_snap.as_u64();
                let q_inv_sqrt_dk = 1.0f32 / (c.gdp_qk_head_dim as f32).sqrt();
                let h_descs: Vec<GdpReplayLayerDesc> = gdps
                    .iter()
                    .enumerate()
                    .map(|(g_idx, g)| {
                        let g_slot = proj_base + (g_idx as u64) * slot_bytes;
                        GdpReplayLayerDesc {
                            src_q_addr: g_slot,
                            src_k_addr: g_slot + (off_k * 4) as u64,
                            src_v_addr: g_slot + (off_v * 4) as u64,
                            snap_q_addr: snap_base + g.off_conv_q_bytes,
                            snap_k_addr: snap_base + g.off_conv_k_bytes,
                            snap_v_addr: snap_base + g.off_conv_v_bytes,
                            state_q_addr: g.d_conv_q,
                            state_k_addr: g.d_conv_k,
                            state_v_addr: g.d_conv_v,
                            w_q_addr: trunk[g.q_conv].ptr(),
                            w_k_addr: trunk[g.k_conv].ptr(),
                            w_v_addr: trunk[g.v_conv].ptr(),
                            decay_logit_addr: g_slot + (off_decay * 4) as u64,
                            beta_logit_addr: g_slot + (off_beta * 4) as u64,
                            dt_bias_addr: trunk[g.dt_bias].ptr(),
                            a_log_addr: trunk[g.a_log].ptr(),
                            snap_s_addr: snap_base + g.off_s_bytes,
                            state_s_addr: g.d_s,
                            src_stride: n_gdp_stack as i32,
                            logit_stride: n_gdp_stack as i32,
                            h_qk: c.gdp_n_qk_heads,
                            h_v: c.gdp_n_v_heads,
                            k_hh: c.gdp_num_householder,
                            d_k: c.gdp_qk_head_dim,
                            d_v: c.gdp_v_head_dim,
                            has_lb: i32::from(c.gdp_has_decay_lb),
                            q_scale: q_inv_sqrt_dk,
                            eps: 1e-6,
                            lb: c.gdp_decay_lower_bound,
                            pad: 0,
                        }
                    })
                    .collect();
                Some(
                    DevBuf::from_slice(&h_descs)
                        .map_err(|e| format!("d_gdp_replay_descs alloc: {e}"))?,
                )
            } else {
                None
            }
        } else {
            None
        };

        let (vram_free_after, _) = dev
            .mem_info()
            .map_err(|e| format!("hipMemGetInfo after init: {e}"))?;
        if vram_free0 >= vram_free_after {
            st.vram_used_bytes = (vram_free0 - vram_free_after) as u64;
        }

        let live_cap = opts.max_ctx as usize;
        let has_gdp_state = d_gdp_state.is_some();
        let mut eng = Self {
            dev,
            k,
            stream,
            d2h_stream,
            ev_pack_ready,
            ev_d2h,
            ev_emb_h2d,
            man,
            opts,
            st,
            cur_pos: 0,
            trunk_fwht,
            expert_fwht,
            emb,
            trunk,
            t_readout_r,
            t_final_norm,
            t_output,
            output_bitplane,
            gdps,
            attns,
            dense_ffns,
            moes,
            d_gdp_state,
            d_gdp_snap,
            d_gdp_proj_cache,
            gdp_state_floats,
            gdp_proj_slot_floats,
            live_tokens: Vec::with_capacity(live_cap),
            ngram_ctx: Vec::with_capacity(live_cap),
            cpu_sfx: CpuSuffixMatcher::new(live_cap),
            live_mtp_valid: false,
            live_mtp_pos: 0,
            live_mtp_pending_len: 0,
            gdp_state_dirty: has_gdp_state,
            prof: StageProfiler::from_env(),
            mtp_loaded,
            mtp_tmax,
            mtp_cur_pos: 0,
            mtp_trunk_fwht,
            mtp_expert_fwht,
            mtp_fp8_kv,
            mtp_man,
            mtp_trunk,
            t_mtp_norm_e,
            t_mtp_norm_h,
            t_mtp_linear,
            t_mtp_norm,
            mtp_layers,
            d_sfx,
            sfx_in_sync: false,
            target_kv_page_epoch: 1,
            mtp_kv_page_epoch: 1,
            mtp_graphs: HashMap::new(),
            target_graphs: HashMap::new(),
            capturing_graph: false,
            _d_expert_arena,
            _h_warm_expert_arena,
            _h_mtp_mapped_arena,
            use_ptr64_moe_arena,
            mtp_use_ptr64,
            prefill_warm_in_pool,
            prefill_warm_min_tc,
            target_exp_fmt,
            d_gdp_replay_descs,
            d_attn_compact_descs: None,
            attn_compact_desc_epoch: u64::MAX,
            hip_spare_cpu: cpu_experts
                .as_ref()
                .and_then(|p| p.spare_physical_cores().first().copied()),
            pinned_tid: None,
            cpu_experts,
            record_routing,
            routed_tokens_profiled: 0,
            routing_counts,
            h_doorbell_payload,
            h_doorbell_seq,
            h_z_out_cpu_ring,
            h_cpu_done_seq,
            doorbell_slots,
            max_doorbell_tc,
            doorbell_slot_words,
            doorbell_seq_issued: 0,
            d2h_in_flight: false,
            d_streams_a,
            d_streams_b,
            d_x_norm,
            d_x_sc,
            d_x_tmp,
            d_y_mix,
            d_y_ffn,
            d_y_shared,
            d_h_final,
            d_q0_addr,
            d_k0_addr,
            d_v0_addr,
            d_o_addr,
            d_o_norm,
            d_mtp_emb_addr,
            d_mtp_res0_addr,
            d_mtp_res1_addr,
            _d_mtp_scratch,
            d_mtp_cat,
            d_mtp_pending_h,
            d_mtp_last_h,
            d_idx_qin,
            d_idx_q,
            d_idx_k,
            d_idx_w,
            d_idx_scores,
            idx_scores_cap,
            d_idx_topk,
            d_stage_scratch,
            d_ffn_h,
            d_gate_logits,
            d_topk_idx,
            d_topk_w,
            d_z,
            d_z_rot,
            d_z_out_gpu,
            d_z_out_cpu,
            d_gpu_groups,
            d_moe_tok_ids,
            d_moe_pair_w,
            d_moe_orig_pair_ids,
            d_moe_sdot_grps,
            d_moe_wmma_tiles,
            d_moe_counts,
            d_moe_d2h_pack,
            q8_act_q0,
            q8_act_q1,
            q8_act_d0,
            q8_act_d1,
            q8_act_cap,
            q8_aux_q0,
            q8_aux_q1,
            q8_aux_d0,
            q8_aux_d1,
            q8_aux_cap,
            d_logits,
            d_logits_stage1,
            d_logits_top256,
            d_extra_vocab_ids,
            d_short_vals,
            d_short_ids,
            d_draft_ids,
            d_draft_second_ids,
            d_draft_margins,
            d_draft_stop,
            d_verify_tok_ids,
            d_prompt_tok_ids,
            d_ctrl,
            d_mtp_ctrls,
            d_target_argmax,
            d_mtp_top3_ids,
            d_mtp_top3_vals,
            d_mtp_3beam_toks,
            d_mtp_3beam_h_in,
            d_mtp_3beam_top3_ids,
            d_mtp_3beam_top3_vals,
            d_fork0_cont,
            d_accepted_toks,
            extra_vocab: ExtraVocabTracker::with_base(vocab, shortlist_base),
            pending_auto_jobs: Vec::with_capacity(n_moe.max(1)),
            h_idx_masked: vec![0i32; max_moe_pairs],
            h_emb_pinned,
            h_prompt_tok_ids_pinned,
            h_prompt_tok_stage_cursor: 0,
            h_moe_d2h_pinned,
            h_z_out_cpu_pinned,
            h_logits_top256_pinned,
            h_draft_ids_pinned,
            h_draft_second_ids_pinned,
            h_draft_margins_pinned,
            h_verify_tok0_pinned,
            h_ctrl_in_pinned,
            h_ctrl_out_pinned,
            h_mtp_ctrls_pinned,
            h_step_out,
            h_target_argmax_pinned,
        };
        eng.ensure_hip_thread_pinned();
        eng.reset_state()?;
        eng.precapture_tree_graphs()?;
        Ok(eng)
    }

    fn default_tree_gear(&self) -> (usize, usize) {
        let (mut def_n, mut def_k) = if self.target_exp_fmt == WeightFmt::S2K {
            (8usize, 3usize)
        } else {
            (8usize, 4usize)
        };
        if let Ok(cfg) = std::env::var("NEMO_TREE_GEAR") {
            let parts: Vec<usize> = cfg
                .split(',')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .collect();
            if parts.len() == 2 {
                def_n = parts[0].clamp(4, MAX_SPEC_BATCH);
                def_k = parts[1].clamp(1, MAX_MTP_DEPTH);
            } else if parts.len() == 4 {
                if self.target_exp_fmt == WeightFmt::S2K {
                    def_n = parts[0].clamp(4, MAX_SPEC_BATCH);
                    def_k = parts[1].clamp(1, MAX_MTP_DEPTH);
                } else {
                    def_n = parts[2].clamp(4, MAX_SPEC_BATCH);
                    def_k = parts[3].clamp(1, MAX_MTP_DEPTH);
                }
            }
        }
        (def_n, def_k)
    }

    fn precapture_tree_graphs(&mut self) -> Result<(), String> {
        if !(self.mtp_loaded
            && self.opts.enable_mtp_tree
            && self.output_bitplane
            && (!self.opts.full_mtp_vocab || self.opts.mtp_tree_explicit)
            && !self.prof.enabled
            && !self.record_routing
            && self.d_sfx.is_some()
            && self.emb.mapped_dev_ptr != 0
            && (self.man.c.gdp_n_v_heads == 0 || self.d_gdp_proj_cache.is_some())
            && self.opts.max_ctx >= 16)
        {
            return Ok(());
        }
        let s_bucket = Self::graph_s_bucket(1, self.opts.max_ctx as usize);
        self.ensure_target_pages(1)?;
        self.ensure_mtp_pages(1)?;
        self.ensure_attn_compact_descs()?;
        let has_any_cpu = self.has_any_cpu_experts();

        let (def_n, def_k) = self.default_tree_gear();
        let (cap_n, cap_k) = if self.opts.tree_nodes_explicit {
            let cfg_n = (self.opts.tree_nodes as usize).clamp(4, MAX_SPEC_BATCH);
            let cfg_k = if self.opts.mtp_depth > 0 {
                (self.opts.mtp_depth as usize).clamp(1, (cfg_n - 1).min(MAX_MTP_DEPTH))
            } else {
                def_k.clamp(1, (cfg_n - 1).min(MAX_MTP_DEPTH))
            };
            (cfg_n, cfg_k)
        } else {
            (def_n, def_k)
        };
        let target_ns = vec![cap_n];
        let target_dense = s_bucket <= self.man.c.dsa_topk as usize;
        for n_tree in target_ns {
            if n_tree > self.opts.max_ctx as usize {
                continue;
            }
            let (_, n_target_db) = self.tree_step_doorbell_counts(1, 1, n_tree, 1);
            let can_db = (TARGET_GRAPH_SEQ_OFFSET as usize + n_target_db) <= self.doorbell_slots
                && (!has_any_cpu || (self.opts.use_doorbell && n_tree <= self.max_doorbell_tc));
            if !can_db {
                continue;
            }
            let target_key = TargetGraphKey {
                n_tree,
                target_page_epoch: self.target_kv_page_epoch,
                target_s_bucket: s_bucket,
                dense_window: target_dense,
            };
            if self.target_graphs.contains_key(&target_key) {
                continue;
            }
            self.cur_pos = 0;
            self.stream
                .begin_capture_relaxed()
                .map_err(|e| format!("precapture begin_capture(target n={n_tree}): {e}"))?;
            self.capturing_graph = true;
            let mut dh = 0u64;
            let mut dr = 0u64;
            let cap_res = self.emit_target_verify_tree_step(n_tree, s_bucket, &mut dh, &mut dr);
            self.capturing_graph = false;
            if let Err(e) = cap_res {
                let _ = self.stream.end_capture_instantiate();
                self.cur_pos = 0;
                self.mtp_cur_pos = 0;
                return Err(e);
            }
            let gexec = self
                .stream
                .end_capture_instantiate()
                .map_err(|e| format!("precapture instantiate(target n={n_tree}): {e}"))?;
            self.target_graphs.insert(target_key, gexec);
        }

        let gears: Vec<(usize, usize)> = vec![(cap_n, cap_k)];
        let extra_buckets: &[i32] = if self.opts.full_mtp_vocab {
            &[0]
        } else {
            &[0, 512]
        };
        let mtp_dense = s_bucket <= self.mtp_man.c.mtp_dsa_topk as usize;
        for (n_tree, raw_k) in gears {
            if n_tree > self.opts.max_ctx as usize {
                continue;
            }
            let k_mtp = (if self.opts.mtp_depth > 0 {
                self.opts.mtp_depth as usize
            } else {
                raw_k
            })
            .min(n_tree - 1)
            .min(MAX_MTP_DEPTH)
            .max(1);
            let beam_w = self.tree_beam_width(k_mtp, n_tree);
            for pt_len in 1..=4usize {
                let (n_mtp_db, n_target_db) =
                    self.tree_step_doorbell_counts(pt_len, k_mtp, n_tree, beam_w);
                let can_db = n_mtp_db < TARGET_GRAPH_SEQ_OFFSET as usize
                    && (TARGET_GRAPH_SEQ_OFFSET as usize + n_target_db) <= self.doorbell_slots
                    && (!has_any_cpu
                        || (self.opts.use_doorbell
                            && n_tree.max(pt_len) <= self.max_doorbell_tc));
                if !can_db {
                    continue;
                }
                for &extra_bucket in extra_buckets {
                    let mtp_key = MtpGraphKey {
                        pt_len,
                        k_mtp,
                        n_tree,
                        mtp_page_epoch: self.mtp_kv_page_epoch,
                        mtp_s_bucket: s_bucket,
                        dense_window: mtp_dense,
                        full_mtp_vocab: self.opts.full_mtp_vocab,
                        extra_bucket,
                    };
                    if self.mtp_graphs.contains_key(&mtp_key) {
                        continue;
                    }
                    self.mtp_cur_pos = 0;
                    self.stream
                        .begin_capture_relaxed()
                        .map_err(|e| format!("precapture begin_capture(mtp): {e}"))?;
                    self.capturing_graph = true;
                    let cap_res = self.emit_mtp_draft_and_tree_step(
                        pt_len,
                        k_mtp,
                        n_tree,
                        extra_bucket,
                        s_bucket,
                        beam_w,
                    );
                    self.capturing_graph = false;
                    if let Err(e) = cap_res {
                        let _ = self.stream.end_capture_instantiate();
                        self.cur_pos = 0;
                        self.mtp_cur_pos = 0;
                        return Err(e);
                    }
                    let gexec = self
                        .stream
                        .end_capture_instantiate()
                        .map_err(|e| format!("precapture instantiate(mtp): {e}"))?;
                    self.mtp_graphs.insert(mtp_key, gexec);
                }
            }
        }
        self.cur_pos = 0;
        self.mtp_cur_pos = 0;
        self.capturing_graph = false;
        self.pending_auto_jobs.clear();
        Ok(())
    }

    #[inline]
    fn ensure_hip_thread_pinned(&mut self) {
        if let Some(cpu) = self.hip_spare_cpu {
            let tid = std::thread::current().id();
            if self.pinned_tid != Some(tid) {
                CpuExpertPool::pin_current_thread_to_cpu(cpu);
                self.pinned_tid = Some(tid);
            }
        }
    }

    pub fn manifest(&self) -> &NemoManifest {
        &self.man
    }

    #[inline]
    fn q8_scratch(&self) -> SkQ8ActScratch {
        SkQ8ActScratch {
            q0: self.q8_act_q0.as_u64(),
            q1: self.q8_act_q1.as_u64(),
            d0: self.q8_act_d0.as_u64(),
            d1: self.q8_act_d1.as_u64(),
            cap_elems: self.q8_act_cap,
        }
    }

    #[inline]
    fn q8_aux_scratch(&self) -> SkQ8ActScratch {
        SkQ8ActScratch {
            q0: self.q8_aux_q0.as_u64(),
            q1: self.q8_aux_q1.as_u64(),
            d0: self.q8_aux_d0.as_u64(),
            d1: self.q8_aux_d1.as_u64(),
            cap_elems: self.q8_aux_cap,
        }
    }

    #[inline]
    fn target_moe_sc_read_spec(&self, moe_idx: usize, tc: usize) -> (Option<WideNextRead>, bool) {
        let m = &self.moes[moe_idx];
        let gate_w = &self.trunk[m.gate];
        let down_w = &self.trunk[m.down_proj];
        let two_g = use_two_term_m(&self.opts, gate_w.fmt, tc);
        let two_d = use_two_term_m(&self.opts, down_w.fmt, tc);
        let sc_r = self.trunk[m.sc_r].ptr();
        let sc_norm = self.trunk[m.sc_norm].ptr();
        if gate_w.fmt.is_sk() && down_w.fmt.is_sk() && two_g == two_d {
            (
                Some(WideNextRead {
                    r_logit: sc_r,
                    norm_w: sc_norm,
                    out_f32: 0,
                    use_q8: true,
                    two_term: two_g,
                }),
                false,
            )
        } else if !gate_w.fmt.is_sk() && down_w.fmt.is_sk() {
            (
                Some(WideNextRead {
                    r_logit: sc_r,
                    norm_w: sc_norm,
                    out_f32: self.d_x_sc.as_u64(),
                    use_q8: true,
                    two_term: two_d,
                }),
                false,
            )
        } else if !gate_w.fmt.is_sk() && !down_w.fmt.is_sk() {
            (
                Some(WideNextRead {
                    r_logit: sc_r,
                    norm_w: sc_norm,
                    out_f32: self.d_x_sc.as_u64(),
                    use_q8: false,
                    two_term: false,
                }),
                false,
            )
        } else {
            (None, down_w.fmt.is_sk())
        }
    }

    #[inline]
    fn post_block_target_read_spec(
        &self,
        next_b_i: usize,
        tc: usize,
        compute_final_h: bool,
        d_h_dst: u64,
        batch_top256_rows: usize,
        all_logits_d2h: bool,
    ) -> (Option<WideNextRead>, Option<WideNextRead>) {
        if next_b_i >= self.man.blocks.len() {
            if !compute_final_h {
                return (None, None);
            }
            let out_w = &self.trunk[self.t_output];
            let need_q8 = !self.output_bitplane
                && !all_logits_d2h
                && batch_top256_rows > 0
                && batch_top256_rows.min(tc) == tc
                && out_w.fmt.is_sk();
            let main = WideNextRead {
                r_logit: self.trunk[self.t_readout_r].ptr(),
                norm_w: self.trunk[self.t_final_norm].ptr(),
                out_f32: d_h_dst,
                use_q8: need_q8,
                two_term: if need_q8 {
                    use_two_term_m(&self.opts, out_w.fmt, tc)
                } else {
                    false
                },
            };
            return (Some(main), None);
        }
        let c = &self.man.c;
        let nb = self.man.blocks[next_b_i];
        let next_early_moe =
            nb.ffn_type == Some('E') && c.moe_shortcut_pos1 && self.opts.early_shortcut_moe;
        let (sc, sc_clobbers_q8) = if next_early_moe {
            self.target_moe_sc_read_spec(nb.moe_idx.unwrap(), tc)
        } else {
            (None, false)
        };
        if sc_clobbers_q8 {
            return (None, None);
        }
        let main = if nb.mixer_type == 'M' {
            let g = &self.gdps[nb.gdp_idx.unwrap()];
            if let Some(st_w) = g.stacked_qkvobd.as_ref() {
                if st_w.fmt.is_sk() {
                    WideNextRead {
                        r_logit: self.trunk[g.attn_r].ptr(),
                        norm_w: self.trunk[g.attn_norm].ptr(),
                        out_f32: 0,
                        use_q8: true,
                        two_term: use_two_term_m(&self.opts, st_w.fmt, tc),
                    }
                } else {
                    WideNextRead {
                        r_logit: self.trunk[g.attn_r].ptr(),
                        norm_w: self.trunk[g.attn_norm].ptr(),
                        out_f32: self.d_x_norm.as_u64(),
                        use_q8: false,
                        two_term: false,
                    }
                }
            } else {
                WideNextRead {
                    r_logit: self.trunk[g.attn_r].ptr(),
                    norm_w: self.trunk[g.attn_norm].ptr(),
                    out_f32: self.d_x_norm.as_u64(),
                    use_q8: false,
                    two_term: false,
                }
            }
        } else {
            let a = &self.attns[nb.attn_idx.unwrap()];
            if let Some(st_w) = a.stacked_qkvk.as_ref() {
                if st_w.fmt.is_sk() {
                    WideNextRead {
                        r_logit: self.trunk[a.attn_r].ptr(),
                        norm_w: self.trunk[a.attn_norm].ptr(),
                        out_f32: self.d_x_norm.as_u64(),
                        use_q8: true,
                        two_term: use_two_term_m(&self.opts, st_w.fmt, tc),
                    }
                } else {
                    WideNextRead {
                        r_logit: self.trunk[a.attn_r].ptr(),
                        norm_w: self.trunk[a.attn_norm].ptr(),
                        out_f32: self.d_x_norm.as_u64(),
                        use_q8: false,
                        two_term: false,
                    }
                }
            } else {
                WideNextRead {
                    r_logit: self.trunk[a.attn_r].ptr(),
                    norm_w: self.trunk[a.attn_norm].ptr(),
                    out_f32: self.d_x_norm.as_u64(),
                    use_q8: false,
                    two_term: false,
                }
            }
        };
        (Some(main), sc)
    }

    #[inline]
    fn post_mixer_target_read_spec(
        &self,
        b_i: usize,
        dense_idx: usize,
        do_early_moe: bool,
        tc: usize,
        compute_final_h: bool,
        d_h_dst: u64,
        batch_top256_rows: usize,
        all_logits_d2h: bool,
    ) -> (Option<WideNextRead>, Option<WideNextRead>) {
        let blk = self.man.blocks[b_i];
        match blk.ffn_type {
            None => self.post_block_target_read_spec(
                b_i + 1,
                tc,
                compute_final_h,
                d_h_dst,
                batch_top256_rows,
                all_logits_d2h,
            ),
            Some('-') => {
                let d = &self.dense_ffns[dense_idx];
                let w1 = &self.trunk[d.w1];
                let main = WideNextRead {
                    r_logit: self.trunk[d.ffn_r].ptr(),
                    norm_w: self.trunk[d.ffn_norm].ptr(),
                    out_f32: if w1.fmt.is_sk() { 0 } else { self.d_x_norm.as_u64() },
                    use_q8: w1.fmt.is_sk(),
                    two_term: if w1.fmt.is_sk() {
                        use_two_term_m(&self.opts, w1.fmt, tc)
                    } else {
                        false
                    },
                };
                (Some(main), None)
            }
            Some('E') => {
                let moe_idx = blk.moe_idx.unwrap();
                let (sc, sc_clobbers_q8) = if !do_early_moe && !self.man.c.moe_shortcut_pos1 {
                    let m = &self.moes[moe_idx];
                    let sh_w1 = &self.trunk[m.sh_w1];
                    let sh_w2 = &self.trunk[m.sh_w2];
                    let inter = self.man.c.moe_expert_hidden_dim as usize;
                    let shared_uses_aux = tc <= 16
                        && inter >= 4096
                        && (inter & 63) == 0
                        && (self.man.c.dim & 255) == 0
                        && sh_w1.w32
                        && sh_w1.fmt == WeightFmt::S8K
                        && sh_w2.fmt.is_sk();
                    if shared_uses_aux {
                        (None, self.trunk[m.down_proj].fmt.is_sk())
                    } else {
                        self.target_moe_sc_read_spec(moe_idx, tc)
                    }
                } else if !do_early_moe {
                    let m = &self.moes[moe_idx];
                    (None, self.trunk[m.down_proj].fmt.is_sk())
                } else {
                    (None, false)
                };
                if sc_clobbers_q8 {
                    return (None, None);
                }
                let m = &self.moes[moe_idx];
                let sh_w1 = &self.trunk[m.sh_w1];
                let main = WideNextRead {
                    r_logit: self.trunk[m.ffn_r].ptr(),
                    norm_w: self.trunk[m.ffn_norm].ptr(),
                    out_f32: if sh_w1.fmt.is_sk() {
                        0
                    } else {
                        self.d_x_norm.as_u64()
                    },
                    use_q8: sh_w1.fmt.is_sk(),
                    two_term: if sh_w1.fmt.is_sk() {
                        use_two_term_m(&self.opts, sh_w1.fmt, tc)
                    } else {
                        false
                    },
                };
                (Some(main), sc)
            }
            Some(_) => (None, None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_wide_write_for_next(
        &self,
        src_streams: u64,
        dst_streams: u64,
        u_a: u64,
        u_b_or_zero: u64,
        write_logit: u64,
        ret_logit: u64,
        tc: usize,
        can_fuse_wide: bool,
        next_pair: (Option<WideNextRead>, Option<WideNextRead>),
        err_ctx: &str,
    ) -> Result<PreReadState, String> {
        let c = &self.man.c;
        let (main, sc) = next_pair;
        if !can_fuse_wide || (main.is_none() && sc.is_none()) {
            self.k
                .wide_write(
                    src_streams,
                    dst_streams,
                    u_a,
                    u_b_or_zero,
                    write_logit,
                    ret_logit,
                    tc as i32,
                    c.num_residuals,
                    c.dim,
                    c.wide_max_forget,
                    &self.stream,
                )
                .map_err(|e| format!("{err_ctx}: {e}"))?;
            return Ok(PreReadState::default());
        }
        let q8_main = self.q8_scratch();
        let q8_aux = self.q8_aux_scratch();
        let zero_q8 = SkQ8ActScratch::default();
        let (r_l, nw, out_m, qm, two_m) = match main {
            Some(m) => (
                m.r_logit,
                m.norm_w,
                m.out_f32,
                if m.use_q8 { &q8_main } else { &zero_q8 },
                m.two_term,
            ),
            None => (0, 0, 0, &zero_q8, false),
        };
        let (sr_l, snw, out_s, qs, two_s) = match sc {
            Some(s) => (
                s.r_logit,
                s.norm_w,
                s.out_f32,
                if s.use_q8 { Some(&q8_aux) } else { None },
                s.two_term,
            ),
            None => (0, 0, 0, None, false),
        };
        self.k
            .wide_write_rmsnorm_q8(
                src_streams,
                dst_streams,
                u_a,
                u_b_or_zero,
                write_logit,
                ret_logit,
                c.wide_max_forget,
                r_l,
                nw,
                out_m,
                qm,
                self.trunk_fwht,
                two_m,
                sr_l,
                snw,
                out_s,
                qs,
                self.trunk_fwht,
                two_s,
                tc as i32,
                c.num_residuals,
                c.dim,
                c.norm_eps,
                &self.stream,
            )
            .map_err(|e| format!("{err_ctx}_rmsnorm_q8: {e}"))?;
        Ok(PreReadState {
            main_q8_two: main.filter(|m| m.use_q8).map(|m| m.two_term),
            main_f32_ready: main.is_some_and(|m| m.out_f32 != 0),
            sc_q8_two: sc.filter(|s| s.use_q8).map(|s| s.two_term),
            sc_f32_ready: sc.is_some_and(|s| s.out_f32 != 0),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_target_relu2_ffn(
        &self,
        streams_in: u64,
        r_logit: u64,
        norm_w: u64,
        w1_idx: usize,
        w2_idx: usize,
        inter_dim: usize,
        d_y_out: u64,
        tc: usize,
        pre: PreReadState,
        label: &str,
    ) -> Result<(), String> {
        let c = &self.man.c;
        let tc_i = tc as i32;
        let w1 = &self.trunk[w1_idx];
        let w2 = &self.trunk[w2_idx];
        if tc <= 32
            && inter_dim >= 4096
            && (inter_dim & 63) == 0
            && (c.dim & 255) == 0
            && w1.w32
            && w1.fmt == WeightFmt::S8K
            && w2.fmt.is_sk()
        {
            let two1 = use_two_term_m(&self.opts, w1.fmt, tc);
            let two2 = use_two_term_m(&self.opts, w2.fmt, tc);
            let q8_in = self.q8_scratch();
            if pre.main_q8_two != Some(two1) {
                self.prof.add_launches(1);
                self.k
                    .wide_read_rmsnorm_q8(
                        streams_in,
                        r_logit,
                        norm_w,
                        0,
                        &q8_in,
                        tc_i,
                        c.num_residuals,
                        c.dim,
                        c.norm_eps,
                        self.trunk_fwht,
                        two1,
                        &self.stream,
                    )
                    .map_err(|e| format!("{label} wide_read_q8: {e}"))?;
            }
            let q8_mid = self.q8_aux_scratch();
            let use_wmma = self.eff_use_wmma(tc);
            self.prof.add_launches(1);
            self.k
                .linear_s8k_w32_preq_relu2_fwht_q8_ex(
                    w1.ptr(),
                    w1.rows as i32,
                    w1.cols as i32,
                    &q8_in,
                    &q8_mid,
                    0,
                    tc_i,
                    c.squared_relu_clamp_scale,
                    self.trunk_fwht,
                    two1,
                    two2,
                    use_wmma,
                    &self.stream,
                )
                .map_err(|e| format!("{label} linear_s8k_w32_preq_relu2_fwht_q8_ex: {e}"))?;
            return self.call_linear_sk_preq(w2, &q8_mid, d_y_out, tc_i, two2, label);
        }

        if w1.fmt.is_sk() {
            let two1 = use_two_term_m(&self.opts, w1.fmt, tc);
            if pre.main_q8_two == Some(two1) {
                let q8 = self.q8_scratch();
                self.call_linear_sk_preq(w1, &q8, self.d_ffn_h.as_u64(), tc_i, two1, label)?;
            } else {
                self.run_wide_norm_linear(
                    streams_in,
                    r_logit,
                    norm_w,
                    w1,
                    0,
                    self.d_ffn_h.as_u64(),
                    tc_i,
                    self.trunk_fwht,
                )?;
            }
        } else if pre.main_f32_ready {
            self.run_linear_tensor(w1, self.d_x_norm.as_u64(), self.d_ffn_h.as_u64(), tc_i, self.trunk_fwht)?;
        } else {
            self.run_wide_norm_linear(
                streams_in,
                r_logit,
                norm_w,
                w1,
                0,
                self.d_ffn_h.as_u64(),
                tc_i,
                self.trunk_fwht,
            )?;
        }

        if w2.fmt.is_sk() {
            let two2 = use_two_term_m(&self.opts, w2.fmt, tc);
            let q8 = self.q8_scratch();
            self.prof.add_launches(1);
            self.k
                .clamped_relu2_fwht_q8(
                    self.d_ffn_h.as_u64(),
                    0,
                    &q8,
                    tc_i,
                    inter_dim as i32,
                    c.squared_relu_clamp_scale,
                    self.trunk_fwht,
                    two2,
                    &self.stream,
                )
                .map_err(|e| format!("{label} clamped_relu2_fwht_q8: {e}"))?;
            self.call_linear_sk_preq(w2, &q8, d_y_out, tc_i, two2, label)
        } else {
            self.prof.add_launches(1);
            self.k
                .clamped_relu2(
                    self.d_ffn_h.as_u64(),
                    self.d_ffn_h.as_u64(),
                    tc * inter_dim,
                    c.squared_relu_clamp_scale,
                    &self.stream,
                )
                .map_err(|e| format!("{label} clamped_relu2: {e}"))?;
            self.run_linear_target(w2_idx, self.d_ffn_h.as_u64(), d_y_out, tc_i)
        }
    }

    #[inline]
    fn grouped_moe_bufs(&self, tc: usize, exp_fmt: WeightFmt, two_term: bool) -> GroupedMoeBuffers {
        let topk = self.man.c.moe_topk.max(1) as usize;
        let inter = self.man.c.moe_expert_hidden_dim as usize;
        let latent = self.man.c.moe_expert_latent_dim as usize;
        let p = tc * topk;
        let ng_inter = (inter / 64).max(1);
        let base = self.d_stage_scratch.as_u64();
        let q0_bytes = align64((p * inter) as u64);
        let d0_bytes = align64((p * ng_inter * 4) as u64);
        let q0 = base;
        let d0 = q0 + q0_bytes;
        let (q1, d1, sk_end) = if two_term {
            let q1 = d0 + d0_bytes;
            let d1 = q1 + q0_bytes;
            (q1, d1, d1 + d0_bytes)
        } else {
            (0, 0, d0 + d0_bytes)
        };
        let mxfp4_end = base + align64((p * inter * 4) as u64);
        let h_end = if exp_fmt == WeightFmt::Mxfp4 {
            mxfp4_end.max(sk_end)
        } else {
            sk_end
        };
        let use_ypairs = (latent & 63) == 0;
        let y_pairs = if use_ypairs { h_end } else { 0 };
        GroupedMoeBuffers {
            groups: self.d_gpu_groups.as_u64(),
            tok_ids: self.d_moe_tok_ids.as_u64(),
            pair_w: self.d_moe_pair_w.as_u64(),
            orig_pair_ids: if use_ypairs {
                self.d_moe_orig_pair_ids.as_u64()
            } else {
                0
            },
            y_pairs,
            sdot_grps: self.d_moe_sdot_grps.as_u64(),
            wmma_tiles: self.d_moe_wmma_tiles.as_u64(),
            counts: self.d_moe_counts.as_u64(),
            cpu_cnt_opt: self.d_moe_counts.as_u64() + 7 * 4,
            z_q8: self.q8_scratch(),
            h_q8: SkQ8ActScratch {
                q0,
                q1,
                d0,
                d1,
                cap_elems: p * inter,
            },
            h_pairs_f32: base,
        }
    }

    #[inline]
    fn graph_s_bucket(end_pos: usize, max_ctx: usize) -> usize {
        let b = if end_pos <= 2048 {
            2048
        } else {
            ((end_pos + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE) * KV_PAGE_SIZE
        };
        b.min(max_ctx.max(end_pos))
    }

    fn ensure_target_pages(&mut self, end_pos: usize) -> Result<(), String> {
        let mut newly = 0usize;
        for a in &mut self.attns {
            newly += a.kv.ensure_pages(end_pos)?;
        }
        if newly > 0 {
            self.target_kv_page_epoch += 1;
        }
        Ok(())
    }

    fn ensure_mtp_pages(&mut self, end_pos: usize) -> Result<(), String> {
        let mut newly = 0usize;
        for ml in &mut self.mtp_layers {
            newly += ml.kv.ensure_pages(end_pos)?;
        }
        if newly > 0 {
            self.mtp_kv_page_epoch += 1;
        }
        Ok(())
    }

    #[inline]
    fn reset_doorbell_counters(&mut self) {
        if let Some(pool) = self.cpu_experts.as_ref() {
            pool.reset_auto_done_seq();
        }
        unsafe {
            (*(self.h_doorbell_seq.host_ptr() as *const std::sync::atomic::AtomicU64))
                .store(0, std::sync::atomic::Ordering::Release);
            (*(self.h_cpu_done_seq.host_ptr() as *const std::sync::atomic::AtomicU64))
                .store(0, std::sync::atomic::Ordering::Release);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.doorbell_seq_issued = 0;
    }

    #[inline]
    fn eff_use_wmma(&self, m: usize) -> bool {
        self.opts.use_wmma && (!self.opts.full_mtp_vocab || m > 8)
    }

    #[inline]
    fn call_linear_sk_preq(
        &self,
        w: &DevTensor,
        q8: &SkQ8ActScratch,
        d_y: u64,
        m: i32,
        two_term: bool,
        label: &str,
    ) -> Result<(), String> {
        let use_wmma = self.eff_use_wmma(m.max(0) as usize);
        self.prof.add_launches(1);
        if w.w32 {
            self.k
                .linear_sk_preq_w32(
                    w.fmt,
                    w.ptr(),
                    w.rows as i32,
                    w.cols as i32,
                    q8,
                    d_y,
                    m,
                    two_term,
                    use_wmma,
                    &self.stream,
                )
                .map_err(|e| format!("{label}: {e}"))
        } else {
            self.k
                .linear_sk_preq(
                    w.fmt,
                    w.ptr(),
                    w.rows as i32,
                    w.cols as i32,
                    q8,
                    d_y,
                    m,
                    two_term,
                    use_wmma,
                    &self.stream,
                )
                .map_err(|e| format!("{label}: {e}"))
        }
    }

    fn run_linear_tensor(&self, w: &DevTensor, d_x: u64, d_y: u64, m: i32, do_fwht: bool) -> Result<(), String> {
        assert!(!w.bitplane, "bitplane weight matrix must be dispatched via bitplane vhead kernels");
        if w.bf16x2 {
            self.prof.add_launches(1);
            if self.opts.use_wmma && m >= 4 {
                return self
                    .k
                    .linear_bf16x2_wmma(
                        w.ptr(),
                        w.rows as i32,
                        w.cols as i32,
                        d_x,
                        d_y,
                        m,
                        &self.stream,
                    )
                    .map_err(|e| format!("linear_bf16x2_wmma: {e}"));
            } else {
                return self
                    .k
                    .linear_bf16x2_gemv(
                        w.ptr(),
                        w.rows as i32,
                        w.cols as i32,
                        d_x,
                        d_y,
                        m,
                        &self.stream,
                    )
                    .map_err(|e| format!("linear_bf16x2_gemv: {e}"));
            }
        }
        let mut x_in = d_x;
        if do_fwht && w.fmt.is_sk() {
            if (w.cols % 64) == 0 {
                let two = use_two_term_m(&self.opts, w.fmt, m.max(1) as usize);
                let q8 = self.q8_scratch();
                self.prof.add_launches(1);
                self.k
                    .fwht64_quant_q8_g64(d_x, &q8, m, w.cols as i32, two, &self.stream)
                    .map_err(|e| format!("fwht64_quant_q8_g64: {e}"))?;
                return self.call_linear_sk_preq(w, &q8, d_y, m, two, "fwht64_q8 preq");
            }
            self.prof.add_launches(1);
            self.k
                .fwht64_f32(d_x, self.d_x_tmp.as_u64(), m, w.cols as i32, &self.stream)
                .map_err(|e| format!("fwht64: {e}"))?;
            x_in = self.d_x_tmp.as_u64();
        }
        let two = use_two_term_m(&self.opts, w.fmt, m.max(1) as usize);
        let q8 = self.q8_scratch();
        let use_wmma = self.eff_use_wmma(m.max(0) as usize);
        self.prof.add_launches(if w.fmt.is_sk() { 2 } else { 1 });
        if w.w32 {
            self.k
                .linear_sk_w32(
                    w.fmt,
                    w.ptr(),
                    w.rows as i32,
                    w.cols as i32,
                    x_in,
                    Some(&q8),
                    d_y,
                    m,
                    two,
                    use_wmma,
                    &self.stream,
                )
                .map_err(|e| format!("linear_sk_w32: {e}"))
        } else {
            self.k
                .linear_sk(
                    w.fmt,
                    w.ptr(),
                    w.rows as i32,
                    w.cols as i32,
                    x_in,
                    Some(&q8),
                    d_y,
                    m,
                    two,
                    use_wmma,
                    &self.stream,
                )
                .map_err(|e| format!("linear_sk: {e}"))
        }
    }

    #[inline]
    fn run_linear_target(&self, tidx: usize, d_x: u64, d_y: u64, m: i32) -> Result<(), String> {
        self.run_linear_tensor(&self.trunk[tidx], d_x, d_y, m, self.trunk_fwht)
    }

    #[inline]
    fn run_linear_mtp(&self, tidx: usize, d_x: u64, d_y: u64, m: i32) -> Result<(), String> {
        self.run_linear_tensor(&self.mtp_trunk[tidx], d_x, d_y, m, self.mtp_trunk_fwht)
    }

    fn run_wide_norm_linear(
        &self,
        streams: u64,
        r_logit: u64,
        norm_w: u64,
        w: &DevTensor,
        out_f32_or_zero: u64,
        d_y: u64,
        tc: i32,
        do_fwht: bool,
    ) -> Result<(), String> {
        let c = &self.man.c;
        if w.fmt.is_sk() {
            let two = use_two_term_m(&self.opts, w.fmt, tc.max(1) as usize);
            let q8 = self.q8_scratch();
            self.prof.add_launches(1);
            self.k
                .wide_read_rmsnorm_q8(
                    streams,
                    r_logit,
                    norm_w,
                    out_f32_or_zero,
                    &q8,
                    tc,
                    c.num_residuals,
                    c.dim,
                    c.norm_eps,
                    do_fwht,
                    two,
                    &self.stream,
                )
                .map_err(|e| format!("wide_read_rmsnorm_q8: {e}"))?;
            self.call_linear_sk_preq(w, &q8, d_y, tc, two, "linear_sk_preq")
        } else {
            let x_dst = if out_f32_or_zero != 0 {
                out_f32_or_zero
            } else {
                self.d_x_norm.as_u64()
            };
            self.prof.add_launches(1);
            self.k
                .wide_read_rmsnorm(
                    streams,
                    r_logit,
                    norm_w,
                    x_dst,
                    tc,
                    c.num_residuals,
                    c.dim,
                    c.norm_eps,
                    &self.stream,
                )
                .map_err(|e| format!("wide_read_rmsnorm: {e}"))?;
            self.run_linear_tensor(w, x_dst, d_y, tc, do_fwht)
        }
    }

    fn embed_tokens_to_gpu(&mut self, ids: &[i32], d_dst: u64) -> Result<(), String> {
        let tc = ids.len();
        if self.emb.mapped_dev_ptr != 0 {
            if tc <= MAX_SPEC_BATCH {
                let slot = self.h_prompt_tok_stage_cursor & 7;
                self.h_prompt_tok_stage_cursor = self.h_prompt_tok_stage_cursor.wrapping_add(1);
                let base = slot * MAX_SPEC_BATCH;
                self.h_prompt_tok_ids_pinned.as_mut_slice()[base..base + tc]
                    .copy_from_slice(&ids[..tc]);
                unsafe {
                    check_hip(
                        gpu_kernels::ffi::hipMemcpyAsync(
                            self.d_prompt_tok_ids.as_u64() as *mut std::ffi::c_void,
                            self.h_prompt_tok_ids_pinned.host_ptr().add(base)
                                as *const std::ffi::c_void,
                            tc * 4,
                            gpu_kernels::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            self.stream.raw(),
                        ),
                        "hipMemcpyAsync(prompt_tok_ids)",
                    )
                    .map_err(|e| format!("H2D token ids: {e}"))?;
                }
            } else {
                self.d_prompt_tok_ids
                    .copy_from_host(&ids[..tc])
                    .map_err(|e| format!("H2D token ids: {e}"))?;
            }
            if self.emb.w32 {
                self.k
                    .embed_gather_mapped_w32(
                        self.d_prompt_tok_ids.as_u64(),
                        tc as i32,
                        self.emb.mapped_dev_ptr,
                        self.emb.fmt,
                        self.emb.vocab as i32,
                        self.emb.dim as i32,
                        d_dst,
                        &self.stream,
                    )
                    .map_err(|e| format!("embed_gather_mapped_w32: {e}"))?;
            } else {
                self.k
                    .embed_gather_mapped(
                        self.d_prompt_tok_ids.as_u64(),
                        tc as i32,
                        self.emb.mapped_dev_ptr,
                        self.emb.fmt,
                        self.emb.vocab as i32,
                        self.emb.dim as i32,
                        d_dst,
                        &self.stream,
                    )
                    .map_err(|e| format!("embed_gather_mapped: {e}"))?;
            }
        } else {
            let dim = self.emb.dim;
            self.emb.decode_host(ids, &mut self.h_emb_pinned.as_mut_slice()[..tc * dim]);
            let bytes = tc * dim * 4;
            unsafe {
                check_hip(
                    gpu_kernels::ffi::hipMemcpyAsync(
                        d_dst as *mut std::ffi::c_void,
                        self.h_emb_pinned.host_ptr() as *const std::ffi::c_void,
                        bytes,
                        gpu_kernels::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                        self.stream.raw(),
                    ),
                    "hipMemcpyAsync(emb)",
                )
                .map_err(|e| format!("emb H2D: {e}"))?;
            }
            self.ev_emb_h2d
                .record(&self.stream)
                .map_err(|e| format!("ev_emb_h2d: {e}"))?;
        }
        Ok(())
    }

    fn max_tc_for_scores(&self, start_pos: usize, rem: usize, topk: usize) -> usize {
        let chunk = (self.opts.chunk_size as usize).max(1);
        let mut tc = rem.min(chunk);
        if start_pos + tc <= topk {
            return tc;
        }
        while tc > 1 && tc * (start_pos + tc) > self.idx_scores_cap {
            tc = (tc / 2).max(1);
        }
        tc
    }

    fn sync_extra_vocab_ids(&mut self) -> Result<i32, String> {
        if let Some((off, slice)) = self.extra_vocab.pending_upload() {
            if off == 0 && !self.extra_vocab.extra_ids.is_empty() && slice.len() == self.extra_vocab.extra_ids.len() {
                // Newly populated run: ensure tail slots are -1 before uploading active ids
            }
            self.d_extra_vocab_ids
                .copy_from_host_at(off, slice)
                .map_err(|e| format!("H2D d_extra_vocab_ids: {e}"))?;
            self.extra_vocab.mark_uploaded();
        }
        Ok(self.extra_vocab.extra_ids.len() as i32)
    }

    fn reset_extra_vocab_device(&mut self) -> Result<(), String> {
        self.extra_vocab.clear();
        let neg = vec![-1i32; MAX_EXTRA_VOCAB_IDS];
        self.d_extra_vocab_ids
            .copy_from_host(&neg)
            .map_err(|e| format!("H2D reset d_extra_vocab_ids: {e}"))?;
        Ok(())
    }

    #[inline]
    fn target_moe_dispatch_info(
        &self,
        moe_idx: usize,
        tc: usize,
    ) -> (bool, usize, u64, bool, bool, bool) {
        let n_exp = self.man.n_experts_per_layer;
        let m = &self.moes[moe_idx];
        let has_dec = m.d_descs_decode.is_some();
        let dec_tc_limit = if self.prefill_warm_in_pool && self.opts.decode_gpu_experts < 0 {
            self.prefill_warm_min_tc.saturating_sub(1)
        } else {
            MAX_SPEC_BATCH
        };
        let use_dec = has_dec
            && (self.opts.decode_gpu_experts >= 0 || self.prefill_warm_in_pool)
            && tc <= dec_tc_limit;
        let active_n_gpu = if use_dec {
            m.n_decode_gpu_resident
        } else {
            m.n_gpu_resident
        };
        let active_descs_ptr = if use_dec {
            m.d_descs_decode.as_ref().unwrap().as_u64()
        } else {
            m.d_descs.as_u64()
        };
        let active_w32 = if use_dec {
            m.decode_w32_layout
        } else {
            m.w32_layout
        };
        let has_cpu = active_n_gpu < n_exp;
        let need_prefill_cpu_mask = has_dec && !use_dec && has_cpu && !self.prefill_warm_in_pool;
        (
            use_dec,
            active_n_gpu,
            active_descs_ptr,
            active_w32,
            has_cpu,
            need_prefill_cpu_mask,
        )
    }

    fn drain_pending_auto_jobs(&mut self, gpu_hits_acc: &mut u64) -> Result<(), String> {
        if self.pending_auto_jobs.is_empty() {
            return Ok(());
        }
        let mut max_cpu_seq = 0u64;
        let mut max_db_seq = 0u64;
        for &(seq, _, _, _, has_cpu, _) in &self.pending_auto_jobs {
            if has_cpu && seq > max_cpu_seq {
                max_cpu_seq = seq;
            }
            if seq > max_db_seq {
                max_db_seq = seq;
            }
        }
        if max_cpu_seq > 0 {
            if let Some(pool) = self.cpu_experts.as_ref() {
                pool.wait_autonomous_done(max_cpu_seq);
            }
        }
        if max_db_seq > 0 {
            wait_doorbell_seq(self.h_doorbell_seq.host_ptr(), max_db_seq, &self.stream)?;
        }
        let n_jobs = self.pending_auto_jobs.len();
        for i in 0..n_jobs {
            let (_, slot, moe_idx, p, _, use_dec) = self.pending_auto_jobs[i];
            if moe_idx >= self.moes.len() {
                continue;
            }
            let m = &self.moes[moe_idx];
            let active_n_gpu = if use_dec {
                m.n_decode_gpu_resident
            } else {
                m.n_gpu_resident
            };
            if !self.record_routing && active_n_gpu == 0 {
                continue;
            }
            let pkt_base = slot * self.doorbell_slot_words;
            let h_idx = unsafe {
                std::slice::from_raw_parts(
                    self.h_doorbell_payload.host_ptr().add(pkt_base) as *const i32,
                    p,
                )
            };
            let descs = if use_dec && !m.h_descs_decode.is_empty() {
                &m.h_descs_decode
            } else {
                &m.h_descs
            };
            *gpu_hits_acc += count_moe_hits_raw(
                self.record_routing,
                &mut self.routing_counts,
                moe_idx,
                h_idx,
                descs,
            );
        }
        self.pending_auto_jobs.clear();
        self.d2h_in_flight = false;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gdp_recurrence(
        &self,
        g_idx: usize,
        d_gdp_proj: u64,
        tc: usize,
        gated_out: Option<(u64, u64)>,
        tree_parents: Option<&[i32]>,
        d_ctrl: u64,
        branch_s_scratch: u64,
    ) -> Result<(), String> {
        let c = &self.man.c;
        let tc_i = tc as i32;
        let c_q = (c.gdp_n_qk_heads * c.gdp_qk_head_dim) as usize;
        let c_k = (c.gdp_n_qk_heads * c.gdp_num_householder * c.gdp_qk_head_dim) as usize;
        let c_v = (c.gdp_n_v_heads * c.gdp_num_householder * c.gdp_v_head_dim) as usize;
        let c_o = (c.gdp_n_v_heads * c.gdp_v_head_dim) as usize;
        let c_beta = (c.gdp_n_v_heads * c.gdp_num_householder) as usize;
        let c_decay = c.gdp_n_v_heads as usize;
        let n_gdp_stack = c_q + c_k + c_v + c_o + c_beta + c_decay;
        let off_k = c_q;
        let off_v = off_k + c_k;
        let off_og = off_v + c_v;
        let off_beta = off_og + c_o;
        let off_decay = off_beta + c_beta;
        let g = &self.gdps[g_idx];

        let q_inv_sqrt_dk = 1.0f32 / (c.gdp_qk_head_dim as f32).sqrt();
        if tree_parents.is_some() || d_ctrl != 0 {
            assert!(
                c.gdp_qk_head_dim <= 256 && tc <= 16 && branch_s_scratch != 0,
                "GDP tree path requires d_k <= 256, tc <= 16, and branch_s_scratch != 0"
            );
            let [tp_lo, tp_hi] = match tree_parents {
                Some(parents) if d_ctrl == 0 => pack_tree_parents_u64x2(parents),
                _ => [0u64, 0u64],
            };
            self.k
                .gdp_conv_silu_l2norm_tree_t16(
                    d_gdp_proj,
                    d_gdp_proj + (off_k * 4) as u64,
                    d_gdp_proj + (off_v * 4) as u64,
                    n_gdp_stack as i32,
                    g.d_conv_q,
                    g.d_conv_k,
                    g.d_conv_v,
                    self.trunk[g.q_conv].ptr(),
                    self.trunk[g.k_conv].ptr(),
                    self.trunk[g.v_conv].ptr(),
                    self.d_q0_addr,
                    self.d_k0_addr,
                    self.d_v0_addr,
                    tc_i,
                    c.gdp_n_qk_heads,
                    c.gdp_num_householder,
                    c.gdp_qk_head_dim,
                    c_v as i32,
                    q_inv_sqrt_dk,
                    1e-6,
                    0,
                    0,
                    0,
                    0,
                    0,
                    tp_lo,
                    tp_hi,
                    d_ctrl,
                    &self.stream,
                )
                .map_err(|e| format!("gdp_conv_silu_l2norm_tree_t16: {e}"))?;
            if let Some((o_norm_out, norm_w)) = gated_out {
                if c.gdp_qk_head_dim == 128
                    && c.gdp_v_head_dim == 128
                    && c.gdp_num_householder == 3
                {
                    self.k
                        .gdp_recurrent_scan_gated_tree_t16(
                            self.d_q0_addr,
                            self.d_k0_addr,
                            self.d_v0_addr,
                            d_gdp_proj + (off_decay * 4) as u64,
                            d_gdp_proj + (off_beta * 4) as u64,
                            self.trunk[g.dt_bias].ptr(),
                            self.trunk[g.a_log].ptr(),
                            g.d_s,
                            o_norm_out,
                            0,
                            branch_s_scratch,
                            d_gdp_proj + (off_og * 4) as u64,
                            norm_w,
                            tc_i,
                            c.gdp_n_qk_heads,
                            c.gdp_n_v_heads,
                            c.gdp_num_householder,
                            c.gdp_qk_head_dim,
                            c.gdp_v_head_dim,
                            n_gdp_stack as i32,
                            n_gdp_stack as i32,
                            c.gdp_has_decay_lb,
                            c.gdp_decay_lower_bound,
                            c.norm_eps,
                            0,
                            0,
                            0,
                            tp_lo,
                            tp_hi,
                            d_ctrl,
                            &self.stream,
                        )
                        .map_err(|e| format!("gdp_recurrent_scan_gated_tree_t16: {e}"))?;
                } else if c.gdp_qk_head_dim == 128
                    && c.gdp_v_head_dim <= 64
                    && c.gdp_num_householder == 3
                {
                    self.k
                        .gdp_recurrent_scan_tree_gated(
                            self.d_q0_addr,
                            self.d_k0_addr,
                            self.d_v0_addr,
                            d_gdp_proj + (off_decay * 4) as u64,
                            d_gdp_proj + (off_beta * 4) as u64,
                            self.trunk[g.dt_bias].ptr(),
                            self.trunk[g.a_log].ptr(),
                            g.d_s,
                            o_norm_out,
                            0,
                            branch_s_scratch,
                            d_gdp_proj + (off_og * 4) as u64,
                            norm_w,
                            tc_i,
                            c.gdp_n_qk_heads,
                            c.gdp_n_v_heads,
                            c.gdp_num_householder,
                            c.gdp_qk_head_dim,
                            c.gdp_v_head_dim,
                            n_gdp_stack as i32,
                            n_gdp_stack as i32,
                            c.gdp_has_decay_lb,
                            c.gdp_decay_lower_bound,
                            c.norm_eps,
                            0,
                            0,
                            0,
                            tp_lo,
                            tp_hi,
                            d_ctrl,
                            &self.stream,
                        )
                        .map_err(|e| format!("gdp_recurrent_scan_tree_gated: {e}"))?;
                } else {
                    let o_raw = self.d_o_addr;
                    self.k
                        .gdp_recurrent_scan_tree_t16(
                            self.d_q0_addr,
                            self.d_k0_addr,
                            self.d_v0_addr,
                            d_gdp_proj + (off_decay * 4) as u64,
                            d_gdp_proj + (off_beta * 4) as u64,
                            self.trunk[g.dt_bias].ptr(),
                            self.trunk[g.a_log].ptr(),
                            g.d_s,
                            o_raw,
                            branch_s_scratch,
                            tc_i,
                            c.gdp_n_qk_heads,
                            c.gdp_n_v_heads,
                            c.gdp_num_householder,
                            c.gdp_qk_head_dim,
                            c.gdp_v_head_dim,
                            n_gdp_stack as i32,
                            c.gdp_has_decay_lb,
                            c.gdp_decay_lower_bound,
                            0,
                            0,
                            0,
                            tp_lo,
                            tp_hi,
                            d_ctrl,
                            &self.stream,
                        )
                        .map_err(|e| format!("gdp_recurrent_scan_tree_t16: {e}"))?;
                    self.k
                        .gdp_rmsnorm_gated(
                            o_raw,
                            d_gdp_proj + (off_og * 4) as u64,
                            norm_w,
                            o_norm_out,
                            tc_i,
                            c.gdp_n_v_heads,
                            c.gdp_v_head_dim,
                            n_gdp_stack as i32,
                            c.norm_eps,
                            &self.stream,
                        )
                        .map_err(|e| format!("gdp_rmsnorm_gated(tree): {e}"))?;
                }
            } else {
                let o_raw = self.d_o_addr;
                self.k
                    .gdp_recurrent_scan_tree_t16(
                        self.d_q0_addr,
                        self.d_k0_addr,
                        self.d_v0_addr,
                        d_gdp_proj + (off_decay * 4) as u64,
                        d_gdp_proj + (off_beta * 4) as u64,
                        self.trunk[g.dt_bias].ptr(),
                        self.trunk[g.a_log].ptr(),
                        g.d_s,
                        o_raw,
                        branch_s_scratch,
                        tc_i,
                        c.gdp_n_qk_heads,
                        c.gdp_n_v_heads,
                        c.gdp_num_householder,
                        c.gdp_qk_head_dim,
                        c.gdp_v_head_dim,
                        n_gdp_stack as i32,
                        c.gdp_has_decay_lb,
                        c.gdp_decay_lower_bound,
                        0,
                        0,
                        0,
                        tp_lo,
                        tp_hi,
                        d_ctrl,
                        &self.stream,
                    )
                    .map_err(|e| format!("gdp_recurrent_scan_tree_t16: {e}"))?;
            }
            return Ok(());
        }

        if tc <= 16 && c.gdp_qk_head_dim <= 256 {
            self.k
                .gdp_conv_silu_l2norm(
                    d_gdp_proj,
                    d_gdp_proj + (off_k * 4) as u64,
                    d_gdp_proj + (off_v * 4) as u64,
                    n_gdp_stack as i32,
                    g.d_conv_q,
                    g.d_conv_k,
                    g.d_conv_v,
                    self.trunk[g.q_conv].ptr(),
                    self.trunk[g.k_conv].ptr(),
                    self.trunk[g.v_conv].ptr(),
                    self.d_q0_addr,
                    self.d_k0_addr,
                    self.d_v0_addr,
                    tc_i,
                    c.gdp_n_qk_heads,
                    c.gdp_num_householder,
                    c.gdp_qk_head_dim,
                    c_v as i32,
                    q_inv_sqrt_dk,
                    1e-6,
                    0,
                    0,
                    0,
                    0,
                    0,
                    &self.stream,
                )
                .map_err(|e| format!("gdp_conv_silu_l2norm: {e}"))?;
        } else {
            self.k
                .gdp_conv_silu_update_all(
                    d_gdp_proj,
                    d_gdp_proj + (off_k * 4) as u64,
                    d_gdp_proj + (off_v * 4) as u64,
                    n_gdp_stack as i32,
                    g.d_conv_q,
                    g.d_conv_k,
                    g.d_conv_v,
                    self.trunk[g.q_conv].ptr(),
                    self.trunk[g.k_conv].ptr(),
                    self.trunk[g.v_conv].ptr(),
                    self.d_q0_addr,
                    self.d_k0_addr,
                    self.d_v0_addr,
                    tc_i,
                    c_q as i32,
                    c_k as i32,
                    c_v as i32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    &self.stream,
                )
                .map_err(|e| format!("gdp_conv_silu: {e}"))?;

            let n_q_rows = tc_i * c.gdp_n_qk_heads;
            let n_k_rows = tc_i * c.gdp_n_qk_heads * c.gdp_num_householder;
            self.k
                .gdp_l2_norm_qk(
                    self.d_q0_addr,
                    self.d_k0_addr,
                    n_q_rows,
                    n_k_rows,
                    c.gdp_qk_head_dim,
                    q_inv_sqrt_dk,
                    1e-6,
                    &self.stream,
                )
                .map_err(|e| format!("gdp_l2_norm_qk: {e}"))?;
        }

        if let Some((o_norm_out, norm_w)) = gated_out {
            let d_o_scratch = if self.opts.full_mtp_vocab {
                self.d_o_addr
            } else {
                0
            };
            self.k
                .gdp_recurrent_scan_gated(
                    self.d_q0_addr,
                    self.d_k0_addr,
                    self.d_v0_addr,
                    d_gdp_proj + (off_decay * 4) as u64,
                    d_gdp_proj + (off_beta * 4) as u64,
                    self.trunk[g.dt_bias].ptr(),
                    self.trunk[g.a_log].ptr(),
                    g.d_s,
                    o_norm_out,
                    d_o_scratch,
                    d_gdp_proj + (off_og * 4) as u64,
                    norm_w,
                    tc_i,
                    c.gdp_n_qk_heads,
                    c.gdp_n_v_heads,
                    c.gdp_num_householder,
                    c.gdp_qk_head_dim,
                    c.gdp_v_head_dim,
                    n_gdp_stack as i32,
                    n_gdp_stack as i32,
                    c.gdp_has_decay_lb,
                    c.gdp_decay_lower_bound,
                    c.norm_eps,
                    0,
                    0,
                    0,
                    &self.stream,
                )
                .map_err(|e| format!("gdp_recurrent_scan_gated: {e}"))
        } else {
            self.k
                .gdp_recurrent_scan(
                    self.d_q0_addr,
                    self.d_k0_addr,
                    self.d_v0_addr,
                    d_gdp_proj + (off_decay * 4) as u64,
                    d_gdp_proj + (off_beta * 4) as u64,
                    self.trunk[g.dt_bias].ptr(),
                    self.trunk[g.a_log].ptr(),
                    g.d_s,
                    self.d_o_addr,
                    tc_i,
                    c.gdp_n_qk_heads,
                    c.gdp_n_v_heads,
                    c.gdp_num_householder,
                    c.gdp_qk_head_dim,
                    c.gdp_v_head_dim,
                    n_gdp_stack as i32,
                    c.gdp_has_decay_lb,
                    c.gdp_decay_lower_bound,
                    0,
                    0,
                    0,
                    &self.stream,
                )
                .map_err(|e| format!("gdp_recurrent_scan: {e}"))
        }
    }

    fn replay_gdp_from_proj_cache_path(&self, accepted_nodes: &[usize]) -> Result<(), String> {
        let (Some(ref d_gdp), Some(ref d_snap), Some(ref proj_cache)) =
            (&self.d_gdp_state, &self.d_gdp_snap, &self.d_gdp_proj_cache)
        else {
            return Ok(());
        };
        if self.gdp_state_floats == 0 || accepted_nodes.is_empty() {
            return Ok(());
        }
        self.dev
            .memcpy_d2d_async(
                d_gdp.as_u64(),
                d_snap.as_u64(),
                self.gdp_state_floats * 4,
                &self.stream,
            )
            .map_err(|e| format!("GDP snap restore D2D: {e}"))?;
        let c = &self.man.c;
        let c_q = (c.gdp_n_qk_heads * c.gdp_qk_head_dim) as usize;
        let c_k = (c.gdp_n_qk_heads * c.gdp_num_householder * c.gdp_qk_head_dim) as usize;
        let c_v = (c.gdp_n_v_heads * c.gdp_num_householder * c.gdp_v_head_dim) as usize;
        let c_o = (c.gdp_n_v_heads * c.gdp_v_head_dim) as usize;
        let c_beta = (c.gdp_n_v_heads * c.gdp_num_householder) as usize;
        let c_decay = c.gdp_n_v_heads as usize;
        let row_bytes = ((c_q + c_k + c_v + c_o + c_beta + c_decay) * 4) as u64;
        let base = proj_cache.as_u64();
        let slot_bytes = (self.gdp_proj_slot_floats * 4) as u64;
        let is_contiguous_prefix = accepted_nodes.iter().enumerate().all(|(i, &n)| i == n);
        let n_rep = accepted_nodes.len();
        for g_idx in 0..self.gdps.len() {
            let g_slot = base + (g_idx as u64) * slot_bytes;
            if !is_contiguous_prefix {
                for (dst_row, &src_node) in accepted_nodes.iter().enumerate().skip(1) {
                    if src_node != dst_row {
                        self.dev
                            .memcpy_d2d_async(
                                g_slot + (dst_row as u64) * row_bytes,
                                g_slot + (src_node as u64) * row_bytes,
                                row_bytes as usize,
                                &self.stream,
                            )
                            .map_err(|e| format!("GDP proj_cache compact D2D: {e}"))?;
                    }
                }
            }
            self.run_gdp_recurrence(g_idx, g_slot, n_rep, None, None, 0, 0)?;
        }
        Ok(())
    }

    fn replay_gdp_from_proj_cache_ctrl(&self) -> Result<(), String> {
        let (Some(_d_gdp), Some(ref d_snap), Some(ref proj_cache)) =
            (&self.d_gdp_state, &self.d_gdp_snap, &self.d_gdp_proj_cache)
        else {
            return Ok(());
        };
        if self.gdp_state_floats == 0 || self.gdps.is_empty() {
            return Ok(());
        }
        let c = &self.man.c;
        let c_q = (c.gdp_n_qk_heads * c.gdp_qk_head_dim) as usize;
        let c_k = (c.gdp_n_qk_heads * c.gdp_num_householder * c.gdp_qk_head_dim) as usize;
        let c_v = (c.gdp_n_v_heads * c.gdp_num_householder * c.gdp_v_head_dim) as usize;
        let c_o = (c.gdp_n_v_heads * c.gdp_v_head_dim) as usize;
        let c_beta = (c.gdp_n_v_heads * c.gdp_num_householder) as usize;
        let c_decay = c.gdp_n_v_heads as usize;
        let n_gdp_stack = c_q + c_k + c_v + c_o + c_beta + c_decay;
        let off_k = c_q;
        let off_v = off_k + c_k;
        let off_beta = off_v + c_v + c_o;
        let off_decay = off_beta + c_beta;
        if let Some(ref d_descs) = self.d_gdp_replay_descs {
            let max_conv_blocks =
                ((c.gdp_n_qk_heads * (1 + c.gdp_num_householder)) as usize + (c_v + 127) / 128)
                    as u32;
            let max_dv_blocks = ((c.gdp_v_head_dim as usize + 3) / 4) as u32;
            let scratch_layer_stride_elems = (16 * (c_q + c_k + c_v)) as u64;
            self.k
                .replay_gdp_all_layers_tree(
                    d_descs.as_u64(),
                    self.gdps.len() as i32,
                    max_conv_blocks,
                    max_dv_blocks,
                    c.gdp_n_v_heads as u32,
                    self.d_stage_scratch.as_u64(),
                    scratch_layer_stride_elems,
                    self.d_ctrl.as_u64(),
                    &self.stream,
                )
                .map_err(|e| format!("replay_gdp_all_layers_tree: {e}"))?;
            return Ok(());
        }
        let slot_bytes = (self.gdp_proj_slot_floats * 4) as u64;
        let proj_base = proj_cache.as_u64();
        let snap_base = d_snap.as_u64();
        let q_inv_sqrt_dk = 1.0f32 / (c.gdp_qk_head_dim as f32).sqrt();
        for g_idx in 0..self.gdps.len() {
            let g = &self.gdps[g_idx];
            let g_slot = proj_base + (g_idx as u64) * slot_bytes;
            self.k
                .replay_gdp_from_proj_cache_tree(
                    g_slot,
                    g_slot + (off_k * 4) as u64,
                    g_slot + (off_v * 4) as u64,
                    g_slot + (off_decay * 4) as u64,
                    g_slot + (off_beta * 4) as u64,
                    n_gdp_stack as i32,
                    snap_base + g.off_conv_q_bytes,
                    snap_base + g.off_conv_k_bytes,
                    snap_base + g.off_conv_v_bytes,
                    snap_base + g.off_s_bytes,
                    g.d_conv_q,
                    g.d_conv_k,
                    g.d_conv_v,
                    g.d_s,
                    self.trunk[g.q_conv].ptr(),
                    self.trunk[g.k_conv].ptr(),
                    self.trunk[g.v_conv].ptr(),
                    self.trunk[g.dt_bias].ptr(),
                    self.trunk[g.a_log].ptr(),
                    self.d_q0_addr,
                    self.d_k0_addr,
                    self.d_v0_addr,
                    0,
                    c.gdp_n_qk_heads,
                    c.gdp_n_v_heads,
                    c.gdp_num_householder,
                    c.gdp_qk_head_dim,
                    c.gdp_v_head_dim,
                    c.gdp_has_decay_lb,
                    c.gdp_decay_lower_bound,
                    q_inv_sqrt_dk,
                    1e-6,
                    self.d_ctrl.as_u64(),
                    &self.stream,
                )
                .map_err(|e| format!("replay_gdp_from_proj_cache_tree: {e}"))?;
        }
        Ok(())
    }

    fn dispatch_moe_d2h_or_doorbell(
        &mut self,
        tc: usize,
        topk: usize,
        latent: usize,
        use_doorbell: bool,
        slot: usize,
        seq: u64,
    ) -> Result<(), String> {
        let n_pairs = tc * topk;
        let n_z = tc * latent;
        let tot_words = 2 * n_pairs + n_z;
        if use_doorbell && tc <= 64.min(self.max_doorbell_tc) {
            self.prof.add_launches(1);
            let pay_dev = self.h_doorbell_payload.dev_ptr()
                + (slot * self.doorbell_slot_words * 4) as u64;
            self.k
                .write_moe_doorbell(
                    self.d_topk_idx.as_u64(),
                    self.d_topk_w.as_u64(),
                    self.d_z_rot.as_u64(),
                    pay_dev,
                    self.h_doorbell_seq.dev_ptr(),
                    n_pairs as i32,
                    n_z as i32,
                    seq,
                    &self.stream,
                )
                .map_err(|e| format!("write_moe_doorbell: {e}"))?;
            if !self.capturing_graph {
                let _ = self.stream.query();
            }
            return Ok(());
        }
        if self.d2h_in_flight {
            self.stream
                .wait_event(&self.ev_d2h)
                .map_err(|e| format!("stream wait ev_d2h: {e}"))?;
        }
        self.prof.add_launches(if use_doorbell { 2 } else { 1 });
        self.k
            .pack_moe_d2h(
                self.d_topk_idx.as_u64(),
                self.d_topk_w.as_u64(),
                self.d_z_rot.as_u64(),
                self.d_moe_d2h_pack.as_u64(),
                n_pairs as i32,
                n_z as i32,
                &self.stream,
            )
            .map_err(|e| format!("pack_moe_d2h: {e}"))?;
        self.ev_pack_ready
            .record(&self.stream)
            .map_err(|e| format!("ev_pack_ready: {e}"))?;
        self.d2h_stream
            .wait_event(&self.ev_pack_ready)
            .map_err(|e| format!("d2h wait_event: {e}"))?;
        let (dst_host_ptr, pay_dev_slot) = if use_doorbell {
            let off_words = slot * self.doorbell_slot_words;
            (
                unsafe { self.h_doorbell_payload.host_mut_ptr().add(off_words) },
                self.h_doorbell_payload.dev_ptr() + (off_words * 4) as u64,
            )
        } else {
            (self.h_moe_d2h_pinned.host_mut_ptr(), 0)
        };
        unsafe {
            check_hip(
                gpu_kernels::ffi::hipMemcpyAsync(
                    dst_host_ptr as *mut std::ffi::c_void,
                    self.d_moe_d2h_pack.as_u64() as *const std::ffi::c_void,
                    tot_words * 4,
                    gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                    self.d2h_stream.raw(),
                ),
                "D2H moe_pack",
            )
            .map_err(|e| format!("D2H moe_pack: {e}"))?;
        }
        self.ev_d2h
            .record(&self.d2h_stream)
            .map_err(|e| format!("ev_d2h: {e}"))?;
        self.d2h_in_flight = true;
        if use_doorbell {
            self.k
                .write_moe_doorbell(
                    0,
                    0,
                    0,
                    pay_dev_slot,
                    self.h_doorbell_seq.dev_ptr(),
                    0,
                    0,
                    seq,
                    &self.d2h_stream,
                )
                .map_err(|e| format!("d2h signal doorbell: {e}"))?;
            if !self.capturing_graph {
                let _ = self.d2h_stream.query();
            }
        } else if !self.capturing_graph {
            let _ = self.stream.query();
            let _ = self.d2h_stream.query();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_target_chunk(
        &mut self,
        ids: &[i32],
        save_gdp_ckpt: bool,
        need_h_final: bool,
        all_logits_d2h: bool,
        host_all_logits_dst: Option<&mut [f32]>,
        batch_top256_rows: usize,
        host_last_logits_dst: Option<&mut [f32]>,
        gpu_hits_acc: &mut u64,
        total_routed_acc: &mut u64,
        tree_parents: Option<&[i32]>,
    ) -> Result<(), String> {
        self.forward_target_chunk_impl(
            Some(ids),
            0,
            ids.len(),
            save_gdp_ckpt,
            need_h_final,
            all_logits_d2h,
            host_all_logits_dst,
            batch_top256_rows,
            host_last_logits_dst,
            gpu_hits_acc,
            total_routed_acc,
            tree_parents,
            0,
            None,
            0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_target_chunk_impl(
        &mut self,
        host_ids: Option<&[i32]>,
        dev_ids_addr: u64,
        dev_tc: usize,
        save_gdp_ckpt: bool,
        need_h_final: bool,
        all_logits_d2h: bool,
        host_all_logits_dst: Option<&mut [f32]>,
        batch_top256_rows: usize,
        host_last_logits_dst: Option<&mut [f32]>,
        gpu_hits_acc: &mut u64,
        total_routed_acc: &mut u64,
        tree_parents: Option<&[i32]>,
        d_ctrl_addr: u64,
        max_s_bucket_opt: Option<usize>,
        dev_argmax_out_or_zero: u64,
        want_argmax_only: bool,
    ) -> Result<(), String> {
        let tc = host_ids.map_or(dev_tc, |s| s.len());
        if tc == 0 {
            return Ok(());
        }
        let use_ctrl = d_ctrl_addr != 0;
        let tc_i = tc as i32;
        let c = self.man.c.clone();
        let dim = c.dim as usize;
        let q_dim = (c.n_heads * c.head_dim) as usize;
        let kv_dim = (c.n_kv_heads * c.head_dim) as usize;
        let n_attn_stack = q_dim + 2 * kv_dim + (c.dsa_head_dim as usize);
        let c_q = (c.gdp_n_qk_heads * c.gdp_qk_head_dim) as usize;
        let c_k = (c.gdp_n_qk_heads * c.gdp_num_householder * c.gdp_qk_head_dim) as usize;
        let c_v = (c.gdp_n_v_heads * c.gdp_num_householder * c.gdp_v_head_dim) as usize;
        let c_o = (c.gdp_n_v_heads * c.gdp_v_head_dim) as usize;
        let c_beta = (c.gdp_n_v_heads * c.gdp_num_householder) as usize;
        let c_decay = c.gdp_n_v_heads as usize;
        let n_gdp_stack = c_q + c_k + c_v + c_o + c_beta + c_decay;
        let latent = c.moe_expert_latent_dim as usize;
        let inter = c.moe_expert_hidden_dim as usize;
        let topk = c.moe_topk as usize;
        let n_exp = self.man.n_experts_per_layer;

        let start_pos = self.cur_pos;
        let s_total = start_pos + tc;
        let s_stride = max_s_bucket_opt.unwrap_or(s_total);
        let use_gdp_proj_cache = (save_gdp_ckpt || tree_parents.is_some() || use_ctrl)
            && tc > 1
            && tc <= MAX_SPEC_BATCH
            && self.d_gdp_proj_cache.is_some();

        let t_enq_start = if self.prof.enabled {
            Some(Instant::now())
        } else {
            None
        };
        if !self.capturing_graph {
            if self.d_gdp_state.is_some() {
                self.gdp_state_dirty = true;
            }
            if !self.prof.in_decode {
                self.prof.prefill.chunks_or_steps += 1;
            }
        }
        let mut enq_accounted = false;

        // Ensure paged KV has enough 4096-token pages for every attention layer
        if !use_ctrl {
            self.ensure_target_pages(s_total)?;
        }

        let pe_emb = self.prof.begin(ProfStage::TrunkS8k, &self.stream);
        self.prof.add_launches(2);
        if let Some(ids) = host_ids {
            self.embed_tokens_to_gpu(ids, self.d_x_norm.as_u64())?;
        } else {
            if self.emb.mapped_dev_ptr == 0 {
                return Err("Device-id target forward requires mapped tok_embeddings".to_string());
            }
            if self.emb.w32 {
                self.k
                    .embed_gather_mapped_w32(
                        dev_ids_addr,
                        tc_i,
                        self.emb.mapped_dev_ptr,
                        self.emb.fmt,
                        self.emb.vocab as i32,
                        self.emb.dim as i32,
                        self.d_x_norm.as_u64(),
                        &self.stream,
                    )
                    .map_err(|e| format!("target embed_gather_mapped_w32: {e}"))?;
            } else {
                self.k
                    .embed_gather_mapped(
                        dev_ids_addr,
                        tc_i,
                        self.emb.mapped_dev_ptr,
                        self.emb.fmt,
                        self.emb.vocab as i32,
                        self.emb.dim as i32,
                        self.d_x_norm.as_u64(),
                        &self.stream,
                    )
                    .map_err(|e| format!("target embed_gather_mapped: {e}"))?;
            }
        }
        self.k
            .init_streams(
                self.d_x_norm.as_u64(),
                self.d_streams_a.as_u64(),
                tc_i,
                c.num_residuals,
                c.dim,
                &self.stream,
            )
            .map_err(|e| format!("init_streams: {e}"))?;
        self.prof.end(pe_emb, &self.stream);

        let mut d_streams_pre = self.d_streams_a.as_u64();
        let mut d_streams_mid = self.d_streams_b.as_u64();
        let mut dense_idx = 0usize;
        let can_fuse_wide = c.num_residuals <= 16 && (c.dim & 63) == 0;
        let compute_final_h = need_h_final
            || all_logits_d2h
            || batch_top256_rows > 0
            || host_last_logits_dst.is_some();
        let d_h_dst = if need_h_final {
            self.d_h_final.as_u64()
        } else {
            self.d_x_norm.as_u64()
        };
        let mut pre = PreReadState::default();

        let mut target_db_idx = 0u64;
        let n_blocks = self.man.blocks.len();
        for b_i in 0..n_blocks {
            let blk: BlockSpec = self.man.blocks[b_i];
            let do_early_moe =
                blk.ffn_type == Some('E') && c.moe_shortcut_pos1 && self.opts.early_shortcut_moe;

            let mut cur_moe_seq = 0u64;
            let mut cur_moe_slot = 0usize;
            let mut cur_moe_used_db = false;
            let mut cur_moe_has_d2h = false;

            if do_early_moe {
                let pe_pro = self.prof.begin(ProfStage::MoeProGate, &self.stream);
                let moe_idx = blk.moe_idx.unwrap();
                let (_, _, _, _, has_cpu, need_prefill_cpu_mask) =
                    self.target_moe_dispatch_info(moe_idx, tc);
                let need_d2h = has_cpu || (self.record_routing && !self.capturing_graph);
                let use_db = if use_ctrl {
                    has_cpu
                        && self.opts.use_doorbell
                        && tc <= self.max_doorbell_tc
                        && !need_prefill_cpu_mask
                } else {
                    need_d2h
                        && self.opts.use_doorbell
                        && tc <= self.max_doorbell_tc
                        && !need_prefill_cpu_mask
                };
                if use_db {
                    if use_ctrl {
                        cur_moe_seq = TARGET_GRAPH_SEQ_OFFSET + target_db_idx;
                        target_db_idx += 1;
                        cur_moe_slot = (cur_moe_seq as usize) & (self.doorbell_slots - 1);
                        cur_moe_used_db = true;
                    } else {
                        if self.pending_auto_jobs.len() >= self.doorbell_slots - 1 {
                            self.drain_pending_auto_jobs(gpu_hits_acc)?;
                        }
                        self.doorbell_seq_issued += 1;
                        cur_moe_seq = self.doorbell_seq_issued;
                        cur_moe_slot = (cur_moe_seq as usize) & (self.doorbell_slots - 1);
                        cur_moe_used_db = true;
                        if has_cpu {
                            if let Some(pool) = self.cpu_experts.as_ref() {
                                pool.arm_autonomous_layer(moe_idx, tc, cur_moe_seq);
                            }
                        }
                    }
                }
                cur_moe_has_d2h = need_d2h;
                self.launch_target_moe_prologue(
                    moe_idx,
                    d_streams_pre,
                    tc,
                    cur_moe_has_d2h,
                    cur_moe_used_db,
                    cur_moe_slot,
                    cur_moe_seq,
                    pre.sc_q8_two,
                    pre.sc_f32_ready,
                )?;
                self.prof.end(pe_pro, &self.stream);
            }

            // 1. Mixer (M or *)
            if blk.mixer_type == 'M' {
                let g_idx = blk.gdp_idx.unwrap();
                let pe_mix_proj = self.prof.begin(ProfStage::TrunkS8k, &self.stream);
                let g = &self.gdps[g_idx];
                let d_gdp_proj = if use_gdp_proj_cache {
                    self.d_gdp_proj_cache.as_ref().unwrap().as_u64()
                        + (g_idx * self.gdp_proj_slot_floats * 4) as u64
                } else {
                    self.d_stage_scratch.as_u64()
                };
                let off_k = c_q;
                let off_v = off_k + c_k;
                let off_og = off_v + c_v;
                let off_beta = off_og + c_o;
                let off_decay = off_beta + c_beta;

                if let Some(st_w) = g.stacked_qkvobd.as_ref() {
                    if st_w.fmt.is_sk() {
                        let two_st = use_two_term_m(&self.opts, st_w.fmt, tc);
                        if pre.main_q8_two == Some(two_st) {
                            let q8 = self.q8_scratch();
                            self.call_linear_sk_preq(st_w, &q8, d_gdp_proj, tc_i, two_st, "gdp stacked preq")?;
                        } else {
                            self.run_wide_norm_linear(
                                d_streams_pre,
                                self.trunk[g.attn_r].ptr(),
                                self.trunk[g.attn_norm].ptr(),
                                st_w,
                                0,
                                d_gdp_proj,
                                tc_i,
                                self.trunk_fwht,
                            )?;
                        }
                    } else if pre.main_f32_ready {
                        self.run_linear_tensor(st_w, self.d_x_norm.as_u64(), d_gdp_proj, tc_i, self.trunk_fwht)?;
                    } else {
                        self.run_wide_norm_linear(
                            d_streams_pre,
                            self.trunk[g.attn_r].ptr(),
                            self.trunk[g.attn_norm].ptr(),
                            st_w,
                            0,
                            d_gdp_proj,
                            tc_i,
                            self.trunk_fwht,
                        )?;
                    }
                } else {
                    if !pre.main_f32_ready {
                        self.k
                            .wide_read_rmsnorm(
                                d_streams_pre,
                                self.trunk[g.attn_r].ptr(),
                                self.trunk[g.attn_norm].ptr(),
                                self.d_x_norm.as_u64(),
                                tc_i,
                                c.num_residuals,
                                c.dim,
                                c.norm_eps,
                                &self.stream,
                            )
                            .map_err(|e| format!("gdp wide_read: {e}"))?;
                    }
                    if tc == 1 {
                        self.run_linear_target(g.wq, self.d_x_norm.as_u64(), d_gdp_proj, 1)?;
                        self.run_linear_target(
                            g.wk,
                            self.d_x_norm.as_u64(),
                            d_gdp_proj + (off_k * 4) as u64,
                            1,
                        )?;
                        self.run_linear_target(
                            g.wv,
                            self.d_x_norm.as_u64(),
                            d_gdp_proj + (off_v * 4) as u64,
                            1,
                        )?;
                        self.run_linear_target(
                            g.wo_gate,
                            self.d_x_norm.as_u64(),
                            d_gdp_proj + (off_og * 4) as u64,
                            1,
                        )?;
                        self.run_linear_target(
                            g.w_beta,
                            self.d_x_norm.as_u64(),
                            d_gdp_proj + (off_beta * 4) as u64,
                            1,
                        )?;
                        self.run_linear_target(
                            g.w_decay,
                            self.d_x_norm.as_u64(),
                            d_gdp_proj + (off_decay * 4) as u64,
                            1,
                        )?;
                    } else {
                        let copy2d = |src: u64, cols: usize, off: usize| -> Result<(), String> {
                            self.dev
                                .memcpy_2d_d2d_async(
                                    d_gdp_proj + (off * 4) as u64,
                                    n_gdp_stack * 4,
                                    src,
                                    cols * 4,
                                    cols * 4,
                                    tc,
                                    &self.stream,
                                )
                                .map_err(|e| format!("gdp memcpy2d: {e}"))
                        };
                        self.run_linear_target(g.wq, self.d_x_norm.as_u64(), self.d_q0_addr, tc_i)?;
                        copy2d(self.d_q0_addr, c_q, 0)?;
                        self.run_linear_target(g.wk, self.d_x_norm.as_u64(), self.d_k0_addr, tc_i)?;
                        copy2d(self.d_k0_addr, c_k, off_k)?;
                        self.run_linear_target(g.wv, self.d_x_norm.as_u64(), self.d_v0_addr, tc_i)?;
                        copy2d(self.d_v0_addr, c_v, off_v)?;
                        self.run_linear_target(
                            g.wo_gate,
                            self.d_x_norm.as_u64(),
                            self.d_o_norm.as_u64(),
                            tc_i,
                        )?;
                        copy2d(self.d_o_norm.as_u64(), c_o, off_og)?;
                        self.run_linear_target(g.w_beta, self.d_x_norm.as_u64(), self.d_o_addr, tc_i)?;
                        copy2d(self.d_o_addr, c_beta, off_beta)?;
                        self.run_linear_target(
                            g.w_decay,
                            self.d_x_norm.as_u64(),
                            self.d_y_mix.as_u64(),
                            tc_i,
                        )?;
                        copy2d(self.d_y_mix.as_u64(), c_decay, off_decay)?;
                    }
                }

                self.prof.end(pe_mix_proj, &self.stream);
                let pe_gdp = self.prof.begin(ProfStage::GdpScan, &self.stream);
                self.prof.add_launches(
                    if tc <= 2
                        || tree_parents.is_some()
                        || use_ctrl
                        || (tc <= 16 && self.man.c.gdp_qk_head_dim <= 256)
                    {
                        1
                    } else {
                        2
                    },
                );
                let g = &self.gdps[g_idx];
                self.run_gdp_recurrence(
                    g_idx,
                    d_gdp_proj,
                    tc,
                    Some((self.d_o_norm.as_u64(), self.trunk[g.o_norm].ptr())),
                    tree_parents,
                    d_ctrl_addr,
                    if tree_parents.is_some() || use_ctrl {
                        self.d_stage_scratch.as_u64()
                    } else {
                        0
                    },
                )?;
                self.prof.end(pe_gdp, &self.stream);

                let pe_gdp_wo = self.prof.begin(ProfStage::TrunkS8k, &self.stream);
                self.prof.add_launches(2);
                let g = &self.gdps[g_idx];
                let (wo_idx, attn_w_idx, attn_ret_idx) = (g.wo, g.attn_w, g.attn_ret);
                self.run_linear_target(wo_idx, self.d_o_norm.as_u64(), self.d_y_mix.as_u64(), tc_i)?;
                let post_mix = self.post_mixer_target_read_spec(
                    b_i,
                    dense_idx,
                    do_early_moe,
                    tc,
                    compute_final_h,
                    d_h_dst,
                    batch_top256_rows,
                    all_logits_d2h,
                );
                pre = self.emit_wide_write_for_next(
                    d_streams_pre,
                    d_streams_mid,
                    self.d_y_mix.as_u64(),
                    0,
                    self.trunk[attn_w_idx].ptr(),
                    self.trunk[attn_ret_idx].ptr(),
                    tc,
                    can_fuse_wide,
                    post_mix,
                    "gdp wide_write",
                )?;
                self.prof.end(pe_gdp_wo, &self.stream);
            } else {
                let a_idx = blk.attn_idx.unwrap();
                let pe_attn_proj = self.prof.begin(ProfStage::TrunkS8k, &self.stream);
                let a = &self.attns[a_idx];
                let d_attn_proj = self.d_stage_scratch.as_u64();
                let d_a_ctx = d_attn_proj + (tc * n_attn_stack * 4) as u64;
                let partial_buf = d_a_ctx + (tc * q_dim * 4) as u64;
                let off_ak = q_dim;
                let off_av = off_ak + kv_dim;
                let off_idxk = off_av + kv_dim;

                if let Some(st_w) = a.stacked_qkvk.as_ref() {
                    if st_w.fmt.is_sk() {
                        let two_st = use_two_term_m(&self.opts, st_w.fmt, tc);
                        if pre.main_q8_two == Some(two_st) && pre.main_f32_ready {
                            let q8 = self.q8_scratch();
                            self.call_linear_sk_preq(st_w, &q8, d_attn_proj, tc_i, two_st, "attn stacked preq")?;
                        } else {
                            self.run_wide_norm_linear(
                                d_streams_pre,
                                self.trunk[a.attn_r].ptr(),
                                self.trunk[a.attn_norm].ptr(),
                                st_w,
                                self.d_x_norm.as_u64(),
                                d_attn_proj,
                                tc_i,
                                self.trunk_fwht,
                            )?;
                        }
                    } else if pre.main_f32_ready {
                        self.run_linear_tensor(st_w, self.d_x_norm.as_u64(), d_attn_proj, tc_i, self.trunk_fwht)?;
                    } else {
                        self.run_wide_norm_linear(
                            d_streams_pre,
                            self.trunk[a.attn_r].ptr(),
                            self.trunk[a.attn_norm].ptr(),
                            st_w,
                            self.d_x_norm.as_u64(),
                            d_attn_proj,
                            tc_i,
                            self.trunk_fwht,
                        )?;
                    }
                } else {
                    if !pre.main_f32_ready {
                        self.k
                            .wide_read_rmsnorm(
                                d_streams_pre,
                                self.trunk[a.attn_r].ptr(),
                                self.trunk[a.attn_norm].ptr(),
                                self.d_x_norm.as_u64(),
                                tc_i,
                                c.num_residuals,
                                c.dim,
                                c.norm_eps,
                                &self.stream,
                            )
                            .map_err(|e| format!("attn wide_read: {e}"))?;
                    }
                    if tc == 1 {
                        self.run_linear_target(a.wq, self.d_x_norm.as_u64(), d_attn_proj, 1)?;
                        self.run_linear_target(
                            a.wk,
                            self.d_x_norm.as_u64(),
                            d_attn_proj + (off_ak * 4) as u64,
                            1,
                        )?;
                        self.run_linear_target(
                            a.wv,
                            self.d_x_norm.as_u64(),
                            d_attn_proj + (off_av * 4) as u64,
                            1,
                        )?;
                        self.run_linear_target(
                            a.idx_wk,
                            self.d_x_norm.as_u64(),
                            d_attn_proj + (off_idxk * 4) as u64,
                            1,
                        )?;
                    } else {
                        let copy2d = |src: u64, cols: usize, off: usize| -> Result<(), String> {
                            self.dev
                                .memcpy_2d_d2d_async(
                                    d_attn_proj + (off * 4) as u64,
                                    n_attn_stack * 4,
                                    src,
                                    cols * 4,
                                    cols * 4,
                                    tc,
                                    &self.stream,
                                )
                                .map_err(|e| format!("attn memcpy2d: {e}"))
                        };
                        self.run_linear_target(a.wq, self.d_x_norm.as_u64(), d_a_ctx, tc_i)?;
                        copy2d(d_a_ctx, q_dim, 0)?;
                        self.run_linear_target(
                            a.wk,
                            self.d_x_norm.as_u64(),
                            self.d_idx_q.as_u64(),
                            tc_i,
                        )?;
                        copy2d(self.d_idx_q.as_u64(), kv_dim, off_ak)?;
                        self.run_linear_target(
                            a.wv,
                            self.d_x_norm.as_u64(),
                            self.d_idx_qin.as_u64(),
                            tc_i,
                        )?;
                        copy2d(self.d_idx_qin.as_u64(), kv_dim, off_av)?;
                        self.run_linear_target(
                            a.idx_wk,
                            self.d_x_norm.as_u64(),
                            self.d_idx_k.as_u64(),
                            tc_i,
                        )?;
                        copy2d(self.d_idx_k.as_u64(), c.dsa_head_dim as usize, off_idxk)?;
                    }
                }

                self.prof.end(pe_attn_proj, &self.stream);
                let pe_attn_dsa = self.prof.begin(ProfStage::AttnDsa, &self.stream);
                let use_fused_attn_prep = c.dsa_fp8_kv_cache
                    && c.dsa_fp8_indexer
                    && c.dsa_head_dim <= 256
                    && tc <= 64;
                self.prof.add_launches(if use_fused_attn_prep {
                    if s_total > c.dsa_topk as usize { 6 } else { 4 }
                } else if c.dsa_fp8_indexer {
                    if s_total > c.dsa_topk as usize { 9 } else { 7 }
                } else if s_total > c.dsa_topk as usize { 7 } else { 5 });

                let dense_window = s_stride <= c.dsa_topk as usize;
                let idx_q_ptr = if dense_window { 0 } else { self.d_idx_q.as_u64() };
                if !dense_window {
                    let idx_wq_b_w = &self.trunk[a.idx_wq_b];
                    if idx_wq_b_w.fmt.is_sk() && (c.dim & 63) == 0 {
                        let two_iq = use_two_term_m(&self.opts, idx_wq_b_w.fmt, tc);
                        let q8 = self.q8_scratch();
                        self.k
                            .layernorm_fwht_q8(
                                self.d_x_norm.as_u64(),
                                self.trunk[a.idx_q_norm_w].ptr(),
                                self.trunk[a.idx_q_norm_b].ptr(),
                                0,
                                &q8,
                                tc_i,
                                c.dim,
                                c.dim,
                                c.dsa_norm_eps,
                                self.trunk_fwht,
                                two_iq,
                                &self.stream,
                            )
                            .map_err(|e| format!("layernorm_fwht_q8 idx_q: {e}"))?;
                        self.call_linear_sk_preq(
                            idx_wq_b_w,
                            &q8,
                            self.d_idx_q.as_u64(),
                            tc_i,
                            two_iq,
                            "idx_wq_b preq",
                        )?;
                    } else {
                        self.k
                            .layernorm(
                                self.d_x_norm.as_u64(),
                                self.trunk[a.idx_q_norm_w].ptr(),
                                self.trunk[a.idx_q_norm_b].ptr(),
                                self.d_idx_qin.as_u64(),
                                tc_i,
                                c.dim,
                                c.dim,
                                c.dsa_norm_eps,
                                &self.stream,
                            )
                            .map_err(|e| format!("layernorm idx_q: {e}"))?;
                        self.run_linear_target(
                            a.idx_wq_b,
                            self.d_idx_qin.as_u64(),
                            self.d_idx_q.as_u64(),
                            tc_i,
                        )?;
                    }

                    self.run_linear_target(
                        a.idx_weights_proj,
                        self.d_x_norm.as_u64(),
                        self.d_idx_w.as_u64(),
                        tc_i,
                    )?;
                }
                let w_scale = 1.0f32 / ((c.dsa_head_dim * c.dsa_n_heads) as f32).sqrt();

                let is_tree_mode = use_ctrl || tree_parents.is_some();
                let anc_4 = if use_ctrl {
                    [0u64; 4]
                } else if let Some(parents) = tree_parents {
                    pack_tree_anc_masks_u16_u64x4(parents)
                } else {
                    [0u64; 4]
                };
                if use_fused_attn_prep {
                    let kvp = a.kv.kv_fp8_ptrs();
                    self.k
                        .attn_prep_kv_idx_paged_fp8_ctrl(
                            d_attn_proj + (off_ak * 4) as u64,
                            d_attn_proj + (off_av * 4) as u64,
                            n_attn_stack as i32,
                            &kvp,
                            kv_dim as i32,
                            d_attn_proj + (off_idxk * 4) as u64,
                            self.trunk[a.idx_k_norm_w].ptr(),
                            self.trunk[a.idx_k_norm_b].ptr(),
                            c.dsa_norm_eps,
                            a.kv.d_ikq_tbl.as_u64(),
                            a.kv.d_iks_tbl.as_u64(),
                            idx_q_ptr,
                            c.dsa_n_heads,
                            c.dsa_head_dim,
                            tc_i,
                            start_pos as i32,
                            d_ctrl_addr,
                            false,
                            &self.stream,
                        )
                        .map_err(|e| format!("attn_prep_kv_idx_paged_fp8_ctrl: {e}"))?;
                } else {
                    if c.dsa_fp8_kv_cache {
                        let kvp = a.kv.kv_fp8_ptrs();
                        self.k
                            .quant_kv_paged_fp8_ctrl(
                                d_attn_proj + (off_ak * 4) as u64,
                                d_attn_proj + (off_av * 4) as u64,
                                n_attn_stack as i32,
                                &kvp,
                                tc_i,
                                kv_dim as i32,
                                start_pos as i32,
                                d_ctrl_addr,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("quant_kv_paged_fp8_ctrl: {e}"))?;
                    } else {
                        let kvp = a.kv.kv_f32_ptrs();
                        self.k
                            .copy_kv_paged_f32_ctrl(
                                d_attn_proj + (off_ak * 4) as u64,
                                d_attn_proj + (off_av * 4) as u64,
                                n_attn_stack as i32,
                                &kvp,
                                tc_i,
                                kv_dim as i32,
                                start_pos as i32,
                                d_ctrl_addr,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("copy_kv_paged_f32_ctrl: {e}"))?;
                    }
                    self.k
                        .layernorm(
                            d_attn_proj + (off_idxk * 4) as u64,
                            self.trunk[a.idx_k_norm_w].ptr(),
                            self.trunk[a.idx_k_norm_b].ptr(),
                            self.d_idx_k.as_u64(),
                            tc_i,
                            c.dsa_head_dim,
                            n_attn_stack as i32,
                            c.dsa_norm_eps,
                            &self.stream,
                        )
                        .map_err(|e| format!("layernorm idx_k: {e}"))?;
                    if c.dsa_fp8_indexer {
                        if !dense_window {
                            self.k
                                .qdq_fp8_128_inplace(
                                    self.d_idx_q.as_u64(),
                                    tc_i * c.dsa_n_heads,
                                    c.dsa_head_dim,
                                    &self.stream,
                                )
                                .map_err(|e| format!("qdq_fp8_128_inplace: {e}"))?;
                        }
                        self.k
                            .quant_idxk_paged_fp8_ctrl(
                                self.d_idx_k.as_u64(),
                                a.kv.d_ikq_tbl.as_u64(),
                                a.kv.d_iks_tbl.as_u64(),
                                tc_i,
                                c.dsa_head_dim,
                                start_pos as i32,
                                d_ctrl_addr,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("quant_idxk_paged_fp8_ctrl: {e}"))?;
                    }
                }
                if c.dsa_fp8_indexer {
                    if !dense_window {
                        if is_tree_mode {
                            self.k
                                .dsa_idx_scores_paged_fp8_tree_t16(
                                    self.d_idx_q.as_u64(),
                                    self.d_idx_w.as_u64(),
                                    a.kv.d_ikq_tbl.as_u64(),
                                    a.kv.d_iks_tbl.as_u64(),
                                    self.d_idx_scores.as_u64(),
                                    tc_i,
                                    s_stride as i32,
                                    start_pos as i32,
                                    c.dsa_n_heads,
                                    c.dsa_head_dim,
                                    w_scale,
                                    anc_4,
                                    d_ctrl_addr,
                                    false,
                                    &self.stream,
                                )
                                .map_err(|e| format!("dsa_idx_scores_paged_fp8_tree_t16: {e}"))?;
                        } else {
                            self.k
                                .dsa_idx_scores_paged_fp8_ctrl(
                                    self.d_idx_q.as_u64(),
                                    self.d_idx_w.as_u64(),
                                    a.kv.d_ikq_tbl.as_u64(),
                                    a.kv.d_iks_tbl.as_u64(),
                                    self.d_idx_scores.as_u64(),
                                    tc_i,
                                    s_stride as i32,
                                    start_pos as i32,
                                    c.dsa_n_heads,
                                    c.dsa_head_dim,
                                    w_scale,
                                    d_ctrl_addr,
                                    false,
                                    &self.stream,
                                )
                                .map_err(|e| format!("dsa_idx_scores_paged_fp8_ctrl: {e}"))?;
                        }
                        self.k
                            .dsa_topk_select_ctrl(
                                self.d_idx_scores.as_u64(),
                                self.d_idx_topk.as_u64(),
                                tc_i,
                                s_stride as i32,
                                start_pos as i32,
                                c.dsa_topk,
                                d_ctrl_addr,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("dsa_topk_select_ctrl: {e}"))?;
                    }
                } else {
                    self.k
                        .copy_idxk_paged_f32_ctrl(
                            self.d_idx_k.as_u64(),
                            a.kv.d_ikq_tbl.as_u64(),
                            tc_i,
                            c.dsa_head_dim,
                            start_pos as i32,
                            d_ctrl_addr,
                            false,
                            &self.stream,
                        )
                        .map_err(|e| format!("copy_idxk_paged_f32_ctrl: {e}"))?;
                    if !dense_window {
                        if is_tree_mode {
                            self.k
                                .dsa_idx_scores_paged_f32_tree_t16(
                                    self.d_idx_q.as_u64(),
                                    self.d_idx_w.as_u64(),
                                    a.kv.d_ikq_tbl.as_u64(),
                                    self.d_idx_scores.as_u64(),
                                    tc_i,
                                    s_stride as i32,
                                    start_pos as i32,
                                    c.dsa_n_heads,
                                    c.dsa_head_dim,
                                    w_scale,
                                    anc_4,
                                    d_ctrl_addr,
                                    false,
                                    &self.stream,
                                )
                                .map_err(|e| format!("dsa_idx_scores_paged_f32_tree_t16: {e}"))?;
                        } else {
                            self.k
                                .dsa_idx_scores_paged_f32_ctrl(
                                    self.d_idx_q.as_u64(),
                                    self.d_idx_w.as_u64(),
                                    a.kv.d_ikq_tbl.as_u64(),
                                    self.d_idx_scores.as_u64(),
                                    tc_i,
                                    s_stride as i32,
                                    start_pos as i32,
                                    c.dsa_n_heads,
                                    c.dsa_head_dim,
                                    w_scale,
                                    d_ctrl_addr,
                                    false,
                                    &self.stream,
                                )
                                .map_err(|e| format!("dsa_idx_scores_paged_f32_ctrl: {e}"))?;
                        }
                        self.k
                            .dsa_topk_select_ctrl(
                                self.d_idx_scores.as_u64(),
                                self.d_idx_topk.as_u64(),
                                tc_i,
                                s_stride as i32,
                                start_pos as i32,
                                c.dsa_topk,
                                d_ctrl_addr,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("dsa_topk_select_ctrl: {e}"))?;
                    }
                }

                if c.dsa_fp8_kv_cache {
                    let kvp = a.kv.kv_fp8_ptrs();
                    if dense_window
                        && is_tree_mode
                        && c.n_heads == 16
                        && c.head_dim == 256
                        && (1..=16).contains(&tc)
                    {
                        self.k
                            .flash_mqa_paged_fp8_tree_t16(
                                d_attn_proj,
                                &kvp,
                                d_a_ctx,
                                partial_buf,
                                tc_i,
                                start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                c.dsa_topk,
                                anc_4,
                                d_ctrl_addr,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("flash_mqa_paged_fp8_tree_t16: {e}"))?;
                    } else if is_tree_mode {
                        self.k
                            .sparse_mqa_attn_paged_fp8_tree_t16(
                                d_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                tc_i,
                                start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                c.dsa_topk,
                                anc_4,
                                d_ctrl_addr,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("sparse_mqa_attn_paged_fp8_tree_t16: {e}"))?;
                    } else if use_ctrl {
                        self.k
                            .sparse_mqa_attn_paged_fp8_ctrl(
                                d_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                tc_i,
                                start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                c.dsa_topk,
                                d_ctrl_addr,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("sparse_mqa_attn_paged_fp8_ctrl: {e}"))?;
                    } else {
                        self.k
                            .flash_mqa_paged_fp8(
                                d_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                tc_i,
                                start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                c.dsa_topk,
                                &self.stream,
                            )
                            .map_err(|e| format!("flash_mqa_paged_fp8: {e}"))?;
                    }
                } else {
                    let kvp = a.kv.kv_f32_ptrs();
                    if is_tree_mode {
                        self.k
                            .sparse_mqa_attn_paged_f32_tree_t16(
                                d_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                tc_i,
                                start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                c.dsa_topk,
                                anc_4,
                                d_ctrl_addr,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("sparse_mqa_attn_paged_f32_tree_t16: {e}"))?;
                    } else if use_ctrl {
                        self.k
                            .sparse_mqa_attn_paged_f32_ctrl(
                                d_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                tc_i,
                                start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                c.dsa_topk,
                                d_ctrl_addr,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("sparse_mqa_attn_paged_f32_ctrl: {e}"))?;
                    } else {
                        self.k
                            .flash_mqa_paged_f32(
                                d_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                tc_i,
                                start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                c.dsa_topk,
                                &self.stream,
                            )
                            .map_err(|e| format!("flash_mqa_paged_f32: {e}"))?;
                    }
                }

                self.prof.end(pe_attn_dsa, &self.stream);
                let pe_attn_wo = self.prof.begin(ProfStage::TrunkS8k, &self.stream);
                self.prof.add_launches(2);
                let a = &self.attns[a_idx];
                let (wo_idx, attn_w_idx, attn_ret_idx) = (a.wo, a.attn_w, a.attn_ret);
                self.run_linear_target(wo_idx, d_a_ctx, self.d_y_mix.as_u64(), tc_i)?;
                let post_mix = self.post_mixer_target_read_spec(
                    b_i,
                    dense_idx,
                    do_early_moe,
                    tc,
                    compute_final_h,
                    d_h_dst,
                    batch_top256_rows,
                    all_logits_d2h,
                );
                pre = self.emit_wide_write_for_next(
                    d_streams_pre,
                    d_streams_mid,
                    self.d_y_mix.as_u64(),
                    0,
                    self.trunk[attn_w_idx].ptr(),
                    self.trunk[attn_ret_idx].ptr(),
                    tc,
                    can_fuse_wide,
                    post_mix,
                    "attn wide_write",
                )?;
                self.prof.end(pe_attn_wo, &self.stream);
            }

            // 2. Optional FFN (- or E)
            match blk.ffn_type {
                None => {
                    std::mem::swap(&mut d_streams_pre, &mut d_streams_mid);
                }
                Some('-') => {
                    let pe_dense = self.prof.begin(ProfStage::TrunkS8k, &self.stream);
                    let (w1_idx, w2_idx, ffn_r_idx, ffn_norm_idx, ffn_w_idx, ffn_ret_idx) = {
                        let d = &self.dense_ffns[dense_idx];
                        (d.w1, d.w2, d.ffn_r, d.ffn_norm, d.ffn_w, d.ffn_ret)
                    };
                    dense_idx += 1;
                    self.run_target_relu2_ffn(
                        d_streams_mid,
                        self.trunk[ffn_r_idx].ptr(),
                        self.trunk[ffn_norm_idx].ptr(),
                        w1_idx,
                        w2_idx,
                        hidden_dim_from_c(&c),
                        self.d_y_ffn.as_u64(),
                        tc,
                        pre,
                        "dense",
                    )?;
                    self.prof.add_launches(1);
                    let next_spec = self.post_block_target_read_spec(
                        b_i + 1,
                        tc,
                        compute_final_h,
                        d_h_dst,
                        batch_top256_rows,
                        all_logits_d2h,
                    );
                    pre = self.emit_wide_write_for_next(
                        d_streams_mid,
                        d_streams_pre,
                        self.d_y_ffn.as_u64(),
                        0,
                        self.trunk[ffn_w_idx].ptr(),
                        self.trunk[ffn_ret_idx].ptr(),
                        tc,
                        can_fuse_wide,
                        next_spec,
                        "dense wide_write",
                    )?;
                    self.prof.end(pe_dense, &self.stream);
                }
                Some('E') => {
                    let moe_idx = blk.moe_idx.unwrap();
                    let (
                        use_dec_descs,
                        n_gpu_res,
                        d_descs_ptr,
                        w32_layout,
                        has_cpu,
                        need_prefill_cpu_mask,
                    ) = self.target_moe_dispatch_info(moe_idx, tc);
                    let need_d2h = has_cpu || (self.record_routing && !self.capturing_graph);
                    if !do_early_moe {
                        let pe_pro = self.prof.begin(ProfStage::MoeProGate, &self.stream);
                        let use_db = if use_ctrl {
                            has_cpu
                                && self.opts.use_doorbell
                                && tc <= self.max_doorbell_tc
                                && !need_prefill_cpu_mask
                        } else {
                            need_d2h
                                && self.opts.use_doorbell
                                && tc <= self.max_doorbell_tc
                                && !need_prefill_cpu_mask
                        };
                        if use_db {
                            if use_ctrl {
                                cur_moe_seq = TARGET_GRAPH_SEQ_OFFSET + target_db_idx;
                                target_db_idx += 1;
                                cur_moe_slot = (cur_moe_seq as usize) & (self.doorbell_slots - 1);
                                cur_moe_used_db = true;
                            } else {
                                if self.pending_auto_jobs.len() >= self.doorbell_slots - 1 {
                                    self.drain_pending_auto_jobs(gpu_hits_acc)?;
                                }
                                self.doorbell_seq_issued += 1;
                                cur_moe_seq = self.doorbell_seq_issued;
                                cur_moe_slot = (cur_moe_seq as usize) & (self.doorbell_slots - 1);
                                cur_moe_used_db = true;
                                if has_cpu {
                                    if let Some(pool) = self.cpu_experts.as_ref() {
                                        pool.arm_autonomous_layer(moe_idx, tc, cur_moe_seq);
                                    }
                                }
                            }
                        }
                        cur_moe_has_d2h = need_d2h;
                        let pro_streams = if c.moe_shortcut_pos1 {
                            d_streams_pre
                        } else {
                            d_streams_mid
                        };
                        self.launch_target_moe_prologue(
                            moe_idx,
                            pro_streams,
                            tc,
                            cur_moe_has_d2h,
                            cur_moe_used_db,
                            cur_moe_slot,
                            cur_moe_seq,
                            if c.moe_shortcut_pos1 { None } else { pre.sc_q8_two },
                            if c.moe_shortcut_pos1 { false } else { pre.sc_f32_ready },
                        )?;
                        self.prof.end(pe_pro, &self.stream);
                    }

                    // Shared FFN runs concurrently with CPU experts!
                    let pe_sh = self.prof.begin(ProfStage::TrunkS8k, &self.stream);
                    let (sh_w1_idx, sh_w2_idx, ffn_r_idx, ffn_norm_idx, routed_norm_idx, up_proj_idx, ffn_w_idx, ffn_ret_idx, exp_fmt) = {
                        let m = &self.moes[moe_idx];
                        (
                            m.sh_w1,
                            m.sh_w2,
                            m.ffn_r,
                            m.ffn_norm,
                            m.routed_norm,
                            m.up_proj,
                            m.ffn_w,
                            m.ffn_ret,
                            m.exp_fmt,
                        )
                    };
                    self.run_target_relu2_ffn(
                        d_streams_mid,
                        self.trunk[ffn_r_idx].ptr(),
                        self.trunk[ffn_norm_idx].ptr(),
                        sh_w1_idx,
                        sh_w2_idx,
                        inter,
                        self.d_y_shared.as_u64(),
                        tc,
                        pre,
                        "shared",
                    )?;
                    self.prof.end(pe_sh, &self.stream);

                    // GPU MoE grouped execution (Tc=1..5 deduplicated sdot4 AND Tc>5 sdot4+wmma)
                    let p = tc * topk;
                    *total_routed_acc += p as u64;
                    let use_ypairs = (latent & 63) == 0;
                    let pe_gmoe = self.prof.begin(ProfStage::GpuMoe, &self.stream);
                    let mut gmoe_ypairs = 0u64;
                    let use_wmma = self.eff_use_wmma(tc);
                    if n_gpu_res > 0 {
                        self.prof.add_launches(if exp_fmt != WeightFmt::Mxfp4 && tc == 1 && topk <= 32 {
                            2
                        } else if exp_fmt != WeightFmt::Mxfp4 && w32_layout && use_wmma && tc <= 32 {
                            3
                        } else if use_wmma && tc >= 8 {
                            5
                        } else {
                            3
                        });
                        let two_exp = use_two_term_m(&self.opts, exp_fmt, tc);
                        let need_fwht = self.expert_fwht && exp_fmt != WeightFmt::Mxfp4;
                        let bufs = self.grouped_moe_bufs(tc, exp_fmt, two_exp);
                        gmoe_ypairs = bufs.y_pairs;
                        let arena_ptr = if self.use_ptr64_moe_arena {
                            0
                        } else {
                            self._d_expert_arena
                                .as_ref()
                                .map(|a| a.as_u64())
                                .unwrap_or(0)
                        };
                        self.k
                            .gpu_moe_grouped(
                                exp_fmt,
                                arena_ptr,
                                d_descs_ptr,
                                self.d_topk_idx.as_u64(),
                                self.d_topk_w.as_u64(),
                                self.d_z_rot.as_u64(),
                                &bufs,
                                self.d_z_out_gpu.as_u64(),
                                tc_i,
                                c.moe_num_experts,
                                n_gpu_res as i32,
                                c.moe_topk,
                                c.moe_expert_latent_dim,
                                c.moe_expert_hidden_dim,
                                c.squared_relu_clamp_scale,
                                need_fwht,
                                two_exp,
                                use_wmma,
                                w32_layout,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("gpu_moe_grouped: {e}"))?;
                    } else if !use_ypairs && !(cur_moe_has_d2h && has_cpu) {
                        self.stream
                            .memset_async(&mut self.d_z_out_gpu, 0, tc * latent)
                            .map_err(|e| format!("memset z_out_gpu: {e}"))?;
                    }
                    self.prof.end(pe_gmoe, &self.stream);

                    // Integrate GPU y_pairs + CPU MoE output seamlessly via reduce_moe_pairs_wait_cpu_rmsnorm_q8
                    let up_w_fmt = self.trunk[up_proj_idx].fmt;
                    let two_u = use_two_term_m(&self.opts, up_w_fmt, tc);
                    let mut cpu_moe_normed_q8 = false;
                    let fuse_norm_q8 =
                        c.moe_expert_latent_rms_norm && up_w_fmt.is_sk() && use_ypairs;
                    let cpu_via_db = has_cpu && cur_moe_used_db;
                    if (!has_cpu || cpu_via_db) && use_ypairs && (n_gpu_res > 0 || cpu_via_db) {
                        let pe_cwait = self.prof.begin(ProfStage::CpuMoeWait, &self.stream);
                        self.prof.add_launches(1);
                        let z_ring_dev = if cpu_via_db {
                            self.h_z_out_cpu_ring.dev_ptr()
                                + (cur_moe_slot * self.max_doorbell_tc * latent * 4) as u64
                        } else {
                            0
                        };
                        let done_seq_dev = if cpu_via_db {
                            self.h_cpu_done_seq.dev_ptr()
                        } else {
                            0
                        };
                        let cpu_cnt_ptr = if n_gpu_res > 0 && cpu_via_db {
                            self.d_moe_counts.as_u64() + 7 * 4
                        } else {
                            0
                        };
                        let q8_sc = self.q8_scratch();
                        let zero_q8 = SkQ8ActScratch::default();
                        self.k
                            .reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                                gmoe_ypairs,
                                d_descs_ptr,
                                self.d_topk_idx.as_u64(),
                                self.d_topk_w.as_u64(),
                                c.moe_num_experts,
                                c.moe_topk,
                                if fuse_norm_q8 { 0 } else { self.d_z_out_gpu.as_u64() },
                                z_ring_dev,
                                done_seq_dev,
                                cur_moe_seq,
                                0,
                                0,
                                cpu_cnt_ptr,
                                if fuse_norm_q8 {
                                    self.trunk[routed_norm_idx].ptr()
                                } else {
                                    0
                                },
                                0,
                                if fuse_norm_q8 { &q8_sc } else { &zero_q8 },
                                tc_i,
                                c.moe_expert_latent_dim,
                                c.norm_eps,
                                self.trunk_fwht,
                                two_u,
                                &self.stream,
                            )
                            .map_err(|e| format!("reduce_moe_pairs_wait_cpu_rmsnorm_q8: {e}"))?;
                        cpu_moe_normed_q8 = fuse_norm_q8;
                        self.prof.end(pe_cwait, &self.stream);
                        if cpu_via_db {
                            if !use_ctrl {
                                self.pending_auto_jobs.push((
                                    cur_moe_seq,
                                    cur_moe_slot,
                                    moe_idx,
                                    p,
                                    true,
                                    use_dec_descs,
                                ));
                            }
                        } else if cur_moe_has_d2h && cur_moe_used_db && !use_ctrl {
                            self.pending_auto_jobs.push((
                                cur_moe_seq,
                                cur_moe_slot,
                                moe_idx,
                                p,
                                false,
                                use_dec_descs,
                            ));
                        } else if cur_moe_has_d2h && !cur_moe_used_db {
                            // 100% GPU routing profiler sync D2H path
                            if !self.capturing_graph {
                                let _ = self.stream.query();
                            }
                            self.ev_d2h
                                .synchronize()
                                .map_err(|e| format!("ev_d2h sync(gpu): {e}"))?;
                            self.d2h_in_flight = false;
                            let base_ptr = self.h_moe_d2h_pinned.host_ptr();
                            let h_idx =
                                unsafe { std::slice::from_raw_parts(base_ptr as *const i32, p) };
                            let descs = if use_dec_descs
                                && !self.moes[moe_idx].h_descs_decode.is_empty()
                            {
                                &self.moes[moe_idx].h_descs_decode
                            } else {
                                &self.moes[moe_idx].h_descs
                            };
                            *gpu_hits_acc += count_moe_hits_raw(
                                self.record_routing,
                                &mut self.routing_counts,
                                moe_idx,
                                h_idx,
                                descs,
                            );
                        } else if n_gpu_res > 0 && !use_ctrl {
                            *gpu_hits_acc += p as u64;
                        }
                    } else if cur_moe_has_d2h {
                        if has_cpu && cur_moe_used_db {
                            let pe_cwait = self.prof.begin(ProfStage::CpuMoeWait, &self.stream);
                            self.prof.add_launches(1);
                            let z_ring_dev = self.h_z_out_cpu_ring.dev_ptr()
                                + (cur_moe_slot * self.max_doorbell_tc * latent * 4) as u64;
                            let cpu_cnt_ptr = if n_gpu_res > 0 {
                                self.d_moe_counts.as_u64() + 7 * 4
                            } else {
                                0
                            };
                            if tc <= 16
                                && c.moe_expert_latent_rms_norm
                                && up_w_fmt.is_sk()
                                && (latent & 63) == 0
                            {
                                let q8 = self.q8_scratch();
                                self.k
                                    .wait_add_cpu_moe_rmsnorm_q8(
                                        self.d_z_out_gpu.as_u64(),
                                        z_ring_dev,
                                        self.h_cpu_done_seq.dev_ptr(),
                                        cur_moe_seq,
                                        n_gpu_res == 0,
                                        0,
                                        0,
                                        cpu_cnt_ptr,
                                        self.trunk[routed_norm_idx].ptr(),
                                        0,
                                        &q8,
                                        tc_i,
                                        c.moe_expert_latent_dim,
                                        c.norm_eps,
                                        self.trunk_fwht,
                                        two_u,
                                        &self.stream,
                                    )
                                    .map_err(|e| format!("wait_add_cpu_moe_rmsnorm_q8: {e}"))?;
                                cpu_moe_normed_q8 = true;
                            } else {
                                self.k
                                    .wait_add_or_write_mapped_cpu_moe_skip(
                                        self.d_z_out_gpu.as_u64(),
                                        z_ring_dev,
                                        self.h_cpu_done_seq.dev_ptr(),
                                        cur_moe_seq,
                                        (tc * latent) as i32,
                                        n_gpu_res == 0,
                                        0,
                                        0,
                                        cpu_cnt_ptr,
                                        &self.stream,
                                    )
                                    .map_err(|e| {
                                        format!("wait_add_or_write_mapped_cpu_moe_skip: {e}")
                                    })?;
                            }
                            self.prof.end(pe_cwait, &self.stream);
                            if !use_ctrl {
                                self.pending_auto_jobs.push((
                                    cur_moe_seq,
                                    cur_moe_slot,
                                    moe_idx,
                                    p,
                                    true,
                                    use_dec_descs,
                                ));
                            }
                        } else if cur_moe_used_db {
                            if !use_ctrl {
                                self.pending_auto_jobs.push((
                                    cur_moe_seq,
                                    cur_moe_slot,
                                    moe_idx,
                                    p,
                                    false,
                                    use_dec_descs,
                                ));
                            }
                        } else {
                            // Sync D2H path (Tc > 64 prefill or --no-doorbell): reduce y_pairs on GPU concurrently with CPU wait
                            if n_gpu_res > 0 && use_ypairs {
                                let zero_q8 = SkQ8ActScratch::default();
                                self.k
                                    .reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                                        gmoe_ypairs,
                                        d_descs_ptr,
                                        self.d_topk_idx.as_u64(),
                                        self.d_topk_w.as_u64(),
                                        c.moe_num_experts,
                                        c.moe_topk,
                                        self.d_z_out_gpu.as_u64(),
                                        0,
                                        0,
                                        0,
                                        0,
                                        0,
                                        0,
                                        0,
                                        0,
                                        &zero_q8,
                                        tc_i,
                                        c.moe_expert_latent_dim,
                                        c.norm_eps,
                                        false,
                                        false,
                                        &self.stream,
                                    )
                                    .map_err(|e| format!("prefill reduce_moe_pairs: {e}"))?;
                            }
                            if !self.capturing_graph {
                                let _ = self.stream.query();
                            }
                            self.ev_d2h
                                .synchronize()
                                .map_err(|e| format!("ev_d2h sync: {e}"))?;
                            self.d2h_in_flight = false;
                            let base_ptr = self.h_moe_d2h_pinned.host_ptr();
                            let h_idx = unsafe { std::slice::from_raw_parts(base_ptr as *const i32, p) };
                            if has_cpu {
                                let h_w = unsafe {
                                    std::slice::from_raw_parts(base_ptr.add(p) as *const f32, p)
                                };
                                let h_z = unsafe {
                                    std::slice::from_raw_parts(
                                        base_ptr.add(2 * p) as *const f32,
                                        tc * latent,
                                    )
                                };
                                let cpu_idx: &[i32] = if need_prefill_cpu_mask {
                                    let gpu_descs = &self.moes[moe_idx].h_descs;
                                    self.h_idx_masked[..p].copy_from_slice(h_idx);
                                    for x in &mut self.h_idx_masked[..p] {
                                        let ei = *x;
                                        if ei >= 0
                                            && (ei as usize) < n_exp
                                            && gpu_descs[ei as usize].resident != 0
                                        {
                                            *x = -1;
                                        }
                                    }
                                    &self.h_idx_masked[..p]
                                } else {
                                    h_idx
                                };
                                let out_slice =
                                    &mut self.h_z_out_cpu_pinned.as_mut_slice()[..tc * latent];
                                if let Some(pool) = self.cpu_experts.as_ref() {
                                    pool.submit_and_wait_slices(
                                        moe_idx, tc, h_z, cpu_idx, h_w, out_slice,
                                    );
                                }
                                let h2d_dst = if n_gpu_res == 0 {
                                    self.d_z_out_gpu.as_u64()
                                } else {
                                    self.d_z_out_cpu.as_u64()
                                };
                                unsafe {
                                    check_hip(
                                        gpu_kernels::ffi::hipMemcpyAsync(
                                            h2d_dst as *mut std::ffi::c_void,
                                            self.h_z_out_cpu_pinned.host_ptr()
                                                as *const std::ffi::c_void,
                                            tc * latent * 4,
                                            gpu_kernels::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                                            self.stream.raw(),
                                        ),
                                        "H2D d_z_out_cpu",
                                    )
                                    .map_err(|e| format!("H2D z_out_cpu: {e}"))?;
                                }
                                if n_gpu_res > 0 {
                                    self.k
                                        .add_f32(
                                            self.d_z_out_gpu.as_u64(),
                                            self.d_z_out_cpu.as_u64(),
                                            tc * latent,
                                            &self.stream,
                                        )
                                        .map_err(|e| format!("add_f32 z_out_cpu: {e}"))?;
                                }
                            }
                            let descs = if use_dec_descs && !self.moes[moe_idx].h_descs_decode.is_empty() {
                                &self.moes[moe_idx].h_descs_decode
                            } else {
                                &self.moes[moe_idx].h_descs
                            };
                            *gpu_hits_acc += count_moe_hits_raw(
                                self.record_routing,
                                &mut self.routing_counts,
                                moe_idx,
                                h_idx,
                                descs,
                            );
                        }
                    } else if n_gpu_res > 0 {
                        *gpu_hits_acc += p as u64;
                    }

                    // routed_norm + up_proj + wide_write
                    let pe_up = self.prof.begin(ProfStage::TrunkS8k, &self.stream);
                    let up_w = &self.trunk[up_proj_idx];
                    if c.moe_expert_latent_rms_norm {
                        if up_w.fmt.is_sk() {
                            let q8 = self.q8_scratch();
                            if !cpu_moe_normed_q8 {
                                self.prof.add_launches(1);
                                self.k
                                    .rmsnorm_q8(
                                        self.d_z_out_gpu.as_u64(),
                                        self.trunk[routed_norm_idx].ptr(),
                                        0,
                                        &q8,
                                        tc_i,
                                        c.moe_expert_latent_dim,
                                        c.norm_eps,
                                        self.trunk_fwht,
                                        two_u,
                                        &self.stream,
                                    )
                                    .map_err(|e| format!("routed rmsnorm_q8: {e}"))?;
                            }
                            self.call_linear_sk_preq(
                                up_w,
                                &q8,
                                self.d_y_ffn.as_u64(),
                                tc_i,
                                two_u,
                                "up_proj preq",
                            )?;
                        } else {
                            self.k
                                .rmsnorm(
                                    self.d_z_out_gpu.as_u64(),
                                    self.trunk[routed_norm_idx].ptr(),
                                    self.d_z.as_u64(),
                                    tc_i,
                                    c.moe_expert_latent_dim,
                                    c.norm_eps,
                                    &self.stream,
                                )
                                .map_err(|e| format!("routed rmsnorm: {e}"))?;
                            self.run_linear_target(
                                up_proj_idx,
                                self.d_z.as_u64(),
                                self.d_y_ffn.as_u64(),
                                tc_i,
                            )?;
                        }
                    } else {
                        self.run_linear_target(
                            up_proj_idx,
                            self.d_z_out_gpu.as_u64(),
                            self.d_y_ffn.as_u64(),
                            tc_i,
                        )?;
                    }

                    self.prof.add_launches(1);
                    let next_spec = self.post_block_target_read_spec(
                        b_i + 1,
                        tc,
                        compute_final_h,
                        d_h_dst,
                        batch_top256_rows,
                        all_logits_d2h,
                    );
                    pre = self.emit_wide_write_for_next(
                        d_streams_mid,
                        d_streams_pre,
                        self.d_y_ffn.as_u64(),
                        self.d_y_shared.as_u64(),
                        self.trunk[ffn_w_idx].ptr(),
                        self.trunk[ffn_ret_idx].ptr(),
                        tc,
                        can_fuse_wide,
                        next_spec,
                        "moe wide_write",
                    )?;
                    self.prof.end(pe_up, &self.stream);
                }
                Some(other) => return Err(format!("Unsupported FFN type '{other}'")),
            }
        }

        if self.record_routing && !self.capturing_graph {
            self.routed_tokens_profiled += tc as u64;
        }
        if !self.capturing_graph {
            self.cur_pos += tc;
        }

        if compute_final_h {
            let pe_out = self.prof.begin(ProfStage::OutputHead, &self.stream);
            let out_w = &self.trunk[self.t_output];
            if self.output_bitplane {
                if !pre.main_f32_ready {
                    self.prof.add_launches(1);
                    self.k
                        .wide_read_rmsnorm(
                            d_streams_pre,
                            self.trunk[self.t_readout_r].ptr(),
                            self.trunk[self.t_final_norm].ptr(),
                            d_h_dst,
                            tc_i,
                            c.num_residuals,
                            c.dim,
                            c.norm_eps,
                            &self.stream,
                        )
                        .map_err(|e| format!("final wide_read_rmsnorm(bp): {e}"))?;
                }
                if let Some(all_dst) = host_all_logits_dst.filter(|_| all_logits_d2h) {
                    let x_rot = if self.trunk_fwht {
                        self.prof.add_launches(1);
                        self.k
                            .fwht64_f32(d_h_dst, self.d_x_sc.as_u64(), tc_i, c.dim, &self.stream)
                            .map_err(|e| format!("all_logits fwht64: {e}"))?;
                        self.d_x_sc.as_u64()
                    } else {
                        d_h_dst
                    };
                    self.prof.add_launches(1);
                    self.k
                        .linear_s8k_bitplane_full(
                            out_w.ptr(),
                            c.vocab_size,
                            c.dim,
                            x_rot,
                            self.d_logits.as_u64(),
                            tc_i,
                            &self.stream,
                        )
                        .map_err(|e| format!("linear_s8k_bitplane_full(all): {e}"))?;
                    let n_floats = tc * (c.vocab_size as usize);
                    unsafe {
                        check_hip(
                            gpu_kernels::ffi::hipMemcpyAsync(
                                all_dst.as_mut_ptr() as *mut std::ffi::c_void,
                                self.d_logits.as_u64() as *const std::ffi::c_void,
                                n_floats * 4,
                                gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                                self.stream.raw(),
                            ),
                            "D2H all_logits(bp)",
                        )
                        .map_err(|e| format!("D2H all_logits(bp): {e}"))?;
                    }
                    self.prof.end(pe_out, &self.stream);
                    if let Some(t) = t_enq_start {
                        self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                        enq_accounted = true;
                    }
                    self.stream
                        .synchronize()
                        .map_err(|e| format!("sync all_logits(bp): {e}"))?;
                } else if want_argmax_only && batch_top256_rows > 0 {
                    let nr = tc.min(batch_top256_rows);
                    let h_src = d_h_dst + ((tc - nr) * dim * 4) as u64;
                    let x_rot = if self.trunk_fwht {
                        self.prof.add_launches(1);
                        self.k
                            .fwht64_f32(
                                h_src,
                                self.d_x_sc.as_u64(),
                                nr as i32,
                                c.dim,
                                &self.stream,
                            )
                            .map_err(|e| format!("argmax fwht64: {e}"))?;
                        self.d_x_sc.as_u64()
                    } else {
                        h_src
                    };
                    let argmax_dst = if dev_argmax_out_or_zero != 0 {
                        dev_argmax_out_or_zero
                    } else {
                        self.d_target_argmax.as_u64()
                    };
                    self.prof.add_launches(5);
                    self.k
                        .vhead_bitplane_argmax(
                            out_w.ptr(),
                            c.vocab_size,
                            c.dim,
                            x_rot,
                            nr as i32,
                            self.d_stage_scratch.as_u64(),
                            argmax_dst,
                            0,
                            &self.stream,
                        )
                        .map_err(|e| format!("vhead_bitplane_argmax: {e}"))?;
                    if dev_argmax_out_or_zero == 0 {
                        self.stream
                            .memcpy_d2h_async(
                                &mut self.h_target_argmax_pinned.as_mut_slice()[..nr],
                                &self.d_target_argmax,
                            )
                            .map_err(|e| format!("D2H target_argmax: {e}"))?;
                        self.prof.end(pe_out, &self.stream);
                        if let Some(t) = t_enq_start {
                            self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                            enq_accounted = true;
                        }
                        self.stream
                            .synchronize()
                            .map_err(|e| format!("sync target_argmax: {e}"))?;
                        let am_slice = &self.h_target_argmax_pinned.as_slice()[..nr];
                        let top_dst = self.h_logits_top256_pinned.as_mut_slice();
                        for (r, &aid) in am_slice.iter().enumerate() {
                            top_dst[r * 256] = LogitCand { idx: aid, val: 0.0 };
                        }
                    } else {
                        self.prof.end(pe_out, &self.stream);
                    }
                } else if batch_top256_rows > 0 {
                    let nr = tc.min(batch_top256_rows);
                    let h_src = d_h_dst + ((tc - nr) * dim * 4) as u64;
                    let x_rot = if self.trunk_fwht {
                        self.prof.add_launches(1);
                        self.k
                            .fwht64_f32(
                                h_src,
                                self.d_x_sc.as_u64(),
                                nr as i32,
                                c.dim,
                                &self.stream,
                            )
                            .map_err(|e| format!("top256(bp) fwht64: {e}"))?;
                        self.d_x_sc.as_u64()
                    } else {
                        h_src
                    };
                    self.prof.add_launches(2);
                    let max_r = (self.d_logits.len() / (c.vocab_size as usize)).max(1);
                    for r0 in (0..nr).step_by(max_r) {
                        let cnr = (nr - r0).min(max_r);
                        let x_rot_r = x_rot + (r0 * dim * 4) as u64;
                        let top_dst_r = self.d_logits_top256.as_u64() + (r0 * 256 * 8) as u64;
                        self.k
                            .linear_s8k_bitplane_full(
                                out_w.ptr(),
                                c.vocab_size,
                                c.dim,
                                x_rot_r,
                                self.d_logits.as_u64(),
                                cnr as i32,
                                &self.stream,
                            )
                            .map_err(|e| format!("linear_s8k_bitplane_full(top256): {e}"))?;
                        self.k
                            .logits_full_top256(
                                self.d_logits.as_u64(),
                                self.d_logits_stage1.as_u64(),
                                top_dst_r,
                                0,
                                0,
                                c.vocab_size,
                                cnr as i32,
                                &self.stream,
                            )
                            .map_err(|e| format!("logits_full_top256(bp): {e}"))?;
                    }
                    self.stream
                        .memcpy_d2h_async(
                            &mut self.h_logits_top256_pinned.as_mut_slice()[..nr * 256],
                            &self.d_logits_top256,
                        )
                        .map_err(|e| format!("D2H top256(bp): {e}"))?;
                    self.prof.end(pe_out, &self.stream);
                    if let Some(t) = t_enq_start {
                        self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                        enq_accounted = true;
                    }
                    self.stream
                        .synchronize()
                        .map_err(|e| format!("sync top256(bp): {e}"))?;
                } else if let Some(last_dst) = host_last_logits_dst {
                    let last_h = d_h_dst + ((tc - 1) * dim * 4) as u64;
                    let x_rot = if self.trunk_fwht {
                        self.k
                            .fwht64_f32(last_h, self.d_x_sc.as_u64(), 1, c.dim, &self.stream)
                            .map_err(|e| format!("last_logits fwht64: {e}"))?;
                        self.d_x_sc.as_u64()
                    } else {
                        last_h
                    };
                    self.k
                        .linear_s8k_bitplane_full(
                            out_w.ptr(),
                            c.vocab_size,
                            c.dim,
                            x_rot,
                            self.d_logits.as_u64(),
                            1,
                            &self.stream,
                        )
                        .map_err(|e| format!("linear_s8k_bitplane_full(last): {e}"))?;
                    let n_floats = c.vocab_size as usize;
                    unsafe {
                        check_hip(
                            gpu_kernels::ffi::hipMemcpyAsync(
                                last_dst.as_mut_ptr() as *mut std::ffi::c_void,
                                self.d_logits.as_u64() as *const std::ffi::c_void,
                                n_floats * 4,
                                gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                                self.stream.raw(),
                            ),
                            "D2H last_logits(bp)",
                        )
                        .map_err(|e| format!("D2H last_logits(bp): {e}"))?;
                    }
                    self.prof.end(pe_out, &self.stream);
                    if let Some(t) = t_enq_start {
                        self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                        enq_accounted = true;
                    }
                    self.stream
                        .synchronize()
                        .map_err(|e| format!("sync last_logits(bp): {e}"))?;
                } else {
                    self.prof.end(pe_out, &self.stream);
                }
            } else if !all_logits_d2h
                && batch_top256_rows > 0
                && batch_top256_rows.min(tc) == tc
                && out_w.fmt.is_sk()
            {
                let two_o = use_two_term_m(&self.opts, out_w.fmt, tc);
                let q8 = self.q8_scratch();
                if pre.main_q8_two == Some(two_o) && (!need_h_final || pre.main_f32_ready) {
                    self.prof.add_launches(1);
                } else {
                    self.prof.add_launches(2);
                    self.k
                        .wide_read_rmsnorm_q8(
                            d_streams_pre,
                            self.trunk[self.t_readout_r].ptr(),
                            self.trunk[self.t_final_norm].ptr(),
                            d_h_dst,
                            &q8,
                            tc_i,
                            c.num_residuals,
                            c.dim,
                            c.norm_eps,
                            self.trunk_fwht,
                            two_o,
                            &self.stream,
                        )
                        .map_err(|e| format!("final wide_read_rmsnorm_q8: {e}"))?;
                }
                self.call_linear_sk_preq(
                    out_w,
                    &q8,
                    self.d_logits.as_u64(),
                    tc_i,
                    two_o,
                    "final output preq",
                )?;
                self.k
                    .logits_full_top256(
                        self.d_logits.as_u64(),
                        self.d_logits_stage1.as_u64(),
                        self.d_logits_top256.as_u64(),
                        0,
                        0,
                        c.vocab_size,
                        tc_i,
                        &self.stream,
                    )
                    .map_err(|e| format!("logits_full_top256: {e}"))?;
                self.stream
                    .memcpy_d2h_async(
                        &mut self.h_logits_top256_pinned.as_mut_slice()[..tc * 256],
                        &self.d_logits_top256,
                    )
                    .map_err(|e| format!("D2H top256: {e}"))?;
                self.prof.end(pe_out, &self.stream);
                if let Some(t) = t_enq_start {
                    self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                    enq_accounted = true;
                }
                self.stream
                    .synchronize()
                    .map_err(|e| format!("sync top256: {e}"))?;
            } else {
                if !pre.main_f32_ready {
                    self.prof.add_launches(1);
                    self.k
                        .wide_read_rmsnorm(
                            d_streams_pre,
                            self.trunk[self.t_readout_r].ptr(),
                            self.trunk[self.t_final_norm].ptr(),
                            d_h_dst,
                            tc_i,
                            c.num_residuals,
                            c.dim,
                            c.norm_eps,
                            &self.stream,
                        )
                        .map_err(|e| format!("final wide_read_rmsnorm: {e}"))?;
                }
                if let Some(all_dst) = host_all_logits_dst.filter(|_| all_logits_d2h) {
                    self.run_linear_target(
                        self.t_output,
                        d_h_dst,
                        self.d_logits.as_u64(),
                        tc_i,
                    )?;
                    let n_floats = tc * (c.vocab_size as usize);
                    unsafe {
                        check_hip(
                            gpu_kernels::ffi::hipMemcpyAsync(
                                all_dst.as_mut_ptr() as *mut std::ffi::c_void,
                                self.d_logits.as_u64() as *const std::ffi::c_void,
                                n_floats * 4,
                                gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                                self.stream.raw(),
                            ),
                            "D2H all_logits",
                        )
                        .map_err(|e| format!("D2H all_logits: {e}"))?;
                    }
                    self.prof.end(pe_out, &self.stream);
                    if let Some(t) = t_enq_start {
                        self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                        enq_accounted = true;
                    }
                    self.stream
                        .synchronize()
                        .map_err(|e| format!("sync all_logits: {e}"))?;
                } else if batch_top256_rows > 0 {
                    let nr = tc.min(batch_top256_rows);
                    let h_src = d_h_dst + ((tc - nr) * dim * 4) as u64;
                    self.prof.add_launches(2);
                    self.run_linear_target(
                        self.t_output,
                        h_src,
                        self.d_logits.as_u64(),
                        nr as i32,
                    )?;
                    self.k
                        .logits_full_top256(
                            self.d_logits.as_u64(),
                            self.d_logits_stage1.as_u64(),
                            self.d_logits_top256.as_u64(),
                            0,
                            0,
                            c.vocab_size,
                            nr as i32,
                            &self.stream,
                        )
                        .map_err(|e| format!("logits_full_top256: {e}"))?;
                    self.stream
                        .memcpy_d2h_async(
                            &mut self.h_logits_top256_pinned.as_mut_slice()[..nr * 256],
                            &self.d_logits_top256,
                        )
                        .map_err(|e| format!("D2H top256: {e}"))?;
                    self.prof.end(pe_out, &self.stream);
                    if let Some(t) = t_enq_start {
                        self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                        enq_accounted = true;
                    }
                    self.stream
                        .synchronize()
                        .map_err(|e| format!("sync top256: {e}"))?;
                } else if let Some(last_dst) = host_last_logits_dst {
                    let last_h = d_h_dst + ((tc - 1) * dim * 4) as u64;
                    self.run_linear_target(self.t_output, last_h, self.d_logits.as_u64(), 1)?;
                    let n_floats = c.vocab_size as usize;
                    unsafe {
                        check_hip(
                            gpu_kernels::ffi::hipMemcpyAsync(
                                last_dst.as_mut_ptr() as *mut std::ffi::c_void,
                                self.d_logits.as_u64() as *const std::ffi::c_void,
                                n_floats * 4,
                                gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                                self.stream.raw(),
                            ),
                            "D2H last_logits",
                        )
                        .map_err(|e| format!("D2H last_logits: {e}"))?;
                    }
                    self.prof.end(pe_out, &self.stream);
                    if let Some(t) = t_enq_start {
                        self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                        enq_accounted = true;
                    }
                    self.stream
                        .synchronize()
                        .map_err(|e| format!("sync last_logits: {e}"))?;
                } else {
                    self.prof.end(pe_out, &self.stream);
                }
            }
        }
        if !enq_accounted {
            if let Some(t) = t_enq_start {
                self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
            }
        }
        if !self.capturing_graph && dev_argmax_out_or_zero == 0 {
            self.drain_pending_auto_jobs(gpu_hits_acc)?;
        }
        if self.prof.enabled && !self.capturing_graph && dev_argmax_out_or_zero == 0 {
            if compute_final_h {
                self.prof.flush_synced();
            } else {
                self.prof.flush_with_stream(&self.stream);
            }
        }
        Ok(())
    }

    fn launch_target_moe_prologue(
        &mut self,
        moe_idx: usize,
        d_streams_in: u64,
        tc: usize,
        has_d2h: bool,
        use_doorbell: bool,
        slot: usize,
        seq: u64,
        pre_sc_q8_two: Option<bool>,
        pre_sc_f32: bool,
    ) -> Result<(), String> {
        let c = self.man.c.clone();
        let tc_i = tc as i32;
        let latent = c.moe_expert_latent_dim as usize;
        let topk = c.moe_topk as usize;
        let m = &self.moes[moe_idx];
        let sc_r_ptr = self.trunk[m.sc_r].ptr();
        let sc_norm_ptr = self.trunk[m.sc_norm].ptr();
        let gate_w = &self.trunk[m.gate];
        let down_w = &self.trunk[m.down_proj];
        let biases_ptr = self.trunk[m.router_biases].ptr();
        let exp_fmt = m.exp_fmt;

        let need_fwht = self.expert_fwht && exp_fmt != WeightFmt::Mxfp4;
        let z_dst = if need_fwht {
            self.d_z.as_u64()
        } else {
            self.d_z_rot.as_u64()
        };
        let can_fuse = c.moe_num_experts <= 512
            && c.moe_topk <= 16
            && (!need_fwht || (latent & 63) == 0);
        let fuse_doorbell = has_d2h && use_doorbell && tc <= MAX_DOORBELL_TC;

        let two_g = use_two_term_m(&self.opts, gate_w.fmt, tc);
        let two_d = use_two_term_m(&self.opts, down_w.fmt, tc);
        let can_fused_pro_gate = (5..=16).contains(&tc)
            && down_w.w32
            && down_w.fmt == WeightFmt::S8K
            && gate_w.bf16x2
            && (latent % 64) == 0
            && (c.dim % 256) == 0
            && c.moe_num_experts <= 1024
            && gate_w.rows == c.moe_num_experts as i64
            && gate_w.cols == c.dim as i64
            && down_w.rows == latent as i64
            && down_w.cols == c.dim as i64;
        let mut did_fused_fwht = false;
        if can_fused_pro_gate {
            let q8 = if pre_sc_q8_two == Some(two_d) && pre_sc_f32 {
                self.q8_aux_scratch()
            } else {
                let q8 = self.q8_scratch();
                self.prof.add_launches(1);
                self.k
                    .wide_read_rmsnorm_q8(
                        d_streams_in,
                        sc_r_ptr,
                        sc_norm_ptr,
                        self.d_x_sc.as_u64(),
                        &q8,
                        tc_i,
                        c.num_residuals,
                        c.dim,
                        c.norm_eps,
                        self.trunk_fwht,
                        two_d,
                        &self.stream,
                    )
                    .map_err(|e| format!("moe pro wide_read_q8(fused): {e}"))?;
                q8
            };
            self.prof.add_launches(1);
            self.k
                .moe_pro_down_fwht_and_gate_w32(
                    down_w.ptr(),
                    c.moe_expert_latent_dim,
                    c.dim,
                    &q8,
                    self.d_z_rot.as_u64(),
                    need_fwht,
                    gate_w.ptr(),
                    c.moe_num_experts,
                    self.d_x_sc.as_u64(),
                    self.d_gate_logits.as_u64(),
                    tc_i,
                    two_d,
                    &self.stream,
                )
                .map_err(|e| format!("moe_pro_down_fwht_and_gate_w32: {e}"))?;
            did_fused_fwht = true;
        } else if gate_w.fmt.is_sk() && down_w.fmt.is_sk() && two_g == two_d {
            let q8 = if pre_sc_q8_two == Some(two_g) {
                self.q8_aux_scratch()
            } else {
                let q8 = self.q8_scratch();
                self.prof.add_launches(1);
                self.k
                    .wide_read_rmsnorm_q8(
                        d_streams_in,
                        sc_r_ptr,
                        sc_norm_ptr,
                        0,
                        &q8,
                        tc_i,
                        c.num_residuals,
                        c.dim,
                        c.norm_eps,
                        self.trunk_fwht,
                        two_g,
                        &self.stream,
                    )
                    .map_err(|e| format!("moe pro wide_read_q8: {e}"))?;
                q8
            };
            self.call_linear_sk_preq(
                gate_w,
                &q8,
                self.d_gate_logits.as_u64(),
                tc_i,
                two_g,
                "moe gate preq",
            )?;
            self.call_linear_sk_preq(
                down_w,
                &q8,
                z_dst,
                tc_i,
                two_d,
                "moe down_proj preq",
            )?;
        } else if down_w.fmt.is_sk() {
            let q8 = if pre_sc_q8_two == Some(two_d) && pre_sc_f32 {
                self.q8_aux_scratch()
            } else {
                let q8 = self.q8_scratch();
                self.prof.add_launches(1);
                self.k
                    .wide_read_rmsnorm_q8(
                        d_streams_in,
                        sc_r_ptr,
                        sc_norm_ptr,
                        self.d_x_sc.as_u64(),
                        &q8,
                        tc_i,
                        c.num_residuals,
                        c.dim,
                        c.norm_eps,
                        self.trunk_fwht,
                        two_d,
                        &self.stream,
                    )
                    .map_err(|e| format!("moe pro wide_read_q8(out): {e}"))?;
                q8
            };
            // Consume q8 immediately before gate linear can touch scratch
            self.call_linear_sk_preq(
                down_w,
                &q8,
                z_dst,
                tc_i,
                two_d,
                "moe down_proj preq",
            )?;
            self.run_linear_target(
                m.gate,
                self.d_x_sc.as_u64(),
                self.d_gate_logits.as_u64(),
                tc_i,
            )?;
        } else {
            if !pre_sc_f32 {
                self.prof.add_launches(1);
                self.k
                    .wide_read_rmsnorm(
                        d_streams_in,
                        sc_r_ptr,
                        sc_norm_ptr,
                        self.d_x_sc.as_u64(),
                        tc_i,
                        c.num_residuals,
                        c.dim,
                        c.norm_eps,
                        &self.stream,
                    )
                    .map_err(|e| format!("moe pro wide_read: {e}"))?;
            }
            self.run_linear_target(
                m.gate,
                self.d_x_sc.as_u64(),
                self.d_gate_logits.as_u64(),
                tc_i,
            )?;
            self.run_linear_target(m.down_proj, self.d_x_sc.as_u64(), z_dst, tc_i)?;
        }

        let rem_fwht = need_fwht && !did_fused_fwht;
        if can_fuse {
            self.prof.add_launches(1);
            let (pay_dev, seq_dev, seq_val) = if fuse_doorbell {
                (
                    self.h_doorbell_payload.dev_ptr()
                        + (slot * self.doorbell_slot_words * 4) as u64,
                    self.h_doorbell_seq.dev_ptr(),
                    seq,
                )
            } else {
                (0, 0, 0)
            };
            self.k
                .moe_fwht_route_topk_doorbell(
                    if rem_fwht { self.d_z.as_u64() } else { 0 },
                    self.d_z_rot.as_u64(),
                    self.d_gate_logits.as_u64(),
                    biases_ptr,
                    self.d_topk_idx.as_u64(),
                    self.d_topk_w.as_u64(),
                    pay_dev,
                    seq_dev,
                    tc_i,
                    c.moe_num_experts,
                    c.moe_topk,
                    c.moe_expert_latent_dim,
                    c.moe_use_load_balancing_bias,
                    c.moe_routed_scale,
                    seq_val,
                    &self.stream,
                )
                .map_err(|e| format!("moe_fwht_route_topk_doorbell: {e}"))?;
            if fuse_doorbell {
                if !self.capturing_graph {
                    let _ = self.stream.query();
                }
            } else if has_d2h {
                self.dispatch_moe_d2h_or_doorbell(tc, topk, latent, use_doorbell, slot, seq)?;
            }
        } else {
            self.prof.add_launches(if rem_fwht { 2 } else { 1 });
            self.k
                .moe_route_topk(
                    self.d_gate_logits.as_u64(),
                    biases_ptr,
                    self.d_topk_idx.as_u64(),
                    self.d_topk_w.as_u64(),
                    tc_i,
                    c.moe_num_experts,
                    c.moe_topk,
                    c.moe_use_load_balancing_bias,
                    c.moe_routed_scale,
                    &self.stream,
                )
                .map_err(|e| format!("moe_route_topk: {e}"))?;
            if rem_fwht {
                self.k
                    .fwht64_f32(
                        self.d_z.as_u64(),
                        self.d_z_rot.as_u64(),
                        tc_i,
                        c.moe_expert_latent_dim,
                        &self.stream,
                    )
                    .map_err(|e| format!("moe fwht64: {e}"))?;
            }
            if has_d2h {
                self.dispatch_moe_d2h_or_doorbell(tc, topk, latent, use_doorbell, slot, seq)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_mtp_chunk_internal(
        &mut self,
        host_next_ids: Option<&[i32]>,
        dev_next_tok_id_addr: u64,
        tc: usize,
        d_h_prev: u64,
        d_h_mtp_last_out: Option<u64>,
        write_logits_slot: Option<usize>,
        n_extra_vocab: i32,
        d_best_id_out: u64,
        d_second_id_out: u64,
        d_margin_out: u64,
        d_draft_stop_or_zero: u64,
        draft_margin_thresh: f32,
    ) -> Result<(), String> {
        self.forward_mtp_chunk_ctrl(
            host_next_ids,
            dev_next_tok_id_addr,
            tc,
            d_h_prev,
            d_h_mtp_last_out,
            write_logits_slot,
            n_extra_vocab,
            d_best_id_out,
            d_second_id_out,
            d_margin_out,
            d_draft_stop_or_zero,
            draft_margin_thresh,
            0,
            None,
            0,
            0,
            None,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_mtp_chunk_ctrl(
        &mut self,
        host_next_ids: Option<&[i32]>,
        dev_next_tok_id_addr: u64,
        tc: usize,
        d_h_prev: u64,
        d_h_mtp_last_out: Option<u64>,
        write_logits_slot: Option<usize>,
        n_extra_vocab: i32,
        d_best_id_out: u64,
        d_second_id_out: u64,
        d_margin_out: u64,
        d_draft_stop_or_zero: u64,
        draft_margin_thresh: f32,
        dev_ctrl_addr: u64,
        max_s_bucket_opt: Option<usize>,
        d_top3_vals_out: u64,
        d_top3_ids_out: u64,
        mut mtp_db_seq_next: Option<&mut u64>,
        sibling_beams: usize,
    ) -> Result<(), String> {
        if !self.mtp_loaded {
            return Err("MTP module not loaded".to_string());
        }
        if tc == 0 {
            return Ok(());
        }
        let use_ctrl = dev_ctrl_addr != 0;
        let s_total = self.mtp_cur_pos + tc;
        let s_stride = max_s_bucket_opt.unwrap_or(s_total);
        if s_total > self.opts.max_ctx as usize {
            return Err("MTP context length exceeded".to_string());
        }
        let start_pos = self.mtp_cur_pos;
        let tc_i = tc as i32;
        let c = self.man.c.clone();
        let mc = self.mtp_man.c.clone();
        let dim = c.dim as usize;
        let q_dim = (c.n_heads * c.head_dim) as usize;
        let kv_dim = (c.n_kv_heads * c.head_dim) as usize;
        let dsa_heads = mc.mtp_dsa_n_heads;
        let dsa_hdim = mc.mtp_dsa_head_dim;
        let dsa_topk = mc.mtp_dsa_topk;
        let n_attn_stack = q_dim + 2 * kv_dim + (dsa_hdim as usize);
        let latent = c.moe_expert_latent_dim as usize;
        let inter = c.moe_expert_hidden_dim as usize;
        let topk = c.moe_topk as usize;
        let n_exp = self.mtp_man.n_experts_per_layer;

        if !use_ctrl {
            self.ensure_mtp_pages(s_total)?;
        }

        let d_mtp_emb = self.d_mtp_emb_addr;
        let d_mtp_cat = self.d_mtp_cat.as_ref().unwrap().as_u64();
        let d_mtp_res0 = self.d_mtp_res0_addr;
        let d_mtp_res1 = self.d_mtp_res1_addr;

        if let Some(ids) = host_next_ids {
            self.embed_tokens_to_gpu(ids, d_mtp_emb)?;
        } else {
            if self.emb.mapped_dev_ptr == 0 {
                return Err("Device-chained MTP requires mapped tok_embeddings".to_string());
            }
            if self.emb.w32 {
                self.k
                    .embed_gather_mapped_w32(
                        dev_next_tok_id_addr,
                        tc_i,
                        self.emb.mapped_dev_ptr,
                        self.emb.fmt,
                        self.emb.vocab as i32,
                        self.emb.dim as i32,
                        d_mtp_emb,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp embed_gather_mapped_w32: {e}"))?;
            } else {
                self.k
                    .embed_gather_mapped(
                        dev_next_tok_id_addr,
                        tc_i,
                        self.emb.mapped_dev_ptr,
                        self.emb.fmt,
                        self.emb.vocab as i32,
                        self.emb.dim as i32,
                        d_mtp_emb,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp embed_gather_mapped: {e}"))?;
            }
        }

        // Fused Megatron input concat RMSNorm -> mtp_linear
        let mtp_lin = &self.mtp_trunk[self.t_mtp_linear];
        if mtp_lin.fmt.is_sk() {
            let two_m = use_two_term_m(&self.opts, mtp_lin.fmt, tc);
            let q8 = self.q8_scratch();
            self.k
                .mtp_concat_rmsnorm_q8(
                    d_mtp_emb,
                    d_h_prev,
                    self.mtp_trunk[self.t_mtp_norm_e].ptr(),
                    self.mtp_trunk[self.t_mtp_norm_h].ptr(),
                    0,
                    &q8,
                    tc_i,
                    c.dim,
                    c.norm_eps,
                    self.mtp_trunk_fwht,
                    two_m,
                    &self.stream,
                )
                .map_err(|e| format!("mtp_concat_rmsnorm_q8: {e}"))?;
            self.call_linear_sk_preq(
                mtp_lin,
                &q8,
                d_mtp_res0,
                tc_i,
                two_m,
                "mtp_linear preq",
            )?;
        } else {
            self.k
                .mtp_concat_rmsnorm(
                    d_mtp_emb,
                    d_h_prev,
                    self.mtp_trunk[self.t_mtp_norm_e].ptr(),
                    self.mtp_trunk[self.t_mtp_norm_h].ptr(),
                    d_mtp_cat,
                    tc_i,
                    c.dim,
                    c.norm_eps,
                    &self.stream,
                )
                .map_err(|e| format!("mtp_concat_rmsnorm: {e}"))?;
            self.run_linear_mtp(self.t_mtp_linear, d_mtp_cat, d_mtp_res0, tc_i)?;
        }

        let n_mtp_layers = mc.mtp_n_layers as usize;
        let kv_only = n_mtp_layers == 1
            && d_h_mtp_last_out.is_none()
            && write_logits_slot.is_none()
            && d_best_id_out == 0
            && d_top3_ids_out == 0;
        let slice_tail = !kv_only && n_mtp_layers == 1 && tc > 1 && sibling_beams == 0;
        let eff_tc = if slice_tail { 1 } else { tc };
        let eff_tc_i = eff_tc as i32;
        let row_off = if slice_tail { tc - 1 } else { 0 };
        let eff_res0 = d_mtp_res0 + (row_off * dim * 4) as u64;
        let eff_start_pos = start_pos + row_off;
        let eff_ctrl_addr = if use_ctrl && slice_tail {
            self.d_mtp_ctrls.as_u64() + (MAX_MTP_DEPTH * std::mem::size_of::<DevStepCtrl>()) as u64
        } else {
            dev_ctrl_addr
        };
        let eff_x_norm = self.d_x_norm.as_u64() + (row_off * dim * 4) as u64;

        for l in 0..n_mtp_layers {
            let cpu_moe_idx = self.man.n_moe_layers + l;
            let (
                attn_norm_idx,
                wo_idx,
                idx_q_norm_w,
                idx_q_norm_b,
                idx_wq_b,
                idx_k_norm_w,
                idx_k_norm_b,
                idx_weights_proj,
                sc_norm_opt,
                gate_idx,
                biases_idx,
                down_proj_idx,
                routed_norm_idx,
                up_proj_idx,
                ffn_norm_idx,
                sh_w1_idx,
                sh_w2_idx,
                wq_idx,
                wk_idx,
                wv_idx,
                idx_wk_idx,
                n_gpu_res,
                exp_fmt,
                w32_layout,
                d_descs_ptr,
                has_stacked,
            ) = {
                let ml = &self.mtp_layers[l];
                (
                    ml.attn_norm,
                    ml.wo,
                    ml.idx_q_norm_w,
                    ml.idx_q_norm_b,
                    ml.idx_wq_b,
                    ml.idx_k_norm_w,
                    ml.idx_k_norm_b,
                    ml.idx_weights_proj,
                    ml.sc_norm,
                    ml.gate,
                    ml.router_biases,
                    ml.down_proj,
                    ml.routed_norm,
                    ml.up_proj,
                    ml.ffn_norm,
                    ml.sh_w1,
                    ml.sh_w2,
                    ml.wq,
                    ml.wk,
                    ml.wv,
                    ml.idx_wk,
                    ml.n_gpu_resident,
                    ml.exp_fmt,
                    ml.w32_layout,
                    ml.d_descs.as_u64(),
                    ml.stacked_qkvk.is_some(),
                )
            };

            let has_cpu = n_gpu_res < n_exp;
            let do_early_moe = !kv_only
                && mc.mtp_shortcut_moe
                && self.opts.early_shortcut_moe
                && (!has_cpu || eff_tc <= self.max_doorbell_tc);
            let mut cur_seq = 0u64;
            let mut cur_slot = 0usize;
            let mut used_db = false;
            let mut ctrl_db_seq = 0u64;
            if !kv_only
                && use_ctrl
                && has_cpu
                && self.opts.use_doorbell
                && eff_tc <= self.max_doorbell_tc
            {
                if let Some(ref mut sn) = mtp_db_seq_next {
                    ctrl_db_seq = **sn;
                    **sn += 1;
                }
            }

            let launch_mtp_moe_pro = |engine: &mut Self,
                                      sc_in: u64,
                                      already_normed: bool,
                                      seq_out: &mut u64,
                                      slot_out: &mut usize,
                                      db_out: &mut bool|
             -> Result<(), String> {
                let need_fwht = engine.mtp_expert_fwht && exp_fmt != WeightFmt::Mxfp4;
                let z_dst = if need_fwht {
                    engine.d_z.as_u64()
                } else {
                    engine.d_z_rot.as_u64()
                };
                let gate_fmt = engine.mtp_trunk[gate_idx].fmt;
                let down_fmt = engine.mtp_trunk[down_proj_idx].fmt;
                if !already_normed && down_fmt.is_sk() && !gate_fmt.is_sk() {
                    let two_d = use_two_term_m(&engine.opts, down_fmt, eff_tc);
                    let q8 = engine.q8_scratch();
                    engine
                        .k
                        .rmsnorm_q8(
                            sc_in,
                            engine.mtp_trunk[sc_norm_opt.unwrap()].ptr(),
                            engine.d_x_sc.as_u64(),
                            &q8,
                            eff_tc_i,
                            c.dim,
                            c.norm_eps,
                            engine.mtp_trunk_fwht,
                            two_d,
                            &engine.stream,
                        )
                        .map_err(|e| format!("mtp sc rmsnorm_q8: {e}"))?;
                    // Consume q8 immediately before gate linear can touch scratch
                    let down_w = &engine.mtp_trunk[down_proj_idx];
                    engine.call_linear_sk_preq(
                        down_w,
                        &q8,
                        z_dst,
                        eff_tc_i,
                        two_d,
                        "mtp down_proj preq",
                    )?;
                    engine.run_linear_mtp(
                        gate_idx,
                        engine.d_x_sc.as_u64(),
                        engine.d_gate_logits.as_u64(),
                        eff_tc_i,
                    )?;
                } else {
                    let xs = if !already_normed {
                        let norm_ptr = engine.mtp_trunk[sc_norm_opt.unwrap()].ptr();
                        engine
                            .k
                            .rmsnorm(
                                sc_in,
                                norm_ptr,
                                engine.d_x_sc.as_u64(),
                                eff_tc_i,
                                c.dim,
                                c.norm_eps,
                                &engine.stream,
                            )
                            .map_err(|e| format!("mtp sc_norm: {e}"))?;
                        engine.d_x_sc.as_u64()
                    } else {
                        sc_in
                    };
                    engine.run_linear_mtp(gate_idx, xs, engine.d_gate_logits.as_u64(), eff_tc_i)?;
                    engine.run_linear_mtp(down_proj_idx, xs, z_dst, eff_tc_i)?;
                }

                if has_cpu && engine.opts.use_doorbell && eff_tc <= engine.max_doorbell_tc {
                    if use_ctrl {
                        *seq_out = ctrl_db_seq;
                        *slot_out = (*seq_out as usize) & (engine.doorbell_slots - 1);
                        *db_out = true;
                    } else {
                        if engine.pending_auto_jobs.len() >= engine.doorbell_slots - 1 {
                            let mut dummy_hits = 0u64;
                            engine.drain_pending_auto_jobs(&mut dummy_hits)?;
                        }
                        engine.doorbell_seq_issued += 1;
                        *seq_out = engine.doorbell_seq_issued;
                        *slot_out = (*seq_out as usize) & (engine.doorbell_slots - 1);
                        *db_out = true;
                        if let Some(pool) = engine.cpu_experts.as_ref() {
                            pool.arm_autonomous_layer(cpu_moe_idx, eff_tc, *seq_out);
                        }
                    }
                }
                let can_fuse = c.moe_num_experts <= 512
                    && c.moe_topk <= 16
                    && (!need_fwht || (latent & 63) == 0);
                let fuse_doorbell = has_cpu && *db_out && eff_tc <= MAX_DOORBELL_TC;
                if can_fuse {
                    let (pay_dev, seq_dev, seq_val) = if fuse_doorbell {
                        (
                            engine.h_doorbell_payload.dev_ptr()
                                + (*slot_out * engine.doorbell_slot_words * 4) as u64,
                            engine.h_doorbell_seq.dev_ptr(),
                            *seq_out,
                        )
                    } else {
                        (0, 0, 0)
                    };
                    engine
                        .k
                        .moe_fwht_route_topk_doorbell(
                            if need_fwht { engine.d_z.as_u64() } else { 0 },
                            engine.d_z_rot.as_u64(),
                            engine.d_gate_logits.as_u64(),
                            engine.mtp_trunk[biases_idx].ptr(),
                            engine.d_topk_idx.as_u64(),
                            engine.d_topk_w.as_u64(),
                            pay_dev,
                            seq_dev,
                            eff_tc_i,
                            c.moe_num_experts,
                            c.moe_topk,
                            c.moe_expert_latent_dim,
                            c.moe_use_load_balancing_bias,
                            c.moe_routed_scale,
                            seq_val,
                            &engine.stream,
                        )
                        .map_err(|e| format!("mtp moe_fwht_route_topk_doorbell: {e}"))?;
                    if fuse_doorbell {
                        if !engine.capturing_graph {
                            let _ = engine.stream.query();
                        }
                    } else if has_cpu {
                        engine.dispatch_moe_d2h_or_doorbell(
                            eff_tc, topk, latent, *db_out, *slot_out, *seq_out,
                        )?;
                    }
                } else {
                    engine
                        .k
                        .moe_route_topk(
                            engine.d_gate_logits.as_u64(),
                            engine.mtp_trunk[biases_idx].ptr(),
                            engine.d_topk_idx.as_u64(),
                            engine.d_topk_w.as_u64(),
                            eff_tc_i,
                            c.moe_num_experts,
                            c.moe_topk,
                            c.moe_use_load_balancing_bias,
                            c.moe_routed_scale,
                            &engine.stream,
                        )
                        .map_err(|e| format!("mtp moe_route_topk: {e}"))?;
                    if need_fwht {
                        engine
                            .k
                            .fwht64_f32(
                                engine.d_z.as_u64(),
                                engine.d_z_rot.as_u64(),
                                eff_tc_i,
                                c.moe_expert_latent_dim,
                                &engine.stream,
                            )
                            .map_err(|e| format!("mtp fwht64: {e}"))?;
                    }
                    if has_cpu {
                        engine.dispatch_moe_d2h_or_doorbell(
                            eff_tc, topk, latent, *db_out, *slot_out, *seq_out,
                        )?;
                    }
                }
                Ok(())
            };

            if do_early_moe {
                launch_mtp_moe_pro(
                    self,
                    eff_res0,
                    false,
                    &mut cur_seq,
                    &mut cur_slot,
                    &mut used_db,
                )?;
            }

            // MTP Sparse NoPE MQA + DSA Indexer
            let d_attn_proj = self.d_stage_scratch.as_u64();
            let d_a_ctx = d_attn_proj + (tc * n_attn_stack * 4) as u64;
            let partial_buf = d_a_ctx + (eff_tc * q_dim * 4) as u64;
            let eff_attn_proj = d_attn_proj + (row_off * n_attn_stack * 4) as u64;
            let off_ak = q_dim;
            let off_av = off_ak + kv_dim;
            let off_idxk = off_av + kv_dim;

            if has_stacked {
                let st_w = self.mtp_layers[l].stacked_qkvk.as_ref().unwrap();
                if st_w.fmt.is_sk() {
                    let two_a = use_two_term_m(&self.opts, st_w.fmt, tc);
                    let q8 = self.q8_scratch();
                    self.k
                        .rmsnorm_q8(
                            d_mtp_res0,
                            self.mtp_trunk[attn_norm_idx].ptr(),
                            self.d_x_norm.as_u64(),
                            &q8,
                            tc_i,
                            c.dim,
                            c.norm_eps,
                            self.mtp_trunk_fwht,
                            two_a,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp attn rmsnorm_q8: {e}"))?;
                    self.call_linear_sk_preq(
                        st_w,
                        &q8,
                        d_attn_proj,
                        tc_i,
                        two_a,
                        "mtp stacked_qkvk preq",
                    )?;
                } else {
                    self.k
                        .rmsnorm(
                            d_mtp_res0,
                            self.mtp_trunk[attn_norm_idx].ptr(),
                            self.d_x_norm.as_u64(),
                            tc_i,
                            c.dim,
                            c.norm_eps,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp attn rmsnorm: {e}"))?;
                    self.run_linear_tensor(
                        st_w,
                        self.d_x_norm.as_u64(),
                        d_attn_proj,
                        tc_i,
                        self.mtp_trunk_fwht,
                    )?;
                }
            } else {
                self.k
                    .rmsnorm(
                        d_mtp_res0,
                        self.mtp_trunk[attn_norm_idx].ptr(),
                        self.d_x_norm.as_u64(),
                        tc_i,
                        c.dim,
                        c.norm_eps,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp attn rmsnorm: {e}"))?;
                if tc == 1 {
                    self.run_linear_mtp(wq_idx, self.d_x_norm.as_u64(), d_attn_proj, 1)?;
                    self.run_linear_mtp(
                        wk_idx,
                        self.d_x_norm.as_u64(),
                        d_attn_proj + (off_ak * 4) as u64,
                        1,
                    )?;
                    self.run_linear_mtp(
                        wv_idx,
                        self.d_x_norm.as_u64(),
                        d_attn_proj + (off_av * 4) as u64,
                        1,
                    )?;
                    self.run_linear_mtp(
                        idx_wk_idx,
                        self.d_x_norm.as_u64(),
                        d_attn_proj + (off_idxk * 4) as u64,
                        1,
                    )?;
                } else {
                    let copy2d = |src: u64, cols: usize, off: usize| -> Result<(), String> {
                        self.dev
                            .memcpy_2d_d2d_async(
                                d_attn_proj + (off * 4) as u64,
                                n_attn_stack * 4,
                                src,
                                cols * 4,
                                cols * 4,
                                tc,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp attn memcpy2d: {e}"))
                    };
                    self.run_linear_mtp(wq_idx, self.d_x_norm.as_u64(), d_a_ctx, tc_i)?;
                    copy2d(d_a_ctx, q_dim, 0)?;
                    self.run_linear_mtp(wk_idx, self.d_x_norm.as_u64(), self.d_idx_q.as_u64(), tc_i)?;
                    copy2d(self.d_idx_q.as_u64(), kv_dim, off_ak)?;
                    self.run_linear_mtp(
                        wv_idx,
                        self.d_x_norm.as_u64(),
                        self.d_idx_qin.as_u64(),
                        tc_i,
                    )?;
                    copy2d(self.d_idx_qin.as_u64(), kv_dim, off_av)?;
                    self.run_linear_mtp(
                        idx_wk_idx,
                        self.d_x_norm.as_u64(),
                        self.d_idx_k.as_u64(),
                        tc_i,
                    )?;
                    copy2d(self.d_idx_k.as_u64(), dsa_hdim as usize, off_idxk)?;
                }
            }

            let dense_window = s_stride <= dsa_topk as usize;
            let idx_q_ptr = if dense_window || kv_only || slice_tail {
                0
            } else {
                self.d_idx_q.as_u64()
            };
            let compute_idx_q_and_w = |engine: &mut Self, x_norm_addr: u64, n_rows: i32| -> Result<(), String> {
                let mtp_idx_wq_b_w = &engine.mtp_trunk[idx_wq_b];
                if mtp_idx_wq_b_w.fmt.is_sk() && (c.dim & 63) == 0 {
                    let two_iq = use_two_term_m(&engine.opts, mtp_idx_wq_b_w.fmt, n_rows as usize);
                    let q8 = engine.q8_scratch();
                    engine
                        .k
                        .layernorm_fwht_q8(
                            x_norm_addr,
                            engine.mtp_trunk[idx_q_norm_w].ptr(),
                            engine.mtp_trunk[idx_q_norm_b].ptr(),
                            0,
                            &q8,
                            n_rows,
                            c.dim,
                            c.dim,
                            mc.mtp_dsa_norm_eps,
                            engine.mtp_trunk_fwht,
                            two_iq,
                            &engine.stream,
                        )
                        .map_err(|e| format!("mtp layernorm_fwht_q8 idx_q: {e}"))?;
                    engine.call_linear_sk_preq(
                        mtp_idx_wq_b_w,
                        &q8,
                        engine.d_idx_q.as_u64(),
                        n_rows,
                        two_iq,
                        "mtp idx_wq_b preq",
                    )?;
                } else {
                    engine
                        .k
                        .layernorm(
                            x_norm_addr,
                            engine.mtp_trunk[idx_q_norm_w].ptr(),
                            engine.mtp_trunk[idx_q_norm_b].ptr(),
                            engine.d_idx_qin.as_u64(),
                            n_rows,
                            c.dim,
                            c.dim,
                            mc.mtp_dsa_norm_eps,
                            &engine.stream,
                        )
                        .map_err(|e| format!("mtp idx_q norm: {e}"))?;
                    engine.run_linear_mtp(
                        idx_wq_b,
                        engine.d_idx_qin.as_u64(),
                        engine.d_idx_q.as_u64(),
                        n_rows,
                    )?;
                }
                engine.run_linear_mtp(
                    idx_weights_proj,
                    x_norm_addr,
                    engine.d_idx_w.as_u64(),
                    n_rows,
                )?;
                Ok(())
            };
            if !dense_window && !kv_only && !slice_tail {
                compute_idx_q_and_w(self, self.d_x_norm.as_u64(), tc_i)?;
            }

            let w_scale = 1.0f32 / ((dsa_hdim * dsa_heads) as f32).sqrt();
            let use_fused_mtp_attn_prep =
                self.mtp_fp8_kv && mc.mtp_dsa_fp8_indexer && dsa_hdim <= 256 && tc <= 64;
            {
                let ml = &self.mtp_layers[l];
                if use_fused_mtp_attn_prep {
                    let kvp = ml.kv.kv_fp8_ptrs();
                    self.k
                        .attn_prep_kv_idx_paged_fp8_ctrl(
                            d_attn_proj + (off_ak * 4) as u64,
                            d_attn_proj + (off_av * 4) as u64,
                            n_attn_stack as i32,
                            &kvp,
                            kv_dim as i32,
                            d_attn_proj + (off_idxk * 4) as u64,
                            self.mtp_trunk[idx_k_norm_w].ptr(),
                            self.mtp_trunk[idx_k_norm_b].ptr(),
                            mc.mtp_dsa_norm_eps,
                            ml.kv.d_ikq_tbl.as_u64(),
                            ml.kv.d_iks_tbl.as_u64(),
                            idx_q_ptr,
                            dsa_heads,
                            dsa_hdim,
                            tc_i,
                            start_pos as i32,
                            dev_ctrl_addr,
                            true,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp attn_prep_kv_idx_paged_fp8_ctrl: {e}"))?;
                } else {
                    if self.mtp_fp8_kv {
                        let kvp = ml.kv.kv_fp8_ptrs();
                        self.k
                            .quant_kv_paged_fp8_ctrl(
                                d_attn_proj + (off_ak * 4) as u64,
                                d_attn_proj + (off_av * 4) as u64,
                                n_attn_stack as i32,
                                &kvp,
                                tc_i,
                                kv_dim as i32,
                                start_pos as i32,
                                dev_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp quant_kv_paged_fp8_ctrl: {e}"))?;
                    } else {
                        let kvp = ml.kv.kv_f32_ptrs();
                        self.k
                            .copy_kv_paged_f32_ctrl(
                                d_attn_proj + (off_ak * 4) as u64,
                                d_attn_proj + (off_av * 4) as u64,
                                n_attn_stack as i32,
                                &kvp,
                                tc_i,
                                kv_dim as i32,
                                start_pos as i32,
                                dev_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp copy_kv_paged_f32_ctrl: {e}"))?;
                    }
                    self.k
                        .layernorm(
                            d_attn_proj + (off_idxk * 4) as u64,
                            self.mtp_trunk[idx_k_norm_w].ptr(),
                            self.mtp_trunk[idx_k_norm_b].ptr(),
                            self.d_idx_k.as_u64(),
                            tc_i,
                            dsa_hdim,
                            n_attn_stack as i32,
                            mc.mtp_dsa_norm_eps,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp idx_k norm: {e}"))?;
                    if mc.mtp_dsa_fp8_indexer {
                        if !dense_window && !kv_only && !slice_tail {
                            self.k
                                .qdq_fp8_128_inplace(
                                    self.d_idx_q.as_u64(),
                                    tc_i * dsa_heads,
                                    dsa_hdim,
                                    &self.stream,
                                )
                                .map_err(|e| format!("mtp qdq_fp8: {e}"))?;
                        }
                        self.k
                            .quant_idxk_paged_fp8_ctrl(
                                self.d_idx_k.as_u64(),
                                ml.kv.d_ikq_tbl.as_u64(),
                                ml.kv.d_iks_tbl.as_u64(),
                                tc_i,
                                dsa_hdim,
                                start_pos as i32,
                                dev_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp quant_idxk_paged_fp8_ctrl: {e}"))?;
                    } else if kv_only {
                        self.k
                            .copy_idxk_paged_f32_ctrl(
                                self.d_idx_k.as_u64(),
                                ml.kv.d_ikq_tbl.as_u64(),
                                tc_i,
                                dsa_hdim,
                                start_pos as i32,
                                dev_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp copy_idxk_paged_f32_ctrl(kv_only): {e}"))?;
                    }
                }
            }
            if kv_only {
                if !self.capturing_graph {
                    self.mtp_cur_pos += tc;
                }
                return Ok(());
            }
            if !dense_window && slice_tail {
                compute_idx_q_and_w(self, eff_x_norm, eff_tc_i)?;
                if mc.mtp_dsa_fp8_indexer {
                    self.k
                        .qdq_fp8_128_inplace(
                            self.d_idx_q.as_u64(),
                            eff_tc_i * dsa_heads,
                            dsa_hdim,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp qdq_fp8(tail): {e}"))?;
                }
            }
            {
                let ml = &self.mtp_layers[l];
                let anc_mask = if sibling_beams >= 3 {
                    [0x0004_0002_0001u64, 0, 0, 0]
                } else {
                    [0x0002_0001u64, 0, 0, 0]
                };
                if mc.mtp_dsa_fp8_indexer {
                    if !dense_window {
                        if sibling_beams > 0 {
                            self.k
                                .dsa_idx_scores_paged_fp8_tree_t16(
                                    self.d_idx_q.as_u64(),
                                    self.d_idx_w.as_u64(),
                                    ml.kv.d_ikq_tbl.as_u64(),
                                    ml.kv.d_iks_tbl.as_u64(),
                                    self.d_idx_scores.as_u64(),
                                    eff_tc_i,
                                    s_stride as i32,
                                    eff_start_pos as i32,
                                    dsa_heads,
                                    dsa_hdim,
                                    w_scale,
                                    anc_mask,
                                    eff_ctrl_addr,
                                    true,
                                    &self.stream,
                                )
                                .map_err(|e| format!("mtp dsa_idx_scores_fp8_tree_t16: {e}"))?;
                        } else {
                            self.k
                                .dsa_idx_scores_paged_fp8_ctrl(
                                    self.d_idx_q.as_u64(),
                                    self.d_idx_w.as_u64(),
                                    ml.kv.d_ikq_tbl.as_u64(),
                                    ml.kv.d_iks_tbl.as_u64(),
                                    self.d_idx_scores.as_u64(),
                                    eff_tc_i,
                                    s_stride as i32,
                                    eff_start_pos as i32,
                                    dsa_heads,
                                    dsa_hdim,
                                    w_scale,
                                    eff_ctrl_addr,
                                    true,
                                    &self.stream,
                                )
                                .map_err(|e| format!("mtp dsa_idx_scores_fp8_ctrl: {e}"))?;
                        }
                        self.k
                            .dsa_topk_select_ctrl(
                                self.d_idx_scores.as_u64(),
                                self.d_idx_topk.as_u64(),
                                eff_tc_i,
                                s_stride as i32,
                                eff_start_pos as i32,
                                dsa_topk,
                                eff_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp dsa_topk_select_ctrl: {e}"))?;
                    }
                } else {
                    self.k
                        .copy_idxk_paged_f32_ctrl(
                            self.d_idx_k.as_u64(),
                            ml.kv.d_ikq_tbl.as_u64(),
                            tc_i,
                            dsa_hdim,
                            start_pos as i32,
                            dev_ctrl_addr,
                            true,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp copy_idxk_paged_f32_ctrl: {e}"))?;
                    if !dense_window {
                        if sibling_beams > 0 {
                            self.k
                                .dsa_idx_scores_paged_f32_tree_t16(
                                    self.d_idx_q.as_u64(),
                                    self.d_idx_w.as_u64(),
                                    ml.kv.d_ikq_tbl.as_u64(),
                                    self.d_idx_scores.as_u64(),
                                    eff_tc_i,
                                    s_stride as i32,
                                    eff_start_pos as i32,
                                    dsa_heads,
                                    dsa_hdim,
                                    w_scale,
                                    anc_mask,
                                    eff_ctrl_addr,
                                    true,
                                    &self.stream,
                                )
                                .map_err(|e| format!("mtp dsa_idx_scores_f32_tree_t16: {e}"))?;
                        } else {
                            self.k
                                .dsa_idx_scores_paged_f32_ctrl(
                                    self.d_idx_q.as_u64(),
                                    self.d_idx_w.as_u64(),
                                    ml.kv.d_ikq_tbl.as_u64(),
                                    self.d_idx_scores.as_u64(),
                                    eff_tc_i,
                                    s_stride as i32,
                                    eff_start_pos as i32,
                                    dsa_heads,
                                    dsa_hdim,
                                    w_scale,
                                    eff_ctrl_addr,
                                    true,
                                    &self.stream,
                                )
                                .map_err(|e| format!("mtp dsa_idx_scores_f32_ctrl: {e}"))?;
                        }
                        self.k
                            .dsa_topk_select_ctrl(
                                self.d_idx_scores.as_u64(),
                                self.d_idx_topk.as_u64(),
                                eff_tc_i,
                                s_stride as i32,
                                eff_start_pos as i32,
                                dsa_topk,
                                eff_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp dsa_topk_select_ctrl: {e}"))?;
                    }
                }

                if self.mtp_fp8_kv {
                    let kvp = ml.kv.kv_fp8_ptrs();
                    if sibling_beams > 0 && dense_window && c.n_heads == 16 && c.head_dim == 256 {
                        self.k
                            .flash_mqa_paged_fp8_tree_t16(
                                eff_attn_proj,
                                &kvp,
                                d_a_ctx,
                                partial_buf,
                                eff_tc_i,
                                eff_start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                dsa_topk,
                                anc_mask,
                                eff_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp flash_mqa_fp8_tree_t16: {e}"))?;
                    } else if sibling_beams > 0 {
                        self.k
                            .sparse_mqa_attn_paged_fp8_tree_t16(
                                eff_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                eff_tc_i,
                                eff_start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                dsa_topk,
                                anc_mask,
                                eff_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp sparse_mqa_attn_fp8_tree_t16: {e}"))?;
                    } else if use_ctrl {
                        self.k
                            .sparse_mqa_attn_paged_fp8_ctrl(
                                eff_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                eff_tc_i,
                                eff_start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                dsa_topk,
                                eff_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp sparse_mqa_attn_fp8_ctrl: {e}"))?;
                    } else {
                        self.k
                            .flash_mqa_paged_fp8(
                                eff_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                eff_tc_i,
                                eff_start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                dsa_topk,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp flash_mqa_fp8: {e}"))?;
                    }
                } else {
                    let kvp = ml.kv.kv_f32_ptrs();
                    if sibling_beams > 0 {
                        self.k
                            .sparse_mqa_attn_paged_f32_tree_t16(
                                eff_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                eff_tc_i,
                                eff_start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                dsa_topk,
                                anc_mask,
                                eff_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp sparse_mqa_attn_f32_tree_t16: {e}"))?;
                    } else if use_ctrl {
                        self.k
                            .sparse_mqa_attn_paged_f32_ctrl(
                                eff_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                eff_tc_i,
                                eff_start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                dsa_topk,
                                eff_ctrl_addr,
                                true,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp sparse_mqa_attn_f32_ctrl: {e}"))?;
                    } else {
                        self.k
                            .flash_mqa_paged_f32(
                                eff_attn_proj,
                                &kvp,
                                self.d_idx_topk.as_u64(),
                                d_a_ctx,
                                partial_buf,
                                eff_tc_i,
                                eff_start_pos as i32,
                                c.n_heads,
                                c.head_dim,
                                n_attn_stack as i32,
                                dsa_topk,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp flash_mqa_f32: {e}"))?;
                    }
                }
            }

            self.run_linear_mtp(wo_idx, d_a_ctx, self.d_y_mix.as_u64(), eff_tc_i)?;

            let sh_w1 = &self.mtp_trunk[sh_w1_idx];
            if sh_w1.fmt.is_sk() {
                let two_s1 = use_two_term_m(&self.opts, sh_w1.fmt, eff_tc);
                let q8 = self.q8_scratch();
                self.k
                    .add_rmsnorm_q8(
                        eff_res0,
                        self.d_y_mix.as_u64(),
                        self.mtp_trunk[ffn_norm_idx].ptr(),
                        d_mtp_res1,
                        if !do_early_moe && !mc.mtp_shortcut_moe {
                            eff_x_norm
                        } else {
                            0
                        },
                        &q8,
                        eff_tc_i,
                        c.dim,
                        c.norm_eps,
                        self.mtp_trunk_fwht,
                        two_s1,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp add_rmsnorm_q8: {e}"))?;

                if !do_early_moe {
                    if mc.mtp_shortcut_moe {
                        launch_mtp_moe_pro(
                            self,
                            eff_res0,
                            false,
                            &mut cur_seq,
                            &mut cur_slot,
                            &mut used_db,
                        )?;
                    } else {
                        launch_mtp_moe_pro(
                            self,
                            eff_x_norm,
                            true,
                            &mut cur_seq,
                            &mut cur_slot,
                            &mut used_db,
                        )?;
                    }
                    // Restore q8 if prologue overwrote it!
                    self.k
                        .rmsnorm_q8(
                            d_mtp_res1,
                            self.mtp_trunk[ffn_norm_idx].ptr(),
                            0,
                            &q8,
                            eff_tc_i,
                            c.dim,
                            c.norm_eps,
                            self.mtp_trunk_fwht,
                            two_s1,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp rmsnorm_q8 restore: {e}"))?;
                }
                let sh_w1_ref = &self.mtp_trunk[sh_w1_idx];
                let sh_w2_ref = &self.mtp_trunk[sh_w2_idx];
                if eff_tc <= 16
                    && inter >= 4096
                    && (inter & 63) == 0
                    && (c.dim & 255) == 0
                    && sh_w1_ref.w32
                    && sh_w1_ref.fmt == WeightFmt::S8K
                    && sh_w2_ref.fmt.is_sk()
                {
                    let two_s2 = use_two_term_m(&self.opts, sh_w2_ref.fmt, eff_tc);
                    let use_wmma = self.eff_use_wmma(eff_tc);
                    let q8_mid = self.q8_aux_scratch();
                    self.k
                        .linear_s8k_w32_preq_relu2_fwht_q8_ex(
                            sh_w1_ref.ptr(),
                            sh_w1_ref.rows as i32,
                            sh_w1_ref.cols as i32,
                            &q8,
                            &q8_mid,
                            0,
                            eff_tc_i,
                            c.squared_relu_clamp_scale,
                            self.mtp_trunk_fwht,
                            two_s1,
                            two_s2,
                            use_wmma,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp sh linear_s8k_w32_preq_relu2_fwht_q8_ex: {e}"))?;
                    self.call_linear_sk_preq(
                        sh_w2_ref,
                        &q8_mid,
                        self.d_y_shared.as_u64(),
                        eff_tc_i,
                        two_s2,
                        "mtp sh_w2 preq",
                    )?;
                } else {
                    self.call_linear_sk_preq(
                        sh_w1_ref,
                        &q8,
                        self.d_ffn_h.as_u64(),
                        eff_tc_i,
                        two_s1,
                        "mtp sh_w1 preq",
                    )?;
                    if sh_w2_ref.fmt.is_sk() {
                        let two_s2 = use_two_term_m(&self.opts, sh_w2_ref.fmt, eff_tc);
                        self.k
                            .clamped_relu2_fwht_q8(
                                self.d_ffn_h.as_u64(),
                                0,
                                &q8,
                                eff_tc_i,
                                c.moe_expert_hidden_dim,
                                c.squared_relu_clamp_scale,
                                self.mtp_trunk_fwht,
                                two_s2,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp sh_w2 quant: {e}"))?;
                        self.call_linear_sk_preq(
                            sh_w2_ref,
                            &q8,
                            self.d_y_shared.as_u64(),
                            eff_tc_i,
                            two_s2,
                            "mtp sh_w2 preq",
                        )?;
                    } else {
                        self.k
                            .clamped_relu2(
                                self.d_ffn_h.as_u64(),
                                self.d_ffn_h.as_u64(),
                                eff_tc * inter,
                                c.squared_relu_clamp_scale,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp clamped_relu2: {e}"))?;
                        self.run_linear_mtp(
                            sh_w2_idx,
                            self.d_ffn_h.as_u64(),
                            self.d_y_shared.as_u64(),
                            eff_tc_i,
                        )?;
                    }
                }
            } else {
                self.k
                    .add_rmsnorm(
                        eff_res0,
                        self.d_y_mix.as_u64(),
                        self.mtp_trunk[ffn_norm_idx].ptr(),
                        d_mtp_res1,
                        eff_x_norm,
                        eff_tc_i,
                        c.dim,
                        c.norm_eps,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp add_rmsnorm: {e}"))?;
                if !do_early_moe {
                    if mc.mtp_shortcut_moe {
                        launch_mtp_moe_pro(
                            self,
                            eff_res0,
                            false,
                            &mut cur_seq,
                            &mut cur_slot,
                            &mut used_db,
                        )?;
                    } else {
                        launch_mtp_moe_pro(
                            self,
                            eff_x_norm,
                            true,
                            &mut cur_seq,
                            &mut cur_slot,
                            &mut used_db,
                        )?;
                    }
                }
                self.run_linear_mtp(
                    sh_w1_idx,
                    eff_x_norm,
                    self.d_ffn_h.as_u64(),
                    eff_tc_i,
                )?;
                let sh_w2 = &self.mtp_trunk[sh_w2_idx];
                if sh_w2.fmt.is_sk() {
                    let two_s2 = use_two_term_m(&self.opts, sh_w2.fmt, eff_tc);
                    let q8 = self.q8_scratch();
                    self.k
                        .clamped_relu2_fwht_q8(
                            self.d_ffn_h.as_u64(),
                            0,
                            &q8,
                            eff_tc_i,
                            c.moe_expert_hidden_dim,
                            c.squared_relu_clamp_scale,
                            self.mtp_trunk_fwht,
                            two_s2,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp sh_w2 quant: {e}"))?;
                    self.call_linear_sk_preq(
                        sh_w2,
                        &q8,
                        self.d_y_shared.as_u64(),
                        eff_tc_i,
                        two_s2,
                        "mtp sh_w2 preq",
                    )?;
                } else {
                    self.k
                        .clamped_relu2(
                            self.d_ffn_h.as_u64(),
                            self.d_ffn_h.as_u64(),
                            eff_tc * inter,
                            c.squared_relu_clamp_scale,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp clamped_relu2: {e}"))?;
                    self.run_linear_mtp(
                        sh_w2_idx,
                        self.d_ffn_h.as_u64(),
                        self.d_y_shared.as_u64(),
                        eff_tc_i,
                    )?;
                }
            }

            // MTP Routed MoE: 100% GPU when all MTP experts fit in VRAM or PCIe mapped arena!
            let use_ypairs = (latent & 63) == 0;
            let mut mtp_ypairs = 0u64;
            if n_gpu_res > 0 {
                let two_exp = use_two_term_m(&self.opts, exp_fmt, eff_tc);
                let need_fwht = self.mtp_expert_fwht && exp_fmt != WeightFmt::Mxfp4;
                let bufs = self.grouped_moe_bufs(eff_tc, exp_fmt, two_exp);
                mtp_ypairs = bufs.y_pairs;
                let arena_ptr = if self.use_ptr64_moe_arena || self.mtp_use_ptr64 {
                    0
                } else {
                    self._d_expert_arena
                        .as_ref()
                        .map(|a| a.as_u64())
                        .unwrap_or(0)
                };
                self.k
                    .gpu_moe_grouped(
                        exp_fmt,
                        arena_ptr,
                        d_descs_ptr,
                        self.d_topk_idx.as_u64(),
                        self.d_topk_w.as_u64(),
                        self.d_z_rot.as_u64(),
                        &bufs,
                        self.d_z_out_gpu.as_u64(),
                        eff_tc_i,
                        c.moe_num_experts,
                        n_gpu_res as i32,
                        c.moe_topk,
                        c.moe_expert_latent_dim,
                        c.moe_expert_hidden_dim,
                        c.squared_relu_clamp_scale,
                        need_fwht,
                        two_exp,
                        self.eff_use_wmma(eff_tc),
                        w32_layout,
                        false,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp gpu_moe_grouped: {e}"))?;
            } else if !use_ypairs && !has_cpu {
                self.stream
                    .memset_async(&mut self.d_z_out_gpu, 0, eff_tc * latent)
                    .map_err(|e| format!("mtp memset z_out_gpu: {e}"))?;
            }

            let up_w = &self.mtp_trunk[up_proj_idx];
            let two_u = use_two_term_m(&self.opts, up_w.fmt, eff_tc);
            let fuse_norm_q8 = c.moe_expert_latent_rms_norm && up_w.fmt.is_sk() && use_ypairs;
            let cpu_via_db = has_cpu && used_db;
            let mut mtp_moe_normed_q8 = false;

            if (!has_cpu || cpu_via_db) && use_ypairs && (n_gpu_res > 0 || cpu_via_db) {
                let z_ring_dev = if cpu_via_db {
                    self.h_z_out_cpu_ring.dev_ptr()
                        + (cur_slot * self.max_doorbell_tc * latent * 4) as u64
                } else {
                    0
                };
                let done_seq_dev = if cpu_via_db {
                    self.h_cpu_done_seq.dev_ptr()
                } else {
                    0
                };
                let cpu_cnt_ptr = if n_gpu_res > 0 && cpu_via_db {
                    self.d_moe_counts.as_u64() + 7 * 4
                } else {
                    0
                };
                let q8_sc = self.q8_scratch();
                let zero_q8 = SkQ8ActScratch::default();
                self.k
                    .reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                        mtp_ypairs,
                        d_descs_ptr,
                        self.d_topk_idx.as_u64(),
                        self.d_topk_w.as_u64(),
                        c.moe_num_experts,
                        c.moe_topk,
                        if fuse_norm_q8 { 0 } else { self.d_z_out_gpu.as_u64() },
                        z_ring_dev,
                        done_seq_dev,
                        cur_seq,
                        0,
                        0,
                        cpu_cnt_ptr,
                        if fuse_norm_q8 {
                            self.mtp_trunk[routed_norm_idx].ptr()
                        } else {
                            0
                        },
                        0,
                        if fuse_norm_q8 { &q8_sc } else { &zero_q8 },
                        eff_tc_i,
                        c.moe_expert_latent_dim,
                        c.norm_eps,
                        self.mtp_trunk_fwht,
                        two_u,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp reduce_moe_pairs_wait_cpu_rmsnorm_q8: {e}"))?;
                mtp_moe_normed_q8 = fuse_norm_q8;
                if cpu_via_db && !use_ctrl {
                    let p = eff_tc * topk;
                    self.pending_auto_jobs
                        .push((cur_seq, cur_slot, cpu_moe_idx, p, true, false));
                }
            } else if has_cpu {
                let p = eff_tc * topk;
                if used_db {
                    let z_ring_dev = self.h_z_out_cpu_ring.dev_ptr()
                        + (cur_slot * self.max_doorbell_tc * latent * 4) as u64;
                    let cpu_cnt_ptr = if n_gpu_res > 0 {
                        self.d_moe_counts.as_u64() + 7 * 4
                    } else {
                        0
                    };
                    self.k
                        .wait_add_or_write_mapped_cpu_moe_skip(
                            self.d_z_out_gpu.as_u64(),
                            z_ring_dev,
                            self.h_cpu_done_seq.dev_ptr(),
                            cur_seq,
                            (eff_tc * latent) as i32,
                            n_gpu_res == 0,
                            0,
                            0,
                            cpu_cnt_ptr,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp wait_add_or_write_mapped_cpu_moe_skip: {e}"))?;
                    if !use_ctrl {
                        self.pending_auto_jobs
                            .push((cur_seq, cur_slot, cpu_moe_idx, p, true, false));
                    }
                } else {
                    if n_gpu_res > 0 && use_ypairs {
                        let zero_q8 = SkQ8ActScratch::default();
                        self.k
                            .reduce_moe_pairs_wait_cpu_rmsnorm_q8(
                                mtp_ypairs,
                                d_descs_ptr,
                                self.d_topk_idx.as_u64(),
                                self.d_topk_w.as_u64(),
                                c.moe_num_experts,
                                c.moe_topk,
                                self.d_z_out_gpu.as_u64(),
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                &zero_q8,
                                eff_tc_i,
                                c.moe_expert_latent_dim,
                                c.norm_eps,
                                false,
                                false,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp sync reduce_moe_pairs: {e}"))?;
                    }
                    if !self.capturing_graph {
                        let _ = self.stream.query();
                    }
                    self.ev_d2h
                        .synchronize()
                        .map_err(|e| format!("mtp ev_d2h: {e}"))?;
                    self.d2h_in_flight = false;
                    let base_ptr = self.h_moe_d2h_pinned.host_ptr();
                    let h_idx = unsafe { std::slice::from_raw_parts(base_ptr as *const i32, p) };
                    let h_w = unsafe { std::slice::from_raw_parts(base_ptr.add(p) as *const f32, p) };
                    let h_z = unsafe {
                        std::slice::from_raw_parts(base_ptr.add(2 * p) as *const f32, eff_tc * latent)
                    };
                    let out_slice = &mut self.h_z_out_cpu_pinned.as_mut_slice()[..eff_tc * latent];
                    if let Some(pool) = self.cpu_experts.as_ref() {
                        pool.submit_and_wait_slices(cpu_moe_idx, eff_tc, h_z, h_idx, h_w, out_slice);
                    }
                    let h2d_dst = if n_gpu_res == 0 {
                        self.d_z_out_gpu.as_u64()
                    } else {
                        self.d_z_out_cpu.as_u64()
                    };
                    unsafe {
                        check_hip(
                            gpu_kernels::ffi::hipMemcpyAsync(
                                h2d_dst as *mut std::ffi::c_void,
                                self.h_z_out_cpu_pinned.host_ptr() as *const std::ffi::c_void,
                                eff_tc * latent * 4,
                                gpu_kernels::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                                self.stream.raw(),
                            ),
                            "mtp H2D z_out_cpu",
                        )
                        .map_err(|e| format!("mtp H2D: {e}"))?;
                    }
                    if n_gpu_res > 0 {
                        self.k
                            .add_f32(
                                self.d_z_out_gpu.as_u64(),
                                self.d_z_out_cpu.as_u64(),
                                eff_tc * latent,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp add_f32: {e}"))?;
                    }
                }
            }

            let up_w = &self.mtp_trunk[up_proj_idx];
            if c.moe_expert_latent_rms_norm {
                if up_w.fmt.is_sk() {
                    let q8 = self.q8_scratch();
                    if !mtp_moe_normed_q8 {
                        self.k
                            .rmsnorm_q8(
                                self.d_z_out_gpu.as_u64(),
                                self.mtp_trunk[routed_norm_idx].ptr(),
                                0,
                                &q8,
                                eff_tc_i,
                                c.moe_expert_latent_dim,
                                c.norm_eps,
                                self.mtp_trunk_fwht,
                                two_u,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp routed rmsnorm_q8: {e}"))?;
                    }
                    self.call_linear_sk_preq(
                        up_w,
                        &q8,
                        self.d_y_ffn.as_u64(),
                        eff_tc_i,
                        two_u,
                        "mtp up_proj preq",
                    )?;
                } else {
                    self.k
                        .rmsnorm(
                            self.d_z_out_gpu.as_u64(),
                            self.mtp_trunk[routed_norm_idx].ptr(),
                            self.d_z.as_u64(),
                            eff_tc_i,
                            c.moe_expert_latent_dim,
                            c.norm_eps,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp routed rmsnorm: {e}"))?;
                    self.run_linear_mtp(
                        up_proj_idx,
                        self.d_z.as_u64(),
                        self.d_y_ffn.as_u64(),
                        eff_tc_i,
                    )?;
                }
            } else {
                self.run_linear_mtp(
                    up_proj_idx,
                    self.d_z_out_gpu.as_u64(),
                    self.d_y_ffn.as_u64(),
                    eff_tc_i,
                )?;
            }

            self.k
                .add3(
                    eff_res0,
                    d_mtp_res1,
                    self.d_y_ffn.as_u64(),
                    self.d_y_shared.as_u64(),
                    eff_tc * dim,
                    &self.stream,
                )
                .map_err(|e| format!("mtp add3: {e}"))?;
        }

        if !self.capturing_graph {
            self.mtp_cur_pos += tc;
        }

        if let Some(slot_idx) = write_logits_slot {
            let last_x = eff_res0 + ((eff_tc - 1) * dim * 4) as u64;
            let h_mtp_dst = d_h_mtp_last_out.unwrap_or(self.d_x_norm.as_u64());
            let top256_dst = self.d_logits_top256.as_u64() + (slot_idx * 256 * 8) as u64;
            let out_w = &self.trunk[self.t_output];
            let use_shortlist = !self.opts.full_mtp_vocab && out_w.fmt != WeightFmt::Mxfp4;

            if self.output_bitplane {
                let (norm_src, n_out) = if sibling_beams > 0 {
                    (eff_res0, sibling_beams as i32)
                } else {
                    (last_x, 1i32)
                };
                self.k
                    .rmsnorm(
                        norm_src,
                        self.mtp_trunk[self.t_mtp_norm].ptr(),
                        h_mtp_dst,
                        n_out,
                        c.dim,
                        c.norm_eps,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp norm(bp): {e}"))?;
                let x_rot = if self.trunk_fwht {
                    self.k
                        .fwht64_f32(h_mtp_dst, self.d_x_sc.as_u64(), n_out, c.dim, &self.stream)
                        .map_err(|e| format!("mtp fwht64(bp): {e}"))?;
                    self.d_x_sc.as_u64()
                } else {
                    h_mtp_dst
                };
                if d_top3_vals_out != 0 && d_top3_ids_out != 0 {
                    let shortlist_n = self.extra_vocab.shortlist_base_n() as i32;
                    let bp_short = if !self.opts.full_mtp_vocab {
                        shortlist_n
                    } else {
                        0
                    };
                    let (extra_ptr, extra_n) = if !self.opts.full_mtp_vocab && n_extra_vocab > 0 {
                        (self.d_extra_vocab_ids.as_u64(), n_extra_vocab)
                    } else {
                        (0, 0)
                    };
                    self.k
                        .vhead_bitplane_draft_top3(
                            out_w.ptr(),
                            c.vocab_size,
                            c.dim,
                            bp_short,
                            extra_ptr,
                            extra_n,
                            x_rot,
                            n_out,
                            self.opts.full_mtp_vocab,
                            self.d_stage_scratch.as_u64(),
                            d_top3_vals_out,
                            d_top3_ids_out,
                            &self.stream,
                        )
                        .map_err(|e| format!("vhead_bitplane_draft_top3: {e}"))?;
                } else {
                    self.k
                        .linear_s8k_bitplane_full(
                            out_w.ptr(),
                            c.vocab_size,
                            c.dim,
                            x_rot,
                            self.d_logits.as_u64(),
                            1,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp linear_s8k_bitplane_full: {e}"))?;
                    self.k
                        .logits_full_top256(
                            self.d_logits.as_u64(),
                            self.d_logits_stage1.as_u64(),
                            top256_dst,
                            d_best_id_out,
                            d_margin_out,
                            c.vocab_size,
                            1,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp logits_full_top256(bp): {e}"))?;
                }
            } else if use_shortlist {
                let shortlist_n = self.extra_vocab.shortlist_base_n() as i32;
                if out_w.fmt.is_sk() {
                    let two_o = self.opts.hi_precision;
                    let q8 = self.q8_scratch();
                    self.k
                        .rmsnorm_q8(
                            last_x,
                            self.mtp_trunk[self.t_mtp_norm].ptr(),
                            h_mtp_dst,
                            &q8,
                            1,
                            c.dim,
                            c.norm_eps,
                            self.trunk_fwht,
                            two_o,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp norm_q8: {e}"))?;
                    if out_w.w32
                        || (out_w.fmt != WeightFmt::S8K
                            && (d_draft_stop_or_zero != 0 || d_second_id_out != 0)
                            && c.vocab_size >= 8)
                    {
                        self.k
                            .logits_shortlist_top256_w32_top2_gated(
                                out_w.fmt,
                                out_w.ptr(),
                                c.vocab_size,
                                c.dim,
                                shortlist_n,
                                self.d_extra_vocab_ids.as_u64(),
                                n_extra_vocab,
                                h_mtp_dst,
                                &q8,
                                true,
                                two_o,
                                self.d_short_vals.as_u64(),
                                self.d_short_ids.as_u64(),
                                self.d_logits_stage1.as_u64(),
                                top256_dst,
                                d_best_id_out,
                                d_second_id_out,
                                d_margin_out,
                                d_draft_stop_or_zero,
                                draft_margin_thresh,
                                &self.stream,
                            )
                            .map_err(|e| format!("logits_shortlist_top256_w32_top2_gated: {e}"))?;
                    } else {
                        self.k
                            .logits_shortlist_top256(
                                out_w.fmt,
                                out_w.ptr(),
                                c.vocab_size,
                                c.dim,
                                shortlist_n,
                                self.d_extra_vocab_ids.as_u64(),
                                n_extra_vocab,
                                h_mtp_dst,
                                &q8,
                                true,
                                two_o,
                                self.d_short_vals.as_u64(),
                                self.d_short_ids.as_u64(),
                                self.d_logits_stage1.as_u64(),
                                top256_dst,
                                d_best_id_out,
                                d_margin_out,
                                &self.stream,
                            )
                            .map_err(|e| format!("logits_shortlist_top256: {e}"))?;
                    }
                } else {
                    self.k
                        .rmsnorm(
                            last_x,
                            self.mtp_trunk[self.t_mtp_norm].ptr(),
                            h_mtp_dst,
                            1,
                            c.dim,
                            c.norm_eps,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp norm: {e}"))?;
                    let q8 = self.q8_scratch();
                    if out_w.w32
                        || ((d_draft_stop_or_zero != 0 || d_second_id_out != 0) && c.vocab_size >= 8)
                    {
                        self.k
                            .logits_shortlist_top256_w32_top2_gated(
                                out_w.fmt,
                                out_w.ptr(),
                                c.vocab_size,
                                c.dim,
                                shortlist_n,
                                self.d_extra_vocab_ids.as_u64(),
                                n_extra_vocab,
                                h_mtp_dst,
                                &q8,
                                false,
                                false,
                                self.d_short_vals.as_u64(),
                                self.d_short_ids.as_u64(),
                                self.d_logits_stage1.as_u64(),
                                top256_dst,
                                d_best_id_out,
                                d_second_id_out,
                                d_margin_out,
                                d_draft_stop_or_zero,
                                draft_margin_thresh,
                                &self.stream,
                            )
                            .map_err(|e| format!("logits_shortlist_top256_w32_top2_gated(dense): {e}"))?;
                    } else {
                        self.k
                            .logits_shortlist_top256(
                                out_w.fmt,
                                out_w.ptr(),
                                c.vocab_size,
                                c.dim,
                                shortlist_n,
                                self.d_extra_vocab_ids.as_u64(),
                                n_extra_vocab,
                                h_mtp_dst,
                                &q8,
                                false,
                                false,
                                self.d_short_vals.as_u64(),
                                self.d_short_ids.as_u64(),
                                self.d_logits_stage1.as_u64(),
                                top256_dst,
                                d_best_id_out,
                                d_margin_out,
                                &self.stream,
                            )
                            .map_err(|e| format!("logits_shortlist_top256(dense): {e}"))?;
                    }
                }
            } else {
                self.k
                    .rmsnorm(
                        last_x,
                        self.mtp_trunk[self.t_mtp_norm].ptr(),
                        h_mtp_dst,
                        1,
                        c.dim,
                        c.norm_eps,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp full norm: {e}"))?;
                self.run_linear_target(self.t_output, h_mtp_dst, self.d_logits.as_u64(), 1)?;
                self.k
                    .logits_full_top256(
                        self.d_logits.as_u64(),
                        self.d_logits_stage1.as_u64(),
                        top256_dst,
                        d_best_id_out,
                        d_margin_out,
                        c.vocab_size,
                        1,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp logits_full_top256: {e}"))?;
            }
        }
        Ok(())
    }

    fn forward_impl(
        &mut self,
        ids: &[i32],
        all_logits: bool,
        mut top256_out: Option<&mut Vec<LogitCand>>,
        greedy_argmax: bool,
    ) -> Result<(Vec<f32>, u64, u64), String> {
        let t = ids.len();
        if t == 0 {
            return Err("forward called with T <= 0".to_string());
        }
        if self.cur_pos + t > self.opts.max_ctx as usize {
            return Err(format!(
                "Context length exceeded (cur_pos={}, T={}, max_ctx={})",
                self.cur_pos, t, self.opts.max_ctx
            ));
        }
        for &id in ids {
            if id < 0 || id >= self.emb.vocab as i32 {
                return Err(format!(
                    "Token ID out of vocabulary range: {id} (emb_vocab={})",
                    self.emb.vocab
                ));
            }
        }
        if all_logits && !self.opts.alloc_all_logits {
            return Err("forward(all_logits=true) requires --all-logits".to_string());
        }

        let vocab = self.man.c.vocab_size as usize;
        let mut logits_out = if top256_out.is_none() {
            vec![0.0f32; if all_logits { t * vocab } else { vocab }]
        } else {
            Vec::new()
        };

        let mut gpu_hits = 0u64;
        let mut total_routed = 0u64;
        let mut t0 = 0usize;
        while t0 < t {
            let tc = self.max_tc_for_scores(self.cur_pos, t - t0, self.man.c.dsa_topk as usize);
            let is_last = t0 + tc == t;
            if t0 > 0 && self.emb.mapped_dev_ptr == 0 {
                self.ev_emb_h2d
                    .synchronize()
                    .map_err(|e| format!("ev_emb_h2d sync: {e}"))?;
            }
            let top_rows = if top256_out.is_some() && is_last { 1 } else { 0 };
            if all_logits && top256_out.is_none() {
                let dst = &mut logits_out[t0 * vocab..(t0 + tc) * vocab];
                self.forward_target_chunk(
                    &ids[t0..t0 + tc],
                    false,
                    false,
                    true,
                    Some(dst),
                    top_rows,
                    None,
                    &mut gpu_hits,
                    &mut total_routed,
                    None,
                )?;
            } else if top256_out.is_none() && is_last {
                self.forward_target_chunk(
                    &ids[t0..t0 + tc],
                    false,
                    false,
                    false,
                    None,
                    top_rows,
                    Some(&mut logits_out[..vocab]),
                    &mut gpu_hits,
                    &mut total_routed,
                    None,
                )?;
            } else {
                let argmax_only =
                    greedy_argmax && is_last && self.output_bitplane && top_rows > 0;
                self.forward_target_chunk_impl(
                    Some(&ids[t0..t0 + tc]),
                    0,
                    tc,
                    false,
                    false,
                    false,
                    None,
                    top_rows,
                    None,
                    &mut gpu_hits,
                    &mut total_routed,
                    None,
                    0,
                    None,
                    0,
                    argmax_only,
                )?;
            }
            if let Some(ref mut tout) = top256_out {
                if is_last {
                    if greedy_argmax && self.output_bitplane && top_rows > 0 {
                        **tout = vec![self.h_logits_top256_pinned.as_slice()[0]];
                    } else {
                        let k_out = vocab.min(256);
                        **tout = self.h_logits_top256_pinned.as_slice()[..k_out].to_vec();
                    }
                }
            }
            t0 += tc;
        }
        self.st.gpu_expert_hits += gpu_hits;
        self.st.total_routed_experts += total_routed;
        Ok((logits_out, gpu_hits, total_routed))
    }

    fn try_restore_prefix(&mut self, prompt_ids: &[i32], need_mtp: bool) -> Result<usize, String> {
        let can_reuse_live = self.opts.enable_prefix_cache
            && !self.live_tokens.is_empty()
            && self.live_tokens.len() == self.cur_pos
            && prompt_ids.len() > self.live_tokens.len()
            && prompt_ids.starts_with(&self.live_tokens)
            && (!need_mtp
                || (self.live_mtp_valid
                    && self.live_mtp_pos < self.live_tokens.len()
                    && self.live_tokens.len() - self.live_mtp_pos <= MAX_SPEC_BATCH + 1));
        if !can_reuse_live {
            self.reset_state()?;
            return Ok(0);
        }
        let reused = self.live_tokens.len();
        if need_mtp {
            let count = reused - self.live_mtp_pos;
            let d_pend = self.d_mtp_pending_h.as_ref().unwrap().as_u64();
            self.mtp_cur_pos = self.live_mtp_pos;
            if self
                .forward_mtp_chunk_internal(
                    Some(&prompt_ids[self.live_mtp_pos + 1..reused + 1]),
                    0,
                    count,
                    d_pend,
                    None,
                    None,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0.0,
                )
                .is_err()
            {
                self.reset_state()?;
                return Ok(0);
            }
            self.live_mtp_pos = self.mtp_cur_pos;
            self.live_mtp_pending_len = 0;
        } else {
            self.live_mtp_valid = false;
            self.live_mtp_pos = 0;
            self.live_mtp_pending_len = 0;
        }
        Ok(reused)
    }

    fn sync_sfx_tokens(
        &mut self,
        prompt_ids: &[i32],
        extra_tok: Option<i32>,
        reused: usize,
    ) -> Result<(), String> {
        let Some(ref d_sfx) = self.d_sfx else {
            return Ok(());
        };
        let mut start = 0usize;
        if !(self.sfx_in_sync && reused > 0 && reused <= prompt_ids.len()) {
            d_sfx
                .reset(&self.k, &self.stream)
                .map_err(|e| format!("sfx reset: {e}"))?;
            self.sfx_in_sync = false;
        } else {
            start = reused;
        }
        let max_chunk = self.d_prompt_tok_ids.len().max(1);
        let slice = &prompt_ids[start..];
        let mut off = 0usize;
        while off < slice.len() {
            let n = (slice.len() - off).min(max_chunk);
            self.d_prompt_tok_ids
                .copy_from_host(&slice[off..off + n])
                .map_err(|e| format!("H2D sfx prompt chunk: {e}"))?;
            d_sfx
                .ingest_tokens(&self.k, self.d_prompt_tok_ids.as_u64(), 0, n as i32, &self.stream)
                .map_err(|e| format!("sfx ingest prompt chunk: {e}"))?;
            off += n;
            if off < slice.len() || extra_tok.is_some() {
                self.stream
                    .synchronize()
                    .map_err(|e| format!("sfx chunk sync: {e}"))?;
            }
        }
        if let Some(tok) = extra_tok {
            self.d_prompt_tok_ids
                .copy_from_host(&[tok])
                .map_err(|e| format!("H2D sfx extra tok: {e}"))?;
            d_sfx
                .ingest_tokens(&self.k, self.d_prompt_tok_ids.as_u64(), 0, 1, &self.stream)
                .map_err(|e| format!("sfx ingest extra tok: {e}"))?;
        }
        self.sfx_in_sync = true;
        Ok(())
    }

    fn compact_pending_h_async(
        &self,
        dst_pend: u64,
        offs: &[u8],
        pt_len: usize,
    ) -> Result<(), String> {
        let dim = self.man.c.dim as usize;
        if (0..pt_len).all(|i| offs[i] as usize == i) {
            self.dev
                .memcpy_d2d_async(
                    dst_pend,
                    self.d_h_final.as_u64(),
                    pt_len * dim * 4,
                    &self.stream,
                )
                .map_err(|e| format!("compact pending_h contig d2d: {e}"))
        } else {
            for r in 0..pt_len {
                let src_row = offs[r] as usize;
                self.dev
                    .memcpy_d2d_async(
                        dst_pend + (r * dim * 4) as u64,
                        self.d_h_final.as_u64() + (src_row * dim * 4) as u64,
                        dim * 4,
                        &self.stream,
                    )
                    .map_err(|e| format!("compact pending_h gather d2d: {e}"))?;
            }
            Ok(())
        }
    }

    fn has_any_cpu_experts(&self) -> bool {
        let t_exp = self.man.n_experts_per_layer;
        let t_cpu = self.moes.iter().any(|m| {
            m.n_gpu_resident < t_exp
                || (m.d_descs_decode.is_some() && m.n_decode_gpu_resident < t_exp)
        });
        let m_cpu = self.mtp_loaded
            && self
                .mtp_layers
                .iter()
                .any(|ml| ml.n_gpu_resident < self.mtp_man.n_experts_per_layer);
        t_cpu || m_cpu
    }

    #[inline]
    fn tree_beam_width(&self, k_mtp: usize, n_tree: usize) -> usize {
        if !(k_mtp >= 2 && self.output_bitplane && n_tree >= 4) {
            return 1;
        }
        let req = match std::env::var("NEMO_MTP_BEAMS") {
            Ok(v) => v.trim().parse::<usize>().unwrap_or(2).clamp(1, 3),
            Err(_) => 2,
        };
        req.min(self.mtp_tmax).max(1)
    }

    #[inline]
    fn is_beam_depth(beam_w: usize, d: usize) -> bool {
        beam_w >= 2 && (1..=3).contains(&d)
    }

    #[inline]
    fn beam_count_at_depth(&self, beam_w: usize, d: usize) -> usize {
        if beam_w >= 3 || (beam_w == 2 && d >= 2 && self.mtp_tmax >= 3) {
            3
        } else {
            2
        }
    }

    fn ensure_attn_compact_descs(&mut self) -> Result<(), String> {
        if !self.man.c.dsa_fp8_kv_cache || self.attns.is_empty() {
            return Ok(());
        }
        if self.d_attn_compact_descs.is_some()
            && self.attn_compact_desc_epoch == self.target_kv_page_epoch
        {
            return Ok(());
        }
        let kv_dim = (self.man.c.n_kv_heads * self.man.c.head_dim) as i32;
        let idx_k_dim = self.man.c.dsa_head_dim;
        let descs: Vec<AttnCompactLayerDesc> = self
            .attns
            .iter()
            .map(|a| {
                let kvp = a.kv.kv_fp8_ptrs();
                AttnCompactLayerDesc {
                    k_q_pages_addr: kvp.k_q_pages,
                    k_s_pages_addr: kvp.k_s_pages,
                    v_q_pages_addr: kvp.v_q_pages,
                    v_s_pages_addr: kvp.v_s_pages,
                    ik_q_pages_addr: if idx_k_dim > 0 {
                        a.kv.d_ikq_tbl.as_u64()
                    } else {
                        0
                    },
                    ik_s_pages_addr: if idx_k_dim > 0 {
                        a.kv.d_iks_tbl.as_u64()
                    } else {
                        0
                    },
                    kv_dim,
                    idx_k_dim,
                    use_mtp_pos: 0,
                    pad: 0,
                }
            })
            .collect();
        if let Some(ref mut d_buf) = self.d_attn_compact_descs {
            if d_buf.len() == descs.len() {
                d_buf
                    .copy_from_host(&descs)
                    .map_err(|e| format!("H2D d_attn_compact_descs: {e}"))?;
            } else {
                *d_buf = DevBuf::from_slice(&descs)
                    .map_err(|e| format!("d_attn_compact_descs realloc: {e}"))?;
            }
        } else {
            self.d_attn_compact_descs = Some(
                DevBuf::from_slice(&descs)
                    .map_err(|e| format!("d_attn_compact_descs alloc: {e}"))?,
            );
        }
        self.attn_compact_desc_epoch = self.target_kv_page_epoch;
        Ok(())
    }

    fn tree_step_doorbell_counts(
        &self,
        pt_len: usize,
        k_mtp: usize,
        n_tree: usize,
        beam_w: usize,
    ) -> (usize, usize) {
        if !self.opts.use_doorbell {
            return (0, 0);
        }
        let m_exp = self.mtp_man.n_experts_per_layer;
        let single_mtp = self.mtp_layers.len() == 1;
        let mut n_mtp_db = 0usize;
        for d in 0..k_mtp {
            let tc = if d == 0 {
                if single_mtp { 1 } else { pt_len }
            } else if Self::is_beam_depth(beam_w, d) {
                self.beam_count_at_depth(beam_w, d)
            } else {
                1
            };
            if tc <= self.max_doorbell_tc {
                for ml in &self.mtp_layers {
                    if ml.n_gpu_resident < m_exp {
                        n_mtp_db += 1;
                    }
                }
            }
        }
        let mut n_target_db = 0usize;
        if n_tree <= self.max_doorbell_tc {
            for blk in &self.man.blocks {
                if blk.ffn_type == Some('E') {
                    let moe_idx = blk.moe_idx.unwrap();
                    let (_, _, _, _, has_cpu, need_prefill_cpu_mask) =
                        self.target_moe_dispatch_info(moe_idx, n_tree);
                    if has_cpu && !need_prefill_cpu_mask {
                        n_target_db += 1;
                    }
                }
            }
        }
        (n_mtp_db, n_target_db)
    }

    fn arm_tree_step_doorbells(
        &self,
        pt_len: usize,
        k_mtp: usize,
        n_tree: usize,
        beam_w: usize,
    ) {
        let Some(pool) = self.cpu_experts.as_ref() else {
            return;
        };
        if !self.opts.use_doorbell {
            return;
        }
        let m_exp = self.mtp_man.n_experts_per_layer;
        let single_mtp = self.mtp_layers.len() == 1;
        let mut mtp_seq = 1u64;
        for d in 0..k_mtp {
            let tc = if d == 0 {
                if single_mtp { 1 } else { pt_len }
            } else if Self::is_beam_depth(beam_w, d) {
                self.beam_count_at_depth(beam_w, d)
            } else {
                1
            };
            if tc <= self.max_doorbell_tc {
                for (l, ml) in self.mtp_layers.iter().enumerate() {
                    if ml.n_gpu_resident < m_exp {
                        pool.arm_autonomous_layer(self.man.n_moe_layers + l, tc, mtp_seq);
                        mtp_seq += 1;
                    }
                }
            }
        }
        if n_tree <= self.max_doorbell_tc {
            let mut target_idx = 0u64;
            for blk in &self.man.blocks {
                if blk.ffn_type == Some('E') {
                    let moe_idx = blk.moe_idx.unwrap();
                    let (_, _, _, _, has_cpu, need_prefill_cpu_mask) =
                        self.target_moe_dispatch_info(moe_idx, n_tree);
                    if has_cpu && !need_prefill_cpu_mask {
                        pool.arm_autonomous_layer(
                            moe_idx,
                            n_tree,
                            TARGET_GRAPH_SEQ_OFFSET + target_idx,
                        );
                        target_idx += 1;
                    }
                }
            }
        }
    }

    fn finish_tree_step_doorbells(
        &mut self,
        gpu_hits_acc: &mut u64,
        total_routed_acc: &mut u64,
        n_tree: usize,
        count_hits: bool,
    ) {
        if let Some(pool) = self.cpu_experts.as_ref() {
            pool.wait_autonomous_done(0);
        }
        if count_hits {
            let topk = self.man.c.moe_topk.max(1) as usize;
            let p = n_tree * topk;
            let mut target_idx = 0u64;
            for blk in &self.man.blocks {
                if blk.ffn_type == Some('E') {
                    let moe_idx = blk.moe_idx.unwrap();
                    let (use_dec, active_n_gpu, _, _, has_cpu, need_prefill_cpu_mask) =
                        self.target_moe_dispatch_info(moe_idx, n_tree);
                    *total_routed_acc += p as u64;
                    if has_cpu
                        && self.opts.use_doorbell
                        && n_tree <= self.max_doorbell_tc
                        && !need_prefill_cpu_mask
                    {
                        let seq = TARGET_GRAPH_SEQ_OFFSET + target_idx;
                        target_idx += 1;
                        let slot = (seq as usize) & (self.doorbell_slots - 1);
                        if self.record_routing || active_n_gpu > 0 {
                            let m = &self.moes[moe_idx];
                            let pkt_base = slot * self.doorbell_slot_words;
                            let h_idx = unsafe {
                                std::slice::from_raw_parts(
                                    self.h_doorbell_payload.host_ptr().add(pkt_base) as *const i32,
                                    p,
                                )
                            };
                            let descs = if use_dec && !m.h_descs_decode.is_empty() {
                                &m.h_descs_decode
                            } else {
                                &m.h_descs
                            };
                            *gpu_hits_acc += count_moe_hits_raw(
                                self.record_routing,
                                &mut self.routing_counts,
                                moe_idx,
                                h_idx,
                                descs,
                            );
                        }
                    } else if active_n_gpu > 0 {
                        *gpu_hits_acc += p as u64;
                    }
                }
            }
        }
        self.reset_doorbell_counters();
    }

    fn emit_mtp_draft_and_tree_step(
        &mut self,
        pt_len: usize,
        k_mtp: usize,
        n_tree: usize,
        extra_vocab_n: i32,
        mtp_s_bucket: usize,
        beam_w: usize,
    ) -> Result<(), String> {
        let mut mtp_db_seq = 1u64;
        let dim_i = self.man.c.dim;
        let d_pend = self.d_mtp_pending_h.as_ref().unwrap().as_u64();
        let d_last_h = self.d_mtp_last_h.as_ref().unwrap().as_u64();
        self.forward_mtp_chunk_ctrl(
            None,
            self.d_accepted_toks.as_u64(),
            pt_len,
            d_pend,
            Some(d_last_h),
            Some(0),
            extra_vocab_n,
            0,
            0,
            0,
            0,
            0.0,
            self.d_mtp_ctrls.as_u64(),
            Some(mtp_s_bucket),
            self.d_mtp_top3_vals.as_u64(),
            self.d_mtp_top3_ids.as_u64(),
            Some(&mut mtp_db_seq),
            0,
        )?;
        let ctrl_stride = std::mem::size_of::<DevStepCtrl>();
        for d in 1..k_mtp {
            let ctrl_d_addr = self.d_mtp_ctrls.as_u64() + (d * ctrl_stride) as u64;
            let top3_vals_d = self.d_mtp_top3_vals.as_u64() + (d * 3 * 4) as u64;
            let top3_ids_d = self.d_mtp_top3_ids.as_u64() + (d * 3 * 4) as u64;
            if Self::is_beam_depth(beam_w, d) {
                let prev_ids = self.d_mtp_top3_ids.as_u64() + ((d - 1) * 3 * 4) as u64;
                let fc_dst = self.d_fork0_cont.as_u64() + ((d - 1) * 3 * 4) as u64;
                let n_b = self.beam_count_at_depth(beam_w, d);
                if n_b >= 3 {
                    if beam_w >= 3 {
                        self.k
                            .mtp_pack_3beam(
                                prev_ids,
                                d_last_h,
                                self.d_mtp_3beam_toks.as_u64(),
                                self.d_mtp_3beam_h_in.as_u64(),
                                dim_i,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp_pack_3beam: {e}"))?;
                    } else {
                        let prev_fc = self.d_fork0_cont.as_u64() + ((d - 2) * 3 * 4) as u64;
                        self.k
                            .mtp_pack_3beam_chain(
                                prev_ids,
                                prev_fc,
                                d_last_h,
                                self.d_mtp_3beam_toks.as_u64(),
                                self.d_mtp_3beam_h_in.as_u64(),
                                dim_i,
                                &self.stream,
                            )
                            .map_err(|e| format!("mtp_pack_3beam_chain: {e}"))?;
                    }
                    self.forward_mtp_chunk_ctrl(
                        None,
                        self.d_mtp_3beam_toks.as_u64(),
                        3,
                        self.d_mtp_3beam_h_in.as_u64(),
                        Some(d_last_h),
                        Some(d),
                        extra_vocab_n,
                        0,
                        0,
                        0,
                        0,
                        0.0,
                        ctrl_d_addr,
                        Some(mtp_s_bucket),
                        self.d_mtp_3beam_top3_vals.as_u64(),
                        self.d_mtp_3beam_top3_ids.as_u64(),
                        Some(&mut mtp_db_seq),
                        3,
                    )?;
                    self.k
                        .mtp_unpack_3beam(
                            self.d_mtp_3beam_top3_ids.as_u64(),
                            self.d_mtp_3beam_top3_vals.as_u64(),
                            top3_ids_d,
                            top3_vals_d,
                            fc_dst,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp_unpack_3beam: {e}"))?;
                } else {
                    self.k
                        .mtp_pack_2beam_d1(
                            prev_ids,
                            d_last_h,
                            self.d_mtp_3beam_toks.as_u64(),
                            self.d_mtp_3beam_h_in.as_u64(),
                            dim_i,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp_pack_2beam_d1: {e}"))?;
                    self.forward_mtp_chunk_ctrl(
                        None,
                        self.d_mtp_3beam_toks.as_u64(),
                        2,
                        self.d_mtp_3beam_h_in.as_u64(),
                        Some(d_last_h),
                        Some(d),
                        extra_vocab_n,
                        0,
                        0,
                        0,
                        0,
                        0.0,
                        ctrl_d_addr,
                        Some(mtp_s_bucket),
                        self.d_mtp_3beam_top3_vals.as_u64(),
                        self.d_mtp_3beam_top3_ids.as_u64(),
                        Some(&mut mtp_db_seq),
                        2,
                    )?;
                    self.k
                        .mtp_unpack_2beam_d1(
                            self.d_mtp_3beam_top3_ids.as_u64(),
                            self.d_mtp_3beam_top3_vals.as_u64(),
                            top3_ids_d,
                            top3_vals_d,
                            fc_dst,
                            &self.stream,
                        )
                        .map_err(|e| format!("mtp_unpack_2beam_d1: {e}"))?;
                }
                if self.prof.enabled {
                    self.prof.add_launches(2);
                }
            } else {
                let tok_d_addr = self.d_mtp_top3_ids.as_u64() + ((d - 1) * 3 * 4) as u64;
                self.forward_mtp_chunk_ctrl(
                    None,
                    tok_d_addr,
                    1,
                    d_last_h,
                    Some(d_last_h),
                    Some(d),
                    extra_vocab_n,
                    0,
                    0,
                    0,
                    0,
                    0.0,
                    ctrl_d_addr,
                    Some(mtp_s_bucket),
                    top3_vals_d,
                    top3_ids_d,
                    Some(&mut mtp_db_seq),
                    0,
                )?;
            }
        }
        let (sfx_toks, sfx_len, sfx_ord) = if let Some(ref d_sfx) = self.d_sfx {
            self.prof.add_launches(1);
            d_sfx
                .query(&self.k, (n_tree - 1).min(15) as i32, 0, 0, 0, &self.stream)
                .map_err(|e| format!("sfx.query: {e}"))?;
            (d_sfx.out_toks_ptr(), d_sfx.out_len_ptr(), d_sfx.out_order_ptr())
        } else {
            (0, 0, 0)
        };
        let d_fork0 = if beam_w >= 2 {
            self.d_fork0_cont.as_u64()
        } else {
            0
        };
        self.prof.add_launches(1);
        self.k
            .build_hybrid_tree(
                n_tree as i32,
                0,
                self.d_mtp_top3_ids.as_u64(),
                self.d_mtp_top3_vals.as_u64(),
                k_mtp as i32,
                sfx_toks,
                sfx_len,
                sfx_ord,
                d_fork0,
                self.d_verify_tok_ids.as_u64(),
                self.d_ctrl.as_u64(),
                &self.stream,
            )
            .map_err(|e| format!("build_hybrid_tree: {e}"))?;
        if self.prof.enabled {
            self.prof.add_launches((k_mtp * 14) as u64);
        }
        Ok(())
    }

    fn emit_target_verify_tree_step(
        &mut self,
        n_tree: usize,
        target_s_bucket: usize,
        gpu_hits_acc: &mut u64,
        total_routed_acc: &mut u64,
    ) -> Result<(), String> {
        if let (Some(ref d_gdp), Some(ref d_snap)) = (&self.d_gdp_state, &self.d_gdp_snap) {
            if self.gdp_state_floats > 0 {
                self.dev
                    .memcpy_d2d_async(
                        d_snap.as_u64(),
                        d_gdp.as_u64(),
                        self.gdp_state_floats * 4,
                        &self.stream,
                    )
                    .map_err(|e| format!("GDP snap D2D(ctrl): {e}"))?;
            }
        }
        self.forward_target_chunk_impl(
            None,
            self.d_verify_tok_ids.as_u64(),
            n_tree,
            true,
            true,
            false,
            None,
            n_tree,
            None,
            gpu_hits_acc,
            total_routed_acc,
            None,
            self.d_ctrl.as_u64(),
            Some(target_s_bucket),
            self.d_target_argmax.as_u64(),
            true,
        )?;
        let kv_dim = (self.man.c.n_kv_heads * self.man.c.head_dim) as i32;
        let fp8_kv = self.man.c.dsa_fp8_kv_cache;
        let idx_k_dim = self.man.c.dsa_head_dim;
        let kv_launches = if fp8_kv && self.d_attn_compact_descs.is_some() {
            1u64
        } else {
            self.attns.len() as u64
        };
        let gdp_launches = if self.d_gdp_replay_descs.is_some() {
            2u64
        } else {
            self.gdps.len() as u64
        };
        self.prof.add_launches(1 + kv_launches + gdp_launches);
        self.k
            .tree_accept(
                self.d_verify_tok_ids.as_u64(),
                self.d_target_argmax.as_u64(),
                n_tree as i32,
                self.d_ctrl.as_u64(),
                self.h_step_out.dev_ptr(),
                self.d_accepted_toks.as_u64(),
                &self.stream,
            )
            .map_err(|e| format!("tree_accept: {e}"))?;
        if fp8_kv {
            if let Some(ref d_cdescs) = self.d_attn_compact_descs {
                self.k
                    .compact_paged_kv_all_layers_fp8_ctrl(
                        d_cdescs.as_u64(),
                        self.attns.len() as i32,
                        kv_dim.max(idx_k_dim),
                        0,
                        0,
                        0,
                        0,
                        self.d_ctrl.as_u64(),
                        &self.stream,
                    )
                    .map_err(|e| format!("compact_paged_kv_all_layers_fp8_ctrl: {e}"))?;
            } else {
                for a_layer in &self.attns {
                    let kvp = a_layer.kv.kv_fp8_ptrs();
                    self.k
                        .compact_paged_kv_rows_ctrl(
                            Some(&kvp),
                            a_layer.kv.d_ikq_tbl.as_u64(),
                            a_layer.kv.d_iks_tbl.as_u64(),
                            None,
                            0,
                            0,
                            0,
                            0,
                            0,
                            kv_dim,
                            idx_k_dim,
                            self.d_ctrl.as_u64(),
                            false,
                            &self.stream,
                        )
                        .map_err(|e| format!("compact_paged_kv_rows_ctrl(fp8): {e}"))?;
                }
            }
        } else {
            for a_layer in &self.attns {
                let kvp = a_layer.kv.kv_f32_ptrs();
                self.k
                    .compact_paged_kv_rows_ctrl(
                        None,
                        0,
                        0,
                        Some(&kvp),
                        a_layer.kv.d_ikq_tbl.as_u64(),
                        0,
                        0,
                        0,
                        0,
                        kv_dim,
                        idx_k_dim,
                        self.d_ctrl.as_u64(),
                        false,
                        &self.stream,
                    )
                    .map_err(|e| format!("compact_paged_kv_rows_ctrl(f32): {e}"))?;
            }
        }
        self.replay_gdp_from_proj_cache_ctrl()?;
        if let Some(ref d_sfx) = self.d_sfx {
            self.prof.add_launches(1);
            let d_keep_ptr = self.d_ctrl.as_u64()
                + (core::mem::offset_of!(gpu_kernels::DevStepCtrl, n_keep) as u64);
            d_sfx
                .ingest_tokens(
                    &self.k,
                    self.d_accepted_toks.as_u64(),
                    d_keep_ptr,
                    n_tree as i32,
                    &self.stream,
                )
                .map_err(|e| format!("sfx ingest_tokens(ctrl): {e}"))?;
        }
        unsafe {
            check_hip(
                gpu_kernels::ffi::hipMemcpyAsync(
                    self.h_ctrl_out_pinned.host_mut_ptr() as *mut std::ffi::c_void,
                    self.d_ctrl.as_u64() as *const std::ffi::c_void,
                    std::mem::size_of::<DevStepCtrl>(),
                    gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                    self.stream.raw(),
                ),
                "D2H h_ctrl_out_pinned",
            )
            .map_err(|e| format!("D2H h_ctrl_out_pinned: {e}"))?;
        }
        Ok(())
    }
}

#[inline]
fn hidden_dim_from_c(c: &strata_core::NemoCfg) -> usize {
    c.hidden_dim as usize
}

impl EngineApi for NemoEngine {
    fn stats(&self) -> &EngineStats {
        &self.st
    }

    fn max_ctx(&self) -> i32 {
        self.opts.max_ctx
    }

    fn cur_pos(&self) -> i32 {
        self.cur_pos as i32
    }

    fn reset_state(&mut self) -> Result<(), String> {
        if !self.pending_auto_jobs.is_empty() || self.d2h_in_flight {
            if let Some(pool) = &self.cpu_experts {
                pool.disarm_autonomous();
            }
            self.pending_auto_jobs.clear();
            self.d2h_in_flight = false;
            let _ = self.d2h_stream.synchronize();
        } else if self.cur_pos > 0 {
            if let Some(pool) = &self.cpu_experts {
                pool.disarm_autonomous();
            }
        }
        self.cur_pos = 0;
        self.mtp_cur_pos = 0;
        self.live_tokens.clear();
        self.ngram_ctx.clear();
        self.cpu_sfx.reset();
        self.live_mtp_valid = false;
        self.live_mtp_pos = 0;
        self.live_mtp_pending_len = 0;
        self.sfx_in_sync = false;
        self.reset_doorbell_counters();
        if let Some(ref d_sfx) = self.d_sfx {
            d_sfx
                .reset(&self.k, &self.stream)
                .map_err(|e| format!("reset d_sfx: {e}"))?;
        }
        if self.gdp_state_dirty {
            if let Some(ref mut d_gdp) = self.d_gdp_state {
                if self.gdp_state_floats > 0 {
                    d_gdp
                        .zero_async(&self.stream)
                        .map_err(|e| format!("zero d_gdp_state: {e}"))?;
                }
            }
            self.gdp_state_dirty = false;
        }
        Ok(())
    }

    fn forward(&mut self, ids: &[i32], all_logits: bool) -> Result<Vec<f32>, String> {
        self.ensure_hip_thread_pinned();
        self.live_tokens.clear();
        self.live_mtp_valid = false;
        self.live_mtp_pos = 0;
        self.live_mtp_pending_len = 0;
        let (logits, _, _) = self.forward_impl(ids, all_logits, None, false)?;
        Ok(logits)
    }

    fn generate(
        &mut self,
        prompt_ids: &[i32],
        max_new_tokens: i32,
        sp: &SampleParams,
        eos_id: i32,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<(Vec<i32>, GenStats), String> {
        self.ensure_hip_thread_pinned();
        let mut generated_out = Vec::new();
        let mut gstats = GenStats::default();
        if prompt_ids.is_empty() {
            return Err("Empty prompt".to_string());
        }
        if max_new_tokens <= 0 {
            return Ok((generated_out, gstats));
        }

        let t_prompt = prompt_ids.len();
        if t_prompt > self.opts.max_ctx as usize {
            return Err("Prompt exceeds max_ctx".to_string());
        }
        for &id in prompt_ids {
            if id < 0 || id >= self.emb.vocab as i32 {
                return Err(format!("Token ID out of vocabulary range: {id}"));
            }
        }

        self.reset_extra_vocab_device()?;
        self.extra_vocab.observe_tokens(prompt_ids);
        self.prof.reset_run();

        let active_mtp_depth = if self.mtp_loaded && self.opts.enable_mtp {
            self.st.mtp_depth.max(0) as usize
        } else {
            0
        };
        let use_spec = active_mtp_depth > 0 && max_new_tokens > 1;
        let vocab = self.man.c.vocab_size as usize;
        let k_out = vocab.min(256);
        let dim = self.man.c.dim as usize;
        let mut top256 = Vec::<LogitCand>::with_capacity(k_out);

        if !use_spec {
            self.prof.in_decode = false;
            let t0 = Instant::now();
            let reused = if self.opts.enable_prefix_cache {
                self.try_restore_prefix(prompt_ids, false)?
            } else {
                self.reset_state()?;
                0
            };
            self.ngram_ctx.clear();
            self.ngram_ctx.extend_from_slice(prompt_ids);
            let (_, hits, routed) = self.forward_impl(
                &prompt_ids[reused..],
                false,
                Some(&mut top256),
                sp.temperature <= 0.0,
            )?;
            gstats.gpu_expert_hits += hits;
            gstats.total_routed_experts += routed;
            if self.opts.enable_prefix_cache {
                self.live_tokens.extend_from_slice(&prompt_ids[reused..]);
                self.live_mtp_valid = false;
            }
            gstats.prompt_tokens = t_prompt as i32;
            gstats.cached_tokens = reused as i32;
            gstats.prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.prof.prefill.tokens = t_prompt - reused;
            self.prof.prefill.wall_ms = gstats.prefill_ms;

            self.prof.in_decode = true;
            let mut rng = if sp.seed != 0 { sp.seed } else { 42 };
            let td0 = Instant::now();
            for step in 0..max_new_tokens {
                let next_id = sample_top256(&top256, sp, &mut rng);
                if next_id == eos_id {
                    break;
                }
                generated_out.push(next_id);
                gstats.generated_tokens += 1;
                if !on_token(next_id) {
                    break;
                }
                if step + 1 >= max_new_tokens || self.cur_pos + 1 > self.opts.max_ctx as usize {
                    break;
                }
                let (_, h2, r2) = self.forward_impl(
                    &[next_id],
                    false,
                    Some(&mut top256),
                    sp.temperature <= 0.0,
                )?;
                self.prof.decode.chunks_or_steps += 1;
                self.prof.decode.tokens += 1;
                gstats.gpu_expert_hits += h2;
                gstats.total_routed_experts += r2;
                if self.opts.enable_prefix_cache {
                    self.live_tokens.push(next_id);
                }
            }
            gstats.decode_ms = td0.elapsed().as_secs_f64() * 1000.0;
            self.prof.decode.wall_ms = gstats.decode_ms;
            self.prof.print_report(1.0);
            return Ok((generated_out, gstats));
        }

        // ---- Lossless Device-Chained Zero-Sync MTP Speculative Decoding Path ----
        self.prof.in_decode = false;
        let t0 = Instant::now();
        let reused = if self.opts.enable_prefix_cache {
            self.try_restore_prefix(prompt_ids, true)?
        } else {
            self.reset_state()?;
            0
        };
        self.ngram_ctx.clear();
        self.ngram_ctx.extend_from_slice(prompt_ids);
        let mut prefill_hits = 0u64;
        let mut prefill_routed = 0u64;

        let mut p0 = reused;
        while p0 < t_prompt {
            let max_dsa_topk = self
                .man
                .c
                .dsa_topk
                .max(self.mtp_man.c.mtp_dsa_topk) as usize;
            let tc = self.max_tc_for_scores(self.cur_pos, t_prompt - p0, max_dsa_topk);
            let is_last = p0 + tc == t_prompt;
            if p0 > reused && self.emb.mapped_dev_ptr == 0 {
                self.ev_emb_h2d
                    .synchronize()
                    .map_err(|e| format!("ev_emb_h2d sync: {e}"))?;
            }
            if is_last && sp.temperature <= 0.0 && self.output_bitplane {
                self.forward_target_chunk_impl(
                    Some(&prompt_ids[p0..p0 + tc]),
                    0,
                    tc,
                    false,
                    true,
                    false,
                    None,
                    1,
                    None,
                    &mut prefill_hits,
                    &mut prefill_routed,
                    None,
                    0,
                    None,
                    0,
                    true,
                )?;
            } else {
                self.forward_target_chunk(
                    &prompt_ids[p0..p0 + tc],
                    false,
                    true,
                    false,
                    None,
                    if is_last { 1 } else { 0 },
                    None,
                    &mut prefill_hits,
                    &mut prefill_routed,
                    None,
                )?;
            }
            if self.opts.enable_prefix_cache {
                self.live_tokens.extend_from_slice(&prompt_ids[p0..p0 + tc]);
            }
            if is_last {
                top256 = self.h_logits_top256_pinned.as_slice()[..k_out].to_vec();
            }
            let mtp_tc = if is_last { tc - 1 } else { tc };
            if mtp_tc > 0 {
                let pe_mtp = self.prof.begin(ProfStage::MtpDraft, &self.stream);
                let d_hf = self.d_h_final.as_u64();
                let mut m0 = 0usize;
                while m0 < mtp_tc {
                    let sub_tc = (mtp_tc - m0).min(self.mtp_tmax);
                    self.forward_mtp_chunk_internal(
                        Some(&prompt_ids[p0 + 1 + m0..p0 + 1 + m0 + sub_tc]),
                        0,
                        sub_tc,
                        d_hf + (m0 * dim * 4) as u64,
                        None,
                        None,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0.0,
                    )?;
                    m0 += sub_tc;
                }
                self.prof.end(pe_mtp, &self.stream);
                if self.prof.enabled {
                    self.prof.flush_with_stream(&self.stream);
                }
            }
            if is_last {
                let d_pend = self.d_mtp_pending_h.as_ref().unwrap().as_u64();
                self.dev
                    .memcpy_d2d_async(
                        d_pend,
                        self.d_h_final.as_u64() + ((tc - 1) * dim * 4) as u64,
                        dim * 4,
                        &self.stream,
                    )
                    .map_err(|e| format!("mtp pending_h d2d: {e}"))?;
                self.live_mtp_pos = self.mtp_cur_pos;
                self.live_mtp_pending_len = 1;
                self.live_mtp_valid = true;
            }
            p0 += tc;
        }
        self.st.gpu_expert_hits += prefill_hits;
        self.st.total_routed_experts += prefill_routed;
        gstats.gpu_expert_hits += prefill_hits;
        gstats.total_routed_experts += prefill_routed;
        gstats.prompt_tokens = t_prompt as i32;
        gstats.cached_tokens = reused as i32;
        gstats.prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.prof.prefill.tokens = t_prompt - reused;
        self.prof.prefill.wall_ms = gstats.prefill_ms;

        self.prof.in_decode = true;
        let mut rng = if sp.seed != 0 { sp.seed } else { 42 };
        let td0 = Instant::now();

        let mut next_tok = sample_top256(&top256, sp, &mut rng);
        if next_tok == eos_id {
            self.drain_pending_auto_jobs(&mut gstats.gpu_expert_hits)?;
            gstats.decode_ms = td0.elapsed().as_secs_f64() * 1000.0;
            self.prof.decode.wall_ms = gstats.decode_ms;
            self.prof.print_report(1.0);
            return Ok((generated_out, gstats));
        }
        generated_out.push(next_tok);
        self.ngram_ctx.push(next_tok);
        gstats.generated_tokens += 1;
        self.extra_vocab.observe_tokens(&[next_tok]);
        if !on_token(next_tok) {
            self.drain_pending_auto_jobs(&mut gstats.gpu_expert_hits)?;
            gstats.decode_ms = td0.elapsed().as_secs_f64() * 1000.0;
            self.prof.decode.wall_ms = gstats.decode_ms;
            self.prof.print_report(1.0);
            return Ok((generated_out, gstats));
        }

        self.stream
            .synchronize()
            .map_err(|e| format!("prefill post-sync: {e}"))?;
        self.drain_pending_auto_jobs(&mut gstats.gpu_expert_hits)?;
        if let Some(pool) = self.cpu_experts.as_ref() {
            pool.wait_autonomous_done(0);
        }
        self.reset_doorbell_counters();
        self.cpu_sfx.sync(&self.ngram_ctx);
        if self.output_bitplane
            && self.d_sfx.is_some()
            && self.opts.enable_mtp_tree
            && (!self.opts.full_mtp_vocab || self.opts.mtp_tree_explicit)
            && sp.temperature <= 0.0
        {
            self.sync_sfx_tokens(prompt_ids, Some(next_tok), reused)?;
            self.d_accepted_toks
                .copy_from_host_at(0, &[next_tok])
                .map_err(|e| format!("H2D d_accepted_toks[0]: {e}"))?;
        } else {
            self.sfx_in_sync = false;
        }

        let mut pending_toks = vec![next_tok];
        let mut pending_mtp_pos = t_prompt - 1;
        let mut d_pend_compacted = true;
        let mut prev_compact_offs = [0u8; MAX_SPEC_BATCH];
        let cfg_tree_nodes = (self.opts.tree_nodes as usize).clamp(4, MAX_SPEC_BATCH);
        let min_tree_need = if self.opts.tree_nodes_explicit {
            cfg_tree_nodes
        } else {
            4
        };
        let has_any_cpu = self.has_any_cpu_experts();
        let mut dyn_depth = if self.opts.mtp_depth > 0 {
            DynamicDepthCtrl::pinned(active_mtp_depth)
        } else {
            DynamicDepthCtrl::new(active_mtp_depth)
        };
        let mut drafts = [0i32; MAX_MTP_DEPTH];
        let mut draft_margins = [0.0f32; MAX_MTP_DEPTH];
        let mut draft_dists: [TruncatedDist; MAX_MTP_DEPTH] = Default::default();
        let mut pt_buf = [0i32; MAX_SPEC_BATCH];
        let mut a_toks: Vec<i32> = Vec::with_capacity(MAX_MTP_DEPTH);
        let mut b_toks: Vec<i32> = Vec::with_capacity(MAX_MTP_DEPTH);
        const TREE_HIGH_MARGIN: f32 = 0.8;
        const TREE_LOW_MARGIN: f32 = 0.4;

        while gstats.generated_tokens < max_new_tokens {
            let ctx_rem = (self.opts.max_ctx as usize).saturating_sub(self.cur_pos);
            if ctx_rem == 0 {
                break;
            }
            if !d_pend_compacted {
                let d_pend = self.d_mtp_pending_h.as_ref().unwrap().as_u64();
                self.compact_pending_h_async(d_pend, &prev_compact_offs, pending_toks.len())?;
                d_pend_compacted = true;
            }
            let gen_rem = (max_new_tokens - gstats.generated_tokens) as usize;
            let k_max = dyn_depth.cur_depth.min(gen_rem - 1).min(ctx_rem - 1);

            if k_max == 0 {
                let d_pend = self.d_mtp_pending_h.as_ref().unwrap().as_u64();
                let mut h2 = 0u64;
                let mut r2 = 0u64;
                self.forward_target_chunk_impl(
                    Some(&[next_tok]),
                    0,
                    1,
                    false,
                    self.opts.enable_prefix_cache,
                    false,
                    None,
                    1,
                    None,
                    &mut h2,
                    &mut r2,
                    None,
                    0,
                    None,
                    0,
                    sp.temperature <= 0.0 && self.output_bitplane,
                )?;
                self.st.gpu_expert_hits += h2;
                self.st.total_routed_experts += r2;
                top256 = self.h_logits_top256_pinned.as_slice()[..k_out].to_vec();
                self.prof.decode.chunks_or_steps += 1;
                self.prof.decode.tokens += 1;
                gstats.gpu_expert_hits += h2;
                gstats.total_routed_experts += r2;
                if self.opts.enable_prefix_cache {
                    self.live_tokens.push(next_tok);
                    let pt_len = pending_toks.len();
                    if self.live_mtp_valid && pt_len <= MAX_SPEC_BATCH {
                        self.dev
                            .memcpy_d2d_async(
                                d_pend + (pt_len * dim * 4) as u64,
                                self.d_h_final.as_u64(),
                                dim * 4,
                                &self.stream,
                            )
                            .map_err(|e| format!("k_max=0 tail pending_h d2d: {e}"))?;
                        self.live_mtp_pos = pending_mtp_pos;
                        self.live_mtp_pending_len = pt_len + 1;
                    } else {
                        self.live_mtp_valid = false;
                    }
                }
                let last_tok = sample_top256(&top256, sp, &mut rng);
                if last_tok != eos_id {
                    generated_out.push(last_tok);
                    gstats.generated_tokens += 1;
                    let _ = on_token(last_tok);
                }
                self.sfx_in_sync = false;
                break;
            }

            let n_extra = self.sync_extra_vocab_ids()?;
            let d_pend = self.d_mtp_pending_h.as_ref().unwrap().as_u64();
            let d_last_h = self.d_mtp_last_h.as_ref().unwrap().as_u64();
            self.mtp_cur_pos = pending_mtp_pos;

            let mut actual_drafts = 0usize;
            a_toks.clear();
            b_toks.clear();
            let pt_len = pending_toks.len();
            pt_buf[..pt_len].copy_from_slice(&pending_toks);
            let out_w_ref = &self.trunk[self.t_output];
            let can_top2_shortlist = !self.opts.full_mtp_vocab
                && out_w_ref.fmt != WeightFmt::Mxfp4
                && (out_w_ref.w32 || out_w_ref.fmt != WeightFmt::S8K);
            let can_tree_target = self.man.c.gdp_qk_head_dim <= 256
                && self.man.c.head_dim <= 256
                && (self.man.c.gdp_n_v_heads == 0 || self.d_gdp_proj_cache.is_some());
            let verify_start_pos = self.cur_pos;

            let use_gpu_hybrid_tree = self.output_bitplane
                && self.d_sfx.is_some()
                && self.opts.enable_mtp_tree
                && (!self.opts.full_mtp_vocab || self.opts.mtp_tree_explicit)
                && sp.temperature <= 0.0
                && gen_rem >= 2
                && ctx_rem >= min_tree_need
                && k_max >= 1
                && self.emb.mapped_dev_ptr != 0
                && can_tree_target;

            if use_gpu_hybrid_tree {
                let (want_tree, gear_k_mtp) = if self.opts.tree_nodes_explicit {
                    (cfg_tree_nodes, dyn_depth.cur_depth)
                } else {
                    let (sfx_ctx, sfx_avail) = self.cpu_sfx.query(&self.ngram_ctx);
                    let strong = sfx_ctx >= 6 && sfx_avail >= 3;
                    if strong {
                        if sfx_ctx >= 6 && sfx_avail >= 9 && ctx_rem >= 16 {
                            (16, 2)
                        } else if ctx_rem >= 12 {
                            (12, 3)
                        } else if ctx_rem >= 8 {
                            (8, 3)
                        } else if ctx_rem >= 6 {
                            (6, 3)
                        } else {
                            (4, 3)
                        }
                    } else {
                        let (def_n, def_k) = self.default_tree_gear();
                        if ctx_rem >= def_n {
                            (def_n, def_k.min(gen_rem.saturating_sub(1)).max(1))
                        } else if ctx_rem >= 8 {
                            (8, 3)
                        } else if ctx_rem >= 6 {
                            (6, 3)
                        } else {
                            (4, def_k.min(3).min(gen_rem.saturating_sub(1)).max(1))
                        }
                    }
                };
                let eff_n_tree = want_tree;
                let k_mtp = (if self.opts.mtp_depth > 0 {
                    active_mtp_depth
                } else {
                    gear_k_mtp
                })
                .min(eff_n_tree - 1)
                .min(gen_rem - 1)
                .min(ctx_rem - 1)
                .max(1);
                let beam_w = self.tree_beam_width(k_mtp, eff_n_tree);
                let extra_beam_slots = if beam_w >= 3 && k_mtp >= 2 {
                    2
                } else if beam_w == 2 && k_mtp >= 3 && self.mtp_tmax >= 3 {
                    2
                } else if beam_w == 2 && k_mtp >= 2 {
                    1
                } else {
                    0
                };
                let mtp_end_pos = pending_mtp_pos + pt_len + k_mtp - 1 + extra_beam_slots;
                let target_end_pos = verify_start_pos + eff_n_tree;
                self.ensure_mtp_pages(mtp_end_pos)?;
                self.ensure_target_pages(target_end_pos)?;
                self.ensure_attn_compact_descs()?;
                let mtp_s_bucket =
                    Self::graph_s_bucket(mtp_end_pos, self.opts.max_ctx as usize);
                let target_s_bucket =
                    Self::graph_s_bucket(target_end_pos, self.opts.max_ctx as usize);
                let extra_bucket = if self.opts.full_mtp_vocab || n_extra == 0 {
                    0
                } else if n_extra <= 512 {
                    512
                } else {
                    MAX_EXTRA_VOCAB_IDS as i32
                };

                for d in 0..k_mtp {
                    let mut mc = DevStepCtrl::default();
                    mc.target_pos = verify_start_pos as i32;
                    mc.mtp_pos = if d == 0 {
                        pending_mtp_pos as i32
                    } else {
                        (pending_mtp_pos + pt_len + d - 1) as i32
                    };
                    if Self::is_beam_depth(beam_w, d) {
                        let n_b = self.beam_count_at_depth(beam_w, d);
                        for b in 0..n_b {
                            mc.tree_anc_mask[b] = 1u16 << b;
                        }
                    }
                    self.h_mtp_ctrls_pinned.as_mut_slice()[d] = mc;
                }
                let mut mc_tail = DevStepCtrl::default();
                mc_tail.target_pos = verify_start_pos as i32;
                mc_tail.mtp_pos = (pending_mtp_pos + pt_len - 1) as i32;
                self.h_mtp_ctrls_pinned.as_mut_slice()[MAX_MTP_DEPTH] = mc_tail;
                let mut ctrl_in = DevStepCtrl::default();
                ctrl_in.target_pos = verify_start_pos as i32;
                ctrl_in.mtp_pos = pending_mtp_pos as i32;
                ctrl_in.db_base_seq = TARGET_GRAPH_SEQ_OFFSET;
                ctrl_in.db_ring_mask = (self.doorbell_slots - 1) as u32;
                ctrl_in.db_slot_floats = self.doorbell_slot_words as u32;
                ctrl_in.n_keep = pt_len as i32;
                ctrl_in.next_root_tok = next_tok;
                ctrl_in.tree_parents = [-1i8; 16];
                self.h_ctrl_in_pinned.as_mut_slice()[0] = ctrl_in;
                self.h_ctrl_out_pinned.as_mut_slice()[0].n_keep = 0;

                unsafe {
                    check_hip(
                        gpu_kernels::ffi::hipMemcpyAsync(
                            self.d_mtp_ctrls.as_u64() as *mut std::ffi::c_void,
                            self.h_mtp_ctrls_pinned.host_ptr() as *const std::ffi::c_void,
                            (MAX_MTP_DEPTH + 1) * std::mem::size_of::<DevStepCtrl>(),
                            gpu_kernels::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            self.stream.raw(),
                        ),
                        "H2D d_mtp_ctrls",
                    )
                    .map_err(|e| format!("H2D d_mtp_ctrls: {e}"))?;
                    check_hip(
                        gpu_kernels::ffi::hipMemcpyAsync(
                            self.d_ctrl.as_u64() as *mut std::ffi::c_void,
                            self.h_ctrl_in_pinned.host_ptr() as *const std::ffi::c_void,
                            std::mem::size_of::<DevStepCtrl>(),
                            gpu_kernels::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            self.stream.raw(),
                        ),
                        "H2D d_ctrl",
                    )
                    .map_err(|e| format!("H2D d_ctrl: {e}"))?;
                }

                let (n_mtp_db, n_target_db) =
                    self.tree_step_doorbell_counts(pt_len, k_mtp, eff_n_tree, beam_w);
                let can_db_graph = n_mtp_db < TARGET_GRAPH_SEQ_OFFSET as usize
                    && (TARGET_GRAPH_SEQ_OFFSET as usize + n_target_db) <= self.doorbell_slots
                    && (!has_any_cpu
                        || (self.opts.use_doorbell
                            && eff_n_tree.max(pt_len) <= self.max_doorbell_tc));
                let bypass_graph = self.prof.enabled || self.record_routing || !can_db_graph;

                let mtp_key = MtpGraphKey {
                    pt_len,
                    k_mtp,
                    n_tree: eff_n_tree,
                    mtp_page_epoch: self.mtp_kv_page_epoch,
                    mtp_s_bucket,
                    dense_window: mtp_s_bucket <= self.mtp_man.c.mtp_dsa_topk as usize,
                    full_mtp_vocab: self.opts.full_mtp_vocab,
                    extra_bucket,
                };
                let target_key = TargetGraphKey {
                    n_tree: eff_n_tree,
                    target_page_epoch: self.target_kv_page_epoch,
                    target_s_bucket,
                    dense_window: target_s_bucket <= self.man.c.dsa_topk as usize,
                };

                if !bypass_graph {
                    if !self.mtp_graphs.contains_key(&mtp_key) {
                        self.mtp_cur_pos = pending_mtp_pos;
                        self.stream
                            .begin_capture_relaxed()
                            .map_err(|e| format!("begin_capture_relaxed(mtp): {e}"))?;
                        self.capturing_graph = true;
                        let cap_res = self.emit_mtp_draft_and_tree_step(
                            pt_len,
                            k_mtp,
                            eff_n_tree,
                            extra_bucket,
                            mtp_s_bucket,
                            beam_w,
                        );
                        self.capturing_graph = false;
                        cap_res?;
                        let gexec = self
                            .stream
                            .end_capture_instantiate()
                            .map_err(|e| format!("end_capture_instantiate(mtp): {e}"))?;
                        self.mtp_graphs.insert(mtp_key, gexec);
                    }
                    if !self.target_graphs.contains_key(&target_key) {
                        self.cur_pos = verify_start_pos;
                        self.stream
                            .begin_capture_relaxed()
                            .map_err(|e| format!("begin_capture_relaxed(target): {e}"))?;
                        self.capturing_graph = true;
                        let mut dummy_hits = 0u64;
                        let mut dummy_routed = 0u64;
                        let cap_res = self.emit_target_verify_tree_step(
                            eff_n_tree,
                            target_s_bucket,
                            &mut dummy_hits,
                            &mut dummy_routed,
                        );
                        self.capturing_graph = false;
                        cap_res?;
                        let gexec = self
                            .stream
                            .end_capture_instantiate()
                            .map_err(|e| format!("end_capture_instantiate(target): {e}"))?;
                        self.target_graphs.insert(target_key, gexec);
                    }
                }

                let mut step_hits = 0u64;
                let mut step_routed = 0u64;
                self.arm_tree_step_doorbells(pt_len, k_mtp, eff_n_tree, beam_w);

                if bypass_graph {
                    self.mtp_cur_pos = pending_mtp_pos;
                    let pe_mtp = self.prof.begin(ProfStage::MtpDraft, &self.stream);
                    self.emit_mtp_draft_and_tree_step(
                        pt_len,
                        k_mtp,
                        eff_n_tree,
                        extra_bucket,
                        mtp_s_bucket,
                        beam_w,
                    )?;
                    self.prof.end(pe_mtp, &self.stream);
                    self.cur_pos = verify_start_pos;
                    let mut eager_hits = 0u64;
                    let mut eager_routed = 0u64;
                    self.emit_target_verify_tree_step(
                        eff_n_tree,
                        target_s_bucket,
                        &mut eager_hits,
                        &mut eager_routed,
                    )?;
                    if has_any_cpu && !self.opts.use_doorbell {
                        step_hits = eager_hits;
                        step_routed = eager_routed;
                    }
                } else {
                    self.mtp_graphs[&mtp_key]
                        .launch(&self.stream)
                        .map_err(|e| format!("mtp_graph.launch: {e}"))?;
                    self.target_graphs[&target_key]
                        .launch(&self.stream)
                        .map_err(|e| format!("target_graph.launch: {e}"))?;
                }

                self.stream
                    .synchronize()
                    .map_err(|e| format!("tree step sync: {e}"))?;
                let count_via_doorbell = !bypass_graph || self.opts.use_doorbell || !has_any_cpu;
                self.finish_tree_step_doorbells(
                    &mut step_hits,
                    &mut step_routed,
                    eff_n_tree,
                    count_via_doorbell,
                );
                if self.record_routing {
                    self.routed_tokens_profiled += eff_n_tree as u64;
                }
                if self.prof.enabled {
                    self.prof.flush_synced();
                }
                if self.d_gdp_state.is_some() {
                    self.gdp_state_dirty = true;
                }

                let ctrl_out = self.h_ctrl_out_pinned.as_slice()[0];
                let n_keep = (ctrl_out.n_keep as usize).clamp(1, eff_n_tree);
                let step_toks = self.h_step_out.as_slice()[..n_keep].to_vec();
                let a = n_keep - 1;

                self.st.gpu_expert_hits += step_hits;
                self.st.total_routed_experts += step_routed;
                gstats.gpu_expert_hits += step_hits;
                gstats.total_routed_experts += step_routed;
                gstats.mtp_steps += 1;
                gstats.mtp_drafted += k_mtp as i32;

                let mut stop_now = false;
                let mut emitted_cnt = 0usize;
                let mut eos_hit = false;
                for &tok in &step_toks {
                    if tok == eos_id {
                        eos_hit = true;
                        stop_now = true;
                        break;
                    }
                    generated_out.push(tok);
                    self.ngram_ctx.push(tok);
                    gstats.generated_tokens += 1;
                    self.extra_vocab.observe_tokens(&[tok]);
                    emitted_cnt += 1;
                    if !on_token(tok) || gstats.generated_tokens >= max_new_tokens {
                        stop_now = true;
                        break;
                    }
                }
                self.cpu_sfx.observe_tail(&self.ngram_ctx);
                let acc_emitted = a.min(emitted_cnt);
                gstats.mtp_accepted += acc_emitted as i32;
                self.prof.decode.chunks_or_steps += 1;
                self.prof.decode.tokens += emitted_cnt.max(1);
                dyn_depth.update(k_mtp, a, if a >= k_mtp { 1.0 } else { 0.0 });

                self.cur_pos = verify_start_pos + n_keep;
                self.mtp_cur_pos = mtp_end_pos;
                prev_compact_offs[..n_keep].copy_from_slice(&ctrl_out.compact_offs[..n_keep]);
                d_pend_compacted = false;

                if stop_now {
                    self.sfx_in_sync = false;
                    if self.opts.enable_prefix_cache {
                        if !eos_hit && emitted_cnt == n_keep {
                            self.live_tokens.truncate(verify_start_pos);
                            self.live_tokens.push(next_tok);
                            self.live_tokens.extend_from_slice(&step_toks[..n_keep - 1]);
                            let d_pend = self.d_mtp_pending_h.as_ref().unwrap().as_u64();
                            self.compact_pending_h_async(d_pend, &prev_compact_offs, n_keep)?;
                            self.live_mtp_pos = verify_start_pos;
                            self.live_mtp_pending_len = n_keep;
                            self.live_mtp_valid = true;
                        } else {
                            self.live_mtp_valid = false;
                        }
                    }
                    break;
                }

                if self.opts.enable_prefix_cache {
                    self.live_tokens.truncate(verify_start_pos);
                    self.live_tokens.push(next_tok);
                    self.live_tokens.extend_from_slice(&step_toks[..n_keep - 1]);
                    self.live_mtp_pos = verify_start_pos;
                    self.live_mtp_pending_len = n_keep;
                    self.live_mtp_valid = true;
                }
                pending_mtp_pos = verify_start_pos;
                pending_toks.clear();
                pending_toks.extend_from_slice(&step_toks);
                next_tok = ctrl_out.next_root_tok;
                continue;
            }

            let use_hybrid_tree = !self.output_bitplane
                && self.opts.enable_mtp_tree
                && sp.temperature <= 0.0
                && k_max >= 2
                && (self.opts.mtp_depth <= 0 || active_mtp_depth <= 3)
                && self.emb.mapped_dev_ptr != 0
                && can_tree_target
                && can_top2_shortlist;

            let mut step_hits = 0u64;
            let mut step_routed = 0u64;
            let mut synced_single_submit = false;
            let tc_verify;
            let drafted_cnt;
            let tree_spec: VerifyTreeSpec;

            if !use_hybrid_tree && self.output_bitplane && sp.temperature <= 0.0 && self.emb.mapped_dev_ptr != 0 {
                // Single-submit zero-sync GPU-chained speculation (bit-plane top3 draft + bit-plane argmax target verify in 1 sync!)
                let t_mtp_enq = if self.prof.enabled { Some(Instant::now()) } else { None };
                let pe_mtp = self.prof.begin(ProfStage::MtpDraft, &self.stream);
                self.h_verify_tok0_pinned.as_mut_slice()[0] = next_tok;
                unsafe {
                    check_hip(
                        gpu_kernels::ffi::hipMemcpyAsync(
                            self.d_verify_tok_ids.as_u64() as *mut std::ffi::c_void,
                            self.h_verify_tok0_pinned.host_ptr() as *const std::ffi::c_void,
                            4,
                            gpu_kernels::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            self.stream.raw(),
                        ),
                        "H2D verify_tok_ids[0]",
                    )
                    .map_err(|e| format!("H2D verify_tok_ids[0]: {e}"))?;
                }
                self.forward_mtp_chunk_ctrl(
                    Some(&pt_buf[..pt_len]),
                    0,
                    pt_len,
                    d_pend,
                    Some(d_last_h),
                    Some(0),
                    n_extra,
                    0,
                    0,
                    0,
                    0,
                    0.0,
                    0,
                    None,
                    self.d_mtp_top3_vals.as_u64(),
                    self.d_mtp_top3_ids.as_u64(),
                    None,
                    0,
                )?;
                self.dev
                    .memcpy_d2d_async(
                        self.d_verify_tok_ids.as_u64() + 4,
                        self.d_mtp_top3_ids.as_u64(),
                        4,
                        &self.stream,
                    )
                    .map_err(|e| format!("copy draft0 top1: {e}"))?;
                for d in 1..k_max {
                    self.forward_mtp_chunk_ctrl(
                        None,
                        self.d_verify_tok_ids.as_u64() + (d * 4) as u64,
                        1,
                        d_last_h,
                        Some(d_last_h),
                        Some(d),
                        n_extra,
                        0,
                        0,
                        0,
                        0,
                        0.0,
                        0,
                        None,
                        self.d_mtp_top3_vals.as_u64() + (d * 3 * 4) as u64,
                        self.d_mtp_top3_ids.as_u64() + (d * 3 * 4) as u64,
                        None,
                        0,
                    )?;
                    self.dev
                        .memcpy_d2d_async(
                            self.d_verify_tok_ids.as_u64() + ((1 + d) * 4) as u64,
                            self.d_mtp_top3_ids.as_u64() + (d * 3 * 4) as u64,
                            4,
                            &self.stream,
                        )
                        .map_err(|e| format!("copy draft top1: {e}"))?;
                }
                unsafe {
                    check_hip(
                        gpu_kernels::ffi::hipMemcpyAsync(
                            self.h_draft_ids_pinned.host_mut_ptr() as *mut std::ffi::c_void,
                            (self.d_verify_tok_ids.as_u64() + 4) as *const std::ffi::c_void,
                            k_max * 4,
                            gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                            self.stream.raw(),
                        ),
                        "D2H verify draft_ids(bp)",
                    )
                    .map_err(|e| format!("D2H verify draft_ids(bp): {e}"))?;
                }
                self.prof.end(pe_mtp, &self.stream);
                if let Some(t) = t_mtp_enq {
                    self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                }
                if self.prof.enabled {
                    self.prof.add_launches((k_max * 14) as u64);
                }
                if let (Some(ref d_gdp), Some(ref d_snap)) = (&self.d_gdp_state, &self.d_gdp_snap) {
                    if self.gdp_state_floats > 0 {
                        self.dev
                            .memcpy_d2d_async(
                                d_snap.as_u64(),
                                d_gdp.as_u64(),
                                self.gdp_state_floats * 4,
                                &self.stream,
                            )
                            .map_err(|e| format!("GDP snap D2D(bp): {e}"))?;
                    }
                }
                tc_verify = 1 + k_max;
                drafted_cnt = k_max;
                self.forward_target_chunk_impl(
                    None,
                    self.d_verify_tok_ids.as_u64(),
                    tc_verify,
                    true,
                    true,
                    false,
                    None,
                    tc_verify,
                    None,
                    &mut step_hits,
                    &mut step_routed,
                    None,
                    0,
                    None,
                    0,
                    true,
                )?;
                let mut top3_vals_host = [0.0f32; MAX_MTP_DEPTH * 3];
                self.d_mtp_top3_vals
                    .copy_to_host(&mut top3_vals_host[..k_max * 3])
                    .map_err(|e| format!("D2H top3_vals(bp): {e}"))?;
                for d in 0..k_max {
                    let did = self.h_draft_ids_pinned.as_slice()[d];
                    drafts[d] = did;
                    let v0 = top3_vals_host[d * 3];
                    let v1 = top3_vals_host[d * 3 + 1];
                    draft_margins[d] = if self.h_draft_ids_pinned.as_slice().len() > d {
                        v0 - v1
                    } else {
                        1.0
                    };
                    a_toks.push(did);
                }
                actual_drafts = k_max;
                tree_spec = build_verify_tree_spec(next_tok, &a_toks, &b_toks);
                synced_single_submit = true;
            } else if !use_hybrid_tree && sp.temperature <= 0.0 && self.emb.mapped_dev_ptr != 0 {
                // Single-submit zero-sync GPU-chained speculation (MTP d=0..k_max + Target verify in 1 sync!)
                let t_mtp_enq = if self.prof.enabled { Some(Instant::now()) } else { None };
                let pe_mtp = self.prof.begin(ProfStage::MtpDraft, &self.stream);
                self.h_verify_tok0_pinned.as_mut_slice()[0] = next_tok;
                unsafe {
                    check_hip(
                        gpu_kernels::ffi::hipMemcpyAsync(
                            self.d_verify_tok_ids.as_u64() as *mut std::ffi::c_void,
                            self.h_verify_tok0_pinned.host_ptr() as *const std::ffi::c_void,
                            4,
                            gpu_kernels::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            self.stream.raw(),
                        ),
                        "H2D verify_tok_ids[0]",
                    )
                    .map_err(|e| format!("H2D verify_tok_ids[0]: {e}"))?;
                }
                self.forward_mtp_chunk_internal(
                    Some(&pt_buf[..pt_len]),
                    0,
                    pt_len,
                    d_pend,
                    Some(d_last_h),
                    Some(0),
                    n_extra,
                    self.d_verify_tok_ids.as_u64() + 4,
                    0,
                    self.d_draft_margins.as_u64(),
                    0,
                    DEFAULT_MTP_MARGIN_THRESH,
                )?;
                for d in 1..k_max {
                    self.forward_mtp_chunk_internal(
                        None,
                        self.d_verify_tok_ids.as_u64() + (d * 4) as u64,
                        1,
                        d_last_h,
                        Some(d_last_h),
                        Some(d),
                        n_extra,
                        self.d_verify_tok_ids.as_u64() + ((1 + d) * 4) as u64,
                        0,
                        self.d_draft_margins.as_u64() + (d * 4) as u64,
                        0,
                        DEFAULT_MTP_MARGIN_THRESH,
                    )?;
                }
                unsafe {
                    check_hip(
                        gpu_kernels::ffi::hipMemcpyAsync(
                            self.h_draft_ids_pinned.host_mut_ptr() as *mut std::ffi::c_void,
                            (self.d_verify_tok_ids.as_u64() + 4) as *const std::ffi::c_void,
                            k_max * 4,
                            gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                            self.stream.raw(),
                        ),
                        "D2H verify draft_ids",
                    )
                    .map_err(|e| format!("D2H verify draft_ids: {e}"))?;
                    check_hip(
                        gpu_kernels::ffi::hipMemcpyAsync(
                            self.h_draft_margins_pinned.host_mut_ptr() as *mut std::ffi::c_void,
                            self.d_draft_margins.as_u64() as *const std::ffi::c_void,
                            k_max * 4,
                            gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                            self.stream.raw(),
                        ),
                        "D2H verify draft_margins",
                    )
                    .map_err(|e| format!("D2H verify draft_margins: {e}"))?;
                }
                self.prof.end(pe_mtp, &self.stream);
                if let Some(t) = t_mtp_enq {
                    self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                }
                if self.prof.enabled {
                    self.prof.add_launches((k_max * 14) as u64);
                }
                if let (Some(ref d_gdp), Some(ref d_snap)) = (&self.d_gdp_state, &self.d_gdp_snap) {
                    if self.gdp_state_floats > 0 {
                        self.dev
                            .memcpy_d2d_async(
                                d_snap.as_u64(),
                                d_gdp.as_u64(),
                                self.gdp_state_floats * 4,
                                &self.stream,
                            )
                            .map_err(|e| format!("GDP snap D2D: {e}"))?;
                    }
                }
                tc_verify = 1 + k_max;
                drafted_cnt = k_max;
                self.forward_target_chunk_impl(
                    None,
                    self.d_verify_tok_ids.as_u64(),
                    tc_verify,
                    true,
                    true,
                    false,
                    None,
                    tc_verify,
                    None,
                    &mut step_hits,
                    &mut step_routed,
                    None,
                    0,
                    None,
                    0,
                    false,
                )?;
                for d in 0..k_max {
                    let did = self.h_draft_ids_pinned.as_slice()[d];
                    drafts[d] = did;
                    draft_margins[d] = self.h_draft_margins_pinned.as_slice()[d];
                    a_toks.push(did);
                }
                actual_drafts = k_max;
                tree_spec = build_verify_tree_spec(next_tok, &a_toks, &b_toks);
                synced_single_submit = true;
            } else if sp.temperature <= 0.0 && self.emb.mapped_dev_ptr != 0 {
                // Hybrid tree zero-sync draft chain (synced before Branch B / verify assembly)
                let t_mtp_enq = if self.prof.enabled { Some(Instant::now()) } else { None };
                let pe_mtp = self.prof.begin(ProfStage::MtpDraft, &self.stream);
                let use_dev_gate = self.opts.mtp_depth <= 0 && k_max > 1;
                let draft_stop_ptr = if use_dev_gate {
                    self.d_draft_stop
                        .zero_async(&self.stream)
                        .map_err(|e| format!("zero d_draft_stop: {e}"))?;
                    self.d_draft_stop.as_u64()
                } else {
                    0
                };
                self.forward_mtp_chunk_internal(
                    Some(&pt_buf[..pt_len]),
                    0,
                    pt_len,
                    d_pend,
                    Some(d_last_h),
                    Some(0),
                    n_extra,
                    self.d_draft_ids.as_u64(),
                    if use_hybrid_tree {
                        self.d_draft_second_ids.as_u64()
                    } else {
                        0
                    },
                    self.d_draft_margins.as_u64(),
                    0,
                    DEFAULT_MTP_MARGIN_THRESH,
                )?;
                let mtp_after_d0_pos = self.mtp_cur_pos;
                for d in 1..k_max {
                    let h_in = if use_hybrid_tree {
                        d_last_h + ((d - 1) * dim * 4) as u64
                    } else {
                        d_last_h
                    };
                    let h_out = if use_hybrid_tree {
                        d_last_h + (d * dim * 4) as u64
                    } else {
                        d_last_h
                    };
                    self.forward_mtp_chunk_internal(
                        None,
                        self.d_draft_ids.as_u64() + ((d - 1) * 4) as u64,
                        1,
                        h_in,
                        Some(h_out),
                        Some(d),
                        n_extra,
                        self.d_draft_ids.as_u64() + (d * 4) as u64,
                        0,
                        self.d_draft_margins.as_u64() + (d * 4) as u64,
                        draft_stop_ptr,
                        DEFAULT_MTP_MARGIN_THRESH,
                    )?;
                }
                // Single D2H + sync for the entire chained draft sequence
                unsafe {
                    check_hip(
                        gpu_kernels::ffi::hipMemcpyAsync(
                            self.h_draft_ids_pinned.host_mut_ptr() as *mut std::ffi::c_void,
                            self.d_draft_ids.as_u64() as *const std::ffi::c_void,
                            k_max * 4,
                            gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                            self.stream.raw(),
                        ),
                        "D2H draft_ids",
                    )
                    .map_err(|e| format!("D2H draft_ids: {e}"))?;
                    check_hip(
                        gpu_kernels::ffi::hipMemcpyAsync(
                            self.h_draft_margins_pinned.host_mut_ptr() as *mut std::ffi::c_void,
                            self.d_draft_margins.as_u64() as *const std::ffi::c_void,
                            k_max * 4,
                            gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                            self.stream.raw(),
                        ),
                        "D2H draft_margins",
                    )
                    .map_err(|e| format!("D2H draft_margins: {e}"))?;
                    if use_hybrid_tree {
                        check_hip(
                            gpu_kernels::ffi::hipMemcpyAsync(
                                self.h_draft_second_ids_pinned.host_mut_ptr() as *mut std::ffi::c_void,
                                self.d_draft_second_ids.as_u64() as *const std::ffi::c_void,
                                4,
                                gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                                self.stream.raw(),
                            ),
                            "D2H draft_second_ids[0]",
                        )
                        .map_err(|e| format!("D2H draft_second_ids[0]: {e}"))?;
                    }
                }
                self.prof.end(pe_mtp, &self.stream);
                if let Some(t) = t_mtp_enq {
                    self.prof.add_host_enqueue_ms(t.elapsed().as_secs_f64() * 1000.0);
                }
                self.stream
                    .synchronize()
                    .map_err(|e| format!("sync draft chain: {e}"))?;
                self.drain_pending_auto_jobs(&mut step_hits)?;
                if self.prof.enabled {
                    self.prof.add_launches((k_max * 14) as u64);
                    self.prof.flush_synced();
                }
                for d in 0..k_max {
                    let did = self.h_draft_ids_pinned.as_slice()[d];
                    if did < 0 {
                        break;
                    }
                    drafts[d] = did;
                    draft_margins[d] = self.h_draft_margins_pinned.as_slice()[d];
                    a_toks.push(did);
                    actual_drafts += 1;
                    if drafts[d] == eos_id {
                        break;
                    }
                    if self.opts.mtp_depth <= 0
                        && d + 1 < k_max
                        && d >= 1
                        && draft_margins[d] < DEFAULT_MTP_MARGIN_THRESH
                    {
                        break;
                    }
                }
                if actual_drafts == 0 {
                    drafts[0] = eos_id;
                    a_toks.push(eos_id);
                    actual_drafts = 1;
                }
                if use_hybrid_tree && a_toks[0] != eos_id {
                    let b1 = self.h_draft_second_ids_pinned.as_slice()[0];
                    let margin0 = draft_margins[0];
                    if b1 >= 0 && b1 != a_toks[0] && b1 != eos_id && margin0 < TREE_HIGH_MARGIN {
                        let rem_b = MAX_SPEC_BATCH
                            .min(gen_rem)
                            .min(ctx_rem)
                            .saturating_sub(1 + a_toks.len());
                        let max_b = rem_b.min(k_max);
                        if max_b >= 1 {
                            if let Some((b2, b3)) = match_context_ngram_branch(&self.ngram_ctx, b1) {
                                b_toks.push(b1);
                                if max_b >= 2 && b2 >= 0 {
                                    b_toks.push(b2);
                                    if max_b >= 3 && b2 != eos_id && b3 >= 0 {
                                        b_toks.push(b3);
                                    }
                                }
                            } else if margin0 < TREE_LOW_MARGIN {
                                b_toks.push(b1);
                                if max_b >= 2 {
                                    self.mtp_cur_pos = mtp_after_d0_pos;
                                    let pe_b = self.prof.begin(ProfStage::MtpDraft, &self.stream);
                                    self.forward_mtp_chunk_internal(
                                        Some(&[b1]),
                                        0,
                                        1,
                                        d_last_h,
                                        Some(d_last_h + (dim * 4) as u64),
                                        Some(0),
                                        n_extra,
                                        self.d_draft_second_ids.as_u64() + 4,
                                        0,
                                        0,
                                        0,
                                        0.0,
                                    )?;
                                    if max_b >= 3 {
                                        self.forward_mtp_chunk_internal(
                                            None,
                                            self.d_draft_second_ids.as_u64() + 4,
                                            1,
                                            d_last_h + (dim * 4) as u64,
                                            Some(d_last_h + (2 * dim * 4) as u64),
                                            Some(0),
                                            n_extra,
                                            self.d_draft_second_ids.as_u64() + 8,
                                            0,
                                            0,
                                            0,
                                            0.0,
                                        )?;
                                    }
                                    unsafe {
                                        check_hip(
                                            gpu_kernels::ffi::hipMemcpyAsync(
                                                self.h_draft_second_ids_pinned
                                                    .host_mut_ptr()
                                                    .add(1)
                                                    as *mut std::ffi::c_void,
                                                (self.d_draft_second_ids.as_u64() + 4)
                                                    as *const std::ffi::c_void,
                                                (max_b - 1) * 4,
                                                gpu_kernels::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                                                self.stream.raw(),
                                            ),
                                            "D2H branch_b draft_ids",
                                        )
                                        .map_err(|e| format!("D2H branch_b draft_ids: {e}"))?;
                                    }
                                    self.prof.end(pe_b, &self.stream);
                                    self.stream
                                        .synchronize()
                                        .map_err(|e| format!("sync branch_b: {e}"))?;
                                    self.drain_pending_auto_jobs(&mut step_hits)?;
                                    if self.prof.enabled {
                                        self.prof.add_launches(((max_b - 1) * 14) as u64);
                                        self.prof.flush_synced();
                                    }
                                    for j in 1..max_b {
                                        let bj = self.h_draft_second_ids_pinned.as_slice()[j];
                                        if bj < 0 {
                                            break;
                                        }
                                        b_toks.push(bj);
                                        if bj == eos_id {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                tree_spec = build_verify_tree_spec(next_tok, &a_toks, &b_toks);
                tc_verify = tree_spec.ids.len();
                drafted_cnt = tc_verify - 1;
            } else {
                // Stochastic (temp > 0) or non-mapped fallback: draft with exact host RNG sampling
                let pe_mtp = self.prof.begin(ProfStage::MtpDraft, &self.stream);
                self.forward_mtp_chunk_internal(
                    Some(&pt_buf[..pt_len]),
                    0,
                    pt_len,
                    d_pend,
                    Some(d_last_h),
                    Some(0),
                    n_extra,
                    0,
                    0,
                    0,
                    0,
                    0.0,
                )?;
                self.stream
                    .memcpy_d2h_async(
                        &mut self.h_logits_top256_pinned.as_mut_slice()[..k_out],
                        &self.d_logits_top256,
                    )
                    .map_err(|e| format!("D2H mtp d0: {e}"))?;
                self.prof.end(pe_mtp, &self.stream);
                self.stream
                    .synchronize()
                    .map_err(|e| format!("sync mtp d0: {e}"))?;
                self.drain_pending_auto_jobs(&mut step_hits)?;
                if self.prof.enabled {
                    self.prof.add_launches(14);
                    self.prof.flush_synced();
                }
                let cands0 = &self.h_logits_top256_pinned.as_slice()[..k_out];
                draft_margins[0] = DynamicDepthCtrl::margin_of(cands0);
                if sp.temperature <= 0.0 {
                    drafts[0] = cands0[0].idx;
                } else {
                    draft_dists[0] = build_truncated_dist(cands0, sp);
                    drafts[0] = draft_dists[0].sample(&mut rng);
                }
                a_toks.push(drafts[0]);
                actual_drafts = 1;

                for d in 1..k_max {
                    if drafts[d - 1] == eos_id
                        || (self.opts.mtp_depth <= 0
                            && d >= 2
                            && draft_margins[d - 1] < DEFAULT_MTP_MARGIN_THRESH)
                    {
                        break;
                    }
                    let prev_d = [drafts[d - 1]];
                    let pe_mtp_d = self.prof.begin(ProfStage::MtpDraft, &self.stream);
                    self.forward_mtp_chunk_internal(
                        Some(&prev_d),
                        0,
                        1,
                        d_last_h,
                        Some(d_last_h),
                        Some(0),
                        n_extra,
                        0,
                        0,
                        0,
                        0,
                        0.0,
                    )?;
                    self.stream
                        .memcpy_d2h_async(
                            &mut self.h_logits_top256_pinned.as_mut_slice()[..k_out],
                            &self.d_logits_top256,
                        )
                        .map_err(|e| format!("D2H mtp d>0: {e}"))?;
                    self.prof.end(pe_mtp_d, &self.stream);
                    self.stream
                        .synchronize()
                        .map_err(|e| format!("sync mtp d>0: {e}"))?;
                    self.drain_pending_auto_jobs(&mut step_hits)?;
                    if self.prof.enabled {
                        self.prof.add_launches(14);
                        self.prof.flush_synced();
                    }
                    let cands_d = &self.h_logits_top256_pinned.as_slice()[..k_out];
                    draft_margins[d] = DynamicDepthCtrl::margin_of(cands_d);
                    if sp.temperature <= 0.0 {
                        drafts[d] = cands_d[0].idx;
                    } else {
                        draft_dists[d] = build_truncated_dist(cands_d, sp);
                        drafts[d] = draft_dists[d].sample(&mut rng);
                    }
                    a_toks.push(drafts[d]);
                    actual_drafts += 1;
                }
                tree_spec = build_verify_tree_spec(next_tok, &a_toks, &b_toks);
                tc_verify = tree_spec.ids.len();
                drafted_cnt = tc_verify - 1;
            }

            // 2. Single Target batch verification pass (already queued+synced above in single-submit mode)
            if !synced_single_submit {
                if self.emb.mapped_dev_ptr == 0 {
                    self.ev_emb_h2d
                        .synchronize()
                        .map_err(|e| format!("ev_emb_h2d verify: {e}"))?;
                }
                if let (Some(ref d_gdp), Some(ref d_snap)) = (&self.d_gdp_state, &self.d_gdp_snap) {
                    if self.gdp_state_floats > 0 {
                        self.dev
                            .memcpy_d2d_async(
                                d_snap.as_u64(),
                                d_gdp.as_u64(),
                                self.gdp_state_floats * 4,
                                &self.stream,
                            )
                            .map_err(|e| format!("GDP snap D2D: {e}"))?;
                    }
                }
                self.forward_target_chunk_impl(
                    Some(&tree_spec.ids),
                    0,
                    tc_verify,
                    true,
                    true,
                    false,
                    None,
                    tc_verify,
                    None,
                    &mut step_hits,
                    &mut step_routed,
                    if tree_spec.has_branch {
                        Some(&tree_spec.parents)
                    } else {
                        None
                    },
                    0,
                    None,
                    0,
                    sp.temperature <= 0.0 && self.output_bitplane,
                )?;
            }

            self.st.gpu_expert_hits += step_hits;
            self.st.total_routed_experts += step_routed;
            gstats.gpu_expert_hits += step_hits;
            gstats.total_routed_experts += step_routed;
            gstats.mtp_steps += 1;
            gstats.mtp_drafted += drafted_cnt as i32;

            // 3. Exact lossless Target verification (greedy tree walk or LKM rejection sampling)
            let top_slice = self.h_logits_top256_pinned.as_slice();
            let mut row_refs: [&[LogitCand]; MAX_SPEC_BATCH] = [&top_slice[0..0]; MAX_SPEC_BATCH];
            for r in 0..tc_verify {
                row_refs[r] = &top_slice[r * 256..r * 256 + k_out];
            }
            let (accepted_nodes, mut stop_now, replacement_tok_opt) =
                if tree_spec.has_branch || sp.temperature <= 0.0 {
                    let walk = greedy_walk_verify_tree(&tree_spec, &row_refs[..tc_verify], eos_id);
                    (walk.accepted_nodes, walk.hit_eos, walk.replacement_tok)
                } else {
                    let outcome = lkm_verify_drafts(
                        &drafts[..actual_drafts],
                        &draft_dists[..actual_drafts],
                        &row_refs[..tc_verify],
                        sp,
                        &mut rng,
                    );
                    let mut nodes = Vec::with_capacity(outcome.accepted + 1);
                    nodes.push(0);
                    let mut eos_hit = false;
                    for d in 0..outcome.accepted {
                        nodes.push(d + 1);
                        if drafts[d] == eos_id {
                            eos_hit = true;
                            break;
                        }
                    }
                    (nodes, eos_hit, outcome.replacement_tok)
                };

            let a = accepted_nodes.len() - 1;
            let mut accepted_ids = Vec::with_capacity(accepted_nodes.len());
            for (pos_i, &nid) in accepted_nodes.iter().enumerate() {
                let tok = tree_spec.ids[nid];
                accepted_ids.push(tok);
                if pos_i == 0 {
                    continue;
                }
                if tok == eos_id {
                    stop_now = true;
                    break;
                }
                generated_out.push(tok);
                self.ngram_ctx.push(tok);
                gstats.generated_tokens += 1;
                self.extra_vocab.observe_tokens(&[tok]);
                if !on_token(tok) || gstats.generated_tokens >= max_new_tokens {
                    stop_now = true;
                    break;
                }
            }
            gstats.mtp_accepted += a as i32;
            self.prof.decode.chunks_or_steps += 1;
            self.prof.decode.tokens += a + 1;

            let last_m = draft_margins[actual_drafts.saturating_sub(1)];
            let dyn_acc = if tree_spec.has_branch && a > 0 && accepted_nodes[1] != 1 {
                a.min(actual_drafts)
            } else {
                a
            };
            dyn_depth.update(actual_drafts, dyn_acc, last_m);

            let is_contiguous_prefix = accepted_nodes.iter().enumerate().all(|(i, &n)| i == n);
            if !is_contiguous_prefix {
                let path_packed = pack_u8_path_u64(&accepted_nodes);
                let n_keep = accepted_nodes.len() as i32;
                let kv_dim = (self.man.c.n_kv_heads * self.man.c.head_dim) as usize;
                let fp8_kv = self.man.c.dsa_fp8_kv_cache;
                let idx_k_dim = self.man.c.dsa_head_dim;
                self.prof.add_launches(self.attns.len() as u64);
                for a_layer in &self.attns {
                    if fp8_kv {
                        let kvp = a_layer.kv.kv_fp8_ptrs();
                        self.k
                            .compact_paged_kv_rows(
                                Some(&kvp),
                                a_layer.kv.d_ikq_tbl.as_u64(),
                                a_layer.kv.d_iks_tbl.as_u64(),
                                None,
                                0,
                                verify_start_pos as i32,
                                path_packed,
                                n_keep,
                                kv_dim as i32,
                                idx_k_dim,
                                &self.stream,
                            )
                            .map_err(|e| format!("compact_paged_kv_rows_fp8: {e}"))?;
                    } else {
                        let kvp = a_layer.kv.kv_f32_ptrs();
                        self.k
                            .compact_paged_kv_rows(
                                None,
                                0,
                                0,
                                Some(&kvp),
                                a_layer.kv.d_ikq_tbl.as_u64(),
                                verify_start_pos as i32,
                                path_packed,
                                n_keep,
                                kv_dim as i32,
                                idx_k_dim,
                                &self.stream,
                            )
                            .map_err(|e| format!("compact_paged_kv_rows_f32: {e}"))?;
                    }
                }
            }

            // Restore pre-verify GDP snapshot & replay exact accepted path when branched or trimmed
            if tree_spec.has_branch || a < drafted_cnt {
                self.replay_gdp_from_proj_cache_path(&accepted_nodes)?;
            }
            self.cur_pos = verify_start_pos + a + 1;
            if self.opts.enable_prefix_cache {
                self.live_tokens.truncate(verify_start_pos);
                self.live_tokens.extend_from_slice(&accepted_ids);
            }

            let copy_accepted_pending_h = |eng: &Self, nodes: &[usize]| -> Result<(), String> {
                if nodes.iter().enumerate().all(|(i, &n)| i == n) {
                    eng.dev
                        .memcpy_d2d_async(
                            d_pend,
                            eng.d_h_final.as_u64(),
                            nodes.len() * dim * 4,
                            &eng.stream,
                        )
                        .map_err(|e| format!("queue pending_h d2d: {e}"))
                } else {
                    for (dst_r, &src_n) in nodes.iter().enumerate() {
                        eng.dev
                            .memcpy_d2d_async(
                                d_pend + (dst_r * dim * 4) as u64,
                                eng.d_h_final.as_u64() + (src_n * dim * 4) as u64,
                                dim * 4,
                                &eng.stream,
                            )
                            .map_err(|e| format!("compact pending_h d2d: {e}"))?;
                    }
                    Ok(())
                }
            };

            let record_live_tail = |eng: &mut Self, nodes: &[usize]| -> Result<(), String> {
                if !eng.opts.enable_prefix_cache {
                    return Ok(());
                }
                copy_accepted_pending_h(eng, nodes)?;
                eng.live_mtp_pos = verify_start_pos;
                eng.live_mtp_pending_len = nodes.len();
                eng.live_mtp_valid = true;
                Ok(())
            };

            if stop_now {
                record_live_tail(self, &accepted_nodes)?;
                break;
            }

            let replacement_tok = replacement_tok_opt.unwrap_or(eos_id);
            if replacement_tok == eos_id {
                record_live_tail(self, &accepted_nodes)?;
                break;
            }
            generated_out.push(replacement_tok);
            self.ngram_ctx.push(replacement_tok);
            gstats.generated_tokens += 1;
            self.extra_vocab.observe_tokens(&[replacement_tok]);
            if !on_token(replacement_tok) || gstats.generated_tokens >= max_new_tokens {
                record_live_tail(self, &accepted_nodes)?;
                break;
            }

            pending_mtp_pos = verify_start_pos;
            pending_toks.clear();
            pending_toks.extend_from_slice(&accepted_ids[1..]);
            pending_toks.push(replacement_tok);
            copy_accepted_pending_h(self, &accepted_nodes)?;
            self.live_mtp_pos = verify_start_pos;
            self.live_mtp_pending_len = accepted_nodes.len();
            self.live_mtp_valid = true;
            next_tok = replacement_tok;
        }

        if self.prof.enabled {
            self.prof.flush_with_stream(&self.stream);
        } else {
            self.stream
                .synchronize()
                .map_err(|e| format!("final generate sync: {e}"))?;
        }
        gstats.decode_ms = td0.elapsed().as_secs_f64() * 1000.0;
        self.prof.decode.wall_ms = gstats.decode_ms;
        let avg_acc = (gstats.mtp_accepted as f64) / (gstats.mtp_steps.max(1) as f64);
        self.prof.print_report(avg_acc);
        Ok((generated_out, gstats))
    }

    fn save_routing_profile(&self, path: &str) -> Result<(), String> {
        if self.routing_counts.is_empty() {
            return Err("Routing profiler was not enabled during init()".to_string());
        }
        let total_routed: u64 = self
            .routing_counts
            .iter()
            .flat_map(|row| row.iter())
            .copied()
            .sum();
        let rp = RoutingProfile {
            format: "nemochonk_routing_profile_v1".to_string(),
            arch: self.man.arch.clone(),
            n_moe_layers: self.man.n_moe_layers,
            n_experts: self.man.n_experts_per_layer,
            topk: self.man.c.moe_topk as usize,
            total_tokens: self.routed_tokens_profiled,
            total_routed,
            counts: self.routing_counts.clone(),
        };
        save_routing_profile(path, &rp)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct VerifyTreeSpec {
    ids: Vec<i32>,
    parents: Vec<i32>,
    has_branch: bool,
    branch_a_range: std::ops::Range<usize>,
    branch_b_range: std::ops::Range<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GreedyTreeWalk {
    accepted_nodes: Vec<usize>,
    hit_eos: bool,
    replacement_tok: Option<i32>,
}

fn build_verify_tree_spec(root_tok: i32, a_toks: &[i32], b_toks: &[i32]) -> VerifyTreeSpec {
    let total = 1 + a_toks.len() + b_toks.len();
    debug_assert!(total <= MAX_SPEC_BATCH);
    let mut ids = Vec::with_capacity(total);
    let mut parents = Vec::with_capacity(total);
    ids.push(root_tok);
    parents.push(-1);
    for (i, &t) in a_toks.iter().enumerate() {
        ids.push(t);
        parents.push(i as i32);
    }
    let b_start = ids.len();
    for (j, &t) in b_toks.iter().enumerate() {
        ids.push(t);
        parents.push(if j == 0 { 0 } else { (b_start + j - 1) as i32 });
    }
    VerifyTreeSpec {
        ids,
        parents,
        has_branch: !b_toks.is_empty(),
        branch_a_range: 1..1 + a_toks.len(),
        branch_b_range: b_start..b_start + b_toks.len(),
    }
}

fn greedy_walk_verify_tree(
    spec: &VerifyTreeSpec,
    row_top256: &[&[LogitCand]],
    eos_id: i32,
) -> GreedyTreeWalk {
    let mut accepted_nodes = Vec::with_capacity(MAX_MTP_DEPTH + 1);
    accepted_nodes.push(0);
    let root_pred = row_top256[0][0].idx;
    if root_pred == eos_id {
        return GreedyTreeWalk {
            accepted_nodes,
            hit_eos: false,
            replacement_tok: Some(eos_id),
        };
    }
    let (mut cur, chain_end) = if !spec.branch_a_range.is_empty()
        && spec.ids[spec.branch_a_range.start] == root_pred
    {
        (spec.branch_a_range.start, spec.branch_a_range.end)
    } else if !spec.branch_b_range.is_empty()
        && spec.ids[spec.branch_b_range.start] == root_pred
    {
        (spec.branch_b_range.start, spec.branch_b_range.end)
    } else {
        return GreedyTreeWalk {
            accepted_nodes,
            hit_eos: false,
            replacement_tok: Some(root_pred),
        };
    };

    loop {
        accepted_nodes.push(cur);
        if spec.ids[cur] == eos_id {
            return GreedyTreeWalk {
                accepted_nodes,
                hit_eos: true,
                replacement_tok: None,
            };
        }
        let next_pred = row_top256[cur][0].idx;
        let child = cur + 1;
        if child < chain_end && spec.ids[child] == next_pred {
            cur = child;
        } else {
            return GreedyTreeWalk {
                accepted_nodes,
                hit_eos: false,
                replacement_tok: Some(next_pred),
            };
        }
    }
}

fn match_context_ngram_branch(ctx: &[i32], b1: i32) -> Option<(i32, i32)> {
    let win = ctx.len().min(4096);
    if win < 4 {
        return None;
    }
    let s = &ctx[ctx.len() - win..];
    // Prefer 3-gram [c_{-2}, c_{-1}, b1] -> (c_{+1}, c_{+2}), fallback to 2-gram [c_{-1}, b1]
    if s.len() >= 5 {
        let t2 = s[s.len() - 2];
        let t1 = s[s.len() - 1];
        for i in (0..=s.len() - 5).rev() {
            if s[i] == t2 && s[i + 1] == t1 && s[i + 2] == b1 {
                return Some((s[i + 3], s[i + 4]));
            }
        }
    }
    let t1 = s[s.len() - 1];
    for i in (0..=s.len() - 4).rev() {
        if s[i] == t1 && s[i + 1] == b1 {
            return Some((s[i + 2], s[i + 3]));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{
        build_verify_tree_spec, greedy_walk_verify_tree, match_context_ngram_branch, NemoEngine,
    };
    use crate::engine::{EngineApi, EngineOpts};
    use crate::sampling::{LogitCand, SampleParams};

    #[test]
    fn test_context_ngram_branch_matching() {
        for short in [&[][..], &[1], &[1, 2], &[1, 2, 3], &[1, 2, 3, 4]] {
            assert_eq!(match_context_ngram_branch(short, 1), None);
        }
        assert_eq!(match_context_ngram_branch(&[7, 10, 20, 7], 10), Some((20, 7)));
        let ctx = vec![10, 20, 30, 40, 50, 99, 10, 20, 99, 77, 88, 10, 20];
        // Context tail is [..., 10, 20]. For branch b1 = 30 -> 3-gram [10,20,30] hits (40, 50).
        assert_eq!(match_context_ngram_branch(&ctx, 30), Some((40, 50)));
        // For branch b1 = 99 -> matches most recent [10, 20, 99] -> (77, 88).
        assert_eq!(match_context_ngram_branch(&ctx, 99), Some((77, 88)));
        assert_eq!(match_context_ngram_branch(&ctx, 123), None);
    }

    #[test]
    fn test_hybrid_verify_tree_and_greedy_walk() {
        let spec = build_verify_tree_spec(100, &[10, 11, 12], &[20, 21, 22]);
        assert!(spec.has_branch);
        assert_eq!(spec.ids, vec![100, 10, 11, 12, 20, 21, 22]);
        assert_eq!(spec.parents, vec![-1, 0, 1, 2, 0, 4, 5]);
        assert_eq!(
            gpu_kernels::pack_tree_parents_u64(&spec.parents),
            u64::from_le_bytes([0xff, 0, 1, 2, 0, 4, 5, 0])
        );
        // Expected ancestor masks:
        // node 0: {0}, 1: {0,1}, 2: {0,1,2}, 3: {0,1,2,3}, 4: {0,4}, 5: {0,4,5}, 6: {0,4,5,6}
        let masks = gpu_kernels::pack_tree_anc_masks_u64(&spec.parents).to_le_bytes();
        assert_eq!(masks[0..7], [0x01, 0x03, 0x07, 0x0f, 0x11, 0x31, 0x71]);

        let mk = |tok: i32| [LogitCand { idx: tok, val: 1.0 }];
        // 1. Branch A full match: root->10->11->12->999
        let a_rows = [mk(10), mk(11), mk(12), mk(999), mk(21), mk(22), mk(888)];
        let a_refs: Vec<&[LogitCand]> = a_rows.iter().map(|x| x.as_slice()).collect();
        let w_a = greedy_walk_verify_tree(&spec, &a_refs, 2);
        assert_eq!(w_a.accepted_nodes, vec![0, 1, 2, 3]);
        assert!(!w_a.hit_eos);
        assert_eq!(w_a.replacement_tok, Some(999));

        // 2. Branch B partial win: root->20->21->777 (A rejected at root!)
        let b_rows = [mk(20), mk(11), mk(12), mk(999), mk(21), mk(777), mk(888)];
        let b_refs: Vec<&[LogitCand]> = b_rows.iter().map(|x| x.as_slice()).collect();
        let w_b = greedy_walk_verify_tree(&spec, &b_refs, 2);
        assert_eq!(w_b.accepted_nodes, vec![0, 4, 5]);
        assert!(!w_b.hit_eos);
        assert_eq!(w_b.replacement_tok, Some(777));
        assert_eq!(
            gpu_kernels::pack_u8_path_u64(&w_b.accepted_nodes),
            u64::from_le_bytes([0, 4, 5, 0, 0, 0, 0, 0])
        );

        // 3. Branch B full leaf match + EOS check
        let c_rows = [mk(20), mk(0), mk(0), mk(0), mk(21), mk(22), mk(555)];
        let c_refs: Vec<&[LogitCand]> = c_rows.iter().map(|x| x.as_slice()).collect();
        let w_c = greedy_walk_verify_tree(&spec, &c_refs, 22);
        assert_eq!(w_c.accepted_nodes, vec![0, 4, 5, 6]);
        assert!(w_c.hit_eos);
        assert_eq!(w_c.replacement_tok, None);
    }

    #[test]
    fn test_iter7_bitplane_gpu_hybrid_tree_and_hip_graphs() {
        let packs_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../packs/nemochonk-nano");
        let model_path = packs_dir.join("tiny_test_s8k.strata");
        let mtp_path = packs_dir.join("tiny_test_mtp.strata");
        if !model_path.exists() || !mtp_path.exists() {
            return;
        }
        let model_str = model_path.to_string_lossy().to_string();
        let mtp_str = mtp_path.to_string_lossy().to_string();
        // Use [1,2,3,4,5]: [1,17,42,99] hits a razor-thin tok-59 tie (415 vs 386) across all tc>=2 WMMA
        // paths (passes 64/64 exact under --no-wmma; same tie noted in section 4 below).
        let prompt = [1, 2, 3, 4, 5];
        let greedy = SampleParams {
            temperature: 0.0,
            ..Default::default()
        };
        let base_opts = || {
            let mut o = EngineOpts::default();
            o.max_ctx = 512;
            o.chunk_size = 64;
            o.vram_reserve_mb = 256;
            o.enable_prefix_cache = true;
            o
        };

        // 1. Greedy baseline without MTP
        let mut ref_opts = base_opts();
        ref_opts.enable_mtp = false;
        let mut ref_eng = NemoEngine::init(&model_str, ref_opts).expect("init tiny_s8k ref");
        assert!(ref_eng.output_bitplane, "tiny_test_s8k should use bitplane output");
        let (ref_toks, _) = ref_eng
            .generate(&prompt, 64, &greedy, 2, &mut |_| true)
            .expect("ref generate");
        assert_eq!(ref_toks.len(), 64);

        // 2. GPU hybrid tree + HIP graphs across explicit --tree-nodes 6|8|12|16 and default auto 2-gear (6/12)
        for &tn_opt in &[None, Some(6i32), Some(8i32), Some(12i32), Some(16i32)] {
            let mut opts = base_opts();
            opts.mtp_path = mtp_str.clone();
            if let Some(tn) = tn_opt {
                opts.tree_nodes = tn;
                opts.tree_nodes_explicit = true;
            }
            let mut eng = NemoEngine::init(&model_str, opts).expect("init tiny_s8k tree");
            assert!(eng.output_bitplane && eng.d_sfx.is_some());
            let (got, gs) = eng
                .generate(&prompt, 64, &greedy, 2, &mut |_| true)
                .expect("tree generate");
            assert_eq!(got, ref_toks, "tree_nodes={tn_opt:?} mismatch");
            assert!(
                !eng.mtp_graphs.is_empty() && !eng.target_graphs.is_empty(),
                "expected HIP graphs to be captured for tree_nodes={tn_opt:?}"
            );
            if tn_opt == Some(16) {
                assert!(gs.mtp_accepted > 0, "expected >=1 accepted draft/suffix token on tree_nodes=16");
            }
        }

        // 3. Hybrid CPU+GPU doorbell inside HIP graph + reset_state() + multi-turn prefix reuse (shortlist w32/bitplane path)
        let mut hyb_opts = base_opts();
        hyb_opts.mtp_path = mtp_str.clone();
        hyb_opts.gpu_experts_per_layer = 1;
        hyb_opts.mtp_gpu_experts = 0;
        hyb_opts.tree_nodes = 12;
        hyb_opts.tree_nodes_explicit = true;
        hyb_opts.mtp_tree_explicit = true;
        let mut hyb_eng = NemoEngine::init(&model_str, hyb_opts).expect("init tiny_s8k hybrid");
        let (g1, _) = hyb_eng
            .generate(&prompt, 64, &greedy, 2, &mut |_| true)
            .expect("hybrid generate 1");
        assert_eq!(g1, ref_toks);
        assert!(!hyb_eng.mtp_graphs.is_empty() && !hyb_eng.target_graphs.is_empty());

        hyb_eng.reset_state().expect("reset_state");
        assert_eq!(hyb_eng.cur_pos, 0);
        assert_eq!(hyb_eng.mtp_cur_pos, 0);
        assert_eq!(hyb_eng.doorbell_seq_issued, 0);
        assert!(!hyb_eng.sfx_in_sync);

        let (g2, _) = hyb_eng
            .generate(&prompt, 24, &greedy, 2, &mut |_| true)
            .expect("hybrid generate 2 after reset");
        assert_eq!(g2, &ref_toks[..24]);

        let mut ext_prompt = prompt.to_vec();
        ext_prompt.extend_from_slice(&g2);
        ext_prompt.extend_from_slice(&[1, 17]);
        ref_eng.reset_state().expect("ref reset_state");
        let (ref_ext, _) = ref_eng
            .generate(&ext_prompt, 12, &greedy, 2, &mut |_| true)
            .expect("ref ext_prompt generate");
        let (g3, gs3) = hyb_eng
            .generate(&ext_prompt, 12, &greedy, 2, &mut |_| true)
            .expect("hybrid generate 3 prefix reuse");
        assert!(
            gs3.cached_tokens >= (prompt.len() + g2.len() - 1) as i32,
            "expected prefix reuse, got {}",
            gs3.cached_tokens
        );
        assert_eq!(g3, ref_ext);

        // 4. --full-mtp-vocab parity paths (non-w32/non-bitplane, matching strata-nemochonk):
        //    explicit --mtp-tree hybrid, --no-mtp-tree + --no-mtp-fp8-kv, and default linear verify.
        //    (Use [1,2,3,4,5]: [1,17,42,99] hits a razor-thin tok-59 tie 415/386 across all non-w32 tc>=2 paths.)
        let prompt_fv = [1, 2, 3, 4, 5];
        ref_eng.reset_state().expect("ref reset_state fv");
        let (ref_fv_toks, _) = ref_eng
            .generate(&prompt_fv, 64, &greedy, 2, &mut |_| true)
            .expect("ref fv generate");

        let mut hyb_fv_opts = base_opts();
        hyb_fv_opts.mtp_path = mtp_str.clone();
        hyb_fv_opts.gpu_experts_per_layer = 1;
        hyb_fv_opts.mtp_gpu_experts = 0;
        hyb_fv_opts.tree_nodes = 12;
        hyb_fv_opts.tree_nodes_explicit = true;
        hyb_fv_opts.mtp_tree_explicit = true;
        hyb_fv_opts.full_mtp_vocab = true;
        let mut hyb_fv_eng = NemoEngine::init(&model_str, hyb_fv_opts).expect("init hyb_fv");
        assert!(!hyb_fv_eng.output_bitplane);
        let (g_hyb_fv, _) = hyb_fv_eng
            .generate(&prompt_fv, 64, &greedy, 2, &mut |_| true)
            .expect("hyb_fv generate");
        assert_eq!(g_hyb_fv, ref_fv_toks);

        let mut nt_opts = base_opts();
        nt_opts.mtp_path = mtp_str.clone();
        nt_opts.enable_mtp_tree = false;
        nt_opts.mtp_tree_explicit = true;
        nt_opts.full_mtp_vocab = true;
        nt_opts.mtp_fp8_kv = Some(false);
        let mut nt_eng = NemoEngine::init(&model_str, nt_opts).expect("init --no-mtp-tree");
        let (g_nt, _) = nt_eng
            .generate(&prompt_fv, 64, &greedy, 2, &mut |_| true)
            .expect("--no-mtp-tree generate");
        assert_eq!(g_nt, ref_fv_toks);
        assert!(nt_eng.mtp_graphs.is_empty() && nt_eng.target_graphs.is_empty());

        let mut fv_opts = base_opts();
        fv_opts.mtp_path = mtp_str;
        fv_opts.full_mtp_vocab = true;
        let mut fv_eng = NemoEngine::init(&model_str, fv_opts).expect("init --full-mtp-vocab");
        let (g_fv, _) = fv_eng
            .generate(&prompt_fv, 64, &greedy, 2, &mut |_| true)
            .expect("--full-mtp-vocab generate");
        assert_eq!(g_fv, ref_fv_toks);
        assert!(fv_eng.mtp_graphs.is_empty() && fv_eng.target_graphs.is_empty());
    }

    #[test]
    fn test_cpu_suffix_matcher_orders() {
        let mut sm = super::CpuSuffixMatcher::new(128);
        let mut ctx = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20, 30];
        sm.sync(&ctx);
        assert_eq!(sm.query(&ctx), (3, 9));

        ctx.extend_from_slice(&[40, 50, 60]);
        sm.observe_tail(&ctx);
        assert_eq!(sm.query(&ctx), (6, 9));

        sm.reset();
        assert_eq!(sm.query(&ctx), (0, 0));
    }

    #[test]
    fn test_iter13_mtp_kv_only_and_slice_tail_exact() {
        let packs_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../packs/nemochonk-nano");
        let model_path = packs_dir.join("tiny_test_s8k.strata");
        let mtp_path = packs_dir.join("tiny_test_mtp.strata");
        if !model_path.exists() || !mtp_path.exists() {
            return;
        }
        let mut opts = EngineOpts::default();
        opts.mtp_path = mtp_path.to_string_lossy().to_string();
        opts.max_ctx = 512;
        opts.chunk_size = 64;
        opts.vram_reserve_mb = 256;
        let model_str = model_path.to_string_lossy().to_string();
        let mut eng = NemoEngine::init(&model_str, opts).expect("init tiny_s8k");
        if eng.mtp_layers.len() != 1 {
            return;
        }
        let dim = eng.man.c.dim as usize;
        let toks = [1i32, 2, 3, 4];
        let mut h_prev = vec![0.0f32; toks.len() * dim];
        for (i, v) in h_prev.iter_mut().enumerate() {
            *v = ((i % 37) as f32 - 18.0) * 0.03;
        }
        let d_pend = eng.d_mtp_pending_h.as_ref().unwrap().as_u64();
        let d_last_h = eng.d_mtp_last_h.as_ref().unwrap().as_u64();
        eng.d_mtp_pending_h
            .as_mut()
            .unwrap()
            .copy_from_host(&h_prev)
            .unwrap();
        eng.ensure_mtp_pages(8).unwrap();

        let read_top3 = |e: &NemoEngine| -> ([i32; 3], [f32; 3]) {
            let mut ids = [0i32; 3];
            let mut vals = [0.0f32; 3];
            e.stream.synchronize().unwrap();
            e.d_mtp_top3_ids.copy_to_host(&mut ids).unwrap();
            e.d_mtp_top3_vals.copy_to_host(&mut vals).unwrap();
            (ids, vals)
        };

        // 1. Reference: 4 separate tc=1 calls (no slice_tail, no kv_only)
        eng.reset_state().unwrap();
        eng.d_mtp_pending_h.as_mut().unwrap().copy_from_host(&h_prev).unwrap();
        for t in 0..toks.len() {
            let is_last = t + 1 == toks.len();
            eng.forward_mtp_chunk_ctrl(
                Some(&toks[t..t + 1]),
                0,
                1,
                d_pend + (t * dim * 4) as u64,
                if is_last { Some(d_last_h) } else { None },
                if is_last { Some(0) } else { None },
                0,
                0,
                0,
                0,
                0,
                0.0,
                0,
                None,
                if is_last { eng.d_mtp_top3_vals.as_u64() } else { 0 },
                if is_last { eng.d_mtp_top3_ids.as_u64() } else { 0 },
                None,
                0,
            )
            .unwrap();
        }
        let (ref_ids, ref_vals) = read_top3(&eng);

        // 2. kv_only on [0..3] + tc=1 on [3]
        eng.reset_state().unwrap();
        eng.d_mtp_pending_h.as_mut().unwrap().copy_from_host(&h_prev).unwrap();
        eng.forward_mtp_chunk_ctrl(
            Some(&toks[..3]),
            0,
            3,
            d_pend,
            None,
            None,
            0,
            0,
            0,
            0,
            0,
            0.0,
            0,
            None,
            0,
            0,
            None,
            0,
        )
        .unwrap();
        assert_eq!(eng.mtp_cur_pos, 3);
        eng.forward_mtp_chunk_ctrl(
            Some(&toks[3..4]),
            0,
            1,
            d_pend + (3 * dim * 4) as u64,
            Some(d_last_h),
            Some(0),
            0,
            0,
            0,
            0,
            0,
            0.0,
            0,
            None,
            eng.d_mtp_top3_vals.as_u64(),
            eng.d_mtp_top3_ids.as_u64(),
            None,
            0,
        )
        .unwrap();
        let (kv_ids, kv_vals) = read_top3(&eng);
        assert_eq!(kv_ids, ref_ids, "kv_only top3 ids mismatch");
        for i in 0..3 {
            assert!((kv_vals[i] - ref_vals[i]).abs() < 1e-4, "kv_only top3 val[{i}]: {} vs {}", kv_vals[i], ref_vals[i]);
        }

        // 3. slice_tail on tc=4 with dev_ctrl (exercises d_mtp_ctrls[MAX_MTP_DEPTH])
        eng.reset_state().unwrap();
        eng.d_mtp_pending_h.as_mut().unwrap().copy_from_host(&h_prev).unwrap();
        let mut mc0 = super::DevStepCtrl::default();
        mc0.mtp_pos = 0;
        let mut mc_tail = super::DevStepCtrl::default();
        mc_tail.mtp_pos = 3;
        eng.h_mtp_ctrls_pinned.as_mut_slice()[0] = mc0;
        eng.h_mtp_ctrls_pinned.as_mut_slice()[super::MAX_MTP_DEPTH] = mc_tail;
        let h_ctrls_copy = eng.h_mtp_ctrls_pinned.as_slice().to_vec();
        eng.d_mtp_ctrls.copy_from_host(&h_ctrls_copy).unwrap();
        eng.forward_mtp_chunk_ctrl(
            Some(&toks),
            0,
            4,
            d_pend,
            Some(d_last_h),
            Some(0),
            0,
            0,
            0,
            0,
            0,
            0.0,
            eng.d_mtp_ctrls.as_u64(),
            Some(512),
            eng.d_mtp_top3_vals.as_u64(),
            eng.d_mtp_top3_ids.as_u64(),
            None,
            0,
        )
        .unwrap();
        assert_eq!(eng.mtp_cur_pos, 4);
        let (sl_ids, sl_vals) = read_top3(&eng);
        let kv_max = (0..3).map(|i| (kv_vals[i] - ref_vals[i]).abs()).fold(0.0f32, f32::max);
        let sl_max = (0..3).map(|i| (sl_vals[i] - ref_vals[i]).abs()).fold(0.0f32, f32::max);
        eprintln!("kv_only ids={kv_ids:?} max_abs={kv_max:e} | slice_tail ids={sl_ids:?} max_abs={sl_max:e} | ref ids={ref_ids:?}");
        assert_eq!(sl_ids, ref_ids, "slice_tail top3 ids mismatch");
        for i in 0..3 {
            assert!((sl_vals[i] - ref_vals[i]).abs() < 1e-4, "slice_tail top3 val[{i}]: {} vs {}", sl_vals[i], ref_vals[i]);
        }
    }
}
