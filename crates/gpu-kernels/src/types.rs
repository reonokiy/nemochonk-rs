// Shared POD structs and weight format constants matching HIP device layouts

pub const KV_PAGE_SHIFT: usize = 12;
pub const KV_PAGE_SIZE: usize = 4096;
pub const KV_PAGE_MASK: usize = 4095;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFmt {
    S1_25 = 0,
    S1_5 = 1,
    S2K = 2,
    S3K = 3,
    S4K = 4,
    S5K = 5,
    S6K = 6,
    S8K = 8,
    Mxfp4 = 39,
    Q8Row = 100,
    F32 = 101,
    Bf16 = 102,
    F16 = 103,
}

impl WeightFmt {
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::S1_25),
            1 => Some(Self::S1_5),
            2 => Some(Self::S2K),
            3 => Some(Self::S3K),
            4 => Some(Self::S4K),
            5 => Some(Self::S5K),
            6 => Some(Self::S6K),
            8 => Some(Self::S8K),
            39 => Some(Self::Mxfp4),
            100 => Some(Self::Q8Row),
            101 => Some(Self::F32),
            102 => Some(Self::Bf16),
            103 => Some(Self::F16),
            _ => None,
        }
    }

    pub const fn sk_superblock_bytes(self) -> usize {
        match self {
            Self::S1_25 => 48,
            Self::S1_5 => 58,
            Self::S2K => 70,
            Self::S3K => 102,
            Self::S4K => 134,
            Self::S5K => 166,
            Self::S6K => 198,
            Self::S8K => 262,
            _ => 0,
        }
    }

    pub const fn is_sk(self) -> bool {
        (self as i32) <= 8
    }

    pub const fn is_low_bit_sk(self) -> bool {
        (self as i32) <= 4
    }

    pub const fn tag(self) -> Option<&'static str> {
        match self {
            Self::S1_25 => Some("s1_25"),
            Self::S1_5 => Some("s1_5"),
            Self::S2K => Some("s2_k"),
            Self::S3K => Some("s3_k"),
            Self::S4K => Some("s4_k"),
            Self::S5K => Some("s5_k"),
            Self::S6K => Some("s6_k"),
            Self::S8K => Some("s8_k"),
            _ => None,
        }
    }
}

/// GPU expert descriptor matching `GpuExpertDescDev` in `kernels/common.hip` (40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuExpertDescDev {
    pub w1_off: u64,
    pub w2_off: u64,
    pub w1_scale_off: u64,
    pub w2_scale_off: u64,
    pub code: u8,
    pub resident: u8,
    /// `0` = native `.strata` row layout, `1` = Wave32 coalesced 8-row planar tile (`repack_sk_expert_w32`).
    pub layout_flags: u8,
    pub pad: u8,
}

const _: () = assert!(std::mem::size_of::<GpuExpertDescDev>() == 40);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuActiveGroup {
    pub expert_id: i32,
    pub tok_off: i32,
    pub tok_cnt: i32,
}

const _: () = assert!(std::mem::size_of::<GpuActiveGroup>() == 12);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeWmmaTile {
    pub grp_idx: i32,
    pub m_tile_off: i32,
}

const _: () = assert!(std::mem::size_of::<MoeWmmaTile>() == 8);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LogitCand {
    pub val: f32,
    pub idx: i32,
}

const _: () = assert!(std::mem::size_of::<LogitCand>() == 8);

/// Device pointer bundle for 1-term or 2-term `Q8_G64` activation scratch.
#[derive(Debug, Clone, Copy, Default)]
pub struct SkQ8ActScratch {
    pub q0: u64,
    pub q1: u64,
    pub d0: u64,
    pub d1: u64,
    pub cap_elems: usize,
}

/// Paged FP8 KV & Indexer table pointers on device (`DevBuf<u64>` addresses).
#[derive(Debug, Clone, Copy, Default)]
pub struct PagedKvPtrs {
    pub k_q_pages: u64,
    pub k_s_pages: u64,
    pub v_q_pages: u64,
    pub v_s_pages: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PagedKvF32Ptrs {
    pub k_pages: u64,
    pub v_pages: u64,
}

/// Device-resident step control packet populated by `k_tree_accept` / host step setup.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DevStepCtrl {
    pub target_pos: i32,
    pub mtp_pos: i32,
    pub db_base_seq: u64,
    pub db_ring_mask: u32,
    pub db_slot_floats: u32,
    pub n_keep: i32,
    pub next_root_tok: i32,
    pub tree_parents: [i8; 16],
    pub tree_anc_mask: [u16; 16],
    pub compact_offs: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<DevStepCtrl>() == 96);

impl DevStepCtrl {
    /// Populate `tree_parents[0..16]` and compute exact 16-bit ancestor bitmasks `tree_anc_mask[0..16]`.
    pub fn set_tree_parents(&mut self, parents: &[i32]) {
        self.tree_parents = [-1i8; 16];
        self.tree_anc_mask = [0u16; 16];
        let n = parents.len().min(16);
        for i in 0..n {
            let p = parents[i];
            self.tree_parents[i] = p as i8;
            let mut m = 1u16 << i;
            if p >= 0 && (p as usize) < i {
                m |= self.tree_anc_mask[p as usize];
            }
            self.tree_anc_mask[i] = m;
        }
    }

    /// Populate `n_keep` and `compact_offs[0..16]` from accepted tree node indices.
    pub fn set_compact_offs(&mut self, offsets: &[usize]) {
        let n = offsets.len().min(16);
        self.n_keep = n as i32;
        self.compact_offs = [0u8; 16];
        for i in 0..n {
            self.compact_offs[i] = offsets[i] as u8;
        }
    }
}

/// Device descriptor for batched all-layer GDP tree replay (`replay_gdp_all_layers_tree`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GdpReplayLayerDesc {
    pub src_q_addr: u64,
    pub src_k_addr: u64,
    pub src_v_addr: u64,
    pub snap_q_addr: u64,
    pub snap_k_addr: u64,
    pub snap_v_addr: u64,
    pub state_q_addr: u64,
    pub state_k_addr: u64,
    pub state_v_addr: u64,
    pub w_q_addr: u64,
    pub w_k_addr: u64,
    pub w_v_addr: u64,
    pub decay_logit_addr: u64,
    pub beta_logit_addr: u64,
    pub dt_bias_addr: u64,
    pub a_log_addr: u64,
    pub snap_s_addr: u64,
    pub state_s_addr: u64,
    pub src_stride: i32,
    pub logit_stride: i32,
    pub h_qk: i32,
    pub h_v: i32,
    pub k_hh: i32,
    pub d_k: i32,
    pub d_v: i32,
    pub has_lb: i32,
    pub q_scale: f32,
    pub eps: f32,
    pub lb: f32,
    pub pad: i32,
}

const _: () = assert!(std::mem::size_of::<GdpReplayLayerDesc>() == 192);

/// Device descriptor for batched all-layer FP8 paged KV compaction (`compact_paged_kv_all_layers_fp8_ctrl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AttnCompactLayerDesc {
    pub k_q_pages_addr: u64,
    pub k_s_pages_addr: u64,
    pub v_q_pages_addr: u64,
    pub v_s_pages_addr: u64,
    pub ik_q_pages_addr: u64,
    pub ik_s_pages_addr: u64,
    pub kv_dim: i32,
    pub idx_k_dim: i32,
    pub use_mtp_pos: i32,
    pub pad: i32,
}

const _: () = assert!(std::mem::size_of::<AttnCompactLayerDesc>() == 64);

/// Scratch device buffers for grouped MoE dispatch (`build_gpu_groups` -> `w1` -> `w2` -> `reduce`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GroupedMoeBuffers {
    pub groups: u64,
    pub tok_ids: u64,
    pub pair_w: u64,
    pub orig_pair_ids: u64,
    pub y_pairs: u64,
    pub sdot_grps: u64,
    pub wmma_tiles: u64,
    pub counts: u64,
    pub cpu_cnt_opt: u64,
    pub z_q8: SkQ8ActScratch,
    pub h_q8: SkQ8ActScratch,
    pub h_pairs_f32: u64,
}
