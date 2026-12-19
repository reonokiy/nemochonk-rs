//! Engine configuration, stats, and core engine/tokenizer trait abstractions.

use strata_core::{ChatMessage, TekkenTokenizer};

use crate::sampling::{LogitCand, SampleParams};

#[derive(Debug, Clone)]
pub struct EngineOpts {
    pub device_id: i32,
    pub max_ctx: i32,
    pub chunk_size: i32,
    pub cpu_threads: i32,
    pub gpu_experts_per_layer: i32,
    pub vram_reserve_mb: i32,
    pub use_mmap: bool,
    pub hi_precision: bool,
    pub use_wmma: bool,
    pub alloc_all_logits: bool,
    pub early_shortcut_moe: bool,
    pub use_doorbell: bool,
    pub expert_order: String,
    pub routing_profile_path: String,
    pub dump_routing_path: String,
    pub mtp_path: String,
    pub enable_mtp: bool,
    pub mtp_depth: i32,
    pub full_mtp_vocab: bool,
    pub mtp_fp8_kv: Option<bool>,
    pub mtp_gpu_experts: i32,
    pub decode_gpu_experts: i32,
    pub shortlist_vocab: i32,
    pub s8k_1term: bool,
    pub s8k_1term_prefill: bool,
    pub s8k_2term: bool,
    pub enable_prefix_cache: bool,
    pub enable_mtp_tree: bool,
    pub mtp_tree_explicit: bool,
    pub tree_nodes: i32,
    pub tree_nodes_explicit: bool,
}

impl Default for EngineOpts {
    fn default() -> Self {
        Self {
            device_id: 0,
            max_ctx: 32768,
            chunk_size: 424,
            cpu_threads: 0,
            gpu_experts_per_layer: -1,
            vram_reserve_mb: 192,
            use_mmap: false,
            hi_precision: false,
            use_wmma: true,
            alloc_all_logits: false,
            early_shortcut_moe: true,
            use_doorbell: true,
            expert_order: "auto".to_string(),
            routing_profile_path: String::new(),
            dump_routing_path: String::new(),
            mtp_path: String::new(),
            enable_mtp: true,
            mtp_depth: -1,
            full_mtp_vocab: false,
            mtp_fp8_kv: None,
            mtp_gpu_experts: -1,
            decode_gpu_experts: -1,
            shortlist_vocab: DEFAULT_SHORTLIST_VOCAB as i32,
            s8k_1term: false,
            s8k_1term_prefill: false,
            s8k_2term: false,
            enable_prefix_cache: true,
            enable_mtp_tree: true,
            mtp_tree_explicit: false,
            tree_nodes: DEFAULT_HYBRID_TREE_NODES as i32,
            tree_nodes_explicit: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct EngineStats {
    pub vram_total_bytes: u64,
    pub vram_free_before: u64,
    pub vram_used_bytes: u64,
    pub ram_used_bytes: u64,
    pub gpu_experts_per_layer: i32,
    pub cpu_experts_per_layer: i32,
    pub gpu_experts_total: i32,
    pub expert_placement: String,
    pub mtp_enabled: bool,
    pub mtp_depth: i32,
    pub mtp_path: String,
    pub mtp_gpu_experts: i32,
    pub mtp_total_experts: i32,
    pub gpu_expert_hits: u64,
    pub total_routed_experts: u64,
    pub gpu_name: String,
    pub gcn_arch: String,
    pub cpu_isa: String,
    pub arch: String,
    pub blocks: usize,
    pub vocab_size: i32,
    pub tekken_file: String,
}

impl EngineStats {
    pub fn gpu_expert_hit_rate(&self) -> f64 {
        if self.total_routed_experts > 0 {
            self.gpu_expert_hits as f64 / self.total_routed_experts as f64
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenStats {
    pub prompt_tokens: i32,
    pub cached_tokens: i32,
    pub generated_tokens: i32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub gpu_expert_hits: u64,
    pub total_routed_experts: u64,
    pub mtp_steps: i32,
    pub mtp_drafted: i32,
    pub mtp_accepted: i32,
}

impl GenStats {
    pub fn prefill_tps(&self) -> f64 {
        let fresh = self.prompt_tokens - self.cached_tokens;
        if self.prefill_ms > 0.0 && fresh > 0 {
            (fresh as f64) * 1000.0 / self.prefill_ms
        } else {
            0.0
        }
    }

    pub fn decode_tps(&self) -> f64 {
        if self.decode_ms > 0.0 {
            (self.generated_tokens as f64) * 1000.0 / self.decode_ms
        } else {
            0.0
        }
    }

    pub fn gpu_expert_hit_rate(&self) -> f64 {
        if self.total_routed_experts > 0 {
            self.gpu_expert_hits as f64 / self.total_routed_experts as f64
        } else {
            0.0
        }
    }

    pub fn mtp_accept_rate(&self) -> f64 {
        if self.mtp_drafted > 0 {
            self.mtp_accepted as f64 / self.mtp_drafted as f64
        } else {
            0.0
        }
    }

    pub fn mtp_tokens_per_step(&self) -> f64 {
        if self.mtp_steps > 0 {
            (self.mtp_accepted + self.mtp_steps) as f64 / self.mtp_steps as f64
        } else {
            1.0
        }
    }
}

pub trait TokenizerApi: Send + Sync {
    fn is_loaded(&self) -> bool;
    fn num_vocab(&self) -> i32;
    fn bos_id(&self) -> i32;
    fn eos_id(&self) -> i32;
    fn tool_calls_id(&self) -> i32;
    fn args_id(&self) -> i32;
    fn call_id(&self) -> i32;
    fn think_id(&self) -> i32;
    fn end_think_id(&self) -> i32;
    fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<i32>;
    fn encode_chat(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: &str,
        available_tools_json: &str,
    ) -> Vec<i32>;
    fn decode_token(&self, id: i32, skip_special: bool) -> String;
    fn decode(&self, ids: &[i32], skip_special: bool) -> String;
}

impl TokenizerApi for TekkenTokenizer {
    fn is_loaded(&self) -> bool { self.is_loaded() }
    fn num_vocab(&self) -> i32 { self.num_vocab() }
    fn bos_id(&self) -> i32 { self.bos_id() }
    fn eos_id(&self) -> i32 { self.eos_id() }
    fn tool_calls_id(&self) -> i32 { self.tool_calls_id() }
    fn args_id(&self) -> i32 { self.args_id() }
    fn call_id(&self) -> i32 { self.call_id() }
    fn think_id(&self) -> i32 { self.think_id() }
    fn end_think_id(&self) -> i32 { self.end_think_id() }
    fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<i32> {
        self.encode(text, add_bos, add_eos)
    }
    fn encode_chat(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: &str,
        available_tools_json: &str,
    ) -> Vec<i32> {
        self.encode_chat(messages, reasoning_effort, available_tools_json)
    }
    fn decode_token(&self, id: i32, skip_special: bool) -> String {
        self.decode_token(id, skip_special)
    }
    fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        self.decode(ids, skip_special)
    }
}

pub trait EngineApi: Send {
    fn stats(&self) -> &EngineStats;
    fn max_ctx(&self) -> i32;
    fn cur_pos(&self) -> i32;
    fn reset_state(&mut self) -> Result<(), String>;
    fn forward(&mut self, ids: &[i32], all_logits: bool) -> Result<Vec<f32>, String>;
    fn generate(
        &mut self,
        prompt_ids: &[i32],
        max_new_tokens: i32,
        sp: &SampleParams,
        eos_id: i32,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<(Vec<i32>, GenStats), String>;
    fn save_routing_profile(&self, path: &str) -> Result<(), String>;
}

/// Prefix checkpoint snapshot stored in host RAM for instant multi-turn cache hits.
#[derive(Debug, Clone)]
pub struct PrefixCheckpoint {
    pub pos: usize,
    pub h_gdp_state: Vec<f32>,
    pub h_last_h_final: Vec<f32>,
    pub has_mtp_h: bool,
}

pub const MAX_PREFIX_CKPTS: usize = 8;
pub const MAX_SPEC_BATCH: usize = 16; // max 16-node verify batch/tree (<= cpu-kernels MAX_SPEC_BATCH=64)
pub const MAX_MTP_DEPTH: usize = MAX_SPEC_BATCH - 1;
pub const DEFAULT_AUTO_MAX_MTP_DEPTH: usize = 4;
pub const DEFAULT_HYBRID_TREE_NODES: usize = 12;
pub const MAX_DOORBELL_TC: usize = 64; // direct mapped doorbell write for Tc <= 64
pub const MAX_PREFILL_DOORBELL_TC: usize = 512; // async DMA + doorbell pipeline up to Tc <= 512
pub const DOORBELL_SLOTS: usize = cpu_kernels::DOORBELL_SLOTS;
pub const PREFILL_DOORBELL_SLOTS: usize = 64;
pub const DEFAULT_SHORTLIST_VOCAB: usize = 65_536;
pub const DEFAULT_MTP_MARGIN_THRESH: f32 = 0.15;

/// Confidence-gated dynamic depth controller (`min_depth..=max_depth`, up to `MAX_MTP_DEPTH`).
pub struct DynamicDepthCtrl {
    pub min_depth: usize,
    pub max_depth: usize,
    pub cur_depth: usize,
    full_streak: usize,
}

impl DynamicDepthCtrl {
    pub fn new(max_depth: usize) -> Self {
        let max_d = max_depth.clamp(1, MAX_MTP_DEPTH);
        let min_d = max_d.min(3).max(1);
        Self {
            min_depth: min_d,
            max_depth: max_d,
            cur_depth: min_d,
            full_streak: 0,
        }
    }

    pub fn pinned(depth: usize) -> Self {
        let d = depth.clamp(1, MAX_MTP_DEPTH);
        Self {
            min_depth: d,
            max_depth: d,
            cur_depth: d,
            full_streak: 0,
        }
    }

    pub fn update(&mut self, drafted: usize, accepted: usize, last_margin: f32) {
        if self.min_depth == self.max_depth {
            self.cur_depth = self.max_depth;
            return;
        }
        if accepted == drafted && drafted > 0 {
            self.full_streak += 1;
            if self.full_streak >= 2 && last_margin >= 0.55 && self.cur_depth < self.max_depth {
                self.cur_depth += 1;
            }
        } else {
            self.full_streak = 0;
            self.cur_depth = self.min_depth;
        }
    }

    /// Compute margin = top1.val - top2.val (or large positive if only 1 candidate).
    pub fn margin_of(cands: &[LogitCand]) -> f32 {
        if cands.len() >= 2 {
            cands[0].val - cands[1].val
        } else {
            100.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dynamic_depth_controller() {
        let dc3 = DynamicDepthCtrl::new(3);
        assert_eq!(dc3.cur_depth, 3);
        assert_eq!(dc3.min_depth, 3);
        assert_eq!(dc3.max_depth, 3);

        let mut dc4 = DynamicDepthCtrl::new(4);
        assert_eq!(dc4.cur_depth, 3);
        // First full accept keeps cur_depth at 3 (needs >= 2 consecutive steps + margin >= 0.55)
        dc4.update(3, 3, 2.0);
        assert_eq!(dc4.cur_depth, 3);
        // Low margin keeps cur_depth at 3 even on consecutive full accept
        dc4.update(3, 3, 0.40);
        assert_eq!(dc4.cur_depth, 3);
        // High margin promotes 3 -> 4
        dc4.update(3, 3, 0.60);
        assert_eq!(dc4.cur_depth, 4);
        // Partial accept immediately resets to 3 and clears full_streak
        dc4.update(4, 2, 1.5);
        assert_eq!(dc4.cur_depth, 3);
        dc4.update(3, 3, 1.0);
        assert_eq!(dc4.cur_depth, 3);
        dc4.update(3, 3, 1.0);
        assert_eq!(dc4.cur_depth, 4);
        dc4.update(4, 0, 0.2);
        assert_eq!(dc4.cur_depth, 3);

        let mut p = DynamicDepthCtrl::pinned(6);
        p.update(6, 0, 0.1);
        p.update(6, 0, 0.1);
        assert_eq!(p.cur_depth, 6);
    }
}
