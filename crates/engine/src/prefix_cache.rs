//! Multi-turn lossless prefix checkpoint cache.
//!
//! Attention KV pages remain in VRAM; GDP recurrent state and the last Target hidden
//! state (when MTP is loaded) are cached in host RAM for instant prefix restoration.

use crate::engine::{PrefixCheckpoint, MAX_PREFIX_CKPTS};

pub struct PrefixCache {
    pub cached_tokens: Vec<i32>,
    pub cached_mtp_pos: usize,
    pub checkpoints: Vec<PrefixCheckpoint>,
}

impl Default for PrefixCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefixCache {
    pub fn new() -> Self {
        Self {
            cached_tokens: Vec::new(),
            cached_mtp_pos: 0,
            checkpoints: Vec::with_capacity(MAX_PREFIX_CKPTS),
        }
    }

    pub fn clear(&mut self) {
        self.cached_tokens.clear();
        self.cached_mtp_pos = 0;
        self.checkpoints.clear();
    }

    pub fn save_checkpoint(
        &mut self,
        pos: usize,
        h_gdp_state: Vec<f32>,
        h_last_h_final: Vec<f32>,
        has_mtp_h: bool,
    ) {
        if pos == 0 || self.cached_tokens.len() < pos {
            return;
        }
        self.checkpoints.retain(|ck| ck.pos < pos);
        self.checkpoints.push(PrefixCheckpoint {
            pos,
            h_gdp_state,
            h_last_h_final,
            has_mtp_h,
        });
        if self.checkpoints.len() > MAX_PREFIX_CKPTS {
            self.checkpoints.remove(0);
        }
    }

    /// Find the longest usable prefix checkpoint strictly shorter than `prompt_ids.len()`.
    /// On match, truncates `cached_tokens` and `checkpoints` past `ck.pos` and returns a clone
    /// of the checkpoint.
    pub fn match_and_truncate(
        &mut self,
        prompt_ids: &[i32],
        need_mtp: bool,
    ) -> Option<PrefixCheckpoint> {
        if self.cached_tokens.is_empty() || self.checkpoints.is_empty() || prompt_ids.len() <= 1 {
            return None;
        }
        let max_match = self.cached_tokens.len().min(prompt_ids.len() - 1);
        let mut common = 0usize;
        while common < max_match && self.cached_tokens[common] == prompt_ids[common] {
            common += 1;
        }
        let mut best_idx = None;
        let mut best_pos = 0usize;
        for (i, ck) in self.checkpoints.iter().enumerate() {
            if ck.pos == 0 || ck.pos > common {
                continue;
            }
            if need_mtp && (!ck.has_mtp_h || ck.pos - 1 > self.cached_mtp_pos) {
                continue;
            }
            if ck.pos > best_pos {
                best_pos = ck.pos;
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        let ck = self.checkpoints[idx].clone();
        self.cached_tokens.truncate(ck.pos);
        self.checkpoints.retain(|x| x.pos <= ck.pos);
        Some(ck)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prefix_cache_match_and_eviction() {
        let mut pc = PrefixCache::new();
        pc.cached_tokens = vec![1, 10, 20, 30, 40];
        pc.cached_mtp_pos = 4;
        pc.save_checkpoint(3, vec![1.0, 2.0], vec![0.5], true);
        pc.save_checkpoint(5, vec![3.0, 4.0], vec![0.9], true);

        let ck = pc
            .match_and_truncate(&[1, 10, 20, 99, 100], true)
            .expect("should hit checkpoint at pos=3");
        assert_eq!(ck.pos, 3);
        assert_eq!(pc.cached_tokens, vec![1, 10, 20]);
        assert_eq!(pc.checkpoints.len(), 1);
    }
}
