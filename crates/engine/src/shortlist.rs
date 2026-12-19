//! Shortlist extra-token tracker for MTP draft head.
//!
//! Scores `0..131072 + extra_ids` (default) on MTP draft steps where `extra_ids` tracks
//! up to `2048` unique token IDs `>= base_vocab` observed in the prompt and generated output.

pub const SHORTLIST_BASE_VOCAB: usize = 65_536;
pub const MAX_EXTRA_VOCAB_IDS: usize = 2048;

pub struct ExtraVocabTracker {
    vocab_size: usize,
    base_vocab: usize,
    seen_bits: Vec<u64>,
    pub extra_ids: Vec<i32>,
    uploaded_len: usize,
}

impl ExtraVocabTracker {
    pub fn new(vocab_size: usize) -> Self {
        Self::with_base(vocab_size, SHORTLIST_BASE_VOCAB)
    }

    pub fn with_base(vocab_size: usize, base_vocab: usize) -> Self {
        let bit_words = (vocab_size + 63) / 64;
        Self {
            vocab_size,
            base_vocab: base_vocab.max(1).min(vocab_size.max(1)),
            seen_bits: vec![0u64; bit_words],
            extra_ids: Vec::with_capacity(MAX_EXTRA_VOCAB_IDS),
            uploaded_len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.seen_bits.fill(0);
        self.extra_ids.clear();
        self.uploaded_len = 0;
    }

    #[inline]
    pub fn shortlist_base_n(&self) -> usize {
        self.base_vocab.min(self.vocab_size)
    }

    pub fn observe_tokens(&mut self, ids: &[i32]) {
        if self.vocab_size <= self.base_vocab {
            return;
        }
        let base_i32 = self.base_vocab as i32;
        for &id in ids {
            if id < base_i32 {
                continue;
            }
            let uid = id as usize;
            if uid >= self.vocab_size {
                continue;
            }
            let word = uid >> 6;
            let mask = 1u64 << (uid & 63);
            if (self.seen_bits[word] & mask) != 0 {
                continue;
            }
            if self.extra_ids.len() >= MAX_EXTRA_VOCAB_IDS {
                break;
            }
            self.seen_bits[word] |= mask;
            self.extra_ids.push(id);
        }
    }

    pub fn pending_upload(&self) -> Option<(usize, &[i32])> {
        if self.uploaded_len < self.extra_ids.len() {
            Some((self.uploaded_len, &self.extra_ids[self.uploaded_len..]))
        } else {
            None
        }
    }

    pub fn mark_uploaded(&mut self) {
        self.uploaded_len = self.extra_ids.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extra_vocab_dedup_and_cap() {
        let mut tr = ExtraVocabTracker::new(262_144);
        tr.observe_tokens(&[1, 500, 65_535, 65_536, 200_000, 65_536]);
        assert_eq!(tr.extra_ids, vec![65_536, 200_000]);
        let (off, slice) = tr.pending_upload().unwrap();
        assert_eq!(off, 0);
        assert_eq!(slice, &[65_536, 200_000]);
        tr.mark_uploaded();
        assert!(tr.pending_upload().is_none());

        // Fill up to 2048 cap
        let many: Vec<i32> = (140_000..145_000).collect();
        tr.observe_tokens(&many);
        assert_eq!(tr.extra_ids.len(), MAX_EXTRA_VOCAB_IDS);

        let mut tr16 = ExtraVocabTracker::with_base(262_144, 16_384);
        tr16.observe_tokens(&[16_383, 16_384, 32_767, 16_384]);
        assert_eq!(tr16.shortlist_base_n(), 16_384);
        assert_eq!(tr16.extra_ids, vec![16_384, 32_767]);
    }
}
