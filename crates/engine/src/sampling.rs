//! Sampling, Top-256 truncation, deterministic MT19937-64 PRNG, and lossless
//! Leviathan-Kalman-Matias speculative rejection sampling.

pub use gpu_kernels::LogitCand;

#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 64,
            seed: 42,
        }
    }
}

/// Standard 64-bit Mersenne Twister (MT19937-64) matching C++ `std::mt19937_64`.
#[derive(Clone)]
pub struct Mt19937_64 {
    mt: [u64; 312],
    mti: usize,
}

impl Mt19937_64 {
    const NN: usize = 312;
    const MM: usize = 156;
    const MATRIX_A: u64 = 0xB5026F5AA96619E9;
    const UM: u64 = 0xFFFFFFFF80000000;
    const LM: u64 = 0x7FFFFFFF;

    pub fn new(seed: u64) -> Self {
        let mut mt = [0u64; Self::NN];
        mt[0] = seed;
        for i in 1..Self::NN {
            let prev = mt[i - 1];
            mt[i] = 6364136223846793005u64
                .wrapping_mul(prev ^ (prev >> 62))
                .wrapping_add(i as u64);
        }
        Self { mt, mti: Self::NN }
    }

    pub fn next_u64(&mut self) -> u64 {
        const MAG01: [u64; 2] = [0, Mt19937_64::MATRIX_A];
        if self.mti >= Self::NN {
            for i in 0..(Self::NN - Self::MM) {
                let x = (self.mt[i] & Self::UM) | (self.mt[i + 1] & Self::LM);
                self.mt[i] = self.mt[i + Self::MM] ^ (x >> 1) ^ MAG01[(x & 1) as usize];
            }
            for i in (Self::NN - Self::MM)..(Self::NN - 1) {
                let x = (self.mt[i] & Self::UM) | (self.mt[i + 1] & Self::LM);
                self.mt[i] = self.mt[i + Self::MM - Self::NN] ^ (x >> 1) ^ MAG01[(x & 1) as usize];
            }
            let x = (self.mt[Self::NN - 1] & Self::UM) | (self.mt[0] & Self::LM);
            self.mt[Self::NN - 1] = self.mt[Self::MM - 1] ^ (x >> 1) ^ MAG01[(x & 1) as usize];
            self.mti = 0;
        }
        let mut x = self.mt[self.mti];
        self.mti += 1;
        x ^= (x >> 29) & 0x5555555555555555;
        x ^= (x << 17) & 0x71D67FFFEDA60000;
        x ^= (x << 37) & 0xFFF7EEE000000000;
        x ^= x >> 43;
        x
    }

    /// Uniform float in [0.0, 1.0) with 53 bits of precision.
    pub fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

pub fn advance_rng_unit(rng_state: &mut u64) -> f64 {
    let mut rng = Mt19937_64::new(*rng_state);
    let r = rng.next_f64_unit();
    *rng_state = rng.next_u64();
    r
}

#[derive(Clone)]
pub struct TruncatedDist {
    pub keep: usize,
    pub ids: [i32; 256],
    pub probs: [f64; 256],
}

impl Default for TruncatedDist {
    fn default() -> Self {
        Self {
            keep: 0,
            ids: [0; 256],
            probs: [0.0; 256],
        }
    }
}

impl TruncatedDist {
    pub fn prob_of(&self, tok: i32) -> f64 {
        for i in 0..self.keep {
            if self.ids[i] == tok {
                return self.probs[i];
            }
        }
        0.0
    }

    pub fn sample(&self, rng_state: &mut u64) -> i32 {
        if self.keep == 0 {
            return 0;
        }
        let r = advance_rng_unit(rng_state);
        let mut c = 0.0;
        for i in 0..self.keep {
            c += self.probs[i];
            if r <= c {
                return self.ids[i];
            }
        }
        self.ids[self.keep - 1]
    }
}

pub fn build_truncated_dist(cands: &[LogitCand], sp: &SampleParams) -> TruncatedDist {
    let mut d = TruncatedDist::default();
    if cands.is_empty() {
        return d;
    }
    let req_k = if sp.top_k > 0 { sp.top_k as usize } else { 64 };
    let k = req_k.min(cands.len()).min(256).max(1);
    let mx = cands[0].val as f64;
    let temp = (sp.temperature as f64).max(1e-7);

    let mut sum = 0.0;
    for i in 0..k {
        d.ids[i] = cands[i].idx;
        let p = ((cands[i].val as f64 - mx) / temp).exp();
        d.probs[i] = p;
        sum += p;
    }
    if sum > 0.0 && sum.is_finite() {
        for i in 0..k {
            d.probs[i] /= sum;
        }
    } else {
        d.probs[0] = 1.0;
        for i in 1..k {
            d.probs[i] = 0.0;
        }
    }

    let mut keep = k;
    if sp.top_p < 1.0 {
        let mut c = 0.0;
        let mut k2 = 0;
        let tp = sp.top_p as f64;
        while k2 < keep {
            c += d.probs[k2];
            k2 += 1;
            if c >= tp {
                break;
            }
        }
        keep = k2.max(1);
    }
    d.keep = keep;

    let mut z = 0.0;
    for i in 0..keep {
        z += d.probs[i];
    }
    if z > 0.0 && z.is_finite() {
        for i in 0..keep {
            d.probs[i] /= z;
        }
    } else {
        d.probs[0] = 1.0;
        for i in 1..keep {
            d.probs[i] = 0.0;
        }
    }
    d
}

pub fn sample_top256(cands: &[LogitCand], sp: &SampleParams, rng_state: &mut u64) -> i32 {
    if cands.is_empty() {
        return 0;
    }
    if sp.temperature <= 0.0 {
        return cands[0].idx;
    }
    let dist = build_truncated_dist(cands, sp);
    dist.sample(rng_state)
}

pub fn sample_logits(logits: &[f32], sp: &SampleParams, rng_state: &mut u64) -> i32 {
    if logits.is_empty() {
        return 0;
    }
    if sp.temperature <= 0.0 {
        let mut best_id = 0i32;
        let mut best_val = logits[0];
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best_id = i as i32;
            }
        }
        return best_id;
    }
    let req_k = if sp.top_k > 0 { sp.top_k as usize } else { 64 };
    let k = req_k.min(logits.len()).min(256).max(1);
    let mut top: Vec<LogitCand> = Vec::with_capacity(k);
    for (i, &v) in logits.iter().enumerate() {
        let fv = if v.is_finite() { v } else { f32::NEG_INFINITY };
        if top.len() == k && fv <= top[k - 1].val {
            continue;
        }
        let cand = LogitCand {
            val: fv,
            idx: i as i32,
        };
        let pos = top.partition_point(|x: &LogitCand| {
            x.val > cand.val || (x.val == cand.val && x.idx < cand.idx)
        });
        if top.len() < k {
            top.insert(pos, cand);
        } else if pos < k {
            top.pop();
            top.insert(pos, cand);
        }
    }
    sample_top256(&top, sp, rng_state)
}

pub struct LkmVerifyOutcome {
    pub accepted: usize,
    pub replacement_tok: Option<i32>,
}

/// Exact lossless speculative verification over `k_draft` draft steps (`target_rows.len() == k_draft + 1`).
/// Supports both greedy (`temperature <= 0`) and stochastic Leviathan-Kalman-Matias rejection + residual sampling.
pub fn lkm_verify_drafts(
    drafts: &[i32],
    draft_dists: &[TruncatedDist],
    target_rows: &[&[LogitCand]],
    sp: &SampleParams,
    rng_state: &mut u64,
) -> LkmVerifyOutcome {
    let k_draft = drafts.len();
    debug_assert!(target_rows.len() >= k_draft + 1);

    let mut accepted = 0usize;
    let mut replacement_tok = None;

    for d in 0..k_draft {
        let row_cands = target_rows[d];
        if sp.temperature <= 0.0 {
            let t_pred = row_cands[0].idx;
            if drafts[d] == t_pred {
                accepted += 1;
            } else {
                replacement_tok = Some(t_pred);
                break;
            }
        } else {
            let p_dist = build_truncated_dist(row_cands, sp);
            let q_x = draft_dists[d].prob_of(drafts[d]);
            let p_x = p_dist.prob_of(drafts[d]);
            if p_x >= q_x && q_x > 0.0 {
                accepted += 1;
            } else {
                let u = advance_rng_unit(rng_state);
                if q_x > 0.0 && u < (p_x / q_x) {
                    accepted += 1;
                } else {
                    let mut res_probs = [0.0f64; 256];
                    let mut res_sum = 0.0f64;
                    for i in 0..p_dist.keep {
                        let diff = p_dist.probs[i] - draft_dists[d].prob_of(p_dist.ids[i]);
                        let r = if diff > 0.0 { diff } else { 0.0 };
                        res_probs[i] = r;
                        res_sum += r;
                    }
                    let tok = if res_sum > 0.0 {
                        let rv = advance_rng_unit(rng_state) * res_sum;
                        let mut acc = 0.0;
                        let mut chosen = p_dist.ids[p_dist.keep - 1];
                        for i in 0..p_dist.keep {
                            acc += res_probs[i];
                            if rv <= acc {
                                chosen = p_dist.ids[i];
                                break;
                            }
                        }
                        chosen
                    } else {
                        p_dist.sample(rng_state)
                    };
                    replacement_tok = Some(tok);
                    break;
                }
            }
        }
    }

    if accepted == k_draft {
        replacement_tok = Some(sample_top256(target_rows[k_draft], sp, rng_state));
    }

    LkmVerifyOutcome {
        accepted,
        replacement_tok,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lkm_rejection_sampling_preserves_target_distribution() {
        // Verify empirically over 50k trials that draft q + LKM rejection produces target p exactly!
        let p_cands = [
            LogitCand { val: 2.0, idx: 10 },
            LogitCand { val: 1.0, idx: 20 },
            LogitCand { val: 0.0, idx: 30 },
        ];
        let q_cands = [
            LogitCand { val: 0.2, idx: 10 },
            LogitCand { val: 2.5, idx: 20 },
            LogitCand { val: 0.5, idx: 40 },
        ];
        let sp = SampleParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 64,
            seed: 12345,
        };
        let p_dist = build_truncated_dist(&p_cands, &sp);
        let q_dist = build_truncated_dist(&q_cands, &sp);
        let bonus = [LogitCand { val: 1.0, idx: 99 }];

        let mut counts = [0usize; 3]; // 10, 20, 30
        let trials = 50_000usize;
        let mut rng = 777u64;

        for _ in 0..trials {
            let draft_tok = q_dist.sample(&mut rng);
            let out = lkm_verify_drafts(
                &[draft_tok],
                std::slice::from_ref(&q_dist),
                &[&p_cands, &bonus],
                &sp,
                &mut rng,
            );
            let final_tok = if out.accepted == 1 {
                draft_tok
            } else {
                out.replacement_tok.unwrap()
            };
            match final_tok {
                10 => counts[0] += 1,
                20 => counts[1] += 1,
                30 => counts[2] += 1,
                other => panic!("unexpected token {other}"),
            }
        }

        for (i, &c) in counts.iter().enumerate() {
            let emp = c as f64 / trials as f64;
            let expected = p_dist.probs[i];
            assert!(
                (emp - expected).abs() < 0.01,
                "idx={i}: emp={emp:.4} vs expected={expected:.4}"
            );
        }
    }
}
