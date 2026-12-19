//! Joint Target + 100%-GPU MTP hot-expert VRAM placement planner.
//!
//! Allocates 100% of MTP experts into GPU VRAM first (falling back to hot-ranked
//! if VRAM budget is smaller than total MTP expert size), then fills remaining
//! VRAM budget with globally hot-ranked Target experts.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertOrder {
    Auto,
    Profile,
    ProfileLayer,
    Linear,
}

impl ExpertOrder {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "" | "auto" => Ok(Self::Auto),
            "profile" => Ok(Self::Profile),
            "profile-layer" => Ok(Self::ProfileLayer),
            "linear" => Ok(Self::Linear),
            other => Err(format!(
                "Invalid --expert-order '{other}' (expected auto|profile|profile-layer|linear)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Profile => "profile",
            Self::ProfileLayer => "profile-layer",
            Self::Linear => "linear",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ExpertFootprint {
    pub body_bytes: u64,
}

#[inline]
pub fn align64(n: u64) -> u64 {
    (n + 63) & !63u64
}

pub struct PlacementRequest<'a> {
    pub exp_budget_bytes: u64,
    pub gpu_experts_per_layer: i32,
    pub mtp_gpu_experts: i32,
    pub order: ExpertOrder,
    pub target_moe_layers: usize,
    pub n_experts_per_layer: usize,
    pub target_dir: &'a [ExpertFootprint],
    pub target_profile: Option<&'a [Vec<u64>]>,
    pub mtp_moe_layers: usize,
    pub mtp_n_experts: usize,
    pub mtp_dir: &'a [ExpertFootprint],
}

#[derive(Debug, Clone)]
pub struct PlacementPlan {
    pub target_gpu_mask: Vec<Vec<bool>>,
    pub mtp_gpu_mask: Vec<Vec<bool>>,
    pub target_gpu_total: usize,
    pub mtp_gpu_total: usize,
    pub arena_bytes: u64,
    pub placement_label: String,
}

pub fn plan_joint_vram_placement(req: &PlacementRequest<'_>) -> PlacementPlan {
    let mut target_mask = vec![vec![false; req.n_experts_per_layer]; req.target_moe_layers];
    let mut mtp_mask = vec![vec![false; req.mtp_n_experts]; req.mtp_moe_layers];
    let mut arena_bytes = 0u64;
    let mut mtp_gpu_total = 0usize;
    let mut target_gpu_total = 0usize;

    let budget = req.exp_budget_bytes;

    // Step 1: Place MTP experts in GPU VRAM first:
    // - explicit mtp_gpu_experts >= 0 honors 0..=mtp_n_experts
    // - auto (< 0): place up to all mtp_n_experts (budget guard below stops at budget)
    if req.mtp_moe_layers > 0 && req.mtp_n_experts > 0 && !req.mtp_dir.is_empty() {
        let mtp_limit = if req.mtp_gpu_experts >= 0 {
            (req.mtp_gpu_experts as usize).min(req.mtp_n_experts)
        } else {
            req.mtp_n_experts
        };

        if mtp_limit > 0 {
            let mut order_e: Vec<usize> = (0..req.mtp_n_experts).collect();
            if let Some(prof) = req.target_profile.filter(|p| {
                req.order != ExpertOrder::Linear
                    && req.n_experts_per_layer == req.mtp_n_experts
                    && !p.is_empty()
            }) {
                let mut agg = vec![0u64; req.mtp_n_experts];
                for row in prof {
                    for (e, &c) in row.iter().enumerate() {
                        agg[e] = agg[e].saturating_add(c);
                    }
                }
                order_e.sort_by(|&a, &b| agg[b].cmp(&agg[a]).then(a.cmp(&b)));
            }

            'mtp_loop: for e in order_e.into_iter().take(mtp_limit) {
                for l in 0..req.mtp_moe_layers {
                    let eb = align64(req.mtp_dir[l * req.mtp_n_experts + e].body_bytes);
                    if arena_bytes + eb <= budget {
                        mtp_mask[l][e] = true;
                        arena_bytes += eb;
                        mtp_gpu_total += 1;
                    } else {
                        break 'mtp_loop;
                    }
                }
            }
        }
    }

    // Step 2: Fill remaining VRAM budget with Target experts
    let mut placement_label = "linear".to_string();
    if req.target_moe_layers > 0 && req.n_experts_per_layer > 0 && !req.target_dir.is_empty() {
        let rem_budget = budget.saturating_sub(arena_bytes);
        let one_exp_bytes = align64(req.target_dir[0].body_bytes);
        let prof = req.target_profile.filter(|_| req.order != ExpertOrder::Linear);

        if prof.is_none() || req.order == ExpertOrder::Linear {
            let gpu_per_layer = if req.gpu_experts_per_layer >= 0 {
                (req.gpu_experts_per_layer as usize).min(req.n_experts_per_layer)
            } else if one_exp_bytes > 0 {
                let max_gpu_experts = (rem_budget / one_exp_bytes) as usize;
                (max_gpu_experts / req.target_moe_layers).min(req.n_experts_per_layer)
            } else {
                0
            };
            for m in 0..req.target_moe_layers {
                for e in 0..gpu_per_layer {
                    let eb = align64(req.target_dir[m * req.n_experts_per_layer + e].body_bytes);
                    if req.gpu_experts_per_layer < 0 && arena_bytes + eb > budget {
                        break;
                    }
                    target_mask[m][e] = true;
                    arena_bytes += eb;
                    target_gpu_total += 1;
                }
            }
            placement_label = "linear".to_string();
        } else if req.order == ExpertOrder::ProfileLayer {
            let prof = prof.unwrap();
            let gpu_per_layer = if req.gpu_experts_per_layer >= 0 {
                (req.gpu_experts_per_layer as usize).min(req.n_experts_per_layer)
            } else if one_exp_bytes > 0 {
                let max_gpu_experts = (rem_budget / one_exp_bytes) as usize;
                (max_gpu_experts / req.target_moe_layers).min(req.n_experts_per_layer)
            } else {
                0
            };
            let mut leftovers: Vec<(usize, usize)> = Vec::new();
            for m in 0..req.target_moe_layers {
                let mut ids: Vec<usize> = (0..req.n_experts_per_layer).collect();
                ids.sort_by(|&a, &b| prof[m][b].cmp(&prof[m][a]));
                for &e in ids.iter().take(gpu_per_layer) {
                    let eb = align64(req.target_dir[m * req.n_experts_per_layer + e].body_bytes);
                    if req.gpu_experts_per_layer < 0 && arena_bytes + eb > budget {
                        break;
                    }
                    target_mask[m][e] = true;
                    arena_bytes += eb;
                    target_gpu_total += 1;
                }
                if req.gpu_experts_per_layer < 0 && gpu_per_layer < req.n_experts_per_layer {
                    leftovers.push((m, ids[gpu_per_layer]));
                }
            }
            if req.gpu_experts_per_layer < 0 && !leftovers.is_empty() {
                leftovers.sort_by(|&(ma, ea), &(mb, eb)| prof[mb][eb].cmp(&prof[ma][ea]));
                for (m, e) in leftovers {
                    let eb = align64(req.target_dir[m * req.n_experts_per_layer + e].body_bytes);
                    if arena_bytes + eb <= budget {
                        target_mask[m][e] = true;
                        arena_bytes += eb;
                        target_gpu_total += 1;
                    }
                }
            }
            placement_label = "profile-layer".to_string();
        } else {
            // Global hot-frequency ranking across all (moe_layer, expert_id) pairs
            let prof = prof.unwrap();
            let mut pairs: Vec<(u64, usize, usize)> =
                Vec::with_capacity(req.target_moe_layers * req.n_experts_per_layer);
            for m in 0..req.target_moe_layers {
                for e in 0..req.n_experts_per_layer {
                    pairs.push((prof[m][e], m, e));
                }
            }
            pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

            let max_cnt = if req.gpu_experts_per_layer >= 0 {
                (req.gpu_experts_per_layer as usize).min(req.n_experts_per_layer)
                    * req.target_moe_layers
            } else {
                pairs.len()
            };

            for &(_, m, e) in &pairs {
                if target_gpu_total >= max_cnt {
                    break;
                }
                let eb = align64(req.target_dir[m * req.n_experts_per_layer + e].body_bytes);
                if req.gpu_experts_per_layer < 0 && arena_bytes + eb > budget {
                    continue;
                }
                target_mask[m][e] = true;
                arena_bytes += eb;
                target_gpu_total += 1;
            }
            placement_label = "profile".to_string();
        }
    }

    PlacementPlan {
        target_gpu_mask: target_mask,
        mtp_gpu_mask: mtp_mask,
        target_gpu_total,
        mtp_gpu_total,
        arena_bytes,
        placement_label,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_joint_mtp_100_percent_first_then_hot_target() {
        let target_dir = vec![ExpertFootprint { body_bytes: 1_000_000 }; 28 * 512];
        let mtp_dir = vec![ExpertFootprint { body_bytes: 1_720_000 }; 512]; // ~880 MB
        let mut prof = vec![vec![10u64; 512]; 28];
        for m in 0..28 {
            for e in 0..100 {
                prof[m][e] = 10_000 - e as u64;
            }
        }
        // Suppose 10.5 GiB available for experts after trunk + 256 MB reserve
        let budget = 10_500_000_000u64;
        let plan = plan_joint_vram_placement(&PlacementRequest {
            exp_budget_bytes: budget,
            gpu_experts_per_layer: -1,
            mtp_gpu_experts: -1,
            order: ExpertOrder::Auto,
            target_moe_layers: 28,
            n_experts_per_layer: 512,
            target_dir: &target_dir,
            target_profile: Some(&prof),
            mtp_moe_layers: 1,
            mtp_n_experts: 512,
            mtp_dir: &mtp_dir,
        });
        assert_eq!(plan.mtp_gpu_total, 512, "auto always puts 100% of MTP experts (up to budget) on GPU first");
        assert!(plan.arena_bytes <= budget);
        assert!(plan.target_gpu_total > 9500);
        // Verify hot experts are prioritized
        assert!(plan.mtp_gpu_mask[0][0]);
        assert!(plan.target_gpu_mask[0][0]);
        assert!(plan.target_gpu_mask[27][99]);

        // Under tight budget (< mtp_total), auto fits as many hot MTP experts as fit in budget
        let tight_plan = plan_joint_vram_placement(&PlacementRequest {
            exp_budget_bytes: 400_000_000,
            gpu_experts_per_layer: -1,
            mtp_gpu_experts: -1,
            order: ExpertOrder::Auto,
            target_moe_layers: 28,
            n_experts_per_layer: 512,
            target_dir: &target_dir,
            target_profile: Some(&prof),
            mtp_moe_layers: 1,
            mtp_n_experts: 512,
            mtp_dir: &mtp_dir,
        });
        assert!(tight_plan.mtp_gpu_total > 0 && tight_plan.mtp_gpu_total < 512);
        assert!(tight_plan.arena_bytes <= 400_000_000);
        assert!(tight_plan.mtp_gpu_mask[0][0]);
        assert!(!tight_plan.mtp_gpu_mask[0][511]);

        // When target + mtp all fit in budget, auto places 100% (512) of MTP experts
        let fit_plan = plan_joint_vram_placement(&PlacementRequest {
            exp_budget_bytes: 20_000_000_000,
            gpu_experts_per_layer: -1,
            mtp_gpu_experts: -1,
            order: ExpertOrder::Auto,
            target_moe_layers: 28,
            n_experts_per_layer: 512,
            target_dir: &target_dir,
            target_profile: Some(&prof),
            mtp_moe_layers: 1,
            mtp_n_experts: 512,
            mtp_dir: &mtp_dir,
        });
        assert_eq!(fit_plan.mtp_gpu_total, 512);

        // Explicit --mtp-gpu-experts honors requested count
        let exp_plan = plan_joint_vram_placement(&PlacementRequest {
            exp_budget_bytes: budget,
            gpu_experts_per_layer: -1,
            mtp_gpu_experts: 512,
            order: ExpertOrder::Auto,
            target_moe_layers: 28,
            n_experts_per_layer: 512,
            target_dir: &target_dir,
            target_profile: Some(&prof),
            mtp_moe_layers: 1,
            mtp_n_experts: 512,
            mtp_dir: &mtp_dir,
        });
        assert_eq!(exp_plan.mtp_gpu_total, 512);
        let zero_plan = plan_joint_vram_placement(&PlacementRequest {
            exp_budget_bytes: budget,
            gpu_experts_per_layer: -1,
            mtp_gpu_experts: 0,
            order: ExpertOrder::Auto,
            target_moe_layers: 28,
            n_experts_per_layer: 512,
            target_dir: &target_dir,
            target_profile: Some(&prof),
            mtp_moe_layers: 1,
            mtp_n_experts: 512,
            mtp_dir: &mtp_dir,
        });
        assert_eq!(zero_plan.mtp_gpu_total, 0);
    }
}
