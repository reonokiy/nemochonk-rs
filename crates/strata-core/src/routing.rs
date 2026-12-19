//! MoE routing frequency profile (`nemochonk_routing_profile_v1`) I/O
//! matching `load_routing_profile_file` and `save_routing_profile` in `nemo_engine.hip.cpp`.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::json::{json_escape, json_parse};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutingProfile {
    pub format: String,
    pub arch: String,
    pub n_moe_layers: usize,
    pub n_experts: usize,
    pub topk: usize,
    pub total_tokens: u64,
    pub total_routed: u64,
    pub counts: Vec<Vec<u64>>,
}

impl RoutingProfile {
    pub fn validate_dims(&self, expected_moe: usize, expected_exp: usize) -> Result<(), String> {
        if self.counts.len() != expected_moe {
            return Err(format!(
                "Routing profile n_moe_layers mismatch ({} vs {})",
                self.counts.len(),
                expected_moe
            ));
        }
        for (m, row) in self.counts.iter().enumerate() {
            if row.len() != expected_exp {
                return Err(format!(
                    "Routing profile n_experts mismatch at layer {m} ({} vs {})",
                    row.len(),
                    expected_exp
                ));
            }
        }
        Ok(())
    }
}

pub fn load_routing_profile<P: AsRef<Path>>(path: P) -> Result<RoutingProfile, String> {
    let p = path.as_ref();
    let text = fs::read_to_string(p)
        .map_err(|e| format!("Cannot open routing profile {}: {e}", p.display()))?;
    let root = json_parse(&text)
        .map_err(|e| format!("Invalid JSON in routing profile {}: {e}", p.display()))?;

    let jc = root
        .get("counts")
        .ok_or_else(|| format!("Routing profile missing 'counts' array: {}", p.display()))?;
    let rows = jc
        .as_arr()
        .map_err(|_| format!("Routing profile 'counts' is not an array: {}", p.display()))?;

    let mut counts = Vec::with_capacity(rows.len());
    let mut expected_cols: Option<usize> = None;
    let mut sum_routed = 0u64;
    for (m, row_val) in rows.iter().enumerate() {
        let row_arr = row_val.as_arr().map_err(|_| {
            format!(
                "Routing profile layer {m} is not an array in {}",
                p.display()
            )
        })?;
        if let Some(cols) = expected_cols {
            if row_arr.len() != cols {
                return Err(format!(
                    "Routing profile n_experts mismatch at layer {m} ({} vs {cols}) in {}",
                    row_arr.len(),
                    p.display()
                ));
            }
        } else {
            expected_cols = Some(row_arr.len());
        }
        let mut row = Vec::with_capacity(row_arr.len());
        for cell in row_arr {
            let v = cell.as_i64()?;
            let c = if v > 0 { v as u64 } else { 0u64 };
            sum_routed += c;
            row.push(c);
        }
        counts.push(row);
    }

    let format = root
        .get("format")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("nemochonk_routing_profile_v1")
        .to_string();
    let arch = root
        .get("arch")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("")
        .to_string();
    let n_moe_layers = root
        .get("n_moe_layers")
        .and_then(|v| v.as_u64().ok())
        .map(|v| v as usize)
        .unwrap_or(counts.len());
    let n_experts = root
        .get("n_experts")
        .and_then(|v| v.as_u64().ok())
        .map(|v| v as usize)
        .unwrap_or_else(|| expected_cols.unwrap_or(0));
    let topk = root
        .get("topk")
        .and_then(|v| v.as_u64().ok())
        .map(|v| v as usize)
        .unwrap_or(0);
    let total_tokens = root
        .get("total_tokens")
        .and_then(|v| v.as_u64().ok())
        .unwrap_or(0);
    let total_routed = root
        .get("total_routed")
        .and_then(|v| v.as_u64().ok())
        .unwrap_or(sum_routed);

    Ok(RoutingProfile {
        format,
        arch,
        n_moe_layers,
        n_experts,
        topk,
        total_tokens,
        total_routed,
        counts,
    })
}

pub fn load_routing_profile_checked<P: AsRef<Path>>(
    path: P,
    expected_moe: usize,
    expected_exp: usize,
) -> Result<RoutingProfile, String> {
    let prof = load_routing_profile(path.as_ref())?;
    prof.validate_dims(expected_moe, expected_exp)
        .map_err(|e| format!("{e} in {}", path.as_ref().display()))?;
    Ok(prof)
}

pub fn save_routing_profile<P: AsRef<Path>>(
    path: P,
    profile: &RoutingProfile,
) -> Result<(), String> {
    if profile.counts.is_empty() {
        return Err("Routing profile has empty counts".to_string());
    }
    let mut total_routed = 0u64;
    for row in &profile.counts {
        for &v in row {
            total_routed += v;
        }
    }
    let fmt = if profile.format.is_empty() {
        "nemochonk_routing_profile_v1"
    } else {
        profile.format.as_str()
    };
    let n_moe_layers = if profile.n_moe_layers != 0 {
        profile.n_moe_layers
    } else {
        profile.counts.len()
    };
    let n_experts = if profile.n_experts != 0 {
        profile.n_experts
    } else {
        profile.counts.first().map_or(0, |r| r.len())
    };

    let mut out = String::with_capacity(profile.counts.len() * n_experts * 4 + 256);
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"format\": {},", json_escape(fmt));
    let _ = writeln!(out, "  \"arch\": {},", json_escape(&profile.arch));
    let _ = writeln!(out, "  \"n_moe_layers\": {n_moe_layers},");
    let _ = writeln!(out, "  \"n_experts\": {n_experts},");
    let _ = writeln!(out, "  \"topk\": {},", profile.topk);
    let _ = writeln!(out, "  \"total_tokens\": {},", profile.total_tokens);
    let _ = writeln!(out, "  \"total_routed\": {total_routed},");
    let _ = writeln!(out, "  \"counts\": [");
    for (m, row) in profile.counts.iter().enumerate() {
        out.push_str("    [");
        for (e, &v) in row.iter().enumerate() {
            if e > 0 {
                out.push(',');
            }
            let _ = write!(out, "{v}");
        }
        out.push(']');
        if m + 1 < profile.counts.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n}\n");

    let p = path.as_ref();
    fs::write(p, out.as_bytes())
        .map_err(|e| format!("Failed writing routing profile {}: {e}", p.display()))
}
