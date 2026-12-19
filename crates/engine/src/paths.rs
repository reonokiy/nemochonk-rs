//! Path auto-detection helpers for `tekken.json`, companion MTP `.strata`, and `.routing.json`.

use std::path::{Path, PathBuf};

pub fn resolve_tekken_path(
    model_path: &str,
    manifest_tekken: &str,
    user_tekken: &str,
) -> String {
    if !user_tekken.is_empty() {
        return user_tekken.to_string();
    }
    let dir = Path::new(model_path).parent().unwrap_or_else(|| Path::new(""));
    if !manifest_tekken.is_empty() {
        let p1 = dir.join(manifest_tekken);
        if p1.is_file() {
            return p1.to_string_lossy().into_owned();
        }
    }
    let p2 = dir.join("tekken.json");
    if p2.is_file() {
        return p2.to_string_lossy().into_owned();
    }
    String::new()
}

fn push_unique_existing(cands: &mut Vec<String>, p: PathBuf) {
    if p.is_file() {
        let s = p.to_string_lossy().into_owned();
        if !cands.contains(&s) {
            cands.push(s);
        }
    }
}

pub fn candidate_mtp_paths(strata_path: &str) -> Vec<String> {
    let p = Path::new(strata_path);
    let dir = p.parent().unwrap_or_else(|| Path::new(""));
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let mut cands = Vec::new();
    push_unique_existing(&mut cands, dir.join(format!("{stem}_mtp.strata")));
    push_unique_existing(&mut cands, dir.join(format!("{stem}-mtp.strata")));
    if let Some(dash_s) = stem.rfind("-s") {
        if dash_s > 0 {
            let prefix = &stem[..dash_s];
            let suffix = &stem[dash_s..];
            push_unique_existing(&mut cands, dir.join(format!("{prefix}-mtp{suffix}.strata")));
            push_unique_existing(&mut cands, dir.join(format!("{prefix}-mtp-s2k.strata")));
            push_unique_existing(&mut cands, dir.join(format!("{prefix}-mtp.strata")));
        }
    }
    push_unique_existing(&mut cands, dir.join("nemochonk-nano-mtp-s2k.strata"));
    cands
}

pub fn candidate_routing_paths(strata_path: &str) -> Vec<String> {
    let p = Path::new(strata_path);
    let dir = p.parent().unwrap_or_else(|| Path::new(""));
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let mut cands = Vec::new();
    push_unique_existing(&mut cands, dir.join(format!("{stem}.routing.json")));
    if let Some(dash_s) = stem.rfind("-s") {
        if dash_s > 0 {
            let prefix = &stem[..dash_s];
            push_unique_existing(&mut cands, dir.join(format!("{prefix}.routing.json")));
        }
    }
    push_unique_existing(&mut cands, dir.join("nemochonk-nano.routing.json"));
    cands
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_candidate_detection_against_real_packs() {
        let packs_dir = std::env::var("STRATA_PACKS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../packs/nemochonk-nano")
            });
        let model = packs_dir.join("nemochonk-nano-s2k.strata");
        if model.exists() {
            let model_str = model.to_string_lossy();
            let mtps = candidate_mtp_paths(&model_str);
            assert!(
                mtps.iter().any(|p| p.ends_with("nemochonk-nano-mtp-s2k.strata")),
                "mtps={mtps:?}"
            );
            let rps = candidate_routing_paths(&model_str);
            assert!(
                rps.iter().any(|p| p.ends_with("nemochonk-nano.routing.json")),
                "rps={rps:?}"
            );
            let tk = resolve_tekken_path(&model_str, "tekken.json", "");
            assert!(tk.ends_with("tekken.json"), "tk={tk}");
        }
        let tiny = packs_dir.join("tiny_test.strata");
        if tiny.exists() {
            let tiny_str = tiny.to_string_lossy();
            let mtps = candidate_mtp_paths(&tiny_str);
            assert!(
                mtps.iter().any(|p| p.ends_with("tiny_test_mtp.strata")),
                "tiny mtps={mtps:?}"
            );
        }
    }
}
