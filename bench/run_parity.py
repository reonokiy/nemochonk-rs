#!/usr/bin/env python3
"""Parity verification suite for nemochonk-rs vs strata-nemochonk."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import common  # noqa: E402

TINY_PROMPTS: List[Tuple[str, List[int]]] = [
    ("p4", [1, 17, 42, 99]),
    ("p8", [1, 17, 42, 99, 200, 311, 15, 480]),
]

TINY_P16 = [(i * 17 + 1) % 500 for i in range(16)]
TINY_P40 = [(i * 17 + 1) % 500 for i in range(40)]

TINY_SAFE_ARGS = ["--max-ctx", "512", "--chunk", "64", "--vram-reserve-mb", "256"]


def _tiny_models(include_mxfp4: bool) -> List[Dict[str, Any]]:
    models = [
        {
            "name": "tiny_s2k_mtp",
            "path": common.TINY_S2K,
            "vocab": 512,
            "expect_fmt": "S2_K",
            "has_mtp": True,
        },
        {
            "name": "tiny_s3k",
            "path": common.TINY_S3K,
            "vocab": 512,
            "expect_fmt": "S3_K",
            "has_mtp": False,
        },
        {
            "name": "tiny_s8k",
            "path": common.TINY_S8K,
            "vocab": 512,
            "expect_fmt": "S8_K",
            "has_mtp": False,
        },
    ]
    if include_mxfp4:
        models.append(
            {
                "name": "tiny_mxfp4",
                "path": common.TINY_MXFP4,
                "vocab": 512,
                "expect_fmt": "MXFP4",
                "has_mtp": False,
            }
        )
    return models


def _logit_cases(include_mxfp4: bool) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for m in _tiny_models(include_mxfp4):
        p8 = TINY_PROMPTS[1][1]
        cases.append(
            {
                "case_id": f"{m['name']}_gpu_auto",
                "model_name": m["name"],
                "model_path": m["path"],
                "vocab": m["vocab"],
                "tokens": p8,
                "extra_args": list(TINY_SAFE_ARGS),
            }
        )
        cases.append(
            {
                "case_id": f"{m['name']}_hybrid_gpu4",
                "model_name": m["name"],
                "model_path": m["path"],
                "vocab": m["vocab"],
                "tokens": p8,
                "extra_args": [*TINY_SAFE_ARGS, "--gpu-experts", "4"],
            }
        )
        if m["name"] == "tiny_s2k_mtp":
            cases.append(
                {
                    "case_id": f"{m['name']}_cpu0",
                    "model_name": m["name"],
                    "model_path": m["path"],
                    "vocab": m["vocab"],
                    "tokens": p8,
                    "extra_args": [*TINY_SAFE_ARGS, "--gpu-experts", "0"],
                }
            )
        for plen_tag, ptoks in [("p16", TINY_P16), ("p40", TINY_P40)]:
            cases.append(
                {
                    "case_id": f"{m['name']}_{plen_tag}_gpu_auto",
                    "model_name": m["name"],
                    "model_path": m["path"],
                    "vocab": m["vocab"],
                    "tokens": ptoks,
                    "extra_args": list(TINY_SAFE_ARGS),
                }
            )
            cases.append(
                {
                    "case_id": f"{m['name']}_{plen_tag}_hybrid_gpu4",
                    "model_name": m["name"],
                    "model_path": m["path"],
                    "vocab": m["vocab"],
                    "tokens": ptoks,
                    "extra_args": [*TINY_SAFE_ARGS, "--gpu-experts", "4"],
                }
            )
    return cases


def _greedy_cases(include_mxfp4: bool) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for m in _tiny_models(include_mxfp4):
        configs: List[Tuple[str, List[str], List[str]]] = [
            ("gpu_auto", list(TINY_SAFE_ARGS), list(TINY_SAFE_ARGS)),
            ("hybrid_gpu4", [*TINY_SAFE_ARGS, "--gpu-experts", "4"], [*TINY_SAFE_ARGS, "--gpu-experts", "4"]),
        ]
        if m["has_mtp"]:
            configs = [
                ("nomtp_gpu_auto", [*TINY_SAFE_ARGS, "--no-mtp"], [*TINY_SAFE_ARGS, "--no-mtp"]),
                ("nomtp_hybrid_gpu4", [*TINY_SAFE_ARGS, "--no-mtp", "--gpu-experts", "4"], [*TINY_SAFE_ARGS, "--no-mtp", "--gpu-experts", "4"]),
                ("mtp_fullvocab_gpu_auto", list(TINY_SAFE_ARGS), [*TINY_SAFE_ARGS, "--full-mtp-vocab"]),
                ("mtp_shortlist_gpu_auto", list(TINY_SAFE_ARGS), list(TINY_SAFE_ARGS)),
                ("mtp_shortlist_hybrid_gpu4", [*TINY_SAFE_ARGS, "--gpu-experts", "4"], [*TINY_SAFE_ARGS, "--gpu-experts", "4"]),
            ]
        for cfg_name, cpp_args, rs_args in configs:
            cases.append(
                {
                    "case_id": f"{m['name']}_{cfg_name}",
                    "model_name": m["name"],
                    "model_path": m["path"],
                    "cpp_args": cpp_args,
                    "rs_args": rs_args,
                    "prompts": TINY_PROMPTS,
                    "max_new": 16,
                }
            )
    return cases


def save_reference(ref_dir: Path, include_mxfp4: bool) -> Dict[str, Any]:
    ref_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "info": {}, "tok": [], "logits": {}, "greedy": {}}

    # 1. Info
    for p in [common.TINY_S2K, common.TINY_MTP, common.TINY_S3K, common.TINY_S8K]:
        summary["info"][p.name] = common.query_info(common.CPP_BIN, p)

    # 2. Tokenizer
    resolved_prompts = common.resolve_bench_prompts(common.CPP_BIN)
    summary["tok"] = [
        {
            "name": rp["name"],
            "prompt": rp["prompt"],
            "system": rp.get("system", ""),
            "chat": rp["chat"],
            "reasoning_effort": rp["reasoning_effort"],
            "token_ids": rp["token_ids"],
        }
        for rp in resolved_prompts
    ]

    # 3. Logits dumps
    for lc in _logit_cases(include_mxfp4):
        out_f32 = ref_dir / f"{lc['case_id']}.f32"
        common.run_logits_dump(
            common.CPP_BIN,
            lc["model_path"],
            lc["tokens"],
            out_f32,
            lc["extra_args"],
            all_logits=True,
        )
        arr = common.read_f32_bin(out_f32)
        summary["logits"][lc["case_id"]] = {
            "file": out_f32.name,
            "n_floats": len(arr),
            "vocab": lc["vocab"],
            "tokens": lc["tokens"],
            "extra_args": lc["extra_args"],
        }

    # 4. Greedy tokens
    for gc in _greedy_cases(include_mxfp4):
        cmds = [f"GEN {gc['max_new']} temperature=0.0 " + ",".join(str(x) for x in toks) for _, toks in gc["prompts"]]
        res = common.run_serve_session(common.CPP_BIN, gc["model_path"], gc["cpp_args"], cmds, timeout=120)
        summary["greedy"][gc["case_id"]] = {
            pname: {
                "prompt": toks,
                "gen_tokens": g.tokens,
                "prefill_ms": g.prefill_ms,
                "decode_ms": g.decode_ms,
            }
            for (pname, toks), g in zip(gc["prompts"], res.gens)
        }

    manifest_path = ref_dir / "tiny_ref_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2))
    print(f"[save-ref] wrote tiny ground truth -> {manifest_path}")
    return summary


def run_tiny_parity(
    cos_threshold: float = 0.9995,
    include_mxfp4: bool = False,
    ref_dir: Optional[Path] = None,
) -> Tuple[bool, Dict[str, Any]]:
    if not common.CPP_BIN.is_file():
        raise FileNotFoundError(f"Missing C++ reference binary: {common.CPP_BIN}")
    if not common.RS_BIN.is_file():
        raise FileNotFoundError(f"Missing Rust binary: {common.RS_BIN}")

    report: Dict[str, Any] = {
        "cos_threshold": cos_threshold,
        "include_mxfp4": include_mxfp4,
        "info_checks": [],
        "tokenizer_checks": [],
        "logit_checks": [],
        "greedy_checks": [],
        "all_passed": False,
    }
    failures: List[str] = []

    print("=== [Parity 0/4] --info checks ===")
    for p in [common.TINY_S2K, common.TINY_MTP, common.TINY_S3K, common.TINY_S8K]:
        ref_info = common.query_info(common.CPP_BIN, p)
        try:
            rs_info = common.query_info(common.RS_BIN, p)
            mismatches = {
                k: (ref_info.get(k), rs_info.get(k))
                for k in ["arch", "format", "expert_fmt", "expert_xform", "trunk_xform", "blocks", "moe_layers", "experts", "dim", "vocab"]
                if ref_info.get(k) != rs_info.get(k)
            }
            ok = len(mismatches) == 0
        except Exception as ex:
            rs_info = {"error": str(ex)}
            mismatches = {"error": str(ex)}
            ok = False
        report["info_checks"].append({"model": p.name, "ok": ok, "mismatches": mismatches, "ref": ref_info, "rs": rs_info})
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] --info {p.name} mismatches={mismatches}")
        if not ok:
            failures.append(f"--info {p.name}: {mismatches}")

    print("\n=== [Parity 1/4] Tokenizer TOK + DEC checks (tekken.json) ===")
    cpp_prompts = common.resolve_bench_prompts(common.CPP_BIN)
    tok_cmds: List[str] = []
    for rp in cpp_prompts:
        payload: Dict[str, Any] = {
            "prompt": rp["prompt"],
            "chat": rp["chat"],
            "reasoning_effort": rp["reasoning_effort"],
        }
        if rp.get("system"):
            payload["system"] = rp["system"]
        tok_cmds.append("TOK " + json.dumps(payload))
    tok_cmds.append("TOK " + json.dumps({"prompt": "Hello world! 123 + 456 = ?", "chat": False}))
    try:
        cpp_raw_res = common.run_serve_session(
            common.CPP_BIN, common.TINY_S2K, TINY_SAFE_ARGS, [tok_cmds[-1]], timeout=60
        )
        cpp_all_ids = [rp["token_ids"] for rp in cpp_prompts] + [cpp_raw_res.ids_list[0]]
        rs_tok_res = common.run_serve_session(
            common.RS_BIN, common.TINY_S2K, TINY_SAFE_ARGS, tok_cmds, timeout=60
        )
        names = [rp["name"] for rp in cpp_prompts] + ["raw_hello"]
        for name, ref_ids, rs_ids in zip(names, cpp_all_ids, rs_tok_res.ids_list):
            ok = ref_ids == rs_ids
            first_diff = next((i for i, (a, b) in enumerate(zip(ref_ids, rs_ids)) if a != b), None)
            if ok is False and first_diff is None:
                first_diff = min(len(ref_ids), len(rs_ids))
            report["tokenizer_checks"].append(
                {"name": name, "ok": ok, "ref_len": len(ref_ids), "rs_len": len(rs_ids), "first_diff_idx": first_diff}
            )
            print(f"  [{'PASS' if ok else 'FAIL'}] TOK {name}: ref_len={len(ref_ids)} rs_len={len(rs_ids)} first_diff={first_diff}")
            if not ok:
                failures.append(f"TOK {name}: ref_len={len(ref_ids)} rs_len={len(rs_ids)} first_diff={first_diff}")
    except Exception as ex:
        report["tokenizer_checks"].append({"name": "tok_session", "ok": False, "error": str(ex)})
        print(f"  [FAIL] TOK session error: {ex}")
        failures.append(f"TOK session error: {ex}")

    print("\n=== [Parity 2/4] Logits Dump Parity (--all-logits, cos >= {:.4f}) ===".format(cos_threshold))
    with tempfile.TemporaryDirectory(prefix="nemochonk_parity_") as tmpd:
        td = Path(tmpd)
        for lc in _logit_cases(include_mxfp4):
            cid = lc["case_id"]
            ref_path = (ref_dir / f"{cid}.f32") if (ref_dir and (ref_dir / f"{cid}.f32").is_file()) else (td / f"{cid}_ref.f32")
            rs_path = td / f"{cid}_rs.f32"
            try:
                if not ref_path.is_file():
                    common.run_logits_dump(
                        common.CPP_BIN, lc["model_path"], lc["tokens"], ref_path, lc["extra_args"], all_logits=True
                    )
                common.run_logits_dump(
                    common.RS_BIN, lc["model_path"], lc["tokens"], rs_path, lc["extra_args"], all_logits=True
                )
                ref_arr = common.read_f32_bin(ref_path)
                rs_arr = common.read_f32_bin(rs_path)
                metrics = common.compare_logits(ref_arr, rs_arr, lc["vocab"])
                ok = (metrics["cos_sim"] >= cos_threshold) and (metrics["min_pos_cos_sim"] >= cos_threshold)
                report["logit_checks"].append({"case_id": cid, "ok": ok, "metrics": metrics})
                print(
                    f"  [{'PASS' if ok else 'FAIL'}] {cid}: cos={metrics['cos_sim']:.6f} "
                    f"min_pos_cos={metrics['min_pos_cos_sim']:.6f} max_abs={metrics['max_abs_diff']:.5f} "
                    f"argmax={metrics['argmax_matches']}/{metrics['n_positions']} "
                    f"top5_ov={metrics['last_top5_overlap']}/5"
                )
                if not ok:
                    wp = metrics["worst_pos_metrics"]
                    failures.append(
                        f"Logits {cid}: cos={metrics['cos_sim']:.6f}, min_pos_cos={metrics['min_pos_cos_sim']:.6f} "
                        f"@pos={wp['pos']} max_abs={wp['max_abs_diff']:.5f} ref_top1={wp['argmax_ref']} rs_top1={wp['argmax_cand']}"
                    )
            except Exception as ex:
                report["logit_checks"].append({"case_id": cid, "ok": False, "error": str(ex)})
                print(f"  [FAIL] {cid}: {ex}")
                failures.append(f"Logits {cid}: {ex}")

    print("\n=== [Parity 3/4] Greedy Generation Parity (--temp 0, 16 tokens) ===")
    for gc in _greedy_cases(include_mxfp4):
        cid = gc["case_id"]
        cmds = [f"GEN {gc['max_new']} temperature=0.0 " + ",".join(str(x) for x in toks) for _, toks in gc["prompts"]]
        try:
            cpp_res = common.run_serve_session(common.CPP_BIN, gc["model_path"], gc["cpp_args"], cmds, timeout=120)
            rs_res = common.run_serve_session(common.RS_BIN, gc["model_path"], gc["rs_args"], cmds, timeout=120)
            for (pname, toks), cg, rg in zip(gc["prompts"], cpp_res.gens, rs_res.gens):
                n_cmp = min(len(cg.tokens), len(rg.tokens))
                n_match = sum(1 for a, b in zip(cg.tokens, rg.tokens) if a == b)
                ok = (cg.tokens == rg.tokens) and (len(cg.tokens) == gc["max_new"])
                first_diff = next((i for i, (a, b) in enumerate(zip(cg.tokens, rg.tokens)) if a != b), None)
                if not ok and first_diff is None:
                    first_diff = n_cmp
                rec = {
                    "case_id": f"{cid}/{pname}",
                    "ok": ok,
                    "n_match": n_match,
                    "ref_len": len(cg.tokens),
                    "rs_len": len(rg.tokens),
                    "first_diff": first_diff,
                    "ref_tokens": cg.tokens,
                    "rs_tokens": rg.tokens,
                }
                report["greedy_checks"].append(rec)
                print(
                    f"  [{'PASS' if ok else 'FAIL'}] {cid}/{pname}: match={n_match}/{len(cg.tokens)} "
                    f"(first_diff={first_diff}) ref={cg.tokens[:6]} rs={rg.tokens[:6]}"
                )
                if not ok:
                    failures.append(
                        f"Greedy {cid}/{pname}: {n_match}/{len(cg.tokens)} match (first_diff={first_diff}), "
                        f"ref={cg.tokens}, rs={rg.tokens}"
                    )
        except Exception as ex:
            report["greedy_checks"].append({"case_id": cid, "ok": False, "error": str(ex)})
            print(f"  [FAIL] {cid}: {ex}")
            failures.append(f"Greedy {cid}: {ex}")

    print("\n=== [Parity 4/4] Summary ===")
    report["failures"] = failures
    report["all_passed"] = len(failures) == 0
    out_json = BENCH_DIR / "tiny_parity_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Report written -> {out_json}")
    if failures:
        print(f"FAILED ({len(failures)} failures):")
        for f in failures:
            print("  -", f)
    else:
        print("ALL TINY PARITY CHECKS PASSED!")
    return report["all_passed"], report


def main() -> int:
    ap = argparse.ArgumentParser(description="Parity verifier for nemochonk-rs vs strata-nemochonk")
    ap.add_argument("--mode", choices=["tiny", "save-ref"], default="tiny")
    ap.add_argument("--cos-threshold", type=float, default=0.9995)
    ap.add_argument("--include-mxfp4", action="store_true")
    ap.add_argument("--ref-dir", type=Path, default=BENCH_DIR / "ref_tiny")
    args = ap.parse_args()

    if args.mode == "save-ref":
        save_reference(args.ref_dir, args.include_mxfp4)
        return 0

    ok, _ = run_tiny_parity(
        cos_threshold=args.cos_threshold,
        include_mxfp4=args.include_mxfp4,
        ref_dir=args.ref_dir if args.ref_dir.is_dir() else None,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
