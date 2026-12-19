#!/usr/bin/env python3
"""Flag-ablation & bottleneck profiler for nemochonk-rs vs strata-nemochonk (safe port-8080 restore)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import common  # noqa: E402
import run_ab_bench  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Profile nemochonk-rs flag ablations on clean VRAM")
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--tiny", action="store_true", help="Run harmless tiny_test check without touching port 8080")
    args = ap.parse_args()

    if args.tiny:
        prompts = [{"name": "tiny_p8", "token_ids": [1, 17, 42, 99, 200, 311, 15, 480], "max_new": 16, "temperature": 0.0}]
        bin_p = common.RS_BIN if common.RS_BIN.is_file() else common.CPP_BIN
        res = run_ab_bench.run_suite_serve(
            "tiny_ablation",
            bin_p,
            common.TINY_S2K,
            512,
            prompts,
            extra_args=["--chunk", "64", "--vram-reserve-mb", "256"],
            require_clean_vram=False,
        )
        print(json.dumps(res, indent=2))
        return 0

    if not common.CPP_BIN.is_file():
        raise FileNotFoundError(f"Missing C++ binary: {common.CPP_BIN}")
    if not common.RS_BIN.is_file():
        raise FileNotFoundError(f"Missing Rust binary: {common.RS_BIN}")

    prompts = common.resolve_bench_prompts(common.CPP_BIN)
    short_p, med_p, long_p = prompts[0], prompts[1], prompts[2]
    all_prompts = [short_p, med_p, long_p]
    short_and_long = [short_p, long_p]

    runs: List[Tuple[str, Path, List[str], List[Dict[str, Any]]]] = [
        ("cpp_baseline", common.CPP_BIN, [], all_prompts),
        ("cpp_no_mtp", common.CPP_BIN, ["--no-mtp"], all_prompts),
        ("rs_baseline", common.RS_BIN, [], all_prompts),
        ("rs_no_mtp", common.RS_BIN, ["--no-mtp"], all_prompts),
        ("rs_no_doorbell", common.RS_BIN, ["--no-doorbell"], all_prompts),
        ("rs_no_early_moe", common.RS_BIN, ["--no-early-moe"], all_prompts),
        ("rs_no_wmma", common.RS_BIN, ["--no-wmma"], all_prompts),
        ("rs_mtp3_fullvocab", common.RS_BIN, ["--mtp-depth", "3", "--full-mtp-vocab"], short_and_long),
        ("rs_mtp3_fullvocab_f32kv", common.RS_BIN, ["--mtp-depth", "3", "--full-mtp-vocab", "--no-mtp-fp8-kv"], short_and_long),
    ]

    out: Dict[str, Any] = {"max_ctx": args.max_ctx, "runs": {}, "comparisons": {}}

    run_ab_bench.stop_port_8080_server()
    try:
        for name, bin_p, extra, pr_list in runs:
            print(f"\n=== Profile Run: {name} ({extra}) ===")
            out["runs"][name] = run_ab_bench.run_suite_serve(
                name,
                bin_p,
                common.MODEL_S2K,
                args.max_ctx,
                pr_list,
                extra_args=extra,
            )
    finally:
        print("\n=== Restoring port-8080 background server ===")
        out["server_health_restored"] = run_ab_bench.restart_port_8080_server()

    # Parity comparisons against cpp_baseline
    cpp_cases = out["runs"]["cpp_baseline"]["cases"]
    cpp_nomtp = out["runs"]["cpp_no_mtp"]["cases"]
    rs_nomtp = out["runs"]["rs_no_mtp"]["cases"]

    print("\n=== No-MTP A/B Comparison ===")
    for p in all_prompts:
        pn = p["name"]
        cc = cpp_nomtp[pn]
        rc = rs_nomtp[pn]
        m = run_ab_bench.token_match_stats(cc["gen_tokens"], rc["gen_tokens"])
        pp_sp = rc["prefill_tps"] / cc["prefill_tps"]
        tg_sp = rc["decode_tps"] / cc["decode_tps"]
        out["comparisons"][f"nomtp_{pn}"] = {
            "pp_speedup": pp_sp,
            "tg_speedup": tg_sp,
            "greedy_match": m,
        }
        print(
            f"  [no-mtp] {pn}: cpp_pp={cc['prefill_tps']:.1f} rs_pp={rc['prefill_tps']:.1f} ({pp_sp:.2f}x) | "
            f"cpp_tg={cc['decode_tps']:.1f} rs_tg={rc['decode_tps']:.1f} ({tg_sp:.2f}x) | "
            f"match={m['exact_pos_matches']}/{m['ref_len']} (LCP={m['longest_common_prefix']})"
        )

    print("\n=== MTP Parity Ablations vs cpp_baseline ===")
    for rname in ["rs_baseline", "rs_mtp3_fullvocab", "rs_mtp3_fullvocab_f32kv"]:
        for pn in ["short_code", "long_prefill"]:
            cc = cpp_cases[pn]
            rc = out["runs"][rname]["cases"][pn]
            m = run_ab_bench.token_match_stats(cc["gen_tokens"], rc["gen_tokens"])
            out["comparisons"][f"{rname}_{pn}"] = {
                "greedy_match": m,
                "cpp_mtp_tps": cc.get("mtp_tok_per_step"),
                "rs_mtp_tps": rc.get("mtp_tok_per_step"),
            }
            print(
                f"  [{rname}] {pn}: match={m['exact_pos_matches']}/{m['ref_len']} "
                f"(LCP={m['longest_common_prefix']}, identical={m['exact_identical']}) | "
                f"cpp_mtp={cc.get('mtp_tok_per_step')} rs_mtp={rc.get('mtp_tok_per_step')} | "
                f"tg={rc['decode_tps']:.1f} t/s"
            )

    print("\n=== Rust Feature Ablation Impact (ms & t/s) ===")
    base = out["runs"]["rs_baseline"]["cases"]
    for rname in ["rs_no_doorbell", "rs_no_early_moe", "rs_no_wmma", "rs_no_mtp"]:
        cur = out["runs"][rname]["cases"]
        for p in all_prompts:
            pn = p["name"]
            b = base[pn]
            c = cur[pn]
            print(
                f"  [{rname}] {pn}: pp={c['prefill_ms']:.1f}ms (base {b['prefill_ms']:.1f}ms) | "
                f"dec={c['decode_ms']:.1f}ms (base {b['decode_ms']:.1f}ms) | "
                f"tg={c['decode_tps']:.1f} t/s (base {b['decode_tps']:.1f} t/s)"
            )

    out_path = common.BENCH_DIR / "ablation_profile.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved ablation profile -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
