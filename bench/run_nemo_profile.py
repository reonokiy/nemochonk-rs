#!/usr/bin/env python3
"""Iteration-4 NEMO_PROFILE=1 tune check + M=1/M=16 s2k parity on clean GPU 0 VRAM."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import common  # noqa: E402
import run_ab_bench  # noqa: E402


def run_profiled_rs(
    label: str,
    prompts: List[Dict[str, Any]],
    extra_args: List[str],
    max_ctx: int = 32768,
) -> Dict[str, Any]:
    run_ab_bench.wait_for_clean_vram()
    cmds: List[str] = ["GEN 1 temperature=0.0 0", "RESET"]
    for p in prompts:
        tok_s = ",".join(str(x) for x in p["token_ids"])
        cmds.append(f"GEN {p['max_new']} temperature={p['temperature']:.1f} {tok_s}")
        cmds.append("RESET")

    old_prof = os.environ.get("NEMO_PROFILE")
    os.environ["NEMO_PROFILE"] = "1"
    try:
        res = common.run_serve_session(
            bin_path=common.RS_BIN,
            model_path=common.MODEL_S2K,
            extra_args=["--max-ctx", str(max_ctx), *extra_args],
            commands=cmds,
            timeout=300,
        )
    finally:
        if old_prof is None:
            os.environ.pop("NEMO_PROFILE", None)
        else:
            os.environ["NEMO_PROFILE"] = old_prof

    gens = res.gens[1:]
    if len(gens) != len(prompts):
        raise RuntimeError(f"[{label}] Expected {len(prompts)} gens, got {len(gens)}")

    prof_lines = [
        ln
        for ln in res.stderr.splitlines()
        if any(k in ln for k in ("PREFILL", "DECODE", "profile", "NEMO_PROFILE", "launches", "host_enqueue"))
    ]
    print(f"\n--- [{label}] stderr profile lines ({len(prof_lines)}) ---", flush=True)
    for ln in prof_lines:
        print(f"  {ln}", flush=True)

    cases: Dict[str, Any] = {}
    for p, g in zip(prompts, gens):
        step_ms = (
            (g.mtp_tok_per_step / g.decode_tps * 1000.0)
            if g.mtp_tok_per_step and g.decode_tps > 0
            else (1000.0 / g.decode_tps if g.decode_tps > 0 else 0.0)
        )
        cases[p["name"]] = {
            "prompt_tokens": g.prompt_tokens,
            "generated_tokens": g.generated_tokens,
            "prefill_ms": g.prefill_ms,
            "decode_ms": g.decode_ms,
            "prefill_tps": g.prefill_tps,
            "decode_tps": g.decode_tps,
            "step_ms": step_ms,
            "gpu_hit_rate": g.gpu_hit_rate,
            "mtp_accept_rate": g.mtp_accept_rate,
            "mtp_tok_per_step": g.mtp_tok_per_step,
            "gen_tokens": g.tokens,
        }
        hit_s = f"{g.gpu_hit_rate * 100:.1f}%" if g.gpu_hit_rate is not None else "n/a"
        mtp_s = f"{g.mtp_tok_per_step:.2f}" if g.mtp_tok_per_step is not None else "n/a"
        print(
            f"  [{label}] {p['name']:12s}: pp={g.prefill_ms:6.1f}ms ({g.prefill_tps:7.1f} t/s) | "
            f"tg={g.decode_ms:6.1f}ms ({g.decode_tps:6.1f} t/s, {step_ms:5.2f} ms/st) | "
            f"hit={hit_s} mtp={mtp_s}",
            flush=True,
        )
    return {
        "label": label,
        "info": res.info,
        "load_s": res.load_s,
        "vram_gib": res.vram_gib,
        "ram_gib": res.ram_gib,
        "profile_lines": prof_lines,
        "cases": cases,
    }


def main() -> int:
    prompts = common.resolve_bench_prompts(common.CPP_BIN)
    short_p, med_p, long_p = prompts[0], prompts[1], prompts[2]

    out: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cpp_32k": None,
        "rs_runs": {},
        "s2k_logits": {},
        "greedy_match_default": {},
        "server_health_restored": None,
    }

    run_ab_bench.stop_port_8080_server()
    try:
        print("\n=== [1/3] C++ baseline @ 32768 ===", flush=True)
        cpp = run_ab_bench.run_suite_serve(
            "cpp_s2k_32k", common.CPP_BIN, common.MODEL_S2K, 32768, prompts
        )
        out["cpp_32k"] = cpp

        print("\n=== [2/3] nemochonk-rs NEMO_PROFILE=1 runs @ 32768 ===", flush=True)
        rs_configs = [
            ("rs_default", prompts, []),
            ("rs_no_mtp", prompts, ["--no-mtp"]),
            ("rs_sl16k", prompts, ["--shortlist-vocab", "16384"]),
            ("rs_mtp3", prompts, ["--mtp-depth", "3"]),
        ]
        for label, plist, ex in rs_configs:
            out["rs_runs"][label] = run_profiled_rs(label, plist, ex, max_ctx=32768)

        print("\n=== Speedup Summary vs C++ @ 32768 ===", flush=True)
        for label in ["rs_default", "rs_sl16k", "rs_mtp3"]:
            rr = out["rs_runs"][label]
            for p in prompts:
                pn = p["name"]
                cc = cpp["cases"][pn]
                rc = rr["cases"][pn]
                pp_sp = rc["prefill_tps"] / cc["prefill_tps"]
                tg_sp = rc["decode_tps"] / cc["decode_tps"]
                print(
                    f"  {label:11s} {pn:12s}: PP {cc['prefill_tps']:6.1f} -> {rc['prefill_tps']:6.1f} ({pp_sp:.2f}x) | "
                    f"TG {cc['decode_tps']:5.1f} -> {rc['decode_tps']:5.1f} ({tg_sp:.2f}x) | mtp={rc.get('mtp_tok_per_step')}",
                    flush=True,
                )

        # Compare greedy matches for rs_default & rs_mtp3 vs cpp
        for label in ["rs_default", "rs_mtp3"]:
            out["greedy_match_default"][label] = {}
            for pn in ["short_code", "medium_prose"]:
                st = run_ab_bench.token_match_stats(
                    cpp["cases"][pn]["gen_tokens"],
                    out["rs_runs"][label]["cases"][pn]["gen_tokens"],
                )
                out["greedy_match_default"][label][pn] = st
                print(
                    f"  [Greedy {label}] {pn}: {st['exact_pos_matches']}/{st['ref_len']} (LCP={st['longest_common_prefix']})",
                    flush=True,
                )

        print("\n=== [3/3] Full s2k M=1 & M=16 logits parity vs C++ ===", flush=True)
        with tempfile.TemporaryDirectory(prefix="nemochonk_prof_logits_") as tmpd:
            td = Path(tmpd)
            for tag, slice_ids in [("1tok", short_p["token_ids"][:1]), ("16tok", short_p["token_ids"][:16])]:
                cpp_f = td / f"cpp_{tag}.f32"
                rs_f = td / f"rs_{tag}.f32"
                run_ab_bench.wait_for_clean_vram()
                common.run_logits_dump(
                    common.CPP_BIN, common.MODEL_S2K, slice_ids, cpp_f, ["--max-ctx", "32768"], all_logits=False, timeout=180
                )
                run_ab_bench.wait_for_clean_vram()
                common.run_logits_dump(
                    common.RS_BIN, common.MODEL_S2K, slice_ids, rs_f, ["--max-ctx", "32768"], all_logits=False, timeout=180
                )
                m = common.compare_logits(common.read_f32_bin(cpp_f), common.read_f32_bin(rs_f), 262144)
                out["s2k_logits"][tag] = {
                    "cos_sim": m["cos_sim"],
                    "max_abs_diff": m["max_abs_diff"],
                    "rmse": m["rmse"],
                    "argmax_match": m["last_argmax_match"],
                    "top5_overlap": m["last_top5_overlap"],
                }
                print(
                    f"  [Logits {tag}] cos={m['cos_sim']:.6f} max_abs={m['max_abs_diff']:.5f} "
                    f"am={m['last_argmax_match']} top5={m['last_top5_overlap']}/5",
                    flush=True,
                )
    finally:
        out["server_health_restored"] = run_ab_bench.restart_port_8080_server()

    dst = BENCH_DIR / "nemo_profile_iter4.json"
    dst.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
