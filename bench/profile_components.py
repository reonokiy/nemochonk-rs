#!/usr/bin/env python3
"""Measure CPU vs GPU vs hi-act vs thread-scaling vs perf hotspots on clean VRAM."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import common  # noqa: E402
import run_ab_bench  # noqa: E402


def run_perf_stat(label: str, extra_args: List[str], prompt: Dict[str, Any]) -> Dict[str, Any]:
    run_ab_bench.wait_for_clean_vram()
    tok_s = ",".join(str(x) for x in prompt["token_ids"])
    stdin_text = f"GEN 1 temperature=0.0 0\nGEN {prompt['max_new']} temperature=0.0 {tok_s}\nQUIT\n"
    cmd = [
        "perf",
        "stat",
        "-e",
        "cycles,instructions,task-clock,context-switches,cpu-migrations",
        "--",
        str(common.RS_BIN),
        "--model",
        str(common.MODEL_S2K),
        "--max-ctx",
        "32768",
        *extra_args,
        "--serve",
    ]
    t0 = time.monotonic()
    p = subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        env=common.default_env(),
        timeout=300,
    )
    wall = time.monotonic() - t0
    print(f"\n--- perf stat [{label}] (rc={p.returncode}, wall={wall:.2f}s) ---")
    for ln in p.stderr.splitlines():
        if any(k in ln for k in ("serve_gen", "loaded in", "cycles", "instructions", "task-clock", "context-switches", "CPUs utilized", "time elapsed")):
            print(" ", ln)
    return {"rc": p.returncode, "wall_s": wall, "stderr": p.stderr}


def main() -> int:
    prompts = common.resolve_bench_prompts(common.CPP_BIN)
    short_p, med_p, long_p = prompts[0], prompts[1], prompts[2]
    all_prompts = [short_p, med_p, long_p]
    short_med_long = [short_p, med_p, long_p]

    results: Dict[str, Any] = {"runs": {}, "perf": {}}
    run_ab_bench.stop_port_8080_server()
    try:
        configs: List[Tuple[str, List[str], List[Dict[str, Any]]]] = [
            ("rs_hi_act", ["--hi-act"], short_med_long),
            ("rs_no_mtp_fp8_kv", ["--no-mtp-fp8-kv"], short_med_long),
            ("rs_no_mtp_t16", ["--no-mtp", "--threads", "16"], [med_p, long_p]),
            ("rs_no_mtp_t8", ["--no-mtp", "--threads", "8"], [med_p, long_p]),
            ("rs_no_mtp_t1", ["--no-mtp", "--threads", "1"], [med_p, long_p]),
            ("rs_no_mtp_gpu0", ["--no-mtp", "--gpu-experts", "0"], [med_p, long_p]),
        ]
        for name, extra, pr_list in configs:
            print(f"\n=== Component Run: {name} ({extra}) ===")
            results["runs"][name] = run_ab_bench.run_suite_serve(
                name, common.RS_BIN, common.MODEL_S2K, 32768, pr_list, extra_args=extra
            )

        results["perf"]["rs_default_med"] = run_perf_stat("rs_default_med", [], med_p)
        results["perf"]["rs_nomtp_long"] = run_perf_stat("rs_nomtp_long", ["--no-mtp"], long_p)
    finally:
        print("\n=== Restoring port-8080 background server ===")
        results["server_health"] = run_ab_bench.restart_port_8080_server()

    out_path = common.BENCH_DIR / "component_profile.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved component profile -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
