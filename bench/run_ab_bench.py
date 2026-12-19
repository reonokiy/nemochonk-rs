#!/usr/bin/env python3
"""Clean-VRAM head-to-head A/B benchmark & parity suite for nemochonk-rs vs strata-nemochonk."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import common  # noqa: E402
import run_parity  # noqa: E402


def wait_for_clean_vram(
    min_free_bytes: int = common.CLEAN_VRAM_FREE_MIN_BYTES,
    timeout_s: float = 45.0,
) -> Tuple[int, int, int]:
    deadline = time.monotonic() + timeout_s
    last = (0, 0, 0)
    while time.monotonic() < deadline:
        last = common.get_gpu0_vram()
        if last[2] >= min_free_bytes:
            return last
        time.sleep(0.5)
    tot, used, free = last
    raise RuntimeError(
        f"Timed out waiting for GPU 0 free VRAM >= {min_free_bytes / 1e9:.2f} GB "
        f"(got total={tot / 1e9:.2f} GB, used={used / 1e9:.2f} GB, free={free / 1e9:.2f} GB)"
    )


def stop_port_8080_server(timeout_s: float = 30.0) -> List[int]:
    pids = common.find_port_8080_pids()
    if not pids:
        print("[server] No running port-8080 strata-nemochonk found.")
        return []
    print(f"[server] Stopping port-8080 strata-nemochonk PID(s): {pids} ...")
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + timeout_s
    alive = list(pids)
    while alive and time.monotonic() < deadline:
        next_alive: List[int] = []
        for pid in alive:
            try:
                os.kill(pid, 0)
                next_alive.append(pid)
            except ProcessLookupError:
                pass
        alive = next_alive
        if alive:
            time.sleep(0.3)

    if alive:
        print(f"[server] SIGTERM timeout for {alive}; sending SIGKILL ...")
        for pid in alive:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(1.0)

    try:
        common.PID8080_FILE.unlink(missing_ok=True)
    except Exception:
        pass

    tot, used, free = wait_for_clean_vram()
    print(
        f"[server] Stopped cleanly. GPU 0 VRAM: free={free / 1e9:.2f} GB / total={tot / 1e9:.2f} GB "
        f"(used={used / 1e9:.2f} GB)"
    )
    return pids


def restart_port_8080_server(timeout_s: float = 120.0) -> Dict[str, Any]:
    existing = common.find_port_8080_pids()
    if existing:
        print(f"[server] Port 8080 server already running (PIDs {existing}); checking /health ...")
    else:
        cmd = [
            str(common.CPP_BIN),
            "--model",
            str(common.MODEL_S2K),
            "--max-ctx",
            "262144",
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
        ]
        print(f"[server] Starting port-8080 background server: {' '.join(cmd)}")
        env = common.default_env()
        with open(common.LOG8080_FILE, "ab") as log_f:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
        common.PID8080_FILE.write_text(f"{proc.pid}\n")
        print(f"[server] Spawned PID {proc.pid} (log -> {common.LOG8080_FILE})")

    deadline = time.monotonic() + timeout_s
    last_err: Optional[str] = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2.0) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw)
                if data.get("status") == "ok":
                    print(f"[server] Health OK: {raw}")
                    return data
                last_err = f"Unexpected health body: {raw}"
        except Exception as ex:
            last_err = str(ex)
        time.sleep(1.0)
    raise RuntimeError(f"Port 8080 server failed health check within {timeout_s}s: {last_err}")


def run_suite_serve(
    label: str,
    bin_path: Path,
    model_path: Path,
    max_ctx: int,
    prompts: Sequence[Dict[str, Any]],
    extra_args: Sequence[str] = (),
    warmup: bool = True,
    require_clean_vram: bool = True,
    timeout: int = 900,
) -> Dict[str, Any]:
    if require_clean_vram:
        _, _, free_b = wait_for_clean_vram()
        print(f"[{label}] Clean GPU 0 VRAM confirmed: {free_b / 1e9:.2f} GB free")

    cmds: List[str] = []
    if warmup:
        cmds.append("GEN 1 temperature=0.0 0")
    for p in prompts:
        tok_s = ",".join(str(x) for x in p["token_ids"])
        cmds.append(f"GEN {p['max_new']} temperature={p['temperature']:.1f} {tok_s}")

    t0 = time.monotonic()
    res = common.run_serve_session(
        bin_path=bin_path,
        model_path=model_path,
        extra_args=["--max-ctx", str(max_ctx), *extra_args],
        commands=cmds,
        timeout=timeout,
    )
    wall_s = time.monotonic() - t0
    gens = res.gens[1:] if warmup else res.gens
    if len(gens) != len(prompts):
        raise RuntimeError(
            f"[{label}] Expected {len(prompts)} GEN outputs, got {len(gens)}"
        )

    cases_out: Dict[str, Any] = {}
    for p, g in zip(prompts, gens):
        if g.cached_tokens != 0:
            raise RuntimeError(
                f"[{label}/{p['name']}] Prefix cache leaked into cold prefill benchmark! cached_tokens={g.cached_tokens}"
            )
        cases_out[p["name"]] = {
            "prompt_tokens": g.prompt_tokens,
            "cached_tokens": g.cached_tokens,
            "generated_tokens": g.generated_tokens,
            "prefill_ms": g.prefill_ms,
            "decode_ms": g.decode_ms,
            "prefill_tps": g.prefill_tps,
            "decode_tps": g.decode_tps,
            "finish_reason": g.finish_reason,
            "gpu_hit_rate": g.gpu_hit_rate,
            "mtp_accept_rate": g.mtp_accept_rate,
            "mtp_tok_per_step": g.mtp_tok_per_step,
            "gen_tokens": g.tokens,
        }
        hit_str = f"{g.gpu_hit_rate * 100:.1f}%" if g.gpu_hit_rate is not None else "n/a"
        mtp_str = f"{g.mtp_tok_per_step:.2f}" if g.mtp_tok_per_step is not None else "n/a"
        print(
            f"  [{label}] {p['name']}: pp={g.prompt_tokens} ({g.prefill_ms:.1f}ms, {g.prefill_tps:.1f} t/s) | "
            f"gen={g.generated_tokens} ({g.decode_ms:.1f}ms, {g.decode_tps:.1f} t/s) | "
            f"hit={hit_str} mtp={mtp_str} tok/step"
        )

    return {
        "label": label,
        "bin": str(bin_path),
        "model": str(model_path),
        "max_ctx": max_ctx,
        "extra_args": list(extra_args),
        "wall_s": wall_s,
        "load_s": res.load_s,
        "vram_gib": res.vram_gib,
        "ram_gib": res.ram_gib,
        "info": res.info,
        "cases": cases_out,
    }


def decode_tokens_via_tiny(token_ids: Sequence[int]) -> str:
    if not token_ids:
        return ""
    res = common.run_serve_session(
        bin_path=common.CPP_BIN,
        model_path=common.TINY_S2K,
        extra_args=["--max-ctx", "512", "--chunk", "64", "--vram-reserve-mb", "256"],
        commands=["DEC " + ",".join(str(x) for x in token_ids)],
        timeout=30,
    )
    return res.texts[0] if res.texts else ""


def token_match_stats(ref_toks: Sequence[int], cand_toks: Sequence[int]) -> Dict[str, Any]:
    n = min(len(ref_toks), len(cand_toks))
    exact_matches = sum(1 for a, b in zip(ref_toks[:n], cand_toks[:n]) if a == b)
    lcp = 0
    while lcp < n and ref_toks[lcp] == cand_toks[lcp]:
        lcp += 1
    first_diff = lcp if lcp < n or len(ref_toks) != len(cand_toks) else None
    return {
        "ref_len": len(ref_toks),
        "cand_len": len(cand_toks),
        "exact_pos_matches": exact_matches,
        "match_rate": (exact_matches / len(ref_toks)) if ref_toks else 1.0,
        "longest_common_prefix": lcp,
        "first_diff": first_diff,
        "exact_identical": list(ref_toks) == list(cand_toks),
    }


def run_http_smoke(bin_path: Path, model_path: Path, port: int = 18080) -> Dict[str, Any]:
    wait_for_clean_vram()
    cmd = [
        str(bin_path),
        "--model",
        str(model_path),
        "--max-ctx",
        "32768",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=common.default_env(),
    )
    try:
        deadline = time.monotonic() + 90.0
        health_data: Optional[Dict[str, Any]] = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                _, err = proc.communicate(timeout=2)
                raise RuntimeError(f"HTTP server exited early (rc={proc.returncode}): {err[-1500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                    health_data = json.loads(r.read().decode("utf-8"))
                    if health_data.get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.5)
        if not health_data or health_data.get("status") != "ok":
            raise RuntimeError("nemochonk-rs HTTP /health timed out")

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5.0) as r:
            models_data = json.loads(r.read().decode("utf-8"))

        req_body = json.dumps(
            {
                "model": "nemochonk-nano",
                "messages": [{"role": "user", "content": "Say hello in five words."}],
                "max_tokens": 24,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120.0) as r:
            chat_data = json.loads(r.read().decode("utf-8"))
        return {
            "ok": True,
            "health": health_data,
            "models": models_data,
            "chat_usage": chat_data.get("usage"),
            "chat_timings": chat_data.get("timings"),
            "chat_finish": chat_data.get("choices", [{}])[0].get("finish_reason"),
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def build_ab_table(
    suites: List[Tuple[str, Dict[str, Any], Dict[str, Any]]],
    speedup_gate: float = 2.0,
) -> Tuple[bool, bool, str, List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    lines = [
        "| Suite | Prompt | Tok (in->out) | C++ PP (t/s) | Rust PP (t/s) | PP Speedup | C++ TG (t/s) | Rust TG (t/s) | TG Speedup | C++ Hit / MTP | Rust Hit / MTP | Gate (>=2.0x) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    all_pass = True
    s2k_pass = True
    for suite_name, cpp_res, rs_res in suites:
        for pname, cc in cpp_res["cases"].items():
            rc = rs_res["cases"][pname]
            pp_sp = (rc["prefill_tps"] / cc["prefill_tps"]) if cc["prefill_tps"] > 0 else 0.0
            tg_sp = (rc["decode_tps"] / cc["decode_tps"]) if cc["decode_tps"] > 0 else 0.0
            gate_ok = (pp_sp >= speedup_gate) and (tg_sp >= speedup_gate)
            if not gate_ok:
                all_pass = False
                if suite_name.startswith("s2k"):
                    s2k_pass = False
            c_hit = f"{cc['gpu_hit_rate'] * 100:.1f}%" if cc.get("gpu_hit_rate") is not None else "n/a"
            c_mtp = f"{cc['mtp_tok_per_step']:.2f}" if cc.get("mtp_tok_per_step") is not None else "n/a"
            r_hit = f"{rc['gpu_hit_rate'] * 100:.1f}%" if rc.get("gpu_hit_rate") is not None else "n/a"
            r_mtp = f"{rc['mtp_tok_per_step']:.2f}" if rc.get("mtp_tok_per_step") is not None else "n/a"
            rows.append(
                {
                    "suite": suite_name,
                    "prompt": pname,
                    "prompt_tokens": cc["prompt_tokens"],
                    "cpp_gen": cc["generated_tokens"],
                    "rs_gen": rc["generated_tokens"],
                    "cpp_pp_tps": cc["prefill_tps"],
                    "rs_pp_tps": rc["prefill_tps"],
                    "pp_speedup": pp_sp,
                    "cpp_tg_tps": cc["decode_tps"],
                    "rs_tg_tps": rc["decode_tps"],
                    "tg_speedup": tg_sp,
                    "cpp_hit": cc.get("gpu_hit_rate"),
                    "rs_hit": rc.get("gpu_hit_rate"),
                    "cpp_mtp_tps": cc.get("mtp_tok_per_step"),
                    "rs_mtp_tps": rc.get("mtp_tok_per_step"),
                    "gate_pass": gate_ok,
                }
            )
            lines.append(
                f"| {suite_name} | {pname} | {cc['prompt_tokens']}->{rc['generated_tokens']} | "
                f"{cc['prefill_tps']:.1f} | {rc['prefill_tps']:.1f} | **{pp_sp:.2f}x** | "
                f"{cc['decode_tps']:.1f} | {rc['decode_tps']:.1f} | **{tg_sp:.2f}x** | "
                f"{c_hit} / {c_mtp} | {r_hit} / {r_mtp} | "
                f"{'PASS' if gate_ok else 'FAIL'} |"
            )
    return s2k_pass, all_pass, "\n".join(lines), rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean-VRAM A/B benchmark for nemochonk-rs vs strata-nemochonk")
    ap.add_argument("--skip-tiny-parity", action="store_true", help="Skip pre-flight tiny_test parity check")
    ap.add_argument("--skip-http", action="store_true", help="Skip temporary port-18080 HTTP smoke check")
    ap.add_argument("--skip-s3k", action="store_true", help="Skip nemochonk-nano-s3k quick run")
    ap.add_argument("--rs-args", default="", help="Extra CLI flags passed to nemochonk-rs runs (quoted string)")
    ap.add_argument("--probe-variants", action="store_true", help="Also benchmark opt-in flags supported by nemochonk-rs --help")
    ap.add_argument("--speedup-gate", type=float, default=2.0)
    ap.add_argument("--dry-run-tiny", action="store_true", help="Exercise harness safely on tiny_test without stopping PID 2029746")
    args = ap.parse_args()
    rs_extra = shlex.split(args.rs_args) if args.rs_args else []

    if args.dry_run_tiny:
        prompts = common.resolve_bench_prompts(common.CPP_BIN)
        tiny_prompts = [
            {"name": "tiny_short", "token_ids": [1, 17, 42, 99], "max_new": 16, "temperature": 0.0},
            {"name": "tiny_med", "token_ids": list(range(2, 66)), "max_new": 16, "temperature": 0.0},
        ]
        a = run_suite_serve(
            "dry_a",
            common.CPP_BIN,
            common.TINY_S2K,
            512,
            tiny_prompts,
            extra_args=["--chunk", "64", "--vram-reserve-mb", "256"],
            require_clean_vram=False,
        )
        b = run_suite_serve(
            "dry_b",
            common.CPP_BIN,
            common.TINY_S2K,
            512,
            tiny_prompts,
            extra_args=["--chunk", "64", "--vram-reserve-mb", "256"],
            require_clean_vram=False,
        )
        _, _, md, _ = build_ab_table([("tiny_dry", a, b)], speedup_gate=0.5)
        print("\n" + md)
        print(f"Resolved full prompts ready: {[(p['name'], p['n_prompt_tokens']) for p in prompts]}")
        return 0

    if not common.CPP_BIN.is_file():
        raise FileNotFoundError(f"Missing C++ binary: {common.CPP_BIN}")
    if not common.RS_BIN.is_file():
        raise FileNotFoundError(f"Missing Rust binary: {common.RS_BIN}")

    # Step 1: Run tiny parity BEFORE touching port 8080!
    if not args.skip_tiny_parity:
        print("=== Step 1: Running pre-flight tiny_test parity checks (port 8080 untouched) ===")
        ok_tiny, _ = run_parity.run_tiny_parity(
            ref_dir=(common.BENCH_DIR / "ref_tiny") if (common.BENCH_DIR / "ref_tiny").is_dir() else None
        )
        if not ok_tiny:
            print("ABORTING A/B benchmark: tiny_test parity failed! Port 8080 server left running.")
            return 2

    # Resolve full-model prompt IDs via tiny_test + tekken.json before stopping port 8080
    prompts = common.resolve_bench_prompts(common.CPP_BIN)
    short_p, med_p, _long_p = prompts[0], prompts[1], prompts[2]

    results: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "prompts": [{k: p[k] for k in ("name", "n_prompt_tokens", "max_new", "temperature")} for p in prompts],
        "suites": {},
        "parity_full": {},
        "s3k": {},
        "http_smoke": None,
        "speedup_gate": args.speedup_gate,
        "gate_passed": False,
        "server_health_restored": None,
    }

    stop_port_8080_server()
    try:
        # Suite A: nemochonk-nano-s2k @ max_ctx=262144
        print("\n=== Suite A: nemochonk-nano-s2k.strata (--max-ctx 262144) ===")
        cpp_262k = run_suite_serve("cpp_s2k_262k", common.CPP_BIN, common.MODEL_S2K, 262144, prompts)
        rs_262k = run_suite_serve("rs_s2k_262k", common.RS_BIN, common.MODEL_S2K, 262144, prompts, extra_args=rs_extra)
        results["suites"]["s2k_262k"] = {"cpp": cpp_262k, "rs": rs_262k}

        # Suite B: nemochonk-nano-s2k @ max_ctx=32768
        print("\n=== Suite B: nemochonk-nano-s2k.strata (--max-ctx 32768) ===")
        cpp_32k = run_suite_serve("cpp_s2k_32k", common.CPP_BIN, common.MODEL_S2K, 32768, prompts)
        rs_32k = run_suite_serve("rs_s2k_32k", common.RS_BIN, common.MODEL_S2K, 32768, prompts, extra_args=rs_extra)
        results["suites"]["s2k_32k"] = {"cpp": cpp_32k, "rs": rs_32k}

        # Suite C: Exact greedy parity with --full-mtp-vocab + shortlist quality + full logits check
        print("\n=== Suite C: Full-Model Greedy Parity (--full-mtp-vocab & shortlist) + Logits Dump ===")
        rs_fullvocab = run_suite_serve(
            "rs_s2k_32k_fullvocab",
            common.RS_BIN,
            common.MODEL_S2K,
            32768,
            [short_p, med_p],
            extra_args=[*rs_extra, "--full-mtp-vocab"],
        )
        fullvocab_cmp = {}
        shortlist_cmp = {}
        for p in [short_p, med_p]:
            pn = p["name"]
            ref_toks = cpp_32k["cases"][pn]["gen_tokens"]
            fv_toks = rs_fullvocab["cases"][pn]["gen_tokens"]
            sl_toks = rs_32k["cases"][pn]["gen_tokens"]
            fv_st = token_match_stats(ref_toks, fv_toks)
            sl_st = token_match_stats(ref_toks, sl_toks)
            fv_st["ref_text_preview"] = decode_tokens_via_tiny(ref_toks[:48])[:220]
            fv_st["cand_text_preview"] = decode_tokens_via_tiny(fv_toks[:48])[:220]
            sl_st["cand_text_preview"] = decode_tokens_via_tiny(sl_toks[:48])[:220]
            fullvocab_cmp[pn] = fv_st
            shortlist_cmp[pn] = sl_st
            print(
                f"  [FullVocab Parity] {pn}: match={fv_st['exact_pos_matches']}/{fv_st['ref_len']} "
                f"(LCP={fv_st['longest_common_prefix']}, identical={fv_st['exact_identical']})"
            )
            print(
                f"  [Shortlist Quality] {pn}: match={sl_st['exact_pos_matches']}/{sl_st['ref_len']} "
                f"({sl_st['match_rate'] * 100:.1f}%, LCP={sl_st['longest_common_prefix']})"
            )

        with tempfile.TemporaryDirectory(prefix="nemochonk_full_logits_") as tmpd:
            td = Path(tmpd)
            full_logits_by_len: Dict[str, Any] = {}
            for tag, slice_ids in [
                ("1tok", short_p["token_ids"][:1]),
                ("16tok", short_p["token_ids"][:16]),
            ]:
                cpp_f32 = td / f"cpp_s2k_{tag}.f32"
                rs_f32 = td / f"rs_s2k_{tag}.f32"
                wait_for_clean_vram()
                common.run_logits_dump(
                    common.CPP_BIN, common.MODEL_S2K, slice_ids, cpp_f32, ["--max-ctx", "32768"], all_logits=False, timeout=300
                )
                wait_for_clean_vram()
                common.run_logits_dump(
                    common.RS_BIN, common.MODEL_S2K, slice_ids, rs_f32, ["--max-ctx", "32768", *rs_extra], all_logits=False, timeout=300
                )
                m_res = common.compare_logits(
                    common.read_f32_bin(cpp_f32), common.read_f32_bin(rs_f32), 262144
                )
                full_logits_by_len[tag] = m_res
                print(
                    f"  [Full Logits] s2k {tag} last-pos: cos={m_res['cos_sim']:.6f} "
                    f"max_abs={m_res['max_abs_diff']:.5f} "
                    f"argmax_match={m_res['last_argmax_match']} "
                    f"top5_ov={m_res['last_top5_overlap']}/5"
                )
            full_logit_metrics = full_logits_by_len["16tok"]
        results["parity_full"] = {
            "full_mtp_vocab_greedy": fullvocab_cmp,
            "default_shortlist_vs_cpp": shortlist_cmp,
            "s2k_1tok_logits": full_logits_by_len["1tok"],
            "s2k_16tok_logits": full_logit_metrics,
        }

        # Suite D: nemochonk-nano-s3k quick verification run
        if not args.skip_s3k and common.MODEL_S3K.is_file():
            print("\n=== Suite D: nemochonk-nano-s3k.strata quick verification (--max-ctx 32768) ===")
            s3k_prompt = dict(short_p)
            s3k_prompt["max_new"] = 64
            cpp_s3k = run_suite_serve("cpp_s3k_32k", common.CPP_BIN, common.MODEL_S3K, 32768, [s3k_prompt])
            rs_s3k = run_suite_serve("rs_s3k_32k", common.RS_BIN, common.MODEL_S3K, 32768, [s3k_prompt], extra_args=rs_extra)
            s3k_match = token_match_stats(
                cpp_s3k["cases"]["short_code"]["gen_tokens"],
                rs_s3k["cases"]["short_code"]["gen_tokens"],
            )
            print(
                f"  [S3_K Parity] match={s3k_match['exact_pos_matches']}/{s3k_match['ref_len']} "
                f"(LCP={s3k_match['longest_common_prefix']})"
            )
            results["s3k"] = {"cpp": cpp_s3k, "rs": rs_s3k, "greedy_match": s3k_match}

        # Suite E: Optional variant probe (--s8k-1term-prefill / --s8k-1term / --decode-gpu-experts / --gpu-experts 0)
        if args.probe_variants:
            help_txt = subprocess.run(
                [str(common.RS_BIN), "--help"], text=True, capture_output=True, timeout=10
            ).stdout
            variant_cands = [
                ("decode_gpu_0", ["--decode-gpu-experts", "0"], "--decode-gpu-experts"),
                ("s8k_1term_prefill", ["--s8k-1term-prefill"], "--s8k-1term-prefill"),
                ("s8k_1term", ["--s8k-1term"], "--s8k-1term"),
                ("shortlist_16k", ["--shortlist-vocab", "16384"], "--shortlist-vocab"),
                ("s8k_1term_d0_sl16k", ["--s8k-1term", "--decode-gpu-experts", "0", "--shortlist-vocab", "16384"], "--s8k-1term"),
            ]
            variants_out: Dict[str, Any] = {}
            for vname, vargs, req_flag in variant_cands:
                if req_flag in help_txt:
                    print(f"\n=== Variant Probe: {vname} ({vargs}) ===")
                    variants_out[vname] = run_suite_serve(
                        f"var_{vname}", common.RS_BIN, common.MODEL_S2K, 32768, prompts, extra_args=[*rs_extra, *vargs]
                    )
            if "--s8k-1term" in help_txt:
                with tempfile.TemporaryDirectory(prefix="nemochonk_1t_logits_") as tmpd2:
                    td2 = Path(tmpd2)
                    slice_ids = short_p["token_ids"][:16]
                    cpp_f32 = td2 / "cpp_s2k.f32"
                    rs1t_f32 = td2 / "rs_s2k_1t.f32"
                    wait_for_clean_vram()
                    common.run_logits_dump(
                        common.CPP_BIN, common.MODEL_S2K, slice_ids, cpp_f32, ["--max-ctx", "32768"], all_logits=False, timeout=300
                    )
                    wait_for_clean_vram()
                    common.run_logits_dump(
                        common.RS_BIN, common.MODEL_S2K, slice_ids, rs1t_f32, ["--max-ctx", "32768", "--s8k-1term"], all_logits=False, timeout=300
                    )
                    m1t = common.compare_logits(common.read_f32_bin(cpp_f32), common.read_f32_bin(rs1t_f32), 262144)
                    print(
                        f"  [1-Term S8_K Logits] s2k 16-tok: cos={m1t['cos_sim']:.6f} "
                        f"max_abs={m1t['max_abs_diff']:.5f} argmax_match={m1t['last_argmax_match']} top5_ov={m1t['last_top5_overlap']}/5"
                    )
                    results["s8k_1term_logits"] = m1t
            results["variants"] = variants_out

        # Suite F: HTTP server smoke test on nemochonk-rs
        if not args.skip_http:
            print("\n=== Suite E: nemochonk-rs HTTP /health + /v1/models + /v1/chat/completions ===")
            http_res = run_http_smoke(common.RS_BIN, common.MODEL_S2K, port=18080)
            print(f"  [HTTP] health={http_res['health']} usage={http_res['chat_usage']} timings={http_res['chat_timings']}")
            results["http_smoke"] = http_res

    finally:
        print("\n=== Restoring port-8080 strata-nemochonk background server ===")
        health = restart_port_8080_server()
        results["server_health_restored"] = health

    # Build A/B comparison table and evaluate >= 2.0x speedup gate
    suite_pairs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = [
        ("s2k @ 262144", results["suites"]["s2k_262k"]["cpp"], results["suites"]["s2k_262k"]["rs"]),
        ("s2k @ 32768", results["suites"]["s2k_32k"]["cpp"], results["suites"]["s2k_32k"]["rs"]),
    ]
    if "cpp" in results.get("s3k", {}) and "rs" in results.get("s3k", {}):
        suite_pairs.append(("s3k @ 32768", results["s3k"]["cpp"], results["s3k"]["rs"]))

    s2k_gate_ok, gate_ok, md_table, rows = build_ab_table(suite_pairs, speedup_gate=args.speedup_gate)
    results["ab_rows"] = rows
    results["s2k_gate_passed"] = s2k_gate_ok
    results["gate_passed"] = gate_ok

    full_logits_ok = (
        results["parity_full"]["s2k_1tok_logits"]["cos_sim"] >= 0.9995
        and results["parity_full"]["s2k_16tok_logits"]["cos_sim"] >= 0.9995
    )
    full_greedy_ok = all(
        v["exact_identical"] for v in results["parity_full"]["full_mtp_vocab_greedy"].values()
    )
    results["full_parity_ok"] = full_logits_ok and full_greedy_ok

    fv_lines = []
    for pn, st in results["parity_full"]["full_mtp_vocab_greedy"].items():
        fv_lines.append(
            f"  - `{pn}` (`--full-mtp-vocab`): {st['exact_pos_matches']}/{st['ref_len']} exact "
            f"(LCP={st['longest_common_prefix']}, identical={st['exact_identical']})"
        )
    sl_lines = []
    for pn, st in results["parity_full"]["default_shortlist_vs_cpp"].items():
        sl_lines.append(
            f"  - `{pn}` (default shortlist): {st['exact_pos_matches']}/{st['ref_len']} "
            f"({st['match_rate'] * 100:.1f}%, LCP={st['longest_common_prefix']})"
        )
    mem_lines = []
    for sname, sdict in results["suites"].items():
        for eng in ("cpp", "rs"):
            ed = sdict[eng]
            mem_lines.append(
                f"  - `{sname}/{eng}`: load={ed.get('load_s')}s, vram={ed.get('vram_gib')} GiB, "
                f"ram={ed.get('ram_gib')} GiB, info={ed.get('info')}"
            )

    var_md: List[str] = []
    if results.get("variants"):
        var_pairs = [(f"var:{vn} @ 32768", results["suites"]["s2k_32k"]["cpp"], vd) for vn, vd in results["variants"].items()]
        _, _, var_table, _ = build_ab_table(var_pairs, speedup_gate=args.speedup_gate)
        var_md = ["", "## Variant Probe Comparison (vs C++ @ 32768)", "", var_table, ""]
        if results.get("s8k_1term_logits"):
            m1t = results["s8k_1term_logits"]
            var_md.append(
                f"- `--s8k-1term` 16-tok logits vs C++: `cos={m1t['cos_sim']:.6f}`, "
                f"`max_abs={m1t['max_abs_diff']:.5f}`, `argmax_match={m1t['last_argmax_match']}`, `top5_ov={m1t['last_top5_overlap']}/5`"
            )

    report_md = [
        "# nemochonk-rs vs strata-nemochonk A/B Benchmark & Parity Report",
        "",
        f"Timestamp: {results['timestamp']}",
        "",
        "## A/B Throughput Comparison",
        "",
        md_table,
        *var_md,
        "",
        "## Parity & Telemetry Summary",
        "",
        f"- Speedup gate S2_K (>= {args.speedup_gate:.1f}x on BOTH prefill_tps and decode_tps): **{'PASS' if s2k_gate_ok else 'FAIL'}**",
        f"- Speedup gate All Suites (>= {args.speedup_gate:.1f}x): **{'PASS' if gate_ok else 'FAIL'}**",
        f"- Full-model 1-tok logits cosine sim: **{results['parity_full']['s2k_1tok_logits']['cos_sim']:.6f}** (max_abs={results['parity_full']['s2k_1tok_logits']['max_abs_diff']:.5f}, argmax_match={results['parity_full']['s2k_1tok_logits']['last_argmax_match']})",
        f"- Full-model 16-tok logits cosine sim: **{results['parity_full']['s2k_16tok_logits']['cos_sim']:.6f}** (max_abs={results['parity_full']['s2k_16tok_logits']['max_abs_diff']:.5f}, argmax_match={results['parity_full']['s2k_16tok_logits']['last_argmax_match']})",
        f"- Full-model `--full-mtp-vocab` greedy parity: **{'PASS' if full_greedy_ok else 'FAIL'}**",
        *fv_lines,
        "- Default shortlist vs C++ greedy match:",
        *sl_lines,
        "- Memory & init stats:",
        *mem_lines,
        f"- Port 8080 server restored: `{json.dumps(results['server_health_restored'])}`",
        "",
    ]

    (common.BENCH_DIR / "ab_results.json").write_text(json.dumps(results, indent=2))
    (common.BENCH_DIR / "ab_report.md").write_text("\n".join(report_md))

    print("\n" + "\n".join(report_md))
    print(f"Saved -> {common.BENCH_DIR / 'ab_results.json'}")
    print(f"Saved -> {common.BENCH_DIR / 'ab_report.md'}")

    if not results["full_parity_ok"]:
        print("FAIL: Full-model parity check failed!", file=sys.stderr)
        return 3
    if not gate_ok:
        print(f"FAIL: Speedup gate (>= {args.speedup_gate:.1f}x) not yet met across all cases.", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
