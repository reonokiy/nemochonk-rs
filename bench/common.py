#!/usr/bin/env python3
"""Shared utilities for nemochonk-rs parity verification and A/B benchmarking."""
from __future__ import annotations

import array
import json
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

NEMOCHONK_RS_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = Path(os.environ.get("STRATA_ROOT", str(NEMOCHONK_RS_ROOT.parent)))
CPP_BIN = Path(
    os.environ.get(
        "STRATA_CPP_BIN",
        str(REPO_ROOT / "engine/build-nemochonk/src/nemochonk/strata-nemochonk"),
    )
)
RS_BIN = Path(
    os.environ.get(
        "NEMOCHONK_RS_BIN",
        str(NEMOCHONK_RS_ROOT / "target/release/nemochonk-rs"),
    )
)
PACKS_DIR = Path(
    os.environ.get("STRATA_PACKS_DIR", str(REPO_ROOT / "packs/nemochonk-nano"))
)
BENCH_DIR = NEMOCHONK_RS_ROOT / "bench"

PID8080_FILE = Path("/tmp/strata-nemochonk-8080.pid")
LOG8080_FILE = Path("/tmp/strata-nemochonk-8080.log")

MODEL_S2K = PACKS_DIR / "nemochonk-nano-s2k.strata"
MODEL_S3K = PACKS_DIR / "nemochonk-nano-s3k.strata"
TINY_S2K = PACKS_DIR / "tiny_test.strata"
TINY_MTP = PACKS_DIR / "tiny_test_mtp.strata"
TINY_S3K = PACKS_DIR / "tiny_test_s3k.strata"
TINY_S8K = PACKS_DIR / "tiny_test_s8k.strata"
TINY_MXFP4 = PACKS_DIR / "tiny_test_mxfp4_s8k.strata"

# GPU 0 (RX 9070 XT) has 17,095,983,104 bytes (~17.10 GB decimal / 15.92 GiB binary).
# After stopping PID 2029746 (~16.15 GB), free VRAM is ~16.6-16.8 GB decimal.
CLEAN_VRAM_FREE_MIN_BYTES = 16_000_000_000

# Calibrated non-overlapping benchmark prompts.
# Distinct chat prefixes / system tags guarantee common prefix <= 3 tokens so prefix cache never triggers.
BENCH_PROMPT_SPECS: List[Dict[str, Any]] = [
    {
        "name": "short_code",
        "description": "Short code prompt (27 prompt tokens -> 128 gen tokens)",
        "chat": True,
        "system": "",
        "reasoning_effort": "high",
        "prompt": "Implement a thread-safe Rust ring buffer with clear unit tests.",
        "max_new": 128,
        "temperature": 0.0,
    },
    {
        "name": "medium_prose",
        "description": "Medium prose prompt (~304 prompt tokens -> 256 gen tokens)",
        "chat": True,
        "system": "Case M",
        "reasoning_effort": "high",
        "prompt": (
            "Explain the architecture and performance trade-offs of running a 95-billion-parameter sparse "
            "Mixture-of-Experts transformer across a consumer workstation equipped with an AMD Radeon RX 9070 XT "
            "(16 GB VRAM, RDNA 4) and an AMD Ryzen 9 9950X (16 Zen 5 cores with AVX-512 VNNI, dual CCD, 64 MB L3 "
            "cache, and DDR5 memory). Address four engineering dimensions in detail:\n"
            "1. Quantization layout and transform choices: compare 2-bit and 3-bit superblock codecs (S2_K and S3_K) "
            "paired with 64-point Fast Walsh-Hadamard transforms (FWHT64) on routed experts versus 8-bit S8_K "
            "quantization for trunk projections, embeddings, and output head.\n"
            "2. Hot-expert VRAM placement: explain why profiling routed expert frequencies across coding workloads "
            "stores the hottest experts in GPU VRAM while keeping cold experts in hugepage host RAM.\n"
            "3. CPU-GPU concurrency: analyze how dispatching routed MoE prologues before the mixer lets 16 CPU cores "
            "compute cold experts over a PCIe doorbell while GPU runs mixer, shared FFN, and hot GPU MoE kernels.\n"
            "4. Long context: explain how 4096-token FP8 E4M3 KV pages keep VRAM compact across 40 transformer blocks and deep speculative loops."
        ),
        "max_new": 256,
        "temperature": 0.0,
    },
    {
        "name": "long_prefill",
        "description": "Long prefill prompt (~1536 prompt tokens -> 64 gen tokens)",
        "chat": True,
        "system": "Case L",
        "reasoning_effort": "high",
        "prompt": (
            "Explain the architecture and performance trade-offs of running a 95-billion-parameter sparse "
            "Mixture-of-Experts transformer across a consumer workstation equipped with an AMD Radeon RX 9070 XT "
            "(16 GB VRAM, RDNA 4) and an AMD Ryzen 9 9950X (16 Zen 5 cores with AVX-512 VNNI, dual CCD, 64 MB L3 "
            "cache, and DDR5 memory). Address every subsystem below in technical detail.\n\n"
            "Part A: Quantization layout and transform choices. Compare 2-bit and 3-bit superblock codecs (S2_K and "
            "S3_K) paired with 64-point Fast Walsh-Hadamard transforms (FWHT64) on routed experts versus 8-bit S8_K "
            "quantization for dense trunk projections, token embeddings, and the language model head. Explain how "
            "superblock scales (256 weights per superblock, four 64-element groups) interact with INT8 dot-product "
            "instructions on both RDNA 4 (sdot4 / wmma_i32_16x16x16_iu8_w32_gfx12) and Zen 5 AVX-512 VNNI "
            "(vpdpbusd). Discuss why 1-term Q8_G64 activation quantization is sufficient for S2_K..S4_K experts while "
            "2-term Q8_G64 preserves higher accuracy for S8_K trunk projections and output logits.\n\n"
            "Part B: Hot-expert VRAM placement and Multi-Token Prediction (MTP) co-residency. Explain why profiling "
            "routed expert frequencies across representative coding and reasoning workloads stores the hottest 35 to "
            "45 percent of Target routed experts in GPU VRAM while leaving the cold tail in 2 MiB transparent "
            "hugepage host RAM. Analyze why reserving ~880 MB for 100 percent of MTP routed experts in GPU VRAM "
            "prevents CPU-GPU synchronization stalls inside speculative draft loops.\n\n"
            "Part C: Autonomous CPU-GPU concurrency via zero-copy PCIe mapped doorbell. Detail how dispatching the "
            "shortcut_moe_pos1 prologue prior to the Gated DeltaNet or Sparse MQA mixer lets GPU write routing "
            "indices, weights, and rotated latent states into pinned mapped host memory and release a monotonically "
            "increasing sequence counter using system-scope atomics. While the GPU executes mixer projections, "
            "recurrent scans or sparse attention, shared FFN, and grouped GPU MoE kernels, all 16 pinned Zen 5 "
            "cores immediately compute the cold experts in parallel and publish a completion sequence word back to "
            "coherent mapped memory so the GPU merges both branches without host round-trips.\n\n"
            "Part D: Zen 5 AVX-512 micro-kernel optimizations. Explain how folding the 1/255 scale factor into "
            "per-token activation scales once per token eliminates inner-loop floating-point division instructions "
            "(vdivps), how r4 x mt ZMM tiling amortizes weight loads across speculative verification batches of "
            "Tc=2..5 tokens, how vpermb and vpternlogd unpack packed 2-bit and 3-bit lanes efficiently, and how "
            "L2 software prefetching paired with physical-core pinning across both CCDs maximizes DDR5 bandwidth.\n\n"
            "Part E: RDNA 4 GPU kernel optimizations. Explain how fusing wide residual stream reads, RMSNorm, and "
            "single- or two-term Q8_G64 quantization into one kernel eliminates intermediate global memory traffic "
            "and cuts kernel launch overhead across 40 transformer blocks. Describe how wave32-coalesced planar "
            "expert repacking turns unaligned superblock strides into aligned uint4 loads across 32 lanes, and how "
            "grouped active-expert scheduling reads each hit GPU expert matrix only once per verification step.\n\n"
            "Part F: Speculative decoding with shortlist draft head and dynamic confidence-gated depth. Explain how "
            "scoring the top 32768 frequent vocabulary rows plus up to 2048 unique context token IDs cuts MTP draft "
            "logit bandwidth by roughly 8x while preserving mathematically lossless rejection sampling on the full "
            "262144-token target verification pass. Analyze how top-1 minus top-2 logit margin dynamically stops "
            "drafting early when uncertain or extends draft depth up to 4 when confident, and how Gated DeltaNet "
            "recurrent state checkpointing rolls back rejected draft branches cleanly.\n\n"
            "Part G: Long-context memory management and serving methodology. Describe how on-demand 4096-token pages "
            "with FP8 E4M3 quantization for both KV cache and DSA indexer keys keep idle VRAM overhead small even "
            "at max_ctx=262144, how 4-pass radix selection extracts the top 2048 sparse keys per query, and how "
            "verifying raw FP32 logit cosine similarity, exact greedy token parity, and zero cached prefix tokens "
            "(cached=0) guarantees rigorous correctness and reproducible head-to-head benchmarking.\n\n"
            "Part H: Multi-chunk prefill scheduling and memory-hierarchy telemetry. During a 1536-token prefill split "
            "into 512-token chunks, RDNA 4 INT8 WMMA matrix multiplies dominate the dense trunk projections while "
            "grouped active-expert batches saturate both GPU GDDR6 and host DDR5 channels. Show how to account for "
            "host-to-device embedding transfers, wide residual stream updates across four residual streams, Gated "
            "DeltaNet convolutional state updates (kernel width 4) and recurrent decay scans across heads, sparse "
            "multi-query attention scoring over the top-2048 DSA indexer keys, and deterministic bucketed CPU "
            "reduction across 16 pinned worker threads.\n\n"
            "Part I: Roofline modeling and practical deployment constraints. Derive the arithmetic intensity crossover "
            "between memory-bound GEMV decode and compute-bound WMMA prefill, analyze PCIe Gen4/Gen5 doorbell polling "
            "overhead versus host-wait synchronization, explain why maintaining byte-level compatibility with .strata "
            "v1.0/v1.1 headers and Mistral v15 chat templates simplifies integration with existing tooling, and "
            "outline systematic profiling counters to isolate bottlenecks across trunk linear layers, attention, "
            "Gated DeltaNet scans, shared FFN, GPU routed experts, CPU routed experts, and MTP verification."
        ),
        "max_new": 64,
        "temperature": 0.0,
    },
]


def default_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = "0"
    return env


def get_gpu0_vram() -> Tuple[int, int, int]:
    """Return (total_bytes, used_bytes, free_bytes) for GPU 0 via rocm-smi."""
    out = subprocess.check_output(
        ["rocm-smi", "--showmeminfo", "vram"], text=True, stderr=subprocess.STDOUT
    )
    m_tot = re.search(r"GPU\[0\]\s*:\s*VRAM Total Memory \(B\):\s*(\d+)", out)
    m_used = re.search(r"GPU\[0\]\s*:\s*VRAM Total Used Memory \(B\):\s*(\d+)", out)
    if not m_tot or not m_used:
        raise RuntimeError(f"Could not parse GPU[0] VRAM from rocm-smi:\n{out}")
    tot = int(m_tot.group(1))
    used = int(m_used.group(1))
    return tot, used, max(0, tot - used)


def find_port_8080_pids() -> List[int]:
    """Locate any running strata-nemochonk processes serving --port 8080."""
    pids: List[int] = []
    if PID8080_FILE.is_file():
        try:
            pid = int(PID8080_FILE.read_text().strip())
            if pid > 0:
                os.kill(pid, 0)
                pids.append(pid)
        except Exception:
            pass
    res = subprocess.run(
        ["pgrep", "-f", r"strata-nemochonk.*--port\s+8080"],
        text=True,
        capture_output=True,
    )
    for ln in res.stdout.splitlines():
        ln = ln.strip()
        if ln.isdigit():
            pid = int(ln)
            if pid not in pids:
                pids.append(pid)
    return pids


def read_f32_bin(path: Path) -> array.array:
    raw = path.read_bytes()
    if len(raw) % 4 != 0:
        raise ValueError(f"{path}: byte size {len(raw)} is not divisible by 4")
    arr = array.array("f")
    arr.frombytes(raw)
    return arr


def _vec_metrics(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    if len(a) != len(b):
        raise ValueError(f"Length mismatch: {len(a)} vs {len(b)}")
    dot = 0.0
    na = 0.0
    nb = 0.0
    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    max_idx = -1
    for i, (x, y) in enumerate(zip(a, b)):
        if math.isnan(x) or math.isnan(y) or math.isinf(x) or math.isinf(y):
            raise ValueError(f"Non-finite logit at index {i}: ref={x}, cand={y}")
        dot += x * y
        na += x * x
        nb += y * y
        d = abs(x - y)
        sum_abs += d
        sum_sq += d * d
        if d > max_abs:
            max_abs = d
            max_idx = i
    denom = math.sqrt(na) * math.sqrt(nb)
    cos_sim = (dot / denom) if denom > 0.0 else (1.0 if na == 0.0 and nb == 0.0 else 0.0)
    n = len(a)
    return {
        "n": n,
        "cos_sim": cos_sim,
        "max_abs_diff": max_abs,
        "max_abs_idx": max_idx,
        "mean_abs_diff": sum_abs / n if n else 0.0,
        "rmse": math.sqrt(sum_sq / n) if n else 0.0,
    }


def _topk(vec: Sequence[float], k: int = 5) -> List[Tuple[int, float]]:
    return sorted(enumerate(vec), key=lambda kv: kv[1], reverse=True)[:k]


def compare_logits(
    ref_arr: array.array, cand_arr: array.array, vocab_size: int
) -> Dict[str, Any]:
    if len(ref_arr) != len(cand_arr):
        raise ValueError(
            f"Logit length mismatch: ref={len(ref_arr)} floats vs cand={len(cand_arr)} floats"
        )
    if vocab_size <= 0 or len(ref_arr) % vocab_size != 0:
        raise ValueError(
            f"Total floats {len(ref_arr)} not divisible by vocab_size={vocab_size}"
        )
    n_pos = len(ref_arr) // vocab_size
    overall = _vec_metrics(ref_arr, cand_arr)

    min_pos_cos = 1.0
    worst_pos = 0
    pos_metrics: List[Dict[str, Any]] = []
    argmax_matches = 0
    for p in range(n_pos):
        s = p * vocab_size
        e = s + vocab_size
        ra = ref_arr[s:e]
        ca = cand_arr[s:e]
        pm = _vec_metrics(ra, ca)
        ref_top5 = _topk(ra, 5)
        cand_top5 = _topk(ca, 5)
        am_ref = ref_top5[0][0]
        am_cand = cand_top5[0][0]
        if am_ref == am_cand:
            argmax_matches += 1
        pm["pos"] = p
        pm["argmax_ref"] = am_ref
        pm["argmax_cand"] = am_cand
        pm["argmax_match"] = am_ref == am_cand
        pm["top5_ref"] = ref_top5
        pm["top5_cand"] = cand_top5
        pos_metrics.append(pm)
        if pm["cos_sim"] < min_pos_cos:
            min_pos_cos = pm["cos_sim"]
            worst_pos = p

    last = pos_metrics[-1]
    ref_t5_ids = {tid for tid, _ in last["top5_ref"]}
    cand_t5_ids = {tid for tid, _ in last["top5_cand"]}
    return {
        "vocab_size": vocab_size,
        "n_positions": n_pos,
        "cos_sim": overall["cos_sim"],
        "min_pos_cos_sim": min_pos_cos,
        "worst_pos": worst_pos,
        "worst_pos_metrics": pos_metrics[worst_pos],
        "max_abs_diff": overall["max_abs_diff"],
        "mean_abs_diff": overall["mean_abs_diff"],
        "rmse": overall["rmse"],
        "argmax_matches": argmax_matches,
        "last_argmax_ref": last["argmax_ref"],
        "last_argmax_cand": last["argmax_cand"],
        "last_argmax_match": last["argmax_match"],
        "last_top5_ref": last["top5_ref"],
        "last_top5_cand": last["top5_cand"],
        "last_top5_overlap": len(ref_t5_ids & cand_t5_ids),
    }


def parse_kv_tokens(line: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in line.split():
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


@dataclass
class ServeGenResult:
    tokens: List[int] = field(default_factory=list)
    prompt_tokens: int = 0
    cached_tokens: int = 0
    generated_tokens: int = 0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    prefill_tps: float = 0.0
    decode_tps: float = 0.0
    finish_reason: str = ""
    gpu_hits: Optional[int] = None
    total_routed: Optional[int] = None
    gpu_hit_rate: Optional[float] = None
    mtp_acc: Optional[int] = None
    mtp_draft: Optional[int] = None
    mtp_steps: Optional[int] = None
    mtp_accept_rate: Optional[float] = None
    mtp_tok_per_step: Optional[float] = None


@dataclass
class ServeSessionResult:
    cmd: List[str]
    returncode: int
    stdout: str
    stderr: str
    info: Dict[str, str]
    load_s: Optional[float]
    vram_gib: Optional[float]
    ram_gib: Optional[float]
    ids_list: List[List[int]]
    texts: List[str]
    gens: List[ServeGenResult]


def run_serve_session(
    bin_path: Path,
    model_path: Path,
    extra_args: Sequence[str],
    commands: Sequence[str],
    timeout: int = 600,
) -> ServeSessionResult:
    cmd = [str(bin_path), "--model", str(model_path), *extra_args, "--serve"]
    stdin_text = "\n".join(commands) + "\nQUIT\n"
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        env=default_env(),
        timeout=timeout,
    )
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}, {elapsed:.2f}s): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )

    info: Dict[str, str] = {}
    ids_list: List[List[int]] = []
    texts: List[str] = []
    gens: List[ServeGenResult] = []
    cur_tokens: List[int] = []
    cur_pp: Optional[Tuple[int, int, float, float]] = None

    for raw_ln in proc.stdout.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("INFO "):
            info = parse_kv_tokens(ln[5:])
        elif ln.startswith("ERR "):
            raise RuntimeError(
                f"--serve returned error: {ln}\nCMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr[-1500:]}"
            )
        elif ln.startswith("IDS "):
            body = ln[4:].strip()
            ids_list.append([int(x) for x in body.split(",") if x] if body else [])
        elif ln.startswith("TEXT "):
            texts.append(json.loads(ln[5:]))
        elif ln.startswith("T "):
            cur_tokens.append(int(ln[2:].strip()))
        elif ln.startswith("PP "):
            parts = ln.split()
            if len(parts) >= 5:
                cur_pp = (int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4]))
        elif ln.startswith("DONE "):
            parts = ln.split()
            gen_n = int(parts[1])
            prompt_n = int(parts[2])
            pp_ms = float(parts[3])
            dec_ms = float(parts[4])
            fin = parts[5] if len(parts) >= 6 else "unknown"
            pp_tps = (
                cur_pp[3]
                if cur_pp is not None and cur_pp[3] > 0.0
                else (prompt_n * 1000.0 / pp_ms if pp_ms > 0.0 else 0.0)
            )
            dec_tps = (gen_n * 1000.0 / dec_ms) if dec_ms > 0.0 else 0.0
            gens.append(
                ServeGenResult(
                    tokens=cur_tokens,
                    prompt_tokens=prompt_n,
                    generated_tokens=gen_n,
                    prefill_ms=pp_ms,
                    decode_ms=dec_ms,
                    prefill_tps=pp_tps,
                    decode_tps=dec_tps,
                    finish_reason=fin,
                )
            )
            cur_tokens = []
            cur_pp = None

    # Enrich from stderr telemetry if present
    load_s = None
    vram_gib = None
    ram_gib = None
    serve_gen_lines: List[Dict[str, str]] = []
    for raw_ln in proc.stderr.splitlines():
        m_load = re.search(
            r"loaded in ([0-9.]+)s.*VRAM=([0-9.]+)\s*GiB.*RAM=([0-9.]+)\s*GiB", raw_ln
        )
        if m_load:
            load_s = float(m_load.group(1))
            vram_gib = float(m_load.group(2))
            ram_gib = float(m_load.group(3))
        if "serve_gen " in raw_ln:
            idx = raw_ln.index("serve_gen ") + len("serve_gen ")
            serve_gen_lines.append(parse_kv_tokens(raw_ln[idx:]))

    if len(serve_gen_lines) == len(gens):
        for g, sg in zip(gens, serve_gen_lines):
            if "cached" in sg:
                g.cached_tokens = int(sg["cached"])
            if "gpu_hits" in sg and "total_routed" in sg:
                g.gpu_hits = int(sg["gpu_hits"])
                g.total_routed = int(sg["total_routed"])
                if g.total_routed > 0:
                    g.gpu_hit_rate = g.gpu_hits / g.total_routed
            if "mtp_acc" in sg and "mtp_draft" in sg and "mtp_steps" in sg:
                g.mtp_acc = int(sg["mtp_acc"])
                g.mtp_draft = int(sg["mtp_draft"])
                g.mtp_steps = int(sg["mtp_steps"])
                if g.mtp_draft > 0:
                    g.mtp_accept_rate = g.mtp_acc / g.mtp_draft
                if g.mtp_steps > 0:
                    g.mtp_tok_per_step = (g.mtp_acc + g.mtp_steps) / g.mtp_steps
                    # If decode_tps wasn't available, keep computed one; prefill_tps accounts for cached if any
                    fresh = max(0, g.prompt_tokens - g.cached_tokens)
                    if g.prefill_ms > 0.0 and fresh > 0:
                        g.prefill_tps = fresh * 1000.0 / g.prefill_ms

    return ServeSessionResult(
        cmd=cmd,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        info=info,
        load_s=load_s,
        vram_gib=vram_gib,
        ram_gib=ram_gib,
        ids_list=ids_list,
        texts=texts,
        gens=gens,
    )


def resolve_bench_prompts(bin_path: Path = CPP_BIN) -> List[Dict[str, Any]]:
    """Tokenize BENCH_PROMPT_SPECS via tiny_test + tekken.json (<20 MB VRAM)."""
    tok_cmds = []
    for spec in BENCH_PROMPT_SPECS:
        payload: Dict[str, Any] = {
            "prompt": spec["prompt"],
            "chat": spec["chat"],
            "reasoning_effort": spec["reasoning_effort"],
        }
        if spec.get("system"):
            payload["system"] = spec["system"]
        tok_cmds.append("TOK " + json.dumps(payload))

    res = run_serve_session(
        bin_path=bin_path,
        model_path=TINY_S2K,
        extra_args=["--max-ctx", "512", "--chunk", "64", "--vram-reserve-mb", "256"],
        commands=tok_cmds,
        timeout=60,
    )
    if len(res.ids_list) != len(BENCH_PROMPT_SPECS):
        raise RuntimeError(
            f"Expected {len(BENCH_PROMPT_SPECS)} IDS lines, got {len(res.ids_list)}"
        )

    resolved: List[Dict[str, Any]] = []
    for spec, ids in zip(BENCH_PROMPT_SPECS, res.ids_list):
        item = dict(spec)
        item["token_ids"] = ids
        item["n_prompt_tokens"] = len(ids)
        resolved.append(item)
    return resolved


def run_logits_dump(
    bin_path: Path,
    model_path: Path,
    token_ids: Sequence[int],
    out_path: Path,
    extra_args: Sequence[str],
    all_logits: bool = True,
    timeout: int = 300,
) -> Dict[str, Any]:
    tok_arg = ",".join(str(t) for t in token_ids)
    cmd = [
        str(bin_path),
        "--model",
        str(model_path),
        *extra_args,
        "--tokens",
        tok_arg,
        "--logits-dump",
        str(out_path),
    ]
    if all_logits:
        cmd.append("--all-logits")
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        env=default_env(),
        timeout=timeout,
    )
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"logits-dump failed (rc={proc.returncode}, {elapsed:.2f}s): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return {
        "cmd": cmd,
        "elapsed_s": elapsed,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "path": out_path,
    }


def query_info(bin_path: Path, model_path: Path, timeout: int = 30) -> Dict[str, str]:
    proc = subprocess.run(
        [str(bin_path), "--model", str(model_path), "--info"],
        text=True,
        capture_output=True,
        env=default_env(),
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"--info failed on {model_path} ({bin_path}): rc={proc.returncode}\n{proc.stderr}"
        )
    return parse_kv_tokens(proc.stdout.strip())
