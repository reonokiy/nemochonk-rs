# nemochonk-rs

Zero-`crates.io`-dependency Rust + AMD RDNA 4 (`gfx1201`) HIP + AMD Zen 5 (`AVX-512 VNNI/VBMI`) inference engine for `NemoChonk-Nano-95B-A7B-Preview` `.strata` packs (`S2_K` / `S3_K` routed experts, `S8_K` trunk, `MXFP4`, and companion 1-layer MTP).

## Crate Layout

- `crates/strata-core`: `.strata` container reader (`libzstd.so.1` FFI), manifest parser, Tekken tokenizer, JSON/tool-call formatting, routing profile loader, and scalar dequantization/FWHT64 references.
- `crates/cpu-kernels`: Lock-free spin-barrier CPU expert pool with Zen 5 `AVX-512 VNNI/VBMI` `S2_K`/`S3_K`/`S8_K` kernels, fused Phase-1 -> Phase-2 execution, and `tc <= 32` fused Phase-2 combine.
- `crates/gpu-kernels`: Custom HIP kernels compiled with `hipcc --genco -O3 --offload-arch=gfx1201` (zero VGPR spills across 737 kernels), W32 planar tile repacking, raw `libamdhip64.so` FFI, `HipGraphExec` wrapper, and GPU suffix matcher.
- `crates/engine`: End-to-end `NemoEngine` runner, joint Target + MTP VRAM placement, autonomous PCIe doorbell CPU-GPU MoE overlap, paged FP8 E4M3 KV cache, CLI, line-protocol `--serve`, and OpenAI-compatible HTTP server.
- `bench`: Tiny/full parity scripts, component profiling helpers, `ref_tiny/` reference tensors, and the latest A/B report (`bench/ab_report.md`).

## Architecture Highlights

- **Zero external Rust dependencies**: Pure `std` + `core::arch::x86_64` + raw FFI to `libc`, `libzstd.so.1`, and `libamdhip64.so`.
- **W32 planar tile repacking & mixed-precision matmul**: Coalesced 8-row planar tiles for RDNA 4 wave32 `sdot4` and `wmma_i32_16x16x16_iu8_w32_gfx12`, using 2-term Q8_G64 activations on `S8_K` trunk projections and 1-term on `S2_K`/`S3_K` routed experts (default path).
- **4-bit bitplane 262k vocab head**: Exact top-1/top-3 greedy verification and draft scoring using a 4-bit MSB bitplane scan (`vhead_bitplane_argmax` / `vhead_bitplane_draft_top3`) plus `65,536`-token dynamic shortlist for MTP drafting.
- **Hybrid speculative decoding with `HipGraphExec`**: Zero-sync GPU `SuffixIndex` + persistent multi-beam 1-layer MTP chain (`d=1` 2-beam, `d>=2` 3-beam) captured in HIP graphs with exact DP longest-path tree acceptance.
- **Autonomous CPU-GPU MoE overlap**: Early shortcut-MoE prologue dispatches routed cold experts to the Zen 5 CPU pool over a zero-copy PCIe doorbell ring while the GPU executes mixers, shared FFNs, and hot resident MoE experts concurrently.
- **Compact long context**: 4096-token FP8 E4M3 paged KV cache across 40 transformer blocks (32 GDP + 8 DSA) with prefix caching and in-place tree-gated GDP recurrence (`v_head_dim == 64`).

## Requirements

- Linux x86_64 with AMD ROCm (`hipcc`, `libamdhip64.so`) targeting `gfx1201` (Radeon RX 9070 XT).
- `libzstd.so.1` and a Zen 5 (or AVX-512 VNNI/VBMI) CPU; scalar fallback is provided.
- `.strata` model packs (not included in this repository), e.g. `nemochonk-nano-s2k.strata` and `nemochonk-nano-s3k.strata`.

## Build & Test

```sh
cargo build --release
HIP_VISIBLE_DEVICES=0 cargo test --release --workspace -- --test-threads=1
```

If `.strata` packs are stored outside `../packs/nemochonk-nano`, set `STRATA_PACKS_DIR=/path/to/packs/nemochonk-nano`.

## Usage

```sh
# Print model and placement info
./target/release/nemochonk-rs --model /path/to/nemochonk-nano-s2k.strata --info

# Start OpenAI-compatible HTTP server (/health, /v1/models, /v1/chat/completions)
HIP_VISIBLE_DEVICES=0 ./target/release/nemochonk-rs \
  --model /path/to/nemochonk-nano-s2k.strata \
  --max-ctx 32768 \
  --port 18080

# Run tiny parity checks
STRATA_PACKS_DIR=/path/to/packs/nemochonk-nano \
  HIP_VISIBLE_DEVICES=0 python3 bench/run_parity.py --mode tiny --include-mxfp4

# Run full A/B benchmark against strata-nemochonk
STRATA_ROOT=/path/to/strata \
  HIP_VISIBLE_DEVICES=0 python3 bench/run_ab_bench.py
```

## Measured Benchmarks (`bench/ab_report.md`)

Measured on AMD Radeon RX 9070 XT (`gfx1201`, 16 GB VRAM) + AMD Ryzen 9 9950X (15 default worker threads), zero `NEMO_*` env overrides, `2026-12-19 10:25:02`:

| Suite | Prompt | Tok (in->out) | C++ PP (t/s) | Rust PP (t/s) | PP Speedup | C++ TG (t/s) | Rust TG (t/s) | TG Speedup | C++ Hit / MTP | Rust Hit / MTP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `s2k @ 262144` | `short_code` | `27->128` | 448.8 | 918.7 | **2.05x** | 80.8 | 131.6 | **1.63x** | 76.8% / 2.10 | 85.6% / 2.49 |
| `s2k @ 262144` | `medium_prose` | `304->256` | 1050.3 | 2427.7 | **2.31x** | 116.0 | 396.3 | **3.42x** | 70.1% / 3.23 | 80.9% / 9.14 |
| `s2k @ 262144` | `long_prefill` | `1247->64` | 1027.1 | 2705.6 | **2.63x** | 71.6 | 161.7 | **2.26x** | 68.8% / 2.33 | 81.7% / 3.20 |
| `s2k @ 32768` | `short_code` | `27->128` | 446.6 | 930.1 | **2.08x** | 80.5 | 124.4 | **1.55x** | 84.7% / 2.12 | 85.3% / 2.38 |
| `s2k @ 32768` | `medium_prose` | `304->256` | 1214.9 | 2434.3 | **2.00x** | 115.9 | 396.8 | **3.42x** | 78.3% / 3.23 | 81.1% / 9.14 |
| `s2k @ 32768` | `long_prefill` | `1247->64` | 1194.8 | 2656.4 | **2.22x** | 74.4 | 122.5 | **1.65x** | 77.1% / 2.48 | 82.0% / 2.33 |
| `s3k @ 32768` | `short_code` | `27->64` | 338.8 | 525.7 | **1.55x** | 90.2 | 58.3* | **0.65x** | 77.3% / 2.42 | 78.9% / 2.86 |

`*` Transient stall in the official run; clean-VRAM sweep measured `120.9 t/s` (`23.69 ms/st`, `1.34x`) at `NEMO_TREE_GEAR=8,4`.

### Verification Summary

- Workspace tests: `102 passed; 0 failed; 13 ignored` (`0` warnings, `0` VGPR spills).
- Tiny parity (`--include-mxfp4`): `55/55 PASS`.
- Full-model `s2k` logits (`--all-logits`): `1-tok cos=1.000000` (`max_abs=0.00625`), `16-tok cos=0.999965` (`max_abs=0.20825`, `argmax_match=True`).
- Determinism (`DET s16`): `r1 vs r2 max_abs=0.000000`.
- Default greedy match: `s2k medium_prose 256/256`, `s3k short_code 64/64`.
- `--full-mtp-vocab` greedy parity: `short_code 59/128`, `medium_prose 137/256` (diverges on tight ~0.01–0.4 logit ties; reference C++ `w2` uses non-deterministic `atomicAdd`).
- HTTP smoke (`:18080`): PASS (`prefill_tps=671.505`, `decode_tps=193.349`).
