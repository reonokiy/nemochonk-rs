# nemochonk-rs vs strata-nemochonk A/B Benchmark & Parity Report

Timestamp: 2026-12-19 10:25:02

## A/B Throughput Comparison

| Suite | Prompt | Tok (in->out) | C++ PP (t/s) | Rust PP (t/s) | PP Speedup | C++ TG (t/s) | Rust TG (t/s) | TG Speedup | C++ Hit / MTP | Rust Hit / MTP | Gate (>=2.0x) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| s2k @ 262144 | short_code | 27->128 | 448.8 | 918.7 | **2.05x** | 80.8 | 131.6 | **1.63x** | 76.8% / 2.10 | 85.6% / 2.49 | FAIL |
| s2k @ 262144 | medium_prose | 304->256 | 1050.3 | 2427.7 | **2.31x** | 116.0 | 396.3 | **3.42x** | 70.1% / 3.23 | 80.9% / 9.14 | PASS |
| s2k @ 262144 | long_prefill | 1247->64 | 1027.1 | 2705.6 | **2.63x** | 71.6 | 161.7 | **2.26x** | 68.8% / 2.33 | 81.7% / 3.20 | PASS |
| s2k @ 32768 | short_code | 27->128 | 446.6 | 930.1 | **2.08x** | 80.5 | 124.4 | **1.55x** | 84.7% / 2.12 | 85.3% / 2.38 | FAIL |
| s2k @ 32768 | medium_prose | 304->256 | 1214.9 | 2434.3 | **2.00x** | 115.9 | 396.8 | **3.42x** | 78.3% / 3.23 | 81.1% / 9.14 | PASS |
| s2k @ 32768 | long_prefill | 1247->64 | 1194.8 | 2656.4 | **2.22x** | 74.4 | 122.5 | **1.65x** | 77.1% / 2.48 | 82.0% / 2.33 | FAIL |
| s3k @ 32768 | short_code | 27->64 | 338.8 | 525.7 | **1.55x** | 90.2 | 58.3 | **0.65x** | 77.3% / 2.42 | 78.9% / 2.86 | FAIL |

## Parity & Telemetry Summary

- Speedup gate S2_K (>= 2.0x on BOTH prefill_tps and decode_tps): **FAIL**
- Speedup gate All Suites (>= 2.0x): **FAIL**
- Full-model 1-tok logits cosine sim: **1.000000** (max_abs=0.00625, argmax_match=True)
- Full-model 16-tok logits cosine sim: **0.999965** (max_abs=0.20825, argmax_match=True)
- Full-model `--full-mtp-vocab` greedy parity: **FAIL**
  - `short_code` (`--full-mtp-vocab`): 59/128 exact (LCP=59, identical=False)
  - `medium_prose` (`--full-mtp-vocab`): 137/256 exact (LCP=137, identical=False)
- Default shortlist vs C++ greedy match:
  - `short_code` (default shortlist): 58/128 (45.3%, LCP=25)
  - `medium_prose` (default shortlist): 256/256 (100.0%, LCP=256)
- Memory & init stats:
  - `s2k_262k/cpp`: load=3.35s, vram=14.79 GiB, ram=16.99 GiB, info={'engine': 'strata-nemochonk', 'arch': 'nemochonk', 'gpu': 'gfx1201', 'vram_mb': '15144', 'ram_mb': '17402', 'gpu_exp': '169', 'cpu_exp': '343', 'placement': 'profile', 'mtp_depth': '3', 'layers': '40', 'vocab': '262144'}
  - `s2k_262k/rs`: load=5.7s, vram=15.19 GiB, ram=15.04 GiB, info={'engine': 'nemochonk-rs', 'arch': 'nemochonk', 'gpu': 'gfx1201', 'vram_mb': '15552', 'ram_mb': '15400', 'gpu_exp': '218', 'cpu_exp': '294', 'placement': 'profile+warm24@tc65', 'mtp_depth': '4', 'layers': '40', 'vocab': '262144'}
  - `s2k_32k/cpp`: load=3.18s, vram=14.79 GiB, ram=14.96 GiB, info={'engine': 'strata-nemochonk', 'arch': 'nemochonk', 'gpu': 'gfx1201', 'vram_mb': '15144', 'ram_mb': '15323', 'gpu_exp': '214', 'cpu_exp': '298', 'placement': 'profile', 'mtp_depth': '3', 'layers': '40', 'vocab': '262144'}
  - `s2k_32k/rs`: load=5.66s, vram=15.22 GiB, ram=15.01 GiB, info={'engine': 'nemochonk-rs', 'arch': 'nemochonk', 'gpu': 'gfx1201', 'vram_mb': '15584', 'ram_mb': '15367', 'gpu_exp': '219', 'cpu_exp': '293', 'placement': 'profile+warm24@tc65', 'mtp_depth': '4', 'layers': '40', 'vocab': '262144'}
- Port 8080 server restored: `{"status": "ok", "arch": "nemochonk", "gpu": "AMD Radeon RX 9070 XT", "gcn_arch": "gfx1201", "vram_used_mb": 15144, "ram_used_mb": 17402, "gpu_experts_per_layer": 169, "cpu_experts_per_layer": 343}`
