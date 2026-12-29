# Training-efficiency notes (2026-12-25)

Follow-up release note to `docs/training_efficiency_20261222.md` recording further
consumer-GPU (single RTX 5070 12 GB) throughput, VRAM, and storage results on a
1.087B-parameter, 12-bank ternary GEODE model continuing from the same step-6,000
checkpoint. Measurements are single-seed, development-only runs; no reserved
evaluation sets were used. Selected internal results are archived privately; exact source, per-step timing
logs and commands have not all been recovered.

## 1. Consumer-GPU Pretraining Throughput (RTX 5070 12 GB)

**Receipt audit (2026-12-29):** Recovered the correct 64-step arm and a 32-step companion. The archived 64-step record confirms 262,144 processed / 261,632 predicted incremental tokens, CE 8.65669, 10.26 GB peak CUDA allocation and 73.457 s elapsed. This corresponds to 3,562 end-to-end predicted tokens/s (including recorded overhead). The companion's 130,816 predicted tokens over 37.818 s give 3,459 end-to-end tokens/s. The original 0.934 s normal-step median and 4,376 predicted tokens/s below are **reported, not independently recomputed**; no per-step timestamps were recovered. The 64-step final probe appears twice in the log; the companion contains one terminal probe. Exact historical source commit, CLI and runtime versions remain unresolved. The table preserves the original reported values rather than substituting a different run.

Building on the BF16 fused-bank path from 2026-12-22, four additional same-math
optimizations were gated one at a time across matched 64-step paired runs
(`step 6,000 → 6,064`, 262,144 processed tokens/arm, 32-window held-out probe
every 16 steps):

1. Fused Triton activation-smoothing + SwiGLU + sub-norm (forward & backward).
2. Fused Triton per-token 8-bit activation quantization + STE directly to BF16.
3. Batched BF16→FP32 backward gradient splitting (replacing per-bank slice copies).
4. Reclaiming ~1.02 GB of desktop GPU VRAM (software-rendering browser/Electron apps)
   together with −400 MB lower kernel peak VRAM, unlocking `--microbatch 8`
   (`accum=8`, zero gradient accumulation, single `M=4096` pass per step).

| Configuration | Reported steady-state step | Reported throughput (pred tok/s) | Nominal 10.0B tokens | Nominal 10.87B horizon | 64-step wall (+5 probes) | Peak VRAM | Final train CE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock ternary loop (2026-12-22) | 8.255 s | ~496 | ~233 days | ~254.3 days | — | 9.03 GB | — |
| Prior fused combo (2026-12-23) | 2.731 s | 1,497 | ~77.3 days | ~84.0 days | 201.11 s | 9.74 GB | 8.65664 |
| + Fused SwiGLU + sub-norm | 1.852 s | 2,207 | ~52.4 days | ~57.0 days | 135.51 s | 9.40 GB | 8.65666 |
| + Fused token quant STE -> BF16 | 1.431 s | 2,858 | ~40.5 days | ~44.0 days | 117.57 s | 9.34 GB | 8.65666 |
| **+ `--microbatch 8` (zero grad accum)** | **0.934 s** | **4,376** | **~26.5 days** | **~28.7 days** | **73.46 s** | **10.26 GB** | **8.65669** |

- **Reported steady-state ratio vs. stock:** **8.82×** (not a newly verified end-to-end speedup) (moving the nominal 10B-token
  horizon from ~7.7 months to **~26.5 days**, and the 10.87B horizon from ~8.4 months
  to **~28.7 days**, on a single 12 GB consumer GPU).
- **Originally reported 64-step held-out probe parity (`--microbatch 8` vs. `microbatch=1` control; matching control receipts not yet independently recovered):**
  step 6016 `8.387290` vs `8.387358` (`-0.000068`), step 6032 `8.389796` vs
  `8.389498` (`+0.000298`), step 6048 `8.376199` vs `8.376327` (`-0.000128`),
  step 6064 `8.373662` vs `8.373465` (`+0.000197`), zero non-finite values.

## 2. Single-Pass Triton 2-Bit Packed Unpack (Included in `geode_poc/packed_ternary.py`)

For frozen 2-bit packed incumbent banks during continual bank growth, replacing the
multi-pass eager unpack in `_unpack_2bit` with a single-pass coalesced Triton kernel
(`GEODE_POC_TRITON_UNPACK=0` reverts to eager):

- **Bitwise exact** (`torch.equal`) across FP32, BF16, and FP16, including odd input
  widths and zero scales, with automatic CPU/unsupported-dtype fallback.
- Measured **1.547×** end-to-end growth-step speedup on the public PoC architecture
  (NVIDIA L4, D=512 / 4 layers / 8 frozen packed banks) and **23.57×** FP32 bank
  unpack / **6.96×** 12L×12B FFN growth-step speedup on RTX 5070.

## 3. Seekable Compressed Token Storage (Consumer NVMe Study)

Benchmarking a 32 MiB (16.78M `uint16` token) slice in 256 KiB (131,072-token)
independent Zstandard blocks (level 3, SHA-256 round-trip exact):

- **1.715× lossless compression** (`9.33 bits/tok` vs `16.0` raw): **11.66 GB per 10B
  tokens** (vs 20 GB raw) and **116.6 GB per 100B tokens** (vs 200 GB raw).
- **495.9M tokens/s** single-core CPU decode throughput (>110,000× faster than GPU
  consumption) and **274 µs** median random-block seek latency.

## Scope and limitations

- Single seed and single checkpoint; 64-step gates cover 262,144 processed tokens/arm
  (~0.0024% of the 10.87B-token horizon).
- Projections assume continuous runs before checkpoint/eval overhead and desktop load;
  no full-run quality, capability, or long-horizon retention claim is made. End-to-end elapsed rate and reported normal-step throughput are different metrics; do not use one to verify the other.
