# Training-efficiency notes (2026-12-25)

Follow-up release note to `docs/training_efficiency_20261222.md` recording further
consumer-GPU (single RTX 5070 12 GB) throughput, VRAM, and storage results on a
1.087B-parameter, 12-bank ternary GEODE model continuing from the same step-6,000
checkpoint. Measurements are single-seed, development-only runs; no reserved
evaluation sets were used. Full internal training scripts and logs remain in the
private research archive.

## 1. Consumer-GPU Pretraining Throughput (RTX 5070 12 GB)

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

| Configuration | Steady-state step | Throughput (pred tok/s) | Nominal 10.0B tokens | Nominal 10.87B horizon | 64-step wall (+5 probes) | Peak VRAM | Final train CE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock ternary loop (2026-12-22) | 8.255 s | ~496 | ~233 days | ~254.3 days | — | 9.03 GB | — |
| Prior fused combo (2026-12-23) | 2.731 s | 1,497 | ~77.3 days | ~84.0 days | 201.11 s | 9.74 GB | 8.65664 |
| + Fused SwiGLU + sub-norm | 1.852 s | 2,207 | ~52.4 days | ~57.0 days | 135.51 s | 9.40 GB | 8.65666 |
| + Fused token quant STE -> BF16 | 1.431 s | 2,858 | ~40.5 days | ~44.0 days | 117.57 s | 9.34 GB | 8.65666 |
| **+ `--microbatch 8` (zero grad accum)** | **0.934 s** | **4,376** | **~26.5 days** | **~28.7 days** | **73.46 s** | **10.26 GB** | **8.65669** |

- **Total real-trainer speedup vs. stock:** **8.82×** (moving the nominal 10B-token
  horizon from ~7.7 months to **~26.5 days**, and the 10.87B horizon from ~8.4 months
  to **~28.7 days**, on a single 12 GB consumer GPU).
- **64-step held-out probe parity (`--microbatch 8` vs. `microbatch=1` control):**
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
  no full-run quality, capability, or long-horizon retention claim is made.
