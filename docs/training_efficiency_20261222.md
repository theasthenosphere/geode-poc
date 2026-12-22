# Training-efficiency notes (2026-12-22)

Short release note for a bounded RTX 5070 throughput/retention study on a
1.087B-parameter, 12-bank ternary GEODE model continuing from a step-6,000
checkpoint. Measurements are single-seed, development-only runs on a shared
desktop GPU; no reserved evaluation sets were used. Full reproduction scripts
and logs remain in the private research archive; this note records the
high-level measured summary.

## Throughput

The tested speedup is a fused-bank execution path with per-step quantized-weight
caching disabled and concatenated ternary weights pre-cast to BF16 under BF16
autocast. The BF16 path matched the FP32 fused path on a one-microbatch parity
check (eval logits max/mean/relative-L2 diff 0.0 over 25,731,584 values,
identical loss, full gradient L2 ratio 1.0, sampled gradient relative-L2 2.2e-9
vs repeated-FP32 noise 2.1e-9).

| Path | Step time | Tokens/s | Peak allocated |
|---|---:|---:|---:|
| Stock ternary loop (bracket) | 8.19–9.46 s | 432–470 | 9.03 GB |
| Fused-bank, no weight cache, FP32 weights | 5.24–5.26 s | 777–780 | 10.08 GB |
| Fused-bank, no weight cache, BF16 weights | 4.71–4.90 s | 835–868 | 9.80 GB |

In a 256-optimizer-step paired run through the training launcher
(1,048,576 processed tokens per arm, same checkpoint/data/LR, checkpoint and
probe every 64 steps):

- Normal step median: control 8.871 s vs fused 5.397 s = **1.6437×**;
  result-elapsed ratio 1.6429×; wall ratio 1.6367×.
- Final training CE: 8.63362 vs 8.63366; no non-finite losses.
- Checkpoint-save plus 32-window probe overhead averaged 10.2 s (control) and
  11.25 s (fused) per event at the intentionally frequent 64-step cadence;
  extrapolated to a 1,000-step cadence this is about 0.35 day (~0.21%) over
  the full 2,658,305-step nominal horizon.
- Sustained-median projection: fused 166.05 days pure + 0.35 day overhead =
  **166.40 days (~5.47 months)** vs control **272.94 days (~8.97 months)**.

## Retention probes

Fixed 32-window held-out probe cross-entropy improved similarly in both arms:

| Gate | Control probe delta | Fused probe delta | Fused minus control |
|---|---:|---:|---:|
| 16 steps | -0.005312 | -0.005532 | -0.000220 |
| 64 steps | -0.018756 | -0.018787 | -0.0000315 |
| 256 steps (5 points) | -0.087084 first→last | -0.087242 first→last | fused lower at all 5 points by 0.00019–0.00068 |

The 16- and 64-step gates also measured in-pair step speedups of 1.527× and
1.6915× respectively. A longer 512-step paired gate was interrupted by a host
restart after the control arm completed all 512 steps and the fused arm reached
step 6,272; its remaining 240 fused steps are pending, so no 512-step
conclusion is claimed.

## Scope and limitations

- Single seed and single checkpoint; gates cover 16, 64, and 256 steps;
  1.048M tokens is about 0.0096% of the nominal 10.87B-token full horizon.
- No full-run quality, capability, or long-horizon retention claim.
- Peak VRAM is 9.80 GB for the fused BF16 path (vs 9.03 GB stock), requiring
  memory fail-closed limits on 12 GB cards.
- BF16 pre-cast fused weights require BF16 autocast.
- Rejected candidates are retained in the research record: naive fixed-LR
  increases worsened held-out probe CE, a 2-bit packed trit cache was
  CPU-exact but gave no GPU speedup and +0.255 GB memory, and a standalone CPU
  TTF-vs-STE toy prototype showed lower theoretical state bytes (~39% smaller)
  but no token-efficiency win on that toy setup.
