# Larger-model benchmark evidence

Selected numeric fields from three saved RTX 5070 reports. Digests identify the original reports. The reports themselves include internal paths and remain outside this draft. These data record completed runs and do not provide the inputs required to rerun them.

## Sequential growth

Source report SHA-256 `10a08cbbe3c57f5d5a13a6374bd09b499d93d77e52cf3cce2164a770a5bce29d`.

| Arm | Domain | Tokens seen | Peak CUDA allocated (MiB) | Effective target tokens/s | Padding | Incumbent max drift | Birth logit max error | Ablated logit max error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy unisolated | Math | 974,324 | 5,303.7 | — | — | 0.03076527 | 0.0 | 148.76135254 |
| Tight next-token | Math | 971,572 | 5,004.8 | — | — | 0.0 | 0.0 | 0.0 |
| Tight next-token | Code | 1,098,926 | 5,126.7 | — | — | 0.0 | 0.0 | 0.0 |
| Alternative settings | Math | 1,469,012 | 5,921.7 | — | — | 0.0 | 0.0 | 0.0 |
| Alternative settings | Code | 1,645,724 | 5,994.3 | — | — | 0.0 | 0.0 | 0.0 |

| Arm | Post-growth sweep | Base on matched items |
|---|---:|---:|
| Legacy unisolated | 0/84 | 78/84 |
| Tight next-token | 178/251 | 239/251 |
| Alternative settings | 208/251 | 239/251 |

## Short efficiency comparison

Source report SHA-256 `e51d0a27b63d2161b0e982cbd444321c34f41ef39c429fe20799f9021361431b`.

| Arm | Domain | Tokens seen | Peak CUDA allocated (MiB) | Effective target tokens/s | Padding | Incumbent max drift | Birth logit max error | Ablated logit max error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reference sample | Math | 199,874 | 5,916.8 | 1026.5 | 21.66% | 0.0 | 0.0 | 0.0 |
| Reference sample | Code | 220,944 | 5,984.2 | 1026.4 | 13.55% | 0.0 | 0.0 | 0.0 |
| Packed sample | Math | 150,528 | 5,368.8 | 1837.3 | 0.90% | 0.0 | 0.0 | 0.0 |
| Packed sample | Code | 153,600 | 5,414.4 | 1752.9 | 0.67% | 0.0 | 0.0 | 0.0 |

| Arm | Post-growth sweep | Base on matched items |
|---|---:|---:|
| Reference sample | 239/251 | 239/251 |
| Packed sample | 241/251 | 239/251 |

## Longer packed experiment

Source report SHA-256 `adb9db38145c87f8f45ffe9185b274ed99248e2ff43048060711082b6972d00d`.

| Arm | Domain | Tokens seen | Peak CUDA allocated (MiB) | Effective target tokens/s | Padding | Incumbent max drift | Birth logit max error | Ablated logit max error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Longer packed run | Math | 847,872 | 5,367.1 | 1858.2 | 0.49% | 0.0 | 0.0 | 0.0 |
| Longer packed run | Code | 863,232 | 5,416.7 | 1704.2 | 0.48% | 0.0 | 0.0 | 0.0 |

| Arm | Post-growth sweep | Base on matched items |
|---|---:|---:|
| Longer packed run | 194/251 | 239/251 |


## Paired evaluation for the packed runs

| Run | Previously passing items kept | Previously passing items lost | Previously failing items recovered | Total passes |
|---|---:|---:|---:|---:|
| Short packed sample | 233/239 (97.5%) | 6 | 8 | 241/251 |
| Longer packed run | 192/239 (80.3%) | 47 | 2 | 194/251 |

| Run | Adaptation stage | Evaluation sequences | Target tokens | Base cross-entropy | Post-cycle cross-entropy |
|---|---|---:|---:|---:|---:|
| Short packed sample | Math, cycle 1 | 48 | 10,212 | 31.39561 | 31.17139 |
| Short packed sample | Code, cycle 2 | 48 | 11,116 | 30.51156 | 30.35705 |
| Longer packed run | Math, cycle 1 | 48 | 10,212 | 31.39561 | 29.22625 |
| Longer packed run | Code, cycle 2 | 48 | 11,116 | 30.51156 | 27.59335 |

Ablated logit error compares against the immediately preceding model with the current cycle’s new bank disabled. Logit differences are reported to eight decimal places.

The Math comparison uses the checkpoint immediately after its adaptation cycle. It does not measure Math retention after Code training.


For scientific interpretation and evidence boundaries, see the [claim/evidence matrix](claim_evidence.md).
