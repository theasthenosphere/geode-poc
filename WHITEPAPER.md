# GEODE: Additive Ternary Bank Growth on a Single 12 GB GPU

**Technical note — Proof of Concept (v0.1)**

**Author:** theasthenosphere

**License:** PolyForm-Noncommercial-1.0.0 (source-available, noncommercial)

**Date:** December 2026


---

## Abstract

GEODE adds zero-gated ternary feed-forward banks to a frozen transformer. The minimal PyTorch implementation exercises additive growth, frozen-weight packing, gradient flow and rollback on small synthetic models. In separate RTX 5070 experiments, a 1.087B base expanded to 1.257B with about 84.94M trainable parameters per cycle. The tight next-token run reported 4.89–5.01 GiB peak CUDA allocation across its two cycles. Capability sweep results varied with the training recipe and token budget.

## 1. Architecture and mechanics

### 1.1 Banked Ternary FFN (`BankedSwiGLU`)
Each transformer block partitions its feed-forward network into $K$ modular ternary SwiGLU banks (`BitLinear` weights quantized to $\{-1, 0, +1\}$ with per-row scaling in the reference implementation):

$$y_\ell(x) = \sum_{b=0}^{K-1} \tanh(g_{\ell,b}) \cdot r_{\ell,b}(x) \cdot \mathrm{FFN}_{\ell,b}(x)$$

where:
- $g_{\ell,b} \in \mathbb{R}$ is a learned scalar branch gate initialized to $0.0$ for every newborn bank, preserving the pre-expansion forward result under the tested arithmetic at expansion step $0$ ($\max |\Delta \mathrm{logit}| = 0.0$);
- $r_{\ell,b}(x) = \sigma\!\left(\frac{x \cdot w_{r,\ell,b}}{\sqrt{d_{\text{model}}}} + b_{r,\ell,b}\right)$ is a lightweight per-token input-conditioned router.

### 1.2 All-Locked Expansion & Packed Incumbent Residency
When growing from $K \to K+1$ banks:
1. **Strict Incumbent Freezing (`all_incumbents`):** Embeddings, attention projections, layer norms, output head, and all incumbent banks $0 \dots K-1$ have `requires_grad = False` and are excluded from the newly constructed growth optimizer. The minimal PoC keeps derivatives through frozen FFN inputs so gradients can reach earlier trainable banks.
2. **2-Bit Packed Residency:** Frozen incumbent `BitLinear` weights are packed to 2-bit ternary codes plus scales (`~20.6 MiB` per `84.9M`-parameter bank vs. `~324 MiB` in FP32, a ~15.7× reduction) and dequantized transiently during forward and backward without retaining full FP32 weight tensors for backward.
3. **Independent Routing:** Newborn growth banks use independent input routers rather than competing for a fixed Top-K routing pool; their enabled contributions can still change prior-task outputs.
The synthetic example uses ordinary next-token loss, KL divergence, and a simple routing loss to exercise the update path.

## 2. Larger-model experiments

The benchmark reports record sequential adaptation to math and code on an RTX 5070. Each all-locked cycle trained 84.94M parameters. The table and chart use reported peak CUDA allocation, which differs from total device usage. The benchmark evidence records token counts and metrics from the corresponding runs.

- Tight next-token training peaked at 4.89 and 5.01 GiB and scored 178/251 versus the base's 239/251.
- The short packed sample scored 241/251 at about 150,000 tokens per cycle, keeping 233 of the 239 base passes. The longer packed run scored 194/251 at about 850,000 tokens per cycle, keeping 192 of those base passes. Its domain evaluation loss declined from 31.40 to 29.23 for Math after cycle 1 and from 30.51 to 27.59 for Code after cycle 2. Differences in setup and budget limit comparisons between the runs.
- In the short efficiency comparison, the reference processed about 1,026 effective next-token targets per second in each cycle. The packed configuration processed about 1,837 on Math and 1,753 on Code. The training recipe changed along with packing, so the comparison measures the configuration as a whole.
- Zero reported incumbent drift and zero reported logit error after newborn ablation support rollback to the immediately preceding model on the evaluated inputs. Active newborn banks can still change prior-task behavior.

[Run-level benchmark evidence](docs/benchmark_evidence.md) · [VRAM chart](docs/geode_vram_scaling_chart.html)

## 3. Related work

Lifelong-MoE expands through distribution-specialized experts. LLaMA Pro inserts new Transformer blocks and adapts them on math and code. MoE-LPR adds experts to a frozen model for multilingual adaptation. Their evaluation settings differ from this PoC.

- [Lifelong-MoE](https://arxiv.org/abs/2305.12281)
- [LLaMA Pro](https://arxiv.org/abs/2401.02415)
- [MoE-LPR](https://arxiv.org/abs/2408.11396)

## 4. Reproduction and scope

Run the commands in the README and the [public reproducibility lab](reproducibles_lab/README.md) to reproduce the CPU regression tests and six controlled synthetic growth cycles. See the [claim/evidence matrix](docs/claim_evidence.md) for current limitations. The larger results are sourced from saved experimental reports. The public draft contains no corresponding large-model checkpoints, full recipes or evaluation assets. Training-data provenance and disjointness for those runs require separate evidence. The large-model runs used short adaptation budgets, and the capability scores establish neither broad retention nor full domain competence.

The chart includes analytical AdamW references with a fixed 1.5 GiB allowance for overhead. Their capacity crossings are estimates under that assumption.

