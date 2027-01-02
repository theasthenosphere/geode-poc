# Claim and evidence matrix — 2027-01-02

Scientific status, not a product maturity or leaderboard rating. This document is a claim boundary for the README, technical note and result summaries.

| Claim | Evidence level | What the evidence does and does not show |
|---|---|---|
| Division to product transfer | [CPU rerun](../reproducibles_lab/transfer/README.md) | CAP588 uses a supplied group prior and complete division table. |
| Two-step execution, program selection and dispatch | [Recorded predictions](../reproducibles_lab/transfer/verify.py) | CAP605, CAP606 and CAP625 are rescored without native weights. CAP626 is a [reported diagnostic](../reproducibles_lab/transfer/FINDINGS.md). |
| Zero-gated expansion, frozen incumbent state, disabled-bank rollback and checkpoint reload | Re-executable public mechanics | Six of six growth cycles across three seeds in the public lab; exact on tested CPU inputs. Does not imply exactness on all arithmetic backends or active retention. |
| Ternary frozen-weight storage and derivative path | Re-executable public unit tests | Packing and gradient behavior on tested tensors; full-training memory and speed require separate measurements. |
| Expansion of 1.087B to 1.257B logical parameters on RTX 5070 | Reported bounded internal measurements | Two adaptation cycles; CUDA allocation is not total device memory. No full public checkpoint-based reproduction of these runs. |
| Active capability retention | Mixed reported measurements | 233/239 and 192/239 previous passes in different packed runs; older loss can degrade even with exact rollback. The public mechanism lab also observes active prior change. |
| Acquiring distinct new capabilities | Bounded, mixed | New-task fit, partial transfer and isolated acquisition reported; neither general mathematics nor robust across-domain acquisition established. The GSM8K pilot was below a constant-answer baseline. |
| Numerical collapse diagnosis | Reported exact internal replay and bounded correction | One checkpoint failure fingerprint reproduced; boundary intervention reduced failures. Does not establish universal stability. |
| Structural representation versus execution | Bounded checkpoint-based diagnostic | A linear carry probe can decode hidden information while exact answer generation fails. A read-only probe is not causal proof or a reasoning evaluation. |
| Maintenance economics and training throughput | Measured/reported within specific setups | Fewer teacher target evaluations and speed advantages on particular runs; Dec25 recovered end-to-end receipt does not verify the reported normal-step median. Neither translates automatically into proportional total training cost or lifetime economics. |
| Long training yields generalization | Open hypothesis | Zero unseen-format exact answers throughout the reported uniform 149504-update trajectory; future generalization or saturation cannot be inferred from this endpoint. |
| Scalable continual growth, parity/superiority versus strong static models, indefinitely retained abilities | Unestablished | Requires independently initialized replications, matched compute/data/parameter controls, multiple tasks, disjoint evaluation, and confidence intervals across seeds. |

## Replication status

The public lab can independently rerun the mechanics, not the research-only models. The archived research study includes positive and negative observations; the original experimental provenance, checkpoints and replay material are separately maintained with restricted access. No independent research group has replicated the larger claims as of this report.

Even if further replication confirms mixed acquisition and retention, the work can be a rigorous investigation of where controlled growth succeeds and fails. Strong multi-seed, multi-task evidence against stronger matched baselines would support a stronger scientific claim; it is not yet available.
