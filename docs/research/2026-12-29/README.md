# GEODE development research update — December 29, 2026

GEODE is a research proof of concept for expandable ternary feed-forward banks. This note reports bounded controlled development measurements extending the public PoC's growth and rollback tests. It intentionally includes negative findings and non-promoted recipes. It is not a claim of a completed general-purpose model, a production release, or a demonstrated lifetime training-cost advantage.

**Evidence boundary:** the public PoC at source commit `49daedbc7f835ef89575f44faf169d31be0deb9a` contains the base growth/rollback implementation and local tests. The extended experiments below used research-only variants and checkpointed training. We are releasing aggregate observations and scope, not the private training implementation, model weights, datasets, raw activations, or sealed evaluation examples. The archived run evidence was verified internally; these full experiments are not reproduced solely by the public PoC tests. The accompanying [observations.json](observations.json) and [aggregate verifier](verify_observations.py) let readers check the reported arithmetic and denominators, **not rerun the trained models**.

## 1. Separate rollback from active retention

A frozen incumbent (original parameters unchanged) and exact recovery when added banks are disabled are mechanical properties. The active model may still change its outputs after learning with new banks enabled. We therefore evaluate these separately.

In a disjoint geography growth experiment, matched step projection reduced prior-domain divergence while slightly improving novel CE (4.40849→4.39840). Four old-domain KL values were reduced by approximately 51–67%; measured frozen equality and multistage rollback held. This is one bounded comparison, not a guarantee about other domains, initializations, or architectures.

A negative control is particularly important: a small eighth-bank GSM8K pilot (11.61M parameters, about 0.27 predicted base tokens per parameter) scored **1/256** exact answer+STOP for growth and also 1/256 for matched continuation, from a 0/256 base. A constant training-answer baseline scored 5/256. Growth produced more format-valid numeric completions (80 vs 48) but did not beat the constant exact-answer baseline and incurred greater old-domain disturbance. This is *not* evidence that the model solved mathematical reasoning.

## 2. A reproducible catastrophic failure and its correction

In the 444-example arithmetic experiment, one larger bank reached 64/64 exact on a fit panel and 25/64 on dev at step 15,360, then collapsed to 0/64 on both at step 16,384. Exact replay reproduced the final fingerprint. The first loss spike above 5 occurred at step 15,550 and the first gradient-clipping overflow at step 15,564. The true high-precision gradient norm was finite (~2.44×10^27) while FP32 norm evaluation overflowed and the clipped gradient became zero.

Three matched 512-update interventions began at the same saved pre-spike checkpoint:

| Arm | Fit exact /64 | Dev exact /64 | Overflow/zero-clipped updates |
|---|---:|---:|---:|
| Original control | 0 | 0 | 475 |
| Higher-precision clipping norm | 4 | 2 | 0 |
| Boundary-derivative intervention | 63 | 23 | 0 |

The corrected longer trajectory from the previous stable checkpoint reached fit64/64 and dev26/64 at step17,408 with zero measured clipping overflow and exact disabled rollback. Held dev CE nonetheless increased to 2.601 compared with the earlier 0.867 stable point. This supports a specific numerical/feedback failure diagnosis and a bounded correction. It does not establish unseen generalization or an architecture-wide solution. The earlier train/dev observations were not a sealed generalization test.

## 3. Bank capacity and compute budget

Two bounded real-text studies used an NVIDIA L4 and the same public-source research family. In the equal-exposure study, all three arms trained on 2,088,960 novel predicted targets.

| Arm | Added parameters | Novel CE | Old KL |
|---|---:|---:|---:|
| Smaller bank | 1,181,196 | 4.31473 | .09610 |
| Larger bank | 2,360,844 | 4.28031 | .11242 |
| Sequential two-bank growth | 2,362,392 | 4.30479 | .09051 |

A capacity-proportional study gave the larger/sequential arms 4,177,920 novel targets, while the small arm received 2,088,960.

| Arm | Novel CE | Old KL |
|---|---:|---:|
| Smaller | 4.31641 | .09003 |
| Larger | 4.20766 | .16057 |
| Sequential | 4.23715 | .13257 |

Measured incumbent parameter drift and tested disabled rollback were zero for these arms. Additional capacity and targets gave better novel loss in this regime, with different old-domain divergence trade-offs. The studies do not have bit-identical base fingerprints across runs and the proportional study changes both capacity and exposure. They are single-seed, undertrained pilots, not a controlled proof of a universal scaling law.

## 4. Restoring coexistence, not merely rollback

A 32,768-update arithmetic model's active behavior significantly harmed the original text domains. Each domain had 32,704 predicted evaluation targets; full disabled rollback reproduced the parent logits exactly.

| Domain | Parent CE | Active growth CE |
|---|---:|---:|
| Prior | 4.4061 | 16.1576 |
| Technical | 3.8517 | 17.7050 |
| Economics | 4.1116 | 15.9624 |

After retention recovery, a subsequent paired 2,048-update maintenance experiment held arithmetic exposure equal (81,920 direct answer targets). With one-quarter as many old-domain teacher-target evaluations (261,632 versus 1,046,528, 75% fewer), sparse maintenance reached 405/512 familiar arithmetic answers versus 389/512 under dense maintenance, and 190/512 on a changed-width familiar panel versus 179/512. Both passed old-active CE/top-1 retention gates before and after the final maintenance event and had exact parameter/rollback equality. Both failed full answers in unseen wording. This was a warm-maintenance experiment, not cold-start growth, and fewer old teacher targets alone do not imply a measured 75% total training-cost saving.

## 5. Structural coverage and non-monotonic generalization

One held-out-wording comparison used 128 independent arithmetic families in four familiar forms and two unseen forms. At 32,768 training updates, familiar-form exact counts were 111, 92, 84 and 110 of 128. Every family was solved in at least one familiar format, 60 in all four, but **zero** in either unseen format. This is a concrete limitation of the current experimental model.

A separate structural audit used 512 synthetic three-digit operand families (64 per carry pattern), excluding known train and earlier validation families. Two alternating carry paths (010 and 101) were deliberately absent from the original data. The model scored 373/384 exact on six represented paths versus 36/128 on held paths, with 0/64 exact for path101 despite 64/64 correct initial answer digits. Different wording still produced zero full correct answers. This audit alone is observational.

A matched follow-up compared teaching six versus eight carry patterns. Each arm had 4,096 fresh families, 3,072 common, with the remaining 1,024 matched on the sum and final lower carry. The operand distributions were not completely identical. Same source, optimizer budget and direct answer/prefix exposure.

| Matched endpoint | Held three-digit: six / eight paths (n=128 each) | Fresh held four-digit: six / eight (n=64 each) |
|---|---:|---:|
| 2,048 updates | 38 / 50 | 15 / 15 |
| 8,192 updates | 36 / 25 | 37 / 39 |

At 2,048, broader coverage reduced held three-digit CE from .54404 to .41081 (24.5%), but the diverse arm narrowly missed the old technical retention gate. At 8,192, both passed old retention, but three-digit cross-width held transfer regressed despite new-width improvements. Neither comparative arm was promoted. A separate rule/error-correction conditioning experiment improved syntax validity (rule 87/442 seen; 25/114 held, versus zero for neutral) without any complete correct local answers or passing absolute retention. None of these results establish generalized arithmetic mastery.

## 6. Hidden structure versus actual answers

A frozen read-only diagnostic fit linear probes using only 768 original training families, not held labels. At the matched 8,192-update diverse endpoint, the final representation at the last input token allowed all three carry bits to be decoded correctly in **75%** of held three-digit cases. The corresponding actual full-answer exact rate was **25/128 (19.5%)**. Permuted-label controls were at or below 3.1%. At 2,048, diverse held-bit decoding was 78.1%; actual answers 50/128. Linear separability is not proof that the model causally uses those features, and more training does not guarantee it will.

The original uniform trajectory had 146 sampled evaluations through step 149,504 (5,980,160 direct answer targets), with zero full exact answers on the held-wording panel throughout. The predeclared horizon is 366,336 updates and is ongoing; a separate matched coverage experiment is also continuing. These are interim observations, not a saturation verdict. Do not confuse held structural patterns with held wording.

## 7. What the research supports today

- Exact frozen-state and disabled-path recovery on the tested inputs, with trained acquisition in bounded tasks; neither establishes active retention or broad transfer.
- A reproducible instability failure that can be mitigated at its diagnosed boundary.
- An experiment where old-domain active retention and arithmetic acquisition coexisted under a smaller old-teacher budget.
- Strong reasons to distinguish internal feature representation from reliable answer generation, and to measure generalization across genuinely disjoint structures and formats.

Unestablished: broad continual capability growth, full reasoning, indefinite retention under repeated learning, parity to well-trained matched static models across tasks, and favorable lifetime training economics. The next test is long-horizon, matched, checkpointed training plus independently initialized repetitions; we will retain non-promotions rather than cherry-pick a successful checkpoint.


For an independently runnable public mechanism experiment, see the [public lab](../../../reproducibles_lab/README.md). For calibrated claim levels and unresolved gates, see the [claim/evidence matrix](../../claim_evidence.md).
