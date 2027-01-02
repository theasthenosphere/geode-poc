# Public reproducibility lab

## January 2 · Transfer and instruction routing

[Run the CPU experiment and rescore fixed observations](transfer/README.md) · [Research record through CAP626](transfer/FINDINGS.md)

## Earlier reproducibility package

This is a runnable experiment using only the released GEODE PoC. It is not a re-execution of the larger internal research trials. No weights, private datasets or external downloads are needed beyond the project's Python dependencies.

From the repository root:

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
python reproducibles_lab/run.py --output mechanism_results.json
python docs/research/2026-12-29/verify_observations.py
```

The lab uses three fixed initialization seeds (7, 19, 43), two successive growth cycles per seed, 32 updates per stage, a 32-dimensional two-layer network and deterministic random-token panels. It separately measures exact birth logits, frozen state drift, newest-bank disabled rollback, checkpoint reload and active output/loss changes. Synthetic tokens are intentionally not a semantic acquisition benchmark. The held panels use different seeds from the training panels. Results are not selected for success. The reference [results.json](results.json) was generated on CPU with PyTorch 2.8.0+cpu. Compare the four zero-difference invariants; floating-point metrics may differ across environments.

| Observed gate | Result |
|---|---:|
| Exact birth, frozen drift, disabled rollback, reload | 6/6 each |
| Training-panel CE decreased | 6/6 |
| Independent random-token panel CE decreased | 3/6 |
| Active prior-panel CE increased | 3/6 |
| Active prior logits changed | 6/6 |

A frozen old model is not the same as preserved active-model behavior. The synthetic mechanics can work perfectly even when active outputs change. Do not infer semantic learning or generalization from random token fitting.

For the reported extended studies, see [the research update](../docs/research/2026-12-29/README.md) and [claim/evidence matrix](../docs/claim_evidence.md). The aggregate verifier checks published arithmetic, not the original model predictions. The private research package has separate permissions and is not required to run this lab.

To extend the lab, add a self-contained experiment script and an unselected machine-readable reference result, document inputs, seeds, budget, evaluation, negative cases and expected invariants, and extend the explicit source export list.

Packaging verification (2026-12-29): the complete public pytest invocation returned 11 passed and one skipped (GPU/Triton-dependent test on the CPU host). The public lab itself executed all six growth cycles; the aggregate checker and source ZIP export also succeeded.
