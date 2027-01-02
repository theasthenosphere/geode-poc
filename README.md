# GEODE-PoC

GEODE (*Growable Engram Order Tiered Decoder Engine*) is a proof of concept for growing a transformer by adding ternary feed-forward banks. It freezes incumbent parameters, packs eligible weights as 2-bit ternary codes with per-row scales, and initializes each new bank's contribution to zero.

## Reproduce the transfer studies · January 2, 2027

Run `python reproducibles_lab/transfer/verify.py` with standard Python to rescore recorded outputs from CAP605, CAP606 and CAP625. The [CPU replication guide](reproducibles_lab/transfer/README.md) also rebuilds all 60 CAP588 fits from synthetic inputs and checks five output hashes.

All five methods solved the source task, yet held product accuracy ranged from 92/960 to 960/960. In the later language study, the system detected 2,494/2,496 temporal cues but routed only 627/1,152 valid temporal requests correctly. See the [findings through CAP626](reproducibles_lab/transfer/FINDINGS.md) for controls, failures and limits.

## Run the local PoC

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

The CPU tests check training and evaluation logits at expansion, gradient flow through frozen packed banks, isolated growth, rollback by ablation, and model checkpoint reload. The checkpoint includes model tensors, bank flags and trainable parameters. An optimizer must be created after loading if training is resumed. Optimizer state is outside this model checkpoint format.

```python
from geode_poc import GeodeConfig, GeodeModel, expand_bank, load_checkpoint, save_checkpoint

model = GeodeModel(GeodeConfig())
newborn_index, trainable = expand_bank(model)
save_checkpoint(model, "grown.pt")
restored = load_checkpoint("grown.pt")
```

## Reproducible mechanics and scientific scope

Run the [public reproducibility lab](reproducibles_lab/README.md) for two successive growth cycles across three seeds. All six tested cycles preserve birth logits, frozen state, disabled rollback and checkpoint reload exactly. Active prior outputs changed in all six; random-token fitting is not a semantic capability test. See the [claim/evidence matrix](docs/claim_evidence.md) for the distinction between re-executable, reported, mixed and unestablished results.

## Larger-model results

On a single RTX 5070, the larger experiment grew a 1.087B model to 1.257B logical parameters in two adaptation cycles, training about 84.94M parameters per cycle. The longer packed run peaked at 5.29 GiB of CUDA allocation and reduced held-out next-token loss for both domains at their respective adaptation stages. At each cycle, disabling the newest bank yielded a reported maximum logit difference of 0.0 from the pre-cycle model on the tested inputs.

With the added banks active, the short packed sample kept 233 of the base's 239 previously passing items and gained eight, for 241/251 overall. The longer packed run kept 192 of the 239 and gained two, for 194/251 overall. The two runs had different budgets and settings.

This repository reproduces the growth and rollback mechanism on a small synthetic model. The larger figures are reported internal measurements. See the benchmark summary for evaluation sizes and paired results.

## Training-efficiency update (2026-12-22)

A bounded RTX 5070 study on a 1.087B-parameter 12-bank model measured a fused-bank no-cache execution path with pre-cast BF16 weights: normal-step median improved from 8.871 s to 5.397 s (1.6437×) in a 256-step paired continuation (1,048,576 processed tokens per arm), with peak allocated memory 9.03→9.80 GB and no held-out probe degradation over 16/64/256-step gates. Projected nominal full-horizon time at the sustained median dropped from ~9 months to ~5.5 months. These are short-horizon, single-seed development measurements; see the [training-efficiency notes](docs/training_efficiency_20261222.md) for scope and caveats.

- [Whitepaper](WHITEPAPER.md)
- [Run-level benchmark evidence](docs/benchmark_evidence.md)
- [Training-efficiency notes (2026-12-22)](docs/training_efficiency_20261222.md)
- [Training-efficiency notes (2026-12-25)](docs/training_efficiency_20261225.md) — consumer RTX 5070 push (reported normal-step `4,376 tok/s`; archived 64-step end-to-end `3,562 pred tok/s`; median timing not independently verified), single-pass Triton 2-bit unpack, and seekable Zstd token storage
- [VRAM chart](docs/geode_vram_scaling_chart.html)

## Development research update (2026-12-29)

[Reported controlled-study results and limitations](docs/research/2026-12-29/README.md) cover numerical collapse recovery, bank-size and matched retention studies, carry-pattern coverage, hidden representation versus exact answer generation, and the ongoing longer training experiment. Includes aggregate observations and a numerical consistency checker; it does not release research-only training implementation, datasets, or model weights.

## License

The code is source-available under [PolyForm Noncommercial 1.0.0](LICENSE).

Run `python export_source.py geode-poc-source.zip` to create a local source archive from the explicit release file list. Review that archive before distribution.

