# GEODE-PoC

GEODE (*Growable Engram Order Tiered Decoder Engine*) is a proof of concept for growing a transformer by adding ternary feed-forward banks. It freezes incumbent parameters, packs eligible weights as 2-bit ternary codes with per-row scales, and initializes each new bank's contribution to zero.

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

## Larger-model results

On a single RTX 5070, the larger experiment grew a 1.087B model to 1.257B logical parameters in two adaptation cycles, training about 84.94M parameters per cycle. The longer packed run peaked at 5.29 GiB of CUDA allocation and reduced held-out next-token loss for both domains at their respective adaptation stages. At each cycle, disabling the newest bank yielded a reported maximum logit difference of 0.0 from the pre-cycle model on the tested inputs.

With the added banks active, the short packed sample kept 233 of the base's 239 previously passing items and gained eight, for 241/251 overall. The longer packed run kept 192 of the 239 and gained two, for 194/251 overall. The two runs had different budgets and settings.

This repository reproduces the growth and rollback mechanism on a small synthetic model. The larger figures are reported internal measurements. See the benchmark summary for evaluation sizes and paired results.

- [Whitepaper draft](WHITEPAPER_DRAFT.md)
- [Run-level benchmark evidence](docs/benchmark_evidence.md)
- [VRAM chart](docs/geode_vram_scaling_chart.html)

## License

The code is source-available under [PolyForm Noncommercial 1.0.0](LICENSE).

Run `python export_source.py geode-poc-source.zip` to create a local source archive from the explicit release file list. Review that archive before distribution.
