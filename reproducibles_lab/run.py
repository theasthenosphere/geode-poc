"""Reproduce small public GEODE mechanisms; report active behavior separately."""
import argparse
import json
import tempfile
from pathlib import Path

import torch
from geode_poc import (GeodeConfig, GeodeModel, expand_bank, load_checkpoint,
                       max_incumbent_drift, save_checkpoint, snapshot_incumbents,
                       train_isolated_step, verify_cond2_ablate_zero)


def tokens(seed, count):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 64, (count, 16), generator=generator)


@torch.no_grad()
def measure(model, panel):
    model.eval()
    out = model(panel, labels=panel)
    logits = out["logits"].clone()
    return logits, float(out["loss"]), float(
        logits[:, :-1].argmax(-1).eq(panel[:, 1:]).float().mean())


def run(seed, steps):
    torch.manual_seed(seed)
    model = GeodeModel(GeodeConfig(vocab_size=64, d_model=32, n_layer=2,
                                  n_head=4, bank_width=64, n_banks=2, max_seq=32))
    old = tokens(1000 + seed, 8)
    old_fit = tokens(2000 + seed, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(steps):
        model.train()
        opt.zero_grad()
        model(old_fit, labels=old_fit)["loss"].backward()
        opt.step()
    rows = []
    for cycle in range(2):
        fit = tokens(3000 + 10 * seed + cycle, 4)
        held = tokens(4000 + 10 * seed + cycle, 8)
        old_logits, old_ce, old_acc = measure(model, old)
        _, fit_before, _ = measure(model, fit)
        _, held_before, held_acc_before = measure(model, held)
        newborn, trainable = expand_bank(model, seed=5000 + 10 * seed + cycle)
        birth_logits, _, _ = measure(model, old)
        birth = float((birth_logits-old_logits).abs().max())
        snapshot = snapshot_incumbents(model, n_incumbent_banks=newborn)
        opt = torch.optim.AdamW(trainable, lr=0.05)
        for _ in range(steps):
            train_isolated_step(model, opt, newborn, fit, old_fit, kl_weight=0.0,
                                router_weight=1.0)
        active_logits, active_old_ce, active_old_acc = measure(model, old)
        _, fit_after, _ = measure(model, fit)
        _, held_after, held_acc_after = measure(model, held)
        drift = max_incumbent_drift(model, snapshot)
        rollback = verify_cond2_ablate_zero(model, [newborn], old, old_logits)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "checkpoint.pt"
            save_checkpoint(model, p)
            restored = load_checkpoint(p)
            restored_logits, _, _ = measure(restored, old)
            roundtrip = float((restored_logits-active_logits).abs().max())
        if (birth, drift, rollback, roundtrip) != (0.0,)*4:
            raise RuntimeError(f"mechanism failure seed={seed} cycle={cycle}")
        rows.append(dict(cycle=cycle+1, bank=newborn, birth_max_diff=birth,
                         frozen_drift=drift, rollback_max_diff=rollback,
                         reload_max_diff=roundtrip, fit_ce_before=fit_before,
                         fit_ce_after=fit_after, held_ce_before=held_before,
                         held_ce_after=held_after, held_acc_before=held_acc_before,
                         held_acc_after=held_acc_after, active_old_ce_before=old_ce,
                         active_old_ce_after=active_old_ce, active_old_acc_before=old_acc,
                         active_old_acc_after=active_old_acc,
                         active_old_logit_max_diff=float((active_logits-old_logits).abs().max())))
    return dict(seed=seed, cycles=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("mechanism_results.json"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.set_num_threads(1)
    results = dict(scope="synthetic random tokens; no meaningful semantic acquisition test",
                   torch_version=str(torch.__version__), steps=args.steps,
                   runs=[run(seed,args.steps) for seed in (7,19,43)])
    args.output.write_text(json.dumps(results, indent=2)+"\n")
    print("PASS: 3 seeds x 2 growth cycles; exact birth, drift, rollback and reload.")
    print("Active behavior is measured, not assumed retained; see",args.output)


if __name__ == "__main__":
    main()
