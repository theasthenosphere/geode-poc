"""Crucible unit tests for the minimal clean-room GEODE PoC."""
from __future__ import annotations

from zipfile import ZipFile
from pathlib import Path

import pytest
import torch

from geode_poc import (
    BitLinear,
    GeodeConfig,
    GeodeModel,
    expand_bank,
    load_checkpoint,
    max_incumbent_drift,
    save_checkpoint,
    snapshot_incumbents,
    train_isolated_step,
    verify_cond2_ablate_zero,
)


def _tiny_model(seed: int = 0) -> GeodeModel:
    torch.manual_seed(seed)
    cfg = GeodeConfig(vocab_size=64, d_model=32, n_layer=2, n_head=4, bank_width=64, n_banks=2, max_seq=32)
    return GeodeModel(cfg)


def test_2bit_pack_parity_memory_and_no_fp32_autograd_save() -> None:
    torch.manual_seed(7)
    layer = BitLinear(64, 48)
    fp32_bytes = layer.weight_bytes()
    x = torch.randn(2, 8, 64, requires_grad=True)

    layer.eval()
    with torch.no_grad():
        ref = layer(x)

    layer.pack_frozen_()
    packed_bytes = layer.weight_bytes()
    assert packed_bytes < fp32_bytes / 10.0, f"expected >10x compression, got {fp32_bytes} -> {packed_bytes}"
    assert layer.weight is None and layer.is_packed

    # Exact forward parity
    out = layer(x)
    assert torch.equal(out, ref), f"max diff={(out - ref).abs().max().item()}"

    # Autograd must NOT save a full [out, in] FP32 weight tensor
    saved_shapes = []
    def _hook(t):
        saved_shapes.append((tuple(t.shape), t.dtype))
        return t

    with torch.autograd.graph.saved_tensors_hooks(_hook, lambda t: t):
        y = layer(x).sum()
    assert ((48, 64), torch.float32) not in saved_shapes
    y.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_bit_exact_birth_cond2() -> None:
    m = _tiny_model(1)
    m.eval()
    x = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        base_logits = m(x)["logits"].clone()

    nb, trainable = expand_bank(m, pack_frozen_incumbents=True, seed=11)
    assert nb == 2 and len(trainable) > 0

    m.eval()
    with torch.no_grad():
        birth_logits = m(x)["logits"]
    assert float((birth_logits - base_logits).abs().max().item()) == 0.0
    assert verify_cond2_ablate_zero(m, [nb], x, base_logits) == 0.0


def test_all_locked_growth_zero_drift_and_exact_rollback() -> None:
    m = _tiny_model(2)
    m.eval()
    prior_x = torch.randint(0, 64, (2, 16))
    novel_x = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        base_prior_logits = m(prior_x)["logits"].clone()
        base_novel_loss = m(novel_x, labels=novel_x)["loss"].item()

    nb, trainable = expand_bank(m, pack_frozen_incumbents=True, seed=22)
    snap = snapshot_incumbents(m, n_incumbent_banks=nb)
    opt = torch.optim.AdamW(trainable, lr=5e-2)

    # Open gate slightly via gradient steps on novel data
    for _ in range(12):
        train_isolated_step(m, opt, nb, novel_x, prior_x, base_prior_logits, kl_weight=2.0, router_weight=1.0)

    # 1. Newborn must have actually learned (branch_gate moved from 0.0 and novel loss improved)
    gate_mag = sum(abs(float(blk.ffn.banks[nb].branch_gate.item())) for blk in m.blocks)
    assert gate_mag > 1e-3, "newborn branch_gate did not move"
    m.eval()
    with torch.no_grad():
        post_novel_loss = m(novel_x, labels=novel_x)["loss"].item()
    assert post_novel_loss < base_novel_loss

    # 2. Exact 0.0 incumbent parameter & packed-buffer drift
    assert max_incumbent_drift(m, snap) == 0.0

    # 3. Exact 0.0 Condition-2 rollback when newborn is ablated
    assert verify_cond2_ablate_zero(m, [nb], prior_x, base_prior_logits) == 0.0


def test_adversarial_boundary_inputs() -> None:
    m = _tiny_model(3)
    nb, _ = expand_bank(m, pack_frozen_incumbents=True)
    # Idempotent packing call must not raise or corrupt
    m.blocks[0].ffn.banks[0].pack_frozen_()
    # Single-token sequence (T=1) returns None loss without crashing
    out = m(torch.tensor([[5]]), labels=torch.tensor([[5]]))
    assert out["loss"] is None and out["logits"].shape == (1, 1, 64)


def test_router_input_alignment_matches_block_norm2() -> None:
    m = _tiny_model(4)
    m.eval()
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        out = m(x, return_router_inputs=True)
        captured = out["router_inputs"]
        assert len(captured) == len(m.blocks)

        # Independently replay block 0..L-1 and confirm captured[l] == blk.norm2(x_after_attn)
        pos_ids = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = m.embed(x) + m.pos(pos_ids)
        raw_embed = m.embed(x)
        for li, blk in enumerate(m.blocks):
            h_attn = h + blk.attn(blk.norm1(h))
            expected_norm2 = blk.norm2(h_attn)
            assert float((captured[li] - expected_norm2).abs().max().item()) == 0.0
            assert float((captured[li] - raw_embed).abs().max().item()) > 1e-2
            h = h_attn + blk.ffn(expected_norm2)

    # Confirm train_isolated_step updates newborn router parameters using norm2(x)
    nb, trainable = expand_bank(m, pack_frozen_incumbents=True, seed=44)
    before_rw = [blk.ffn.banks[nb].router_weight.detach().clone() for blk in m.blocks]
    opt = torch.optim.AdamW(trainable, lr=5e-2)
    train_isolated_step(m, opt, nb, x, prior_ids=torch.randint(0, 64, (2, 12)), kl_weight=0.0, router_weight=2.0)
    assert any(
        float((blk.ffn.banks[nb].router_weight.detach() - before_rw[li]).abs().max().item()) > 0.0
        for li, blk in enumerate(m.blocks)
    )


@pytest.mark.parametrize("training", [False, True])
def test_birth_preserves_logits(training):
    model = _tiny_model(43).train(training)
    tokens = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        expected = model(tokens)["logits"]
        expand_bank(model, seed=11)
        torch.testing.assert_close(model(tokens)["logits"], expected, rtol=0, atol=0)


def test_packed_incumbent_preserves_earlier_newborn_gradient():
    packed = _tiny_model(43)
    dense = _tiny_model(43)
    newborn_index, _ = expand_bank(packed, seed=11)
    expand_bank(dense, pack_frozen_incumbents=False, seed=11)
    tokens = torch.randint(0, 64, (2, 16))
    gradients = []
    for model in (packed, dense):
        with torch.no_grad():
            for block in model.blocks:
                block.ffn.banks[newborn_index].branch_gate.fill_(0.5)
        model(tokens, labels=tokens)["loss"].backward()
        gradients.append(model.blocks[0].ffn.banks[newborn_index].down_proj.weight.grad)
    assert gradients[0].norm() > 0
    torch.testing.assert_close(*gradients, rtol=1e-5, atol=1e-8)


def test_invalid_incumbent_snapshots_raise():
    model = _tiny_model()
    name, tensor = next(iter(model.named_parameters()))
    for snapshot in ({}, {"missing": tensor}, {name: tensor[:1]},
                     {name: tensor.double()}, {name: torch.full_like(tensor, torch.nan)}):
        with pytest.raises(ValueError):
            max_incumbent_drift(model, snapshot)


def test_checkpoint_round_trip(tmp_path):
    model = _tiny_model().eval()
    newborn, _ = expand_bank(model)
    with torch.no_grad():
        for block in model.blocks:
            block.ffn.banks[newborn].branch_gate.fill_(0.5)
        model.blocks[1].ffn.banks[newborn]._ablate_zero = True
    tokens = torch.randint(0, 64, (2, 16))
    path = tmp_path / "grown.pt"
    save_checkpoint(model, path)
    restored = load_checkpoint(path)
    assert restored.cfg == model.cfg
    assert restored.training is False
    assert restored.lm_head.weight is restored.embed.weight
    assert restored.blocks[0].ffn.banks[0].up_proj.is_packed
    assert restored.blocks[0].ffn.banks[newborn].router_active
    assert restored.blocks[1].ffn.banks[newborn]._ablate_zero
    assert [name for name, p in restored.named_parameters() if p.requires_grad] == [
        name for name, p in model.named_parameters() if p.requires_grad
    ]
    torch.testing.assert_close(restored(tokens)["logits"], model(tokens)["logits"], rtol=0, atol=0)


def test_source_export_validates_exact_file_list(tmp_path):
    from export_source import PUBLIC_FILES, export_source

    root = Path(__file__).resolve().parent.parent
    output = tmp_path / "release.zip"
    export_source(root, output)
    with ZipFile(output) as archive:
        assert archive.namelist() == list(PUBLIC_FILES)
        assert archive.testzip() is None
    with pytest.raises(FileExistsError):
        export_source(root, output)
