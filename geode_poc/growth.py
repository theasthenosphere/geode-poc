"""All-locked additive bank expansion, 2-bit incumbent packing, and Condition-2 verification."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import GeodeModel, TernarySwiGLUBank


def expand_bank(
    model: GeodeModel,
    *,
    pack_frozen_incumbents: bool = True,
    seed: int = 42,
) -> Tuple[int, List[nn.Parameter]]:
    """Append one zero-initialized, independently routed bank to every block.

    - Locks 100% of incumbent parameters (`requires_grad=False`, zero optimizer state).
    - Optionally packs all frozen incumbent banks into 2-bit ternary storage (`pack_frozen_`).
    - Newborn `branch_gate` starts at 0.0 -> guaranteed bit-exact birth (`max|dlogit| == 0.0`).
    """
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # 1. Freeze all incumbent parameters
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None

    # 2. Optionally pack all frozen incumbent banks to 2-bit storage
    if pack_frozen_incumbents:
        for blk in model.blocks:
            for bank in blk.ffn.banks:
                bank.pack_frozen_()

    # 3. Append one zero-gated newborn bank per layer
    new_idx = len(model.blocks[0].ffn.banks)
    trainable: List[nn.Parameter] = []
    for blk in model.blocks:
        nb = TernarySwiGLUBank(
            model.cfg.d_model,
            model.cfg.bank_width,
            init_gate=0.0,
            router_active=True,
        ).to(device=dev, dtype=dtype)
        with torch.no_grad():
            for proj in (nb.gate_proj, nb.up_proj, nb.down_proj):
                assert proj.weight is not None
                proj.weight.copy_(
                    torch.randn(proj.weight.shape, generator=gen, dtype=torch.float32).to(dev, dtype) * 0.02
                )
        blk.ffn.banks.append(nb)
        for p in nb.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    model.cfg.n_banks = new_idx + 1
    return new_idx, trainable


def snapshot_incumbents(model: GeodeModel, n_incumbent_banks: int) -> Dict[str, torch.Tensor]:
    """Snapshot every non-newborn parameter and packed buffer for exact drift verification."""
    snap: Dict[str, torch.Tensor] = {}
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if ".ffn.banks." in name:
            parts = name.split(".")
            b_idx = int(parts[parts.index("banks") + 1])
            if b_idx >= n_incumbent_banks:
                continue
        snap[name] = t.detach().cpu().clone()
    return snap


def max_incumbent_drift(model: GeodeModel, snap: Dict[str, torch.Tensor]) -> float:
    """Return maximum absolute difference across all frozen incumbent tensors (0.0 target)."""
    cur = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    if not snap:
        raise ValueError("Incumbent snapshot is empty")
    max_d = 0.0
    for name, ref in snap.items():
        t = cur.get(name)
        if t is None or t.shape != ref.shape or t.dtype != ref.dtype:
            raise ValueError(f"Missing or incompatible incumbent tensor: {name}")
        current = t.detach().cpu()
        if not torch.isfinite(current).all() or not torch.isfinite(ref).all():
            raise ValueError(f"Non-finite incumbent tensor: {name}")
        if not torch.equal(current, ref):
            delta = (current.to(torch.float64) - ref.to(torch.float64)).abs()
            max_d = max(max_d, float(delta.max().item()))
    return max_d


@torch.no_grad()
def verify_cond2_ablate_zero(
    model: GeodeModel,
    newborn_indices: Sequence[int],
    input_ids: torch.Tensor,
    base_logits: torch.Tensor,
) -> float:
    """Condition 2 Oracle: disabling newborn bank(s) must restore pre-expansion logits exactly."""
    indices = tuple(dict.fromkeys(newborn_indices))
    if any(index < 0 or index >= len(block.ffn.banks)
           for block in model.blocks for index in indices):
        raise ValueError("Invalid newborn bank index")
    previous = [(block.ffn.banks[index], block.ffn.banks[index]._ablate_zero)
                for block in model.blocks for index in indices]
    was_training = model.training
    try:
        model.eval()
        for bank, _ in previous:
            bank._ablate_zero = True
        logits = model(input_ids)["logits"]
        if logits.shape != base_logits.shape or logits.dtype != base_logits.dtype:
            raise ValueError("Baseline and ablated logits must have matching shape and dtype")
        reference = base_logits.to(logits.device, torch.float64)
        return float((logits.to(torch.float64) - reference).abs().max().item())
    finally:
        for bank, ablated in previous:
            bank._ablate_zero = ablated
        model.train(was_training)


def train_isolated_step(
    model: GeodeModel,
    optimizer: torch.optim.Optimizer,
    newborn_idx: int,
    novel_ids: torch.Tensor,
    prior_ids: Optional[torch.Tensor] = None,
    prior_base_logits: Optional[torch.Tensor] = None,
    *,
    kl_weight: float = 4.0,
    router_weight: float = 2.0,
) -> Dict[str, float]:
    """Minimal clean-room isolated growth step (NTP + prior KL anchor + router separation)."""
    model.train(True)
    optimizer.zero_grad(set_to_none=True)

    want_router = router_weight > 0.0
    nov_out = model(novel_ids, labels=novel_ids, return_router_inputs=want_router)
    ce_loss = nov_out["loss"] if nov_out["loss"] is not None else novel_ids.new_tensor(0.0, dtype=torch.float32)
    total = ce_loss
    kl_val = 0.0

    pri_out = None
    if prior_ids is not None and (
        (prior_base_logits is not None and kl_weight > 0.0) or want_router
    ):
        if prior_base_logits is not None and kl_weight > 0.0:
            pri_out = model(prior_ids, return_router_inputs=want_router)
            pri_logits = pri_out["logits"][:, :-1, :].float()
            ref_logits = prior_base_logits[:, :-1, :].to(pri_logits.device).float()
            kl_t = F.kl_div(
                F.log_softmax(pri_logits / 2.0, dim=-1),
                F.softmax(ref_logits / 2.0, dim=-1),
                reduction="batchmean",
            ) * 4.0
            total = total + float(kl_weight) * kl_t
            kl_val = float(kl_t.detach().item())
        else:
            with torch.no_grad():
                pri_out = model(prior_ids, return_router_inputs=True)

    # Input-router separation on each block's actual normalized FFN input norm2(x)
    if want_router:
        r_terms = []
        nov_router_inputs = nov_out["router_inputs"]
        pri_router_inputs = pri_out["router_inputs"] if pri_out is not None else None
        for li, blk in enumerate(model.blocks):
            nb = blk.ffn.banks[newborn_idx]
            p_nov = nb.router_probs(nov_router_inputs[li])
            r_terms.append(F.relu(0.85 - p_nov.mean()).pow(2))
            if pri_router_inputs is not None:
                p_pri = nb.router_probs(pri_router_inputs[li])
                r_terms.append(F.relu(p_pri - 0.05).pow(2).mean())
        total = total + float(router_weight) * torch.stack(r_terms).mean()

    total.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    return {
        "ce_loss": float(ce_loss.detach().item()),
        "kl_loss": kl_val,
        "total_loss": float(total.detach().item()),
    }
