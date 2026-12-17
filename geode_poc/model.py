"""Minimal banked ternary SwiGLU transformer demonstrating bit-exact additive growth."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .packed_ternary import BitLinear


@dataclass
class GeodeConfig:
    vocab_size: int = 256
    d_model: int = 64
    n_layer: int = 2
    n_head: int = 4
    bank_width: int = 128
    n_banks: int = 2
    max_seq: int = 64


class TernarySwiGLUBank(nn.Module):
    """Single modular ternary SwiGLU FFN bank with scalar branch gate and optional router."""

    def __init__(
        self,
        d_model: int,
        bank_width: int,
        *,
        init_gate: float = 1.0,
        router_active: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.bank_width = int(bank_width)
        self.gate_proj = BitLinear(d_model, bank_width)
        self.up_proj = BitLinear(d_model, bank_width)
        self.down_proj = BitLinear(bank_width, d_model)
        # Scalar branch gate: 0.0 at birth guarantees exact functional identity (Cond 2 = 0.0)
        self.branch_gate = nn.Parameter(torch.tensor(float(init_gate)))
        self.router_active: bool = bool(router_active)
        self.router_weight = nn.Parameter(torch.zeros(d_model))
        self.router_bias = nn.Parameter(torch.tensor(0.0))
        self._ablate_zero: bool = False

    def router_logits(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() @ self.router_weight.float()) * (self.d_model ** -0.5) + self.router_bias.float()

    def router_probs(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.router_logits(x))

    def pack_frozen_(self) -> None:
        self.gate_proj.pack_frozen_()
        self.up_proj.pack_frozen_()
        self.down_proj.pack_frozen_()

    def weight_bytes(self) -> int:
        return self.gate_proj.weight_bytes() + self.up_proj.weight_bytes() + self.down_proj.weight_bytes()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._ablate_zero:
            return torch.zeros_like(x)
        g = torch.tanh(self.branch_gate).to(x.dtype)
        # Exact step-0 no-op when newborn gate is 0.0
        if not self.training and float(g.detach().abs().item()) == 0.0:
            return torch.zeros_like(x)
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        y = self.down_proj(h) * g
        if self.router_active:
            p = self.router_probs(x).unsqueeze(-1).to(x.dtype)
            y = y * p
        return y


class BankedSwiGLU(nn.Module):
    """Additive sum of modular ternary FFN banks with differentiable frozen incumbent paths."""

    def __init__(self, d_model: int, bank_width: int, n_banks: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.bank_width = int(bank_width)
        self.banks = nn.ModuleList(
            [TernarySwiGLUBank(d_model, bank_width, init_gate=1.0, router_active=False) for _ in range(n_banks)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc: Optional[torch.Tensor] = None
        for bank in self.banks:
            if bank._ablate_zero:
                continue
            yb = bank(x)
            acc = yb if acc is None else (acc + yb)
        return torch.zeros_like(x) if acc is None else acc


class CausalSelfAttention(nn.Module):
    """Minimal multi-head causal self-attention."""

    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = int(n_head)
        self.d_head = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(B, T, D))


class GeodeBlock(nn.Module):
    def __init__(self, cfg: GeodeConfig) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_head)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = BankedSwiGLU(cfg.d_model, cfg.bank_width, cfg.n_banks)

    def forward(
        self,
        x: torch.Tensor,
        capture_router_inputs: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        h_ffn = self.norm2(x)
        if capture_router_inputs is not None:
            capture_router_inputs.append(h_ffn.detach())
        x = x + self.ffn(h_ffn)
        return x


class GeodeModel(nn.Module):
    """Minimal decoder-only transformer with banked ternary SwiGLU layers."""

    def __init__(self, cfg: GeodeConfig) -> None:
        super().__init__()
        self.cfg = replace(cfg)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_seq, cfg.d_model)
        self.blocks = nn.ModuleList([GeodeBlock(cfg) for _ in range(cfg.n_layer)])
        self.final_norm = nn.RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        *,
        return_router_inputs: bool = False,
    ) -> Dict[str, Any]:
        B, T = input_ids.shape
        if T > self.cfg.max_seq:
            raise ValueError(f"Sequence length {T} exceeds max_seq={self.cfg.max_seq}")
        pos_ids = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos(pos_ids)
        router_inputs: Optional[List[torch.Tensor]] = [] if return_router_inputs else None
        for blk in self.blocks:
            x = blk(x, capture_router_inputs=router_inputs)
        h = self.final_norm(x)
        logits = self.lm_head(h)
        loss = None
        if labels is not None and T >= 2:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        out: Dict[str, Any] = {"logits": logits, "loss": loss, "hidden": h}
        if router_inputs is not None:
            out["router_inputs"] = router_inputs
        return out
