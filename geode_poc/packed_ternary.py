"""Minimal 2-bit packed ternary linear layer with custom transient-unpack autograd.

Demonstrates the core GEODE memory invariant: frozen incumbent projections are stored
as 2-bit ternary codes (4 weights per uint8 byte) plus per-row FP32 scales, releasing
FP32 master weights (~15x memory reduction) and unpacking transiently without saving
an [out, in] FP32 weight tensor in the autograd graph.
"""
from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _unpack_2bit_poc_kernel(
        p_ptr,
        s_ptr,
        w_ptr,
        out_f,
        in_f,
        stride,
        kind: tl.constexpr,
        block: tl.constexpr,
    ):
        ix = tl.program_id(0) * block + tl.arange(0, block)
        mask = ix < out_f * in_f
        row = ix // in_f
        col = ix % in_f
        v = tl.load(p_ptr + row * stride + (col >> 2), mask=mask, other=0)
        c = (v >> ((col & 3) * 2)) & 3
        sign = tl.where(c == 2, -1, c).to(tl.float32)
        sc = tl.load(s_ptr + row, mask=mask, other=0.0)
        if kind == 0:
            res = (sign * sc).to(tl.float32)
        elif kind == 1:
            res = (sign.to(tl.bfloat16) * sc.to(tl.bfloat16)).to(tl.bfloat16)
        else:
            res = (sign.to(tl.float16) * sc.to(tl.float16)).to(tl.float16)
        tl.store(w_ptr + ix, res, mask=mask)


def _quantize_ternary_rowwise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize FP32 weight [out, in] to ternary codes {-1, 0, +1} and per-row scale."""
    scale = w.detach().abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
    codes = torch.clamp(torch.round(w / scale), -1.0, 1.0)
    return codes, scale


def _pack_2bit(codes_i8: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Pack int8 ternary codes in {-1, 0, +1} into uint8 (4 codes/byte: 0->0, +1->1, -1->2)."""
    out_f, in_f = codes_i8.shape
    pad = (-in_f) % 4
    if pad:
        codes_i8 = F.pad(codes_i8, (0, pad), value=0)
    mapped = torch.where(codes_i8 > 0, 1, torch.where(codes_i8 < 0, 2, 0)).to(torch.uint8)
    grouped = mapped.view(out_f, -1, 4)
    packed = (
        grouped[..., 0]
        | (grouped[..., 1] << 2)
        | (grouped[..., 2] << 4)
        | (grouped[..., 3] << 6)
    )
    return packed.contiguous(), in_f


def _unpack_2bit_eager(
    packed: torch.Tensor, in_features: int, scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Eager fallback: transiently decode 2-bit uint8 codes + per-row scale."""
    out_f, n_bytes = packed.shape
    c0 = (packed & 0x03).to(torch.int8)
    c1 = ((packed >> 2) & 0x03).to(torch.int8)
    c2 = ((packed >> 4) & 0x03).to(torch.int8)
    c3 = ((packed >> 6) & 0x03).to(torch.int8)
    codes = torch.stack((c0, c1, c2, c3), dim=-1).view(out_f, n_bytes * 4)[:, :in_features]
    # Map {0 -> 0, 1 -> +1, 2 -> -1}
    vals = torch.where(codes == 2, -1, codes).to(dtype)
    return vals * scale.to(dtype)


def _unpack_2bit(
    packed: torch.Tensor, in_features: int, scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Transiently decode 2-bit uint8 codes + per-row scale back to weighted ternary matrix.

    Uses a single-pass coalesced Triton kernel on CUDA when available (disable via
    `GEODE_POC_TRITON_UNPACK=0`), falling back bit-identically to eager PyTorch.
    """
    use_triton = (
        _TRITON_AVAILABLE
        and packed.device.type == "cuda"
        and scale.device == packed.device
        and dtype in (torch.float32, torch.bfloat16, torch.float16)
        and os.environ.get("GEODE_POC_TRITON_UNPACK", "1").strip().lower()
        not in ("0", "false", "off", "no")
    )
    if not use_triton:
        return _unpack_2bit_eager(packed, in_features, scale, dtype)
    out_f, stride = packed.shape
    n_total = out_f * in_features
    out = torch.empty((out_f, in_features), device=packed.device, dtype=dtype)
    if n_total == 0:
        return out
    kind = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}[dtype]
    p_c = packed.contiguous()
    s_c = scale.contiguous().view(-1)
    _unpack_2bit_poc_kernel[(triton.cdiv(n_total, 1024),)](
        p_c, s_c, out, out_f, in_features, stride, kind, 1024,
        num_warps=4, enable_fp_fusion=False,
    )
    return out


class _PackedTernaryLinearFn(torch.autograd.Function):
    """Custom autograd linear over 2-bit packed frozen weights (never saves [out, in] FP32 W)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed: torch.Tensor,
        scale: torch.Tensor,
        in_features: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(packed, scale)
        ctx.in_features = int(in_features)
        # Match the unpacked path's input dtype before linear applies autocast.
        w = _unpack_2bit(packed, in_features, scale, dtype=x.dtype)
        y = F.linear(x, w)
        ctx.input_dtype = x.dtype
        ctx.compute_dtype = y.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        packed, scale = ctx.saved_tensors
        w = _unpack_2bit(packed, ctx.in_features, scale, dtype=ctx.input_dtype)
        with torch.autocast(grad_out.device.type, enabled=False):
            grad_x = grad_out.to(ctx.compute_dtype).matmul(w.to(ctx.compute_dtype))
        return grad_x.to(ctx.input_dtype), None, None, None


class BitLinear(nn.Module):
    """Ternary QAT linear layer supporting exact 2-bit frozen packing (`pack_frozen_`)."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight: Optional[nn.Parameter] = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.register_buffer("packed_codes", None, persistent=True)
        self.register_buffer("row_scale", None, persistent=True)
        self.is_packed: bool = False

    def pack_frozen_(self) -> None:
        """Quantize, pack to 2-bit uint8 + per-row scale, and release FP32 master weights."""
        if self.is_packed:
            return
        if self.weight is None:
            raise RuntimeError("BitLinear has no weight tensor to pack.")
        with torch.no_grad():
            codes, scale = _quantize_ternary_rowwise(self.weight.detach().float())
            packed, _ = _pack_2bit(codes.to(torch.int8))
            self.packed_codes = packed
            self.row_scale = scale.float().contiguous()
            self.weight = None
            self.is_packed = True

    def weight_bytes(self) -> int:
        """Exact byte footprint of stored weights (FP32 master vs. 2-bit packed + scales)."""
        if self.is_packed and self.packed_codes is not None and self.row_scale is not None:
            return int(self.packed_codes.numel() * self.packed_codes.element_size()) + int(
                self.row_scale.numel() * self.row_scale.element_size()
            )
        if self.weight is not None:
            return int(self.weight.numel() * self.weight.element_size())
        return 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_packed:
            assert self.packed_codes is not None and self.row_scale is not None
            return _PackedTernaryLinearFn.apply(x, self.packed_codes, self.row_scale, self.in_features)
        assert self.weight is not None
        latent = self.weight.detach()
        codes, scale = _quantize_ternary_rowwise(latent.float())
        weight = (codes * scale).to(x.dtype)
        if self.training and self.weight.requires_grad:
            # Add a zero with identity derivative. The forward value uses
            # exactly the same quantization as the packed representation.
            weight = weight + (self.weight - latent).to(x.dtype)
        return F.linear(x, weight)
