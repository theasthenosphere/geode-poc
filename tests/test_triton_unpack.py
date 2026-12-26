"""Bitwise-exactness and fallback tests for single-pass Triton _unpack_2bit."""
from __future__ import annotations

import pytest
import torch

from geode_poc.packed_ternary import (
    _pack_2bit,
    _quantize_ternary_rowwise,
    _unpack_2bit,
    _unpack_2bit_eager,
)


def test_triton_unpack_bitwise_exact_and_toggle(monkeypatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton unpack parity test")

    gen = torch.Generator(device="cpu").manual_seed(755)
    for out_f, in_f in [(1, 1), (3, 5), (48, 63), (128, 64), (512, 256), (512, 1024)]:
        x = torch.randn((out_f, in_f), generator=gen).cuda()
        codes, scale = _quantize_ternary_rowwise(x)
        scale[0] = 0.0
        packed, flen = _pack_2bit(codes.to(torch.int8))
        assert flen == in_f

        for dt in (torch.float32, torch.bfloat16, torch.float16):
            ref = _unpack_2bit_eager(packed, in_f, scale, dt)
            monkeypatch.setenv("GEODE_POC_TRITON_UNPACK", "1")
            got_triton = _unpack_2bit(packed, in_f, scale, dt)
            assert torch.equal(ref, got_triton), f"Triton mismatch for {(out_f, in_f)} {dt}"

            monkeypatch.setenv("GEODE_POC_TRITON_UNPACK", "0")
            got_eager = _unpack_2bit(packed, in_f, scale, dt)
            assert torch.equal(ref, got_eager), f"Eager fallback mismatch for {(out_f, in_f)} {dt}"
