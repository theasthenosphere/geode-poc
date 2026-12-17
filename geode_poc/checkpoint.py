"""Versioned model checkpoints for the minimal GEODE PoC."""
from dataclasses import asdict

import torch

from .model import GeodeConfig, GeodeModel, TernarySwiGLUBank
from .packed_ternary import BitLinear


def save_checkpoint(model: GeodeModel, path) -> None:
    """Save model tensors, topology, and runtime flags."""
    torch.save({
        "version": 1,
        "config": asdict(model.cfg),
        "state": model.state_dict(),
        "trainable": [name for name, p in model.named_parameters() if p.requires_grad],
        "bank_flags": {
            name: (bank.router_active, bank._ablate_zero)
            for name, bank in model.named_modules() if isinstance(bank, TernarySwiGLUBank)
        },
        "training": model.training,
    }, path)


def load_checkpoint(path, *, device="cpu") -> GeodeModel:
    """Restore packed and unpacked layers from a versioned model checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("version") != 1:
        raise ValueError("Unsupported GEODE PoC checkpoint version")
    model = GeodeModel(GeodeConfig(**checkpoint["config"]))
    state = checkpoint["state"]
    banks = {}
    for name, module in model.named_modules():
        if isinstance(module, TernarySwiGLUBank):
            banks[name] = module
        if not isinstance(module, BitLinear) or f"{name}.packed_codes" not in state:
            continue
        codes = state[f"{name}.packed_codes"]
        scale = state.get(f"{name}.row_scale")
        expected_shape = (module.out_features, (module.in_features + 3) // 4)
        if (codes.dtype != torch.uint8 or codes.shape != expected_shape
                or scale is None or not scale.is_floating_point()
                or scale.shape != (module.out_features, 1)):
            raise ValueError(f"Invalid packed projection: {name}")
        module.weight = None
        module.packed_codes = torch.empty_like(codes)
        module.row_scale = torch.empty_like(scale)
        module.is_packed = True
    model.load_state_dict(state, strict=True, assign=True)
    # Assignment can replace each side of a tied parameter independently.
    if not torch.equal(model.embed.weight, model.lm_head.weight):
        raise ValueError("Checkpoint embedding and output weights disagree")
    model.lm_head.weight = model.embed.weight
    if banks.keys() != checkpoint["bank_flags"].keys():
        raise ValueError("Checkpoint bank metadata does not match model topology")
    for name, bank in banks.items():
        bank.router_active, bank._ablate_zero = checkpoint["bank_flags"][name]
    parameters = dict(model.named_parameters())
    trainable = set(checkpoint["trainable"])
    if not trainable.issubset(parameters):
        raise ValueError("Checkpoint has unknown trainable parameters")
    for name, parameter in parameters.items():
        parameter.requires_grad_(name in trainable)
    return model.train(checkpoint["training"])
