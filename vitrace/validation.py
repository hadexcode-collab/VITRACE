"""Finite-difference checks against the actual pretrained model."""

from contextlib import ExitStack

import torch
from timm.models.cait import Cait
from torch import Tensor

from .contributions import ClassContributions
from .inspection import Inspection


@torch.no_grad()
def validate_directions(
    model: Cait, image: Tensor, inspection: Inspection, layers: list[ClassContributions]
) -> list[dict]:
    """Check the derivative along a strong patch transfer at each class residual."""
    def shifted_target(block, offset):
        first_call = True

        def shift(_module, args):
            nonlocal first_call
            if first_call:
                first_call = False
                return (args[0] + offset,)
            return None

        with ExitStack() as stack:
            stack.callback(block.drop_path.register_forward_pre_hook(shift).remove)
            return model(image)[0, inspection.target].item()

    checks = []
    step = 0.05
    for block, layer in zip(model.blocks_token_only, layers, strict=True):
        key = int(layer.scores[0, 1:].abs().argmax().item()) + 1
        transfer = layer.transfers[:, key:key + 1, :]
        plus = shifted_target(block, step * transfer)
        minus = shifted_target(block, -step * transfer)
        observed = (plus - minus) / (2 * step)
        predicted = layer.scores[0, key].item()
        torch.testing.assert_close(observed, predicted, atol=1e-3, rtol=3e-3)
        checks.append({
            "patch_index": key - 1,
            "step": step,
            "gradient_dot_transfer": predicted,
            "central_difference": observed,
            "absolute_error": abs(observed - predicted),
        })
    return checks
