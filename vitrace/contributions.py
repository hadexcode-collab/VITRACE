"""Signed first-order estimates along the two CaiT class-attention value paths."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import linear

from .inspection import AttentionTrace, Inspection


@dataclass
class ClassContributions:
    weighted_values: Tensor
    transfers: Tensor
    scores: Tensor
    bias_transfer: Tensor


def class_contributions(layer: AttentionTrace) -> ClassContributions:
    """Return one transfer and score per key, with class self in slot zero."""
    if layer.attention.shape[2] != 1:
        raise ValueError("Class attention must have exactly one receiver.")
    weights = layer.attention[:, :, 0, :].unsqueeze(-1)
    weighted = weights * layer.values  # B, heads, keys, head_dim
    bank = weighted.transpose(1, 2).flatten(start_dim=2)
    transfers = linear(bank, layer.projection_weight) * layer.gamma_attention
    scores = (transfers * layer.residual_gradient).sum(dim=-1)
    bias_transfer = layer.projection_bias * layer.gamma_attention
    return ClassContributions(weighted, transfers, scores, bias_transfer)


def contribution_grid(inspection: Inspection, layers: list[ClassContributions]) -> Tensor:
    return torch.stack([layer.scores[0, 1:] for layer in layers]).sum(dim=0).reshape(
        inspection.architecture["grid"]
    )


def validate_reconstruction(inspection: Inspection, layers: list[ClassContributions]) -> dict:
    """Verify that captured weights/values reproduce the model's residual updates."""
    patch_errors = []
    for trace in inspection.patch_layers:
        heads = trace.attention @ trace.values
        merged = heads.transpose(1, 2).flatten(start_dim=2)
        expected = linear(merged, trace.projection_weight, trace.projection_bias)
        expected = expected * trace.gamma_attention
        torch.testing.assert_close(expected, trace.residual_update, atol=3e-4, rtol=1e-4)
        patch_errors.append((expected - trace.residual_update).abs().max().item())

    class_checks = []
    for trace, result in zip(inspection.class_layers, layers, strict=True):
        reconstructed = result.transfers.sum(dim=1, keepdim=True) + result.bias_transfer
        torch.testing.assert_close(reconstructed, trace.residual_update, atol=3e-4, rtol=1e-4)
        bias_score = (result.bias_transfer * trace.residual_gradient).sum()
        total = result.scores.sum() + bias_score
        expected = (trace.residual_update * trace.residual_gradient).sum()
        torch.testing.assert_close(total, expected, atol=3e-4, rtol=1e-4)
        class_checks.append({
            "update_max_abs_error": (reconstructed - trace.residual_update).abs().max().item(),
            "score_abs_error": (total - expected).abs().item(),
            "class_self_score": result.scores[0, 0].item(),
            "projection_bias_score": bias_score.item(),
        })
    return {"patch_update_max_abs_error": max(patch_errors), "class_layers": class_checks}
