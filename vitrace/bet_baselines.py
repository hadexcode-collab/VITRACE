"""Gradient × input, conventional attention rollout, and rank comparisons."""

import torch
from torch import Tensor


def gradient_times_input(image: Tensor, gradient: Tensor, patch: tuple[int, int]) -> Tensor:
    rows, cols = patch
    pixels = (image * gradient)[0].sum(dim=0)
    return pixels.unfold(0, rows, rows).unfold(1, cols, cols).sum(dim=(-2, -1)).flatten()


def attention_rollout(patch_layers: list[Tensor], class_layers: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Return patch mass and residual class self mass from the class rollout."""
    n = patch_layers[0].shape[0]
    identity = torch.eye(n, dtype=patch_layers[0].dtype, device=patch_layers[0].device)
    patch_sources = identity
    for attention in patch_layers:
        transition = attention + identity
        patch_sources = (transition / transition.sum(dim=-1, keepdim=True)) @ patch_sources
    sources = patch_sources.new_zeros(n)
    self_mass = patch_sources.new_ones(())
    for attention in class_layers:
        residual = 1 + attention[0]
        normalizer = 1 + attention.sum()
        sources = (residual * sources + attention[1:] @ patch_sources) / normalizer
        self_mass = residual * self_mass / normalizer
    return sources, self_mass


def _ranks(values: Tensor) -> Tensor:
    _, inverse, counts = torch.unique(values, sorted=True, return_inverse=True, return_counts=True)
    return (counts.cumsum(0) - 0.5 * (counts - 1))[inverse].double()


def compare_maps(first: Tensor, second: Tensor, signed: bool) -> dict:
    first, second = first.cpu().double(), second.cpu().double()
    top = min(20, first.numel())
    a = set(first.abs().argsort(descending=True, stable=True)[:top].tolist())
    b = set(second.abs().argsort(descending=True, stable=True)[:top].tolist())
    result = {"top_k": top, "largest_magnitude_overlap": len(a & b)}

    def spearman(x, y):
        x_rank, y_rank = _ranks(x), _ranks(y)
        x_rank, y_rank = x_rank - x_rank.mean(), y_rank - y_rank.mean()
        magnitude = (x_rank.norm() * y_rank.norm()).item()
        return x_rank.dot(y_rank).item() / magnitude if magnitude else None

    result["magnitude_spearman"] = spearman(first.abs(), second.abs())
    if signed:
        result["signed_spearman"] = spearman(first, second)
        result["sign_agreement"] = (first.sign() == second.sign()).double().mean().item()
    return result
