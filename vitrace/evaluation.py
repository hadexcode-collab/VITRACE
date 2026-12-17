"""Matched patch interventions used only after attribution is complete."""

from dataclasses import dataclass
from statistics import fmean

import torch
from torch import Tensor

DIRECTION_BUDGETS = (10, 20, 39)
CURVE_STEPS = 20


def patch_counts(n_patches: int, steps: int = CURVE_STEPS) -> tuple[int, ...]:
    if not 1 <= steps <= n_patches:
        raise ValueError("Curve steps must be between one and the patch count.")
    return tuple(round(i * n_patches / steps) for i in range(steps + 1))


def probability_auc(counts, probabilities, n_patches: int) -> float:
    if (len(counts) != len(probabilities) or not counts or counts[0] != 0
            or counts[-1] != n_patches or any(y <= x for x, y in zip(counts, counts[1:]))):
        raise ValueError("The curve must span zero through all patches at strictly increasing counts.")
    if not all(0 <= probability <= 1 for probability in probabilities):
        raise ValueError("AUC values must be target probabilities.")
    return sum((right - left) * (a + b) * 0.5 / n_patches
               for left, right, a, b in zip(counts, counts[1:], probabilities, probabilities[1:]))


def patch_order(scores: Tensor, descending: bool = True) -> Tensor:
    if scores.ndim != 1 or not torch.isfinite(scores).all():
        raise ValueError("Expected a finite vector of patch scores.")
    return scores.cpu().argsort(descending=descending, stable=True)


def changed_regions(order: Tensor, counts: list[int], grid: tuple[int, int],
                    patch: tuple[int, int], device: torch.device) -> Tensor:
    """Return one pixel mask per count, with True marking the ranked patches."""
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(order.numel())
    selected = ranks.unsqueeze(0) < torch.tensor(counts).unsqueeze(1)
    return (selected.reshape(-1, *grid).repeat_interleave(patch[0], dim=1)
            .repeat_interleave(patch[1], dim=2).unsqueeze(1).to(device))


@dataclass(frozen=True)
class TargetValues:
    logit: float
    probability: float


class PatchEvaluation:
    def __init__(self, model, image: Tensor, target: int, clean_logits: Tensor, batch_size: int):
        self.model = model
        self.image = image
        self.target = target
        self.batch_size = batch_size
        self.patch = model.patch_embed.patch_size
        self.grid = model.patch_embed.grid_size
        self.n_patches = self.grid[0] * self.grid[1]
        self.counts = patch_counts(self.n_patches)
        self.baseline = torch.zeros_like(image)  # normalized zero is RGB channel mean
        self.images_evaluated = 1                 # one baseline forward, shared across methods
        self.clean = self._values(clean_logits)[0]
        with torch.inference_mode():
            self.empty = self._values(model(self.baseline))[0]

    def _values(self, logits: Tensor) -> list[TargetValues]:
        pairs = torch.stack((logits[:, self.target], logits.softmax(dim=1)[:, self.target]), dim=1)
        return [TargetValues(*row) for row in pairs.cpu().tolist()]

    @torch.inference_mode()
    def evaluate(self, order: Tensor, counts: tuple[int, ...], *, insertion: bool) -> list[TargetValues]:
        output = []
        for start in range(0, len(counts), self.batch_size):
            batch_counts = list(counts[start:start + self.batch_size])
            mask = changed_regions(order, batch_counts, self.grid, self.patch, self.image.device)
            kept = mask if insertion else ~mask
            output.extend(self._values(self.model(torch.where(kept, self.image, self.baseline))))
        self.images_evaluated += len(counts)
        return output

    def curve(self, order: Tensor, *, insertion: bool) -> list[TargetValues]:
        first, last = (self.empty, self.clean) if insertion else (self.clean, self.empty)
        return [first, *self.evaluate(order, self.counts[1:-1], insertion=insertion), last]

    def experiment(self, order: Tensor) -> dict:
        deletion = self.curve(order, insertion=False)
        insertion = self.curve(order, insertion=True)
        return {
            "deletion": deletion, "insertion": insertion,
            "deletion_auc": probability_auc(self.counts, [value.probability for value in deletion], self.n_patches),
            "insertion_auc": probability_auc(self.counts, [value.probability for value in insertion], self.n_patches),
        }

    def directional(self, scores: Tensor, deletion: list[TargetValues]) -> dict:
        positive_count = int((scores > 0).sum())
        negative_count = int((scores < 0).sum())
        valid_negative_budgets = tuple(k for k in DIRECTION_BUDGETS if k <= negative_count)
        negatives = dict(zip(valid_negative_budgets,
                             self.evaluate(patch_order(scores, descending=False), valid_negative_budgets,
                                           insertion=False), strict=True))
        return {
            "positive_patch_count": positive_count, "negative_patch_count": negative_count,
            "positive_drop": {k: self.clean.logit - deletion[self.counts.index(k)].logit
                              if k <= positive_count else None for k in DIRECTION_BUDGETS},
            "negative_rise": {k: negatives[k].logit - self.clean.logit
                              if k in negatives else None for k in DIRECTION_BUDGETS},
        }


def random_control(evaluation: PatchEvaluation, repeats: int, seed: int) -> tuple[dict, list[dict]]:
    generator = torch.Generator().manual_seed(seed)
    trials = [evaluation.experiment(torch.randperm(evaluation.n_patches, generator=generator))
              for _ in range(repeats)]
    mean_curves = {}
    for direction in ("deletion", "insertion"):
        points = zip(*(trial[direction] for trial in trials), strict=True)
        mean_curves[direction] = [TargetValues(fmean(point.logit for point in group),
                                              fmean(point.probability for point in group)) for group in points]
    mean_curves.update({metric: fmean(trial[metric] for trial in trials)
                        for metric in ("deletion_auc", "insertion_auc")})
    # The same random deletion distribution gives a drop control and a rise control.
    drop = {k: evaluation.clean.logit - mean_curves["deletion"][evaluation.counts.index(k)].logit
            for k in DIRECTION_BUDGETS}
    mean_curves.update(positive_drop=drop, negative_rise={k: -delta for k, delta in drop.items()})
    return mean_curves, trials
