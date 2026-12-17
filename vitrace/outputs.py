"""Write single-image traces, patch scores, and a signed overlay."""

import csv
from dataclasses import fields
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms.functional import to_pil_image

from .contributions import ClassContributions
from .inspection import Inspection


def write_overlay(crop: Image.Image, grid: Tensor, output: Path) -> None:
    scores = grid.cpu()
    maximum = scores.abs().max().item()
    magnitude = scores.abs() / maximum if maximum else scores.abs()
    positive = scores >= 0
    red, blue = (235, 60, 42), (39, 115, 246)
    colors = torch.where(
        positive.unsqueeze(-1), torch.tensor(red), torch.tensor(blue)
    )
    color_grid = to_pil_image(colors.to(torch.uint8).permute(2, 0, 1))
    alpha_grid = to_pil_image((magnitude * (0.8 * 255)).round().to(torch.uint8))
    resample = Image.Resampling.NEAREST
    overlay = Image.composite(
        color_grid.resize(crop.size, resample), crop, alpha_grid.resize(crop.size, resample)
    )
    overlay.save(output)


def write_scores(path: Path, grid: Tensor, layers: list[ClassContributions]) -> None:
    _, columns = grid.shape
    per_layer = [layer.scores[0, 1:].cpu().tolist() for layer in layers]
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["patch_index", "row", "column", "class_layer_1", "class_layer_2", "sum"])
        for index, total in enumerate(grid.flatten().cpu().tolist()):
            row, column = divmod(index, columns)
            writer.writerow([index, row, column, *(scores[index] for scores in per_layer), total])


def _cpu_fields(record):
    return {field.name: getattr(record, field.name).detach().cpu() for field in fields(record)}


def write_trace(path: Path, inspection: Inspection, layers: list[ClassContributions], grid: Tensor):
    trace = {
        field.name: getattr(inspection, field.name).cpu()
        for field in fields(inspection) if isinstance(getattr(inspection, field.name), Tensor)
    }
    trace.update(
        architecture=inspection.architecture,
        target=inspection.target,
        patch_layers=[_cpu_fields(record) for record in inspection.patch_layers],
        class_layers=[_cpu_fields(record) for record in inspection.class_layers],
        contributions=[_cpu_fields(record) for record in layers],
        contribution_grid=grid.cpu(),
    )
    torch.save(trace, path)
