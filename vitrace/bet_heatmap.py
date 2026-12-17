"""Render the signed patch grid and a numeric color scale."""

from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import Tensor
from torchvision.transforms.functional import to_pil_image


def _colors(scores: Tensor, maximum: float) -> Tensor:
    strength = (scores.abs() / maximum).clamp_max(1).sqrt() if maximum else scores.abs()
    neutral = torch.tensor([249.0, 247.0, 243.0])
    pole = torch.where(scores.unsqueeze(-1) >= 0,
                       torch.tensor([176.0, 30.0, 44.0]), torch.tensor([28.0, 81.0, 164.0]))
    return (neutral + strength.unsqueeze(-1) * (pole - neutral)).round().to(torch.uint8)


def write_signed_heatmap(grid: Tensor, path: Path) -> None:
    grid = grid.cpu()
    maximum = grid.abs().max().item()
    width, height = grid.shape[1] * 22, grid.shape[0] * 22
    image = Image.new("RGB", (width + 32, height + 76), "white")
    tiles = to_pil_image(_colors(grid, maximum).permute(2, 0, 1))
    image.paste(tiles.resize((width, height), Image.Resampling.NEAREST), (16, 16))

    bar_width = width - 32
    position = torch.linspace(-1, 1, bar_width)
    scale = maximum * position.sign() * position.square()
    colors = to_pil_image(_colors(scale[None, :], maximum).permute(2, 0, 1))
    image.paste(colors.resize((bar_width, 10), Image.Resampling.NEAREST), (32, height + 28))
    draw = ImageDraw.Draw(image)
    draw.text((32, height + 42), f"{-maximum:+.3g}" if maximum else "0", fill="black", anchor="lt")
    draw.text((image.width // 2, height + 42), "0", fill="black", anchor="mt")
    draw.text((image.width - 32, height + 42), f"{maximum:+.3g}" if maximum else "0",
              fill="black", anchor="rt")
    draw.text((image.width // 2, height + 58), "BET score · square-root color scale",
              fill="black", anchor="mt")
    image.save(path)
