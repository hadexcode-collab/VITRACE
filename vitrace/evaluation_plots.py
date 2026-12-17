"""Static validation figures drawn with the existing Pillow dependency."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .evaluation import DIRECTION_BUDGETS

METHODS = {
    "bet_12": ("BET · layer 12", "#ad2638"),
    "gradient_input": ("Gradient x input", "#2455a5"),
    "rollout": ("Attention rollout", "#166d57"),
    "random": ("Random", "#5c6676"),
    "bet_8": ("BET · layer 8", "#8a526e"),
    "bet_16": ("BET · layer 16", "#b36b16"),
}
PRIMARY = ("bet_12", "gradient_input", "rollout", "random")


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _canvas(width: int, height: int, title: str, description: str):
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((26, 19), title, fill="#192536", font=_font(23))
    draw.text((26, 54), description, fill="#465468", font=_font(14))
    return image, draw


def _plot(draw, x, y, title, x_values, series, bounds, y_ticks, *, fractions: bool):
    width, height = 365, 220
    lower, upper = bounds
    x_limit = 1 if fractions else x_values[-1]

    def at(fraction, value):
        return x + fraction / x_limit * width, y + (upper - value) / (upper - lower) * height

    draw.text((x, y - 29), title, fill="#192536", font=_font(17))
    for value in y_ticks:
        _, position = at(0, value)
        draw.line((x, position, x + width, position), fill="#bac4d0" if value == 0 else "#e1e6ed")
        draw.text((x - 8, position), f"{value:.2f}" if fractions else f"{value:g}",
                  font=_font(12), fill="#465468", anchor="rm")
    draw.line((x, y, x, y + height), fill="#8794a4")
    draw.line((x, y + height, x + width, y + height), fill="#8794a4")
    ticks = (0, .25, .5, .75, 1) if fractions else tuple(x_values)
    for value in ticks:
        position, _ = at(value, lower)
        draw.text((position, y + height + 7), f"{value:.0%}", fill="#465468",
                  font=_font(12), anchor="mt")
    for key, values in series.items():
        points = [at(frac, value) for frac, value in zip(x_values, values, strict=True) if value is not None]
        if len(points) > 1:
            draw.line(points, fill=METHODS[key][1], width=3 if key != "random" else 2)
        if not fractions:
            for px, py in points:
                draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=METHODS[key][1])


def _legend(draw, keys):
    for i, key in enumerate(keys):
        label, color = METHODS[key]
        left = 66 + (i % 3) * 296
        y = 401 + (i // 3) * 26
        draw.line((left, y + 7, left + 23, y + 7), fill=color, width=3)
        draw.text((left + 31, y), label, font=_font(14), fill="#192536")


def write_curves(output: Path, fraction, means, image_count: int):
    image, draw = _canvas(940, 460, "Matched deletion and insertion curves",
                          f"Mean fixed-target probability across {image_count} images")
    for i, mode in enumerate(("deletion", "insertion")):
        series = {key: means[key][f"mean_{mode}_curve"] for key in METHODS}
        _plot(draw, 70 + 455 * i, 129, mode.capitalize(), fraction, series,
              (0, 1), (0, .25, .5, .75, 1), fractions=True)
    draw.text((470, 378), "Fraction of patches changed", font=_font(13), fill="#465468", anchor="mt")
    _legend(draw, METHODS)
    image.save(output)


def write_signed_checks(output: Path, means, n_patches):
    from math import ceil, floor

    keys = ("bet_12", "gradient_input", "random", "bet_8", "bet_16")
    image, draw = _canvas(940, 460, "Signed patch removal",
                          "Mean fixed-target logit change in the expected direction · above zero supports the sign")
    fractions = [k / n_patches for k in DIRECTION_BUDGETS]
    for i, (metric, label) in enumerate((("positive_drop", "Positive patches · logit drop"),
                                         ("negative_rise", "Negative patches · logit rise"))):
        series = {key: [means[key][metric][k]["mean"] for k in DIRECTION_BUDGETS] for key in keys}
        values = [value for curve in series.values() for value in curve if value is not None]
        low, high = floor(min([0, *values])), ceil(max([1, *values]))
        ticks = list(range(low, high + 1)) if high - low <= 8 else sorted({
            0, *(low + (high - low) * i / 4 for i in range(5)),
        })
        _plot(draw, 70 + i * 455, 129, label, fractions, series, (low, high), ticks, fractions=False)
    draw.text((470, 378), "Fraction of patches removed", font=_font(13), fill="#465468", anchor="mt")
    _legend(draw, keys)
    image.save(output)


def write_montage(output: Path, image_ids: list[str]):
    labels = ("Input", "BET · layer 12", "Gradient x input", "Attention rollout")
    filenames = ("crop_224.png", "bet_12.png", "gradient_input.png", "rollout.png")
    tile, step = 150, 174
    image, draw = _canvas(788, 103 + step * len(image_ids), "Attribution overlays",
                          "Red shows positive scores or rollout weight. Blue shows negative scores.")
    for col, label in enumerate(labels):
        draw.text((101 + step * col, 81), label, font=_font(13), fill="#192536")
    for row, name in enumerate(image_ids):
        y = 104 + step * row
        draw.text((12, y + 8), name, font=_font(13), fill="#465468")
        for col, filename in enumerate(filenames):
            with Image.open(output.parent / "images" / name / filename) as source:
                image.paste(source.resize((tile, tile), Image.Resampling.LANCZOS), (101 + col * step, y))
    image.save(output)
