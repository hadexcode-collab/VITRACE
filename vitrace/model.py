"""Load the published XS24 checkpoint at the requested 224-pixel input size."""

from pathlib import Path

import timm
import torch
from PIL import Image, ImageOps
from timm.data import create_transform, resolve_model_data_config
from timm.layers import resample_abs_pos_embed
from torchvision.transforms import Normalize

CHECKPOINT_ID = "cait_xs24_384.fb_dist_in1k"
IMAGE_SIZE = 224


def resolve_device(requested: str) -> torch.device:
    mps_available = torch.backends.mps.is_available()
    if requested == "auto":
        requested = "mps" if mps_available else "cpu"
    if requested == "mps" and not mps_available:
        raise RuntimeError("MPS is unavailable in this PyTorch runtime. Use --device cpu.")
    return torch.device(requested)


def load_model(device: torch.device, checkpoint: Path | None = None, *, image_size: int = IMAGE_SIZE):
    # An explicit local mirror passes through timm's standard checkpoint filter
    # and strict state-dict loading, just like the default Hub checkpoint.
    overlay = {"file": str(checkpoint)} if checkpoint is not None else None
    model = timm.create_model(
        CHECKPOINT_ID, pretrained=True,
        pretrained_cfg_overlay=overlay,
    )
    # Load strictly at the published resolution before resizing position vectors.
    if model.patch_embed.img_size != (image_size, image_size):
        source_grid = model.patch_embed.grid_size
        model.patch_embed.set_input_size(img_size=(image_size, image_size))
        model.pos_embed = torch.nn.Parameter(resample_abs_pos_embed(
            model.pos_embed.detach(), new_size=list(model.patch_embed.grid_size),
            old_size=list(source_grid), num_prefix_tokens=0,
        ))
    model.requires_grad_(False)
    return model.eval().to(device)


def prepare_image(path: Path, model, device: torch.device):
    config = resolve_model_data_config(model, args={"input_size": (3, *model.patch_embed.img_size)})
    transform = create_transform(**config, is_training=False)
    if not isinstance(transform.transforms[-1], Normalize):
        raise RuntimeError("Expected normalization at the end of the timm transform.")
    with Image.open(path) as source:
        # Run the geometry once so the display crop and the tensor have identical pixels.
        image = ImageOps.exif_transpose(source).convert("RGB")
        for stage in transform.transforms[:-1]:
            image = stage(image)
    display = Image.frombytes(
        "RGB", (image.shape[2], image.shape[1]),
        (image.permute(1, 2, 0) * 255).round().to(torch.uint8).numpy().tobytes(),
    )
    return transform.transforms[-1](image).unsqueeze(0).to(device), display
