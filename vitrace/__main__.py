"""Run Phases 1 and 2 for a single image with the CaiT XS24 checkpoint."""

import argparse
import json
from pathlib import Path
import platform

import timm
import torch
from timm.data import ImageNetInfo

from .contributions import class_contributions, contribution_grid, validate_reconstruction
from .inspection import inspect
from .model import CHECKPOINT_ID, load_model, prepare_image, resolve_device
from .outputs import write_overlay, write_scores, write_trace
from .validation import validate_directions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--target", type=int, help="ImageNet class index (default: predicted class)")
    parser.add_argument("--checkpoint", type=Path, help="Local copy of the published XS24 checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-trace", action="store_true", help="Save all captured tensors")
    parser.add_argument("--validate-directions", action="store_true", help="Run four extra forwards")
    args = parser.parse_args()
    if args.target is not None and not 0 <= args.target < 1000:
        parser.error("--target must be an ImageNet class index from 0 to 999")
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(device, args.checkpoint)
    image, display = prepare_image(args.image, model, device)
    inspection = inspect(model, image, args.target)
    layers = [class_contributions(layer) for layer in inspection.class_layers]
    grid = contribution_grid(inspection, layers)
    checks = validate_reconstruction(inspection, layers)
    if args.validate_directions:
        checks["finite_differences"] = validate_directions(model, image, inspection, layers)

    labels = ImageNetInfo()
    predicted = int(inspection.baseline_logits.argmax().item())
    patch = inspection.patch_layers[0]
    cls = inspection.class_layers[0]
    report = {
        "input": str(args.image),
        "checkpoint": CHECKPOINT_ID,
        "checkpoint_input_size": 384,
        "position_grid_resampled_from": [24, 24],
        "checkpoint_source": str(args.checkpoint) if args.checkpoint else "timm default",
        "device": str(device),
        "versions": {"python": platform.python_version(), "timm": timm.__version__, "torch": str(torch.__version__)},
        "architecture": inspection.architecture,
        "shapes": {
            "image": list(image.shape),
            "logits": list(inspection.logits.shape),
            "patch_embeddings": list(inspection.patch_embeddings.shape),
            "position_embeddings": list(model.pos_embed.shape),
            "processed_patches": list(inspection.processed_patches.shape),
            "patch_embedding_gradient": list(inspection.patch_embedding_gradient.shape),
            "processed_patch_gradient": list(inspection.processed_patch_gradient.shape),
            "patch_attention_per_layer": list(patch.attention.shape),
            "patch_values_per_layer": list(patch.values.shape),
            "patch_residual_gradient_per_layer": list(patch.residual_gradient.shape),
            "class_attention_per_layer": list(cls.attention.shape),
            "class_to_patch_attention_per_layer": list(cls.attention[..., 1:].shape),
            "class_values_per_layer": list(cls.values.shape),
            "class_residual_gradient_per_layer": list(cls.residual_gradient.shape),
            "layer_scale_attention_per_layer": list(cls.gamma_attention.shape),
            "layer_scale_mlp_per_layer": list(cls.gamma_mlp.shape),
            "output_projection_per_layer": list(cls.projection_weight.shape),
            "class_weighted_values_per_layer": list(layers[0].weighted_values.shape),
            "class_transfers_per_layer": list(layers[0].transfers.shape),
            "contribution_grid": list(grid.shape),
        },
        "prediction": {"id": predicted, "label": labels.index_to_description(predicted)},
        "target": {
            "id": inspection.target, "label": labels.index_to_description(inspection.target),
            "logit": inspection.logits[0, inspection.target].item(),
        },
        "prediction_check": {
            "instrumented_max_abs_logit_error": (inspection.logits - inspection.baseline_logits).abs().max().item(),
            "restored_max_abs_logit_error": (inspection.restored_logits - inspection.baseline_logits).abs().max().item(),
        },
        "numerical_checks": checks,
        "scores": {
            "min": grid.min().item(), "max": grid.max().item(),
            "positive_patches": int((grid > 0).sum().item()),
            "negative_patches": int((grid < 0).sum().item()),
            "sum": grid.sum().item(),
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    display.save(args.output / "input_crop.png")
    write_overlay(display, grid, args.output / "overlay.png")
    write_scores(args.output / "patch_scores.csv", grid, layers)
    if args.save_trace:
        write_trace(args.output / "trace.pt", inspection, layers, grid)
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "report.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
