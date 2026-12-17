"""Run CaiT Bidirectional Evidence Tracing for one image."""

import argparse
import csv
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import timm
import torch
from timm.data import ImageNetInfo

from .bet import _sync, observe, trace_origins, validate_direction
from .bet_baselines import attention_rollout, compare_maps, gradient_times_input
from .bet_heatmap import write_signed_heatmap
from .model import CHECKPOINT_ID, load_model, prepare_image, resolve_device
from .outputs import write_overlay


def _rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage if sys.platform == "darwin" else usage * 1024


def _summary(scores):
    return {
        "min": scores.min().item(),
        "max": scores.max().item(),
        "sum": scores.sum().item(),
        "positive_patches": (scores > 0).sum().item(),
        "negative_patches": (scores < 0).sum().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--target", type=int, choices=range(1000), metavar="0–999")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--meeting-layer", type=int, choices=range(1, 25), default=12, metavar="1–24")
    parser.add_argument("--compare-layers", type=int, choices=range(1, 25), nargs="+", default=[], metavar="1–24")
    parser.add_argument("--chunk-size", type=int, default=8, help="Concurrent patch origins")
    parser.add_argument("--validate", action="store_true", help="Check native logits and two suffix step sizes")
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")

    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(device, args.checkpoint)
    image, display = prepare_image(args.image, model, device)
    cuts = tuple(sorted(set([args.meeting_layer, *args.compare_layers])))
    samples = []
    rss_before = _rss_bytes()

    def sample_memory():
        if device.type == "mps":
            samples.append((torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()))

    _sync(device)
    start = perf_counter()
    observed, pixel_gradient = observe(model, image, cuts, args.target, sample_memory)
    _sync(device)
    observed_end = perf_counter()
    background = model.pos_embed[0] + model.patch_embed.proj.bias
    results, errors = trace_origins(observed, background, args.chunk_size, sample_memory)
    _sync(device)
    traced_end = perf_counter()
    grad_input = gradient_times_input(image, pixel_gradient, model.patch_embed.patch_size).cpu().double()
    rollout, self_mass = attention_rollout(observed.patch_attention, observed.class_attention)
    torch.testing.assert_close(rollout.sum() + self_mass, torch.ones_like(self_mass), atol=3e-6, rtol=3e-6)
    rollout = rollout.cpu().double()
    sample_memory()
    _sync(device)
    end = perf_counter()

    primary = results[args.meeting_layer]
    memory = {"process_rss_high_water_before_attribution_bytes": rss_before,
              "process_rss_high_water_after_attribution_bytes": _rss_bytes()}
    if samples:
        memory.update(mps_tensor_bytes_max_sampled=max(item[0] for item in samples),
                      mps_driver_bytes_max_sampled=max(item[1] for item in samples),
                      mps_sample_count=len(samples))
    prediction = int(observed.logits.argmax().item())
    labels = ImageNetInfo()
    details = {}
    for layer, result in results.items():
        gross = (result.positive - result.negative).sum().item()
        details[layer] = {
            "patch_scores": _summary(result.scores),
            "largest_patch_index": int(result.scores.abs().argmax().item()),
            "component_absolute_mass": gross,
            "patch_absolute_mass": result.scores.abs().sum().item(),
            "cancellation_fraction": 1 - result.scores.abs().sum().item() / gross if gross else 0.0,
            "background_score": result.background_score,
            "state_dot_gradient": result.state_dot_gradient,
            "contraction_absolute_error": result.contraction_abs_error,
            "difference_from_global_pixel_scaling_derivative": result.scores.sum().item() - grad_input.sum().item(),
            "vs_gradient_times_input": compare_maps(result.scores, grad_input, signed=True),
            "vs_rollout": compare_maps(result.scores, rollout, signed=False),
        }
        if layer != args.meeting_layer:
            details[layer]["vs_primary_cut"] = compare_maps(result.scores, primary.scores, signed=True)

    report = {
        "input": str(args.image), "device": str(device), "checkpoint": CHECKPOINT_ID,
        "checkpoint_source": str(args.checkpoint) if args.checkpoint else "timm default",
        "versions": {"python": platform.python_version(), "timm": timm.__version__, "torch": str(torch.__version__)},
        "prediction": {"id": prediction, "label": labels.index_to_description(prediction)},
        "target": {"id": observed.target, "label": labels.index_to_description(observed.target),
                   "logit": observed.logits[0, observed.target].item()},
        "meeting_layer": args.meeting_layer, "meetings": details, "origin_chunk_size": args.chunk_size,
        "patch_count": primary.scores.numel(), "full_forwards_for_attribution": 1,
        "autograd_calls_for_attribution": 1,
        "seconds": {**observed.timings, "capture_and_prepare": observed_end - start,
                    "forward_provenance_and_fusion": traced_end - observed_end,
                    "baselines": end - traced_end, "total_attribution": end - start},
        "memory": memory,
        "max_reconstruction_abs_error_by_patch_block": errors,
        "gradient_times_input": _summary(grad_input),
        "rollout": {**_summary(rollout), "class_self_mass": self_mass.item()},
    }
    if args.validate:
        with torch.no_grad():
            native = model(image)
        torch.testing.assert_close(native, observed.logits, atol=2e-4, rtol=2e-4)
        if native.argmax().item() != prediction:
            raise RuntimeError("Recording changed the original predicted class.")
        report["verification"] = {
            "native_max_logit_error": (native - observed.logits).abs().max().item(),
            "native_forwards": 1,
            "suffix_only_forwards": 4,
            "suffix_finite_differences": validate_direction(model, observed, args.meeting_layer, primary),
        }

    args.output.mkdir(parents=True, exist_ok=True)
    display.save(args.output / "input_crop.png")
    grid = model.patch_embed.grid_size
    primary_grid = primary.scores.float().reshape(grid)
    write_overlay(display, primary_grid, args.output / "bet_overlay.png")
    write_signed_heatmap(primary_grid, args.output / "bet_heatmap.png")
    write_overlay(display, grad_input.float().reshape(grid), args.output / "gradient_times_input.png")
    write_overlay(display, rollout.float().reshape(grid), args.output / "attention_rollout.png")
    for layer, result in results.items():
        if layer != args.meeting_layer:
            write_overlay(display, result.scores.float().reshape(grid), args.output / f"bet_layer_{layer}.png")

    with (args.output / "bet_scores.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["patch_index", "row", "column", "bet", "bet_positive", "bet_negative",
                         "gradient_times_input", "attention_rollout",
                         *(f"bet_layer_{layer}" for layer in cuts if layer != args.meeting_layer)])
        for i in range(primary.scores.numel()):
            writer.writerow([i, *divmod(i, grid[1]), primary.scores[i].item(), primary.positive[i].item(),
                             primary.negative[i].item(), grad_input[i].item(), rollout[i].item(),
                             *(results[layer].scores[i].item() for layer in cuts if layer != args.meeting_layer)])

    encoded = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "bet_report.json").write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
