"""Run the VITRACE Phase 4 comparison on five to ten local images."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import timm
import torch
from timm.data import ImageNetInfo

from .bet import _sync, observe, trace_origins
from .bet_baselines import attention_rollout, compare_maps, gradient_times_input
from .bet_cli import _rss_bytes
from .bet_heatmap import write_signed_heatmap
from .evaluation import CURVE_STEPS, DIRECTION_BUDGETS, PatchEvaluation, patch_order, random_control
from .evaluation_plots import write_curves, write_montage, write_signed_checks
from .model import CHECKPOINT_ID, load_model, prepare_image, resolve_device
from .outputs import write_overlay

DEFAULT_IMAGES = tuple(Path(path) for path in (
    "examples/parrots.png", "examples/validation/astronaut.png",
    "examples/validation/chelsea.png", "examples/validation/coffee.png",
    "examples/validation/rocket.jpg", "examples/validation/coins.png",
))
CUTS = (8, 12, 16)
SIGNED = ("bet_8", "bet_12", "bet_16", "gradient_input")


def summarize_methods(records: list[dict], curves: list[dict]) -> dict:
    output = {}
    for method in records[0]["methods"]:
        summaries = [record["methods"][method] for record in records]
        combined = {}
        for kind in ("deletion", "insertion"):
            metric = f"{kind}_auc"
            combined[f"mean_{metric}"] = fmean(row[metric] for row in summaries)
            combined[f"mean_{kind}_curve"] = [fmean(point.probability for point in group)
                for group in zip(*(row[method][kind] for row in curves), strict=True)]
            if method != "random":
                random_metric = [record["methods"]["random"][metric] for record in records]
                delta = [value[metric] - control for value, control in zip(summaries, random_metric, strict=True)]
                combined[f"{kind}_auc_paired_delta_vs_random"] = fmean(delta)
                combined[f"{kind}_auc_images_beating_random"] = sum(
                    value < 0 if kind == "deletion" else value > 0 for value in delta)
        if method in (*SIGNED, "random"):
            for direction in ("positive_drop", "negative_rise"):
                combined[direction] = {}
                for k in DIRECTION_BUDGETS:
                    pairs = [(row[direction][k], record["methods"]["random"][direction][k])
                             for row, record in zip(summaries, records, strict=True)
                             if all(record["methods"][signed][direction][k] is not None for signed in SIGNED)]
                    combined[direction][k] = {
                        "matched_images": len(pairs),
                        "mean": fmean(value for value, _ in pairs) if pairs else None,
                        "correct_direction_images": sum(value > 0 for value, _ in pairs),
                        "paired_delta_vs_random_mean": fmean(value - control for value, control in pairs)
                        if pairs else None,
                        "images_beating_random": sum(value > control for value, control in pairs),
                    }
        output[method] = combined
    return output


def comparison_record(logits_224, logits_384, target, labels) -> dict:
    top_224 = logits_224[0].topk(5).indices.tolist()
    top_384 = logits_384[0].topk(5).indices.tolist()
    return {
        "top1_224": {"id": top_224[0], "label": labels.index_to_description(top_224[0])},
        "top1_384": {"id": top_384[0], "label": labels.index_to_description(top_384[0])},
        "top1_agrees": top_224[0] == top_384[0],
        "top5_224": top_224, "top5_384": top_384,
        "top5_overlap": len(set(top_224) & set(top_384)),
        "target_rank_384": 1 + (logits_384[0] > logits_384[0, target]).sum().item(),
        "target_logit_224": logits_224[0, target].item(),
        "target_logit_384": logits_384[0, target].item(),
        "target_probability_224": logits_224.softmax(dim=1)[0, target].item(),
        "target_probability_384": logits_384.softmax(dim=1)[0, target].item(),
    }


def write_image_artifacts(folder, crop, native_crop, scores, grid):
    folder.mkdir(parents=True, exist_ok=True)
    crop.save(folder / "crop_224.png")
    native_crop.save(folder / "crop_384.png")
    for method, vector in scores.items():
        write_overlay(crop, vector.float().reshape(grid), folder / f"{method}.png")
    write_signed_heatmap(scores["bet_12"].float().reshape(grid), folder / "bet_12_heatmap.png")
    with (folder / "patch_scores.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["patch_index", "row", "column", *scores])
        for index, values in enumerate(zip(*(score.tolist() for score in scores.values()), strict=True)):
            writer.writerow([index, *divmod(index, grid[1]), *values])


def evaluate_image(path, model, native, device, args, labels, sample_memory):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    image, crop = prepare_image(path, model, device)
    native_image, native_crop = prepare_image(path, native, device)
    with torch.inference_mode():
        # The fixed target comes from the native forward of the adapted model.
        clean_logits = model(image)
        native_logits = native(native_image)
    target = int(clean_logits.argmax().item())

    _sync(device)
    started = perf_counter()
    observed, pixel_gradient = observe(model, image, CUTS, target, sample_memory)
    torch.testing.assert_close(observed.logits, clean_logits, atol=2e-4, rtol=2e-4)
    if observed.logits.argmax().item() != target:
        raise RuntimeError(f"Instrumented prediction changed on {path}.")
    background = model.pos_embed[0] + model.patch_embed.proj.bias
    bet, reconstruction = trace_origins(observed, background, 8, sample_memory)
    gxi = gradient_times_input(image, pixel_gradient, model.patch_embed.patch_size).cpu().double()
    rollout, self_mass = attention_rollout(observed.patch_attention, observed.class_attention)
    torch.testing.assert_close(rollout.sum() + self_mass, torch.ones_like(self_mass), atol=3e-6, rtol=3e-6)
    scores = {f"bet_{cut}": bet[cut].scores for cut in CUTS}
    scores.update(gradient_input=gxi, rollout=rollout.cpu().double())
    agreement = {f"{a}_vs_{b}": compare_maps(bet[a].scores, bet[b].scores, signed=True)
                 for a, b in itertools.combinations(CUTS, 2)}
    difference = (observed.logits - clean_logits).abs().max().item()
    capture_timing = observed.timings
    del observed, pixel_gradient, bet, rollout, self_mass
    _sync(device)
    attributed = perf_counter()

    validation = PatchEvaluation(model, image, target, clean_logits, args.batch_size)
    curves, methods = {}, {}
    for method, vector in scores.items():
        curves[method] = validation.experiment(patch_order(vector))
        if method in SIGNED:
            curves[method].update(validation.directional(vector, curves[method]["deletion"]))
        sample_memory()
    random_seed = (args.seed + int(digest[:12], 16)) % (2**63)
    curves["random"], random_trials = random_control(validation, args.random_repeats, random_seed)
    sample_memory()
    _sync(device)
    evaluated = perf_counter()
    for method, result in curves.items():
        methods[method] = {key: val for key, val in result.items() if key not in ("deletion", "insertion")}
    for kind in ("deletion", "insertion"):
        metric = f"{kind}_auc"
        methods["random"][f"{metric}_trial_sd"] = stdev(trial[metric] for trial in random_trials)
    folder = args.output / "images" / path.stem
    record = {
        "id": path.stem, "file": str(path), "sha256": digest, "target": target,
        "model_comparison": comparison_record(clean_logits, native_logits, target, labels),
        "empty": vars(validation.empty), "methods": methods, "meeting_layer_agreement": agreement,
        "max_prefix_reconstruction_error": max(reconstruction),
        "max_instrumented_logit_difference": difference,
        "timing_seconds": {"attribution": attributed - started, "perturbation": evaluated - attributed,
                           **capture_timing},
        "perturbed_images_evaluated": validation.images_evaluated,
        "random_seed": random_seed,
    }
    write_image_artifacts(folder, crop, native_crop, scores, model.patch_embed.grid_size)
    return record, curves, random_trials, validation.counts


def _write_curves(writer, image_id, method, repeat, results, counts, n):
    for curve in ("deletion", "insertion"):
        for k, value in zip(counts, results[curve], strict=True):
            writer.writerow([image_id, method, repeat, curve, k, k / n, value.logit, value.probability])


def _write_paired_csv(path, records):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "method", "deletion_auc", "insertion_auc",
                         *(f"{sign}_{k}" for sign in ("positive_drop", "negative_rise") for k in DIRECTION_BUDGETS)])
        for record in records:
            for method, details in record["methods"].items():
                writer.writerow([record["id"], method, details["deletion_auc"], details["insertion_auc"],
                                 *(details.get(sign, {}).get(k) for sign in ("positive_drop", "negative_rise")
                                   for k in DIRECTION_BUDGETS)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*", help="Defaults to the six bundled fixtures")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--checkpoint", type=Path, help="Optional local original 384-pixel checkpoint")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size for perturbations")
    parser.add_argument("--random-repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    images = args.images or DEFAULT_IMAGES
    if not 5 <= len(images) <= 10 or len({path.stem for path in images}) != len(images):
        parser.error("Supply 5–10 images with distinct filename stems.")
    if any(not path.is_file() for path in images):
        parser.error("All fixture files must exist.")
    if args.batch_size < 1 or args.random_repeats < 2:
        parser.error("Use a positive batch size and at least two random trials.")

    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    started = perf_counter()
    model = load_model(device, args.checkpoint)
    native = load_model(device, args.checkpoint, image_size=384)
    _sync(device)
    loaded = perf_counter()
    rss_after_load = _rss_bytes()
    memory_samples = []

    def sample_memory():
        if device.type == "mps":
            memory_samples.append((torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()))

    sample_memory()
    args.output.mkdir(parents=True, exist_ok=True)
    labels = ImageNetInfo()
    records, data = [], []
    n = model.patch_embed.num_patches
    with (args.output / "curves.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "method", "trial", "curve", "patches_changed",
                         "fraction_changed", "target_logit", "target_probability"])
        for path in images:
            record, result, trials, counts = evaluate_image(path, model, native, device, args, labels, sample_memory)
            records.append(record)
            data.append(result)
            for method, curves in result.items():
                _write_curves(writer, path.stem, method, "mean" if method == "random" else "", curves, counts, n)
            for replicate, trial in enumerate(trials):
                _write_curves(writer, path.stem, "random", replicate, trial, counts, n)
            file.flush()
            print(f"Evaluated {path.stem} on {device}", flush=True)
    processed = perf_counter()

    means = summarize_methods(records, data)
    comparisons = [record["model_comparison"] for record in records]
    cut_means = {pair: {metric: fmean(record["meeting_layer_agreement"][pair][metric] for record in records
                                    if record["meeting_layer_agreement"][pair][metric] is not None)
                        if any(record["meeting_layer_agreement"][pair][metric] is not None for record in records)
                        else None for metric in ("signed_spearman", "magnitude_spearman", "sign_agreement",
                                                  "largest_magnitude_overlap")}
                 for pair in records[0]["meeting_layer_agreement"]}
    write_curves(args.output / "deletion_insertion.png", [k / n for k in counts], means, len(records))
    write_signed_checks(args.output / "signed_removal.png", means, n)
    write_montage(args.output / "overlay_comparison.png", [record["id"] for record in records])
    _write_paired_csv(args.output / "image_metrics.csv", records)

    memory = {"rss_high_water_after_model_load_bytes": rss_after_load,
              "rss_high_water_after_image_evaluation_bytes": _rss_bytes()}
    if memory_samples:
        memory.update(mps_tensor_bytes_max_sampled=max(sample[0] for sample in memory_samples),
                      mps_driver_bytes_max_sampled=max(sample[1] for sample in memory_samples),
                      mps_samples=len(memory_samples))
    report = {
        "device": str(device), "checkpoint": CHECKPOINT_ID,
        "versions": {"timm": timm.__version__, "torch": str(torch.__version__)},
        "protocol": {
            "target": "clean adapted-model top-1, fixed for every perturbation and both resolutions",
            "baseline": "zero after normalization (ImageNet RGB mean)",
            "curve_rank": "descending score; signed scores prioritize positive support",
            "curve_auc": "trapezoidal target softmax probability over k / 196",
            "curve_steps": CURVE_STEPS, "patch_counts": counts, "signed_budgets": DIRECTION_BUDGETS,
            "random_repeats": args.random_repeats, "base_seed": args.seed, "batch_size": args.batch_size,
            "meeting_layers": CUTS, "adapted_grid": model.patch_embed.grid_size,
            "native_grid": native.patch_embed.grid_size,
        },
        "images": records, "aggregate_methods": means, "meeting_layers": cut_means,
        "resolution_comparison": {
            "image_count": len(images), "top1_agreements": sum(item["top1_agrees"] for item in comparisons),
            "mean_top5_overlap": fmean(item["top5_overlap"] for item in comparisons),
            "mean_absolute_target_logit_difference": fmean(abs(item["target_logit_384"] - item["target_logit_224"])
                                                            for item in comparisons),
        },
        "timing_seconds": {
            "checkpoint_load": loaded - started, "image_evaluation_and_image_outputs": processed - loaded,
            "total_before_json_write": perf_counter() - started,
            "mean_attribution": fmean(record["timing_seconds"]["attribution"] for record in records),
            "mean_perturbation": fmean(record["timing_seconds"]["perturbation"] for record in records),
        },
        "memory": memory,
        "perturbed_images_evaluated": sum(record["perturbed_images_evaluated"] for record in records),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
