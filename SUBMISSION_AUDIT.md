# VITRACE submission audit

The audit kept the BET algorithm and README unchanged. The source archive is a curated local snapshot. The workspace has no Git metadata and nothing was pushed.

## Verified behavior

- Phase 1 capture preserves the predicted target. The saved trace contains 24 patch-attention blocks, two class-attention blocks, 196 image patches, six heads, and 288 embedding channels. The two class-attention layers address 197 keys including class self.
- Independently reconstructed attention updates from their recorded weights, values, output projections and LayerScale coefficients. Recomputed the signed class-patch scores from the scaled-update gradients. Confirmed that Phase 2 keeps the shared projection bias and class self-transfer outside the spatial grid.
- Compared all 476 native and adapted state-dict tensors. Non-positional tensors matched bit for bit, and the adapted positions exactly matched timm's bicubic 24 × 24 to 14 × 14 resample.
- Reviewed BET's channel-centering, frozen variance and GELU coefficients, value transport, residuals and separate affine-bias/position origin. Checked signed contraction and cancellation against the saved scores. These checks establish correctness for the stated affine surrogate at the observed input. They do not validate its frozen gates under input changes.
- The single-image CLI completed on both CPU and MPS for a non-square JPEG with EXIF orientation and spaces in its filename. The inverse-normalized model tensor matched the saved crop pixel for pixel. All 196 heatmap tiles and three pixels per tile in the overlay agreed with row-major CSV indices and the sign colors. The maximum CPU–MPS score difference for this image was 4.20 × 10⁻⁵. Overlays refer to the preprocessed center crop.
- Independently integrated the 168 recorded curves per device over their actual patch fractions. Checked endpoints, eight-trial random means, positive logit deltas and signed matched cohorts. The six-image result still has a mean layer-12 negative-rise statistic of −0.641 at 20 patches, and zero of six rises at 39 patches. The native/adapted comparison remains 4 of 6 top-1 agreements. CPU timings and memory measurements describe the recorded process, including the loaded runtime, and vary between runs.
- The CPU rerun reproduced every Phase 4 numerical table, raw curve and patch-score CSV exactly. The Phase 1–2 report and Phases 1–3 score CSVs also matched their previous CPU artifacts byte for byte. Corrected two last-decimal AUC display values in the development status. The underlying reports and the README were preserved.
- The first MPS rerun stalled after three images at batch size eight. An isolated retry with `--batch-size 4` completed all six in 74.3 seconds. Its attribution CSVs, meeting-layer metrics and native-resolution comparison matched the original MPS run exactly. The maximum AUC and signed logit-change differences were 5.85 × 10⁻⁸ and 1.91 × 10⁻⁶, respectively, with identical direction decisions.

## Commands and environment

Run from the source directory on a supported PyTorch platform. The measured environment was CPython 3.13.5 and macOS 27.0.1 on Apple Silicon. The pinned direct dependencies are PyTorch 2.15.0, torchvision 0.29.2, timm 1.0.32, Pillow 13.0.0, and NumPy 2.5.5. The historical environment also resolved huggingface-hub 2.7.0 and safetensors 0.8.0. Other platforms were outside the device audit.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -v

.venv/bin/python -m vitrace.bet_cli "/path/to/custom image.jpg" \
  --device cpu --output outputs/custom
```

Use `--device mps` on Apple Silicon with Metal access. Add `--checkpoint PATH` to use an offline copy of the original checkpoint. A fresh environment installed the pinned requirements, passed `pip check`, ran all 12 tests from the extracted archive and reproduced the CPU smoke-test score CSV. The default unauthenticated Hub download succeeded from an empty cache at revision `151e9c01f3377b496481c77d07e53a7ddeeaec28`. Its SHA-256 matched the historical checkpoint, `7ef9d96fcb3c82998ee753353f5424e5c5364754c6999980dfb073275c37ecf6`. The custom-image command writes `bet_overlay.png`, `bet_heatmap.png`, the model crop, patch scores and a JSON report. Custom run reports can contain paths supplied on the command line. Keep those local or inspect them before sharing. [Verified checkpoint revision](https://huggingface.co/timm/cait_xs24_384.fb_dist_in1k/tree/151e9c01f3377b496481c77d07e53a7ddeeaec28)

A checkout of the submission archive can run validation directly on the five included fixtures. This yields a fresh five-image experiment. The archived numerical files retain the original six-image results.

```sh
.venv/bin/python -m vitrace.validate_cli examples/validation/*.png examples/validation/rocket.jpg \
  --device cpu --output outputs/validation-five
```

For an exact rerun of the historical six-image protocol, obtain the original photo separately from its credited upstream source and place it at `examples/parrots.png`, subject to its terms. Verify its hash against [the fixture manifest](examples/validation/SOURCES.md), then run `python -m vitrace.validate_cli` with no image arguments.

## Licensing and archive scope

- The published CaiT checkpoint is tagged Apache-2.0 by timm, and Meta publishes DeiT under Apache-2.0. Installed wheel metadata identifies timm as Apache-2.0, torchvision as BSD, Pillow as MIT-CMU, and PyTorch and NumPy with compound expressions for their bundled components. The archive ships no dependency binaries or weights. [timm checkpoint catalog](https://huggingface.co/docs/timm/main/models/cait) · [Meta DeiT license](https://github.com/facebookresearch/deit/blob/main/LICENSE)
- The five bundled fixture photos and their attribution visualizations are credited in the [fixture manifest](examples/validation/SOURCES.md). Hugging Face lists its documentation image collection as [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The parrots photo's author and asset-specific terms remain unverified, so the archive omits the photo and all picture-based derivatives. The archive comparison montage shows the five bundled fixtures. The six-image numbers and score-only grids are retained. Existing local-document links to omitted media describe artifacts from the original experiments. [Hugging Face collection](https://huggingface.co/datasets/huggingface/documentation-images)
- The archive excludes environments, weights, the optional tensor dump, caches, temporary audits, private inputs, and custom-image reports. Included JSON, CSV, code, and documentation were scanned for local absolute paths and common secret patterns. The workspace keeps local experiment files.
- VITRACE source has no project-level license. Adding an open-source license or publicly redistributing additional third-party image assets remains a rights-holder decision.

The experiment remains evidence about these six images, one checkpoint, and one perturbation protocol. Negative evidence remains unreliable under the tested intervention. No labeled accuracy, broad robustness, or causal fidelity conclusion follows from these runs.
