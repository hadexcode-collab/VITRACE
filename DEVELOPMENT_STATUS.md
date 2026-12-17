# VITRACE development status

Phases 1–4 are implemented with the pretrained CaiT XS24 checkpoint. The original Phase 1–2 CLI and Phase 3 BET CLI remain available.

## Run locally

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m vitrace examples/parrots.png --device cpu --output outputs/cpu \
  --save-trace --validate-directions
.venv/bin/python -m vitrace examples/parrots.png --device mps --output outputs/mps \
  --validate-directions
```

The default device is `auto`, which selects MPS when PyTorch can access it and otherwise uses CPU. The default target is the predicted class. Pass `--target INDEX` to analyze a specific ImageNet class index from 0 through 999. Use `--checkpoint PATH` with a local copy of the published checkpoint to run offline. The recorded runs used this offline path. The default checkpoint download requires network access.

Verified with Python 3.13.5, timm 1.0.32, PyTorch 2.15.0 and torchvision 0.29.2 on Apple Silicon. MPS was unavailable in the sandbox and passed outside it with Metal access and no CPU fallback configured.

## Checkpoint and fixture

timm 1.0.32 registers `cait_xs24_384` for XS24. The requested `cait_xs24_224` has no registered pretrained entry in that release. VITRACE strictly loads `cait_xs24_384.fb_dist_in1k` at its published resolution, then uses timm's antialiased bicubic resampler on the learned patch positional embeddings (24 × 24 to 14 × 14, zero prefix tokens). The patch size, transformer weights, and classifier weights carry over from the published checkpoint. The 224-pixel adaptation has no measured accuracy on a validation set. [timm CaiT catalog](https://huggingface.co/docs/timm/v1.0.32/en/models/cait) · [Meta CaiT checkpoints](https://github.com/facebookresearch/deit/blob/main/README_cait.md) · [Published weights](https://huggingface.co/timm/cait_xs24_384.fb_dist_in1k/resolve/main/model.safetensors)

The demo uses a public documentation photo. The model sees a timm-configured bicubic resize and center crop followed by ImageNet normalization. The saved crop and overlay use the same geometry as the model input. [Hugging Face example image](https://huggingface.co/datasets/huggingface/documentation-images/blob/main/hub/parrots.png)

The checkpoint SHA-256 for these runs is `7ef9d96fcb3c82998ee753353f5424e5c5364754c6999980dfb073275c37ecf6`. The input SHA-256 is `d14e9adf584087f478dc9231c64caf6631d363dfd2188b10a4bd1c0a4020d082`.

## Phase 1 — Measured architecture and capture

There are 26,560,648 parameters after positional resizing, 196 patches of 16 × 16 pixels, a 288-dimensional embedding, and six heads of width 48. A native inference forward establishes the baseline. Forward hooks read the operands actually used by timm, and autograd differentiates the chosen logit. A third native forward checks the model after the hooks and original class-attention fused flags are restored.

| Tensor | Observed shape |
| --- | --- |
| Input and logits | `[1, 3, 224, 224]`, `[1, 1000]` |
| Initial patch embeddings, learned positions, processed patch embeddings | `[1, 196, 288]` each |
| Logit gradients at initial and processed patch embeddings | `[1, 196, 288]` each |
| Effective talking-head attention, each of 24 blocks | `[1, 6, 196, 196]` |
| Talking-head values and scaled attention update/gradient | `[1, 6, 196, 48]`, `[1, 196, 288]` |
| Attention to all keys and attention to patch keys, each of two class blocks | `[1, 6, 1, 197]`, `[1, 6, 1, 196]` |
| Class-attention values and scaled attention update/gradient | `[1, 6, 197, 48]`, `[1, 1, 288]` |
| Attention and MLP LayerScale coefficients, each of 26 blocks | `[288]` each |
| Attention output projection weight and bias | `[288, 288]`, `[288]` |
| Weighted class-attention values and projected transfers, each of two blocks | `[1, 6, 197, 48]`, `[1, 197, 288]` |

Talking-head attention uses a learned head mix after softmax. Its effective coefficients can be signed and need not sum to one along the key axis. Class attention uses one class query and softmax over the class and patch keys.

## Phase 2 — Signed contribution estimates

For class layer `l`, head `h`, and source key `j`, let `a[l,h,j]` be the effective attention weight and `v[l,h,j]` the value vector. Let `W[l]` and `b[l]` be the attention output projection, `γ[l]` its LayerScale vector, `u[l]` the scaled attention update added to the class residual stream, and `z[t]` the target logit. The implementation uses

```text
weighted[l,h,j] = a[l,h,j] v[l,h,j]
T[l,j]          = γ[l] ⊙ (W[l] concat_h(weighted[l,h,j]))
u[l]            = Σ_j T[l,j] + γ[l] ⊙ b[l]
g[l]            = ∂z[t] / ∂u[l]
s[l,j]          = ⟨g[l], T[l,j]⟩
score[j]        = s[1,j] + s[2,j],  j = 1,…,196
```

The class self-transfer at key zero and the shared output bias both enter the reconstruction check and have separate scalar entries in the report. The overlay uses red for positive scores and blue for negative scores. Opacity is proportional to absolute score with a shared per-image maximum across both signs. Each tile covers one patch in the 224-pixel crop.

## Executed checks and outputs

Both devices predicted ImageNet class 88, **macaw**, and the captured target logit was approximately 9.96032. The aggregate grid contained 77 positive and 119 negative scores on each device. The CPU range was −0.04764 to +0.00941. The maximum CPU–MPS absolute difference across the 196 summed patch scores was 7.66 × 10⁻⁷.

| Check | CPU | MPS |
| --- | ---: | ---: |
| Instrumented vs. native maximum absolute difference across 1,000 logits | 2.21 × 10⁻⁶ | 8.64 × 10⁻⁷ |
| Restored vs. native maximum absolute logit difference | 0 | 0 |
| Maximum update reconstruction error across 24 talking-head blocks | 0 | 0 |
| Class update reconstruction error, layers 1 / 2 | 7.08 × 10⁻⁸ / 1.79 × 10⁻⁷ | 1.19 × 10⁻⁷ / 1.27 × 10⁻⁷ |
| Score reconstruction error, layers 1 / 2 | 1.19 × 10⁻⁷ / 0 | 2.38 × 10⁻⁷ / 1.19 × 10⁻⁷ |
| Central finite-difference absolute error, layers 1 / 2 | 1.42 × 10⁻⁷ / 1.09 × 10⁻⁵ | 9.85 × 10⁻⁶ / 1.76 × 10⁻⁵ |

Four unit tests passed. They cover hand-computed multi-head weighted values and scores with signed LayerScale, both-layer aggregation and class-slot indexing, the directional derivative on an analytic nonlinear function, and positive, negative, and zero overlay colors. The pretrained finite-difference check perturbs one scaled internal attention update at a time along the strongest patch direction in that layer (patch indices 21 and 166, step ±0.05). The input pixels stay fixed. Both PNGs, both score CSVs, and the CPU tensor archive were reopened and checked.

A separate CPU run with `--target 89` computed contributions for sulphur-crested cockatoo, with target logit 2.42701 and the original macaw prediction retained.

- CPU outputs include the `outputs/cpu/overlay.png`, `outputs/cpu/input_crop.png`, [196 patch scores](outputs/cpu/patch_scores.csv), [run report](outputs/cpu/report.json), and `outputs/cpu/trace.pt`.
- MPS outputs include the `outputs/mps/overlay.png`, `outputs/mps/input_crop.png`, [196 patch scores](outputs/mps/patch_scores.csv), and [run report](outputs/mps/report.json).

The optional full trace is about 47 MiB and contains plain dictionaries and CPU tensors that can be loaded with `torch.load(path, weights_only=True)`.

## Limits and unresolved work

The estimates are local directional derivatives at the observed input. They attribute the value transfers into the class residual streams, with attention weights held at their observed values. Downstream operations influence each gradient, while query/key changes, earlier patch-token mixing, and interactions under larger perturbations are outside the spatial accounting. The summed score can therefore differ from the logit. Each tile is the spatial index of a processed patch token that already incorporates context from other positions. This run establishes numerical correctness for one image and target. Map fidelity across images and classes and validation accuracy at the adapted resolution remain unmeasured.

## Phase 3 — Bidirectional Evidence Tracing derivation

Let `I` denote the normalized image, `x^0` the patch residual stream with positions, and `x^m` the output of patch block `m`, with one-based numbering. Use `m = 12` for the main map. The signed tensor `P^l_o[j,c]` records how much source `o` contributes to receiving token `j` and channel `c` after block `l`. The nonoverlapping patch embedding initializes each image origin with `P^0_o[j] = 1[j=o] W_E I_j`. The non-image origin starts at `b_E + p_j` and receives all subsequent affine biases.

Freeze each attention matrix at CaiT's observed signed post-mix weights `A_h`. Freeze each LayerNorm standard deviation and GELU gate at the inspected activation. Each origin still has its own channel mean subtracted. For a source tensor `U`, `C(U)` is channel centering, `D_x = diag(w / sqrt(mean(C(x)^2) + ε))` uses the observed LayerNorm input `x`, and `δ_*` equals one for the non-image origin and zero for image origins.

```text
N_o(U; x) = D_x C(U) + δ_* b_norm

V_o,h   = W_V,h N1_o(P_o; x)      + δ_* b_V,h
Y_o     = P_o + γ_attn ⊙ (W_O concat_h(A_h V_o,h) + δ_* b_O)

H_o     = W_1 N2_o(Y_o; y)        + δ_* b_1
P'_o    = Y_o + γ_mlp ⊙ (W_2 [Φ(h) ⊙ H_o] + δ_* b_2)
```

Here `y` is the observed post-attention residual and `h` is the observed MLP preactivation. Exact GELU satisfies `GELU(h) = h Φ(h)`, with `Φ(h) = erfc(−h/√2)/2`. Evaluating this multiplier directly avoids division around zero. Attention weights and latent vectors retain their signs. Summing the affine source rules reconstructs the observed hidden states in exact arithmetic by linearity and explicit bias accounting. Reconstruction measures agreement at the observed input. It supplies no bound on attribution error.

The true suffix starts at `x^m` and includes the remaining patch blocks, both class-attention blocks, final normalization, and classifier. Autograd differentiates the requested pre-softmax logit once. The first-order Taylor expansion along a transported origin gives

```text
G_m           = ∂z_target / ∂x^m
s_o           = ⟨G_m, P^m_o⟩
s_o^+         = Σ_{j,c} max(0,  G_m[j,c] P^m_o[j,c])
s_o^-         = Σ_{j,c} min(0,  G_m[j,c] P^m_o[j,c])
s_o           = s_o^+ + s_o^-
```

The contraction pairs each forward origin with the same true suffix sensitivity once. Residual and branch vectors are joined within each block before any scoring. Each origin retains its identity through the prefix. Positive and negative products quantify cancellation across receiving tokens and channels at the cut. Paths that have already merged into the same origin, token, and channel retain their signed net vector. The non-image origin has a separate scalar score and no grid tile. Adding that scalar to the patch sum approximates `dot(G_m, x^m)`, the suffix derivative for a uniform scaling of the meeting state.

The prefix is an observed-state affine surrogate. It holds attention routing and variance gates fixed and allocates GELU by its observed zero-anchored multiplier instead of its derivative. Query/key routing changes, variance derivatives, and GELU gate derivatives in the prefix are omitted by design. The suffix uses the model's actual derivatives, including these effects in the later patch blocks. Changing the meeting cut changes which blocks use each rule, so equality between cuts is generally unwarranted. The scheme is origin-preserving under its chosen affine allocation, which is one of many possible decompositions of the observed activations.

Gradient × input contracts the true normalized-pixel gradient with the normalized image and sums over each 16 × 16 patch. Rollout uses the conventional head average, residual identity, and row-normalized product. CaiT uses the patch softmax probabilities before the signed post-softmax head mix for this comparator. Its rollout product starts with `R = I` and applies `R ← (I + mean_heads(A_softmax)) R / 2` for every patch block. Patch rows stay fixed in the class blocks. With zero initial patch-origin mass in the class row, each class block updates that row as `r ← ((1 + mean_heads(a_cls)) r + mean_heads(a_patch) R) / 2`. Compare unsigned, target-independent rollout against BET magnitudes. [Abnar and Zuidema, Quantifying Attention Flow in Transformers](https://aclanthology.org/2020.acl-main.385/)

### Run Phase 3

```sh
.venv/bin/python -m vitrace.bet_cli examples/parrots.png --device cpu \
  --checkpoint .venv/cait_xs24_384.safetensors --output outputs/bet_cpu \
  --compare-layers 8 16 --validate
.venv/bin/python -m vitrace.bet_cli examples/parrots.png --device mps \
  --checkpoint .venv/cait_xs24_384.safetensors --output outputs/bet_mps \
  --compare-layers 8 16 --validate
```

The default run meets at block 12. The input, model weights, and device options follow the Phase 1–2 CLI. Omitting `--checkpoint` lets timm fetch its default checkpoint. The reported sweep obtains all cut gradients plus the baseline input gradient in one autograd call from one instrumented network forward. BET uses only the requested cut gradients. The gradient × input comparator causes that shared backward call to traverse the prefix too. Forward provenance uses fixed operators in eight-origin chunks, visits each requested block once per chunk, and retains no full origin-by-token-by-channel bank. The optional validation runs one additional native full forward and four suffix-only forwards on small hidden-state offsets. These passes are outside the attribution timing and do not modify image pixels.

### Verified Phase 3 results

The checkpoint and demo photo match the Phase 1–2 runs. Both devices predicted macaw with target logit approximately 9.96032. At layer 12, BET produced 105 positive and 91 negative scores. The CPU range was −0.08613 to +0.25006, with strongest magnitude at zero-based patch 34 (row 2, column 6). The image-origin sum was +0.26574 and the separate position/bias score was −0.27882. The measured suffix scaling derivative at the cut was −0.01308. About 94.76% of the sum of absolute channel-level contractions cancelled when reducing to one signed score per image patch.

| Comparison on CPU | Signed Spearman | Magnitude Spearman | Sign agreement | Top-20 magnitude overlap |
| --- | ---: | ---: | ---: | ---: |
| Layer 12 vs. normalized-pixel gradient × input | 0.666 | 0.523 | 74.5% | 9 |
| Layer 12 vs. CaiT rollout | — | 0.026 | — | 4 |
| Layer 12 vs. layer 8 | 0.738 | 0.734 | 81.1% | 13 |
| Layer 12 vs. layer 16 | 0.679 | 0.496 | 76.5% | 13 |

The strongest patch was 34 at all three cuts. Sign and rank changes demonstrate layer sensitivity. The true normalized-pixel scaling derivative was +0.47356, and the image-only layer-12 BET sum was smaller by 0.20782. This gap measures the discrepancy for one shared scaling direction between the frozen prefix surrogate and the end-to-end gradient. Agreement with a baseline does not measure attribution fidelity.

| Measured on the three-cut run | CPU | Apple Silicon MPS |
| --- | ---: | ---: |
| One forward, seconds | 0.046 | 0.761 |
| One backward, seconds | 0.032 | 0.438 |
| Forward provenance and fusion, seconds | 1.294 | 1.442 |
| Total attribution including both baselines, seconds | 1.386 | 2.762 |
| Process RSS high-water mark, MiB | 552.0 | 610.3 |
| Sampled MPS tensor / Metal driver allocation, MiB | — | 260.1 / 331.9 |
| Max state reconstruction error through block 16 | 1.76 × 10⁻⁵ | 7.15 × 10⁻⁶ |
| Layer-12 contraction identity absolute error | 4.01 × 10⁻⁷ | 4.51 × 10⁻⁷ |
| Layer-12 suffix finite-difference error, ε = 0.005 | 3.74 × 10⁻⁴ | 5.67 × 10⁻⁴ |
| Layer-12 suffix finite-difference error, ε = 0.0025 | 1.83 × 10⁻⁴ | 1.86 × 10⁻⁴ |
| Instrumented vs. native maximum logit error | 2.21 × 10⁻⁶ | 8.64 × 10⁻⁷ |

These are single-run wall times with device synchronization and may include warm-up. Attribution time excludes loading, image preprocessing, optional verification, and output writes. RSS is a process high-water mark through attribution and includes the interpreter and model load. MPS figures are sample maxima taken at pass and chunk boundaries, so they can miss earlier allocator peaks. CPU and MPS layer-12 output scores differed by at most 1.11 × 10⁻⁵. Peak MPS and CPU timings in this run are descriptive and do not establish general device ordering.

All eight unit tests passed, including four Phase 3 cases covering native block reconstruction, origin chunk invariance, signed contraction and cancellation, and both comparator calculations. The three-cut CSVs and all PNGs were reopened and checked. A CPU run at layer 12 alone with chunk size 11 reproduced the same scores as the three-cut run with chunk size eight. The legacy Phase 1–2 CPU CLI reproduced its previous report, score CSV, and overlay byte for byte.

The standalone grid uses a symmetric signed square-root color scale for readability. The image overlay uses the same signs and a linear score-to-opacity scale.

- CPU [signed heatmap](outputs/bet_cpu/bet_heatmap.png), `outputs/bet_cpu/bet_overlay.png`, `outputs/bet_cpu/bet_layer_8.png`, `outputs/bet_cpu/bet_layer_16.png`, `outputs/bet_cpu/gradient_times_input.png`, `outputs/bet_cpu/attention_rollout.png`, [196 scores](outputs/bet_cpu/bet_scores.csv), and [measurement report](outputs/bet_cpu/bet_report.json).
- MPS [signed heatmap](outputs/bet_mps/bet_heatmap.png), `outputs/bet_mps/bet_overlay.png`, [196 scores](outputs/bet_mps/bet_scores.csv), and [measurement report](outputs/bet_mps/bet_report.json).

### Open Phase 3 questions

A reconstruction check uses the already observed activation and cannot establish faithfulness to pixel interventions. The suffix finite-difference check validates one internally transported direction only. Strong cancellation makes small signed outputs sensitive to numerical and modeling choices. The primary cut follows the requested layer 12 and has not been optimized or validated across images. This single-image result does not measure general fidelity, robust meeting-layer selection, or accuracy of the adapted 224-pixel checkpoint.

## Phase 4 — Validation and final submission

`python -m vitrace.validate_cli` evaluates the existing BET method at layers 8, 12, and 16. It uses the clean adapted-model top-1 class for every attribution, perturbation, and cross-resolution target score. The fixture set combines six subjects from public example collections. The report includes input hashes, and the [source manifest](examples/validation/SOURCES.md) credits the images. The 384-pixel run uses its native 24 × 24 position grid and timm preprocessing. A direct state-dict check verified that the compared models share all non-positional weights bit for bit and that the adapted positions equal the specified timm resample.

The paired interventions replace selected input patches with normalized zero (the ImageNet RGB channel mean), or restore those same patches to the same fill. Both curves reuse the clean and full-fill endpoints. The 20-step schedule changes `round(i × 196 / 20)` patches at step `i`. The 10-, 20-, and 39-patch budgets correspond to 5.10%, 10.20%, and 19.90% of the input. For each ordered curve, with `p_i` the fixed-target softmax probability, the AUC is

```text
AUC = Σ_i (k[i+1] - k[i]) / 196 × (p[i+1] + p[i]) / 2
```

Signed rankings are descending for the full curves. The signed tests use strictly positive top scores for `z_clean − z_deleted` and strictly negative bottom scores for `z_deleted − z_clean`. Reported means compare the same eligible images for all signed methods at each budget. Rollout contributes to the full curves and stays unsigned. The random control takes the mean over eight reproducible per-image permutations and records every trial curve. The same random masks provide a reference for both signed change directions. [Deletion/insertion metric source](https://petsi.uk/publications/rise)

```sh
.venv/bin/python -m vitrace.validate_cli --device cpu \
  --checkpoint .venv/cait_xs24_384.safetensors --output outputs/validation_cpu
.venv/bin/python -m vitrace.validate_cli --device mps \
  --checkpoint .venv/cait_xs24_384.safetensors --output outputs/validation_mps
.venv/bin/python -m unittest discover -s tests -v
```

### Executed results

The six-image run completed on both CPU and MPS, each with 3,042 perturbed-image evaluations. All four attribution families were evaluated on the same targets and budgets. The AUC means below are CPU values. MPS values agree to four decimal places.

| Method | Deletion AUC ↓ | Insertion AUC ↑ | Images below random deletion AUC | Images above random insertion AUC |
| --- | ---: | ---: | ---: | ---: |
| BET layer 8 | 0.24284 | 0.40400 | 6/6 | 2/6 |
| BET layer 12 | 0.29720 | 0.40246 | 5/6 | 2/6 |
| BET layer 16 | 0.26354 | 0.42124 | 6/6 | 3/6 |
| Gradient × input | 0.31514 | 0.41077 | 5/6 | 3/6 |
| Attention rollout | 0.41820 | 0.29669 | 4/6 | 1/6 |
| Random | 0.39627 | 0.38800 | — | — |

Both devices produced the same sign success counts. All signed methods had enough strictly positive and negative patches to use all six images at each budget.

| Layer-12 removal budget | Positive logit drop mean | Images with a drop | Negative logit rise mean | Images with a rise |
| --- | ---: | ---: | ---: | ---: |
| 10 patches (5.10%) | +0.379 | 4/6 | −0.517 | 3/6 |
| 20 patches (10.20%) | +1.932 | 6/6 | −0.641 | 3/6 |
| 39 patches (19.90%) | +2.140 | 5/6 | −1.329 | 0/6 |

At 20 patches, gradient × input had a mean positive drop of 0.989 and a mean negative-rise statistic of −0.731. The corresponding random means were 0.353 and −0.353. The astronaut contributed a logit drop of 7.147 to the BET positive mean, while the cat and coffee drops were 0.014 and 0.062. The negative test failed most strongly on the rocket under this protocol, where removing the 20 bottom-scoring BET patches decreased its target logit by 3.961. These outcomes support positive evidence in this experiment more consistently than negative evidence. The lower mean BET deletion AUC at layer 12 did not carry over to insertion against gradient × input.

| Meeting-layer pair | Mean signed Spearman | Mean magnitude Spearman | Mean sign agreement | Mean top-20 overlap |
| --- | ---: | ---: | ---: | ---: |
| 8 and 12 | 0.794 | 0.687 | 82.7% | 14.0 |
| 12 and 16 | 0.687 | 0.528 | 77.3% | 12.0 |
| 8 and 16 | 0.594 | 0.452 | 73.6% | 10.2 |

The native and adapted models agreed on four of six top-1 predictions, with an average top-5 overlap of 3.50 and a mean absolute change of 1.811 in the 224-selected logit. At native resolution, the adapted model's rocket target (mosque) ranked ninth and the native top class was missile. The adapted model's coins target (shower curtain) ranked 41st while the native top class was screw. This comparison measures prediction agreement under two input geometries with the same weights. The fixtures were not selected as labeled accuracy examples.

| Measured | CPU | MPS |
| --- | ---: | ---: |
| Total wall time through figure generation | 220.9 s | 79.9 s |
| Mean per-image attribution including all three cuts and comparators | 1.90 s | 1.57 s |
| Mean per-image perturbation evaluation | 34.47 s | 11.07 s |
| Process RSS high-water mark | 736.2 MiB | 661.6 MiB |
| Sampled GPU tensor / driver memory | — | 364.6 / 484.1 MiB |

The runs partially overlapped, so the times do not establish a controlled device speed comparison. RSS includes both loaded models and the runtime. GPU memory is sampled at operation boundaries and can miss short-lived peaks. The maximum absolute CPU–MPS differences were 3.97 × 10⁻⁶ in paired per-image AUCs and 9.73 × 10⁻⁵ in signed logit changes. Maximum forward provenance reconstruction error across CPU images was 2.10 × 10⁻⁵.

All 12 unit tests passed. The new tests cover AUC integration on uneven fractions, complementary mask geometry and unchanged attribution inputs, sign eligibility and logit change direction, and matched cohorts. The saved reports were checked by independently recomputing AUC from all curves, validating random trial means and endpoints, reopening all PNGs, and verifying 196 indexed rows per patch-score CSV. A CPU regression run matched the previous Phase 1–2 report and score CSV and the Phase 3 BET score CSV byte for byte.

- CPU [report](outputs/validation_cpu/report.json), [per-image metrics](outputs/validation_cpu/image_metrics.csv), [raw curves](outputs/validation_cpu/curves.csv), [signed-removal plot](outputs/validation_cpu/signed_removal.png), [deletion/insertion plot](outputs/validation_cpu/deletion_insertion.png), and `outputs/validation_cpu/overlay_comparison.png`.
- MPS [report](outputs/validation_mps/report.json), [per-image metrics](outputs/validation_mps/image_metrics.csv), and [raw curves](outputs/validation_mps/curves.csv).
- Example signed map for the [astronaut](outputs/validation_cpu/images/astronaut/bet_12_heatmap.png), with both native-resolution crops and all meeting-layer overlays alongside it.

### Submission limits

The sample is small, unlabeled, and heterogeneous. The metrics depend on the fixed target, patch-replacement fill, cumulative mask schedule, and meeting cut. Even mean-color replacement can change context or induce model artifacts. The negative evidence result leaves open whether the local signs predict isolated interventions or other perturbation baselines. The model comparison does not establish accuracy at either resolution. BET's forward part still freezes input-dependent gates, and prefix reconstruction only checks alignment at the observed input. No general superiority follows from this experiment.

## Final submission audit

See [SUBMISSION_AUDIT.md](SUBMISSION_AUDIT.md) for the environment, custom-image command, metrics checks, and archive and licensing scope. The final audit froze the core algorithm and left the README unchanged.
