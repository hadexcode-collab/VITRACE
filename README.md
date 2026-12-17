<p align="center"><img src="docs/img/banner.svg" alt="VITRACE. Patch provenance and target-logit sensitivity meet after CaiT block 12." width="100%"></p>

<p align="center">
  <img alt="Python 3.13.5" src="https://img.shields.io/badge/Python-3.13.5-172432?logo=python&amp;logoColor=8bd8c9">
  <img alt="PyTorch 2.15.0" src="https://img.shields.io/badge/PyTorch-2.15.0-172432?logo=pytorch&amp;logoColor=ff927c">
  <img alt="timm 1.0.32" src="https://img.shields.io/badge/timm-1.0.32-172432">
  <img alt="Verified on Apple Silicon CPU and MPS" src="https://img.shields.io/badge/verified-CPU%20%7C%20Apple%20MPS-172432">
</p>

# VITRACE

An attention map can tell me which patches a transformer looked at. I wanted to know what it picked up there, whether that information helped the predicted class, and where in the original image it came from. Those are three different questions. A token can sit over a bird’s beak and carry information it received from nearby feathers.

I started by inspecting what CaiT’s class token actually receives. Multiplying the transferred values by a target-logit gradient gave me signed estimates for the **processed tokens**. That exposed the next problem. The coordinates had stayed put while the information had moved. **Bidirectional Evidence Tracing (BET)** follows patch origins forward and target sensitivity backward, then pairs them inside the transformer. I use masking later to test the rankings. The attribution itself comes from the unmodified input.

| **196** | **6 of 6** | **0 of 6** | **4 of 6** |
| :---: | :---: | :---: | :---: |
| Signed scores, one per original patch in the adapted model crop | Target logits fell after removing the 20 highest positive layer-12 patches | Target logits rose after removing the 39 most negative layer-12 patches | Top-1 predictions agreed between adapted 224-pixel and native 384-pixel inputs |

The last three figures describe six unlabeled examples under the recorded protocol. The signed removal results are for the mean-color fill and one fixed target per image. [Saved CPU evaluation](outputs/validation_cpu/report.json)

[Quick start](#quick-start) · [CaiT](#why-cait) · [BET](#bidirectional-evidence-tracing) · [Macaw example](#the-macaw-example) · [Validation](#how-i-validated-it) · [Results](#results) · [Technical details](docs/TECHNICAL_DETAILS.md)

## Quick start

From the project root, use the tested Python version listed in [requirements.txt](requirements.txt).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v

python -m vitrace.bet_cli "path/to/image.jpg" --device cpu --output outputs/custom
# On Apple Silicon with Metal access
python -m vitrace.bet_cli "path/to/image.jpg" --device mps --output outputs/custom_mps
```

The first run fetches the pretrained checkpoint via timm. Pass `--checkpoint PATH` to use a local copy or `--target INDEX` to explain an ImageNet class other than the predicted one. The default cut is patch block 12. Add `--compare-layers 8 16` to inspect the other cuts, or `--validate` for the optional native-logit comparison and internal finite-difference check.

| Open this file | What it contains |
| --- | --- |
| `bet_overlay.png` | Red and blue attribution tiles over the exact model crop |
| `bet_heatmap.png` | The signed 14 × 14 score grid and its color scale |
| `input_crop.png` | The 224 × 224 image after orientation correction, resize and center crop |
| `bet_scores.csv` | Row-major patch coordinates, signed score, positive and negative sums, and both baseline scores |
| `bet_report.json` | Target logit, selected cuts, reconstruction checks, timings and memory observations |

The CLI also saves gradient × input and attention-rollout overlays. Alternate meeting cuts get separate overlays and CSV columns when requested.

## The assignment and what I chose to explore

| The assignment set the boundaries | What I chose to investigate |
| --- | --- |
| Use a pretrained CaiT, with frozen weights and no existing explainability package | Inspect the real attention and residual tensors and compare the instrumented logits with native inference |
| Explain a single image without masking it during attribution | Trace value transfers into the class token, then follow their origins back to the input grid |
| Evaluate positive and negative evidence against baselines | Record separate sign tests, compare three cuts, and check how often changing resolution changes the prediction |

## Why CaiT

CaiT makes the distinction I wanted to study visible in the architecture. Think of the patches as detectives who exchange observations. A class detective joins after that exchange and gathers their reports. The classifier gives the verdict. In tensor terms, **24 talking-head attention blocks** update the patch stream. Then **two class-attention blocks** use a single class query over the class and patch keys and update only the class token. The final classifier reads that class token. [CaiT paper](https://arxiv.org/abs/2103.17239)

<img src="docs/img/cait_architecture.svg" alt="CaiT XS24 architecture showing 196 patch tokens, 24 talking-head blocks, two class-attention blocks, LayerScale residuals and the classifier" width="100%">

At 224 × 224, non-overlapping 16 × 16 patches give **196 tokens**. Each token is **288-dimensional**, arranged as **six heads of width 48** inside attention. LayerScale multiplies each attention or MLP branch channel by channel before its residual add. Talking-head attention mixes across heads around softmax. The effective coefficients used to combine values, after the second head mix, can be signed.

The published pretrained checkpoint is `cait_xs24_384.fb_dist_in1k`. I kept its 16 × 16 patch size and learned weights and used timm’s antialiased bicubic resampler to move the learned position grid from 24 × 24 to 14 × 14. The audit checked every state-dict tensor against that rule. The resolution comparison below measures prediction agreement on these fixtures. Classification accuracy at 224 pixels was outside the evaluation. [timm CaiT catalog](https://huggingface.co/docs/timm/v1.0.32/en/models/cait) · [Checkpoint audit](SUBMISSION_AUDIT.md)

## From attention to contribution

I picture ordinary attention as coloured water behind a tap. The **value vector** is what’s available, the **attention weight** is the tap opening, and their product is what gets through. The **gradient** tells me how sensitive the target logit is to the arriving information. The tap is a conceptual analogy. CaiT’s post-softmax head mix can produce signed coefficients, which a physical tap cannot represent.

<img src="docs/img/attention_mechanics.svg" alt="A value vector is weighted, the heads are concatenated and projected with LayerScale, then paired with target-logit sensitivity" width="100%">

For one of the class-attention blocks, I isolate the vector a single source key transfers. I weight its values head by head, concatenate them, then apply the output projection and the same LayerScale used by the block.

$$
T_{\ell j}=\gamma_\ell\odot W_{O,\ell}
  \operatorname{concat}_{h=1}^{6}(a_{\ell hj}v_{\ell hj}),
\qquad
c_{\ell j}=\left\langle\frac{\partial z_t}{\partial u_\ell},T_{\ell j}\right\rangle .
$$

Here $\ell$ is the class-attention block, $j$ its source key, and $h$ the head. The inference hooks read the actual scalar coefficient $a_{\ell hj}$ and the 48-channel value $v_{\ell hj}$ from the attention computation. $W_{O,\ell}$ maps the concatenated heads through a $288\times288$ projection. $\gamma_\ell$ is the 288-channel attention LayerScale vector, and $\odot$ means channelwise multiplication. Autograd supplies the gradient of the chosen pre-softmax logit $z_t$ at the scaled attention update $u_\ell$. A large transfer can have a positive, zero or negative score depending on its direction relative to that gradient.

This was Phase 2. I summed the patch scores from both class blocks and kept the class token’s self-transfer and shared output bias separate. Each score measures a local slope along an observed transfer. Removing pixels is a different experiment.

## Where did the information come from?

<img src="docs/img/information_mixing.svg" alt="Four original patch sources retain their colors as their information mixes across later receiving tokens" width="100%">

The colours here represent source identity. As patch tokens exchange values, the representation at row A accumulates information from B, C and D. LayerNorm and the MLP also transform the channels. A class-attention score assigned to processed token A tells me where the class token read that information. Painting it on the original square A can send the credit to the wrong square.

## Bidirectional Evidence Tracing

<img src="docs/img/bidirectional_tracing.svg" alt="Origin-specific vectors through patch blocks 1 through 12 meet the true target gradient through the later blocks and classifier" width="100%">

**Forward provenance asks where the represented information originated.** I start one source at each patch embedding and track its signed activations across the receiving tokens. The starting image source contains the patch projection without bias. A separate non-image source starts with that bias and the learned positions and receives later affine biases. This keeps those constants in the reconstruction while giving the spatial map one tile per image patch.

**Backward sensitivity asks how the target responds locally to that information.** I start at the chosen logit and use autograd through final normalization, the classifier, both class-attention blocks and the remaining patch-processing blocks. The gradient at the cut is the local slope in each receiving token and channel. The forward calculation transports activations using recorded operators. The backward calculation differentiates the real suffix. I pair their outputs once for each original patch.

Block 12 is the experimental midpoint of CaiT’s 24 patch blocks. I also checked 8 and 16. The [cut comparison](#results) gives a sense of how much the choice matters.

## Mathematical foundation

### Transporting each source

LayerNorm, attention routing and GELU all depend on the activations. To add up the contributions of different origins at the **observed** input, I freeze the observed attention matrices, LayerNorm variance scales and GELU multipliers. Each origin still gets its own channel mean subtracted. Exact GELU can be written as $h\Phi(h)$, so I use the recorded preactivation to evaluate $\Phi(h)$ directly, including at zero.

Within a prefix block, the following update applies to an image origin. Block indices are omitted in these three lines.

$$
\begin{aligned}
V_{o,h} &= W_{V,h}\mathcal N_1(P_o),\\
Y_o &= P_o+\gamma_A\odot W_O\operatorname{concat}_h(A_hV_{o,h}),\\
P'_o &= Y_o+\gamma_M\odot W_2\left[\Phi(h_{\mathrm{obs}})\odot W_1\mathcal N_2(Y_o)\right].
\end{aligned}
$$

$P_o$ and $Y_o$ have one row per receiving token and 288 channels per row. Each $\mathcal N_k$ centers channels and applies the scale of the corresponding observed LayerNorm. $W_{V,h}$ produces 48 channels per token for head $h$. $A_h$ is the observed $196\times196$ mixing matrix that sends those values among patches. $W_O$ recombines channels. $W_1$ and $W_2$ are the MLP projections, and $\gamma_A$ and $\gamma_M$ scale the two residual branches. The separate non-image origin follows the same operations with the affine biases added at their original sites.

Summing the origin arrays reconstructs the observed hidden state up to numerical error. That is a check of the allocation at the input I recorded. The frozen terms can change when the image changes. [Full derivation with bias terms](docs/TECHNICAL_DETAILS.md#forward-provenance)

### Turning the two arrays into a patch score

At meeting block $m$, let $P_o^m[j,c]$ be the activation from original patch $o$ that reaches token $j$, channel $c$. Let $G^m[j,c]$ be the target-logit gradient at that same coordinate of the observed state $x^m$. For any given origin both arrays are $196\times288$.

$$
G^m=\frac{\partial z_t}{\partial x^m},
\qquad
s_o=\langle G^m,P_o^m\rangle
=\sum_{j,c}G^m[j,c]P_o^m[j,c].
$$

<img src="docs/img/evidence_fusion.svg" alt="A provenance matrix and gradient matrix are multiplied elementwise and summed to one signed score per origin" width="100%">

This is a directional derivative through the suffix, along the vector assigned to origin $o$. Positive means the vector locally points toward a higher target logit. Negative means it points toward a lower one. For an illustration with three entries, $P=(2,1,1)$ and $G=(0.5,-0.6,-0.1)$ give products $+1.0,-0.6,-0.1$ and a score of $+0.3$. The positive and negative amounts can be substantial even when the net score is small. The CSV keeps both sums. One such scalar per original patch gives the 14 × 14 map in row-major order.

## The macaw example

<p align="center"><img src="outputs/bet_cpu/bet_heatmap.png" alt="Measured layer-12 BET grid for the macaw example, with positive scores in red and negative scores in blue" width="340"></p>

For the adapted model’s **macaw** logit, the layer-12 CPU map contains **105 positive and 91 negative** patches. Its largest absolute score is **+0.25006** at zero-based row 2, column 6, on the background above and between the birds in the crop. That’s a good reason to look at the map and the image together. The score-only grid uses a symmetric square-root colour scale to keep small values visible. The photo overlay uses linear opacity. Both use the same patch order and sign convention and align to the preprocessed crop. [196 raw scores](outputs/bet_cpu/bet_scores.csv) · [Macaw run report](outputs/bet_cpu/bet_report.json)

The local experiment also produced a photo overlay at `outputs/bet_cpu/bet_overlay.png`. The audited archive contains the score-only grid. The photo and picture-based derivatives stay outside it pending asset-specific rights confirmation. [Image provenance](examples/validation/SOURCES.md)

## How I validated it

**Numerical correctness.** I reconstructed observed attention updates from recorded operands, rebuilt the prefix hidden states by summing origin contributions, and compared directional derivatives with finite differences at the scaled attention update and at the BET cut. Instrumentation kept the predicted class unchanged. The macaw run’s maximum CPU logit discrepancy during instrumentation was $2.21\times10^{-6}$ and its maximum prefix reconstruction error through the deepest tested cut was $1.76\times10^{-5}$. CPU and MPS layer-12 scores differed by at most $1.11\times10^{-5}$ on that image. All 12 unit tests passed. [Numerical checks and tolerances](docs/TECHNICAL_DETAILS.md#numerical-verification)

**Attribution faithfulness.** After scoring, I took six unlabeled images and held each clean adapted-model top-1 target fixed. Deletion replaces ranked patches with the ImageNet channel mean. Insertion starts from that fill and restores patches in the same order. Each method gets the same cumulative patch counts. If a ranking puts influential positive evidence early, I expect target probability to fall early in deletion and recover early in insertion. That means lower deletion AUC and higher insertion AUC. [Deletion and insertion reference](https://petsi.uk/publications/rise)

<img src="docs/img/validation_method.svg" alt="Matched patch budgets for deletion, insertion, and separate positive and negative logit removal tests" width="100%">

BET and gradient × input rank by descending signed score for the full curves. Gradient × input multiplies the normalized pixels by their true input gradient and sums within each patch. Rollout uses attention probabilities with residual links and is unsigned. The random control averages eight seeded orders per image. The separate sign test removes strictly positive or strictly negative patches at matched budgets of 10, 20 and 39 and reads **raw logit changes** rather than probabilities. [Rollout reference](https://aclanthology.org/2020.acl-main.385/) · [Raw validation curves](outputs/validation_cpu/curves.csv)

## Results

<img src="docs/img/validation_results.svg" alt="Measured deletion and insertion AUC for BET at layers 8, 12, and 16, gradient times input, attention rollout, and random" width="100%">

| Method | Deletion AUC ↓ | Insertion AUC ↑ |
| --- | ---: | ---: |
| BET, layer 8 | 0.243 | 0.404 |
| BET, layer 12 | 0.297 | 0.402 |
| BET, layer 16 | 0.264 | 0.421 |
| Gradient × input | 0.315 | 0.411 |
| Attention rollout | 0.418 | 0.297 |
| Random | 0.396 | 0.388 |

These are means from the same six images on CPU. Layer 12 had a lower deletion AUC and a higher insertion AUC than rollout. Against gradient × input it did better on deletion and worse on insertion. Layer 8 gave the lowest mean deletion AUC, and layer 16 the highest mean insertion AUC in this run. I kept all three cuts in the report. Mean signed Spearman agreement was **0.794** between 8 and 12, **0.687** between 12 and 16, and **0.594** between 8 and 16. [CPU report](outputs/validation_cpu/report.json) · [MPS report](outputs/validation_mps/report.json) · [Per-image metrics](outputs/validation_cpu/image_metrics.csv)

## What changed my mind

I wanted to identify supporting and opposing evidence with the same map. BET gave me signed numbers. The removal test showed how differently those signs can behave.

Removing the top **20 positive** layer-12 patches lowered the target logit on **all six** images, by **1.932** on average. Removing the **20 most negative** patches raised it on only **three**, and the average was a **decrease of 0.641**. At **39 negative patches**, none of the logits rose. Even the positive mean deserves a closer look. The astronaut image dropped **7.147**, while the cat and coffee images dropped **0.014** and **0.062**. [Signed-removal plot](outputs/validation_cpu/signed_removal.png) · [Per-image metrics](outputs/validation_cpu/image_metrics.csv)

I can reconstruct the hidden state and still be wrong about what the classifier will do after erasing a fifth of the crop. The prefix freezes routing and nonlinear scales, the suffix score is local, and the altered image can change context or move away from the model’s training distribution. Any of those could contribute to the failure. These tests don’t isolate which did. I’d read the blue tiles as directions worth investigating, with the negative-removal results beside them.

## Limitations and disclosures

- **Scope.** Six unlabeled images, one checkpoint, a mean-colour fill and three cuts. The method’s sign, ranking and intervention results are conditional on those choices. The native and adapted models agreed on **four of six** top-1 classes. The resolution check provides no classification accuracy estimate.
- **Runtime.** The saved six-image run took **220.9 s on CPU** and **79.9 s on MPS**, with process high-water marks of **736.2 MiB** and **661.6 MiB**. The runs partly overlapped. An MPS audit rerun stalled at batch size eight, then completed at four. Use `--batch-size 4` with the MPS validation CLI if needed. [Runtime and audit details](SUBMISSION_AUDIT.md)
- **AI assistance.** I used ChatGPT/Codex as a coding, verification and documentation assistant. The figures and reported measurements come from the saved model runs. The project has no independent labeled evaluation.

## Reproducibility and licensing

The package pins are in [requirements.txt](requirements.txt). To run the original six-image benchmark, place the separately sourced parrot fixture at `examples/parrots.png` and check its hash against the manifest. Run `python -m vitrace.validate_cli --device cpu --output outputs/validation-rerun`. The archive’s five bundled fixtures also work when listed explicitly as inputs, producing a separate five-image result. The first download and offline checkpoint were matched by SHA-256. [Fixture sources](examples/validation/SOURCES.md) · [Audit and reproduction commands](SUBMISSION_AUDIT.md)

The timm checkpoint is tagged Apache-2.0 and weights are fetched at run time or supplied locally. VITRACE currently has no project-level source license. Hugging Face lists the documentation image collection as CC BY-NC-SA 4.0. I haven’t confirmed the parrot photo’s original creator or asset-specific rights. Redistribution permission for the photo and its derivatives still needs to be established, including for a private repository. The audited archive’s image exclusions still apply. [Checkpoint catalog](https://huggingface.co/docs/timm/v1.0.32/en/models/cait) · [Collection license](https://huggingface.co/datasets/huggingface/documentation-images)

## Code and records

[Technical details](docs/TECHNICAL_DETAILS.md) · [Development log](DEVELOPMENT_STATUS.md) · [Submission audit](SUBMISSION_AUDIT.md) · [Core implementation](vitrace/bet.py)
