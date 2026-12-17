# VITRACE technical details

This document follows the implementation from the model’s native tensors to the signed map and the evaluation outputs. The [README](../README.md) covers the design decisions and main results. The [development log](../DEVELOPMENT_STATUS.md) and [submission audit](../SUBMISSION_AUDIT.md) record the original runs and later reproduction checks.

[Tensor contract](#model-and-tensor-contract) · [Class attention](#class-attention-contributions) · [Forward provenance](#forward-provenance) · [Backward sensitivity](#backward-sensitivity-and-fusion) · [Verification](#numerical-verification) · [Evaluation](#perturbation-evaluation)

```mermaid
flowchart LR
    I["Clean model crop"] --> F["Instrumented CaiT forward"]
    F --> P["Observed prefix operators"]
    F --> T["Fixed target logit"]
    P --> O["Forward origin sweep"]
    T --> G["Autograd at requested cuts"]
    O --> S["Signed patch scores"]
    G --> S
    S --> V["Separate validation CLI"]
    I --> V
    V --> R["Masked inferences and metrics"]
```

## Model and tensor contract

[model.py](../vitrace/model.py) loads timm’s pretrained `cait_xs24_384.fb_dist_in1k` with its native geometry. For 224 × 224 input it resets the patch embedder’s spatial grid and bicubically resamples only `pos_embed` from 24 × 24 to 14 × 14. There are no class position entries in the patch grid. The class token is a separate parameter. Both resolution paths keep the model in evaluation mode with frozen float32 parameters. The adapted run has 26,560,648 parameters, including the resized positional tensor. The audit compared all 476 state-dict entries. [Model catalog](https://huggingface.co/docs/timm/v1.0.32/en/models/cait) · [Architecture report](../outputs/cpu/report.json) · [Audit](../SUBMISSION_AUDIT.md)

Preprocessing applies EXIF orientation, converts to RGB, then uses the timm evaluation resize and center crop before ImageNet normalization. The saved crop is recovered from the pre-normalization tensor. The overlay’s upsample uses nearest-neighbour tiles, with `divmod(patch_index, 14)` mapping a CSV entry to its zero-based row and column. Each tile spans 16 × 16 pixels **on the crop**. The audit exercised a non-square orientation-tagged JPEG on CPU and MPS and checked all tile locations and sign colours. [Overlay implementation](../vitrace/outputs.py) · [Audit](../SUBMISSION_AUDIT.md)

| Tensor | Adapted shape | Role |
| --- | --- | --- |
| Model input | `[1, 3, 224, 224]` | One normalized RGB crop |
| Patch embeddings, positions, patch block outputs | `[1, 196, 288]` each | Row-major token stream |
| Patch embed projection | `[288, 3, 16, 16]`, bias `[288]` | Learned affine map with non-overlapping stride |
| Patch attention | `[1, 6, 196, 196]` | Head, receiving patch, sending patch |
| Patch QKV linear output | `[1, 196, 864]` | Concatenated query, key and value projections |
| Patch values | `[1, 6, 196, 48]` | Value slice of QKV, split by head |
| Patch attention updates and update gradients | `[1, 196, 288]` | Attention branch before residual addition |
| Class attention | `[1, 6, 1, 197]` | One query, then class self key and 196 patch keys |
| Class values | `[1, 6, 197, 48]` | The class and patch value vectors |
| Class weighted values and transfers | `[1, 6, 197, 48]` and `[1, 197, 288]` | Per-key transfer before and after output projection and scale |
| Class attention updates and update gradients | `[1, 1, 288]` | Scaled class-branch activation and sensitivity |
| Attention output weight and bias | `[288, 288]` and `[288]` | Shared across source keys within one block |
| Attention and MLP LayerScale | `[288]` each | Learned per-channel branch multipliers |
| Patch MLP weights | `[1152, 288]` and `[288, 1152]` | Expansion and projection back to the token width |
| Logits | `[1, 1000]` | The selected class index addresses this output |
| BET state or gradient at one meeting cut | `[196, 288]` | Batch axis removed in saved observations |
| BET origin chunk / packed value operand | `[B, 196, 288]` / `[6, 196, B × 48]` | $B$ is the current origin count, usually eight |
| BET signed map | `[196]` / `[14, 14]` | One score per original image source |

## Class-attention contributions

[inspection.py](../vitrace/inspection.py) builds a reference forward without hooks and then records a gradient-enabled forward. For patch blocks, the value vectors come from the final third of `qkv`. For class blocks, they come from the separate `v` projection. The attention-dropout hook supplies the coefficients actually applied to the values in eval mode, after the post-softmax mixing in talking-head attention. Class attention temporarily takes timm’s explicit path to expose the weights; hook handles and original fused-attention flags are restored on exit. A final native forward verifies the restoration.

For one class-attention block $\ell$, the query belongs to the class token and key zero is the class token itself. The remaining keys are the final patch states. Write $v_{\ell hj}\in\mathbb R^{48}$ for the value of key $j$ in head $h$, and $a_{\ell hj}$ for its scalar weight. [contributions.py](../vitrace/contributions.py) decomposes the scaled attention update by key.

$$
\begin{aligned}
T_{\ell j}&=\gamma_\ell\odot W_{O,\ell}\operatorname{concat}_h(a_{\ell hj}v_{\ell hj}),\\
u_\ell&=\sum_{j=0}^{196}T_{\ell j}+\gamma_\ell\odot b_{O,\ell},\\
g_\ell&=\nabla_{u_\ell}z_t,\qquad c_{\ell j}=\langle g_\ell,T_{\ell j}\rangle .
\end{aligned}
$$

Vectors in these equations are columns for each token. $W_{O,\ell}$ and $b_{O,\ell}$ are the attention output projection weight and bias. $\gamma_\ell$ is the attention LayerScale, so $u_\ell$ is already scaled. The first `drop_path` call sees that branch before the residual addition in eval mode. Autograd computes $g_\ell$ at that tensor, which is why the transfer receives LayerScale once.

Phase 2 reports $c_{1j}+c_{2j}$ for each patched key $j=1,\dots,196$. The class self term and projection bias are each scored for reconstruction and kept outside the spatial grid. The suffix derivative of the first class update already includes subsequent processing. The two reported terms describe directions at their own residual sites. The sum is a local value-path estimate over those sites. It carries no guarantee of unique input attribution or conservation of the logit.

## Forward provenance

<img src="img/forward_provenance.svg" alt="Original patch sources move through frozen attention and MLP operators, with positions and biases in a separate source" width="100%">

### Seed origins at the patch embedding

Let $N=196$, $D=288$, $I_o$ be the normalized pixels in patch $o$, and $x^0$ the observed input to the patch stack. At the embedding convolution, flatten each patch and write the linear part as $W_E I_o$. The origin tensor $P_o^\ell\in\mathbb R^{N\times D}$ records the vector from source $o$ at every receiving token after patch block $\ell$. Blocks are one-based and $o,j$ are zero-based image-patch indices.

$$
P_o^0[j]=\mathbf 1_{\{j=o\}}W_E I_o,\qquad
P_*^0[j]=b_E+p_j,\qquad
\sum_{o=0}^{N-1} P_o^0+P_*^0=x^0.
$$

The special origin $*$ is non-image information. The code obtains the image-only term by subtracting the embedding bias from the captured embedding. The background supplies the embedding bias and absolute positional vector $p_j$ and receives all later explicit affine biases. Position-dependent routing and gates can still affect how all sources travel.

### Freeze the observed coefficients, keep the source vectors signed

For a per-token channel vector $U_j$, define centering $C(U_j)=U_j-\operatorname{mean}_c(U_j)\mathbf{1}$. For LayerNorm at the observed state $x_j$ with scale $w$, bias $b_{\mathrm{LN}}$ and epsilon $\epsilon$, use

$$
D_{x,j}=\operatorname{diag}\left(
\frac{w}{\sqrt{\operatorname{mean}_c(C(x_j)^2)+\epsilon}}
\right),\qquad
\mathcal N_o(U;x)_j=D_{x,j}C(U_j)+\delta_o b_{\mathrm{LN}},
\qquad \delta_o=\mathbf 1_{\{o=*\}}.
$$

Each source is centered by its own channel mean. That operation is linear, so the source means combine into the observed mean. The denominator is measured from the observed token once. The two normalizations use their own observed inputs, before attention and before the MLP.

Let $A_h[j,k]$ be the recorded post-mix attention from source token $k$ to receiver $j$. The $A_h$ matrices are held fixed and applied to each origin’s projected values. In the MLP, let $\eta$ be the observed first-linear preactivation. The implementation computes $\Phi(\eta)=\tfrac12\operatorname{erfc}(-\eta/\sqrt 2)$, which avoids division at zero. With $\mathcal N_{1,o}$ and $\mathcal N_{2,o}$ defined above, a block applies the following operations, with block superscripts omitted.

$$
\begin{aligned}
V_{o,h}[j]
  &=W_{V,h}\mathcal N_{1,o}(P_o;x)_j+\delta_ob_{V,h},\\
M_o[j]
  &=\operatorname{concat}_h\!\left(\sum_{k=0}^{N-1} A_h[j,k]V_{o,h}[k]\right),\\
Y_o[j]
  &=P_o[j]+\gamma_A\odot(W_OM_o[j]+\delta_ob_O),\\
H_o[j]
  &=W_1\mathcal N_{2,o}(Y_o;y)_j+\delta_ob_1,\\
P'_o[j]
  &=Y_o[j]+\gamma_M\odot\left(W_2[\Phi(\eta_j)\odot H_o[j]]+\delta_ob_2\right).
\end{aligned}
$$

Here $y$ is the observed post-attention residual, $V_{o,h}$ has width 48, and $H_o$ has width 1152. The attention and MLP residuals use their own LayerScale vectors $\gamma_A$ and $\gamma_M$. All parameter matrices and explicit biases come from the frozen timm checkpoint. Eval-mode dropout and drop path contribute no extra terms.

At the observed input, summing over all origins gives the native forward updates in exact arithmetic. The normalization reproduces the observed normalized state, the value combination uses the actual attention weights, and $\eta\odot\Phi(\eta)$ equals the observed GELU output. This gives an induction over the recorded prefix. With the observed quantities fixed, propagation is linear over all image origins and affine constants occur exactly once, in the background origin. Floating-point capture and reduction account for numerical reconstruction error. Under a changed input, attention routing, variance and GELU gates can all change. The prefix is an **observed-state affine surrogate**, with its own allocation of the observed activation.

## Backward sensitivity and fusion

<img src="img/backward_sensitivity.svg" alt="The selected logit is differentiated through the actual classifier, class attention and later patch blocks" width="100%">

Write $f_m$ for the native computation from $x^m$ through the remaining patch blocks, both class-attention blocks, final norm and classifier. [bet.py](../vitrace/bet.py) obtains requested cut gradients and the input gradient in one `torch.autograd.grad` call. The input gradient is requested for the comparator, so the call traverses the prefix as well. BET uses the gradients at the selected cuts. Provenance propagation runs with gradients disabled and uses the frozen forward operators independently.

For origin $o$, I perturb the **conceptual meeting-state direction** $P_o^m$ in the first-order expansion, which assigns a scalar gradient dot product.

$$
\begin{aligned}
G^m &= \nabla_{x^m}\big([f_m(x^m)]_t\big),\\
[f_m(x^m+\lambda P_o^m)]_t
  &= [f_m(x^m)]_t+\lambda\langle G^m,P_o^m\rangle+o(\lambda),\\
s_o^+ &= \sum_{j,c}\max(0,G^m[j,c]P_o^m[j,c]),\\
s_o^- &= \sum_{j,c}\min(0,G^m[j,c]P_o^m[j,c]),\qquad
s_o=s_o^++s_o^-.
\end{aligned}
$$

Each $G^m[j,c]$ pairs with the matching coordinate of $P_o^m$. The code reduces positive, negative and net products independently and checks their agreement within tolerance. Products can cancel across channels or receivers. Opposing terms within a single origin-coordinate can already have cancelled during transport. Cancellation summaries characterize the products still present at the cut. If the background score is included, the sum is approximately $\langle G^m,x^m\rangle$, the local derivative for scaling the cut state. The background score is reported separately and there is no background map tile. No score normalization forces the map to sum to the target logit.

### Compute and memory

The BET CLI uses one instrumented network forward and one autograd call for the attribution and baselines. The origin sweep performs additional affine propagation. It neither dispatches a model forward for each image patch nor changes the input pixels. Chunking packs $B$ origins into the width of each head’s matrix-multiply operand. The resulting temporary dimensions are `[6, 196, B × 48]` for the packed operand and `[B, 196, 1152]` for the expanded MLP. Each chunk advances once per block to the deepest requested cut, and each requested contraction is reduced immediately. The implementation avoids retaining a dense provenance bank for all origins and layers.

Let $L$ be the deepest cut, $N$ the token count, $D$ the token width, $F$ the MLP width, $H$ the head count and $B$ the chunk size. Source propagation has time complexity $O(L(N+1)(N^2D+ND^2+NDF))$, including the separate background. Its chunk temporaries scale as $O(BN(D+F))$. Captured prefix operators and reconstruction states add $O(L(HN^2+N(D+F)))$, excluding pretrained weights, native forward/autograd activations and fixed comparator storage. With the attention matrices shared across the packed origin dimension, $H$ heads of width $D/H$ together cost $O(N^2D)$ per origin per block. Additional cuts up to the same deepest block reuse the origin sweep and add contractions and saved cut gradients.

## Numerical verification

The attention reconstruction sums weighted values across keys, projects them, adds the shared bias and applies LayerScale. Phase 2 also uses central finite differences on the native model after adding and subtracting a scaled internal attention transfer. BET checks the sum of origin states across the prefix and applies central finite differences at the cut along one transported origin. In the macaw run, that origin was zero-based patch 34. The reported differences below compare autograd and central differences for the same direction. These numerical checks exercise internal quantities. Pixel ablations are evaluated separately.

| Check on the saved macaw runs | CPU | MPS |
| --- | ---: | ---: |
| Largest absolute instrumented-to-native logit difference | $2.21\times10^{-6}$ | $8.64\times10^{-7}$ |
| Largest difference after hooks are restored | 0 | 0 |
| Maximum patch attention-update reconstruction error | 0 | 0 |
| Maximum class attention-update reconstruction error | $1.79\times10^{-7}$ | $1.27\times10^{-7}$ |
| Maximum class-transfer derivative error, step 0.05 | $1.09\times10^{-5}$ | $1.76\times10^{-5}$ |
| Maximum BET state reconstruction error through block 16 | $1.76\times10^{-5}$ | $7.15\times10^{-6}$ |
| Layer-12 BET directional derivative error, step 0.0025 | $1.83\times10^{-4}$ | $1.86\times10^{-4}$ |

The instrumental comparison uses `atol=2e-4, rtol=2e-4` and separately checks argmax. The hidden-state reconstruction uses `atol=3e-3, rtol=5e-4`. The optional BET suffix check uses steps 0.005 and 0.0025 with `atol=2e-3, rtol=5e-3`. These tolerances are implementation checks, not the errors observed in the table. Phase 2 and BET keep the image unchanged during the internal finite differences. Phase 3’s optional validation adds one native full forward and four suffix-only forwards. [Phase 2 CPU](../outputs/cpu/report.json) · [Phase 2 MPS](../outputs/mps/report.json) · [BET CPU](../outputs/bet_cpu/bet_report.json) · [BET MPS](../outputs/bet_mps/bet_report.json)

All 12 tests passed. The [contribution tests](../tests/test_contributions.py) cover a hand-worked multi-head example, both-class-layer aggregation, a directional derivative and overlay signs. The [BET tests](../tests/test_bet.py) check exact small-block reconstruction, chunk invariance, cancellation and comparator behaviour, including ties. The [evaluation tests](../tests/test_evaluation.py) check the integration grid, complementary masks, signed budgets and matched eligibility. The audit also verified the model crop independently and reproduced the CPU rankings and Phase 4 tables exactly. [Submission audit](../SUBMISSION_AUDIT.md)

## Perturbation evaluation

[validate_cli.py](../vitrace/validate_cli.py) loads both the adapted and native model. It holds the **unmasked adapted-model top-1** target fixed for every attribution, perturbation and cross-resolution target score. The native model is the prediction-agreement control. The perturbations run on the adapted model only.

### Comparators

- **Gradient × input** puts each normalized pixel in the direction of its observed input value. The implementation computes $I\odot\nabla_I z_t$ and sums over RGB channels and pixels in each 16 × 16 patch.
- **Attention rollout** averages the patch softmax heads before the signed post-softmax mix. For patch attention $A_\ell^{\mathrm{soft}}$ after head averaging, start at $R_0=I_N$ and left-multiply by the row-normalized $I_N+A_\ell^{\mathrm{soft}}$ at each patch block. The class blocks keep $R$ fixed. For a head-averaged class attention row $a=(a_0,a_p)$ with the self key first, the patch-origin part of the class row updates as $r'=[(1+a_0)r+a_p R]/[1+\sum_j a_j]$, starting with $r=0$. Class-self mass starts at one and is tracked separately. Outputs are unsigned. [Attention rollout reference](https://aclanthology.org/2020.acl-main.385/)
- **Random** uses uniform permutations from a seeded PyTorch generator. Eight trials per image are averaged. The implementation derives each image’s seed from base seed 41 and the first 12 hex digits of the image’s SHA-256, modulo $2^{63}$. Trial curves are retained in the CSV.

### Curves and signs

Deletion and insertion use complementary masks at the same ranks and budgets. The fill is zero in normalized coordinates, which maps back to the ImageNet RGB channel mean. Start at the observed target probability at zero replaced patches for deletion, and the all-fill probability at zero restored patches for insertion. The other endpoint is shared between the two curves in reverse. With $k_i=\operatorname{round}(iN/20)$ and $p_i$ the fixed-target softmax probability at that point,

$$
\mathrm{AUC}=\sum_{i=0}^{19}\frac{k_{i+1}-k_i}{N}\frac{p_i+p_{i+1}}2.
$$

This uses the actual fraction changed for the horizontal axis because the integer steps are uneven. Full curves sort signed methods from highest to lowest score, with stable ties. The signed tests use only strictly positive or strictly negative scores at 10, 20 and 39 patches. For positive removal, the statistic is $z_{\rm clean}-z_{\rm deleted}$. For negative removal it is $z_{\rm deleted}-z_{\rm clean}$. In each case a positive statistic is the expected direction. The randomized deletion trials supply the same control distribution for both directions. Reported signed means use the images eligible across all signed methods at each budget. Rollout participates only in the full curves.

The recorded suite contains parrots, an astronaut, a cat, a coffee cup, a rocket launch and coins. At block 12, the mean positive-removal drop at 20 patches was 1.932 across six eligible inputs with six drops. The negative-removal rise statistic was −0.641 on average, with three rises at 20 patches and none at 39. At 224 versus 384 pixels, the two models agreed on four top-1 labels, averaged 3.50 overlapping top-5 classes and differed by 1.811 in mean absolute logit for the fixed adapted-model target. [Source manifest](../examples/validation/SOURCES.md) · [Per-image metrics](../outputs/validation_cpu/image_metrics.csv) · [Raw curves](../outputs/validation_cpu/curves.csv) · [Full CPU report](../outputs/validation_cpu/report.json)

Signed failures can reflect the local approximation, nonlinear or contextual interactions, or the distribution shift caused by replacing image regions. The recorded protocol evaluates their combined effect and does not separate those explanations. It provides a comparison on these fixtures and this fill, with neither a labeled accuracy estimate nor a general causal claim.

## Runtime and reproduction

| Saved timing or memory observation | CPU | MPS |
| --- | ---: | ---: |
| Macaw attribution with all three cuts and comparators | 1.386 s | 2.762 s |
| Six-image validation, including figure generation | 220.9 s | 79.9 s |
| Validation mean per-image attribution | 1.90 s | 1.57 s |
| Validation mean per-image perturbations | 34.47 s | 11.07 s |
| Validation process RSS high-water mark | 736.2 MiB | 661.6 MiB |
| Validation sampled GPU tensor / driver memory | — | 364.6 / 484.1 MiB |

Macaw attribution timing excludes model loading, preprocessing, the optional validation and output writes. The longer runs partly overlapped and include both loaded resolutions. GPU measurements sample allocation at operation boundaries and can miss transient peaks. An eight-image-batch MPS rerun stalled after three fixtures. The smaller batch audit completed all six in 74.3 s, kept the same sign decisions and had a maximum per-image AUC difference of $5.85\times10^{-8}$ from the recorded MPS run. [Saved CPU validation](../outputs/validation_cpu/report.json) · [Saved MPS validation](../outputs/validation_mps/report.json) · [Rerun audit](../SUBMISSION_AUDIT.md)

Use these commands from the project root after installing the pinned requirements. [Requirements](../requirements.txt)

```bash
python -m unittest discover -s tests -v
python -m vitrace.bet_cli "path/to/image.jpg" --device cpu \
  --compare-layers 8 16 --validate --output outputs/custom-verified

# Five fixtures that ship in the audited bundle
python -m vitrace.validate_cli examples/validation/*.png examples/validation/rocket.jpg \
  --device cpu --output outputs/validation-five
```

For the historical six-image run, obtain the separately sourced parrot photo in accordance with [the asset disclosure](../examples/validation/SOURCES.md), verify the hash and place it at `examples/parrots.png`. Invoke the validation command with no image arguments. On Apple Silicon with Metal access, pass `--device mps --batch-size 4` to use the audited retry configuration for the perturbation forwards. Use `--checkpoint PATH` for offline weights. The verified public checkpoint SHA-256 is `7ef9d96fcb3c82998ee753353f5424e5c5364754c6999980dfb073275c37ecf6`. [Checkpoint and environment audit](../SUBMISSION_AUDIT.md)

The current documentation adds original schematic diagrams and a chart drawn from the saved report. It retains the audited archive’s exclusions for the parrot photo and photo derivatives. [README](../README.md) · [Development log](../DEVELOPMENT_STATUS.md)
