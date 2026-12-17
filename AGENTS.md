# VITRACE

VITRACE provides single-image inspection and signed contribution estimates for CaiT XS24, plus the Phase 4 batch validation CLI.

- Use the published timm CaiT XS24 checkpoint with PyTorch in eval mode. timm 1.0.32 publishes XS24 at 384 pixels. Load the state dict at that resolution and resize its patch positional embeddings to the 224-pixel model grid with timm's bicubic resampler.
- Keep class keys in their native order. Slot zero is the class token, and slots 1–196 are row-major processed patch tokens. The 24 talking-head blocks use post-softmax mixed weights. The two class-attention blocks update the class token.
- Preserve timm's forward and release all hooks and temporary attention flags. Use the target-class logit and differentiate at the LayerScale-adjusted attention update. Keep the shared output projection bias and class self-transfer out of the spatial scores.
- Keep CPU and MPS support, single-image inputs, frozen model parameters, and a small dependency set. Use no training dataset, interpretability or Grad-CAM libraries, or attribution-time image masking.
- Preserve the Phases 1–2 CLI and its processed-token estimates. Phase 3 uses the separate `python -m vitrace.bet_cli` entry point and produces original-patch estimates.
- For BET, propagate signed patch embeddings through the observed-state affine prefix in source chunks. Keep learned positions and affine biases in one non-image origin. Contract each source exactly once against the true target-logit gradient at the selected cut. Keep the rollout baseline unsigned and report meeting-layer sensitivity.
- Phase 4 may perturb pixels only after attribution. Keep the clean adapted-model target, fill, and patch budgets fixed across methods. Integrate target probabilities over actual patch fractions, and report signed logit changes on matched eligible images. Use the original checkpoint geometry for the 384-pixel control.
- Keep the project CLI-only. State the limits of local attribution, including the frozen prefix operators and the difference between reconstruction accuracy and attribution accuracy.
- Run `python -m unittest discover -s tests -v` and the pretrained CLI checks documented in [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md) after changes to model capture or scoring.
