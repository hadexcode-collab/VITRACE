"""Read live CaiT tensors from timm without replacing its forward implementation."""

from contextlib import ExitStack
from dataclasses import dataclass

import torch
from timm.models.cait import Cait, ClassAttn, TalkingHeadAttn
from torch import Tensor


@dataclass
class AttentionTrace:
    attention: Tensor
    values: Tensor
    residual_update: Tensor
    residual_gradient: Tensor
    gamma_attention: Tensor
    gamma_mlp: Tensor
    projection_weight: Tensor
    projection_bias: Tensor


@dataclass
class Inspection:
    architecture: dict
    logits: Tensor
    baseline_logits: Tensor
    restored_logits: Tensor
    target: int
    patch_embeddings: Tensor
    patch_embedding_gradient: Tensor
    processed_patches: Tensor
    processed_patch_gradient: Tensor
    patch_layers: list[AttentionTrace]
    class_layers: list[AttentionTrace]


def verify_architecture(model: Cait) -> dict:
    patch_blocks = model.blocks
    class_blocks = model.blocks_token_only
    facts = {
        "image_size": list(model.patch_embed.img_size),
        "patch_size": list(model.patch_embed.patch_size),
        "grid": list(model.patch_embed.grid_size),
        "patch_count": model.patch_embed.num_patches,
        "embedding_dim": model.embed_dim,
        "patch_blocks": len(patch_blocks),
        "class_blocks": len(class_blocks),
        "heads": patch_blocks[0].attn.num_heads,
        "classes": model.num_classes,
    }
    expected = {
        "image_size": [224, 224], "patch_size": [16, 16], "grid": [14, 14],
        "patch_count": 196, "embedding_dim": 288, "patch_blocks": 24,
        "class_blocks": 2, "heads": 6, "classes": 1000,
    }
    block_types = (
        all(isinstance(block.attn, TalkingHeadAttn) for block in patch_blocks)
        and all(isinstance(block.attn, ClassAttn) for block in class_blocks)
    )
    if facts != expected or not block_types or model.global_pool != "token":
        raise RuntimeError(f"Unexpected CaiT XS24 architecture: {facts}")
    if any(block.attn.num_heads != facts["heads"] for block in [*patch_blocks, *class_blocks]):
        raise RuntimeError("CaiT attention head counts differ between blocks.")
    facts["head_dim"] = model.embed_dim // facts["heads"]
    facts["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    return facts


def _capture_output(stack, module, capture, name):
    def save(_module, _args, output):
        capture[name] = output

    stack.callback(module.register_forward_hook(save).remove)


def _capture_attention(stack, block, class_only):
    capture = {}
    attn = block.attn
    if class_only:
        # Fused SDPA does not expose its weights. Restore the original flag at exit.
        stack.callback(setattr, attn, "fused_attn", attn.fused_attn)
        attn.fused_attn = False
    _capture_output(stack, attn.attn_drop, capture, "attention")
    _capture_output(stack, attn.v if class_only else attn.qkv, capture, "projection")

    def save_attention_residual(_module, args):
        # timm calls this module first for attention and then for the MLP.
        capture.setdefault("residual", args[0])

    stack.callback(block.drop_path.register_forward_pre_hook(save_attention_residual).remove)
    return capture


def _layer_trace(block, capture, gradient, query_count, key_count):
    projected = capture["projection"].detach()
    if isinstance(block.attn, TalkingHeadAttn):
        projected = projected.chunk(3, dim=-1)[2]
    values = projected.reshape(1, key_count, 6, 48).permute(0, 2, 1, 3).contiguous()
    attention = capture["attention"].detach()
    update = capture["residual"].detach()
    if (
        attention.shape != (1, 6, query_count, key_count)
        or update.shape != (1, query_count, 288)
        or gradient.shape != update.shape
    ):
        raise RuntimeError("Captured CaiT attention or residual has unexpected dimensions.")
    return AttentionTrace(
        attention, values, update, gradient.detach(),
        block.gamma_1.detach(), block.gamma_2.detach(),
        block.attn.proj.weight.detach(), block.attn.proj.bias.detach(),
    )


def inspect(model: Cait, image: Tensor, target: int | None = None) -> Inspection:
    architecture = verify_architecture(model)
    if model.training or image.shape != (1, 3, 224, 224):
        raise ValueError("Inspection requires an eval-mode model and one preprocessed 224×224 image.")
    if target is not None and not 0 <= target < architecture["classes"]:
        raise ValueError("The target class index must be between 0 and 999.")
    with torch.no_grad():
        baseline = model(image)
    target = int(baseline.argmax(dim=-1).item()) if target is None else target

    blocks = [*model.blocks, *model.blocks_token_only]
    split = len(model.blocks)
    tokens = {}
    with ExitStack() as stack, torch.enable_grad():
        _capture_output(stack, model.patch_embed, tokens, "patch_embeddings")
        _capture_output(stack, model.blocks, tokens, "processed_patches")
        captures = [
            _capture_attention(stack, block, index >= split)
            for index, block in enumerate(blocks)
        ]
        logits = model(image.detach().requires_grad_(True))
        patch_embeddings = tokens["patch_embeddings"]
        processed_patches = tokens["processed_patches"]
        gradients = torch.autograd.grad(
            logits[0, target],
            [patch_embeddings, processed_patches, *(item["residual"] for item in captures)],
        )

    with torch.no_grad():
        restored = model(image)
    if logits.shape != (1, 1000) or any(
        tensor.shape != (1, 196, 288) for tensor in (patch_embeddings, processed_patches)
    ):
        raise RuntimeError("Captured logits or patch embeddings have unexpected dimensions.")
    for comparison in (logits.detach(), restored):
        torch.testing.assert_close(comparison, baseline, rtol=2e-4, atol=2e-4)
        if comparison.argmax().item() != baseline.argmax().item():
            raise RuntimeError("The model prediction changed during inspection.")
    layers = [
        _layer_trace(block, capture, gradient, *((196, 196) if index < split else (1, 197)))
        for index, (block, capture, gradient) in enumerate(zip(blocks, captures, gradients[2:]))
    ]
    return Inspection(
        architecture, logits.detach(), baseline, restored, target,
        patch_embeddings.detach(), gradients[0].detach(),
        processed_patches.detach(), gradients[1].detach(),
        layers[:split], layers[split:],
    )
