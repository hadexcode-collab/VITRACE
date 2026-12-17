"""Observed-state affine provenance and true suffix sensitivity for CaiT."""

from contextlib import ExitStack
from dataclasses import dataclass
from math import sqrt
from time import perf_counter

import torch
from timm.models.cait import Cait, LayerScaleBlock
from torch import Tensor, nn
from torch.nn.functional import linear

from .inspection import verify_architecture


@dataclass
class Observations:
    logits: Tensor
    target: int
    image_patch_signal: Tensor
    states: list[Tensor]
    gradients: dict[int, Tensor]
    patch_attention: list[Tensor]
    class_attention: list[Tensor]
    blocks: list["FrozenBlock"]
    timings: dict


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def _norm_scale(norm: nn.LayerNorm, state: Tensor) -> Tensor:
    centered = state - state.mean(dim=-1, keepdim=True)
    return norm.weight * (centered.square().mean(dim=-1, keepdim=True) + norm.eps).rsqrt()


def _normalize(signal: Tensor, scale: Tensor, bias: Tensor, constant_origin: bool):
    centered = signal - signal.mean(dim=-1, keepdim=True)
    result = centered * scale
    return result + bias if constant_origin else result


@dataclass
class FrozenBlock:
    block: LayerScaleBlock
    attention: Tensor             # head, receiver, sender, after the signed head mix
    first_scale: Tensor            # one frozen LayerNorm scale per token and channel
    second_scale: Tensor
    gelu_gate: Tensor              # one frozen gate per token and hidden MLP channel

    def propagate(self, signal: Tensor, constant_origin: bool = False) -> Tensor:
        """Transport a batch of source tensors through one affine surrogate block."""
        block = self.block
        origins, tokens, channels = signal.shape
        heads = self.attention.shape[0]
        head_dim = channels // heads
        attn = block.attn
        before_attn = _normalize(signal, self.first_scale, block.norm1.bias, constant_origin)
        value_bias = attn.qkv.bias[-channels:] if constant_origin else None
        values = linear(before_attn, attn.qkv.weight[-channels:], value_bias)
        # Pack origins into the RHS width so each head matrix is read once.
        packed = values.reshape(origins, tokens, heads, head_dim).permute(2, 1, 0, 3)
        mixed = self.attention @ packed.reshape(heads, tokens, origins * head_dim)
        merged = mixed.reshape(heads, tokens, origins, head_dim).permute(2, 1, 0, 3)
        projected = linear(merged.reshape(origins, tokens, channels), attn.proj.weight,
                           attn.proj.bias if constant_origin else None)
        after_attn = signal + block.gamma_1 * projected
        before_mlp = _normalize(after_attn, self.second_scale, block.norm2.bias, constant_origin)
        mlp = block.mlp
        hidden = linear(before_mlp, mlp.fc1.weight, mlp.fc1.bias if constant_origin else None)
        update = linear(self.gelu_gate * hidden, mlp.fc2.weight,
                        mlp.fc2.bias if constant_origin else None)
        return after_attn + block.gamma_2 * update


def observe(model: Cait, image: Tensor, meetings: tuple[int, ...], target: int | None,
            sample_memory) -> tuple[Observations, Tensor]:
    """Read the frozen prefix operators and all requested gradients in one pass pair."""
    architecture = verify_architecture(model)
    if model.training or model.grad_checkpointing or image.shape != (1, 3, 224, 224):
        raise ValueError("BET requires an eval-mode CaiT and one preprocessed 224×224 image.")
    if image.dtype != torch.float32 or any(p.requires_grad or p.dtype != image.dtype for p in model.parameters()):
        raise ValueError("BET requires a frozen float32 model and input.")
    if not meetings or not all(1 <= cut <= architecture["patch_blocks"] for cut in meetings):
        raise ValueError("Meeting layers must be between 1 and 24.")
    if target is not None and not 0 <= target < architecture["classes"]:
        raise ValueError("The target class index must be between 0 and 999.")

    depth = max(meetings)
    if not isinstance(model.patch_embed.norm, nn.Identity) or model.patch_embed.proj.bias is None:
        raise RuntimeError("Expected CaiT's affine patch embedding.")
    blocks = list(model.blocks)
    for block in blocks[:depth]:
        mlp = block.mlp
        if (not isinstance(mlp.act, nn.GELU) or mlp.act.approximate != "none"
                or not isinstance(mlp.norm, nn.Identity) or block.attn.qkv.bias is None):
            raise RuntimeError("Expected CaiT's exact GELU MLP and affine value projection.")

    observations = [{} for _ in blocks]
    classes = [{} for _ in model.blocks_token_only]
    embedding = {}
    live_meetings = {}
    device = image.device

    def output(module, callback):
        def read(_module, _args, value):
            callback(value)
        stack.callback(module.register_forward_hook(read).remove)

    def input_to(module, callback):
        def read(_module, args):
            callback(args[0].detach())
        stack.callback(module.register_forward_pre_hook(read).remove)

    sample_memory()
    _sync(device)
    start = perf_counter()
    with ExitStack() as stack, torch.enable_grad():
        output(model.patch_embed, lambda value: embedding.update(patches=value.detach()[0]))
        for index, (block, saved) in enumerate(zip(blocks, observations, strict=True), 1):
            input_to(block.attn.proj_w, lambda x, saved=saved: saved.update(rollout=x[0].mean(dim=-1)))
            if index > depth:
                continue

            def save_state(x, index=index, saved=saved):
                saved["state"] = x.detach()[0]
                if index in meetings:
                    live_meetings[index] = x

            output(block, save_state)
            output(block.attn.attn_drop, lambda x, saved=saved: saved.update(attention=x.detach()[0]))
            input_to(block.norm1, lambda x, saved=saved: saved.update(before_attn=x[0]))
            input_to(block.norm2, lambda x, saved=saved: saved.update(before_mlp=x[0]))
            input_to(block.mlp.act, lambda x, saved=saved: saved.update(hidden=x[0]))

        for block, saved in zip(model.blocks_token_only, classes, strict=True):
            attn = block.attn
            stack.callback(setattr, attn, "fused_attn", attn.fused_attn)
            attn.fused_attn = False
            output(attn.attn_drop, lambda x, saved=saved: saved.update(rollout=x.detach()[0].mean(dim=0)[0]))

        source = image.detach().requires_grad_(True)
        logits = model(source)
        target = int(logits.argmax().item()) if target is None else target
        _sync(device)
        forward_end = perf_counter()
        sample_memory()
        gradients = torch.autograd.grad(logits[0, target], [source, *(live_meetings[m] for m in meetings)])
        _sync(device)
        backward_end = perf_counter()
        sample_memory()

    image_patches = embedding["patches"] - model.patch_embed.proj.bias.detach()
    frozen = [
        FrozenBlock(block, saved["attention"], _norm_scale(block.norm1, saved["before_attn"]),
                    _norm_scale(block.norm2, saved["before_mlp"]), torch.erfc(-saved["hidden"] / sqrt(2)) * 0.5)
        for block, saved in zip(blocks[:depth], observations[:depth], strict=True)
    ]
    return Observations(
        logits.detach(), target, image_patches,
        [saved["state"] for saved in observations[:depth]],
        {m: grad.detach()[0] for m, grad in zip(meetings, gradients[1:], strict=True)},
        [saved["rollout"] for saved in observations], [saved["rollout"] for saved in classes],
        frozen, {"forward_seconds": forward_end - start, "backward_seconds": backward_end - forward_end},
    ), gradients[0].detach()


def initial_origins(patch_signal: Tensor, start: int, stop: int) -> Tensor:
    """Sparse input origins, realized only for the current chunk."""
    rows = torch.arange(stop - start, device=patch_signal.device)
    patches = rows + start
    origins = patch_signal.new_zeros((stop - start, *patch_signal.shape))
    origins[rows, patches] = patch_signal[patches]
    return origins


def contract(signal: Tensor, gradient: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    weighted = signal * gradient
    dims = (-2, -1)
    return weighted.sum(dim=dims), weighted.clamp_min(0).sum(dim=dims), weighted.clamp_max(0).sum(dim=dims)


@dataclass
class MeetingResult:
    scores: Tensor
    positive: Tensor
    negative: Tensor
    background_score: float
    state_dot_gradient: float
    contraction_abs_error: float


@torch.no_grad()
def trace_origins(observed: Observations, background: Tensor, chunk_size: int,
                  sample_memory) -> tuple[dict[int, MeetingResult], list[float]]:
    """Stream independent origins forward and contract each at the selected cuts."""
    if chunk_size < 1:
        raise ValueError("Origin chunk size must be positive.")
    n_patches = observed.image_patch_signal.shape[0]
    merged = [torch.zeros_like(state) for state in observed.states]
    contractions = {cut: [] for cut in observed.gradients}
    background_scores = {}

    for start in range(0, n_patches, chunk_size):
        stop = min(start + chunk_size, n_patches)
        signal = initial_origins(observed.image_patch_signal, start, stop)
        for layer, block in enumerate(observed.blocks, 1):
            signal = block.propagate(signal)
            merged[layer - 1].add_(signal.sum(dim=0))
            if layer in contractions:
                contractions[layer].append(torch.stack(contract(signal, observed.gradients[layer])))
        sample_memory()

    signal = background.unsqueeze(0)
    for layer, block in enumerate(observed.blocks, 1):
        signal = block.propagate(signal, constant_origin=True)
        merged[layer - 1].add_(signal[0])
        if layer in contractions:
            background_scores[layer] = contract(signal, observed.gradients[layer])[0][0]

    reconstruction_errors = []
    for restored, state in zip(merged, observed.states, strict=True):
        torch.testing.assert_close(restored, state, atol=3e-3, rtol=5e-4)
        reconstruction_errors.append((restored - state).abs().max().item())

    meetings = {}
    for layer, chunks in contractions.items():
        scores, positive, negative = torch.cat(chunks, dim=-1).cpu().double()
        torch.testing.assert_close(scores, positive + negative, atol=3e-5, rtol=5e-4)
        background_score = background_scores[layer].item()
        expected = (observed.states[layer - 1] * observed.gradients[layer]).sum().item()
        actual = scores.sum().item() + background_score
        torch.testing.assert_close(actual, expected, atol=3e-3, rtol=5e-4)
        meetings[layer] = MeetingResult(scores, positive, negative, background_score,
                                        expected, abs(actual - expected))
    return meetings, reconstruction_errors


@torch.no_grad()
def validate_direction(model: Cait, observed: Observations, layer: int, result: MeetingResult) -> list[dict]:
    """Check one origin vector against the native suffix at two step sizes."""
    origin = int(result.scores.abs().argmax().item())
    signal = initial_origins(observed.image_patch_signal, origin, origin + 1)
    for block in observed.blocks[:layer]:
        signal = block.propagate(signal)

    def logit(state: Tensor) -> float:
        for block in list(model.blocks)[layer:]:
            state = block(state)
        return model.forward_head(model.norm(model.forward_cls(state)))[0, observed.target].item()

    expected = result.scores[origin].item()
    checks = []
    for step in (0.005, 0.0025):
        state = observed.states[layer - 1].unsqueeze(0)
        central = (logit(state + step * signal) - logit(state - step * signal)) / (2 * step)
        torch.testing.assert_close(central, expected, atol=2e-3, rtol=5e-3)
        checks.append({"patch_index": origin, "step": step, "dot_product": expected,
                       "central_difference": central, "absolute_error": abs(central - expected)})
    return checks
