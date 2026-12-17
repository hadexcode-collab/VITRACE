import unittest
from math import sqrt

import torch
from timm.models.cait import LayerScaleBlock

from vitrace.bet import FrozenBlock, Observations, _norm_scale, contract, initial_origins, trace_origins
from vitrace.bet_baselines import attention_rollout, compare_maps, gradient_times_input


class BetTests(unittest.TestCase):
    def test_affine_origins_reconstruct_a_native_signed_block_for_multiple_chunk_sizes(self):
        torch.manual_seed(7)
        block = LayerScaleBlock(dim=4, num_heads=2, mlp_ratio=2, qkv_bias=True,
                                init_values=0.5).double().eval().requires_grad_(False)
        x = torch.randn(3, 4, dtype=torch.float64)
        position_and_bias = torch.randn_like(x) * 0.25
        observed = x + position_and_bias
        captures = {}

        def capture(name, value):
            captures[name] = value[0]

        handles = [
            block.attn.attn_drop.register_forward_hook(lambda _m, _args, out: capture("a", out)),
            block.norm2.register_forward_pre_hook(lambda _m, args: capture("y", args[0])),
            block.mlp.act.register_forward_pre_hook(lambda _m, args: capture("h", args[0])),
        ]
        try:
            actual = block(observed.unsqueeze(0))[0]
        finally:
            for handle in handles:
                handle.remove()

        frozen = FrozenBlock(block, captures["a"], _norm_scale(block.norm1, observed),
                             _norm_scale(block.norm2, captures["y"]),
                             0.5 * torch.erfc(-captures["h"] / sqrt(2)))
        gradient = torch.randn_like(actual)
        obs = Observations(torch.empty(0), 0, x, [actual], {1: gradient}, [], [], [frozen], {})
        one, errors = trace_origins(obs, position_and_bias, 1, lambda: None)
        all_at_once, _ = trace_origins(obs, position_and_bias, 3, lambda: None)
        self.assertLess(max(errors), 1e-12)
        torch.testing.assert_close(one[1].scores, all_at_once[1].scores, rtol=1e-12, atol=1e-12)
        full = initial_origins(x, 0, 3)
        image_parts = frozen.propagate(full)
        background = frozen.propagate(position_and_bias.unsqueeze(0), constant_origin=True)[0]
        torch.testing.assert_close(image_parts.sum(dim=0) + background, actual, rtol=1e-12, atol=1e-12)
        # An origin can reach other tokens. A frozen map fits this observation while
        # predicting a different direction than differentiation through native gates.
        self.assertGreater(image_parts[0, 1:].abs().sum().item(), 1e-3)
        native_input = observed.clone().requires_grad_()
        native_gradient, = torch.autograd.grad(
            (block(native_input.unsqueeze(0))[0] * gradient).sum(), native_input,
        )
        self.assertGreater((one[1].scores - (native_gradient * x).sum(dim=1)).abs().max().item(), 1e-3)

    def test_contraction_preserves_negative_and_cancelled_components(self):
        signals = torch.tensor([[[3., -2.], [-1., 2.]], [[2., -2.], [4., -4.]]])
        gradient = torch.tensor([[1., 2.], [2., 1.]])
        score, positive, negative = contract(signals, gradient)
        torch.testing.assert_close(score, torch.tensor([-1., 2.]))
        torch.testing.assert_close(positive, torch.tensor([5., 10.]))
        torch.testing.assert_close(negative, torch.tensor([-6., -8.]))
        cancelled, positive, negative = contract(torch.tensor([[[5., -5.]]]), torch.ones(1, 2))
        self.assertEqual((cancelled.item(), positive.item(), negative.item()), (0, 5, -5))

    def test_rollout_composes_patch_and_both_class_blocks(self):
        patch = [torch.tensor([[0.0, 1.0], [1.0, 0.0]])]
        classes = [torch.tensor([0., 1., 0.]), torch.tensor([0., 0., 1.])]
        scores, self_mass = attention_rollout(patch, classes)
        torch.testing.assert_close(scores, torch.tensor([0.375, 0.375]))
        self.assertEqual(self_mass.item(), 0.25)

    def test_pixel_gradient_grouping_and_rank_ties(self):
        image = torch.arange(8.).reshape(1, 1, 2, 4)
        scores = gradient_times_input(image, torch.ones_like(image), (2, 2))
        torch.testing.assert_close(scores, torch.tensor([10., 18.]))
        a = torch.tensor([-4., 1., 1.])
        b = torch.tensor([4., 1., 1.])
        result = compare_maps(a, b, signed=True)
        self.assertAlmostEqual(result["magnitude_spearman"], 1)
        self.assertAlmostEqual(result["signed_spearman"], -1)
        self.assertAlmostEqual(result["sign_agreement"], 2 / 3)
        self.assertIsNone(compare_maps(torch.zeros_like(a), b, signed=True)["magnitude_spearman"])


if __name__ == "__main__":
    unittest.main()
