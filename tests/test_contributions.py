import unittest
from types import SimpleNamespace

import torch
from PIL import Image

from vitrace.contributions import class_contributions, contribution_grid
from vitrace.inspection import AttentionTrace
from vitrace.outputs import write_overlay


class ContributionTests(unittest.TestCase):
    def setUp(self):
        self.layer = AttentionTrace(
            attention=torch.tensor([[[[0.2, 0.3, 0.5]], [[0.4, 0.5, 0.1]]]], dtype=torch.float64),
            values=torch.tensor([[[[1.0], [-2.0], [3.0]], [[4.0], [1.0], [-5.0]]]], dtype=torch.float64),
            residual_update=torch.tensor([[[-0.3, -1.75]]], dtype=torch.float64),
            residual_gradient=torch.tensor([[[2.0, -1.0]]], dtype=torch.float64),
            gamma_attention=torch.tensor([0.5, -2.0], dtype=torch.float64),
            gamma_mlp=torch.ones(2, dtype=torch.float64),
            projection_weight=torch.tensor([[1.0, -2.0], [3.0, 0.25]], dtype=torch.float64),
            projection_bias=torch.tensor([2.0, -3.0], dtype=torch.float64),
        )

    def test_weighted_values_projection_and_signed_scores(self):
        result = class_contributions(self.layer)
        expected_weighted = torch.tensor([[[[0.2], [-0.6], [1.5]], [[1.6], [0.5], [-0.5]]]], dtype=torch.float64)
        expected_transfers = torch.tensor([[[-1.5, -2.0], [-0.8, 3.35], [1.25, -8.75]]], dtype=torch.float64)
        expected_scores = torch.tensor([[-1.0, -4.95, 11.25]], dtype=torch.float64)
        torch.testing.assert_close(result.weighted_values, expected_weighted)
        torch.testing.assert_close(result.transfers, expected_transfers)
        torch.testing.assert_close(result.scores, expected_scores)
        torch.testing.assert_close(result.bias_transfer, torch.tensor([1.0, 6.0], dtype=torch.float64))

    def test_grid_uses_both_layers_excluding_class_self(self):
        first = class_contributions(self.layer)
        second = SimpleNamespace(scores=torch.tensor([[90.0, 1.0, -2.0]], dtype=torch.float64))
        inspection = SimpleNamespace(architecture={"grid": [1, 2]})
        torch.testing.assert_close(
            contribution_grid(inspection, [first, second]),
            torch.tensor([[-3.95, 9.25]], dtype=torch.float64),
        )

    def test_gradient_is_directional_derivative_at_scaled_residual(self):
        result = class_contributions(self.layer)
        direction = result.transfers[:, 2:3, :]
        point = self.layer.residual_update.clone().requires_grad_()
        # Choose a nonlinear scalar with the desired local gradient at point.
        linear_term = self.layer.residual_gradient - 2 * point.detach()

        def logit(update):
            return (update.square() + linear_term * update).sum()

        eps = 1e-4
        observed = (logit(point + eps * direction) - logit(point - eps * direction)) / (2 * eps)
        torch.testing.assert_close(observed, result.scores[0, 2], atol=1e-9, rtol=1e-9)

    def test_overlay_signs_and_zero_score(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        crop = Image.new("RGB", (6, 2), (128, 128, 128))
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "overlay.png"
            write_overlay(crop, torch.tensor([[1.0, 0.0, -1.0]]), path)
            with Image.open(path) as overlay:
                positive, zero, negative = [overlay.getpixel((x, 0)) for x in (0, 2, 4)]
                self.assertGreater(positive[0], positive[2])
                self.assertEqual(zero, (128, 128, 128))
                self.assertGreater(negative[2], negative[0])
            write_overlay(crop, torch.zeros(1, 3), path)
            with Image.open(path) as overlay:
                self.assertEqual(overlay.tobytes(), crop.tobytes())


if __name__ == "__main__":
    unittest.main()
