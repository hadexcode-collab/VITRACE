import unittest
from types import SimpleNamespace

import torch

from vitrace.evaluation import (
    PatchEvaluation, TargetValues, changed_regions, patch_counts, patch_order, probability_auc,
)
from vitrace.validate_cli import summarize_methods


class PatchEvaluationTests(unittest.TestCase):
    def test_auc_uses_actual_patch_counts_and_endpoints(self):
        counts = (0, 1, 4)
        self.assertAlmostEqual(probability_auc(counts, (1.0, 0.8, 0.0), 4), 0.525)
        self.assertAlmostEqual(probability_auc(counts, (0.0, 0.2, 1.0), 4), 0.475)
        with self.assertRaises(ValueError):
            probability_auc((1, 4), (0.5, 0.1), 4)
        with self.assertRaises(ValueError):
            probability_auc((0, 4), (1.1, 0.1), 4)
        self.assertEqual(patch_counts(196)[:5], (0, 10, 20, 29, 39))

    def test_mask_geometry_and_deletion_insertion_are_complementary(self):
        order = torch.tensor([2, 0, 1, 3])
        regions = changed_regions(order, [0, 1, 2, 4], (2, 2), (2, 2), torch.device("cpu"))
        self.assertEqual(regions.flatten(1).sum(dim=1).tolist(), [0, 4, 8, 16])
        self.assertTrue(regions[1, 0, 2:, :2].all())
        self.assertFalse(regions[1, 0, :2].any())
        self.assertTrue((regions[1:] | ~regions[:-1]).all())

        class ToyModel(torch.nn.Module):
            patch_embed = SimpleNamespace(grid_size=(4, 5), patch_size=(2, 2))

            def forward(self, image):
                logit = image.sum(dim=(1, 2, 3))
                return torch.stack((logit, torch.zeros_like(logit)), dim=-1)

        model = ToyModel()
        image = torch.arange(80).float().reshape(1, 1, 8, 10).div(80)
        original = image.clone()
        evaluation = PatchEvaluation(model, image, 0, model(image), batch_size=3)
        order = torch.arange(20)
        deleted, inserted = evaluation.curve(order, insertion=False), evaluation.curve(order, insertion=True)
        self.assertEqual((deleted[0], deleted[-1]), (inserted[-1], inserted[0]))
        for d, i in zip(deleted, inserted, strict=True):
            self.assertAlmostEqual(d.logit + i.logit, evaluation.clean.logit, places=4)
        torch.testing.assert_close(image, original, atol=0, rtol=0)

    def test_signed_budgets_skip_ineligible_sets_and_measure_correct_logit_directions(self):
        evaluation = object.__new__(PatchEvaluation)
        evaluation.clean = TargetValues(10.0, 0.9)
        evaluation.counts = patch_counts(196)

        def negative(order, counts, *, insertion):
            self.assertFalse(insertion)
            self.assertEqual(counts, (10,))
            self.assertEqual(order[:10].tolist(), list(range(185, 195)))
            return [TargetValues(13.0, 0.95)]

        evaluation.evaluate = negative
        scores = torch.zeros(196)
        scores[:25] = 1
        scores[185:195] = -1
        deletion = [TargetValues(8.0, 0.8)] * len(evaluation.counts)
        outcome = evaluation.directional(scores, deletion)
        self.assertEqual(outcome["positive_drop"], {10: 2.0, 20: 2.0, 39: None})
        self.assertEqual(outcome["negative_rise"], {10: 3.0, 20: None, 39: None})
        self.assertEqual(patch_order(scores)[:5].tolist(), [0, 1, 2, 3, 4])

    def test_signed_aggregate_pairs_the_same_images_across_methods(self):
        configs = {
            "bet_8": (1, 1), "bet_12": (2, 99), "bet_16": (1, 1),
            "gradient_input": (1, None), "random": (0.5, -999),
        }
        records, curves = [], []
        for i in range(2):
            methods = {key: {"positive_drop": {k: 1 for k in (10, 20, 39)},
                             "negative_rise": {k: vals[i] for k in (10, 20, 39)},
                             "deletion_auc": 0.5, "insertion_auc": 0.5}
                       for key, vals in configs.items()}
            records.append({"methods": methods})
            curves.append({key: {"deletion": [TargetValues(0, 0.5)], "insertion": [TargetValues(0, 0.5)]}
                           for key in configs})
        means = summarize_methods(records, curves)
        metric = means["bet_12"]["negative_rise"][20]
        self.assertEqual((metric["matched_images"], metric["mean"], metric["paired_delta_vs_random_mean"]),
                         (1, 2, 1.5))
        self.assertEqual(means["random"]["negative_rise"][20]["mean"], 0.5)


if __name__ == "__main__":
    unittest.main()
