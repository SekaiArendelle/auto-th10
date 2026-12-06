import unittest

import torch

from training.rl import ActorCritic, ModelSpec, imitation_loss, update_imitation
from training.rl.imitation import ImitationMetrics


class ImitationLossTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = ActorCritic(ModelSpec(4, hidden_sizes=(8,)))
        self.observations = torch.randn((6, 4))
        self.labels = torch.tensor(
            ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 1))
        )

    def test_loss_has_independently_visible_terms(self) -> None:
        losses = imitation_loss(self.model, self.observations, self.labels)

        self.assertAlmostEqual(
            losses.total.item(),
            losses.movement.item() + losses.bomb.item(),
            places=6,
        )
        self.assertGreater(losses.movement.item(), 0.0)
        self.assertGreater(losses.bomb.item(), 0.0)

    def test_an_update_changes_model_parameters(self) -> None:
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        before = [parameter.detach().clone() for parameter in self.model.parameters()]

        metrics = update_imitation(
            self.model, optimizer, self.observations, self.labels
        )

        self.assertGreater(metrics.total, 0.0)
        self.assertGreaterEqual(metrics.safe_movement_accuracy, metrics.movement_accuracy)
        self.assertTrue(
            any(
                not torch.equal(old, new)
                for old, new in zip(before, self.model.parameters())
            )
        )

    def test_metrics_separate_bomb_precision_recall_and_nontrivial_safety(self) -> None:
        model = ActorCritic(ModelSpec(6, hidden_sizes=()))
        movement_predictions = (0, 2, 4, 0, 3, 5)
        bomb_predictions = (1, 0, 0, 0, 0, 1)
        labels = torch.tensor(((0, 0), (1, 1), (2, 1), (3, 0), (4, 0), (5, 1)))
        with torch.no_grad():
            model.movement_head.weight.zero_()
            model.movement_head.bias.zero_()
            model.bomb_head.weight.zero_()
            model.bomb_head.bias.zero_()
            for index in range(6):
                model.movement_head.weight[movement_predictions[index], index] = 5.0
                model.bomb_head.weight[bomb_predictions[index], index] = 5.0
        safe = torch.zeros((6, 17), dtype=torch.bool)
        safe.scatter_(1, labels[:, :1], True)
        safe[0] = True
        safe[3] = True
        safe[1, 2] = True
        safe[4, 3] = True

        metrics = update_imitation(
            model, torch.optim.SGD(model.parameters(), lr=0.0), torch.eye(6), labels,
            teacher_safe_movements=safe,
        )

        self.assertAlmostEqual(metrics.movement_accuracy, 2 / 6)
        self.assertAlmostEqual(metrics.safe_movement_accuracy, 5 / 6)
        self.assertAlmostEqual(metrics.nontrivial_safe_movement_accuracy, 3 / 4)
        self.assertAlmostEqual(metrics.bomb_accuracy, 3 / 6)
        self.assertAlmostEqual(metrics.bomb_precision, 1 / 2)
        self.assertAlmostEqual(metrics.bomb_recall, 1 / 3)

    def test_missing_positive_labels_and_trivial_safe_sets_are_undefined(self) -> None:
        labels = self.labels.clone()
        labels[:, 1] = 0
        safe = torch.ones((6, 17), dtype=torch.bool)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.0)
        with torch.no_grad():
            self.model.bomb_head.weight.zero_()
            self.model.bomb_head.bias.copy_(torch.tensor((5.0, -5.0)))

        metrics = update_imitation(
            self.model, optimizer, self.observations, labels,
            teacher_safe_movements=safe,
        )
        self.assertIsNone(metrics.bomb_recall)
        self.assertIsNone(metrics.bomb_precision)
        self.assertIsNone(metrics.nontrivial_safe_movement_accuracy)
        self.assertEqual(metrics.safe_movement_accuracy, 1.0)

        with torch.no_grad():
            self.model.bomb_head.bias.copy_(torch.tensor((-5.0, 5.0)))
        false_bombs = update_imitation(
            self.model, optimizer, self.observations, labels
        )
        self.assertIsNone(false_bombs.bomb_recall)
        self.assertEqual(false_bombs.bomb_precision, 0.0)
        self.assertIsNone(false_bombs.nontrivial_safe_movement_accuracy)

    def test_ignoring_all_bomb_labels_has_zero_recall_and_undefined_precision(self) -> None:
        with torch.no_grad():
            self.model.bomb_head.weight.zero_()
            self.model.bomb_head.bias.copy_(torch.tensor((5.0, -5.0)))
        metrics = update_imitation(
            self.model, torch.optim.SGD(self.model.parameters(), lr=0.0),
            self.observations, self.labels,
        )
        self.assertEqual(metrics.bomb_recall, 0.0)
        self.assertIsNone(metrics.bomb_precision)
        self.assertAlmostEqual(metrics.bomb_accuracy, 5 / 6)

    def test_existing_positional_metric_construction_remains_valid(self) -> None:
        metrics = ImitationMetrics(1.0, 0.5, 0.1, 0.4, 0.5, 0.8, 0.9)
        self.assertIsNone(metrics.bomb_precision)
        self.assertIsNone(metrics.bomb_recall)
        self.assertIsNone(metrics.nontrivial_safe_movement_accuracy)

    def test_invalid_weights_and_label_shapes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            imitation_loss(
                self.model,
                self.observations,
                self.labels,
                bomb_positive_weight=0.0,
            )
        with self.assertRaises(ValueError):
            imitation_loss(
                self.model, self.observations, torch.zeros((6, 1), dtype=torch.long)
            )

    def test_safe_set_loss_accepts_every_safe_action(self) -> None:
        targets = torch.zeros((6, 17), dtype=torch.bool)
        targets[:, 0] = True
        targets[:, 1] = True
        targets.scatter_(1, self.labels[:, :1], True)

        losses = imitation_loss(
            self.model,
            self.observations,
            self.labels,
            teacher_safe_movements=targets,
        )

        self.assertGreater(losses.movement.item(), 0.0)
        self.assertGreater(losses.safe_movement.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
