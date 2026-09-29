import unittest

import numpy as np
import torch

from training.rl import ActorCritic, FeatureSpec, ModelSpec


class ModelSpecTests(unittest.TestCase):
    def test_sizes_must_be_positive_integers(self) -> None:
        with self.assertRaises(ValueError):
            ModelSpec(0)
        with self.assertRaises(TypeError):
            ModelSpec(True)
        with self.assertRaises(ValueError):
            ModelSpec(4, hidden_sizes=(0,))


class ActorCriticTests(unittest.TestCase):
    def test_entity_attention_is_permutation_invariant_within_a_type(self) -> None:
        features = FeatureSpec(
            max_enemies=0, max_bullets=2, max_lasers=0, max_resources=0
        )
        spec = ModelSpec(
            features.size,
            hidden_sizes=(8,),
            architecture="entity_attention",
            global_size=features.global_size,
            entity_layout=features.entity_layout,
            entity_size=16,
            attention_heads=4,
            attention_queries=2,
        )
        model = ActorCritic(spec)
        first = torch.zeros(features.size)
        offset = features.global_size
        first[offset : offset + features.bullet_size] = torch.arange(
            features.bullet_size
        )
        first[offset + features.bullet_size : offset + 2 * features.bullet_size] = (
            torch.arange(features.bullet_size) + 20
        )
        first[offset + features.bullet_size - 1] = 1.0
        first[offset + 2 * features.bullet_size - 1] = 1.0
        second = first.clone()
        second[offset : offset + features.bullet_size] = first[
            offset + features.bullet_size : offset + 2 * features.bullet_size
        ]
        second[offset + features.bullet_size : offset + 2 * features.bullet_size] = (
            first[offset : offset + features.bullet_size]
        )

        left = model(first)
        right = model(second)

        self.assertTrue(torch.allclose(left.movement_logits, right.movement_logits))
        self.assertTrue(torch.allclose(left.bomb_logits, right.bomb_logits))
        self.assertTrue(torch.allclose(left.value, right.value))

    def test_forward_has_two_action_heads_and_one_value(self) -> None:
        model = ActorCritic(ModelSpec(5, hidden_sizes=(8,)))

        output = model(torch.zeros((3, 5)))

        self.assertEqual(output.movement_logits.shape, (3, 17))
        self.assertEqual(output.bomb_logits.shape, (3, 2))
        self.assertEqual(output.value.shape, (3,))

    def test_evaluation_sums_the_two_categorical_distributions(self) -> None:
        model = ActorCritic(ModelSpec(5, hidden_sizes=()))
        observations = torch.zeros((2, 5))
        actions = torch.tensor(((0, 0), (3, 1)))

        evaluation = model.evaluate_actions(observations, actions)

        self.assertEqual(evaluation.log_prob.shape, (2,))
        self.assertEqual(evaluation.entropy.shape, (2,))
        self.assertEqual(evaluation.value.shape, (2,))
        self.assertTrue(torch.all(evaluation.entropy > 0.0))

    def test_act_returns_a_valid_model_action(self) -> None:
        model = ActorCritic(ModelSpec(5, hidden_sizes=(8,)))

        sample = model.act(np.zeros(5, dtype=np.float32))

        self.assertIn(sample.action.movement, range(17))
        self.assertIn(sample.action.bomb, (0, 1))
        self.assertTrue(np.isfinite(sample.log_prob))
        self.assertTrue(np.isfinite(sample.value))

    def test_deterministic_action_uses_each_heads_argmax(self) -> None:
        model = ActorCritic(ModelSpec(3, hidden_sizes=()))
        with torch.no_grad():
            model.movement_head.weight.zero_()
            model.movement_head.bias.copy_(torch.arange(17, dtype=torch.float32))
            model.bomb_head.weight.zero_()
            model.bomb_head.bias.copy_(torch.tensor((2.0, 1.0)))

        sample = model.act((0.0, 0.0, 0.0), deterministic=True)

        self.assertEqual(sample.action.movement, 16)
        self.assertEqual(sample.action.bomb, 0)

    def test_unavailable_bomb_is_masked_for_sampling_and_evaluation(self) -> None:
        model = ActorCritic(ModelSpec(3, hidden_sizes=()))
        with torch.no_grad():
            model.bomb_head.weight.zero_()
            model.bomb_head.bias.copy_(torch.tensor((-100.0, 100.0)))

        sample = model.act((0.0, 0.0, 0.0), bomb_allowed=False)
        evaluation = model.evaluate_actions(
            torch.zeros((1, 3)),
            torch.tensor(((0, 0),)),
            bomb_allowed=torch.tensor((False,)),
        )

        self.assertEqual(sample.action.bomb, 0)
        self.assertEqual(sample.bomb_log_prob, 0.0)
        self.assertEqual(evaluation.bomb_entropy.item(), 0.0)

    def test_value_loss_does_not_update_actor_representation(self) -> None:
        model = ActorCritic(ModelSpec(3, hidden_sizes=(8,)))

        model(torch.zeros((2, 3))).value.sum().backward()

        self.assertTrue(
            all(parameter.grad is None for parameter in model.actor.parameters())
        )
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.critic.parameters())
        )

    def test_entity_value_loss_does_not_rewrite_shared_encoder(self) -> None:
        features = FeatureSpec(
            max_enemies=0, max_bullets=1, max_lasers=0, max_resources=0
        )
        model = ActorCritic(
            ModelSpec(
                features.size,
                hidden_sizes=(8,),
                architecture="entity_attention",
                global_size=features.global_size,
                entity_layout=features.entity_layout,
                entity_size=16,
                attention_heads=4,
                attention_queries=1,
            )
        )

        model(torch.zeros((2, features.size))).value.sum().backward()

        self.assertTrue(
            all(
                parameter.grad is None
                for parameter in model.global_encoder.parameters()
            )
        )
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.critic.parameters())
        )

    def test_wrong_observation_or_action_shapes_are_rejected(self) -> None:
        model = ActorCritic(ModelSpec(5))

        with self.assertRaises(ValueError):
            model(torch.zeros((2, 4)))
        with self.assertRaises(ValueError):
            model.act(torch.zeros((2, 5)))
        with self.assertRaises(ValueError):
            model.evaluate_actions(torch.zeros((2, 5)), torch.zeros((2, 1)))


if __name__ == "__main__":
    unittest.main()
