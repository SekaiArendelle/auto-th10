import argparse
from collections.abc import Iterator
import contextlib
from dataclasses import replace
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from auto_th10 import Action
from auto_th10 import env as env_module
from test_rl_demonstrations import trajectory
from training import demonstrations, pretrain
from training.dataset import to_row
from training.rl.actions import ActionSpec, ModelAction
from training.rl.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from training.rl.dagger import DaggerBuffer, DaggerSample
from training.rl.features import FeatureSpec
from training.rl.imitation import ImitationMetrics, update_imitation
from training.rl.model import ActorCritic, ActorCriticOutput, ModelSpec
from training.trajectories import DatasetWriter, dataset_fingerprint


class PretrainTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root / "pretrained.pt"
        self.data = self.root / "teacher.jsonl"
        self.spec = FeatureSpec(max_enemies=1, max_bullets=1, max_lasers=0, max_resources=0)
        self.action_spec = ActionSpec()
        self.model_spec = ModelSpec(
            self.spec.size,
            hidden_sizes=(8,),
            architecture="entity_attention",
            global_size=self.spec.global_size,
            entity_layout=self.spec.entity_layout,
            entity_size=8,
            attention_heads=2,
            attention_queries=1,
        )
        self.initial = self.root / "initial.pt"
        self.make_checkpoint(self.initial)
        self.write_trajectory()
        # A missed dependency patch must fail rather than attach to the game.
        patcher = mock.patch.object(env_module, "Session", side_effect=AssertionError("game opened"))
        self.session = patcher.start()
        self.addCleanup(patcher.stop)

    def make_checkpoint(
        self,
        path: Path,
        *,
        buffer: DaggerBuffer | None = None,
        model_spec: ModelSpec | None = None,
        bomb_logits: tuple[float, float] | None = None,
    ) -> ActorCritic:
        spec = self.model_spec if model_spec is None else model_spec
        model = ActorCritic(spec, action_spec=self.action_spec)
        if bomb_logits is not None:
            with torch.no_grad():
                model.bomb_head.weight.zero_()
                model.bomb_head.bias.copy_(torch.tensor(bomb_logits))
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        save_checkpoint(
            path,
            iteration=5,
            beta=0.5,
            feature_spec=self.spec,
            action_spec=self.action_spec,
            model_spec=spec,
            model=model,
            optimizer=optimizer,
            training_state=(
                None if buffer is None else {
                    "buffer": buffer.state_dict(feature_size=self.spec.size)
                }
            ),
        )
        return model

    def write_trajectory(self, *, episodes: int = 1) -> None:
        steps = [
            step
            for episode in range(episodes)
            for step in trajectory([Action.RIGHT] * 5, [1, 2, 3, 4, 0], episode=episode)
        ]
        self.data.write_text(
            "".join(json.dumps(to_row(step)) + "\n" for step in steps), encoding="utf-8"
        )

    def make_buffer(self) -> DaggerBuffer:
        buffer = DaggerBuffer(10)
        samples = []
        for index in range(5):
            features = np.zeros(self.spec.size, dtype=np.float32)
            features[0] = index / 10.0
            samples.append(DaggerSample(
                features=features,
                teacher_action=ModelAction(3, index == 0),
                teacher_safe_movements=tuple(movement == 3 for movement in range(17)),
                learner_action=ModelAction(7, False),
                executed_action=ModelAction(7, False),
                used_teacher=False,
                reward=float(index),
                frames=0 if index == 4 else 1,
                episode_frames=min(index + 1, 4),
                terminated=index == 4,
                truncated=False,
            ))
        buffer.extend(samples)
        return buffer

    def make_bomb_case(
        self, labels: tuple[int, ...], probabilities: tuple[float, ...]
    ) -> tuple[ActorCritic, DaggerBuffer]:
        """Feed known logits through the real imitation loss and evaluation."""
        state = self.make_buffer().state_dict(feature_size=self.spec.size)
        state["teacher_actions"][:, 1] = torch.tensor(labels)
        state["features"][:, :2] = torch.tensor([
            (math.log(1.0 - probability), math.log(probability))
            for probability in probabilities
        ])
        buffer = DaggerBuffer.from_state_dict(
            state, feature_size=self.spec.size, movement_choices=17
        )
        model = load_checkpoint(self.initial).model

        def forward(observations: torch.Tensor) -> ActorCriticOutput:
            return ActorCriticOutput(
                movement_logits=observations.new_zeros((observations.shape[0], 17)),
                bomb_logits=observations[:, :2],
                value=observations.new_zeros(observations.shape[0]),
            )

        patcher = mock.patch.object(model, "forward", side_effect=forward)
        patcher.start()
        self.addCleanup(patcher.stop)
        return model, buffer

    def run_main(self, arguments: list[str]) -> tuple[int, str, str]:
        output = io.StringIO()
        errors = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            result = pretrain.main([
                *arguments, "--out", str(self.out), "--num-threads", "1"
            ])
        return result, output.getvalue(), errors.getvalue()

    def test_parser_defaults_and_required_exclusive_source(self) -> None:
        args = pretrain.build_parser().parse_args([
            "--demonstrations", "teacher.jsonl", "--out", "model.pt"
        ])
        self.assertEqual(args.demonstrations, [Path("teacher.jsonl")])
        self.assertEqual(args.epochs, 20)
        self.assertEqual(args.batch_size, 256)
        self.assertEqual(args.buffer_capacity, 100_000)
        self.assertEqual(args.learning_rate, 3e-4)
        self.assertEqual(args.bomb_positive_weight, 4.0)
        self.assertIsNone(args.initialize)
        self.assertIsNone(args.num_threads)
        for arguments in (
            ["--out", "model.pt"],
            ["--demonstrations", "teacher.jsonl"],
            ["--demonstrations", "teacher.jsonl", "--buffer-checkpoint", "buffer.pt", "--out", "model.pt"],
        ):
            with (
                self.subTest(arguments=arguments),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                pretrain.build_parser().parse_args(arguments)

    def test_parser_extends_ordered_paths_across_repeated_flags(self) -> None:
        args = pretrain.build_parser().parse_args([
            "--demonstrations", "first", "second.jsonl.gz",
            "--demonstrations", "third.jsonl", "--out", "model.pt",
        ])
        self.assertEqual(args.demonstrations, [Path("first"), Path("second.jsonl.gz"), Path("third.jsonl")])

    def test_invalid_numeric_cli_arguments_are_rejected(self) -> None:
        for option, values in (
            ("--epochs", ("0", "-1", "abc")),
            ("--batch-size", ("0", "-1")),
            ("--buffer-capacity", ("0", "-1")),
            ("--learning-rate", ("0", "-1", "nan", "inf")),
            ("--bomb-positive-weight", (
                "0", "-0", "-1", "nan", "inf", "-inf", "abc", "1e40", "1e-50",
            )),
            ("--num-threads", ("0", "-1")),
        ):
            for value in values:
                with (
                    self.subTest(option=option, value=value),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    pretrain.build_parser().parse_args([
                        "--demonstrations", str(self.data), "--out", str(self.out), option, value
                    ])
        self.assertFalse(self.out.exists())
        self.session.assert_not_called()

    def test_unrepresentable_bomb_weights_fail_before_loading_or_optimizer(self) -> None:
        source = self.root / "online.pt"
        self.make_checkpoint(source, buffer=self.make_buffer())
        original = source.read_bytes()
        for weight in ("1e40", "1e-50"):
            with (
                self.subTest(weight=weight),
                mock.patch.object(pretrain, "fingerprint_inputs") as fingerprint,
                mock.patch.object(pretrain, "load_checkpoint") as load,
                mock.patch.object(pretrain, "load_demonstrations_with_summary") as demonstrations_load,
                mock.patch.object(pretrain.torch.optim, "Adam") as optimizer,
                self.assertRaises(SystemExit) as rejected,
            ):
                self.run_main([
                    "--buffer-checkpoint", str(source), "--epochs", "1", "--batch-size", "1",
                    "--bomb-positive-weight", weight,
                ])
            self.assertEqual(rejected.exception.code, 2)
            fingerprint.assert_not_called()
            load.assert_not_called()
            demonstrations_load.assert_not_called()
            optimizer.assert_not_called()
            self.assertFalse(self.out.exists())
            self.assertEqual(source.read_bytes(), original)
        self.session.assert_not_called()

    def test_bomb_weight_validation_keeps_representable_positive_values(self) -> None:
        for weight in ("1e-45", "1e-30", "0.5", "4", "16", "1e20", "1e38", "3.4028235e38"):
            with self.subTest(weight=weight):
                args = pretrain.build_parser().parse_args([
                    "--demonstrations", str(self.data), "--out", str(self.out),
                    "--bomb-positive-weight", weight,
                ])
                self.assertEqual(args.bomb_positive_weight, float(weight))

    def test_explicit_capacity_reports_eviction_and_records_fitted_selection(self) -> None:
        with mock.patch.object(pretrain, "update_imitation", wraps=update_imitation) as update:
            code, report, errors = self.run_main([
                "--demonstrations", str(self.data), "--initialize", str(self.initial),
                "--epochs", "1", "--buffer-capacity", "3", "--batch-size", "32",
            ])
        self.assertEqual(code, 0, errors)
        self.assertIn("transitions=5 retained=3", report)
        self.assertIn("discarded_samples=2", report)
        self.assertEqual(update.call_args.args[2].shape[0], 3)
        fit = torch.load(self.out, weights_only=True)["provenance"]["fit"]
        self.assertEqual(fit["buffer_capacity"], 3)
        self.assertEqual(fit["source_transitions"], 5)
        self.assertEqual(fit["retained_samples"], 3)
        self.assertEqual(fit["training_samples"], 3)
        self.assertEqual(fit["held_out_samples"], 0)
        self.session.assert_not_called()

    def test_multi_epoch_fitting_visits_every_training_sample_once_per_epoch(self) -> None:
        original_data = self.data.read_bytes()
        original_initial = self.initial.read_bytes()
        updates = []

        def update(model: ActorCritic, optimizer: torch.optim.Optimizer,
                   observations: torch.Tensor, actions: torch.Tensor, **kwargs: object) -> object:
            updates.append(observations[:, 0].tolist())
            return update_imitation(model, optimizer, observations, actions, **kwargs)

        with mock.patch.object(pretrain, "update_imitation", side_effect=update):
            code, report, errors = self.run_main([
                "--demonstrations", str(self.data), "--initialize", str(self.initial),
                "--epochs", "2", "--batch-size", "2", "--seed", "7",
            ])
        self.assertEqual(code, 0, errors)
        self.assertEqual([len(batch) for batch in updates], [2, 2, 1, 2, 2, 1])
        for start in (0, 3):
            actual = sorted(value for batch in updates[start:start + 3] for value in batch)
            np.testing.assert_allclose(actual, [0.0, 0.005, 0.01, 0.015, 0.02])
        self.assertIn("epoch=1/2", report)
        self.assertIn("epoch=2/2", report)
        self.assertIn("train_loss=", report)
        self.assertIn("train_preferred_accuracy=", report)
        self.assertIn("train_bomb_recall=None", report)
        self.assertIn("training-data fit only", report)
        self.assertEqual(self.data.read_bytes(), original_data)
        self.assertEqual(self.initial.read_bytes(), original_initial)
        self.session.assert_not_called()
        loaded = load_checkpoint(self.out)
        self.assertEqual(loaded.feature_spec, self.spec)
        self.assertEqual(loaded.model_spec, self.model_spec)
        self.assertEqual(loaded.iteration, 0)
        self.assertEqual(loaded.beta, 1.0)
        self.assertIsNone(loaded.training_state)
        loaded.model.act(np.zeros(self.spec.size, dtype=np.float32), deterministic=True)
        initial = load_checkpoint(self.initial)
        self.assertTrue(any(
            not torch.equal(value, loaded.model.state_dict()[name])
            for name, value in initial.model.state_dict().items()
        ))
        from training import train
        with self.assertRaisesRegex(CheckpointError, "no resumable training state"):
            train._restore_training_state(
                argparse.Namespace(), loaded, schedule_overrides=set()
            )

    def test_ordered_directory_sources_save_provenance_and_split_at_partial_tail(self) -> None:
        first = self.root / "first"
        second = self.root / "second"
        for path, terminal in ((first, False), (second, True)):
            with DatasetWriter(path, kind="memory", producer={"kind": "script", "name": "fixed"}) as writer:
                for step in trajectory([Action.RIGHT] * 2, [1, 1], terminal=terminal):
                    writer.write(to_row(step))
        with mock.patch.object(pretrain, "update_imitation", wraps=update_imitation) as update:
            code, report, errors = self.run_main([
                "--demonstrations", str(first), str(second),
                "--initialize", str(self.initial), "--epochs", "1", "--batch-size", "8",
            ])
        self.assertEqual(code, 0, errors)
        self.assertEqual(update.call_args.args[2].shape[0], 2)
        self.assertIn("train_samples=2 held_out_samples=2", report)
        self.assertIn("source order does not establish real chronology", report)
        self.assertIn(f"source={first}", report)
        self.assertIn("incomplete_episodes_global_ordinals=[0]", report)
        self.assertIn("incomplete_episodes=[0]", report)
        raw = torch.load(self.out, weights_only=True)
        self.assertIsNone(raw["training_state"])
        provenance = raw["provenance"]
        self.assertEqual(provenance["sources"], [
            {"path": str(path.resolve()), "sha256": dataset_fingerprint(path)}
            for path in (first, second)
        ])
        self.assertIsNone(provenance["demonstrations_sha256"])
        self.assertEqual(provenance["initialized_from"], str(self.initial.resolve()))
        self.session.assert_not_called()

    def test_single_input_provenance_keeps_exact_file_digest(self) -> None:
        code, _, errors = self.run_main([
            "--demonstrations", str(self.data), "--initialize", str(self.initial), "--epochs", "1"
        ])
        self.assertEqual(code, 0, errors)
        provenance = torch.load(self.out, weights_only=True)["provenance"]
        digest = hashlib.sha256(self.data.read_bytes()).hexdigest()
        self.assertEqual(provenance["demonstrations"], str(self.data.resolve()))
        self.assertEqual(provenance["demonstrations_sha256"], digest)
        self.assertEqual(provenance["sources"], [{"path": str(self.data.resolve()), "sha256": digest}])

    def test_changed_demonstrations_after_split_fail_before_optimizer(self) -> None:
        split_episodes = pretrain._split_episodes
        original = self.data.read_bytes()
        for mutation in ("append", "replace"):
            with self.subTest(mutation=mutation):
                self.data.write_bytes(original)

                def split(*args: object) -> object:
                    result = split_episodes(*args)
                    if mutation == "append":
                        with self.data.open("ab") as stream:
                            stream.write(b"\n")
                    else:
                        replacement = self.root / "replacement.jsonl"
                        replacement.write_bytes(original + b"\n")
                        replacement.replace(self.data)
                    return result

                with (
                    mock.patch.object(pretrain, "_split_episodes", side_effect=split),
                    mock.patch.object(pretrain.torch.optim, "Adam") as optimizer,
                    mock.patch.object(pretrain, "update_imitation") as update,
                ):
                    code, _, errors = self.run_main(["--demonstrations", str(self.data)])
                self.assertEqual(code, 1, errors)
                self.assertIn(str(self.data), errors)
                self.assertIn("changed", errors)
                optimizer.assert_not_called()
                update.assert_not_called()
                self.assertFalse(self.out.exists())
        self.session.assert_not_called()

    def test_replacing_first_source_while_loading_second_fails_before_optimizer(self) -> None:
        second = self.root / "second.jsonl"
        second.write_bytes(self.data.read_bytes())
        append = demonstrations._append_demonstrations

        def load(path: Path, **kwargs: object) -> object:
            summary = append(path, **kwargs)
            if path == second:
                replacement = self.root / "replacement.jsonl"
                replacement.write_bytes(self.data.read_bytes() + b"\n")
                replacement.replace(self.data)
            return summary

        with (
            mock.patch.object(demonstrations, "_append_demonstrations", side_effect=load),
            mock.patch.object(pretrain.torch.optim, "Adam") as optimizer,
            mock.patch.object(pretrain, "update_imitation") as update,
        ):
            code, _, errors = self.run_main(["--demonstrations", str(self.data), str(second)])
        self.assertEqual(code, 1, errors)
        self.assertIn(str(self.data), errors)
        self.assertIn("changed", errors)
        optimizer.assert_not_called()
        update.assert_not_called()
        self.assertFalse(self.out.exists())
        self.session.assert_not_called()

    def test_truncated_bare_gzip_fails_before_optimizer(self) -> None:
        compressed = self.root / "truncated.jsonl.gz"
        compressed.write_bytes(gzip.compress(self.data.read_bytes())[:-8])
        with (
            mock.patch.object(pretrain.torch.optim, "Adam") as optimizer,
            mock.patch.object(pretrain, "update_imitation") as update,
        ):
            code, _, errors = self.run_main(["--demonstrations", str(compressed)])
        self.assertEqual(code, 1, errors)
        self.assertIn("pretraining failed:", errors)
        self.assertIn(str(compressed), errors)
        self.assertIn("end-of-stream", errors)
        optimizer.assert_not_called()
        update.assert_not_called()
        self.assertFalse(self.out.exists())
        self.session.assert_not_called()

    def test_legacy_package_and_invalid_memory_rows_fail_before_optimizer_or_updates(self) -> None:
        legacy = self.root / "legacy"
        with DatasetWriter(legacy, kind="legacy", producer={"kind": "legacy", "name": "test"}) as writer:
            writer.write({"schema": "auto_th10.legacy_trajectory", "schema_version": 1})
        invalid = self.root / "invalid"
        row = to_row(trajectory([Action.RIGHT], [1])[0])
        row["observation"]["enemy_bullets"][0].pop("dx")
        with DatasetWriter(invalid, kind="memory", producer={"kind": "script", "name": "test"}) as writer:
            writer.write(row)
        for path, message in ((legacy, "found legacy"), (invalid, "missing.*dx")):
            with (
                self.subTest(path=path),
                mock.patch.object(pretrain.torch.optim, "Adam") as optimizer,
                mock.patch.object(pretrain, "update_imitation") as update,
            ):
                code, _, errors = self.run_main(["--demonstrations", str(path), "--epochs", "1"])
                self.assertEqual(code, 1)
                self.assertRegex(errors, message)
                optimizer.assert_not_called()
                update.assert_not_called()
                self.assertFalse(self.out.exists())
        self.session.assert_not_called()

    def test_default_architecture_is_current_entity_attention(self) -> None:
        code, _, errors = self.run_main([
            "--demonstrations", str(self.data), "--epochs", "1"
        ])
        self.assertEqual(code, 0, errors)
        loaded = load_checkpoint(self.out)
        self.assertEqual(loaded.feature_spec, FeatureSpec())
        self.assertEqual(loaded.model_spec.architecture, "entity_attention")
        self.assertEqual(loaded.model_spec.entity_layout, FeatureSpec().entity_layout)

    def test_checkpoint_source_keeps_teacher_labels_without_executing_or_relabelling(self) -> None:
        source = self.root / "online.pt"
        self.make_checkpoint(source, buffer=self.make_buffer())
        original = source.read_bytes()
        with mock.patch.object(pretrain, "update_imitation", wraps=update_imitation) as update:
            code, report, errors = self.run_main([
                "--buffer-checkpoint", str(source), "--epochs", "1", "--batch-size", "5"
            ])
        self.assertEqual(code, 0, errors)
        actions = update.call_args.args[3]
        self.assertEqual(actions[:, 0].tolist(), [3] * 5)
        self.assertEqual(int(actions[:, 1].sum().item()), 1)
        self.assertIn("train_bomb_recall=", report)
        self.assertNotIn("train_bomb_recall=None", report)
        self.assertEqual(source.read_bytes(), original)
        self.assertIsNone(load_checkpoint(self.out).training_state)
        provenance = torch.load(self.out, weights_only=True)["provenance"]
        self.assertEqual(provenance["buffer_checkpoint"], str(source.resolve()))
        self.assertEqual(provenance["buffer_checkpoint_sha256"], hashlib.sha256(original).hexdigest())
        self.session.assert_not_called()

    def test_cli_bomb_weight_reaches_losses_and_provenance_without_resampling(self) -> None:
        state = self.make_buffer().state_dict(feature_size=self.spec.size)
        state["terminated"][2] = True
        buffer = DaggerBuffer.from_state_dict(
            state, feature_size=self.spec.size, movement_choices=17
        )
        source = self.root / "online.pt"
        self.make_checkpoint(source, buffer=buffer)
        runs = []
        for flag, weight in (([], 4.0), (["--bomb-positive-weight", "9.5"], 9.5)):
            with (
                self.subTest(weight=weight),
                mock.patch.object(pretrain, "update_imitation", wraps=update_imitation) as update,
                mock.patch.object(pretrain, "_evaluate", wraps=pretrain._evaluate) as evaluate,
            ):
                code, report, errors = self.run_main([
                    "--buffer-checkpoint", str(source), "--epochs", "2",
                    "--batch-size", "2", "--seed", "7", *flag,
                ])
                self.assertEqual(code, 0, errors)
                self.assertEqual(len(update.call_args_list), 4)
                self.assertEqual([len(call.args[1]) for call in evaluate.call_args_list], [3, 2, 3, 2])
                for call in [*update.call_args_list, *evaluate.call_args_list]:
                    self.assertEqual(call.kwargs["bomb_positive_weight"], weight)
                batches = [
                    [
                        (round(float(observation[0]), 4), *action.tolist())
                        for observation, action in zip(call.args[2], call.args[3], strict=True)
                    ]
                    for call in update.call_args_list
                ]
                for start in (0, 2):
                    self.assertCountEqual(
                        [sample for batch in batches[start:start + 2] for sample in batch],
                        [(0.0, 3, 1), (0.1, 3, 0), (0.2, 3, 0)],
                    )
                runs.append(batches)
                fit = torch.load(self.out, weights_only=True)["provenance"]["fit"]
                self.assertEqual(fit["bomb_positive_weight"], weight)
                self.assertEqual(fit["training_samples"], 3)
                self.assertEqual(fit["held_out_samples"], 2)
                self.assertIn("raw-head predictions without deployment bomb_allowed mask", report)
                self.assertIn("false-positive rate denominator=bomb_negative_labels", report)
                self.assertIn("train_bomb_teacher_positives=1", report)
                self.assertIn("held_out_bomb_recall=None", report)
                self.out.unlink()
        self.assertEqual(runs[0], runs[1])
        self.session.assert_not_called()

    def test_normal_bomb_weights_fit_positive_singletons_and_tail_batches(self) -> None:
        source = self.root / "online.pt"
        self.make_checkpoint(source, buffer=self.make_buffer())
        runs = []
        for weight in (4, 16):
            for batch_size in (1, 2):
                with (
                    self.subTest(weight=weight, batch_size=batch_size),
                    mock.patch.object(pretrain, "update_imitation", wraps=update_imitation) as update,
                ):
                    code, report, errors = self.run_main([
                        "--buffer-checkpoint", str(source), "--epochs", "1", "--seed", "2",
                        "--batch-size", str(batch_size), "--bomb-positive-weight", str(weight),
                    ])
                    self.assertEqual(code, 0, errors)
                    self.assertEqual(
                        [len(call.args[2]) for call in update.call_args_list],
                        [1] * 5 if batch_size == 1 else [2, 2, 1],
                    )
                    self.assertEqual(update.call_args.args[3].tolist(), [[3, 1]])
                    runs.append([
                        round(float(row[0]), 4)
                        for call in update.call_args_list for row in call.args[2]
                    ])
                    self.assertIn("train_bomb_teacher_positives=1", report)
                    loaded = load_checkpoint(self.out)
                    self.assertTrue(all(
                        bool(torch.isfinite(value).all().item())
                        for value in loaded.model.state_dict().values()
                    ))
                    fit = torch.load(self.out, weights_only=True)["provenance"]["fit"]
                    self.assertEqual(fit["bomb_positive_weight"], weight)
                    self.out.unlink()
        for order in runs:
            self.assertEqual(order, [0.2, 0.1, 0.3, 0.4, 0.0])
        self.session.assert_not_called()

    def test_representable_bomb_weight_overflow_fails_without_checkpoint(self) -> None:
        weight = 1e38
        self.assertTrue(bool(torch.isfinite(torch.tensor(weight, dtype=torch.float32)).item()))
        # The first two cases overflow only at the final positive singleton.
        # Four positives overflow the CE reduction even with less extreme logits.
        for labels, bomb_logit, batch_size, expected_updates in (
            ((1, 0, 0, 0, 0), -4.0, 1, 5),
            ((1, 0, 0, 0, 0), -4.0, 2, 3),
            ((1, 1, 1, 1, 0), -2.0, 5, 1),
        ):
            state = self.make_buffer().state_dict(feature_size=self.spec.size)
            state["teacher_actions"][:, 1] = torch.tensor(labels)
            buffer = DaggerBuffer.from_state_dict(
                state, feature_size=self.spec.size, movement_choices=17
            )
            source = self.root / "online.pt"
            self.make_checkpoint(source, buffer=buffer, bomb_logits=(0.0, bomb_logit))
            original = source.read_bytes()
            updates = []

            def update(*args: object, **kwargs: object) -> ImitationMetrics:
                metrics = update_imitation(*args, **kwargs)
                updates.append(metrics)
                return metrics

            with (
                self.subTest(labels=labels, batch_size=batch_size),
                mock.patch.object(pretrain, "update_imitation", side_effect=update) as update_mock,
                mock.patch.object(pretrain, "_evaluate") as evaluate,
                mock.patch.object(pretrain, "save_checkpoint") as save,
            ):
                code, report, errors = self.run_main([
                    "--buffer-checkpoint", str(source), "--initialize", str(source),
                    "--epochs", "1", "--seed", "2",
                    "--batch-size", str(batch_size), "--bomb-positive-weight", str(weight),
                ])
                self.assertEqual(code, 1, errors)
                self.assertIn("non-finite training loss", errors)
                self.assertEqual(len(updates), expected_updates)
                self.assertTrue(all(math.isfinite(metrics.total) for metrics in updates[:-1]))
                self.assertFalse(math.isfinite(updates[-1].total))
                self.assertFalse(math.isfinite(updates[-1].bomb))
                # Non-finite CE can still leave every model weight finite.
                model = update_mock.call_args.args[0]
                self.assertTrue(all(
                    bool(torch.isfinite(value).all().item())
                    for value in model.state_dict().values()
                ))
                evaluate.assert_not_called()
                save.assert_not_called()
                self.assertNotIn("saved evaluation-only checkpoint", report)
                self.assertFalse(self.out.exists())
                self.assertFalse(list(self.root.glob(".pretrain-*")))
                self.assertEqual(source.read_bytes(), original)
        self.session.assert_not_called()

    def test_finite_zero_bomb_loss_with_overflowed_weight_sum_is_rejected(self) -> None:
        model, buffer = self.make_bomb_case((1, 1, 1, 1, 0), (0.5,) * 5)
        state = buffer.state_dict(feature_size=self.spec.size)
        losses = pretrain.imitation_loss(
            model, state["features"], state["teacher_actions"], bomb_positive_weight=1e38
        )
        self.assertEqual(float(losses.bomb.item()), 0.0)
        self.assertTrue(math.isfinite(float(losses.total.item())))
        with self.assertRaisesRegex(ValueError, "bomb weight sum"):
            pretrain._evaluate(model, buffer, batch_size=5, bomb_positive_weight=1e38)

        source = self.root / "online.pt"
        self.make_checkpoint(source, buffer=buffer, bomb_logits=(0.0, 0.0))
        updates = []

        def update(*args: object, **kwargs: object) -> ImitationMetrics:
            metrics = update_imitation(*args, **kwargs)
            updates.append(metrics)
            return metrics

        with (
            mock.patch.object(pretrain, "update_imitation", side_effect=update),
            mock.patch.object(pretrain, "_evaluate") as evaluate,
            mock.patch.object(pretrain, "save_checkpoint") as save,
        ):
            code, report, errors = self.run_main([
                "--buffer-checkpoint", str(source), "--initialize", str(source),
                "--epochs", "1", "--batch-size", "5", "--bomb-positive-weight", "1e38",
            ])
        self.assertEqual(code, 1, errors)
        self.assertIn("bomb weight sum", errors)
        self.assertEqual(len(updates), 1)
        self.assertEqual(updates[0].bomb, 0.0)
        self.assertTrue(math.isfinite(updates[0].total))
        evaluate.assert_not_called()
        save.assert_not_called()
        self.assertNotIn("saved evaluation-only checkpoint", report)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob(".pretrain-*")))
        self.session.assert_not_called()

    def test_non_finite_holdout_loss_fails_without_checkpoint(self) -> None:
        state = self.make_buffer().state_dict(feature_size=self.spec.size)
        state["teacher_actions"][:, 1] = torch.tensor((0, 0, 0, 1, 0))
        state["terminated"][2] = True
        buffer = DaggerBuffer.from_state_dict(
            state, feature_size=self.spec.size, movement_choices=17
        )
        source = self.root / "online.pt"
        self.make_checkpoint(source, buffer=buffer, bomb_logits=(0.0, -4.0))
        for batch_size in (1, 2):
            with (
                self.subTest(batch_size=batch_size),
                mock.patch.object(pretrain, "update_imitation", wraps=update_imitation) as update,
                mock.patch.object(pretrain, "_evaluate", wraps=pretrain._evaluate) as evaluate,
                mock.patch.object(pretrain, "save_checkpoint") as save,
            ):
                code, report, errors = self.run_main([
                    "--buffer-checkpoint", str(source), "--initialize", str(source),
                    "--epochs", "1", "--batch-size", str(batch_size),
                    "--bomb-positive-weight", "1e38",
                ])
                self.assertEqual(code, 1, errors)
                self.assertIn("non-finite evaluation loss", errors)
                self.assertIn("train_samples=3 held_out_samples=2", report)
                self.assertTrue(update.called)
                for call in update.call_args_list:
                    self.assertFalse(bool(call.args[3][:, 1].any().item()))
                self.assertEqual(evaluate.call_count, 2)
                save.assert_not_called()
                self.assertNotIn("saved evaluation-only checkpoint", report)
                self.assertFalse(self.out.exists())
                self.assertFalse(list(self.root.glob(".pretrain-*")))
        self.session.assert_not_called()

    def test_non_finite_model_tensors_fail_before_saving(self) -> None:
        source = self.root / "online.pt"
        self.make_checkpoint(source, buffer=self.make_buffer())
        for name, value in (
            ("value_head.weight", float("nan")),
            ("value_head.bias", float("inf")),
            ("diagnostic_buffer", float("-inf")),
        ):
            def corrupt_after_update(
                model: ActorCritic, *args: object, **kwargs: object
            ) -> ImitationMetrics:
                metrics = update_imitation(model, *args, **kwargs)
                self.assertTrue(math.isfinite(metrics.total))
                # Critic-only weights and unused buffers do not affect imitation loss.
                if name == "diagnostic_buffer":
                    model.register_buffer(name, torch.tensor(value))
                else:
                    with torch.no_grad():
                        model.get_parameter(name).view(-1)[0] = value
                return metrics

            with (
                self.subTest(tensor=name, value=value),
                mock.patch.object(pretrain, "update_imitation", side_effect=corrupt_after_update),
                mock.patch.object(pretrain, "_evaluate", wraps=pretrain._evaluate) as evaluate,
                mock.patch.object(pretrain, "save_checkpoint") as save,
            ):
                code, report, errors = self.run_main([
                    "--buffer-checkpoint", str(source), "--epochs", "1", "--batch-size", "5",
                ])
                self.assertEqual(code, 1, errors)
                self.assertIn(f"model tensor {name!r} contains non-finite values", errors)
                self.assertEqual(evaluate.call_count, 1)
                self.assertIn("train_loss=", report)
                save.assert_not_called()
                self.assertNotIn("saved evaluation-only checkpoint", report)
                self.assertFalse(self.out.exists())
                self.assertFalse(list(self.root.glob(".pretrain-*")))
        self.session.assert_not_called()

    def test_holdout_is_a_whole_chronological_episode(self) -> None:
        self.write_trajectory(episodes=3)
        with mock.patch.object(pretrain, "update_imitation", wraps=update_imitation) as update:
            code, report, errors = self.run_main([
                "--demonstrations", str(self.data), "--initialize", str(self.initial),
                "--epochs", "1", "--batch-size", "32",
            ])
        self.assertEqual(code, 0, errors)
        self.assertIn("train_samples=10 held_out_samples=5", report)
        self.assertIn("chronological episode split", report)
        self.assertIn("held_out_preferred_accuracy=", report)
        observations = update.call_args.args[2]
        # The final episode has score >= 200 and never enters an update.
        self.assertEqual(observations.shape[0], 10)
        self.assertLess(float(observations[:, 2].max().item()), 200.0 / 1_000_200.0)

    def test_empty_and_unlabelled_sources_fail_without_output(self) -> None:
        empty_checkpoint = self.root / "empty.pt"
        self.make_checkpoint(empty_checkpoint, buffer=DaggerBuffer())
        empty_data = self.root / "empty.jsonl"
        empty_data.write_text("", encoding="utf-8")
        for source in (
            ["--demonstrations", str(empty_data)],
            ["--buffer-checkpoint", str(empty_checkpoint)],
            ["--buffer-checkpoint", str(self.initial)],
        ):
            with self.subTest(source=source):
                code, _, errors = self.run_main([*source, "--epochs", "1"])
                self.assertEqual(code, 1)
                self.assertRegex(errors, "no demonstration|empty buffer|training_state.buffer")
                self.assertFalse(self.out.exists())
        self.session.assert_not_called()

    def test_corrupt_buffer_state_is_rejected(self) -> None:
        source = self.root / "corrupt.pt"
        self.make_checkpoint(source, buffer=self.make_buffer())
        state = torch.load(source, weights_only=True)
        state["training_state"]["buffer"]["teacher_actions"][0, 0] = 99
        torch.save(state, source)
        code, _, errors = self.run_main(["--buffer-checkpoint", str(source), "--epochs", "1"])
        self.assertEqual(code, 1)
        self.assertIn("invalid model action", errors)
        self.assertFalse(self.out.exists())

    def test_initialize_must_match_all_input_specs(self) -> None:
        source = self.root / "source.pt"
        self.make_checkpoint(source, buffer=self.make_buffer())
        incompatible = self.root / "other.pt"
        self.make_checkpoint(incompatible, model_spec=replace(self.model_spec, hidden_sizes=(16,)))
        code, _, errors = self.run_main([
            "--buffer-checkpoint", str(source), "--initialize", str(incompatible), "--epochs", "1"
        ])
        self.assertEqual(code, 1)
        self.assertIn("specifications do not match", errors)
        self.assertFalse(self.out.exists())

    def test_existing_output_and_input_aliases_are_never_overwritten(self) -> None:
        for existing in (self.data, self.initial):
            with self.subTest(existing=existing):
                original = existing.read_bytes()
                with (
                    contextlib.redirect_stderr(io.StringIO()) as errors,
                    mock.patch.object(pretrain, "load_checkpoint") as load,
                ):
                    code = pretrain.main([
                        "--demonstrations", str(self.data), "--out", str(existing), "--epochs", "1"
                    ])
                self.assertEqual(code, 1)
                self.assertIn("output already exists", errors.getvalue())
                self.assertEqual(existing.read_bytes(), original)
                load.assert_not_called()

    def test_concurrent_output_creation_wins_and_partial_output_is_cleaned(self) -> None:
        model = load_checkpoint(self.initial).model
        optimizer = torch.optim.Adam(model.parameters())
        kwargs = dict(
            model=model, optimizer=optimizer, feature_spec=self.spec,
            action_spec=self.action_spec, model_spec=self.model_spec,
        )
        self.out.write_bytes(b"concurrent writer")
        with self.assertRaises(FileExistsError):
            pretrain._save_exclusive(self.out, **kwargs)
        self.assertEqual(self.out.read_bytes(), b"concurrent writer")
        self.out.unlink()
        with (
            mock.patch.object(pretrain.shutil, "copyfileobj", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            pretrain._save_exclusive(self.out, **kwargs)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob(".pretrain-*")))

    def test_close_failure_removes_only_the_new_partial_output(self) -> None:
        model = load_checkpoint(self.initial).model
        original_open = Path.open

        @contextlib.contextmanager
        def failing_close(path: Path, *args: object, **kwargs: object) -> Iterator[object]:
            with original_open(path, *args, **kwargs) as stream:
                yield stream
            raise OSError("flush failed")

        def open_path(path: Path, *args: object, **kwargs: object) -> object:
            if path == self.out and args == ("xb",):
                return failing_close(path, *args, **kwargs)
            return original_open(path, *args, **kwargs)

        with (
            mock.patch.object(Path, "open", open_path),
            self.assertRaisesRegex(OSError, "flush failed"),
        ):
            pretrain._save_exclusive(
                self.out,
                model=model,
                optimizer=torch.optim.Adam(model.parameters()),
                feature_spec=self.spec,
                action_spec=self.action_spec,
                model_spec=self.model_spec,
            )
        self.assertFalse(self.out.exists())
        self.assertEqual(len(self.data.read_text(encoding="utf-8").splitlines()), 5)

    def test_thread_count_is_scoped_to_the_command(self) -> None:
        previous = torch.get_num_threads()
        code, _, errors = self.run_main([
            "--demonstrations", str(self.data), "--initialize", str(self.initial), "--epochs", "1"
        ])
        self.assertEqual(code, 0, errors)
        self.assertEqual(torch.get_num_threads(), previous)
        self.out.unlink()
        self.data.write_text("", encoding="utf-8")
        self.run_main(["--demonstrations", str(self.data), "--epochs", "1"])
        self.assertEqual(torch.get_num_threads(), previous)

    def test_mixed_bomb_outcomes_report_natural_counts_and_explicit_denominators(self) -> None:
        # TP, FP, FN, TN, TN: rates must use three different denominators.
        model, buffer = self.make_bomb_case((1, 0, 1, 0, 0), (0.9, 0.8, 0.4, 0.3, 0.2))
        metrics = pretrain._evaluate(model, buffer, batch_size=5)
        self.assertEqual(metrics.samples, 5)
        self.assertEqual(metrics.bomb_teacher_positives, 2)
        self.assertEqual(metrics.bomb_predicted_positives, 2)
        self.assertEqual(metrics.bomb_true_positives, 1)
        self.assertEqual(metrics.bomb_negative_labels, 3)
        self.assertEqual(metrics.bomb_precision, 0.5)
        self.assertEqual(metrics.bomb_recall, 0.5)
        self.assertEqual(metrics.bomb_false_positive_rate, 1 / 3)
        report = pretrain._format_metrics("held_out", metrics)
        for field in (
            "loss=", "preferred_accuracy=", "bomb_recall=0.500000", "samples=5",
            "bomb_teacher_positives=2", "bomb_predicted_positives=2", "bomb_true_positives=1",
            "bomb_negative_labels=3", "bomb_precision=0.500000", "bomb_false_positive_rate=0.333333",
        ):
            self.assertIn(f"held_out_{field}", report)

    def test_evaluation_loss_is_independent_of_batch_size_with_bombs_and_a_tail(self) -> None:
        model, buffer = self.make_bomb_case((1, 0, 1, 0, 0), (0.9, 0.8, 0.4, 0.3, 0.2))
        for weight in (0.5, 4.0, 9.5):
            # Uniform movement logits and a singleton safe set cost 1.25 * ln(17).
            # Bomb likelihoods are .9 and .4 for positives, .2, .7 and .8 for negatives.
            expected_loss = 1.25 * math.log(17) - (
                weight * math.log(0.9 * 0.4) + math.log(0.2 * 0.7 * 0.8)
            ) / (2 * weight + 3)
            baseline = pretrain._evaluate(model, buffer, batch_size=5, bomb_positive_weight=weight)
            for size in (1, 2, 3, 4, 5, 8):
                with self.subTest(weight=weight, batch_size=size):
                    result = pretrain._evaluate(
                        model, buffer, batch_size=size, bomb_positive_weight=weight
                    )
                    self.assertAlmostEqual(result.loss, expected_loss, places=5)
                    self.assertEqual(replace(result, loss=baseline.loss), baseline)

    def test_evaluation_rejects_non_finite_weighted_bomb_loss(self) -> None:
        model, buffer = self.make_bomb_case((1, 1, 1, 1, 0), (0.01,) * 5)
        for batch_size in (1, 2, 5):
            with (
                self.subTest(batch_size=batch_size),
                self.assertRaisesRegex(ValueError, "non-finite evaluation loss"),
            ):
                pretrain._evaluate(model, buffer, batch_size=batch_size, bomb_positive_weight=1e38)

    def test_absent_bomb_denominators_are_none_while_defined_zero_rates_stay_zero(self) -> None:
        cases = (
            ("no_predictions", (1, 0, 1, 0, 0), (0.1,) * 5, 2, 0, 0, 3, None, 0.0, 0.0),
            ("no_positives", (0,) * 5, (0.9, 0.8, 0.4, 0.3, 0.2), 0, 2, 0, 5, 0.0, None, 0.4),
            ("no_negatives", (1,) * 5, (0.9, 0.8, 0.4, 0.3, 0.2), 5, 2, 2, 0, 1.0, 0.4, None),
            ("no_predictions_or_positives", (0,) * 5, (0.1,) * 5, 0, 0, 0, 5, None, None, 0.0),
        )
        for name, labels, probabilities, positives, predicted, tp, negatives, precision, recall, fpr in cases:
            with self.subTest(case=name):
                model, buffer = self.make_bomb_case(labels, probabilities)
                metrics = pretrain._evaluate(model, buffer, batch_size=3)
                self.assertEqual(metrics.samples, 5)
                self.assertEqual(metrics.bomb_teacher_positives, positives)
                self.assertEqual(metrics.bomb_predicted_positives, predicted)
                self.assertEqual(metrics.bomb_true_positives, tp)
                self.assertEqual(metrics.bomb_negative_labels, negatives)
                self.assertEqual(metrics.bomb_precision, precision)
                self.assertEqual(metrics.bomb_recall, recall)
                self.assertEqual(metrics.bomb_false_positive_rate, fpr)
                report = pretrain._format_metrics("train", metrics)
                for field, value in (
                    ("bomb_precision", precision), ("bomb_recall", recall),
                    ("bomb_false_positive_rate", fpr),
                ):
                    expected = "None" if value is None else f"{value:.6f}"
                    self.assertIn(f"train_{field}={expected}", report)

    def test_raw_head_keeps_bombs_that_the_deployment_mask_would_suppress(self) -> None:
        model = load_checkpoint(self.initial).model
        with torch.no_grad():
            model.bomb_head.weight.zero_()
            model.bomb_head.bias.copy_(torch.tensor((0.0, 10.0)))
        masked = model.act(
            np.zeros(self.spec.size, dtype=np.float32), deterministic=True, bomb_allowed=False
        )
        self.assertFalse(masked.action.bomb)
        metrics = pretrain._evaluate(model, self.make_buffer(), batch_size=3)
        self.assertEqual(metrics.bomb_recall, 1.0)
        self.assertEqual(metrics.bomb_predicted_positives, 5)
        self.assertEqual(metrics.bomb_true_positives, 1)
        self.assertEqual(metrics.bomb_negative_labels, 4)
        self.assertEqual(metrics.bomb_precision, 0.2)
        self.assertEqual(metrics.bomb_false_positive_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
