import argparse
from collections.abc import Iterator
import contextlib
from dataclasses import replace
import gzip
import hashlib
import io
import json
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
from training.rl.imitation import update_imitation
from training.rl.model import ActorCritic, ModelSpec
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
    ) -> ActorCritic:
        spec = self.model_spec if model_spec is None else model_spec
        model = ActorCritic(spec, action_spec=self.action_spec)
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

    def test_bad_epoch_batch_learning_rate_and_thread_counts_are_rejected(self) -> None:
        for option, values in (
            ("--epochs", ("0", "-1", "abc")),
            ("--batch-size", ("0", "-1")),
            ("--buffer-capacity", ("0", "-1")),
            ("--learning-rate", ("0", "-1", "nan", "inf")),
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

    def test_evaluation_loss_is_independent_of_batch_size_with_bombs_and_a_tail(self) -> None:
        model = load_checkpoint(self.initial).model
        buffer = self.make_buffer()
        metrics = [
            pretrain._evaluate(model, buffer, batch_size=size)
            for size in (1, 2, 3, 5)
        ]

        for result in metrics[1:]:
            self.assertAlmostEqual(result.loss, metrics[0].loss, places=5)
            self.assertEqual(result.preferred_accuracy, metrics[0].preferred_accuracy)
            self.assertEqual(result.bomb_recall, metrics[0].bomb_recall)

    def test_recall_uses_positive_examples_and_none_when_they_are_absent(self) -> None:
        model = load_checkpoint(self.initial).model
        with torch.no_grad():
            model.bomb_head.weight.zero_()
            model.bomb_head.bias.copy_(torch.tensor((0.0, 10.0)))
        metrics = pretrain._evaluate(model, self.make_buffer(), batch_size=3)
        self.assertEqual(metrics.bomb_recall, 1.0)
        buffer = self.make_buffer()
        state = buffer.state_dict(feature_size=self.spec.size)
        state["teacher_actions"][:, 1] = 0
        no_bombs = DaggerBuffer.from_state_dict(
            state, feature_size=self.spec.size, movement_choices=17
        )
        self.assertIsNone(pretrain._evaluate(model, no_bombs, batch_size=3).bomb_recall)


if __name__ == "__main__":
    unittest.main()
