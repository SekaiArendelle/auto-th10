import contextlib
import io
import itertools
import gzip
import hashlib
import json
import pathlib
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from auto_th10 import Action, NotInStage
from fakes import make_bullet, make_snapshot, observe
from test_rl_demonstrations import trajectory
from training import demonstrations, train
from training.dataset import to_row
from training.policy import EvasivePolicy
from training.rl import (
    ActionSpec,
    ActorCritic,
    CheckpointError,
    DaggerBuffer,
    FeatureSpec,
    ModelSpec,
    load_checkpoint,
    save_checkpoint,
)
from training.rl.curriculum import CurriculumSpec, TeacherCurriculum
from training.rl.actions import ModelAction
from training.trajectories import DatasetWriter, dataset_fingerprint


class _FakeEnv:
    """Stand-in for MemoryGymEnv: no game, but the same reset/close surface."""

    def __init__(self) -> None:
        self.closed = False

    def reset(self, *, seed: int | None = None) -> tuple[str, dict[str, object]]:
        del seed
        return "features", {}

    def pause(self) -> tuple[str, dict[str, object]]:
        return "paused", {}

    def close(self) -> None:
        self.closed = True


class TrainEntryPointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.writer = mock.Mock()
        patcher = mock.patch.object(
            train, "SummaryWriter", return_value=self.writer
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_defaults_run_finite_dagger_then_unbounded_ppo(self) -> None:
        args = train.build_parser().parse_args([])

        self.assertEqual(args.dagger_iterations, 500)
        self.assertEqual(args.curriculum, "gated")
        self.assertEqual(args.imitation_epochs, 1)
        self.assertEqual(args.reward_mode, "score")
        self.assertEqual(args.gamma, 0.99999)
        self.assertIsNone(args.ppo_iterations)
        self.assertEqual(args.horizon, 1024)
        self.assertEqual(args.beta, 1.0)
        self.assertEqual(args.beta_min, 0.05)
        self.assertEqual(args.checkpoint_dir, train.DEFAULT_CHECKPOINT_DIR)
        self.assertEqual(args.checkpoint_every, 25)
        self.assertEqual(args.tensorboard_dir, train.DEFAULT_TENSORBOARD_ROOT)
        self.assertFalse(args.resume)

    def test_demonstration_parser_accepts_old_single_and_ordered_repeated_paths(self) -> None:
        single = train.build_parser().parse_args(["--demonstrations", "old.jsonl"])
        multiple = train.build_parser().parse_args([
            "--demonstrations", "first", "second.jsonl.gz", "--demonstrations", "third.jsonl",
        ])
        self.assertEqual(single.demonstrations, [pathlib.Path("old.jsonl")])
        self.assertEqual(multiple.demonstrations, [
            pathlib.Path("first"), pathlib.Path("second.jsonl.gz"), pathlib.Path("third.jsonl")
        ])

    def test_iterations_counts_from_one_and_inf_has_no_last(self) -> None:
        self.assertEqual(list(train._iteration_range(3)), [1, 2, 3])
        self.assertEqual(list(itertools.islice(train._iteration_range(None), 3)), [1, 2, 3])

    def test_inf_spells_an_unbounded_run(self) -> None:
        for spelling in ("inf", "INF"):
            with self.subTest(spelling=spelling):
                args = train.build_parser().parse_args(["--ppo-iterations", spelling])

                self.assertIsNone(args.ppo_iterations)

    def test_iterations_rejects_a_count_that_is_not_positive(self) -> None:
        for value in ("0", "-1", "abc"):
            with (
                self.subTest(value=value),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as refused,
            ):
                train.build_parser().parse_args(["--dagger-iterations", value])

            self.assertEqual(refused.exception.code, 2)

    def test_checkpoint_snapshots_cover_intervals_and_phase_boundaries(self) -> None:
        args = train.build_parser().parse_args(
            ["--checkpoint-dir", "runs/example", "--checkpoint-every", "25"]
        )

        ordinary = train._snapshot_path(
            args,
            iteration=24,
            dagger_completed=24,
            ppo_completed=0,
            phase_transition=False,
            training_complete=False,
        )
        periodic = train._snapshot_path(
            args,
            iteration=25,
            dagger_completed=25,
            ppo_completed=0,
            phase_transition=False,
            training_complete=False,
        )
        transition = train._snapshot_path(
            args,
            iteration=100,
            dagger_completed=100,
            ppo_completed=0,
            phase_transition=True,
            training_complete=False,
        )

        self.assertIsNone(ordinary)
        self.assertEqual(
            periodic,
            pathlib.Path("runs/example")
            / "iteration-00000025-dagger-00000025-ppo-00000000.pt",
        )
        self.assertEqual(
            transition,
            pathlib.Path("runs/example")
            / "iteration-00000100-dagger-00000100-ppo-00000000.pt",
        )

    def test_checkpoint_publish_keeps_latest_and_immutable_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            pending = root / ".latest.pt.pending"
            latest = root / "latest.pt"
            snapshot = root / "iteration-00000025-dagger-00000025-ppo-00000000.pt"
            pending.write_bytes(b"checkpoint")

            train._stage_checkpoint_snapshot(pending, snapshot)
            train._publish_checkpoint(pending, latest, snapshot=snapshot)

            self.assertEqual(latest.read_bytes(), b"checkpoint")
            self.assertEqual(snapshot.read_bytes(), b"checkpoint")
            self.assertFalse(pending.exists())
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                train._stage_checkpoint_snapshot(latest, snapshot)

    def test_latest_survives_snapshot_publish_failure_and_recovers_next_time(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            pending = root / ".latest.pt.pending"
            latest = root / "latest.pt"
            snapshot = root / "iteration-00000025-dagger-00000025-ppo-00000000.pt"
            pending.write_bytes(b"checkpoint")
            train._stage_checkpoint_snapshot(pending, snapshot)

            with (
                mock.patch.object(train.os, "rename", side_effect=OSError("failed")),
                self.assertRaisesRegex(OSError, "failed"),
            ):
                train._publish_checkpoint(pending, latest, snapshot=snapshot)

            self.assertEqual(latest.read_bytes(), b"checkpoint")
            self.assertFalse(snapshot.exists())
            train._recover_staged_snapshot(
                root,
                iteration=25,
                dagger_completed=25,
                ppo_completed=0,
            )
            self.assertEqual(snapshot.read_bytes(), b"checkpoint")

    def test_resume_accepts_a_name_inside_the_directory_or_an_external_path(self) -> None:
        root = pathlib.Path("runs/example")

        self.assertEqual(
            train._resume_checkpoint_path(root, pathlib.Path("latest.pt")),
            root / "latest.pt",
        )
        external = pathlib.Path("runs/other/iteration-00000025.pt")
        self.assertEqual(
            train._resume_checkpoint_path(root, external), external
        )

    def test_fresh_training_refuses_to_overwrite_a_checkpoint_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "latest.pt").write_bytes(b"existing")

            with self.assertRaisesRegex(ValueError, "already contains"):
                train._require_empty_checkpoint_dir(root)

    def test_historical_checkpoint_cannot_resume_into_its_own_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            snapshot = root / "iteration-00000025-dagger-00000025-ppo-00000000.pt"
            snapshot.write_bytes(b"checkpoint")
            stderr = io.StringIO()

            with contextlib.redirect_stderr(stderr):
                code = train.main(
                    [
                        "--resume",
                        str(snapshot),
                        "--checkpoint-dir",
                        str(root),
                    ]
                )

        self.assertEqual(code, 1)
        self.assertIn("must resume into a new --checkpoint-dir", stderr.getvalue())

    def test_a_finite_run_stops_after_its_iterations(self) -> None:
        env = _FakeEnv()
        stdout = io.StringIO()
        iteration = SimpleNamespace(
            rollout=SimpleNamespace(
                samples=(),
                terminated=False,
                truncated=False,
                boundary_reward=0.0,
                boundary_frames=0,
                episode_frames=0,
                resume_reward=0.0,
                resume_frames=0,
            ),
            next_features="features",
        )

        with (
            mock.patch.object(train, "MemoryGymEnv", return_value=env),
            mock.patch.object(train, "run_dagger_iteration", return_value=iteration) as run,
            contextlib.redirect_stdout(stdout),
        ):
            code = train.main(
                ["--dagger-iterations", "2", "--ppo-iterations", "0", "--curriculum", "fixed"]
            )

        self.assertEqual(code, 0)
        self.assertEqual(run.call_count, 2)
        self.assertTrue(env.closed)
        self.assertIn("Input backend: background", stdout.getvalue())
        self.writer.close.assert_called_once_with()

    def test_training_switches_from_finite_dagger_to_ppo(self) -> None:
        env = _FakeEnv()
        env.raw_observation = SimpleNamespace(snapshot=SimpleNamespace(score=10))
        dagger = SimpleNamespace(
            rollout=SimpleNamespace(
                samples=(),
                terminated=False,
                truncated=False,
                boundary_reward=0.0,
                boundary_frames=0,
                episode_frames=0,
            ),
            next_features="after-dagger",
        )
        ppo = SimpleNamespace(
            rollout=SimpleNamespace(
                samples=(),
                terminated=False,
                boundary_reward=0.0,
                boundary_frames=0,
                episode_frames=0,
                resume_reward=0.0,
                resume_frames=0,
            ),
            next_features="after-ppo",
        )
        ppo_updates = (
            SimpleNamespace(
                total=1.0,
                policy=0.1,
                value=2.0,
                entropy=0.5,
                approximate_kl=0.01,
                clip_fraction=0.0,
            ),
        )

        def run_ppo_iteration(*args: object, **kwargs: object) -> object:
            del args
            kwargs["prepare_updates"](ppo.rollout, ppo_updates)
            kwargs["after_updates"](ppo.rollout, ppo_updates)
            return ppo

        with (
            mock.patch.object(train, "MemoryGymEnv", return_value=env),
            mock.patch.object(
                train, "run_dagger_iteration", return_value=dagger
            ) as run_dagger,
            mock.patch.object(
                train, "run_ppo_iteration", side_effect=run_ppo_iteration
            ) as run_ppo,
            mock.patch.object(train, "save_checkpoint") as save,
            mock.patch.object(train, "_stage_checkpoint_snapshot"),
            mock.patch.object(train, "_publish_checkpoint") as publish,
        ):
            code = train.main(
                ["--dagger-iterations", "1", "--ppo-iterations", "1", "--curriculum", "fixed"]
            )

        self.assertEqual(code, 0)
        self.assertEqual(run_dagger.call_count, 1)
        self.assertEqual(run_ppo.call_count, 1)
        self.assertEqual(run_ppo.call_args.args[3], "after-dagger")
        pending = train.DEFAULT_CHECKPOINT_DIR / ".latest.pt.pending"
        snapshot = train.DEFAULT_CHECKPOINT_DIR / (
            "iteration-00000002-dagger-00000001-ppo-00000001.pt"
        )
        self.assertEqual(save.call_args.args[0], pending)
        publish.assert_called_once_with(
            pending,
            train.DEFAULT_CHECKPOINT,
            snapshot=snapshot,
        )

    def test_resume_restores_state_and_runs_only_unfinished_ppo(self) -> None:
        env = _FakeEnv()
        env.raw_observation = SimpleNamespace(snapshot=SimpleNamespace(score=10))
        rollout = SimpleNamespace(
            samples=(),
            terminated=False,
            boundary_reward=0.0,
            boundary_frames=0,
            episode_frames=0,
            resume_reward=0.0,
            resume_frames=0,
        )
        result = SimpleNamespace(rollout=rollout, next_features="after-ppo")
        updates = (
            SimpleNamespace(
                total=1.0,
                policy=0.1,
                value=2.0,
                entropy=0.5,
                approximate_kl=0.01,
                clip_fraction=0.0,
            ),
        )

        def run_ppo(*args: object, **kwargs: object) -> object:
            del args
            kwargs["prepare_updates"](rollout, updates)
            kwargs["after_updates"](rollout, updates)
            return result

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_dir = pathlib.Path(directory) / "policy"
            path = checkpoint_dir / "latest.pt"
            saved_args = train.build_parser().parse_args([])
            saved_args.dagger_iterations = 2
            saved_args.ppo_iterations = 2
            saved_args.curriculum = "fixed"
            feature_spec = FeatureSpec()
            action_spec = ActionSpec()
            model_spec = ModelSpec(feature_spec.size, hidden_sizes=(8,))
            model = ActorCritic(model_spec, action_spec=action_spec)
            optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
            rng = random.Random(7)
            state = train._training_state(
                saved_args,
                phase="ppo",
                iteration=3,
                dagger_completed=2,
                ppo_completed=1,
                beta=0.5,
                buffer=DaggerBuffer(),
                feature_size=feature_spec.size,
                rng=rng,
            )
            save_checkpoint(
                path,
                iteration=3,
                beta=0.5,
                feature_spec=feature_spec,
                action_spec=action_spec,
                model_spec=model_spec,
                model=model,
                optimizer=optimizer,
                training_state=state,
            )

            with (
                mock.patch.object(train, "MemoryGymEnv", return_value=env),
                mock.patch.object(train, "run_dagger_iteration") as run_dagger,
                mock.patch.object(
                    train, "run_ppo_iteration", side_effect=run_ppo
                ) as run_ppo_iteration,
            ):
                code = train.main(
                    [
                        "--resume",
                        "--checkpoint-dir",
                        str(checkpoint_dir),
                    ]
                )

            restored = load_checkpoint(path)

        self.assertEqual(code, 0)
        run_dagger.assert_not_called()
        self.assertEqual(run_ppo_iteration.call_count, 1)
        self.assertEqual(restored.iteration, 4)
        self.assertEqual(restored.beta, 0.5)
        self.assertEqual(restored.training_state["dagger_completed"], 2)
        self.assertEqual(restored.training_state["ppo_completed"], 2)
        expected_python = random.Random()
        expected_python.setstate(state["python_rng"])
        resumed_python = random.Random()
        resumed_python.setstate(restored.training_state["python_rng"])
        self.assertEqual(expected_python.random(), resumed_python.random())
        expected_dagger = random.Random()
        expected_dagger.setstate(state["dagger_rng"])
        resumed_dagger = random.Random()
        resumed_dagger.setstate(restored.training_state["dagger_rng"])
        self.assertEqual(expected_dagger.random(), resumed_dagger.random())
        self.assertTrue(
            torch.equal(
                state["torch_rng"], restored.training_state["torch_rng"]
            )
        )

    def test_resume_rejects_an_evaluation_only_checkpoint(self) -> None:
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_dir = pathlib.Path(directory) / "policy"
            path = checkpoint_dir / "latest.pt"
            feature_spec = FeatureSpec(max_enemies=1, max_bullets=1)
            action_spec = ActionSpec()
            model_spec = ModelSpec(feature_spec.size, hidden_sizes=(8,))
            model = ActorCritic(model_spec, action_spec=action_spec)
            optimizer = torch.optim.Adam(model.parameters())
            save_checkpoint(
                path,
                iteration=0,
                beta=1.0,
                feature_spec=feature_spec,
                action_spec=action_spec,
                model_spec=model_spec,
                model=model,
                optimizer=optimizer,
            )

            with contextlib.redirect_stderr(stderr):
                code = train.main(
                    ["--resume", "--checkpoint-dir", str(checkpoint_dir)]
                )

        self.assertEqual(code, 1)
        self.assertIn("can only be evaluated", stderr.getvalue())

    def test_resume_rejects_a_limit_below_completed_work(self) -> None:
        saved_args = train.build_parser().parse_args([])
        saved_args.dagger_iterations = 2
        saved_args.ppo_iterations = 5
        saved_args.curriculum = "fixed"
        feature_spec = FeatureSpec()
        state = train._training_state(
            saved_args,
            phase="ppo",
            iteration=7,
            dagger_completed=2,
            ppo_completed=5,
            beta=0.5,
            buffer=DaggerBuffer(),
            feature_size=feature_spec.size,
            rng=random.Random(7),
        )
        checkpoint = SimpleNamespace(
            training_state=state,
            iteration=7,
            beta=0.5,
        )
        cases = (
            (["--dagger-iterations", "1"], {"--dagger-iterations"}, "DAgger"),
            (
                ["--dagger-iterations", "2", "--ppo-iterations", "3"],
                {"--dagger-iterations", "--ppo-iterations"},
                "PPO",
            ),
        )
        for arguments, overrides, phase in cases:
            with self.subTest(phase=phase):
                requested = train.build_parser().parse_args(arguments)
                with self.assertRaisesRegex(
                    CheckpointError, f"{phase} iterations"
                ):
                    train._restore_training_state(
                        requested,
                        checkpoint,
                        schedule_overrides=overrides,
                    )

    def test_a_late_terminal_boundary_is_logged_after_resume(self) -> None:
        env = _FakeEnv()
        env.raw_observation = SimpleNamespace(snapshot=SimpleNamespace(score=123))
        sample = SimpleNamespace(
            reward=0.0,
            frames=0,
            episode_frames=10,
            executed_action=SimpleNamespace(bomb=False),
            learner_action=SimpleNamespace(movement=0),
            teacher_action=SimpleNamespace(movement=0, bomb=False),
            used_teacher=False,
        )
        preliminary = SimpleNamespace(
            samples=(sample,),
            terminated=False,
            truncated=False,
            boundary_reward=0.0,
            boundary_frames=0,
            episode_frames=10,
        )
        terminal = SimpleNamespace(
            samples=(sample,),
            terminated=True,
            truncated=False,
            boundary_reward=-2.0,
            boundary_frames=1,
            episode_frames=11,
        )
        iteration = SimpleNamespace(rollout=terminal, next_features="terminal", updates=())

        def run_iteration(*args: object, **kwargs: object) -> object:
            del args
            kwargs["after_updates"](preliminary, ())
            return iteration

        with (
            mock.patch.object(train, "MemoryGymEnv", return_value=env),
            mock.patch.object(train, "run_dagger_iteration", side_effect=run_iteration),
            mock.patch.object(train, "save_checkpoint"),
            mock.patch.object(train, "_stage_checkpoint_snapshot"),
            mock.patch.object(train, "_publish_checkpoint"),
        ):
            code = train.main(
                ["--dagger-iterations", "1", "--ppo-iterations", "0", "--curriculum", "fixed"]
            )

        self.assertEqual(code, 0)
        self.writer.add_scalar.assert_has_calls(
            (
                mock.call("rollout/reward", -2.0, 1),
                mock.call("rollout/frames", 1, 1),
                mock.call("rollout/terminated", 1, 1),
                mock.call("episode/reward", -2.0, 0),
                mock.call("episode/survival_frames", 11, 0),
                mock.call("episode/score", 123, 0),
            ),
            any_order=True,
        )

    def test_gated_budget_never_forces_ppo_and_checkpoint_can_resume(self) -> None:
        env = _FakeEnv()
        sample = SimpleNamespace(
            features=None,
            teacher_action=ModelAction(0, True),
            teacher_safe_movements=(True,) + (False,) * 16,
            learner_action=ModelAction(0, False),
            executed_action=ModelAction(0, True),
            used_teacher=True,
            reward=0.0,
            frames=1,
            episode_frames=1,
            terminated=False,
            truncated=False,
        )
        rollout = SimpleNamespace(
            samples=(sample,), terminated=False, truncated=False,
            boundary_reward=0.0, boundary_frames=0, episode_frames=1,
            next_episode_frames=None,
        )
        result = SimpleNamespace(rollout=rollout, next_features="after", updates=())

        def run_iteration(*args: object, **kwargs: object) -> object:
            del args
            self.assertEqual(kwargs["beta"], 1.0)
            self.assertEqual(kwargs["imitation_epochs"], 1)
            kwargs["after_updates"](rollout, ())
            return result

        with tempfile.TemporaryDirectory() as directory:
            with (
                mock.patch.object(train, "MemoryGymEnv", return_value=env),
                mock.patch.object(train, "run_dagger_iteration", side_effect=run_iteration),
                mock.patch.object(train, "run_ppo_iteration") as ppo,
            ):
                code = train.main([
                    "--dagger-iterations", "1", "--ppo-iterations", "1",
                    "--checkpoint-dir", directory,
                ])
            checkpoint = load_checkpoint(pathlib.Path(directory) / "latest.pt")
            restored_args = train.build_parser().parse_args([])
            train._restore_training_state(restored_args, checkpoint, schedule_overrides=set())
            curriculum = train._curriculum_for_run(restored_args, checkpoint, beta=checkpoint.beta)

        self.assertEqual(code, 0)
        ppo.assert_not_called()
        self.assertEqual(checkpoint.training_state["phase"], "dagger")
        self.assertEqual(checkpoint.training_state["config"]["reward_mode"], "score")
        self.assertEqual(curriculum.warmup_teacher_samples, 1)
        self.assertFalse(curriculum.ready_for_ppo)
        self.assertIn("source_sha256", checkpoint.training_state["provenance"])

    def test_gated_handoff_uses_saved_thresholds_and_runs_ppo_only_when_ready(self) -> None:
        env = _FakeEnv()
        env.raw_observation = SimpleNamespace(snapshot=SimpleNamespace(score=0))
        sample = SimpleNamespace(
            teacher_action=ModelAction(0, True), learner_action=ModelAction(0, True),
            executed_action=ModelAction(0, True), used_teacher=True,
            teacher_safe_movements=(True,) + (False,) * 16,
            reward=0.0, frames=1, episode_frames=1,
        )
        rollout = SimpleNamespace(
            samples=(sample,), terminated=False, truncated=False,
            boundary_reward=0.0, boundary_frames=0, episode_frames=1,
            next_episode_frames=None,
        )
        result = SimpleNamespace(rollout=rollout, next_features="ready", updates=())
        ppo_rollout = SimpleNamespace(
            samples=(), terminated=False, boundary_reward=0.0, boundary_frames=0,
            episode_frames=1, resume_reward=0.0, resume_frames=0,
        )
        updates = (SimpleNamespace(total=0.0, policy=0.0, value=0.0, entropy=0.0,
                                   approximate_kl=0.0, clip_fraction=0.0),)

        def run_dagger(*args: object, **kwargs: object) -> object:
            kwargs["after_updates"](rollout, ())
            return result

        def run_ppo(*args: object, **kwargs: object) -> object:
            kwargs["prepare_updates"](ppo_rollout, updates)
            kwargs["after_updates"](ppo_rollout, updates)
            return SimpleNamespace(rollout=ppo_rollout, next_features="after-ppo")

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            config = root / "smoke.json"
            config.write_text(json.dumps(dict(
                warmup_episodes=0, warmup_samples=0, min_validation_samples=1,
                min_danger_samples=1, min_bomb_positives=1,
                validation_window=1, required_passes=1, beta_min=1.0,
            )), encoding="utf-8")
            with (
                mock.patch.object(train, "MemoryGymEnv", return_value=env),
                mock.patch.object(train, "run_dagger_iteration", side_effect=run_dagger),
                mock.patch.object(train, "run_ppo_iteration", side_effect=run_ppo) as ppo,
            ):
                code = train.main([
                    "--dagger-iterations", "2", "--ppo-iterations", "1",
                    "--curriculum-config", str(config), "--checkpoint-dir", str(root / "new"),
                ])
            checkpoint = load_checkpoint(root / "new/latest.pt")

        self.assertEqual(code, 0)
        ppo.assert_called_once()
        self.assertEqual(checkpoint.training_state["phase"], "ppo")
        self.assertTrue(TeacherCurriculum.from_state_dict(checkpoint.training_state["curriculum"]).ready_for_ppo)
        self.assertEqual(checkpoint.training_state["dagger_completed"], 1)
        self.assertEqual(checkpoint.training_state["ppo_completed"], 1)

    def test_pause_resume_frames_do_not_disqualify_a_complete_teacher_episode(self) -> None:
        env = _FakeEnv()
        env.raw_observation = SimpleNamespace(snapshot=SimpleNamespace(score=0))
        counter = 0

        def rollout(frames: int, *, terminal: bool, next_frames: int) -> object:
            sample = SimpleNamespace(
                teacher_action=ModelAction(0, True), learner_action=ModelAction(1, False),
                executed_action=ModelAction(0, True), used_teacher=True,
                teacher_safe_movements=(True,) + (False,) * 16,
                reward=0.0, frames=1, episode_frames=frames,
            )
            return SimpleNamespace(
                samples=(sample,), terminated=terminal, truncated=False,
                boundary_reward=0.0, boundary_frames=0, episode_frames=frames,
                next_episode_frames=next_frames,
            )

        def run_iteration(*args: object, **kwargs: object) -> object:
            nonlocal counter
            counter += 1
            if counter == 1:
                kwargs["after_updates"](rollout(1, terminal=False, next_frames=2), ())
                final = rollout(1, terminal=False, next_frames=5)
            else:
                final = rollout(6, terminal=True, next_frames=6)
                kwargs["after_updates"](final, ())
            return SimpleNamespace(rollout=final, next_features="after", updates=())

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            config = root / "curriculum.json"
            config.write_text(json.dumps(dict(warmup_episodes=1, warmup_samples=2)), encoding="utf-8")
            with (
                mock.patch.object(train, "MemoryGymEnv", return_value=env),
                mock.patch.object(train, "run_dagger_iteration", side_effect=run_iteration),
            ):
                code = train.main([
                    "--dagger-iterations", "2", "--ppo-iterations", "0",
                    "--curriculum-config", str(config), "--checkpoint-dir", str(root / "new"),
                ])
            checkpoint = load_checkpoint(root / "new/latest.pt")
        curriculum = TeacherCurriculum.from_state_dict(checkpoint.training_state["curriculum"])
        self.assertEqual(code, 0)
        self.assertEqual(curriculum.warmup_episodes, 1)
        self.assertEqual(curriculum.warmup_teacher_samples, 2)
        self.assertTrue(curriculum.warmup_complete)
        self.assertFalse(curriculum.ready_for_ppo)

    def test_provenance_keeps_original_artifact_hashes_across_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            initial, demo = root / "initial.pt", root / "demo.jsonl"
            initial.write_bytes(b"original weights")
            demo.write_bytes(b"original demonstration")
            args = train.build_parser().parse_args([
                "--initialize", str(initial), "--demonstrations", str(demo),
            ])
            origin = train._source_provenance(args)
            initial.write_bytes(b"changed afterwards")
            demo.write_bytes(b"changed afterwards")
            latest = root / "latest.pt"
            latest.write_bytes(b"saved training checkpoint")
            resumed_args = train.build_parser().parse_args([
                "--resume", "--checkpoint-dir", str(root),
            ])
            resumed = train._source_provenance(
                resumed_args, checkpoint=SimpleNamespace(training_state={"provenance": origin})
            )
            self.assertEqual(resumed["resume_checkpoint_sha256"], train._artifact_sha256(latest))
        self.assertEqual(resumed["initialized_from"], origin["initialized_from"])
        self.assertEqual(resumed["initialized_sha256"], origin["initialized_sha256"])
        self.assertEqual(resumed["demonstrations_sha256"], origin["demonstrations_sha256"])
        self.assertEqual(resumed["sources"], origin["sources"])
        self.assertEqual(
            resumed["history"], [{key: value for key, value in origin.items() if key != "history"}]
        )

    def test_directory_provenance_hashes_manifest_and_preserves_order_and_resume_origin(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            package, bare = root / "package", root / "bare.jsonl"
            row = to_row(trajectory([Action.RIGHT], [1])[0])
            with DatasetWriter(package, kind="memory", producer={"kind": "script", "name": "test"}) as writer:
                writer.write(row)
            bare.write_text(json.dumps(row) + "\n", encoding="utf-8")
            manifest_hash = hashlib.sha256((package / "manifest.json").read_bytes()).hexdigest()
            single_args = train.build_parser().parse_args(["--demonstrations", str(package)])
            single = train._source_provenance(single_args)
            self.assertEqual(single["demonstrations_sha256"], manifest_hash)
            # Direct Path callers keep the previous single-path interface too.
            single_args.demonstrations = package
            self.assertEqual(train._source_provenance(single_args)["sources"], single["sources"])
            args = train.build_parser().parse_args(["--demonstrations", str(bare), str(package)])
            origin = train._source_provenance(args)
            self.assertEqual(origin["sources"], [
                {"path": str(bare.resolve()), "sha256": hashlib.sha256(bare.read_bytes()).hexdigest()},
                {"path": str(package.resolve()), "sha256": manifest_hash},
            ])
            self.assertIsNone(origin["demonstrations_sha256"])
            (package / "manifest.json").unlink()
            bare.unlink()
            (root / "latest.pt").write_bytes(b"resume")
            resumed_args = train.build_parser().parse_args(["--resume", "--checkpoint-dir", str(root)])
            resumed = train._source_provenance(
                resumed_args, checkpoint=SimpleNamespace(training_state={"provenance": origin})
            )
            self.assertEqual(resumed["sources"], origin["sources"])
            self.assertEqual(resumed["demonstrations"], origin["demonstrations"])
            self.assertEqual(resumed["history"], [{key: value for key, value in origin.items() if key != "history"}])

    def test_legacy_and_invalid_memory_packages_fail_before_optimizer_updates_or_game(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            legacy, invalid = root / "legacy", root / "invalid"
            with DatasetWriter(legacy, kind="legacy", producer={"kind": "legacy", "name": "test"}) as writer:
                writer.write({"schema": "auto_th10.legacy_trajectory", "schema_version": 1})
            row = to_row(trajectory([Action.RIGHT], [1])[0])
            row["observation"]["enemy_bullets"][0].pop("dx")
            with DatasetWriter(invalid, kind="memory", producer={"kind": "script", "name": "test"}) as writer:
                writer.write(row)
            for path, message in ((legacy, "found legacy"), (invalid, "missing.*dx")):
                with (
                    self.subTest(path=path),
                    mock.patch.object(train.torch.optim, "Adam") as optimizer,
                    mock.patch.object(train, "MemoryGymEnv") as environment,
                    mock.patch.object(train, "run_dagger_iteration") as dagger,
                    mock.patch.object(train, "run_ppo_iteration") as ppo,
                    contextlib.redirect_stderr(io.StringIO()) as errors,
                ):
                    code = train.main(["--demonstrations", str(path), "--checkpoint-dir", str(root / "out")])
                    self.assertEqual(code, 1)
                    self.assertRegex(errors.getvalue(), message)
                    optimizer.assert_not_called()
                    environment.assert_not_called()
                    dagger.assert_not_called()
                    ppo.assert_not_called()

    def test_changed_demonstrations_fail_before_optimizer_or_game(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            first, second = root / "first.jsonl", root / "second.jsonl"
            data = json.dumps(to_row(trajectory([Action.RIGHT], [1])[0])) + "\n"
            append = demonstrations._append_demonstrations
            for multiple in (False, True):
                with self.subTest(multiple=multiple):
                    first.write_text(data, encoding="utf-8")
                    second.write_text(data, encoding="utf-8")
                    paths = [first, second] if multiple else [first]

                    def load(path: pathlib.Path, **kwargs: object) -> object:
                        summary = append(path, **kwargs)
                        if path == paths[-1]:
                            replacement = root / "replacement.jsonl"
                            replacement.write_text(data + "\n", encoding="utf-8")
                            replacement.replace(first)
                        return summary

                    with (
                        mock.patch.object(demonstrations, "_append_demonstrations", side_effect=load),
                        mock.patch.object(train.torch.optim, "Adam") as optimizer,
                        mock.patch.object(train, "MemoryGymEnv") as environment,
                        mock.patch.object(train, "run_dagger_iteration") as dagger,
                        mock.patch.object(train, "run_ppo_iteration") as ppo,
                        contextlib.redirect_stderr(io.StringIO()) as errors,
                    ):
                        code = train.main([
                            "--demonstrations", *(str(path) for path in paths),
                            "--checkpoint-dir", str(root / "out"),
                        ])
                    self.assertEqual(code, 1, errors.getvalue())
                    self.assertIn(str(first), errors.getvalue())
                    self.assertIn("changed", errors.getvalue())
                    optimizer.assert_not_called()
                    environment.assert_not_called()
                    dagger.assert_not_called()
                    ppo.assert_not_called()
                    self.writer.add_text.assert_not_called()

    def test_truncated_bare_gzip_fails_before_optimizer_or_game(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            compressed = root / "truncated.jsonl.gz"
            data = json.dumps(to_row(trajectory([Action.RIGHT], [1])[0])) + "\n"
            compressed.write_bytes(gzip.compress(data.encode("utf-8"))[:-8])
            with (
                mock.patch.object(train.torch.optim, "Adam") as optimizer,
                mock.patch.object(train, "MemoryGymEnv") as environment,
                mock.patch.object(train, "run_dagger_iteration") as dagger,
                mock.patch.object(train, "run_ppo_iteration") as ppo,
                contextlib.redirect_stderr(io.StringIO()) as errors,
            ):
                code = train.main([
                    "--demonstrations", str(compressed),
                    "--checkpoint-dir", str(root / "out"),
                ])
            self.assertEqual(code, 1, errors.getvalue())
            self.assertIn("demonstrations were not loaded:", errors.getvalue())
            self.assertIn(str(compressed), errors.getvalue())
            self.assertIn("end-of-stream", errors.getvalue())
            optimizer.assert_not_called()
            environment.assert_not_called()
            dagger.assert_not_called()
            ppo.assert_not_called()
            self.writer.add_text.assert_not_called()

    def test_multiple_demonstrations_seed_shared_buffer_and_record_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            paths = [root / "first", root / "second"]
            for path in paths:
                with DatasetWriter(path, kind="memory", producer={"kind": "script", "name": "test"}) as writer:
                    for step in trajectory([Action.RIGHT] * 2, [1, 1]):
                        writer.write(to_row(step))
            with (
                mock.patch.object(train, "MemoryGymEnv", return_value=_FakeEnv()),
                mock.patch.object(train, "run_dagger_iteration", side_effect=KeyboardInterrupt) as run,
                contextlib.redirect_stderr(io.StringIO()),
                self.assertWarnsRegex(UserWarning, "retained 3 of 4"),
            ):
                code = train.main([
                    "--demonstrations", str(paths[0]), str(paths[1]), "--buffer-capacity", "3",
                    "--checkpoint-dir", str(root / "out"),
                ])
            self.assertEqual(code, 130)
            self.assertEqual(len(run.call_args.args[4]), 3)
            source_reports = [call.args[1] for call in self.writer.add_text.call_args_list if call.args[0] == "run/source"]
            self.assertEqual(len(source_reports), 1)
            provenance = json.loads(source_reports[0])
            self.assertEqual(provenance["sources"], [
                {"path": str(path.resolve()), "sha256": dataset_fingerprint(path)} for path in paths
            ])

    def test_legacy_resume_preserves_legacy_reward_and_schedule(self) -> None:
        args = train.build_parser().parse_args([])
        state = train._training_state(
            args, phase="ppo", iteration=2, dagger_completed=1, ppo_completed=1,
            beta=0.05, buffer=DaggerBuffer(), feature_size=FeatureSpec().size,
            rng=random.Random(3),
        )
        state["state_version"] = 3
        state["config"] = {key: state["config"][key] for key in train._LEGACY_TRAINING_CONFIG_KEYS}
        state.pop("curriculum")
        state.pop("provenance")
        checkpoint = SimpleNamespace(training_state=state, iteration=2, beta=0.05)
        restored = train.build_parser().parse_args([])

        train._restore_training_state(restored, checkpoint, schedule_overrides=set())

        self.assertEqual(restored.reward_mode, "shaped")
        self.assertEqual(restored.curriculum, "fixed")
        self.assertEqual(restored.imitation_epochs, 0)
        self.assertEqual(restored.gamma, args.gamma)
        self.assertIsNone(train._curriculum_for_run(restored, checkpoint, beta=0.05))

    def test_initialize_is_new_training_and_does_not_load_optimizer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            spec = FeatureSpec(max_bullets=1)
            model_spec = ModelSpec(spec.size, hidden_sizes=(8,))
            model = ActorCritic(model_spec)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.12)
            initial = root / "initial.pt"
            save_checkpoint(
                initial, iteration=9, beta=0.2, feature_spec=spec,
                action_spec=ActionSpec(), model_spec=model_spec,
                model=model, optimizer=optimizer,
            )
            env = _FakeEnv()
            with (
                mock.patch.object(train, "MemoryGymEnv", return_value=env),
                mock.patch.object(train, "run_dagger_iteration", side_effect=KeyboardInterrupt) as run,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                code = train.main([
                    "--initialize", str(initial), "--checkpoint-dir", str(root / "new"),
                ])
        self.assertEqual(code, 130)
        self.assertEqual(run.call_args.kwargs["beta"], 1.0)
        self.assertEqual(run.call_args.args[3].param_groups[0]["lr"], 3e-4)
        self.assertEqual(run.call_args.args[1].spec, model_spec)

    def test_hyperparameters_name_the_fixed_input_backend(self) -> None:
        args = train.build_parser().parse_args([])

        train._write_hyperparameters(self.writer, args)

        text = self.writer.add_text.call_args.args[1]
        values = json.loads(
            text.removeprefix("```json\n").removesuffix("\n```")
        )
        self.assertEqual(values["input_backend"], "background")

    def test_iteration_metrics_are_grouped_for_tensorboard(self) -> None:
        updates = (
            SimpleNamespace(total=4.0, movement=3.0, bomb=1.0),
            SimpleNamespace(total=2.0, movement=1.0, bomb=1.0),
        )
        samples = (
            SimpleNamespace(
                reward=1.5,
                frames=2,
                learner_action=SimpleNamespace(movement=3),
                teacher_action=SimpleNamespace(movement=3, bomb=True),
                used_teacher=True,
            ),
            SimpleNamespace(
                reward=-0.5,
                frames=1,
                learner_action=SimpleNamespace(movement=2),
                teacher_action=SimpleNamespace(movement=4, bomb=False),
                used_teacher=False,
            ),
        )
        rollout = SimpleNamespace(
            samples=samples,
            terminated=False,
            truncated=False,
            boundary_reward=0.0,
            boundary_frames=0,
            episode_frames=3,
        )

        train._log_update_metrics(
            self.writer,
            iteration=7,
            beta=0.25,
            buffer_size=50,
            updates=updates,
        )
        train._log_dagger_rollout_metrics(self.writer, rollout, iteration=7)

        self.writer.add_scalar.assert_has_calls(
            (
                mock.call("loss/total", 3.0, 7),
                mock.call("loss/movement", 2.0, 7),
                mock.call("loss/bomb", 1.0, 7),
                mock.call("rollout/reward", 1.0, 7),
                mock.call("rollout/steps", 2, 7),
                mock.call("rollout/frames", 3, 7),
                mock.call("validation/preupdate_movement_accuracy", 0.5, 7),
                mock.call("rollout/bomb_label_rate", 0.5, 7),
                mock.call("rollout/teacher_execution_rate", 0.5, 7),
            ),
            any_order=True,
        )

    def test_episode_frames_use_the_environment_total_across_rollouts(self) -> None:
        first = SimpleNamespace(
            samples=(
                SimpleNamespace(
                    reward=1.0,
                    episode_frames=100,
                    executed_action=SimpleNamespace(bomb=False),
                ),
            ),
            boundary_reward=0.0,
            episode_frames=100,
        )
        second = SimpleNamespace(
            samples=(
                SimpleNamespace(
                    reward=2.0,
                    episode_frames=205,
                    executed_action=SimpleNamespace(bomb=True),
                ),
            ),
            boundary_reward=-2.0,
            episode_frames=205,
        )

        reward, frames, bombs = train._accumulate_episode(
            first, reward=0.0, frames=0, bombs=0
        )
        reward, frames, bombs = train._accumulate_episode(
            second, reward=reward, frames=frames, bombs=bombs
        )

        self.assertEqual(reward, 1.0)
        self.assertEqual(frames, 205)
        self.assertEqual(bombs, 1)

    def test_an_interrupted_run_reports_the_iteration_it_stopped_in(self) -> None:
        env = _FakeEnv()
        stderr = io.StringIO()

        with (
            mock.patch.object(train, "MemoryGymEnv", return_value=env),
            mock.patch.object(train, "run_dagger_iteration", side_effect=KeyboardInterrupt),
            contextlib.redirect_stderr(stderr),
        ):
            code = train.main([])

        self.assertEqual(code, 130)
        self.assertIn(
            "training interrupted during dagger at iteration 1", stderr.getvalue()
        )
        self.assertTrue(env.closed)

    def test_a_runtime_refusal_keeps_its_traceback_and_cleans_up(self) -> None:
        env = _FakeEnv()

        with (
            mock.patch.object(train, "MemoryGymEnv", return_value=env),
            mock.patch.object(
                train,
                "run_dagger_iteration",
                side_effect=NotInStage("lost stage"),
            ),
            self.assertRaisesRegex(NotInStage, "lost stage"),
        ):
            train.main([])

        self.assertTrue(env.closed)
        self.writer.close.assert_called_once_with()

    def test_an_interrupt_while_attaching_still_stops_cleanly(self) -> None:
        stderr = io.StringIO()

        with (
            mock.patch.object(train, "MemoryGymEnv", side_effect=KeyboardInterrupt),
            contextlib.redirect_stderr(stderr),
        ):
            code = train.main([])

        self.assertEqual(code, 130)
        self.assertIn(
            "training interrupted during dagger at iteration 0", stderr.getvalue()
        )

    def test_failed_second_reset_keeps_the_teacher_history_and_pending_annotation(self) -> None:
        dangerous = observe(make_snapshot(
            player=(0.0, 400.0), power=20,
            enemy_bullets=(make_bullet(0.0, 400.0),),
        ))
        clear = observe(make_snapshot(player=(0.0, 400.0), power=20))
        env = _FakeEnv()
        env.raw_observation = observe(make_snapshot(lives=-1, game_over=True))
        teacher = train.EvasiveTeacher(EvasivePolicy(bomb_cooldown_frames=5))
        pending = []
        failure = NotInStage("second reset refused")

        def run_iteration(*args: object, **kwargs: object) -> object:
            self.assertIs(args[2], teacher)
            bomb = teacher.annotate(dangerous)
            self.assertTrue(bomb.bomb)
            teacher.feedback(bomb, frames=1)
            pending.append(teacher.annotate(clear))
            sample = SimpleNamespace(
                reward=0.0, frames=1, episode_frames=1,
                teacher_action=bomb.action, learner_action=ModelAction(0, False),
                executed_action=bomb.action, used_teacher=True,
                teacher_safe_movements=bomb.safe_movements,
            )
            return SimpleNamespace(
                rollout=SimpleNamespace(
                    samples=(sample,), terminated=True, truncated=False,
                    boundary_reward=0.0, boundary_frames=0, episode_frames=1,
                ),
                next_features="terminal", updates=(),
            )

        with tempfile.TemporaryDirectory() as directory:
            with (
                mock.patch.object(train, "MemoryGymEnv", return_value=env),
                mock.patch.object(env, "reset", side_effect=[("features", {}), failure]) as reset_env,
                mock.patch.object(train, "EvasiveTeacher", return_value=teacher),
                mock.patch.object(teacher, "reset", wraps=teacher.reset) as reset_teacher,
                mock.patch.object(train, "ActorCritic"),
                mock.patch.object(train.torch.optim, "Adam"),
                mock.patch.object(train, "_source_provenance", return_value={}),
                mock.patch.object(train, "run_dagger_iteration", side_effect=run_iteration) as run,
                mock.patch.object(train, "run_ppo_iteration") as ppo,
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(NotInStage) as raised,
            ):
                train.main([
                    "--dagger-iterations", "2", "--ppo-iterations", "0",
                    "--curriculum", "fixed", "--checkpoint-dir", directory,
                ])

        self.assertIs(raised.exception, failure)
        self.assertEqual(reset_env.call_count, 2)
        reset_teacher.assert_called_once_with()
        run.assert_called_once()
        ppo.assert_not_called()
        self.assertTrue(env.closed)
        self.writer.close.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "feedback"):
            teacher.annotate(dangerous)
        teacher.feedback(pending[0], frames=0)
        self.assertFalse(teacher.annotate(dangerous).bomb)

    def test_an_interrupt_before_the_first_iteration_closes_the_environment(self) -> None:
        env = mock.Mock()
        env.reset.side_effect = KeyboardInterrupt
        stderr = io.StringIO()

        with (
            mock.patch.object(train, "MemoryGymEnv", return_value=env),
            contextlib.redirect_stderr(stderr),
        ):
            code = train.main([])

        self.assertEqual(code, 130)
        self.assertIn(
            "training interrupted during dagger at iteration 0", stderr.getvalue()
        )
        env.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
