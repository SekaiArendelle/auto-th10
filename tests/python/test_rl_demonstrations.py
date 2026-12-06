import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np
import torch

from auto_th10 import Action, Point, Th10Env, Transition
from fakes import make_bullet, make_enemy, make_laser, make_snapshot, observe
from training.dataset import to_row
from training.demonstrations import load_demonstrations, load_demonstrations_with_summary
from training.loop import Step
from training.rl import gym_env as gym_env_module
from training.rl.actions import encode_action
from training.rl.features import FeatureSpec
from training.rl.gym_env import MemoryGymEnv
from training.trajectories import DatasetWriter


def trajectory(
    actions: list[Action],
    frames: list[int],
    *,
    episode: int = 0,
    terminal: bool = True,
    powers: list[int] | None = None,
) -> list[Step]:
    """Full memory rows, with distinct snapshots to expose continuity mistakes."""
    observations = [
        observe(make_snapshot(
            player=(float(index), 400.0),
            score=episode * 100 + index,
            power=40 if powers is None else powers[index],
            lives=-1 if terminal and index == len(actions) else 2,
            game_over=terminal and index == len(actions),
            enemies=(make_enemy(10.0, 20.0),),
            enemy_bullets=(make_bullet(20.0, 40.0, dx=-1.5, dy=2.5),),
            enemy_lasers=(make_laser(40.0, 50.0, radian=0.5),),
            resources=(Point(5.0, 6.0),),
        ))
        for index in range(len(actions) + 1)
    ]
    return [
        Step(
            episode=episode,
            index=index,
            observation=observations[index],
            action=action,
            reward=float(index) - 0.25,
            next_observation=observations[index + 1],
            terminated=terminal and index == len(actions) - 1,
            frames=frames[index],
        )
        for index, action in enumerate(actions)
    ]


class DemonstrationTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "teacher.jsonl"
        self.spec = FeatureSpec(max_enemies=1, max_bullets=2, max_lasers=1, max_resources=1)
        self.steps = trajectory([Action.RIGHT, Action.LEFT], [3, 0])

    def write_rows(self, rows: list[dict[str, object]]) -> None:
        self.path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def write_steps(self, steps: list[Step]) -> None:
        self.write_rows([to_row(step) for step in steps])

    def test_labels_are_recorded_actions_with_only_recorded_movement_safe(self) -> None:
        self.write_steps(self.steps)
        buffer, summary = load_demonstrations_with_summary(self.path, feature_spec=self.spec)
        state = buffer.state_dict(feature_size=self.spec.size)

        self.assertEqual(len(buffer), 2)
        self.assertEqual(summary.transitions, 2)
        self.assertEqual(summary.completed_episodes, 1)
        self.assertEqual(summary.incomplete_episodes, ())
        self.assertEqual(summary.frames, 3)
        self.assertEqual(state["frames"].tolist(), [3, 0])
        self.assertEqual(state["episode_frames"].tolist(), [3, 3])
        self.assertEqual(state["rewards"].tolist(), [-0.25, 0.75])
        self.assertEqual(state["used_teacher"].tolist(), [True, True])
        self.assertEqual(state["terminated"].tolist(), [False, True])
        self.assertEqual(state["truncated"].tolist(), [False, False])
        self.assertTrue(torch.equal(state["teacher_actions"], state["learner_actions"]))
        self.assertTrue(torch.equal(state["teacher_actions"], state["executed_actions"]))
        self.assertEqual(state["teacher_safe_movements"].sum(dim=1).tolist(), [1, 1])
        self.assertTrue(bool(state["teacher_safe_movements"].gather(
            1, state["teacher_actions"][:, :1]
        ).all().item()))
        self.assertEqual(
            state["teacher_actions"][:, 0].tolist(),
            [encode_action(step.action).movement for step in self.steps],
        )

    def test_history_matches_gym_for_unavailable_bombs_cooldown_and_real_resets(self) -> None:
        first = trajectory(
            [
                Action.RIGHT | Action.BOMB,
                Action.RIGHT | Action.BOMB,
                Action.RIGHT | Action.FOCUS | Action.BOMB,
                Action.LEFT,
                Action.LEFT | Action.BOMB,
                Action.NONE,
            ],
            [2, 3, 4, 240, 2, 0],
            powers=[19, 40, 40, 40, 40, 20, 20],
        )
        second = trajectory([Action.RIGHT], [1], episode=1)
        self.write_steps(first + second)
        buffer = load_demonstrations(self.path, feature_spec=self.spec)
        actual = buffer.state_dict(feature_size=self.spec.size)
        core = mock.Mock(spec=Th10Env)
        core.session = mock.Mock()
        groups = iter((first, second))
        current = iter(())

        def reset() -> object:
            nonlocal current
            group = next(groups)
            current = iter(group)
            core.frames = 0
            return group[0].observation

        def step(action: Action) -> Transition:
            recorded = next(current)
            self.assertEqual(encode_action(action), encode_action(recorded.action))
            core.frames += recorded.frames
            return Transition(
                observation=recorded.observation,
                action=recorded.action,
                next_observation=recorded.next_observation,
                frames=recorded.frames,
                terminated=recorded.terminated,
            )

        core.reset.side_effect = reset
        core.step.side_effect = step
        with mock.patch.object(gym_env_module, "Th10Env", return_value=core):
            env = MemoryGymEnv(feature_spec=self.spec)
        self.addCleanup(env.close)
        expected = []
        bomb_ages = []
        for group in (first, second):
            features, _ = env.reset()
            for recorded in group:
                expected.append(features)
                model_action = encode_action(recorded.action)
                features, _, _, _, info = env.step(np.asarray(
                    (model_action.movement, int(model_action.bomb)), dtype=np.int64
                ))
                bomb_ages.append(info["frames_since_bomb"])

        np.testing.assert_array_equal(actual["features"].numpy(), np.stack(expected))
        self.assertEqual(bomb_ages, [None, 2, 6, 246, 1, 1, None])
        self.assertEqual(actual["episode_frames"].tolist(), [2, 5, 9, 249, 251, 251, 1])
        self.assertEqual(actual["features"][-1, 7].item(), 1.0)
        self.assertEqual(actual["features"][-1, 12:29].count_nonzero().item(), 0)

    def test_incomplete_final_episode_is_usable_and_explicitly_reported(self) -> None:
        self.write_steps(trajectory([Action.SHOOT], [2], terminal=False))
        buffer, summary = load_demonstrations_with_summary(self.path, feature_spec=self.spec)

        self.assertEqual(summary.completed_episodes, 0)
        self.assertEqual(summary.incomplete_episodes, (0,))
        state = buffer.state_dict(feature_size=self.spec.size)
        self.assertEqual(state["terminated"].tolist(), [False])
        self.assertEqual(state["truncated"].tolist(), [True])
        with self.assertWarnsRegex(UserWarning, "incomplete final episode"):
            loaded = load_demonstrations(self.path, feature_spec=self.spec)
        self.assertEqual(len(loaded), 1)

    def test_capacity_is_bounded_but_history_and_source_counts_cover_evicted_rows(self) -> None:
        steps = trajectory([Action.RIGHT, Action.RIGHT, Action.RIGHT], [2, 3, 1])
        self.write_steps(steps)
        buffer, summary = load_demonstrations_with_summary(
            self.path, feature_spec=self.spec, capacity=1
        )
        state = buffer.state_dict(feature_size=self.spec.size)

        self.assertEqual(summary.transitions, 3)
        self.assertEqual(summary.discarded_samples, 2)
        self.assertEqual(summary.retained_samples, 1)
        self.assertEqual(state["episode_frames"].tolist(), [6])
        self.assertAlmostEqual(state["features"][0, 29].item(), 5.0 / 120.0)
        with self.assertWarnsRegex(UserWarning, "retained 1 of 3"):
            load_demonstrations(self.path, feature_spec=self.spec, capacity=1)

    def test_schema_one_and_2024_rect_only_labels_are_rejected_without_filling(self) -> None:
        old_row = to_row(self.steps[0])
        old_row["schema_version"] = 1
        old_row.pop("frames")
        legacy = {
            "player": [0.0, 400.0],
            "enemy_bullets": [[1.0, 2.0, 6.0, 6.0]],
            "action": int(Action.RIGHT),
        }
        for row in (old_row, legacy):
            with self.subTest(row=row):
                self.write_rows([row])
                with self.assertRaisesRegex(ValueError, "schema 1 and legacy/2024"):
                    load_demonstrations(self.path, feature_spec=self.spec)

    def test_fields_types_values_and_gameplay_action_vocabulary_are_strict(self) -> None:
        cases = [
            ("frames missing", lambda row: row.pop("frames"), "missing.*frames"),
            ("extra field", lambda row: row.update(screen="menu"), "unexpected.*screen"),
            ("bool episode", lambda row: row.update(episode=True), "episode.*integer"),
            ("float step", lambda row: row.update(step=0.0), "step.*integer"),
            ("bool action", lambda row: row.update(action=True), "action.*integer"),
            ("negative action", lambda row: row.update(action=-1), "action.*integer"),
            ("escape", lambda row: row.update(action=int(Action.ESCAPE)), "gameplay"),
            ("unknown key", lambda row: row.update(action=1 << 20), "gameplay"),
            ("opposite directions", lambda row: row.update(action=int(Action.LEFT | Action.RIGHT)), "LEFT and RIGHT"),
            ("negative frames", lambda row: row.update(frames=-1), "frames.*integer"),
            ("float frames", lambda row: row.update(frames=1.5), "frames.*integer"),
            ("bool frames", lambda row: row.update(frames=False), "frames.*integer"),
            ("zero live frames", lambda row: row.update(frames=0), "terminal.*zero frames"),
            ("int terminal", lambda row: row.update(terminated=0), "terminated.*boolean"),
            ("wrong terminal", lambda row: row.update(terminated=True), "terminated.*match"),
            ("nan reward", lambda row: row.update(reward=float("nan")), "non-finite"),
            ("bool reward", lambda row: row.update(reward=True), "finite number"),
            ("infinite player", lambda row: row["observation"]["player"].update(x=float("inf")), "non-finite"),
            ("bool game over", lambda row: row["observation"].update(game_over=0), "boolean"),
            ("string power", lambda row: row["observation"].update(power="20"), "power.*integer"),
            ("lives mismatch", lambda row: row["observation"].update(lives=-1), "game_over.*lives"),
            ("menu-shaped snapshot", lambda row: row.update(observation={"screen": "menu"}), "missing"),
            ("missing velocity", lambda row: row["observation"]["enemy_bullets"][0].pop("dx"), "missing.*dx"),
            ("missing next velocity", lambda row: row["next_observation"]["enemy_bullets"][0].pop("dy"), "missing.*dy"),
            ("negative size", lambda row: row["observation"]["enemies"][0].update(width=-1), "width.*negative"),
            ("wrong resources", lambda row: row["next_observation"].update(resources={}), "resources.*array"),
        ]
        for label, mutate, message in cases:
            with self.subTest(label=label):
                row = copy.deepcopy(to_row(self.steps[0]))
                mutate(row)
                self.write_rows([row])
                with self.assertRaisesRegex(ValueError, message) as error:
                    load_demonstrations(self.path, feature_spec=self.spec)
                self.assertIn(f"{self.path}:1:", str(error.exception))

    def test_json_duplicate_keys_blank_lines_and_numeric_overflow_are_rejected(self) -> None:
        valid = json.dumps(to_row(self.steps[0]))
        cases = [
            ("", "no demonstration"),
            ("\n", "Expecting value"),
            ("[]\n", "schema 2"),
            (valid[:-1] + ', "action": 0}\n', "duplicate JSON field"),
            (valid.replace('"reward": -0.25', '"reward": 1e9999'), "finite number"),
        ]
        for text, message in cases:
            with self.subTest(text=text):
                self.path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_demonstrations(self.path, feature_spec=self.spec)

    def test_episode_and_transition_continuity_are_validated(self) -> None:
        rows = [to_row(step) for step in self.steps]
        cases = []
        first_not_zero = copy.deepcopy(rows)
        first_not_zero[0]["step"] = 4
        cases.append((first_not_zero, "begin at step 0"))
        skipped_step = copy.deepcopy(rows)
        skipped_step[1]["step"] = 2
        cases.append((skipped_step, "step numbers.*consecutive"))
        duplicate_step = copy.deepcopy(rows)
        duplicate_step[1]["step"] = 0
        cases.append((duplicate_step, "step numbers.*consecutive"))
        disconnected = copy.deepcopy(rows)
        disconnected[1]["observation"]["score"] = 999
        cases.append((disconnected, "previous next_observation"))
        fresh = to_row(trajectory([Action.NONE], [1], episode=1)[0])
        cases.append(([rows[0], fresh], "terminal previous episode"))
        skipped_episode = copy.deepcopy(fresh)
        skipped_episode["episode"] = 2
        cases.append((rows + [skipped_episode], "episode numbers.*consecutive"))
        continuation = copy.deepcopy(rows[0])
        continuation["step"] = 2
        cases.append((rows + [continuation], "terminal episode.*further steps"))
        terminal_observation = copy.deepcopy(rows[0])
        terminal_observation["observation"].update(game_over=True, lives=-1)
        cases.append(([terminal_observation], "live gameplay snapshot"))
        for data, message in cases:
            with self.subTest(message=message):
                self.write_rows(data)
                with self.assertRaisesRegex(ValueError, message):
                    load_demonstrations(self.path, feature_spec=self.spec)

    def test_directory_and_bare_gzip_preserve_exact_memory_samples(self) -> None:
        self.write_steps(self.steps)
        compressed = self.path.with_suffix(".jsonl.gz")
        with gzip.open(compressed, "wt", encoding="utf-8") as stream:
            stream.write(self.path.read_text(encoding="utf-8"))
        directory = self.path.parent / "memory"
        with DatasetWriter(directory, kind="memory", producer={"kind": "script", "name": "fixed"}) as writer:
            for step in self.steps:
                writer.write(to_row(step))
        expected, _ = load_demonstrations_with_summary(self.path, feature_spec=self.spec)
        expected_state = expected.state_dict(feature_size=self.spec.size)
        for path in (compressed, directory):
            with self.subTest(path=path):
                actual, summary = load_demonstrations_with_summary(path, feature_spec=self.spec)
                for name, value in actual.state_dict(feature_size=self.spec.size).items():
                    if isinstance(value, torch.Tensor):
                        self.assertTrue(torch.equal(value, expected_state[name]), name)
                self.assertEqual(summary.transitions, 2)
                self.assertEqual(summary.sources[0].path, path)

    def test_truncated_bare_gzip_raises_value_error_with_source_path(self) -> None:
        self.write_steps(self.steps)
        compressed = self.path.with_suffix(".jsonl.gz")
        compressed.write_bytes(gzip.compress(self.path.read_bytes())[:-8])
        with self.assertRaises(ValueError) as error:
            load_demonstrations_with_summary(compressed, feature_spec=self.spec)
        self.assertIn(str(compressed), str(error.exception))
        self.assertIn("end-of-stream", str(error.exception))

    def test_legacy_package_is_rejected_before_encoding(self) -> None:
        directory = self.path.parent / "legacy"
        with DatasetWriter(directory, kind="legacy", producer={"kind": "legacy", "name": "test"}) as writer:
            writer.write({"schema": "auto_th10.legacy_trajectory", "schema_version": 1})
        with (
            mock.patch("training.demonstrations.MemoryFeatureEncoder.encode") as encode,
            self.assertRaisesRegex(ValueError, "expected memory dataset, found legacy"),
        ):
            load_demonstrations_with_summary(directory, feature_spec=self.spec)
        encode.assert_not_called()

    def test_package_still_requires_strict_memory_snapshot_validation(self) -> None:
        directory = self.path.parent / "invalid-memory"
        row = to_row(self.steps[0])
        row["observation"]["enemy_bullets"][0].pop("dx")
        with DatasetWriter(directory, kind="memory", producer={"kind": "script", "name": "test"}) as writer:
            writer.write(row)
        with self.assertRaisesRegex(ValueError, "missing.*dx"):
            load_demonstrations_with_summary(directory, feature_spec=self.spec)

    def test_package_validates_attachment_hashes_and_counts_before_encoding(self) -> None:
        for fault in ("attachment", "count"):
            with self.subTest(fault=fault):
                directory = self.path.parent / fault
                with DatasetWriter(directory, kind="memory", producer={"kind": "script", "name": "test"}) as writer:
                    writer.write(to_row(self.steps[0]))
                    (writer.staging_path / "notes.txt").write_text("original", encoding="utf-8")
                    writer.add_attachment("notes.txt", role="notes")
                if fault == "attachment":
                    (directory / "notes.txt").write_text("tampered", encoding="utf-8")
                else:
                    manifest_path = directory / "manifest.json"
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    manifest["record_count"] += 1
                    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                with (
                    mock.patch("training.demonstrations.MemoryFeatureEncoder.encode") as encode,
                    self.assertRaises(ValueError),
                ):
                    load_demonstrations_with_summary(directory, feature_spec=self.spec)
                encode.assert_not_called()

    def test_ordered_sources_reset_episode_bomb_and_movement_histories(self) -> None:
        groups = (
            trajectory([Action.RIGHT | Action.BOMB, Action.RIGHT], [2, 3], terminal=False),
            trajectory([Action.LEFT, Action.LEFT], [4, 0]),
            trajectory([Action.SHOOT], [1], terminal=False),
        )
        paths = []
        expected = []
        for index, steps in enumerate(groups):
            path = self.path.parent / f"source-{index}.jsonl"
            path.write_text("".join(json.dumps(to_row(step)) + "\n" for step in steps), encoding="utf-8")
            paths.append(path)
            local, _ = load_demonstrations_with_summary(path, feature_spec=self.spec)
            expected.append(local.state_dict(feature_size=self.spec.size)["features"])
        # Loading sources must append directly, without feature tensor round trips.
        with (
            mock.patch("training.demonstrations.DaggerBuffer.state_dict", side_effect=AssertionError("tensor copy")),
            mock.patch("training.demonstrations.DaggerBuffer.from_state_dict", side_effect=AssertionError("tensor copy")),
        ):
            buffer, summary = load_demonstrations_with_summary(tuple(paths), feature_spec=self.spec)
        state = buffer.state_dict(feature_size=self.spec.size)
        self.assertTrue(torch.equal(state["features"], torch.cat(expected)))
        self.assertEqual(state["episode_frames"].tolist(), [2, 5, 4, 4, 1])
        self.assertEqual(state["truncated"].tolist(), [False, True, False, False, True])
        self.assertEqual(state["terminated"].tolist(), [False, False, False, True, False])
        self.assertEqual(summary.incomplete_episodes, (0, 2))
        self.assertEqual(summary.episodes, 3)
        self.assertEqual(summary.completed_episodes, 1)
        self.assertEqual([item.incomplete_episodes for item in summary.sources], [(0,), (), (0,)])
        with warnings.catch_warnings(record=True) as reports:
            warnings.simplefilter("always")
            load_demonstrations(paths, feature_spec=self.spec)
        self.assertEqual(len(reports), 2)
        for report, path in zip(reports, (paths[0], paths[2]), strict=True):
            self.assertIn(f"episode 0 in {path}", str(report.message))

    def test_multiple_sources_share_capacity_and_report_final_source_retention(self) -> None:
        paths = []
        for index, count in enumerate((3, 3, 1)):
            path = self.path.parent / f"source-{index}.jsonl"
            steps = trajectory([Action.RIGHT] * count, [1] * count)
            path.write_text("".join(json.dumps(to_row(step)) + "\n" for step in steps), encoding="utf-8")
            paths.append(path)
        buffer, summary = load_demonstrations_with_summary(paths, feature_spec=self.spec, capacity=4)
        self.assertEqual(len(buffer), 4)
        self.assertEqual(summary.transitions, 7)
        self.assertEqual(summary.retained_samples, 4)
        self.assertEqual(summary.discarded_samples, 3)
        self.assertEqual([item.transitions for item in summary.sources], [3, 3, 1])
        self.assertEqual([item.retained_samples for item in summary.sources], [0, 3, 1])
        self.assertEqual(buffer.state_dict(feature_size=self.spec.size)["episode_frames"].tolist(), [1, 2, 3, 1])
        with self.assertWarnsRegex(UserWarning, "retained 4 of 7.*evicted 3") as report:
            load_demonstrations(paths, feature_spec=self.spec, capacity=4)
        for path, retained in zip(paths, (0, 3, 1), strict=True):
            self.assertIn(f"{path}: {retained}/", str(report.warning))

    def test_source_boundaries_do_not_relax_internal_continuity_checks(self) -> None:
        self.write_steps(self.steps)
        second = self.path.parent / "second.jsonl"
        invalid = trajectory([Action.LEFT], [1], terminal=False)
        invalid += trajectory([Action.RIGHT], [1], episode=1)
        second.write_text("".join(json.dumps(to_row(step)) + "\n" for step in invalid), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "terminal previous episode") as error:
            load_demonstrations_with_summary([self.path, second], feature_spec=self.spec)
        self.assertIn(f"{second}:2:", str(error.exception))
        for paths in ([], ["not-a-path"], {self.path}):
            with self.subTest(paths=paths), self.assertRaises((TypeError, ValueError)):
                load_demonstrations_with_summary(paths, feature_spec=self.spec)

    def test_loading_is_read_only(self) -> None:
        self.write_steps(self.steps)
        original = self.path.read_bytes()
        load_demonstrations(self.path, feature_spec=self.spec)
        self.assertEqual(self.path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
