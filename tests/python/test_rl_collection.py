from dataclasses import asdict, replace
import hashlib
import inspect
import pathlib
import unittest
from unittest import mock

from auto_th10 import Action, NotInStage
from fakes import FakeSession, make_bullet, make_enemy, make_environment, make_snapshot, observe
from training import collect
from training.collection import EvasiveCollectionPolicy, TEACHER_SEMANTICS_VERSION
from training.loop import Step, run_episode, run_episodes
from training.policy import EvasivePolicy
from training.rl.actions import encode_action
from training.rl.features import FeatureSpec, MemoryFeatureEncoder
from training.rl.teacher import EvasiveTeacher


class EvasiveCollectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clear = observe(make_snapshot(player=(0.0, 400.0), power=20))
        self.dangerous = observe(replace(
            self.clear.snapshot, enemy_bullets=(make_bullet(0.0, 400.0),),
        ))
        self.step = Step(
            episode=0, index=0, observation=self.dangerous, action=Action.NONE,
            reward=0.0, next_observation=self.dangerous, terminated=False,
        )

    def test_the_seventeenth_enemy_cannot_change_an_identical_feature_label(self) -> None:
        visible = tuple(
            make_enemy(x, 300.0) for x in (-100.0, 100.0) for _ in range(8)
        )
        observations = [
            observe(replace(
                self.clear.snapshot, enemies=visible + (make_enemy(x, 0.0),),
            ))
            for x in (-40.0, 40.0)
        ]
        encoder = MemoryFeatureEncoder()
        self.assertEqual(encoder.encode(observations[0]), encoder.encode(observations[1]))
        raw_actions = [EvasivePolicy().decide(observation) for observation in observations]
        self.assertTrue(raw_actions[0] & Action.LEFT)
        self.assertTrue(raw_actions[1] & Action.RIGHT)

        actions = []
        for observation in observations:
            policy = EvasiveCollectionPolicy()
            action = policy.decide(observation)
            online_label = EvasiveTeacher().annotate(observation)
            self.assertEqual(encode_action(action), online_label.action)
            actions.append(action)
        self.assertEqual(actions[0], actions[1])
        self.assertEqual(len(observations[0].snapshot.enemies), 17)

    def test_actual_frames_four_two_one_expire_the_bomb_cooldown(self) -> None:
        policy = EvasiveCollectionPolicy(EvasivePolicy(bomb_cooldown_frames=5))
        bombs = []
        for index, frames in enumerate((4, 2, 1)):
            action = policy.decide(self.dangerous)
            bombs.append(bool(action & Action.BOMB))
            policy.feedback(replace(self.step, index=index, action=action, frames=frames))

        self.assertEqual(bombs, [True, False, True])

    def test_feedback_uses_the_executed_action_instead_of_the_annotation(self) -> None:
        for observation, actual_action, next_bomb in (
            (self.dangerous, Action.LEFT, True),
            (self.clear, Action.RIGHT | Action.BOMB, False),
        ):
            with self.subTest(actual_action=actual_action):
                policy = EvasiveCollectionPolicy(EvasivePolicy(bomb_cooldown_frames=10))
                advised = policy.decide(observation)
                self.assertNotEqual(bool(advised & Action.BOMB), bool(actual_action & Action.BOMB))
                with mock.patch.object(
                    policy.teacher, "feedback", wraps=policy.teacher.feedback,
                ) as feedback:
                    policy.feedback(replace(self.step, action=actual_action, frames=4))
                feedback.assert_called_once_with(encode_action(actual_action), frames=4)
                self.assertEqual(bool(policy.decide(self.dangerous) & Action.BOMB), next_bomb)

    def test_zero_frame_terminal_feedback_is_not_clamped(self) -> None:
        policy = EvasiveCollectionPolicy()
        action = policy.decide(self.clear)
        with mock.patch.object(
            policy.teacher, "feedback", wraps=policy.teacher.feedback,
        ) as feedback:
            policy.feedback(replace(
                self.step, action=action, frames=0, terminated=True,
                next_observation=observe(replace(
                    self.clear.snapshot, lives=-1, game_over=True,
                )),
            ))
        feedback.assert_called_once_with(encode_action(action), frames=0)

    def test_shooting_counts_successful_decisions_instead_of_frames(self) -> None:
        policy = EvasiveCollectionPolicy()
        shooting = []
        for frames in (4, 2, 1, 0):
            action = policy.decide(self.clear)
            shooting.append(bool(action & Action.SHOOT))
            policy.feedback(replace(self.step, action=action, frames=frames))

        self.assertEqual(shooting, [True, False, True, False])

    def test_combat_holds_shoot_and_uses_the_same_decision_counter(self) -> None:
        policy = EvasiveCollectionPolicy()
        shooting = []
        for observation in (self.dangerous, self.dangerous, self.dangerous, self.clear):
            action = policy.decide(observation)
            shooting.append(bool(action & Action.SHOOT))
            policy.feedback(replace(self.step, action=action, frames=1))

        self.assertEqual(shooting, [True, True, True, False])

    def test_custom_bounds_do_not_change_the_raw_snapshot_shooting_rule(self) -> None:
        spec = FeatureSpec(max_enemies=0, max_bullets=0, max_lasers=0, max_resources=0)
        policy = EvasiveCollectionPolicy(feature_spec=spec)
        self.assertEqual(policy.teacher.feature_spec, spec)
        for _ in range(2):
            action = policy.decide(self.dangerous)
            self.assertFalse(action & Action.BOMB)
            self.assertTrue(action & Action.SHOOT)
            policy.feedback(replace(self.step, action=action))

    def test_a_cap_preserves_cooldown_pending_advice_and_shoot_phase(self) -> None:
        policy = EvasiveCollectionPolicy()
        env = make_environment(FakeSession(snapshots=(self.dangerous.snapshot,)))
        pending = []

        def feedback_and_query(step: Step) -> None:
            policy.feedback(step)
            pending.append(policy.decide(self.clear))

        result = run_episode(
            env, policy, max_steps=1, on_reset=policy.reset,
            on_step=feedback_and_query,
        )

        self.assertEqual(result.ending, "step_limit")
        self.assertFalse(pending[0] & Action.SHOOT)
        with self.assertRaisesRegex(RuntimeError, "feedback"):
            policy.decide(self.dangerous)
        policy.feedback(replace(self.step, action=pending[0], frames=0))
        self.assertFalse(policy.decide(self.dangerous) & Action.BOMB)

    def test_successful_new_start_clears_history_but_terminal_return_does_not(self) -> None:
        policy = EvasiveCollectionPolicy()
        terminal = replace(self.clear.snapshot, lives=-1, game_over=True)
        env = make_environment(FakeSession(snapshots=(
            self.dangerous.snapshot, terminal,
            self.clear.snapshot, self.dangerous.snapshot, terminal,
        )))
        steps = []
        pending = []

        def record(step: Step) -> None:
            policy.feedback(step)
            steps.append(step)
            if step.terminated:
                pending.append(policy.decide(self.clear))

        results = run_episodes(
            env, policy, 2, max_steps=None, on_reset=policy.reset,
            on_step=record,
        )

        self.assertEqual([result.ending for result in results], ["game_over"] * 2)
        self.assertEqual([bool(step.action & Action.BOMB) for step in steps], [True, False, True])
        self.assertTrue(all(step.action & Action.SHOOT for step in steps))
        self.assertEqual([bool(action & Action.SHOOT) for action in pending], [False, True])
        self.assertTrue(all(
            step.next_observation.snapshot.lives == -1
            and step.next_observation.snapshot.game_over
            for step in steps if step.terminated
        ))
        with self.assertRaisesRegex(RuntimeError, "feedback"):
            policy.decide(self.dangerous)
        policy.feedback(replace(self.step, action=pending[-1], frames=0))
        self.assertFalse(policy.decide(self.dangerous) & Action.BOMB)

    def test_failed_reset_preserves_cooldown_pending_advice_and_shoot_phase(self) -> None:
        policy = EvasiveCollectionPolicy()
        action = policy.decide(self.dangerous)
        policy.feedback(replace(self.step, action=action, frames=1))
        pending = policy.decide(self.clear)
        self.assertFalse(pending & Action.SHOOT)
        env = mock.Mock(frames=0)
        failure = NotInStage("reset refused")
        env.reset.side_effect = failure
        with self.assertRaises(NotInStage) as raised:
            run_episode(env, policy, on_reset=policy.reset)

        self.assertIs(raised.exception, failure)
        env.stop.assert_not_called()
        env.step.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "feedback"):
            policy.decide(self.clear)
        policy.feedback(replace(self.step, action=pending, frames=0))
        action = policy.decide(self.dangerous)
        self.assertFalse(action & Action.BOMB)
        policy.feedback(replace(self.step, action=action, frames=0))
        self.assertFalse(policy.decide(self.clear) & Action.SHOOT)


class CollectionMetadataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.args = collect.build_parser().parse_args(["--episodes", "2"])
        self.policy = EvasivePolicy(horizon=7, bomb_cooldown_frames=5, aim_weight=13.0)
        self.spec = FeatureSpec(max_enemies=3, max_bullets=4, max_lasers=1, max_resources=2)
        self.adapter = EvasiveCollectionPolicy(self.policy, feature_spec=self.spec)

    def test_metadata_records_the_real_underlying_parameters_and_feature_spec(self) -> None:
        metadata = collect._collection_metadata(self.args, self.adapter)
        expected = {
            name: getattr(self.policy, name)
            for name in inspect.signature(EvasivePolicy).parameters
        }

        self.assertEqual(metadata["episodes"], 2)
        self.assertIsNone(metadata["max_steps"])
        self.assertEqual(metadata["policy_parameters"], expected)
        self.assertEqual(metadata["feature_spec"], asdict(self.spec))
        self.assertEqual(metadata["teacher"], {
            "name": "EvasiveTeacher", "semantics_version": TEACHER_SEMANTICS_VERSION,
        })
        self.assertEqual(
            TEACHER_SEMANTICS_VERSION,
            "bounded-observation-actual-feedback-episode-reset-v2",
        )

    def test_source_fingerprints_cover_the_collector_and_online_decision_code(self) -> None:
        metadata = collect._collection_metadata(self.args, self.adapter)
        sources = (
            "collect.py", "dataset.py", "loop.py", "policy.py", "dodging.py", "shooting.py",
            "collection.py", "rl/teacher.py", "rl/features.py", "rl/actions.py",
        )
        root = pathlib.Path(collect.__file__).resolve().parent
        digest = hashlib.sha256()
        fingerprints = {}
        for name in sources:
            source = (root / name).read_bytes()
            fingerprints[name] = hashlib.sha256(source).hexdigest()
            digest.update(name.encode("utf-8") + b"\0" + source + b"\0")

        self.assertEqual(metadata["source_files_sha256"], fingerprints)
        self.assertEqual(metadata["source_sha256"], digest.hexdigest())

    def test_each_new_decision_source_changes_the_aggregate_fingerprint(self) -> None:
        baseline = collect._collection_metadata(self.args, self.adapter)
        read_bytes = pathlib.Path.read_bytes
        root = pathlib.Path(collect.__file__).resolve().parent
        for name in ("collection.py", "rl/teacher.py", "rl/features.py", "rl/actions.py"):
            with self.subTest(name=name):
                target = root / name

                def modified_source(path: pathlib.Path) -> bytes:
                    source = read_bytes(path)
                    return source + b"\n# fingerprint probe\n" if path == target else source

                with mock.patch.object(pathlib.Path, "read_bytes", modified_source):
                    changed = collect._collection_metadata(self.args, self.adapter)
                self.assertNotEqual(changed["source_sha256"], baseline["source_sha256"])
                self.assertNotEqual(
                    changed["source_files_sha256"][name], baseline["source_files_sha256"][name],
                )


if __name__ == "__main__":
    unittest.main()
