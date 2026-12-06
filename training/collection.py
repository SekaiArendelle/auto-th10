"""Adapt the online teacher to collection without committing unexecuted advice."""

from auto_th10 import Action, Observation

from .loop import EpisodeResult, Step
from .policy import EvasivePolicy
from .rl.actions import decode_action, encode_action
from .rl.features import FeatureSpec
from .rl.teacher import EvasiveTeacher
from .shooting import shoot_action

TEACHER_SEMANTICS_VERSION = "bounded-observation-actual-feedback-episode-reset-v1"


class EvasiveCollectionPolicy:
    """Pair bounded teacher advice with successful loop transitions.

    Only movement and bomb come from the annotation. Shooting follows the same
    raw-snapshot rule as MemoryGymEnv, counted once per successful decision rather
    than once per elapsed frame. Each independent episode resets both histories;
    a stage transition inside an episode does not.
    """

    def __init__(
        self,
        policy: EvasivePolicy | None = None,
        *,
        feature_spec: FeatureSpec = FeatureSpec(),
    ) -> None:
        self.teacher = EvasiveTeacher(policy, feature_spec=feature_spec)
        self.reset()

    def decide(self, observation: Observation) -> Action:
        """Query without advancing cooldown or counting an executed decision."""
        annotation = self.teacher.annotate(observation)
        shooting = shoot_action(observation.snapshot, self._decisions + 1)
        return decode_action(annotation.action, shoot=bool(shooting))

    def feedback(self, step: Step) -> None:
        """Commit what the environment actually applied, after a successful step."""
        self.teacher.feedback(encode_action(step.action), frames=step.frames)
        self._decisions += 1

    def reset(self) -> None:
        """Discard cooldown, pending advice and shooting phase for a new episode."""
        self.teacher.reset()
        self._decisions = 0

    def on_episode(self, result: EpisodeResult) -> None:
        """The existing loop hook marks independent episodes, including a cap."""
        self.reset()
