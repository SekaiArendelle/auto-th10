"""The fixed shooting rule shared by scripted and learned policies."""

from typing import Protocol

from auto_th import Action, EnemyBullet, EnemyLaser, Point, Rect

DIALOGUE_BULLET_RADIUS = 33.0
"""How close a bullet has to be before a quiet screen counts as combat.

TH10AI asks for bullets within ``maxDepth * playerSpeed[0] + 15`` pixels
before using an empty result as its dialogue heuristic: 4 * 4.5 + 15 = 33.
"""


class CombatView(Protocol):
    """Shared by raw RL frames and scripted observations, without converting drops."""

    @property
    def player(self) -> Point: ...

    @property
    def enemies(self) -> tuple[Rect, ...]: ...

    @property
    def enemy_bullets(self) -> tuple[EnemyBullet, ...]: ...

    @property
    def enemy_lasers(self) -> tuple[EnemyLaser, ...]: ...


def shoot_action(snapshot: CombatView, decision: int) -> Action:
    """Hold shoot in combat, or tap it every other decision in dialogue.

    The game exposes no dialogue state in the snapshot. TH10AI's practical
    heuristic can mistake a lone boss firing from across the field for
    dialogue. Keep firing throughout a volley, even before it reaches us.
    Alternating the shoot bit advances dialogue much faster than holding
    it continuously because the game sees fresh presses.
    """
    if snapshot.enemy_lasers or (snapshot.enemies and snapshot.enemy_bullets):
        return Action.SHOOT
    radius_sqr = DIALOGUE_BULLET_RADIUS**2
    nearby_bullet = any(
        (bullet.x - snapshot.player.x) ** 2 + (bullet.y - snapshot.player.y) ** 2
        <= radius_sqr
        for bullet in snapshot.enemy_bullets
    )
    if len(snapshot.enemies) <= 1 and not nearby_bullet:
        return Action.SHOOT if decision % 2 else Action.NONE
    return Action.SHOOT
