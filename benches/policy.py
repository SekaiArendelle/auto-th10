"""Compare policy latency on identical bullet positions with different velocities."""

import math
import statistics
import time

from auto_th import EnemyBullet, Inventory, Movement, Observation, Point, Rect
from training import dodging
from training.policy import EvasivePolicy


def scene(*, translating: bool) -> Observation:
    bullets = []
    for row in range(5):
        for column in range(5):
            cx, cy = (column - 2) * 65, 80 + row * 64
            for i in range(48):
                angle = math.tau * i / 48
                x, y = math.cos(angle), math.sin(angle)
                # Distinct group velocities keep adjacent rings separable.
                dx, dy = ((column - 2) * 0.4, 1 + row * 0.25) if translating else (2 * x, 2 * y)
                bullets.append(EnemyBullet(cx + 48 * x, cy + 48 * y, 4, 4, dx, dy))
    return Observation(
        player=Point(0, 396), score=0, inventory=Inventory(2, 3.0, 5.0, 3),
        enemies=(Rect(0, 224, 32, 32),), enemy_bullets=tuple(bullets),
        enemy_lasers=(), pickups=(), movement=Movement(4.5, 2.0, 184, 32, 432),
    )


def benchmark(name: str, *, translating: bool) -> None:
    policy = EvasivePolicy()
    observation = scene(translating=translating)
    target = dodging.ring_target(observation, policy.horizon)
    if (target is not None) != translating:
        raise RuntimeError(f"{name}: unexpected ring detection; check the benchmark fixture")

    # Reuse one decision point without advancing cooldowns or held input.
    for _ in range(10):
        policy.recommend(observation)
    samples = []
    for _ in range(200):
        start = time.perf_counter_ns()
        policy.recommend(observation)
        samples.append((time.perf_counter_ns() - start) / 1_000_000)
    p95 = statistics.quantiles(samples, n=20, method="inclusive")[-1]
    print(f"{name} ({len(observation.enemy_bullets)} bullets): "
          f"median {statistics.median(samples):.3f} ms, p95 {p95:.3f} ms")


if __name__ == "__main__":
    benchmark("radial bursts", translating=False)
    benchmark("translating rings", translating=True)
