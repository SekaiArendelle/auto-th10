"""Supervised teacher loss used by behavior cloning and DAgger."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as functional

from .model import ActorCritic


@dataclass(frozen=True, slots=True)
class ImitationLoss:
    total: torch.Tensor
    movement: torch.Tensor
    safe_movement: torch.Tensor
    bomb: torch.Tensor


@dataclass(frozen=True, slots=True)
class ImitationMetrics:
    """Training diagnostics; undefined positive-class rates are ``None``.

    Precision needs a predicted bomb and recall needs a teacher bomb label.
    Nontrivial safety excludes rows where every movement is marked safe. These
    post-update batch metrics are not online validation for handing off control.
    """

    total: float
    movement: float
    safe_movement: float
    bomb: float
    movement_accuracy: float
    safe_movement_accuracy: float
    bomb_accuracy: float
    bomb_precision: float | None = None
    bomb_recall: float | None = None
    nontrivial_safe_movement_accuracy: float | None = None


def imitation_loss(
    model: ActorCritic,
    observations: torch.Tensor,
    teacher_actions: torch.Tensor,
    *,
    teacher_safe_movements: torch.Tensor | None = None,
    safe_movement_coefficient: float = 0.25,
    bomb_positive_weight: float = 4.0,
) -> ImitationLoss:
    """Preferred-action CE plus a small safe-set and weighted bomb loss."""
    weight = _require_positive_finite(bomb_positive_weight, "bomb_positive_weight")
    safe_weight = _require_nonnegative_finite(
        safe_movement_coefficient, "safe_movement_coefficient"
    )
    if teacher_actions.ndim != 2 or teacher_actions.shape[1] != 2:
        raise ValueError("teacher_actions must have shape (batch, 2)")
    output = model(observations)
    movement = functional.cross_entropy(output.movement_logits, teacher_actions[:, 0])
    if teacher_safe_movements is None:
        safe_movement = movement.new_zeros(())
    else:
        _validate_safe_movements(
            teacher_safe_movements, output.movement_logits, teacher_actions
        )
        masked_logits = output.movement_logits.masked_fill(
            ~teacher_safe_movements, float("-inf")
        )
        safe_movement = (
            torch.logsumexp(output.movement_logits, dim=-1)
            - torch.logsumexp(masked_logits, dim=-1)
        ).mean()
    bomb_weights = torch.tensor(
        (1.0, weight),
        dtype=output.bomb_logits.dtype,
        device=output.bomb_logits.device,
    )
    bomb = functional.cross_entropy(
        output.bomb_logits, teacher_actions[:, 1], weight=bomb_weights
    )
    return ImitationLoss(
        total=movement + safe_weight * safe_movement + bomb,
        movement=movement,
        safe_movement=safe_movement,
        bomb=bomb,
    )


def update_imitation(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    observations: torch.Tensor,
    teacher_actions: torch.Tensor,
    *,
    teacher_safe_movements: torch.Tensor | None = None,
    safe_movement_coefficient: float = 0.25,
    bomb_positive_weight: float = 4.0,
    max_grad_norm: float = 0.5,
) -> ImitationMetrics:
    """Apply one bounded-gradient teacher update and return detached metrics."""
    gradient_limit = _require_positive_finite(max_grad_norm, "max_grad_norm")
    optimizer.zero_grad(set_to_none=True)
    losses = imitation_loss(
        model,
        observations,
        teacher_actions,
        teacher_safe_movements=teacher_safe_movements,
        safe_movement_coefficient=safe_movement_coefficient,
        bomb_positive_weight=bomb_positive_weight,
    )
    losses.total.backward()
    nn.utils.clip_grad_norm_(model.parameters(), gradient_limit)
    optimizer.step()
    with torch.no_grad():
        output = model(observations)
        movement = output.movement_logits.argmax(dim=-1)
        bomb = output.bomb_logits.argmax(dim=-1)
        nontrivial_safe_accuracy = None
        if teacher_safe_movements is None:
            safe = movement == teacher_actions[:, 0]
        else:
            safe = teacher_safe_movements.gather(
                1, movement.unsqueeze(1)
            ).squeeze(1)
            nontrivial = ~teacher_safe_movements.all(dim=1)
            if bool(nontrivial.any().item()):
                nontrivial_safe_accuracy = float(
                    safe[nontrivial].float().mean().item()
                )
        predicted_bombs = bomb == 1
        teacher_bombs = teacher_actions[:, 1] == 1
        true_positives = int((predicted_bombs & teacher_bombs).sum().item())
        predicted_positives = int(predicted_bombs.sum().item())
        label_positives = int(teacher_bombs.sum().item())
    return ImitationMetrics(
        total=float(losses.total.detach().item()),
        movement=float(losses.movement.detach().item()),
        safe_movement=float(losses.safe_movement.detach().item()),
        bomb=float(losses.bomb.detach().item()),
        movement_accuracy=float(
            (movement == teacher_actions[:, 0]).float().mean().item()
        ),
        safe_movement_accuracy=float(safe.float().mean().item()),
        bomb_accuracy=float((bomb == teacher_actions[:, 1]).float().mean().item()),
        bomb_precision=(
            true_positives / predicted_positives if predicted_positives else None
        ),
        bomb_recall=true_positives / label_positives if label_positives else None,
        nontrivial_safe_movement_accuracy=nontrivial_safe_accuracy,
    )


def _require_positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    checked = float(value)
    if not math.isfinite(checked) or checked <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return checked


def _require_nonnegative_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    checked = float(value)
    if not math.isfinite(checked) or checked < 0.0:
        raise ValueError(f"{name} must be non-negative and finite")
    return checked


def _validate_safe_movements(
    safe: torch.Tensor, logits: torch.Tensor, actions: torch.Tensor
) -> None:
    if safe.dtype != torch.bool or safe.shape != logits.shape:
        raise ValueError("teacher_safe_movements must be a boolean logits-shaped tensor")
    if not bool(safe.any(dim=1).all().item()):
        raise ValueError("every teacher safe set must contain a movement")
    preferred_is_safe = safe.gather(1, actions[:, :1]).squeeze(1)
    if not bool(preferred_is_safe.all().item()):
        raise ValueError("the preferred teacher movement must be safe")
