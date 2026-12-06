"""Offline, repeated supervised fitting from recorded teacher labels.

No environment is constructed here. Ordered memory packages or JSONL/GZ sources
retain independent episode histories. The result carries evaluation weights,
specifications and input fingerprints, without claiming the external game or
online trainer can resume from this supervised-only run.
"""

import argparse
from collections.abc import Mapping
import math
import pathlib
import random
import shutil
import sys
import tempfile
from dataclasses import dataclass

import torch

from .demonstrations import (
    fingerprint_inputs,
    load_demonstrations_with_summary,
    verify_input_fingerprints,
)
from .rl.actions import ActionSpec
from .rl.checkpoint import load_checkpoint, save_checkpoint
from .rl.dagger import DaggerBuffer
from .rl.features import FeatureSpec
from .rl.imitation import imitation_loss, update_imitation
from .rl.model import ActorCritic, ModelSpec

_DEFAULT_BOMB_POSITIVE_WEIGHT = 4.0
_SAFE_MOVEMENT_COEFFICIENT = 0.25


@dataclass(frozen=True, slots=True)
class _FitMetrics:
    """Natural full-set raw-head counts, without the deployment bomb mask.

    Recall divides by teacher positives, precision by predicted positives and
    false-positive rate by negative labels. An absent denominator yields None.
    """

    loss: float
    preferred_accuracy: float
    bomb_recall: float | None
    samples: int
    bomb_teacher_positives: int
    bomb_predicted_positives: int
    bomb_true_positives: int
    bomb_negative_labels: int
    bomb_precision: float | None
    bomb_false_positive_rate: float | None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.pretrain",
        description="Fit recorded teacher labels offline, without opening a game session.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demonstrations", type=pathlib.Path, nargs="+", action="extend", metavar="PATH",
        help="ordered memory dataset directories or JSONL/GZ files; flag may repeat",
    )
    source.add_argument("--buffer-checkpoint", type=pathlib.Path, metavar="CHECKPOINT")
    parser.add_argument("--epochs", type=_positive_int, default=20)
    parser.add_argument("--batch-size", type=_positive_int, default=256)
    parser.add_argument(
        "--buffer-capacity", type=_positive_int, default=100_000,
        help="maximum retained samples with --demonstrations across all sources; counts report eviction",
    )
    parser.add_argument("--learning-rate", type=_positive_float, default=3e-4)
    parser.add_argument(
        "--bomb-positive-weight", type=_positive_float32, default=_DEFAULT_BOMB_POSITIVE_WEIGHT,
        help="positive bomb class weight in supervised CE (default: 4); sampling is unchanged",
    )
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--initialize", type=pathlib.Path, default=None,
        help="start from existing weights with matching input specifications",
    )
    parser.add_argument(
        "--num-threads", type=_positive_int, default=None,
        help="optional CPU thread count during this command; restored on exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    previous_threads = torch.get_num_threads()
    try:
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(f"output already exists: {args.out}")
        if args.num_threads is not None:
            torch.set_num_threads(args.num_threads)
        torch.manual_seed(args.seed)
        rng = random.Random(args.seed)
        input_hashes = fingerprint_inputs([
            *(args.demonstrations or ()),
            *(path for path in (args.initialize, args.buffer_checkpoint) if path is not None),
        ])
        initial = None if args.initialize is None else load_checkpoint(args.initialize)
        source = (
            None if args.buffer_checkpoint is None
            else load_checkpoint(args.buffer_checkpoint)
        )
        specification_source = source if source is not None else initial
        if specification_source is None:
            feature_spec = FeatureSpec()
            action_spec = ActionSpec()
            model_spec = ModelSpec(
                feature_spec.size,
                architecture="entity_attention",
                global_size=feature_spec.global_size,
                entity_layout=feature_spec.entity_layout,
            )
        else:
            feature_spec = specification_source.feature_spec
            action_spec = specification_source.action_spec
            model_spec = specification_source.model_spec
        if initial is not None and (
            initial.feature_spec != feature_spec
            or initial.action_spec != action_spec
            or initial.model_spec != model_spec
        ):
            raise ValueError("--initialize specifications do not match the buffer checkpoint")

        if source is None:
            buffer, summary = load_demonstrations_with_summary(
                args.demonstrations, feature_spec=feature_spec, capacity=args.buffer_capacity
            )
            incomplete_label = (
                "incomplete_episodes" if len(summary.sources) == 1
                else "incomplete_episodes_global_ordinals"
            )
            print(
                f"demonstrations: transitions={summary.transitions} "
                f"retained={summary.retained_samples} "
                f"completed_episodes={summary.completed_episodes} "
                f"{incomplete_label}={list(summary.incomplete_episodes)} "
                f"discarded_samples={summary.discarded_samples}"
            )
            for item in summary.sources:
                print(
                    f"source={item.path} transitions={item.transitions} "
                    f"retained={item.retained_samples} evicted={item.discarded_samples} "
                    f"incomplete_episodes={list(item.incomplete_episodes)}"
                )
        else:
            if source.training_state is None or "buffer" not in source.training_state:
                raise ValueError("buffer checkpoint has no training_state.buffer labels")
            buffer = DaggerBuffer.from_state_dict(
                source.training_state["buffer"],
                feature_size=feature_spec.size,
                movement_choices=action_spec.movement_choices,
            )
            print(f"buffer checkpoint: retained={len(buffer)} teacher-labelled samples")
        if not len(buffer):
            raise ValueError("cannot pretrain on an empty buffer")
        training, held_out = _split_episodes(buffer, feature_spec, action_spec)
        if held_out is None:
            print(
                f"train_samples={len(training)}; training-data fit only: "
                "not enough episode boundaries for held-out validation"
            )
        else:
            print(
                f"train_samples={len(training)} held_out_samples={len(held_out)}; "
                "chronological episode split within each source, in supplied source order; "
                "source order does not establish real chronology between recordings"
            )
        provenance = _input_provenance(args, input_hashes=input_hashes)
        provenance["fit"] = {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "learning_rate": args.learning_rate, "seed": args.seed,
            "bomb_positive_weight": args.bomb_positive_weight,
            "buffer_capacity": buffer.capacity,
            "source_transitions": summary.transitions if source is None else None,
            "retained_samples": len(buffer), "training_samples": len(training),
            "held_out_samples": 0 if held_out is None else len(held_out),
        }
        del buffer, source, specification_source

        model = (
            ActorCritic(model_spec, action_spec=action_spec)
            if initial is None else initial.model
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        print(
            "bomb diagnostics: raw-head predictions without deployment bomb_allowed mask; "
            "recall denominator=bomb_teacher_positives; "
            "precision denominator=bomb_predicted_positives; "
            "false-positive rate denominator=bomb_negative_labels"
        )
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in training.iter_batches(args.batch_size, rng=rng):
                update_metrics = update_imitation(
                    model,
                    optimizer,
                    batch.observations,
                    batch.teacher_actions,
                    teacher_safe_movements=batch.teacher_safe_movements,
                    bomb_positive_weight=args.bomb_positive_weight,
                    safe_movement_coefficient=_SAFE_MOVEMENT_COEFFICIENT,
                )
                if not all(math.isfinite(value) for value in (
                    update_metrics.total, update_metrics.movement,
                    update_metrics.safe_movement, update_metrics.bomb,
                    _float32_bomb_weight_sum(batch.teacher_actions, args.bomb_positive_weight),
                )):
                    raise ValueError(
                        f"non-finite training loss or bomb weight sum at epoch {epoch}"
                    )
            metrics = _evaluate(
                model, training, batch_size=args.batch_size,
                bomb_positive_weight=args.bomb_positive_weight,
            )
            report = f"epoch={epoch}/{args.epochs} {_format_metrics('train', metrics)}"
            if held_out is not None:
                report += " " + _format_metrics(
                    "held_out", _evaluate(
                        model, held_out, batch_size=args.batch_size,
                        bomb_positive_weight=args.bomb_positive_weight,
                    )
                )
            print(report)
        _save_exclusive(
            args.out,
            model=model,
            optimizer=optimizer,
            feature_spec=feature_spec,
            action_spec=action_spec,
            model_spec=model_spec,
            provenance=provenance,
        )
        print(f"saved evaluation-only checkpoint to {args.out}")
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"pretraining failed: {error}", file=sys.stderr)
        return 1
    finally:
        if args.num_threads is not None:
            torch.set_num_threads(previous_threads)


def _split_episodes(
    buffer: DaggerBuffer, feature_spec: FeatureSpec, action_spec: ActionSpec
) -> tuple[DaggerBuffer, DaggerBuffer | None]:
    """Keep whole recorded episodes together, reserving a chronological suffix.

    An aggregate can begin with an evicted episode prefix. Only explicit end
    flags prove a split; frame counters alone cannot prove independence across
    the online trainer's pause/resume boundaries. Sources are ordered inputs,
    not evidence of real chronology between independent recordings.
    """
    state = buffer.state_dict(feature_size=feature_spec.size)
    ends = state["terminated"] | state["truncated"]
    candidates = [
        index + 1 for index in torch.nonzero(ends, as_tuple=True)[0].tolist()
        if index + 1 < len(buffer)
    ]
    if not candidates:
        return buffer, None
    split = min(candidates, key=lambda boundary: abs(boundary - 0.8 * len(buffer)))

    def subset(start: int, end: int) -> DaggerBuffer:
        sliced = {
            name: value[start:end] if isinstance(value, torch.Tensor) else value
            for name, value in state.items()
        }
        return DaggerBuffer.from_state_dict(
            sliced,
            feature_size=feature_spec.size,
            movement_choices=action_spec.movement_choices,
        )

    return subset(0, split), subset(split, len(buffer))


def _float32_bomb_weight_sum(
    teacher_actions: torch.Tensor, bomb_positive_weight: float
) -> float:
    """Mirror the CE denominator, whose overflow can hide as a finite zero loss."""
    weights = torch.tensor(
        (1.0, bomb_positive_weight), dtype=torch.float32, device=teacher_actions.device
    )
    return float(weights[teacher_actions[:, 1]].sum().item())


@torch.no_grad()
def _evaluate(
    model: ActorCritic,
    buffer: DaggerBuffer,
    *,
    batch_size: int,
    bomb_positive_weight: float = _DEFAULT_BOMB_POSITIVE_WEIGHT,
) -> _FitMetrics:
    model.eval()
    count = 0
    movement_loss_sum = 0.0
    bomb_loss_sum = 0.0
    bomb_weight_sum = 0.0
    correct = 0
    bomb_positives = 0
    bomb_predicted_positives = 0
    bomb_true_positives = 0
    # A separate deterministic shuffle keeps reporting from consuming the
    # training epoch RNG. Each stored row is still counted once.
    for batch in buffer.iter_batches(batch_size, rng=random.Random(0)):
        losses = imitation_loss(
            model,
            batch.observations,
            batch.teacher_actions,
            teacher_safe_movements=batch.teacher_safe_movements,
            bomb_positive_weight=bomb_positive_weight,
            safe_movement_coefficient=_SAFE_MOVEMENT_COEFFICIENT,
        )
        if not all(math.isfinite(value.item()) for value in (
            losses.total, losses.movement, losses.safe_movement, losses.bomb,
        )) or not math.isfinite(
            _float32_bomb_weight_sum(batch.teacher_actions, bomb_positive_weight)
        ):
            raise ValueError("non-finite evaluation loss or bomb weight sum")
        output = model(batch.observations)
        size = batch.teacher_actions.shape[0]
        count += size
        movement_loss_sum += size * (
            float(losses.movement.item())
            + _SAFE_MOVEMENT_COEFFICIENT * float(losses.safe_movement.item())
        )
        correct += int(
            (output.movement_logits.argmax(dim=-1) == batch.teacher_actions[:, 0]).sum().item()
        )
        positive = batch.teacher_actions[:, 1] == 1
        positive_count = int(positive.sum().item())
        bomb_positives += positive_count
        # Weighted CE divides by class-weight sum, not batch size. Preserve
        # that denominator so a tail batch cannot change the reported loss.
        bomb_weight = (size - positive_count) + bomb_positive_weight * positive_count
        bomb_loss_sum += float(losses.bomb.item()) * bomb_weight
        bomb_weight_sum += bomb_weight
        predicted_positive = output.bomb_logits.argmax(dim=-1) == 1
        bomb_predicted_positives += int(predicted_positive.sum().item())
        bomb_true_positives += int((positive & predicted_positive).sum().item())
    if not count:
        raise ValueError("cannot evaluate an empty buffer")
    loss = movement_loss_sum / count + bomb_loss_sum / bomb_weight_sum
    if not math.isfinite(loss):
        raise ValueError("non-finite evaluation loss")
    bomb_negatives = count - bomb_positives
    return _FitMetrics(
        loss=loss,
        preferred_accuracy=correct / count,
        bomb_recall=None if not bomb_positives else bomb_true_positives / bomb_positives,
        samples=count,
        bomb_teacher_positives=bomb_positives,
        bomb_predicted_positives=bomb_predicted_positives,
        bomb_true_positives=bomb_true_positives,
        bomb_negative_labels=bomb_negatives,
        bomb_precision=(
            None if not bomb_predicted_positives
            else bomb_true_positives / bomb_predicted_positives
        ),
        bomb_false_positive_rate=(
            None if not bomb_negatives
            else (bomb_predicted_positives - bomb_true_positives) / bomb_negatives
        ),
    )


def _format_metrics(prefix: str, metrics: _FitMetrics) -> str:
    recall = "None" if metrics.bomb_recall is None else f"{metrics.bomb_recall:.6f}"
    precision = "None" if metrics.bomb_precision is None else f"{metrics.bomb_precision:.6f}"
    false_positive_rate = (
        "None" if metrics.bomb_false_positive_rate is None
        else f"{metrics.bomb_false_positive_rate:.6f}"
    )
    return (
        f"{prefix}_loss={metrics.loss:.6f} "
        f"{prefix}_preferred_accuracy={metrics.preferred_accuracy:.6f} "
        f"{prefix}_bomb_recall={recall} "
        f"{prefix}_samples={metrics.samples} "
        f"{prefix}_bomb_teacher_positives={metrics.bomb_teacher_positives} "
        f"{prefix}_bomb_predicted_positives={metrics.bomb_predicted_positives} "
        f"{prefix}_bomb_true_positives={metrics.bomb_true_positives} "
        f"{prefix}_bomb_negative_labels={metrics.bomb_negative_labels} "
        f"{prefix}_bomb_precision={precision} "
        f"{prefix}_bomb_false_positive_rate={false_positive_rate}"
    )


def _input_provenance(
    args: argparse.Namespace, *, input_hashes: Mapping[pathlib.Path, str]
) -> dict[str, object]:
    """Record verified loaded inputs without making the checkpoint resumable."""
    verify_input_fingerprints(input_hashes)
    sources = [
        {"path": str(path.resolve()), "sha256": input_hashes[path]}
        for path in args.demonstrations or ()
    ]
    return {
        "purpose": "offline_pretraining",
        "sources": sources,
        "demonstrations": (
            None if not sources else sources[0]["path"] if len(sources) == 1
            else [source["path"] for source in sources]
        ),
        "demonstrations_sha256": sources[0]["sha256"] if len(sources) == 1 else None,
        "buffer_checkpoint": (
            None if args.buffer_checkpoint is None else str(args.buffer_checkpoint.resolve())
        ),
        "buffer_checkpoint_sha256": (
            None if args.buffer_checkpoint is None else input_hashes[args.buffer_checkpoint]
        ),
        "initialized_from": None if args.initialize is None else str(args.initialize.resolve()),
        "initialized_sha256": (
            None if args.initialize is None else input_hashes[args.initialize]
        ),
    }


def _save_exclusive(
    output: pathlib.Path,
    *,
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    feature_spec: FeatureSpec,
    action_spec: ActionSpec,
    model_spec: ModelSpec,
    provenance: dict[str, object] | None = None,
) -> None:
    """Stage through the checkpoint API, then exclusively create the output.

    A private staging directory also isolates the checkpoint writer's temporary
    name from existing user data. An output created by a concurrent writer wins.
    """
    for name, value in model.state_dict().items():
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"model tensor {name!r} contains non-finite values")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pretrain-", dir=output.parent) as directory:
        staged = pathlib.Path(directory) / "model.pt"
        save_checkpoint(
            staged,
            iteration=0,
            beta=1.0,
            feature_spec=feature_spec,
            action_spec=action_spec,
            model_spec=model_spec,
            model=model,
            optimizer=optimizer,
            training_state=None,
        )
        if provenance is not None:
            # Extra top-level metadata is preserved in the artifact while the
            # shared checkpoint API and evaluation-only state stay unchanged.
            payload = torch.load(staged, map_location="cpu", weights_only=True)
            payload["provenance"] = provenance
            torch.save(payload, staged)
        destination = output.open("xb")
        try:
            with destination as stream, staged.open("rb") as source:
                shutil.copyfileobj(source, stream)
        except BaseException:
            output.unlink()
            raise


def _positive_int(value: str) -> int:
    checked = int(value)
    if checked < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return checked


def _positive_float(value: str) -> float:
    checked = float(value)
    if not math.isfinite(checked) or checked <= 0.0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return checked


def _positive_float32(value: str) -> float:
    checked = _positive_float(value)
    represented = torch.tensor(checked, dtype=torch.float32).item()
    if not math.isfinite(represented) or represented <= 0.0:
        raise argparse.ArgumentTypeError("must be positive and finite in float32")
    return checked


if __name__ == "__main__":
    raise SystemExit(main())
