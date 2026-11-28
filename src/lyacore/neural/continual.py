"""Continual-learning utilities: replay, EWC, event journal, and safe checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import random
import tempfile
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence, cast

# Keep the optional dependency dynamically importable for journal/replay-only use
# while presenting its symbols as gradual types to static analysis.
torch: Any
nn: Any
try:
    import torch
    from torch import nn
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None
    nn = None

MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024


def _torch_version() -> str:
    return str(torch.__version__)


@dataclass(frozen=True)
class LearningEvent:
    event_id: str
    task_id: int
    features: tuple[float, ...]
    target: int

    def __post_init__(self) -> None:
        if not self.event_id or self.task_id < 0 or self.target not in (0, 1):
            raise ValueError("event_id, non-negative task_id, and binary target are required")
        if not self.features or not all(math.isfinite(float(x)) for x in self.features):
            raise ValueError("features must be non-empty and finite")

    def to_dict(self) -> dict[str, object]:
        return {"event_id": self.event_id, "task_id": self.task_id,
                "features": list(self.features), "target": self.target}

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "LearningEvent":
        event_id, task_id, target = value.get("event_id"), value.get("task_id"), value.get("target")
        raw_features = value.get("features")
        if (not isinstance(event_id, str) or isinstance(task_id, bool) or not isinstance(task_id, int)
                or isinstance(target, bool) or not isinstance(target, int)
                or not isinstance(raw_features, list)
                or any(isinstance(item, bool) or not isinstance(item, (int, float))
                       for item in raw_features)):
            raise ValueError("malformed learning event")
        return cls(event_id, task_id, tuple(float(item) for item in raw_features), target)


class EventJournal:
    """Optional full-fidelity JSONL journal; raw retention requires opt-in."""

    def __init__(self, path: str | Path, *, retain_raw: bool = False) -> None:
        self.path = Path(path)
        self.retain_raw = retain_raw
        if retain_raw:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND
                                 | getattr(os, "O_NOFOLLOW", 0), 0o600)
            os.close(descriptor)
            os.chmod(self.path, 0o600)

    def append(self, event: LearningEvent) -> None:
        if not self.retain_raw:
            raise PermissionError("raw event retention is disabled; explicit opt-in required")
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND
                             | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(event.to_dict(), separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            raise

    def iter_events(self) -> Iterable[LearningEvent]:
        if not self.retain_raw:
            raise PermissionError("raw event retention is disabled")
        if self.path.is_symlink():
            raise ValueError("event journal must not be a symbolic link")
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("malformed event journal record")
                    yield LearningEvent.from_dict(value)

    def read_all(self) -> list[LearningEvent]:
        """Materialize a journal for small jobs; prefer iter_events for large logs."""
        return list(self.iter_events())

    def export(self, destination: str | Path) -> int:
        if not self.retain_raw:
            raise PermissionError("raw event retention is disabled")
        if self.path.is_symlink():
            raise ValueError("event journal must not be a symbolic link")
        source_exists = self.path.exists()
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(prefix=target.name + ".", dir=target.parent)
        count = 0
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                if source_exists:
                    with self.path.open(encoding="utf-8") as source:
                        for line in source:
                            if not line.strip():
                                continue
                            value = json.loads(line)
                            if not isinstance(value, dict):
                                raise ValueError("malformed event journal record")
                            event = LearningEvent.from_dict(value)
                            stream.write(json.dumps(event.to_dict(), allow_nan=False) + "\n")
                            count += 1
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, target)
            os.chmod(target, 0o600)
        except BaseException:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
            raise
        return count

    def delete(self) -> None:
        if self.path.exists():
            self.path.unlink()


class ReplayBuffer:
    """Reservoir-sampled replay memory; full event logs live in EventJournal."""

    def __init__(self, capacity: int, *, seed: int = 0) -> None:
        if capacity < 1 or seed < 0:
            raise ValueError("capacity must be positive and seed non-negative")
        self.capacity = capacity
        self.seen = 0
        self._rng = random.Random(seed)
        self.items: list[LearningEvent] = []

    def add(self, event: LearningEvent) -> None:
        self.seen += 1
        if len(self.items) < self.capacity:
            self.items.append(event)
        else:
            index = self._rng.randrange(self.seen)
            if index < self.capacity:
                self.items[index] = event

    def sample(self, count: int) -> list[LearningEvent]:
        if count < 0:
            raise ValueError("count must be non-negative")
        return self._rng.sample(self.items, min(count, len(self.items)))

    def state_dict(self) -> dict[str, object]:
        return {"capacity": self.capacity, "seen": self.seen,
                "items": [item.to_dict() for item in self.items],
                "rng_state": self._rng.getstate()}

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "ReplayBuffer":
        capacity, seen, items = state.get("capacity"), state.get("seen"), state.get("items")
        if (isinstance(capacity, bool) or not isinstance(capacity, int)
                or isinstance(seen, bool) or not isinstance(seen, int)
                or not isinstance(items, list)
                or any(not isinstance(item, dict) for item in items)):
            raise ValueError("malformed replay buffer state")
        buffer = cls(capacity)
        buffer.seen = seen
        buffer.items = [LearningEvent.from_dict(item) for item in items]
        if buffer.seen < len(buffer.items) or len(buffer.items) > buffer.capacity:
            raise ValueError("replay buffer counters are inconsistent")
        buffer._rng.setstate(cast(tuple[Any, ...], _tuplify(state["rng_state"])))
        return buffer


def _tuplify(value: object) -> object:
    return tuple(_tuplify(x) for x in value) if isinstance(value, list) else value


if torch is not None:
    class ContinualMLP(nn.Module):
        def __init__(self, input_size: int = 3, hidden_size: int = 16) -> None:
            if (isinstance(input_size, bool) or not isinstance(input_size, int)
                    or isinstance(hidden_size, bool) or not isinstance(hidden_size, int)
                    or not 1 <= input_size <= 4096 or not 1 <= hidden_size <= 512):
                raise ValueError("model dimensions exceed supported limits")
            super().__init__()
            self.input_size = input_size
            self.hidden_size = hidden_size
            self.net = nn.Sequential(nn.Linear(input_size, hidden_size), nn.Tanh(),
                                     nn.Linear(hidden_size, 2))

        def forward(self, inputs):
            return self.net(inputs)

    def ewc_fisher(model: ContinualMLP, events: Sequence[LearningEvent]) -> dict[str, Any]:
        if not events:
            raise ValueError("Fisher estimation requires events")
        model.eval()
        fisher = {name: torch.zeros_like(parameter) for name, parameter in model.named_parameters()}
        for event in events:
            model.zero_grad(set_to_none=True)
            x = torch.tensor([event.features], dtype=torch.float32)
            y = torch.tensor([event.target], dtype=torch.long)
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    fisher[name] += parameter.grad.detach().square()
        return {name: value / len(events) for name, value in fisher.items()}

    def _fit_events(model: ContinualMLP, events: Sequence[LearningEvent], *,
                    epochs: int, learning_rate: float, replay: Sequence[LearningEvent] = (),
                    replay_ratio: float = 0.0, ewc_reference: dict[str, Any] | None = None,
                    ewc_importance: dict[str, Any] | None = None,
                    ewc_lambda: float = 0.0, seed: int = 0) -> None:
        if not events or epochs < 1:
            raise ValueError("non-empty events and positive epochs are required")
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
        rng = random.Random(seed)
        for _ in range(epochs):
            order = list(events)
            rng.shuffle(order)
            for event in order:
                batch = [event]
                if replay and replay_ratio > 0:
                    batch.extend(rng.sample(list(replay), min(max(1, round(replay_ratio)), len(replay))))
                x = torch.tensor([e.features for e in batch], dtype=torch.float32)
                y = torch.tensor([e.target for e in batch], dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x), y)
                if ewc_reference is not None and ewc_importance is not None and ewc_lambda > 0:
                    penalty = sum((ewc_importance[name] * (parameter - ewc_reference[name]).square()).sum()
                                  for name, parameter in model.named_parameters())
                    loss = loss + 0.5 * ewc_lambda * penalty
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("non-finite continual-learning loss")
                loss.backward()
                if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
                       for parameter in model.parameters()):
                    raise FloatingPointError("non-finite continual-learning gradient")
                before_step = [parameter.detach().clone() for parameter in model.parameters()]
                optimizer.step()
                if not all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
                    with torch.no_grad():
                        for parameter, previous in zip(model.parameters(), before_step):
                            parameter.copy_(previous)
                    raise FloatingPointError("non-finite parameter update was rolled back")

    def _accuracy(model: ContinualMLP, events: Sequence[LearningEvent]) -> float:
        if not events:
            raise ValueError("cannot evaluate empty events")
        with torch.no_grad():
            x = torch.tensor([e.features for e in events], dtype=torch.float32)
            y = torch.tensor([e.target for e in events], dtype=torch.long)
            return float((model(x).argmax(dim=-1) == y).float().mean().item())

    def run_continual_experiment(*, seed: int = 2026, train_count: int = 512,
                                 test_count: int = 256, hidden_size: int = 16,
                                 epochs: int = 8, replay_capacity: int = 128,
                                 ewc_lambda: float = 10.0,
                                 journal: EventJournal | None = None) -> dict[str, object]:
        if seed < 0 or min(train_count, test_count, epochs) < 1:
            raise ValueError("seed, counts, and epochs must be valid")
        rng = random.Random(seed)
        def make(task: int, count: int, offset: int) -> list[LearningEvent]:
            items = []
            for index in range(count):
                x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
                label = int((x + y > 0) if task == 0 else (x - y > 0))
                items.append(LearningEvent(f"t{task}-{offset+index}", task,
                                           (x, y, float(task)), label))
            return items
        train_a, test_a = make(0, train_count, 0), make(0, test_count, 10_000)
        train_b, test_b = make(1, train_count, 20_000), make(1, test_count, 30_000)
        if journal is not None:
            for event in (*train_a, *test_a, *train_b, *test_b):
                journal.append(event)
        report: dict[str, Any] = {"seed": seed, "task": "sequential_contextual_boundaries",
                                    "generator_version": 1,
                                    "code_revision": os.environ.get("LYACORE_REVISION", "unrecorded"),
                                    "python_version": platform.python_version(),
                                    "torch_version": _torch_version(), "device": "cpu",
                                    "train_count_per_task": train_count,
                                    "test_count_per_task": test_count, "epochs_per_task": epochs,
                                    "methods": {}}
        for method in ("naive", "replay", "ewc", "replay_ewc"):
            torch.manual_seed(seed)
            model = ContinualMLP(hidden_size=hidden_size)
            _fit_events(model, train_a, epochs=epochs, learning_rate=0.05, seed=seed)
            score_a_before = _accuracy(model, test_a)
            reference = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
            fisher = ewc_fisher(model, train_a) if method in ("ewc", "replay_ewc") else None
            buffer = ReplayBuffer(replay_capacity, seed=seed)
            for event in train_a:
                buffer.add(event)
            replay = buffer.items if method in ("replay", "replay_ewc") else ()
            _fit_events(model, train_b, epochs=epochs, learning_rate=0.05,
                        replay=replay, replay_ratio=1.0,
                        ewc_reference=reference if fisher is not None else None,
                        ewc_importance=fisher, ewc_lambda=ewc_lambda if fisher is not None else 0.0,
                        seed=seed + 1)
            score_a_after, score_b = _accuracy(model, test_a), _accuracy(model, test_b)
            report["methods"][method] = {
                "task_a_before": score_a_before, "task_a_after": score_a_after,
                "task_b_after": score_b, "forgetting": score_a_before - score_a_after,
                "replay_events": len(replay),
            }
        report["claim_boundary"] = "Two synthetic contextual classification tasks only; not evidence of general continual cognition."
        return report

    def save_checkpoint(path: str | Path, model: ContinualMLP, *,
                        replay: ReplayBuffer, metadata: dict[str, object]) -> str:
        payload = {"schema_version": 1,
                   "torch_rng_state": torch.random.get_rng_state().tolist(),
                   "model": {"input_size": model.input_size, "hidden_size": model.hidden_size,
                             "state_dict": {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()}},
                   "replay": replay.state_dict(), "metadata": metadata}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        envelope = json.dumps({"sha256": digest, "payload": payload}, sort_keys=True,
                              separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(envelope) > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint exceeds size limit")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(envelope)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, destination)
            directory_fd = os.open(destination.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except BaseException:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
            raise
        return digest

    def load_checkpoint(path: str | Path) -> tuple[ContinualMLP, ReplayBuffer, dict[str, object]]:
        source = Path(path)
        if source.is_symlink() or source.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint exceeds size limit or is a symbolic link")
        envelope = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(envelope, dict) or not isinstance(envelope.get("payload"), dict):
            raise ValueError("malformed checkpoint envelope")
        payload = envelope["payload"]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if hashlib.sha256(encoded).hexdigest() != envelope.get("sha256"):
            raise ValueError("checkpoint digest mismatch")
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported checkpoint schema")
        model_data = payload["model"]
        if not isinstance(model_data, dict):
            raise ValueError("malformed checkpoint model section")
        input_size, hidden_size = model_data.get("input_size"), model_data.get("hidden_size")
        if (isinstance(input_size, bool) or not isinstance(input_size, int) or not 1 <= input_size <= 4096
                or isinstance(hidden_size, bool) or not isinstance(hidden_size, int)
                or not 1 <= hidden_size <= 512
                or not isinstance(model_data.get("state_dict"), dict)):
            raise ValueError("checkpoint model dimensions exceed supported limits")
        model = ContinualMLP(input_size, hidden_size)
        state = {name: torch.tensor(values, dtype=torch.float32)
                 for name, values in model_data["state_dict"].items()}
        model.load_state_dict(state, strict=True)
        if not all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()):
            raise ValueError("checkpoint has non-finite weights")
        rng_state = torch.tensor(payload["torch_rng_state"], dtype=torch.uint8)
        torch.random.set_rng_state(rng_state)
        return model, ReplayBuffer.from_state_dict(payload["replay"]), payload["metadata"]
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-count", type=int, default=512)
    parser.add_argument("--test-count", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run_continual_experiment(seed=args.seed,
          train_count=args.train_count, test_count=args.test_count,
          epochs=args.epochs), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
