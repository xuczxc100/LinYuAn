"""Meta-trained event-level fast plasticity for episodic association.

This is a narrow research model, not a general cognitive architecture. Slow
parameters are optimizer-trained across episodes; fast parameters and recurrent
state are episode-local; a learned neural controller modulates event updates.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
from dataclasses import asdict, dataclass
from typing import Sequence, TypedDict

import torch
from torch import nn


@dataclass(frozen=True)
class AssociationEpisode:
    pairs: tuple[tuple[int, int], ...]
    distractors: tuple[tuple[int, int], ...]
    query_key: int
    query_value: int
    seed: int


class EpisodeTrace(TypedDict):
    fast_weights: torch.Tensor
    hidden_state: torch.Tensor
    event_updates: list[dict[str, torch.Tensor]]


def generate_association_episode(*, seed: int, vocab_size: int, num_pairs: int,
                                 distractor_count: int = 0) -> AssociationEpisode:
    if vocab_size < 2 or not 1 <= num_pairs <= vocab_size:
        raise ValueError("vocab_size must be >= 2 and num_pairs in [1, vocab_size]")
    if distractor_count < 0:
        raise ValueError("distractor_count must be non-negative")
    rng = random.Random(seed)
    keys = rng.sample(range(vocab_size), num_pairs)
    values = rng.sample(range(vocab_size), num_pairs)
    pairs = list(zip(keys, values))
    query_key, query_value = pairs[rng.randrange(num_pairs)]
    # Distractors may conflict with the queried association. A learned
    # event-type gate must decide whether each observation changes memory.
    distractors = tuple((rng.randrange(vocab_size), rng.randrange(vocab_size))
                        for _ in range(distractor_count))
    rng.shuffle(pairs)
    return AssociationEpisode(tuple(pairs), distractors, query_key, query_value, seed)


class NeuralPlasticAssociator(nn.Module):
    """Recurrent Core with a learned, differentiable event-update controller."""

    def __init__(self, *, vocab_size: int, hidden_size: int = 16,
                 max_learning_rate: float = 0.5) -> None:
        super().__init__()
        if vocab_size < 2 or hidden_size < 1:
            raise ValueError("vocab_size must be >= 2 and hidden_size positive")
        if not math.isfinite(max_learning_rate) or max_learning_rate <= 0:
            raise ValueError("max_learning_rate must be finite and positive")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_learning_rate = max_learning_rate
        # Long-term weights learned across episodes.
        self.slow_weights = nn.Parameter(torch.zeros(vocab_size, vocab_size))
        self.plasticity = nn.Parameter(torch.full((vocab_size, vocab_size), 0.5))
        self.state_cell = nn.GRUCell(2 * vocab_size + 1, hidden_size)

        # Learned, plastic trait-like parameters are latent control biases, not
        # externally assigned emotion labels or fixed scenario rules.
        self.personality = nn.Parameter(torch.zeros(hidden_size))
        # Inputs include a typed event marker so the network can learn which
        # observations merit updating without a hand-coded scenario branch.
        ctrl_in = 3 * vocab_size + 1 + 2 * hidden_size
        self.update_controller = nn.Sequential(
            nn.Linear(ctrl_in, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 3 + vocab_size * vocab_size),
        )

    def begin_episode(self, *, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        device = device or self.slow_weights.device
        fast = torch.zeros_like(self.slow_weights, device=device)
        hidden = torch.zeros((1, self.hidden_size), device=device)
        return fast, hidden

    def _predict(self, key: torch.Tensor, fast: torch.Tensor) -> torch.Tensor:
        effective = self.slow_weights + self.plasticity * fast
        return torch.softmax(key @ effective, dim=-1)

    def observe(self, key_id: int, value_id: int, fast: torch.Tensor,
                hidden: torch.Tensor, *, event_type: int = 0, learning: bool = True
                ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if not (0 <= key_id < self.vocab_size and 0 <= value_id < self.vocab_size):
            raise ValueError("association symbols are outside the model vocabulary")
        if event_type not in (0, 1):
            raise ValueError("event_type must be 0 (write) or 1 (distractor)")
        if tuple(fast.shape) != tuple(self.slow_weights.shape):
            raise ValueError("fast weight shape does not match model")
        if tuple(hidden.shape) != (1, self.hidden_size):
            raise ValueError("hidden state shape does not match model")
        if not bool(torch.isfinite(fast).all()) or not bool(torch.isfinite(hidden).all()):
            raise ValueError("event state must contain only finite values")
        key = torch.nn.functional.one_hot(torch.tensor([key_id], device=fast.device),
                                          self.vocab_size).to(fast.dtype)
        target = torch.nn.functional.one_hot(torch.tensor([value_id], device=fast.device),
                                             self.vocab_size).to(fast.dtype)
        prediction = self._predict(key, fast)
        # Prediction error is the event-level learning evaluation; the observed
        # target is available here because this is a labeled synthetic write.
        error = target - prediction
        event_marker = fast.new_tensor([[float(event_type)]])
        state_input = torch.cat((key, target, event_marker), dim=-1)
        next_hidden = self.state_cell(state_input, hidden)
        stats = {"prediction": prediction, "error": error, "learning_rate": fast.new_zeros(()),
                 "magnitude": fast.new_zeros(()), "gate": fast.new_zeros(()),
                 "scope": torch.zeros_like(fast)}
        if learning:
            personality = self.personality.unsqueeze(0).expand_as(next_hidden)
            controller_input = torch.cat((key, target, prediction, event_marker,
                                          next_hidden, personality), dim=-1)
            control = self.update_controller(controller_input).squeeze(0)
            rate = self.max_learning_rate * torch.sigmoid(control[0])
            magnitude = 2.0 * torch.sigmoid(control[1])
            gate = torch.sigmoid(control[2])
            # A neural output gives a differentiable, event-dependent update range.
            scope = torch.sigmoid(control[3:]).reshape_as(fast)
            update = gate * rate * magnitude * scope * (key.T @ error)
            fast = fast + update
            if not bool(torch.isfinite(fast).all()):
                raise FloatingPointError("non-finite fast plasticity weights")
            stats.update({"learning_rate": rate, "magnitude": magnitude, "gate": gate, "scope": scope,
                          "update_norm": torch.linalg.vector_norm(update)})
        return fast, next_hidden, stats

    def query(self, key_id: int, fast: torch.Tensor) -> torch.Tensor:
        if not 0 <= key_id < self.vocab_size:
            raise ValueError("query key is outside the model vocabulary")
        if tuple(fast.shape) != tuple(self.slow_weights.shape):
            raise ValueError("fast weight shape does not match model")
        if not bool(torch.isfinite(fast).all()):
            raise ValueError("fast weights must contain only finite values")
        key = torch.nn.functional.one_hot(torch.tensor([key_id], device=fast.device),
                                          self.vocab_size).to(fast.dtype)
        # Immediate state modulates future learning through the controller;
        # retrieval itself is controlled by inspectable slow/fast parameters.
        return self._predict(key, fast).squeeze(0)


def run_episode(model: NeuralPlasticAssociator, episode: AssociationEpisode, *,
                learning: bool = True) -> tuple[torch.Tensor, EpisodeTrace]:
    fast, hidden = model.begin_episode()
    records: list[dict[str, torch.Tensor]] = []
    observations = [*((key, value, 0) for key, value in episode.pairs),
                    *((key, value, 1) for key, value in episode.distractors)]
    for key_id, value_id, event_type in observations:
        fast, hidden, stats = model.observe(key_id, value_id, fast, hidden,
                                            event_type=event_type, learning=learning)
        records.append({name: value.mean() for name, value in stats.items()
                        if name in ("learning_rate", "magnitude", "gate", "update_norm")})
    logits = torch.log(model.query(episode.query_key, fast).clamp_min(1e-8))
    return logits, {"fast_weights": fast, "hidden_state": hidden, "event_updates": records}


def meta_train(model: NeuralPlasticAssociator, episodes: Sequence[AssociationEpisode], *,
               epochs: int = 10, learning_rate: float = 1e-2,
               gate_loss_weight: float = 1.0, seed: int = 0) -> list[float]:
    if (not episodes or epochs < 1 or not math.isfinite(learning_rate)
            or learning_rate <= 0 or not math.isfinite(gate_loss_weight)
            or gate_loss_weight < 0):
        raise ValueError("episodes, positive epochs, and finite positive learning_rate are required")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = random.Random(seed)
    loss_fn = nn.NLLLoss()
    history = []
    for _ in range(epochs):
        order = list(episodes)
        rng.shuffle(order)
        losses = []
        for episode in order:
            optimizer.zero_grad(set_to_none=True)
            logits, trace = run_episode(model, episode)
            target = torch.tensor([episode.query_value], dtype=torch.long,
                                  device=model.slow_weights.device)
            loss = loss_fn(logits.unsqueeze(0), target)
            # The event type is a training label in this synthetic task. The
            # model learns a gate; inference contains no branch on event type.
            gate_losses = []
            for index, values in enumerate(trace["event_updates"]):
                expected = 0.0 if index >= len(episode.pairs) else 1.0
                gate_losses.append(nn.functional.binary_cross_entropy(
                    values["gate"].clamp(1e-6, 1 - 1e-6),
                    values["gate"].new_tensor(expected)))
            if gate_losses:
                loss = loss + gate_loss_weight * torch.stack(gate_losses).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("non-finite meta-training loss")
            loss.backward()
            if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
                   for parameter in model.parameters()):
                raise FloatingPointError("non-finite meta-training gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            before_step = [parameter.detach().clone() for parameter in model.parameters()]
            optimizer.step()
            if not all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
                with torch.no_grad():
                    for parameter, previous in zip(model.parameters(), before_step):
                        parameter.copy_(previous)
                raise FloatingPointError("non-finite meta-training parameter; update rolled back")
            losses.append(float(loss.detach().cpu()))
        history.append(sum(losses) / len(losses))
    return history


@dataclass(frozen=True)
class ConditionScore:
    accuracy: float
    correct: int
    total: int
    by_delay: dict[int, float]


def evaluate(model: NeuralPlasticAssociator, episodes: Sequence[AssociationEpisode], *,
             learning: bool) -> ConditionScore:
    if not episodes:
        raise ValueError("test episodes must not be empty")
    correct = 0
    totals: dict[int, int] = {}
    delay_correct: dict[int, int] = {}
    was_training = model.training
    model.eval()
    try:
        for episode in episodes:
            with torch.no_grad():
                logits, _ = run_episode(model, episode, learning=learning)
            hit = int(int(logits.argmax().item()) == episode.query_value)
            correct += hit
            delay = len(episode.distractors)
            totals[delay] = totals.get(delay, 0) + 1
            delay_correct[delay] = delay_correct.get(delay, 0) + hit
    finally:
        model.train(was_training)
    return ConditionScore(correct / len(episodes), correct, len(episodes),
                          {d: delay_correct[d] / n for d, n in sorted(totals.items())})


def run_experiment(*, seed: int = 2026, train_count: int = 128, test_count: int = 128,
                   vocab_size: int = 8, num_pairs: int = 4, max_delay: int = 6,
                   hidden_size: int = 16, epochs: int = 12,
                   controller_learning_rate: float = 1e-2) -> dict[str, object]:
    if seed < 0 or min(train_count, test_count) < 1 or max_delay < 0:
        raise ValueError("seed/count/delay parameters are invalid")
    # Disjoint episode seeds across train and evaluation.
    train_start = seed * (train_count + test_count)
    test_start = train_start + train_count
    train = [generate_association_episode(seed=train_start + i, vocab_size=vocab_size,
                                          num_pairs=num_pairs, distractor_count=i % (max_delay + 1))
             for i in range(train_count)]
    test = [generate_association_episode(seed=test_start + i, vocab_size=vocab_size,
                                         num_pairs=num_pairs, distractor_count=i % (max_delay + 1))
            for i in range(test_count)]
    torch.manual_seed(seed)
    model = NeuralPlasticAssociator(vocab_size=vocab_size, hidden_size=hidden_size)
    initial = {name: value.detach().clone() for name, value in model.named_parameters()}
    losses = meta_train(model, train, epochs=epochs, learning_rate=controller_learning_rate,
                        gate_loss_weight=1.0, seed=seed + 1)
    fixed = evaluate(model, test, learning=False)
    online = evaluate(model, test, learning=True)
    changed = {name: not torch.equal(initial[name], value.detach())
               for name, value in model.named_parameters()}
    probe_a = AssociationEpisode(((0, 1),), (), 0, 1, -1)
    probe_b = AssociationEpisode(((0, 2),), (), 0, 2, -2)
    with torch.no_grad():
        output_a, _ = run_episode(model, probe_a)
        output_b, _ = run_episode(model, probe_b)
        control_episode = next((episode for episode in test if episode.distractors), test[0])
        _, control_trace = run_episode(model, control_episode)
    write_gates = [float(record["gate"]) for record in control_trace["event_updates"][:len(control_episode.pairs)]]
    distractor_gates = [float(record["gate"]) for record in control_trace["event_updates"][len(control_episode.pairs):]]
    return {
        "task": "episodic_random_association",
        "generator_version": 1,
        "code_revision": os.environ.get("LYACORE_REVISION", "unrecorded"),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "seed": seed,
        "train_seed_range": [train_start, train_start + train_count - 1],
        "test_seed_range": [test_start, test_start + test_count - 1],
        "device": str(model.slow_weights.device),
        "configuration": {"train_count": train_count, "test_count": test_count,
                           "vocab_size": vocab_size, "num_pairs": num_pairs,
                           "max_delay": max_delay, "hidden_size": hidden_size, "epochs": epochs},
        "parameters_changed_during_meta_training": changed,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "meta_loss_start_end": [losses[0], losses[-1]],
        "fixed_weights": asdict(fixed),
        "online_plasticity": asdict(online),
        "random_chance": 1.0 / vocab_size,
        "explicit_memory_oracle": 1.0,
        "controller_gate_mean": {
            "write": sum(write_gates) / len(write_gates) if write_gates else None,
            "distractor": (sum(distractor_gates) / len(distractor_gates)
                           if distractor_gates else None),
        },
        "same_query_after_different_history": {
            "query_key": 0,
            "history_a": {"key": 0, "value": 1},
            "history_b": {"key": 0, "value": 2},
            "output_a": output_a.exp().cpu().tolist(),
            "output_b": output_b.exp().cpu().tolist(),
            "different": not torch.equal(output_a, output_b),
        },
        "claim_boundary": "Synthetic episodic association only; no evidence of general cognition, affect, or consciousness.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-count", type=int, default=128)
    parser.add_argument("--test-count", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=8)
    parser.add_argument("--num-pairs", type=int, default=4)
    parser.add_argument("--max-delay", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    report = run_experiment(seed=args.seed, train_count=args.train_count,
                            test_count=args.test_count, vocab_size=args.vocab_size,
                            num_pairs=args.num_pairs, max_delay=args.max_delay,
                            hidden_size=args.hidden_size, epochs=args.epochs)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
