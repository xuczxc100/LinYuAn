"""Trainable GRU baseline for episodic key/value association (optional PyTorch)."""

import argparse
from dataclasses import asdict
import json
import math
import os
import random
from typing import Sequence

import torch
from torch import nn

from lyacore.benchmarks.delayed_association import (
    Episode,
    EvaluationResult,
    constant_policy,
    evaluate_policy,
    explicit_memory_policy,
    generate_episode,
    random_policy,
)


def encode_episode(episode: Episode, vocab_size: int) -> tuple[torch.Tensor, int]:
    """Encode events as type + key/value one-hot features and return target index."""
    if vocab_size < 1:
        raise ValueError("vocab_size must be positive")
    rows: list[list[float]] = []
    event_type_index = {"write": 0, "distractor": 1, "query": 2}
    memory: dict[int, int] = {}
    query_keys: list[int] = []
    for position, event in enumerate(episode.events):
        if event.kind not in event_type_index:
            raise ValueError(f"unsupported event kind: {event.kind}")
        if event.kind in ("write", "distractor"):
            if event.key is None or event.value is None:
                raise ValueError(f"{event.kind} events require both key and value")
            memory[event.key] = event.value
        else:
            if event.key is None or event.value is not None:
                raise ValueError("query events require a key and no value")
            query_keys.append(event.key)
            if position != len(episode.events) - 1:
                raise ValueError("episode must contain exactly one final query")

        row = [0.0] * (3 + 2 * vocab_size)
        row[event_type_index[event.kind]] = 1.0
        if event.key is not None:
            key_index = event.key - episode.symbol_offset
            if not 0 <= key_index < vocab_size:
                raise ValueError("event key is outside the declared key vocabulary")
            row[3 + key_index] = 1.0
        if event.value is not None:
            value_index = event.value - (episode.symbol_offset + vocab_size)
            if not 0 <= value_index < vocab_size:
                raise ValueError("event value is outside the declared value vocabulary")
            row[3 + vocab_size + value_index] = 1.0
        rows.append(row)

    if len(query_keys) != 1 or episode.events[-1].kind != "query":
        raise ValueError("episode must contain exactly one final query")
    if memory.get(query_keys[0]) != episode.target:
        raise ValueError("episode target does not match its final query memory value")
    target_index = episode.target - (episode.symbol_offset + vocab_size)
    if not 0 <= target_index < vocab_size:
        raise ValueError("episode target is outside the declared value vocabulary")
    return torch.tensor(rows, dtype=torch.float32), target_index


class AssociativeGRU(nn.Module):
    """A small recurrent baseline that predicts the queried value class."""

    def __init__(self, *, input_size: int, hidden_size: int, num_values: int) -> None:
        super().__init__()
        if min(input_size, hidden_size, num_values) < 1:
            raise ValueError("model dimensions must be positive")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_values = num_values
        self.cell = nn.GRUCell(input_size, hidden_size)
        self.readout = nn.Linear(hidden_size, num_values)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 2 or sequence.shape[1] != self.input_size or sequence.shape[0] < 1:
            raise ValueError("sequence must have shape [time, input_size] with time >= 1")
        hidden = sequence.new_zeros((1, self.hidden_size))
        for timestep in sequence.unbind(0):
            hidden = self.cell(timestep.unsqueeze(0), hidden)
        return self.readout(hidden).squeeze(0)


def train_model(
    model: AssociativeGRU,
    episodes: Sequence[Episode],
    *,
    vocab_size: int,
    epochs: int = 10,
    learning_rate: float = 1e-3,
    seed: int = 0,
) -> list[float]:
    """Train on episodic examples and return mean pre-update loss per epoch."""
    if not episodes:
        raise ValueError("training episodes must not be empty")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if model.num_values != vocab_size:
        raise ValueError("model output size must equal vocab_size")

    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    rng = random.Random(seed)
    history: list[float] = []
    model.train()
    for _epoch in range(epochs):
        order = list(episodes)
        rng.shuffle(order)
        losses: list[float] = []
        for episode in order:
            sequence, target = encode_episode(episode, vocab_size)
            sequence = sequence.to(device)
            target_tensor = torch.tensor([target], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(sequence).unsqueeze(0)
            loss = loss_fn(logits, target_tensor)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        history.append(sum(losses) / len(losses))
    return history


def evaluate_model(
    model: AssociativeGRU,
    episodes: Sequence[Episode],
    *,
    vocab_size: int,
) -> EvaluationResult:
    """Evaluate deterministic argmax predictions using shared delay metrics."""
    prior_training = model.training
    model.eval()

    def policy(episode: Episode, _rng: random.Random) -> int:
        device = next(model.parameters()).device
        sequence, _ = encode_episode(episode, vocab_size)
        with torch.no_grad():
            prediction = int(model(sequence.to(device)).argmax(dim=-1).item())
        return episode.symbol_offset + vocab_size + prediction

    try:
        return evaluate_policy(policy, episodes)
    finally:
        model.train(prior_training)


def run_experiment(
    *,
    train_count: int = 256,
    test_count: int = 128,
    vocab_size: int = 8,
    num_pairs: int = 4,
    max_delay: int = 6,
    hidden_size: int = 32,
    epochs: int = 20,
    learning_rate: float = 3e-3,
    seed: int = 2026,
    device_name: str = "auto",
) -> dict[str, object]:
    """Train on generated episodes and compare against policies on separate episodes."""
    if train_count < 1 or test_count < 1:
        raise ValueError("train_count and test_count must be positive")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if max_delay < 0:
        raise ValueError("max_delay must be non-negative")
    if device_name not in ("auto", "cpu", "cuda"):
        raise ValueError("device_name must be auto, cpu, or cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto"
        else device_name
    )

    train_seed_start = seed * (train_count + test_count)
    test_seed_start = train_seed_start + train_count
    train_set = [
        generate_episode(
            seed=train_seed_start + index,
            vocab_size=vocab_size,
            num_pairs=num_pairs,
            delay=index % (max_delay + 1),
        )
        for index in range(train_count)
    ]
    test_set = [
        generate_episode(
            seed=test_seed_start + index,
            vocab_size=vocab_size,
            num_pairs=num_pairs,
            delay=index % (max_delay + 1),
        )
        for index in range(test_count)
    ]

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = AssociativeGRU(
        input_size=3 + 2 * vocab_size,
        hidden_size=hidden_size,
        num_values=vocab_size,
    ).to(device)
    loss_history = train_model(
        model,
        train_set,
        vocab_size=vocab_size,
        epochs=epochs,
        learning_rate=learning_rate,
        seed=seed + 1,
    )
    baseline_metrics = {
        "constant_no_context": asdict(evaluate_policy(constant_policy, test_set, seed=seed)),
        "random_chance": asdict(evaluate_policy(random_policy, test_set, seed=seed)),
        "explicit_memory_upper_bound": asdict(
            evaluate_policy(explicit_memory_policy, test_set, seed=seed)
        ),
        "trained_gru": asdict(evaluate_model(model, test_set, vocab_size=vocab_size)),
    }
    return {
        "task": "delayed_association",
        "code_revision": os.environ.get("LYACORE_REVISION", "unrecorded"),
        "seed": seed,
        "train_count": train_count,
        "test_count": test_count,
        "split": "non-overlapping episode seed ranges per run; shared symbol vocabulary",
        "train_seed_range": [train_seed_start, train_seed_start + train_count - 1],
        "test_seed_range": [test_seed_start, test_seed_start + test_count - 1],
        "vocab_size": vocab_size,
        "num_pairs": num_pairs,
        "max_delay": max_delay,
        "hidden_size": hidden_size,
        "epochs": epochs,
        "device": str(device),
        "loss_history": loss_history,
        "results": baseline_metrics,
        "claim_boundary": "Single configured synthetic task run; no general reasoning, personality, or consciousness claim.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-count", type=int, default=256)
    parser.add_argument("--test-count", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=8)
    parser.add_argument("--num-pairs", type=int, default=4)
    parser.add_argument("--max-delay", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    report = run_experiment(
        train_count=args.train_count,
        test_count=args.test_count,
        vocab_size=args.vocab_size,
        num_pairs=args.num_pairs,
        max_delay=args.max_delay,
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device_name=args.device,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
