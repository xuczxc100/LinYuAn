"""Synthetic delayed-association task and deterministic baseline evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import random
from typing import Callable, Sequence


@dataclass(frozen=True)
class Event:
    kind: str
    key: int | None = None
    value: int | None = None


@dataclass(frozen=True)
class Episode:
    events: tuple[Event, ...]
    target: int
    delay: int
    value_candidates: tuple[int, ...]
    symbol_offset: int


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    total: int
    correct: int
    by_delay: dict[int, float]


Policy = Callable[[Episode, random.Random], int | None]


def generate_episode(
    *, seed: int, vocab_size: int, num_pairs: int, delay: int, symbol_offset: int = 0
) -> Episode:
    """Create a random key/value episode and query after competing associations.

    Key and value symbol ranges are disjoint. `symbol_offset` shifts the IDs
    but does not by itself define a train/test split or prove generalization.
    """
    if vocab_size < 1 or not 1 <= num_pairs <= vocab_size:
        raise ValueError("num_pairs must be in [1, vocab_size]")
    if delay < 0:
        raise ValueError("delay must be non-negative")
    if symbol_offset < 0:
        raise ValueError("symbol_offset must be non-negative")

    rng = random.Random(seed)
    keys = rng.sample(range(symbol_offset, symbol_offset + vocab_size), num_pairs)
    values = rng.sample(
        range(symbol_offset + vocab_size, symbol_offset + 2 * vocab_size), num_pairs
    )
    target_index = rng.randrange(num_pairs)
    writes = [Event("write", key, value) for key, value in zip(keys, values)]
    rng.shuffle(writes)
    query_key = keys[target_index]
    target = values[target_index]
    distractor_keys = [
        key for key in range(symbol_offset, symbol_offset + vocab_size) if key != query_key
    ]
    if delay and not distractor_keys:
        raise ValueError("distractor events require at least two key symbols")
    distractors = [
        Event("distractor", rng.choice(distractor_keys), rng.choice(values))
        for _ in range(delay)
    ]
    events = tuple(writes + distractors + [Event("query", query_key)])
    candidates = tuple(range(symbol_offset + vocab_size, symbol_offset + 2 * vocab_size))
    return Episode(events, target, delay, candidates, symbol_offset)


def explicit_memory_policy(episode: Episode, _rng: random.Random) -> int | None:
    """Upper-bound baseline that stores every observed key/value pair."""
    memory: dict[int, int] = {}
    for event in episode.events:
        if event.kind in ("write", "distractor") and event.key is not None and event.value is not None:
            memory[event.key] = event.value
        elif event.kind == "query" and event.key is not None:
            return memory.get(event.key)
    return None


def random_policy(episode: Episode, rng: random.Random) -> int:
    """Uniform chance baseline over the episode's declared value vocabulary."""
    return rng.choice(episode.value_candidates)


def constant_policy(episode: Episode, _rng: random.Random) -> int:
    """No-context baseline; always predict the first candidate symbol."""
    return episode.value_candidates[0]


def evaluate_policy(
    policy: Policy, episodes: Sequence[Episode], *, seed: int = 0
) -> EvaluationResult:
    if not episodes:
        raise ValueError("at least one episode is required")
    rng = random.Random(seed)
    correct = 0
    counts: dict[int, int] = {}
    delay_correct: dict[int, int] = {}
    for episode in episodes:
        prediction = policy(episode, rng)
        is_correct = prediction == episode.target
        correct += int(is_correct)
        counts[episode.delay] = counts.get(episode.delay, 0) + 1
        delay_correct[episode.delay] = delay_correct.get(episode.delay, 0) + int(is_correct)
    return EvaluationResult(
        accuracy=correct / len(episodes),
        total=len(episodes),
        correct=correct,
        by_delay={delay: delay_correct[delay] / count for delay, count in sorted(counts.items())},
    )


def run_baselines(*, episodes: int, vocab_size: int, num_pairs: int, max_delay: int,
                  seed: int, symbol_offset: int) -> dict[str, object]:
    if episodes < 1 or max_delay < 0:
        raise ValueError("episodes must be positive and max_delay non-negative")
    if max_delay > 0 and vocab_size < 2:
        raise ValueError("distractor events require at least two key symbols")
    cases = [
        generate_episode(
            seed=seed + index,
            vocab_size=vocab_size,
            num_pairs=num_pairs,
            delay=index % (max_delay + 1),
            symbol_offset=symbol_offset,
        )
        for index in range(episodes)
    ]
    results = {}
    for name, policy in (
        ("constant_no_context", constant_policy),
        ("random_chance", random_policy),
        ("explicit_memory_upper_bound", explicit_memory_policy),
    ):
        results[name] = asdict(evaluate_policy(policy, cases, seed=seed))
    return {
        "task": "delayed_association",
        "seed": seed,
        "episodes": episodes,
        "vocab_size": vocab_size,
        "num_pairs": num_pairs,
        "max_delay": max_delay,
        "symbol_offset": symbol_offset,
        "results": results,
        "claim_boundary": "Synthetic baselines only; no train/test split or neural/general-reasoning result is implemented.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--vocab-size", type=int, default=16)
    parser.add_argument("--num-pairs", type=int, default=8)
    parser.add_argument("--max-delay", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--symbol-offset", type=int, default=10000)
    args = parser.parse_args()
    report = run_baselines(
        episodes=args.episodes,
        vocab_size=args.vocab_size,
        num_pairs=args.num_pairs,
        max_delay=args.max_delay,
        seed=args.seed,
        symbol_offset=args.symbol_offset,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
