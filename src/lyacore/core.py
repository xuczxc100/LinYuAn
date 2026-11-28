"""Small deterministic reference model for Core state transitions.

This is an equation-level prototype, not a trained model or a language reasoner.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Sequence


@dataclass(frozen=True)
class CoreConfig:
    input_size: int
    state_size: int
    trace_decay: float = 0.9
    plasticity_rate: float = 0.02
    plasticity_scale: float = 0.1

    def __post_init__(self) -> None:
        if self.input_size < 1 or self.state_size < 1:
            raise ValueError("input_size and state_size must be positive")
        if not all(math.isfinite(value) for value in (
            self.trace_decay, self.plasticity_rate, self.plasticity_scale
        )):
            raise ValueError("plasticity parameters must be finite")
        if not 0.0 <= self.trace_decay <= 1.0:
            raise ValueError("trace_decay must be in [0, 1]")
        if self.plasticity_rate < 0.0 or self.plasticity_scale < 0.0:
            raise ValueError("plasticity parameters must be non-negative")


class CognitiveCore:
    """A tiny recurrent state-space baseline with an episode-local fast trace."""

    SNAPSHOT_VERSION = 1

    def __init__(self, config: CoreConfig, seed: int = 0) -> None:
        self.config = config
        rng = random.Random(seed)
        scale_x = 1.0 / math.sqrt(config.input_size)
        scale_h = 1.0 / math.sqrt(config.state_size)
        self.w_x = [
            [rng.uniform(-scale_x, scale_x) for _ in range(config.input_size)]
            for _ in range(config.state_size)
        ]
        self.w_h = [
            [rng.uniform(-scale_h, scale_h) for _ in range(config.state_size)]
            for _ in range(config.state_size)
        ]
        self.g_x = [
            [rng.uniform(-scale_x, scale_x) for _ in range(config.input_size)]
            for _ in range(config.state_size)
        ]
        self.g_h = [
            [rng.uniform(-scale_h, scale_h) for _ in range(config.state_size)]
            for _ in range(config.state_size)
        ]
        self.state = [0.0] * config.state_size
        self.trace = [[0.0] * config.state_size for _ in range(config.state_size)]

    @staticmethod
    def _dot(weights: Sequence[float], values: Sequence[float]) -> float:
        return sum(w * v for w, v in zip(weights, values))

    @staticmethod
    def _sigmoid(value: float) -> float:
        # Stable sigmoid for large positive/negative values.
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    def step(self, observation: Sequence[float]) -> tuple[float, ...]:
        if len(observation) != self.config.input_size:
            raise ValueError(
                f"expected {self.config.input_size} observation values, got {len(observation)}"
            )
        if not all(math.isfinite(float(value)) for value in observation):
            raise ValueError("observation must contain only finite values")

        previous = self.state[:]
        next_state: list[float] = []
        for i in range(self.config.state_size):
            x_term = self._dot(self.w_x[i], observation)
            recurrent = [
                self.w_h[i][j] + self.config.plasticity_scale * self.trace[i][j]
                for j in range(self.config.state_size)
            ]
            candidate = math.tanh(x_term + self._dot(recurrent, previous))
            gate = self._sigmoid(
                self._dot(self.g_x[i], observation) + self._dot(self.g_h[i], previous)
            )
            next_state.append((1.0 - gate) * previous[i] + gate * candidate)

        rate = self.config.plasticity_rate
        decay = self.config.trace_decay
        self.trace = [
            [decay * self.trace[i][j] + rate * previous[i] * next_state[j]
             for j in range(self.config.state_size)]
            for i in range(self.config.state_size)
        ]
        self.state = next_state
        return tuple(next_state)

    def reset_episode(self, *, reset_state: bool = True) -> None:
        """Clear fast adaptation; optionally retain recurrent state explicitly."""
        self.trace = [[0.0] * self.config.state_size for _ in range(self.config.state_size)]
        if reset_state:
            self.state = [0.0] * self.config.state_size

    def snapshot(self) -> dict:
        return {
            "version": self.SNAPSHOT_VERSION,
            "config": asdict(self.config),
            "state": self.state[:],
            "trace": [row[:] for row in self.trace],
            "weights": {name: [row[:] for row in getattr(self, name)]
                        for name in ("w_x", "w_h", "g_x", "g_h")},
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> "CognitiveCore":
        if snapshot.get("version") != cls.SNAPSHOT_VERSION:
            raise ValueError("unsupported snapshot version")
        core = cls(CoreConfig(**snapshot["config"]))
        size = core.config.state_size
        if len(snapshot["state"]) != size or len(snapshot["trace"]) != size:
            raise ValueError("snapshot state dimensions do not match config")
        if any(len(row) != size for row in snapshot["trace"]):
            raise ValueError("snapshot trace dimensions do not match config")
        state = [float(value) for value in snapshot["state"]]
        trace = [[float(value) for value in row] for row in snapshot["trace"]]
        if not all(math.isfinite(value) for value in state):
            raise ValueError("snapshot state must contain only finite values")
        if not all(math.isfinite(value) for row in trace for value in row):
            raise ValueError("snapshot trace must contain only finite values")
        core.state = state
        core.trace = trace
        for name in ("w_x", "w_h", "g_x", "g_h"):
            matrix = snapshot["weights"][name]
            expected_columns = core.config.input_size if name in ("w_x", "g_x") else size
            if len(matrix) != size or any(len(row) != expected_columns for row in matrix):
                raise ValueError(f"snapshot {name} dimensions do not match config")
            matrix = [[float(value) for value in row] for row in matrix]
            if not all(math.isfinite(value) for row in matrix for value in row):
                raise ValueError(f"snapshot {name} must contain only finite values")
            setattr(core, name, matrix)
        return core
