"""Meta-trained event-level fast plasticity for episodic association.

This is a narrow research model, not a general cognitive architecture. Slow
parameters are optimizer-trained across episodes; fast parameters and recurrent
state are episode-local; a learned neural controller modulates event updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence, TypedDict, cast

import torch
from torch import nn


@dataclass(frozen=True)
class AssociationEpisode:
    pairs: tuple[tuple[int, int], ...]
    distractors: tuple[tuple[int, int], ...]
    query_key: int
    query_value: int
    seed: int


@dataclass(frozen=True)
class FeedbackTask:
    """One task's labeled demonstrations, queries, and observable trait context."""
    demonstrations: tuple[AssociationEpisode, ...]
    evaluation: tuple[AssociationEpisode, ...]
    personality_profile: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

    def __post_init__(self) -> None:
        if not self.demonstrations or not self.evaluation:
            raise ValueError("feedback tasks need demonstrations and evaluation episodes")
        if (len(self.personality_profile) != 3
                or not all(math.isfinite(value) and value >= 0
                           for value in self.personality_profile)
                or abs(sum(self.personality_profile) - 1.0) > 1e-6):
            raise ValueError("personality_profile must be a finite non-negative 3-value simplex")
        seeds = [episode.seed for episode in (*self.demonstrations, *self.evaluation)]
        if len(seeds) != len(set(seeds)):
            raise ValueError("feedback demonstration and evaluation seeds must be disjoint")
        signatures = [
            (episode.pairs, episode.distractors, episode.query_key)
            for episode in (*self.demonstrations, *self.evaluation)
        ]
        if len(signatures) != len(set(signatures)):
            raise ValueError("feedback task contains duplicate observable episodes")


class EpisodeTrace(TypedDict):
    fast_weights: torch.Tensor
    hidden_state: torch.Tensor
    affect_state: torch.Tensor
    motivation_state: torch.Tensor
    task_state: torch.Tensor
    module_weights: torch.Tensor
    event_updates: list[dict[str, torch.Tensor]]
    support_event_updates: list[list[dict[str, torch.Tensor]]]


class DecisionTrace(TypedDict):
    module_weights: torch.Tensor
    motivation_module_bias: torch.Tensor
    module_logits: dict[str, torch.Tensor]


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


def generate_latest_write_episode(*, seed: int, vocab_size: int, num_pairs: int,
                                  distractor_count: int) -> AssociationEpisode:
    """Generate a transfer family whose target is the latest write to a key."""
    if vocab_size < 2 or not 1 <= num_pairs <= vocab_size:
        raise ValueError("vocab_size must be >= 2 and num_pairs in [1, vocab_size]")
    if distractor_count < 1:
        raise ValueError("latest-write episodes require at least one distractor")
    base = generate_association_episode(seed=seed, vocab_size=vocab_size,
                                        num_pairs=num_pairs, distractor_count=0)
    rng = random.Random(seed ^ 0x5A17)
    original = base.query_value
    replacement = rng.choice([value for value in range(vocab_size) if value != original])
    distractors = [(rng.choice([key for key in range(vocab_size)
                                 if key != base.query_key]),
                    rng.randrange(vocab_size))
                   for _ in range(distractor_count - 1)]
    # The novel target-changing event occurs last; preceding distractors cannot
    # overwrite the queried key, so its latest-write target is unambiguous.
    distractors.append((base.query_key, replacement))
    return AssociationEpisode(base.pairs, tuple(distractors), base.query_key,
                              replacement, seed)


class NeuralPlasticAssociator(nn.Module):
    """Recurrent Core with a learned, differentiable event-update controller."""

    def __init__(self, *, vocab_size: int, hidden_size: int = 16,
                 max_learning_rate: float = 0.5,
                 modulation_enabled: bool = True) -> None:
        super().__init__()
        if vocab_size < 2 or hidden_size < 1:
            raise ValueError("vocab_size must be >= 2 and hidden_size positive")
        if not math.isfinite(max_learning_rate) or max_learning_rate <= 0:
            raise ValueError("max_learning_rate must be finite and positive")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_learning_rate = max_learning_rate
        self.modulation_enabled = modulation_enabled
        # Long-term weights learned across episodes.
        self.slow_weights = nn.Parameter(torch.zeros(vocab_size, vocab_size))
        self.plasticity = nn.Parameter(torch.full((vocab_size, vocab_size), 0.5))
        self.state_cell = nn.GRUCell(2 * vocab_size + 1, hidden_size)

        # Learned slow trait-like biases initialize and condition a dynamic
        # task-modulation state; these have no human/personality semantics.
        self.personality = nn.Parameter(torch.zeros(3))
        # Demonstration feedback updates a task-local state in Core. This is
        # distinct from episode-local fast association weights and hidden state.
        self.feedback_cell = nn.GRUCell(3 * vocab_size, hidden_size)
        # Affect dimensions are computational targets (valence and arousal),
        # not labels for subjective or human emotional experience.
        self.affect_cell = nn.GRUCell(hidden_size + 9, 2)
        # Motivation receives affect, task progress, and personality; affect
        # receives prior motivation and personality, making the bidirectional
        # coupling learned through recurrent weights rather than fixed formulas.
        self.motivation_cell = nn.GRUCell(hidden_size + 8, 3)
        self.intrinsic_reward_head = nn.Sequential(
            nn.Linear(3, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1),
        )
        # Three inspectable cognitive contributions: slow prior, episodic
        # fast-memory trace, and recurrent state. A learned gate combines them.
        self.recurrent_readout = nn.Linear(hidden_size, vocab_size)
        self.cognitive_module_gate = nn.Sequential(
            nn.Linear(2 * hidden_size + 2 + 3 + 3 + 3, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 3),
        )
        self.cognitive_module_prior = nn.Parameter(torch.zeros(3))
        # Motivation selects among Core's cognitive modules; it does not own a
        # parallel action-class head. The Core alone combines module evidence
        # into the final action distribution.
        self.motivation_module_gate = nn.Linear(3, 3)
        # Inputs include a typed event marker so the network can learn which
        # observations merit updating without a hand-coded scenario branch.
        ctrl_in = 3 * vocab_size + 1 + 2 + 3 + 3
        self.update_controller = nn.Sequential(
            nn.Linear(ctrl_in, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 3 + vocab_size * vocab_size),
        )

    def begin_episode(self, *, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        device = device or self.slow_weights.device
        fast = torch.zeros_like(self.slow_weights, device=device)
        hidden = torch.zeros((1, self.hidden_size), device=device)
        return fast, hidden

    def begin_task(self, *, device: torch.device | None = None) -> torch.Tensor:
        """Start a task-local state that persists across feedback demonstrations."""
        device = device or self.slow_weights.device
        return torch.zeros((self.hidden_size,), device=device,
                           dtype=self.slow_weights.dtype)

    def observe_feedback(self, task_state: torch.Tensor, query_key: int,
                         prediction: torch.Tensor, target_value: int) -> torch.Tensor:
        """Update Core's task state from an explicit query/answer feedback event."""
        if not 0 <= query_key < self.vocab_size or not 0 <= target_value < self.vocab_size:
            raise ValueError("feedback symbols are outside the model vocabulary")
        if tuple(task_state.shape) != (self.hidden_size,):
            raise ValueError("task feedback state shape does not match model")
        if tuple(prediction.shape) != (self.vocab_size,):
            raise ValueError("feedback prediction shape does not match model")
        if not all(bool(torch.isfinite(value).all())
                   for value in (task_state, prediction)):
            raise ValueError("feedback state and prediction must be finite")
        key = torch.nn.functional.one_hot(
            torch.tensor(query_key, device=task_state.device), self.vocab_size
        ).to(task_state.dtype)
        target = torch.nn.functional.one_hot(
            torch.tensor(target_value, device=task_state.device), self.vocab_size
        ).to(task_state.dtype)
        probabilities = torch.softmax(prediction.to(task_state.dtype), dim=-1)
        feedback = torch.cat((key, probabilities, target), dim=-1).unsqueeze(0)
        return self.feedback_cell(feedback, task_state.unsqueeze(0)).squeeze(0)

    def _predict(self, key: torch.Tensor, fast: torch.Tensor) -> torch.Tensor:
        effective = self.slow_weights + self.plasticity * fast
        return torch.softmax(key @ effective, dim=-1)

    def observe(self, key_id: int, value_id: int, fast: torch.Tensor,
                hidden: torch.Tensor, *, event_type: int = 0, learning: bool = True,
                reveal_event_type: bool = True, affect_state: torch.Tensor | None = None,
                motivation_state: torch.Tensor | None = None,
                ablate: set[str] | frozenset[str] = frozenset()
                ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if not set(ablate).issubset({"affect", "motivation", "personality",
                                    "coupling", "episodic_memory", "feedback"}):
            raise ValueError("unknown neural-module ablation")
        if not (0 <= key_id < self.vocab_size and 0 <= value_id < self.vocab_size):
            raise ValueError("association symbols are outside the model vocabulary")
        if event_type not in (0, 1):
            raise ValueError("event_type must be 0 (write) or 1 (distractor)")
        if tuple(fast.shape) != tuple(self.slow_weights.shape):
            raise ValueError("fast weight shape does not match model")
        if tuple(hidden.shape) != (1, self.hidden_size):
            raise ValueError("hidden state shape does not match model")
        if affect_state is None:
            affect_state = fast.new_zeros((2,))
        assert affect_state is not None
        if tuple(affect_state.shape) != (2,):
            raise ValueError("affect state shape does not match model")
        if motivation_state is None:
            motivation_state = fast.new_zeros((3,))
        if tuple(motivation_state.shape) != (3,):
            raise ValueError("motivation state shape does not match model")
        if not bool(torch.isfinite(fast).all()) or not bool(torch.isfinite(hidden).all()):
            raise ValueError("event state must contain only finite values")
        if not bool(torch.isfinite(affect_state).all()):
            raise ValueError("affect state must contain only finite values")
        if not bool(torch.isfinite(motivation_state).all()):
            raise ValueError("motivation state must contain only finite values")
        key = torch.nn.functional.one_hot(torch.tensor([key_id], device=fast.device),
                                          self.vocab_size).to(fast.dtype)
        target = torch.nn.functional.one_hot(torch.tensor([value_id], device=fast.device),
                                             self.vocab_size).to(fast.dtype)
        prediction = self._predict(key, fast)
        # Prediction error is the event-level learning evaluation; the observed
        # target is available here because this is a labeled synthetic write.
        error = target - prediction
        # In the self-supervised condition, remove the event label completely
        # from both recurrent state and controller inputs.
        event_marker = fast.new_tensor([[float(event_type) if reveal_event_type else 0.0]])
        state_input = torch.cat((key, target, event_marker), dim=-1)
        next_hidden = self.state_cell(state_input, hidden)
        target_probability = prediction[0, value_id].clamp_min(1e-8)
        surprise = -torch.log(target_probability) / math.log(self.vocab_size)
        uncertainty = -(prediction * prediction.clamp_min(1e-8).log()).sum() / math.log(self.vocab_size)
        affect_motivation_state = (motivation_state if "motivation" not in ablate
                                   and "coupling" not in ablate
                                   else torch.zeros_like(motivation_state))
        affect_personality = (self.personality if "personality" not in ablate
                              and "coupling" not in ablate
                              else torch.zeros_like(self.personality))
        modulation_input = torch.cat((next_hidden, surprise.reshape(1, 1),
                                      uncertainty.reshape(1, 1), error.abs().mean().reshape(1, 1),
                                      affect_motivation_state.unsqueeze(0),
                                      affect_personality.unsqueeze(0)), dim=-1)
        next_affect_state = self.affect_cell(modulation_input,
                                             affect_state.reshape(1, 2)).squeeze(0)
        stats = {"prediction": prediction, "error": error, "learning_rate": fast.new_zeros(()),
                 "magnitude": fast.new_zeros(()), "gate": fast.new_zeros(()),
                 "scope": torch.zeros_like(fast), "update_delta": torch.zeros_like(fast),
                 "affect_state": next_affect_state,
                 "surprise": surprise, "uncertainty": uncertainty}
        if learning:
            controller_affect_state = (next_affect_state if self.modulation_enabled
                                       and "affect" not in ablate and "coupling" not in ablate
                                       else torch.zeros_like(next_affect_state))
            controller_motivation_state = (motivation_state if "motivation" not in ablate
                                           and "coupling" not in ablate
                                           else torch.zeros_like(motivation_state))
            controller_personality = (self.personality if "personality" not in ablate
                                      and "coupling" not in ablate
                                      else torch.zeros_like(self.personality))
            controller_input = torch.cat((key, target, prediction, event_marker,
                                          controller_affect_state.unsqueeze(0),
                                          controller_motivation_state.unsqueeze(0),
                                          controller_personality.unsqueeze(0)), dim=-1)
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
            stats.update({"learning_rate": rate, "magnitude": magnitude, "gate": gate,
                          "scope": scope, "update_delta": update,
                          "update_norm": torch.linalg.vector_norm(update)})
        post_update_probability = self._predict(key, fast)[0, value_id].clamp_min(1e-8)
        post_update_surprise = -torch.log(post_update_probability) / math.log(self.vocab_size)
        learning_progress = surprise - post_update_surprise
        motivation_affect_state = (next_affect_state if "affect" not in ablate
                                   and "coupling" not in ablate
                                   else torch.zeros_like(next_affect_state))
        motivation_personality = (self.personality if "personality" not in ablate
                                  and "coupling" not in ablate
                                  else torch.zeros_like(self.personality))
        motivation_input = torch.cat((next_hidden, motivation_affect_state.reshape(1, 2),
                                      surprise.reshape(1, 1), uncertainty.reshape(1, 1),
                                      learning_progress.reshape(1, 1),
                                      motivation_personality.unsqueeze(0)), dim=-1)
        next_motivation_state = self.motivation_cell(
            motivation_input, motivation_state.reshape(1, 3)).squeeze(0)
        intrinsic_reward = self.intrinsic_reward_head(next_motivation_state).squeeze()
        stats["learning_progress"] = learning_progress
        stats["motivation_state"] = next_motivation_state
        stats["intrinsic_reward"] = intrinsic_reward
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

    def decide(self, key_id: int, fast: torch.Tensor, hidden: torch.Tensor,
                affect_state: torch.Tensor, motivation_state: torch.Tensor, *,
                task_state: torch.Tensor | None = None,
                personality_profile: torch.Tensor | None = None,
                ablate: set[str] | frozenset[str] = frozenset()
                ) -> tuple[torch.Tensor, DecisionTrace]:
        """Combine cognitive-module logits through a learned state/personality gate."""
        allowed = {"affect", "motivation", "personality", "coupling",
                   "episodic_memory", "feedback"}
        if not set(ablate).issubset(allowed):
            raise ValueError("unknown cognitive ablation")
        if not 0 <= key_id < self.vocab_size:
            raise ValueError("query key is outside the model vocabulary")
        if tuple(fast.shape) != tuple(self.slow_weights.shape):
            raise ValueError("fast weight shape does not match model")
        if tuple(hidden.shape) != (1, self.hidden_size):
            raise ValueError("hidden state shape does not match model")
        if tuple(affect_state.shape) != (2,) or tuple(motivation_state.shape) != (3,):
            raise ValueError("affect or motivation state shape does not match model")
        if task_state is None:
            task_state = self.begin_task(device=fast.device)
        assert task_state is not None
        if personality_profile is None:
            personality_profile = fast.new_full((3,), 1.0 / 3.0)
        else:
            personality_profile = personality_profile.to(device=fast.device,
                                                         dtype=fast.dtype)
        assert personality_profile is not None
        if tuple(task_state.shape) != (self.hidden_size,):
            raise ValueError("task feedback state shape does not match model")
        if tuple(personality_profile.shape) != (3,):
            raise ValueError("personality profile must contain three values")
        if (not bool(torch.isfinite(personality_profile).all())
                or bool((personality_profile < 0).any())
                or abs(float(personality_profile.sum()) - 1.0) > 1e-6):
            raise ValueError("personality profile must be a finite non-negative simplex")
        if not all(bool(torch.isfinite(value).all())
                   for value in (fast, hidden, affect_state, motivation_state, task_state)):
            raise ValueError("decision state must contain only finite values")
        key = torch.nn.functional.one_hot(torch.tensor([key_id], device=fast.device),
                                          self.vocab_size).to(fast.dtype)
        module_logits = torch.stack((
            key @ self.slow_weights,
            key @ (self.plasticity * fast),
            self.recurrent_readout(hidden),
        )).squeeze(1)
        affect_input = torch.zeros_like(affect_state) if "affect" in ablate else affect_state
        motivation_input = (torch.zeros_like(motivation_state)
                            if "motivation" in ablate else motivation_state)
        personality_input = (torch.zeros_like(self.personality)
                             if "personality" in ablate else self.personality)
        profile_input = (torch.zeros_like(personality_profile)
                         if "personality" in ablate else personality_profile)
        feedback_input = (torch.zeros_like(task_state)
                          if "feedback" in ablate else task_state)
        gate_input = torch.cat((hidden.squeeze(0), feedback_input, affect_input,
                                motivation_input, personality_input, profile_input), dim=-1)
        if "coupling" in ablate:
            gate_logits = self.cognitive_module_prior
            motivation_module_bias = torch.zeros_like(gate_logits)
        else:
            gate_logits = self.cognitive_module_gate(gate_input).squeeze(0)
            motivation_module_bias = (
                torch.zeros_like(gate_logits) if "motivation" in ablate
                else self.motivation_module_gate(motivation_input)
            )
            gate_logits = gate_logits + motivation_module_bias
        weights = torch.softmax(gate_logits, dim=-1)
        if "episodic_memory" in ablate:
            keep = weights.new_tensor([1.0, 0.0, 1.0])
            weights = weights * keep
            weights = weights / weights.sum().clamp_min(1e-8)
        combined = (weights.unsqueeze(-1) * module_logits).sum(dim=0)
        trace: DecisionTrace = {
            "module_weights": weights,
            "motivation_module_bias": motivation_module_bias,
            "module_logits": {
                "slow_prior": module_logits[0],
                "episodic_fast_memory": module_logits[1],
                "recurrent_cognition": module_logits[2],
            },
        }
        return torch.log_softmax(combined, dim=-1), trace


def run_episode(model: NeuralPlasticAssociator, episode: AssociationEpisode, *,
                learning: bool = True, reveal_event_type: bool = True,
                task_state: torch.Tensor | None = None,
                personality_profile: torch.Tensor | None = None,
                ablate: set[str] | frozenset[str] = frozenset()
                ) -> tuple[torch.Tensor, EpisodeTrace]:
    fast, hidden = model.begin_episode()
    affect_state = fast.new_zeros((2,))
    motivation_state = fast.new_zeros((3,))
    records: list[dict[str, torch.Tensor]] = []
    observations = [*((key, value, 0) for key, value in episode.pairs),
                    *((key, value, 1) for key, value in episode.distractors)]
    for key_id, value_id, event_type in observations:
        fast, hidden, stats = model.observe(key_id, value_id, fast, hidden,
                                            event_type=event_type, learning=learning,
                                            reveal_event_type=reveal_event_type,
                                            affect_state=affect_state,
                                            motivation_state=motivation_state,
                                            ablate=ablate)
        affect_state = stats["affect_state"]
        motivation_state = stats["motivation_state"]
        records.append({name: value for name, value in stats.items()
                        if name in ("learning_rate", "magnitude", "gate", "update_norm",
                                    "scope", "update_delta", "learning_progress", "intrinsic_reward",
                                    "affect_state", "motivation_state", "surprise", "uncertainty")})
    logits, decision_trace = model.decide(episode.query_key, fast, hidden,
                                          affect_state, motivation_state,
                                          task_state=task_state,
                                          personality_profile=personality_profile,
                                          ablate=ablate)
    return logits, {"fast_weights": fast, "hidden_state": hidden,
                    "affect_state": affect_state, "motivation_state": motivation_state,
                    "task_state": (model.begin_task(device=fast.device)
                                   if task_state is None else task_state),
                    "module_weights": decision_trace["module_weights"],
                    "event_updates": records,
                    "support_event_updates": []}


def run_feedback_task(
    model: NeuralPlasticAssociator,
    task: FeedbackTask,
    *,
    learning: bool = True,
    ablate: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[torch.Tensor], list[EpisodeTrace]]:
    """Process labeled demonstrations, then query episodes through Core."""
    task_state = model.begin_task()
    personality_profile = torch.tensor(
        task.personality_profile, dtype=model.slow_weights.dtype,
        device=model.slow_weights.device,
    )
    support_traces: list[EpisodeTrace] = []
    for demonstration in task.demonstrations:
        prediction, support_trace = run_episode(
            model, demonstration, learning=learning, reveal_event_type=False,
            task_state=task_state, personality_profile=personality_profile,
            ablate=ablate,
        )
        support_traces.append(support_trace)
        if "feedback" not in ablate:
            task_state = model.observe_feedback(
                task_state, demonstration.query_key, prediction,
                demonstration.query_value,
            )
    predictions: list[torch.Tensor] = []
    traces: list[EpisodeTrace] = []
    for episode in task.evaluation:
        logits, trace = run_episode(
            model, episode, learning=learning, reveal_event_type=False,
            task_state=task_state, personality_profile=personality_profile,
            ablate=ablate,
        )
        trace["support_event_updates"] = [
            support_trace["event_updates"] for support_trace in support_traces]
        predictions.append(logits)
        traces.append(trace)
    return predictions, traces


PARAMETER_GROUP_PREFIXES: dict[str, tuple[str, ...]] = {
    "slow_association": ("slow_weights",),
    "plasticity_scale": ("plasticity",),
    "personality": ("personality",),
    "affect_network": ("affect_cell.",),
    "motivation_network": ("motivation_cell.", "intrinsic_reward_head.",
                          "motivation_module_gate."),
    "cognitive_gate": ("cognitive_module_gate.", "cognitive_module_prior"),
    "recurrent_cognition": ("state_cell.", "recurrent_readout."),
    "update_controller": ("update_controller.",),
    "task_feedback_network": ("feedback_cell.",),
}


def _parameter_group_norms(model: NeuralPlasticAssociator) -> dict[str, float]:
    norms: dict[str, float] = {}
    with torch.no_grad():
        parameters = dict(model.named_parameters())
        for group, prefixes in PARAMETER_GROUP_PREFIXES.items():
            members = [parameter.detach().square().sum() for name, parameter in parameters.items()
                       if any(name == prefix or name.startswith(prefix)
                              for prefix in prefixes)]
            norms[group] = float(torch.sqrt(torch.stack(members).sum())) if members else 0.0
    return norms


def meta_train(model: NeuralPlasticAssociator, episodes: Sequence[AssociationEpisode], *,
               epochs: int = 10, learning_rate: float = 1e-2,
               gate_loss_weight: float = 1.0, seed: int = 0,
               reveal_event_type: bool = True,
               plasticity_cost_weight: float = 0.0,
               intrinsic_reward_weight: float = 0.0,
               affect_loss_weight: float = 0.1,
               motivation_loss_weight: float = 0.1,
               weight_history: list[dict[str, float]] | None = None) -> list[float]:
    if not math.isfinite(plasticity_cost_weight) or plasticity_cost_weight < 0:
        raise ValueError("plasticity_cost_weight must be finite and non-negative")
    if not math.isfinite(intrinsic_reward_weight) or intrinsic_reward_weight < 0:
        raise ValueError("intrinsic_reward_weight must be finite and non-negative")
    if not math.isfinite(affect_loss_weight) or affect_loss_weight < 0:
        raise ValueError("affect_loss_weight must be finite and non-negative")
    if not math.isfinite(motivation_loss_weight) or motivation_loss_weight < 0:
        raise ValueError("motivation_loss_weight must be finite and non-negative")
    if (not episodes or epochs < 1 or not math.isfinite(learning_rate)
            or learning_rate <= 0 or not math.isfinite(gate_loss_weight)
            or gate_loss_weight < 0):
        raise ValueError("episodes, positive epochs/rate, and non-negative finite gate loss are required")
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
            logits, trace = run_episode(model, episode,
                                        reveal_event_type=reveal_event_type)
            target = torch.tensor([episode.query_value], dtype=torch.long,
                                  device=model.slow_weights.device)
            loss = loss_fn(logits.unsqueeze(0), target)
            event_records = trace["event_updates"]
            if affect_loss_weight > 0 and event_records:
                affect_losses = []
                for values in event_records:
                    valence_target = values["learning_progress"].detach().clamp(-1.0, 1.0)
                    arousal_target = values["uncertainty"].detach().clamp(0.0, 1.0)
                    affect_target = torch.stack((valence_target, arousal_target))
                    affect_losses.append(nn.functional.mse_loss(
                        values["affect_state"], affect_target))
                loss = loss + affect_loss_weight * torch.stack(affect_losses).mean()
            if motivation_loss_weight > 0 and event_records:
                motivation_losses = [nn.functional.mse_loss(
                    values["intrinsic_reward"], values["learning_progress"].detach())
                    for values in event_records]
                loss = loss + motivation_loss_weight * torch.stack(motivation_losses).mean()
            # The event type is a training label in this synthetic task. The
            # model learns a gate; inference contains no branch on event type.
            gate_losses = []
            if reveal_event_type and gate_loss_weight > 0:
                for index, values in enumerate(trace["event_updates"]):
                    expected = 0.0 if index >= len(episode.pairs) else 1.0
                    gate_losses.append(nn.functional.binary_cross_entropy(
                        values["gate"].clamp(1e-6, 1 - 1e-6),
                        values["gate"].new_tensor(expected)))
            if gate_losses:
                loss = loss + gate_loss_weight * torch.stack(gate_losses).mean()
            if plasticity_cost_weight > 0:
                update_costs = [values["update_norm"]
                                for values in trace["event_updates"]
                                if "update_norm" in values]
                if update_costs:
                    # Penalize squared Euclidean update energy. Unlike the L2
                    # norm, this preserves a useful gradient scale near zero and
                    # does not make a zero-update solution the default optimum.
                    loss = loss + plasticity_cost_weight * torch.stack(
                        [value.square() for value in update_costs]).mean()
            if intrinsic_reward_weight > 0:
                learning_progress = [values["learning_progress"]
                                     for values in trace["event_updates"]]
                if learning_progress:
                    loss = loss - intrinsic_reward_weight * torch.stack(learning_progress).mean()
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
        if weight_history is not None:
            weight_history.append({"epoch": float(len(history)),
                                   **_parameter_group_norms(model)})
    return history


def meta_train_feedback_tasks(
    model: NeuralPlasticAssociator,
    tasks: Sequence[FeedbackTask],
    *,
    epochs: int = 10,
    learning_rate: float = 1e-2,
    seed: int = 0,
    affect_loss_weight: float = 0.1,
    motivation_loss_weight: float = 0.1,
    weight_history: list[dict[str, float]] | None = None,
    loss_history: list[dict[str, float]] | None = None,
) -> list[float]:
    """Meta-train Core on query outcomes and explicit affect/motivation proxies."""
    if (not tasks or epochs < 1 or not math.isfinite(learning_rate)
            or learning_rate <= 0
            or not math.isfinite(affect_loss_weight) or affect_loss_weight < 0
            or not math.isfinite(motivation_loss_weight) or motivation_loss_weight < 0):
        raise ValueError("tasks, positive epochs/rate, and non-negative finite loss weights are required")
    episode_seeds = [episode.seed for task in tasks
                     for episode in (*task.demonstrations, *task.evaluation)]
    if len(episode_seeds) != len(set(episode_seeds)):
        raise ValueError("feedback meta-training tasks must use disjoint episode seeds")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = random.Random(seed)
    loss_fn = nn.NLLLoss()
    history: list[float] = []
    for epoch in range(epochs):
        order = list(tasks)
        rng.shuffle(order)
        losses: list[float] = []
        query_losses: list[float] = []
        affect_losses_epoch: list[float] = []
        motivation_losses_epoch: list[float] = []
        for task in order:
            optimizer.zero_grad(set_to_none=True)
            predictions, traces = run_feedback_task(model, task)
            targets = torch.tensor(
                [episode.query_value for episode in task.evaluation],
                dtype=torch.long, device=model.slow_weights.device,
            )
            query_loss = loss_fn(torch.stack(predictions), targets)
            event_records = [event for trace in traces
                             for event in trace["event_updates"]]
            affect_proxy_loss = query_loss.new_zeros(())
            motivation_proxy_loss = query_loss.new_zeros(())
            if event_records:
                if affect_loss_weight > 0:
                    affect_terms = []
                    for event in event_records:
                        progress_target = event["learning_progress"].detach().clamp(-1.0, 1.0)
                        uncertainty_target = event["uncertainty"].detach().clamp(0.0, 1.0)
                        proxy_target = torch.stack((progress_target, uncertainty_target))
                        affect_terms.append(nn.functional.mse_loss(
                            event["affect_state"], proxy_target))
                    affect_proxy_loss = torch.stack(affect_terms).mean()
                if motivation_loss_weight > 0:
                    motivation_terms = [nn.functional.mse_loss(
                        event["intrinsic_reward"],
                        event["learning_progress"].detach(),
                    ) for event in event_records]
                    motivation_proxy_loss = torch.stack(motivation_terms).mean()
            loss = (query_loss + affect_loss_weight * affect_proxy_loss
                    + motivation_loss_weight * motivation_proxy_loss)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("non-finite feedback meta-training loss")
            loss.backward()
            if any(parameter.grad is not None
                   and not bool(torch.isfinite(parameter.grad).all())
                   for parameter in model.parameters()):
                raise FloatingPointError("non-finite feedback meta-training gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            before_step = [parameter.detach().clone() for parameter in model.parameters()]
            optimizer.step()
            if not all(bool(torch.isfinite(parameter).all())
                       for parameter in model.parameters()):
                with torch.no_grad():
                    for parameter, previous in zip(model.parameters(), before_step):
                        parameter.copy_(previous)
                raise FloatingPointError("non-finite feedback update; parameters rolled back")
            losses.append(float(loss.detach().cpu()))
            query_losses.append(float(query_loss.detach().cpu()))
            affect_losses_epoch.append(float(affect_proxy_loss.detach().cpu()))
            motivation_losses_epoch.append(float(motivation_proxy_loss.detach().cpu()))
        history.append(sum(losses) / len(losses))
        if weight_history is not None:
            weight_history.append({"epoch": float(epoch + 1),
                                   **_parameter_group_norms(model)})
        if loss_history is not None:
            loss_history.append({
                "epoch": float(epoch + 1),
                "query_nll": sum(query_losses) / len(query_losses),
                "affect_proxy": sum(affect_losses_epoch) / len(affect_losses_epoch),
                "motivation_proxy": sum(motivation_losses_epoch) / len(motivation_losses_epoch),
                "total": history[-1],
            })
    return history


MAX_PLASTICITY_CHECKPOINT_BYTES = 64 * 1024 * 1024


def save_plasticity_checkpoint(path: str | Path, model: NeuralPlasticAssociator, *,
                               metadata: dict[str, object] | None = None) -> str:
    """Write an atomic JSON-only checkpoint; returns its integrity digest."""
    payload = {
        "schema_version": 1,
        "torch_rng_state": torch.random.get_rng_state().tolist(),
        "model": {
            "vocab_size": model.vocab_size,
            "hidden_size": model.hidden_size,
            "max_learning_rate": model.max_learning_rate,
            "modulation_enabled": model.modulation_enabled,
            "state_dict": {name: value.detach().cpu().tolist()
                           for name, value in model.state_dict().items()},
        },
        "metadata": metadata or {},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    envelope = json.dumps({"sha256": digest, "payload": payload}, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(envelope) > MAX_PLASTICITY_CHECKPOINT_BYTES:
        raise ValueError("checkpoint exceeds size limit")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=destination.name + ".",
                                              dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(envelope)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return digest


def load_plasticity_checkpoint(
        path: str | Path, *, device: torch.device | str | None = None,
        restore_rng: bool = True
        ) -> tuple[NeuralPlasticAssociator, dict[str, object]]:
    """Load only bounded, digest-checked JSON tensors; never unpickle data."""
    source = Path(path)
    if source.is_symlink() or source.stat().st_size > MAX_PLASTICITY_CHECKPOINT_BYTES:
        raise ValueError("checkpoint exceeds size limit or is a symbolic link")
    try:
        envelope = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("malformed checkpoint envelope") from error
    if not isinstance(envelope, dict) or not isinstance(envelope.get("payload"), dict):
        raise ValueError("malformed checkpoint envelope")
    payload = envelope["payload"]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != envelope.get("sha256"):
        raise ValueError("checkpoint digest mismatch")
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported checkpoint schema")
    config = payload.get("model")
    if not isinstance(config, dict):
        raise ValueError("malformed checkpoint model section")
    vocab_size, hidden_size = config.get("vocab_size"), config.get("hidden_size")
    max_learning_rate = config.get("max_learning_rate")
    modulation_enabled = config.get("modulation_enabled")
    state_dict_data = config.get("state_dict")
    if (isinstance(vocab_size, bool) or not isinstance(vocab_size, int)
            or not 2 <= vocab_size <= 4096
            or isinstance(hidden_size, bool) or not isinstance(hidden_size, int)
            or not 1 <= hidden_size <= 512
            or isinstance(max_learning_rate, bool)
            or not isinstance(max_learning_rate, (int, float))
            or not math.isfinite(max_learning_rate) or max_learning_rate <= 0
            or not isinstance(modulation_enabled, bool)
            or not isinstance(state_dict_data, dict)):
        raise ValueError("checkpoint model configuration is invalid")
    model = NeuralPlasticAssociator(
        vocab_size=vocab_size, hidden_size=hidden_size,
        max_learning_rate=float(max_learning_rate),
        modulation_enabled=modulation_enabled)
    if device is not None:
        model.to(device)
    expected = model.state_dict()
    if state_dict_data.keys() != expected.keys():
        raise ValueError("checkpoint parameter names do not match model schema")
    restored: dict[str, torch.Tensor] = {}
    try:
        for name, reference in expected.items():
            tensor = torch.tensor(state_dict_data[name], dtype=reference.dtype,
                                  device=reference.device)
            if tuple(tensor.shape) != tuple(reference.shape) or not bool(torch.isfinite(tensor).all()):
                raise ValueError("checkpoint tensor shape or values are invalid")
            restored[name] = tensor
        model.load_state_dict(restored, strict=True)
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError("checkpoint state_dict is malformed") from error
    rng_values = payload.get("torch_rng_state")
    if (not isinstance(rng_values, list)
            or any(isinstance(value, bool) or not isinstance(value, int)
                   or not 0 <= value <= 255 for value in rng_values)):
        raise ValueError("checkpoint RNG state is malformed")
    if restore_rng:
        try:
            torch.random.set_rng_state(torch.tensor(rng_values, dtype=torch.uint8))
        except RuntimeError as error:
            raise ValueError("checkpoint RNG state is invalid") from error
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata must be an object")
    return model, metadata


@dataclass(frozen=True)
class ConditionScore:
    accuracy: float
    correct: int
    total: int
    negative_log_likelihood: float
    by_delay: dict[int, float]


def evaluate(model: NeuralPlasticAssociator, episodes: Sequence[AssociationEpisode], *,
             learning: bool, reveal_event_type: bool = True,
             ablate: set[str] | frozenset[str] = frozenset()) -> ConditionScore:
    if not episodes:
        raise ValueError("test episodes must not be empty")
    correct = 0
    total_nll = 0.0
    totals: dict[int, int] = {}
    delay_correct: dict[int, int] = {}
    was_training = model.training
    model.eval()
    try:
        for episode in episodes:
            with torch.no_grad():
                logits, _ = run_episode(model, episode, learning=learning,
                                        reveal_event_type=reveal_event_type,
                                        ablate=ablate)
            hit = int(int(logits.argmax().item()) == episode.query_value)
            correct += hit
            total_nll -= float(logits[episode.query_value].item())
            delay = len(episode.distractors)
            totals[delay] = totals.get(delay, 0) + 1
            delay_correct[delay] = delay_correct.get(delay, 0) + hit
    finally:
        model.train(was_training)
    return ConditionScore(correct / len(episodes), correct, len(episodes),
                          total_nll / len(episodes),
                          {d: delay_correct[d] / n for d, n in sorted(totals.items())})


def run_experiment(*, seed: int = 2026, train_count: int = 128, test_count: int = 128,
                   vocab_size: int = 8, num_pairs: int = 4, max_delay: int = 6,
                   hidden_size: int = 16, epochs: int = 12,
                   controller_learning_rate: float = 1e-2,
                   plasticity_cost_weight: float = 0.5,
                   intrinsic_reward_weight: float = 0.1) -> dict[str, object]:
    if seed < 0 or min(train_count, test_count) < 1 or max_delay < 0:
        raise ValueError("seed/count/delay parameters are invalid")
    # Reserve disjoint train, in-distribution test, and held-out-context blocks
    # for every model seed so adjacent replications cannot share episode seeds.
    split_stride = train_count + 2 * test_count
    train_start = seed * split_stride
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
    # Label-free controller: final task outcome is the only learning signal.
    # Test both in-distribution delays and a held-out longer-delay context.
    torch.manual_seed(seed)
    unlabeled_model = NeuralPlasticAssociator(vocab_size=vocab_size, hidden_size=hidden_size)
    unlabeled_losses = meta_train(unlabeled_model, train, epochs=epochs,
                                 learning_rate=controller_learning_rate,
                                 gate_loss_weight=0.0, seed=seed + 1,
                                 reveal_event_type=False)
    unlabeled_online = evaluate(unlabeled_model, test, learning=True,
                                reveal_event_type=False)
    heldout_start = test_start + test_count
    heldout = [generate_association_episode(
        seed=heldout_start + i, vocab_size=vocab_size, num_pairs=num_pairs,
        distractor_count=max_delay + 1 + (i % max(1, max_delay + 1)))
        for i in range(test_count)]
    unlabeled_heldout = evaluate(unlabeled_model, heldout, learning=True,
                                 reveal_event_type=False)
    unlabeled_heldout_fixed = evaluate(unlabeled_model, heldout, learning=False,
                                       reveal_event_type=False)
    # Causal post-hoc ablation: hold the learned slow parameters and held-out
    # episodes fixed, and disconnect only the dynamic modulation state.
    unlabeled_model.modulation_enabled = False
    ablated_heldout = evaluate(unlabeled_model, heldout, learning=True,
                               reveal_event_type=False)
    unlabeled_model.modulation_enabled = True
    torch.manual_seed(seed)
    regularized_model = NeuralPlasticAssociator(vocab_size=vocab_size,
                                               hidden_size=hidden_size)
    regularized_losses = meta_train(
        regularized_model, train, epochs=epochs,
        learning_rate=controller_learning_rate, gate_loss_weight=0.0,
        seed=seed + 1, reveal_event_type=False,
        plasticity_cost_weight=plasticity_cost_weight,
        intrinsic_reward_weight=intrinsic_reward_weight)
    regularized_online = evaluate(regularized_model, test, learning=True,
                                 reveal_event_type=False)
    regularized_heldout = evaluate(regularized_model, heldout, learning=True,
                                   reveal_event_type=False)
    regularized_fixed = evaluate(regularized_model, heldout, learning=False,
                                 reveal_event_type=False)
    regularized_model.modulation_enabled = False
    regularized_ablation = evaluate(regularized_model, heldout, learning=True,
                                    reveal_event_type=False)
    regularized_model.modulation_enabled = True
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
        "episode_seed_stride": split_stride,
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
        "label_free_modulation": {
            "event_type_visible_during_meta_training_or_evaluation": False,
            "gate_label_loss_weight": 0.0,
            "meta_loss_start_end": [unlabeled_losses[0], unlabeled_losses[-1]],
            "in_distribution_online": asdict(unlabeled_online),
            "held_out_delay_context_online": asdict(unlabeled_heldout),
            "held_out_delay_context_fixed": asdict(unlabeled_heldout_fixed),
            "modulation_state_ablation": {
                "affect_state_connected_to_controller": False,
                "same_trained_checkpoint_and_held_out_episodes": True,
                "held_out_delay_context_online": asdict(ablated_heldout),
            },
            "update_cost_regularized": {
                "plasticity_cost_weight": plasticity_cost_weight,
                "intrinsic_reward_weight": intrinsic_reward_weight,
                "intrinsic_reward_definition": "per-event reduction in normalized target surprisal after the fast-weight update",
                "meta_loss_start_end": [regularized_losses[0], regularized_losses[-1]],
                "in_distribution_online": asdict(regularized_online),
                "held_out_delay_context_online": asdict(regularized_heldout),
                "held_out_delay_context_fixed": asdict(regularized_fixed),
                "modulation_state_ablation": asdict(regularized_ablation),
            },
            "held_out_delay_range": [max_delay + 1, 2 * max_delay + 1],
            "held_out_seed_range": [heldout_start, heldout_start + test_count - 1],
        },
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


def compare_ablations(model: NeuralPlasticAssociator,
                      episodes: Sequence[AssociationEpisode], *,
                      conditions: dict[str, frozenset[str]],
                      reveal_event_type: bool = False) -> dict[str, dict[str, float | int]]:
    """Paired same-checkpoint contrast, including probability-level effects."""
    if not episodes:
        raise ValueError("ablation comparison requires episodes")
    was_training = model.training
    model.eval()
    contrasts: dict[str, dict[str, float | int]] = {}
    try:
        with torch.no_grad():
            full_logits = [run_episode(model, episode, learning=True,
                                       reveal_event_type=reveal_event_type)[0]
                           for episode in episodes]
            full_predictions = [int(logits.argmax()) for logits in full_logits]
            full_nll = [-float(logits[episode.query_value])
                        for logits, episode in zip(full_logits, episodes)]
            for name, ablation in conditions.items():
                alt_logits = [run_episode(model, episode, learning=True,
                                          reveal_event_type=reveal_event_type,
                                          ablate=ablation)[0]
                              for episode in episodes]
                kl_values, l1_values = [], []
                changed = alt_correct = 0
                alt_nll = []
                for full, alt, episode, full_pred in zip(
                        full_logits, alt_logits, episodes, full_predictions):
                    full_prob, alt_prob = full.exp(), alt.exp()
                    kl_values.append(float((full_prob * (full - alt)).sum()))
                    l1_values.append(float((full_prob - alt_prob).abs().sum()))
                    alt_pred = int(alt.argmax())
                    changed += int(alt_pred != full_pred)
                    alt_correct += int(alt_pred == episode.query_value)
                    alt_nll.append(-float(alt[episode.query_value]))
                contrasts[name] = {
                    "mean_kl_full_to_ablation": sum(kl_values) / len(kl_values),
                    "mean_probability_l1": sum(l1_values) / len(l1_values),
                    "argmax_changed_count": changed,
                    "paired_accuracy_delta_full_minus_ablation": (
                        sum(int(pred == episode.query_value)
                            for pred, episode in zip(full_predictions, episodes))
                        - alt_correct) / len(episodes),
                    "paired_nll_delta_ablation_minus_full": (
                        sum(alt_nll) - sum(full_nll)) / len(episodes),
                }
    finally:
        model.train(was_training)
    return contrasts


def run_task_family_experiment(*, seed: int, train_count: int, test_count: int,
                               vocab_size: int, num_pairs: int,
                               hidden_size: int = 8, epochs: int = 6,
                               learning_rate: float = 1e-2) -> dict[str, object]:
    """Train on ignore-distractor associations; test a held-out write policy."""
    if seed < 0 or min(train_count, test_count, epochs, vocab_size, num_pairs) < 1:
        raise ValueError("seed/count/model parameters are invalid")
    stride = train_count + 2 * test_count
    train_start = seed * stride
    test_start = train_start + train_count
    heldout_start = test_start + test_count
    train = [generate_association_episode(
        seed=train_start + index, vocab_size=vocab_size, num_pairs=num_pairs,
        distractor_count=index % 4) for index in range(train_count)]
    in_family = [generate_association_episode(
        seed=test_start + index, vocab_size=vocab_size, num_pairs=num_pairs,
        distractor_count=index % 4) for index in range(test_count)]
    heldout = [generate_latest_write_episode(
        seed=heldout_start + index, vocab_size=vocab_size, num_pairs=num_pairs,
        distractor_count=1 + index % 4) for index in range(test_count)]
    torch.manual_seed(seed)
    model = NeuralPlasticAssociator(vocab_size=vocab_size, hidden_size=hidden_size)
    initial = {name: parameter.detach().clone()
               for name, parameter in model.named_parameters()}
    weight_history = [{"epoch": 0.0, **_parameter_group_norms(model)}]
    losses = meta_train(model, train, epochs=epochs, learning_rate=learning_rate,
                        gate_loss_weight=0.0, seed=seed + 1,
                        reveal_event_type=False, plasticity_cost_weight=0.5,
                        intrinsic_reward_weight=0.1,
                        weight_history=weight_history)
    in_family_score = evaluate(model, in_family, learning=True,
                               reveal_event_type=False)
    conditions = {
        "full": frozenset(),
        "affect_off": frozenset({"affect"}),
        "motivation_off": frozenset({"motivation"}),
        "personality_off": frozenset({"personality"}),
        "coupling_off": frozenset({"coupling"}),
        "episodic_memory_off": frozenset({"episodic_memory"}),
    }
    in_family_results = {
        name: asdict(evaluate(model, in_family, learning=True,
                              reveal_event_type=False, ablate=ablation))
        for name, ablation in conditions.items()
    }
    in_family_ablation_contrasts = compare_ablations(
        model, in_family, conditions=conditions, reveal_event_type=False)
    heldout_results = {
        name: asdict(evaluate(model, heldout, learning=True,
                              reveal_event_type=False, ablate=ablation))
        for name, ablation in conditions.items()
    }
    ablation_contrasts = compare_ablations(
        model, heldout, conditions=conditions, reveal_event_type=False)
    heldout_results["fixed_weights"] = asdict(evaluate(
        model, heldout, learning=False, reveal_event_type=False))
    changed = {name: not torch.equal(initial[name], parameter.detach())
               for name, parameter in model.named_parameters()}
    evolution: dict[str, dict[str, float | bool]] = {}
    current_parameters = dict(model.named_parameters())
    with torch.no_grad():
        for group, prefixes in PARAMETER_GROUP_PREFIXES.items():
            selected = [name for name in current_parameters
                        if any(name == prefix or name.startswith(prefix)
                               for prefix in prefixes)]
            before_norm = float(torch.sqrt(torch.stack(
                [initial[name].square().sum() for name in selected]).sum()))
            after_norm = float(torch.sqrt(torch.stack(
                [current_parameters[name].square().sum() for name in selected]).sum()))
            delta_norm = float(torch.sqrt(torch.stack([
                (current_parameters[name] - initial[name]).square().sum()
                for name in selected]).sum()))
            evolution[group] = {"before_l2": before_norm, "after_l2": after_norm,
                                "delta_l2": delta_norm,
                                "changed": any(changed[name] for name in selected)}
        probe = heldout[0]
        full_logits, probe_trace = run_episode(model, probe, reveal_event_type=False)
        fast = probe_trace["fast_weights"]
        hidden = probe_trace["hidden_state"]
        affect = probe_trace["affect_state"]
        motivation = probe_trace["motivation_state"]
        no_fast_logits, _ = model.decide(
            probe.query_key, torch.zeros_like(fast), hidden, affect, motivation)
        no_hidden_logits, _ = model.decide(
            probe.query_key, fast, torch.zeros_like(hidden), affect, motivation)
        torch.manual_seed(seed + 701)
        rng_probe_a, _ = model.decide(probe.query_key, fast, hidden, affect, motivation)
        torch.manual_seed(seed + 1701)
        rng_probe_b, _ = model.decide(probe.query_key, fast, hidden, affect, motivation)
        causal_probe = {
            "fast_weight_update_l2": float(torch.linalg.vector_norm(fast)),
            "hidden_state_l2": float(torch.linalg.vector_norm(hidden)),
            "same_model_same_hidden_fast_reset_probability_l1": float(
                (full_logits.exp() - no_fast_logits.exp()).abs().sum()),
            "same_model_same_fast_hidden_reset_probability_l1": float(
                (full_logits.exp() - no_hidden_logits.exp()).abs().sum()),
            "same_weights_states_different_rng_probability_l1": float(
                (rng_probe_a.exp() - rng_probe_b.exp()).abs().sum()),
        }
        probe_event_trace = [{
            "event_index": index,
            "learning_rate": float(event["learning_rate"]),
            "magnitude": float(event["magnitude"]),
            "update_gate": float(event["gate"]),
            "fast_weight_update_l2": float(event.get("update_norm", fast.new_zeros(()))),
            "learning_progress": float(event["learning_progress"]),
            "intrinsic_reward_prediction": float(event["intrinsic_reward"]),
            "affect_latent_valence_arousal": event["affect_state"].cpu().tolist(),
            "motivation_latent": event["motivation_state"].cpu().tolist(),
        } for index, event in enumerate(probe_trace["event_updates"])]
    return {
        "task": "ambiguous_write_policy_shift_diagnostic",
        "heldout_task_family": "latest_write_policy",
        "training_task_family": "ignore_distractor_policy",
        "benchmark_validity": (
            "Invalid as held-out task-family generalization: an identical observable "
            "episode can have contradictory targets across the two policies, and no "
            "task-context marker is available."
        ),
        "event_type_visible": False,
        "event_type_supervision_weight": 0.0,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(model.slow_weights.device),
        "architecture_version": "motivation_module_gate_v2",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": seed,
        "episode_seed_stride": stride,
        "train_seed_range": [train_start, train_start + train_count - 1],
        "in_family_test_seed_range": [test_start, test_start + test_count - 1],
        "heldout_seed_range": [heldout_start, heldout_start + test_count - 1],
        "configuration": {"train_count": train_count, "test_count": test_count,
                           "vocab_size": vocab_size, "num_pairs": num_pairs,
                           "hidden_size": hidden_size, "epochs": epochs,
                           "learning_rate": learning_rate,
                           "plasticity_cost": "0.5 × mean squared L2 fast-weight update energy",
                           "intrinsic_reward_weight": 0.1,
                           "affect_loss_weight": 0.1,
                           "motivation_prediction_loss_weight": 0.1},
        "neural_architecture": {
            "affect_latent": ["valence proxy: normalized per-event learning progress",
                              "arousal proxy: normalized predictive entropy"],
            "motivation_latent": "3-d recurrent state; predicts intrinsic learning progress and modulates learned Core cognitive-module gates",
            "personality_latent": "3 trainable parameters, zero initialized; learned input weights condition affect, motivation, update control, and cognitive gating",
            "cognitive_modules": ["slow association prior", "episodic fast memory", "recurrent cognition"],
            "decision_owner": "NeuralPlasticAssociator Core combines all logits; no LLM or external personality model",
            "online_update": "event-level differentiable fast weights; slow parameters updated by across-episode Adam meta-training",
            "plasticity_timescales": ["within-event controller/fast weights", "within-episode recurrent affect/motivation/hidden state", "across-episode slow weights and learned strategy"],
            "supervision_boundary": "event-type labels and gate loss are disabled; the synthetic query target remains an outcome-supervised task objective, while affect/motivation proxies are derived from internal prediction statistics",
        },
        "meta_loss_by_epoch": losses,
        "weight_norm_history_by_epoch": weight_history,
        "meta_loss_start_end": [losses[0], losses[-1]],
        "in_family_online": asdict(in_family_score),
        "in_family_results": in_family_results,
        "in_family_ablation_contrasts": in_family_ablation_contrasts,
        "heldout_results": heldout_results,
        "ablation_contrasts": ablation_contrasts,
        "probe_event_weight_evolution": probe_event_trace,
        "trained_personality_parameters": model.personality.detach().cpu().tolist(),
        "parameters_changed_during_meta_training": changed,
        "parameter_group_delta_l2": evolution,
        "causal_probe": causal_probe,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "random_chance": 1.0 / vocab_size,
        "oracle_accuracy": 1.0,
        "claim_boundary": (
            "Ambiguous synthetic write-policy shift only; overlapping observations "
            "have contradictory targets, so this is not evidence of held-out task-family "
            "generalization, human-like affect, personality, general reasoning, or consciousness."
        ),
    }


def _heldout_accuracy(run: dict[str, object], condition: str) -> float:
    results = cast(dict[str, object], run["heldout_results"])
    score = cast(dict[str, object], results[condition])
    return float(cast(float, score["accuracy"]))


def _heldout_nll(run: dict[str, object], condition: str) -> float:
    results = cast(dict[str, object], run["heldout_results"])
    score = cast(dict[str, object], results[condition])
    return float(cast(float, score["negative_log_likelihood"]))


def _bootstrap_mean_ci(values: Sequence[float], *, seed: int = 20261129,
                       samples: int = 10_000) -> tuple[float, float]:
    if not values:
        raise ValueError("bootstrap requires at least one paired value")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values)
                   for _ in range(samples))
    return means[int(0.025 * (samples - 1))], means[int(0.975 * (samples - 1))]


def summarize_task_family_runs(runs: Sequence[dict[str, object]], *,
                               seeds: Sequence[int], train_count: int,
                               test_count: int, vocab_size: int,
                               num_pairs: int, hidden_size: int,
                               epochs: int) -> dict[str, object]:
    if not runs or len(runs) != len(seeds):
        raise ValueError("one completed run is required for each seed")
    names = ("full", "affect_off", "motivation_off", "personality_off",
             "coupling_off", "episodic_memory_off", "fixed_weights")
    summary: dict[str, object] = {}
    for name in names:
        values = [_heldout_accuracy(run, name) for run in runs]
        nll_values = [_heldout_nll(run, name) for run in runs]
        mean = sum(values) / len(values)
        variance = (sum((value - mean) ** 2 for value in values) / (len(values) - 1)
                    if len(values) > 1 else 0.0)
        nll_mean = sum(nll_values) / len(nll_values)
        nll_variance = (sum((value - nll_mean) ** 2 for value in nll_values)
                        / (len(nll_values) - 1) if len(nll_values) > 1 else 0.0)
        acc_low, acc_high = _bootstrap_mean_ci(values, seed=20261201 + len(name))
        nll_low, nll_high = _bootstrap_mean_ci(nll_values, seed=20261301 + len(name))
        summary[name] = {
            "mean_accuracy": mean,
            "sample_sd": math.sqrt(variance),
            "accuracy_bootstrap_95_ci": [acc_low, acc_high],
            "mean_negative_log_likelihood": nll_mean,
            "nll_sample_sd": math.sqrt(nll_variance),
            "nll_bootstrap_95_ci": [nll_low, nll_high],
            "seeds_above_random": sum(value > 1.0 / vocab_size for value in values),
        }
    in_family_summary: dict[str, dict[str, float | list[float] | int]] = {}
    in_family_effects: dict[str, dict[str, float | list[float] | int]] = {}
    for name in names[:-1]:
        scores = [cast(dict[str, object], cast(dict[str, object], run[
            "in_family_results"])[name]) for run in runs]
        values = [float(cast(float, score["accuracy"])) for score in scores]
        nll_values = [float(cast(float, score["negative_log_likelihood"]))
                      for score in scores]
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((value - mean) ** 2 for value in values)
                       / (len(values) - 1)) if len(values) > 1 else 0.0
        in_family_summary[name] = {
            "mean_accuracy": mean,
            "sample_sd": sd,
            "accuracy_bootstrap_95_ci": list(_bootstrap_mean_ci(
                values, seed=20261701 + len(name))),
            "mean_negative_log_likelihood": sum(nll_values) / len(nll_values),
            "nll_bootstrap_95_ci": list(_bootstrap_mean_ci(
                nll_values, seed=20261801 + len(name))),
        }
        if name != "full":
            deltas = [float(cast(float, cast(dict[str, object], cast(
                dict[str, object], run["in_family_results"])["full"])["accuracy"]))
                - float(cast(float, cast(dict[str, object], cast(
                    dict[str, object], run["in_family_results"])[name])["accuracy"]))
                for run in runs]
            in_family_effects[name] = {
                "mean_accuracy_delta_full_minus_condition": sum(deltas) / len(deltas),
                "accuracy_bootstrap_95_ci": list(_bootstrap_mean_ci(
                    deltas, seed=20261901 + len(name))),
                "seeds_full_accuracy_better": sum(value > 0 for value in deltas),
                "seeds_condition_accuracy_better": sum(value < 0 for value in deltas),
            }
    summary["in_family"] = in_family_summary
    summary["in_family_paired_accuracy_effects"] = in_family_effects
    paired_deltas: dict[str, dict[str, float | int | list[float]]] = {}
    for name in names:
        if name == "full":
            continue
        deltas = [_heldout_accuracy(run, "full") - _heldout_accuracy(run, name)
                  for run in runs]
        mean_delta = sum(deltas) / len(deltas)
        delta_sd = (math.sqrt(sum((value - mean_delta) ** 2 for value in deltas)
                              / (len(deltas) - 1)) if len(deltas) > 1 else 0.0)
        low, high = _bootstrap_mean_ci(deltas, seed=20261129 + len(name))
        paired_deltas[name] = {
            "mean": mean_delta,
            "sample_sd": delta_sd,
            "bootstrap_95_ci": [low, high],
            "seeds_full_better": sum(value > 0 for value in deltas),
            "seeds_ablation_better": sum(value < 0 for value in deltas),
        }
    summary["paired_ablation_accuracy_delta"] = paired_deltas
    paired_module_effects: dict[str, dict[str, object]] = {}
    for name in names:
        if name == "full":
            continue
        accuracy_delta = [_heldout_accuracy(run, "full")
                          - _heldout_accuracy(run, name) for run in runs]
        nll_delta = [_heldout_nll(run, name) - _heldout_nll(run, "full")
                     for run in runs]
        accuracy_ci = _bootstrap_mean_ci(accuracy_delta, seed=20261401 + len(name))
        nll_ci = _bootstrap_mean_ci(nll_delta, seed=20261501 + len(name))
        effect: dict[str, object] = {
            "mean_accuracy_delta_full_minus_condition": sum(accuracy_delta) / len(runs),
            "accuracy_bootstrap_95_ci": list(accuracy_ci),
            "mean_nll_delta_condition_minus_full": sum(nll_delta) / len(runs),
            "nll_bootstrap_95_ci": list(nll_ci),
            "seeds_full_accuracy_better": sum(value > 0 for value in accuracy_delta),
            "seeds_condition_accuracy_better": sum(value < 0 for value in accuracy_delta),
        }
        if name != "fixed_weights":
            contrasts = [cast(dict[str, object], run["ablation_contrasts"])[name]
                         for run in runs]
            probability_l1 = [float(cast(float, cast(dict[str, object], item)[
                "mean_probability_l1"])) for item in contrasts]
            kl = [float(cast(float, cast(dict[str, object], item)[
                "mean_kl_full_to_ablation"])) for item in contrasts]
            changed = [float(cast(int, cast(dict[str, object], item)[
                "argmax_changed_count"])) for item in contrasts]
            effect.update({
                "mean_probability_l1": sum(probability_l1) / len(runs),
                "probability_l1_bootstrap_95_ci": list(_bootstrap_mean_ci(
                    probability_l1, seed=20261601 + len(name))),
                "mean_kl_full_to_condition": sum(kl) / len(runs),
                "mean_argmax_changed_count": sum(changed) / len(runs),
            })
        paired_module_effects[name] = effect
    summary["paired_module_effects"] = paired_module_effects
    validity = (
        "Invalid as held-out task-family generalization: the train and held-out "
        "policies have overlapping observable episodes with contradictory targets "
        "and no task-context marker. Retain only as a policy-shift diagnostic."
    )
    return {"task": "ambiguous_write_policy_shift_diagnostic",
            "benchmark_validity": validity,
            "seeds": list(seeds), "replicate_count": len(runs),
            "configuration": {"train_count": train_count, "test_count": test_count,
                               "vocab_size": vocab_size, "num_pairs": num_pairs,
                               "hidden_size": hidden_size, "epochs": epochs},
            "per_seed": runs, "summary": summary,
            "claim_boundary": runs[0]["claim_boundary"]}

def run_task_family_suite(*, seeds: Sequence[int], train_count: int = 128,
                          test_count: int = 128, vocab_size: int = 8,
                          num_pairs: int = 4, hidden_size: int = 16,
                          epochs: int = 12) -> dict[str, object]:
    """Replicate the held-out task-family experiment across independent seeds."""
    if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique, non-negative, and non-empty")
    runs = [run_task_family_experiment(
        seed=seed, train_count=train_count, test_count=test_count,
        vocab_size=vocab_size, num_pairs=num_pairs,
        hidden_size=hidden_size, epochs=epochs) for seed in seeds]
    return summarize_task_family_runs(
        runs, seeds=seeds, train_count=train_count, test_count=test_count,
        vocab_size=vocab_size, num_pairs=num_pairs, hidden_size=hidden_size,
        epochs=epochs)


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
    parser.add_argument("--plasticity-cost-weight", type=float, default=0.5)
    parser.add_argument("--intrinsic-reward-weight", type=float, default=0.1)
    parser.add_argument("--task-family-suite", action="store_true",
                        help="run the held-out latest-write family ablation suite")
    parser.add_argument("--seeds", type=str, default=None,
                        help="comma-separated model seeds; task-family default is 20 seeds")
    args = parser.parse_args()
    if args.task_family_suite:
        seeds = ([int(value.strip()) for value in args.seeds.split(",")]
                 if args.seeds else list(range(args.seed, args.seed + 20)))
        report = run_task_family_suite(
            seeds=seeds, train_count=args.train_count, test_count=args.test_count,
            vocab_size=args.vocab_size, num_pairs=args.num_pairs,
            hidden_size=args.hidden_size, epochs=args.epochs)
    else:
        report = run_experiment(seed=args.seed, train_count=args.train_count,
                                test_count=args.test_count, vocab_size=args.vocab_size,
                                num_pairs=args.num_pairs, max_delay=args.max_delay,
                                hidden_size=args.hidden_size, epochs=args.epochs,
                                plasticity_cost_weight=args.plasticity_cost_weight,
                                intrinsic_reward_weight=args.intrinsic_reward_weight)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
