"""Feedback-based online transfer feasibility benchmark for LYACore.

This is an exploratory harness. Its output is not an acceptance result until a
separate confirmatory protocol and decision threshold are frozen.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from typing import Any, Literal, TypedDict

import torch

from lyacore.neural.plasticity import (
    AssociationEpisode,
    FeedbackTask,
    EpisodeTrace,
    NeuralPlasticAssociator,
    PARAMETER_GROUP_PREFIXES,
    _parameter_group_norms,
    meta_train_feedback_tasks,
    run_feedback_task,
)

TaskRule = Literal["first_write", "max_value", "latest_write"]


class TaskScore(TypedDict):
    total: int
    accuracy: float
    nll: float
    predictions: list[int]
    targets: list[int]
    per_episode_correct: list[int]
    per_episode_nll: list[float]


class MeanSummary(TypedDict):
    mean: float
    bootstrap_95_ci: list[float]


def parameter_group_evolution(
    model: NeuralPlasticAssociator,
    before: dict[str, torch.Tensor],
) -> dict[str, dict[str, float]]:
    """Return group norm changes and true Euclidean parameter deltas."""
    after = dict(model.named_parameters())
    evolution: dict[str, dict[str, float]] = {}
    for group, prefixes in PARAMETER_GROUP_PREFIXES.items():
        before_sq = 0.0
        after_sq = 0.0
        delta_sq = 0.0
        for name, initial in before.items():
            if not any(name == prefix or name.startswith(prefix) for prefix in prefixes):
                continue
            current = after[name].detach()
            initial = initial.to(device=current.device, dtype=current.dtype)
            before_sq += float(initial.square().sum())
            after_sq += float(current.square().sum())
            delta_sq += float((current - initial).square().sum())
        before_norm = before_sq ** 0.5
        after_norm = after_sq ** 0.5
        evolution[group] = {
            "before_l2": before_norm,
            "after_l2": after_norm,
            "norm_change_l2": after_norm - before_norm,
            "parameter_delta_l2": delta_sq ** 0.5,
        }
    return evolution


def _state_dict_sha256(model: NeuralPlasticAssociator) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(value.dtype).encode("ascii") + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode())
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _serialize_state_dict(model: NeuralPlasticAssociator) -> dict[str, dict[str, Any]]:
    return {
        name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
               "values": tensor.detach().cpu().contiguous().view(-1).tolist()}
        for name, tensor in sorted(model.state_dict().items())
    }


def generate_rule_episode(*, seed: int, rule: TaskRule, vocab_size: int,
                          num_pairs: int) -> AssociationEpisode:
    if vocab_size < 3 or not 1 <= num_pairs <= vocab_size:
        raise ValueError("vocab_size must be >= 3 and num_pairs in [1, vocab_size]")
    if rule not in ("first_write", "max_value", "latest_write"):
        raise ValueError("unknown task rule")
    rng = random.Random(seed)
    keys = rng.sample(range(vocab_size), num_pairs)
    values = rng.sample(range(vocab_size), num_pairs)
    pairs = list(zip(keys, values))
    query_index = rng.randrange(num_pairs)
    query_key, initial_value = pairs[query_index]
    replacement = rng.choice([value for value in range(vocab_size)
                              if value != initial_value])
    if rule == "first_write":
        distractors = [(query_key, replacement)]
    elif rule == "max_value":
        lower = rng.choice([value for value in range(vocab_size - 1)
                            if value != initial_value])
        distractors = [(query_key, vocab_size - 1), (query_key, lower)]
    else:
        distractors = [(query_key, replacement)]
    rng.shuffle(pairs)
    all_query_writes = [value for key, value in pairs if key == query_key]
    all_query_writes += [value for key, value in distractors if key == query_key]
    if rule == "first_write":
        target = initial_value
    elif rule == "max_value":
        target = max(all_query_writes)
    else:
        target = all_query_writes[-1]
    return AssociationEpisode(tuple(pairs), tuple(distractors), query_key, target, seed)


def generate_rule_feedback_task(*, seed: int, rule: TaskRule, vocab_size: int,
                                num_pairs: int, demonstration_count: int,
                                evaluation_count: int) -> FeedbackTask:
    if demonstration_count < 1 or evaluation_count < 1:
        raise ValueError("demonstration_count and evaluation_count must be positive")
    total = demonstration_count + evaluation_count
    episodes = tuple(
        generate_rule_episode(seed=seed + index, rule=rule,
                              vocab_size=vocab_size, num_pairs=num_pairs)
        for index in range(total)
    )
    return FeedbackTask(episodes[:demonstration_count], episodes[demonstration_count:])


def _observable_signature(episode: AssociationEpisode) -> tuple[Any, ...]:
    return episode.pairs, episode.distractors, episode.query_key


def _episode_record(episode: AssociationEpisode, *, split: str,
                    rule: TaskRule) -> dict[str, Any]:
    return {
        "seed": episode.seed, "split": split, "generator_rule": rule,
        "initial_writes": [list(pair) for pair in episode.pairs],
        "distractor_writes": [list(pair) for pair in episode.distractors],
        "query_key": episode.query_key, "target": episode.query_value,
    }


def generate_disjoint_rule_feedback_task(
    *, seed_start: int, rule: TaskRule, vocab_size: int, num_pairs: int,
    demonstration_count: int, evaluation_count: int,
    used_signatures: set[tuple[Any, ...]], attempt_stride: int = 128,
) -> FeedbackTask:
    """Generate examples without exact observable duplicates across task splits."""
    if attempt_stride < 1:
        raise ValueError("attempt_stride must be positive")
    total = demonstration_count + evaluation_count
    accepted: list[AssociationEpisode] = []
    for index in range(total):
        for attempt in range(attempt_stride):
            episode_seed = seed_start + index * attempt_stride + attempt
            episode = generate_rule_episode(
                seed=episode_seed, rule=rule, vocab_size=vocab_size,
                num_pairs=num_pairs,
            )
            signature = _observable_signature(episode)
            if signature in used_signatures:
                continue
            used_signatures.add(signature)
            accepted.append(episode)
            break
        else:
            raise RuntimeError("could not generate a unique observable episode")
    return FeedbackTask(tuple(accepted[:demonstration_count]),
                        tuple(accepted[demonstration_count:]))


def _score(predictions: list[torch.Tensor], episodes: tuple[AssociationEpisode, ...]
           ) -> TaskScore:
    targets = torch.tensor([episode.query_value for episode in episodes], dtype=torch.long)
    stacked = torch.stack(predictions)
    correct = (stacked.argmax(dim=-1) == targets).to(torch.int64)
    per_episode_nll = -stacked.gather(1, targets.unsqueeze(1)).squeeze(1)
    accuracy = float(correct.float().mean())
    nll = float(per_episode_nll.mean().detach())
    return {"total": len(episodes), "accuracy": accuracy, "nll": nll,
            "predictions": stacked.argmax(dim=-1).tolist(),
            "targets": targets.tolist(),
            "per_episode_correct": correct.tolist(),
            "per_episode_nll": per_episode_nll.detach().tolist()}


def run_feedback_transfer_experiment(*, seed: int, train_task_count: int = 20,
                                     demonstration_count: int = 4,
                                     train_query_count: int = 4,
                                     evaluation_count: int = 64,
                                     vocab_size: int = 8, num_pairs: int = 4,
                                     hidden_size: int = 16, epochs: int = 10,
                                     learning_rate: float = 1e-2) -> dict[str, Any]:
    if train_task_count < 2:
        raise ValueError("train_task_count must be at least two to cover both training rules")
    if evaluation_count < 1:
        raise ValueError("evaluation_count must be positive")
    train_tasks: list[FeedbackTask] = []
    train_rules = ("first_write", "max_value")
    base = seed * 1_000_000 + 10_000
    all_train_seeds: list[int] = []
    used_signatures: set[tuple[Any, ...]] = set()
    for task_index in range(train_task_count):
        first_seed = base + task_index * 10_000
        rule = train_rules[task_index % len(train_rules)]
        task = generate_disjoint_rule_feedback_task(
            seed_start=first_seed, rule=rule, vocab_size=vocab_size,
            num_pairs=num_pairs, demonstration_count=demonstration_count,
            evaluation_count=train_query_count, used_signatures=used_signatures,
        )
        train_tasks.append(task)
        all_train_seeds.extend(ep.seed for ep in (*task.demonstrations, *task.evaluation))

    evaluation_seed = base + 500_000
    evaluation_task = generate_disjoint_rule_feedback_task(
        seed_start=evaluation_seed, rule="latest_write", vocab_size=vocab_size,
        num_pairs=num_pairs, demonstration_count=demonstration_count,
        evaluation_count=evaluation_count, used_signatures=used_signatures,
    )
    evaluation_seeds = [ep.seed for ep in
                        (*evaluation_task.demonstrations, *evaluation_task.evaluation)]
    if set(all_train_seeds).intersection(evaluation_seeds):
        raise AssertionError("training and held-out episode seed ranges overlap")
    if len(used_signatures) != len(all_train_seeds) + len(evaluation_seeds):
        raise AssertionError("observable episode uniqueness invariant was violated")
    dataset_manifest = {
        "training": [
            _episode_record(episode, split=split, rule=train_rules[index % 2])
            for index, task in enumerate(train_tasks)
            for split, episodes in (("demonstration", task.demonstrations),
                                    ("query", task.evaluation))
            for episode in episodes
        ],
        "heldout_support": [
            _episode_record(episode, split="demonstration", rule="latest_write")
            for episode in evaluation_task.demonstrations
        ],
        "heldout_evaluation": [
            _episode_record(episode, split="query", rule="latest_write")
            for episode in evaluation_task.evaluation
        ],
    }
    signatures_payload = json.dumps(
        [{"initial_writes": list(signature[0]),
          "distractor_writes": list(signature[1]), "query_key": signature[2]}
         for signature in sorted(used_signatures, key=repr)],
        sort_keys=True, separators=(",", ":"),
    ).encode()

    torch.manual_seed(seed)
    model = NeuralPlasticAssociator(vocab_size=vocab_size, hidden_size=hidden_size)
    initial_group_norms = _parameter_group_norms(model)
    initial_parameters = {name: parameter.detach().clone()
                          for name, parameter in model.named_parameters()}
    initial_state_dict_sha256 = _state_dict_sha256(model)
    initial_state_dict = _serialize_state_dict(model)
    weight_history: list[dict[str, float]] = []
    loss_history: list[dict[str, float]] = []
    initial_feedback = {name: parameter.detach().clone()
                        for name, parameter in model.named_parameters()
                        if name.startswith("feedback_cell.")}
    losses = meta_train_feedback_tasks(
        model, train_tasks, epochs=epochs, learning_rate=learning_rate,
        seed=seed + 1, weight_history=weight_history, loss_history=loss_history,
    )
    final_group_norms = _parameter_group_norms(model)
    group_evolution = parameter_group_evolution(model, initial_parameters)
    final_parameters = dict(model.named_parameters())
    feedback_delta = sum(
        float((final_parameters[name].detach() - before).norm())
        for name, before in initial_feedback.items()
    )
    ablations = {
        "affect_off": frozenset({"affect"}),
        "motivation_off": frozenset({"motivation"}),
        "personality_off": frozenset({"personality"}),
        "coupling_off": frozenset({"coupling"}),
        "episodic_memory_off": frozenset({"episodic_memory"}),
        "feedback_off": frozenset({"feedback"}),
    }
    predictions_by_condition: dict[str, list[torch.Tensor]] = {}
    traces_by_condition: dict[str, list[EpisodeTrace]] = {}
    for name, ablation in {"full": frozenset(), **ablations}.items():
        predictions, traces = run_feedback_task(
            model, evaluation_task, ablate=ablation,
        )
        predictions_by_condition[name] = predictions
        traces_by_condition[name] = traces
    fixed_predictions, fixed_traces = run_feedback_task(
        model, evaluation_task, learning=False)
    predictions_by_condition["fixed_weights"] = fixed_predictions
    traces_by_condition["fixed_weights"] = fixed_traces
    conditions = {name: _score(predictions, evaluation_task.evaluation)
                  for name, predictions in predictions_by_condition.items()}
    full_result = conditions["full"]
    paired_deltas = {
        name: {
            "accuracy": [full - ablated for full, ablated in zip(
                full_result["per_episode_correct"], result["per_episode_correct"]
            )],
            "nll_improvement": [ablated - full for full, ablated in zip(
                full_result["per_episode_nll"], result["per_episode_nll"]
            )],
        }
        for name, result in conditions.items() if name != "full"
    }
    random_accuracy = 1.0 / vocab_size
    training_targets = [episode.query_value for task in train_tasks
                        for episode in task.evaluation]
    target_counts = Counter(training_targets)
    majority_label = min(target_counts, key=lambda value: (-target_counts[value], value))
    majority_logits = torch.full((vocab_size,), -30.0)
    majority_logits[majority_label] = 0.0
    majority_predictions = [torch.log_softmax(majority_logits, dim=-1)
                            for _ in evaluation_task.evaluation]
    majority_label_baseline = _score(majority_predictions, evaluation_task.evaluation)
    return {
        "schema_version": 1,
        "seed": seed,
        "training_task_families": list(train_rules),
        "heldout_task_family": "latest_write",
        "protocol": "meta-train on first_write/max_value tasks; receive labeled "
                    "support demonstrations; evaluate latest_write queries",
        "epochs": epochs,
        "learning_rate": learning_rate,
        "train_task_count": train_task_count,
        "demonstration_count": demonstration_count,
        "train_query_count": train_query_count,
        "evaluation_count": evaluation_count,
        "vocab_size": vocab_size,
        "num_pairs": num_pairs,
        "hidden_size": hidden_size,
        "training_episode_seeds": sorted(all_train_seeds),
        "evaluation_episode_seeds": sorted(evaluation_seeds),
        "dataset_manifest": dataset_manifest,
        "observable_episode_signature_count": len(used_signatures),
        "observable_episode_signature_sha256": hashlib.sha256(
            signatures_payload).hexdigest(),
        "train_seed_range": [min(all_train_seeds), max(all_train_seeds)],
        "evaluation_seed_range": [min(evaluation_seeds), max(evaluation_seeds)],
        "meta_training_loss_by_epoch": losses,
        "meta_training_loss_components_by_epoch": loss_history,
        "parameter_group_weight_evolution": group_evolution,
        "parameter_group_norm_history": weight_history,
        "feedback_parameter_delta_l1_of_group_norms": feedback_delta,
        "feedback_parameter_delta_l2": group_evolution[
            "task_feedback_network"]["parameter_delta_l2"],
        "initial_state_dict_sha256": initial_state_dict_sha256,
        "initial_state_dict": initial_state_dict,
        "trained_state_dict_sha256": _state_dict_sha256(model),
        "trained_state_dict": _serialize_state_dict(model),
        "conditions": conditions,
        "uniform_random_baseline": {"accuracy": random_accuracy,
                                    "expected_nll": float(torch.log(torch.tensor(
                                        vocab_size, dtype=torch.float32)))},
        "majority_label_baseline": majority_label_baseline,
        "majority_label": majority_label,
        "latest_write_oracle_accuracy": 1.0,
        "paired_deltas_full_minus_each_condition": paired_deltas,
        "state_norms_by_condition": {
            name: [{
                "fast_weights_l2": float(trace["fast_weights"].norm().detach()),
                "hidden_state_l2": float(trace["hidden_state"].norm().detach()),
                "task_state_l2": float(trace["task_state"].norm().detach()),
            } for trace in traces_by_condition[name]]
            for name in traces_by_condition
        },
        "event_fast_weight_updates": {
            name: {
                "support": [
                    [{"update_delta": event["update_delta"].detach().cpu().tolist(),
                      "update_norm": float(event["update_delta"].detach().norm()),
                      "scope": event["scope"].detach().cpu().tolist()}
                     for event in support_events]
                    for support_events in traces_by_condition[name][0]["support_event_updates"]
                ],
                "heldout_queries": [
                    [{"update_delta": event["update_delta"].detach().cpu().tolist(),
                      "update_norm": float(event["update_delta"].detach().norm()),
                      "scope": event["scope"].detach().cpu().tolist()}
                     for event in trace["event_updates"]]
                    for trace in traces_by_condition[name]
                ],
            }
            for name in ("full", "fixed_weights")
        },
        "task_state_after_support_l2": float(
            traces_by_condition["full"][-1]["task_state"].norm().detach()
        ),
        "interpretation": "per-seed observations only; inferential gates are evaluated "
                          "by the frozen cohort aggregator",
    }


def summarize_feedback_transfer_runs(
    runs: list[dict[str, Any]], *, bootstrap_seed: int = 1_909_211,
    draws: int = 10_000,
) -> dict[str, Any]:
    """Summarize seed-level paired evidence against the frozen M3 transfer gates."""
    if draws < 1 or not runs:
        raise ValueError("runs and positive bootstrap draw count are required")
    seeds = [int(run["seed"]) for run in runs]
    if len(seeds) != len(set(seeds)):
        raise ValueError("feedback transfer run seeds must be unique")
    expected_n = 20
    rng = random.Random(bootstrap_seed)

    def mean_ci(values: list[float]) -> MeanSummary:
        estimate = sum(values) / len(values)
        boot_means = sorted(
            sum(values[rng.randrange(len(values))] for _ in values) / len(values)
            for _ in range(draws)
        )
        low_index = int(0.025 * (draws - 1))
        high_index = int(0.975 * (draws - 1))
        return {"mean": estimate, "bootstrap_95_ci": [
            boot_means[low_index], boot_means[high_index]
        ]}

    def paired_gate(label: str, condition: str) -> dict[str, Any]:
        effects = []
        for run in runs:
            paired = run["paired_deltas_full_minus_each_condition"][condition]["accuracy"]
            effects.append(sum(paired) / len(paired))
        summary = mean_ci(effects)
        positive = sum(value > 0 for value in effects)
        nll_effects = [sum(run["paired_deltas_full_minus_each_condition"][condition]
                            ["nll_improvement"])
                       / len(run["paired_deltas_full_minus_each_condition"][condition]
                             ["nll_improvement"])
                       for run in runs]
        nll_summary = mean_ci(nll_effects)
        passed = (len(runs) == expected_n and summary["mean"] > 0
                  and summary["bootstrap_95_ci"][0] > 0
                  and positive >= 16)
        return {"contrast": label, **summary, "positive_seed_count": positive,
                "seed_count": len(runs), "passed": passed,
                "nll_improvement": nll_summary,
                "nll_positive_seed_count": sum(value > 0 for value in nll_effects)}

    full_accuracy = [float(run["conditions"]["full"]["accuracy"]) for run in runs]
    chance = [float(run["uniform_random_baseline"]["accuracy"]) for run in runs]
    above_chance = mean_ci([value - floor for value, floor in zip(full_accuracy, chance)])
    chance_gate = {**above_chance, "seed_count": len(runs),
                   "passed": len(runs) == expected_n
                   and above_chance["bootstrap_95_ci"][0] > 0}
    module_gates = {
        condition: paired_gate(condition, condition)
        for condition in ("affect_off", "motivation_off", "personality_off")
    }
    gates = {
        "above_uniform_chance": chance_gate,
        "feedback_contribution": paired_gate("full-minus-feedback-off", "feedback_off"),
        "online_plasticity": paired_gate("full-minus-fixed-weights", "fixed_weights"),
        "module_benefit": module_gates,
    }
    all_gates = [gates["above_uniform_chance"]["passed"],
                 gates["feedback_contribution"]["passed"],
                 gates["online_plasticity"]["passed"],
                 *(gate["passed"] for gate in module_gates.values())]
    return {
        "seeds": seeds,
        "seed_count": len(runs),
        "expected_confirmatory_seed_count": expected_n,
        "full_accuracy": mean_ci(full_accuracy),
        "full_accuracy_by_seed": full_accuracy,
        "gates": gates,
        "overall_gate_passed": all(all_gates),
        "bootstrap": {"method": "percentile bootstrap over independent model seeds",
                      "draws": draws, "seed": bootstrap_seed},
    }
