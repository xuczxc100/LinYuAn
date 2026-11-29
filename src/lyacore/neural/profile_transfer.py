"""Synthetic profile-conditioned rule aggregation tasks for M3."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence
from typing import Any

import torch

from lyacore.neural.plasticity import AssociationEpisode, FeedbackTask, run_episode


def _validate_profile(profile: Sequence[float]) -> tuple[float, float, float]:
    values = tuple(float(value) for value in profile)
    if (len(values) != 3 or not all(math.isfinite(value) and value >= 0
                                    for value in values)
            or abs(sum(values) - 1.0) > 1e-6):
        raise ValueError("profile must be a finite non-negative 3-value simplex")
    return values  # type: ignore[return-value]


def expert_rule_outputs(
    pairs: Sequence[tuple[int, int]],
    distractors: Sequence[tuple[int, int]],
    query_key: int,
) -> tuple[int, int, int]:
    """Return first-write, latest-write, and max-value expert candidates."""
    writes = [value for key, value in (*pairs, *distractors) if key == query_key]
    if not writes:
        raise ValueError("query key must have at least one visible write")
    return writes[0], writes[-1], max(writes)


def profile_weighted_target(
    pairs: Sequence[tuple[int, int]],
    distractors: Sequence[tuple[int, int]],
    query_key: int,
    profile: Sequence[float],
) -> int:
    """Weighted vote over visible expert candidates; ties choose the lowest id."""
    weights = _validate_profile(profile)
    outputs = expert_rule_outputs(pairs, distractors, query_key)
    votes: dict[int, float] = {}
    for weight, candidate in zip(weights, outputs):
        votes[candidate] = votes.get(candidate, 0.0) + weight
    return min(votes, key=lambda candidate: (-votes[candidate], candidate))


def _stream(seed: int, vocab_size: int, num_pairs: int
            ) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], int]:
    rng = random.Random(seed)
    keys = rng.sample(range(vocab_size), num_pairs)
    values = rng.sample(range(vocab_size), num_pairs)
    pairs = list(zip(keys, values))
    query_key, initial = pairs[rng.randrange(num_pairs)]
    alternatives = [value for value in range(vocab_size) if value != initial]
    first_replacement, second_replacement = rng.sample(alternatives, 2)
    distractors = [(query_key, first_replacement),
                   (query_key, second_replacement)]
    rng.shuffle(pairs)
    return tuple(pairs), tuple(distractors), query_key


def generate_profile_feedback_task(
    *,
    seed_start: int,
    profile: Sequence[float],
    validation_profiles: Sequence[Sequence[float]],
    vocab_size: int,
    num_pairs: int,
    demonstration_count: int,
    evaluation_count: int,
    used_signatures: set[tuple[Any, ...]],
    attempt_stride: int = 128,
) -> FeedbackTask:
    """Generate profile-conditioned examples with paired observable streams.

    For a fixed seed_start and validation profile set, calling this function
    with different profiles yields the same selected event streams; only the
    supervised query targets and profile context differ.
    """
    selected_profile = _validate_profile(profile)
    validation = tuple(_validate_profile(item) for item in validation_profiles)
    if not validation or selected_profile not in validation:
        raise ValueError("validation_profiles must include the selected profile")
    if vocab_size < 4 or not 1 <= num_pairs <= vocab_size:
        raise ValueError("vocab_size must be >= 4 and num_pairs in [1, vocab_size]")
    if min(demonstration_count, evaluation_count, attempt_stride) < 1:
        raise ValueError("episode counts and attempt_stride must be positive")

    accepted: list[AssociationEpisode] = []
    total = demonstration_count + evaluation_count
    for slot in range(total):
        for attempt in range(attempt_stride):
            episode_seed = seed_start + slot * attempt_stride + attempt
            pairs, distractors, query_key = _stream(
                episode_seed, vocab_size, num_pairs)
            experts = expert_rule_outputs(pairs, distractors, query_key)
            if len(set(experts)) < 2:
                continue
            targets = {profile_weighted_target(
                pairs, distractors, query_key, candidate_profile)
                for candidate_profile in validation}
            if len(targets) < 2:
                continue
            signature = (pairs, distractors, query_key, selected_profile)
            if signature in used_signatures:
                continue
            used_signatures.add(signature)
            accepted.append(AssociationEpisode(
                pairs=pairs,
                distractors=distractors,
                query_key=query_key,
                query_value=profile_weighted_target(
                    pairs, distractors, query_key, selected_profile),
                seed=episode_seed,
            ))
            break
        else:
            raise RuntimeError(
                "could not generate a profile-identifiable unique episode "
                f"for slot {slot} after {attempt_stride} attempts")
    return FeedbackTask(
        demonstrations=tuple(accepted[:demonstration_count]),
        evaluation=tuple(accepted[demonstration_count:]),
        personality_profile=selected_profile,
    )


def run_profile_transfer_seed(
    *, seed: int, train_task_count: int = 40, demonstration_count: int = 4,
    train_query_count: int = 4, evaluation_count: int = 128, epochs: int = 10,
    learning_rate: float = 1e-2, vocab_size: int = 8, num_pairs: int = 4,
    hidden_size: int = 16,
) -> dict[str, Any]:
    """Run one preregistered paired profile-transfer replication."""
    from dataclasses import replace

    from lyacore.neural.feedback_transfer import (
        _score, _serialize_state_dict, _state_dict_sha256,
        parameter_group_evolution,
    )
    from lyacore.neural.plasticity import (
        NeuralPlasticAssociator, _parameter_group_norms,
        meta_train_feedback_tasks, run_feedback_task,
    )

    training_profiles = (
        (0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8),
        (0.6, 0.3, 0.1), (0.3, 0.1, 0.6), (0.1, 0.6, 0.3),
    )
    heldout_profiles = (
        (0.45, 0.45, 0.10), (0.10, 0.45, 0.45), (0.45, 0.10, 0.45),
    )
    if seed < 0 or train_task_count < len(training_profiles):
        raise ValueError("seed must cover non-negative and all training profiles")
    if min(demonstration_count, train_query_count, evaluation_count, epochs,
           vocab_size, num_pairs, hidden_size) < 1:
        raise ValueError("all run dimensions must be positive")
    base = seed * 1_000_000 + 600_000
    used: set[tuple[Any, ...]] = set()
    training_tasks: list[FeedbackTask] = []
    for task_index in range(train_task_count):
        profile = training_profiles[task_index % len(training_profiles)]
        training_tasks.append(generate_profile_feedback_task(
            seed_start=base + task_index * 10_000,
            profile=profile, validation_profiles=training_profiles,
            vocab_size=vocab_size, num_pairs=num_pairs,
            demonstration_count=demonstration_count,
            evaluation_count=train_query_count, used_signatures=used,
        ))
    evaluation_tasks = [generate_profile_feedback_task(
        seed_start=base + 500_000, profile=profile,
        validation_profiles=heldout_profiles, vocab_size=vocab_size,
        num_pairs=num_pairs, demonstration_count=demonstration_count,
        evaluation_count=evaluation_count, used_signatures=used,
    ) for profile in heldout_profiles]

    reference = [(episode.seed, episode.pairs, episode.distractors, episode.query_key)
                 for episode in (*evaluation_tasks[0].demonstrations,
                                 *evaluation_tasks[0].evaluation)]
    for task in evaluation_tasks[1:]:
        paired = [(episode.seed, episode.pairs, episode.distractors, episode.query_key)
                  for episode in (*task.demonstrations, *task.evaluation)]
        if paired != reference:
            raise AssertionError("held-out profiles must use identical paired streams")
    train_seeds = sorted({episode.seed for task in training_tasks
                          for episode in (*task.demonstrations, *task.evaluation)})
    heldout_seeds = sorted({episode.seed for episode in
                            (*evaluation_tasks[0].demonstrations,
                             *evaluation_tasks[0].evaluation)})
    if set(train_seeds) & set(heldout_seeds):
        raise AssertionError("training and held-out episode seeds overlap")

    torch.manual_seed(seed)
    model = NeuralPlasticAssociator(vocab_size=vocab_size, hidden_size=hidden_size)
    initial_parameters = {name: value.detach().clone()
                          for name, value in model.named_parameters()}
    initial_state = _serialize_state_dict(model)
    initial_hash = _state_dict_sha256(model)
    norm_history: list[dict[str, float]] = [
        {"epoch": 0.0, **_parameter_group_norms(model)}]
    loss_components: list[dict[str, float]] = []
    losses = meta_train_feedback_tasks(
        model, training_tasks, epochs=epochs, learning_rate=learning_rate,
        seed=seed + 1, weight_history=norm_history,
        loss_history=loss_components,
    )
    trained_state = _serialize_state_dict(model)
    trained_hash = _state_dict_sha256(model)

    factors = ("affect", "motivation", "personality")
    ablations: dict[str, frozenset[str]] = {}
    for mask in range(8):
        off = frozenset(factors[index] for index in range(3) if mask & (1 << index))
        label = "_and_".join(sorted(off)) + "_off" if off else "full"
        ablations[label] = off

    profile_rows: list[dict[str, Any]] = []
    profile_probabilities: list[list[list[float]]] = []
    permuted_profile_probabilities: list[list[list[float]]] = []
    profile_module_weights: list[list[list[float]]] = []
    permuted_profile_module_weights: list[list[list[float]]] = []
    event_updates: list[list[list[list[float]]]] = []
    event_update_evidence_by_profile: list[list[list[dict[str, Any]]]] = []
    for task in evaluation_tasks:
        metric_rows: dict[str, Any] = {}
        traces_by_condition: dict[str, list[Any]] = {}
        predictions_by_condition: dict[str, list[torch.Tensor]] = {}
        for label, disabled in ablations.items():
            predictions, traces = run_feedback_task(model, task, ablate=disabled)
            predictions_by_condition[label] = predictions
            traces_by_condition[label] = traces
            metric_rows[label] = _score(predictions, task.evaluation)
        blind_task = replace(task, personality_profile=(1 / 3, 1 / 3, 1 / 3))
        blind_predictions, blind_traces = run_feedback_task(model, blind_task)
        rotated = (task.personality_profile[1], task.personality_profile[2],
                   task.personality_profile[0])
        permuted_task = replace(task, personality_profile=rotated)
        permuted_predictions, permuted_traces = run_feedback_task(model, permuted_task)
        fixed_predictions, fixed_traces = run_feedback_task(model, task, learning=False)
        metric_rows["profile_blind"] = _score(blind_predictions, task.evaluation)
        metric_rows["profile_permuted"] = _score(permuted_predictions, task.evaluation)
        metric_rows["fixed_event_weights"] = _score(fixed_predictions, task.evaluation)

        def weights(traces: list[Any]) -> list[list[float]]:
            return [trace["module_weights"].detach().cpu().tolist() for trace in traces]

        def serialize_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [{
                "update_delta": event["update_delta"].detach().cpu().tolist(),
                "update_norm": float(event["update_delta"].detach().norm()),
                "scope": (event["scope"].detach().cpu().tolist()
                          if isinstance(event["scope"], torch.Tensor)
                          else event["scope"]),
            } for event in events]

        full_weights = weights(traces_by_condition["full"])
        profile_rows.append({
            "profile": list(task.personality_profile),
            "conditions": metric_rows,
            "full_module_weights": full_weights,
            "profile_blind_module_weights": weights(blind_traces),
            "profile_permuted_module_weights": weights(permuted_traces),
            "profile_permuted_probabilities": [
                prediction.detach().exp().cpu().tolist()
                for prediction in permuted_predictions],
            "fixed_event_weights_module_weights": weights(fixed_traces),
            "support_fast_weight_updates": [
                [event["update_delta"].detach().cpu().tolist() for event in support_events]
                for support_events in traces_by_condition["full"][0]["support_event_updates"]],
            "support_event_evidence": [
                serialize_events(support_events)
                for support_events in traces_by_condition["full"][0]["support_event_updates"]],
        })
        profile_probabilities.append([
            prediction.detach().exp().cpu().tolist()
            for prediction in predictions_by_condition["full"]])
        permuted_profile_probabilities.append(profile_rows[-1]["profile_permuted_probabilities"])
        profile_module_weights.append(full_weights)
        permuted_profile_module_weights.append(weights(permuted_traces))
        event_updates.append([
            [event["update_delta"].detach().cpu().tolist()
             for event in trace["event_updates"]]
            for trace in traces_by_condition["full"]])
        event_update_evidence_by_profile.append([
            serialize_events(trace["event_updates"])
            for trace in traces_by_condition["full"]])

    # Causal profile intervention: create one shared feedback state from a
    # canonical support stream, then vary only the profile tensor at query time.
    # Profile-specific labels are used only for scoring after inference.
    shared_support = evaluation_tasks[0].demonstrations
    support_task = FeedbackTask(
        demonstrations=shared_support,
        evaluation=(evaluation_tasks[0].evaluation[0],),
        personality_profile=heldout_profiles[0],
    )
    _, shared_support_traces = run_feedback_task(model, support_task)
    shared_task_state = shared_support_traces[0]["task_state"].detach().clone()
    shared_support_seeds = [episode.seed for episode in shared_support]
    shared_feedback_targets = [episode.query_value for episode in shared_support]
    intervention_rows: list[dict[str, Any]] = []
    for query_index in range(evaluation_count):
        profile_rows_for_query = []
        for profile_index, profile in enumerate(heldout_profiles):
            episode = evaluation_tasks[profile_index].evaluation[query_index]
            profile_tensor = torch.tensor(profile, dtype=model.slow_weights.dtype,
                                          device=model.slow_weights.device)
            rotated_profile = (profile[1], profile[2], profile[0])
            rotated_tensor = torch.tensor(rotated_profile, dtype=model.slow_weights.dtype,
                                          device=model.slow_weights.device)
            logits, trace = run_episode(
                model, episode, task_state=shared_task_state,
                personality_profile=profile_tensor,
            )
            permuted_logits, permuted_trace = run_episode(
                model, episode, task_state=shared_task_state,
                personality_profile=rotated_tensor,
            )
            probabilities = logits.detach().exp()
            permuted_probabilities = permuted_logits.detach().exp()
            module_weights = trace["module_weights"].detach()
            permuted_weights = permuted_trace["module_weights"].detach()
            stream_payload = json.dumps(
                {"pairs": episode.pairs, "distractors": episode.distractors,
                 "query_key": episode.query_key},
                sort_keys=True, separators=(",", ":"),
            ).encode()
            profile_rows_for_query.append({
                "profile": list(profile),
                "permuted_profile": list(rotated_profile),
                "target_scored_after_inference": episode.query_value,
                "correct_prediction": int(logits.argmax()),
                "permuted_prediction": int(permuted_logits.argmax()),
                "correct_probability": probabilities.cpu().tolist(),
                "permuted_probability": permuted_probabilities.cpu().tolist(),
                "correct_module_weights": module_weights.cpu().tolist(),
                "permuted_module_weights": permuted_weights.cpu().tolist(),
                "probability_tv_vs_permuted": float(
                    (probabilities - permuted_probabilities).abs().sum() / 2),
                "module_weight_tv_vs_permuted": float(
                    (module_weights - permuted_weights).abs().sum() / 2),
                "observable_stream": hashlib.sha256(stream_payload).hexdigest(),
                "support_feedback_targets": list(shared_feedback_targets),
            })
        intervention_rows.append({
            "query_seed": evaluation_tasks[0].evaluation[query_index].seed,
            "profiles": profile_rows_for_query,
        })
    profile_intervention = {
        "checkpoint_sha256": trained_hash,
        "support_profile": list(heldout_profiles[0]),
        "support_seeds": shared_support_seeds,
        "support_feedback_targets": shared_feedback_targets,
        "shared_task_state": shared_task_state.cpu().tolist(),
        "rows": intervention_rows,
        "target_boundary": "Targets are read only for scoring after each query inference.",
    }

    paired_effects = []
    for index in range(evaluation_count):
        probability_vectors = [torch.tensor(row[index]) for row in profile_probabilities]
        permuted_probabilities = [torch.tensor(row[index])
                                  for row in permuted_profile_probabilities]
        module_vectors = [torch.tensor(row[index]) for row in profile_module_weights]
        permuted_module_vectors = [torch.tensor(row[index])
                                   for row in permuted_profile_module_weights]
        paired_effects.append({
            "episode_index": index,
            "probability_tv_vs_profile_0": [
                float((probability_vectors[i] - probability_vectors[0]).abs().sum() / 2)
                for i in range(1, len(heldout_profiles))],
            "module_weight_tv_vs_profile_0": [
                float((module_vectors[i] - module_vectors[0]).abs().sum() / 2)
                for i in range(1, len(heldout_profiles))],
            "permuted_probability_tv_vs_profile_0": [
                float((permuted_probabilities[i] - permuted_probabilities[0]).abs().sum() / 2)
                for i in range(1, len(heldout_profiles))],
            "permuted_module_weight_tv_vs_profile_0": [
                float((permuted_module_vectors[i] - permuted_module_vectors[0]).abs().sum() / 2)
                for i in range(1, len(heldout_profiles))],
            "interpretation": (
                "Descriptive paired-task contrast only: profile-specific support predictions "
                "and feedback states can differ; excluded from the causal dynamic gate."),
        })

    query = evaluation_tasks[0].evaluation[0]
    alt_history = generate_profile_feedback_task(
        seed_start=base + 550_000, profile=heldout_profiles[0],
        validation_profiles=heldout_profiles, vocab_size=vocab_size,
        num_pairs=num_pairs, demonstration_count=demonstration_count,
        evaluation_count=1, used_signatures=used,
    )
    history_a = replace(evaluation_tasks[0], evaluation=(query,))
    history_b = FeedbackTask(alt_history.demonstrations, (query,), heldout_profiles[0])
    logits_a, traces_a = run_feedback_task(model, history_a)
    logits_b, traces_b = run_feedback_task(model, history_b)
    logits_a_repeat, traces_a_repeat = run_feedback_task(model, history_a)
    probabilities_a, probabilities_b = logits_a[0].detach().exp(), logits_b[0].detach().exp()
    history = {
        "query_seed": query.seed,
        "query_key": query.query_key,
        "target": query.query_value,
        "profile": list(heldout_profiles[0]),
        "history_a_support_seeds": [item.seed for item in history_a.demonstrations],
        "history_b_support_seeds": [item.seed for item in history_b.demonstrations],
        "history_a_support_records": [
            {"seed": item.seed, "pairs": [list(pair) for pair in item.pairs],
             "distractors": [list(pair) for pair in item.distractors],
             "query_key": item.query_key, "target": item.query_value}
            for item in history_a.demonstrations],
        "history_b_support_records": [
            {"seed": item.seed, "pairs": [list(pair) for pair in item.pairs],
             "distractors": [list(pair) for pair in item.distractors],
             "query_key": item.query_key, "target": item.query_value}
            for item in history_b.demonstrations],
        "history_a_task_state": traces_a[0]["task_state"].detach().cpu().tolist(),
        "history_b_task_state": traces_b[0]["task_state"].detach().cpu().tolist(),
        "history_a_fast_weight_updates": [event["update_delta"].detach().cpu().tolist()
                                           for event in traces_a[0]["event_updates"]],
        "history_b_fast_weight_updates": [event["update_delta"].detach().cpu().tolist()
                                           for event in traces_b[0]["event_updates"]],
        "history_a_support_fast_weight_updates": [
            [event["update_delta"].detach().cpu().tolist() for event in support_events]
            for support_events in traces_a[0]["support_event_updates"]],
        "history_b_support_fast_weight_updates": [
            [event["update_delta"].detach().cpu().tolist() for event in support_events]
            for support_events in traces_b[0]["support_event_updates"]],
        "logits_a": logits_a[0].detach().cpu().tolist(),
        "logits_b": logits_b[0].detach().cpu().tolist(),
        "probability_tv": float((probabilities_a - probabilities_b).abs().sum() / 2),
        "argmax_changed": int(logits_a[0].argmax()) != int(logits_b[0].argmax()),
        "identical_history_repeat_exact": (
            torch.equal(logits_a[0], logits_a_repeat[0])
            and torch.equal(traces_a[0]["task_state"], traces_a_repeat[0]["task_state"])
            and torch.equal(traces_a[0]["fast_weights"],
                            traces_a_repeat[0]["fast_weights"])),
    }
    manifest: dict[str, Any] = {
        "training": [
            {"seed": episode.seed, "profile": list(task.personality_profile),
             "split": split, "pairs": [list(pair) for pair in episode.pairs],
             "distractors": [list(pair) for pair in episode.distractors],
             "query_key": episode.query_key, "target": episode.query_value}
            for task in training_tasks
            for split, episodes in (("support", task.demonstrations), ("query", task.evaluation))
            for episode in episodes],
        "heldout": [
            {"seed": episode.seed, "profile": list(task.personality_profile),
             "split": split, "pairs": [list(pair) for pair in episode.pairs],
             "distractors": [list(pair) for pair in episode.distractors],
             "query_key": episode.query_key, "target": episode.query_value}
            for task in evaluation_tasks
            for split, episodes in (("support", task.demonstrations), ("query", task.evaluation))
            for episode in episodes],
    }
    manifest["history_probe"] = {
        "query": {"seed": query.seed, "pairs": [list(pair) for pair in query.pairs],
                  "distractors": [list(pair) for pair in query.distractors],
                  "query_key": query.query_key, "target": query.query_value,
                  "profile": list(heldout_profiles[0])},
        "history_a_support": history["history_a_support_records"],
        "history_b_support": history["history_b_support_records"],
    }
    from collections import Counter

    train_query_targets = [episode.query_value for task in training_tasks
                           for episode in task.evaluation]
    target_counts = Counter(train_query_targets)
    majority_label = min(target_counts, key=lambda value: (-target_counts[value], value))
    majority_logits = torch.full((vocab_size,), -30.0)
    majority_logits[majority_label] = 0.0
    majority_by_profile = [
        _score([torch.log_softmax(majority_logits, dim=-1)
                for _ in task.evaluation], task.evaluation)
        for task in evaluation_tasks
    ]
    majority_accuracy = sum(item["accuracy"] for item in majority_by_profile) / len(majority_by_profile)
    signature_payload = json.dumps(
        [{"pairs": signature[0], "distractors": signature[1],
          "query_key": signature[2], "profile": signature[3]}
         for signature in sorted(used, key=repr)],
        sort_keys=True, separators=(",", ":"),
    ).encode()
    return {
        "schema_version": 1,
        "study": "M3 synthetic profile-conditioned expert aggregation",
        "seed": seed,
        "configuration": {"train_task_count": train_task_count,
                          "demonstration_count": demonstration_count,
                          "train_query_count": train_query_count,
                          "evaluation_count_per_profile": evaluation_count,
                          "epochs": epochs, "learning_rate": learning_rate,
                          "vocab_size": vocab_size, "num_pairs": num_pairs,
                          "hidden_size": hidden_size,
                          "affect_loss_weight": 0.1,
                          "motivation_loss_weight": 0.1},
        "training_profiles": [list(item) for item in training_profiles],
        "heldout_profiles": [list(item) for item in heldout_profiles],
        "training_episode_seeds": train_seeds,
        "heldout_episode_seeds": heldout_seeds,
        "observable_signature_count": len(used),
        "observable_signature_sha256": hashlib.sha256(signature_payload).hexdigest(),
        "dataset_manifest": manifest,
        "initial_state_dict_sha256": initial_hash,
        "initial_state_dict": initial_state,
        "trained_state_dict_sha256": trained_hash,
        "trained_state_dict": trained_state,
        "meta_training_loss_by_epoch": losses,
        "meta_training_loss_components_by_epoch": loss_components,
        "parameter_group_norm_history": norm_history,
        "parameter_group_weight_evolution": parameter_group_evolution(model, initial_parameters),
        "per_profile": profile_rows,
        "paired_profile_effects": paired_effects,
        "profile_intervention": profile_intervention,
        "history_probe": history,
        "decision_probabilities_by_profile": profile_probabilities,
        "profile_permuted_probabilities_by_profile": permuted_profile_probabilities,
        "decision_module_weights_by_profile": profile_module_weights,
        "profile_permuted_module_weights_by_profile": permuted_profile_module_weights,
        "event_fast_weight_updates_by_profile": event_updates,
        "event_update_evidence_by_profile": event_update_evidence_by_profile,
        "uniform_random_accuracy": 1.0 / vocab_size,
        "majority_label": majority_label,
        "majority_profile_target_baseline": {
            "accuracy": majority_accuracy, "per_profile": majority_by_profile},
        "profile_oracle_accuracy": 1.0,
        "profile_permutation": [1, 2, 0],
        "claim_boundary": "Synthetic profile-conditioned task behavior only; not validated human traits or cognition.",
    }


def _bootstrap_interval(values: Sequence[float], *, seed: int,
                        draws: int, confidence: float = 0.95
                        ) -> tuple[float, float]:
    if not values or draws < 1:
        raise ValueError("bootstrap requires values and positive draws")
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values)
                     for _ in range(draws))
    low = (1.0 - confidence) / 2 * (draws - 1)
    high = (1.0 + confidence) / 2 * (draws - 1)

    def quantile(position: float) -> float:
        left = math.floor(position)
        right = math.ceil(position)
        fraction = position - left
        return samples[left] * (1 - fraction) + samples[right] * fraction

    return quantile(low), quantile(high)


def _seed_effect_summary(values: Sequence[float], *, bootstrap_seed: int,
                         draws: int, confidence: float = 0.95,
                         threshold: float = 0.0,
                         minimum_positive: int = 16) -> dict[str, Any]:
    mean = sum(values) / len(values)
    sd = (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5
    lower, upper = _bootstrap_interval(values, seed=bootstrap_seed,
                                       draws=draws, confidence=confidence)
    return {"n_seeds": len(values), "per_seed": list(values), "mean": mean,
            "sample_sd": sd, "bootstrap_ci": [lower, upper],
            "positive_seed_count": sum(value > threshold for value in values),
            "supported": lower > threshold and
                         sum(value > threshold for value in values) >= minimum_positive}


def summarize_profile_transfer_runs(
    runs: Sequence[dict[str, Any]], *, bootstrap_seed: int = 1_909_213,
    draws: int = 10_000,
) -> dict[str, Any]:
    """Apply seed-level, preregistered profile and factorial gates."""
    if len(runs) != 20:
        raise ValueError("confirmation summary requires exactly 20 model seeds")
    seeds = [int(run["seed"]) for run in runs]
    if len(set(seeds)) != 20 or tuple(seeds) != tuple(range(4900, 4920)):
        raise ValueError("profile confirmation requires ordered model seeds 4900-4919")
    if any(len(run["per_profile"]) != 3 for run in runs):
        raise ValueError("every seed must contain all three held-out profiles")

    def mean_profile_accuracy(run: dict[str, Any], condition: str) -> float:
        return sum(profile["conditions"][condition]["accuracy"]
                   for profile in run["per_profile"]) / 3

    full = [mean_profile_accuracy(run, "full") for run in runs]
    chance = [1.0 / int(run["configuration"]["vocab_size"]) for run in runs]
    full_minus_chance = [value - baseline for value, baseline in zip(full, chance)]
    blind = [mean_profile_accuracy(run, "profile_blind") for run in runs]
    blind_effect = [a - b for a, b in zip(full, blind)]

    profiles = {
        "full_accuracy": {"per_seed": full, "mean": sum(full) / 20,
                          "sample_sd": (sum((v - sum(full) / 20) ** 2 for v in full) / 19) ** .5},
        "uniform_chance": {"per_seed": chance, "mean": sum(chance) / 20},
        "full_minus_chance": _seed_effect_summary(
            full_minus_chance, bootstrap_seed=bootstrap_seed, draws=draws),
        "full_minus_profile_blind": _seed_effect_summary(
            blind_effect, bootstrap_seed=bootstrap_seed + 1, draws=draws),
    }
    profiles["full_accuracy_above_chance"] = {
        "passed": profiles["full_minus_chance"]["bootstrap_ci"][0] > 0}
    profiles["profile_blind_benefit"] = {
        **profiles["full_minus_profile_blind"],
        "passed": profiles["full_minus_profile_blind"]["supported"],
    }

    intervention = {}
    intervention_rows = [run["profile_intervention"]["rows"] for run in runs]
    direct_module_tv = [
        sum(profile["module_weight_tv_vs_permuted"]
            for row in rows for profile in row["profiles"])
        / sum(len(row["profiles"]) for row in rows)
        for rows in intervention_rows
    ]
    direct_probability_tv = [
        sum(profile["probability_tv_vs_permuted"]
            for row in rows for profile in row["profiles"])
        / sum(len(row["profiles"]) for row in rows)
        for rows in intervention_rows
    ]
    correct_minus_permuted_accuracy = [
        sum((int(profile["correct_prediction"]
             == profile["target_scored_after_inference"])
             - int(profile["permuted_prediction"]
                   == profile["target_scored_after_inference"]))
            for row in rows for profile in row["profiles"])
        / sum(len(row["profiles"]) for row in rows)
        for rows in intervention_rows
    ]
    intervention = {
        "module_weight_tv_correct_vs_permuted_profile": _seed_effect_summary(
            direct_module_tv, bootstrap_seed=bootstrap_seed + 2, draws=draws,
            minimum_positive=0),
        "decision_probability_tv_correct_vs_permuted_profile": _seed_effect_summary(
            direct_probability_tv, bootstrap_seed=bootstrap_seed + 3, draws=draws,
            minimum_positive=0),
        "accuracy_correct_minus_permuted_profile": _seed_effect_summary(
            correct_minus_permuted_accuracy, bootstrap_seed=bootstrap_seed + 4,
            draws=draws),
    }
    intervention["passed"] = (
        intervention["module_weight_tv_correct_vs_permuted_profile"]["supported"]
        and intervention["decision_probability_tv_correct_vs_permuted_profile"]["supported"]
        and intervention["accuracy_correct_minus_permuted_profile"]["supported"]
    )

    factors = ("affect", "motivation", "personality")
    pairwise: dict[str, Any] = {}
    for index, left in enumerate(factors):
        for right in factors[index + 1:]:
            key = f"{left}_x_{right}"
            values = []
            for run in runs:
                pair_off = f"{left}_and_{right}_off"
                values.append(sum(
                    profile["conditions"]["full"]["accuracy"]
                    - profile["conditions"][f"{left}_off"]["accuracy"]
                    - profile["conditions"][f"{right}_off"]["accuracy"]
                    + profile["conditions"][pair_off]["accuracy"]
                    for profile in run["per_profile"]) / len(run["per_profile"]))
            result = _seed_effect_summary(
                values, bootstrap_seed=bootstrap_seed + 10 + len(pairwise),
                draws=draws, confidence=0.9833333333333333)
            result["passed"] = result["supported"]
            pairwise[key] = result
    three_way_values = []
    for run in runs:
        profile_interactions = []
        for profile in run["per_profile"]:
            row = profile["conditions"]
            pair_off = [row[f"{a}_and_{b}_off"]["accuracy"]
                        for i, a in enumerate(factors) for b in factors[i + 1:]]
            triple = row["affect_and_motivation_and_personality_off"]["accuracy"]
            single = [row[f"{factor}_off"]["accuracy"] for factor in factors]
            profile_interactions.append(row["full"]["accuracy"] - sum(single)
                                        + sum(pair_off) - triple)
        three_way_values.append(sum(profile_interactions) / len(profile_interactions))
    three_way = _seed_effect_summary(
        three_way_values, bootstrap_seed=bootstrap_seed + 20,
        draws=draws, confidence=0.9833333333333333)
    three_way["passed"] = three_way["supported"]

    history_values = [float(run["history_probe"]["probability_tv"]) for run in runs]
    history = _seed_effect_summary(
        history_values, bootstrap_seed=bootstrap_seed + 30, draws=draws)
    identical = all(run["history_probe"]["identical_history_repeat_exact"]
                    for run in runs)
    history["identical_history_control_exact"] = identical
    history["passed"] = history["supported"] and identical

    gates = {
        "full_accuracy_above_chance": profiles["full_accuracy_above_chance"]["passed"],
        "profile_blind_benefit": profiles["profile_blind_benefit"]["passed"],
        "dynamic_personality_weighting": intervention["passed"],
        "factorial_interactions": all(item["passed"] for item in pairwise.values())
                                   and three_way["passed"],
        "same_query_different_history": history["passed"],
    }
    return {
        "seeds": seeds,
        "profiles": profiles,
        "dynamic_personality": intervention,
        "pairwise_factorial_interactions": pairwise,
        "three_way_factorial_interaction": three_way,
        "same_query_different_history": history,
        "gates": gates,
        "overall_pass": all(gates.values()),
        "bootstrap": {"draws": draws, "seed": bootstrap_seed,
                      "independent_unit": "model seed"},
        "claim_boundary": "Synthetic task performance and intervention evidence only.",
    }
