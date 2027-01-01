"""Read-only audit of the frozen M3 v3 artifacts. Inference only: no training, no writes.

    PYTHONPATH=src python scripts/audit_m3_v3_validity.py --data <m3_confirmatory_v3 dir>
"""
import argparse
import collections
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from lyacore.neural.plasticity import (AssociationEpisode, FeedbackTask,
                                       NeuralPlasticAssociator, run_feedback_task)
from lyacore.neural.profile_transfer import (expert_rule_outputs,
                                             generate_profile_feedback_task)

TRAINING_PROFILES = ((.8, .1, .1), (.1, .8, .1), (.1, .1, .8),
                     (.6, .3, .1), (.3, .1, .6), (.1, .6, .3))
PROBE_SEED = 7_000_000_000  # outside every v3 seed block


def rate(flags):
    flags = list(flags)
    return {"hits": sum(flags), "n": len(flags), "rate": round(sum(flags) / len(flags), 4)}


def key_writes(episode):
    writes = episode["initial_writes"] + episode["distractor_writes"]
    return [value for key, value in writes if key == episode["query_key"]]


def to_episode(e):
    return AssociationEpisode(tuple(map(tuple, e["initial_writes"])),
                              tuple(map(tuple, e["distractor_writes"])),
                              e["query_key"], e["target"], e["seed"])


def load_model(run):
    torch.set_num_threads(1)
    model = NeuralPlasticAssociator(vocab_size=8, hidden_size=16)
    model.load_state_dict({name: torch.tensor(t["values"], dtype=torch.float32).reshape(t["shape"])
                           for name, t in run["trained_state_dict"].items()})
    return model


def probe_training_profiles(line):
    """Accuracy on new tie-free episodes that use the profiles seen in training."""
    record = json.loads(line)
    model, out, answers = load_model(record["run"]), {}, {}
    for profile in TRAINING_PROFILES:
        task = generate_profile_feedback_task(
            seed_start=PROBE_SEED + record["seed"] * 100_000, profile=profile,
            validation_profiles=TRAINING_PROFILES, vocab_size=8, num_pairs=4,
            demonstration_count=4, evaluation_count=64, used_signatures=set())
        with torch.no_grad():
            predictions, _ = run_feedback_task(model, task)
        answers[profile] = [int(p.argmax()) for p in predictions]
        out[str(profile)] = statistics.mean(a == e.query_value for a, e in
                                            zip(answers[profile], task.evaluation))
    first, maximum = answers[TRAINING_PROFILES[0]], answers[TRAINING_PROFILES[2]]
    return {"seed": record["seed"], "accuracy": out,
            "answers_changed_first_vs_max_profile": sum(a != b for a, b in zip(first, maximum))}


def replay_gate(line):
    """Reload one trained checkpoint and measure its decision-gate weights."""
    record = json.loads(line)
    run = record["run"]
    model = load_model(run)
    manifest = run["dataset_manifest"]
    task = FeedbackTask(tuple(map(to_episode, manifest["heldout_support"])),
                        tuple(map(to_episode, manifest["heldout_evaluation"])))
    with torch.no_grad():
        predictions, traces = run_feedback_task(model, task)
    accuracy = statistics.mean(int(p.argmax()) == e.query_value
                               for p, e in zip(predictions, task.evaluation))
    weights = [t["module_weights"].tolist() for t in traces]
    return {"seed": record["seed"], "replayed_accuracy": accuracy,
            "recorded_accuracy": run["conditions"]["full"]["accuracy"],
            "mean_weight_slow_fast_recurrent":
                [round(statistics.mean(w[i] for w in weights), 4) for i in range(3)]}


def audit_a(path):
    train, last, two_way = collections.defaultdict(list), [], []
    distractors = collections.Counter()
    lines = path.read_text().splitlines()
    for line in lines:
        manifest = json.loads(line)["run"]["dataset_manifest"]
        for e in manifest["training"]:
            train[e["generator_rule"]].append(e["target"] == 7)
            distractors[f'train {e["generator_rule"]}: {len(e["distractor_writes"])}'] += 1
        for e in manifest["heldout_evaluation"]:
            distractors[f'heldout latest_write: {len(e["distractor_writes"])}'] += 1
            writes = key_writes(e)
            last.append(writes[-1] == e["target"])
            two_way.append(len(set(writes)) == 2)
    with ProcessPoolExecutor(5) as pool:
        replay = list(pool.map(replay_gate, lines))
    return {"training_target_is_constant_7": {k: rate(v) for k, v in train.items()},
            "distractor_count_by_rule": distractors,
            "heldout_answered_by_last_write_of_key": rate(last),
            "heldout_has_exactly_two_candidate_values": rate(two_way),
            "replay_matches_recorded_accuracy":
                rate(r["replayed_accuracy"] == r["recorded_accuracy"] for r in replay),
            "gate_by_seed": replay}


def audit_b(path):
    with path.open() as stream, ProcessPoolExecutor(5) as pool:
        probe = list(pool.map(probe_training_profiles, stream))
    matches = collections.defaultdict(collections.Counter)
    tie, maximum, gate = collections.defaultdict(list), collections.defaultdict(list), {}
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            run = record["run"]
            for split in ("training", "heldout"):
                for e in run["dataset_manifest"][split]:
                    experts = expert_rule_outputs(e["pairs"], e["distractors"], e["query_key"])
                    votes = collections.Counter()
                    for weight, value in zip(e["profile"], experts):
                        votes[value] += weight
                    top = max(votes.values())
                    tie[split].append(sum(v >= top - 1e-9 for v in votes.values()) > 1)
                    maximum[split].append(e["target"] == experts[2])
                    if split == "heldout":
                        for name, value in zip(("first", "latest", "max"), experts):
                            matches[str(e["profile"])][name] += value == e["target"]
            weights = [w for p in run["per_profile"] for w in p["full_module_weights"]]
            gate[record["seed"]] = [round(statistics.mean(w[i] for w in weights), 4)
                                    for i in range(3)]
    return {"target_decided_by_tie_break": {k: rate(v) for k, v in tie.items()},
            "probe_mean_accuracy_on_training_profiles":
                {str(p): round(statistics.mean(r["accuracy"][str(p)] for r in probe), 4)
                 for p in TRAINING_PROFILES},
            "probe_seeds_with_no_answer_change_first_vs_max_profile":
                rate(r["answers_changed_first_vs_max_profile"] == 0 for r in probe),
            "heldout_tie_target_matches_expert":
                {k: dict(v) for k, v in matches.items()},
            "target_equals_max_expert": {k: rate(v) for k, v in maximum.items()},
            "gate_mean_weight_slow_fast_recurrent_by_seed": gate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    data = parser.parse_args().data
    print(json.dumps({"A": audit_a(data / "cohort_A_runs.jsonl"),
                      "B": audit_b(data / "cohort_B_runs.jsonl")}, indent=1))
