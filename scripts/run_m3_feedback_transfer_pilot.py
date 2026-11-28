#!/usr/bin/env python3
"""Run a small exploratory feedback-transfer pilot; never a gate verdict."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lyacore.neural.feedback_transfer import (
    run_feedback_transfer_experiment,
    summarize_feedback_transfer_runs,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[3500, 3501, 3502])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = [run_feedback_transfer_experiment(
        seed=seed, train_task_count=10, demonstration_count=4,
        train_query_count=4, evaluation_count=32, epochs=5,
        vocab_size=8, num_pairs=4, hidden_size=16,
    ) for seed in args.seeds]
    result = {
        "schema_version": 1,
        "purpose": "exploratory feasibility pilot only; not confirmatory",
        "seeds": args.seeds,
        "runs": runs,
        "summary": summarize_feedback_transfer_runs(runs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "runs": len(runs),
        "full_accuracy": [run["conditions"]["full"]["accuracy"] for run in runs],
        "feedback_off_accuracy": [run["conditions"]["feedback_off"]["accuracy"]
                                  for run in runs],
        "paired_accuracy_delta": [sum(run[
            "paired_deltas_full_minus_each_condition"]["feedback_off"]["accuracy"])
                                  / len(run["paired_deltas_full_minus_each_condition"]
                                         ["feedback_off"]["accuracy"])
                                  for run in runs],
        "feedback_parameter_delta": [run["feedback_parameter_delta_l1_of_group_norms"]
                                     for run in runs],
        "summary": result["summary"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
