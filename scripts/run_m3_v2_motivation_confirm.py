from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from lyacore.neural.plasticity import run_task_family_experiment, summarize_task_family_runs

REPO = Path("/mnt/data/code/project/StrawCoding/LinYuAn/.worktrees/t_c96b6bbf")
SEEDS = list(range(2200, 2220))
CONFIG = {
    "train_count": 128,
    "test_count": 128,
    "vocab_size": 8,
    "num_pairs": 4,
    "hidden_size": 16,
    "epochs": 12,
}
PARTIAL = Path.home() / ".hermes/cache/scratch/m3_task_family_2200_2219_v2.jsonl"
FINAL = REPO / "docs/results/m3_task_family_2200_2219_v2.json"


def main() -> None:
    source_path = REPO / "src/lyacore/neural/plasticity.py"
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    base_head = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    torch.set_num_threads(1)
    records: dict[int, dict[str, object]] = {}
    if PARTIAL.exists():
        for line in PARTIAL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if (record.get("source_sha256") != source_sha256
                    or record.get("architecture_version") != "motivation_module_gate_v2"
                    or record.get("configuration", {}).get("train_count") != 128):
                raise RuntimeError("partial results do not match frozen source/configuration")
            records[int(record["seed"])] = record
    for seed in SEEDS:
        if seed in records:
            print(f"resume: seed {seed} already recorded", flush=True)
            continue
        record = run_task_family_experiment(seed=seed, **CONFIG)
        if record.get("source_sha256") != source_sha256:
            raise RuntimeError("executed source digest differs from frozen source digest")
        record["code_revision"] = f"{base_head}-dirty-src{source_sha256}"
        with PARTIAL.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        records[seed] = record
        print(f"completed seed {seed}; {len(records)}/{len(SEEDS)}", flush=True)
    suite = summarize_task_family_runs(
        [records[seed] for seed in SEEDS], seeds=SEEDS, **CONFIG)
    suite["task"] = "v2_in_family_motivation_confirmation_and_ambiguous_policy_shift_diagnostic"
    suite["provenance"] = {
        "base_git_head": base_head,
        "worktree_dirty": True,
        "source_sha256": source_sha256,
        "architecture_version": "motivation_module_gate_v2",
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "seed_range": [SEEDS[0], SEEDS[-1]],
        "replicate_count": len(SEEDS),
        "configuration": CONFIG,
    }
    suite["primary_endpoint"] = {
        "name": "in_family_online_accuracy_full_minus_motivation_off",
        "predeclared_success_gate": {
            "mean_paired_difference_greater_than_zero": True,
            "bootstrap_95_ci_lower_bound_greater_than_zero": True,
            "positive_seed_count_at_least": 16,
            "replicates": 20,
        },
        "claim_boundary": "If passed, supports only this synthetic in-family module contribution; it does not establish unseen-task-family generalization or human affect/personality.",
    }
    FINAL.parent.mkdir(parents=True, exist_ok=True)
    FINAL.write_text(json.dumps(suite, indent=2, sort_keys=True, allow_nan=False) + "\n",
                     encoding="utf-8")
    print(json.dumps({
        "artifact": str(FINAL),
        "replicates": suite["replicate_count"],
        "source_sha256": source_sha256,
        "summary_in_family": suite["summary"]["in_family"],
        "paired_in_family": suite["summary"]["in_family_paired_accuracy_effects"],
        "policy_shift_diagnostic": suite["summary"]["paired_module_effects"],
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
