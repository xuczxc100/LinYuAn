#!/usr/bin/env python3
"""Run the frozen 20-seed M3 feedback-transfer confirmation on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import torch

from lyacore.neural.feedback_transfer import (
    run_feedback_transfer_experiment,
    summarize_feedback_transfer_runs,
)
from lyacore.neural.confirmation_journal import load_completed_runs, protocol_digest

SEEDS = tuple(range(3600, 3620))
CONFIG = {
    "train_task_count": 40,
    "demonstration_count": 4,
    "train_query_count": 4,
    "evaluation_count": 128,
    "epochs": 10,
    "learning_rate": 0.01,
    "vocab_size": 8,
    "num_pairs": 4,
    "hidden_size": 16,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--journal", type=Path,
        default=Path.home() / ".hermes/cache/scratch/m3_feedback_transfer_confirm_3600_3619.jsonl",
    )
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("frozen confirmation requires CPU execution")
    torch.set_num_threads(1)

    root = Path(__file__).resolve().parents[1]
    sources = [root / "src/lyacore/neural/plasticity.py",
               root / "src/lyacore/neural/feedback_transfer.py",
               root / "src/lyacore/neural/confirmation_journal.py",
               Path(__file__).resolve()]
    source_hashes = {str(path.relative_to(root)): sha256(path) for path in sources}
    protocol = {"seeds": SEEDS, "config": CONFIG,
                "bootstrap_seed": 1_909_211, "bootstrap_draws": 10_000}
    protocol_hash = protocol_digest(protocol, source_hashes)

    args.journal.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_runs(args.journal, SEEDS, protocol_hash, source_hashes)

    with args.journal.open("a", encoding="utf-8") as journal:
        for seed in SEEDS:
            if seed in completed:
                continue
            run = run_feedback_transfer_experiment(seed=seed, **CONFIG)
            record = {"seed": seed, "protocol_sha256": protocol_hash,
                      "source_sha256": source_hashes, "run": run}
            journal.write(json.dumps(record, sort_keys=True) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
            completed[seed] = run
            print(json.dumps({
                "completed_seed": seed,
                "completed_count": len(completed),
                "expected_count": len(SEEDS),
                "full_accuracy": run["conditions"]["full"]["accuracy"],
                "feedback_off_accuracy": run["conditions"]["feedback_off"]["accuracy"],
            }), flush=True)

    runs = [completed[seed] for seed in SEEDS]
    summary = summarize_feedback_transfer_runs(
        runs, bootstrap_seed=protocol["bootstrap_seed"],
        draws=protocol["bootstrap_draws"],
    )
    output = {
        "schema_version": 2,
        "study": "M3 feedback-based held-out task-rule transfer",
        "status": "complete; gate verdict computed from frozen thresholds",
        "protocol": protocol,
        "protocol_sha256": protocol_hash,
        "source_sha256": source_hashes,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "cuda_available": torch.cuda.is_available(),
            "torch_threads": torch.get_num_threads(),
        },
        "summary": summary,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({
        "output": str(args.output),
        "protocol_sha256": protocol_hash,
        "source_sha256": source_hashes,
        "summary": summary,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
