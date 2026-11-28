#!/usr/bin/env python3
"""Recompute exact M3 checkpoints and verify the frozen result artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch

from lyacore.neural.feedback_transfer import run_feedback_transfer_experiment
from lyacore.neural.replay_provenance import (
    compare_checkpoint_hashes,
    validate_shared_source_hashes,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original_bytes = args.original.read_bytes()
    original = json.loads(original_bytes)
    if original.get("status", "").find("complete") < 0:
        raise ValueError("source artifact is not a completed confirmation")
    if original.get("summary", {}).get("overall_gate_passed") is not False:
        raise ValueError("this provenance replay expects the recorded open-gate artifact")

    root = Path(__file__).resolve().parents[1]
    source_files = [root / "src/lyacore/neural/plasticity.py",
                    root / "src/lyacore/neural/feedback_transfer.py",
                    Path(__file__).resolve()]
    replay_source_sha256 = {
        str(path.relative_to(root)): sha256(path) for path in source_files
    }
    validate_shared_source_hashes(
        original.get("source_sha256", {}),
        replay_source_sha256,
        required=(
            "src/lyacore/neural/plasticity.py",
            "src/lyacore/neural/feedback_transfer.py",
        ),
    )

    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("provenance replay is frozen to CPU")

    config = dict(original["protocol"]["config"])
    seeds = list(original["protocol"]["seeds"])
    replay_runs = []
    for index, seed in enumerate(seeds, 1):
        run = run_feedback_transfer_experiment(seed=int(seed), **config)
        reference = original["runs"][index - 1]
        for key in ("training_episode_seeds", "evaluation_episode_seeds",
                    "dataset_manifest", "conditions", "paired_deltas_full_minus_each_condition"):
            if run[key] != reference[key]:
                raise AssertionError(f"replay mismatch for seed {seed}, field {key}")
        checkpoint_verification = compare_checkpoint_hashes(reference, run)
        replay_runs.append({
            "seed": int(seed),
            "training_checkpoint_initial_sha256": run["initial_state_dict_sha256"],
            "training_checkpoint_sha256": run["trained_state_dict_sha256"],
            "trained_state_dict": run["trained_state_dict"],
            "checkpoint_hash_verification": checkpoint_verification,
            "parameter_group_evolution": run["parameter_group_weight_evolution"],
            "parameter_group_norm_history": run["parameter_group_norm_history"],
            "feedback_parameter_delta_l2": run["feedback_parameter_delta_l2"],
            "verified_same_dataset_predictions_and_paired_deltas": True,
        })
        print(json.dumps({"replayed_seed": seed, "count": index,
                          "expected": len(seeds)}), flush=True)

    output = {
        "schema_version": 1,
        "purpose": "post-confirmation deterministic checkpoint-provenance replay; not a new evaluation",
        "original_artifact": str(args.original),
        "original_artifact_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "original_confirmation_source_sha256": original["source_sha256"],
        "replay_source_sha256": replay_source_sha256,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "device": "cpu", "torch_threads": torch.get_num_threads()},
        "configuration": original["protocol"],
        "replayed_seed_count": len(replay_runs),
        "all_replayed_predictions_and_manifests_match": True,
        "checkpoint_identity_note": (
            "Checkpoint hashes are compared only when present in the original run record; "
            "legacy confirmation artifacts without hashes are reported as unverifiable."
        ),
        "runs": replay_runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output),
                      "replayed_seed_count": len(replay_runs),
                      "all_replayed_predictions_and_manifests_match": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
