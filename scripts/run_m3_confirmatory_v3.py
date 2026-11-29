#!/usr/bin/env python3
"""Run the frozen LYACore M3 v3 confirmation cohorts on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from lyacore.neural.confirmation_journal import load_completed_runs, protocol_digest
from lyacore.neural.feedback_transfer import (
    generate_disjoint_rule_feedback_task,
    run_feedback_transfer_experiment,
    summarize_feedback_transfer_runs,
)
from lyacore.neural.profile_transfer import (
    generate_profile_feedback_task,
    run_profile_transfer_seed,
    summarize_profile_transfer_runs,
)

def assert_frozen_status(status: str) -> None:
    """Reject any uncommitted implementation while preserving existing worktrees."""
    modified: list[str] = []
    untracked: list[str] = []
    for line in status.splitlines():
        if len(line) < 4:
            continue
        state, path = line[:2], line[3:]
        if state == "??":
            if path == ".worktrees" or path.startswith(".worktrees/"):
                continue
            untracked.append(path)
        else:
            modified.append(path)
    if modified:
        raise ValueError("modified tracked files prevent frozen run: "
                         + ", ".join(modified))
    if untracked:
        raise ValueError("untracked implementation prevents frozen run: "
                         + ", ".join(untracked))


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def replay_run(cohort_id: str, seed: int, recorded_run: dict[str, Any],
               *, config: dict[str, Any] | None = None) -> str:
    """Regenerate one seed from frozen source/config and reject altered run data."""
    if cohort_id not in COHORTS:
        raise ValueError(f"unknown cohort {cohort_id}")
    torch.set_num_threads(1)
    run_fn = (run_feedback_transfer_experiment if cohort_id == "A"
              else run_profile_transfer_seed)
    replayed = run_fn(seed=seed, **(COHORTS[cohort_id]["config"] if config is None else config))
    recorded_digest = canonical_json_sha256(recorded_run)
    replay_digest = canonical_json_sha256(replayed)
    if replay_digest != recorded_digest:
        raise RuntimeError(
            f"{cohort_id} seed {seed} deterministic replay mismatch: "
            f"recorded={recorded_digest} replayed={replay_digest}")
    return replay_digest


def git_blob_sha256(root: Path, revision: str, relative_path: str) -> str:
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe revision path: {relative_path}")
    payload = subprocess.check_output(
        ["git", "show", f"{revision}:{path.as_posix()}"], cwd=root,
    )
    return hashlib.sha256(payload).hexdigest()


def verify_cohort_artifacts(
    root: Path, cohort_artifacts: tuple[dict[str, Any], dict[str, Any]],
) -> dict[str, Any]:
    """Verify frozen Git blobs and replay every recorded seed before acceptance."""
    expected_by_cohort = {"A": list(range(4800, 4820)), "B": list(range(4900, 4920))}
    errors: list[str] = []
    replayed_seeds: dict[str, list[int]] = {"A": [], "B": []}
    verified_artifacts: dict[str, str] = {}
    try:
        assert_frozen_checkout(root)
        if git(root, "branch", "--show-current") != "main":
            raise ValueError("artifact verification must use frozen main checkout")
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        return {"verified": False, "errors": [f"checkout is not frozen: {exc}"],
                "deterministic_replay": {}}
    for artifact in cohort_artifacts:
        cohort_id = artifact.get("cohort")
        if cohort_id not in expected_by_cohort:
            errors.append("unknown cohort artifact")
            continue
        expected_seeds = expected_by_cohort[cohort_id]
        artifact_errors_before = len(errors)
        try:
            revision = artifact.get("revision")
            head = git(root, "rev-parse", "HEAD")
            if not isinstance(revision, str) or revision != head:
                errors.append(f"{cohort_id}: revision differs from current checkout")
                raise ValueError("recorded revision is not the frozen HEAD")
            protocol = artifact["protocol"]
            sources = artifact["source_sha256"]
            if artifact.get("runtime") != runtime_config():
                errors.append(f"{cohort_id}: verification runtime differs from frozen runtime")
            expected_sources = set(COHORTS[cohort_id]["sources"])
            if set(sources) != expected_sources:
                errors.append(f"{cohort_id}: source path set differs from frozen contract")
            expected_doc_hash = git_blob_sha256(
                root, revision, "docs/protocols/m3_confirmatory_v3.md")
            expected_protocol = {
                "version": "m3-confirmatory-v3",
                "cohort": cohort_id,
                "name": COHORTS[cohort_id]["name"],
                "seeds": expected_seeds,
                "config": COHORTS[cohort_id]["config"],
                "bootstrap_seed": COHORTS[cohort_id]["bootstrap_seed"],
                "bootstrap_draws": COHORTS[cohort_id]["bootstrap_draws"],
                "protocol_document_sha256": expected_doc_hash,
                "source_sha256": sources,
            }
            if protocol != expected_protocol:
                errors.append(f"{cohort_id}: protocol fields differ from frozen contract")
            if protocol.get("source_sha256") != sources:
                errors.append(f"{cohort_id}: protocol/source manifest mismatch")
            if protocol.get("protocol_document_sha256") != expected_doc_hash:
                errors.append(f"{cohort_id}: protocol document hash mismatch")
            if protocol_digest(protocol, sources) != artifact.get("protocol_sha256"):
                errors.append(f"{cohort_id}: protocol digest mismatch")
            for relative, expected_hash in sources.items():
                path = Path(relative)
                if path.is_absolute() or ".." in path.parts:
                    errors.append(f"{cohort_id}: unsafe source path")
                    continue
                committed_hash = git_blob_sha256(root, revision, relative)
                if committed_hash != expected_hash:
                    errors.append(f"{cohort_id}: committed source hash mismatch: {relative}")
                if not (root / path).is_file() or sha256(root / path) != expected_hash:
                    errors.append(f"{cohort_id}: working-tree source hash mismatch: {relative}")

            preflight_path = Path(artifact["preflight"]["path"])
            journal_path = Path(artifact["journal"]["path"])
            for evidence_path in (preflight_path, journal_path):
                if not evidence_path.is_absolute():
                    errors.append(f"{cohort_id}: evidence path must be absolute")
            preflight_doc: dict[str, Any] = {}
            preflight_records: dict[int, dict[str, Any]] = {}
            if not preflight_path.is_file() or sha256(preflight_path) != artifact[
                    "preflight"]["sha256"]:
                errors.append(f"{cohort_id}: preflight file hash mismatch")
            else:
                preflight_doc = json.loads(preflight_path.read_text(encoding="utf-8"))
                if (preflight_doc.get("revision") != artifact.get("revision")
                        or preflight_doc.get("protocol_sha256") != artifact.get("protocol_sha256")
                        or preflight_doc.get("source_sha256") != sources
                        or preflight_doc.get("runtime") != artifact.get("runtime")
                        or preflight_doc.get("preflight", {}).get("seeds") != expected_seeds):
                    errors.append(f"{cohort_id}: preflight metadata/split mismatch")
                if preflight_doc.get("preflight") != preflight_cohort(cohort_id):
                    errors.append(f"{cohort_id}: preflight does not match frozen generator")

            preflight_records: dict[int, dict[str, Any]] = {}
            if isinstance(preflight_doc.get("preflight"), dict):
                preflight_records = {
                    int(item["seed"]): item
                    for item in preflight_doc["preflight"].get("seed_records", [])
                }
                if set(preflight_records) != set(expected_seeds):
                    errors.append(f"{cohort_id}: preflight seed-record set mismatch")

            if not journal_path.is_file() or sha256(journal_path) != artifact[
                    "journal"]["sha256"]:
                errors.append(f"{cohort_id}: journal file hash mismatch")
            else:
                journal_records = [json.loads(line) for line in
                                   journal_path.read_text(encoding="utf-8").splitlines()
                                   if line.strip()]
                if [record.get("seed") for record in journal_records] != expected_seeds:
                    errors.append(f"{cohort_id}: journal seed set/order mismatch")
                if len(journal_records) != 20:
                    errors.append(f"{cohort_id}: journal record count mismatch")
                for record in journal_records:
                    if (record.get("cohort") != cohort_id
                            or record.get("revision") != artifact.get("revision")
                            or record.get("protocol_sha256") != artifact.get("protocol_sha256")
                            or record.get("source_sha256") != sources
                            or record.get("preflight_sha256") != artifact[
                                "preflight"]["sha256"]
                            or record.get("runtime") != artifact.get("runtime")):
                        errors.append(f"{cohort_id}: journal provenance chain mismatch")
                        break
                    seed = int(record["seed"])
                    preflight_record = preflight_records.get(seed)
                    if preflight_record is None:
                        errors.append(f"{cohort_id}: missing preflight record for seed {seed}")
                        break
                    validate_run_preflight_binding(
                        cohort_id, seed, record["run"], preflight_record)
                    validate_run(cohort_id, seed, record["run"])
                    replay_run(cohort_id, seed, record["run"])
                    replayed_seeds[cohort_id].append(seed)
                runs = [record["run"] for record in journal_records]
                summarize = (summarize_feedback_transfer_runs if cohort_id == "A"
                             else summarize_profile_transfer_runs)
                recomputed = summarize(
                    runs, bootstrap_seed=COHORTS[cohort_id]["bootstrap_seed"],
                    draws=COHORTS[cohort_id]["bootstrap_draws"],
                )
                if recomputed != artifact.get("summary"):
                    errors.append(f"{cohort_id}: summary does not recompute from journal")

            summary_path = Path(artifact["artifact_path"])
            if not summary_path.is_file() or sha256(summary_path) != artifact.get(
                    "artifact_sha256"):
                errors.append(f"{cohort_id}: summary file hash mismatch")
            else:
                persisted = json.loads(summary_path.read_text(encoding="utf-8"))
                supplied = {key: value for key, value in artifact.items()
                            if key not in {"artifact_sha256", "artifact_path"}}
                if persisted != supplied:
                    errors.append(f"{cohort_id}: supplied summary differs from file")
        except (KeyError, OSError, TypeError, ValueError, RuntimeError,
                subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            errors.append(f"{cohort_id}: evidence verification failed: {exc}")
        artifact_hash = artifact.get("artifact_sha256")
        if (len(errors) == artifact_errors_before
                and replayed_seeds[cohort_id] == expected_seeds
                and isinstance(artifact_hash, str) and len(artifact_hash) == 64
                and all(char in "0123456789abcdef" for char in artifact_hash)):
            verified_artifacts[cohort_id] = artifact_hash
        elif len(errors) == artifact_errors_before:
            errors.append(f"{cohort_id}: complete verified artifact digest missing")
    if set(verified_artifacts) != {"A", "B"}:
        errors.append("artifact verification did not verify exactly both cohorts")
    return {
        "verified": not errors,
        "errors": errors,
        "verified_artifact_sha256": verified_artifacts,
        "deterministic_replay": {
            cohort: {"verified_seed_count": len(seeds), "seeds": seeds}
            for cohort, seeds in replayed_seeds.items()
        },
    }


def combine_m3_acceptance(cohort_a: dict[str, Any],
                          cohort_b: dict[str, Any], *, root: Path
                          ) -> dict[str, Any]:
    """Verify the exact persisted cohort artifacts, then combine their gates."""
    evidence_validation = verify_cohort_artifacts(root, (cohort_a, cohort_b))
    expected_a, expected_b = list(range(4800, 4820)), list(range(4900, 4920))
    source_a = cohort_a.get("source_sha256", {})
    source_b = cohort_b.get("source_sha256", {})
    shared_source_hashes_match = bool(set(source_a) & set(source_b)) and all(
        source_a[name] == source_b[name] for name in set(source_a) & set(source_b))
    replay_evidence = (evidence_validation or {}).get("deterministic_replay", {})
    replay_complete = all(
        replay_evidence.get(cohort) == {
            "verified_seed_count": len(seeds), "seeds": seeds,
        }
        for cohort, seeds in (("A", expected_a), ("B", expected_b))
    )
    expected_artifact_hashes = {
        "A": cohort_a.get("artifact_sha256"),
        "B": cohort_b.get("artifact_sha256"),
    }
    verified_artifact_hashes = (evidence_validation or {}).get(
        "verified_artifact_sha256", {})
    artifact_binding_verified = (
        all(isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value)
            for value in expected_artifact_hashes.values())
        and verified_artifact_hashes == expected_artifact_hashes
    )
    evidence_verified = bool(evidence_validation and evidence_validation.get("verified")
                             and artifact_binding_verified)
    structurally_complete = (
        cohort_a.get("cohort") == "A" and cohort_b.get("cohort") == "B"
        and cohort_a.get("revision") == cohort_b.get("revision")
        and cohort_a.get("protocol", {}).get("protocol_document_sha256")
        == cohort_b.get("protocol", {}).get("protocol_document_sha256")
        and cohort_a.get("journal", {}).get("completed_seed_count") == 20
        and cohort_b.get("journal", {}).get("completed_seed_count") == 20
        and cohort_a.get("journal", {}).get("seeds") == expected_a
        and cohort_b.get("journal", {}).get("seeds") == expected_b
        and cohort_a.get("summary", {}).get("seeds") == expected_a
        and cohort_b.get("summary", {}).get("seeds") == expected_b
    )
    summary_a, summary_b = cohort_a.get("summary", {}), cohort_b.get("summary", {})
    gates_a = summary_a.get("gates", {})
    gates_b = summary_b.get("gates", {})
    module_gates = gates_a.get("module_benefit", {})
    checks = {
        "cohort_artifacts_complete_and_same_revision": structurally_complete,
        "artifact_evidence_chain_verified": evidence_verified,
        "verifier_bound_to_exact_cohort_artifacts": artifact_binding_verified,
        "all_preregistered_runs_replayed": replay_complete,
        "shared_model_source_hashes_match": shared_source_hashes_match,
        "A.above_uniform_chance": bool(
            gates_a.get("above_uniform_chance", {}).get("passed", False)),
        "A.feedback_contribution": bool(
            gates_a.get("feedback_contribution", {}).get("passed", False)),
        "A.online_plasticity": bool(
            gates_a.get("online_plasticity", {}).get("passed", False)),
        "A.affect_module_benefit": bool(
            module_gates.get("affect_off", {}).get("passed", False)),
        "A.motivation_module_benefit": bool(
            module_gates.get("motivation_off", {}).get("passed", False)),
        "A.personality_module_benefit": bool(
            module_gates.get("personality_off", {}).get("passed", False)),
        "A.summary_consistent": bool(summary_a.get("overall_gate_passed", False))
        == all(bool(gates_a.get(name, {}).get("passed", False))
               for name in ("above_uniform_chance", "feedback_contribution",
                            "online_plasticity"))
        and all(bool(module_gates.get(name, {}).get("passed", False))
                for name in ("affect_off", "motivation_off", "personality_off")),
        "B.full_accuracy_above_chance": bool(
            gates_b.get("full_accuracy_above_chance", False)),
        "B.profile_blind_benefit": bool(gates_b.get("profile_blind_benefit", False)),
        "B.dynamic_personality_weighting": bool(
            gates_b.get("dynamic_personality_weighting", False)),
        "B.factorial_interactions": bool(gates_b.get("factorial_interactions", False)),
        "B.same_query_different_history": bool(
            gates_b.get("same_query_different_history", False)),
        "B.summary_consistent": bool(summary_b.get("overall_pass", False))
        == all(bool(gates_b.get(name, False)) for name in (
            "full_accuracy_above_chance", "profile_blind_benefit",
            "dynamic_personality_weighting", "factorial_interactions",
            "same_query_different_history")),
    }
    return {
        "status": "accepted" if all(checks.values()) else "open",
        "accepted": all(checks.values()),
        "revision": cohort_a.get("revision"),
        "protocol_document_sha256": cohort_a.get("protocol", {}).get(
            "protocol_document_sha256"),
        "cohort_summary_sha256": {
            "A": cohort_a.get("artifact_sha256"),
            "B": cohort_b.get("artifact_sha256"),
        },
        "evidence_validation": evidence_validation or {"verified": False,
                                                          "errors": ["not run"]},
        "gates": checks,
        "interpretation": "M3 acceptance requires both complete frozen cohorts and every listed gate.",
    }


def assert_frozen_checkout(root: Path) -> None:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root, check=True, capture_output=True, text=True,
    )
    assert_frozen_status(result.stdout)


COHORTS: dict[str, dict[str, Any]] = {
    "A": {
        "name": "feedback-based held-out latest_write task-family transfer",
        "seeds": tuple(range(4800, 4820)),
        "config": {
            "train_task_count": 40, "demonstration_count": 4,
            "train_query_count": 4, "evaluation_count": 128,
            "epochs": 10, "learning_rate": 0.01, "vocab_size": 8,
            "num_pairs": 4, "hidden_size": 16,
        },
        "bootstrap_seed": 1_909_211,
        "bootstrap_draws": 10_000,
        "sources": (
            "src/lyacore/neural/plasticity.py",
            "src/lyacore/neural/feedback_transfer.py",
            "src/lyacore/neural/confirmation_journal.py",
            "scripts/run_m3_confirmatory_v3.py",
        ),
    },
    "B": {
        "name": "profile-conditioned held-out mixture transfer and factorial interaction",
        "seeds": tuple(range(4900, 4920)),
        "config": {
            "train_task_count": 40, "demonstration_count": 4,
            "train_query_count": 4, "evaluation_count": 128,
            "epochs": 10, "learning_rate": 0.01, "vocab_size": 8,
            "num_pairs": 4, "hidden_size": 16,
        },
        "bootstrap_seed": 1_909_213,
        "bootstrap_draws": 10_000,
        "sources": (
            "src/lyacore/neural/plasticity.py",
            "src/lyacore/neural/feedback_transfer.py",
            "src/lyacore/neural/profile_transfer.py",
            "src/lyacore/neural/confirmation_journal.py",
            "scripts/run_m3_confirmatory_v3.py",
        ),
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def runtime_config() -> dict[str, Any]:
    try:
        packages = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True,
            stderr=subprocess.STDOUT,
        ).splitlines()
    except subprocess.CalledProcessError as error:
        packages = [f"pip-freeze-failed: {error.returncode}"]
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "device": "cpu",
        "cuda_available": torch.cuda.is_available(),
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "pip_freeze": packages,
    }


def serialized_state_dict_sha256(payload: dict[str, Any]) -> str:
    """Recompute the canonical digest of the JSON tensor checkpoint payload."""
    digest = hashlib.sha256()
    for name, descriptor in sorted(payload.items()):
        if not isinstance(descriptor, dict) or not {"shape", "dtype", "values"} <= descriptor.keys():
            raise RuntimeError("checkpoint tensor descriptor is incomplete")
        dtype_name = str(descriptor["dtype"]).removeprefix("torch.")
        dtype = getattr(torch, dtype_name, None)
        if not isinstance(dtype, torch.dtype):
            raise RuntimeError(f"unsupported checkpoint dtype: {dtype_name}")
        tensor = torch.tensor(descriptor["values"], dtype=dtype)
        shape = tuple(int(dim) for dim in descriptor["shape"])
        if tensor.numel() != math.prod(shape):
            raise RuntimeError("checkpoint tensor shape/value count mismatch")
        value = tensor.reshape(shape).contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(value.dtype).encode("ascii") + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode())
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _require_finite_tree(value: Any, label: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"{label} contains a non-finite value")
    if isinstance(value, dict):
        for key, item in value.items():
            _require_finite_tree(item, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _require_finite_tree(item, f"{label}[{index}]")


def validate_run(cohort_id: str, seed: int, result: dict[str, Any]) -> None:
    required = {"seed", "initial_state_dict_sha256", "initial_state_dict",
                "trained_state_dict_sha256", "trained_state_dict",
                "dataset_manifest", "meta_training_loss_by_epoch",
                "meta_training_loss_components_by_epoch",
                "parameter_group_weight_evolution"}
    missing = required - result.keys()
    if missing:
        raise RuntimeError(f"seed {seed} result is missing required fields: {sorted(missing)}")
    if int(result["seed"]) != seed:
        raise RuntimeError("model runner returned a different seed than requested")
    if not result["initial_state_dict"] or not result["trained_state_dict"]:
        raise RuntimeError("full initial and trained state_dict payloads are mandatory")
    if serialized_state_dict_sha256(result["initial_state_dict"]) != result[
            "initial_state_dict_sha256"]:
        raise RuntimeError("initial checkpoint payload/hash mismatch")
    if serialized_state_dict_sha256(result["trained_state_dict"]) != result[
            "trained_state_dict_sha256"]:
        raise RuntimeError("trained checkpoint payload/hash mismatch")
    _require_finite_tree(result, f"seed {seed} result")
    if cohort_id == "A":
        conditions = result.get("conditions", {})
        expected = {"full", "feedback_off", "affect_off", "motivation_off",
                    "personality_off", "fixed_weights", "coupling_off",
                    "episodic_memory_off"}
        if not expected.issubset(conditions):
            raise RuntimeError("cohort A result lacks a required paired condition")
        evaluation_count = int(result.get("evaluation_count", 0))
        demonstration_count = int(result.get("demonstration_count", 0))
        if evaluation_count != 128 or demonstration_count != 4:
            raise RuntimeError("cohort A evaluation/support sample counts differ from protocol")
        for name in expected:
            score = conditions[name]
            for field in ("predictions", "targets", "per_episode_correct", "per_episode_nll"):
                if len(score.get(field, [])) != evaluation_count:
                    raise RuntimeError(f"cohort A {name} lacks complete {field} evidence")
        manifest = result["dataset_manifest"]
        if (len(manifest.get("training", [])) != 40 * 8
                or len(manifest.get("heldout_support", [])) != demonstration_count
                or len(manifest.get("heldout_evaluation", [])) != evaluation_count):
            raise RuntimeError("cohort A generated-data manifest is incomplete")
        if len(result["meta_training_loss_by_epoch"]) != 10 or len(
                result["meta_training_loss_components_by_epoch"]) != 10:
            raise RuntimeError("cohort A loss curves are incomplete")
        update_evidence = result.get("event_fast_weight_updates", {})
        for condition in ("full", "fixed_weights"):
            trace = update_evidence.get(condition, {})
            if (len(trace.get("support", [])) != demonstration_count
                    or len(trace.get("heldout_queries", [])) != evaluation_count):
                raise RuntimeError("cohort A lacks complete event-level update evidence")
            support_records = manifest["heldout_support"]
            query_records = manifest["heldout_evaluation"]
            for group, record in zip(trace["support"], support_records):
                if len(group) != len(record["initial_writes"]) + len(
                        record["distractor_writes"]):
                    raise RuntimeError("cohort A support event trace does not cover each write")
            for group, record in zip(trace["heldout_queries"], query_records):
                if len(group) != len(record["initial_writes"]) + len(
                        record["distractor_writes"]):
                    raise RuntimeError("cohort A query event trace does not cover each write")
            for event_group in (*trace["support"], *trace["heldout_queries"]):
                if any(not {"update_delta", "update_norm", "scope"} <= event.keys()
                       for event in event_group):
                    raise RuntimeError("cohort A event trace lacks delta/norm/scope")
        if not result.get("observable_episode_signature_sha256"):
            raise RuntimeError("cohort A result lacks observable-signature digest")
    elif cohort_id == "B":
        manifest = result["dataset_manifest"]
        if len(result.get("per_profile", [])) != 3:
            raise RuntimeError("cohort B result lacks one or more held-out profiles")
        if len(result.get("paired_profile_effects", [])) != 128:
            raise RuntimeError("cohort B result lacks all paired query effects")
        if not result.get("observable_signature_sha256"):
            raise RuntimeError("cohort B result lacks observable-signature digest")
        if len(result.get("meta_training_loss_by_epoch", [])) != 10 or len(
                result.get("meta_training_loss_components_by_epoch", [])) != 10:
            raise RuntimeError("cohort B loss curves are incomplete")
        manifest = result["dataset_manifest"]
        if (len(manifest.get("training", [])) != 40 * 8
                or len(manifest.get("heldout", [])) != 3 * (4 + 128)):
            raise RuntimeError("cohort B generated-data manifest is incomplete")
        history = result.get("history_probe", {})
        history_a = history.get("history_a_support_records", [])
        history_b = history.get("history_b_support_records", [])
        if (len(history_a) != 4 or len(history_b) != 4
                or history.get("query_seed") != result["heldout_episode_seeds"][4]
                or not history.get("identical_history_repeat_exact")
                or len(history.get("logits_a", [])) != 8
                or len(history.get("logits_b", [])) != 8
                or len(history.get("history_a_task_state", [])) == 0
                or len(history.get("history_b_task_state", [])) == 0
                or len(history.get("history_a_support_fast_weight_updates", [])) != 4
                or len(history.get("history_b_support_fast_weight_updates", [])) != 4):
            raise RuntimeError("cohort B lacks complete same-query/different-history evidence")
        seeds_a = {int(item["seed"]) for item in history_a}
        seeds_b = {int(item["seed"]) for item in history_b}
        if (seeds_a & seeds_b or history.get("query_seed") in seeds_a | seeds_b
                or len(seeds_a) != 4 or len(seeds_b) != 4):
            raise RuntimeError("same-query/different-history episode seeds are not disjoint")
        history_manifest = manifest.get("history_probe", {})
        if (history_manifest.get("query", {}).get("seed") != history.get("query_seed")
                or history_manifest.get("query", {}).get("target") != history.get("target")
                or history_manifest.get("history_a_support") != history_a
                or history_manifest.get("history_b_support") != history_b):
            raise RuntimeError("same-query/different-history manifest mismatch")
        probe = result.get("profile_intervention", {})
        if (probe.get("checkpoint_sha256") != result["trained_state_dict_sha256"]
                or len(probe.get("support_seeds", [])) != 4
                or len(probe.get("rows", [])) != 128):
            raise RuntimeError("cohort B lacks complete causal profile intervention")
        heldout_profiles = result.get("heldout_profiles", [])
        if len(heldout_profiles) != 3 or probe.get("support_profile") != heldout_profiles[0]:
            raise RuntimeError("causal intervention profile/checkpoint identity mismatch")
        if probe.get("target_boundary") != (
                "Targets are read only for scoring after each query inference."):
            raise RuntimeError("causal profile intervention violates target isolation")
        if len(probe.get("support_feedback_targets", [])) != 4:
            raise RuntimeError("causal profile intervention lacks the canonical feedback history")
        for index, row in enumerate(probe["rows"]):
            profiles = row.get("profiles", [])
            if len(profiles) != 3:
                raise RuntimeError("causal profile intervention must include three profiles")
            if row.get("query_seed") != result["heldout_episode_seeds"][4 + index]:
                raise RuntimeError("causal profile intervention query seed/order mismatch")
            if len({item.get("observable_stream") for item in profiles}) != 1:
                raise RuntimeError("causal profile intervention changed query streams")
            if len({tuple(item.get("support_feedback_targets", []))
                    for item in profiles}) != 1:
                raise RuntimeError("causal profile intervention changed shared support history")
            required_profile_fields = {
                "profile", "permuted_profile", "module_weight_tv_vs_permuted",
                "probability_tv_vs_permuted", "correct_probability",
                "permuted_probability", "correct_module_weights",
                "permuted_module_weights", "correct_prediction",
                "permuted_prediction", "target_scored_after_inference",
            }
            if any(not required_profile_fields.issubset(item) for item in profiles):
                raise RuntimeError("causal profile intervention is missing paired outcomes")
            for profile_index, item in enumerate(profiles):
                profile = heldout_profiles[profile_index]
                if item["profile"] != profile or item["permuted_profile"] != [
                        profile[1], profile[2], profile[0]]:
                    raise RuntimeError("causal intervention profile permutation mismatch")
                if item.get("support_feedback_targets") != probe[
                        "support_feedback_targets"]:
                    raise RuntimeError("causal intervention did not reuse canonical support labels")
        if len(result.get("event_fast_weight_updates_by_profile", [])) != 3:
            raise RuntimeError("cohort B result lacks event-local update traces")
        update_evidence = result.get("event_update_evidence_by_profile", [])
        if len(update_evidence) != 3:
            raise RuntimeError("cohort B lacks event-level update norm/scope evidence")
        for profile_index in range(3):
            profile_record = result["per_profile"][profile_index]
            support_records = manifest["heldout"][profile_index * 132:
                                                   profile_index * 132 + 4]
            query_records = manifest["heldout"][profile_index * 132 + 4:
                                                 (profile_index + 1) * 132]
            support_evidence = profile_record.get("support_event_evidence", [])
            query_evidence = update_evidence[profile_index]
            if (len(support_evidence) != 4 or len(query_evidence) != 128
                    or len(result["event_fast_weight_updates_by_profile"][profile_index]) != 128):
                raise RuntimeError("cohort B event traces do not cover every profile episode")
            for groups, records in ((support_evidence, support_records),
                                    (query_evidence, query_records)):
                for events, record in zip(groups, records):
                    expected_events = len(record["pairs"]) + len(record["distractors"])
                    if len(events) != expected_events or any(
                            not {"update_delta", "update_norm", "scope"} <= event.keys()
                            for event in events):
                        raise RuntimeError("cohort B event trace does not cover each visible write")
    else:
        raise ValueError(f"unknown cohort {cohort_id}")

def validate_run_preflight_binding(
    cohort_id: str, seed: int, result: dict[str, Any],
    preflight_record: dict[str, Any],
) -> None:
    """Bind each persisted run's actual splits and visible streams to preflight."""
    if int(preflight_record.get("seed", -1)) != seed or int(result.get("seed", -1)) != seed:
        raise RuntimeError("run/preflight model-seed identity mismatch")
    manifest = result.get("dataset_manifest", {})
    if cohort_id == "A":
        training = manifest.get("training", [])
        heldout = [*manifest.get("heldout_support", []),
                   *manifest.get("heldout_evaluation", [])]
        signature_rows = [*training, *heldout]
        signatures = {
            (tuple(tuple(pair) for pair in row["initial_writes"]),
             tuple(tuple(pair) for pair in row["distractor_writes"]),
             int(row["query_key"]))
            for row in signature_rows
        }
        run_train_seeds = result.get("training_episode_seeds", [])
        run_heldout_seeds = result.get("evaluation_episode_seeds", [])
    elif cohort_id == "B":
        training = manifest.get("training", [])
        heldout = manifest.get("heldout", [])
        signature_rows = [*training, *heldout]
        signatures = {
            (tuple(tuple(pair) for pair in row["pairs"]),
             tuple(tuple(pair) for pair in row["distractors"]),
             int(row["query_key"]), tuple(float(value) for value in row["profile"]))
            for row in signature_rows
        }
        run_train_seeds = result.get("training_episode_seeds", [])
        run_heldout_seeds = result.get("heldout_episode_seeds", [])
    else:
        raise ValueError(f"unknown cohort {cohort_id}")

    manifest_train_seeds = sorted({int(row["seed"]) for row in training})
    manifest_heldout_seeds = sorted({int(row["seed"]) for row in heldout})
    expected_train_raw = preflight_record.get("train_episode_seeds")
    expected_heldout_raw = preflight_record.get("heldout_episode_seeds")
    if not isinstance(expected_train_raw, list) or not isinstance(expected_heldout_raw, list):
        raise RuntimeError(f"cohort {cohort_id} preflight seed lists are missing for {seed}")
    expected_train = sorted(map(int, expected_train_raw))
    expected_heldout = sorted(map(int, expected_heldout_raw))
    if (sorted(map(int, run_train_seeds)) != expected_train
            or sorted(map(int, run_heldout_seeds)) != expected_heldout
            or manifest_train_seeds != expected_train
            or manifest_heldout_seeds != expected_heldout):
        raise RuntimeError(f"cohort {cohort_id} preflight episode-seed mismatch for {seed}")
    if len(signatures) != int(preflight_record.get("observable_signature_count", -1)):
        raise RuntimeError(f"cohort {cohort_id} preflight observable-signature count mismatch for {seed}")
    preflight_digest = hashlib.sha256(json.dumps(
        sorted(map(repr, signatures)), separators=(",", ":")
    ).encode()).hexdigest()
    if preflight_digest != preflight_record.get("signature_sha256"):
        raise RuntimeError(f"cohort {cohort_id} preflight observable-signature mismatch for {seed}")
    expected_episode_count = len(set(expected_train) | set(expected_heldout))
    if expected_episode_count != int(preflight_record.get("episode_count", -1)):
        raise RuntimeError(f"cohort {cohort_id} preflight episode-count mismatch for {seed}")


def preflight_cohort(
    cohort_id: str, *, seeds: tuple[int, ...] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate every cohort split before optimization and reject leakage."""
    if cohort_id not in COHORTS:
        raise ValueError(f"unknown cohort {cohort_id}")
    cohort = COHORTS[cohort_id]
    selected_seeds = tuple(cohort["seeds"] if seeds is None else seeds)
    if len(set(selected_seeds)) != len(selected_seeds):
        raise ValueError("preflight requires unique model seeds")
    if tuple(sorted(selected_seeds)) != selected_seeds:
        raise ValueError("preflight model seeds must be strictly increasing")
    cfg = dict(cohort["config"] if config is None else config)
    all_episode_seeds: set[int] = set()
    all_signatures: set[tuple[Any, ...]] = set()
    records: list[dict[str, Any]] = []

    if cohort_id == "A":
        for seed in selected_seeds:
            base = seed * 1_000_000 + 10_000
            local_seeds: set[int] = set()
            local_signatures: set[tuple[Any, ...]] = set()
            rules = ("first_write", "max_value")
            for task_index in range(cfg["train_task_count"]):
                task = generate_disjoint_rule_feedback_task(
                    seed_start=base + task_index * 10_000,
                    rule=rules[task_index % 2], vocab_size=cfg["vocab_size"],
                    num_pairs=cfg["num_pairs"],
                    demonstration_count=cfg["demonstration_count"],
                    evaluation_count=cfg["train_query_count"],
                    used_signatures=local_signatures,
                )
                for episode in (*task.demonstrations, *task.evaluation):
                    local_seeds.add(episode.seed)
            heldout = generate_disjoint_rule_feedback_task(
                seed_start=base + 500_000, rule="latest_write",
                vocab_size=cfg["vocab_size"], num_pairs=cfg["num_pairs"],
                demonstration_count=cfg["demonstration_count"],
                evaluation_count=cfg["evaluation_count"],
                used_signatures=local_signatures,
            )
            for episode in heldout.evaluation:
                first_write = next(value for key, value in episode.pairs
                                   if key == episode.query_key)
                if episode.query_value == first_write:
                    raise ValueError(f"latest-write query lacks overwrite contrast: {episode.seed}")
            heldout_seeds = {episode.seed for episode in
                             (*heldout.demonstrations, *heldout.evaluation)}
            if local_seeds & heldout_seeds:
                raise ValueError(f"cohort A split seed overlap for seed {seed}")
            if all_episode_seeds & (local_seeds | heldout_seeds):
                raise ValueError(f"cohort A episode seed reused across model seeds: {seed}")
            if all_signatures & local_signatures:
                raise ValueError(f"cohort A observable stream reused across model seeds: {seed}")
            seed_values = sorted(local_seeds | heldout_seeds)
            all_episode_seeds.update(seed_values)
            all_signatures.update(local_signatures)
            records.append({
                "seed": seed,
                "train_episode_seeds": sorted(local_seeds),
                "heldout_episode_seeds": sorted(heldout_seeds),
                "train_episode_seed_range": [min(local_seeds), max(local_seeds)],
                "heldout_episode_seed_range": [min(heldout_seeds), max(heldout_seeds)],
                "episode_count": len(seed_values),
                "observable_signature_count": len(local_signatures),
                "train_heldout_seed_disjoint": True,
                "signature_sha256": hashlib.sha256(
                    json.dumps(sorted(map(repr, local_signatures)),
                               separators=(",", ":")).encode()).hexdigest(),
            })
    else:
        training_profiles = (
            (0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8),
            (0.6, 0.3, 0.1), (0.3, 0.1, 0.6), (0.1, 0.6, 0.3),
        )
        heldout_profiles = (
            (0.45, 0.45, 0.10), (0.10, 0.45, 0.45), (0.45, 0.10, 0.45),
        )
        for seed in selected_seeds:
            base = seed * 1_000_000 + 600_000
            local_seeds: set[int] = set()
            local_signatures: set[tuple[Any, ...]] = set()
            for task_index in range(cfg["train_task_count"]):
                profile = training_profiles[task_index % len(training_profiles)]
                task = generate_profile_feedback_task(
                    seed_start=base + task_index * 10_000, profile=profile,
                    validation_profiles=training_profiles,
                    vocab_size=cfg["vocab_size"], num_pairs=cfg["num_pairs"],
                    demonstration_count=cfg["demonstration_count"],
                    evaluation_count=cfg["train_query_count"],
                    used_signatures=local_signatures,
                )
                for episode in (*task.demonstrations, *task.evaluation):
                    local_seeds.add(episode.seed)
            eval_tasks = [generate_profile_feedback_task(
                seed_start=base + 500_000, profile=profile,
                validation_profiles=heldout_profiles,
                vocab_size=cfg["vocab_size"], num_pairs=cfg["num_pairs"],
                demonstration_count=cfg["demonstration_count"],
                evaluation_count=cfg["evaluation_count"],
                used_signatures=local_signatures,
            ) for profile in heldout_profiles]
            streams = [tuple((episode.seed, episode.pairs, episode.distractors,
                              episode.query_key)
                             for episode in (*task.demonstrations, *task.evaluation))
                       for task in eval_tasks]
            if not all(stream == streams[0] for stream in streams[1:]):
                raise ValueError(f"cohort B profile streams are not paired for seed {seed}")
            heldout_seeds = {episode.seed for episode in
                             (*eval_tasks[0].demonstrations, *eval_tasks[0].evaluation)}
            if local_seeds & heldout_seeds:
                raise ValueError(f"cohort B split seed overlap for seed {seed}")
            if all_episode_seeds & (local_seeds | heldout_seeds):
                raise ValueError(f"cohort B episode seed reused across model seeds: {seed}")
            if all_signatures & local_signatures:
                raise ValueError(f"cohort B observable input reused across model seeds: {seed}")
            seed_values = sorted(local_seeds | heldout_seeds)
            all_episode_seeds.update(seed_values)
            all_signatures.update(local_signatures)
            records.append({
                "seed": seed,
                "train_episode_seeds": sorted(local_seeds),
                "heldout_episode_seeds": sorted(heldout_seeds),
                "train_episode_seed_range": [min(local_seeds), max(local_seeds)],
                "heldout_episode_seed_range": [min(heldout_seeds), max(heldout_seeds)],
                "episode_count": len(seed_values),
                "observable_signature_count": len(local_signatures),
                "profile_streams_paired": True,
                "train_heldout_seed_disjoint": True,
                "signature_sha256": hashlib.sha256(
                    json.dumps(sorted(map(repr, local_signatures)),
                               separators=(",", ":")).encode()).hexdigest(),
            })
    if len(records) > 1:
        for previous, current in zip(records, records[1:]):
            if previous["heldout_episode_seed_range"][1] >= current["train_episode_seed_range"][0]:
                raise ValueError("adjacent model-seed episode blocks overlap")
    return {
        "cohort": cohort_id,
        "seed_count": len(records),
        "seeds": list(selected_seeds),
        "seed_records": records,
        "total_unique_episode_seeds": len(all_episode_seeds),
        "total_unique_observable_signatures": len(all_signatures),
        "all_episode_seed_sets_disjoint": True,
        "all_observable_stream_sets_disjoint": True,
    }


def run_cohort(root: Path, cohort_id: str, artifact_dir: Path) -> dict[str, Any]:
    cohort = COHORTS[cohort_id]
    if torch.cuda.is_available():
        raise RuntimeError("frozen v3 confirmation requires CPU execution")
    branch = git(root, "branch", "--show-current")
    if branch != "main":
        raise RuntimeError(f"confirmation must run from main, got {branch!r}")
    try:
        assert_frozen_checkout(root)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc

    torch.set_num_threads(1)
    source_hashes = {path: sha256(root / path) for path in cohort["sources"]}
    protocol_doc_hash = sha256(root / "docs/protocols/m3_confirmatory_v3.md")
    protocol = {
        "version": "m3-confirmatory-v3",
        "cohort": cohort_id,
        "name": cohort["name"],
        "seeds": list(cohort["seeds"]),
        "config": cohort["config"],
        "bootstrap_seed": cohort["bootstrap_seed"],
        "bootstrap_draws": cohort["bootstrap_draws"],
        "protocol_document_sha256": protocol_doc_hash,
        "source_sha256": source_hashes,
    }
    protocol_hash = protocol_digest(protocol, source_hashes)
    revision = git(root, "rev-parse", "HEAD")
    preflight = preflight_cohort(cohort_id)
    preflight_artifact = {
        "schema_version": 1, "cohort": cohort_id, "revision": revision,
        "protocol_sha256": protocol_hash, "source_sha256": source_hashes,
        "runtime": runtime_config(), "preflight": preflight,
    }
    preflight_bytes = json.dumps(preflight_artifact, sort_keys=True,
                                 separators=(",", ":"), allow_nan=False).encode() + b"\n"
    preflight_hash = hashlib.sha256(preflight_bytes).hexdigest()
    preflight_path = artifact_dir / f"cohort_{cohort_id}_preflight.json"
    preflight_path.parent.mkdir(parents=True, exist_ok=True)
    if preflight_path.exists():
        existing = json.loads(preflight_path.read_text(encoding="utf-8"))
        if existing != preflight_artifact:
            raise RuntimeError("existing preflight artifact differs from frozen cohort")
    else:
        temporary_preflight = preflight_path.with_suffix(".json.tmp")
        temporary_preflight.write_bytes(preflight_bytes)
        temporary_preflight.replace(preflight_path)
    journal = artifact_dir / f"cohort_{cohort_id}_runs.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_runs(journal, cohort["seeds"], protocol_hash, source_hashes)
    run_fn = run_feedback_transfer_experiment if cohort_id == "A" else run_profile_transfer_seed
    preflight_records = {
        int(item["seed"]): item for item in preflight["seed_records"]
    }

    with journal.open("a", encoding="utf-8") as handle:
        for seed in cohort["seeds"]:
            if seed in completed:
                continue
            result = run_fn(seed=seed, **cohort["config"])
            validate_run(cohort_id, seed, result)
            validate_run_preflight_binding(
                cohort_id, seed, result, preflight_records[seed])
            record = {"seed": seed, "cohort": cohort_id,
                      "preflight_sha256": preflight_hash,
                      "protocol_sha256": protocol_hash,
                      "source_sha256": source_hashes,
                      "revision": revision, "runtime": runtime_config(),
                      "run": result}
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            completed[seed] = result
            print(json.dumps({"cohort": cohort_id, "completed_seed": seed,
                              "completed": len(completed),
                              "expected": len(cohort["seeds"]),
                              "protocol_sha256": protocol_hash}), flush=True)

    ordered_runs = [completed[seed] for seed in cohort["seeds"]]
    summarize = (summarize_feedback_transfer_runs if cohort_id == "A"
                 else summarize_profile_transfer_runs)
    summary = summarize(ordered_runs, bootstrap_seed=cohort["bootstrap_seed"],
                        draws=cohort["bootstrap_draws"])
    journal_hash = sha256(journal)
    artifact = {
        "schema_version": 1,
        "study": cohort["name"],
        "status": "cohort complete; this is not full M3 acceptance",
        "acceptance_scope": "cohort-local only",
        "cohort_pass": bool(summary.get("overall_gate_passed",
                                        summary.get("overall_pass", False))),
        "cohort": cohort_id,
        "revision": revision,
        "protocol": protocol,
        "protocol_sha256": protocol_hash,
        "source_sha256": source_hashes,
        "runtime": runtime_config(),
        "preflight": {"path": str(preflight_path), "sha256": preflight_hash,
                      "seed_count": preflight["seed_count"],
                      "unique_episode_seeds": preflight["total_unique_episode_seeds"],
                      "unique_observable_signatures": preflight[
                          "total_unique_observable_signatures"]},
        "journal": {"path": str(journal), "sha256": journal_hash,
                    "completed_seed_count": len(completed),
                    "seeds": list(cohort["seeds"])},
        "summary": summary,
    }
    output_path = artifact_dir / f"cohort_{cohort_id}_summary.json"
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(output_path)
    print(json.dumps({"summary": str(output_path), "journal": str(journal),
                      "journal_sha256": journal_hash,
                      "protocol_sha256": protocol_hash,
                      "gates": summary.get("gates", summary.get("overall_gate_passed")),
                      "acceptance_scope": "cohort-local only; not complete M3",
                      "cohort_pass": artifact["cohort_pass"]},
                     indent=2), flush=True)
    return artifact


def run_pilot(root: Path, cohort_id: str, artifact_dir: Path) -> None:
    """Run only protocol-authorized feasibility pilots; never compute gates."""
    cohort = COHORTS[cohort_id]
    if torch.cuda.is_available():
        raise RuntimeError("frozen v3 pilot requires CPU execution")
    if git(root, "branch", "--show-current") != "main":
        raise RuntimeError("pilot must run from main")
    try:
        assert_frozen_checkout(root)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    torch.set_num_threads(1)
    seeds = tuple(range(4700, 4703))
    source_hashes = {path: sha256(root / path) for path in cohort["sources"]}
    protocol = {
        "version": "m3-confirmatory-v3-pilot",
        "cohort": cohort_id,
        "seeds": list(seeds),
        "config": cohort["config"],
        "protocol_document_sha256": sha256(root / "docs/protocols/m3_confirmatory_v3.md"),
        "source_sha256": source_hashes,
    }
    protocol_hash = protocol_digest(protocol, source_hashes)
    revision = git(root, "rev-parse", "HEAD")
    preflight = preflight_cohort(cohort_id, seeds=seeds)
    preflight_artifact = {
        "schema_version": 1, "stage": "exploratory_pilot",
        "cohort": cohort_id, "revision": revision,
        "protocol_sha256": protocol_hash, "source_sha256": source_hashes,
        "runtime": runtime_config(), "preflight": preflight,
    }
    preflight_bytes = json.dumps(preflight_artifact, sort_keys=True,
                                 separators=(",", ":"), allow_nan=False).encode() + b"\n"
    preflight_hash = hashlib.sha256(preflight_bytes).hexdigest()
    preflight_path = artifact_dir / f"pilot_{cohort_id}_preflight.json"
    preflight_path.parent.mkdir(parents=True, exist_ok=True)
    if preflight_path.exists():
        existing = json.loads(preflight_path.read_text(encoding="utf-8"))
        if existing != preflight_artifact:
            raise RuntimeError("existing pilot preflight differs from frozen configuration")
    else:
        temporary_preflight = preflight_path.with_suffix(".json.tmp")
        temporary_preflight.write_bytes(preflight_bytes)
        temporary_preflight.replace(preflight_path)
    journal = artifact_dir / f"pilot_{cohort_id}_runs.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_runs(journal, seeds, protocol_hash, source_hashes)
    run_fn = run_feedback_transfer_experiment if cohort_id == "A" else run_profile_transfer_seed
    preflight_records = {
        int(item["seed"]): item for item in preflight["seed_records"]
    }
    with journal.open("a", encoding="utf-8") as handle:
        for seed in seeds:
            if seed in completed:
                continue
            result = run_fn(seed=seed, **cohort["config"])
            validate_run(cohort_id, seed, result)
            validate_run_preflight_binding(
                cohort_id, seed, result, preflight_records[seed])
            record = {"seed": seed, "cohort": cohort_id, "stage": "exploratory_pilot",
                      "preflight_sha256": preflight_hash,
                      "protocol_sha256": protocol_hash, "source_sha256": source_hashes,
                      "revision": revision, "runtime": runtime_config(), "run": result}
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            completed[seed] = result
            print(json.dumps({"stage": "exploratory_pilot", "cohort": cohort_id,
                              "completed_seed": seed, "completed": len(completed),
                              "expected": len(seeds)}), flush=True)
    pilot_summary = {
        "status": "exploratory feasibility only; excluded from confirmation gates",
        "cohort": cohort_id,
        "seeds": list(seeds),
        "revision": revision,
        "protocol_sha256": protocol_hash,
        "source_sha256": source_hashes,
        "journal": str(journal),
        "journal_sha256": sha256(journal),
        "validation": "all requested seeds completed with checkpoints, dataset manifests, and loss curves",
        "capability_metrics_interpreted": False,
    }
    output_path = artifact_dir / f"pilot_{cohort_id}_summary.json"
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(pilot_summary, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(output_path)
    print(json.dumps(pilot_summary, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("A", "B", "all"), required=True)
    parser.add_argument("--stage", choices=("pilot", "confirm"), default="confirm")
    parser.add_argument(
        "--artifact-dir", type=Path,
        default=Path("/mnt/data/Data/LYACore/experiments/m3_confirmatory_v3"),
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cohorts = ("A", "B") if args.cohort == "all" else (args.cohort,)
    for cohort_id in cohorts:
        if args.stage == "pilot":
            run_pilot(root, cohort_id, args.artifact_dir)
        else:
            run_cohort(root, cohort_id, args.artifact_dir)
    if args.stage == "confirm" and args.cohort == "all":
        cohort_artifacts = []
        for cohort_id in ("A", "B"):
            path = args.artifact_dir / f"cohort_{cohort_id}_summary.json"
            artifact = json.loads(path.read_text(encoding="utf-8"))
            artifact["artifact_sha256"] = sha256(path)
            artifact["artifact_path"] = str(path.resolve())
            cohort_artifacts.append(artifact)
        acceptance = combine_m3_acceptance(
            *cohort_artifacts, root=root)
        output_path = args.artifact_dir / "m3_acceptance.json"
        temporary = output_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(acceptance, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
        temporary.replace(output_path)
        print(json.dumps({"m3_acceptance": str(output_path),
                          "accepted": acceptance["accepted"],
                          "gates": acceptance["gates"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
