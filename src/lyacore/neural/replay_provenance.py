"""Fail-closed provenance checks for deterministic experiment replays."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def validate_shared_source_hashes(
    original: Mapping[str, str],
    replay: Mapping[str, str],
    required: Sequence[str],
) -> None:
    """Require every experiment implementation source to match the original."""
    for source_name in required:
        original_hash = original.get(source_name)
        replay_hash = replay.get(source_name)
        if original_hash is None or replay_hash is None:
            raise ValueError(f"missing required source hash: {source_name}")
        if original_hash != replay_hash:
            raise ValueError(f"replay source hash mismatch: {source_name}")


def compare_checkpoint_hashes(
    reference: Mapping[str, Any],
    replay: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare checkpoint hashes when the reference artifact recorded them.

    Older result artifacts predate checkpoint digests; they must be reported as
    unverifiable rather than represented as an exact checkpoint match.
    """
    keys = ("initial_state_dict_sha256", "trained_state_dict_sha256")
    reference_hashes = [key for key in keys if key in reference]
    replay_hashes = [key for key in keys if key in replay]
    for key in reference_hashes:
        if key not in replay:
            raise ValueError(f"replay missing checkpoint hash: {key}")
        if reference[key] != replay[key]:
            raise ValueError(f"checkpoint hash mismatch: {key}")
    if not reference_hashes:
        return {
            "status": "unverifiable_original_missing_checkpoint_hashes",
            "matched_hashes": [],
        }
    if set(reference_hashes) != set(replay_hashes):
        raise ValueError("reference and replay checkpoint hash sets differ")
    return {"status": "matched", "matched_hashes": reference_hashes}
