"""Source-bound resume journal helpers for frozen M3 confirmations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def protocol_digest(protocol: dict[str, Any], source_sha256: dict[str, str]) -> str:
    payload = {"protocol": protocol, "source_sha256": source_sha256}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def load_completed_runs(
    journal_path: Path,
    expected_seeds: tuple[int, ...] | list[int],
    expected_protocol_sha256: str,
    expected_source_sha256: dict[str, str],
) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    if not journal_path.exists():
        return completed
    allowed_seeds = set(expected_seeds)
    for line_number, line in enumerate(journal_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid journal JSON at line {line_number}") from error
        if not isinstance(record, dict):
            raise ValueError(f"invalid journal record at line {line_number}")
        try:
            seed = int(record["seed"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid journal seed at line {line_number}") from error
        if seed not in allowed_seeds or seed in completed:
            raise ValueError(f"invalid or duplicate journal seed at line {line_number}")
        if record.get("protocol_sha256") != expected_protocol_sha256:
            raise ValueError("journal protocol hash mismatch; refusing mixed-run resume")
        if record.get("source_sha256") != expected_source_sha256:
            raise ValueError("journal source hash mismatch; refusing mixed-source resume")
        run = record.get("run")
        try:
            run_seed = int(run.get("seed", -1)) if isinstance(run, dict) else -1
        except (TypeError, ValueError):
            run_seed = -1
        if not isinstance(run, dict) or run_seed != seed:
            raise ValueError(f"invalid journal run payload at line {line_number}")
        completed[seed] = run
    return completed
