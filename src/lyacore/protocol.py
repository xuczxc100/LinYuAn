"""Versioned Core/Gateway event envelope; no tool execution is provided."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, ClassVar, Mapping
import secrets
from threading import Lock


class EventKind(str, Enum):
    OBSERVATION = "observation"
    LEARNING_EVENT = "learning_event"
    INTENT_PROPOSAL = "intent_proposal"
    TOOL_RESULT = "tool_result"
    REJECTION = "rejection"


def _json_size(value: Any, *, depth: int, budget: list[int], nodes: list[int]) -> None:
    """Preflight JSON with bounded nodes/depth before allocating serialized output."""
    nodes[0] += 1
    if nodes[0] > 4096:
        raise ValueError("event payload item count exceeds limit")
    if depth > 8:
        raise ValueError("event payload nesting exceeds limit")
    if value is None:
        size = 4
    elif type(value) is bool:
        size = 4 if value else 5
    elif type(value) is int:
        if value.bit_length() > budget[0] * 4:
            raise ValueError("event exceeds maximum encoded size")
        size = max(1, math.ceil(value.bit_length() * math.log10(2))) + (1 if value < 0 else 0)
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("event payload numbers must be finite")
        size = len(json.dumps(value))
    elif type(value) is str:
        if len(value) > 16 * 1024:
            raise ValueError("event exceeds maximum encoded size")
        size = len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
    elif type(value) in (list, tuple):
        if len(value) > 4096:
            raise ValueError("event payload item count exceeds limit")
        size = 2 + max(0, len(value) - 1)
        budget[0] -= size
        if budget[0] < 0:
            raise ValueError("event exceeds maximum encoded size")
        for item in value:
            _json_size(item, depth=depth + 1, budget=budget, nodes=nodes)
        return
    elif type(value) is dict:
        if len(value) > 4096:
            raise ValueError("event payload item count exceeds limit")
        size = 2 + max(0, len(value) - 1)
        budget[0] -= size
        if budget[0] < 0:
            raise ValueError("event exceeds maximum encoded size")
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("event payload object keys must be strings")
            _json_size(key, depth=depth + 1, budget=budget, nodes=nodes)
            budget[0] -= 1  # colon separator
            if budget[0] < 0:
                raise ValueError("event exceeds maximum encoded size")
            _json_size(item, depth=depth + 1, budget=budget, nodes=nodes)
        return
    else:
        raise ValueError("event payload must contain JSON-compatible values only")
    budget[0] -= size
    if budget[0] < 0:
        raise ValueError("event exceeds maximum encoded size")


def _freeze_json(value: Any) -> Any:
    if type(value) is dict:
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if type(value) in (list, tuple):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True)
class EventEnvelope:
    schema_version: int
    event_id: str
    correlation_id: str
    created_at: str
    kind: EventKind
    source: str
    untrusted: bool
    payload: Mapping[str, Any]

    CURRENT_VERSION: ClassVar[int] = 1
    MAX_ENCODED_BYTES: ClassVar[int] = 16 * 1024
    MAX_DEPTH: ClassVar[int] = 8

    def __post_init__(self) -> None:
        if (not isinstance(self.schema_version, int) or isinstance(self.schema_version, bool)
                or self.schema_version != self.CURRENT_VERSION):
            raise ValueError("unsupported event schema version")
        if not all(isinstance(value, str) and value for value in
                   (self.event_id, self.correlation_id, self.created_at, self.source)):
            raise ValueError("event_id, correlation_id, created_at, and source are required")
        if not isinstance(self.kind, EventKind) or not isinstance(self.untrusted, bool):
            raise ValueError("kind and trust marker must be typed")
        if sum(len(value) for value in (self.event_id, self.correlation_id,
                                        self.created_at, self.source)) > self.MAX_ENCODED_BYTES:
            raise ValueError("event exceeds maximum encoded size")
        try:
            created = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("created_at must be an ISO-8601 timestamp") from exc
        if created.tzinfo is None:
            raise ValueError("created_at must include a timezone")
        if type(self.payload) is not dict:
            raise ValueError("payload must be an object")
        _json_size(self.payload, depth=0, budget=[self.MAX_ENCODED_BYTES], nodes=[0])
        object.__setattr__(self, "payload", _freeze_json(self.payload))
        # Direct construction is not proof of provenance. This prototype has
        # no authenticated internal-event issuer, so all envelopes are untrusted.
        object.__setattr__(self, "untrusted", True)
        if len(self.to_json().encode("utf-8")) > self.MAX_ENCODED_BYTES:
            raise ValueError("event exceeds maximum encoded size")

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "event_id": self.event_id,
                "correlation_id": self.correlation_id, "created_at": self.created_at,
                "kind": self.kind.value, "source": self.source,
                "untrusted": self.untrusted, "payload": _thaw_json(self.payload)}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EventEnvelope":
        required = {"schema_version", "event_id", "correlation_id", "created_at",
                    "kind", "source", "untrusted", "payload"}
        if set(value) != required:
            raise ValueError("event fields do not match schema")
        return cls(schema_version=value["schema_version"], event_id=value["event_id"],
                   correlation_id=value["correlation_id"], created_at=value["created_at"],
                   kind=EventKind(value["kind"]), source=value["source"],
                   # Deserialization is an external trust boundary: never accept
                   # caller-supplied trust metadata as an authenticated fact.
                   untrusted=True, payload=value["payload"])


def _proposal_digest(proposal: "ActionProposal") -> str:
    body = {"action_id": proposal.action_id, "tool_name": proposal.tool_name,
            "arguments": _thaw_json(proposal.arguments), "event_id": proposal.event_id}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ApprovalToken:
    _nonce: str = field(repr=False)


class ApprovalAuthority:
    """Runtime-only capability issuer; do not expose to Core/Gateway callers."""

    MAX_PENDING: ClassVar[int] = 4096

    def __init__(self, *, max_pending: int = MAX_PENDING) -> None:
        if (not isinstance(max_pending, int) or isinstance(max_pending, bool)
                or not 1 <= max_pending <= self.MAX_PENDING):
            raise ValueError("pending approval limit is outside supported bounds")
        self._max_pending = max_pending
        self._issued: dict[str, str] = {}
        self._lock = Lock()

    def issue(self, proposal: "ActionProposal") -> ApprovalToken:
        digest = _proposal_digest(proposal)
        nonce = secrets.token_urlsafe(32)
        with self._lock:
            if len(self._issued) >= self._max_pending:
                raise OverflowError("pending approval limit reached")
            self._issued[nonce] = digest
        return ApprovalToken(nonce)

    def consume(self, proposal: "ActionProposal", token: object) -> bool:
        if not isinstance(token, ApprovalToken):
            return False
        digest = _proposal_digest(proposal)
        with self._lock:
            expected = self._issued.pop(token._nonce, None)
        return expected is not None and secrets.compare_digest(expected, digest)


@dataclass(frozen=True)
class ActionProposal:
    """Core-generated immutable intent; deliberately not executable here."""
    action_id: str
    tool_name: str
    arguments: Mapping[str, Any]
    event_id: str

    def __post_init__(self) -> None:
        if (not all(isinstance(value, str) and value for value in
                    (self.action_id, self.tool_name, self.event_id))
                or type(self.arguments) is not dict):
            raise ValueError("proposal identifiers and an object of arguments are required")
        if (len(self.action_id) > 256 or len(self.event_id) > 256
                or len(self.tool_name) > 128):
            raise ValueError("proposal identifier length exceeds limit")
        _json_size(self.arguments, depth=0, budget=[16 * 1024], nodes=[0])
        object.__setattr__(self, "arguments", _freeze_json(self.arguments))


class PolicyGate:
    """Runtime-owned allowlist and approval check independent from learned Core."""

    def __init__(self, *, allowed_tools: set[str], approval_authority: ApprovalAuthority,
                 max_argument_bytes: int = 4096) -> None:
        if (not isinstance(max_argument_bytes, int) or isinstance(max_argument_bytes, bool)
                or not 1 <= max_argument_bytes <= 16 * 1024
                or any(not name for name in allowed_tools)):
            raise ValueError("tool names and positive argument limit are required")
        self._allowed_tools = frozenset(allowed_tools)
        self._max_argument_bytes = max_argument_bytes
        self._approval_authority = approval_authority

    def authorize(self, proposal: ActionProposal, *, approval: object) -> bool:
        if (not isinstance(proposal, ActionProposal)
                or proposal.tool_name not in self._allowed_tools
                or not isinstance(proposal.arguments, MappingProxyType)):
            return False
        try:
            encoded = json.dumps(_thaw_json(proposal.arguments), sort_keys=True,
                                 allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError):
            return False
        if len(encoded) > self._max_argument_bytes:
            return False
        return self._approval_authority.consume(proposal, approval)
