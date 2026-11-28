"""Explicit, process-isolated bounded event processing; no background loop."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import multiprocessing
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
import os
from pathlib import Path
import time
from typing import Any, Callable, Sequence

from lyacore.protocol import EventEnvelope


@dataclass(frozen=True)
class RunLimits:
    max_events: int = 1000
    max_seconds: float = 30.0
    max_event_bytes: int = EventEnvelope.MAX_ENCODED_BYTES
    max_result_bytes: int = 64 * 1024
    max_memory_bytes: int = 256 * 1024 * 1024

    def __post_init__(self) -> None:
        if (not isinstance(self.max_events, int) or isinstance(self.max_events, bool)
                or not isinstance(self.max_event_bytes, int) or isinstance(self.max_event_bytes, bool)
                or not isinstance(self.max_result_bytes, int) or isinstance(self.max_result_bytes, bool)
                or not isinstance(self.max_memory_bytes, int) or isinstance(self.max_memory_bytes, bool)
                or self.max_events < 1 or self.max_events > 10_000
                or self.max_event_bytes < 1 or self.max_event_bytes > EventEnvelope.MAX_ENCODED_BYTES
                or self.max_result_bytes < 1 or self.max_result_bytes > 1024 * 1024
                or self.max_memory_bytes < 1 or self.max_memory_bytes > 1024 * 1024 * 1024
                or not math.isfinite(self.max_seconds) or self.max_seconds <= 0
                or self.max_seconds > 300):
            raise ValueError("run limits must be positive and within runtime hard ceilings")


@dataclass(frozen=True)
class RunResult:
    processed: int
    stop_reason: str
    elapsed_seconds: float
    outputs: tuple[Any, ...] = ()
    error: str | None = None


class _ResultLimitError(ValueError):
    """The handler returned data that exceeds the configured result budget."""


def _run_handler(events: tuple[EventEnvelope, ...], handler: Callable[[EventEnvelope], Any],
                 max_result_bytes: int, max_memory_bytes: int,
                 max_seconds: float, processed_count: Any,
                 connection: Connection) -> None:
    outputs: list[Any] = []
    try:
        import resource

        page_size = os.sysconf("SC_PAGE_SIZE")
        with open("/proc/self/statm", encoding="ascii") as statm:
            inherited_vms = int(statm.read().split()[0]) * page_size
        current_soft, current_hard = resource.getrlimit(resource.RLIMIT_AS)
        memory_ceiling = inherited_vms + max_memory_bytes
        for existing_limit in (current_soft, current_hard):
            if existing_limit != resource.RLIM_INFINITY:
                memory_ceiling = min(memory_ceiling, existing_limit)
        resource.setrlimit(resource.RLIMIT_AS, (memory_ceiling, memory_ceiling))
        cpu_seconds = max(1, math.ceil(max_seconds))
        current_cpu_soft, current_cpu_hard = resource.getrlimit(resource.RLIMIT_CPU)
        cpu_ceiling = cpu_seconds
        for existing_limit in (current_cpu_soft, current_cpu_hard):
            if existing_limit != resource.RLIM_INFINITY:
                cpu_ceiling = min(cpu_ceiling, existing_limit)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_ceiling, cpu_ceiling))
        used = 0
        for event in events:
            value = handler(event)
            _preflight_result(value, remaining=[max_result_bytes], nodes=[0], depth=0)
            encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False, allow_nan=False)
            used += len(encoded.encode("utf-8"))
            if used > max_result_bytes:
                connection.send(("result_limit", len(outputs), "handler output exceeds result budget"))
                return
            outputs.append(json.loads(encoded))
            # Lock-free shared integer: written only after an event result is
            # fully validated and appended; parent reads it after worker exit.
            processed_count.value = len(outputs)
        connection.send(("ok", outputs, None))
    except _ResultLimitError as exc:
        connection.send(("result_limit", len(outputs), str(exc)[:512]))
    except BaseException as exc:
        connection.send(("handler_error", len(outputs), f"{type(exc).__name__}: {exc}"[:512]))
    finally:
        connection.close()


def _stop_process(process: BaseProcess) -> None:
    process.terminate()
    process.join(timeout=0.05)
    if process.is_alive():
        process.kill()
        process.join(timeout=0.05)


def _preflight_result(value: Any, *, remaining: list[int], nodes: list[int], depth: int) -> None:
    nodes[0] += 1
    if nodes[0] > 4096 or depth > 8:
        raise _ResultLimitError("handler result exceeds complexity limit")
    if value is None:
        size = 4
    elif type(value) is bool:
        size = 4 if value else 5
    elif type(value) is int:
        if value.bit_length() > remaining[0] * 4:
            raise _ResultLimitError("handler result exceeds byte limit")
        size = max(1, math.ceil(value.bit_length() * math.log10(2))) + (1 if value < 0 else 0)
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("handler result numbers must be finite")
        size = len(json.dumps(value))
    elif type(value) is str:
        if len(value) > remaining[0]:
            raise _ResultLimitError("handler result exceeds byte limit")
        size = len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
    elif type(value) in (list, tuple):
        if len(value) > 4096:
            raise _ResultLimitError("handler result exceeds item limit")
        remaining[0] -= 2 + max(0, len(value) - 1)
        for item in value:
            _preflight_result(item, remaining=remaining, nodes=nodes, depth=depth + 1)
        return
    elif type(value) is dict:
        if len(value) > 4096:
            raise _ResultLimitError("handler result exceeds item limit")
        remaining[0] -= 2 + max(0, len(value) - 1)
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("handler result keys must be strings")
            _preflight_result(key, remaining=remaining, nodes=nodes, depth=depth + 1)
            remaining[0] -= 1
            _preflight_result(item, remaining=remaining, nodes=nodes, depth=depth + 1)
        return
    else:
        raise ValueError("handler results must be JSON-compatible")
    remaining[0] -= size
    if remaining[0] < 0:
        raise _ResultLimitError("handler result exceeds byte limit")


def run_bounded(events: Sequence[EventEnvelope], *,
                handler: Callable[[EventEnvelope], Any], limits: RunLimits,
                cancelled: Callable[[], bool] = lambda: False,
                clock: Callable[[], float] = time.monotonic) -> RunResult:
    """Run a pure batch handler in a killable worker within a wall-clock budget.

    Only an already-materialized list/tuple is accepted so a hostile or blocked
    iterator cannot escape the deadline. Handlers must be side-effect-free and
    must not spawn subprocesses; this runner is an isolation prototype, not a
    sandbox for untrusted native code.
    """
    started = clock()
    if type(events) not in (list, tuple):
        raise TypeError("events must be a pre-materialized list or tuple")
    if cancelled():
        return RunResult(0, "cancelled", max(0.0, clock() - started))
    selected = tuple(events[:limits.max_events])
    if any(not isinstance(event, EventEnvelope) for event in selected):
        raise TypeError("all events must be EventEnvelope instances")
    for event in selected:
        if cancelled():
            return RunResult(0, "cancelled", max(0.0, clock() - started))
        if clock() - started >= limits.max_seconds:
            return RunResult(0, "time_limit", max(0.0, clock() - started))
        if len(event.to_json().encode("utf-8")) > limits.max_event_bytes:
            return RunResult(0, "event_size_limit", max(0.0, clock() - started))
    if cancelled():
        return RunResult(0, "cancelled", max(0.0, clock() - started))
    if clock() - started >= limits.max_seconds:
        return RunResult(0, "time_limit", max(0.0, clock() - started))
    if not selected:
        return RunResult(0, "input_exhausted", max(0.0, clock() - started))

    methods = multiprocessing.get_all_start_methods()
    if "fork" not in methods:
        raise RuntimeError("bounded handler execution requires Linux fork support")
    if not Path("/proc/self/statm").is_file():
        raise RuntimeError("bounded handler execution requires Linux /proc/self/statm")
    context = multiprocessing.get_context("fork")
    processed_count = context.RawValue("i", 0)
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_run_handler,
                              args=(selected, handler, limits.max_result_bytes,
                                    limits.max_memory_bytes, limits.max_seconds,
                                    processed_count, child),
                              daemon=True)
    process.start()
    child.close()
    reason: str | None = None
    message: tuple[str, Any, Any] | None = None
    try:
        while reason is None and message is None:
            if cancelled():
                reason = "cancelled"
                _stop_process(process)
                break
            remaining = limits.max_seconds - (clock() - started)
            if remaining <= 0:
                reason = "time_limit"
                _stop_process(process)
                break
            if parent.poll(timeout=min(0.01, remaining)):
                try:
                    # Drain while the child is alive; waiting for process exit
                    # first can deadlock when a valid result fills the pipe.
                    message = parent.recv()
                except EOFError:
                    message = None
                break
            if not process.is_alive():
                break
    finally:
        parent.close()
        if process.is_alive():
            _stop_process(process)
        process.join(timeout=0.05)

    elapsed = max(0.0, clock() - started)
    if reason is not None:
        return RunResult(int(processed_count.value), reason, elapsed)
    if message is None:
        return RunResult(int(processed_count.value), "handler_error", elapsed,
                         error=f"worker exited without result (exitcode={process.exitcode})")
    status, data, error = message
    if status == "handler_error":
        return RunResult(int(data), status, elapsed, error=str(error))
    if status == "result_limit":
        return RunResult(int(data), status, elapsed, error=str(error))
    processed = len(data)
    stop_reason = "event_limit" if len(events) > limits.max_events else "input_exhausted"
    return RunResult(processed, stop_reason, elapsed, tuple(data))
