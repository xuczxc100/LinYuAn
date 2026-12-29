#!/usr/bin/env python3
"""Run one command in a locked-down, offline container.

No host path is writable from inside. The only output channel is stdout/stderr,
which the supervisor reads with a hard byte cap. This is infrastructure for
Exploratory runs; it is not an M6 acceptance claim.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import uuid

IMAGE = "lyacore-sandbox:cpu"
GRACE_SECONDS = 15  # in-container watchdog fires this long after the supervisor's limit
FORBIDDEN_SOURCES = ("/", "/root", "/home", "/etc", "/run", "/var/run", "/proc", "/sys", "/dev")


@dataclasses.dataclass(frozen=True)
class Limits:
    memory_mb: int = 2048
    cpus: float = 1.0
    pids: int = 64
    tmp_mb: int = 64
    wall_seconds: float = 600.0
    output_bytes: int = 8 * 1024 * 1024


@dataclasses.dataclass(frozen=True)
class Result:
    status: str  # ok | failed | timeout | output_limit | oom | runner_error
    exit_code: int
    stdout: bytes
    stderr: bytes
    image_id: str
    argv: tuple[str, ...]
    inspect: dict
    seconds: float


def image_id(image: str = IMAGE) -> str:
    return subprocess.run(
        ["docker", "image", "inspect", "-f", "{{.Id}}", image],
        check=True, capture_output=True, text=True, timeout=30,
    ).stdout.strip()


def build_argv(name: str, image: str, command: list[str], mounts: list[tuple[str, str]],
               limits: Limits) -> list[str]:
    argv = [
        "docker", "create", "--name", name, "--pull", "never",
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--user", "65534:65534",
        "--memory", f"{limits.memory_mb}m", "--memory-swap", f"{limits.memory_mb}m",
        "--cpus", str(limits.cpus), "--pids-limit", str(limits.pids),
        "--ipc", "private", "--log-driver", "none",
        "--entrypoint", "timeout",
        "--tmpfs", f"/tmp:rw,noexec,nosuid,nodev,size={limits.tmp_mb}m",
    ]
    for source, target in mounts:
        if "," in source or "," in target:
            raise ValueError("mount paths must not contain commas")
        resolved = os.path.realpath(source)
        if resolved in FORBIDDEN_SOURCES or resolved.endswith("docker.sock"):
            raise ValueError(f"refusing to mount {source}")
        argv += ["--mount", f"type=bind,source={source},target={target},readonly"]
    return argv + [image, "-s", "KILL", str(limits.wall_seconds + GRACE_SECONDS), *command]


def run(command: list[str], mounts: list[tuple[str, str]] = (), limits: Limits = Limits(),
        image: str = IMAGE, name: str | None = None,
        stream_dir: pathlib.Path | None = None) -> Result:
    pinned = image_id(image)
    name = name or f"lyacore-run-{uuid.uuid4().hex[:12]}"
    argv = build_argv(name, pinned, command, list(mounts), limits)
    buffers = {"out": bytearray(), "err": bytearray()}
    lock = threading.Lock()
    overflow = threading.Event()
    sinks = {}
    if stream_dir is not None:
        stream_dir.mkdir(parents=True)  # never overwrite earlier evidence
        sinks = {"out": open(stream_dir / "stdout", "wb"), "err": open(stream_dir / "stderr", "wb")}

    def drain(stream, key):
        while chunk := stream.read1(65536):
            with lock:
                room = limits.output_bytes - sum(map(len, buffers.values()))
                kept = chunk[: max(room, 0)]
                buffers[key] += kept
                if key in sinks:
                    sinks[key].write(kept)
                    sinks[key].flush()
            if len(chunk) > room:
                overflow.set()

    created = False
    process = None
    try:
        subprocess.run(argv, check=True, capture_output=True, timeout=60)
        created = True
        started = time.monotonic()
        process = subprocess.Popen(["docker", "start", "-a", name],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threads = [threading.Thread(target=drain, args=(process.stdout, "out"), daemon=True),
                   threading.Thread(target=drain, args=(process.stderr, "err"), daemon=True)]
        for thread in threads:
            thread.start()
        timed_out = False
        while process.poll() is None:
            timed_out = time.monotonic() - started > limits.wall_seconds
            if timed_out or overflow.is_set():
                subprocess.run(["docker", "kill", name], capture_output=True, timeout=30)
                break
            time.sleep(0.05)
        process.wait(timeout=60)
        for thread in threads:
            thread.join(timeout=30)
        drained = not any(thread.is_alive() for thread in threads)
        seconds = time.monotonic() - started
        inspect = json.loads(subprocess.run(
            ["docker", "inspect", name], check=True, capture_output=True, timeout=30).stdout)[0]
        state = inspect["State"]
        if overflow.is_set():
            status = "output_limit"
        elif timed_out or (state["ExitCode"] != 0 and seconds >= limits.wall_seconds):
            status = "timeout"
        elif (state["Status"] != "exited" or process.returncode != state["ExitCode"]
              or not drained):
            status = "runner_error"
        elif state["OOMKilled"]:
            status = "oom"
        else:
            status = "ok" if state["ExitCode"] == 0 else "failed"
        return Result(status, state["ExitCode"], bytes(buffers["out"]), bytes(buffers["err"]),
                      pinned, tuple(argv), inspect, seconds)
    finally:
        if process is not None:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
            process.stdout.close()
            process.stderr.close()
        for sink in sinks.values():
            sink.close()
        # Removes only the container created above, then confirms it is gone.
        removed = subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)
        if created and removed.returncode != 0:
            raise RuntimeError(f"container {name} was not removed: {removed.stderr!r}")


def _git(*args: str) -> str:
    root = pathlib.Path(__file__).resolve().parents[1]
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                          text=True, timeout=30).stdout.strip()


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mount", action="append", default=[], metavar="SRC:DST",
                        help="read-only bind mount")
    parser.add_argument("--wall-seconds", type=float, default=Limits.wall_seconds)
    parser.add_argument("--memory-mb", type=int, default=Limits.memory_mb)
    parser.add_argument("--cpus", type=float, default=Limits.cpus)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--name")
    parser.add_argument("--evidence", type=pathlib.Path, help="new directory for run evidence")
    parser.add_argument("--hash", action="append", default=[], type=pathlib.Path,
                        help="input file whose SHA-256 is recorded with the evidence")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    limits = Limits(wall_seconds=args.wall_seconds, memory_mb=args.memory_mb, cpus=args.cpus)
    provenance = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_status": _git("status", "--porcelain"),
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in args.hash},
    }
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, _interrupt)
    result = run(command, [tuple(m.split(":", 1)) for m in args.mount], limits,
                 image=args.image, name=args.name, stream_dir=args.evidence)
    record = {"status": result.status, "exit_code": result.exit_code,
              "image_id": result.image_id, "seconds": round(result.seconds, 2),
              "argv": result.argv, "limits": dataclasses.asdict(limits), **provenance}
    if args.evidence:
        (args.evidence / "run.json").write_text(
            json.dumps({**record, "inspect": result.inspect}, indent=2))
    sys.stdout.buffer.write(result.stdout)
    sys.stderr.buffer.write(result.stderr)
    print(json.dumps(record), file=sys.stderr)
    return 0 if result.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
