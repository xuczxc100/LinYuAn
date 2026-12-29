"""Negative tests for scripts/isolated_run.py. Skipped (never passed) without the image."""
import importlib.util
import pathlib
import signal
import subprocess
import sys
import threading
import time
import unittest
import uuid
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("isolated_run", ROOT / "scripts" / "isolated_run.py")
isolated = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = isolated
spec.loader.exec_module(isolated)


def available() -> bool:
    try:
        isolated.image_id()
    except (OSError, subprocess.SubprocessError):
        return False
    return True


@unittest.skipUnless(available(), "docker image lyacore-sandbox:cpu not available")
class IsolatedRunnerTests(unittest.TestCase):
    def py(self, code, mounts=(), **limits):
        return isolated.run(["python", "-c", code], mounts, isolated.Limits(**limits))

    def assert_denied(self, code, marker, mounts=()):
        result = self.py(code, mounts)
        self.assertEqual(result.status, "failed", result.stdout + result.stderr)
        self.assertIn(marker, result.stderr)

    def test_positive_control(self):
        result = self.py("import os, torch; print(os.getuid(), int(torch.ones(3).sum()))")
        self.assertEqual((result.status, result.stdout.split()), ("ok", [b"65534", b"3"]))

    def test_network_denied(self):
        self.assert_denied("import socket; socket.create_connection(('1.1.1.1', 53), 2)",
                           b"Network is unreachable")

    def test_rootfs_and_source_mount_are_read_only(self):
        self.assert_denied("open('/etc/x', 'w')", b"Read-only file system")
        self.assert_denied("open('/src/x', 'w')", b"Read-only file system",
                           [(str(ROOT / "src"), "/src")])

    def test_host_paths_absent_and_no_privileges(self):
        result = self.py(
            "import os; s=open('/proc/self/status').read();"
            "print(os.path.exists('/mnt/data'), os.path.exists('/var/run/docker.sock'));"
            "print([l.split()[1] for l in s.splitlines() if l.startswith(('CapEff','CapBnd','NoNewPrivs'))])")
        self.assertEqual(result.stdout.decode().split("\n")[:2],
                         ["False False", "['0000000000000000', '0000000000000000', '1']"])

    def test_tmp_cap(self):
        result = self.py("open('/tmp/x','wb').write(b'0'*(4<<20))", tmp_mb=2)
        self.assertEqual(result.status, "failed")
        self.assertIn(b"No space left", result.stderr)

    def test_output_cap(self):
        result = self.py("import sys\nwhile True: sys.stdout.write('x'*65536)",
                         output_bytes=4096, wall_seconds=30)
        self.assertEqual(result.status, "output_limit")
        self.assertLessEqual(len(result.stdout) + len(result.stderr), 4096)

    def test_wall_timeout(self):
        result = self.py("import time; time.sleep(60)", wall_seconds=2)
        self.assertEqual(result.status, "timeout")
        self.assertLess(result.seconds, 30)

    def test_memory_cap(self):
        result = self.py("x = bytearray(512 << 20)", memory_mb=128)
        self.assertEqual(result.status, "oom", (result.exit_code, result.stderr))

    def test_pids_cap(self):
        result = self.py(
            "import threading, time\n"
            "for _ in range(64): threading.Thread(target=time.sleep, args=(2,), daemon=True).start()",
            pids=16)
        self.assertEqual(result.status, "failed")
        self.assertIn(b"can't start new thread", result.stderr)

    def exists(self, name):
        listed = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^{name}$"],
                                check=True, capture_output=True, text=True)
        return bool(listed.stdout.strip())

    def test_lost_client_is_never_ok(self):
        real = subprocess.Popen

        def popen(argv, **kwargs):
            process = real(argv, **kwargs)
            if argv[:2] == ["docker", "start"]:
                threading.Timer(3, process.kill).start()
            return process

        name = f"lyacore-test-{uuid.uuid4().hex[:8]}"
        with mock.patch.object(isolated.subprocess, "Popen", popen):
            result = isolated.run(["python", "-c", "import time; time.sleep(20)"], name=name)
        self.assertEqual(result.status, "runner_error")
        self.assertFalse(self.exists(name))

    def test_sigterm_removes_container(self):
        name = f"lyacore-test-{uuid.uuid4().hex[:8]}"
        cli = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "isolated_run.py"), "--name", name,
             "--", "python", "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(200):
                if self.exists(name):
                    break
                time.sleep(0.1)
            self.assertTrue(self.exists(name))
            time.sleep(1)
            cli.send_signal(signal.SIGTERM)
            cli.wait(timeout=60)
        finally:
            cli.kill()
        self.assertFalse(self.exists(name))

    def test_in_container_watchdog_without_supervisor(self):
        name = f"lyacore-test-{uuid.uuid4().hex[:8]}"
        argv = isolated.build_argv(name, isolated.image_id(), ["sleep", "60"], [],
                                   isolated.Limits(wall_seconds=1))
        subprocess.run(argv, check=True, capture_output=True)
        try:
            subprocess.run(["docker", "start", name], check=True, capture_output=True)
            waited = subprocess.run(["docker", "wait", name], check=True, capture_output=True,
                                    text=True, timeout=40)
            self.assertNotEqual(waited.stdout.strip(), "0")
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)

    def test_containers_removed_after_success_and_timeout(self):
        for seconds, wall, status in ((0, 30, "ok"), (60, 2, "timeout")):
            name = f"lyacore-test-{uuid.uuid4().hex[:8]}"
            result = isolated.run(["sleep", str(seconds)], name=name,
                                  limits=isolated.Limits(wall_seconds=wall))
            self.assertEqual(result.status, status)
            self.assertFalse(self.exists(name))

    def test_cpu_limit_applied(self):
        result = isolated.run(["cat", "/sys/fs/cgroup/cpu.max"], limits=isolated.Limits(cpus=2))
        self.assertEqual(result.stdout.split(), [b"200000", b"100000"])

    def test_dangerous_mounts_refused(self):
        for source in ("/", "/root", "/var/run/docker.sock"):
            with self.assertRaises(ValueError):
                isolated.build_argv("x", "y", ["true"], [(source, "/m")], isolated.Limits())


if __name__ == "__main__":
    unittest.main()
