"""Negative tests for scripts/isolated_run.py. Skipped (never passed) without the image."""
import importlib.util
import pathlib
import subprocess
import sys
import unittest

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


if __name__ == "__main__":
    unittest.main()
