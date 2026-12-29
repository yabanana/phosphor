#!/usr/bin/env python3
"""Tests for tools/gpu_lock.py (01a).  No GPU: the lock file is a temporary path (F16_GPU_LOCK_FILE) and the process
list comes from a file (F16_GPU_LOCK_PS_FILE, test-only).  Nothing here touches /tmp/phosphor-gpu-verification.lock."""
import fcntl
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_lock  # noqa: E402

TOOL = Path(__file__).resolve().parent / "gpu_lock.py"
CLEAN = (*gpu_lock.HELD, "F16_HEAVY_LOCK_HOLDER", "F16_GPU_LOCK_PS_FILE", "F16_GPU_LOCK_FILE")


def clean_env(lockfile, ps_file=None, weight=None):
    env = dict(os.environ)
    for key in CLEAN:
        env.pop(key, None)
    env["F16_GPU_LOCK_FILE"] = str(lockfile)
    env["F16_GPU_LOCK_POLL"] = "0.05"
    if ps_file is not None:
        env["F16_GPU_LOCK_PS_FILE"] = str(ps_file)
    if weight is not None:
        env["F16_HEAVY_LOCK_WEIGHT"] = str(weight)
    return env


class GpuLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lock = Path(self.tmp.name) / "gpu.lock"
        self.ps = Path(self.tmp.name) / "ps.txt"
        self.ps.write_text("")
        self.holder = None

    def tearDown(self):
        if self.holder is not None:
            self.holder.close()
        self.tmp.cleanup()

    def hold_file(self):
        """A fake holder of the temporary lock file (flock on its own open file description)."""
        self.holder = open(self.lock, "a+")
        fcntl.flock(self.holder, fcntl.LOCK_EX)

    def release_file(self):
        fcntl.flock(self.holder, fcntl.LOCK_UN)

    def env(self, **kw):
        return mock.patch.dict(os.environ, clean_env(self.lock, self.ps, **kw), clear=True)

    def test_nonblocking_hold_when_free_then_released(self):
        with self.env():
            with gpu_lock.hold(blocking=False):
                pass
        other = open(self.lock, "a+")
        try:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            other.close()

    def test_nonblocking_hold_raises_when_file_held(self):
        self.hold_file()
        with self.env():
            with self.assertRaises(gpu_lock.GpuBusy):
                with gpu_lock.hold(blocking=False):
                    pass

    def test_blocking_hold_waits_for_the_holder(self):
        self.hold_file()
        threading.Timer(0.4, self.release_file).start()
        start = time.monotonic()
        with self.env():
            with gpu_lock.hold(blocking=True):
                pass
        self.assertGreaterEqual(time.monotonic() - start, 0.3)

    def test_weight_two_takes_no_flock(self):
        self.hold_file()
        with self.env(weight=2):
            with gpu_lock.hold(blocking=False):
                pass

    def test_a_build_slot_above_does_not_hold_the_gpu(self):
        self.hold_file()
        with self.env(weight=1), self.assertRaises(gpu_lock.GpuBusy):
            with gpu_lock.hold(blocking=False):
                pass

    def test_gpu_process_makes_nonblocking_hold_busy_also_under_weight_two(self):
        self.ps.write_text("4242 1 /somewhere/phosphor\n")
        for weight in (None, 2):
            with self.env(weight=weight):
                with self.assertRaises(gpu_lock.GpuBusy):
                    with gpu_lock.hold(blocking=False):
                        pass

    def test_blocking_hold_waits_for_gpu_process_to_end(self):
        self.ps.write_text("4242 1 /somewhere/soc_bench\n")
        threading.Timer(0.4, lambda: self.ps.write_text("")).start()
        start = time.monotonic()
        with self.env(weight=2):
            with gpu_lock.hold(blocking=True):
                pass
        self.assertGreaterEqual(time.monotonic() - start, 0.3)

    def test_process_listing_excludes_own_tree_only(self):
        me = 500
        ps = "\n".join([
            "100 1 /sbin/launchd",
            f"{me} 100 python3",
            f"501 {me} /build/phosphor",         # child
            "502 501 /build/f15_spike",          # grandchild
            "900 1 /build/phosphor",             # unrelated
            "901 900 /build/soc_bench",          # unrelated child
            "902 1 /usr/bin/sleep",
        ])
        found = gpu_lock.running_gpu_processes(ps_output=ps, own_pid=me)
        self.assertEqual(sorted(found), ["900:phosphor", "901:soc_bench"])

    def test_process_listing_excludes_ancestors(self):
        me = 500
        ps = f"100 1 /x/phosphor\n{me} 100 python3\n"
        self.assertEqual(gpu_lock.running_gpu_processes(ps_output=ps, own_pid=me), [])

    def test_pattern_matches_whole_names_only(self):
        ps = "10 1 /a/phosphor\n11 1 /a/soc_bench\n12 1 /a/f9_spike\n13 1 /a/f16_spike\n14 1 /a/phosphor_helper\n15 1 /a/other\n16 1 /a/barrier_spike\n"
        names = sorted(item.split(":")[1] for item in gpu_lock.running_gpu_processes(ps_output=ps, own_pid=999))
        self.assertEqual(names, ["barrier_spike", "f16_spike", "f9_spike", "phosphor", "soc_bench"])

    def test_require_idle_names_the_processes(self):
        with self.env():
            gpu_lock.require_idle()
            self.ps.write_text("4242 1 /somewhere/phosphor\n4343 1 /somewhere/f9_spike\n")
            with self.assertRaisesRegex(gpu_lock.GpuBusy, "^other GPU jobs are running: 4242:phosphor, 4343:f9_spike$"):
                gpu_lock.require_idle()

    def run_tool(self, args, **kw):
        return subprocess.run([sys.executable, "-I", str(TOOL)] + args, capture_output=True, text=True, timeout=60, **kw)

    def test_command_form_runs_and_returns_the_exit_code(self):
        done = self.run_tool([sys.executable, "-I", "-c", "raise SystemExit(3)"], env=clean_env(self.lock, self.ps))
        self.assertEqual(done.returncode, 3)

    def test_command_form_usage_and_missing_command(self):
        env = clean_env(self.lock, self.ps)
        self.assertEqual(self.run_tool([], env=env).returncode, 2)
        self.assertEqual(self.run_tool(["/nonexistent/f16-no-such-command"], env=env).returncode, 127)

    def test_command_form_weight_two_runs_with_the_file_held(self):
        self.hold_file()
        done = self.run_tool([sys.executable, "-I", "-c", "raise SystemExit(0)"], env=clean_env(self.lock, self.ps, weight=2))
        self.assertEqual(done.returncode, 0)

    def test_a_command_below_the_command_form_takes_no_second_flock(self):
        inner = "import sys; sys.path.insert(0, sys.argv[1]); import gpu_lock\nwith gpu_lock.hold(blocking=False): print('held')"
        done = self.run_tool([sys.executable, "-I", "-c", inner, str(TOOL.parent)], env=clean_env(self.lock, self.ps))
        self.assertEqual((done.returncode, done.stdout), (0, "held\n"), done.stderr)

    def test_a_nested_hold_and_a_child_take_no_second_flock_until_the_hold_ends(self):
        inner = "import sys; sys.path.insert(0, sys.argv[1]); import gpu_lock\nwith gpu_lock.hold(blocking=False): print('held')"
        child = [sys.executable, "-I", "-c", inner, str(TOOL.parent)]
        with self.env():
            with gpu_lock.hold(blocking=False):
                with gpu_lock.hold(blocking=False):
                    pass
                done = subprocess.run(child, capture_output=True, text=True, timeout=60)
            self.assertEqual((done.returncode, done.stdout), (0, "held\n"), done.stderr)
            self.hold_file()
            with self.assertRaises(gpu_lock.GpuBusy):
                with gpu_lock.hold(blocking=False):
                    pass

    def test_command_form_blocks_until_the_file_is_released(self):
        self.hold_file()
        proc = subprocess.Popen([sys.executable, "-I", str(TOOL), sys.executable, "-I", "-c", "raise SystemExit(0)"],
                                env=clean_env(self.lock, self.ps), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            time.sleep(0.6)
            self.assertIsNone(proc.poll(), "the command form must wait for the held lock")
            self.release_file()
            self.assertEqual(proc.wait(timeout=30), 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    unittest.main()
