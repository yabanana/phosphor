#!/usr/bin/env python3
"""Tests for tools/heavy_lock.py (no GPU: the GPU lock file is a temp file)."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heavy_lock.py")
PY = sys.executable


def wait_until(cond, timeout=10.0, step=0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(step)
    return False


class HeavyLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "locks")
        self.gpu = os.path.join(self.tmp.name, "gpu.lock")
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        self.tmp.cleanup()

    def flag(self, name):
        return os.path.join(self.tmp.name, name)

    def holding_cmd(self, flag):
        """Child that runs until FLAG exists (or its parent, the lock runner, is gone)."""
        return ["sh", "-c", 'while [ ! -e "%s" ] && kill -0 $PPID 2>/dev/null; do sleep 0.05; done' % flag]

    def start(self, weight, holder, cmd, extra=(), env=None):
        args = [PY, "-I", TOOL, "run", "--weight", str(weight), "--holder", holder, "--dir", self.dir,
                "--gpu-lock", self.gpu] + list(extra) + ["--"] + cmd
        e = dict(os.environ, **(env or {}))
        p = subprocess.Popen(args, env=e, stderr=subprocess.DEVNULL)
        self.procs.append(p)
        return p

    def run_cli(self, weight, holder, cmd, extra=()):
        p = self.start(weight, holder, cmd, extra)
        p.wait(timeout=30)
        return p.returncode

    def status(self):
        out = subprocess.run([PY, "-I", TOOL, "status", "--dir", self.dir], capture_output=True, text=True, check=True)
        return json.loads(out.stdout)

    def holders(self):
        return sorted(h["holder"] or "" for h in self.status()["holders"])

    def log(self):
        path = os.path.join(self.dir, "log.jsonl")
        if not os.path.exists(path):
            return []
        return [json.loads(line) for line in open(path)]

    def test_status_while_a_holder_file_is_being_written(self):
        # The race found by the D6 binding rerun: status read a holder file that its owner had created and locked but not
        # yet written, and returned an entry without "holder" (KeyError in callers). Reproduce that state exactly.
        import fcntl
        subprocess.run([PY, "-I", TOOL, "status", "--dir", self.dir], capture_output=True, check=True)   # creates the dirs
        path = os.path.join(self.dir, "holders", "w1-424242.json")
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            entries = self.status()["holders"]
            self.assertEqual(len(entries), 1)
            self.assertIsNone(entries[0]["holder"])
            self.assertTrue(entries[0]["publishing"])
            self.assertEqual((entries[0]["weight"], entries[0]["runner_pid"]), (1, 424242))
        finally:
            os.close(fd)

    def test_two_weight1_concurrent_third_waits(self):
        fa, fb, fc = self.flag("a"), self.flag("b"), self.flag("c")
        self.start(1, "A", self.holding_cmd(fa))
        self.start(1, "B", self.holding_cmd(fb))
        self.assertTrue(wait_until(lambda: self.holders() == ["A", "B"]))
        self.assertEqual(self.status()["slots_used"], 2)
        c = self.start(1, "C", self.holding_cmd(fc))
        time.sleep(0.5)
        self.assertIsNone(c.poll())
        self.assertEqual(self.holders(), ["A", "B"])          # C is waiting
        self.assertEqual(self.run_cli(1, "D", ["true"], ["--try"]), 4)
        open(fa, "w").close()                                  # A finishes -> C gets the slot
        self.assertTrue(wait_until(lambda: self.holders() == ["B", "C"]))
        open(fb, "w").close()
        open(fc, "w").close()
        self.assertEqual(c.wait(timeout=10), 0)

    def test_weight2_waits_for_both_and_blocks_new_weight1(self):
        fa, fb, fw, fc = self.flag("a"), self.flag("b"), self.flag("w"), self.flag("c")
        self.start(1, "A", self.holding_cmd(fa))
        self.start(1, "B", self.holding_cmd(fb))
        self.assertTrue(wait_until(lambda: self.holders() == ["A", "B"]))
        w = self.start(2, "W", self.holding_cmd(fw))
        self.assertTrue(wait_until(lambda: len(self.status()["pending"]) == 1))
        c = self.start(1, "C", self.holding_cmd(fc))
        open(fa, "w").close()                                  # one slot is free, but W is pending
        self.assertTrue(wait_until(lambda: self.holders() == ["B"]))
        time.sleep(0.6)
        self.assertEqual(self.holders(), ["B"])                # C did not slip in, W not yet running
        self.assertIsNone(w.poll())
        # while W waits holding slot0, try-mode weight 1 is refused too
        self.assertEqual(self.run_cli(1, "T", ["true"], ["--try"]), 4)
        open(fb, "w").close()
        self.assertTrue(wait_until(lambda: self.holders() == ["W"]))
        self.assertEqual(self.status()["slots_used"], 2)
        # a weight-2 holder holds the GPU lock file: old tools see the GPU busy
        fd = os.open(self.gpu, os.O_RDWR | os.O_CREAT)
        try:
            with self.assertRaises(OSError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        self.assertEqual(self.run_cli(2, "T2", ["true"], ["--try"]), 4)
        open(fw, "w").close()
        self.assertTrue(wait_until(lambda: self.holders() == ["C"]))
        open(fc, "w").close()
        self.assertEqual(c.wait(timeout=10), 0)
        order = [r["holder"] for r in self.log() if r["event"] == "acquired"]
        self.assertLess(order.index("W"), order.index("C"))
        # after everything the GPU lock is free again
        fd = os.open(self.gpu, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)

    def test_status_survives_a_marker_dropped_after_the_lock_test(self):
        # W10-R2: the owner unlinks its pending marker when it acquires; status must not reopen it by name
        import importlib.util
        spec = importlib.util.spec_from_file_location("heavy_lock_under_test", TOOL)
        hl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hl)
        d = hl.lock_dir(self.dir)
        marker = os.path.join(d, "pending", "4242.json")
        with open(marker, "w") as f:
            f.write(json.dumps({"pid": 4242, "holder": "W"}))

        def held_then_dropped(fd, shared=False):
            os.unlink(marker)                 # the owner held the lock at the test, then acquired and dropped it
            return False
        hl.try_flock = held_then_dropped
        self.assertEqual([p.get("holder") for p in hl.live_pending(d)], ["W"])

    def test_try_busy_returns_4_and_free_returns_child_code(self):
        self.assertEqual(self.run_cli(1, "free", ["sh", "-c", "exit 7"], ["--try"]), 7)
        fa = self.flag("a")
        self.start(2, "W", self.holding_cmd(fa))
        self.assertTrue(wait_until(lambda: self.holders() == ["W"]))
        self.assertEqual(self.run_cli(1, "X", ["true"], ["--try"]), 4)
        self.assertEqual(self.run_cli(1, "X", ["true"], ["--timeout", "0.4"]), 4)
        open(fa, "w").close()

    def test_environment_and_log_lines(self):
        out = os.path.join(self.tmp.name, "env.txt")
        rc = self.run_cli(1, "envtest", ["sh", "-c", 'echo "$F16_HEAVY_LOCK_HOLDER|$F16_HEAVY_LOCK_WEIGHT|$F16_HEAVY_LOCK_ACQUIRED_UTC" > "%s"' % out])
        self.assertEqual(rc, 0)
        holder, weight, acquired = open(out).read().strip().split("|")
        self.assertEqual((holder, weight), ("envtest", "1"))
        recs = self.log()
        self.assertEqual([r["event"] for r in recs], ["acquired", "released"])
        for r in recs:
            for key in ("holder", "weight", "pid", "cmd", "acquired_utc", "event", "runner_pid"):
                self.assertIn(key, r)
            self.assertEqual(r["acquired_utc"], acquired)
        self.assertEqual(recs[0]["pid"], recs[1]["pid"])
        self.assertIn("released_utc", recs[1])
        self.assertEqual(recs[1]["exit"], 0)
        self.assertEqual(recs[0]["cmd"][0], "sh")
        self.assertEqual(self.run_cli(1, "fail", ["sh", "-c", "exit 3"]), 3)
        self.assertEqual(self.log()[-1]["exit"], 3)

    def test_killed_child_and_killed_runner_release_slots(self):
        fa = self.flag("a")
        a = self.start(2, "A", self.holding_cmd(fa))
        self.assertTrue(wait_until(lambda: self.holders() == ["A"]))
        child = self.status()["holders"][0]["child_pid"]
        os.kill(child, signal.SIGKILL)
        self.assertEqual(a.wait(timeout=10), 137)
        self.assertEqual(self.holders(), [])
        self.assertEqual(self.run_cli(2, "again", ["true"], ["--try"]), 0)
        # killing the runner itself (flock dies with the process)
        b = self.start(1, "B", self.holding_cmd(fa))
        self.assertTrue(wait_until(lambda: self.holders() == ["B"]))
        child = self.status()["holders"][0]["child_pid"]
        b.kill()
        b.wait()
        os.kill(child, signal.SIGKILL)                         # orphan cleanup
        self.assertTrue(wait_until(lambda: self.holders() == []))
        self.assertEqual(self.run_cli(2, "after-runner-kill", ["true"], ["--try"]), 0)

    def test_sigterm_is_forwarded_and_releases(self):
        a = self.start(1, "A", self.holding_cmd(self.flag("never")))
        self.assertTrue(wait_until(lambda: self.holders() == ["A"]))
        a.send_signal(signal.SIGTERM)
        self.assertEqual(a.wait(timeout=10), 128 + 15)
        self.assertEqual(self.holders(), [])

    def test_two_weight2_in_global_order_do_not_deadlock(self):
        env = {"F16_HEAVY_LOCK_TEST_DELAY": "0.8"}
        a = self.start(2, "A", ["true"], ["--timeout", "20"], env)
        b = self.start(2, "B", ["true"], ["--timeout", "20"], env)
        self.assertEqual((a.wait(timeout=30), b.wait(timeout=30)), (0, 0))

    def test_negative_control_broken_order_deadlocks(self):
        # B takes slot1 then slot0 (test-only switch); with a pause after the first slot both
        # hold one slot and wait for the other.  Only a timeout can end that: the one whose
        # deadline comes first exits 4 and frees its slot (the other then finishes).  In the
        # correct-order test above the same timings never time out.
        t0 = time.monotonic()
        a = self.start(2, "A", ["true"], ["--timeout", "3"], {"F16_HEAVY_LOCK_TEST_DELAY": "1.0"})
        b = self.start(2, "B", ["true"], ["--timeout", "6"],
                       {"F16_HEAVY_LOCK_TEST_DELAY": "1.0", "F16_HEAVY_LOCK_TEST_BROKEN_ORDER": "1"})
        codes = (a.wait(timeout=30), b.wait(timeout=30))
        self.assertEqual(codes[0], 4)                          # A deadlocked until its timeout
        self.assertGreaterEqual(time.monotonic() - t0, 2.9)
        self.assertEqual(codes[1], 0)                          # B only proceeded once A gave up
        self.assertEqual(self.holders(), [])
        self.assertEqual(self.run_cli(2, "later", ["true"], ["--try"]), 0)


if __name__ == "__main__":
    unittest.main()
