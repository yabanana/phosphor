#!/usr/bin/env python3
"""Tests for tools/gpu_process_watch.py and tools/f16_gpu_process_set.json (fake GPU processes only)."""
import datetime
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import importlib.util

TOOLS = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
WATCH = os.path.join(TOOLS, "gpu_process_watch.py")
LOCK = os.path.join(TOOLS, "heavy_lock.py")

spec = importlib.util.spec_from_file_location("gpu_process_watch", WATCH)
gpw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpw)


def wait_until(cond, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


class MatchTest(unittest.TestCase):
    def setUp(self):
        self.set = gpw.load_set()

    def m(self, comm, args):
        return gpw.match_process(comm, args, self.set)

    def test_binaries(self):
        for name in ("phosphor", "soc_bench", "barrier_spike", "timestamp_spike", "agx_link_stress", "f6_spike",
                     "something_spike"):
            self.assertTrue(self.m("/x/build/release/" + name, "./" + name + " --frames 3"), name)

    def test_scripts_and_runners(self):
        for line in ("/bin/bash tools/visual_check.sh build build/reference", "bash tools/archive_check.sh a b",
                     "/bin/bash ./tools/f16_exact.sh", "/bin/bash tools/f16_foo_check.sh",
                     "/usr/bin/env bash tools/hitch_check.sh", "python3 -I tools/metalfx_lifetime_check.py",
                     "python3 -I tools/f9_bench.py --x", "uv run --offline tools/f16_check.py --run",
                     "python3 tools/f16_clip_check.py --run", "python3 tools/f16_costs.py run --x",
                     "python3 tools/f15_stuff_check.py --run", "python3 tools/stbn_spectral_check.py"):
            self.assertTrue(self.m("/usr/bin/" + line.split()[0].split("/")[-1], line), line)

    def test_cpu_things_do_not_match(self):
        self.assertIsNone(self.m("/usr/bin/python3", "python3 -I tools/test_f15_check.py"))
        self.assertIsNone(self.m("/usr/bin/python3", "python3 -I tools/f16_check.py"))          # no --run
        self.assertIsNone(self.m("/usr/bin/python3", "python3 -I tools/f16_costs.py report"))
        self.assertIsNone(self.m("/usr/bin/python3", "python3 -I tools/foo_check.py"))
        self.assertIsNone(self.m("/usr/bin/cat", "cat tools/visual_check.sh"))
        self.assertIsNone(self.m("/usr/bin/rg", "rg phosphor tools"))
        self.assertIsNone(self.m("/x/phosphor_tests", "phosphor_tests"))
        self.assertIsNone(self.m("/usr/bin/shellcheck", "shellcheck tools/f16_build.sh"))

    def test_ips_names(self):
        self.assertTrue(gpw.ips_name_matches("phosphor-2026-11-20-101010.ips", self.set))
        self.assertTrue(gpw.ips_name_matches("soc_bench-2026-11-20-101010.ips", self.set))
        self.assertFalse(gpw.ips_name_matches("Safari-2026-11-20-101010.ips", self.set))

    def test_set_names_real_binaries(self):
        import re
        text = open(os.path.join(TOOLS, "..", "CMakeLists.txt")).read()
        names = re.findall(r"add_executable\((\w+)", text) + re.findall(r"add_executable\((\w+)", open(
            os.path.join(TOOLS, "..", "cmake", "App.cmake")).read() if os.path.exists(
            os.path.join(TOOLS, "..", "cmake", "App.cmake")) else "")
        gpu = [n for n in names if n in ("phosphor", "soc_bench", "agx_link_stress", "barrier_spike",
                                          "timestamp_spike") or n.endswith("_spike")]
        for n in gpu:
            self.assertTrue(gpw.binary_name_matches(n, self.set), n)


class ConfirmOffendersTest(unittest.TestCase):
    """The second lock read after `ps` (the runner that acquired between the poll's two reads)."""

    CAND = [{"pid": 900, "lstart": "x", "chain": [900, 850, 800, 1]}, {"pid": 901, "lstart": "y", "chain": [901, 1]}]

    def test_runner_seen_only_by_the_late_read_exempts_its_descendant(self):
        calls = []
        kept = gpw.confirm_offenders(self.CAND, lambda: calls.append(1) or [800])
        self.assertEqual([p["pid"] for p in kept], [901])
        self.assertEqual(len(calls), 1)

    def test_control_without_a_late_runner_every_candidate_is_kept(self):
        self.assertEqual([p["pid"] for p in gpw.confirm_offenders(self.CAND, lambda: [])], [900, 901])
        self.assertEqual([p["pid"] for p in gpw.confirm_offenders(self.CAND, lambda: [777])], [900, 901])

    def test_no_candidate_no_second_lock_read(self):
        calls = []
        self.assertEqual(gpw.confirm_offenders([], lambda: calls.append(1) or [800]), [])
        self.assertEqual(calls, [])


class WatchProcessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        # A name of this test process only: every watch scans the whole machine, and the same test running at the same
        # time in another worktree (a writer's ready run) starts fakes too; with one shared name they were recorded here.
        self.fake_name = "f16-fake-gpu-%d" % os.getpid()
        self.fake = os.path.join(t, self.fake_name)
        os.symlink("/bin/sleep", self.fake)                  # exec keeps the symlink name as comm
        self.set = os.path.join(t, "set.json")
        json.dump({"binaries": [self.fake_name], "binary_globs": [], "interpreters": [], "scripts": []},
                  open(self.set, "w"))
        self.lockdir = os.path.join(t, "locks")
        self.gpulock = os.path.join(t, "gpu.lock")
        self.out = os.path.join(t, "watch.jsonl")
        self.procs = []

    def tearDown(self):
        subprocess.run([PY, "-I", WATCH, "stop", "--out", self.out], capture_output=True)
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        self.tmp.cleanup()

    def start_watch(self, test_delay=None):
        env = dict(os.environ)
        if test_delay is not None:
            env["F16_GPU_WATCH_TEST_DELAY"] = str(test_delay)
        r = subprocess.run([PY, "-I", WATCH, "start", "--out", self.out, "--interval", "0.2", "--set", self.set,
                            "--lock-dir", self.lockdir], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)

    def offenders(self):
        return [r for r in gpw.read_records(self.out) if r["kind"] == "offender"]

    def heavy(self, weight, cmd):
        p = subprocess.Popen([PY, "-I", LOCK, "run", "--weight", str(weight), "--holder", "t", "--dir", self.lockdir,
                              "--gpu-lock", self.gpulock, "--"] + cmd)
        self.procs.append(p)
        return p

    def test_unlocked_fake_is_recorded_negative_control(self):
        self.start_watch()
        p = subprocess.Popen([self.fake, "20"])
        self.procs.append(p)
        self.assertTrue(wait_until(lambda: any(o["pid"] == p.pid for o in self.offenders())))
        rec = [o for o in self.offenders() if o["pid"] == p.pid][0]
        self.assertEqual(rec["match"], "binary:" + self.fake_name)
        # report: exit 1 and the record listed
        now = gpw.utc_now()
        r = subprocess.run([PY, "-I", WATCH, "report", "--since", "2020-01-01T00:00:00Z", "--until", now, self.out],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn(p.pid, [o["pid"] for o in json.loads(r.stdout)])
        # outside the interval: clean
        r = subprocess.run([PY, "-I", WATCH, "report", "--since", "2020-01-01T00:00:00Z",
                            "--until", "2020-01-02T00:00:00Z", self.out], capture_output=True, text=True)
        self.assertEqual((r.returncode, json.loads(r.stdout)), (0, []))

    def test_another_instances_fake_is_not_recorded(self):
        # The fake of the same test running elsewhere (another worktree's ctest) has another process id in its name.
        other = os.path.join(self.tmp.name, "f16-fake-gpu-0")
        os.symlink("/bin/sleep", other)
        self.start_watch()
        p = subprocess.Popen([other, "2"])
        self.procs.append(p)
        mine = subprocess.Popen([self.fake, "2"])                 # control: this instance's own unlocked fake IS recorded
        self.procs.append(mine)
        self.assertTrue(wait_until(lambda: any(o["pid"] == mine.pid for o in self.offenders())))
        self.assertNotIn(p.pid, [o["pid"] for o in self.offenders()])

    def test_runner_acquiring_between_the_two_reads_is_not_recorded(self):
        # The watch sleeps 0.6 s between its first lock read and its ps (test hook), so a runner that starts now very
        # likely acquires inside that window; the second lock read after ps must exempt its child.  (Without the second
        # read this recorded the fake in most runs: the control is in the commit message.)
        self.start_watch(test_delay=0.6)
        for _ in range(3):
            h = self.heavy(2, ["sh", "-c", '%s 1 & wait' % self.fake])
            h.wait(timeout=20)
            time.sleep(0.3)
        time.sleep(1.0)
        self.assertEqual(self.offenders(), [])

    def test_fake_under_weight2_holder_is_not_recorded(self):
        self.start_watch()
        h = self.heavy(2, ["sh", "-c", '%s 3 & wait' % self.fake])     # grandchild of the runner
        self.assertTrue(wait_until(lambda: any(
            self.fake_name in l for l in subprocess.run(["ps", "-axo", "args="], capture_output=True,
                                                         text=True).stdout.splitlines())))
        time.sleep(1.2)                                        # several polls
        self.assertEqual(self.offenders(), [])
        h.wait(timeout=20)
        # the same under a weight-1 holder IS recorded (only weight 2 is exempt)
        h2 = self.heavy(1, [self.fake, "20"])
        self.assertTrue(wait_until(lambda: len(self.offenders()) == 1))
        h2.terminate()

    def test_stop_and_heartbeat_coverage(self):
        self.start_watch()
        t0 = gpw.utc_now()
        time.sleep(0.4)
        r = subprocess.run([PY, "-I", WATCH, "stop", "--out", self.out])
        self.assertEqual(r.returncode, 0)
        recs = gpw.read_records(self.out)
        self.assertTrue(recs[-1].get("stopped"))
        self.assertIsNone(gpw.coverage_failure(self.out, t0, gpw.utc_now()))
        far = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.assertIsNotNone(gpw.coverage_failure(self.out, t0, far))        # watch ended long before
        self.assertIsNotNone(gpw.coverage_failure(self.out + ".missing", t0, far))


class F16BackendEntryTest(unittest.TestCase):
    """Brief 22b: the activation / absence backends (wrapper and the Python process it execs) are GPU processes; their unit tests are not."""

    def test_backends_match_tests_do_not(self):
        gset = gpw.load_set(os.path.join(os.path.dirname(os.path.abspath(__file__)), "f16_gpu_process_set.json"))
        for stem in ("f16_activation_gate", "f16_absence"):
            self.assertIsNotNone(gpw.match_process("zsh", f"zsh tools/{stem}.sh", gset))   # the battery's 0.3 prep form
            self.assertIsNotNone(gpw.match_process("zsh", f"/bin/zsh /repo/tools/{stem}.sh /w/build/phosphor /tmp/o rig", gset))
            self.assertIsNotNone(gpw.match_process("python3", f"/usr/bin/python3 -I /repo/tools/{stem}.py /w/build/phosphor /tmp/o rig", gset))
            self.assertIsNone(gpw.match_process("python3", f"/usr/bin/python3 -I /repo/tools/test_{stem}.py", gset))   # control


class F16BandEntryTest(unittest.TestCase):
    """Wave 1: f16_band.py counts as a GPU process only when an arm is a real GPU binary."""

    def test_fake_arms_do_not_match_real_arms_do(self):
        gset = gpw.load_set(os.path.join(os.path.dirname(os.path.abspath(__file__)), "f16_gpu_process_set.json"))
        py = "/usr/bin/python3 -I /repo/tools/f16_band.py"
        fake = py + " run --out /tmp/o --arm a=/tmp/x/fake_a --arm b=/tmp/x/fake_b --rest 0"
        real = py + " run --out /tmp/o --arm base=/w/build/release/phosphor --arm cost=/w/build/release/phosphor,--debug-gpu-cost,64"
        summ = py + " summarize --out /tmp/o"
        self.assertIsNone(gpw.match_process("python3", fake, gset))
        self.assertIsNone(gpw.match_process("python3", summ, gset))
        self.assertIsNotNone(gpw.match_process("python3", real, gset))   # control: a real band run is a GPU process


if __name__ == "__main__":
    unittest.main()
