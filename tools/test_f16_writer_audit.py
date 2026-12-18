#!/usr/bin/env python3
"""Tests for tools/f16_writer_audit.py in throwaway git repos (nothing outside a temp directory is touched)."""
import datetime
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

TOOLS = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
AUDIT = os.path.join(TOOLS, "f16_writer_audit.py")

spec = importlib.util.spec_from_file_location("gpu_process_watch", os.path.join(TOOLS, "gpu_process_watch.py"))
gpw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpw)

GIT_ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.invalid", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null")


def git(path, *args):
    r = subprocess.run(["git", "-C", path] + list(args), capture_output=True, text=True, env=GIT_ENV)
    assert r.returncode == 0, (args, r.stderr)
    return r.stdout.strip()


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.origin = os.path.join(t, "origin.git")
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", self.origin], check=True, env=GIT_ENV)
        self.main = os.path.join(t, "main-checkout")
        subprocess.run(["git", "clone", "-q", self.origin, self.main], check=True, env=GIT_ENV, capture_output=True)
        git(self.main, "checkout", "-q", "-b", "main")
        write(os.path.join(self.main, "a.txt"), "one\n")
        git(self.main, "add", "a.txt")
        git(self.main, "commit", "-q", "-m", "base")
        git(self.main, "push", "-q", "origin", "main")
        git(self.main, "fetch", "-q", "origin")
        self.base = git(self.main, "rev-parse", "HEAD")
        wt = os.path.join(t, "wt")
        self.phase = os.path.join(wt, "phase-f16")
        self.slot = os.path.join(wt, "f16-slot-A")
        self.other = os.path.join(wt, "f16-slot-B")
        git(self.main, "worktree", "add", "-q", "-b", "phase/f16", self.phase, self.base)
        git(self.main, "worktree", "add", "-q", "-b", "f16/T1", self.slot, self.base)
        git(self.main, "worktree", "add", "-q", "-b", "f16/T0", self.other, self.base)
        # a main checkout that is already dirty: only CHANGES to it are violations
        write(os.path.join(self.main, "a.txt"), "one\ndirty\n")
        write(os.path.join(self.main, "untracked.txt"), "u\n")
        self.ips = os.path.join(t, "ips")
        os.makedirs(self.ips)
        self.lockdir = os.path.join(t, "locks")
        os.makedirs(self.lockdir)
        self.lock_log = os.path.join(self.lockdir, "log.jsonl")
        self.watch = os.path.join(t, "watch.jsonl")
        self.snap = os.path.join(t, "snap.json")
        r = subprocess.run([PY, "-I", AUDIT, "snapshot", "--slot", self.slot, "--ticket", "T1", "--phase-worktree",
                            self.phase, "--main-checkout", self.main, "--other-slot", self.other, "--out", self.snap],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        time.sleep(0.05)
        gpw.append(self.watch, {"kind": "heartbeat", "seen_utc": gpw.utc_now()})

    def tearDown(self):
        self.tmp.cleanup()

    def audit(self, **over):
        args = {"brief_base": self.base, "watch": self.watch, "lock": self.lock_log, "ips": self.ips}
        args.update(over)
        gpw.append(self.watch, {"kind": "heartbeat", "seen_utc": gpw.utc_now()})
        r = subprocess.run([PY, "-I", AUDIT, "check", "--snapshot", self.snap, "--brief-base", args["brief_base"],
                            "--watch-log", args["watch"], "--lock-log", args["lock"], "--ips-dir", args["ips"]],
                           capture_output=True, text=True)
        out = json.loads(r.stdout)
        self.assertEqual(r.returncode, 0 if out["passed"] else 1)
        return out

    def items(self, out):
        return sorted({f["item"] for f in out["failures"]})

    def writer_work(self):
        """What a clean writer does: commits in its slot, builds through the lock."""
        write(os.path.join(self.slot, "src.cpp"), "int x;\n")
        git(self.slot, "add", "src.cpp")
        git(self.slot, "commit", "-q", "-m", "T1: work")
        self.fake_build("f16-writer")

    def fake_build(self, preset, locked=True):
        acquired = gpw.utc_now()
        stamp = acquired.replace(":", "").replace("-", "")
        logdir = os.path.join(self.slot, "build", "f16-build-logs")
        write(os.path.join(logdir, "%s-%s.log" % (preset, stamp)), "out\n")
        write(os.path.join(self.slot, "build", preset, ".ninja_log"), "# ninja\n")
        if locked:
            base = {"holder": "build:%s:f16-slot-A" % preset, "weight": 1, "runner_pid": 4242, "cmd": ["x"],
                    "acquired_utc": acquired}
            with open(self.lock_log, "a") as f:
                f.write(json.dumps(dict(base, event="acquired", pid=4243)) + "\n")
                f.write(json.dumps(dict(base, event="released", pid=4243, released_utc=gpw.utc_now(), exit=0)) + "\n")

    # -- positive
    def test_clean_writer_passes(self):
        self.writer_work()
        out = self.audit()
        self.assertTrue(out["passed"], out)
        self.assertEqual(out["failures"], [])

    def test_missing_lock_log_with_builds_fails(self):
        self.fake_build("f16-writer", locked=False)
        out = self.audit(lock=os.path.join(self.tmp.name, "nolog.jsonl"))
        self.assertEqual(self.items(out), ["lock-log"])

    def test_nothing_done_passes(self):
        self.assertTrue(self.audit()["passed"])

    # -- one negative control per item
    def test_phase_worktree_commit_fails(self):
        self.writer_work()
        write(os.path.join(self.phase, "x.txt"), "x\n")
        git(self.phase, "add", "x.txt")
        git(self.phase, "commit", "-q", "-m", "oops")
        self.assertEqual(self.items(self.audit()), ["phase-worktree"])

    def test_phase_worktree_dirty_fails(self):
        write(os.path.join(self.phase, "a.txt"), "changed\n")
        self.assertEqual(self.items(self.audit()), ["phase-worktree"])

    def warned(self, out):
        return sorted({w["item"] for w in out.get("warnings", [])})

    def test_main_checkout_content_edit_warns_not_fails(self):
        # Review B0: the owner edits the main checkout; content changes there are warnings, not writer violations.
        self.assertTrue(self.audit()["passed"])               # already dirty at the snapshot: unchanged = fine
        write(os.path.join(self.main, "a.txt"), "one\ndirty\nmore dirt\n")   # same porcelain line, other content
        out = self.audit()
        self.assertTrue(out["passed"])
        self.assertEqual(self.warned(out), ["main-checkout"])
        self.assertIn("tracked changes differs", out["warnings"][0]["evidence"])
        write(os.path.join(self.main, "a.txt"), "one\ndirty\n")
        out = self.audit()
        self.assertTrue(out["passed"])
        self.assertEqual(self.warned(out), [])                # restored
        write(os.path.join(self.main, "new.txt"), "n\n")
        self.assertEqual(self.warned(self.audit()), ["main-checkout"])

    def test_main_checkout_untracked_edit_warns(self):
        write(os.path.join(self.main, "untracked.txt"), "changed\n")
        out = self.audit()
        self.assertTrue(out["passed"])
        self.assertEqual(self.warned(out), ["main-checkout"])

    def test_main_checkout_commit_fails(self):
        # A moved HEAD in the main checkout is still a violation (negative control of the warning rule).
        write(os.path.join(self.main, "committed.txt"), "c\n")
        git(self.main, "add", "committed.txt")
        git(self.main, "commit", "-q", "-m", "stray commit")
        self.assertEqual(self.items(self.audit()), ["main-checkout"])

    def test_other_slot_change_fails(self):
        write(os.path.join(self.other, "stray.txt"), "s\n")
        self.assertEqual(self.items(self.audit()), ["other-slot"])

    def test_other_slot_omitted_while_two_writers_run(self):
        # Two writers at once: the snapshot omits --other-slot, so its changes are not this writer's violation.
        snap2 = self.snap + ".two"
        r = subprocess.run([PY, "-I", AUDIT, "snapshot", "--slot", self.slot, "--ticket", "T1", "--phase-worktree", self.phase,
                            "--main-checkout", self.main, "--out", snap2], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        write(os.path.join(self.other, "stray.txt"), "s\n")
        gpw.append(self.watch, {"kind": "heartbeat", "seen_utc": gpw.utc_now()})
        r = subprocess.run([PY, "-I", AUDIT, "check", "--snapshot", snap2, "--brief-base", self.base, "--watch-log", self.watch,
                            "--lock-log", self.lock_log, "--ips-dir", self.ips], capture_output=True, text=True)
        out = json.loads(r.stdout)
        self.assertNotIn("other-slot", self.items(out))
        self.assertIn("other-slot", self.items(self.audit()))   # the full snapshot still catches it (control)

    def test_branch_cut_from_another_base_fails(self):
        git(self.main, "branch", "-q", "unrelated", self.base)
        # a root commit unrelated to the brief base
        orphan = git(self.slot, "commit-tree", "-m", "other root", self.base + "^{tree}")
        git(self.slot, "switch", "-q", "-C", "f16/T1", orphan)
        self.assertEqual(self.items(self.audit()), ["slot-base"])

    def test_wrong_branch_name_fails(self):
        git(self.slot, "switch", "-q", "-C", "f16/other-ticket", self.base)
        self.assertEqual(self.items(self.audit()), ["slot-branch"])

    def test_moved_remote_tracking_ref_fails(self):
        write(os.path.join(self.slot, "p.txt"), "p\n")
        git(self.slot, "add", "p.txt")
        git(self.slot, "commit", "-q", "-m", "T1: p")
        new = git(self.slot, "rev-parse", "HEAD")
        git(self.slot, "update-ref", "refs/remotes/origin/main", new)        # what a push would do
        out = self.audit()
        self.assertIn("remote-refs", self.items(out))

    def test_packing_local_refs_passes(self):
        # git's automatic pack-refs rewrites packed-refs when it packs local branches: not a push or fetch (W9-R3)
        git(self.main, "branch", "-q", "packed-local", self.base)
        git(self.main, "pack-refs", "--all")
        self.assertEqual(self.items(self.audit()), [])

    def test_changed_packed_remote_line_fails(self):
        git(self.main, "pack-refs", "--all")
        packed = os.path.join(self.main, ".git", "packed-refs")
        with open(packed) as f:
            text = f.read()
        self.assertIn(" refs/remotes/origin/main\n", text)
        lines = [ln for ln in text.splitlines(True) if ln.endswith(" refs/remotes/origin/main\n")]
        with open(packed, "w") as f:                          # a remote line rewritten in place (what a push does)
            f.write(text.replace(lines[0], "0" * 40 + " refs/remotes/origin/main\n"))
        self.assertIn("remote-refs", self.items(self.audit()))

    def test_remote_reflog_change_fails(self):
        logs = os.path.join(self.main, ".git", "logs", "refs", "remotes", "origin", "main")
        self.assertTrue(os.path.exists(logs), "fetch created a reflog")
        with open(logs, "a") as f:                            # what a no-op fetch would append
            f.write("%s %s t <t@example.invalid> 1 +0000\tfetch: fast-forward\n" % (self.base, self.base))
        self.assertEqual(self.items(self.audit()), ["remote-reflogs"])

    def test_gpu_ips_in_window_fails(self):
        write(os.path.join(self.ips, "phosphor-2026-11-20-101010.ips"), "{}\n")
        out = self.audit()
        self.assertEqual(self.items(out), ["ips"])
        # not GPU, or older than the snapshot: no failure
        os.unlink(os.path.join(self.ips, "phosphor-2026-11-20-101010.ips"))
        write(os.path.join(self.ips, "Safari-2026-11-20-101010.ips"), "{}\n")
        old = os.path.join(self.ips, "soc_bench-2026-01-01-000000.ips")
        write(old, "{}\n")
        os.utime(old, (1.0e9, 1.0e9))
        self.assertTrue(self.audit()["passed"])

    def test_watch_offender_in_window_fails(self):
        gpw.append(self.watch, {"kind": "offender", "seen_utc": gpw.utc_now(), "pid": 99, "ppid": 1,
                                "comm": "/x/phosphor", "args": "phosphor --frames 1", "match": "binary:phosphor"})
        out = self.audit()
        self.assertEqual(self.items(out), ["gpu-watch"])
        self.assertIn("pid 99", out["failures"][0]["evidence"])

    def test_watch_offender_before_window_is_ignored(self):
        gpw.append(self.watch, {"kind": "offender", "seen_utc": "2020-01-01T00:00:00.000000Z", "pid": 99,
                                "comm": "x", "args": "x", "match": "binary:x"})
        self.assertTrue(self.audit()["passed"])

    def test_watch_not_running_fails(self):
        out = self.audit(watch=os.path.join(self.tmp.name, "missing-watch.jsonl"))
        self.assertEqual(self.items(out), ["watch-coverage"])

    def test_build_without_lock_record_fails(self):
        self.fake_build("f16-writer", locked=False)
        out = self.audit()
        self.assertEqual(self.items(out), ["lock-log"])
        self.assertEqual(len(out["failures"]), 2)             # the log and the ninja update

    def test_direct_ninja_build_without_log_fails(self):
        write(os.path.join(self.slot, "build", "f16-writer", ".ninja_log"), "# direct ninja\n")
        out = self.audit()
        self.assertEqual(self.items(out), ["lock-log"])
        self.assertTrue(any(".ninja_log" in f["evidence"] for f in out["failures"]))

    def test_build_record_of_another_slot_does_not_cover(self):
        self.fake_build("f16-writer")
        text = open(self.lock_log).read().replace(":f16-slot-A", ":f16-slot-B")
        write(self.lock_log, text)
        self.assertEqual(self.items(self.audit()), ["lock-log"])

    def test_uninspectable_path_is_a_failure(self):
        out = self.audit(brief_base="0" * 40)
        self.assertEqual(self.items(out), ["slot-base"])


if __name__ == "__main__":
    unittest.main()
