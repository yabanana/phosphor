#!/usr/bin/env python3
"""F16.46 (closure attempt 7, WP CSM, review round 1): the red proof of `tools/f16_battery/patches/ctrl_step.py 12.c2`.

Since the runner writes results.json for an evaluator error too (tools/f16_check.py: `evaluator_error`, exit 5), a patched arm that BREAKS the evaluator
would print `exit 5, pass False`, the shape of the red proof.  `key_outcome` makes the red proof need the runner's exit 1 (a failed gate) and no
evaluator error; any other outcome is an invalid run (CTRL-STEP ERROR, exit 4).  No GPU process: the arm folder is a temporary one.
"""
import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
PATCHES = REPO / "tools" / "f16_battery" / "patches"
sys.path.insert(0, str(PATCHES))
spec = importlib.util.spec_from_file_location("ctrl_step", PATCHES / "ctrl_step.py")
ctrl_step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ctrl_step)

KEY = "oit-partial-render/over=1@ovf"


class Arm(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-ctrl-step-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def arm(self, code, entry):
        """An arm folder as `ctx.pair` leaves it: done-ovf.json with the exit of the --variant overflow invocation, check/results.json with its entries."""
        d = self.tmp / f"arm{len(list(self.tmp.iterdir()))}"
        (d / "check").mkdir(parents=True)
        (d / "done-ovf.json").write_text(json.dumps({"rc": code}))
        entries = [] if entry is None else [{"key": KEY, "result": entry}]
        (d / "check" / "results.json").write_text(json.dumps({"entries": entries}))
        return d

    def judge(self, code, entry):
        d = self.arm(code, entry)
        ctx = types.SimpleNamespace(pair=lambda *args, **kwargs: d)
        return ctrl_step.JUDGES["12.c2"](ctx, types.SimpleNamespace(bin="/b/phosphor"))

    def test_the_green_and_the_red_arm(self):
        met, text = self.judge(0, {"pass": True})
        self.assertIs(met, True)
        self.assertIn("exit 0, pass True", text)
        met, text = self.judge(1, {"pass": False, "reason": "the forced-overflow capture differs from the meshlet capture on 921600 pixels"})
        self.assertIs(met, False)
        self.assertRegex(text, r"exit 1, pass False")  # the red_regex of CTRL.12-c2 pins this form

    def test_an_evaluator_error_is_never_a_red_proof(self):
        for code in (5, 1):
            with self.assertRaisesRegex(RuntimeError, "the evaluator failed"):
                self.judge(code, {"pass": False, "evaluator_error": True, "reason": "invalid run: precondition"})

    def test_any_exit_but_0_and_1_and_a_missing_verdict_are_invalid_runs(self):
        for code, entry in ((5, {"pass": False}), (6, {"pass": False}), (3, {"pass": False}), (None, {"pass": False}), (1, None), (0, None), (1, {})):
            with self.assertRaisesRegex(RuntimeError, "no verdict"):
                self.judge(code, entry)

    def test_an_exit_that_disagrees_with_the_verdict_is_an_invalid_run(self):
        for code, entry in ((0, {"pass": False}), (1, {"pass": True})):
            with self.assertRaisesRegex(RuntimeError, "disagrees"):
                self.judge(code, entry)

    def test_the_driver_reports_an_invalid_run_as_exit_4_and_a_red_proof_as_exit_1(self):
        # the whole script on a prepared folder: main() builds a Context and holds the GPU lock, so only the judge's mapping is run here
        met, text = self.judge(1, {"pass": False})
        self.assertEqual((ctrl_step.EXIT_MET, ctrl_step.EXIT_RED, ctrl_step.EXIT_ERROR), (0, 1, 4))
        self.assertFalse(met)
        # the battery step: a red proof needs the line `CTRL-STEP 12.c2 RED: ... exit 1, pass False` (red_regex) and the driver's exit 1
        steps = json.loads((REPO / ".scratch/f16/closure-a7/steps/CTRL.json").read_text())
        step = next(s for s in steps if s["id"] == "CTRL.12-c2")
        self.assertEqual(step["red_exit"], [1])
        self.assertEqual(step["red_regex"], [r"^CTRL-STEP 12\.c2 RED: .*exit 1, pass False"])
        import re
        line = f"CTRL-STEP 12.c2 RED: {text}"
        self.assertTrue(re.search(step["red_regex"][0], line), line)
        broken = "CTRL-STEP 12.c2 RED: oit-partial-render/over=1@ovf: exit 5, pass False, reason invalid run: x"  # the shape the old judge printed for exit 5
        self.assertFalse(re.search(step["red_regex"][0], broken), broken)


class Script(unittest.TestCase):
    def test_the_driver_script_exits_4_for_an_evaluator_error_arm(self):
        """The script's own exit code: an evaluator error arm gives `CTRL-STEP 12.c2 ERROR` and exit 4 (never the red proof's exit 1)."""
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-ctrl-step-script-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        runner = tmp / "run.py"
        runner.write_text(
            "import json, pathlib, sys, types\n"
            f"sys.path.insert(0, {str(PATCHES)!r})\n"
            f"sys.path.insert(0, {str(REPO / 'tools')!r})\n"
            "import ctrl_step\n"
            f"d = pathlib.Path({str(tmp / 'arm')!r}); (d / 'check').mkdir(parents=True)\n"
            "(d / 'done-ovf.json').write_text(json.dumps({'rc': 5}))\n"
            f"(d / 'check' / 'results.json').write_text(json.dumps({{'entries': [{{'key': {KEY!r}, 'result': {{'pass': False, 'evaluator_error': True, 'reason': 'x'}}}}]}}))\n"
            "class Ctx:\n"
            "    holding = False\n"
            "    def pair(self, *a, **k): return d\n"
            "ctrl_step.rc.Context = lambda ns: Ctx()\n"
            "import contextlib, gpu_lock\n"
            "@contextlib.contextmanager\n"
            "def hold():\n"
            "    print('held')\n"
            "    yield\n"
            "gpu_lock.hold = hold\n"
            f"sys.argv = ['ctrl_step.py', '12.c2', '--bin', '/b/phosphor', '--out', {str(tmp / 'out')!r}]\n"
            "sys.exit(ctrl_step.main())\n")
        env = {"PATH": "/usr/bin:/bin"}
        done = subprocess.run([sys.executable, "-I", str(runner)], capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(done.returncode, ctrl_step.EXIT_ERROR, done.stdout + done.stderr)
        self.assertIn("held\n", done.stdout)
        self.assertIn("CTRL-STEP 12.c2 ERROR: RuntimeError: oit-partial-render/over=1@ovf: the evaluator failed (exit 5)", done.stdout)
        self.assertNotIn("RED", done.stdout)


if __name__ == "__main__":
    unittest.main()
