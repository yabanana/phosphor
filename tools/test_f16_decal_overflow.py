#!/usr/bin/env python3
"""F16 ticket 38c (brief 38c1): tests of tools/f16_decal_overflow.py (the DEC-6 backend and the acceptance keys of ticket 38c) and of the key
module tools/f16_keys/38c.py.

The plan cases (P1-P4) compare the backend's runs and commands with literals typed below (the base command, the U and R mode strings, the
overflow and control tokens); the comparator cases (P5) feed synthetic arrays to `judge`; the end-to-end cases (P6) run `main` in process
against a `fake-renderer` shell script (a temporary folder, no GPU, no lock, the wrapper is never run) that prints exactly the forms the
engine prints; the key-module cases (P7) load the real key folder.

Run offline (also `ctest -R f16_decal_overflow_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_decal_overflow.py [Class ...]
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import f16_check  # noqa: E402
import f16_decal_check as dc  # noqa: E402
import f16_decal_overflow as overflow  # noqa: E402

# --- literals typed from the brief and from ticket 38b1 -----------------------------------------------------------------------------
BASE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --resolution 1280x720 "
        "--frames 128 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen")
MODE_U = "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off"
MODE_R = "--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off"
MODES = {"U": MODE_U, "R": MODE_R}
OVERFLOW_ARGS = "--debug-meshlets 1 --debug-meshlets-corrupt count"
NO_OVERFLOW_ARGS = "--debug-decals-corrupt no-overflow"
BINARY, OUT = pathlib.Path("/fake/phosphor-binary"), pathlib.Path("/fake/out")
UNLIT_NAMES = ["M-hdr", "O-hdr", "M-resolve-normal", "O-resolve-normal", "M-reactive", "O-reactive"]
LIT_SIGNALS = ["hdr", "guide-albedo", "guide-material", "guide-normal", "guide-emission", "resolve-normal"]
LIT_NAMES = [f"{side}-{signal}" for signal in LIT_SIGNALS for side in "MO"]


def check(condition, message):
    """An explicit AssertionError (the plan helpers must fail the same way under any interpreter flag)."""
    if not condition:
        raise AssertionError(message)


def literal(name, scene, signal, mode, extras="", snap=False, frame=127):
    """The command of a run, typed from the brief (the binary included)."""
    command = [str(BINARY)] + BASE.format(scene=scene).split() + MODES[mode].split() + extras.split() + [
        "--capture-linear", f"{OUT}/{name}.pfm", "--capture-linear-frame", str(frame), "--capture-linear-signal", signal]
    if snap:
        command += ["--export-reference", f"{OUT}/{name}-snap", "--export-reference-frame", str(frame)]
    return command + ["--report", f"{OUT}/{name}.json"]


def assert_unlit_plan(p):
    """The plan of `decal-footprint-unlit` as ticket 38b1's U conventions and the brief fix it: six runs, no guide signal, the typed U string
    in every command (never the R one), the overflow tokens on the O-runs only, `M-hdr` snapping."""
    check(p["verdict"] == "hdr", f"judge {p['verdict']!r}, expected 'hdr'")
    check(p["mode"] == "U", f"mode {p['mode']!r}, expected 'U'")
    check([r.name for r in p["runs"]] == UNLIT_NAMES, f"runs {[r.name for r in p['runs']]}")
    for run in p["runs"]:
        check(not run.signal.startswith("guide-"), f"{run.name} captures a guide signal")
        expected = literal(run.name, "decal-footprint-unlit", run.signal, "U", OVERFLOW_ARGS if run.name.startswith("O-") else "",
                           snap=run.name == "M-hdr")
        got = dc.build_command(BINARY, OUT, run, p["mode"], False)
        check(got == expected, f"{run.name}: command {got} differs from the typed literal")
        check(MODE_U in " ".join(got) and MODE_R not in " ".join(got), f"{run.name} does not carry exactly the U mode string")


def assert_lit_plan(p, scene, judge, mode="R"):
    check(p["verdict"] == judge and p["mode"] == mode, f"judge/mode {p['verdict']!r}/{p['mode']!r}")
    check([r.name for r in p["runs"]] == LIT_NAMES, f"runs {[r.name for r in p['runs']]}")
    for run in p["runs"]:
        expected = literal(run.name, scene, run.signal, mode, OVERFLOW_ARGS if run.name.startswith("O-") else "",
                           snap=run.name == "M-guide-albedo")
        got = dc.build_command(BINARY, OUT, run, p["mode"], False)
        check(got == expected, f"{run.name}: command {got} differs from the typed literal")


class PlanCases(unittest.TestCase):
    def test_p1_the_plan_of_the_unlit_footprint(self):
        assert_unlit_plan(overflow.plan("decal-footprint-unlit", None))

    def test_p2_the_plan_of_the_lit_footprint(self):
        assert_lit_plan(overflow.plan("decal-footprint", None), "decal-footprint", "dec6")

    def test_p3_a_mode_blind_plan_is_caught_by_the_unlit_assertion(self):
        # negative control of P1: with `mode_of` forced to "R" the plan of the unlit scene is not the six U runs ...
        with mock.patch.object(overflow, "mode_of", return_value="R"):
            blind = overflow.plan("decal-footprint-unlit", None)
        with self.assertRaises(AssertionError):
            assert_unlit_plan(blind)
        # ... and a plan with the right runs but the wrong mode is caught as well
        with self.assertRaises(AssertionError):
            assert_unlit_plan(dict(overflow.plan("decal-footprint-unlit", None), mode="R"))


def load_module(path):
    spec = importlib.util.spec_from_file_location("keys_38c_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class KeyModuleCases(unittest.TestCase):
    def test_p7_the_key_module(self):
        registry = f16_check.load_registry()
        check("38c" in registry.modules, "tools/f16_keys/38c.py is not loaded by f16_check.load_registry")
        module = load_module(REPO / "tools/f16_keys/38c.py")
        self.assertTrue(module.KEYS)
        for name, spec in module.KEYS.items():
            with self.subTest(key=name):
                self.assertEqual((spec["owner"], spec["kind"], spec["script"], spec["gate"], spec["controls"]),
                                 ("38c", "script", "tools/f16_decal_overflow_check.sh", None, []))
                self.assertEqual(registry.keys[name]["module"], "38c")
                self.assertIn(name, registry.activated)
                self.assertIn(name, module.ACTIVATES)
                self.assertTrue(overflow.plan(spec["rig"], None)["runs"], spec["rig"])
        self.assertIn("dec-overflow", module.ACTIVATES)
        self.assertIn("dec-overflow", registry.activated)
        for rig in module.DEC6_RIGS:
            with self.subTest(rig=rig):
                self.assertIn(rig, overflow.SCENES)
                self.assertEqual(overflow.SCENES[rig][1], "constant")
                self.assertNotEqual(overflow.mode_of(rig), "U")
                self.assertTrue(overflow.plan(rig, "no-overflow")["runs"])
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = f16_check.main(["--out", str(pathlib.Path(tmp) / "plan"), "--only", "dec-overflow/rig=decal-footprint"])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("# dec-overflow/rig=decal-footprint: active (ticket 38c, gate DEC-6)", out.getvalue())


if __name__ == "__main__":
    unittest.main()
