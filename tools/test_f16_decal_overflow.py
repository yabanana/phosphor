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
import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_decal_check as dc  # noqa: E402
import f16_decal_overflow as overflow  # noqa: E402
import f16_reference  # noqa: E402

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


ATMOSPHERE_ARGS = "--atmosphere on --fog on --clouds on"
APPLE9_ARGS = "--force-family apple9"
TEMPORAL_ARGS = "--post --upscaler temporal"
LOBE_ARGS = "--debug-lobe-guide 64"
GUIDES = ["guide-albedo", "guide-normal", "guide-material", "guide-emission"]


def extras_of(run):
    return " ".join(run.extras)


class PlanFormCases(unittest.TestCase):
    """P4: forms, controls and usage errors of `plan`."""

    def test_hdr_and_material_forms_keep_the_lit_runs(self):
        for form, judge in (("hdr", "hdr"), ("material", "material")):
            with self.subTest(form=form):
                assert_lit_plan(overflow.plan(f"decal-footprint+{form}", None), "decal-footprint", judge)

    def test_fog_async_and_transients_add_their_extras_to_every_run(self):
        for form, tokens in (("fog", ATMOSPHERE_ARGS), ("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
            with self.subTest(form=form):
                p = overflow.plan(f"decal-footprint+{form}", None)
                self.assertEqual((p["verdict"], len(p["runs"])), ("dec6", 12))
                for run in p["runs"]:
                    self.assertEqual(extras_of(run), tokens + (" " + OVERFLOW_ARGS if run.name.startswith("O-") else ""), run.name)

    def test_lobe_guide_form(self):
        p = overflow.plan("decal-features-restir+lobe-guide", None)
        self.assertEqual((p["verdict"], p["mode"], p["lobe_guide"], len(p["runs"])), ("dec6", "R", True, 12))
        for run in p["runs"]:
            self.assertEqual(extras_of(run), LOBE_ARGS + (" " + OVERFLOW_ARGS if run.name.startswith("O-") else ""), run.name)
            self.assertEqual((run.scene, run.snap), ("decal-features-restir", False))

    def test_apple9_form(self):
        p = overflow.plan("decal-footprint+apple9", None)
        expected = []
        for guide in GUIDES:
            expected += [(f"M-{guide}-apple9", APPLE9_ARGS), (f"O-{guide}-apple9", f"{APPLE9_ARGS} {OVERFLOW_ARGS}"), (f"O-{guide}", OVERFLOW_ARGS)]
        self.assertEqual([(r.name, extras_of(r)) for r in p["runs"]], expected)
        self.assertEqual((p["verdict"], len(p["native"])), ("dec6", 4))
        self.assertEqual([r.name for r in p["runs"] if r.snap], ["M-guide-albedo-apple9"])

    def test_pair_and_temporal_forms(self):
        p = overflow.plan("decal-equals-material-unlit+pair", None)
        self.assertEqual([(r.name, r.scene, extras_of(r)) for r in p["runs"]],
                         [("A-hdr", "decal-equals-material-unlit", OVERFLOW_ARGS), ("B-hdr", "decal-equals-material-unlit-ref", OVERFLOW_ARGS)])
        self.assertEqual((p["verdict"], p["mode"]), ("pair", "U"))
        p = overflow.plan("decal-equals-material-restir+pair", None)
        self.assertEqual(len(p["runs"]), 10)
        self.assertEqual([r.scene for r in p["runs"][:2]], ["decal-equals-material-restir", "decal-equals-material-restir-ref"])
        p = overflow.plan("decal-equals-material-unlit+temporal", None)
        self.assertEqual([r.name for r in p["runs"]], ["A-hdr", "B-hdr", "A-reactive", "B-reactive"])
        for run in p["runs"]:
            self.assertEqual(extras_of(run), f"{TEMPORAL_ARGS} {OVERFLOW_ARGS}")
        self.assertEqual(p["verdict"], "pair")

    def test_the_control(self):
        p = overflow.plan("decal-footprint", "no-overflow")
        self.assertEqual([(r.name, extras_of(r), r.snap) for r in p["runs"]],
                         [("M-guide-albedo", "", True), ("M-guide-material", "", False),
                          ("O-guide-albedo-noov", f"{OVERFLOW_ARGS} {NO_OVERFLOW_ARGS}", False),
                          ("O-guide-material-noov", f"{OVERFLOW_ARGS} {NO_OVERFLOW_ARGS}", False)])
        self.assertEqual(p["verdict"], "dec6")
        self.assertFalse(any(r.snap for r in overflow.plan("decal-equals-material-restir", "no-overflow")["runs"]))

    def test_p10_the_textured_plans_add_the_shadow_position_snap(self):  # ticket 39 (brief 39b)
        p = overflow.plan("decal-textured", None)
        self.assertEqual([r.name for r in p["runs"]], LIT_NAMES + ["M-shadow-position"])
        self.assertEqual((p["verdict"], p["mode"], p["snap"]), ("dec6", "R", "M-shadow-position"))
        self.assertEqual([r.name for r in p["runs"] if r.snap], ["M-shadow-position"])  # no other run snaps: the scene has no 38b3 reference
        shadow = p["runs"][-1]
        self.assertEqual((shadow.scene, shadow.signal, shadow.extras), ("decal-textured", "shadow-position", ()))
        self.assertEqual(dc.build_command(BINARY, OUT, shadow, "R", False),
                         literal("M-shadow-position", "decal-textured", "shadow-position", "R", "", snap=True))
        self.assertNotIn("M-shadow-position", p["overflow_runs"])
        p = overflow.plan("decal-textured", "no-overflow")
        self.assertEqual([(r.name, extras_of(r), r.snap) for r in p["runs"]],
                         [("M-guide-albedo", "", False), ("M-guide-material", "", False),
                          ("O-guide-albedo-noov", f"{OVERFLOW_ARGS} {NO_OVERFLOW_ARGS}", False),
                          ("O-guide-material-noov", f"{OVERFLOW_ARGS} {NO_OVERFLOW_ARGS}", False), ("M-shadow-position", "", True)])
        self.assertEqual(p["snap"], "M-shadow-position")
        for rig in ("decal-textured+fog", "decal-textured+hdr", "decal-textured+pair"):
            with self.subTest(rig=rig), self.assertRaises(ValueError):
                overflow.plan(rig, None)

    def test_usage_errors_are_value_errors(self):
        for rig, control in (("nonsense", None), ("decal-footprint+nonsense", None), ("decal-footprint+lobe-guide", None),
                             ("decal-footprint+pair", None), ("decal-equals-material-restir+hdr", None),
                             ("decal-equals-material-unlit", None), ("decal-footprint-unlit", "no-overflow"),
                             ("decal-footprint+hdr", "no-overflow"), ("decal-footprint", "bogus"), ("decal-footprint-unlit+fog", None),
                             ("decal-features-restir+temporal", None)):
            with self.subTest(rig=rig, control=control), self.assertRaises(ValueError):
                overflow.plan(rig, control)

    def test_an_unknown_comparator_form_is_an_invalid_run(self):
        p = overflow.plan("decal-footprint", None)
        with mock.patch.dict(overflow.SCENES, {"decal-footprint": ("footprint", "polar")}), self.assertRaises(overflow.InvalidRun):
            overflow.judge(p, {}, {})

    def test_the_budget_is_the_decal_backends(self):
        self.assertIs(overflow.BUDGET_SECONDS, dc.BUDGET_SECONDS)
        self.assertEqual(overflow.BUDGET_SECONDS, 270)
        self.assertIs(overflow.dc.LOBE_GUIDE, dc.LOBE_GUIDE)


# --- end to end through the fake renderer -----------------------------------------------------------------------------------------------
# Engine forms the fake prints: the meshlet summary and EXIT line (tools/f16_check.py overflow_problems), the PIPELINES line, the lobe-guide
# check line (lobe_guide_reference.cpp:257-265) and the report keys decals.* / meshlets.overflow_frames (bench_report.cpp:256-259).
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
OVERFLOW_SUMMARY = "MESHLETS checks 128 | failures 128 | FAIL\n"
LOBE_PASS = "LOBE-GUIDE check frame {frame} | pixels 128 extended 24 base 104 unverified 0 | PASS"
LOBE_FAIL = "LOBE-GUIDE check frame {frame} | pixels 128 extended 24 base 104 unverified 0 | FAIL (3 mismatches)"
CONTROL_LOG = ("Decals: the overflow fallback and the DI receivers are served without DECALS (--debug-decals-corrupt no-overflow, ticket 38c)\n")
SIGNAL_VALUE = {"hdr": (0.3, 0.3, 0.3), "guide-albedo": (0.5, 0.5, 0.5), "guide-material": (0.8, 0.0, 1.0), "guide-normal": (0.0, 1.0, 0.0),
                "guide-emission": (0.1, 0.1, 0.1), "resolve-normal": (0.0, 1.0, 0.0), "reactive": (0.2, 0.2, 0.2)}

FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
{ printf '%s\\n' "$@"; printf '===\\n'; } >> "$here/calls.txt"
previous=""
pfm=""
report=""
for argument in "$@"; do
    case "$previous" in
        --capture-linear) pfm="$argument" ;;
        --report) report="$argument" ;;
    esac
    previous="$argument"
done
run="$(basename "$pfm" .pfm)"
canned="$here/canned/$run"
[ -f "$canned/capture.pfm" ] && cp "$canned/capture.pfm" "$pfm"
[ -f "$canned/report.json" ] && cp "$canned/report.json" "$report"
cat "$canned/log.txt"
exit "$(cat "$canned/exit.txt")"
"""


def pfm_bytes(image):
    image = np.asarray(image, dtype=np.float32)
    header = f"PF\n{image.shape[1]} {image.shape[0]}\n-1.0\n".encode()
    return header + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes()


def merge(target, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value
    return target


class Harness(unittest.TestCase):
    WIDTH, HEIGHT = 64, 32  # large enough that a footprint and its band stay under 10 % of the pixels

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-overflow-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.ps = self.tmp / "ps.txt"
        self.ps.write_text("")
        self.masks = {"band": np.zeros((self.HEIGHT, self.WIDTH), dtype=bool), "plane": np.zeros((self.HEIGHT, self.WIDTH), dtype=np.int64),
                      "inside": np.zeros((self.HEIGHT, self.WIDTH), dtype=np.int64)}
        for patch in (mock.patch.dict(os.environ, {"F16_GPU_LOCK_PS_FILE": str(self.ps)}),
                      mock.patch.object(dc, "BASE", dc.BASE.replace("1280x720", f"{self.WIDTH}x{self.HEIGHT}")),
                      mock.patch.object(overflow, "reference_masks", lambda snap, rig: self.masks)):
            patch.start()
            self.addCleanup(patch.stop)
        self.outdir = self.tmp / "out"
        self.rows, self.plan, self.control = {}, None, None

    def image(self, signal):
        return np.full((self.HEIGHT, self.WIDTH, 3), 0.0, dtype=np.float32) + np.array(SIGNAL_VALUE[signal], dtype=np.float32)

    def report_for(self, run):
        forced = run.name in self.plan["overflow_runs"]
        tokens = run.extras
        return {"gpu_allocations": 0, "hardware": {"effective_capabilities": "apple9" if "apple9" in tokens else "apple10"},
                "meshlets": {"overflow_frames": 128 if forced else 0}, "passes": [],
                "decals": {"present": True, "requested": True, "effective": True, "inactive_reason": "",
                           "count_last": 1 if run.scene.startswith(("decal-equals-material", "decal-features-")) else 3,
                           "deferred_frames_total": 0,
                           "unapplied_overflow_frames_total": 128 if forced and self.control else 0}}

    def log_for(self, run):
        forced = run.name in self.plan["overflow_runs"]
        lobe = "".join(LOBE_PASS.format(frame=f) + "\n" for f in (63, 127)) if "--debug-lobe-guide" in run.extras else ""
        return (OVERFLOW_SUMMARY if forced else "") + (CONTROL_LOG if forced and self.control else "") + lobe + PIPELINES + f"EXIT {1 if forced else 0}\n"

    def canned(self, name, image=None, log=None, exit_code=None, report_update=None):
        run = self.rows[name]
        folder = self.tmp / "canned" / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        (folder / "capture.pfm").write_bytes(pfm_bytes(self.image(run.signal) if image is None else image))
        (folder / "log.txt").write_text(log if log is not None else self.log_for(run))
        (folder / "exit.txt").write_text(str(exit_code if exit_code is not None else (1 if name in self.plan["overflow_runs"] else 0)))
        (folder / "report.json").write_text(json.dumps(merge(self.report_for(run), report_update or {})))

    def prepare(self, rig, control=None):
        self.plan = overflow.plan(rig, control)
        self.rig, self.control = rig, control
        self.rows = {r.name: r for r in self.plan["runs"]}
        for name in self.rows:
            self.canned(name)
        shutil.rmtree(self.outdir, ignore_errors=True)
        (self.tmp / "calls.txt").unlink(missing_ok=True)

    def run_main(self, rig=None, control=None, binary=None):
        argv = [str(binary or self.renderer), str(self.outdir), rig or self.rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = overflow.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def calls(self):
        path = self.tmp / "calls.txt"
        text = path.read_text() if path.exists() else ""
        return [block.splitlines() for block in text.split("===\n") if block]

    def verdict(self, expected, control=None):
        code = self.run_main(control=control)
        self.assertEqual(code, expected, self.stdout + self.stderr)
        self.assertEqual(self.summary()["exit"], expected)
        return self.summary()

    def with_error(self, name, y, x, channel, delta):
        image = np.array(self.image(self.rows[name].signal), dtype=np.float32)
        image[y, x, channel] += np.float32(delta)
        self.canned(name, image=image)


class ComparatorCases(Harness):
    """P5: the comparators on synthetic images (reference_masks patched)."""

    def test_dec6_error_bound(self):
        self.prepare("decal-footprint")
        self.canned("O-guide-albedo", image=self.image("guide-albedo") + np.float32(1.9e-3))
        summary = self.verdict(0)
        self.assertLessEqual(summary["signals"]["guide-albedo"]["max_abs"], 2e-3)
        self.prepare("decal-footprint")
        self.with_error("O-guide-albedo", 10, 10, 1, 2.1e-3)
        summary = self.verdict(1)
        self.assertGreater(summary["signals"]["guide-albedo"]["max_abs"], 2e-3)
        self.assertIn("guide-albedo", summary["reason"])

    def test_dec6_judges_the_roughness_channel(self):
        self.prepare("decal-footprint")
        self.with_error("O-guide-material", 10, 10, 0, 3e-3)
        self.verdict(1)
        self.prepare("decal-footprint")
        self.with_error("O-guide-material", 10, 10, 1, 0.5)  # metallic is the material form's, not dec6's
        self.verdict(0)

    def test_dec6_ignores_the_reference_band_and_the_capture_band(self):
        self.prepare("decal-footprint")
        self.masks["band"][2, 2] = True
        self.with_error("O-guide-albedo", 2, 2, 0, 0.5)
        self.verdict(0)
        self.prepare("decal-footprint")  # a capture edge: one pixel of the meshlet capture differs from its neighbours
        edge = np.array(self.image("guide-albedo"))
        edge[20, 20, :] = 0.8
        self.canned("M-guide-albedo", image=edge)
        self.canned("O-guide-albedo", image=edge + np.float32(0.0))
        changed = edge.copy()
        changed[20, 20, 0] += np.float32(0.5)
        self.canned("O-guide-albedo", image=changed)
        summary = self.verdict(0)
        self.assertGreaterEqual(summary["roi"]["band"], 9)

    def test_dec6_ignores_a_pixel_valid_in_one_capture_and_reports_it(self):
        self.prepare("decal-footprint")
        image = np.array(self.image("guide-albedo"))
        image[5, 5, :] = 0.0  # an invalid record writes 0 in every channel (guide_capture.metal:3,6)
        self.canned("O-guide-albedo", image=image)
        summary = self.verdict(0)
        self.assertEqual(summary["roi"]["only_one"], 1)

    def test_a_void_roi_is_an_invalid_run(self):
        self.prepare("decal-footprint")
        self.masks["band"][:, : self.WIDTH // 2] = True
        summary = self.verdict(3)
        self.assertIn("ROI", summary["reason"])

    def test_material_judges_metallic_and_occlusion_per_channel(self):
        self.prepare("decal-footprint+material")
        self.with_error("O-guide-material", 10, 10, 2, 3e-3)
        summary = self.verdict(1)
        channels = summary["signals"]["guide-material"]["max_abs_per_channel"]
        self.assertGreater(channels[2], 2e-3)
        self.assertLessEqual(channels[1], 2e-3)
        self.assertIn("channel 2", summary["reason"])
        self.prepare("decal-footprint+material")
        self.with_error("O-guide-material", 10, 10, 0, 0.5)  # roughness belongs to dec6
        self.verdict(0)

    def hdr_footprints(self):
        self.masks["inside"][4:6, 4:6] = 1
        self.masks["inside"][20:22, 40:42] = 2

    def test_hdr_mean_over_the_roi_and_every_footprint(self):
        self.hdr_footprints()
        self.prepare("decal-footprint+hdr")
        self.canned("O-hdr", image=self.image("hdr") + np.float32(1.9e-3))
        summary = self.verdict(0)
        self.assertEqual(sorted(summary["signals"]["hdr"]["mean_abs"]), ["footprint-0", "footprint-1", "roi"])
        self.prepare("decal-footprint+hdr")
        changed = np.array(self.image("hdr"))
        changed[4:6, 4:6, :] += np.float32(2.1e-3)  # the frame mean stays far below the bound
        self.canned("O-hdr", image=changed)
        summary = self.verdict(1)
        self.assertLess(summary["signals"]["hdr"]["mean_abs"]["roi"], 2e-3)
        self.assertGreater(summary["signals"]["hdr"]["mean_abs"]["footprint-0"], 2e-3)
        self.assertIn("footprint-0", summary["reason"])

    def test_hdr_with_an_empty_footprint_is_invalid(self):
        self.hdr_footprints()
        self.masks["band"][4:6, 4:6] = True  # the whole footprint is band
        self.prepare("decal-footprint+hdr")
        self.verdict(3)

    def test_pair_fails_on_one_8_bit_pixel(self):
        self.prepare("decal-equals-material-unlit+pair")
        self.verdict(0)
        self.prepare("decal-equals-material-unlit+pair")
        self.with_error("B-hdr", 3, 3, 0, 0.1)
        summary = self.verdict(1)
        self.assertEqual(summary["signals"]["hdr"]["px8"], 1)

    def test_apple9_native_against_apple9_is_byte_identical(self):
        self.prepare("decal-footprint+apple9")
        summary = self.verdict(0)
        self.assertTrue(all(summary["signals"]["apple9-identity"].values()))
        self.prepare("decal-footprint+apple9")
        image = np.array(self.image("guide-albedo"))
        image[7, 7, 1] = np.nextafter(image[7, 7, 1], np.float32(1.0))
        self.canned("O-guide-albedo", image=image)
        summary = self.verdict(1)
        self.assertFalse(summary["signals"]["apple9-identity"]["guide-albedo"])
        self.assertIn("byte-identical", summary["reason"])


class TexturedJudgeCases(unittest.TestCase):
    """P11 (ticket 39, brief 39b): `judge_textured` through direct `judge` calls on synthetic data; the textured reference is patched to return
    typed plane / inside masks (a 16 x 8 image: decal 0 on the 4 x 4 block at the top left, decal 1 on the 4 x 4 block at the bottom, columns 8-11)."""
    HEIGHT, WIDTH = 8, 16

    def setUp(self):
        self.plan = overflow.plan("decal-textured", None)
        self.inside = np.zeros((self.HEIGHT, self.WIDTH))
        self.inside[0:4, 0:4] = 1
        self.inside[4:8, 8:12] = 2
        self.data = {}
        for run in self.plan["runs"]:
            image = np.zeros((self.HEIGHT, self.WIDTH, 3), dtype=np.float32) + np.array(SIGNAL_VALUE.get(run.signal, (0.0, 0.0, 0.0)), dtype=np.float32)
            self.data[run.name] = {"pfm": image, "pfm_bytes": b"", "snap": "/fake/snap",
                                   "report": {"rendering": {"mip_bias_last": 0.0}, "decals": {"unapplied_overflow_frames_total": 0}}}

    def judge(self):
        fake = {"plane": np.zeros((self.HEIGHT, self.WIDTH)), "inside": self.inside, "band": np.zeros((self.HEIGHT, self.WIDTH))}
        summary = {"signals": {}, "lobe_guide": {}}
        with mock.patch.object(f16_reference, "decal_textured_reference", mock.Mock(return_value=fake)) as patched, \
                mock.patch.object(overflow, "roi", side_effect=AssertionError("roi() must not be called")):
            code, reasons = overflow.judge(self.plan, self.data, summary)
        patched.assert_called_once()
        self.assertEqual(patched.call_args.args[0], "/fake/snap")
        self.assertEqual(patched.call_args.args[3:5], ("textured", 1.0))
        return code, reasons, summary

    def shift(self, name, channel, rows, columns, delta):
        image = np.array(self.data[name]["pfm"])
        image[rows, columns, channel] += np.float32(delta)
        self.data[name]["pfm"] = image

    def test_p11_equal_images_are_met_and_every_number_is_published(self):
        code, reasons, summary = self.judge()
        self.assertEqual((code, reasons), (0, []))
        self.assertEqual(summary["roi"], {"footprint": 32, "union": 32, "footprints": [16, 16]})
        self.assertEqual(sorted(summary["signals"]["guide-material"]["mean_abs"]), ["metallic", "occlusion", "roughness"])
        self.assertEqual(sorted(summary["signals"]["guide-material"]["mean_abs"]["metallic"]), ["footprint-0", "footprint-1", "union"])
        self.assertIn("hdr", summary["signals"])  # the other signals are published, not judged

    def test_p11_a_mean_of_3e_minus_3_on_one_footprint_fails_per_channel(self):
        self.shift("O-guide-material", 1, slice(0, 4), slice(0, 4), 3e-3)  # metallic of decal 0 only
        code, reasons, summary = self.judge()
        self.assertEqual(code, 1)
        self.assertEqual(len(reasons), 1)
        self.assertIn("metallic", reasons[0])
        self.assertIn("footprint-0", reasons[0])
        self.assertAlmostEqual(summary["signals"]["guide-material"]["mean_abs"]["metallic"]["footprint-0"], 3e-3, places=6)
        self.assertAlmostEqual(summary["signals"]["guide-material"]["mean_abs"]["metallic"]["union"], 1.5e-3, places=6)  # the union alone would pass
        self.assertAlmostEqual(summary["signals"]["guide-material"]["mean_abs"]["roughness"]["union"], 0.0, places=9)

    def test_p11_the_same_error_spread_over_twice_the_area_passes(self):
        self.shift("O-guide-material", 1, slice(0, 4), slice(0, 4), 1.5e-3)
        self.shift("O-guide-material", 1, slice(4, 8), slice(8, 12), 1.5e-3)
        code, reasons, _ = self.judge()
        self.assertEqual((code, reasons), (0, []))

    def test_p11_an_albedo_channel_is_judged_too(self):
        self.shift("O-guide-albedo", 1, slice(4, 8), slice(8, 12), 3e-3)
        code, reasons, _ = self.judge()
        self.assertEqual(code, 1)
        self.assertIn("guide-albedo g", reasons[0])

    def test_p11_below_90_percent_judged_is_void(self):
        image = np.array(self.data["O-guide-albedo"]["pfm"])
        image[0:2, 0:4] = 0.0  # 8 of the 32 footprint pixels are invalid in the overflow capture
        self.data["O-guide-albedo"]["pfm"] = image
        with self.assertRaises(overflow.InvalidRun):
            self.judge()


class NormalPlanCases(unittest.TestCase):  # ticket 40 (brief 40b)
    """P7: the plans of the normal form."""

    def test_p7_the_plan_of_the_normal_scenes(self):
        for scene in ("decal-normal-plane", "decal-normal-sphere"):
            with self.subTest(scene=scene):
                p = overflow.plan(scene, None)
                self.assertEqual((p["mode"], p["verdict"], p["snap"]), ("R", "dec6", "M-guide-normal"))
                self.assertEqual([r.name for r in p["runs"]], LIT_NAMES)
                self.assertEqual([r.name for r in p["runs"] if r.snap], ["M-guide-normal"])
                for run in p["runs"]:
                    expected = literal(run.name, scene, run.signal, "R", OVERFLOW_ARGS if run.name.startswith("O-") else "", snap=run.name == "M-guide-normal")
                    self.assertEqual(dc.build_command(BINARY, OUT, run, "R", False), expected, run.name)
                self.assertEqual(overflow.SCENES[scene], (None, "normal"))

    def test_p7_the_control_plan_is_one_pair_on_guide_normal(self):
        for scene in ("decal-normal-plane", "decal-normal-sphere"):
            with self.subTest(scene=scene):
                p = overflow.plan(scene, "no-overflow")
                self.assertEqual([(r.name, extras_of(r), r.snap) for r in p["runs"]],
                                 [("M-guide-normal", "", True), ("O-guide-normal-noov", f"{OVERFLOW_ARGS} {NO_OVERFLOW_ARGS}", False)])
                self.assertEqual(p["pairs"], [("guide-normal", "M-guide-normal", "O-guide-normal-noov")])
                self.assertEqual(p["overflow_runs"], {"O-guide-normal-noov"})
                self.assertEqual(p["snap"], "M-guide-normal")

    def test_p7_a_form_is_a_value_error(self):
        for rig in ("decal-normal-plane+hdr", "decal-normal-sphere+fog", "decal-normal-plane+pair"):
            with self.subTest(rig=rig), self.assertRaises(ValueError):
                overflow.plan(rig, None)


class NormalJudgeCases(unittest.TestCase):
    """P8: `judge_normal` through direct `judge` calls on synthetic data; `decal_normal_surfaces` is patched to return typed masks (a 16 x 8
    image: the footprint is the 8 x 4 block at the top left, its band the first row of it)."""
    HEIGHT, WIDTH = 8, 16

    def setUp(self):
        self.plan = overflow.plan("decal-normal-plane", None)
        self.inside = np.zeros((self.HEIGHT, self.WIDTH), dtype=bool)
        self.inside[0:8, 0:4] = True
        self.band = np.zeros((self.HEIGHT, self.WIDTH), dtype=bool)
        self.band[0, 0:2] = True
        self.data = {}
        for run in self.plan["runs"]:
            image = np.zeros((self.HEIGHT, self.WIDTH, 3), dtype=np.float32) + np.array(SIGNAL_VALUE.get(run.signal, (0.0, 0.0, 0.0)), dtype=np.float32)
            self.data[run.name] = {"pfm": image, "pfm_bytes": b"", "snap": "/fake/snap", "report": {"decals": {"unapplied_overflow_frames_total": 0}}}

    def judge(self, plan=None):
        fake = {"inside": self.inside, "band": self.band, "facing": np.ones((self.HEIGHT, self.WIDTH))}
        summary = {"signals": {}, "lobe_guide": {}}
        with mock.patch.object(f16_reference, "decal_normal_surfaces", mock.Mock(return_value=fake)) as patched, \
                mock.patch.object(overflow, "roi", side_effect=AssertionError("roi() must not be called")):
            code, reasons = overflow.judge(plan or self.plan, self.data, summary)
        patched.assert_called_once_with("/fake/snap", "normal-plane" if plan is None else "normal-sphere")
        return code, reasons, summary

    def turn(self, name, y, x, degrees):
        image = np.array(self.data[name]["pfm"])
        t = float(np.radians(degrees))
        image[y, x] = (float(np.sin(t)), float(np.cos(t)), 0.0)  # the typed (0, 1, 0) turned about z
        self.data[name]["pfm"] = image

    def test_p8_equal_captures_are_met_and_the_numbers_are_published(self):
        code, reasons, summary = self.judge()
        self.assertEqual((code, reasons), (0, []))
        self.assertEqual(summary["roi"], {"footprint": 32, "roi": 30, "band": 2})
        self.assertEqual(summary["signals"]["guide-normal"]["max_angle_degrees"], 0.0)
        self.assertIn("hdr", summary["signals"])  # the other signals are published, not judged

    def test_p8_0_1_degrees_on_one_roi_pixel_is_met_and_0_3_degrees_fails(self):
        self.turn("O-guide-normal", 3, 2, 0.1)
        code, reasons, summary = self.judge()
        self.assertEqual((code, reasons), (0, []))
        self.assertAlmostEqual(summary["signals"]["guide-normal"]["max_angle_degrees"], 0.1, places=4)
        self.turn("O-guide-normal", 3, 2, 0.3)
        code, reasons, _ = self.judge()
        self.assertEqual(code, 1)
        self.assertIn("guide-normal max angle", reasons[0])

    def test_p8_the_band_is_not_judged(self):
        self.turn("O-guide-normal", 0, 1, 5.0)  # a band pixel
        code, reasons, _ = self.judge()
        self.assertEqual((code, reasons), (0, []))

    def test_p8_below_90_percent_is_void(self):
        image = np.array(self.data["O-guide-normal"]["pfm"])
        image[1:5, 0:4] = 0.0  # 16 of the 32 footprint pixels are invalid in the overflow capture; the band (2) is then 12.5 % of what remains
        self.data["O-guide-normal"]["pfm"] = image
        with self.assertRaises(overflow.InvalidRun):
            self.judge()

    def test_p8_the_sphere_uses_its_own_rig(self):
        p = overflow.plan("decal-normal-sphere", None)
        for run in p["runs"]:
            self.data[run.name] = self.data[next(r.name for r in self.plan["runs"] if r.signal == run.signal and r.name[0] == run.name[0])]
        code, reasons, summary = self.judge(p)
        self.assertEqual((code, reasons), (0, []))
        self.assertIn("facing_subset_max_angle_degrees", summary["signals"]["guide-normal"])

    def test_p8_an_unknown_form_keeps_the_invalid_run(self):
        with mock.patch.dict(overflow.SCENES, {"decal-normal-plane": (None, "polar")}), self.assertRaises(overflow.InvalidRun) as caught:
            overflow.judge(self.plan, {}, {})
        self.assertIn("no ticket writes it", str(caught.exception))


class EndToEndCases(Harness):
    """P6: `main` against the fake renderer."""

    def stem_order(self):
        return [call[call.index("--capture-linear") + 1].rsplit("/", 1)[1][:-4] for call in self.calls()]

    def test_met_and_failed_runs_record_every_process(self):
        for rig, count in (("decal-footprint", 12), ("decal-footprint-unlit", 6)):
            with self.subTest(rig=rig):
                self.prepare(rig)
                summary = self.verdict(0)
                self.assertEqual(self.stem_order(), [r.name for r in self.plan["runs"]])
                self.assertEqual(len(summary["runs"]), count)
                self.assertIn("gate met", self.stdout)
                self.assertEqual((summary["rig"], summary["scene"], summary["control"], summary["reason"]), (rig, rig, None, ""))
                self.assertEqual(sorted(summary["report_checks"]), sorted(n for n in self.plan["overflow_runs"]))
        self.prepare("decal-footprint")
        self.with_error("O-guide-albedo", 10, 10, 0, 0.1)
        self.verdict(1)
        self.assertIn("gate failed", self.stdout)

    def test_an_unapplied_overflow_counter_outside_the_control_fails_the_gate(self):
        self.prepare("decal-footprint")
        self.canned("O-guide-albedo", report_update={"decals": {"unapplied_overflow_frames_total": 128}})
        summary = self.verdict(1)
        self.assertIn("unapplied_overflow_frames_total", summary["reason"])
        self.assertIn("regression guard", summary["reason"])
        self.assertEqual(summary["report_checks"]["O-guide-albedo"]["unapplied_overflow_frames_total"], 128)

    def test_a_lobe_guide_fail_is_a_gate_reason_on_an_m_run_and_invalid_on_an_o_run(self):
        self.prepare("decal-features-restir+lobe-guide")
        self.verdict(0)
        self.prepare("decal-features-restir+lobe-guide")
        fail_log = LOBE_PASS.format(frame=63) + "\n" + LOBE_FAIL.format(frame=127) + "\n" + PIPELINES + "EXIT 1\n"
        self.canned("M-hdr", log=fail_log, exit_code=1)
        summary = self.verdict(1)
        self.assertIn("lobe guide FAIL", summary["reason"])
        self.assertEqual(summary["lobe_guide"]["M-hdr"][1][5], "FAIL")
        self.prepare("decal-features-restir+lobe-guide")
        self.canned("O-hdr", log=OVERFLOW_SUMMARY + fail_log, exit_code=1)
        summary = self.verdict(3)
        self.assertIn("another self-check fails", summary["reason"])

    def test_the_control(self):
        footprint = (slice(10, 14), slice(10, 14))
        self.masks["inside"][footprint] = 1
        self.prepare("decal-footprint", "no-overflow")
        decorated = np.array(self.image("guide-albedo"))
        decorated[footprint] = 0.9
        self.canned("M-guide-albedo", image=decorated)  # the meshlet path decorates, the undecorated overflow path shows the stage grey
        summary = self.verdict(1, control="no-overflow")
        self.assertEqual(self.stem_order(), [r.name for r in self.plan["runs"]])
        self.assertGreaterEqual(summary["signals"]["guide-albedo"]["footprints_max_abs"][0], 0.3)
        self.assertTrue(summary["control_discriminates"])
        self.assertEqual(summary["report_checks"]["O-guide-albedo-noov"]["unapplied_overflow_frames_total"], 128)
        self.assertIn("control no-overflow", self.stdout)
        # the switch did not act: the counter is 0 under the control
        self.prepare("decal-footprint", "no-overflow")
        self.canned("O-guide-albedo-noov", report_update={"decals": {"unapplied_overflow_frames_total": 0}})
        summary = self.verdict(3, control="no-overflow")
        self.assertIn("did not act", summary["reason"])
        # a control whose images agree does not discriminate: the gate is met (the runner flags it)
        self.prepare("decal-footprint", "no-overflow")
        self.verdict(0, control="no-overflow")

    def test_an_overflow_run_that_exits_zero_is_invalid(self):
        self.prepare("decal-footprint")
        self.canned("O-guide-albedo", log=PIPELINES + "EXIT 0\n", exit_code=0)
        summary = self.verdict(3)
        self.assertIn("overflow not forced", summary["reason"])

    def test_a_meshlet_run_with_a_non_zero_exit_is_invalid(self):
        self.prepare("decal-footprint")
        self.canned("M-hdr", log=PIPELINES + "EXIT 1\n", exit_code=1)
        self.verdict(3)

    def test_an_exception_in_the_judge_is_an_invalid_run_with_a_summary(self):
        self.prepare("decal-footprint")
        with mock.patch.object(overflow, "judge", side_effect=RuntimeError("bug")):
            self.verdict(3)
        self.assertIn("RuntimeError", self.summary()["reason"])
        self.assertEqual(len([line for line in self.stderr.splitlines() if line.strip()]), 1)

    def test_an_unwritable_summary_is_invalid(self):
        self.prepare("decal-footprint")
        (self.outdir / "summary.json").mkdir(parents=True)
        self.assertEqual(self.run_main(), 3)
        self.assertIn("summary.json", self.stderr)
        self.assertIn("invalid run", self.stdout)

    def test_an_exhausted_budget_is_invalid_and_starts_nothing(self):
        self.prepare("decal-footprint")
        with mock.patch.object(overflow, "BUDGET_SECONDS", 0):
            summary = self.verdict(3)
        self.assertEqual(self.calls(), [])
        self.assertIn("budget", summary["reason"])

    def test_usage_errors_exit_2_without_a_run(self):
        self.prepare("decal-footprint")
        for rig, control in (("nonsense", None), ("decal-footprint+pair", None), ("decal-footprint-unlit", "no-overflow"),
                             ("decal-footprint", "bogus"), ("decal-equals-material-unlit", None)):
            with self.subTest(rig=rig, control=control):
                self.assertEqual(self.run_main(rig, control), 2)
        self.assertEqual(self.run_main(binary=self.tmp / "missing"), 2)
        self.assertEqual(overflow.main([]), 2)
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.outdir / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
