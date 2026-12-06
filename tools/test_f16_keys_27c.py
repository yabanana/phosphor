#!/usr/bin/env python3
"""F16 closure round (attempt 7), ticket 27c case (iv): tests of tools/f16_keys/27c.py (`ras-foreground@emitter-soft`, kind
`ras1-exit-soft`).  No GPU process: the registry, the plan mode and synthetic captures in temporary folders; 27b's `ras1_exit` (RAS-1 of the
slab, tested by tools/test_f16_keys_27b.py) is replaced by a canned result here, the soft-fade evidence is computed over the images.

Run offline (also `ctest -R f16_keys_27c_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_27c.py [Class ...]
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import pathlib
import shutil
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
SOFT = "ras-foreground@emitter-soft"
SOFT_OPAQUE = "ras-foreground/emitter=soft@opaque"
HARD = "ras-foreground@emitter"
MODEL = "ras-foreground@model"
W, H = 64, 48


def load_module(stem, label=""):
    spec = importlib.util.spec_from_file_location(f"f16_keys_{stem}_under_test{label}", KEYS_DIR / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Registry(unittest.TestCase):
    def setUp(self):
        self.registry = f16_check.load_registry()

    def test_the_keys_and_their_states(self):
        keys = self.registry.keys
        self.assertEqual(f16_check.key_state(self.registry, SOFT_OPAQUE), "support")
        self.assertEqual(f16_check.key_state(self.registry, SOFT), "active")
        spec = keys[SOFT]
        self.assertEqual((spec["gate"], spec["threshold"], spec["owner"], spec["kind"], spec["scene"], spec["gated"]),
                         ("RAS-1", "ras1", "27c", "ras1-exit-soft", "ras-foreground/emitter=soft", True))
        self.assertEqual(spec["controls"], ["no-foreground-test", "no-fade"])
        self.assertEqual(spec["needs"], [SOFT_OPAQUE, HARD, MODEL])
        self.assertEqual(spec["extra"], keys[HARD]["extra"])  # the hard emitter's capture line, only the scene differs
        self.assertEqual(keys[SOFT_OPAQUE]["extra"], keys["ras-foreground/emitter=1@opaque"]["extra"])
        self.assertIn(SOFT, f16_check.gate_table(self.registry)["RAS-1"]["keys"])
        self.assertEqual(f16_check._numbers(spec), [])

    def test_the_plan_lists_the_capture_lines(self):
        out = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-27c-")).resolve()
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        argv = ["--out", str(out), "--binary", "/b/phosphor"]
        for key in (SOFT, SOFT_OPAQUE, HARD, "ras-foreground/emitter=1@opaque", MODEL, "ras-foreground@opaque"):
            argv += ["--only", key]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = f16_check.main(argv)
            except SystemExit as exit_:
                code = exit_.code
        self.assertEqual(code, 0)
        plan = json.loads((out / "plan.json").read_text())["plan"]
        text = " ".join(plan[SOFT]["capture"]) + " "
        self.assertIn(" --material-scenario ras-foreground/emitter=soft ", text)
        self.assertIn(" --capture-linear-signal hdr ", text)
        self.assertIn(" --transmission raster ", text)
        opaque = " ".join(plan[SOFT_OPAQUE]["capture"]) + " "
        self.assertIn(" --material-scenario ras-foreground/emitter=soft ", opaque)
        self.assertIn(" --capture-linear-signal opaque ", opaque)

    def test_the_constants_are_the_documented_ones(self):
        module = load_module("27c")
        self.assertEqual((module.SOFT_RATIO_MIN, module.SOFT_RATIO_MAX), (0.2, 0.8))
        self.assertEqual((module.EMITTER_DELTA, module.EMITTER_MIN_PIXELS), (0.02, 500))
        self.assertEqual(module.ACTIVATES, [SOFT])


class SoftFade(unittest.TestCase):
    """The evidence over synthetic images: a base image, the hard emitter (a patch of +0.5 on all channels over 40 x 20 pixels) and a soft
    emitter that adds `strength` times that patch."""

    def setUp(self):
        self.module = load_module("27c")
        self.base = np.full((H, W, 3), 0.25, dtype=np.float32)
        self.patch = np.zeros((H, W, 3), dtype=np.float32)
        self.patch[10:30, 5:45] = 0.5  # 800 pixels, summed |delta| 1.5 each

    def image(self, strength):
        return (self.base + np.float32(strength) * self.patch).astype(np.float32)

    def test_half_strength_is_the_fade(self):
        evidence = self.module.soft_fade(np, self.image(0.5), self.image(1.0), self.base)
        self.assertEqual(evidence["emitter_pixels"], 800)
        self.assertAlmostEqual(evidence["soft_ratio"], 0.5, places=5)
        self.assertTrue(evidence["ok"])

    def test_the_bounds_are_strict(self):
        for strength, ok in ((1.0, False), (0.9, False), (0.81, False), (0.79, True), (0.5, True), (0.21, True), (0.19, False), (0.0, False)):
            with self.subTest(strength=strength):
                self.assertEqual(self.module.soft_fade(np, self.image(strength), self.image(1.0), self.base)["ok"], ok)

    def test_a_footprint_below_the_minimum_is_not_evidence(self):
        small = self.patch.copy()
        small[:] = 0.0
        small[0:10, 0:10] = 0.5  # 100 pixels
        evidence = self.module.soft_fade(np, self.base + small * np.float32(0.5), self.base + small, self.base)
        self.assertEqual(evidence["emitter_pixels"], 100)
        self.assertIsNone(evidence["soft_ratio"])
        self.assertFalse(evidence["ok"])

    def test_pixels_outside_the_hard_footprint_do_not_count(self):
        soft = self.image(0.5)
        soft[40:48, 50:60] += np.float32(5.0)  # a large difference far from the emitter (the slab's refraction, noise)
        self.assertAlmostEqual(self.module.soft_fade(np, soft, self.image(1.0), self.base)["soft_ratio"], 0.5, places=5)

    def test_the_no_fade_control_is_the_hard_capture(self):
        control = self.module.soft_fade(np, self.image(1.0), self.image(1.0), self.base)
        self.assertAlmostEqual(control["soft_ratio"], 1.0, places=6)
        self.assertFalse(control["ok"])


class Kind(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-27c-kind-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.module = load_module("27c")
        self.real = load_module("27b", "_for_27c_tests")
        self.base = np.full((H, W, 3), 0.25, dtype=np.float32)
        self.patch = np.zeros((H, W, 3), dtype=np.float32)
        self.patch[10:30, 5:45] = 0.5
        self.canned = {"pass": True, "mean": 0.001, "p99": 0.002, "controls": {"no-foreground-test": {"fails_gate": True}},
                       "evidence": {"particles_drawn_last": 3, "ok": True}}
        self.seen = []
        outer = self

        class Stub:
            _tools = staticmethod(outer.real._tools)
            _load = staticmethod(outer.real._load)
            _finish = staticmethod(outer.real._finish)

            @staticmethod
            def ras1_exit(context, name, spec, folder):
                outer.seen.append(list(spec["controls"]))
                return json.loads(json.dumps(outer.canned))

        self.module._module_27b = lambda: Stub

    def write(self, key, image):
        folder = f16_check.key_dir(self.tmp, key)
        folder.mkdir(parents=True, exist_ok=True)
        reftests.write_pfm_bytes(folder / "engine.pfm", image)
        return folder

    def run_kind(self, strength=0.5, hard=None, canned=None):
        if canned is not None:
            self.canned = canned
        folder = self.write(SOFT, (self.base + np.float32(strength) * self.patch).astype(np.float32))
        self.write(SOFT_OPAQUE, self.base)
        self.write(HARD, hard if hard is not None else (self.base + self.patch).astype(np.float32))
        self.write(MODEL, self.base)
        with contextlib.redirect_stdout(io.StringIO()):
            return self.module.ras1_exit_soft(None, SOFT, dict(self.registry.keys[SOFT]), folder), folder

    def test_a_fade_beside_a_valid_slab_passes_and_the_no_fade_control_fails(self):
        result, folder = self.run_kind(0.5)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["soft_fade"]["emitter_pixels"], 800)
        self.assertAlmostEqual(result["soft_fade"]["soft_ratio"], 0.5, places=5)
        self.assertTrue(result["controls"]["no-fade"]["fails_gate"])
        self.assertTrue(result["controls"]["no-foreground-test"]["fails_gate"])  # 27b's own control is kept
        self.assertEqual(self.seen, [["no-foreground-test"]])  # 27b never sees the control it cannot run
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_a_hard_particle_fails_the_gate(self):
        result, _ = self.run_kind(1.0)
        self.assertFalse(result["pass"])
        self.assertIn("outside (0.2, 0.8)", result["reason"])
        self.assertAlmostEqual(result["soft_fade"]["soft_ratio"], 1.0, places=6)

    def test_an_absent_particle_fails_the_gate(self):
        result, _ = self.run_kind(0.0)
        self.assertFalse(result["pass"])
        self.assertIn("soft fade", result["reason"])

    def test_a_failed_slab_keeps_its_reason_and_adds_the_fade(self):
        canned = {"pass": False, "mean": 0.5, "p99": 0.6, "controls": {"no-foreground-test": {"fails_gate": True}}, "reason": "RAS-1: mean 0.5"}
        result, _ = self.run_kind(1.0, canned=canned)
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("RAS-1: mean 0.5; soft fade"))

    def test_a_good_fade_does_not_rescue_a_failed_slab(self):
        canned = {"pass": False, "mean": 0.5, "p99": 0.6, "controls": {"no-foreground-test": {"fails_gate": True}}, "reason": "RAS-1: mean 0.5"}
        result, _ = self.run_kind(0.5, canned=canned)
        self.assertFalse(result["pass"])
        self.assertEqual(result["reason"], "RAS-1: mean 0.5")

    def test_a_missing_need_is_a_failure_with_its_controls(self):
        folder = self.write(SOFT, self.base)
        self.write(SOFT_OPAQUE, self.base)
        self.write(MODEL, self.base)  # the hard emitter's capture is absent
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.module.ras1_exit_soft(None, SOFT, dict(self.registry.keys[SOFT]), folder)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-foreground@emitter", result["reason"])

    def test_a_result_without_a_mean_is_returned_as_is(self):
        # 27b's answer for a missing capture of its own, or a column that does not apply (brief 26's F4 (ii)): nothing more to judge
        canned = {"pass": False, "reason": "missing x: select y", "controls": {}}
        result, _ = self.run_kind(0.5, canned=canned)
        self.assertEqual(result, canned)

    def test_a_shape_mismatch_is_an_invalid_run(self):
        folder = self.write(SOFT, self.base[:-1])
        self.write(SOFT_OPAQUE, self.base)
        self.write(HARD, (self.base + self.patch).astype(np.float32))
        self.write(MODEL, self.base)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError) as caught:
            self.module.ras1_exit_soft(None, SOFT, dict(self.registry.keys[SOFT]), folder)
        self.assertIn("ras1-exit-soft: invalid run", str(caught.exception))

    def test_the_real_27b_kind_judges_the_emitter_evidence_of_the_soft_scene(self):
        # 27b's ras1_exit reads the particle draw evidence for the soft scene too (EMITTER_SOFT_FIELD), through the real module
        self.assertEqual(self.real.EMITTER_FIELD, "emitter=1")
        self.assertEqual(self.real.EMITTER_SOFT_FIELD, "emitter=soft")
        source = (KEYS_DIR / "27b.py").read_text()
        self.assertIn("any(field in spec[\"scene\"].split(\"/\")[1:] for field in (EMITTER_FIELD, EMITTER_SOFT_FIELD))", source)


if __name__ == "__main__":
    unittest.main()
