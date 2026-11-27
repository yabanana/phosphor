#!/usr/bin/env python3
"""F16 ticket 15a (runner side, brief 15a1): tests of tools/f16_keys/15a.py (the LIT-2 key `lit-shadow@rt` and its five captures) and of
the LIT-2 additions of tools/f16_lit_compare.py (no GPU process: the registry, the plan mode and synthetic captures in temporary
folders).

Every expected value below is typed from the brief or the ticket (the rig pixels, the kept fraction, the thresholds p99 1 % / max 3 %,
the options of the capture lines), never produced by the code under test.

Run offline (also `ctest -R f16_keys_15a_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_15a.py [Class ...]
"""
from __future__ import annotations

import ast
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
import f16_lit_compare as lit  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
W, H = 1280, 720
SIX = ["lit-shadow-opaque@rt", "lit-shadow-opaque-f126@rt", "lit-shadow-alpha1@rt", "lit-shadow-alpha1@rt@visibility", "lit-shadow@rt",
       "lit-shadow-half@rt"]
NEEDS = SIX[:4]
THRESHOLDS = {"common": {"floor_fraction": 0.05, "roi_min_fraction": 0.9}, "gates": {"lit2": {"p99": 0.01, "max": 0.03}}}


def load_module_15a():
    spec = importlib.util.spec_from_file_location("f16_keys_15a_under_test", KEYS_DIR / "15a.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_RIG = {}


def rig():
    """The visible / shadow masks of the 1280 x 720 shadow rig, computed once."""
    if not _RIG:
        _RIG["masks"] = lit.shadow_rig(W, H)
    return _RIG["masks"]


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-15a-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def fresh(self):
        self.counter += 1
        return self.tmp / f"out{self.counter}"

    def plan(self, *keys):
        out = self.fresh()
        argv = ["--out", str(out), "--binary", BIN]
        for key in keys:
            argv += ["--only", key]
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = f16_check.main(argv)
            except SystemExit as exit_:
                code = exit_.code
        self.stderr = stderr.getvalue()
        document = json.loads((out / "plan.json").read_text()) if (out / "plan.json").is_file() else None
        return code, stdout.getvalue().splitlines(), document, out.resolve()


class Registry(Env):
    def test_a_the_key_is_active_and_the_placeholder_is_retired(self):
        self.assertIn("lit-shadow@rt", self.registry.activated)
        self.assertEqual(f16_check.key_state(self.registry, "lit-shadow@rt"), "active")
        self.assertEqual(self.registry.keys["lit-shadow@rt"]["owner"], "15a")
        self.assertEqual(self.registry.keys["lit-shadow@rt"]["module"], "15a")
        self.assertIn("pending:LIT-2:15a", self.registry.retired)
        self.assertEqual(f16_check.key_state(self.registry, "pending:LIT-2:15a"), "retired")
        self.assertEqual(f16_check.key_state(self.registry, "pending:LIT-2:15b"), "pending")
        table = f16_check.gate_table(self.registry)
        # The brief typed "active with keys [lit-shadow@rt]", but its own "pending:LIT-2:15b still pending" keeps the gate row incomplete
        # (gate_table lists pending keys and is active only when all are): the row lists both and is not yet active (brief 15a1 deviation).
        self.assertEqual(sorted(table["LIT-2"]["keys"]), ["lit-shadow@rt", "pending:LIT-2:15b"])
        self.assertFalse(table["LIT-2"]["active"])
        self.assertIn("lit2-pair", self.registry.kinds)
        for name in SIX:
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
            self.assertEqual(self.registry.keys[name]["owner"], "15a", name)
            self.assertEqual(self.registry.keys[name]["module"], "15a", name)


class PlanMode(Env):
    def test_b_lit_shadow_is_planned_with_its_four_long_captures(self):
        code, lines, document, out = self.plan("lit-shadow@rt")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# lit-shadow@rt: active (ticket 15a, gate LIT-2)", lines)
        plan = document["plan"]
        for name in NEEDS:
            self.assertIn(name, plan)
        self.assertNotIn("capture", plan["lit-shadow@rt"])
        texts = {name: " ".join(plan[name]["capture"]) + " " for name in NEEDS}
        for name, text in texts.items():
            for part in ("--rt on", "--shadows rt", "--frames 128", "--lighting-seed 1", "--lighting legacy", "--atmosphere off"):
                self.assertIn(part, text, (name, part))
            self.assertNotIn("--frames 8 ", text, name)
        f126 = texts["lit-shadow-opaque-f126@rt"]
        self.assertIn("--capture-linear-frame 126", f126)
        self.assertIn("--export-reference-frame 126", f126)
        self.assertNotIn("--capture-linear-frame 127", f126)
        for name in ("lit-shadow-opaque@rt", "lit-shadow-alpha1@rt", "lit-shadow-alpha1@rt@visibility"):
            self.assertIn("--capture-linear-frame 127", texts[name], name)
            self.assertIn("--export-reference-frame 127", texts[name], name)
        for name, text in texts.items():
            self.assertEqual("--debug-transparency-corrupt visibility" in text, name == "lit-shadow-alpha1@rt@visibility", name)
        self.assertIn("--material-scenario lit-shadow-opaque", texts["lit-shadow-opaque@rt"])
        self.assertIn("--material-scenario lit-shadow-opaque", texts["lit-shadow-opaque-f126@rt"])
        self.assertNotIn("--material-scenario lit-shadow-opaque", texts["lit-shadow-alpha1@rt"])


class ModuleText(unittest.TestCase):
    def test_c_six_key_lines_and_stdlib_imports(self):
        text = (KEYS_DIR / "15a.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 6)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
        imported = set()
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        self.assertTrue(imported <= {"json", "pathlib", "re", "sys"}, imported)
        self.assertNotIn("numpy", imported)


class Masks(unittest.TestCase):
    def test_d_the_rig_pixels(self):
        visible, shadow = rig()
        self.assertEqual(visible.shape, (H, W))
        self.assertEqual(shadow.shape, (H, W))
        self.assertEqual(visible.dtype, bool)
        self.assertEqual(shadow.dtype, bool)
        self.assertTrue(visible[360, 640])
        self.assertFalse(shadow[360, 640])
        for row, column in ((360, 716), (448, 449), (475, 535)):  # the sphere's, the plate's and the bar's umbra
            self.assertTrue(visible[row, column], (row, column))
            self.assertTrue(shadow[row, column], (row, column))
        self.assertFalse(visible[0, 0])
        self.assertFalse(visible[719, 1279])

    def test_d_the_kept_fraction_and_the_shadowed_share(self):
        visible, shadow = rig()
        image = np.full((H, W, 3), 0.5, dtype=np.float32)
        result = lit.lit2(image, image, visible, shadow, THRESHOLDS)
        self.assertGreaterEqual(result["kept_fraction"], 0.95)
        self.assertLessEqual(result["kept_fraction"], 0.96)
        self.assertFalse(result["void"])
        share = int((visible & shadow).sum()) / int(visible.sum())
        self.assertGreaterEqual(share, 0.06)
        self.assertLessEqual(share, 0.08)

    def test_d_dilate(self):
        image = np.zeros((7, 7), dtype=bool)
        image[3, 3] = True
        grown = lit.dilate(image, 2)
        self.assertEqual(int(grown.sum()), 25)
        self.assertTrue(grown[1, 1])
        self.assertFalse(grown[0, 0])
        corner = np.zeros((7, 7), dtype=bool)
        corner[0, 0] = True
        self.assertEqual(int(lit.dilate(corner, 2).sum()), 9)  # the image border counts as False and cuts the window


class Metric(unittest.TestCase):
    @staticmethod
    def images():
        visible, shadow = rig()
        reference = np.full((H, W, 3), 0.2, dtype=np.float32)
        reference[visible & ~shadow] = 0.5
        reference[visible & shadow] = 0.1
        return visible, shadow, reference

    def test_e_a_scaled_candidate_is_measured(self):
        visible, shadow, reference = self.images()
        candidate = reference.copy()
        candidate[visible] = reference[visible] * np.float32(1.004)
        result = lit.lit2(candidate, reference, visible, shadow, THRESHOLDS)
        self.assertAlmostEqual(result["p99"], 0.004, delta=1e-6)
        self.assertAlmostEqual(result["max"], 0.004, delta=1e-6)
        self.assertFalse(result["void"])
        self.assertEqual(result["mask_pixels"], int(visible.sum()))

    def test_e_an_unoccluded_sun_fails_inside_the_umbra(self):
        visible, shadow, reference = self.images()
        candidate = reference.copy()
        candidate[visible & shadow] = 0.5
        result = lit.lit2(candidate, reference, visible, shadow, THRESHOLDS)
        self.assertGreater(result["max"], 0.03)

    def test_e_the_band_is_excluded_and_a_roi_pixel_is_not(self):
        visible, shadow, reference = self.images()
        band = lit.dilate(visible & shadow, 2) & lit.dilate(visible & ~shadow, 2) & lit.erode(visible)
        self.assertGreater(int(band.sum()), 0)
        candidate = reference.copy()
        candidate[band] = reference[band] * np.float32(2.0)
        result = lit.lit2(candidate, reference, visible, shadow, THRESHOLDS)
        self.assertLessEqual(result["max"], 0.03)
        self.assertEqual(result["band_pixels"], int(band.sum()))
        one = reference.copy()
        one[360, 640] = reference[360, 640] * np.float32(2.0)  # a lit visible pixel far from every boundary
        failing = lit.lit2(one, reference, visible, shadow, THRESHOLDS)
        self.assertGreater(failing["max"], 0.03)


class Evaluators(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module_15a()

    def write(self, out, key, image):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        reftests.write_pfm_bytes(folder / "engine.pfm", image)

    def pair(self, control_scale=0.5, candidate_scale=1.004, noise_scale=1.001, skip=None):
        out = self.fresh()
        visible, shadow = rig()
        reference = np.full((H, W, 3), 0.2, dtype=np.float32)
        reference[visible & ~shadow] = 0.5
        reference[visible & shadow] = 0.1

        def scaled(scale):
            image = reference.copy()
            image[visible] = reference[visible] * np.float32(scale)
            return image

        images = {"lit-shadow-opaque@rt": reference, "lit-shadow-opaque-f126@rt": scaled(noise_scale),
                  "lit-shadow-alpha1@rt": scaled(candidate_scale), "lit-shadow-alpha1@rt@visibility": scaled(control_scale)}
        for key, image in images.items():
            if key != skip:
                self.write(out, key, image)
        folder = f16_check.key_dir(out, "lit-shadow@rt")
        return self.mod.lit2_pair(None, "lit-shadow@rt", self.registry.keys["lit-shadow@rt"], folder), folder

    def test_f_the_pair_passes_and_its_visibility_control_fails_the_gate(self):
        result, folder = self.pair()
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["void"])
        self.assertAlmostEqual(result["max"], 0.004, delta=1e-6)
        self.assertFalse(result["noise"]["noisy"])
        self.assertAlmostEqual(result["noise"]["max"], 0.001, delta=1e-6)
        self.assertTrue(result["controls"]["visibility"]["fails_gate"])
        self.assertAlmostEqual(result["controls"]["visibility"]["max"], 0.5, places=4)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_f_a_noisy_reference_fails_and_names_the_frame_count(self):
        result, _ = self.pair(noise_scale=1.02)
        self.assertFalse(result["pass"])
        self.assertTrue(result["noise"]["noisy"])
        self.assertIn("raise --frames", result["reason"])
        self.assertAlmostEqual(result["max"], 0.004, delta=1e-6)  # the candidate itself is within the gate

    def test_f_a_candidate_over_the_gate_fails(self):
        result, _ = self.pair(candidate_scale=1.05)
        self.assertFalse(result["pass"])
        self.assertFalse(result["noise"]["noisy"])
        self.assertAlmostEqual(result["max"], 0.05, places=3)

    def test_f_a_missing_capture_names_the_key_to_select(self):
        result, _ = self.pair(skip="lit-shadow-opaque-f126@rt")
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("missing "), result)
        self.assertIn("select lit-shadow-opaque-f126@rt", result["reason"])

    def test_f_a_control_equal_to_the_candidate_blocks_the_run(self):
        result, _ = self.pair(control_scale=1.004)
        self.assertTrue(result["pass"])
        self.assertFalse(result["controls"]["visibility"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))


if __name__ == "__main__":
    unittest.main(verbosity=1)
