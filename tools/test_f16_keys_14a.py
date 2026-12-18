#!/usr/bin/env python3
"""F16 ticket 14a (runner side, brief 14a1): tests of tools/f16_keys/14a.py (the LIT-1 key `lit-grid`, the light-limit key `lit-limit`
and the seven lit captures) and of tools/f16_lit_compare.py (no GPU process: the registry, the plan mode and synthetic captures in
temporary folders).

Every expected value below is typed from the brief or the ticket (the rig numbers, the thresholds p99 1 % / max 3 %, the options of the
capture line), never produced by the code under test.

Run offline (also `ctest -R f16_keys_14a_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_14a.py [Class ...]
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import math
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
import f16_reference as ref  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
W, H = 1280, 720
NINE = ["lit-grid-opaque", "lit-grid-alpha1", "lit-grid-alpha1@sun", "lit-grid", "lit-limit-12", "lit-limit-8ref", "lit-limit-7ref",
        "lit-limit", "lit-grid-half"]
THRESHOLDS = {"common": {"floor_fraction": 0.05, "roi_min_fraction": 0.9}, "gates": {"lit1": {"p99": 0.01, "max": 0.03}}}


def load_module_14a():
    spec = importlib.util.spec_from_file_location("f16_keys_14a_under_test", KEYS_DIR / "14a.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-14a-")).resolve()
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
    def test_a_the_keys_are_active_and_the_placeholder_is_retired(self):
        for name in ("lit-grid", "lit-limit"):
            self.assertIn(name, self.registry.activated, name)
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
            self.assertEqual(self.registry.keys[name]["owner"], "14a", name)
            self.assertEqual(self.registry.keys[name]["module"], "14a", name)
        self.assertIn("pending:LIT-1:14a", self.registry.retired)
        self.assertEqual(f16_check.key_state(self.registry, "pending:LIT-1:14a"), "retired")
        table = f16_check.gate_table(self.registry)
        self.assertTrue(table["LIT-1"]["active"])
        self.assertEqual(table["LIT-1"]["keys"], ["lit-grid", "vc-lit-blend", "cull-lit"])
        self.assertIn("lit-pair", self.registry.kinds)
        self.assertIn("lit-limit", self.registry.kinds)
        for name in NINE:
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
        for name in NINE:
            self.assertEqual(self.registry.keys[name]["owner"], "14a", name)
            self.assertEqual(self.registry.keys[name]["module"], "14a", name)


class PlanMode(Env):
    def test_b_lit_grid_is_planned_with_its_long_captures_and_the_sun_control(self):
        code, lines, document, out = self.plan("lit-grid")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# lit-grid: active (ticket 14a, gate LIT-1)", lines)
        plan = document["plan"]
        for name in ("lit-grid-opaque", "lit-grid-alpha1", "lit-grid-alpha1@sun"):
            self.assertIn(name, plan)
        self.assertNotIn("capture", plan["lit-grid"])
        sun = plan["lit-grid-alpha1@sun"]["capture"]
        text = " ".join(sun)
        self.assertIn("--debug-transparency-corrupt sun", text)
        self.assertIn("--frames 128", text)
        self.assertIn("--capture-linear-frame 127", text)
        self.assertIn("--export-reference-frame 127", text)
        self.assertIn("--lighting-seed 1", text)
        self.assertIn("--specular-ms on", text)
        self.assertIn("--material-scenario lit-grid-alpha1", text)
        self.assertNotIn("--frames 8 ", text + " ")
        self.assertNotIn("--capture-linear-frame 7 ", text + " ")
        plain = " ".join(plan["lit-grid-alpha1"]["capture"])
        self.assertNotIn("--debug-transparency-corrupt", plain)
        self.assertIn("--material-scenario lit-grid-opaque", " ".join(plan["lit-grid-opaque"]["capture"]))


class ModuleText(unittest.TestCase):
    def test_c_nine_key_lines_and_stdlib_imports(self):
        text = (KEYS_DIR / "14a.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 9)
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
    def test_d_the_grid_mask_projects_the_spheres(self):
        mask = lit.grid_mask(W, H)
        self.assertEqual(mask.shape, (H, W))
        self.assertEqual(mask.dtype, bool)
        self.assertTrue(mask[360, 640])  # sphere (row 2, column 3) at (0, 2, 0): the optical axis
        self.assertTrue(mask[360, 639])
        self.assertFalse(mask[0, 0])
        tan30 = math.tan(math.radians(30.0))
        for row in range(5):
            for column in range(7):
                x, y = -3.0 + column, float(row)
                i = int(math.floor((1.0 + x / (5.5 * tan30 * W / H)) * W / 2.0))
                j = int(math.floor((1.0 - (y - 2.0) / (5.5 * tan30)) * H / 2.0))
                self.assertTrue(mask[j, i], (row, column))
        # The silhouette of one sphere: about 45 px radius (0.4 m at 5.5 m, 60 degrees over 720 px).
        self.assertTrue(mask[360, 640 + 40])
        self.assertFalse(mask[360, 640 + 52])
        self.assertFalse(mask[360, 640 + 60])  # between two spheres (centres 1 m = 112 px apart)

    def test_d_the_pane_mask_is_the_pane_square(self):
        mask = lit.pane_mask(W, H)
        self.assertTrue(mask[360, 640])
        self.assertFalse(mask[0, 0])
        # Camera (0, 1.5, 4): 1.5 m at 4 m is 1.5 / (4 tan 30) x 360 = 233.8 px from the centre.
        self.assertTrue(mask[360, 640 + 230])
        self.assertFalse(mask[360, 640 + 238])
        self.assertTrue(mask[360 + 230, 640])
        self.assertFalse(mask[360 + 238, 640])

    def test_d_erode(self):
        image = np.zeros((5, 5), dtype=bool)
        image[1:4, 1:4] = True
        eroded = lit.erode(image)
        self.assertEqual(int(eroded.sum()), 1)
        self.assertTrue(eroded[2, 2])
        full = np.ones((4, 4), dtype=bool)
        self.assertEqual(int(lit.erode(full).sum()), 4)  # the image border counts as False
        self.assertEqual(int(((~lit.erode(image)) & image).sum()), 8)  # the one-pixel band


class Metric(unittest.TestCase):
    @staticmethod
    def images(scale):
        mask = lit.grid_mask(W, H)
        reference = np.full((H, W, 3), 0.2, dtype=np.float32)
        reference[mask] = 0.5
        candidate = reference.copy()
        candidate[mask] = reference[mask] * np.float32(scale)
        return mask, reference, candidate

    def test_e_a_scaled_candidate_is_measured(self):
        mask, reference, candidate = self.images(1.004)
        result = lit.lit1(candidate, reference, mask, THRESHOLDS)
        self.assertAlmostEqual(result["p99"], 0.004, places=4)
        self.assertAlmostEqual(result["max"], 0.004, places=4)
        self.assertGreater(result["kept_fraction"], 0.9)
        self.assertFalse(result["void"])
        self.assertEqual(result["mask_pixels"], int(mask.sum()))
        self.assertEqual(result["roi_pixels"], int(lit.erode(mask).sum()))
        _, reference, candidate = self.images(0.5)
        failing = lit.lit1(candidate, reference, mask, THRESHOLDS)
        self.assertAlmostEqual(failing["max"], 0.5, places=4)
        self.assertGreater(failing["max"], THRESHOLDS["gates"]["lit1"]["max"])

    def test_e_a_mask_of_isolated_pixels_is_void(self):
        mask = np.zeros((H, W), dtype=bool)
        mask[::2, ::2] = True
        mask[1::2, 1::2] = True  # a checkerboard: no pixel has all its neighbours
        reference = np.full((H, W, 3), 0.5, dtype=np.float32)
        result = lit.lit1(reference, reference, mask, THRESHOLDS)
        self.assertTrue(result["void"])
        self.assertEqual(result["kept_fraction"], 0.0)
        self.assertEqual(result["roi_pixels"], 0)

    def test_e_exact_compares_the_float_bits(self):
        mask = np.zeros((4, 4), dtype=bool)
        mask[1:3, 1:3] = True
        a = np.full((4, 4, 3), 0.25, dtype=np.float32)
        b = a.copy()
        self.assertEqual(lit.exact(a, b, mask), {"pixels": 4, "differing": 0})
        b[1, 1, 2] = np.nextafter(np.float32(0.25), np.float32(1.0))
        self.assertEqual(lit.exact(a, b, mask), {"pixels": 4, "differing": 1})
        b[0, 0, 0] = 9.0  # outside the mask
        self.assertEqual(lit.exact(a, b, mask), {"pixels": 4, "differing": 1})
        a[2, 2] = np.float32(0.0)
        b[2, 2] = np.float32(-0.0)  # equal as numbers, different bits
        self.assertEqual(lit.exact(a, b, mask)["differing"], 2)


class Evaluators(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module_14a()

    def write(self, out, key, image):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        reftests.write_pfm_bytes(folder / "engine.pfm", image)

    def pair(self, control_scale, candidate_scale=1.004, skip=None):
        out = self.fresh()
        mask = lit.grid_mask(W, H)
        reference = np.full((H, W, 3), 0.2, dtype=np.float32)
        reference[mask] = 0.5

        def scaled(scale):
            image = reference.copy()
            image[mask] = reference[mask] * np.float32(scale)
            return image

        images = {"lit-grid-opaque": reference, "lit-grid-alpha1": scaled(candidate_scale), "lit-grid-alpha1@sun": scaled(control_scale)}
        for key, image in images.items():
            if key != skip:
                self.write(out, key, image)
        folder = f16_check.key_dir(out, "lit-grid")
        return self.mod.lit_pair(None, "lit-grid", self.registry.keys["lit-grid"], folder), folder

    def test_f_the_pair_passes_and_its_sun_control_fails_the_gate(self):
        result, folder = self.pair(0.5)
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["void"])
        self.assertAlmostEqual(result["max"], 0.004, places=4)
        self.assertTrue(result["controls"]["sun"]["fails_gate"])
        self.assertAlmostEqual(result["controls"]["sun"]["max"], 0.5, places=4)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_f_a_candidate_over_the_gate_fails(self):
        result, _ = self.pair(0.5, candidate_scale=1.05)
        self.assertFalse(result["pass"])
        self.assertAlmostEqual(result["max"], 0.05, places=3)

    def test_f_a_missing_capture_names_the_key_to_select(self):
        result, _ = self.pair(0.5, skip="lit-grid-alpha1@sun")
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("missing "), result)
        self.assertIn("select lit-grid-alpha1@sun", result["reason"])

    def test_f_a_control_equal_to_the_candidate_blocks_the_run(self):
        result, _ = self.pair(1.004)
        self.assertTrue(result["pass"])
        self.assertFalse(result["controls"]["sun"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def limit(self, flip_12=False, seven_same=False, skip=None):
        out = self.fresh()
        rng = np.random.default_rng(7)
        base = rng.random((H, W, 3), dtype=np.float32)
        c12 = base.copy()
        c8 = base.copy()
        c7 = base.copy()
        if not seven_same:
            c7[360, 640, 1] = np.float32(base[360, 640, 1] + np.float32(0.25))
        if flip_12:
            c12.view(np.uint32)[360, 640, 0] ^= 1
        for key, image in (("lit-limit-12", c12), ("lit-limit-8ref", c8), ("lit-limit-7ref", c7)):
            if key != skip:
                self.write(out, key, image)
        folder = f16_check.key_dir(out, "lit-limit")
        return self.mod.lit_limit(None, "lit-limit", self.registry.keys["lit-limit"], folder), folder

    def test_g_identical_captures_pass_and_the_seven_light_control_fails_the_gate(self):
        result, folder = self.limit()
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["same"]["differing"], 0)
        self.assertGreater(result["same"]["pixels"], 0)
        self.assertTrue(result["controls"]["7ref"]["fails_gate"])
        self.assertEqual(result["controls"]["7ref"]["differing"], 1)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_g_a_one_bit_change_inside_the_pane_fails(self):
        result, _ = self.limit(flip_12=True)
        self.assertFalse(result["pass"])
        self.assertEqual(result["same"]["differing"], 1)

    def test_g_a_seven_light_capture_equal_to_the_reference_does_not_discriminate(self):
        result, _ = self.limit(seven_same=True)
        self.assertTrue(result["pass"])
        self.assertFalse(result["controls"]["7ref"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_g_a_missing_capture_names_the_key_to_select(self):
        result, _ = self.limit(skip="lit-limit-8ref")
        self.assertFalse(result["pass"])
        self.assertIn("select lit-limit-8ref", result["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
