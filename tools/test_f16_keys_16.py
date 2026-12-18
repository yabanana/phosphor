#!/usr/bin/env python3
"""F16 ticket 16 (runner side, brief 16b): tests of tools/f16_keys/16.py (the LIT-3 keys `gi-room@gi` and `gi-room@gi@rt` and their nine
captures) and of the LIT-3 additions of tools/f16_lit_compare.py (no GPU process: the registry, the plan mode and synthetic captures in
temporary folders).

Every expected value below is typed from the brief or the ticket (the patch pixels, the mask / roi counts, the kept fractions, the
threshold mean 5 %, the options of the capture lines), never produced by the code under test.

Run offline (also `ctest -R f16_keys_16_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_16.py [Class ...]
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
ELEVEN = ["gi-room-opaque@gi", "gi-room-opaque@gi@seed2", "gi-room-alpha1@gi", "gi-room-alpha1@gi@gi-normal", "gi-room@gi",
          "gi-room-opaque@gi@rt", "gi-room-opaque@gi@rt@seed2", "gi-room-alpha1@gi@rt", "gi-room-alpha1@gi@rt@gi-normal", "gi-room@gi@rt",
          "gi-room-half@gi"]
NEEDS = ELEVEN[:4]
NEEDS_RT = ELEVEN[5:9]
PATCH_NAMES = ["P1", "P2", "P3"]
THRESHOLDS = {"common": {"floor_fraction": 0.05, "roi_min_fraction": 0.9}, "gates": {"lit3": {"mean": 0.05}}}


def load_module_16():
    spec = importlib.util.spec_from_file_location("f16_keys_16_under_test", KEYS_DIR / "16.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_RIG = {}


def rig():
    """{name: (mask, roi)} of the 1280 x 720 gi-room patches, computed once."""
    if not _RIG:
        _RIG["patches"] = lit.gi_room_patches(W, H)
    return _RIG["patches"]


def union_mask():
    patches = rig()
    mask = np.zeros((H, W), dtype=bool)
    for name in PATCH_NAMES:
        mask |= patches[name][0]
    return mask


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-16-")).resolve()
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
        for key in ("gi-room@gi", "gi-room@gi@rt"):
            self.assertIn(key, self.registry.activated)
            self.assertEqual(f16_check.key_state(self.registry, key), "active")
            self.assertEqual(self.registry.keys[key]["owner"], "16")
            self.assertEqual(self.registry.keys[key]["module"], "16")
        self.assertIn("pending:LIT-3:16", self.registry.retired)
        self.assertEqual(f16_check.key_state(self.registry, "pending:LIT-3:16"), "retired")
        table = f16_check.gate_table(self.registry)
        self.assertEqual(sorted(table["LIT-3"]["keys"]), ["gi-room@gi", "gi-room@gi@rt"])
        self.assertTrue(table["LIT-3"]["active"])
        self.assertIn("lit3-pair", self.registry.kinds)
        for name in ELEVEN:
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
            self.assertEqual(self.registry.keys[name]["owner"], "16", name)
            self.assertEqual(self.registry.keys[name]["module"], "16", name)


class PlanMode(Env):
    def test_b_gi_room_is_planned_with_its_four_long_captures(self):
        code, lines, document, out = self.plan("gi-room@gi")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# gi-room@gi: active (ticket 16, gate LIT-3)", lines)
        plan = document["plan"]
        for name in NEEDS:
            self.assertIn(name, plan)
        self.assertNotIn("capture", plan["gi-room@gi"])
        texts = {name: " ".join(plan[name]["capture"]) + " " for name in NEEDS}
        for name, text in texts.items():
            for part in ("--rt on", "--lighting clustered", "--gi ddgi", "--gi-grid 16x8x16", "--gi-rays 64", "--frames 256",
                         "--capture-linear-frame 255", "--shadows off", "--atmosphere off"):
                self.assertIn(part, text, (name, part))
            self.assertNotIn("--frames 8 ", text, name)
            self.assertNotIn("--lighting legacy", text, name)
            self.assertEqual("--lighting-seed 2" in text, name == "gi-room-opaque@gi@seed2", name)
            if name != "gi-room-opaque@gi@seed2":
                self.assertIn("--lighting-seed 1", text, name)
            self.assertEqual("--debug-transparency-corrupt gi-normal" in text, name == "gi-room-alpha1@gi@gi-normal", name)
        for name in ("gi-room-opaque@gi", "gi-room-opaque@gi@seed2"):
            self.assertIn("--material-scenario gi-room-opaque", texts[name], name)
        for name in ("gi-room-alpha1@gi", "gi-room-alpha1@gi@gi-normal"):
            self.assertIn("--material-scenario gi-room-alpha1", texts[name], name)

    def test_b_the_rt_pair_uses_the_ray_traced_sun(self):
        code, lines, document, out = self.plan("gi-room@gi@rt")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# gi-room@gi@rt: active (ticket 16, gate LIT-3)", lines)
        plan = document["plan"]
        for name in NEEDS_RT:
            self.assertIn(name, plan)
            text = " ".join(plan[name]["capture"]) + " "
            self.assertIn("--shadows rt", text, name)
            self.assertNotIn("--shadows off", text, name)
            self.assertIn("--gi ddgi", text, name)


class ModuleText(unittest.TestCase):
    def test_c_eleven_key_lines_and_stdlib_imports(self):
        text = (KEYS_DIR / "16.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 11)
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
    def test_d_the_patch_pixels(self):
        patches = rig()
        self.assertEqual(sorted(patches), PATCH_NAMES)
        for name in PATCH_NAMES:
            mask, roi = patches[name]
            self.assertEqual(mask.shape, (H, W), name)
            self.assertEqual(roi.shape, (H, W), name)
            self.assertEqual(mask.dtype, bool, name)
            self.assertEqual(roi.dtype, bool, name)
        for name, (row, column) in (("P1", (292, 640)), ("P2", (292, 490)), ("P3", (292, 789))):  # the drafting agent's patch centroids
            self.assertTrue(patches[name][1][row, column], (name, row, column))
        for name in PATCH_NAMES:
            self.assertFalse(patches[name][0][100, 640], name)

    def test_d_the_counts_and_kept_fractions(self):
        patches = rig()
        counts = {"P1": ((3060, 3090), (3015, 3045)), "P2": ((1665, 1695), (1520, 1550)), "P3": ((1665, 1695), (1520, 1550))}
        for name, (mask_range, roi_range) in counts.items():
            mask, roi = patches[name]
            self.assertGreaterEqual(int(mask.sum()), mask_range[0], name)
            self.assertLessEqual(int(mask.sum()), mask_range[1], name)
            self.assertGreaterEqual(int(roi.sum()), roi_range[0], name)
            self.assertLessEqual(int(roi.sum()), roi_range[1], name)
            self.assertFalse(bool((roi & ~mask).any()), name)  # every roi is a subset of its mask
        kept = {name: int(patches[name][1].sum()) / int(patches[name][0].sum()) for name in PATCH_NAMES}
        self.assertGreaterEqual(kept["P1"], 0.98)
        for name in ("P2", "P3"):
            self.assertGreaterEqual(kept[name], 0.905, name)
            self.assertLessEqual(kept[name], 0.92, name)
        for first, second in (("P1", "P2"), ("P1", "P3"), ("P2", "P3")):
            self.assertFalse(bool((patches[first][0] & patches[second][0]).any()), (first, second))

    def test_d_the_erosion_rule_would_void_the_tilted_patches(self):
        # A check of the RULE (brief 16b, RB5), not of the code under test: 14a1's 8-neighbour erosion keeps 0.8286 of P2's mask, below
        # decision 12's 0.9, which is why the roi is the corner rule.
        mask = rig()["P2"][0]
        self.assertLess(int(lit.erode(mask).sum()) / int(mask.sum()), 0.9)


class Metric(unittest.TestCase):
    @staticmethod
    def images():
        reference = np.full((H, W, 3), 0.2, dtype=np.float32)
        reference[union_mask()] = 0.5
        return reference

    @staticmethod
    def scaled(reference, mask, scale):
        image = reference.copy()
        image[mask] = reference[mask] * np.float32(scale)
        return image

    def test_e_a_scaled_candidate_is_measured(self):
        reference = self.images()
        candidate = self.scaled(reference, union_mask(), 1.04)
        result = lit.lit3(candidate, reference, rig(), THRESHOLDS)
        for name in PATCH_NAMES:
            self.assertAlmostEqual(result["patches"][name]["mean"], 0.04, delta=1e-6, msg=name)
            self.assertFalse(result["patches"][name]["void"], name)
        self.assertFalse(result["void"])
        self.assertAlmostEqual(result["max_mean"], 0.04, delta=1e-6)

    def test_e_one_patch_over_the_gate_fails_alone(self):
        reference = self.images()
        candidate = self.scaled(reference, rig()["P3"][0], 1.06)
        result = lit.lit3(candidate, reference, rig(), THRESHOLDS)
        self.assertAlmostEqual(result["patches"]["P3"]["mean"], 0.06, delta=1e-6)
        self.assertGreater(result["patches"]["P3"]["mean"], 0.05)
        self.assertEqual(result["patches"]["P1"]["mean"], 0.0)
        self.assertEqual(result["patches"]["P2"]["mean"], 0.0)

    def test_e_the_band_is_excluded_and_a_roi_pixel_is_not(self):
        reference = self.images()
        patches = rig()
        band = np.zeros((H, W), dtype=bool)
        for name in PATCH_NAMES:
            mask, roi = patches[name]
            band |= mask & ~roi
        self.assertGreater(int(band.sum()), 0)
        result = lit.lit3(self.scaled(reference, band, 2.0), reference, patches, THRESHOLDS)
        for name in PATCH_NAMES:
            self.assertEqual(result["patches"][name]["mean"], 0.0, name)
        one = reference.copy()
        one[292, 640] = reference[292, 640] * np.float32(2.0)  # a roi pixel of P1
        failing = lit.lit3(one, reference, patches, THRESHOLDS)
        self.assertGreater(failing["patches"]["P1"]["mean"], 0.0)


class Evaluators(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module_16()

    def write(self, out, key, image):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        reftests.write_pfm_bytes(folder / "engine.pfm", image)

    def pair(self, key="gi-room@gi", control_scale=0.4, candidate_scale=1.04, noise_scale=1.001, noise_patch=None, skip=None):
        out = self.fresh()
        patches = rig()
        reference = np.full((H, W, 3), 0.2, dtype=np.float32)
        reference[union_mask()] = 0.5

        def scaled(scale, mask):
            image = reference.copy()
            image[mask] = reference[mask] * np.float32(scale)
            return image

        noise_mask = union_mask() if noise_patch is None else patches[noise_patch][0]
        needs = self.registry.keys[key]["needs"]
        images = {needs[0]: reference, needs[1]: scaled(noise_scale, noise_mask), needs[2]: scaled(candidate_scale, union_mask()),
                  needs[3]: scaled(control_scale, patches["P1"][0])}
        for need, image in images.items():
            if need != skip:
                self.write(out, need, image)
        folder = f16_check.key_dir(out, key)
        return self.mod.lit3_pair(None, key, self.registry.keys[key], folder), folder

    def test_f_the_pair_passes_and_its_control_fails_the_gate(self):
        result, folder = self.pair()
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["void"])
        self.assertAlmostEqual(result["max_mean"], 0.04, delta=1e-6)
        self.assertFalse(result["noise"]["noisy"])
        self.assertTrue(result["controls"]["gi-normal"]["fails_gate"])
        self.assertAlmostEqual(result["controls"]["gi-normal"]["means"]["P1"], 0.6, delta=1e-4)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_f_the_rt_pair_passes_the_same_way(self):
        result, _ = self.pair(key="gi-room@gi@rt")
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["gi-normal"]["fails_gate"])

    def test_f_a_noisy_reference_fails_and_names_the_frame_and_ray_counts(self):
        result, _ = self.pair(noise_scale=1.02, noise_patch="P2")
        self.assertFalse(result["pass"])
        self.assertTrue(result["noise"]["noisy"])
        self.assertIn("raise --frames or --gi-rays", result["reason"])
        self.assertAlmostEqual(result["noise"]["means"]["P2"], 0.02, delta=1e-6)
        self.assertAlmostEqual(result["max_mean"], 0.04, delta=1e-6)  # the candidate itself is within the gate

    def test_f_a_candidate_over_the_gate_fails(self):
        result, _ = self.pair(candidate_scale=1.06)
        self.assertFalse(result["pass"])
        self.assertFalse(result["noise"]["noisy"])
        self.assertAlmostEqual(result["max_mean"], 0.06, delta=1e-6)

    def test_f_a_missing_capture_names_the_key_to_select(self):
        result, _ = self.pair(skip="gi-room-opaque@gi@seed2")
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("missing "), result)
        self.assertIn("select gi-room-opaque@gi@seed2", result["reason"])

    def test_f_a_control_equal_to_the_candidate_blocks_the_run(self):
        result, _ = self.pair(control_scale=1.04)
        self.assertTrue(result["pass"])
        self.assertFalse(result["controls"]["gi-normal"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))


if __name__ == "__main__":
    unittest.main(verbosity=1)
