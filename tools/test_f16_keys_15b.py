#!/usr/bin/env python3
"""F16 ticket 15b (runner side, brief 15b1): tests of tools/f16_keys/15b.py (the LIT-2 @csm key `lit-shadow@csm`, its six captures, the
shadow-signal precondition and the determinism record).  No GPU process: the registry, the plan mode and synthetic captures in
temporary folders.

Every expected value below is typed from the brief or the ticket (the options of the capture lines, the unoccluded pixel count, the
thresholds p99 1 % / max 3 %), never produced by the code under test.

Run offline (also `ctest -R f16_keys_15b_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_15b.py [Class ...]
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
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_lit_compare as lit  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
W, H = 1280, 720
SEVEN = ["lit-shadow-opaque@csm", "lit-shadow-opaque-f126@csm", "lit-shadow-opaque-shadow@csm", "lit-shadow-alpha1@csm",
         "lit-shadow-alpha1@csm@visibility", "lit-shadow@csm", "lit-shadow-half@csm"]
NEEDS = SEVEN[:5]
KEY = "lit-shadow@csm"


def load_module_15b():
    spec = importlib.util.spec_from_file_location("f16_keys_15b_under_test", KEYS_DIR / "15b.py")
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
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-15b-")).resolve()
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
        self.assertIn(KEY, self.registry.activated)
        self.assertEqual(f16_check.key_state(self.registry, KEY), "active")
        self.assertEqual(self.registry.keys[KEY]["owner"], "15b")
        self.assertEqual(self.registry.keys[KEY]["module"], "15b")
        self.assertIn("pending:LIT-2:15b", self.registry.retired)
        self.assertEqual(f16_check.key_state(self.registry, "pending:LIT-2:15b"), "retired")
        table = f16_check.gate_table(self.registry)
        self.assertEqual(sorted(table["LIT-2"]["keys"]), ["lit-shadow@csm", "lit-shadow@rt"])
        self.assertTrue(table["LIT-2"]["active"])
        self.assertIn("lit2-csm-pair", self.registry.kinds)
        for name in SEVEN:
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
            self.assertEqual(self.registry.keys[name]["owner"], "15b", name)
            self.assertEqual(self.registry.keys[name]["module"], "15b", name)


class PlanMode(Env):
    def test_b_lit_shadow_csm_is_planned_with_its_five_long_captures(self):
        code, lines, document, out = self.plan(KEY)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# lit-shadow@csm: active (ticket 15b, gate LIT-2)", lines)
        plan = document["plan"]
        for name in NEEDS:
            self.assertIn(name, plan)
        self.assertNotIn("capture", plan[KEY])
        texts = {name: " ".join(plan[name]["capture"]) + " " for name in NEEDS}
        for name, text in texts.items():
            for part in ("--rt off", "--shadows csm", "--shadow-map-size 8192", "--frames 128", "--lighting-seed 1", "--specular-ms on",
                         "--lighting legacy", "--atmosphere off", "--fog off", "--clouds off"):
                self.assertIn(part, text, (name, part))
            self.assertNotIn("--shadows off", text, name)
            self.assertNotIn("--frames 8 ", text, name)
        f126 = texts["lit-shadow-opaque-f126@csm"]
        self.assertIn("--capture-linear-frame 126", f126)
        self.assertIn("--export-reference-frame 126", f126)
        self.assertNotIn("--capture-linear-frame 127", f126)
        for name in NEEDS:
            if name != "lit-shadow-opaque-f126@csm":
                self.assertIn("--capture-linear-frame 127", texts[name], name)
        for name, text in texts.items():
            self.assertEqual("--capture-linear-signal shadow" in text, name == "lit-shadow-opaque-shadow@csm", name)
            if name != "lit-shadow-opaque-shadow@csm":
                self.assertIn("--capture-linear-signal hdr", text, name)
            self.assertEqual("--debug-transparency-corrupt visibility" in text, name == "lit-shadow-alpha1@csm@visibility", name)
        for name in ("lit-shadow-opaque@csm", "lit-shadow-opaque-f126@csm", "lit-shadow-opaque-shadow@csm"):
            self.assertIn("--material-scenario lit-shadow-opaque", texts[name], name)
        for name in ("lit-shadow-alpha1@csm", "lit-shadow-alpha1@csm@visibility"):
            self.assertIn("--material-scenario lit-shadow-alpha1", texts[name], name)


class ModuleText(unittest.TestCase):
    def test_c_seven_key_lines_and_stdlib_imports(self):
        text = (KEYS_DIR / "15b.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 7)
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


class Evaluators(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module_15b()

    def write(self, out, key, image):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        reftests.write_pfm_bytes(folder / "engine.pfm", image)

    def run_kind(self, f126_edit=None, signal_edit=None, control_scale=None, skip=None):
        """The five synthetic captures of brief 15b1 (d): returns (kind, folder, out)."""
        out = self.fresh()
        visible, shadow = rig()
        reference = np.full((H, W, 3), 0.2, dtype=np.float32)
        reference[visible & ~shadow] = 0.5
        reference[visible & shadow] = 0.1
        f126 = reference.copy()
        if f126_edit:
            f126_edit(f126)
        signal = np.ones((H, W, 3), dtype=np.float32)
        signal[visible & shadow] = 0.0
        if signal_edit:
            signal_edit(signal)
        candidate = reference.copy()
        candidate[visible] = reference[visible] * np.float32(1.004)
        control = reference.copy()
        control[visible & shadow] = 0.5
        if control_scale is not None:
            control = candidate.copy()
        images = {"lit-shadow-opaque@csm": reference, "lit-shadow-opaque-f126@csm": f126, "lit-shadow-opaque-shadow@csm": signal,
                  "lit-shadow-alpha1@csm": candidate, "lit-shadow-alpha1@csm@visibility": control}
        for key, image in images.items():
            if key != skip:
                self.write(out, key, image)
        folder = f16_check.key_dir(out, KEY)
        return (lambda: self.mod.lit2_csm_pair(None, KEY, self.registry.keys[KEY], folder)), folder, out

    def test_d_the_pair_passes_and_its_visibility_control_fails_the_gate(self):
        kind, folder, _ = self.run_kind()
        result = kind()
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["void"])
        self.assertAlmostEqual(result["max"], 0.004, delta=1e-6)
        self.assertEqual(result["precondition"]["unoccluded_pixels"], 125532)
        self.assertEqual(result["precondition"]["off"], 0)
        self.assertTrue(result["deterministic"])
        self.assertTrue(result["controls"]["visibility"]["fails_gate"])
        self.assertGreater(result["controls"]["visibility"]["max"], 0.03)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_e_one_unoccluded_pixel_beyond_the_tolerance_voids_the_run(self):
        def edit(signal):
            signal[360, 640, :] = np.float32(0.994)  # visible, not shadowed, far from every boundary; deficit 0.006 > p99 / 2
        kind, folder, _ = self.run_kind(signal_edit=edit)
        with self.assertRaises(RuntimeError) as caught:
            kind()
        self.assertIn("precondition", str(caught.exception))
        document = json.loads((folder / "evaluation.json").read_text())
        self.assertTrue(document["void"])
        self.assertEqual(document["precondition"]["off"], 3)

    def test_e_a_fully_lit_signal_is_exactly_one(self):
        # F16.46: the receiver-plane tap and the filter clamp leave no deficit on the unoccluded pane, so the tolerance is zero
        kind, _, _ = self.run_kind()
        result = kind()
        self.assertTrue(result["pass"], result)
        p = result["precondition"]
        self.assertEqual((p["off"], p["below_one"], p["above_one"]), (0, 0, 0))
        self.assertEqual(p["max_deficit"], 0.0)
        self.assertEqual(p["tolerance"], 0.0)

    def test_e_the_attempt_4_residuals_void_the_run(self):
        # the F15 residuals (1 - 2^-11 on scattered pixels, one pixel at 0.99658) are now off values: the signal must be exactly 1
        visible, shadow = rig()
        unoccluded = lit.erode(visible) & ~shadow
        rows, columns = np.nonzero(unoccluded)

        def edit(signal):
            signal[rows[::7], columns[::7], :] = np.float32(1.0 - 2.0 ** -11)
            signal[360, 640, :] = np.float32(0.996582)
        kind, folder, _ = self.run_kind(signal_edit=edit)
        with self.assertRaises(RuntimeError):
            kind()
        p = json.loads((folder / "evaluation.json").read_text())["precondition"]
        self.assertGreater(p["off"], 3)
        self.assertEqual(p["off"], p["below_one"])
        self.assertAlmostEqual(p["max_deficit"], 1.0 - 0.996582, delta=1e-6)

    def test_e_a_value_just_below_one_voids_the_run(self):
        # control of the boundary: the smallest float32 below 1 on one channel is off
        def edit(signal):
            signal[360, 640, 1] = np.nextafter(np.float32(1.0), np.float32(0.0))
        kind, folder, _ = self.run_kind(signal_edit=edit)
        with self.assertRaises(RuntimeError):
            kind()
        self.assertEqual(json.loads((folder / "evaluation.json").read_text())["precondition"]["off"], 1)

    def test_e_a_value_just_above_one_voids_the_run(self):
        # closure a7 (WP CSM review): "exactly 1" holds on both sides, a signal above 1 on the unoccluded pane is as invalid as one below it
        def edit(signal):
            signal[360, 640, 2] = np.nextafter(np.float32(1.0), np.float32(2.0))
        kind, folder, _ = self.run_kind(signal_edit=edit)
        with self.assertRaises(RuntimeError) as caught:
            kind()
        self.assertIn("1 above 1", str(caught.exception))
        p = json.loads((folder / "evaluation.json").read_text())["precondition"]
        self.assertEqual((p["off"], p["below_one"], p["above_one"]), (1, 0, 1))
        self.assertEqual(p["max_deficit"], 0.0)
        self.assertGreater(p["max_excess"], 0.0)

    def test_e_a_value_above_one_in_the_band_is_not_part_of_the_precondition(self):
        # control of the ROI: the same excess on a band pixel (outside the unoccluded pane) does not void the run
        visible, shadow = rig()
        band = lit.dilate(visible & shadow, 2) & lit.dilate(visible & ~shadow, 2) & lit.erode(visible)
        rows, columns = np.nonzero(band)
        row, column = int(rows[0]), int(columns[0])

        def edit(signal):
            signal[row, column, :] = np.float32(1.5)
        kind, _, _ = self.run_kind(signal_edit=edit)
        result = kind()
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["precondition"]["above_one"], 0)

    def test_e_an_empty_region_voids_the_run(self):
        # closure a7 (WP CSM review): an ROI without pixels proves nothing (numpy reductions of an empty array would pass silently)
        kind, folder, _ = self.run_kind()
        empty = np.zeros((H, W), dtype=bool)
        with mock.patch.object(lit, "shadow_rig", return_value=(empty, empty)):
            with self.assertRaises(RuntimeError) as caught:
                kind()
        self.assertIn("holds no pixel", str(caught.exception))
        document = json.loads((folder / "evaluation.json").read_text())
        self.assertTrue(document["void"])
        self.assertEqual(document["precondition"]["unoccluded_pixels"], 0)

    def test_e_a_band_pixel_is_not_part_of_the_precondition(self):
        visible, shadow = rig()
        band = lit.dilate(visible & shadow, 2) & lit.dilate(visible & ~shadow, 2) & lit.erode(visible)
        rows, columns = np.nonzero(band)
        self.assertGreater(rows.size, 0)
        row, column = int(rows[0]), int(columns[0])  # the first band pixel in row-major order

        def edit(signal):
            signal[row, column, :] = np.float32(0.5)
        kind, _, _ = self.run_kind(signal_edit=edit)
        result = kind()
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["precondition"]["off"], 0)

    def test_f_a_changed_opaque_frame_voids_the_run(self):
        def edit(image):
            image[0, 0, 0] = image[0, 0, 0] + np.float32(0.001)  # outside the pane
        kind, folder, _ = self.run_kind(f126_edit=edit)
        with self.assertRaises(RuntimeError) as caught:
            kind()
        self.assertIn("126 / 127", str(caught.exception))
        document = json.loads((folder / "evaluation.json").read_text())
        self.assertTrue(document["void"])
        self.assertFalse(document["deterministic"])

    def test_f_a_missing_capture_names_the_key_to_select(self):
        kind, _, _ = self.run_kind(skip="lit-shadow-opaque-shadow@csm")
        result = kind()
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("missing "), result)
        self.assertIn("select lit-shadow-opaque-shadow@csm", result["reason"])

    def test_f_a_control_equal_to_the_candidate_blocks_the_run(self):
        kind, _, _ = self.run_kind(control_scale=1.004)
        result = kind()
        self.assertTrue(result["pass"])
        self.assertFalse(result["controls"]["visibility"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))


if __name__ == "__main__":
    unittest.main(verbosity=1)
