#!/usr/bin/env python3
"""F16 ticket 25b (brief 25b): tests of tools/f16_keys/25b.py (the raster-transport keys and their five kinds) and of
tools/f16_raster_compare.py (the metric; no GPU process: the registry, the plan mode and synthetic captures in temporary folders, the two
reference seams replaced).

Every expected value below is typed from the brief or the ticket (the rig pixels, the kept fraction, the thresholds mean 0.5 % / p99 2 %
and mean 5 % / p95 15 %, the options of the capture lines), never produced by the code under test.

Run offline (also `ctest -R f16_keys_25b_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_25b.py [Class ...]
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
import f16_raster_compare as compare  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
W, H = 1280, 720
RIGS = ["ras-thin-smooth", "ras-thin-rough", "ras-blended-pane", "ras-budget-pane"]
SUPPORT = ["ras-thin-smooth@opaque", "ras-thin-rough@opaque", "ras-blended-pane@opaque", "ras-thin-smooth@f15-rt-seed1",
           "ras-thin-smooth@f15-rt-seed2", "ras-thin-smooth/untinted=1@f15-rt-seed1", "ras-thin-smooth@declared-residual-fast",
           "ras-thin-rough@declared-residual-fast"] + [f"{rig}@load-{kind}" for rig in RIGS for kind in ("raster", "auto", "rt-transport")]
ACTIVE = ["ras-thin-smooth@model", "ras-thin-smooth@declared-residual", "ras-thin-rough@declared-residual", "ras-budget-pane/bg=1@absence"]
PENDING = ["ras-thin-rough@model", "ras-blended-pane@model", "ras-thin-smooth@physics-mitsuba", "ras-thin-smooth@physics-rt"]
ALL28 = SUPPORT + ACTIVE[:1] + PENDING + ACTIVE[1:]
THRESHOLDS = {"common": {"floor_fraction": 0.05, "roi_min_fraction": 0.9},
              "gates": {"ras1": {"mean": 0.005, "p99": 0.02}, "ras2": {"mean": 0.05, "p95": 0.15}}}
R11 = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
F15_RT = ["--lighting-denoise", "off", "--specular-ms", "on", "--transmission", "rt", "--rt", "on", "--reflections", "rt",
          "--reflection-samples", "8", "--frames", "128", "--capture-linear-frame", "127", "--capture-linear-accumulate", "112"]


def load_module_25b():
    spec = importlib.util.spec_from_file_location("f16_keys_25b_under_test", KEYS_DIR / "25b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-25b-")).resolve()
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
    def test_a_states_owners_and_gates(self):
        for name in SUPPORT:
            self.assertEqual(f16_check.key_state(self.registry, name), "support", name)
            self.assertEqual(self.registry.keys[name]["owner"], "25b", name)
        for name in ACTIVE:
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
            self.assertEqual(self.registry.keys[name]["owner"], "25b", name)
        for name in PENDING:
            self.assertEqual(f16_check.key_state(self.registry, name), "pending", name)
            self.assertEqual(self.registry.keys[name]["owner"], "26", name)
        self.assertEqual(f16_check.key_state(self.registry, "pending:RAS-1:25b"), "retired")
        self.assertIn("pending:RAS-1:25b", self.registry.retired)
        self.assertEqual(f16_check.key_state(self.registry, "pending:RAS-1:26"), "pending")
        self.assertEqual(f16_check.key_state(self.registry, "pending:RAS-2:26"), "pending")
        table = f16_check.gate_table(self.registry)
        for name in ("ras-thin-smooth@model", "ras-thin-rough@model", "ras-blended-pane@model"):
            self.assertIn(name, table["RAS-1"]["keys"], name)
        self.assertNotIn("pending:RAS-1:25b", table["RAS-1"]["keys"])
        self.assertEqual(set(table["RAS-2"]["keys"]), {"ras-thin-smooth@physics-mitsuba", "ras-thin-smooth@physics-rt", "pending:RAS-2:26"})
        for kind in ("ras1-model", "ras2-mitsuba", "ras2-rt", "ras-residual", "ras-bg-absence"):
            self.assertIn(kind, self.registry.kinds)
        self.assertEqual(len(ALL28), 28)
        self.assertEqual(len(set(ALL28)), 28)
        for name in ALL28:
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
            self.assertEqual(self.registry.keys[name]["module"], "25b", name)


class PlanMode(Env):
    def test_b_the_capture_lines_and_states(self):
        code, lines, document, out = self.plan(*ALL28)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# ras-thin-rough@model: pending (ticket 26, gate RAS-1)", lines)
        self.assertIn("# ras-thin-smooth@model: active (ticket 25b, gate RAS-1)", lines)
        plan = document["plan"]
        texts = {name: " ".join(plan[name]["capture"]) + " " for name in ALL28}
        rough = texts["ras-thin-rough@model"]
        for part in (" --lighting-denoise custom ", " --specular-ms on ", " --transmission raster ", " --lighting-seed 1 ",
                     " --capture-linear-signal hdr "):
            self.assertIn(part, rough, part)
        self.assertEqual(plan["ras-thin-rough@model"]["capture"].count("--lighting-denoise"), 1)
        for name in ("ras-thin-smooth@opaque", "ras-thin-rough@opaque", "ras-blended-pane@opaque"):
            self.assertIn(" --capture-linear-signal opaque ", texts[name], name)
            self.assertNotIn(" --capture-linear-signal hdr ", texts[name], name)
        for name in ("ras-blended-pane@model", "ras-blended-pane@opaque"):
            self.assertIn(" --transmission auto ", texts[name], name)
        rt = ["ras-thin-smooth@f15-rt-seed1", "ras-thin-smooth@f15-rt-seed2", "ras-thin-smooth/untinted=1@f15-rt-seed1"]
        for name in rt:
            for part in (" --transmission rt ", " --rt on ", " --reflections rt ", " --lighting-denoise off ", " --reflection-samples 8 ",
                         " --frames 128 ", " --capture-linear-frame 127 ", " --capture-linear-accumulate 112 "):
                self.assertIn(part, texts[name], (name, part))
        self.assertIn(" --lighting-seed 1 ", texts[rt[0]])
        self.assertIn(" --lighting-seed 2 ", texts[rt[1]])
        self.assertIn(" --lighting-seed 1 ", texts[rt[2]])
        self.assertIn(" --material-scenario ras-thin-smooth/untinted=1 ", texts[rt[2]])
        for name in ("ras-thin-smooth@declared-residual-fast", "ras-thin-rough@declared-residual-fast"):
            self.assertIn(" --debug-material-module fast ", texts[name], name)
        for name in ("ras-budget-pane@load-raster", "ras-budget-pane@load-auto", "ras-budget-pane@load-rt-transport",
                     "ras-budget-pane/bg=1@absence"):
            self.assertIn(" --resolution 1920x1080 ", texts[name], name)
        for name, text in texts.items():
            if name not in rt:
                self.assertNotIn(" --lighting-denoise off ", text, name)


class ModuleText(unittest.TestCase):
    def test_c_key_lines_imports_and_constants(self):
        text = (KEYS_DIR / "25b.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 28)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
        imported = set()
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        self.assertTrue(imported <= set(sys.stdlib_module_names), imported)
        self.assertNotIn("numpy", imported)
        module = load_module_25b()
        self.assertEqual(module.R11_EXTRA, R11)
        self.assertEqual(module.F15_RT_EXTRA, F15_RT)
        self.assertEqual(module.VARIANT_EXTRA, {"@apple9": ["--force-family", "apple9"], "@async": ["--debug-async-compute"],
                                                "@transients": ["--debug-graph-transients"]})
        self.assertEqual(module.FOG_EXTRA, ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off",
                                            "--fog-homogeneous", "--debug-lighting", "1"])
        self.assertEqual(module.MIRROR_FIELD, "/mirror=1")


class Geometry(unittest.TestCase):
    def test_d_the_pane_pixels(self):
        pm = compare.pane_map("ras-thin-smooth", W, H)
        self.assertEqual(pm.shape, (H, W))
        for k in range(4):
            self.assertEqual(int((pm == k).sum()), 24336, k)
        rows, columns = np.where(pm == 0)
        self.assertEqual((int(columns.min()), int(columns.max())), (461, 616))
        self.assertEqual((int(rows.min()), int(rows.max())), (181, 336))
        roi = compare.erode_same(pm)
        for k in range(4):
            self.assertEqual(int((roi & (pm == k)).sum()), 23104, k)
        self.assertAlmostEqual(int((roi & (pm == 0)).sum()) / int((pm == 0).sum()), 0.94938, delta=1e-5)
        blended = compare.pane_map("ras-blended-pane", W, H)
        rows, _ = np.where(blended == 0)
        self.assertEqual((int(rows.min()), int(rows.max())), (282, 437))
        self.assertEqual(compare.backdrop_misses(roi), 0)
        one = np.zeros((H, W), dtype=bool)
        one[719, 0] = True
        self.assertEqual(compare.backdrop_misses(one), 1)  # its ray meets z = -3 at (-7.18, -3.04)
        with self.assertRaises(KeyError):
            compare.pane_map("ras-volume-slab", W, H)

    def test_d_erosion_needs_a_whole_window_of_one_instance(self):
        image = np.full((9, 9), -1, dtype=np.int32)
        image[2:7, 2:7] = 0
        kept = compare.erode_same(image)
        self.assertEqual(int(kept.sum()), 1)
        self.assertTrue(kept[4, 4])
        image[4, 6] = 1  # a neighbour instance inside the window removes the centre
        self.assertEqual(int(compare.erode_same(image).sum()), 0)


class Metric(unittest.TestCase):
    @staticmethod
    def pane0():
        pm = compare.pane_map("ras-thin-smooth", W, H)
        mask = pm == 0
        roi = compare.erode_same(pm) & mask
        return mask, roi, np.full((H, W, 3), 1.5, dtype=np.float32)

    def test_e_a_scaled_candidate_is_measured(self):
        mask, roi, reference = self.pane0()
        candidate = reference * np.float32(1.004)
        result, e = compare.ras_metric(candidate, reference, roi, mask, THRESHOLDS)
        self.assertAlmostEqual(result["mean"], 0.004, delta=1e-6)
        self.assertAlmostEqual(result["p99"], 0.004, delta=1e-6)
        self.assertFalse(result["void"])
        self.assertEqual(result["mask_pixels"], 24336)
        self.assertEqual(result["roi_pixels"], 23104)
        self.assertEqual(result["band_pixels"], 24336 - 23104)
        self.assertEqual(e.shape, (23104,))

    def test_e_one_bad_roi_pixel_and_the_band(self):
        mask, roi, reference = self.pane0()
        candidate = reference * np.float32(1.004)
        row, column = np.argwhere(roi)[0]
        candidate[row, column] = 0.0
        result, _ = compare.ras_metric(candidate, reference, roi, mask, THRESHOLDS)
        self.assertAlmostEqual(result["max"], 1.0, delta=1e-6)
        banded = reference.copy()
        banded[mask & ~roi] = reference[mask & ~roi] * np.float32(2.0)
        result, _ = compare.ras_metric(banded, reference, roi, mask, THRESHOLDS)
        self.assertEqual(result["mean"], 0.0)

    def test_e_a_roi_of_eighty_percent_is_void(self):
        mask, roi, reference = self.pane0()
        short = np.zeros_like(roi)
        indices = np.flatnonzero(mask)[:int(0.8 * int(mask.sum()))]
        short.flat[indices] = True
        result, _ = compare.ras_metric(reference, reference, short, mask, THRESHOLDS)
        self.assertTrue(result["void"])
        self.assertAlmostEqual(result["kept_fraction"], 0.8, delta=1e-3)

    def test_e_noise(self):
        mask, roi, reference = self.pane0()
        gate = THRESHOLDS["gates"]["ras2"]
        same = compare.noise(reference, reference, roi, gate, THRESHOLDS)
        self.assertEqual(same["mean"], 0.0)
        self.assertFalse(same["noisy"])
        self.assertTrue(compare.noise(reference * np.float32(1.02), reference, roi, gate, THRESHOLDS)["noisy"])  # 0.02 >= 0.05 / 3
        calm = compare.noise(reference * np.float32(1.01), reference, roi, gate, THRESHOLDS)  # 0.01 < 0.0167, p95 0.01 < 0.05
        self.assertFalse(calm["noisy"])
        self.assertAlmostEqual(calm["mean"], 0.01, delta=1e-6)

    def test_e_references_agree(self):
        reference = np.full((32, 32, 3), 0.5, dtype=np.float32)
        roi = np.zeros((32, 32), dtype=bool)
        sphere = np.full((32, 32), -1, dtype=np.int32)
        roi[2:11, 2:11] = True
        sphere[2:11, 2:11] = 0
        roi[20:29, 20:29] = True
        sphere[20:29, 20:29] = 1
        masks = {"roi": roi, "sphere": sphere, "glass": sphere >= 0}
        objects = [{"instance": 0, "label": "a", "roughness": 0.0}, {"instance": 1, "label": "b", "roughness": 0.0}]
        agreed = compare.references_agree(reference.copy(), reference, masks, objects)
        self.assertTrue(agreed["pass"])
        self.assertEqual(agreed["worst_mean"], 0.0)
        far = compare.references_agree(reference * np.float32(1.2), reference, masks, objects)
        self.assertFalse(far["pass"])
        self.assertAlmostEqual(far["worst_mean"], 0.2, delta=1e-6)


class Kinds(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module_25b()
        self.originals = (compare.raster_reference, compare.mitsuba_reference)
        self.addCleanup(self.restore)
        self.base = np.full((H, W, 3), 0.8, dtype=np.float32)
        self.controls_seen = []

    def restore(self):
        compare.raster_reference, compare.mitsuba_reference = self.originals

    def write(self, out, key, image, routed=None, snapshot=False):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        reftests.write_pfm_bytes(folder / "engine.pfm", image)
        if snapshot:
            (folder / "snapshot").mkdir(exist_ok=True)
        if routed is not None:
            (folder / "report.json").write_text(json.dumps({"transparency": {"raster_transport_instances": routed}}))
        return folder

    def masks(self, rig):
        pm = compare.pane_map(rig, W, H)
        return pm, pm >= 0, compare.erode_same(pm)

    def model(self, key="ras-thin-rough@model", opaque="ras-thin-rough@opaque", reference_scale=1.002, control_scale=1.5, routed=4,
              skip_opaque=False, scene=None):
        out = self.fresh()
        spec = dict(self.registry.keys[key])
        if scene:
            spec["scene"] = scene
        rig = self.registry.keys[key]["scene"].split("/")[0]
        _, mask, roi = self.masks(rig)
        folder = self.write(out, key, self.base, routed=routed, snapshot=True)
        if not skip_opaque:
            self.write(out, opaque, self.base)
        base = self.base

        def fake(snapshot, opaque_path, out_dir, control=None):
            self.controls_seen.append(control)
            scale = control_scale if control else reference_scale
            return {"image": base * np.float32(scale), "mask": mask, "roi": roi, "report": {"dropped_pixels": 0, "unrefracted_pixels": 0}}

        compare.raster_reference = fake
        return self.mod.ras1_model(None, key, spec, folder), folder

    def test_f_the_model_passes_and_its_control_fails_the_gate(self):
        result, folder = self.model()
        self.assertTrue(result["pass"], result)
        self.assertAlmostEqual(result["mean"], 0.002 / 1.002, delta=1e-5)
        self.assertEqual(result["backdrop_misses"], 0)
        self.assertEqual(result["raster_transport_instances"], 4)
        self.assertEqual(len(result["per_pane"]), 4)
        self.assertTrue(result["controls"]["lod-zero"]["fails_gate"])
        self.assertEqual(self.controls_seen, [None, "lod-zero"])
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_f_a_missing_opaque_capture_names_the_key_to_select(self):
        result, _ = self.model(skip_opaque=True)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-thin-rough@opaque", result["reason"])

    def test_f_a_routed_count_of_three_fails_naming_both_numbers(self):
        result, _ = self.model(routed=3)
        self.assertFalse(result["pass"])
        self.assertIn("3", result["reason"])
        self.assertIn("4", result["reason"])

    def test_f_a_control_equal_to_the_candidate_blocks_the_run(self):
        result, _ = self.model(control_scale=1.0)
        self.assertFalse(result["controls"]["lod-zero"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "red"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_f_a_rig_without_geometry_is_not_checked(self):
        result, _ = self.model(routed=3, scene="route-glass")
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["routing"], "not checked")
        self.assertEqual(result["backdrop_misses"], "not checked")
        self.assertNotIn("per_pane", result)

    def mitsuba(self, seed2=1.004, candidate=1.01, control=1.5, rt=1.0):
        out = self.fresh()
        key = "ras-thin-smooth@physics-mitsuba"
        need = "ras-thin-smooth@f15-rt-seed1"
        pm, glass, roi = self.masks("ras-thin-smooth")
        folder = self.write(out, key, self.base * np.float32(candidate), routed=4, snapshot=True)
        self.write(out, need, self.base * np.float32(rt))
        base = self.base
        objects = [{"instance": k, "label": f"p{k}", "roughness": 0.0} for k in range(4)]

        def fake(snapshot, out_dir, seed, controls):
            image = base if seed == 1 else base * np.float32(seed2)
            return {"image": image, "controls": {c: base * np.float32(control) for c in controls},
                    "masks": {"roi": roi, "sphere": pm, "glass": glass}, "report": {"objects": objects}}

        compare.mitsuba_reference = fake
        return self.mod.ras2_mitsuba(None, key, self.registry.keys[key], folder)

    def test_f_the_mitsuba_key_passes_and_its_control_fails_the_gate(self):
        result = self.mitsuba()
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["noise"]["noisy"])
        self.assertEqual(result["noise"]["pair"], "mitsuba seeds 1 / 2")
        self.assertEqual(result["noise"]["spp"], 1024)
        self.assertTrue(result["references_agree"]["pass"])
        self.assertTrue(result["controls"]["transmission-not-tinted"]["fails_gate"])
        self.assertAlmostEqual(result["mean"], 0.01 / 1.0, delta=1e-5)

    def test_f_a_noisy_mitsuba_pair_names_the_sample_count(self):
        result = self.mitsuba(seed2=1.02)
        self.assertFalse(result["pass"])
        self.assertTrue(result["noise"]["noisy"])
        self.assertIn("raise", result["reason"])

    def test_f_disagreeing_references_fail(self):
        result = self.mitsuba(rt=1.3)
        self.assertFalse(result["pass"])
        self.assertFalse(result["references_agree"]["pass"])
        self.assertIn("disagree", result["reason"])

    def rt(self, seed2=1.004):
        out = self.fresh()
        key = "ras-thin-smooth@physics-rt"
        folder = self.write(out, key, self.base * np.float32(1.01), routed=4, snapshot=True)
        self.write(out, "ras-thin-smooth@f15-rt-seed1", self.base)
        self.write(out, "ras-thin-smooth@f15-rt-seed2", self.base * np.float32(seed2))
        self.write(out, "ras-thin-smooth/untinted=1@f15-rt-seed1", self.base * np.float32(1.5))
        return self.mod.ras2_rt(None, key, self.registry.keys[key], folder)

    def test_f_the_rt_key_passes_and_its_control_fails_the_gate(self):
        result = self.rt()
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["noise"]["noisy"])
        self.assertEqual(result["noise"]["pair"], "F15 RT transport, --lighting-seed 1 / 2")
        self.assertTrue(result["controls"]["transmission-not-tinted"]["fails_gate"])
        self.assertEqual(len(result["per_pane"]), 4)

    def test_f_a_noisy_rt_pair_fails(self):
        result = self.rt(seed2=1.02)
        self.assertFalse(result["pass"])
        self.assertTrue(result["noise"]["noisy"])
        self.assertIn("--capture-linear-accumulate", result["reason"])

    def residual(self, exact=1.001, fast=1.003, pane2=1.0):
        out = self.fresh()
        key = "ras-thin-smooth@declared-residual"
        pm, mask, roi = self.masks("ras-thin-smooth")
        exact_image = self.base * np.float32(exact)
        exact_image[pm == 2] *= np.float32(pane2)
        folder = self.write(out, key, exact_image, routed=0, snapshot=True)
        self.write(out, "ras-thin-smooth@declared-residual-fast", self.base * np.float32(fast))
        self.write(out, "ras-thin-smooth@opaque", self.base)
        base = self.base

        def fake(snapshot, opaque_path, out_dir, control=None):
            self.controls_seen.append(control)
            return {"image": base, "mask": mask, "roi": roi, "report": {"dropped_pixels": 0, "unrefracted_pixels": 0}}

        compare.raster_reference = fake
        return self.mod.ras_residual(None, key, self.registry.keys[key], folder)

    def test_f_the_residual_is_within_the_bounds(self):
        result = self.residual()
        self.assertTrue(result["pass"], result)
        self.assertEqual(len(result["exact"]["per_pane"]), 4)
        self.assertEqual(len(result["fast"]["per_pane"]), 4)
        self.assertAlmostEqual(result["exact"]["pooled"]["mean"], 0.001, delta=1e-5)
        self.assertAlmostEqual(result["fast"]["pooled"]["mean"], 0.003, delta=1e-5)
        self.assertEqual(self.controls_seen, ["background-env"])

    def test_f_a_residual_over_the_bounds_names_them(self):
        result = self.residual(pane2=1.01)
        self.assertFalse(result["pass"])
        self.assertIn("RAS-1", result["reason"])

    def absence(self, report):
        out = self.fresh()
        key = "ras-budget-pane/bg=1@absence"
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True)
        (folder / "report.json").write_text(json.dumps(report))
        return self.mod.ras_bg_absence(None, key, self.registry.keys[key], folder)

    def test_f_the_absence_key(self):
        self.assertTrue(self.absence({"transparency": {"pass_present": False, "pyramid_bytes": 0}})["pass"])
        self.assertFalse(self.absence({"transparency": {"pass_present": False, "pyramid_bytes": 4096}})["pass"])
        self.assertFalse(self.absence({"transparency": {"pass_present": True, "pyramid_bytes": 0}})["pass"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
