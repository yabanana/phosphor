#!/usr/bin/env python3
"""F16 ticket 26 (brief 26a1): tests of tools/f16_keys/26.py (the matrix variants of RAS-1, the identity proofs, `ras-thin-overlap`,
`route-glass@model` and the M1 judge, with their four kinds) and of tools/f16_raster_layers.py (the layer helpers).  No GPU process: the
registry, the plan mode and synthetic captures in temporary folders, the reference seam (`f16_raster_compare.raster_reference`) replaced.

Every expected value below is typed from the brief or the ticket (the key names and their states, the capture-line options, the pixel counts
of the overlap rig, the closed forms of the layer arithmetic, the rows and bounds of the M1 judge, the instance flags 31 / 23), never produced
by the code under test.

Run offline (also `ctest -R f16_keys_26_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_26.py [Class ...]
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
import f16_raster_layers as layers  # noqa: E402
import f16_reference as ref  # noqa: E402
import f16_route_check  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
W, H = 1280, 720
# The twenty keys of the brief's item 3, in its order (key 20, a support capture, last).
K = ["ras-thin-rough@opaque-apple9", "ras-thin-smooth@opaque-rt", "ras-blended-pane@opaque-rt", "ras-thin-overlap@opaque",
     "ras-thin-overlap/back=1@opaque", "route-glass@opaque", "route-mixed@m1", "route-glass@m1",
     "ras-thin-rough@overflow", "ras-blended-pane@overflow", "ras-thin-rough@apple9", "ras-thin-smooth@rt", "ras-blended-pane@rt",
     "ras-thin-rough@async", "ras-thin-rough@transients", "ras-thin-smooth@mirrored", "ras-thin-overlap", "route-glass@model",
     "route-mixed@m1-roi", "ras-thin-smooth/mirror=1@opaque"]
SUPPORT = K[:8] + [K[19]]
ACTIVE = K[8:19]
KEYS_22_25 = ["ras-thin-rough@model", "ras-blended-pane@model", "ras-thin-smooth@physics-mitsuba", "ras-thin-smooth@physics-rt"]
RT = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]
R11 = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
# The brief's closed-form constants of the layer arithmetic (item 5 (e)).
LUM = (0.2126, 0.7152, 0.0722)
A, C, T = 0.5, (0.05, 0.04, 0.03), (0.54, 0.33, 0.15)


def load_module(stem):
    spec = importlib.util.spec_from_file_location(f"f16_keys_{stem}_under_test", KEYS_DIR / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-26-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def fresh(self):
        self.counter += 1
        return self.tmp / f"out{self.counter}"

    def plan(self, *keys, variant=None):
        out = self.fresh()
        argv = ["--out", str(out), "--binary", BIN]
        for key in keys:
            argv += ["--only", key]
        if variant:
            argv += ["--variant", variant]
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
        for name in KEYS_22_25:  # 25b lists them, ticket 26 activates them
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
            self.assertEqual(self.registry.keys[name]["owner"], "26", name)
            self.assertEqual(self.registry.keys[name]["module"], "25b", name)
        for name in ("pending:RAS-1:26", "pending:RAS-2:26"):
            self.assertEqual(f16_check.key_state(self.registry, name), "retired", name)
            self.assertIn(name, self.registry.retired)
        for name in SUPPORT:
            self.assertEqual(f16_check.key_state(self.registry, name), "support", name)
        for name in ACTIVE:
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
        self.assertEqual(len(K), 20)
        self.assertEqual(len(set(K)), 20)
        for name in K:
            self.assertEqual(self.registry.keys[name]["module"], "26", name)
            self.assertEqual(self.registry.keys[name]["owner"], "26", name)
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
        for kind in ("ras1-variant", "ras-identity", "ras-overlap", "m1-roi"):
            self.assertIn(kind, self.registry.kinds)
        table = f16_check.gate_table(self.registry)
        self.assertEqual(set(table["RAS-2"]["keys"]), {"ras-thin-smooth@physics-mitsuba", "ras-thin-smooth@physics-rt"})
        self.assertTrue(table["RAS-2"]["active"])
        for name in K[8:13] + [K[17]] + KEYS_22_25[:2]:
            self.assertIn(name, table["RAS-1"]["keys"], name)
        self.assertNotIn("pending:RAS-1:26", table["RAS-1"]["keys"])


class PlanMode(Env):
    def test_b_the_capture_lines_and_states(self):
        code, lines, document, out = self.plan(*K)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# ras-thin-rough@model: active (ticket 26, gate RAS-1)", lines)
        self.assertIn("# route-mixed@m1-roi: active (ticket 26, gate None)", lines)
        index = lines.index("# route-mixed@m1-roi: active (ticket 26, gate None)")
        self.assertFalse(lines[index + 1].startswith(BIN), lines[index + 1])
        plan = document["plan"]
        self.assertNotIn("capture", plan["route-mixed@m1-roi"])
        texts = {name: " ".join(plan[name]["capture"]) + " " for name in K if name != "route-mixed@m1-roi"}
        for name in (K[0], K[10]):
            self.assertIn(" --force-family apple9 ", texts[name], name)
        for name in (K[1], K[11]):
            for part in (" --rt on ", " --shadows rt ", " --lighting restir ", " --reflections rt ", " --transmission raster "):
                self.assertIn(part, texts[name], (name, part))
        for name in (K[2], K[12]):
            self.assertIn(" --rt on ", texts[name], name)
            self.assertIn(" --transmission auto ", texts[name], name)
        for name in K[:6] + [K[19]]:
            self.assertIn(" --capture-linear-signal opaque ", texts[name], name)
            self.assertNotIn(" --capture-linear-signal hdr ", texts[name], name)
        self.assertIn(" --debug-async-compute ", texts[K[13]])
        self.assertIn(" --debug-graph-transients ", texts[K[14]])
        for name in (K[15], K[19]):
            self.assertIn(" --material-scenario ras-thin-smooth/mirror=1 ", texts[name], name)
        self.assertIn(" --material-scenario ras-thin-overlap ", texts[K[16]])
        self.assertIn(" --material-scenario ras-thin-overlap/back=1 ", texts[K[4]])
        for name in (K[5], K[17]):
            self.assertIn(" --material-scenario route-glass ", texts[name], name)
            self.assertIn(" --transmission raster ", texts[name], name)
        for name in (K[6], K[7]):
            self.assertIn(" --transmission auto ", texts[name], name)
        for name in texts:
            self.assertEqual(plan[name]["capture"].count("--lighting-denoise"), 1, name)

    def test_b_the_forced_overflow_arguments_end_the_lines(self):
        code, _, document, _ = self.plan("ras-thin-rough@overflow", variant="overflow")
        self.assertEqual(code, 0, self.stderr)
        for name in ("ras-thin-rough@overflow", "ras-thin-rough@opaque"):
            text = " ".join(document["plan"][name]["capture"]) + " "
            self.assertTrue(text.endswith(" --debug-meshlets 1 --debug-meshlets-corrupt count "), name)
        code, _, plain, _ = self.plan("ras-thin-rough@overflow")  # control: without the variant the forcing is absent
        self.assertEqual(code, 0, self.stderr)
        self.assertNotIn("--debug-meshlets-corrupt", plain["plan"]["ras-thin-rough@overflow"]["capture"])


class ModuleText(unittest.TestCase):
    def test_c_key_lines_imports_and_constants(self):
        text = (KEYS_DIR / "26.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 20)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
        imported = set()
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported <= set(sys.stdlib_module_names), imported)
        self.assertNotIn("numpy", imported)
        module, other = load_module("26"), load_module("25b")
        self.assertEqual(module.R11_EXTRA, other.R11_EXTRA)
        self.assertEqual(module.VARIANT_EXTRA, other.VARIANT_EXTRA)
        self.assertEqual(module.MIRROR_FIELD, other.MIRROR_FIELD)
        self.assertEqual(module.RT_EXTRA, RT)
        self.assertEqual(module.M1_ROWS, (240, 720))
        self.assertIn(module.OVERFLOW_MODEL, ("pyramid", "scalar"))  # the F4 (ii) commit flips it
        self.assertEqual(module.M1_ROWS, f16_route_check.MIXED_COMPARED_ROWS)
        self.assertEqual(layers.OVERLAP_COPY, (1.45, 1.65, 1.0, 1.0, -0.3))


class Geometry(unittest.TestCase):
    def test_d_the_copy_and_the_overlap_pixels(self):
        copy = layers.quad_map((layers.OVERLAP_COPY,), W, H) >= 0
        self.assertEqual(int(copy.sum()), 21025)
        rows, columns = np.where(copy)
        self.assertEqual((int(columns.min()), int(columns.max())), (778, 922))
        self.assertEqual((int(rows.min()), int(rows.max())), (193, 337))
        maps = layers.overlap_maps(W, H)
        self.assertEqual(int(maps["mask"].sum()), 5904)
        self.assertTrue(bool(np.all(maps["label"][maps["mask"]] == 1)))  # all of ras-p1
        rows, columns = np.where(maps["mask"])
        self.assertEqual((int(columns.min()), int(columns.max())), (778, 818))
        self.assertEqual((int(rows.min()), int(rows.max())), (193, 336))
        self.assertEqual(int(maps["roi"].sum()), 5180)
        rows, columns = np.where(maps["roi"])
        self.assertEqual((int(columns.min()), int(columns.max())), (780, 816))
        self.assertEqual((int(rows.min()), int(rows.max())), (195, 334))
        self.assertEqual(int(maps["union"].sum()), 112465)
        self.assertAlmostEqual(int(maps["mask"].sum()) / int(maps["union"].sum()), 0.05250, delta=1e-5)  # below SURFACE_LIMIT 0.10

    def test_d_controls_the_panes_and_the_ticket_position(self):
        quads = tuple((*pane, 0.0) for pane in compare.PANES["ras-thin-smooth"])
        self.assertTrue(np.array_equal(layers.quad_map(quads, W, H), compare.pane_map("ras-thin-smooth", W, H)))
        front = compare.pane_map("ras-thin-smooth", W, H)
        ticket = layers.quad_map(((-0.45, 1.45, 1.0, 1.0, -0.3),), W, H) >= 0
        overlap = ticket & (front >= 0)
        self.assertEqual(int(overlap.sum()), 13225)
        self.assertTrue(bool(np.all(front[overlap] == 0)))  # all behind ras-p0
        union = ticket | (front >= 0)
        self.assertAlmostEqual(int(overlap.sum()) / int(union.sum()), 0.12578, delta=1e-5)  # above 0.10: the refusal that R9 avoids

    def test_d_the_first_quad_wins(self):
        same = layers.quad_map(((0.0, 1.0, 1.0, 1.0, 0.0), (0.0, 1.0, 1.0, 1.0, 0.0)), W, H)
        self.assertGreater(int((same == 0).sum()), 0)
        self.assertEqual(int((same == 1).sum()), 0)  # the second quad is behind the first on every pixel
        self.assertEqual(int((same == -1).sum()) + int((same == 0).sum()), W * H)


class Arithmetic(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-layers-26-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.original = compare.raster_reference
        self.addCleanup(self.restore)
        self.mask = np.zeros((8, 16), dtype=bool)
        self.mask[2:6, 4:12] = True

    def restore(self):
        compare.raster_reference = self.original

    def terms(self):
        mask = self.mask

        def fake(snapshot, opaque, out, control=None):
            k = ref.read_pfm(opaque).astype(np.float64)
            image = k.copy()
            image[mask] = (1.0 - A) * k[mask] + A * (np.array(C) + np.array(T) * k[mask])
            return {"image": image, "mask": mask, "roi": mask, "report": {}}

        compare.raster_reference = fake
        return layers.layer_terms("snapshot", self.tmp / "terms", 16, 8)

    def test_e_the_terms_of_one_layer(self):
        terms = self.terms()
        self.assertTrue(bool(np.all(np.abs(terms["x"][self.mask] - np.array([0.77, 0.665, 0.575])) < 1e-9)))
        self.assertTrue(bool(np.all(np.abs(terms["ar"][self.mask] - np.array([0.025, 0.02, 0.015])) < 1e-9)))
        self.assertTrue(bool(np.all(terms["x"][~self.mask] == 0.0)))
        self.assertTrue(bool(np.all(terms["ar"][~self.mask] == 0.0)))
        self.assertTrue(np.array_equal(terms["mask"], self.mask))
        self.assertTrue(bool(np.all(ref.read_pfm(self.tmp / "terms" / "const-0.pfm") == 1.0)))
        self.assertTrue(bool(np.all(ref.read_pfm(self.tmp / "terms" / "const-1.pfm") == 2.0)))

    def test_e_two_masks_that_differ_are_refused(self):
        masks = iter([self.mask, ~self.mask])

        def fake(snapshot, opaque, out, control=None):
            mask = next(masks)
            return {"image": np.zeros((8, 16, 3)), "mask": mask, "roi": mask, "report": {}}

        compare.raster_reference = fake
        with self.assertRaises(ValueError):
            layers.layer_terms("snapshot", self.tmp / "refused", 16, 8)

    def test_e_the_scalar_expectation(self):
        terms = self.terms()
        opaque = np.empty((8, 16, 3), dtype=np.float64)  # float64: the typed values exactly (float32 0.8 alone is 1e-8 away)
        opaque[:] = (0.8, 1.2, 2.0)
        model = layers.scalar_expectation(terms, opaque)
        self.assertTrue(bool(np.all(np.abs(model[self.mask] - np.array([0.56966, 0.83699, 1.37665])) < 1e-9)))
        self.assertTrue(np.array_equal(model[~self.mask], opaque[~self.mask]))

    def test_e_the_two_row_model_and_the_clamp(self):
        def terms(x, ar):
            image = np.zeros((2, 2, 3))
            image[:] = x
            return {"x": image, "ar": np.full((2, 2, 3), ar), "mask": np.ones((2, 2), dtype=bool)}

        opaque = np.zeros((2, 2, 3))
        opaque[:] = (0.0, 0.0, 4.0)
        both = terms((0.9, 0.1, 0.05), 0.0)
        clamped, unclamped = layers.two_row_model(both, both, opaque)
        self.assertTrue(bool(np.all(np.abs(unclamped[0, 0] - np.array([0.0, 0.0, -0.812586])) < 1e-9)))
        self.assertTrue(bool(np.all(clamped[0, 0] == 0.0)))
        ones = np.ones((2, 2, 3))
        mild = terms((0.96, 0.96, 0.96), 0.02)
        clamped, unclamped = layers.two_row_model(mild, mild, ones)
        self.assertTrue(bool(np.all(np.abs(unclamped - 0.9608) < 1e-9)))
        self.assertTrue(bool(np.all(np.abs(clamped - 0.9608) < 1e-9)))

    def test_e_counts_outside_glass_and_differences(self):
        image = np.zeros((4, 4, 3), dtype=np.float32)
        image[0, 0] = (0.0, 0.0, -0.1)
        self.assertEqual(layers.negative_pixels(image), 1)
        self.assertEqual(layers.negative_pixels(image, np.zeros((4, 4), dtype=bool)), 0)
        image[1, 1] = (np.nan, 0.0, 0.0)
        self.assertEqual(layers.nonfinite_pixels(image), 1)
        for row, column, pixels in ((10, 10, 25), (0, 0, 9)):
            mask = np.zeros((32, 32), dtype=bool)
            mask[row, column] = True
            outside = layers.outside_glass(mask)
            self.assertEqual(int((~outside).sum()), pixels, (row, column))
            self.assertFalse(bool(outside[row, column]))
        a = np.zeros((4, 4, 3), dtype=np.float32)
        b = a.copy()
        self.assertEqual(layers.differing_pixels(a, b), 0)
        b[2, 2, 1] = 1.0
        self.assertEqual(layers.differing_pixels(a, b), 1)
        self.assertEqual(layers.differing_pixels(a, b, np.zeros((4, 4), dtype=bool)), 0)
        nan = np.array([[[np.nan, 0.0, 0.0]]], dtype=np.float32)
        self.assertEqual(layers.differing_pixels(nan, nan.copy()), 0)  # equal NaN bit patterns
        zero, negative_zero = np.zeros((1, 1, 3), dtype=np.float32), np.zeros((1, 1, 3), dtype=np.float32)
        negative_zero[0, 0, 0] = -0.0
        self.assertEqual(layers.differing_pixels(zero, negative_zero), 1)  # 0.0 against -0.0
        with self.assertRaises(ValueError):
            layers.differing_pixels(a, np.zeros((4, 5, 3), dtype=np.float32))


class Kinds(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module("26")
        self.original = compare.raster_reference
        self.addCleanup(self.restore)
        self.base = np.full((H, W, 3), 0.8, dtype=np.float32)
        self.calls = []
        self.printed = ""

    def restore(self):
        compare.raster_reference = self.original

    def kind(self, function, *args):
        """The kind's result; its printed bookkeeping must not hold the words FAIL / ERROR."""
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            result = function(*args)
        self.printed = stdout.getvalue()
        self.assertNotIn("FAIL", self.printed)
        self.assertNotIn("ERROR", self.printed)
        return result

    def write(self, out, key, image=None, report=None, snapshot=False, log=None, flags=None):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        if image is not None:
            reftests.write_pfm_bytes(folder / "engine.pfm", image)
        if report is not None:
            (folder / "report.json").write_text(json.dumps(report))
        if snapshot or flags is not None:
            (folder / "snapshot").mkdir(exist_ok=True)
        if flags is not None:
            (folder / "snapshot" / "scene.json").write_text(json.dumps({"instances": [{"slot": i, "flags": f} for i, f in enumerate(flags)]}))
        if log is not None:
            (folder / "engine.log").write_text(log)
        return folder

    @staticmethod
    def report(routed=4, caps="Apple9 (forced)", rt=True):
        return {"transparency": {"raster_transport_instances": routed}, "hardware": {"effective_capabilities": caps}, "rt": {"enabled": rt}}

    def masks(self, rig):
        pm = compare.pane_map(rig, W, H)
        return pm >= 0, compare.erode_same(pm)

    def seam(self, mask, roi, reference_image, control_scale=1.5):
        """A fake of raster_reference: the control renders `control_scale` times the reference image."""

        def fake(snapshot, opaque_path, out_dir, control=None):
            self.calls.append(control)
            scale = control_scale if control else 1.0
            return {"image": reference_image * np.float32(scale), "mask": mask, "roi": roi,
                    "report": {"dropped_pixels": 0, "unrefracted_pixels": 0}}

        compare.raster_reference = fake

    def variant(self, key, need, context=None, own_report=None, need_report=None, candidate=None, opaque=None, spec=None,
                reference_scale=1.002, control_scale=1.5, scene_rig=None):
        out = self.fresh()
        spec = dict(self.registry.keys[key]) if spec is None else spec
        rig = scene_rig or spec["scene"].split("/")[0]
        mask, roi = self.masks("ras-thin-smooth" if rig not in compare.PANES else rig)
        candidate = self.base if candidate is None else candidate
        folder = self.write(out, key, candidate, report=own_report or self.report(), snapshot=True)
        self.write(out, need, self.base if opaque is None else opaque, report=need_report or self.report())
        self.seam(mask, roi, candidate * np.float32(reference_scale), control_scale)
        return self.kind(self.mod.ras1_variant, {"variant": None} if context is None else context, key, spec, folder), folder

    # --- ras1-variant: overflow ------------------------------------------------------------------------------------------------
    def test_f_overflow_outside_a_variant_run_fails_without_a_model_run(self):
        result, folder = self.variant("ras-thin-rough@overflow", "ras-thin-rough@opaque")
        self.assertFalse(result["pass"])
        self.assertIn("--variant overflow", result["reason"])
        self.assertEqual(self.calls, [])
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_f_overflow_in_a_variant_run_passes_and_its_control_fails_the_gate(self):
        result, _ = self.variant("ras-thin-rough@overflow", "ras-thin-rough@opaque", context={"variant": "overflow"})
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["variant"], "overflow")
        self.assertTrue(result["controls"]["lod-zero"]["fails_gate"])
        self.assertEqual(self.calls, [None, "lod-zero"])
        self.assertEqual(result["opaque_outside_glass"]["differing_pixels"], 0)
        self.assertGreater(result["opaque_outside_glass"]["pixels"], 0)
        self.assertLess(result["opaque_outside_glass"]["pixels"], W * H)

    def test_f_a_blended_overflow_key_has_both_controls(self):
        result, _ = self.variant("ras-blended-pane@overflow", "ras-blended-pane@opaque", context={"variant": "overflow"},
                                 own_report=self.report(routed=2))  # the blended rig has two panes
        self.assertTrue(result["pass"], result)
        self.assertEqual(set(result["controls"]), {"lod-zero", "coverage-ignored"})
        self.assertTrue(all(c["fails_gate"] for c in result["controls"].values()))

    def test_f_a_reference_out_of_the_gate_fails_the_variant(self):
        result, _ = self.variant("ras-thin-rough@overflow", "ras-thin-rough@opaque", context={"variant": "overflow"}, reference_scale=1.05)
        self.assertFalse(result["pass"])
        self.assertIn("RAS-1", result["reason"])

    def test_f_a_missing_opaque_capture_names_the_key_to_select(self):
        out = self.fresh()
        key = "ras-thin-rough@overflow"
        folder = self.write(out, key, self.base, report=self.report(), snapshot=True)
        result = self.kind(self.mod.ras1_variant, {"variant": "overflow"}, key, dict(self.registry.keys[key]), folder)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-thin-rough@opaque", result["reason"])

    def test_f_a_variant_outside_the_list_is_a_value_error(self):
        out = self.fresh()
        spec = dict(self.registry.keys["ras-thin-rough@overflow"])
        folder = self.write(out, "ras-thin-rough@bogus", self.base, report=self.report(), snapshot=True)
        with self.assertRaises(ValueError):
            self.mod.ras1_variant({"variant": "overflow"}, "ras-thin-rough@bogus", spec, folder)

    # --- ras1-variant: the scalar model of F4 (ii) --------------------------------------------------------------------------------
    def scalar_fixture(self, candidate_kind):
        self.mod.OVERFLOW_MODEL = "scalar"
        key, need = "ras-thin-rough@overflow", "ras-thin-rough@opaque"
        out = self.fresh()
        mask, roi = self.masks("ras-thin-rough")
        ramp = np.linspace(0.6, 1.4, W, dtype=np.float32)
        opaque = np.ascontiguousarray(np.broadcast_to(ramp[None, :, None], (H, W, 3)))
        h = opaque.astype(np.float64)
        c, t = np.array(C), np.array(T)
        x = (1.0 - A) + A * t
        scalar = h.copy()
        scalar[mask] = float(x @ np.array(LUM)) * h[mask] + A * c
        pyramid = h.copy()
        pyramid[mask] = (1.0 - A) * h[mask] + A * (c + t * 1.3 * h[mask])
        candidate = scalar if candidate_kind == "scalar" else pyramid

        def fake(snapshot, opaque_path, out_dir, control=None):
            self.calls.append(control)
            k = ref.read_pfm(opaque_path).astype(np.float64)
            image = k.copy()
            if bool(k.min() == k.max()):  # a constant opaque image: the thin-walled row over k
                image[mask] = (1.0 - A) * k[mask] + A * (c + t * k[mask])
            else:  # the real opaque image: the pyramid row (the blur makes the background 1.3 H)
                image[mask] = (1.0 - A) * k[mask] + A * (c + t * 1.3 * k[mask])
            return {"image": image, "mask": mask, "roi": roi, "report": {"dropped_pixels": 0, "unrefracted_pixels": 0}}

        compare.raster_reference = fake
        folder = self.write(out, key, candidate.astype(np.float32), report=self.report(), snapshot=True)
        self.write(out, need, opaque, report=self.report())
        return self.kind(self.mod.ras1_variant, {"variant": "overflow"}, key, dict(self.registry.keys[key]), folder)

    def test_f_the_scalar_model_accepts_the_scalar_row_and_its_control_fails_the_gate(self):
        result = self.scalar_fixture("scalar")
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["model"], "scalar")
        self.assertTrue(result["controls"]["pyramid-model"]["fails_gate"])
        self.assertEqual(self.calls, [None, None, None])  # the pyramid reference and the two constant renders; no KEYS control is run

    def test_f_the_scalar_model_rejects_the_pyramid_image(self):
        result = self.scalar_fixture("pyramid")
        self.assertFalse(result["pass"])
        self.assertEqual(result["model"], "scalar")

    # --- ras1-variant: apple9 and rt evidence -----------------------------------------------------------------------------------
    def test_f_apple9_needs_the_flag_in_both_reports(self):
        key, need = "ras-thin-rough@apple9", "ras-thin-rough@opaque-apple9"
        result, _ = self.variant(key, need, own_report=self.report(caps="Apple10"), need_report=self.report(caps="Apple9 (forced)"))
        self.assertFalse(result["pass"])
        self.assertIn("effective_capabilities", result["reason"])
        self.assertIn("Apple10", result["reason"])
        self.assertEqual(self.calls, [])
        result, _ = self.variant(key, need, own_report=self.report(caps="Apple9 (forced)"), need_report=self.report(caps="Apple9 (forced)"))
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["variant"], "apple9")
        result, _ = self.variant(key, need, own_report=self.report(caps="Apple9 (forced)"), need_report=self.report(caps="Apple10"))
        self.assertFalse(result["pass"])  # the need's report counts as well

    def test_f_rt_needs_rt_enabled_and_the_same_opaque_image(self):
        key, need = "ras-thin-smooth@rt", "ras-thin-smooth@opaque-rt"
        result, _ = self.variant(key, need, own_report=self.report(rt=False))
        self.assertFalse(result["pass"])
        self.assertIn("rt.enabled", result["reason"])
        result, _ = self.variant(key, need)
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["tint-removed"]["fails_gate"])
        self.assertEqual(result["opaque_outside_glass"]["differing_pixels"], 0)
        moved = self.base.copy()
        moved[0, 0, 0] = np.float32(0.9)  # one pixel outside the glass differs between the candidate and the opaque capture
        result, _ = self.variant(key, need, candidate=moved)
        self.assertFalse(result["pass"])
        self.assertIn("not reproducible", result["reason"])
        self.assertEqual(result["opaque_outside_glass"]["differing_pixels"], 1)

    def test_f_the_same_difference_is_only_published_for_apple9(self):
        moved = self.base.copy()
        moved[0, 0, 0] = np.float32(0.9)
        result, _ = self.variant("ras-thin-rough@apple9", "ras-thin-rough@opaque-apple9", candidate=moved)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["opaque_outside_glass"]["differing_pixels"], 1)

    def test_f_a_rig_without_a_pane_map_is_not_checked(self):
        spec = {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": [], "scene": "route-glass",
                "gated": False, "needs": ["route-glass@opaque-rt"]}
        moved = self.base.copy()
        moved[0, 0, 0] = np.float32(0.9)
        result, _ = self.variant("route-glass@rt", "route-glass@opaque-rt", candidate=moved, spec=spec)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["opaque_outside_glass"], "not checked")  # no void rule either

    # --- ras-identity -------------------------------------------------------------------------------------------------------------
    def identity(self, key, need, log, candidate=None, plain=None):
        out = self.fresh()
        spec = dict(self.registry.keys[key])
        folder = self.write(out, key, self.base if candidate is None else candidate, log=log)
        self.write(out, need, self.base if plain is None else plain)
        return self.kind(self.mod.ras_identity, None, key, spec, folder), folder

    def test_f_the_async_probe_and_byte_identity(self):
        key, need = "ras-thin-rough@async", "ras-thin-rough@model"
        probe = "frame 1\nASYNC-COMPUTE frames=8 checked=8 mismatches=0 PASS\nEXIT 0\n"
        result, _ = self.identity(key, need, probe)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["rule"], "0-byte")
        self.assertTrue(result["equal"])
        self.assertEqual(result["differing_pixels"], 0)
        changed = self.base.copy()
        changed[5, 5, 1] = np.float32(0.9)
        result, _ = self.identity(key, need, probe, candidate=changed)
        self.assertFalse(result["pass"])
        self.assertEqual(result["differing_pixels"], 1)
        result, _ = self.identity(key, need, "no probe here\n")
        self.assertFalse(result["pass"])
        result, _ = self.identity(key, need, "ASYNC-COMPUTE frames=8 checked=8 mismatches=3 FAIL\n")
        self.assertFalse(result["pass"])
        result, _ = self.identity(key, need, probe + probe)  # exactly one probe line
        self.assertFalse(result["pass"])

    def test_f_the_transients_probe(self):
        key, need = "ras-thin-rough@transients", "ras-thin-rough@model"
        result, _ = self.identity(key, need, "GRAPH-TRANSIENTS frames=8 checked=8 mismatches=0 PASS\n")
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["variant"], "transients")
        result, _ = self.identity(key, need, "ASYNC-COMPUTE frames=8 checked=8 mismatches=0 PASS\n")  # the other probe is not this one's
        self.assertFalse(result["pass"])

    def test_f_a_missing_plain_capture_names_the_key_and_a_bad_variant_is_refused(self):
        out = self.fresh()
        key = "ras-thin-rough@async"
        folder = self.write(out, key, self.base, log="ASYNC-COMPUTE frames=8 checked=8 mismatches=0 PASS\n")
        result = self.kind(self.mod.ras_identity, None, key, dict(self.registry.keys[key]), folder)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-thin-rough@model", result["reason"])
        with self.assertRaises(ValueError):
            self.mod.ras_identity(None, "ras-thin-rough@bogus", dict(self.registry.keys[key]), folder)

    def mirrored(self, own_flags, plain_flags=(23, 23, 23, 23), candidate=None, scale=1.002):
        out = self.fresh()
        key = "ras-thin-smooth@mirrored"
        spec = dict(self.registry.keys[key])
        folder = self.write(out, key, self.base if candidate is None else candidate, report=self.report(), flags=own_flags)
        self.write(out, "ras-thin-smooth@model", self.base, flags=plain_flags)
        self.write(out, "ras-thin-smooth/mirror=1@opaque", self.base)
        mask, roi = self.masks("ras-thin-smooth")
        self.seam(mask, roi, (self.base if candidate is None else candidate) * np.float32(scale), 1.5)
        return self.kind(self.mod.ras_identity, None, key, spec, folder), folder

    def test_f_mirrored_byte_identity_needs_exactly_one_mirrored_instance(self):
        result, folder = self.mirrored((31, 23, 23, 23))
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["rule"], "0-byte")
        self.assertEqual(self.calls, [])  # no reference call
        self.assertTrue((folder / "evaluation.json").is_file())
        result, _ = self.mirrored((23, 23, 23, 23))  # the flag did not take effect
        self.assertFalse(result["pass"])
        result, _ = self.mirrored((31, 31, 23, 23))  # two mirrored instances
        self.assertFalse(result["pass"])
        result, _ = self.mirrored((31, 23, 23, 23), plain_flags=(31, 23, 23, 23))  # the rig's own capture must hold none
        self.assertFalse(result["pass"])

    def glass_flip(self):
        candidate = self.base.copy()
        pm = compare.pane_map("ras-thin-smooth", W, H)
        rows, columns = np.where(pm == 0)
        for row, column in zip(rows[:20], columns[:20]):
            candidate[row, column, 0] = np.nextafter(candidate[row, column, 0], np.float32(2.0))
        return candidate

    def test_f_mirrored_falls_back_to_ras1_when_the_bytes_differ(self):
        result, _ = self.mirrored((31, 23, 23, 23), candidate=self.glass_flip())
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["rule"], "ras1-fallback")
        self.assertFalse(result["equal"])
        self.assertEqual(result["differing_pixels"], 20)
        self.assertTrue(result["fallback"]["pass"])
        self.assertNotIn("controls", result["fallback"])
        self.assertEqual(self.calls, [None])  # no control of the fallback
        result, _ = self.mirrored((31, 23, 23, 23), candidate=self.glass_flip(), scale=1.5)
        self.assertFalse(result["pass"])
        self.assertEqual(result["rule"], "ras1-fallback")
        self.assertFalse(result["fallback"]["pass"])
        result, _ = self.mirrored((23, 23, 23, 23), candidate=self.glass_flip())  # the evidence is required under both rules
        self.assertFalse(result["pass"])

    # --- ras-overlap ----------------------------------------------------------------------------------------------------------------
    def overlap(self, x=(0.9, 0.1, 0.05), ar=(0.0, 0.0, 0.0), routed=5, edit=None, roi_value=(0.0, 0.0, 0.0)):
        out = self.fresh()
        key = "ras-thin-overlap"
        spec = dict(self.registry.keys[key])
        maps = layers.overlap_maps(W, H)
        opaque = np.empty((H, W, 3), dtype=np.float32)
        opaque[:] = (0.0, 0.0, 4.0)
        candidate = opaque.copy()
        candidate[maps["roi"]] = roi_value
        if edit:
            edit(candidate)
        folder = self.write(out, key, candidate, report=self.report(routed=routed), snapshot=True)
        self.write(out, "ras-thin-overlap@opaque", opaque, snapshot=True)
        front_folder = self.write(out, "ras-thin-smooth@opaque", opaque, snapshot=True)
        back_folder = self.write(out, "ras-thin-overlap/back=1@opaque", opaque, snapshot=True)
        front_mask = compare.pane_map("ras-thin-smooth", W, H) >= 0
        back_mask = maps["copy"]
        main_name = folder.name
        xs, ars = np.array(x), np.array(ar)

        def fake(snapshot, opaque_path, out_dir, control=None):
            owner = pathlib.Path(snapshot).parent.name
            if owner == main_name:
                return {"image": opaque.astype(np.float64), "mask": maps["mask"], "roi": maps["roi"], "report": {"dropped_pixels": 777}}
            mask = front_mask if owner == front_folder.name else back_mask
            self.assertIn(owner, (front_folder.name, back_folder.name))
            k = ref.read_pfm(opaque_path).astype(np.float64)
            image = k.copy()
            image[mask] = ars + xs * k[mask]  # (1 - a) k + a (R + T k) with the terms x and ar
            return {"image": image, "mask": mask, "roi": mask, "report": {"dropped_pixels": 0}}

        compare.raster_reference = fake
        return self.kind(self.mod.ras_overlap, None, key, spec, folder), folder

    def test_f_the_overlap_passes_and_exercises_the_clamp(self):
        result, folder = self.overlap()
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["overlap"]["mean"], 0.0)
        self.assertEqual(result["overlap"]["model_negative_pixels"], 5180)
        self.assertEqual(result["overlap"]["roi_pixels"], 5180)
        self.assertEqual(result["overlap"]["pixels"], 5904)
        self.assertTrue(result["overlap"]["within_ras1"])
        self.assertEqual(result["negative_pixels"], 0)
        self.assertEqual(result["nonfinite_pixels"], 0)
        self.assertEqual(result["raster_transport_instances"], 5)
        self.assertEqual(result["dropped_pixels"], 777)
        self.assertIn("single", result)
        self.assertTrue((folder / "front" / "const-0.pfm").is_file())
        self.assertTrue((folder / "back" / "const-1.pfm").is_file())
        self.assertIn("overlap 5904 roi 5180 model-negative 5180", self.printed)

    def test_f_a_negative_pixel_a_nan_and_a_wrong_routing_fail(self):
        def negative(image):
            image[0, 0] = (0.0, 0.0, -0.1)

        result, _ = self.overlap(edit=negative)
        self.assertFalse(result["pass"])
        self.assertEqual(result["negative_pixels"], 1)

        def nan(image):
            image[0, 0, 0] = np.nan

        result, _ = self.overlap(edit=nan)
        self.assertFalse(result["pass"])
        self.assertEqual(result["nonfinite_pixels"], 1)
        result, _ = self.overlap(routed=4)
        self.assertFalse(result["pass"])
        self.assertIn("4", result["reason"])
        self.assertIn("5", result["reason"])

    def test_f_terms_that_never_go_negative_are_a_non_discriminating_fixture(self):
        result, _ = self.overlap(x=(0.9, 0.9, 0.9), ar=(0.02, 0.02, 0.02))
        self.assertFalse(result["pass"])
        self.assertEqual(result["overlap"]["model_negative_pixels"], 0)
        self.assertIn("non-discriminating", result["reason"])

    def test_f_a_missing_back_capture_names_the_key_to_select(self):
        out = self.fresh()
        key = "ras-thin-overlap"
        folder = self.write(out, key, self.base, report=self.report(routed=5), snapshot=True)
        self.write(out, "ras-thin-overlap@opaque", self.base, snapshot=True)
        self.write(out, "ras-thin-smooth@opaque", self.base, snapshot=True)
        result = self.kind(self.mod.ras_overlap, None, key, dict(self.registry.keys[key]), folder)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-thin-overlap/back=1@opaque", result["reason"])

    # --- m1-roi -----------------------------------------------------------------------------------------------------------------------
    def m1(self, mixed=None, glass=None, context=None, mask_rows=(300, 400), mask_columns=(100, 200), mixed_log="", glass_log="", empty_mask=False):
        out = self.fresh()
        key = "route-mixed@m1-roi"
        spec = dict(self.registry.keys[key])
        half = np.full((H, W, 3), 0.5, dtype=np.float32)
        mixed = half.copy() if mixed is None else mixed
        glass = half.copy() if glass is None else glass
        folder = f16_check.key_dir(out, key)
        self.write(out, "route-mixed@m1", mixed, log=mixed_log)
        self.write(out, "route-glass@m1", glass, log=glass_log, snapshot=True)
        mask = np.zeros((H, W), dtype=bool)
        if not empty_mask:
            mask[mask_rows[0]:mask_rows[1], mask_columns[0]:mask_columns[1]] = True

        def fake(snapshot, opaque_path, out_dir, control=None):
            self.calls.append((pathlib.Path(snapshot).parent.name, pathlib.Path(opaque_path).parent.name))
            return {"image": np.zeros((H, W, 3), dtype=np.float32), "mask": mask, "roi": mask, "report": {"dropped_pixels": 0}}

        compare.raster_reference = fake
        return self.kind(self.mod.m1_roi, {"variant": "overflow"} if context is None else context, key, spec, folder), folder

    def test_f_the_m1_judge_is_evaluated_in_a_variant_run_only(self):
        result, _ = self.m1(context={"variant": None})
        self.assertFalse(result["pass"])
        self.assertIn("--variant overflow", result["reason"])

    def test_f_equal_rows_pass_at_zero_ulp_and_the_other_rows_are_not_compared(self):
        mixed = np.full((H, W, 3), 0.5, dtype=np.float32)
        mixed[:240] += np.float32(0.1)
        result, folder = self.m1(mixed=mixed)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["rule"], "0-ulp")
        self.assertEqual(result["differing_pixels"], 0)
        self.assertEqual(result["region_pixels"], 10000)
        self.assertEqual(result["rows"], [240, 720])
        self.assertEqual(result["bound"], 0.002)
        self.assertEqual(self.calls, [("route-glass@m1", "route-glass@m1")])  # the glass run's snapshot and capture
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_f_one_pixel_of_the_region_passes_the_lit_rule(self):
        mixed = np.full((H, W, 3), 0.5, dtype=np.float32)
        mixed[350, 150, 0] = np.float32(0.501)
        result, _ = self.m1(mixed=mixed)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["rule"], "ovf1-lit")
        self.assertEqual(result["differing_pixels"], 1)
        self.assertAlmostEqual(result["mean_abs"], 1e-3 / 30000.0, delta=1e-10)

    def test_f_a_shift_of_the_region_fails_the_lit_rule(self):
        mixed = np.full((H, W, 3), 0.5, dtype=np.float32)
        mixed[300:400, 100:200] += np.float32(0.01)
        result, _ = self.m1(mixed=mixed)
        self.assertFalse(result["pass"])
        self.assertEqual(result["rule"], "ovf1-lit")
        self.assertAlmostEqual(result["mean_abs"], 0.01, delta=1e-6)

    def test_f_a_shift_outside_the_region_passes_and_the_row_mean_is_published(self):
        mixed = np.full((H, W, 3), 0.5, dtype=np.float32)
        mixed[600:720] += np.float32(0.01)
        result, _ = self.m1(mixed=mixed)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["rule"], "ovf1-lit")
        self.assertEqual(result["mean_abs"], 0.0)
        self.assertAlmostEqual(result["row_mean_abs"], 0.0025, delta=1e-6)  # 0.01 x 120 / 480
        result, _ = self.m1(mixed=mixed, empty_mask=True)  # no transmissive-surface pixel to judge the difference on
        self.assertFalse(result["pass"])
        self.assertIn("no transmissive-surface pixel", result["reason"])

    def test_f_an_unserved_skip_in_either_log_fails(self):
        notice = "Transparency pass: overflow skip not served (no indexed draw)\n"
        result, _ = self.m1(mixed_log=notice)
        self.assertFalse(result["pass"])
        self.assertIn("route-mixed@m1", result["reason"])
        result, _ = self.m1(glass_log=notice)
        self.assertFalse(result["pass"])
        self.assertIn("route-glass@m1", result["reason"])

    def test_f_captures_of_different_sizes_are_an_invalid_run(self):
        with self.assertRaises(RuntimeError) as caught:
            self.m1(glass=np.full((H, W - 1, 3), 0.5, dtype=np.float32))
        self.assertIn("m1-roi: invalid run", str(caught.exception))

    def test_f_a_missing_glass_capture_names_the_key_to_select(self):
        out = self.fresh()
        key = "route-mixed@m1-roi"
        self.write(out, "route-mixed@m1", self.base, log="")
        result = self.kind(self.mod.m1_roi, {"variant": "overflow"}, key, dict(self.registry.keys[key]), f16_check.key_dir(out, key))
        self.assertFalse(result["pass"])
        self.assertIn("select route-glass@m1", result["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
