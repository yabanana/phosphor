#!/usr/bin/env python3
"""F16 ticket 27b (brief 27b1): tests of tools/f16_keys/27b.py (the keys of the exit rigs and their four kinds `ras1-exit`,
`ras5-fallback`, `ras-depth` and `ras-atmosphere-report`).  No GPU process: the registry, the plan mode and synthetic captures in
temporary folders, the reference seams (`f16_raster_compare.raster_reference`, and for the depth kind `f16_raster_reference.main`,
`scene_from_snapshot`, `MitsubaCaster` and `analyse`) replaced.

Every expected value below is typed from the brief or the ticket (the key names, states and capture-line options, the pre-measurement
numbers 1 500 / 1 % / 5 000 / 2 000, the thresholds mean 0.5 % / p99 2 % of RAS-1 and p99 2 % of RAS-5, the depth relative 1e-5 and its
control scale 1.0001), never produced by the code under test.

Run offline (also `ctest -R f16_keys_27b_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_27b.py [Class ...]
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
import types
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_raster_compare as compare  # noqa: E402
import f16_raster_reference as raster  # noqa: E402
import f16_reference as fref  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
W, H = 1280, 720
SW, SH = 8, 6  # the small images of the depth and atmosphere kinds
# The nineteen keys of the brief's B3, in its order (keys 16 and 17 are script keys: no scene).
ALL19 = ["ras-foreground@opaque", "ras-foreground@model", "ras-offscreen@opaque", "ras-offscreen@fallback", "ras-offscreen@model",
         "ras-foreground@rt-opaque", "ras-foreground@rt", "ras-foreground/mirror=1@opaque", "ras-foreground@mirrored", "ras-foreground@async",
         "ras-foreground@transients", "ras-offscreen@async", "ras-offscreen@transients", "ras-offscreen@atmosphere", "ras-foreground@depth",
         "ras-volume-toggle@activation", "ras-volume-toggle@deferral", "ras-foreground/emitter=1@opaque", "ras-foreground@emitter"]
SUPPORT = ["ras-foreground@opaque", "ras-offscreen@opaque", "ras-foreground@rt-opaque", "ras-foreground/mirror=1@opaque",
           "ras-foreground/emitter=1@opaque"]
ACTIVE = [name for name in ALL19 if name not in SUPPORT]
R11 = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
RT = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]
MODEL = "ras-foreground@model"
FALLBACK = "ras-offscreen@fallback"
OFFSCREEN_MODEL = "ras-offscreen@model"
EMITTER = "ras-foreground@emitter"
DEPTH = "ras-foreground@depth"
ATMOSPHERE = "ras-offscreen@atmosphere"
# Reference counts of a rig that meets the ticket's pre-measurement assertions (1 500, 1 % of the mask, 5 000, 2 000).
FOREGROUND_COUNTS = {"foreground_pixels": 2000, "offscreen_pixels": 0, "fade_band_pixels": 0, "foreground_silhouette_pixels": 20, "mask_pixels": 20000}
OFFSCREEN_COUNTS = {"foreground_pixels": 0, "offscreen_pixels": 6000, "fade_band_pixels": 2500, "foreground_silhouette_pixels": 0, "mask_pixels": 30800}


def load_module(stem, directory=KEYS_DIR, label=""):
    spec = importlib.util.spec_from_file_location(f"f16_keys_{stem}_under_test{label}", pathlib.Path(directory) / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def literal(path, name):
    """The value of the module-level assignment `name = <literal>` of a source file, read by `ast` (the file is not executed)."""
    for node in ast.parse(pathlib.Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-27b-")).resolve()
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


# --- (a) the registry ----------------------------------------------------------------------------------------------------------------
class Registry(Env):
    def test_a_states_owners_and_gates(self):
        self.assertEqual(len(ALL19), 19)
        self.assertEqual(len(set(ALL19)), 19)
        self.assertEqual(len(SUPPORT), 5)
        self.assertEqual(len(ACTIVE), 14)
        for name in SUPPORT:
            self.assertEqual(f16_check.key_state(self.registry, name), "support", name)
        for name in ACTIVE:
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
        for name in ALL19:
            self.assertEqual(self.registry.keys[name]["owner"], "27b", name)
            self.assertEqual(self.registry.keys[name]["module"], "27b", name)
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
        for name in ("pending:RAS-1:27b", "pending:RAS-5:27b"):
            self.assertEqual(f16_check.key_state(self.registry, name), "retired", name)
            self.assertIn(name, self.registry.retired)
        table = f16_check.gate_table(self.registry)
        self.assertIn("ras-offscreen@fallback", table["RAS-5"]["keys"])
        self.assertNotIn("pending:RAS-5:27b", table["RAS-5"]["keys"])
        for name in ("ras-foreground@model", "ras-offscreen@model", "ras-foreground@rt", "ras-foreground@emitter"):
            self.assertIn(name, table["RAS-1"]["keys"], name)
        self.assertNotIn("pending:RAS-1:27b", table["RAS-1"]["keys"])
        self.assertEqual(sum(1 for name in ALL19 if self.registry.keys[name]["scene"] is not None), 17)

    def test_a_kinds_needs_controls_and_scripts(self):
        for kind in ("ras1-exit", "ras5-fallback", "ras-depth", "ras-atmosphere-report"):
            self.assertIn(kind, self.registry.kinds)
            self.assertEqual(self.registry.kinds[kind].__module__, "f16_keys_27b", kind)
        for name in ALL19[8:13]:  # keys 9-13
            self.assertEqual(self.registry.keys[name]["kind"], "ras-identity", name)
        self.assertEqual(self.registry.kinds["ras-identity"].__module__, "f16_keys_26")  # 26a1's kind, registered once
        keys = self.registry.keys
        self.assertEqual(keys[MODEL]["controls"], ["lod-zero", "no-foreground-test"])
        self.assertEqual(keys[OFFSCREEN_MODEL]["controls"], ["edge-clamp"])
        self.assertEqual(keys[FALLBACK]["controls"], ["edge-clamp"])
        self.assertEqual(keys[EMITTER]["controls"], ["no-foreground-test"])
        self.assertEqual(keys[DEPTH]["controls"], ["depth-scaled"])
        self.assertEqual(keys["ras-foreground@rt"]["controls"], [])
        self.assertEqual((keys[MODEL]["gate"], keys[MODEL]["threshold"]), ("RAS-1", "ras1"))
        self.assertEqual((keys[FALLBACK]["gate"], keys[FALLBACK]["threshold"]), ("RAS-5", "ras5"))
        self.assertEqual((keys[EMITTER]["gate"], keys[EMITTER]["threshold"], keys[EMITTER]["scene"]), ("RAS-1", "ras1", "ras-foreground/emitter=1"))
        self.assertEqual(keys[EMITTER]["needs"], ["ras-foreground/emitter=1@opaque"])
        self.assertEqual(keys["ras-foreground@mirrored"]["needs"], ["ras-foreground@model", "ras-foreground/mirror=1@opaque"])
        self.assertEqual(keys["ras-foreground@mirrored"]["scene"], "ras-foreground/mirror=1")
        self.assertEqual(keys["ras-foreground@mirrored"]["threshold"], "ras1")
        for name, rig, control in (("ras-volume-toggle@activation", "activation", "no-toggle"), ("ras-volume-toggle@deferral", "deferral", "pipeline-sync")):
            spec = keys[name]
            self.assertEqual((spec["kind"], spec["scene"], spec["script"], spec["rig"], spec["controls"], spec["gated"]),
                             ("script", None, "tools/f16_raster_toggle_check.sh", rig, [control], True), name)
            self.assertEqual(f16_check.script_rig(name, spec), rig)
        self.assertFalse(keys[ATMOSPHERE]["gated"])
        self.assertEqual(keys[ATMOSPHERE]["needs"], ["ras-offscreen@model"])
        self.assertEqual(keys[DEPTH]["needs"], ["ras-foreground@opaque"])


# --- (b) plan mode -------------------------------------------------------------------------------------------------------------------
class PlanMode(Env):
    def test_b_the_capture_lines_and_states(self):
        code, lines, document, out = self.plan(*ALL19)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# ras-foreground@model: active (ticket 27b, gate RAS-1)", lines)
        self.assertIn("# ras-foreground/emitter=1@opaque: support (ticket 27b, gate None)", lines)
        self.assertIn("# ras-offscreen@fallback: active (ticket 27b, gate RAS-5)", lines)
        plan = document["plan"]
        texts = {name: " ".join(plan[name]["capture"]) + " " for name in ALL19 if "capture" in plan[name]}
        self.assertEqual(len(texts), 17)
        self.assertNotIn("capture", plan["ras-volume-toggle@activation"])
        self.assertNotIn("capture", plan["ras-volume-toggle@deferral"])
        for name, text in texts.items():
            self.assertIn(" --transmission raster ", text, name)
            self.assertEqual(plan[name]["capture"].count("--lighting-denoise"), 1, name)
            self.assertIn(" --resolution 1280x720 ", text, name)
        for name in ("ras-foreground@model", "ras-offscreen@fallback", "ras-offscreen@model", "ras-foreground@rt", "ras-foreground@mirrored",
                     "ras-foreground@async", "ras-offscreen@transients", "ras-offscreen@atmosphere", "ras-foreground@emitter"):
            self.assertIn(" --capture-linear-signal hdr ", texts[name], name)
        for name in SUPPORT:
            self.assertIn(" --capture-linear-signal opaque ", texts[name], name)
            self.assertNotIn(" --capture-linear-signal hdr ", texts[name], name)
        self.assertIn(" --capture-linear-signal opaque-depth ", texts[DEPTH])
        self.assertNotIn(" --capture-linear-signal hdr ", texts[DEPTH])
        self.assertIn(" --material-scenario ras-foreground ", texts[MODEL])
        self.assertIn(" --material-scenario ras-offscreen ", texts[FALLBACK])
        for name in ("ras-foreground@rt-opaque", "ras-foreground@rt"):
            self.assertIn(" --rt on ", texts[name], name)
            for part in (" --shadows rt ", " --lighting restir ", " --reflections rt "):
                self.assertIn(part, texts[name], (name, part))
        self.assertIn(" --rt off ", texts[MODEL])  # control: the model run keeps the common arguments
        self.assertIn(" --atmosphere on ", texts[ATMOSPHERE])
        self.assertNotIn(" --atmosphere ", texts[OFFSCREEN_MODEL])
        for name in ("ras-foreground/mirror=1@opaque", "ras-foreground@mirrored"):
            self.assertIn(" --material-scenario ras-foreground/mirror=1 ", texts[name], name)
        for name in ("ras-foreground/emitter=1@opaque", "ras-foreground@emitter"):
            self.assertIn(" --material-scenario ras-foreground/emitter=1 ", texts[name], name)
        self.assertIn(f"{out}/ras-foreground_emitter_1@opaque/engine.pfm ", texts["ras-foreground/emitter=1@opaque"])
        self.assertIn(" --debug-async-compute ", texts["ras-foreground@async"])
        self.assertIn(" --debug-graph-transients ", texts["ras-foreground@transients"])
        self.assertIn(" --debug-async-compute ", texts["ras-offscreen@async"])
        self.assertIn(" --debug-graph-transients ", texts["ras-offscreen@transients"])

    def test_b_the_overflow_run_suffixes_the_need(self):
        code, _, document, _ = self.plan(MODEL, variant="overflow")
        self.assertEqual(code, 0, self.stderr)
        plan = document["plan"]
        self.assertEqual(list(plan), [MODEL, "ras-foreground@opaque"])
        for name in plan:
            text = " ".join(plan[name]["capture"]) + " "
            self.assertIn(f"/{name}@overflow/engine.pfm ", text, name)
            self.assertTrue(text.endswith(" --debug-meshlets 1 --debug-meshlets-corrupt count "), name)
        code, _, plain, _ = self.plan(MODEL)  # control: without the variant there is no suffix and no forcing
        self.assertEqual(code, 0, self.stderr)
        text = " ".join(plain["plan"]["ras-foreground@opaque"]["capture"])
        self.assertNotIn("@overflow", text)
        self.assertNotIn("--debug-meshlets-corrupt", text)


# --- (c) the module text -------------------------------------------------------------------------------------------------------------
class ModuleText(unittest.TestCase):
    def test_c_key_lines_imports_and_constants(self):
        path = KEYS_DIR / "27b.py"
        text = path.read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 19)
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
        for name in ("R11_EXTRA", "VARIANT_EXTRA", "MIRROR_FIELD"):
            self.assertEqual(literal(path, name), literal(KEYS_DIR / "25b.py", name), name)
        self.assertEqual(literal(path, "R11_EXTRA"), R11)
        self.assertEqual(literal(path, "RT_EXTRA"), RT)
        self.assertEqual(literal(path, "RT_EXTRA"), literal(KEYS_DIR / "26.py", "RT_EXTRA"))
        self.assertEqual(literal(path, "ATMOSPHERE_EXTRA"), ["--atmosphere", "on"])
        self.assertEqual(literal(path, "FOREGROUND_MIN"), 1500)
        self.assertEqual(literal(path, "SILHOUETTE_MAX_FRACTION"), 0.01)
        self.assertEqual(literal(path, "OFFSCREEN_MIN"), 5000)
        self.assertEqual(literal(path, "FADE_MIN"), 2000)
        self.assertEqual(literal(path, "DEPTH_RELATIVE"), 1e-5)
        self.assertEqual(literal(path, "DEPTH_CONTROL_SCALE"), 1.0001)
        self.assertEqual(literal(path, "EXIT_RIGS"), {"ras-foreground": ("narrow", 1), "ras-offscreen": ("wide", 1)})
        self.assertEqual(literal(path, "EMITTER_FIELD"), "emitter=1")
        self.assertEqual(literal(path, "ACTIVATES")[:2], ["pending:RAS-1:27b", "pending:RAS-5:27b"])
        self.assertEqual(len(literal(path, "ACTIVATES")), 16)


# --- (d) the kinds over synthetic sibling folders ------------------------------------------------------------------------------------------
class Kinds(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module("27b")
        self.original = compare.raster_reference
        self.addCleanup(self.restore)
        self.base = np.full((H, W, 3), 0.8, dtype=np.float32)
        self.calls = []
        self.printed = ""

    def restore(self):
        compare.raster_reference = self.original

    def kind(self, function, name, spec, folder, context=None):
        """The kind's result; its printed bookkeeping must not hold the words FAIL / ERROR."""
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            result = function(context, name, spec, folder)
        self.printed = stdout.getvalue()
        self.assertNotIn("FAIL", self.printed)
        self.assertNotIn("ERROR", self.printed)
        return result

    @staticmethod
    def region(rows, columns):
        mask = np.zeros((H, W), dtype=bool)
        mask[rows[0]:rows[1], columns[0]:columns[1]] = True
        return mask

    def write(self, out, key, image=None, report=None, snapshot=False):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        if image is not None:
            reftests.write_pfm_bytes(folder / "engine.pfm", image)
        if report is not None:
            (folder / "report.json").write_text(json.dumps(report))
        if snapshot:
            (folder / "snapshot").mkdir(exist_ok=True)
        return folder

    def seam(self, mask, roi, reference_image, control_scale=1.5, counts=None, classes=None):
        """A fake of raster_reference: it writes `classes.pfm` (channel 0 = `classes`) and a report.json with the four counts into `out_dir`
        (as the tool's render does) and renders `control_scale` times the reference image for a control."""
        plane = np.zeros((H, W), dtype=np.float32) if classes is None else np.asarray(classes, dtype=np.float32)

        def fake(snapshot, opaque_path, out_dir, control=None):
            self.calls.append((control, pathlib.Path(out_dir).name))
            out_dir = pathlib.Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            reftests.write_pfm_bytes(out_dir / "classes.pfm", np.stack([plane, np.zeros_like(plane), np.zeros_like(plane)], axis=-1))
            report = {"dropped_pixels": 0, "unrefracted_pixels": 0, **(counts or {})}
            (out_dir / "report.json").write_text(json.dumps(report))
            scale = control_scale if control else 1.0
            return {"image": reference_image * np.float32(scale), "mask": mask, "roi": roi, "report": report}

        compare.raster_reference = fake

    # The synthetic ROI: inside columns 460-600 / rows 250-470 (the view rays of its pixels meet the checkers at z = -3).
    def model_fixture(self, key=MODEL, routed=1, reference_scale=1.002, control_scale=1.5, counts=None, roi_rows=(252, 468), scene=None,
                      particles=None, skip_opaque=False):
        out = self.fresh()
        spec = dict(self.registry.keys[key])
        if scene:
            spec["scene"] = scene
        rig = spec["scene"].split("/")[0]
        counts = dict(OFFSCREEN_COUNTS if rig == "ras-offscreen" else FOREGROUND_COUNTS) if counts is None else counts
        mask = self.region((250, 470), (460, 600))
        roi = self.region(roi_rows, (462, 598))
        report = {"transparency": {"raster_transport_instances": routed}}
        if particles is not None:
            report["particles"] = particles
        folder = self.write(out, key, self.base, report=report, snapshot=True)
        if not skip_opaque:
            self.write(out, spec["needs"][0], self.base)
        self.seam(mask, roi, self.base * np.float32(reference_scale), control_scale, counts)
        return out, key, spec, folder

    # --- ras1-exit ---
    def test_d_the_foreground_model_passes_and_its_controls_fail_the_gate(self):
        _, key, spec, folder = self.model_fixture()
        result = self.kind(self.mod.ras1_exit, key, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertAlmostEqual(result["mean"], 0.002 / 1.002, delta=1e-5)
        self.assertEqual(result["backdrop_misses"], 0)
        self.assertEqual(result["raster_transport_instances"], 1)
        self.assertEqual(result["routing"], "ok")
        for field, value in FOREGROUND_COUNTS.items():
            self.assertEqual(result[field], value, field)
        self.assertEqual(set(result["controls"]), {"lod-zero", "no-foreground-test"})
        for control in result["controls"].values():
            self.assertTrue(control["fails_gate"], control)
        self.assertEqual(self.calls, [(None, "reference"), ("lod-zero", "control-lod-zero"), ("no-foreground-test", "control-no-foreground-test")])
        self.assertNotIn("evidence", result)  # only the emitter key carries evidence
        self.assertNotIn("void_precondition", result)
        self.assertTrue((folder / "evaluation.json").is_file())
        self.assertIn(MODEL, self.printed)

    def test_d_the_offscreen_model_passes_with_edge_clamp(self):
        _, key, spec, folder = self.model_fixture(key=OFFSCREEN_MODEL)
        result = self.kind(self.mod.ras1_exit, key, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["routing"], "ok")
        self.assertEqual(result["offscreen_pixels"], 6000)
        self.assertEqual(result["fade_band_pixels"], 2500)
        self.assertEqual(set(result["controls"]), {"edge-clamp"})
        self.assertTrue(result["controls"]["edge-clamp"]["fails_gate"])
        self.assertEqual(self.calls, [(None, "reference"), ("edge-clamp", "control-edge-clamp")])

    def test_d_a_foreground_count_of_1499_is_a_void_precondition(self):
        counts = dict(FOREGROUND_COUNTS, foreground_pixels=1499)
        _, key, spec, folder = self.model_fixture(counts=counts)
        result = self.kind(self.mod.ras1_exit, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("precondition", result["reason"])
        self.assertIn("the rig must be widened, never the threshold", result["reason"])
        self.assertIn("1499", result["void_precondition"])
        _, key, spec, folder = self.model_fixture(counts=dict(FOREGROUND_COUNTS, foreground_pixels=1500))  # control: 1500 meets the minimum
        self.assertTrue(self.kind(self.mod.ras1_exit, key, spec, folder)["pass"])

    def test_d_the_silhouette_bound_is_strict(self):
        for silhouette, expected in ((200, False), (199, True)):  # 1 % of 20000 is exactly 200: `<` is strict
            _, key, spec, folder = self.model_fixture(counts=dict(FOREGROUND_COUNTS, foreground_silhouette_pixels=silhouette))
            result = self.kind(self.mod.ras1_exit, key, spec, folder)
            self.assertEqual(result["pass"], expected, (silhouette, result))
            if not expected:
                self.assertIn("precondition", result["reason"])

    def test_d_the_offscreen_preconditions(self):
        for field, value in (("offscreen_pixels", 4999), ("fade_band_pixels", 1999)):
            _, key, spec, folder = self.model_fixture(key=OFFSCREEN_MODEL, counts=dict(OFFSCREEN_COUNTS, **{field: value}))
            result = self.kind(self.mod.ras1_exit, key, spec, folder)
            self.assertFalse(result["pass"], field)
            self.assertIn("precondition", result["reason"], field)
        for field, value in (("offscreen_pixels", 5000), ("fade_band_pixels", 2000)):  # control: the minima themselves are met
            _, key, spec, folder = self.model_fixture(key=OFFSCREEN_MODEL, counts=dict(OFFSCREEN_COUNTS, **{field: value}))
            self.assertTrue(self.kind(self.mod.ras1_exit, key, spec, folder)["pass"], field)

    def test_d_routed_two_fails_naming_both_numbers(self):
        _, key, spec, folder = self.model_fixture(routed=2)
        result = self.kind(self.mod.ras1_exit, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertEqual(result["routing"], "mismatch")
        self.assertIn("raster_transport_instances 2, expected 1", result["reason"])

    def test_d_a_reference_out_of_the_gate_and_a_void_roi_fail(self):
        _, key, spec, folder = self.model_fixture(reference_scale=1.05)
        result = self.kind(self.mod.ras1_exit, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("RAS-1", result["reason"])
        _, key, spec, folder = self.model_fixture(roi_rows=(250, 400))  # 150 x 136 of 220 x 140 = 0.66
        result = self.kind(self.mod.ras1_exit, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("void", result["reason"])

    def test_d_a_control_equal_to_the_candidate_blocks_the_run(self):
        _, key, spec, folder = self.model_fixture(control_scale=1.0)
        result = self.kind(self.mod.ras1_exit, key, spec, folder)
        self.assertFalse(result["controls"]["lod-zero"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "red"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_d_a_missing_opaque_capture_names_the_key_to_select(self):
        _, key, spec, folder = self.model_fixture(skip_opaque=True)
        result = self.kind(self.mod.ras1_exit, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-foreground@opaque", result["reason"])
        self.assertEqual(self.calls, [])

    def test_d_a_rig_outside_the_exit_rigs_is_an_invalid_run(self):
        _, key, spec, folder = self.model_fixture(scene="route-glass")
        with self.assertRaises(RuntimeError) as caught:
            self.kind(self.mod.ras1_exit, key, spec, folder)
        self.assertIn("ras1-exit: invalid run", str(caught.exception))
        self.assertIn("KeyError", str(caught.exception))

    # --- the emitter evidence (RB11) ---
    def test_d_the_emitter_key_publishes_its_particle_evidence(self):
        _, key, spec, folder = self.model_fixture(key=EMITTER, particles={"drawn_last": 3})
        result = self.kind(self.mod.ras1_exit, key, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["evidence"], {"particles_drawn_last": 3, "ok": True})
        self.assertEqual(set(result["controls"]), {"no-foreground-test"})
        self.assertTrue(result["controls"]["no-foreground-test"]["fails_gate"])
        _, key, spec, folder = self.model_fixture(key=MODEL, particles={"drawn_last": 3})  # control: key 2 has no evidence field
        self.assertNotIn("evidence", self.kind(self.mod.ras1_exit, key, spec, folder))

    def test_d_the_soft_emitter_scene_is_judged_for_its_particle_draw_too(self):
        # F16 closure round (27c case iv): `ras-foreground/emitter=soft` takes the same evidence as `ras-foreground/emitter=1`
        for particles, ok in (({"drawn_last": 3}, True), ({"drawn_last": 0}, False), (None, False)):
            _, key, spec, folder = self.model_fixture(key=EMITTER, scene="ras-foreground/emitter=soft", particles=particles)
            result = self.kind(self.mod.ras1_exit, key, spec, folder)
            self.assertEqual(result["evidence"]["ok"], ok, particles)
            self.assertEqual(result["pass"], ok, particles)
        # control: a scene without an emitter field carries no evidence
        _, key, spec, folder = self.model_fixture(key=MODEL, scene="ras-foreground", particles={"drawn_last": 3})
        self.assertNotIn("evidence", self.kind(self.mod.ras1_exit, key, spec, folder))

    def test_d_the_emitter_key_fails_without_a_particle_draw(self):
        for particles in ({"drawn_last": 0}, None):  # a zero count, and no `particles` object at all
            _, key, spec, folder = self.model_fixture(key=EMITTER, particles=particles)
            result = self.kind(self.mod.ras1_exit, key, spec, folder)
            self.assertFalse(result["pass"], particles)
            self.assertEqual(result["evidence"], {"particles_drawn_last": 0, "ok": False})
            self.assertIn("particle draw evidence", result["reason"])

    # --- brief 26's F4 (ii): the overflow column ---
    def scalar_module(self):
        folder = self.tmp / "scalar"
        folder.mkdir(exist_ok=True)
        shutil.copy(KEYS_DIR / "27b.py", folder / "27b.py")
        (folder / "26.py").write_text('OVERFLOW_MODEL = "scalar"\n')
        return load_module("27b", folder, "_scalar")

    def test_d_under_the_scalar_overflow_model_the_column_is_not_applicable(self):
        scalar = self.scalar_module()
        for key, function in ((MODEL, scalar.ras1_exit), (FALLBACK, scalar.ras5_fallback)):
            _, name, spec, folder = self.model_fixture(key=key, scene="ras-offscreen" if key == FALLBACK else None)
            result = self.kind(function, name, spec, folder, context={"variant": "overflow"})
            self.assertTrue(result["pass"], result)
            self.assertTrue(result["report_only"])
            self.assertIn("F4 (ii)", result["not_applicable"])
            self.assertEqual(result["controls"], {})
            self.assertEqual(self.calls, [], key)  # no model run
            _, name, spec, folder = self.model_fixture(key=key, scene="ras-offscreen" if key == FALLBACK else None)
            result = self.kind(function, name, spec, folder)  # control: the plain run of the same module judges the model
            self.assertNotIn("not_applicable", result)
            self.assertNotEqual(self.calls, [], key)
            self.calls.clear()

    def test_d_under_the_pyramid_overflow_model_the_column_is_judged(self):
        _, key, spec, folder = self.model_fixture()
        result = self.kind(self.mod.ras1_exit, key, spec, folder, context={"variant": "overflow"})
        self.assertNotIn("not_applicable", result)
        self.assertTrue(result["pass"], result)
        self.assertEqual(self.calls[0], (None, "reference"))

    # --- ras5-fallback ---
    def class_fixture(self, key=FALLBACK, routed=1, control_scale=2.0, counts=None, class4_columns=(530, 598), candidate_edit=None):
        """The off-screen class on columns `class4_columns` of the ROI (rows 252-468); the reference image is the base image."""
        out = self.fresh()
        spec = dict(self.registry.keys[key])
        counts = dict(OFFSCREEN_COUNTS if counts is None else counts)
        mask = self.region((250, 470), (460, 600))
        roi = self.region((252, 468), (462, 598))
        classes = np.where(mask, 2.0, 0.0)
        class4 = self.region((252, 468), class4_columns)
        classes[class4] = 4.0
        candidate = self.base.copy()
        candidate[roi & ~class4] = np.float32(1.2)  # 50 % off outside the class
        if candidate_edit:
            candidate_edit(candidate, roi & class4)
        report = {"transparency": {"raster_transport_instances": routed}}
        folder = self.write(out, key, candidate, report=report, snapshot=True)
        self.write(out, spec["needs"][0], self.base)
        self.seam(mask, roi, self.base, control_scale, counts, classes)
        return out, key, spec, folder

    def test_d_the_fallback_passes_and_only_class_four_counts(self):
        _, key, spec, folder = self.class_fixture()
        result = self.kind(self.mod.ras5_fallback, key, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["offscreen_roi_pixels"], 216 * 68)
        self.assertEqual(result["mean"], 0.0)
        self.assertEqual(result["p99"], 0.0)
        self.assertEqual(result["max"], 0.0)
        self.assertEqual(result["routing"], "ok")
        self.assertEqual(result["raster_transport_instances"], 1)
        for field in ("foreground_pixels", "offscreen_pixels", "fade_band_pixels", "foreground_silhouette_pixels"):
            self.assertEqual(result[field], OFFSCREEN_COUNTS[field], field)
        self.assertEqual(set(result["controls"]), {"edge-clamp"})
        self.assertTrue(result["controls"]["edge-clamp"]["fails_gate"])  # the clamped image is twice the reference on class 4: e = 0.5
        self.assertAlmostEqual(result["controls"]["edge-clamp"]["p99"], 0.5, delta=1e-6)
        self.assertEqual(self.calls, [(None, "reference"), ("edge-clamp", "control-edge-clamp")])
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_d_one_class_four_pixel_in_fifty_off_by_ten_percent_fails(self):
        def edit(candidate, class4):
            picks = np.flatnonzero(class4)[::50]
            candidate.reshape(-1, 3)[picks] *= np.float32(1.1)

        _, key, spec, folder = self.class_fixture(candidate_edit=edit)
        result = self.kind(self.mod.ras5_fallback, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertGreater(result["p99"], 0.02)
        self.assertIn("RAS-5", result["reason"])

    def test_d_the_fallback_needs_its_preconditions_routing_and_pixels(self):
        _, key, spec, folder = self.class_fixture(counts=dict(OFFSCREEN_COUNTS, offscreen_pixels=4999))
        result = self.kind(self.mod.ras5_fallback, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("precondition", result["reason"])
        _, key, spec, folder = self.class_fixture(routed=2)
        result = self.kind(self.mod.ras5_fallback, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("raster_transport_instances 2, expected 1", result["reason"])
        _, key, spec, folder = self.class_fixture(class4_columns=(0, 0))  # no class-4 pixel inside the ROI
        result = self.kind(self.mod.ras5_fallback, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertEqual(result["offscreen_roi_pixels"], 0)

    def test_d_a_fallback_control_equal_to_the_candidate_blocks_the_run(self):
        _, key, spec, folder = self.class_fixture(control_scale=1.0)
        result = self.kind(self.mod.ras5_fallback, key, spec, folder)
        self.assertFalse(result["controls"]["edge-clamp"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "red"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))


# --- (e) the depth kind ----------------------------------------------------------------------------------------------------------------
class Depth(Env):
    NEAR = 0.05
    Z = 7.0  # the synthetic view depth of every pixel

    def setUp(self):
        super().setUp()
        self.mod = load_module("27b")
        self.names = ("main", "scene_from_snapshot", "MitsubaCaster", "analyse")
        self.originals = {name: getattr(raster, name) for name in self.names}
        self.addCleanup(self.restore)
        self.depth_args = []
        self.full = 1e-3
        self.zmap = np.full(SH * SW, self.Z)

    def restore(self):
        for name, value in self.originals.items():
            setattr(raster, name, value)

    def install(self, roi):
        """The reference tool's seams: `main` writes roi.pfm and a report.json with the full-image maximum and records its --depth argument;
        `scene_from_snapshot`, `MitsubaCaster` and `analyse` hand the kind the view depth of the nearest opaque hit (`zmap`)."""
        test = self

        def fake_main(argv):
            out = pathlib.Path(argv[argv.index("--out") + 1])
            test.depth_args.append(pathlib.Path(argv[argv.index("--depth") + 1]))
            out.mkdir(parents=True, exist_ok=True)
            plane = roi.astype(np.float32)
            reftests.write_pfm_bytes(out / "roi.pfm", np.stack([plane, plane, plane], axis=-1))
            (out / "report.json").write_text(json.dumps({"depth_cross_check_max_relative": test.full}))
            return 0

        raster.main = fake_main
        raster.scene_from_snapshot = lambda root, data: types.SimpleNamespace(camera=types.SimpleNamespace(near=test.NEAR))
        raster.MitsubaCaster = lambda root, data, threads=4: object()
        raster.analyse = lambda scene, caster: types.SimpleNamespace(zmap=test.zmap)

    def depth_image(self, deltas):
        """The raw reverse-Z depth near / (Z (1 + delta)) per pixel (PFM plane, three equal channels); `deltas` is (SH, SW)."""
        plane = (self.NEAR / (self.Z * (1.0 + np.asarray(deltas, dtype=np.float64)))).astype(np.float32)
        return np.stack([plane, plane, plane], axis=-1)

    def fixture(self, deltas, roi_rows=(1, 5)):
        out = self.fresh()
        roi = np.zeros((SH, SW), dtype=bool)
        roi[roi_rows[0]:roi_rows[1], 1:7] = True
        self.install(roi)
        spec = dict(self.registry.keys[DEPTH])
        folder = f16_check.key_dir(out, DEPTH)
        (folder / "snapshot").mkdir(parents=True)
        (folder / "snapshot" / "scene.json").write_text("{}")
        reftests.write_pfm_bytes(folder / "engine.pfm", self.depth_image(deltas))
        (folder / "report.json").write_text(json.dumps({"transparency": {"raster_transport_instances": 1}}))
        need = f16_check.key_dir(out, spec["needs"][0])
        need.mkdir(parents=True)
        reftests.write_pfm_bytes(need / "engine.pfm", np.full((SH, SW, 3), 0.8, dtype=np.float32))
        return spec, folder, roi

    def run_kind(self, spec, folder):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            result = self.mod.ras_depth(None, DEPTH, spec, folder)
        self.assertNotIn("FAIL", stdout.getvalue())
        self.assertNotIn("ERROR", stdout.getvalue())
        return result

    def test_e_roi_depths_within_five_millionths_pass_whatever_lies_outside_the_roi(self):
        deltas = np.full((SH, SW), 5e-6)
        deltas[0, 0] = 1e-3  # a pixel OUTSIDE the ROI: the full-image maximum is published, never judged
        spec, folder, _ = self.fixture(deltas)
        result = self.run_kind(spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertAlmostEqual(result["rel_roi"], 5e-6, delta=5e-7)
        self.assertEqual(result["rel_full"], 1e-3)
        self.assertEqual(set(result["controls"]), {"depth-scaled"})
        self.assertTrue(result["controls"]["depth-scaled"]["fails_gate"])
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_e_one_roi_pixel_off_by_two_hundredths_of_a_percent_fails(self):
        deltas = np.full((SH, SW), 5e-6)
        deltas[2, 3] = 2e-5
        spec, folder, _ = self.fixture(deltas)
        result = self.run_kind(spec, folder)
        self.assertFalse(result["pass"])
        self.assertAlmostEqual(result["rel_roi"], 2e-5, delta=2e-6)
        self.assertIn("rel_roi", result["reason"])

    def test_e_the_control_reads_the_scaled_depth_file(self):
        spec, folder, _ = self.fixture(np.full((SH, SW), 5e-6))
        result = self.run_kind(spec, folder)
        self.assertEqual(self.depth_args, [folder / "engine.pfm", folder / "control-depth-scaled" / "depth.pfm"])
        scaled = fref.read_pfm(folder / "control-depth-scaled" / "depth.pfm")[..., 0]
        own = fref.read_pfm(folder / "engine.pfm")[..., 0]
        self.assertTrue(np.allclose(scaled, own * np.float32(1.0001), rtol=1e-6, atol=0.0))
        control = result["controls"]["depth-scaled"]
        self.assertTrue(control["fails_gate"])
        self.assertGreater(result["rel_roi_control"], 0.9e-4)  # relative error 1e-4 on every pixel
        self.assertLess(result["rel_roi_control"], 1.1e-4)

    def test_e_an_empty_roi_is_an_invalid_run(self):
        spec, folder, _ = self.fixture(np.full((SH, SW), 5e-6), roi_rows=(1, 1))
        with self.assertRaises(RuntimeError) as caught:
            self.run_kind(spec, folder)
        self.assertIn("ras-depth: invalid run", str(caught.exception))

    def test_e_a_missing_need_names_the_key_to_select(self):
        spec, folder, _ = self.fixture(np.full((SH, SW), 5e-6))
        (f16_check.key_dir(folder.parent, spec["needs"][0]) / "engine.pfm").unlink()
        result = self.run_kind(spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-foreground@opaque", result["reason"])
        self.assertEqual(self.depth_args, [])


# --- (f) the atmosphere report ---------------------------------------------------------------------------------------------------------
class Atmosphere(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module("27b")

    def fixture(self, own, with_reference=True):
        out = self.fresh()
        spec = dict(self.registry.keys[ATMOSPHERE])
        folder = f16_check.key_dir(out, ATMOSPHERE)
        (folder / "snapshot").mkdir(parents=True)
        reftests.write_pfm_bytes(folder / "engine.pfm", own)
        (folder / "report.json").write_text(json.dumps({"transparency": {"raster_transport_instances": 1}}))
        need = f16_check.key_dir(out, spec["needs"][0])
        need.mkdir(parents=True)
        reftests.write_pfm_bytes(need / "engine.pfm", np.full((SH, SW, 3), 0.8, dtype=np.float32))
        if with_reference:
            (need / "reference").mkdir()
            classes = np.zeros((SH, SW), dtype=np.float32)
            classes[1:3, 1:3] = 2.0
            classes[1:3, 4:6] = 3.0
            classes[3:5, 1:7] = 4.0
            roi = (classes > 0).astype(np.float32)
            for name, plane in (("classes", classes), ("roi", roi)):
                reftests.write_pfm_bytes(need / "reference" / f"{name}.pfm", np.stack([plane, plane, plane], axis=-1))
        return spec, folder

    def run_kind(self, spec, folder):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            result = self.mod.ras_atmosphere_report(None, ATMOSPHERE, spec, folder)
        self.assertNotIn("FAIL", stdout.getvalue())
        self.assertNotIn("ERROR", stdout.getvalue())
        return result

    def test_f_a_finite_capture_passes_and_publishes_the_class_means(self):
        spec, folder = self.fixture(np.full((SH, SW, 3), 0.88, dtype=np.float32))
        result = self.run_kind(spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["report_only"])
        self.assertTrue(result["finite"])
        self.assertTrue(result["non_negative"])
        for name, pixels in (("2", 4), ("3", 4), ("4", 12)):
            entry = result["classes"][name]
            self.assertEqual(entry["pixels"], pixels, name)
            self.assertAlmostEqual(entry["atmosphere_mean_luminance"], 0.88, delta=1e-5)  # Rec. 709 weights sum to 1
            self.assertAlmostEqual(entry["plain_mean_luminance"], 0.8, delta=1e-5)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_f_a_nan_fails(self):
        own = np.full((SH, SW, 3), 0.88, dtype=np.float32)
        own[2, 2, 1] = np.nan
        spec, folder = self.fixture(own)
        result = self.run_kind(spec, folder)
        self.assertFalse(result["pass"])
        self.assertFalse(result["finite"])
        self.assertEqual(result["nonfinite_pixels"], 1)
        self.assertIn("finite", result["reason"])

    def test_f_a_negative_value_fails(self):
        own = np.full((SH, SW, 3), 0.88, dtype=np.float32)
        own[4, 3, 0] = -0.5
        spec, folder = self.fixture(own)
        result = self.run_kind(spec, folder)
        self.assertFalse(result["pass"])
        self.assertFalse(result["non_negative"])
        self.assertTrue(result["finite"])

    def test_f_without_the_models_reference_only_the_finiteness_checks_run(self):
        spec, folder = self.fixture(np.full((SH, SW, 3), 0.88, dtype=np.float32), with_reference=False)
        result = self.run_kind(spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["classes"], "not available")
        spec, folder = self.fixture(np.full((SH, SW, 3), np.inf, dtype=np.float32), with_reference=False)  # control: finiteness still judges
        self.assertFalse(self.run_kind(spec, folder)["pass"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
