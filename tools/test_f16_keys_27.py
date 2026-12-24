#!/usr/bin/env python3
"""F16 ticket 27 (brief 27a1): tests of tools/f16_keys/27.py (the raster-volume keys and their four kinds `ras1-volume`,
`ras-double-sided`, `ras3-absorption` and `ras-fog-report`).  No GPU process: the registry, the plan mode and synthetic captures in
temporary folders, the reference seam (`f16_raster_compare.raster_reference`) replaced.

Every expected value below is typed from the brief or the ticket (the key names and their states, the capture-line options, the pixel
counts of the absorption rig at 1280 x 720, the thresholds mean 0.5 % / p99 2 % and mean-per-pane 1 %, the ticket's attenuation colours
and distances, the material and instance flags), never produced by the code under test.

Run offline (also `ctest -R f16_keys_27_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_27.py [Class ...]
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import math
import pathlib
import re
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
# The thirteen keys of the brief's B2, in its order.
SUPPORT = ["ras-volume-slab@opaque", "ras-volume-slab@rt-opaque", "ras-volume-slab/mirror=1@opaque", "ras-absorption/clear=1",
           "ras-budget-pane/thickness=0.05@load-raster"]
ACTIVE = ["ras-volume-slab@model", "ras-volume-slab@rt", "ras-volume-slab@mirrored", "ras-volume-slab/double-sided=1", "ras-volume-slab@async",
          "ras-volume-slab@transients", "ras-volume-slab@fog", "ras-absorption"]
ALL13 = SUPPORT + ACTIVE
# The grazing-angle glass case (report-only): `ras-thin-smooth/grazing=1`, its opaque support capture and its report key.
GRAZING_SUPPORT = "ras-thin-smooth/grazing=1@opaque"
GRAZING_REPORT = "ras-thin-smooth/grazing=1@report"
GRAZING_YAW = 70.6  # degrees, TransparencyValidation::RasterGrazingYawDegrees (src/testbench/transparency_validation.h): about 80 degrees of incidence
PANE_CENTRES = ((-0.65, 1.65), (0.65, 1.65), (-0.65, 0.35), (0.65, 0.35))  # ras-p0 ... ras-p3 at z = 0, camera (0, 1, 4) looking along -Z
PIPELINES_OK = "PIPELINES total 12 compiled 12 fallbacks 0 (draws 0)\n"
R11 = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
RT = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]
# The ticket's ras-absorption attenuation: colour per row (lower, upper), distance per column, path 0.1 m (exponents 2, 1, 1/3).
COLOURS = ((0.5, 0.75, 1.0), (1.0, 0.65, 0.4))
DISTANCES = (0.05, 0.1, 0.3)
PATH = 0.1
MIRRORED = 8       # INSTANCE_FLAG_MIRRORED, src/renderer/gpu_types.h:50
VOLUME_BITS = 96   # MATERIAL_FEATURE_TRANSMISSION 32 | VOLUME 64 (feature_bits of scene.json materials)
DOUBLE_SIDED = 1   # MATERIAL_FLAG_DOUBLE_SIDED
FEATURE_SHIFT = 8  # MATERIAL_FEATURE_SHIFT


def load_module(stem):
    spec = importlib.util.spec_from_file_location(f"f16_keys_{stem}_under_test", KEYS_DIR / f"{stem}.py")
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
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-27-")).resolve()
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
        self.assertEqual(len(ALL13), 13)
        self.assertEqual(len(set(ALL13)), 13)
        for name in SUPPORT:
            self.assertEqual(f16_check.key_state(self.registry, name), "support", name)
        for name in ACTIVE:
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
        for name in ALL13:
            self.assertEqual(self.registry.keys[name]["owner"], "27", name)
            self.assertEqual(self.registry.keys[name]["module"], "27", name)
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
        for name in ("pending:RAS-1:27", "pending:RAS-3:27"):
            self.assertEqual(f16_check.key_state(self.registry, name), "retired", name)
            self.assertIn(name, self.registry.retired)
        table = f16_check.gate_table(self.registry)
        self.assertIn("ras-absorption", table["RAS-3"]["keys"])
        self.assertNotIn("pending:RAS-3:27", table["RAS-3"]["keys"])
        for name in ("ras-volume-slab@model", "ras-volume-slab@rt"):
            self.assertIn(name, table["RAS-1"]["keys"], name)
        self.assertNotIn("pending:RAS-1:27", table["RAS-1"]["keys"])
        self.assertEqual(self.registry.keys["ras-volume-slab@model"]["controls"], ["lod-zero", "no-offset"])
        self.assertEqual(self.registry.keys["ras-absorption"]["controls"], ["attenuation-distance-doubled"])

    def test_a_kinds_needs_and_the_oracle_directory(self):
        for kind in ("ras1-volume", "ras-double-sided", "ras3-absorption", "ras-fog-report"):
            self.assertIn(kind, self.registry.kinds)
            self.assertEqual(self.registry.kinds[kind].__module__, "f16_keys_27", kind)
        for name in ("ras-volume-slab@async", "ras-volume-slab@transients"):
            self.assertEqual(self.registry.keys[name]["kind"], "ras-identity", name)
        self.assertIn("ras-identity", self.registry.kinds)  # 26a1's kind, registered once, evaluates these keys
        self.assertEqual(self.registry.kinds["ras-identity"].__module__, "f16_keys_26")
        mirrored = self.registry.keys["ras-volume-slab@mirrored"]
        self.assertEqual(mirrored["kind"], "ras1-volume")
        self.assertEqual(mirrored["needs"], ["ras-volume-slab/mirror=1@opaque", "ras-volume-slab@model"])
        self.assertEqual(mirrored["scene"], "ras-volume-slab/mirror=1")
        self.assertEqual(mirrored["threshold"], "ras1")
        fog = self.registry.keys["ras-volume-slab@fog"]
        self.assertEqual(fog["folder_extra"], ["--volume-oracle", "oracle"])
        self.assertNotIn("--volume-oracle", fog["extra"])
        self.assertFalse(fog["gated"])
        for name in ALL13:
            if name != "ras-volume-slab@fog":
                self.assertNotIn("folder_extra", self.registry.keys[name], name)
        self.assertEqual(self.registry.keys["ras-volume-slab/double-sided=1"]["kind"], "ras-double-sided")
        self.assertEqual(self.registry.keys["ras-absorption"]["kind"], "ras3-absorption")
        self.assertEqual(self.registry.keys["ras-absorption"]["needs"], ["ras-absorption/clear=1"])


# --- (b) plan mode -------------------------------------------------------------------------------------------------------------------
class PlanMode(Env):
    def test_b_the_capture_lines_and_states(self):
        code, lines, document, out = self.plan(*ALL13)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# ras-volume-slab@model: active (ticket 27, gate RAS-1)", lines)
        plan = document["plan"]
        texts = {name: " ".join(plan[name]["capture"]) + " " for name in ALL13}
        model = texts["ras-volume-slab@model"]
        for part in (" --material-scenario ras-volume-slab ", " --transmission raster ", " --lighting-denoise custom ",
                     " --capture-linear-signal hdr "):
            self.assertIn(part, model, part)
        for name in ALL13:
            self.assertEqual(plan[name]["capture"].count("--lighting-denoise"), 1, name)
        for name in ("ras-volume-slab@opaque", "ras-volume-slab@rt-opaque", "ras-volume-slab/mirror=1@opaque"):
            self.assertIn(" --capture-linear-signal opaque ", texts[name], name)
            self.assertNotIn(" --capture-linear-signal hdr ", texts[name], name)
        for name in ("ras-volume-slab@rt", "ras-volume-slab@rt-opaque"):
            for part in (" --rt on ", " --shadows rt ", " --lighting restir ", " --reflections rt "):
                self.assertIn(part, texts[name], (name, part))
            self.assertNotIn(" --rt off ", texts[name], name)
        self.assertIn(" --rt off ", model)  # control: the model run keeps the common arguments
        self.assertIn(" --debug-async-compute ", texts["ras-volume-slab@async"])
        self.assertIn(" --debug-graph-transients ", texts["ras-volume-slab@transients"])
        fog = texts["ras-volume-slab@fog"]
        self.assertIn(" --fog-homogeneous ", fog)
        self.assertIn(f" --debug-lighting 1 --volume-oracle {out}/ras-volume-slab@fog/oracle --capture-linear ", fog)
        self.assertEqual(fog.count(" --volume-oracle "), 1)
        for name in ALL13:
            if name != "ras-volume-slab@fog":
                self.assertNotIn("--volume-oracle", texts[name], name)
        for name in ("ras-volume-slab/mirror=1@opaque", "ras-volume-slab@mirrored"):
            self.assertIn(" --material-scenario ras-volume-slab/mirror=1 ", texts[name], name)
        self.assertIn(" --material-scenario ras-volume-slab/double-sided=1 ", texts["ras-volume-slab/double-sided=1"])
        self.assertIn(" --material-scenario ras-absorption ", texts["ras-absorption"])
        self.assertIn(" --material-scenario ras-absorption/clear=1 ", texts["ras-absorption/clear=1"])
        budget = texts["ras-budget-pane/thickness=0.05@load-raster"]
        self.assertIn(" --resolution 1920x1080 ", budget)
        self.assertIn(" --material-scenario ras-budget-pane/thickness=0.05 ", budget)
        for name in ALL13:
            if name != "ras-budget-pane/thickness=0.05@load-raster":
                self.assertIn(" --resolution 1280x720 ", texts[name], name)

    def test_b_the_overflow_run_suffixes_the_need(self):
        code, _, document, _ = self.plan("ras-volume-slab@model", variant="overflow")
        self.assertEqual(code, 0, self.stderr)
        plan = document["plan"]
        self.assertEqual(list(plan), ["ras-volume-slab@model", "ras-volume-slab@opaque"])
        for name in plan:
            text = " ".join(plan[name]["capture"]) + " "
            self.assertIn(f"/{name}@overflow/engine.pfm ", text, name)
            self.assertTrue(text.endswith(" --debug-meshlets 1 --debug-meshlets-corrupt count "), name)
        code, _, plain, _ = self.plan("ras-volume-slab@model")  # control: without the variant there is no suffix and no forcing
        self.assertEqual(code, 0, self.stderr)
        text = " ".join(plain["plan"]["ras-volume-slab@opaque"]["capture"])
        self.assertNotIn("@overflow", text)
        self.assertNotIn("--debug-meshlets-corrupt", text)


# --- (c) the module text -------------------------------------------------------------------------------------------------------------
class ModuleText(unittest.TestCase):
    def test_c_key_lines_imports_and_constants(self):
        path = KEYS_DIR / "27.py"
        text = path.read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 15)  # the thirteen keys of the brief's B2 and the two keys of the grazing-angle glass case (`ras-thin-smooth/grazing=1`)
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
        for name in ("R11_EXTRA", "VARIANT_EXTRA", "FOG_EXTRA", "MIRROR_FIELD"):
            self.assertEqual(literal(path, name), literal(KEYS_DIR / "25b.py", name), name)
        self.assertEqual(literal(path, "R11_EXTRA"), R11)
        self.assertEqual(literal(path, "RT_EXTRA"), RT)
        self.assertEqual(literal(path, "INSTANCE_FLAG_MIRRORED"), MIRRORED)
        self.assertEqual(literal(path, "VOLUME_RIGS"), {"ras-volume-slab": 2, "ras-absorption": 6})
        self.assertEqual(literal(path, "ABSORPTION_PANES"), ((-0.8, 0.6), (0.0, 0.6), (0.8, 0.6), (-0.8, 1.4), (0.0, 1.4), (0.8, 1.4)))
        self.assertEqual(literal(path, "ABSORPTION_HALF"), 0.3)
        self.assertEqual(literal(path, "ABSORPTION_FRONT_Z"), 0.05)
        self.assertEqual(literal(path, "ABSORPTION_COLOURS"), COLOURS)
        self.assertEqual(literal(path, "ABSORPTION_DISTANCES"), DISTANCES)
        self.assertEqual(literal(path, "ABSORPTION_PATH"), PATH)
        self.assertEqual(literal(path, "GRAZING_RIG"), "ras-thin-smooth")
        self.assertEqual(literal(path, "GRAZING_ROUTED"), 4)
        self.assertEqual(literal(path, "UNIT_QUAD_HALF"), 0.5)
        self.assertEqual(literal(path, "MATERIAL_FEATURE_TRANSMISSION"), 32)
        module = load_module("27")
        self.assertEqual([name for name in dir(module) if "ORACLE" in name.upper()], [])  # the directory is key 10's folder_extra
        self.assertEqual(module.RT_EXTRA, literal(KEYS_DIR / "26.py", "RT_EXTRA"))


# --- (d) geometry --------------------------------------------------------------------------------------------------------------------
class Geometry(unittest.TestCase):
    def setUp(self):
        self.mod = load_module("27")

    def test_d_the_absorption_front_faces_at_1280_x_720(self):
        pm = self.mod.absorption_map(np, compare, W, H)
        self.assertEqual(pm.shape, (H, W))
        self.assertEqual([int((pm == k).sum()) for k in range(6)], [9025, 8930, 9025, 9025, 8930, 9025])
        rows, columns = np.where(pm == 0)
        self.assertEqual((int(columns.min()), int(columns.max())), (466, 560))
        self.assertEqual((int(rows.min()), int(rows.max())), (376, 470))
        rows, _ = np.where(pm == 3)
        self.assertEqual((int(rows.min()), int(rows.max())), (249, 343))
        roi = compare.erode_same(pm)
        self.assertEqual([int((roi & (pm == k)).sum()) for k in range(6)], [8281, 8190, 8281, 8281, 8190, 8281])
        self.assertAlmostEqual(int((roi & (pm == 0)).sum()) / int((pm == 0).sum()), 0.91756, delta=1e-5)
        self.assertEqual(compare.backdrop_misses(roi), 0)  # the emissive quad covers every ROI ray (10 x 8 m, ticket 27 RB10)

    def test_d_the_halves_split_at_the_centre_column(self):
        halves = self.mod.halves_map(np, W, H)
        self.assertEqual(halves.shape, (H, W))
        self.assertEqual(int(halves[0, 639]), 0)
        self.assertEqual(int(halves[0, 640]), 1)
        self.assertEqual(int(halves[H - 1, 0]), 0)
        self.assertEqual(int(halves[H - 1, W - 1]), 1)
        self.assertEqual(int(halves.sum()), (W // 2) * H)


# --- (e) the kinds over synthetic sibling folders ---------------------------------------------------------------------------------------
class Kinds(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module("27")
        self.original = compare.raster_reference
        self.addCleanup(self.restore)
        self.base = np.full((H, W, 3), 0.8, dtype=np.float32)
        self.calls = []
        self.opaque_folders = []
        self.printed = ""

    def restore(self):
        compare.raster_reference = self.original

    def kind(self, function, name, spec, folder):
        """The kind's result; its printed bookkeeping must not hold the words FAIL / ERROR."""
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            result = function(None, name, spec, folder)
        self.printed = stdout.getvalue()
        self.assertNotIn("FAIL", self.printed)
        self.assertNotIn("ERROR", self.printed)
        return result

    def write(self, out, key, image=None, routed=None, flags=None, materials=None, snapshot=False):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        if image is not None:
            reftests.write_pfm_bytes(folder / "engine.pfm", image)
        if routed is not None:
            (folder / "report.json").write_text(json.dumps({"transparency": {"raster_transport_instances": routed}}))
        scene = {}
        if flags is not None:
            scene["instances"] = [{"slot": i, "flags": f} for i, f in enumerate(flags)]
        if materials is not None:
            scene["materials"] = [{"flags": f, "feature_bits": (f >> FEATURE_SHIFT) & 511} for f in materials]
        if snapshot or scene:
            (folder / "snapshot").mkdir(exist_ok=True)
        if scene:
            (folder / "snapshot" / "scene.json").write_text(json.dumps(scene))
        return folder

    @staticmethod
    def region(rows, columns):
        mask = np.zeros((H, W), dtype=bool)
        mask[rows[0]:rows[1], columns[0]:columns[1]] = True
        return mask

    def seam(self, mask, roi, reference_image, control_scale=1.5):
        """A fake of raster_reference: the control renders `control_scale` times the reference image."""

        def fake(snapshot, opaque_path, out_dir, control=None):
            self.calls.append(control)
            self.opaque_folders.append(pathlib.Path(opaque_path).parent.name)
            scale = control_scale if control else 1.0
            return {"image": reference_image * np.float32(scale), "mask": mask, "roi": roi,
                    "report": {"dropped_pixels": 0, "unrefracted_pixels": 0}}

        compare.raster_reference = fake

    # The synthetic ROI of the brief's (e): inside columns 460-600, rows 250-470 (the view rays of its pixels meet the checker at z = -3).
    def model_fixture(self, key="ras-volume-slab@model", need="ras-volume-slab@opaque", routed=2, reference_scale=1.002, control_scale=1.5,
                      roi_rows=(252, 468), skip_opaque=False, scene=None):
        out = self.fresh()
        spec = dict(self.registry.keys[key])
        if scene:
            spec["scene"] = scene
        mask = self.region((250, 470), (460, 600))
        roi = self.region(roi_rows, (462, 598))
        folder = self.write(out, key, self.base, routed=routed, snapshot=True)
        if not skip_opaque:
            self.write(out, need, self.base)
        self.seam(mask, roi, self.base * np.float32(reference_scale), control_scale)
        return out, key, spec, folder

    def test_e_the_model_passes_and_its_controls_fail_the_gate(self):
        _, key, spec, folder = self.model_fixture()
        result = self.kind(self.mod.ras1_volume, key, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertAlmostEqual(result["mean"], 0.002 / 1.002, delta=1e-5)
        self.assertEqual(result["backdrop_misses"], 0)
        self.assertEqual(result["raster_transport_instances"], 2)
        self.assertEqual(result["routing"], "ok")
        self.assertEqual(len(result["per_slab"]), 2)
        self.assertGreater(result["per_slab"][0]["pixels"], 0)
        self.assertEqual(result["per_slab"][1]["pixels"], 0)  # the synthetic ROI lies in columns 460-600: the left half
        self.assertEqual(set(result["controls"]), {"lod-zero", "no-offset"})
        for control in result["controls"].values():
            self.assertTrue(control["fails_gate"], control)
        self.assertEqual(self.calls, [None, "lod-zero", "no-offset"])
        self.assertEqual(self.opaque_folders, ["ras-volume-slab@opaque"] * 3)
        self.assertNotIn("identity", result)  # only @mirrored reports an identity
        self.assertNotIn("evidence", result)
        self.assertTrue((folder / "evaluation.json").is_file())
        self.assertIn("ras-volume-slab@model", self.printed)

    def test_e_routed_one_fails_naming_both_numbers(self):
        _, key, spec, folder = self.model_fixture(routed=1)
        result = self.kind(self.mod.ras1_volume, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertEqual(result["routing"], "mismatch")
        self.assertIn("raster_transport_instances 1, expected 2", result["reason"])

    def test_e_a_reference_out_of_the_gate_fails(self):
        _, key, spec, folder = self.model_fixture(reference_scale=1.05)
        result = self.kind(self.mod.ras1_volume, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("RAS-1", result["reason"])

    def test_e_a_roi_of_less_than_ninety_percent_is_void(self):
        _, key, spec, folder = self.model_fixture(roi_rows=(250, 400))  # 150 x 136 of 220 x 140 = 0.66
        result = self.kind(self.mod.ras1_volume, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("void", result["reason"])

    def test_e_a_control_equal_to_the_candidate_blocks_the_run(self):
        _, key, spec, folder = self.model_fixture(control_scale=1.0)
        result = self.kind(self.mod.ras1_volume, key, spec, folder)
        self.assertFalse(result["controls"]["lod-zero"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "red"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_e_a_missing_opaque_capture_names_the_key_to_select(self):
        _, key, spec, folder = self.model_fixture(skip_opaque=True)
        result = self.kind(self.mod.ras1_volume, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-volume-slab@opaque", result["reason"])

    def test_e_a_rig_outside_the_volume_rigs_is_an_invalid_run(self):
        _, key, spec, folder = self.model_fixture(scene="route-glass")
        with self.assertRaises(RuntimeError) as caught:
            self.kind(self.mod.ras1_volume, key, spec, folder)
        self.assertIn("invalid run", str(caught.exception))
        self.assertIn("KeyError", str(caught.exception))

    # --- ras1-volume: @mirrored ----------------------------------------------------------------------------------------------------
    def mirrored(self, own_flags=(MIRRORED | 3, 3), model_flags=(3, 3), own_pixel=0.9, reference_scale=1.002):
        out = self.fresh()
        key, spec = "ras-volume-slab@mirrored", dict(self.registry.keys["ras-volume-slab@mirrored"])
        own = self.base.copy()
        own[5, 5] = own_pixel  # one pixel outside the mask: the capture differs from the unmirrored run's in one pixel
        folder = self.write(out, key, own, routed=2, flags=own_flags)
        self.write(out, "ras-volume-slab/mirror=1@opaque", self.base)
        self.write(out, "ras-volume-slab@model", self.base, flags=model_flags)
        mask, roi = self.region((250, 470), (460, 600)), self.region((252, 468), (462, 598))
        self.seam(mask, roi, own * np.float32(reference_scale))
        return self.kind(self.mod.ras1_volume, key, spec, folder), folder

    def test_e_mirrored_passes_on_ras1_and_reports_the_identity_without_gating_it(self):
        result, folder = self.mirrored()
        self.assertTrue(result["pass"], result)
        self.assertEqual(self.opaque_folders, ["ras-volume-slab_mirror_1@opaque"])  # need 0 feeds the reference
        self.assertEqual(self.calls, [None])  # the key has no controls
        self.assertEqual(result["evidence"], {"mirrored_instances": 1, "unmirrored_capture_mirrored_instances": 0, "ok": True})
        identity = result["identity"]
        self.assertEqual(identity["of"], "ras-volume-slab@model")
        self.assertIs(identity["gated"], False)
        self.assertIs(identity["equal"], False)
        self.assertEqual(identity["differing_pixels"], 1)
        self.assertIn("not gated", identity["note"])
        self.assertIn("identity False 1", self.printed)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_e_mirrored_identical_captures_report_an_equal_identity(self):
        result, _ = self.mirrored(own_pixel=0.8)
        self.assertTrue(result["pass"], result)
        self.assertIs(result["identity"]["equal"], True)
        self.assertEqual(result["identity"]["differing_pixels"], 0)
        self.assertIn("identity True 0", self.printed)

    def test_e_mirrored_without_a_mirrored_instance_fails_on_the_evidence(self):
        result, _ = self.mirrored(own_flags=(3, 3))
        self.assertFalse(result["pass"])
        self.assertFalse(result["evidence"]["ok"])
        self.assertEqual(result["evidence"]["mirrored_instances"], 0)
        self.assertIn("mirrored instances: 0 in ras-volume-slab@mirrored (expected 1) and 0 in ras-volume-slab@model (expected 0)", result["reason"])

    def test_e_a_mirrored_instance_in_the_unmirrored_capture_fails_on_the_evidence(self):
        result, _ = self.mirrored(model_flags=(MIRRORED | 3, 3))
        self.assertFalse(result["pass"])
        self.assertEqual(result["evidence"]["unmirrored_capture_mirrored_instances"], 1)
        self.assertIn("(expected 0)", result["reason"])

    def test_e_mirrored_still_fails_a_reference_out_of_the_gate(self):
        result, _ = self.mirrored(reference_scale=1.05)
        self.assertFalse(result["pass"])
        self.assertIn("RAS-1", result["reason"])
        self.assertTrue(result["evidence"]["ok"])  # the evidence alone is fine: the gate decides

    # --- ras-double-sided ----------------------------------------------------------------------------------------------------------
    KEY, NEED = "ras-volume-slab/double-sided=1", "ras-volume-slab@model"

    def double_sided(self, own_pixel=None, own_materials=(DOUBLE_SIDED | VOLUME_BITS << FEATURE_SHIFT, VOLUME_BITS << FEATURE_SHIFT),
                     need_materials=(VOLUME_BITS << FEATURE_SHIFT, VOLUME_BITS << FEATURE_SHIFT), skip_need=False, need_shape=None):
        out = self.fresh()
        spec = dict(self.registry.keys[self.KEY])
        own = self.base.copy()
        if own_pixel is not None:
            own[7, 9] = own_pixel
        folder = self.write(out, self.KEY, own, materials=own_materials)
        if not skip_need:
            need = self.base if need_shape is None else np.full(need_shape, 0.8, dtype=np.float32)
            self.write(out, self.NEED, need, materials=need_materials)
        return self.kind(self.mod.ras_double_sided, self.KEY, spec, folder), folder

    def test_e_double_sided_passes_on_identical_files(self):
        result, folder = self.double_sided()
        self.assertTrue(result["pass"], result)
        self.assertIs(result["equal"], True)
        self.assertEqual(result["differing_pixels"], 0)
        self.assertEqual(result["max_abs"], 0.0)
        self.assertEqual(result["of"], self.NEED)
        self.assertEqual(result["controls"], {})
        self.assertTrue(result["evidence"]["ok"])
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_e_double_sided_fails_when_one_pixel_differs(self):
        result, _ = self.double_sided(own_pixel=0.9)
        self.assertFalse(result["pass"])
        self.assertIs(result["equal"], False)
        self.assertEqual(result["differing_pixels"], 1)
        self.assertAlmostEqual(result["max_abs"], 0.1, delta=1e-6)
        self.assertIn("1 pixels differ from ras-volume-slab@model", result["reason"])
        self.assertIn("double-sided identity of ticket 27 is broken", result["reason"])

    def test_e_double_sided_fails_on_identical_files_when_the_field_did_not_take_effect(self):
        result, _ = self.double_sided(own_materials=(VOLUME_BITS << FEATURE_SHIFT, VOLUME_BITS << FEATURE_SHIFT))
        self.assertIs(result["equal"], True)  # the bytes are identical: only the evidence can fail
        self.assertFalse(result["evidence"]["ok"])
        self.assertFalse(result["pass"])
        self.assertIn("the double-sided field did not take effect", result["reason"])

    def test_e_double_sided_fails_when_the_slab_is_double_sided_in_the_need(self):
        result, _ = self.double_sided(need_materials=(DOUBLE_SIDED | VOLUME_BITS << FEATURE_SHIFT, VOLUME_BITS << FEATURE_SHIFT))
        self.assertFalse(result["pass"])
        self.assertFalse(result["evidence"]["ok"])
        self.assertIn("the double-sided field did not take effect", result["reason"])

    def test_e_double_sided_picks_the_volume_materials_by_their_feature_bits(self):
        checker = (0, 0)  # the two checker materials come first and carry no feature bit; the first volume material is slab 0
        result, _ = self.double_sided(own_materials=(*checker, DOUBLE_SIDED | VOLUME_BITS << FEATURE_SHIFT, VOLUME_BITS << FEATURE_SHIFT),
                                      need_materials=(*checker, VOLUME_BITS << FEATURE_SHIFT, VOLUME_BITS << FEATURE_SHIFT))
        self.assertTrue(result["pass"], result)
        result, _ = self.double_sided(own_materials=(DOUBLE_SIDED, DOUBLE_SIDED | VOLUME_BITS << FEATURE_SHIFT, VOLUME_BITS << FEATURE_SHIFT),
                                      need_materials=(0, VOLUME_BITS << FEATURE_SHIFT, VOLUME_BITS << FEATURE_SHIFT))
        self.assertTrue(result["pass"], result)  # a double-sided material without the volume bits is not the slab
        result, _ = self.double_sided(own_materials=(DOUBLE_SIDED | VOLUME_BITS << FEATURE_SHIFT,))  # one volume material, not two
        self.assertFalse(result["pass"])
        self.assertFalse(result["evidence"]["ok"])

    def test_e_double_sided_a_missing_need_names_the_key_to_select(self):
        result, _ = self.double_sided(skip_need=True)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-volume-slab@model", result["reason"])

    def test_e_double_sided_a_shape_mismatch_is_an_invalid_run(self):
        with self.assertRaises(RuntimeError) as caught:
            self.double_sided(need_shape=(H, W - 1, 3))
        self.assertIn("invalid run", str(caught.exception))

    # --- ras3-absorption -----------------------------------------------------------------------------------------------------------
    def absorption(self, pane5=1.0, routed=6, control_gate=None):
        """The engine capture A = C x the closed-form factors per pane (built here from the ticket's colours and distances), pane 5 scaled."""
        out = self.fresh()
        key, need = "ras-absorption", "ras-absorption/clear=1"
        spec = dict(self.registry.keys[key])
        pm = self.mod.absorption_map(np, compare, W, H)
        ramp = np.linspace(0.6, 1.4, W, dtype=np.float64)
        clear = np.ascontiguousarray(np.broadcast_to(ramp[None, :, None], (H, W, 3)))
        absorbed = clear.copy()
        for k in range(6):
            factor = np.array(COLOURS[k // 3]) ** (PATH / DISTANCES[k % 3])
            absorbed[pm == k] = clear[pm == k] * factor
        absorbed[pm == 5] *= pane5
        folder = self.write(out, key, absorbed, routed=routed, snapshot=True)
        self.write(out, need, clear)
        return self.kind(self.mod.ras3_absorption, key, spec, folder), folder

    def test_e_absorption_passes_on_the_closed_form_and_its_control_fails_the_gate(self):
        result, folder = self.absorption()
        self.assertTrue(result["pass"], result)
        self.assertLess(result["worst"], 1e-4)
        self.assertEqual(result["raster_transport_instances"], 6)
        self.assertEqual(result["routing"], "ok")
        self.assertFalse(result["void"])
        self.assertEqual([p["pixels"] for p in result["per_pane"]], [8281, 8190, 8281, 8281, 8190, 8281])
        for k, expected in enumerate(((0.25, 0.5625, 1.0), (0.5, 0.75, 1.0), (0.5 ** (1 / 3), 0.75 ** (1 / 3), 1.0),
                                      (1.0, 0.4225, 0.16), (1.0, 0.65, 0.4), (1.0, 0.65 ** (1 / 3), 0.4 ** (1 / 3)))):
            pane = result["per_pane"][k]
            for got, want in zip(pane["factor"], expected):
                self.assertAlmostEqual(got, want, delta=1e-9)
            for got, want in zip(pane["ratio"], expected):
                self.assertAlmostEqual(got, want, delta=1e-5)
        control = result["controls"]["attenuation-distance-doubled"]
        self.assertTrue(control["fails_gate"], control)
        self.assertAlmostEqual(control["worst"], 0.2619, delta=1e-3)  # the ticket's closed form on luminance (RB8): pane 0
        self.assertAlmostEqual(control["per_pane"][0]["mean"], 0.2619, delta=1e-3)
        self.assertAlmostEqual(control["per_pane"][3]["mean"], 0.2549, delta=1e-3)
        self.assertIn("roi 49504 kept 0.917", self.printed)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_e_absorption_fails_when_one_pane_is_two_percent_off(self):
        result, _ = self.absorption(pane5=1.02)
        self.assertFalse(result["pass"])
        self.assertAlmostEqual(result["worst"], 0.02, delta=1e-4)
        self.assertAlmostEqual(result["per_pane"][5]["mean"], 0.02, delta=1e-4)
        self.assertLess(result["per_pane"][0]["mean"], 1e-4)
        self.assertIn("RAS-3", result["reason"])
        self.assertIn("pane 5", result["reason"])

    def test_e_absorption_with_five_routed_instances_fails_naming_both_numbers(self):
        result, _ = self.absorption(routed=5)
        self.assertFalse(result["pass"])
        self.assertEqual(result["routing"], "mismatch")
        self.assertIn("raster_transport_instances 5, expected 6", result["reason"])

    def test_e_absorption_a_missing_clear_capture_names_the_key_to_select(self):
        out = self.fresh()
        key = "ras-absorption"
        folder = self.write(out, key, self.base, routed=6, snapshot=True)
        result = self.kind(self.mod.ras3_absorption, key, dict(self.registry.keys[key]), folder)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-absorption/clear=1", result["reason"])

    # --- ras-fog-report ------------------------------------------------------------------------------------------------------------
    def fog(self, fogged=None, with_roi=True):
        out = self.fresh()
        key, need = "ras-volume-slab@fog", "ras-volume-slab@model"
        spec = dict(self.registry.keys[key])
        image = np.full((H, W, 3), 0.6, dtype=np.float32)
        image[:, W // 2:] = 0.4
        folder = self.write(out, key, image if fogged is None else fogged)
        model_folder = self.write(out, need, self.base)
        if with_roi:
            (model_folder / "reference").mkdir(exist_ok=True)
            roi = np.zeros((H, W, 3), dtype=np.float32)
            roi[300:400, 600:680] = 1.0  # columns 600-639 in the left half, 640-679 in the right
            reftests.write_pfm_bytes(model_folder / "reference" / "roi.pfm", roi)
        return self.kind(self.mod.ras_fog_report, key, spec, folder), folder

    def test_e_fog_report_passes_on_a_finite_non_negative_capture_and_publishes_the_halves(self):
        result, folder = self.fog()
        self.assertTrue(result["pass"], result)
        self.assertIs(result["finite"], True)
        self.assertIs(result["non_negative"], True)
        left, right = result["per_half"]
        self.assertEqual((left["pixels"], right["pixels"]), (4000, 4000))
        self.assertAlmostEqual(left["fog"]["mean"], 0.6, delta=1e-6)
        self.assertAlmostEqual(left["fog"]["p99"], 0.6, delta=1e-6)
        self.assertAlmostEqual(right["fog"]["mean"], 0.4, delta=1e-6)
        self.assertAlmostEqual(left["model"]["mean"], 0.8, delta=1e-6)
        self.assertAlmostEqual(right["model"]["p99"], 0.8, delta=1e-6)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_e_fog_report_fails_with_one_nan_pixel(self):
        image = np.full((H, W, 3), 0.6, dtype=np.float32)
        image[10, 10, 1] = np.nan
        result, _ = self.fog(fogged=image)
        self.assertFalse(result["pass"])
        self.assertIs(result["finite"], False)
        self.assertIn("non-finite", result["reason"])

    def test_e_fog_report_fails_with_a_negative_pixel(self):
        image = np.full((H, W, 3), 0.6, dtype=np.float32)
        image[10, 10, 2] = -0.01
        result, _ = self.fog(fogged=image)
        self.assertFalse(result["pass"])
        self.assertIs(result["non_negative"], False)
        self.assertIn("negative", result["reason"])

    def test_e_fog_report_without_the_roi_of_the_model_run_checks_finiteness_only(self):
        result, _ = self.fog(with_roi=False)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["roi"], "not available")
        self.assertNotIn("per_half", result)

    def test_e_fog_report_a_missing_model_capture_names_the_key_to_select(self):
        out = self.fresh()
        key = "ras-volume-slab@fog"
        folder = self.write(out, key, self.base)
        result = self.kind(self.mod.ras_fog_report, key, dict(self.registry.keys[key]), folder)
        self.assertFalse(result["pass"])
        self.assertIn("select ras-volume-slab@model", result["reason"])


# --- (f) the grazing-angle glass case (report-only `ras-thin-smooth/grazing=1`) -----------------------------------------------------------
def pane_world(cx, cy, yaw_degrees):
    """The 16 numbers (column-major, as scene.json) of T(cx, cy, 0) * Ry(yaw): a pane turned about its own vertical axis."""
    c, s = math.cos(math.radians(yaw_degrees)), math.sin(math.radians(yaw_degrees))
    world = np.array([[c, 0.0, s, cx], [0.0, 1.0, 0.0, cy], [-s, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]])
    return world.reshape(-1, order="F").tolist()


def grazing_scene(yaw=GRAZING_YAW, panes=range(4), signs=(-1.0, 1.0, -1.0, 1.0)):
    """A scene.json of the rig: the camera (0, 1, 4) looking along -Z at 1280 x 720 (fov_y 60 degrees), one checker cell (not glass) and the
    panes `panes`, pane k turned by signs[k] * yaw (the bench: +yaw right of the camera axis, -yaw left of it)."""
    cell = np.diag([0.4, 0.4, 1.0, 1.0])
    cell[:3, 3] = (0.0, 0.0, -3.0)
    instances = [{"slot": 0, "material": 0, "world": cell.reshape(-1, order="F").tolist()}]
    instances += [{"slot": 1 + k, "material": 1, "world": pane_world(*PANE_CENTRES[k], signs[k] * yaw)} for k in panes]
    return {"camera": {"position": [0.0, 1.0, 4.0], "direction": [0.0, 0.0, -1.0], "up": [0.0, 1.0, 0.0], "fov_y_radians": math.radians(60.0),
                       "width": W, "height": H},
            "sky": [0.5, 0.5, 0.5], "lights": [], "materials": [{"feature_bits": 0}, {"feature_bits": 32}], "instances": instances}


GOOD_REPORT = {"transparency": {"pass_present": True, "raster_transport_instances": 4, "pyramid_bytes": 1048576},
               "lighting": {"shadows": "off", "direct": "legacy", "gi": "off", "reflections": "off", "ao": "off", "denoise_requested": "custom",
                            "denoise_effective": "custom", "denoise_fallback": "none", "atmosphere": False, "fog": False, "clouds": False,
                            "fog_homogeneous": False, "sun_index": 0, "volume_oracle": ""}}


class GrazingRegistry(Env):
    def test_f_states_owners_kind_and_fields(self):
        support, report = self.registry.keys[GRAZING_SUPPORT], self.registry.keys[GRAZING_REPORT]
        self.assertEqual(f16_check.key_state(self.registry, GRAZING_SUPPORT), "support")
        self.assertEqual(f16_check.key_state(self.registry, GRAZING_REPORT), "active")
        for spec in (support, report):
            self.assertEqual((spec["owner"], spec["module"], spec["gate"], spec["threshold"], spec["controls"], spec["gated"]),
                             ("27", "27", None, None, [], False))
            self.assertEqual(spec["scene"], "ras-thin-smooth/grazing=1")
            self.assertEqual(f16_check._numbers(spec), [])
            self.assertNotIn("folder_extra", spec)
        self.assertEqual(support["kind"], "support")
        self.assertEqual(report["kind"], "ras-grazing-report")
        self.assertEqual(report["needs"], [GRAZING_SUPPORT])
        self.assertEqual(report["extra"], R11)  # 25b's common arguments (R11)
        self.assertEqual(support["extra"], R11 + ["--capture-linear-signal", "opaque"])
        self.assertIn("ras-grazing-report", self.registry.kinds)
        self.assertEqual(self.registry.kinds["ras-grazing-report"].__module__, "f16_keys_27")

    def test_f_the_capture_lines(self):
        code, lines, document, out = self.plan(GRAZING_REPORT)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn(f"# {GRAZING_REPORT}: active (ticket 27, gate None)", lines)
        plan = document["plan"]
        self.assertEqual(list(plan), [GRAZING_REPORT, GRAZING_SUPPORT])  # the need is selected with the key
        texts = {name: " ".join(plan[name]["capture"]) + " " for name in plan}
        for name, signal in ((GRAZING_REPORT, "hdr"), (GRAZING_SUPPORT, "opaque")):
            for part in (" --material-scenario ras-thin-smooth/grazing=1 ", " --transmission raster ", " --specular-ms on ",
                         " --resolution 1280x720 ", f" --capture-linear-signal {signal} ", " --rt off "):
                self.assertIn(part, texts[name], (name, part))
            self.assertEqual(plan[name]["capture"].count("--lighting-denoise"), 1, name)
            self.assertEqual(plan[name]["capture"].count("--capture-linear-signal"), 1, name)
            self.assertNotIn("--volume-oracle", texts[name], name)
        # Control: the plain rig's keys keep their scene.
        self.assertNotIn("grazing", " ".join(self.plan("ras-thin-smooth@model")[2]["plan"]["ras-thin-smooth@model"]["capture"]))

    def test_f_the_report_key_is_a_report_only_selection_and_asserts_nothing(self):
        names = f16_check.select(self.registry, report_only=True)
        self.assertIn(GRAZING_REPORT, names)
        self.assertIn("ras-volume-slab@fog", names)  # control: the other report-only key of this module is selected the same way
        self.assertEqual(f16_check.expectation("active", "green", {"pass": False}, gated=False), {"asserted": False, "met": True})
        entry = {"gated": False, "controls": {}, "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "red")[1], 0)

    def test_f_no_threshold_was_added_and_the_constants_match_the_bench(self):
        self.assertNotIn("grazing", (REPO / "tools" / "f16_thresholds.json").read_text().lower())
        header = (REPO / "src" / "testbench" / "transparency_validation.h").read_text()
        self.assertEqual(float(re.search(r"RasterGrazingYawDegrees = ([0-9.]+)f;", header).group(1)), GRAZING_YAW)
        self.assertEqual([(p[0], p[1]) for p in compare.PANES["ras-thin-smooth"]], list(PANE_CENTRES))
        source = (REPO / "src" / "testbench" / "particle_validation.cpp").read_text()  # unitQuad(), the mesh of the panes
        self.assertIn("MeshData unitQuad()", source)
        self.assertIn("{{-0.5f, -0.5f, 0.0f}, {0.5f, -0.5f, 0.0f}, {0.5f, 0.5f, 0.0f}, {-0.5f, 0.5f, 0.0f}}", source)  # UNIT_QUAD_HALF = 0.5


class GrazingGeometry(unittest.TestCase):
    def setUp(self):
        self.mod = load_module("27")
        self.centres = compare.PANES["ras-thin-smooth"]

    def test_f_the_four_turned_panes_are_found_at_about_80_degrees(self):
        panes, problems = self.mod.pane_geometry(np, grazing_scene(), self.centres)
        self.assertEqual(problems, [])
        self.assertEqual([p["pane"] for p in panes], [0, 1, 2, 3])
        for pane, sign in zip(panes, (-1.0, 1.0, -1.0, 1.0)):
            self.assertAlmostEqual(pane["incidence_degrees"], 79.96, delta=0.05)  # acos((4 cos 70.6 - 0.65 sin 70.6) / sqrt(16 + 2 * 0.65^2))
            self.assertAlmostEqual(pane["yaw_degrees"], sign * GRAZING_YAW, delta=1e-6)

    def test_f_a_face_on_pane_and_a_missing_pane(self):
        panes, problems = self.mod.pane_geometry(np, grazing_scene(yaw=0.0), self.centres)
        self.assertEqual(problems, [])
        for pane in panes:
            self.assertAlmostEqual(pane["incidence_degrees"], 12.94, delta=0.05)  # acos(4 / sqrt(16 + 2 * 0.65^2)): the plain rig
        panes, problems = self.mod.pane_geometry(np, grazing_scene(panes=(0, 1, 2)), self.centres)
        self.assertIsNone(panes[3])
        self.assertEqual(len(problems), 1)
        self.assertIn("pane 3", problems[0])

    def test_f_the_map_of_the_turned_panes(self):
        scene = grazing_scene()
        panes, _ = self.mod.pane_geometry(np, scene, self.centres)
        pmap = self.mod.grazing_pane_map(np, scene, panes)
        self.assertEqual(pmap.shape, (H, W))
        self.assertEqual(sorted(int(k) for k in np.unique(pmap)), [-1, 0, 1, 2, 3])
        # Typed from the perspective projection of the turned quads (focal 360 / tan 30 degrees = 623.54 px, camera (0, 1, 4)): pane 1's near
        # vertical edge x = 0.65 - 0.5 cos 70.6 at depth 4 - 0.5 sin 70.6 projects to column 725.5, its far edge to 753.8, rows 156.8 ... 339.1.
        rows, columns = np.where(pmap == 1)
        self.assertAlmostEqual(int(columns.min()), 726, delta=1)
        self.assertAlmostEqual(int(columns.max()), 753, delta=1)
        self.assertAlmostEqual(int(rows.min()), 157, delta=1)
        self.assertAlmostEqual(int(rows.max()), 339, delta=1)
        _, columns = np.where(pmap == 0)
        self.assertAlmostEqual(int(columns.min()), 526, delta=1)
        self.assertAlmostEqual(int(columns.max()), 553, delta=1)
        for k, (row, column) in enumerate(((259, 539), (259, 741), (461, 539), (461, 741))):  # the projected pane centres
            self.assertEqual(int(pmap[row, column]), k)
        self.assertEqual(int(pmap[360, 640]), -1)
        for k in range(4):
            self.assertTrue(4300 < int((pmap == k).sum()) < 4650, (k, int((pmap == k).sum())))  # a trapezoid of about 4470 pixels
        roi = compare.erode_same(pmap)
        for k in range(4):
            self.assertTrue(3000 < int((roi & (pmap == k)).sum()) < int((pmap == k).sum()), k)

    def test_f_the_map_is_derived_from_the_snapshot_not_typed(self):
        panes, _ = self.mod.pane_geometry(np, grazing_scene(), self.centres)
        pmap = self.mod.grazing_pane_map(np, grazing_scene(), panes)
        # Control 1: the screen rectangles of the plain rig (compare.pane_map) are nowhere near the turned panes.
        face_on = compare.pane_map("ras-thin-smooth", W, H)
        _, face_columns = np.where(face_on == 1)
        _, columns = np.where(pmap == 1)
        self.assertGreater(int(face_columns.max()) - int(face_columns.min()), 150)
        self.assertLess(int(columns.max()) - int(columns.min()), 40)
        self.assertLess(int((pmap == 1).sum()), int((face_on == 1).sum()) // 3)  # the turned pane covers under a third of the plain rig's rectangle
        self.assertGreater(int(((face_on == 1) & (pmap != 1)).sum()), 2 * int((pmap == 1).sum()))  # so most of that rectangle is not the pane
        # Control 2: the same pane turned the other way (towards the camera) gives another mask, so the map follows the snapshot.
        turned = grazing_scene(signs=(-1.0, -1.0, -1.0, 1.0))
        panes_back, _ = self.mod.pane_geometry(np, turned, self.centres)
        other = self.mod.grazing_pane_map(np, turned, panes_back)
        self.assertNotEqual(int(((other == 1) != (pmap == 1)).sum()), 0)
        self.assertAlmostEqual(panes_back[1]["incidence_degrees"], 61.76, delta=0.05)  # acos((4 cos 70.6 + 0.65 sin 70.6) / sqrt(16 + 2 * 0.65^2))

    def test_f_a_pane_that_is_not_transmissive_is_not_a_pane(self):
        scene = grazing_scene()
        scene["materials"][1]["feature_bits"] = 0  # the materials of the panes lose the transmission feature
        panes, problems = self.mod.pane_geometry(np, scene, self.centres)
        self.assertEqual(panes, [None] * 4)
        self.assertEqual(len(problems), 4)


class GrazingKind(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module("27")
        self.original = compare.raster_reference
        self.addCleanup(self.restore)
        self.calls = []
        self.base = np.full((H, W, 3), 0.5, dtype=np.float32)
        self.spec = dict(self.registry.keys[GRAZING_REPORT])

    def restore(self):
        compare.raster_reference = self.original

    def model(self, value=0.25, fail=False):
        """A fake of the declared-model reference: an image of `value` with the turned panes' own mask and ROI."""

        def fake(snapshot, opaque_path, out_dir, control=None):
            self.calls.append((pathlib.Path(opaque_path).parent.name, control))
            if fail:
                raise RuntimeError("f16_raster_reference render exit 16")
            scene = json.loads((pathlib.Path(snapshot) / "scene.json").read_text())
            panes, _ = self.mod.pane_geometry(np, scene, compare.PANES["ras-thin-smooth"])
            pmap = self.mod.grazing_pane_map(np, scene, panes)
            return {"image": np.full((H, W, 3), value, dtype=np.float32), "mask": pmap >= 0, "roi": compare.erode_same(pmap),
                    "report": {"dropped_pixels": 0, "unrefracted_pixels": 3}}

        compare.raster_reference = fake

    def folder(self, image=None, report=None, log=PIPELINES_OK, scene=None, opaque=True):
        out = self.fresh()
        folder = f16_check.key_dir(out, GRAZING_REPORT)
        (folder / "snapshot").mkdir(parents=True)
        reftests.write_pfm_bytes(folder / "engine.pfm", self.base if image is None else image)
        (folder / "report.json").write_text(json.dumps(GOOD_REPORT if report is None else report))
        if log is not None:
            (folder / "engine.log").write_text(log)
        (folder / "snapshot" / "scene.json").write_text(json.dumps(grazing_scene() if scene is None else scene))
        if opaque:
            need = f16_check.key_dir(out, GRAZING_SUPPORT)
            need.mkdir(parents=True)
            reftests.write_pfm_bytes(need / "engine.pfm", self.base)
        return folder

    def report(self, folder):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            result = self.mod.ras_grazing_report(None, GRAZING_REPORT, self.spec, folder)
        self.printed = stdout.getvalue()
        self.assertNotIn("FAIL", self.printed)
        self.assertNotIn("ERROR", self.printed)
        return result

    def with_report(self, **transparency):
        report = json.loads(json.dumps(GOOD_REPORT))
        report["transparency"].update(transparency)
        return report

    def test_f_a_valid_capture_passes_and_publishes_every_figure(self):
        self.model(0.25)
        folder = self.folder()
        result = self.report(folder)
        self.assertTrue(result["pass"], result)
        self.assertNotIn("reason", result)
        self.assertIs(result["report_only"], True)
        self.assertEqual((result["nonfinite_pixels"], result["negative_pixels"], result["raster_transport_instances"]), (0, 0, 4))
        self.assertEqual((result["pass_present"], result["pyramid_bytes"], result["fallback_draws"]), (True, 1048576, 0))
        self.assertEqual(result["controls"], {})
        self.assertEqual([row["pane"] for row in result["per_pane"]], [0, 1, 2, 3])
        for row in result["per_pane"]:
            self.assertGreater(row["pixels"], 3000)
            self.assertGreater(row["mask_pixels"], row["pixels"])
            self.assertAlmostEqual(row["engine"]["mean"], 0.5, delta=1e-6)  # Rec. 709 luminance of (0.5, 0.5, 0.5)
            self.assertAlmostEqual(row["engine"]["p99"], 0.5, delta=1e-6)
            self.assertAlmostEqual(row["incidence_degrees"], 79.96, delta=0.05)
            self.assertAlmostEqual(abs(row["yaw_degrees"]), GRAZING_YAW, delta=1e-6)
            self.assertAlmostEqual(row["model"]["mean"], 0.25, delta=1e-6)
            self.assertAlmostEqual(row["error"]["mean"], 1.0, delta=1e-6)  # |0.5 - 0.25| / 0.25
            self.assertAlmostEqual(row["error"]["p99"], 1.0, delta=1e-6)
        self.assertEqual(result["lighting"]["shadows"], "off")
        self.assertEqual(result["lighting"]["denoise_effective"], "custom")
        self.assertIs(result["lighting"]["fog"], False)
        self.assertEqual(result["environment"]["sky"], [0.5, 0.5, 0.5])
        model = result["declared_model"]
        self.assertIs(model["available"], True)
        self.assertEqual((model["dropped_pixels"], model["unrefracted_pixels"], model["mask_difference_pixels"]), (0, 3, 0))
        self.assertEqual(self.calls, [("ras-thin-smooth_grazing_1@opaque", None)])
        for key in ("srgb8", "model_srgb8"):  # the two 8-bit sRGB images, P6 1280 x 720
            data = pathlib.Path(result["images"][key]).read_bytes()
            self.assertTrue(data.startswith(b"P6\n1280 720\n255\n"), key)
            self.assertEqual(len(data), len(b"P6\n1280 720\n255\n") + W * H * 3, key)
        grey = pathlib.Path(result["images"]["srgb8"]).read_bytes()[-3:]
        self.assertEqual(list(grey), [188, 188, 188])  # sRGB(0.5) = 0.7354 * 255
        self.assertEqual(list(pathlib.Path(result["images"]["model_srgb8"]).read_bytes()[-3:]), [137, 137, 137])  # sRGB(0.25) = 0.5370 * 255
        self.assertTrue((folder / "evaluation.json").is_file())
        self.assertEqual(json.loads((folder / "evaluation.json").read_text())["pass"], True)
        self.assertIn(GRAZING_REPORT, self.printed)

    def test_f_the_declared_model_error_is_zero_for_an_identical_render_and_never_asserted(self):
        self.model(0.5)  # control: a model equal to the engine image
        result = self.report(self.folder())
        self.assertTrue(result["pass"], result)
        for row in result["per_pane"]:
            self.assertEqual((row["error"]["mean"], row["error"]["p99"]), (0.0, 0.0))
        self.model(0.05)  # a model nowhere near the engine: the error is published, the verdict does not move
        result = self.report(self.folder())
        self.assertTrue(result["pass"], result)
        self.assertGreater(result["per_pane"][0]["error"]["mean"], 5.0)

    def test_f_a_failing_declared_model_is_published_and_does_not_fail_the_invariants(self):
        self.model(fail=True)
        result = self.report(self.folder())
        self.assertTrue(result["pass"], result)
        self.assertIs(result["declared_model"]["available"], False)
        self.assertIn("render exit 16", result["declared_model"]["reason"])
        self.assertNotIn("model", result["per_pane"][0])
        self.assertEqual(sorted(result["images"]), ["hdr", "srgb8"])  # only the engine's image

    def test_f_a_missing_opaque_capture_leaves_the_model_out_not_the_verdict(self):
        self.model()
        result = self.report(self.folder(opaque=False))
        self.assertTrue(result["pass"], result)
        self.assertIs(result["declared_model"]["available"], False)
        self.assertIn(f"select {GRAZING_SUPPORT}", result["declared_model"]["reason"])
        self.assertEqual(self.calls, [])

    def assert_fails(self, result, *words):
        self.assertFalse(result["pass"], result)
        for word in words:
            self.assertIn(word, result["reason"])

    def test_f_a_nan_pixel_fails(self):
        self.model()
        image = self.base.copy()
        image[10, 10, 1] = np.nan
        self.assert_fails(self.report(self.folder(image=image)), "1 non-finite")

    def test_f_a_negative_pixel_fails(self):
        self.model()
        image = self.base.copy()
        image[10, 10, 2] = -0.01
        self.assert_fails(self.report(self.folder(image=image)), "1 negative")

    def test_f_a_fallback_draw_or_a_missing_log_fails(self):
        self.model()
        self.assert_fails(self.report(self.folder(log="PIPELINES total 12 compiled 11 fallbacks 1 (draws 4)\n")), "fallback draws 4")
        self.assert_fails(self.report(self.folder(log=None)), "fallback draws None")
        self.assert_fails(self.report(self.folder(log="no summary line\n")), "fallback draws None")

    def test_f_the_transparency_report_must_show_the_pass_the_routing_and_the_pyramid(self):
        self.model()
        self.assert_fails(self.report(self.folder(report=self.with_report(pass_present=False))), "pass_present")
        self.assert_fails(self.report(self.folder(report=self.with_report(raster_transport_instances=3))), "raster_transport_instances 3, expected 4")
        self.assert_fails(self.report(self.folder(report=self.with_report(pyramid_bytes=0))), "pyramid_bytes is 0")
        report = self.with_report()
        del report["transparency"]["pyramid_bytes"]
        self.assert_fails(self.report(self.folder(report=report)), "pyramid_bytes is None")
        self.assert_fails(self.report(self.folder(report={"lighting": {}})), "pass_present", "raster_transport_instances None")

    def test_f_a_missing_pane_fails(self):
        self.model()
        result = self.report(self.folder(scene=grazing_scene(panes=(0, 1, 2))))
        self.assert_fails(result, "pane 3 (centre 0.65, 0.35, 0)", "pane 3 has an empty ROI (0 mask pixels)")
        self.assertEqual(result["per_pane"][3]["pixels"], 0)
        self.assertGreater(result["per_pane"][2]["pixels"], 0)

    def test_f_panes_that_were_not_turned_fail(self):
        self.model()
        result = self.report(self.folder(scene=grazing_scene(yaw=0.0)))
        self.assert_fails(result, "the /grazing=1 field did not take effect")
        self.assertEqual(sum("did not take effect" in part for part in result["reason"].split("; ")), 4)
        for row in result["per_pane"]:
            self.assertGreater(row["pixels"], 3000)  # control: the face-on panes have ROI pixels, only the incidence is wrong

    def test_f_missing_inputs_name_the_key_to_select(self):
        self.model()
        folder = self.folder()
        (folder / "engine.pfm").unlink()
        result = self.report(folder)
        self.assert_fails(result, "missing", "engine.pfm", f"select {GRAZING_REPORT}")
        folder = self.folder()
        (folder / "snapshot" / "scene.json").unlink()
        self.assert_fails(self.report(folder), "scene.json", f"select {GRAZING_REPORT}")

    def test_f_an_unreadable_report_is_an_invalid_run_never_an_exception(self):
        self.model()
        folder = self.folder()
        (folder / "report.json").write_text("{not json")
        result = self.report(folder)
        self.assertFalse(result["pass"])
        self.assertIs(result["invalid"], True)
        self.assertIn("invalid run", result["reason"])
        folder = self.folder()
        reftests.write_pfm_bytes(folder / "engine.pfm", np.full((H // 2, W // 2, 3), 0.5, dtype=np.float32))  # a size the snapshot's camera does not have
        result = self.report(folder)
        self.assertIs(result["invalid"], True)
        self.assertIn("1280x720", result["reason"])

    def test_f_the_registered_kind_is_the_evaluator_and_the_runner_publishes_it(self):
        self.model()
        folder = self.folder()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            result = f16_check.evaluate_key(self.registry, {"out": str(folder.parent)}, GRAZING_REPORT, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(self.registry.kinds["ras-grazing-report"].__name__, "ras_grazing_report")
        self.assertEqual(f16_check.expectation("active", "green", result, gated=False), {"asserted": False, "met": True})
        self.assertEqual(f16_check.expectation("active", "green", {"pass": False}, gated=False), {"asserted": False, "met": True})


if __name__ == "__main__":
    unittest.main(verbosity=1)
