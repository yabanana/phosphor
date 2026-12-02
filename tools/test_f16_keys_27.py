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
# The thirteen keys of the brief's B2, in its order.
SUPPORT = ["ras-volume-slab@opaque", "ras-volume-slab@rt-opaque", "ras-volume-slab/mirror=1@opaque", "ras-absorption/clear=1",
           "ras-budget-pane/thickness=0.05@load-raster"]
ACTIVE = ["ras-volume-slab@model", "ras-volume-slab@rt", "ras-volume-slab@mirrored", "ras-volume-slab/double-sided=1", "ras-volume-slab@async",
          "ras-volume-slab@transients", "ras-volume-slab@fog", "ras-absorption"]
ALL13 = SUPPORT + ACTIVE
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
        self.assertEqual(len(lines), 13)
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


if __name__ == "__main__":
    unittest.main(verbosity=1)
