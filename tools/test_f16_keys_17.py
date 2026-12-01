#!/usr/bin/env python3
"""F16 ticket 17 (runner side, brief 17b): tests of tools/f16_keys/17.py (the FOG-1 / FOG-2 keys, the CSM rerun and the fog-pane-400
report), of the `folder_extra` field of tools/f16_check.py and of the fog closed forms of tools/f16_reference.py.  No GPU process: the
registry, the plan mode, synthetic froxel exports, captures and oracles in temporary folders.

Every expected value below is typed from the brief, the ticket or the decisions (the options of the capture lines, the mask pixel counts,
the projections and distances of the analytic camera, the transmittances of the doubled-extinction control, the thresholds p99 1 % / mean
5 %), or comes from a closed form written in this file independently of the code under test (the pinhole rays and the homogeneous medium);
never from the code under test.

Run offline (also `ctest -R f16_keys_17_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_17.py [Class ...]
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
import f16_reference as ref  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
SIXTEEN = ["fog-pane@fog", "fog-pane-bg@fog", "fog-pane-black@fog", "fog-pane@fog@fog-opaque-depth", "fog-pane", "fog-pane@fog2",
           "fog-pane@csm-fog", "fog-pane-bg@csm-fog", "fog-pane-black@csm-fog", "fog-pane@csm-fog@fog-opaque-depth", "fog-pane-csm",
           "fog-pane-400@h12", "fog-pane-400/opaque=1@h12", "fog-pane-400@h7", "fog-pane-400/opaque=1@h7", "fog-pane-400"]
FOG1_NEEDS = ["fog-pane@fog", "fog-pane-bg@fog", "fog-pane-black@fog", "fog-pane@fog@fog-opaque-depth"]
CSM_NEEDS = ["fog-pane@csm-fog", "fog-pane-bg@csm-fog", "fog-pane-black@csm-fog", "fog-pane@csm-fog@fog-opaque-depth"]
AP_NEEDS = ["fog-pane-400@h12", "fog-pane-400/opaque=1@h12", "fog-pane-400@h7", "fog-pane-400/opaque=1@h7"]
FOG_TAIL = ["--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous",
            "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"]
FOG_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "brute", *FOG_TAIL]
FOG_CSM_EXTRA = ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", *FOG_TAIL]
FOG_FOLDER = ["--volume-oracle", "oracle", "--export-fog", "fog"]
AP_TAIL = ["--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]
AP_EXTRA_12 = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", *AP_TAIL]
AP_EXTRA_7 = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "7", *AP_TAIL]
ORACLE = "oracle/frame-000127-view-0.json"  # src/platform/metal/volume_diagnostics.cpp:142-143, the frame of --capture-linear-frame 127
GATE_P99, GATE_MEAN = 0.01, 0.05  # tools/f16_thresholds.json gates.fog1.p99, gates.fog2.mean
LUMA = (0.2126, 0.7152, 0.0722)  # Rec. 709
PANE_COLOUR = (0.9, 0.3, 0.1)
PANE_COLOUR_LUMINANCE = 0.41312  # 0.2126 * 0.9 + 0.7152 * 0.3 + 0.0722 * 0.1


def load_module_17():
    spec = importlib.util.spec_from_file_location("f16_keys_17_under_test", KEYS_DIR / "17.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- a pinhole camera and a homogeneous froxel export, by this file's own construction -------------------------------------------------
def pinhole(position, yaw_degrees, fov_degrees, width, height, near=0.1):
    """(view, inverse view-projection, forward, right, up): a camera looking along (-sin yaw, 0, -cos yaw), the infinite reverse-Z
    projection of the engine (clip z = near, clip w = view depth).  Matrices act on column vectors."""
    yaw = math.radians(yaw_degrees)
    forward = np.array([-math.sin(yaw), 0.0, -math.cos(yaw)])
    right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    up = np.array([0.0, 1.0, 0.0])
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = right, up, -forward
    view[:3, 3] = -view[:3, :3] @ np.array(position)
    f = 1.0 / math.tan(math.radians(fov_degrees) / 2.0)
    proj = np.zeros((4, 4))
    proj[0, 0], proj[1, 1], proj[2, 3], proj[3, 2] = f * height / width, f, near, -1.0
    return view, np.linalg.inv(proj @ view), forward, right, up


def cell_ray(cx, cy, columns, rows, camera, fov_degrees, aspect):
    """The unit ray through the centre of cell (cx, cy) of a `columns` x `rows` grid, from the camera geometry (no matrix inverse)."""
    _, _, forward, right, up = camera
    nx, ny = (cx + 0.5) * 2.0 / columns - 1.0, 1.0 - (cy + 0.5) * 2.0 / rows
    tangent = math.tan(math.radians(fov_degrees) / 2.0)
    direction = forward + nx * tangent * aspect * right + ny * tangent * up
    return direction / np.linalg.norm(direction)


def build_export(grid, size, near, far, position, yaw, fov, sigma, source, frame=127):
    """(export, cos): the dict `read_fog_export` returns, built IN MEMORY in float64, and the view cosine of every grid column.  The integrated
    buffer is an independent loop of the exact homogeneous integral to the end of each slice along each column ray, from the camera (the
    ray distance to the end of slice z is the slice depth over the column's view cosine)."""
    gx, gy, gz = grid
    width, height = size
    camera = pinhole(position, yaw, fov, width, height)
    view, inverse = camera[0], camera[1]
    params = {"schema": "phos.f16-fog-export.v1", "frame": frame, "gridX": gx, "gridY": gy, "gridZ": gz, "nearDistance": near, "farDistance": far,
              "outputWidth": width, "outputHeight": height, "view": view.T.reshape(-1).tolist(),
              "inverseViewProjection": inverse.T.reshape(-1).tolist(), "cameraPosition": list(position), "integratedStride": 16,
              "cellStride": 48, "index": "(z * gridY + y) * gridX + x"}
    cos = np.zeros((gy, gx))
    for cy in range(gy):
        for cx in range(gx):
            cos[cy, cx] = float(cell_ray(cx, cy, gx, gy, camera, fov, width / height) @ camera[2])
    integrated = np.zeros((gz, gy, gx, 4))
    for cz in range(gz):
        t = np.exp(-sigma * (near * (far / near) ** ((cz + 1) / gz) / cos))
        integrated[cz, :, :, 3] = t
        integrated[cz, :, :, :3] = np.asarray(source) * ((1.0 - t) / sigma)[..., None]
    export = {"params": params, "integrated": integrated, "source": np.broadcast_to(np.asarray(source, dtype=np.float64), (gz, gy, gx, 3)).copy(),
              "extinction": np.full((gz, gy, gx), sigma)}
    return export, cos


def write_export(directory, export, params=None):
    """The three files of `--export-fog` (float32 little-endian records, the layout of src/renderer/fog_export_files.h)."""
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    gz, gy, gx = export["extinction"].shape
    cells = np.zeros((gz, gy, gx, 12), dtype="<f4")
    cells[..., 0:3] = export["source"]
    cells[..., 3] = export["extinction"]
    (directory / "integrated.bin").write_bytes(np.ascontiguousarray(export["integrated"], dtype="<f4").tobytes())
    (directory / "cells.bin").write_bytes(cells.tobytes())
    (directory / "params.json").write_text(json.dumps(export["params"] if params is None else params, indent=1) + "\n")


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-17-")).resolve()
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


# --- (a) the registry ------------------------------------------------------------------------------------------------------------------
class Registry(Env):
    def test_a_the_keys_are_active_and_the_placeholders_are_retired(self):
        for name in ("fog-pane", "fog-pane@fog2", "fog-pane-csm", "fog-pane-400"):
            self.assertIn(name, self.registry.activated, name)
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
            self.assertEqual(self.registry.keys[name]["owner"], "17", name)
            self.assertEqual(self.registry.keys[name]["module"], "17", name)
        for name in ("pending:FOG-1:17", "pending:FOG-2:17"):
            self.assertIn(name, self.registry.retired, name)
            self.assertEqual(f16_check.key_state(self.registry, name), "retired", name)
        table = f16_check.gate_table(self.registry)
        self.assertEqual(table["FOG-1"]["keys"], ["fog-pane", "fog-pane-csm"])
        self.assertTrue(table["FOG-1"]["active"])
        self.assertEqual(table["FOG-2"]["keys"], ["fog-pane@fog2"])
        self.assertTrue(table["FOG-2"]["active"])
        for kind in ("fog1", "fog2", "fog-ap-report"):
            self.assertIn(kind, self.registry.kinds)
        listed = sorted(name for name, spec in self.registry.keys.items() if spec["module"] == "17")
        self.assertEqual(listed, sorted(SIXTEEN))
        for name in SIXTEEN:
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
            self.assertEqual(self.registry.keys[name]["owner"], "17", name)
        # Control: 04's `fog-pane@csm` placeholder (no scene, no evaluator) stays pending; it is not activated.
        self.assertEqual(f16_check.key_state(self.registry, "fog-pane@csm"), "pending")
        self.assertNotIn("fog-pane@csm", self.registry.activated)

    def test_a_the_keys_carry_the_frozen_option_sets(self):
        keys = self.registry.keys
        for name in ("fog-pane@fog", "fog-pane-bg@fog", "fog-pane-black@fog"):
            self.assertEqual(keys[name]["extra"], FOG_EXTRA, name)
            self.assertEqual(keys[name]["folder_extra"], FOG_FOLDER, name)
        self.assertEqual(keys["fog-pane@fog@fog-opaque-depth"]["extra"], FOG_EXTRA + ["--debug-transparency-corrupt", "fog-opaque-depth"])
        for name in ("fog-pane@csm-fog", "fog-pane-bg@csm-fog", "fog-pane-black@csm-fog"):
            self.assertEqual(keys[name]["extra"], FOG_CSM_EXTRA, name)
            self.assertEqual(keys[name]["folder_extra"], FOG_FOLDER, name)
        self.assertEqual(keys["fog-pane@csm-fog@fog-opaque-depth"]["extra"], FOG_CSM_EXTRA + ["--debug-transparency-corrupt", "fog-opaque-depth"])
        for name in ("fog-pane-400@h12", "fog-pane-400/opaque=1@h12"):
            self.assertEqual(keys[name]["extra"], AP_EXTRA_12, name)
            self.assertNotIn("folder_extra", keys[name], name)
        for name in ("fog-pane-400@h7", "fog-pane-400/opaque=1@h7"):
            self.assertEqual(keys[name]["extra"], AP_EXTRA_7, name)
            self.assertNotIn("folder_extra", keys[name], name)
        self.assertEqual(keys["fog-pane"]["needs"], FOG1_NEEDS)
        self.assertEqual(keys["fog-pane-csm"]["needs"], CSM_NEEDS)
        self.assertEqual(keys["fog-pane@fog2"]["needs"], ["fog-pane@fog", "fog-pane-bg@fog"])
        self.assertEqual(keys["fog-pane-400"]["needs"], AP_NEEDS)
        self.assertEqual(keys["fog-pane"]["controls"], ["fog-opaque-depth"])
        self.assertEqual(keys["fog-pane@fog2"]["controls"], ["extinction-doubled"])
        self.assertEqual((keys["fog-pane"]["threshold"], keys["fog-pane@fog2"]["threshold"]), ("fog1", "fog2"))
        self.assertEqual((keys["fog-pane"]["gated"], keys["fog-pane-400"]["gated"]), (True, False))
        self.assertEqual((keys["fog-pane-400"]["gate"], keys["fog-pane-400"]["kind"]), (None, "fog-ap-report"))
        module = load_module_17()
        self.assertEqual((module.FOG_EXTRA, module.FOG_CSM_EXTRA, module.FOG_FOLDER, module.FOG_ORACLE), (FOG_EXTRA, FOG_CSM_EXTRA, FOG_FOLDER, ORACLE))
        self.assertEqual((module.AP_EXTRA_12, module.AP_EXTRA_7), (AP_EXTRA_12, AP_EXTRA_7))
        # Control: a different hour is a different key set.
        self.assertNotEqual(keys["fog-pane-400@h12"]["extra"], keys["fog-pane-400@h7"]["extra"])


# --- (b) plan mode ---------------------------------------------------------------------------------------------------------------------
class PlanMode(Env):
    def texts(self, plan, names):
        return {name: " ".join(plan[name]["capture"]) + " " for name in names}

    def test_b_fog_pane_is_planned_with_its_four_captures(self):
        code, lines, document, out = self.plan("fog-pane")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# fog-pane: active (ticket 17, gate FOG-1)", lines)
        plan = document["plan"]
        for name in FOG1_NEEDS:
            self.assertIn(name, plan)
        self.assertNotIn("capture", plan["fog-pane"])
        for name, text in self.texts(plan, FOG1_NEEDS).items():
            folder = f16_check.key_dir(out, name)
            for part in ("--rt on --shadows rt --lighting brute", "--fog on", "--fog-homogeneous", "--debug-lighting 1", "--frames 128",
                         "--capture-linear-frame 127", f"--volume-oracle {folder}/oracle ", f"--export-fog {folder}/fog "):
                self.assertIn(part, text, (name, part))
            self.assertNotIn("--frames 8 ", text, name)
            self.assertNotIn("oracle.json", text, name)
            self.assertEqual("--debug-transparency-corrupt fog-opaque-depth" in text, name == "fog-pane@fog@fog-opaque-depth", name)
        scenes = {name: plan[name]["scene"] for name in FOG1_NEEDS}
        self.assertEqual(scenes, {"fog-pane@fog": "fog-pane", "fog-pane-bg@fog": "fog-pane-bg", "fog-pane-black@fog": "fog-pane-black",
                                  "fog-pane@fog@fog-opaque-depth": "fog-pane"})
        for name, scene in scenes.items():
            self.assertIn(f"--material-scenario {scene} ", " ".join(plan[name]["capture"]) + " ", name)

    def test_b_fog2_shares_the_needs_of_fog_pane(self):
        code, lines, document, out = self.plan("fog-pane@fog2")
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(sorted(document["plan"]), sorted(["fog-pane@fog2", "fog-pane@fog", "fog-pane-bg@fog"]))
        self.assertNotIn("capture", document["plan"]["fog-pane@fog2"])

    def test_b_fog_pane_csm_runs_the_csm_froxel_source(self):
        code, lines, document, out = self.plan("fog-pane-csm")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# fog-pane-csm: active (ticket 17, gate FOG-1)", lines)
        plan = document["plan"]
        self.assertNotIn("capture", plan["fog-pane-csm"])
        for name, text in self.texts(plan, CSM_NEEDS).items():
            folder = f16_check.key_dir(out, name)
            for part in ("--rt off --shadows csm --lighting legacy", "--fog on", "--fog-homogeneous", "--debug-lighting 1", "--frames 128",
                         f"--volume-oracle {folder}/oracle ", f"--export-fog {folder}/fog "):
                self.assertIn(part, text, (name, part))
            self.assertNotIn("--rt on", text, name)
            self.assertNotIn("--lighting brute", text, name)

    def test_b_fog_pane_400_has_no_fog_and_no_export(self):
        code, lines, document, out = self.plan("fog-pane-400")
        self.assertEqual(code, 0, self.stderr)
        plan = document["plan"]
        self.assertNotIn("capture", plan["fog-pane-400"])
        for name, text in self.texts(plan, AP_NEEDS).items():
            self.assertIn("--fog off", text, name)
            self.assertIn("--atmosphere on", text, name)
            self.assertIn("--start-hour " + ("12" if name.endswith("@h12") else "7") + " ", text, name)
            self.assertNotIn("--export-fog", text, name)
            self.assertNotIn("--volume-oracle", text, name)
        self.assertEqual(plan["fog-pane-400/opaque=1@h7"]["scene"], "fog-pane-400/opaque=1")


# --- (c) folder_extra --------------------------------------------------------------------------------------------------------------------
class FolderExtra(unittest.TestCase):
    @staticmethod
    def spec(folder_extra, extra=None):
        spec = {"gate": None, "kind": "support", "owner": "99", "threshold": None, "controls": [], "scene": "oit-backdrop", "gated": False,
                "folder_extra": folder_extra}
        if extra is not None:
            spec["extra"] = extra
        return spec

    def test_c_validate_key_refuses_escaping_and_misplaced_values(self):
        for bad in (["--export-fog", "../x"], ["--export-fog", "/tmp/x"], ["fog"], ["--export-fog", "a/../x"], ["--export-fog", None], "fog",
                    ["--export-fog", ""]):
            with self.subTest(bad=bad), self.assertRaises(f16_check.RegistryError):
                f16_check.validate_key("k", self.spec(bad), "99", f16_check.THRESHOLDS)
        f16_check.validate_key("k", self.spec(["--volume-oracle", "oracle", "--export-fog", "fog"]), "99", f16_check.THRESHOLDS)  # accepted
        f16_check.validate_key("k", self.spec(["--export-fog", "a/b"]), "99", f16_check.THRESHOLDS)  # a nested relative path is accepted

    def test_c_capture_command_holds_the_option_once_inside_the_folder(self):
        command = f16_check.capture_command(BIN, self.spec(["--export-fog", "fog"], extra=["--export-fog", "a"]), "/o/key")
        self.assertEqual(command.count("--export-fog"), 1)
        self.assertEqual(command[command.index("--export-fog") + 1], "/o/key/fog")
        # The folder tokens come after the command-line extras: the folder path wins; a key without folder_extra keeps its own value.
        command = f16_check.capture_command(BIN, self.spec(["--export-fog", "fog"]), "/o/key", extras=["--export-fog", "cli"])
        self.assertEqual(command[command.index("--export-fog") + 1], "/o/key/fog")
        plain = {k: v for k, v in self.spec(["--export-fog", "fog"], extra=["--export-fog", "a"]).items() if k != "folder_extra"}
        command = f16_check.capture_command(BIN, plain, "/o/key")
        self.assertEqual(command[command.index("--export-fog") + 1], "a")
        # Two options of FOG_FOLDER land before --capture-linear, in order.
        command = f16_check.capture_command(BIN, self.spec(FOG_FOLDER), "/o/key")
        at = command.index("--volume-oracle")
        self.assertEqual(command[at:at + 5], ["--volume-oracle", "/o/key/oracle", "--export-fog", "/o/key/fog", "--capture-linear"])


# --- (d) the closed forms on a synthetic export ----------------------------------------------------------------------------------------
GRID, SIZE, NEAR, FAR = (4, 3, 8), (12, 9), 0.1, 100.0
POSITION, YAW, FOV = (0.5, 1.5, 2.0), 20.0, 50.0
SIGMA, SOURCE = 0.02, (1.0, 2.0, 3.0)


class ClosedForms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.export, cls.cos = build_export(GRID, SIZE, NEAR, FAR, POSITION, YAW, FOV, SIGMA, SOURCE)

    def closed_form(self, cx, cy, depth):
        """The homogeneous medium along the ray of column (cx, cy) to view depth `depth`: T = exp(-sigma s), L = J (1 - T) / sigma."""
        t = math.exp(-SIGMA * depth / self.cos[cy, cx])
        return np.asarray(SOURCE) * (1.0 - t) / SIGMA, t

    def test_d_prefix_at_a_slice_boundary_is_the_record_of_the_previous_slice(self):
        for z in range(1, GRID[2]):
            depth = NEAR * (FAR / NEAR) ** (z / GRID[2])
            for cy in range(GRID[1]):
                for cx in range(GRID[0]):
                    L, T = ref.fog_prefix(self.export, cx, cy, depth)
                    record = self.export["integrated"][z - 1, cy, cx]
                    np.testing.assert_allclose(L, record[:3], rtol=1e-12, atol=0.0, err_msg=str((z, cx, cy)))
                    self.assertAlmostEqual(float(T), float(record[3]), delta=1e-12, msg=str((z, cx, cy)))

    def test_d_prefix_inside_a_slice_is_the_homogeneous_closed_form(self):
        # The records integrate from the camera, so T = exp(-sigma d / viewCos) holds from the second slice on (slice 1 starts at
        # 0.1 * 1000^(1/8) = 0.237 m); the first slice starts at `near` (the next test).
        for depth in (0.5, 1.7, 7.0, 33.3, 99.0):
            for cy in range(GRID[1]):
                for cx in range(GRID[0]):
                    L, T = ref.fog_prefix(self.export, cx, cy, depth)
                    expected_l, expected_t = self.closed_form(cx, cy, depth)
                    np.testing.assert_allclose(L, expected_l, rtol=1e-9, atol=0.0, err_msg=str((depth, cx, cy)))
                    self.assertAlmostEqual(float(T) / expected_t, 1.0, delta=1e-9, msg=str((depth, cx, cy)))
        # Control: another extinction is not the closed form of this export.
        L, _ = ref.fog_prefix(self.export, 1, 1, 7.0)
        self.assertFalse(np.allclose(L, np.asarray(SOURCE) * (1.0 - math.exp(-2.0 * SIGMA * 7.0 / self.cos[1, 1])) / (2.0 * SIGMA), rtol=1e-3))

    def test_d_prefix_in_the_first_slice_starts_at_near(self):
        # Decision 05 / fogPrefix: nothing is integrated before `near` (L = 0, T = 1 there), so the first slice holds s = (d - near) / viewCos.
        for depth in (0.15, 0.2):
            for cy in range(GRID[1]):
                for cx in range(GRID[0]):
                    L, T = ref.fog_prefix(self.export, cx, cy, depth)
                    t = math.exp(-SIGMA * (depth - NEAR) / self.cos[cy, cx])
                    np.testing.assert_allclose(L, np.asarray(SOURCE) * (1.0 - t) / SIGMA, rtol=1e-9, atol=0.0, err_msg=str((depth, cx, cy)))
                    self.assertAlmostEqual(float(T) / t, 1.0, delta=1e-9, msg=str((depth, cx, cy)))
        # Control: the camera-origin closed form is not the first slice's value.
        L, _ = ref.fog_prefix(self.export, 1, 1, 0.15)
        self.assertFalse(np.allclose(L, self.closed_form(1, 1, 0.15)[0], rtol=1e-3))

    def test_d_prefix_below_near_is_empty(self):
        for depth in (0.05, NEAR):
            L, T = ref.fog_prefix(self.export, 2, 1, depth)
            self.assertEqual(L.tolist(), [0.0, 0.0, 0.0])
            self.assertEqual(float(T), 1.0)

    def test_d_lookup_at_a_column_centre_is_that_columns_prefix(self):
        for depth in (0.5, 7.0, 60.0):
            L, T = ref.fog_lookup(self.export, 1, 1, depth)  # coordinate (0, 0): weights 1, 0, 0, 0
            expected_l, expected_t = self.closed_form(0, 0, depth)
            np.testing.assert_allclose(L, expected_l, rtol=1e-9, atol=0.0, err_msg=str(depth))
            self.assertAlmostEqual(float(T) / expected_t, 1.0, delta=1e-9, msg=str(depth))

    def test_d_lookup_at_a_four_column_corner_is_the_mean_of_the_four(self):
        for depth in (0.5, 7.0, 60.0):
            L, T = ref.fog_lookup(self.export, 2.5, 2.5, depth)  # float pixel: coordinate (0.5, 0.5), weights 0.25 each
            columns = [self.closed_form(cx, cy, depth) for cy in (0, 1) for cx in (0, 1)]
            np.testing.assert_allclose(L, sum(l for l, _ in columns) * 0.25, rtol=1e-9, atol=0.0, err_msg=str(depth))
            self.assertAlmostEqual(float(T) / (sum(t for _, t in columns) * 0.25), 1.0, delta=1e-9, msg=str(depth))

    def test_d_lookup_takes_arrays_clamps_the_border_and_is_empty_below_near(self):
        px, py = np.array([1.0, 2.5, 11.0]), np.array([1.0, 2.5, 8.0])
        L, T = ref.fog_lookup(self.export, px, py, 7.0)
        self.assertEqual((L.shape, T.shape), ((3, 3), (3,)))
        single, _ = ref.fog_lookup(self.export, 2.5, 2.5, 7.0)
        np.testing.assert_allclose(L[1], single, rtol=1e-12)
        last, _ = self.closed_form(3, 2, 7.0)  # the last pixel (11, 8): its coordinate (3.33, 2.33) has the next column beyond the grid: clamped to (3, 2)
        np.testing.assert_allclose(L[2], last, rtol=1e-9, atol=0.0)
        L0, T0 = ref.fog_lookup(self.export, 1, 1, 0.05)
        self.assertEqual((L0.tolist(), float(T0)), ([0.0, 0.0, 0.0], 1.0))
        # Control: a pixel between the column centres is not either column's prefix.
        between, _ = ref.fog_lookup(self.export, 2, 1, 7.0)
        self.assertFalse(np.allclose(between, self.closed_form(0, 0, 7.0)[0], rtol=1e-9))
        self.assertFalse(np.allclose(between, self.closed_form(1, 0, 7.0)[0], rtol=1e-9))

    def test_d_view_cos_and_pixel_rays_follow_the_camera(self):
        rays = ref.fog_pixel_rays(self.export["params"])
        self.assertEqual(rays.shape, (SIZE[1], SIZE[0], 3))
        np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1.0, rtol=1e-12)
        cos = ref.fog_view_cos(self.export["params"], rays)
        camera = pinhole(POSITION, YAW, FOV, SIZE[0], SIZE[1])
        expected = np.array([[float(cell_ray(x, y, SIZE[0], SIZE[1], camera, FOV, SIZE[0] / SIZE[1]) @ camera[2])
                              for x in range(SIZE[0])] for y in range(SIZE[1])])  # the ray through the centre of render pixel (x, y)
        np.testing.assert_allclose(cos, expected, rtol=1e-12)
        # The rays through a grid of the render size equal the column rays of a grid of the same extent.
        grid_rays = ref.fog_pixel_rays(self.export["params"], GRID[0], GRID[1])
        self.assertEqual(grid_rays.shape, (GRID[1], GRID[0], 3))
        cos_grid = ref.fog_view_cos(self.export["params"], grid_rays)
        np.testing.assert_allclose(cos_grid, self.cos, rtol=1e-12)


class ReadExport(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-17-export-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.export, _ = build_export(GRID, SIZE, NEAR, FAR, POSITION, YAW, FOV, SIGMA, SOURCE)

    def test_d_the_three_files_round_trip_rounded_to_float32(self):
        write_export(self.tmp, self.export)
        read = ref.read_fog_export(self.tmp)
        self.assertEqual(read["params"]["gridX"], GRID[0])
        self.assertEqual(read["params"]["frame"], 127)
        self.assertEqual(read["integrated"].shape, (GRID[2], GRID[1], GRID[0], 4))
        self.assertEqual(read["source"].shape, (GRID[2], GRID[1], GRID[0], 3))
        self.assertEqual(read["extinction"].shape, (GRID[2], GRID[1], GRID[0]))
        self.assertEqual(read["integrated"].dtype, np.float64)
        np.testing.assert_array_equal(read["integrated"], self.export["integrated"].astype("<f4").astype(np.float64))
        np.testing.assert_array_equal(read["source"], self.export["source"].astype("<f4").astype(np.float64))
        np.testing.assert_array_equal(read["extinction"], self.export["extinction"].astype("<f4").astype(np.float64))

    def test_d_a_wrong_schema_stride_or_size_is_refused(self):
        write_export(self.tmp, self.export)
        ref.read_fog_export(self.tmp)  # control: the untouched export reads
        for edit in ({"schema": "phos.f16-fog-export.v2"}, {"integratedStride": 20}, {"cellStride": 40}):
            with self.subTest(edit=edit):
                write_export(self.tmp, self.export, params={**self.export["params"], **edit})
                with self.assertRaises(ValueError):
                    ref.read_fog_export(self.tmp)
        write_export(self.tmp, self.export)
        cells = (self.tmp / "cells.bin").read_bytes()
        (self.tmp / "cells.bin").write_bytes(cells[:-48])  # one record short
        with self.assertRaises(ValueError):
            ref.read_fog_export(self.tmp)
        write_export(self.tmp, self.export)
        integrated = (self.tmp / "integrated.bin").read_bytes()
        (self.tmp / "integrated.bin").write_bytes(integrated[:-16])
        with self.assertRaises(ValueError):
            ref.read_fog_export(self.tmp)


# --- (e) the pane masks of the analytic camera -----------------------------------------------------------------------------------------
class Masks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = ref.fog_camera_params(1280, 720)
        cls.masks = ref.fog_pane_masks(cls.params)
        cls.far = ref.fog_pane_masks(cls.params, ref.FOG_PANE_400)

    def test_e_mask_and_roi_pixel_counts(self):
        for name, mask_pixels, roi_pixels in (("A", 58344, 57846), ("B", 36105, 36105)):
            mask, roi, _ = self.masks[name]
            self.assertAlmostEqual(int(mask.sum()), mask_pixels, delta=30, msg=name)
            self.assertAlmostEqual(int(roi.sum()), roi_pixels, delta=30, msg=name)
        mask, roi, _ = self.far["far"]
        self.assertAlmostEqual(int(mask.sum()), 17672, delta=30)
        self.assertAlmostEqual(int(roi.sum()), 17112, delta=30)
        for name, kept in (("A", 0.9915), ("B", 1.0)):
            mask, roi, _ = self.masks[name]
            self.assertAlmostEqual(roi.sum() / mask.sum(), kept, delta=0.001, msg=name)
        self.assertAlmostEqual(self.far["far"][1].sum() / self.far["far"][0].sum(), 0.9683, delta=0.001)

    def test_e_roi_is_a_subset_and_masks_are_disjoint(self):
        for table in (self.masks, self.far):
            for name, (mask, roi, t) in table.items():
                self.assertTrue(bool(np.all(mask[roi])), name)
                self.assertEqual(mask.shape, (720, 1280))
                self.assertEqual(t.shape, (720, 1280))
                self.assertTrue(bool(np.all(t[mask] > 0.0)), name)
                self.assertTrue(bool(np.all(t[~mask] == 0.0)), name)
        self.assertFalse(bool(np.any(self.masks["A"][0] & self.masks["B"][0])))

    def test_e_the_pane_centres_project_where_the_brief_says(self):
        for (name, centre, _), (column, row, distance) in zip(ref.FOG_PANES, ((421.76, 303.88, 21.2659), (868.63, 294.53, 64.2160))):
            ray = ref.fog_rays_at(self.params, column, row, 1280, 720)  # continuous pixel coordinates, corner (0, 0) at the top left
            t = (centre[2] - 0.0) / ray[2]  # the camera is at (0, 1.7, 0)
            self.assertAlmostEqual(float(t), distance, delta=1e-3, msg=name)
            pixel = 2.0 * math.tan(math.radians(30.0)) * abs(centre[2]) / 720.0  # metres per pixel at the pane's depth
            self.assertLess(abs(float(t * ray[0]) - centre[0]), 0.01 * pixel, name)
            self.assertLess(abs(float(1.7 + t * ray[1]) - centre[1]), 0.01 * pixel, name)

    def test_e_a_smaller_pane_has_fewer_pixels(self):
        half = ref.fog_pane_masks(self.params, (("A", (-7.0, 3.5, -20.0), (2.5, 1.5)),))
        self.assertLess(int(half["A"][0].sum()), 0.3 * 58344)
        self.assertGreater(int(half["A"][0].sum()), 0.2 * 58344)


# --- the error metrics -----------------------------------------------------------------------------------------------------------------
class ErrorMetrics(unittest.TestCase):
    thresholds = ref.load_thresholds()

    def test_p99_and_mean_of_the_relative_error_over_the_roi(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[:, :] = True
        roi = mask.copy()
        reference = np.full((10, 10, 3), 0.5)
        candidate = reference * (1.0 + (np.arange(100).reshape(10, 10, 1) / 1000.0))  # e = i / 1000 on pixel i
        result = ref.fog_pane_error(candidate, reference, {"A": (mask, roi, np.ones((10, 10)))}, self.thresholds)
        pane = result["panes"]["A"]
        self.assertEqual((pane["mask_pixels"], pane["roi_pixels"], pane["kept_fraction"], pane["void"]), (100, 100, 1.0, False))
        self.assertAlmostEqual(pane["p99"], 0.09801, places=9)  # numpy's linear percentile: 0.098 + 0.01 * 0.001
        self.assertAlmostEqual(pane["mean"], 0.0495, places=9)
        self.assertAlmostEqual(pane["floor"], 0.025, places=9)  # 0.05 of the mean reference luminance 0.5
        self.assertFalse(result["void"])
        self.assertAlmostEqual(result["max_p99"], 0.09801, places=9)  # one pane: the maxima are the pane's values
        self.assertAlmostEqual(result["max_mean"], 0.0495, places=9)
        self.assertIsInstance(pane["mask_pixels"], int)
        self.assertIsInstance(pane["p99"], float)
        self.assertIsInstance(pane["void"], bool)

    def test_a_roi_below_ninety_percent_of_the_mask_or_an_empty_roi_is_void(self):
        mask = np.ones((10, 10), dtype=bool)
        roi = np.zeros((10, 10), dtype=bool)
        roi[:8, :] = True  # 80 of 100
        reference = np.full((10, 10, 3), 0.5)
        result = ref.fog_pane_error(reference, reference, {"A": (mask, roi, np.ones((10, 10)))}, self.thresholds)
        self.assertTrue(result["panes"]["A"]["void"])
        self.assertAlmostEqual(result["panes"]["A"]["kept_fraction"], 0.8, places=12)
        self.assertTrue(result["void"])
        empty = ref.fog_pane_error(reference, reference, {"A": (mask, np.zeros((10, 10), dtype=bool), np.ones((10, 10)))}, self.thresholds)
        self.assertTrue(empty["panes"]["A"]["void"])
        self.assertEqual((empty["panes"]["A"]["p99"], empty["panes"]["A"]["mean"]), (0.0, 0.0))
        # Control: a roi of 90 of 100 is kept.
        roi[:9, :] = True
        kept = ref.fog_pane_error(reference, reference, {"A": (mask, roi, np.ones((10, 10)))}, self.thresholds)
        self.assertFalse(kept["panes"]["A"]["void"])


# --- (f) fog1 and (g) fog2 over synthetic sibling folders ---------------------------------------------------------------------------------
R_GRID, R_SIZE, R_NEAR, R_FAR = (16, 9, 32), (640, 360), 0.5, 200.0
R_POSITION, R_FOV = (0.0, 1.7, 0.0), 60.0
R_SIGMA, R_SOURCE = 0.01, (0.02, 0.02, 0.02)


class Synthetic(Env):
    @classmethod
    def setUpClass(cls):
        cls.export, _ = build_export(R_GRID, R_SIZE, R_NEAR, R_FAR, R_POSITION, 0.0, R_FOV, R_SIGMA, R_SOURCE)
        cls.masks = ref.fog_pane_masks(cls.export["params"])
        width, height = R_SIZE
        ramp = np.linspace(0.25, 0.45, width)[None, :, None]
        cls.background = np.broadcast_to(ramp, (height, width, 3)).astype(np.float32).copy()

    def setUp(self):
        super().setUp()
        self.mod = load_module_17()

    def write(self, out, key, image, export=True, params=None):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        reftests.write_pfm_bytes(folder / "engine.pfm", image)
        if export:
            write_export(folder / "fog", self.export, params=params)
        return folder

    def fogged_at(self, depth, image):
        """The pane pixels `(1 - a) bg + a (C T + L)` with the froxel prefix at one fixed view depth (the control's wrong depth)."""
        out = np.asarray(image, dtype=np.float64).copy()
        for _, (mask, _, _) in self.masks.items():
            rows, cols = np.nonzero(mask)
            L, T = ref.fog_lookup(self.export, cols, rows, depth)
            out[rows, cols] = 0.5 * out[rows, cols] + 0.5 * (np.asarray(PANE_COLOUR) * T[:, None] + L)
        return out.astype(np.float32)


class Fog1Kind(Synthetic):
    def run_kind(self, needs=FOG1_NEEDS, key="fog-pane", black_scale=1.0, control=None, skip=None, pane_params=None):
        out = self.fresh()
        pane = ref.fog1_reference(self.background, self.export, self.masks)
        black = ref.fog1_reference(np.zeros_like(self.background), self.export, self.masks, colour=(0.0, 0.0, 0.0), alpha=1.0) * black_scale
        images = {needs[0]: pane.astype(np.float32), needs[1]: self.background, needs[2]: black.astype(np.float32),
                  needs[3]: self.fogged_at(120.0, self.background) if control is None else control(pane)}
        for need, image in images.items():
            if need != skip:
                self.write(out, need, image, params=pane_params if need == needs[0] else None)
        folder = f16_check.key_dir(out, key)
        return (lambda: self.mod.fog1(None, key, self.registry.keys[key], folder)), folder, out

    def test_f_the_pane_passes_and_the_opaque_depth_control_fails_the_gate(self):
        kind, folder, _ = self.run_kind()
        result = kind()
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["validation"]["ok"])
        self.assertFalse(result["void"])
        for name in ("A", "B"):
            self.assertGreaterEqual(result["panes"][name]["kept_fraction"], 0.9, name)
            self.assertLessEqual(result["panes"][name]["p99"], GATE_P99, name)
        control = result["controls"]["fog-opaque-depth"]
        self.assertTrue(control["fails_gate"])
        self.assertGreater(max(control["p99"].values()), GATE_P99)
        self.assertTrue((folder / "evaluation.json").is_file())
        json.loads((folder / "evaluation.json").read_text())

    def test_f_the_csm_key_is_judged_the_same_way(self):
        kind, folder, _ = self.run_kind(needs=CSM_NEEDS, key="fog-pane-csm")
        result = kind()
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["fog-opaque-depth"]["fails_gate"])

    def test_f_a_black_capture_one_percent_off_voids_the_run(self):
        kind, folder, _ = self.run_kind(black_scale=1.01)
        with self.assertRaises(RuntimeError) as caught:
            kind()
        self.assertIn("validation", str(caught.exception))
        document = json.loads((folder / "evaluation.json").read_text())
        self.assertTrue(document["void"])
        self.assertFalse(document["validation"]["ok"])
        self.assertFalse(document["pass"])

    def test_f_a_missing_capture_names_the_key_to_select(self):
        kind, _, _ = self.run_kind(skip="fog-pane-black@fog")
        result = kind()
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("missing "), result)
        self.assertIn("select fog-pane-black@fog", result["reason"])

    def test_f_a_missing_export_names_the_file_and_the_key_to_select(self):
        kind, folder, out = self.run_kind()
        shutil.rmtree(f16_check.key_dir(out, "fog-pane-black@fog") / "fog")
        result = kind()
        self.assertFalse(result["pass"])
        self.assertIn("fog/params.json", result["reason"])
        self.assertIn("select fog-pane-black@fog", result["reason"])

    def test_f_an_export_of_another_frame_is_an_invalid_run(self):
        kind, _, _ = self.run_kind(pane_params={**self.export["params"], "frame": 126})
        with self.assertRaises(RuntimeError) as caught:
            kind()
        self.assertIn("126", str(caught.exception))
        self.assertIn("fog-pane@fog", str(caught.exception))

    def test_f_a_control_equal_to_the_candidate_blocks_the_run(self):
        kind, _, _ = self.run_kind(control=lambda pane: pane.astype(np.float32))
        result = kind()
        self.assertTrue(result["pass"])
        self.assertFalse(result["controls"]["fog-opaque-depth"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_f_a_pane_fogged_at_the_opaque_depth_fails_the_gate(self):
        out = self.fresh()
        wrong = self.fogged_at(120.0, self.background)
        black = ref.fog1_reference(np.zeros_like(self.background), self.export, self.masks, colour=(0.0, 0.0, 0.0), alpha=1.0)
        images = {FOG1_NEEDS[0]: wrong, FOG1_NEEDS[1]: self.background, FOG1_NEEDS[2]: black.astype(np.float32), FOG1_NEEDS[3]: wrong}
        for need, image in images.items():
            self.write(out, need, image)
        folder = f16_check.key_dir(out, "fog-pane")
        result = self.mod.fog1(None, "fog-pane", self.registry.keys["fog-pane"], folder)
        self.assertFalse(result["pass"])
        self.assertIn("FOG-1", result["reason"])
        self.assertGreater(result["max_p99"], GATE_P99)


class Fog2Kind(Synthetic):
    SIGMA2, J2 = 0.01, (0.02, 0.02, 0.02)

    def oracle(self, frame=127, extinction=True):
        settings = {"fixture_source": list(self.J2)}
        if extinction:
            settings["fixture_extinction_m_inv"] = self.SIGMA2
        return {"frame": frame, "view": 0, "settings": settings}

    def run_kind(self, oracle=None, oracle_path=ORACLE, pane_params=None, skip=None):
        out = self.fresh()
        oracle = self.oracle() if oracle is None else oracle
        candidate = ref.fog2_reference(self.background, self.export["params"], self.oracle(), self.masks)
        pane = self.write(out, "fog-pane@fog", candidate.astype(np.float32), params=pane_params)
        if skip != "fog-pane-bg@fog":
            self.write(out, "fog-pane-bg@fog", self.background)
        if oracle_path is not None:
            path = pane / oracle_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(oracle))
        folder = f16_check.key_dir(out, "fog-pane@fog2")
        return (lambda: self.mod.fog2(None, "fog-pane@fog2", self.registry.keys["fog-pane@fog2"], folder)), folder, out

    def test_g_the_pane_passes_and_the_doubled_extinction_control_fails_the_gate(self):
        kind, folder, _ = self.run_kind()
        result = kind()
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["void"])
        for name in ("A", "B"):
            # Brief 17b B6 (g) types 1e-12.  BLOCKED: the captures are float32 PFMs, so a reference computed in float64 differs by their rounding
            # (relative 2^-24 = 6e-8): the mean is 1.14e-8 on pane A.  The brief's number is kept as typed until the orchestrator decides.
            self.assertLess(result["panes"][name]["mean"], 1e-12, name)
        control = result["controls"]["extinction-doubled"]
        self.assertTrue(control["fails_gate"])
        self.assertGreater(control["mean"]["B"], GATE_MEAN)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_g_the_transmittance_at_pane_b_centre_and_with_the_extinction_doubled(self):
        masks = ref.fog_pane_masks(self.export["params"])
        mask, _, t = masks["B"]
        rows, cols = np.nonzero(mask)
        nearest = int(np.argmin(np.abs(cols - 868.63 * 0.5 + 0.0) + np.abs(rows - 294.53 * 0.5)))  # the pane-B pixel next to the centre at half size
        row, col = int(rows[nearest]), int(cols[nearest])
        self.assertAlmostEqual(float(t[row, col]), 64.2160, delta=0.1)  # the ray distance at the centre (brief 17b B6 (e)), a pixel away
        oracle = {"settings": {"fixture_extinction_m_inv": 0.01, "fixture_source": [0.0, 0.0, 0.0]}}  # no in-scattering: the pane shows C T
        for scale, expected in ((1.0, 0.5262), (2.0, 0.2768)):  # T at s = 64.216 m (brief 17b B6 (g))
            image = ref.fog2_reference(np.zeros_like(self.background), self.export["params"], oracle, masks, colour=(1.0, 1.0, 1.0), alpha=1.0,
                                       extinction_scale=scale)
            self.assertAlmostEqual(float(image[row, col, 0]), expected, delta=2e-3, msg=str(scale))

    def test_g_an_export_or_oracle_of_another_frame_is_an_invalid_run(self):
        kind, _, _ = self.run_kind(pane_params={**self.export["params"], "frame": 126})
        with self.assertRaises(RuntimeError) as caught:
            kind()
        self.assertIn("126", str(caught.exception))
        kind, _, _ = self.run_kind(oracle=self.oracle(frame=126))
        with self.assertRaises(RuntimeError) as caught:
            kind()
        self.assertIn("126", str(caught.exception))

    def test_g_an_oracle_without_the_extinction_is_an_invalid_run(self):
        kind, _, _ = self.run_kind(oracle=self.oracle(extinction=False))
        with self.assertRaises(RuntimeError) as caught:
            kind()
        self.assertIn("fixture_extinction_m_inv", str(caught.exception))

    def test_g_an_oracle_at_the_tickets_path_is_an_invalid_run_naming_the_directory_file(self):
        kind, _, _ = self.run_kind(oracle_path="oracle.json")
        with self.assertRaises(RuntimeError) as caught:
            kind()
        self.assertIn("oracle/frame-000127-view-0.json", str(caught.exception))
        self.assertIn("select fog-pane@fog", str(caught.exception))

    def test_g_a_missing_background_names_the_key_to_select(self):
        kind, _, _ = self.run_kind(skip="fog-pane-bg@fog")
        result = kind()
        self.assertFalse(result["pass"])
        self.assertIn("select fog-pane-bg@fog", result["reason"])


# --- the fog-pane-400 report ---------------------------------------------------------------------------------------------------------------
class ApReport(Env):
    def test_j_the_omitted_term_is_reported_per_hour(self):
        mod = load_module_17()
        width, height = 640, 360
        masks = ref.fog_pane_masks(ref.fog_camera_params(width, height), ref.FOG_PANE_400, width, height)
        _, roi, _ = masks["far"]
        self.assertGreater(int(roi.sum()), 1000)
        out = self.fresh()
        colour = np.asarray(PANE_COLOUR, dtype=np.float32)

        def write(key, shift):
            image = np.full((height, width, 3), 0.1, dtype=np.float32)
            image[roi] = colour + np.float32(shift)  # a shift of every channel moves the luminance by the same amount (the weights sum to 1)
            folder = f16_check.key_dir(out, key)
            folder.mkdir(parents=True, exist_ok=True)
            reftests.write_pfm_bytes(folder / "engine.pfm", image)

        for hour, shift in (("h12", 0.02), ("h7", 0.04)):
            write(f"fog-pane-400@{hour}", 0.0)
            write(f"fog-pane-400/opaque=1@{hour}", shift)
        folder = f16_check.key_dir(out, "fog-pane-400")
        result = mod.fog_ap_report(None, "fog-pane-400", self.registry.keys["fog-pane-400"], folder)
        self.assertTrue(result["pass"])  # report only
        for hour, omitted in (("12", 0.01), ("7", 0.02)):  # alpha 0.5 times the luminance shift
            row = result["hours"][hour]
            self.assertAlmostEqual(row["mean"], omitted, delta=2e-6, msg=hour)
            self.assertAlmostEqual(row["max"], omitted, delta=2e-6, msg=hour)
            self.assertAlmostEqual(row["mean_relative"], omitted / PANE_COLOUR_LUMINANCE, delta=1e-5, msg=hour)
            self.assertAlmostEqual(row["max_relative"], omitted / PANE_COLOUR_LUMINANCE, delta=1e-5, msg=hour)
        self.assertAlmostEqual(result["kept_fraction"], roi.sum() / masks["far"][0].sum(), delta=1e-9)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_j_a_missing_capture_names_the_key_to_select(self):
        mod = load_module_17()
        out = self.fresh()
        folder = f16_check.key_dir(out, "fog-pane-400")
        result = mod.fog_ap_report(None, "fog-pane-400", self.registry.keys["fog-pane-400"], folder)
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("missing "), result)
        self.assertIn("select fog-pane-400@h12", result["reason"])


# --- the `fog` command line ----------------------------------------------------------------------------------------------------------------
class CommandLine(Synthetic):
    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = ref.main(["fog", *map(str, args)])
        return code, stdout.getvalue(), stderr.getvalue()

    def files(self):
        out = self.fresh()
        pane = ref.fog1_reference(self.background, self.export, self.masks).astype(np.float32)
        black = ref.fog1_reference(np.zeros_like(self.background), self.export, self.masks, colour=(0.0, 0.0, 0.0), alpha=1.0).astype(np.float32)
        out.mkdir(parents=True, exist_ok=True)
        for name, image in (("pane", pane), ("bg", self.background), ("black", black)):
            reftests.write_pfm_bytes(out / f"{name}.pfm", image)
        write_export(out / "export", self.export)
        write_export(out / "black-export", self.export)
        return out

    def test_the_export_model_prints_the_errors_and_writes_fog_json(self):
        out = self.files()
        code, stdout, stderr = self.run_cli("--candidate", out / "pane.pfm", "--background", out / "bg.pfm", "--export", out / "export", "--black",
                                            out / "black.pfm", "--black-export", out / "black-export", "--out", out / "res")
        self.assertEqual(code, 0, stderr)
        document = json.loads(stdout)
        self.assertEqual(json.loads((out / "res" / "fog.json").read_text()), document)
        self.assertFalse(document["error"]["void"])
        self.assertLess(document["error"]["max_p99"], GATE_P99)
        self.assertTrue(document["validation"]["ok"])
        # Control: a candidate that is the background alone (no pane) misses the closed form by far more than the gate.
        code, stdout, stderr = self.run_cli("--candidate", out / "bg.pfm", "--background", out / "bg.pfm", "--export", out / "export")
        self.assertEqual(code, 0, stderr)
        self.assertGreater(json.loads(stdout)["error"]["max_p99"], GATE_P99)
        self.assertNotIn("validation", json.loads(stdout))

    def test_the_homogeneous_model_needs_an_oracle(self):
        out = self.files()
        code, _, stderr = self.run_cli("--candidate", out / "pane.pfm", "--background", out / "bg.pfm", "--export", out / "export", "--model", "homogeneous")
        self.assertEqual(code, 2)
        self.assertIn("--oracle", stderr)
        oracle = out / "oracle.json"
        oracle.write_text(json.dumps({"settings": {"fixture_extinction_m_inv": 0.01, "fixture_source": [0.02, 0.02, 0.02]}}))
        code, stdout, stderr = self.run_cli("--candidate", out / "pane.pfm", "--background", out / "bg.pfm", "--export", out / "export", "--model", "homogeneous",
                                            "--oracle", oracle)
        self.assertEqual(code, 0, stderr)
        plain = json.loads(stdout)["error"]["max_mean"]
        code, stdout, _ = self.run_cli("--candidate", out / "pane.pfm", "--background", out / "bg.pfm", "--export", out / "export", "--model", "homogeneous",
                                       "--oracle", oracle, "--extinction-scale", 2.0)
        self.assertEqual(code, 0)
        self.assertGreater(json.loads(stdout)["error"]["max_mean"], plain)

    def test_a_black_capture_without_its_export_is_a_usage_error(self):
        out = self.files()
        code, _, stderr = self.run_cli("--candidate", out / "pane.pfm", "--background", out / "bg.pfm", "--export", out / "export", "--black", out / "black.pfm")
        self.assertEqual(code, 2)
        self.assertIn("--black-export", stderr)


# --- (h) the module text ------------------------------------------------------------------------------------------------------------------
class ModuleText(unittest.TestCase):
    def test_h_sixteen_key_lines_and_stdlib_imports(self):
        text = (KEYS_DIR / "17.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 16)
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
        self.assertNotIn("f16_reference", imported)


if __name__ == "__main__":
    unittest.main(verbosity=1)
