#!/usr/bin/env python3
"""F16 ticket 41 (brief 41b): tests of tools/f16_decal_attach.py (the backend of the DEC-8 / DEC-9 keys and of the DEC-2 / DEC-3 rows of
ticket 41), of the attached / ordered decal reference of tools/f16_reference.py and of the key module tools/f16_keys/41.py.

The plan cases compare every run of every rig with command lines typed below from the brief (the base command, the U and R mode
strings, the extras of each run); the reference cases build a synthetic snapshot of the fixture from the closed form of the ticket (typed
in this file) and never re-run the tool's formula; the judge and end-to-end cases run `main` in process against a `fake-renderer`
shell script (a temporary folder, no GPU, no lock, the wrapper is never run) that prints exactly the forms the engine prints
(src/renderer/decal_mask.cpp:205-209 and :273-276, src/app/engine_f16_decals.cpp:71-72, src/app/engine.cpp:2094); the key-module
cases load the real key folder.

Run offline (also `ctest -R f16_decal_attach_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_decal_attach.py [Class ...]
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_decal_attach as attach  # noqa: E402
import f16_decal_check as dc  # noqa: E402
import f16_reference as ref  # noqa: E402

# --- literals typed from the brief and from ticket 41 -------------------------------------------------------------------------------
BASE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --resolution 1280x720 "
        "--frames 128 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen")
BASE_TIMING = BASE.replace(" --no-gpu-timing", "")
MODE_U = "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off"
MODE_R = "--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off"
MODES = {"U": MODE_U, "R": MODE_R}
BINARY, OUT = pathlib.Path("/fake/phosphor-binary"), pathlib.Path("/fake/out")
GUIDES = ["guide-albedo", "guide-normal", "guide-material", "guide-emission"]
CHECK = "--debug-decals 1"
APPLE9 = "--force-family apple9"
TEMPORAL = "--post --upscaler temporal"
ATTACHED, HIER, MIRRORED, AWAY = "decal-attached", "decal-attached-hier", "decal-attached-mirrored", "decal-attached-away"
UNLIT, AWAY_UNLIT = "decal-attached-unlit", "decal-attached-away-unlit"
ORPHAN, REUSE = "decal-attached-orphan", "decal-attached-orphan-reuse"


def check(condition, message):
    """An explicit AssertionError (the plan helpers must fail the same way under any interpreter flag)."""
    if not condition:
        raise AssertionError(message)


def literal(name, scene, signal, mode, extras="", snap=False, frame=127, timing=False):
    """The command of a run, typed from the brief (the binary included)."""
    base = BASE_TIMING if timing else BASE
    command = [str(BINARY)] + base.format(scene=scene).split() + MODES[mode].split() + extras.split() + [
        "--capture-linear", f"{OUT}/{name}.pfm", "--capture-linear-frame", str(frame), "--capture-linear-signal", signal]
    if snap:
        command += ["--export-reference", f"{OUT}/{name}-snap", "--export-reference-frame", str(frame)]
    return command + ["--report", f"{OUT}/{name}.json"]


def row(name, scene, signal, extras="", snap=False, frame=127, mode="R"):
    return {"name": name, "scene": scene, "signal": signal, "extras": extras, "snap": snap, "frame": frame, "mode": mode}


def albedo(name, scene, extras="", snap=False):
    return row(name, scene, "guide-albedo", extras, snap)


def outside_rows():
    rows = []
    for signal in GUIDES + ["resolve-normal"]:
        rows.append(row(f"FP-{signal}", ATTACHED, signal, snap=signal == "guide-albedo"))
        rows.append(row(f"AW-{signal}", AWAY, signal))
    return rows


def orphan_rows(scene):
    rows = []
    for signal in GUIDES + ["resolve-normal"]:
        extras = f"--export-reference {OUT}/SU-guide-albedo-snap59 --export-reference-frame 59" if signal == "guide-albedo" else ""
        rows.append(row(f"SU-{signal}", scene, signal, extras, frame=70))
        rows.append(row(f"TW-{signal}", AWAY, signal, snap=signal == "guide-albedo", frame=70))
    return rows


EXPECTED = {  # rig -> (plain runs, control -> runs); every run typed from the brief item 2 (c)
    "attach": ([albedo("AT-guide-albedo", ATTACHED, snap=True), albedo("AH-guide-albedo", HIER, snap=True),
                albedo("AM-guide-albedo", MIRRORED, snap=True), albedo("AW-guide-albedo", AWAY)],
               {"attach": [albedo("AT-guide-albedo-corrupt", ATTACHED, "--debug-decals-corrupt attach", True), albedo("AW-guide-albedo", AWAY)]}),
    "order": ([albedo(f"OR-o{k}", f"decal-order-o{k}") for k in range(7)],
              {"order": [albedo("OR-o0", "decal-order-o0", snap=True), albedo("OR-o1-corrupt", "decal-order-o1", "--debug-decals-corrupt order")]}),
    "attached-footprint": ([r for tag, scene in (("AT", ATTACHED), ("AH", HIER), ("AM", MIRRORED))
                            for r in (albedo(f"{tag}-guide-albedo", scene, snap=True), row(f"{tag}-shadow-position", scene, "shadow-position"))],
                           {"box-scaled": [albedo("AT-guide-albedo", ATTACHED, snap=True)]}),
    "order-footprint": ([albedo("OF-guide-albedo", "decal-order", snap=True), row("OF-guide-material", "decal-order", "guide-material")],
                        {"box-scaled": [albedo("OF-guide-albedo", "decal-order", snap=True)]}),
    "attached-outside": (outside_rows(), {"identity": [albedo("FP-guide-albedo", ATTACHED), albedo("AW-guide-albedo", AWAY)]}),
    "attached-outside-unlit": ([row("FP-hdr", UNLIT, "hdr", snap=True, mode="U"), row("AW-hdr", AWAY_UNLIT, "hdr", mode="U")], {}),
    "swapped": ([albedo("SW-guide-albedo", "decal-order-swapped", snap=True), row("SW-guide-material", "decal-order-swapped", "guide-material")], {}),
    "rows": ([albedo("RW-attached", ATTACHED, CHECK), albedo("RW-hier", HIER, CHECK)],
             {"mask": [albedo("RW-mask", ATTACHED, CHECK + " --debug-decals-corrupt mask")]}),
    "orphan": (orphan_rows(ORPHAN), {}),
    "orphan-reuse": (orphan_rows(REUSE), {}),
    "apple9": ([albedo("AT-guide-albedo", ATTACHED, snap=True), albedo("AT-guide-albedo-apple9", ATTACHED, APPLE9),
                row("AT-guide-material", ATTACHED, "guide-material"), row("AT-guide-material-apple9", ATTACHED, "guide-material", APPLE9),
                row("U-hdr", UNLIT, "hdr", mode="U"), row("U-hdr-apple9", UNLIT, "hdr", APPLE9, mode="U")], {}),
    "async": ([albedo("AT-plain", ATTACHED, CHECK), albedo("AT-async", ATTACHED, CHECK + " --debug-async-compute")], {}),
    "transients": ([albedo("AT-plain", ATTACHED, CHECK), albedo("AT-transients", ATTACHED, CHECK + " --debug-graph-transients")], {}),
    "temporal": ([row("FP-hdr", UNLIT, "hdr", TEMPORAL, mode="U"), row("AW-hdr", AWAY_UNLIT, "hdr", TEMPORAL, mode="U"),
                  row("FP-reactive", UNLIT, "reactive", TEMPORAL, mode="U"), row("AW-reactive", AWAY_UNLIT, "reactive", TEMPORAL, mode="U")], {}),
}
TIMING_RIGS = ("orphan", "orphan-reuse")


def assert_plan(p, rows, timing):
    check([r.name for r in p["runs"]] == [e["name"] for e in rows], f"runs {[r.name for r in p['runs']]}")
    check(len(p["runs"]) <= 10, f"{len(p['runs'])} runs: more than ten")
    for run, expected in zip(p["runs"], rows):
        mode = p["modes"].get(run.name, p["mode"])
        check(mode == expected["mode"], f"{run.name}: mode {mode!r}, expected {expected['mode']!r}")
        want = literal(run.name, expected["scene"], expected["signal"], expected["mode"], expected["extras"], expected["snap"], expected["frame"],
                       timing)
        got = dc.build_command(BINARY, OUT, run, mode, bool(p.get("timing")))
        check(got == want, f"{run.name}: command {got} differs from the typed literal {want}")
        check(bool(p.get("timing")) == timing, f"timing {p.get('timing')!r}, expected {timing}")
        check(attach.decal_check_of(run) == (" --debug-decals 1" in " " + expected["extras"] + " "),
              f"{run.name}: decal_check flag {attach.decal_check_of(run)}")


class PlanCases(unittest.TestCase):
    def test_every_rig_has_the_typed_runs_and_commands(self):
        self.assertEqual(sorted(attach.RIGS), sorted(EXPECTED))
        for rig, (rows, _) in EXPECTED.items():
            with self.subTest(rig=rig):
                assert_plan(attach.plan(rig, None, OUT), rows, rig in TIMING_RIGS)

    def test_every_control_has_the_typed_runs_and_commands(self):
        for rig, (_, controls) in EXPECTED.items():
            self.assertEqual(sorted(controls), sorted(attach.RIGS[rig]["controls"]), rig)
            for control, rows in controls.items():
                with self.subTest(rig=rig, control=control):
                    assert_plan(attach.plan(rig, control, OUT), rows, rig in TIMING_RIGS)

    def test_the_controls_table_names_exactly_the_rigs_that_define_them(self):
        typed = sorted((control, rig) for rig, (_, controls) in EXPECTED.items() for control in controls)
        self.assertEqual(sorted((control, rig) for control, rigs in attach.CONTROLS.items() for rig in rigs), typed)

    def test_the_orphan_rigs_export_frame_59_next_to_a_capture_of_frame_70(self):
        for rig in ("orphan", "orphan-reuse"):
            p = attach.plan(rig, None, OUT)
            albedo_run = next(r for r in p["runs"] if r.name == "SU-guide-albedo")
            self.assertFalse(albedo_run.snap)
            self.assertEqual(albedo_run.frame, 70)
            self.assertEqual(albedo_run.extras, ("--export-reference", f"{OUT}/SU-guide-albedo-snap59", "--export-reference-frame", "59"))
            command = dc.build_command(BINARY, OUT, albedo_run, "R", True)
            self.assertEqual(command[command.index("--export-reference-frame") + 1], "59")
            self.assertEqual(command[command.index("--capture-linear-frame") + 1], "70")
            twin = next(r for r in p["runs"] if r.name == "TW-guide-albedo")
            self.assertEqual((twin.scene, twin.snap, twin.frame), (AWAY, True, 70))

    def test_usage_errors_are_value_errors(self):
        for rig, control in (("nonsense", None), ("attach", "order"), ("order", "attach"), ("rows", "box-scaled"), ("orphan", "mask"),
                             ("attached-outside-unlit", "identity"), ("swapped", "box-scaled")):
            with self.subTest(rig=rig, control=control), self.assertRaises(ValueError):
                attach.plan(rig, control, OUT)

    def test_the_budget_is_the_decal_backends(self):
        self.assertIs(attach.BUDGET_SECONDS, dc.BUDGET_SECONDS)
        self.assertEqual(attach.BUDGET_SECONDS, 270)


def load_module(path):
    spec = importlib.util.spec_from_file_location("keys_41_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPECTED_KEYS = {  # key -> (gate, threshold, controls, rig, gated); typed from the brief item 3
    "dec-attach": ("DEC-8", "dec8", ["attach"], "attach", True),
    "dec-order": ("DEC-9", "dec9", ["order"], "order", True),
    "dec-attached-footprint": ("DEC-2", "dec2", ["box-scaled"], "attached-footprint", True),
    "dec-order-footprint": ("DEC-2", "dec2", ["box-scaled"], "order-footprint", True),
    "dec-attached-outside": ("DEC-3", "dec3", ["identity"], "attached-outside", True),
    "decal-attached-unlit": ("DEC-3", "dec3", [], "attached-outside-unlit", True),
    "decal-order-swapped": (None, None, [], "swapped", True),
    "decal-attached-rows": (None, None, ["mask"], "rows", True),
    "decal-attached-orphan": (None, None, [], "orphan", True),
    "decal-attached-orphan-reuse": (None, None, [], "orphan-reuse", True),
    "decal-attached-apple9": (None, None, [], "apple9", True),
    "decal-attached-async": (None, None, [], "async", True),
    "decal-attached-transients": (None, None, [], "transients", True),
    "decal-attached-unlit-temporal": (None, None, [], "temporal", False),
}


class KeyModuleCases(unittest.TestCase):
    def test_the_key_module(self):
        registry = f16_check.load_registry()
        self.assertIn("41", registry.modules)
        module = load_module(REPO / "tools/f16_keys/41.py")
        self.assertEqual(sorted(module.KEYS), sorted(EXPECTED_KEYS))
        for name, (gate, threshold, controls, rig, gated) in EXPECTED_KEYS.items():
            with self.subTest(key=name):
                spec = module.KEYS[name]
                self.assertEqual((spec["gate"], spec["kind"], spec["owner"], spec["threshold"], spec["controls"], spec["scene"], spec["gated"]),
                                 (gate, "script", "41", threshold, controls, None, gated))
                self.assertEqual((spec["script"], spec["rig"]), ("tools/f16_decal_attach_check.sh", rig))
                self.assertEqual(registry.keys[name]["module"], "41")
                self.assertIn(name, registry.activated)
                self.assertIn(name, module.ACTIVATES)
                self.assertIn(rig, attach.RIGS)
                self.assertEqual(spec["controls"], list(attach.RIGS[rig]["controls"]))
                self.assertTrue(attach.plan(rig, None, OUT)["runs"])
                self.assertFalse([v for v in spec.values() if isinstance(v, (int, float)) and not isinstance(v, bool)])
                self.assertEqual(f16_check.key_state(registry, name), "active")

    def test_the_two_placeholders_are_retired_and_the_ticket_names_are_kept(self):
        registry = f16_check.load_registry()
        module = load_module(REPO / "tools/f16_keys/41.py")
        for name in ("pending:DEC-8:41", "pending:DEC-9:41"):
            self.assertIn(name, module.ACTIVATES)
            self.assertIn(name, registry.retired)
        self.assertEqual(module.ACTIVATES, list(module.KEYS) + ["pending:DEC-8:41", "pending:DEC-9:41"])
        self.assertIn("decal-attached-unlit", registry.keys)
        self.assertIn("decal-attached-apple9", registry.keys)
        self.assertNotIn("dec-attached-outside@unlit", registry.keys)
        self.assertNotIn("decal-attached@apple9", registry.keys)
        self.assertEqual(module.DEC6_RIGS, ("decal-attached", "decal-order"))

    def test_the_two_dec6_rigs_are_planned_by_the_overflow_runner(self):
        out, err = io.StringIO(), io.StringIO()
        for rig in ("decal-attached", "decal-order"):
            with self.subTest(rig=rig), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = f16_check.main(["--out", str(pathlib.Path(tmp) / "plan"), "--only", f"dec-overflow/rig={rig}"])
                self.assertEqual(code, 0, err.getvalue())
        self.assertIn("# dec-overflow/rig=decal-attached: active (ticket 38c, gate DEC-6)", out.getvalue())
        self.assertIn("# dec-overflow/rig=decal-order: active (ticket 38c, gate DEC-6)", out.getvalue())

    def test_the_keys_are_planned(self):
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = f16_check.main(["--out", str(pathlib.Path(tmp) / "plan"), "--only", "dec-attach"])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("# dec-attach: active (ticket 41, gate DEC-8)", out.getvalue())


# --- the synthetic fixture: the closed form of the ticket, typed here -----------------------------------------------------------------
W, H = 320, 180
FOV_Y = math.radians(60.0)
EYE = np.array([0.0, 2.5, 4.0])
TARGET = np.array([0.0, 0.5, 0.0])
RX_MINUS_90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # R_x(-90 deg), typed
CLASS_40_SPEED = 0.05 + 1.5 * 40.0 / 63.0
DECAL_COLOUR = (0.1, 0.8, 0.2)
ORDER_COLOURS = {"A": (0.9, 0.1, 0.1), "B": (0.1, 0.1, 0.9), "C": (0.1, 0.9, 0.1)}


def angle_of(frame):
    return (frame + 1) / 60.0 * CLASS_40_SPEED


def rotation_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def affine(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def panel_world(frame, kind):
    """The panel matrix of the fixture at `frame` (closed form of the ticket "Fixture"; the mirror is the panel's local scale, applied first)."""
    a = angle_of(frame)
    rotation = rotation_y(a) @ RX_MINUS_90
    if kind == "mirrored":
        rotation = rotation @ np.diag([-1.0, 1.0, 1.0])
    z = -0.2 * math.sin(a) if kind == "hier" else 0.2 * math.sin(a)
    return affine(rotation, (0.2 * math.cos(a), 0.3, z))


def post_world(frame, kind):
    rotation = rotation_y(angle_of(frame)) if kind == "hier" else np.eye(3)
    return affine(rotation, (0.0, 0.5, 0.0))


def write_snapshot(root, frame=127, kind="attached", panel=None, post=None, width=W, height=H):
    """A synthetic `scene.json`: the gate camera at `width` x `height`, the floor (mesh 0), the wall (1), the post (2), the panel (3)."""
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    direction = (TARGET - EYE) / np.linalg.norm(TARGET - EYE)
    worlds = [np.eye(4), np.eye(4), post_world(frame, kind) if post is None else post, panel_world(frame, kind) if panel is None else panel]
    instances = [{"slot": k, "generation": 0, "flags": 3, "mesh": k, "material": 0, "world": [float(v) for v in m.flatten(order="F")]}
                 for k, m in enumerate(worlds)]
    scene = {"schema": 1, "linear": True, "frame": frame, "mesh_version": 2, "meshes": [], "materials": [], "instances": instances,
             "camera": {"position": [float(v) for v in EYE], "direction": [float(v) for v in direction], "up": [0.0, 1.0, 0.0],
                        "fov_y_radians": FOV_Y, "near": 0.05, "far": 0.0, "width": width, "height": height,
                        "jitter_pixels": [0.0, 0.0], "projection": "perspective_reverse_z_infinite"}}
    (root / "scene.json").write_text(json.dumps(scene))
    return root


def pixel_of(point, width=W, height=H):
    """(row, column) of a world point under the test's own pinhole (pixel (i, j) has its centre at (i + 0.5, j + 0.5))."""
    direction = (TARGET - EYE) / np.linalg.norm(TARGET - EYE)
    right = np.cross(direction, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    q = np.asarray(point, dtype=np.float64) - EYE
    scale = height / (2.0 * math.tan(FOV_Y / 2.0))
    depth = q @ direction
    return int(math.floor(height / 2.0 - scale * (q @ up) / depth)), int(math.floor(width / 2.0 + scale * (q @ right) / depth))


class ReferenceCases(unittest.TestCase):
    """The attached and ordered decal reference (brief 41b item 1); the broader cases are in tools/test_f16_reference_decal.py."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-attach-reference-"))
        cls.snapshot = write_snapshot(cls.tmp / "attached")
        cls.attached = ref.decal_reference(cls.snapshot, "attached")
        cls.away = ref.decal_reference(cls.snapshot, "attached-away")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_the_order_rigs_hold_the_boxes_sorted_by_sort_then_id(self):
        colours = {name: [tuple(float(v) for v in box["colour"]) for box in ref.decal_rig(name)] for name in ("order", "order-swapped", "order-away")}
        a, b, c = ORDER_COLOURS["A"], ORDER_COLOURS["B"], ORDER_COLOURS["C"]
        self.assertEqual(colours["order"], [a, b, c])
        self.assertEqual(colours["order-away"], [a, b, c])
        self.assertEqual(colours["order-swapped"], [b, a, c])
        self.assertEqual([box["opacity"] for box in ref.decal_rig("order")], [1.0, 1.0, 0.5])
        np.testing.assert_allclose(ref.decal_rig("order")[0]["centre"], (-0.2, 0.0, 0.4))
        np.testing.assert_allclose(ref.decal_rig("order-away")[2]["centre"], (0.0, -50.0, 0.9))
        np.testing.assert_allclose(ref.decal_rig("order", 1.05)[1]["extent"], (1.26, 1.26, 0.63))

    def test_the_attached_reference_decorates_the_panel_and_never_the_post(self):
        plane = np.asarray(self.attached["plane"]).astype(np.int64)
        albedo = np.asarray(self.attached["albedo"])
        self.assertEqual(set(np.unique(plane).tolist()), {-1, 0, 1, 2, 3})
        row, column = pixel_of(panel_world(127, "attached")[:3, 3])
        self.assertEqual(plane[row, column], 2)
        self.assertEqual(int(self.attached["inside"][row, column]), 1)
        np.testing.assert_allclose(albedo[row, column], DECAL_COLOUR, atol=1e-12)
        row, column = pixel_of((0.0, 0.4, 0.1))  # the +z face of the post, inside the decal box
        self.assertEqual(plane[row, column], 3)
        self.assertEqual(int(self.attached["inside"][row, column]), 0)
        self.assertEqual(float(self.attached["foreign"][row, column]), 1.0)
        np.testing.assert_array_equal(albedo[row, column], [0.5, 0.5, 0.5])
        foreign = np.asarray(self.attached["foreign"]) != 0
        self.assertTrue(foreign.any())
        self.assertTrue((plane[foreign] == 3).all())
        self.assertFalse(np.asarray(self.attached["inside"])[plane == 3].any())

    def test_the_away_twin_has_no_decal_and_no_foreign_pixel(self):
        self.assertFalse(np.asarray(self.away["inside"]).any())
        self.assertFalse(np.asarray(self.away["foreign"]).any())
        np.testing.assert_array_equal(np.asarray(self.away["plane"]), np.asarray(self.attached["plane"]))


if __name__ == "__main__":
    unittest.main()
