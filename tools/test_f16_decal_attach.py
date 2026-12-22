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
import capture_run  # noqa: E402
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


# --- the shared edit of tools/f16_decal_check.py (item 2 (a)) -----------------------------------------------------------------------------
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
CHECK_PASS = "DECALS check frame {frame} | PASS missing 0 outside-band 0 band 12 counter 40 nonzero 40"
CHECK_FAIL = "DECALS check frame {frame} | FAIL missing 3 outside-band 0 band 12 counter 40 nonzero 40"
CHECK_ABSENT = "DECALS check frame {frame} | absent"
ROWS_PASS = "DECALS rows frame {frame} | PASS attached 1 mismatched 0 rejected 0 counter 1"
ROWS_FAIL = "DECALS rows frame {frame} | FAIL attached 1 mismatched 1 rejected 0 counter 1"
ROWS_ZERO = "DECALS rows frame {frame} | PASS attached 0 mismatched 0 rejected 0 counter 1"


class SharedEditCases(unittest.TestCase):
    def test_expected_count_per_family(self):
        for scene, count in (("decal-attached", 1), ("decal-attached-hier", 1), ("decal-attached-away-unlit", 1), ("decal-attached-orphan", 0),
                             ("decal-attached-orphan-reuse", 0), ("decal-order-o3", 3), ("decal-order-swapped", 3), ("cost-decals/attached=1", 64),
                             ("decal-footprint", 3), ("decal-equals-material-unlit", 1), ("decal-features-restir", 1), ("decal-textured", 4),
                             ("decal-textured-1x1-unlit", 1)):
            with self.subTest(scene=scene):
                self.assertEqual(dc.expected_count(dc.Run("r", scene, "hdr")), count)
        self.assertEqual(dc.expected_count(dc.Run("r", "decal-attached", "hdr", extras=("--decals", "off"))), 0)

    def problems(self, returncode, text, decal_check, scene="decal-attached"):
        report = {"decals": {"count_last": 1, "deferred_frames_total": 0}}
        return dc.run_problems(dc.Run("r", scene, "guide-albedo"), returncode, text + PIPELINES + f"EXIT {returncode}\n", report, None, False, False,
                               decal_check=decal_check)

    def test_a_failed_check_is_accepted_only_with_the_flag_and_a_fail_line(self):
        text = ROWS_FAIL.format(frame=5) + "\n"
        self.assertEqual(self.problems(1, text, True), [])
        self.assertEqual(self.problems(1, CHECK_FAIL.format(frame=5) + "\n", True), [])
        self.assertIn("return code 1, expected 0", self.problems(1, text, False))
        self.assertIn("return code 1, expected 0", self.problems(1, CHECK_PASS.format(frame=5) + "\n" + ROWS_PASS.format(frame=5) + "\n", True))
        self.assertIn("return code 2, expected 0", self.problems(2, text, True))
        self.assertEqual(self.problems(0, ROWS_PASS.format(frame=5) + "\n", True), [])
        self.assertTrue(dc.DECALS_FAIL_LINE.match(CHECK_FAIL.format(frame=5)))
        for line in (CHECK_PASS.format(frame=5), CHECK_ABSENT.format(frame=5), ROWS_PASS.format(frame=5)):
            self.assertFalse(dc.DECALS_FAIL_LINE.match(line), line)


# --- the end-to-end harness ---------------------------------------------------------------------------------------------------------------
LOG_CONTROL = {"attach": "Decals: the attachment slot test is skipped (--debug-decals-corrupt attach, ticket 41)",
               "order": "Decals: the decal table is left in component creation order (--debug-decals-corrupt order, ticket 41)"}
SIGNAL_VALUE = {"hdr": (0.3, 0.3, 0.3), "guide-albedo": (0.5, 0.5, 0.5), "guide-material": (0.8, 0.0, 1.0), "guide-normal": (0.0, 1.0, 0.0),
                "guide-emission": (0.1, 0.1, 0.1), "resolve-normal": (0.0, 1.0, 0.0), "reactive": (0.2, 0.2, 0.2), "shadow-position": (1.0, 1.0, 1.0)}
FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
{ printf '%s\\n' "$@"; printf '===\\n'; } >> "$here/calls.txt"
previous=""
pfm=""
report=""
for argument in "$@"; do
    case "$previous" in
        --capture-linear) pfm="$argument" ;;
        --report) report="$argument" ;;
    esac
    previous="$argument"
done
run="$(basename "$pfm" .pfm)"
canned="$here/canned/$run"
[ -f "$canned/capture.pfm" ] && cp "$canned/capture.pfm" "$pfm"
[ -f "$canned/report.json" ] && cp "$canned/report.json" "$report"
cat "$canned/log.txt"
exit "$(cat "$canned/exit.txt")"
"""


def pfm_bytes(image):
    image = np.asarray(image, dtype=np.float32)
    header = f"PF\n{image.shape[1]} {image.shape[0]}\n-1.0\n".encode()
    return header + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes()


def rows_log(frames=128, bad=None):
    """The check lines of a `--debug-decals 1` run: `bad` maps a frame to the (check, rows) texts replacing the PASS pair."""
    lines = []
    for frame in range(frames):
        check_text, rows_text = (bad or {}).get(frame, (CHECK_PASS, ROWS_PASS))
        lines += [t.format(frame=frame) for t in (check_text, rows_text) if t is not None]
    return "\n".join(lines) + "\n"


class Harness(unittest.TestCase):
    WIDTH, HEIGHT = 64, 32

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-attach-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.ps = self.tmp / "ps.txt"
        self.ps.write_text("")
        self.outdir = self.tmp / "out"
        self.refs, self.reference_calls, self.validation_calls = {}, [], []
        self.validation = {"ok": True, "validation_a": {"max_difference": 0.0, "frame": 127, "angle": 2.1}, "validation_b": {"max_distance": 0.0, "pixels": 9}}
        for patch in (mock.patch.dict(os.environ, {"F16_GPU_LOCK_PS_FILE": str(self.ps)}),
                      mock.patch.object(dc, "BASE", dc.BASE.replace("1280x720", f"{self.WIDTH}x{self.HEIGHT}")),
                      mock.patch.object(ref, "decal_reference", self.fake_reference),
                      mock.patch.object(ref, "decal_attached_validate", self.fake_validate),
                      mock.patch.object(ref, "decal_validate_areas", lambda snap, rig, reference: {"ok": True, "footprints": []})):
            patch.start()
            self.addCleanup(patch.stop)
        self.plan, self.rows, self.logs, self.exits = None, {}, {}, {}

    # the mocked reference: arrays per rig (and, for the orphan frame-59 snapshot, per (rig, "59"))
    def blank(self):
        shape = (self.HEIGHT, self.WIDTH)
        return {"albedo": np.full(shape + (3,), 0.5), "material": np.tile(np.array([0.8, 0.0, 1.0]), shape + (1,)), "inside": np.zeros(shape),
                "plane": np.zeros(shape), "band": np.zeros(shape), "foreign": np.zeros(shape)}

    def set_ref(self, rigs, key=None, **arrays):
        for rig in ([rigs] if isinstance(rigs, str) else rigs):
            entry = self.refs.setdefault((rig, key), self.blank())
            entry.update({k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()})

    def fake_reference(self, snap, rig, scale=1.0):
        self.reference_calls.append((str(snap), rig, scale))
        key = "59" if str(snap).endswith("-snap59") else None
        entry = self.refs.get((rig, key)) or self.refs.get((rig, None)) or self.blank()
        entry = {k: np.array(v) for k, v in entry.items()}
        if scale != 1.0 and "scaled_albedo" in self.refs.get((rig, None), {}):
            entry["albedo"] = np.array(self.refs[(rig, None)]["scaled_albedo"])
            entry["inside"] = np.array(self.refs[(rig, None)]["scaled_inside"])
        return entry

    def fake_validate(self, snap, rig, positions=None):
        self.validation_calls.append((str(snap), rig, None if positions is None else np.asarray(positions).shape))
        return self.validation

    def rect(self, rows, columns):
        mask = np.zeros((self.HEIGHT, self.WIDTH))
        mask[rows[0]:rows[1], columns[0]:columns[1]] = 1.0
        return mask

    def first(self, count):
        """The first `count` pixels in raster order (rows of WIDTH pixels)."""
        mask = np.zeros(self.HEIGHT * self.WIDTH)
        mask[:count] = 1.0
        return mask.reshape(self.HEIGHT, self.WIDTH)

    def image(self, signal):
        return np.full((self.HEIGHT, self.WIDTH, 3), 0.0, dtype=np.float32) + np.array(SIGNAL_VALUE[signal], dtype=np.float32)

    def report_for(self, item, rejected=1, passes=()):
        tokens = item.extras
        return {"gpu_allocations": 0, "hardware": {"effective_capabilities": "apple9" if "apple9" in tokens else "apple10"},
                "passes": [{"name": name, "passes": []} for name in passes],
                "decals": {"present": True, "requested": True, "effective": True, "inactive_reason": "", "count_last": dc.expected_count(item),
                           "deferred_frames_total": 0, "rejected_last": rejected}}

    def default_log(self, item):
        text = ""
        corrupt = attach.corrupt_of(item)
        if corrupt in LOG_CONTROL:
            text += LOG_CONTROL[corrupt] + "\n"
        if "--debug-decals" in item.extras:
            text += rows_log()
        return text + PIPELINES

    def canned(self, name, image=None, log=None, exit_code=None, report=None):
        item = self.rows[name]
        folder = self.tmp / "canned" / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        (folder / "capture.pfm").write_bytes(pfm_bytes(self.image(item.signal) if image is None else image))
        text = log if log is not None else self.default_log(item)
        code = 0 if exit_code is None else exit_code
        (folder / "log.txt").write_text(text + f"EXIT {code}\n")
        (folder / "exit.txt").write_text(str(code))
        (folder / "report.json").write_text(json.dumps(report if report is not None else self.report_for(item)))

    def prepare(self, rig, control=None):
        self.plan = attach.plan(rig, control, self.outdir)
        self.rig, self.control = rig, control
        self.rows = {r.name: r for r in self.plan["runs"]}
        for name in self.rows:
            self.canned(name)
        shutil.rmtree(self.outdir, ignore_errors=True)
        (self.tmp / "calls.txt").unlink(missing_ok=True)

    def run_main(self):
        argv = [str(self.renderer), str(self.outdir), self.rig] + (["--control", self.control] if self.control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = attach.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def verdict(self, expected):
        code = self.run_main()
        self.assertEqual(code, expected, self.stdout + self.stderr)
        self.assertEqual(self.summary()["exit"], expected)
        return self.summary()

    def altered(self, name, mask, channel=0, value=None, delta=None):
        image = np.array(self.image(self.rows[name].signal), dtype=np.float32)
        selected = np.asarray(mask) != 0
        if value is not None:
            image[selected, channel] = np.float32(value)
        else:
            image[selected, channel] += np.float32(delta)
        self.canned(name, image=image)
        return image


class Dec8Cases(Harness):
    def attach_masks(self, rows=10, columns=60):
        self.set_ref(("attached", "attached-hier", "attached-mirrored"), foreign=self.first(rows * columns))

    def test_matching_images_meet_the_gate_and_publish_the_masks(self):
        self.attach_masks()
        self.prepare("attach")
        summary = self.verdict(0)
        for variant in ("attached", "hier", "mirrored"):
            self.assertEqual(summary["attach"][variant], {"mask_pixels": 600, "differing_pixels": 0, "worst_ulp": 0})

    def test_a_decorated_post_changed_by_0_4_fails_the_gate(self):
        self.attach_masks()
        self.prepare("attach")
        self.altered("AH-guide-albedo", self.first(600), 0, delta=0.4)
        summary = self.verdict(1)
        self.assertEqual(summary["attach"]["hier"]["differing_pixels"], 600)
        self.assertEqual(summary["attach"]["attached"]["differing_pixels"], 0)
        self.assertIn("hier", summary["reason"])

    def test_the_band_and_the_outside_do_not_count(self):
        self.attach_masks()
        self.set_ref("attached", band=self.first(64))  # row 0 of the mask is band: 536 pixels remain
        self.prepare("attach")
        self.altered("AT-guide-albedo", self.first(64), 0, delta=0.4)
        self.altered("AH-guide-albedo", self.rect((20, 30), (0, 60)), 0, delta=0.4)
        summary = self.verdict(0)
        self.assertEqual(summary["attach"]["attached"]["mask_pixels"], 536)

    def test_r3_a_mask_of_499_pixels_is_invalid_and_500_is_valid(self):
        short = self.first(499)
        self.assertEqual(int(short.sum()), 499)
        self.set_ref(("attached", "attached-hier", "attached-mirrored"), foreign=short)
        self.prepare("attach")
        summary = self.verdict(3)
        self.assertIn("499", summary["reason"])
        self.assertIn("500", summary["reason"])
        self.set_ref(("attached", "attached-hier", "attached-mirrored"), foreign=self.first(500))
        self.prepare("attach")
        self.verdict(0)

    def control_images(self, delta_mask, changed_to=0.1):
        self.attach_masks(10, 60)
        self.prepare("attach", "attach")
        self.altered("AT-guide-albedo-corrupt", delta_mask, 0, value=changed_to)

    def test_r11_every_mask_pixel_changed_by_f32_half_minus_f32_tenth_discriminates(self):
        self.control_images(self.first(600))
        summary = self.verdict(1)
        self.assertTrue(summary["control_discriminates"])
        self.assertEqual((summary["control"]["mask_pixels"], summary["control"]["at_margin_pixels"]), (600, 600))
        self.assertAlmostEqual(abs(float(np.float32(0.5) - np.float32(0.1))), 0.4000000059604645, places=15)

    def test_r11_a_change_of_0_25_does_not_discriminate(self):
        self.control_images(self.first(600), changed_to=0.25)
        summary = self.verdict(0)
        self.assertFalse(summary["control_discriminates"])
        self.assertEqual(summary["control"]["at_margin_pixels"], 0)
        self.assertEqual(summary["control"]["differing_pixels"], 600)

    def test_r11_the_fraction_of_the_mask_must_reach_0_9(self):
        self.control_images(self.first(534))  # 89 % of the 600 mask pixels (the mask is the first 600 in raster order)
        self.assertEqual(self.verdict(0)["control"]["at_margin_pixels"], 534)
        self.control_images(self.first(540))  # 90 %
        summary = self.verdict(1)
        self.assertEqual(summary["control"]["at_margin_pixels"], 540)

    def test_a_missing_control_log_line_is_an_invalid_run(self):
        self.control_images(self.first(600))
        self.canned("AT-guide-albedo-corrupt", log=PIPELINES)
        self.assertIn("control log line", self.verdict(3)["reason"])


class Dec9Cases(Harness):
    def test_the_seven_runs_equal_meet_the_gate_with_21_pairs(self):
        self.prepare("order")
        summary = self.verdict(0)
        self.assertEqual(len(summary["order"]), 21)

    def test_a_reversed_tie_fails_the_pairs(self):
        self.prepare("order")
        self.altered("OR-o3", self.rect((4, 6), (4, 6)), 0, delta=0.8)
        summary = self.verdict(1)
        failing = [k for k, v in summary["order"].items() if v["differing_pixels"]]
        self.assertEqual(len(failing), 6)  # o3 against each of the six others
        self.assertTrue(all("OR-o3" in k for k in failing))

    def order_reference(self):
        inside = np.zeros((self.HEIGHT, self.WIDTH))
        inside[0:4, 0:10] = 0b011
        inside[10:12, 0:10] = 0b110
        self.set_ref("order", inside=inside)
        return inside

    def test_r11_the_equality_case_discriminates_and_0_7_does_not(self):
        inside = self.order_reference()
        a_and_b = inside == 0b011
        margin = np.float32(0.9) - np.float32(0.1)
        self.assertEqual(float(margin), 0.7999999523162842)
        self.prepare("order", "order")
        self.altered("OR-o0", a_and_b, 0, value=0.1)
        self.altered("OR-o1-corrupt", a_and_b, 0, value=0.9)
        summary = self.verdict(1)
        self.assertEqual((summary["control"]["mask_pixels"], summary["control"]["at_margin_pixels"]), (40, 40))
        self.altered("OR-o0", a_and_b, 0, value=0.1)
        self.altered("OR-o1-corrupt", a_and_b, 0, value=float(np.float32(0.1) + np.float32(0.7)))
        self.assertEqual(self.verdict(0)["control"]["at_margin_pixels"], 0)

    def test_the_b_and_c_pixels_are_published_and_an_empty_mask_is_invalid(self):
        inside = self.order_reference()
        self.prepare("order", "order")
        self.altered("OR-o0", inside == 0b011, 0, value=0.1)
        self.altered("OR-o1-corrupt", inside == 0b011, 0, value=0.9)
        image = np.array(self.image("guide-albedo"))
        image[inside == 0b110, 1] += np.float32(0.3)
        self.canned("OR-o1-corrupt", image=np.where((inside == 0b011)[..., None], np.array([0.9, 0.5, 0.5], dtype=np.float32), image))
        summary = self.verdict(1)
        self.assertEqual(summary["control"]["b_and_c_differing_pixels"], 20)
        self.set_ref("order", inside=np.zeros((self.HEIGHT, self.WIDTH)))
        self.assertIn("empty", self.verdict(3)["reason"])


class FootprintCases(Harness):
    def panel_reference(self):
        inside = self.rect((4, 12), (4, 20))
        albedo = np.full((self.HEIGHT, self.WIDTH, 3), 0.5)
        albedo[inside != 0] = (0.1, 0.8, 0.2)
        self.set_ref(("attached", "attached-hier", "attached-mirrored"), inside=inside, albedo=albedo)
        return inside, albedo

    def albedo_images(self, albedo, names):
        for name in names:
            self.canned(name, image=albedo.astype(np.float32))

    def test_the_attached_footprint_meets_the_gate_with_validations(self):
        _, albedo = self.panel_reference()
        self.prepare("attached-footprint")
        self.albedo_images(albedo, ("AT-guide-albedo", "AH-guide-albedo", "AM-guide-albedo"))
        summary = self.verdict(0)
        self.assertEqual(summary["attached_footprint"]["attached"]["roi_pixels"], 128)
        self.assertEqual(len(self.validation_calls), 3)
        self.assertTrue(all(call[2] == (self.HEIGHT, self.WIDTH, 3) for call in self.validation_calls))  # the shadow-position capture

    def test_an_error_of_0_3_and_a_failed_validation_fail_the_gate(self):
        inside, albedo = self.panel_reference()
        self.prepare("attached-footprint")
        self.albedo_images(albedo, ("AT-guide-albedo", "AH-guide-albedo", "AM-guide-albedo"))
        bad = albedo.copy()
        bad[5, 5, 0] += 0.3
        self.canned("AM-guide-albedo", image=bad.astype(np.float32))
        summary = self.verdict(1)
        self.assertGreaterEqual(summary["attached_footprint"]["mirrored"]["max_abs"], 0.29)
        self.prepare("attached-footprint")
        self.albedo_images(albedo, ("AT-guide-albedo", "AH-guide-albedo", "AM-guide-albedo"))
        self.validation = dict(self.validation, ok=False)
        self.assertIn("validation", self.verdict(1)["reason"])

    def test_the_empty_footprint_is_an_invalid_run(self):
        self.set_ref(("attached", "attached-hier", "attached-mirrored"), inside=np.zeros((self.HEIGHT, self.WIDTH)))
        self.prepare("attached-footprint")
        self.assertIn("no panel footprint", self.verdict(3)["reason"])

    def test_the_box_scaled_control_discriminates_when_the_rim_differs(self):
        inside, albedo = self.panel_reference()
        scaled = albedo.copy()
        scaled[self.rect((3, 13), (3, 21)) != 0] = (0.1, 0.8, 0.2)
        scaled_inside = self.rect((3, 13), (3, 21))
        self.set_ref("attached", inside=inside, albedo=albedo, scaled_albedo=scaled, scaled_inside=scaled_inside)
        self.prepare("attached-footprint", "box-scaled")
        self.albedo_images(albedo, ("AT-guide-albedo",))
        summary = self.verdict(1)
        self.assertTrue(summary["control_discriminates"])
        self.assertIn(1.05, [call[2] for call in self.reference_calls])
        self.assertEqual(int(scaled_inside.sum()), 180)
        self.assertEqual(self.validation_calls, [])  # no validation under the control

    def test_a_box_scaled_control_that_cannot_tell_exits_0(self):
        inside, albedo = self.panel_reference()
        self.prepare("attached-footprint", "box-scaled")
        self.albedo_images(albedo, ("AT-guide-albedo",))
        self.assertFalse(self.verdict(0)["control_discriminates"])

    def test_the_order_footprints_go_through_the_footprint_judge_of_the_decal_backend(self):
        for rig, reference_rig, prefix in (("order-footprint", "order", "OF"), ("swapped", "order-swapped", "SW")):
            with self.subTest(rig=rig):
                inside = self.rect((4, 12), (4, 20))
                albedo = np.full((self.HEIGHT, self.WIDTH, 3), 0.5)
                albedo[inside != 0] = (0.9, 0.1, 0.1)
                self.set_ref(reference_rig, inside=inside, albedo=albedo)
                self.prepare(rig)
                self.canned(f"{prefix}-guide-albedo", image=albedo.astype(np.float32))
                self.verdict(0)
                self.assertIn(reference_rig, [call[1] for call in self.reference_calls])
                bad = albedo.copy()
                bad[5, 5] = 0.0
                self.canned(f"{prefix}-guide-albedo", image=bad.astype(np.float32))
                self.verdict(1)
        self.prepare("order-footprint", "box-scaled")
        self.assertEqual([r.name for r in self.plan["runs"]], ["OF-guide-albedo"])


class OutsideCases(Harness):
    def outside_reference(self):
        inside = self.rect((4, 12), (4, 20))
        band = self.rect((3, 13), (3, 21)) - inside
        self.set_ref("attached", inside=inside, band=band)
        return inside, band

    def test_a_difference_outside_fails_and_one_inside_or_in_the_band_does_not_count(self):
        inside, band = self.outside_reference()
        self.prepare("attached-outside")
        self.altered("FP-guide-albedo", inside, 0, delta=0.4)
        self.altered("FP-guide-normal", band, 0, delta=0.4)
        summary = self.verdict(0)
        self.assertEqual(summary["outside"]["roi_pixels"], self.WIDTH * self.HEIGHT - 10 * 18)  # footprint 8 x 16 plus its ring: 10 x 18
        self.altered("FP-guide-material", self.rect((20, 21), (30, 31)), 1, delta=1e-6)  # one post-like pixel outside: counts
        summary = self.verdict(1)
        self.assertEqual(summary["outside"]["signals"]["guide-material"]["bitwise_px"], 1)
        self.assertEqual(summary["outside"]["signals"]["guide-albedo"]["bitwise_px"], 0)

    def test_the_identity_control_compares_the_whole_image(self):
        inside, _ = self.outside_reference()
        self.prepare("attached-outside", "identity")
        self.altered("FP-guide-albedo", inside, 0, delta=0.4)
        summary = self.verdict(1)
        self.assertTrue(summary["outside"]["whole_image"])
        self.prepare("attached-outside", "identity")
        self.assertFalse(self.verdict(0)["control_discriminates"])

    def test_an_empty_roi_is_invalid_and_the_unlit_rig_judges_hdr(self):
        self.set_ref("attached", inside=np.ones((self.HEIGHT, self.WIDTH)))
        self.prepare("attached-outside")
        self.assertIn("no pixel outside", self.verdict(3)["reason"])
        self.set_ref("attached", inside=self.rect((4, 12), (4, 20)))
        self.prepare("attached-outside-unlit")
        self.verdict(0)
        self.altered("FP-hdr", self.rect((20, 21), (30, 31)), 0, delta=0.1)
        self.assertEqual(self.verdict(1)["outside"]["signals"]["hdr"]["bitwise_px"], 1)


class RowsCases(Harness):
    def test_all_pass_meets_the_gate(self):
        self.prepare("rows")
        summary = self.verdict(0)
        self.assertEqual(summary["rows"]["RW-attached"], {"check_lines": 128, "rows_lines": 128})

    def test_a_rows_fail_line_with_exit_1_is_a_failed_gate_not_an_invalid_run(self):
        self.prepare("rows")
        self.canned("RW-hier", log=rows_log(bad={7: (CHECK_PASS, ROWS_FAIL)}) + PIPELINES, exit_code=1)
        summary = self.verdict(1)
        self.assertIn("DECALS rows FAIL", summary["reason"])
        self.assertEqual(summary["runs"][1]["problems"], [])

    def test_every_broken_form_is_a_reason(self):
        cases = {"absent": {9: (CHECK_ABSENT, None)}, "no rows line": {9: (CHECK_PASS, None)}, "attached 0": {9: (CHECK_PASS, ROWS_ZERO)},
                 "check fail": {9: (CHECK_FAIL, ROWS_PASS)}}
        for label, bad in cases.items():
            with self.subTest(case=label):
                self.prepare("rows")
                self.canned("RW-attached", log=rows_log(bad=bad) + PIPELINES, exit_code=1 if label == "check fail" else 0)
                self.verdict(1)
        self.prepare("rows")
        self.canned("RW-attached", log=rows_log(frames=127) + PIPELINES)
        self.assertIn("missing check frame", self.verdict(1)["reason"])
        self.prepare("rows")
        self.canned("RW-attached", log=rows_log() + CHECK_PASS.format(frame=3) + "\n" + ROWS_PASS.format(frame=3) + "\n" + PIPELINES)
        self.assertIn("duplicated check frame", self.verdict(1)["reason"])
        self.prepare("rows")
        self.canned("RW-attached", log=rows_log() + "DECALS something else\n" + PIPELINES)
        self.assertIn("unparsed DECALS line", self.verdict(1)["reason"])

    def test_exit_1_without_a_fail_line_is_an_invalid_run(self):
        self.prepare("rows")
        self.canned("RW-attached", exit_code=1)
        self.verdict(3)

    def test_the_mask_control_discriminates_through_a_failed_check_line(self):
        self.prepare("rows", "mask")
        self.canned("RW-mask", log=rows_log(bad={4: (CHECK_FAIL, ROWS_PASS)}) + PIPELINES, exit_code=1)
        summary = self.verdict(1)
        self.assertEqual(summary["rows"]["fail_check_frames"], 1)
        self.assertEqual(len(summary["rows"]["rows_lines"]), 128)
        self.prepare("rows", "mask")
        self.assertFalse(self.verdict(0)["control_discriminates"])


class OrphanCases(Harness):
    def orphan_references(self):
        p59, p70 = self.rect((4, 12), (4, 20)), self.rect((14, 20), (30, 40))
        self.set_ref("attached", key="59", plane=np.where(p59 != 0, 2.0, 0.0))
        self.set_ref("attached-away", plane=np.where(p70 != 0, 2.0, 0.0))
        return p59, p70

    def prepare_orphan(self, rig):
        self.prepare(rig)
        for name, item in self.rows.items():
            if name.startswith("SU-"):
                self.canned(name, report=self.report_for(item, 1))

    def test_the_roi_excludes_both_panel_areas_grown_by_one_pixel(self):
        p59, p70 = self.orphan_references()
        self.prepare_orphan("orphan")
        self.altered("SU-guide-albedo", self.rect((3, 13), (3, 21)), 0, delta=0.4)  # inside P59 grown
        self.altered("SU-guide-normal", self.rect((13, 21), (29, 41)), 0, delta=0.4)  # inside P70 grown
        summary = self.verdict(0)
        self.assertEqual(summary["orphan"]["panel_59_pixels"], 128)
        self.assertEqual(summary["orphan"]["panel_70_pixels"], 60)
        self.assertIn(str(self.outdir / "SU-guide-albedo-snap59"), [call[0] for call in self.reference_calls])
        self.altered("SU-guide-emission", self.rect((2, 3), (2, 3)), 0, delta=0.4)  # one pixel outside
        self.assertEqual(self.verdict(1)["orphan"]["signals"]["guide-emission"]["bitwise_px"], 1)
        self.assertEqual(p59.sum() + p70.sum(), 188)

    def test_a_difference_on_the_reused_quad_fails(self):
        self.orphan_references()
        self.prepare_orphan("orphan-reuse")
        self.altered("SU-guide-albedo", self.rect((24, 26), (50, 52)), 0, delta=0.4)  # the quad is inside the ROI
        self.assertEqual(self.verdict(1)["orphan"]["signals"]["guide-albedo"]["bitwise_px"], 4)

    def test_the_rejected_counter_and_the_rows_pass_are_judged(self):
        self.orphan_references()
        self.prepare_orphan("orphan")
        self.canned("SU-hdr" if "SU-hdr" in self.rows else "SU-guide-normal", report=self.report_for(self.rows["SU-guide-normal"], 0))
        self.assertIn("rejected_last", self.verdict(1)["reason"])
        self.prepare_orphan("orphan")
        self.canned("SU-guide-normal", report=self.report_for(self.rows["SU-guide-normal"], 1, passes=("Decal rows",)))
        self.assertIn("Decal rows", self.verdict(1)["reason"])

    def test_the_stale_frame_59_folder_is_removed_before_the_run(self):
        self.orphan_references()
        self.prepare_orphan("orphan")
        stale = self.outdir / "SU-guide-albedo-snap59"
        stale.mkdir(parents=True)
        (stale / "stale.txt").write_text("old")
        removed = []
        original = attach.dc.shutil.rmtree
        with mock.patch.object(attach.dc.shutil, "rmtree", side_effect=lambda path, **kw: (removed.append(str(path)), original(path, **kw))[1]):
            self.verdict(0)
        self.assertIn(str(stale), removed)
        self.assertFalse((stale / "stale.txt").exists())


class PathMatrixCases(Harness):
    def test_apple9_pairs_are_byte_identical_and_the_footprint_is_judged_again(self):
        inside = self.rect((4, 12), (4, 20))
        albedo = np.full((self.HEIGHT, self.WIDTH, 3), 0.5)
        albedo[inside != 0] = (0.1, 0.8, 0.2)
        self.set_ref("attached", inside=inside, albedo=albedo)
        self.prepare("apple9")
        for name in ("AT-guide-albedo", "AT-guide-albedo-apple9"):
            self.canned(name, image=albedo.astype(np.float32))
        self.verdict(0)
        calls = self.calls()
        self.assertEqual([c for c in calls if "--force-family" in c].__len__(), 3)
        unlit = [c for c in calls if "--material-scenario" in c and c[c.index("--material-scenario") + 1] == "decal-attached-unlit"]
        self.assertTrue(all(MODE_U.split()[1] == c[c.index("--rt") + 1] for c in unlit))
        self.altered("AT-guide-material-apple9", self.rect((0, 1), (0, 1)), 0, delta=1e-6)
        self.assertIn("not byte-identical", self.verdict(1)["reason"])
        self.canned("AT-guide-material-apple9")
        self.canned("AT-guide-albedo-apple9", image=np.where(inside[..., None] != 0, 0.2, albedo).astype(np.float32))
        self.assertIn("max abs", self.verdict(1)["reason"])

    def calls(self):
        path = self.tmp / "calls.txt"
        return [block.splitlines() for block in path.read_text().split("===\n") if block] if path.exists() else []

    def test_apple9_needs_the_effective_capability(self):
        self.prepare("apple9")
        self.set_ref("attached")
        report = self.report_for(self.rows["AT-guide-albedo-apple9"])
        report["hardware"]["effective_capabilities"] = "apple10"
        self.canned("AT-guide-albedo-apple9", report=report)
        self.assertIn("apple9", self.verdict(3)["reason"])

    def test_async_and_transients_are_byte_identical_and_apply_the_rows_rule(self):
        for rig, name in (("async", "AT-async"), ("transients", "AT-transients")):
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.verdict(0)
                self.altered(name, self.rect((0, 1), (0, 1)), 0, delta=1e-6)
                self.assertIn("not byte-identical", self.verdict(1)["reason"])
                self.canned(name, log=rows_log(bad={3: (CHECK_PASS, ROWS_FAIL)}) + PIPELINES, exit_code=1)
                summary = self.verdict(1)
                self.assertIn("DECALS rows FAIL", summary["reason"])

    def test_temporal_is_published_only(self):
        self.prepare("temporal")
        self.altered("FP-hdr", self.rect((0, 4), (0, 4)), 0, delta=0.3)
        summary = self.verdict(0)
        self.assertEqual(summary["temporal"]["note"], "no_reactive_rule_for_moving_decals_metalfx_temporal")
        self.assertEqual(summary["temporal"]["pairs"]["hdr"]["bitwise"], 16)


class RunnerCases(Harness):
    def test_decal_check_is_set_on_exactly_the_runs_that_carry_debug_decals(self):
        for rig in ("rows", "async", "transients", "attach", "orphan"):
            for item in attach.plan(rig, None, OUT)["runs"]:
                self.assertEqual(attach.decal_check_of(item), ("--debug-decals", "1") == item.extras[:2] or "--debug-decals" in item.extras, item.name)
        flags = {item.name: attach.decal_check_of(item) for item in attach.plan("rows", "mask", OUT)["runs"]}
        self.assertEqual(flags, {"RW-mask": True})
        seen = []
        original = dc.execute_run

        def spy(*args, **kwargs):
            seen.append((args[2].name, kwargs.get("decal_check")))
            return original(*args, **kwargs)
        self.prepare("async")
        with mock.patch.object(dc, "execute_run", spy):
            self.verdict(0)
        self.assertEqual(seen, [("AT-plain", True), ("AT-async", True)])
        self.prepare("apple9")
        seen.clear()
        self.set_ref("attached")
        with mock.patch.object(dc, "execute_run", spy):
            self.run_main()
        self.assertTrue(seen and all(flag is False for _, flag in seen))

    def test_an_exception_is_an_invalid_run_and_the_summary_is_written(self):
        self.prepare("order")
        with mock.patch.object(attach, "judge", side_effect=RuntimeError("boom")):
            summary = self.verdict(3)
        self.assertIn("RuntimeError: boom", summary["reason"])

    def test_a_failed_summary_write_is_an_invalid_run(self):
        self.prepare("order")
        with mock.patch.object(capture_run, "write_summary", side_effect=OSError("disk full")):
            self.assertEqual(self.run_main(), 3)
        self.assertIn("cannot write summary.json", self.stderr)

    def test_usage_errors_exit_2(self):
        self.prepare("order")
        for argv in ([], [str(self.renderer), str(self.outdir), "nonsense"], [str(self.renderer), str(self.outdir), "order", "--control", "attach"],
                     ["/no/such/binary", str(self.outdir), "order"], [str(self.renderer), str(self.outdir), "order", "--control"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(attach.main(argv), 2)

    def test_a_fallback_draw_and_a_not_applied_line_are_invalid_runs(self):
        self.prepare("order")
        self.canned("OR-o2", log="PIPELINES requests 120 | hits 100 | fallbacks 3 (draws 3) | compiled 2\n")
        self.assertIn("fallback", self.verdict(3)["reason"])
        self.prepare("order")
        self.canned("OR-o2", log="Decals not applied: x\n" + PIPELINES)
        self.assertIn("Decals not applied", self.verdict(3)["reason"])


class StaticCases(unittest.TestCase):
    def test_wrapper_text(self):
        path = HERE / "f16_decal_attach_check.sh"
        text = path.read_text()
        self.assertTrue(text.startswith("#!/bin/zsh"))
        self.assertIn('exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/f16_decal_attach.py" "$@"', text)
        self.assertFalse(os.access(path, os.X_OK), "committed without the executable bit")

    def test_the_overflow_runner_knows_the_two_dec6_scenes(self):
        import f16_decal_overflow as overflow
        self.assertEqual(overflow.SCENES["decal-attached"], ("attached", "constant"))
        self.assertEqual(overflow.SCENES["decal-order"], ("order", "constant"))
        self.assertEqual((overflow.mode_of("decal-attached"), overflow.mode_of("decal-order")), ("R", "R"))
        for scene in ("decal-attached", "decal-order"):
            self.assertTrue(overflow.plan(scene, "no-overflow")["runs"])
            self.assertEqual(overflow.plan(scene, None)["reference"], overflow.SCENES[scene][0])


if __name__ == "__main__":
    unittest.main()
