#!/usr/bin/env python3
"""F16 ticket 40 (brief 40b): tests of the normal decal reference (tools/f16_reference.py, `decal --normal`), of the DEC-4 / DEC-7 backend
tools/f16_decal_shade.py and of the key module tools/f16_keys/40.py.

Every expected value is typed here from the brief, from brief 40's report (the drafter's double computation of the engine maths: gradients and
bends) or from hand arithmetic (the projection of a typed point through the stage camera), never produced by the code under test.  The synthetic
snapshots are `scene.json` files of schema 1 with the stage camera of 64 x 32; captures are PFMs written with the bottom row first
(src/renderer/offline_reference.cpp:115-124).  The end-to-end cases run the backend's `main` in process against a `fake-renderer` shell script
(no GPU, no lock, the wrapper is never run) that prints exactly the forms the engine prints.

Run offline (also `ctest -R f16_decal_shade_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_decal_shade.py [Class ...]
"""
from __future__ import annotations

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

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_decal_check as dc  # noqa: E402
import f16_decal_shade as shade  # noqa: E402
import f16_reference as ref  # noqa: E402


# --- synthetic snapshots ---------------------------------------------------------------------------------------------------------------
def make_camera(position, direction, fov_degrees, width, height):
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    return {"position": [float(v) for v in position], "direction": [float(v) for v in direction], "up": [0.0, 1.0, 0.0],
            "fov_y_radians": math.radians(fov_degrees), "near": 0.05, "far": 0.0, "width": width, "height": height,
            "jitter_pixels": [0.0, 0.0], "projection": "perspective_reverse_z_infinite"}


def write_scene(root, camera):
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    scene = {"schema": 1, "linear": True, "mesh_version": 2, "meshes": [], "materials": [], "instances": [], "camera": camera}
    (root / "scene.json").write_text(json.dumps(scene))
    return root


STAGE_CAMERA = make_camera((0.0, 2.5, 4.0), (0.0, -2.0, -4.0), 60.0, 64, 32)  # eye (0, 2.5, 4), target (0, 0.5, 0)
WIDTH, HEIGHT = 64, 32


def write_pfm(path, image):
    """A little-endian colour PFM, bottom row first (the exporter's order)."""
    image = np.asarray(image, dtype=np.float32)
    header = f"PF\n{image.shape[1]} {image.shape[0]}\n-1.0\n".encode()
    pathlib.Path(path).write_bytes(header + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes())


def project(point):
    """The (row, column) of the pixel holding the projection of a world point through STAGE_CAMERA, by hand: f = (0, -2, -4) / sqrt 20, right
    (1, 0, 0), up (0, 2, -1) / sqrt 5, scale = height / (2 tan 30 degrees)."""
    q = np.asarray(point, dtype=np.float64) - np.array([0.0, 2.5, 4.0])
    forward = np.array([0.0, -2.0, -4.0]) / math.sqrt(20.0)
    up = np.array([0.0, 2.0, -1.0]) / math.sqrt(5.0)
    scale = HEIGHT / (2.0 * math.tan(math.radians(30.0)))
    depth = float(q @ forward)
    column = WIDTH / 2.0 + scale * q[0] / depth
    row = HEIGHT / 2.0 - scale * float(q @ up) / depth
    return int(math.floor(row)), int(math.floor(column))


class TempCase(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-shade-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


# --- P1 gradient and bend --------------------------------------------------------------------------------------------------------------
class GradientCases(unittest.TestCase):
    def test_p1_the_gradient_of_the_typed_rigs(self):  # brief 40's drafter values (double computation)
        np.testing.assert_allclose(ref.decal_normal_gradient("normal-plane"), (0.3628446, 0.0, 0.0175866), atol=1e-6, rtol=0)
        np.testing.assert_allclose(ref.decal_normal_gradient("normal-plane-half"), (0.1814223, 0.0, 0.0087933), atol=1e-6, rtol=0)
        np.testing.assert_allclose(ref.decal_normal_gradient("normal-sphere"), (0.3054393, -0.1966527, 0.0), atol=1e-6, rtol=0)

    def test_p1_a_gradient_of_a_rig_that_is_not_a_normal_rig_is_refused(self):
        with self.assertRaisesRegex(ref.ReferenceRefused, "unknown normal decal rig 'footprint'"):
            ref.decal_normal_gradient("footprint")

    def test_p1_the_bend_of_the_three_typed_points(self):
        up = (0.0, 1.0, 0.0)
        plane = (0.3628446, 0.0, 0.0175866)
        np.testing.assert_allclose(ref._decal_normal_bend(np.array(up), np.array(up), np.array(plane)), (0.3410390, 0.9399038, 0.0165297),
                                   atol=1e-6, rtol=0)
        mapped = np.array((0.1015129, 0.9948259, -0.0040605))
        np.testing.assert_allclose(ref._decal_normal_bend(mapped, np.array(up), np.array(plane)), (0.4215270, 0.9067332, 0.0122454),
                                   atol=1e-6, rtol=0)
        slanted = np.array((0.5, 0.0, math.sqrt(3.0) / 2.0))
        np.testing.assert_allclose(ref._decal_normal_bend(slanted, slanted, np.array((0.3054393, -0.1966527, 0.0))),
                                   (0.6924353, -0.1867688, 0.6968865), atol=1e-6, rtol=0)

    def test_p1_a_zero_gradient_returns_the_unit_normal(self):
        unit = np.array((0.6, 0.8, 0.0))
        np.testing.assert_allclose(ref._decal_normal_bend(unit, np.array((0.0, 1.0, 0.0)), np.zeros(3)), (0.6, 0.8, 0.0), atol=1e-12, rtol=0)

    def test_p1_the_bend_broadcasts_over_an_image(self):
        normals = np.array([[(0.0, 1.0, 0.0), (0.6, 0.8, 0.0)]])
        bent = ref._decal_normal_bend(normals, normals, np.array((0.3628446, 0.0, 0.0175866)))
        self.assertEqual(bent.shape, (1, 2, 3))
        np.testing.assert_allclose(bent[0, 0], (0.3410390, 0.9399038, 0.0165297), atol=1e-6, rtol=0)


# --- P2 surfaces -----------------------------------------------------------------------------------------------------------------------
class SurfaceCases(TempCase):
    def setUp(self):
        super().setUp()
        self.snap = write_scene(self.tmp / "snap", STAGE_CAMERA)

    def test_p2_the_plane_rig_surfaces_follow_the_plane_hits_of_38b3(self):
        surfaces = ref.decal_normal_surfaces(self.snap, "normal-plane")
        plane, _ = ref._decal_hits(ref.decal_read_camera(self.snap))  # 38b3's code, not the code under test
        np.testing.assert_array_equal(surfaces["surface"], plane)
        self.assertEqual(int((plane < 0).sum()), 514)  # the reviewer's replica of `_decal_hits` of the brief: 514 of 2048 pixels hit no plane
        self.assertEqual(int(surfaces["surface"][0, 0]), -1)
        self.assertEqual(int(surfaces["surface"][31, 32]), 0)
        self.assertEqual(int(surfaces["surface"][0, 32]), 1)
        np.testing.assert_allclose(surfaces["n0"][31, 32], (0.0, 1.0, 0.0), atol=1e-12, rtol=0)
        np.testing.assert_allclose(surfaces["n0"][0, 32], (0.0, 0.0, 1.0), atol=1e-12, rtol=0)

    def test_p2_inside_is_the_rotated_box_and_the_patch_follows_x(self):
        surfaces = ref.decal_normal_surfaces(self.snap, "normal-plane")
        centre, aside, left = project((0.0, 0.0, 0.5)), project((2.5, 0.0, 0.5)), project((-2.5, 0.0, 0.5))
        self.assertTrue(bool(surfaces["inside"][centre]))
        self.assertFalse(bool(surfaces["inside"][aside]))
        self.assertEqual([int(surfaces["surface"][p]) for p in (centre, aside, left)], [0, 0, 0])
        self.assertEqual([int(surfaces["patch"][p]) for p in (left, centre, aside)], [0, 1, 2])
        self.assertEqual(int(surfaces["patch"][0, 32]), -1)  # a wall pixel has no patch

    def test_p2_the_sphere_rig_adds_the_sphere_surface(self):
        surfaces = ref.decal_normal_surfaces(self.snap, "normal-sphere")
        front = project((0.0, 1.2, 1.0))
        self.assertEqual(int(surfaces["surface"][front]), 2)
        offset = surfaces["point"][front] - np.array((0.0, 1.2, 0.0))
        self.assertAlmostEqual(float(np.linalg.norm(offset)), 1.0, places=9)
        np.testing.assert_allclose(surfaces["n0"][front], offset, atol=1e-3, rtol=0)
        self.assertGreater(float(surfaces["facing"][front]), 0.9)
        self.assertIn(int(surfaces["surface"][0, 32]), (0, 1))  # above the sphere's top: wall (or floor)

    def test_p2_a_rig_name_that_is_not_a_normal_rig_is_refused(self):
        with self.assertRaisesRegex(ref.ReferenceRefused, "unknown normal decal rig 'footprint'"):
            ref.decal_normal_surfaces(self.snap, "footprint")

    def test_p2_the_band_marks_the_pixels_with_a_differing_neighbour_class(self):
        centre = np.zeros((5, 5), dtype=np.int64)
        centre[2, 2] = 1
        expected = np.zeros((5, 5), dtype=bool)
        expected[1:4, 1:4] = True
        np.testing.assert_array_equal(ref._decal_class_band(centre), expected)
        halves = np.zeros((5, 5), dtype=np.int64)
        halves[:, 2:] = 1
        expected = np.zeros((5, 5), dtype=bool)
        expected[:, 1:3] = True
        np.testing.assert_array_equal(ref._decal_class_band(halves), expected)
        np.testing.assert_array_equal(ref._decal_class_band(np.zeros((5, 5), dtype=np.int64)), np.zeros((5, 5), dtype=bool))


PATCH_NORMALS = {0: (0.0, 1.0, 0.0), 1: (0.1015129, 0.9948259, -0.0040605), 2: (-0.0040605, 0.9948259, -0.1015129)}  # plain, map, map turned +90 about Y


class NormalReferenceCases(TempCase):
    def setUp(self):
        super().setUp()
        self.snap = write_scene(self.tmp / "snap", STAGE_CAMERA)

    def away_image(self):
        surfaces = ref.decal_normal_surfaces(self.snap, "normal-plane")
        image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
        for patch, normal in PATCH_NORMALS.items():
            image[(surfaces["surface"] == 0) & (surfaces["patch"] == patch)] = normal
        image[surfaces["surface"] == 1] = (0.0, 0.0, 1.0)
        return image

    def test_p1_the_reference_bends_the_analytic_normal_inside_the_footprint_only(self):
        reference = ref.decal_normal_reference(self.snap, "normal-plane")
        centre = project((0.0, 0.0, 0.5))
        self.assertTrue(bool(reference["roi"][centre]))
        np.testing.assert_allclose(reference["normal"][centre], (0.3410390, 0.9399038, 0.0165297), atol=1e-6, rtol=0)
        outside = project((-2.5, 0.0, 0.5))
        self.assertFalse(bool(reference["roi"][outside]))
        np.testing.assert_allclose(reference["normal"][outside], (0.0, 1.0, 0.0), atol=1e-12, rtol=0)
        np.testing.assert_allclose(reference["normal"][0, 0], (0.0, 0.0, 0.0), atol=0, rtol=0)  # no surface: zero

    def test_p1_the_away_capture_is_the_receiver_and_a_zero_pixel_leaves_the_roi(self):
        away = self.away_image()
        reference = ref.decal_normal_reference(self.snap, "normal-plane", away)
        free = ref.decal_normal_reference(self.snap, "normal-plane")
        mapped = np.nonzero(reference["roi"] & (reference["patch"] == 1))
        self.assertGreater(len(mapped[0]), 0)
        y, x = mapped[0][0], mapped[1][0]
        np.testing.assert_allclose(reference["normal"][y, x], (0.4215270, 0.9067332, 0.0122454), atol=1e-6, rtol=0)
        away[y, x] = 0.0
        self.assertFalse(bool(ref.decal_normal_reference(self.snap, "normal-plane", away)["roi"][y, x]))
        self.assertTrue(bool(free["roi"][y, x]))

    def test_p1_on_the_sphere_n0_is_the_away_capture(self):
        surfaces = ref.decal_normal_surfaces(self.snap, "normal-sphere")
        tilted = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
        tilted[surfaces["surface"] == 2] = (0.0, 0.0, 1.0)  # not the radial direction: the engine's N0 is whatever the capture says
        reference = ref.decal_normal_reference(self.snap, "normal-sphere", tilted)
        front = project((0.0, 1.2, 1.0))
        self.assertTrue(bool(reference["roi"][front]))
        # normalize((0, 0, 1) + (0.3054393, -0.1966527, 0)) by hand: the length is sqrt(1.131969) = 1.063939
        np.testing.assert_allclose(reference["normal"][front], (0.28708, -0.18485, 0.93990), atol=1e-4, rtol=0)
        self.assertTrue(bool((reference["roi"][surfaces["facing"] < 0.3]).sum() == 0))

    def test_p1_the_validations_of_a_perfect_away_capture_are_zero_and_the_mirrored_rig_skips_the_frame(self):
        validation = ref.decal_normal_validate(self.snap, "normal-plane", self.away_image())
        for item in ("plain", "mapped", "rotated"):
            self.assertGreater(validation[item]["pixels"], 0, item)
            self.assertLess(validation[item]["degrees"], 1e-4, item)
        self.assertIsNone(validation["sphere"])
        mirrored = ref.decal_normal_validate(self.snap, "normal-plane-mirrored", self.away_image())
        self.assertIsNone(mirrored["mapped"])
        self.assertIsNone(mirrored["rotated"])
        self.assertGreater(mirrored["plain"]["pixels"], 0)
        wrong = self.away_image()
        wrong[...] = (0.0, 1.0, 0.0)
        self.assertGreater(ref.decal_normal_validate(self.snap, "normal-plane", wrong)["mapped"]["degrees"], 5.0)  # tm tilts by 5.8 degrees

    def test_p1_the_command_line(self):
        away = self.tmp / "away.pfm"
        write_pfm(away, self.away_image())
        out = self.tmp / "out"

        def run(*argv):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return ref.main(["decal", str(self.snap), "--out", str(out), *argv])

        self.assertEqual(run("--rig", "normal-plane"), 2)  # a normal rig without --normal
        self.assertEqual(run("--rig", "normal-plane", "--normal"), 2)  # no --away
        self.assertEqual(run("--rig", "footprint", "--normal", "--away", str(away)), 2)  # another rig
        self.assertEqual(run("--rig", "normal-plane", "--normal", "--away", str(away)), 0)
        self.assertTrue((out / "decal-normal.npz").is_file())
        summary = json.loads((out / "summary.json").read_text())
        self.assertGreater(summary["roi_pixels"], 0)
        self.assertEqual(summary["rig"], "normal-plane")


# --- P4 the plans ----------------------------------------------------------------------------------------------------------------------
BINARY, OUT = pathlib.Path("/fake/phosphor-binary"), pathlib.Path("/fake/out")
BASE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --resolution 1280x720 "
        "--frames 128 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen")
MODE_U = "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off"
MODE_R = "--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off"
MODE_R_SSR = "--rt on --shadows rt --lighting restir --gi off --reflections ssr --ao off --lighting-denoise custom"  # the SSR extra replaces two values
MODE_X = "--rt on --shadows rt --lighting restir --gi off --reflections rt --ao rtao --lighting-denoise custom"
MODE_STRINGS = {"U": MODE_U, "R": MODE_R, "X": MODE_X}
LERP, EMISSION_GUIDE = "--debug-decals-corrupt normal-lerp", "--debug-decals-corrupt emission-guide"
SSR = "--reflections ssr --lighting-denoise custom"
APPLE9, ASYNC, TRANSIENTS = "--force-family apple9", "--debug-async-compute", "--debug-graph-transients"
ATMOSPHERE = "--atmosphere on --fog on --clouds on"
OVERFLOW = "--debug-meshlets 1 --debug-meshlets-corrupt count"
PL = "decal-normal-plane"
PLH, PLM, PLA, PLMA, PLX = PL + "-half", PL + "-mirrored", PL + "-away", PL + "-mirrored-away", PL + "-rtrefl"
SP = "decal-normal-sphere"
SPA = SP + "-away"
EM, EMA, EMU, EMAU = "decal-emission", "decal-emission-away", "decal-emission-unlit", "decal-emission-away-unlit"
FP, FPA = "decal-footprint", "decal-footprint-away"
GN, RN, GE, HDR = "guide-normal", "resolve-normal", "guide-emission", "hdr"
# (name, scene, signal, mode, extras, snap): the plans of brief 40b item 3, typed
PLAN_ROWS = {
    "normal": [("G-guide-normal", PL, GN, "R", "", True), ("W-guide-normal", PLA, GN, "R", "", False),
               ("S-guide-normal", SP, GN, "R", "", True), ("V-guide-normal", SPA, GN, "R", "", False)],
    "normal-half": [("H-guide-normal", PLH, GN, "R", "", True), ("W-guide-normal", PLA, GN, "R", "", False)],
    "normal-mirrored": [("M-guide-normal", PLM, GN, "R", "", True), ("N-guide-normal", PLMA, GN, "R", "", False)],
    "normal-apple9": [("A-guide-normal", SP, GN, "R", APPLE9, True), ("S-guide-normal", SP, GN, "R", "", False),
                      ("V-guide-normal", SPA, GN, "R", "", False)],
    "normal-resolve": [("G-guide-normal", PL, GN, "R", "", True), ("G-resolve-normal", PL, RN, "R", "", False),
                       ("W-guide-normal", PLA, GN, "R", "", False), ("S-guide-normal", SP, GN, "R", "", True),
                       ("S-resolve-normal", SP, RN, "R", "", False), ("V-guide-normal", SPA, GN, "R", "", False)],
    "normal-rtrefl": [("G-guide-normal", PL, GN, "R", "", False), ("X-guide-normal", PLX, GN, "X", "", False)],
    "normal-async": [("G-guide-normal", PL, GN, "R", "", False), ("G-guide-normal-async", PL, GN, "R", ASYNC, False)],
    "normal-transients": [("G-guide-normal", PL, GN, "R", "", False), ("G-guide-normal-transients", PL, GN, "R", TRANSIENTS, False)],
    "outside-normal": [("G-guide-normal", PL, GN, "R", "", True), ("W-guide-normal", PLA, GN, "R", "", False),
                       ("G-resolve-normal", PL, RN, "R", "", False), ("W-resolve-normal", PLA, RN, "R", "", False),
                       ("S-guide-normal", SP, GN, "R", "", True), ("V-guide-normal", SPA, GN, "R", "", False),
                       ("S-resolve-normal", SP, RN, "R", "", False), ("V-resolve-normal", SPA, RN, "R", "", False)],
    "outside-shade": [("E-guide-normal", EM, GN, "R", "", False), ("F-guide-normal", EMA, GN, "R", "", False),
                      ("E-resolve-normal", EM, RN, "R", "", False), ("F-resolve-normal", EMA, RN, "R", "", False),
                      ("K-guide-normal", FP, GN, "R", "", False), ("L-guide-normal", FPA, GN, "R", "", False)],
    "emission": [("E-hdr", EM, HDR, "R", "", True), ("F-hdr", EMA, HDR, "R", "", False)],
    "emission-guide": [("E-guide-emission", EM, GE, "R", "", False), ("F-guide-emission", EMA, GE, "R", "", False),
                       ("E-guide-emission-ssr", EM, GE, "R", SSR, False), ("F-guide-emission-ssr", EMA, GE, "R", SSR, False)],
    "emission-ssr": [("E-hdr-ssr", EM, HDR, "R", SSR, True), ("F-hdr-ssr", EMA, HDR, "R", SSR, False),
                     ("E-hdr-ssr-control", EM, HDR, "R", SSR + " " + EMISSION_GUIDE, False)],
    "emission-overflow": [("O-hdr", EM, HDR, "R", OVERFLOW, True), ("P-hdr", EMA, HDR, "R", OVERFLOW, False)],
    "emission-unlit": [("U-hdr", EMU, HDR, "U", "", True), ("Q-hdr", EMAU, HDR, "U", "", False),
                       ("UO-hdr", EMU, HDR, "U", OVERFLOW, False), ("QO-hdr", EMAU, HDR, "U", OVERFLOW, False)],
    "emission-fog": [("E-hdr-fog", EM, HDR, "R", ATMOSPHERE, True), ("F-hdr-fog", EMA, HDR, "R", ATMOSPHERE, False)],
}
CONTROL_ROWS = {  # (rig, control) -> the runs the control needs
    ("normal", "normal-lerp"): [("S-guide-normal-lerp", SP, GN, "R", LERP, True), ("V-guide-normal", SPA, GN, "R", "", False)],
    ("emission-guide", "emission-guide"): [("E-guide-emission-control", EM, GE, "R", EMISSION_GUIDE, False),
                                           ("F-guide-emission", EMA, GE, "R", "", False)],
}
FORCED = {"emission-overflow": {"O-hdr", "P-hdr"}, "emission-unlit": {"UO-hdr", "QO-hdr"}}  # the runs that carry `dc.OVERFLOW`


def literal(row):
    """The command of a run, typed from the brief (the binary included): the SSR extra replaces two values of the R mode string, every other
    extra is appended."""
    name, scene, signal, mode, extras, snap = row
    ssr = SSR in extras
    rest = extras.replace(SSR, "").split()
    command = [str(BINARY)] + BASE.format(scene=scene).split() + (MODE_R_SSR if ssr else MODE_STRINGS[mode]).split() + rest + [
        "--capture-linear", f"{OUT}/{name}.pfm", "--capture-linear-frame", "127", "--capture-linear-signal", signal]
    if snap:
        command += ["--export-reference", f"{OUT}/{name}-snap", "--export-reference-frame", "127"]
    return command + ["--report", f"{OUT}/{name}.json"]


def describe(runs):
    return [(run.name, run.scene, run.signal, mode, " ".join(run.extras), run.snap) for run, mode in runs]


class PlanCases(TempCase):
    def check_runs(self, runs, rows):
        self.assertEqual(describe(runs), rows)
        for (run, mode), row in zip(runs, rows):
            self.assertEqual(dc.build_command(BINARY, OUT, run, mode, False), literal(row), run.name)

    def test_p4_every_rig_is_the_typed_table(self):
        self.assertEqual(sorted(shade.RIGS), sorted(PLAN_ROWS))
        for rig, rows in PLAN_ROWS.items():
            with self.subTest(rig=rig):
                self.check_runs(shade.RIGS[rig]["runs"], rows)
                self.assertEqual(set(shade.RIGS[rig].get("forced", ())), FORCED.get(rig, set()))
        self.assertEqual([len(PLAN_ROWS[rig]) for rig in ("outside-normal", "normal-resolve")], [8, 6])

    def test_p4_the_control_runs(self):
        self.assertEqual(dict(shade.CONTROLS), {"normal-lerp": ("normal",), "emission-guide": ("emission-guide",)})
        for (rig, control), rows in CONTROL_ROWS.items():
            with self.subTest(rig=rig, control=control):
                self.check_runs(shade.control_runs(rig, control), rows)

    def test_p4_the_decal_counts_of_the_rigs(self):  # brief 40 "Frozen for brief 40b": 1 decal on the normal rigs, 3 on the emission rigs
        for rig, rows in PLAN_ROWS.items():
            for row in rows:
                scene = row[1]
                expected = 1 if scene.startswith("decal-normal-") else 3
                self.assertEqual(dc.expected_count(dc.Run(row[0], scene, row[2])), expected, scene)

    def test_p4_usage_errors_exit_2(self):
        binary = str(pathlib.Path(__file__).resolve())  # any existing file
        out = str(self.tmp / "out")
        for argv in ([binary, out, "nonsense"], [binary, out, "normal-half", "--control", "normal-lerp"],
                     [binary, out, "normal", "--control", "bogus"], [binary, out, "normal", "--control"], [binary, out],
                     [binary, out, "emission", "--control", "emission-guide"], [str(self.tmp / "missing"), out, "normal"], []):
            with self.subTest(argv=argv):
                self.assertEqual(self.main(argv), 2)
        self.assertFalse((pathlib.Path(out) / "summary.json").exists())

    def main(self, argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return shade.main(argv)


# --- P6 the key module -----------------------------------------------------------------------------------------------------------------
KEY_TABLE = {  # key -> (gate, threshold, controls, rig): brief 40b item 5, typed
    "dec-normal": ("DEC-4", "dec4", ["normal-lerp"], "normal"),
    "decal-normal-plane-half": ("DEC-4", "dec4", [], "normal-half"),
    "decal-normal-plane-mirrored": ("DEC-4", "dec4", [], "normal-mirrored"),
    "decal-normal-sphere-apple9": ("DEC-4", "dec4", [], "normal-apple9"),
    "decal-normal-resolve": (None, None, [], "normal-resolve"),
    "decal-normal-plane-rtrefl": (None, None, [], "normal-rtrefl"),
    "decal-normal-plane-async": (None, None, [], "normal-async"),
    "decal-normal-plane-transients": (None, None, [], "normal-transients"),
    "decal-normal-outside": ("DEC-3", "dec3", [], "outside-normal"),
    "decal-shade-outside": ("DEC-3", "dec3", [], "outside-shade"),
    "dec-emission": ("DEC-7", "dec7", [], "emission"),
    "dec-emission-guide": ("DEC-7", "dec7", ["emission-guide"], "emission-guide"),
    "dec-emission-ssr": ("DEC-7", "dec7", [], "emission-ssr"),
    "dec-emission-overflow": ("DEC-7", "dec7", [], "emission-overflow"),
    "decal-emission-unlit": (None, None, [], "emission-unlit"),
    "decal-emission-fog": (None, None, [], "emission-fog"),
}
NOT_GATED = ("decal-emission-unlit", "decal-emission-fog")
NUMBER_PATTERN = r"[0-9]\.[0-9]|e-[0-9]"  # gate 40B-NO-NUMBER-IN-KEYS


def load_module(path):
    spec = importlib.util.spec_from_file_location("keys_40_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class KeyModuleCases(TempCase):
    def test_p6_the_key_module(self):
        registry = f16_check.load_registry()
        self.assertIn("40", registry.modules)
        module = load_module(REPO / "tools/f16_keys/40.py")
        self.assertEqual(sorted(module.KEYS), sorted(KEY_TABLE))
        for name, (gate, threshold, controls, rig) in KEY_TABLE.items():
            with self.subTest(key=name):
                spec = module.KEYS[name]
                self.assertEqual((spec["owner"], spec["kind"], spec["scene"], spec["gate"], spec["threshold"], spec["controls"], spec["rig"]),
                                 ("40", "script", None, gate, threshold, controls, rig))
                self.assertEqual(spec["script"], "tools/f16_decal_shade_check.sh")
                self.assertTrue((REPO / spec["script"]).is_file())
                self.assertEqual(spec["gated"], name not in NOT_GATED)
                self.assertEqual(registry.keys[name]["module"], "40")
                self.assertIn(name, registry.activated)
                self.assertIn(name, module.ACTIVATES)
                self.assertIn(rig, shade.RIGS)
                for control in controls:
                    self.assertIn(rig, shade.CONTROLS[control])
        self.assertEqual(sorted(module.ACTIVATES), sorted(list(KEY_TABLE) + ["dec-overflow-normal", "pending:DEC-4:40", "pending:DEC-7:40"]))
        for retired in ("pending:DEC-4:40", "pending:DEC-7:40"):
            self.assertIn(retired, registry.retired)
        self.assertIn("dec-overflow-normal", registry.activated)
        self.assertEqual(registry.keys["dec-overflow-normal"]["owner"], "40")
        f16_check.check_gate_coverage(registry, f16_check.THRESHOLDS)
        for gate in ("DEC-4", "DEC-7"):
            keys = [n for n, s in registry.keys.items() if s["gate"] == gate and n not in registry.retired]
            self.assertTrue(keys, gate)
            self.assertTrue(any(registry.keys[n]["controls"] for n in keys), gate)

    def test_p6_the_derived_dec_overflow_keys_are_active_per_rig(self):
        registry = f16_check.load_registry()
        for rig in ("decal-normal-plane", "decal-normal-sphere"):
            name = f"dec-overflow-normal/rig={rig}"
            self.assertEqual(f16_check.select(registry, [name]), [name])
            self.assertIn(name, registry.activated)
            self.assertEqual(registry.keys[name]["rig"], rig)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = f16_check.main(["--out", str(self.tmp / "plan"), "--only", "dec-overflow-normal/rig=decal-normal-plane"])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("# dec-overflow-normal/rig=decal-normal-plane: active (ticket 40, gate DEC-6)", out.getvalue())

    def test_p6_the_module_text_has_two_markers_and_no_number(self):
        lines = (REPO / "tools/f16_keys/40.py").read_text().splitlines()
        self.assertEqual((lines.count("# f16-keys begin"), lines.count("# f16-keys end")), (1, 1))
        inside = lines[lines.index("# f16-keys begin"):lines.index("# f16-keys end")]
        self.assertGreater(len(inside), len(KEY_TABLE))
        self.assertEqual([line for line in inside if re.search(NUMBER_PATTERN, line)], [])
        for line in inside[2:-1]:  # "KEYS = {" ... "}": one line per key, the field order of 04's lines
            fields = ['"gate"', '"kind"', '"owner"', '"threshold"', '"controls"', '"scene"', '"gated"', '"script"', '"rig"']
            self.assertEqual([line.index(f) for f in fields], sorted(line.index(f) for f in fields), line)
        self.assertTrue(re.search(NUMBER_PATTERN, '"k": {"threshold": 0.02}'))  # the canary: the pattern hits a number

    def test_p6_without_40_the_registry_does_not_know_dec_normal(self):  # the in-test mirror of gate 40B-KEYS-PLANNED's control
        keys = self.tmp / "keys"
        keys.mkdir()
        for path in sorted((REPO / "tools/f16_keys").glob("*.py")):
            if path.name != "40.py":
                shutil.copy(path, keys / path.name)
        registry = f16_check.load_registry(keys)
        with self.assertRaises(f16_check.RegistryError) as caught:
            f16_check.select(registry, ["dec-normal"])
        self.assertIn("unknown key 'dec-normal'", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
