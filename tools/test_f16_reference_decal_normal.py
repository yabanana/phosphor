#!/usr/bin/env python3
"""Tests of the normal decal reference of tools/f16_reference.py (`decal --normal`).

Every expected value is typed here from the drafter's double computation of the engine maths (gradients and bends) or from hand arithmetic (the
projection of a typed point through the stage camera), never produced by the code under test.  The synthetic snapshots are `scene.json` files of
schema 1 with the stage camera of 64 x 32; captures are PFMs written with the bottom row first (src/renderer/offline_reference.cpp:115-124).

  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_reference_decal_normal.py [Class ...]
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
