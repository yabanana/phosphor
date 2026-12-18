#!/usr/bin/env python3
"""F16 ticket 39 (brief 39b): tests of the textured decal reference (tools/f16_reference.py, `decal --textured`), of the DEC-5 backend
tools/f16_decal_texture.py and of the key module tools/f16_keys/39.py.

Every expected value is typed here from hand arithmetic (a 4 x 4 texture sampled by hand, the plane hits of a typed eye and ray, the engine's
procedural textures written out) or comes from 38b3's own reference (`decal_reference`, `_decal_hits`), never from re-running the section under
test.  The synthetic snapshots are `scene.json` files of schema 1 with a pinhole camera of 64 x 32 and exported-texture PFMs written with the
bottom row first (src/renderer/offline_reference.cpp:115-124).  The end-to-end cases (P8) run the backend's `main` in process against a
`fake-renderer` shell script (no GPU, no lock, the wrapper is never run) that prints exactly the forms the engine prints.

Run offline (also `ctest -R f16_decal_texture_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_decal_texture.py [Class ...]
"""
from __future__ import annotations

import atexit
import contextlib
import importlib.util
import io
import json
import math
import os
import pathlib
import re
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
import f16_decal_check as dc  # noqa: E402
import f16_decal_overflow as overflow  # noqa: E402
import f16_decal_texture as tex  # noqa: E402
import f16_reference as ref  # noqa: E402


# --- synthetic snapshots -------------------------------------------------------------------------------------------------------------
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


def write_pfm(path, image):
    """A little-endian colour PFM, bottom row first (the exporter's order)."""
    image = np.asarray(image, dtype=np.float32)
    header = f"PF\n{image.shape[1]} {image.shape[0]}\n-1.0\n".encode()
    pathlib.Path(path).write_bytes(header + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes())


def write_chain(root, index, levels, omit=()):
    """`levels` = [(rgb (h, w, 3), alpha (h, w))]: level 0 is texture_<i>.pfm / alpha_<i>.pfm, level L is ..._mip<L>.pfm (alpha in all three channels)."""
    for level, (rgb, alpha) in enumerate(levels):
        if level in omit:
            continue
        suffix = "" if level == 0 else f"_mip{level}"
        write_pfm(pathlib.Path(root) / f"texture_{index}{suffix}.pfm", rgb)
        write_pfm(pathlib.Path(root) / f"alpha_{index}{suffix}.pfm", np.repeat(np.asarray(alpha)[..., None], 3, axis=2))


def flat_levels(size, rgb, alpha):
    levels = []
    while True:
        levels.append((np.full((size, size, 3), rgb, dtype=np.float64), np.full((size, size), alpha, dtype=np.float64)))
        if size == 1:
            return levels
        size //= 2


def make_textures(root, omit_levels=(), third=False, lone=False):
    """The four 1 x 1 default textures at 0-3, T1 at 4 (level 0 zero except the texel (x 3, y 0) = (0.25, 0.5, 0.75, alpha 0.5)), T2 at 5."""
    pathlib.Path(root).mkdir(parents=True, exist_ok=True)
    for index in range(4):
        write_chain(root, index, flat_levels(1, (0.5, 0.5, 0.5), 1.0))
    t1 = flat_levels(256, (0.125, 0.125, 0.125), 1.0)
    t1[0][0][...] = 0.0
    t1[0][0][0, 3] = (0.25, 0.5, 0.75)
    t1[0][1][0, 3] = 0.5
    write_chain(root, 4, t1, omit=omit_levels)
    if not lone:
        write_chain(root, 5, flat_levels(256, (0.7, 0.7, 0.7), 1.0))
    if third:
        write_chain(root, 6, flat_levels(256, (0.3, 0.3, 0.3), 1.0))
    return pathlib.Path(root)


class TempCase(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-texture-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


# --- P1 textures ----------------------------------------------------------------------------------------------------------------------
class TextureCases(TempCase):
    def test_p1_the_two_large_textures_are_read_row_zero_first(self):
        root = make_textures(self.tmp / "ok")
        textures = ref.decal_textured_textures(root)
        self.assertEqual(len(textures), 2)
        self.assertEqual([len(chain) for chain in textures], [9, 9])
        self.assertEqual([chain[0].shape for chain in textures], [(256, 256, 4)] * 2)
        self.assertEqual([chain[8].shape for chain in textures], [(1, 1, 4)] * 2)
        np.testing.assert_array_equal(textures[0][0][0, 3], [0.25, 0.5, 0.75, 0.5])  # row 0 = v near 0, column 3
        np.testing.assert_array_equal(textures[0][0][3, 0], [0.0, 0.0, 0.0, 1.0])  # not transposed
        np.testing.assert_array_equal(textures[0][1][0, 0], [0.125, 0.125, 0.125, 1.0])
        np.testing.assert_allclose(textures[1][0][255, 255], [0.7, 0.7, 0.7, 1.0], atol=1e-7)
        # refusals: a missing mip, a third 256 x 256 texture, a lone texture
        for name, folder in (("a missing mip", make_textures(self.tmp / "mip", omit_levels=(5,))),
                             ("a third texture", make_textures(self.tmp / "third", third=True)),
                             ("a lone texture", make_textures(self.tmp / "lone", lone=True))):
            with self.subTest(case=name), self.assertRaises(ref.ReferenceRefused):
                ref.decal_textured_textures(folder)


# --- P2 surfaces ----------------------------------------------------------------------------------------------------------------------
# Plane ids: 0 floor, 1 wall, 2 box top, 3 box x = 1.7, 4 box x = 2.7, 5 box z = -0.2, 6 box z = 0.8 (the box x 1.7..2.7, y 0..0.5, z -0.2..0.8).
ON_PLANES = [((1.0, 0.0, 1.0), 0), ((0.0, 1.0, -2.0), 1), ((2.2, 0.5, 0.3), 2), ((1.7, 0.25, 0.3), 3), ((2.7, 0.25, 0.3), 4),
             ((2.2, 0.25, -0.2), 5), ((2.2, 0.25, 0.8), 6)]
OFF_PLANES = [(1.0, 3e-3, 1.0), (0.0, 1.0, -2.0 + 3e-3), (2.2, 0.5 + 3e-3, 0.3), (1.7 - 3e-3, 0.25, 0.3), (2.7 + 3e-3, 0.25, 0.3),
              (2.2, 0.25, -0.2 - 3e-3), (2.2, 0.25, 0.8 + 3e-3)]


class SurfaceCases(unittest.TestCase):
    def classify(self, points, valid=None):
        positions = np.array([points], dtype=np.float64)
        ok = np.ones(positions.shape[:2], dtype=bool) if valid is None else np.array([valid])
        plane, depth = ref.decal_surfaces(positions, ok, STAGE_CAMERA)
        return plane[0].tolist(), depth[0]

    def test_p2_each_plane_has_its_id_and_the_tolerance_is_enforced(self):
        planes, depth = self.classify([p for p, _ in ON_PLANES])
        self.assertEqual(planes, [k for _, k in ON_PLANES])
        planes, _ = self.classify(OFF_PLANES)
        self.assertEqual(planes, [-1] * 7)  # 3e-3 off its own plane: more than the 2e-3 tolerance
        # view depth (P - eye) . f of the origin: (0, -2.5, -4) . (0, -2, -4) / sqrt(20) = 21 / sqrt(20)
        planes, depth = self.classify([(0.0, 0.0, 0.0)])
        self.assertAlmostEqual(float(depth[0]), 4.69574275, places=6)

    def test_p2_a_box_face_is_a_rectangle_widened_by_the_tolerance(self):
        planes, _ = self.classify([(1.7, 0.25, 0.8 + 3e-3), (1.7, 0.25, 0.8 + 1e-3), (1.7, 0.25, -0.2 - 3e-3), (1.7, 0.25, -0.2 - 1e-3),
                                   (1.7, 0.5 + 3e-3, 0.3)])
        self.assertEqual(planes, [-1, 3, -1, 3, -1])  # off the floor and the wall: outside the rectangle is no plane at all
        planes, _ = self.classify([(1.7, 0.25, 0.3)], valid=[False])
        self.assertEqual(planes, [-1])  # an invalid record has no plane either


# --- P3 gradients ---------------------------------------------------------------------------------------------------------------------
EYE = np.array([0.0, 2.5, 4.0])


class GradientCases(unittest.TestCase):
    def central(self, eye, d, ray, normal, offset):
        plus = ref._decal_plane_hit(eye, d + 0.5 * ray, normal, offset)[1]
        minus = ref._decal_plane_hit(eye, d - 0.5 * ray, normal, offset)[1]
        return plus - minus

    def test_p3_the_closed_form_agrees_with_central_differences_of_the_hits(self):
        ray_dx, ray_dy = np.array([1.0e-3, 2.0e-4, 0.0]), np.array([0.0, -1.0e-3, 3.0e-4])
        cases = ((EYE, np.array([[0.1, -0.5, -1.0]]), np.array([0.0, 1.0, 0.0]), 0.0),  # the floor
                 (np.zeros(3), np.array([[1.0, 1.0, -0.2]]), np.array([0.6, 0.8, 0.0]), 1.0))  # a tilted plane n . P = 1
        for eye, d, normal, offset in cases:
            with self.subTest(normal=normal.tolist()):
                t, point = ref._decal_plane_hit(eye, d, normal, offset)
                dpdx, dpdy, grazing = ref._decal_position_gradients(eye, ray_dx, ray_dy, normal, t, point)
                self.assertFalse(bool(grazing[0]))
                np.testing.assert_allclose(dpdx[0], self.central(eye, d, ray_dx, normal, offset)[0], rtol=1e-6, atol=1e-9)
                np.testing.assert_allclose(dpdy[0], self.central(eye, d, ray_dy, normal, offset)[0], rtol=1e-6, atol=1e-9)
        # hand values of the floor case: t = 2.5 / 0.5 = 5, P = (0.5, 0, -1), dP/dx = (5.2e-3, 0, -2e-3)
        t, point = ref._decal_plane_hit(EYE, np.array([[0.1, -0.5, -1.0]]), np.array([0.0, 1.0, 0.0]), 0.0)
        np.testing.assert_allclose(point[0], [0.5, 0.0, -1.0], atol=1e-12)
        dpdx, _, _ = ref._decal_position_gradients(EYE, ray_dx, ray_dy, np.array([0.0, 1.0, 0.0]), t, point)
        np.testing.assert_allclose(dpdx[0], [5.2e-3, 0.0, -2.0e-3], atol=1e-9)

    def test_p3_grazing_below_1e_minus_4_replaces_the_gradients_by_the_unit_ones(self):
        eye, normal = np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0])
        ray = np.array([1.0e-3, 0.0, 0.0])
        flags = []
        for slope in (5e-5, 2e-4):  # |n . D| / |D| of the hit
            d = np.array([[0.0, -slope, -1.0]])
            t, point = ref._decal_plane_hit(eye, d, normal, 0.0)
            dpdx, dpdy, grazing = ref._decal_position_gradients(eye, ray, ray, normal, t, point)
            flags.append(bool(grazing[0]))
            identity, extent = np.eye(3), np.array([2.0, 4.0, 1.0])
            grads = ref._decal_uv_gradients(dpdx, dpdy, identity, extent, grazing)
            if grazing[0]:
                self.assertEqual([float(g[0]) for g in grads], [1.0, 0.0, 0.0, 1.0])
        self.assertEqual(flags, [True, False])
        # not grazing: du/dx = 0.02 / 2, dv/dx = 0 / 4, du/dy = 0, dv/dy = 0.08 / 4
        grads = ref._decal_uv_gradients(np.array([[0.02, 0.0, 0.04]]), np.array([[0.0, 0.08, 0.0]]), np.eye(3), np.array([2.0, 4.0, 1.0]),
                                        np.array([False]))
        np.testing.assert_allclose([float(g[0]) for g in grads], [0.01, 0.0, 0.0, 0.02], atol=1e-15)
        # LOD = log2(max(|(du/dx 256, dv/dx 256)|, |(du/dy 256, dv/dy 256)|)) + log2(mip scale) = log2(5.12) + 1; grazing: log2(256) = 8, no scale
        lod = ref._decal_lod(grads, 256, 256, 2.0, np.array([False]))
        self.assertAlmostEqual(float(lod[0]), 2.356143810225275 + 1.0, places=9)
        unit = ref._decal_uv_gradients(np.zeros((1, 3)), np.zeros((1, 3)), np.eye(3), np.ones(3), np.array([True]))
        self.assertAlmostEqual(float(ref._decal_lod(unit, 256, 256, 2.0, np.array([True]))[0]), 8.0, places=12)


# --- P4 filtering ---------------------------------------------------------------------------------------------------------------------
def chain_4x4():
    """Channel 0 = (4 y + x) / 16 on the 4 x 4 level; the 2 x 2 level 0.1 0.2 / 0.3 0.4; the 1 x 1 level 0.8 (channels 1-3: 0, 0, alpha 1)."""
    level0 = np.zeros((4, 4, 4))
    level0[..., 3] = 1.0
    for y in range(4):
        for x in range(4):
            level0[y, x, 0] = (4 * y + x) / 16.0
    level1 = np.zeros((2, 2, 4))
    level1[..., 3] = 1.0
    level1[..., 0] = [[0.1, 0.2], [0.3, 0.4]]
    level2 = np.zeros((1, 1, 4))
    level2[..., 3] = 1.0
    level2[..., 0] = 0.8
    return [level0, level1, level2]


class FilterCases(unittest.TestCase):
    def sample(self, u, v, lod):
        return float(ref._decal_sample(chain_4x4(), np.array([u]), np.array([v]), np.array([lod]))[0][0])

    def test_p4_a_magnified_sample_is_the_bilinear_level_zero_value(self):
        # u = 0.3, v = 0.6: texel coordinates (0.7, 1.9): fx = 0.7 between columns 0 and 1, fy = 0.9 between rows 1 and 2
        # top = 0.25 + 0.0625 * 0.7, bottom = 0.5 + 0.0625 * 0.7, value = top + (bottom - top) * 0.9 = 0.51875
        self.assertAlmostEqual(self.sample(0.3, 0.6, -2.0), 0.51875, places=12)  # LOD < 0 is level 0
        self.assertAlmostEqual(self.sample(0.3, 0.6, 0.0), 0.51875, places=12)

    def test_p4_a_fractional_lod_is_the_lerp_of_two_levels(self):
        # level 1 at (0.3, 0.6): coordinates (0.1, 0.7): top 0.1 + 0.1 * 0.1 = 0.11, bottom 0.3 + 0.01 = 0.31, value 0.11 + 0.2 * 0.7 = 0.25
        # level 2 is 0.8 everywhere; LOD 1.5 is the mean of the two bilinear values
        self.assertAlmostEqual(self.sample(0.3, 0.6, 1.0), 0.25, places=12)
        self.assertAlmostEqual(self.sample(0.3, 0.6, 1.5), (0.25 + 0.8) / 2.0, places=12)
        self.assertAlmostEqual(self.sample(0.3, 0.6, 2.0), 0.8, places=12)

    def test_p4_clamp_to_edge_does_not_wrap(self):
        # u = 0.999: x = 3.496, the second column clamps to column 3; v = 0.1: y = -0.1, both rows clamp to row 0: value = texel (3, 0) = 0.1875
        got = self.sample(0.999, 0.1, 0.0)
        self.assertAlmostEqual(got, 0.1875, places=12)
        wrapped = 0.1875 * (1.0 - 0.496)  # the same sample with a wrap rule would lerp towards column 0 (value 0): 0.0945
        self.assertGreater(abs(got - wrapped), 0.09)


# --- P5 validation (b): white textures reproduce 38b3's blending array ---------------------------------------------------------------
def white_chain(sizes=(4, 2, 1)):
    return [np.ones((size, size, 4)) for size in sizes]


class WhiteTextureCases(TempCase):
    def setUp(self):
        super().setUp()
        self.root = write_scene(self.tmp / "snapshot", STAGE_CAMERA)
        plane, point = ref._decal_hits(ref.decal_read_camera(self.root))  # 38b3's own plane hits
        self.positions, self.valid = point, plane >= 0
        self.expected = ref.decal_reference(self.root, "footprint")

    def textured(self, t1):
        return ref.decal_textured_reference(self.root, self.positions, self.valid, "textured", 1.0, table=ref.DECAL_TABLE,
                                            textures=[t1, white_chain()])

    def test_p5_white_textures_reproduce_the_blending_array_exactly(self):
        out = self.textured(white_chain())
        footprint = np.asarray(self.expected["inside"]) != 0
        self.assertGreater(int(footprint.sum()), 20)
        np.testing.assert_array_equal(out["inside"], self.expected["inside"])
        np.testing.assert_array_equal(out["plane"][self.valid], np.asarray(self.expected["plane"])[self.valid])
        self.assertTrue(np.array_equal(out["albedo"], self.expected["albedo"]))
        self.assertTrue(np.array_equal(out["material"], self.expected["material"]))

    def test_p5_control_a_darker_level_zero_differs_on_the_footprint(self):
        t1 = white_chain()
        t1[0][..., :3] *= 0.5
        out = self.textured(t1)
        footprint = np.asarray(self.expected["inside"]) != 0
        differs = (out["albedo"] != self.expected["albedo"]).any(axis=2)
        self.assertGreater(int((differs & footprint).sum()), int(footprint.sum()) // 2)
        self.assertEqual(int((differs & ~footprint).sum()), 0)


# --- P6 ROI_edge ----------------------------------------------------------------------------------------------------------------------
class EdgeCases(unittest.TestCase):
    def edges(self, far_z):
        camera = make_camera((0.0, 2.0, 5.0), (0.0, 0.0, -1.0), 60.0, 30, 12)
        positions = np.zeros((12, 30, 3))
        for column in range(30):
            positions[:, column] = (-2.9 + 0.2 * column, 0.0, 0.0 if column < 15 else far_z)  # on the floor, view depth 5 - z
        plane, depth = ref.decal_surfaces(positions, np.ones((12, 30), dtype=bool), camera)
        self.assertTrue((plane == 0).all())
        return ref._decal_depth_edges(depth, plane >= 0)

    def test_p6_a_12_percent_step_marks_the_pixels_within_two_pixels_of_it(self):
        expected = np.zeros((12, 30), dtype=bool)
        expected[:, 12:18] = True  # the step lies between columns 14 and 15, radius 2 on both sides
        np.testing.assert_array_equal(self.edges(-0.6), expected)  # depth 5.0 -> 5.6

    def test_p6_a_0_3_percent_step_marks_nothing(self):
        self.assertFalse(self.edges(-0.015).any())  # depth 5.0 -> 5.015


# --- P7 the backend's plans -----------------------------------------------------------------------------------------------------------
BASE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --resolution 1280x720 "
        "--frames 128 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen")
MODE_STRINGS = {
    "U": "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off",
    "C": "--rt on --shadows rt --lighting clustered --gi off --reflections off --ao off --lighting-denoise off",
    "R": "--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off",
}
BINARY, OUT = pathlib.Path("/fake/phosphor-binary"), pathlib.Path("/fake/out")
QUAD, APPLE9, ASYNC, TRANSIENTS = ("--debug-decals-corrupt quad-derivatives", "--force-family apple9", "--debug-async-compute",
                                   "--debug-graph-transients")
TEMPORAL = "--post --upscaler temporal"
T, MIRRORED, AWAY = "decal-textured", "decal-textured-mirrored", "decal-textured-away"
GUIDE_SIGNALS = ("guide-albedo", "guide-normal", "guide-material", "guide-emission")


def three(scene, mode="R", extras="", tag="G", names=("guide-albedo", "guide-material", "shadow-position")):
    return [(f"{tag}-{names[0]}", scene, names[0], mode, extras, True), (f"{tag}-{names[1]}", scene, names[1], mode, extras, False),
            (f"{tag}-{names[2]}", scene, names[2], mode, extras, False)]


def quad_rows():
    rows = three(T, extras=QUAD)
    rows[0], rows[1] = (rows[0][0] + "-quad",) + rows[0][1:], (rows[1][0] + "-quad",) + rows[1][1:]
    rows[2] = ("G-shadow-position", T, "shadow-position", "R", "", False)  # positions do not depend on the switch
    return rows


def one_by_one_restir():
    rows = []
    for signal in ("hdr",) + GUIDE_SIGNALS:
        rows.append((f"A-{signal}", "decal-textured-1x1-restir", signal, "R", "", False))
        rows.append((f"B-{signal}", "decal-equals-material-restir-ref", signal, "R", "", False))
    return rows


PLAN_ROWS = {  # rig -> (name, scene, signal, mode, extras, snap): the table of brief 39b item 3, typed
    "textured": three(T),
    "textured-mirrored": three(MIRRORED),
    "textured-clustered": [("G-guide-albedo", T, "guide-albedo", "R", "", False),
                           ("C-guide-albedo", "decal-textured-clustered", "guide-albedo", "C", "", False)],
    "textured-apple9": three(T, extras=APPLE9, tag="A") + [("G-guide-albedo", T, "guide-albedo", "R", "", False),
                                                          ("G-guide-material", T, "guide-material", "R", "", False)],
    "textured-async": [("G-guide-albedo", T, "guide-albedo", "R", "", False), ("G-guide-albedo-async", T, "guide-albedo", "R", ASYNC, False)],
    "textured-transients": [("G-guide-albedo", T, "guide-albedo", "R", "", False),
                            ("G-guide-albedo-transients", T, "guide-albedo", "R", TRANSIENTS, False)],
    "textured-alpha-edge": three(T) + [("W-guide-albedo", AWAY, "guide-albedo", "R", "", False),
                                       ("W-guide-material", AWAY, "guide-material", "R", "", False)],
    "textured-1x1-unlit": [("A-hdr", "decal-textured-1x1-unlit", "hdr", "U", "", False),
                           ("B-hdr", "decal-equals-material-unlit-ref", "hdr", "U", "", False)],
    "textured-1x1-restir": one_by_one_restir(),
    "textured-unlit-temporal": [("U-hdr", "decal-textured-unlit", "hdr", "U", "", False),
                                ("T-hdr", "decal-textured-unlit", "hdr", "U", TEMPORAL, False)],
}
CONTROL_ROWS = {("textured", "quad-derivatives"): quad_rows()}


def literal(name, scene, signal, mode, extras="", snap=False, frame=127):
    """The command of a run, typed from the brief (the binary included)."""
    command = [str(BINARY)] + BASE.format(scene=scene).split() + MODE_STRINGS[mode].split() + extras.split() + [
        "--capture-linear", f"{OUT}/{name}.pfm", "--capture-linear-frame", str(frame), "--capture-linear-signal", signal]
    if snap:
        command += ["--export-reference", f"{OUT}/{name}-snap", "--export-reference-frame", str(frame)]
    return command + ["--report", f"{OUT}/{name}.json"]


def describe(runs):
    return [(run.name, run.scene, run.signal, mode, " ".join(run.extras), run.snap) for run, mode in runs]


class PlanCases(TempCase):
    def check_runs(self, runs, rows):
        self.assertEqual(describe(runs), rows)
        for (run, mode), row in zip(runs, rows):
            self.assertEqual(dc.build_command(BINARY, OUT, run, mode, False), literal(*row), run.name)

    def test_p7_every_rig_is_the_typed_table(self):
        self.assertEqual(sorted(tex.RIGS), sorted(PLAN_ROWS))
        for rig, rows in PLAN_ROWS.items():
            with self.subTest(rig=rig):
                self.check_runs(tex.RIGS[rig]["runs"], rows)
        self.assertEqual([len(PLAN_ROWS[rig]) for rig in ("textured-apple9", "textured-alpha-edge", "textured-1x1-restir")], [5, 5, 10])

    def test_p7_the_control_runs(self):
        self.assertEqual(dict(tex.CONTROLS), {"quad-derivatives": ("textured",)})
        for (rig, control), rows in CONTROL_ROWS.items():
            self.check_runs(tex.control_runs(rig, control), rows)

    def test_p7_usage_errors_exit_2(self):
        binary = str(pathlib.Path(__file__).resolve())  # any existing file
        out = str(self.tmp / "out")
        for argv in ([binary, out, "nonsense"], [binary, out, "textured-mirrored", "--control", "quad-derivatives"],
                     [binary, out, "textured", "--control", "bogus"], [binary, out, "textured", "--control"], [binary, out],
                     [str(self.tmp / "missing"), out, "textured"], []):
            with self.subTest(argv=argv):
                self.assertEqual(self.main(argv), 2)
        self.assertFalse((pathlib.Path(out) / "summary.json").exists())

    def main(self, argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return tex.main(argv)


# --- P9 the key module ----------------------------------------------------------------------------------------------------------------
KEY_TABLE = {  # key -> (gate, threshold, controls, rig): brief 39b item 5, typed
    "dec-texture": ("DEC-5", "dec5", ["quad-derivatives"], "textured"),
    "decal-textured-mirrored": ("DEC-5", "dec5", [], "textured-mirrored"),
    "decal-textured-apple9": ("DEC-5", "dec5", [], "textured-apple9"),
    "decal-textured-clustered": (None, None, [], "textured-clustered"),
    "decal-textured-async": (None, None, [], "textured-async"),
    "decal-textured-transients": (None, None, [], "textured-transients"),
    "decal-textured-alpha-edge": (None, None, [], "textured-alpha-edge"),
    "decal-textured-1x1-unlit": ("DEC-1", "dec1", [], "textured-1x1-unlit"),
    "decal-textured-1x1-restir": ("DEC-1", "dec1", [], "textured-1x1-restir"),
    "decal-textured-unlit-temporal": (None, None, [], "textured-unlit-temporal"),
}


def load_module(path):
    spec = importlib.util.spec_from_file_location("keys_39_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class KeyModuleCases(TempCase):
    def test_p9_the_key_module(self):
        registry = f16_check.load_registry()
        self.assertIn("39", registry.modules)
        module = load_module(REPO / "tools/f16_keys/39.py")
        self.assertEqual(sorted(module.KEYS), sorted(KEY_TABLE))
        for name, (gate, threshold, controls, rig) in KEY_TABLE.items():
            with self.subTest(key=name):
                spec = module.KEYS[name]
                self.assertEqual((spec["owner"], spec["kind"], spec["scene"], spec["gate"], spec["threshold"], spec["controls"], spec["rig"]),
                                 ("39", "script", None, gate, threshold, controls, rig))
                self.assertEqual(spec["script"], "tools/f16_decal_texture_check.sh")
                self.assertTrue((REPO / spec["script"]).is_file())
                self.assertEqual(spec["gated"], name != "decal-textured-unlit-temporal")
                self.assertEqual(registry.keys[name]["module"], "39")
                self.assertIn(name, registry.activated)
                self.assertIn(name, module.ACTIVATES)
                self.assertIn(rig, tex.RIGS)
                for control in controls:
                    self.assertIn(rig, tex.CONTROLS[control])
        self.assertEqual(sorted(module.ACTIVATES), sorted(list(KEY_TABLE) + ["dec-overflow-textured", "pending:DEC-5:39"]))
        self.assertIn("pending:DEC-5:39", registry.retired)
        self.assertIn("dec-overflow-textured", registry.activated)
        self.assertIn("decal-textured", overflow.SCENES)
        self.assertTrue(overflow.plan("decal-textured", None)["runs"])
        self.assertTrue(overflow.plan("decal-textured", "no-overflow")["runs"])
        dec5 = [n for n, s in registry.keys.items() if s["gate"] == "DEC-5" and n not in registry.retired]
        self.assertIn("dec-texture", dec5)
        self.assertTrue(any(registry.keys[n]["controls"] for n in dec5))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = f16_check.main(["--out", str(self.tmp / "plan"), "--only", "dec-overflow-textured/rig=decal-textured"])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("# dec-overflow-textured/rig=decal-textured: active (ticket 39, gate DEC-6)", out.getvalue())

    def test_p9_the_module_text_has_two_markers_and_no_number(self):
        lines = (REPO / "tools/f16_keys/39.py").read_text().splitlines()
        self.assertEqual((lines.count("# f16-keys begin"), lines.count("# f16-keys end")), (1, 1))
        inside = lines[lines.index("# f16-keys begin"):lines.index("# f16-keys end")]
        self.assertGreater(len(inside), len(KEY_TABLE))
        self.assertEqual([line for line in inside if re.search(r"[0-9]\.[0-9]|e-[0-9]", line)], [])
        for line in inside[2:-1]:  # "KEYS = {" ... "}": one line per key, the field order of 04's lines ("kind" before "scene")
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)


# --- P8 end to end through the fake renderer ------------------------------------------------------------------------------------------
# Engine forms the fake prints: the PIPELINES line and EXIT line (tools/f16_check.py fallback_draws / run_problems), the report keys decals.*
# (src/diagnostics/bench_report.cpp:252-260), rendering.mip_bias_last (:416), hardware.effective_capabilities, and under the control the log line
# of src/app/engine_f16_decals.cpp:71.  The snapshot folder is copied by `--export-reference DIR` (tools/test_f16_decal_check.py:284-307).
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
QUAD_TEXT = "Decals: the guides kernel applies decals with 2x2-quad UV differences (--debug-decals-corrupt quad-derivatives, ticket 39)"
FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
{ printf '%s\\n' "$@"; printf '===\\n'; } >> "$here/calls.txt"
previous=""
pfm=""
report=""
snap=""
for argument in "$@"; do
    case "$previous" in
        --capture-linear) pfm="$argument" ;;
        --report) report="$argument" ;;
        --export-reference) snap="$argument" ;;
    esac
    previous="$argument"
done
run="$(basename "$pfm" .pfm)"
canned="$here/canned/$run"
[ -f "$canned/capture.pfm" ] && cp "$canned/capture.pfm" "$pfm"
[ -f "$canned/report.json" ] && cp "$canned/report.json" "$report"
if [ -n "$snap" ] && [ -d "$canned/snapshot" ]; then cp -R "$canned/snapshot" "$snap"; fi
cat "$canned/log.txt"
exit "$(cat "$canned/exit.txt")"
"""
P8_CAMERA = make_camera((3.2, 0.3, 3.6), (0.0, -1.0, -1.0), 30.0, 64, 32)
SIGNAL_VALUE = {"hdr": (0.3, 0.3, 0.3), "guide-albedo": (0.5, 0.5, 0.5), "guide-material": (0.8, 0.0, 1.0), "guide-normal": (0.0, 1.0, 0.0),
                "guide-emission": (0.1, 0.1, 0.1)}
FIXTURE = {}


def quantise(values):
    return np.floor(np.clip(values, 0.0, 1.0) * 255.0 + 0.5) / 255.0  # std::lround of a non-negative value (decal_validation.cpp:249)


def engine_levels():
    """T1 and T2 level 0 typed from the engine's formulas (decal_validation.cpp:258-291), every mip the 2 x 2 mean of the level above."""
    coords = (np.arange(256) + 0.5) / 256.0
    ripple = np.clip(4.0 * np.sin(8.0 * math.pi * coords), -1.0, 1.0)
    c = 0.5 + 0.25 * ripple[None, :] * ripple[:, None]
    radius = np.hypot(coords[None, :] - 0.5, coords[:, None] - 0.5)
    ramp = np.clip((radius - 0.42) / (0.48 - 0.42), 0.0, 1.0)
    t1 = (np.stack([quantise(c), quantise(1.0 - c), quantise(np.full_like(c, 0.5))], axis=2), quantise(1.0 - ramp * ramp * (3.0 - 2.0 * ramp)))
    u = np.broadcast_to(coords[None, :], (256, 256))
    v = np.broadcast_to(coords[:, None], (256, 256))
    t2 = (np.stack([quantise(0.5 + 0.5 * u), quantise(0.2 + 0.6 * v), quantise((u >= 0.5).astype(np.float64))], axis=2), np.ones((256, 256)))
    chains = []
    for rgb, alpha in (t1, t2):
        levels = [(rgb, alpha)]
        while levels[-1][0].shape[0] > 1:
            r, a = levels[-1]
            n = r.shape[0] // 2
            levels.append((r.reshape(n, 2, n, 2, 3).mean(axis=(1, 3)), a.reshape(n, 2, n, 2).mean(axis=(1, 3))))
        chains.append(levels)
    return chains


def fixture():
    if FIXTURE:
        return FIXTURE
    root = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-texture-fixture-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    snapshot = write_scene(root / "snapshot", P8_CAMERA)
    for index, levels in zip((4, 5), engine_levels()):
        write_chain(snapshot, index, levels)
    plane, point = ref._decal_hits(ref.decal_read_camera(snapshot))  # 38b3's plane hits: the canned shadow-position capture
    positions = point.astype(np.float32)
    valid = plane >= 0
    reference = ref.decal_textured_reference(snapshot, positions, valid, "textured", 1.0)
    inside = np.asarray(reference["inside"]).astype(np.int64)
    footprint = valid & (inside != 0)
    roi = footprint & (np.asarray(reference["band"]) == 0)
    edge = np.asarray(reference["edge"]) != 0
    magnified = (roi & ((inside & 1) != 0) & (np.asarray(reference["lod0"]) <= -0.5) & (np.asarray(reference["alpha_zero"]) == 0))
    stage_albedo = np.where(valid[..., None], np.float32(0.5), np.float32(0.0)) * np.ones(3, dtype=np.float32)
    stage_material = np.where(valid[..., None], np.array([0.8, 0.0, 1.0], dtype=np.float32), np.float32(0.0))
    FIXTURE.update(root=snapshot, positions=positions, valid=valid, albedo=reference["albedo"].astype(np.float32),
                   material=reference["material"].astype(np.float32), inside=inside, roi=roi, edge=edge, magnified=magnified,
                   alpha_zero=np.asarray(reference["alpha_zero"]) != 0, covered=inside != 0, stage_albedo=stage_albedo.astype(np.float32),
                   stage_material=stage_material.astype(np.float32), footprint=footprint)
    return FIXTURE


def scaled(image, mask, factor):
    out = np.array(image, dtype=np.float32)
    out[mask] = out[mask] * np.float32(factor)
    return out


def one_ulp(image, y, x, channel=0):
    out = np.array(image, dtype=np.float32)
    out[y, x, channel] = np.nextafter(out[y, x, channel], np.float32(np.inf))
    return out


def merge(target, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value
    return target


class Harness(TempCase):
    WIDTH, HEIGHT = 64, 32

    def setUp(self):
        super().setUp()
        self.fix = fixture()
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.ps = self.tmp / "ps.txt"
        self.ps.write_text("")
        for patch in (mock.patch.dict(os.environ, {"F16_GPU_LOCK_PS_FILE": str(self.ps)}),
                      mock.patch.object(dc, "BASE", dc.BASE.replace("1280x720", f"{self.WIDTH}x{self.HEIGHT}")),
                      mock.patch.object(tex, "D0_MAGNIFIED_MIN_PX", 1)):
            patch.start()
            self.addCleanup(patch.stop)
        self.outdir = self.tmp / "out"
        self.rows, self.rig = {}, None

    def image_for(self, run):
        away = run.scene.endswith("-away")
        if run.signal == "guide-albedo" and "1x1" not in run.scene and "equals" not in run.scene:
            return self.fix["stage_albedo"] if away else self.fix["albedo"]
        if run.signal == "guide-material" and "1x1" not in run.scene and "equals" not in run.scene:
            return self.fix["stage_material"] if away else self.fix["material"]
        if run.signal == "shadow-position":
            return self.fix["positions"]
        return np.full((self.HEIGHT, self.WIDTH, 3), 0.0, dtype=np.float32) + np.array(SIGNAL_VALUE[run.signal], dtype=np.float32)

    def report_for(self, run):
        return {"gpu_allocations": 0, "hardware": {"effective_capabilities": "apple9" if "apple9" in run.extras else "apple10"},
                "meshlets": {"overflow_frames": 0}, "passes": [], "rendering": {"mip_bias_last": 0.0},
                "decals": {"present": True, "requested": True, "effective": True, "inactive_reason": "",
                           "count_last": 1 if "-1x1-" in run.scene or "equals-material" in run.scene else 4, "deferred_frames_total": 0,
                           "unapplied_overflow_frames_total": 0}}

    def log_for(self, run):
        return (f"[INFO] src/app/engine_f16_decals.cpp:71: {QUAD_TEXT}\n" if tex.QUAD[1] in run.extras else "") + PIPELINES + "EXIT 0\n"

    def canned(self, name, image=None, log=None, exit_code=0, report_update=None):
        run = self.rows[name]
        folder = self.tmp / "canned" / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        write_pfm(folder / "capture.pfm", self.image_for(run) if image is None else image)
        (folder / "log.txt").write_text(self.log_for(run) if log is None else log)
        (folder / "exit.txt").write_text(str(exit_code))
        (folder / "report.json").write_text(json.dumps(merge(self.report_for(run), report_update or {})))
        if run.snap:
            shutil.copytree(self.fix["root"], folder / "snapshot")

    def prepare(self, rig, control=None):
        self.rig, self.control = rig, control
        runs = tex.control_runs(rig, control) if control else tex.RIGS[rig]["runs"]
        self.rows = {run.name: run for run, _ in runs}
        for name in self.rows:
            self.canned(name)
        shutil.rmtree(self.outdir, ignore_errors=True)
        (self.tmp / "calls.txt").unlink(missing_ok=True)

    def run_main(self, control=None, rig=None):
        argv = [str(self.renderer), str(self.outdir), rig or self.rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tex.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def verdict(self, expected, control=None):
        code = self.run_main(control=control)
        self.assertEqual(code, expected, self.stdout + self.stderr)
        summary = json.loads((self.outdir / "summary.json").read_text())
        self.assertEqual(summary["exit"], expected)
        return summary


class Dec5Cases(Harness):
    def test_p8_the_canned_reference_is_met_and_publishes_its_numbers(self):
        f = self.fix
        self.assertGreater(int(f["magnified"].sum()), 0)  # the fixture has decal D0 magnified pixels (validation (a))
        self.assertGreater(int((f["roi"] & f["edge"]).sum()), 0)
        self.assertGreater(int(f["alpha_zero"].sum()), 0)
        for rig in ("textured", "textured-mirrored"):
            with self.subTest(rig=rig):
                self.prepare(rig)
                summary = self.verdict(0)
                self.assertIn("gate met", self.stdout)
                self.assertLessEqual(summary["dec5"]["p99"], 1e-6)
                self.assertEqual(summary["dec5"]["validation_a"]["pixels"], int(f["magnified"].sum()))
                self.assertTrue(summary["dec5"]["validation_c"]["ok"])
                self.assertEqual(summary["dec5"]["no_plane"], 0)
                self.assertEqual(len(summary["dec5"]["material_p99"]), 3)
                self.assertEqual([name for name in (r.name for r in self.rows.values())], ["G-guide-albedo", "G-guide-material", "G-shadow-position"])
                calls = [call for call in (self.tmp / "calls.txt").read_text().split("===\n") if call]
                self.assertEqual(len(calls), 3)
                self.assertIn("--export-reference", calls[0])
                print(f"P8 numbers: roi {summary['dec5']['roi_pixels']} footprint {summary['dec5']['footprint_pixels']} "
                      f"A0 {summary['dec5']['validation_a']['pixels']} roi_edge {summary['dec5']['roi_edge_pixels']} "
                      f"alpha_zero {int(f['alpha_zero'].sum())} validation_c {summary['dec5']['validation_c']}")

    def test_p8_five_percent_of_the_roi_with_a_ten_percent_error_fails(self):
        f = self.fix
        roi = np.zeros(f["roi"].shape, dtype=bool)
        roi.ravel()[np.flatnonzero(f["roi"].ravel())[::20]] = True
        self.prepare("textured")
        self.canned("G-guide-albedo", image=scaled(f["albedo"], roi, 1.10))
        summary = self.verdict(1)
        self.assertGreater(summary["dec5"]["p99"], 0.02)
        self.assertIn("p99", summary["reason"])

    def test_p8_validation_a_fails_alone(self):
        f = self.fix
        self.prepare("textured")
        self.canned("G-guide-albedo", image=scaled(f["albedo"], f["magnified"], 1.01))
        summary = self.verdict(1)
        self.assertLessEqual(summary["dec5"]["p99"], 0.02)  # DEC-5 itself is met
        self.assertGreater(summary["dec5"]["validation_a"]["p99"], 0.005)
        self.assertIn("validation (a)", summary["reason"])

    def test_p8_a_fixture_that_is_not_magnified_is_invalid(self):
        self.prepare("textured")
        with mock.patch.object(tex, "D0_MAGNIFIED_MIN_PX", self.HEIGHT * self.WIDTH + 1):
            summary = self.verdict(3)
        self.assertIn("validation (a)", summary["reason"])

    def test_p8_invalid_runs(self):
        f = self.fix
        self.prepare("textured")
        self.canned("G-guide-albedo", report_update={"decals": {"count_last": 3}})
        self.assertIn("count_last", self.verdict(3)["reason"])
        self.prepare("textured")
        self.canned("G-shadow-position", image=f["positions"] + np.array([0.0, 0.01, 0.0], dtype=np.float32))
        self.assertIn("no plane", self.verdict(3)["reason"])
        self.prepare("textured")
        self.canned("G-guide-albedo", report_update={"rendering": {"mip_bias_last": None}})
        self.verdict(3)

    def test_p8_the_other_judges(self):
        f = self.fix
        for rig in ("textured-clustered", "textured-async", "textured-transients", "textured-apple9"):
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.verdict(0)
                self.prepare(rig)
                other = {"textured-clustered": "C-guide-albedo", "textured-async": "G-guide-albedo-async",
                         "textured-transients": "G-guide-albedo-transients", "textured-apple9": "G-guide-albedo"}[rig]
                self.canned(other, image=one_ulp(f["albedo"], 5, 5))
                summary = self.verdict(1)
                self.assertIn("not byte-identical", summary["reason"])

    def test_p8_the_1x1_pairs_and_the_temporal_report(self):
        for rig, b_name in (("textured-1x1-unlit", "B-hdr"), ("textured-1x1-restir", "B-guide-albedo")):
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.verdict(0)
                self.prepare(rig)
                image = np.array(self.image_for(self.rows[b_name]))
                image[3, 3, 0] += 0.2
                self.canned(b_name, image=image)
                self.verdict(1)
        self.prepare("textured-unlit-temporal")
        self.canned("T-hdr", image=self.image_for(self.rows["U-hdr"]) + np.float32(0.01))
        summary = self.verdict(0)
        self.assertAlmostEqual(summary["temporal"]["mean_abs"], 0.01, places=6)
        self.assertEqual(summary["temporal"]["mip_bias_last"], {"U-hdr": 0.0, "T-hdr": 0.0})


class AlphaEdgeCases(Harness):
    def test_p8_alpha_zero_pixels_must_match_the_away_scene_bit_for_bit(self):
        f = self.fix
        self.prepare("textured-alpha-edge")
        summary = self.verdict(0)
        self.assertGreater(summary["alpha_edge"]["alpha_zero_pixels"], 0)
        y, x = np.argwhere(f["alpha_zero"])[0]
        self.prepare("textured-alpha-edge")
        self.canned("G-guide-albedo", image=one_ulp(f["albedo"], y, x))
        summary = self.verdict(1)
        self.assertEqual(summary["alpha_edge"]["differing"]["G-guide-albedo"], 1)
        y, x = np.argwhere(f["covered"] & ~f["alpha_zero"])[0]
        self.prepare("textured-alpha-edge")
        self.canned("G-guide-albedo", image=one_ulp(f["albedo"], y, x))
        self.verdict(0)

    def test_p8_no_alpha_zero_pixel_is_void(self):
        real = ref.decal_textured_reference

        def without_alpha_zero(*args, **kwargs):
            out = real(*args, **kwargs)
            out["alpha_zero"] = np.zeros_like(out["alpha_zero"])
            return out

        self.prepare("textured-alpha-edge")
        with mock.patch.object(ref, "decal_textured_reference", without_alpha_zero):
            self.verdict(3)


class ControlCases(Harness):
    def edge_mask(self):
        f = self.fix
        return f["roi"] & f["edge"] & ~f["magnified"]  # the quad error sits at depth edges; D0's magnified set keeps validation (a) clean

    def test_p8_the_control_fails_the_gate_on_a_30_percent_error_at_the_depth_edges(self):
        f = self.fix
        self.assertGreater(int(self.edge_mask().sum()), 0)
        self.prepare("textured", "quad-derivatives")
        self.canned("G-guide-albedo-quad", image=scaled(f["albedo"], self.edge_mask(), 1.30))
        summary = self.verdict(1, control="quad-derivatives")
        self.assertTrue(summary["control_discriminates"])
        self.assertGreater(summary["dec5"]["p99_roi_edge_control"], 0.02)
        self.assertIn("control quad-derivatives", self.stdout)
        stems = [call[call.index("--capture-linear") + 1].rsplit("/", 1)[1][:-4]
                 for call in (c.splitlines() for c in (self.tmp / "calls.txt").read_text().split("===\n") if c)]
        self.assertEqual(stems, ["G-guide-albedo-quad", "G-guide-material-quad", "G-shadow-position"])

    def test_p8_a_control_without_error_does_not_discriminate(self):
        self.prepare("textured", "quad-derivatives")
        summary = self.verdict(0, control="quad-derivatives")
        self.assertFalse(summary["control_discriminates"])

    def test_p8_a_control_that_breaks_validation_a_is_invalid(self):
        f = self.fix
        image = scaled(scaled(f["albedo"], self.edge_mask(), 1.30), f["magnified"], 1.01)
        self.prepare("textured", "quad-derivatives")
        self.canned("G-guide-albedo-quad", image=image)
        summary = self.verdict(3, control="quad-derivatives")
        self.assertIn("validation (a)", summary["reason"])

    def test_p8_a_missing_quad_line_is_invalid(self):
        self.prepare("textured", "quad-derivatives")
        self.canned("G-guide-albedo-quad", log=PIPELINES + "EXIT 0\n")
        self.assertIn("quad-derivatives line", self.verdict(3, control="quad-derivatives")["reason"])
        self.prepare("textured", "quad-derivatives")
        self.canned("G-guide-material-quad", log=f"{QUAD_TEXT}\n{QUAD_TEXT}\n" + PIPELINES + "EXIT 0\n")  # twice is not once
        self.verdict(3, control="quad-derivatives")


if __name__ == "__main__":
    unittest.main()
