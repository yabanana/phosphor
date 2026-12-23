#!/usr/bin/env python3
"""Tests of the textured decal reference of tools/f16_reference.py (`decal --textured`).

Every expected value is typed here from hand arithmetic (a 4 x 4 texture sampled by hand, the plane hits of a typed eye and ray) or comes from the
untextured reference (`decal_reference`, `_decal_hits`), never from re-running the section under test.  The synthetic snapshots are `scene.json`
files of schema 1 with a pinhole camera of 64 x 32 and exported-texture PFMs written with the bottom row first
(src/renderer/offline_reference.cpp:115-124).

  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_reference_decal_textured.py [Class ...]
"""
from __future__ import annotations

import math
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import f16_reference as ref  # noqa: E402
from test_f16_reference_decal_normal import STAGE_CAMERA, TempCase, make_camera, write_pfm, write_scene  # noqa: E402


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


# --- textures -------------------------------------------------------------------------------------------------------------------------
class TextureCases(TempCase):
    def test_the_two_large_textures_are_read_row_zero_first(self):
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


# --- surfaces -------------------------------------------------------------------------------------------------------------------------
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

    def test_each_plane_has_its_id_and_the_tolerance_is_enforced(self):
        planes, depth = self.classify([p for p, _ in ON_PLANES])
        self.assertEqual(planes, [k for _, k in ON_PLANES])
        planes, _ = self.classify(OFF_PLANES)
        self.assertEqual(planes, [-1] * 7)  # 3e-3 off its own plane: more than the 2e-3 tolerance
        # view depth (P - eye) . f of the origin: (0, -2.5, -4) . (0, -2, -4) / sqrt(20) = 21 / sqrt(20)
        planes, depth = self.classify([(0.0, 0.0, 0.0)])
        self.assertAlmostEqual(float(depth[0]), 4.69574275, places=6)

    def test_a_box_face_is_a_rectangle_widened_by_the_tolerance(self):
        planes, _ = self.classify([(1.7, 0.25, 0.8 + 3e-3), (1.7, 0.25, 0.8 + 1e-3), (1.7, 0.25, -0.2 - 3e-3), (1.7, 0.25, -0.2 - 1e-3),
                                   (1.7, 0.5 + 3e-3, 0.3)])
        self.assertEqual(planes, [-1, 3, -1, 3, -1])  # off the floor and the wall: outside the rectangle is no plane at all
        planes, _ = self.classify([(1.7, 0.25, 0.3)], valid=[False])
        self.assertEqual(planes, [-1])  # an invalid record has no plane either


# --- gradients ------------------------------------------------------------------------------------------------------------------------
EYE = np.array([0.0, 2.5, 4.0])


class GradientCases(unittest.TestCase):
    def central(self, eye, d, ray, normal, offset):
        plus = ref._decal_plane_hit(eye, d + 0.5 * ray, normal, offset)[1]
        minus = ref._decal_plane_hit(eye, d - 0.5 * ray, normal, offset)[1]
        return plus - minus

    def test_the_closed_form_agrees_with_central_differences_of_the_hits(self):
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

    def test_grazing_below_1e_minus_4_replaces_the_gradients_by_the_unit_ones(self):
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


# --- filtering ------------------------------------------------------------------------------------------------------------------------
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

    def test_a_magnified_sample_is_the_bilinear_level_zero_value(self):
        # u = 0.3, v = 0.6: texel coordinates (0.7, 1.9): fx = 0.7 between columns 0 and 1, fy = 0.9 between rows 1 and 2
        # top = 0.25 + 0.0625 * 0.7, bottom = 0.5 + 0.0625 * 0.7, value = top + (bottom - top) * 0.9 = 0.51875
        self.assertAlmostEqual(self.sample(0.3, 0.6, -2.0), 0.51875, places=12)  # LOD < 0 is level 0
        self.assertAlmostEqual(self.sample(0.3, 0.6, 0.0), 0.51875, places=12)

    def test_a_fractional_lod_is_the_lerp_of_two_levels(self):
        # level 1 at (0.3, 0.6): coordinates (0.1, 0.7): top 0.1 + 0.1 * 0.1 = 0.11, bottom 0.3 + 0.01 = 0.31, value 0.11 + 0.2 * 0.7 = 0.25
        # level 2 is 0.8 everywhere; LOD 1.5 is the mean of the two bilinear values
        self.assertAlmostEqual(self.sample(0.3, 0.6, 1.0), 0.25, places=12)
        self.assertAlmostEqual(self.sample(0.3, 0.6, 1.5), (0.25 + 0.8) / 2.0, places=12)
        self.assertAlmostEqual(self.sample(0.3, 0.6, 2.0), 0.8, places=12)

    def test_clamp_to_edge_does_not_wrap(self):
        # u = 0.999: x = 3.496, the second column clamps to column 3; v = 0.1: y = -0.1, both rows clamp to row 0: value = texel (3, 0) = 0.1875
        got = self.sample(0.999, 0.1, 0.0)
        self.assertAlmostEqual(got, 0.1875, places=12)
        wrapped = 0.1875 * (1.0 - 0.496)  # the same sample with a wrap rule would lerp towards column 0 (value 0): 0.0945
        self.assertGreater(abs(got - wrapped), 0.09)


# --- validation (b): white textures reproduce the blending array of the untextured reference ------------------------------------------------------------------
def white_chain(sizes=(4, 2, 1)):
    return [np.ones((size, size, 4)) for size in sizes]


class WhiteTextureCases(TempCase):
    def setUp(self):
        super().setUp()
        self.root = write_scene(self.tmp / "snapshot", STAGE_CAMERA)
        plane, point = ref._decal_hits(ref.decal_read_camera(self.root))  # the plane hits of the untextured reference
        self.positions, self.valid = point, plane >= 0
        self.expected = ref.decal_reference(self.root, "footprint")

    def textured(self, t1):
        return ref.decal_textured_reference(self.root, self.positions, self.valid, "textured", 1.0, table=ref.DECAL_TABLE,
                                            textures=[t1, white_chain()])

    def test_white_textures_reproduce_the_blending_array_exactly(self):
        out = self.textured(white_chain())
        footprint = np.asarray(self.expected["inside"]) != 0
        self.assertGreater(int(footprint.sum()), 20)
        np.testing.assert_array_equal(out["inside"], self.expected["inside"])
        np.testing.assert_array_equal(out["plane"][self.valid], np.asarray(self.expected["plane"])[self.valid])
        self.assertTrue(np.array_equal(out["albedo"], self.expected["albedo"]))
        self.assertTrue(np.array_equal(out["material"], self.expected["material"]))

    def test_control_a_darker_level_zero_differs_on_the_footprint(self):
        t1 = white_chain()
        t1[0][..., :3] *= 0.5
        out = self.textured(t1)
        footprint = np.asarray(self.expected["inside"]) != 0
        differs = (out["albedo"] != self.expected["albedo"]).any(axis=2)
        self.assertGreater(int((differs & footprint).sum()), int(footprint.sum()) // 2)
        self.assertEqual(int((differs & ~footprint).sum()), 0)


# --- ROI_edge -------------------------------------------------------------------------------------------------------------------------
class EdgeCases(unittest.TestCase):
    def edges(self, far_z):
        camera = make_camera((0.0, 2.0, 5.0), (0.0, 0.0, -1.0), 60.0, 30, 12)
        positions = np.zeros((12, 30, 3))
        for column in range(30):
            positions[:, column] = (-2.9 + 0.2 * column, 0.0, 0.0 if column < 15 else far_z)  # on the floor, view depth 5 - z
        plane, depth = ref.decal_surfaces(positions, np.ones((12, 30), dtype=bool), camera)
        self.assertTrue((plane == 0).all())
        return ref._decal_depth_edges(depth, plane >= 0)

    def test_a_12_percent_step_marks_the_pixels_within_two_pixels_of_it(self):
        expected = np.zeros((12, 30), dtype=bool)
        expected[:, 12:18] = True  # the step lies between columns 14 and 15, radius 2 on both sides
        np.testing.assert_array_equal(self.edges(-0.6), expected)  # depth 5.0 -> 5.6

    def test_a_0_3_percent_step_marks_nothing(self):
        self.assertFalse(self.edges(-0.015).any())  # depth 5.0 -> 5.015


if __name__ == "__main__":
    unittest.main()
