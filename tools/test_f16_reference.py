#!/usr/bin/env python3
"""F16 ticket 05: tests of tools/f16_reference.py (the independent blending-array reference) and of tools/f16_keys/05.py.

Expected values come from identities and hand arithmetic (dyadic colours and alphas, inclusion-exclusion areas, an indicator image
built by the test), never from re-running the tool's formula.  The numbers of ticket 04's fixtures are typed literals (the
brief's table: "04" = the ticket's own, "brief" = computed independently); the constants below are literal copies typed from the
ticket and decision 12, not read from the tool.

Run offline (also `ctest -R f16_reference_python`, which sets F16_05_TESTS_BINARY for the exported-snapshot class):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_reference.py [Class ...]
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_reference as ref  # noqa: E402

# Literal copies of the ticket / decision 12 numbers.
RHO, ROI_MIN, FLOOR = 1e-5, 0.9, 0.05
EXACT_TIE, EDGE_GUARD, ROWS, ABSORBER_MAX = 2.0 ** -22, 1.0 / 64.0, 4, 8
NONE = 4294967295
ALLOWED_IMPORTS = {"__future__", "argparse", "dataclasses", "hashlib", "json", "math", "os", "pathlib", "re", "struct", "sys", "typing", "numpy", "pfm"}


# --- the test's own snapshot writer (the exporter's format typed from src/renderer/offline_reference.cpp:134-154, 213-254) -------
QUAD = ([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)], [(0, 1, 2), (0, 2, 3)])


def write_ply(path, positions, faces, version=2):
    names = ["x", "y", "z", "nx", "ny", "nz", "s", "t"] + (["tangent_x", "tangent_y", "tangent_z", "handedness_x"] if version >= 2 else [])
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(positions)
    header += "".join("property float %s\n" % n for n in names)
    header += "element face %d\nproperty list uchar uint vertex_indices\nend_header\n" % len(faces)
    body = b""
    for p in positions:
        row = [*p, 0.0, 0.0, 1.0, 0.0, 0.0] + ([1.0, 0.0, 0.0, 1.0] if version >= 2 else [])
        body += struct.pack("<%df" % len(row), *row)
    for f in faces:
        body += struct.pack("<B3I", 3, *f)
    pathlib.Path(path).write_bytes(header.encode() + body)


def camera(width, height, fov, position=(0.0, 0.0, 0.0), direction=(0.0, 0.0, -1.0), up=(0.0, 1.0, 0.0), near=0.1):
    return {"position": list(position), "direction": list(direction), "up": list(up), "fov_y_radians": fov, "near": near, "far": 0.0,
            "width": width, "height": height, "jitter_pixels": [0.0, 0.0], "projection": "perspective_reverse_z_infinite"}


def world(translate=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), rotation=None):
    """16 floats, column-major: M = [R diag(scale) | translate]."""
    m = np.eye(4)
    m[:3, :3] = (np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)) @ np.diag(scale)
    m[:3, 3] = translate
    return [float(v) for v in m.flatten(order="F")]


def material(base, emissive, flags, cutoff=0.0, textures=None):
    return {"base": list(base), "emissive": list(emissive), "metallic": 0.0, "roughness": 1.0, "normal_scale": 1.0, "occlusion_strength": 1.0,
            "alpha_cutoff": cutoff, "flags": flags, "feature_bits": 0, "extension_index": -1, "textures": list(textures or [NONE] * 5)}


def blended(colour, alpha, double_sided=True):  # a lowered unlit blended record: base rgb 0, emission = colour, flags unlit | blend
    return material((0.0, 0.0, 0.0, alpha), colour, 4 | 16 | (1 if double_sided else 0))


def opaque(colour):
    return material((0.0, 0.0, 0.0, 1.0), colour, 5)


class Scene:
    """A snapshot under construction: camera, materials, instances, meshes."""

    def __init__(self, cam, meshes=None, mesh_version=2):
        self.camera, self.meshes, self.mesh_version = cam, list(meshes or [QUAD]), mesh_version
        self.materials, self.instances = [], []

    def add(self, mat, matrix, mesh=0, flags=23, slot=None):
        self.materials.append(mat)
        self.instances.append({"slot": len(self.instances) if slot is None else slot, "generation": 0, "flags": flags, "mesh": mesh,
                               "material": len(self.materials) - 1, "world": matrix})
        return len(self.instances) - 1

    def rect(self, mat, x0, y0, x1, y1, d, **kw):
        w, h = self.camera["width"], self.camera["height"]
        m = d / (h / (2.0 * math.tan(self.camera["fov_y_radians"] / 2.0)))
        xa, xb, ya, yb = (x0 - w / 2.0) * m, (x1 - w / 2.0) * m, (h / 2.0 - y0) * m, (h / 2.0 - y1) * m
        return self.add(mat, world(((xa + xb) / 2.0, (ya + yb) / 2.0, -d), (xb - xa, ya - yb, 1.0)), **kw)

    def write(self, root, instances=None):
        root = pathlib.Path(root)
        root.mkdir(parents=True, exist_ok=True)
        for k, (positions, faces) in enumerate(self.meshes):
            write_ply(root / ("mesh_%d.ply" % k), positions, faces, self.mesh_version)
        scene = {"schema": 1, "state": "UNVERIFIED_REFERENCE_EXPORT", "linear": True, "units": "metres", "frame": 7, "camera": self.camera,
                 "materials": self.materials, "mesh_version": self.mesh_version, "meshes": ["mesh_%d.ply" % k for k in range(len(self.meshes))],
                 "instances": self.instances if instances is None else instances, "lights": []}
        (root / "scene.json").write_text(json.dumps(scene))
        return root


def mutate(root, edit):
    path = pathlib.Path(root) / "scene.json"
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


def write_pfm_bytes(path, image):  # independent of ref.write_pfm: header, then rows bottom to top, little endian
    image = np.ascontiguousarray(image, dtype="<f4")
    pathlib.Path(path).write_bytes(b"PF\n%d %d\n-1.0\n" % (image.shape[1], image.shape[0]) + image[::-1].tobytes())


def constant(cam, value):
    return np.full((cam["height"], cam["width"], 3), value, dtype=np.float32)


def gradient(cam):
    h, w = cam["height"], cam["width"]
    y, x = np.mgrid[0:h, 0:w]
    base = 0.25 + (x + y) / 256.0
    return np.stack([base, base + 0.0625, base + 0.125], axis=2).astype(np.float32)


def run_main(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = ref.main([str(a) for a in argv])
        except SystemExit as exit_:
            code = exit_.code
    return code, out.getvalue(), err.getvalue()


def indicator(cam, rects):
    image = np.zeros((cam["height"], cam["width"]), dtype=np.int64)
    for x0, y0, x1, y1 in rects:
        image[y0:y1, x0:x1] += 1
    return image


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-ref-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.counter = 0

    def path(self, name=None):
        self.counter += 1
        return self.tmp / (name or "p%d" % self.counter)

    def blend(self, scene, background, controls=(), rows=ROWS):
        return ref.blend(scene.write(self.path()), background, rows=rows, controls=controls)


SMALL = camera(64, 48, 2.0 * math.atan(0.75))  # one pixel = depth / 32 metres
ODD = camera(65, 48, 2.0 * math.atan(0.75))  # an odd width: column 32 has x = 0 exactly


# --- Readers --------------------------------------------------------------------------------------------------------------------
class Readers(Tmp):
    def test_pfm_round_trip_and_row_order(self):
        image = np.random.default_rng(1).random((3, 5, 3)).astype(np.float32)
        path = self.path("a.pfm")
        ref.write_pfm(path, image)
        self.assertTrue(np.array_equal(ref.read_pfm(path), image))
        raw = path.read_bytes()
        header = b"PF\n5 3\n-1.0\n"
        self.assertTrue(raw.startswith(header))
        self.assertEqual(raw[len(header):len(header) + 5 * 3 * 4], image[-1].astype("<f4").tobytes())  # the bottom row is first in the file

    def test_a_hand_built_pfm_reads_top_row_first(self):
        bottom, top = list(range(1, 7)), list(range(7, 13))
        raw = b"PF\n2 2\n-1.0\n" + struct.pack("<12f", *bottom, *top)
        path = self.path("b.pfm")
        path.write_bytes(raw)
        image = ref.read_pfm(path)
        self.assertEqual(image.dtype, np.float32)
        self.assertEqual(image[0].reshape(-1).tolist(), [float(v) for v in top])
        self.assertEqual(image[1].reshape(-1).tolist(), [float(v) for v in bottom])

    def test_other_pfm_forms_are_refused(self):
        for name, raw in (("big-endian", b"PF\n1 1\n1.0\n" + b"\0" * 12), ("scale", b"PF\n1 1\n-2.0\n" + b"\0" * 12),
                          ("grey", b"Pf\n1 1\n-1.0\n" + b"\0" * 4)):
            path = self.path(name + ".pfm")
            path.write_bytes(raw)
            with self.subTest(name), self.assertRaises(ref.ReferenceRefused):
                ref.read_pfm(path)

    def test_ply_version_2_and_1_are_read(self):
        positions = [(-0.5, -0.25, 0.125), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 2.0)]
        for version in (2, 1):
            path = self.path("m%d.ply" % version)
            write_ply(path, positions, [(0, 1, 2), (0, 2, 3)], version)
            p, f = ref.read_ply(path)
            with self.subTest(version=version):
                self.assertEqual(p.dtype, np.float64)
                self.assertEqual(p.tolist(), [list(v) for v in positions])
                self.assertEqual(f.tolist(), [[0, 1, 2], [0, 2, 3]])

    def test_refusals_exit_2_through_main(self):
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 40, 4.0)
        background = self.path("bg.pfm")
        write_pfm_bytes(background, constant(SMALL, 0.5))
        edits = {"jitter": lambda d: d["camera"].__setitem__("jitter_pixels", [0.25, 0.0]), "schema": lambda d: d.__setitem__("schema", 2),
                 "projection": lambda d: d["camera"].__setitem__("projection", "orthographic"), "mesh version": lambda d: d.__setitem__("mesh_version", 3),
                 "linear": lambda d: d.__setitem__("linear", False), "non-affine": lambda d: d["instances"][0]["world"].__setitem__(3, 0.5)}
        code, _, _ = run_main("blend", scene.write(self.path("ok")), "--background", background, "--out", self.path("out-ok"))
        self.assertEqual(code, 0)  # control: the unedited snapshot is accepted
        for name, edit in edits.items():
            root = scene.write(self.path("s-" + name.replace(" ", "-")))
            mutate(root, edit)
            code, out, err = run_main("blend", root, "--background", background, "--out", self.path("out-" + name.replace(" ", "-")))
            with self.subTest(name):
                self.assertEqual(code, 2, err)
                self.assertNotIn("Traceback", err)


# --- Analytic -------------------------------------------------------------------------------------------------------------------
class Analytic(Tmp):
    def test_a_full_screen_plane_gives_the_analytic_blend_at_every_pixel(self):
        scene = Scene(SMALL)
        scene.add(blended((4.0, 0.5, 0.25), 0.25), world((0.0, 0.0, -4.0), (40.0, 40.0, 1.0)))
        result = self.blend(scene, constant(SMALL, 0.0) + np.float32([0.125, 0.25, 1.0]))
        expected = np.broadcast_to(np.float32([1.09375, 0.3125, 0.8125]), result.image.shape)
        self.assertTrue(np.array_equal(result.image, expected))  # 0 ULP
        self.assertTrue((result.analysis.count == 1).all())
        self.assertFalse(result.analysis.tie.any())
        self.assertEqual(result.summary["covered_pixels"], 64 * 48)

    def test_two_interpenetrating_planes_swap_order_across_their_line_and_tie_on_it(self):
        k = 0.1  # plane A: z = -4 - k x, plane B: z = -4 + k x; they meet on x = 0 = pixel column 32 of the 65-wide camera
        scene = Scene(ODD)
        scene.add(blended((1.0, 0.5, 0.0), 0.5), _plane(k, -1.0))
        scene.add(blended((0.0, 0.5, 1.0), 0.5), _plane(k, +1.0))
        result = self.blend(scene, constant(ODD, 0.5))
        image = result.image
        left, right = np.float32([0.625, 0.5, 0.375]), np.float32([0.375, 0.5, 0.625])  # hand arithmetic, see the test's comments
        # x < 0: A is nearer (t_A = 4 / (1 - k x_n) < 4), so B is composited first: B = (.25, .5, .75), then A over it.
        self.assertTrue(np.array_equal(image[:, :32], np.broadcast_to(left, image[:, :32].shape)))
        self.assertTrue(np.array_equal(image[:, 33:], np.broadcast_to(right, image[:, 33:].shape)))
        expected_tie = np.zeros((48, 65), dtype=bool)
        expected_tie[:, 32] = True
        self.assertTrue(np.array_equal(result.analysis.tie, expected_tie))
        self.assertTrue(np.array_equal(result.analysis.exact_tie, expected_tie))
        self.assertTrue((result.analysis.count == 2).all())

    def test_three_overlapping_pixel_aligned_rectangles_give_the_analytic_areas(self):
        rects = [(8, 8, 40, 32), (24, 16, 56, 40), (16, 4, 48, 36)]
        scene = Scene(SMALL)
        for k, r in enumerate(rects):
            scene.rect(blended((1.0, 0.5, 0.25), 0.5), *r, 3.0 + k)

        def area(*rs):
            w = min(r[2] for r in rs) - max(r[0] for r in rs)
            h = min(r[3] for r in rs) - max(r[1] for r in rs)
            return max(w, 0) * max(h, 0)

        a = [area(r) for r in rects]
        p = [area(rects[0], rects[1]), area(rects[0], rects[2]), area(rects[1], rects[2])]
        t = area(*rects)
        result = self.blend(scene, constant(SMALL, 0.25))
        self.assertTrue(np.array_equal(result.analysis.count.astype(np.int64), indicator(SMALL, rects)))
        hist = result.summary["fragment_histogram"]
        self.assertEqual(hist["1"], sum(a) - 2 * sum(p) + 3 * t)
        self.assertEqual(hist["2"], sum(p) - 3 * t)
        self.assertEqual(hist["3"], t)
        self.assertEqual(hist["0"], 64 * 48 - (sum(a) - sum(p) + t))
        self.assertEqual(result.summary["max_fragments"], 3)

    def test_an_opaque_rectangle_removes_the_fragments_behind_it(self):
        scene = Scene(SMALL)
        scene.rect(opaque((0.5, 0.5, 0.5)), 20, 12, 44, 36, 4.0)
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 32, 6.0)   # behind the opaque rectangle where they overlap
        scene.rect(blended((0.0, 0.0, 1.0), 0.5), 12, 10, 32, 28, 3.0)  # in front of it
        background = constant(SMALL, 0.25)
        background[12:36, 20:44] = 0.5
        result = self.blend(scene, background)
        expected = indicator(SMALL, [(8, 8, 40, 32)]) - indicator(SMALL, [(20, 12, 40, 32)]) + indicator(SMALL, [(12, 10, 32, 28)])
        self.assertTrue(np.array_equal(result.analysis.count.astype(np.int64), expected))
        # inside the opaque rectangle and outside the front rectangle nothing is composited: the image is the background
        inside = np.zeros((48, 64), dtype=bool)
        inside[12:32, 32:40] = True  # opaque and red-covered, not blue-covered
        self.assertTrue(np.array_equal(result.image[inside], background[inside]))

    def test_a_shuffled_instance_list_gives_byte_identical_outputs(self):
        scene = Scene(SMALL)
        for k, r in enumerate([(8, 8, 40, 32), (24, 16, 56, 40), (16, 4, 48, 36)]):
            scene.rect(blended((1.0 - 0.25 * k, 0.5, 0.25 * k), 0.25 + 0.25 * k), *r, 3.0 + k)
        scene.rect(opaque((0.5, 0.5, 0.5)), 0, 0, 10, 10, 5.0)
        a, b = scene.write(self.path("a")), scene.write(self.path("b"), instances=list(reversed(scene.instances)))
        background = self.path("bg.pfm")
        write_pfm_bytes(background, gradient(SMALL))
        controls = ["submission-order", "not-premultiplied", "alpha-one", "farthest-wins", "rows-minus-one"]
        for root in (a, b):
            code, _, err = run_main("blend", root, "--background", background, "--out", root.parent / (root.name + "-out"), "--controls", *controls)
            self.assertEqual(code, 0, err)
        out_a, out_b = a.parent / "a-out", b.parent / "b-out"
        self.assertEqual(sorted(p.name for p in out_a.iterdir()), sorted(p.name for p in out_b.iterdir()))
        for p in out_a.iterdir():
            if p.name != "summary.json":
                self.assertEqual(p.read_bytes(), (out_b / p.name).read_bytes(), p.name)
        sa, sb = json.loads((out_a / "summary.json").read_text()), json.loads((out_b / "summary.json").read_text())
        self.assertNotEqual(sa["scene_sha256"], sb["scene_sha256"])
        self.assertNotEqual(sa["snapshot"], sb["snapshot"])
        for key in ("snapshot", "scene_sha256"):
            sa.pop(key), sb.pop(key)
        self.assertEqual(sa, sb)

    def test_no_blended_instance_returns_the_background_unchanged(self):
        scene = Scene(SMALL)
        scene.rect(opaque((0.5, 0.5, 0.5)), 8, 8, 40, 40, 4.0)
        background = gradient(SMALL)
        result = self.blend(scene, background)
        self.assertTrue(np.array_equal(result.image, background))
        self.assertEqual(result.summary["covered_pixels"], 0)
        self.assertEqual(result.summary["excluded_fraction"], 0)
        self.assertEqual(result.summary["blended_instances"], 0)

    def test_mirrored_instances_double_sided_and_single_sided(self):
        ry = np.diag([-1.0, 1.0, -1.0])  # a half turn about y
        sx, sy = 40.0, 40.0
        cases = {"front": (None, (sx, sy, 1.0), True), "turned": (ry, (sx, sy, 1.0), False), "mirrored": (None, (-sx, sy, 1.0), True),
                 "mirrored and turned": (ry, (-sx, sy, 1.0), False)}
        background = constant(SMALL, 0.5)
        for name, (rotation, scale, kept) in cases.items():
            for double_sided in (True, False):
                scene = Scene(SMALL)
                scene.add(blended((1.0, 0.0, 0.0), 0.5, double_sided), world((0.0, 0.0, -4.0), scale, rotation))
                with self.subTest(case=name, double_sided=double_sided):
                    result = self.blend(scene, background)
                    self.assertEqual(int(result.analysis.count.min()), 1 if (double_sided or kept) else 0)
                    self.assertEqual(int(result.analysis.count.max()), 1 if (double_sided or kept) else 0)
        # control: the rule without `!= mirrored` (front = the world winding faces the camera) would drop the mirrored camera-facing quad
        m = np.array(world((0.0, 0.0, -4.0), (-sx, sy, 1.0))).reshape(4, 4, order="F")
        v = [(m @ np.array([*p, 1.0]))[:3] for p in QUAD[0][:3]]
        winding_faces_camera = float(np.dot(np.cross(v[1] - v[0], v[2] - v[0]), np.array([0.0, 0.0, -1.0]))) < 0.0
        self.assertFalse(winding_faces_camera)
        self.assertLess(np.linalg.det(m[:3, :3]), 0.0)

    def test_submission_order_control_for_two_planes_listed_nearest_first(self):
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 40, 3.0)   # nearest, listed first
        scene.rect(blended((0.0, 0.0, 1.0), 0.5), 24, 16, 56, 44, 4.0)
        result = self.blend(scene, constant(SMALL, 0.5), controls=["submission-order"])
        overlap = np.zeros((48, 64), dtype=bool)
        overlap[16:40, 24:40] = True
        self.assertTrue(np.array_equal(result.image[overlap], np.broadcast_to(np.float32([0.625, 0.125, 0.375]), (overlap.sum(), 3))))
        control = result.controls["submission-order"]
        self.assertTrue(np.array_equal(control[overlap], np.broadcast_to(np.float32([0.375, 0.125, 0.625]), (overlap.sum(), 3))))
        self.assertGreater(float(np.abs(control[overlap] - result.image[overlap]).max() / result.image[overlap].max()), 0.005)
        only_near = np.zeros((48, 64), dtype=bool)
        only_near[8:16, 8:40] = True
        self.assertTrue(np.array_equal(control[only_near], result.image[only_near]))  # one fragment: both orders agree

    def test_not_premultiplied_control_for_one_plane_of_colour_4(self):
        scene = Scene(SMALL)
        scene.add(blended((4.0, 4.0, 4.0), 0.25), world((0.0, 0.0, -4.0), (40.0, 40.0, 1.0)))
        result = self.blend(scene, constant(SMALL, 0.125), controls=["not-premultiplied"])
        self.assertTrue(np.array_equal(result.image, constant(SMALL, 1.09375)))  # 0.25 * 4 + 0.75 * 0.125
        control = result.controls["not-premultiplied"]
        self.assertTrue(np.array_equal(control, constant(SMALL, 4.09375)))  # 4 + 0.75 * 0.125
        self.assertGreater(float((control - result.image).max() / result.image.max()), 0.005)

    def test_intra_instance_order_of_a_closed_box_is_depth_for_sorted_and_triangle_index_for_submission(self):
        # One instance has one material, so its fragments share colour and alpha and any order composites to the same image: the
        # ticket's "> 0.5 %" cannot appear at the image level (deviation, brief report).  The defined ORDER is what is tested.
        vertices = [(x, y, z) for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)]  # index = x + 2 y + 4 z (0 = low)
        near, far = [(4, 5, 7), (4, 7, 6)], [(0, 1, 3), (0, 3, 2)]
        sides = [(1, 5, 7), (1, 7, 3), (0, 4, 6), (0, 6, 2), (2, 3, 7), (2, 7, 6), (0, 1, 5), (0, 5, 4)]
        centre = 24 * 64 + 32
        for label, faces in (("near first", near + far + sides), ("far first", far + near + sides)):
            scene = Scene(SMALL, meshes=[(vertices, faces)])
            scene.add(blended((1.0, 0.5, 0.25), 0.5), world((0.0, 0.0, -6.0), (4.0, 4.0, 4.0)), mesh=0)
            analysis = ref.analyse(scene.write(self.path()), edge_guard=False)
            with self.subTest(label):
                self.assertEqual(int(analysis.count.reshape(-1)[centre]), 2)
                sorted_ = ref.fragment_order(analysis, "sorted")
                submission = ref.fragment_order(analysis, "submission-order")
                at = lambda order: [(float(t), int(tri)) for p, t, tri in zip(order["pix"], order["t"], order["tri"]) if p == centre]  # noqa: E731
                s, u = at(sorted_), at(submission)
                self.assertEqual([t for t, _ in s], [8.0, 4.0])  # far to near
                self.assertEqual([tri for _, tri in u], sorted(tri for _, tri in u))  # authored triangle index, ascending
                if label == "near first":
                    self.assertEqual(s[::-1], u)  # submission order is near then far: the opposite of the sorted order
                else:
                    self.assertEqual(s, u)  # the face order swapped: submission order equals the sorted order

    def test_alpha_one_and_farthest_wins_controls(self):
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 40, 3.0)
        scene.rect(blended((0.0, 1.0, 0.0), 0.25), 24, 16, 56, 44, 4.0)
        result = self.blend(scene, constant(SMALL, 0.5), controls=["alpha-one", "farthest-wins"])
        near_rect, far_rect = (indicator(SMALL, [r]) > 0 for r in ((8, 8, 40, 40), (24, 16, 56, 44)))
        overlap, near_only, far_only = near_rect & far_rect, near_rect & ~far_rect, far_rect & ~near_rect
        one, far = result.controls["alpha-one"], result.controls["farthest-wins"]
        for mask, near_colour, far_colour in ((overlap, [1, 0, 0], [0, 1, 0]), (near_only, [1, 0, 0], [1, 0, 0]), (far_only, [0, 1, 0], [0, 1, 0])):
            self.assertTrue(np.array_equal(one[mask], np.broadcast_to(np.float32(near_colour), (mask.sum(), 3))))
            self.assertTrue(np.array_equal(far[mask], np.broadcast_to(np.float32(far_colour), (mask.sum(), 3))))
        self.assertTrue(np.array_equal(one[~(overlap | near_only | far_only)], constant(SMALL, 0.5)[~(overlap | near_only | far_only)]))

    def test_absorber_skipped_control_and_its_refusal(self):
        scene = Scene(SMALL)
        scene.rect(blended((0.0, 0.0, 0.0), 0.5), 8, 8, 40, 40, 3.0)   # the lowest-slot absorber
        scene.rect(blended((0.0, 0.0, 0.0), 0.5), 24, 16, 56, 44, 4.0)
        result = self.blend(scene, constant(SMALL, 1.0), controls=["absorber-skipped"])
        overlap, first_only = np.zeros((48, 64), dtype=bool), np.zeros((48, 64), dtype=bool)
        overlap[16:40, 24:40] = True
        first_only[8:16, 8:40] = True
        skipped = result.controls["absorber-skipped"]
        self.assertTrue(np.array_equal(result.image[overlap], constant(SMALL, 0.25)[overlap]))
        self.assertTrue(np.array_equal(skipped[overlap], constant(SMALL, 0.5)[overlap]))
        self.assertTrue(np.array_equal(skipped[first_only], constant(SMALL, 1.0)[first_only]))
        coloured = Scene(SMALL)
        coloured.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 40, 3.0)
        root, background = coloured.write(self.path("c")), self.path("c.pfm")
        write_pfm_bytes(background, constant(SMALL, 1.0))
        with self.assertRaises(ref.ReferenceRefused):
            ref.blend(root, constant(SMALL, 1.0), controls=["absorber-skipped"])
        code, _, err = run_main("blend", root, "--background", background, "--out", self.path("o"), "--controls", "absorber-skipped")
        self.assertEqual(code, 2, err)

    def test_rows_minus_one_counts_more_overflow_pixels(self):
        scene = Scene(SMALL)
        for k in range(4):
            scene.rect(blended((1.0, 0.5, 0.25), 0.25), 8, 8, 40, 40, 3.0 + 0.5 * k)
        scene.rect(blended((0.25, 0.5, 1.0), 0.25), 16, 16, 32, 32, 5.0)
        result = self.blend(scene, constant(SMALL, 0.5), controls=["rows-minus-one"])
        self.assertEqual(result.summary["fragment_histogram"]["4"], 32 * 32 - 16 * 16)
        self.assertEqual(result.summary["fragment_histogram"]["5"], 16 * 16)
        self.assertEqual(result.summary["overflow_pixels"], 16 * 16)  # count > 4
        self.assertEqual(result.summary["pixels_above_rows"], 16 * 16)
        self.assertEqual(result.summary["controls"]["rows-minus-one"], {"overflow_pixels": 32 * 32})  # count > 3
        self.assertEqual(result.controls_numbers["rows-minus-one"], 32 * 32)

    def test_edge_guard_refuses_an_edge_through_pixel_centres_and_accepts_it_half_a_pixel_away(self):
        background = self.path("bg.pfm")
        write_pfm_bytes(background, constant(SMALL, 0.5))
        for x0, expected in ((20.5, 2), (21.0, 0)):  # centres are at i + 0.5: an edge at 20.5 passes through column 20's centres
            scene = Scene(SMALL)
            scene.rect(blended((1.0, 0.0, 0.0), 0.5), x0, 8, 40, 40, 4.0)
            code, _, err = run_main("blend", scene.write(self.path()), "--background", background, "--out", self.path())
            with self.subTest(x0=x0):
                self.assertEqual(code, expected, err)
                if expected:
                    self.assertIn("slot 0", err)
                    self.assertIn("pixel", err)

    def test_a_quad_diagonal_through_pixel_centres_counts_one_fragment_and_no_tie(self):
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 40, 4.0)  # a square: its diagonal i + j = 47 passes through 32 pixel centres
        result = self.blend(scene, constant(SMALL, 0.5))
        self.assertTrue(np.array_equal(result.analysis.count.astype(np.int64), indicator(SMALL, [(8, 8, 40, 40)])))
        self.assertFalse(result.analysis.tie.any())
        self.assertFalse(result.analysis.exact_tie.any())

    def test_lit_textured_cutoff_and_non_lowered_blended_materials_are_refused(self):
        bad = {"lit": material((0.5, 0.5, 0.5, 0.5), (0.0, 0.0, 0.0), 1 | 16), "textured": material((0, 0, 0, 0.5), (1, 0, 0), 4 | 16 | 1, textures=[3, NONE, NONE, NONE, NONE]),
               "cutoff": material((0, 0, 0, 0.5), (1, 0, 0), 4 | 16 | 1, cutoff=0.5), "not lowered": material((0.5, 0.0, 0.0, 0.5), (1, 0, 0), 4 | 16 | 1)}
        background = self.path("bg.pfm")
        write_pfm_bytes(background, constant(SMALL, 0.5))
        for name, mat in bad.items():
            scene = Scene(SMALL)
            scene.rect(mat, 8, 8, 40, 40, 4.0)
            root = scene.write(self.path())
            with self.subTest(name):
                with self.assertRaises(ref.ReferenceRefused):
                    ref.blend(root, constant(SMALL, 0.5))
                code, _, err = run_main("blend", root, "--background", background, "--out", self.path())
                self.assertEqual(code, 2, err)
        lit = Scene(SMALL)
        lit.rect(bad["lit"], 8, 8, 40, 40, 4.0)
        analysis = ref.analyse(lit.write(self.path()), allow_lit=True, edge_guard=False)  # the count-only analysis accepts it
        self.assertEqual(int(analysis.summary["covered_pixels"]), 32 * 32)
        masked = Scene(SMALL)
        masked.rect(material((0, 0, 0, 1), (0.5, 0.5, 0.5), 5, cutoff=0.5), 8, 8, 40, 40, 4.0)  # an opaque cut-out: coverage is not modelled
        with self.assertRaises(ref.ReferenceRefused):
            ref.analyse(masked.write(self.path()))

    def test_a_background_of_the_wrong_size_is_refused_and_main_is_deterministic(self):
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 40, 4.0)
        scene.rect(blended((0.0, 0.0, 1.0), 0.25), 24, 16, 56, 44, 5.0)
        root = scene.write(self.path())
        with self.assertRaises(ref.ReferenceRefused):
            ref.blend(root, constant(ODD, 0.5))
        background = self.path("bg.pfm")
        write_pfm_bytes(background, gradient(SMALL))
        code, _, err = run_main("blend", root, "--background", self.path("wrong.pfm"), "--out", self.path())
        self.assertEqual(code, 2)
        outs = []
        for k in range(2):
            out = self.path("det%d" % k)
            code, stdout, err = run_main("blend", root, "--background", background, "--out", out, "--controls", "submission-order", "rows-minus-one")
            self.assertEqual(code, 0, err)
            self.assertEqual(len(stdout.strip().splitlines()), 1)
            json.loads(stdout)
            self.assertFalse(re.search(r"error:|\[ERROR\]|\| FAIL|failed assertion", stdout + err))
            outs.append(out)
        names = sorted(p.name for p in outs[0].iterdir())
        self.assertEqual(names, ["control-submission-order.pfm", "count.npy", "exact_tie.npy", "reference.pfm", "summary.json", "tie.npy"])
        for name in names:
            self.assertEqual((outs[0] / name).read_bytes(), (outs[1] / name).read_bytes(), name)
        summary = json.loads((outs[0] / "summary.json").read_text())
        self.assertEqual(summary["controls"]["submission-order"], {"file": "control-submission-order.pfm"})
        self.assertEqual(summary["controls"]["rows-minus-one"].keys(), {"overflow_pixels"})
        self.assertNotIn(str(outs[0]), (outs[0] / "summary.json").read_text())  # no output path
        self.assertNotIn("created", (outs[0] / "summary.json").read_text())  # no timestamp


def _plane(k, sign):
    """World matrix of the plane z = -4 + sign * k * x (a 40-unit quad through (0, 0, -4))."""
    return world((0.0, 0.0, -4.0), (40.0, 40.0, 1.0), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [sign * k, 0.0, 1.0]])


# --- ticket 04's numbers ----------------------------------------------------------------------------------------------------------
PLANES = [  # colour, alpha, yaw, pitch (ticket 04's table, typed)
    ((4, 0.5, 0.25), 0.25, 25, 0), ((0.25, 3, 0.5), 0.5, -25, 0), ((0.5, 0.25, 2), 0.75, 0, 20), ((1, 1, 1), 0.375, 0, -20),
    ((2, 2, 0.125), 0.3125, 12, 12), ((0.125, 2, 2), 0.625, -12, -12), ((3, 0.125, 3), 0.1875, 30, -8), ((0.625, 0.625, 0.625), 0.875, -30, 8)]


def t4_camera():
    return camera(1280, 720, math.radians(60.0), position=(0.0, 1.0, 5.0))


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def generate_quads(seed=7):  # ticket 04's generator text
    state = [seed]

    def r(n):
        state[0] = (1664525 * state[0] + 1013904223) % 2 ** 32
        return (state[0] >> 16) % n

    quads = []
    for _ in range(64):
        x0, w, y0, h = 16 * r(64), 16 * (4 + r(28)), 16 * r(32), 16 * (4 + r(20))
        colour = tuple((1 + r(63)) / 16.0 for _ in range(3))
        quads.append({"x0": x0, "y0": y0, "x1": min(x0 + w, 1280), "y1": min(y0 + h, 720), "colour": colour, "alpha": (1 + r(15)) / 16.0})
    permutation = list(range(64))
    for i in range(63, 0, -1):
        j = r(i + 1)
        permutation[i], permutation[j] = permutation[j], permutation[i]
    for q, p in zip(quads, permutation):
        q["d"] = 3.0 + 0.05 * p
    return quads


def quad_world(q):
    m = 2.0 * q["d"] * math.tan(math.radians(60.0) / 2.0) / 720.0
    xa, xb, ya, yb = (q["x0"] - 640) * m, (q["x1"] - 640) * m, 1.0 - (q["y0"] - 360) * m, 1.0 - (q["y1"] - 360) * m
    return world(((xa + xb) / 2.0, (ya + yb) / 2.0, 5.0 - q["d"]), (xb - xa, ya - yb, 1.0))


def t4_scene(spec):
    """A double-precision snapshot of one of ticket 04's rigs: `oit-backdrop`, `oit-planes-N[/dup=1|/light=1]`, `oit-quads`, `oit-absorbers`,
    `oit-occluded`, or `single-P<i>` (one plane with the backdrop)."""
    base, _, field = spec.partition("/")
    lit = field == "light=1"
    scene = Scene(t4_camera())
    a, b = ((0.75, 0.25, 0.125), (0.125, 0.25, 1.0))
    materials = {}
    for col in range(44):
        for row in range(24):
            colour = a if (row + col) % 2 == 0 else b
            if colour not in materials:
                materials[colour] = len(scene.materials)
                scene.materials.append(material((*colour, 1.0), (0, 0, 0), 1) if lit else opaque(colour))
            scene.instances.append({"slot": len(scene.instances), "generation": 0, "flags": 23, "mesh": 0, "material": materials[colour],
                                    "world": world((-8.8 + (col + 0.5) * 0.4, 1.0 - 4.8 + (row + 0.5) * 0.4, -3.0), (0.4, 0.4, 1.0))})
    if base == "oit-occluded":
        scene.add(opaque((0.5, 0.5, 0.5)), quad_world({"x0": 320, "y0": 160, "x1": 960, "y1": 560, "d": 4.5}))
    planes = []
    if base.startswith("oit-planes-"):
        planes = list(range(int(base.rsplit("-", 1)[1])))
        if field == "dup=1":
            planes.append(0)
    elif base == "oit-occluded":
        planes = [0, 1, 2, 3]
    elif base.startswith("single-P"):
        planes = [int(base[len("single-P"):])]
    half = 2.0 if lit else 20.0
    plane_material = {}
    for i in planes:
        colour, alpha, yaw, pitch = PLANES[i]
        if i not in plane_material:
            plane_material[i] = len(scene.materials)
            scene.materials.append(material((*(c / 4.0 for c in colour), alpha), (0, 0, 0), 1 | 16) if lit else blended(colour, alpha))
        rotation = rot_y(math.radians(yaw)) @ rot_x(math.radians(pitch))
        scene.instances.append({"slot": len(scene.instances), "generation": 0, "flags": 23, "mesh": 0, "material": plane_material[i],
                                "world": world((0.0, 1.0, 0.0), (2 * half, 2 * half, 1.0), rotation)})
    if base in ("oit-quads", "oit-absorbers"):
        for q in generate_quads()[:64 if base == "oit-quads" else 32]:
            colour = (0.0, 0.0, 0.0) if base == "oit-absorbers" else q["colour"]
            scene.instances.append({"slot": len(scene.instances), "generation": 0, "flags": 23, "mesh": 0, "material": len(scene.materials),
                                    "world": quad_world(q)})
            scene.materials.append(blended(colour, q["alpha"]))
    return scene


def nonzero(hist):
    return {k: v for k, v in hist.items() if v and k != "0"}


#                 covered, histogram (fragments >= 1), max, ties (fragments, opaque front, opaque behind, tie.npy), exact ties
T4_EXPECTED = {
    "oit-planes-1": (821520, {"1": 821520}, 1, (0, 0, 0, 0), 0),
    "oit-planes-2": (921600, {"1": 200160, "2": 721440}, 2, (0, 0, 0, 0), 0),
    "oit-planes-3": (921600, {"2": 200160, "3": 721440}, 3, (36, 0, 0, 36), 0),
    "oit-planes-4": (921600, {"3": 200160, "4": 721440}, 4, (36, 0, 0, 36), 0),
    "oit-planes-6": (921600, {"5": 200160, "6": 721440}, 6, (188, 0, 0, 188), 2),
    "oit-planes-8": (921600, {"6": 200064, "7": 138432, "8": 583104}, 8, (370, 8, 8, 378), 6),
    "oit-occluded": (808360, {"1": 135920, "2": 6840, "3": 200160, "4": 465440}, 4, (16, 0, 0, 16), 0),
}


class TicketFourNumbers(Tmp):
    results = {}

    @classmethod
    def setUpClass(cls):
        cls.root = pathlib.Path(tempfile.mkdtemp(prefix="f16-ref-t4-"))
        for spec in [*T4_EXPECTED, "oit-backdrop", "oit-planes-4/dup=1", "oit-planes-4/light=1", "oit-quads", "oit-absorbers",
                     *("single-P%d" % i for i in range(8))]:
            scene = t4_scene(spec)
            path = scene.write(cls.root / re.sub(r"[/=]", "_", spec))
            lit = spec.endswith("light=1")
            analysis = ref.analyse(path, allow_lit=lit, edge_guard=not lit)
            rows3 = int(((analysis.count > 3) & ~analysis.tie).sum())  # the K - 1 overflow count, counted by the test
            cls.results[spec] = (analysis.summary, int(analysis.count.max()), rows3)
            del analysis

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_every_rig_reproduces_the_numbers_of_ticket_04(self):
        for spec, (covered, hist, maximum, ties, exact) in T4_EXPECTED.items():
            s = self.results[spec][0]
            with self.subTest(spec):
                self.assertEqual(s["covered_pixels"], covered)
                self.assertEqual(nonzero(s["fragment_histogram"]), hist)
                self.assertEqual(s["fragment_histogram"]["0"], 921600 - covered)
                self.assertEqual(s["max_fragments"], maximum)
                self.assertEqual((s["tie_pixels_fragments"], s["tie_pixels_opaque_front"], s["tie_pixels_opaque_behind"], s["tie_pixels"]), ties)
                self.assertEqual(s["exact_tie_pixels"], exact)

    def test_excluded_fractions_are_far_below_the_void_limit(self):
        for spec in ("oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-planes-6", "oit-planes-8", "oit-quads", "oit-absorbers", "oit-occluded"):
            fraction = self.results[spec][0]["excluded_fraction"]
            with self.subTest(spec):
                self.assertLessEqual(fraction, 1.0 - ROI_MIN)
                self.assertLess(fraction, 0.0005)  # the ticket: "below 0.05 %"

    def test_the_backdrop_alone_and_the_single_planes(self):
        self.assertEqual(self.results["oit-backdrop"][0]["covered_pixels"], 0)
        for i, covered in enumerate([821520, 821520, 921600, 921600, 921600, 921600, 752400, 752400]):
            with self.subTest(plane=i):
                self.assertEqual(self.results["single-P%d" % i][0]["covered_pixels"], covered)

    def test_the_duplicated_plane_ties_exactly_where_it_is_in_front_of_the_backdrop(self):
        s = self.results["oit-planes-4/dup=1"][0]
        self.assertEqual(s["covered_pixels"], 921600)
        self.assertEqual(s["max_fragments"], 5)
        self.assertEqual(s["exact_tie_pixels"], 821520)

    def test_the_lit_variant_counts_from_the_snapshot_alone(self):
        s = self.results["oit-planes-4/light=1"][0]
        self.assertEqual(s["covered_pixels"], 308408)
        self.assertEqual(nonzero(s["fragment_histogram"]), {"1": 24944, "2": 70684, "3": 53748, "4": 159032})
        self.assertEqual((s["tie_pixels_fragments"], s["tie_pixels_opaque_front"], s["tie_pixels_opaque_behind"], s["tie_pixels"]), (28, 0, 0, 28))
        self.assertEqual(s["exact_tie_pixels"], 0)

    def test_the_quad_rigs(self):
        q, a = self.results["oit-quads"], self.results["oit-absorbers"]
        self.assertEqual(q[1], 15)
        self.assertEqual(q[0]["covered_pixels"], 812544)
        self.assertEqual(q[0]["pixels_above_rows"], 401920)
        self.assertEqual(q[0]["overflow_pixels"], 401920)
        self.assertEqual(q[0]["tie_pixels"], 0)
        self.assertGreater(q[2], q[0]["overflow_pixels"])  # K - 1 counts more
        self.assertEqual(a[1], 8)
        self.assertEqual(a[0]["covered_pixels"], 744960)
        self.assertEqual(a[0]["pixels_above_rows"], 92928)
        self.assertEqual(a[0]["tie_pixels"], 0)
        # the ticket's per-mille checks, typed next to the integers (88.2 %, 43.6 %, 10.1 %)
        self.assertEqual(round(1000 * q[0]["covered_pixels"] / 921600), 882)
        self.assertEqual(round(1000 * q[0]["pixels_above_rows"] / 921600), 436)
        self.assertEqual(round(1000 * a[0]["pixels_above_rows"] / 921600), 101)

    def test_the_generator_reproduces_the_ticket_quads(self):
        quads = generate_quads()
        self.assertEqual((quads[0]["x0"], quads[0]["y0"], quads[0]["x1"], quads[0]["y1"], quads[0]["alpha"], round(quads[0]["d"], 6)), (512, 192, 608, 416, 0.0625, 5.35))
        self.assertEqual((quads[1]["x0"], quads[1]["y0"], quads[1]["x1"], quads[1]["y1"], quads[1]["alpha"], round(quads[1]["d"], 6)), (432, 144, 928, 464, 0.5625, 4.05))


# --- ExportedBenchSnapshots ----------------------------------------------------------------------------------------------------
EXPORT_RIGS = ["oit-backdrop", "oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-planes-6", "oit-planes-8", "oit-quads",
               "oit-absorbers", "oit-occluded", "oit-occluded/bg=1", "oit-planes-4/dup=1", "oit-planes-4/light=1"]


class ExportedBenchSnapshots(unittest.TestCase):
    """The snapshots written by exportOfflineReference for the real bench rigs (float32 world matrices): the robust counts are pinned,
    the tie counts (which may cross the band edge by a pixel in float32) are printed for the report."""
    analyses = {}

    @classmethod
    def setUpClass(cls):
        binary = os.environ.get("F16_05_TESTS_BINARY")
        if not binary:
            raise AssertionError("F16_05_TESTS_BINARY is not set: run through `ctest -R f16_reference_python` (it fails, it never skips)")
        cls.root = pathlib.Path(tempfile.mkdtemp(prefix="f16-ref-export-"))
        done = subprocess.run([binary, "-tc=F16 05: the bench rigs export*"], env=dict(os.environ, F16_05_EXPORT_DIR=str(cls.root)),
                              capture_output=True, text=True, timeout=250, check=False)
        if done.returncode != 0:
            raise AssertionError("the export doctest failed:\n" + done.stdout[-3000:] + done.stderr[-1000:])
        for rig in EXPORT_RIGS:
            path = cls.root / re.sub(r"[/=]", "_", rig)
            lit = rig.endswith("light=1")
            analysis = ref.analyse(path, allow_lit=lit, edge_guard=not lit)
            rows3 = int(((analysis.count > 3) & ~analysis.tie).sum())
            cls.analyses[rig] = (analysis.summary, int(analysis.count.min()), rows3)
            del analysis

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def snapshot(self, rig):
        return ref.read_snapshot(self.root / re.sub(r"[/=]", "_", rig))

    def test_the_reader_sees_one_quad_mesh_and_the_backdrop_grid(self):
        for rig in EXPORT_RIGS:
            snap = self.snapshot(rig)
            lit = rig.endswith("light=1")
            with self.subTest(rig):
                self.assertEqual(len(snap["meshes"]), 1)
                positions, faces = snap["meshes"][0]
                self.assertEqual(positions.shape, (4, 3))
                self.assertEqual(faces.tolist(), [[0, 1, 2], [0, 2, 3]])
                flags = [snap["materials"][i["material"]]["flags"] & 0xFF for i in snap["instances"]]
                opaque_instances = [i for i, f in zip(snap["instances"], flags) if not f & 16]
                backdrop = [i for i in opaque_instances if abs(i["world"][14] + 3.0) < 1e-5]
                self.assertEqual(len(backdrop), 1056)
                self.assertEqual(len(opaque_instances), 1056 + (1 if rig.startswith("oit-occluded") else 0))
                expected = sorted((round(-8.8 + (c + 0.5) * 0.4, 3), round(-3.8 + (r + 0.5) * 0.4, 3)) for c in range(44) for r in range(24))
                actual = sorted((round(i["world"][12], 3), round(i["world"][13], 3)) for i in backdrop)
                self.assertEqual(actual, expected)
                for i in backdrop:
                    self.assertEqual(snap["materials"][i["material"]]["flags"] & 0xFF, 1 if lit else 5)
                blended_flags = {snap["materials"][i["material"]]["flags"] & 0xFF for i in snap["instances"] if snap["materials"][i["material"]]["flags"] & 16}
                self.assertEqual(blended_flags, set() if rig in ("oit-backdrop", "oit-occluded/bg=1") else {17 if lit else 21})
                if rig.startswith("oit-occluded"):
                    occluder = [i for i in opaque_instances if abs(i["world"][14] - 0.5) < 1e-5]
                    self.assertEqual(len(occluder), 1)

    def test_the_blended_materials_carry_the_plane_table(self):
        for rig, planes in (("oit-planes-4", [0, 1, 2, 3]), ("oit-planes-8", list(range(8))), ("oit-planes-4/dup=1", [0, 1, 2, 3, 0]), ("oit-planes-4/light=1", [0, 1, 2, 3])):
            snap = self.snapshot(rig)
            blended_materials = [snap["materials"][i["material"]] for i in sorted(snap["instances"], key=lambda i: i["slot"]) if snap["materials"][i["material"]]["flags"] & 16]
            with self.subTest(rig):
                self.assertEqual(len(blended_materials), len(planes))
                for m, p in zip(blended_materials, planes):
                    colour, alpha = PLANES[p][0], PLANES[p][1]
                    self.assertEqual(m["base"][3], alpha)
                    if rig.endswith("light=1"):
                        self.assertEqual(m["base"][:3], [c / 4.0 for c in colour])
                    else:
                        self.assertEqual(m["emissive"], [float(c) for c in colour])
                        self.assertEqual(m["base"][:3], [0.0, 0.0, 0.0])

    def test_the_counts_of_the_exported_planes(self):
        for rig, covered, hist, maximum in (("oit-planes-1", 821520, {"1": 821520}, 1), ("oit-planes-2", 921600, {"1": 200160, "2": 721440}, 2),
                                            ("oit-planes-3", 921600, {"2": 200160, "3": 721440}, 3), ("oit-planes-4", 921600, {"3": 200160, "4": 721440}, 4),
                                            ("oit-planes-6", 921600, {"5": 200160, "6": 721440}, 6)):
            s = self.analyses[rig][0]
            with self.subTest(rig):
                self.assertEqual(s["covered_pixels"], covered)
                self.assertEqual(nonzero(s["fragment_histogram"]), hist)
                self.assertEqual(s["max_fragments"], maximum)
        s8, minimum = self.analyses["oit-planes-8"][0], self.analyses["oit-planes-8"][1]
        self.assertEqual((s8["covered_pixels"], s8["max_fragments"]), (921600, 8))
        self.assertGreaterEqual(minimum, 5)

    def test_the_counts_of_the_exported_quad_rigs_and_the_occluded_rig(self):
        q, a = self.analyses["oit-quads"], self.analyses["oit-absorbers"]
        self.assertEqual((q[0]["max_fragments"], q[0]["pixels_above_rows"], q[0]["covered_pixels"], q[0]["overflow_pixels"]), (15, 401920, 812544, 401920))
        self.assertGreater(q[2], q[0]["overflow_pixels"])
        self.assertEqual((a[0]["max_fragments"], a[0]["pixels_above_rows"], a[0]["covered_pixels"], a[0]["overflow_pixels"]), (8, 92928, 744960, 92928))
        o = self.analyses["oit-occluded"][0]
        self.assertEqual(o["covered_pixels"], 808360)
        self.assertEqual(nonzero(o["fragment_histogram"]), {"1": 135920, "2": 6840, "3": 200160, "4": 465440})
        self.assertEqual(self.analyses["oit-occluded/bg=1"][0]["covered_pixels"], 0)

    def test_exact_ties_and_the_background_rig(self):
        self.assertEqual(self.analyses["oit-planes-4/dup=1"][0]["exact_tie_pixels"], 821520)
        for rig in ("oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4"):
            self.assertEqual(self.analyses[rig][0]["exact_tie_pixels"], 0, rig)
        background = np.random.default_rng(7).random((720, 1280, 3)).astype(np.float32)
        result = ref.blend(self.root / "oit-backdrop", background)
        self.assertTrue(np.array_equal(result.image, background))  # no blended instance: the background unchanged, 0 ULP
        self.assertEqual(self.analyses["oit-backdrop"][0]["covered_pixels"], 0)

    def test_print_the_tie_counts_for_the_report(self):
        for rig in ("oit-planes-3", "oit-planes-4", "oit-planes-6", "oit-planes-8", "oit-occluded", "oit-planes-4/light=1"):
            s = self.analyses[rig][0]
            print("F16_05_EXPORT_TIES %s fragments=%d front=%d behind=%d tie=%d exact=%d covered=%d" % (
                rig, s["tie_pixels_fragments"], s["tie_pixels_opaque_front"], s["tie_pixels_opaque_behind"], s["tie_pixels"], s["exact_tie_pixels"],
                s["covered_pixels"]))
        light = self.analyses["oit-planes-4/light=1"][0]
        print("F16_05_EXPORT_LIGHT histogram=%s" % json.dumps(nonzero(light["fragment_histogram"]), sort_keys=True))


# --- Validity -------------------------------------------------------------------------------------------------------------------
class Validity(Tmp):
    def reference(self, scene, name="ref"):
        root = scene.write(self.path(name + "-snap"))
        background = self.path(name + "-bg.pfm")
        write_pfm_bytes(background, constant(scene.camera, 0.5))
        out = self.path(name)
        code, _, err = run_main("blend", root, "--background", background, "--out", out, "--controls", "alpha-one", "farthest-wins")
        self.assertEqual(code, 0, err)
        return root, out

    def planes_scene(self, mat_a=None, mat_b=None):
        scene = Scene(ODD)
        scene.add(mat_a or blended((1.0, 0.5, 0.0), 0.5), _plane(0.1, -1.0))
        scene.add(mat_b or blended((0.0, 0.5, 1.0), 0.5), _plane(0.1, +1.0))
        return scene

    def validity(self, out, opaque_image, snapshot=None):
        opaque = self.path("opaque.pfm")
        write_pfm_bytes(opaque, opaque_image)
        args = ["validity", out, "--opaque", opaque]
        if snapshot is not None:
            args += ["--opaque-snapshot", snapshot]
        return run_main(*args)

    def test_equal_opaque_image_is_valid_one_roi_pixel_changed_is_not_and_a_band_change_is_ignored(self):
        root, out = self.reference(self.planes_scene())
        alpha_one = ref.read_pfm(out / "control-alpha-one.pfm")
        code, stdout, err = self.validity(out, alpha_one)
        self.assertEqual(code, 0, err)
        self.assertEqual(len(stdout.strip().splitlines()), 1)
        report = json.loads((out / "validity.json").read_text())
        self.assertEqual(report["roi_pixels"], 65 * 48 - 48)
        self.assertEqual(report["excluded_pixels"], 48)
        self.assertEqual(report["differing_pixels"], 0)
        changed = alpha_one.copy()
        changed[10, 5, 0] += np.float32(2 ** -10)
        code, _, _ = self.validity(out, changed)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads((out / "validity.json").read_text())["differing_pixels"], 1)
        band = alpha_one.copy()
        band[10, 32, 0] += np.float32(1.0)  # column 32 is the tie band
        code, _, _ = self.validity(out, band)
        self.assertEqual(code, 0)

    def test_a_control_that_cannot_differ_exits_3_even_when_the_roi_comparison_fails(self):
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 40, 4.0)  # one fragment everywhere: no multi-colour pixel
        root, out = self.reference(scene)
        alpha_one = ref.read_pfm(out / "control-alpha-one.pfm")
        code, _, _ = self.validity(out, alpha_one)
        self.assertEqual(code, 3)
        code, _, _ = self.validity(out, alpha_one + np.float32(1.0))
        self.assertEqual(code, 3)

    def test_opaque_snapshot_equal_modulo_bit_4_only(self):
        scene = self.planes_scene()
        root, out = self.reference(scene)
        alpha_one = ref.read_pfm(out / "control-alpha-one.pfm")
        off = Scene(ODD)  # the --transparency off capture: the blended materials lost bit 4
        off.add(blended((1.0, 0.5, 0.0), 0.5), _plane(0.1, -1.0))
        off.add(blended((0.0, 0.5, 1.0), 0.5), _plane(0.1, +1.0))
        for m in off.materials:
            m["flags"] &= ~16
        good = off.write(self.path("off-good"))
        self.assertEqual(self.validity(out, alpha_one, good)[0], 0)
        moved = Scene(ODD)
        moved.add(blended((1.0, 0.5, 0.0), 0.5), _plane(0.1, -1.0))
        moved.add(blended((0.0, 0.5, 1.0), 0.5), _plane(0.2, +1.0))  # a changed world matrix
        for m in moved.materials:
            m["flags"] &= ~16
        self.assertEqual(self.validity(out, alpha_one, moved.write(self.path("off-moved")))[0], 2)
        recoloured = Scene(ODD)
        recoloured.add(blended((1.0, 0.5, 0.0), 0.5), _plane(0.1, -1.0))
        recoloured.add(blended((0.0, 0.25, 1.0), 0.5), _plane(0.1, +1.0))  # a changed material colour
        for m in recoloured.materials:
            m["flags"] &= ~16
        self.assertEqual(self.validity(out, alpha_one, recoloured.write(self.path("off-colour")))[0], 2)
        other_bit = off.write(self.path("off-bit5"))
        mutate(other_bit, lambda d: d["materials"][0].__setitem__("flags", d["materials"][0]["flags"] | 32))  # another flag differs
        self.assertEqual(self.validity(out, alpha_one, other_bit)[0], 2)


# --- Evaluators -----------------------------------------------------------------------------------------------------------------
def load_module_05():
    spec = importlib.util.spec_from_file_location("f16_keys_05_under_test", REPO / "tools/f16_keys/05.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EvaluatorEnv(Tmp):
    def setUp(self):
        super().setUp()
        self.out = self.tmp / "out"
        self.module = load_module_05()
        self.registry = f16_check.load_registry()
        self.context = {"out": self.out, "binary": None, "variant": None}
        self.background = gradient(SMALL)

    def folder(self, key, suffix=""):
        return f16_check.key_dir(self.out, key, suffix)

    def capture(self, key, scene=None, image=None, report=None, suffix=""):
        folder = self.folder(key, suffix)
        folder.mkdir(parents=True, exist_ok=True)
        if scene is not None:
            scene.write(folder / "snapshot")
        if image is not None:
            write_pfm_bytes(folder / "engine.pfm", image)
        if report is not None:
            (folder / "report.json").write_text(json.dumps(report))
        (folder / "engine.log").write_text("EXIT 0\n")
        return folder

    def background_capture(self, key="oit-backdrop"):
        return self.capture(key, image=self.background)

    def evaluate(self, key, suffix=""):
        spec = self.registry.keys[key]
        evaluator = self.registry.kinds[spec["kind"]]
        return evaluator(self.context, key, spec, self.folder(key, suffix))

    def reference_image(self, scene, controls=()):
        return ref.blend(scene.write(self.path()), self.background, controls=controls)

    @staticmethod
    def three_rects(colours=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), alphas=(0.5, 0.25, 0.75), cam=SMALL, absorbers=False):
        scene = Scene(cam)
        for k, r in enumerate([(8, 8, 40, 32), (24, 16, 56, 40), (16, 4, 48, 36)]):
            scene.rect(blended((0.0, 0.0, 0.0) if absorbers else colours[k], alphas[k]), *r, 3.0 + k)
        return scene

    @staticmethod
    def five_rects():
        scene = Scene(SMALL)
        for k in range(4):
            scene.rect(blended((1.0 - 0.25 * k, 0.5, 0.25 * k), 0.25 + 0.0625 * k), 8, 8, 40, 40, 3.0 + 0.5 * k)
        scene.rect(blended((0.25, 0.5, 1.0), 0.5), 16, 16, 32, 32, 5.0)
        return scene


class Evaluators(EvaluatorEnv):
    def test_oit_1_perfect_engine_passes_with_every_control_failing_and_a_wrong_one_fails(self):
        scene = self.three_rects()
        perfect = self.reference_image(scene).image
        self.background_capture()
        self.capture("oit-planes-2", scene, perfect, {})
        result = self.evaluate("oit-planes-2")
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["submission-order"]["fails_gate"])
        self.assertEqual(list(result["controls"]), ["submission-order"])
        self.assertTrue((self.folder("oit-planes-2") / "evaluation.json").is_file())
        self.assertTrue((self.folder("oit-planes-2") / "reference" / "reference.pfm").is_file())
        json.dumps(result)  # plain Python values only
        self.capture("oit-planes-2", None, perfect * np.float32(1.1))
        self.assertFalse(self.evaluate("oit-planes-2")["pass"])

    def test_oit_1_not_premultiplied_control_on_a_single_fragment_rig(self):
        scene = Scene(SMALL)
        scene.rect(blended((4.0, 4.0, 4.0), 0.25), 8, 8, 40, 40, 4.0)
        self.background_capture()
        self.capture("oit-planes-1", scene, self.reference_image(scene).image, {})
        result = self.evaluate("oit-planes-1")
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["not-premultiplied"]["fails_gate"])

    def test_a_domain_under_90_percent_of_the_image_is_not_void_but_a_tie_band_over_10_percent_is(self):
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 32, 4.0)  # 25 % of the image
        self.background_capture()
        self.capture("oit-planes-1", scene, self.reference_image(scene).image, {})
        result = self.evaluate("oit-planes-1")
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["domain_pixels"], 32 * 24)
        self.assertEqual(result["roi_pixels"], 32 * 24)
        tied = Scene(SMALL)  # two coplanar rectangles: every overlapped pixel is an exact tie
        tied.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 32, 4.0)
        tied.rect(blended((0.0, 0.0, 1.0), 0.5), 8, 8, 40, 32, 4.0)
        self.capture("oit-planes-2", tied, self.reference_image(tied).image, {})
        result = self.evaluate("oit-planes-2")
        self.assertFalse(result["pass"])
        self.assertEqual(result["reason"], "void")

    def test_oit_2_seven_orders_and_the_duplicate_control_and_the_precondition(self):
        scene = self.three_rects()
        image = self.reference_image(scene).image
        spec = self.registry.keys["oit-planes-4@orders"]
        orders = [n for n in spec["needs"] if not n.endswith("/dup=1")]
        self.assertEqual(len(orders), 7)
        for n in orders:
            self.capture(n, scene if n == "oit-planes-4" else None, image)
        self.capture("oit-planes-4/dup=1", None, image + np.float32(0.25))
        result = self.evaluate("oit-planes-4@orders")
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["dup"]["fails_gate"])
        one_ulp = image.copy()
        one_ulp[3, 3, 0] = np.nextafter(one_ulp[3, 3, 0], np.float32(10.0))
        self.capture("oit-planes-4@order-shuffle-3", None, one_ulp)
        self.assertFalse(self.evaluate("oit-planes-4@orders")["pass"])
        self.capture("oit-planes-4@order-shuffle-3", None, image)
        self.capture("oit-planes-4/dup=1", None, image)  # the duplicate does not differ: the control cannot fail
        self.assertFalse(self.evaluate("oit-planes-4@orders")["controls"]["dup"]["fails_gate"])
        self.capture("oit-planes-4/dup=1", None, image + np.float32(0.25))
        tied = Scene(SMALL)
        tied.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 32, 4.0)
        tied.rect(blended((0.0, 0.0, 1.0), 0.5), 8, 8, 40, 32, 4.0)  # coplanar: exact ties
        shutil.rmtree(self.folder("oit-planes-4") / "snapshot")
        tied.write(self.folder("oit-planes-4") / "snapshot")
        result = self.evaluate("oit-planes-4@orders")
        self.assertFalse(result["pass"])
        self.assertEqual(result["reason"], "precondition")

    def test_oit_3_the_engine_count_against_the_reference_count(self):
        scene = self.five_rects()
        self.capture("oit-quads", scene, None, {"transparency": {"overflow_pixels_last": 16 * 16, "rows": 4}})
        result = self.evaluate("oit-quads@count")
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["reference_count"], 16 * 16)
        self.assertTrue(result["controls"]["rows-minus-one"]["fails_gate"])
        self.capture("oit-quads", None, None, {"transparency": {"overflow_pixels_last": 16 * 16 + 1, "rows": 4}})
        self.assertFalse(self.evaluate("oit-quads@count")["pass"])
        self.capture("oit-quads", None, None, {"transparency": {"overflow_pixels_last": 32 * 32, "rows": 3}})
        result = self.evaluate("oit-quads@count")
        self.assertFalse(result["pass"])
        self.assertEqual(result["reason"], "rows")

    def test_oit_4_absorbers_and_the_skipped_control(self):
        scene = self.three_rects(absorbers=True)
        perfect = self.reference_image(scene).image
        self.background_capture()
        self.capture("oit-absorbers", scene, perfect, {})
        result = self.evaluate("oit-absorbers")
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["absorber-skipped"]["fails_gate"])
        self.capture("oit-absorbers", None, perfect * np.float32(1.05))
        self.assertFalse(self.evaluate("oit-absorbers")["pass"])

    def test_oit_5_overflow_pixels_and_the_declared_unsorted_error(self):
        scene = self.five_rects()
        result5 = self.reference_image(scene, controls=["submission-order"])
        self.background_capture()
        self.capture("oit-quads/order=sorted", scene, result5.image, {"transparency": {"rows": 4}})
        self.capture("oit-quads", scene, result5.controls["submission-order"], {"transparency": {"rows": 4}})
        result = self.evaluate("oit-quads/order=sorted")
        self.assertTrue(result["pass"], result)
        self.assertNotIn("unsorted", result["controls"])
        declared = result["declared"]["unsorted"]
        self.assertGreater(declared["max"], 0.0)
        self.assertGreater(declared["p99"], 0.0)
        json.dumps(result)
        self.assertNotIn("declared", self.evaluate("oit-quads"))
        self.capture("oit-quads/order=sorted", None, result5.image * np.float32(1.05))
        self.assertFalse(self.evaluate("oit-quads/order=sorted")["pass"])
        shutil.rmtree(self.folder("oit-quads"))
        self.capture("oit-quads/order=sorted", None, result5.image)
        self.assertNotIn("declared", self.evaluate("oit-quads/order=sorted"))

    def test_a_missing_background_is_a_failing_result_naming_the_key_to_select(self):
        scene = self.three_rects()
        self.capture("oit-planes-2", scene, self.reference_image(scene).image, {})
        result = self.evaluate("oit-planes-2")
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("missing "))
        self.assertIn("select oit-backdrop", result["reason"])
        occluded = self.capture("oit-occluded", scene, self.reference_image(scene).image, {})
        self.assertIn("select oit-occluded/bg=1", self.evaluate("oit-occluded")["reason"])
        self.assertTrue(occluded.is_dir())

    def test_an_import_error_of_the_reference_is_a_runtime_error_naming_the_command(self):
        scene = self.three_rects()
        self.background_capture()
        self.capture("oit-planes-2", scene, self.reference_image(scene).image, {})
        with mock.patch.dict(sys.modules, {"f16_reference": None}):
            with self.assertRaises(RuntimeError) as caught:
                self.evaluate("oit-planes-2")
        self.assertIn("uv run", str(caught.exception))

    def test_an_unknown_gate_is_a_value_error(self):
        spec = dict(self.registry.keys["oit-planes-2"], gate="OIT-3")
        with self.assertRaises(ValueError):
            self.module.evaluate_oit_blend(self.context, "oit-planes-2", spec, self.folder("oit-planes-2"))

    def test_end_to_end_through_the_runner_a_perfect_engine_is_an_unexpected_green_and_an_opaque_one_is_red(self):
        keys = self.tmp / "keys"
        keys.mkdir()
        for ticket in ("04", "05"):
            shutil.copy(REPO / "tools/f16_keys" / (ticket + ".py"), keys / (ticket + ".py"))
        scene = Scene(ODD)
        scene.add(blended((1.0, 0.5, 0.0), 0.5), _plane(0.1, -1.0))
        scene.add(blended((0.0, 0.5, 1.0), 0.5), _plane(0.1, +1.0))
        self.background = gradient(ODD)
        perfect = ref.blend(scene.write(self.path()), self.background).image
        codes = {}
        for label, image in (("perfect", perfect), ("opaque", self.background)):
            out = self.tmp / ("e2e-" + label)
            for key, key_image in (("oit-backdrop", self.background), ("oit-planes-2", image)):
                folder = f16_check.key_dir(out, key)
                folder.mkdir(parents=True)
                (folder / "engine.log").write_text("EXIT 0\n")
                (folder / "report.json").write_text("{}")
                write_pfm_bytes(folder / "engine.pfm", key_image)
                if key == "oit-planes-2":
                    scene.write(folder / "snapshot")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                codes[label] = f16_check.main(["--evaluate", "--expect", "red", "--keys-dir", str(keys), "--out", str(out), "--only", "oit-planes-2",
                                               "--only", "oit-backdrop"])
            results = json.loads((out / "results.json").read_text())
            self.assertEqual(sorted(e["key"] for e in results["entries"]), ["oit-backdrop", "oit-planes-2"])
        self.assertEqual(codes["perfect"], 1)  # a pending key that passes
        self.assertEqual(codes["opaque"], 0)  # a pending key that fails, as expected in red mode


# --- Registry -------------------------------------------------------------------------------------------------------------------
class Registry(EvaluatorEnv):
    def test_the_default_registry_has_the_two_kinds_from_module_05_and_05_owns_no_key(self):
        for kind in ("oit-blend", "oit-count"):
            self.assertIn(kind, self.registry.kinds)
            self.assertEqual(self.registry.kinds[kind].__module__, "f16_keys_05")
        self.assertIn("05", self.registry.modules)
        self.assertEqual([n for n, s in self.registry.keys.items() if s["module"] == "05"], [])
        self.assertEqual(self.module.KEYS, {})
        self.assertEqual(self.module.ACTIVATES, [])
        self.assertEqual(self.module.ABSORBER_MAX_FRAGMENTS, ABSORBER_MAX)

    def test_the_background_rule_maps_every_oit_1_4_5_blend_key_to_a_support_key(self):
        checked = 0
        for name, spec in self.registry.keys.items():
            if spec["kind"] == "oit-blend" and spec["gate"] in ("OIT-1", "OIT-4", "OIT-5"):
                background = self.module.background_key(spec)
                self.assertIn(background, self.registry.keys, name)
                self.assertEqual(self.registry.keys[background]["kind"], "support", name)
                self.assertEqual(background, "oit-occluded/bg=1" if spec["scene"].split("/")[0] == "oit-occluded" else "oit-backdrop", name)
                checked += 1
        self.assertGreaterEqual(checked, 9)

    def test_sibling_equals_the_runners_key_dir_for_every_suffix(self):
        for suffix in ("", "@overflow", "@apple9", "@validate", "@overflow@validate"):
            for own, other in (("oit-planes-2", "oit-backdrop"), ("oit-occluded", "oit-occluded/bg=1"), ("oit-quads/order=sorted", "oit-quads"),
                               ("oit-planes-4@orders", "oit-planes-4@order-shuffle-1")):
                with self.subTest(suffix=suffix, own=own, other=other):
                    self.assertEqual(self.module.sibling(f16_check.key_dir(self.out, own, suffix), own, other), f16_check.key_dir(self.out, other, suffix))

    def test_module_05_imports_nothing_but_the_standard_library_at_module_level(self):
        tree = ast.parse((REPO / "tools/f16_keys/05.py").read_text())
        top = {n.names[0].name.split(".")[0] for n in tree.body if isinstance(n, ast.Import)} | {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
        self.assertNotIn("numpy", top)
        self.assertNotIn("f16_reference", top)


# --- Independence ---------------------------------------------------------------------------------------------------------------
def imported_modules(path):
    tree = ast.parse(pathlib.Path(path).read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


class Independence(unittest.TestCase):
    def test_the_reference_imports_only_the_allowed_modules(self):
        self.assertLessEqual(imported_modules(REPO / "tools/f16_reference.py"), ALLOWED_IMPORTS)

    def test_control_the_same_function_finds_f15_reference_in_the_raster_reference(self):
        self.assertIn("f15_reference", imported_modules(REPO / "tools/f16_raster_reference.py"))

    def test_no_line_starts_an_import_of_a_sibling_tool_and_no_docstring_line_starts_with_import_or_from(self):
        gate = re.compile(r"^\s*(from|import)\s+(f1[0-9]_|f16_|mitsuba|drjit)")
        text = (REPO / "tools/f16_reference.py").read_text().splitlines()
        self.assertEqual([line for line in text if gate.match(line)], [])
        tree = ast.parse("\n".join(text))
        docstrings = [ast.get_docstring(n, clean=False) or "" for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))]
        for doc in docstrings:
            for line in doc.splitlines():
                self.assertFalse(re.match(r"^\s*(import|from)\b", line), line)
        for line in text:
            self.assertFalse(re.match(r"^\s*#\s*(import|from)\b", line), line)

    def test_the_constants_and_thresholds_are_the_ticket_ones(self):
        common = ref.load_thresholds()["common"]
        self.assertEqual((common["tie_band_relative"], common["roi_min_fraction"], common["floor_fraction"]), (RHO, ROI_MIN, FLOOR))
        self.assertEqual((ref.EXACT_TIE_RELATIVE, ref.EDGE_GUARD_PX, ref.BARYCENTRIC_EPSILON, ref.DUPLICATE_HIT_RELATIVE, ref.DEFAULT_ROWS),
                         (EXACT_TIE, EDGE_GUARD, 1e-9, 1e-9, ROWS))

    def test_relative_error_and_ulp_distance(self):
        reference = np.full((2, 2, 3), 0.5, dtype=np.float32)
        candidate = reference.copy()
        candidate[0, 0] = 0.55
        roi = np.ones((2, 2), dtype=bool)
        e, floor = ref.relative_error(candidate, reference, roi, FLOOR)
        self.assertAlmostEqual(floor, 0.025)
        self.assertAlmostEqual(float(e.max()), 0.1, places=6)  # |0.55 - 0.5| / 0.5 on equal-weight grey luminance
        self.assertEqual(int((e > 0).sum()), 1)
        a, b = np.float32([1.0, -0.0, 1.0]), np.float32([np.nextafter(np.float32(1.0), np.float32(2.0)), 0.0, 1.0])
        self.assertEqual(ref.ulp_distance(a, b).tolist(), [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
