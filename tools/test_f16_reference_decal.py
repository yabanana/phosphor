#!/usr/bin/env python3
"""F16 ticket 38b1 (brief 38b3): tests of the `decal` subcommand of tools/f16_reference.py (the analytic reference of DEC-2 / DEC-3).

Every expected value comes from hand arithmetic typed here (two corners of D1's floor rectangle, the blend of the half-opacity rig, the
stage values) or from properties the test builds itself (a one-pixel dilation of the footprint masks, a pinhole projection written in
this file), never from re-running the tool's formula.  The snapshot is a synthetic `scene.json` of the gate's camera (1280x720: at
320x180 a footprint of ~600 px has a pixel-centre count that deviates 1-1.5 % from its area, outside the 0.5 % bound of the ticket).

Run offline (also `ctest -R f16_reference_decal_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_reference_decal.py [Class ...]
"""
from __future__ import annotations

import ast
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

WIDTH, HEIGHT = 1280, 720
FOV_Y = math.radians(60.0)
EYE = np.array([0.0, 2.5, 4.0])
TARGET = np.array([0.0, 0.5, 0.0])
STAGE_ALBEDO, STAGE_MATERIAL = (0.5, 0.5, 0.5), (0.8, 0.0, 1.0)
D1_COLOUR, D2_COLOUR, D3_COLOUR = (0.1, 0.6, 0.9), (0.9, 0.8, 0.1), (0.7, 0.1, 0.7)

# Two corners of D1's floor rectangle, typed by hand: centre (0.3, 0, 0.4) +- 0.75 (cos 25, 0, -sin 25) +- 0.5 (-sin 25, 0, -cos 25)
# with cos 25 = 0.906307787 and sin 25 = 0.422618262 (the local x axis of R_y(25) R_x(-90) and the world image of the local y axis).
CORNER_A = (0.768421709, 0.0, -0.370117590)
CORNER_B = (-0.168421709, 0.0, 1.170117590)


def write_snapshot(root, jitter=(0.0, 0.0), projection="perspective_reverse_z_infinite", width=WIDTH, height=HEIGHT):
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    direction = (TARGET - EYE) / np.linalg.norm(TARGET - EYE)
    scene = {"schema": 1, "linear": True, "mesh_version": 2, "meshes": [], "materials": [], "instances": [],
             "camera": {"position": [float(v) for v in EYE], "direction": [float(v) for v in direction], "up": [0.0, 1.0, 0.0],
                        "fov_y_radians": FOV_Y, "near": 0.05, "far": 0.0, "width": width, "height": height,
                        "jitter_pixels": list(jitter), "projection": projection}}
    (root / "scene.json").write_text(json.dumps(scene))
    return root


def project(point):
    """Pixel coordinates (x right, y down; pixel (i, j) has its centre at (i + 0.5, j + 0.5)) of a world point: the test's own pinhole."""
    direction = (TARGET - EYE) / np.linalg.norm(TARGET - EYE)
    right = np.cross(direction, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    q = np.asarray(point, dtype=np.float64) - EYE
    scale = HEIGHT / (2.0 * math.tan(FOV_Y / 2.0))
    depth = q @ direction
    return WIDTH / 2.0 + scale * (q @ right) / depth, HEIGHT / 2.0 - scale * (q @ up) / depth


def pixel_of(point):
    x, y = project(point)
    return int(math.floor(y)), int(math.floor(x))  # (row, column)


def shifted(mask, dy, dx):
    """`mask` moved by (dy, dx) with False entering from the border."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = mask[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    return out


def dilate(mask):
    out = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= shifted(mask, dy, dx)
    return out


def erode(mask):
    return ~dilate(~mask)


class DecalReferenceCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-reference-decal-test-"))
        cls.snapshot = write_snapshot(cls.tmp / "snapshot")
        cls.footprint = ref.decal_reference(cls.snapshot, "footprint")
        cls.validation = ref.decal_validate_areas(cls.snapshot, "footprint", cls.footprint)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def inside_bit(self, k, arrays=None):
        return (np.asarray((arrays or self.footprint)["inside"]).astype(np.int64) >> k) & 1 == 1

    # --- (c): two corners recomputed by hand --------------------------------------------------------------------------------------

    def test_hand_corners_are_vertices_of_the_d1_floor_polygon(self):
        polygon = ref.decal_footprint_polygon("footprint", 0, 0)
        self.assertEqual(polygon.shape[1], 3)
        for corner in (CORNER_A, CORNER_B):
            distance = np.min(np.linalg.norm(polygon - np.array(corner), axis=1))
            self.assertLess(distance, 1e-8, f"corner {corner} is not a vertex of {polygon.tolist()}")
        distinct = {tuple(np.round(v, 9)) for v in polygon}
        self.assertEqual(len(distinct), 4)  # a rectangle
        np.testing.assert_allclose(polygon[:, 1], 0.0, atol=1e-12)  # on the floor plane

    # --- validation (b) and its control -------------------------------------------------------------------------------------------

    def find(self, result, decal, plane):
        return next(f for f in result["footprints"] if (f["decal"], f["plane"]) == (decal, plane))

    def test_the_four_footprints_satisfy_the_lattice_bound(self):
        footprints = self.validation["footprints"]
        self.assertTrue(self.validation["ok"], footprints)
        self.assertEqual(sorted((f["decal"], f["plane"]) for f in footprints), [(0, 0), (1, 1), (2, 0), (2, 1)])
        for f in footprints:
            print(f"footprint D{f['decal'] + 1} plane {f['plane']}: count {f['count']} area {f['area']:.2f} perimeter {f['perimeter']:.2f} "
                  f"slack {f['slack']:.2f}")
            self.assertAlmostEqual(f["slack"], f["perimeter"] / 2.0 + 1.0)
            self.assertLessEqual(f["area"] - f["slack"], f["count"])
            self.assertLessEqual(f["count"], f["area"] + f["slack"])
            self.assertTrue(f["ok"])
        self.assertEqual(self.validation["degenerate_violations"], [])
        d1 = self.find(self.validation, 0, 0)
        self.assertGreater(d1["count"], 15000)  # 1.5 x 1.0 m at about 4 m from a 623.5 px focal length
        self.assertLess(d1["count"], 20000)

    def test_the_screen_clip_leaves_the_four_on_screen_footprints_unchanged(self):
        # areas typed from the run before the screen clip existed (full precision), perimeters to 0.005 px
        typed = {(0, 0): (18337.086675475235, 605.02), (1, 1): (11906.61476659088, 438.06), (2, 0): (2469.8382621232886, 261.93),
                 (2, 1): (7527.429779275088, 351.85)}
        for key, (area, perimeter) in typed.items():
            f = self.find(self.validation, *key)
            self.assertAlmostEqual(f["area"], area, delta=1e-6)
            self.assertAlmostEqual(f["perimeter"], perimeter, delta=0.005)
            self.assertAlmostEqual(f["area_unclipped"], f["area"], delta=1e-6)
            self.assertAlmostEqual(f["perimeter_unclipped"], f["perimeter"], delta=1e-6)

    def test_a_footprint_leaving_the_screen_satisfies_the_bound_only_when_clipped(self):
        # the camera turned right by about 29 degrees: D2 on the wall (x -2 .. -1) is cut by the left edge of the image
        root = write_snapshot(self.tmp / "yawed")
        scene = json.loads((root / "scene.json").read_text())
        direction = np.array([2.2, -2.0, -4.0]) / np.linalg.norm([2.2, -2.0, -4.0])
        scene["camera"]["direction"] = [float(v) for v in direction]
        (root / "scene.json").write_text(json.dumps(scene))
        arrays = ref.decal_reference(root, "footprint")
        result = ref.decal_validate_areas(root, "footprint", arrays)
        cut = [f for f in result["footprints"] if f["area_unclipped"] - f["area"] > f["slack"]]
        self.assertTrue(cut, result["footprints"])  # unclipped, the polygon's area is beyond the lattice bound of the on-screen count
        for f in cut:
            self.assertGreater(abs(f["count"] - f["area_unclipped"]), f["slack"], f)  # red without the clip
        self.assertTrue(result["ok"], result)  # clipped, every footprint holds
        self.assertEqual(result["degenerate_violations"], [])

    def test_record_why_the_tickets_half_percent_was_replaced(self):
        # |N - A| of D2 on the wall and of D3 on the floor exceed 0.5 % of their areas: a screen-aligned edge cannot meet the ticket's bound.
        for decal, plane in ((1, 1), (2, 0)):
            f = self.find(self.validation, decal, plane)
            self.assertGreater(abs(f["count"] - f["area"]), 0.005 * f["area"], f)

    def test_a_box_scaled_by_1_05_violates_the_lattice_bound_on_every_footprint(self):
        scaled = ref.decal_reference(self.snapshot, "footprint", scale=1.05)
        result = ref.decal_validate_areas(self.snapshot, "footprint", scaled)
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["footprints"]), 4)
        for f in result["footprints"]:
            difference = abs(f["count"] - f["area"])
            print(f"scaled D{f['decal'] + 1} plane {f['plane']}: count {f['count']} area {f['area']:.2f} difference {difference:.2f} "
                  f"slack {f['slack']:.2f}")
            self.assertGreater(difference, f["slack"], f)
            self.assertFalse(f["ok"])

    def test_the_lattice_bound_on_an_axis_aligned_rectangle(self):
        rectangle = [(10.25, 20.25), (110.75, 20.25), (110.75, 80.75), (10.25, 80.75)]
        area, perimeter = ref.decal_polygon_metrics(rectangle)
        self.assertEqual((area, perimeter), (6080.25, 322.0))

        def lattice(x0, x1, y0, y1):  # pixel centres at integer + 0.5
            return sum(1 for i in range(200) for j in range(200) if x0 <= i + 0.5 <= x1 and y0 <= j + 0.5 <= y1)
        count = lattice(10.25, 110.75, 20.25, 80.75)
        self.assertEqual(count, 101 * 61)
        inside = ref.decal_lattice_check(count, area, perimeter)
        self.assertEqual((inside["count"], inside["slack"], inside["ok"]), (6161, 162.0, True))
        self.assertEqual(count - area, 80.75)
        grown = lattice(8.25, 112.75, 18.25, 82.75)  # grown by 2 pixels on every side, judged against the ORIGINAL area and perimeter
        self.assertEqual(grown, 105 * 65)
        outside = ref.decal_lattice_check(grown, area, perimeter)
        self.assertEqual((outside["count"], outside["ok"]), (6825, False))
        self.assertEqual(grown - area, 744.75)
        # a polygon of fewer than 3 vertices holds no pixel
        self.assertEqual(ref.decal_validate_areas(self.snapshot, "footprint-away", ref.decal_reference(self.snapshot, "footprint-away"))["footprints"], [])

    # --- the band, the arrays ------------------------------------------------------------------------------------------------------

    def test_the_band_surrounds_every_footprint_and_is_absent_from_the_middle_of_d1(self):
        band = np.asarray(self.footprint["band"]) != 0
        for k in range(3):
            mask = self.inside_bit(k)
            self.assertTrue(mask.any())
            ring = dilate(mask) & ~mask  # pixels just outside the footprint: a neighbour is inside, they are not
            self.assertTrue(ring.any())
            self.assertTrue(band[ring].all(), f"decal {k}: outside ring pixels outside the band")
            edge = mask & ~erode(mask)
            self.assertTrue(band[edge].all(), f"decal {k}: inside edge pixels outside the band")
        row, column = pixel_of((0.3, 0.0, 0.4))
        self.assertTrue(self.inside_bit(0)[row, column])
        self.assertFalse(band[row - 3:row + 4, column - 3:column + 4].any())
        # The floor-wall corner is a plane boundary: both sides are in the band.
        plane = np.asarray(self.footprint["plane"]).astype(np.int64)
        edges = np.argwhere((plane[1:] == 0) & (plane[:-1] == 1))  # the wall pixel above a floor pixel
        self.assertTrue(len(edges))
        for j, i in edges[::50]:
            self.assertTrue(band[j, i] and band[j + 1, i])

    def test_the_away_rig_has_no_pixel_inside_and_the_same_planes(self):
        away = ref.decal_reference(self.snapshot, "footprint-away")
        self.assertFalse(np.any(away["inside"]))
        np.testing.assert_array_equal(away["plane"], self.footprint["plane"])
        grey = np.where(np.asarray(away["plane"])[..., None] >= 0, 0.5, 0.0)
        np.testing.assert_array_equal(away["albedo"], np.broadcast_to(grey, np.asarray(away["albedo"]).shape))
        result = ref.decal_validate_areas(self.snapshot, "footprint-away", away)
        self.assertTrue(result["ok"])
        self.assertEqual(result["footprints"], [])  # the boxes are parked: no polygon on any plane

    def test_the_arrays_hold_the_stage_the_decals_and_the_sky(self):
        arrays = self.footprint
        for name in ("albedo", "material"):
            self.assertEqual(np.asarray(arrays[name]).shape, (HEIGHT, WIDTH, 3))
        for name in ("inside", "plane", "band"):
            self.assertEqual(np.asarray(arrays[name]).shape, (HEIGHT, WIDTH))
        plane = np.asarray(arrays["plane"]).astype(np.int64)
        self.assertEqual(set(np.unique(plane).tolist()), {-1, 0, 1})
        self.assertEqual(plane[0, 0], -1)  # the top-left ray passes the wall's side edge (x = -4)
        self.assertEqual(plane[0, WIDTH // 2], 1)  # the top-centre ray still hits the wall (3.4 degrees above the horizon, y = 2.9 m)
        np.testing.assert_array_equal(np.asarray(arrays["albedo"])[0, 0], [0.0, 0.0, 0.0])
        # A floor pixel far from every decal carries the stage.
        row, column = pixel_of((-3.0, 0.0, 0.5))
        self.assertEqual((plane[row, column], int(arrays["inside"][row, column])), (0, 0))
        np.testing.assert_allclose(arrays["albedo"][row, column], STAGE_ALBEDO, atol=1e-12)
        np.testing.assert_allclose(arrays["material"][row, column], STAGE_MATERIAL, atol=1e-12)
        # D1 (all four channels, opacity 1): the decal's own parameters, roughness / metallic within their clamps.
        row, column = pixel_of((0.3, 0.0, 0.4))
        self.assertEqual((plane[row, column], int(arrays["inside"][row, column])), (0, 1))
        np.testing.assert_allclose(arrays["albedo"][row, column], D1_COLOUR, atol=1e-12)
        np.testing.assert_allclose(arrays["material"][row, column], (0.2, 1.0, 0.5), atol=1e-12)
        # D2 on the wall (colour only): the stage material.
        row, column = pixel_of((-1.5, 1.5, -2.0))
        self.assertEqual((plane[row, column], int(arrays["inside"][row, column])), (1, 2))
        np.testing.assert_allclose(arrays["albedo"][row, column], D2_COLOUR, atol=1e-12)
        np.testing.assert_allclose(arrays["material"][row, column], STAGE_MATERIAL, atol=1e-12)
        # D3 across the floor-wall corner (colour only), seen on the floor side.
        row, column = pixel_of((2.0, 0.0, -1.9))
        self.assertEqual((plane[row, column], int(arrays["inside"][row, column])), (0, 4))
        np.testing.assert_allclose(arrays["albedo"][row, column], D3_COLOUR, atol=1e-12)
        # ... and on the wall side.
        row, column = pixel_of((2.0, 0.3, -2.0))
        self.assertEqual((plane[row, column], int(arrays["inside"][row, column])), (1, 4))

    def test_half_opacity_blends_the_stage_and_the_decal(self):
        half = ref.decal_reference(self.snapshot, "footprint-half")
        row, column = pixel_of((0.3, 0.0, 0.4))
        stage_albedo, stage_material = np.array(STAGE_ALBEDO), np.array(STAGE_MATERIAL)
        decal_albedo, decal_material = np.array(D1_COLOUR), np.array([0.2, 1.0, 0.5])
        np.testing.assert_allclose(half["albedo"][row, column], 0.5 * stage_albedo + 0.5 * decal_albedo, atol=1e-12)
        np.testing.assert_allclose(half["material"][row, column], 0.5 * stage_material + 0.5 * decal_material, atol=1e-12)
        self.assertEqual(float(half["material"][row, column][0]), 0.5 * 0.8 + 0.5 * 0.2)  # inside the roughness clamp [0.04, 1]
        row, column = pixel_of((-1.5, 1.5, -2.0))
        np.testing.assert_allclose(half["albedo"][row, column], 0.5 * stage_albedo + 0.5 * np.array(D2_COLOUR), atol=1e-12)
        np.testing.assert_array_equal(half["inside"], self.footprint["inside"])  # opacity does not change the footprint

    def test_scale_multiplies_every_half_extent(self):
        scaled = ref.decal_reference(self.snapshot, "footprint", scale=1.05)
        plain = self.inside_bit(0)
        wider = self.inside_bit(0, scaled)
        self.assertTrue((wider | ~plain).all())  # the nominal footprint is inside the scaled one
        self.assertGreater(int(wider.sum()), int(plain.sum()))

    # --- refusals and the command line ---------------------------------------------------------------------------------------------

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ref.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_a_jittered_camera_and_another_projection_are_refused(self):
        for label, kwargs in (("jitter", {"jitter": (0.25, 0.0)}), ("projection", {"projection": "orthographic"})):
            with self.subTest(case=label):
                snapshot = write_snapshot(self.tmp / f"refused-{label}", **kwargs)
                code, _, err = self.run_main(["decal", str(snapshot), "--rig", "footprint", "--out", str(self.tmp / f"out-{label}")])
                self.assertEqual(code, 2)
                self.assertIn("refused", err)
                self.assertFalse((self.tmp / f"out-{label}" / "decal.npz").exists())
        code, _, err = self.run_main(["decal", str(self.tmp / "no-such-snapshot"), "--rig", "footprint", "--out", str(self.tmp / "out-missing")])
        self.assertEqual(code, 2)

    def test_the_command_line_writes_the_arrays_and_the_summary(self):
        out = self.tmp / "out-cli"
        code, stdout, _ = self.run_main(["decal", str(self.snapshot), "--rig", "footprint", "--out", str(out)])
        self.assertEqual(code, 0)
        line = json.loads(stdout.strip().splitlines()[-1])
        self.assertTrue(line["ok"])
        with np.load(out / "decal.npz") as archive:
            self.assertEqual(set(archive.files), {"albedo", "material", "inside", "plane", "band"})
            np.testing.assert_array_equal(archive["inside"], self.footprint["inside"])
        summary = json.loads((out / "summary.json").read_text())
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["rig"], "footprint")
        self.assertEqual(len(summary["footprints"]), len(self.validation["footprints"]))
        # The control: scale 1.05 fails validation (b) and the command line says so with exit 1.
        control = self.tmp / "out-cli-scaled"
        code, stdout, _ = self.run_main(["decal", str(self.snapshot), "--rig", "footprint", "--scale", "1.05", "--out", str(control)])
        self.assertEqual(code, 1)
        self.assertFalse(json.loads((control / "summary.json").read_text())["ok"])
        code, _, _ = self.run_main(["decal", str(self.snapshot), "--rig", "footprint-away", "--out", str(self.tmp / "out-cli-away")])
        self.assertEqual(code, 0)

    # --- the decal_ functions are self-contained (directive N17) --------------------------------------------------------------------

    def test_the_decal_functions_call_nothing_of_the_blending_array_reference(self):
        tree = ast.parse((HERE / "f16_reference.py").read_text())
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        ours = {name for name in functions if name.startswith(("decal_", "_decal_"))}
        self.assertGreaterEqual(len(ours), 4)
        others = set(functions) - ours - {"build_parser", "main", "read_pfm"}  # the file format is not part of either model
        for name in ours:
            used = {n.id for n in ast.walk(functions[name]) if isinstance(n, ast.Name)}
            self.assertFalse(used & others, f"{name} uses {sorted(used & others)} of the other reference")
            self.assertFalse(used & {"CAMERA_KEYS", "THRESHOLDS_PATH"}, name)


# --- attached and ordered decals (ticket 41, brief 41b) ------------------------------------------------------------------------------
# The fixture of the attached rigs, its closed form typed here.
ATTACHED_WIDTH, ATTACHED_HEIGHT = 320, 180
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


def write_attached_snapshot(root, frame=127, kind="attached", panel=None, post=None, width=ATTACHED_WIDTH, height=ATTACHED_HEIGHT):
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


def attached_pixel_of(point, width=ATTACHED_WIDTH, height=ATTACHED_HEIGHT):
    """(row, column) of a world point under the test's own pinhole (pixel (i, j) has its centre at (i + 0.5, j + 0.5))."""
    direction = (TARGET - EYE) / np.linalg.norm(TARGET - EYE)
    right = np.cross(direction, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    q = np.asarray(point, dtype=np.float64) - EYE
    scale = height / (2.0 * math.tan(FOV_Y / 2.0))
    depth = q @ direction
    return int(math.floor(height / 2.0 - scale * (q @ up) / depth)), int(math.floor(width / 2.0 + scale * (q @ right) / depth))


def write_pfm_file(path, image):
    image = np.asarray(image, dtype=np.float32)
    header = f"PF\n{image.shape[1]} {image.shape[0]}\n-1.0\n".encode()
    pathlib.Path(path).write_bytes(header + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes())


class AttachedReferenceCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-reference-attached-test-"))
        cls.snapshots = {kind: write_attached_snapshot(cls.tmp / kind, 127, kind) for kind in ("attached", "hier", "mirrored")}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_the_closed_form_matches_the_ticket_numbers_at_frame_127(self):
        self.assertAlmostEqual(angle_of(127), 2.13841, places=4)  # the ticket's "Fixture"
        ref_matrix, angle = ref._decal_panel_closed_form("attached", 127)
        self.assertAlmostEqual(angle, 2.13841, places=4)
        np.testing.assert_allclose(ref_matrix[:3, 3], (-0.10752, 0.3, 0.16864), atol=1e-4)  # 0.2 (cos a, 0, sin a), hand arithmetic

    def test_validation_a_accepts_each_variant_and_rejects_the_wrong_frame_and_the_missing_mirror(self):
        for kind, rig in (("attached", "attached"), ("hier", "attached-hier"), ("mirrored", "attached-mirrored")):
            with self.subTest(rig=rig):
                result = ref.decal_attached_validate(self.snapshots[kind], rig)
                self.assertTrue(result["ok"], result)
                self.assertLessEqual(result["validation_a"]["max_difference"], 1e-5)
                self.assertEqual(result["validation_a"]["frame"], 127)
                self.assertIsNone(result["validation_b"])
        wrong_frame = write_attached_snapshot(self.tmp / "wrong-frame", 127, "attached", panel=panel_world(100, "attached"))
        self.assertFalse(ref.decal_attached_validate(wrong_frame, "attached")["ok"])
        self.assertFalse(ref.decal_attached_validate(self.snapshots["mirrored"], "attached")["ok"])  # judged without the mirror factor
        self.assertFalse(ref.decal_attached_validate(self.snapshots["attached"], "attached-mirrored")["ok"])
        self.assertFalse(ref.decal_attached_validate(self.snapshots["attached"], "attached-hier")["ok"])

    def positions_of(self, rig, kind, bump=None):
        reference = ref.decal_attached_reference(self.snapshots[kind], rig)
        plane = np.asarray(reference["plane"]).astype(np.int64)
        panel = panel_world(127, kind)
        positions = np.zeros((ATTACHED_HEIGHT, ATTACHED_WIDTH, 3), dtype=np.float64)
        rows, columns = np.nonzero((plane == 2) & (np.asarray(reference["band"]) == 0))
        normal = panel[:3, 2] / np.linalg.norm(panel[:3, 2])
        for row, column in zip(rows, columns):
            positions[row, column] = panel[:3, 3] + 0.3 * panel[:3, 0] * ((column % 7) - 3) / 7.0 + 0.3 * panel[:3, 1] * ((row % 5) - 2) / 5.0
        if bump is not None:
            positions[rows[0], columns[0]] += bump * normal
        return positions

    def test_validation_b_accepts_points_on_the_plane_and_rejects_a_pixel_moved_by_2e_minus_4(self):
        for kind, rig in (("attached", "attached"), ("hier", "attached-hier"), ("mirrored", "attached-mirrored")):
            with self.subTest(rig=rig):
                result = ref.decal_attached_validate(self.snapshots[kind], rig, self.positions_of(rig, kind))
                self.assertTrue(result["ok"], result)
                self.assertLessEqual(result["validation_b"]["max_distance"], 1e-4)
                self.assertGreater(result["validation_b"]["pixels"], 100)
        moved = ref.decal_attached_validate(self.snapshots["attached"], "attached", self.positions_of("attached", "attached", bump=2e-4))
        self.assertFalse(moved["ok"])
        self.assertAlmostEqual(moved["validation_b"]["max_distance"], 2e-4, delta=1e-6)
        with self.assertRaises(ref.ReferenceRefused):
            ref.decal_attached_validate(self.snapshots["attached"], "attached", np.zeros((ATTACHED_HEIGHT, ATTACHED_WIDTH, 3)))

    def test_the_slot_rule_the_box_scale_and_the_refusals(self):
        scaled = ref.decal_reference(self.snapshots["attached"], "attached", 1.05)
        plain = ref.decal_reference(self.snapshots["attached"], "attached")
        self.assertGreater(int((np.asarray(scaled["inside"]) != 0).sum()), int((np.asarray(plain["inside"]) != 0).sum()))
        for kind, rig in (("hier", "attached-hier"), ("mirrored", "attached-mirrored")):
            arrays = ref.decal_reference(self.snapshots[kind], rig)
            plane = np.asarray(arrays["plane"]).astype(np.int64)
            self.assertTrue((np.asarray(arrays["foreign"]) != 0).any(), rig)
            self.assertFalse((np.asarray(arrays["inside"]) != 0)[plane != 2].any(), rig)
        with self.assertRaises(ref.ReferenceRefused):
            ref.decal_reference(self.snapshots["attached"], "attached-nonsense")
        missing = write_attached_snapshot(self.tmp / "no-panel", 127, "attached")
        scene = json.loads((missing / "scene.json").read_text())
        scene["instances"] = [i for i in scene["instances"] if i["mesh"] != 3]
        (missing / "scene.json").write_text(json.dumps(scene))
        with self.assertRaises(ref.ReferenceRefused):
            ref.decal_reference(missing, "attached")
        scene["instances"].append(dict(scene["instances"][0], mesh=3, world=[1.0] * 16))  # not affine
        (missing / "scene.json").write_text(json.dumps(scene))
        with self.assertRaises(ref.ReferenceRefused):
            ref.decal_reference(missing, "attached")

    def test_the_order_rigs_are_blended_in_list_order_by_the_plain_reference(self):
        snapshot = write_snapshot(self.tmp / "order")
        plain, swapped = ref.decal_reference(snapshot, "order"), ref.decal_reference(snapshot, "order-swapped")
        inside = np.asarray(plain["inside"]).astype(np.int64)
        ab = (inside == 0b011) & (np.asarray(plain["band"]) == 0)
        self.assertTrue(ab.any())
        np.testing.assert_allclose(np.asarray(plain["albedo"])[ab][0], (0.1, 0.1, 0.9), atol=1e-12)  # B over A
        np.testing.assert_allclose(np.asarray(swapped["albedo"])[ab][0], (0.9, 0.1, 0.1), atol=1e-12)  # A over B
        bc = (inside == 0b110) & (np.asarray(plain["band"]) == 0)
        self.assertTrue(bc.any())
        np.testing.assert_allclose(np.asarray(plain["albedo"])[bc][0], 0.5 * np.array((0.1, 0.1, 0.9)) + 0.5 * np.array((0.1, 0.9, 0.1)), atol=1e-12)
        self.assertTrue(ref.decal_validate_areas(snapshot, "order", plain)["ok"])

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
        attached = ref.decal_reference(self.snapshots["attached"], "attached")
        plane = np.asarray(attached["plane"]).astype(np.int64)
        albedo = np.asarray(attached["albedo"])
        self.assertEqual(set(np.unique(plane).tolist()), {-1, 0, 1, 2, 3})
        row, column = attached_pixel_of(panel_world(127, "attached")[:3, 3])
        self.assertEqual(plane[row, column], 2)
        self.assertEqual(int(attached["inside"][row, column]), 1)
        np.testing.assert_allclose(albedo[row, column], DECAL_COLOUR, atol=1e-12)
        row, column = attached_pixel_of((0.0, 0.4, 0.1))  # the +z face of the post, inside the decal box
        self.assertEqual(plane[row, column], 3)
        self.assertEqual(int(attached["inside"][row, column]), 0)
        self.assertEqual(float(attached["foreign"][row, column]), 1.0)
        np.testing.assert_array_equal(albedo[row, column], [0.5, 0.5, 0.5])
        foreign = np.asarray(attached["foreign"]) != 0
        self.assertTrue(foreign.any())
        self.assertTrue((plane[foreign] == 3).all())
        self.assertFalse(np.asarray(attached["inside"])[plane == 3].any())

    def test_the_away_twin_has_no_decal_and_no_foreign_pixel(self):
        attached, away = (ref.decal_reference(self.snapshots["attached"], rig) for rig in ("attached", "attached-away"))
        self.assertFalse(np.asarray(away["inside"]).any())
        self.assertFalse(np.asarray(away["foreign"]).any())
        np.testing.assert_array_equal(np.asarray(away["plane"]), np.asarray(attached["plane"]))

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ref.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_the_command_line_of_the_attached_and_order_rigs(self):
        positions = self.tmp / "positions.pfm"
        write_pfm_file(positions, self.positions_of("attached", "attached"))
        out = self.tmp / "out-attached"
        code, stdout, _ = self.run_main(["decal", str(self.snapshots["attached"]), "--rig", "attached", "--positions", str(positions), "--out", str(out)])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(stdout.strip().splitlines()[-1])["ok"])
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual((summary["rig"], summary["ok"]), ("attached", True))
        self.assertGreater(summary["foreign_pixels"], 0)
        self.assertGreater(summary["covered_pixels"], 0)
        with np.load(out / "decal.npz") as archive:
            self.assertEqual(set(archive.files), {"albedo", "material", "inside", "plane", "band", "foreign"})
        code, _, _ = self.run_main(["decal", str(self.snapshots["mirrored"]), "--rig", "attached", "--out", str(self.tmp / "out-bad")])
        self.assertEqual(code, 1)  # validation (a) fails: the mirrored matrix against the plain closed form
        code, _, err = self.run_main(["decal", str(self.snapshots["attached"]), "--rig", "attached", "--textured", "--out", str(self.tmp / "out-t")])
        self.assertEqual(code, 2)
        self.assertIn("refused", err)
        order_out = self.tmp / "out-order"
        code, _, _ = self.run_main(["decal", str(write_snapshot(self.tmp / "order-cli")), "--rig", "order", "--out", str(order_out)])
        self.assertEqual(code, 0)
        self.assertIn("footprints", json.loads((order_out / "summary.json").read_text()))  # the plain branch


if __name__ == "__main__":
    unittest.main()
