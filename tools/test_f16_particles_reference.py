#!/usr/bin/env python3
"""F16 ticket 33a: tests of tools/f16_particles_reference.py (the independent particle image reference).

Run through ctest (`f16_particles_reference_python`, which sets F16_33A_TESTS_BINARY for the `Exported` class) or by hand:
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_particles_reference.py [Class ...]
Every expected value is typed from ticket 33a or from brief 33a, never produced by the tool under test.  Temporary folders only.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import f16_particles_reference as ref  # noqa: E402

WHITE = (1.0, 1.0, 1.0)


def camera(width=1280, height=720, jitter=(0.0, 0.0)):
    """S1 (1280 x 720) and S2 (101 x 101): position 0, looking down -z, fov pi / 3, near 0.05."""
    return {"position": [0.0, 0.0, 0.0], "direction": [0.0, 0.0, -1.0], "up": [0.0, 1.0, 0.0], "fov_y_radians": math.pi / 3.0,
            "near": 0.05, "width": width, "height": height, "jitter_pixels": [float(jitter[0]), float(jitter[1])]}


def emitter(colour, opacity, flags=0, **extra):
    spec = {"color_start": (colour[0], colour[1], colour[2], opacity), "color_end": (colour[0], colour[1], colour[2], opacity),
            "size_start": 1.0, "size_end": 1.0, "flags": flags}
    spec.update(extra)
    return spec


def particle(position, slot=0, size=1.0, age=0.0, lifetime=10.0):
    return {"position": position, "age": age, "lifetime": lifetime, "size": size, "slot": slot}


LINEAR_PARAMS = {"view_row": (0.0, 0.0, -1.0, 0.0), "near": 0.05, "sort": True}


def scene_a(size=0.5):
    """S1: one alpha particle at (0.3, -0.2, -6), colour (1, 1, 1), opacity 0.6, over a black background."""
    dump = ref.make_dump([particle((0.3, -0.2, -6.0), size=size)], [emitter(WHITE, 0.6)], LINEAR_PARAMS, order=[0])
    return dump, camera(), np.zeros((720, 1280, 3))


def scene_b(order=(1, 0)):
    """S2: red particle at z = -4, green at z = -6, both opaque."""
    dump = ref.make_dump([particle((0.0, 0.0, -4.0), slot=0), particle((0.0, 0.0, -6.0), slot=1)],
                         [emitter((1.0, 0.0, 0.0), 1.0), emitter((0.0, 1.0, 0.0), 1.0)], LINEAR_PARAMS, order=list(order))
    return dump, camera(101, 101), np.zeros((101, 101, 3))


def write_dump_files(folder, dump, frame, cli=False, bin_bytes=None, order=None):
    """Writes pool-<frame>.bin / .json (and order-<frame>.bin) the way the engine's dump does; `cli` writes the six keys only."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pool = dump["pool"]
    (folder / f"pool-{frame}.bin").write_bytes(pool.tobytes() if bin_bytes is None else bin_bytes)
    info = {"step": dump["step"], "alive": int(len(pool)), "capacity": dump["capacity"], "spawned": [int(len(pool))], "dropped": [0],
            "died": [0]}
    if not cli:
        info["frame"] = frame
        info["emitter_words"] = [[int(w) for w in e] for e in dump["emitters"]]
        info["params_words"] = [int(w) for w in dump["params"]]
    (folder / f"pool-{frame}.json").write_text(json.dumps(info) + "\n")
    words = dump["order"] if order is None else order
    if words is not None:
        (folder / f"order-{frame}.bin").write_bytes(np.asarray(words, dtype="<u4").tobytes())


def write_snapshot(folder, cam, projection="perspective_reverse_z_infinite", schema=1, linear=True, drop=None):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    body = dict(cam)
    body["projection"] = projection
    if drop:
        body.pop(drop)
    (folder / "scene.json").write_text(json.dumps({"schema": schema, "linear": linear, "camera": body}))


def total_red(image):
    return float(image[:, :, 0].sum())


# --- Contract ----------------------------------------------------------------------------------------------------------------------
class Contract(unittest.TestCase):
    def test_the_life_terms(self):
        self.assertEqual(ref.life_fraction(1.5, 60.0), 0.025)
        self.assertEqual(ref.life_fraction(0.0, 0.0), 1.0)
        self.assertEqual(ref.life_fraction(2.0, 2.0), 1.0)
        self.assertEqual(ref.mix(2.0, 6.0, 0.25), 3.0)
        self.assertEqual(ref.radius(1.0, 2.0, 4.0, 0.5), 1.5)
        self.assertEqual(ref.radius(0.3, 0.0, 1.0, 0.5), 0.3)

    def test_the_tint(self):
        dump = ref.make_dump([particle((0.0, 0.0, -5.0), age=2.5, lifetime=10.0)],
                             [{"color_start": (1.0, 0.0, 0.0, 1.0), "color_end": (0.0, 1.0, 0.0, 0.0), "size_start": 1.0, "size_end": 1.0,
                               "flags": 0}], LINEAR_PARAMS, order=[0])
        look = ref.look(dump)
        self.assertEqual(look["f"].tolist(), [0.25])
        self.assertEqual(look["tint"][0].tolist(), [0.75, 0.25, 0.0, 0.75])
        self.assertEqual(look["radius"].tolist(), [1.0])
        self.assertEqual(look["additive"].tolist(), [False])

    def test_the_coverage_and_the_rows(self):
        self.assertEqual(float(ref.coverage(0.5, 0.5)), 0.25)
        self.assertEqual(float(ref.coverage(0.75, 0.0)), 0.19140625)
        self.assertEqual(float(ref.coverage(1.0, 0.0)), 0.0)
        self.assertEqual(tuple(ref.row((4.0, 0.5, 0.5, 0.5), 0.5, 0)), (1.0, 0.125, 0.125, 0.75))
        self.assertEqual(tuple(ref.row((4.0, 0.5, 0.5, 0.5), 0.5, 1)), (1.0, 0.125, 0.125, 1.0))

    def test_the_constants_against_the_headers(self):
        text = (REPO / "src/renderer/gpu_types.h").read_text() + (REPO / "src/renderer/oit_layout.h").read_text()

        def header(name):
            match = re.search(r"PHOSPHOR_GPU_CONSTANT u32 " + name + r"\s*=\s*(\d+)u?;", text)
            self.assertIsNotNone(match, name)
            return int(match.group(1))

        for name in ("EMITTER_FLAG_ADDITIVE", "EMITTER_FLAG_LIT", "EMITTER_FLAG_VALID", "PARTICLE_PARAM_SORT", "PARTICLE_GROUP",
                     "PARTICLE_SORT_SLICES", "OIT_ROWS"):
            with self.subTest(name):
                self.assertEqual(getattr(ref, name), header(name))
        self.assertEqual((ref.PARTICLE_BYTES, ref.EMITTER_WORDS, ref.PARAMS_WORDS), (48, 52, 64))
        self.assertEqual(ref.PARTICLE_DTYPE.itemsize, 48)
        self.assertEqual(tuple(ref.LUMA), (0.2126, 0.7152, 0.0722))
        self.assertEqual((ref.SUM_BOUND, ref.SUM_BOUND_DERIVED, ref.EXACT, ref.JITTER_TOLERANCE), (1e-3, 1e-5, 1e-12, 1e-9))


# --- SelfTests -----------------------------------------------------------------------------------------------------------------------
def lattice_bounds(radius_px):
    area, perimeter = math.pi * radius_px ** 2, 2.0 * math.pi * radius_px
    return area - perimeter / 2.0 - 1.0, area + perimeter / 2.0 + 1.0


class SelfTests(unittest.TestCase):
    selftest = None

    @classmethod
    def setUpClass(cls):
        cls.selftest = ref.selftest()

    def test_a_the_alpha_sum_and_the_lattice(self):
        dump, cam, bg = scene_a()
        result = ref.render(dump, cam, bg)
        radius_px = result.summary["radius_px_min"]
        self.assertAlmostEqual(radius_px, 51.9615, places=3)
        closed = 0.6 * math.pi * radius_px ** 2 / 3.0
        error = abs(total_red(result.image) - closed) / closed
        self.assertLessEqual(error, 1e-3)
        self.assertLessEqual(error, 1e-5)
        control = abs(total_red(result.image) - 0.6 * math.pi * radius_px ** 2 / 2.0) / (0.6 * math.pi * radius_px ** 2 / 2.0)
        self.assertGreater(control, 1e-3)
        low, high = lattice_bounds(radius_px)
        self.assertGreaterEqual(result.summary["covered_pixels"], low)
        self.assertLessEqual(result.summary["covered_pixels"], high)
        big, bigcam, bigbg = scene_a(size=0.525)
        count = ref.render(big, bigcam, bigbg).summary["covered_pixels"]
        self.assertGreater(count, high)
        for key in ("a_sum", "a_sum_derived", "a_profile_control", "a_lattice", "a_lattice_control"):
            self.assertTrue(self.selftest[key], key)

    def test_b_the_nearer_particle_wins(self):
        dump, cam, bg = scene_b()
        result = ref.render(dump, cam, bg)
        self.assertEqual(result.image[50, 50].tolist(), [1.0, 0.0, 0.0])
        self.assertTrue(result.summary["order_matches_rule"])
        control = ref.render(dump, cam, bg, control="pool-order")
        self.assertEqual(control.image[50, 50].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(control.summary["order"], "pool")
        self.assertEqual(result.summary["order"], "dump")
        for key in ("b_nearer", "b_pool_order"):
            self.assertTrue(self.selftest[key], key)

    def test_c_additive_and_alpha_over_a_background(self):
        bg = np.full((101, 101, 3), 0.25)
        additive = ref.make_dump([particle((0.0, 0.0, -5.0))], [emitter((0.375, 0.625, 5.0), 0.75, flags=1)], LINEAR_PARAMS, order=[0])
        pixel = ref.render(additive, camera(101, 101), bg).image[50, 50]
        np.testing.assert_allclose(pixel, [0.53125, 0.71875, 4.0], rtol=0, atol=1e-12)
        alpha = ref.make_dump([particle((0.0, 0.0, -5.0))], [emitter((4.0, 0.5, 0.5), 0.625)], LINEAR_PARAMS, order=[0])
        pixel = ref.render(alpha, camera(101, 101), bg).image[50, 50]
        np.testing.assert_allclose(pixel, [2.59375, 0.40625, 0.40625], rtol=0, atol=1e-12)
        for key in ("c_additive", "c_alpha"):
            self.assertTrue(self.selftest[key], key)

    def test_d_the_slice_rule(self):
        for args, shift in (((5, 5, 1024), 0), ((0, 1023, 1024), 0), ((0, 1024, 1024), 1), ((0, 2047, 1024), 1), ((0, 2048, 1024), 2),
                            ((0, 0xFFFFFFFF, 1024), 22), ((10, 3, 1024), 0), ((0, 1, 2), 0), ((0, 2, 2), 1), ((0, 4, 2), 2)):
            with self.subTest(args):
                self.assertEqual(ref.slice_shift(*args), shift)
        params = {"view_row": (0.5, 0.25, -1.0, 8.0), "near": 0.05, "sort": True}
        dump = ref.make_dump([particle((2.0, 4.0, 3.0)), particle((4.0, 2.0, 3.0))], [emitter(WHITE, 1.0)], params, order=[0, 1])
        keys = ref.slices(dump)["keys"]
        self.assertEqual([int(k) for k in keys], [0x40E00000, 0x40F00000])
        dump = ref.make_dump([particle((0.0, 0.0, 8.0))], [emitter(WHITE, 1.0)], {"view_row": (0.0, 0.0, -1.0, 8.0), "near": 0.05,
                                                                                   "sort": True}, order=[0])
        self.assertEqual(int(ref.slices(dump)["keys"][0]), 0x3D4CCCCD)
        same = ref.make_dump([particle((1.0, 2.0, 3.0)) for _ in range(2048)], [emitter(WHITE, 1.0)], LINEAR_PARAMS,
                             order=list(range(2048)))
        info = ref.slices(same)
        self.assertEqual(len(np.unique(info["slice"])), 1)
        self.assertEqual(ref.rule_order(same).tolist(), list(range(2048)))
        zs = [-1.0, 4.0, -1.0, 4.0, -1.0, 4.0]
        mixed = ref.make_dump([particle((0.0, 0.0, z)) for z in zs], [emitter(WHITE, 1.0)],
                              {"view_row": (0.0, 0.0, -1.0, 8.0), "near": 0.05, "sort": True}, order=list(range(6)))
        self.assertEqual(ref.rule_order(mixed).tolist(), [0, 2, 4, 1, 3, 5])
        for key in ("d_shift", "d_key", "d_stable"):
            self.assertTrue(self.selftest[key], key)

    def test_e_the_count(self):
        zs = [1.0, 0.0, -0.04, -0.05, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0]
        dump = ref.make_dump([particle((0.0, 0.0, z)) for z in zs], [emitter(WHITE, 1.0)], LINEAR_PARAMS, order=list(range(10)))
        result = ref.count(dump)
        self.assertEqual((result["count"], result["alive"], result["culled"]), (7, 10, 3))
        self.assertTrue(self.selftest["e_count"])

    def test_the_jitter_convention(self):
        dump, cam, bg = scene_a()
        base = ref.screen(dump, cam)
        shifted = ref.screen(dump, camera(jitter=(0.5, 0.0)))
        self.assertAlmostEqual(float(shifted["cx"][0] - base["cx"][0]), 0.5, delta=1e-9)
        self.assertAlmostEqual(float(shifted["cy"][0] - base["cy"][0]), 0.0, delta=1e-9)
        image = ref.render(dump, cam, bg).image
        moved = ref.render(dump, camera(jitter=(1.0, 0.0)), bg).image
        np.testing.assert_allclose(moved[:, 1:], image[:, :-1], rtol=0, atol=1e-12)
        self.assertTrue(self.selftest["jitter_centre"])
        self.assertTrue(self.selftest["jitter_shift"])

    def test_an_empty_dump_renders_the_background(self):
        dump = ref.make_dump([], [emitter(WHITE, 1.0)], LINEAR_PARAMS, order=[])
        bg = np.random.default_rng(1).random((101, 101, 3))
        result = ref.render(dump, camera(101, 101), bg)
        self.assertTrue(np.array_equal(result.image, bg))
        self.assertTrue(self.selftest["empty"])

    def test_the_selftest_function_and_the_command(self):
        for key in ("a_sum", "a_sum_derived", "a_profile_control", "a_lattice", "a_lattice_control", "b_nearer", "b_pool_order",
                    "c_additive", "c_alpha", "d_shift", "d_key", "d_stable", "e_count", "jitter_centre", "jitter_shift", "empty"):
            self.assertIs(self.selftest[key], True, key)
        self.assertIn("values", self.selftest)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = ref.main(["selftest"])
        self.assertEqual(code, 0)
        self.assertEqual(len(out.getvalue().strip().splitlines()), 1)
        json.loads(out.getvalue())


# --- Refusals ------------------------------------------------------------------------------------------------------------------------
class Refusals(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-33a-ref-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def refused_by_main(self, argv):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = ref.main(argv)
        self.assertEqual(code, 2)
        self.assertIn("f16_particles_reference: refused:", err.getvalue())

    def test_a_cli_dump_has_no_emitter_table(self):
        dump, cam, bg = scene_b()
        write_dump_files(self.tmp / "cli", dump, 0, cli=True)
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_dump(self.tmp / "cli", 0)
        self.refused_by_main(["count", str(self.tmp / "cli"), "--frame", "0"])

    def test_a_bin_of_47_bytes(self):
        dump, _, _ = scene_b()
        write_dump_files(self.tmp / "short", dump, 0, bin_bytes=dump["pool"].tobytes()[:47])
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_dump(self.tmp / "short", 0)

    def test_an_orphan_a_lit_emitter_emissive_and_soft(self):
        dump, cam, bg = scene_b()
        dump["pool"]["emitter"][0] = 0 | (7 << 16)
        with self.assertRaises(ref.ReferenceRefused):
            ref.look(dump)
        with self.assertRaises(ref.ReferenceRefused):
            ref.render(dump, cam, bg)
        for extra in ({"flags": 4}, {"emissive": 0.5}, {"soft": 0.5}):
            with self.subTest(extra):
                spec = emitter(WHITE, 1.0, **extra)
                bad = ref.make_dump([particle((0.0, 0.0, -5.0))], [spec], LINEAR_PARAMS, order=[0])
                with self.assertRaises(ref.ReferenceRefused):
                    ref.look(bad)
                with self.assertRaises(ref.ReferenceRefused):
                    ref.render(bad, camera(101, 101), np.zeros((101, 101, 3)))

    def test_an_order_file_that_is_not_a_permutation(self):
        dump, _, _ = scene_b()
        write_dump_files(self.tmp / "bad", dump, 0, order=[0, 0])
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_dump(self.tmp / "bad", 0)
        write_dump_files(self.tmp / "long", dump, 0, order=[0, 1, 2])
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_dump(self.tmp / "long", 0)

    def test_render_without_an_order_file(self):
        dump = ref.make_dump([particle((0.0, 0.0, -4.0))], [emitter(WHITE, 1.0)], LINEAR_PARAMS)
        with self.assertRaises(ref.ReferenceRefused):
            ref.render(dump, camera(101, 101), np.zeros((101, 101, 3)))

    def test_a_background_of_another_size(self):
        dump, cam, _ = scene_b()
        with self.assertRaises(ref.ReferenceRefused):
            ref.render(dump, cam, np.zeros((100, 101, 3)))

    def test_count_without_sort_and_without_a_snapshot(self):
        dump = ref.make_dump([particle((0.0, 0.0, -4.0))], [emitter(WHITE, 1.0)], {"view_row": (0.0, 0.0, -1.0, 0.0), "near": 0.05,
                                                                                    "sort": False})
        with self.assertRaises(ref.ReferenceRefused):
            ref.count(dump)
        write_dump_files(self.tmp / "nosort", dump, 0)
        self.refused_by_main(["count", str(self.tmp / "nosort"), "--frame", "0"])
        # with a snapshot the same dump counts (the camera supplies the view row)
        write_snapshot(self.tmp / "snap", camera())
        result = ref.count(dump, ref.read_camera(self.tmp / "snap"))
        self.assertEqual((result["count"], result["view_source"]), (1, "snapshot"))

    def test_the_snapshot_reader(self):
        write_snapshot(self.tmp / "jittered", camera(jitter=(0.5, 0.0)))
        cam = ref.read_camera(self.tmp / "jittered")
        self.assertEqual(list(cam["jitter_pixels"]), [0.5, 0.0])  # a jittered snapshot is NOT refused
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_camera(self.tmp / "missing")
        write_snapshot(self.tmp / "schema", camera(), schema=2)
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_camera(self.tmp / "schema")
        write_snapshot(self.tmp / "nolinear", camera(), linear=False)
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_camera(self.tmp / "nolinear")
        write_snapshot(self.tmp / "ortho", camera(), projection="orthographic")
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_camera(self.tmp / "ortho")
        write_snapshot(self.tmp / "nokey", camera(), drop="fov_y_radians")
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_camera(self.tmp / "nokey")

    def test_a_frame_mismatch_and_missing_files(self):
        dump, _, _ = scene_b()
        write_dump_files(self.tmp / "d", dump, 3)
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_dump(self.tmp / "d", 4)
        info = json.loads((self.tmp / "d" / "pool-3.json").read_text())
        info["frame"] = 5
        (self.tmp / "d" / "pool-3.json").write_text(json.dumps(info))
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_dump(self.tmp / "d", 3)

    def test_the_pfm_roundtrip_and_refusals(self):
        image = np.random.default_rng(2).random((5, 7, 3)).astype(np.float32)
        ref.write_pfm(self.tmp / "a.pfm", image)
        np.testing.assert_array_equal(ref.read_pfm(self.tmp / "a.pfm"), image)
        raw = (self.tmp / "a.pfm").read_bytes().replace(b"-1.0", b"1.0", 1)
        (self.tmp / "b.pfm").write_bytes(raw)
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_pfm(self.tmp / "b.pfm")


# --- Judge ---------------------------------------------------------------------------------------------------------------------------
class Judge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dump, cam, bg = scene_a()
        cls.result = ref.render(dump, cam, bg)

    def test_a_scale_inside_the_bound_is_met(self):
        judged = ref.par4_judge(self.result.image * 1.005, self.result)
        self.assertTrue(judged["met"])
        self.assertLessEqual(judged["p99"], 0.005 + 1e-12)
        self.assertFalse(judged["void"])
        self.assertEqual(judged["threshold"], 0.01)

    def test_a_scale_outside_the_bound_is_not_met(self):
        judged = ref.par4_judge(self.result.image * 1.02, self.result)
        self.assertFalse(judged["met"])
        self.assertGreater(judged["p99"], 0.01)

    def test_the_thresholds_come_from_the_file(self):
        thresholds = copy.deepcopy(json.loads(ref.THRESHOLDS_PATH.read_text()))
        thresholds["gates"]["par4"]["p99"] = 0.03
        judged = ref.par4_judge(self.result.image * 1.02, self.result, thresholds=thresholds)
        self.assertTrue(judged["met"])
        self.assertEqual(judged["threshold"], 0.03)

    def test_a_scene_without_a_region_of_interest_is_void(self):
        dump, cam, bg = scene_a(size=0.03)
        small = ref.render(dump, cam, bg)
        self.assertLess(small.summary["radius_px_min"], 4.0)
        self.assertLess(small.summary["kept_fraction"], 0.9)
        judged = ref.par4_judge(small.image, small)
        self.assertTrue(judged["void"])
        self.assertFalse(judged["met"])

    def test_a_wrong_shape_is_refused(self):
        with self.assertRaises(ref.ReferenceRefused):
            ref.par4_judge(np.zeros((10, 10, 3)), self.result)


# --- CommandLine ---------------------------------------------------------------------------------------------------------------------
class CommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-33a-cli-"))
        dump, cam, bg = scene_b()
        write_dump_files(self.tmp / "dump", dump, 0)
        write_snapshot(self.tmp / "snap", cam)
        ref.write_pfm(self.tmp / "bg.pfm", bg)
        self.dump, self.cam = dump, cam

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_main(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = ref.main(argv)
        return code, out.getvalue()

    def base(self, out):
        return ["render", str(self.tmp / "dump"), "--frame", "0", "--snapshot", str(self.tmp / "snap"), "--background",
                str(self.tmp / "bg.pfm"), "--out", str(out)]

    def test_render_writes_three_files(self):
        out = self.tmp / "out"
        code, text = self.run_main(self.base(out))
        self.assertEqual(code, 0)
        self.assertEqual(len(text.strip().splitlines()), 1)
        for name in ("reference.pfm", "masks.npz", "summary.json"):
            self.assertTrue((out / name).is_file(), name)
        image = ref.read_pfm(out / "reference.pfm")
        self.assertEqual(image[50, 50].tolist(), [1.0, 0.0, 0.0])
        masks = np.load(out / "masks.npz")
        self.assertEqual(sorted(masks.files), ["count", "covered", "rim", "roi", "tie"])
        summary = json.loads((out / "summary.json").read_text())
        self.assertNotIn("judge", summary)
        self.assertEqual((summary["alive"], summary["drawn"]), (2, 2))

    def test_render_with_an_engine_image_adds_the_judge(self):
        out = self.tmp / "out2"
        ref.write_pfm(self.tmp / "engine.pfm", ref.read_pfm(self.tmp / "bg.pfm"))
        code, text = self.run_main(self.base(out) + ["--engine", str(self.tmp / "engine.pfm")])
        self.assertEqual(code, 0)
        summary = json.loads((out / "summary.json").read_text())
        self.assertIn("judge", summary)
        self.assertFalse(summary["judge"]["met"])  # an engine image equal to the background is not the reference
        self.assertEqual(json.loads(text)["judge"], summary["judge"])

    def test_render_with_the_pool_order_control(self):
        out = self.tmp / "out3"
        code, _ = self.run_main(self.base(out) + ["--control", "pool-order"])
        self.assertEqual(code, 0)
        self.assertEqual(ref.read_pfm(out / "reference.pfm")[50, 50].tolist(), [0.0, 1.0, 0.0])

    def test_count_and_the_slice_report(self):
        code, text = self.run_main(["count", str(self.tmp / "dump"), "--frame", "0"])
        self.assertEqual(code, 0)
        data = json.loads(text)
        self.assertEqual((data["count"], data["alive"], data["culled"]), (2, 2, 0))
        self.assertNotIn("same_slice_pairs", data)
        code, text = self.run_main(["count", str(self.tmp / "dump"), "--frame", "0", "--report-slices"])
        self.assertEqual(code, 0)
        data = json.loads(text)
        for key in ("same_slice_pairs", "slices", "shift", "key_min", "key_max", "view_source"):
            self.assertIn(key, data)
        self.assertEqual((data["same_slice_pairs"], data["slices"], data["view_source"]), (0, 2, "params"))

    def test_usage_errors_exit_two(self):
        for argv in ([], ["bogus"], ["render"], ["count", str(self.tmp / "dump")], ["render", str(self.tmp / "dump"), "--frame", "0"]):
            with self.subTest(argv):
                code, _ = self.run_main(argv)
                self.assertEqual(code, 2)


# --- Exported ------------------------------------------------------------------------------------------------------------------------
FOLDERS = {"particles-image-sparse": 119, "particles-image-dense": 119, "particles-pool-orbit": 599, "particles-budget": 299}


class Exported(unittest.TestCase):
    """The engine-form dumps written by doctest `F16 33a h` (31b's writer with engine = true, 32's params and reference order)."""
    renders = {}
    controls = {}

    @classmethod
    def setUpClass(cls):
        binary = os.environ.get("F16_33A_TESTS_BINARY")
        if not binary:
            raise AssertionError("F16_33A_TESTS_BINARY is not set: run through `ctest -R f16_particles_reference_python` (it fails, it never skips)")
        cls.root = pathlib.Path(tempfile.mkdtemp(prefix="f16-33a-export-"))
        done = subprocess.run([binary, "-tc=F16 33a h*"], env=dict(os.environ, F16_33A_EXPORT_DIR=str(cls.root)), capture_output=True,
                              text=True, timeout=250, check=False)
        if done.returncode != 0:
            raise AssertionError("the export doctest failed:\n" + done.stdout[-3000:] + done.stderr[-1000:])
        for name in ("particles-image-sparse", "particles-image-dense"):
            folder = cls.root / name
            dump = ref.read_dump(folder, FOLDERS[name])
            cam = ref.read_camera(folder / "snapshot")
            background = np.full((int(cam["height"]), int(cam["width"]), 3), 0.25)
            start = time.perf_counter()
            result = ref.render(dump, cam, background)
            elapsed = time.perf_counter() - start
            control = ref.render(dump, cam, background, control="pool-order")
            print(f"33a render {name}: {elapsed:.2f} s, summary {json.dumps(result.summary, sort_keys=True)}")
            cls.renders[name] = (dump, cam, result)
            cls.controls[name] = control

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def contract(self, name):
        return json.loads((self.root / name / "contract.json").read_text())

    def test_the_rule_order_equals_the_exported_order(self):
        for name, frame in FOLDERS.items():
            with self.subTest(name):
                dump = ref.read_dump(self.root / name, frame)
                self.assertEqual(ref.rule_order(dump).tolist(), dump["order"].tolist())

    def test_the_count_equals_the_contract_and_the_budget_is_all_drawn(self):
        for name, frame in FOLDERS.items():
            with self.subTest(name):
                dump = ref.read_dump(self.root / name, frame)
                start = time.perf_counter()
                result = ref.count(dump)
                elapsed = time.perf_counter() - start
                print(f"33a count {name}: {elapsed:.3f} s, {json.dumps(result, sort_keys=True)}")
                self.assertEqual(result["count"], self.contract(name)["drawn"])
                self.assertEqual(result["alive"], self.contract(name)["alive"])
        budget = ref.read_dump(self.root / "particles-budget", 299)
        self.assertEqual(ref.count(budget)["count"], 65536)
        self.assertEqual(ref.skip_group_deficit(budget), 32)

    def test_look_and_screen_against_the_contract(self):
        for name in ("particles-image-sparse", "particles-image-dense"):
            with self.subTest(name):
                dump, cam, _ = self.renders[name]
                look, screen, contract = ref.look(dump), ref.screen(dump, cam), self.contract(name)
                self.assertEqual(len(contract["particles"]), len(dump["pool"]))
                for i, c in enumerate(contract["particles"]):
                    self.assertAlmostEqual(float(look["f"][i]), c["f"], delta=1e-6 * max(1.0, abs(c["f"])))
                    self.assertAlmostEqual(float(look["radius"][i]), c["radius"], delta=1e-6 * abs(c["radius"]))
                    for k in range(4):
                        self.assertAlmostEqual(float(look["tint"][i][k]), c["tint"][k], delta=1e-6)
                    self.assertEqual(bool(look["additive"][i]), c["additive"])
                    self.assertEqual(bool(screen["drawn"][i]), c["drawn"])
                    self.assertAlmostEqual(float(screen["cx"][i]), c["centre_px"][0], delta=2e-3)
                    self.assertAlmostEqual(float(screen["cy"][i]), c["centre_px"][1], delta=2e-3)
                    self.assertAlmostEqual(float(screen["radius_px"][i]), c["radius_px"], delta=2e-3)
                    self.assertAlmostEqual(float(screen["radius_px"][i]), c["radius_px_y"], delta=2e-3)

    def test_the_sparse_fixture(self):
        s = self.renders["particles-image-sparse"][2].summary
        self.assertEqual((s["alive"], s["drawn"], s["same_slice_pairs"], s["max_fragments"], s["pixels_over_rows"]), (12, 12, 0, 4, 0))
        self.assertTrue(45.92 <= s["radius_px_min"] <= 45.94, s["radius_px_min"])
        self.assertTrue(61.91 <= s["radius_px_max"] <= 61.93, s["radius_px_max"])
        self.assertTrue(76800 <= s["covered_pixels"] <= 77000, s["covered_pixels"])
        self.assertTrue(0.944 <= s["kept_fraction"] <= 0.950, s["kept_fraction"])
        self.assertTrue(s["order_matches_rule"])

    def test_the_dense_fixture(self):
        s = self.renders["particles-image-dense"][2].summary
        self.assertEqual((s["alive"], s["same_slice_pairs"], s["max_fragments"]), (16, 0, 15))
        self.assertTrue(128400 <= s["pixels_over_rows"] <= 128900, s["pixels_over_rows"])
        self.assertTrue(149.94 <= s["radius_px_min"] <= 149.96, s["radius_px_min"])
        self.assertTrue(191.59 <= s["radius_px_max"] <= 191.61, s["radius_px_max"])
        self.assertTrue(286900 <= s["covered_pixels"] <= 287500, s["covered_pixels"])
        self.assertTrue(0.929 <= s["kept_fraction"] <= 0.936, s["kept_fraction"])
        self.assertTrue(s["order_matches_rule"])

    def test_the_pool_order_control_fails_the_judge(self):
        for name, low, high in (("particles-image-sparse", 0.15, 0.17), ("particles-image-dense", 0.11, 0.13)):
            with self.subTest(name):
                result = self.renders[name][2]
                judged = ref.par4_judge(self.controls[name].image, result)
                print(f"33a control {name}: p99 {judged['p99']:.4f}")
                self.assertFalse(judged["met"])
                self.assertTrue(low <= judged["p99"] <= high, judged["p99"])
                self.assertTrue(ref.par4_judge(result.image, result)["met"])


# --- DepthComposite (ticket 33b, brief 33b1: the orchestrator note of 2026-11-27) --------------------------------------------------------
class DepthComposite(unittest.TestCase):
    """The composite is back to front by view depth, whatever the order file says; the control composites in pool order."""

    def pair(self, sort, order):
        """S2: red particle 0 at z = -4 (nearest), green particle 1 at z = -6, both opaque, size 1; SORT bit as asked."""
        params = dict(LINEAR_PARAMS, sort=sort)
        dump = ref.make_dump([particle((0.0, 0.0, -4.0), slot=0), particle((0.0, 0.0, -6.0), slot=1)],
                             [emitter((1.0, 0.0, 0.0), 1.0), emitter((0.0, 1.0, 0.0), 1.0)], params, order=list(order))
        return dump, camera(101, 101), np.zeros((101, 101, 3))

    def test_the_identity_order_of_sort_off_is_no_composite_order(self):
        dump, cam, background = self.pair(False, (0, 1))
        result = ref.render(dump, cam, background)
        self.assertEqual(result.image[50, 50].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(result.summary["composite"], "depth")
        self.assertTrue(result.summary["order_matches_rule"])
        control = ref.render(dump, cam, background, control="pool-order")
        self.assertEqual(control.image[50, 50].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(control.summary["composite"], "pool")

    def test_a_sorted_order_file_gives_the_same_pixel(self):
        dump, cam, background = self.pair(True, (1, 0))
        result = ref.render(dump, cam, background)
        self.assertEqual(result.image[50, 50].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(result.summary["composite"], "depth")

    def test_a_truncated_order_file_is_a_refusal(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-33b1-order-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        dump, cam, background = self.pair(True, (1, 0))
        write_dump_files(tmp / "dump", dump, 0)
        (tmp / "dump" / "order-0.bin").write_bytes(b"\x01\x00\x00\x00\x00\x00\x00")  # 7 bytes
        write_snapshot(tmp / "snap", cam)
        ref.write_pfm(tmp / "bg.pfm", background)
        with self.assertRaises(ref.ReferenceRefused) as raised:
            ref.read_dump(tmp / "dump", 0)
        self.assertIn("not a whole number", str(raised.exception))
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = ref.main(["render", str(tmp / "dump"), "--frame", "0", "--snapshot", str(tmp / "snap"), "--background",
                             str(tmp / "bg.pfm"), "--out", str(tmp / "out")])
        self.assertEqual(code, 2)
        self.assertIn("f16_particles_reference: refused:", err.getvalue())


# --- ticket 35a (brief 35a1): the particle lighting model, its judges and its subcommands ----------------------------------------------
from unittest import mock  # noqa: E402

SUN_DIRECTION = (-0.19518001458970663, 0.9759000729485332, -0.09759000729485332)  # -normalize(0.2, -1, 0.1) (brief 35a1, item 4 (1))
SUN_LIGHT = 0.7957747154594767  # 10 / (4 pi): an unshadowed particle's light on the sun fixture (ticket "Fixtures")
FLAG_SUN_RT, FLAG_GI = 4, 8  # PARTICLE_PARAM_SUN_RT, PARTICLE_PARAM_GI (brief 35a "Frozen by brief 35a", b)
LIT = 4  # EMITTER_FLAG_LIT


def sheet(points, size=0.4):
    """The particles of a lit sheet (one lit emitter, colour 0.9, opacity 0.8) at `points`, drawn in pool order."""
    particles = [particle(point, size=size) for point in points]
    return ref.make_dump(particles, [emitter((0.9, 0.9, 0.9), 0.8, LIT)], LINEAR_PARAMS, order=list(range(len(points))))


def with_lighting(dump, sun=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 0.0), environment=(0.0, 0.0, 0.0), flags=0):
    """`dump` with the params words 24-26 (direction), 28-30 (sun irradiance), 32-34 (environment) and word 39's bits set as asked."""
    words = dump["params"].copy()
    floats = words.view(np.float32)
    floats[24:27] = direction
    floats[28:31] = sun
    floats[32:35] = environment
    words[39] |= flags
    return dict(dump, params=words)


def judged_model(light, edge=None):
    """A model dictionary of typed per-particle lights (the judges read only light and edge)."""
    light = np.asarray(light, dtype=np.float64)
    return {"light": light, "edge": np.zeros(len(light), dtype=bool) if edge is None else np.asarray(edge, dtype=bool)}


class LightModel(unittest.TestCase):
    def sun_sheet(self):
        # x = 1.5 in the sun; x = -0.7 under the blocker; x = 0.05 where the shadow edge crosses the sheet (the sun ray from y = 1 meets
        # y = 2.4 at x - 0.28 and y = 2.6 at x - 0.32, and the box's face is x = -0.25)
        return sheet([(1.5, 1.0, 0.0), (-0.7, 1.0, 0.0), (0.05, 1.0, 0.0)])

    def test_the_fixture_inputs(self):
        sun = ref.fixture_inputs("sun", True)
        self.assertEqual(sun["sun"].tolist(), [10.0, 10.0, 10.0])
        for got, expected in zip(sun["direction"], SUN_DIRECTION):
            self.assertAlmostEqual(float(got), expected, delta=1e-12)
        self.assertEqual(sun["environment"].tolist(), [0.0, 0.0, 0.0])
        self.assertIs(sun["rt"], True)
        gi = ref.fixture_inputs("gi", True)
        self.assertEqual(gi["sun"].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(gi["direction"].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(gi["environment"].tolist(), [0.5, 0.5, 0.5])
        self.assertIs(ref.fixture_inputs("sun", False)["rt"], False)
        with self.assertRaises(ref.ReferenceRefused):
            ref.fixture_inputs("unlit", True)

    def test_sun_shadow_and_edge_of_the_fixture_sheet(self):
        model = ref.light_model(self.sun_sheet(), "sun", ref.fixture_inputs("sun", True))
        for channel in range(3):
            self.assertAlmostEqual(float(model["light"][0, channel]), SUN_LIGHT, delta=1e-12)
        self.assertEqual(model["light"][1].tolist(), [0.0, 0.0, 0.0])  # exactly 0 under the blocker
        self.assertEqual(model["visibility"].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(model["edge"].tolist(), [False, False, True])
        self.assertEqual(model["sun"].tolist(), [10.0, 10.0, 10.0])

    def test_without_rt_every_visibility_is_one_by_declaration(self):
        model = ref.light_model(self.sun_sheet(), "sun", ref.fixture_inputs("sun", False))
        self.assertEqual(model["visibility"].tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(model["edge"].tolist(), [False, False, False])
        for channel in range(3):
            for i in range(3):
                self.assertAlmostEqual(float(model["light"][i, channel]), SUN_LIGHT, delta=1e-12)

    def test_the_model_ignores_the_dump_words_of_the_fixture_rows(self):
        plain = self.sun_sheet()
        odd = with_lighting(plain, sun=(3.0, 3.0, 3.0), direction=(0.0, 1.0, 0.0), flags=0)  # sun 3 and the SUN_RT bit clear
        fixture = ref.fixture_inputs("sun", True)
        a, b = ref.light_model(odd, "sun", fixture), ref.light_model(plain, "sun", fixture)
        for name in ("light", "visibility", "edge"):
            self.assertTrue(np.array_equal(a[name], b[name]), name)
        # control: read from the dump instead, the two models differ (sun 3 / (4 pi) against nothing)
        c, d = ref.light_model(odd, "sun", ref.dump_inputs(odd)), ref.light_model(plain, "sun", ref.dump_inputs(plain))
        self.assertFalse(np.array_equal(c["light"], d["light"]))

    def test_a_constant_field_gives_its_radiance(self):
        self.assertAlmostEqual(ref.axis_mean([math.pi * 0.5] * 6), 0.5, delta=1e-12)

    def test_without_a_sun_the_sun_term_is_exactly_zero(self):
        inputs = {"sun": np.zeros(3), "direction": np.zeros(3), "environment": np.full(3, 0.5), "rt": True}
        model = ref.light_model(self.sun_sheet(), "sun", inputs)  # a zero direction with no sun is no horizon refusal
        self.assertTrue(np.array_equal(model["light"], np.full((3, 3), 0.5)))
        self.assertEqual(model["visibility"].tolist(), [1.0, 1.0, 1.0])

    def test_the_gi_mode_is_the_environment_and_refuses_a_sun(self):
        model = ref.light_model(self.sun_sheet(), "gi", ref.fixture_inputs("gi", True))
        self.assertTrue(np.array_equal(model["light"], np.full((3, 3), 0.5)))
        self.assertEqual(model["visibility"].tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(model["edge"].tolist(), [False, False, False])
        with self.assertRaises(ref.ReferenceRefused):
            ref.light_model(self.sun_sheet(), "gi", ref.fixture_inputs("sun", True))

    def test_the_unlit_mode_and_unknown_modes(self):
        model = ref.light_model(self.sun_sheet(), "unlit", ref.fixture_inputs("sun", True))
        self.assertTrue(np.array_equal(model["light"], np.ones((3, 3))))
        self.assertEqual(model["visibility"].tolist(), [1.0, 1.0, 1.0])
        with self.assertRaises(ref.ReferenceRefused):
            ref.light_model(self.sun_sheet(), "moon", ref.fixture_inputs("sun", True))

    def test_a_sun_at_or_below_the_horizon_is_refused_with_rt_only(self):
        for direction in ((0.6, 0.0, 0.8), (0.0, -0.5, 0.8660254037844386)):
            with self.subTest(direction=direction):
                inputs = {"sun": np.full(3, 10.0), "direction": np.asarray(direction), "environment": np.zeros(3), "rt": True}
                with self.assertRaises(ref.ReferenceRefused):
                    ref.light_model(self.sun_sheet(), "sun", inputs)
                model = ref.light_model(self.sun_sheet(), "sun", dict(inputs, rt=False))
                self.assertEqual(model["visibility"].tolist(), [1.0, 1.0, 1.0])

    def test_blocked_is_a_slab_test(self):
        box = ((-1.75, 2.4, -1.5), (-0.25, 2.6, 1.5))
        self.assertTrue(ref.blocked((-1.0, 1.0, 0.0), (0.0, 1.0, 0.0), box))
        self.assertFalse(ref.blocked((-1.0, 3.0, 0.0), (0.0, 1.0, 0.0), box))  # the box is behind the ray
        self.assertFalse(ref.blocked((0.5, 1.0, 0.0), (0.0, 1.0, 0.0), box))  # a zero component outside its slab
        self.assertTrue(ref.blocked((-1.0, 2.5, 0.0), (0.0, 1.0, 0.0), box))  # an origin inside the box leaves it at t > 0

    def test_look_refuses_a_lit_emitter_without_a_light_and_shades_it_with_one(self):
        dump = sheet([(0.0, 0.0, -5.0), (1.0, 0.0, -5.0)])
        with self.assertRaises(ref.ReferenceRefused):
            ref.look(dump)
        shaded = ref.look(dump, np.array([[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]]))
        self.assertAlmostEqual(float(shaded["tint"][0, 0]), 0.45, delta=1e-6)  # colour 0.9 (a float32 word) x light 0.5
        self.assertEqual(shaded["tint"][1, :3].tolist(), [0.0, 0.0, 0.0])
        self.assertAlmostEqual(float(shaded["tint"][0, 3]), 0.8, delta=1e-6)  # the opacity is unchanged
        with self.assertRaises(ref.ReferenceRefused):
            ref.look(dump, np.zeros((3, 3)))

    def test_emissive_adds_to_a_lit_particle_and_scales_an_unlit_one(self):
        dump = ref.make_dump([particle((0.0, 0.0, -5.0), slot=0), particle((1.0, 0.0, -5.0), slot=1)],
                             [emitter((0.9, 0.9, 0.9), 0.8, LIT, emissive=0.25), emitter((0.9, 0.9, 0.9), 0.8, 0, emissive=0.1)],
                             LINEAR_PARAMS, order=[0, 1])
        shaded = ref.look(dump, np.array([[0.5, 0.5, 0.5], [7.0, 7.0, 7.0]]))
        self.assertAlmostEqual(float(shaded["tint"][0, 0]), 0.9 * (0.5 + 0.25), delta=1e-6)  # colour x light + colour x emissive
        self.assertAlmostEqual(float(shaded["tint"][1, 0]), 0.9 * (1.0 + 0.1), delta=1e-6)  # an unlit emitter ignores the light
        with self.assertRaises(ref.ReferenceRefused):
            ref.look(dump)  # emissive without a light stays refused

    def test_soft_stays_refused_with_a_light(self):
        dump = ref.make_dump([particle((0.0, 0.0, -5.0))], [emitter((0.9, 0.9, 0.9), 0.8, LIT, soft=0.5)], LINEAR_PARAMS, order=[0])
        with self.assertRaises(ref.ReferenceRefused):
            ref.look(dump, np.ones((1, 3)))


class Inputs(unittest.TestCase):
    def fixture_dump(self, **over):
        words = dict(sun=(10.0, 10.0, 10.0), direction=SUN_DIRECTION, environment=(0.0, 0.0, 0.0), flags=FLAG_SUN_RT)
        words.update(over)
        return with_lighting(sheet([(1.5, 1.0, 0.0)]), **words)

    def test_the_fixture_words_agree_with_the_fixture_inputs(self):
        self.assertEqual(ref.input_problems(self.fixture_dump(), ref.fixture_inputs("sun", True)), [])

    def test_a_wrong_word_names_its_index(self):
        cases = (("sun", (10.5, 10.0, 10.0), "word 28"), ("environment", (0.25, 0.0, 0.0), "word 32"),
                 ("direction", (SUN_DIRECTION[0], SUN_DIRECTION[1] + 1e-4, SUN_DIRECTION[2]), "word 25"))
        for name, value, label in cases:
            with self.subTest(word=label):
                problems = ref.input_problems(self.fixture_dump(**{name: value}), ref.fixture_inputs("sun", True))
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(label, problems[0])

    def test_a_direction_inside_the_tolerance_is_no_problem(self):
        direction = (SUN_DIRECTION[0], SUN_DIRECTION[1] - 1e-6, SUN_DIRECTION[2])
        self.assertEqual(ref.input_problems(self.fixture_dump(direction=direction), ref.fixture_inputs("sun", True)), [])

    def test_without_a_sun_the_direction_words_must_be_zero(self):
        furnace = with_lighting(sheet([(0.0, 1.8, 0.0)]), environment=(0.5, 0.5, 0.5), flags=FLAG_SUN_RT | FLAG_GI)
        self.assertEqual(ref.input_problems(furnace, ref.fixture_inputs("gi", True)), [])
        bent = with_lighting(sheet([(0.0, 1.8, 0.0)]), direction=(0.0, 1.0, 0.0), environment=(0.5, 0.5, 0.5))
        problems = ref.input_problems(bent, ref.fixture_inputs("gi", True))
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("word 25", problems[0])

    def test_flag_problem(self):
        dump = lambda flags: with_lighting(sheet([(0.0, 0.0, -5.0)]), flags=flags)  # noqa: E731
        self.assertIsNone(ref.flag_problem(dump(FLAG_SUN_RT), True, False))
        self.assertIsNone(ref.flag_problem(dump(FLAG_SUN_RT | FLAG_GI), True, True))
        self.assertIsNone(ref.flag_problem(dump(0), False, False))
        self.assertIn("PARTICLE_PARAM_SUN_RT (4) is clear, expected set", ref.flag_problem(dump(0), True, False))
        self.assertIn("PARTICLE_PARAM_SUN_RT (4) is set, expected clear", ref.flag_problem(dump(FLAG_SUN_RT), False, False))
        self.assertIn("PARTICLE_PARAM_GI (8) is set, expected clear", ref.flag_problem(dump(FLAG_SUN_RT | FLAG_GI), True, False))

    def test_snapshot_sun_is_the_first_directional_light(self):
        root = 1.0246950765959598  # sqrt(1.05)
        scene = {"lights": [{"type": 1, "direction": [0.0, 0.0, 0.0], "color": [1.0, 0.0, 0.0], "intensity": 5.0},
                            {"type": 0, "direction": [0.2 / root, -1.0 / root, 0.1 / root], "color": [1.0, 1.0, 1.0], "intensity": 10.0}]}
        found = ref.snapshot_sun(scene)
        self.assertEqual(found["sun"].tolist(), [10.0, 10.0, 10.0])
        for got, expected in zip(found["direction"], (-0.2 / root, 1.0 / root, -0.1 / root)):
            self.assertAlmostEqual(float(got), expected, delta=1e-7)
        self.assertIsNone(ref.snapshot_sun({"lights": [scene["lights"][0]]}))
        self.assertIsNone(ref.snapshot_sun({}))

    def test_dump_inputs_reads_the_words_and_the_rt_bit(self):
        dump = with_lighting(sheet([(0.0, 0.0, -5.0)]), sun=(1.0, 2.0, 3.0), direction=(0.0, 1.0, 0.0), environment=(0.25, 0.5, 0.75),
                             flags=FLAG_SUN_RT)
        read = ref.dump_inputs(dump)
        self.assertEqual((read["sun"].tolist(), read["direction"].tolist(), read["environment"].tolist(), read["rt"]),
                         ([1.0, 2.0, 3.0], [0.0, 1.0, 0.0], [0.25, 0.5, 0.75], True))
        self.assertIs(ref.dump_inputs(with_lighting(dump, flags=0))["rt"], True)  # flags |= 0 keeps the bit
        self.assertIs(ref.dump_inputs(with_lighting(sheet([(0.0, 0.0, -5.0)]), sun=(1.0, 1.0, 1.0)))["rt"], False)


class LitJudge(unittest.TestCase):
    def test_a_lit_particle_recorded_as_one_misses_by_26_percent(self):
        judged = ref.par5_lit_judge(np.array([[1.0, 1.0, 1.0, 1.0]]), judged_model([[SUN_LIGHT] * 3]))
        self.assertAlmostEqual(judged["mean"], 0.2042 / 0.7958, delta=1e-4)  # the ticket's 26 %
        self.assertFalse(judged["met"])
        self.assertEqual(judged["threshold"], 0.05)

    def test_a_shadowed_particle_is_at_least_25_against_the_floor(self):
        model = judged_model([[1.0] * 3, [0.0] * 3])  # mean model 0.5: floor 0.05 x 0.5 = 0.025
        judged = ref.par5_lit_judge(np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]]), model)
        self.assertAlmostEqual(judged["max"], 1.0 / 0.025, delta=1e-6)
        self.assertGreaterEqual(judged["max"], 25.0)
        self.assertAlmostEqual(judged["floor"], 0.025, delta=1e-12)

    def test_the_furnace_control_magnitude_is_one(self):
        judged = ref.par5_lit_judge(np.array([[1.0, 1.0, 1.0, 1.0]]), judged_model([[0.5] * 3]))
        self.assertAlmostEqual(judged["mean"], 1.0, delta=1e-9)
        self.assertFalse(judged["met"])

    def test_a_perfect_record_set_is_met(self):
        model = judged_model([[SUN_LIGHT] * 3, [0.0] * 3, [SUN_LIGHT] * 3])
        records = np.array([[SUN_LIGHT] * 3 + [1.0], [0.0] * 3 + [0.0], [SUN_LIGHT] * 3 + [1.0]])
        judged = ref.par5_lit_judge(records, model)
        self.assertEqual(judged["mean"], 0.0)
        self.assertTrue(judged["met"])
        self.assertEqual((judged["particles"], judged["edge_excluded"]), (3, 0))

    def test_the_control_replaces_the_light_by_one(self):
        model = judged_model([[0.5] * 3])
        records = np.array([[0.5, 0.5, 0.5, 1.0]])
        self.assertTrue(ref.par5_lit_judge(records, model)["met"])
        controlled = ref.par5_lit_judge(records, model, control="lit-forced-unlit")
        self.assertAlmostEqual(controlled["mean"], 1.0, delta=1e-9)
        self.assertFalse(controlled["met"])

    def test_edge_particles_leave_the_mean_but_not_the_floor(self):
        model = judged_model([[1.0] * 3, [0.0] * 3, [1.0] * 3], edge=[False, True, False])
        records = np.array([[1.0] * 3 + [1.0], [9.0] * 3 + [1.0], [1.0] * 3 + [1.0]])
        judged = ref.par5_lit_judge(records, model)
        self.assertEqual(judged["mean"], 0.0)
        self.assertEqual(judged["edge_excluded"], 1)
        self.assertAlmostEqual(judged["floor"], 0.05 * (2.0 / 3.0), delta=1e-12)  # the mean model over ALL the particles

    def test_the_threshold_comes_from_the_file_and_an_empty_set_is_refused(self):
        thresholds = copy.deepcopy(json.loads(ref.THRESHOLDS_PATH.read_text()))
        thresholds["gates"]["par5"]["mean"] = 0.5
        judged = ref.par5_lit_judge(np.array([[1.0, 1.0, 1.0, 1.0]]), judged_model([[SUN_LIGHT] * 3]), thresholds=thresholds)
        self.assertTrue(judged["met"])
        self.assertEqual(judged["threshold"], 0.5)
        with self.assertRaises(ref.ReferenceRefused):
            ref.par5_lit_judge(np.zeros((0, 4)), judged_model(np.zeros((0, 3))))

    def test_acceptance_of_the_sun_fixture(self):
        model = {"light": np.array([[SUN_LIGHT] * 3, [0.0] * 3]), "visibility": np.array([1.0, 0.0]), "edge": np.array([False, False]),
                 "environment": np.zeros(3)}
        good = np.array([[SUN_LIGHT] * 3 + [1.0], [0.0] * 4])
        self.assertEqual(ref.lit_acceptance(good, model, "sun"), [])
        shadowed = good.copy()
        shadowed[1, 0] = 1e-7
        self.assertTrue(ref.lit_acceptance(shadowed, model, "sun"))
        broken = good.copy()
        broken[0, 1] = float("nan")
        self.assertTrue(ref.lit_acceptance(broken, model, "sun"))
        wrong_visibility = good.copy()
        wrong_visibility[0, 3] = 0.0
        self.assertTrue(ref.lit_acceptance(wrong_visibility, model, "sun"))
        off = good.copy()
        off[0, :3] = SUN_LIGHT * (1.0 + 1e-5)
        self.assertTrue(ref.lit_acceptance(off, model, "sun"))

    def test_acceptance_with_an_environment_is_exact_for_shadowed_particles(self):
        model = {"light": np.array([[0.25] * 3]), "visibility": np.array([0.0]), "edge": np.array([False]), "environment": np.full(3, 0.25)}
        self.assertEqual(ref.lit_acceptance(np.array([[0.25, 0.25, 0.25, 0.0]]), model, "sun"), [])
        self.assertTrue(ref.lit_acceptance(np.array([[0.2500001, 0.25, 0.25, 0.0]]), model, "sun"))

    def test_acceptance_skips_edge_particles_but_not_nan(self):
        model = {"light": np.array([[SUN_LIGHT] * 3]), "visibility": np.array([0.0]), "edge": np.array([True]), "environment": np.zeros(3)}
        self.assertEqual(ref.lit_acceptance(np.array([[9.0, 9.0, 9.0, 0.5]]), model, "sun"), [])
        self.assertTrue(ref.lit_acceptance(np.array([[float("nan"), 0.0, 0.0, 0.0]]), model, "sun"))

    def test_acceptance_of_the_furnace_wants_visibility_one(self):
        model = {"light": np.array([[0.5] * 3]), "visibility": np.array([1.0]), "edge": np.array([False]), "environment": np.full(3, 0.5)}
        self.assertEqual(ref.lit_acceptance(np.array([[0.5, 0.5, 0.5, 1.0]]), model, "gi"), [])
        self.assertTrue(ref.lit_acceptance(np.array([[0.5, 0.5, 0.5, 0.0]]), model, "gi"))
        with self.assertRaises(ref.ReferenceRefused):
            ref.lit_acceptance(np.array([[0.5, 0.5, 0.5, 1.0]]), model, "moon")

    def test_read_lit(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-35a1-lit-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        values = np.array([[0.5, 0.25, 0.125, 1.0], [0.0, 0.0, 0.0, 0.0], [2.0, 4.0, 8.0, 1.0]], dtype="<f4")
        (tmp / "lit-3.bin").write_bytes(values.tobytes())
        read = ref.read_lit(tmp, 3, 3)
        self.assertEqual(read.shape, (3, 4))
        self.assertEqual(read.tolist(), values.astype(np.float64).tolist())
        (tmp / "lit-4.bin").write_bytes(values.tobytes()[:47])
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_lit(tmp, 4, 3)
        with self.assertRaises(ref.ReferenceRefused):
            ref.read_lit(tmp, 5, 3)  # missing


class CompositeJudge(unittest.TestCase):
    CAMERA = camera(101, 101)

    def disc(self, size=2.2):
        # one lit particle of colour 0.9 and opacity 0.8 at (0, 0, -5): the camera centre (50.5, 50.5) is pixel (50, 50)'s centre, w = 1, a = 0.8
        return sheet([(0.0, 0.0, -5.0)], size=size), np.full((101, 101, 3), 0.5)

    def test_the_reference_against_itself_has_mean_zero(self):
        dump, background = self.disc()
        result = ref.render(dump, self.CAMERA, background, light=np.full((1, 3), 0.5))
        judged = ref.par5_composite_judge(result.image, result)
        self.assertEqual(judged["mean"], 0.0)
        self.assertFalse(judged["void"])
        self.assertTrue(judged["met"])
        self.assertEqual(judged["threshold"], 0.05)

    def test_the_furnace_control_magnitude_at_the_disc_centre(self):
        dump, background = self.disc()
        engine = ref.render(dump, self.CAMERA, background, light=np.full((1, 3), 0.5)).image
        control = ref.render(dump, self.CAMERA, background, light=np.ones((1, 3)))
        judged = ref.par5_composite_judge(engine, control)  # the engine is the candidate: the error divides by the light-1 reference
        self.assertFalse(judged["met"])
        self.assertGreater(judged["mean"], 0.05)
        e, _ = ref.relative_error(engine, control.image, control.roi, 0.05)
        centre = np.zeros(control.roi.shape)
        centre[control.roi] = e
        a = 0.8
        self.assertAlmostEqual(float(centre[50, 50]), 0.45 * a / (0.5 + 0.4 * a), delta=1e-6)  # R15: 43.9 %, not the ticket's 78 %
        c32, a32 = float(np.float32(0.9)), float(np.float32(0.8))  # the words are float32: the same formula with the pixel's own c and a
        self.assertAlmostEqual(float(centre[50, 50]), 0.5 * c32 * a32 / (0.5 * (1.0 - a32) + c32 * a32), delta=1e-9)

    def test_a_small_scene_is_void(self):
        dump, background = self.disc(size=0.3)
        result = ref.render(dump, self.CAMERA, background, light=np.full((1, 3), 0.5))
        judged = ref.par5_composite_judge(result.image, result)
        self.assertTrue(judged["void"])
        self.assertFalse(judged["met"])
        self.assertLess(judged["kept_fraction"], 0.9)

    def test_exclude_removes_the_pixels_of_the_excluded_particle(self):
        wide = camera(301, 101)
        background = np.full((101, 301, 3), 0.5)
        two = sheet([(-2.5, 0.0, -5.0), (2.5, 0.0, -5.0)], size=2.2)
        light = np.full((2, 3), 0.5)
        plain = ref.render(two, wide, background, light=light)
        kept = ref.render(two, wide, background, light=light, exclude=np.array([False, True]))
        alone = ref.render(sheet([(-2.5, 0.0, -5.0)], size=2.2), wide, background[:, :], light=light[:1])
        self.assertEqual(kept.summary["excluded_particles"], 1)
        self.assertGreater(kept.summary["excluded_pixels"], 0)
        self.assertEqual(kept.summary["roi_pixels"], alone.summary["roi_pixels"])
        self.assertLess(kept.summary["kept_fraction"], plain.summary["kept_fraction"])
        self.assertTrue(np.array_equal(kept.image, plain.image))  # the image is the same: exclusion only shrinks the region of interest
        everything = ref.render(two, wide, background, light=light, exclude=np.array([True, True]))
        self.assertEqual(everything.summary["roi_pixels"], 0)
        self.assertEqual(everything.summary["excluded_pixels"], everything.summary["covered_pixels"])

    def test_without_the_new_arguments_the_summary_is_the_base(self):
        dump, cam, background = scene_a()
        summary = ref.render(dump, cam, background).summary
        self.assertNotIn("excluded_particles", summary)
        self.assertNotIn("excluded_pixels", summary)


class Precheck(unittest.TestCase):
    def furnace(self, points=None, **over):
        points = points or [(x, y, 0.0) for x in (-0.9, -0.3, 0.3, 0.9) for y in (1.35, 1.8, 2.25)]
        words = dict(environment=(0.5, 0.5, 0.5), flags=FLAG_SUN_RT | FLAG_GI)
        words.update(over)
        return with_lighting(sheet(points, size=0.3), **words)

    def test_the_fixture_box_passes(self):
        result = ref.furnace_precheck(self.furnace())
        self.assertEqual(result["environment"], [0.5, 0.5, 0.5])
        self.assertEqual(result["sun_irradiance"], [0.0, 0.0, 0.0])
        self.assertTrue(result["centres_inside"])
        self.assertTrue(result["probes_outside_walls"])
        self.assertTrue(result["ok"])

    def test_a_centre_outside_the_grid_fails(self):
        result = ref.furnace_precheck(self.furnace(points=[(0.0, 1.8, 0.0), (2.09, 1.8, 0.0)]))  # 2.09 + 0.02 > the grid's x = 2.1
        self.assertFalse(result["centres_inside"])
        self.assertFalse(result["ok"])

    def test_a_probe_inside_a_wall_fails(self):
        with mock.patch.object(ref, "FURNACE_GRID", ((-1.8, 0.9, -2.1), 0.6, (8, 4, 8))):  # probes at x = -1.8: inside the wall x in [-1.85, -1.75]
            result = ref.furnace_precheck(self.furnace())
        self.assertTrue(result["centres_inside"])
        self.assertFalse(result["probes_outside_walls"])
        self.assertFalse(result["ok"])

    def test_a_wrong_environment_or_a_sun_fails(self):
        self.assertFalse(ref.furnace_precheck(self.furnace(environment=(0.25, 0.25, 0.25)))["ok"])
        self.assertFalse(ref.furnace_precheck(self.furnace(sun=(1.0, 1.0, 1.0)))["ok"])


class LightCommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-35a1-cli-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        dump = with_lighting(sheet([(0.0, 0.0, -5.0)], size=2.2), sun=(10.0, 10.0, 10.0), direction=SUN_DIRECTION, flags=FLAG_SUN_RT)
        write_dump_files(self.tmp / "dump", dump, 7)
        (self.tmp / "dump" / "lit-7.bin").write_bytes(np.array([[SUN_LIGHT] * 3 + [1.0]], dtype="<f4").tobytes())
        write_snapshot(self.tmp / "snap", camera(101, 101))
        background = np.full((101, 101, 3), 0.5)
        ref.write_pfm(self.tmp / "bg.pfm", background)
        ref.write_pfm(self.tmp / "engine.pfm", ref.render(dump, camera(101, 101), background, light=np.full((1, 3), SUN_LIGHT)).image)
        self.dump = dump

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ref.main(argv)
        return code, out.getvalue(), err.getvalue()

    def render_arguments(self, *extra):
        return ["render", str(self.tmp / "dump"), "--frame", "7", "--snapshot", str(self.tmp / "snap"), "--background",
                str(self.tmp / "bg.pfm"), "--out", str(self.tmp / "out"), *extra]

    def test_render_with_a_light_judges_the_composite(self):
        code, text, _ = self.run_main(self.render_arguments("--light", "sun", "--rt", "on", "--inputs", "fixture", "--exclude-edge",
                                                           "--engine", str(self.tmp / "engine.pfm")))
        self.assertEqual(code, 0)
        summary = json.loads(text)
        self.assertTrue(summary["judge"]["met"])
        self.assertFalse(summary["judge"]["void"])
        self.assertEqual(summary["excluded_particles"], 0)
        self.assertEqual(ref.read_pfm(self.tmp / "out" / "reference.pfm").shape, (101, 101, 3))

    def test_render_with_the_unlit_control_fails_the_gate(self):
        code, text, _ = self.run_main(self.render_arguments("--light", "unlit", "--engine", str(self.tmp / "engine.pfm")))
        self.assertEqual(code, 0)
        self.assertFalse(json.loads(text)["judge"]["met"])

    def test_render_without_a_light_refuses_the_lit_emitter(self):
        code, _, error = self.run_main(self.render_arguments())
        self.assertEqual(code, 2)
        self.assertIn("f16_particles_reference: refused:", error)

    def test_lit_dump_prints_the_judge_the_acceptance_the_inputs_and_the_precheck(self):
        code, text, _ = self.run_main(["lit-dump", str(self.tmp / "dump"), "--frame", "7", "--light", "sun"])
        self.assertEqual(code, 0)
        data = json.loads(text)
        self.assertTrue(data["judge"]["met"])
        self.assertEqual((data["acceptance"], data["inputs"], data["precheck"]), ([], [], None))
        code, text, _ = self.run_main(["lit-dump", str(self.tmp / "dump"), "--frame", "7", "--light", "sun", "--control", "lit-forced-unlit"])
        self.assertEqual(code, 0)
        self.assertFalse(json.loads(text)["judge"]["met"])

    def test_lit_dump_of_the_gi_light_reports_the_precheck(self):
        code, text, _ = self.run_main(["lit-dump", str(self.tmp / "dump"), "--frame", "7", "--light", "gi"])
        self.assertEqual(code, 0)  # the fixture's furnace inputs: the dump's sun and environment words disagree and are reported
        data = json.loads(text)
        self.assertTrue(any("word 28" in problem for problem in data["inputs"]), data["inputs"])
        self.assertFalse(data["precheck"]["ok"])
        self.assertEqual(data["precheck"]["sun_irradiance"], [10.0, 10.0, 10.0])
        code, _, _ = self.run_main(["lit-dump", str(self.tmp / "dump"), "--frame", "7", "--light", "gi", "--inputs", "dump"])
        self.assertEqual(code, 2)  # read from the dump, the furnace model meets a sun and refuses it

    def test_lit_dump_refuses_a_missing_or_truncated_record_file(self):
        (self.tmp / "dump" / "lit-7.bin").write_bytes(b"\x00" * 15)
        code, _, error = self.run_main(["lit-dump", str(self.tmp / "dump"), "--frame", "7", "--light", "sun"])
        self.assertEqual(code, 2)
        self.assertIn("refused", error)
        code, _, _ = self.run_main(["lit-dump", str(self.tmp / "dump"), "--frame", "8", "--light", "sun"])
        self.assertEqual(code, 2)

    def test_the_existing_subcommands_keep_their_usage_errors(self):
        for argv in (["lit-dump"], ["lit-dump", str(self.tmp / "dump")], ["render", str(self.tmp / "dump"), "--frame", "7", "--light", "moon"]):
            with self.subTest(argv):
                code, _, _ = self.run_main(argv)
                self.assertEqual(code, 2)


# --- ticket 35b (brief 35b1): fog on particles, the soft fade, their judges and the subcommands ------------------------------------------
# Every expected value is typed from ticket 35b ("Declared model", "Reference", the acceptance numbers T(0, 6 m) = 0.942 and T(0, 36 m) = 0.698) or
# from brief 35b1 item 4 / item 6; nothing compares a reference fog pixel or (L, T) with an engine value (RB14).
import dataclasses  # noqa: E402
import hashlib  # noqa: E402

import f16_reference  # noqa: E402

WIDTH, HEIGHT = 640, 360
SCALE = HEIGHT / (2.0 * math.tan(math.pi / 6.0))  # pixels per metre at view depth 1 (fovY 60 degrees, 360 rows)
SOFT_CAMERA = {"position": [0.0, 6.0, 2.0], "direction": [0.0, -6.0, -2.0], "up": [0.0, 1.0, 0.0], "fov_y_radians": math.pi / 3.0,
               "near": 0.05, "width": WIDTH, "height": HEIGHT, "jitter_pixels": [0.0, 0.0]}  # the soft fixture's camera (0, 6, 2) -> (0, 0, 0)
# sha256 of the image bytes, the five masks and the sorted summary JSON of the BASE render (commit 7b99b2ea, before brief 35b1 touched the file)
BASE_DIGESTS = {"scene_a": "7bcae65227bc48367f5bebaa619b52a77a45db91c59bbdf91f7a3ce64d939164",
                "scene_b": "73b6077a54f47ce3ad7a79d34281fb9ef3f1c9f5461fe8cece94ed13913a0427",
                "scene_b_pool_order": "c17d660a87df2dc5a6daf5e168c4ebd9fb6b24691c8908c2c1f137123411cd24",
                "lit_sheet_excluded": "80416bf71b8b84e8a0bcfcc691f342783710c7feb44caa9dafcebe8311d8e8ba"}
# The tangent of half the field of view in that render, from the libm of macOS.  glibc returns the next double, and all four digests change.
BASE_TAN = {math.pi / 6.0: float.fromhex("0x1.279a74590331bp-1")}


def media_dump(soft=0.0, depths=(5.0, 6.0, 7.0), size=0.7, frame=119, step=120):
    """12 particles for a camera at the origin looking down -z (640 x 360): columns at -240, -80, 80, 240 px, rows at -100, 0, 100 px, view depths
    cycling through `depths`, emitter k % 3 (0 and 1 alpha, 2 additive), every emitter with softDistance `soft`; the order file is the rule order."""
    colours = ((0.9, 0.5, 0.2, 0.6), (0.2, 0.6, 0.9, 0.7), (0.3, 0.4, 0.5, 0.5))
    emitters = [{"color_start": c, "color_end": c, "size_start": 1.0, "size_end": 1.0, "flags": 1 if i == 2 else 0, "soft": soft}
                for i, c in enumerate(colours)]
    particles = []
    for k in range(12):
        column, row = k % 4, k // 4
        depth = depths[(k + row) % len(depths)]
        px, py = (-240.0, -80.0, 80.0, 240.0)[column], (-100.0, 0.0, 100.0)[row]
        particles.append({"position": (px * depth / SCALE, -py * depth / SCALE, -depth), "age": 0.0, "lifetime": 10.0, "size": size,
                          "slot": k % 3})
    unordered = ref.make_dump(particles, emitters, LINEAR_PARAMS, order=list(range(12)), frame=frame, step=step)
    return dict(unordered, order=ref.rule_order(unordered))


def view_row_of(cam):
    """The sort params' view row (f, -f . position) of a camera dictionary."""
    f = np.asarray(cam["direction"], dtype=np.float64)
    f = f / np.linalg.norm(f)
    return (float(f[0]), float(f[1]), float(f[2]), -float(f @ np.asarray(cam["position"], dtype=np.float64)))


def soft_dump(soft=0.5, heights=(0.05, 0.2, 0.35, 0.5), frame=120, step=120, size=0.8):
    """12 particles above the floor y = 0 seen from SOFT_CAMERA: x in -3 / -1 / 1 / 3, z in -2 / 0 / 2, the heights cycling, radius `size` m,
    emitter k % 3 (0 and 1 alpha, 2 additive), softDistance `soft`; the sort params carry the camera's view row."""
    colours = ((0.9, 0.5, 0.2, 0.6), (0.2, 0.6, 0.9, 0.7), (0.3, 0.4, 0.5, 0.5))
    emitters = [{"color_start": c, "color_end": c, "size_start": 1.0, "size_end": 1.0, "flags": 1 if i == 2 else 0, "soft": soft}
                for i, c in enumerate(colours)]
    particles = []
    for k in range(12):
        column, row = k % 4, k // 4
        particles.append({"position": ((-3.0, -1.0, 1.0, 3.0)[column], heights[(k + row) % len(heights)], (-2.0, 0.0, 2.0)[row]), "age": 0.0,
                          "lifetime": 10.0, "size": size, "slot": k % 3})
    params = {"view_row": view_row_of(SOFT_CAMERA), "near": 0.05, "sort": True}
    unordered = ref.make_dump(particles, emitters, params, order=list(range(12)), frame=frame, step=step)
    return dict(unordered, order=ref.rule_order(unordered))


def media_export(sigma=0.01, source=(0.06, 0.08, 0.1), grid=(8, 6, 6), near=0.1, far=64.0, frame=119):
    """An in-memory fog export (the dict form of `read_fog_export`) of a homogeneous medium seen from the origin looking down -z: `sigma` is a
    scalar or one value per grid column, the source is constant; the integrated records are the closed form at the end of each slice
    (T = exp(-sigma (d - near) / cos), L = source (1 - T) / sigma), the exact result of the prefix's piecewise integration."""
    gx, gy, gz = grid
    params = f16_reference.fog_camera_params(WIDTH, HEIGHT, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    params.update({"schema": "phos.f16-fog-export.v1", "integratedStride": 16, "cellStride": 48, "gridX": gx, "gridY": gy, "gridZ": gz,
                   "nearDistance": near, "farDistance": far, "frame": frame})
    cosine = f16_reference.fog_view_cos(params, f16_reference.fog_pixel_rays(params, gx, gy))
    per_column = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (gx,))[None, :]
    integrated = np.zeros((gz, gy, gx, 4))
    for k in range(gz):
        depth = near * (far / near) ** ((k + 1) / gz)
        transmittance = np.exp(-per_column * (depth - near) / cosine)
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = np.where(per_column > 0.0, (1.0 - transmittance) / np.where(per_column > 0.0, per_column, 1.0), (depth - near) / cosine)
        for channel in range(3):
            integrated[k, :, :, channel] = source[channel] * factor
        integrated[k, :, :, 3] = transmittance
    cells = np.zeros((gz, gy, gx, 3))
    cells[...] = source
    return {"params": params, "integrated": integrated, "source": cells, "extinction": np.broadcast_to(per_column, (gz, gy, gx)).copy()}


def write_export_files(folder, export):
    """`--export-fog DIR` files of an in-memory export (src/renderer/fog_export_files.h: params.json, integrated.bin, cells.bin)."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "params.json").write_text(json.dumps(export["params"]))
    (folder / "integrated.bin").write_bytes(export["integrated"].astype("<f4").tobytes())
    gz, gy, gx = export["extinction"].shape
    cells = np.zeros((gz, gy, gx, 12))
    cells[..., 0:3] = export["source"]
    cells[..., 3] = export["extinction"]
    (folder / "cells.bin").write_bytes(cells.astype("<f4").tobytes())


def digest(result):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(result.image).tobytes())
    for mask in (result.count, result.covered, result.rim, result.tie, result.roi):
        h.update(np.ascontiguousarray(mask).tobytes())
    h.update(json.dumps(result.summary, sort_keys=True).encode())
    return h.hexdigest()


class FogTint(unittest.TestCase):
    COLOUR, INSCATTER = (0.5, 0.25, 1.0), (0.125, 0.0625, 0.25)

    def test_the_two_rows(self):
        self.assertEqual(ref.fog_tint(self.COLOUR, False, self.INSCATTER, 0.5).tolist(), [0.375, 0.1875, 0.75])   # alpha: C T + L
        self.assertEqual(ref.fog_tint(self.COLOUR, True, self.INSCATTER, 0.5).tolist(), [0.25, 0.125, 0.5])   # additive: C T, no in-scatter

    def test_per_particle_rows(self):
        out = ref.fog_tint(np.array([self.COLOUR, self.COLOUR]), np.array([False, True]), np.array([self.INSCATTER, self.INSCATTER]),
                           np.array([0.5, 0.5]))
        self.assertEqual(out.tolist(), [[0.375, 0.1875, 0.75], [0.25, 0.125, 0.5]])

    def test_no_extinction_and_no_source_leave_the_colour(self):
        for additive in (False, True):
            self.assertEqual(ref.fog_tint(self.COLOUR, additive, (0.0, 0.0, 0.0), 1.0).tolist(), list(self.COLOUR))


class FogPixel(unittest.TestCase):
    def test_typed_values_away_from_the_boundaries(self):
        self.assertEqual(ref.fog_pixel(0.3001, 1.0, 1, 1280), 832)   # floor((0.3001 + 1) / 2 x 1280) = floor(832.064)
        self.assertEqual(ref.fog_pixel(0.3001, 1.0, -1, 720), 251)   # floor((-0.3001 + 1) / 2 x 720) = floor(251.964): the y axis flips
        self.assertEqual(ref.fog_pixel(0.6002, 2.0, 1, 1280), 832)   # c / w
        self.assertEqual(ref.fog_pixel(-0.3001, 1.0, 1, 1280), 447)   # floor(0.34995 x 1280) = floor(447.936)

    def test_the_clamps_and_a_non_finite_value(self):
        self.assertEqual(ref.fog_pixel(3.0, 1.0, 1, 1280), 1279)
        self.assertEqual(ref.fog_pixel(-3.0, 1.0, 1, 1280), 0)
        self.assertEqual(ref.fog_pixel(3.0, 1.0, -1, 720), 0)
        self.assertEqual(ref.fog_pixel(-3.0, 1.0, -1, 720), 719)
        self.assertEqual(ref.fog_pixel(float("nan"), 1.0, 1, 1280), 0)

    def test_arrays_and_a_refused_size(self):
        self.assertEqual(ref.fog_pixel(np.array([0.3001, -3.0, 3.0]), np.array([1.0, 1.0, 1.0]), 1, 1280).tolist(), [832, 0, 1279])
        with self.assertRaises(ref.ReferenceRefused):
            ref.fog_pixel(0.0, 1.0, 1, 0)


class ParticleFog(unittest.TestCase):
    CAMERA = camera(WIDTH, HEIGHT)

    def one(self, position=(0.0, 0.0, -6.0)):
        return ref.make_dump([particle(position, size=0.7)], [emitter(WHITE, 0.6)], LINEAR_PARAMS, order=[0])

    def test_zero_extinction_and_zero_source_give_l_zero_t_one_and_the_unfogged_image(self):
        dump, background = media_dump(), np.full((HEIGHT, WIDTH, 3), 0.25)
        export = media_export(sigma=0.0, source=(0.0, 0.0, 0.0))
        L, T = ref.particle_fog(dump, self.CAMERA, export)
        self.assertEqual((L.shape, T.shape), ((12, 3), (12,)))
        self.assertTrue(np.array_equal(L, np.zeros((12, 3))))
        np.testing.assert_allclose(T, 1.0, rtol=0, atol=1e-12)
        plain = ref.render(dump, self.CAMERA, background)
        fogged = ref.render(dump, self.CAMERA, background, fog=(L, T))
        np.testing.assert_allclose(fogged.image, plain.image, rtol=0, atol=1e-12)
        self.assertEqual(fogged.summary["roi_pixels"], plain.summary["roi_pixels"])

    def test_the_closed_form_at_the_centre_pixel_and_the_opaque_depth_control(self):
        L, T = ref.particle_fog(self.one(), self.CAMERA, media_export())
        self.assertAlmostEqual(float(T[0]), 0.942, delta=1e-3)   # ticket 35b: T(0, 6 m) = 0.942 for sigma = 0.01 /m
        for channel, source in enumerate((0.06, 0.08, 0.1)):
            self.assertAlmostEqual(float(L[0, channel]), source * (1.0 - math.exp(-0.01 * 6.0)) / 0.01, delta=0.005)   # L = s (1 - T) / sigma
        with mock.patch.object(ref, "FOG_BACKDROP_Z", -36.0):   # a backdrop 36 m in front of the camera at the origin
            _, T_control = ref.particle_fog(self.one(), self.CAMERA, media_export(), control="fog-at-opaque")
        self.assertAlmostEqual(float(T_control[0]), 0.698, delta=5e-3)   # ticket 35b: T(0, 36 m) = 0.698

    def test_the_backdrop_constant_is_the_fixtures(self):
        self.assertEqual(ref.FOG_BACKDROP_Z, -30.0)   # src/testbench/particle_validation.cpp:563-565 (particles-fog's backdrop at z = -30)

    def test_fog_at_opaque_with_the_backdrop_at_the_particle_depth_equals_the_plain_evaluation(self):
        dump = ref.make_dump([particle((x, y, -6.0), size=0.7) for x, y in ((0.0, 0.0), (1.5, -0.5), (-2.0, 1.0))], [emitter(WHITE, 0.6)],
                             LINEAR_PARAMS, order=[0, 1, 2])
        export = media_export()
        plain = ref.particle_fog(dump, self.CAMERA, export)
        with mock.patch.object(ref, "FOG_BACKDROP_Z", -6.0):
            control = ref.particle_fog(dump, self.CAMERA, export, control="fog-at-opaque")
        self.assertTrue(np.array_equal(control[0], plain[0]))
        self.assertTrue(np.array_equal(control[1], plain[1]))
        far = ref.particle_fog(dump, self.CAMERA, export, control="fog-at-opaque")   # control: the real backdrop at z = -30 changes the pair
        self.assertFalse(np.array_equal(far[1], plain[1]))
        self.assertTrue(np.all(far[1] < plain[1]))

    def test_the_pixel_offset_moves_the_looked_up_column_and_is_clamped(self):
        # extinction 0 in the left four grid columns and 0.05 /m in the right four: a particle at pixel column 80 sees T = 1; moved by 480 pixels
        # it sees the dense half
        export = media_export(sigma=np.array([0.0] * 4 + [0.05] * 4))
        dump = ref.make_dump([particle((-240.0 * 6.0 / SCALE, 0.0, -6.0), size=0.7)], [emitter(WHITE, 0.6)], LINEAR_PARAMS, order=[0])
        _, T = ref.particle_fog(dump, self.CAMERA, export)
        np.testing.assert_allclose(T, 1.0, rtol=0, atol=1e-12)
        _, shifted = ref.particle_fog(dump, self.CAMERA, export, pixel_offset=(480, 0))
        self.assertLess(float(shifted[0]), 0.9)
        L, clamped = ref.particle_fog(dump, self.CAMERA, export, pixel_offset=(100000, -100000))
        self.assertTrue(np.isfinite(L).all() and np.isfinite(clamped).all())

    def test_the_one_pixel_tolerance(self):
        # RB14: the GPU's fast-math divisions may move a fog pixel by one; a homogeneous medium (sigma 0.01 /m, constant source) passes PAR-6
        dump, background = media_dump(), np.full((HEIGHT, WIDTH, 3), 0.25)
        export = media_export()
        exact = ref.render(dump, self.CAMERA, background, fog=ref.particle_fog(dump, self.CAMERA, export))
        moved = ref.render(dump, self.CAMERA, background, fog=ref.particle_fog(dump, self.CAMERA, export, pixel_offset=(1, 1)))
        judged = ref.par6_judge(moved.image, exact)
        self.assertTrue(judged["met"], judged)
        self.assertFalse(judged["void"])
        self.assertLessEqual(judged["p99"], 0.01)
        # control: the judge is sensitive to a real error of the medium (a doubled extinction misses the bound)
        doubled = ref.render(dump, self.CAMERA, background, fog=ref.particle_fog(dump, self.CAMERA, media_export(sigma=0.02)))
        self.assertFalse(ref.par6_judge(doubled.image, exact)["met"])

    def test_an_unknown_control_is_refused(self):
        with self.assertRaises(ref.ReferenceRefused):
            ref.particle_fog(self.one(), self.CAMERA, media_export(), control="soft-off")

    def test_an_empty_pool_gives_empty_arrays(self):
        dump = ref.make_dump([], [emitter(WHITE, 0.6)], LINEAR_PARAMS, order=[])
        L, T = ref.particle_fog(dump, self.CAMERA, media_export())
        self.assertEqual((L.shape, T.shape), ((0, 3), (0,)))


class FloorDepth(unittest.TestCase):
    def test_a_camera_looking_straight_down_sees_the_height_everywhere(self):
        cam = {"position": [0.0, 5.0, 0.0], "direction": [0.0, -1.0, 0.0], "up": [0.0, 0.0, -1.0], "fov_y_radians": math.pi / 3.0, "near": 0.05,
               "width": 128, "height": 72, "jitter_pixels": [0.0, 0.0]}
        depth = ref.floor_depth(cam)
        self.assertEqual(depth.shape, (72, 128))
        np.testing.assert_allclose(depth, 5.0, rtol=0, atol=1e-12)   # the plane is perpendicular to the view axis
        np.testing.assert_allclose(ref.floor_depth(cam, height=2.0), 3.0, rtol=0, atol=1e-12)

    def test_a_camera_looking_up_meets_the_plane_nowhere(self):
        cam = {"position": [0.0, 5.0, 0.0], "direction": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0], "fov_y_radians": math.pi / 3.0, "near": 0.05,
               "width": 16, "height": 9, "jitter_pixels": [0.0, 0.0]}
        self.assertTrue(np.isinf(ref.floor_depth(cam)).all())
        self.assertTrue((ref.floor_depth(cam) > 0.0).all())

    def test_the_soft_fixtures_camera_varies_with_the_row_only(self):
        cam = dict(SOFT_CAMERA, width=127, height=73)   # odd sizes: the middle row's rays pass through the image centre
        depth = ref.floor_depth(cam)
        self.assertTrue(np.array_equal(depth, np.tile(depth[:, :1], (1, 127))))
        self.assertAlmostEqual(float(depth[36, 63]), 6.324555320336759, delta=1e-12)   # sqrt(6^2 + 2^2): the distance along the view axis to y = 0
        self.assertGreater(float(depth[0, 63]), float(depth[72, 63]))   # looking down the far rows hit the floor farther away

    def test_the_jitter_shifts_the_map_by_the_pixels(self):
        plain = ref.floor_depth(dict(SOFT_CAMERA, width=128, height=72))
        down = ref.floor_depth(dict(SOFT_CAMERA, width=128, height=72, jitter_pixels=[0.0, 1.0]))   # the raster adds the jitter to the centres
        np.testing.assert_allclose(down[1:, :], plain[:-1, :], rtol=1e-12, atol=0)
        up = ref.floor_depth(dict(SOFT_CAMERA, width=128, height=72, jitter_pixels=[0.0, -1.0]))
        relative = np.abs(up[1:, :] - plain[:-1, :]) / plain[:-1, :]   # canary: the opposite shift misses by far more than 1e-3
        self.assertGreater(float(relative.max()), 1e-3)


class SoftFactor(unittest.TestCase):
    NEAR = 0.05

    def test_zero_at_the_floor_one_at_the_soft_distance_above_and_linear_between(self):
        near = self.NEAR
        self.assertAlmostEqual(ref.soft_factor(near / 6.0, near, 1.0 / 6.0, 0.5), 0.0, delta=1e-9)    # a particle at the floor plane
        self.assertAlmostEqual(ref.soft_factor(near / 6.0, near, 1.0 / 5.5, 0.5), 1.0, delta=1e-9)    # softDistance above it
        self.assertAlmostEqual(ref.soft_factor(near / 6.0, near, 1.0 / 5.75, 0.5), 0.5, delta=1e-9)
        self.assertAlmostEqual(ref.soft_factor(near / 6.0, near, 1.0 / 6.5, 0.5), 0.0, delta=1e-9)    # below the floor: clamped
        self.assertAlmostEqual(ref.soft_factor(near / 6.0, near, 1.0 / 4.0, 0.5), 1.0, delta=1e-9)    # far above: clamped

    def test_no_surface_and_no_soft_distance_give_one(self):
        near = self.NEAR
        self.assertEqual(ref.soft_factor(0.0, near, 1.0 / 6.0, 0.5), 1.0)   # z == 0: no surface, no fade
        self.assertEqual(ref.soft_factor(-1.0, near, 1.0 / 6.0, 0.5), 1.0)
        self.assertEqual(ref.soft_factor(near / 6.0, near, 1.0 / 6.0, 0.0), 1.0)   # softDistance 0: no fade
        self.assertEqual(ref.soft_factor(float("nan"), near, 1.0 / 6.0, 0.5), 1.0)

    def test_arrays_broadcast(self):
        near = self.NEAR
        z = np.array([near / 6.0, near / 6.0, 0.0])
        out = ref.soft_factor(z, near, np.array([1.0 / 5.75, 1.0 / 5.5, 1.0 / 6.0]), 0.5)
        np.testing.assert_allclose(out, [0.5, 1.0, 1.0], rtol=0, atol=1e-9)


class RenderFog(unittest.TestCase):
    CAMERA = camera(101, 101)
    INSCATTER, TRANSMITTANCE = np.array([[0.125, 0.0625, 0.25]]), np.array([0.5])

    def one(self, additive):
        """One particle of colour (0.5, 0.25, 1) and opacity 0.8 at (0, 0, -5): the camera centre is pixel (50, 50)'s centre, w = 1."""
        dump = ref.make_dump([particle((0.0, 0.0, -5.0), size=1.0)], [emitter((0.5, 0.25, 1.0), 0.8, 1 if additive else 0)], LINEAR_PARAMS,
                             order=[0])
        return dump, np.full((101, 101, 3), 0.25)

    def test_an_alpha_row_is_c_t_plus_l(self):
        dump, background = self.one(False)
        result = ref.render(dump, self.CAMERA, background, fog=(self.INSCATTER, self.TRANSMITTANCE))
        np.testing.assert_allclose(result.image[50, 50], [0.35, 0.2, 0.65], rtol=0, atol=1e-6)   # 0.8 (0.375, 0.1875, 0.75) + 0.2 x 0.25
        self.assertIs(result.summary["fog"], True)
        self.assertNotIn("soft", result.summary)

    def test_an_additive_row_has_no_in_scatter_term_unless_the_control_adds_it(self):
        dump, background = self.one(True)
        plain = ref.render(dump, self.CAMERA, background, fog=(self.INSCATTER, self.TRANSMITTANCE))
        np.testing.assert_allclose(plain.image[50, 50], [0.45, 0.35, 0.65], rtol=0, atol=1e-6)   # 0.8 (0.25, 0.125, 0.5) + 0.25
        added = ref.render(dump, self.CAMERA, background, fog=(self.INSCATTER, self.TRANSMITTANCE), additive_inscatter=True)
        np.testing.assert_allclose(added.image[50, 50], [0.55, 0.4, 0.85], rtol=0, atol=1e-6)   # 0.8 (0.375, 0.1875, 0.75) + 0.25: C T + L
        self.assertFalse(np.array_equal(plain.image, added.image))

    def test_the_alpha_row_ignores_the_additive_flag_of_the_control(self):
        dump, background = self.one(False)
        a = ref.render(dump, self.CAMERA, background, fog=(self.INSCATTER, self.TRANSMITTANCE))
        b = ref.render(dump, self.CAMERA, background, fog=(self.INSCATTER, self.TRANSMITTANCE), additive_inscatter=True)
        self.assertTrue(np.array_equal(a.image, b.image))

    def test_the_shapes_are_checked(self):
        dump, background = self.one(False)
        for fog in ((np.zeros((2, 3)), np.ones(2)), (np.zeros((1, 3)), np.ones(2)), (np.zeros((1, 4)), np.ones(1))):
            with self.subTest(shape=fog[0].shape):
                with self.assertRaises(ref.ReferenceRefused):
                    ref.render(dump, self.CAMERA, background, fog=fog)

    def test_fog_does_not_change_the_masks(self):
        dump, background = media_dump(), np.full((HEIGHT, WIDTH, 3), 0.25)
        cam = camera(WIDTH, HEIGHT)
        plain = ref.render(dump, cam, background)
        fogged = ref.render(dump, cam, background, fog=ref.particle_fog(dump, cam, media_export()))
        for name in ("count", "covered", "rim", "tie", "roi"):
            self.assertTrue(np.array_equal(getattr(plain, name), getattr(fogged, name)), name)


class RenderSoft(unittest.TestCase):
    CAMERA = camera(101, 101)

    def one(self, soft):
        return ref.make_dump([particle((0.0, 0.0, -5.0), size=1.0)], [emitter(WHITE, 0.8, soft=soft)], LINEAR_PARAMS, order=[0])

    def test_a_soft_emitter_is_refused_without_soft_and_accepted_with_it(self):
        dump, background = self.one(0.5), np.full((101, 101, 3), 0.25)
        with self.assertRaises(ref.ReferenceRefused):
            ref.look(dump)
        with self.assertRaises(ref.ReferenceRefused):
            ref.screen(dump, self.CAMERA)
        with self.assertRaises(ref.ReferenceRefused):
            ref.render(dump, self.CAMERA, background)
        self.assertAlmostEqual(float(ref.look(dump, soft=True)["tint"][0, 3]), 0.8, delta=1e-6)
        self.assertEqual(ref.screen(dump, self.CAMERA, soft=True)["drawn"].tolist(), [True])
        ref.render(dump, self.CAMERA, background, soft=np.full((101, 101), np.inf))

    def test_the_fade_scales_the_opacity_by_the_factor(self):
        dump, background = self.one(0.5), np.full((101, 101, 3), 0.25)
        half = ref.render(dump, self.CAMERA, background, soft=np.full((101, 101), 5.25))   # a surface 0.25 m behind, softDistance 0.5: 0.5
        np.testing.assert_allclose(half.image[50, 50], [0.55] * 3, rtol=0, atol=1e-6)   # a = 0.8 x 0.5 = 0.4; 0.4 + 0.6 x 0.25
        off = ref.render(dump, self.CAMERA, background, soft=np.full((101, 101), np.inf))   # the soft-off control: factor 1 everywhere
        np.testing.assert_allclose(off.image[50, 50], [0.85] * 3, rtol=0, atol=1e-6)   # 0.8 + 0.2 x 0.25
        at_floor = ref.render(dump, self.CAMERA, background, soft=np.full((101, 101), 5.0))
        np.testing.assert_allclose(at_floor.image[50, 50], [0.25] * 3, rtol=0, atol=1e-6)   # the particle at the floor plane is invisible
        above = ref.render(dump, self.CAMERA, background, soft=np.full((101, 101), 5.5))
        np.testing.assert_allclose(above.image[50, 50], [0.85] * 3, rtol=0, atol=1e-6)   # softDistance above the floor: full opacity
        self.assertIs(half.summary["soft"], True)
        self.assertNotIn("fog", half.summary)

    def test_an_emitter_without_a_soft_distance_keeps_its_opacity(self):
        dump, background = self.one(0.0), np.full((101, 101, 3), 0.25)
        result = ref.render(dump, self.CAMERA, background, soft=np.full((101, 101), 5.0))   # a floor at the particle's depth does not fade it
        np.testing.assert_allclose(result.image[50, 50], [0.85] * 3, rtol=0, atol=1e-6)

    def test_the_soft_depth_has_the_image_shape(self):
        with self.assertRaises(ref.ReferenceRefused):
            ref.render(self.one(0.5), self.CAMERA, np.full((101, 101, 3), 0.25), soft=np.zeros((100, 101)))

    def test_soft_and_fog_compose(self):
        dump, background = self.one(0.5), np.full((101, 101, 3), 0.25)
        result = ref.render(dump, self.CAMERA, background, soft=np.full((101, 101), 5.25), fog=(np.zeros((1, 3)), np.ones(1)))
        np.testing.assert_allclose(result.image[50, 50], [0.55] * 3, rtol=0, atol=1e-6)   # T = 1, L = 0 leaves the faded colour
        self.assertIs(result.summary["fog"], True)
        self.assertIs(result.summary["soft"], True)


class MediaJudges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.camera = camera(WIDTH, HEIGHT)
        cls.dump, cls.export = media_dump(), media_export()
        cls.background = np.full((HEIGHT, WIDTH, 3), 0.25)
        cls.fog = ref.render(cls.dump, cls.camera, cls.background, fog=ref.particle_fog(cls.dump, cls.camera, cls.export))
        cls.soft_dump = soft_dump()
        cls.soft = ref.render(cls.soft_dump, SOFT_CAMERA, cls.background, soft=ref.floor_depth(SOFT_CAMERA))

    def test_a_capture_equal_to_the_reference_passes_both_gates(self):
        for name, judge, result, threshold in (("PAR-6", ref.par6_judge, self.fog, 0.01), ("PAR-7", ref.par7_judge, self.soft, 0.01)):
            with self.subTest(name):
                judged = judge(result.image, result)
                self.assertTrue(judged["met"], judged)
                self.assertEqual(judged["p99"], 0.0)
                self.assertFalse(judged["void"])
                self.assertEqual(judged["threshold"], threshold)
                self.assertGreaterEqual(judged["kept_fraction"], 0.9)   # the fixtures keep their region of interest (a void one redesigns the fixture)
                self.assertEqual(judged["roi_pixels"], int(result.roi.sum()))

    def test_a_scale_inside_the_bound_is_met_and_one_outside_is_not(self):
        for name, judge, result in (("PAR-6", ref.par6_judge, self.fog), ("PAR-7", ref.par7_judge, self.soft)):
            with self.subTest(name):
                self.assertTrue(judge(result.image * 1.005, result)["met"])
                outside = judge(result.image * 1.02, result)
                self.assertFalse(outside["met"])
                self.assertGreater(outside["p99"], 0.01)

    def test_the_control_references_exceed_the_bound(self):
        control = ref.render(self.dump, self.camera, self.background,
                             fog=ref.particle_fog(self.dump, self.camera, self.export, control="fog-at-opaque"))
        judged = ref.par6_judge(control.image, self.fog)   # the camera sits at the origin: the opaque depth is 30 m, the particles' 5-7 m
        self.assertFalse(judged["met"])
        self.assertGreater(judged["p99"], 0.01)
        soft_off = ref.render(self.soft_dump, SOFT_CAMERA, self.background, soft=np.full((HEIGHT, WIDTH), np.inf))
        judged = ref.par7_judge(soft_off.image, self.soft)
        self.assertFalse(judged["met"])
        self.assertGreater(judged["p99"], 0.01)

    def test_the_thresholds_come_from_the_file_each_from_its_own_gate(self):
        thresholds = copy.deepcopy(json.loads(ref.THRESHOLDS_PATH.read_text()))
        thresholds["gates"]["par6"]["p99"] = 0.03
        self.assertTrue(ref.par6_judge(self.fog.image * 1.02, self.fog, thresholds=thresholds)["met"])
        self.assertEqual(ref.par6_judge(self.fog.image * 1.02, self.fog, thresholds=thresholds)["threshold"], 0.03)
        self.assertFalse(ref.par7_judge(self.soft.image * 1.02, self.soft, thresholds=thresholds)["met"])   # par7 is still 0.01
        thresholds["gates"]["par7"]["p99"] = 0.03
        self.assertTrue(ref.par7_judge(self.soft.image * 1.02, self.soft, thresholds=thresholds)["met"])

    def test_the_region_of_interest_is_the_render_result_and_the_rim_band_is_the_crossed_pixels(self):
        band = self.fog.rim & self.fog.covered & ~self.fog.roi   # pixels a drawn rim circle crosses (33a R7), not |d - R| <= 1
        self.assertTrue(band.any())
        engine = self.fog.image.copy()
        engine[band] += 0.5   # an error only in the band leaves the judgement untouched
        self.assertEqual(ref.par6_judge(engine, self.fog)["p99"], 0.0)
        engine = self.fog.image.copy()
        engine[self.fog.roi] *= 1.2   # control: the same error inside the region of interest is caught
        self.assertFalse(ref.par6_judge(engine, self.fog)["met"])

    def test_a_scene_without_a_region_of_interest_is_void_and_the_caller_may_decide(self):
        dump = media_dump(size=0.05)
        small = ref.render(dump, self.camera, self.background, fog=ref.particle_fog(dump, self.camera, self.export))
        self.assertLess(small.summary["kept_fraction"], 0.9)
        judged = ref.par6_judge(small.image, small)
        self.assertTrue(judged["void"])
        self.assertFalse(judged["met"])
        decided = ref.par6_judge(small.image, small, void=False)   # the caller's void rule (the additive acceptance judges a subset of the discs)
        self.assertFalse(decided["void"])
        self.assertTrue(decided["met"])

    def test_a_wrong_shape_is_refused(self):
        for judge, result in ((ref.par6_judge, self.fog), (ref.par7_judge, self.soft)):
            with self.assertRaises(ref.ReferenceRefused):
                judge(np.zeros((10, 10, 3)), result)

    def test_the_additive_subset_through_exclude_and_the_added_term(self):
        # the additive acceptance: judge the additive discs only (the alpha particles excluded), the capture is the plain reference
        additive = ref.look(self.dump)["additive"]
        self.assertEqual(int(additive.sum()), 4)
        L, T = ref.particle_fog(self.dump, self.camera, self.export)
        plain = ref.render(self.dump, self.camera, self.background, fog=(L, T), exclude=~additive)
        added = ref.render(self.dump, self.camera, self.background, fog=(L, T), exclude=~additive, additive_inscatter=True)
        self.assertGreater(plain.summary["roi_pixels"], 0)
        self.assertEqual(plain.summary["excluded_particles"], 8)
        self.assertTrue(ref.par6_judge(plain.image, plain, void=False)["met"])
        discrimination = ref.par6_judge(added.image, plain, void=False)   # the reference with the term added against the plain one
        self.assertFalse(discrimination["met"])
        self.assertGreater(discrimination["p99"], 0.01)


class Identity(unittest.TestCase):
    def test_the_renders_without_the_new_arguments_are_the_bases_bit_for_bit(self):
        two = sheet([(-2.5, 0.0, -5.0), (2.5, 0.0, -5.0)], size=2.2)
        renders = {"scene_a": lambda: ref.render(*scene_a()),
                   "scene_b": lambda: ref.render(*scene_b()),
                   "scene_b_pool_order": lambda: ref.render(*scene_b(), control="pool-order"),
                   "lit_sheet_excluded": lambda: ref.render(two, camera(301, 101), np.full((101, 301, 3), 0.5), light=np.full((2, 3), 0.5),
                                                            exclude=np.array([False, True]))}
        for name, make in renders.items():
            with self.subTest(name), mock.patch.object(math, "tan", BASE_TAN.__getitem__):
                self.assertEqual(digest(make()), BASE_DIGESTS[name])

    def test_explicit_none_arguments_are_the_default(self):
        dump, cam, background = scene_a()
        plain = ref.render(dump, cam, background)
        explicit = ref.render(dump, cam, background, fog=None, soft=None, additive_inscatter=False)
        self.assertEqual(digest(plain), digest(explicit))
        self.assertNotIn("fog", plain.summary)
        self.assertNotIn("soft", plain.summary)

    def test_the_new_keyword_defaults(self):
        import inspect
        defaults = {name: p.default for name, p in inspect.signature(ref.render).parameters.items()}
        self.assertEqual((defaults["fog"], defaults["soft"], defaults["additive_inscatter"]), (None, None, False))
        self.assertIs(inspect.signature(ref.look).parameters["soft"].default, False)
        self.assertIs(inspect.signature(ref.screen).parameters["soft"].default, False)


class MediaCommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-35b1-cli-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        cam, background = camera(WIDTH, HEIGHT), np.full((HEIGHT, WIDTH, 3), 0.25)
        dump, export = media_dump(), media_export()
        write_dump_files(self.tmp / "dump", dump, 119)
        write_snapshot(self.tmp / "snap", cam)
        write_export_files(self.tmp / "fog", export)
        ref.write_pfm(self.tmp / "bg.pfm", background)
        stored = f16_reference.read_fog_export(self.tmp / "fog")   # the subcommand reads the float32 files, so the expected image does too
        self.plain = ref.render(dump, cam, background, fog=ref.particle_fog(dump, cam, stored))
        ref.write_pfm(self.tmp / "engine.pfm", self.plain.image)
        soft = soft_dump()
        write_dump_files(self.tmp / "soft-dump", soft, 120)
        write_snapshot(self.tmp / "soft-snap", SOFT_CAMERA)
        self.soft_plain = ref.render(soft, SOFT_CAMERA, background, soft=ref.floor_depth(SOFT_CAMERA))
        ref.write_pfm(self.tmp / "soft-engine.pfm", self.soft_plain.image)

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ref.main(argv)
        return code, out.getvalue(), err.getvalue()

    def fog_arguments(self, out, *extra):
        return ["render", str(self.tmp / "dump"), "--frame", "119", "--snapshot", str(self.tmp / "snap"), "--background", str(self.tmp / "bg.pfm"),
                "--out", str(out), *extra]

    def soft_arguments(self, out, *extra):
        return ["render", str(self.tmp / "soft-dump"), "--frame", "120", "--snapshot", str(self.tmp / "soft-snap"), "--background",
                str(self.tmp / "bg.pfm"), "--out", str(out), *extra]

    def test_fog_renders_the_fogged_reference_and_judges_it_with_par6(self):
        out = self.tmp / "out-fog"
        code, text, _ = self.run_main(self.fog_arguments(out, "--fog", str(self.tmp / "fog"), "--engine", str(self.tmp / "engine.pfm")))
        self.assertEqual(code, 0)
        summary = json.loads(text)
        self.assertIs(summary["fog"], True)
        self.assertNotIn("soft", summary)
        self.assertTrue(summary["judge"]["met"], summary["judge"])
        self.assertEqual(summary["judge"]["threshold"], 0.01)
        self.assertTrue(np.array_equal(ref.read_pfm(out / "reference.pfm"), self.plain.image.astype(np.float32)))
        self.assertEqual(json.loads((out / "summary.json").read_text()), summary)

    def test_the_fog_at_opaque_control_exceeds_the_bound(self):
        out = self.tmp / "out-control"
        code, text, _ = self.run_main(self.fog_arguments(out, "--fog", str(self.tmp / "fog"), "--control", "fog-at-opaque", "--engine",
                                                         str(self.tmp / "engine.pfm")))
        self.assertEqual(code, 0)
        summary = json.loads(text)
        self.assertFalse(summary["judge"]["met"])
        self.assertGreater(summary["judge"]["p99"], 0.01)
        self.assertFalse(np.array_equal(ref.read_pfm(out / "reference.pfm"), self.plain.image.astype(np.float32)))

    def test_soft_renders_the_faded_reference_and_judges_it_with_par7(self):
        out = self.tmp / "out-soft"
        code, text, _ = self.run_main(self.soft_arguments(out, "--soft", "--engine", str(self.tmp / "soft-engine.pfm")))
        self.assertEqual(code, 0)
        summary = json.loads(text)
        self.assertIs(summary["soft"], True)
        self.assertNotIn("fog", summary)
        self.assertLess(summary["judge"]["p99"], 1e-6)   # the engine image is the reference stored as float32
        self.assertEqual(summary["judge"]["threshold"], 0.01)
        self.assertTrue(np.array_equal(ref.read_pfm(out / "reference.pfm"), self.soft_plain.image.astype(np.float32)))

    def test_the_soft_off_control_exceeds_the_bound(self):
        out = self.tmp / "out-soft-off"
        code, text, _ = self.run_main(self.soft_arguments(out, "--soft", "--control", "soft-off", "--engine", str(self.tmp / "soft-engine.pfm")))
        self.assertEqual(code, 0)
        summary = json.loads(text)
        self.assertGreater(summary["judge"]["p99"], 0.01)
        self.assertFalse(np.array_equal(ref.read_pfm(out / "reference.pfm"), self.soft_plain.image.astype(np.float32)))

    def test_a_control_without_its_input_is_refused(self):
        for extra in (("--control", "fog-at-opaque"), ("--control", "soft-off"), ("--soft", "--control", "fog-at-opaque"),
                      ("--fog", str(self.tmp / "fog"), "--control", "soft-off")):
            with self.subTest(extra):
                code, _, error = self.run_main(self.fog_arguments(self.tmp / "out-refused", *extra))
                self.assertEqual(code, 2)
                self.assertIn("f16_particles_reference: refused:", error)

    def test_a_missing_export_and_an_unknown_control_exit_two(self):
        code, _, error = self.run_main(self.fog_arguments(self.tmp / "o1", "--fog", str(self.tmp / "no-fog")))
        self.assertEqual(code, 2)
        self.assertIn("refused", error)
        code, _, _ = self.run_main(self.fog_arguments(self.tmp / "o2", "--control", "moon"))
        self.assertEqual(code, 2)

    def test_the_pool_order_control_still_reaches_render(self):
        out = self.tmp / "out-pool"
        code, text, _ = self.run_main(self.fog_arguments(out, "--control", "pool-order"))   # the unfogged, existing path
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(text)["control"], "pool-order")
        self.assertNotIn("fog", json.loads(text))


class MediaSelftest(unittest.TestCase):
    def test_the_selftest_gains_the_media_items(self):
        selftest = ref.selftest()
        for key in ("fog_zero_extinction", "soft_factor_at_floor", "soft_factor_above", "fog_at_opaque_independent", "fog_at_opaque_control"):
            self.assertIs(selftest[key], True, key)


# --- F16 closure attempt 7 (PAR-5 re-fixture): the fixtures' gate (b) ROI precondition ------------------------------------------------------
def fixture_pool(positions, size):
    """A lit-fixture pool: one emitter (slot 0, generation 1), static particles of one size."""
    pool = np.zeros(len(positions), dtype=ref.PARTICLE_DTYPE)
    pool["position"] = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    pool["age"], pool["lifetime"], pool["size"] = 1.0, 60.0, size
    pool["birth"] = np.arange(len(positions))
    pool["emitter"] = 0 | (1 << 16)
    return pool


class FixtureRoi(unittest.TestCase):
    def test_the_fixture_cameras_are_the_tickets_look_at(self):
        sun, gi = ref.fixture_camera("sun"), ref.fixture_camera("gi")
        # (0, 3.5, 5) -> (0, 1, 0): forward (0, -2.5, -5) / sqrt(31.25); the attempt-6 snapshot has (0, -0.44721362, -0.89442718).
        for got, want in zip(sun["direction"], (0.0, -0.4472135954999579, -0.8944271909999159)):
            self.assertAlmostEqual(got, want, delta=1e-12)
        for got, want in zip(sun["up"], (0.0, 0.8944271909999159, -0.4472135954999579)):
            self.assertAlmostEqual(got, want, delta=1e-12)
        self.assertEqual(gi["direction"], [0.0, 0.0, -1.0])
        self.assertEqual((sun["width"], sun["height"], sun["near"]), (1280, 720, 0.05))
        self.assertAlmostEqual(sun["fov_y_radians"], 1.04719758, delta=1e-7)   # the snapshot writes float32(pi / 3)

    def test_a_coplanar_furnace_sheet_is_void_by_its_depth_ties_and_a_depth_extent_clears_them(self):
        flat = fixture_pool([(-0.25, 1.8, 0.0), (0.0, 1.8, 0.0), (0.25, 1.8, 0.0)], 0.3)
        row = ref.fixture_roi(flat, "gi", "gi")
        self.assertEqual(row["slices"], 1)
        self.assertGreater(row["tie_pixels"], 0)
        self.assertTrue(row["void"])
        self.assertIn("void", row["problems"][0])
        deep = fixture_pool([(-0.25, 1.8, -0.1), (0.0, 1.8, 0.0), (0.25, 1.8, 0.1)], 0.3)
        row = ref.fixture_roi(deep, "gi", "gi")
        self.assertEqual((row["slices"], row["tie_pixels"]), (3, 0))
        self.assertFalse(row["void"])
        self.assertEqual(row["problems"], [])

    def test_a_sparse_sun_sheet_reads_both_visibilities_and_is_not_void(self):
        # (-0.7, 1, 0) and (-1.0, 1, 0.6) lie under the blocker's shadow (x in [-1.47, 0.07] on the sheet), (1.0, 1, 0) and (1.6, 1, -0.6)
        # in the sun; discs of 0.4 m about 1 m apart do not overlap on the screen.
        pool = fixture_pool([(-0.7, 1.0, 0.0), (-1.0, 1.0, 0.6), (1.0, 1.0, 0.0), (1.6, 1.0, -0.6)], 0.4)
        rt = ref.fixture_roi(pool, "sun", "rt")
        self.assertEqual((rt["judged_shadowed"], rt["judged_lit"], rt["excluded_particles"]), (2, 2, 0))
        self.assertFalse(rt["void"])
        self.assertEqual(rt["problems"], [])
        off = ref.fixture_roi(pool, "sun", "rt-off")
        self.assertEqual((off["judged_shadowed"], off["judged_lit"]), (0, 4))   # V = 1 without a ray: no visibility problem
        self.assertEqual(off["problems"], [])

    def test_a_sun_sheet_without_a_shadowed_particle_is_a_problem_with_a_ray(self):
        pool = fixture_pool([(1.0, 1.0, 0.0), (1.6, 1.0, -0.6)], 0.4)
        self.assertIn("V = 0 and V = 1", " ".join(ref.fixture_roi(pool, "sun", "rt")["problems"]))
        self.assertEqual(ref.fixture_roi(pool, "sun", "rt-off")["problems"], [])

    def test_an_edge_particle_leaves_the_roi(self):
        # (0.05, 1, 0) is within 0.05 m of the shadow edge (the brief 35a1 LightModel case): its pixels leave the ROI.
        pool = fixture_pool([(0.05, 1.0, 0.0), (1.6, 1.0, -0.6)], 0.4)
        row = ref.fixture_roi(pool, "sun", "rt")
        self.assertEqual(row["excluded_particles"], 1)
        self.assertGreater(row["excluded_pixels"], 0)
        self.assertTrue(row["void"])

    def test_unknown_variants_and_mixed_pools_are_refused(self):
        pool = fixture_pool([(1.0, 1.0, 0.0)], 0.4)
        with self.assertRaises(ref.ReferenceRefused):
            ref.fixture_roi(pool, "sun", "gi")
        with self.assertRaises(ref.ReferenceRefused):
            ref.fixture_roi(pool, "gi", "rt")
        mixed = fixture_pool([(1.0, 1.0, 0.0), (1.6, 1.0, -0.6)], 0.4)
        mixed["size"][1] = 0.3
        with self.assertRaises(ref.ReferenceRefused):
            ref.fixture_roi(mixed, "sun", "rt")
        with self.assertRaises(ref.ReferenceRefused):
            ref.fixture_dump(fixture_pool([], 0.4), ref.fixture_camera("sun"))

    def fake_cli(self, folder, sun, gi):
        """A /bin/sh particle_resim_cli: `--scenario S --steps N --dump D` copies the canned pool of S into D/pool-s<N>.bin."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "sun.bin").write_bytes(sun.tobytes())
        (folder / "gi.bin").write_bytes(gi.tobytes())
        script = folder / "particle_resim_cli"
        script.write_text("#!/bin/sh\n"
                          f'case "$2" in particles-lit-sun) src="{folder}/sun.bin";; particles-lit-gi) src="{folder}/gi.bin";; *) exit 2;; esac\n'
                          'mkdir -p "$6" && cp "$src" "$6/pool-s$4.bin"\n')
        script.chmod(0o755)
        return script

    def run_main(self, arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ref.main(arguments)
        return code, out.getvalue(), err.getvalue()

    def test_the_command_passes_good_fixtures_and_fails_a_void_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            sun = fixture_pool([(-0.7, 1.0, 0.0), (-1.0, 1.0, 0.6), (1.0, 1.0, 0.0), (1.6, 1.0, -0.6)], 0.4)
            good = self.fake_cli(tmp / "good", sun, fixture_pool([(-0.25, 1.8, -0.1), (0.0, 1.8, 0.0), (0.25, 1.8, 0.1)], 0.3))
            code, text, _ = self.run_main(["fixture-roi", "--cli", str(good), "--work", str(tmp / "w1")])
            self.assertEqual(code, 0, text)
            rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
            self.assertEqual([(r["scene"], r["variant"]) for r in rows], [("particles-lit-sun", "rt"), ("particles-lit-sun", "rt-off"),
                                                                       ("particles-lit-sun", "atmosphere"), ("particles-lit-gi", "gi")])
            self.assertEqual(text.splitlines()[-1], "FIXTURE-ROI PASS")
            bad = self.fake_cli(tmp / "bad", sun, fixture_pool([(-0.25, 1.8, 0.0), (0.0, 1.8, 0.0), (0.25, 1.8, 0.0)], 0.3))
            code, text, _ = self.run_main(["fixture-roi", "--cli", str(bad), "--work", str(tmp / "w2")])
            self.assertEqual(code, 1)
            self.assertTrue(text.splitlines()[-1].startswith("FIXTURE-ROI FAIL: particles-lit-gi gi: void: kept fraction"))


class FurnaceWalls(unittest.TestCase):
    """Ticket 35a's furnace pre-check wall readout (F16 closure attempt 7): the inner faces x = -1.75 / +1.75 seen from (0, 1.8, 3)."""

    def test_a_constant_field_reads_L_on_both_symmetric_walls(self):
        cam = ref.fixture_camera("gi")
        result = ref.furnace_walls(cam, np.full((720, 1280, 3), 0.5))
        self.assertEqual(result["L"], 0.5)
        left, right = result["walls"]
        self.assertEqual((left["face_x"], right["face_x"]), (-1.75, 1.75))
        self.assertGreater(left["pixels"], 1000)
        self.assertEqual(left["pixels"], right["pixels"])   # the camera sits on the corridor's mirror plane x = 0
        for wall in (left, right):
            self.assertAlmostEqual(wall["mean"], 0.5, delta=1e-12)
            self.assertAlmostEqual(wall["mean_over_L"], 1.0, delta=1e-12)

    def test_each_wall_reads_its_own_half_of_the_image(self):
        image = np.full((720, 1280, 3), 0.5)
        image[:, :640] = 1.0   # the left wall's inner face projects left of the centre column, the right one right of it
        left, right = ref.furnace_walls(ref.fixture_camera("gi"), image)["walls"]
        self.assertAlmostEqual(left["mean"], 1.0, delta=1e-12)
        self.assertAlmostEqual(right["mean"], 0.5, delta=1e-12)

    def test_a_wrong_image_shape_is_refused(self):
        with self.assertRaises(ref.ReferenceRefused):
            ref.furnace_walls(ref.fixture_camera("gi"), np.zeros((10, 10, 3)))


class LitRecords(unittest.TestCase):
    def test_the_per_particle_terms_follow_gate_a(self):
        model = {"light": np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]), "edge": np.array([False, True])}
        records = np.array([[0.5, 0.5, 0.5, 1.0], [0.55, 0.55, 0.55, 1.0]])
        rows = ref.par5_lit_records(records, model)
        self.assertEqual([r["index"] for r in rows], [0, 1])
        self.assertEqual(rows[0]["e"], 0.0)
        self.assertAlmostEqual(rows[1]["e"], 0.1, delta=1e-12)   # |0.55 - 0.5| / 0.5
        self.assertEqual((rows[0]["edge"], rows[1]["edge"]), (False, True))
        self.assertEqual(rows[1]["sunVisibility"], 1.0)
        self.assertEqual(rows[1]["light"], [0.55, 0.55, 0.55])


if __name__ == "__main__":
    unittest.main()
