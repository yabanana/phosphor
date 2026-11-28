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


if __name__ == "__main__":
    unittest.main()
