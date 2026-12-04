#!/usr/bin/env python3
"""Tests of tools/f16_raster_reference.py (ticket 25: raster-transport reference, pyramid twin, declared model, coverage term).

The tool's own `selftest` carries S1-S11 of the ticket (closed forms that share no code with the model steps they check); this file
runs it end to end (every S line must be present and PASS, the final line must be `selftest: PASS`), proves that a control makes it
fail (`--control coverage-ignored` must end with `S11 FAIL` and exit 1), tests the pyramid CLI, the refusals with distinct exit codes,
the scene without a raster-transport instance, the closed volume (never refused) and the agreement of the Mitsuba ray caster with the
analytic primitive caster on a generated snapshot.  Synthetic snapshots are generated in a temporary directory with the F15 fixture
writer (tools/f15_transmission_fixtures.py, imported, not edited); no file is created elsewhere.

  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_raster_reference.py
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import pathlib
import re
import struct
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import f15_transmission_fixtures as fx  # noqa: E402
import f16_reference as fref  # noqa: E402
from f12_reference import read_pfm, write_pfm  # noqa: E402
import f16_raster_reference as rr  # noqa: E402

LEVEL_LINE = re.compile(r"^level (\d+): max_rel=(\S+) above_2\^-10=(\d+)", re.M)
S_LINE = re.compile(r"^S(\d+) (PASS|FAIL)\b", re.M)
SELFTEST_BUDGET_SECONDS = 300


def run(argv):
    """Run the tool in process: (exit code, stdout, stderr); the output is captured and never echoed."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = rr.main(list(argv))
        except SystemExit as exit_:
            code = exit_.code if isinstance(exit_.code, int) else 2
    return code, out.getvalue(), err.getvalue()


def pattern_image(width, height):
    yy, xx = np.mgrid[0:height, 0:width]
    image = np.stack([0.4 + 0.3 * np.sin(xx / 9.0) * np.cos(yy / 7.0), 0.5 + 0.2 * np.cos(xx / 13.0 + yy / 17.0),
                      0.3 + 0.1 * np.sin(yy / 11.0) + 0.0 * xx], axis=-1)
    return image.astype(np.float32)


def box_chain(image):
    """A chain whose levels >= 1 come from the 2x2 box reduce (the PYR-1 control of the engine, built here by hand)."""
    levels = [np.asarray(image, dtype=np.float32).astype(np.float16)]
    count = int(max(image.shape[0], image.shape[1])).bit_length()
    for k in range(1, count):
        prev = levels[-1].astype(np.float32)
        h, w = max(image.shape[0] >> k, 1), max(image.shape[1] >> k, 1)
        ys, xs = np.arange(h) * 2, np.arange(w) * 2
        a = prev[np.clip(ys, 0, prev.shape[0] - 1)][:, np.clip(xs, 0, prev.shape[1] - 1)]
        b = prev[np.clip(ys, 0, prev.shape[0] - 1)][:, np.clip(xs + 1, 0, prev.shape[1] - 1)]
        c = prev[np.clip(ys + 1, 0, prev.shape[0] - 1)][:, np.clip(xs, 0, prev.shape[1] - 1)]
        d = prev[np.clip(ys + 1, 0, prev.shape[0] - 1)][:, np.clip(xs + 1, 0, prev.shape[1] - 1)]
        levels.append(((a + b + c + d) * np.float32(0.25)).astype(np.float16))
    return levels


class PyramidTwin(unittest.TestCase):
    def test_level_zero_truncates_like_the_gpu_texture_write(self):
        # battery attempt 4 (2026-12-04): the engine's RGBA16Float level 0 is the truncated conversion of the opaque capture
        values = np.array([[[0.37, 1.0, 0.0], [65520.0, -2.0, np.nan], [1.0 + 2.0 ** -11, 1.0 + 3 * 2.0 ** -12, 2.0 ** -25]]], np.float32)
        got = rr.source_level(values).view(np.uint16)
        expect = np.array([[[0x35EB, 0x3C00, 0x0000], [0x7BFF, 0x0000, 0x0000], [0x3C00, 0x3C00, 0x0000]]], np.uint16)
        self.assertTrue(np.array_equal(got, expect), got)
        # control: numpy's round-to-nearest-even differs exactly where it rounds up (0.37, 1 + 3 * 2^-12)
        nearest = np.where(np.isfinite(values), np.clip(values, 0.0, 65504.0), 0.0).astype(np.float16).view(np.uint16)
        self.assertEqual(int(np.count_nonzero(nearest != expect)), 2)

    def test_constant_impulse_mean_and_sizes(self):
        constant = np.full((36, 64, 3), 0.37, dtype=np.float32)
        levels = rr.build_pyramid(constant)
        self.assertEqual(len(levels), 7)
        self.assertEqual([lv.shape[:2] for lv in levels], [(36, 64), (18, 32), (9, 16), (4, 8), (2, 4), (1, 2), (1, 1)])
        kept = np.float16(0.3698)  # 0.37 truncated to half (RTE gives 0.37 = 0x35EC; the truncated value is 0x35EB)
        for lv in levels:
            self.assertTrue(np.all(lv == kept))
        impulse = np.zeros((36, 64, 3), dtype=np.float32)
        impulse[6, 10, :] = 1.0
        level1 = rr.build_pyramid(impulse)[1].astype(np.float64)
        expect = {(3, 5): 9 / 64, (3, 4): 3 / 64, (2, 5): 3 / 64, (2, 4): 1 / 64}
        for (y, x), value in expect.items():
            self.assertEqual(float(level1[y, x, 0]), value)
        level1[3, 5] = level1[3, 4] = level1[2, 5] = level1[2, 4] = 0
        self.assertEqual(float(np.abs(level1).max()), 0.0)
        image = pattern_image(64, 36)
        lv = rr.build_pyramid(image)
        for k in range(1, 6):
            if lv[k - 1].shape[0] % 2 == 0 and lv[k - 1].shape[1] % 2 == 0:
                self.assertAlmostEqual(float(lv[k].astype(np.float64).mean()), float(lv[k - 1].astype(np.float64).mean()), delta=1e-3)

    def test_level0_is_clamped_half_and_non_finite_zero(self):
        image = np.zeros((2, 2, 3), dtype=np.float32)
        image[0, 0] = (1e9, -3.0, np.nan)
        image[0, 1] = (np.inf, 0.1, 65504.0)
        level0 = rr.build_pyramid(image)[0]
        self.assertEqual(level0.dtype, np.float16)
        self.assertEqual(level0[0, 0].tolist(), [65504.0, 0.0, 0.0])
        self.assertEqual(level0[0, 1, 0], 0.0)
        self.assertEqual(float(level0[0, 1, 1]), float(np.float16(0.1)))

    def test_compare_distinguishes_box(self):
        image = pattern_image(64, 36)
        twin = rr.build_pyramid(image)
        for row in rr.compare_chain(twin):
            self.assertEqual((row[1], row[2]), (0.0, 0))
        rows = rr.compare_chain(box_chain(image))
        self.assertGreater(rows[1][2], 0, "the 2x2 box reduce must exceed 2^-10 on level 1")

    def test_cli_roundtrip_and_box_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            image = pattern_image(64, 36)
            write_pfm(tmp / "src.pfm", image)
            code, out, _ = run(["pyramid", str(tmp / "src.pfm"), "--out", str(tmp / "chain")])
            self.assertEqual(code, 0)
            code, out, _ = run(["pyramid", "--compare", str(tmp / "chain")])
            self.assertEqual(code, 0)
            rows = LEVEL_LINE.findall(out)
            self.assertEqual([int(r[0]) for r in rows], list(range(1, 7)))
            self.assertTrue(all(float(r[1]) == 0.0 and int(r[2]) == 0 for r in rows), rows)
            boxed = box_chain(image)
            for k in range(1, len(boxed)):
                write_pfm(tmp / "chain" / f"level{k}.pfm", boxed[k].astype(np.float32))
            code, out, _ = run(["pyramid", "--compare", str(tmp / "chain")])
            self.assertEqual(code, 0)
            rows = LEVEL_LINE.findall(out)
            self.assertGreater(int(rows[0][2]), 0)


class Formulas(unittest.TestCase):
    def test_lod_values(self):
        levels = rr.pyramid_level_count(1280, 720)
        self.assertEqual(levels, 11)
        for rough, ior, expect in ((0.04, 1.5, 0.0), (0.2, 1.5, 1.7203), (0.5, 1.5, 4.9459), (0.5, 1.33, 3.2643), (1.0, 1.5, 10.0)):
            self.assertAlmostEqual(float(rr.lod_for(rough, ior, 1280, levels)), expect, places=4)

    def test_beer_lambert_matches_the_doctest_values(self):
        def beer(c, d, x):
            return float(rr.beer_lambert(np.float32([[c]]), np.float32([d]), np.float32([x]))[0, 0])
        self.assertAlmostEqual(beer(0.5, 2.0, 2.0), 0.5, delta=1e-6)
        self.assertAlmostEqual(beer(0.5, 2.0, 4.0), 0.25, delta=1e-6)
        self.assertAlmostEqual(beer(0.5, 2.0, 1.0), math.sqrt(0.5), delta=1e-6)
        self.assertEqual(beer(1.0, 0.3, 10.0), 1.0)
        self.assertEqual(beer(0.5, math.inf, 10.0), 1.0)
        self.assertEqual(beer(0.5, 0.0, 10.0), 1.0)
        self.assertEqual(beer(0.5, 2.0, 0.0), 1.0)
        self.assertAlmostEqual(beer(0.0, 1.0, 1.0), 1e-6, delta=1e-9)

    def test_edge_weight(self):
        m = np.array([-0.01, 0.0, 0.025, 0.05, 0.2])
        np.testing.assert_allclose(rr.edge_weight(m, np.ones(5)), [0, 0, 0.5, 1, 1], atol=1e-12)
        np.testing.assert_array_equal(rr.edge_weight(np.array([0.5]), np.array([-1.0])), [0.0])


class SelfTest(unittest.TestCase):
    def test_selftest_passes_with_every_line(self):
        started = time.time()
        code, out, _ = run(["selftest"])
        elapsed = time.time() - started
        lines = out.splitlines()
        self.assertEqual(code, 0, out)
        self.assertEqual(lines[-1], "selftest: PASS")
        found = {int(n): verdict for n, verdict in S_LINE.findall(out)}
        self.assertEqual(sorted(found), list(range(1, 12)))
        self.assertTrue(all(v == "PASS" for v in found.values()), found)
        self.assertNotIn("FAIL", out)
        self.assertLess(elapsed, SELFTEST_BUDGET_SECONDS)

    def test_coverage_ignored_control_fails_s11(self):
        code, out, _ = run(["selftest", "--control", "coverage-ignored"])
        self.assertEqual(code, 1)
        self.assertRegex(out, r"(?m)^S11 FAIL")
        self.assertRegex(out.splitlines()[-1], r"^selftest: FAIL")

    def test_background_env_control_fails_selftest(self):
        code, out, _ = run(["selftest", "--control", "background-env"])
        self.assertEqual(code, 1)
        self.assertRegex(out.splitlines()[-1], r"^selftest: FAIL")

    def test_unknown_control_is_a_usage_error(self):
        code, _, _ = run(["selftest", "--control", "no-such-control"])
        self.assertEqual(code, 2)


# --- snapshots ---------------------------------------------------------------------------------------------------------

def vertex_colour_plane(path):
    """A plane PLY that carries COLOR_0-like properties (red green blue alpha)."""
    verts = [(-0.5, 0, -0.5, 0, 1, 0, 0, 0, 1, 1, 1, 1), (0.5, 0, -0.5, 0, 1, 0, 1, 0, 1, 1, 1, 1),
             (-0.5, 0, 0.5, 0, 1, 0, 0, 1, 1, 1, 1, 1), (0.5, 0, 0.5, 0, 1, 0, 1, 1, 1, 1, 1, 1)]
    faces = [(0, 2, 1), (1, 2, 3)]
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
                 "property float nx\nproperty float ny\nproperty float nz\nproperty float s\nproperty float t\n"
                 "property float red\nproperty float green\nproperty float blue\nproperty float alpha\n"
                 "element face 2\nproperty list uchar uint vertex_indices\nend_header\n").encode())
        for v in verts:
            f.write(struct.pack("<12f", *v[:8], *v[8:]))
        for tri in faces:
            f.write(struct.pack("<B3I", 3, *tri))


def pane_snapshot(folder, thin=True, shape="pane", **kw):
    if shape == "cube":
        glass = fx.glass(shape="cube", center=(0, 1, 0), scale=(0.9, 0.9, 0.5), thickness=0.0 if thin else 0.5, base=(0.9, 0.8, 0.7),
                         double_sided=thin, **kw)
    else:
        glass = fx.glass(shape="pane", center=(0, 1, 0), scale=(2.0, 1.0, 2.0), yaw=20.0, thickness=0.0 if thin else 0.4,
                         double_sided=True, base=(0.95, 0.85, 0.75), **kw)
    fx.write_snapshot(folder, [glass], [(0.0, 1.0, -3.0, 9.0, 6.0)], sky=0.5, width=320, height=180)
    write_pfm(pathlib.Path(folder) / "opaque.pfm", pattern_image(320, 180))
    return pathlib.Path(folder)


def edit_scene(folder, edit):
    path = pathlib.Path(folder) / "scene.json"
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


class Snapshots(unittest.TestCase):
    def render(self, folder, out, *extra):
        return run(["render", str(folder), "--out", str(out), "--specular-ms", "on", *extra])

    def test_pane_render_changes_only_the_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = pane_snapshot(tmp / "snap")
            code, out, err = self.render(folder, tmp / "out")
            self.assertEqual(code, 0, out + err)
            image = read_pfm(tmp / "out" / "render.pfm")
            opaque = read_pfm(folder / "opaque.pfm")
            mask = read_pfm(tmp / "out" / "mask.pfm")[..., 0] > 0.5
            self.assertGreater(int(mask.sum()), 1000)
            self.assertTrue(np.array_equal(image[~mask], opaque[~mask]))
            self.assertGreater(float(np.abs(image[mask] - opaque[mask]).max()), 1e-3)
            report = json.loads((tmp / "out" / "report.json").read_text())
            self.assertEqual(report["mask_pixels"], int(mask.sum()))

    def test_closed_volume_is_not_refused_and_thin_closed_box_is(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            volume = pane_snapshot(tmp / "volume", thin=False, shape="cube")
            code, out, err = self.render(volume, tmp / "volume-out")
            self.assertEqual(code, 0, out + err)
            report = json.loads((tmp / "volume-out" / "report.json").read_text())
            self.assertGreater(report["mask_pixels"], 500)
            self.assertEqual(report["dropped_pixels"], 0)
            thin = pane_snapshot(tmp / "thin", thin=True, shape="cube")
            code, _, _ = self.render(thin, tmp / "thin-out")
            self.assertEqual(code, rr.EXIT_MULTI_SURFACE)

    def test_scene_without_a_raster_transport_instance_returns_the_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = tmp / "snap"
            fx.write_snapshot(folder, [], [(0.0, 1.0, -3.0, 9.0, 6.0)], sky=0.5, width=320, height=180)
            write_pfm(folder / "opaque.pfm", pattern_image(320, 180))
            code, out, err = self.render(folder, tmp / "out")
            self.assertEqual(code, 0, out + err)
            self.assertTrue(np.array_equal(read_pfm(tmp / "out" / "render.pfm"), read_pfm(folder / "opaque.pfm")))

    def test_refusals_have_distinct_exit_codes(self):
        cases = {
            "textures": (rr.EXIT_TEXTURES, lambda d: d["materials"][0]["textures"].__setitem__(0, 0)),
            "lights": (rr.EXIT_LIGHTS, lambda d: d["lights"].append({"type": 0, "position": [0, 5, 0], "direction": [0, -1, 0],
                                                                      "color": [1, 1, 1], "intensity": 3.0, "range": 0,
                                                                      "inner": 0, "outer": 0})),
            "fog": (rr.EXIT_FOG, lambda d: d.__setitem__("fog", {"density": 0.1})),
            "metallic": (rr.EXIT_METALLIC, lambda d: d["materials"][0].__setitem__("metallic", 0.5)),
            "jitter": (rr.EXIT_JITTER, lambda d: d["camera"].__setitem__("jitter_pixels", [0.25, -0.25])),
        }
        codes = {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            for name, (expected, edit) in cases.items():
                folder = pane_snapshot(tmp / name)
                edit_scene(folder, edit)
                code, _, _ = self.render(folder, tmp / (name + "-out"))
                self.assertEqual(code, expected, name)
                codes[name] = code
            folder = pane_snapshot(tmp / "colours")
            vertex_colour_plane(folder / "mesh_2.ply")
            code, _, _ = self.render(folder, tmp / "colours-out")
            self.assertEqual(code, rr.EXIT_VERTEX_COLOURS)
            codes["colours"] = code
            codes["multi"] = rr.EXIT_MULTI_SURFACE
        self.assertEqual(len(set(codes.values())), len(codes), codes)
        self.assertNotIn(0, codes.values())
        self.assertNotIn(2, codes.values())

    def test_mitsuba_caster_agrees_with_the_analytic_caster(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pane_snapshot(pathlib.Path(tmp) / "snap")
            data = json.loads((folder / "scene.json").read_text())
            camera = rr.camera_from_snapshot(data)
            origin, directions = camera.pixel_rays()
            prims = [{"kind": "quad", "instance": k, "world": np.asarray(i["world"], dtype=np.float64).reshape(4, 4, order="F")}
                     for k, i in enumerate(data["instances"])]
            analytic = rr.AnalyticCaster(prims).hits(origin, directions, 3)
            mitsuba = rr.MitsubaCaster(folder, data, 4).hits(origin, directions, 3)
            both = (analytic.inst[:, 0] >= 0) & (mitsuba.inst[:, 0] >= 0)
            self.assertGreater(int(both.sum()), 10000)
            agree = analytic.inst[both, 0] == mitsuba.inst[both, 0]
            self.assertGreater(float(agree.mean()), 0.999)
            sel = np.flatnonzero(both)[agree]
            self.assertLess(float(np.abs(analytic.t[sel, 0] - mitsuba.t[sel, 0]).max()), 2e-3)
            dots = np.abs(np.sum(analytic.normal[sel, 0] * mitsuba.normal[sel, 0], axis=1))
            self.assertGreater(float(dots.min()), 0.999)


# --- brief 25c: PYR-1 numbers from the threshold file, texel counts, depth cross-check, volume orientation ---------------------

def threshold_copy(folder, name, edit):
    """A temporary copy of the real threshold file, edited by `edit`; returns its path."""
    data = json.loads((HERE / "f16_thresholds.json").read_text())
    edit(data)
    path = pathlib.Path(folder) / name
    path.write_text(json.dumps(data))
    return path


def constant_chain():
    """Seven levels of 36 x 64 where every texel is 0.5, with the top texel moved by 2^-6 on all three channels."""
    chain = rr.build_pyramid(np.full((36, 64, 3), 0.5, np.float32))
    assert len(chain) == 7 and all(np.all(level == np.float16(0.5)) for level in chain)
    chain[6][0, 0, :] = np.float16(0.515625)
    return chain


def write_chain(folder, chain):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for k, level in enumerate(chain):
        write_pfm(folder / f"level{k}.pfm", level.astype(np.float32))
    return folder


def patched(path):
    return mock.patch.object(rr, "THRESHOLDS_PATH", path, create=True)


def column_major(matrix):
    return np.asarray(matrix, dtype=np.float64).reshape(-1, order="F").tolist()


class Residues25c(unittest.TestCase):
    def test_pyr1_numbers_come_from_the_threshold_file(self):
        chain = constant_chain()
        rows = rr.compare_chain(chain)
        self.assertEqual([tuple(r) for r in rows[1:6]], [(k, 0.0, 0) for k in range(1, 6)])
        self.assertEqual(tuple(rows[6]), (6, 0.03125, 1))
        with tempfile.TemporaryDirectory() as tmp:
            path = threshold_copy(tmp, "relative-high.json", lambda d: d["gates"]["pyr1"].__setitem__("relative", 0.03125))
            with patched(path):
                self.assertEqual(tuple(rr.compare_chain(chain)[6]), (6, 0.03125, 0))
            path = threshold_copy(tmp, "relative-low.json", lambda d: d["gates"]["pyr1"].__setitem__("relative", 0.015625))
            with patched(path):
                self.assertEqual(rr.compare_chain(chain)[6][2], 1)
            path = threshold_copy(tmp, "floor-high.json", lambda d: d["gates"]["pyr1"].__setitem__("floor", 4.0))
            with patched(path):
                self.assertEqual(rr.compare_chain(chain)[6][1], 0.00390625)

    def test_compare_counts_texels(self):
        constant = np.full((36, 64, 3), 0.5, np.float32)
        twin = rr.build_pyramid(constant)
        twin[0][0, 0, :] = np.float16(0.515625)
        rows = rr.compare_chain(twin, source=constant)
        self.assertEqual(tuple(rows[0]), (0, 0.03125, 1))

    def test_missing_pyr1_gate_is_refused(self):
        chain = constant_chain()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            path = threshold_copy(tmp, "no-pyr1.json", lambda d: d["gates"].pop("pyr1"))
            folder = write_chain(tmp / "chain", chain)
            with patched(path):
                with self.assertRaises(rr.Refusal) as caught:
                    rr.compare_chain(chain)
                self.assertEqual(caught.exception.code, rr.EXIT_USAGE)
                self.assertIn("gates.pyr1", str(caught.exception))
                code, _, _ = run(["pyramid", "--compare", str(folder)])
                self.assertEqual(code, 2)

    def test_cli_label_follows_the_threshold(self):
        chain = constant_chain()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = write_chain(tmp / "chain", chain)
            path = threshold_copy(tmp, "relative-2-11.json", lambda d: d["gates"]["pyr1"].__setitem__("relative", 2.0 ** -11))
            with patched(path):
                code, out, _ = run(["pyramid", "--compare", str(folder)])
            self.assertEqual(code, 0)
            self.assertIn("level 6: max_rel=3.125000e-02 above_2^-11=1 texels=1", out.splitlines())
            path = threshold_copy(tmp, "relative-0009.json", lambda d: d["gates"]["pyr1"].__setitem__("relative", 0.0009))
            with patched(path):
                code, out, _ = run(["pyramid", "--compare", str(folder)])
            self.assertEqual(code, 0)
            self.assertIn("level 6: max_rel=3.125000e-02 above_0.0009=1 texels=1", out.splitlines())
            code, out, _ = run(["pyramid", "--compare", str(folder)])
            self.assertEqual(code, 0)
            self.assertIn("level 6: max_rel=3.125000e-02 above_2^-10=1 texels=1", out.splitlines())
            self.assertEqual([int(r[0]) for r in LEVEL_LINE.findall(out)], list(range(1, 7)))

    # --- depth cross-check (C2) ---

    def depth_snapshot(self, tmp):
        folder = pane_snapshot(tmp / "snap")
        data = json.loads((folder / "scene.json").read_text())
        cam = data["camera"]
        self.assertEqual(cam["position"], [0, 1, 5.5])
        self.assertEqual(cam["direction"], [0, 0, -1])
        self.assertEqual(cam["fov_y_radians"], math.radians(60))
        self.assertEqual(cam["near"], 0.1)
        self.assertEqual((cam["width"], cam["height"]), (320, 180))
        scale = 180 / (2 * math.tan(math.radians(30)))
        x = (np.arange(320) + 0.5 - 160) / scale
        y = (90 - (np.arange(180) + 0.5)) / scale
        columns, rows = np.abs(8.5 * x) <= 4.5, np.abs(8.5 * y) <= 3.0
        self.assertEqual((int(columns.sum()), int(rows.sum())), (166, 110))
        inside = rows[:, None] & columns[None, :]
        self.assertEqual(int(inside.sum()), 18260)
        return folder, inside

    def write_depth(self, path, inside, value):
        plane = np.where(inside, np.float32(value), np.float32(0.0)).astype(np.float32)
        write_pfm(path, np.repeat(plane[..., None], 3, axis=2))
        return path

    def depth_value(self, folder, out, depth):
        code, text, err = run(["render", str(folder), "--out", str(out), "--specular-ms", "on", "--depth", str(depth)])
        self.assertEqual(code, 0, text + err)
        report = json.loads((out / "report.json").read_text())
        return report["depth_cross_check_max_relative"]

    def test_depth_cross_check_matches_the_closed_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder, inside = self.depth_snapshot(tmp)
            depth = self.write_depth(tmp / "depth.pfm", inside, np.float32(0.1 / 8.5))
            value = self.depth_value(folder, tmp / "out", depth)
            self.assertIsInstance(value, float)
            self.assertLessEqual(value, 1e-6)

    def test_depth_cross_check_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder, inside = self.depth_snapshot(tmp)
            view = self.write_depth(tmp / "view.pfm", inside, 8.5)
            value = self.depth_value(folder, tmp / "out-view", view)
            self.assertLess(abs(value / 721.5 - 1), 1e-5, value)
            raw = self.write_depth(tmp / "raw.pfm", inside, np.float32(0.1 / 8.5))
            edit_scene(folder, lambda d: d["camera"].__setitem__("near", 0.05))
            value = self.depth_value(folder, tmp / "out-near", raw)
            self.assertLess(abs(value - 1.0), 1e-5, value)

    # --- orientation of the Mitsuba path on a volume (C3) ---

    def volume_snapshot(self, folder):
        glass = fx.glass(shape="cube", center=(0, 1, 0), scale=(0.9, 0.9, 0.5), yaw=30.0, thickness=0.5, base=(0.9, 0.8, 0.7))
        fx.write_snapshot(folder, [glass], [(0.0, 1.0, -3.0, 9.0, 6.0)], sky=0.5, width=320, height=180)
        return pathlib.Path(folder)

    def reference_analysis(self, folder):
        data = json.loads((folder / "scene.json").read_text())
        scene = rr.scene_from_snapshot(folder, data)
        world = [np.asarray(i["world"], dtype=np.float64).reshape(4, 4, order="F") for i in data["instances"]]
        prims = [{"kind": "box", "instance": 0, "world": world[0]}, {"kind": "quad", "instance": 1, "world": world[1]}]
        return scene, world[0], rr.analyse(scene, rr.AnalyticCaster(prims))

    def test_mitsuba_volume_orientation_plain_and_mirrored(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            plain = self.volume_snapshot(tmp / "plain")
            scene, matrix, reference = self.reference_analysis(plain)
            self.assertEqual(int(reference.mask.sum()), 798)
            mirrored = self.volume_snapshot(tmp / "mirrored")
            edit_scene(mirrored, lambda d: d["instances"][0].__setitem__("world", column_major(matrix @ np.diag([-1.0, 1.0, 1.0, 1.0]))))
            for folder in (plain, mirrored):
                data = json.loads((folder / "scene.json").read_text())
                analysis = rr.analyse(rr.scene_from_snapshot(folder, data), rr.MitsubaCaster(folder, data, 4))
                self.assertTrue(np.array_equal(analysis.mask, reference.mask), folder.name)
                self.assertEqual(int(analysis.mask.sum()), 798)
                self.assertEqual(int(analysis.dropped.sum()), 0)
                self.assertEqual(int(reference.dropped.sum()), 0)
                self.assertLessEqual(float(np.abs(analysis.t - reference.t).max()), 1e-5, folder.name)
                dots = np.sum(analysis.normal * reference.normal, axis=1)
                self.assertGreaterEqual(float(dots.min()), 0.999, folder.name)

    def test_control_inward_normals_move_the_entry_point(self):
        class Inward(rr.MitsubaCaster):
            def hits(self, origin, dirs, max_hits, stop=None):
                out = super().hits(origin, dirs, max_hits, stop)
                valid = out.inst >= 0
                out.normal[valid] = -out.normal[valid]
                out.back[valid] = ~out.back[valid]
                return out

        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = self.volume_snapshot(tmp / "plain")
            scene, _, reference = self.reference_analysis(folder)
            data = json.loads((folder / "scene.json").read_text())
            analysis = rr.analyse(scene, Inward(folder, data, 4))
            self.assertTrue(np.array_equal(analysis.mask, reference.mask))
            self.assertEqual(int(analysis.mask.sum()), 798)
            self.assertGreater(float(np.median(np.abs(analysis.t - reference.t))), 0.1)


# --- brief 27b1 (B2): the exit classes of the pre-measurement assertions of ticket 27b ----------------------------------------

class ExitClasses27b(unittest.TestCase):
    """`exit_classes(an, shaded)`: class 0 outside the mask, else 1 thin, 5 unrefracted (the foreground test took the own pixel), 4 not thin
    and not on screen, 3 on screen and refracted with 0 < weight < 1 (the fade band), 2 the rest; the four counts of the report."""

    COUNTS = ("foreground_pixels", "offscreen_pixels", "fade_band_pixels", "foreground_silhouette_pixels")

    def analysed(self, rig, controls=()):
        ctx = rr.Context()
        an = ctx.analysis(rig)
        return ctx, an, ctx.render(rig, controls)

    def test_i_a_thin_pane_has_only_classes_zero_and_one_and_no_count(self):
        ctx, an, shaded = self.analysed(rr.Rig(thickness_w=0.0))  # a thin pane: the thickness hint 0 (the Rig default is 0.1 m)
        classes, counts = rr.exit_classes(an, shaded)
        self.assertEqual(classes.shape, (rr.RIG_H, rr.RIG_W))
        self.assertEqual(classes.dtype, np.int32)
        self.assertEqual(set(np.unique(classes).tolist()), {0, 1})
        self.assertEqual(int((classes == 1).sum()), int(an.mask.sum()))
        self.assertGreater(int(an.mask.sum()), 1000)
        self.assertEqual(counts, {name: 0 for name in self.COUNTS})
        # Control: the Rig default (a 0.1 m pane, not thin) has class 2 pixels and no class 1.
        _, an, shaded = self.analysed(rr.Rig())
        classes, _ = rr.exit_classes(an, shaded)
        self.assertGreater(int((classes == 2).sum()), 1000)
        self.assertEqual(int((classes == 1).sum()), 0)

    def test_ii_an_interior_exit_is_class_two_everywhere_in_the_roi(self):
        # ior 1: the exit point lies on the view ray, so its uv is the pixel's own, well inside the screen (no fade band, no foreground).
        _, an, shaded = self.analysed(rr.Rig(shape="box", ior=1.0, thickness_w=0.3))
        classes, counts = rr.exit_classes(an, shaded)
        self.assertGreater(int(an.roi.sum()), 1000)
        self.assertTrue(bool(np.all(classes[an.roi] == 2)))
        self.assertEqual(counts["offscreen_pixels"], 0)
        self.assertEqual(counts["fade_band_pixels"], 0)
        self.assertEqual(counts["foreground_pixels"], 0)
        self.assertEqual(counts["foreground_silhouette_pixels"], 0)
        self.assertTrue(set(np.unique(classes).tolist()) <= {0, 2})

    def test_iii_the_occluder_column_gives_foreground_pixels_and_a_silhouette(self):
        _, an, shaded = self.analysed(rr.Rig(**rr.S6_CENTRE))
        classes, counts = rr.exit_classes(an, shaded)
        self.assertGreaterEqual(counts["foreground_pixels"], 20)  # S6's own floor
        self.assertGreaterEqual(counts["foreground_silhouette_pixels"], 1)
        self.assertEqual(counts["foreground_pixels"], int(((classes == 5) & an.roi).sum()))
        # Control: the same rig without the column has neither.
        without = {key: value for key, value in rr.S6_CENTRE.items() if key != "column"}
        _, an, shaded = self.analysed(rr.Rig(**without))
        classes, counts = rr.exit_classes(an, shaded)
        self.assertEqual(counts["foreground_pixels"], 0)
        self.assertEqual(counts["foreground_silhouette_pixels"], 0)
        self.assertEqual(int((classes == 5).sum()), 0)

    def test_iv_the_edge_rig_has_a_fade_band_and_edge_clamp_moves_only_classes_three_and_four(self):
        rig = rr.Rig(**{key: value for key, value in rr.S6_EDGE.items() if key != "column"})
        ctx, an, plain = self.analysed(rig)
        classes, counts = rr.exit_classes(an, plain)
        self.assertGreaterEqual(counts["fade_band_pixels"], 5)  # S6's "edge fade would blend" floor
        clamped = ctx.render(rig, ("edge-clamp",))
        moved = (clamped.image != plain.image).any(axis=2)
        self.assertTrue(bool(moved.any()))
        self.assertTrue(set(np.unique(classes[moved]).tolist()) <= {3, 4}, np.unique(classes[moved]))
        self.assertEqual(counts["fade_band_pixels"], int(((classes == 3) & an.roi).sum()))
        self.assertEqual(counts["offscreen_pixels"], int(((classes == 4) & an.roi).sum()))

    def test_the_render_command_writes_the_counts_and_classes_pfm(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            thin = pane_snapshot(tmp / "thin")
            code, out, err = run(["render", str(thin), "--out", str(tmp / "thin-out"), "--specular-ms", "on"])
            self.assertEqual(code, 0, out + err)
            report = json.loads((tmp / "thin-out" / "report.json").read_text())
            for name in self.COUNTS:
                self.assertEqual(report[name], 0, name)
            self.assertIn(" offscreen=0 fade=0 foreground_silhouette=0", out)
            classes = read_pfm(tmp / "thin-out" / "classes.pfm")
            mask = read_pfm(tmp / "thin-out" / "mask.pfm")[..., 0] > 0.5
            self.assertEqual(classes.shape, (180, 320, 3))
            self.assertTrue(np.array_equal(classes[..., 0] == 1.0, mask))  # a thin pane: class 1 exactly on the mask
            self.assertEqual(float(np.abs(classes[..., 1]).max()), 0.0)    # no silhouette
            self.assertEqual(float(np.abs(classes[..., 2]).max()), 0.0)
            volume = pane_snapshot(tmp / "volume", thin=False, shape="cube")
            code, out, err = run(["render", str(volume), "--out", str(tmp / "volume-out"), "--specular-ms", "on"])
            self.assertEqual(code, 0, out + err)
            report = json.loads((tmp / "volume-out" / "report.json").read_text())
            classes = read_pfm(tmp / "volume-out" / "classes.pfm")
            roi = read_pfm(tmp / "volume-out" / "roi.pfm")[..., 0] > 0.5
            mask = read_pfm(tmp / "volume-out" / "mask.pfm")[..., 0] > 0.5
            self.assertTrue(np.array_equal(classes[..., 0] > 0.0, mask))
            self.assertLessEqual(float(classes[..., 0].max()), 5.0)
            self.assertEqual(report["foreground_pixels"], int(((classes[..., 0] == 5.0) & roi).sum()))
            self.assertEqual(report["offscreen_pixels"], int(((classes[..., 0] == 4.0) & roi).sum()))
            self.assertEqual(report["fade_band_pixels"], int(((classes[..., 0] == 3.0) & roi).sum()))
            self.assertEqual(report["foreground_silhouette_pixels"], int((classes[..., 1] > 0.5).sum()))
            # Control: a scene without a raster-transport instance has zero counts and an all-zero classes.pfm.
            folder = tmp / "empty"
            fx.write_snapshot(folder, [], [(0.0, 1.0, -3.0, 9.0, 6.0)], sky=0.5, width=320, height=180)
            write_pfm(folder / "opaque.pfm", pattern_image(320, 180))
            code, out, err = run(["render", str(folder), "--out", str(tmp / "empty-out"), "--specular-ms", "on"])
            self.assertEqual(code, 0, out + err)
            report = json.loads((tmp / "empty-out" / "report.json").read_text())
            for name in self.COUNTS:
                self.assertEqual(report[name], 0, name)
            self.assertEqual(float(np.abs(read_pfm(tmp / "empty-out" / "classes.pfm")).max()), 0.0)


# --- brief 28a1 (B2): `liquid`, the closed form of a plane-parallel layer over a textured bed (ticket 28) ----------------------------------

LIQUID_LINE = re.compile(r"^liquid: mask=(\d+) roi=(\d+) path=(\d+\.\d+)\.\.(\d+\.\d+) margin=(\d+\.\d+)$", re.M)
LIQUID_REFUSED = re.compile(r"^refused \(17\): (.*)$", re.M)
LIQUID_INVALID = 0xFFFFFFFF


def liquid_snapshot(folder, water_mesh=0, water_position=(0.0, 0.0, -1.75), water_scale=(4.8, 1.0, 4.5), water_yaw=0.0, bed_y=-0.5,
                    second_water=None, ior=1.33, hint=0.05):
    """The rig of ticket 28 as an export: the camera (0, 3, 2) -> (0, 0, -1), fov 60 degrees, 1280 x 720, near 0.05, sky 0.5, no light; the
    bed (the unit plane, scale (12, 1, 12), a non-transmissive material); the water (mesh 0 the unit plane, mesh 1 the unit cube), its
    material the flags word 32 | (96 << 8) and the feature bits 96 (the export writes both: src/renderer/offline_reference.cpp:239-240),
    ior `ior`, transmission 1, thickness factor `hint` (0.05; 0 for the closed box of /hint=0), attenuation (0.25, 0.6, 0.8) over 1.0 m."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fx.write_ply(folder / "mesh_0.ply", fx.plane_mesh())
    fx.write_ply(folder / "mesh_1.ply", fx.cube_mesh(0.5))
    identity = fx.rotation_matrix(0.0, 0.0, False)
    bed = {"base": [1, 1, 1, 1], "emissive": [1, 1, 1], "metallic": 0.0, "roughness": 1.0, "normal_scale": 1, "occlusion_strength": 1,
           "alpha_cutoff": 0, "flags": 0, "textures": [LIQUID_INVALID] * 5, "feature_bits": 0, "extension_index": -1}
    water = {"base": [1, 1, 1, 1], "emissive": [0, 0, 0], "metallic": 0.0, "roughness": 0.0, "normal_scale": 1, "occlusion_strength": 1,
             "alpha_cutoff": 0, "flags": 32 | (96 << 8), "textures": [LIQUID_INVALID] * 5, "feature_bits": 96, "extension_index": 0}
    record0, record1 = [0] * 20, [0] * 20
    record0[0] = fx.bits(ior)
    record1[9], record1[10], record1[11], record1[12] = fx.bits(1.0), LIQUID_INVALID, fx.bits(hint), LIQUID_INVALID
    record1[13], record1[14], record1[15], record1[16] = fx.bits(0.25), fx.bits(0.6), fx.bits(0.8), fx.bits(1.0)
    water_rotation = fx.rotation_matrix(water_yaw, 0.0, False)
    instances = [{"slot": 0, "generation": 1, "flags": 3, "mesh": 0, "material": 0,
                  "world": fx.world_words((0.0, bed_y, -2.0), (12.0, 1.0, 12.0), identity)},
                 {"slot": 1, "generation": 1, "flags": 3, "mesh": water_mesh, "material": 1,
                  "world": fx.world_words(water_position, water_scale, water_rotation)}]
    if second_water is not None:
        instances.append({"slot": 2, "generation": 1, "flags": 3, "mesh": 0, "material": 1,
                          "world": fx.world_words(second_water, (1.0, 1.0, 1.0), identity)})
    direction = [0.0, -math.sqrt(0.5), -math.sqrt(0.5)]
    camera = {"position": [0.0, 3.0, 2.0], "direction": direction, "up": [0, 1, 0], "fov_y_radians": math.radians(60), "near": 0.05, "far": 0,
              "width": 1280, "height": 720, "jitter_pixels": [0, 0], "projection": "perspective_reverse_z_infinite"}
    scene = {"schema": 1, "state": "UNVERIFIED_REFERENCE_EXPORT", "linear": True, "units": "metres", "frame": 0, "revisions": [0, 0, 0],
             "camera": camera, "sky": [0.5, 0.5, 0.5], "sun_angular_radius": 0.00465, "textures": [], "materials": [bed, water],
             "material_extensions": {"version": 1, "records_per_material": 4, "records": [record0, record1]}, "mesh_version": 2,
             "meshes": ["mesh_0.ply", "mesh_1.ply"], "instances": instances, "lights": [], "sampled_lights": []}
    (folder / "scene.json").write_text(json.dumps(scene))
    return folder


class Liquid(unittest.TestCase):
    """`liquid SNAPSHOT --specular-ms on|off --out DIR [--control thickness-from-hint]`: the exact refraction and path length of a
    plane-parallel layer over a textured bed (ticket 28's "Reference").  Every number below is typed from the brief (the launch probe of
    2026-12-02 and an independent script agree on them), never produced by the code under test."""

    def go(self, folder, out, *extra):
        return run(["liquid", str(folder), "--specular-ms", "on", "--out", str(out), *extra])

    def recording(self, folder, out):
        """`liquid` with the path array handed to `transmitted_weight` and the exit points handed to `Camera.project` recorded (both in the
        row-major order of the ROI pixels): (code, stdout, stderr, {"path": (n,), "exit": (n, 3)})."""
        recorded = {}
        original_weight, original_project = rr.transmitted_weight, rr.Camera.project

        def weight(*args, **kwargs):
            recorded["path"] = np.array(args[5], dtype=np.float64)  # (base, roughness, ior, t, metallic, thickness, ...)
            return original_weight(*args, **kwargs)

        def project(camera, points):
            recorded["exit"] = np.array(points, dtype=np.float64)
            return original_project(camera, points)

        with mock.patch.object(rr, "transmitted_weight", weight), mock.patch.object(rr.Camera, "project", project):
            code, out_text, err_text = self.go(folder, out)
        return code, out_text, err_text, recorded

    def assert_plain_statistics(self, report):
        self.assertEqual(report["mask_pixels"], 293466)
        self.assertEqual(report["roi_pixels"], 288064)
        for key, value in (("path_min", 0.531375), ("path_mean", 0.598499), ("path_max", 0.682625), ("exit_margin_min", 0.149016)):
            self.assertAlmostEqual(report[key], value, delta=1e-5, msg=key)

    def test_a_the_flat_bed_counts_the_path_the_exit_margin_and_one_pixel(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = liquid_snapshot(tmp / "snap")
            code, out, err, recorded = self.recording(folder, tmp / "out")
            self.assertEqual(code, 0, out + err)
            report = json.loads((tmp / "out" / "report.json").read_text())
            self.assert_plain_statistics(report)
            self.assertEqual(report["caster"], "analytic-liquid")
            self.assertIs(report["specular_ms"], True)
            self.assertEqual(report["controls"], [])
            self.assertEqual((report["width"], report["height"]), (1280, 720))
            self.assertAlmostEqual(report["depth"], 0.5, delta=1e-6)
            self.assertAlmostEqual(report["ior"], 1.33, delta=1e-6)
            self.assertAlmostEqual(report["hint_world"], 0.05, delta=1e-6)
            printed = LIQUID_LINE.search(out)
            self.assertIsNotNone(printed, out)
            self.assertEqual((int(printed.group(1)), int(printed.group(2))), (293466, 288064))
            self.assertAlmostEqual(float(printed.group(3)), 0.531375, delta=1e-5)
            self.assertAlmostEqual(float(printed.group(4)), 0.682625, delta=1e-5)
            self.assertAlmostEqual(float(printed.group(5)), 0.149016, delta=1e-5)
            mask = read_pfm(tmp / "out" / "mask.pfm")[..., 0] > 0.5
            roi = read_pfm(tmp / "out" / "roi.pfm")[..., 0] > 0.5
            render = read_pfm(tmp / "out" / "render.pfm")
            self.assertEqual(render.shape, (720, 1280, 3))
            self.assertEqual((int(mask.sum()), int(roi.sum())), (293466, 288064))
            self.assertTrue(bool(np.all(mask | ~roi)))  # the ROI lies inside the mask
            self.assertEqual(float(np.abs(render[~roi]).max()), 0.0)  # b on the ROI, 0 elsewhere
            self.assertGreater(float(render[roi].min()), 0.0)
            # The ROI pixel (640, 360): its path and its exit point on the bed.
            flat = np.flatnonzero(roi.reshape(-1))
            index = 360 * 1280 + 640
            k = int(np.searchsorted(flat, index))
            self.assertEqual(int(flat[k]), index)
            self.assertEqual(len(recorded["path"]), len(flat))
            self.assertAlmostEqual(float(recorded["path"][k]), 0.590161, delta=1e-5)
            for got, want in zip(recorded["exit"][k], (0.003755, -0.5, -1.308706)):
                self.assertAlmostEqual(float(got), want, delta=1e-5)

    def test_b_the_hint_control_takes_the_world_hint_as_the_path_and_changes_the_image_far_beyond_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = liquid_snapshot(tmp / "snap")
            self.assertEqual(self.go(folder, tmp / "main")[0], 0)
            code, out, err = self.go(folder, tmp / "control", "--control", "thickness-from-hint")
            self.assertEqual(code, 0, out + err)
            report = json.loads((tmp / "control" / "report.json").read_text())
            hint = float(np.float32(0.05))  # the record's float32 factor times the minimum column norm 1.0 (not the float64 literal)
            for key in ("path_min", "path_mean", "path_max", "hint_world"):
                self.assertEqual(report[key], hint, key)
            self.assertEqual(report["controls"], ["thickness-from-hint"])
            self.assertEqual((report["mask_pixels"], report["roi_pixels"]), (293466, 288064))  # the mask and the ROI never depend on the control
            roi = read_pfm(tmp / "control" / "roi.pfm")[..., 0] > 0.5
            main_image, control_image = read_pfm(tmp / "main" / "render.pfm"), read_pfm(tmp / "control" / "render.pfm")
            e, _ = fref.relative_error(control_image, main_image, roi, 0.05)
            self.assertGreater(float(e.mean()), 0.2)  # the ticket: e about 40 % against RAS-4's 2 % mean
            self.assertGreater(float(np.percentile(e, 95)), 0.05)
            # Control: the main image against itself is exactly the gate's zero.
            same, _ = fref.relative_error(main_image, main_image, roi, 0.05)
            self.assertEqual(float(same.max()), 0.0)

    def test_c_the_mirrored_water_gives_the_same_counts_and_path_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = liquid_snapshot(tmp / "snap", water_scale=(-4.8, 1.0, 4.5))
            code, out, err = self.go(folder, tmp / "out")
            self.assertEqual(code, 0, out + err)
            self.assert_plain_statistics(json.loads((tmp / "out" / "report.json").read_text()))

    def test_d_the_closed_box_gives_the_same_statistics_and_a_zero_control_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = liquid_snapshot(tmp / "snap", water_mesh=1, water_position=(0.0, -0.225, -1.75), water_scale=(4.8, 0.45, 4.5), hint=0.0)
            code, out, err = self.go(folder, tmp / "out")
            self.assertEqual(code, 0, out + err)
            report = json.loads((tmp / "out" / "report.json").read_text())
            self.assert_plain_statistics(report)  # the top face y = 0 over the same footprint: the base rig's mask, ROI and path
            self.assertAlmostEqual(report["depth"], 0.5, delta=1e-6)
            code, out, err = self.go(folder, tmp / "control", "--control", "thickness-from-hint")
            self.assertEqual(code, 0, out + err)
            control = json.loads((tmp / "control" / "report.json").read_text())
            for key in ("path_min", "path_mean", "path_max", "hint_world"):  # the hint of the box is 0: no absorption, no displacement
                self.assertEqual(control[key], 0.0, key)

    def test_e_a_liquid_outside_the_closed_form_is_refused_with_17(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            cases = (("two liquid instances", dict(second_water=(0.0, 0.0, -1.0)), "exactly one liquid instance"),
                     ("a rotated liquid (yaw 10 degrees)", dict(water_yaw=10.0), "axis aligned"),
                     ("no bed at y = -0.5", dict(bed_y=-0.6), "no bed"),
                     ("an exit point in the edge fade band", dict(water_position=(0.0, 0.0, -8.0)), "edge fade band"))
            for k, (label, options, fragment) in enumerate(cases):
                folder = liquid_snapshot(tmp / f"snap{k}", **options)
                code, out, err = self.go(folder, tmp / f"out{k}")
                self.assertEqual(code, 17, (label, out, err))
                refused = LIQUID_REFUSED.search(err)
                self.assertIsNotNone(refused, (label, err))
                self.assertIn(fragment, refused.group(1), label)
            # No liquid at all (the water material without the flag and the feature bits) is the same refusal.
            folder = liquid_snapshot(tmp / "none")
            edit_scene(folder, lambda data: data["materials"][1].update(flags=0, feature_bits=0))
            code, out, err = self.go(folder, tmp / "none-out")
            self.assertEqual(code, 17, out + err)
            self.assertIn("exactly one liquid instance", err)
            # Control: the unmodified rig is accepted (z = -8 above is refused, z = -1.75 is the rig).
            self.assertEqual(self.go(liquid_snapshot(tmp / "plain"), tmp / "plain-out")[0], 0)

    def test_f_the_snapshot_level_refusals_of_render_are_repeated_with_their_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            light = {"type": 1, "intensity": 3.0, "direction": [0.0, -1.0, 0.0], "color": [1.0, 1.0, 1.0]}
            cases = ((lambda data: data.update(schema=2), 2, "non-linear"),
                     (lambda data: data.update(linear=False), 2, "non-linear"),
                     (lambda data: data["camera"].update(jitter_pixels=[0.25, 0.0]), 15, "jittered"),
                     (lambda data: data["lights"].append(light), 11, "analytic lights"),
                     (lambda data: data.update(fog={"density": 0.1}), 12, "fog"),
                     (lambda data: data.update(sky=[0.5, 0.4, 0.5]), 17, "isotropic and grey"))
            for k, (edit, code_expected, fragment) in enumerate(cases):
                folder = liquid_snapshot(tmp / f"snap{k}")
                edit_scene(folder, edit)
                code, out, err = self.go(folder, tmp / f"out{k}")
                self.assertEqual(code, code_expected, (k, out, err))
                self.assertIn(fragment, err, k)

    def test_g_the_other_refusals_of_glass_spec_stay_and_the_usage_errors_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = liquid_snapshot(tmp / "ior", ior=0.9)
            code, out, err = self.go(folder, tmp / "ior-out")
            self.assertEqual((code, "ior < 1" in err), (17, True), out + err)
            folder = liquid_snapshot(tmp / "texture")
            edit_scene(folder, lambda data: data["materials"][1]["textures"].__setitem__(0, 0))
            self.assertEqual(self.go(folder, tmp / "texture-out")[0], 10)
            folder = liquid_snapshot(tmp / "metallic")
            edit_scene(folder, lambda data: data["materials"][1].update(metallic=0.5))
            self.assertEqual(self.go(folder, tmp / "metallic-out")[0], 13)
            plain = liquid_snapshot(tmp / "plain")
            self.assertEqual(run(["liquid", str(plain), "--out", str(tmp / "no-ms")])[0], 2)  # --specular-ms is required
            self.assertEqual(self.go(plain, tmp / "bad", "--control", "no-such-control")[0], 2)  # a control outside LIQUID_CONTROLS

    def test_h_render_still_refuses_the_liquid_with_17(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = liquid_snapshot(tmp / "snap")
            code, out, err = run(["render", str(folder), "--out", str(tmp / "out"), "--specular-ms", "on"])
            self.assertEqual(code, 17, out + err)
            self.assertIn("scene-thickness", err)  # glass_spec without the keyword: the RAS-1 model never judges a liquid
            self.assertEqual(self.go(folder, tmp / "liquid-out")[0], 0)  # the same snapshot is accepted by `liquid`

    def test_i_the_declared_terms_follow_the_multiple_scattering_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = liquid_snapshot(tmp / "snap")
            self.assertEqual(self.go(folder, tmp / "on")[0], 0)
            code, out, err = run(["liquid", str(folder), "--specular-ms", "off", "--out", str(tmp / "off")])
            self.assertEqual(code, 0, out + err)
            self.assertIs(json.loads((tmp / "off" / "report.json").read_text())["specular_ms"], False)
            roi = read_pfm(tmp / "on" / "roi.pfm")[..., 0] > 0.5
            self.assertTrue(bool(np.any(read_pfm(tmp / "on" / "render.pfm")[roi] != read_pfm(tmp / "off" / "render.pfm")[roi])))


# --- brief 29a1 (B2): `render --dispersion` and `liquid --dispersion`, the control `single-ior` (ticket 29) ----------------------------------

class Dispersion29(unittest.TestCase):
    """KHR_materials_dispersion on the reference: one pyramid tap per colour channel with its own ior (`channel_ior`, the helper of
    src/renderer/raster_transport_math.h), the control `single-ior`, the refusal without the flag.  Every number below is typed from the
    brief, the ticket or the engine's doctests (ior 1.5 / dispersion 20: 1.25 / 1.5 / 1.75), never produced by the code under test."""

    @staticmethod
    def dispersive(folder, value=20.0):
        """`pane_snapshot(thin=False)` (a yawed pane of thickness 0.4 m, ior 1.5, 320 x 180) with word 17 of its record 1 set to `value`."""
        pane_snapshot(folder, thin=False)
        edit_scene(folder, lambda data: data["material_extensions"]["records"][1].__setitem__(17, fx.bits(value)))
        return pathlib.Path(folder)

    def go(self, folder, out, *extra):
        return run(["render", str(folder), "--out", str(out), "--specular-ms", "on", *extra])

    def test_a_channel_ior_is_the_ticket_table(self):
        for channel, expected in enumerate((1.25, 1.5, 1.75)):  # ior 1.5, dispersion 20 (the ticket's Fixture)
            self.assertEqual(float(rr.channel_ior(1.5, 20, channel)), expected)
        self.assertEqual(float(rr.channel_ior(1.02, 100, 0)), 1.0)  # red clamps to 1 (ticket 29: ior 1.02, dispersion 100)
        for channel, expected in enumerate((1.0, 1.02, 1.07)):
            self.assertAlmostEqual(float(rr.channel_ior(1.02, 100, channel)), expected, delta=1e-12)
        for channel, expected in enumerate((1.165, 1.33, 1.495)):  # the 1.33 slab of S3: half spread 0.33 x 0.025 x 20 = 0.165
            self.assertAlmostEqual(float(rr.channel_ior(1.33, 20, channel)), expected, delta=1e-12)
        for channel in range(3):  # dispersion 0: every channel is the ior
            self.assertEqual(float(rr.channel_ior(1.33, 0, channel)), 1.33)
        both = rr.channel_ior(np.array([1.5, 1.33]), np.array([20.0, 20.0]), 2)  # arrays: one value per element
        self.assertAlmostEqual(float(both[0]), 1.75, delta=1e-12)
        self.assertAlmostEqual(float(both[1]), 1.495, delta=1e-12)

    def test_b_selftest_s3_and_s7_carry_the_dispersive_slabs_and_the_control(self):
        code, out, _ = run(["selftest", "--only", "3,7"])
        self.assertEqual(code, 0, out)
        s3 = re.search(r"^S3 PASS (.*)$", out, re.M)
        self.assertIsNotNone(s3, out)
        self.assertIn("17 slabs", s3.group(1))  # the 14 existing cases and the three dispersive slabs
        self.assertIn("dispersive slabs 3", s3.group(1))
        self.assertIn("single-ior control", s3.group(1))
        self.assertRegex(out, r"(?m)^S7 PASS .*single-ior ")  # S7 lists the new control among the ones that move their scene
        self.assertEqual(out.splitlines()[-1], "selftest: PASS")
        # The global control: the three dispersive cases leave the per-channel oracle, so S3 FAILS and S7 reports it caught.
        code, out, _ = run(["selftest", "--only", "3,7", "--control", "single-ior"])
        self.assertEqual(code, 1, out)
        self.assertRegex(out, r"(?m)^S3 FAIL")
        self.assertRegex(out, r"(?m)^S7 PASS control single-ior applied to every render: caught by S3")
        self.assertRegex(out.splitlines()[-1], r"^selftest: FAIL")
        # Control of the control: a control that moves no S3 scene is not caught (the dispersive cases are what single-ior breaks).
        code, out, _ = run(["selftest", "--only", "3", "--control", "lod-zero"])
        self.assertEqual(code, 0, out)  # lod-zero does not leave the oracle on S3's smooth slabs: S3 stays PASS

    def test_c_a_dispersive_glass_is_refused_without_the_flag_and_rendered_with_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = self.dispersive(tmp / "snap")
            code, out, err = self.go(folder, tmp / "plain")
            self.assertEqual(code, 17, out + err)
            self.assertIn("KHR_materials_dispersion", err)
            self.assertFalse((tmp / "plain" / "render.pfm").exists())  # refused before anything is written
            code, out, err = self.go(folder, tmp / "disp", "--dispersion")
            self.assertEqual(code, 0, out + err)
            self.assertIs(json.loads((tmp / "disp" / "report.json").read_text())["dispersion"], True)
            self.assertTrue((tmp / "disp" / "render.pfm").is_file())

    def test_d_single_ior_collapses_red_and_blue_onto_the_green_tap_and_only_inside_the_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = self.dispersive(tmp / "snap")
            self.assertEqual(self.go(folder, tmp / "disp", "--dispersion")[0], 0)
            code, out, err = self.go(folder, tmp / "single", "--dispersion", "--control", "single-ior")
            self.assertEqual(code, 0, out + err)
            self.assertEqual(json.loads((tmp / "single" / "report.json").read_text())["controls"], ["single-ior"])
            disp, single = read_pfm(tmp / "disp" / "render.pfm"), read_pfm(tmp / "single" / "render.pfm")
            mask = read_pfm(tmp / "disp" / "mask.pfm")[..., 0] > 0.5
            self.assertGreater(int(mask.sum()), 1000)
            for channel, name in ((0, "red"), (2, "blue")):  # the ticket: the three taps land 5-8 px apart, nearly every pixel changes
                differing = int(np.count_nonzero(disp[..., channel][mask] != single[..., channel][mask]))
                self.assertGreater(differing, 0.9 * int(mask.sum()), name)
            self.assertTrue(np.array_equal(disp[..., 1][mask], single[..., 1][mask]))  # green decides: its tap is the same in both
            self.assertTrue(np.array_equal(disp[~mask], single[~mask]))  # nothing outside the mask moves
            # Control: the dispersive render does differ from the plain one outside nothing but the mask's red and blue (same mask, same green).
            plain = self.dispersive(tmp / "zero", 0.0)
            self.assertEqual(self.go(plain, tmp / "zero-out")[0], 0)
            zero = read_pfm(tmp / "zero-out" / "render.pfm")
            self.assertTrue(bool(np.any(disp[..., 0][mask] != zero[..., 0][mask])))

    def test_e_single_ior_equals_the_render_of_the_same_snapshot_without_dispersion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = self.dispersive(tmp / "snap")
            plain = self.dispersive(tmp / "zero", 0.0)
            self.assertEqual(self.go(folder, tmp / "single", "--dispersion", "--control", "single-ior")[0], 0)
            self.assertEqual(self.go(plain, tmp / "zero-out")[0], 0)
            self.assertEqual((tmp / "single" / "render.pfm").read_bytes(), (tmp / "zero-out" / "render.pfm").read_bytes())
            # Hard constraint 3: a word-17-0 snapshot renders byte-identically with and without --dispersion.
            self.assertEqual(self.go(plain, tmp / "zero-flag", "--dispersion")[0], 0)
            for name in ("render.pfm", "mask.pfm", "roi.pfm", "unrefracted.pfm", "classes.pfm"):
                self.assertEqual((tmp / "zero-flag" / name).read_bytes(), (tmp / "zero-out" / name).read_bytes(), name)
            self.assertIs(json.loads((tmp / "zero-flag" / "report.json").read_text())["dispersion"], True)
            self.assertIs(json.loads((tmp / "zero-out" / "report.json").read_text())["dispersion"], False)

    def test_f_the_control_without_the_flag_is_a_usage_error_for_render_and_liquid(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = self.dispersive(tmp / "snap")
            code, out, err = self.go(folder, tmp / "render-out", "--control", "single-ior")
            self.assertEqual(code, 2, out + err)
            self.assertIn("single-ior needs --dispersion", err)
            liquid = liquid_snapshot(tmp / "water")
            code, out, err = run(["liquid", str(liquid), "--specular-ms", "on", "--out", str(tmp / "liquid-out"), "--control", "single-ior"])
            self.assertEqual(code, 2, out + err)
            self.assertIn("single-ior needs --dispersion", err)
            # Control: the same control with the flag is accepted by both.
            self.assertEqual(self.go(folder, tmp / "render-ok", "--dispersion", "--control", "single-ior")[0], 0)
            self.assertEqual(run(["liquid", str(liquid), "--specular-ms", "on", "--out", str(tmp / "liquid-ok"), "--dispersion",
                                  "--control", "single-ior"])[0], 0)

    def test_g_the_dispersive_liquid_keeps_the_plain_numbers_and_moves_red_and_blue_on_every_roi_pixel(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            folder = liquid_snapshot(tmp / "snap")
            edit_scene(folder, lambda data: data["material_extensions"]["records"][1].__setitem__(17, fx.bits(20.0)))
            code, out, err = run(["liquid", str(folder), "--specular-ms", "on", "--out", str(tmp / "plain")])
            self.assertEqual(code, 17, out + err)
            self.assertIn("KHR_materials_dispersion", err)
            code, out, err = run(["liquid", str(folder), "--specular-ms", "on", "--out", str(tmp / "disp"), "--dispersion"])
            self.assertEqual(code, 0, out + err)
            printed = LIQUID_LINE.search(out)
            self.assertIsNotNone(printed, out)  # the unchanged line of 28a1: the green path, mask and ROI
            self.assertEqual((int(printed.group(1)), int(printed.group(2))), (293466, 288064))
            self.assertAlmostEqual(float(printed.group(3)), 0.531375, delta=1e-5)
            self.assertAlmostEqual(float(printed.group(4)), 0.682625, delta=1e-5)
            self.assertAlmostEqual(float(printed.group(5)), 0.149016, delta=1e-5)
            report = json.loads((tmp / "disp" / "report.json").read_text())
            self.assertIs(report["dispersion"], True)
            self.assertEqual((report["mask_pixels"], report["roi_pixels"]), (293466, 288064))
            for key, value in (("path_min", 0.531375), ("path_mean", 0.598499), ("path_max", 0.682625), ("exit_margin_min", 0.149016)):
                self.assertAlmostEqual(report[key], value, delta=1e-5, msg=key)
            code, out, err = run(["liquid", str(folder), "--specular-ms", "on", "--out", str(tmp / "single"), "--dispersion",
                                  "--control", "single-ior"])
            self.assertEqual(code, 0, out + err)
            roi = read_pfm(tmp / "disp" / "roi.pfm")[..., 0] > 0.5
            self.assertEqual(int(roi.sum()), 288064)
            disp, single = read_pfm(tmp / "disp" / "render.pfm"), read_pfm(tmp / "single" / "render.pfm")
            for channel, name in ((0, "red"), (2, "blue")):  # the probe: every ROI pixel differs in red and in blue
                self.assertEqual(int(np.count_nonzero(disp[..., channel][roi] != single[..., channel][roi])), 288064, name)
            self.assertTrue(np.array_equal(disp[..., 1][roi], single[..., 1][roi]))  # green keeps 28a1's path, exit point and weights
            # The single-ior render is the plain closed form of the same snapshot with word 17 = 0.
            zero = liquid_snapshot(tmp / "zero")
            self.assertEqual(run(["liquid", str(zero), "--specular-ms", "on", "--out", str(tmp / "zero-out")])[0], 0)
            self.assertEqual((tmp / "single" / "render.pfm").read_bytes(), (tmp / "zero-out" / "render.pfm").read_bytes())
            # Hard constraint 3: the word-17-0 snapshot renders byte-identically with and without the flag.
            self.assertEqual(run(["liquid", str(zero), "--specular-ms", "on", "--out", str(tmp / "zero-flag"), "--dispersion"])[0], 0)
            self.assertEqual((tmp / "zero-flag" / "render.pfm").read_bytes(), (tmp / "zero-out" / "render.pfm").read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=1)
