#!/usr/bin/env python3
"""Tests of tools/f16_csm_check.py (F16.46 WP CSM): the judges on synthetic captures, the negative controls of the judges themselves, the
capture commands.  numpy only, no GPU process:

  uv run --offline --no-project --python 3.13 --with numpy python -I tools/test_f16_csm_check.py
"""
import contextlib
import io
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_csm_check as csm  # noqa: E402
import f16_reference as ref  # noqa: E402

H, W = 720, 1280


def grey(value):
    return np.full((H, W, 3), value, dtype=np.float32)


def floor_image(bands=0.0, period=6.5):
    """A perspective gradient floor (cubic-detrendable) with optional row banding of relative amplitude `bands`."""
    rows = np.arange(H, dtype=np.float64)
    base = 1.0 + 0.8 * (rows / H)
    banded = base * (1.0 - bands * (0.5 + 0.5 * np.sin(2 * np.pi * rows / period)))
    return np.repeat(banded[:, None, None], W, axis=1).repeat(3, axis=2).astype(np.float32)


class Bands(unittest.TestCase):
    def test_rt_like_floor_has_no_bands_and_unit_ratio(self):
        rt = floor_image()
        for patch in csm.PATCHES.values():
            s = csm.band_stats(csm.luminance(rt), csm.luminance(rt), patch)
            self.assertLess(s["csm_row_rms"], 1e-3)
            self.assertAlmostEqual(s["ratio_min"], 1.0, places=6)
            self.assertEqual(s["below_0.9"], 0.0)

    def test_acne_bands_fail_the_gate(self):
        rt, acne = floor_image(), floor_image(bands=0.45)
        measured = {"bands": {n: csm.band_stats(csm.luminance(acne), csm.luminance(rt), p) for n, p in csm.PATCHES.items()}}
        ok, text = csm.gate_bands(measured)
        self.assertFalse(ok, text)
        for s in measured["bands"].values():
            self.assertGreater(s["csm_row_rms"], csm.BAND_RMS_MAX)
            self.assertLess(s["ratio_min"], csm.RATIO_MIN)

    def test_the_gate_passes_a_tiny_deviation(self):
        rt = floor_image()
        near = floor_image(bands=1e-4)
        measured = {"bands": {n: csm.band_stats(csm.luminance(near), csm.luminance(rt), p) for n, p in csm.PATCHES.items()}}
        ok, text = csm.gate_bands(measured)
        self.assertTrue(ok, text)


class LitExactness(unittest.TestCase):
    def test_a_fully_lit_pixel_must_read_exactly_one(self):
        rt, csm_signal = grey(1.0), grey(1.0)
        rt[300:340, 600:700] = 0.0  # an umbra
        csm_signal[300:340, 600:700] = 0.0
        result = csm.lit_exactness(csm_signal, rt)
        self.assertEqual(result["off_values"], 0)
        self.assertGreater(result["fully_lit_pixels"], 800000)
        ok, _ = csm.gate_lit({"lit": result})
        self.assertTrue(ok)

    def test_one_ulp_step_fails(self):
        rt, csm_signal = grey(1.0), grey(1.0)
        csm_signal[10, 10, 1] = np.float32(1.0 - 2.0 ** -11)
        result = csm.lit_exactness(csm_signal, rt)
        self.assertEqual(result["off_values"], 1)
        self.assertEqual(result["ulp_values"], 1)
        self.assertFalse(csm.gate_lit({"lit": result})[0])

    def test_acne_inside_the_penumbra_guard_is_not_judged_but_outside_is(self):
        rt, csm_signal = grey(1.0), grey(1.0)
        rt[:, 640:] = 0.0
        csm_signal[:, 640:] = 0.0
        csm_signal[100, 640 - csm.GUARD] = 0.9  # inside the guard of the umbra edge: ignored (a real penumbra)
        self.assertEqual(csm.lit_exactness(csm_signal, rt)["off_values"], 0)
        csm_signal[100, 640 - csm.GUARD - 1] = 0.9  # one pixel further: judged
        self.assertEqual(csm.lit_exactness(csm_signal, rt)["off_values"], 3)

    def test_an_rt_reference_one_float16_step_below_one_is_lit_within_the_judge_tolerance_only(self):
        # the RT chain is not clamped: its lit pixels read 1 - 2^-11 on a few channels, the CSM signal beside them must still be exactly 1
        rt, csm_signal = grey(1.0), grey(1.0)
        rt[200:210, 200:210, :] = np.float32(1.0 - 2.0 ** -11)
        strict = csm.lit_exactness(csm_signal, rt)
        tolerant = csm.lit_exactness(csm_signal, rt, rt_tolerance=csm.RT_LIT_TOLERANCE)
        self.assertLess(strict["fully_lit_pixels"], tolerant["fully_lit_pixels"])
        self.assertEqual(tolerant["off_values"], 0)
        csm_signal[205, 205, 0] = np.float32(1.0 - 2.0 ** -11)  # a CSM value one step below 1 inside such a window is still a failure
        self.assertEqual(csm.lit_exactness(csm_signal, rt, rt_tolerance=csm.RT_LIT_TOLERANCE)["off_values"], 1)
        rt[300:310, 300:310, :] = np.float32(0.99)  # a real penumbra is not within the tolerance
        self.assertLess(csm.lit_exactness(csm_signal, rt, rt_tolerance=csm.RT_LIT_TOLERANCE)["fully_lit_pixels"], 921600)

    def test_no_fully_lit_pixel_is_an_invalid_gate(self):
        result = csm.lit_exactness(grey(0.0), grey(0.0))
        self.assertEqual(result["fully_lit_pixels"], 0)
        self.assertFalse(csm.gate_lit({"lit": result})[0])


class Edges(unittest.TestCase):
    def test_leak_and_dark_runs(self):
        rt, csm_signal = grey(1.0), grey(1.0)
        rt[100:200, 300:400] = 0.0
        csm_signal[100:200, 303:400] = 0.0   # the CSM shadow starts 3 px late: a leak run of 3
        csm_signal[100:200, 400:402] = 0.0   # and ends 2 px late: an over-dark run of 2
        e = csm.edge_stats(csm_signal, rt)
        self.assertEqual(e["leak_run_max"], 3)
        self.assertEqual(e["dark_run_max"], 2)
        self.assertEqual(e["leak_pixels"], 300)
        self.assertEqual(e["dark_pixels"], 200)

    def test_identical_images_have_no_displacement(self):
        rt = grey(1.0)
        rt[100:200, 300:400] = 0.0
        e = csm.edge_stats(rt.copy(), rt)
        self.assertEqual((e["leak_pixels"], e["dark_pixels"], e["leak_run_max"], e["dark_run_max"]), (0, 0, 0, 0))

    def test_roi_limits_the_runs(self):
        rt, csm_signal = grey(1.0), grey(1.0)
        rt[100:200, 300:400] = 0.0            # a shadow RT sees ...
        roi = np.zeros((H, W), dtype=bool)
        roi[:, 500:] = True                   # ... outside the judged region (a wall facing away from the sun)
        e = csm.edge_stats(csm_signal, rt, roi)
        self.assertEqual((e["rt_shadow_pixels"], e["leak_pixels"], e["leak_run_max"]), (0, 0, 0))

    def test_gate_compares_with_the_control(self):
        base = {"rt_shadow_pixels": 1, "leak_pixels": 0, "dark_pixels": 0, "leak_run_max": 1, "dark_run_max": 1}
        contact = {"window_pixels": 10, "rt_mass": 10.0, "csm_mass": 11.0, "mass_ratio": 1.1}
        ok_measured = {"edges": {"ghost-floor": base}, "contact": contact}
        self.assertTrue(csm.gate_edges(ok_measured)[0])
        worse = dict(base, leak_run_max=csm.EDGE_MAX_PX + 1)
        self.assertFalse(csm.gate_edges({"edges": {"ghost-floor": worse}, "contact": contact})[0])
        control = {"edges": {"ghost-floor": dict(base, leak_run_max=1)}}
        displaced = dict(base, leak_run_max=1 + csm.EDGE_MARGIN_PX + 1)
        self.assertFalse(csm.gate_edges({"edges": {"ghost-floor": displaced}, "contact": contact}, control)[0])
        within = dict(base, dark_run_max=1 + csm.EDGE_MARGIN_PX)
        self.assertTrue(csm.gate_edges({"edges": {"ghost-floor": within}, "contact": contact}, control)[0])

    def test_contact_mass_gate_fails_on_shrunk_and_on_fattened_shadows(self):
        edges = {"ghost-floor": {"rt_shadow_pixels": 1, "leak_pixels": 0, "dark_pixels": 0, "leak_run_max": 0, "dark_run_max": 0}}
        for ratio in (csm.CONTACT_MASS_MIN - 0.05, csm.CONTACT_MASS_MAX + 0.05, 8.2):
            contact = {"window_pixels": 10, "rt_mass": 10.0, "csm_mass": 10.0 * ratio, "mass_ratio": ratio}
            self.assertFalse(csm.gate_edges({"edges": edges, "contact": contact})[0], ratio)

    def test_contact_stats_measure_the_shadow_mass_around_the_rt_shadow(self):
        rt, csm_signal = grey(1.0), grey(1.0)
        floor = np.ones((H, W), dtype=bool)
        rt[300:310, 400:420] = 0.0
        csm_signal[300:310, 400:420] = 0.0
        self.assertAlmostEqual(csm.contact_stats(csm_signal, rt, floor)["mass_ratio"], 1.0)
        csm_signal[300:310, 400:420] = 0.5     # a half-lit shadow carries half the mass
        self.assertAlmostEqual(csm.contact_stats(csm_signal, rt, floor)["mass_ratio"], 0.5)
        csm_signal[290:300, 380:440] = 0.0     # acne around the contact inside the window adds mass
        self.assertGreater(csm.contact_stats(csm_signal, rt, floor)["mass_ratio"], 1.0)
        self.assertEqual(csm.contact_stats(csm_signal, grey(1.0), floor)["mass_ratio"], 0.0)

    def test_floor_mask_selects_the_upward_normals(self):
        normal = np.zeros((H, W, 3), dtype=np.float32)
        normal[..., 1] = 1.0
        normal[:, :100] = (1.0, 0.0, 0.0)
        self.assertEqual(int(csm.floor_mask(normal).sum()), H * (W - 100))


class Commands(unittest.TestCase):
    def test_capture_commands_and_the_control_option(self):
        plain = csm.capture_command("/bin/phosphor", "lit-csm-shadow", "/out")
        self.assertIn("--shadows", plain)
        self.assertEqual(plain[plain.index("--shadows") + 1], "csm")
        self.assertNotIn("--debug-csm-plane", plain)
        control = csm.capture_command("/bin/phosphor", "lit-csm-shadow", "/out", control=True)
        self.assertIn("ghost-csm-normal", csm.CAPTURES)
        self.assertEqual(control[-2:], ["--debug-csm-plane", "off"])
        rt = csm.capture_command("/bin/phosphor", "lit-rt-shadow", "/out", control=True)
        self.assertNotIn("--debug-csm-plane", rt)  # the option requires --shadows csm
        for name in csm.CAPTURES:
            command = csm.capture_command("/bin/phosphor", name, "/out")
            self.assertIn("--no-pipeline-archive", command)
            self.assertIn("--pipeline-sync", command)

    def test_capture_mode_runs_the_captures_only(self):
        """`capture` (the older markers have no fix to judge) runs the seven captures and returns their status without evaluating anything."""
        calls = []

        def fake_run(binary, out, control=False):
            calls.append((binary, str(out), control))
            return 0

        with mock.patch.object(csm, "run_captures", fake_run), mock.patch.object(csm, "evaluate", side_effect=AssertionError("evaluated")):
            self.assertEqual(csm.main(["capture", "--binary", "/bin/phosphor", "--out", "/out"]), 0)
            self.assertEqual(calls, [("/bin/phosphor", "/out", False)])
            with mock.patch.object(csm, "run_captures", lambda *a, **k: 6):
                self.assertEqual(csm.main(["capture", "--binary", "/bin/phosphor", "--out", "/out"]), 6)
            with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
                csm.main(["capture", "--out", "/out"])
            self.assertEqual(stop.exception.code, 2)

    def test_the_pfm_round_trip_reads_back(self):
        with tempfile.TemporaryDirectory() as folder:
            image = floor_image(0.1)
            ref.write_pfm(pathlib.Path(folder) / "ghost-csm-hdr.pfm", image)
            back = csm.read(folder, "ghost-csm-hdr")
            self.assertTrue(np.array_equal(back, image))


if __name__ == "__main__":
    unittest.main()
