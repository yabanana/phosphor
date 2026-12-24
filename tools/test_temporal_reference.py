#!/usr/bin/env python3
import array
import contextlib
import io
import json
import pathlib
import shlex
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pfm  # noqa: E402
import temporal_reference  # noqa: E402

PROTOCOL = json.loads(temporal_reference.PROTOCOL.read_text())
INSTANTS = PROTOCOL["instants"]


def ramp(instant):
    return instant / 100


class Clips(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)

    def clip(self, values, folder=None):
        folder = folder or pathlib.Path(tempfile.mkdtemp(dir=self.root))
        folder.mkdir(exist_ok=True)
        for frame, value in enumerate(values):
            pfm.write(folder / f"frame-{frame:06d}.pfm", 4, 4, array.array("f", [value] * 48))
        return folder

    def reference(self, mean=None, first=None, second=None):
        """A folder as reduce writes it; by default a ramp with halves that agree."""
        folder = pathlib.Path(tempfile.mkdtemp(dir=self.root))
        mean = mean or [ramp(i) for i in range(INSTANTS)]
        for name, values in (("mean", mean), ("first", first or mean), ("second", second or mean)):
            self.clip(values, folder / name)
        return folder

    def judge(self, candidate, views=1, signal="sun", **reference):
        return temporal_reference.judge(self.reference(**reference), self.clip(candidate), PROTOCOL, signal, views)

    def test_delayed_clip_fails(self):
        self.assertTrue(self.judge(map(ramp, range(INSTANTS)))["passed"])
        self.assertFalse(self.judge([ramp(max(0, i - 8)) for i in range(INSTANTS)])["passed"])

    def test_a_late_step_fails_below_the_error_limit(self):
        def step(lag):
            return [0.05 * (i >= 96 + lag) for i in range(INSTANTS)]

        self.assertTrue(self.judge(step(0), mean=step(0))["passed"])
        for lag in (1, 8):
            self.assertFalse(self.judge(step(lag), mean=step(0))["passed"], lag)

    def test_a_static_bias_on_a_ramp_is_not_a_ghost(self):
        self.assertTrue(self.judge([ramp(i) - 0.02 for i in range(INSTANTS)])["passed"])

    def test_a_fault_in_the_last_segment_fails(self):
        self.assertFalse(self.judge([ramp(i) + 0.2 * (i >= 128) for i in range(INSTANTS)])["passed"])

    def test_halves_that_disagree_are_no_reference(self):
        exact = [ramp(i) for i in range(INSTANTS)]
        folder = self.reference(second=[value + 0.08 for value in exact])
        output = self.root / "result.json"
        code = temporal_reference.main(
            ["judge", str(folder), str(self.clip(exact)), "--signal", "sun", "--output", str(output)])
        result = json.loads(output.read_text())
        self.assertEqual((code, result["state"]), (1, "no reference"))
        self.assertNotIn("passed", result)

    def test_ddgi_noise_is_measured_between_resting_instants(self):
        exact = [ramp(i) for i in range(INSTANTS)]
        halves_differ = [value + 0.08 for value in exact]
        self.assertTrue(self.judge(exact, signal="ddgi", second=halves_differ)["passed"])
        noisy = [value + 0.08 * (66 <= i < 96 and i % 2) for i, value in enumerate(exact)]
        self.assertEqual(self.judge(exact, signal="ddgi", mean=noisy)["state"], "no reference")

    def test_view_split(self):
        # The second view of a two-view candidate sees another image; only the frames of view 0 have a reference.
        candidate = [ramp(i) + (i % 2) for i in range(INSTANTS)]
        output = self.root / "result.json"
        code = temporal_reference.main(["judge", str(self.reference()), str(self.clip(candidate)), "--signal", "sun",
                                        "--views", "2", "--output", str(output)])
        self.assertEqual((code, json.loads(output.read_text())["unjudged_views"]), (0, [1]))
        self.assertFalse(self.judge(candidate, views=1)["passed"])

    def test_every_recovery_event_is_judged_once(self):
        result = self.judge(map(ramp, range(INSTANTS)))
        events = [name for segment in result["segments"] for name in segment["regions"]["far"]["metrics"]["recovery_frames"]]
        self.assertEqual(events, [e["name"] for e in PROTOCOL["events"]])

    def test_a_short_clip_is_refused(self):
        with self.assertRaisesRegex(ValueError, "frames 0..159"):
            self.judge(map(ramp, range(INSTANTS - 1)))

    def test_reduce_averages_the_last_repeats_and_deletes_the_raw_frames(self):
        # Two instants; DDGI averages 16 of 64 repeats, the earlier ones are a history that has not settled.
        unsettled = [9] * 48
        raw = self.clip(unsettled + [1] * 4 + [2] * 4 + [3] * 4 + [6] * 4 + unsettled + [5] * 16)
        self.assertEqual(temporal_reference.main(["reduce", str(raw), str(self.root / "out"), "--signal", "ddgi"]), 0)

        def values(name):
            return [pfm.read(self.root / "out" / name / f"frame-{i:06d}.pfm")[2][0] for i in range(2)]

        self.assertEqual(values("mean"), [3, 5])
        self.assertEqual(values("variance"), [3.5, 0])
        self.assertEqual(values("first"), [1.5, 5])
        self.assertEqual(values("second"), [4.5, 5])
        self.assertEqual(list(raw.iterdir()), [])

    def test_a_missing_repeat_is_an_error(self):
        raw = self.clip([1] * 8)
        (raw / "frame-000002.pfm").unlink()
        with self.assertRaisesRegex(ValueError, "missing repeat"):
            temporal_reference.reduce(raw, self.root / "out", repeats=4, last=4)
        self.assertEqual(len(list(raw.iterdir())), 7)

    def test_plan_repeats_only_the_reference(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(temporal_reference.main(["plan", str(self.root), "--app", "/build/phosphor"]), 0)
        lines = iter(printed.getvalue().splitlines())
        self.assertEqual({line.split()[0] for line in printed.getvalue().splitlines()}, {"/build/phosphor"})
        common = shlex.join(PROTOCOL["common"])
        for signal in PROTOCOL["signals"].values():
            raw, candidate, two_views = next(lines), next(lines), next(lines)
            reference = shlex.join(signal["reference"])
            # A filter on one side only would be judged as lag.
            self.assertNotIn("--capture-linear-signal", signal["reference"])
            self.assertIn("--settled-reference 64", raw)
            self.assertIn(reference, raw.split(common)[1])
            interval = int(signal["reference"][signal["reference"].index("--history-reset-every") + 1])
            self.assertEqual(PROTOCOL["repeats"] % interval, 0)
            for line in (candidate, two_views):
                self.assertNotIn("--settled-reference", line)
                self.assertNotIn(reference, line)
            self.assertIn("--temporal-views 2", two_views)
        self.assertEqual(list(lines), [])


if __name__ == "__main__":
    unittest.main()
