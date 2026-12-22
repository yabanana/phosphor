#!/usr/bin/env python3
import array
import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pfm  # noqa: E402
import temporal_reference  # noqa: E402

PROTOCOL = json.loads(temporal_reference.PROTOCOL.read_text())
INSTANTS = PROTOCOL["instants"]


def ramp(instant):
    return instant / INSTANTS


class Clips(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)

    def clip(self, values):
        folder = pathlib.Path(tempfile.mkdtemp(dir=self.root))
        for frame, value in enumerate(values):
            pfm.write(folder / f"frame-{frame:06d}.pfm", 4, 4, array.array("f", [value] * 48))
        return folder

    def judge(self, candidate, views=1):
        reference = self.clip(map(ramp, range(INSTANTS)))
        return temporal_reference.judge(reference, self.clip(candidate), PROTOCOL, "sun", views)

    def test_delayed_clip_fails(self):
        self.assertTrue(self.judge(map(ramp, range(INSTANTS)))["passed"])
        self.assertFalse(self.judge([ramp(max(0, i - 8)) for i in range(INSTANTS)])["passed"])

    def test_view_split(self):
        # The second view of a two-view candidate sees another image; only the frames of view 0 have a reference.
        candidate = [ramp(i) + (i % 2) for i in range(INSTANTS)]
        self.assertTrue(self.judge(candidate, views=2)["passed"])
        self.assertFalse(self.judge(candidate, views=1)["passed"])

    def test_every_recovery_event_is_judged_once(self):
        result = self.judge(map(ramp, range(INSTANTS)))
        events = [name for segment in result["segments"] for name in segment["regions"]["far"]["metrics"]["recovery_frames"]]
        self.assertEqual(events, [e["name"] for e in PROTOCOL["events"]])

    def test_a_short_clip_is_refused(self):
        with self.assertRaisesRegex(ValueError, "frames 0..159"):
            self.judge(map(ramp, range(INSTANTS - 1)))

    def test_reduce_averages_the_last_repeats_and_deletes_the_raw_frames(self):
        # Two instants of six repeats; the first two of each are a history that has not settled.
        raw = self.clip([9, 9, 1, 2, 3, 6, 9, 9, 5, 5, 5, 5])
        temporal_reference.reduce(raw, self.root / "out", repeats=6, last=4)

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
            self.assertEqual(temporal_reference.main(["plan", str(self.root)]), 0)
        lines = printed.getvalue().splitlines()
        self.assertEqual(len(lines), 3 * len(PROTOCOL["signals"]))
        self.assertEqual(sum("--settled-reference 64" in line for line in lines), len(PROTOCOL["signals"]))


if __name__ == "__main__":
    unittest.main()
