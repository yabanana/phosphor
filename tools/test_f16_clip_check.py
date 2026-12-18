#!/usr/bin/env python3
"""F16 ticket 04: tests of tools/f16_clip_check.py (no GPU: synthetic PFM sequences, a fake capture, a one-group registry)."""
import contextlib
import copy
import io
import math
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f13_f14_check  # noqa: E402
import f16_clip_check  # noqa: E402

WIDTH, HEIGHT, FRAMES = 48, 32, 16


def square_frame(frame):
    """A 8x8 bright square on a dark background; its centre follows an accelerating path (a sine), so the reference has acceleration."""
    cx = 24.0 + 10.0 * math.sin(0.55 * frame)
    x0 = int(round(cx)) - 4
    rows = []
    for y in range(HEIGHT):
        row = []
        for x in range(WIDTH):
            inside = x0 <= x < x0 + 8 and 12 <= y < 20
            row += [1.0 if inside else 0.125] * 3
        rows.append(row)
    return rows


def write_pfm(path, rows):
    """Little-endian RGB float32 PFM, rows bottom-up (the format temporal_light_metrics.read_pfm reads)."""
    body = b"".join(struct.pack(f"<{len(row)}f", *row) for row in reversed(rows))
    pathlib.Path(path).write_bytes(f"PF\n{WIDTH} {HEIGHT}\n-1.0\n".encode() + body)


def write_clip(folder, frames=FRAMES):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for frame in range(frames):
        write_pfm(folder / f"frame-{frame:06d}.pfm", square_frame(frame))


def square_config():
    return f16_clip_check.make_config([f16_clip_check.make_roi("square", 1.0, normalized=[0.0, 0.0, 1.0, 1.0])])


class Thresholds(unittest.TestCase):
    def test_thresholds_are_the_object_of_f13_f14_check(self):
        self.assertIs(f16_clip_check.THRESHOLDS, f13_f14_check.THRESHOLDS)  # identity, not an equal copy

    def test_rois_take_their_thresholds_from_that_object_and_cannot_loosen_them(self):
        roi = square_config()["rois"][0]
        for field in f16_clip_check.THRESHOLD_FIELDS:
            self.assertEqual(roi["thresholds"][field], f13_f14_check.THRESHOLDS[field])
        loosened = copy.deepcopy(square_config())
        loosened["rois"][0]["thresholds"]["linear_rmse_p95_max"] = f13_f14_check.THRESHOLDS["linear_rmse_p95_max"] * 2
        with self.assertRaises(ValueError):
            f16_clip_check.enforce_thresholds(loosened)
        tighter = copy.deepcopy(square_config())
        tighter["rois"][0]["thresholds"]["linear_rmse_p95_max"] = 0.01
        f16_clip_check.enforce_thresholds(tighter)

    def test_the_registry_holds_the_merged_groups(self):
        self.assertEqual(sorted(f16_clip_check.CLIP_GROUPS), ["blend", "blend-fog", "blend-fog-seeds-0", "blend-fog-seeds-1", "blend-fog-seeds-2", "blend-fog-seeds-3", "blend-lag", "blend-seeds-0", "blend-seeds-1", "blend-seeds-2", "blend-seeds-3", "decal", "decal-seeds-0", "decal-seeds-1", "glass", "glass-fog", "glass-fog-seeds-0", "glass-fog-seeds-1", "glass-fog-seeds-2", "glass-fog-seeds-3", "glass-lag", "glass-seeds-0", "glass-seeds-1", "glass-seeds-2", "glass-seeds-3", "particles", "particles-seeds-0", "particles-seeds-1"])  # F16 tickets 42 (brief 42b; F16_CLIP_DECAL_SEEDS unset), 20b (brief 20b1), 26b and 35b (brief 35b1)


class Judge(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-clip-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        write_clip(self.tmp / "control" / "linear")

    def test_the_sequence_against_itself_passes_every_gate(self):
        result = f16_clip_check.evaluate(self.tmp / "control" / "linear", self.tmp / "control" / "linear", square_config())
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["frame_count"], FRAMES)
        for roi in result["rois"].values():
            self.assertTrue(all(roi["checks"].values()), roi)
            self.assertTrue(roi["checks"]["dynamic_sensitivity"])  # the clip moves: a static clip could not fail the ghost gate

    def test_the_same_sequence_lagged_by_one_frame_exceeds_the_ghost_fraction_bound(self):
        # Negative control: the stale_clip pattern, delay 1.
        result = f16_clip_check.stale_clip(self.tmp / "control" / "linear", self.tmp / "control" / "linear", square_config(), 1)
        self.assertFalse(result["passed"], result)
        row = result["rois"]["square"]
        self.assertFalse(row["checks"]["ghost_support"], row)
        self.assertGreater(row["metrics"]["error_change_ghost_fraction"], f13_f14_check.THRESHOLDS["support_ghost_fraction_max"])
        self.assertEqual(result["delay_frames"], 1)

    def test_a_delay_of_zero_or_a_clip_length_is_refused(self):
        for delay in (0, FRAMES):
            with self.assertRaises(ValueError):
                f16_clip_check.stale_clip(self.tmp / "control" / "linear", self.tmp / "control" / "linear", square_config(), delay)

    def test_a_noisy_candidate_fails_the_error_gate(self):
        noisy = self.tmp / "noisy" / "linear"
        noisy.mkdir(parents=True)
        for frame in range(FRAMES):
            rows = square_frame(frame)
            write_pfm(noisy / f"frame-{frame:06d}.pfm", [[v + (0.5 if (x + frame) % 3 == 0 else 0.0) for x, v in enumerate(row)] for row in rows])
        result = f16_clip_check.evaluate(self.tmp / "control" / "linear", noisy, square_config())
        self.assertFalse(result["passed"])

    def test_mismatched_frame_sets_are_refused(self):
        write_clip(self.tmp / "short" / "linear", frames=FRAMES - 1)
        with self.assertRaises(ValueError):
            f16_clip_check.evaluate(self.tmp / "control" / "linear", self.tmp / "short" / "linear", square_config())


def group(root_cases):
    return f16_clip_check.ClipGroup(name="g", owner="20b", cases=root_cases, config=square_config, control="control",
                                    candidates=("candidate",), negative_delay=1)


class Runner(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-clip-run-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        (self.tmp / "ps.txt").write_text("")
        self.binary = self.tmp / "phosphor"
        self.binary.write_text("#!/bin/sh\n")
        env = mock.patch.dict(os.environ, {"F16_GPU_LOCK_FILE": str(self.tmp / "gpu.lock"), "F16_GPU_LOCK_PS_FILE": str(self.tmp / "ps.txt"),
                                           "F16_GPU_LOCK_POLL": "0.01"})
        env.start()
        self.addCleanup(env.stop)
        # Closure attempt 7 (WP D1, device run of 10.10): these cases test a process that holds no GPU lock yet; the battery runs
        # f6_check's ctest inside its weight-2 GPU hold, whose F16_HEAVY_LOCK_WEIGHT=2 makes the tools (rightly) skip their own lock.
        os.environ.pop("F16_HEAVY_LOCK_WEIGHT", None)
        self.counter = 0

    def cases(self, out, binary):
        return [{"name": name, "folder": str(out / "g" / name), "env": {}, "command": [str(binary), "--case", name]} for name in ("control", "candidate")]

    def main(self, *args, groups=None, fake=None, out=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        self.counter += 1
        out = out or self.tmp / f"out{self.counter}"
        self.last_out = out

        def default_fake(command, log, timeout, env=None):
            folder = pathlib.Path(log).parent
            write_clip(folder / "linear")
            pathlib.Path(log).write_text("PIPELINES requests 3 | fallbacks 0 (draws 0)\nEXIT 0\n")
            return {"passed": True, "failures": []}

        with mock.patch.object(f16_clip_check, "capture", fake or default_fake), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = f16_clip_check.main(["--binary", str(self.binary), "--out", str(out), *args],
                                           groups={"g": group(self.cases)} if groups is None else groups)
            except SystemExit as exit_:
                code = exit_.code
        self.stdout, self.stderr = stdout.getvalue(), stderr.getvalue()
        return code

    def test_the_empty_registry_plans_and_evaluates_without_a_process(self):
        self.assertEqual(self.main(groups={}), 0)
        self.assertIn("none registered", self.stdout)
        self.assertEqual(self.main("--evaluate", groups={}), 0)
        self.assertEqual(self.main("--run", groups={}), 0)

    def test_plan_lists_the_commands_and_runs_nothing(self):
        self.assertEqual(self.main(), 0)
        self.assertIn("--case candidate", self.stdout)
        self.assertTrue((self.last_out / "plan.json").is_file())
        self.assertFalse((self.last_out / "g" / "control").exists())

    def test_a_run_judges_the_candidate_and_confirms_the_negative_control(self):
        out = self.tmp / "kept"
        self.assertEqual(self.main("--run", out=out), 0, self.stdout + self.stderr)
        self.assertIn("CLIPS_PASS", self.stdout)
        self.assertEqual(self.main("--evaluate", out=out), 0)  # the same folder, no GPU process
        self.assertEqual(self.main("--evaluate"), 6)           # a folder without captures: an invalid capture set, as f16_check (not 2)

    def test_a_negative_control_that_passes_exits_3(self):
        # A static clip never moves: the lagged control cannot fail the ghost bound, so the fixture is non-discriminating.
        def static_fake(command, log, timeout, env=None):
            folder = pathlib.Path(log).parent
            (folder / "linear").mkdir(parents=True, exist_ok=True)
            for frame in range(FRAMES):
                write_pfm(folder / "linear" / f"frame-{frame:06d}.pfm", [[0.5] * (WIDTH * 3) for _ in range(HEIGHT)])
            pathlib.Path(log).write_text("PIPELINES requests 3 | fallbacks 0 (draws 0)\nEXIT 0\n")
            return {"passed": True, "failures": []}
        self.assertEqual(self.main("--run", fake=static_fake), 3)

    def test_a_capture_with_fallback_draws_exits_6(self):
        def fallback_fake(command, log, timeout, env=None):
            pathlib.Path(log).write_text("PIPELINES requests 3 | fallbacks 2 (draws 5)\nEXIT 0\n")
            return {"passed": True, "failures": []}
        self.assertEqual(self.main("--run", fake=fallback_fake), 6)

    def test_a_failed_capture_exits_6(self):
        def failing(command, log, timeout, env=None):
            pathlib.Path(log).write_text("EXIT 1\n")
            return {"passed": False, "failures": ["process exit 1, expected 0"]}
        self.assertEqual(self.main("--run", fake=failing), 6)

    def test_a_held_lock_exits_4(self):
        import fcntl
        with open(self.tmp / "gpu.lock", "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self.assertEqual(self.main("--run"), 4)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def test_an_unknown_group_is_a_usage_error(self):
        self.assertEqual(self.main("--only", "nope"), 2)

    def test_a_loosened_group_configuration_is_a_usage_error(self):
        def loose():
            config = square_config()
            config["rois"][0]["thresholds"]["linear_rmse_max"] = 1.0
            return config
        bad = f16_clip_check.ClipGroup(name="g", owner="20b", cases=self.cases, config=loose, control="control", candidates=("candidate",))
        self.assertEqual(self.main("--run", groups={"g": bad}), 2)


def noisy_clip(folder, sign, amplitude, frames=FRAMES):
    """The square clip plus a deterministic +-amplitude pattern (`sign` flips it): noise of a control half or of a candidate."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for frame in range(frames):
        rows = [[v + sign * amplitude * (1 if (x + y + frame) % 2 == 0 else -1) for x, v in enumerate(row)]
                for y, row in enumerate(square_frame(frame))]
        write_pfm(folder / f"frame-{frame:06d}.pfm", rows)


def converged_group(cases):
    return f16_clip_check.ClipGroup(name="g", owner="20b", cases=cases, config=square_config, control="control", candidates=("candidate",),
                                    control_seeds=2)


class ConvergedControl(unittest.TestCase):
    """Item 21: the control-noise-corrected judge of F15 ticket 13 (control halves A / B, scaled gates, the self-test)."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-clip-control-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.group_dir = self.tmp / "g"

    def clips(self, half_amplitude):
        noisy_clip(self.group_dir / "control-A" / "linear", +1, half_amplitude)
        noisy_clip(self.group_dir / "control-B" / "linear", -1, half_amplitude)
        write_clip(self.group_dir / "control" / "linear")  # the mean of A and B is the clean square
        noisy_clip(self.group_dir / "candidate" / "linear", +1, 0.002)

    def test_a_candidate_within_the_controls_own_noise_passes(self):
        self.clips(0.001)
        entry = f16_clip_check.evaluate_group(converged_group(lambda out, binary: []), self.tmp)
        self.assertTrue(entry["control_self_test"]["converged"], entry["control_self_test"])
        self.assertTrue(entry["candidates"]["candidate"]["passed"], entry["candidates"])
        self.assertTrue(entry["negative"]["fails_ghost"])  # the lagged sequence still exceeds the ghost bound
        self.assertEqual(f16_clip_check.verdict([entry])[1], 0)

    def test_the_self_test_gates_are_the_f13_gates_scaled_by_one_third(self):
        config = f16_clip_check.scaled_config(square_config(), f16_clip_check.CONTROL_FRACTION)
        for field in f16_clip_check.CONTROL_GATE_FIELDS:
            self.assertAlmostEqual(config["rois"][0]["thresholds"][field], f13_f14_check.THRESHOLDS[field] / 3.0)
        self.assertEqual(config["rois"][0]["thresholds"]["support_ghost_fraction_max"], f13_f14_check.THRESHOLDS["support_ghost_fraction_max"])

    def test_halves_that_disagree_refuse_the_judgement(self):
        self.clips(0.4)
        entry = f16_clip_check.evaluate_group(converged_group(lambda out, binary: []), self.tmp)
        self.assertFalse(entry["control_self_test"]["converged"])
        self.assertEqual(entry["candidates"], {})
        self.assertEqual(f16_clip_check.verdict([entry]), ("CONTROL_NOT_CONVERGED", 3))

    def test_seeds_are_folded_into_two_halves_and_the_means_written(self):
        for k in range(4):
            noisy_clip(self.group_dir / f"seed-{k}" / "linear", +1 if k % 2 == 0 else -1, 0.001)
        for index in range(4):
            f16_clip_check.fold_seed(self.group_dir, f"seed-{index}", index, FRAMES)
        self.assertFalse(list((self.group_dir / "seed-0" / "linear").glob("frame-*.pfm")))  # the frames are deleted after folding
        state = f16_clip_check.write_control(self.group_dir, "control")
        self.assertEqual((state["A"], state["B"]), (2, 2))
        for name in ("control", "control-A", "control-B"):
            self.assertEqual(len(list((self.group_dir / name / "linear").glob("frame-*.pfm"))), FRAMES)
        mean = f16_clip_check.read_pfm(self.group_dir / "control" / "linear" / "frame-000003.pfm")
        clean = f16_clip_check.read_pfm(self.group_dir / "control-A" / "linear" / "frame-000003.pfm")
        self.assertEqual(len(mean.rgb), len(clean.rgb))
        self.assertTrue(f16_clip_check.control_self_test(self.group_dir, "control", square_config())["converged"])

    def test_an_odd_number_of_seeds_is_refused(self):
        noisy_clip(self.group_dir / "seed-0" / "linear", +1, 0.001)
        f16_clip_check.fold_seed(self.group_dir, "seed-0", 0, FRAMES)
        with self.assertRaises(f16_clip_check.CaptureFailed):
            f16_clip_check.write_control(self.group_dir, "control")


if __name__ == "__main__":
    unittest.main(verbosity=1)
