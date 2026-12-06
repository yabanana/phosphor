#!/usr/bin/env python3
"""Tests for tools/f16_activation_allocations.py (F16 ticket 22, box "GPU allocations during measured frames").  No GPU.

The fixture lines are the ones the final battery's activation rigs printed (`activation-hitch`: frames 149 / 151, 30 + 1 allocations,
held-frames 2; `activation-hitch@declared`: no activation line, 0 allocations; 6.22c.d1: the declared rig with --warmup 0, 15 allocations
counted from frame 0), so the parser is tested against the engine's real format."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_activation_allocations as allocs  # noqa: E402

TOOL = HERE / "f16_activation_allocations.py"
NOISE = "[INFO] [2026-12-06 14:40:11] pipeline_cache.cpp:508: Pipeline requested: Transparency resolve (key d03b6b5263dfdbb2)\n"


def gate(held=2, applies=1, total=31):
    return (f"TRANSPARENCY-GATE held-frames {held} | applies {applies} | applied-absent-frames 0 | uncovered-blend-frames 0 | "
            f"activation-allocations {total}\n")


def activation(frame, count, measured=1):
    return f"TRANSPARENCY-ACTIVATION frame {frame} | allocations {count} | measured {measured}\n"


def runtime_log(lines=((149, 30, 1), (151, 1, 1)), gate_line=None, tail="EXIT 0\n"):
    text = NOISE + "".join(activation(*line) for line in lines) + "BENCH Transparency validation: activation-toggle | 600 frames\n"
    total = sum(count for _, count, _ in lines)
    return text + (gate(total=total) if gate_line is None else gate_line) + tail


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def files(self, log, allocations, name="run"):
        log_path, report_path = self.dir / f"{name}.log", self.dir / f"{name}.json"
        log_path.write_text(log)
        report_path.write_text(json.dumps({"gpu_allocations": allocations}))
        return report_path, log_path

    def cli(self, mode, log, allocations, *extra, name="run"):
        report, path = self.files(log, allocations, name)
        done = subprocess.run([sys.executable, "-I", str(TOOL), mode, "--report", str(report), "--log", str(path), *extra],
                              capture_output=True, text=True, timeout=60)
        return done.returncode, done.stdout + done.stderr


class RuntimeCase(Base):
    ARGS = ("--warmup", "120", "--toggle-every", "150")

    def test_the_final_batterys_run_is_met_and_listed_with_frame_indices(self):
        rc, text = self.cli("runtime", runtime_log(), 31, *self.ARGS)
        self.assertEqual(rc, 0, text)
        self.assertIn("TRANSPARENCY-ACTIVATION frame 149 (measured index 29) | allocations 30 | measured 1", text)
        self.assertIn("TRANSPARENCY-ACTIVATION frame 151 (measured index 31) | allocations 1 | measured 1", text)
        self.assertIn("first activation window: produced frames [149, 151]", text)
        self.assertTrue(text.rstrip().endswith("met"))

    def test_an_allocation_at_a_later_edit_is_not_met(self):
        # the second BLEND edit (frame 449) allocating: "only at the first activation" fails
        log = runtime_log(lines=((149, 30, 1), (151, 1, 1), (449, 2, 1)))
        rc, text = self.cli("runtime", log, 33, *self.ARGS)
        self.assertEqual(rc, 1, text)
        self.assertIn("outside the first activation [149, 151]", text)
        self.assertIn("frame 449 (2)", text)

    def test_the_opaque_edit_allocating_is_not_met_either(self):
        rc, text = self.cli("runtime", runtime_log(lines=((149, 30, 1), (299, 1, 1))), 31, *self.ARGS)
        self.assertEqual(rc, 1, text)
        self.assertIn("frame 299 (1)", text)

    def test_an_unlisted_allocation_is_not_met(self):
        # the report counts 32, the lines list 31: one allocation of a measured frame has no frame index
        rc, text = self.cli("runtime", runtime_log(), 32, *self.ARGS)
        self.assertEqual(rc, 1, text)
        self.assertIn("gpu_allocations 32 differs from the sum of the measured activation lines 31", text)

    def test_no_measured_line_means_the_activation_was_not_exercised(self):
        rc, text = self.cli("runtime", runtime_log(lines=((90, 21, 0),)), 0, *self.ARGS)
        self.assertEqual(rc, 1, text)
        self.assertIn("no measured activation line", text)

    def test_a_warmup_allocation_is_listed_but_not_judged_as_measured(self):
        rc, text = self.cli("runtime", runtime_log(lines=((90, 21, 0), (149, 30, 1), (151, 1, 1))), 31, *self.ARGS)
        self.assertEqual(rc, 0, text)
        self.assertIn("(measured index -30) | allocations 21 | measured 0", text)

    def test_the_gate_lines_own_sum_must_agree(self):
        bad = runtime_log(gate_line=gate(total=40))
        rc, text = self.cli("runtime", bad, 31, *self.ARGS)
        self.assertEqual(rc, 1, text)
        self.assertIn("activation-allocations 40 differs from the sum of every activation line 31", text)

    def test_held_frames_widen_the_first_activation_window(self):
        late = runtime_log(lines=((149, 30, 1), (153, 1, 1)), gate_line=gate(held=4, total=31))
        self.assertEqual(self.cli("runtime", late, 31, *self.ARGS)[0], 0)
        self.assertEqual(self.cli("runtime", runtime_log(lines=((149, 30, 1), (153, 1, 1)), gate_line=gate(held=2, total=31)), 31,
                                  *self.ARGS, name="narrow")[0], 1)

    def test_a_run_without_a_gate_line_has_a_window_of_one_frame(self):
        log = NOISE + activation(149, 31) + "EXIT 0\n"
        self.assertEqual(self.cli("runtime", log, 31, *self.ARGS)[0], 0)

    def test_first_toggle_frame(self):
        self.assertEqual(allocs.first_toggle_frame(120, 150), 149)
        self.assertEqual(allocs.first_toggle_frame(120, 20), 139)    # k = 7: 7 * 20 - 1
        self.assertEqual(allocs.first_toggle_frame(149, 150), 149)
        self.assertEqual(allocs.first_toggle_frame(150, 150), 299)
        self.assertEqual(allocs.first_toggle_frame(0, 1), 0)


class DeclaredCase(Base):
    def test_zero_allocations_and_no_measured_line_is_met(self):
        rc, text = self.cli("declared", NOISE + "EXIT 0\n", 0, "--warmup", "120")
        self.assertEqual(rc, 0, text)
        self.assertIn("no TRANSPARENCY-ACTIVATION line", text)

    def test_a_warmup_listed_allocation_is_allowed(self):
        rc, text = self.cli("declared", NOISE + activation(40, 3, 0) + "EXIT 0\n", 0, "--warmup", "120")
        self.assertEqual(rc, 0, text)
        self.assertIn("(measured index -80) | allocations 3 | measured 0", text)

    def test_negative_control_warmup_zero_counts_the_first_frames_and_is_not_met(self):
        # 6.22c.d1: the declared rig, 8 frames, --warmup 0: the report says 15 allocations
        rc, text = self.cli("declared", NOISE + "EXIT 0\n", 15, "--warmup", "0")
        self.assertEqual(rc, 1, text)
        self.assertIn("gpu_allocations 15, expected 0 on the declared rig", text)

    def test_the_log_is_optional_on_the_declared_rig_and_only_the_report_is_judged(self):
        report, _ = self.files(NOISE + "EXIT 0\n", 15)
        done = subprocess.run([sys.executable, "-I", str(TOOL), "declared", "--report", str(report), "--warmup", "0"],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn("not met: gpu_allocations 15, expected 0", done.stdout)
        report, _ = self.files(NOISE + "EXIT 0\n", 0, name="zero")
        done = subprocess.run([sys.executable, "-I", str(TOOL), "declared", "--report", str(report)], capture_output=True, text=True,
                              timeout=60)
        self.assertEqual(done.returncode, 0, done.stdout)

    def test_the_runtime_judge_fails_on_a_run_that_never_activated(self):
        # the on-device control of the battery step: the declared rig's own log and report fed to the runtime judgement
        rc, text = self.cli("runtime", NOISE + "EXIT 0\n", 0, "--warmup", "120", "--toggle-every", "20")
        self.assertEqual(rc, 1, text)
        self.assertIn("not met: no measured activation line", text)

    def test_a_measured_activation_line_is_not_met(self):
        rc, text = self.cli("declared", NOISE + activation(139, 2) + "EXIT 0\n", 2, "--warmup", "120")
        self.assertEqual(rc, 1, text)
        self.assertIn("measured activation line(s) on the declared rig: frame 139 (2)", text)

    def test_held_frames_on_the_declared_rig_are_not_met(self):
        rc, text = self.cli("declared", NOISE + gate(held=1, applies=0, total=0) + "EXIT 0\n", 0, "--warmup", "120")
        self.assertEqual(rc, 1, text)
        self.assertIn("held-frames 1", text)


class InvalidInputs(Base):
    def test_a_log_without_the_exit_marker_is_invalid(self):
        for tail in ("", "EXIT 1\n", "EXIT 0 (killed)\n"):
            rc, text = self.cli("declared", NOISE + tail, 0, "--warmup", "120")
            self.assertEqual(rc, 3, (tail, text))
            self.assertIn("EXIT 0 marker", text)

    def test_an_unreadable_report_or_log_is_invalid(self):
        rc, text = self.cli("declared", NOISE + "EXIT 0\n", 0, "--warmup", "120")
        self.assertEqual(rc, 0)
        bad = self.dir / "bad.json"
        bad.write_text("{not json")
        done = subprocess.run([sys.executable, "-I", str(TOOL), "declared", "--report", str(bad), "--log", str(self.dir / "run.log")],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 3, done.stdout)
        done = subprocess.run([sys.executable, "-I", str(TOOL), "declared", "--report", str(self.dir / "run.json"),
                               "--log", str(self.dir / "absent.log")], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 3)

    def test_a_non_integer_allocation_count_is_invalid(self):
        report, log = self.files(NOISE + "EXIT 0\n", 0)
        report.write_text(json.dumps({"gpu_allocations": "0"}))
        done = subprocess.run([sys.executable, "-I", str(TOOL), "declared", "--report", str(report), "--log", str(log)],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 3, done.stdout)

    def test_usage_errors_exit_2(self):
        report, log = self.files(NOISE + "EXIT 0\n", 0)
        for args in (["runtime", "--report", str(report), "--log", str(log)],       # runtime needs --toggle-every
                     ["runtime", "--report", str(report), "--toggle-every", "150"],  # runtime needs the log
                     ["declared"],                                                    # --report missing
                     ["nonsense", "--report", str(report), "--log", str(log)],
                     ["declared", "--report", str(report), "--log", str(log), "--warmup", "-1"]):
            done = subprocess.run([sys.executable, "-I", str(TOOL), *args], capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 2, (args, done.stdout, done.stderr))


if __name__ == "__main__":
    unittest.main()
