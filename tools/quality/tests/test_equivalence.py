"""Offline checks with the renderer's report and synthetic run_checked records."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

import equivalence

DATA = Path(__file__).resolve().parents[2] / "testdata"


class Equivalence(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.a, self.b = (Path(folder.name) / side for side in ("base", "candidate"))
        self.a.mkdir()
        self.b.mkdir()
        self.parser = argparse.ArgumentParser()
        equivalence.add_arguments(self.parser)

    def compare(self, *options, name="", status="pass", reason=""):
        args = self.parser.parse_args(["--before", str(self.a / name), "--after", str(self.b / name), *options])
        result = equivalence.run(args)
        details = json.dumps(result, allow_nan=False)
        self.assertEqual(result["status"], status, details)
        if reason:
            self.assertIn(reason, str(result["findings"]))
        return result

    def reports(self):
        data = (DATA / "report_v6.json").read_text()
        for folder in (self.a, self.b):
            (folder / "report.json").write_text(data)
        return json.loads(data)

    def test_exact_discrete_and_float_boundaries(self):
        report = self.reports()
        field = "meshlets.drawn_a.p50"
        report["meshlets"]["drawn_a"]["p50"] += 0.125
        (self.b / "report.json").write_text(json.dumps(report))
        self.compare("--field", field, status="fail", reason=field)
        self.compare("--field", field + "=0.125", name="report.json")
        self.compare("--field", field + "=0.124", status="fail", reason=field)
        self.compare("--field", "meshlets.unknown", status="incomplete", reason="meshlets.unknown")
        self.compare("--field", "meshlets.path=1", status="incomplete")
        self.compare("--field", "gpu_ms.p50=nan", status="incomplete")

    def test_timing_is_not_a_verdict(self):
        report = self.reports()
        report["frame_ms"]["p99"] = 10.1
        (self.b / "report.json").write_text(json.dumps(report))
        result = self.compare()
        self.assertEqual(result["performance"], "not_assessed")

    def test_mismatched_fallback_and_invalid_evidence(self):
        report = self.reports()
        path = self.b / "report.json"
        report["hardware"]["effective_capabilities"] = "apple10"
        path.write_text(json.dumps(report))
        self.compare(status="incomplete", reason="effective_capabilities")
        report = self.reports()
        for frames in (0, True, float("nan")):
            report["frames"] = frames
            path.write_text(json.dumps(report))
            self.compare(status="incomplete")
        path.write_text("{}")
        self.compare(status="incomplete")
        path.unlink()
        self.compare(status="incomplete")

    def test_common_errors_are_not_a_match(self):
        report = self.reports()
        report["meshlets"]["check_failures"] = 1
        for folder in (self.a, self.b):
            (folder / "report.json").write_text(json.dumps(report))
        self.compare(status="fail", reason="meshlets.check_failures")

    def test_equal_failures_do_not_mask_disabled_checks_or_effects(self):
        baseline = self.reports()
        baseline["meshlets"]["checks"] = 300
        baseline.update(rendering=dict(post=True, specular_ms=True, guide_checks=300),
                        particles=dict(effective=True), decals=dict(effective=True),
                        transparency=dict(pass_present=True), lighting=dict(checks=300))
        for folder in (self.a, self.b):
            (folder / "report.json").write_text(json.dumps(baseline))
        self.compare()
        for key in ("meshlets.checks", "lighting.checks", "rendering.post", "rendering.specular_ms",
                    "rendering.guide_checks", "particles.effective", "decals.effective", "transparency.pass_present"):
            with self.subTest(key=key):
                section, field = key.split(".")
                report = json.loads((self.a / "report.json").read_text())
                report[section][field] = 0 if field.endswith("checks") else False
                (self.b / "report.json").write_text(json.dumps(report))
                self.compare(status="incomplete", reason=key)

    def test_aliases_are_not_independent_evidence(self):
        self.reports()
        self.compare("--after", str(self.a / "report.json"), status="incomplete", reason="distinct")
        (self.b / "report.json").unlink()
        (self.b / "report.json").hardlink_to(self.a / "report.json")
        self.compare(status="incomplete", reason="distinct")
        (self.b / "report.json").unlink()
        self.reports()
        Image.new("RGB", (1, 1)).save(self.a / "capture.png")
        (self.b / "capture.png").hardlink_to(self.a / "capture.png")
        self.compare(status="incomplete", reason="distinct")
        for folder in (self.a, self.b):
            (folder / "capture.png").unlink()
        self.records()
        self.compare("--after", str(self.a / "record.json"), status="incomplete", reason="distinct")

    def records(self):
        self.reports()
        record = dict(schema="f16-run-record/1", passed=True, failures=[], returncode=0, signal=None,
                      exit_marker=0, expected_exit=0, timed_out=False, tracked_patch_sha256="0" * 64,
                      fingerprint={"cpu": "Apple M5 Max", "macos_version": "27.3"},
                      env_delta={}, collected=["report.json"])
        for folder, digit in ((self.a, "a"), (self.b, "b")):
            record["command"] = ["./phosphor", "--frames", "300", "--report", str(folder / "report.json")]
            record["commit"] = digit * 40
            record["binary_sha256"] = digit * 64
            (folder / "record.json").write_text(json.dumps(record))
            (folder / "log.txt").write_text("PASS\nEXIT 0\n")
        return record

    def test_record_revisions_process_and_protocol(self):
        record = self.records()
        result = self.compare()
        for digit in "ab":
            self.assertIn(digit * 40, json.dumps(result))
        path = self.b / "record.json"
        record["command"].append("--debug-async-compute")
        path.write_text(json.dumps(record))
        self.compare(status="incomplete", reason="command")
        crash = dict(record, passed=False, failures=["process exit -11, expected 0"],
                     returncode=-11, signal=11, exit_marker=None)
        path.write_text(json.dumps(crash))
        (self.b / "report.json").unlink()
        self.compare(status="fail", reason="returncode")
        record["signal"] = 9
        path.write_text(json.dumps(record))
        self.compare(status="fail", reason="signal")

    def test_png_difference_in_middle_frame(self):
        for folder in (self.a, self.b):
            for i in range(3):
                Image.new("RGB", (2, 1)).save(folder / f"frame-{i:06}.png")
        path = self.b / "frame-000001.png"
        changed = Image.new("RGB", (2, 1))
        changed.putpixel((1, 0), (0, 0, 2))
        changed.save(path)
        result = self.compare("--pixel-tolerance", "1", status="fail", reason=path.name)
        self.assertEqual(result["metrics"]["different_pixels"], 1)
        self.compare("--pixel-tolerance", "2")
        self.compare("--pixel-tolerance", "2", name=path.name)
        Image.new("RGB", (1, 2)).save(path)
        self.compare(status="incomplete")
        path.unlink()
        self.compare(status="incomplete", reason=path.name)

    def recorded_sequence(self):
        self.records()
        for folder in (self.a, self.b):
            report_path = folder / "report.json"
            report = dict(json.loads(report_path.read_text()), width=1, height=1)
            report_path.write_text(json.dumps(report))
            path = folder / "record.json"
            record = json.loads(path.read_text())
            record["command"] += ["--capture-sequence", str(folder), "--warmup", "0", "--capture-every", "150"]
            path.write_text(json.dumps(record))
            for i in [0, 150]:
                frame = folder / f"frame-{i:06}.png"
                Image.new("RGB", (1, 1)).save(frame)
                data = dict(frame=i, submitted_frame=i, reference_samples=1, view=0, camera_cut=False,
                            history_reset=False, input_width=1, input_height=1, jitter=[0, 0])
                frame.with_suffix(".json").write_text(json.dumps(data))

    def test_recorded_size_must_match_each_frame(self):
        self.recorded_sequence()
        for folder in (self.a, self.b):
            Image.new("RGB", (2, 1)).save(folder / "frame-000000.png")
        self.compare(status="incomplete", reason="dimensions")

    def test_sequence_requires_the_recorded_sample_count(self):
        self.recorded_sequence()
        for folder in (self.a, self.b):
            path = folder / "frame-000000.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text()), reference_samples=2, submitted_frame=1)))
        self.compare(status="incomplete", reason="reference_samples")

    def test_equal_but_wrong_view_is_not_a_pass(self):
        self.recorded_sequence()
        for folder in (self.a, self.b):
            path = folder / "frame-000150.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text()), view=1)))
        self.compare(status="incomplete", reason="temporal view")

    def test_recorded_sequence_missing_the_same_frame_on_both_sides(self):
        self.recorded_sequence()
        self.compare()
        self.assertEqual(equivalence.validate_run(self.a, require_images=True)["images"], 2)
        for folder in (self.a, self.b):
            (folder / "frame-000150.png").unlink()
        self.compare(status="incomplete", reason="Expected 2 captures")

    def test_run_outside_a_named_preset(self):
        for preset, status in (("", "pass"), (0, "incomplete"), (None, "incomplete")):
            report = self.reports()
            report["hardware"]["preset"] = preset
            for folder in (self.a, self.b):
                (folder / "report.json").write_text(json.dumps(report))
            self.compare(status=status, reason="hardware.preset" if status != "pass" else "")
        report["hardware"].update(preset="", physical_family="")
        for folder in (self.a, self.b):
            (folder / "report.json").write_text(json.dumps(report))
        self.compare(status="incomplete", reason="hardware.physical_family")

    def test_single_run_validation(self):
        self.reports()
        with self.assertRaises(ValueError):
            equivalence.validate_run(self.a)
        self.records()
        evidence = equivalence.validate_run(self.a)
        self.assertEqual(evidence["context"]["frames"], 300)
        with self.assertRaises(ValueError):
            equivalence.validate_run(self.a, require_images=True)
        path = self.a / "record.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), returncode=1)))
        with self.assertRaises(equivalence.Failure):
            equivalence.validate_run(self.a)

    def test_shared_invalid_frame_metadata_is_insufficient(self):
        metadata = dict(frame=2, submitted_frame=47, reference_samples=16, view=0, camera_cut=False,
                        history_reset=False, input_width=1, input_height=1, jitter=[0, 0])
        for folder in (self.a, self.b):
            Image.new("RGB", (1, 1)).save(folder / "frame-000002.png")
            (folder / "frame-000002.json").write_text(json.dumps(metadata))
        self.compare()
        for key, bad in (("submitted_frame", 2), ("reference_samples", 0), ("input_width", -1), ("input_height", 0)):
            with self.subTest(field=key):
                for folder in (self.a, self.b):
                    (folder / "frame-000002.json").write_text(json.dumps({**metadata, key: bad}))
                self.compare(status="incomplete", reason=key)

    def test_missing_provenance_and_log(self):
        record = self.records()
        del record["binary_sha256"]
        (self.b / "record.json").write_text(json.dumps(record))
        self.compare(status="incomplete", reason="binary_sha256")
        self.records()
        (self.a / "log.txt").write_text("PASS")
        self.compare(status="incomplete", reason="EXIT")

    def test_equal_pixels_cannot_hide_a_changed_history(self):
        frame = "frame-000001"
        for folder in (self.a, self.b):
            Image.new("RGBA", (1, 1)).save(folder / (frame + ".png"))
            sidecar = dict(frame=1, submitted_frame=1, reference_samples=1, view=0, camera_cut=False,
                           history_reset=folder == self.b, input_width=1, input_height=1, jitter=[0, 0])
            (folder / (frame + ".json")).write_text(json.dumps(sidecar))
        self.compare(status="fail", reason="history_reset")
        (self.b / (frame + ".json")).unlink()
        self.compare(status="incomplete")

    def test_no_vacuous_comparisons(self):
        self.compare(status="incomplete")
        self.reports()
        self.compare("--pixel-tolerance", "1", status="incomplete")
        self.b = self.a
        self.compare(status="incomplete")
