#!/usr/bin/env python3
"""perf_record.sh and bench_all.sh on fabricated reports: a null metric is refused, an absent one is not.

The application is a shell stub that copies one report per run; git and the machine probes are stubs too,
so nothing touches the GPU or the repository.
"""
import csv
import itertools
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
STUBS = {
    "git": 'case "$*" in "rev-parse --show-toplevel") echo "$ROOT";; '
           '"rev-parse --short HEAD") echo abc1234;; log*) echo 0;; esac',
    "sysctl": "echo stub",
    "sw_vers": "echo 1.0",
    "pmset": "echo AC Power",
    "stat": "echo 1",
}
METRICS = ("frame_ms", "cpu_ms", "gpu_ms", "gpu_pass_sum_ms", "wait_ms", "passes.Forward.gpu_ms", "passes.Copy.gpu_ms")
APP = 'while [ "$1" != --report ]; do shift; done\ncp "$ROOT/run${2##*-run}" "$2"'


def reports():
    """Three runs: the GPU times are 1, 2 and 3 ms, so a mean that loses a run changes."""
    def summary(mean):
        return {"mean": mean, "p99": 4.0, "max": 5.0}

    return [{"bench": "Stub", "width": 8, "height": 8, "ui": False, "frames": 600, "fps": 500.0,
             "frame_ms": summary(2.0), "cpu_ms": summary(2.0), "wait_ms": summary(0.0),
             "gpu_ms": summary(gpu), "gpu_pass_sum_ms": summary(gpu),
             "passes": [{"name": name, "fused": False, "gpu_ms": summary(gpu)} for name in ("Forward", "Copy", "Copy")]}
            for gpu in (1.0, 2.0, 3.0)]


def null(report, metric, field):
    """Makes one field null: of a frame metric, or of the first pass with that name."""
    name = metric.removeprefix("passes.").removesuffix(".gpu_ms")
    owner = report[metric] if metric in report else next(p for p in report["passes"] if p["name"] == name)["gpu_ms"]
    owner[field] = None


@unittest.skipUnless(shutil.which("jq") and shutil.which("bash"), "needs jq and bash")
class ReportReaders(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.build = self.root / "build"
        (self.root / "docs").mkdir()
        (self.root / "bin").mkdir()
        self.build.mkdir()
        for path, body in [*((self.root / "bin" / n, b) for n, b in STUBS.items()), (self.build / "phosphor", APP)]:
            path.write_text(f"#!/bin/sh\n{body}\n")
            path.chmod(0o755)
        self.env = {"PATH": f"{self.root / 'bin'}:{os.environ['PATH']}", "ROOT": str(self.root)}
        # Without the git stub the script would append to the repository's own history.
        top = subprocess.run(["bash", "-c", "git rev-parse --show-toplevel"], env=self.env, cwd=self.root,
                             capture_output=True, text=True, check=True)
        self.assertEqual(top.stdout.strip(), str(self.root))

    def run_tool(self, name, runs, *options):
        for number, report in enumerate(runs, 1):
            (self.root / f"run{number}.json").write_text(json.dumps(report))
        return subprocess.run(["bash", str(TOOLS / name), *options, str(self.build), "600", "3"],
                              env=self.env, cwd=self.root, capture_output=True, text=True, timeout=120)

    def rows(self, name):
        with open(self.root / "docs" / name, newline="") as f:
            return list(csv.DictReader(f))

    def test_record_finite_reports(self):
        result = self.run_tool("perf_record.sh", reports())
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = self.rows("perf-history.csv")
        self.assertEqual(len(rows), 16)
        self.assertEqual((rows[0]["gpu_mean"], rows[0]["gpu_sd"], rows[0]["gpupass_mean"]), ("2", "1", "2"))

    def test_record_refuses_a_null_metric(self):
        for metric, field in itertools.product(METRICS, ("mean", "p99")):
            with self.subTest(metric=metric, field=field):
                self.setUp()
                runs = reports()
                null(runs[1], metric, field)
                result = self.run_tool("perf_record.sh", runs)
                self.assertEqual(self.rows("perf-history.csv"), [])
                self.assertEqual(self.rows("perf-history-passes.csv"), [])
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"bench1-vsync-run2.json: {metric}.{field} is null", result.stderr)

    def test_record_leaves_an_absent_metric_empty(self):
        runs = reports()
        for report in runs:
            del report["gpu_pass_sum_ms"], report["passes"]
        result = self.run_tool("perf_record.sh", runs)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = self.rows("perf-history.csv")
        self.assertEqual(len(rows), 16)
        self.assertEqual(rows[0]["gpupass_mean"], "")

    def test_stats_finite_reports(self):
        result = self.run_tool("bench_all.sh", reports(), "--stats")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| 1 | Stub | 2 ± 0 (0%) | 2 ± 0 (0%) | 2 ± 1 (50%) | 2 ± 1 (50%) |", result.stdout)

    def test_stats_refuses_a_null_metric(self):
        # Run 2 is the median run, whose row is printed first; run 3 only reaches the statistics.
        for run, metric in itertools.product((2, 3), METRICS):
            with self.subTest(run=run, metric=metric):
                runs = reports()
                null(runs[run - 1], metric, "mean")
                result = self.run_tool("bench_all.sh", runs, "--stats", "--passes")
                self.assertNotIn("±", result.stdout)
                self.assertNotIn("Forward", result.stdout)
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"bench1-run{run}.json: {metric}.mean is null", result.stderr)

    def test_stats_shows_an_absent_metric_as_a_dash(self):
        runs = reports()
        for report in runs:
            del report["gpu_pass_sum_ms"], report["passes"]
        result = self.run_tool("bench_all.sh", runs, "--stats")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| 2 ± 1 (50%) | - |", result.stdout)

    def test_the_table_of_one_report_tells_null_from_absent(self):
        report = reports()[1]
        report["fps"] = None
        del report["gpu_pass_sum_ms"]
        for metric, field in (("frame_ms", "mean"), ("cpu_ms", "p99"), ("wait_ms", "p99"), ("passes.Forward.gpu_ms", "max")):
            null(report, metric, field)
        path = self.root / "report.json"
        path.write_text(json.dumps(report))
        printed = subprocess.run(["python3", "-I", str(TOOLS / "perf_table.py"), "report", str(path)], capture_output=True, text=True,
                                 check=True).stdout
        self.assertIn("| null | null | 2 (-, null) | 2 (-, 4) | 0 (null) | - |", printed)
        self.assertIn("| Forward | - | no | 2 | 4 | null | - |", printed)


if __name__ == "__main__":
    unittest.main()
