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
FRAME_METRICS = ("frame_ms", "cpu_ms", "gpu_ms", "gpu_pass_sum_ms")
APP = 'while [ "$1" != --report ]; do shift; done\ncp "$ROOT/run${2##*-run}" "$2"'


def reports():
    """Three runs: the GPU times are 1, 2 and 3 ms, so a mean that loses a run changes."""
    def summary(mean):
        return {"mean": mean, "p99": 4.0, "max": 5.0}

    return [{"bench": "Stub", "width": 8, "height": 8, "ui": False, "frames": 600, "fps": 500.0,
             "frame_ms": summary(2.0), "cpu_ms": summary(2.0), "wait_ms": summary(0.0),
             "gpu_ms": summary(gpu), "gpu_pass_sum_ms": summary(gpu),
             "passes": [{"name": "Forward", "fused": False, "gpu_ms": summary(gpu)}]}
            for gpu in (1.0, 2.0, 3.0)]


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
        cases = []
        for metric in FRAME_METRICS:
            runs = reports()
            runs[1][metric]["mean"] = None
            cases.append((runs, f"{metric}.mean"))
        runs = reports()
        runs[1]["passes"][0]["gpu_ms"]["p99"] = None
        cases.append((runs, "passes.Forward.gpu_ms.p99"))
        for runs, field in cases:
            with self.subTest(field=field):
                result = self.run_tool("perf_record.sh", runs)
                self.assertEqual(self.rows("perf-history.csv"), [])
                self.assertEqual(self.rows("perf-history-passes.csv"), [])
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"bench1-vsync-run2.json: {field} is null", result.stderr)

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
        for run, metric in itertools.product((2, 3), FRAME_METRICS):
            with self.subTest(run=run, metric=metric):
                runs = reports()
                runs[run - 1][metric]["mean"] = None
                result = self.run_tool("bench_all.sh", runs, "--stats")
                self.assertNotIn("±", result.stdout)
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"bench1-run{run}.json: {metric}.mean is null", result.stderr)

    def test_stats_shows_an_absent_metric_as_a_dash(self):
        runs = reports()
        for report in runs:
            del report["gpu_pass_sum_ms"], report["passes"]
        result = self.run_tool("bench_all.sh", runs, "--stats")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| 2 ± 1 (50%) | - |", result.stdout)


if __name__ == "__main__":
    unittest.main()
