#!/usr/bin/env python3
"""Tests for tools/f16_archive_metrics.py (01a).  No GPU.  Synthetic scripts and fat headers are generated in a temporary
directory; the one committed fixture is tools/testdata/f16_archive/fat_over_budget.bin, which this file can regenerate:

    python3 -I tools/test_f16_archive_metrics.py --write-fixture tools/testdata/f16_archive/fat_over_budget.bin
"""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_archive_metrics as metrics  # noqa: E402

TOOL = HERE / "f16_archive_metrics.py"
FIXTURE = HERE / "testdata" / "f16_archive" / "fat_over_budget.bin"
FAT_MAGIC = 0xCAFEBABE
KEYS = ("compute_pipeline_descriptors", "mesh_render_pipeline_descriptors", "render_pipeline_descriptors",
        "tile_render_pipeline_descriptors")
RECORD_COUNTS = (1664, 251, 654, 94)
# commit 06750122: 8 floor slices, last offset 3 484 220 368, total 3 979 796 544
FLOOR_OFFSETS = [16384, 500_000_000, 1_000_000_000, 1_500_000_000, 2_000_000_000, 2_500_000_000, 3_000_000_000, 3_484_220_368]
FLOOR_LAST_SIZE = 3_979_796_544 - 3_484_220_368


def fat_bytes(slices):
    """Big-endian 32-bit fat header: slices = [(offset, size)]."""
    data = struct.pack(">II", FAT_MAGIC, len(slices))
    for offset, size in slices:
        data += struct.pack(">iiIII", 0x0100000C, 2, offset, size, 14)
    return data


def fixture_bytes():
    return fat_bytes([(16384, 1_000_000_000), (3_900_000_000, 79_796_544)])


def run_tool(args):
    done = subprocess.run([sys.executable, "-I", str(TOOL)] + [str(a) for a in args], capture_output=True, text=True, timeout=60)
    return done.returncode, done.stdout + done.stderr


class ArchiveMetricsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def script(self, counts, name="script.json"):
        path = self.dir / name
        arrays = {key: [{"i": i} for i in range(n)] for key, n in zip(KEYS, counts)}
        path.write_text(json.dumps({"pipeline_descriptors": arrays}))
        return path

    def fat(self, slices, name="fat.bin"):
        path = self.dir / name
        path.write_bytes(fat_bytes(slices))
        return path

    def test_descriptor_counts_per_array_and_total(self):
        rc, out = run_tool(["--script", self.script(RECORD_COUNTS)])
        self.assertEqual(rc, 0)
        for key, n in zip(KEYS, RECORD_COUNTS):
            self.assertRegex(out, rf"{key}\D+{n}\b")
        self.assertRegex(out, r"total\D+2663\b")

    def test_expect_descriptors_equal(self):
        rc, out = run_tool(["--script", self.script(RECORD_COUNTS), "--expect-descriptors", 2663])
        self.assertEqual(rc, 0)
        self.assertIn("2663", out)

    def test_one_descriptor_removed_fails_and_prints_both_numbers(self):
        rc, out = run_tool(["--script", self.script((1664, 251, 653, 94)), "--expect-descriptors", 2663])
        self.assertEqual(rc, 1)
        self.assertIn("2662", out)
        self.assertIn("2663", out)

    def test_expect_descriptors_needs_a_script(self):
        rc, _ = run_tool(["--expect-descriptors", 2663])
        self.assertEqual(rc, 2)

    def test_module_counts(self):
        counts = metrics.descriptor_counts(self.script(RECORD_COUNTS))
        self.assertEqual(sum(counts.values()), 2663)

    def test_archive_size(self):
        path = self.dir / "archive.bin"
        path.write_bytes(b"\0" * 12345)
        rc, out = run_tool(["--archive", path])
        self.assertEqual(rc, 0)
        self.assertIn("12345", out)

    def test_fat_header_of_the_floor_archive_record(self):
        slices = [(o, 495_000_000) for o in FLOOR_OFFSETS[:-1]] + [(FLOOR_OFFSETS[-1], FLOOR_LAST_SIZE)]
        rc, out = run_tool(["--fat", self.fat(slices)])
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"slices\D+8\b")
        self.assertIn("3484220368", out.replace(" ", "").replace(",", "").replace("_", ""))
        self.assertIn("3979796544", out.replace(" ", "").replace(",", "").replace("_", ""))
        self.assertNotIn("over budget", out)

    def test_module_fat_parse(self):
        info = metrics.parse_fat_header(self.fat([(16384, 100), (1000, 5)]))
        self.assertEqual(info["slices"], 2)
        self.assertEqual(info["last_offset"], 16384)
        self.assertEqual(info["total"], 16484)

    def test_fat_over_budget_default_limit(self):
        rc, out = run_tool(["--fat", self.fat([(16384, 1_000_000_000), (3_900_000_000, 79_796_544)])])
        self.assertEqual(rc, 1)
        self.assertIn("over budget", out)

    def test_budget_bytes_option(self):
        path = self.fat([(16384, 100), (5000, 100)])
        self.assertEqual(run_tool(["--fat", path, "--budget-bytes", 5001])[0], 0)
        rc, out = run_tool(["--fat", path, "--budget-bytes", 5000])
        self.assertEqual(rc, 1)
        self.assertIn("over budget", out)

    def test_committed_fixture_is_a_small_over_budget_header(self):
        self.assertTrue(FIXTURE.is_file())
        self.assertEqual(FIXTURE.read_bytes(), fixture_bytes())
        self.assertLess(FIXTURE.stat().st_size, 100)
        rc, out = run_tool(["--fat", FIXTURE])
        self.assertEqual(rc, 1)
        self.assertIn("over budget", out)
        self.assertIn("3900000000", out.replace(" ", "").replace(",", "").replace("_", ""))

    def test_not_a_fat_file_is_refused(self):
        path = self.dir / "thin.bin"
        path.write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 60)
        rc, _ = run_tool(["--fat", path])
        self.assertEqual(rc, 1)

    def test_truncated_header_is_refused(self):
        path = self.dir / "short.bin"
        path.write_bytes(fat_bytes([(1, 1), (2, 2)])[:30])
        rc, _ = run_tool(["--fat", path])
        self.assertEqual(rc, 1)

    def test_no_option_is_usage(self):
        self.assertEqual(run_tool([])[0], 2)

    def test_missing_file_is_usage(self):
        self.assertEqual(run_tool(["--archive", self.dir / "absent.bin"])[0], 2)
        self.assertEqual(run_tool(["--script", self.dir / "absent.json"])[0], 2)

    def test_options_combine(self):
        rc, out = run_tool(["--script", self.script(RECORD_COUNTS), "--expect-descriptors", 2663,
                            "--fat", self.fat([(16384, 100)])])
        self.assertEqual(rc, 0, out)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write-fixture":
        Path(sys.argv[2]).write_bytes(fixture_bytes())
        sys.exit(0)
    unittest.main()
