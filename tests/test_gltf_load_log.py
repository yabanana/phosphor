#!/usr/bin/env python3
"""What the log of a glTF load says to a reader: the lines that the unit test program prints, not a copy of them.

usage: test_gltf_load_log.py PHOSPHOR_TESTS"""
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import f15_corpus  # noqa: E402

PROGRAM = sys.argv.pop()


def log_of(case):
    with tempfile.TemporaryDirectory() as folder:  # the cases write files of fixed names
        return subprocess.run([PROGRAM, "-tc=" + case], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                              env={**os.environ, "TMPDIR": folder}).stderr


class LoadLogTest(unittest.TestCase):
    def test_the_corpus_runner_reads_the_reason_of_a_refusal(self):
        reason = f15_corpus.refusal_reason(log_of("rf.sc08.viewer:*"))
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("refusing to load glTF assets/Sponza.gltf: GpuScene::uploadMesh: the mesh cooks into 2 meshlets"), reason)

    def test_the_spot_falloff_is_noted_once_per_file_that_adds_a_spot(self):
        self.assertEqual(log_of("rf.sc08.entities:*").count("spot cone falloff"), 1)  # two spots
        self.assertEqual(log_of("rf.sc08.viewer_light:*").count("spot cone falloff"), 0)  # a point light, the sun of the rig


if __name__ == "__main__":
    unittest.main()
