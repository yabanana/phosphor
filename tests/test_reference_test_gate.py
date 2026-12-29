#!/usr/bin/env python3
"""cmake/ReferenceTests.cmake with a fake uv: every combination of the option and the probe."""
import pathlib
import subprocess
import tempfile
import unittest

MODULE = pathlib.Path(__file__).resolve().parents[1] / "cmake" / "ReferenceTests.cmake"


def configure(required, probe_exit):  # None: there is no uv
    with tempfile.TemporaryDirectory() as tmp:
        uv = pathlib.Path(tmp) / "uv"
        if probe_exit is not None:
            uv.write_text(f"#!/bin/sh\nexit {probe_exit}\n")
            uv.chmod(0o755)
        command = ["cmake", f"-DUV_EXECUTABLE={uv}", f"-DPHOSPHOR_REQUIRE_REFERENCE_TESTS={required}", "-P", str(MODULE)]
        return subprocess.run(command, capture_output=True).returncode


class ReferenceTestGate(unittest.TestCase):
    def test_required_probe_fails(self):
        self.assertNotEqual(configure("ON", 1), 0)
        self.assertNotEqual(configure("ON", None), 0)

    def test_optional_probe_skips(self):
        self.assertEqual((configure("OFF", 1), configure("OFF", None)), (0, 0))

    def test_working_probe_passes(self):
        self.assertEqual((configure("ON", 0), configure("OFF", 0)), (0, 0))


if __name__ == "__main__":
    unittest.main()
