#!/usr/bin/env python3
"""F16 ticket 31b (runner side, brief 31c): the backend of the particle pool keys of tools/f16_keys/31b.py (red stub: inert)."""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402,F401

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 200
CLI_TIMEOUT_SECONDS = 30
USAGE = "usage: f16_particle_check.py BINARY OUTDIR RIG [--control order|seed|drop]"

RIGS = {}
CONTROLS = {}


def build_command(binary, outdir, rig, control=None):
    return []


def judge(*arguments):
    return EXIT_USAGE, "stub"


def main(argv=None):
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
