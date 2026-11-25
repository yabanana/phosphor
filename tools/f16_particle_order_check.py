#!/usr/bin/env python3
"""F16 ticket 32b: the backend of the particle-ordering keys of tools/f16_keys/32.py (`particles-pool-orbit`, `@still`, ...).

  python3 -I tools/f16_particle_order_check.py BINARY OUTDIR RIG

STUB of the red commit: the constants and inert functions only (RIGS is empty, build_command returns an empty command, main reports a
usage error); the real backend arrives with the next commit.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402,F401

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 140
USAGE = "usage: f16_particle_order_check.py BINARY OUTDIR RIG"

RIGS = {}


def build_command(binary, outdir, rig):
    return []


def main(argv=None):
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
