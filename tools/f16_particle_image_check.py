#!/usr/bin/env python3
"""F16 ticket 33a (brief 33a1): the backend of the PAR-4 / PAR-4b keys of tools/f16_keys/33a.py.  RED STUB: constants and inert functions."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402
import f16_particles_reference as ref  # noqa: E402
import gpu_lock  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
BUDGET_SECONDS = 280
RUN_TIMEOUT_SECONDS = 130
COUNT_TIMEOUT_SECONDS = 200
USAGE = "usage: f16_particle_image_check.py BINARY OUTDIR RIG [--control NAME]"
RIGS = {}


def image_command(binary, outdir, rig):
    return []


def background_command(binary, outdir, rig):
    return []


def count_command(binary, outdir, rig, control=None):
    return []


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main(argv=None):
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
