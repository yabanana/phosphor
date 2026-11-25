#!/usr/bin/env python3
"""F16 ticket 34 (runner side, brief 34b): the backend of the particle collision keys of tools/f16_keys/34.py.

STUB of the red commit: constants and inert functions only.
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402,F401

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 200
TIMEOUT_WITH_BASE_SECONDS = 135
CLI_TIMEOUT_SECONDS = 30
USAGE = "usage: f16_particle_collision_check.py BINARY OUTDIR RIG [--control restitution-1|onscreen]"

RIGS = {}
CONTROLS = {}


class Invalid(Exception):
    pass


def build_command(binary, folder, rig, control=None):
    return []


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main(argv=None):
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
