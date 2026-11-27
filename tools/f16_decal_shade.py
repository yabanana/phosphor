#!/usr/bin/env python3
"""F16 ticket 40 (brief 40b): the backend of the DEC-4 / DEC-7 keys of tools/f16_keys/40.py.  RED STUB of step 1: the rig table is empty, every
rig is a usage error; the plans and the judges are written in step 3.

  uv run ... python -I tools/f16_decal_shade.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_decal_shade_check.sh)

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_decal_check as dc  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = dc.EXIT_MET, dc.EXIT_FAILED, dc.EXIT_USAGE, dc.EXIT_INVALID
USAGE = "usage: f16_decal_shade.py BINARY OUTDIR RIG [--control NAME]"
RIGS = {}
CONTROLS = {}


def control_runs(rig, control):
    raise KeyError((rig, control))


def main(argv=None):
    print(f"{USAGE}\nerror: no rig is written yet (red stub of brief 40b)", file=sys.stderr)
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
