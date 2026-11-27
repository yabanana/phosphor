#!/usr/bin/env python3
"""F16 ticket 39 (brief 39b): the backend of the DEC-5 keys of tools/f16_keys/39.py.

STUB of the red commit (brief 39b step 1): the rig table is empty, every rig is a usage error; the backend is written in step 3.

  f16_decal_texture.py BINARY OUTDIR RIG [--control NAME]
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_decal_check as dc  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = dc.EXIT_MET, dc.EXIT_FAILED, dc.EXIT_USAGE, dc.EXIT_INVALID
USAGE = "usage: f16_decal_texture.py BINARY OUTDIR RIG [--control NAME]"
BUDGET_SECONDS = dc.BUDGET_SECONDS
D0_MAGNIFIED_MIN_PX = 40000
NO_PLANE_MAX_FRACTION = 0.001
RIGS = {}
CONTROLS = {}


def main(argv=None):
    print(f"{USAGE}\nerror: no rig is written yet", file=sys.stderr)
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
