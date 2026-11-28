#!/usr/bin/env python3
"""F16 ticket 35a (brief 35a1): the backend of the PAR-5 keys of tools/f16_keys/35a.py (red-step stub: the rig table and a main that is invalid)."""
from __future__ import annotations

import sys

OVERFLOW_TOKENS = ("--debug-meshlets", "1", "--debug-meshlets-corrupt", "count")
RIGS = {name: {"controls": ("lit-forced-unlit",) if name in ("sun", "gi") else ()} for name in
        ("sun", "gi", "sun-apple9", "gi-apple9", "sun-rt-off", "sun-atmosphere", "sun-clouds", "sun-overflow", "sun-async", "sun-transients",
         "sun-late")}


def main(argv=None):
    return 3


if __name__ == "__main__":
    sys.exit(main())
