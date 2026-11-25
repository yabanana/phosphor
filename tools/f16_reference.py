#!/usr/bin/env python3
"""F16 ticket 05 (red stub): the independent blending-array reference.  Every body raises NotImplementedError until step 2."""
from __future__ import annotations

import sys

STEP = "05: step 2"
EXACT_TIE_RELATIVE = 2.0 ** -22
EDGE_GUARD_PX = 1.0 / 64.0
BARYCENTRIC_EPSILON = 1e-9
DUPLICATE_HIT_RELATIVE = 1e-9
DEFAULT_ROWS = 4


class ReferenceRefused(ValueError):
    """The snapshot or the arguments are outside the model (exit 2)."""


def _stub(*_args, **_kwargs):
    raise NotImplementedError(STEP)


load_thresholds = read_pfm = write_pfm = read_ply = read_snapshot = pixel_directions = analyse = composite = _stub
blend = write_blend = luminance = relative_error = ulp_distance = validity = fragment_order = _stub


def main(argv=None):
    print(STEP)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
