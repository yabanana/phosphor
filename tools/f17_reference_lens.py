"""F17 ticket 40b: numpy model of chromatic aberration, vignette and grain (decision D12), the display operator chain
(decision D02) and the CPU rehearsal of the lens gates LNS-1 to LNS-5. Independent of src/ and shaders/."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy  # noqa: E402

import f17_reference_grade  # noqa: E402,F401

CA_MAX_SCALE = 0.01
GRAIN_RESPONSE = 0.8


def ca_scale(channel, strength, mutant=None):
    return 0.0


def ca_coord(p, size, scale):
    return 0.0


def bilinear(plane, x, y, weights="exact"):
    return 0.0


def chromatic_aberration(image, strength, mutant=None, weights="exact", precision="double"):
    return numpy.zeros_like(image, dtype=numpy.float64)


def vignette_cos4(p, size, tan_half_fov_y, aspect, mutant=None):
    return 0.0


def vignette(image, strength, tan_half_fov_y, mutant=None, precision="double"):
    return numpy.zeros_like(image, dtype=numpy.float64)


def hash32(x):
    return 0


def grain_hash(px, py, frame, seed, mutant=None):
    return 0


def grain_value(h):
    return 0.0


def grain_amplitude(y, strength):
    return 0.0


def grain(display, strength, seed, frame, headroom=1.0, mutant=None):
    return numpy.zeros_like(display, dtype=numpy.float64)


def display_ops(image, ca=0.0, vignette=0.0, lut=None, ev_min=-12.0, ev_max=12.0,
                tan_half_fov_y=math.tan(math.radians(30.0)), storage="half", mutant=None, precision="double",
                weights="exact"):
    return numpy.zeros_like(image, dtype=numpy.float64)


def main(argv=None):
    return 2


if __name__ == "__main__":
    sys.exit(main())
