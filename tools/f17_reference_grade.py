"""F17 ticket 40: numpy model of the shaper and the look table, the display model, the gate metrics and the CPU rehearsal of
the grading gates GRD-1 to GRD-5. Independent of src/ and shaders/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy  # noqa: E402

GREY = 0.18
EXP_MIN = -21.0
EXP_MAX = 18.0
LOOK_SATURATION = 0.8
LOOK_OFFSET = (0.03, 0.0, -0.03)
E0 = 2.0**-14
Q = 2.0**-10


def floor_of(ev_min):
    return 0.0


def ceil_of(ev_max):
    return 0.0


def shape(x, ev_min=-12.0, ev_max=12.0, mutant=None):
    return numpy.zeros(numpy.shape(x))


def unshape(v, ev_min, ev_max):
    return numpy.zeros(numpy.shape(v))


def identity_lut(n):
    return numpy.zeros((n, n, n, 3))


def look_lut(n):
    return numpy.zeros((n, n, n, 3))


def lut_position(u, n, mutant=None):
    return numpy.zeros(numpy.shape(u))


def lut_coord(position, n):
    return numpy.zeros(numpy.shape(position))


def lut_cell(position, n):
    return numpy.zeros(numpy.shape(position), dtype=numpy.int64), numpy.zeros(numpy.shape(position))


def tetra_weights(f):
    return (0, 0, 0), (0, 0, 0), (0.0, 0.0, 0.0, 0.0)


def lut_sample(lut, u, mutant=None):
    return numpy.zeros(numpy.shape(u))


def grade(image, lut, ev_min=-12.0, ev_max=12.0, storage="half", mutant=None, precision="double"):
    return numpy.zeros(numpy.shape(image))


def half(a):
    return numpy.zeros(numpy.shape(a))


def write_cube(path, lut, title):
    Path(path).write_bytes(b"")


def load_cube(path):
    return numpy.zeros((2, 2, 2, 3))


def aces(x):
    return numpy.zeros(numpy.shape(x))


def tone_map(x, headroom):
    return numpy.zeros(numpy.shape(x))


def srgb8(d):
    return numpy.zeros(numpy.shape(d), dtype=numpy.int64)


def srgb_decode(code):
    return numpy.zeros(numpy.shape(code))


def rel(a, b, mask=None):
    return 0.0


def amp(a, b):
    return 0.0


def codes(a, b, mask=None):
    return 0


def count(a, b):
    return 0


def record(gate, command, value, control_value, floor, integer=False):
    return {k: 0 for k in ("gate", "command", "value", "control_value", "noise", "threshold")}


def count_record(gate, command, value, control_value):
    return {k: 0 for k in ("gate", "command", "value", "control_value", "noise", "threshold")}


def margin_ok(rec):
    return False


def main(argv=None):
    return 2


if __name__ == "__main__":
    sys.exit(main())
