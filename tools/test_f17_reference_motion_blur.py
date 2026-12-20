"""F17 ticket 30: tests of tools/f17_reference_motion_blur.py (plain script, conventions R13 with its 2026-12-20 amendment).

Every function named test_30_* runs in file order.  An AssertionError prints FAIL, any other exception prints BROKEN (a
broken test: a stop, not a red).  The last line is OK (exit 0) or FAILED <n> (exit 1).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy  # noqa: E402

import f17_reference_motion_blur as mb  # noqa: E402


def close(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


def assert_pair(value, expected, tol=1e-12, what=""):
    arr = numpy.asarray(value, dtype=numpy.float64)
    assert arr.shape == (2,), f"{what} shape {arr.shape}"
    assert close(arr[0], expected[0], tol) and close(arr[1], expected[1], tol), f"{what} {arr.tolist()} != {tuple(expected)}"


# ---------------------------------------------------------------------------------------------------------------------
# Camera matrices of the sky test (typed in the ticket: they carry the sign convention the test exists for).

def _norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def basis(yaw, pitch):
    y, p = math.radians(yaw), math.radians(pitch)
    front = (math.cos(p) * math.cos(y), math.sin(p), math.cos(p) * math.sin(y))
    right = _norm(_cross(front, (0.0, 1.0, 0.0)))
    up = _cross(right, front)
    return front, right, up


def view_matrix(yaw, pitch, eye):
    front, right, up = basis(yaw, pitch)
    return [right[0], up[0], -front[0], 0, right[1], up[1], -front[1], 0, right[2], up[2], -front[2], 0,
            -_dot(right, eye), -_dot(up, eye), _dot(front, eye), 1]


def projection(aspect, near=0.05):
    g = 1.0 / math.tan(math.radians(30))
    p = [0.0] * 16
    p[0], p[5], p[11], p[14] = g / aspect, g, -1.0, near
    return p


def view_projection(yaw, pitch, eye, aspect=1280 / 720):
    p, v = projection(aspect), view_matrix(yaw, pitch, eye)
    return [sum(p[k * 4 + r] * v[c * 4 + k] for k in range(4)) for c in range(4) for r in range(4)]


def brute_force_sky(yaw, pitch, eye, position, size=(1280, 720)):
    """Motion of the sky pixel `position`, built from the camera basis and never from sky_motion."""
    w, h = size
    aspect = 1280 / 720
    g = 1.0 / math.tan(math.radians(30))
    x, y = position
    nx, ny = 2 * x / w - 1, 1 - 2 * y / h
    front, right, up = basis(yaw, pitch)
    d = tuple(right[i] * (nx * aspect / g) + up[i] * (ny / g) + front[i] for i in range(3))
    point = (1e6 * d[0], 1e6 * d[1], 1e6 * d[2], 1.0)

    def pixel(m):
        clip = [sum(m[c * 4 + r] * point[c] for c in range(4)) for r in range(4)]
        return ((clip[0] / clip[3] + 1) * w / 2, (1 - clip[1] / clip[3]) * h / 2)

    cur = pixel(view_projection(yaw, pitch, eye))
    prev = pixel(view_projection(-90, 0, (0, 0, 0)))
    return (prev[0] - cur[0], prev[1] - cur[1])


# ---------------------------------------------------------------------------------------------------------------------

def test_30_hash_matches_the_integers():
    cases = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (7, 3, 5), (1919, 1079, 4095))
    expected = [0, 7164471, 12886244, 11169684, 1085969, 11578495]
    got = [mb.hash24(*c) for c in cases]
    assert [int(g) for g in got] == expected, f"{got}"
    assert close(mb.jitter(1, 0, 0), 7164471 / 2 ** 24), f"{mb.jitter(1, 0, 0)}"
    xs = numpy.array([0, 1, 7, 1919])
    ys = numpy.array([0, 0, 3, 1079])
    fs = numpy.array([0, 0, 5, 4095])
    arr = numpy.asarray(mb.hash24(xs, ys, fs))
    assert arr.shape == (4,), f"array shape {arr.shape}"
    assert [int(v) for v in arr] == [0, 7164471, 1085969, 11578495], f"{arr.tolist()}"


def test_30_blur_vector_scale_shutter_clamp():
    assert_pair(mb.blur_vector((12, -5), (0.5, 0.5), 0.5, 32), (11.99998153848994, -4.999992307704142), what="unclamped")
    assert_pair(mb.blur_vector((12, -5), (0.5, 0.5), 0.5, 3.25), (5.99999076924497, -2.499996153852071), what="clamped to 2R")
    assert_pair(mb.blur_vector((0.6, 0), (1, 1), 0.5, 32), (0.9999333377774814, 0.0), what="raised by the floor")
    zero = mb.blur_vector((0, 0), (1, 1), 0.5, 32)
    assert_pair(zero, (0, 0), 0.0, "zero motion")
    gated = mb.blur_vector((12, -5), (0.5, 0.5), 0.5, 32, gate=0.0)
    assert_pair(gated, (0, 0), 0.0, "gate 0")
    arr = numpy.array([[12.0, -5.0], [0.0, 0.0]])
    both = numpy.asarray(mb.blur_vector(arr, (0.5, 0.5), 0.5, 32))
    assert both.shape == (2, 2), f"array shape {both.shape}"
    assert close(both[0, 0], 11.99998153848994) and both[1, 0] == 0.0, f"{both.tolist()}"


def test_30_sky_motion_equals_the_projected_far_point():
    size = (1280, 720)
    prev = view_projection(-90, 0, (0, 0, 0))
    yaw = view_projection(-88.5, 0, (0, 0, 0))
    pitch = view_projection(-90, 1.5, (0, 0, 0))
    move = view_projection(-90, 0, (3, 1, 2))
    behind = view_projection(30, 0, (0, 0, 0))
    centre = (640, 360)
    assert_pair(mb.sky_motion(centre, size, yaw, prev), (16.327924776304382, 0.0), 1e-9, "yaw literal")
    assert_pair(mb.sky_motion(centre, size, pitch, prev), (0.0, -16.327924776304382), 1e-9, "pitch literal")
    assert_pair(mb.sky_motion(centre, size, move, prev), (0.0, 0.0), 1e-9, "translation")
    assert_pair(mb.sky_motion(centre, size, behind, prev), (0.0, 0.0), 0.0, "behind the camera")
    for name, matrix, yaw_deg, pitch_deg in (("yaw", yaw, -88.5, 0), ("pitch", pitch, -90, 1.5)):
        for position in ((640, 360), (320.5, 180.5)):
            want = brute_force_sky(yaw_deg, pitch_deg, (0, 0, 0), position)
            assert_pair(mb.sky_motion(position, size, matrix, prev), want, 1e-6, f"{name} at {position}")


def test_30_tile_and_neighbour_maximum():
    vec = numpy.zeros((2, 8, 2))
    vec[0, 0] = (-6, 0)
    vec[1, 5] = (3, 4)
    tiles = numpy.asarray(mb.tile_max(vec, 2))
    assert tiles.shape == (1, 4, 2), f"tile_max shape {tiles.shape}"
    neigh = numpy.asarray(mb.neighbour_max(tiles))
    assert neigh.shape == (1, 4, 2), f"neighbour_max shape {neigh.shape}"
    assert tiles[0].tolist() == [[-6, 0], [0, 0], [3, 4], [0, 0]], f"{tiles[0].tolist()}"
    assert neigh[0].tolist() == [[-6, 0], [-6, 0], [3, 4], [3, 4]], f"{neigh[0].tolist()}"


# ---------------------------------------------------------------------------------------------------------------------
# One-dimensional cases of the gather table: 16 x 1, 4 samples, jitter forced to 0.5, near = 1, tile = 1.

def one_d(colors, vectors, depths, neighbour):
    """Arrays of a 16 x 1 case: colors (16,) -> (1, 16, 3); vectors/neighbour (16, 2) or one pair; depths (16,)."""
    color = numpy.repeat(numpy.asarray(colors, dtype=numpy.float64).reshape(1, 16, 1), 3, axis=-1)
    vector = numpy.broadcast_to(numpy.asarray(vectors, dtype=numpy.float64), (16, 2)).reshape(1, 16, 2).copy()
    depth = numpy.broadcast_to(numpy.asarray(depths, dtype=numpy.float64), (16,)).reshape(1, 16).copy()
    neigh = numpy.broadcast_to(numpy.asarray(neighbour, dtype=numpy.float64), (16, 2)).reshape(1, 16, 2).copy()
    return color, vector, depth, neigh


def run_gather(case, jit=0.5, mutant=None, samples=4):
    color, vector, depth, neigh = case
    out = numpy.asarray(mb.gather(color, vector, depth, neigh, 1, samples, 0, 1.0, mutant=mutant, jitter_override=jit))
    assert out.shape == (1, 16, 3), f"gather shape {out.shape}"
    return out[0, :, 0]


def case_u():
    return one_d([1.0 if x >= 8 else 0.0 for x in range(16)], (8, 0), 0.5, (8, 0))


def case_a():
    xs = range(16)
    vec = [(8, 0) if 6 <= x < 10 else (0, 0) for x in xs]
    dep = [0.5 if 6 <= x < 10 else 0.25 for x in xs]
    return one_d([1.0 if 6 <= x < 10 else 0.0 for x in xs], vec, dep, (8, 0))


def case_b(background=lambda x: 1.0):
    xs = range(16)
    vec = [(0, 0) if 6 <= x < 10 else (8, 0) for x in xs]
    dep = [0.5 if 6 <= x < 10 else 0.25 for x in xs]
    return one_d([0.2 if 6 <= x < 10 else background(x) for x in xs], vec, dep, (8, 0))


def test_30_gather_table():
    u = run_gather(case_u())
    assert close(u[6], 0.25) and close(u[8], 0.5), f"U {u[6]} {u[8]}"
    a = run_gather(case_a())
    assert close(a[4], 0.25) and close(a[7], 0.5), f"A {a[4]} {a[7]}"
    assert a[0] == 0.0, f"A pixel 0 {a[0]}"
    b = run_gather(case_b())
    assert b[7] == 0.2, f"B pixel 7 {b[7]!r}"
    assert close(b[4], 1.0), f"B pixel 4 {b[4]}"
    bp = run_gather(case_b(lambda x: float(x)))
    assert close(bp[4], 3.25), f"B' pixel 4 {bp[4]}"
    case = one_d([1.0 if x >= 8 else 0.0 for x in range(16)], (1, 0), 0.5, (1.00001, 0))
    e = run_gather(case, jit=0.0)
    assert (e == case[0][0, :, 0]).all(), f"E {e.tolist()}"
    w = mb.depth_weights(0.5, 0.45, 1)
    assert_pair(w, (0.7222222222222223, 0.2777777777777777), 1e-12, "depth_weights 0.45")
    assert_pair(mb.depth_weights(0.5, 0.25, 1), (1, 0), 1e-12, "depth_weights 0.25")
    assert_pair(mb.depth_weights(0, 0.5, 1), (0, 1), 1e-12, "depth_weights sky centre")
    assert_pair(mb.depth_weights(0, 0, 1), (0.5, 0.5), 1e-12, "depth_weights both sky")
    assert_pair(mb.depth_weights(0.5, 0, 1), (1, 0), 1e-12, "depth_weights sky sample")
    assert close(mb.spread(8, 8), 1.0) and close(mb.spread(8.5, 8), 0.5), f"{mb.spread(8, 8)} {mb.spread(8.5, 8)}"
    sw = mb.sample_weight(0.5, 0.25, 0.0, 4.0, 1.0, 1.0)
    assert close(sw, 1.0 * mb.spread(1.0, 0.0) + 0.0 * mb.spread(1.0, 4.0)), f"sample_weight {sw}"


def test_30_box_filter_closed_form():
    step = numpy.repeat(numpy.array([[1.0 if x >= 8 else 0.0 for x in range(16)]]).reshape(1, 16, 1), 3, axis=-1)
    out = numpy.asarray(mb.box_filter(step, (8, 0)))
    assert out.shape == (1, 16, 3), f"shape {out.shape}"
    assert close(out[0, 6, 0], 0.3125) and close(out[0, 8, 0], 0.5625), f"{out[0, 6, 0]} {out[0, 8, 0]}"
    assert close(out[0, 0, 0], 0.0) and close(out[0, 15, 0], 1.0), f"edges {out[0, 0, 0]} {out[0, 15, 0]}"
    tall = numpy.transpose(step, (1, 0, 2))
    out_v = numpy.asarray(mb.box_filter(tall, (0, 8)))
    assert out_v.shape == (16, 1, 3), f"vertical shape {out_v.shape}"
    assert close(out_v[6, 0, 0], 0.3125) and close(out_v[8, 0, 0], 0.5625), f"{out_v[6, 0, 0]} {out_v[8, 0, 0]}"
    wide = numpy.repeat(numpy.array([[1.0 if x >= 32 else 0.0 for x in range(64)]]).reshape(1, 64, 1), 3, axis=-1)
    assert close(numpy.asarray(mb.box_filter(wide, (16, 0)))[0, 34, 0], 0.65625)


def test_30_uniform_field_is_a_box_filter():
    step = numpy.repeat(numpy.array([[1.0 if x >= 32 else 0.0 for x in range(64)]]).reshape(1, 64, 1), 3, axis=-1)
    vector = numpy.zeros((1, 64, 2))
    vector[..., 0] = 16
    depth = numpy.full((1, 64), 0.5)
    neigh = vector.copy()
    exact = numpy.asarray(mb.box_filter(step, (16, 0)))
    assert exact.shape == (1, 64, 3), f"box shape {exact.shape}"
    assert close(exact[0, 34, 0], 0.65625), f"box pixel 34 {exact[0, 34, 0]}"
    total = numpy.zeros((1, 64, 3))
    worst = 0.0
    for k in range(64):
        out = numpy.asarray(mb.gather(step, vector, depth, neigh, 1, 12, k, 1.0))
        assert out.shape == (1, 64, 3), f"gather shape {out.shape}"
        worst = max(worst, float(numpy.abs(out - exact).max()))
        total += out
    assert worst <= 1 / 12 + 1e-12, f"largest per-frame error {worst}"
    mean_err = float(numpy.abs(total / 64 - exact).max())
    assert mean_err <= 1 / 64, f"mean over 64 frames, largest error {mean_err}"


def test_30_mutants_change_only_their_target():
    m, r = (12, -5), (0.5, 0.5)
    base = mb.blur_vector(m, r, 0.5, 32)
    assert_pair(mb.blur_vector(m, r, 0.5, 32, mutant='blur-scale'), (5.999981538518343, -2.499992307715976), what="blur-scale")
    assert_pair(mb.blur_vector(m, r, 0.5, 32, mutant='blur-sign'), (11.99998153848994, 4.999992307704142), what="blur-sign")
    assert_pair(mb.blur_vector(m, r, 0.5, 32, gate=0.0), (0, 0), 0.0, "gate 0")
    assert_pair(mb.blur_vector(m, r, 0.5, 32, gate=0.0, mutant='blur-stale'), (11.99998153848994, -4.999992307704142),
                what="blur-stale")
    for other in ('blur-depth', 'blur-sky'):
        assert_pair(mb.blur_vector(m, r, 0.5, 32, mutant=other), base, 0.0, f"blur_vector {other}")
    size = (1280, 720)
    prev = view_projection(-90, 0, (0, 0, 0))
    cur = view_projection(-88.5, 0, (0, 0, 0))
    sky = mb.sky_motion((640, 360), size, cur, prev)
    assert_pair(mb.sky_motion((640, 360), size, cur, prev, mutant='blur-sky'), (0, 0), 0.0, "blur-sky")
    for other in ('blur-scale', 'blur-sign', 'blur-stale', 'blur-depth'):
        assert_pair(mb.sky_motion((640, 360), size, cur, prev, mutant=other), sky, 0.0, f"sky_motion {other}")
    assert_pair(mb.depth_weights(0.5, 0.25, 1, mutant='blur-depth'), (0, 1), 1e-12, "depth_weights blur-depth")
    plain = mb.depth_weights(0.5, 0.25, 1)
    for other in ('blur-scale', 'blur-sign', 'blur-stale', 'blur-sky'):
        assert_pair(mb.depth_weights(0.5, 0.25, 1, mutant=other), plain, 0.0, f"depth_weights {other}")
    assert close(run_gather(case_b(), mutant='blur-depth')[7], 0.6), "gather B blur-depth"
    assert close(run_gather(case_b(lambda x: float(x)), mutant='blur-depth')[4], 2.3), "gather B' blur-depth"
    assert close(run_gather(case_u(), mutant='blur-sign')[6], 0.25), "gather U with an unrelated mutant"
    for fn in (lambda n: mb.blur_vector(m, r, 0.5, 32, mutant=n),
               lambda n: mb.sky_motion((640, 360), size, cur, prev, mutant=n),
               lambda n: mb.depth_weights(0.5, 0.25, 1, mutant=n),
               lambda n: mb.sample_weight(0.5, 0.25, 0.0, 4.0, 1.0, 1.0, mutant=n),
               lambda n: run_gather(case_u(), mutant=n)):
        try:
            fn('blur-nonsense')
        except ValueError:
            continue
        raise AssertionError("an unknown mutant name must raise ValueError")


def run():
    failed = 0
    for name, fn in list(globals().items()):
        if not (name.startswith("test_30_") and callable(fn)):
            continue
        try:
            fn()
        except AssertionError as e:
            print(f"FAIL {name}: {e}")
            failed += 1
        except Exception as e:  # noqa: BLE001
            print(f"BROKEN {name}: {type(e).__name__}: {e}")
            failed += 1
    print("OK" if failed == 0 else f"FAILED {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run())
