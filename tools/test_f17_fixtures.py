"""F17 ticket 08d: tests of tools/f17_fixtures.py (plain script, conventions rule R13)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import f17_fixtures  # noqa: E402
from f17_fixtures import FIXTURES, fixture  # noqa: E402

POINTS_FILE = Path(__file__).resolve().parents[1] / "tests" / "f17" / "08a_fixture_points.json"
DEPTH_6M = 0.008333333767950535


def px(arr, x, y):
    v = arr[y, x]
    return tuple(float(c) for c in v) if np.ndim(v) else float(v)


def grey(v):
    return (v, v, v)


def test_08d_arrays_are_float32_top_row_first():
    for name in FIXTURES:
        f = fixture(name, 8, 4)
        shapes = {"color": (4, 8, 3), "depth": (4, 8), "motion": (4, 8, 2), "distance": (4, 8)}
        for key, shape in shapes.items():
            a = f[key]
            assert a.dtype == np.float32, f"{name} {key} dtype {a.dtype}"
            assert a.shape == shape, f"{name} {key} shape {a.shape} != {shape}"
    # top row first: the edge image is 0.25 on the left, so the sweep of rows is by index y
    f = fixture("motion-bars", 64, 64)
    assert px(f["color"], 0, 0) == grey(4.0) and px(f["color"], 0, 32) == grey(0.125)


def test_08d_impulse_is_one_pixel_at_the_centre():
    f = fixture("impulse", 1920, 1080)
    assert px(f["color"], 960, 540) == (1024.0, 512.0, 256.0)
    lit = int(np.count_nonzero(np.any(f["color"] != 0, axis=2)))
    assert lit == 1, f"{lit} pixels are not black"
    assert float(f["distance"][0, 0]) == 6.0
    assert px(f["motion"], 5, 5) == (0.0, 0.0)


def test_08d_edge_splits_at_three_quarters():
    f = fixture("edge", 1920, 1080)
    assert px(f["color"], 1439, 0) == grey(0.25)
    assert px(f["color"], 1440, 0) == grey(4.0)
    assert px(f["color"], 1000, 0) == grey(0.25)
    assert px(f["color"], 1919, 1079) == grey(4.0)


def test_08d_focus_chart_cells_and_distances():
    f = fixture("focus-chart", 1920, 1080)
    c, d = f["color"], f["distance"]
    assert px(c, 240, 270) == grey(256.0)
    assert px(c, 241, 270) == grey(0.0)
    assert px(c, 480, 0) == (2.0, 0.0, 0.0) and px(c, 959, 539) == (2.0, 0.0, 0.0)
    assert px(c, 960, 0) == (0.0, 2.0, 0.0)
    assert px(c, 480, 540) == grey(0.5)
    pts = [(240, 270), (720, 270), (1200, 270), (1680, 270), (240, 810), (720, 810), (1200, 810), (1680, 810)]
    want = [6.0, 3.0, 6.0, 0.0, 1.5, 3.0, 2.0, 3.0]
    got = [px(d, x, y) for x, y in pts]
    assert got == want, f"distances {got}"
    assert px(f["depth"], 1680, 270) == 0.0
    assert px(f["depth"], 240, 270) == DEPTH_6M


def test_08d_motion_bars_colour_and_motion():
    f = fixture("motion-bars", 1920, 1080)
    c = f["color"]
    assert px(c, 0, 0) == grey(4.0) and px(c, 16, 0) == grey(0.125) and px(c, 64, 0) == grey(4.0)
    assert px(c, 0, 540) == grey(0.125)
    assert px(c, 500, 576) == grey(4.0) and px(c, 500, 592) == grey(0.125)
    assert (f["motion"][..., 0] == 24.0).all() and (f["motion"][..., 1] == 8.0).all()
    assert (f["depth"] == np.float32(DEPTH_6M)).all()


def test_08d_gamut_chart_three_points_have_their_literals():
    f = fixture("gamut-chart", 1280, 720)
    assert px(f["color"], 560, 0) == grey(0.18000000715255737), px(f["color"], 560, 0)
    assert px(f["color"], 1279, 90) == (46.08000183105469, 0.0, 0.0)
    want = (0.0014062500558793545, -0.0003515625139698386, -0.0001757812569849193)
    assert px(f["color"], 0, 630) == want, px(f["color"], 0, 630)
    assert px(f["depth"], 0, 0) == DEPTH_6M


def test_08d_impulse_sweep_has_64_impulses_with_exact_energy():
    f = fixture("impulse-sweep", 1280, 720)
    c = f["color"]
    assert px(c, 332, 52) == (1024.0, 512.0, 256.0)
    assert px(c, 773, 140) == (384.0, 192.0, 96.0) and px(c, 774, 140) == (640.0, 320.0, 160.0)
    assert px(c, 955, 668) == (128.0, 64.0, 32.0) and px(c, 956, 668) == (896.0, 448.0, 224.0)
    assert float(c[..., 0].astype(np.float64).sum()) == 65536.0
    lit = np.argwhere(np.any(c != 0, axis=2))
    assert len(lit) == 120, f"{len(lit)} lit pixels"
    pts = [(int(x), int(y)) for y, x in lit]
    for i, (xa, ya) in enumerate(pts):
        for xb, yb in pts[i + 1:]:
            ok = (ya == yb and abs(xa - xb) == 1) or abs(xa - xb) >= 87 or abs(ya - yb) >= 88
            assert ok, f"pixels {(xa, ya)} and {(xb, yb)} are too close"
    assert (f["distance"] == 6.0).all()


def test_08d_unknown_name_and_none_are_refused():
    for name, w, h in (("none", 64, 64), ("impulse-swep", 64, 64), ("impulse", 0, 64), ("impulse", 64, 0)):
        try:
            fixture(name, w, h)
        except ValueError:
            continue
        raise AssertionError(f"fixture({name!r}, {w}, {h}) did not raise ValueError")
    try:
        fixture("impulse-swep", 64, 64)
    except ValueError as e:
        assert "unknown fixture impulse-swep" in str(e), str(e)


def test_08d_exported_points_of_08a_match():
    points = json.loads(POINTS_FILE.read_text())["points"]
    names = {p["fixture"] for p in points}
    missing = set(FIXTURES) - names
    assert not missing, f"no point for {sorted(missing)}"

    def close(value, literal):
        return value == 0.0 if literal == 0 else abs(value - literal) <= 1e-6 * abs(literal)

    cache = {}
    for p in points:
        key = (p["fixture"], p["width"], p["height"])
        if key not in cache:
            cache[key] = fixture(*key)
        f = cache[key]
        x, y = p["x"], p["y"]
        got = list(px(f["color"], x, y)) + [px(f["distance"], x, y)] + list(px(f["motion"], x, y))
        want = list(p["color"]) + [p["distance"]] + list(p["motion"])
        for g, w in zip(got, want):
            assert close(g, w), f"{key} ({x}, {y}): {got} != {want}"


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_08d_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as e:  # an exception counts as a failing test
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    if failed:
        print(f"FAILED {failed}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
