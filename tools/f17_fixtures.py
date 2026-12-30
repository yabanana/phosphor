"""F17 ticket 08d: the one numpy mirror of the --post-fixture generators.

Independent of src/renderer/post/post_fixtures.h (no shared code, no parsing); the two are tied by the literal
points of tests/f17/08a_fixture_points.json. Arrays are float32, top row first (row index = y, column index = x).
"""

import numpy as np

FIXTURES = ("impulse", "edge", "focus-chart", "motion-bars", "gamut-chart", "impulse-sweep")
NEAR_PLANE = 0.05  # metres; the near plane the depth literals of the fixtures are stated for
_F32 = np.float32
_FAR = 6.0  # distance of every fixture except focus-chart
_SWEEP_PITCH = 88
_SWEEP_HALF = 308

# focus-chart cells (c, r) -> distance in metres (0 = infinity)
_FOCUS_DISTANCE = {(0, 0): 6.0, (1, 0): 3.0, (2, 0): 6.0, (3, 0): 0.0,
                   (0, 1): 1.5, (1, 1): 3.0, (2, 1): 2.0, (3, 1): 3.0}
_GAMUT_DIRECTIONS = ((1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 0.5, 0.25), (1, -0.25, -0.125))


def _grey(mask_or_value):
    return np.repeat(np.asarray(mask_or_value, dtype=_F32)[..., None], 3, axis=-1)


def _checker(on, a, b):
    return np.where(on, _F32(a), _F32(b))


def _color(name, w, h, xs, ys):
    """Colour (h, w, 3) float32 of a fixture at the given size; xs (1, w) and ys (h, 1) are int64 index arrays."""
    color = np.zeros((h, w, 3), dtype=_F32)
    if name == "impulse":
        color[h // 2, w // 2] = (1024, 512, 256)
    elif name == "edge":
        color = _grey(np.broadcast_to(_checker(xs < (3 * w) // 4, 0.25, 4.0), (h, w)))
    elif name == "motion-bars":
        top = _checker(((xs // 16) & 3) == 0, 4.0, 0.125)
        bottom = _checker(((ys // 16) & 3) == 0, 4.0, 0.125)
        color = _grey(np.where(ys < h // 2, top, bottom))
    elif name == "gamut-chart":
        c = (xs * 16) // w
        r = (ys * 8) // h
        v = (_F32(0.18) * (_F32(2.0) ** c.astype(_F32)) / _F32(128)).astype(_F32)  # (1, w) float32
        dirs = np.array(_GAMUT_DIRECTIONS, dtype=_F32)[r[:, 0]]  # (h, 3)
        color = (v[0][None, :, None] * dirs[:, None, :]).astype(_F32)
    elif name == "focus-chart":
        cc = (xs * 4) // w
        rr = (ys * 2) // h
        x0 = (cc * w + 3) // 4
        y0 = (rr * h + 1) // 2
        cell = rr * 4 + cc  # (h, w)
        out = np.zeros((h, w, 3), dtype=_F32)

        def put(c, r, rgb):
            m = cell == r * 4 + c
            out[m] = np.asarray(rgb, dtype=_F32) if np.ndim(rgb) == 1 else rgb[m]

        put(0, 0, _grey(((xs == x0 + w // 8) & (ys == y0 + h // 4)) * _F32(256)))
        put(1, 0, (2, 0, 0))
        put(2, 0, (0, 2, 0))
        put(3, 0, _grey(_checker(((xs // 16 + ys // 16) & 1) == 0, 1.0, 0.125)))
        put(0, 1, _grey(np.broadcast_to(_checker(((xs // 4) & 1) == 0, 2.0, 0.125), (h, w))))
        put(1, 1, (0.5, 0.5, 0.5))
        put(2, 1, _grey(_checker(((xs // 8 + ys // 8) & 1) == 0, 2.0, 0.125)))
        put(3, 1, _grey(_checker(((xs // 2 + ys // 2) & 1) == 0, 1.0, 0.25)))
        color = out
    elif name == "impulse-sweep":
        base = np.array((1024, 512, 256), dtype=_F32)
        ox, oy = w // 2 - _SWEEP_HALF, h // 2 - _SWEEP_HALF
        for i in range(64):
            r, c = i // 8, i % 8
            x = ox + _SWEEP_PITCH * c + r
            y = oy + _SWEEP_PITCH * r
            if not 0 <= y < h:
                continue
            for px_x, weight in ((x, 1 - c / 8), (x + 1, c / 8)):
                if 0 <= px_x < w and weight > 0:
                    color[y, px_x] += base * _F32(weight)
    return color


def _distance(name, w, h, xs, ys):
    if name != "focus-chart":
        return np.full((h, w), _FAR, dtype=_F32)
    cc = (xs * 4) // w
    rr = (ys * 2) // h
    table = np.zeros((2, 4), dtype=_F32)
    for (c, r), d in _FOCUS_DISTANCE.items():
        table[r, c] = d
    return table[rr, cc].astype(_F32)


def fixture(name, width, height):
    """Return {"color": (H, W, 3), "depth": (H, W), "motion": (H, W, 2), "distance": (H, W)} float32 arrays."""
    if name == "none" or name not in FIXTURES:
        raise ValueError(f"unknown fixture {name}")
    if width < 1 or height < 1:
        raise ValueError(f"invalid size {width}x{height}")
    xs = np.arange(width, dtype=np.int64)[None, :]
    ys = np.arange(height, dtype=np.int64)[:, None]
    distance = _distance(name, width, height, xs, ys)
    depth = np.zeros_like(distance)
    np.divide(_F32(NEAR_PLANE), distance, out=depth, where=distance > 0)
    motion = np.zeros((height, width, 2), dtype=_F32)
    if name == "motion-bars":
        motion[...] = (24, 8)
    return {"color": _color(name, width, height, xs, ys).astype(_F32), "depth": depth.astype(_F32),
            "motion": motion, "distance": distance}
