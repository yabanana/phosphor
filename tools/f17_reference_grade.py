"""F17 ticket 40: numpy model of the shaper and the look table, the display model, the gate metrics and the CPU rehearsal of
the grading gates GRD-1 to GRD-5. Independent of src/ and shaders/."""

import math
import re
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


def _float(x):
    """float32 stays float32 (the device model), everything else becomes float64."""
    x = numpy.asarray(x)
    return x if x.dtype == numpy.float32 else x.astype(numpy.float64)


def _check_range(ev_min, ev_max):
    if not (math.isfinite(ev_min) and math.isfinite(ev_max) and ev_min < ev_max):
        raise ValueError("ev_min must be finite and below ev_max")


def floor_of(ev_min):
    return GREY * 2.0 ** max(ev_min, EXP_MIN)


def ceil_of(ev_max):
    return GREY * 2.0 ** min(ev_max, EXP_MAX)


def shape(x, ev_min=-12.0, ev_max=12.0, mutant=None):
    _check_range(ev_min, ev_max)
    x = _float(x)
    dt = x.dtype.type
    if mutant == "grade-abs":
        x = numpy.abs(x)
    xc = numpy.clip(x, dt(floor_of(ev_min)), dt(ceil_of(ev_max)))
    u = (numpy.log2(xc / dt(GREY)) - dt(ev_min)) / dt(ev_max - ev_min)
    return numpy.clip(u, dt(0.0), dt(1.0))


def unshape(v, ev_min, ev_max):
    _check_range(ev_min, ev_max)
    v = _float(v)
    dt = v.dtype.type
    e = numpy.clip(dt(ev_min) + v * dt(ev_max - ev_min), dt(EXP_MIN), dt(EXP_MAX))
    return dt(GREY) * numpy.exp2(e)


def identity_lut(n):
    idx = numpy.arange(n, dtype=numpy.float64) / (n - 1)
    b, g, r = numpy.meshgrid(idx, idx, idx, indexing="ij")
    return numpy.stack([r, g, b], axis=-1)


def look_lut(n):
    u = identity_lut(n)
    y = (0.2126 * u[..., 0] + 0.7152 * u[..., 1] + 0.0722 * u[..., 2])[..., None]
    t = numpy.clip(y + LOOK_SATURATION * (u - y), 0.0, 1.0)
    c = t * t * (3.0 - 2.0 * t)
    return numpy.clip(c + numpy.array(LOOK_OFFSET), 0.0, 1.0)


def lut_position(u, n, mutant=None):
    u = _float(u)
    dt = u.dtype.type
    if mutant == "lut-shift":
        return numpy.clip(u * dt(n) - dt(0.5), dt(0.0), dt(n - 1))
    return u * dt(n - 1)


def lut_coord(position, n):
    position = _float(position)
    dt = position.dtype.type
    return (position + dt(0.5)) / dt(n)


def lut_cell(position, n):
    position = _float(position)
    i0 = numpy.minimum(numpy.floor(position), n - 2).astype(numpy.int64)
    return i0, position - i0.astype(position.dtype)


# (offset 1, offset 2, order of the fractions) of the six tetrahedra, in the order of the tests of function 8 of ticket 42.
_TETRA_CASES = (
    ((1, 0, 0), (1, 1, 0), (0, 1, 2)),
    ((1, 0, 0), (1, 0, 1), (0, 2, 1)),
    ((0, 0, 1), (1, 0, 1), (2, 0, 1)),
    ((0, 1, 0), (1, 1, 0), (1, 0, 2)),
    ((0, 1, 0), (0, 1, 1), (1, 2, 0)),
    ((0, 0, 1), (0, 1, 1), (2, 1, 0)),
)


def _tetra_masks(fr, fg, fb):
    a, b, c = fr >= fg, fg >= fb, fr >= fb
    raw = (a & b, a & c, a, b & c, b, numpy.ones_like(a))
    taken = numpy.zeros_like(a)
    masks = []
    for m in raw:
        sel = m & ~taken
        masks.append(sel)
        taken = taken | sel
    return masks


def tetra_weights(f):
    fr, fg, fb = f
    masks = _tetra_masks(numpy.array(fr), numpy.array(fg), numpy.array(fb))
    for k, (o1, o2, order) in enumerate(_TETRA_CASES):
        if masks[k]:
            s = [(fr, fg, fb)[i] for i in order]
            return o1, o2, (1 - s[0], s[0] - s[1], s[1] - s[2], s[2])
    raise AssertionError("unreachable")


def lut_sample(lut, u, mutant=None):
    if mutant not in (None, "lut-shift", "axis-swap", "trilinear"):
        raise ValueError(f"unknown mutant {mutant}")
    lut = numpy.asarray(lut)
    if mutant == "axis-swap":
        lut = lut.transpose(2, 1, 0, 3)
    u = _float(u)
    n = lut.shape[0]
    i0, f = lut_cell(lut_position(u, n, mutant), n)
    rx, gy, bz = i0[..., 0], i0[..., 1], i0[..., 2]
    fr, fg, fb = f[..., 0], f[..., 1], f[..., 2]
    if mutant == "trilinear":
        def corner(r, gg, b):
            return lut[bz + b, gy + gg, rx + r]

        def mix(p, q, t):
            return p + (q - p) * t[..., None]

        lo = mix(mix(corner(0, 0, 0), corner(1, 0, 0), fr), mix(corner(0, 1, 0), corner(1, 1, 0), fr), fg)
        hi = mix(mix(corner(0, 0, 1), corner(1, 0, 1), fr), mix(corner(0, 1, 1), corner(1, 1, 1), fr), fg)
        return mix(lo, hi, fb)
    masks = _tetra_masks(fr, fg, fb)
    o1 = numpy.zeros(f.shape, dtype=numpy.int64)
    o2 = numpy.zeros(f.shape, dtype=numpy.int64)
    srt = numpy.zeros(f.shape, dtype=f.dtype)
    for m, (c1, c2, order) in zip(masks, _TETRA_CASES):
        o1 = numpy.where(m[..., None], numpy.array(c1), o1)
        o2 = numpy.where(m[..., None], numpy.array(c2), o2)
        srt = numpy.where(m[..., None], f[..., list(order)], srt)
    s0, s1, s2 = srt[..., 0], srt[..., 1], srt[..., 2]
    w0, w1, w2, w3 = 1 - s0, s0 - s1, s1 - s2, s2
    c0 = lut[bz, gy, rx]
    c1 = lut[bz + o1[..., 2], gy + o1[..., 1], rx + o1[..., 0]]
    c2 = lut[bz + o2[..., 2], gy + o2[..., 1], rx + o2[..., 0]]
    c3 = lut[bz + 1, gy + 1, rx + 1]
    return c0 * w0[..., None] + c1 * w1[..., None] + c2 * w2[..., None] + c3 * w3[..., None]


def half(a):
    with numpy.errstate(over="ignore", invalid="ignore"):
        return numpy.asarray(a).astype(numpy.float16).astype(numpy.float64)


def grade(image, lut, ev_min=-12.0, ev_max=12.0, storage="half", mutant=None, precision="double"):
    if storage not in ("half", "exact"):
        raise ValueError(f"unknown storage {storage}")
    if precision not in ("double", "single"):
        raise ValueError(f"unknown precision {precision}")
    if mutant not in (None, "lut-shift", "axis-swap", "trilinear", "grade-abs"):
        raise ValueError(f"unknown mutant {mutant}")
    _check_range(ev_min, ev_max)
    dt = numpy.float32 if precision == "single" else numpy.float64
    table = numpy.asarray(lut, dtype=numpy.float64)
    if storage == "half":
        table = half(numpy.clip(table, -65504.0, 65504.0))
    table = table.astype(dt)
    u = shape(numpy.asarray(image).astype(dt), ev_min, ev_max, "grade-abs" if mutant == "grade-abs" else None)
    sampled = lut_sample(table, u, None if mutant == "grade-abs" else mutant)
    out = unshape(sampled, ev_min, ev_max)
    return half(out) if storage == "half" else out


def write_cube(path, lut, title):
    lut = numpy.asarray(lut)
    if lut.ndim != 4 or lut.shape[3] != 3 or lut.shape[0] != lut.shape[1] or lut.shape[1] != lut.shape[2] or not 2 <= lut.shape[0] <= 65:
        raise ValueError("cube: table shape must be (N, N, N, 3) with N in [2, 65]")
    h = half(lut)
    if not numpy.all(numpy.isfinite(h)):
        raise ValueError("cube: value not finite as a half float")
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {lut.shape[0]}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines += [" ".join("%.9g" % float(v) for v in row) for row in h.reshape(-1, 3)]
    Path(path).write_bytes(("\n".join(lines) + "\n").encode("ascii"))


_NUMBER_CHARS = frozenset("0123456789+-.eE")
_KEYWORDS = ("TITLE", "LUT_3D_SIZE", "DOMAIN_MIN", "DOMAIN_MAX")


def _number(token):
    if not token or any(ch not in _NUMBER_CHARS for ch in token):
        return None
    try:
        value = float(token)
    except ValueError:
        return None
    with numpy.errstate(over="ignore"):
        v32 = numpy.float32(value)
    return float(v32) if numpy.isfinite(v32) else None


def _three(tokens, first):
    if len(tokens) != first + 3:
        return None
    values = [_number(t) for t in tokens[first:]]
    return None if any(v is None for v in values) else values


def load_cube(path):
    data = Path(path).read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    seen = {k: False for k in _KEYWORDS}
    dmin, dmax = [0.0] * 3, [1.0] * 3
    size = 0
    started = False
    total = 0
    rows = []
    count = 0

    def start():
        nonlocal started, total
        if not seen["LUT_3D_SIZE"]:
            raise ValueError("cube: missing LUT_3D_SIZE")
        if not all(lo < hi for lo, hi in zip(dmin, dmax)):
            raise ValueError("cube: DOMAIN_MIN must be below DOMAIN_MAX in every component")
        started = True
        total = size**3

    for number, raw in enumerate(data.decode("latin-1").split("\n"), start=1):
        line = raw[:-1] if raw.endswith("\r") else raw
        line = line.strip(" \t")
        if not line or line.startswith("#"):
            continue
        tokens = re.split("[ \t]+", line)
        key = tokens[0]
        where = f"cube: line {number}: "
        if key[0] not in "0123456789+-.":
            if started:
                raise ValueError(where + "keyword after the table data")
            if key == "LUT_1D_SIZE":
                raise ValueError(where + "LUT_1D_SIZE is not supported (3D tables only)")
            if key not in _KEYWORDS:
                raise ValueError(where + f"unknown keyword {key}")
            if seen[key]:
                raise ValueError(where + f"duplicate {key}")
            seen[key] = True
            if key == "LUT_3D_SIZE":
                ok = len(tokens) == 2 and re.fullmatch("[0-9]{1,3}", tokens[1]) is not None and 2 <= int(tokens[1]) <= 65
                if not ok:
                    raise ValueError(where + "LUT_3D_SIZE expects one integer in [2, 65]")
                size = int(tokens[1])
            elif key != "TITLE":
                values = _three(tokens, 1)
                if values is None:
                    raise ValueError(where + f"{key} expects three finite numbers")
                (dmin if key == "DOMAIN_MIN" else dmax)[:] = values
        else:
            if not started:
                start()
            values = _three(tokens, 0)
            if values is None:
                raise ValueError(where + "a table line expects three finite numbers")
            if count < total:
                rows.append(values)
            count += 1
    if not started:
        start()
    if count != total:
        raise ValueError(f"cube: expected {total} table lines, found {count}")
    if dmin != [0.0] * 3 or dmax != [1.0] * 3:
        raise ValueError("cube: domain must be 0..1")
    return numpy.array(rows, dtype=numpy.float64).reshape(size, size, size, 3)


def aces(x):
    x = numpy.maximum(_float(x), 0)
    return numpy.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def tone_map(x, headroom):
    x = _float(x)
    m = aces(x)
    if headroom > 1:
        h = numpy.maximum(x - 1, 0)
        m = m + (headroom - 1) * h / (h + headroom)
    return numpy.clip(m, 0, headroom)


def srgb8(d):
    d = numpy.clip(numpy.asarray(d, dtype=numpy.float64), 0.0, 1.0)
    e = numpy.where(d <= 0.0031308, 12.92 * d, 1.055 * d ** (1.0 / 2.4) - 0.055)
    return numpy.floor(255.0 * e + 0.5).astype(numpy.int64)


def srgb_decode(code):
    c = numpy.asarray(code, dtype=numpy.float64) / 255.0
    return numpy.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _checked(a, b, mask):
    """Both arrays and the mask broadcast to the shape of the arrays; refuses anything that would measure nothing."""
    a, b = numpy.asarray(a), numpy.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} != {b.shape}")
    if a.size == 0:
        raise ValueError("empty arrays")
    if mask is None:
        return a, b, numpy.ones(a.shape, dtype=bool)
    mask = numpy.asarray(mask)
    if mask.dtype != bool:
        raise ValueError("a mask is a boolean array")
    if mask.shape == a.shape[:-1] and mask.shape != a.shape:
        mask = numpy.broadcast_to(mask[..., None], a.shape)
    if mask.shape != a.shape:
        raise ValueError(f"mask shape {mask.shape} does not fit {a.shape}")
    if not mask.any():
        raise ValueError("empty mask")
    return a, b, mask


def rel(a, b, mask=None):
    a, b, mask = _checked(a, b, mask)
    a, b = a.astype(numpy.float64), b.astype(numpy.float64)
    return float(numpy.max((numpy.abs(a - b) / numpy.maximum(numpy.abs(b), E0))[mask]))


def amp(a, b):
    a, b, _ = _checked(a, b, None)
    a, b = a.astype(numpy.float64), b.astype(numpy.float64)
    span = float(b.max() - b.min())
    if span == 0.0:
        raise ValueError("b is constant")
    return float(numpy.max(numpy.abs(a - b)) / span)


def codes(a, b, mask=None):
    a, b, mask = _checked(a, b, mask)
    return int(numpy.max(numpy.abs(a.astype(numpy.int64) - b.astype(numpy.int64))[mask]))


def count(a, b):
    a, b, _ = _checked(a, b, None)
    return int(numpy.count_nonzero(numpy.any(a != b, axis=-1)))


def record(gate, command, value, control_value, floor, integer=False):
    cast = int if integer else float
    value, control_value, floor = cast(value), cast(control_value), cast(floor)
    noise = max(value, floor)
    threshold = math.sqrt(noise * control_value)
    return {"gate": gate, "command": command, "value": value, "control_value": control_value, "noise": noise,
            "threshold": int(math.floor(threshold)) if integer else threshold}


def count_record(gate, command, value, control_value):
    return {"gate": gate, "command": command, "value": int(value), "control_value": int(control_value), "noise": 0,
            "threshold": 0}


def margin_ok(rec):
    if rec["noise"] == 0:
        return bool(rec["value"] == 0 and rec["control_value"] > 0)
    return bool(rec["control_value"] >= 9 * rec["noise"])


def main(argv=None):
    return 2


if __name__ == "__main__":
    sys.exit(main())
