"""F17 ticket 40b: numpy model of chromatic aberration, vignette and grain (decision D12), the display operator chain
(decision D02) and the CPU rehearsal of the lens gates LNS-1 to LNS-5. Independent of src/ and shaders/."""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy  # noqa: E402

import f12_reference  # noqa: E402
import f17_fixtures  # noqa: E402
import f17_reference_grade  # noqa: E402
from f17_reference_grade import (  # noqa: E402
    E0, Q, amp, codes, count, count_record, grade, half, load_cube, margin_ok, record, rel, srgb8, srgb_decode,
    tone_map,
)

CA_MAX_SCALE = 0.01
GRAIN_RESPONSE = 0.8


M32 = 0xFFFFFFFF
COMMAND = "{NPY} tools/f17_reference_lens.py rehearse --out .scratch/f17/rehearsal"
MUTANTS = ("lut-shift", "grade-abs", "axis-swap", "ca-swap", "vignette-cos2")


def _out(v):
    """A zero-dimensional result becomes a Python float; arrays stay arrays."""
    v = numpy.asarray(v)
    return float(v) if v.ndim == 0 else v


def _check(value, allowed, what):
    if value not in allowed:
        raise ValueError(f"unknown {what} {value!r}")


def ca_scale(channel, strength, mutant=None):
    _check(mutant, (None, "ca-swap"), "mutant")
    k = CA_MAX_SCALE * strength
    if mutant == "ca-swap":
        k = -k
    return float((1.0 + k, 1.0, 1.0 - k)[channel])


def ca_coord(p, size, scale):
    return size / 2 + (p - size / 2) * scale


def bilinear(plane, x, y, weights="exact"):
    _check(weights, ("exact", "q8"), "weights")
    plane = numpy.asarray(plane)
    h, w = plane.shape
    fx = numpy.asarray(x) - 0.5
    fy = numpy.asarray(y) - 0.5
    x0f = numpy.floor(fx)
    y0f = numpy.floor(fy)
    a = fx - x0f
    b = fy - y0f
    if weights == "q8":
        a = numpy.round(a * 256) / 256
        b = numpy.round(b * 256) / 256
    x0 = x0f.astype(numpy.int64)
    y0 = y0f.astype(numpy.int64)
    xa = numpy.clip(x0, 0, w - 1)
    xb = numpy.clip(x0 + 1, 0, w - 1)
    ya = numpy.clip(y0, 0, h - 1)
    yb = numpy.clip(y0 + 1, 0, h - 1)
    v = ((1 - a) * (1 - b) * plane[ya, xa] + a * (1 - b) * plane[ya, xb]
         + (1 - a) * b * plane[yb, xa] + a * b * plane[yb, xb])
    return _out(v)


def _dtype(precision):
    _check(precision, ("double", "single"), "precision")
    return numpy.float32 if precision == "single" else numpy.float64


def chromatic_aberration(image, strength, mutant=None, weights="exact", precision="double"):
    _check(mutant, (None, "ca-swap"), "mutant")
    dt = _dtype(precision)
    img = numpy.asarray(image).astype(dt)
    h, w = img.shape[:2]
    out = img.copy()
    xc = numpy.arange(w).astype(dt) + dt(0.5)
    yc = numpy.arange(h).astype(dt) + dt(0.5)
    for c in (0, 2):
        s = dt(ca_scale(c, strength, mutant))
        xs = ca_coord(xc, w, s)[None, :]
        ys = ca_coord(yc, h, s)[:, None]
        out[..., c] = bilinear(img[..., c], xs, ys, weights)
    return out.astype(numpy.float64)


def vignette_cos4(p, size, tan_half_fov_y, aspect, mutant=None):
    _check(mutant, (None, "vignette-cos2"), "mutant")
    px, py = p
    w, h = size
    nx = (2 * px / w - 1) * aspect * tan_half_fov_y
    ny = (2 * py / h - 1) * tan_half_fov_y
    c2 = 1 / (1 + nx * nx + ny * ny)
    return _out(c2 if mutant == "vignette-cos2" else c2 * c2)


def vignette(image, strength, tan_half_fov_y, mutant=None, precision="double"):
    _check(mutant, (None, "vignette-cos2"), "mutant")
    dt = _dtype(precision)
    img = numpy.asarray(image).astype(dt)
    h, w = img.shape[:2]
    px = (numpy.arange(w).astype(dt) + dt(0.5))[None, :]
    py = (numpy.arange(h).astype(dt) + dt(0.5))[:, None]
    cos4 = vignette_cos4((px, py), (w, h), dt(tan_half_fov_y), dt(w / h), mutant)
    factor = dt(1) - dt(strength) * (dt(1) - cos4)
    return (img * factor[..., None]).astype(numpy.float64)


_vignette = vignette


def hash32(x):
    if isinstance(x, numpy.ndarray) and x.ndim > 0:
        x = x.astype(numpy.uint32)
        x = x ^ (x >> numpy.uint32(16))
        x = x * numpy.uint32(0x7FEB352D)
        x = x ^ (x >> numpy.uint32(15))
        x = x * numpy.uint32(0x846CA68B)
        return x ^ (x >> numpy.uint32(16))
    x = int(x) & M32
    x ^= x >> 16
    x = x * 0x7FEB352D & M32
    x ^= x >> 15
    x = x * 0x846CA68B & M32
    x ^= x >> 16
    return int(x)


def _word(v):
    if numpy.ndim(v) == 0:
        return int(v) & M32
    return numpy.asarray(v).astype(numpy.uint32)


def grain_hash(px, py, frame, seed, mutant=None):
    _check(mutant, (None, "grain-unseeded"), "mutant")
    s = 0 if mutant == "grain-unseeded" else int(seed)
    h = hash32((s + 0x9E3779B9) & M32)
    for v in (frame, py, px):
        h = hash32(h ^ _word(v))
    return h


def grain_value(h):
    if isinstance(h, numpy.ndarray) and h.ndim > 0:
        return (h.astype(numpy.uint32) >> numpy.uint32(8)).astype(numpy.float64) / 8388608.0 - 1.0
    return (int(h) >> 8) / 8388608.0 - 1.0


def grain_amplitude(y, strength):
    t = numpy.clip(y, 0.0, 1.0)
    return _out(strength * t * (1.0 - GRAIN_RESPONSE * numpy.sqrt(t)))


def _grain_apply(display, g, strength, headroom):
    display = numpy.asarray(display, dtype=numpy.float64)
    lum = 0.2126 * display[..., 0] + 0.7152 * display[..., 1] + 0.0722 * display[..., 2]
    a = grain_amplitude(lum, strength)
    return numpy.clip(display + (numpy.asarray(g) * a)[..., None], 0.0, headroom)


def grain(display, strength, seed, frame, headroom=1.0, mutant=None):
    _check(mutant, (None, "grain-unseeded"), "mutant")
    display = numpy.asarray(display, dtype=numpy.float64)
    h, w = display.shape[:2]
    g = grain_value(grain_hash(numpy.arange(w)[None, :], numpy.arange(h)[:, None], frame, seed, mutant))
    return _grain_apply(display, g, strength, headroom)


def display_ops(image, ca=0.0, vignette=0.0, lut=None, ev_min=-12.0, ev_max=12.0,
                tan_half_fov_y=math.tan(math.radians(30.0)), storage="half", mutant=None, precision="double",
                weights="exact"):
    _check(mutant, (None,) + MUTANTS, "mutant")
    _check(storage, ("half", "exact"), "storage")
    cur = image
    if ca > 0:
        cur = chromatic_aberration(cur, ca, mutant if mutant == "ca-swap" else None, weights, precision)
        if storage == "half":
            cur = half(cur)
    if vignette > 0:
        cur = _vignette(cur, vignette, tan_half_fov_y, mutant if mutant == "vignette-cos2" else None, precision)
        if storage == "half":
            cur = half(cur)
    if lut is not None:
        gm = mutant if mutant in ("lut-shift", "grade-abs", "axis-swap") else None
        cur = grade(cur, lut, ev_min, ev_max, storage, gm, precision)
    return cur


def literals():
    t = math.tan(math.radians(30.0))
    size = (1920, 1080)
    aspect = 1920 / 1080
    pts = ((960.0, 540.0), (0.5, 0.5), (1919.5, 539.5), (959.5, 0.5))
    ones = numpy.ones((1080, 1920, 3))
    factor = float(_vignette(ones, 0.5, t)[0, 0, 0])
    cases = (((0.18,) * 3, 0.5, 1.0, 1.0), ((1.0, 0.0, 0.0), -1.0, 1.0, 1.0), ((1.0, 0.2, 0.2), 1.0, 1.0, 2.0))
    grain_in = ((0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (640, 360, 30, 7),
                (640, 360, 30, 0))
    return {
        "ca_scale": [[[c, 0.5, m], ca_scale(c, 0.5, m)] for c, m in ((0, None), (1, None), (2, None), (0, "ca-swap"))],
        "ca_coord": [[[p, 1920, s], ca_coord(p, 1920, s)] for p, s in ((480.5, 1.005), (480.5, 0.995), (0.5, 1.005))],
        "vignette_cos4": [[[list(p), list(size), t, aspect, None], vignette_cos4(p, size, t, aspect)] for p in pts]
        + [[[[0.5, 0.5], list(size), t, aspect, "vignette-cos2"],
            vignette_cos4((0.5, 0.5), size, t, aspect, "vignette-cos2")],
           [[[0.5, 0.5], list(size), t, 1.0, None], vignette_cos4((0.5, 0.5), size, t, 1.0)]],
        "vignette_factor": [[[[0.5, 0.5], list(size), t, 0.5], factor]],
        "hash32": [[[x], hash32(x)] for x in (0, 1, 2)],
        "grain_hash": [[list(a), grain_hash(*a)] for a in grain_in],
        "grain_value": [[[h], grain_value(h)] for h in (0x41F39E5E, 0xC3FA47E1, 0, 0x80000000, 0xFFFFFFFF)],
        "grain_amplitude": [[[y, 1.0], grain_amplitude(y, 1.0)] for y in (0.0, 0.18, 0.25, 0.5, 0.75, 1.0, 2.0)],
        "grain_apply": [[[list(c), g, s, hr],
                         [float(v) for v in _grain_apply(numpy.array(c).reshape(1, 1, 3), numpy.array([[g]]), s, hr)[0, 0]]]
                        for c, g, s, hr in cases],
    }


def _num(x):
    return repr(float(x))


def rehearse(out_dir, write=print):
    xe = half(f17_fixtures.fixture("edge", 1280, 720)["color"].astype(numpy.float64))
    xc = half(f17_fixtures.fixture("gamut-chart", 1280, 720)["color"].astype(numpy.float64))
    t = math.tan(math.radians(30.0))
    d = tone_map(xc, 1)
    records = []

    # LNS-1: chromatic aberration, device model against the exact reference.
    ref1 = half(chromatic_aberration(xe, 0.5))

    def dev1(mutant=None):
        return half(chromatic_aberration(xe, 0.5, mutant, "q8", "single"))

    records.append(record("LNS-1", COMMAND, amp(dev1(), ref1), amp(dev1("ca-swap"), ref1), Q))
    # LNS-2: vignette.
    ref2 = half(vignette(xc, 0.5, t))
    mask2 = numpy.abs(ref2) >= E0

    def dev2(mutant=None):
        return half(vignette(xc, 0.5, t, mutant, "single"))

    records.append(record("LNS-2", COMMAND, rel(dev2(), ref2, mask2), rel(dev2("vignette-cos2"), ref2, mask2), Q))
    # LNS-3: the grain the evaluator predicts from the 8-bit capture, searched over the frame index.
    d8 = srgb8(d)
    base = srgb_decode(d8)
    predicted = {s: [srgb8(grain(base, 0.5, s, f)) for f in range(8)] for s in (1, 2)}

    def g_png(seed, mutant=None):
        return srgb8(grain(d, 0.5, seed, 7, mutant=mutant))

    def dist(png, seed):
        return min(codes(png, m) for m in predicted[seed])

    v3 = max(dist(g_png(1), 1), dist(g_png(2), 2))
    c3 = min(dist(g_png(1, "grain-unseeded"), 1), dist(g_png(2, "grain-unseeded"), 2))
    records.append(record("LNS-3", COMMAND, v3, c3, 1, integer=True))
    # LNS-4: with every strength 0 the chain is the identity; a vignette breaks it.
    want4 = srgb8(tone_map(xc, 1))
    records.append(count_record("LNS-4", COMMAND,
                                count(srgb8(tone_map(display_ops(xc, ca=0, vignette=0), 1)), want4),
                                count(srgb8(tone_map(display_ops(xc, ca=0, vignette=0.5), 1)), want4)))
    # LNS-5: the grain is deterministic, depends on the seed and is absent at strength 0.
    g1 = g_png(1)
    v5 = max(count(g1, g_png(1)), count(srgb8(grain(d, 0, 1, 7)), d8))
    c5 = min(count(g1, g_png(2)), count(g1, d8))
    records.append(count_record("LNS-5", COMMAND, v5, c5))

    status = 0
    bad = []
    for rec in records:
        margin = rec["control_value"] / rec["noise"] if rec["noise"] else float("inf")
        write(f"{rec['gate']} value {_num(rec['value'])} control {_num(rec['control_value'])} noise {_num(rec['noise'])} "
              f"threshold {_num(rec['threshold'])} margin {_num(margin)}")
        if not margin_ok(rec):
            bad.append(rec["gate"])
    for gate in bad:
        write(f"MARGIN {gate}")
        status = 1
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for rec in records:
        if margin_ok(rec):
            (out / f"{rec['gate']}.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(prog="f17_reference_lens.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("literals")
    ap = sub.add_parser("apply")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--ca", type=float, default=0.0)
    ap.add_argument("--vignette", type=float, default=0.0)
    ap.add_argument("--fov-y", type=float, default=60.0)
    ap.add_argument("--lut", default=None)
    ap.add_argument("--ev-min", type=float, default=-12.0)
    ap.add_argument("--ev-max", type=float, default=12.0)
    ap.add_argument("--mutant", choices=MUTANTS, default=None)
    ap.add_argument("--storage", choices=("exact", "half"), default="half")
    rh = sub.add_parser("rehearse")
    rh.add_argument("--out", required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.cmd == "literals":
        print(json.dumps(literals(), indent=1, sort_keys=True))
        return 0
    if args.cmd == "apply":
        image = f12_reference.read_pfm(args.input).astype(numpy.float64)
        lut = load_cube(args.lut) if args.lut else None
        result = display_ops(image, args.ca, args.vignette, lut, args.ev_min, args.ev_max,
                             math.tan(math.radians(args.fov_y) / 2), args.storage, args.mutant)
        f12_reference.write_pfm(args.output, result)
        return 0
    return rehearse(args.out)


if __name__ == "__main__":
    sys.exit(main())
