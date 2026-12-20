"""F17 ticket 47b: grading rig. Value classes of the gamut chart, range-policy prediction and SDR/EDR coherence measures."""

import numpy

GREY = 0.18


def bounds(ev_min, ev_max):
    return (float(GREY * 2.0 ** ev_min), float(GREY * 2.0 ** ev_max))


def classes(s21, ev_min, ev_max):
    s = numpy.asarray(s21, dtype=numpy.float64)
    lo, hi = bounds(ev_min, ev_max)
    return {
        "negative": s < -2.0 * lo,
        "below": (s >= 0.0) & (s < lo),
        "above": s > hi,
        "inside": numpy.all((s >= lo) & (s <= hi), axis=-1),
    }


def outside(s21, ev_min, ev_max):
    s = numpy.asarray(s21, dtype=numpy.float64)
    lo, hi = bounds(ev_min, ev_max)
    return (s < lo) | (s > hi)


def chart_valid(s21, ev_min, ev_max, minimum=64):
    c = classes(s21, ev_min, ev_max)
    counts = {k: int(v.sum()) for k, v in c.items()}
    return (all(n >= minimum for n in counts.values()), counts)


def range_policy(s21, ev_min, ev_max):
    s = numpy.asarray(s21, dtype=numpy.float64)
    lo, hi = bounds(ev_min, ev_max)
    return numpy.clip(s, lo, hi)


def coherence(s28_sdr, s28_edr, png_sdr, png_edr):
    a = numpy.asarray(s28_sdr, dtype=numpy.float64)
    b = numpy.asarray(s28_edr, dtype=numpy.float64)
    p_sdr = numpy.asarray(png_sdr, dtype=numpy.int64)
    p_edr = numpy.asarray(png_edr, dtype=numpy.int64)
    low = a <= 1.0
    high = a > 1.0
    c2_members = int(low.sum())
    c3_members = int(high.sum())
    c2_codes = int(numpy.abs(p_edr - p_sdr)[low].max()) if c2_members else 0
    c3_darker = int((p_sdr - p_edr).max())
    return {
        "c1_count": int(numpy.any(a != b, axis=-1).sum()),
        "c2_members": c2_members,
        "c2_codes": c2_codes,
        "c3_members": c3_members,
        "c3_darker": c3_darker,
        "codes": max(c2_codes, c3_darker, 0),
        "valid": bool(c2_members >= 64 and c3_members >= 64),
    }
