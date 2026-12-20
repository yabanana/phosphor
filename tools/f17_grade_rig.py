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
    return {"c1_count": 0, "c2_members": 0, "c2_codes": 0, "c3_members": 0, "c3_darker": 0, "codes": 0, "valid": False}
