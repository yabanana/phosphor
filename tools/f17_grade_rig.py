"""F17 ticket 47b: grading rig. Value classes of the gamut chart, range-policy prediction and SDR/EDR coherence measures."""

import numpy

GREY = 0.18


def bounds(ev_min, ev_max):
    return (0.0, 0.0)


def classes(s21, ev_min, ev_max):
    s = numpy.asarray(s21, dtype=numpy.float64)
    return {
        "negative": numpy.zeros(s.shape, dtype=bool),
        "below": numpy.zeros(s.shape, dtype=bool),
        "above": numpy.zeros(s.shape, dtype=bool),
        "inside": numpy.zeros(s.shape[:2], dtype=bool),
    }


def outside(s21, ev_min, ev_max):
    s = numpy.asarray(s21, dtype=numpy.float64)
    return numpy.zeros(s.shape, dtype=bool)


def chart_valid(s21, ev_min, ev_max, minimum=64):
    return (False, {"negative": 0, "below": 0, "above": 0, "inside": 0})


def range_policy(s21, ev_min, ev_max):
    return numpy.zeros_like(numpy.asarray(s21, dtype=numpy.float64))


def coherence(s28_sdr, s28_edr, png_sdr, png_edr):
    return {"c1_count": 0, "c2_members": 0, "c2_codes": 0, "c3_members": 0, "c3_darker": 0, "codes": 0, "valid": False}
