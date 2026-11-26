#!/usr/bin/env python3
"""F16 ticket 33a: the independent particle image reference -- RED STUB (the implementation follows in the reference commit)."""
from __future__ import annotations

import pathlib

import numpy as np

PARTICLE_BYTES = 48
EMITTER_WORDS = 52
PARAMS_WORDS = 64
EMITTER_FLAG_ADDITIVE = 1
EMITTER_FLAG_LIT = 4
EMITTER_FLAG_VALID = 8
PARTICLE_PARAM_SORT = 1
PARTICLE_GROUP = 32
PARTICLE_SORT_SLICES = 1024
OIT_ROWS = 4
PARTICLE_DTYPE = np.dtype([("position", "<f4", 3), ("age", "<f4"), ("velocity", "<f4", 3), ("lifetime", "<f4"), ("birth", "<u4"),
                           ("emitter", "<u4"), ("size", "<f4"), ("flags", "<u4")])
LUMA = (0.2126, 0.7152, 0.0722)
THRESHOLDS_PATH = pathlib.Path(__file__).resolve().parent / "f16_thresholds.json"
SUM_BOUND = 1e-3
SUM_BOUND_DERIVED = 1e-5
EXACT = 1e-12
JITTER_TOLERANCE = 1e-9


class ReferenceRefused(ValueError):
    """The input is outside the model (exit 2)."""


def read_pfm(path):
    return None


def write_pfm(path, image):
    return None


def read_camera(snapshot):
    return None


def read_dump(directory, frame):
    return None


def make_dump(particles, emitters, params, order=None, frame=0, step=1, capacity=4096):
    return None


def life_fraction(age, lifetime):
    return None


def mix(a, b, f):
    return None


def radius(size, size_start, size_end, f):
    return None


def coverage(u, v):
    return None


def row(tint, w, flags):
    return None


def look(dump):
    return {}


def view_row(dump, camera=None):
    return None


def slice_shift(key_min, key_max, slices):
    return None


def slices(dump, camera=None):
    return {}


def rule_order(dump, camera=None):
    return None


def drawn(dump, camera=None):
    return None


def count(dump, camera=None):
    return {}


def skip_group_deficit(dump):
    return None


def screen(dump, camera):
    return {}


def render(dump, camera, background, control=None):
    return None


def luminance(image):
    return None


def relative_error(candidate, reference, roi, floor_fraction):
    return None


def par4_judge(engine, result, thresholds=None):
    return {}


def selftest():
    return {}


def main(argv=None):
    return 2
