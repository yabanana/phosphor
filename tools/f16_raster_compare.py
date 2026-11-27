"""F16 ticket 25b (decision 12, RAS-1 / RAS-2): the metric of the raster-transport keys of tools/f16_keys/25b.py.  The thresholds are read
from the `thresholds` argument (tools/f16_thresholds.json through f16_reference.load_thresholds()); nothing here holds one.
"""
import math

import numpy as np

CAMERA_Z = 4.0
CAMERA_Y = 1.0
BACKDROP_DISTANCE = 7.0
TAN_HALF_FOV = math.tan(math.radians(30.0))
PANES = {}
CHECKERS = {}
EROSION = 2
MITSUBA_SPP = 1024
NOISE_DIVISOR = 3


def view_rays(width, height):
    return np.zeros((height, width)), np.zeros((height, width))


def pane_map(rig, width, height):
    return np.full((height, width), -1, dtype=np.int32)


def erode_same(instance_map, radius=EROSION):
    return np.zeros(instance_map.shape, dtype=bool)


def backdrop_misses(roi, checker="narrow"):
    return 0


def stats(e):
    return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}


def ras_metric(candidate, reference, roi, mask, thresholds):
    return {}, np.zeros(0)


def per_pane(e, roi, panes):
    return []


def noise(a, b, roi, gate, thresholds):
    return {"mean": 0.0, "p95": 0.0, "noisy": False}


def references_agree(rt, reference, masks, objects):
    return {"pass": False, "worst_mean": 0.0, "worst_p95": 0.0}


def raster_reference(snapshot, opaque, out, control=None):
    return {}


def mitsuba_reference(snapshot, out, seed, controls):
    return {}
