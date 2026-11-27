#!/usr/bin/env python3
"""F16 ticket 14a (brief 14a1): STUB of the LIT-1 metric tool (red commit)."""
import numpy as np


def grid_mask(width=1280, height=720):
    return np.zeros((height, width), dtype=bool)


def pane_mask(width=1280, height=720):
    return np.zeros((height, width), dtype=bool)


def erode(mask):
    return np.zeros_like(mask)


def lit1(candidate, reference, mask, thresholds):
    return {"mask_pixels": 0, "roi_pixels": 0, "kept_fraction": 0.0, "void": True, "floor": 0.0, "p99": 0.0, "max": 0.0}


def exact(a, b, mask):
    return {"pixels": 0, "differing": 0}
