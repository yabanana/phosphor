"""F16 ticket 26 (brief 26a1): the layer helpers of the raster-transport keys of tools/f16_keys/26.py.

RED STUB (brief 26a1 step 1): every name of item 2 is present and returns zeros, empty arrays or -1 maps; the code commit replaces it.
"""
import pathlib
import sys

import numpy as np

_TOOLS = str(pathlib.Path(__file__).resolve().parent)
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
import f16_reference as ref  # noqa: E402
import f16_raster_compare as compare  # noqa: E402

OVERLAP_RIG = "ras-thin-overlap"
OVERLAP_FRONT = "ras-thin-smooth"
OVERLAP_COPY = (1.45, 1.65, 1.0, 1.0, -0.3)
CONSTANTS = (1.0, 2.0)
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


def quad_map(quads, width, height):
    return np.full((height, width), -1, dtype=np.int32)


def overlap_maps(width, height):
    empty = np.zeros((height, width), dtype=bool)
    return {"front": np.full((height, width), -1, dtype=np.int32), "copy": empty, "label": np.full((height, width), -1, dtype=np.int32),
            "mask": empty, "roi": empty, "union": empty}


def luminance(rgb):
    return np.zeros(np.asarray(rgb).shape[:-1], dtype=np.float64)


def constant_image(value, width, height):
    return np.zeros((height, width, 3), dtype=np.float32)


def layer_terms(snapshot, out, width, height):
    return {"x": np.zeros((height, width, 3)), "ar": np.zeros((height, width, 3)), "mask": np.zeros((height, width), dtype=bool)}


def scalar_expectation(terms, opaque):
    return np.zeros(np.asarray(opaque).shape, dtype=np.float64)


def two_row_model(front, back, opaque):
    zeros = np.zeros(np.asarray(opaque).shape, dtype=np.float64)
    return zeros, zeros.copy()


def negative_pixels(image, region=None):
    return 0


def nonfinite_pixels(image):
    return 0


def outside_glass(mask, radius=compare.EROSION):
    return np.zeros(np.asarray(mask).shape, dtype=bool)


def differing_pixels(a, b, region=None):
    return 0
