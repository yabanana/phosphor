#!/usr/bin/env python3
"""F16 ticket 14a (brief 14a1): the metric of LIT-1 and of the light-limit key.

The analytic masks of the two lit rigs (the sphere grid seen from (0, 2, 5.5), the pane seen from (0, 1.5, 4); 1280 x 720, vertical
field of view 60 degrees, native: no jitter), the LIT-1 relative-error metric on the 1-pixel eroded mask, and the float32 bit
comparison of the light-limit key.

  python3 -I tools/f16_lit_compare.py CANDIDATE.pfm REFERENCE.pfm --rig grid     (prints the lit1 dict as JSON)
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np

TAN_HALF_FOV = math.tan(math.radians(30.0))
SPHERE_RADIUS = 0.4


def _directions(width, height):
    """(sx, sy): the ray through the pixel centre of (row j, column i) is (sx, sy, -1) (forward -Z, right +X, up +Y)."""
    i = np.arange(width, dtype=np.float64)
    j = np.arange(height, dtype=np.float64)
    sx = (2.0 * (i + 0.5) / width - 1.0) * TAN_HALF_FOV * width / height
    sy = (1.0 - 2.0 * (j + 0.5) / height) * TAN_HALF_FOV
    return np.broadcast_to(sx[None, :], (height, width)), np.broadcast_to(sy[:, None], (height, width))


def grid_mask(width=1280, height=720, columns=range(7)):
    """True where the ray from (0, 2, 5.5) hits one of the 35 spheres of radius 0.4 at (-3 + column, row, 0).  F16 ticket 14b: only the
    spheres of `columns` (lit-features: 1..5, specular-grid-sun's five; lit-textured-tt: column 0); the default is ticket 14a's 35."""
    sx, sy = _directions(width, height)
    origin = np.array([0.0, 2.0, 5.5])
    a = sx * sx + sy * sy + 1.0
    mask = np.zeros((height, width), dtype=bool)
    for row in range(5):
        for column in columns:
            oc = origin - np.array([-3.0 + column, float(row), 0.0])
            b = oc[0] * sx + oc[1] * sy - oc[2]
            c = float(oc @ oc) - SPHERE_RADIUS * SPHERE_RADIUS
            disc = b * b - a * c
            root = (-b - np.sqrt(np.maximum(disc, 0.0))) / a
            mask |= (disc >= 0.0) & (root > 0.0)
    return mask


def plane_mask(width, height, distance, centre, half_extent=2.0):
    """F16 ticket 14b: True where the world point under the pixel centre on z = 0 lies on the COLOR_0 plane of
    tools/f15_vertex_color_check.py (|x| <= half_extent and |y| <= half_extent, SIZE / 2 = 2 m), for the head-on corpus rig of camera
    distance `distance` looking at `centre` (the engine log's CORPUS_RIG line): the generator's world_of_pixel, vectorised."""
    depth = distance + centre[2]
    half_h = depth * TAN_HALF_FOV
    half_w = half_h * width / height
    x = centre[0] + ((np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0) * half_w
    y = centre[1] + (1.0 - (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0) * half_h
    return (np.abs(y)[:, None] <= half_extent) & (np.abs(x)[None, :] <= half_extent)


def pane_mask(width=1280, height=720):
    """True where the ray from (0, 1.5, 4) meets z = 0 inside |x| <= 1.5, |y - 1.5| <= 1.5."""
    sx, sy = _directions(width, height)
    return (np.abs(4.0 * sx) <= 1.5) & (np.abs(4.0 * sy) <= 1.5)


def erode(mask):
    """A pixel stays True when it and its 8 neighbours are True (the image border counts as False)."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, 1, constant_values=False)
    out = np.ones_like(mask)
    for dy in range(3):
        for dx in range(3):
            out &= padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return out


def _reference():
    tools = str(pathlib.Path(__file__).resolve().parent)
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import f16_reference
    return f16_reference


def lit1(candidate, reference, mask, thresholds):
    """The LIT-1 numbers on roi = erode(mask): relative luminance error p99 and max (decision 12), the kept fraction and `void`."""
    ref = _reference()
    mask = np.asarray(mask, dtype=bool)
    roi = erode(mask)
    mask_pixels, roi_pixels = int(mask.sum()), int(roi.sum())
    kept = roi_pixels / mask_pixels if mask_pixels else 0.0
    void = bool(kept < thresholds["common"]["roi_min_fraction"])
    if roi_pixels == 0:
        return {"mask_pixels": mask_pixels, "roi_pixels": roi_pixels, "kept_fraction": float(kept), "void": True,
                "floor": 0.0, "p99": 0.0, "max": 0.0}
    e, floor = ref.relative_error(candidate, reference, roi, thresholds["common"]["floor_fraction"])
    return {"mask_pixels": mask_pixels, "roi_pixels": roi_pixels, "kept_fraction": float(kept), "void": void,
            "floor": float(floor), "p99": float(np.percentile(e, 99)), "max": float(e.max())}


def exact(a, b, mask):
    """Float32 bit comparison of the three channels over `mask`; a pixel differs when any channel's bits differ."""
    mask = np.asarray(mask, dtype=bool)
    ba = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)[mask]
    bb = np.ascontiguousarray(b, dtype=np.float32).view(np.uint32)[mask]
    return {"pixels": int(mask.sum()), "differing": int((ba != bb).any(axis=1).sum())}


# ticket 15a (brief 15a1): red stubs
def shadow_rig(width=1280, height=720):
    return np.zeros((height, width), dtype=bool), np.zeros((height, width), dtype=bool)


def dilate(mask, radius):
    return np.zeros_like(np.asarray(mask, dtype=bool))


def lit2(candidate, reference, visible, shadow, thresholds):
    return {"mask_pixels": 0, "band_pixels": 0, "roi_pixels": 0, "kept_fraction": 0.0, "void": True, "floor": 0.0, "p99": 0.0, "max": 0.0}
# end ticket 15a (brief 15a1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidate")
    parser.add_argument("reference")
    parser.add_argument("--rig", required=True, choices=["grid", "pane"])
    args = parser.parse_args(argv)
    ref = _reference()
    candidate, reference = ref.read_pfm(args.candidate), ref.read_pfm(args.reference)
    if candidate.shape != reference.shape:
        print(f"f16_lit_compare: the captures differ in size ({candidate.shape} vs {reference.shape})", file=sys.stderr)
        return 2
    height, width = reference.shape[:2]
    mask = grid_mask(width, height) if args.rig == "grid" else pane_mask(width, height)
    print(json.dumps(lit1(candidate, reference, mask, ref.load_thresholds())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
