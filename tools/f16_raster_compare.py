"""F16 ticket 25b (decision 12, RAS-1 / RAS-2): the metric and the reference seams of the raster-transport keys of tools/f16_keys/25b.py.

The thresholds are read from the `thresholds` argument (tools/f16_thresholds.json through f16_reference.load_thresholds(): `gates.ras1`,
`gates.ras2`, `common.floor_fraction`, `common.roi_min_fraction`); nothing here holds one except the noise divisor of decision 12 ("below
one third of the gate", residue W5-R6).  The geometry constants duplicate the rigs of `TransparencyValidation::rasterScenarios()`
(src/testbench/transparency_validation.{h,cpp}): a bench change updates both, and the doctests and tools/test_f16_keys_25b.py pin each side
from typed literals.  The reference tools run in process through their `main`; nothing here starts a process.
"""
import json
import math
import pathlib
import sys

import numpy as np

_TOOLS = str(pathlib.Path(__file__).resolve().parent)
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
import f16_reference as ref  # noqa: E402

CAMERA_Z = 4.0
CAMERA_Y = 1.0
BACKDROP_DISTANCE = 7.0  # camera z 4 to the checker at z = -3
TAN_HALF_FOV = math.tan(math.radians(30.0))  # fov_y 60 degrees
# (centre x, centre y, width, height) of each pane at z = 0, in the order of the bench's pane tables.
_FOUR = ((-0.65, 1.65, 1.0, 1.0), (0.65, 1.65, 1.0, 1.0), (-0.65, 0.35, 1.0, 1.0), (0.65, 0.35, 1.0, 1.0))
PANES = {"ras-thin-smooth": _FOUR, "ras-thin-rough": _FOUR, "ras-blended-pane": ((-0.65, 1.0, 1.0, 1.0), (0.65, 1.0, 1.0, 1.0)),
         "ras-budget-pane": ((-2.055, 1.0, 4.11, 4.62),)}
# (x0, x1, y0, y1) of the emissive checker at z = -3.
CHECKERS = {"narrow": (-4.8, 4.8, -1.2, 5.2), "wide": (-9.6, 9.6, -2.4, 10.4)}
EROSION = 2  # the F15 same-instance rule (tools/f15_transmission_reference.py:106)
MITSUBA_SPP = 1024  # the ticket's sample count; raised by x4 steps only by a later commit when the noise rule says so
NOISE_DIVISOR = 3  # decision 12: below one third of the gate


def view_rays(width, height):
    """(dx, dy) float64 (height, width), top row first: the pixel-centre ray through (row j, column i) meets the plane z = CAMERA_Z - d
    at x = d dx, y = CAMERA_Y + d dy (the camera looks along -Z, up is +Y)."""
    i = np.arange(width, dtype=np.float64)
    j = np.arange(height, dtype=np.float64)
    row = (2.0 * (i + 0.5) / width - 1.0) * TAN_HALF_FOV * width / height
    column = (1.0 - 2.0 * (j + 0.5) / height) * TAN_HALF_FOV
    return np.tile(row, (height, 1)), np.tile(column.reshape(height, 1), (1, width))


def pane_map(rig, width, height):
    """int32 (height, width): k where the pixel-centre ray meets z = 0 inside pane k, -1 elsewhere (KeyError for an unknown rig)."""
    panes = PANES[rig]
    dx, dy = view_rays(width, height)
    x, y = CAMERA_Z * dx, CAMERA_Y + CAMERA_Z * dy
    out = np.full((height, width), -1, dtype=np.int32)
    for k, (cx, cy, w, h) in enumerate(panes):
        inside = (np.abs(x - cx) <= w / 2.0) & (np.abs(y - cy) <= h / 2.0)
        out[inside & (out < 0)] = k
    return out


def halves_map(width, height):
    """int32 (height, width): 0 in the columns left of the centre column, 1 from it on (slab 0 is left of the centre, slab 1 right of it:
    centres at columns 523 and 757 at 1280 x 720)."""
    out = np.zeros((height, width), dtype=np.int32)
    out[:, width // 2:] = 1
    return out


def write_srgb8(path, image):
    """A binary P6 PPM, rows top first: the 8-bit sRGB encoding of the linear image clamped to [0, 1] (non-finite values as 0)."""
    x = np.clip(np.nan_to_num(np.asarray(image, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    pixels = np.round(s * 255.0).astype(np.uint8)
    height, width = pixels.shape[:2]
    pathlib.Path(path).write_bytes(f"P6\n{width} {height}\n255\n".encode() + pixels.tobytes())


def erode_same(instance_map, radius=EROSION):
    """bool (height, width): the pixels whose (2 radius + 1)^2 window is entirely inside the image and entirely one instance >= 0."""
    instance_map = np.asarray(instance_map)
    height, width = instance_map.shape
    padded = np.pad(instance_map, radius, mode="constant", constant_values=-2)
    keep = instance_map >= 0
    for oy in range(-radius, radius + 1):
        for ox in range(-radius, radius + 1):
            keep &= padded[radius + oy:radius + oy + height, radius + ox:radius + ox + width] == instance_map
    return keep


def backdrop_misses(roi, checker="narrow"):
    """RB13: the ROI pixels whose view ray meets z = -3 (d = BACKDROP_DISTANCE; a thin pane does not bend the ray) outside the checker."""
    roi = np.asarray(roi, dtype=bool)
    height, width = roi.shape
    dx, dy = view_rays(width, height)
    x, y = BACKDROP_DISTANCE * dx, CAMERA_Y + BACKDROP_DISTANCE * dy
    x0, x1, y0, y1 = CHECKERS[checker]
    outside = (x < x0) | (x > x1) | (y < y0) | (y > y1)
    return int((roi & outside).sum())


def stats(e):
    """{"mean", "p95", "p99", "max"} as plain floats (all 0.0 for an empty array)."""
    e = np.asarray(e, dtype=np.float64)
    if e.size == 0:
        return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {"mean": float(e.mean()), "p95": float(np.percentile(e, 95)), "p99": float(np.percentile(e, 99)), "max": float(e.max())}


def ras_metric(candidate, reference, roi, mask, thresholds):
    """(result, e): `e` over the ROI (decision 12's relative error on Rec. 709 luminance), the mask / band / kept bookkeeping and the
    statistics; the gate is void when the ROI keeps less than `common.roi_min_fraction` of the mask."""
    roi, mask = np.asarray(roi, dtype=bool), np.asarray(mask, dtype=bool)
    e, floor = ref.relative_error(candidate, reference, roi, thresholds["common"]["floor_fraction"])
    kept = float(roi.sum()) / float(mask.sum()) if mask.sum() else 0.0
    result = {"mask_pixels": int(mask.sum()), "band_pixels": int((mask & ~roi).sum()), "roi_pixels": int(roi.sum()), "kept_fraction": kept,
              "void": bool(kept < thresholds["common"]["roi_min_fraction"]), "floor": float(floor), **stats(e)}
    return result, e


def per_pane(e, roi, panes):
    """One dict per pane k: {"pane": k, "pixels", mean, p95, p99, max} of `e` (in the row-major order of `roi`'s True pixels) over the
    ROI pixels whose `panes` value is k."""
    panes = np.asarray(panes)
    values = panes[np.asarray(roi, dtype=bool)]
    count = int(panes.max()) + 1 if panes.size else 0
    out = []
    for k in range(count):
        pick = values == k
        out.append({"pane": k, "pixels": int(pick.sum()), **stats(np.asarray(e)[pick])})
    return out


def noise(a, b, roi, gate, thresholds):
    """The two-seed noise rule: `e` of `a` against `b` over `roi` must have mean and p95 below one third of the gate."""
    e, _ = ref.relative_error(a, b, np.asarray(roi, dtype=bool), thresholds["common"]["floor_fraction"])
    s = stats(e)
    noisy = not (s["mean"] < gate["mean"] / NOISE_DIVISOR and s["p95"] < gate["p95"] / NOISE_DIVISOR)
    return {"mean": s["mean"], "p95": s["p95"], "noisy": bool(noisy)}


def references_agree(rt, reference, masks, objects):
    """RB12: the F15 per-object transmission gate (tools/f15_check.py:228) of the RT capture against the Mitsuba image."""
    import f15_check
    result = f15_check.evaluate_transmission(np, rt, reference, masks, objects)
    return {"pass": bool(result["pass"]), "worst_mean": float(result["worst_mean"]), "worst_p95": float(result["worst_p95"])}


def raster_reference(snapshot, opaque, out, control=None):
    """tools/f16_raster_reference.py render (in process) over `snapshot` fed with the `opaque` capture; `control` names one of its CONTROLS."""
    import f16_raster_reference
    out = pathlib.Path(out)
    argv = ["render", str(snapshot), "--specular-ms", "on", "--out", str(out), "--opaque", str(opaque)] + (["--control", control] if control else [])
    code = f16_raster_reference.main(argv)
    if code != 0:
        raise RuntimeError(f"f16_raster_reference render exit {code}")
    return {"image": ref.read_pfm(out / "render.pfm"), "mask": ref.read_pfm(out / "mask.pfm")[..., 0] > 0.5,
            "roi": ref.read_pfm(out / "roi.pfm")[..., 0] > 0.5, "report": json.loads((out / "report.json").read_text())}


def mitsuba_reference(snapshot, out, seed, controls):
    """tools/f15_transmission_reference.py render (in process, reused when the F15 cache rule allows) at MITSUBA_SPP samples with `seed`."""
    import f15_check
    import f15_transmission_reference
    out = pathlib.Path(out)
    if not f15_check.cached_transmission_reference_usable(out, pathlib.Path(snapshot), list(controls), MITSUBA_SPP):
        argv = ["render", str(snapshot), "--out", str(out), "--spp", str(MITSUBA_SPP), "--seed", str(seed)] + (["--controls", *controls] if controls else [])
        try:
            code = f15_transmission_reference.main(argv)
        except SystemExit as error:  # its main parses the arguments outside its own try (tools/f15_transmission_reference.py:1182)
            raise RuntimeError(f"f15_transmission_reference render usage exit {error.code}") from error
        if code != 0:
            raise RuntimeError(f"f15_transmission_reference render exit {code}")
    with np.load(out / "masks.npz") as data:
        masks = {name: np.asarray(data[name]) for name in ("roi", "sphere", "glass")}
    return {"image": ref.read_pfm(out / "reference.pfm"), "controls": {c: ref.read_pfm(out / f"control-{c}.pfm") for c in controls},
            "masks": masks, "report": json.loads((out / "reference.json").read_text())}
