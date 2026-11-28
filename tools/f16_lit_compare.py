#!/usr/bin/env python3
"""F16 ticket 14a (brief 14a1): the metric of LIT-1 and of the light-limit key.

The analytic masks of the two lit rigs (the sphere grid seen from (0, 2, 5.5), the pane seen from (0, 1.5, 4); 1280 x 720, vertical
field of view 60 degrees, native: no jitter), the LIT-1 relative-error metric on the 1-pixel eroded mask, and the float32 bit
comparison of the light-limit key.

  python3 -I tools/f16_lit_compare.py CANDIDATE.pfm REFERENCE.pfm --rig grid     (prints the lit1 dict as JSON)
  python3 -I tools/f16_lit_compare.py CANDIDATE.pfm REFERENCE.pfm --rig shadow   (ticket 15a: the lit2 dict over the shadow rig)

Ticket 15a (brief 15a1) adds the shadow rig of the lit-shadow bench scenes (the pane seen from (0, 3.2, 4.2), the umbra of the sun) and
the LIT-2 metric `lit2`.

  python3 -I tools/f16_lit_compare.py CANDIDATE.pfm REFERENCE.pfm --rig gi-room  (ticket 16: the lit3 dict over the three gi-room patches)

Ticket 16 (brief 16b) adds the gi-room rig (three patches seen from (0, 0.4, 3.5)) and the LIT-3 metric `lit3`.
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


# ticket 15a (brief 15a1): the lit-shadow rig (LIT-2)
SHADOW_CAMERA = (0.0, 3.2, 4.2)
SHADOW_TARGET = (0.0, 0.5, 0.0)
SHADOW_SUN = (0.35, 0.85, 0.4)
PANE_Y = 0.5
PANE_HALF = 2.0
SHADOW_BOXES = (((-0.7, 0.75, -1.5), (-0.5, 0.95, 1.5)), ((-1.9, 0.75, 0.3), (-0.9, 0.77, 1.3)))  # the bar and the plate: min / max corners
SHADOW_SPHERE = ((1.2, 1.1, 0.3), 0.5)


def _first_hit(origin, direction):
    """Nearest positive hit distance of the two boxes (slab test) and the sphere along origin + t direction; +inf where none.
    `origin` is a (3,) or (..., 3) array broadcast against `direction` (..., 3)."""
    best = np.full(direction.shape[:-1], np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for lo, hi in SHADOW_BOXES:
            t0 = (np.array(lo) - origin) / direction
            t1 = (np.array(hi) - origin) / direction
            near = np.minimum(t0, t1)
            far = np.maximum(t0, t1)
            # a ray parallel to a slab (direction 0) gives nan: inside the slab means no constraint
            near = np.where(np.isnan(near), -np.inf, near)
            far = np.where(np.isnan(far), np.inf, far)
            t_in = near.max(axis=-1)
            t_out = far.min(axis=-1)
            hit = t_in <= t_out
            t = np.where(t_in > 0.0, t_in, t_out)
            best = np.minimum(best, np.where(hit & (t > 0.0), t, np.inf))
    centre = np.array(SHADOW_SPHERE[0])
    oc = origin - centre
    b = (oc * direction).sum(axis=-1)
    c = (oc * oc).sum(axis=-1) - SHADOW_SPHERE[1] ** 2
    a = (direction * direction).sum(axis=-1)
    disc = b * b - a * c
    root = np.where(disc >= 0.0, (-b - np.sqrt(np.maximum(disc, 0.0))) / a, np.inf)  # the nearer root
    best = np.minimum(best, np.where(root > 0.0, root, np.inf))
    return best


def shadow_rig(width=1280, height=720):
    """(visible, shadow): two bool height x width arrays, top row first.  visible: the pane y = PANE_Y (|x|, |z| <= PANE_HALF) is the first
    thing under the pixel centre from SHADOW_CAMERA (60 degree vertical field of view, native: no jitter); shadow: the ray from that pane
    point towards SHADOW_SUN meets a box or the sphere (the umbra of the sun centre: the engine's unfiltered ray)."""
    camera, target = np.array(SHADOW_CAMERA), np.array(SHADOW_TARGET)
    forward = (target - camera) / np.linalg.norm(target - camera)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    i = np.arange(width, dtype=np.float64)
    j = np.arange(height, dtype=np.float64)
    sx = (2.0 * (i + 0.5) / width - 1.0) * TAN_HALF_FOV * width / height
    sy = (1.0 - 2.0 * (j + 0.5) / height) * TAN_HALF_FOV
    d = forward[None, None, :] + sx[None, :, None] * right[None, None, :] + sy[:, None, None] * up[None, None, :]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_pane = (PANE_Y - camera[1]) / d[..., 1]
    point = camera + t_pane[..., None] * d
    on_pane = (t_pane > 0.0) & (np.abs(point[..., 0]) <= PANE_HALF) & (np.abs(point[..., 2]) <= PANE_HALF)
    t_caster = _first_hit(camera, d)
    visible = on_pane & (t_caster > t_pane)
    sun = np.array(SHADOW_SUN) / np.linalg.norm(SHADOW_SUN)
    towards = np.broadcast_to(sun, point.shape)
    shadow = on_pane & np.isfinite(_first_hit(point, towards))
    return visible, shadow


def dilate(mask, radius):
    """True where any pixel of the (2 radius + 1)^2 window is True (the image border counts as False)."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, radius, constant_values=False)
    out = np.zeros_like(mask)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out |= padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return out


def lit2(candidate, reference, visible, shadow, thresholds):
    """The LIT-2 numbers: roi = erode(visible) minus the 2-pixel band around the umbra boundary (decision 12): relative luminance error p99 and
    max, the kept fraction roi / visible and `void`."""
    ref = _reference()
    visible, shadow = np.asarray(visible, dtype=bool), np.asarray(shadow, dtype=bool)
    eroded = erode(visible)
    band = dilate(visible & shadow, 2) & dilate(visible & ~shadow, 2)
    roi = eroded & ~band
    mask_pixels, roi_pixels = int(visible.sum()), int(roi.sum())
    kept = roi_pixels / mask_pixels if mask_pixels else 0.0
    void = bool(kept < thresholds["common"]["roi_min_fraction"])
    band_pixels = int((band & eroded).sum())
    if roi_pixels == 0:
        return {"mask_pixels": mask_pixels, "band_pixels": band_pixels, "roi_pixels": roi_pixels, "kept_fraction": float(kept), "void": True,
                "floor": 0.0, "p99": 0.0, "max": 0.0}
    e, floor = ref.relative_error(candidate, reference, roi, thresholds["common"]["floor_fraction"])
    return {"mask_pixels": mask_pixels, "band_pixels": band_pixels, "roi_pixels": roi_pixels, "kept_fraction": float(kept), "void": void,
            "floor": float(floor), "p99": float(np.percentile(e, 99)), "max": float(e.max())}
# end ticket 15a (brief 15a1)


# ticket 16 (brief 16b): the gi-room rig (LIT-3)
GI_ROOM_CAMERA = (0.0, 0.4, 3.5)
GI_ROOM_TARGET = (0.0, 2.2, 0.0)
GI_ROOM_HALF = 0.25
GI_ROOM_PATCHES = (("P1", (0.0, 2.7, 0.0), (0.0, -1.0, 0.0)), ("P2", (-1.0, 2.7, 0.0), (-0.6, -0.8, 0.0)),
                   ("P3", (1.0, 2.7, 0.0), (0.6, -0.8, 0.0)))


def gi_room_patches(width=1280, height=720):
    """{name: (mask, roi)}: two bool height x width arrays per patch, top row first.  The camera looks from GI_ROOM_CAMERA at GI_ROOM_TARGET
    (shadow_rig's basis, 60 degree vertical field of view, native: no jitter).  mask: the pixel centre is on the patch (the ray meets the
    patch plane from its front inside the 0.5 m square); roi: all four corners of the pixel are on the patch (brief 16b, RB5: the pixels
    the silhouette crosses are the band)."""
    camera, target = np.array(GI_ROOM_CAMERA), np.array(GI_ROOM_TARGET)
    forward = (target - camera) / np.linalg.norm(target - camera)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    def on_patch(x, y, centre, normal):
        """x, y: pixel-unit coordinates (broadcastable arrays); True where the ray through them hits the patch from its front."""
        sx = (2.0 * x / width - 1.0) * TAN_HALF_FOV * width / height
        sy = (1.0 - 2.0 * y / height) * TAN_HALF_FOV
        d = forward[None, None, :] + sx[..., None] * right[None, None, :] + sy[..., None] * up[None, None, :]
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        n = np.array(normal)
        phi = math.atan2(n[0], -n[1])
        e1 = np.array([math.cos(phi), math.sin(phi), 0.0])
        e2 = np.cross(n, e1)
        facing = d @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((np.array(centre) - camera) @ n) / facing
        q = camera + t[..., None] * d - np.array(centre)
        return (t > 0.0) & (facing < 0.0) & (np.abs(q @ e1) <= GI_ROOM_HALF) & (np.abs(q @ e2) <= GI_ROOM_HALF)

    i = np.arange(width, dtype=np.float64)
    j = np.arange(height, dtype=np.float64)
    xs, ys = np.broadcast_arrays(i[None, :], j[:, None])
    result = {}
    for name, centre, normal in GI_ROOM_PATCHES:
        mask = on_patch(xs + 0.5, ys + 0.5, centre, normal)
        roi = np.ones((height, width), dtype=bool)
        for dx in (0.0, 1.0):
            for dy in (0.0, 1.0):
                roi &= on_patch(xs + dx, ys + dy, centre, normal)
        result[name] = (mask, roi)
    return result


def lit3(candidate, reference, patches, thresholds):
    """The LIT-3 numbers per patch (in GI_ROOM_PATCHES order): the mean relative luminance error on the patch roi (decision 12; the floor
    is 0.05 x the mean of the patch's own roi), the kept fraction roi / mask and `void`; plus `void` of any patch and `max_mean`."""
    ref = _reference()
    common = thresholds["common"]
    out = {}
    for name, _, _ in GI_ROOM_PATCHES:
        mask, roi = np.asarray(patches[name][0], dtype=bool), np.asarray(patches[name][1], dtype=bool)
        mask_pixels, roi_pixels = int(mask.sum()), int(roi.sum())
        kept = roi_pixels / mask_pixels if mask_pixels else 0.0
        void = bool(kept < common["roi_min_fraction"])
        if roi_pixels == 0:
            out[name] = {"mask_pixels": mask_pixels, "roi_pixels": roi_pixels, "kept_fraction": float(kept), "void": True,
                         "floor": 0.0, "mean": 0.0}
            continue
        e, floor = ref.relative_error(candidate, reference, roi, common["floor_fraction"])
        out[name] = {"mask_pixels": mask_pixels, "roi_pixels": roi_pixels, "kept_fraction": float(kept), "void": void,
                     "floor": float(floor), "mean": float(e.mean())}
    return {"patches": out, "void": any(p["void"] for p in out.values()), "max_mean": max(p["mean"] for p in out.values())}
# end ticket 16 (brief 16b)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidate")
    parser.add_argument("reference")
    parser.add_argument("--rig", required=True, choices=["grid", "pane", "shadow", "gi-room"])
    args = parser.parse_args(argv)
    ref = _reference()
    candidate, reference = ref.read_pfm(args.candidate), ref.read_pfm(args.reference)
    if candidate.shape != reference.shape:
        print(f"f16_lit_compare: the captures differ in size ({candidate.shape} vs {reference.shape})", file=sys.stderr)
        return 2
    height, width = reference.shape[:2]
    if args.rig == "shadow":  # ticket 15a (brief 15a1)
        visible, shadow = shadow_rig(width, height)
        print(json.dumps(lit2(candidate, reference, visible, shadow, ref.load_thresholds())))
        return 0
    if args.rig == "gi-room":  # ticket 16 (brief 16b)
        print(json.dumps(lit3(candidate, reference, gi_room_patches(width, height), ref.load_thresholds())))
        return 0
    mask = grid_mask(width, height) if args.rig == "grid" else pane_mask(width, height)
    print(json.dumps(lit1(candidate, reference, mask, ref.load_thresholds())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
