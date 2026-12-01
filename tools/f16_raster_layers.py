"""F16 ticket 26 (brief 26a1, decisions 07 and 12): the layer helpers of the raster-transport keys of tools/f16_keys/26.py.

Three things need more than the metric of tools/f16_raster_compare.py:
  * the declared TWO-ROW model of `ras-thin-overlap` (decision 07 item 6: each row refracts only the opaque image; the composite clamps each
    channel at 0, ticket 09a).  The reference tool drops pixels with two counted surfaces, so the overlap is judged against a model built from
    the tool itself: rendered over a CONSTANT opaque image k, a thin-walled pixel is `(1 - a) k + a (R + T k)` (edge weight 1, the sample of a
    constant pyramid is k), so two constants (1 and 2: exact in float16) give X = 1 - a + a T and a R to float32 rounding (about 2e-7: the tool
    writes render.pfm as float32; brief 26a1 R10).  A refracted exit point off the screen fades to the environment and breaks this derivation,
    so `layer_terms` serves thin-walled rigs only.
  * the scalar row `lum(X) H + a R` of the F4 (ii) contingency (brief 26a1 R8; `lum(X) = 1 - a + a t_l`, the weights summing to 1).
  * the pixel bookkeeping of the identity checks (bit-exact differences, negative and non-finite pixels, the region outside the glass).
Every reference render goes through the attribute `compare.raster_reference` at call time (the seam the tests replace).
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
OVERLAP_FRONT = "ras-thin-smooth"  # the four panes of compare.PANES[OVERLAP_FRONT], at z = 0
# (centre x, centre y, width, height, z) of the copy of ras-p1 behind ras-p1: the bench's TransparencyValidation::RasterOverlap*.
OVERLAP_COPY = (1.45, 1.65, 1.0, 1.0, -0.3)
CONSTANTS = (1.0, 2.0)  # the two constant opaque images of the terms (exact in float16)
# The row's t_l weights: src/renderer/raster_transport_math.h (ticket 26), tools/f16_raster_reference.py:68.
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


def quad_map(quads, width, height):
    """int32 (height, width): k of the FIRST quad (cx, cy, w, h, z) whose plane z is met by the pixel-centre ray inside the quad, -1 elsewhere."""
    dx, dy = compare.view_rays(width, height)
    out = np.full((height, width), -1, dtype=np.int32)
    for k, (cx, cy, w, h, z) in enumerate(quads):
        d = compare.CAMERA_Z - z
        x, y = d * dx, compare.CAMERA_Y + d * dy
        inside = (np.abs(x - cx) <= w / 2.0) & (np.abs(y - cy) <= h / 2.0)
        out[inside & (out < 0)] = k
    return out


def overlap_maps(width, height):
    """The maps of ras-thin-overlap: the front panes, the copy, the label of the front pane under the copy, the overlap mask and its ROI."""
    front = compare.pane_map(OVERLAP_FRONT, width, height)
    copy = quad_map((OVERLAP_COPY,), width, height) >= 0
    label = np.where(copy & (front >= 0), front, -1)
    return {"front": front, "copy": copy, "label": label, "mask": label >= 0, "roi": compare.erode_same(label),
            "union": copy | (front >= 0)}


def luminance(rgb):
    return np.asarray(rgb, dtype=np.float64) @ LUMINANCE


def constant_image(value, width, height):
    return np.full((height, width, 3), value, dtype=np.float32)


def layer_terms(snapshot, out, width, height):
    """{"x", "ar", "mask"} of one layer: X = 1 - a + a T and a R per pixel (0 outside the mask), from two renders over constant opaque images."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    renders = []
    for k, value in enumerate(CONSTANTS):
        path = out / f"const-{k}.pfm"
        ref.write_pfm(path, constant_image(value, width, height))
        renders.append(compare.raster_reference(snapshot, path, out / f"k{k}"))
    if not np.array_equal(renders[0]["mask"], renders[1]["mask"]):
        raise ValueError("the two constant-opaque renders disagree on the glass mask")
    mask = np.asarray(renders[0]["mask"], dtype=bool)
    first, second = np.asarray(renders[0]["image"], dtype=np.float64), np.asarray(renders[1]["image"], dtype=np.float64)
    x = (second - first) / (CONSTANTS[1] - CONSTANTS[0])
    ar = first - CONSTANTS[0] * x
    return {"x": np.where(mask[..., None], x, 0.0), "ar": np.where(mask[..., None], ar, 0.0), "mask": mask}


def scalar_expectation(terms, opaque):
    """The scalar row over the opaque image: `opaque` everywhere, `lum(X) H + a R` on the glass mask (F4 (ii), R8)."""
    opaque = np.asarray(opaque, dtype=np.float64)
    mask = np.asarray(terms["mask"], dtype=bool)
    model = opaque.copy()
    model[mask] = luminance(terms["x"])[mask][:, None] * opaque[mask] + np.asarray(terms["ar"])[mask]
    return model


def two_row_model(front, back, opaque):
    """(clamped, unclamped): the front row over the back row over the opaque image, each row refracting only the opaque image H:
    c = a R + (X - lum(X)) H, tau = lum(X), unclamped = c_f + tau_f (c_b + tau_b H); the composite clamps each channel at 0."""
    h = np.asarray(opaque, dtype=np.float64)

    def row(terms):
        x = np.asarray(terms["x"], dtype=np.float64)
        tau = luminance(x)[..., None]
        return np.asarray(terms["ar"], dtype=np.float64) + (x - tau) * h, tau

    c_front, tau_front = row(front)
    c_back, tau_back = row(back)
    unclamped = c_front + tau_front * (c_back + tau_back * h)
    return np.maximum(unclamped, 0.0), unclamped


def negative_pixels(image, region=None):
    """Pixels (inside `region` when given) with any channel below 0."""
    bad = (np.asarray(image) < 0).any(axis=-1)
    if region is not None:
        bad &= np.asarray(region, dtype=bool)
    return int(bad.sum())


def nonfinite_pixels(image):
    """Pixels with any channel not finite."""
    return int((~np.isfinite(np.asarray(image))).any(axis=-1).sum())


def outside_glass(mask, radius=compare.EROSION):
    """bool (height, width): the pixels whose (2 radius + 1)^2 window (clipped to the image) holds no `mask` pixel."""
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    near = np.zeros_like(mask)
    for oy in range(2 * radius + 1):
        for ox in range(2 * radius + 1):
            near |= padded[oy:oy + height, ox:ox + width]
    return ~near


def differing_pixels(a, b, region=None):
    """Pixels (inside `region` when given) whose float32 bit patterns differ in any channel (NaN equals the same NaN, 0.0 differs from -0.0)."""
    a, b = np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"image sizes differ: {a.shape} against {b.shape}")
    differs = (a.view(np.uint32) != b.view(np.uint32)).any(axis=-1)
    if region is not None:
        differs &= np.asarray(region, dtype=bool)
    return int(differs.sum())
