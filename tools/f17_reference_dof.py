"""F17 ticket 20: numpy thin-lens model of a layered scene, the model of the depth-of-field stage (decisions D06, D07),
the metrics of the gates DOF-1 ... DOF-7 and the CPU rehearsal of DOF-1, DOF-4, DOF-5 and DOF-7.

Independent of the engine: no file under src/ or shaders/ is read.  Arithmetic is float64.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

from f12_reference import read_pfm, write_pfm  # noqa: E402
from f17_fixtures import fixture  # noqa: E402

LENS = dict(fov_y_deg=20, sensor_h=0.024, f_number=1.4, focus=3.0)
LENS_ARGV = ["--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-distance", "3"]
MAX_RADIUS = 32.0
RINGS = 3
NEAR_PLANE = 0.05
MUTANTS = ("coc-sign", "dof-radius-half", "dof-near-bleed", "dof-far-bleed", "dof-unnormalised", "dof-radius-quantise",
           "dof-depth-jitter")
ROI_FAR_POINT = (200, 230, 281, 311)
ROI_FAR_LEAK = (962, 64, 1024, 476)
ROI_NEAR_STRIPES = (456, 604, 480, 1016)
ROI_ENERGY = (0, 0, 1920, 476)


INF = float("inf")
SHARP_RADIUS = 1.0
MIN_RINGS = 2
MAX_RINGS = 5
MAX_MIP_LEVELS = 5
EPSILON = 1.0e-6
TILE = 16
DOF_VIEW_NONE, DOF_VIEW_COC, DOF_VIEW_NEAR, DOF_VIEW_FAR = 0, 1, 2, 3
# Second moment in px² of the three-ring filters at the far point (ticket 20, amendment 2026-12-20).
FAR_POINT_FILTER_M2 = 8.495838024352722
R6 = 12.693859122611588  # the radius of a 6 m surface under LENS at 1080 lines
COMMAND = "{NPY} tools/f17_reference_dof.py rehearse --out .scratch/f17/rehearsal"
FLOOR_NOISE = 2.0 ** -24


def _check_mutant(mutant):
    if mutant is not None and mutant not in MUTANTS:
        raise ValueError(f"unknown mutant {mutant!r}")


# ---------------------------------------------------------------------------------------------------- lens

def focal_length(fov_y_deg, sensor_h):
    return float(sensor_h / (2.0 * math.tan(math.radians(fov_y_deg) / 2.0)))


def coc_scale_px(fov_y_deg, sensor_h, f_number, focus, height):
    f = focal_length(fov_y_deg, sensor_h)
    return float((f / f_number) * f / (focus - f) * height / sensor_h)


def radius_px(scale, distance, focus, max_radius):
    """Signed radius in output pixels, negative in front of the focus plane; distance may be inf, scalar or array."""
    d = numpy.asarray(distance, dtype=numpy.float64)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        ratio = numpy.where(numpy.isinf(d), 0.0, focus / d)
    r = numpy.clip(0.5 * scale * (1.0 - ratio), -max_radius, max_radius)
    return float(r) if r.ndim == 0 else r


def aperture(i, n, blades=0, rotation=0.0):
    u1 = (i + 0.5) / n
    u2 = (((i * 2654435769) % 2 ** 32) >> 8) / 2 ** 24
    r = math.sqrt(u1)
    if not blades:
        return (r * math.cos(2 * math.pi * u2), r * math.sin(2 * math.pi * u2))
    x = u2 * blades
    k = math.floor(x)
    t = x - k

    def vertex(j):
        a = rotation + 2 * math.pi * j / blades
        return (math.cos(a), math.sin(a))

    v0, v1 = vertex(k), vertex(k + 1)
    return (r * ((1 - t) * v0[0] + t * v1[0]), r * ((1 - t) * v0[1] + t * v1[1]))


# ---------------------------------------------------------------------------------------------------- layers

def _over(premult, coverage, below):
    return premult + (1.0 - coverage)[..., None] * below


def pinhole(layers):
    img = layers[-1]["coverage"][..., None] * layers[-1]["colour"]
    for layer in reversed(layers[:-1]):
        img = _over(layer["coverage"][..., None] * layer["colour"], layer["coverage"], img)
    return img


def depth_of(layers, near_plane=NEAR_PLANE):
    depth = numpy.zeros(layers[0]["coverage"].shape)
    done = numpy.zeros(depth.shape, dtype=bool)
    for layer in layers:
        if layer.get("blended"):
            continue
        hit = (layer["coverage"] >= 0.5) & ~done
        d = layer["distance"]
        depth[hit] = 0.0 if math.isinf(d) else near_plane / d
        done |= hit
    return depth


def layers_from_fixture(fx):
    color = numpy.asarray(fx["color"], dtype=numpy.float64)
    distance = numpy.asarray(fx["distance"], dtype=numpy.float64)
    layers = []
    for d in numpy.unique(distance[distance > 0]):
        layers.append(dict(distance=float(d), coverage=(distance == d).astype(numpy.float64), colour=color))
    far = distance == 0
    layers.append(dict(distance=INF, coverage=numpy.ones(distance.shape), colour=numpy.where(far[..., None], color, 0.0)))
    return layers


def _shifted(padded, margin, shape, dx, dy):
    """out[y, x] = in(x - dx, y - dy), bilinear, from an array padded by margin pixels on every side."""
    h, w = shape
    tx, ty = -dx, -dy
    ix, iy = math.floor(tx), math.floor(ty)
    a, b = tx - ix, ty - iy

    def tap(jy, jx):
        return padded[margin + iy + jy: margin + iy + jy + h, margin + ix + jx: margin + ix + jx + w]

    return (1 - a) * (1 - b) * tap(0, 0) + a * (1 - b) * tap(0, 1) + (1 - a) * b * tap(1, 0) + a * b * tap(1, 1)


def ideal(layers, lens, n, scale_height=1080, max_radius=MAX_RADIUS, blades=0, rotation=0.0):
    h, w = layers[0]["coverage"].shape
    scale = coc_scale_px(**lens, height=scale_height)
    margin = int(math.ceil(max_radius)) + 3
    radii = [radius_px(scale, l["distance"], lens["focus"], max_radius) for l in layers]
    stacks = []
    for k, layer in enumerate(layers):
        cov = layer["coverage"]
        stack = numpy.concatenate([cov[..., None], cov[..., None] * layer["colour"]], axis=-1)
        mode = "edge" if k == len(layers) - 1 else "constant"
        stacks.append(numpy.pad(stack, ((margin, margin), (margin, margin), (0, 0)), mode=mode))
    total = numpy.zeros((h, w, 3))
    for i in range(n):
        px, py = aperture(i, n, blades, rotation)
        img = None
        for k in range(len(layers) - 1, -1, -1):
            s = _shifted(stacks[k], margin, (h, w), radii[k] * px, radii[k] * py)
            img = s[..., 1:] if img is None else _over(s[..., 1:], s[..., 0], img)
        total += img
    return total / n


# ---------------------------------------------------------------------------------------------------- sizes

def half_size(size):
    return (size + 1) >> 1


def sample_count(rings):
    return 1 + 4 * rings * (rings + 1)


def sample_lod(radius_px_, rings):
    return numpy.log2(numpy.maximum(numpy.asarray(radius_px_, dtype=numpy.float64) / (2 * rings + 1), 1.0))


def mip_levels(max_radius, rings):
    for levels in range(1, MAX_MIP_LEVELS + 1):
        if 2 ** (levels - 1) >= max_radius / (2 * rings + 1):
            return levels
    return MAX_MIP_LEVELS


def padded_size(half, levels):
    m = 1 << (levels - 1)
    return ((half + m - 1) // m) * m


def tile_count(half):
    return (half + TILE - 1) // TILE


def tile_reach(max_radius):
    return 2 if max_radius > 32 else 1


def far_weight(r):
    return numpy.clip(numpy.asarray(r, dtype=numpy.float64) - SHARP_RADIUS, 0, 1)


def near_weight(r):
    return numpy.clip(-numpy.asarray(r, dtype=numpy.float64) - SHARP_RADIUS, 0, 1)


def ring_radius(ring, rings):
    return 0.0 if ring == 0 else math.sqrt(ring * ring + 0.25) / (rings + 0.5)


def _aperture_radius(theta, blades, rotation):
    if blades == 0:
        return 1.0
    w = 2 * math.pi / blades
    p = (theta - rotation) - w * math.floor((theta - rotation) / w)
    return math.cos(math.pi / blades) / math.cos(p - math.pi / blades)


def sample_table(rings, blades=0, rotation=0.0):
    """Rows (x, y, t, area), the ring sample table of section C."""
    kappa = 1.0 if blades == 0 else blades / (2 * math.pi) * math.sin(2 * math.pi / blades)
    rows = [(0.0, 0.0, 0.0, kappa)]
    for k in range(1, rings + 1):
        t = ring_radius(k, rings)
        for j in range(8 * k):
            theta = 2 * math.pi * (j + (0.5 if k % 2 == 0 else 0.0)) / (8 * k)
            q = _aperture_radius(theta, blades, rotation)
            rows.append((t * q * math.cos(theta), t * q * math.sin(theta), t, q * q))
    return numpy.array(rows, dtype=numpy.float64)


# ---------------------------------------------------------------------------------------------------- gathers

def _flat(hx, hy):
    hx, hy = numpy.broadcast_arrays(numpy.asarray(hx), numpy.asarray(hy))
    return hx.shape, hx.astype(numpy.float64).ravel() + 0.5, hy.astype(numpy.float64).ravel() + 0.5


def gather_far(layers, hx, hy, rings, mutant=None):
    _check_mutant(mutant)
    shape, cx, cy = _flat(hx, hy)
    out = numpy.zeros((cx.size, 4))
    zero = numpy.zeros(cx.shape)
    c0 = layers.far_layer(cx, cy, zero)
    act = numpy.nonzero(c0[:, 3] > EPSILON)[0]
    if act.size:
        cx, cy, c0 = cx[act], cy[act], c0[act]
        R = layers.radii(cx, cy, numpy.zeros(cx.shape))[:, 0] / c0[:, 3]
        if mutant == "dof-radius-half":
            R = R * 0.5
        lod = sample_lod(R, rings)
        total = numpy.zeros((act.size, 4))
        for m in range(sample_count(rings)):
            s = layers.sample(m)
            px, py = cx - 0.5 * R * s[0], cy - 0.5 * R * s[1]
            C = layers.far_layer(px, py, lod)
            q = layers.radii(px, py, lod)
            rho = numpy.where(C[:, 3] > EPSILON, q[:, 0] / numpy.where(C[:, 3] > EPSILON, C[:, 3], 1.0), 0.0)
            cover = numpy.ones(rho.shape) if mutant == "dof-far-bleed" else numpy.clip(rho - R * s[2] + 1, 0, 1)
            total += C * (s[3] * cover / numpy.maximum(rho, 1.0) ** 2)[:, None]
        div = total[:, 3] * (1.1 if mutant == "dof-unnormalised" else 1.0)
        out[act, :3] = total[:, :3] / div[:, None]
        out[act, 3] = 1.0
    return out.reshape(shape + (4,))


def gather_near(layers, hx, hy, tile_radius, rings, mutant=None):
    _check_mutant(mutant)
    shape, cx, cy = _flat(hx, hy)
    R = numpy.broadcast_to(numpy.asarray(tile_radius, dtype=numpy.float64), shape).ravel().copy()
    if mutant == "dof-radius-half":
        R = R * 0.5
    out = numpy.zeros((cx.size, 4))
    act = numpy.nonzero(R > SHARP_RADIUS)[0]
    if act.size:
        cx, cy, R = cx[act], cy[act], R[act]
        lod = sample_lod(R, rings)
        total = numpy.zeros((act.size, 4))
        area = 0.0
        for m in range(sample_count(rings)):
            s = layers.sample(m)
            px, py = cx + 0.5 * R * s[0], cy + 0.5 * R * s[1]
            C = layers.near_layer(px, py, lod)
            q = layers.radii(px, py, lod)
            rho = numpy.where(C[:, 3] > EPSILON, q[:, 1] / numpy.where(C[:, 3] > EPSILON, C[:, 3], 1.0), 0.0)
            cover = numpy.clip(rho - R * s[2] + 1, 0, 1)
            total += C * (s[3] * cover * R * R / numpy.maximum(rho, 1.0) ** 2)[:, None]
            area += s[3]
        alpha_raw = total[:, 3] / area
        out[act, :3] = total[:, :3] / (area * numpy.maximum(alpha_raw, 1.0))[:, None]
        out[act, 3] = numpy.minimum(alpha_raw, 1.0)
    return out.reshape(shape + (4,))


# ---------------------------------------------------------------------------------------------------- the stage

def _store(a, storage):
    return a.astype(numpy.float16).astype(numpy.float64) if storage == "half" else a


def _q8(a):
    return numpy.round(a * 256.0) / 256.0


class _Chain:
    """A mip chain read trilinearly with a zero border, the sampler of ticket 24."""

    def __init__(self, levels, q8):
        self.q8 = q8
        self.count = len(levels)
        self.h = numpy.array([lv.shape[0] for lv in levels])
        self.w = numpy.array([lv.shape[1] for lv in levels])
        pieces, base, at = [], [], 0
        for lv in levels:
            pad = numpy.pad(lv, ((1, 1), (1, 1), (0, 0)))
            pieces.append(pad.reshape(-1, lv.shape[2]))
            base.append(at)
            at += pad.shape[0] * pad.shape[1]
        self.flat = numpy.concatenate(pieces)
        self.base = numpy.array(base)

    def _bilinear(self, level, x, y):
        scale = 2.0 ** level
        u, v = x / scale - 0.5, y / scale - 0.5
        i, j = numpy.floor(u), numpy.floor(v)
        a, b = u - i, v - j
        if self.q8:
            a, b = _q8(a), _q8(b)
        W, H = self.w[level], self.h[level]
        i0 = numpy.clip(i, -1, W).astype(numpy.int64)
        i1 = numpy.clip(i + 1, -1, W).astype(numpy.int64)
        j0 = numpy.clip(j, -1, H).astype(numpy.int64)
        j1 = numpy.clip(j + 1, -1, H).astype(numpy.int64)
        row0 = self.base[level] + (j0 + 1) * (W + 2)
        row1 = self.base[level] + (j1 + 1) * (W + 2)
        a, b = a[..., None], b[..., None]
        return ((1 - a) * (1 - b) * self.flat[row0 + i0 + 1] + a * (1 - b) * self.flat[row0 + i1 + 1]
                + (1 - a) * b * self.flat[row1 + i0 + 1] + a * b * self.flat[row1 + i1 + 1])

    def read(self, x, y, lod):
        x, y, lod = (numpy.asarray(v, dtype=numpy.float64) for v in (x, y, lod))
        lam = numpy.clip(lod, 0, self.count - 1)
        l0 = numpy.floor(lam).astype(numpy.int64)
        l1 = numpy.minimum(l0 + 1, self.count - 1)
        g = lam - l0
        if self.q8:
            g = _q8(g)
        return (1 - g)[..., None] * self._bilinear(l0, x, y) + g[..., None] * self._bilinear(l1, x, y)


class _StageLayers:
    def __init__(self, far, near, radii, table):
        self.far, self.near, self.rad, self.table = far, near, radii, table

    def far_layer(self, x, y, lod):
        return self.far.read(x, y, lod)

    def near_layer(self, x, y, lod):
        return self.near.read(x, y, lod)

    def radii(self, x, y, lod):
        return self.rad.read(x, y, lod)

    def sample(self, m):
        return self.table[m]


def near_radius(tiles, hx, hy, reach):
    """dofNearRadius: the maximum tile value of the tiles within reach of the tile that holds half pixel (hx, hy)."""
    best = 0.0
    th, tw = tiles.shape
    for j in range(-reach, reach + 1):
        for i in range(-reach, reach + 1):
            tx, ty = hx // TILE + i, hy // TILE + j
            if 0 <= tx < tw and 0 <= ty < th:
                best = max(best, float(tiles[ty, tx]))
    return best


def _near_radius_field(tiles, hh, hw, reach):
    pad = numpy.pad(tiles, reach)
    th, tw = tiles.shape
    best = numpy.zeros(tiles.shape)
    for j in range(-reach, reach + 1):
        for i in range(-reach, reach + 1):
            best = numpy.maximum(best, pad[reach + j: reach + j + th, reach + i: reach + i + tw])
    return numpy.repeat(numpy.repeat(best, TILE, axis=0), TILE, axis=1)[:hh, :hw]


def _blur_read(blur, cx, cy, q8):
    """Bilinear read of a half-size blur texture at half-pixel coordinates, zero outside the half size."""
    hh, hw = blur.shape[:2]
    pad = numpy.pad(blur, ((1, 1), (1, 1), (0, 0)))
    u, v = cx - 0.5, cy - 0.5
    i, j = numpy.floor(u), numpy.floor(v)
    a, b = u - i, v - j
    if q8:
        a, b = _q8(a), _q8(b)
    i0 = numpy.clip(i, -1, hw).astype(numpy.int64) + 1
    i1 = numpy.clip(i + 1, -1, hw).astype(numpy.int64) + 1
    j0 = numpy.clip(j, -1, hh).astype(numpy.int64) + 1
    j1 = numpy.clip(j + 1, -1, hh).astype(numpy.int64) + 1
    a, b = a[None, :, None], b[:, None, None]
    return ((1 - a) * (1 - b) * pad[j0[:, None], i0[None, :]] + a * (1 - b) * pad[j0[:, None], i1[None, :]]
            + (1 - a) * b * pad[j1[:, None], i0[None, :]] + a * b * pad[j1[:, None], i1[None, :]])


def composite_texel(sharp, r, fb, nb, near_bleed=False):
    """dofComposite on arrays: sharp (..., 3), r (...), fb and nb (..., 4)."""
    sharp, r, fb, nb = (numpy.asarray(v, dtype=numpy.float64) for v in (sharp, r, fb, nb))
    far_ok = fb[..., 3] > EPSILON
    F = numpy.where(far_ok, far_weight(r), 0.0)
    far_col = fb[..., :3] / numpy.where(far_ok, fb[..., 3], 1.0)[..., None]
    base = sharp * (1 - F)[..., None] + far_col * F[..., None]
    near_ok = nb[..., 3] > EPSILON
    alpha = numpy.where(near_ok, nb[..., 3] if near_bleed else numpy.maximum(nb[..., 3], near_weight(r)), 0.0)
    near_col = nb[..., :3] / numpy.where(near_ok, nb[..., 3], 1.0)[..., None]
    return base * (1 - alpha)[..., None] + near_col * alpha[..., None]


def dof_view(fb, nb, r, max_radius, mode):
    """The texel of the pass 'Post debug view' (kernel 8), alpha always 1."""
    if mode == DOF_VIEW_COC:
        return numpy.array([max(r, 0.0) / max_radius, max(-r, 0.0) / max_radius, 0.0, 1.0])
    if mode == DOF_VIEW_NEAR:
        return numpy.array([*nb[:3], 1.0])
    if mode == DOF_VIEW_FAR:
        return numpy.array([*fb[:3], 1.0])
    return numpy.array([0.0, 0.0, 0.0, 1.0])


def algorithm(scene, radius, max_radius=MAX_RADIUS, rings=RINGS, blades=0, rotation=0.0, storage="half",
              weights="exact", mutant=None):
    _check_mutant(mutant)
    scene = numpy.asarray(scene, dtype=numpy.float64)
    H, W = scene.shape[:2]
    q8 = weights == "q8"
    L = mip_levels(max_radius, rings)
    hh, hw = half_size(H), half_size(W)
    Py, Px = padded_size(hh, L), padded_size(hw, L)
    r = _store(numpy.asarray(radius, dtype=numpy.float64), storage)

    inside = numpy.zeros((2 * Py, 2 * Px), dtype=bool)
    inside[:H, :W] = True
    rp = numpy.zeros((2 * Py, 2 * Px))
    rp[:H, :W] = r
    cp = numpy.zeros((2 * Py, 2 * Px, 3))
    cp[:H, :W] = scene
    f = (1.0 - near_weight(rp)) if mutant == "dof-far-bleed" else far_weight(rp)
    f = numpy.where(inside, f, 0.0)
    n = numpy.where(inside, near_weight(rp), 0.0)

    def quarter(a):
        return a.reshape(Py, 2, Px, 2, -1).mean(axis=(1, 3))

    far0 = quarter(numpy.concatenate([f[..., None] * cp, f[..., None]], axis=-1))
    near0 = quarter(numpy.concatenate([n[..., None] * cp, n[..., None]], axis=-1))
    zero = numpy.zeros(f.shape)
    rad0 = quarter(numpy.stack([f * numpy.maximum(rp, 0), n * numpy.maximum(-rp, 0), zero, zero], axis=-1))
    chains = []
    for level0 in (far0, near0, rad0):
        levels = [_store(level0, storage)]
        for _ in range(1, L):
            prev = levels[-1]
            ph, pw = prev.shape[:2]
            levels.append(_store(prev.reshape(ph // 2, 2, pw // 2, 2, 4).mean(axis=(1, 3)), storage))
        chains.append(levels)

    th, tw = tile_count(hh), tile_count(hw)
    neg = numpy.where(-r > SHARP_RADIUS, -r, 0.0)
    pad = numpy.zeros((th * 2 * TILE, tw * 2 * TILE))
    pad[:H, :W] = neg
    tiles = _store(pad.reshape(th, 2 * TILE, tw, 2 * TILE).max(axis=(1, 3)), storage)
    near_r = _near_radius_field(tiles, hh, hw, tile_reach(max_radius))

    table = sample_table(rings, blades, rotation)
    stage = _StageLayers(_Chain(chains[0], q8), _Chain(chains[1], q8), _Chain(chains[2], q8), table)
    gy, gx = numpy.mgrid[0:hh, 0:hw]
    far_blur = _store(gather_far(stage, gx, gy, rings, mutant), storage)
    near_blur = _store(gather_near(stage, gx, gy, near_r, rings, mutant), storage)

    cx = (numpy.arange(W) + 0.5) * 0.5
    cy = (numpy.arange(H) + 0.5) * 0.5
    fb = _blur_read(far_blur, cx, cy, q8)
    nb = _blur_read(near_blur, cx, cy, q8)
    out = composite_texel(scene, r, fb, nb, near_bleed=mutant == "dof-near-bleed")
    return dict(out=_store(out, storage), far_blur=far_blur, near_blur=near_blur, far_layer=chains[0][0],
                near_layer=chains[1][0], radii=chains[2][0], tiles=tiles)


# ---------------------------------------------------------------------------------------------------- depth lookup

def depth_texel(output_coord, render_to_output, jitter, extent, mutant=None):
    _check_mutant(mutant)
    q = (numpy.asarray(output_coord, dtype=numpy.float64) + 0.5) * render_to_output
    if mutant != "dof-depth-jitter":
        q = q + jitter
    return numpy.clip(numpy.floor(q), 0, extent - 1).astype(numpy.int64)


def coc_radius(depth, scale, focus, near_plane, max_radius, mutant=None):
    d = numpy.asarray(depth, dtype=numpy.float64)
    r = numpy.clip(0.5 * scale * (1.0 - d * focus / near_plane), -max_radius, max_radius)
    if mutant == "coc-sign":
        r = -r
    if mutant == "dof-radius-quantise":
        r = numpy.floor(r / 4.0 + 0.5) * 4.0
    return r


def radius_from_depth(depth, scale, focus, near_plane, max_radius, width, height, jitter=(0.0, 0.0), mutant=None):
    _check_mutant(mutant)
    depth = numpy.asarray(depth, dtype=numpy.float64)
    rh, rw = depth.shape
    tx = depth_texel(numpy.arange(width), rw / width, jitter[0], rw, mutant)
    ty = depth_texel(numpy.arange(height), rh / height, jitter[1], rh, mutant)
    return coc_radius(depth[ty[:, None], tx[None, :]], scale, focus, near_plane, max_radius, mutant)


def jitter_sequence(count=16):
    def halton(i, base):
        f, v = 1.0, 0.0
        while i > 0:
            f /= base
            v += f * (i % base)
            i //= base
        return v

    return [(halton(i, 2) - 0.5, halton(i, 3) - 0.5) for i in range(1, count + 1)]


def lookup_widths(scale, direction, steps=3000):
    """(misclassified width, flicker width) of the one-dimensional lookup model of section G."""
    j = numpy.array([p[0] for p in jitter_sequence(16)])
    nx = int(30 / scale)
    cols = numpy.arange(nx)
    u = (cols + 0.5) * scale
    tex = numpy.stack([depth_texel(cols, scale, jj * direction, 10 ** 9) for jj in j])
    e = 10 + (numpy.arange(steps) + 0.5) / steps * 3
    side = (tex[:, None, :] + 0.5 - j[:, None, None]) >= e[None, :, None]
    truth = u[None, None, :] >= e[None, :, None]
    wrong = (side != truth).sum() / 16 / steps
    flicker = (side.any(axis=0) & ~side.all(axis=0)).sum() / steps
    return (float(wrong), float(flicker))


def decode_coc(image, max_radius):
    image = numpy.asarray(image, dtype=numpy.float64)
    return (image[..., 0] - image[..., 1]) * max_radius


def load_capture(path):
    return read_pfm(path).astype(numpy.float64)


# ---------------------------------------------------------------------------------------------------- metrics

def _crop(image, roi):
    if roi is None:
        return numpy.asarray(image, dtype=numpy.float64)
    x0, y0, x1, y1 = roi
    return numpy.asarray(image, dtype=numpy.float64)[y0:y1, x0:x1]


def _lum(image, roi):
    return _crop(image, roi).mean(axis=-1)


def rms_radius(image, centre, roi):
    x0, y0, x1, y1 = roi
    I = _lum(image, roi)
    ys, xs = numpy.mgrid[y0:y1, x0:x1]
    d2 = (xs + 0.5 - centre[0]) ** 2 + (ys + 0.5 - centre[1]) ** 2
    return float(math.sqrt((I * d2).sum() / I.sum()))


def disc_error(image, centre, radius, roi):
    x0, y0, x1, y1 = roi
    I = _lum(image, roi)
    sub = (numpy.arange(16) + 0.5) / 16
    ys, xs = numpy.mgrid[y0:y1, x0:x1]
    px = xs[..., None, None] + sub[None, None, :, None]
    py = ys[..., None, None] + sub[None, None, None, :]
    A = (((px - centre[0]) ** 2 + (py - centre[1]) ** 2) <= radius * radius).mean(axis=(-1, -2))
    D = A * I.sum() / A.sum()
    return float(numpy.abs(I - D).sum() / D.sum())


def energy_ratio(a, b, roi=None):
    return float(_crop(a, roi).sum() / _crop(b, roi).sum())


def leak(image, roi, channel, level):
    return float(_crop(image, roi)[..., channel].max() / level)


def stripe_contrast(image, roi, period):
    I = _lum(image, roi)
    c = I.mean(axis=0)
    c = c[: (len(c) // period) * period]
    return float((c.max() - c.min()) / (c.max() + c.min()))


def relative_l1(image, reference, roi=None):
    ref = _crop(reference, roi)
    return float(numpy.abs(_crop(image, roi) - ref).sum() / ref.sum())


def step_mismatch(images, references, roi=None):
    best = 0.0
    for k in range(len(images) - 1):
        d = numpy.abs(_crop(images[k + 1], roi) - _crop(images[k], roi)).mean()
        e = numpy.abs(_crop(references[k + 1], roi) - _crop(references[k], roi)).mean()
        best = max(best, float(abs(d - e) / _crop(references[k], roi).mean()))
    return best


def _edge_length(native):
    native = numpy.asarray(native, dtype=numpy.float64)
    length = int((numpy.abs(numpy.diff(native, axis=1)) > 8).sum() + (numpy.abs(numpy.diff(native, axis=0)) > 8).sum())
    assert length > 0, "radius_native has no depth edge"
    return length


def misclassified_width(radius_frames, radius_native, threshold_px=1.0):
    native = numpy.asarray(radius_native, dtype=numpy.float64)
    length = _edge_length(native)
    counts = [(numpy.abs(numpy.asarray(f, dtype=numpy.float64) - native) > threshold_px).sum() for f in radius_frames]
    return float(sum(counts) / len(counts) / length)


def flicker_width(radius_frames, radius_native):
    length = _edge_length(radius_native)
    stack = numpy.stack([numpy.asarray(f, dtype=numpy.float64) for f in radius_frames])
    return float(((stack.max(axis=0) - stack.min(axis=0)) > 8).sum() / length)


# ---------------------------------------------------------------------------------------------------- records

def record(gate, command, value, control_value, noise, bound=False):
    def threshold(v, c, n):
        return math.sqrt((v if bound else max(v, n)) * c)

    if isinstance(value, dict):
        t = {k: threshold(value[k], control_value[k], noise[k]) for k in value}
    else:
        t = threshold(value, control_value, noise)
    return {"gate": gate, "command": command, "value": value, "control_value": control_value, "noise": noise,
            "threshold": t}


def margin_ok(value, control_value, noise, threshold, bound=False):
    if bound:
        return bool(threshold - value >= 3 * noise and control_value - threshold >= 3 * noise)
    return bool(control_value >= 9 * max(value, noise))


# ---------------------------------------------------------------------------------------------------- analytic fields

class AnalyticLayers:
    """Accessor of regions (predicate(x, y), colour, radius), the first match wins, zero outside; each layer read
    returns what the prefilter of kernel 1 writes for a uniform block of its region, at any lod."""

    def __init__(self, regions, rings=RINGS, blades=0, rotation=0.0, table=None):
        self.regions = regions
        self.table = sample_table(rings, blades, rotation) if table is None else table
        self.lods = []

    def _fields(self, x, y):
        x = numpy.asarray(x, dtype=numpy.float64)
        y = numpy.asarray(y, dtype=numpy.float64)
        col = numpy.zeros(x.shape + (3,))
        rad = numpy.zeros(x.shape)
        hit = numpy.zeros(x.shape, dtype=bool)
        for pred, c, r in self.regions:
            m = pred(x, y) & ~hit
            col[m] = c
            rad[m] = r
            hit |= m
        return col, rad, far_weight(rad) * hit, near_weight(rad) * hit

    def far_layer(self, x, y, lod):
        self.lods.append(numpy.asarray(lod, dtype=numpy.float64))
        col, rad, f, n = self._fields(x, y)
        return numpy.concatenate([f[..., None] * col, f[..., None]], axis=-1)

    def near_layer(self, x, y, lod):
        col, rad, f, n = self._fields(x, y)
        return numpy.concatenate([n[..., None] * col, n[..., None]], axis=-1)

    def radii(self, x, y, lod):
        col, rad, f, n = self._fields(x, y)
        return numpy.stack([f * numpy.maximum(rad, 0), n * numpy.maximum(-rad, 0), 0 * rad, 0 * rad], axis=-1)

    def sample(self, m):
        return self.table[m]


def _flip(table, axis):
    t = table.copy()
    t[:, axis] = -t[:, axis]
    return t


# ---------------------------------------------------------------------------------------------------- literals

def literals():
    S = 50.77543649044635
    far_c = (0.2, 0.4, 0.8)
    flat = lambda *vals: [float(v) for a in vals for v in numpy.ravel(a)]  # noqa: E731
    out = {}
    cr = lambda z, m=32.0: float(coc_radius(0.0 if not z else 0.05 / z, S, 3.0, 0.05, m))  # noqa: E731
    out["radius"] = [cr(6), cr(2), cr(1.5), cr(0), cr(0, 16.0), cr(3)]
    out["weights"] = flat(far_weight([0.5, 1.5, 3.0]), near_weight([-1.5, -3.0, 1.5]))
    out["sizes"] = flat([mip_levels(32, 3), mip_levels(64, 3), mip_levels(7, 3), mip_levels(64, 2)],
                        [padded_size(540, 4), padded_size(960, 4)], [tile_count(960), tile_count(540)],
                        [sample_lod(25.387718245223176, 3), sample_lod(12.693859122611588, 3), sample_lod(7.0, 3)],
                        [half_size(1920), half_size(1080), half_size(1081)],
                        [tile_reach(1), tile_reach(32), tile_reach(33), tile_reach(64)])
    t = [ring_radius(k, 3) for k in (1, 2, 3)]
    out["ring_radii"] = flat(t, sum(8 * k * t[k - 1] ** 2 for k in (1, 2, 3)) / 49,
                             sum(8 * k * (k / 3.5) ** 2 for k in (1, 2, 3)) / 49)
    circ, hexa, tri = sample_table(3), sample_table(3, 6), sample_table(3, 3)
    out["table"] = flat(circ[1], circ[9], circ[48], hexa[0], hexa[3], hexa[9], tri[2])
    scene = numpy.zeros((2, 2, 3))
    scene[0, 0] = scene[0, 1] = (1, 0, 0)
    scene[1, 0] = (0, 1, 0)
    scene[1, 1] = (0, 0, 1)
    blk = algorithm(scene, numpy.array([[3.0, 3.0], [0.0, -3.0]]), storage="exact")
    cut = algorithm(scene[:, :1], numpy.array([[3.0], [0.0]]), storage="exact")
    out["prefilter"] = flat(blk["far_layer"][0, 0], blk["near_layer"][0, 0], blk["radii"][0, 0],
                            cut["far_layer"][0, 0], cut["near_layer"][0, 0])
    rad = numpy.zeros((64, 64))
    rad[5, 40] = -20.0
    rad[3, 3] = -0.5
    tl = algorithm(numpy.zeros((64, 64, 3)), rad, storage="exact")["tiles"]
    out["tiles"] = flat(tl[0, 1], tl[0, 0], near_radius(tl, 15, 2, 1), near_radius(tl, 15, 40, 1))
    two = AnalyticLayers([(lambda x, y: x >= 99.5, far_c, 12.0), (lambda x, y: x < 99.5, (1, 1, 1), 2.0)])
    n_hit = int((sample_table(3)[:, 0] > 1 / 3).sum())
    out["far_gather"] = flat(gather_far(two, 101, 50, 3), n_hit)
    xneg = lambda x, y: x < 99.5  # noqa: E731
    circle_near = gather_near(AnalyticLayers([(xneg, far_c, -12.0)]), 101, 50, 12.0, 3)
    tri_near = gather_near(AnalyticLayers([(xneg, far_c, -12.0)], 3, 3), 101, 50, 12.0, 3)
    mirrored = gather_near(AnalyticLayers([(xneg, far_c, -12.0)], table=_flip(sample_table(3, 3), 0)), 101, 50, 12.0, 3)
    out["near_gather"] = flat(circle_near, tri_near[3], mirrored[3])
    half = math.pi / 2
    yedge = lambda x, y: y < 49.5  # noqa: E731
    near_row = gather_near(AnalyticLayers([(yedge, far_c, -12.0)], 3, 3, half), 50, 51, 12.0, 3)
    near_row_bad = gather_near(AnalyticLayers([(yedge, far_c, -12.0)], table=_flip(sample_table(3, 3, half), 1)),
                               50, 51, 12.0, 3)
    far_row_regions = [(yedge, (1, 1, 1), 12.0), (lambda x, y: y >= 49.5, far_c, 12.0)]
    far_row = gather_far(AnalyticLayers(far_row_regions, 3, 3, half), 50, 51, 3)
    far_row_bad = gather_far(AnalyticLayers(far_row_regions, table=_flip(sample_table(3, 3, half), 1)), 50, 51, 3)
    far_col_regions = [(xneg, (1, 1, 1), 12.0), (lambda x, y: x >= 99.5, far_c, 12.0)]
    far_col = gather_far(AnalyticLayers(far_col_regions, 3, 3), 101, 50, 3)
    far_col_bad = gather_far(AnalyticLayers(far_col_regions, table=_flip(sample_table(3, 3), 0)), 101, 50, 3)
    out["offset_signs"] = flat(near_row, near_row_bad[3], far_row, far_row_bad, far_col, far_col_bad)
    sharp, fb, nb = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 0.25, 0.5)
    out["composite"] = flat(composite_texel(sharp, 1.5, fb, nb), composite_texel(sharp, -3.0, fb, nb),
                            composite_texel(sharp, 0.0, fb, (0, 0, 0, 0)),
                            composite_texel(sharp, -3.0, fb, nb, near_bleed=True))
    views = [dof_view(fb, nb, -R6, 32.0, DOF_VIEW_COC), dof_view(fb, nb, R6, 32.0, DOF_VIEW_COC),
             dof_view(fb, nb, 0.0, 32.0, DOF_VIEW_NEAR), dof_view(fb, nb, 0.0, 32.0, DOF_VIEW_FAR),
             dof_view(fb, nb, 0.0, 32.0, 0), dof_view(fb, nb, 0.0, 32.0, 9)]
    out["debug_view"] = flat(views, decode_coc(views[0][None, None, :3], 32.0), decode_coc(views[1][None, None, :3], 32.0))
    uniform = AnalyticLayers([(lambda x, y: x > -1e9, far_c, 25.387718245223176)])
    gather_far(uniform, 8, 8, 3)
    lod_plain = float(numpy.max(uniform.lods[-1]))
    uniform.lods = []
    gather_far(uniform, 8, 8, 3, "dof-radius-half")
    lod_half = float(numpy.max(uniform.lods[-1]))
    bleed = algorithm(scene, numpy.array([[3.0, 3.0], [0.0, -3.0]]), storage="exact", mutant="dof-far-bleed")
    unn = gather_far(AnalyticLayers([(lambda x, y: x > -1e9, far_c, 12.0)]), 40, 40, 3, "dof-unnormalised")
    rd = lambda z, m: float(coc_radius(0.05 / z, S, 3.0, 0.05, 32.0, m))  # noqa: E731
    out["corruptions"] = flat(rd(6, "coc-sign"), rd(6, "dof-radius-quantise"), rd(1.5, "dof-radius-quantise"), unn[:3],
                              lod_plain, lod_half, bleed["far_layer"][0, 0, 3], blk["far_layer"][0, 0, 3])
    s23, jx, jy = 2 / 3, -0.25, 1 / 6
    qx, qy = (10 + 0.5) * s23 + jx, (20 + 0.5) * s23 + jy
    out["depth_texel"] = flat(qx, qy, depth_texel(10, s23, jx, 64), depth_texel(20, s23, jy, 64),
                              depth_texel(10, s23, 0.0, 64), depth_texel(10, s23, -jx, 64),
                              math.floor(1.5 * 0.75), math.floor(1 * 0.75), math.floor(1919.5 * 0.5 + 0.4375),
                              depth_texel(1919, 0.5, 0.4375, 960), math.floor(0.5 * 0.5 - 0.46875),
                              depth_texel(0, 0.5, -0.46875, 960))
    out["lookup_widths"] = flat([lookup_widths(s, d) for s, d in
                                 ((0.75, 1), (0.75, 0), (0.75, -1), (0.5, 1), (0.5, 0), (1, 1), (1, 0))])
    return out


def noise_table():
    """Largest |n-sample edge profile - closed form| over the pixels -14 ... +13 from the edge, R = R6."""
    lines = []
    for n in (64, 256, 1024):
        i = numpy.arange(n)
        u2 = (((i * 2654435769) % 2 ** 32) >> 8) / 2 ** 24
        shift = -R6 * numpy.sqrt((i + 0.5) / n) * numpy.cos(2 * math.pi * u2)
        worst = 0.0
        for k in range(-14, 14):
            pattern = float(numpy.clip(shift - k, 0, 1).mean())
            u = max(-1.0, min(1.0, (k + 0.5) / R6))
            closed = 0.5 - (u * math.sqrt(1 - u * u) + math.asin(u)) / math.pi
            worst = max(worst, abs(pattern - closed))
        lines.append(f"noise n {n} max_abs {worst!r}")
    return lines


# ---------------------------------------------------------------------------------------------------- rehearsal

def _chart_inputs(width, height):
    fx = fixture("focus-chart", width, height)
    scale = coc_scale_px(**LENS, height=height)
    radius = radius_from_depth(fx["depth"], scale, LENS["focus"], NEAR_PLANE, MAX_RADIUS, width, height)
    return fx["color"].astype(numpy.float64), radius


def _dof7_widths():
    scale = coc_scale_px(**LENS, height=1080)
    jit = jitter_sequence()
    ys, xs = numpy.mgrid[0:192, 0:192]

    def distance_at(u, v, offset):
        return numpy.where((u - 128) + (v - 128) / 16 + offset < 0, 2.0, 6.0)

    def frames(offset, mutant):
        out = []
        for jx, jy in jit:
            u, v = (xs + 0.5 - jx) / 0.75, (ys + 0.5 - jy) / 0.75
            depth = NEAR_PLANE / distance_at(u, v, offset)
            out.append(radius_from_depth(depth, scale, LENS["focus"], NEAR_PLANE, MAX_RADIUS, 256, 256,
                                         jitter=(jx, jy), mutant=mutant))
        return out

    oy, ox = numpy.mgrid[0:256, 0:256]

    def native(offset):
        return coc_radius(NEAR_PLANE / distance_at(ox + 0.5, oy + 0.5, offset), scale, LENS["focus"], NEAR_PLANE,
                          MAX_RADIUS)

    def width(offset, mutant):
        return misclassified_width(frames(offset, mutant), native(offset))

    base = width(0, None)
    noise = max(abs(width(1 / 3, None) - base), abs(width(2 / 3, None) - base), FLOOR_NOISE)
    control = width(0, "dof-depth-jitter")
    flicker = flicker_width(frames(0, None), native(0))
    return base, control, noise, flicker


def rehearse(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scene, radius = _chart_inputs(1920, 1080)
    centre = (240.5, 270.5)
    exact = algorithm(scene, radius, storage="exact")
    half = algorithm(scene, radius, storage="half")
    quant = algorithm(scene, radius, storage="half", weights="q8")
    mut = {m: algorithm(scene, radius, storage="half", mutant=m)
           for m in ("dof-radius-half", "dof-far-bleed", "dof-near-bleed", "dof-unnormalised")}

    def metrics(name):
        if name == "radius":
            expected = math.sqrt(R6 ** 2 / 2 + FAR_POINT_FILTER_M2)
            return lambda c, v: abs(rms_radius(c["out"], centre, ROI_FAR_POINT) / expected - 1)
        if name == "twin":
            return lambda c, v: relative_l1(c["out"], v["out"])
        if name == "far":
            return lambda c, v: leak(c["out"], ROI_FAR_LEAK, 0, 2.0)
        if name == "near":
            return lambda c, v: stripe_contrast(c["out"], ROI_NEAR_STRIPES, 8)
        return lambda c, v: abs(energy_ratio(c["out"], scene, ROI_ENERGY) - 1)

    plan = (("DOF-1", "radius", "dof-radius-half"), ("DOF-1", "twin", "dof-radius-half"),
            ("DOF-4", "far", "dof-far-bleed"), ("DOF-4", "near", "dof-near-bleed"),
            ("DOF-5", None, "dof-unnormalised"))
    lines, bad, results = [], [], {}
    for gate, row, mutant in plan:
        m = metrics(row)
        value = m(half, exact)
        control = m(mut[mutant], exact)
        noise = max(abs(value - m(exact, exact)), abs(m(quant, exact) - m(exact, exact)), FLOOR_NOISE)
        results.setdefault(gate, {})[row] = (value, control, noise)
    for gate, rows in results.items():
        if None in rows:
            v, c, n = rows[None]
            rec = record(gate, COMMAND, v, c, n)
            ok = margin_ok(v, c, n, rec["threshold"])
            lines.append(f"{gate} value {v!r} control {c!r} noise {n!r} threshold {rec['threshold']!r}")
            if not ok:
                bad.append(f"MARGIN {gate}")
        else:
            rec = record(gate, COMMAND, {k: r[0] for k, r in rows.items()}, {k: r[1] for k, r in rows.items()},
                         {k: r[2] for k, r in rows.items()})
            for k, (v, c, n) in rows.items():
                lines.append(f"{gate} {k} value {v!r} control {c!r} noise {n!r} threshold {rec['threshold'][k]!r}")
                if not margin_ok(v, c, n, rec["threshold"][k]):
                    bad.append(f"MARGIN {gate} {k}")
        (out / f"{gate}.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        if gate == "DOF-1":
            lines.append(f"DOF-1 disc_error {disc_error(half['out'], centre, R6, ROI_FAR_POINT)!r}")
    v, c, n, flicker = _dof7_widths()
    rec = record("DOF-7", COMMAND, v, c, n, bound=True)
    lines.append(f"DOF-7 value {v!r} control {c!r} noise {n!r} threshold {rec['threshold']!r}")
    lines.append(f"DOF-7 flicker_width {flicker!r}")
    if not margin_ok(v, c, n, rec["threshold"], bound=True):
        bad.append("MARGIN DOF-7")
    (out / "DOF-7.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    for line in lines + bad:
        print(line)
    return 1 if bad else 0


# ---------------------------------------------------------------------------------------------------- command line

def _size(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="f17_reference_dof.py")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ideal")
    p.add_argument("--fixture", required=True)
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--blades", type=int, default=0)
    p.add_argument("--rotation-deg", type=float, default=0.0)
    p.add_argument("out")
    p = sub.add_parser("algorithm")
    p.add_argument("--fixture", required=True)
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--rings", type=int, default=RINGS)
    p.add_argument("--blades", type=int, default=0)
    p.add_argument("--rotation-deg", type=float, default=0.0)
    p.add_argument("--storage", choices=("half", "exact"), default="half")
    p.add_argument("--weights", choices=("exact", "q8"), default="exact")
    p.add_argument("--mutant", default=None, choices=MUTANTS)
    p.add_argument("out")
    sub.add_parser("literals")
    sub.add_parser("noise")
    p = sub.add_parser("rehearse")
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.command == "ideal":
        w, h = _size(args.size)
        fx = fixture(args.fixture, w, h)
        img = ideal(layers_from_fixture(fx), LENS, args.n, scale_height=h, blades=args.blades,
                    rotation=math.radians(args.rotation_deg))
        write_pfm(args.out, img)
    elif args.command == "algorithm":
        w, h = _size(args.size)
        fx = fixture(args.fixture, w, h)
        radius = radius_from_depth(fx["depth"], coc_scale_px(height=h, **LENS), LENS["focus"], NEAR_PLANE, MAX_RADIUS, w, h)
        res = algorithm(fx["color"], radius, rings=args.rings, blades=args.blades,
                        rotation=math.radians(args.rotation_deg), storage=args.storage, weights=args.weights,
                        mutant=args.mutant)
        write_pfm(args.out, res["out"])
    elif args.command == "literals":
        print(json.dumps(literals(), indent=1))
    elif args.command == "noise":
        print("\n".join(noise_table()))
    else:
        return rehearse(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
