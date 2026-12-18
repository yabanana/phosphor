#!/usr/bin/env python3
"""F16 ticket 25: reference of the raster transport (declared model of decision 07, pyramid twin, alpha as coverage).

Written from the text of ticket 25 and decisions 07 / 12, never from the MSL.  For every pixel of a raster-transport surface
(transmissive material, including alphaMode BLEND, directive R16) it evaluates the declared model of decision 07 on the engine's
opaque capture (`opaque.pfm`), and it carries the pyramid twin that PYR-1 compares with the engine's own levels.

Ray casting.  `render` casts pixel-centre rays with Mitsuba 3.9.1 on the snapshot meshes (the rule of tools/f15_reference.py:
Mitsuba only casts rays, the model is this file's).  The self-tests use the ticket's declared FALLBACK instead: an analytic caster
for the rig primitives (planes, boxes) with the same interface (`AnalyticCaster`), because their closed forms need exact
primitives; the test file proves that both casters agree on a generated snapshot.

Model (steps of the ticket): 1 primary counted surface and mask (front faces of volume boundaries, every face of a thin-walled
surface; a second counted surface drops the pixel), 2 pyramid twin ({1,3,3,1}/8, float32 arithmetic, float16 storage), 3 level of
detail, 4 exit point (one refraction at entry, thickness hint, instance scale), 5 relative foreground test (1e-3 of the view
depth), 6 trilinear clamp-to-edge sample, 7 edge fade towards the declared environment (0.05 band, inside the screen),
8 transmitted weight with the multiple-scattering complement, 9 reflection = F15 declared model minus its transmitted environment
term, 10 coverage (alpha when the material is BLEND), 11 image b = (1 - a) opaque + a (R + T L_t).

Interpretations the ticket leaves open (declared): the control `thickness-from-hint` uses the unscaled thicknessFactor as the
path length (the defect where the instance scale does not reach the fragment); materials with the scene-thickness flag (liquids, ticket 28) are refused by `render`
and judged by `liquid` (the closed form of a plane-parallel layer); ior < 1 is refused; transparent surfaces without transmission are
invisible to the tool.

Usage (uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_raster_reference.py ...):
  pyramid SRC.pfm --out DIR            write the twin chain as DIR/level<k>.pfm
  pyramid --compare DIR                level<k>.pfm of the engine (and optionally DIR/opaque.pfm for level 0): per level the
                                       maximum relative difference and the texels above the threshold of the twin of the engine's
                                       own previous level (relative threshold and floor: gates.pyr1 of tools/f16_thresholds.json,
                                       read at call time)
  render SNAPSHOT --specular-ms on|off --out DIR [--opaque PFM] [--depth PFM] [--control NAME ...]
                                       writes render.pfm, mask.pfm, roi.pfm, unrefracted.pfm, report.json
  liquid SNAPSHOT --specular-ms on|off --out DIR [--control thickness-from-hint]   writes render.pfm, mask.pfm, roi.pfm, report.json
  selftest [--control NAME] [--only S1,S6]
Exit codes of the refusals: textures 10, lights 11, fog 12, metallic 13, vertex colours 14, jitter 15, second counted surface on
more than 10 % of the mask 16, unsupported material or environment 17; usage 2.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import f15_ms  # noqa: E402
import f15_reference as ref  # noqa: E402
import f15_transmission_reference as tr  # noqa: E402
from f12_reference import read_pfm, write_pfm  # noqa: E402

EXIT_USAGE = 2
EXIT_TEXTURES, EXIT_LIGHTS, EXIT_FOG, EXIT_METALLIC, EXIT_VERTEX_COLOURS, EXIT_JITTER = 10, 11, 12, 13, 14, 15
EXIT_MULTI_SURFACE, EXIT_UNSUPPORTED = 16, 17

INVALID = 0xFFFFFFFF
FLAG_BLEND, FLAG_SCENE_THICKNESS = 1 << 4, 1 << 5
THRESHOLDS_PATH = HERE / "f16_thresholds.json"
# Model and tool constants that stay here (not decision-12 thresholds): FOREGROUND_MARGIN, EDGE_BAND (decision 07), MAX_HITS, SURFACE_LIMIT
# (ticket 25's refusal rule), EROSION (the 2-pixel ROI band), TOLERANCE / ABS_FLOOR (self-test tolerance, a property of the tool).
EROSION = tr.EROSION
FOREGROUND_MARGIN = 1e-3
EDGE_BAND = 0.05
MAX_HITS = 6
SURFACE_LIMIT = 0.10
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])
KERNEL = np.array([1.0, 3.0, 3.0, 1.0], dtype=np.float32) / np.float32(8.0)
CONTROLS = ("lod-zero", "no-offset", "no-foreground-test", "edge-clamp", "tint-removed", "attenuation-distance-doubled",
            "thickness-from-hint", "coverage-ignored", "background-env", "single-ior")
# F16 ticket 27b: the four counts of `exit_classes`, published by `render` (report.json) for the pre-measurement assertions of tools/f16_keys/27b.py.
EXIT_COUNTS = ("foreground_pixels", "offscreen_pixels", "fade_band_pixels", "foreground_silhouette_pixels")
# F16 ticket 28: the bed of `liquid` (ticket 28's Fixture: the plane y = -0.5, f(x, z) = 0.6 + 0.3 sin(2 pi x / 0.8) sin(2 pi z / 0.8) on R = G = B)
# and the choices of `liquid --control` (tool constants, not thresholds; ticket 29 appends its own control).
LIQUID_BED_Y = -0.5
LIQUID_BED_MEAN = 0.6
LIQUID_BED_AMPLITUDE = 0.3
LIQUID_BED_PERIOD = 0.8
LIQUID_CONTROLS = ("thickness-from-hint", "single-ior")


class Refusal(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


# --- pyramid twin ------------------------------------------------------------------------------------------------------

def pyramid_level_count(width, height):
    return int(max(width, height)).bit_length()   # floor(log2(max)) + 1


def source_level(image):
    """Level 0: min(max(x, 0), 65504) converted to float16 ROUNDING TOWARD ZERO, non-finite -> 0.  The engine writes level 0 as float
    into an RGBA16Float texture and the GPU's write conversion truncates (battery attempt 4, 2026-12-04: the level-0 captures of the
    pyr-checker rt and f14 arms equal the truncated conversion of their opaque captures on 100% of 2 764 800 values and the
    round-to-nearest-even one, numpy's astype, on 68% / 50%; the default arm's source is already exact in half).  The clamped value
    is non-negative, so truncation is RTE minus one ULP wherever RTE rounded up."""
    a = np.asarray(image, dtype=np.float32)
    a = np.where(np.isfinite(a), a, np.float32(0.0))
    a = np.minimum(np.maximum(a, np.float32(0.0)), np.float32(65504.0))
    nearest = a.astype(np.float16)
    bits = nearest.view(np.uint16).copy()
    bits[nearest.astype(np.float32) > a] -= np.uint16(1)
    return bits.view(np.float16)


def reduce_level(prev, width, height):
    """Texel (x, y) = sum_{r,c=-1..2} w[r+1] w[c+1] prev(clamp(2x + c), clamp(2y + r)), rows first, float32, stored as float16."""
    p = prev.astype(np.float32)
    sh, sw = p.shape[:2]
    ys, xs = 2 * np.arange(height), 2 * np.arange(width)
    rows = None
    for r in range(-1, 3):
        term = KERNEL[r + 1] * p[np.clip(ys + r, 0, sh - 1)]
        rows = term if rows is None else rows + term
    out = None
    for c in range(-1, 3):
        term = KERNEL[c + 1] * rows[:, np.clip(xs + c, 0, sw - 1)]
        out = term if out is None else out + term
    return out.astype(np.float16)


def level_sizes(width, height):
    return [(max(width >> k, 1), max(height >> k, 1)) for k in range(pyramid_level_count(width, height))]


def build_pyramid(image):
    h, w = image.shape[:2]
    levels = [source_level(image)]
    for k, (lw, lh) in enumerate(level_sizes(w, h)[1:], 1):
        levels.append(reduce_level(levels[-1], lw, lh))
    return levels


def pyr1_gate():
    """{"relative", "floor"} of gates.pyr1 in the file named by THRESHOLDS_PATH (read at every call)."""
    try:
        gate = json.loads(pathlib.Path(THRESHOLDS_PATH).read_text())["gates"]["pyr1"]
        values = {key: float(gate[key]) for key in ("relative", "floor")}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Refusal(EXIT_USAGE, f"gates.pyr1 of {THRESHOLDS_PATH} is missing or unreadable ({type(exc).__name__})")
    if not all(math.isfinite(v) and v > 0 for v in values.values()):
        raise Refusal(EXIT_USAGE, f"gates.pyr1 of {THRESHOLDS_PATH}: relative and floor must be positive and finite")
    return values


def threshold_label(relative):
    mantissa, exponent = math.frexp(relative)
    return f"2^{exponent - 1}" if mantissa == 0.5 else format(relative, "g")


def relative_difference(engine, twin, floor):
    a, b = np.asarray(engine, dtype=np.float64), np.asarray(twin, dtype=np.float64)
    return np.abs(a - b) / np.maximum(np.abs(b), floor)


def _texels(flags):
    """Number of texels with any flagged channel (elements when there is no channel axis)."""
    return int(np.count_nonzero(flags.any(axis=2) if flags.ndim == 3 else flags))


def compare_chain(engine_levels, source=None, gate=None):
    """Rows (level, max relative difference, texels above the PYR-1 relative threshold) of the engine levels against the twin applied
    to the engine's own previous level; level 0 against the clamped source rounded to half (0 ULP: the count is the number of
    differing texels).  The threshold and the floor come from `gate` (default: pyr1_gate())."""
    gate = pyr1_gate() if gate is None else gate
    rows = []
    first = np.asarray(engine_levels[0])
    reference = source_level(source) if source is not None else source_level(first)
    diff = relative_difference(first, reference, gate["floor"])
    rows.append((0, float(diff.max()), _texels(first.astype(np.float32) != reference.astype(np.float32))))
    for k in range(1, len(engine_levels)):
        engine = np.asarray(engine_levels[k])
        twin = reduce_level(np.asarray(engine_levels[k - 1]).astype(np.float16), engine.shape[1], engine.shape[0])
        diff = relative_difference(engine, twin, gate["floor"])
        rows.append((k, float(diff.max()), _texels(diff > gate["relative"])))
    return rows


def bilinear(level, uv):
    h, w = level.shape[:2]
    x, y = uv[:, 0] * w - 0.5, uv[:, 1] * h - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    xa, xb, ya, yb = np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1), np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1)

    def g(yi, xi):
        return level[yi, xi].astype(np.float64)
    top = g(ya, xa) * (1 - fx) + g(ya, xb) * fx
    bottom = g(yb, xa) * (1 - fx) + g(yb, xb) * fx
    return top * (1 - fy) + bottom * fy


def sample_pyramid(levels, uv, lod):
    """Trilinear, clamp to edge, texel centres at (i + 0.5) / size; no emulation of fixed-point sampler weights."""
    uv = np.clip(uv, 0.0, 1.0)
    k0 = np.floor(lod).astype(np.int64)
    frac = lod - k0
    k1 = np.minimum(k0 + 1, len(levels) - 1)
    out = np.zeros((len(uv), 3))
    for k in np.unique(k0):
        sel = k0 == k
        out[sel] += (1.0 - frac[sel])[:, None] * bilinear(levels[k], uv[sel])
    for k in np.unique(k1):
        sel = k1 == k
        out[sel] += frac[sel][:, None] * bilinear(levels[k], uv[sel])
    return out


# --- formulas ----------------------------------------------------------------------------------------------------------

def lod_for(roughness, ior, w0, levels):
    r = np.clip(np.asarray(roughness, dtype=np.float64), 0.04, 1.0)
    remapped = (r - 0.04) / 0.96
    gate = np.clip(2.0 * np.asarray(ior, dtype=np.float64) - 2.0, 0.0, 1.0)
    return np.clip(math.log2(w0) * remapped * gate, 0.0, levels - 1)


def channel_ior(ior, dispersion, channel):
    """rasterTransportDispersionIor (src/renderer/raster_transport_math.h, ticket 29): the index of refraction of colour channel 0 / 1 / 2."""
    ior = np.asarray(ior, dtype=np.float64)
    half = (ior - 1.0) * 0.025 * np.asarray(dispersion, dtype=np.float64)
    if channel == 0:
        return np.maximum(ior - half, 1.0)
    return ior + half if channel == 2 else ior


def beer_lambert(color, distance, length):
    """c^(length / distance) per channel in float32 with the guards of the engine's Beer-Lambert (colour floor 1e-6, no medium when
    the distance is not in (0, 3e38) or the length is not positive); color (n, k), distance (n,), length (n,)."""
    color = np.asarray(color, dtype=np.float32)
    distance = np.asarray(distance, dtype=np.float32)
    length = np.asarray(length, dtype=np.float32)
    ok = (distance > 0) & (distance < np.float32(3.0e38)) & (length > 0)
    c = np.clip(color, np.float32(1e-6), np.float32(1.0))
    with np.errstate(all="ignore"):
        value = np.exp(np.log(c) * (length / distance)[:, None])
    return np.where(ok[:, None], value, np.float32(1.0)).astype(np.float32)


def edge_weight(m, clip_w):
    return np.where(np.asarray(clip_w) <= 1e-6, 0.0, np.clip(np.asarray(m, dtype=np.float64) / EDGE_BAND, 0.0, 1.0))


def transmitted_weight(base, roughness, ior, t, metallic, thickness, att_color, att_distance, n_dot_v, ms, tint=True):
    """Step 8: T_rgb = t (1 - metallic) max(1 - E - C_ms, 0) tint A (n, 3)."""
    count = len(roughness)
    mu = np.clip(n_dot_v, 1e-4, 1.0)
    rough = np.clip(roughness, 0.04, 1.0)
    a, b = ref.dfg_lookup(mu, rough)
    f0 = ref.ior_factor(ior)
    energy = np.clip(f0 * a + b, 0.0, 1.0)
    if ms:
        complement = np.max(f15_ms.declared_complement(np.tile(np.asarray(f0, dtype=np.float64).reshape(-1, 1), (1, 3)), np.ones(count),
                                                       rough, mu, "table"), axis=-1)
    else:
        complement = 0.0
    absorb = beer_lambert(att_color, att_distance, thickness).astype(np.float64)
    tinted = base if tint else np.ones_like(base)
    return (t * (1.0 - metallic) * np.maximum(1.0 - energy - complement, 0.0))[:, None] * tinted * absorb


def layer_transmittance(t_rgb):
    return np.asarray(t_rgb) @ LUMINANCE


# --- camera and scene --------------------------------------------------------------------------------------------------

class Camera:
    def __init__(self, position, direction, up, fov_y, width, height, near=0.1):
        self.position = np.asarray(position, dtype=np.float64)
        f = np.asarray(direction, dtype=np.float64)
        self.forward = f / np.linalg.norm(f)
        r = np.cross(self.forward, np.asarray(up, dtype=np.float64))
        self.right = r / np.linalg.norm(r)
        self.up = np.cross(self.right, self.forward)
        self.fov_y, self.width, self.height, self.near = float(fov_y), int(width), int(height), float(near)
        self.tan_half = math.tan(self.fov_y / 2)

    def rays_at(self, pixel):
        scale = self.height / (2 * self.tan_half)
        x = (pixel % self.width + 0.5 - self.width / 2) / scale
        y = (self.height / 2 - (pixel // self.width + 0.5)) / scale
        d = self.forward[None, :] + self.right[None, :] * x[:, None] + self.up[None, :] * y[:, None]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def pixel_rays(self):
        return self.position, self.rays_at(np.arange(self.width * self.height))

    def project(self, points):
        """(u, v, clip.w): u = ndc.x / 2 + 1/2, v = -ndc.y / 2 + 1/2; clip.w = depth along the view direction (reverse-Z infinite)."""
        rel = points - self.position
        w = rel @ self.forward
        safe = np.where(w > 1e-6, w, 1.0)
        aspect = self.width / self.height
        ndc_x = (rel @ self.right) / (safe * aspect * self.tan_half)
        ndc_y = (rel @ self.up) / (safe * self.tan_half)
        u = np.where(w > 1e-6, ndc_x * 0.5 + 0.5, 0.5)
        v = np.where(w > 1e-6, -ndc_y * 0.5 + 0.5, 0.5)
        return u, v, w


def camera_from_snapshot(data):
    c = data["camera"]
    return Camera(c["position"], c["direction"], c["up"], c["fov_y_radians"], c["width"], c["height"], c.get("near", 0.1))


class Scene:
    """camera, env (the declared isotropic environment radiance), instances: [{"world": 4x4, "glass": spec dict or None}]."""

    def __init__(self, camera, env, instances):
        self.camera, self.env, self.instances = camera, float(env), instances

    def glass_arrays(self):
        n = len(self.instances)
        g = {k: np.zeros(n) for k in ("thickness_w", "thickness_factor", "alpha", "roughness", "ior", "t", "metallic", "att_distance")}
        g["dispersion"] = np.zeros(n)  # F16 ticket 29: KHR_materials_dispersion (record 1 word 17), 0 for every non-glass instance
        g["is_glass"] = np.zeros(n, dtype=bool)
        g["blend"] = np.zeros(n, dtype=bool)
        g["base"] = np.ones((n, 3))
        g["att_color"] = np.ones((n, 3))
        g["att_distance"][:] = np.inf
        for k, inst in enumerate(self.instances):
            spec = inst["glass"]
            if spec is None:
                continue
            m = np.asarray(inst["world"], dtype=np.float64)[:3, :3]
            g["is_glass"][k] = True
            g["thickness_factor"][k] = spec["thickness_factor"]
            g["thickness_w"][k] = spec["thickness_factor"] * float(np.min(np.linalg.norm(m, axis=0)))
            g["alpha"][k], g["blend"][k] = spec["alpha"], spec["blend"]
            g["roughness"][k], g["ior"][k], g["t"][k], g["metallic"][k] = spec["roughness"], spec["ior"], spec["transmission"], spec["metallic"]
            g["base"][k], g["att_color"][k], g["att_distance"][k] = spec["base"], spec["att_color"], spec["att_distance"]
            g["dispersion"][k] = spec["dispersion"]  # F16 ticket 29
        g["thin"] = g["thickness_w"] == 0.0
        return g


# --- ray casters (shared interface: hits(origin, dirs, max_hits, stop)) ---------------------------------------------------

class Hits:
    def __init__(self, n, k):
        self.t = np.full((n, k), np.inf)
        self.inst = np.full((n, k), -1, dtype=np.int64)
        self.back = np.zeros((n, k), dtype=bool)
        self.normal = np.zeros((n, k, 3))


def _truncate_after_stop(hits, stop):
    valid = hits.inst >= 0
    stopped = valid & stop[np.where(valid, hits.inst, 0)]
    after = (np.cumsum(stopped, axis=1) - stopped) > 0
    hits.t[after], hits.inst[after], hits.back[after] = np.inf, -1, False
    hits.normal[after] = 0.0


class AnalyticCaster:
    """Planes (the unit XZ plane of the engine's generatePlane, normal +Y) and boxes (unit cube), by world matrix."""

    def __init__(self, prims):
        self.prims = prims

    def hits(self, origin, dirs, max_hits, stop=None):
        n = len(dirs)
        cols_t, cols_i, cols_b, cols_n = [], [], [], []
        for prim in self.prims:
            m = np.asarray(prim["world"], dtype=np.float64)
            inv = np.linalg.inv(m)
            o = inv[:3, :3] @ origin + inv[:3, 3]
            d = dirs @ inv[:3, :3].T
            with np.errstate(all="ignore"):
                if prim["kind"] == "quad":
                    t = -o[1] / d[:, 1]
                    x, z = o[0] + t * d[:, 0], o[2] + t * d[:, 2]
                    ok = np.isfinite(t) & (t > 1e-9) & (np.abs(x) <= 0.5) & (np.abs(z) <= 0.5)
                    nw = inv[1, :3] / np.linalg.norm(inv[1, :3])
                    normals = np.broadcast_to(nw, (n, 3))
                    entries = [(t, ok, normals)]
                else:
                    t1, t2 = (-0.5 - o) / d, (0.5 - o) / d
                    near, far = np.minimum(t1, t2), np.maximum(t1, t2)
                    near = np.where(np.isnan(near), np.where(np.abs(o) <= 0.5, -np.inf, np.inf), near)
                    far = np.where(np.isnan(far), np.where(np.abs(o) <= 0.5, np.inf, -np.inf), far)
                    tn, tf = near.max(axis=1), far.min(axis=1)
                    hit = tn <= tf
                    an, af = near.argmax(axis=1), far.argmin(axis=1)
                    rows = np.arange(n)
                    sn = -np.sign(d[rows, an])
                    sf = np.sign(d[rows, af])
                    nl_n, nl_f = np.zeros((n, 3)), np.zeros((n, 3))
                    nl_n[rows, an], nl_f[rows, af] = sn, sf
                    wn = nl_n @ inv[:3, :3]
                    wf = nl_f @ inv[:3, :3]
                    wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-300)
                    wf /= np.maximum(np.linalg.norm(wf, axis=1, keepdims=True), 1e-300)
                    entries = [(tn, hit & (tn > 1e-9), wn), (tf, hit & (tf > 1e-9), wf)]
            for t, ok, normals in entries:
                cols_t.append(np.where(ok, t, np.inf))
                cols_i.append(np.where(ok, prim["instance"], -1))
                cols_b.append(ok & (np.sum(normals * dirs, axis=1) > 0))
                cols_n.append(normals)
        t, inst, back, normal = np.stack(cols_t, 1), np.stack(cols_i, 1), np.stack(cols_b, 1), np.stack(cols_n, 1)
        order = np.argsort(t, axis=1, kind="stable")[:, :max_hits]
        out = Hits(n, max_hits)
        width = order.shape[1]
        out.t[:, :width] = np.take_along_axis(t, order, 1)
        out.inst[:, :width] = np.take_along_axis(inst, order, 1)
        out.back[:, :width] = np.take_along_axis(back, order, 1)
        out.normal[:, :width] = np.take_along_axis(normal, order[:, :, None], 1)
        if stop is not None:
            _truncate_after_stop(out, stop)
        return out


class MitsubaCaster:
    """Pixel-centre rays on the snapshot meshes with Mitsuba (hit position, interpolated shading normal, shape), stepping through
    successive hits; a ray ends at its first non-glass instance (`stop`)."""

    EPS = 2e-4

    def __init__(self, root, data, threads=4):
        import drjit as dr
        import mitsuba as mi
        self.dr, self.mi = dr, mi
        self.scene = ref.mitsuba_scene(pathlib.Path(root), data, threads)
        identifiers = np.asarray(dr.reinterpret_array(mi.UInt32, self.scene.shapes_dr()))
        self.index_of = {int(i): int(shape.id().split("_")[1]) for shape, i in zip(self.scene.shapes(), identifiers)}

    def hits(self, origin, dirs, max_hits, stop=None):
        dr, mi = self.dr, self.mi
        n = len(dirs)
        out = Hits(n, max_hits)
        active = np.arange(n)
        total = np.zeros(n)
        for k in range(max_hits):
            if not len(active):
                break
            d = dirs[active]
            o = origin[None, :] + d * total[active][:, None]
            ray = mi.Ray3f(mi.Point3f(*[mi.Float(o[:, c].astype(np.float32)) for c in range(3)]),
                           mi.Vector3f(*[mi.Float(d[:, c].astype(np.float32)) for c in range(3)]))
            si = self.scene.ray_intersect(ray)
            valid = np.asarray(si.is_valid())
            t = np.asarray(si.t).astype(np.float64)
            normal = np.stack([np.asarray(si.sh_frame.n.x), np.asarray(si.sh_frame.n.y), np.asarray(si.sh_frame.n.z)], 1).astype(np.float64)
            shape = np.asarray(dr.reinterpret_array(mi.UInt32, si.shape)).astype(np.int64)
            inst = np.array([self.index_of.get(int(s), -1) for s in shape]) if len(shape) else shape
            valid &= inst >= 0
            rows = active[valid]
            total_hit = total[rows] + t[valid]
            out.t[rows, k] = total_hit
            out.inst[rows, k] = inst[valid]
            out.normal[rows, k] = normal[valid]
            out.back[rows, k] = np.sum(normal[valid] * dirs[rows], axis=1) > 0
            total[rows] = total_hit + self.EPS
            keep = ~stop[inst[valid]] if stop is not None else np.ones(int(valid.sum()), dtype=bool)
            active = rows[keep]
        return out


# --- analysis (mask) and shading ---------------------------------------------------------------------------------------

class Analysis:
    pass


def analyse(scene, caster):
    cam = scene.camera
    w, h = cam.width, cam.height
    origin, dirs = cam.pixel_rays()
    g = scene.glass_arrays()
    hits = caster.hits(origin, dirs, MAX_HITS, ~g["is_glass"])
    valid = hits.inst >= 0
    safe = np.where(valid, hits.inst, 0)
    glass_hit = valid & g["is_glass"][safe]
    opaque_hit = valid & ~g["is_glass"][safe]
    counted = glass_hit & (g["thin"][safe] | ~hits.back)
    t_opaque = np.where(opaque_hit, hits.t, np.inf).min(axis=1)
    before = counted & (hits.t < t_opaque[:, None])
    count = before.sum(axis=1)
    first = np.argmax(before, axis=1)
    an = Analysis()
    an.width, an.height = w, h
    an.mask = count == 1
    an.dropped = count >= 2
    an.idx = np.flatnonzero(an.mask)
    rows = an.idx
    an.inst = hits.inst[rows, first[rows]]
    an.t = hits.t[rows, first[rows]]
    an.normal = hits.normal[rows, first[rows]]
    zscale = dirs @ cam.forward
    an.zmap = np.where(np.isfinite(t_opaque), t_opaque * zscale, np.inf)
    an.roi = erode(an.mask.reshape(h, w), EROSION)
    return an


def erode(mask, radius):
    h, w = mask.shape
    padded = np.zeros((h + 2 * radius, w + 2 * radius), dtype=bool)
    padded[radius:radius + h, radius:radius + w] = mask
    out = np.ones_like(mask)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out &= padded[dy:dy + h, dx:dx + w]
    return out


def surface_limit_exceeded(an):
    total = int(an.mask.sum() + an.dropped.sum())
    return total > 0 and an.dropped.sum() / total > SURFACE_LIMIT


class Shaded:
    pass


def glsl_refract(incident, normal, eta):
    cos_n = np.sum(normal * incident, axis=1)
    k = 1.0 - eta * eta * (1.0 - cos_n * cos_n)
    d = eta[:, None] * incident - (eta * cos_n + np.sqrt(np.maximum(k, 0.0)))[:, None] * normal
    return np.where((k >= 0)[:, None], d, 0.0)


def foreground_silhouette(an, width, height, u, v, z_f, checked):
    """F16 ticket 27b: bool over the mask pixels (`an.idx`): True for a checked pixel (not thin, exit point on screen) whose in-front decision
    of step 5 (`zmap[t] < z_f (1 - FOREGROUND_MARGIN)`) is not the same at all nine texels around its refracted texel (the 3 x 3 window,
    clamped to the image); False for every unchecked pixel.  Computed whatever the controls."""
    tx = np.clip(np.floor(np.where(checked, u, 0.0) * width).astype(np.int64), 0, width - 1)
    ty = np.clip(np.floor(np.where(checked, v, 0.0) * height).astype(np.int64), 0, height - 1)
    decisions = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x, y = np.clip(tx + dx, 0, width - 1), np.clip(ty + dy, 0, height - 1)
            decisions.append(an.zmap[y * width + x] < z_f * (1.0 - FOREGROUND_MARGIN))
    stack = np.stack(decisions)
    return checked & (stack.any(axis=0) != stack.all(axis=0))


def shade(an, scene, levels, opaque, ms=True, controls=frozenset(), dispersion=False):
    cam = scene.camera
    w, h = cam.width, cam.height
    env = scene.env
    image = np.asarray(opaque, dtype=np.float64).copy()
    out = Shaded()
    out.image, out.idx = image, an.idx
    out.unrefracted = np.zeros(len(an.idx), dtype=bool)
    out.t_rgb = np.zeros((len(an.idx), 3))
    if not len(an.idx):
        return out
    g = scene.glass_arrays()
    idx, inst = an.idx, an.inst
    dirs = cam.rays_at(idx)
    normal = an.normal.copy()
    flip = np.sum(normal * dirs, axis=1) > 0
    normal[flip] = -normal[flip]
    n_dot_v = np.sum(normal * -dirs, axis=1)
    point = cam.position[None, :] + dirs * an.t[:, None]
    z_f = an.t * (dirs @ cam.forward)
    base, rough, ior, t = g["base"][inst], g["roughness"][inst], g["ior"][inst], g["t"][inst]
    metallic, att_color, att_distance = g["metallic"][inst], g["att_color"][inst], g["att_distance"][inst].copy()
    thick = g["thickness_factor"][inst] if "thickness-from-hint" in controls else g["thickness_w"][inst]
    thin = g["thin"][inst] | ("no-offset" in controls)
    if "attenuation-distance-doubled" in controls:
        att_distance = att_distance * 2.0
    t_rgb = transmitted_weight(base, rough, ior, t, metallic, thick, att_color, att_distance, n_dot_v, ms, tint="tint-removed" not in controls)
    lod = np.zeros(len(idx)) if "lod-zero" in controls else lod_for(rough, ior, w, len(levels))
    # step 4: exit point
    d = glsl_refract(dirs, normal, 1.0 / np.maximum(ior, 1.0))
    norm = np.linalg.norm(d, axis=1)
    d = np.where((norm > 1e-12)[:, None], d / np.maximum(norm, 1e-300)[:, None], dirs)
    u, v, clip_w = cam.project(point + d * thick[:, None])
    uv_r = np.stack([u, v], axis=1)
    uv_0 = np.stack([(idx % w + 0.5) / w, (idx // w + 0.5) / h], axis=1)
    on_screen = (clip_w > 1e-6) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    # step 5: foreground test (refracted pixels only, exit point on screen)
    unref = np.zeros(len(idx), dtype=bool)
    if "no-foreground-test" not in controls:
        check = ~thin & on_screen
        tx = np.minimum(np.floor(u * w).astype(np.int64), w - 1)
        ty = np.minimum(np.floor(v * h).astype(np.int64), h - 1)
        z_s = an.zmap[np.where(check, ty * w + tx, 0)]
        unref = check & (z_s < z_f * (1.0 - FOREGROUND_MARGIN))
    own = thin | unref
    # step 7: missing background
    m = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    weight = np.where(own, 1.0, edge_weight(m, clip_w))
    # F16 ticket 27b: what `exit_classes` reads, recorded before the edge-clamp control rewrites the weight and whatever the controls are.
    out.on_screen, out.thin, out.weight_declared = on_screen, thin, weight.copy()
    out.silhouette = foreground_silhouette(an, w, h, u, v, z_f, ~thin & on_screen)
    if "edge-clamp" in controls:
        weight = np.where(own | (clip_w > 1e-6), 1.0, 0.0)
        weight = np.where(clip_w <= 1e-6, 1.0, weight)
    uv = np.where(own[:, None] | (clip_w <= 1e-6)[:, None], uv_0, uv_r)
    sample = sample_pyramid(levels, uv, lod)
    if dispersion:
        # ticket 29 (brief 29 R5): the green channel decided the foreground test, the weight and the fallback above; each refracted pixel's red
        # and blue channels tap the pyramid at their own exit point and level of detail (the green uv when their clip w <= 1e-6).
        refracted = ~own & (clip_w > 1e-6)
        for channel in (0, 2):
            ior_c = ior if "single-ior" in controls else channel_ior(ior, g["dispersion"][inst], channel)
            d_c = glsl_refract(dirs, normal, 1.0 / np.maximum(ior_c, 1.0))
            norm_c = np.linalg.norm(d_c, axis=1)
            d_c = np.where((norm_c > 1e-12)[:, None], d_c / np.maximum(norm_c, 1e-300)[:, None], dirs)
            u_c, v_c, w_c = cam.project(point + d_c * thick[:, None])
            uv_c = np.where((w_c > 1e-6)[:, None], np.stack([u_c, v_c], axis=1), uv)
            lod_c = np.zeros(len(idx)) if "lod-zero" in controls else lod_for(rough, ior_c, w, len(levels))
            sample[:, channel] = np.where(refracted, sample_pyramid(levels, uv_c, lod_c)[:, channel], sample[:, channel])
    l_t = weight[:, None] * sample + (1.0 - weight)[:, None] * env
    if "background-env" in controls:
        l_t = np.full_like(sample, env)
    # step 9 and 10, 11
    variant = "declared-not-tinted" if "tint-removed" in controls else "spec"
    declared = tr.declared_pixel(base, rough, ior, t, thick, att_color, att_distance, n_dot_v, env, variant=variant, ms=ms)
    reflection = declared - env * t_rgb
    alpha = np.where(g["blend"][inst] & ("coverage-ignored" not in controls), g["alpha"][inst], 1.0)
    background = image.reshape(-1, 3)[idx]
    image.reshape(-1, 3)[idx] = (1.0 - alpha)[:, None] * background + alpha[:, None] * (reflection + t_rgb * l_t)
    out.unrefracted, out.t_rgb, out.n_dot_v = unref, t_rgb, n_dot_v
    return out


def exit_classes(an, shaded):
    """F16 ticket 27b: the class of every mask pixel by what its exit point does, and the four counts of the ticket's pre-measurement
    assertions.  `classes` is int32 (height, width): 0 outside the mask, else (in this order of precedence) 1 thin, 5 unrefracted (the
    foreground test took the pixel's own sample), 4 not thin and not on screen (off screen or behind the camera), 3 on screen and refracted
    with 0 < weight < 1 (the fade band), 2 the rest (refracted, weight 1).  `counts`: `foreground_pixels` (class 5), `offscreen_pixels`
    (class 4) and `fade_band_pixels` (class 3) inside the ROI, `foreground_silhouette_pixels` (the flag of `foreground_silhouette`) over the
    mask.  It reads what `shade` recorded (`thin`, `on_screen`, `unrefracted`, `weight_declared`, `silhouette`)."""
    height, width = an.height, an.width
    classes = np.zeros(height * width, dtype=np.int32)
    counts = {name: 0 for name in EXIT_COUNTS}
    if len(an.idx):
        weight = shaded.weight_declared
        ids = np.full(len(an.idx), 2, dtype=np.int32)
        ids[(weight > 0.0) & (weight < 1.0)] = 3
        ids[~shaded.thin & ~shaded.on_screen] = 4
        ids[shaded.unrefracted] = 5
        ids[shaded.thin] = 1
        classes[an.idx] = ids
        roi = np.asarray(an.roi).reshape(-1)
        counts["foreground_pixels"] = int(np.count_nonzero((classes == 5) & roi))
        counts["offscreen_pixels"] = int(np.count_nonzero((classes == 4) & roi))
        counts["fade_band_pixels"] = int(np.count_nonzero((classes == 3) & roi))
        counts["foreground_silhouette_pixels"] = int(np.count_nonzero(shaded.silhouette))
    return classes.reshape(height, width), counts


# --- snapshots -----------------------------------------------------------------------------------------------------------

def ply_properties(path):
    names = []
    with open(path, "rb") as stream:
        for line in stream:
            text = line.decode("latin-1").strip()
            if text.startswith("property") and "list" not in text:
                names.append(text.split()[-1])
            if text == "end_header":
                break
    return names


def scene_from_snapshot(root, data):
    camera = camera_from_snapshot(data)
    if any(data["camera"].get("jitter_pixels", [0, 0])):
        raise Refusal(EXIT_JITTER, "jittered snapshot: no raster-transport key runs under MetalFX temporal")
    if any(float(light.get("intensity", 0)) > 0 for light in data["lights"]) or any(light["type"] != 6 for light in data["sampled_lights"]):
        raise Refusal(EXIT_LIGHTS, "analytic lights: the lit terms are gated by LIT-1..3, not by this tool")
    if data.get("fog"):
        raise Refusal(EXIT_FOG, "fog on the transparent fragment is not modelled (reference of FOG-1)")
    sky = data["sky"]
    if not sky[0] == sky[1] == sky[2]:
        raise Refusal(EXIT_UNSUPPORTED, "the declared environment must be isotropic and grey")
    instances = []
    for instance in data["instances"]:
        material = data["materials"][instance["material"]]
        bits = int(material.get("feature_bits", 0))
        world = np.asarray(instance["world"], dtype=np.float64).reshape(4, 4, order="F")
        glass = None
        if bits & tr.FEATURE_TRANSMISSION:
            glass = glass_spec(root, data, instance, material)
        instances.append({"world": world, "glass": glass})
    return Scene(camera, float(sky[0]), instances)


def glass_spec(root, data, instance, material, liquid=False):
    if any(int(i) != INVALID for i in material["textures"]):
        raise Refusal(EXIT_TEXTURES, "the glass samples a texture")
    first = int(material["extension_index"])
    records = data["material_extensions"]["records"]
    r0, r1 = records[first], records[first + 1]
    if len(r0) != tr.EXTENSION_RECORD_WORDS or len(r1) != tr.EXTENSION_RECORD_WORDS:
        raise Refusal(EXIT_UNSUPPORTED, "a material extension record must hold 20 words")
    if int(r1[10]) != INVALID or int(r1[12]) != INVALID:
        raise Refusal(EXIT_TEXTURES, "a transmission or thickness texture is set")
    if float(material["metallic"]) > 0:
        raise Refusal(EXIT_METALLIC, "metallic > 0 on a raster-transport surface")
    flags = int(material["flags"]) & 0xFF
    if flags & FLAG_SCENE_THICKNESS and not liquid:  # F16 ticket 28: `liquid` judges a liquid, `render` (RAS-1's model) never does
        raise Refusal(EXIT_UNSUPPORTED, "scene-thickness material (liquids belong to ticket 28)")
    if float(material["alpha_cutoff"]) > 0:
        raise Refusal(EXIT_UNSUPPORTED, "alpha-masked raster-transport material")
    ior = tr.f32(r0[0])
    if not ior >= 1.0:
        raise Refusal(EXIT_UNSUPPORTED, "ior < 1")
    names = ply_properties(pathlib.Path(root) / data["meshes"][instance["mesh"]])
    if any(n in ("red", "green", "blue", "alpha") or n.lower().startswith("color") for n in names):
        raise Refusal(EXIT_VERTEX_COLOURS, "vertex colours on a raster-transport surface")
    return {"base": [float(c) for c in material["base"][:3]], "alpha": float(material["base"][3]), "blend": bool(flags & FLAG_BLEND),
            "roughness": float(material["roughness"]), "ior": ior, "transmission": tr.f32(r1[9]), "thickness_factor": tr.f32(r1[11]),
            "att_color": [tr.f32(r1[13]), tr.f32(r1[14]), tr.f32(r1[15])], "att_distance": tr.f32(r1[16]), "metallic": 0.0,
            "dispersion": tr.f32(r1[17])}  # F16 ticket 29: GPUMaterialExt1::dispersion, word 17 of record 1 (material_extension_pack.cpp:91)


def command_render(args):
    if "single-ior" in (args.control or []) and not args.dispersion:  # F16 ticket 29
        raise Refusal(EXIT_USAGE, "single-ior needs --dispersion")
    root = pathlib.Path(args.snapshot).resolve()
    data = json.loads((root / "scene.json").read_text())
    if data.get("schema") != 1 or data.get("linear") is not True:
        raise Refusal(EXIT_USAGE, "unsupported or non-linear snapshot")
    scene = scene_from_snapshot(root, data)
    if not args.dispersion and any(i["glass"] is not None and i["glass"]["dispersion"] != 0.0 for i in scene.instances):  # F16 ticket 29
        raise Refusal(EXIT_UNSUPPORTED, "a glass carries KHR_materials_dispersion: render it with --dispersion")
    cam = scene.camera
    opaque = read_pfm(pathlib.Path(args.opaque) if args.opaque else root / "opaque.pfm")
    if opaque.shape[:2] != (cam.height, cam.width):
        raise Refusal(EXIT_USAGE, f"opaque capture {opaque.shape[1]}x{opaque.shape[0]} does not match the camera {cam.width}x{cam.height}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    controls = frozenset(args.control or [])
    ms = args.specular_ms == "on"
    report = {"caster": "mitsuba", "specular_ms": ms, "controls": sorted(controls), "width": cam.width, "height": cam.height,
              "dispersion": bool(args.dispersion)}  # F16 ticket 29
    if any(i["glass"] is not None for i in scene.instances):
        an = analyse(scene, MitsubaCaster(root, data, args.threads))
        if surface_limit_exceeded(an):
            raise Refusal(EXIT_MULTI_SURFACE, f"more than one counted transparent surface on {an.dropped.sum()} pixels "
                                              f"({an.mask.sum()} in the mask)")
        shaded = shade(an, scene, build_pyramid(opaque), opaque, ms, controls, dispersion=args.dispersion)  # F16 ticket 29
        image, mask, roi, dropped = shaded.image, an.mask, an.roi, int(an.dropped.sum())
        unref = np.zeros(cam.width * cam.height, dtype=bool)
        unref[an.idx] = shaded.unrefracted
        classes, counts = exit_classes(an, shaded)  # F16 ticket 27b
        silhouette = np.zeros(cam.width * cam.height, dtype=np.float32)
        if len(an.idx):
            silhouette[an.idx] = shaded.silhouette
        report["mean_layer_transmittance"] = float(layer_transmittance(shaded.t_rgb).mean()) if len(an.idx) else 0.0
        if args.depth:
            depth = read_pfm(pathlib.Path(args.depth))[..., 0].reshape(-1)
            z_view = np.where(depth > 0, cam.near / np.maximum(depth, 1e-30), np.inf)
            both = np.isfinite(an.zmap) & np.isfinite(z_view)
            report["depth_cross_check_max_relative"] = float(np.max(np.abs(an.zmap[both] - z_view[both]) / z_view[both])) if both.any() else None
    else:
        image, mask, roi, dropped = opaque.astype(np.float64), np.zeros((cam.height, cam.width), bool), None, 0
        roi = mask
        unref = np.zeros(cam.width * cam.height, dtype=bool)
        classes, counts = np.zeros((cam.height, cam.width), dtype=np.int32), {name: 0 for name in EXIT_COUNTS}  # F16 ticket 27b: no glass
        silhouette = np.zeros(cam.width * cam.height, dtype=np.float32)
    report.update(mask_pixels=int(mask.sum()), roi_pixels=int(roi.sum()), dropped_pixels=dropped, unrefracted_pixels=int(unref.sum()))
    report.update(counts)  # F16 ticket 27b: foreground_pixels, offscreen_pixels, fade_band_pixels, foreground_silhouette_pixels
    def plane(a):
        return np.repeat(np.asarray(a, dtype=np.float32).reshape(cam.height, cam.width, 1), 3, axis=2)
    write_pfm(out / "render.pfm", image.astype(np.float32))
    write_pfm(out / "mask.pfm", plane(mask))
    write_pfm(out / "roi.pfm", plane(roi))
    write_pfm(out / "unrefracted.pfm", plane(unref))
    # F16 ticket 27b: channel 0 the class id of `exit_classes`, channel 1 the silhouette flag, channel 2 zero.
    write_pfm(out / "classes.pfm", np.stack([classes.astype(np.float32), silhouette.reshape(cam.height, cam.width), np.zeros((cam.height, cam.width), np.float32)], axis=2))
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"render: mask={report['mask_pixels']} roi={report['roi_pixels']} dropped={dropped} unrefracted={report['unrefracted_pixels']}"
          f" offscreen={report['offscreen_pixels']} fade={report['fade_band_pixels']} foreground_silhouette={report['foreground_silhouette_pixels']}")
    return 0


def command_liquid(args):
    """F16 ticket 28: the closed form of a liquid over a plane-parallel layer (ticket 28's "Reference", written from the ticket, never from the
    MSL; no pyramid, no depth image, no ray caster).  The snapshot holds ONE liquid instance (a material with MATERIAL_FLAG_SCENE_THICKNESS
    and the TRANSMISSION and VOLUME feature bits: an axis-aligned plane or box whose top face is the water surface) and a bed (an instance
    at the world y of LIQUID_BED_Y).  For every ROI pixel (the top face's footprint, eroded by EROSION pixels): the ray meets the surface
    P at y = top, r = refract(-V, +Y, 1 / ior), the path is x = H / |r.y| (H = top - LIQUID_BED_Y), the exit point Q = P + r x lies on
    the bed, and b = R + T f(Q.x, Q.z) with R and T the declared reflection and weight terms (steps 8-9 of ticket 25) and f the bed's
    texture function.  Control `thickness-from-hint`: x = the world hint (thickness factor times the smallest column norm of the world
    matrix), the defect the scene-depth path replaces."""
    if "single-ior" in (args.control or []) and not args.dispersion:  # F16 ticket 29
        raise Refusal(EXIT_USAGE, "single-ior needs --dispersion")
    root = pathlib.Path(args.snapshot).resolve()
    data = json.loads((root / "scene.json").read_text())
    if data.get("schema") != 1 or data.get("linear") is not True:
        raise Refusal(EXIT_USAGE, "unsupported or non-linear snapshot")
    camera = camera_from_snapshot(data)
    # The four checks of scene_from_snapshot, repeated with its conditions, codes and messages (it would refuse the liquid itself).
    if any(data["camera"].get("jitter_pixels", [0, 0])):
        raise Refusal(EXIT_JITTER, "jittered snapshot: no raster-transport key runs under MetalFX temporal")
    if any(float(light.get("intensity", 0)) > 0 for light in data["lights"]) or any(light["type"] != 6 for light in data["sampled_lights"]):
        raise Refusal(EXIT_LIGHTS, "analytic lights: the lit terms are gated by LIT-1..3, not by this tool")
    if data.get("fog"):
        raise Refusal(EXIT_FOG, "fog on the transparent fragment is not modelled (reference of FOG-1)")
    sky = data["sky"]
    if not sky[0] == sky[1] == sky[2]:
        raise Refusal(EXIT_UNSUPPORTED, "the declared environment must be isotropic and grey")
    env = float(sky[0])
    # The liquid: MATERIAL_FLAG_SCENE_THICKNESS in the flags word with TRANSMISSION | VOLUME (32 | 64) in the feature bits.
    features = 32 | 64
    liquids = [k for k, instance in enumerate(data["instances"])
               if int(data["materials"][instance["material"]]["flags"]) & FLAG_SCENE_THICKNESS
               and int(data["materials"][instance["material"]].get("feature_bits", 0)) & features == features]
    if len(liquids) != 1:
        raise Refusal(EXIT_UNSUPPORTED, "exactly one liquid instance")
    water = data["instances"][liquids[0]]
    glass = glass_spec(root, data, water, data["materials"][water["material"]], liquid=True)
    if glass["dispersion"] != 0.0 and not args.dispersion:  # F16 ticket 29
        raise Refusal(EXIT_UNSUPPORTED, "a glass carries KHR_materials_dispersion: render it with --dispersion")
    world = ref.instance_matrix(water)
    linear = world[:3, :3]
    if float(np.abs(linear - np.diag(np.diag(linear))).max()) >= 1e-6 or not world[1, 1] > 0.0:
        raise Refusal(EXIT_UNSUPPORTED, "the liquid's world matrix must be axis aligned with a positive y scale")
    vertices, _ = ref.read_ply(root / data["meshes"][water["mesh"]])
    local = {axis: (float(vertices[axis].min()), float(vertices[axis].max())) for axis in ("x", "y", "z")}
    top = float(world[1, 3] + world[1, 1] * local["y"][1])
    x_low, x_high = sorted((float(world[0, 3] + world[0, 0] * local["x"][0]), float(world[0, 3] + world[0, 0] * local["x"][1])))
    z_low, z_high = sorted((float(world[2, 3] + world[2, 2] * local["z"][0]), float(world[2, 3] + world[2, 2] * local["z"][1])))
    if not any(k != liquids[0] and abs(ref.instance_matrix(instance)[1, 3] - LIQUID_BED_Y) <= 1e-6 for k, instance in enumerate(data["instances"])):
        raise Refusal(EXIT_UNSUPPORTED, f"no bed: an instance whose world translation y is {LIQUID_BED_Y}")
    depth = top - LIQUID_BED_Y
    if not depth > 0.0:
        raise Refusal(EXIT_UNSUPPORTED, "the liquid's top face must lie above the bed")
    # The mask: the pixel-centre rays that meet the top plane inside the footprint (closed interval); the ROI erodes it by EROSION pixels.
    width, height = camera.width, camera.height
    dirs = camera.rays_at(np.arange(width * height))
    with np.errstate(all="ignore"):
        t_top = (top - camera.position[1]) / dirs[:, 1]
    hit = camera.position[None, :] + dirs * t_top[:, None]
    inside = ((dirs[:, 1] < 0.0) & (t_top > 0.0) & (hit[:, 0] >= x_low) & (hit[:, 0] <= x_high) & (hit[:, 2] >= z_low) & (hit[:, 2] <= z_high))
    mask = inside.reshape(height, width)
    roi = erode(mask, EROSION)
    pick = np.flatnonzero(roi.reshape(-1))
    count = len(pick)
    if count == 0:
        raise Refusal(EXIT_UNSUPPORTED, "no water pixel: the liquid's top face does not cover a pixel of the image")
    d, point = dirs[pick], hit[pick]
    n_dot_v = -d[:, 1]
    ior = np.full(count, glass["ior"])
    refracted = glsl_refract(d, np.tile(np.array([0.0, 1.0, 0.0]), (count, 1)), 1.0 / ior)
    refracted = refracted / np.linalg.norm(refracted, axis=1)[:, None]
    hint_world = float(glass["thickness_factor"]) * float(np.min(np.linalg.norm(linear, axis=0)))
    controls = frozenset(args.control or [])
    x = np.full(count, hint_world) if "thickness-from-hint" in controls else depth / np.abs(refracted[:, 1])
    exit_point = point + refracted * x[:, None]
    u, v, clip_w = camera.project(exit_point)
    margin = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    if not bool(np.all(clip_w > 1e-6)) or not bool(np.all(margin > EDGE_BAND)):
        raise Refusal(EXIT_UNSUPPORTED, "an exit point lies in the edge fade band")
    f = LIQUID_BED_MEAN + LIQUID_BED_AMPLITUDE * (np.sin(2 * np.pi * exit_point[:, 0] / LIQUID_BED_PERIOD) *
                                                  np.sin(2 * np.pi * exit_point[:, 2] / LIQUID_BED_PERIOD))
    ms = args.specular_ms == "on"
    base, rough, transmission = np.tile(np.asarray(glass["base"], dtype=np.float64), (count, 1)), np.full(count, glass["roughness"]), np.full(count, glass["transmission"])
    att_color, att_distance = np.tile(np.asarray(glass["att_color"], dtype=np.float64), (count, 1)), np.full(count, glass["att_distance"])
    t_rgb = transmitted_weight(base, rough, ior, transmission, np.zeros(count), x, att_color, att_distance, n_dot_v, ms)
    declared = tr.declared_pixel(base, rough, ior, transmission, x, att_color, att_distance, n_dot_v, env, variant="spec", ms=ms)
    radiance = (declared - env * t_rgb) + t_rgb * f[:, None]  # coverage 1: alphaMode OPAQUE
    if args.dispersion:
        # F16 ticket 29 (brief 29 R6, review finding 1 (a)): ONE scene-depth sample (the layer depth) for the three channels; green keeps
        # the path, exit point, weights T and absorption above; red and blue refract with their own ior and reach the bed at their own exit point.
        for channel in (0, 2):
            ior_c = ior if "single-ior" in controls else channel_ior(ior, glass["dispersion"], channel)
            r_c = glsl_refract(d, np.tile(np.array([0.0, 1.0, 0.0]), (count, 1)), 1.0 / ior_c)
            r_c = r_c / np.linalg.norm(r_c, axis=1)[:, None]
            x_c = np.full(count, hint_world) if "thickness-from-hint" in controls else depth / np.abs(r_c[:, 1])
            q_c = point + r_c * x_c[:, None]
            u_c, v_c, w_c = camera.project(q_c)
            margin_c = np.minimum(np.minimum(u_c, 1 - u_c), np.minimum(v_c, 1 - v_c))
            if not bool(np.all(w_c > 1e-6)) or not bool(np.all(margin_c > EDGE_BAND)):
                raise Refusal(EXIT_UNSUPPORTED, "an exit point lies in the edge fade band")
            f_c = LIQUID_BED_MEAN + LIQUID_BED_AMPLITUDE * (np.sin(2 * np.pi * q_c[:, 0] / LIQUID_BED_PERIOD) *
                                                        np.sin(2 * np.pi * q_c[:, 2] / LIQUID_BED_PERIOD))
            radiance[:, channel] = (declared - env * t_rgb)[:, channel] + t_rgb[:, channel] * f_c
    image = np.zeros((height * width, 3))
    image[pick] = radiance
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def plane(a):
        return np.repeat(np.asarray(a, dtype=np.float32).reshape(height, width, 1), 3, axis=2)

    report = {"caster": "analytic-liquid", "specular_ms": ms, "controls": sorted(controls), "width": width, "height": height,
              "mask_pixels": int(mask.sum()), "roi_pixels": int(count), "depth": float(depth), "ior": float(glass["ior"]),
              "path_min": float(x.min()), "path_mean": float(np.mean(x)), "path_max": float(x.max()), "exit_margin_min": float(margin.min()),
              "hint_world": hint_world, "dispersion": bool(args.dispersion)}  # F16 ticket 29
    write_pfm(out / "render.pfm", image.reshape(height, width, 3).astype(np.float32))
    write_pfm(out / "mask.pfm", plane(mask))
    write_pfm(out / "roi.pfm", plane(roi))
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"liquid: mask={report['mask_pixels']} roi={report['roi_pixels']} path={report['path_min']:.6f}..{report['path_max']:.6f} "
          f"margin={report['exit_margin_min']:.6f}")
    return 0


def command_pyramid(args):
    if args.compare:
        folder = pathlib.Path(args.compare)
        levels = []
        while (folder / f"level{len(levels)}.pfm").is_file():
            levels.append(read_pfm(folder / f"level{len(levels)}.pfm").astype(np.float16))
        if len(levels) < 2:
            raise Refusal(EXIT_USAGE, "need level0.pfm and level1.pfm in the directory")
        source = read_pfm(folder / "opaque.pfm") if (folder / "opaque.pfm").is_file() else None
        gate = pyr1_gate()
        rows = compare_chain(levels, source, gate)
        label = threshold_label(gate["relative"])
        if source is not None:
            print(f"level 0 vs clamped source rounded to half: max_rel={rows[0][1]:.6e} differing_texels={rows[0][2]}")
        for level, max_rel, count in rows[1:]:
            print(f"level {level}: max_rel={max_rel:.6e} above_{label}={count} texels={levels[level].shape[0] * levels[level].shape[1]}")
        return 0
    if not args.source or not args.out:
        raise Refusal(EXIT_USAGE, "pyramid needs SRC.pfm and --out DIR, or --compare DIR")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, level in enumerate(build_pyramid(read_pfm(args.source))):
        write_pfm(out / f"level{k}.pfm", level.astype(np.float32))
    return 0


# --- selftest ------------------------------------------------------------------------------------------------------------

RIG_W, RIG_H = 1280, 720
BACKDROP_Z = -3.0
TOLERANCE = 1e-3
ABS_FLOOR = 1e-4


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def world_matrix(position, rotation, scale):
    m = np.eye(4)
    m[:3, :3] = rotation @ np.diag(scale)
    m[:3, 3] = position
    return m


def backdrop_radiance(x, y):
    return 1.0 + 0.5 * np.sin(2 * np.pi * x / 1.6) * np.sin(2 * np.pi * y / 1.6)


OCCLUDER_Z, OCCLUDER_RADIANCE = 2.0, 3.0
_OPAQUE = {}


class Rig:
    """The S3 family: camera (0, 1, 4) -> (0, 1, 0), fov 60, backdrop plane z = -3, a slab (pane or closed box) at `center`, an
    optional opaque occluder column at half the slab's view depth (pixel columns [x0, x1))."""

    DEFAULTS = dict(shape="pane", yaw=0.0, thickness_w=0.1, ior=1.5, roughness=0.0, tint=(1.0, 1.0, 1.0), att_color=(1.0, 1.0, 1.0),
                    att_distance=math.inf, env=0.0, blend=False, alpha=1.0, center=(0.0, 1.0, 0.0), column=None, mirrored=False,
                    transmission=1.0, scale_y=0.5, dispersion=0.0)

    def __init__(self, **p):
        self.p = {**self.DEFAULTS, **p}
        self.key = tuple(sorted(self.p.items()))
        q = self.p
        self.camera = Camera((0, 1, 4), (0, 0, -1), (0, 1, 0), math.radians(60), RIG_W, RIG_H)
        rot = rot_y(math.radians(q["yaw"]))
        if q["shape"] == "pane":
            scale = (2.0, q["scale_y"], 2.0)
            world = world_matrix(q["center"], rot @ rot_x(math.pi / 2), scale)
            min_col = min(scale)
        else:
            scale = (2.0, 2.0, 0.3)
            world = world_matrix(q["center"], rot, scale)
            min_col = 0.3
        if q["mirrored"]:
            world = world @ np.diag([-1.0, 1.0, 1.0, 1.0])
        self.slab_world = world
        factor = q["thickness_w"] / min_col if q["thickness_w"] > 0 else 0.0
        glass = {"base": list(q["tint"]), "alpha": q["alpha"], "blend": q["blend"], "roughness": q["roughness"], "ior": q["ior"],
                 "transmission": q["transmission"], "thickness_factor": factor, "att_color": list(q["att_color"]),
                 "att_distance": q["att_distance"], "metallic": 0.0, "dispersion": q["dispersion"]}
        backdrop = world_matrix((0, 1, BACKDROP_Z), rot_x(math.pi / 2), (40.0, 1.0, 40.0))
        instances = [{"world": backdrop, "glass": None}, {"world": world, "glass": glass}]
        prims = [{"kind": "quad", "instance": 0, "world": backdrop},
                 {"kind": "quad" if q["shape"] == "pane" else "box", "instance": 1, "world": world}]
        if q["column"] is not None:
            x0, x1 = q["column"]
            pitch = 2 * OCCLUDER_Z * self.camera.tan_half / RIG_H
            occluder = world_matrix((((x0 + x1) / 2 - RIG_W / 2) * pitch, 1, OCCLUDER_Z), rot_x(math.pi / 2), ((x1 - x0) * pitch, 1.0, 10.0))
            instances.append({"world": occluder, "glass": None})
            prims.append({"kind": "quad", "instance": 2, "world": occluder})
        self.scene = Scene(self.camera, q["env"], instances)
        self.caster = AnalyticCaster(prims)

    def opaque(self):
        key = self.p["column"]
        if key not in _OPAQUE:
            origin, dirs = self.camera.pixel_rays()
            s = (BACKDROP_Z - origin[2]) / dirs[:, 2]
            q = origin[None, :] + dirs * s[:, None]
            f = backdrop_radiance(q[:, 0], q[:, 1])
            if key is not None:
                px = np.arange(RIG_W * RIG_H) % RIG_W
                f = np.where((px >= key[0]) & (px < key[1]), OCCLUDER_RADIANCE, f)
            image = np.repeat(f.reshape(RIG_H, RIG_W, 1), 3, axis=2).astype(np.float32)
            _OPAQUE[key] = (image, build_pyramid(image))
        return _OPAQUE[key]


class Context:
    def __init__(self, control=None):
        self.global_controls = frozenset([control]) if control else frozenset()
        self.analyses, self.renders = {}, {}

    def analysis(self, rig):
        if rig.key not in self.analyses:
            if len(self.analyses) > 5:
                self.analyses.clear()
            self.analyses[rig.key] = analyse(rig.scene, rig.caster)
        return self.analyses[rig.key]

    def render(self, rig, controls=(), ms=True):
        controls = frozenset(controls) | self.global_controls
        key = (rig.key, controls, ms)
        if key not in self.renders:
            if len(self.renders) > 40:
                self.renders.clear()
            image, levels = rig.opaque()
            self.renders[key] = shade(self.analysis(rig), rig.scene, levels, image, ms, controls, dispersion=rig.p["dispersion"] != 0.0)
        return self.renders[key]


def relative(a, b):
    return np.abs(a - b) / np.maximum(np.abs(b), ABS_FLOOR)


def oracle(rig, ms=True):
    """Closed form of the slab (planes in world coordinates, no matrix inverse, no model code besides the weights T of step 8):
    (mask (n,), expected (n, 3) on the mask, exclusion (n,), info)."""
    q = rig.p
    cam = rig.camera
    origin, dirs = cam.pixel_rays()
    yaw = math.radians(q["yaw"])
    normal = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    axis = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    centre = np.asarray(q["center"], dtype=np.float64)
    den = dirs @ normal
    with np.errstate(all="ignore"):
        t = ((centre - origin) @ normal) / den
    px = np.arange(RIG_W * RIG_H) % RIG_W
    point = origin[None, :] + t[:, None] * dirs
    rel = point - centre
    inside = (den < 0) & (t > 0) & (np.abs(rel @ axis) <= 1.0) & (np.abs(rel[:, 1]) <= 1.0)
    column = q["column"]
    occluded = np.zeros(len(px), dtype=bool) if column is None else (px >= column[0]) & (px < column[1])
    mask = inside & ~occluded
    sel = np.flatnonzero(mask)
    d_in, p_in, cos_i = dirs[sel], point[sel], -(dirs[sel] @ normal)
    eta = 1.0 / max(q["ior"], 1.0)
    k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    d = eta * d_in + (eta * cos_i - np.sqrt(k))[:, None] * normal[None, :]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    thin = q["thickness_w"] == 0.0
    exit_point = p_in if thin else p_in + d * q["thickness_w"]
    own_point = p_in

    def backdrop_at(p):
        s = (BACKDROP_Z - origin[2]) / (p[:, 2] - origin[2])
        hit = origin[None, :] + (p - origin[None, :]) * s[:, None]
        return backdrop_radiance(hit[:, 0], hit[:, 1])

    rel_e = exit_point - origin
    zc = origin[2] - exit_point[:, 2]
    u = 0.5 * (1 + rel_e[:, 0] / (zc * (RIG_W / RIG_H) * cam.tan_half))
    v = 0.5 * (1 - rel_e[:, 1] / (zc * cam.tan_half))
    f_exit, f_own = backdrop_at(exit_point), backdrop_at(own_point)
    n_dot_v = cos_i
    n = len(sel)
    col = lambda value: np.full(n, value)   # noqa: E731
    weights = transmitted_weight(np.tile(np.asarray(q["tint"], dtype=np.float64), (n, 1)), col(q["roughness"]), col(q["ior"]), col(q["transmission"]),
                                 col(0.0), col(q["thickness_w"]), np.tile(np.asarray(q["att_color"], dtype=np.float64), (n, 1)),
                                 col(q["att_distance"]), n_dot_v, ms)
    exclusion = np.zeros(len(px), dtype=bool)
    unref = np.zeros(n, dtype=bool)
    m = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    weight = np.clip(m / EDGE_BAND, 0.0, 1.0)
    value = f_exit * weight
    if thin:
        value = f_own
    elif column is not None:
        texel = u * RIG_W
        unref = (texel >= column[0]) & (texel < column[1]) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        value = np.where(unref, f_own, value)
        near_edge = ~unref & (((texel > column[0] - 0.5) & (texel < column[0])) | ((texel >= column[1]) & (texel < column[1] + 0.5)))
        near_edge |= np.abs(texel - column[0]) < 1e-6
        near_edge |= np.abs(texel - column[1]) < 1e-6
        exclusion[sel[near_edge]] = True
    expected = weights * value[:, None]
    if q["dispersion"] > 0.0 and not thin:
        # ticket 29: channel c's own exit point with its own ior (eta, d, exit point, f_exit per channel), the weights T of the green ior and
        # the green edge weight; always per channel (the oracle takes no controls).
        for channel in (0, 2):
            eta_c = 1.0 / max(float(channel_ior(q["ior"], q["dispersion"], channel)), 1.0)
            k_c = 1.0 - eta_c * eta_c * (1.0 - cos_i * cos_i)
            d_c = eta_c * d_in + (eta_c * cos_i - np.sqrt(k_c))[:, None] * normal[None, :]
            d_c /= np.linalg.norm(d_c, axis=1, keepdims=True)
            expected[:, channel] = weights[:, channel] * backdrop_at(p_in + d_c * q["thickness_w"]) * weight
    return mask, expected, exclusion, {"sel": sel, "unref": unref, "weight": weight, "weights": weights, "f_exit": f_exit, "f_own": f_own,
                                       "n_dot_v": n_dot_v, "exit": exit_point, "point": p_in, "dirs": d_in, "d": d, "normal": normal,
                                       "origin": origin, "cos_i": cos_i}


def compare_to_oracle(ctx, rig, ms=True, controls=()):
    shaded = ctx.render(rig, controls, ms)
    an = ctx.analysis(rig)
    mask, expected, exclusion, info = oracle(rig, ms)
    mismatch = int(np.count_nonzero(mask != an.mask))
    image = shaded.image.reshape(-1, 3)
    sel = info["sel"]
    keep = ~exclusion[sel] & an.mask[sel]
    err = relative(image[sel][keep], expected[keep])
    return {"mismatch": mismatch, "mask": int(mask.sum()), "max": float(err.max()) if err.size else math.inf, "compared": int(keep.sum()),
            "info": info, "shaded": shaded, "an": an}


class Check:
    def __init__(self, number, ok, text):
        self.number, self.ok, self.text = number, ok, text

    def line(self):
        return f"S{self.number} {'PASS' if self.ok else 'FAIL'} {self.text}"


def s1(ctx):
    notes = []
    constant = np.full((36, 64, 3), 0.37, dtype=np.float32)
    levels = build_pyramid(constant)
    kept = source_level(np.full((1, 1, 1), 0.37, dtype=np.float32))[0, 0, 0]  # level 0 truncates (source_level); the chain keeps it
    ok = len(levels) == 7 and all(np.all(lv == kept) for lv in levels) and kept == np.float16(0.3698)
    notes.append("constant")
    impulse = np.zeros((36, 64, 3), dtype=np.float32)
    impulse[6, 10] = 1.0
    l1 = build_pyramid(impulse)[1].astype(np.float64)
    expect = {(3, 5): 9 / 64, (3, 4): 3 / 64, (2, 5): 3 / 64, (2, 4): 1 / 64}
    ok &= all(float(l1[y, x, 0]) == value for (y, x), value in expect.items())
    l1[3, 5] = l1[3, 4] = l1[2, 5] = l1[2, 4] = 0
    ok &= float(np.abs(l1).max()) == 0.0
    notes.append("impulse {9,3,3,1}/64")
    yy, xx = np.mgrid[0:36, 0:64]
    image = (0.5 + 0.3 * np.sin(xx / 5.0) * np.cos(yy / 3.0))[..., None].repeat(3, axis=2).astype(np.float32)
    chain = build_pyramid(image)
    means = []
    for k in range(1, len(chain)):
        if chain[k - 1].shape[0] % 2 == 0 and chain[k - 1].shape[1] % 2 == 0:
            means.append(abs(float(chain[k].astype(np.float64).mean()) - float(chain[k - 1].astype(np.float64).mean())))
    ok &= bool(means) and max(means) < 1e-3
    notes.append(f"mean kept ({len(means)} even levels, max drift {max(means):.1e})")
    twin = compare_chain(chain)
    ok &= all(r[1] == 0.0 and r[2] == 0 for r in twin)
    boxed = [chain[0]]
    for k in range(1, len(chain)):
        prev = boxed[-1].astype(np.float32)
        lw, lh = chain[k].shape[1], chain[k].shape[0]
        ys, xs = np.arange(lh) * 2, np.arange(lw) * 2
        sh, sw = prev.shape[:2]
        acc = sum(prev[np.clip(ys + a, 0, sh - 1)][:, np.clip(xs + b, 0, sw - 1)] for a in (0, 1) for b in (0, 1)) * np.float32(0.25)
        boxed.append(acc.astype(np.float16))
    rows = compare_chain(boxed)
    ok &= rows[1][2] > 0
    notes.append(f"compare twin 0, box control {rows[1][2]} texels above {threshold_label(pyr1_gate()['relative'])} on level 1")
    return Check(1, bool(ok), "; ".join(notes))


def s2(ctx):
    levels = pyramid_level_count(1280, 720)
    values = [(0.04, 1.5, 0.0), (0.2, 1.5, 1.7203), (0.5, 1.5, 4.9459), (0.5, 1.33, 3.2643), (1.0, 1.5, 10.0)]
    got = [float(lod_for(r, i, 1280, levels)) for r, i, _ in values]
    ok = all(abs(g - e) < 5e-5 for g, (_, _, e) in zip(got, values))
    return Check(2, ok, "lod " + " ".join(f"{g:.4f}" for g in got))


def s3_cases():
    cases = [dict(yaw=yaw, thickness_w=th, ior=ior) for yaw in (0.0, 30.0) for th in (0.0, 0.1, 0.3) for ior in (1.33, 1.5)]
    cases.append(dict(yaw=30.0, thickness_w=0.1, ior=1.5, tint=(0.9, 0.6, 0.3)))
    cases.append(dict(yaw=0.0, thickness_w=0.3, ior=1.33, att_color=(0.5, 0.7, 0.9), att_distance=0.4))
    cases.append(dict(yaw=30.0, thickness_w=0.3, ior=1.5, dispersion=20.0))  # F16 ticket 29: the dispersive slabs
    cases.append(dict(yaw=0.0, thickness_w=0.1, ior=1.33, dispersion=20.0))
    cases.append(dict(yaw=30.0, thickness_w=0.3, ior=1.5, dispersion=1.0))
    return cases


def s3(ctx):
    worst, count, notes = 0.0, 0, []
    ok = True
    worst_dispersive = 0.0  # F16 ticket 29
    for case in s3_cases():
        rig = Rig(**case)
        r = compare_to_oracle(ctx, rig)
        worst = max(worst, r["max"])
        if case.get("dispersion", 0.0) > 0.0:
            worst_dispersive = max(worst_dispersive, r["max"])
        count += 1
        ok &= r["max"] <= TOLERANCE and r["mismatch"] <= max(2, r["mask"] * 1e-5) and r["compared"] > 10000
    rig = Rig(yaw=30.0, thickness_w=0.3, ior=1.5)
    r = compare_to_oracle(ctx, rig)
    info = r["info"]
    # the exact two-refraction slab solution (path h / cos(theta_t), exit direction -V): published, never asserted
    cos_t = np.sqrt(1.0 - (1.0 - info["cos_i"] ** 2) / 1.5 ** 2)
    exact_exit = info["point"] + info["d"] * (0.3 / cos_t)[:, None]
    ray = info["dirs"]
    s = (BACKDROP_Z - exact_exit[:, 2]) / ray[:, 2]
    hit = exact_exit + ray * s[:, None]
    f_exact = backdrop_radiance(hit[:, 0], hit[:, 1])
    gap = np.abs(f_exact - info["f_exit"]) / info["f_exit"]
    notes.append(f"{count} slabs, worst relative error {worst:.2e} (limit {TOLERANCE:.0e}); declared vs exact two-refraction slab "
                 f"(30 deg, 0.3 m, ior 1.5): mean {gap.mean():.2e} max {gap.max():.2e} (published, not asserted)")
    control = compare_to_oracle(ctx, Rig(yaw=30.0, thickness_w=0.3, ior=1.5, dispersion=20.0), controls=("single-ior",))["max"]
    ok &= control > TOLERANCE
    notes[-1] += f"; dispersive slabs 3, worst {worst_dispersive:.2e} per channel (single-ior control {control:.2e})"
    return Check(3, bool(ok), "; ".join(notes))


def s4(ctx):
    ok = True
    worst = 0.0
    for c in (0.25, 0.6, 1.0):
        for d in (0.5, 1.0, math.inf):
            for x in (0.0, 0.3):
                got = float(beer_lambert(np.float32([[c]]), np.float32([d]), np.float32([x]))[0, 0])
                expect = 1.0 if (d == math.inf or x == 0.0 or c == 1.0) else c ** (x / d)
                err = abs(got - expect) / expect
                worst = max(worst, err)
                ok &= err <= 5e-7
    literal = [(0.5, 2.0, 2.0, 0.5), (0.5, 2.0, 4.0, 0.25), (0.5, 2.0, 1.0, math.sqrt(0.5)), (1.0, 0.3, 10.0, 1.0),
               (0.5, math.inf, 10.0, 1.0), (0.5, 0.0, 10.0, 1.0), (0.5, 2.0, 0.0, 1.0)]
    for c, d, x, e in literal:
        got = float(beer_lambert(np.float32([[c]]), np.float32([d]), np.float32([x]))[0, 0])
        ok &= abs(got - e) <= 5e-7 * e
    product = (float(beer_lambert(np.float32([[0.4]]), np.float32([0.8]), np.float32([0.3]))[0, 0]) *
               float(beer_lambert(np.float32([[0.4]]), np.float32([0.8]), np.float32([0.5]))[0, 0]))
    whole = float(beer_lambert(np.float32([[0.4]]), np.float32([0.8]), np.float32([0.8]))[0, 0])
    ok &= abs(product - whole) <= 1e-6 * whole
    floor = float(beer_lambert(np.float32([[0.0]]), np.float32([1.0]), np.float32([1.0]))[0, 0])
    ok &= abs(floor - 1e-6) <= 1e-9
    return Check(4, bool(ok), f"c^(x/d) over 18 inputs and the doctest literals, worst float32 relative gap {worst:.1e}")


def s5(ctx):
    m = np.array([-0.01, 0.0, 0.025, 0.05, 0.2])
    w = edge_weight(m, np.ones(5))
    behind = edge_weight(np.array([0.5]), np.array([-1.0]))
    ok = list(w) == [0.0, 0.0, 0.5, 1.0, 1.0] and float(behind[0]) == 0.0
    return Check(5, ok, f"w = {list(map(float, w))}, behind the camera {float(behind[0])}")


S6_CENTRE = dict(yaw=30.0, thickness_w=0.3, ior=1.5, column=(620, 660))
S6_EDGE = dict(yaw=60.0, thickness_w=0.6, ior=1.5, column=(0, 38), center=(-3.3, 1.0, 0.0))


def s6(ctx):
    notes, ok = [], True
    for name, case in (("column", S6_CENTRE), ("left edge", S6_EDGE)):
        rig = Rig(**case)
        r = compare_to_oracle(ctx, rig)
        unref = int(r["info"]["unref"].sum())
        weight_cases = int(np.count_nonzero(r["info"]["unref"] & (r["info"]["weight"] < 0.999)))
        image, _ = rig.opaque()
        column = case["column"]
        px = np.arange(RIG_W * RIG_H) % RIG_W
        occluded_ok = bool(np.all(r["shaded"].image.reshape(-1, 3)[(px >= column[0]) & (px < column[1])] == 3.0))
        good = r["max"] <= TOLERANCE and r["mismatch"] <= max(2, r["mask"] * 1e-5) and unref >= 20 and occluded_ok
        if name == "left edge":
            good &= weight_cases >= 5
        ok &= good
        notes.append(f"{name}: {unref} unrefracted pixels ({weight_cases} that the edge fade would blend), worst {r['max']:.2e}")
    return Check(6, bool(ok), "; ".join(notes))


S7_SCENES = {
    "lod-zero": dict(roughness=0.5, thickness_w=0.1, yaw=30.0),
    "no-offset": dict(thickness_w=0.3, yaw=30.0),
    "no-foreground-test": S6_CENTRE,
    "edge-clamp": S6_EDGE,
    "tint-removed": dict(tint=(0.9, 0.6, 0.3), yaw=30.0),
    "attenuation-distance-doubled": dict(att_color=(0.5, 0.7, 0.9), att_distance=0.4, thickness_w=0.3),
    "thickness-from-hint": dict(thickness_w=0.3, yaw=30.0),
    "coverage-ignored": dict(thickness_w=0.0, blend=True, alpha=0.5),
    "background-env": dict(env=0.5, yaw=30.0, thickness_w=0.1),
    "single-ior": dict(yaw=30.0, thickness_w=0.3, ior=1.5, dispersion=20.0),  # F16 ticket 29
}


def s7(ctx):
    if ctx.global_controls:
        return None
    notes, ok = [], True
    for control in CONTROLS:
        rig = Rig(**S7_SCENES[control])
        base = ctx.render(rig).image
        changed = ctx.render(rig, (control,)).image
        delta = float(relative(changed, base).max())
        ok &= delta > TOLERANCE
        notes.append(f"{control} {delta:.1e}")
    return Check(7, bool(ok), "every control moves its scene by more than 1e-3: " + ", ".join(notes))


def s8(ctx):
    volume = Rig(shape="box", thickness_w=0.3, yaw=0.0)
    thin = Rig(shape="box", thickness_w=0.0, yaw=0.0)
    origin, dirs = volume.camera.pixel_rays()
    with np.errstate(all="ignore"):
        t = (0.15 - origin[2]) / dirs[:, 2]
    p = origin[None, :] + t[:, None] * dirs
    front = (t > 0) & (np.abs(p[:, 0]) <= 1.0) & (np.abs(p[:, 1] - 1.0) <= 1.0)
    av, at = ctx.analysis(volume), ctx.analysis(thin)
    in_mask = int(np.count_nonzero(av.mask & front))
    ok = in_mask == int(front.sum()) and int(av.mask.sum()) == int(front.sum()) and int(av.dropped.sum()) == 0 and not surface_limit_exceeded(av)
    ok &= int(at.mask.sum()) == 0 and int(at.dropped.sum()) == int(front.sum()) and surface_limit_exceeded(at)
    return Check(8, bool(ok), f"closed volume box: {in_mask} of {int(front.sum())} front-face pixels in the mask ({100.0 * in_mask / max(int(front.sum()), 1):.0f} %), "
                              f"none dropped; thin-walled box: {int(at.dropped.sum())} pixels dropped as a second counted surface and refused")


def s9(ctx):
    notes, ok = [], True
    for ms in (True, False):
        rig = Rig(yaw=20.0, thickness_w=0.3, ior=1.5, roughness=0.3, tint=(0.9, 0.7, 0.5), att_color=(0.6, 0.8, 0.9), att_distance=0.5,
                  env=0.5, transmission=0.8)
        shaded = ctx.render(rig, ("background-env",), ms)
        an = ctx.analysis(rig)
        _, _, _, info = oracle(rig, ms)
        pick = np.arange(0, len(info["sel"]), 23)
        n = len(pick)
        q = rig.p
        expected = tr.declared_pixel(np.tile(np.asarray(q["tint"]), (n, 1)), np.full(n, q["roughness"]), np.full(n, q["ior"]),
                                     np.full(n, q["transmission"]), np.full(n, q["thickness_w"]),
                                     np.tile(np.asarray(q["att_color"]), (n, 1)), np.full(n, q["att_distance"]), info["n_dot_v"][pick], q["env"], ms=ms)
        got = shaded.image.reshape(-1, 3)[info["sel"][pick]]
        diff = float(np.abs(got - expected).max())
        ok &= diff <= 1e-12 and bool(an.mask[info["sel"][pick]].all())
        notes.append(f"ms {'on' if ms else 'off'}: {n} pixels, max difference {diff:.1e}")
    return Check(9, bool(ok), "image equals declared_pixel (" + "; ".join(notes) + ")")


def s10(ctx):
    case = dict(yaw=30.0, thickness_w=0.1, ior=1.5)
    plain, mirrored = Rig(**case), Rig(**case, mirrored=True)
    a, b = ctx.render(plain).image, ctx.render(mirrored).image
    diff = float(np.abs(a - b).max())
    same_mask = bool(np.array_equal(ctx.analysis(plain).mask, ctx.analysis(mirrored).mask))
    return Check(10, diff <= 1e-12 and same_mask, f"negative-scale instance gives the S3 image, max difference {diff:.1e}, same mask {same_mask}")


def s11(ctx):
    base = dict(thickness_w=0.0, yaw=30.0)
    opaque, _ = Rig(**base).opaque()
    opaque = opaque.astype(np.float64)
    s3_image = Rig(**base, blend=False)
    reference = ctx.render(s3_image).image
    mask = ctx.analysis(s3_image).mask.reshape(RIG_H, RIG_W)
    notes, ok = [], True
    for alpha in (1.0, 0.5, 0.0):
        image = ctx.render(Rig(**base, blend=True, alpha=alpha)).image
        expected = (1.0 - alpha) * opaque + alpha * reference
        if alpha == 0.0:
            expected = opaque
        diff = float(np.abs(image - expected).max())
        ok &= diff <= 1e-12
        notes.append(f"alpha {alpha:g} {diff:.1e}")
    plain = ctx.render(Rig(**base, blend=False, alpha=0.5)).image
    ok &= float(np.abs(plain - reference).max()) <= 1e-12
    differs = np.abs(reference - opaque).max(axis=2) > 1e-9
    ctrl = ctx.render(Rig(**base, blend=True, alpha=0.5), ("coverage-ignored",)).image
    wrong = np.abs(ctrl - (0.5 * opaque + 0.5 * reference)).max(axis=2) > 1e-9
    ok &= bool(np.all(wrong[mask & differs])) and bool(np.array_equal(ctrl[mask], reference[mask]))
    notes.append(f"control differs on {int(np.count_nonzero(wrong & mask))} of {int(np.count_nonzero(mask & differs))} pixels")
    return Check(11, bool(ok), "coverage " + ", ".join(notes))


TESTS = [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11]


def command_selftest(args):
    only = {int(x.lstrip("sS")) for x in args.only.split(",")} if args.only else None
    ctx = Context(args.control)
    started = time.time()
    failed = []
    results = {}
    for number, fn in enumerate(TESTS, 1):
        if only is not None and number not in only:
            continue
        try:
            check = fn(ctx)
        except Exception as exc:   # a crashing self-test is a failing self-test, reported with its cause
            check = Check(number, False, f"exception {type(exc).__name__}: {exc}")
        if check is None:   # S7 in control mode: decided below
            continue
        results[number] = check
        print(check.line(), flush=True)
        if not check.ok:
            failed.append(number)
    if args.control and (only is None or 7 in only):
        detected = bool(failed)
        check = Check(7, detected, f"control {args.control} applied to every render: " +
                      ("caught by " + ",".join(f"S{n}" for n in failed) if detected else "not caught by any scenario line"))
        print(check.line(), flush=True)
        if not detected:
            failed.append(7)
    print(f"selftest time {time.time() - started:.0f} s")
    if failed:
        print("selftest: FAIL " + " ".join(f"S{n}" for n in failed))
        return 1
    print("selftest: PASS")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pyramid")
    p.add_argument("source", nargs="?")
    p.add_argument("--out")
    p.add_argument("--compare")
    r = sub.add_parser("render")
    r.add_argument("snapshot")
    r.add_argument("--specular-ms", choices=("on", "off"), required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--opaque")
    r.add_argument("--depth")
    r.add_argument("--control", nargs="*", choices=CONTROLS)
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--dispersion", action="store_true")  # F16 ticket 29
    q = sub.add_parser("liquid")
    q.add_argument("snapshot")
    q.add_argument("--specular-ms", choices=("on", "off"), required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--control", nargs="*", choices=LIQUID_CONTROLS)
    q.add_argument("--dispersion", action="store_true")  # F16 ticket 29
    s = sub.add_parser("selftest")
    s.add_argument("--control", choices=CONTROLS)
    s.add_argument("--only")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return EXIT_USAGE if exit_.code else 0
    try:
        return {"pyramid": command_pyramid, "render": command_render, "liquid": command_liquid, "selftest": command_selftest}[args.command](args)
    except Refusal as refusal:
        print(f"refused ({refusal.code}): {refusal}", file=sys.stderr)
        return refusal.code


if __name__ == "__main__":
    sys.exit(main())
