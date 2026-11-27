#!/usr/bin/env python3
"""F16 ticket 33a: the independent particle image reference (decision 12 rows PAR-4 and PAR-4b, ticket 33a).

Written from the ticket's appearance contract, the resolutions of brief 33a and ticket 32's slice rule, never from the C++ / MSL header
of the contract: coverage is evaluated on the screen-space disc from the projected centre and radius (pixel centres, float64), not from
interpolated quad corners.  It reads the engine's dump (`pool-<frame>.bin/.json`, `order-<frame>.bin`), the snapshot camera written by
`--export-reference` and PFM images; numpy only.

Contract (float64 from the float32 words of the dump):
  f = age / lifetime while age < lifetime, else 1;  (colour, opacity) = mix(colorStart, colorEnd, f), mix(a, b, f) = a + (b - a) f;
  R = size * mix(1, sizeEnd / sizeStart, f) (size when sizeStart <= 0);  a pixel centre at (u, v) = ((i + 0.5 - cx) / R, (j + 0.5 - cy) / R)
  is covered when u u + v v < 1 with coverage w = (1 - u u - v v)^2;  a = opacity w;  alpha: image = colour a + (1 - a) image;
  additive (EMITTER_FLAG_ADDITIVE): image = colour a + image;  particles are composited back to front by view depth, ties by their
  position in the order file (ticket 33b: the engine's blending rows sort by depth whatever the submission order, so with
  --particle-sort off the order file's identity is no composite order), over the engine's `--particles off` capture; the PAR-4b count
  is the alive particles whose centre view depth is at or beyond the near plane.
The slice rule of ticket 32 is recomputed from the dump (float32 depth, key = its bits, shift, slice) for the depth-tie band.

Usage:
  f16_particles_reference.py render DUMP --frame F --snapshot SNAP --background PFM --out DIR [--control pool-order] [--engine PFM]
  f16_particles_reference.py count DUMP --frame F [--snapshot SNAP] [--report-slices]
  f16_particles_reference.py selftest
Exit codes: 0 ok, 1 a self-test failed, 2 usage or refusal (`f16_particles_reference: refused: <Type>: <message>` on stderr).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import re
import struct
import sys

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

# word indices of GPUEmitter (52 words) and GPUParticleParams (64 words)
E_SIZE_START, E_SIZE_END = 28, 29
E_COLOR_START, E_COLOR_END = 32, 36
E_EMISSIVE, E_SOFT, E_GENERATION, E_FLAGS = 40, 43, 45, 46
P_VIEW_ROW, P_NEAR, P_FLAGS, P_SLICES = 16, 27, 39, 42

PARTICLE_DTYPE = np.dtype([("position", "<f4", 3), ("age", "<f4"), ("velocity", "<f4", 3), ("lifetime", "<f4"), ("birth", "<u4"),
                           ("emitter", "<u4"), ("size", "<f4"), ("flags", "<u4")])
LUMA = (0.2126, 0.7152, 0.0722)
THRESHOLDS_PATH = pathlib.Path(__file__).resolve().parent / "f16_thresholds.json"
SUM_BOUND = 1e-3
SUM_BOUND_DERIVED = 1e-5
EXACT = 1e-12
JITTER_TOLERANCE = 1e-9
CAMERA_KEYS = ("position", "direction", "up", "fov_y_radians", "near", "width", "height")


class ReferenceRefused(ValueError):
    """The input is outside the model (exit 2)."""


# --- readers ------------------------------------------------------------------------------------------------------------------
def read_pfm(path):
    """float32 (H, W, 3), top row first (the file stores the bottom row first); little-endian scale -1.0 only."""
    raw = pathlib.Path(path).read_bytes()
    match = re.match(rb"(P[Ff])\s+(\d+)\s+(\d+)\s+(\S+)\s", raw)
    if not match or match.group(1) != b"PF":
        raise ReferenceRefused(f"{path}: not a colour PFM")
    try:
        scale = float(match.group(4))
    except ValueError:
        scale = 0.0
    if scale != -1.0:
        raise ReferenceRefused(f"{path}: PFM scale {match.group(4).decode()!r}, only little-endian -1.0 is read")
    width, height = int(match.group(2)), int(match.group(3))
    data = raw[match.end():]
    if len(data) != width * height * 12:
        raise ReferenceRefused(f"{path}: PFM payload is {len(data)} bytes, expected {width * height * 12}")
    image = np.frombuffer(data, dtype="<f4").reshape(height, width, 3)
    return np.ascontiguousarray(image[::-1]).astype(np.float32)


def write_pfm(path, image):
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ReferenceRefused("a PFM image is (H, W, 3)")
    header = b"PF\n%d %d\n-1.0\n" % (image.shape[1], image.shape[0])
    pathlib.Path(path).write_bytes(header + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes())


def read_camera(snapshot):
    """The camera of `SNAPSHOT/scene.json` as a dict; a jitter is accepted (jitter_pixels default [0, 0])."""
    manifest = pathlib.Path(snapshot) / "scene.json"
    if not manifest.is_file():
        raise ReferenceRefused(f"{snapshot}: no scene.json")
    data = json.loads(manifest.read_text())
    if data.get("schema") != 1:
        raise ReferenceRefused(f"{manifest}: schema {data.get('schema')!r}, only 1 is read")
    if data.get("linear") is not True:
        raise ReferenceRefused(f"{manifest}: the snapshot is not linear")
    camera = data.get("camera") or {}
    if camera.get("projection") != "perspective_reverse_z_infinite":
        raise ReferenceRefused(f"{manifest}: projection {camera.get('projection')!r} is not perspective_reverse_z_infinite")
    for key in CAMERA_KEYS:
        if key not in camera:
            raise ReferenceRefused(f"{manifest}: the camera has no {key!r}")
    out = {key: camera[key] for key in CAMERA_KEYS}
    out["jitter_pixels"] = [float(v) for v in camera.get("jitter_pixels", [0.0, 0.0])]
    return out


def _check_order(order, alive, where):
    if order.size != alive:
        raise ReferenceRefused(f"{where}: {order.size} entries, expected {alive}")
    if not np.array_equal(np.sort(order.astype(np.int64)), np.arange(alive)):
        raise ReferenceRefused(f"{where}: not a permutation of [0, {alive})")


def read_dump(directory, frame):
    """The engine dump of `frame`: {"frame", "step", "alive", "capacity", "pool", "emitters", "params", "order"}."""
    folder = pathlib.Path(directory)
    json_path, bin_path = folder / f"pool-{frame}.json", folder / f"pool-{frame}.bin"
    if not json_path.is_file() or not bin_path.is_file():
        raise ReferenceRefused(f"{folder}: no pool-{frame}.json / pool-{frame}.bin")
    info = json.loads(json_path.read_text())
    for key in ("frame", "emitter_words", "params_words"):
        if key not in info:
            raise ReferenceRefused(f"{json_path}: not an engine dump: particle_resim_cli writes no emitter table or params (no {key!r})")
    if info["frame"] != frame:
        raise ReferenceRefused(f"{json_path}: frame {info['frame']}, expected {frame}")
    alive = int(info["alive"])
    raw = bin_path.read_bytes()
    if len(raw) != PARTICLE_BYTES * alive:
        raise ReferenceRefused(f"{bin_path}: {len(raw)} bytes, expected {PARTICLE_BYTES * alive}")
    pool = np.frombuffer(raw, dtype=PARTICLE_DTYPE).copy()
    emitters = []
    for words in info["emitter_words"]:
        if len(words) != EMITTER_WORDS:
            raise ReferenceRefused(f"{json_path}: an emitter has {len(words)} words, expected {EMITTER_WORDS}")
        emitters.append(np.asarray(words, dtype=np.uint64).astype(np.uint32))
    if len(info["params_words"]) != PARAMS_WORDS:
        raise ReferenceRefused(f"{json_path}: params has {len(info['params_words'])} words, expected {PARAMS_WORDS}")
    params = np.asarray(info["params_words"], dtype=np.uint64).astype(np.uint32)
    order = None
    order_path = folder / f"order-{frame}.bin"
    if order_path.is_file():
        raw_order = order_path.read_bytes()
        if len(raw_order) % 4 != 0:  # ticket 33b: a truncated file is a refusal, never a ValueError of np.frombuffer
            raise ReferenceRefused(f"{order_path}: {len(raw_order)} bytes, not a whole number of u32 entries")
        order = np.frombuffer(raw_order, dtype="<u4").copy()
        _check_order(order, alive, str(order_path))
    return {"frame": frame, "step": int(info.get("step", 0)), "alive": alive, "capacity": int(info.get("capacity", 0)), "pool": pool,
            "emitters": emitters, "params": params, "order": order}


def make_dump(particles, emitters, params, order=None, frame=0, step=1, capacity=4096):
    """The dump dictionary from Python values (the self-test and the tests use it)."""
    table = []
    generations = []
    for spec in emitters:
        words = np.zeros(EMITTER_WORDS, dtype=np.uint32)
        floats = words.view(np.float32)
        floats[E_COLOR_START:E_COLOR_START + 4] = spec["color_start"]
        floats[E_COLOR_END:E_COLOR_END + 4] = spec["color_end"]
        floats[E_SIZE_START] = spec["size_start"]
        floats[E_SIZE_END] = spec["size_end"]
        floats[E_EMISSIVE] = spec.get("emissive", 0.0)
        floats[E_SOFT] = spec.get("soft", 0.0)
        generation = int(spec.get("generation", 1))
        words[E_GENERATION] = generation
        words[E_FLAGS] = int(spec["flags"]) | EMITTER_FLAG_VALID
        table.append(words)
        generations.append(generation)
    pool = np.zeros(len(particles), dtype=PARTICLE_DTYPE)
    for i, p in enumerate(particles):
        pool["position"][i] = p["position"]
        pool["velocity"][i] = p.get("velocity", (0.0, 0.0, 0.0))
        pool["age"][i] = p["age"]
        pool["lifetime"][i] = p["lifetime"]
        pool["size"][i] = p["size"]
        pool["birth"][i] = p.get("birth", i)
        pool["emitter"][i] = int(p["slot"]) | ((generations[p["slot"]] & 0xFFFF) << 16)
    words = np.zeros(PARAMS_WORDS, dtype=np.uint32)
    floats = words.view(np.float32)
    floats[P_VIEW_ROW:P_VIEW_ROW + 4] = params["view_row"]
    floats[P_NEAR] = params["near"]
    words[P_FLAGS] = PARTICLE_PARAM_SORT if params.get("sort") else 0
    words[P_SLICES] = int(params.get("slices", PARTICLE_SORT_SLICES))
    return {"frame": frame, "step": step, "alive": len(pool), "capacity": capacity, "pool": pool, "emitters": table, "params": words,
            "order": None if order is None else np.asarray(order, dtype=np.uint32)}


# --- contract -----------------------------------------------------------------------------------------------------------------
def life_fraction(age, lifetime):
    age, life = np.asarray(age, dtype=np.float64), np.asarray(lifetime, dtype=np.float64)
    out = np.where(age < life, age / np.where(life > 0.0, life, 1.0), 1.0)
    return float(out) if out.ndim == 0 else out


def mix(a, b, f):
    return a + (b - a) * f


def radius(size, size_start, size_end, f):
    size, ss, se = (np.asarray(v, dtype=np.float64) for v in (size, size_start, size_end))
    ratio = np.where(ss > 0.0, se / np.where(ss > 0.0, ss, 1.0), 1.0)
    out = size * mix(1.0, ratio, f)
    return float(out) if out.ndim == 0 else out


def coverage(u, v):
    r2 = np.asarray(u, dtype=np.float64) ** 2 + np.asarray(v, dtype=np.float64) ** 2
    k = 1.0 - r2
    return np.where(r2 < 1.0, k * k, 0.0)


def row(tint, w, flags):
    """(r, g, b, t) of a covered fragment: premultiplied colour and transmittance."""
    a = tint[3] * w
    return (tint[0] * a, tint[1] * a, tint[2] * a, 1.0 if flags & EMITTER_FLAG_ADDITIVE else 1.0 - a)


def _emitter_table(dump):
    if not dump["emitters"]:
        return np.zeros((0, EMITTER_WORDS), dtype=np.uint32)
    return np.stack(dump["emitters"])


def look(dump):
    """{"f", "radius", "tint" (n, 4), "additive"} per particle, pool order; refuses what the unlit contract does not cover."""
    pool = dump["pool"]
    table = _emitter_table(dump)
    floats = table.view(np.float32).astype(np.float64)
    slots = (pool["emitter"] & 0xFFFF).astype(np.int64)
    generations = (pool["emitter"] >> 16).astype(np.int64)
    if len(pool) and int(slots.max()) >= len(table):
        raise ReferenceRefused(f"a particle names emitter slot {int(slots.max())} of a table of {len(table)}")
    for slot in np.unique(slots):
        words = table[slot]
        if not words[E_FLAGS] & EMITTER_FLAG_VALID:
            raise ReferenceRefused(f"emitter slot {slot} is not valid (an orphan)")
        if (generations[slots == slot] != int(words[E_GENERATION]) & 0xFFFF).any():
            raise ReferenceRefused(f"a particle of emitter slot {slot} has another generation (an orphan)")
        if words[E_FLAGS] & EMITTER_FLAG_LIT:
            raise ReferenceRefused(f"emitter slot {slot} is lit: the lit term belongs to tickets 35a / 35b")
        if floats[slot, E_EMISSIVE] != 0.0:
            raise ReferenceRefused(f"emitter slot {slot} has emissiveStrength {floats[slot, E_EMISSIVE]}: not covered")
        if floats[slot, E_SOFT] > 0.0:
            raise ReferenceRefused(f"emitter slot {slot} has softDistance {floats[slot, E_SOFT]}: not covered")
    f = life_fraction(pool["age"], pool["lifetime"])
    f = np.asarray(f, dtype=np.float64)
    e = floats[slots] if len(pool) else np.zeros((0, EMITTER_WORDS))
    tint = mix(e[:, E_COLOR_START:E_COLOR_START + 4], e[:, E_COLOR_END:E_COLOR_END + 4], f[:, None])
    rad = np.asarray(radius(pool["size"].astype(np.float64), e[:, E_SIZE_START], e[:, E_SIZE_END], f), dtype=np.float64)
    additive = (table[slots, E_FLAGS] & EMITTER_FLAG_ADDITIVE != 0) if len(pool) else np.zeros(0, dtype=bool)
    return {"f": f, "radius": rad, "tint": tint, "additive": additive}


# --- view and order -----------------------------------------------------------------------------------------------------------
def view_row(dump, camera=None):
    """(row (4) float32, near float32, source): the params words when SORT is set, else the snapshot camera."""
    params = dump["params"]
    if params[P_FLAGS] & PARTICLE_PARAM_SORT:
        floats = params.view(np.float32)
        return floats[P_VIEW_ROW:P_VIEW_ROW + 4].copy(), floats[P_NEAR], "params"
    if camera is not None:
        f = np.asarray(camera["direction"], dtype=np.float64)
        f = f / np.linalg.norm(f)
        position = np.asarray(camera["position"], dtype=np.float64)
        return np.array([f[0], f[1], f[2], -float(f @ position)], dtype=np.float32), np.float32(camera["near"]), "snapshot"
    raise ReferenceRefused("the dump has no sort params and no snapshot camera was given: the view row is unknown")


def slice_shift(key_min, key_max, slices):
    """The smallest s in [0, 31] with (key_max - key_min) >> s < slices; 0 when key_max <= key_min."""
    if key_max <= key_min:
        return 0
    span = int(key_max) - int(key_min)
    for s in range(32):
        if (span >> s) < slices:
            return s
    return 31


def _depth(dump, camera):
    r, near, source = view_row(dump, camera)
    pos = dump["pool"]["position"]
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    d = ((r[0] * x + r[1] * y) + r[2] * z) + r[3]
    return np.asarray(d, dtype=np.float32), np.float32(near), source


def slices(dump, camera=None):
    d, near, source = _depth(dump, camera)
    keys = np.maximum(d, near).astype(np.float32).view(np.uint32)
    count = int(dump["params"][P_SLICES]) if source == "params" and int(dump["params"][P_SLICES]) else PARTICLE_SORT_SLICES
    if len(keys) == 0:
        return {"keys": keys, "key_min": 0xFFFFFFFF, "key_max": 0, "shift": 0, "slice": np.zeros(0, dtype=np.uint64), "source": source}
    key_min, key_max = int(keys.min()), int(keys.max())
    shift = slice_shift(key_min, key_max, count)
    return {"keys": keys, "key_min": key_min, "key_max": key_max, "shift": shift,
            "slice": (keys.astype(np.uint64) - key_min) >> np.uint64(shift), "source": source}


def rule_order(dump, camera=None):
    """The stable sort of [0, alive) by slice, descending: the reference order under the dumped params."""
    s = slices(dump, camera)["slice"].astype(np.int64)
    return np.argsort(-s, kind="stable").astype(np.uint32)


def drawn(dump, camera=None):
    d, near, _ = _depth(dump, camera)
    return d >= near


def count(dump, camera=None):
    mask = drawn(dump, camera)
    info = slices(dump, camera)
    _, counts = np.unique(info["slice"][mask], return_counts=True)
    pairs = int((counts.astype(np.int64) * (counts.astype(np.int64) - 1) // 2).sum())
    alive = int(len(dump["pool"]))
    return {"count": int(mask.sum()), "alive": alive, "culled": alive - int(mask.sum()), "same_slice_pairs": pairs,
            "slices": int(len(counts)), "shift": int(info["shift"]), "key_min": int(info["key_min"]), "key_max": int(info["key_max"]),
            "view_source": info["source"]}


def skip_group_deficit(dump):
    """The drawn particles among the first PARTICLE_GROUP entries of the dumped order (what a skipped group would lose)."""
    if dump["order"] is None:
        raise ReferenceRefused("the dump has no order file")
    first = dump["order"][:min(PARTICLE_GROUP, dump["alive"])].astype(np.int64)
    return int(drawn(dump)[first].sum())


# --- screen -------------------------------------------------------------------------------------------------------------------
def _basis(camera):
    f = np.asarray(camera["direction"], dtype=np.float64)
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.asarray(camera["up"], dtype=np.float64))
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    scale = float(camera["height"]) / (2.0 * math.tan(float(camera["fov_y_radians"]) / 2.0))
    return f, r, u, scale


def screen(dump, camera):
    """Per particle {"cx", "cy", "radius_px", "depth", "drawn"} of the snapshot camera in float64 (pixel units, y down)."""
    f, r, u, scale = _basis(camera)
    jx, jy = (camera.get("jitter_pixels") or [0.0, 0.0])[:2]
    pool = dump["pool"]
    q = pool["position"].astype(np.float64) - np.asarray(camera["position"], dtype=np.float64)
    depth = q @ f
    safe = np.where(depth > 0.0, depth, np.nan)
    rad = look(dump)["radius"]
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = float(camera["width"]) / 2.0 + scale * (q @ r) / safe + float(jx)
        cy = float(camera["height"]) / 2.0 - scale * (q @ u) / safe + float(jy)
        radius_px = scale * rad / safe
    return {"cx": cx, "cy": cy, "radius_px": radius_px, "depth": depth, "drawn": depth >= float(camera["near"])}


# --- render -------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class RenderResult:
    image: np.ndarray
    count: np.ndarray
    covered: np.ndarray
    rim: np.ndarray
    tie: np.ndarray
    roi: np.ndarray
    summary: dict


def render(dump, camera, background, control=None):
    """Composites every drawn particle back to front by view depth (ties by the dump order's position; pool order with the control) over
    `background`; see the module text."""
    if control not in (None, "pool-order"):
        raise ReferenceRefused(f"unknown control {control!r}")
    background = np.asarray(background, dtype=np.float64)
    width, height = int(camera["width"]), int(camera["height"])
    if background.shape != (height, width, 3):
        raise ReferenceRefused(f"the background is {background.shape}, the camera is {(height, width, 3)}")
    alive = len(dump["pool"])
    if control is None:
        if dump["order"] is None:
            raise ReferenceRefused("the dump has no order file (render needs the engine's draw order)")
        order = dump["order"].astype(np.int64)
    else:
        order = np.arange(alive)
    look_ = look(dump)
    scr = screen(dump, camera)
    if control is None:
        # Ticket 33b (orchestrator note of 2026-11-27): back to front by view depth, a stable sort of the dump order (ties keep it).
        order = order[np.argsort(-scr["depth"][order], kind="stable")]
    info = slices(dump, camera)
    image = background.copy()
    counts = np.zeros((height, width), dtype=np.int32)
    covered_mask = np.zeros((height, width), dtype=bool)
    rim_mask = np.zeros((height, width), dtype=bool)
    tie_mask = np.zeros((height, width), dtype=bool)
    per_slice = {}
    for k in order:
        if not scr["drawn"][k]:
            continue
        cx, cy, rad = float(scr["cx"][k]), float(scr["cy"][k]), float(scr["radius_px"][k])
        if not rad > 0.0:
            continue
        x0, x1 = max(0, math.floor(cx - rad - 2.0)), min(width, math.ceil(cx + rad + 2.0))
        y0, y1 = max(0, math.floor(cy - rad - 2.0)), min(height, math.ceil(cy + rad + 2.0))
        if x0 >= x1 or y0 >= y1:
            continue
        ix, iy = np.arange(x0, x1), np.arange(y0, y1)
        u = ((ix + 0.5 - cx) / rad)[None, :]
        v = ((iy + 0.5 - cy) / rad)[:, None]
        r2 = u * u + v * v
        covered = r2 < 1.0
        w = np.where(covered, (1.0 - r2) ** 2, 0.0)
        tint = look_["tint"][k]
        a = tint[3] * w
        t = np.ones_like(a) if look_["additive"][k] else 1.0 - a
        box = (slice(y0, y1), slice(x0, x1))
        image[box] = np.where(covered[..., None], tint[:3][None, None, :] * a[..., None] + t[..., None] * image[box], image[box])
        counts[box] += covered
        covered_mask[box] |= covered
        dxn = np.maximum(np.maximum(ix - cx, cx - (ix + 1)), 0.0)[None, :]
        dyn = np.maximum(np.maximum(iy - cy, cy - (iy + 1)), 0.0)[:, None]
        dxf = np.maximum(np.abs(ix - cx), np.abs(ix + 1 - cx))[None, :]
        dyf = np.maximum(np.abs(iy - cy), np.abs(iy + 1 - cy))[:, None]
        rim_mask[box] |= (np.hypot(dxn, dyn) <= rad) & (rad <= np.hypot(dxf, dyf))
        key = int(info["slice"][k])
        seen = per_slice.setdefault(key, np.zeros((height, width), dtype=bool))
        tie_mask[box] |= covered & seen[box]
        seen[box] |= covered
    roi = covered_mask & ~rim_mask & ~tie_mask
    mask = scr["drawn"]
    ncovered = int(covered_mask.sum())
    radii = scr["radius_px"][mask]
    rule = rule_order(dump, camera) if dump["params"][P_FLAGS] & PARTICLE_PARAM_SORT else np.arange(alive, dtype=np.uint32)
    pairs = count(dump, camera)
    over = int((counts > OIT_ROWS).sum())
    summary = {"frame": int(dump["frame"]), "step": int(dump["step"]), "alive": int(alive), "drawn": int(mask.sum()),
               "culled": int(alive - mask.sum()), "covered_pixels": ncovered, "rim_pixels": int((covered_mask & rim_mask).sum()),
               "tie_pixels": int(tie_mask.sum()), "roi_pixels": int(roi.sum()),
               "kept_fraction": float(roi.sum()) / ncovered if ncovered else 0.0, "max_fragments": int(counts.max()) if counts.size else 0,
               "pixels_over_rows": over, "fraction_over_rows": over / ncovered if ncovered else 0.0,
               "same_slice_pairs": pairs["same_slice_pairs"], "slices": pairs["slices"],
               "radius_px_min": float(radii.min()) if radii.size else None, "radius_px_max": float(radii.max()) if radii.size else None,
               "order": "dump" if control is None else "pool", "composite": "depth" if control is None else "pool",
               "order_matches_rule": None if dump["order"] is None else bool(np.array_equal(dump["order"], rule)),
               "control": control, "view_source": info["source"], "jitter": [float(v) for v in (camera.get("jitter_pixels") or [0.0, 0.0])]}
    return RenderResult(image, counts, covered_mask, rim_mask, tie_mask, roi, summary)


# --- metric -------------------------------------------------------------------------------------------------------------------
def luminance(image):
    return np.asarray(image, dtype=np.float64) @ np.array(LUMA)


def relative_error(candidate, reference, roi, floor_fraction):
    """(e per ROI pixel, floor): e = |Yc - Yr| / max(Yr, floor_fraction mean_ROI(Yr), 1e-30) on Rec. 709 linear luminance."""
    roi = np.asarray(roi, dtype=bool)
    yc, yr = luminance(candidate)[roi], luminance(reference)[roi]
    floor = float(floor_fraction * yr.mean()) if yr.size else 0.0
    return np.abs(yc - yr) / np.maximum(np.maximum(yr, floor), 1e-30), floor


def par4_judge(engine, result, thresholds=None):
    th = thresholds if thresholds is not None else json.loads(THRESHOLDS_PATH.read_text())
    common, gate = th["common"], th["gates"]["par4"]
    engine = np.asarray(engine, dtype=np.float64)
    if engine.shape != result.image.shape:
        raise ReferenceRefused(f"the engine image is {engine.shape}, the reference is {result.image.shape}")
    e, floor = relative_error(engine, result.image, result.roi, common["floor_fraction"])
    kept = result.summary["kept_fraction"]
    p99 = float(np.percentile(e, 99)) if e.size else 0.0
    void = kept < common["roi_min_fraction"]
    return {"p99": p99, "max": float(e.max()) if e.size else 0.0, "floor": floor, "roi_pixels": result.summary["roi_pixels"],
            "covered_pixels": result.summary["covered_pixels"], "kept_fraction": kept, "void": bool(void),
            "threshold": gate["p99"], "met": bool((not void) and p99 <= gate["p99"])}


# --- self-test ----------------------------------------------------------------------------------------------------------------
def _camera(width=1280, height=720, jitter=(0.0, 0.0)):
    return {"position": [0.0, 0.0, 0.0], "direction": [0.0, 0.0, -1.0], "up": [0.0, 1.0, 0.0], "fov_y_radians": math.pi / 3.0,
            "near": 0.05, "width": width, "height": height, "jitter_pixels": [float(jitter[0]), float(jitter[1])]}


def _emitter(colour, opacity, flags=0):
    return {"color_start": (*colour, opacity), "color_end": (*colour, opacity), "size_start": 1.0, "size_end": 1.0, "flags": flags}


def _one(position, slot=0, size=1.0):
    return {"position": position, "age": 0.0, "lifetime": 10.0, "size": size, "slot": slot}


def _params(row_=(0.0, 0.0, -1.0, 0.0)):
    return {"view_row": row_, "near": 0.05, "sort": True}


def selftest():
    values = {}
    white = (1.0, 1.0, 1.0)
    # (a) one alpha particle: the alpha sum against the closed form pi R^2 / 3 and the lattice bound
    def scene_a(size):
        dump = make_dump([_one((0.3, -0.2, -6.0), size=size)], [_emitter(white, 0.6)], _params(), order=[0])
        return render(dump, _camera(), np.zeros((720, 1280, 3)))
    base = scene_a(0.5)
    rpx = base.summary["radius_px_min"]
    closed = 0.6 * math.pi * rpx ** 2 / 3.0
    total = float(base.image[:, :, 0].sum())
    err = abs(total - closed) / closed
    wrong = abs(total - 0.6 * math.pi * rpx ** 2 / 2.0) / (0.6 * math.pi * rpx ** 2 / 2.0)
    area, perimeter = math.pi * rpx ** 2, 2.0 * math.pi * rpx
    low, high = area - perimeter / 2.0 - 1.0, area + perimeter / 2.0 + 1.0
    n = base.summary["covered_pixels"]
    n_big = scene_a(0.525).summary["covered_pixels"]
    values.update({"a_radius_px": rpx, "a_sum_error": err, "a_profile_control_distance": wrong, "a_covered": n, "a_bounds": [low, high],
                   "a_control_covered": n_big})
    # (b) two opaque particles: the nearer colour at the centre pixel, the pool-order control the other one
    dump_b = make_dump([_one((0.0, 0.0, -4.0), 0), _one((0.0, 0.0, -6.0), 1)],
                       [_emitter((1.0, 0.0, 0.0), 1.0), _emitter((0.0, 1.0, 0.0), 1.0)], _params(), order=[1, 0])
    rb = render(dump_b, _camera(101, 101), np.zeros((101, 101, 3)))
    rc = render(dump_b, _camera(101, 101), np.zeros((101, 101, 3)), control="pool-order")
    values["b_pixel"], values["b_pool_pixel"] = rb.image[50, 50].tolist(), rc.image[50, 50].tolist()
    # (c) additive and alpha over a background
    bg = np.full((101, 101, 3), 0.25)
    add = render(make_dump([_one((0.0, 0.0, -5.0))], [_emitter((0.375, 0.625, 5.0), 0.75, 1)], _params(), order=[0]), _camera(101, 101), bg)
    alp = render(make_dump([_one((0.0, 0.0, -5.0))], [_emitter((4.0, 0.5, 0.5), 0.625)], _params(), order=[0]), _camera(101, 101), bg)
    values["c_additive_pixel"], values["c_alpha_pixel"] = add.image[50, 50].tolist(), alp.image[50, 50].tolist()
    # (d) the slice rule on ticket 32's literals
    literals = (((5, 5, 1024), 0), ((0, 1023, 1024), 0), ((0, 1024, 1024), 1), ((0, 2047, 1024), 1), ((0, 2048, 1024), 2),
                ((0, 0xFFFFFFFF, 1024), 22), ((10, 3, 1024), 0), ((0, 1, 2), 0), ((0, 2, 2), 1), ((0, 4, 2), 2))
    d_shift = all(slice_shift(*args) == expected for args, expected in literals)
    keyed = make_dump([_one((2.0, 4.0, 3.0)), _one((4.0, 2.0, 3.0)), _one((0.0, 0.0, 8.0))], [_emitter(white, 1.0)],
                      _params((0.5, 0.25, -1.0, 8.0)), order=[0, 1, 2])
    keys = [int(k) for k in slices(keyed)["keys"]]
    values["d_keys"] = keys
    d_key = keys[:2] == [0x40E00000, 0x40F00000]
    near_key = slices(make_dump([_one((0.0, 0.0, 8.0))], [_emitter(white, 1.0)], _params((0.0, 0.0, -1.0, 8.0)), order=[0]))["keys"]
    d_key = d_key and int(near_key[0]) == 0x3D4CCCCD
    same = make_dump([_one((1.0, 2.0, 3.0)) for _ in range(2048)], [_emitter(white, 1.0)], _params(), order=list(range(2048)))
    mixed = make_dump([_one((0.0, 0.0, z)) for z in (-1.0, 4.0, -1.0, 4.0, -1.0, 4.0)], [_emitter(white, 1.0)],
                      _params((0.0, 0.0, -1.0, 8.0)), order=list(range(6)))
    d_stable = (rule_order(same).tolist() == list(range(2048)) and len(np.unique(slices(same)["slice"])) == 1
                and rule_order(mixed).tolist() == [0, 2, 4, 1, 3, 5])
    # (e) the count: 10 particles, 3 below the near plane (the count has no surface-triangle input)
    zs = (1.0, 0.0, -0.04, -0.05, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0)
    counted = count(make_dump([_one((0.0, 0.0, z)) for z in zs], [_emitter(white, 1.0)], _params(), order=list(range(10))))
    values["e_count"] = counted["count"]
    # jitter: the centre moves by the jitter, the image by whole columns
    dump_a = make_dump([_one((0.3, -0.2, -6.0), size=0.5)], [_emitter(white, 0.6)], _params(), order=[0])
    c0, c1 = screen(dump_a, _camera()), screen(dump_a, _camera(jitter=(0.5, 0.0)))
    dx, dy = float(c1["cx"][0] - c0["cx"][0]), float(c1["cy"][0] - c0["cy"][0])
    shifted = render(dump_a, _camera(jitter=(1.0, 0.0)), np.zeros((720, 1280, 3))).image
    shift_err = float(np.abs(shifted[:, 1:] - base.image[:, :-1]).max())
    values.update({"jitter_dx": dx, "jitter_dy": dy, "jitter_shift_error": shift_err})
    # empty: a dump without particles renders the background
    empty = make_dump([], [_emitter(white, 1.0)], _params(), order=[])
    background = np.random.default_rng(7).random((101, 101, 3))
    results = {
        "a_sum": err <= SUM_BOUND, "a_sum_derived": err <= SUM_BOUND_DERIVED, "a_profile_control": wrong > SUM_BOUND,
        "a_lattice": low <= n <= high, "a_lattice_control": n_big > high,
        "b_nearer": rb.image[50, 50].tolist() == [1.0, 0.0, 0.0] and rb.summary["order_matches_rule"] is True,
        "b_pool_order": rc.image[50, 50].tolist() == [0.0, 1.0, 0.0],
        "c_additive": bool(np.abs(add.image[50, 50] - [0.53125, 0.71875, 4.0]).max() <= EXACT),
        "c_alpha": bool(np.abs(alp.image[50, 50] - [2.59375, 0.40625, 0.40625]).max() <= EXACT),
        "d_shift": d_shift, "d_key": d_key, "d_stable": d_stable, "e_count": counted["count"] == 7,
        "jitter_centre": abs(dx - 0.5) <= JITTER_TOLERANCE and abs(dy) <= JITTER_TOLERANCE,
        "jitter_shift": shift_err <= EXACT,
        "empty": bool(np.array_equal(render(empty, _camera(101, 101), background).image, background)),
    }
    results = {key: bool(value) for key, value in results.items()}
    results["values"] = values
    return results


# --- command line -------------------------------------------------------------------------------------------------------------
class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ReferenceRefused(f"usage: {message}")


def _parser():
    parser = _Parser(prog="f16_particles_reference.py", add_help=False)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    r = sub.add_parser("render", add_help=False)
    r.add_argument("dump")
    r.add_argument("--frame", type=int, required=True)
    r.add_argument("--snapshot", required=True)
    r.add_argument("--background", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--control", choices=["pool-order"])
    r.add_argument("--engine")
    c = sub.add_parser("count", add_help=False)
    c.add_argument("dump")
    c.add_argument("--frame", type=int, required=True)
    c.add_argument("--snapshot")
    c.add_argument("--report-slices", action="store_true")
    sub.add_parser("selftest", add_help=False)
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        args = _parser().parse_args(argv)
        if args.command == "selftest":
            result = selftest()
            print(json.dumps(result))
            return 0 if all(v for k, v in result.items() if k != "values") else 1
        dump = read_dump(args.dump, args.frame)
        if args.command == "count":
            camera = read_camera(args.snapshot) if args.snapshot else None
            info = count(dump, camera)
            keys = ("count", "alive", "culled")
            if args.report_slices:
                keys += ("same_slice_pairs", "slices", "shift", "key_min", "key_max", "view_source")
            print(json.dumps({k: info[k] for k in keys}))
            return 0
        camera = read_camera(args.snapshot)
        result = render(dump, camera, read_pfm(args.background), control=args.control)
        summary = dict(result.summary)
        if args.engine:
            summary["judge"] = par4_judge(read_pfm(args.engine), result)
        out = pathlib.Path(args.out)
        os.makedirs(out, exist_ok=True)
        write_pfm(out / "reference.pfm", result.image)
        np.savez_compressed(out / "masks.npz", count=result.count, covered=result.covered, rim=result.rim, tie=result.tie, roi=result.roi)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(json.dumps(summary))
        return 0
    except SystemExit as exc:
        return int(exc.code or 0)
    except (ReferenceRefused, OSError, KeyError, ValueError, json.JSONDecodeError, struct.error) as exc:
        print(f"f16_particles_reference: refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
