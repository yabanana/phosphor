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
  f16_particles_reference.py fixture-roi --cli PARTICLE_RESIM_CLI [--work DIR]    (F16 closure attempt 7: the PAR-5 fixtures' ROI precondition)
  f16_particles_reference.py furnace-walls --snapshot SNAP --image PFM             (F16 closure attempt 7: the furnace walls next to L)
Exit codes: 0 ok, 1 a self-test failed (fixture-roi: a judged PAR-5 variant is void or reads only one visibility), 2 usage or refusal
(`f16_particles_reference: refused: <Type>: <message>` on stderr).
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

# ticket 35a (brief 35a1): the lighting words of GPUParticleParams and the fixtures' constants (ticket 35a "Fixtures", "Declared model")
P_SUN_DIRECTION, P_SUN_IRRADIANCE, P_ENVIRONMENT = 24, 28, 32
PARTICLE_PARAM_SUN_RT, PARTICLE_PARAM_GI = 4, 8
LIT_BYTES = 16
LIT_SUN_BLOCKER = ((-1.75, 2.4, -1.5), (-0.25, 2.6, 1.5))  # the blocker box 1.5 x 0.2 x 3 m centred at (-1, 2.5, 0)
EDGE_BAND = 0.05  # m: "within 0.05 m of the shadow edge"
FURNACE_ENVIRONMENT = 0.5
FURNACE_GRID = ((-2.1, 0.9, -2.1), 0.6, (8, 4, 8))  # origin, spacing, counts: anchor (0.3, 2.1, 0.3) - (counts / 2) spacing
FURNACE_WALLS = (((-1.85, 1.2, -1.2), (-1.75, 2.4, 1.2)), ((1.75, 1.2, -1.2), (1.85, 2.4, 1.2)))
FURNACE_MARGIN = 0.02  # the lookups' normalBias
FIXTURE_SUN_COLOUR, FIXTURE_SUN_INTENSITY = 1.0, 10.0
FIXTURE_SUN_TRAVEL = (0.2, -1.0, 0.1)
DIRECTION_TOLERANCE = 1e-5  # per component of a unit vector (float32 normalisation of a quatLookAt direction, a few ulp)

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


def look(dump, light=None, soft=False):  # ticket 35a (brief 35a1): `light` (n, 3) shades the lit emitters; ticket 35b (brief 35b1): `soft` accepts softDistance emitters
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
        if light is None and words[E_FLAGS] & EMITTER_FLAG_LIT:  # ticket 35a (brief 35a1): allowed with a light
            raise ReferenceRefused(f"emitter slot {slot} is lit: the lit term belongs to tickets 35a / 35b")
        if light is None and floats[slot, E_EMISSIVE] != 0.0:  # ticket 35a (brief 35a1)
            raise ReferenceRefused(f"emitter slot {slot} has emissiveStrength {floats[slot, E_EMISSIVE]}: not covered")
        if not soft and floats[slot, E_SOFT] > 0.0:  # ticket 35b (brief 35b1)
            raise ReferenceRefused(f"emitter slot {slot} has softDistance {floats[slot, E_SOFT]}: not covered")
    f = life_fraction(pool["age"], pool["lifetime"])
    f = np.asarray(f, dtype=np.float64)
    e = floats[slots] if len(pool) else np.zeros((0, EMITTER_WORDS))
    tint = mix(e[:, E_COLOR_START:E_COLOR_START + 4], e[:, E_COLOR_END:E_COLOR_END + 4], f[:, None])
    rad = np.asarray(radius(pool["size"].astype(np.float64), e[:, E_SIZE_START], e[:, E_SIZE_END], f), dtype=np.float64)
    additive = (table[slots, E_FLAGS] & EMITTER_FLAG_ADDITIVE != 0) if len(pool) else np.zeros(0, dtype=bool)
    if light is not None:  # ticket 35a (brief 35a1): C = colour (lit ? light : 1) + colour emissive; the opacity is unchanged
        light = np.asarray(light, dtype=np.float64)
        if light.shape != (len(pool), 3):
            raise ReferenceRefused(f"the light is {light.shape}, the pool has {len(pool)} particles")
        if len(pool):
            lit = (table[slots, E_FLAGS] & EMITTER_FLAG_LIT) != 0
            factor = np.where(lit[:, None], light, 1.0) + e[:, E_EMISSIVE][:, None]
            tint[:, :3] = tint[:, :3] * factor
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


def screen(dump, camera, light=None, soft=False):  # ticket 35a (brief 35a1): `light` only lets `look` accept lit emitters; ticket 35b (brief 35b1): `soft` likewise for softDistance emitters
    """Per particle {"cx", "cy", "radius_px", "depth", "drawn"} of the snapshot camera in float64 (pixel units, y down)."""
    f, r, u, scale = _basis(camera)
    jx, jy = (camera.get("jitter_pixels") or [0.0, 0.0])[:2]
    pool = dump["pool"]
    q = pool["position"].astype(np.float64) - np.asarray(camera["position"], dtype=np.float64)
    depth = q @ f
    safe = np.where(depth > 0.0, depth, np.nan)
    rad = look(dump, light, soft)["radius"]  # ticket 35a (brief 35a1); ticket 35b (brief 35b1)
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


def render(dump, camera, background, control=None, light=None, exclude=None, fog=None, soft=None, additive_inscatter=False):  # ticket 35a (brief 35a1): light (n, 3), exclude (n,) bool; ticket 35b (brief 35b1): fog = (L (n, 3), T (n,)), soft = (H, W) scene depth, additive_inscatter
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
    look_ = look(dump, light, soft is not None)  # ticket 35a (brief 35a1); ticket 35b (brief 35b1)
    scr = screen(dump, camera, light, soft is not None)  # ticket 35a (brief 35a1); ticket 35b (brief 35b1)
    fogged = soft_distance = None  # ticket 35b (brief 35b1)
    if fog is not None:  # ticket 35b (brief 35b1): the fogged colour of every particle (alpha C T + L, additive C T)
        fogged = _fogged_tints(look_, fog, additive_inscatter)  # ticket 35b (brief 35b1)
    if soft is not None:  # ticket 35b (brief 35b1): the scene depth map, each particle's softDistance, the dump's near plane
        soft_depth, soft_distance, soft_near = _soft_inputs(dump, soft, (height, width))  # ticket 35b (brief 35b1)
    # ticket 35a (brief 35a1): pixels covered by an excluded particle leave the region of interest
    if exclude is not None:
        exclude = np.asarray(exclude, dtype=bool)
        if exclude.shape != (alive,):
            raise ReferenceRefused(f"exclude is {exclude.shape}, the pool has {alive} particles")
    excluded_mask = np.zeros((height, width), dtype=bool)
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
        tint = look_["tint"][k] if fogged is None else fogged[k]  # ticket 35b (brief 35b1): the fogged colour when `fog` is given
        a = tint[3] * w if soft_distance is None else tint[3] * w * _soft_fade(soft_depth[y0:y1, x0:x1], soft_near, float(scr["depth"][k]), float(soft_distance[k]))  # ticket 35b (brief 35b1): the soft factor
        t = np.ones_like(a) if look_["additive"][k] else 1.0 - a
        box = (slice(y0, y1), slice(x0, x1))
        image[box] = np.where(covered[..., None], tint[:3][None, None, :] * a[..., None] + t[..., None] * image[box], image[box])
        counts[box] += covered
        covered_mask[box] |= covered
        if exclude is not None and exclude[k]:  # ticket 35a (brief 35a1)
            excluded_mask[box] |= covered
        dxn = np.maximum(np.maximum(ix - cx, cx - (ix + 1)), 0.0)[None, :]
        dyn = np.maximum(np.maximum(iy - cy, cy - (iy + 1)), 0.0)[:, None]
        dxf = np.maximum(np.abs(ix - cx), np.abs(ix + 1 - cx))[None, :]
        dyf = np.maximum(np.abs(iy - cy), np.abs(iy + 1 - cy))[:, None]
        rim_mask[box] |= (np.hypot(dxn, dyn) <= rad) & (rad <= np.hypot(dxf, dyf))
        key = int(info["slice"][k])
        seen = per_slice.setdefault(key, np.zeros((height, width), dtype=bool))
        tie_mask[box] |= covered & seen[box]
        seen[box] |= covered
    roi = covered_mask & ~rim_mask & ~tie_mask & ~excluded_mask  # ticket 35a (brief 35a1): excluded_mask is empty without `exclude`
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
    if exclude is not None:  # ticket 35a (brief 35a1)
        summary["excluded_particles"] = int(exclude.sum())
        summary["excluded_pixels"] = int((covered_mask & excluded_mask).sum())
    if fog is not None:  # ticket 35b (brief 35b1)
        summary["fog"] = True  # ticket 35b (brief 35b1)
    if soft is not None:  # ticket 35b (brief 35b1)
        summary["soft"] = True  # ticket 35b (brief 35b1)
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


# --- ticket 35a (brief 35a1): the particle lighting model and its judges ------------------------------------------------------------
# Written from ticket 35a's "Declared model" and "Reference": an isotropic scatterer, light = E_sun V / (4 pi) + Lbar (float64).
def fixture_inputs(light, rt):  # ticket 35a (brief 35a1)
    """The model's inputs from the fixture constants only: {"sun", "direction" (towards the sun), "environment", "rt"}."""
    if light == "sun":
        travel = np.asarray(FIXTURE_SUN_TRAVEL, dtype=np.float64)
        direction = -travel / np.linalg.norm(travel)
        sun = np.full(3, FIXTURE_SUN_COLOUR * FIXTURE_SUN_INTENSITY)
        environment = np.zeros(3)
    elif light == "gi":
        direction, sun, environment = np.zeros(3), np.zeros(3), np.full(3, FURNACE_ENVIRONMENT)
    else:
        raise ReferenceRefused(f"no fixture inputs for the light {light!r} (sun or gi)")
    return {"sun": sun, "direction": direction, "environment": environment, "rt": bool(rt)}


def dump_inputs(dump):  # ticket 35a (brief 35a1)
    """The same dictionary read from the dump's float32 params words (only the atmosphere row uses it)."""
    params = dump["params"]
    floats = params.view(np.float32)
    return {"sun": floats[P_SUN_IRRADIANCE:P_SUN_IRRADIANCE + 3].astype(np.float64),
            "direction": floats[P_SUN_DIRECTION:P_SUN_DIRECTION + 3].astype(np.float64),
            "environment": floats[P_ENVIRONMENT:P_ENVIRONMENT + 3].astype(np.float64),
            "rt": bool(int(params[P_FLAGS]) & PARTICLE_PARAM_SUN_RT)}


def snapshot_sun(scene):  # ticket 35a (brief 35a1)
    """The first directional light (type 0) of a parsed snapshot/scene.json as {"sun", "direction" (towards the sun)}, else None."""
    for light in scene.get("lights") or []:
        if light.get("type") == 0:
            sun = np.array([float(np.float32(c) * np.float32(light["intensity"])) for c in light["color"]], dtype=np.float64)
            travel = np.asarray(light["direction"], dtype=np.float64)
            return {"sun": sun, "direction": -travel / np.linalg.norm(travel)}
    return None


def input_problems(dump, inputs):  # ticket 35a (brief 35a1)
    """Why the dump's lighting words disagree with `inputs` (empty = they agree)."""
    floats = dump["params"].view(np.float32)
    problems = []
    for first, name in ((P_SUN_IRRADIANCE, "sun"), (P_ENVIRONMENT, "environment")):
        for channel in range(3):
            word, expected = float(floats[first + channel]), float(np.float32(inputs[name][channel]))
            if word != expected:
                problems.append(f"params word {first + channel} ({name}): dump {word!r}, expected {expected!r}")
    has_sun = bool(np.any(np.asarray(inputs["sun"]) > 0.0))
    for channel in range(3):
        word, expected = float(floats[P_SUN_DIRECTION + channel]), float(inputs["direction"][channel])
        bad = abs(word - expected) > DIRECTION_TOLERANCE if has_sun else word != 0.0
        if bad:
            problems.append(f"params word {P_SUN_DIRECTION + channel} (direction): dump {word!r}, expected {expected if has_sun else 0.0!r}")
    return problems


def flag_problem(dump, rt, gi):  # ticket 35a (brief 35a1)
    """None when the flags word has PARTICLE_PARAM_SUN_RT exactly when `rt` and PARTICLE_PARAM_GI exactly when `gi`, else the reason."""
    flags = int(dump["params"][P_FLAGS])
    has_rt, has_gi = bool(flags & PARTICLE_PARAM_SUN_RT), bool(flags & PARTICLE_PARAM_GI)
    if has_rt == bool(rt) and has_gi == bool(gi):
        return None
    state = lambda value: "set" if value else "clear"  # noqa: E731
    return (f"flags word {flags}: PARTICLE_PARAM_SUN_RT ({PARTICLE_PARAM_SUN_RT}) is {state(has_rt)}, expected {state(rt)}; "
            f"PARTICLE_PARAM_GI ({PARTICLE_PARAM_GI}) is {state(has_gi)}, expected {state(gi)}")


def read_lit(directory, frame, alive):  # ticket 35a (brief 35a1)
    """`lit-<frame>.bin` as a float64 (alive, 4) array of little-endian float32 records (light[3], sunVisibility)."""
    path = pathlib.Path(directory) / f"lit-{frame}.bin"
    if not path.is_file():
        raise ReferenceRefused(f"{path}: missing")
    raw = path.read_bytes()
    if len(raw) != LIT_BYTES * alive:
        raise ReferenceRefused(f"{path}: {len(raw)} bytes, expected {LIT_BYTES * alive}")
    return np.frombuffer(raw, dtype="<f4").reshape(alive, 4).astype(np.float64)


def blocked(origin, direction, box):  # ticket 35a (brief 35a1)
    """True when the ray origin + t direction, t > 0, meets the axis-aligned `box` = (low, high) (slab test, float64)."""
    low, high = box
    t_near, t_far = 0.0, math.inf
    for axis in range(3):
        o, d = float(origin[axis]), float(direction[axis])
        if d == 0.0:
            if o < low[axis] or o > high[axis]:
                return False
            continue
        t1, t2 = (low[axis] - o) / d, (high[axis] - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        t_near, t_far = max(t_near, t1), min(t_far, t2)
        if t_near > t_far:
            return False
    return t_far > 0.0


def light_model(dump, mode, inputs):  # ticket 35a (brief 35a1)
    """{"light" (n, 3), "visibility" (n,), "edge" (n,), "sun", "direction", "environment"} per pool particle (centre lighting)."""
    centres = dump["pool"]["position"].astype(np.float64)
    n = len(centres)
    if mode not in ("unlit", "sun", "gi"):
        raise ReferenceRefused(f"unknown light mode {mode!r}")
    if mode == "unlit":
        zero = np.zeros(3)
        return {"light": np.ones((n, 3)), "visibility": np.ones(n), "edge": np.zeros(n, dtype=bool), "sun": zero, "direction": zero,
                "environment": zero}
    sun, direction = np.asarray(inputs["sun"], dtype=np.float64), np.asarray(inputs["direction"], dtype=np.float64)
    environment, rt = np.asarray(inputs["environment"], dtype=np.float64), bool(inputs["rt"])
    has_sun = bool(np.any(sun > 0.0))
    visibility, edge = np.ones(n), np.zeros(n, dtype=bool)
    if mode == "gi":
        if np.any(sun != 0.0):
            raise ReferenceRefused("the furnace has no light: the sun irradiance must be 0")
        light = np.tile(environment, (n, 1))  # the converged open furnace: E = pi L on every axis gives Lbar = L
    else:
        if rt and has_sun and direction[1] <= 0.0:
            raise ReferenceRefused(f"the sun direction {direction.tolist()} is at or below the horizon: the floor is not modelled")
        if rt and has_sun:
            ring = [np.array([math.cos(k * math.pi / 4.0), 0.0, math.sin(k * math.pi / 4.0)]) * EDGE_BAND for k in range(8)]
            for i, centre in enumerate(centres):
                hit = blocked(centre, direction, LIT_SUN_BLOCKER)
                visibility[i] = 0.0 if hit else 1.0
                edge[i] = any(blocked(centre + offset, direction, LIT_SUN_BLOCKER) != hit for offset in ring)
        light = sun[None, :] * visibility[:, None] / (4.0 * math.pi) + environment[None, :]
    return {"light": light, "visibility": visibility, "edge": edge, "sun": sun, "direction": direction, "environment": environment}


def axis_mean(values):  # ticket 35a (brief 35a1)
    """Lbar of six axis irradiances: their sum over 6 pi."""
    return float(sum(values)) / (6.0 * math.pi)


def par5_lit_judge(records, model, control=None, thresholds=None):  # ticket 35a (brief 35a1)
    """Gate (a): e per particle on the luminance of the records' light against the model, mean over the non-edge particles."""
    th = thresholds if thresholds is not None else json.loads(THRESHOLDS_PATH.read_text())
    floor_fraction, threshold = th["common"]["floor_fraction"], th["gates"]["par5"]["mean"]
    records = np.asarray(records, dtype=np.float64)
    modelled = np.asarray(model["light"], dtype=np.float64)
    keep = ~np.asarray(model["edge"], dtype=bool)
    if len(modelled) == 0 or not keep.any():
        raise ReferenceRefused("no particle to judge")
    if control not in (None, "lit-forced-unlit"):
        raise ReferenceRefused(f"unknown control {control!r}")
    ym = luminance(modelled)
    ye = luminance(np.ones_like(modelled) if control == "lit-forced-unlit" else records[:, :3])
    floor = float(floor_fraction * ym.mean())  # over ALL the particles
    e = np.abs(ye - ym) / np.maximum(np.maximum(ym, floor), 1e-30)
    mean = float(e[keep].mean())
    return {"mean": mean, "max": float(e[keep].max()), "floor": floor, "particles": int(len(modelled)), "judged": int(keep.sum()),
            "edge_excluded": int((~keep).sum()), "threshold": threshold, "met": bool(mean <= threshold)}


def par5_lit_records(records, model, thresholds=None):  # F16 closure attempt 7: ticket 35a "furnace records reported per particle"
    """Gate (a)'s per-particle terms: [{"index", "light" (3), "sunVisibility", "model" (3), "e", "edge"}] (e as par5_lit_judge computes it)."""
    th = thresholds if thresholds is not None else json.loads(THRESHOLDS_PATH.read_text())
    records = np.asarray(records, dtype=np.float64)
    modelled = np.asarray(model["light"], dtype=np.float64)
    ym, ye = luminance(modelled), luminance(records[:, :3])
    floor = float(th["common"]["floor_fraction"] * ym.mean()) if len(ym) else 0.0
    e = np.abs(ye - ym) / np.maximum(np.maximum(ym, floor), 1e-30)
    return [{"index": i, "light": records[i, :3].tolist(), "sunVisibility": float(records[i, 3]), "model": modelled[i].tolist(),
             "e": float(e[i]), "edge": bool(model["edge"][i])} for i in range(len(records))]


def par5_composite_judge(engine, result, thresholds=None):  # ticket 35a (brief 35a1)
    """Gate (b): the mean of e over the region of interest of the reference `result` (the engine is the candidate)."""
    th = thresholds if thresholds is not None else json.loads(THRESHOLDS_PATH.read_text())
    common, threshold = th["common"], th["gates"]["par5"]["mean"]
    engine = np.asarray(engine, dtype=np.float64)
    if engine.shape != result.image.shape:
        raise ReferenceRefused(f"the engine image is {engine.shape}, the reference is {result.image.shape}")
    e, floor = relative_error(engine, result.image, result.roi, common["floor_fraction"])
    kept = result.summary["kept_fraction"]
    void = kept < common["roi_min_fraction"]
    mean = float(e.mean()) if e.size else 0.0
    return {"mean": mean, "max": float(e.max()) if e.size else 0.0, "floor": floor, "roi_pixels": result.summary["roi_pixels"],
            "covered_pixels": result.summary["covered_pixels"], "kept_fraction": kept, "void": bool(void), "threshold": threshold,
            "met": bool((not void) and mean <= threshold)}


def lit_acceptance(records, model, mode):  # ticket 35a (brief 35a1)
    """The ticket's lit-dump acceptance: the list of problems (finite records; exact shadowed values; 1e-6 lit values; furnace visibility)."""
    if mode not in ("sun", "gi"):
        raise ReferenceRefused(f"unknown acceptance mode {mode!r}")
    records = np.asarray(records, dtype=np.float64)
    problems = []
    for i in np.nonzero(~np.isfinite(records).all(axis=1))[0]:
        problems.append(f"particle {int(i)}: a record is not finite")
    ambient = np.asarray(model["environment"], dtype=np.float32).astype(np.float64)
    for i in range(len(records)):
        if not np.isfinite(records[i]).all() or bool(model["edge"][i]):
            continue
        light, seen = records[i, :3], records[i, 3]
        if mode == "gi":
            if seen != 1.0:
                problems.append(f"particle {i}: sunVisibility {seen!r}, expected 1 (no sun, no ray)")
        elif model["visibility"][i] == 0.0:
            if not np.array_equal(light, ambient) or seen != 0.0:
                problems.append(f"particle {i}: shadowed record {light.tolist()} / {seen!r}, expected exactly {ambient.tolist()} / 0")
        else:
            modelled = np.asarray(model["light"][i], dtype=np.float64)
            if np.any(np.abs(light - modelled) > 1e-6 * modelled) or seen != 1.0:
                problems.append(f"particle {i}: lit record {light.tolist()} / {seen!r}, expected {modelled.tolist()} within 1e-6 / 1")
    return problems


def furnace_precheck(dump):  # ticket 35a (brief 35a1)
    """The reported furnace pre-check: the lighting words, every centre +- FURNACE_MARGIN inside the probe grid, no probe inside a wall."""
    floats = dump["params"].view(np.float32)
    environment = floats[P_ENVIRONMENT:P_ENVIRONMENT + 3].astype(np.float64)
    sun = floats[P_SUN_IRRADIANCE:P_SUN_IRRADIANCE + 3].astype(np.float64)
    origin, spacing, counts = FURNACE_GRID
    low = np.asarray(origin, dtype=np.float64)
    high = low + (np.asarray(counts, dtype=np.float64) - 1.0) * spacing
    centres = dump["pool"]["position"].astype(np.float64)
    inside = bool(np.all((centres - FURNACE_MARGIN >= low) & (centres + FURNACE_MARGIN <= high))) if len(centres) else True
    outside = True
    for i in range(counts[0]):
        for j in range(counts[1]):
            for k in range(counts[2]):
                probe = low + spacing * np.array([i, j, k], dtype=np.float64)
                if any(np.all((probe >= np.asarray(lo)) & (probe <= np.asarray(hi))) for lo, hi in FURNACE_WALLS):
                    outside = False
    exact = bool(np.all(environment == float(np.float32(FURNACE_ENVIRONMENT))) and np.all(sun == 0.0))
    return {"environment": environment.tolist(), "sun_irradiance": sun.tolist(), "centres_inside": inside, "probes_outside_walls": outside,
            "ok": bool(exact and inside and outside)}


# F16 closure attempt 7 (PAR-5 re-fixture, .scratch/f16/closure-a7/reports/PAR5.md): gate (b)'s region-of-interest precondition on the CPU.
# Decision 12's common rule voids a gate whose ROI keeps less than `roi_min_fraction` of the covered pixels; the ticket's two sheets did so by
# construction (sun: the 1-pixel rims of 24 overlapping discs and two shadow-edge particles, kept 0.7229; furnace: a coplanar sheet, one
# depth slice, every overlap a depth tie, kept 0.4699), found only on the device.  `fixture_roi` renders the ROI masks of a fixture pool
# (the positions from particle_resim_cli, the engine's CPU re-simulation of the rig) under the ticket's camera for every judged PAR-5
# variant, with the same `render` and the same bands as the device judge, before any device run.
FIXTURE_SCENES = {"sun": ("particles-lit-sun", 120), "gi": ("particles-lit-gi", 256)}  # rig and step count (the check frame is steps - 1)
FIXTURE_CAMERAS = {"sun": ((0.0, 3.5, 5.0), (0.0, 1.0, 0.0)), "gi": ((0.0, 1.8, 3.0), (0.0, 1.8, 0.0))}  # ticket 35a "Fixtures": eye, target
FIXTURE_TINT, FIXTURE_FOV_Y, FIXTURE_NEAR, FIXTURE_SIZE = (0.9, 0.9, 0.9, 0.8), math.pi / 3.0, 0.05, (1280, 720)
# The atmosphere row's sun (towards the sun) is the engine's atmosphere clock, not a fixture constant: this is the dump's direction word of
# the attempt-6 run build/f16-final-a6/f16-check/a1/particles-lit-sun@atmosphere (summary facts.inputs.direction, frame 119).  Only its edge
# band enters the ROI here; the device key reads the direction from its own dump.
ATMOSPHERE_SUN_RECORDED = (-0.010471784509718418, 0.7070680260658264, -0.7070680260658264)
FIXTURE_VARIANTS = {"sun": ("rt", "rt-off", "atmosphere"), "gi": ("gi",)}


def fixture_camera(light):
    """The snapshot-form camera of a lit fixture: look-at from the ticket's eye to its target, world up +y, fovY 60 degrees, near 0.05."""
    eye, target = (np.asarray(v, dtype=np.float64) for v in FIXTURE_CAMERAS[light])
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    width, height = FIXTURE_SIZE
    return {"position": eye.tolist(), "direction": forward.tolist(), "up": np.cross(right, forward).tolist(), "fov_y_radians": FIXTURE_FOV_Y,
            "near": FIXTURE_NEAR, "width": width, "height": height, "jitter_pixels": [0.0, 0.0]}


def read_cli_pool(path):
    """A particle_resim_cli `pool-s<N>.bin` (48-byte records, pool order) as a PARTICLE_DTYPE array."""
    raw = pathlib.Path(path).read_bytes()
    if len(raw) % PARTICLE_BYTES:
        raise ReferenceRefused(f"{path}: {len(raw)} bytes, not a whole number of {PARTICLE_BYTES}-byte particles")
    return np.frombuffer(raw, dtype=PARTICLE_DTYPE).copy()


def fixture_dump(pool, camera):
    """The dump dictionary of a fixture pool: one lit emitter of the fixtures' tint (slot and generation of the pool's words, radius = the
    particles' size: sizeStart = sizeEnd), the camera's view row and near plane in the params, depth sorting on, the rule order."""
    pool = np.asarray(pool, dtype=PARTICLE_DTYPE)
    if len(pool) == 0:
        raise ReferenceRefused("the fixture pool is empty")
    slots = np.unique(pool["emitter"] & 0xFFFF)
    generations = np.unique(pool["emitter"] >> 16)
    if len(slots) != 1 or len(generations) != 1 or len(np.unique(pool["size"])) != 1:
        raise ReferenceRefused("a lit fixture pool has one emitter (one slot, one generation, one size)")
    words = np.zeros(EMITTER_WORDS, dtype=np.uint32)
    floats = words.view(np.float32)
    floats[E_COLOR_START:E_COLOR_START + 4] = FIXTURE_TINT
    floats[E_COLOR_END:E_COLOR_END + 4] = FIXTURE_TINT
    floats[E_SIZE_START] = floats[E_SIZE_END] = pool["size"][0]
    words[E_GENERATION] = int(generations[0])
    words[E_FLAGS] = EMITTER_FLAG_LIT | EMITTER_FLAG_VALID
    params = np.zeros(PARAMS_WORDS, dtype=np.uint32)
    pf = params.view(np.float32)
    forward, position = np.asarray(camera["direction"], dtype=np.float64), np.asarray(camera["position"], dtype=np.float64)
    pf[P_VIEW_ROW:P_VIEW_ROW + 4] = np.array([forward[0], forward[1], forward[2], -float(forward @ position)], dtype=np.float32)
    pf[P_NEAR] = camera["near"]
    params[P_FLAGS] = PARTICLE_PARAM_SORT
    params[P_SLICES] = PARTICLE_SORT_SLICES
    table = [np.zeros(EMITTER_WORDS, dtype=np.uint32) for _ in range(int(slots[0]))] + [words]
    for filler in table[:-1]:
        filler[E_FLAGS] = EMITTER_FLAG_VALID
    dump = {"frame": 0, "step": 0, "alive": len(pool), "capacity": 4096, "pool": pool, "emitters": table, "params": params, "order": None}
    dump["order"] = rule_order(dump, camera)
    return dump


def fixture_roi(pool, light, variant, thresholds=None):
    """Gate (b)'s ROI of a fixture pool for one judged variant (`FIXTURE_VARIANTS`): the render summary's bands, `void` by the common rule,
    and `problems` (void; for the sun variants with a ray, no judged shadowed or no judged lit particle: V = 0 and V = 1 must both be read)."""
    if variant not in FIXTURE_VARIANTS.get(light, ()):
        raise ReferenceRefused(f"unknown variant {variant!r} of the fixture {light!r} (one of {', '.join(FIXTURE_VARIANTS.get(light, ()))})")
    th = thresholds if thresholds is not None else json.loads(THRESHOLDS_PATH.read_text())
    camera = fixture_camera(light)
    dump = fixture_dump(pool, camera)
    if variant == "atmosphere":
        inputs = dict(fixture_inputs("sun", True), direction=np.asarray(ATMOSPHERE_SUN_RECORDED, dtype=np.float64))
    else:
        inputs = fixture_inputs(light, variant != "rt-off")
    model = light_model(dump, light, inputs)
    width, height = FIXTURE_SIZE
    result = render(dump, camera, np.zeros((height, width, 3)), light=model["light"], exclude=model["edge"])
    s = result.summary
    keep = ~np.asarray(model["edge"], dtype=bool)
    shadowed = int((keep & (model["visibility"] == 0.0)).sum())
    lit = int((keep & (model["visibility"] == 1.0)).sum())
    void = bool(s["kept_fraction"] < th["common"]["roi_min_fraction"])
    problems = [f"void: kept fraction {s['kept_fraction']:.4f} below {th['common']['roi_min_fraction']}"] if void else []
    if light == "sun" and inputs["rt"] and (shadowed == 0 or lit == 0):
        problems.append(f"{shadowed} judged shadowed and {lit} judged lit particles: the fixture must read both V = 0 and V = 1")
    return {"fixture": light, "variant": variant, "alive": s["alive"], "kept_fraction": s["kept_fraction"], "void": void,
            "covered_pixels": s["covered_pixels"], "rim_pixels": s["rim_pixels"], "tie_pixels": s["tie_pixels"],
            "excluded_particles": s.get("excluded_particles", 0), "excluded_pixels": s.get("excluded_pixels", 0), "judged_shadowed": shadowed,
            "judged_lit": lit, "slices": s["slices"], "same_slice_pairs": s["same_slice_pairs"], "max_fragments": s["max_fragments"],
            "fraction_over_rows": s["fraction_over_rows"], "radius_px_min": s["radius_px_min"], "radius_px_max": s["radius_px_max"],
            "problems": problems}


FURNACE_WALL_MARGIN = 0.05  # m: the inner-face pixels kept away from the face edges (the faces' own silhouettes and the wall ends)


def furnace_walls(camera, image, margin=FURNACE_WALL_MARGIN):
    """Ticket 35a's furnace pre-check "the `hdr` capture of the two albedo-1 walls is published next to L" (reported, not a gate): the linear
    luminance of the pixels whose centre ray meets a wall's inner face (x = -1.75 facing +x, x = +1.75 facing -x; y in [1.2, 2.4], z in
    [-1.2, 1.2], shrunk by `margin`) in `image` (the `--particles off` capture, so no particle covers a wall).  A Lambertian albedo-1 wall in
    the converged field shows L plus its small dielectric specular term."""
    image = np.asarray(image, dtype=np.float64)
    width, height = int(camera["width"]), int(camera["height"])
    if image.shape != (height, width, 3):
        raise ReferenceRefused(f"the image is {image.shape}, the camera is {(height, width, 3)}")
    f, r, u, scale = _basis(camera)
    jx, jy = (camera.get("jitter_pixels") or [0.0, 0.0])[:2]
    xs = (np.arange(width) + 0.5 - width / 2.0 - float(jx)) / scale
    ys = (np.arange(height) + 0.5 - height / 2.0 - float(jy)) / scale
    rays = f[None, None, :] + xs[None, :, None] * r[None, None, :] - ys[:, None, None] * u[None, None, :]
    eye = np.asarray(camera["position"], dtype=np.float64)
    luma = luminance(image)
    walls = []
    for (low, high), face in zip(FURNACE_WALLS, (FURNACE_WALLS[0][1][0], FURNACE_WALLS[1][0][0])):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (face - eye[0]) / rays[..., 0]
        hit = eye[None, None, :] + t[..., None] * rays
        inside = ((t > 0.0) & (hit[..., 1] >= low[1] + margin) & (hit[..., 1] <= high[1] - margin)
                  & (hit[..., 2] >= low[2] + margin) & (hit[..., 2] <= high[2] - margin))
        values = luma[inside]
        walls.append({"face_x": float(face), "pixels": int(inside.sum()), "mean": float(values.mean()) if values.size else None,
                      "min": float(values.min()) if values.size else None, "max": float(values.max()) if values.size else None,
                      "mean_over_L": float(values.mean() / FURNACE_ENVIRONMENT) if values.size else None})
    return {"L": FURNACE_ENVIRONMENT, "margin": margin, "walls": walls}


def fixture_roi_cli(cli, work):
    """Runs particle_resim_cli for both lit fixtures into `work` and returns every `fixture_roi` row (fixture order, then variant order)."""
    import subprocess  # noqa: PLC0415 - only this command starts a process
    rows = []
    for light, (scene, steps) in FIXTURE_SCENES.items():
        folder = pathlib.Path(work) / light
        folder.mkdir(parents=True, exist_ok=True)
        done = subprocess.run([str(cli), "--scenario", scene, "--steps", str(steps), "--dump", str(folder)], capture_output=True, text=True,
                              timeout=120, check=False)
        if done.returncode != 0:
            raise ReferenceRefused(f"particle_resim_cli --scenario {scene} exited {done.returncode}: {done.stderr.strip()[:200]}")
        pool = read_cli_pool(folder / f"pool-s{steps}.bin")
        rows += [dict(fixture_roi(pool, light, variant), scene=scene, steps=steps) for variant in FIXTURE_VARIANTS[light]]
    return rows


# ticket 35b (brief 35b1)
# Fog on particles and the soft fade (ticket 35b "Declared model" and "Reference", float64).  The fog of a particle is the four-column prefix of
# ticket 17's closed form at the particle centre's view depth (tools/f16_reference.py `fog_lookup`, REUSED and not re-implemented: brief 35b1 RB14):
# alpha rows `C T + L`, additive rows `C T` (no in-scatter term, decision 05).  The soft fade multiplies the opacity by
# saturate((d_scene - d_fragment) / softDistance), d_scene the analytic view depth of the fixture's floor.  The reference never asserts equality
# with the engine on a fog pixel or a soft factor (the GPU's fast-math divisions may differ by a pixel or a few ulp, RB14): the judges compare images.
FOG_BACKDROP_Z = -30.0  # the opaque backdrop plane of `particles-fog` (src/testbench/particle_validation.cpp:563-565: centre (0, 1.5, -30), 48 x 28 m)
FOG_CONTROL, SOFT_CONTROL = "fog-at-opaque", "soft-off"


def _fog_module():
    """tools/f16_reference.py, imported on first use (python -I puts no script directory on sys.path; the top-level imports stay stdlib + numpy)."""
    tools = str(pathlib.Path(__file__).resolve().parent)
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import f16_reference
    return f16_reference


def fog_tint(colour, additive, L, T):
    """The colour of a fogged particle: alpha `C T + L`, additive `C T` (ticket 35b: no in-scatter term for an additive particle); `colour` (..., 3),
    `additive` (...) bool, `L` (..., 3), `T` (...)."""
    colour, L, T = (np.asarray(v, dtype=np.float64) for v in (colour, L, T))
    additive = np.asarray(additive, dtype=bool)
    return colour * T[..., None] + np.where(additive[..., None], 0.0, L)


def fog_pixel(clip_x, clip_w, sign, n):
    """Brief 35b R3's `particleFogPixel` in float64: floor(((c / w) s + 1) / 2 n) clamped to [0, n - 1] (a non-finite value gives 0); `sign` is +1
    for x and -1 for y."""
    if int(n) < 1:
        raise ReferenceRefused(f"fog_pixel: an extent of {n} pixels")
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.floor((np.asarray(clip_x, dtype=np.float64) / np.asarray(clip_w, dtype=np.float64) * float(sign) + 1.0) / 2.0 * float(n))
    pixel = np.clip(np.where(np.isfinite(value), value, 0.0), 0.0, float(n) - 1.0).astype(np.int64)
    return int(pixel) if pixel.ndim == 0 else pixel


def particle_fog(dump, camera, export, control=None, pixel_offset=(0, 0)):
    """Per particle (pool order) `(L (n, 3), T (n,))`: 17b's `fog_lookup(export, px, py, min(far, d))` at the fog pixel of the centre (`fog_pixel` in the
    snapshot camera, then `pixel_offset` added and clamped again: a test hook) and the centre's view depth `d`, `far` = `export["params"]["farDistance"]`.
    Control `fog-at-opaque`: `d` is the view depth of the opaque surface behind the centre's pixel, the plane z = FOG_BACKDROP_Z met along the pixel-
    centre ray, instead of the particle's own (infinite where the ray misses the plane: clamped to `far`)."""
    if control not in (None, FOG_CONTROL):
        raise ReferenceRefused(f"unknown fog control {control!r}")
    module = _fog_module()
    f, r, u, scale = _basis(camera)
    width, height = int(camera["width"]), int(camera["height"])
    position = np.asarray(camera["position"], dtype=np.float64)
    q = dump["pool"]["position"].astype(np.float64) - position
    depth = q @ f
    with np.errstate(divide="ignore", invalid="ignore"):
        px = fog_pixel((q @ r) * (2.0 * scale / width), depth, 1.0, width)
        py = fog_pixel((q @ u) * (2.0 * scale / height), depth, -1.0, height)
    px, py = np.clip(px + int(pixel_offset[0]), 0, width - 1), np.clip(py + int(pixel_offset[1]), 0, height - 1)
    if control == FOG_CONTROL:
        a, b = (px + 0.5 - width / 2.0) / scale, (height / 2.0 - (py + 0.5)) / scale
        with np.errstate(divide="ignore", invalid="ignore"):
            opaque = (FOG_BACKDROP_Z - position[2]) / (f[2] + a * r[2] + b * u[2])
        depth = np.where(np.isfinite(opaque) & (opaque > 0.0), opaque, np.inf)
    return module.fog_lookup(export, px, py, np.minimum(float(export["params"]["farDistance"]), depth))


def floor_depth(camera, height=0.0):
    """(H, W) float64: the view depth of the plane y = `height` along the ray through each pixel's centre in the UNJITTERED camera, at the continuous
    coordinate (i + 0.5 - jx, j + 0.5 - jy) with (jx, jy) = camera["jitter_pixels"] (the jitter `screen` adds to the centres, so the copy and the raster
    share it); +inf where the ray meets the plane at no positive distance."""
    f, r, u, scale = _basis(camera)
    width, rows = int(camera["width"]), int(camera["height"])
    jx, jy = (camera.get("jitter_pixels") or [0.0, 0.0])[:2]
    a = (np.arange(width, dtype=np.float64)[None, :] + 0.5 - float(jx) - width / 2.0) / scale
    b = (rows / 2.0 - (np.arange(rows, dtype=np.float64)[:, None] + 0.5 - float(jy))) / scale
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (float(height) - float(camera["position"][1])) / (f[1] + a * r[1] + b * u[1])
    return np.where(np.isfinite(t) & (t > 0.0), t, np.inf)


def soft_factor(z, near, w, s):
    """Ticket 35b's `particleSoftFade`: saturate((near / z - 1 / w) / s), 1 where z <= 0 (no surface) or s <= 0 (no soft distance); `z` is the copy's
    raw reverse-Z (view depth = near / z), `w` = 1 / the fragment's view depth."""
    z, w, s = (np.asarray(v, dtype=np.float64) for v in (z, w, s))
    valid = (z > 0.0) & (s > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fade = np.clip((float(near) / np.where(valid, z, 1.0) - 1.0 / w) / np.where(valid, s, 1.0), 0.0, 1.0)
    out = np.where(valid, fade, 1.0)
    return float(out) if out.ndim == 0 else out


def _fogged_tints(look_, fog, additive_inscatter):
    """`look`'s tints (n, 4) with the colour replaced by `fog_tint` of the particle's (L, T); `additive_inscatter` fogs an additive particle as an
    alpha one (the additive acceptance's reference with the term added)."""
    try:
        L, T = fog
    except (TypeError, ValueError):
        raise ReferenceRefused("fog is a pair (L (n, 3), T (n,))") from None
    L, T = np.asarray(L, dtype=np.float64), np.asarray(T, dtype=np.float64)
    tint = look_["tint"].copy()
    if L.shape != (len(tint), 3) or T.shape != (len(tint),):
        raise ReferenceRefused(f"fog is {L.shape} / {T.shape}, the pool has {len(tint)} particles")
    tint[:, :3] = fog_tint(tint[:, :3], look_["additive"] & (not additive_inscatter), L, T)
    return tint


def _soft_inputs(dump, soft, shape):
    """(scene depth (H, W), softDistance per particle, near as the float32 params word 27) of a soft render."""
    depth = np.asarray(soft, dtype=np.float64)
    if depth.shape != tuple(shape):
        raise ReferenceRefused(f"the soft depth is {depth.shape}, the image is {tuple(shape)}")
    slots = (dump["pool"]["emitter"] & 0xFFFF).astype(np.int64)
    floats = _emitter_table(dump).view(np.float32).astype(np.float64)
    distance = floats[slots, E_SOFT] if len(slots) else np.zeros(0)
    return depth, distance, float(dump["params"].view(np.float32)[P_NEAR])


def _soft_fade(depth, near, d_particle, s):
    """The soft factor over a box of the scene depth map for a particle at view depth `d_particle` (1 when its emitter has no soft distance)."""
    if not s > 0.0:
        return 1.0
    valid = np.isfinite(depth) & (depth > 0.0)
    z = np.where(valid, near / np.where(valid, depth, 1.0), 0.0)   # the raw reverse-Z: 0 where there is no surface
    return soft_factor(z, near, 1.0 / d_particle, s)


def _judge_p99(engine, result, gate, thresholds, void):
    th = thresholds if thresholds is not None else json.loads(THRESHOLDS_PATH.read_text())
    common, bound = th["common"], th["gates"][gate]
    engine = np.asarray(engine, dtype=np.float64)
    if engine.shape != result.image.shape:
        raise ReferenceRefused(f"the engine image is {engine.shape}, the reference is {result.image.shape}")
    e, floor = relative_error(engine, result.image, result.roi, common["floor_fraction"])  # the render's region of interest: no band of its own
    kept = result.summary["kept_fraction"]
    p99 = float(np.percentile(e, 99)) if e.size else 0.0
    is_void = bool(kept < common["roi_min_fraction"]) if void is None else bool(void)
    return {"p99": p99, "max": float(e.max()) if e.size else 0.0, "floor": floor, "roi_pixels": result.summary["roi_pixels"],
            "covered_pixels": result.summary["covered_pixels"], "kept_fraction": kept, "void": is_void,
            "threshold": bound["p99"], "met": bool((not is_void) and p99 <= bound["p99"])}


def par6_judge(engine, result, thresholds=None, void=None):
    """PAR-6 (fog on particles): PAR-4's metric, `e` over `render()`'s `roi` (covered pixels minus the crossed-pixel rim band of brief 33a R7 and the
    depth-tie band), p99 against `par6` of tools/f16_thresholds.json; `void` overrides the kept-fraction rule (the additive acceptance judges a subset)."""
    return _judge_p99(engine, result, "par6", thresholds, void)


def par7_judge(engine, result, thresholds=None, void=None):
    """PAR-7 (soft fade): the same metric against `par7`."""
    return _judge_p99(engine, result, "par7", thresholds, void)


def _homogeneous_export(camera, sigma, source, grid=(8, 6, 6), near=0.1, far=64.0):
    """An in-memory fog export (the dict form of `read_fog_export`) of a homogeneous medium seen by `camera`: T = exp(-sigma (d - near) / cos),
    L = source (1 - T) / sigma (source (d - near) / cos for sigma 0) at the end of every slice, the exact result of the prefix's integration."""
    module = _fog_module()
    gx, gy, gz = grid
    position = np.asarray(camera["position"], dtype=np.float64)
    params = module.fog_camera_params(int(camera["width"]), int(camera["height"]), position, position + np.asarray(camera["direction"], dtype=np.float64))
    params.update({"gridX": gx, "gridY": gy, "gridZ": gz, "nearDistance": near, "farDistance": far})
    cosine = module.fog_view_cos(params, module.fog_pixel_rays(params, gx, gy))
    integrated = np.zeros((gz, gy, gx, 4))
    for k in range(gz):
        depth = near * (far / near) ** ((k + 1) / gz)
        transmittance = np.exp(-sigma * (depth - near) / cosine)
        factor = (1.0 - transmittance) / sigma if sigma > 0.0 else (depth - near) / cosine
        for channel in range(3):
            integrated[k, :, :, channel] = source[channel] * factor
        integrated[k, :, :, 3] = transmittance
    cells = np.zeros((gz, gy, gx, 3))
    cells[...] = source
    return {"params": params, "integrated": integrated, "source": cells, "extinction": np.full((gz, gy, gx), float(sigma))}


def _selftest_media(values):
    """The self-test items of ticket 35b: zero extinction leaves the unfogged rows, the soft factor is 0 at the floor plane and 1 at softDistance
    above it, and the `fog-at-opaque` control with the backdrop at the particle's depth equals the plain evaluation (the ticket's independent validation)."""
    global FOG_BACKDROP_Z
    width = height = 101
    cam = _camera(width, height)
    emitter = _emitter((0.9, 0.5, 0.2), 0.6)
    dump = make_dump([_one((0.0, 0.0, -6.0), size=1.0), _one((0.4, -0.3, -6.0), size=1.0)], [emitter], _params(), order=[0, 1])
    background = np.full((height, width, 3), 0.25)
    plain = render(dump, cam, background)
    zero = render(dump, cam, background, fog=particle_fog(dump, cam, _homogeneous_export(cam, 0.0, (0.0, 0.0, 0.0))))
    values["fog_zero_extinction_error"] = float(np.abs(zero.image - plain.image).max())
    near = float(np.float32(0.05))
    values["soft_factor_floor"] = soft_factor(near / 6.0, near, 1.0 / 6.0, 0.5)
    values["soft_factor_above"] = soft_factor(near / 6.0, near, 1.0 / 5.5, 0.5)
    export = _homogeneous_export(cam, 0.01, (0.3, 0.2, 0.1))
    own = particle_fog(dump, cam, export)
    saved = FOG_BACKDROP_Z
    try:
        FOG_BACKDROP_Z = -6.0
        at_particle = particle_fog(dump, cam, export, control=FOG_CONTROL)
        FOG_BACKDROP_Z = -30.0
        far = particle_fog(dump, cam, export, control=FOG_CONTROL)
    finally:
        FOG_BACKDROP_Z = saved
    values["fog_at_opaque_error"] = float(max(np.abs(at_particle[0] - own[0]).max(), np.abs(at_particle[1] - own[1]).max()))
    values["fog_at_opaque_far_gap"] = float(np.abs(far[1] - own[1]).max())
    return {"fog_zero_extinction": values["fog_zero_extinction_error"] <= EXACT,
            "soft_factor_at_floor": abs(values["soft_factor_floor"]) <= EXACT, "soft_factor_above": abs(values["soft_factor_above"] - 1.0) <= EXACT,
            "fog_at_opaque_independent": values["fog_at_opaque_error"] <= EXACT, "fog_at_opaque_control": values["fog_at_opaque_far_gap"] > SUM_BOUND}
# end ticket 35b (brief 35b1)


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
    results.update(_selftest_media(values))  # ticket 35b (brief 35b1)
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
    r.add_argument("--control", choices=["pool-order", "fog-at-opaque", "soft-off"])  # ticket 35b (brief 35b1)
    r.add_argument("--fog")  # ticket 35b (brief 35b1): the `--export-fog` directory of the run
    r.add_argument("--soft", action="store_true")  # ticket 35b (brief 35b1): the analytic floor depth of the snapshot camera
    r.add_argument("--engine")
    r.add_argument("--light", choices=["sun", "gi", "unlit"])  # ticket 35a (brief 35a1)
    r.add_argument("--rt", choices=["on", "off"], default="on")
    r.add_argument("--inputs", choices=["fixture", "dump"], default="fixture")
    r.add_argument("--exclude-edge", action="store_true")
    ld = sub.add_parser("lit-dump", add_help=False)  # ticket 35a (brief 35a1)
    ld.add_argument("dump")
    ld.add_argument("--frame", type=int, required=True)
    ld.add_argument("--light", choices=["sun", "gi"], required=True)
    ld.add_argument("--rt", choices=["on", "off"], default="on")
    ld.add_argument("--inputs", choices=["fixture", "dump"], default="fixture")
    ld.add_argument("--control", choices=["lit-forced-unlit"])
    c = sub.add_parser("count", add_help=False)
    c.add_argument("dump")
    c.add_argument("--frame", type=int, required=True)
    c.add_argument("--snapshot")
    c.add_argument("--report-slices", action="store_true")
    sub.add_parser("selftest", add_help=False)
    fr = sub.add_parser("fixture-roi", add_help=False)  # F16 closure attempt 7 (PAR-5 re-fixture)
    fr.add_argument("--cli", required=True)
    fr.add_argument("--work")
    fw = sub.add_parser("furnace-walls", add_help=False)  # F16 closure attempt 7 (ticket 35a furnace pre-check, the wall readout)
    fw.add_argument("--snapshot", required=True)
    fw.add_argument("--image", required=True)
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        args = _parser().parse_args(argv)
        if args.command == "selftest":
            result = selftest()
            print(json.dumps(result))
            return 0 if all(v for k, v in result.items() if k != "values") else 1
        if args.command == "furnace-walls":  # F16 closure attempt 7: the furnace pre-check's wall readout next to L (reported, exit 0)
            print(json.dumps(furnace_walls(read_camera(args.snapshot), read_pfm(args.image))))
            return 0
        if args.command == "fixture-roi":  # F16 closure attempt 7 (PAR-5 re-fixture): exit 0 when no judged variant is void, else 1
            import tempfile  # noqa: PLC0415
            with tempfile.TemporaryDirectory(prefix="par5-fixture-roi-") as scratch:
                rows = fixture_roi_cli(args.cli, args.work or scratch)
            for item in rows:
                print(json.dumps(item, sort_keys=True))
            problems = [f"{item['scene']} {item['variant']}: {problem}" for item in rows for problem in item["problems"]]
            print("FIXTURE-ROI " + ("PASS" if not problems else "FAIL: " + "; ".join(problems)))
            return 1 if problems else 0
        dump = read_dump(args.dump, args.frame)
        if args.command == "lit-dump":  # ticket 35a (brief 35a1)
            inputs = dump_inputs(dump) if args.inputs == "dump" else fixture_inputs(args.light, args.rt == "on")
            model = light_model(dump, args.light, inputs)
            records = read_lit(args.dump, args.frame, dump["alive"])
            print(json.dumps({"judge": par5_lit_judge(records, model, control=args.control),
                              "acceptance": lit_acceptance(records, model, args.light), "inputs": input_problems(dump, inputs),
                              "precheck": furnace_precheck(dump) if args.light == "gi" else None,
                              "records": par5_lit_records(records, model)}))  # F16 closure attempt 7: the per-particle terms
            return 0
        if args.command == "count":
            camera = read_camera(args.snapshot) if args.snapshot else None
            info = count(dump, camera)
            keys = ("count", "alive", "culled")
            if args.report_slices:
                keys += ("same_slice_pairs", "slices", "shift", "key_min", "key_max", "view_source")
            print(json.dumps({k: info[k] for k in keys}))
            return 0
        camera = read_camera(args.snapshot)
        model = None
        if args.control == FOG_CONTROL and not args.fog:  # ticket 35b (brief 35b1)
            raise ReferenceRefused("--control fog-at-opaque needs --fog DIR")  # ticket 35b (brief 35b1)
        if args.control == SOFT_CONTROL and not args.soft:  # ticket 35b (brief 35b1)
            raise ReferenceRefused("--control soft-off needs --soft")  # ticket 35b (brief 35b1)
        control = "pool-order" if args.control == "pool-order" else None  # ticket 35b (brief 35b1): render's own control is the pool-order one
        fog = None if not args.fog else particle_fog(dump, camera, _fog_module().read_fog_export(args.fog),  # ticket 35b (brief 35b1)
                                                     control=FOG_CONTROL if args.control == FOG_CONTROL else None)  # ticket 35b (brief 35b1)
        soft = None if not args.soft else (np.full((int(camera["height"]), int(camera["width"])), np.inf) if args.control == SOFT_CONTROL  # ticket 35b (brief 35b1)
                                           else floor_depth(camera))  # ticket 35b (brief 35b1): soft-off = factor 1 everywhere, soft emitters accepted
        if args.light:  # ticket 35a (brief 35a1): the lit reference
            inputs = dump_inputs(dump) if args.inputs == "dump" else (None if args.light == "unlit"
                                                                      else fixture_inputs(args.light, args.rt == "on"))
            model = light_model(dump, args.light, inputs)
            result = render(dump, camera, read_pfm(args.background), control=control, light=model["light"],
                            exclude=model["edge"] if args.exclude_edge else None, fog=fog, soft=soft)  # ticket 35b (brief 35b1)
        else:
            result = render(dump, camera, read_pfm(args.background), control=control, fog=fog, soft=soft)  # ticket 35b (brief 35b1)
        summary = dict(result.summary)
        if args.engine:
            summary["judge"] = (par6_judge(read_pfm(args.engine), result) if fog is not None  # ticket 35b (brief 35b1)
                                else par7_judge(read_pfm(args.engine), result) if soft is not None  # ticket 35b (brief 35b1)
                                else par5_composite_judge(read_pfm(args.engine), result) if model is not None
                                else par4_judge(read_pfm(args.engine), result))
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
