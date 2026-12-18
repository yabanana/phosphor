#!/usr/bin/env python3
"""F16 ticket 05: the independent blending-array reference (decision 12 "Blending array", ticket 05).

Written from the ticket's specification, never from the MSL, and independent of every other reference of the repository: it reads only
the exported snapshot directory (`scene.json`, `mesh_<k>.ply`), the PFM files named on its command line and the `common` object of
tools/f16_thresholds.json.  Mitsuba is not used: the rays are cast in float64 with Moeller-Trumbore on the world-space triangles.

Model (one ray per pixel centre, the pinhole construction of the F15 reference: `f` forward, `r = f x up`, `u = r x f`, `scale =
height / (2 tan(fov_y / 2))`, `d = f + x r + y u` NOT normalised, so the ray parameter is the view depth):
  1 fragments: every hit with t > near on a triangle of a visible instance whose material has the blend flag (bit 4); a material
    without the double-sided flag keeps the hits with `front = frontFacing != mirrored` (blended and opaque instances alike); two
    hits of ONE instance within 1e-9 relative at one pixel are one fragment (a pixel centre on a quad's shared diagonal).
  2 opaque depth: the nearest hit of the non-blended instances; blended hits at or behind it are dropped.
  3 ties (relative band rho of tools/f16_thresholds.json): two kept fragments, a kept fragment against the opaque depth (both in
    `tie`), a dropped hit against the opaque depth (reported only); exact ties: two kept fragments within 2^-22.
  4 composite far to near in float64, `C = a c + (1 - a) C`, over the engine's linear capture of the background twin.
The model never merges rows: beyond K the composite is still exact.  Declared limits: opaque edges are not guarded (coverage of an
opaque edge pixel is the depth minimum of both neighbours); masked (alpha cut-off) opaque materials are refused; only unlit, untextured,
lowered blended materials are composited (lit surfaces belong to the lighting gates).  Edge guard: a pixel centre closer than 1/64 px
to the screen-space edge of a blended instance (except the internal diagonal of coplanar triangles) is refused with exit 2.

Usage:
  f16_reference.py blend SNAPSHOT --background PFM --out DIR [--rows K] [--controls NAME ...]
  f16_reference.py validity REFDIR --opaque PFM [--opaque-snapshot SNAPSHOT]
  f16_reference.py decal SNAPSHOT --rig footprint|footprint-half|footprint-away [--scale S] --out DIR
Exit codes: 0 ok / validity met, 1 validity failed (decal: the footprint areas disagree with the pixel counts), 2 usage or refusal,
3 the validity control does not fail.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import struct
import sys

import numpy as np

THRESHOLDS_PATH = pathlib.Path(__file__).resolve().with_name("f16_thresholds.json")
# Model constants of the ticket (not gate thresholds).
EXACT_TIE_RELATIVE = 2.0 ** -22
EDGE_GUARD_PX = 1.0 / 64.0
BARYCENTRIC_EPSILON = 1e-9
DUPLICATE_HIT_RELATIVE = 1e-9
DEFAULT_ROWS = 4
IMAGE_CONTROLS = ("submission-order", "not-premultiplied", "alpha-one", "farthest-wins", "absorber-skipped")
NUMBER_CONTROLS = ("rows-minus-one",)
MATERIAL_DOUBLE_SIDED, MATERIAL_UNLIT, MATERIAL_BLEND = 1, 4, 16
INSTANCE_VISIBLE = 1
NO_TEXTURE = 4294967295
LUMA = (0.2126, 0.7152, 0.0722)  # Rec. 709
CAMERA_KEYS = ("position", "direction", "up", "fov_y_radians", "near", "width", "height", "jitter_pixels")


class ReferenceRefused(ValueError):
    """The snapshot or the arguments are outside the model (exit 2)."""


# --- thresholds ---------------------------------------------------------------------------------------------------------------
def load_thresholds(path=None):
    return json.loads(pathlib.Path(path or THRESHOLDS_PATH).read_text())


def _common():
    return load_thresholds()["common"]


# --- readers ------------------------------------------------------------------------------------------------------------------
def read_pfm(path):
    """float32 (H, W, 3), top row first (the file stores the bottom row first)."""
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


def read_ply(path):
    """(float64 positions (n, 3), int64 faces (m, 3)) of a binary little-endian triangle PLY (mesh version 1 or 2)."""
    raw = pathlib.Path(path).read_bytes()
    marker = b"end_header\n"
    if marker not in raw:
        raise ReferenceRefused(f"{path}: no PLY header")
    end = raw.index(marker) + len(marker)
    header = raw[:end].decode().splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ReferenceRefused(f"{path}: only binary little-endian PLY files are read")
    count = int(next(line.split()[2] for line in header if line.startswith("element vertex")))
    faces = int(next(line.split()[2] for line in header if line.startswith("element face")))
    names = [line.split()[2] for line in header if line.startswith("property float")]
    vertices = np.frombuffer(raw, dtype=np.dtype([(n, "<f4") for n in names]), count=count, offset=end)
    table = np.frombuffer(raw, dtype=np.dtype([("n", "u1"), ("i", "<u4", 3)]), count=faces, offset=end + vertices.nbytes)
    if (table["n"] != 3).any():
        raise ReferenceRefused(f"{path}: only triangle faces are read")
    positions = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1).astype(np.float64)
    return positions, table["i"].astype(np.int64)


def read_snapshot(path):
    """The snapshot dictionary: root, camera, materials, instances, meshes (positions, faces), mesh_files, mesh_version, scene_sha256."""
    if isinstance(path, dict):
        return path
    root = pathlib.Path(path)
    manifest = root / "scene.json"
    if not manifest.is_file():
        raise ReferenceRefused(f"{root}: no scene.json")
    raw = manifest.read_bytes()
    data = json.loads(raw)
    if data.get("schema") != 1:
        raise ReferenceRefused(f"{manifest}: schema {data.get('schema')!r}, only 1 is read")
    if data.get("linear") is not True:
        raise ReferenceRefused(f"{manifest}: the snapshot is not linear")
    camera = data.get("camera") or {}
    if camera.get("projection") != "perspective_reverse_z_infinite":
        raise ReferenceRefused(f"{manifest}: projection {camera.get('projection')!r} is not perspective_reverse_z_infinite")
    if any(float(v) != 0.0 for v in camera.get("jitter_pixels", [0.0, 0.0])):
        raise ReferenceRefused(f"{manifest}: a jittered camera is refused")
    if data.get("mesh_version") not in (1, 2):
        raise ReferenceRefused(f"{manifest}: mesh_version {data.get('mesh_version')!r}, only 1 and 2 are read")
    for instance in data.get("instances", []):
        w = instance["world"]
        if len(w) != 16 or w[3] != 0 or w[7] != 0 or w[11] != 0 or w[15] != 1:
            raise ReferenceRefused(f"{manifest}: instance slot {instance.get('slot')} has a non-affine world matrix")
    files = list(data.get("meshes", []))
    return {"root": root, "camera": camera, "materials": data.get("materials", []), "instances": data.get("instances", []),
            "meshes": [read_ply(root / name) for name in files], "mesh_files": files, "mesh_version": data["mesh_version"],
            "scene_sha256": hashlib.sha256(raw).hexdigest()}


# --- camera -------------------------------------------------------------------------------------------------------------------
def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _basis(camera):
    f = _unit(camera["direction"])
    r = _unit(np.cross(f, np.asarray(camera["up"], dtype=np.float64)))
    u = np.cross(r, f)
    scale = camera["height"] / (2.0 * math.tan(camera["fov_y_radians"] / 2.0))
    return f, r, u, scale


def pixel_directions(camera):
    """float64 (H, W, 3): the un-normalised ray directions through the pixel centres (row 0 = top)."""
    f, r, u, scale = _basis(camera)
    w, h = int(camera["width"]), int(camera["height"])
    x = (np.arange(w) + 0.5 - w / 2.0) / scale
    y = (h / 2.0 - np.arange(h) - 0.5) / scale
    return f[None, None, :] + x[None, :, None] * r[None, None, :] + y[:, None, None] * u[None, None, :]


# --- hits ---------------------------------------------------------------------------------------------------------------------
def _triangle_hits(wv, tri, mirrored, double_sided, ctx):
    """(pixel index, t) of the hits of one world-space triangle (corner indices `tri`)."""
    w, h, near, pos, f, r, u, scale, xs, ys = ctx
    v0, v1, v2 = wv[tri[0]], wv[tri[1]], wv[tri[2]]
    e1, e2, tvec = v1 - v0, v2 - v0, pos - v0
    x0, x1, y0, y1 = 0, w, 0, h
    q = np.stack([v0, v1, v2]) - pos
    zc = q @ f
    if (zc > near).all():
        sx = w / 2.0 + scale * (q @ r) / zc
        sy = h / 2.0 - scale * (q @ u) / zc
        x0, x1 = max(0, int(math.floor(sx.min() - 1.0))), min(w, int(math.ceil(sx.max() + 1.0)) + 1)
        y0, y1 = max(0, int(math.floor(sy.min() - 1.0))), min(h, int(math.ceil(sy.max() + 1.0)) + 1)
        if x0 >= x1 or y0 >= y1:
            return None
    b, a, c = np.cross(e2, e1), np.cross(e2, tvec), np.cross(tvec, e1)
    xr, yr = xs[None, x0:x1], ys[y0:y1, None]

    def dot(vec):
        return float(f @ vec) + xr * float(r @ vec) + yr * float(u @ vec)

    with np.errstate(divide="ignore", invalid="ignore"):
        det = dot(b)
        bu, bv, t = dot(a) / det, dot(c) / det, float(e2 @ c) / det
        eps = BARYCENTRIC_EPSILON
        ok = (det != 0) & (bu >= -eps) & (bv >= -eps) & (bu + bv <= 1.0 + eps) & (t > near)
        if not double_sided:
            ok &= (det > 0) != mirrored  # det > 0 = the world winding faces the ray
    yy, xx = np.nonzero(ok)
    if yy.size == 0:
        return None
    return ((y0 + yy) * w + (x0 + xx)).astype(np.int64), t[yy, xx]


# --- edge guard ---------------------------------------------------------------------------------------------------------------
def _clip_segment(a, b, xmin, ymin, xmax, ymax):
    d = b - a
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], a[0] - xmin), (d[0], xmax - a[0]), (-d[1], a[1] - ymin), (d[1], ymax - a[1])):
        if p == 0:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    if t0 > t1:
        return None
    return a + t0 * d, a + t1 * d


def _edge_closest_centre(p, q, ctx):
    """(distance, i, j) of the pixel centre nearest to the projected segment, None when it stays off the image."""
    w, h, near, pos, f, r, u, scale, _, _ = ctx
    zp, zq = float((p - pos) @ f), float((q - pos) @ f)
    if zp < near and zq < near:
        return None
    if zp < near:
        p, zp = p + (q - p) * ((near - zp) / (zq - zp)), near
    elif zq < near:
        q, zq = q + (p - q) * ((near - zq) / (zp - zq)), near

    def project(x, z):
        v = x - pos
        return np.array([w / 2.0 + scale * float(v @ r) / z, h / 2.0 - scale * float(v @ u) / z])

    clipped = _clip_segment(project(p, zp), project(q, zq), -1.0, -1.0, w + 1.0, h + 1.0)
    if clipped is None:
        return None
    a, b = clipped
    e = b - a
    length2 = float(e @ e)
    n = int(math.ceil(max(abs(e[0]), abs(e[1])))) + 1
    s = np.linspace(0.0, 1.0, n + 1)
    px, py = a[0] + s * e[0], a[1] + s * e[1]
    di = np.array([-1, 0, 1])
    ii = np.rint(px - 0.5).astype(np.int64)[:, None, None] + di[None, :, None]
    jj = np.rint(py - 0.5).astype(np.int64)[:, None, None] + di[None, None, :]
    ii, jj = np.broadcast_arrays(ii, jj)
    cx, cy = ii + 0.5, jj + 0.5
    sp = np.clip(((cx - a[0]) * e[0] + (cy - a[1]) * e[1]) / length2, 0.0, 1.0) if length2 > 0 else np.zeros(cx.shape)
    dist = np.hypot(cx - (a[0] + sp * e[0]), cy - (a[1] + sp * e[1]))
    dist = np.where((ii >= 0) & (ii < w) & (jj >= 0) & (jj < h), dist, np.inf)
    k = int(np.argmin(dist))
    return float(dist.flat[k]), int(ii.flat[k]), int(jj.flat[k])


def _guard_instance(slot, positions, faces, matrix, ctx):
    wv = positions @ matrix[:3, :3].T + matrix[:3, 3]
    edges = {}
    for ti, tri in enumerate(faces):
        for p, q in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges.setdefault((min(p, q), max(p, q)), []).append(ti)
    normals = np.cross(positions[faces[:, 1]] - positions[faces[:, 0]], positions[faces[:, 2]] - positions[faces[:, 0]])
    for (p, q), tris in sorted(edges.items()):
        if len(tris) == 2:
            n1, n2 = normals[tris[0]], normals[tris[1]]
            if np.linalg.norm(np.cross(n1, n2)) <= 1e-9 * np.linalg.norm(n1) * np.linalg.norm(n2) and float(n1 @ n2) > 0:
                continue  # an internal edge of coplanar triangles (the unit quad's diagonal)
        found = _edge_closest_centre(wv[p], wv[q], ctx)
        if found is not None and found[0] < EDGE_GUARD_PX:
            raise ReferenceRefused(f"edge guard: slot {slot}, triangle {tris[0]}: the centre of pixel ({found[1]}, {found[2]}) is "
                                   f"{found[0]:.5f} px from an edge of a blended instance (limit {EDGE_GUARD_PX} px)")


def _edge_band_centres(p, q, ctx):
    """F16 ticket 19 (brief 19b): (i, j) of the pixel centres closer than EDGE_GUARD_PX to the projected segment p-q -- the sampling of
    _edge_closest_centre with every qualifying sample kept instead of the nearest; empty arrays when the segment stays off the image."""
    w, h, near, pos, f, r, u, scale, _, _ = ctx
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    zp, zq = float((p - pos) @ f), float((q - pos) @ f)
    if zp < near and zq < near:
        return empty
    if zp < near:
        p, zp = p + (q - p) * ((near - zp) / (zq - zp)), near
    elif zq < near:
        q, zq = q + (p - q) * ((near - zq) / (zp - zq)), near

    def project(x, z):
        v = x - pos
        return np.array([w / 2.0 + scale * float(v @ r) / z, h / 2.0 - scale * float(v @ u) / z])

    clipped = _clip_segment(project(p, zp), project(q, zq), -1.0, -1.0, w + 1.0, h + 1.0)
    if clipped is None:
        return empty
    a, b = clipped
    e = b - a
    length2 = float(e @ e)
    n = int(math.ceil(max(abs(e[0]), abs(e[1])))) + 1
    s = np.linspace(0.0, 1.0, n + 1)
    px, py = a[0] + s * e[0], a[1] + s * e[1]
    di = np.array([-1, 0, 1])
    ii = np.rint(px - 0.5).astype(np.int64)[:, None, None] + di[None, :, None]
    jj = np.rint(py - 0.5).astype(np.int64)[:, None, None] + di[None, None, :]
    ii, jj = np.broadcast_arrays(ii, jj)
    cx, cy = ii + 0.5, jj + 0.5
    sp = np.clip(((cx - a[0]) * e[0] + (cy - a[1]) * e[1]) / length2, 0.0, 1.0) if length2 > 0 else np.zeros(cx.shape)
    dist = np.hypot(cx - (a[0] + sp * e[0]), cy - (a[1] + sp * e[1]))
    keep = (ii >= 0) & (ii < w) & (jj >= 0) & (jj < h) & (dist < EDGE_GUARD_PX)
    return ii[keep], jj[keep]


def edge_band(snapshot):
    """F16 ticket 19 (brief 19b): bool (H, W), True where a pixel centre lies closer than EDGE_GUARD_PX to an edge of a visible blended
    instance -- exactly the centres the edge guard of analyse() refuses (internal edges of coplanar triangles excluded, as
    _guard_instance).  The cull keys of tools/f16_keys/19.py exclude these pixels from their domain instead of refusing the snapshot."""
    snap = read_snapshot(snapshot)
    camera = snap["camera"]
    w, h = int(camera["width"]), int(camera["height"])
    f, r, u, scale = _basis(camera)
    pos = np.asarray(camera["position"], dtype=np.float64)
    xs = (np.arange(w) + 0.5 - w / 2.0) / scale
    ys = (h / 2.0 - np.arange(h) - 0.5) / scale
    ctx = (w, h, float(camera["near"]), pos, f, r, u, scale, xs, ys)
    band = np.zeros((h, w), dtype=bool)
    for instance in sorted((i for i in snap["instances"] if int(i["flags"]) & INSTANCE_VISIBLE), key=lambda i: int(i["slot"])):
        if not int(_material_of(snap, instance)["flags"]) & MATERIAL_BLEND:
            continue
        matrix = np.array(instance["world"], dtype=np.float64).reshape(4, 4, order="F")
        positions, faces = snap["meshes"][int(instance["mesh"])]
        wv = positions @ matrix[:3, :3].T + matrix[:3, 3]
        edges = {}
        for ti, tri in enumerate(faces):
            for p, q in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                edges.setdefault((min(p, q), max(p, q)), []).append(ti)
        normals = np.cross(positions[faces[:, 1]] - positions[faces[:, 0]], positions[faces[:, 2]] - positions[faces[:, 0]])
        for (p, q), tris in sorted(edges.items()):
            if len(tris) == 2:
                n1, n2 = normals[tris[0]], normals[tris[1]]
                if np.linalg.norm(np.cross(n1, n2)) <= 1e-9 * np.linalg.norm(n1) * np.linalg.norm(n2) and float(n1 @ n2) > 0:
                    continue  # an internal edge of coplanar triangles (the unit quad's diagonal)
            ii, jj = _edge_band_centres(wv[p], wv[q], ctx)
            band[jj, ii] = True
    return band


# --- analysis -----------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Analysis:
    snapshot: dict
    width: int
    height: int
    rows: int
    count: np.ndarray
    tie: np.ndarray
    exact_tie: np.ndarray
    tie_fragments: np.ndarray
    tie_opaque_front: np.ndarray
    tie_opaque_behind: np.ndarray
    opaque_depth: np.ndarray
    blended: list
    summary: dict
    table: dict

    @property
    def fragments(self):
        """The fragment table in composite order (per pixel far to near)."""
        return fragment_order(self, "sorted")


def _material_of(snapshot, instance):
    index = int(instance["material"])
    if not 0 <= index < len(snapshot["materials"]):
        raise ReferenceRefused(f"instance slot {instance['slot']}: material {index} is not in the snapshot")
    return snapshot["materials"][index]


def _dedupe(pix, t, n_pixels):
    """Keep mask over one instance's hits: of the hits at one pixel within DUPLICATE_HIT_RELATIVE only the lowest triangle stays."""
    keep = np.ones(pix.size, dtype=bool)
    multi = np.flatnonzero(np.bincount(pix, minlength=n_pixels)[pix] > 1)
    if multi.size == 0:
        return keep
    order = multi[np.argsort(pix[multi], kind="stable")]  # hits are in triangle order: stable keeps it within a pixel
    p, tt = pix[order], t[order]
    drop = np.zeros(order.size, dtype=bool)
    k = 1
    while k < order.size:
        same = p[k:] == p[:-k]
        if not same.any():
            break
        close = np.abs(tt[k:] - tt[:-k]) <= DUPLICATE_HIT_RELATIVE * np.maximum(tt[k:], tt[:-k])
        drop[k:] |= same & close
        k += 1
    keep[order[drop]] = False
    return keep


def analyse(snapshot, rows=DEFAULT_ROWS, allow_lit=False, edge_guard=True):
    snap = read_snapshot(snapshot)
    common = _common()
    rho = float(common["tie_band_relative"])
    camera = snap["camera"]
    w, h = int(camera["width"]), int(camera["height"])
    n_pixels = w * h
    near = float(camera["near"])
    f, r, u, scale = _basis(camera)
    pos = np.asarray(camera["position"], dtype=np.float64)
    xs = (np.arange(w) + 0.5 - w / 2.0) / scale
    ys = (h / 2.0 - np.arange(h) - 0.5) / scale
    ctx = (w, h, near, pos, f, r, u, scale, xs, ys)

    opaque_list, blended_list = [], []
    for instance in sorted((i for i in snap["instances"] if int(i["flags"]) & INSTANCE_VISIBLE), key=lambda i: int(i["slot"])):
        mat = _material_of(snap, instance)
        flags = int(mat["flags"])
        matrix = np.array(instance["world"], dtype=np.float64).reshape(4, 4, order="F")
        entry = {"slot": int(instance["slot"]), "matrix": matrix, "mesh": int(instance["mesh"]), "double_sided": bool(flags & MATERIAL_DOUBLE_SIDED),
                 "mirrored": bool(np.linalg.det(matrix[:3, :3]) < 0.0)}
        if flags & MATERIAL_BLEND:
            textures = [int(x) for x in mat.get("textures", [NO_TEXTURE] * 5)]
            if not allow_lit:
                if not flags & MATERIAL_UNLIT:
                    raise ReferenceRefused(f"lit blended material (slot {entry['slot']}): lighting belongs to the LIT gates")
                if any(x != NO_TEXTURE for x in textures):
                    raise ReferenceRefused(f"textured blended material (slot {entry['slot']})")
                if float(mat["alpha_cutoff"]) != 0.0:
                    raise ReferenceRefused(f"blended material with an alpha cut-off (slot {entry['slot']})")
                if any(float(x) != 0.0 for x in mat["base"][:3]):
                    raise ReferenceRefused(f"blended material that is not a lowered unlit record (slot {entry['slot']}: base rgb is not 0)")
            entry["colour"] = np.array(mat["emissive"] if flags & MATERIAL_UNLIT else mat["base"][:3], dtype=np.float64)
            entry["alpha"] = float(mat["base"][3])
            blended_list.append(entry)
        else:
            if float(mat["alpha_cutoff"]) > 0.0:
                raise ReferenceRefused(f"masked opaque material (slot {entry['slot']}): alpha coverage is not modelled")
            opaque_list.append(entry)

    def world_vertices(entry):
        positions, faces = snap["meshes"][entry["mesh"]]
        return positions, faces, positions @ entry["matrix"][:3, :3].T + entry["matrix"][:3, 3]

    opq = np.full(n_pixels, np.inf)
    for entry in opaque_list:
        _, faces, wv = world_vertices(entry)
        for tri in faces:
            hit = _triangle_hits(wv, tri, entry["mirrored"], entry["double_sided"], ctx)
            if hit is not None:
                opq[hit[0]] = np.minimum(opq[hit[0]], hit[1])  # one hit per pixel per triangle: the indices are unique

    tie_front = np.zeros(n_pixels, dtype=bool)
    tie_behind = np.zeros(n_pixels, dtype=bool)
    parts = {"pix": [], "t": [], "slot": [], "tri": [], "inst": []}
    for index, entry in enumerate(blended_list):
        positions, faces, wv = world_vertices(entry)
        if edge_guard:
            _guard_instance(entry["slot"], positions, faces, entry["matrix"], ctx)
        pix_l, t_l, tri_l = [], [], []
        for ti, tri in enumerate(faces):
            hit = _triangle_hits(wv, tri, entry["mirrored"], entry["double_sided"], ctx)
            if hit is not None:
                pix_l.append(hit[0])
                t_l.append(hit[1])
                tri_l.append(np.full(hit[0].size, ti, dtype=np.int64))
        if not pix_l:
            continue
        pix, t, tri = np.concatenate(pix_l), np.concatenate(t_l), np.concatenate(tri_l)
        keep = _dedupe(pix, t, n_pixels)
        pix, t, tri = pix[keep], t[keep], tri[keep]
        depth = opq[pix]
        finite = np.isfinite(depth)
        near_opaque = finite & (np.abs(t - depth) <= rho * np.maximum(t, depth))
        kept = t < depth
        tie_front[pix[kept & near_opaque]] = True
        tie_behind[pix[~kept & near_opaque]] = True
        pix, t, tri = pix[kept], t[kept], tri[kept]
        parts["pix"].append(pix.astype(np.int32))
        parts["t"].append(t)
        parts["tri"].append(tri.astype(np.int32))
        parts["slot"].append(np.full(pix.size, entry["slot"], dtype=np.int32))
        parts["inst"].append(np.full(pix.size, index, dtype=np.int32))
    empty = {"pix": np.int32, "t": np.float64, "slot": np.int32, "tri": np.int32, "inst": np.int32}
    table = {k: (np.concatenate(v) if v else np.zeros(0, dtype=empty[k])) for k, v in parts.items()}
    table["colours"] = np.array([e["colour"] for e in blended_list], dtype=np.float64).reshape(-1, 3)
    table["alphas"] = np.array([e["alpha"] for e in blended_list], dtype=np.float64)
    pix, t = table["pix"], table["t"]
    count = np.bincount(pix, minlength=n_pixels)
    od1 = np.argsort(-t, kind="stable")
    od = od1[np.argsort(pix[od1], kind="stable")]
    table["depth_order"] = od
    table["submission_order"] = np.argsort(pix, kind="stable")
    ps, ts = pix[od], t[od]
    adjacent = ps[1:] == ps[:-1]
    gap, top = np.abs(ts[1:] - ts[:-1]), np.maximum(ts[1:], ts[:-1])
    tie_frag = np.zeros(n_pixels, dtype=bool)
    exact = np.zeros(n_pixels, dtype=bool)
    tie_frag[ps[1:][adjacent & (gap <= rho * top)]] = True
    exact[ps[1:][adjacent & (gap <= EXACT_TIE_RELATIVE * top)]] = True
    tie = tie_frag | tie_front

    def image(mask):
        return mask.reshape(h, w)

    count2 = count.astype(np.uint16).reshape(h, w)
    covered = int((count > 0).sum())
    maximum = int(count.max()) if n_pixels else 0
    histogram = np.bincount(count, minlength=maximum + 1)
    tie_pixels = int(tie.sum())
    summary = {"scene_sha256": snap["scene_sha256"], "width": w, "height": h, "rows": int(rows), "blended_instances": len(blended_list),
               "opaque_instances": len(opaque_list), "covered_pixels": covered,
               "fragment_histogram": {str(k): int(v) for k, v in enumerate(histogram)}, "max_fragments": maximum,
               "pixels_above_rows": int((count > rows).sum()), "overflow_pixels": int(((count > rows) & ~tie).sum()),
               "tie_pixels": tie_pixels, "tie_pixels_fragments": int(tie_frag.sum()), "tie_pixels_opaque_front": int(tie_front.sum()),
               "tie_pixels_opaque_behind": int(tie_behind.sum()), "exact_tie_pixels": int(exact.sum()),
               "excluded_fraction": (tie_pixels / covered) if covered else 0.0,
               "constants": {"tie_band_relative": rho, "roi_min_fraction": float(common["roi_min_fraction"]),
                             "floor_fraction": float(common["floor_fraction"]), "exact_tie_relative": EXACT_TIE_RELATIVE,
                             "edge_guard_px": EDGE_GUARD_PX, "barycentric_epsilon": BARYCENTRIC_EPSILON,
                             "duplicate_hit_relative": DUPLICATE_HIT_RELATIVE, "rows": int(rows)}}
    blended_info = [{"slot": e["slot"], "colour": [float(x) for x in e["colour"]], "alpha": e["alpha"]} for e in blended_list]
    return Analysis(snap, w, h, int(rows), count2, image(tie), image(exact), image(tie_frag), image(tie_front), image(tie_behind),
                    opq.reshape(h, w), blended_info, summary, table)


def fragment_order(analysis, mode):
    """The fragment table (pix, t, slot, tri) in the order `mode` composites it: `sorted` (per pixel far to near, ties by slot then
    triangle) or `submission-order` (per pixel by slot, then triangle)."""
    tab = analysis.table
    if mode == "sorted":
        order = tab["depth_order"]
    elif mode == "submission-order":
        order = tab["submission_order"]
    else:
        raise ReferenceRefused(f"no fragment order named {mode!r}")
    return {k: tab[k][order] for k in ("pix", "t", "slot", "tri")}


# --- composite ----------------------------------------------------------------------------------------------------------------
def _check_background(analysis, background):
    if isinstance(background, (str, pathlib.Path)):
        background = read_pfm(background)
    background = np.asarray(background, dtype=np.float32)
    if background.shape != (analysis.height, analysis.width, 3):
        raise ReferenceRefused(f"background is {background.shape[1]}x{background.shape[0]}, the snapshot camera is {analysis.width}x{analysis.height}")
    return background


def composite(analysis, background, mode="sorted"):
    background = _check_background(analysis, background)
    tab = analysis.table
    order = tab["submission_order"] if mode == "submission-order" else tab["depth_order"]
    if mode not in ("sorted",) + IMAGE_CONTROLS:
        raise ReferenceRefused(f"no composite named {mode!r}")
    if mode == "absorber-skipped":
        absorbers = [b["slot"] for b in analysis.blended if not any(b["colour"])]
        if not absorbers:
            raise ReferenceRefused("absorber-skipped: no blended instance has colour (0, 0, 0)")
        order = order[tab["slot"][order] != min(absorbers)]
    n_pixels = analysis.width * analysis.height
    pix = tab["pix"][order].astype(np.int64)
    counts = np.bincount(pix, minlength=n_pixels)
    rank = np.arange(order.size) - (np.cumsum(counts) - counts)[pix]
    if mode == "farthest-wins":
        rank = counts[pix] - 1 - rank  # near to far: the last one composited is the farthest
    inst = tab["inst"][order]
    colour = tab["colours"][inst]
    alpha = np.ones(order.size) if mode in ("alpha-one", "farthest-wins") else tab["alphas"][inst]
    result = background.reshape(-1, 3).astype(np.float64)
    for k in range(int(counts.max()) if order.size else 0):
        sel = np.flatnonzero(rank == k)
        p, a, c = pix[sel], alpha[sel][:, None], colour[sel]
        result[p] = (c if mode == "not-premultiplied" else a * c) + (1.0 - a) * result[p]
    return result.reshape(analysis.height, analysis.width, 3).astype(np.float32)


@dataclasses.dataclass
class BlendResult:
    analysis: Analysis
    image: np.ndarray
    controls: dict
    controls_numbers: dict
    summary: dict


def blend(snapshot, background, rows=DEFAULT_ROWS, controls=(), edge_guard=True):
    snap = read_snapshot(snapshot)
    analysis = analyse(snap, rows, edge_guard=edge_guard)
    background = _check_background(analysis, background)
    image = composite(analysis, background, "sorted")
    images, numbers, listed = {}, {}, {}
    for name in controls:
        if name in NUMBER_CONTROLS:
            numbers[name] = int(((analysis.count > rows - 1) & ~analysis.tie).sum())
            listed[name] = {"overflow_pixels": numbers[name]}
        elif name in IMAGE_CONTROLS:
            images[name] = composite(analysis, background, name)
            listed[name] = {"file": f"control-{name}.pfm"}
        else:
            raise ReferenceRefused(f"unknown control {name!r}")
    summary = dict(analysis.summary)
    summary.update(snapshot=str(pathlib.Path(snap["root"]).resolve()), background_sha256=hashlib.sha256(background.tobytes()).hexdigest(), controls=listed)
    return BlendResult(analysis, image, images, numbers, summary)


def write_blend(result, out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_pfm(out / "reference.pfm", result.image)
    np.save(out / "count.npy", result.analysis.count)
    np.save(out / "tie.npy", result.analysis.tie)
    np.save(out / "exact_tie.npy", result.analysis.exact_tie)
    for name, image in result.controls.items():
        write_pfm(out / f"control-{name}.pfm", image)
    (out / "summary.json").write_text(json.dumps(result.summary, indent=2, sort_keys=True) + "\n")


# --- metrics ------------------------------------------------------------------------------------------------------------------
def luminance(image):
    return np.asarray(image, dtype=np.float64) @ np.array(LUMA)


def relative_error(candidate, reference, roi, floor_fraction):
    """(e per ROI pixel, floor): e = |Yc - Yr| / max(Yr, floor_fraction * mean_ROI(Yr), tiny) on Rec. 709 linear luminance."""
    roi = np.asarray(roi, dtype=bool)
    yc, yr = luminance(candidate)[roi], luminance(reference)[roi]
    floor = float(floor_fraction * yr.mean()) if yr.size else 0.0
    return np.abs(yc - yr) / np.maximum(np.maximum(yr, floor), 1e-30), floor


def ulp_distance(a, b):
    def ordered(x):
        i = np.asarray(x, dtype=np.float32).view(np.int32).astype(np.int64)
        return np.where(i < 0, -(2 ** 31) - i, i)

    return np.abs(ordered(a) - ordered(b))


# --- validity -----------------------------------------------------------------------------------------------------------------
def _sha_file(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _same_but_bit_4(a, b):
    """ReferenceRefused unless two snapshots are equal modulo MATERIAL_FLAG_BLEND (camera, instances, materials, mesh files)."""
    for key in CAMERA_KEYS:
        if a["camera"].get(key) != b["camera"].get(key):
            raise ReferenceRefused(f"opaque snapshot differs in camera {key}")

    def instances(s):
        return [(int(i["slot"]), int(i["mesh"]), int(i["material"]), list(i["world"]), int(i["flags"]) & 9)
                for i in sorted(s["instances"], key=lambda i: int(i["slot"]))]

    if instances(a) != instances(b):
        raise ReferenceRefused("opaque snapshot differs in its instances (slot, mesh, material, world, flags & 9)")
    ma, mb = a["materials"], b["materials"]
    if len(ma) != len(mb):
        raise ReferenceRefused("opaque snapshot has another number of materials")
    for k, (x, y) in enumerate(zip(ma, mb)):
        same = all(x[n] == y[n] for n in ("base", "emissive", "alpha_cutoff", "textures"))
        if not same or (int(x["flags"]) & ~MATERIAL_BLEND) != (int(y["flags"]) & ~MATERIAL_BLEND):
            raise ReferenceRefused(f"opaque snapshot differs in material {k} (more than bit 4)")
    shas = lambda s: [_sha_file(s["root"] / n) for n in s["mesh_files"]]  # noqa: E731
    if shas(a) != shas(b):
        raise ReferenceRefused("opaque snapshot differs in a mesh file")


def validity(ref_dir, opaque, opaque_snapshot=None):
    """Decision 12's validity check: the alpha-one image equals the engine's opaque render on every ROI pixel (ROI = not the tie band),
    with the farthest-wins control.  Writes REFDIR/validity.json; the dictionary carries `exit_code` (0 met, 1 failed, 3 control)."""
    d = pathlib.Path(ref_dir)
    try:
        summary = json.loads((d / "summary.json").read_text())
        alpha_one, farthest = read_pfm(d / "control-alpha-one.pfm"), read_pfm(d / "control-farthest-wins.pfm")
        tie = np.load(d / "tie.npy")
    except OSError as error:
        raise ReferenceRefused(f"{d}: run `blend --controls alpha-one farthest-wins` first ({error})") from error
    opaque_image = read_pfm(opaque)
    if opaque_image.shape != alpha_one.shape:
        raise ReferenceRefused("the opaque image and the reference differ in size")
    document = {}
    if opaque_snapshot is not None:
        other = read_snapshot(opaque_snapshot)
        _same_but_bit_4(read_snapshot(summary["snapshot"]), other)
        document["opaque_scene_sha256"] = other["scene_sha256"]
    bits = lambda x: x.view(np.uint32)  # noqa: E731
    differs = lambda x, y: (bits(x) != bits(y)).any(axis=2)  # noqa: E731
    roi = ~tie
    total = roi.size
    wrong = roi & differs(alpha_one, opaque_image)
    s_mask = roi & differs(farthest, alpha_one)
    control_ok = bool(s_mask.any() and differs(farthest, opaque_image)[s_mask].all())
    min_fraction = float(_common()["roi_min_fraction"])
    met = int(wrong.sum()) == 0 and roi.sum() / total >= min_fraction
    first = [{"pixel": [int(x), int(y)], "alpha_one": [float(v) for v in alpha_one[y, x]], "opaque": [float(v) for v in opaque_image[y, x]]}
             for y, x in zip(*np.nonzero(wrong))][:10]
    code = 0 if (control_ok and met) else (3 if not control_ok else 1)
    document.update({"roi_pixels": int(roi.sum()), "excluded_pixels": int(tie.sum()), "roi_fraction": float(roi.sum() / total),
                     "excluded_fraction": float(tie.sum() / total), "differing_pixels": int(wrong.sum()), "first_differing": first,
                     "control_pixels": int(s_mask.sum()), "control_fails_gate": control_ok, "met": bool(met and control_ok), "exit_code": code,
                     "scene_sha256": summary["scene_sha256"], "alpha_one_sha256": _sha_file(d / "control-alpha-one.pfm"),
                     "farthest_wins_sha256": _sha_file(d / "control-farthest-wins.pfm"), "opaque_sha256": _sha_file(opaque)})
    (d / "validity.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return document


# --- decal reference (ticket 38b1, brief 38b3) --------------------------------------------------------------------------------------
# Self-contained: none of the functions above is called (directive N17).  Model constants of the ticket, not gate thresholds.
DECAL_RIG_NAMES = ("footprint", "footprint-half", "footprint-away")
DECAL_STAGE = {"albedo": 0.5, "roughness": 0.8, "metallic": 0.0, "occlusion": 1.0}
DECAL_FLOOR_X, DECAL_FLOOR_Z = (-4.0, 4.0), (-4.0, 4.0)
DECAL_WALL_Z, DECAL_WALL_X, DECAL_WALL_Y = -2.0, (-4.0, 4.0), (0.0, 4.0)
DECAL_ROUGHNESS_MIN = 0.04
DECAL_ALL_CHANNELS = ("colour", "roughness", "metallic", "occlusion")
DECAL_TABLE = (  # D1, D2, D3 of the ticket's `decal-footprint` rig; rotation = (R_y degrees, R_x degrees), R = R_y R_x
    {"centre": (0.3, 0.0, 0.4), "size": (1.5, 1.0, 0.6), "rotation": (25.0, -90.0), "colour": (0.1, 0.6, 0.9), "roughness": 0.2,
     "metallic": 1.0, "occlusion": 0.5, "channels": DECAL_ALL_CHANNELS},
    {"centre": (-1.5, 1.5, -2.0), "size": (1.0, 1.0, 0.4), "rotation": (0.0, 0.0), "colour": (0.9, 0.8, 0.1), "channels": ("colour",)},
    {"centre": (2.0, 0.2, -1.9), "size": (1.0, 1.0, 1.0), "rotation": (0.0, -45.0), "colour": (0.7, 0.1, 0.7), "channels": ("colour",)},
)
DECAL_RIGS = {"footprint": (1.0, (0.0, 0.0, 0.0)), "footprint-half": (0.5, (0.0, 0.0, 0.0)), "footprint-away": (1.0, (0.0, -50.0, 0.0))}


def decal_rig(rig, scale=1.0):
    """The decals of a rig: dicts with centre, rotation matrix, full extent (size x scale), opacity, colour and the other parameters."""
    if rig in DECAL_ORDER_RIGS:  # ticket 41 (brief 41b)
        return _decal_order_rig(rig, scale)  # ticket 41 (brief 41b)
    if rig not in DECAL_RIGS:
        raise ReferenceRefused(f"unknown decal rig {rig!r} (one of {', '.join(DECAL_RIG_NAMES)})")
    opacity, offset = DECAL_RIGS[rig]
    decals = []
    for row in DECAL_TABLE:
        cy, sy = math.cos(math.radians(row["rotation"][0])), math.sin(math.radians(row["rotation"][0]))
        cx, sx = math.cos(math.radians(row["rotation"][1])), math.sin(math.radians(row["rotation"][1]))
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
        decals.append(dict(row, centre=np.array(row["centre"]) + np.array(offset), rotation=ry @ rx,
                           extent=np.array(row["size"]) * float(scale), opacity=opacity))
    return decals


def decal_read_camera(snapshot):
    """The pinhole camera of `SNAPSHOT/scene.json`; a jitter or another projection is refused."""
    manifest = pathlib.Path(snapshot) / "scene.json"
    if not manifest.is_file():
        raise ReferenceRefused(f"{snapshot}: no scene.json")
    data = json.loads(manifest.read_text())
    if data.get("schema") != 1 or data.get("linear") is not True:
        raise ReferenceRefused(f"{manifest}: schema {data.get('schema')!r} / linear {data.get('linear')!r}, only schema 1 linear is read")
    camera = data.get("camera") or {}
    if camera.get("projection") != "perspective_reverse_z_infinite":
        raise ReferenceRefused(f"{manifest}: projection {camera.get('projection')!r} is not perspective_reverse_z_infinite")
    if any(float(v) != 0.0 for v in camera.get("jitter_pixels", [0.0, 0.0])):
        raise ReferenceRefused(f"{manifest}: a jittered camera is refused")
    missing = [k for k in ("position", "direction", "up", "fov_y_radians", "near", "width", "height") if k not in camera]
    if missing:
        raise ReferenceRefused(f"{manifest}: camera lacks {missing}")
    return camera


def _decal_basis(camera):
    f = np.asarray(camera["direction"], dtype=np.float64)
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.asarray(camera["up"], dtype=np.float64))
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    return f, r, u, camera["height"] / (2.0 * math.tan(camera["fov_y_radians"] / 2.0))


def _decal_hits(camera):
    """(plane (H, W) int: -1 none, 0 floor, 1 wall; world point (H, W, 3)) of the nearest hit with t > near, one ray per pixel centre."""
    f, r, u, scale = _decal_basis(camera)
    w, h = int(camera["width"]), int(camera["height"])
    x = (np.arange(w) + 0.5 - w / 2.0) / scale
    y = (h / 2.0 - np.arange(h) - 0.5) / scale
    d = f[None, None, :] + x[None, :, None] * r[None, None, :] + y[:, None, None] * u[None, None, :]
    e = np.asarray(camera["position"], dtype=np.float64)
    near = float(camera["near"])
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = -e[1] / d[..., 1]
        p_floor = e + t_floor[..., None] * d
        ok_floor = ((d[..., 1] != 0) & (t_floor > near) & (p_floor[..., 0] >= DECAL_FLOOR_X[0]) & (p_floor[..., 0] <= DECAL_FLOOR_X[1])
                    & (p_floor[..., 2] >= DECAL_FLOOR_Z[0]) & (p_floor[..., 2] <= DECAL_FLOOR_Z[1]))
        t_wall = (DECAL_WALL_Z - e[2]) / d[..., 2]
        p_wall = e + t_wall[..., None] * d
        ok_wall = ((d[..., 2] != 0) & (t_wall > near) & (p_wall[..., 0] >= DECAL_WALL_X[0]) & (p_wall[..., 0] <= DECAL_WALL_X[1])
                   & (p_wall[..., 1] >= DECAL_WALL_Y[0]) & (p_wall[..., 1] <= DECAL_WALL_Y[1]))
    tf = np.where(ok_floor, t_floor, np.inf)
    tw = np.where(ok_wall, t_wall, np.inf)
    plane = np.where(np.isinf(tf) & np.isinf(tw), -1, np.where(tf <= tw, 0, 1))
    point = np.where((plane == 0)[..., None], p_floor, p_wall)
    return plane, np.nan_to_num(point)


def decal_footprint_polygon(rig, decal, plane):
    """World-space vertices (n, 3) of the plane (0 floor, 1 wall: its VISIBLE rectangle, the wall hides the floor behind it) clipped to the
    box of decal `decal` of `rig` (Sutherland-Hodgman against the six faces); (0, 3) when the box does not touch it."""
    box = decal_rig(rig)[decal]
    if plane == 0:
        corners = [(DECAL_FLOOR_X[0], 0.0, DECAL_WALL_Z), (DECAL_FLOOR_X[1], 0.0, DECAL_WALL_Z), (DECAL_FLOOR_X[1], 0.0, DECAL_FLOOR_Z[1]),
                   (DECAL_FLOOR_X[0], 0.0, DECAL_FLOOR_Z[1])]
    else:
        corners = [(DECAL_WALL_X[0], DECAL_WALL_Y[0], DECAL_WALL_Z), (DECAL_WALL_X[1], DECAL_WALL_Y[0], DECAL_WALL_Z),
                   (DECAL_WALL_X[1], DECAL_WALL_Y[1], DECAL_WALL_Z), (DECAL_WALL_X[0], DECAL_WALL_Y[1], DECAL_WALL_Z)]
    points = [np.array(c, dtype=np.float64) for c in corners]
    for axis in range(3):
        for sign in (1.0, -1.0):
            def g(p):
                return sign * float((p - box["centre"]) @ box["rotation"][:, axis]) / box["extent"][axis] - 0.5
            clipped = []
            for i, cur in enumerate(points):
                prev = points[i - 1]
                gc, gp = g(cur), g(prev)
                if gc <= 0.0:
                    if gp > 0.0:
                        clipped.append(prev + (cur - prev) * (gp / (gp - gc)))
                    clipped.append(cur)
                elif gp <= 0.0:
                    clipped.append(prev + (cur - prev) * (gp / (gp - gc)))
            points = clipped
            if not points:
                return np.zeros((0, 3))
    return np.array(points).reshape(-1, 3)


def decal_reference(snapshot, rig, scale=1.0):
    """The expected guide images of a decal rig from the exported snapshot's camera (float64 arrays).

    Model: one ray per pixel centre, d = f + x r + y u with r = normalize(f x up), u = r x f, scale = height / (2 tan(fov_y / 2)),
    x = (i + 0.5 - w / 2) / scale, y = (h / 2 - j - 0.5) / scale, row 0 = top.  Planes: floor (y = 0, |x| <= 4, |z| <= 4) and wall
    (z = -2, |x| <= 4, 0 <= y <= 4), the nearest hit with t > near.  Decals D1-D3 of the rig typed in this file (box = centre + R diag(size)
    [-0.5, 0.5]^3, `scale` multiplies every half extent, inside test |local| <= 0.5 on the three axes), blended in table order per enabled
    channel p = p (1 - w) + d w with w = opacity, roughness then clamped to [0.04, 1] and metallic to [0, 1]; the stage values (albedo 0.5,
    roughness 0.8, metallic 0, occlusion 1) outside every box, zeros where a ray hits no plane.
    Returns albedo (H, W, 3), material (H, W, 3) = (roughness, metallic, occlusion), inside (bit k = decal k), plane (-1 none, 0 floor,
    1 wall) and band (1 where the 8-neighbourhood holds another (plane, inside) class: within one pixel of a footprint or plane boundary)."""
    if rig in DECAL_ATTACHED_RIG_NAMES:  # ticket 41 (brief 41b)
        return decal_attached_reference(snapshot, rig, scale)  # ticket 41 (brief 41b)
    camera = decal_read_camera(snapshot)
    decals = decal_rig(rig, scale)
    plane, point = _decal_hits(camera)
    hit = plane >= 0
    albedo = np.where(hit[..., None], DECAL_STAGE["albedo"], 0.0) * np.ones(3)
    material = np.where(hit[..., None], np.array([DECAL_STAGE["roughness"], DECAL_STAGE["metallic"], DECAL_STAGE["occlusion"]]), 0.0)
    inside = np.zeros(plane.shape, dtype=np.int64)
    for k, box in enumerate(decals):
        local = ((point - box["centre"]) @ box["rotation"]) / box["extent"]
        mask = hit & (np.abs(local) <= 0.5).all(axis=2)
        inside |= mask.astype(np.int64) << k
        w = box["opacity"]
        if "colour" in box["channels"]:
            albedo[mask] = albedo[mask] * (1.0 - w) + np.array(box["colour"]) * w
        for column, name in enumerate(("roughness", "metallic", "occlusion")):
            if name in box["channels"]:
                material[mask, column] = material[mask, column] * (1.0 - w) + box[name] * w
    covered = inside != 0
    material[..., 0] = np.where(covered, np.clip(material[..., 0], DECAL_ROUGHNESS_MIN, 1.0), material[..., 0])
    material[..., 1] = np.where(covered, np.clip(material[..., 1], 0.0, 1.0), material[..., 1])
    key = ((plane + 1) << 8) | inside
    padded = np.pad(key, 1, mode="edge")
    band = np.zeros(key.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                band |= padded[1 + dy:1 + dy + key.shape[0], 1 + dx:1 + dx + key.shape[1]] != key
    return {"albedo": albedo, "material": material, "inside": inside.astype(np.float64), "plane": plane.astype(np.float64),
            "band": band.astype(np.float64)}


def decal_validate_areas(snapshot, rig, reference):
    """Validation (b): per (decal, plane) the number N of pixel centres of that class (band included) against the NOMINAL footprint polygon
    projected through the camera (convex; area A by the shoelace formula, perimeter P by the sum of the edge lengths, both in pixels).  The
    lattice bound for convex regions (Nosarzewska) replaces the ticket's 0.5 %, which a screen-aligned edge cannot meet:
        A - P / 2 - 1 <= N <= A + P / 2 + 1.
    A polygon with fewer than 3 vertices must have N == 0.  A reference built with another `scale` violates it."""
    camera = decal_read_camera(snapshot)
    f, r, u, scale = _decal_basis(camera)
    inside = np.asarray(reference["inside"]).astype(np.int64)
    plane = np.asarray(reference["plane"]).astype(np.int64)
    footprints, degenerate = [], []
    for k in range(len(DECAL_TABLE)):
        for p in (0, 1):
            polygon = decal_footprint_polygon(rig, k, p)
            count = int(((plane == p) & (((inside >> k) & 1) == 1)).sum())
            if len(polygon) < 3:
                if count != 0:
                    degenerate.append({"decal": k, "plane": p, "count": count})
                continue
            q = polygon - np.asarray(camera["position"], dtype=np.float64)
            depth = q @ f
            if (depth <= float(camera["near"])).any():
                raise ReferenceRefused(f"decal {k} plane {p}: a footprint vertex is not in front of the near plane")
            xy = np.stack([camera["width"] / 2.0 + scale * (q @ r) / depth, camera["height"] / 2.0 - scale * (q @ u) / depth], axis=1)
            area_unclipped, perimeter_unclipped = decal_polygon_metrics(xy)
            xy = _decal_clip_screen(xy, float(camera["width"]), float(camera["height"]))  # N counts on-screen pixel centres only
            if len(xy) < 3:
                if count != 0:
                    degenerate.append({"decal": k, "plane": p, "count": count})
                continue
            footprints.append(dict({"decal": k, "plane": p, "area_unclipped": area_unclipped, "perimeter_unclipped": perimeter_unclipped},
                                   **decal_lattice_check(count, *decal_polygon_metrics(xy))))
    return {"ok": all(f_["ok"] for f_ in footprints) and not degenerate, "footprints": footprints, "degenerate_violations": degenerate}


def _decal_clip_screen(xy, width, height):
    """Sutherland-Hodgman clip of a convex pixel-space polygon (n, 2) against the screen rectangle [0, width] x [0, height]."""
    points = [np.asarray(v, dtype=np.float64) for v in xy]
    for axis, limit, sign in ((0, 0.0, 1.0), (0, width, -1.0), (1, 0.0, 1.0), (1, height, -1.0)):
        def g(p):  # <= 0 inside
            return -sign * (p[axis] - limit)
        clipped = []
        for i, cur in enumerate(points):
            prev = points[i - 1]
            gc, gp = g(cur), g(prev)
            if gc <= 0.0:
                if gp > 0.0:
                    clipped.append(prev + (cur - prev) * (gp / (gp - gc)))
                clipped.append(cur)
            elif gp <= 0.0:
                clipped.append(prev + (cur - prev) * (gp / (gp - gc)))
        points = clipped
        if not points:
            return np.zeros((0, 2))
    return np.array(points).reshape(-1, 2)


def decal_polygon_metrics(xy):
    """(area, perimeter) in pixels of a polygon given as (n, 2) vertices in order (shoelace, sum of edge lengths)."""
    xy = np.asarray(xy, dtype=np.float64)
    x, y = xy[:, 0], xy[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    perimeter = float(np.sum(np.hypot(x - np.roll(x, -1), y - np.roll(y, -1))))
    return area, perimeter


def decal_lattice_check(count, area, perimeter):
    """The lattice bound A - P / 2 - 1 <= N <= A + P / 2 + 1 for N pixel centres in a convex polygon of area A and perimeter P."""
    slack = perimeter / 2.0 + 1.0
    return {"count": int(count), "area": area, "perimeter": perimeter, "slack": slack, "ok": bool(area - slack <= count <= area + slack)}


# --- textured decal reference (ticket 39, brief 39b) --------------------------------------------------------------------------------
# STUBS of the red commit (brief 39b step 1): the section is written in step 2.
DECAL_TEXTURED_TABLE = (  # D0-D3 of the `decal-textured` family (src/testbench/decal_validation.cpp:226-243); rotation = (R_y, R_x) degrees
    {"centre": (1.8, 0.0, 3.2), "size": (3.2, 3.2, 0.6), "rotation": (0.0, -90.0), "colour": (1.0, 1.0, 1.0), "roughness": 1.0, "metallic": 1.0,
     "occlusion": 1.0, "channels": DECAL_ALL_CHANNELS, "alpha": 1.0, "opacity": 1.0},
    {"centre": (0.0, 0.0, 0.5), "size": (2.0, 2.0, 0.6), "rotation": (20.0, -90.0), "colour": (1.0, 1.0, 1.0), "roughness": 1.0, "metallic": 1.0,
     "occlusion": 1.0, "channels": DECAL_ALL_CHANNELS, "alpha": 1.0, "opacity": 1.0},
    {"centre": (-1.5, 0.0, -1.2), "size": (3.0, 3.0, 0.6), "rotation": (0.0, -90.0), "colour": (1.0, 1.0, 1.0), "roughness": 1.0, "metallic": 1.0,
     "occlusion": 1.0, "channels": DECAL_ALL_CHANNELS, "alpha": 1.0, "opacity": 1.0},
    {"centre": (2.2, 0.3, 0.5), "size": (1.6, 1.6, 1.4), "rotation": (0.0, -90.0), "colour": (1.0, 1.0, 1.0), "roughness": 1.0, "metallic": 1.0,
     "occlusion": 1.0, "channels": DECAL_ALL_CHANNELS, "alpha": 1.0, "opacity": 1.0},
)
DECAL_TEXTURED_RIGS = {"textured": (0, 0, 0), "textured-away": (0, -50, 0)}
DECAL_TEXTURED_RIG_NAMES = tuple(DECAL_TEXTURED_RIGS)


DECAL_BOX = ((1.7, 2.7), (0.0, 0.5), (-0.2, 0.8))  # the receiver box x, y, z ranges (decal_validation.cpp:546-547, brief 39 R20)
DECAL_PLANE_TOLERANCE = 2e-3  # metres: a captured position belongs to the plane it lies within this distance of
DECAL_GRAZING = 1e-4  # |n . D| < DECAL_GRAZING |D| (src/renderer/decal_math.h DECAL_GRAZING_COS)
DECAL_EDGE_RELATIVE = 0.02
DECAL_EDGE_RADIUS = 2
DECAL_TEXTURE_SIZE = 256
DECAL_TEXTURE_LEVELS = 9
DECAL_LOD_MAX = 8.0
# (axis, coordinate, box face): 0 floor, 1 wall, 2 box top, 3 box x = 1.7, 4 box x = 2.7, 5 box z = -0.2, 6 box z = 0.8
DECAL_PLANES = ((1, 0.0, False), (2, DECAL_WALL_Z, False), (1, DECAL_BOX[1][1], True), (0, DECAL_BOX[0][0], True), (0, DECAL_BOX[0][1], True),
                (2, DECAL_BOX[2][0], True), (2, DECAL_BOX[2][1], True))


def _decal_read_pfm(path):
    """float64 (H, W, 3), top row first: the format rules of `read_pfm` (PF, scale -1.0, little-endian, payload length)."""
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
    return np.ascontiguousarray(image[::-1]).astype(np.float64)


def decal_textured_textures(snapshot):
    """[T1, T2]: each a list of 9 float64 (H, W, 4) levels (rgb of texture_*, alpha of channel 0 of alpha_*), level 0 = 256 x 256 down to 1 x 1.
    The two 256 x 256 textures of the exported snapshot, the lower bindless index first (src/testbench/decal_validation.cpp:476-486)."""
    root = pathlib.Path(snapshot)
    large = {}
    for path in sorted(root.glob("texture_*.pfm")):
        found = re.fullmatch(r"texture_(\d+)\.pfm", path.name)
        if found and _decal_read_pfm(path).shape[:2] == (DECAL_TEXTURE_SIZE, DECAL_TEXTURE_SIZE):
            large[int(found.group(1))] = path
    if len(large) != 2:
        raise ReferenceRefused(f"{snapshot}: {len(large)} textures of {DECAL_TEXTURE_SIZE} x {DECAL_TEXTURE_SIZE}, expected exactly two")
    chains = []
    for index in sorted(large):
        levels = []
        for level in range(DECAL_TEXTURE_LEVELS):
            suffix = "" if level == 0 else f"_mip{level}"
            colour_path, alpha_path = root / f"texture_{index}{suffix}.pfm", root / f"alpha_{index}{suffix}.pfm"
            for needed in (colour_path, alpha_path):
                if not needed.is_file():
                    raise ReferenceRefused(f"{snapshot}: {needed.name} is missing")
            rgb, alpha = _decal_read_pfm(colour_path), _decal_read_pfm(alpha_path)
            size = DECAL_TEXTURE_SIZE >> level
            if rgb.shape != (size, size, 3) or alpha.shape != (size, size, 3):
                raise ReferenceRefused(f"{snapshot}: texture {index} level {level} is not {size} x {size}")
            levels.append(np.concatenate([rgb, alpha[..., :1]], axis=2))
        chains.append(levels)
    return chains


def decal_surfaces(positions, valid, camera):
    """(plane (H, W) int, view depth (H, W)): the plane (ids of DECAL_PLANES, -1 none) nearest to the captured position within
    DECAL_PLANE_TOLERANCE (a box face only inside its rectangle widened by the tolerance; the floor and the wall have no rectangle), and the
    view depth (P - eye) . f of the position.  An invalid pixel has no plane."""
    points = np.asarray(positions, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool)
    f = _decal_basis(camera)[0]
    depth = (points - np.asarray(camera["position"], dtype=np.float64)) @ f
    best = np.full(ok.shape, np.inf)
    plane = np.full(ok.shape, -1, dtype=np.int64)
    for k, (axis, coordinate, face) in enumerate(DECAL_PLANES):
        distance = np.abs(points[..., axis] - coordinate)
        usable = ok & (distance <= DECAL_PLANE_TOLERANCE)
        if face:
            for other in range(3):
                if other != axis:
                    low, high = DECAL_BOX[other]
                    usable &= (points[..., other] >= low - DECAL_PLANE_TOLERANCE) & (points[..., other] <= high + DECAL_PLANE_TOLERANCE)
        better = usable & (distance < best)
        plane[better] = k
        best[better] = distance[better]
    return plane, depth


def _decal_plane_hit(eye, d, normal, offset):
    """(t (n,), P (n, 3)) of the rays e + t d (d (n, 3)) with the plane n . P = offset.  For the floor and the wall this is the exact
    expression of `_decal_hits` (t = -e_y / d_y, t = (z_wall - e_z) / d_z: the zero components of n add exactly)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (offset - eye @ normal) / (d @ normal)
    return t, eye + t[..., None] * d


def _decal_position_gradients(eye, ray_dx, ray_dy, normal, t, point):
    """(dP/dx, dP/dy, grazing): dP/dx = t rayDx - D (n . t rayDx) / (n . D) with D = P - eye (decalPositionGradients, decal_math.h:299-341);
    grazing when |n . D| < DECAL_GRAZING |D|."""
    d_vec = point - eye
    n_d = d_vec @ normal
    grazing = np.abs(n_d) < DECAL_GRAZING * np.linalg.norm(d_vec, axis=-1)
    safe = np.where(grazing, 1.0, n_d)
    out = []
    for ray in (ray_dx, ray_dy):
        move = t[..., None] * ray
        out.append(move - d_vec * ((move @ normal) / safe)[..., None])
    return out[0], out[1], grazing


def _decal_uv_gradients(dpdx, dpdy, rotation, extent, grazing):
    """(du/dx, dv/dx, du/dy, dv/dy): the rows of the decal's inverse transform dotted with dP (decal_math.h:345-358); grazing: (1, 0), (0, 1)."""
    gx = (dpdx @ rotation) / extent
    gy = (dpdy @ rotation) / extent
    return (np.where(grazing, 1.0, gx[..., 0]), np.where(grazing, 0.0, gx[..., 1]),
            np.where(grazing, 0.0, gy[..., 0]), np.where(grazing, 1.0, gy[..., 1]))


def _decal_lod(gradients, width, height, mip_scale, grazing):
    """log2(max(|(du/dx W, dv/dx H)|, |(du/dy W, dv/dy H)|)) + log2(mip scale); a grazing pixel keeps its unit gradients unscaled."""
    dudx, dvdx, dudy, dvdy = gradients
    longest = np.maximum(np.hypot(dudx * width, dvdx * height), np.hypot(dudy * width, dvdy * height))
    with np.errstate(divide="ignore"):
        return np.log2(longest) + np.where(grazing, 0.0, math.log2(mip_scale))


def _decal_taps(level, u, v):
    """Texel indices and weights of the bilinear footprint at texel coordinates (u W - 0.5, v H - 0.5), clamp to edge."""
    height, width = level.shape[:2]
    x, y = u * width - 0.5, v * height - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    return (np.clip(x0, 0, width - 1).astype(np.int64), np.clip(x0 + 1, 0, width - 1).astype(np.int64),
            np.clip(y0, 0, height - 1).astype(np.int64), np.clip(y0 + 1, 0, height - 1).astype(np.int64), x - x0, y - y0)


def _decal_bilinear(level, u, v):
    """Two lerps along x, one along y (`a + (b - a) t`, never a weighted sum, so a constant texture keeps its value exactly)."""
    x0, x1, y0, y1, fx, fy = _decal_taps(level, u, v)
    fx, fy = fx[:, None], fy[:, None]
    c00, c10, c01, c11 = level[y0, x0], level[y0, x1], level[y1, x0], level[y1, x1]
    top = c00 + (c10 - c00) * fx
    bottom = c01 + (c11 - c01) * fx
    return top + (bottom - top) * fy


def _decal_levels(chain, lod):
    top = len(chain) - 1
    lod = np.clip(np.nan_to_num(np.asarray(lod, dtype=np.float64), nan=0.0, posinf=float(top), neginf=0.0), 0.0, float(top))
    low = np.floor(lod).astype(np.int64)
    return low, np.minimum(low + 1, top), lod - low


def _decal_sample(chain, u, v, lod):
    """Trilinear sample of a chain (list of (H, W, 4) levels): one lerp between the bilinear values of floor(LOD) and the next level."""
    low, high, t = _decal_levels(chain, lod)
    first, second = np.zeros((low.size, 4)), np.zeros((low.size, 4))
    for level in range(len(chain)):
        at = low == level
        if at.any():
            first[at] = _decal_bilinear(chain[level], u[at], v[at])
        at = high == level
        if at.any():
            second[at] = _decal_bilinear(chain[level], u[at], v[at])
    return first + (second - first) * t[:, None]


def _decal_alpha_zero(chain, u, v, lod):
    """True where every alpha tap of both trilinear levels is exactly 0."""
    low, high, _ = _decal_levels(chain, lod)
    zero = np.zeros(low.size, dtype=bool)
    for which, levels in enumerate((low, high)):
        for level in range(len(chain)):
            at = levels == level
            if at.any():
                x0, x1, y0, y1, _, _ = _decal_taps(chain[level], u[at], v[at])
                alpha = chain[level][..., 3]
                taps = (alpha[y0, x0] == 0) & (alpha[y0, x1] == 0) & (alpha[y1, x0] == 0) & (alpha[y1, x1] == 0)
                zero[at] = taps if which == 0 else zero[at] & taps
    return zero


def _decal_depth_edges(depth, ok):
    """ROI_edge: pixels within DECAL_EDGE_RADIUS (Chebyshev) of a 4-neighbour pair whose view depths differ by more than DECAL_EDGE_RELATIVE of
    the smaller, both pixels `ok`."""
    height, width = depth.shape
    pair = np.zeros((height, width), dtype=bool)
    for a, b, oa, ob in ((depth[:, :-1], depth[:, 1:], ok[:, :-1], ok[:, 1:]), (depth[:-1], depth[1:], ok[:-1], ok[1:])):
        step = oa & ob & (np.abs(a - b) > DECAL_EDGE_RELATIVE * np.minimum(a, b))
        if a.shape[1] == width - 1:
            pair[:, :-1] |= step
            pair[:, 1:] |= step
        else:
            pair[:-1] |= step
            pair[1:] |= step
    radius = DECAL_EDGE_RADIUS
    padded = np.pad(pair, radius)
    edge = np.zeros_like(pair)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            edge |= padded[radius + dy:radius + dy + height, radius + dx:radius + dx + width]
    return edge


def _decal_row_box(row, offset):
    """(centre, rotation, extent) of a table row with the expressions of `decal_rig`."""
    cy, sy = math.cos(math.radians(row["rotation"][0])), math.sin(math.radians(row["rotation"][0]))
    cx, sx = math.cos(math.radians(row["rotation"][1])), math.sin(math.radians(row["rotation"][1]))
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return np.array(row["centre"]) + np.array(offset), ry @ rx, np.array(row["size"], dtype=np.float64)


def decal_textured_reference(snapshot, positions, valid, rig, mip_scale, table=None, textures=None):
    """The expected guide images of a textured decal rig (float64 arrays; inside, plane, band, edge, alpha_zero as 0 / 1 or ids).

    Model: the pixel-centre ray d = f + x r + y u of 38b3, intersected analytically with the plane the position capture names for the pixel
    (never the captured position itself), the closed-form position and UV gradients, LOD = log2(longest uv footprint) + log2(mip_scale)
    clamped to [0, 8], trilinear / bilinear lerp filtering with clamp-to-edge, and the blend of the table's decals in order (engine:
    decalApply, src/renderer/decal_apply.h:151-172, :279): w = opacity x alpha x T1.a, colour = factor x T1.rgb, roughness = factor x ORM.g,
    metallic = factor x ORM.b, occlusion = factor x ORM.r (ORM sampled only for a row with one of them), each blended p (1 - w) + value w,
    roughness clamped to [0.04, 1] and metallic to [0, 1] after each row.  `lod` is table row 1's clamped LOD, `lod0` row 0's LOD before the
    clamp (NaN elsewhere); `band` marks an 8-neighbourhood holding another `inside` value; `edge` is ROI_edge."""
    if rig not in DECAL_TEXTURED_RIGS:
        raise ReferenceRefused(f"unknown textured decal rig {rig!r} (one of {', '.join(DECAL_TEXTURED_RIG_NAMES)})")
    camera = decal_read_camera(snapshot)
    width, height = int(camera["width"]), int(camera["height"])
    points = np.asarray(positions, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool)
    if points.shape != (height, width, 3) or ok.shape != (height, width):
        raise ReferenceRefused(f"the position and valid captures must be {width} x {height}")
    if not mip_scale > 0.0:
        raise ReferenceRefused(f"mip scale {mip_scale!r} must be positive")
    rows = DECAL_TEXTURED_TABLE if table is None else table
    chains = decal_textured_textures(snapshot) if textures is None else textures
    offset = DECAL_TEXTURED_RIGS[rig]
    plane, depth = decal_surfaces(points, ok, camera)
    f, r, u, scale = _decal_basis(camera)
    x = (np.arange(width) + 0.5 - width / 2.0) / scale
    y = (height / 2.0 - np.arange(height) - 0.5) / scale
    d = f[None, None, :] + x[None, :, None] * r[None, None, :] + y[:, None, None] * u[None, None, :]
    eye = np.asarray(camera["position"], dtype=np.float64)
    point = np.zeros((height, width, 3))
    dpdx, dpdy = np.zeros_like(point), np.zeros_like(point)
    grazing = np.zeros((height, width), dtype=bool)
    for k, (axis, coordinate, _) in enumerate(DECAL_PLANES):
        at = plane == k
        if at.any():
            normal = np.eye(3)[axis]
            t, p = _decal_plane_hit(eye, d[at], normal, coordinate)
            point[at] = p
            dpdx[at], dpdy[at], grazing[at] = _decal_position_gradients(eye, r / scale, -u / scale, normal, t, p)
    hit = plane >= 0
    albedo = np.where(hit[..., None], DECAL_STAGE["albedo"], 0.0) * np.ones(3)
    material = np.where(hit[..., None], np.array([DECAL_STAGE["roughness"], DECAL_STAGE["metallic"], DECAL_STAGE["occlusion"]]), 0.0)
    inside = np.zeros((height, width), dtype=np.int64)
    lod, lod0 = np.full((height, width), np.nan), np.full((height, width), np.nan)
    taps_nonzero = np.zeros((height, width), dtype=bool)
    tex_h, tex_w = chains[0][0].shape[:2]
    for k, row in enumerate(rows):
        centre, rotation, extent = _decal_row_box(row, offset)
        local = ((point - centre) @ rotation) / extent
        mask = hit & (np.abs(local) <= 0.5).all(axis=2)
        inside |= mask.astype(np.int64) << k
        if not mask.any():
            continue
        uv = local[mask][:, :2] + 0.5
        gradients = _decal_uv_gradients(dpdx[mask], dpdy[mask], rotation, extent, grazing[mask])
        raw = _decal_lod(gradients, tex_w, tex_h, mip_scale, grazing[mask])
        if k == 0:
            lod0[mask] = raw
        if k == 1:
            lod[mask] = np.clip(raw, 0.0, DECAL_LOD_MAX)
        lods = np.clip(raw, 0.0, DECAL_LOD_MAX)
        texel = _decal_sample(chains[0], uv[:, 0], uv[:, 1], lods)
        taps_nonzero[mask] |= ~_decal_alpha_zero(chains[0], uv[:, 0], uv[:, 1], lods)
        w = row.get("opacity", 1.0) * row.get("alpha", 1.0) * texel[:, 3]
        channels = row["channels"]
        if "colour" in channels:
            albedo[mask] = albedo[mask] * (1.0 - w[:, None]) + (np.array(row["colour"]) * texel[:, :3]) * w[:, None]
        if any(name in channels for name in ("roughness", "metallic", "occlusion")):
            orm = _decal_sample(chains[1], uv[:, 0], uv[:, 1], lods)
            for column, name, source in ((0, "roughness", 1), (1, "metallic", 2), (2, "occlusion", 0)):
                if name in channels:
                    material[mask, column] = material[mask, column] * (1.0 - w) + (row[name] * orm[:, source]) * w
        material[..., 0] = np.where(mask, np.clip(material[..., 0], DECAL_ROUGHNESS_MIN, 1.0), material[..., 0])
        material[..., 1] = np.where(mask, np.clip(material[..., 1], 0.0, 1.0), material[..., 1])
    padded = np.pad(inside, 1, mode="edge")
    band = np.zeros(inside.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                band |= padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width] != inside
    covered = inside != 0
    return {"albedo": albedo, "material": material, "inside": inside.astype(np.float64), "plane": plane.astype(np.float64),
            "band": band.astype(np.float64), "edge": _decal_depth_edges(depth, hit).astype(np.float64),
            "alpha_zero": (covered & ~taps_nonzero).astype(np.float64), "lod": lod, "lod0": lod0}


def decal_textured_validate(snapshot, mip_scale, table=None):
    """Validation (c): at the pixel (i, j) containing the projection of table row 1's centre (it may lie outside the image), the analytic LOD
    against the LOD of the same pixel from double central differences of the floor hits at x +- 0.5 / y +- 0.5 pixel; ok = within 0.01."""
    camera = decal_read_camera(snapshot)
    rows = DECAL_TEXTURED_TABLE if table is None else table
    centre, rotation, extent = _decal_row_box(rows[1], (0, 0, 0))
    f, r, u, scale = _decal_basis(camera)
    eye = np.asarray(camera["position"], dtype=np.float64)
    q = centre - eye
    depth = float(q @ f)
    if depth <= float(camera["near"]):
        raise ReferenceRefused("the centre of decal 1 is not in front of the near plane")
    width, height = int(camera["width"]), int(camera["height"])
    i = int(math.floor(width / 2.0 + scale * float(q @ r) / depth))
    j = int(math.floor(height / 2.0 - scale * float(q @ u) / depth))
    steps = np.array([[0.0, 0.0], [0.5, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5]])
    x = (i + 0.5 + steps[:, 0] - width / 2.0) / scale
    y = (height / 2.0 - j - 0.5 - steps[:, 1]) / scale
    d = f[None, :] + x[:, None] * r[None, :] + y[:, None] * u[None, :]
    normal = np.array([0.0, 1.0, 0.0])
    if (d[:, 1] >= 0.0).any():
        raise ReferenceRefused("the pixel of decal 1's centre does not see the floor")
    t, points = _decal_plane_hit(eye, d, normal, 0.0)
    if (t <= float(camera["near"])).any():
        raise ReferenceRefused("the floor hit of decal 1's centre is not in front of the near plane")
    dpdx, dpdy, grazing = _decal_position_gradients(eye, r / scale, -u / scale, normal, t[:1], points[:1])
    analytic = _decal_lod(_decal_uv_gradients(dpdx, dpdy, rotation, extent, grazing), DECAL_TEXTURE_SIZE, DECAL_TEXTURE_SIZE, mip_scale,
                          grazing)
    uv = (((points - centre) @ rotation) / extent)[:, :2] + 0.5
    by_hand = (uv[1] - uv[2], uv[3] - uv[4])  # (du, dv) per pixel along x and along y
    hand = _decal_lod((np.array([by_hand[0][0]]), np.array([by_hand[0][1]]), np.array([by_hand[1][0]]), np.array([by_hand[1][1]])),
                      DECAL_TEXTURE_SIZE, DECAL_TEXTURE_SIZE, mip_scale, np.array([False]))
    lod_centre, lod_hand = float(analytic[0]), float(hand[0])
    return {"pixel": [i, j], "lod_centre": lod_centre, "lod_hand": lod_hand, "ok": bool(abs(lod_centre - lod_hand) <= 0.01)}


# --- attached and ordered decal reference (ticket 41, brief 41b) ---------------------------------------------------------------------
# Order rigs: the three overlapping decals A, B, C of src/testbench/decal_validation.cpp:335-345 (world, R_x(-90 deg), 1.2 x 1.2 x 0.6, colour
# channel only); `sort` is the sort order of the plain rigs, `sort_swapped` that of `-swapped`; the table is drawn by (sort, id).
DECAL_ORDER_TABLE = (
    {"id": 0, "centre": (-0.2, 0.0, 0.4), "size": (1.2, 1.2, 0.6), "rotation": (0.0, -90.0), "colour": (0.9, 0.1, 0.1), "opacity": 1.0,
     "channels": ("colour",), "sort": 0, "sort_swapped": 1},
    {"id": 1, "centre": (0.3, 0.0, 0.6), "size": (1.2, 1.2, 0.6), "rotation": (0.0, -90.0), "colour": (0.1, 0.1, 0.9), "opacity": 1.0,
     "channels": ("colour",), "sort": 1, "sort_swapped": 0},
    {"id": 2, "centre": (0.0, 0.0, 0.9), "size": (1.2, 1.2, 0.6), "rotation": (0.0, -90.0), "colour": (0.1, 0.9, 0.1), "opacity": 0.5,
     "channels": ("colour",), "sort": 1, "sort_swapped": 1},
)
DECAL_ORDER_RIGS = {"order": (False, (0.0, 0.0, 0.0)), "order-swapped": (True, (0.0, 0.0, 0.0)), "order-away": (False, (0.0, -50.0, 0.0))}
DECAL_ORDER_RIG_NAMES = tuple(DECAL_ORDER_RIGS)
DECAL_ATTACHED_RIG_NAMES = ("attached", "attached-hier", "attached-mirrored", "attached-away")
DECAL_ATTACHED_SIZE = (0.8, 0.8, 0.5)  # decal_validation.cpp:328-331: size of the decal local to the panel
DECAL_ATTACHED_COLOUR = (0.1, 0.8, 0.2)
DECAL_ATTACHED_AWAY_CENTRE = (0.0, 0.0, -50.0)
DECAL_PANEL_MESH, DECAL_POST_MESH = 3, 2  # mesh handles of the panel and the post (brief 41 "Frozen for brief 41b")
DECAL_POST_HALF = (0.1, 0.5, 0.1)
DECAL_PANEL_HALF = 0.5
DECAL_SURFACE_PANEL, DECAL_SURFACE_POST = 2, 3
DECAL_CLASS_40_SPEED = 0.05 + 1.5 * 40.0 / 63.0  # transform_math.h:78-81, class 40 (even: forward)
DECAL_ATTACHED_MATRIX_TOLERANCE = 1e-5
DECAL_ATTACHED_PLANE_TOLERANCE = 1e-4


def _decal_order_rig(rig, scale=1.0):
    """The three boxes of an order rig in the dict form of `decal_rig`, sorted by (sort order, id)."""
    swapped, offset = DECAL_ORDER_RIGS[rig]
    key = "sort_swapped" if swapped else "sort"
    boxes = []
    for row in sorted(DECAL_ORDER_TABLE, key=lambda r: (r[key], r["id"])):
        cy, sy = math.cos(math.radians(row["rotation"][0])), math.sin(math.radians(row["rotation"][0]))
        cx, sx = math.cos(math.radians(row["rotation"][1])), math.sin(math.radians(row["rotation"][1]))
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
        boxes.append({"id": row["id"], "centre": np.array(row["centre"]) + np.array(offset), "rotation": ry @ rx,
                      "extent": np.array(row["size"]) * float(scale), "opacity": row["opacity"], "colour": row["colour"],
                      "channels": row["channels"]})
    return boxes


def _decal_instances(snapshot):
    manifest = pathlib.Path(snapshot) / "scene.json"
    if not manifest.is_file():
        raise ReferenceRefused(f"{snapshot}: no scene.json")
    return json.loads(manifest.read_text())


def _decal_matrix_of_mesh(data, mesh):
    """The 4 x 4 world matrix of the one instance with mesh index `mesh` (column-major `world`, GPUInstance::modelMatrix)."""
    found = [i for i in data.get("instances", []) if i.get("mesh") == mesh]
    if len(found) != 1:
        raise ReferenceRefused(f"{len(found)} instances with mesh {mesh}, expected exactly one")
    world = found[0].get("world")
    if not isinstance(world, list) or len(world) != 16:
        raise ReferenceRefused(f"the instance of mesh {mesh} has no 16-float world matrix")
    matrix = np.array(world, dtype=np.float64).reshape(4, 4, order="F")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise ReferenceRefused(f"the world matrix of mesh {mesh} is not affine (last row {matrix[3].tolist()})")
    return matrix


def _decal_slab(origin, direction, half):
    """(entry t (H, W), hit (H, W)) of rays origin + t direction against the box |x_k| <= half[k] (slab method)."""
    half = np.asarray(half, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - origin) / direction
        t2 = (half - origin) / direction
    low, high = np.minimum(t1, t2), np.maximum(t1, t2)
    zero = direction == 0.0
    inside = np.abs(origin) <= half
    low = np.where(zero, np.where(inside, -np.inf, np.inf), low)
    high = np.where(zero, np.where(inside, np.inf, -np.inf), high)
    t_in, t_out = low.max(axis=2), high.min(axis=2)
    return t_in, (t_in <= t_out) & (t_out > 0.0)


def decal_attached_reference(snapshot, rig, scale=1.0):
    """The expected guide images of an attached rig (decal LOCAL to the panel of the fixture, ticket 41) from the exported snapshot.

    Rays as `decal_reference` (one per pixel centre); surfaces: floor 0, wall 1 (the stage rectangles), the panel quad (|u|, |v| <= 0.5 in
    its local XY plane, through the inverse of its matrix, mesh 3) 2, the post box (|x| <= 0.1, |y| <= 0.5, |z| <= 0.1 in its local frame,
    mesh 2) 3; the nearest hit with t > near.  The decal box (panel matrix x T(local centre) x diag(0.8, 0.8, 0.5) x scale) decorates ONLY
    panel pixels (the slot rule by surface identity); `foreign` is 1 on post pixels whose world point is inside that box.
    Returns albedo, material, inside, plane (= surface id, -1 none), band over the (surface, inside) class and foreign."""
    if rig not in DECAL_ATTACHED_RIG_NAMES:
        raise ReferenceRefused(f"unknown attached decal rig {rig!r} (one of {', '.join(DECAL_ATTACHED_RIG_NAMES)})")
    camera = decal_read_camera(snapshot)
    data = _decal_instances(snapshot)
    panel = _decal_matrix_of_mesh(data, DECAL_PANEL_MESH)
    post = _decal_matrix_of_mesh(data, DECAL_POST_MESH)
    centre = np.array(DECAL_ATTACHED_AWAY_CENTRE if rig == "attached-away" else (0.0, 0.0, 0.0))
    extent = np.array(DECAL_ATTACHED_SIZE) * float(scale)
    plane, point = _decal_hits(camera)
    f, r, u, focal = _decal_basis(camera)
    w, h = int(camera["width"]), int(camera["height"])
    x = (np.arange(w) + 0.5 - w / 2.0) / focal
    y = (h / 2.0 - np.arange(h) - 0.5) / focal
    d = f[None, None, :] + x[None, :, None] * r[None, None, :] + y[:, None, None] * u[None, None, :]
    eye = np.asarray(camera["position"], dtype=np.float64)
    near = float(camera["near"])
    t_stage = np.where(plane >= 0, (point - eye) @ f, np.inf)
    panel_inverse, post_inverse = np.linalg.inv(panel), np.linalg.inv(post)
    origin = (panel_inverse @ np.append(eye, 1.0))[:3]
    local_d = d @ panel_inverse[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        t_panel = -origin[2] / local_d[..., 2]
    hit_uv = origin[None, None, :] + t_panel[..., None] * local_d
    ok_panel = ((local_d[..., 2] != 0) & (t_panel > near) & (np.abs(hit_uv[..., 0]) <= DECAL_PANEL_HALF)
                & (np.abs(hit_uv[..., 1]) <= DECAL_PANEL_HALF))
    t_panel = np.where(ok_panel, t_panel, np.inf)
    post_origin = (post_inverse @ np.append(eye, 1.0))[:3]
    t_post, ok_post = _decal_slab(post_origin, d @ post_inverse[:3, :3].T, DECAL_POST_HALF)
    t_post = np.where(ok_post & (t_post > near), t_post, np.inf)
    times = np.stack([t_stage, t_panel, t_post])
    which, nearest = times.argmin(axis=0), times.min(axis=0)
    hit = np.isfinite(nearest)
    surface = np.where(hit, np.where(which == 0, plane, which + 1), -1)
    world_point = eye[None, None, :] + np.where(hit, nearest, 0.0)[..., None] * d
    local = ((np.concatenate([world_point, np.ones(world_point.shape[:2] + (1,))], axis=2) @ panel_inverse.T)[..., :3] - centre) / extent
    in_box = (np.abs(local) <= 0.5).all(axis=2)
    mask = (surface == DECAL_SURFACE_PANEL) & in_box
    foreign = (surface == DECAL_SURFACE_POST) & in_box
    albedo = np.where(hit[..., None], DECAL_STAGE["albedo"], 0.0) * np.ones(3)
    material = np.where(hit[..., None], np.array([DECAL_STAGE["roughness"], DECAL_STAGE["metallic"], DECAL_STAGE["occlusion"]]), 0.0)
    albedo[mask] = albedo[mask] * 0.0 + np.array(DECAL_ATTACHED_COLOUR)  # opacity 1: w = 1
    inside = mask.astype(np.int64)
    key = ((surface + 1) << 8) | inside
    padded = np.pad(key, 1, mode="edge")
    band = np.zeros(key.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                band |= padded[1 + dy:1 + dy + key.shape[0], 1 + dx:1 + dx + key.shape[1]] != key
    return {"albedo": albedo, "material": material, "inside": inside.astype(np.float64), "plane": surface.astype(np.float64),
            "band": band.astype(np.float64), "foreign": foreign.astype(np.float64)}


def _decal_panel_closed_form(rig, frame):
    """The 4 x 4 panel matrix of the fixture at `frame` (ticket 41 "Fixture"; motionWorld, transform_math.h:57-72)."""
    a = (frame + 1) / 60.0 * DECAL_CLASS_40_SPEED
    c, s = math.cos(a), math.sin(a)
    ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # R_x(-90 deg)
    rotation = ry @ rx
    if rig == "attached-mirrored":
        rotation = rotation @ np.diag([-1.0, 1.0, 1.0])  # the panel's local scale (-1, 1, 1), applied first
    z = -0.2 * s if rig == "attached-hier" else 0.2 * s
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = (0.2 * c, 0.3, z)
    return matrix, a


def decal_attached_validate(snapshot, rig, positions=None):
    """Validations (a) and (b) of the attached reference: (a) the panel matrix of the snapshot against the closed form at the snapshot's
    frame (12 affine entries within DECAL_ATTACHED_MATRIX_TOLERANCE); (b) with `positions` (float (H, W, 3), top row first, the
    shadow-position capture) the distance of every captured panel point outside the band to the panel plane within
    DECAL_ATTACHED_PLANE_TOLERANCE metres (no such pixel: ReferenceRefused)."""
    if rig not in DECAL_ATTACHED_RIG_NAMES:
        raise ReferenceRefused(f"unknown attached decal rig {rig!r} (one of {', '.join(DECAL_ATTACHED_RIG_NAMES)})")
    data = _decal_instances(snapshot)
    frame = data.get("frame")
    if not isinstance(frame, int) or isinstance(frame, bool):
        raise ReferenceRefused(f"{snapshot}: scene.json has no integer frame")
    panel = _decal_matrix_of_mesh(data, DECAL_PANEL_MESH)
    expected, angle = _decal_panel_closed_form(rig, frame)
    difference = float(np.abs(panel[:3, :4] - expected[:3, :4]).max())
    validation_a = {"max_difference": difference, "frame": frame, "angle": angle}
    ok = difference <= DECAL_ATTACHED_MATRIX_TOLERANCE
    validation_b = None
    if positions is not None:
        reference = decal_attached_reference(snapshot, rig)
        points = np.asarray(positions, dtype=np.float64)
        pixels = (np.asarray(reference["plane"]) == DECAL_SURFACE_PANEL) & (np.asarray(reference["band"]) == 0) & (points != 0).any(axis=2)
        if not pixels.any():
            raise ReferenceRefused("no panel pixel outside the band with a non-zero position capture")
        normal = panel[:3, 2] / np.linalg.norm(panel[:3, 2])
        distance = np.abs((points[pixels] - panel[:3, 3]) @ normal)
        validation_b = {"max_distance": float(distance.max()), "pixels": int(pixels.sum())}
        ok = ok and validation_b["max_distance"] <= DECAL_ATTACHED_PLANE_TOLERANCE
    return {"ok": bool(ok), "validation_a": validation_a, "validation_b": validation_b}


# --- normal decal reference (ticket 40, brief 40b) -----------------------------------------------------------------------------------
# STUBS of the red commit (brief 40b step 1): the section is written in step 2.
DECAL_NORMAL_TN = (164, 151, 247)
DECAL_NORMAL_MAP = (140, 128, 250)
DECAL_NORMAL_MIN_Z = 1e-3
DECAL_NORMAL_PATCH_X = (-1.3, 1.3)
DECAL_NORMAL_SPHERE = ((0.0, 1.2, 0.0), 1.0)
DECAL_NORMAL_FACING_MIN = 0.3
DECAL_NORMAL_RIGS = {
    "normal-plane": {"centre": (0.0, 0.0, 0.5), "size": (4.0, 2.0, 0.6), "rotation": (30.0, -90.0), "opacity": 1.0, "surface": "floor"},
    "normal-plane-half": {"centre": (0.0, 0.0, 0.5), "size": (4.0, 2.0, 0.6), "rotation": (30.0, -90.0), "opacity": 0.5, "surface": "floor"},
    "normal-plane-mirrored": {"centre": (0.0, 0.0, 0.5), "size": (4.0, 2.0, 0.6), "rotation": (30.0, -90.0), "opacity": 1.0, "surface": "floor"},
    "normal-sphere": {"centre": (0.0, 1.2, 0.0), "size": (2.2, 2.2, 2.2), "rotation": (0.0, 0.0), "opacity": 1.0, "surface": "sphere"},
}
DECAL_NORMAL_RIG_NAMES = tuple(DECAL_NORMAL_RIGS)


def _decal_normal_rig(rig):
    if rig not in DECAL_NORMAL_RIGS:
        raise ReferenceRefused(f"unknown normal decal rig {rig!r} (one of {', '.join(DECAL_NORMAL_RIG_NAMES)})")
    return DECAL_NORMAL_RIGS[rig]


def _decal_normal_rotation(spec):
    """R = R_y R_x with the expressions of `decal_rig` (so the box test cannot flip a boundary pixel against 38b3's code)."""
    cy, sy = math.cos(math.radians(spec["rotation"][0])), math.sin(math.radians(spec["rotation"][0]))
    cx, sx = math.cos(math.radians(spec["rotation"][1])), math.sin(math.radians(spec["rotation"][1]))
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return ry @ rx


def decal_normal_gradient(rig):
    """G = w (g.x X - g.y Y) of the rig's decal: tn = 2 TN / 255 - 1, g = tn.xy / max(tn.z, 1e-3) (normalScale 1), X / Y the unit local x / y axes
    (R e_x, R e_y), w = opacity (src/renderer/decal_math.h decalNormalGradient, decalProjectGradient; brief 40 "Frozen for brief 40b")."""
    spec = _decal_normal_rig(rig)
    tn = 2.0 * np.array(DECAL_NORMAL_TN, dtype=np.float64) / 255.0 - 1.0
    g = tn[:2] / max(tn[2], DECAL_NORMAL_MIN_Z)
    rotation = _decal_normal_rotation(spec)
    return spec["opacity"] * (g[0] * rotation[:, 0] - g[1] * rotation[:, 1])


def _decal_normal_bend(n, n0, gradient):
    """normalize(n / max(n . n0, 1e-3) + gradient - n0 (n0 . gradient)) over the last axis (src/renderer/decal_apply.h decalBendNormal)."""
    n, n0, gradient = (np.asarray(v, dtype=np.float64) for v in (n, n0, gradient))
    unit = n / np.maximum((n * n0).sum(axis=-1, keepdims=True), DECAL_NORMAL_MIN_Z)
    bent = unit + gradient - n0 * (n0 * gradient).sum(axis=-1, keepdims=True)
    return bent / np.linalg.norm(bent, axis=-1, keepdims=True)


def _decal_class_band(key):
    """True where the 8-neighbourhood (edge padded) holds another class than the pixel: 38b3's band rule."""
    key = np.asarray(key)
    padded = np.pad(key, 1, mode="edge")
    band = np.zeros(key.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                band |= padded[1 + dy:1 + dy + key.shape[0], 1 + dx:1 + dx + key.shape[1]] != key
    return band


def decal_normal_surfaces(snapshot, rig):
    """Per pixel of the snapshot camera: `surface` (-1 none, 0 floor, 1 wall, 2 sphere of a "sphere" rig: the nearest positive root beyond
    near, nearer than the floor / wall hit), `point`, the analytic `n0`, `facing` (n0 . normalize(eye - point)), `inside` (the rig's box test),
    `band` (8-neighbourhood class change of (surface, inside)) and `patch` (floor pixels of a plane rig: 0 x < -1.3, 1 x < 1.3, 2 beyond)."""
    spec = _decal_normal_rig(rig)
    camera = decal_read_camera(snapshot)
    plane, point = _decal_hits(camera)
    surface = plane.astype(np.int64)
    eye = np.asarray(camera["position"], dtype=np.float64)
    n0 = np.where((surface == 0)[..., None], np.array([0.0, 1.0, 0.0]), np.where((surface == 1)[..., None], np.array([0.0, 0.0, 1.0]), 0.0))
    if spec["surface"] == "sphere":
        f, r, u, scale = _decal_basis(camera)
        w, h = int(camera["width"]), int(camera["height"])
        x = (np.arange(w) + 0.5 - w / 2.0) / scale
        y = (h / 2.0 - np.arange(h) - 0.5) / scale
        d = f[None, None, :] + x[None, :, None] * r[None, None, :] + y[:, None, None] * u[None, None, :]
        centre, radius = np.array(DECAL_NORMAL_SPHERE[0]), DECAL_NORMAL_SPHERE[1]
        a = (d * d).sum(axis=2)
        b = (d * (eye - centre)).sum(axis=2)
        c = float(((eye - centre) ** 2).sum()) - radius * radius
        disc = b * b - a * c
        near = float(camera["near"])
        with np.errstate(invalid="ignore", divide="ignore"):
            root = np.sqrt(np.where(disc >= 0.0, disc, np.nan))
            t1, t2 = (-b - root) / a, (-b + root) / a
            t = np.where(t1 > near, t1, np.where(t2 > near, t2, np.nan))
            t_other = np.where(surface >= 0, ((point - eye) * d).sum(axis=2) / a, np.inf)
        hit = np.isfinite(t) & (t < t_other)
        sphere_point = eye + np.nan_to_num(t)[..., None] * d
        surface = np.where(hit, 2, surface)
        point = np.where(hit[..., None], sphere_point, point)
        n0 = np.where(hit[..., None], (sphere_point - centre) / radius, n0)
    to_eye = eye - point
    norm = np.linalg.norm(to_eye, axis=2, keepdims=True)
    facing = np.where(surface >= 0, (n0 * to_eye / np.where(norm > 0, norm, 1.0)).sum(axis=2), 0.0)
    rotation = _decal_normal_rotation(spec)
    local = ((point - np.array(spec["centre"])) @ rotation) / np.array(spec["size"])
    inside = (surface >= 0) & (np.abs(local) <= 0.5).all(axis=2)
    band = _decal_class_band(((surface + 1) << 8) | inside.astype(np.int64))
    patch = np.full(surface.shape, -1, dtype=np.int64)
    if spec["surface"] == "floor":
        floor = surface == 0
        patch = np.where(floor, np.where(point[..., 0] < DECAL_NORMAL_PATCH_X[0], 0, np.where(point[..., 0] < DECAL_NORMAL_PATCH_X[1], 1, 2)), -1)
    return {"surface": surface, "point": point, "n0": n0, "facing": facing, "inside": inside, "band": band, "patch": patch}


def _decal_unit_or_zero(image):
    image = np.asarray(image, dtype=np.float64)
    norm = np.linalg.norm(image, axis=-1, keepdims=True)
    return np.where(norm > 0, image / np.where(norm > 0, norm, 1.0), 0.0), norm[..., 0] > 0


def decal_normal_reference(snapshot, rig, away=None):
    """The keys of `decal_normal_surfaces` plus `normal` (H, W, 3): the bend of A with G inside the footprint (A elsewhere), A = normalize(away)
    where given (the receiver's relief, the declared engine input) else the analytic n0; N0 = (0, 1, 0) on the floor, A on the sphere (the
    engine's N0 there), the analytic n0 on the wall.  `roi` = inside & ~band & a surface (& facing >= 0.3 on a sphere rig) (& A non-zero)."""
    spec = _decal_normal_rig(rig)
    s = decal_normal_surfaces(snapshot, rig)
    gradient = decal_normal_gradient(rig)
    if away is None:
        receiver, present = np.asarray(s["n0"], dtype=np.float64), s["surface"] >= 0
    else:
        receiver, present = _decal_unit_or_zero(away)
    present = present & (s["surface"] >= 0)
    n0 = np.where((s["surface"] == 2)[..., None], receiver, s["n0"])
    normal = np.where(present[..., None], receiver, 0.0)
    bent = present & s["inside"]
    if bent.any():
        normal[bent] = _decal_normal_bend(receiver[bent], n0[bent], gradient)
    roi = s["inside"] & ~s["band"] & (s["surface"] >= 0) & present
    if spec["surface"] == "sphere":
        roi &= s["facing"] >= DECAL_NORMAL_FACING_MIN
    return dict(s, normal=normal, roi=roi)


def _decal_angle_degrees(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    cosine = (a * b).sum(axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def decal_normal_validate(snapshot, rig, away):
    """The validations of the `-away` capture (reported, never judged): per item `{"degrees": max over the pixels, "pixels": n}` or None.
    plain: floor patch 0 against (0, 1, 0); mapped: patch 1 against the closed form normalize(tm.x (1, 0, 0) + tm.y (0, 0, -1) + tm.z (0, 1, 0))
    (tangent (1, 0, 0), bitangent cross(N, T) = (0, 0, -1)); rotated: patch 2, the smaller angle to that closed form turned by +90 and -90 degrees
    about +Y; sphere: against the radial n0.  mapped / rotated are None on the mirrored rig (a mirrored patch has the mirrored frame), sphere
    None on the plane rigs."""
    spec = _decal_normal_rig(rig)
    s = decal_normal_surfaces(snapshot, rig)
    receiver, present = _decal_unit_or_zero(away)
    roi = s["inside"] & ~s["band"] & (s["surface"] >= 0) & present
    if spec["surface"] == "sphere":
        roi &= s["facing"] >= DECAL_NORMAL_FACING_MIN

    def summary(mask, angle):
        return {"degrees": float(angle[mask].max()) if mask.any() else None, "pixels": int(mask.sum())}

    result = {"plain": None, "mapped": None, "rotated": None, "sphere": None}
    if spec["surface"] == "sphere":
        result["sphere"] = summary(roi, _decal_angle_degrees(receiver, s["n0"]))
        return result
    tm = 2.0 * np.array(DECAL_NORMAL_MAP, dtype=np.float64) / 255.0 - 1.0
    closed = tm[0] * np.array([1.0, 0.0, 0.0]) + tm[1] * np.array([0.0, 0.0, -1.0]) + tm[2] * np.array([0.0, 1.0, 0.0])
    plain = roi & (s["patch"] == 0)
    result["plain"] = summary(plain, _decal_angle_degrees(receiver, np.array([0.0, 1.0, 0.0])))
    if rig != "normal-plane-mirrored":
        result["mapped"] = summary(roi & (s["patch"] == 1), _decal_angle_degrees(receiver, closed))
        plus, minus = np.array([closed[2], closed[1], -closed[0]]), np.array([-closed[2], closed[1], closed[0]])
        result["rotated"] = summary(roi & (s["patch"] == 2), np.minimum(_decal_angle_degrees(receiver, plus), _decal_angle_degrees(receiver, minus)))
    return result


# ticket 17 (brief 17b)
# --- fog on transparent fragments (ticket 17): the closed forms of FOG-1 and FOG-2 ---------------------------------------------------
# Written from decision 05 and the ticket, restating `fogPrefix` / `fogLookup` of shaders/fog_lookup.h (never by including them); float64
# throughout.  The 16 floats of a matrix in params.json are its COLUMNS (shaders/atmosphere_common.h:16, `atmoMatrix`).
# Panes: (name, centre, half extents in x / y); every pane faces +z (src/testbench/transparency_validation.cpp, the fog-pane rigs).
FOG_PANES = (("A", (-7.0, 3.5, -20.0), (5.0, 3.0)), ("B", (22.0, 8.0, -60.0), (12.0, 7.0)))
FOG_PANE_400 = (("far", (0.0, 30.0, -400.0), (60.0, 30.0)),)
FOG_PANE_COLOUR = (0.9, 0.3, 0.1)
FOG_PANE_ALPHA = 0.5
FOG_CAMERA_POSITION, FOG_CAMERA_TARGET, FOG_FOV_Y_DEGREES = (0.0, 1.7, 0.0), (0.0, 1.7, -1.0), 60.0  # the rigs' camera (no export without fog)
FOG_EXPORT_SCHEMA = "phos.f16-fog-export.v1"  # src/renderer/fog_export_files.h:31
FOG_INTEGRATED_STRIDE, FOG_CELL_STRIDE = 16, 48  # bytes of GPUFogIntegrated and GPUFogCell (fog_export_files.h:56-57)


def read_fog_export(directory):
    """The three files of `--export-fog DIR` as {"params", "integrated" (gridZ, gridY, gridX, 4), "source" (gridZ, gridY, gridX, 3),
    "extinction" (gridZ, gridY, gridX)}, float64: the records are little-endian float32 (integrated: radiance[3], transmittance; cells:
    12 words, words 0-2 source and word 3 extinction), index (z * gridY + y) * gridX + x.  ValueError for a wrong schema, stride or file
    size.  The exported frame (`params["frame"]`) is the caller's check."""
    directory = pathlib.Path(directory)
    params = json.loads((directory / "params.json").read_text())
    if not isinstance(params, dict) or params.get("schema") != FOG_EXPORT_SCHEMA:
        raise ValueError(f"{directory}: fog export schema is not {FOG_EXPORT_SCHEMA!r}")
    if params.get("integratedStride") != FOG_INTEGRATED_STRIDE or params.get("cellStride") != FOG_CELL_STRIDE:
        raise ValueError(f"{directory}: fog export strides {params.get('integratedStride')} / {params.get('cellStride')}, "
                         f"expected {FOG_INTEGRATED_STRIDE} / {FOG_CELL_STRIDE}")
    gx, gy, gz = (int(params[key]) for key in ("gridX", "gridY", "gridZ"))
    if min(gx, gy, gz) < 1:
        raise ValueError(f"{directory}: fog export grid {gx} x {gy} x {gz}")
    count = gx * gy * gz
    integrated, cells = (directory / "integrated.bin").read_bytes(), (directory / "cells.bin").read_bytes()
    if len(integrated) != count * FOG_INTEGRATED_STRIDE:
        raise ValueError(f"{directory}/integrated.bin: {len(integrated)} bytes, expected {count * FOG_INTEGRATED_STRIDE}")
    if len(cells) != count * FOG_CELL_STRIDE:
        raise ValueError(f"{directory}/cells.bin: {len(cells)} bytes, expected {count * FOG_CELL_STRIDE}")
    records = np.frombuffer(integrated, dtype="<f4").reshape(gz, gy, gx, 4).astype(np.float64)
    words = np.frombuffer(cells, dtype="<f4").reshape(gz, gy, gx, FOG_CELL_STRIDE // 4).astype(np.float64)
    return {"params": params, "integrated": records, "source": words[..., 0:3].copy(), "extinction": words[..., 3].copy()}


def _fog_matrix(floats):
    """The 4 x 4 matrix whose 16 floats are its COLUMNS."""
    values = np.asarray(floats, dtype=np.float64)
    if values.shape != (16,):
        raise ValueError(f"a fog export matrix has 16 floats, not {values.shape}")
    return values.reshape(4, 4).T


def fog_rays_at(params, x, y, width=None, height=None):
    """Unit rays from the exported camera through the continuous pixel coordinates (x, y) of the render size (the centre of pixel (i, j) is
    (i + 0.5, j + 0.5), corner (0, 0) is the top left) by `atmoPixelRay`: ndc = p * (2, -2) / extent + (-1, 1), h = M (ndc, 1, 1) with M the
    inverse view-projection, ray = normalise(h.xyz / h.w - camera).  Shape: broadcast(x, y) + (3,)."""
    width = int(params["outputWidth"] if width is None else width)
    height = int(params["outputHeight"] if height is None else height)
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    ndc = np.stack([x * 2.0 / width - 1.0, y * -2.0 / height + 1.0, np.ones_like(x), np.ones_like(x)], axis=-1)
    h = ndc @ _fog_matrix(params["inverseViewProjection"]).T
    direction = h[..., :3] / h[..., 3:4] - np.asarray(params["cameraPosition"], dtype=np.float64)
    return direction / np.linalg.norm(direction, axis=-1, keepdims=True)


def fog_pixel_rays(params, width=None, height=None):
    """(H, W, 3) unit rays through the PIXEL CENTRES of the render size (`outputWidth` x `outputHeight` when not given)."""
    width = int(params["outputWidth"] if width is None else width)
    height = int(params["outputHeight"] if height is None else height)
    return fog_rays_at(params, np.arange(width)[None, :] + 0.5, np.arange(height)[:, None] + 0.5, width, height)


def fog_view_cos(params, rays):
    """max(1e-5, -(V [ray, 0]).z): the cosine between a ray and the view axis (view depth per unit ray distance)."""
    return np.maximum(1e-5, -(np.asarray(rays, dtype=np.float64) @ _fog_matrix(params["view"])[2, :3]))


def fog_prefix(export, cx, cy, view_depth):
    """(L (..., 3), T (...)): `fogPrefix` of shaders/fog_lookup.h (decision 05) for the froxel column (cx, cy) at `view_depth`.  The column
    ray is the one through cell (cx, cy) of the gridX x gridY extent; L = 0, T = 1; where view_depth > near: z = min(floor(log(d / near) /
    log(far / near) * gridZ), gridZ - 1), (L, T) = the integrated record (cx, cy, z - 1) when z > 0, ds = max(0, (d - slice(z / gridZ)) /
    viewCos), L += T source factor(sigma, ds), T *= exp(-sigma ds), slice(u) = near (far / near)^clip(u, 0, 1), factor = ds when sigma ds
    is 0, else (1 - exp(-sigma ds)) / sigma (the exact integral).  The caller clamps the depth to farDistance."""
    params = export["params"]
    gx, gy, gz = int(params["gridX"]), int(params["gridY"]), int(params["gridZ"])
    near, far = float(params["nearDistance"]), float(params["farDistance"])
    cx, cy, depth = np.broadcast_arrays(np.asarray(cx, dtype=np.int64), np.asarray(cy, dtype=np.int64), np.asarray(view_depth, dtype=np.float64))
    cos = fog_view_cos(params, fog_pixel_rays(params, gx, gy))[cy, cx]
    inside = depth > near
    z = np.floor(np.log(np.where(inside, depth, near) / near) / math.log(far / near) * gz)
    z = np.clip(z, 0, gz - 1).astype(np.int64)
    previous = inside & (z > 0)
    record = export["integrated"][np.maximum(z - 1, 0), cy, cx]
    radiance = np.where(previous[..., None], record[..., :3], 0.0)
    transmittance = np.where(previous, record[..., 3], 1.0)
    sigma = export["extinction"][z, cy, cx]
    start = near * (far / near) ** np.clip(z / gz, 0.0, 1.0)
    ds = np.maximum(0.0, (depth - start) / cos)
    tau = sigma * ds
    factor = np.where(tau == 0.0, ds, -np.expm1(-tau) / np.where(tau == 0.0, 1.0, sigma))
    segment = np.where(inside, np.exp(-tau), 1.0)
    radiance = np.where(inside[..., None], radiance + (transmittance * factor)[..., None] * export["source"][z, cy, cx], radiance)
    return radiance, transmittance * segment


def fog_lookup(export, px, py, view_depth):
    """(L (..., 3), T (...)): the four-column blend of `fogLookup` (shaders/fog_lookup.h): coordinate = (pixel + 0.5) / (outputWidth,
    outputHeight) * (gridX, gridY) - 0.5, base = floor, f = coordinate - base, the four corners clamped to the grid, the bilinear
    weights, L = sum w L_k, T = sum w T_k.  `px`, `py` (render pixels, floats allowed) and `view_depth` broadcast."""
    params = export["params"]
    gx, gy = int(params["gridX"]), int(params["gridY"])
    px, py, depth = np.broadcast_arrays(np.asarray(px, dtype=np.float64), np.asarray(py, dtype=np.float64), np.asarray(view_depth, dtype=np.float64))
    coordinate_x = (px + 0.5) / float(params["outputWidth"]) * gx - 0.5
    coordinate_y = (py + 0.5) / float(params["outputHeight"]) * gy - 0.5
    base_x, base_y = np.floor(coordinate_x), np.floor(coordinate_y)
    fraction_x, fraction_y = coordinate_x - base_x, coordinate_y - base_y
    radiance, transmittance = np.zeros(depth.shape + (3,)), np.zeros(depth.shape)
    for corner in range(4):
        bit_x, bit_y = corner & 1, (corner >> 1) & 1
        column_x = np.clip(base_x + bit_x, 0, gx - 1).astype(np.int64)
        column_y = np.clip(base_y + bit_y, 0, gy - 1).astype(np.int64)
        weight = (fraction_x if bit_x else 1.0 - fraction_x) * (fraction_y if bit_y else 1.0 - fraction_y)
        column_l, column_t = fog_prefix(export, column_x, column_y, depth)
        radiance = radiance + weight[..., None] * column_l
        transmittance = transmittance + weight * column_t
    return radiance, transmittance


def fog_camera_params(width, height, position=FOG_CAMERA_POSITION, target=FOG_CAMERA_TARGET, fov_y_degrees=FOG_FOV_Y_DEGREES, near=0.1):
    """A params dict (the keys the pane masks read: outputWidth / outputHeight, view, inverseViewProjection, cameraPosition) of the analytic
    camera of the fog-pane rigs: a pinhole at `position` looking at `target`, up +y, vertical field of view `fov_y_degrees`, the infinite
    reverse-Z projection of the engine (clip z = near, clip w = view depth).  For the keys without an export (fog-pane-400 runs `--fog off`)."""
    position = np.asarray(position, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - position
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = right, up, -forward
    view[:3, 3] = -view[:3, :3] @ position
    focal = 1.0 / math.tan(math.radians(fov_y_degrees) / 2.0)
    projection = np.zeros((4, 4))
    projection[0, 0], projection[1, 1], projection[2, 3], projection[3, 2] = focal * height / width, focal, near, -1.0
    inverse = np.linalg.inv(projection @ view)
    return {"outputWidth": int(width), "outputHeight": int(height), "view": view.T.reshape(-1).tolist(),
            "inverseViewProjection": inverse.T.reshape(-1).tolist(), "cameraPosition": position.tolist()}


def fog_pane_hit(params, rays, pane):
    """(t, inside) of the unit rays from the exported camera against `pane` = (name, centre, half extents): the plane z = centre z,
    |x - cx| <= hx, |y - cy| <= hy, t > 0; t is the ray distance (meaningful where inside)."""
    _, centre, half = pane
    camera = np.asarray(params["cameraPosition"], dtype=np.float64)
    rays = np.asarray(rays, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (centre[2] - camera[2]) / rays[..., 2]
        x, y = camera[0] + t * rays[..., 0], camera[1] + t * rays[..., 1]
        inside = (t > 0.0) & (np.abs(x - centre[0]) <= half[0]) & (np.abs(y - centre[1]) <= half[1])
    return t, inside


def fog_pane_masks(params, panes=FOG_PANES, width=None, height=None):
    """{name: (mask, roi, t)} per pane: `mask` = the pixel centre's ray meets the pane, `roi` = all FOUR corners of the pixel meet it (the
    1-pixel silhouette band is the mask minus the roi), `t` = the ray distance at the centre (0 outside the mask).  Pixel (i, j) has the
    corners (i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1) in render pixels."""
    width = int(params["outputWidth"] if width is None else width)
    height = int(params["outputHeight"] if height is None else height)
    centres = fog_pixel_rays(params, width, height)
    corners = fog_rays_at(params, np.arange(width + 1)[None, :], np.arange(height + 1)[:, None], width, height)
    masks = {}
    for pane in panes:
        t, mask = fog_pane_hit(params, centres, pane)
        _, corner = fog_pane_hit(params, corners, pane)
        roi = corner[:-1, :-1] & corner[1:, :-1] & corner[:-1, 1:] & corner[1:, 1:]
        masks[pane[0]] = (mask, roi, np.where(mask, t, 0.0))
    return masks


def _fog_check_size(params, image, what):
    shape = np.asarray(image).shape
    if shape[:2] != (int(params["outputHeight"]), int(params["outputWidth"])):
        raise ValueError(f"{what}: image size {shape[1]} x {shape[0]} differs from the render size {params['outputWidth']} x {params['outputHeight']}")


def fog1_reference(background, export, panes, colour=FOG_PANE_COLOUR, alpha=FOG_PANE_ALPHA):
    """(H, W, 3): `background` outside the masks; on a pane pixel `(1 - a) bg + a (C T + L)` with (L, T) = fog_lookup at the pane's analytic
    view depth min(farDistance, t viewCos) (the engine uses 1 / position.w, the same quantity).  `panes` = the masks of fog_pane_masks."""
    params = export["params"]
    _fog_check_size(params, background, "fog1_reference")
    image = np.array(background, dtype=np.float64)
    cos = fog_view_cos(params, fog_pixel_rays(params, image.shape[1], image.shape[0]))
    colour = np.asarray(colour, dtype=np.float64)
    for mask, _, t in panes.values():
        rows, columns = np.nonzero(mask)
        depth = np.minimum(float(params["farDistance"]), t[rows, columns] * cos[rows, columns])
        radiance, transmittance = fog_lookup(export, columns, rows, depth)
        image[rows, columns] = (1.0 - alpha) * image[rows, columns] + alpha * (colour * transmittance[:, None] + radiance)
    return image


def fog2_reference(background, params, oracle, panes, colour=FOG_PANE_COLOUR, alpha=FOG_PANE_ALPHA, extinction_scale=1.0):
    """FOG-2: fog1_reference's expression with the analytic homogeneous medium T = exp(-sigma s), L = J (1 - T) / sigma (the formula of
    `homogeneous_fog`, tools/temporal_light_metrics.py:237-244, written here so that this module stays importable alone), s = the ray
    distance to the pane, sigma = fixture_extinction_m_inv * extinction_scale, J = fixture_source of the oracle's settings."""
    _fog_check_size(params, background, "fog2_reference")
    sigma = float(oracle["settings"]["fixture_extinction_m_inv"]) * extinction_scale
    source = np.asarray(oracle["settings"]["fixture_source"], dtype=np.float64)
    image = np.array(background, dtype=np.float64)
    colour = np.asarray(colour, dtype=np.float64)
    for mask, _, t in panes.values():
        rows, columns = np.nonzero(mask)
        distance = t[rows, columns]
        transmittance = np.exp(-sigma * distance)
        factor = -np.expm1(-sigma * distance) / sigma if sigma > 0.0 else distance
        image[rows, columns] = (1.0 - alpha) * image[rows, columns] + alpha * (colour * transmittance[:, None] + source * factor[:, None])
    return image


def fog_pane_error(candidate, reference, masks, thresholds):
    """{"panes": {name: {mask_pixels, roi_pixels, kept_fraction, void, floor, p99, mean}}, "void", "max_p99", "max_mean"}: per pane the
    relative luminance error of decision 12 over the roi (`relative_error`, the floor of `common.floor_fraction`), p99 by numpy's linear
    percentile, mean the arithmetic mean; void = kept fraction below `common.roi_min_fraction` (an empty roi is void with p99 / mean 0)."""
    common = thresholds["common"]
    panes = {}
    for name, (mask, roi, _) in masks.items():
        mask_pixels, roi_pixels = int(np.count_nonzero(mask)), int(np.count_nonzero(roi))
        kept = roi_pixels / mask_pixels if mask_pixels else 0.0
        floor, p99, mean = 0.0, 0.0, 0.0
        if roi_pixels:
            e, floor = relative_error(candidate, reference, roi, common["floor_fraction"])
            floor, p99, mean = float(floor), float(np.percentile(e, 99)), float(e.mean())
        panes[name] = {"mask_pixels": mask_pixels, "roi_pixels": roi_pixels, "kept_fraction": float(kept),
                       "void": bool(kept < common["roi_min_fraction"]), "floor": floor, "p99": p99, "mean": mean}
    return {"panes": panes, "void": any(p["void"] for p in panes.values()), "max_p99": max((p["p99"] for p in panes.values()), default=0.0),
            "max_mean": max((p["mean"] for p in panes.values()), default=0.0)}


def fog_black_validation(black_capture, black_export, black_masks, thresholds):
    """The ticket's independent validation: with a = 1 and C = 0 the reference of a pane pixel is L of fog_lookup at the pane depth, which
    the engine's fog of the opaque black quads (`fog-pane-black`) must reproduce: {"p99": per pane, "limit", "void", "ok": every p99 <=
    gates.fog1.p99 / 3}."""
    reference = fog1_reference(np.zeros(np.asarray(black_capture).shape, dtype=np.float64), black_export, black_masks, colour=(0.0, 0.0, 0.0), alpha=1.0)
    error = fog_pane_error(black_capture, reference, black_masks, thresholds)
    limit = float(thresholds["gates"]["fog1"]["p99"]) / 3.0
    p99 = {name: pane["p99"] for name, pane in error["panes"].items()}
    return {"p99": p99, "limit": limit, "void": error["void"], "ok": bool(all(value <= limit for value in p99.values()))}


def fog_command(args):
    """`f16_reference.py fog`: the JSON of fog_pane_error (and of the black validation) for one candidate capture; exit 0 for a computed
    result (the judgement is the key's), ReferenceRefused (exit 2) for a usage error."""
    if (args.black is None) != (args.black_export is None):
        raise ReferenceRefused("--black and --black-export go together")
    if args.model == "homogeneous" and args.oracle is None:
        raise ReferenceRefused("--model homogeneous needs --oracle JSON")
    if args.model != "homogeneous" and (args.oracle is not None or args.extinction_scale != 1.0):
        raise ReferenceRefused("--oracle and --extinction-scale belong to --model homogeneous")
    thresholds = load_thresholds()
    export = read_fog_export(args.export)
    panes = FOG_PANE_400 if args.rig == "fog-pane-400" else FOG_PANES
    masks = fog_pane_masks(export["params"], panes)
    candidate, background = read_pfm(args.candidate), read_pfm(args.background)
    _fog_check_size(export["params"], candidate, "--candidate")
    if args.model == "homogeneous":
        oracle = json.loads(pathlib.Path(args.oracle).read_text())
        reference = fog2_reference(background, export["params"], oracle, masks, extinction_scale=args.extinction_scale)
    else:
        reference = fog1_reference(background, export, masks)
    document = {"rig": args.rig, "model": args.model, "error": fog_pane_error(candidate, reference, masks, thresholds)}
    if args.black is not None:
        black_export = read_fog_export(args.black_export)
        document["validation"] = fog_black_validation(read_pfm(args.black), black_export, fog_pane_masks(black_export["params"], panes), thresholds)
    if args.out is not None:
        pathlib.Path(args.out).mkdir(parents=True, exist_ok=True)
        (pathlib.Path(args.out) / "fog.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(json.dumps(document, sort_keys=True))
    return 0
# end ticket 17 (brief 17b)


# --- command line -------------------------------------------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("blend")
    b.add_argument("snapshot", type=pathlib.Path)
    b.add_argument("--background", type=pathlib.Path, required=True)
    b.add_argument("--out", type=pathlib.Path, required=True)
    b.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    b.add_argument("--controls", nargs="*", default=[])
    v = sub.add_parser("validity")
    v.add_argument("refdir", type=pathlib.Path)
    v.add_argument("--opaque", type=pathlib.Path, required=True)
    v.add_argument("--opaque-snapshot", type=pathlib.Path, default=None)
    d = sub.add_parser("decal")
    d.add_argument("snapshot", type=pathlib.Path)
    d.add_argument("--rig", choices=DECAL_RIG_NAMES + DECAL_TEXTURED_RIG_NAMES + DECAL_ORDER_RIG_NAMES + DECAL_ATTACHED_RIG_NAMES + DECAL_NORMAL_RIG_NAMES, required=True)  # ticket 39 (brief 39b); ticket 41 (brief 41b); ticket 40 (brief 40b)
    d.add_argument("--scale", type=float, default=1.0)
    d.add_argument("--out", type=pathlib.Path, required=True)
    d.add_argument("--textured", action="store_true")  # ticket 39 (brief 39b): the textured reference needs the three options below
    d.add_argument("--positions", type=pathlib.Path, default=None)
    d.add_argument("--valid", type=pathlib.Path, default=None)
    d.add_argument("--mip-scale", type=float, default=1.0)
    d.add_argument("--normal", action="store_true")  # ticket 40 (brief 40b): the normal reference needs --away
    d.add_argument("--away", type=pathlib.Path, default=None)  # ticket 40 (brief 40b): the guide-normal capture of the `-away` scene
    f = sub.add_parser("fog")  # ticket 17 (brief 17b)
    f.add_argument("--candidate", type=pathlib.Path, required=True)  # ticket 17 (brief 17b)
    f.add_argument("--background", type=pathlib.Path, required=True)  # ticket 17 (brief 17b)
    f.add_argument("--export", type=pathlib.Path, required=True)  # ticket 17 (brief 17b)
    f.add_argument("--black", type=pathlib.Path, default=None)  # ticket 17 (brief 17b)
    f.add_argument("--black-export", type=pathlib.Path, default=None)  # ticket 17 (brief 17b)
    f.add_argument("--model", choices=["export", "homogeneous"], default="export")  # ticket 17 (brief 17b)
    f.add_argument("--oracle", type=pathlib.Path, default=None)  # ticket 17 (brief 17b)
    f.add_argument("--extinction-scale", type=float, default=1.0)  # ticket 17 (brief 17b)
    f.add_argument("--rig", choices=["fog-pane", "fog-pane-400"], default="fog-pane")  # ticket 17 (brief 17b)
    f.add_argument("--out", type=pathlib.Path, default=None)  # ticket 17 (brief 17b)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fog":  # ticket 17 (brief 17b)
            return fog_command(args)  # ticket 17 (brief 17b)
        if args.command == "blend":
            result = blend(args.snapshot, read_pfm(args.background), rows=args.rows, controls=args.controls)
            write_blend(result, args.out)
            s = result.summary
            print(json.dumps({"covered_pixels": s["covered_pixels"], "excluded_fraction": s["excluded_fraction"], "overflow_pixels": s["overflow_pixels"],
                              "summary": str(pathlib.Path(args.out) / "summary.json"), "tie_pixels": s["tie_pixels"]}, sort_keys=True))
            return 0
        if args.command == "decal" and args.normal:  # ticket 40 (brief 40b)
            if args.rig not in DECAL_NORMAL_RIG_NAMES:
                raise ReferenceRefused(f"--normal needs a normal rig ({', '.join(DECAL_NORMAL_RIG_NAMES)}), not {args.rig!r}")
            if args.away is None:
                raise ReferenceRefused("--normal needs --away")
            away = read_pfm(args.away)
            reference = decal_normal_reference(args.snapshot, args.rig, away)
            validation = decal_normal_validate(args.snapshot, args.rig, away)
            out = pathlib.Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / "decal-normal.npz", **reference)
            summary = {"rig": args.rig, "validation": validation, "roi_pixels": int(reference["roi"].sum()),
                       "inside_pixels": int(reference["inside"].sum()), "band_pixels": int(reference["band"].sum())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
            print(json.dumps({"rig": args.rig, "summary": str(out / "summary.json")}, sort_keys=True))
            return 0
        if args.command == "decal" and args.textured:  # ticket 39 (brief 39b)
            if args.rig not in DECAL_TEXTURED_RIG_NAMES:
                raise ReferenceRefused(f"--textured needs a textured rig ({', '.join(DECAL_TEXTURED_RIG_NAMES)}), not {args.rig!r}")
            if args.positions is None or args.valid is None:
                raise ReferenceRefused("--textured needs --positions and --valid")
            positions = read_pfm(args.positions)
            valid = (read_pfm(args.valid) != 0).any(axis=2)
            reference = decal_textured_reference(args.snapshot, positions, valid, args.rig, args.mip_scale)
            validation = decal_textured_validate(args.snapshot, args.mip_scale)
            plane = reference["plane"].astype(np.int64)
            names = ("floor", "wall", "box-top", "box-x-min", "box-x-max", "box-z-min", "box-z-max")
            out = pathlib.Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / "decal-textured.npz", **reference)
            summary = {"rig": args.rig, "mip_scale": args.mip_scale, "ok": validation["ok"], "validation_c": validation,
                       "planes": {name: int((plane == k).sum()) for k, name in enumerate(names)}, "no_plane": int((valid & (plane < 0)).sum()),
                       "covered_pixels": int((reference["inside"] != 0).sum())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
            print(json.dumps({"ok": validation["ok"], "rig": args.rig, "summary": str(out / "summary.json")}, sort_keys=True))
            return 0 if validation["ok"] else 1
        if args.command == "decal" and args.rig in DECAL_ATTACHED_RIG_NAMES:  # ticket 41 (brief 41b)
            reference = decal_reference(args.snapshot, args.rig, args.scale)
            validation = decal_attached_validate(args.snapshot, args.rig, read_pfm(args.positions) if args.positions else None)
            out = pathlib.Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / "decal.npz", **reference)
            summary = {"rig": args.rig, "scale": args.scale, "ok": validation["ok"], "validation_a": validation["validation_a"],
                       "validation_b": validation["validation_b"], "covered_pixels": int((reference["inside"] != 0).sum()),
                       "foreign_pixels": int((reference["foreign"] != 0).sum())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
            print(json.dumps({"ok": validation["ok"], "rig": args.rig, "summary": str(out / "summary.json")}, sort_keys=True))
            return 0 if validation["ok"] else 1
        if args.command == "decal":
            reference = decal_reference(args.snapshot, args.rig, args.scale)
            validation = decal_validate_areas(args.snapshot, args.rig, reference)
            out = pathlib.Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / "decal.npz", **reference)
            summary = {"rig": args.rig, "scale": args.scale, "ok": validation["ok"], "footprints": validation["footprints"],
                       "degenerate_violations": validation["degenerate_violations"], "covered_pixels": int((reference["inside"] != 0).sum())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
            print(json.dumps({"ok": validation["ok"], "rig": args.rig, "summary": str(out / "summary.json")}, sort_keys=True))
            return 0 if validation["ok"] else 1
        document = validity(args.refdir, args.opaque, args.opaque_snapshot)
        print(json.dumps({"control_fails_gate": document["control_fails_gate"], "differing_pixels": document["differing_pixels"],
                          "exit_code": document["exit_code"], "met": document["met"], "roi_fraction": document["roi_fraction"]}, sort_keys=True))
        return document["exit_code"]
    except (ReferenceRefused, OSError, KeyError, ValueError, json.JSONDecodeError, struct.error) as error:
        print(f"f16_reference: refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
