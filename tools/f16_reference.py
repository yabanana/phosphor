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


def blend(snapshot, background, rows=DEFAULT_ROWS, controls=()):
    snap = read_snapshot(snapshot)
    analysis = analyse(snap, rows)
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


def _decal_read_pfm(path):
    raise ReferenceRefused("not written")


def decal_textured_textures(snapshot):
    raise ReferenceRefused("not written")


def decal_surfaces(positions, valid, camera):
    raise ReferenceRefused("not written")


def _decal_plane_hit(eye, d, normal, offset):
    raise ReferenceRefused("not written")


def _decal_position_gradients(eye, ray_dx, ray_dy, normal, t, point):
    raise ReferenceRefused("not written")


def _decal_uv_gradients(dpdx, dpdy, rotation, extent, grazing):
    raise ReferenceRefused("not written")


def _decal_lod(gradients, width, height, mip_scale, grazing):
    raise ReferenceRefused("not written")


def _decal_sample(chain, u, v, lod):
    raise ReferenceRefused("not written")


def _decal_depth_edges(depth, ok):
    raise ReferenceRefused("not written")


def decal_textured_reference(snapshot, positions, valid, rig, mip_scale, table=None, textures=None):
    raise ReferenceRefused("not written")


def decal_textured_validate(snapshot, mip_scale, table=None):
    raise ReferenceRefused("not written")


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
    d.add_argument("--rig", choices=DECAL_RIG_NAMES, required=True)
    d.add_argument("--scale", type=float, default=1.0)
    d.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "blend":
            result = blend(args.snapshot, read_pfm(args.background), rows=args.rows, controls=args.controls)
            write_blend(result, args.out)
            s = result.summary
            print(json.dumps({"covered_pixels": s["covered_pixels"], "excluded_fraction": s["excluded_fraction"], "overflow_pixels": s["overflow_pixels"],
                              "summary": str(pathlib.Path(args.out) / "summary.json"), "tie_pixels": s["tie_pixels"]}, sort_keys=True))
            return 0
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
