"""F17 ticket 30: numpy model of the motion blur stage (decisions D09 and D10), the exact box filter, layered scenes,
the literal export of the C++ twin and the CPU rehearsal of gate MBL-1.

Independent of the engine: no file under src/ or shaders/ is read.  numpy and f17_fixtures are imported inside the
functions that use them, so this module imports in an interpreter without numpy.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

MIN_HALF_SPREAD = 0.5
EPSILON = 1e-5
DEPTH_SCALE = 1.0
MAX_SAMPLES = 32
MAX_TILE = 64
MUTANTS = ('blur-scale', 'blur-sign', 'blur-stale', 'blur-sky', 'blur-depth')


def _check_mutant(mutant):
    if mutant is not None and mutant not in MUTANTS:
        raise ValueError(f"unknown mutant {mutant!r}")


def hash24(px, py, frame):
    """The 24-bit integer hash of item 1; a number gives an int, an array gives an array of uint64."""
    import numpy
    mask = numpy.uint64(0xFFFFFFFF)

    def u(v):
        return numpy.asarray(v).astype(numpy.uint64)

    h = ((u(px) * numpy.uint64(0x9E3779B1)) & mask) ^ ((u(py) * numpy.uint64(0x85EBCA77)) & mask) \
        ^ ((u(frame) * numpy.uint64(0xC2B2AE3D)) & mask)
    h = h ^ (h >> numpy.uint64(16))
    h = (h * numpy.uint64(0x7FEB352D)) & mask
    h = h ^ (h >> numpy.uint64(15))
    h = (h * numpy.uint64(0x846CA68B)) & mask
    h = h ^ (h >> numpy.uint64(16))
    h = h >> numpy.uint64(8)
    return int(h) if h.ndim == 0 else h


def jitter(px, py, frame):
    """hash24 / 2^24, in [0, 1)."""
    import numpy
    h = hash24(px, py, frame)
    return h / 2.0 ** 24 if isinstance(h, int) else h.astype(numpy.float64) / 2.0 ** 24


def blur_vector(motion, render_to_output, shutter, max_radius, gate=1.0, mutant=None):
    """Item 2: the blur vector in output pixels of motion samples (a pair, or an array with the pair last)."""
    import numpy
    _check_mutant(mutant)
    if mutant == 'blur-stale':
        gate = 1.0
    m = numpy.asarray(motion, dtype=numpy.float64)
    ux = m[..., 0] / render_to_output[0]
    uy = m[..., 1] / render_to_output[1]
    vx = ux * shutter * gate
    vy = uy * shutter * gate
    if mutant == 'blur-scale':
        vx, vy = vx * 0.5, vy * 0.5
    if mutant == 'blur-sign':
        vy = -vy
    qx = vx / 2
    qy = vy / 2
    length = numpy.hypot(qx, qy)
    h = numpy.maximum(numpy.minimum(length, max_radius), MIN_HALF_SPREAD)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        k = 2 * h / (length + EPSILON)
    return numpy.stack((qx * k, qy * k), axis=-1)


def sky_motion(render_position, render_size, current, previous, mutant=None):
    """Item 3: the motion of a sky pixel, the previous-frame position of the point at infinity."""
    import numpy
    _check_mutant(mutant)
    pos = numpy.asarray(render_position, dtype=numpy.float64)
    big_x, big_y = pos[..., 0], pos[..., 1]
    width, height = render_size
    c = [float(v) for v in current]
    p = [float(v) for v in previous]
    nx = 2 * big_x / width - 1
    ny = 1 - 2 * big_y / height
    a = (c[0] - nx * c[3], c[4] - nx * c[7], c[8] - nx * c[11])
    b = (c[1] - ny * c[3], c[5] - ny * c[7], c[9] - ny * c[11])
    d = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    length = numpy.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    with numpy.errstate(divide='ignore', invalid='ignore'):
        dx, dy, dz = d[0] / length, d[1] / length, d[2] / length
    ok = length > 0
    w = c[3] * dx + c[7] * dy + c[11] * dz
    flip = w < 0
    dx, dy, dz, w = (numpy.where(flip, -dx, dx), numpy.where(flip, -dy, dy), numpy.where(flip, -dz, dz),
                     numpy.where(flip, -w, w))
    ok = ok & (w > 1e-6)
    pw = p[3] * dx + p[7] * dy + p[11] * dz
    ok = ok & (pw > 1e-6)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        px = (p[0] * dx + p[4] * dy + p[8] * dz) / pw
        py = (p[1] * dx + p[5] * dy + p[9] * dz) / pw
    mx = numpy.where(ok, (px - nx) * width / 2, 0.0)
    my = numpy.where(ok, (py - ny) * (-height / 2), 0.0)
    if mutant == 'blur-sky':
        mx, my = numpy.zeros_like(mx), numpy.zeros_like(my)
    return numpy.stack((mx, my), axis=-1)


def _grid(vector, tile):
    """Tile candidates: (tiles_y, tiles_x, tile * tile, 2) vectors and their squared lengths (-1 outside the image)."""
    import numpy
    v = numpy.asarray(vector, dtype=numpy.float64)
    h, w = v.shape[:2]
    ty, tx = -(-h // tile), -(-w // tile)
    padded = numpy.zeros((ty * tile, tx * tile, 2))
    padded[:h, :w] = v
    sq = (padded ** 2).sum(axis=-1)
    sq[h:, :] = -1.0
    sq[:, w:] = -1.0
    cand = padded.reshape(ty, tile, tx, tile, 2).transpose(0, 2, 1, 3, 4).reshape(ty, tx, tile * tile, 2)
    sq = sq.reshape(ty, tile, tx, tile).transpose(0, 2, 1, 3).reshape(ty, tx, tile * tile)
    return cand, sq


def tile_max(vector, tile):
    """Item 4: the longest vector of each tile, the first in row-major order on a tie."""
    import numpy
    cand, sq = _grid(vector, tile)
    best = numpy.argmax(sq, axis=-1)
    ty, tx = best.shape
    return cand[numpy.arange(ty)[:, None], numpy.arange(tx)[None, :], best]


def neighbour_max(tiles):
    """Item 4: the longest of the 3 x 3 tile neighbourhood, scanned j outer, i inner, the first on a tie."""
    import numpy
    t = numpy.asarray(tiles, dtype=numpy.float64)
    ty, tx = t.shape[:2]
    padded = numpy.zeros((ty + 2, tx + 2, 2))
    padded[1:-1, 1:-1] = t
    sq = (padded ** 2).sum(axis=-1)
    sq[0, :] = sq[-1, :] = -1.0
    sq[:, 0] = sq[:, -1] = -1.0
    best = numpy.zeros((ty, tx, 2))
    best_sq = numpy.full((ty, tx), -1.0)
    for j in (-1, 0, 1):
        for i in (-1, 0, 1):
            cs = sq[1 + j:1 + j + ty, 1 + i:1 + i + tx]
            cv = padded[1 + j:1 + j + ty, 1 + i:1 + i + tx]
            better = cs > best_sq
            best = numpy.where(better[..., None], cv, best)
            best_sq = numpy.where(better, cs, best_sq)
    return best


def depth_weights(d_centre, d_sample, near, mutant=None):
    """Item 5: (background, foreground) weights of a sample against the centre pixel ([R122] slide 62)."""
    import numpy
    _check_mutant(mutant)
    dc = numpy.asarray(d_centre, dtype=numpy.float64)
    ds = numpy.asarray(d_sample, dtype=numpy.float64)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        dz = near / ds - near / dc
    bg = numpy.clip(0.5 + DEPTH_SCALE * dz, 0.0, 1.0)
    fg = numpy.clip(0.5 - DEPTH_SCALE * dz, 0.0, 1.0)
    sky_sample = ds <= 0
    sky_centre = dc <= 0
    bg = numpy.where(sky_sample & sky_centre, 0.5, numpy.where(sky_sample, 1.0, numpy.where(sky_centre, 0.0, bg)))
    fg = numpy.where(sky_sample & sky_centre, 0.5, numpy.where(sky_sample, 0.0, numpy.where(sky_centre, 1.0, fg)))
    if mutant == 'blur-depth':
        bg, fg = fg, bg
    return numpy.stack((bg, fg), axis=-1)


def spread(offset, half_spread):
    """clamp(half_spread - offset + 1, 0, 1) ([R122] slide 62, scale 1)."""
    import numpy
    return numpy.clip(numpy.asarray(half_spread, dtype=numpy.float64) - numpy.asarray(offset, dtype=numpy.float64) + 1.0,
                      0.0, 1.0)


def sample_weight(d_centre, d_sample, h_centre, h_sample, offset, near, mutant=None):
    """Item 5: the weight of one sample ([R122] slide 63)."""
    w = depth_weights(d_centre, d_sample, near, mutant)
    return w[..., 0] * spread(offset, h_centre) + w[..., 1] * spread(offset, h_sample)


def gather(color, vector, depth, neighbour, tile, samples, frame, near, mutant=None, jitter_override=None):
    """Item 6: the gather of every output pixel ([R122] slide 64 written out, [R123] Listing 1)."""
    import numpy
    _check_mutant(mutant)
    color = numpy.asarray(color, dtype=numpy.float64)
    vector = numpy.asarray(vector, dtype=numpy.float64)
    depth = numpy.asarray(depth, dtype=numpy.float64)
    neighbour = numpy.asarray(neighbour, dtype=numpy.float64)
    h, w = color.shape[:2]
    py, px = numpy.mgrid[0:h, 0:w]
    vn = neighbour[py // tile, px // tile]
    active = numpy.hypot(vn[..., 0], vn[..., 1]) / 2 > MIN_HALF_SPREAD + EPSILON
    n = min(max(int(samples), 1), MAX_SAMPLES)
    if jitter_override is not None:
        j = numpy.full((h, w), float(jitter_override))
    else:
        j = jitter(px, py, frame)
    half = numpy.hypot(vector[..., 0], vector[..., 1]) / 2
    acc = numpy.zeros_like(color)
    for i in range(n):
        k = (((i + j) / n) * 2 - 1) / 2
        ox, oy = vn[..., 0] * k, vn[..., 1] * k
        qx = numpy.floor(px + 0.5 + ox).astype(numpy.int64)
        qy = numpy.floor(py + 0.5 + oy).astype(numpy.int64)
        inside = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
        cx, cy = numpy.clip(qx, 0, w - 1), numpy.clip(qy, 0, h - 1)
        weight = sample_weight(depth, depth[cy, cx], half, half[cy, cx], numpy.hypot(ox, oy), near, mutant)
        weight = numpy.where(inside, weight, 0.0)
        acc = acc + weight[..., None] * (color[cy, cx] - color)
    return numpy.where(active[..., None], color + acc / n, color)


def _shifted(color, dx, dy):
    """color[y + dy, x + dx], or color[y, x] where that falls outside the image (the weight-0 rule of item 6)."""
    import numpy
    h, w = color.shape[:2]
    ys = numpy.arange(h)[:, None] + dy
    xs = numpy.arange(w)[None, :] + dx
    inside = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
    picked = color[numpy.clip(ys, 0, h - 1), numpy.clip(xs, 0, w - 1)]
    return numpy.where(inside[..., None], picked, color)


def box_filter(color, vector):
    """Item 8: the exact box filter of the constant vector (vx, vy), length L > 0, of every pixel."""
    import numpy
    color = numpy.asarray(color, dtype=numpy.float64)
    vx, vy = float(vector[0]), float(vector[1])
    if numpy.hypot(vx, vy) == 0:
        return numpy.array(color, copy=True)
    # Position along the segment: X + u * (vx, vy), u in [-1/2, 1/2].  Every pixel centre has the fractional part 0.5,
    # so the integer lines are crossed at the same u for every pixel: u = (n + 0.5) / v.
    cuts = {-0.5, 0.5}
    for v in (vx, vy):
        if v != 0:
            bound = int(numpy.ceil(abs(v))) + 1
            for n in range(-bound, bound + 1):
                u = (n + 0.5) / v
                if -0.5 < u < 0.5:
                    cuts.add(u)
    cuts = sorted(cuts)
    out = numpy.zeros_like(color)
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b <= a:
            continue
        mid = 0.5 * (a + b)
        dx = int(numpy.floor(0.5 + mid * vx))
        dy = int(numpy.floor(0.5 + mid * vy))
        out = out + (b - a) * _shifted(color, dx, dy)
    return out


def _lookup(output_size, motion, depth, current, previous, mutant):
    """Depth and motion of the render pixel under every output pixel (sky pixels take sky_motion), item 7."""
    import numpy
    oh, ow = output_size
    rh, rw = motion.shape[:2]
    rx, ry = rw / ow, rh / oh
    py, px = numpy.mgrid[0:oh, 0:ow]
    rpx, rpy = (px + 0.5) * rx, (py + 0.5) * ry
    cx = numpy.clip(numpy.floor(rpx).astype(numpy.int64), 0, rw - 1)
    cy = numpy.clip(numpy.floor(rpy).astype(numpy.int64), 0, rh - 1)
    d = depth[cy, cx]
    m = motion[cy, cx]
    if current is not None and previous is not None:
        sky = sky_motion(numpy.stack((rpx, rpy), axis=-1), (rw, rh), current, previous, mutant)
        m = numpy.where((d == 0)[..., None], sky, m)
    return d, m


def stage(color, motion, depth, shutter, max_radius, samples, frame, near, current=None, previous=None, gate=1.0,
          storage='exact', mutant=None):
    """Item 7: the whole stage; returns vector, depth, tile_max, neighbour_max, out and the tile side."""
    import math

    import numpy
    _check_mutant(mutant)
    if storage not in ('exact', 'half'):
        raise ValueError(f"unknown storage {storage!r}")

    def store(a):
        return a.astype(numpy.float16).astype(numpy.float64) if storage == 'half' else a

    color = store(numpy.asarray(color, dtype=numpy.float64))
    motion = numpy.asarray(motion, dtype=numpy.float64)
    depth = numpy.asarray(depth, dtype=numpy.float64)
    oh, ow = color.shape[:2]
    rh, rw = motion.shape[:2]
    rx, ry = rw / ow, rh / oh
    tile = min(max(math.ceil(max_radius), 1), MAX_TILE)
    d, m = _lookup((oh, ow), motion, depth, current, previous, mutant)
    vector = store(blur_vector(m, (rx, ry), shutter, max_radius, gate, mutant))
    depth_out = store(d)
    tiles = store(tile_max(vector, tile))
    neighbours = store(neighbour_max(tiles))
    out = store(gather(color, vector, depth_out, neighbours, tile, samples, frame, near, mutant))
    return {"vector": vector, "depth": depth_out, "tile_max": tiles, "neighbour_max": neighbours, "out": out,
            "tile": tile}


def _inside(rect, x, y):
    return (x >= rect[0]) & (x < rect[2]) & (y >= rect[1]) & (y < rect[3])


def render(scene, tau):
    """Item 9: colour, depth and motion of the layered scene at the time offset tau (frames)."""
    import numpy
    width, height = scene["size"]
    background = numpy.asarray(scene["background"], dtype=numpy.float64)
    margin = (background.shape[1] - width) // 2
    py, px = numpy.mgrid[0:height, 0:width]
    xc, yc = px + 0.5, py + 0.5
    obj = scene.get("object")
    on_object = _inside(obj["rect"], xc - obj["velocity"][0] * tau, yc - obj["velocity"][1] * tau) if obj else \
        numpy.zeros((height, width), dtype=bool)
    bvx, bvy = scene["background_velocity"]
    col = numpy.floor(xc - bvx * tau).astype(numpy.int64) + margin
    row = numpy.floor(yc - bvy * tau).astype(numpy.int64)
    used = ~on_object
    if used.any():
        bad = used & ((col < 0) | (col >= background.shape[1]) | (row < 0) | (row >= background.shape[0]))
        if bad.any():
            raise IndexError(f"background index outside the array at pixel {tuple(int(v[0]) for v in numpy.nonzero(bad))[::-1]}")
    ci, ri = numpy.clip(col, 0, background.shape[1] - 1), numpy.clip(row, 0, background.shape[0] - 1)
    color = background[ri, ci]
    depth = numpy.full((height, width), float(scene["background_depth"]))
    vel = numpy.zeros((height, width, 2))
    vel[..., 0], vel[..., 1] = bvx, bvy
    far = scene.get("far")
    if far is not None:
        mask = numpy.asarray(scene["background_mask"], dtype=bool)
        if used.any() and (col[used].max() >= mask.shape[1] or row[used].max() >= mask.shape[0]):
            raise IndexError("background_mask index outside the array")
        gap = ~mask[ri, ci] & used
        color = numpy.where(gap[..., None], numpy.asarray(far["color"], dtype=numpy.float64), color)
        depth = numpy.where(gap, float(far["depth"]), depth)
        vel = numpy.where(gap[..., None], 0.0, vel)
    if obj is not None:
        color = numpy.where(on_object[..., None], numpy.asarray(obj["color"], dtype=numpy.float64), color)
        depth = numpy.where(on_object, float(obj["depth"]), depth)
        vel = numpy.where(on_object[..., None], numpy.asarray(obj["velocity"], dtype=numpy.float64), vel)
    pane = scene.get("pane")
    if pane is not None:
        covered = _inside(pane["rect"], xc - pane["velocity"][0] * tau, yc - pane["velocity"][1] * tau)
        alpha = float(pane["alpha"])
        mixed = alpha * numpy.asarray(pane["color"], dtype=numpy.float64) + (1 - alpha) * color
        color = numpy.where(covered[..., None], mixed, color)
    return {"color": color, "depth": depth, "motion": -vel}


def accumulate(scene, n, shutter):
    """Item 9: the mean of n sub-frames at the stratum centres of a shutter interval centred on the frame time."""
    import numpy
    total = 0.0
    for i in range(n):
        total = total + render(scene, shutter * ((i + 0.5) / n - 0.5))["color"]
    return numpy.asarray(total) / n


TWIN_OUTPUT = (16, 8)
TWIN_RENDER = (8, 4)
TWIN_SHUTTER = 0.5
TWIN_RADIUS = 1.7
TWIN_SAMPLES = 4
TWIN_FRAMES = (0, 5)
TWIN_NEAR = 0.05
TOLERANCE = 2.0 ** -13
AMBIGUITY = 1 / 1024


def _view_projection(yaw_degrees, aspect, near):
    """Column-major projection * view of a camera at the origin with the given yaw, pitch 0 (the formulas of the sky test)."""
    import math
    y = math.radians(yaw_degrees)
    front = (math.cos(y), 0.0, math.sin(y))
    cx, cy, cz = front[1] * 0 - front[2] * 1, front[2] * 0 - front[0] * 0, front[0] * 1 - front[1] * 0
    n = math.sqrt(cx * cx + cy * cy + cz * cz)
    right = (cx / n, cy / n, cz / n)
    up = (right[1] * front[2] - right[2] * front[1], right[2] * front[0] - right[0] * front[2],
          right[0] * front[1] - right[1] * front[0])
    view = [right[0], up[0], -front[0], 0, right[1], up[1], -front[1], 0, right[2], up[2], -front[2], 0, 0, 0, 0, 1]
    g = 1 / math.tan(math.radians(30))
    proj = [0.0] * 16
    proj[0], proj[5], proj[11], proj[14] = g / aspect, g, -1.0, near
    return [sum(proj[k * 4 + r] * view[c * 4 + k] for k in range(4)) for c in range(4) for r in range(4)]


def _check_unambiguous(vector, tile, tiles):
    """Stop (ValueError) when a tile maximum or a neighbour maximum has a near-equal rival that is a different vector."""
    import numpy
    cand, sq = _grid(vector, tile)
    tiles = numpy.asarray(tiles, dtype=numpy.float64)
    ty, tx = tiles.shape[:2]

    def check(vectors, squares, x, y):
        top = max(squares)
        best = vectors[squares.index(top)]
        for v, q in zip(vectors, squares):
            if (v[0], v[1]) != (best[0], best[1]) and top - q < AMBIGUITY:
                raise ValueError(f"ambiguous maximum at tile ({x}, {y})")

    for y in range(ty):
        for x in range(tx):
            sel = [i for i in range(cand.shape[2]) if sq[y, x, i] >= 0]
            check([tuple(cand[y, x, i]) for i in sel], [float(sq[y, x, i]) for i in sel], x, y)
    for y in range(ty):
        for x in range(tx):
            vs, qs = [], []
            for j in (-1, 0, 1):
                for i in (-1, 0, 1):
                    if 0 <= y + j < ty and 0 <= x + i < tx:
                        v = tiles[y + j, x + i]
                        vs.append((v[0], v[1]))
                        qs.append(float(v[0] ** 2 + v[1] ** 2))
            check(vs, qs, x, y)


def _far_from(values, switches):
    """True where every value is at least AMBIGUITY from each switch point."""
    import numpy
    ok = numpy.ones(numpy.shape(values), dtype=bool)
    for sw in switches:
        ok = ok & (numpy.abs(values - sw) >= AMBIGUITY)
    return ok


def _twin_inputs():
    import numpy
    rw, rh = TWIN_RENDER
    ow, oh = TWIN_OUTPUT
    xs = numpy.arange(rw)[None, :]
    ys = numpy.arange(rh)[:, None]
    z = 1 + 0.3 * xs + numpy.where(xs >= 4, 0.5, 0.0)
    depth = numpy.broadcast_to(0.05 / z, (rh, rw)).copy()
    depth[0, 7] = depth[1, 7] = 0.0
    motion = numpy.stack((numpy.broadcast_to(3 - 0.75 * ys, (rh, rw)), numpy.broadcast_to(0.5 * xs - 1.25, (rh, rw))),
                         axis=-1).astype(numpy.float64)
    gx, gy = numpy.meshgrid(numpy.arange(ow), numpy.arange(oh))
    color = numpy.repeat((((3 * gx + 5 * gy) % 7) / 2.0)[..., None], 3, axis=-1)
    previous = _view_projection(-90, 2.0, TWIN_NEAR)
    current = _view_projection(-78, 2.0, TWIN_NEAR)
    return color, motion, depth, current, previous


def _stable(color, motion, depth, current, previous, res):
    """kStable: 1 where no branch, clamp or pixel choice of the pixel is closer than 1/1024 to its switch (both frames)."""
    import numpy
    ow, oh = TWIN_OUTPUT
    rw, rh = TWIN_RENDER
    tile = res["tile"]
    d, m = _lookup((oh, ow), motion, depth, current, previous, None)
    # the unclamped half-spread l of item 2, before the floor and the radius are applied
    own_l = numpy.hypot(m[..., 0] / (rw / ow), m[..., 1] / (rh / oh)) * TWIN_SHUTTER / 2
    stable = _far_from(own_l, (MIN_HALF_SPREAD, TWIN_RADIUS))
    py, px = numpy.mgrid[0:oh, 0:ow]
    vn = res["neighbour_max"][py // tile, px // tile]
    half_n = numpy.hypot(vn[..., 0], vn[..., 1]) / 2
    stable &= _far_from(half_n, (MIN_HALF_SPREAD + EPSILON,))
    active = half_n > MIN_HALF_SPREAD + EPSILON
    vec, dep = res["vector"], res["depth"]
    half = numpy.hypot(vec[..., 0], vec[..., 1]) / 2
    n = min(max(TWIN_SAMPLES, 1), MAX_SAMPLES)
    for frame in TWIN_FRAMES:
        j = jitter(px, py, frame)
        for i in range(n):
            k = (((i + j) / n) * 2 - 1) / 2
            ox, oy = vn[..., 0] * k, vn[..., 1] * k
            sx, sy = px + 0.5 + ox, py + 0.5 + oy
            ok = _far_from(sx - numpy.round(sx), (0.0,)) & _far_from(sy - numpy.round(sy), (0.0,))
            qx, qy = numpy.floor(sx).astype(numpy.int64), numpy.floor(sy).astype(numpy.int64)
            inside = (qx >= 0) & (qx < ow) & (qy >= 0) & (qy < oh)
            cx, cy = numpy.clip(qx, 0, ow - 1), numpy.clip(qy, 0, oh - 1)
            ds = dep[cy, cx]
            both = (dep > 0) & (ds > 0)
            with numpy.errstate(divide='ignore', invalid='ignore'):
                dz = numpy.where(both, TWIN_NEAR / ds - TWIN_NEAR / dep, 0.0)
            test_dz = both & (dz != 0)
            ok &= ~test_dz | _far_from(dz, (0.5, -0.5))
            off = numpy.hypot(ox, oy)
            for h in (half, half[cy, cx]):
                a = h - off + 1
                ok &= _far_from(a, (0.0, 1.0))
            # a sample outside the image is tested for its position only; a pixel on the early return forms no samples
            ok = numpy.where(inside, ok, _far_from(sx - numpy.round(sx), (0.0,)) & _far_from(sy - numpy.round(sy), (0.0,)))
            stable &= ~active | ok
    return stable


def twin_literals():
    """The constants of the exported header for the scene `twin`, by name."""
    import numpy
    color, motion, depth, current, previous = _twin_inputs()
    res = {}
    for frame in TWIN_FRAMES:
        res[frame] = stage(color, motion, depth, TWIN_SHUTTER, TWIN_RADIUS, TWIN_SAMPLES, frame, TWIN_NEAR, current,
                           previous)
    first = res[TWIN_FRAMES[0]]
    _check_unambiguous(first["vector"], first["tile"], first["tile_max"])
    stable = _stable(color, motion, depth, current, previous, first)
    return {
        "kOutputWidth": TWIN_OUTPUT[0], "kOutputHeight": TWIN_OUTPUT[1],
        "kRenderWidth": TWIN_RENDER[0], "kRenderHeight": TWIN_RENDER[1],
        "kTilesX": first["tile_max"].shape[1], "kTilesY": first["tile_max"].shape[0], "kTileSize": first["tile"],
        "kSamples": TWIN_SAMPLES, "kFrames": list(TWIN_FRAMES),
        "kShutter": TWIN_SHUTTER, "kMaxRadius": TWIN_RADIUS, "kNearPlane": TWIN_NEAR,
        "kCurrent": [float(v) for v in current], "kPrevious": [float(v) for v in previous],
        "kColor": [float(v) for v in color[..., 0].reshape(-1)],
        "kMotion": [float(v) for v in motion.reshape(-1)], "kDepth": [float(v) for v in depth.reshape(-1)],
        "kVector": [float(v) for v in first["vector"].reshape(-1)],
        "kTileMax": [float(v) for v in first["tile_max"].reshape(-1)],
        "kNeighbourMax": [float(v) for v in first["neighbour_max"].reshape(-1)],
        "kBlur": [[float(v) for v in res[f]["out"][..., 0].reshape(-1)] for f in TWIN_FRAMES],
        "kStable": [int(v) for v in stable.reshape(-1)],
        "kTolerance": TOLERANCE,
    }


def _float_text(v):
    import numpy
    return repr(float(numpy.float32(v))) + "f"


def literals_text():
    """The text of tests/f17/motion_blur_literals.h."""
    lit = twin_literals()
    ints = ("kOutputWidth", "kOutputHeight", "kRenderWidth", "kRenderHeight", "kTilesX", "kTilesY", "kTileSize", "kSamples",
            "kFrames")
    floats = ("kShutter", "kMaxRadius", "kNearPlane", "kCurrent", "kPrevious", "kColor", "kMotion", "kDepth", "kVector",
              "kTileMax", "kNeighbourMax", "kBlur")
    lines = ["// Generated by tools/f17_reference_motion_blur.py literals (ticket 30); do not edit.", "#pragma once",
             "namespace phosphor::f17_motion_blur_literals {"]

    def declare(kind, name, value, text):
        if isinstance(value, list) and value and isinstance(value[0], list):
            dims = f"[{len(value)}][{len(value[0])}]"
            body = "{" + ", ".join("{" + ", ".join(text(v) for v in row) + "}" for row in value) + "}"
        elif isinstance(value, list):
            dims = f"[{len(value)}]"
            body = "{" + ", ".join(text(v) for v in value) + "}"
        else:
            dims, body = "", text(value)
        lines.append(f"inline constexpr {kind} {name}{dims} = {body};")

    for name in ints:
        declare("unsigned int", name, lit[name], str)
    for name in floats:
        declare("float", name, lit[name], _float_text)
    declare("unsigned int", "kStable", lit["kStable"], str)
    declare("float", "kTolerance", lit["kTolerance"], _float_text)
    lines.append("}  // namespace phosphor::f17_motion_blur_literals")
    return "\n".join(lines) + "\n"


REHEARSAL_SHUTTER = 0.5
REHEARSAL_RADIUS = 32
REHEARSAL_SAMPLES = 12
REHEARSAL_NEAR = 0.05
REHEARSAL_FRAMES = 16


def rehearsal_inputs(width, height):
    """The arrays of the motion-bars fixture (ticket 08d) and the blur vector its constant motion gives."""
    import f17_fixtures
    fx = f17_fixtures.fixture("motion-bars", width, height)
    color, motion, depth = fx["color"], fx["motion"], fx["depth"]
    vector = blur_vector(motion[0, 0], (1, 1), REHEARSAL_SHUTTER, REHEARSAL_RADIUS)
    return color, motion, depth, vector


def rehearse(out_dir, width=1280, height=720):
    """Rehearsal of gate MBL-1: writes out_dir/MBL-1.json, prints its two lines and returns the record."""
    import json
    import math

    import numpy
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    color, motion, depth, vector = rehearsal_inputs(width, height)
    exact = box_filter(color, vector)

    def box_error(frame, storage, mutant=None):
        res = stage(color, motion, depth, REHEARSAL_SHUTTER, REHEARSAL_RADIUS, REHEARSAL_SAMPLES, frame, REHEARSAL_NEAR,
                    storage=storage, mutant=mutant)
        return float(numpy.abs(res["out"] - exact).mean())

    frames = range(REHEARSAL_FRAMES)
    v = [box_error(k, 'exact') for k in frames]
    h = [box_error(k, 'half') for k in frames]
    m = [box_error(k, 'half', 'blur-scale') for k in frames]
    sign = min(box_error(k, 'half', 'blur-sign') for k in frames)
    value = sum(v) / len(v)
    control = min(m)
    noise = max(max(abs(x - value) for x in h), 2.0 ** -24)
    threshold = value + math.sqrt(noise * (control - value))
    command = "{NPY} tools/f17_reference_motion_blur.py rehearse --out " + str(out_dir)
    if (width, height) != (1280, 720):
        command += f" --size {width}x{height}"
    record = {"gate": "MBL-1", "command": command, "value": value, "control_value": control, "noise": noise,
              "threshold": threshold}
    margin = (control - value) / noise
    print(f"MBL-1 box_error value {value!r} noise {noise!r} control blur-scale {control!r} margin {margin!r} "
          f"threshold {threshold!r}")
    print(f"MBL-1 mutant blur-sign box_error {sign!r}")
    with open(out_dir / "MBL-1.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=1)
        f.write("\n")
    return record


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Motion blur reference (F17 ticket 30)")
    sub = parser.add_subparsers(dest="command", required=True)
    lit = sub.add_parser("literals")
    lit.add_argument("--out", required=True)
    reh = sub.add_parser("rehearse")
    reh.add_argument("--out", required=True)
    reh.add_argument("--size", default="1280x720")
    args = parser.parse_args(argv)
    if args.command == "literals":
        try:
            text = literals_text()
        except ValueError as e:
            print(str(e))
            return 1
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return 0
    try:
        width, height = (int(v) for v in args.size.split("x"))
    except ValueError:
        parser.error("--size must be WxH")
    record = rehearse(args.out, width, height)
    if (record["control_value"] - record["value"]) / record["noise"] < 9:
        print("MBL-1: margin below 9")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
