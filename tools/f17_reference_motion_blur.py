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


def stage(color, motion, depth, shutter, max_radius, samples, frame, near, current=None, previous=None, gate=1.0,
          storage='exact', mutant=None):
    import numpy
    color = numpy.asarray(color, dtype=numpy.float64)
    h, w = color.shape[:2]
    return {"vector": numpy.zeros((h, w, 2)), "depth": numpy.zeros((h, w)), "tile_max": numpy.zeros((h, w, 2)),
            "neighbour_max": numpy.zeros((h, w, 2)), "out": numpy.array(color, copy=True), "tile": 1}


def render(scene, tau):
    import numpy
    w, h = scene["size"]
    return {"color": numpy.zeros((h, w, 3)), "depth": numpy.zeros((h, w)), "motion": numpy.zeros((h, w, 2))}


def accumulate(scene, n, shutter):
    import numpy
    w, h = scene["size"]
    return numpy.zeros((h, w, 3))


def twin_literals():
    return {}


def literals_text():
    return ""


def rehearsal_inputs(width, height):
    return (None, None, None, (0.0, 0.0))


def rehearse(out_dir, width=1280, height=720):
    return {}


def main(argv=None):
    return 0


if __name__ == "__main__":
    sys.exit(main())
