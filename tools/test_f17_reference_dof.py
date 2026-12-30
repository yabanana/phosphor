"""F17 ticket 20: tests of the numpy depth-of-field reference (tools/f17_reference_dof.py).

A plain script (conventions R13 and its amendment): only an AssertionError is a FAIL, any other exception is BROKEN.
The tests build their own arrays and import nothing from tools/f17_fixtures.py.
"""

import math
import sys
from pathlib import Path

import numpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

import f17_reference_dof as dof  # noqa: E402

R6 = 12.693859122611588  # radius at 6 m of the fixture lens, in pixels
INF = float("inf")


def close(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a!r} differs from {b!r} by more than {tol}"


def grey(v):
    return numpy.array([v, v, v], dtype=numpy.float64)


def test_20_coc_radius_at_the_fixture_depths():
    scale = dof.coc_scale_px(**dof.LENS, height=1080)
    assert isinstance(scale, float), f"type {type(scale)}"
    close(scale, 50.77543649044635, 1e-9, "scale of the fixture lens")
    close(dof.coc_scale_px(fov_y_deg=60, sensor_h=0.024, f_number=2.8, focus=3.0, height=1080),
          2.3304314167552147, 1e-12, "scale of the default lens")
    close(dof.focal_length(20, 0.024), 0.024 / (2 * math.tan(math.radians(10))), 1e-12, "focal length")
    r = dof.radius_px(scale, 6.0, 3.0, 32.0)
    assert isinstance(r, float), f"type {type(r)}"
    close(r, 12.693859122611588, 1e-9, "radius at 6 m")
    close(dof.radius_px(scale, 2.0, 3.0, 32.0), -12.693859122611588, 1e-9, "radius at 2 m")
    close(dof.radius_px(scale, 1.5, 3.0, 32.0), -25.387718245223176, 1e-9, "radius at 1.5 m")
    close(dof.radius_px(scale, INF, 3.0, 32.0), 25.387718245223176, 1e-9, "radius at infinity")
    close(dof.radius_px(scale, 3.0, 3.0, 32.0), 0.0, 1e-12, "radius on the focus plane")
    close(dof.radius_px(scale, INF, 3.0, 16.0), 16.0, 1e-12, "clamped radius")
    many = dof.radius_px(scale, numpy.array([6.0, 2.0, INF]), 3.0, 32.0)
    assert many.shape == (3,), f"shape {many.shape}"
    close(many[0], R6, 1e-9, "array radius at 6 m")
    close(many[1], -R6, 1e-9, "array radius at 2 m")
    close(many[2], 2 * R6, 1e-9, "array radius at infinity")
    assert dof.LENS_ARGV == ["--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4",
                             "--lens-focus-distance", "3"], f"LENS_ARGV {dof.LENS_ARGV}"


def test_20_aperture_pattern_literals():
    p = dof.aperture(0, 64)
    assert len(p) == 2, f"length {len(p)}"
    close(p[0], 0.088388, 1e-6, "sample 0 x")
    close(p[1], 0.0, 1e-6, "sample 0 y")
    p = dof.aperture(1, 64)
    close(p[0], -0.112886, 1e-6, "sample 1 x")
    close(p[1], -0.103413, 1e-6, "sample 1 y")
    p = dof.aperture(1, 64, blades=6)
    close(p[0], -0.098883, 1e-6, "hexagon sample 1 x")
    close(p[1], -0.093895, 1e-6, "hexagon sample 1 y")
    rot = math.radians(10)
    for i, want in ((0, (0.087046, 0.015348)), (1, (-0.090277, -0.112384))):
        p = dof.aperture(i, 64, blades=5, rotation=rot)
        close(p[0], want[0], 1e-6, f"pentagon sample {i} x")
        close(p[1], want[1], 1e-6, f"pentagon sample {i} y")
    for i, want in ((0, (0.087046, -0.015348)), (1, (-0.123271, -0.074730))):
        p = dof.aperture(i, 64, blades=5, rotation=-rot)
        close(p[0], want[0], 1e-6, f"negated pentagon sample {i} x")
        close(p[1], want[1], 1e-6, f"negated pentagon sample {i} y")


def test_20_layers_are_grouped_by_distance_near_to_far():
    color = numpy.zeros((2, 2, 3), dtype=numpy.float32)
    for (y, x), g in (((0, 0), 0.1), ((0, 1), 0.2), ((1, 0), 0.3), ((1, 1), 0.4)):
        color[y, x] = g
    distance = numpy.array([[6, 3], [0, 1.5]], dtype=numpy.float32)
    layers = dof.layers_from_fixture({"color": color, "distance": distance})
    assert len(layers) == 4, f"layer count {len(layers)}"
    assert [l["distance"] for l in layers[:3]] == [1.5, 3.0, 6.0], f"distances {[l['distance'] for l in layers]}"
    assert layers[3]["distance"] == INF, f"last distance {layers[3]['distance']}"
    for l in layers:
        assert l["coverage"].shape == (2, 2) and l["colour"].shape == (2, 2, 3), "layer shapes"
        assert l["coverage"].dtype == numpy.float64 and l["colour"].dtype == numpy.float64, "layer dtypes"
    assert [float(l["coverage"].sum()) for l in layers] == [1.0, 1.0, 1.0, 4.0], "coverage sums"
    assert layers[0]["coverage"][1, 1] == 1.0 and layers[1]["coverage"][0, 1] == 1.0
    assert layers[2]["coverage"][0, 0] == 1.0
    close(layers[3]["colour"][1, 0, 0], 0.3, 1e-6, "grey of the infinity pixel")
    assert float(layers[3]["colour"][0, 0].sum()) == 0.0, "last colour must be zero elsewhere"
    flat = dof.pinhole(layers)
    assert flat.shape == (2, 2, 3), f"pinhole shape {flat.shape}"
    close(float(numpy.abs(flat - color).max()), 0.0, 1e-6, "pinhole equals the colour")
    depth = dof.depth_of(layers)
    assert depth.shape == (2, 2), f"depth shape {depth.shape}"
    want = numpy.array([[0.05 / 6, 0.05 / 3], [0.0, 0.05 / 1.5]])
    close(float(numpy.abs(depth - want).max()), 0.0, 1e-12, "depth_of")
    pane = dict(distance=1.0, coverage=numpy.ones((2, 2)), colour=numpy.ones((2, 2, 3)), blended=True)
    depth = dof.depth_of([pane] + layers)
    close(float(numpy.abs(depth - want).max()), 0.0, 1e-12, "depth_of ignores a blended layer")


def test_20_ideal_point_is_a_uniform_disc():
    cov = numpy.zeros((64, 64))
    cov[32, 32] = 1.0
    layers = [dict(distance=6.0, coverage=cov, colour=numpy.ones((64, 64, 3))),
              dict(distance=INF, coverage=numpy.ones((64, 64)), colour=numpy.zeros((64, 64, 3)))]
    img = dof.ideal(layers, dof.LENS, 1024)
    assert img.shape == (64, 64, 3), f"shape {img.shape}"
    total = float(img.mean(axis=2).sum())
    close(total, 1.0, 1e-9, "energy of the impulse")
    mean = img.mean(axis=2)
    ys, xs = numpy.mgrid[0:64, 0:64]
    rms = math.sqrt(float((mean * ((xs + 0.5 - 32.5) ** 2 + (ys + 0.5 - 32.5) ** 2)).sum()))
    want = R6 / math.sqrt(2)
    assert want - 1e-9 <= rms <= want + 0.027809237800187958, f"rms {rms!r} outside [{want}, {want + 0.0278}]"


def test_20_near_edge_profile_is_the_disc_segment():
    cov = numpy.zeros((64, 128))
    cov[:, :64] = 1.0
    layers = [dict(distance=2.0, coverage=cov, colour=numpy.ones((64, 128, 3))),
              dict(distance=INF, coverage=numpy.ones((64, 128)), colour=numpy.zeros((64, 128, 3)))]
    img = dof.ideal(layers, dof.LENS, 1024)
    assert img.shape == (64, 128, 3), f"shape {img.shape}"
    v = float(img[32, 70, 0])
    close(v, 0.189220, 1e-6, "pattern value 6.5 px outside the edge")
    u = 6.5 / R6
    closed = 0.5 - (u * math.sqrt(1 - u * u) + math.asin(u)) / math.pi
    close(v, closed, 0.002, "closed form")


def analytic(regions, rings=3, blades=0, rotation=0.0):
    """An accessor whose regions are (predicate(x, y), colour, radius); the first match wins, outside: zero."""

    class Accessor:
        lods = []

        def _fields(self, x, y):
            x = numpy.asarray(x, dtype=numpy.float64)
            y = numpy.asarray(y, dtype=numpy.float64)
            col = numpy.zeros(x.shape + (3,))
            rad = numpy.zeros(x.shape)
            hit = numpy.zeros(x.shape, dtype=bool)
            for pred, c, r in regions:
                m = pred(x, y) & ~hit
                col[m] = c
                rad[m] = r
                hit |= m
            f = numpy.clip(rad - 1.0, 0, 1) * hit
            n = numpy.clip(-rad - 1.0, 0, 1) * hit
            return col, rad, f, n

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
            return dof.sample_table(rings, blades, rotation)[m]

    return Accessor()


def test_20_algorithm_keeps_a_uniform_far_field():
    scene = numpy.empty((128, 128, 3))
    scene[:] = (0.2, 0.4, 0.8)
    radius = numpy.full((128, 128), 12.0)
    for weights in ("exact", "q8"):
        res = dof.algorithm(scene, radius, storage="exact", weights=weights)
        assert set(res) == {"out", "far_blur", "near_blur", "far_layer", "near_layer", "radii", "tiles"}, \
            f"keys {sorted(res)}"
        out = res["out"]
        assert out.shape == (128, 128, 3), f"out shape {out.shape}"
        inner = out[32:96, 32:96]
        err = float(numpy.abs(inner - scene[32:96, 32:96]).max())
        assert err <= 1e-12, f"weights {weights}: interior error {err}"


def test_20_algorithm_reproduces_the_kernel_literals():
    t = dof.sample_table(3)
    assert t.shape == (49, 4), f"table shape {t.shape}"
    for i, want in ((1, (0.319438, 0, 0.319438, 1)), (9, (0.577697, 0.114911, 0.589015, 1)),
                    (48, (0.839357, -0.224905, 0.868966, 1))):
        assert numpy.abs(t[i] - want).max() <= 2e-6, f"circle row {i}: {t[i]}"
    h = dof.sample_table(3, 6)
    assert h.shape == (49, 4), f"hexagon shape {h.shape}"
    for i, want in ((0, (0, 0, 0, 0.826993)), (3, (0, 0.276642, 0.319438, 0.75)),
                    (9, (0.528339, 0.105093, 0.589015, 0.836422))):
        assert numpy.abs(h[i] - want).max() <= 2e-6, f"hexagon row {i}: {h[i]}"
    close(float(h[:, 3].sum()), 40.895406, 1e-5, "hexagon area sum")
    v = dof.sample_table(3, 3)
    assert numpy.abs(v[2] - (0.116923, 0.116923, 0.319438, 0.267949)).max() <= 2e-6, f"triangle row 2: {v[2]}"

    far_cols = (0.2, 0.4, 0.8)
    two = analytic([(lambda x, y: x >= 99.5, far_cols, 12.0), (lambda x, y: x < 99.5, (1, 1, 1), 2.0)])
    res = dof.gather_far(two, 101, 50, 3)
    assert res.shape == (4,), f"gather_far shape {res.shape}"
    assert numpy.abs(res - (0.2, 0.4, 0.8, 1.0)).max() <= 1e-5, f"two radii: {res}"
    arr = dof.gather_far(two, numpy.array([101, 101]), numpy.array([50, 51]), 3)
    assert arr.shape == (2, 4), f"vector shape {arr.shape}"

    def near_cols(pred, blades=0, rotation=0.0, hx=101, hy=50):
        acc = analytic([(pred, far_cols, -12.0)], 3, blades, rotation)
        return dof.gather_near(acc, hx, hy, 12.0, 3)

    res = near_cols(lambda x, y: x < 99.5)
    assert res.shape == (4,), f"gather_near shape {res.shape}"
    close(res[3], 13 / 49, 1e-5, "circle near alpha")
    assert numpy.abs(res[:3] - res[3] * numpy.array(far_cols)).max() <= 1e-5, f"circle near colour {res}"
    res = near_cols(lambda x, y: x < 99.5, 3)
    close(res[3], 0.214038, 1e-5, "triangle near alpha")
    assert numpy.abs(res[:3] - res[3] * numpy.array(far_cols)).max() <= 1e-5, f"triangle near colour {res}"
    res = dof.gather_near(analytic([(lambda x, y: x < 99.5, far_cols, -12.0)]), 101, 50, 0.5, 3)
    assert numpy.abs(res).max() == 0.0, "a tile radius of 1 px or less gathers nothing"

    half = math.pi / 2
    res = near_cols(lambda x, y: y < 49.5, 3, half, hx=50, hy=51)
    close(res[3], 0.214038, 1e-5, "row-edge triangle near alpha")
    assert numpy.abs(res[:3] - res[3] * numpy.array(far_cols)).max() <= 1e-5, f"row-edge near colour {res}"
    row = analytic([(lambda x, y: y < 49.5, (1, 1, 1), 12.0), (lambda x, y: y >= 49.5, far_cols, 12.0)], 3, 3, half)
    res = dof.gather_far(row, 50, 51, 3)
    assert numpy.abs(res - (0.34678, 0.510085, 0.836695, 1.0)).max() <= 1e-5, f"row-edge far {res}"
    col = analytic([(lambda x, y: x < 99.5, (1, 1, 1), 12.0), (lambda x, y: x >= 99.5, far_cols, 12.0)], 3, 3, 0.0)
    res = dof.gather_far(col, 101, 50, 3)
    assert numpy.abs(res - (0.34678, 0.510085, 0.836695, 1.0)).max() <= 1e-5, f"column-edge far {res}"

    scene = numpy.zeros((2, 2, 3))
    scene[0, 0] = scene[0, 1] = (1, 0, 0)
    scene[1, 0] = (0, 1, 0)
    scene[1, 1] = (0, 0, 1)
    pre = dof.algorithm(scene, numpy.array([[3.0, 3.0], [0.0, -3.0]]), storage="exact")
    close(float(pre["far_layer"][0, 0, 0]), 0.5, 1e-12, "prefilter far red")
    close(float(pre["far_layer"][0, 0, 3]), 0.5, 1e-12, "prefilter far weight")
    close(float(pre["near_layer"][0, 0, 2]), 0.25, 1e-12, "prefilter near blue")
    close(float(pre["radii"][0, 0, 0]), 1.5, 1e-12, "prefilter far radius")
    close(float(pre["radii"][0, 0, 1]), 0.75, 1e-12, "prefilter near radius")
    blur = numpy.zeros((1, 1, 4))
    assert pre["far_blur"].shape[2] == 4 and pre["near_blur"].shape[2] == 4, "blur textures have four channels"
    assert blur.shape == (1, 1, 4)


def test_20_mutants_change_only_their_target():
    assert dof.MUTANTS == ("coc-sign", "dof-radius-half", "dof-near-bleed", "dof-far-bleed", "dof-unnormalised",
                           "dof-radius-quantise", "dof-depth-jitter"), f"MUTANTS {dof.MUTANTS}"
    scene = numpy.empty((128, 128, 3))
    scene[:] = (0.2, 0.4, 0.8)
    radius = numpy.full((128, 128), 12.0)
    roi = (32, 32, 96, 96)
    res = dof.algorithm(scene, radius, storage="exact", mutant="dof-unnormalised")
    close(dof.energy_ratio(res["out"], scene, roi), 1 / 1.1, 1e-6, "unnormalised energy ratio")
    res = dof.algorithm(scene, radius, storage="exact", mutant=None)
    close(dof.energy_ratio(res["out"], scene, roi), 1.0, 1e-9, "no mutant after a mutant")
    for call in (lambda: dof.algorithm(scene, radius, mutant="nope"),
                 lambda: dof.radius_from_depth(numpy.zeros((1, 1)), 50.0, 3.0, 0.05, 32.0, 1, 1, mutant="nope"),
                 lambda: dof.depth_texel(numpy.array([1]), 1.0, 0.0, 8, mutant="nope")):
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("an unknown mutant name did not raise ValueError")

    S = dof.coc_scale_px(**dof.LENS, height=1080)

    def rd(z, m):
        return float(dof.radius_from_depth(numpy.full((1, 1), dof.NEAR_PLANE / z), S, dof.LENS["focus"],
                                           dof.NEAR_PLANE, dof.MAX_RADIUS, 1, 1, mutant=m)[0, 0])

    close(rd(6.0, "coc-sign"), -12.693859, 2e-5, "coc-sign at 6 m")
    close(rd(6.0, None), 12.693859, 2e-5, "radius at 6 m")
    close(rd(6.0, "dof-radius-quantise"), 12.0, 2e-5, "quantised at 6 m")
    close(rd(1.5, "dof-radius-quantise"), -24.0, 2e-5, "quantised at 1.5 m")
    close(rd(1.5, None), -25.387718, 2e-5, "radius at 1.5 m")

    def last_lod(m):
        acc = analytic([(lambda x, y: x > -1e9, (0.2, 0.4, 0.8), 25.387718245223176)])
        acc.lods = []
        dof.gather_far(acc, 8, 8, 3, mutant=m)
        return float(numpy.max(acc.lods[-1]))

    close(last_lod(None), 1.858704, 1e-5, "sample lod")
    close(last_lod("dof-radius-half"), 0.858704, 1e-5, "sample lod with the radius halved")

    pre = numpy.zeros((2, 2, 3))
    pre[0, 0] = pre[0, 1] = (1, 0, 0)
    pre[1, 0] = (0, 1, 0)
    pre[1, 1] = (0, 0, 1)
    rad = numpy.array([[3.0, 3.0], [0.0, -3.0]])
    close(float(dof.algorithm(pre, rad, storage="exact", mutant="dof-far-bleed")["far_layer"][0, 0, 3]), 0.75, 1e-12,
          "far bleed")
    close(float(dof.algorithm(pre, rad, storage="exact")["far_layer"][0, 0, 3]), 0.5, 1e-12, "far weight")
    got = dof.depth_texel(numpy.array([10]), 2 / 3, -0.25, 64, mutant="dof-depth-jitter")
    assert got.shape == (1,) and int(got[0]) == 7, f"jitter ignored: {got}"
    got = dof.depth_texel(numpy.array([10]), 2 / 3, -0.25, 64)
    assert got.shape == (1,) and int(got[0]) == 6, f"jittered lookup: {got}"


def test_20_depth_lookup_model_widths():
    seq = dof.jitter_sequence()
    assert len(seq) == 16, f"jitter count {len(seq)}"
    for idx, want in ((0, (0.0, -0.166667)), (1, (-0.25, 0.166667)), (15, (-0.46875, 0.092593))):
        close(seq[idx][0], want[0], 1e-6, f"jitter {idx} x")
        close(seq[idx][1], want[1], 1e-6, f"jitter {idx} y")
    w1 = dof.lookup_widths(0.75, 1)
    w0 = dof.lookup_widths(0.75, 0)
    assert len(w1) == 2 and len(w0) == 2, "two widths"
    close(w1[0], 0.3333, 2e-3, "misclassified width, lookup")
    close(w0[0], 0.4349, 2e-3, "misclassified width, no jitter")
    close(dof.lookup_widths(0.75, -1)[0], 0.7266, 2e-3, "misclassified width, wrong sign")


def test_20_metrics_on_constructed_images():
    img = numpy.zeros((33, 33, 3))
    for x, y in ((13, 12), (19, 12), (13, 20), (19, 20)):
        img[y, x] = 1.0
    close(dof.rms_radius(img, (16.5, 16.5), (0, 0, 33, 33)), 5.0, 1e-9, "rms_radius")
    ys, xs = numpy.mgrid[0:33, 0:33]
    disc = ((xs + 0.5 - 16.5) ** 2 + (ys + 0.5 - 16.5) ** 2 <= 25.0).astype(numpy.float64)
    close(dof.disc_error(numpy.repeat(disc[..., None], 3, axis=2), (16.5, 16.5), 5.0, (0, 0, 33, 33)), 0.1475, 1e-6,
          "disc_error")
    ones = numpy.ones((4, 4, 3))
    close(dof.energy_ratio(2 * ones, ones), 2.0, 1e-12, "energy_ratio of twice")
    a = numpy.ones((4, 4, 3))
    a[3, 3] = 5.0
    close(dof.energy_ratio(a, ones, (0, 0, 2, 2)), 1.0, 1e-12, "energy_ratio with a roi")
    close(dof.energy_ratio(a, ones), 1.25, 1e-12, "energy_ratio of the whole image")
    one = numpy.zeros((4, 4, 3))
    one[2, 1, 0] = 0.5
    close(dof.leak(one, (0, 0, 4, 4), 0, 2.0), 0.25, 1e-12, "leak")
    close(dof.relative_l1(ones + 0.25, ones), 0.25, 1e-12, "relative_l1")
    stripes = numpy.zeros((8, 16, 3))
    for x in range(16):
        stripes[:, x] = 2.0 if (x // 4) & 1 == 0 else 0.125
    close(dof.stripe_contrast(stripes, (0, 0, 16, 8), 8), 0.882353, 1e-6, "stripe_contrast")
    imgs = [numpy.full((4, 4), v) for v in (0.0, 1.0, 3.0)]
    refs = [numpy.full((4, 4), v) for v in (1.0, 2.0, 3.0)]
    close(dof.step_mismatch(imgs, refs), 0.5, 1e-12, "step_mismatch")
    native = numpy.full((8, 8), -12.0)
    native[:, 4:] = 12.0
    second = native.copy()
    second[:, 4] = -12.0
    close(dof.misclassified_width([native, second], native), 0.5, 1e-12, "misclassified_width")
    close(dof.flicker_width([native, second], native), 1.0, 1e-12, "flicker_width")
    try:
        dof.misclassified_width([numpy.zeros((4, 4))], numpy.zeros((4, 4)))
    except AssertionError:
        pass
    else:
        raise AssertionError("an image without a depth edge must trip the guard")
    cap = numpy.full((2, 2, 3), 0.0)
    cap[..., 0] = 0.5
    cap[..., 1] = 0.25
    dec = dof.decode_coc(cap, 32.0)
    assert dec.shape == (2, 2), f"decode shape {dec.shape}"
    close(float(dec[0, 0]), 8.0, 1e-12, "decode_coc")


def test_20_record_has_the_six_fields():
    rec = dof.record("X", "cmd", 0.02, 0.5, 1e-4)
    assert set(rec) == {"gate", "command", "value", "control_value", "noise", "threshold"}, f"keys {sorted(rec)}"
    close(rec["threshold"], 0.1, 1e-12, "threshold")
    close(dof.record("X", "cmd", 0.0, 0.01, 1e-6)["threshold"], 0.0001, 1e-12, "threshold of a zero value")
    close(dof.record("X", "cmd", 0.02, 0.5, 0.2, bound=True)["threshold"], 0.1, 1e-12, "bound threshold")
    rows = dof.record("X", "cmd", {"a": 0.02, "b": 0.0}, {"a": 0.5, "b": 0.01}, {"a": 1e-4, "b": 1e-6})
    assert set(rows["threshold"]) == {"a", "b"}, f"row names {rows['threshold']}"
    close(rows["threshold"]["a"], 0.1, 1e-12, "row a")
    close(rows["threshold"]["b"], 0.0001, 1e-12, "row b")
    assert dof.margin_ok(0.02, 0.5, 1e-4, 0.1) is True, "margin_ok of a deviation"
    assert dof.margin_ok(0.02, 0.5, 0.2, 0.1, bound=True) is False, "margin_ok of a bound"
    assert dof.margin_ok(0.02, 0.5, 1e-4, 0.1, bound=False) is True


def run():
    failed = 0
    for name, fn in list(globals().items()):
        if not (name.startswith("test_20_") and callable(fn)):
            continue
        try:
            fn()
        except AssertionError as e:
            print(f"FAIL {name}: {e}")
            failed += 1
        except Exception as e:  # noqa: BLE001
            print(f"BROKEN {name}: {type(e).__name__}: {e}")
            failed += 1
    print("OK" if failed == 0 else f"FAILED {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run())
