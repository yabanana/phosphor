"""F17 ticket 40: tests of tools/f17_reference_grade.py (plain script, conventions R13 with its amendment: only an
AssertionError is a FAIL, any other exception is BROKEN)."""

import itertools
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import f17_reference_grade as g  # noqa: E402


def close(a, b, tol=1e-12):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, f"shape {a.shape} != {b.shape}"
    assert np.all(np.abs(a - b) <= tol * np.maximum(1.0, np.abs(b))), f"{a.tolist()} != {b.tolist()}"


def refuses(call, text):
    try:
        call()
    except ValueError as e:
        assert text in str(e), f"message {str(e)!r} lacks {text!r}"
        return
    raise AssertionError(f"no ValueError for {text!r}")


def grey_row(values):
    v = np.array(values, dtype=np.float64)
    return np.stack([v, v, v], axis=-1)[None, :, :]


def small_table():
    lut = np.zeros((2, 2, 2, 3))
    for b in range(2):
        for gg in range(2):
            for r in range(2):
                lut[b, gg, r] = (0.1 * r + 0.2 * gg + 0.4 * b, float(r * gg), b * (1.0 - r))
    return lut


def test_40_shape_and_unshape_literals():
    xs = np.array([0.18, 0.36, 0.045, 1.0, 4.0, 100.0, 0.0, -1.0, 1000.0])
    u = g.shape(xs, -12.0, 12.0)
    assert isinstance(u, np.ndarray) and u.shape == xs.shape, "shape returns an array of the input shape"
    close(u, [0.5, 0.5416666666666666, 0.4166666666666667, 0.6030804661805171, 0.6864137995138505, 0.8799078074211307, 0.0, 0.0, 1.0])
    close(g.shape(np.array([0.36]), -4.0, 4.0), [0.625])
    v = g.unshape(np.array([0.0, 0.25, 0.5, 0.75, 1.0]), -12.0, 12.0)
    assert isinstance(v, np.ndarray) and v.shape == (5,), "unshape returns an array of the input shape"
    close(v, [4.39453125e-05, 0.0028125, 0.18, 11.52, 737.28])
    close(g.floor_of(-4.0), 0.01125)
    close(g.ceil_of(4.0), 2.88)
    close(g.shape(np.array([0.36])) * 24.0 - 12.0, [math.log2(2.0)])
    refuses(lambda: g.shape(np.array([1.0]), 2.0, 2.0), "")
    refuses(lambda: g.unshape(np.array([0.5]), 3.0, -3.0), "")
    refuses(lambda: g.grade(np.zeros((1, 1, 3)), g.identity_lut(2), float("nan"), 1.0), "")


def test_40_identity_grade_follows_the_range_policy():
    ident = g.identity_lut(33)
    assert ident.shape == (33, 33, 33, 3), "identity table shape"
    y = grey_row([-1.0, 0.0, 0.18, 1000.0])
    out = g.grade(y, ident, -12.0, 12.0, storage="exact")
    assert isinstance(out, np.ndarray) and out.shape == y.shape, "grade keeps the image shape"
    close(out[0, :, 0], [4.39453125e-05, 4.39453125e-05, 0.18, 737.28])
    close(out[0, :, 2], [4.39453125e-05, 4.39453125e-05, 0.18, 737.28])
    y2 = grey_row([0.005, 0.18, 4.0])
    out2 = g.grade(y2, ident, -4.0, 4.0, storage="exact")
    close(out2[0, :, 1], [0.01125, 0.18, 2.88])
    mirrored = g.grade(grey_row([-1.0]), ident, -12.0, 12.0, storage="exact", mutant="grade-abs")
    close(mirrored[0, 0, 0], 0.9999999999999993)
    refuses(lambda: g.grade(y, ident, storage="bogus"), "")


def test_40_exponent_clamp_bounds_the_half_range():
    close(g.floor_of(-30.0), 8.58306884765625e-08)
    close(g.unshape(np.array([-0.5]), -12.0, 12.0), [8.58306884765625e-08])
    close(g.ceil_of(30.0), 47185.92)
    close(g.unshape(np.array([1.5]), -12.0, 12.0), [47185.92])
    close(g.shape(np.array([1e-12]), -30.0, 12.0), [0.21428571428571427])


def test_40_lut_sample_reads_red_fastest_and_blends_tetrahedrally():
    perms = list(itertools.permutations((0.2, 0.5, 0.9)))
    offsets = [
        ((0, 0, 1), (0, 1, 1)),
        ((0, 1, 0), (0, 1, 1)),
        ((0, 0, 1), (1, 0, 1)),
        ((0, 1, 0), (1, 1, 0)),
        ((1, 0, 0), (1, 0, 1)),
        ((1, 0, 0), (1, 1, 0)),
    ]
    for p, want in zip(perms, offsets):
        res = g.tetra_weights(p)
        assert isinstance(res, tuple) and len(res) == 3, "tetra_weights returns a triple"
        o1, o2, w = res
        assert (tuple(o1), tuple(o2)) == want, f"offsets {o1} {o2} for {p}"
        close(w, [0.09999999999999998, 0.4, 0.3, 0.2])
    lut = small_table()
    blend = [(0.4800000000000001, 0.2, 0.7), (0.4, 0.2, 0.3), (0.45000000000000007, 0.2, 0.4),
             (0.31000000000000005, 0.5, 0.0), (0.33, 0.2, 0.0), (0.27, 0.5, 0.0)]
    for p, want in zip(perms, blend):
        s = g.lut_sample(lut, np.array(p))
        assert isinstance(s, np.ndarray) and s.shape == (3,), "lut_sample returns the shape of u"
        close(s, want)
    u = np.array([0.25, 0.5, 0.75])
    close(g.lut_sample(lut, u), [0.42500000000000004, 0.25, 0.5])
    close(g.lut_sample(lut, u, mutant="axis-swap"), [0.275, 0.5, 0.0])
    tri = g.lut_sample(lut, u, mutant="trilinear")
    close(tri, [0.42500000000000016, 0.125, 0.5625])
    assert abs(tri[1] - 0.25) > 0.1 and abs(tri[2] - 0.5) > 0.05, "trilinear is a different code path"
    batch = g.lut_sample(lut, np.array([perms[0], perms[3]]))
    assert batch.shape == (2, 3), "lut_sample vectorises over the leading axes"
    close(batch, [blend[0], blend[3]])


def test_40_lut_shift_mutant_gives_the_stretched_values():
    u = np.array([0.0, 0.25, 0.5, 1.0])
    pos = g.lut_position(u, 33)
    assert isinstance(pos, np.ndarray) and pos.shape == u.shape, "positions keep the shape"
    close(pos, [0.0, 8.0, 16.0, 32.0])
    close(g.lut_coord(pos, 33), [0.015151515151515152, 0.25757575757575757, 0.5, 0.9848484848484849])
    close(g.lut_position(u, 33, "lut-shift"), [0.0, 7.75, 16.0, 32.0])
    i0, f = g.lut_cell(np.array([0.0, 8.5, 32.0]), 33)
    assert i0.dtype == np.int64 and f.dtype == np.float64, "lut_cell dtypes"
    assert i0.tolist() == [0, 8, 31], f"cells {i0.tolist()}"
    close(f, [0.0, 0.5, 1.0])
    ident = g.identity_lut(33)
    pt = np.array([0.6030804661805171, 0.25, 0.9])
    close(g.lut_sample(ident, pt), pt)
    close(g.lut_sample(ident, pt, mutant="lut-shift"), [0.6063017307486583, 0.2421875, 0.9125])


def test_40_cube_text_round_trip_and_refusals():
    want = ['TITLE "identity 2"', "LUT_3D_SIZE 2", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1", "0 0 0", "1 0 0", "0 1 0",
            "1 1 0", "0 0 1", "1 0 1", "0 1 1", "1 1 1"]
    text = "\n".join(want) + "\n"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.cube"
        g.write_cube(p, g.identity_lut(2), "identity 2")
        assert p.read_bytes() == text.encode("ascii"), f"cube text {p.read_bytes()!r}"
        lut = g.load_cube(p)
        assert lut.shape == (2, 2, 2, 3) and lut.dtype == np.float64, "load_cube shape and dtype"
        assert np.array_equal(lut, g.identity_lut(2)), "round trip"
        tabbed = want[:4] + [line.replace(" ", "\t") for line in want[4:]]
        q = Path(d) / "tab.cube"
        q.write_bytes(("\n".join(tabbed) + "\n").encode("ascii"))
        assert np.array_equal(g.load_cube(q), g.identity_lut(2)), "tab separated table"

        def load(t):
            r = Path(d) / "r.cube"
            r.write_bytes(t.encode("latin-1"))
            return g.load_cube(r)

        refuses(lambda: load("\n".join(want[:-1]) + "\n"), "cube: expected 8 table lines, found 7")
        refuses(lambda: load("\n".join(want[:1] + want[2:]) + "\n"), "cube: missing LUT_3D_SIZE")
        bad = list(want)
        bad[5] = "1e39 0 0"
        refuses(lambda: load("\n".join(bad) + "\n"), "cube: line 6: a table line expects three finite numbers")
        refuses(lambda: load("e5 1 2\n" + text), "cube: line 1: unknown keyword e5")
        refuses(lambda: load("LUT_1D_SIZE 4\n"), "cube: line 1: LUT_1D_SIZE is not supported (3D tables only)")
        refuses(lambda: load(want[1] + "\n" + text), "cube: line 3: duplicate LUT_3D_SIZE")
        refuses(lambda: load(text + "TITLE x\n"), "cube: line 13: keyword after the table data")
        refuses(lambda: load(text.replace("LUT_3D_SIZE 2", "LUT_3D_SIZE 66")), "LUT_3D_SIZE expects one integer in [2, 65]")
        refuses(lambda: load(text.replace("DOMAIN_MAX 1 1 1", "DOMAIN_MAX 2 2 2")), "cube: domain must be 0..1")
        refuses(lambda: load(text.replace("DOMAIN_MAX 1 1 1", "DOMAIN_MAX 0 1 1")),
                "cube: DOMAIN_MIN must be below DOMAIN_MAX in every component")
        hi = g.identity_lut(2).copy()
        hi[1, 1, 1, 0] = 70000.0
        t = Path(d) / "hi.cube"
        refuses(lambda: g.write_cube(t, hi, "x"), "cube: value not finite as a half float")
        assert not t.exists(), "no file is written for a refused table"
        refuses(lambda: g.write_cube(t, np.zeros((2, 2, 3)), "x"), "cube: table shape must be (N, N, N, 3) with N in [2, 65]")


def test_40_look_lut_literals():
    lut = g.look_lut(33)
    assert isinstance(lut, np.ndarray) and lut.shape == (33, 33, 33, 3), "look table shape"
    close(lut[0, 0, 32], [0.963411141177984, 0.005270103097984, 0.0])
    close(lut[16, 16, 16], [0.53, 0.5, 0.47])
    close(lut[16, 32, 0], [0.09094904192484796, 0.992823917444848, 0.545136079684848])
    close(lut[0, 0, 0], [0.03, 0.0, 0.0])
    close(lut[32, 32, 32], [1.0, 1.0, 0.97])
    assert lut.min() >= 0.0 and lut.max() <= 1.0, "look table lies in [0, 1]"


def test_40_half_storage_rounds_to_nearest():
    v = np.array([0.1, 0.7, 0.01125, 2.88, 737.28])
    h = g.half(v)
    assert isinstance(h, np.ndarray) and h.dtype == np.float64 and h.shape == v.shape, "half returns float64"
    assert h.tolist() == [0.0999755859375, 0.7001953125, 0.01125335693359375, 2.880859375, 737.5], h.tolist()


def test_40_display_model_literals():
    a = g.aces(np.array([0.0, 0.18, 1.0, 4.0]))
    assert isinstance(a, np.ndarray) and a.shape == (4,), "aces keeps the shape"
    close(a, [0.0, 0.2668989203894968, 0.8037974683544302, 0.9734171097148379])
    close(g.tone_map(np.array([4.0]), 2.0), [1.5734171097148377])
    close(g.tone_map(np.array([4.0]), 8.0), [2.882508018805747])
    close(g.tone_map(np.array([0.18]), 2.0), g.aces(np.array([0.18])))
    c = g.srgb8(np.array([0.0, 0.18, 0.5, 1.0]))
    assert isinstance(c, np.ndarray) and c.dtype == np.int64, "srgb8 returns int64"
    assert c.tolist() == [0, 118, 188, 255], c.tolist()
    close(g.srgb_decode(np.array([0, 128, 255])), [0.0, 0.21586050011389926, 1.0])


def test_40_metrics_on_typed_arrays():
    a = np.array([1.0, 2.0, 0.0])
    b = np.array([1.0, 4.0, 0.0])
    assert abs(g.rel(a, b) - 0.5) < 1e-15, "rel"
    assert g.rel(np.array([0.0]), np.array([0.0])) == 0.0, "rel of zeros"
    assert g.rel(np.array([2.0**-14]), np.array([0.0])) == 1.0, "rel floor E0"
    assert abs(g.amp(np.array([1.0, 2.0]), b[:2]) - 0.6666666666666666) < 1e-15, "amp"
    assert g.rel(a, b, np.array([True, False, True])) == 0.0, "rel mask"
    x = np.array([[[10, 20, 30]]])
    y = np.array([[[10, 23, 29]]])
    assert g.codes(x, y) == 3, "codes"
    assert g.codes(x, y, np.array([[True]])) == 3, "codes pixel mask"
    assert g.count(x, y) == 1, "count"
    refuses(lambda: g.rel(a, b, np.array([False, False, False])), "")
    refuses(lambda: g.rel(a, b[:2]), "")
    refuses(lambda: g.amp(a, np.array([1.0, 1.0, 1.0])), "")
    refuses(lambda: g.count(x, np.zeros((1, 2, 3), dtype=np.int64)), "")


def test_40_record_fields_and_threshold_rule():
    r = g.record("X", "cmd", 0.0, 0.09, 2**-10)
    assert set(r) == {"gate", "command", "value", "control_value", "noise", "threshold"}, sorted(r)
    assert r["gate"] == "X" and r["command"] == "cmd", "gate and command"
    assert r["noise"] == 0.0009765625, r["noise"]
    close(r["threshold"], 0.009375)
    assert g.margin_ok(r) is True, "margin ok at 0.09"
    assert g.margin_ok(g.record("X", "cmd", 0.0, 8 * 2**-10, 2**-10)) is False, "margin fails at 8 steps"
    ri = g.record("Y", "cmd", 1, 12, 1, integer=True)
    assert ri["noise"] == 1 and ri["threshold"] == 3 and isinstance(ri["threshold"], int), ri
    c = g.count_record("Z", "cmd", 0, 5)
    assert c["noise"] == 0 and c["threshold"] == 0, c
    assert g.margin_ok(c) is True, "count record margin"
    assert g.margin_ok(g.count_record("Z", "cmd", 0, 0)) is False, "no corruption seen"
    assert g.margin_ok(g.count_record("Z", "cmd", 1, 5)) is False, "device differs"


def main():
    names = [n for n in list(globals()) if n.startswith("test_40_")]
    failed = 0
    for name in names:
        try:
            globals()[name]()
        except AssertionError as e:
            print(f"FAIL {name}: {e}")
            failed += 1
        except Exception as e:  # noqa: BLE001
            print(f"BROKEN {name}: {type(e).__name__}: {e}")
            failed += 1
    print("OK" if not failed else f"FAILED {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
