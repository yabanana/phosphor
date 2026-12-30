"""F17 ticket 40b: tests of tools/f17_reference_lens.py (plain script, conventions R13 and R15)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy  # noqa: E402

import f17_reference_lens as L  # noqa: E402

TAN30 = 0.5773502691896256


def close(got, want, tol=1e-12):
    assert abs(got - want) <= tol, f"got {got!r}, want {want!r}"


def ramp():
    row = numpy.arange(1920, dtype=numpy.float64) + 0.5
    return numpy.broadcast_to(row[None, :, None], (1080, 1920, 3)).copy()


def test_40b_chromatic_aberration_on_a_ramp():
    r = ramp()
    for want, got in ((1.005, L.ca_scale(0, 0.5)), (1.0, L.ca_scale(1, 0.5)), (0.995, L.ca_scale(2, 0.5)),
                      (0.995, L.ca_scale(0, 0.5, "ca-swap"))):
        assert isinstance(got, float), f"ca_scale returned {type(got).__name__}"
        close(got, want)
    c = L.ca_coord(480.5, 1920, 1.005)
    assert isinstance(c, float), f"ca_coord returned {type(c).__name__}"
    close(c, 478.1025000000001)
    close(L.ca_coord(480.5, 1920, 0.995), 482.8975)
    close(L.ca_coord(0.5, 1920, 1.005), -4.2974999999999)
    out = L.chromatic_aberration(r, 0.5)
    assert isinstance(out, numpy.ndarray) and out.shape == r.shape and out.dtype == numpy.float64, "result type"
    close(out[270, 480, 0], 478.1025)
    close(out[270, 480, 1], 480.5)
    close(out[270, 480, 2], 482.8975)
    assert numpy.array_equal(out[..., 1], r[..., 1]), "green is not a copy"
    swapped = L.chromatic_aberration(r, 0.5, mutant="ca-swap")
    close(swapped[270, 480, 0], 482.8975)
    assert abs(out[270, 480, 0] - 482.9025) > 1e-3, "red matches the scale-about-the-origin value"


def test_40b_bilinear_clamps_to_the_edge():
    plane = ramp()[..., 0]
    v = L.bilinear(plane, -4.2975, 270.5)
    assert isinstance(v, float), f"bilinear returned {type(v).__name__}"
    close(v, 0.5)
    close(L.bilinear(plane, 9.5 + 0.5, 5.5), 10.0)
    q = L.bilinear(plane, 5.8, 3.5, weights="q8")
    assert isinstance(q, float), f"bilinear q8 returned {type(q).__name__}"
    close(q, 5.5 + 77.0 / 256.0)
    xs = numpy.array([[-4.2975, 10.0]])
    ys = numpy.array([[270.5], [5.5]])
    a = L.bilinear(plane, xs, ys)
    assert isinstance(a, numpy.ndarray) and a.shape == (2, 2), "broadcast shape"
    close(a[0, 0], 0.5)
    close(a[1, 1], 10.0)


def test_40b_vignette_literals():
    size = (1920, 1080)
    aspect = 1920 / 1080
    pts = ((960.0, 540.0), (0.5, 0.5), (1919.5, 539.5), (959.5, 0.5))
    want = (1.0, 0.17578449371778426, 0.23739715714746773, 0.5630207123233506)
    for p, w in zip(pts, want):
        v = L.vignette_cos4(p, size, TAN30, aspect)
        assert isinstance(v, float), f"vignette_cos4 returned {type(v).__name__}"
        close(v, w)
    close(L.vignette_cos4((0.5, 0.5), size, TAN30, aspect, mutant="vignette-cos2"), 0.41926661412254645)
    close(L.vignette_cos4((0.5, 0.5), size, TAN30, 1.0), 0.36041686583405197)
    img = numpy.ones((1080, 1920, 3), dtype=numpy.float64)
    out = L.vignette(img, 0.5, TAN30)
    assert isinstance(out, numpy.ndarray) and out.shape == img.shape and out.dtype == numpy.float64, "result type"
    close(out[0, 0, 0], 0.5878922468588921)
    close(out[0, 0, 2], 0.5878922468588921)
    close(out[540, 960, 1], 1.0 - 0.5 * (1.0 - L.vignette_cos4((960.5, 540.5), size, TAN30, aspect)))


def test_40b_grain_hash_value_and_amplitude_literals():
    for x, want in ((0, 0x0), (1, 0x688990C0), (2, 0xD1132181)):
        h = L.hash32(x)
        assert isinstance(h, int), f"hash32 returned {type(h).__name__}"
        assert h == want, f"hash32({x}) = {h:#x}, want {want:#x}"
    arr = L.hash32(numpy.array([0, 1, 2], dtype=numpy.uint32))
    assert isinstance(arr, numpy.ndarray) and arr.dtype == numpy.uint32, "hash32 array type"
    assert [int(v) for v in arr] == [0x0, 0x688990C0, 0xD1132181], "hash32 array values"
    cases = (((0, 0, 0, 0), 0x41F39E5E), ((1, 0, 0, 0), 0x2B4B55BB), ((0, 1, 0, 0), 0xB0EF959B),
             ((0, 0, 1, 0), 0x13F967EB), ((0, 0, 0, 1), 0xD3EC364E), ((640, 360, 30, 7), 0xC3FA47E1),
             ((640, 360, 30, 0), 0xA78F17DF))
    for args, want in cases:
        h = L.grain_hash(*args)
        assert isinstance(h, int), f"grain_hash returned {type(h).__name__}"
        assert h == want, f"grain_hash{args} = {h:#x}, want {want:#x}"
    assert L.grain_hash(640, 360, 30, 7, mutant="grain-unseeded") == 0xA78F17DF, "unseeded must equal seed 0"
    for h, want in ((0x41F39E5E, -0.484752893447876), (0xC3FA47E1, 0.5310753583908081), (0, -1.0),
                    (0x80000000, 0.0), (0xFFFFFFFF, 0.9999998807907104)):
        v = L.grain_value(h)
        assert isinstance(v, float), f"grain_value returned {type(v).__name__}"
        assert v == want, f"grain_value({h:#x}) = {v!r}, want {want!r}"
    amps = (0.0, 0.11890597410548229, 0.15, 0.21715728752538094, 0.2303847577293368, 0.19999999999999996,
            0.19999999999999996)
    for y, want in zip((0.0, 0.18, 0.25, 0.5, 0.75, 1.0, 2.0), amps):
        a = L.grain_amplitude(y, 1.0)
        assert isinstance(a, float), f"grain_amplitude returned {type(a).__name__}"
        close(a, want)
    close(L.grain_amplitude(-1.0, 1.0), 0.0)


def test_40b_grain_image_depends_on_frame_and_seed():
    d = numpy.full((4, 8, 3), 0.5)
    a = L.grain(d, 0.5, 1, 7)
    assert isinstance(a, numpy.ndarray) and a.shape == d.shape and a.dtype == numpy.float64, "result type"
    assert numpy.array_equal(a, L.grain(d, 0.5, 1, 7)), "grain is not repeatable"
    assert not numpy.array_equal(a, L.grain(d, 0.5, 1, 6)), "frame is ignored"
    assert not numpy.array_equal(a, L.grain(d, 0.5, 2, 7)), "seed is ignored"
    u1 = L.grain(d, 0.5, 1, 7, mutant="grain-unseeded")
    u2 = L.grain(d, 0.5, 2, 7, mutant="grain-unseeded")
    assert numpy.array_equal(u1, u2), "the unseeded mutant still depends on the seed"
    g = L.grain(d, 1.0, 0, 0)
    close(g[0, 0, 0], 0.39473237653877924)
    close(g[0, 0, 2], 0.39473237653877924)


def test_40b_absent_operators_return_the_input_object():
    x = numpy.linspace(0.0, 1.0, 4 * 6 * 3).reshape(4, 6, 3)
    assert L.display_ops(x) is x, "an absent chain must return the input object"
    assert L.display_ops(x, ca=0.0, vignette=0.0) is x, "strength 0 is absence"
    v = L.display_ops(x, vignette=0.5)
    assert v is not x, "vignette 0.5 returned the input object"
    assert isinstance(v, numpy.ndarray) and v.shape == x.shape and v.dtype == numpy.float64, "result type"
    assert not numpy.array_equal(v, x), "vignette 0.5 changed nothing"
    c = L.display_ops(x, ca=0.5)
    assert c is not x and not numpy.array_equal(c, x), "chromatic aberration 0.5 changed nothing"
    assert numpy.array_equal(c, L.f17_reference_grade.half(c)), "ca output is not stored through half"
    e = L.display_ops(x, vignette=0.5, storage="exact")
    assert numpy.array_equal(e, L.vignette(x, 0.5, math.tan(math.radians(30.0)))), "exact storage differs"


def main():
    names = [n for n in list(globals()) if n.startswith("test_40b_")]
    failed = 0
    broken = False
    for name in names:
        try:
            globals()[name]()
        except AssertionError as e:
            print(f"FAIL {name}: {e}")
            failed += 1
        except Exception as e:  # noqa: BLE001
            print(f"BROKEN {name}: {type(e).__name__}: {e}")
            failed += 1
            broken = True
    print("OK" if not failed else f"FAILED {failed}")
    return 2 if broken else (1 if failed else 0)


if __name__ == "__main__":
    sys.exit(main())
