#!/usr/bin/env python3
"""F17 ticket 09d: tests of tools/f17_accumulate.py (plain script, numpy; run with the numpy interpreter)."""
import math
import pathlib
import struct
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import f17_accumulate as acc  # noqa: E402
import numpy as np  # noqa: E402


def isclose(value, expected):
    return math.isclose(value, expected, rel_tol=1e-9)


def expect(value, expected, what):
    assert isclose(value, expected), f"{what}: {value!r} != {expected!r}"


def write_raw_pfm(path, width, height, pixels_bottom_first):
    """Byte-by-byte writer (not write_pfm): pixels are (r, g, b) tuples, bottom row first."""
    data = b"PF\n%d %d\n-1.0\n" % (width, height)
    for r, g, b in pixels_bottom_first:
        data += struct.pack("<3f", r, g, b)
    pathlib.Path(path).write_bytes(data)


def grey(points, width, height):
    """Grey image (H, W, 3) whose weight is 1.0 at (column, row) points or the given dict value."""
    image = np.zeros((height, width, 3), dtype=np.float64)
    items = points.items() if isinstance(points, dict) else ((p, 1.0) for p in points)
    for (x, y), w in items:
        image[y, x, :] = w
    return image


def disc_image():
    image = np.zeros((64, 64, 3), dtype=np.float64)
    for y in range(64):
        for x in range(64):
            if (x + 0.5 - 32) ** 2 + (y + 0.5 - 32) ** 2 <= 144:
                image[y, x, :] = 1.0
    return image


def gauss_image():
    image = np.zeros((96, 96, 3), dtype=np.float64)
    for y in range(96):
        for x in range(96):
            image[y, x, :] = math.exp(-((x + 0.5 - 48) ** 2 + (y + 0.5 - 48) ** 2) / 72.0)
    return image


def segment_image():
    return grey([(10 + 2 * i, 12 + i) for i in range(16)], 64, 32)


def test_09d_mean_is_accumulated_in_float64(tmp):
    paths = []
    for name, value in (("a.pfm", 1e8), ("b.pfm", 1.0), ("c.pfm", -1e8)):
        path = pathlib.Path(tmp) / name
        write_raw_pfm(path, 1, 1, [(value, value, value)])
        paths.append(str(path))
    mean = acc.mean_of(paths)
    assert mean.shape == (1, 1, 3), f"shape {mean.shape}"
    assert mean.dtype == np.float64, f"dtype {mean.dtype}"
    expect(float(mean[0, 0, 0]), 0.3333333333333333, "mean")


def test_09d_mean_refuses_frames_of_different_size(tmp):
    a = pathlib.Path(tmp) / "a.pfm"
    b = pathlib.Path(tmp) / "b.pfm"
    write_raw_pfm(a, 2, 2, [(1.0, 1.0, 1.0)] * 4)
    write_raw_pfm(b, 2, 1, [(1.0, 1.0, 1.0)] * 2)
    assert a.stat().st_size == 60 and b.stat().st_size == 36
    try:
        acc.mean_of([str(a), str(b)])
    except ValueError as error:
        assert str(error) == "frame b.pfm is 2x1, expected 2x2", f"message {str(error)!r}"
        return
    raise AssertionError("no ValueError")


def test_09d_pfm_top_row_first(tmp):
    path = pathlib.Path(tmp) / "f.pfm"
    # 1 wide, 2 high: the bottom row is stored first.
    write_raw_pfm(path, 1, 2, [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])
    assert path.stat().st_size == 36, f"size {path.stat().st_size}"
    image = acc.read_pfm(str(path))
    assert image.shape == (2, 1, 3), f"shape {image.shape}"
    assert [float(v) for v in image[0, 0]] == [4.0, 5.0, 6.0], f"top pixel {image[0, 0]}"
    assert [float(v) for v in image[1, 0]] == [1.0, 2.0, 3.0], f"bottom pixel {image[1, 0]}"


def test_09d_predicted_coc_matches_d06(tmp):
    args = (60.0, 0.024, 2.8, 3.0)
    expect(acc.predicted_coc_px(*args, 6.0, 1080), 1.1652157083776074, "coc at 6 m")
    expect(acc.predicted_coc_px(*args, 1.5, 1080), -2.3304314167552147, "coc at 1.5 m")


def test_09d_disc_diameter_and_flatness(tmp):
    measured = acc.measure_disc(disc_image())
    expect(measured["diameter_px"], 23.880655650247846, "diameter")
    expect(measured["flatness"], 1.333009706788326, "flatness")
    expect(measured["centre"][0], 32.0, "centre x")
    expect(measured["centre"][1], 32.0, "centre y")
    m = acc.moments(disc_image())
    assert sorted(m) == sorted(["sum", "cx", "cy", "cxx", "cyy", "cxy", "m2", "m4", "flatness"]), f"keys {sorted(m)}"
    expect(m["sum"], 448.0, "sum")
    expect(m["cxx"], 35.642857142857146, "cxx")
    expect(m["cyy"], 35.642857142857146, "cyy")
    assert abs(m["cxy"]) < 1e-9, f"cxy {m['cxy']}"
    try:
        acc.moments(np.zeros((4, 4, 3)), 0.0)
    except ValueError:
        return
    raise AssertionError("moments of zeros did not raise ValueError")


def test_09d_point_footprint_variance_is_subtracted(tmp):
    measured = acc.measure_disc(disc_image(), point_variance_px2=26.642857142857146)
    expect(measured["diameter_px"], 12.0, "diameter")


def test_09d_gaussian_is_not_a_disc(tmp):
    tolerance_px = 2 * (24.0 - 23.880655650247846)
    flatness_tolerance = (2.0 - 4.0 / 3.0) / 2
    disc = acc.validate_disc(disc_image(), 24.0, tolerance_px, flatness_tolerance)
    assert disc["pass"] is True, f"disc fixture failed: {disc}"
    gauss = acc.validate_disc(gauss_image(), 24.0, tolerance_px, flatness_tolerance)
    expect(gauss["diameter_px"], 23.999999999999094, "gauss diameter")
    expect(gauss["flatness"], 1.9999999999976905, "gauss flatness")
    assert gauss["pass"] is False, f"Gaussian passed: {gauss}"


def test_09d_segment_length_from_moments(tmp):
    measured = acc.measure_segment(segment_image())
    expect(measured["length_px"], 35.70714214271425, "length")
    expect(measured["angle_deg"], 26.56505117707799, "angle")


def test_09d_predicted_blur_matches_d10(tmp):
    vx, vy, length = acc.predicted_blur_px((48, 0), (2560, 1440), (3840, 2160), 0.5)
    expect(length, 36.0, "length")
    expect(vx, 36.0, "vx")
    assert abs(vy) < 1e-12, f"vy {vy}"
    expect(acc.predicted_blur_px((30, 40), (2560, 1440), (3840, 2160), 0.5)[2], 37.5, "oblique length")


def test_09d_subframe_bias_is_the_discrete_variance(tmp):
    bias = grey([(10 + 3 * i, 4) for i in range(4)], 32, 8)
    ok = acc.validate_segment(bias, 12.0, 1e-6, subframes=4)
    expect(ok["expected_px"], 11.618950038622252, "expected_px")
    assert ok["pass"] is True, f"bias fixture failed: {ok}"
    plain = acc.validate_segment(bias, 12.0, 1e-6)
    assert plain["pass"] is False, f"unbiased check passed: {plain}"
    expect(plain["error_px"], 0.38104996137774805, "error_px")
    wide = grey([(10 + i, 4) for i in range(64)], 96, 8)
    measured = acc.measure_segment(wide)["length_px"]
    expect(measured, 63.99218702310463, "64-point length")
    assert math.isclose(acc.segment_bias(64) * 64, measured, rel_tol=0, abs_tol=1e-9), "segment_bias(64)"
    assert acc.segment_bias(1) == 0.0, f"segment_bias(1) = {acc.segment_bias(1)}"
    try:
        acc.segment_bias(0)
    except ValueError as error:
        assert str(error) == "subframes must be >= 1, got 0", f"message {str(error)!r}"
        return
    raise AssertionError("segment_bias(0) did not raise")


TESTS = [
    test_09d_mean_is_accumulated_in_float64,
    test_09d_mean_refuses_frames_of_different_size,
    test_09d_pfm_top_row_first,
    test_09d_predicted_coc_matches_d06,
    test_09d_disc_diameter_and_flatness,
    test_09d_point_footprint_variance_is_subtracted,
    test_09d_gaussian_is_not_a_disc,
    test_09d_segment_length_from_moments,
    test_09d_predicted_blur_matches_d10,
    test_09d_subframe_bias_is_the_discrete_variance,
]


def main():
    failed = 0
    for test in TESTS:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                test(tmp)
        except Exception as error:  # noqa: BLE001 - every exception is one failure
            failed += 1
            reason = str(error) if isinstance(error, AssertionError) else f"{type(error).__name__}: {error}"
            print(f"FAIL {test.__name__}: {reason}")
    if failed:
        print(f"FAILED {failed}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
