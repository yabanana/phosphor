"""F17 ticket 47b: tests of tools/f17_grade_rig.py (plain script, conventions R13 with its amendment: only an
AssertionError is a FAIL, any other exception is BROKEN)."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import f17_fixtures as fx  # noqa: E402
import f17_grade_rig as rig  # noqa: E402
import f17_reference_grade as g  # noqa: E402

TESTDATA = Path(__file__).resolve().parent / "testdata"
LEVELS = [0, 0.18, 0.5, 1, 1.5, 4]


def display_images():
    s = np.zeros((16, 16, 3), dtype=np.float64)
    for y in range(16):
        s[y, :, :] = LEVELS[y % 6]
    png_sdr = g.srgb8(g.tone_map(s, 1))
    png_edr = g.srgb8(np.clip(g.tone_map(s, 2), 0, 1))
    return s, png_sdr, png_edr


def test_47b_bounds_literals():
    lo, hi = rig.bounds(-4, 4)
    assert type(lo) is float and type(hi) is float, (type(lo), type(hi))
    assert (lo, hi) == (0.01125, 2.88), (lo, hi)
    assert rig.bounds(-12, 12) == (4.39453125e-05, 737.28), rig.bounds(-12, 12)
    assert rig.bounds(-5, 4)[0] == 0.005625, rig.bounds(-5, 4)
    assert 2 * rig.bounds(-4, 4)[0] == 0.0225, "twice the floor"


def test_47b_classes_of_a_typed_image():
    img = np.array([[(-0.05, 0.005, 3.0), (0.5, 0.5, 0.5), (-0.01, 0.0, 2.88), (0.01125, 2.88, 1.0)]], dtype=np.float64)
    c = rig.classes(img, -4, 4)
    assert set(c) == {"negative", "below", "above", "inside"}, sorted(c)
    for k in ("negative", "below", "above"):
        assert c[k].dtype == bool and c[k].shape == (1, 4, 3), (k, c[k].dtype, c[k].shape)
    assert c["inside"].dtype == bool and c["inside"].shape == (1, 4), (c["inside"].dtype, c["inside"].shape)
    got = (int(c["negative"].sum()), int(c["below"].sum()), int(c["above"].sum()), int(c["inside"].sum()))
    assert got == (1, 2, 1, 2), got
    o = rig.outside(img, -4, 4)
    assert o.dtype == bool and o.shape == (1, 4, 3), (o.dtype, o.shape)
    assert int(o.sum()) == 5, int(o.sum())


def test_47b_gamut_chart_is_valid_and_its_absolute_value_is_not():
    img = g.half(fx.fixture("gamut-chart", 1280, 720)["color"])
    ok, counts = rig.chart_valid(img, -4, 4)
    assert isinstance(counts, dict) and set(counts) == {"negative", "below", "above", "inside"}, counts
    want = {"negative": 136800, "below": 1245600, "above": 482400, "inside": 100800}
    assert counts == want, counts
    assert ok is True, ok
    ok2, counts2 = rig.chart_valid(np.abs(img), -4, 4)
    assert ok2 is False, ok2
    assert counts2["negative"] == 0, counts2


def test_47b_range_policy_clips_both_sides():
    img = np.zeros((1, 4, 3), dtype=np.float64)
    for x, v in enumerate((-1, 0.005, 0.18, 100)):
        img[0, x, :] = v
    r = rig.range_policy(img, -4, 4)
    assert isinstance(r, np.ndarray) and r.shape == (1, 4, 3) and r.dtype == np.float64, (type(r), r.shape, r.dtype)
    for x, v in enumerate((0.01125, 0.01125, 0.18, 2.88)):
        for c in range(3):
            assert r[0, x, c] == v, (x, c, r[0, x, c], v)


def test_47b_coherence_is_zero_on_the_display_model():
    s, sdr, edr = display_images()
    r = rig.coherence(s, s.copy(), sdr, edr)
    assert set(r) == {"c1_count", "c2_members", "c2_codes", "c3_members", "c3_darker", "codes", "valid"}, sorted(r)
    for k in ("c1_count", "c2_members", "c2_codes", "c3_members", "c3_darker", "codes"):
        assert type(r[k]) is int, (k, type(r[k]))
    assert r["valid"] is True, r
    assert r["c1_count"] == 0, r
    assert r["c2_codes"] == 0, r
    assert r["c3_darker"] <= 0, r
    assert r["codes"] == 0, r
    assert r["c2_members"] == 576 and r["c3_members"] == 192, r


def test_47b_coherence_counts_differing_scene_referred_pixels():
    s, sdr, edr = display_images()
    e = s.copy()
    e[3, 5, 1] += 0.5
    r = rig.coherence(s, e, sdr, edr)
    assert type(r["c1_count"]) is int, type(r["c1_count"])
    assert r["c1_count"] == 1, r
    mutant = int(np.any(sdr != edr, axis=2).sum())
    assert mutant == 64, mutant
    assert r["c1_count"] != mutant, "the PNG comparison would count 64"


def test_47b_coherence_reports_edr_darker():
    s, sdr, edr = display_images()
    e = edr.copy()
    y = LEVELS.index(1.5)
    assert e[y, 0, 0] == 255 and sdr[y, 0, 0] == 241, (e[y, 0, 0], sdr[y, 0, 0])
    e[y, 0, 0] = 239
    r = rig.coherence(s, s.copy(), sdr, e)
    assert type(r["c3_darker"]) is int, type(r["c3_darker"])
    assert r["c3_darker"] == 2, r
    assert r["codes"] == 2, r


def test_47b_coherence_needs_members_on_both_sides_of_one():
    s = np.full((16, 16, 3), 0.5, dtype=np.float64)
    sdr = g.srgb8(g.tone_map(s, 1))
    edr = g.srgb8(np.clip(g.tone_map(s, 2), 0, 1))
    r = rig.coherence(s, s.copy(), sdr, edr)
    assert type(r["valid"]) is bool, type(r["valid"])
    assert r["c2_members"] == 768 and r["c3_members"] == 0, r
    assert r["valid"] is False, r


def test_47b_committed_tables_are_what_the_reference_writes():
    specs = (
        ("f17_identity33.cube", g.identity_lut(33), "identity 33", 35941),
        ("f17_look33.cube", g.look_lut(33), "look 33", 35941),
        ("f17_look17.cube", g.look_lut(17), "look 17", 4917),
    )
    with tempfile.TemporaryDirectory() as tmp:
        for name, lut, title, lines in specs:
            path = TESTDATA / name
            assert path.is_file(), f"missing {name}"
            ref = Path(tmp) / name
            g.write_cube(ref, lut, title)
            data = path.read_bytes()
            assert data == ref.read_bytes(), f"{name} differs from the reference writer"
            assert len(data.decode("ascii").splitlines()) == lines, (name, len(data.decode("ascii").splitlines()))


def main():
    names = [n for n in list(globals()) if n.startswith("test_47b_")]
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
