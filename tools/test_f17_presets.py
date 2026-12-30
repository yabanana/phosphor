"""Tests of tools/f17_presets.py (ticket 03c). Plain script, conventions R13."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f17_presets  # noqa: E402
from f17_presets import (  # noqa: E402
    PRESETS, preset, render_extent, option_value, render_size,
    lighting_options, forbidden_options, main,
)

SCENE = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh")
UNLIT = ("--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
         "--ao", "off", "--lighting-denoise", "off", "--fog", "off")
SIZE = ("--post", "--resolution", "3840x2160", "--render-scale", "0.6666666")
NAMES = ("native", "temporal", "denoised")


def test_03c_three_rows_and_each_call_returns_a_copy():
    assert sorted(PRESETS) == sorted(NAMES), sorted(PRESETS)
    for name in NAMES:
        assert "--upscaler" in preset(name), name
    p = preset("native")
    p.append("--frames")
    assert preset("native") == list(PRESETS["native"])


def test_03c_render_extent_follows_the_engine_in_float32():
    assert render_extent(3840, 2160, "0.6666666") == (2560, 1440)
    assert render_extent(3840, 2160, "0.6666667") == (2560, 1440)


def test_03c_every_row_renders_1440p_into_4k():
    for name in NAMES:
        row = preset(name)
        assert option_value(row, "--resolution") == "3840x2160", name
        assert render_size(row) == (2560, 1440), name


def test_03c_temporal_row_has_no_physical_lighting():
    assert lighting_options(preset("temporal")) == []
    assert lighting_options(["--shadows", "rt"]) == ["--shadows"]
    assert preset("temporal") == list(SCENE + UNLIT + ("--upscaler", "temporal") + SIZE)


def test_03c_denoised_row_never_asks_for_the_temporal_scaler():
    assert option_value(preset("denoised"), "--lighting-denoise") == "custom"
    assert option_value(preset("denoised"), "--upscaler") == "native"


def test_03c_rows_hold_no_measurement_effect_or_output_option():
    for name in NAMES:
        assert forbidden_options(preset(name)) == [], name
    assert forbidden_options(["--frames", "300"]) == ["--frames"]
    assert forbidden_options(["--grain", "0.5", "--bench", "2"]) == ["--grain"]
    for name in NAMES:
        row = preset(name)
        assert row[:len(SCENE)] == list(SCENE), name
        assert row[-len(SIZE):] == list(SIZE), name


def test_03c_no_option_twice_and_argv_json_lists_three_entries():
    for name in NAMES:
        opts = [e for e in preset(name) if e.startswith("--")]
        assert len(opts) == len(set(opts)), name
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "sub" / "03c.json"
        assert main(["argv-json", "--out", str(out)]) == 0
        ids = [e["id"] for e in json.loads(out.read_text())["entries"]]
    assert ids == ["preset-native", "preset-temporal", "preset-denoised"], ids


def run():
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_03c_") and callable(fn):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAIL %s: %s: %s" % (name, type(e).__name__, e))
    if failed:
        print("FAILED %d" % failed)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(run())
