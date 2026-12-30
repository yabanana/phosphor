"""F17 ticket 03c: the argv lists of the three budget rows of D17 at the T2 preset.

One place for the rows measured by the cost baseline, the fused cost and the budget.
Standard library only; nothing here starts a process.
"""
import json
import math
import struct
import sys
from pathlib import Path

OUTPUT_SIZE = (3840, 2160)
RENDER_SIZE = (2560, 1440)
RENDER_SCALE = "0.6666666"

SCENE = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh")
UNLIT = ("--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
         "--ao", "off", "--lighting-denoise", "off", "--fog", "off")
LIT = ("--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16",
       "--gi-rays", "64", "--reflections", "off", "--ao", "off", "--fog", "on")
SIZE = ("--post", "--resolution", "3840x2160", "--render-scale", RENDER_SCALE)

PRESETS = {
    "native": SCENE + UNLIT + ("--upscaler", "native") + SIZE,
    "temporal": SCENE + UNLIT + ("--upscaler", "temporal") + SIZE,
    # D17 measures production reconstruction. RF 53 removed the MetalFX denoiser request.
    "denoised": SCENE + LIT + ("--lighting-denoise", "custom", "--upscaler", "native") + SIZE,
}
ROWS = {"a": "temporal", "b": "denoised", "native": "native"}

ROW_OPTIONS = frozenset(
    e for part in (SCENE, UNLIT, LIT, SIZE) for e in part if e.startswith("--")
) | {"--lighting-denoise", "--upscaler"}

PARSE_TAIL = ["--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen"]


def preset(name):
    if name not in PRESETS:
        raise KeyError("unknown preset " + name)
    return list(PRESETS[name])


def _f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def render_extent(width, height, scale_text):
    scale = _f32(float(scale_text))
    return tuple(max(32, math.ceil(_f32(_f32(base) * scale))) for base in (width, height))


def option_value(argv, option):
    values = [argv[i + 1] for i, word in enumerate(argv[:-1]) if word == option]
    return values[0] if values else None


def render_size(argv):
    res = option_value(argv, "--resolution")
    if res is None:
        raise ValueError("no --resolution in argv")
    w, h = res.split("x")
    scale = option_value(argv, "--render-scale")
    return render_extent(int(w), int(h), "1" if scale is None else scale)


def lighting_options(argv):
    out = []
    for i, word in enumerate(argv[:-1]):
        value = argv[i + 1]
        if word in out:
            continue
        if word == "--shadows" and value != "off":
            out.append(word)
        elif word == "--lighting" and value != "legacy":
            out.append(word)
        elif word in ("--gi", "--reflections", "--ao", "--lighting-denoise") and value != "off":
            out.append(word)
        elif word in ("--atmosphere", "--fog", "--clouds") and value == "on":
            out.append(word)
    return out


def forbidden_options(argv):
    out = []
    for word in argv:
        if word.startswith("--") and word not in ROW_OPTIONS and word not in out:
            out.append(word)
    return out


def main(argv):
    if argv == ["list"]:
        for name in ("native", "temporal", "denoised"):
            print(name, json.dumps(preset(name)))
        return 0
    if len(argv) == 3 and argv[0] == "argv-json" and argv[1] == "--out":
        entries = [{"id": "preset-" + n, "argv": preset(n) + PARSE_TAIL}
                   for n in ("native", "temporal", "denoised")]
        out = Path(argv[2])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"entries": entries}, indent=1) + "\n")
        return 0
    print("usage error: expected 'list' or 'argv-json --out FILE'", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
