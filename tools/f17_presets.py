"""F17 ticket 03c: the argv lists of the three budget rows of D17 (stub)."""
import json
import sys
from pathlib import Path

PRESETS = {"native": (), "temporal": (), "denoised": ()}
ROWS = {"a": "temporal", "b": "denoised", "native": "native"}


def preset(name):
    if name not in PRESETS:
        raise KeyError("unknown preset " + name)
    return list(PRESETS[name])


def render_extent(width, height, scale_text):
    return (0, 0)


def option_value(argv, option):
    return None


def render_size(argv):
    return (0, 0)


def lighting_options(argv):
    return []


def forbidden_options(argv):
    return []


def main(argv):
    if len(argv) == 3 and argv[0] == "argv-json" and argv[1] == "--out":
        out = Path(argv[2])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"entries": []}))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
