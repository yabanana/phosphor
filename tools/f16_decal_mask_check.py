#!/usr/bin/env python3
"""F16 ticket 37 / brief 37b: the backend of the decal tile mask keys of tools/f16_keys/37b.py (inert until step 2)."""
from __future__ import annotations

import pathlib
import subprocess  # noqa: F401  (the test patches `backend.subprocess.run`)
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402,F401

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 240
USAGE = "usage: f16_decal_mask_check.py BINARY OUTDIR RIG [--control mask]"

BASE = ["--scene", "procedural", "--bench", "2", "--material-scenario", "decal-mask-64", "--render-path", "visibility",
        "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
        "--ao", "off", "--lighting-denoise", "off", "--resolution", "1280x720", "--warmup", "32", "--frames", "32",
        "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--debug-decals", "1"]

RIGS = {
    "mask-64": [],
    "mask-64-1080": ["--resolution", "1920x1080"],
    "near": ["--material-scenario", "decal-mask-near"],
    "behind": ["--material-scenario", "decal-mask-behind"],
    "appear": ["--material-scenario", "decal-mask-appear", "--warmup", "64", "--frames", "64"],
    "appear-nosync": ["--material-scenario", "decal-mask-appear", "--warmup", "64", "--frames", "64", "--no-pipeline-archive"],
    "apple9": ["--force-family", "apple9"],
    "async": ["--debug-async-compute"],
    "transients": ["--debug-graph-transients"],
    "temporal": ["--post", "--upscaler", "temporal"],
    "resize": ["--resize-every", "20"],
    "scale": ["--post", "--upscaler", "native", "--render-scale", "0.75"],
}
CONTROLS = {"mask": ["--debug-decals-corrupt", "mask"]}


def build_command(binary, outdir, rig, control):
    raise NotImplementedError("37b: step 2")


def parse_decals(text):
    raise NotImplementedError("37b: step 2")


def judge(rig, control, returncode, text, report):
    raise NotImplementedError("37b: step 2")


def main(argv=None):
    print("37b: not written yet", file=sys.stderr)
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
