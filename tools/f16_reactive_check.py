#!/usr/bin/env python3
"""F16 ticket 20a (brief 20a1): red skeleton, every function inert."""
from __future__ import annotations

import math
import pathlib
import re
import sys
import typing

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402
import f16_particles_reference as ref  # noqa: E402
import gpu_lock  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
BUDGET_SECONDS = 270
RUN_TIMEOUT_SECONDS = 120
WIDTH, HEIGHT = 1280, 720
FRAMES, CAPTURE_FRAME = 16, 15
PARTICLE_FRAMES, PARTICLE_FRAME = 120, 119
STEP = 1.0 / 255.0
TEMPORAL_LIMIT = 0.9
COVERAGE_FLOOR = 2.0 ** -11
BAND = 2
RESOURCE = "Reactive mask with transparents"
PANE_SCENE, PANE_BACKGROUND = "pane-room", "pane-room/bg=1"
PARTICLE_SCENE = "particles-image-sparse"
CAMERA_POSITION, CAMERA_TARGET, FOV_Y_DEGREES = (0.0, 1.6, 4.5), (0.0, 1.2, 0.0), 60.0
PANE_A = ((0.0, 1.2, 0.0), 0.0, 1.0, 0.75)
PANE_B = ((1.2, 1.2, -1.0), -30.0, 0.75, 0.75)
ONE_MINUS_T = (0.0, 0.5, 0.8, 0.9)
REACTIVE_OFF = ("--debug-transparency-corrupt", "reactive-off")
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
USAGE = "usage: f16_reactive_check.py BINARY OUTDIR RIG [--control NAME]"
MODE_TOKENS = {
    "temporal": ("--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
                 "--lighting-denoise", "off", "--post", "--upscaler", "temporal"),
    "native": ("--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
               "--lighting-denoise", "off", "--post", "--upscaler", "native"),
    "denoised": ("--rt", "on", "--shadows", "rt", "--lighting", "clustered", "--gi", "off", "--reflections", "off", "--ao", "off",
                 "--lighting-denoise", "metalfx", "--metalfx-native-diagnostic", "--post", "--upscaler", "native", "--atmosphere", "off",
                 "--fog", "off", "--clouds", "off"),
}
RIGS = {
    "pane": {"kind": "pane", "mode": "temporal", "extra": (), "controls": ("reactive-off",)},
    "pane-denoised": {"kind": "denoised", "mode": "denoised", "extra": (), "controls": ("reactive-off",)},
    "pane-native": {"kind": "native", "mode": "native", "extra": (), "controls": ("temporal",)},
    "pane-graph": {"kind": "graph", "mode": "temporal", "extra": (), "controls": ("opaque-pass",)},
    "pane-overflow": {"kind": "equal", "mode": "temporal", "extra": tuple(f16_check.OVERFLOW_ARGS), "controls": ("reactive-off",)},
    "pane-apple9": {"kind": "pane", "mode": "temporal", "extra": ("--force-family", "apple9"), "controls": ("reactive-off",)},
    "pane-async": {"kind": "equal", "mode": "temporal", "extra": ("--debug-async-compute",), "controls": ("reactive-off",)},
    "pane-transients": {"kind": "equal", "mode": "temporal", "extra": ("--debug-graph-transients",), "controls": ("reactive-off",)},
    "particles-sparse": {"kind": "particles", "mode": "temporal", "extra": (), "controls": ("reactive-off",)},
}


class InvalidRun(Exception):
    """A run (or the whole invocation) that is not evidence: exit 3."""


class Result(typing.NamedTuple):
    returncode: typing.Optional[int]
    text: str
    report: typing.Optional[dict]


def head(binary, scene, mode, frames=FRAMES):
    return []


def pane_command(binary, outdir, mode, background=False, extra=(), graph=False):
    return []


def particle_command(binary, outdir, extra=()):
    return []


def particle_background_command(binary, outdir):
    return []


def camera_basis():
    return None


def pane_labels(width=WIDTH, height=HEIGHT):
    return np.zeros((height, width), dtype=np.uint8)


def band_mask(labels, radius=BAND):
    return np.zeros(labels.shape, dtype=bool)


def read_mask(path):
    return None


def temporal_judge(mask, existing, labels, band):
    return {"met": False}


def denoised_judge(mask, existing, labels, band):
    return {"met": False}


def exact_judge(candidate, reference):
    return {"met": False}


def parse_graph(text):
    return {"passes": {}, "resources": {}, "reads": [], "writes": []}


def graph_judge(parsed, passes, need_depth_read):
    return {"met": False}


def native_judge(parsed, mask, existing):
    return {"met": False}


def particle_coverage(dump, camera):
    shape = (int(camera["height"]), int(camera["width"]))
    return np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool), np.ones(shape, dtype=np.float64)


def particle_judge(mask, existing, alpha, covered, rim, transmittance):
    return {"met": False}


def is_count(value):
    return False


def read_report_file(folder):
    return None


def run_renderer(command, folder, deadline, timeout):
    return Result(None, "", None)


def process_problems(result):
    return []


def deferred_draws(report):
    return None


def deferred_problems(report):
    return []


def missing_files(base, names):
    return []


def new_summary(rig, control):
    return {}


def run_rig(binary, outdir, rig, control, summary):
    return EXIT_INVALID, ""


def plain(value):
    return value


def write_summary(outdir, summary):
    return None


def parse_arguments(argv):
    return "inert"


def one_line(text):
    return str(text)


def main(argv=None):
    return EXIT_INVALID


if __name__ == "__main__":
    sys.exit(main())
