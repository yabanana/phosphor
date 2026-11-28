#!/usr/bin/env python3
"""F16 ticket 43 corpus runner (red stub: the constants are final, every function raises until the code step)."""
from __future__ import annotations

import collections
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f15_corpus as corpus  # noqa: E402
import f15_corpus_page as page  # noqa: E402,F401

BLEND_MODELS = ("ClearCoatTest", "DiffuseTransmissionTest", "IridescenceDielectricSpheres", "IridescenceMetallicSpheres")
TRANSMISSION_MODELS = ("TransmissionTest", "TransmissionRoughnessTest", "TransmissionThinwallTestGrid", "AttenuationTest", "IORTestGrid",
                       "IridescenceSuzanne", "ABeautifulGame", "ToyCar", "AnisotropyBarnLamp")
APPLE9_MODELS = BLEND_MODELS + ("TransmissionTest",)
EXPECTED_BLEND = {"ClearCoatTest": [["Partial_Coating", 1, True, True, 1.0]], "DiffuseTransmissionTest": [["textbehind", 1, False, False, 0.25]],
                  "IridescenceDielectricSpheres": [["Guides Material", 3, True, True, 1.0]],
                  "IridescenceMetallicSpheres": [["Guides Material", 3, True, True, 1.0]]}
EXPECTED_TRANSMISSION = {"TransmissionTest": [12, 6], "TransmissionRoughnessTest": [5, 0], "TransmissionThinwallTestGrid": [10, 0],
                         "AttenuationTest": [16, 0], "IORTestGrid": [20, 0], "IridescenceSuzanne": [3, 0], "ABeautifulGame": [2, 0],
                         "ToyCar": [1, 0], "AnisotropyBarnLamp": [1, 0]}
EXPECTED_VOLUME_MODELS = ("TransmissionRoughnessTest", "TransmissionThinwallTestGrid", "AttenuationTest", "IORTestGrid", "IridescenceSuzanne",
                          "ABeautifulGame", "AnisotropyBarnLamp")
RT_OFF_FLAGS = (("--rt", "off"), ("--shadows", "csm"), ("--lighting", "legacy"), ("--reflections", "probes"), ("--lighting-denoise", "off"))
EXPECTED_TRANSPORT = {"c1": "rt", "c2": "raster", "c3": "probes", "c4": "raster"}
APPLE9_ENV = {"MTL_DEBUG_LAYER": "1"}
MASK_SHIFT = 64
TIMEOUT_SECONDS = 120
VALIDATE_TIMEOUT_SECONDS = 600
PAUSE_SECONDS = 2
MIN_FREE_BYTES = 2 * 10**9
F16_REPORT_LINE = re.compile(r"^TRANSPARENCY-(GATE|ACTIVATION) ")
MEASURED_ACTIVATION = re.compile(r"^TRANSPARENCY-ACTIVATION frame \d+ \| allocations \d+ \| measured 1$")
PROTECTED_OUT = ("build/f16-baseline", "build/f16-defects")
BASE_METALLIBS = ("shaders/phosphor.metallib", "shaders/phosphor-archive.metallib")
FREEZE_LIST = "freeze-candidates.json"
ALPHA_ZERO_MODELS = ("ClearCoatTest", "IridescenceDielectricSpheres", "IridescenceMetallicSpheres")
ALPHA_ZERO_CUTOFF = 2.0 ** -24
OVERRIDES_SCHEMA = "phosphor-material-overrides"
OVERRIDES_VERSION = 2
CAUSES = ("shadows", "reflections", "alpha-zero")
DATED_REPORT = "docs/research/2026-11-14-f15-khronos-corpus-report.md"
COLUMN_LABELS = {"c0": "C0 --transparency off", "c1": "C1 default", "c2": "C2 raster, RT", "c3": "C3 probes, no RT", "c4": "C4 raster, no RT",
                 "a9-c0": "A9 C0", "a9-c1": "A9 C1", "a9-c2": "A9 C2"}
EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_NON_DISCRIMINATING, EXIT_BUSY, EXIT_INTERNAL, EXIT_CAPTURE, EXIT_ATTRIBUTED = 0, 1, 2, 3, 4, 5, 6, 7

Image = collections.namedtuple("Image", "width height channels pixels")
FOLDERS = {}


class CorpusError(Exception):
    """A usage or input refusal (exit 2)."""


def _stub(*_args, **_kwargs):
    raise NotImplementedError("ticket 43 red stub")


def set_flag(command, flag, value):
    _stub()


def overrides_document(model):
    _stub()


def overrides_text(model):
    _stub()


def mirrored_instances(document):
    _stub()


def material_facts(corpus_dir, name):
    _stub()


def compare_facts(facts):
    _stub()


def static_facts(corpus_dir, models):
    _stub()


def decode_png(path):
    _stub()


def pixel_diff(a, b):
    _stub()


def coverage_mask(image):
    _stub()


def shift_mask(mask, width, height, dx, dy):
    _stub()


def subset_test(diff, mask, width):
    _stub()


def components(pixels, width, height):
    _stub()


def same_bytes(a, b):
    _stub()


def folder_models(folder, selected, failing=None, record_missing=None):
    _stub()


def folder_command(folder, model, out, binary, base_binary, corpus_dir):
    _stub()


def run_capture(command, folder, timeout, env_extra=None):
    _stub()


def capture_record(folder):
    _stub()


def attribute(diff, mask, width, height, causes):
    _stub()


def evaluate(args, family, judged=None):
    _stub()


def refuse_protected(path, option, args):
    _stub()


def until_f16_hits(roots):
    _stub()


def build_parser():
    _stub()


def main(argv=None):
    _stub()


if __name__ == "__main__":
    sys.exit(main())
