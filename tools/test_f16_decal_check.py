#!/usr/bin/env python3
"""F16 ticket 38b1 (brief 38b3): tests of tools/f16_decal_check.py (the backend of the DEC-1 / DEC-2 / DEC-3 keys) and of the key module
tools/f16_keys/38b1.py.

A `fake-renderer` shell script (a temporary folder, no GPU, no lock, the wrapper is never run) appends its argv to a calls file and serves
the canned PFM, report, snapshot folder, log and exit code of the run named by the stem of its `--capture-linear` path; the backend's `main`
runs in process.  The tables of the brief (every run of every rig, the modes, the base command) are typed below as literals and the
backend's own table and commands must equal them.  Two image sizes: small images (16 x 8, the backend's resolution patched) for the pair,
inactive, appear, overflow and invalid-run cases, and the gate's 1280 x 720 for the footprint and outside rigs (the reference's counts
are only within 0.5 % of the polygon areas at that size).

Run offline (also `ctest -R f16_decal_check_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_decal_check.py [Class ...]
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_decal_check as backend  # noqa: E402
import f16_reference  # noqa: E402
import test_f16_reference_decal as refcases  # noqa: E402

ORIGINAL_BASE = backend.BASE

# --- the brief's tables, typed -----------------------------------------------------------------------------------------------------
BASE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --resolution 1280x720 "
        "--frames 128 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen")
MODES = {
    "U": "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off",
    "C": "--rt on --shadows rt --lighting clustered --gi off --reflections off --ao off --lighting-denoise off",
    "R": "--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off",
    "D": "--rt on --shadows rt --lighting restir --gi ddgi --reflections off --ao off --lighting-denoise off",
    "X": "--rt on --shadows rt --lighting restir --gi off --reflections rt --ao rtao --lighting-denoise custom",
}
GUIDES = ["guide-albedo", "guide-normal", "guide-material", "guide-emission"]
FP, AW, FPU, AWU = "decal-footprint", "decal-footprint-away", "decal-footprint-unlit", "decal-footprint-away-unlit"
APPLE9, OFF, CORRUPT = "--force-family apple9", "--decals off", "--debug-decals-corrupt after-guides"
TEMPORAL, ATMOSPHERE = "--post --upscaler temporal", "--atmosphere on --fog on --clouds on"
OVERFLOW_ARGS = "--debug-meshlets 1 --debug-meshlets-corrupt count"


def row(name, scene, signal, extras="", frame=127, snap=False):
    return (name, scene, signal, frame, extras, snap)


def eq_scene(kind, side):
    return f"decal-equals-material-{kind}" + ("-ref" if side == "B" else "")


def pair_rows(kind, signals, extras="", tag=""):
    rows = []
    for signal in signals:
        rows.append(row(f"A-{signal}{tag}", eq_scene(kind, "A"), signal, extras))
        rows.append(row(f"B-{signal}{tag}", eq_scene(kind, "B"), signal, extras))
    return rows


def outside_rows(fp, aw, signals, snap_signal):
    rows = []
    for signal in signals:
        rows.append(row(f"FP-{signal}", fp, signal, snap=signal == snap_signal))
        rows.append(row(f"AW-{signal}", aw, signal))
    return rows


def inactive_rows(flag):
    # T-hdr-off is "the SAME run with --decals off": the rig's flag stays (F1 of the merge review)
    return [row("T-hdr-inactive", FPU, "hdr", flag), row("T-hdr-off", FPU, "hdr", f"{flag} {OFF}"), row("T-hdr", FPU, "hdr")]


def footprint_rows(scene):
    return [row("FP-guide-albedo", scene, "guide-albedo", snap=True), row("FP-guide-material", scene, "guide-material")]


# rig -> (mode, timing, runs); `timing` = the runs drop --no-gpu-timing
RIG_TABLE = {
    "equal-unlit": ("U", False, pair_rows("unlit", ["hdr"])),
    "equal-clustered": ("C", False, pair_rows("clustered", ["hdr"] + GUIDES)),
    "equal-restir": ("R", False, pair_rows("restir", ["hdr"] + GUIDES)),
    "equal-ddgi": ("D", False, pair_rows("ddgi", GUIDES + ["direct"])),
    "equal-rtrefl": ("X", False, pair_rows("rtrefl", GUIDES + ["direct"])),
    "equal-ddgi-hdr": ("D", False, pair_rows("ddgi", ["hdr"])),
    "equal-rtrefl-hdr": ("X", False, pair_rows("rtrefl", ["hdr"])),
    "equal-restir-atmosphere": ("R", False, pair_rows("restir", ["hdr"], ATMOSPHERE)),
    "equal-unlit-temporal": ("U", False, pair_rows("unlit", ["hdr"], TEMPORAL)),
    "equal-restir-apple9": ("R", False, pair_rows("restir", ["hdr"] + GUIDES, APPLE9)),
    "equal-unlit-apple9": ("U", False, [row("A-hdr", eq_scene("unlit", "A"), "hdr")] + pair_rows("unlit", ["hdr"], APPLE9, "-apple9")),
    "footprint": ("R", False, footprint_rows(FP) + [row("AW-guide-albedo", AW, "guide-albedo", snap=True)]),
    "footprint-half": ("R", False, footprint_rows("decal-footprint-half")),
    "footprint-mirrored": ("R", False, footprint_rows("decal-footprint-mirrored")),
    "footprint-apple9": ("R", False, footprint_rows(FP) + [
        row("FP-guide-albedo-apple9", FP, "guide-albedo", APPLE9, snap=True), row("FP-guide-material-apple9", FP, "guide-material", APPLE9)]),
    "outside-restir": ("R", False, outside_rows(FP, AW, GUIDES, "guide-albedo")),
    "outside-restir-resolve": ("R", False, outside_rows(FP, AW, ["resolve-normal", "reactive"], "resolve-normal")),
    "outside-clustered": ("C", False, outside_rows(FP, AW, GUIDES, "guide-albedo")),
    "outside-clustered-resolve": ("C", False, outside_rows(FP, AW, ["resolve-normal", "reactive"], "resolve-normal")),
    "outside-ddgi": ("D", False, outside_rows(FP, AW, GUIDES, "guide-albedo")),
    "outside-ddgi-resolve": ("D", False, outside_rows(FP, AW, ["resolve-normal", "reactive"], "resolve-normal")),
    "outside-rtrefl": ("X", False, outside_rows(FP, AW, GUIDES, "guide-albedo")),
    "outside-rtrefl-resolve": ("X", False, outside_rows(FP, AW, ["resolve-normal", "reactive"], "resolve-normal")),
    "outside-unlit": ("U", False, outside_rows(FPU, AWU, ["hdr", "reactive"], "hdr")),
    "tile-inactive": ("U", True, inactive_rows("--tile-resolve")),
    "adaptive-inactive": ("U", True, inactive_rows("--adaptive-shading")),
    "appear": ("R", False, [row("AP-guide-albedo-f59", "decal-appear", "guide-albedo", frame=59),
                            row("AP-guide-albedo-f60", "decal-appear", "guide-albedo", frame=60),
                            row("AP-guide-albedo-f59-off", "decal-appear", "guide-albedo", OFF, 59),
                            row("FP-guide-albedo-f60", FP, "guide-albedo", frame=60)]),
    "overflow-undecorated": ("R", False, [row("FP-guide-albedo", FP, "guide-albedo", OVERFLOW_ARGS + " --debug-decals-corrupt no-overflow"),
                                          row("AW-guide-albedo", AW, "guide-albedo", OVERFLOW_ARGS + " --debug-decals-corrupt no-overflow")]),
    "async": ("R", False, [row("FP-guide-albedo", FP, "guide-albedo"), row("FP-guide-albedo-async", FP, "guide-albedo", "--debug-async-compute")]),
    "transients": ("R", False, [row("FP-guide-albedo", FP, "guide-albedo"),
                                row("FP-guide-albedo-transients", FP, "guide-albedo", "--debug-graph-transients")]),
    "reactive-temporal": ("U", False, [row("FP-reactive", FPU, "reactive", TEMPORAL), row("AW-reactive", AWU, "reactive", TEMPORAL)]),
}

# --- ticket 38b2 (brief 38b4): the exact-module, binning, lobe-guide and exact-all rigs, typed from the brief -------------------------
# scenes: src/testbench/decal_validation.cpp:49-52 (A = decal-features-<kind>, B = the -ref twin; one decal row)
FEATURES = ("decal-features-restir", "decal-features-unlit")
BIN, EXACT_ALL, LOBE = "--material-binning on", "--debug-material-module exact-all", "--debug-lobe-guide 64"
ASYNC_FLAG, TRANSIENTS_FLAG = "--debug-async-compute", "--debug-graph-transients"


def fs_scene(kind, side):
    return f"decal-features-{kind}" + ("-ref" if side == "B" else "")


def feature_rows(kind, signals, extras="", tag=""):
    rows = []
    for signal in signals:
        rows.append(row(f"A-{signal}{tag}", fs_scene(kind, "A"), signal, extras))
        rows.append(row(f"B-{signal}{tag}", fs_scene(kind, "B"), signal, extras))
    return rows


def binning_rows(scene, signals):
    rows = []
    for signal in signals:
        rows.append(row(f"BN-{signal}", scene, signal, BIN))
        rows.append(row(f"GN-{signal}", scene, signal))
    return rows


def exact_all_rows(signals):
    rows = []
    for signal in signals:
        rows.append(row(f"EA-{signal}", FP, signal, EXACT_ALL))
        rows.append(row(f"GN-{signal}", FP, signal))
    return rows


RIG_TABLE.update({
    "equal-features-restir": ("R", False, feature_rows("restir", ["hdr"] + GUIDES)),
    "equal-features-unlit": ("U", False, feature_rows("unlit", ["hdr"])),
    "equal-features-restir-apple9": ("R", False, feature_rows("restir", ["hdr"] + GUIDES, APPLE9)),
    "features-guides-apple9-native": ("R", False, [row(f"A-{g}", fs_scene("restir", "A"), g) for g in GUIDES] +
                                      [row(f"A-{g}-apple9", fs_scene("restir", "A"), g, APPLE9) for g in GUIDES]),
    "equal-features-unlit-temporal": ("U", False, feature_rows("unlit", ["hdr"], TEMPORAL)),
    "features-lobe-guide": ("R", False, [row("LG-A-hdr", fs_scene("restir", "A"), "hdr", LOBE), row("LG-B-hdr", fs_scene("restir", "B"), "hdr", LOBE)]),
    "binning-unlit": ("U", False, binning_rows(FPU, ["hdr"])),
    "binning-restir": ("R", False, binning_rows(FP, ["hdr"] + GUIDES)),
    "features-binned": ("R", False, binning_rows(FEATURES[0], ["hdr", "guide-albedo"])),
    "features-binned-guides": ("R", False, binning_rows(FEATURES[0], ["guide-normal", "guide-material", "guide-emission"])),
    "exact-all-guides": ("R", False, exact_all_rows(["guide-albedo", "guide-normal"])),
    "exact-all-guides-material": ("R", False, exact_all_rows(["guide-material", "guide-emission"])),
    "features-async": ("R", False, [row("A-guide-albedo", fs_scene("restir", "A"), "guide-albedo"),
                                    row("A-guide-albedo-async", fs_scene("restir", "A"), "guide-albedo", ASYNC_FLAG)]),
    "features-transients": ("R", False, [row("A-guide-albedo", fs_scene("restir", "A"), "guide-albedo"),
                                         row("A-guide-albedo-transients", fs_scene("restir", "A"), "guide-albedo", TRANSIENTS_FLAG)]),
})
SMALL_RIGS = [r for r in RIG_TABLE if not r.startswith(("footprint", "outside"))]
FOOTPRINT_RIGS = [r for r in RIG_TABLE if r.startswith("footprint")]
OUTSIDE_RIGS = [r for r in RIG_TABLE if r.startswith("outside")]

# (rig, control) -> runs
CONTROL_TABLE = {}
for _kind, _mode in (("unlit", "U"), ("clustered", "C"), ("restir", "R")):
    CONTROL_TABLE[(f"equal-{_kind}", "decals-off")] = [row("A-hdr-off", eq_scene(_kind, "A"), "hdr", OFF), row("B-hdr", eq_scene(_kind, "B"), "hdr")]
for _kind, _mode in (("clustered", "C"), ("restir", "R"), ("ddgi", "D"), ("rtrefl", "X")):
    CONTROL_TABLE[(f"equal-{_kind}", "after-guides")] = [row("A-guide-albedo-corrupt", eq_scene(_kind, "A"), "guide-albedo", CORRUPT),
                                                          row("B-guide-albedo", eq_scene(_kind, "B"), "guide-albedo")]
CONTROL_TABLE[("footprint", "box-scaled")] = [row("FP-guide-albedo", FP, "guide-albedo", snap=True)]
CONTROL_TABLE[("outside-restir", "identity")] = [row("FP-guide-albedo", FP, "guide-albedo"), row("AW-guide-albedo", AW, "guide-albedo")]
# ticket 38b2 (brief 38b4): the 38b1 control shapes on the feature scenes, and binning-no-marker (FPU / FP, the binned run without the marker)
CONTROL_TABLE[("equal-features-restir", "decals-off")] = [row("A-hdr-off", fs_scene("restir", "A"), "hdr", OFF),
                                                          row("B-hdr", fs_scene("restir", "B"), "hdr")]
CONTROL_TABLE[("equal-features-restir", "after-guides")] = [row("A-guide-albedo-corrupt", fs_scene("restir", "A"), "guide-albedo", CORRUPT),
                                                            row("B-guide-albedo", fs_scene("restir", "B"), "guide-albedo")]
CONTROL_TABLE[("equal-features-unlit", "decals-off")] = [row("A-hdr-off", fs_scene("unlit", "A"), "hdr", OFF),
                                                         row("B-hdr", fs_scene("unlit", "B"), "hdr")]
CONTROL_TABLE[("binning-unlit", "binning-no-marker")] = [row("BN-hdr-nomarker", FPU, "hdr", BIN), row("GN-hdr", FPU, "hdr")]
CONTROL_TABLE[("binning-restir", "binning-no-marker")] = [row("BN-hdr-nomarker", FP, "hdr", BIN), row("GN-hdr", FP, "hdr")]
CONTROL_MODE = {"decals-off": None, "after-guides": None, "box-scaled": "R", "identity": "R"}

# key -> (gate, threshold, rig, controls, gated): the table of item 3, typed
KEY_TABLE = {
    "dec-equal-unlit": ("DEC-1", "dec1", "equal-unlit", ["decals-off"], True),
    "dec-equal-clustered": ("DEC-1", "dec1", "equal-clustered", ["decals-off", "after-guides"], True),
    "dec-equal-restir": ("DEC-1", "dec1", "equal-restir", ["decals-off", "after-guides"], True),
    "dec-equal-ddgi": ("DEC-1", "dec1", "equal-ddgi", ["after-guides"], True),
    "dec-equal-rtrefl": ("DEC-1", "dec1", "equal-rtrefl", ["after-guides"], True),
    "dec-equal-restir-atmosphere": ("DEC-1", "dec1", "equal-restir-atmosphere", [], True),
    "dec-equal-unlit-temporal": ("DEC-1", "dec1", "equal-unlit-temporal", [], True),
    "dec-equal-restir@apple9": ("DEC-1", "dec1", "equal-restir-apple9", [], True),
    "dec-equal-unlit@apple9": ("DEC-1", "dec1", "equal-unlit-apple9", [], True),
    "dec-equal-ddgi@hdr": ("DEC-1", "dec1", "equal-ddgi-hdr", [], False),
    "dec-equal-rtrefl@hdr": ("DEC-1", "dec1", "equal-rtrefl-hdr", [], False),
    "dec-footprint": ("DEC-2", "dec2", "footprint", ["box-scaled"], True),
    "decal-footprint-half": ("DEC-2", "dec2", "footprint-half", [], True),
    "decal-footprint-mirrored": ("DEC-2", "dec2", "footprint-mirrored", [], True),
    "dec-footprint@apple9": ("DEC-2", "dec2", "footprint-apple9", [], True),
    "dec-outside": ("DEC-3", "dec3", "outside-restir", ["identity"], True),
    "dec-outside@restir-resolve": ("DEC-3", "dec3", "outside-restir-resolve", [], True),
    "dec-outside@clustered": ("DEC-3", "dec3", "outside-clustered", [], True),
    "dec-outside@clustered-resolve": ("DEC-3", "dec3", "outside-clustered-resolve", [], True),
    "dec-outside@ddgi": ("DEC-3", "dec3", "outside-ddgi", [], True),
    "dec-outside@ddgi-resolve": ("DEC-3", "dec3", "outside-ddgi-resolve", [], True),
    "dec-outside@rtrefl": ("DEC-3", "dec3", "outside-rtrefl", [], True),
    "dec-outside@rtrefl-resolve": ("DEC-3", "dec3", "outside-rtrefl-resolve", [], True),
    "dec-outside@unlit": ("DEC-3", "dec3", "outside-unlit", [], True),
    "decal-tile-inactive": (None, None, "tile-inactive", [], True),
    "decal-adaptive-inactive": (None, None, "adaptive-inactive", [], True),
    "decal-appear": (None, None, "appear", [], True),
    "decal-footprint-overflow-undecorated": (None, None, "overflow-undecorated", [], True),
    "decal-footprint-async": (None, None, "async", [], True),
    "decal-footprint-transients": (None, None, "transients", [], True),
    "decal-footprint-reactive-temporal": (None, None, "reactive-temporal", [], True),
}

# key -> (gate, threshold, rig, controls, gated) of the module 38b2 (brief 38b4, item 1), typed
KEY_TABLE_38B2 = {
    "dec-equal-features": ("DEC-1", "dec1", "equal-features-restir", ["decals-off", "after-guides"], True),
    "dec-equal-features@unlit": ("DEC-1", "dec1", "equal-features-unlit", ["decals-off"], True),
    "dec-equal-features@apple9": ("DEC-1", "dec1", "equal-features-restir-apple9", [], True),
    "decal-features-unlit-temporal": ("DEC-1", "dec1", "equal-features-unlit-temporal", [], True),
    "decal-features-guides@apple9": (None, None, "features-guides-apple9-native", [], True),
    "decal-features-lobe-guide": (None, None, "features-lobe-guide", [], True),
    "decal-binning-unlit": (None, None, "binning-unlit", ["binning-no-marker"], True),
    "decal-binning-restir": (None, None, "binning-restir", ["binning-no-marker"], True),
    "decal-features-binned": (None, None, "features-binned", [], True),
    "decal-features-binned@guides": (None, None, "features-binned-guides", [], True),
    "decal-exact-all-guides": (None, None, "exact-all-guides", [], True),
    "decal-exact-all-guides@material": (None, None, "exact-all-guides-material", [], True),
    "decal-features-async": (None, None, "features-async", [], True),
    "decal-features-transients": (None, None, "features-transients", [], True),
}

PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
OVERFLOW_SUMMARY = "MESHLETS checks 128 | failures 128 | FAIL\n"
TILE_UNIT = {"name": "Decal tile mask", "queue": "graphics", "fused": False, "passes": ["Decal tile mask"], "shaders": []}
OTHER_UNIT = {"name": "Forward", "queue": "graphics", "fused": True, "passes": ["Opaque", "Sky"], "shaders": []}

# The engine's own forms (ticket 38b2, brief 38b4 "Engine forms"); the fake renderer prints exactly these.
# lobe_guide_reference.cpp:257-265 (formatLobeGuideCheck: header, then "\n  <detail>" per first mismatch), printed by direct_lighting_passes.cpp:393;
# 16 x 8 = 128 pixels (the small-image harness)
LOBE_PASS = "LOBE-GUIDE check frame {frame} | pixels 128 extended 24 base 104 unverified 0 | PASS"
LOBE_FAIL = ("LOBE-GUIDE check frame {frame} | pixels 128 extended 24 base 104 unverified 0 | FAIL (3 mismatches)\n"
             "  pixel (1,2) material 2: word 3 got 0x00000001 want 0x00000002 | ior got 1.5 want 1.5")
# direct_lighting_passes.cpp:370, :374, :378
LOBE_NO_GUIDE = "LOBE-GUIDE check frame {frame} | scene has no material features: guide not allocated | PASS"
LOBE_NO_SNAPSHOT = "LOBE-GUIDE check frame {frame} | FAIL (snapshot pass did not run)"
LOBE_SKIP = "LOBE-GUIDE check frame {frame} | skipped: producers not specialised yet (base fallback) | SKIP"
# decal_passes.cpp:99 through LOG_WARN (log.h:19-22: "[LEVEL] [%Y-%m-%d %H:%M:%S] <file>:<line>: <message>"); only the substring is matched
NOT_APPLIED = ("[WARN] [2026-11-25 12:00:00] src/platform/metal/decal_passes.cpp:99: Decals not applied: the scene has material features "
               "(exact-module resolve) (ticket 38b2); the frames count in decals.deferred_frames_total")

FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
{ printf '%s\\n' "$@"; printf '===\\n'; } >> "$here/calls.txt"
printf '%s %s\\n' "${PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER-unset}" "${PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE-unset}" >> "$here/envs.txt"
previous=""
pfm=""
report=""
snap=""
for argument in "$@"; do
    case "$previous" in
        --capture-linear) pfm="$argument" ;;
        --report) report="$argument" ;;
        --export-reference) snap="$argument" ;;
    esac
    previous="$argument"
done
run="$(basename "$pfm" .pfm)"
canned="$here/canned/$run"
[ -f "$canned/capture.pfm" ] && cp "$canned/capture.pfm" "$pfm"
[ -f "$canned/report.json" ] && cp "$canned/report.json" "$report"
if [ -n "$snap" ] && [ -d "$canned/snapshot" ]; then cp -R "$canned/snapshot" "$snap"; fi
cat "$canned/log.txt"
exit "$(cat "$canned/exit.txt")"
"""


def pfm_bytes(image):
    image = np.asarray(image, dtype=np.float32)
    header = f"PF\n{image.shape[1]} {image.shape[0]}\n-1.0\n".encode()
    return header + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes()


def merge(target, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value
    return target


def next_float(image, y, x, channel, steps=1):
    """`image` with one value moved by `steps` representable floats."""
    out = np.array(image, dtype=np.float32)
    out[y, x, channel] = np.float32(np.nextafter(out[y, x, channel], np.float32(np.inf) if steps > 0 else np.float32(-np.inf)))
    return out


class Harness:
    """Fake renderer, canned outputs, in-process `main`.  Subclasses give the image size and the default image of a run."""
    WIDTH, HEIGHT = 16, 8
    shared = None

    @classmethod
    def setUpClass(cls):
        cls.shared = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-check-shared-"))
        cls.files = {}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.shared, ignore_errors=True)

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-check-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.ps = self.tmp / "ps.txt"
        self.ps.write_text("")
        for patch in (mock.patch.dict(os.environ, {"F16_GPU_LOCK_PS_FILE": str(self.ps)}),
                      mock.patch.object(backend, "BASE", ORIGINAL_BASE.replace("1280x720", f"{self.WIDTH}x{self.HEIGHT}"))):
            patch.start()
            self.addCleanup(patch.stop)
        self.outdir = self.tmp / "out"
        self.rows, self.rig = {}, None

    # --- canned renderer outputs --------------------------------------------------------------------------------------------

    def image_for(self, rig, run):
        raise NotImplementedError

    def image_path(self, image):
        image = np.ascontiguousarray(image, dtype=np.float32)
        key = hashlib.sha1(image.tobytes()).hexdigest() + f"-{image.shape[0]}x{image.shape[1]}"
        path = self.shared / f"{key}.pfm"
        if key not in self.files:
            path.write_bytes(pfm_bytes(image))
            self.files[key] = path
        return path

    def snapshot_for(self, run):
        raise NotImplementedError

    def report_for(self, rig, run):
        name, scene, signal, frame, extras, snap = run
        tokens = extras.split()
        tile, adaptive, off = "--tile-resolve" in tokens, "--adaptive-shading" in tokens, "--decals" in tokens
        inactive = tile or adaptive or off
        reason = "tile resolve" if tile else "adaptive shading" if adaptive else "off" if off else ""
        overflow = rig == "overflow-undecorated"
        passes = [OTHER_UNIT] + ([TILE_UNIT] if rig in ("tile-inactive", "adaptive-inactive") and name == "T-hdr" else [])
        # the engine's `rendering` object: bench_report.cpp:376-397, counters visibility_renderer.cpp:632-654 (a binned run counts binned frames,
        # a feature scene's bins count both; the generic dispatch only generic)
        binned, features = "--material-binning" in tokens, scene.startswith("decal-features-")
        rendering = {"material_binning_requested": binned, "binned_frames_total": 128 if binned else 0,
                     "generic_frames_total": 0 if binned else 128,
                     "feature_binned_frames_total": 128 if binned and features else 0}
        return {"gpu_allocations": 0, "hardware": {"effective_capabilities": "apple9" if "apple9" in tokens else "apple10"},
                "meshlets": {"overflow_frames": 128 if overflow else 0}, "passes": passes, "rendering": rendering,
                "decals": {"present": True, "requested": not off, "effective": not inactive, "inactive_reason": reason,
                           "count_last": 0 if inactive else (
                               1 if scene.startswith(("decal-equals-material", "decal-features-")) else 3),
                           "deferred_frames_total": 0, "unapplied_overflow_frames_total": 128 if overflow else 0}}

    def canned(self, name, image=None, log=None, exit_code=None, report=None, report_update=None, pfm=None, snapshot=None):
        run = self.rows[name]
        overflow = self.rig == "overflow-undecorated"
        folder = self.tmp / "canned" / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        if pfm is not None:
            (folder / "capture.pfm").write_bytes(pfm)
        else:
            os.symlink(self.image_path(self.image_for(self.rig, run) if image is None else image), folder / "capture.pfm")
        (folder / "log.txt").write_text(log if log is not None else self.log_for(self.rig, run))
        (folder / "exit.txt").write_text(str(exit_code if exit_code is not None else (1 if overflow else 0)))
        document = report if report is not None else merge(self.report_for(self.rig, run), report_update or {})
        (folder / "report.json").write_text(json.dumps(document))
        if run[5] and snapshot != "none":
            shutil.copytree(snapshot or self.snapshot_for(run), folder / "snapshot")

    def prepare(self, rig, control=None):
        self.rig = rig
        runs = CONTROL_TABLE[(rig, control)] if control else RIG_TABLE[rig][2]
        self.rows = {r[0]: r for r in runs}
        for name in self.rows:
            self.canned(name)
        shutil.rmtree(self.outdir, ignore_errors=True)
        (self.tmp / "calls.txt").unlink(missing_ok=True)
        (self.tmp / "envs.txt").unlink(missing_ok=True)

    def log_for(self, rig, run):
        """The default log of a run: the overflow summary of its rig, the two lobe-guide checks (frames 63 and 127: `(presentedFrames_ + 1) % 64`
        over 128 frames, engine.cpp:1779) when `--debug-lobe-guide` is among its extras, the PIPELINES line and the EXIT line."""
        overflow = rig == "overflow-undecorated"
        lobe = "".join(LOBE_PASS.format(frame=frame) + "\n" for frame in (63, 127)) if "--debug-lobe-guide" in run[4].split() else ""
        return (OVERFLOW_SUMMARY if overflow else "") + lobe + PIPELINES + f"EXIT {1 if overflow else 0}\n"

    def envs(self):
        """The (control variable, guide-capture variable) pair each renderer call saw, one tuple per call."""
        path = self.tmp / "envs.txt"
        text = path.read_text() if path.exists() else ""
        return [tuple(line.split(" ")) for line in text.splitlines()]

    # --- running ------------------------------------------------------------------------------------------------------------------

    def run_main(self, rig, control=None, patched_run=None, binary=None):
        argv = [str(binary or self.renderer), str(self.outdir), rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if patched_run is None:
                code = backend.main(argv)
            else:
                with mock.patch.object(backend.subprocess, "run", patched_run):
                    code = backend.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.stdout + self.stderr)
        self.assertEqual(self.summary()["exit"], expected)

    def calls(self):
        text = (self.tmp / "calls.txt").read_text() if (self.tmp / "calls.txt").exists() else ""
        return [block.splitlines() for block in text.split("===\n") if block]

    def literal(self, rig, run, mode=None, timing=None):
        """The command of a run (without the binary: the shell's "$@" does not hold argv[0]), typed from the brief."""
        name, scene, signal, frame, extras, snap = run
        base_mode, base_timing, _ = RIG_TABLE[rig]
        base = BASE.format(scene=scene).replace("1280x720", f"{self.WIDTH}x{self.HEIGHT}")
        if base_timing if timing is None else timing:
            base = base.replace(" --no-gpu-timing", "")
        out = self.outdir
        command = base.split() + MODES[mode or base_mode].split() + extras.split() + [
            "--capture-linear", f"{out}/{name}.pfm", "--capture-linear-frame", str(frame), "--capture-linear-signal", signal]
        if snap:
            command += ["--export-reference", f"{out}/{name}-snap", "--export-reference-frame", str(frame)]
        return command + ["--report", f"{out}/{name}.json"]


class SmallImageHarness(Harness):
    def image_for(self, rig, run):
        rng = np.random.default_rng(zlib.crc32(run[2].encode()))
        image = rng.random((self.HEIGHT, self.WIDTH, 3), dtype=np.float32)
        image[0, 0, :] = 0.25  # a value whose 8-bit step is far from a rounding boundary
        return image

    def snapshot_for(self, run):
        raise AssertionError("the small-image cases export no snapshot")


class PureFunctionCases(unittest.TestCase):
    def test_the_unpatched_tables_are_the_briefs(self):
        self.assertEqual(backend.BASE, BASE)
        self.assertEqual(backend.MODES, MODES)
        self.assertEqual(set(backend.RIGS), set(RIG_TABLE))
        for name, (mode, timing, runs) in RIG_TABLE.items():
            with self.subTest(rig=name):
                spec = backend.RIGS[name]
                self.assertEqual((spec["mode"], bool(spec.get("timing", False))), (mode, timing))
                self.assertEqual([(r.name, r.scene, r.signal, r.frame, " ".join(r.extras), r.snap) for r in spec["runs"]], runs)
                self.assertEqual(list(spec["controls"]), [c for (rig, c) in CONTROL_TABLE if rig == name])

    def test_the_unpatched_commands_are_the_literals(self):
        binary, out = pathlib.Path("/fake/phosphor-binary"), pathlib.Path("/fake/out")
        for name, (mode, timing, runs) in RIG_TABLE.items():
            for run in runs:
                with self.subTest(rig=name, run=run[0]):
                    base = BASE.format(scene=run[1]).replace(" --no-gpu-timing", "") if timing else BASE.format(scene=run[1])
                    command = [str(binary)] + base.split() + MODES[mode].split() + run[4].split() + [
                        "--capture-linear", f"{out}/{run[0]}.pfm", "--capture-linear-frame", str(run[3]), "--capture-linear-signal", run[2]]
                    if run[5]:
                        command += ["--export-reference", f"{out}/{run[0]}-snap", "--export-reference-frame", str(run[3])]
                    command += ["--report", f"{out}/{run[0]}.json"]
                    spec = backend.RIGS[name]
                    got = backend.build_command(binary, out, backend.Run(*(run[:4] + (tuple(run[4].split()), run[5]))), spec["mode"],
                                                bool(spec.get("timing", False)))
                    self.assertEqual(got, command)

    def test_the_control_runs_are_the_literals(self):
        for (rig, control), runs in CONTROL_TABLE.items():
            with self.subTest(rig=rig, control=control):
                got = backend.control_runs(rig, control)
                self.assertEqual([(r.name, r.scene, r.signal, r.frame, " ".join(r.extras), r.snap) for r in got], runs)

    def test_srgb8_literals(self):
        image = np.array([[[0.0, 1.0, 0.5], [-1.0, 2.0, 0.0031308]]], dtype=np.float32)
        np.testing.assert_array_equal(backend.srgb8(image), [[[0, 255, 188], [0, 255, 10]]])

    def test_signal_8bit_literals(self):
        normal = np.array([[[-1.0, 0.0, 1.0], [-0.5, -0.25, 2.0]]], dtype=np.float32)
        # guide-normal: 0.5 n + 0.5, clip, floor(255 x + 0.5), no sRGB curve
        np.testing.assert_array_equal(backend.signal_8bit("guide-normal", normal), [[[0, 128, 255], [64, 96, 255]]])
        colour = np.array([[[0.0, 1.0, 0.5], [-1.0, 2.0, 0.0031308]]], dtype=np.float32)
        for signal in ("hdr", "direct", "guide-albedo", "guide-material", "guide-emission", "reactive", "resolve-normal"):
            np.testing.assert_array_equal(backend.signal_8bit(signal, colour), backend.srgb8(colour))

    def test_ulp_distance(self):
        one = np.array([[[1.0, 1.0, 1.0]]], dtype=np.float32)
        two = np.array([[[np.nextafter(np.float32(1.0), np.float32(2.0)), 1.0, np.nextafter(np.float32(1.0), np.float32(0.0))]]], dtype=np.float32)
        np.testing.assert_array_equal(backend.ulp_distance(one, two), [[[1, 0, 1]]])
        zeros = np.array([[[0.0, -0.0, 0.0]]], dtype=np.float32)
        tiny = np.array([[[1.4e-45, 1.4e-45, -1.4e-45]]], dtype=np.float32)  # the smallest subnormal
        np.testing.assert_array_equal(backend.ulp_distance(zeros, tiny), [[[1, 1, 1]]])
        np.testing.assert_array_equal(backend.ulp_distance(tiny, -tiny), [[[2, 2, 2]]])
        np.testing.assert_array_equal(backend.ulp_distance(zeros, np.array([[[-0.0, 0.0, -0.0]]], dtype=np.float32)), [[[0, 0, 0]]])

    def test_compare_pair_counts_8_bit_and_bitwise_pixels(self):
        a = np.full((2, 3, 3), 0.25, dtype=np.float32)
        self.assertEqual(backend.compare_pair(a, a.copy()), {"px8": 0, "bitwise": 0, "max_ulp": 0})
        b = a.copy()
        b[0, 0, 0] += np.float32(2.0 ** -20)  # 32 ULP, far under the 8-bit step
        self.assertEqual(backend.compare_pair(a, b), {"px8": 0, "bitwise": 1, "max_ulp": 32})
        b[1, 2, 1] = 0.5
        result = backend.compare_pair(a, b)
        self.assertEqual((result["px8"], result["bitwise"]), (1, 2))
        self.assertGreater(result["max_ulp"], 32)

    def test_the_pfm_reader(self):
        image = np.arange(2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3) / 20
        data = pfm_bytes(image)
        np.testing.assert_array_equal(backend.read_pfm(data, 3, 2), image)
        for bad in (data[:-4], data + b"\0", data.replace(b"-1.0", b"1.0"), data.replace(b"PF", b"Pf"), pfm_bytes(image[:1])):
            with self.assertRaises(ValueError):
                backend.read_pfm(bad, 3, 2)


class SmallRigCases(SmallImageHarness, unittest.TestCase):
    def test_every_small_rig_is_met_with_the_recorded_argv(self):
        for rig in SMALL_RIGS:
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.assert_verdict(self.run_main(rig), 0)
                self.assertEqual(self.calls(), [self.literal(rig, run) for run in RIG_TABLE[rig][2]])
                summary = self.summary()
                self.assertEqual((summary["rig"], summary["control"], summary["reason"]), (rig, None, ""))
                self.assertEqual([r["name"] for r in summary["runs"]], [r[0] for r in RIG_TABLE[rig][2]])
                for record in summary["runs"]:
                    self.assertEqual((record["problems"], record["returncode"]), ([], 1 if rig == "overflow-undecorated" else 0))
                self.assertIn("gate met", self.stdout)

    def test_every_control_runs_only_what_it_needs_with_the_recorded_argv(self):
        for (rig, control), runs in CONTROL_TABLE.items():
            if rig.startswith(("footprint", "outside")):
                continue
            with self.subTest(rig=rig, control=control):
                self.prepare(rig, control)
                self.run_main(rig, control)
                self.assertEqual(self.calls(), [self.literal(rig, run) for run in runs])
                self.assertEqual(self.summary()["control"], control)

    # --- pair-px --------------------------------------------------------------------------------------------------------------------

    def test_pair_px_one_differing_8_bit_pixel_fails(self):
        self.prepare("equal-unlit")
        image = self.image_for("equal-unlit", RIG_TABLE["equal-unlit"][2][0])
        other = image.copy()
        other[0, 0, 0] = 0.35
        self.canned("B-hdr", image=other)
        self.assert_verdict(self.run_main("equal-unlit"), 1)
        pair = self.summary()["pairs"]["hdr"]
        self.assertEqual((pair["px8"], pair["bitwise"]), (1, 1))

    def test_pair_px_a_bitwise_difference_under_the_8_bit_step_passes_and_is_published(self):
        self.prepare("equal-unlit")
        image = self.image_for("equal-unlit", RIG_TABLE["equal-unlit"][2][0])
        other = image.copy()
        other[0, 0, 0] += np.float32(2.0 ** -20)
        self.canned("B-hdr", image=other)
        self.assert_verdict(self.run_main("equal-unlit"), 0)
        self.assertEqual(self.summary()["pairs"]["hdr"], {"px8": 0, "bitwise": 1, "max_ulp": 32})

    def test_every_guide_signal_of_a_pair_is_judged(self):
        for signal in GUIDES + ["direct"]:
            with self.subTest(signal=signal):
                self.prepare("equal-ddgi")
                image = self.image_for("equal-ddgi", row("x", "x", signal))
                other = image.copy()
                other[3, 3, 1] = 0.9
                self.canned(f"B-{signal}", image=other)
                self.assert_verdict(self.run_main("equal-ddgi"), 1)
                self.assertEqual(self.summary()["pairs"][signal]["px8"], 1)

    def test_guide_normal_differences_in_a_negative_component_are_seen(self):
        self.prepare("equal-clustered")
        base = self.image_for("equal-clustered", RIG_TABLE["equal-clustered"][2][2])  # A-guide-normal
        first, second = base.copy(), base.copy()
        first[3, 3, 2], second[3, 3, 2] = -0.5, -0.25  # only a negative z differs: srgb8 would clip both to 0
        self.canned("A-guide-normal", image=first)
        self.canned("B-guide-normal", image=second)
        self.assert_verdict(self.run_main("equal-clustered"), 1)
        self.assertEqual(self.summary()["pairs"]["guide-normal"]["px8"], 1)
        self.canned("B-guide-normal", image=first)
        self.assert_verdict(self.run_main("equal-clustered"), 0)
        self.assertEqual(self.summary()["pairs"]["guide-normal"]["px8"], 0)

    def test_apple9_pair_and_the_native_run(self):
        self.prepare("equal-unlit-apple9")
        image = self.image_for("equal-unlit-apple9", RIG_TABLE["equal-unlit-apple9"][2][0])
        self.canned("A-hdr", image=next_float(image, 2, 2, 0))  # native differs from Apple9 by one bit: the pair is untouched
        self.assert_verdict(self.run_main("equal-unlit-apple9"), 1)
        self.assertEqual(self.summary()["pairs"]["hdr"]["px8"], 0)
        self.assertFalse(list(self.summary()["identical"].values())[0])
        self.prepare("equal-unlit-apple9")
        other = image.copy()
        other[0, 0, 0] = 0.35
        self.canned("B-hdr-apple9", image=other)
        self.assert_verdict(self.run_main("equal-unlit-apple9"), 1)

    def test_publish_rigs_are_met_whatever_the_difference(self):
        for rig in ("equal-ddgi-hdr", "equal-rtrefl-hdr"):
            with self.subTest(rig=rig):
                self.prepare(rig)
                image = self.image_for(rig, RIG_TABLE[rig][2][0])
                self.canned("B-hdr", image=1.0 - image)
                self.assert_verdict(self.run_main(rig), 0)
                self.assertGreater(self.summary()["pairs"]["hdr"]["px8"], 0)

    # --- inactive -------------------------------------------------------------------------------------------------------------------

    def test_inactive_rigs(self):
        for rig, reason in (("tile-inactive", "tile resolve"), ("adaptive-inactive", "adaptive shading")):
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.assert_verdict(self.run_main(rig), 0)
                # the mask pass listed in the first run's passes[] fails the gate
                self.prepare(rig)
                self.canned("T-hdr-inactive", report_update={"passes": [OTHER_UNIT, TILE_UNIT]})
                self.assert_verdict(self.run_main(rig), 1)
                # ... also inside a fused unit
                self.prepare(rig)
                fused = dict(OTHER_UNIT, passes=["Opaque", "Decal tile mask"])
                self.canned("T-hdr-inactive", report_update={"passes": [fused]})
                self.assert_verdict(self.run_main(rig), 1)
                # the positive twin without the pass: the name was never found, an invalid run
                self.prepare(rig)
                self.canned("T-hdr", report_update={"passes": [OTHER_UNIT]})
                self.assert_verdict(self.run_main(rig), 3)
                # the decals are effective in the first run
                self.prepare(rig)
                self.canned("T-hdr-inactive", report_update={"decals": {"effective": True}})
                self.assert_verdict(self.run_main(rig), 1)
                # another reason
                self.prepare(rig)
                self.canned("T-hdr-inactive", report_update={"decals": {"inactive_reason": "off" if reason != "off" else "x"}})
                self.assert_verdict(self.run_main(rig), 1)
                # HDR against the --decals off run differs by one 8-bit pixel
                self.prepare(rig)
                image = self.image_for(rig, RIG_TABLE[rig][2][0])
                other = image.copy()
                other[0, 0, 0] = 0.35
                self.canned("T-hdr-off", image=other)
                self.assert_verdict(self.run_main(rig), 1)

    def test_the_off_run_of_an_inactive_rig_carries_the_rigs_flag(self):
        for rig, flag in (("tile-inactive", "--tile-resolve"), ("adaptive-inactive", "--adaptive-shading")):
            with self.subTest(rig=rig):
                self.assertEqual(" ".join(self.literal(rig, RIG_TABLE[rig][2][1])).count(f"{flag} --decals off"), 1)
                got = {r.name: r.extras for r in backend.RIGS[rig]["runs"]}
                self.assertEqual(got["T-hdr-off"], (flag, "--decals", "off"))
                self.assertEqual(got["T-hdr-inactive"], (flag,))
                self.assertEqual(got["T-hdr"], ())

    def test_a_renderer_whose_image_depends_on_the_flag_is_judged_against_the_flagged_off_run(self):
        # flag -> image X, no flag -> image Y (adaptive shading reuses shading over 2 x 2 pixels, so the two differ)
        for rig, flag in (("tile-inactive", "--tile-resolve"), ("adaptive-inactive", "--adaptive-shading")):
            with self.subTest(rig=rig):
                self.prepare(rig)
                x = self.image_for(rig, RIG_TABLE[rig][2][0])
                y = x.copy()
                y[2, 2, :] = 0.9
                for run in backend.RIGS[rig]["runs"]:
                    self.canned(run.name, image=x if flag in run.extras else y)
                self.assert_verdict(self.run_main(rig), 0)
                self.assertEqual(self.summary()["pairs"]["hdr"]["px8"], 0)
                # the third, plain run is judged only as the positive twin: the pass must be listed in its passes[]; its image is not compared
                self.canned("T-hdr", image=y * 0.5)
                self.assert_verdict(self.run_main(rig), 0)

    # --- appear, overflow, same-ulp -------------------------------------------------------------------------------------------------

    def test_appear(self):
        self.prepare("appear")
        self.assert_verdict(self.run_main("appear"), 0)
        self.prepare("appear")
        image = self.image_for("appear", RIG_TABLE["appear"][2][0])
        self.canned("AP-guide-albedo-f59", image=next_float(image, 4, 4, 2))
        self.assert_verdict(self.run_main("appear"), 1)  # frame 59 against the --decals off twin, one bit
        self.prepare("appear")
        self.canned("FP-guide-albedo-f60", image=next_float(image, 4, 4, 2))
        self.assert_verdict(self.run_main("appear"), 1)  # frame 60 against decal-footprint, one bit

    def test_overflow(self):
        self.prepare("overflow-undecorated")
        self.assert_verdict(self.run_main("overflow-undecorated"), 0)
        self.prepare("overflow-undecorated")
        image = self.image_for("overflow-undecorated", RIG_TABLE["overflow-undecorated"][2][0])
        self.canned("AW-guide-albedo", image=next_float(image, 1, 1, 0))
        self.assert_verdict(self.run_main("overflow-undecorated"), 1)
        self.prepare("overflow-undecorated")
        self.canned("FP-guide-albedo", report_update={"decals": {"unapplied_overflow_frames_total": 100}})
        self.assert_verdict(self.run_main("overflow-undecorated"), 1)
        self.assertIn("unapplied", self.summary()["reason"])

    def test_same_ulp_rigs(self):
        for rig in ("async", "transients", "reactive-temporal"):
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.assert_verdict(self.run_main(rig), 0)
                self.prepare(rig)
                runs = RIG_TABLE[rig][2]
                image = self.image_for(rig, runs[0])
                self.canned(runs[1][0], image=next_float(image, 1, 2, 1))
                self.assert_verdict(self.run_main(rig), 1)

    # --- controls ---------------------------------------------------------------------------------------------------------------------

    def test_pair_controls_discriminating_and_not(self):
        for (rig, control), runs in CONTROL_TABLE.items():
            if control not in ("decals-off", "after-guides"):
                continue
            with self.subTest(rig=rig, control=control):
                self.prepare(rig, control)
                image = self.image_for(rig, runs[0])
                other = image.copy()
                other[1, 1, 1] = 0.9
                self.canned(runs[0][0], image=other)
                self.assert_verdict(self.run_main(rig, control), 1)
                self.prepare(rig, control)
                self.assert_verdict(self.run_main(rig, control), 0)
                self.assertIn("did not discriminate", self.summary()["reason"])

    # --- invalid runs -----------------------------------------------------------------------------------------------------------------

    def assert_invalid(self, rig="equal-unlit", **canned_arguments):
        self.prepare(rig)
        name = canned_arguments.pop("name", RIG_TABLE[rig][2][0][0])
        self.canned(name, **canned_arguments)
        self.assert_verdict(self.run_main(rig), 3)
        self.assertEqual(len(self.calls()), [r[0] for r in RIG_TABLE[rig][2]].index(name) + 1)  # the rig stops at the first invalid run
        self.assertEqual(len([line for line in self.stderr.splitlines() if line.strip()]), 1)

    def test_a_signal_is_invalid(self):
        self.assert_invalid(log=PIPELINES + "EXIT -6\n", exit_code=250)  # the shell reports a status, not -6: EXIT disagrees too
        real = subprocess.run

        def killed(*args, **kwargs):
            done = real(*args, **kwargs)
            return subprocess.CompletedProcess(done.args, -6)
        self.prepare("equal-unlit")
        self.assert_verdict(self.run_main("equal-unlit", patched_run=killed), 3)
        self.assertEqual(self.summary()["runs"][0]["returncode"], -6)

    def test_a_timeout_is_invalid(self):
        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 120)
        self.prepare("equal-unlit")
        self.assert_verdict(self.run_main("equal-unlit", patched_run=hung), 3)
        self.assertIsNone(self.summary()["runs"][0]["returncode"])

    def test_the_exit_line_must_agree(self):
        self.assert_invalid(log=PIPELINES + "EXIT 1\n")
        self.assert_invalid(log=PIPELINES)

    def test_a_non_zero_exit_is_invalid(self):
        self.assert_invalid(log=PIPELINES + "EXIT 1\n", exit_code=1)

    def test_no_report_is_invalid(self):
        self.prepare("equal-unlit")
        (self.tmp / "canned" / "A-hdr" / "report.json").unlink()
        self.assert_verdict(self.run_main("equal-unlit"), 3)

    def test_fallback_draws_are_invalid(self):
        self.assert_invalid(log="PIPELINES requests 120 | hits 118 | fallbacks 3 (draws 2) | compiled 2\nEXIT 0\n")
        self.assert_invalid(log="EXIT 0\n")

    def test_a_malformed_pfm_is_invalid(self):
        image = self.image_for("equal-unlit", RIG_TABLE["equal-unlit"][2][0])
        self.assert_invalid(pfm=pfm_bytes(image)[:-4])
        self.assert_invalid(pfm=pfm_bytes(image[:, :-1]))  # not the extent of the run
        self.assert_invalid(pfm=pfm_bytes(image).replace(b"-1.0", b"1.0"))

    def test_apple9_must_be_effective(self):
        self.assert_invalid("equal-unlit-apple9", name="A-hdr-apple9", report_update={"hardware": {"effective_capabilities": "apple10"}})

    def test_count_last_and_deferred_frames(self):
        self.assert_invalid(report_update={"decals": {"count_last": 3}})  # one row expected
        self.assert_invalid("async", report_update={"decals": {"count_last": 1}})  # three rows expected
        self.assert_invalid(report_update={"decals": {"deferred_frames_total": 1}})
        self.prepare("equal-unlit")
        without_decals = self.report_for("equal-unlit", self.rows["A-hdr"])
        del without_decals["decals"]
        self.canned("A-hdr", report=without_decals)
        self.assert_verdict(self.run_main("equal-unlit"), 3)  # no decals object at all
        self.assert_invalid("tile-inactive", name="T-hdr-inactive", report_update={"decals": {"count_last": 3}})  # tile: 0 rows applied

    def test_the_overflow_rig_with_exit_zero_is_invalid(self):
        self.assert_invalid("overflow-undecorated", log=PIPELINES + "EXIT 0\n", exit_code=0)
        self.assert_invalid("overflow-undecorated", report_update={"meshlets": {"overflow_frames": 5}})

    def test_a_busy_gpu_is_invalid_and_starts_nothing(self):
        self.prepare("equal-unlit")
        self.ps.write_text("999 1 phosphor\n")
        self.assert_verdict(self.run_main("equal-unlit"), 3)
        self.assertEqual(self.calls(), [])
        self.assertIn("another GPU process", self.summary()["reason"])

    def test_an_exhausted_budget_is_invalid_and_starts_nothing(self):
        self.prepare("equal-unlit")
        with mock.patch.object(backend, "BUDGET_SECONDS", 0):
            self.assert_verdict(self.run_main("equal-unlit"), 3)
        self.assertEqual(self.calls(), [])
        self.assertIn("budget", self.summary()["reason"])

    # --- the crash rule ---------------------------------------------------------------------------------------------------------------

    def stderr_lines(self):
        return [line for line in self.stderr.splitlines() if line.strip()]

    def test_a_crash_is_an_invalid_run_never_a_failed_gate(self):
        for error in (PermissionError("denied"), OSError("broken")):
            def broken(*args, **kwargs):
                raise error
            for rig, control in (("equal-unlit", None), ("equal-unlit", "decals-off")):
                with self.subTest(error=type(error).__name__, control=control):
                    self.prepare(rig, control)
                    self.assert_verdict(self.run_main(rig, control, patched_run=broken), 3)
                    self.assertIn(type(error).__name__, self.summary()["reason"])
                    self.assertEqual(len(self.stderr_lines()), 1, self.stderr)
                    self.assertNotIn("Traceback", self.stderr)

    def test_an_unwritable_summary_is_invalid(self):
        self.prepare("equal-unlit")
        (self.outdir / "summary.json").mkdir(parents=True)  # a directory where the file goes
        self.assertEqual(self.run_main("equal-unlit"), 3)
        self.assertEqual(len(self.stderr_lines()), 1, self.stderr)
        self.assertIn("summary.json", self.stderr)
        self.assertNotIn("Traceback", self.stderr)
        self.assertIn("invalid run", self.stdout)
        # a control run too
        self.prepare("equal-unlit", "decals-off")
        (self.outdir / "summary.json").mkdir(parents=True)
        self.assertEqual(self.run_main("equal-unlit", "decals-off"), 3)
        self.assertEqual(len(self.stderr_lines()), 1, self.stderr)

    def test_a_failing_run_and_an_unwritable_summary_give_one_line_with_both_reasons(self):
        def broken(*args, **kwargs):
            raise PermissionError("denied")
        self.prepare("equal-unlit")
        (self.outdir / "summary.json").mkdir(parents=True)
        self.assertEqual(self.run_main("equal-unlit", patched_run=broken), 3)
        lines = self.stderr_lines()
        self.assertEqual(len(lines), 1, self.stderr)
        self.assertIn("PermissionError", lines[0])
        self.assertIn("summary.json", lines[0])
        self.assertNotIn("Traceback", self.stderr)

    def test_a_malformed_report_or_a_bug_never_exits_1(self):
        self.prepare("equal-unlit")
        (self.tmp / "canned" / "A-hdr" / "report.json").write_text("{not json")
        self.assert_verdict(self.run_main("equal-unlit"), 3)
        self.prepare("equal-unlit")
        with mock.patch.object(backend, "compare_pair", side_effect=RuntimeError("bug")):
            self.assert_verdict(self.run_main("equal-unlit"), 3)
        self.assertEqual(len(self.stderr_lines()), 1)
        self.assertIn("RuntimeError", self.summary()["reason"])

    # --- usage ------------------------------------------------------------------------------------------------------------------------

    def test_usage_errors_exit_2_without_a_run(self):
        self.prepare("equal-unlit")
        self.assertEqual(self.run_main("nonsense"), 2)
        self.assertEqual(self.run_main("equal-unlit", control="nonsense"), 2)
        self.assertEqual(self.run_main("equal-ddgi", control="decals-off"), 2)  # defined for unlit, clustered and restir only
        self.assertEqual(self.run_main("equal-unlit", control="after-guides"), 2)
        self.assertEqual(self.run_main("outside-restir", control="box-scaled"), 2)
        self.assertEqual(self.run_main("footprint", control="identity"), 2)
        self.assertEqual(self.run_main("equal-unlit", binary=self.tmp / "missing"), 2)
        self.assertEqual(backend.main([]), 2)
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.outdir / "summary.json").exists())


class FootprintHarness(Harness):
    WIDTH, HEIGHT = 1280, 720

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.snapshot = refcases.write_snapshot(cls.shared / "snapshot")
        cls.reference = {name: f16_reference.decal_reference(cls.snapshot, name) for name in ("footprint", "footprint-half", "footprint-away")}
        plane = np.asarray(cls.reference["footprint"]["plane"]).astype(np.float32)
        cls.neutral = np.repeat((plane[..., None] + 1.0) * 0.25, 3, axis=2).astype(np.float32)
        band = np.asarray(cls.reference["footprint"]["band"]) != 0
        inside = np.asarray(cls.reference["footprint"]["inside"]) != 0
        cls.band = band
        cls.inside = inside
        cls.roi = ~band & ~inside

    def image_for(self, rig, run):
        name, scene, signal, frame, extras, snap = run
        reference = self.reference["footprint-away" if scene in (AW, AWU) else "footprint-half" if scene.endswith("half") else "footprint"]
        if signal == "guide-albedo":
            return np.asarray(reference["albedo"], dtype=np.float32)
        if signal == "guide-material" and rig.startswith("footprint"):
            return np.asarray(reference["material"], dtype=np.float32)
        return self.neutral

    def snapshot_for(self, run):
        return self.snapshot

    def centre(self):
        return refcases.pixel_of((0.3, 0.0, 0.4))


class FootprintRigCases(FootprintHarness, unittest.TestCase):
    def test_every_footprint_rig_is_met(self):
        for rig in FOOTPRINT_RIGS:
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.assert_verdict(self.run_main(rig), 0)
                self.assertEqual(self.calls(), [self.literal(rig, run) for run in RIG_TABLE[rig][2]])
                summary = self.summary()
                self.assertTrue(summary["footprint"]["sets"])
                for entry in summary["footprint"]["sets"]:
                    self.assertLessEqual(entry["guide-albedo"]["max_abs"], 2.0 ** -10)
                    self.assertLessEqual(entry["guide-material"]["max_abs"], 2.0 ** -10)
                    self.assertGreater(entry["roi_pixels"], 30000)
                self.assertTrue(summary["footprint"]["validation_b"]["ok"])
                self.assertTrue(summary["footprint"]["counts"])
        self.prepare("footprint")
        self.run_main("footprint")
        self.assertEqual(self.summary()["footprint"]["validation_a"]["mismatches"], 0)

    def test_one_roi_pixel_off_by_two_to_the_minus_nine_fails(self):
        row_, column = self.centre()
        for signal, channel in (("guide-albedo", 0), ("guide-material", 2)):
            with self.subTest(signal=signal):
                self.prepare("footprint")
                run = self.rows[f"FP-{signal}"]
                image = self.image_for("footprint", run).copy()
                image[row_, column, channel] += np.float32(2.0 ** -9)
                self.canned(run[0], image=image)
                self.assert_verdict(self.run_main("footprint"), 1)
                self.assertGreater(self.summary()["footprint"]["sets"][0][signal]["max_abs"], 2.0 ** -10)

    def test_an_error_under_the_threshold_passes(self):
        row_, column = self.centre()
        self.prepare("footprint")
        image = self.image_for("footprint", self.rows["FP-guide-albedo"]).copy()
        image[row_, column, 0] += np.float32(2.0 ** -11)
        self.canned("FP-guide-albedo", image=image)
        self.assert_verdict(self.run_main("footprint"), 0)

    def test_an_error_in_the_band_is_not_judged(self):
        j, i = [int(v) for v in np.argwhere(self.band & self.inside)[0]]
        self.prepare("footprint")
        image = self.image_for("footprint", self.rows["FP-guide-albedo"]).copy()
        image[j, i, :] += 0.25
        self.canned("FP-guide-albedo", image=image)
        self.assert_verdict(self.run_main("footprint"), 0)

    def test_validation_a_on_the_away_run(self):
        j, i = [int(v) for v in np.argwhere(self.roi & (np.asarray(self.reference["footprint"]["plane"]) >= 0))[0]]
        self.prepare("footprint")
        image = self.image_for("footprint", self.rows["AW-guide-albedo"]).copy()
        image[j, i, :] = 0.6  # a plane pixel that is not the grey 0.5
        self.canned("AW-guide-albedo", image=image)
        self.assert_verdict(self.run_main("footprint"), 1)
        self.assertEqual(self.summary()["footprint"]["validation_a"]["mismatches"], 1)
        self.prepare("footprint")
        image = self.image_for("footprint", self.rows["AW-guide-albedo"]).copy()
        image[0, 0, :] = 0.5  # a sky pixel that reads like the stage grey
        self.canned("AW-guide-albedo", image=image)
        self.assert_verdict(self.run_main("footprint"), 1)

    def test_apple9_pfms_must_be_byte_identical_to_the_native_ones(self):
        self.prepare("footprint-apple9")
        image = self.image_for("footprint-apple9", self.rows["FP-guide-material-apple9"]).copy()
        row_, column = self.centre()
        image[row_, column, 1] += np.float32(2.0 ** -20)  # far inside the footprint tolerance, but not the same bytes
        self.canned("FP-guide-material-apple9", image=image)
        self.assert_verdict(self.run_main("footprint-apple9"), 1)
        self.assertFalse(all(self.summary()["identical"].values()))

    def test_a_refused_or_missing_snapshot_is_an_invalid_run(self):
        self.prepare("footprint")
        self.canned("FP-guide-albedo", snapshot=refcases.write_snapshot(self.tmp / "jitter", jitter=(0.25, 0.0)))
        self.assert_verdict(self.run_main("footprint"), 3)
        self.assertEqual(len([line for line in self.stderr.splitlines() if line.strip()]), 1)
        self.prepare("footprint")
        self.canned("FP-guide-albedo", snapshot="none")
        self.assert_verdict(self.run_main("footprint"), 3)

    def test_box_scaled_control(self):
        self.prepare("footprint", "box-scaled")
        self.assert_verdict(self.run_main("footprint", "box-scaled"), 1)
        self.assertEqual(self.calls(), [self.literal("footprint", CONTROL_TABLE[("footprint", "box-scaled")][0])])
        self.assertGreaterEqual(self.summary()["footprint"]["sets"][0]["guide-albedo"]["max_abs"], 0.3)
        self.prepare("footprint", "box-scaled")  # an engine image that follows the scaled box: the control did not discriminate
        scaled = f16_reference.decal_reference(self.snapshot, "footprint", scale=1.05)
        self.canned("FP-guide-albedo", image=np.asarray(scaled["albedo"], dtype=np.float32))
        self.assert_verdict(self.run_main("footprint", "box-scaled"), 0)
        self.assertIn("did not discriminate", self.summary()["reason"])


class OutsideRigCases(FootprintHarness, unittest.TestCase):
    def test_outside_rigs_are_met(self):
        for rig in OUTSIDE_RIGS:
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.assert_verdict(self.run_main(rig), 0)
                self.assertEqual(self.calls(), [self.literal(rig, run) for run in RIG_TABLE[rig][2]])
                signals = self.summary()["outside"]["signals"]
                self.assertEqual(sorted(signals), sorted({r[2] for r in RIG_TABLE[rig][2]}))
                for entry in signals.values():
                    self.assertEqual((entry["worst_ulp"], entry["bitwise_px"]), (0, 0))
                self.assertEqual(self.summary()["outside"]["roi_pixels"], int(self.roi.sum()))

    def test_one_ulp_outside_the_band_fails_and_inside_the_band_passes(self):
        j, i = [int(v) for v in np.argwhere(self.roi)[0]]
        self.prepare("outside-restir")
        image = self.image_for("outside-restir", self.rows["FP-guide-normal"])
        self.canned("FP-guide-normal", image=next_float(image, j, i, 0))
        self.assert_verdict(self.run_main("outside-restir"), 1)
        self.assertEqual(self.summary()["outside"]["signals"]["guide-normal"]["worst_ulp"], 1)
        bj, bi = [int(v) for v in np.argwhere(self.band)[0]]
        self.prepare("outside-restir")
        self.canned("FP-guide-normal", image=next_float(image, bj, bi, 0))
        self.assert_verdict(self.run_main("outside-restir"), 0)
        # inside the footprint: judged by DEC-2, not here
        ij, ii = [int(v) for v in np.argwhere(self.inside & ~self.band)[0]]
        self.prepare("outside-restir")
        self.canned("FP-guide-normal", image=next_float(image, ij, ii, 0))
        self.assert_verdict(self.run_main("outside-restir"), 0)

    def test_the_resolve_and_unlit_rigs_judge_their_signals(self):
        j, i = [int(v) for v in np.argwhere(self.roi)[0]]
        for rig, name in (("outside-restir-resolve", "FP-reactive"), ("outside-unlit", "FP-hdr")):
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.canned(name, image=next_float(self.neutral, j, i, 2))
                self.assert_verdict(self.run_main(rig), 1)

    def test_a_refused_snapshot_is_an_invalid_run(self):
        self.prepare("outside-restir")
        self.canned("FP-guide-albedo", snapshot=refcases.write_snapshot(self.tmp / "projection", projection="orthographic"))
        self.assert_verdict(self.run_main("outside-restir"), 3)

    def test_identity_control(self):
        self.prepare("outside-restir", "identity")
        self.assert_verdict(self.run_main("outside-restir", "identity"), 1)  # the footprint differs from the parked decal over the whole image
        self.assertEqual(self.calls(), [self.literal("outside-restir", r) for r in CONTROL_TABLE[("outside-restir", "identity")]])
        self.assertGreater(self.summary()["outside"]["signals"]["guide-albedo"]["bitwise_px"], 0)
        self.prepare("outside-restir", "identity")
        self.canned("FP-guide-albedo", image=self.image_for("outside-restir", self.rows["AW-guide-albedo"]))
        self.assert_verdict(self.run_main("outside-restir", "identity"), 0)
        self.assertIn("did not discriminate", self.summary()["reason"])


class StaticCases(unittest.TestCase):
    def test_wrapper_text(self):
        path = HERE / "f16_decal_check.sh"
        text = path.read_text()
        self.assertTrue(text.startswith("#!/bin/zsh"))
        self.assertIn('exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/f16_decal_check.py" "$@"', text)
        self.assertFalse(os.access(path, os.X_OK), "committed without the executable bit")

    def test_registry_lists_the_31_keys_of_the_module_38b1(self):
        registry = f16_check.load_registry()
        ours = {name for name, spec in registry.keys.items() if spec["module"] == "38b1"}
        self.assertEqual(ours, set(KEY_TABLE))
        self.assertEqual(len(ours), 31)
        owned = {name for name, spec in registry.keys.items() if spec["owner"] == "38b1"}
        self.assertEqual(len(owned), 34)
        self.assertEqual(owned - ours, {"pending:DEC-1:38b1", "pending:DEC-2:38b1", "pending:DEC-3:38b1"})
        self.assertEqual(owned - ours, registry.retired & owned)
        for name, (gate, threshold, rig, controls, gated) in KEY_TABLE.items():
            with self.subTest(key=name):
                spec = registry.keys[name]
                self.assertIn(name, registry.activated)
                self.assertEqual((spec["gate"], spec["kind"], spec["owner"], spec["threshold"], spec["controls"], spec["scene"], spec["gated"]),
                                 (gate, "script", "38b1", threshold, controls, None, gated))
                self.assertEqual((spec["script"], spec["rig"]), ("tools/f16_decal_check.sh", rig))
                self.assertIn(rig, backend.RIGS)
                for control in spec["controls"]:
                    self.assertIn(rig, backend.CONTROLS[control])
                self.assertEqual(spec["controls"], list(backend.RIGS[rig]["controls"]))
                self.assertFalse([v for v in spec.values() if isinstance(v, (int, float)) and not isinstance(v, bool)])
                self.assertEqual(f16_check.key_state(registry, name), "active")
        for gate in ("DEC-1", "DEC-2", "DEC-3"):
            self.assertTrue([n for n, s in registry.keys.items() if s["gate"] == gate and n not in registry.retired])

    def test_every_backend_rig_has_a_key(self):
        registry = f16_check.load_registry()
        rigs = {spec["rig"] for name, spec in registry.keys.items() if spec["module"] in ("38b1", "38b2")}
        self.assertEqual(rigs, set(backend.RIGS))

    def test_the_key_module_holds_no_numpy_and_no_number(self):
        text = (HERE / "f16_keys" / "38b1.py").read_text()
        self.assertNotIn("import numpy", text)
        self.assertFalse([line for line in text.splitlines() if line.startswith(("import ", "from "))])
        lines = [line for line in text.splitlines() if line.startswith('    "')]
        self.assertEqual(len(lines), 31)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'))


NO_MARKER = "PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER"  # decal_sites.h:89
GUIDE_CAPTURE = "PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE"  # ticket 38a's switch, never to reach a run
BINNING_RIGS = ["binning-unlit", "binning-restir", "features-binned", "features-binned-guides"]


class ExactModuleAndBinningCases(SmallImageHarness, unittest.TestCase):
    """Ticket 38b2, runner side (brief 38b4): the environment rule, the binning, lobe-guide and warning judges, the identity rigs."""

    def run_one(self, rig, name, expected, control=None, **canned_arguments):
        """Prepare `rig`, replace the canned outputs of run `name`, run, and assert the verdict; returns the summary reason."""
        self.prepare(rig, control)
        self.canned(name, **canned_arguments)
        self.assert_verdict(self.run_main(rig, control), expected)
        return self.summary()["reason"]

    def bit_changed(self, rig, name):
        run = self.rows[name]
        return next_float(self.image_for(rig, run), 2, 3, 1)

    # --- the child environment (item 4) ---------------------------------------------------------------------------------------------

    def test_no_run_of_any_rig_carries_an_environment(self):
        for rig, spec in backend.RIGS.items():
            for run in spec["runs"]:
                with self.subTest(rig=rig, run=run.name):
                    self.assertEqual(run.env, ())

    def test_the_no_marker_control_sets_the_variable_on_its_first_run_only(self):
        for rig in ("binning-unlit", "binning-restir"):
            with self.subTest(rig=rig):
                runs = backend.control_runs(rig, "binning-no-marker")
                self.assertEqual([r.env for r in runs], [((NO_MARKER, "1"),), ()])

    def test_the_no_marker_variable_reaches_one_run_only(self):
        self.prepare("binning-unlit", "binning-no-marker")
        self.run_main("binning-unlit", "binning-no-marker")
        self.assertEqual(self.envs(), [("1", "unset"), ("unset", "unset")])
        self.assertEqual(self.summary()["runs"][0]["env"], {NO_MARKER: "1"})
        self.assertEqual(self.summary()["runs"][1]["env"], {})
        self.prepare("binning-unlit")
        self.run_main("binning-unlit")
        self.assertEqual(self.envs(), [("unset", "unset")] * 2)

    def test_a_variable_left_in_the_shell_never_reaches_a_run(self):
        with mock.patch.dict(os.environ, {NO_MARKER: "1", GUIDE_CAPTURE: "pre-pack"}):
            for rig in ("equal-features-restir", "equal-unlit"):
                with self.subTest(rig=rig):
                    self.prepare(rig)
                    self.assert_verdict(self.run_main(rig), 0)
                    self.assertEqual(self.envs(), [("unset", "unset")] * len(RIG_TABLE[rig][2]))
            self.prepare("binning-restir", "binning-no-marker")
            self.run_main("binning-restir", "binning-no-marker")
            self.assertEqual(self.envs(), [("1", "unset"), ("unset", "unset")])

    # --- the binning-no-marker control (item 3) -------------------------------------------------------------------------------------

    def test_the_no_marker_control_discriminating_and_not(self):
        for rig in ("binning-unlit", "binning-restir"):
            with self.subTest(rig=rig):
                self.prepare(rig, "binning-no-marker")
                image = self.image_for(rig, self.rows["BN-hdr-nomarker"])
                other = image.copy()
                other[1, 1, 1] = 0.9
                self.canned("BN-hdr-nomarker", image=other)
                self.assert_verdict(self.run_main(rig, "binning-no-marker"), 1)
                self.assertIn("the control fails the gate", self.summary()["reason"])
                self.assertEqual(self.summary()["pairs"]["hdr"]["px8"], 1)
                self.prepare(rig, "binning-no-marker")
                self.assert_verdict(self.run_main(rig, "binning-no-marker"), 0)
                self.assertIn("did not discriminate", self.summary()["reason"])
                self.run_one(rig, "BN-hdr-nomarker", 3, "binning-no-marker", report_update={"rendering": {"binned_frames_total": 0}})
                self.assertIn("BN-hdr-nomarker", self.summary()["reason"])

    def test_the_no_marker_control_is_a_usage_error_elsewhere(self):
        self.prepare("equal-unlit")
        for rig in ("equal-unlit", "features-binned", "features-binned-guides", "equal-features-restir"):
            with self.subTest(rig=rig):
                self.assertEqual(self.run_main(rig, "binning-no-marker"), 2)
        self.assertEqual(self.calls(), [])

    # --- the binning check (item 5) -------------------------------------------------------------------------------------------------

    def test_every_binning_rig_is_met_and_publishes_the_rendering_counters(self):
        for rig in BINNING_RIGS:
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.assert_verdict(self.run_main(rig), 0)
                checks = self.summary()["report_checks"]
                for name, run in self.rows.items():
                    self.assertEqual(checks[name]["rendering"]["material_binning_requested"], name.startswith("BN-"))
                    self.assertEqual(checks[name]["rendering"]["binned_frames_total"], 128 if name.startswith("BN-") else 0)

    def test_the_binning_check_rejects_every_wrong_counter(self):
        cases = (("binning-unlit", "BN-hdr", {"binned_frames_total": 0}),
                 ("binning-unlit", "BN-hdr", {"generic_frames_total": 1}),
                 ("binning-unlit", "GN-hdr", {"binned_frames_total": 128}),
                 ("binning-unlit", "GN-hdr", {"generic_frames_total": 0}),
                 ("binning-unlit", "BN-hdr", {"material_binning_requested": False}),
                 ("features-binned", "BN-hdr", {"feature_binned_frames_total": 127}),
                 ("binning-unlit", "BN-hdr", {"feature_binned_frames_total": 128}))
        for rig, name, update in cases:
            with self.subTest(rig=rig, run=name, update=update):
                reason = self.run_one(rig, name, 3, report_update={"rendering": update})
                self.assertIn(name, reason)

    def test_a_report_without_the_rendering_object_is_invalid(self):
        self.prepare("binning-unlit")
        report = self.report_for("binning-unlit", self.rows["BN-hdr"])
        del report["rendering"]
        self.canned("BN-hdr", report=report)
        self.assert_verdict(self.run_main("binning-unlit"), 3)
        self.assertIn("BN-hdr", self.summary()["reason"])
        self.run_one("binning-unlit", "BN-hdr", 3, report_update={"rendering": {"binned_frames_total": "128"}})

    def test_a_binned_pixel_difference_fails_the_binning_gate(self):
        self.prepare("binning-restir")
        image = self.image_for("binning-restir", self.rows["BN-guide-albedo"])
        other = image.copy()
        other[3, 3, 0] = 0.9
        self.canned("BN-guide-albedo", image=other)
        self.assert_verdict(self.run_main("binning-restir"), 1)
        self.assertEqual(self.summary()["pairs"]["guide-albedo"]["px8"], 1)

    # --- the lobe-guide judge (item 6) ----------------------------------------------------------------------------------------------

    def lobe_log(self, *lines, exit_code=0):
        return "".join(line + "\n" for line in lines) + PIPELINES + f"EXIT {exit_code}\n"

    def test_the_lobe_guide_rig_is_met_and_publishes_the_check_lines(self):
        self.prepare("features-lobe-guide")
        self.assert_verdict(self.run_main("features-lobe-guide"), 0)
        entries = self.summary()["lobe_guide"]
        self.assertEqual(sorted(entries), ["LG-A-hdr", "LG-B-hdr"])
        for name in entries:
            self.assertEqual([entry[0] for entry in entries[name]], [63, 127])
            self.assertEqual([entry[5] for entry in entries[name]], ["PASS", "PASS"])

    def test_a_lobe_guide_fail_line_fails_the_gate_when_the_engine_exits_1(self):
        log = self.lobe_log(LOBE_PASS.format(frame=63), LOBE_FAIL.format(frame=127), exit_code=1)
        reason = self.run_one("features-lobe-guide", "LG-B-hdr", 1, log=log, exit_code=1)
        self.assertIn("FAIL", reason)
        self.assertIn("LG-B-hdr", reason)

    def test_a_non_check_lobe_guide_log_is_invalid(self):
        pass63, pass127 = LOBE_PASS.format(frame=63), LOBE_PASS.format(frame=127)
        cases = {
            "one check only": self.lobe_log(pass63),
            "guide not allocated": self.lobe_log(LOBE_NO_GUIDE.format(frame=63), LOBE_NO_GUIDE.format(frame=127)),
            "skipped": self.lobe_log(LOBE_SKIP.format(frame=63), LOBE_SKIP.format(frame=127)),
            "no extended pixel": self.lobe_log(pass63.replace("extended 24", "extended 0"), pass127),
            "no pixel": self.lobe_log(pass63.replace("pixels 128", "pixels 0"), pass127),
            "three checks": self.lobe_log(pass63, pass127, pass127),
            "no check": self.lobe_log(),
        }
        for label, log in cases.items():
            with self.subTest(case=label):
                self.run_one("features-lobe-guide", "LG-A-hdr", 3, log=log)

    def test_exit_1_without_a_parsed_fail_is_invalid(self):
        pass63, pass127 = LOBE_PASS.format(frame=63), LOBE_PASS.format(frame=127)
        cases = {
            "snapshot pass did not run": self.lobe_log(LOBE_NO_SNAPSHOT.format(frame=63), LOBE_NO_SNAPSHOT.format(frame=127), exit_code=1),
            "two passes": self.lobe_log(pass63, pass127, exit_code=1),
        }
        for label, log in cases.items():
            with self.subTest(case=label):
                self.run_one("features-lobe-guide", "LG-B-hdr", 3, log=log, exit_code=1)

    def test_a_lobe_guide_log_on_another_rig_is_not_required(self):
        self.prepare("equal-features-unlit")
        self.assert_verdict(self.run_main("equal-features-unlit"), 0)
        self.assertEqual(self.summary()["lobe_guide"], {})

    # --- the warning and the report rows ------------------------------------------------------------------------------------------

    def test_a_decals_not_applied_warning_makes_any_run_invalid(self):
        for rig in ("equal-features-unlit", "equal-unlit"):
            with self.subTest(rig=rig):
                reason = self.run_one(rig, "A-hdr", 3, log=NOT_APPLIED + "\n" + PIPELINES + "EXIT 0\n")
                self.assertIn("Decals not applied", reason)

    def test_the_feature_scenes_hold_one_decal_row(self):
        self.run_one("equal-features-unlit", "A-hdr", 3, report_update={"decals": {"count_last": 3}})

    def test_deferred_frames_and_the_apple9_capability_are_checked_on_the_new_rigs(self):
        self.run_one("binning-unlit", "BN-hdr", 3, report_update={"decals": {"deferred_frames_total": 1}})
        self.run_one("features-guides-apple9-native", "A-guide-albedo-apple9", 3,
                     report_update={"hardware": {"effective_capabilities": "apple10"}})

    # --- the identity rigs ----------------------------------------------------------------------------------------------------------

    def test_a_one_bit_change_fails_every_identity_rig(self):
        for rig, name in (("exact-all-guides", "EA-guide-normal"), ("exact-all-guides-material", "EA-guide-emission"),
                          ("features-guides-apple9-native", "A-guide-material-apple9"), ("features-async", "A-guide-albedo-async"),
                          ("features-transients", "A-guide-albedo-transients")):
            with self.subTest(rig=rig, run=name):
                self.prepare(rig)
                self.canned(name, image=self.bit_changed(rig, name))
                self.assert_verdict(self.run_main(rig), 1)
                self.assertFalse(all(self.summary()["identical"].values()))

    def test_the_identity_rigs_without_a_difference_are_met(self):
        for rig in ("exact-all-guides", "exact-all-guides-material", "features-guides-apple9-native", "features-async", "features-transients"):
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.assert_verdict(self.run_main(rig), 0)
                self.assertTrue(self.summary()["identical"])
                self.assertTrue(all(self.summary()["identical"].values()))

    def test_the_recorded_commands_carry_the_new_options(self):
        expectations = (("binning-unlit", "BN-hdr", ["--material-binning", "on"]), ("exact-all-guides", "EA-guide-albedo", ["--debug-material-module", "exact-all"]),
                        ("features-lobe-guide", "LG-A-hdr", ["--debug-lobe-guide", "64"]),
                        ("features-guides-apple9-native", "A-guide-albedo-apple9", ["--force-family", "apple9"]))
        for rig, name, tokens in expectations:
            with self.subTest(rig=rig):
                self.prepare(rig)
                self.run_main(rig)
                call = self.calls()[[r[0] for r in RIG_TABLE[rig][2]].index(name)]
                at = call.index(tokens[0])
                self.assertEqual(call[at:at + 2], tokens)


class ExactModuleStaticCases(unittest.TestCase):
    def test_registry_lists_the_fourteen_keys_of_the_module_38b2(self):
        registry = f16_check.load_registry()
        ours = {name for name, spec in registry.keys.items() if spec["module"] == "38b2"}
        self.assertEqual(ours, set(KEY_TABLE_38B2))
        self.assertEqual(len(ours), 14)
        self.assertEqual({name for name, spec in registry.keys.items() if spec["owner"] == "38b2"}, ours)
        for name, (gate, threshold, rig, controls, gated) in KEY_TABLE_38B2.items():
            with self.subTest(key=name):
                spec = registry.keys[name]
                self.assertIn(name, registry.activated)
                self.assertEqual((spec["gate"], spec["kind"], spec["owner"], spec["threshold"], spec["controls"], spec["scene"], spec["gated"]),
                                 (gate, "script", "38b2", threshold, controls, None, gated))
                self.assertEqual((spec["script"], spec["rig"]), ("tools/f16_decal_check.sh", rig))
                self.assertIn(rig, backend.RIGS)
                for control in spec["controls"]:
                    self.assertIn(rig, backend.CONTROLS[control])
                self.assertEqual(spec["controls"], list(backend.RIGS[rig]["controls"]))
                self.assertFalse([v for v in spec.values() if isinstance(v, (int, float)) and not isinstance(v, bool)])
                self.assertEqual(f16_check.key_state(registry, name), "active")

    def test_the_rigs_of_the_two_modules_are_disjoint(self):
        registry = f16_check.load_registry()
        first = {spec["rig"] for spec in registry.keys.values() if spec["module"] == "38b1"}
        second = {spec["rig"] for spec in registry.keys.values() if spec["module"] == "38b2"}
        self.assertEqual(first & second, set())
        self.assertEqual(first | second, set(backend.RIGS))

    def test_the_key_module_38b2_holds_no_numpy_and_no_number(self):
        text = (HERE / "f16_keys" / "38b2.py").read_text()
        self.assertNotIn("import numpy", text)
        self.assertFalse([line for line in text.splitlines() if line.startswith(("import ", "from "))])
        lines = [line for line in text.splitlines() if line.startswith('    "')]
        self.assertEqual(len(lines), 14)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'))

    def test_every_pair_and_identity_names_runs_of_its_rig(self):
        # judge_pairs skips a missing pair: zero comparisons would meet the gate
        for rig, spec in backend.RIGS.items():
            with self.subTest(rig=rig):
                names = {run.name for run in spec["runs"]}
                for pair in spec.get("pairs", []):
                    self.assertLessEqual({pair[0], pair[1]}, names)
                for pair in spec.get("identical", []):
                    self.assertLessEqual(set(pair), names)
                if "pairs" in spec:
                    self.assertEqual({pair[2] for pair in spec["pairs"]}, {run.signal for run in spec["runs"]})

    def test_no_run_combines_exact_all_with_decals_off(self):
        runs = [(rig, run) for rig, spec in backend.RIGS.items() for run in spec["runs"]]
        runs += [(f"{rig}/{control}", run) for control, rigs in backend.CONTROLS.items() for rig in rigs
                 for run in backend.control_runs(rig, control)]
        self.assertGreater(len(runs), 100)
        for label, run in runs:
            with self.subTest(rig=label, run=run.name):
                self.assertFalse("exact-all" in run.extras and "--decals" in run.extras)


if __name__ == "__main__":
    unittest.main()
