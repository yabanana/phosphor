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
    "overflow-undecorated": ("R", False, [row("FP-guide-albedo", FP, "guide-albedo", OVERFLOW_ARGS),
                                          row("AW-guide-albedo", AW, "guide-albedo", OVERFLOW_ARGS)]),
    "async": ("R", False, [row("FP-guide-albedo", FP, "guide-albedo"), row("FP-guide-albedo-async", FP, "guide-albedo", "--debug-async-compute")]),
    "transients": ("R", False, [row("FP-guide-albedo", FP, "guide-albedo"),
                                row("FP-guide-albedo-transients", FP, "guide-albedo", "--debug-graph-transients")]),
    "reactive-temporal": ("U", False, [row("FP-reactive", FPU, "reactive", TEMPORAL), row("AW-reactive", AWU, "reactive", TEMPORAL)]),
}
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

PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
OVERFLOW_SUMMARY = "MESHLETS checks 128 | failures 128 | FAIL\n"
TILE_UNIT = {"name": "Decal tile mask", "queue": "graphics", "fused": False, "passes": ["Decal tile mask"], "shaders": []}
OTHER_UNIT = {"name": "Forward", "queue": "graphics", "fused": True, "passes": ["Opaque", "Sky"], "shaders": []}

FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
{ printf '%s\\n' "$@"; printf '===\\n'; } >> "$here/calls.txt"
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
        return {"gpu_allocations": 0, "hardware": {"effective_capabilities": "apple9" if "apple9" in tokens else "apple10"},
                "meshlets": {"overflow_frames": 128 if overflow else 0}, "passes": passes,
                "decals": {"present": True, "requested": not off, "effective": not inactive, "inactive_reason": reason,
                           "count_last": 0 if inactive else (1 if scene.startswith("decal-equals-material") else 3),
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
        (folder / "log.txt").write_text(log if log is not None else (OVERFLOW_SUMMARY if overflow else "") + PIPELINES +
                                        f"EXIT {1 if overflow else 0}\n")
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
        rigs = {spec["rig"] for name, spec in registry.keys.items() if spec["module"] == "38b1"}
        self.assertEqual(rigs, set(backend.RIGS))

    def test_the_key_module_holds_no_numpy_and_no_number(self):
        text = (HERE / "f16_keys" / "38b1.py").read_text()
        self.assertNotIn("import numpy", text)
        self.assertFalse([line for line in text.splitlines() if line.startswith(("import ", "from "))])
        lines = [line for line in text.splitlines() if line.startswith('    "')]
        self.assertEqual(len(lines), 31)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'))


if __name__ == "__main__":
    unittest.main()
