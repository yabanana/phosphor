#!/usr/bin/env python3
"""Device checks of the decals: `BINARY OUTDIR CASE [--control NAME]` (through tools/decal_check.sh), started by tools/f16_check.py
(kind `script`) while it holds the GPU lock.  Exit status and summary.json: tools/capture_run.py.

Capture cases (RIGS) run the renderer once per run of the case, each capturing a linear PFM and a report, and judge by kind:
  pair-px    A / B scenes: the 8-bit images of each signal differ on at most dec1.px pixels (`publish`: the numbers only)
  footprint  |engine - reference| over the footprint minus its band <= dec2.max_abs; the reference is tools/f16_reference.py decal
  outside    footprint against parked decal outside footprint and band: at most dec3.ulp ULP (bitwise when 0)
  inactive   tile / adaptive resolve: same image as `--decals off`, decals not effective, no mask pass in the report
  overflow   forced indexed overflow without decals in the raster sites: identical images, every overflow frame counted
  binning    `--material-binning on` against the generic dispatch: 0 px, after the report proves which path ran
  lobe-guide the engine's own lobe guide checks pass
  appear, same-ulp  only the byte identities every kind also checks (`identical`)
A control must exit 1: it plants a difference the gate has to see, and exits 0 when the gate does not.

Tile mask cases (TILE_CASES) run one renderer process with `--debug-decals 1` and judge its `DECALS check frame` lines and the report.  Their
control `mask` clears a bit of every 7th non-zero tile, so every check prints FAIL with outside-band > 0.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import NamedTuple

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_run import EXIT_FAILED, EXIT_MET, InvalidRun, run_tool, table_plan  # noqa: E402
import f16_check  # noqa: E402
import f16_reference  # noqa: E402
import gpu_lock  # noqa: E402
import pfm  # noqa: E402

USAGE = "usage: decal_check.py BINARY OUTDIR CASE [--control NAME]"
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
PASS_NAME = "Decal tile mask"


def exit_line_problem(returncode, text):
    """The renderer prints `EXIT <code>` last: None, or why the log disagrees with the return code."""
    found = [m.group(1) for m in map(EXIT_LINE.match, text.splitlines()) if m]
    if found and int(found[-1]) == returncode:
        return None
    return f"the last EXIT line ({found[-1] if found else 'missing'}) differs from the return code {returncode}"


def is_count(value):
    return isinstance(value, int) and not isinstance(value, bool)


def pass_names(report):
    names = set()
    for unit in report.get("passes") or []:
        names.add(unit.get("name"))
        names.update(unit.get("passes") or [])
    return names


# --- the capture cases: their table ----------------------------------------------------------------------------------------------------

BUDGET_SECONDS = 270  # below the runner's 300 s
RUN_TIMEOUT_SECONDS = 120
BOX_SCALE_CONTROL = 1.05  # the control of a footprint: the reference's box scaled

BASE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --resolution 1280x720 "
        "--frames 128 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen")
MODES = {
    "U": "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off",
    "C": "--rt on --shadows rt --lighting clustered --gi off --reflections off --ao off --lighting-denoise off",
    "R": "--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off",
    "D": "--rt on --shadows rt --lighting restir --gi ddgi --reflections off --ao off --lighting-denoise off",
    "X": "--rt on --shadows rt --lighting restir --gi off --reflections rt --ao rtao --lighting-denoise custom",
}
CAPTURE_FRAME = 127
GUIDES = ("guide-albedo", "guide-normal", "guide-material", "guide-emission")
APPLE9 = ("--force-family", "apple9")
DECALS_OFF = ("--decals", "off")
CORRUPT = ("--debug-decals-corrupt", "after-guides")
TEMPORAL = ("--post", "--upscaler", "temporal")
ATMOSPHERE = ("--atmosphere", "on", "--fog", "on", "--clouds", "on")
OVERFLOW = ("--debug-meshlets", "1", "--debug-meshlets-corrupt", "count")
NO_OVERFLOW = ("--debug-decals-corrupt", "no-overflow")  # the raster sites are served without DECALS
FOOTPRINT, AWAY = "decal-footprint", "decal-footprint-away"
FOOTPRINT_UNLIT, AWAY_UNLIT = "decal-footprint-unlit", "decal-footprint-away-unlit"
BINNING = ("--material-binning", "on")
EXACT_ALL = ("--debug-material-module", "exact-all")
LOBE_GUIDE = ("--debug-lobe-guide", "64")  # the period: two checks over the 128 frames
NO_MARKER = "PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER"
DIAGNOSTIC_PREFIX = "PHOSPHOR_DIAGNOSTIC_"


class Run(NamedTuple):
    """One renderer process: `name` (also the file stem under OUTDIR), the scene, the capture signal, the frame, extra options,
    whether it exports the reference snapshot (`--export-reference`) and the environment variables (name, value pairs) it adds."""
    name: str
    scene: str
    signal: str
    frame: int = CAPTURE_FRAME
    extras: tuple = ()
    snap: bool = False
    env: tuple = ()


def equals_scene(kind, side):
    return f"decal-equals-material-{kind}" + ("-ref" if side == "B" else "")


def equal_runs(kind, signals, extras=(), tag=""):
    """A / B of every signal, A first: `A-<signal><tag>` and `B-<signal><tag>`."""
    return [Run(f"{side}-{signal}{tag}", equals_scene(kind, side), signal, extras=tuple(extras)) for signal in signals for side in "AB"]


def equal_pairs(signals, tag=""):
    return [(f"A-{signal}{tag}", f"B-{signal}{tag}", signal) for signal in signals]


def features_scene(kind, side):
    return f"decal-features-{kind}" + ("-ref" if side == "B" else "")


def features_runs(kind, signals, extras=(), tag=""):
    return [Run(f"{side}-{signal}{tag}", features_scene(kind, side), signal, extras=tuple(extras)) for signal in signals for side in "AB"]


def binning_runs(scene, signals):
    """Per signal: `BN-<signal>` (`--material-binning on`) then `GN-<signal>` (the generic dispatch)."""
    runs = []
    for signal in signals:
        runs.append(Run(f"BN-{signal}", scene, signal, extras=BINNING))
        runs.append(Run(f"GN-{signal}", scene, signal))
    return runs


def binning_pairs(signals):
    return [(f"BN-{signal}", f"GN-{signal}", signal) for signal in signals]


def exact_all_runs(signals):
    runs = []
    for signal in signals:
        runs.append(Run(f"EA-{signal}", FOOTPRINT, signal, extras=EXACT_ALL))
        runs.append(Run(f"GN-{signal}", FOOTPRINT, signal))
    return runs


def footprint_runs(fp_scene, with_away):
    runs = [Run("FP-guide-albedo", fp_scene, "guide-albedo", snap=True), Run("FP-guide-material", fp_scene, "guide-material")]
    return runs + ([Run("AW-guide-albedo", AWAY, "guide-albedo", snap=True)] if with_away else [])


def outside_runs(fp_scene, aw_scene, signals, snap_signal):
    runs = []
    for signal in signals:
        runs.append(Run(f"FP-{signal}", fp_scene, signal, snap=signal == snap_signal))
        runs.append(Run(f"AW-{signal}", aw_scene, signal))
    return runs


def outside_pairs(signals):
    return [(f"FP-{signal}", f"AW-{signal}", signal) for signal in signals]


def inactive_runs(flag):
    # `T-hdr-off` is the SAME run with --decals off (the rig's flag stays: tile / adaptive resolve render differently from the generic one);
    # `T-hdr` (no flag, decals on) is only the positive twin: its passes[] must list the mask pass, its image is not compared.
    return [Run("T-hdr-inactive", FOOTPRINT_UNLIT, "hdr", extras=(flag,)),
            Run("T-hdr-off", FOOTPRINT_UNLIT, "hdr", extras=(flag,) + DECALS_OFF), Run("T-hdr", FOOTPRINT_UNLIT, "hdr")]


def rig(mode, runs, judge, controls=(), **params):
    return dict(params, mode=mode, runs=runs, judge=judge, controls=tuple(controls))


def build_rigs():
    rigs = {}
    for kind, mode, signals in (("unlit", "U", ("hdr",)), ("clustered", "C", ("hdr",) + GUIDES), ("restir", "R", ("hdr",) + GUIDES),
                                ("ddgi", "D", GUIDES + ("direct",)), ("rtrefl", "X", GUIDES + ("direct",))):
        controls = (["decals-off"] if kind in ("unlit", "clustered", "restir") else []) + (["after-guides"] if kind != "unlit" else [])
        rigs[f"equal-{kind}"] = rig(mode, equal_runs(kind, signals), "pair-px", controls, pairs=equal_pairs(signals))
    for kind, mode in (("ddgi", "D"), ("rtrefl", "X")):
        rigs[f"equal-{kind}-hdr"] = rig(mode, equal_runs(kind, ("hdr",)), "publish", pairs=equal_pairs(("hdr",)))
    rigs["equal-restir-atmosphere"] = rig("R", equal_runs("restir", ("hdr",), ATMOSPHERE), "pair-px", pairs=equal_pairs(("hdr",)))
    rigs["equal-unlit-temporal"] = rig("U", equal_runs("unlit", ("hdr",), TEMPORAL), "pair-px", pairs=equal_pairs(("hdr",)))
    rigs["equal-restir-apple9"] = rig("R", equal_runs("restir", ("hdr",) + GUIDES, APPLE9), "pair-px",
                                      pairs=equal_pairs(("hdr",) + GUIDES))
    rigs["equal-unlit-apple9"] = rig(
        "U", [Run("A-hdr", equals_scene("unlit", "A"), "hdr")] + equal_runs("unlit", ("hdr",), APPLE9, "-apple9"), "pair-px",
        pairs=equal_pairs(("hdr",), "-apple9"), identical=[("A-hdr", "A-hdr-apple9")])
    rigs["footprint"] = rig("R", footprint_runs(FOOTPRINT, True), "footprint", ["box-scaled"], reference="footprint",
                            sets=[("FP-guide-albedo", "FP-guide-material")], away="AW-guide-albedo")
    rigs["footprint-half"] = rig("R", footprint_runs("decal-footprint-half", False), "footprint", reference="footprint-half",
                                 sets=[("FP-guide-albedo", "FP-guide-material")], away=None)
    rigs["footprint-mirrored"] = rig("R", footprint_runs("decal-footprint-mirrored", False), "footprint", reference="footprint",
                                     sets=[("FP-guide-albedo", "FP-guide-material")], away=None)
    rigs["footprint-apple9"] = rig(
        "R", footprint_runs(FOOTPRINT, False) + [run._replace(name=run.name + "-apple9", extras=APPLE9)
                                                  for run in footprint_runs(FOOTPRINT, False)], "footprint", reference="footprint",
        sets=[("FP-guide-albedo", "FP-guide-material"), ("FP-guide-albedo-apple9", "FP-guide-material-apple9")], away=None,
        identical=[("FP-guide-albedo", "FP-guide-albedo-apple9"), ("FP-guide-material", "FP-guide-material-apple9")])
    for kind, mode in (("restir", "R"), ("clustered", "C"), ("ddgi", "D"), ("rtrefl", "X")):
        rigs[f"outside-{kind}"] = rig(mode, outside_runs(FOOTPRINT, AWAY, GUIDES, "guide-albedo"), "outside",
                                      ["identity"] if kind == "restir" else [], pairs=outside_pairs(GUIDES), snap="FP-guide-albedo")
        rigs[f"outside-{kind}-resolve"] = rig(mode, outside_runs(FOOTPRINT, AWAY, ("resolve-normal", "reactive"), "resolve-normal"),
                                              "outside", pairs=outside_pairs(("resolve-normal", "reactive")), snap="FP-resolve-normal")
    rigs["outside-unlit"] = rig("U", outside_runs(FOOTPRINT_UNLIT, AWAY_UNLIT, ("hdr", "reactive"), "hdr"), "outside",
                                pairs=outside_pairs(("hdr", "reactive")), snap="FP-hdr")
    rigs["tile-inactive"] = rig("U", inactive_runs("--tile-resolve"), "inactive", reason="tile resolve", timing=True)
    rigs["adaptive-inactive"] = rig("U", inactive_runs("--adaptive-shading"), "inactive", reason="adaptive shading", timing=True)
    rigs["appear"] = rig("R", [Run("AP-guide-albedo-f59", "decal-appear", "guide-albedo", 59),
                               Run("AP-guide-albedo-f60", "decal-appear", "guide-albedo", 60),
                               Run("AP-guide-albedo-f59-off", "decal-appear", "guide-albedo", 59, DECALS_OFF),
                               Run("FP-guide-albedo-f60", FOOTPRINT, "guide-albedo", 60)], "appear",
                         identical=[("AP-guide-albedo-f59", "AP-guide-albedo-f59-off"), ("AP-guide-albedo-f60", "FP-guide-albedo-f60")])
    rigs["overflow-undecorated"] = rig("R", [Run("FP-guide-albedo", FOOTPRINT, "guide-albedo", extras=OVERFLOW + NO_OVERFLOW),
                                             Run("AW-guide-albedo", AWAY, "guide-albedo", extras=OVERFLOW + NO_OVERFLOW)], "overflow",
                                       identical=[("FP-guide-albedo", "AW-guide-albedo")], overflow=True, subject="FP-guide-albedo")
    for name, flag in (("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
        rigs[name] = rig("R", [Run("FP-guide-albedo", FOOTPRINT, "guide-albedo"),
                               Run("FP-guide-albedo-" + name, FOOTPRINT, "guide-albedo", extras=(flag,))], "same-ulp",
                         identical=[("FP-guide-albedo", "FP-guide-albedo-" + name)])
    rigs["reactive-temporal"] = rig("U", [Run("FP-reactive", FOOTPRINT_UNLIT, "reactive", extras=TEMPORAL),
                                          Run("AW-reactive", AWAY_UNLIT, "reactive", extras=TEMPORAL)], "same-ulp",
                                    identical=[("FP-reactive", "AW-reactive")])
    add_features_rigs(rigs)
    return rigs


def add_features_rigs(rigs):
    """The exact-module feature scenes, binning, lobe guide, exact-all, async and transients."""
    hdr_guides = ("hdr",) + GUIDES
    albedo_a = features_scene("restir", "A")
    rigs["equal-features-restir"] = rig("R", features_runs("restir", hdr_guides), "pair-px", ["decals-off", "after-guides"],
                                        pairs=equal_pairs(hdr_guides))
    rigs["equal-features-unlit"] = rig("U", features_runs("unlit", ("hdr",)), "pair-px", ["decals-off"], pairs=equal_pairs(("hdr",)))
    rigs["equal-features-restir-apple9"] = rig("R", features_runs("restir", hdr_guides, APPLE9), "pair-px", pairs=equal_pairs(hdr_guides))
    rigs["features-guides-apple9-native"] = rig(
        "R", [Run(f"A-{g}", albedo_a, g) for g in GUIDES] + [Run(f"A-{g}-apple9", albedo_a, g, extras=APPLE9) for g in GUIDES], "same-ulp",
        identical=[(f"A-{g}", f"A-{g}-apple9") for g in GUIDES])
    rigs["equal-features-unlit-temporal"] = rig("U", features_runs("unlit", ("hdr",), TEMPORAL), "pair-px", pairs=equal_pairs(("hdr",)))
    rigs["features-lobe-guide"] = rig("R", [Run("LG-A-hdr", albedo_a, "hdr", extras=LOBE_GUIDE),
                                            Run("LG-B-hdr", features_scene("restir", "B"), "hdr", extras=LOBE_GUIDE)],
                                      "lobe-guide", lobe_guide=True)
    rigs["binning-unlit"] = rig("U", binning_runs(FOOTPRINT_UNLIT, ("hdr",)), "binning", ["binning-no-marker"], pairs=binning_pairs(("hdr",)))
    rigs["binning-restir"] = rig("R", binning_runs(FOOTPRINT, hdr_guides), "binning", ["binning-no-marker"], pairs=binning_pairs(hdr_guides))
    rigs["features-binned"] = rig("R", binning_runs(albedo_a, ("hdr", "guide-albedo")), "binning",
                                  pairs=binning_pairs(("hdr", "guide-albedo")))
    signals = ("guide-normal", "guide-material", "guide-emission")
    rigs["features-binned-guides"] = rig("R", binning_runs(albedo_a, signals), "binning", pairs=binning_pairs(signals))
    rigs["exact-all-guides"] = rig("R", exact_all_runs(("guide-albedo", "guide-normal")), "same-ulp",
                                   identical=[("EA-guide-albedo", "GN-guide-albedo"), ("EA-guide-normal", "GN-guide-normal")])
    rigs["exact-all-guides-material"] = rig("R", exact_all_runs(("guide-material", "guide-emission")), "same-ulp",
                                            identical=[("EA-guide-material", "GN-guide-material"), ("EA-guide-emission", "GN-guide-emission")])
    for name, flag in (("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
        rigs[f"features-{name}"] = rig("R", [Run("A-guide-albedo", albedo_a, "guide-albedo"),
                                             Run(f"A-guide-albedo-{name}", albedo_a, "guide-albedo", extras=(flag,))], "same-ulp",
                                       identical=[("A-guide-albedo", f"A-guide-albedo-{name}")])


RIGS = build_rigs()


# --- the capture cases: the command, the readers and the comparisons -------------------------------------------------------------------

OFF_TOKENS = ("--decals", "--tile-resolve", "--adaptive-shading")  # a run with one of them has no active decals


def extent():
    tokens = BASE.split()
    width, height = tokens[tokens.index("--resolution") + 1].split("x")
    return int(width), int(height)


def frames():
    tokens = BASE.split()
    return int(tokens[tokens.index("--frames") + 1])


def build_command(binary, outdir, run, mode, timing):
    base = BASE.format(scene=run.scene).split()
    if timing:
        base = [token for token in base if token != "--no-gpu-timing"]  # the inactive rigs read passes[]
    command = [str(binary)] + f16_check.replace_options(base + MODES[mode].split(), list(run.extras))
    folder = pathlib.Path(outdir)
    command += ["--capture-linear", str(folder / f"{run.name}.pfm"), "--capture-linear-frame", str(run.frame),
                "--capture-linear-signal", run.signal]
    if run.snap:
        command += ["--export-reference", str(folder / f"{run.name}-snap"), "--export-reference-frame", str(run.frame)]
    return command + ["--report", str(folder / f"{run.name}.json")]


def control_runs(rig, control):
    """The runs a control needs (only those)."""
    runs = {r.name: r for r in RIGS[rig]["runs"]}
    if control == "decals-off":  # A's hdr with the switch against B's
        return [runs["A-hdr"]._replace(name="A-hdr-off", extras=DECALS_OFF), runs["B-hdr"]]
    if control == "after-guides":
        return [runs["A-guide-albedo"]._replace(name="A-guide-albedo-corrupt", extras=CORRUPT), runs["B-guide-albedo"]]
    if control == "binning-no-marker":  # the binned run served without the marker, against the plain run: hdr only
        return [runs["BN-hdr"]._replace(name="BN-hdr-nomarker", env=((NO_MARKER, "1"),)), runs["GN-hdr"]]
    if control == "box-scaled":
        return [runs["FP-guide-albedo"]]
    return [runs[name]._replace(snap=False) for name in ("FP-guide-albedo", "AW-guide-albedo")]  # identity


def expected_count(run):
    """The decals the run's scene holds, 0 when the run applies none."""
    if not decals_active(run):
        return 0
    if run.scene.startswith("decal-textured"):
        return 1 if run.scene.startswith("decal-textured-1x1-") else 4
    if run.scene.startswith("decal-attached"):  # the orphan rigs drop their one decal from frame 60
        return 0 if run.scene.startswith("decal-attached-orphan") else 1
    if run.scene == "cost-decals/attached=1":
        return 64
    return 1 if run.scene.startswith(("decal-normal-", "decal-equals-material", "decal-features-")) else 3


def decals_active(run):
    return not any(token in run.extras for token in OFF_TOKENS)


def child_environment(run):
    """os.environ without every PHOSPHOR_DIAGNOSTIC_* variable (a switch left in the orchestrator's shell must not reach a run), then the
    run's own pairs."""
    environment = {name: value for name, value in os.environ.items() if not name.startswith(DIAGNOSTIC_PREFIX)}
    environment.update(dict(run.env))
    return environment


def read_pfm(data, width, height):
    """float32 (H, W, 3), top row first; ValueError when the capture is malformed or of another extent."""
    found_width, found_height, values = pfm.parse(data, "capture")
    if (found_width, found_height) != (width, height):
        raise ValueError(f"capture is {found_width} x {found_height}, expected {width} x {height}")
    return np.frombuffer(values, dtype=np.float32).reshape(height, width, 3)


def srgb8(image):
    """The 8-bit sRGB image of a linear image."""
    x = np.clip(image, 0.0, 1.0)
    encoded = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.floor(encoded * 255.0 + 0.5).astype(np.int32)


def signal_8bit(signal, image):
    """The 8-bit image the pair judges compare: `guide-normal` is a signed vector, not a colour, so it takes no sRGB curve."""
    if signal == "guide-normal":
        return np.floor(np.clip(0.5 * np.asarray(image, dtype=np.float32) + 0.5, 0.0, 1.0) * 255.0 + 0.5).astype(np.int32)
    return srgb8(image)


def ordered_ints(image):
    bits = np.ascontiguousarray(image, dtype=np.float32).view(np.int32).astype(np.int64)
    return np.where(bits < 0, -(bits & 0x7FFFFFFF), bits)


def ulp_distance(a, b):
    """Distance in representable floats, per channel (+0 and -0 are the same value)."""
    return np.abs(ordered_ints(a) - ordered_ints(b))


def bit_differs(a, b):
    """Boolean (H, W): some channel differs bit for bit."""
    return (np.ascontiguousarray(a, dtype=np.float32).view(np.uint32) != np.ascontiguousarray(b, dtype=np.float32).view(np.uint32)).any(axis=2)


def compare_pair(a, b, signal=None):
    return {"px8": int((signal_8bit(signal, a) != signal_8bit(signal, b)).any(axis=2).sum()), "bitwise": int(bit_differs(a, b).sum()),
            "max_ulp": int(ulp_distance(a, b).max())}


def threshold(gate, field):
    try:
        return f16_check.THRESHOLDS["gates"][gate][field]
    except (KeyError, TypeError) as error:
        raise InvalidRun(f"tools/f16_thresholds.json has no gates.{gate}.{field}") from error


def read_report_file(path):
    try:
        document = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


LOBE_GUIDE_LINE = re.compile(r"^LOBE-GUIDE check frame (\d+) \| pixels (\d+) extended (\d+) base (\d+) unverified (\d+) \| (PASS|FAIL)"
                             r"(?: \((\d+) mismatches\))?$")
LOBE_GUIDE_PREFIX = "LOBE-GUIDE check frame "
NOT_APPLIED = "Decals not applied:"
DECALS_FAIL_LINE = re.compile(r"^DECALS (check|rows) frame \d+ \| FAIL ")


def lobe_guide_lines(text):
    """Every log line starting with the check prefix: (frame, pixels, extended, base, unverified, verdict, mismatches) when it matches
    LOBE_GUIDE_LINE, else the raw line."""
    lines = []
    for line in text.splitlines():
        if not line.startswith(LOBE_GUIDE_PREFIX):
            continue
        match = LOBE_GUIDE_LINE.match(line)
        if not match:
            lines.append(line)
            continue
        frame, pixels, extended, base, unverified, verdict, mismatches = match.groups()
        lines.append((int(frame), int(pixels), int(extended), int(base), int(unverified), verdict,
                      int(mismatches) if mismatches is not None else None))
    return lines


def lobe_guide_problems(lines):
    expected = frames() // int(LOBE_GUIDE[1])
    problems = []
    if len(lines) != expected:
        problems.append(f"{len(lines)} lobe guide check lines, expected {expected}")
    for line in lines:
        if not isinstance(line, tuple):
            problems.append(f"not a check of a specialised guide: {line!r}")
        elif line[1] <= 0 or line[2] <= 0:
            problems.append(f"lobe guide check at frame {line[0]} covers {line[1]} pixels, {line[2]} extended (both must be positive)")
    return problems


def run_problems(run, returncode, text, report, pfm_error, overflow, lobe_guide=False, decal_check=False):
    """Why a run is not valid evidence (empty list = valid)."""
    if returncode is None:
        return [f"the renderer timed out (at most {RUN_TIMEOUT_SECONDS} s per run)"]
    if returncode < 0:
        return [f"killed by signal {-returncode}"]
    problem = exit_line_problem(returncode, text)
    problems = [problem] if problem else []
    if overflow:
        problems += f16_check.overflow_problems(returncode, text, report, frames())
    elif returncode != 0:
        # a lobe-guide or --debug-decals run exits 1 only through its own failed check: a parsed FAIL line must say so
        failed = lobe_guide and returncode == 1 and any(isinstance(line, tuple) and line[5] == "FAIL" for line in lobe_guide_lines(text))
        failed = failed or (decal_check and returncode == 1 and any(DECALS_FAIL_LINE.match(line) for line in text.splitlines()))
        if not failed:
            problems.append(f"return code {returncode}, expected 0")
    if lobe_guide:
        problems += lobe_guide_problems(lobe_guide_lines(text))
    if NOT_APPLIED in text:
        problems.append("the engine logged 'Decals not applied'")
    draws = f16_check.fallback_draws(text)
    if draws is None or draws > 0:
        problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if report is None:
        problems.append("no readable report json")
    elif "apple9" in run.extras and "apple9" not in str((report.get("hardware") or {}).get("effective_capabilities", "")).lower():
        problems.append("hardware.effective_capabilities is not apple9")
    if pfm_error:
        problems.append(pfm_error)
    if report is not None:
        decals = report.get("decals")
        if not isinstance(decals, dict):
            problems.append("the report has no decals object")
        else:
            if decals.get("count_last") != expected_count(run):
                problems.append(f"decals.count_last is {decals.get('count_last')!r}, expected {expected_count(run)}")
            if decals_active(run) and decals.get("deferred_frames_total") != 0:
                problems.append(f"decals.deferred_frames_total is {decals.get('deferred_frames_total')!r}, expected 0")
    return problems


RENDERING_KEYS = ("material_binning_requested", "binned_frames_total", "generic_frames_total", "feature_binned_frames_total")


def report_check(report):
    decals = (report or {}).get("decals") or {}
    return {"count_last": decals.get("count_last"), "deferred_frames_total": decals.get("deferred_frames_total"),
            "effective": decals.get("effective"), "inactive_reason": decals.get("inactive_reason"),
            "unapplied_overflow_frames_total": decals.get("unapplied_overflow_frames_total"),
            "overflow_frames": ((report or {}).get("meshlets") or {}).get("overflow_frames"),
            "gpu_allocations": (report or {}).get("gpu_allocations"),
            "rendering": {key: ((report or {}).get("rendering") or {}).get(key) for key in RENDERING_KEYS}}


def execute_run(binary, outdir, run, mode, timing, overflow, deadline, lobe_guide=False, decal_check=False):
    """Runs the renderer once; returns the record (with `problems`) and the run's data (None when invalid)."""
    folder = pathlib.Path(outdir)
    command = build_command(binary, outdir, run, mode, timing)
    record = {"name": run.name, "command": command, "returncode": None, "problems": [], "report": str(folder / f"{run.name}.json"),
              "env": dict(run.env)}
    busy = gpu_lock.running_gpu_processes()
    if busy:
        raise InvalidRun(f"{run.name}: another GPU process is running ({', '.join(busy)})")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise InvalidRun(f"{run.name}: the {BUDGET_SECONDS} s budget of the invocation is exhausted")
    shutil.rmtree(folder / f"{run.name}-snap", ignore_errors=True)  # the engine creates it itself
    for stale in (folder / f"{run.name}.pfm", folder / f"{run.name}.json"):
        stale.unlink(missing_ok=True)
    log = folder / f"{run.name}.log"
    with log.open("wb") as output:
        try:
            record["returncode"] = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=min(RUN_TIMEOUT_SECONDS, remaining),
                                                  check=False, env=child_environment(run)).returncode
        except subprocess.TimeoutExpired:
            record["returncode"] = None
    text = log.read_text(errors="replace")
    report = read_report_file(record["report"])
    pfm_bytes = image = pfm_error = None
    if record["returncode"] is not None and record["returncode"] >= 0:
        try:
            pfm_bytes = (folder / f"{run.name}.pfm").read_bytes()
            image = read_pfm(pfm_bytes, *extent())
        except (OSError, ValueError) as error:
            pfm_error = f"{type(error).__name__}: {error}"
    record["problems"] = run_problems(run, record["returncode"], text, report, pfm_error, overflow, lobe_guide, decal_check)
    record["checks"] = report_check(report)
    if record["problems"]:
        return record, None
    return record, {"pfm": image, "pfm_bytes": pfm_bytes, "report": report, "log": text,
                    "snap": str(folder / f"{run.name}-snap") if run.snap else None}


# --- the judges ------------------------------------------------------------------------------------------------------------------------

def judge_pairs(spec, data, summary, reasons):
    limit = threshold("dec1", "px")
    for a, b, signal in [p for p in spec["pairs"] if p[0] in data and p[1] in data]:
        result = compare_pair(data[a]["pfm"], data[b]["pfm"], signal)
        summary["pairs"][signal] = result
        if spec["judge"] != "publish" and result["px8"] > limit:
            reasons.append(f"{signal}: {result['px8']} pixels differ in 8 bit between {a} and {b} (at most {limit})")


def check_identical(spec, data, summary, reasons):
    for a, b in spec.get("identical", []):
        same = data[a]["pfm_bytes"] == data[b]["pfm_bytes"]
        summary["identical"][f"{a}=={b}"] = same
        if not same:
            reasons.append(f"{a} and {b} are not byte-identical")


def judge_footprint(spec, data, summary, reasons, scale=1.0, control=False):
    limit = threshold("dec2", "max_abs")
    document = summary["footprint"] = {"sets": [], "validation_a": None, "validation_b": None, "counts": None, "scale": scale}
    validations = []
    for albedo_run, material_run in spec["sets"]:
        snap = data[albedo_run]["snap"]
        reference = f16_reference.decal_reference(snap, spec["reference"], scale)
        band = np.asarray(reference["band"]) != 0
        roi = (np.asarray(reference["inside"]) != 0) & ~band
        if not roi.any():
            raise InvalidRun(f"{albedo_run}: no footprint pixel outside the band in the reference")
        entry = {"albedo_run": albedo_run, "roi_pixels": int(roi.sum())}
        for signal, run_name, key in (("guide-albedo", albedo_run, "albedo"), ("guide-material", material_run, "material")):
            if run_name is None:
                continue
            error = np.abs(data[run_name]["pfm"].astype(np.float64) - reference[key])[roi]
            per_channel = [float(v) for v in error.max(axis=0)]
            entry[signal] = {"max_abs_per_channel": per_channel, "max_abs": max(per_channel)}
            if not max(per_channel) <= limit:
                reasons.append(f"{run_name}: max abs {max(per_channel)} inside the footprint (at most {limit})")
        document["sets"].append(entry)
        if not control:
            validations.append(f16_reference.decal_validate_areas(snap, spec["reference"], reference))
    if validations:
        document["validation_b"] = {"ok": all(v["ok"] for v in validations), "sets": validations}
        document["counts"] = validations[0]["footprints"]
        if not document["validation_b"]["ok"]:
            reasons.append("validation (b): a footprint's pixel count leaves the lattice bound of its polygon")
    if spec.get("away") and not control:
        away = spec["away"]
        reference = f16_reference.decal_reference(data[away]["snap"], "footprint-away")
        non_band = np.asarray(reference["band"]) == 0
        grey = (data[away]["pfm"] == np.float32(0.5)).all(axis=2)
        mismatches = int(((grey != (np.asarray(reference["plane"]) >= 0)) & non_band).sum())
        document["validation_a"] = {"mismatches": mismatches, "compared": int(non_band.sum())}
        if mismatches:
            reasons.append(f"validation (a): {mismatches} pixels where the reference plane mask and the engine's grey 0.5 disagree")


def judge_outside(spec, data, summary, reasons, whole=False):
    limit = threshold("dec3", "ulp")
    pairs = [p for p in spec["pairs"] if p[0] in data and p[1] in data]
    if whole:
        roi = np.ones(data[pairs[0][0]]["pfm"].shape[:2], dtype=bool)
    else:
        reference = f16_reference.decal_reference(data[spec["snap"]]["snap"], "footprint")
        roi = (np.asarray(reference["inside"]) == 0) & (np.asarray(reference["band"]) == 0)
    if not roi.any():
        raise InvalidRun("no pixel outside the footprint and its band")
    signals = {}
    for fp, aw, signal in pairs:
        a, b = data[fp]["pfm"], data[aw]["pfm"]
        worst = int(ulp_distance(a, b)[roi].max())
        bitwise = int(bit_differs(a, b)[roi].sum())
        signals[signal] = {"worst_ulp": worst, "bitwise_px": bitwise}
        if (bitwise != 0) if limit == 0 else (worst > limit):
            reasons.append(f"{signal}: {fp} and {aw} differ outside the footprint (worst {worst} ULP, {bitwise} pixels, at most {limit} ULP)")
    summary["outside"] = {"roi_pixels": int(roi.sum()), "whole_image": whole, "signals": signals}


def judge_inactive(spec, data, summary, reasons):
    tile, off, plain = [data[run.name] for run in spec["runs"]]
    result = compare_pair(tile["pfm"], off["pfm"], "hdr")
    summary["pairs"]["hdr"] = result
    if result["px8"] > threshold("dec1", "px"):
        reasons.append(f"{result['px8']} pixels differ in 8 bit from the --decals off run")
    decals = tile["report"].get("decals") or {}
    if decals.get("effective") is not False:
        reasons.append(f"decals.effective is {decals.get('effective')!r}, expected false")
    if decals.get("inactive_reason") != spec["reason"]:
        reasons.append(f"decals.inactive_reason is {decals.get('inactive_reason')!r}, expected {spec['reason']!r}")
    if PASS_NAME in pass_names(tile["report"]):
        reasons.append(f"'{PASS_NAME}' is listed in the passes of an inactive run")
    if PASS_NAME not in pass_names(plain["report"]):
        raise InvalidRun(f"'{PASS_NAME}' is not among the passes of the plain run: the name cannot be proven")


def judge_overflow(spec, data, summary, reasons):
    report = data[spec["subject"]]["report"]
    decals = report.get("decals") or {}
    unapplied, frames_overflow = decals.get("unapplied_overflow_frames_total"), (report.get("meshlets") or {}).get("overflow_frames")
    summary["report_checks"]["overflow"] = {"unapplied": unapplied, "overflow_frames": frames_overflow,
                                            "deferred": decals.get("deferred_frames_total")}
    if not (unapplied == frames_overflow and isinstance(frames_overflow, int) and frames_overflow > 0):
        reasons.append(f"decals.unapplied_overflow_frames_total {unapplied!r} is not meshlets.overflow_frames {frames_overflow!r} > 0")


def check_binning(runs, data):
    """The `rendering` counters prove which resolve path the captured frames took; raises InvalidRun listing every problem.  With
    `--material-binning` under --pipeline-sync: requested, binned frames and no generic frame; on a feature scene every binned frame is a
    feature-bin frame, elsewhere none is.  Without it: not requested, no binned frame, generic frames."""
    problems = []
    for run in runs:
        rendering = (data[run.name]["report"] or {}).get("rendering")
        if not isinstance(rendering, dict):
            problems.append(f"{run.name}: the report has no rendering object")
            continue
        counters = {key: rendering.get(key) for key in RENDERING_KEYS[1:]}
        wrong = [key for key, value in counters.items() if not is_count(value)]
        if wrong:
            problems.append(f"{run.name}: rendering.{', rendering.'.join(wrong)} is not an integer")
            continue
        binned, generic, feature = counters["binned_frames_total"], counters["generic_frames_total"], counters["feature_binned_frames_total"]
        requested = rendering.get("material_binning_requested")
        if BINNING[0] in run.extras:
            if requested is not True:
                problems.append(f"{run.name}: rendering.material_binning_requested is {requested!r}, expected true")
            if not binned > 0:
                problems.append(f"{run.name}: rendering.binned_frames_total is {binned}, expected > 0")
            if generic != 0:
                problems.append(f"{run.name}: rendering.generic_frames_total is {generic}, expected 0")
            want = binned if run.scene.startswith("decal-features-") else 0
            if feature != want:
                problems.append(f"{run.name}: rendering.feature_binned_frames_total is {feature}, expected {want}")
        else:
            if requested is not False:
                problems.append(f"{run.name}: rendering.material_binning_requested is {requested!r}, expected false")
            if binned != 0:
                problems.append(f"{run.name}: rendering.binned_frames_total is {binned}, expected 0")
            if not generic > 0:
                problems.append(f"{run.name}: rendering.generic_frames_total is {generic}, expected > 0")
    if problems:
        raise InvalidRun("binning check: " + "; ".join(problems))


def judge_lobe_guide(spec, data, summary, reasons):
    for run in spec["runs"]:
        lines = lobe_guide_lines(data[run.name]["log"])
        summary["lobe_guide"][run.name] = lines
        for line in lines:
            if isinstance(line, tuple) and line[5] == "FAIL":
                reasons.append(f"{run.name}: lobe guide FAIL at frame {line[0]} ({line[6]} mismatches)")


def judge_binning(spec, data, summary, reasons):
    check_binning(spec["runs"], data)
    judge_pairs(spec, data, summary, reasons)


# `appear` and `same-ulp` have no judge of their own: check_identical is their gate
JUDGES = {"pair-px": judge_pairs, "publish": judge_pairs, "binning": judge_binning, "lobe-guide": judge_lobe_guide,
          "footprint": judge_footprint, "outside": judge_outside, "inactive": judge_inactive, "overflow": judge_overflow,
          "appear": None, "same-ulp": None}


def judge(rig, data, summary):
    spec = RIGS[rig]
    reasons = []
    if JUDGES[spec["judge"]]:
        JUDGES[spec["judge"]](spec, data, summary, reasons)
    check_identical(spec, data, summary, reasons)
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def judge_control(rig, control, runs, data, summary):
    reasons = []
    if control in ("decals-off", "after-guides", "binning-no-marker"):
        if control == "binning-no-marker":
            check_binning(runs, data)  # the binned path must have run in both
        first, second = runs
        result = compare_pair(data[first.name]["pfm"], data[second.name]["pfm"], first.signal)
        summary["pairs"][first.signal] = result
        discriminates = result["px8"] > threshold("dec1", "px")
    elif control == "box-scaled":
        # max abs only: the scaled reference is self-consistent, so validation (b) cannot discriminate here
        judge_footprint({"reference": RIGS[rig]["reference"], "sets": [(runs[0].name, None)], "away": None}, data, summary, reasons,
                        scale=BOX_SCALE_CONTROL, control=True)
        discriminates = bool(reasons)
    else:  # identity: the outside judge over the whole image (footprint and band included) must fail
        judge_outside({"pairs": RIGS[rig]["pairs"]}, data, summary, reasons, whole=True)
        discriminates = bool(reasons)
    summary["control_discriminates"] = discriminates
    if discriminates:
        return EXIT_FAILED, "the control fails the gate, as it must"
    return EXIT_MET, "the control did not discriminate"


def run_rig(binary, outdir, rig, control, summary):
    spec = RIGS[rig]
    runs = control_runs(rig, control) if control else spec["runs"]
    deadline = time.monotonic() + BUDGET_SECONDS
    data = {}
    for run in runs:
        record, run_data = execute_run(binary, outdir, run, spec["mode"], bool(spec.get("timing", False)), bool(spec.get("overflow", False)),
                                       deadline, bool(spec.get("lobe_guide", False)))
        summary["runs"].append(record)
        summary["report_checks"][run.name] = record["checks"]
        if record["problems"]:
            raise InvalidRun(f"{run.name}: " + "; ".join(record["problems"]))
        data[run.name] = run_data
    if control:
        return judge_control(rig, control, runs, data, summary)
    return judge(rig, data, summary)


# --- the tile mask cases ---------------------------------------------------------------------------------------------------------------

TILE_TIMEOUT_SECONDS = 240  # below the runner's 300 s: a hung renderer is never orphaned by the runner's timeout
TILE_BASE = ("--scene procedural --bench 2 --material-scenario decal-mask-64 --render-path visibility --geometry-path mesh --rt off "
             "--shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --resolution 1280x720 --warmup 32 "
             "--frames 32 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --debug-decals 1").split()
APPEAR_FRAME = 60  # the decal of `decal-mask-appear` is created by the 61st update


class TileCase(NamedTuple):
    options: str = ""              # replaces or extends TILE_BASE
    count: int = 64                # decals.count_last
    tiles: int | None = None       # exact decals.tiles_touched_last; None = more than zero
    no_allocations: bool = False   # gpu_allocations must be 0
    appears: bool = False          # no decal before APPEAR_FRAME
    cold: bool = False             # no --pipeline-sync: the decal pipelines compile during the run


APPEAR = "--material-scenario decal-mask-appear --warmup 64"
TILE_CASES = {
    "decal-mask-64": TileCase(no_allocations=True),
    "decal-mask-64-1080": TileCase("--resolution 1920x1080", no_allocations=True),
    "decal-mask-near": TileCase("--material-scenario decal-mask-near", count=1, tiles=3600, no_allocations=True),  # 80 x 45 tiles
    "decal-mask-behind": TileCase("--material-scenario decal-mask-behind", count=1, tiles=0, no_allocations=True),
    "decal-mask-appear": TileCase(APPEAR + " --frames 64", count=1, no_allocations=True, appears=True),
    # 600 frames in all: the pipelines compiled cold must be final before the last one
    "decal-mask-appear-nosync": TileCase(APPEAR + " --frames 536 --no-pipeline-archive", count=1, no_allocations=True, appears=True, cold=True),
    "decal-mask-64-apple9": TileCase("--force-family apple9", no_allocations=True),
    "decal-mask-64-async": TileCase("--debug-async-compute"),
    "decal-mask-64-transients": TileCase("--debug-graph-transients"),
    "decal-mask-64-temporal": TileCase("--post --upscaler temporal"),
    "decal-mask-64-resize": TileCase("--resize-every 20"),
    "decal-mask-64-scale": TileCase("--post --upscaler native --render-scale 0.75", no_allocations=True),
}
TILE_CONTROL = ["--debug-decals-corrupt", "mask"]

DECALS_LINE = re.compile(r"^DECALS check frame (\d+) \| (?:absent|(PASS|FAIL) missing (\d+) outside-band (\d+) band (\d+) counter (\d+) "
                         r"nonzero (\d+))\s*$")


def build_tile_command(binary, outdir, name, control):
    case = TILE_CASES[name]
    command = [str(binary)] + f16_check.replace_options(TILE_BASE, case.options.split())
    if case.cold:
        command.remove("--pipeline-sync")
    if control:
        command += TILE_CONTROL
    return command + ["--report", str(pathlib.Path(outdir) / "report.json")]


def parse_decals(text):
    """Every DECALS check line in log order: dicts with `frame`, `verdict` (PASS | FAIL | absent) and, when checked, the counters."""
    found = []
    for match in filter(None, map(DECALS_LINE.match, text.splitlines())):
        entry = {"frame": int(match.group(1)), "verdict": match.group(2) or "absent"}
        if match.group(2):
            entry.update(zip(("missing", "outside_band", "band", "counter", "nonzero"), map(int, match.groups()[2:])))
        found.append(entry)
    return found


def tile_metrics(lines, report, draws):
    checked = [e for e in lines if e["verdict"] != "absent"]
    return {
        "pass_frames": sum(1 for e in lines if e["verdict"] == "PASS"),
        "fail_frames": [e["frame"] for e in lines if e["verdict"] == "FAIL"],
        "absent_frames": [e["frame"] for e in lines if e["verdict"] == "absent"],
        "max_missing": max((e["missing"] for e in checked), default=0),
        "max_outside_band": max((e["outside_band"] for e in checked), default=0),
        "band_total": sum(e["band"] for e in checked),
        "band_max": max((e["band"] for e in checked), default=0),
        "decals": report.get("decals") if isinstance(report.get("decals"), dict) else None,
        "gpu_allocations": report.get("gpu_allocations"),
        "fallback_draws": draws,
        "decal_pass_in_report": PASS_NAME in pass_names(report),
    }


def tile_reasons(case, total, lines, report):
    reasons = []
    frames = [e["frame"] for e in lines]
    if frames != list(range(total)):
        missing = sorted(set(range(total)) - set(frames))
        duplicated = sorted({f for f in frames if frames.count(f) > 1})
        reasons.append(f"check frames are not 0 .. {total - 1} once each ({len(frames)} lines, missing {missing[:5]}, duplicated {duplicated[:5]})")
    absent = [e["frame"] for e in lines if e["verdict"] == "absent"]
    if case.cold:  # the pass also waits for its pipelines, so the absent prefix has no fixed end
        if absent != list(range(len(absent))) or len(absent) < APPEAR_FRAME:
            reasons.append(f"absent frames must be a prefix 0 .. k - 1 with k >= {APPEAR_FRAME}, got {len(absent)} lines")
        if not lines or lines[-1]["verdict"] != "PASS":
            reasons.append("the last frame is not a PASS line")
    elif case.appears:
        if absent != list(range(APPEAR_FRAME)):
            reasons.append(f"absent frames must be exactly 0 .. {APPEAR_FRAME - 1}, got {absent[:3]} .. {absent[-3:]} ({len(absent)})")
    elif absent:
        reasons.append(f"the pass was absent on frames {absent[:5]}")
    failed = next((e for e in lines if e["verdict"] == "FAIL"), None)
    if failed:
        reasons.append(f"frame {failed['frame']}: FAIL missing {failed['missing']} outside-band {failed['outside_band']}")

    decals = report.get("decals")
    if not isinstance(decals, dict):
        reasons.append("the report has no decals object")
        decals = {}
    passes = sum(1 for e in lines if e["verdict"] == "PASS")
    expected = {"effective": True, "count_last": case.count, "dropped_last": 0, "rejected_last": 0, "check_failures": 0, "checks": passes}
    for name, value in expected.items():
        if decals.get(name) != value:
            reasons.append(f"decals.{name} is {decals.get(name)!r}, expected {value!r}")
    deferred = decals.get("deferred_frames_total")
    if case.cold:
        if not is_count(deferred) or deferred < 1:
            reasons.append(f"decals.deferred_frames_total is {deferred!r}, expected >= 1")
    elif deferred != 0:
        reasons.append(f"decals.deferred_frames_total is {deferred!r}, expected 0")
    tiles = decals.get("tiles_touched_last")
    if case.tiles is not None:
        if tiles != case.tiles:
            reasons.append(f"decals.tiles_touched_last is {tiles!r}, expected {case.tiles}")
    elif not is_count(tiles) or tiles <= 0:
        reasons.append(f"decals.tiles_touched_last is {tiles!r}, expected > 0")
    if PASS_NAME not in pass_names(report):
        reasons.append(f"'{PASS_NAME}' is not among the report's passes")
    if case.no_allocations and report.get("gpu_allocations") != 0:
        reasons.append(f"gpu_allocations is {report.get('gpu_allocations')!r}, expected 0")
    return reasons


def check_tile_validity(case, returncode, text, report, lines, draws):
    """Raises InvalidRun when the run is not evidence."""
    if returncode < 0 or returncode > 1:
        raise InvalidRun(f"return code {returncode}")
    problem = exit_line_problem(returncode, text)
    if problem:
        raise InvalidRun(problem)
    if draws is None or (draws > 0 and not case.cold):
        raise InvalidRun(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if report is None:
        raise InvalidRun("no readable report.json")
    if "apple9" in case.options and "apple9" not in str((report.get("hardware") or {}).get("effective_capabilities", "")).lower():
        raise InvalidRun("hardware.effective_capabilities is not apple9")
    has_fail = any(e["verdict"] == "FAIL" for e in lines)
    if has_fail != (returncode == 1):
        raise InvalidRun("exit 1 without a DECALS ... | FAIL line" if returncode == 1 else "exit 0 with a DECALS ... | FAIL line")


def run_tile_case(binary, outdir, name, control, summary):
    case = TILE_CASES[name]
    command = build_tile_command(binary, outdir, name, control)
    record = {"command": command, "returncode": None}
    summary["runs"].append(record)
    log = pathlib.Path(outdir) / "engine.log"
    with log.open("wb") as output:
        try:
            record["returncode"] = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=TILE_TIMEOUT_SECONDS,
                                                  check=False).returncode
        except subprocess.TimeoutExpired as error:
            raise InvalidRun(f"the renderer timed out after {TILE_TIMEOUT_SECONDS} s") from error
    text = log.read_text(errors="replace")
    try:
        report = f16_check.read_report(outdir)
    except (OSError, ValueError):
        report = None
    lines, draws = parse_decals(text), f16_check.fallback_draws(text)
    summary.update(tile_metrics(lines, report or {}, draws))
    check_tile_validity(case, record["returncode"], text, report, lines, draws)

    if control:
        if lines and all(e["verdict"] == "FAIL" and e["outside_band"] > 0 for e in lines):
            return EXIT_FAILED, ""
        return EXIT_MET, "the control did not fail every check with outside-band > 0"
    total = int(command[command.index("--warmup") + 1]) + int(command[command.index("--frames") + 1])
    reasons = tile_reasons(case, total, lines, report)
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


# --- the command line -------------------------------------------------------------------------------------------------------------------

CASES = {**TILE_CASES, **RIGS}
CONTROLS = {"mask": ("decal-mask-64",)}
for _rig, _spec in RIGS.items():
    for _control in _spec["controls"]:
        CONTROLS[_control] = CONTROLS.get(_control, ()) + (_rig,)


def run_case(binary, outdir, name, control, summary):
    run = run_rig if name in RIGS else run_tile_case
    return run(binary, outdir, name, control, summary)


def summary_fields(name):
    if name not in RIGS:
        return {}
    return {"report_checks": {}, "pairs": {}, "identical": {}, "footprint": None, "outside": None, "lobe_guide": {}}


def main(argv=None):
    return run_tool(argv, usage=USAGE, label="decal case", plan=table_plan(CASES, CONTROLS), run=run_case, fields=summary_fields)


if __name__ == "__main__":
    sys.exit(main())
