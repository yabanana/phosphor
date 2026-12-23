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
  dec4, dec4-resolve  angle between the engine's decal normal and tools/f16_reference.py over the captured roi <= dec4.degrees (the `-away`
             capture is the receiver); void below 90 % of the footprint outside the band.  The resolve normal also stays within 2^-10 of the guide
  normal-outside, whole  bitwise equal against the parked twin: outside footprint and band (dec3.ulp), over the whole image
  emission, emission-ssr  decorated - parked inside D1 equals the emissive within dec7.max_abs(_ssr); `emission` also bit-equal outside
  guide-emission  the decal stays out of the DI emission guide: bitwise equal images
  unlit, fog  numbers only
  dec5       p99 of the relative error against the textured reference over the footprint minus its box band <= dec5.p99, and D0's magnified
             pixels (level 0 only) <= 0.005; void when the reference cannot be trusted or the fixture is not magnified
  alpha-edge bitwise equal to the scene without decals wherever the texture's footprint has alpha 0
  temporal   numbers only (MetalFX temporal)
  appear, same-ulp  only the byte identities every kind also checks (`identical`)
  attach     DEC-8: the post pixels inside the decal box of an attached decal, minus the band, equal the parked scene within dec8
  order      DEC-9: the 21 pairs of the seven creation orders over the whole image within dec9
  attached-footprint  DEC-2 on the moving panel (|albedo - reference| <= dec2.max_abs) plus the reference's validations (a) / (b)
  orphan     outside the old areas of a destroyed panel: dec3 per signal, one rejected decal, no rows pass
  rows       128 `DECALS check` lines, each PASS and followed by a PASS `DECALS rows` line with its one attached decal
  dec6, dec6-textured, dec6-normal  DEC-6: the meshlet path (`M-` runs) against the forced indexed overflow (`O-` runs), over the pixels valid
             in both captures outside the band (void below 90 %).  dec6 judges max abs of albedo and roughness within dec6.constant_max_abs
             (`judged` "material": metallic and occlusion; "hdr": mean abs of hdr over the roi and every footprint); dec6-textured the mean abs
             per channel and footprint within dec6.textured_mean_abs; dec6-normal the max angle of the guide normal within dec6.normal_degrees.
             Every other signal is published.  No forced run may leave an overflow frame unapplied
  overflow-pair  pair-px on two scenes under forced overflow, plus the same unapplied rule
A control must exit 1: it plants a difference the gate has to see, and exits 0 when the gate does not.  `no-overflow` serves the overflow runs of
a DEC-6 case without decals.

Tile mask cases (TILE_CASES) run one renderer process with `--debug-decals 1` and judge its `DECALS check frame` lines and the report.  Their
control `mask` clears a bit of every 7th non-zero tile, so every check prints FAIL with outside-band > 0.
"""
from __future__ import annotations

import itertools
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
ASYNC = ("--debug-async-compute",)
TRANSIENTS = ("--debug-graph-transients",)
NO_MARKER = "PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER"
DIAGNOSTIC_PREFIX = "PHOSPHOR_DIAGNOSTIC_"


class Run(NamedTuple):
    """One renderer process: `name` (also the file stem under OUTDIR), the scene, the capture signal, the frame, extra options,
    whether it exports the reference snapshot (`--export-reference`), the environment variables (name, value pairs) it adds and whether
    it records GPU timing (a report without it lists no passes)."""
    name: str
    scene: str
    signal: str
    frame: int = CAPTURE_FRAME
    extras: tuple = ()
    snap: bool = False
    env: tuple = ()
    timing: bool = False
    snap_frame: int | None = None  # the frame of the exported snapshot when it differs from the captured one


def equal_runs(scene, signals, extras=(), tag=""):
    """A / B of every signal, A first: `A-<signal><tag>` on `scene` and `B-<signal><tag>` on `scene-ref`."""
    return [Run(f"{side}-{signal}{tag}", scene + suffix, signal, extras=tuple(extras))
            for signal in signals for side, suffix in (("A", ""), ("B", "-ref"))]


def equal_pairs(signals, tag=""):
    return [(f"A-{signal}{tag}", f"B-{signal}{tag}", signal) for signal in signals]


def option_runs(prefix, option, scene, signals):
    """Per signal: `<prefix>-<signal>` (with `option`) then `GN-<signal>` (the generic dispatch, without it)."""
    runs = []
    for signal in signals:
        runs.append(Run(f"{prefix}-{signal}", scene, signal, extras=option))
        runs.append(Run(f"GN-{signal}", scene, signal))
    return runs


def binning_pairs(signals):
    return [(f"BN-{signal}", f"GN-{signal}", signal) for signal in signals]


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
    return [Run(name, FOOTPRINT_UNLIT, "hdr", extras=extras, timing=True)
            for name, extras in (("T-hdr-inactive", (flag,)), ("T-hdr-off", (flag,) + DECALS_OFF), ("T-hdr", ()))]


def rig(mode, runs, judge, controls=(), **params):
    return dict(params, mode=mode, runs=runs, judge=judge, controls=tuple(controls))


def build_rigs():
    rigs = {}
    for kind, mode, signals in (("unlit", "U", ("hdr",)), ("clustered", "C", ("hdr",) + GUIDES), ("restir", "R", ("hdr",) + GUIDES),
                                ("ddgi", "D", GUIDES + ("direct",)), ("rtrefl", "X", GUIDES + ("direct",))):
        controls = (["decals-off"] if kind in ("unlit", "clustered", "restir") else []) + (["after-guides"] if kind != "unlit" else [])
        runs = equal_runs(f"decal-equals-material-{kind}", signals)
        rigs[f"equal-{kind}"] = rig(mode, runs, "pair-px", controls, pairs=equal_pairs(signals))
    for kind, mode in (("ddgi", "D"), ("rtrefl", "X")):
        runs = equal_runs(f"decal-equals-material-{kind}", ("hdr",))
        rigs[f"equal-{kind}-hdr"] = rig(mode, runs, "publish", pairs=equal_pairs(("hdr",)))
    unlit, restir = "decal-equals-material-unlit", "decal-equals-material-restir"
    rigs["equal-restir-atmosphere"] = rig("R", equal_runs(restir, ("hdr",), ATMOSPHERE), "pair-px", pairs=equal_pairs(("hdr",)))
    rigs["equal-unlit-temporal"] = rig("U", equal_runs(unlit, ("hdr",), TEMPORAL), "pair-px", pairs=equal_pairs(("hdr",)))
    rigs["equal-restir-apple9"] = rig("R", equal_runs(restir, ("hdr",) + GUIDES, APPLE9), "pair-px",
                                      pairs=equal_pairs(("hdr",) + GUIDES))
    rigs["equal-unlit-apple9"] = rig(
        "U", [Run("A-hdr", unlit, "hdr")] + equal_runs(unlit, ("hdr",), APPLE9, "-apple9"), "pair-px",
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
    rigs["tile-inactive"] = rig("U", inactive_runs("--tile-resolve"), "inactive", reason="tile resolve")
    rigs["adaptive-inactive"] = rig("U", inactive_runs("--adaptive-shading"), "inactive", reason="adaptive shading")
    rigs["appear"] = rig("R", [Run("AP-guide-albedo-f59", "decal-appear", "guide-albedo", 59),
                               Run("AP-guide-albedo-f60", "decal-appear", "guide-albedo", 60),
                               Run("AP-guide-albedo-f59-off", "decal-appear", "guide-albedo", 59, DECALS_OFF),
                               Run("FP-guide-albedo-f60", FOOTPRINT, "guide-albedo", 60)], "appear",
                         identical=[("AP-guide-albedo-f59", "AP-guide-albedo-f59-off"), ("AP-guide-albedo-f60", "FP-guide-albedo-f60")])
    rigs["overflow-undecorated"] = rig("R", [Run("FP-guide-albedo", FOOTPRINT, "guide-albedo", extras=OVERFLOW + NO_OVERFLOW),
                                             Run("AW-guide-albedo", AWAY, "guide-albedo", extras=OVERFLOW + NO_OVERFLOW)], "overflow",
                                       identical=[("FP-guide-albedo", "AW-guide-albedo")], subject="FP-guide-albedo")
    for name, flag in (("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
        rigs[name] = rig("R", [Run("FP-guide-albedo", FOOTPRINT, "guide-albedo"),
                               Run("FP-guide-albedo-" + name, FOOTPRINT, "guide-albedo", extras=(flag,))], "same-ulp",
                         identical=[("FP-guide-albedo", "FP-guide-albedo-" + name)])
    rigs["reactive-temporal"] = rig("U", [Run("FP-reactive", FOOTPRINT_UNLIT, "reactive", extras=TEMPORAL),
                                          Run("AW-reactive", AWAY_UNLIT, "reactive", extras=TEMPORAL)], "same-ulp",
                                    identical=[("FP-reactive", "AW-reactive")])
    add_features_rigs(rigs)
    add_normal_rigs(rigs)
    add_emission_rigs(rigs)
    add_textured_rigs(rigs)
    add_attached_rigs(rigs)
    add_overflow_rigs(rigs)
    return rigs


def dec6_rig(scene, reference=None, judge="dec6", extras=(), controls=(), judged="dec6", mode="R"):
    """Per signal `M-<signal>` on the meshlet path and `O-<signal>` with the indexed overflow forced.  The run `snap` exports the reference
    snapshot: the meshlet albedo (hdr when unlit, the normal for dec6-normal) of a scene with a reference; dec6-textured adds a position run."""
    signals = ("hdr", "resolve-normal", "reactive") if mode == "U" else ("hdr",) + GUIDES + ("resolve-normal",)
    snapped = "guide-normal" if judge == "dec6-normal" else "hdr" if mode == "U" else "guide-albedo"
    runs = [Run(f"{side}-{signal}", scene, signal, extras=extras + forced, snap=bool(reference) and side == "M" and signal == snapped)
            for signal in signals for side, forced in (("M", ()), ("O", OVERFLOW))]
    if judge == "dec6-textured":
        runs.append(Run("M-shadow-position", scene, "shadow-position", snap=True))
    return rig(mode, runs, judge, controls, reference=reference, judged=judged, pairs=[(f"M-{s}", f"O-{s}", s) for s in signals],
               snap=next((run.name for run in runs if run.snap), None))


def add_overflow_rigs(rigs):
    """The DEC-6 cases are named `<scene>` or `<scene>+<form>`: the `/rig=` of the `dec-overflow*` keys and the rigs of their acceptance keys."""
    control = ("no-overflow",)
    for scene, reference in (("decal-footprint", "footprint"), ("decal-footprint-half", "footprint-half"),
                             ("decal-footprint-mirrored", "footprint"), ("decal-equals-material-restir", None),
                             ("decal-attached", "attached"), ("decal-order", "order")):
        rigs[scene] = dec6_rig(scene, reference, controls=control)
    rigs["decal-textured"] = dec6_rig("decal-textured", judge="dec6-textured", controls=control)
    for surface in ("plane", "sphere"):
        scene = f"decal-normal-{surface}"
        rigs[scene] = dec6_rig(scene, f"normal-{surface}", judge="dec6-normal", controls=control)
    rigs[AWAY] = dec6_rig(AWAY, "footprint-away")
    rigs["decal-footprint-vc"] = dec6_rig("decal-footprint-vc", "footprint")
    rigs[FOOTPRINT_UNLIT] = dec6_rig(FOOTPRINT_UNLIT, "footprint", judged="hdr", mode="U")
    for judged in ("hdr", "material"):
        rigs[f"{FOOTPRINT}+{judged}"] = dec6_rig(FOOTPRINT, "footprint", judged=judged)
    for form, extras in (("fog", ATMOSPHERE), ("async", ASYNC), ("transients", TRANSIENTS)):
        rigs[f"{FOOTPRINT}+{form}"] = dec6_rig(FOOTPRINT, "footprint", extras=extras)
    rigs["decal-features-restir+lobe-guide"] = dec6_rig("decal-features-restir", extras=LOBE_GUIDE)

    runs, pairs, identical = [], [], []
    for signal in GUIDES:
        meshlet, forced, native = f"M-{signal}-apple9", f"O-{signal}-apple9", f"O-{signal}"
        runs += [Run(meshlet, FOOTPRINT, signal, extras=APPLE9, snap=signal == "guide-albedo"),
                 Run(forced, FOOTPRINT, signal, extras=APPLE9 + OVERFLOW), Run(native, FOOTPRINT, signal, extras=OVERFLOW)]
        pairs.append((meshlet, forced, signal))
        identical.append((native, forced))
    rigs[f"{FOOTPRINT}+apple9"] = rig("R", runs, "dec6", reference="footprint", judged="dec6", pairs=pairs, identical=identical,
                                      snap="M-guide-albedo-apple9")

    for name, mode, scene, signals, extras in (
            ("decal-equals-material-unlit+pair", "U", "decal-equals-material-unlit", ("hdr",), ()),
            ("decal-equals-material-restir+pair", "R", "decal-equals-material-restir", ("hdr",) + GUIDES, ()),
            ("decal-equals-material-unlit+temporal", "U", "decal-equals-material-unlit", ("hdr", "reactive"), TEMPORAL)):
        rigs[name] = rig(mode, equal_runs(scene, signals, extras + OVERFLOW), "overflow-pair", pairs=equal_pairs(signals))


NORMAL_PLANE, NORMAL_SPHERE = "decal-normal-plane", "decal-normal-sphere"
SSR = ("--reflections", "ssr", "--lighting-denoise", "custom")
NORMAL_LERP = ("--debug-decals-corrupt", "normal-lerp")
EMISSION_CORRUPT = ("--debug-decals-corrupt", "emission-guide")


def signal_run(tag, scene, signal="guide-normal", extras=(), snap=False):
    """`<tag>-<signal>` on `scene`."""
    return Run(f"{tag}-{signal}", scene, signal, extras=tuple(extras), snap=snap)


def add_normal_rigs(rigs):
    """A dec4 case is (reference rig, guide-normal run that snaps the camera, its parked `-away` run, resolve-normal run or None)."""
    plane = [signal_run("G", NORMAL_PLANE, snap=True), signal_run("W", NORMAL_PLANE + "-away")]
    sphere = [signal_run("S", NORMAL_SPHERE, snap=True), signal_run("V", NORMAL_SPHERE + "-away")]
    rigs["normal"] = rig("R", plane + sphere, "dec4", ["normal-lerp"],
                         cases=[("normal-plane", "G-guide-normal", "W-guide-normal", None),
                                ("normal-sphere", "S-guide-normal", "V-guide-normal", None)])
    rigs["normal-half"] = rig("R", [signal_run("H", NORMAL_PLANE + "-half", snap=True), plane[1]], "dec4",
                              cases=[("normal-plane-half", "H-guide-normal", "W-guide-normal", None)])
    rigs["normal-mirrored"] = rig("R", [signal_run("M", NORMAL_PLANE + "-mirrored", snap=True),
                                        signal_run("N", NORMAL_PLANE + "-mirrored-away")], "dec4",
                                  cases=[("normal-plane-mirrored", "M-guide-normal", "N-guide-normal", None)])
    rigs["normal-apple9"] = rig("R", [signal_run("A", NORMAL_SPHERE, extras=APPLE9, snap=True), signal_run("S", NORMAL_SPHERE),
                                      sphere[1]], "dec4", cases=[("normal-sphere", "A-guide-normal", "V-guide-normal", None)],
                                identical=[("A-guide-normal", "S-guide-normal")])
    rigs["normal-resolve"] = rig(
        "R", [plane[0], signal_run("G", NORMAL_PLANE, "resolve-normal"), plane[1],
              sphere[0], signal_run("S", NORMAL_SPHERE, "resolve-normal"), sphere[1]], "dec4-resolve",
        cases=[("normal-plane", "G-guide-normal", "W-guide-normal", "G-resolve-normal"),
               ("normal-sphere", "S-guide-normal", "V-guide-normal", "S-resolve-normal")])
    rigs["normal-rtrefl"] = rig("R", [signal_run("G", NORMAL_PLANE), signal_run("X", NORMAL_PLANE + "-rtrefl")], "same-ulp",
                                identical=[("G-guide-normal", "X-guide-normal")], modes={"X-guide-normal": "X"})
    for name, flag in (("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
        twin = f"G-guide-normal-{name}"
        rigs[f"normal-{name}"] = rig("R", [signal_run("G", NORMAL_PLANE), Run(twin, NORMAL_PLANE, "guide-normal", extras=(flag,))],
                                     "same-ulp", identical=[("G-guide-normal", twin)])
    resolve = [signal_run(tag, scene, "resolve-normal")
               for tag, scene in (("G", NORMAL_PLANE), ("W", NORMAL_PLANE + "-away"), ("S", NORMAL_SPHERE), ("V", NORMAL_SPHERE + "-away"))]
    rigs["outside-normal"] = rig(
        "R", plane + resolve[:2] + sphere + resolve[2:], "normal-outside",
        groups=[("normal-plane", [("G-guide-normal", "W-guide-normal"), ("G-resolve-normal", "W-resolve-normal")]),
                ("normal-sphere", [("S-guide-normal", "V-guide-normal"), ("S-resolve-normal", "V-resolve-normal")])])


def add_emission_rigs(rigs):
    """decal-emission is decal-footprint's scene: E / O / U decorated, F / P / Q parked."""
    lit, parked, unlit, unlit_parked = "decal-emission", "decal-emission-away", "decal-emission-unlit", "decal-emission-away-unlit"
    rigs["outside-shade"] = rig(
        "R", [signal_run("E", lit), signal_run("F", parked), signal_run("E", lit, "resolve-normal"),
              signal_run("F", parked, "resolve-normal"), signal_run("K", FOOTPRINT), signal_run("L", AWAY)], "whole",
        pairs=[("E-guide-normal", "F-guide-normal"), ("E-resolve-normal", "F-resolve-normal"), ("K-guide-normal", "L-guide-normal")])
    rigs["emission"] = rig("R", [Run("E-hdr", lit, "hdr", snap=True), Run("F-hdr", parked, "hdr")], "emission",
                           pairs=[("E-hdr", "F-hdr")])
    rigs["emission-guide"] = rig(
        "R", [Run(f"{side}-guide-emission{tag}", scene, "guide-emission", extras=extras)
              for tag, extras in (("", ()), ("-ssr", SSR)) for side, scene in (("E", lit), ("F", parked))], "guide-emission",
        ["emission-guide"], pairs=[("E-guide-emission", "F-guide-emission"), ("E-guide-emission-ssr", "F-guide-emission-ssr")])
    rigs["emission-ssr"] = rig("R", [Run("E-hdr-ssr", lit, "hdr", extras=SSR, snap=True), Run("F-hdr-ssr", parked, "hdr", extras=SSR)],
                               "emission-ssr", pairs=[("E-hdr-ssr", "F-hdr-ssr")])
    rigs["emission-overflow"] = rig("R", [Run("O-hdr", lit, "hdr", extras=OVERFLOW, snap=True),
                                          Run("P-hdr", parked, "hdr", extras=OVERFLOW)], "emission",
                                    pairs=[("O-hdr", "P-hdr")], unapplied=("O-hdr", "P-hdr"))
    rigs["emission-unlit"] = rig("U", [Run("U-hdr", unlit, "hdr", snap=True), Run("Q-hdr", unlit_parked, "hdr"),
                                       Run("UO-hdr", unlit, "hdr", extras=OVERFLOW),
                                       Run("QO-hdr", unlit_parked, "hdr", extras=OVERFLOW)], "unlit",
                                 pairs=[("U-hdr", "Q-hdr"), ("UO-hdr", "QO-hdr")])
    rigs["emission-fog"] = rig("R", [Run("E-hdr-fog", lit, "hdr", extras=ATMOSPHERE, snap=True),
                                     Run("F-hdr-fog", parked, "hdr", extras=ATMOSPHERE)], "fog", pairs=[("E-hdr-fog", "F-hdr-fog")])


def add_features_rigs(rigs):
    """The exact-module feature scenes, binning, lobe guide, exact-all, async and transients."""
    hdr_guides = ("hdr",) + GUIDES
    features = "decal-features-restir"
    rigs["equal-features-restir"] = rig("R", equal_runs(features, hdr_guides), "pair-px", ["decals-off", "after-guides"],
                                        pairs=equal_pairs(hdr_guides))
    unlit = "decal-features-unlit"
    rigs["equal-features-unlit"] = rig("U", equal_runs(unlit, ("hdr",)), "pair-px", ["decals-off"], pairs=equal_pairs(("hdr",)))
    rigs["equal-features-restir-apple9"] = rig("R", equal_runs(features, hdr_guides, APPLE9), "pair-px", pairs=equal_pairs(hdr_guides))
    rigs["features-guides-apple9-native"] = rig(
        "R", [Run(f"A-{g}", features, g) for g in GUIDES] + [Run(f"A-{g}-apple9", features, g, extras=APPLE9) for g in GUIDES], "same-ulp",
        identical=[(f"A-{g}", f"A-{g}-apple9") for g in GUIDES])
    rigs["equal-features-unlit-temporal"] = rig("U", equal_runs(unlit, ("hdr",), TEMPORAL), "pair-px", pairs=equal_pairs(("hdr",)))
    rigs["features-lobe-guide"] = rig("R", [Run("LG-A-hdr", features, "hdr", extras=LOBE_GUIDE),
                                            Run("LG-B-hdr", features + "-ref", "hdr", extras=LOBE_GUIDE)],
                                      "lobe-guide")
    rigs["binning-unlit"] = rig("U", option_runs("BN", BINNING, FOOTPRINT_UNLIT, ("hdr",)), "binning", ["binning-no-marker"],
                                pairs=binning_pairs(("hdr",)))
    rigs["binning-restir"] = rig("R", option_runs("BN", BINNING, FOOTPRINT, hdr_guides), "binning", ["binning-no-marker"],
                                 pairs=binning_pairs(hdr_guides))
    rigs["features-binned"] = rig("R", option_runs("BN", BINNING, features, ("hdr", "guide-albedo")), "binning",
                                  pairs=binning_pairs(("hdr", "guide-albedo")))
    signals = ("guide-normal", "guide-material", "guide-emission")
    rigs["features-binned-guides"] = rig("R", option_runs("BN", BINNING, features, signals), "binning", pairs=binning_pairs(signals))
    rigs["exact-all-guides"] = rig("R", option_runs("EA", EXACT_ALL, FOOTPRINT, ("guide-albedo", "guide-normal")), "same-ulp",
                                   identical=[("EA-guide-albedo", "GN-guide-albedo"), ("EA-guide-normal", "GN-guide-normal")])
    rigs["exact-all-guides-material"] = rig("R", option_runs("EA", EXACT_ALL, FOOTPRINT, ("guide-material", "guide-emission")), "same-ulp",
                                            identical=[("EA-guide-material", "GN-guide-material"), ("EA-guide-emission", "GN-guide-emission")])
    for name, flag in (("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
        rigs[f"features-{name}"] = rig("R", [Run("A-guide-albedo", features, "guide-albedo"),
                                             Run(f"A-guide-albedo-{name}", features, "guide-albedo", extras=(flag,))], "same-ulp",
                                       identical=[("A-guide-albedo", f"A-guide-albedo-{name}")])


TEXTURED = "decal-textured"
QUAD = ("--debug-decals-corrupt", "quad-derivatives")
QUAD_NAMES = ("G-guide-albedo-quad", "G-guide-material-quad", "G-shadow-position")


def textured_runs(scene, tag="G", extras=()):
    """guide-albedo (snapping the exported reference), guide-material and shadow-position (the plane of every pixel)."""
    return [signal_run(tag, scene, signal, extras, snap=signal == "guide-albedo")
            for signal in ("guide-albedo", "guide-material", "shadow-position")]


def add_textured_rigs(rigs):
    """`names` of a dec5 or alpha-edge case: the guide-albedo, guide-material and shadow-position runs its reference reads."""
    names = ("G-guide-albedo", "G-guide-material", "G-shadow-position")
    plain = signal_run("G", TEXTURED, "guide-albedo")
    rigs["textured"] = rig("R", textured_runs(TEXTURED), "dec5", ["quad-derivatives"], names=names)
    rigs["textured-mirrored"] = rig("R", textured_runs("decal-textured-mirrored"), "dec5", names=names)
    rigs["textured-clustered"] = rig("R", [plain, signal_run("C", "decal-textured-clustered", "guide-albedo")], "same-ulp",
                                     identical=[("G-guide-albedo", "C-guide-albedo")], modes={"C-guide-albedo": "C"})
    rigs["textured-apple9"] = rig(
        "R", textured_runs(TEXTURED, "A", APPLE9) + [plain, signal_run("G", TEXTURED, "guide-material")], "dec5",
        names=("A-guide-albedo", "A-guide-material", "A-shadow-position"),
        identical=[("A-guide-albedo", "G-guide-albedo"), ("A-guide-material", "G-guide-material")])
    for name, flag in (("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
        twin = f"G-guide-albedo-{name}"
        rigs[f"textured-{name}"] = rig("R", [plain, Run(twin, TEXTURED, "guide-albedo", extras=(flag,))], "same-ulp",
                                       identical=[("G-guide-albedo", twin)])
    rigs["textured-alpha-edge"] = rig(
        "R", textured_runs(TEXTURED) + [signal_run("W", TEXTURED + "-away", signal) for signal in ("guide-albedo", "guide-material")],
        "alpha-edge", names=names, pairs=[("G-guide-albedo", "W-guide-albedo"), ("G-guide-material", "W-guide-material")])
    rigs["textured-1x1-unlit"] = rig("U", [Run("A-hdr", "decal-textured-1x1-unlit", "hdr"),
                                           Run("B-hdr", "decal-equals-material-unlit-ref", "hdr")], "pair-px",
                                     pairs=equal_pairs(("hdr",)))
    signals = ("hdr",) + GUIDES
    rigs["textured-1x1-restir"] = rig(
        "R", [Run(f"{side}-{signal}", scene, signal) for signal in signals
              for side, scene in (("A", "decal-textured-1x1-restir"), ("B", "decal-equals-material-restir-ref"))], "pair-px",
        pairs=equal_pairs(signals))
    rigs["textured-unlit-temporal"] = rig("U", [Run("U-hdr", "decal-textured-unlit", "hdr"),
                                                Run("T-hdr", "decal-textured-unlit", "hdr", extras=TEMPORAL)], "temporal",
                                          pairs=[("U-hdr", "T-hdr")])


ATTACHED, ATTACHED_AWAY = "decal-attached", "decal-attached-away"
ATTACHED_UNLIT, ATTACHED_AWAY_UNLIT = "decal-attached-unlit", "decal-attached-away-unlit"
# (run tag, reference rig of tools/f16_reference.py; the scene is `decal-` + the rig)
ATTACHED_VARIANTS = (("AT", "attached"), ("AH", "attached-hier"), ("AM", "attached-mirrored"))
CHECKS = ("--debug-decals", "1")
NO_SLOT_TEST = ("--debug-decals-corrupt", "attach")
CREATION_ORDER = ("--debug-decals-corrupt", "order")
CLEAR_MASK = ("--debug-decals-corrupt", "mask")
LAST_PANEL_FRAME, ORPHAN_FRAME = 59, 70  # update 60 destroys the panel


def albedo_run(name, scene, **fields):
    return Run(name, scene, "guide-albedo", **fields)


def add_attached_rigs(rigs):
    """Decals attached to a moving panel and the draw order of overlapping ones.  A case of `attach` is (reference rig, guide-albedo run,
    parked run); of `attached-footprint`, (reference rig, guide-albedo run that snaps, shadow-position run or None)."""
    plain = [albedo_run(f"{tag}-guide-albedo", "decal-" + name, snap=True) for tag, name in ATTACHED_VARIANTS]
    rigs["attach"] = rig("R", plain + [albedo_run("AW-guide-albedo", ATTACHED_AWAY)], "attach", ["attach"],
                         cases=[(name, f"{tag}-guide-albedo", "AW-guide-albedo") for tag, name in ATTACHED_VARIANTS])
    orders = [albedo_run(f"OR-o{k}", f"decal-order-o{k}") for k in range(7)]
    rigs["order"] = rig("R", orders, "order", ["order"],
                        pairs=[(a.name, b.name) for a, b in itertools.combinations(orders, 2)])
    footprint = []
    for run in plain:
        footprint += [run, Run(run.name.replace("guide-albedo", "shadow-position"), run.scene, "shadow-position")]
    rigs["attached-footprint"] = rig(
        "R", footprint, "attached-footprint", ["box-scaled"],
        cases=[(name, f"{tag}-guide-albedo", f"{tag}-shadow-position") for tag, name in ATTACHED_VARIANTS])
    for name, tag, scene, reference, controls in (("order-footprint", "OF", "decal-order", "order", ["box-scaled"]),
                                                  ("order-swapped", "SW", "decal-order-swapped", "order-swapped", [])):
        runs = [albedo_run(f"{tag}-guide-albedo", scene, snap=True), Run(f"{tag}-guide-material", scene, "guide-material")]
        rigs[name] = rig("R", runs, "footprint", controls, reference=reference, sets=[(runs[0].name, runs[1].name)], away=None)
    signals = GUIDES + ("resolve-normal",)
    rigs["attached-outside"] = rig("R", outside_runs(ATTACHED, ATTACHED_AWAY, signals, "guide-albedo"), "outside", ["identity"],
                                   pairs=outside_pairs(signals), snap="FP-guide-albedo", reference="attached")
    rigs["attached-outside-unlit"] = rig("U", outside_runs(ATTACHED_UNLIT, ATTACHED_AWAY_UNLIT, ("hdr",), "hdr"), "outside",
                                         pairs=outside_pairs(("hdr",)), snap="FP-hdr", reference="attached")
    for name, scene in (("attached-orphan", "decal-attached-orphan"), ("attached-orphan-reuse", "decal-attached-orphan-reuse")):
        runs = []
        for signal in signals:
            snap = signal == "guide-albedo"
            runs += [Run(f"SU-{signal}", scene, signal, ORPHAN_FRAME, timing=True, snap=snap,
                         snap_frame=LAST_PANEL_FRAME if snap else None),
                     Run(f"TW-{signal}", ATTACHED_AWAY, signal, ORPHAN_FRAME, timing=True, snap=snap)]
        rigs[name] = rig("R", runs, "orphan", pairs=[(f"SU-{s}", f"TW-{s}", s) for s in signals])
    rigs["attached-rows"] = rig("R", [albedo_run("RW-attached", ATTACHED, extras=CHECKS),
                                      albedo_run("RW-hier", "decal-attached-hier", extras=CHECKS)], "rows", ["mask"])
    apple9 = [albedo_run("AT-guide-albedo", ATTACHED, snap=True), albedo_run("AT-guide-albedo-apple9", ATTACHED, extras=APPLE9),
              Run("AT-guide-material", ATTACHED, "guide-material"),
              Run("AT-guide-material-apple9", ATTACHED, "guide-material", extras=APPLE9),
              Run("U-hdr", ATTACHED_UNLIT, "hdr"), Run("U-hdr-apple9", ATTACHED_UNLIT, "hdr", extras=APPLE9)]
    rigs["attached-apple9"] = rig(
        "R", apple9, "attached-footprint", cases=[("attached", "AT-guide-albedo", None)], modes={"U-hdr": "U", "U-hdr-apple9": "U"},
        identical=[(f"{name}", f"{name}-apple9") for name in ("AT-guide-albedo", "AT-guide-material", "U-hdr")])
    for name, flag in (("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
        twin = f"AT-{name}"
        rigs[f"attached-{name}"] = rig("R", [albedo_run("AT-plain", ATTACHED, extras=CHECKS),
                                             albedo_run(twin, ATTACHED, extras=CHECKS + (flag,))], "rows",
                                       identical=[("AT-plain", twin)])
    signals = ("hdr", "reactive")
    rigs["attached-temporal"] = rig(
        "U", [Run(f"{side}-{signal}", scene, signal, extras=TEMPORAL) for signal in signals
              for side, scene in (("FP", ATTACHED_UNLIT), ("AW", ATTACHED_AWAY_UNLIT))], "publish", pairs=outside_pairs(signals))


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


def build_command(binary, outdir, run, mode):
    base = BASE.format(scene=run.scene).split()
    if run.timing:
        base = [token for token in base if token != "--no-gpu-timing"]
    command = [str(binary)] + f16_check.replace_options(base + MODES[mode].split(), list(run.extras))
    folder = pathlib.Path(outdir)
    command += ["--capture-linear", str(folder / f"{run.name}.pfm"), "--capture-linear-frame", str(run.frame),
                "--capture-linear-signal", run.signal]
    if run.snap:
        command += ["--export-reference", str(folder / f"{run.name}-snap"), "--export-reference-frame",
                    str(run.frame if run.snap_frame is None else run.snap_frame)]
    return command + ["--report", str(folder / f"{run.name}.json")]


def control_runs(rig, control):
    """The runs a control needs (only those)."""
    runs = {r.name: r for r in RIGS[rig]["runs"]}
    if control == "no-overflow":  # the meshlet runs against overflow runs served without DECALS
        signals = ("guide-normal",) if RIGS[rig]["judge"] == "dec6-normal" else ("guide-albedo", "guide-material")
        return ([runs[f"M-{signal}"] for signal in signals] +
                [runs[f"O-{signal}"]._replace(name=f"O-{signal}-noov", extras=OVERFLOW + NO_OVERFLOW) for signal in signals] +
                [run for run in runs.values() if run.signal == "shadow-position"])
    if control == "normal-lerp":
        return [signal_run("S", NORMAL_SPHERE, extras=NORMAL_LERP, snap=True)._replace(name="S-guide-normal-lerp"), runs["V-guide-normal"]]
    if control == "emission-guide":
        return [runs["E-guide-emission"]._replace(name="E-guide-emission-control", extras=EMISSION_CORRUPT), runs["F-guide-emission"]]
    if control == "quad-derivatives":
        return [runs[name.removesuffix("-quad")]._replace(name=name, extras=QUAD if name.endswith("-quad") else ()) for name in QUAD_NAMES]
    if control == "decals-off":  # A's hdr with the switch against B's
        return [runs["A-hdr"]._replace(name="A-hdr-off", extras=DECALS_OFF), runs["B-hdr"]]
    if control == "after-guides":
        return [runs["A-guide-albedo"]._replace(name="A-guide-albedo-corrupt", extras=CORRUPT), runs["B-guide-albedo"]]
    if control == "binning-no-marker":  # the binned run served without the marker, against the plain run: hdr only
        return [runs["BN-hdr"]._replace(name="BN-hdr-nomarker", env=((NO_MARKER, "1"),)), runs["GN-hdr"]]
    if control == "box-scaled":
        return [RIGS[rig]["runs"][0]]
    if control == "attach":
        return [runs["AT-guide-albedo"]._replace(name="AT-guide-albedo-corrupt", extras=NO_SLOT_TEST), runs["AW-guide-albedo"]]
    if control == "order":
        return [runs["OR-o0"]._replace(snap=True), runs["OR-o1"]._replace(name="OR-o1-corrupt", extras=CREATION_ORDER)]
    if control == "mask":
        return [runs["RW-attached"]._replace(name="RW-mask", extras=CHECKS + CLEAR_MASK)]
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


def child_environment(env=()):
    """os.environ without every PHOSPHOR_DIAGNOSTIC_* variable (a switch left in the orchestrator's shell must not reach a run), then the
    pairs of `env`."""
    environment = {name: value for name, value in os.environ.items() if not name.startswith(DIAGNOSTIC_PREFIX)}
    environment.update(dict(env))
    return environment


def start_renderer(name, command, log, timeout, env=()):
    """Runs one renderer process on a free GPU with its output in `log`: the return code, None on a timeout."""
    busy = gpu_lock.running_gpu_processes()
    if busy:
        raise InvalidRun(f"{name}: another GPU process is running ({', '.join(busy)})")
    with log.open("wb") as output:
        try:
            return subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, check=False,
                                  env=child_environment(env)).returncode
        except subprocess.TimeoutExpired:
            return None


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


def failed_check(tokens, text):
    """True when a self-check that `tokens` ask for printed FAIL: the renderer then exits 1."""
    if "--debug-lobe-guide" in tokens and any(isinstance(line, tuple) and line[5] == "FAIL" for line in lobe_guide_lines(text)):
        return True
    return "--debug-decals" in tokens and any(map(DECALS_FAIL_LINE.match, text.splitlines()))


def process_problems(tokens, returncode, text, report, cold=False):
    """Why a renderer process started with the options `tokens` is not valid evidence (empty list = valid).  `cold`: its pipelines compile
    during the run, so fallback draws are expected."""
    if returncode is None:
        return ["the renderer timed out"]
    if returncode < 0:
        return [f"killed by signal {-returncode}"]
    problem = exit_line_problem(returncode, text)
    problems = [problem] if problem else []
    if "--debug-meshlets-corrupt" in tokens:
        problems += f16_check.overflow_problems(returncode, text, report, frames())
    else:
        expected = int(failed_check(tokens, text))
        if returncode != expected:
            problems.append(f"return code {returncode}, expected {expected}")
    draws = f16_check.fallback_draws(text)
    if draws is None or (draws > 0 and not cold):
        problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if report is None:
        problems.append("no readable report json")
    elif "apple9" in tokens and "apple9" not in str((report.get("hardware") or {}).get("effective_capabilities", "")).lower():
        problems.append("hardware.effective_capabilities is not apple9")
    return problems


def run_problems(run, returncode, text, report, pfm_error):
    """Why a capture run is not valid evidence (empty list = valid)."""
    problems = process_problems(run.extras, returncode, text, report)
    if returncode is None or returncode < 0:
        return problems
    if "--debug-lobe-guide" in run.extras:
        problems += lobe_guide_problems(lobe_guide_lines(text))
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


def execute_run(binary, outdir, run, mode, deadline):
    """Runs the renderer once; returns the record (with `problems`) and the run's data (None when invalid)."""
    folder = pathlib.Path(outdir)
    command = build_command(binary, outdir, run, mode)
    record = {"name": run.name, "command": command, "returncode": None, "problems": [], "report": str(folder / f"{run.name}.json"),
              "env": dict(run.env)}
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise InvalidRun(f"{run.name}: the {BUDGET_SECONDS} s budget of the invocation is exhausted")
    shutil.rmtree(folder / f"{run.name}-snap", ignore_errors=True)  # the engine creates it itself
    for stale in (folder / f"{run.name}.pfm", folder / f"{run.name}.json"):
        stale.unlink(missing_ok=True)
    log = folder / f"{run.name}.log"
    record["returncode"] = start_renderer(run.name, command, log, min(RUN_TIMEOUT_SECONDS, remaining), run.env)
    text = log.read_text(errors="replace")
    report = read_report_file(record["report"])
    pfm_bytes = image = pfm_error = None
    if record["returncode"] is not None and record["returncode"] >= 0:
        try:
            pfm_bytes = (folder / f"{run.name}.pfm").read_bytes()
            image = read_pfm(pfm_bytes, *extent())
        except (OSError, ValueError) as error:
            pfm_error = f"{type(error).__name__}: {error}"
    record["problems"] = run_problems(run, record["returncode"], text, report, pfm_error)
    record["checks"] = report_check(report)
    if record["problems"]:
        return record, None
    return record, {"pfm": image, "pfm_bytes": pfm_bytes, "report": report, "log": text,
                    "snap": str(folder / f"{run.name}-snap") if run.snap else None}


# --- the judges ------------------------------------------------------------------------------------------------------------------------

def judge_pairs(spec, data, summary, reasons):
    limit = threshold("dec1", "px")
    for a, b, signal in spec["pairs"]:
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


def footprint_max_abs(name, rig_name, image, snapshot, reasons, scale=1.0):
    """The albedo of the run `name` over the panel footprint of an attached reference minus its band: the summary entry."""
    limit = threshold("dec2", "max_abs")
    reference = f16_reference.decal_reference(snapshot, rig_name, scale)
    roi = (np.asarray(reference["inside"]) != 0) & (np.asarray(reference["band"]) == 0)
    if not roi.any():
        raise InvalidRun(f"{rig_name}: no panel footprint pixel outside the band in the reference")
    per_channel = [float(v) for v in np.abs(image.astype(np.float64) - reference["albedo"])[roi].max(axis=0)]
    if not max(per_channel) <= limit:
        reasons.append(f"{name}: max abs {max(per_channel)} inside the panel footprint (at most {limit})")
    return {"roi_pixels": int(roi.sum()), "max_abs_per_channel": per_channel, "max_abs": max(per_channel), "scale": scale}


def judge_attached_footprint(spec, data, summary, reasons, scale=1.0):
    document = summary["attached_footprint"] = {}
    for rig_name, albedo, positions in spec["cases"]:
        snapshot = data[albedo]["snap"]
        entry = document[rig_name] = footprint_max_abs(albedo, rig_name, data[albedo]["pfm"], snapshot, reasons, scale)
        if positions:
            validation = f16_reference.decal_attached_validate(snapshot, rig_name, data[positions]["pfm"])
            entry["validation_a"], entry["validation_b"] = validation["validation_a"], validation["validation_b"]
            if not validation["ok"]:
                reasons.append(f"{albedo}: validation (a) / (b) failed ({validation['validation_a']}, {validation['validation_b']})")


# Validity of the DEC-8 mask and the margins of the attach and order controls: not gate thresholds, they can only fail a key.
DEC8_MIN_MASK_PIXELS = 500  # about 754 px expected
ATTACH_MARGIN = np.float32(0.3)  # f32(0.5) - f32(0.1) is expected
ORDER_MARGIN = np.float32(0.9) - np.float32(0.1)  # |f32(0.1) - f32(0.9)| meets it with equality


def foreign_mask(snapshot, rig_name):
    """The pixels of the post inside the decal box, without the band."""
    reference = f16_reference.decal_reference(snapshot, rig_name)
    mask = (np.asarray(reference["foreign"]) != 0) & (np.asarray(reference["band"]) == 0)
    if int(mask.sum()) < DEC8_MIN_MASK_PIXELS:
        raise InvalidRun(f"the DEC-8 mask of {rig_name} holds {int(mask.sum())} pixels, fewer than {DEC8_MIN_MASK_PIXELS}: the fixture "
                         "would not discriminate")
    return mask


def judge_attach(spec, data, summary, reasons):
    document = summary["attach"] = {}
    for rig_name, attached, away in spec["cases"]:
        mask = foreign_mask(data[attached]["snap"], rig_name)
        failed, bitwise, worst = bit_gate("dec8", data[attached]["pfm"], data[away]["pfm"], mask)
        document[rig_name] = {"mask_pixels": int(mask.sum()), "differing_pixels": bitwise, "worst_ulp": worst}
        if failed:
            reasons.append(f"{rig_name}: {bitwise} of {int(mask.sum())} post pixels inside the decal box differ from the -away scene "
                           f"(worst {worst} ULP)")


def moved_by(gate, a, b, mask, margin):
    """(discriminates, summary entry): the gate fails on `mask` and at least roi_min_fraction of it moves in channel 0 by `margin`."""
    failed, bitwise, worst = bit_gate(gate, a, b, mask)
    delta = np.abs(np.asarray(a, dtype=np.float32)[..., 0] - np.asarray(b, dtype=np.float32)[..., 0])
    at_margin = int((delta[mask] >= margin).sum())
    fraction, required = at_margin / int(mask.sum()), f16_check.THRESHOLDS["common"]["roi_min_fraction"]
    entry = {"mask_pixels": int(mask.sum()), "differing_pixels": bitwise, "worst_ulp": worst, "at_margin_pixels": at_margin,
             "at_margin_fraction": fraction, "margin": float(margin), "fraction_required": required}
    return bool(failed and fraction >= required), entry


def judge_region(region, spec, data, summary, reasons):
    """Each pair of `spec` is bit equal (dec3) over `region`."""
    if not region.any():
        raise InvalidRun("no pixel outside the footprint and its band")
    signals = {}
    for first, second, signal in spec["pairs"]:
        failed, bitwise, worst = bit_gate("dec3", data[first]["pfm"], data[second]["pfm"], region)
        signals[signal] = {"worst_ulp": worst, "bitwise_px": bitwise}
        if failed:
            reasons.append(f"{signal}: {first} and {second} differ outside the footprint (worst {worst} ULP, {bitwise} pixels)")
    summary["outside"] = {"roi_pixels": int(region.sum()), "signals": signals}


def dilate(mask):
    """3 x 3 dilation, the width of the reference band."""
    padded = np.pad(mask, 1)
    return np.logical_or.reduce([padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]] for dy in range(3) for dx in range(3)])


def judge_orphan(spec, data, summary, reasons):
    """The decal of a destroyed panel leaves no trace: outside the panel's old areas (frames 59 and 70) the image is the parked one."""
    areas = [np.asarray(f16_reference.decal_reference(data[run]["snap"], rig_name)["plane"]) == f16_reference.DECAL_SURFACE_PANEL
             for run, rig_name in (("SU-guide-albedo", "attached"), ("TW-guide-albedo", "attached-away"))]
    judge_region(~(dilate(areas[0]) | dilate(areas[1])), spec, data, summary, reasons)
    for name, _, _ in spec["pairs"]:
        report = data[name]["report"]
        rejected = report["decals"].get("rejected_last")
        if rejected != 1:
            reasons.append(f"{name}: decals.rejected_last is {rejected!r}, expected 1")
        if "Decal rows" in pass_names(report):
            reasons.append(f"{name}: 'Decal rows' is among the passes of a run without an attached row")


ROWS_LINE = re.compile(r"^DECALS rows frame (\d+) \| (PASS|FAIL) attached (\d+) mismatched \d+ rejected \d+ counter \d+\s*$")


def decal_line(line):
    """A `DECALS` log line as ("check", frame, verdict) or ("rows", frame, verdict, attached); any other text as itself."""
    if check := DECALS_LINE.match(line):
        return "check", int(check[1]), check[2] or "absent"
    if rows := ROWS_LINE.match(line):
        return "rows", int(rows[1]), rows[2], int(rows[3])
    return line


def judge_rows(spec, data, summary, reasons):
    """Every frame of every run logs a passing check followed by a passing rows line with its one attached decal."""
    wanted = [line for frame in range(frames()) for line in (("check", frame, "PASS"), ("rows", frame, "PASS", 1))]
    for run in spec["runs"]:
        found = [decal_line(line) for line in data[run.name]["log"].splitlines() if line.startswith("DECALS ")]
        if found != wanted:
            at = next((i for i, (a, b) in enumerate(zip(found, wanted)) if a != b), min(len(found), len(wanted)))
            reasons.append(f"{run.name}: DECALS line {at} is {found[at] if at < len(found) else 'missing'}, expected "
                           f"{wanted[at] if at < len(wanted) else 'no more lines'}")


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


def bit_gate(gate, a, b, region, key="ulp"):
    """(failed, bitwise pixels, worst ULP) of two captures over `region` against `gate`.`key`: bit for bit when the limit is 0."""
    limit = threshold(gate, key)
    bitwise = int(bit_differs(a, b)[region].sum())
    worst = int(ulp_distance(a, b)[region].max()) if region.any() else 0
    return ((bitwise != 0) if limit == 0 else (worst > limit)), bitwise, worst


def judge_outside(spec, data, summary, reasons):
    reference = f16_reference.decal_reference(data[spec["snap"]]["snap"], spec.get("reference", "footprint"))
    judge_region((np.asarray(reference["inside"]) == 0) & (np.asarray(reference["band"]) == 0), spec, data, summary, reasons)


# The roi must keep this share of the footprint outside its band (a fixture validity rule, not a gate threshold).
VOID_FRACTION = 0.9
RESOLVE_GUIDE_MAX_ABS = 2.0 ** -10  # the resolve normal is a half-float target
EMISSIVE = np.array([2.0, 1.0, 0.5])  # D1's emissive in the engine's emission scene
# the engine logs one of these once per run that sets the switch
NO_SLOT_TEST_LINE = "Decals: the attachment slot test is skipped (--debug-decals-corrupt attach, ticket 41)"
CREATION_ORDER_LINE = "Decals: the decal table is left in component creation order (--debug-decals-corrupt order, ticket 41)"
NORMAL_LERP_LINE = ("Decals: the guides kernel blends decal normals with the projector direction "
                    "(--debug-decals-corrupt normal-lerp, ticket 40)")
EMISSION_CORRUPT_LINE = ("Decals: the guides kernel adds the decal emission to the DI emission guide "
                         "(--debug-decals-corrupt emission-guide, ticket 40)")


def expect_line(data, name, line):
    seen = data[name]["log"].count(line)
    if seen != 1:
        raise InvalidRun(f"{name}: the engine's control line appears {seen} times in the log, expected once")


def nonzero(image):
    return (np.asarray(image) != 0).any(axis=2)


def degrees_between(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    cosine = (a * b).sum(axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def angle_numbers(angles):
    if not len(angles):
        return {"pixels": 0, "max": None, "mean": None, "p99": None}
    return {"pixels": int(len(angles)), "max": float(angles.max()), "mean": float(angles.mean()), "p99": float(np.percentile(angles, 99))}


def judge_normal_case(case, data, summary, reasons):
    rig_name, guide_run, away_run, resolve_run = case
    engine_run = resolve_run or guide_run
    limit = threshold("dec4", "degrees")
    snapshot = data[guide_run]["snap"]
    engine, away = data[engine_run]["pfm"], data[away_run]["pfm"]
    reference = f16_reference.decal_normal_reference(snapshot, rig_name, away)
    footprint = np.asarray(reference["inside"]) & nonzero(engine) & nonzero(away)
    band = np.asarray(reference["band"])
    if not footprint.any() or (footprint & ~band).sum() < VOID_FRACTION * footprint.sum():
        raise InvalidRun(f"{rig_name}: the footprint holds {int((footprint & ~band).sum())} of {int(footprint.sum())} valid pixels outside "
                         f"the band (void below {VOID_FRACTION:.0%})")
    roi = np.asarray(reference["roi"]) & nonzero(engine)
    if not roi.any():
        raise InvalidRun(f"{rig_name}: the roi is empty")
    angles = degrees_between(engine[roi], reference["normal"][roi])
    sphere = f16_reference.DECAL_NORMAL_RIGS[rig_name]["surface"] == "sphere"
    excluded = footprint & ~band & (np.asarray(reference["facing"]) < f16_reference.DECAL_NORMAL_FACING_MIN)
    document = {"roi": angle_numbers(angles), "footprint_pixels": int(footprint.sum()),
                "footprint_outside_band_pixels": int((footprint & ~band).sum()), "bound": limit,
                "facing_excluded_pixels": int(excluded.sum()) if sphere else 0}
    document["validation"] = f16_reference.decal_normal_validate(snapshot, rig_name, away)
    worst = document["roi"]["max"]
    if not worst <= limit:
        reasons.append(f"{engine_run}: {rig_name} normal max angle {worst} degrees over the roi (at most {limit})")
    if resolve_run is not None:
        guide = data[guide_run]["pfm"]
        both = roi & nonzero(guide)
        if not both.any():
            raise InvalidRun(f"{rig_name}: no roi pixel is non-zero in both the guide and the resolve capture")
        deviation = float(np.abs(guide.astype(np.float64) - engine.astype(np.float64))[both].max())
        document["guide_resolve_max_abs"] = {"value": deviation, "pixels": int(both.sum()), "bound": RESOLVE_GUIDE_MAX_ABS}
        if not deviation <= RESOLVE_GUIDE_MAX_ABS:
            reasons.append(f"{engine_run}: guide and resolve normal differ by {deviation} per component over the roi "
                           f"(at most {RESOLVE_GUIDE_MAX_ABS})")
    summary.setdefault("published", {}).setdefault("dec4", {})[engine_run + "@" + rig_name] = document


def judge_dec4(spec, data, summary, reasons):
    for case in spec["cases"]:
        judge_normal_case(case, data, summary, reasons)


def judge_normal_outside(spec, data, summary, reasons):
    counts = summary.setdefault("published", {}).setdefault("outside", {})
    for rig_name, pairs in spec["groups"]:
        surfaces = f16_reference.decal_normal_surfaces(data[pairs[0][0]]["snap"], rig_name)
        outside = ~np.asarray(surfaces["inside"]) & ~np.asarray(surfaces["band"])
        for a, b in pairs:
            region = outside & nonzero(data[a]["pfm"]) & nonzero(data[b]["pfm"])
            if not region.any():
                raise InvalidRun(f"{rig_name}: no pixel outside the footprint and its band is non-zero in both {a} and {b}")
            failed, bitwise, worst = bit_gate("dec3", data[a]["pfm"], data[b]["pfm"], region)
            counts[f"{a}=={b}"] = {"pixels": int(region.sum()), "differing": bitwise}
            if failed:
                reasons.append(f"{a} and {b}: {bitwise} pixels outside the footprint plus its band differ (worst {worst} ULP)")


WHOLE_GATES = {"whole": ("dec3", "ulp"), "guide-emission": ("dec7", "guide_emission_ulp"), "order": ("dec9", "ulp")}


def judge_whole_image(spec, data, summary, reasons):
    """Each pair over the whole image."""
    gate, key = WHOLE_GATES[spec["judge"]]
    counts = summary.setdefault("published", {}).setdefault(spec["judge"], {})
    for a, b in spec["pairs"]:
        image = data[a]["pfm"]
        failed, bitwise, worst = bit_gate(gate, image, data[b]["pfm"], np.ones(image.shape[:2], dtype=bool), key)
        counts[f"{a}=={b}"] = {"differing": bitwise}
        if failed:
            reasons.append(f"{a} and {b}: {bitwise} pixels differ on the whole image (worst {worst} ULP)")


def emission_masks(snapshot):
    """(D1 minus the band, outside every footprint and band) of the footprint reference: D1 is bit 0 of `inside`."""
    reference = f16_reference.decal_reference(snapshot, "footprint")
    inside = np.asarray(reference["inside"]).astype(np.int64)
    band = np.asarray(reference["band"]) != 0
    d1 = ((inside & 1) != 0) & ~band
    if not d1.any():
        raise InvalidRun("decal D1 has no judged pixel outside the band")
    return d1, (inside == 0) & ~band


def difference(data, a, b):
    return data[a]["pfm"].astype(np.float64) - data[b]["pfm"].astype(np.float64)


def d1_numbers(delta, d1):
    deviation = np.abs(delta - EMISSIVE)[d1]
    return {"pixels": int(d1.sum()), "max_abs": float(deviation.max()), "mean_abs": float(deviation.mean())}


def check_emissive(document, limit, a, b, reasons):
    document["bound"] = limit
    if not document["max_abs"] <= limit:
        reasons.append(f"{a} - {b}: D1 differs from the emissive (2, 1, 0.5) by {document['max_abs']} (at most {limit})")


def judge_emission(spec, data, summary, reasons):
    (a, b), = spec["pairs"]
    d1, outside = emission_masks(data[a]["snap"])
    document = d1_numbers(difference(data, a, b), d1)
    check_emissive(document, threshold("dec7", "max_abs"), a, b, reasons)
    failed, bitwise, worst = bit_gate("dec7", data[a]["pfm"], data[b]["pfm"], outside, "outside_ulp")
    document["outside_pixels"], document["outside_differing"] = int(outside.sum()), bitwise
    document["outside_bound"] = threshold("dec7", "outside_ulp")
    summary.setdefault("published", {})["e1"] = document
    if failed:
        reasons.append(f"{a} and {b}: {bitwise} pixels outside every footprint differ (worst {worst} ULP)")
    for name in spec.get("unapplied", ()):
        value = data[name]["report"]["decals"].get("unapplied_overflow_frames_total")
        if value != 0:
            reasons.append(f"{name}: decals.unapplied_overflow_frames_total is {value!r}, expected 0 (decorated overflow sites)")


def judge_emission_ssr(spec, data, summary, reasons):
    (a, b), = spec["pairs"]
    d1 = emission_masks(data[a]["snap"])[0]
    document = d1_numbers(difference(data, a, b), d1)
    check_emissive(document, threshold("dec7", "max_abs_ssr"), a, b, reasons)
    summary.setdefault("published", {})["e3"] = document


def judge_unlit(spec, data, summary, reasons):
    d1, outside = emission_masks(data[spec["pairs"][0][0]]["snap"])
    for a, b in spec["pairs"]:
        document = d1_numbers(difference(data, a, b), d1)
        document["outside_differing"] = int((bit_differs(data[a]["pfm"], data[b]["pfm"]) & outside).sum())
        summary.setdefault("published", {}).setdefault("unlit", {})[f"{a}-{b}"] = document


def judge_fog(spec, data, summary, reasons):
    (a, b), = spec["pairs"]
    d1 = emission_masks(data[a]["snap"])[0]
    ratio = (difference(data, a, b) / EMISSIVE)[d1]
    summary.setdefault("published", {})["fog"] = {"pixels": int(d1.sum()), "min": ratio.min(axis=0), "mean": ratio.mean(axis=0),
                                                  "max": ratio.max(axis=0)}


# Fixture validity rules of the textured reference, not gate thresholds.
NO_PLANE_MAX_FRACTION = 0.001  # valid pixels on no plane the reference models
ROI_MIN_FRACTION = 0.9
FLOOR_FRACTION = 0.05  # the floor of the relative error, as a share of the roi mean
D0_MAGNIFIED_LOD = -0.5  # trilinear filtering then reads level 0 only
D0_MAGNIFIED_MIN_PX = 40000  # decal D0 has 50 734 such pixels with a non-zero alpha tap at mip scale 1
D0_VALIDATION_P99 = 0.005
QUAD_LINE = ("Decals: the guides kernel applies decals with 2x2-quad UV differences (--debug-decals-corrupt quad-derivatives, "
             "ticket 39)")


def p99(values):
    return float(np.percentile(values, 99)) if len(values) else None


def reference_context(names, data):
    """The reference of the snapping guide-albedo run with the planes of the position capture, and the validity rules of the fixture."""
    albedo_run, _, position_run = names
    try:
        mip_scale = 2.0 ** float(data[albedo_run]["report"]["rendering"]["mip_bias_last"])
    except (KeyError, TypeError, ValueError) as error:
        raise InvalidRun(f"{albedo_run}: the report has no rendering.mip_bias_last ({type(error).__name__})") from error
    albedo = data[albedo_run]["pfm"]
    valid = nonzero(albedo)
    snap = data[albedo_run]["snap"]
    reference = f16_reference.decal_textured_reference(snap, data[position_run]["pfm"], valid, "textured", mip_scale)
    plane = np.asarray(reference["plane"]).astype(np.int64)
    no_plane = int((valid & (plane < 0)).sum())
    if not valid.any() or no_plane > NO_PLANE_MAX_FRACTION * valid.sum():
        raise InvalidRun(f"{no_plane} of {int(valid.sum())} valid pixels have no plane (at most {NO_PLANE_MAX_FRACTION:.1%}): the position "
                         "capture shows a surface the reference does not model")
    return {"albedo": albedo, "valid": valid, "snap": snap, "mip_scale": mip_scale, "plane": plane, "no_plane": no_plane,
            "inside": np.asarray(reference["inside"]).astype(np.int64), "band": np.asarray(reference["band"]) != 0,
            "edge": np.asarray(reference["edge"]) != 0, "alpha_zero": np.asarray(reference["alpha_zero"]) != 0,
            "lod0": np.asarray(reference["lod0"]), "ref_albedo": reference["albedo"], "ref_material": reference["material"]}


def judge_dec5(spec, data, summary, reasons, control=False):
    """The control is decided by the depth edges of the roi alone, on a baseline that passes validation (a)."""
    names = spec["names"]
    limit = threshold("dec5", "p99")
    ctx = reference_context(names, data)
    footprint = ctx["valid"] & (ctx["plane"] >= 0) & (ctx["inside"] != 0)
    if not footprint.any():
        raise InvalidRun("no footprint pixel in the reference")
    roi = footprint & ~ctx["band"]
    if roi.sum() < ROI_MIN_FRACTION * footprint.sum():
        raise InvalidRun(f"the ROI holds {int(roi.sum())} of {int(footprint.sum())} footprint pixels (void below {ROI_MIN_FRACTION:.0%})")
    albedo = ctx["albedo"]
    error, floor = f16_reference.relative_error(albedo, ctx["ref_albedo"], roi, FLOOR_FRACTION)
    edge_in_roi = ctx["edge"][roi]
    document = summary["dec5"] = {
        "mip_scale": ctx["mip_scale"], "footprint_pixels": int(footprint.sum()), "roi_pixels": int(roi.sum()),
        "excluded_fraction": float(1.0 - roi.sum() / footprint.sum()), "no_plane": ctx["no_plane"], "floor": floor, "p99": p99(error),
        "bound": limit, "roi_edge_pixels": int(edge_in_roi.sum()), "p99_edge": p99(error[edge_in_roi])}
    material = data[names[1]]["pfm"]
    document["material_p99"] = []
    for channel in range(3):
        channel_error, _ = f16_reference.relative_error(np.repeat(material[..., channel:channel + 1], 3, axis=2),
                                                        np.repeat(ctx["ref_material"][..., channel:channel + 1], 3, axis=2), roi,
                                                        FLOOR_FRACTION)
        document["material_p99"].append(p99(channel_error))
    # validation (a): decal D0's magnified set
    first_decal = (ctx["inside"] & 1) != 0
    magnified = roi & first_decal & (ctx["lod0"] <= D0_MAGNIFIED_LOD) & ~ctx["alpha_zero"]
    lods = ctx["lod0"][footprint & first_decal]
    document["validation_a"] = {"pixels": int(magnified.sum()), "min_pixels": D0_MAGNIFIED_MIN_PX,
                                "d0_pixels": int((footprint & first_decal).sum()),
                                "max_lod0": float(np.nanmax(lods)) if lods.size and not np.isnan(lods).all() else None,
                                "p99": None, "bound": D0_VALIDATION_P99, "ok": False}
    if magnified.sum() < D0_MAGNIFIED_MIN_PX:
        raise InvalidRun(f"validation (a): {int(magnified.sum())} magnified pixels of decal D0 (at least {D0_MAGNIFIED_MIN_PX}): the "
                         "fixture is not magnified")
    magnified_error, _ = f16_reference.relative_error(albedo, ctx["ref_albedo"], magnified, FLOOR_FRACTION)
    document["validation_a"]["p99"] = p99(magnified_error)
    document["validation_a"]["ok"] = bool(p99(magnified_error) <= D0_VALIDATION_P99)
    validation_c = document["validation_c"] = f16_reference.decal_textured_validate(ctx["snap"], ctx["mip_scale"])
    if not validation_c["ok"]:
        raise InvalidRun(f"validation (c): the analytic LOD {validation_c['lod_centre']} and its finite differences "
                         f"{validation_c['lod_hand']} disagree")
    if control:
        if not document["validation_a"]["ok"]:
            raise InvalidRun(f"control: validation (a) fails (p99 {p99(magnified_error)} over D0's magnified set, at most "
                             f"{D0_VALIDATION_P99}): the baseline is broken")
        if not (roi & ctx["edge"]).any():
            raise InvalidRun("control: ROI and ROI_edge have no common pixel")
        document["p99_roi_edge_control"] = p99(error[edge_in_roi])
        if not document["p99_roi_edge_control"] <= limit:
            reasons.append(f"p99 of e over ROI and ROI_edge is {document['p99_roi_edge_control']} (at most {limit})")
        return
    if not document["p99"] <= limit:
        reasons.append(f"guide-albedo: p99 of e {document['p99']} over the ROI (at most {limit})")
    if not document["validation_a"]["ok"]:
        reasons.append(f"validation (a): p99 of e {document['validation_a']['p99']} over D0's magnified set (at most {D0_VALIDATION_P99})")


def judge_alpha_edge(spec, data, summary, reasons):
    ctx = reference_context(spec["names"], data)
    zero = ctx["alpha_zero"] & (ctx["plane"] >= 0)
    document = summary["alpha_edge"] = {"alpha_zero_pixels": int(zero.sum()), "differing": {}}
    if not zero.any():
        raise InvalidRun("no pixel whose texture footprint has alpha 0 in the reference")
    for base, away in spec["pairs"]:
        count = int((bit_differs(data[base]["pfm"], data[away]["pfm"]) & zero).sum())
        document["differing"][base] = count
        if count:
            reasons.append(f"{base} and {away} differ bitwise at {count} pixels whose texture footprint has alpha 0")


def judge_temporal(spec, data, summary, reasons):
    (off, on), = spec["pairs"]
    a, b = data[off]["pfm"].astype(np.float64), data[on]["pfm"].astype(np.float64)
    both = nonzero(a) & nonzero(b)
    summary["temporal"] = {"mean_abs": float(np.abs(a - b)[both].mean()) if both.any() else None, "pixels": int(both.sum()),
                           "mip_bias_last": {name: ((data[name]["report"] or {}).get("rendering") or {}).get("mip_bias_last")
                                             for name in (off, on)}}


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


# --- DEC-6: the meshlet path against the forced indexed overflow ------------------------------------------------------------------------

CAPTURE_BAND_STEP = 1e-3  # a 3 x 3 window whose guide-albedo spread exceeds this is band (piecewise-constant decals)
OVERFLOW_HDR_MEAN_ABS = 2e-3  # the overflow acceptance of the lighting scripts, not a threshold of tools/f16_thresholds.json
TEXTURED_CHANNELS = {"guide-albedo": ("r", "g", "b"), "guide-material": ("roughness", "metallic", "occlusion")}


def capture_band(image):
    """The 3 x 3 neighbourhood (edge-padded) of a guide-albedo holds a channel spread above CAPTURE_BAND_STEP or a validity change."""
    image = np.asarray(image, dtype=np.float64)
    valid = nonzero(image)
    height, width = valid.shape
    padded, padded_valid = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge"), np.pad(valid, 1, mode="edge")
    low, high, band = image.copy(), image.copy(), np.zeros(valid.shape, dtype=bool)
    for dy, dx in itertools.product(range(3), repeat=2):
        shifted = padded[dy:dy + height, dx:dx + width]
        low, high = np.minimum(low, shifted), np.maximum(high, shifted)
        band |= padded_valid[dy:dy + height, dx:dx + width] != valid
    return band | ((high - low).max(axis=2) > CAPTURE_BAND_STEP)


def dec6_roi(spec, data):
    """The masks of a dec6 case: the pixels valid in both captures of its albedo pair (hdr when unlit) outside the capture band and the
    reference's band, plus each footprint of the reference."""
    masks = f16_reference.decal_reference(data[spec["snap"]]["snap"], spec["reference"]) if spec["reference"] else None
    signal = "hdr" if spec["mode"] == "U" else "guide-albedo"
    meshlet, forced = next((a, b) for a, b, found in spec["pairs"] if found == signal)
    in_m, in_o = nonzero(data[meshlet]["pfm"]), nonzero(data[forced]["pfm"])
    if spec["mode"] == "U":
        plane = np.asarray(masks["plane"]) >= 0
        valid, only_one = plane & in_m & in_o, (in_m ^ in_o) & plane
        band = np.asarray(masks["band"]) != 0
    else:
        valid, only_one = in_m & in_o, in_m ^ in_o
        band = capture_band(data[meshlet]["pfm"])
        if masks is not None:
            band = band | (np.asarray(masks["band"]) != 0)
    region = valid & ~band
    if not valid.any() or region.sum() < VOID_FRACTION * valid.sum():
        raise InvalidRun(f"the ROI holds {int(region.sum())} of {int(valid.sum())} valid pixels (void below {VOID_FRACTION:.0%})")
    footprints = []
    if masks is not None:
        inside = np.asarray(masks["inside"]).astype(np.int64)
        footprints = [region & (((inside >> bit) & 1) != 0) for bit in range(int(inside.max()).bit_length())]
    return {"valid": valid, "band": band, "roi": region, "only_one": int(only_one.sum()), "footprints": footprints}


def abs_difference(a, b, region):
    return np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))[region]


def angles_over(a, b, region):
    """Max and mean angle in degrees between the two normals over `region` where both are written (None when none is)."""
    use = region & nonzero(a) & nonzero(b)
    found = angle_numbers(degrees_between(a[use], b[use]))
    return {"max_angle_degrees": found["max"], "mean_angle_degrees": found["mean"]}


def published_difference(signal, a, b, region):
    """The numbers of a signal that is reported, never judged."""
    if signal in ("guide-normal", "resolve-normal"):
        return angles_over(a, b, region)
    entry = {"max_abs": float(abs_difference(a, b, region).max()) if region.any() else 0.0}
    if signal == "reactive":
        entry["bitwise_px"] = int((bit_differs(a, b) & region).sum())
    return entry


def check_unapplied(spec, data, reasons):
    """A forced overflow run that is served DECALS leaves no overflow frame unapplied."""
    for run in spec["runs"]:
        if "--debug-meshlets-corrupt" in run.extras and NO_OVERFLOW[1] not in run.extras:
            found = data[run.name]["report"]["decals"].get("unapplied_overflow_frames_total")
            if found != 0:
                reasons.append(f"{run.name}: decals.unapplied_overflow_frames_total is {found!r}, expected 0")


def judge_dec6(spec, data, summary, reasons):
    limit, judged = threshold("dec6", "constant_max_abs"), spec["judged"]
    masks = dec6_roi(spec, data)
    region = masks["roi"]
    summary["roi"] = {"valid": int(masks["valid"].sum()), "band": int(masks["band"].sum()), "roi": int(region.sum()),
                      "only_one": masks["only_one"], "footprints": [int(f.sum()) for f in masks["footprints"]]}
    for meshlet, forced, signal in spec["pairs"]:
        a, b = data[meshlet]["pfm"], data[forced]["pfm"]
        if signal == "guide-albedo":
            worst = float(abs_difference(a, b, region).max())
            entry = {"max_abs": worst, "judged": judged == "dec6", "bound": limit}
            if spec.get("control") and masks["footprints"]:
                entry["footprints_max_abs"] = [float(abs_difference(a, b, f).max()) if f.any() else 0.0 for f in masks["footprints"]]
            if judged == "dec6" and not worst <= limit:
                reasons.append(f"{forced}: guide-albedo max abs {worst} inside the ROI (at most {limit})")
        elif signal == "guide-material":
            per_channel = [float(v) for v in abs_difference(a, b, region).max(axis=0)]
            channels = {"dec6": (0,), "material": (1, 2), "hdr": ()}[judged]
            entry = {"max_abs_per_channel": per_channel, "judged_channels": list(channels), "bound": limit}
            reasons += [f"{forced}: guide-material channel {c} max abs {per_channel[c]} inside the ROI (at most {limit})"
                        for c in channels if not per_channel[c] <= limit]
        elif signal == "hdr" and judged == "hdr":
            entry = {"mean_abs": {}, "bound": OVERFLOW_HDR_MEAN_ABS}
            for label, area in [("roi", region)] + [(f"footprint-{k}", f) for k, f in enumerate(masks["footprints"])]:
                if not area.any():
                    raise InvalidRun(f"hdr: the {label} holds no ROI pixel")
                mean = entry["mean_abs"][label] = float(abs_difference(a, b, area).mean())
                if not mean <= OVERFLOW_HDR_MEAN_ABS:
                    reasons.append(f"{forced}: hdr mean abs {mean} over the {label} (at most {OVERFLOW_HDR_MEAN_ABS})")
        else:
            entry = published_difference(signal, a, b, region)
        summary["signals"][signal] = entry
    judge_lobe_guide(spec, data, summary, reasons)
    check_unapplied(spec, data, reasons)


def judge_dec6_textured(spec, data, summary, reasons):
    """Decal k is judged over its footprint in the textured reference (from the position run) where both albedos are written; the numbers with
    the box band removed are published only.  No capture band: the textured interiors would all fall in it."""
    limit = threshold("dec6", "textured_mean_abs")
    meshlet, forced = next((a, b) for a, b, signal in spec["pairs"] if signal == "guide-albedo")
    try:
        mip_scale = 2.0 ** float(data[meshlet]["report"]["rendering"]["mip_bias_last"])
    except (KeyError, TypeError, ValueError) as error:
        raise InvalidRun(f"{meshlet}: the report has no rendering.mip_bias_last ({type(error).__name__})") from error
    shadow = data[spec["snap"]]
    valid = nonzero(data[meshlet]["pfm"])
    reference = f16_reference.decal_textured_reference(shadow["snap"], shadow["pfm"], valid, "textured", mip_scale)
    inside = np.asarray(reference["inside"]).astype(np.int64)
    band = np.asarray(reference["band"]) != 0
    whole = (np.asarray(reference["plane"]) >= 0) & (inside != 0) & valid
    written = whole & nonzero(data[forced]["pfm"])
    footprints = [written & (((inside >> bit) & 1) != 0) for bit in range(int(inside.max()).bit_length())]
    union = np.logical_or.reduce(footprints + [np.zeros(whole.shape, dtype=bool)])
    if not whole.any() or union.sum() < VOID_FRACTION * whole.sum():
        raise InvalidRun(f"the judged footprints hold {int(union.sum())} of {int(whole.sum())} footprint pixels (void below {VOID_FRACTION:.0%})")
    for bit, region in enumerate(footprints):
        if not region.any():
            raise InvalidRun(f"decal {bit} has no judged pixel")
    summary["roi"] = {"footprint": int(whole.sum()), "union": int(union.sum()), "footprints": [int(r.sum()) for r in footprints]}
    regions = [(f"footprint-{bit}", region) for bit, region in enumerate(footprints)] + [("union", union)]
    for m_name, o_name, signal in spec["pairs"]:
        a, b = data[m_name]["pfm"], data[o_name]["pfm"]
        if signal not in TEXTURED_CHANNELS:
            summary["signals"][signal] = published_difference(signal, a, b, union)
            continue
        entry = summary["signals"][signal] = {"mean_abs": {}, "mean_abs_band_removed": {}, "bound": limit, "judged": True}
        for channel, name in enumerate(TEXTURED_CHANNELS[signal]):
            means, trimmed_means = entry["mean_abs"].setdefault(name, {}), entry["mean_abs_band_removed"].setdefault(name, {})
            for label, region in regions:
                mean = means[label] = float(abs_difference(a[..., channel], b[..., channel], region).mean())
                trimmed = region & ~band
                trimmed_means[label] = float(abs_difference(a[..., channel], b[..., channel], trimmed).mean()) if trimmed.any() else None
                if not mean <= limit:
                    reasons.append(f"{o_name}: {signal} {name} mean abs {mean} over the {label} (at most {limit})")
    check_unapplied(spec, data, reasons)


def judge_dec6_normal(spec, data, summary, reasons):
    """The guide normal over the footprint outside its band; the sphere also publishes the pixels that face the projector."""
    limit = threshold("dec6", "normal_degrees")
    surfaces = f16_reference.decal_normal_surfaces(data[spec["snap"]]["snap"], spec["reference"])
    meshlet, forced = next((a, b) for a, b, signal in spec["pairs"] if signal == "guide-normal")
    footprint = (np.asarray(surfaces["inside"]) != 0) & nonzero(data[meshlet]["pfm"]) & nonzero(data[forced]["pfm"])
    band = np.asarray(surfaces["band"]) != 0
    region = footprint & ~band
    if not footprint.any() or region.sum() < VOID_FRACTION * footprint.sum():
        raise InvalidRun(f"the ROI holds {int(region.sum())} of {int(footprint.sum())} footprint pixels valid in both captures "
                         f"(void below {VOID_FRACTION:.0%})")
    summary["roi"] = {"footprint": int(footprint.sum()), "roi": int(region.sum()), "band": int((footprint & band).sum())}
    for m_name, o_name, signal in spec["pairs"]:
        a, b = data[m_name]["pfm"], data[o_name]["pfm"]
        if signal != "guide-normal":
            summary["signals"][signal] = published_difference(signal, a, b, region)
            continue
        entry = summary["signals"][signal] = dict(angles_over(a, b, region), judged=True, bound=limit)
        if spec["reference"] == "normal-sphere":
            facing = region & (np.asarray(surfaces["facing"]) >= f16_reference.DECAL_NORMAL_FACING_MIN)
            entry["facing_subset_max_angle_degrees"] = angles_over(a, b, facing)["max_angle_degrees"]
        worst = entry["max_angle_degrees"]
        if not worst <= limit:
            reasons.append(f"{o_name}: guide-normal max angle {worst} degrees inside the ROI (at most {limit})")
    check_unapplied(spec, data, reasons)


def judge_overflow_pair(spec, data, summary, reasons):
    judge_pairs(spec, data, summary, reasons)
    check_unapplied(spec, data, reasons)


def judge_binning(spec, data, summary, reasons):
    check_binning(spec["runs"], data)
    judge_pairs(spec, data, summary, reasons)


# `appear` and `same-ulp` have no judge of their own: check_identical is their gate
JUDGES = {"pair-px": judge_pairs, "publish": judge_pairs, "binning": judge_binning, "lobe-guide": judge_lobe_guide,
          "footprint": judge_footprint, "outside": judge_outside, "inactive": judge_inactive, "overflow": judge_overflow,
          "appear": None, "same-ulp": None, "dec4": judge_dec4, "dec4-resolve": judge_dec4, "normal-outside": judge_normal_outside,
          "whole": judge_whole_image, "guide-emission": judge_whole_image, "emission": judge_emission, "emission-ssr": judge_emission_ssr,
          "unlit": judge_unlit, "fog": judge_fog, "dec5": judge_dec5, "alpha-edge": judge_alpha_edge, "temporal": judge_temporal,
          "attach": judge_attach, "order": judge_whole_image, "attached-footprint": judge_attached_footprint, "orphan": judge_orphan,
          "rows": judge_rows, "dec6": judge_dec6, "dec6-textured": judge_dec6_textured, "dec6-normal": judge_dec6_normal,
          "overflow-pair": judge_overflow_pair}


def judge(rig, data, summary):
    spec = RIGS[rig]
    reasons = []
    if JUDGES[spec["judge"]]:
        JUDGES[spec["judge"]](spec, data, summary, reasons)
    check_identical(spec, data, summary, reasons)
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def judge_control(rig, control, runs, data, summary):
    reasons = []
    if control == "no-overflow":
        forced = [run for run in runs if run.name.endswith("-noov")]
        for run in forced:
            checks = summary["report_checks"][run.name]
            if checks["unapplied_overflow_frames_total"] != checks["overflow_frames"]:
                raise InvalidRun(f"{run.name}: the no-overflow switch did not act (decals.unapplied_overflow_frames_total "
                                 f"{checks['unapplied_overflow_frames_total']!r}, meshlets.overflow_frames {checks['overflow_frames']!r})")
        pairs = [(f"M-{run.signal}", run.name, run.signal) for run in forced]
        spec = dict(RIGS[rig], runs=runs, pairs=pairs, control=True)
        JUDGES[spec["judge"]](spec, data, summary, reasons)
        discriminates = bool(reasons)
    elif control in ("decals-off", "after-guides", "binning-no-marker"):
        if control == "binning-no-marker":
            check_binning(runs, data)  # the binned path must have run in both
        first, second = runs
        result = compare_pair(data[first.name]["pfm"], data[second.name]["pfm"], first.signal)
        summary["pairs"][first.signal] = result
        discriminates = result["px8"] > threshold("dec1", "px")
    elif control == "box-scaled":
        # max abs only: the scaled reference is self-consistent, so the validations cannot discriminate here
        if RIGS[rig]["judge"] == "attached-footprint":
            rig_name, albedo, _ = RIGS[rig]["cases"][0]
            judge_attached_footprint({"cases": [(rig_name, albedo, None)]}, data, summary, reasons, scale=BOX_SCALE_CONTROL)
        else:
            judge_footprint({"reference": RIGS[rig]["reference"], "sets": [(runs[0].name, None)], "away": None}, data, summary,
                            reasons, scale=BOX_SCALE_CONTROL, control=True)
        discriminates = bool(reasons)
    elif control == "attach":
        expect_line(data, runs[0].name, NO_SLOT_TEST_LINE)
        mask = foreign_mask(data[runs[0].name]["snap"], "attached")
        discriminates, summary["control"] = moved_by("dec8", data[runs[0].name]["pfm"], data[runs[1].name]["pfm"], mask, ATTACH_MARGIN)
    elif control == "order":
        expect_line(data, runs[1].name, CREATION_ORDER_LINE)
        reference = f16_reference.decal_reference(data[runs[0].name]["snap"], "order")
        mask = (np.asarray(reference["inside"]) == 0b011) & (np.asarray(reference["band"]) == 0)
        if not mask.any():
            raise InvalidRun("the A and B overlap outside C is empty in the reference of decal-order-o0")
        discriminates, summary["control"] = moved_by("dec9", data[runs[1].name]["pfm"], data[runs[0].name]["pfm"], mask, ORDER_MARGIN)
    elif control == "mask":
        discriminates = any(line["verdict"] == "FAIL" for line in parse_decals(data[runs[0].name]["log"]))
    elif control == "normal-lerp":
        expect_line(data, runs[0].name, NORMAL_LERP_LINE)
        judge_normal_case(("normal-sphere", runs[0].name, runs[1].name, None), data, summary, reasons)
        discriminates = bool(reasons)
    elif control == "emission-guide":
        expect_line(data, runs[0].name, EMISSION_CORRUPT_LINE)
        judge_whole_image({"judge": "guide-emission", "pairs": [(runs[0].name, runs[1].name)]}, data, summary, reasons)
        discriminates = bool(reasons)
    elif control == "quad-derivatives":
        for run in runs[:2]:
            expect_line(data, run.name, QUAD_LINE)
        judge_dec5({"names": QUAD_NAMES}, data, summary, reasons, control=True)
        discriminates = bool(reasons)
    else:  # identity: the comparison over the whole image (footprint and band included) must fail
        first, second = runs
        judge_whole_image({"judge": "whole", "pairs": [(first.name, second.name)]}, data, summary, reasons)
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
        record, run_data = execute_run(binary, outdir, run, spec.get("modes", {}).get(run.name, spec["mode"]), deadline)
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


def run_tile_case(binary, outdir, name, control, summary):
    case = TILE_CASES[name]
    command = build_tile_command(binary, outdir, name, control)
    record = {"command": command, "returncode": None}
    summary["runs"].append(record)
    log = pathlib.Path(outdir) / "engine.log"
    record["returncode"] = start_renderer(name, command, log, TILE_TIMEOUT_SECONDS)
    text = log.read_text(errors="replace")
    report = read_report_file(pathlib.Path(outdir) / "report.json")
    lines = parse_decals(text)
    summary.update(tile_metrics(lines, report or {}, f16_check.fallback_draws(text)))
    problems = process_problems(command, record["returncode"], text, report, case.cold)
    if problems:
        raise InvalidRun("; ".join(problems))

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
    return {"report_checks": {}, "pairs": {}, "identical": {}, "footprint": None, "outside": None, "lobe_guide": {}, "signals": {}, "roi": None}


def main(argv=None):
    return run_tool(argv, usage=USAGE, label="decal case", plan=table_plan(CASES, CONTROLS), run=run_case, fields=summary_fields)


if __name__ == "__main__":
    sys.exit(main())
