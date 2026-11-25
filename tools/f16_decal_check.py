#!/usr/bin/env python3
"""F16 ticket 38b1 (brief 38b3): the backend of the DEC-1 / DEC-2 / DEC-3 keys of tools/f16_keys/38b1.py (inert until step 3 of the brief)."""
from __future__ import annotations

import pathlib
import sys
import typing

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
USAGE = "usage: f16_decal_check.py BINARY OUTDIR RIG [--control NAME]"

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
FOOTPRINT, AWAY = "decal-footprint", "decal-footprint-away"
FOOTPRINT_UNLIT, AWAY_UNLIT = "decal-footprint-unlit", "decal-footprint-away-unlit"


class Run(typing.NamedTuple):
    """One renderer process: `name` (also the file stem under OUTDIR), the scene, the capture signal, the frame, extra options and
    whether it exports the reference snapshot (`--export-reference`)."""
    name: str
    scene: str
    signal: str
    frame: int = CAPTURE_FRAME
    extras: tuple = ()
    snap: bool = False


def equals_scene(kind, side):
    return f"decal-equals-material-{kind}" + ("-ref" if side == "B" else "")


def equal_runs(kind, signals, extras=(), tag=""):
    """A / B of every signal, A first: `A-<signal><tag>` and `B-<signal><tag>`."""
    return [Run(f"{side}-{signal}{tag}", equals_scene(kind, side), signal, extras=tuple(extras)) for signal in signals for side in "AB"]


def equal_pairs(signals, tag=""):
    return [(f"A-{signal}{tag}", f"B-{signal}{tag}", signal) for signal in signals]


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
    return [Run("T-hdr-inactive", FOOTPRINT_UNLIT, "hdr", extras=(flag,)), Run("T-hdr-off", FOOTPRINT_UNLIT, "hdr", extras=DECALS_OFF),
            Run("T-hdr", FOOTPRINT_UNLIT, "hdr")]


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
    rigs["overflow-undecorated"] = rig("R", [Run("FP-guide-albedo", FOOTPRINT, "guide-albedo", extras=OVERFLOW),
                                             Run("AW-guide-albedo", AWAY, "guide-albedo", extras=OVERFLOW)], "overflow",
                                       identical=[("FP-guide-albedo", "AW-guide-albedo")], overflow=True, subject="FP-guide-albedo")
    for name, flag in (("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
        rigs[name] = rig("R", [Run("FP-guide-albedo", FOOTPRINT, "guide-albedo"),
                               Run("FP-guide-albedo-" + name, FOOTPRINT, "guide-albedo", extras=(flag,))], "same-ulp",
                         identical=[("FP-guide-albedo", "FP-guide-albedo-" + name)])
    rigs["reactive-temporal"] = rig("U", [Run("FP-reactive", FOOTPRINT_UNLIT, "reactive", extras=TEMPORAL),
                                          Run("AW-reactive", AWAY_UNLIT, "reactive", extras=TEMPORAL)], "same-ulp",
                                    identical=[("FP-reactive", "AW-reactive")])
    return rigs


RIGS = build_rigs()
CONTROLS = {"decals-off": ("equal-unlit", "equal-clustered", "equal-restir"),
            "after-guides": ("equal-clustered", "equal-restir", "equal-ddgi", "equal-rtrefl"),
            "box-scaled": ("footprint",), "identity": ("outside-restir",)}


def main(argv=None):
    print("38b3: not written yet", file=sys.stderr)
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
