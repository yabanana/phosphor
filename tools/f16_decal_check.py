#!/usr/bin/env python3
"""F16 ticket 38b1 (brief 38b3): the backend of the DEC-1 / DEC-2 / DEC-3 keys of tools/f16_keys/38b1.py.

  uv run ... python -I tools/f16_decal_check.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_decal_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock.  It runs the renderer once per run of the rig's table
(RIGS below: scene, signal, frame, extras; every run captures a linear PFM and a report), then judges:
  pair-px    A / B scenes (`decal-equals-material-<m>` and `-ref`): the 8-bit sRGB images of each signal differ on at most dec1.px pixels
             (the bitwise count and the maximum ULP are published); `identical` PFMs (native against Apple9) are byte-identical
  publish    the same numbers, always met when the runs are valid
  footprint  max |engine - reference| over the footprint minus a one-pixel band <= dec2.max_abs on guide-albedo and guide-material, with the
             analytic reference (tools/f16_reference.py decal) built from the exported snapshot; validation (a) on the `-away` run (the
             reference's plane mask equals the engine's grey 0.5 outside the band), validation (b) = the lattice bound of the reference
  outside    footprint scene against the parked scene outside footprint plus band: at most dec3.ulp ULP (bitwise when 0)
  inactive   tile / adaptive resolve: HDR 0 px against `--decals off`, decals.effective false with the rig's reason, no "Decal tile mask"
             in passes[] (the third, plain run must list it: the positive twin)
  appear     frame 59 byte-identical to the `--decals off` twin, frame 60 to `decal-footprint`
  overflow   forced indexed overflow: FP and AW byte-identical, unapplied_overflow_frames_total == meshlets.overflow_frames > 0
  same-ulp   the two PFMs are byte-identical
Controls (the runner requires exit 1): decals-off, after-guides (pair of A with the switch against B), box-scaled (the footprint judge
against the reference box scaled by 1.05; judged on max-abs only: the scaled reference is self-consistent, so validation (b) cannot
discriminate there), identity (the outside judge over the WHOLE image).  A control that does not discriminate exits 0 (the runner flags it).

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks included, a failed write of
summary.json included).  Budget 270 s per invocation, 120 s per run, a busy GPU is refused.  OUTDIR/summary.json is written for 0, 1 and 3.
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
import typing

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402
import f16_reference  # noqa: E402
import gpu_lock  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
BUDGET_SECONDS = 270  # below the runner's 300 s
RUN_TIMEOUT_SECONDS = 120
USAGE = "usage: f16_decal_check.py BINARY OUTDIR RIG [--control NAME]"
BOX_SCALE_CONTROL = 1.05  # ticket 38b1, DEC-2 control: the box scaled by 1.05 in the reference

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


class InvalidRun(Exception):
    """A run (or the whole invocation) that is not evidence: exit 3."""


EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
PASS_NAME = "Decal tile mask"
OFF_TOKENS = ("--decals", "--tile-resolve", "--adaptive-shading")  # a run with one of them has no active decals (count_last 0)


# --- the command, the readers and the comparisons --------------------------------------------------------------------------------------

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
    if control == "box-scaled":
        return [runs["FP-guide-albedo"]]
    if control == "identity":
        return [runs[name]._replace(snap=False) for name in ("FP-guide-albedo", "AW-guide-albedo")]
    raise KeyError(control)


def expected_count(run):
    if any(token in run.extras for token in OFF_TOKENS):
        return 0
    return 1 if run.scene.startswith("decal-equals-material") else 3


def decals_active(run):
    return not any(token in run.extras for token in OFF_TOKENS)


def read_pfm(data, width, height):
    """float32 (H, W, 3), top row first; ValueError when the file is not a little-endian colour PFM of exactly this extent."""
    header = f"PF\n{width} {height}\n-1.0\n".encode()
    if not data.startswith(header):
        raise ValueError(f"PFM header is not {header!r}")
    body = data[len(header):]
    if len(body) != width * height * 12:
        raise ValueError(f"PFM body is {len(body)} bytes, expected {width * height * 12}")
    return np.ascontiguousarray(np.frombuffer(body, dtype="<f4").reshape(height, width, 3)[::-1]).astype(np.float32)


def srgb8(image):
    """The 8-bit sRGB image of a linear image (tools/f15_layers.py srgb8: clip, encode, floor(255 x + 0.5))."""
    x = np.clip(image, 0.0, 1.0)
    encoded = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.floor(encoded * 255.0 + 0.5).astype(np.int32)


def signal_8bit(signal, image):
    """The 8-bit image the pair judges compare: `guide-normal` is a signed vector (0.5 n + 0.5, clip, floor(255 x + 0.5), no sRGB curve: a
    normal is not a colour), every other signal goes through srgb8 (so hdr / direct above 1.0 stay clipped: the gate is the 8-bit metric of
    decision 12, the bitwise count and the maximum ULP are published)."""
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


def pass_names(report):
    names = set()
    for unit in report.get("passes") or []:
        names.add(unit.get("name"))
        names.update(unit.get("passes") or [])
    return names


# --- one run ---------------------------------------------------------------------------------------------------------------------------

def read_report_file(path):
    try:
        document = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def run_problems(run, returncode, text, report, pfm_error, overflow):
    """Why a run is not valid evidence (empty list = valid), in the order of the brief."""
    if returncode is None:
        return [f"the renderer timed out (at most {RUN_TIMEOUT_SECONDS} s per run)"]
    if returncode < 0:
        return [f"killed by signal {-returncode}"]
    problems = []
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in text.splitlines()) if m]
    if not exit_lines or int(exit_lines[-1]) != returncode:
        problems.append(f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}")
    if overflow:
        problems += f16_check.overflow_problems(returncode, text, report, frames())
    elif returncode != 0:
        problems.append(f"return code {returncode}, expected 0")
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


def report_check(report):
    decals = (report or {}).get("decals") or {}
    return {"count_last": decals.get("count_last"), "deferred_frames_total": decals.get("deferred_frames_total"),
            "effective": decals.get("effective"), "inactive_reason": decals.get("inactive_reason"),
            "unapplied_overflow_frames_total": decals.get("unapplied_overflow_frames_total"),
            "overflow_frames": ((report or {}).get("meshlets") or {}).get("overflow_frames"),
            "gpu_allocations": (report or {}).get("gpu_allocations")}


def execute_run(binary, outdir, run, mode, timing, overflow, deadline):
    """Runs the renderer once; returns the record (with `problems`) and the run's data (None when invalid)."""
    folder = pathlib.Path(outdir)
    command = build_command(binary, outdir, run, mode, timing)
    record = {"name": run.name, "command": command, "returncode": None, "problems": [], "report": str(folder / f"{run.name}.json")}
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
                                                  check=False).returncode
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
    record["problems"] = run_problems(run, record["returncode"], text, report, pfm_error, overflow)
    record["checks"] = report_check(report)
    if record["problems"]:
        return record, None
    return record, {"pfm": image, "pfm_bytes": pfm_bytes, "report": report, "snap": str(folder / f"{run.name}-snap") if run.snap else None}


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
    tile, off, plain = [data[r.name] if hasattr(r, "name") else data[r] for r in spec["runs"]]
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
    if decals.get("deferred_frames_total") != 0:
        reasons.append(f"decals.deferred_frames_total is {decals.get('deferred_frames_total')!r}, expected 0")


def judge(rig, data, summary):
    spec = RIGS[rig]
    reasons = []
    kind = spec["judge"]
    if kind in ("pair-px", "publish"):
        judge_pairs(spec, data, summary, reasons)
    elif kind == "footprint":
        judge_footprint(spec, data, summary, reasons)
    elif kind == "outside":
        judge_outside(spec, data, summary, reasons)
    elif kind == "inactive":
        judge_inactive(dict(spec, runs=[r.name for r in spec["runs"]]), data, summary, reasons)
    elif kind == "overflow":
        judge_overflow(spec, data, summary, reasons)
    check_identical(spec, data, summary, reasons)  # appear, overflow, same-ulp and `native = apple9`
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def judge_control(rig, control, runs, data, summary):
    reasons = []
    if control in ("decals-off", "after-guides"):
        first, second = runs
        result = compare_pair(data[first.name]["pfm"], data[second.name]["pfm"], first.signal)
        summary["pairs"][first.signal] = result
        discriminates = result["px8"] > threshold("dec1", "px")
    elif control == "box-scaled":
        # Max abs only: the reference scaled by 1.05 is self-consistent, so validation (b) (counts against the NOMINAL polygons) cannot
        # tell whether the ENGINE follows the nominal box; the discriminating quantity is the rim, where the scaled reference holds the
        # decal colour and the engine the stage (expected max abs >= 0.3).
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
                                       deadline)
        summary["runs"].append(record)
        summary["report_checks"][run.name] = record["checks"]
        if record["problems"]:
            raise InvalidRun(f"{run.name}: " + "; ".join(record["problems"]))
        data[run.name] = run_data
    if control:
        return judge_control(rig, control, runs, data, summary)
    return judge(rig, data, summary)


# --- the command line -------------------------------------------------------------------------------------------------------------------

def plain(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2, default=plain) + "\n")


def parse_arguments(argv):
    """(binary, outdir, rig, control) or an error text."""
    arguments = list(argv)
    control = None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            return "--control needs a value"
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 3:
        return "expected BINARY OUTDIR RIG"
    binary, outdir, rig = arguments
    if rig not in RIGS:
        return f"unknown rig {rig!r} (one of {', '.join(RIGS)})"
    if control is not None and control not in CONTROLS:
        return f"unknown control {control!r} (one of {', '.join(CONTROLS)})"
    if control is not None and rig not in CONTROLS[control]:
        return f"the control {control} is defined for the rigs {', '.join(CONTROLS[control])} only"
    if not pathlib.Path(binary).is_file():
        return f"BINARY {binary!r} is not a file"
    return binary, outdir, rig, control


def one_line(text):
    return " ".join(str(text).split())


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    summary = {"rig": rig, "control": control, "exit": EXIT_INVALID, "reason": "", "runs": [], "pairs": {}, "identical": {},
               "footprint": None, "outside": None, "report_checks": {}}
    run_error = write_error = None
    try:
        pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
        verdict, reason = run_rig(binary, outdir, rig, control, summary)
    except Exception as error:  # noqa: BLE001 - ANY failure of this script is an invalid run, never a failed gate (exit 1)
        verdict = EXIT_INVALID
        reason = run_error = str(error) if isinstance(error, InvalidRun) else f"{type(error).__name__}: {error}"
    reason = one_line(reason)
    summary["exit"], summary["reason"] = verdict, reason
    try:
        write_summary(outdir, summary)
    except Exception as error:  # noqa: BLE001 - a failed write is an invalid run too
        write_error = f"cannot write summary.json: {type(error).__name__}: {error}"
        verdict = EXIT_INVALID
    problems = ([f"invalid run: {one_line(run_error)}"] if run_error else []) + ([one_line(write_error)] if write_error else [])
    if problems:
        print(f"decal rig {rig}: " + "; ".join(problems), file=sys.stderr)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"decal rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
