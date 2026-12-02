#!/usr/bin/env python3
"""F16 ticket 04: skeleton of the F16 temporal clip runner (plan / --run / --evaluate), on the model of tools/f15_clip_check.py.

The judge is the F13.6 one: tools/temporal_light_metrics.py (`analyse_paths`, `clip_files`, `validate_config`) with the thresholds of
tools/f13_f14_check.py IMPORTED (`THRESHOLDS` below is that very object, never a copy): linear RMSE p95 <= 0.06, max <= 0.15,
residual flicker mean <= 0.02, ghost fraction <= 0.25, recovery <= 4 frames.  A candidate clip is judged against the per-frame
CONVERGED control of the same configuration (the control-noise-corrected judge of F15 ticket 13); the negative control of a group
is its control delayed by a few frames (`stale_clip`: the best possible history that kept the old value), which must FAIL.

`CLIP_GROUPS` is empty here: the groups are added by 20b (blended pane), 26b (raster glass), 35b (particles) and 42 (decals), each
with its cases, ROI configuration (fixed rectangles: the metric accepts rectangles only), control and negative control.

Usage (numpy only accelerates the finite scan of the metrics):
  python3 -I tools/f16_clip_check.py --out build/f16-clip              plan: commands only
  python3 -I tools/f16_clip_check.py --run --out build/f16-clip        capture every case serially under the GPU lock, then evaluate
  python3 -I tools/f16_clip_check.py --evaluate --out build/f16-clip   existing captures, no GPU process
Exit codes as tools/f16_check.py: 0 every judged case passes and every negative control fails, 1 an expectation failed, 2 usage,
3 a negative control does not fail (non-discriminating fixture), 4 GPU busy, 5 internal error, 6 a capture failed or is invalid.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import traceback
from dataclasses import dataclass
from typing import Callable

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import gpu_lock  # noqa: E402
from f13_f14_check import THRESHOLDS  # noqa: E402  (imported, never copied)
from f16_check import (CaptureFailed, EXIT_CAPTURE_FAILED, EXIT_GPU_BUSY, EXIT_INTERNAL, EXIT_NON_DISCRIMINATING, EXIT_OK,  # noqa: E402
                       EXIT_UNEXPECTED, EXIT_USAGE, GpuBusy, fallback_draws)
from temporal_light_metrics import analyse_clips, analyse_paths, clip_files, read_pfm, validate_config  # noqa: E402

THRESHOLD_FIELDS = ("linear_rmse_p95_max", "linear_rmse_max", "residual_flicker_mean_max", "support_ghost_fraction_max",
                    "recovery_frames_max", "recovery_linear_rmse")


@dataclass(frozen=True)
class ClipGroup:
    name: str
    owner: str                                              # the ticket that adds the group
    cases: Callable[[pathlib.Path, pathlib.Path], list]     # (out, binary) -> [{"name", "command", "env", "folder"}]
    config: Callable[[], dict]                              # the frozen ROI configuration (build it with make_roi / make_config)
    control: str                                            # case name of the per-frame converged control
    candidates: tuple                                       # case names judged against the control
    negative_delay: int = 1                                 # frames of delay of the negative control (stale_clip)
    # The control-noise-corrected judge (F15 ticket 13): control_seeds > 0 means the control is the per-frame mean of independent seeded
    # runs (`seeds`: their case names, folded alternately into halves A and B), judged by the half-A / half-B self-test before any
    # candidate; 0 means `control` is a single given clip.
    control_seeds: int = 0
    seeds: tuple = ()
    frames: int = 0                                         # frames per seed clip (checked when folding)


CLIP_GROUPS: dict[str, ClipGroup] = {}


# --- configuration: thresholds are the imported F13.6 object ------------------------------------------------------------------
def make_roi(name, scale, normalized=None, xywh=None, ghost_metric="error-change", require_change=True):
    """A frozen ROI whose thresholds are the F13.6 values (read from THRESHOLDS at call time)."""
    roi = {"name": name, "scale": scale, "ghost_metric": ghost_metric, "require_change": require_change,
           "thresholds": {field: THRESHOLDS[field] for field in THRESHOLD_FIELDS}}
    if (normalized is None) == (xywh is None):
        raise ValueError("exactly one of normalized and xywh")
    roi["normalized" if normalized is not None else "xywh"] = normalized if normalized is not None else xywh
    return roi


def make_config(rois, events=()):
    return {"linear": True, "frozen_before_run": True, "rois": list(rois), "events": list(events)}


def enforce_thresholds(config):
    """A configuration may only tighten the F13.6 thresholds, never loosen them."""
    validate_config(config)
    for roi in config["rois"]:
        for field in THRESHOLD_FIELDS:
            if roi["thresholds"][field] > THRESHOLDS[field]:
                raise ValueError(f"ROI {roi['name']}: {field} {roi['thresholds'][field]} loosens the F13.6 value {THRESHOLDS[field]}")
    return config


# --- evaluation ---------------------------------------------------------------------------------------------------------------
def summarize(result):
    """The checks and metrics of every ROI of an analysis (frames dropped)."""
    return {name: {"passed": all(r["checks"].values()), "checks": r["checks"],
                   "metrics": {k: v for k, v in r["metrics"].items() if k in ("linear_rmse_p95", "linear_rmse_max", "residual_flicker_mean",
                                                                              "error_change_ghost_fraction", "support_ghost_fraction_max",
                                                                              "recovery_frames")}}
            for name, r in result["regions"].items()}


def evaluate(control, candidate, config):
    """Judge a candidate clip directory against the control clip directory (PFM `frame-NNNNNN.pfm` files)."""
    enforce_thresholds(config)
    result = analyse_paths(control, candidate, config)
    return {"passed": result["passed"], "frame_count": result["frame_count"], "rois": summarize(result)}


def stale_clip(control, candidate, config, delay):
    """The candidate delayed by `delay` frames against the control (the F15 pattern: a history that kept the old value)."""
    enforce_thresholds(config)
    refs, ids = clip_files(control)
    cands, candidate_ids = clip_files(candidate)
    if ids != candidate_ids:
        raise ValueError("frame sets differ")
    if not 1 <= delay < len(ids):
        raise ValueError("delay must be at least 1 and below the frame count")
    result = analyse_clips((read_pfm(p) for p in refs[delay:]), (read_pfm(p) for p in cands[:-delay]), config, ids[delay:])
    return {"passed": result["passed"], "frame_count": result["frame_count"], "rois": summarize(result), "delay_frames": delay}


# --- converged control (the mechanism of tools/f15_clip_check.py: control_state, write_control, the scaled-gate self-test) -----------
CONTROL_FRACTION = 1.0 / 3.0  # the half-vs-half error of the control must be at most this fraction of each gate (declared before measuring)
CONTROL_GATE_FIELDS = ("linear_rmse_p95_max", "linear_rmse_max", "residual_flicker_mean_max")


def read_pfm_raw(path):
    """(header bytes, float32 array) of a PFM exactly as stored (rows bottom-up); the mean of such files is a PFM of the same layout."""
    import numpy as np
    data = pathlib.Path(path).read_bytes()
    position = 0
    for _ in range(3):  # PF / width height / scale
        position = data.index(b"\n", position) + 1
    return data[:position], np.frombuffer(data, dtype="<f4", offset=position).copy()


def control_state(group_dir):
    path = pathlib.Path(group_dir) / "control-state" / "state.json"
    return json.loads(path.read_text()) if path.exists() else {"seeds": [], "A": 0, "B": 0}


def fold_seed(group_dir, case, index, frames):
    """Add the frames of one seed's run (`<group>/<case>/linear`) to the running sum of its half (even index: A, odd: B), then delete them."""
    import numpy as np
    group_dir = pathlib.Path(group_dir)
    half = "AB"[index % 2]
    sums = group_dir / "control-state" / f"sum-{half}"
    sums.mkdir(parents=True, exist_ok=True)
    files = sorted((group_dir / case / "linear").glob("frame-*.pfm"))
    if frames and len(files) != frames:
        raise CaptureFailed(f"control seed {case}: {len(files)} frames, expected {frames}")
    for frame in files:
        header, values = read_pfm_raw(frame)
        (group_dir / "control-state" / "header.bin").write_bytes(header)
        target = sums / (frame.stem + ".npy")
        np.save(target, np.load(target) + values.astype(np.float64) if target.exists() else values.astype(np.float64))
    for frame in files:
        frame.unlink()
    state = control_state(group_dir)
    state["seeds"].append(case)
    state[half] += 1
    (group_dir / "control-state" / "state.json").write_text(json.dumps(state))


def write_control(group_dir, control="control"):
    """Finalize the means: `<control>-A`, `<control>-B` (half means) and `<control>` (all seeds) as PFM clips; returns the state."""
    import numpy as np
    group_dir = pathlib.Path(group_dir)
    state = control_state(group_dir)
    if state["A"] < 1 or state["A"] != state["B"]:
        raise CaptureFailed("the converged control needs the same number (>= 1) of seeds in both halves")
    header = (group_dir / "control-state" / "header.bin").read_bytes()
    names = (f"{control}-A", f"{control}-B", control)
    for name in names:
        (group_dir / name / "linear").mkdir(parents=True, exist_ok=True)
    for sum_a in sorted((group_dir / "control-state" / "sum-A").glob("frame-*.npy")):
        a, b = np.load(sum_a), np.load(group_dir / "control-state" / "sum-B" / sum_a.name)
        for name, values in zip(names, (a / state["A"], b / state["B"], (a + b) / (state["A"] + state["B"]))):
            (group_dir / name / "linear" / (sum_a.stem + ".pfm")).write_bytes(header + values.astype("<f4").tobytes())
    return state


def scaled_config(config, fraction):
    """The gates of the self-test: the F13.6 error and flicker gates times `fraction` (only ever tightens)."""
    scaled = json.loads(json.dumps(config))
    for roi in scaled["rois"]:
        for field in CONTROL_GATE_FIELDS:
            roi["thresholds"][field] = roi["thresholds"][field] * fraction
    return enforce_thresholds(scaled)


def control_self_test(group_dir, control, config):
    """Half A against half B on the group's ROIs with every gate scaled by CONTROL_FRACTION."""
    group_dir = pathlib.Path(group_dir)
    result = analyse_paths(group_dir / f"{control}-B" / "linear", group_dir / f"{control}-A" / "linear", scaled_config(config, CONTROL_FRACTION))
    rows = summarize(result)
    return {"fraction": CONTROL_FRACTION, "rois": rows, "converged": all(row["passed"] for row in rows.values())}


def require_clip(folder):
    if not list(pathlib.Path(folder).glob("frame-*.pfm")):
        raise CaptureFailed(f"no linear clip in {folder}")


def evaluate_group(group, out):
    """Every candidate against the control, and the control delayed against itself (must fail the ghost bound of some ROI).  With a
    converged control the half-A / half-B self-test runs first: a control that is not converged judges nothing."""
    out = pathlib.Path(out)
    config = group.config()
    control = out / group.name / group.control / "linear"
    require_clip(control)
    entry = {"group": group.name, "owner": group.owner, "candidates": {}, "negative": None}
    if group.control_seeds:
        require_clip(out / group.name / f"{group.control}-A" / "linear")
        require_clip(out / group.name / f"{group.control}-B" / "linear")
        entry["control_self_test"] = control_self_test(out / group.name, group.control, config)
        if not entry["control_self_test"]["converged"]:
            return entry
    for name in group.candidates:
        require_clip(out / group.name / name / "linear")
        entry["candidates"][name] = evaluate(control, out / group.name / name / "linear", config)
    negative = stale_clip(control, control, config, group.negative_delay)
    negative["fails_ghost"] = any(not row["checks"]["ghost_support"] for row in negative["rois"].values())
    negative["fails_gate"] = negative["fails_ghost"]  # the delayed control must exceed the ghost bound, not merely fail some check
    entry["negative"] = negative
    return entry


def verdict(entries):
    """(status, exit code): a negative control that does not fail first, then the judged cases."""
    if any(e.get("control_self_test", {"converged": True})["converged"] is False for e in entries):
        return "CONTROL_NOT_CONVERGED", EXIT_NON_DISCRIMINATING  # the control's own noise exceeds a third of the gates: nothing is judged
    if any(not e["negative"]["fails_gate"] for e in entries):
        return "BLOCKED_NON_DISCRIMINATING_FIXTURE", EXIT_NON_DISCRIMINATING
    if all(c["passed"] for e in entries for c in e["candidates"].values()):
        return "CLIPS_PASS", EXIT_OK
    return "CLIPS_FAIL", EXIT_UNEXPECTED


# --- cases, guard and execution -----------------------------------------------------------------------------------------------
def case_table(groups, out, binary):
    return [dict(case, group=g.name) for g in groups for case in g.cases(pathlib.Path(out), pathlib.Path(binary))]


def capture(command, log, timeout, env=None):
    """One renderer process through run_checked (tests replace this)."""
    from run_checked import run_checked
    return run_checked(command, log, timeout=timeout, env=env)


def run_cases(cases, timeout):
    """Serial renderer processes under the shared GPU lock; the guard runs before EVERY process; a capture that drew with fallback
    pipelines is not the engine's image and is refused."""
    import os
    for case in cases:
        folder = pathlib.Path(case["folder"])
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"{folder} is not empty: choose a new --out")
    with gpu_lock.hold(blocking=False):
        for case in cases:
            busy = gpu_lock.running_gpu_processes()
            if busy:
                raise GpuBusy(f"refusing to start {case['name']}: other GPU jobs are running: {', '.join(busy)}")
            folder = pathlib.Path(case["folder"])
            folder.mkdir(parents=True, exist_ok=True)
            status = capture(case["command"], folder / "log.txt", timeout, dict(os.environ, **case.get("env", {})))
            if not status["passed"]:
                raise CaptureFailed(f"{case['name']}: capture failed: {status['failures']}")
            draws = fallback_draws((folder / "log.txt").read_text(errors="replace"))
            if draws is None or draws > 0:
                raise CaptureFailed(f"{case['name']}: capture served fallback pipelines (fallback draws {draws})")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=pathlib.Path, default=REPO / "build/release/phosphor")
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "build/f16-clip")
    parser.add_argument("--only", action="append", default=[], help="a clip group (repeatable)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="capture every case serially, then evaluate")
    mode.add_argument("--evaluate", action="store_true", help="evaluate existing captures (no GPU process)")
    parser.add_argument("--timeout", type=float, default=300)
    return parser


def run(argv=None, groups=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    groups = CLIP_GROUPS if groups is None else groups
    for name in args.only:
        if name not in groups:
            parser.error(f"unknown clip group {name!r} (registered: {sorted(groups) or 'none'})")
    selected = [groups[n] for n in (args.only or sorted(groups))]
    out, binary = args.out.resolve(), args.binary.resolve()
    cases = case_table(selected, out, binary)
    if not args.run and not args.evaluate:
        out.mkdir(parents=True, exist_ok=True)
        (out / "plan.json").write_text(json.dumps({"state": "NOT_EXECUTED", "groups": [g.name for g in selected], "cases": cases}, indent=2) + "\n")
        for case in cases:
            print(f"# {case['group']} / {case['name']}")
            print(" ".join(case["command"]))
        print(f"NOT_EXECUTED: planned {len(cases)} cases of {len(selected)} clip groups (none registered yet)" if not selected
              else f"NOT_EXECUTED: planned {len(cases)} cases of {len(selected)} clip groups, plan at {out / 'plan.json'}")
        return EXIT_OK
    if args.run:
        if not binary.is_file():
            parser.error("--run requires an existing compiled renderer; this runner never builds")
        try:
            run_cases(cases, args.timeout)
        except ValueError as error:
            parser.error(str(error))
        for g in selected:  # the seeded runs of a converged control are folded into halves A / B, then the means are written
            for index, case in enumerate(g.seeds):
                fold_seed(out / g.name, case, index, g.frames)
            if g.seeds:
                write_control(out / g.name, g.control)
    entries = [evaluate_group(g, out) for g in selected]
    status, code = verdict(entries)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"status": status, "thresholds": THRESHOLDS, "groups": entries}, indent=2) + "\n")
    print(f"{status} (exit {code}): {len(entries)} clip groups")
    return code


def main(argv=None, groups=None):
    """Run and map every failure to its documented exit code."""
    try:
        return run(argv, groups)
    except SystemExit:
        raise
    except GpuBusy as error:
        print(f"GPU busy: {error}", file=sys.stderr)
        return EXIT_GPU_BUSY
    except CaptureFailed as error:
        print(str(error), file=sys.stderr)
        return EXIT_CAPTURE_FAILED
    except ValueError as error:
        print(f"usage: {error}", file=sys.stderr)
        return EXIT_USAGE
    except Exception:  # noqa: BLE001 - every other failure is an internal error, never a gate result
        traceback.print_exc()
        return EXIT_INTERNAL


# --- clip groups blend / blend-fog (F16 ticket 20b, runner side: brief 20b1) ------------------------------------------------------
# The blended-pane temporal probe: the rig `clip-blend-orbit` (two lit, textured, alpha-blended panes seen by a camera that orbits
# +-12 degrees about the room centre, never a cut) judged on its HDR linear sequence against the per-frame converged control of the SAME
# configuration (8 seeds 1000 + k folded into halves A / B; only the lighting seed differs: R5).  Two ROIs, `pane-a` and `pane-b`: the
# largest axis-aligned rectangle inside the pane's projection in every one of the 240 frames of the camera path, shrunk by 2 px (R2);
# a pure function of the committed literals (R16), with 04's default `error-change` ghost kind (R3) and the F13.6 thresholds
# (`make_roi`).  Controls: 04's `stale-clip` (the control delayed one frame: `evaluate_group`'s negative) and `lag` (the engine's
# `--debug-transparency-corrupt lag`, the composite reads the previous frame's accumulation; `blend-lag` judges that clip as if it
# were the candidate, R9); each must exceed the ghost bound (the lag on `pane-a`).  The `blend-fog` group is the same clip with fog
# (registered here, activated by a later brief, R10).
# Block order (binding): `f16_clip_check.py --run --only blend-seeds-<b> --out <f16_check out>/clip-blend-orbit` for b = 0 ... 3
# (two seeds per invocation: disk and the 120 s budget, R7), then `--only blend` with the same `--out`; the fog group the same into
# `<f16_check out>/clip-blend-fog` (R6).  The key `clip-blend-orbit` of tools/f16_keys/20b.py judges the result.
import functools  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

BLEND_GROUP, BLEND_FOG_GROUP, BLEND_LAG_GROUP, BLEND_OWNER = "blend", "blend-fog", "blend-lag", "20b"
BLEND_SCENARIO = "clip-blend-orbit"                 # TransparencyValidation::ClipBlendOrbit
BLEND_WIDTH, BLEND_HEIGHT, BLEND_FRAMES = 1280, 720, 240
BLEND_STEP = 1.0 / 60.0                             # frame n is drawn at scene time (n + 1) / 60 (src/app/engine.cpp:1531, :673)
BLEND_FOV_Y_DEGREES = 60.0                          # the engine camera (src/app/engine.cpp:462)
BLEND_ORBIT_CENTRE = (0.0, 1.2, -3.0)               # (0, ClipOrbitCentreY, ClipOrbitCentreZ)
BLEND_ORBIT_RADIUS, BLEND_ORBIT_HEIGHT = 7.5, 1.6   # ClipOrbitRadius, ClipOrbitHeight
BLEND_ORBIT_AMPLITUDE_DEGREES, BLEND_ORBIT_PERIOD = 12.0, 2.0   # ClipOrbitAmplitudeDegrees, ClipOrbitPeriod
# (name, centre, yaw in degrees about +y, half width, half height): PaneA* / PaneB* of transparency_validation.h
BLEND_PANES = (("pane-a", (0.0, 1.2, 0.0), 0.0, 1.0, 0.75), ("pane-b", (1.2, 1.2, -1.0), -30.0, 0.75, 0.75))
BLEND_BAND = 2                                      # the ticket's band: each rectangle shrunk by 2 px per side
BLEND_ROI_SCALE = 1.0                               # predeclared radiance scale (R4)
BLEND_SEEDS, BLEND_SEED_BLOCK, BLEND_SEED_BASE = 8, 2, 1000     # the ticket's 8 seeds 1000 + k; 2 per invocation (R7)
BLEND_CANDIDATE, BLEND_LAG = "clip-blend-orbit", "clip-blend-orbit-lag"
BLEND_FOG_CANDIDATE, BLEND_FOG_LAG = "clip-blend-orbit@fog", "clip-blend-orbit-lag@fog"
BLEND_LAG_ARGS = ("--debug-transparency-corrupt", "lag")
BLEND_FOG_ARGS = ("--atmosphere", "on", "--atmo-freeze-clock", "--fog", "on", "--clouds", "off")
BLEND_REFUSED_PREFIXES = ("PHOSPHOR_DIAGNOSTIC_", "PHOSPHOR_METALFX_")   # renderer switches read from the environment (R8)


def blend_camera(t):
    """(eye, target) of TransparencyValidation::clipOrbitCamera at scene time t."""
    phi = math.radians(BLEND_ORBIT_AMPLITUDE_DEGREES) * math.sin(2.0 * math.pi * t / BLEND_ORBIT_PERIOD)
    return (BLEND_ORBIT_RADIUS * math.sin(phi), BLEND_ORBIT_HEIGHT, BLEND_ORBIT_CENTRE[2] + BLEND_ORBIT_RADIUS * math.cos(phi)), BLEND_ORBIT_CENTRE


def blend_pane_mask(t, centre, yaw, half_width, half_height, width, height):
    """(height, width) bool, top row first: the ray through the pixel centre (column + 0.5, row + 0.5) meets the pane in front of the
    camera (glm::lookAt basis: right = normalise(forward x +y), up = right x forward)."""
    import numpy as np
    eye, target = blend_camera(t)
    d = [target[k] - eye[k] for k in range(3)]
    n = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    f = (d[0] / n, d[1] / n, d[2] / n)
    rn = math.sqrt(f[2] * f[2] + f[0] * f[0])
    r = (-f[2] / rn, 0.0, f[0] / rn)
    u = (r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0])
    scale = height / (2.0 * math.tan(math.radians(BLEND_FOV_Y_DEGREES) / 2.0))
    x = (np.arange(width, dtype=np.float64)[None, :] + 0.5 - width / 2.0) / scale
    y = (height / 2.0 - (np.arange(height, dtype=np.float64)[:, None] + 0.5)) / scale
    ray = [f[k] + x * r[k] + y * u[k] for k in range(3)]
    a = math.radians(yaw)
    ax, normal = (math.cos(a), 0.0, -math.sin(a)), (math.sin(a), 0.0, math.cos(a))
    den = ray[0] * normal[0] + ray[1] * normal[1] + ray[2] * normal[2]
    num = sum((centre[k] - eye[k]) * normal[k] for k in range(3))
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = num / den
    q = [eye[k] + hit * ray[k] - centre[k] for k in range(3)]
    return ((np.abs(den) >= 1e-12) & (hit > 0.0) & (np.abs(q[0] * ax[0] + q[1] * ax[1] + q[2] * ax[2]) <= half_width)
            & (np.abs(q[1]) <= half_height))


def blend_largest_rectangle(mask):
    """[x, y, w, h] of the largest all-True axis-aligned rectangle (histogram stack, rows top first; the first strictly larger area
    wins), or None for an empty mask."""
    import numpy as np
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return None
    r0, c0 = int(rows[0]), int(cols[0])
    sub = mask[r0:int(rows[-1]) + 1, c0:int(cols[-1]) + 1]
    h, w = sub.shape
    heights = [0] * (w + 1)
    best = (0, 0, 0, 0, 0)
    for row in range(h):
        line = sub[row]
        for c in range(w):
            heights[c] = heights[c] + 1 if line[c] else 0
        stack = []
        for c in range(w + 1):
            start = c
            while stack and stack[-1][1] >= heights[c]:
                start, top = stack.pop()
                if top * (c - start) > best[0]:
                    best = (top * (c - start), start, row - top + 1, c - start, top)
            stack.append((start, heights[c]))
    _, x, y, rw, rh = best
    return [c0 + x, r0 + y, rw, rh]


@functools.lru_cache(maxsize=None)
def _blend_rois(width, height, frames):
    import numpy as np
    out = []
    for name, centre, yaw, half_width, half_height in BLEND_PANES:
        inside = np.ones((height, width), dtype=bool)
        for n in range(frames):
            inside &= blend_pane_mask((n + 1) * BLEND_STEP, centre, yaw, half_width, half_height, width, height)
        rect = blend_largest_rectangle(inside)
        if rect is None or rect[2] <= 2 * BLEND_BAND or rect[3] <= 2 * BLEND_BAND:
            raise ValueError(f"ROI {name}: no rectangle inside the pane in every frame at {width}x{height}")
        out.append((name, (rect[0] + BLEND_BAND, rect[1] + BLEND_BAND, rect[2] - 2 * BLEND_BAND, rect[3] - 2 * BLEND_BAND)))
    return tuple(out)


def blend_rois(width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """The two ROI rectangles {name: [x, y, w, h]}: the largest axis-aligned rectangle inside the pane's projection in every frame of
    the camera path, shrunk by BLEND_BAND (R2); a pure function of the committed literals (R16).  The camera path always has
    BLEND_FRAMES frames; `width` / `height` scale it."""
    return {name: list(rect) for name, rect in _blend_rois(width, height, frames)}


def blend_config(width=BLEND_WIDTH, height=BLEND_HEIGHT):
    """The frozen ROI configuration of the blend clip (04's default `error-change` ghost kind, R3; no events: the orbit has no cut)."""
    rois = blend_rois(width, height)
    return enforce_thresholds(make_config(
        [make_roi("pane-a", BLEND_ROI_SCALE, xywh=rois["pane-a"], require_change=True),
         make_roi("pane-b", BLEND_ROI_SCALE, xywh=rois["pane-b"], require_change=True)]))


def blend_clip_command(binary, folder, seed, extra=(), width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """The frozen lit command of the blend clip, `--offscreen` last."""
    folder = pathlib.Path(folder)
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", BLEND_SCENARIO, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16",
            "--gi-rays", "64", "--reflections", "rt", "--ao", "rtao", "--lighting-denoise", "custom", "--post", "--upscaler", "native",
            "--transparency", "on", "--resolution", f"{width}x{height}", "--frames", str(frames), "--warmup", "0", "--fixed-timestep",
            "--lighting-seed", str(seed), "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync",
            "--capture-linear-sequence", str(folder / "linear"), "--capture-linear-signal", "hdr", "--report", str(folder / "report.json"),
            *extra, "--offscreen"]


def blend_environment_problems(environ):
    """Refused renderer switches in `environ` (sorted)."""
    return [f"{name} is set in the environment (run_cases passes it to every renderer process: unset it)"
            for name in sorted(environ) if name.startswith(BLEND_REFUSED_PREFIXES)]


def _blend_refuse_environment():
    problems = blend_environment_problems(os.environ)
    if problems:
        raise ValueError("clip group blend: " + "; ".join(problems))


def blend_group(fog=False, width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """The candidate and the lag case, judged against the control the seed blocks built."""
    name = BLEND_FOG_GROUP if fog else BLEND_GROUP
    candidate, lag = (BLEND_FOG_CANDIDATE, BLEND_FOG_LAG) if fog else (BLEND_CANDIDATE, BLEND_LAG)
    fog_args = BLEND_FOG_ARGS if fog else ()

    def cases(out, binary):
        _blend_refuse_environment()
        root = pathlib.Path(out) / name
        return [{"name": case, "folder": str(root / case), "env": {},
                 "command": blend_clip_command(binary, root / case, 1, extra, width, height, frames)}
                for case, extra in ((candidate, fog_args), (lag, (*fog_args, *BLEND_LAG_ARGS)))]

    return ClipGroup(name=name, owner=BLEND_OWNER, cases=cases, config=lambda: blend_config(width, height), control="control",
                     candidates=(candidate,), negative_delay=1, control_seeds=BLEND_SEEDS, seeds=(), frames=frames)


def blend_lag_group(width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """The lag clip judged as if it were the candidate (R9); starts no process, so `cases` skips the environment check (R17)."""
    return ClipGroup(name=BLEND_GROUP, owner=BLEND_OWNER, cases=lambda out, binary: [], config=lambda: blend_config(width, height),
                     control="control", candidates=(BLEND_LAG,), negative_delay=1, control_seeds=BLEND_SEEDS, seeds=(), frames=frames)


def blend_seed_group(first, count, fog=False, width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """One block of control seeds `blend-control-<first>` ...; a block starts on an even seed (as decal_seed_group)."""
    if first < 0 or first % 2 or count < 2 or count % 2:
        raise ValueError(f"blend clip: a seed block starts on an even seed and holds an even count (got first {first}, count {count})")
    group = BLEND_FOG_GROUP if fog else BLEND_GROUP
    names = tuple(f"{group}-control-{k}" for k in range(first, first + count))
    extra = BLEND_FOG_ARGS if fog else ()

    def cases(out, binary):
        _blend_refuse_environment()
        root = pathlib.Path(out) / group
        return [{"name": name, "folder": str(root / name), "env": {},
                 "command": blend_clip_command(binary, root / name, BLEND_SEED_BASE + first + i, extra, width, height, frames)}
                for i, name in enumerate(names)]

    return ClipGroup(name=group, owner=BLEND_OWNER, cases=cases, config=lambda: blend_config(width, height), control="control",
                     candidates=(), negative_delay=1, control_seeds=count, seeds=names, frames=frames)


def blend_groups(width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """`blend-seeds-<b>`, `blend`, `blend-lag`, then the fog set; the entries of one group share the folder <out>/<group>."""
    groups = {}
    for fog, prefix in ((False, "blend"), (True, "blend-fog")):
        for b in range(BLEND_SEEDS // BLEND_SEED_BLOCK):
            groups[f"{prefix}-seeds-{b}"] = blend_seed_group(b * BLEND_SEED_BLOCK, BLEND_SEED_BLOCK, fog, width, height, frames)
        groups[prefix] = blend_group(fog, width, height, frames)
        if not fog:
            groups[BLEND_LAG_GROUP] = blend_lag_group(width, height, frames)
    return groups


CLIP_GROUPS.update(blend_groups())


# --- clip groups glass / glass-fog (F16 ticket 26b: the raster-glass orbit clip) --------------------------------------------------
# The raster-glass temporal probe (decision 04 item 5, its raster-glass half): the rig `clip-glass-orbit` (clip-blend-orbit's room,
# lights, orbit camera, frames and flags without panes A and B; pane G, one thin glass pane at pane A's placement whose base colour
# carries the ClipChecker texture, drawn by the raster transport under `--transmission raster`) judged on its HDR linear sequence
# against the per-frame converged control of the SAME configuration (8 seeds 1000 + k folded into halves A / B; only the lighting seed
# differs).  One ROI, `pane-g`: the largest axis-aligned rectangle inside pane G's projection in every one of the 240 frames of the
# camera path, shrunk by 2 px (20b1's `blend_pane_mask` and `blend_largest_rectangle`), 04's default `error-change` ghost kind and the
# F13.6 thresholds (`make_roi`).  Controls: 04's `stale-clip` and `lag` (`--debug-transparency-corrupt lag`: the composite reads the
# previous frame's accumulation, which holds the glass row); `glass-lag` judges the lag clip as if it were the candidate.  `glass-fog`
# is the same clip with fog, reported after ticket 17.  Block order (binding): `f16_clip_check.py --run --only glass-seeds-<b> --out
# <f16_check out>/clip-glass-orbit` for b = 0 ... 3 (two seeds per invocation), then `--only glass` with the same `--out`; the fog group
# the same into `<f16_check out>/clip-glass-fog`.  The key `clip-glass-orbit` of tools/f16_keys/26b.py judges the result.
import functools  # noqa: E402
import os  # noqa: E402

GLASS_GROUP, GLASS_FOG_GROUP, GLASS_LAG_GROUP, GLASS_OWNER = "glass", "glass-fog", "glass-lag", "26b"
GLASS_SCENARIO = "clip-glass-orbit"                 # TransparencyValidation::ClipGlassOrbit
GLASS_ROI = "pane-g"
# (name, centre, yaw in degrees about +y, half width, half height): pane G has pane A's placement (PaneA* of transparency_validation.h)
GLASS_PANE = (GLASS_ROI, (0.0, 1.2, 0.0), 0.0, 1.0, 0.75)
GLASS_ARGS = ("--transmission", "raster")           # the raster transport (src/core/launch_options_f16.cpp:206-211)
GLASS_CANDIDATE, GLASS_LAG = "clip-glass-orbit", "clip-glass-orbit-lag"
GLASS_FOG_CANDIDATE, GLASS_FOG_LAG = "clip-glass-orbit@fog", "clip-glass-orbit-lag@fog"


@functools.lru_cache(maxsize=None)
def _glass_rois(width, height, frames):
    import numpy as np
    name, centre, yaw, half_width, half_height = GLASS_PANE
    inside = np.ones((height, width), dtype=bool)
    for n in range(frames):
        inside &= blend_pane_mask((n + 1) * BLEND_STEP, centre, yaw, half_width, half_height, width, height)
    rect = blend_largest_rectangle(inside)
    if rect is None or rect[2] <= 2 * BLEND_BAND or rect[3] <= 2 * BLEND_BAND:
        raise ValueError(f"ROI {name}: no rectangle inside the pane in every frame at {width}x{height}")
    return ((name, (rect[0] + BLEND_BAND, rect[1] + BLEND_BAND, rect[2] - 2 * BLEND_BAND, rect[3] - 2 * BLEND_BAND)),)


def glass_rois(width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """{"pane-g": [x, y, w, h]}: the largest axis-aligned rectangle inside pane G's projection in every frame of the camera path, shrunk
    by BLEND_BAND; a pure function of the committed literals (as blend_rois)."""
    return {name: list(rect) for name, rect in _glass_rois(width, height, frames)}


def glass_config(width=BLEND_WIDTH, height=BLEND_HEIGHT):
    """The frozen ROI configuration of the glass clip (04's default `error-change` ghost kind; no events: the orbit has no cut)."""
    rois = glass_rois(width, height)
    return enforce_thresholds(make_config([make_roi(GLASS_ROI, BLEND_ROI_SCALE, xywh=rois[GLASS_ROI], require_change=True)]))


def glass_clip_command(binary, folder, seed, extra=(), width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """clip-blend-orbit's frozen lit command (blend_clip_command) on the glass rig with `--transmission raster`, `--offscreen` last."""
    command = blend_clip_command(binary, folder, seed, (*GLASS_ARGS, *extra), width, height, frames)
    command[command.index("--material-scenario") + 1] = GLASS_SCENARIO
    return command


def _glass_refuse_environment():
    problems = blend_environment_problems(os.environ)
    if problems:
        raise ValueError("clip group glass: " + "; ".join(problems))


def glass_group(fog=False, width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """The candidate and the lag case, judged against the control the seed blocks built."""
    name = GLASS_FOG_GROUP if fog else GLASS_GROUP
    candidate, lag = (GLASS_FOG_CANDIDATE, GLASS_FOG_LAG) if fog else (GLASS_CANDIDATE, GLASS_LAG)
    fog_args = BLEND_FOG_ARGS if fog else ()

    def cases(out, binary):
        _glass_refuse_environment()
        root = pathlib.Path(out) / name
        return [{"name": case, "folder": str(root / case), "env": {},
                 "command": glass_clip_command(binary, root / case, 1, extra, width, height, frames)}
                for case, extra in ((candidate, fog_args), (lag, (*fog_args, *BLEND_LAG_ARGS)))]

    return ClipGroup(name=name, owner=GLASS_OWNER, cases=cases, config=lambda: glass_config(width, height), control="control",
                     candidates=(candidate,), negative_delay=1, control_seeds=BLEND_SEEDS, seeds=(), frames=frames)


def glass_lag_group(width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """The lag clip judged as if it were the candidate; starts no process, so `cases` skips the environment check."""
    return ClipGroup(name=GLASS_GROUP, owner=GLASS_OWNER, cases=lambda out, binary: [], config=lambda: glass_config(width, height),
                     control="control", candidates=(GLASS_LAG,), negative_delay=1, control_seeds=BLEND_SEEDS, seeds=(), frames=frames)


def glass_seed_group(first, count, fog=False, width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """One block of control seeds `glass-control-<first>` ...; a block starts on an even seed (as blend_seed_group)."""
    if first < 0 or first % 2 or count < 2 or count % 2:
        raise ValueError(f"glass clip: a seed block starts on an even seed and holds an even count (got first {first}, count {count})")
    group = GLASS_FOG_GROUP if fog else GLASS_GROUP
    names = tuple(f"{group}-control-{k}" for k in range(first, first + count))
    extra = BLEND_FOG_ARGS if fog else ()

    def cases(out, binary):
        _glass_refuse_environment()
        root = pathlib.Path(out) / group
        return [{"name": name, "folder": str(root / name), "env": {},
                 "command": glass_clip_command(binary, root / name, BLEND_SEED_BASE + first + i, extra, width, height, frames)}
                for i, name in enumerate(names)]

    return ClipGroup(name=group, owner=GLASS_OWNER, cases=cases, config=lambda: glass_config(width, height), control="control",
                     candidates=(), negative_delay=1, control_seeds=count, seeds=names, frames=frames)


def glass_groups(width=BLEND_WIDTH, height=BLEND_HEIGHT, frames=BLEND_FRAMES):
    """`glass-seeds-<b>`, `glass`, `glass-lag`, then the fog set; the entries of one group share the folder <out>/<group>."""
    groups = {}
    for fog, prefix in ((False, GLASS_GROUP), (True, GLASS_FOG_GROUP)):
        for b in range(BLEND_SEEDS // BLEND_SEED_BLOCK):
            groups[f"{prefix}-seeds-{b}"] = glass_seed_group(b * BLEND_SEED_BLOCK, BLEND_SEED_BLOCK, fog, width, height, frames)
        groups[prefix] = glass_group(fog, width, height, frames)
        if not fog:
            groups[GLASS_LAG_GROUP] = glass_lag_group(width, height, frames)
    return groups


CLIP_GROUPS.update(glass_groups())


# --- clip group particles (F16 ticket 35b, runner side: brief 35b1) ---------------------------------------------------------------
# The particle temporal probe (decision 04 item 5, ticket 35b): the rig `particles-lit-sun/clip=1` (ticket 35a's sun scene, a lit alpha emitter and an
# unlit additive one, capacity 30 so that the pool is full from step 120 and the particle set is fixed, a directional light swept every frame)
# judged on its HDR linear sequence against the per-frame converged control of the SAME configuration (8 seeds 1000 + k folded into halves A / B;
# only the lighting seed differs).  All 360 frames are recorded and judged (the sequence capture writes every frame, src/platform/metal/
# linear_capture.cpp:89, and the metrics take every frame of a folder: RB5).  Two ROIs, `lit sheet` and `additive`: the projected bounds of each
# emitter's particle volume (its box grown by the disc radius on every axis), static for the whole clip, inset by 2 px (RB7), with 04's default
# `error-change` ghost kind and the F13.6 thresholds (`make_roi`).  Controls: 04's `stale-clip` (the control delayed one frame) and `reseed` (the
# engine's particle seed re-randomised every frame, `--debug-particles-corrupt reseed`, the case `clip-particles-light-reseed`: RB15), which must
# exceed the flicker bound on `lit sheet`.
# Invocation rules (RB6; the key `clip-particles-light` of tools/f16_keys/35b.py judges the result):
#   block order  `particles-seeds-0`, `particles-seeds-1` (four control seeds each), then `particles` (the candidate and the reseed case), every
#                `--run` with `--out <f16_check out>/clip-particles` and `--timeout 240` (a 360-frame process takes about 150-170 s; the tool's
#                default of 300 s is unchanged); a timeout is exit 6 of this tool, never a gate result
#   disk         peaks of 27.9 GB (first block), 43.8 GB (second block) and 35.8 GB (the `particles` invocation, which remains): the `df` stop rule
#                before each invocation is free space >= 54 GB before a seed block and >= 46 GB before `particles` (else stop)
#   interpreter  every invocation through `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_clip_check.py ...`
#                (`fold_seed` imports numpy and the mise `python3` has none: residue W11-R1)
import math  # noqa: E402

PARTICLES_GROUP, PARTICLES_OWNER = "particles", "35b"
PARTICLES_SCENARIO = "particles-lit-sun/clip=1"          # ParticleValidation's clip rig (src/testbench/particle_validation.h:76-80)
PARTICLES_WIDTH, PARTICLES_HEIGHT, PARTICLES_FRAMES = 1280, 720, 360
PARTICLES_EYE, PARTICLES_TARGET, PARTICLES_UP = (0.0, 3.5, 5.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0)   # the rig's camera (particle_validation.h:65)
PARTICLES_FOV_Y_DEGREES = 60.0                           # the engine camera (src/app/engine.cpp:462)
PARTICLES_LIT_ROI, PARTICLES_ADDITIVE_ROI = "lit sheet", "additive"
# (ROI name, box centre, box half extent, disc radius): the lit sheet (centre (0, 1, 0), half extent (2, 0, 1), radius 0.4 m) and the additive
# emitter (centre (1.2, 1.6, 0.5), half extent (0.4, 0.2, 0), radius 0.25 m) of particle_validation.h:63, :79
PARTICLES_EMITTERS = ((PARTICLES_LIT_ROI, (0.0, 1.0, 0.0), (2.0, 0.0, 1.0), 0.4),
                      (PARTICLES_ADDITIVE_ROI, (1.2, 1.6, 0.5), (0.4, 0.2, 0.0), 0.25))
PARTICLES_BAND = 2                                       # the ticket's band: each rectangle shrunk by 2 px per side
PARTICLES_ROI_SCALE = 1.0                                # predeclared radiance scale
PARTICLES_SEEDS, PARTICLES_SEED_BLOCK, PARTICLES_SEED_BASE = 8, 4, 1000   # the ticket's 8 seeds 1000 + k, four per invocation (RB6)
PARTICLES_CANDIDATE, PARTICLES_RESEED_CASE = "clip-particles-light", "clip-particles-light-reseed"
PARTICLES_RESEED_ARGS = ("--debug-particles-corrupt", "reseed")
PARTICLES_CAPACITY = 30                                  # the pool is full at step 120 and every later birth is dropped (ticket 30 rule 3)


def _particles_camera():
    """(eye, right, up, forward) of the rig's camera, as glm::lookAt builds it (right = forward x world up, up = right x forward)."""
    def sub(a, b): return tuple(x - y for x, y in zip(a, b))
    def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    def unit(a):
        length = math.sqrt(sum(x * x for x in a))
        return tuple(x / length for x in a)
    forward = unit(sub(PARTICLES_TARGET, PARTICLES_EYE))
    right = unit(cross(forward, PARTICLES_UP))
    return PARTICLES_EYE, right, cross(right, forward), forward


def particles_project(point, width, height):
    """Continuous pixel coordinates (x right, y down; pixel (i, j) covers [i, i + 1) x [j, j + 1)) of a world point (decal_project's convention)."""
    eye, right, up, forward = _particles_camera()
    d = tuple(p - e for p, e in zip(point, eye))
    x, y, z = (sum(a * b for a, b in zip(d, axis)) for axis in (right, up, forward))
    tan_half = math.tan(math.radians(PARTICLES_FOV_Y_DEGREES) / 2.0)
    return ((x / (z * tan_half * width / height)) * 0.5 + 0.5) * width, (0.5 - 0.5 * y / (z * tan_half)) * height


def particles_rois(width=PARTICLES_WIDTH, height=PARTICLES_HEIGHT):
    """{ROI name: [x, y, w, h]}: each emitter's box grown by its disc radius on every axis (a screen-aligned disc lies inside), its 8 corners projected,
    the rectangle [floor(min x), floor(min y)] .. [ceil(max x), ceil(max y)] clamped to the image and inset by PARTICLES_BAND px per side; a pure
    function of the committed literals (RB7)."""
    rois = {}
    for name, centre, half, radius in PARTICLES_EMITTERS:
        corners = [particles_project((centre[0] + sx * (half[0] + radius), centre[1] + sy * (half[1] + radius), centre[2] + sz * (half[2] + radius)),
                                     width, height)
                   for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
        x0, x1 = max(0, math.floor(min(c[0] for c in corners))), min(width, math.ceil(max(c[0] for c in corners)))
        y0, y1 = max(0, math.floor(min(c[1] for c in corners))), min(height, math.ceil(max(c[1] for c in corners)))
        rect = [x0 + PARTICLES_BAND, y0 + PARTICLES_BAND, x1 - x0 - 2 * PARTICLES_BAND, y1 - y0 - 2 * PARTICLES_BAND]
        if rect[2] < 1 or rect[3] < 1:
            raise ValueError(f"ROI {name}: no rectangle left after the {PARTICLES_BAND} px band at {width}x{height}")
        rois[name] = rect
    return rois


def particles_config(width=PARTICLES_WIDTH, height=PARTICLES_HEIGHT):
    """The frozen ROI configuration of the particle clip (04's default `error-change` ghost kind; the sun moves every frame and the pool grows in
    frames 0-119, so both ROIs must change; no events: the clip has no cut)."""
    rois = particles_rois(width, height)
    return enforce_thresholds(make_config([make_roi(name, PARTICLES_ROI_SCALE, xywh=rois[name], require_change=True)
                                           for name in (PARTICLES_LIT_ROI, PARTICLES_ADDITIVE_ROI)]))


def particles_clip_command(binary, folder, seed, extra=(), width=PARTICLES_WIDTH, height=PARTICLES_HEIGHT, frames=PARTICLES_FRAMES):
    """Brief 35b's frozen clip command (pinned through the launcher by tests/test_particle_fog.cpp:1041-1054), `--offscreen` last."""
    folder = pathlib.Path(folder)
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", PARTICLES_SCENARIO, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "custom", "--post", "--upscaler", "native", "--resolution", f"{width}x{height}", "--frames", str(frames),
            "--warmup", "0", "--fixed-timestep", "--lighting-seed", str(seed), "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync",
            "--transparency", "on", "--particle-capacity", str(PARTICLES_CAPACITY), "--capture-linear-sequence", str(folder / "linear"),
            "--capture-linear-signal", "hdr", "--report", str(folder / "report.json"), *extra, "--offscreen"]


def particles_group(width=PARTICLES_WIDTH, height=PARTICLES_HEIGHT, frames=PARTICLES_FRAMES):
    """The candidate and the reseed case, judged against the control the seed blocks built."""
    def cases(out, binary):
        root = pathlib.Path(out) / PARTICLES_GROUP
        return [{"name": case, "folder": str(root / case), "env": {},
                 "command": particles_clip_command(binary, root / case, 1, extra, width, height, frames)}
                for case, extra in ((PARTICLES_CANDIDATE, ()), (PARTICLES_RESEED_CASE, PARTICLES_RESEED_ARGS))]

    return ClipGroup(name=PARTICLES_GROUP, owner=PARTICLES_OWNER, cases=cases, config=lambda: particles_config(width, height), control="control",
                     candidates=(PARTICLES_CANDIDATE,), negative_delay=1, control_seeds=PARTICLES_SEEDS, seeds=(), frames=frames)


def particles_seed_group(first, count, width=PARTICLES_WIDTH, height=PARTICLES_HEIGHT, frames=PARTICLES_FRAMES):
    """One block of control seeds `particles-control-<first>` ...; a block starts on an even seed and holds an even count (as glass_seed_group)."""
    if first < 0 or first % 2 or count < 2 or count % 2:
        raise ValueError(f"particles clip: a seed block starts on an even seed and holds an even count (got first {first}, count {count})")
    names = tuple(f"{PARTICLES_GROUP}-control-{k}" for k in range(first, first + count))

    def cases(out, binary):
        root = pathlib.Path(out) / PARTICLES_GROUP
        return [{"name": name, "folder": str(root / name), "env": {},
                 "command": particles_clip_command(binary, root / name, PARTICLES_SEED_BASE + first + i, (), width, height, frames)}
                for i, name in enumerate(names)]

    return ClipGroup(name=PARTICLES_GROUP, owner=PARTICLES_OWNER, cases=cases, config=lambda: particles_config(width, height), control="control",
                     candidates=(), negative_delay=1, control_seeds=count, seeds=names, frames=frames)


def particles_groups(width=PARTICLES_WIDTH, height=PARTICLES_HEIGHT, frames=PARTICLES_FRAMES):
    """`particles-seeds-<b>` (four seeds each) followed by `particles`; every entry shares the folder <out>/particles."""
    groups = {f"{PARTICLES_GROUP}-seeds-{b}": particles_seed_group(b * PARTICLES_SEED_BLOCK, PARTICLES_SEED_BLOCK, width, height, frames)
              for b in range(PARTICLES_SEEDS // PARTICLES_SEED_BLOCK)}
    groups[PARTICLES_GROUP] = particles_group(width, height, frames)
    return groups


CLIP_GROUPS.update(particles_groups())


# --- clip group decal (F16 ticket 42, runner side: brief 42b) ---------------------------------------------------------------------
# The decal temporal probe: the rig `decal-clip` (a colour / roughness decal that appears at update 60, moves 3 px per frame and is
# destroyed at update 180) judged on its HDR linear sequence against the per-frame converged control of the same configuration
# (denoiser off, 8 reflection samples, N seeds, halves A / B).  Arm A = the product (`decal-custom`); arm B = the fallback of brief 42
# behind PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1 (`decal-custom-key`); controls: 04's `stale-clip`, the engine's stale decal
# (`decal-stale`, `decal-stale-key`).  The group `decal` and its seed blocks are registered HERE (the module docstring above predates
# them).  The control seeds are captured in blocks of 8 (disk: brief 42b R8), one invocation each, every `decal-seeds-<b>` BEFORE
# `decal`: `f16_clip_check.py --run --only decal-seeds-<b> --out <f16_check out>/clip-decal` (b = 0 ... N / 8 - 1), then `--only decal`
# with the same `--out`.  The key `clip-decal` of tools/f16_keys/42.py judges `decal-stale` and the B arm.  The ROIs are computed from
# the rig's constants (analytic camera, floor footprint of the swept decal, analytic sphere, wall strip) before any run.
import math  # noqa: E402
import os  # noqa: E402

DECAL_GROUP, DECAL_OWNER, DECAL_SCENARIO = "decal", "42", "decal-clip"
DECAL_WIDTH, DECAL_HEIGHT, DECAL_FRAMES = 1280, 720, 240
DECAL_APPEAR, DECAL_DISAPPEAR = 60, 180            # DecalValidation::AppearUpdate / ClipDestroyUpdate (decal_validation.h:99-100)
DECAL_EYE, DECAL_TARGET, DECAL_UP = (0.0, 2.5, 4.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0)   # decal_validation.cpp:221-222
DECAL_FOV_Y_DEGREES = 60.0                         # the engine camera (src/app/engine.cpp:462)
DECAL_SPHERE_CENTRE, DECAL_SPHERE_RADIUS = (-2.0, 0.5, -0.5), 0.5   # decal_validation.cpp:226, :419
DECAL_SWEEP_X = (-1.5, -1.0 + 119.0 / 60.0 + 0.5)  # footprint x at frames 60 and 179: clipCentreX (decal_validation.cpp:446) -+ 0.5
DECAL_SWEEP_Z = (0.1, 1.1)                         # centre z 0.6 -+ the local y half size 0.5 turned onto world z by R_x(-90 deg) (:206)
DECAL_WALL_X, DECAL_WALL_Y, DECAL_WALL_Z = (-2.0, 2.0), (0.0, 1.0), -2.0   # the ticket's wall strip (wall plane :413-414)
DECAL_PATH_MARGIN, DECAL_SILHOUETTE_BAND = 4, 2    # the ticket's "plus 4 pixels" and "minus a 2-pixel silhouette band"
DECAL_ROI_SCALE = 1.0                              # predeclared radiance scale (R2)
DECAL_EVENT_WINDOW, DECAL_EVENT_STABLE = 16, 2     # the F15 clip events (tools/f15_clip_check.py:156)
DECAL_SEEDS_VARIABLE, DECAL_SEED_COUNTS, DECAL_SEED_BASE = "F16_CLIP_DECAL_SEEDS", (16, 32, 64), 1000
DECAL_SEED_BLOCK = 8                               # seeds per --run invocation (even: fold_seed's halves keep the global parity; R8)
DECAL_HISTORY_KEY_VARIABLE = "PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY"   # src/renderer/decal_probe.h:40
# Renderer switches read from the environment (src: getenv of PHOSPHOR_DIAGNOSTIC_* and PHOSPHOR_METALFX_UNVERIFIED /
# PHOSPHOR_METALFX_DENOISED_PLAIN_RELEASE, metalfx_lifetime.cpp:75, :182): refused while set (R10)
DECAL_REFUSED_PREFIXES = ("PHOSPHOR_DIAGNOSTIC_", "PHOSPHOR_METALFX_")
DECAL_CANDIDATE, DECAL_UNLIT_CASE = "decal-custom", "decal-clip-unlit-temporal"
# (name, --lighting-denoise, --lighting-seed, extra tokens, case env): brief 42's frozen cases (tests/test_decal_probe.cpp:1000-1013)
DECAL_CASES = (
    ("decal-custom", "custom", "1", (), {}),
    ("decal-stale", "custom", "1", ("--debug-decals-corrupt", "stale"), {}),
    ("decal-custom-key", "custom", "1", (), {DECAL_HISTORY_KEY_VARIABLE: "1"}),
    ("decal-stale-key", "custom", "1", ("--debug-decals-corrupt", "stale"), {DECAL_HISTORY_KEY_VARIABLE: "1"}),
    ("decal-raw", "off", "1", (), {}),
    ("decal-after-guides", "custom", "1", ("--debug-decals-corrupt", "after-guides"), {}),
)


def decal_seed_count(text):
    """The control seed count N of the environment variable: unset or empty -> 16; "16", "32", "64" -> that int; else None."""
    if text is None or text == "":
        return DECAL_SEED_COUNTS[0]
    return int(text) if text in tuple(str(n) for n in DECAL_SEED_COUNTS) else None


def decal_environment_problems(environ):
    """Refused renderer switches in `environ` (sorted) and an invalid seed count (R10, R9)."""
    problems = [f"{name} is set in the environment (run_cases passes it to every renderer process: unset it)"
                for name in sorted(environ) if name.startswith(DECAL_REFUSED_PREFIXES)]
    if decal_seed_count(environ.get(DECAL_SEEDS_VARIABLE)) is None:
        problems.append(f"{DECAL_SEEDS_VARIABLE} must be 16, 32 or 64 (got {environ.get(DECAL_SEEDS_VARIABLE)!r})")
    return problems


def _decal_camera():
    """(eye, right, up, forward) of the rig's camera, as glm::lookAt builds it (right = forward x world up, up = right x forward)."""
    def sub(a, b): return tuple(x - y for x, y in zip(a, b))
    def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    def unit(a):
        length = math.sqrt(sum(x * x for x in a))
        return tuple(x / length for x in a)
    forward = unit(sub(DECAL_TARGET, DECAL_EYE))
    right = unit(cross(forward, DECAL_UP))
    return DECAL_EYE, right, cross(right, forward), forward


def decal_project(point, width, height):
    """Continuous pixel coordinates (x right, y down; pixel (i, j) covers [i, i + 1) x [j, j + 1)) of a world point."""
    eye, right, up, forward = _decal_camera()
    d = tuple(p - e for p, e in zip(point, eye))
    x, y, z = (sum(a * b for a, b in zip(d, axis)) for axis in (right, up, forward))
    tan_half = math.tan(math.radians(DECAL_FOV_Y_DEGREES) / 2.0)
    return ((x / (z * tan_half * width / height)) * 0.5 + 0.5) * width, (0.5 - 0.5 * y / (z * tan_half)) * height


def decal_sphere_hit(px, py, width, height):
    """True when the ray through the centre of pixel (px, py) hits the analytic sphere."""
    eye, right, up, forward = _decal_camera()
    tan_half = math.tan(math.radians(DECAL_FOV_Y_DEGREES) / 2.0)
    nx, ny = (px + 0.5) / width * 2.0 - 1.0, 1.0 - (py + 0.5) / height * 2.0
    d = tuple(f + nx * tan_half * width / height * r + ny * tan_half * u for f, r, u in zip(forward, right, up))
    length = math.sqrt(sum(v * v for v in d))
    d = tuple(v / length for v in d)
    oc = tuple(e - c for e, c in zip(eye, DECAL_SPHERE_CENTRE))
    b = sum(a * v for a, v in zip(oc, d))
    return b * b - (sum(a * a for a in oc) - DECAL_SPHERE_RADIUS ** 2) > 0.0


def decal_sphere_right_edge(width, height):
    """Exact right edge (continuous x) of the sphere's silhouette: the screen column whose plane through the eye is tangent to it."""
    eye, right, _, forward = _decal_camera()
    c = tuple(s - e for s, e in zip(DECAL_SPHERE_CENTRE, eye))
    cr, cf = sum(a * b for a, b in zip(c, right)), sum(a * b for a, b in zip(c, forward))
    r2 = DECAL_SPHERE_RADIUS ** 2
    a = (cf * cr + math.sqrt(r2) * math.sqrt(cf * cf + cr * cr - r2)) / (cf * cf - r2)
    tan_half = math.tan(math.radians(DECAL_FOV_Y_DEGREES) / 2.0)
    return (a / (tan_half * width / height) * 0.5 + 0.5) * width


def decal_rois(width, height):
    """The three frozen ROI rectangles [x, y, w, h] of the decal clip at `width` x `height` (R1 of brief 42b)."""
    corners = [decal_project((x, 0.0, z), width, height) for x in DECAL_SWEEP_X for z in DECAL_SWEEP_Z]
    x0 = math.floor(min(c[0] for c in corners)) - DECAL_PATH_MARGIN
    x1 = math.ceil(max(c[0] for c in corners)) + DECAL_PATH_MARGIN
    y0 = math.floor(min(c[1] for c in corners)) - DECAL_PATH_MARGIN
    y1 = math.ceil(max(c[1] for c in corners)) + DECAL_PATH_MARGIN
    path = [x0, y0, x1 - x0, y1 - y0]
    band = DECAL_SILHOUETTE_BAND
    def interior(px, py):
        return all(decal_sphere_hit(px + i, py + j, width, height) for i in range(-band, band + 1) for j in range(-band, band + 1))
    cx, cy = decal_project(DECAL_SPHERE_CENTRE, width, height)
    px, py = math.floor(cx), math.floor(cy)
    if not interior(px, py):
        raise ValueError(f"the sphere has no interior pixel at {width}x{height}")
    half = 0
    while all(interior(px + i, py + j) for i in range(-half - 1, half + 2) for j in range(-half - 1, half + 2)
              if max(abs(i), abs(j)) == half + 1):
        half += 1
    far = [px - half, py - half, 2 * half + 1, 2 * half + 1]
    wall = {(x, y): decal_project((x, y, DECAL_WALL_Z), width, height) for x in DECAL_WALL_X for y in DECAL_WALL_Y}
    lo_x, hi_x = DECAL_WALL_X
    lo_y, hi_y = DECAL_WALL_Y
    wx0 = max(math.ceil(max(wall[(lo_x, lo_y)][0], wall[(lo_x, hi_y)][0])), math.ceil(decal_sphere_right_edge(width, height)) + band)
    wx1 = math.floor(min(wall[(hi_x, lo_y)][0], wall[(hi_x, hi_y)][0]))
    wy0 = math.ceil(max(wall[(lo_x, hi_y)][1], wall[(hi_x, hi_y)][1]))
    wy1 = math.floor(min(wall[(lo_x, lo_y)][1], wall[(hi_x, lo_y)][1]))
    rois = {"R_path": path, "R_far": far, "R_wall": [wx0, wy0, wx1 - wx0, wy1 - wy0]}
    for name, (x, y, w, h) in rois.items():
        if w < 1 or h < 1 or x < 0 or y < 0 or x + w > width or y + h > height:
            raise ValueError(f"ROI {name} {[x, y, w, h]} is empty or outside {width}x{height}")
    return rois


def decal_config(width=DECAL_WIDTH, height=DECAL_HEIGHT, appear=DECAL_APPEAR, disappear=DECAL_DISAPPEAR):
    """The frozen ROI configuration of the decal clip; events apply to all three ROIs (R3)."""
    rois = decal_rois(width, height)
    return enforce_thresholds(make_config(
        [make_roi("R_path", DECAL_ROI_SCALE, xywh=rois["R_path"], require_change=True),
         make_roi("R_far", DECAL_ROI_SCALE, xywh=rois["R_far"], require_change=False),
         make_roi("R_wall", DECAL_ROI_SCALE, xywh=rois["R_wall"], require_change=False)],
        [{"name": f"appear-{appear}", "frame": appear, "window": DECAL_EVENT_WINDOW, "stable_frames": DECAL_EVENT_STABLE},
         {"name": f"disappear-{disappear}", "frame": disappear, "window": DECAL_EVENT_WINDOW, "stable_frames": DECAL_EVENT_STABLE}]))


def decal_clip_command(binary, folder, denoise, seed, extra=(), width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES):
    """The frozen lit command of brief 42 (tests/test_decal_probe.cpp:271-293 builders), `--offscreen` last."""
    folder = pathlib.Path(folder)
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", DECAL_SCENARIO, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--reflections", "rt",
            "--ao", "rtao", "--lighting-denoise", denoise, "--atmosphere", "on", "--fog", "on", "--clouds", "on", "--post",
            "--upscaler", "native", "--resolution", f"{width}x{height}", "--frames", str(frames), "--warmup", "0", "--fixed-timestep",
            "--lighting-seed", seed, "--no-ui", "--no-vsync", "--no-gpu-timing", "--debug-lighting", "1", "--pipeline-sync",
            "--capture-linear-sequence", str(folder / "linear"), "--capture-linear-signal", "hdr", "--report", str(folder / "report.json"),
            *extra, "--offscreen"]


def decal_unlit_temporal_command(binary, folder, width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES):
    """The frozen unlit temporal-upscaler command of brief 42 (information only), `--offscreen` last."""
    folder = pathlib.Path(folder)
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", DECAL_SCENARIO, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "temporal", "--resolution", f"{width}x{height}",
            "--frames", str(frames), "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
            "--no-gpu-timing", "--pipeline-sync", "--capture-linear-sequence", str(folder / "linear"), "--capture-linear-signal", "hdr",
            "--report", str(folder / "report.json"), "--offscreen"]


def _decal_check_arguments(appear, disappear, frames):
    if not 0 < appear < disappear < frames:
        raise ValueError(f"decal clip: need 0 < appear < disappear < frames (got {appear}, {disappear}, {frames})")


def _decal_refuse_environment():
    problems = decal_environment_problems(os.environ)
    if problems:
        raise ValueError("clip group decal: " + "; ".join(problems))


DECAL_ATTACHED_CASE, DECAL_ATTACHED_SCENARIO = "decal-attached", "decal-attached"  # F16 ticket 41 (brief 41b): information case


def decal_attached_clip_command(binary, folder, width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES):  # F16 ticket 41 (brief 41b)
    """The lit command of the decal clip on the attached-panel scene of ticket 41 (information only)."""
    command = decal_clip_command(binary, folder, "custom", "1", (), width, height, frames)
    command[command.index("--material-scenario") + 1] = DECAL_ATTACHED_SCENARIO
    return command


def decal_group(seeds=DECAL_SEED_COUNTS[0], width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES, appear=DECAL_APPEAR,
                disappear=DECAL_DISAPPEAR):
    """The product and information cases, judged against the control the seed blocks built (no seed folded here)."""
    _decal_check_arguments(appear, disappear, frames)
    if seeds < 2 or seeds % 2:
        raise ValueError(f"decal clip: seeds must be even and at least 2 (got {seeds})")

    def cases(out, binary):
        _decal_refuse_environment()
        root = pathlib.Path(out) / DECAL_GROUP
        table = [{"name": name, "folder": str(root / name), "env": dict(env),
                  "command": decal_clip_command(binary, root / name, denoise, seed, extra, width, height, frames)}
                 for name, denoise, seed, extra, env in DECAL_CASES]
        table.append({"name": DECAL_UNLIT_CASE, "folder": str(root / DECAL_UNLIT_CASE), "env": {},
                      "command": decal_unlit_temporal_command(binary, root / DECAL_UNLIT_CASE, width, height, frames)})
        table.append({"name": DECAL_ATTACHED_CASE, "folder": str(root / DECAL_ATTACHED_CASE), "env": {},  # ticket 41 (brief 41b)
                      "command": decal_attached_clip_command(binary, root / DECAL_ATTACHED_CASE, width, height, frames)})
        return table

    return ClipGroup(name=DECAL_GROUP, owner=DECAL_OWNER, cases=cases, config=lambda: decal_config(width, height, appear, disappear),
                     control="control", candidates=(DECAL_CANDIDATE,), negative_delay=1, control_seeds=seeds, seeds=(), frames=frames)


def decal_seed_group(first, count, width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES, appear=DECAL_APPEAR,
                     disappear=DECAL_DISAPPEAR):
    """One block of control seeds `decal-control-<first>` ...; a block starts on an even seed so that run()'s per-group index keeps the
    parity of the seed (seed k lands in half A exactly when k is even, fold_seed)."""
    _decal_check_arguments(appear, disappear, frames)
    if first < 0 or first % 2 or count < 2 or count % 2:
        raise ValueError(f"decal clip: a seed block starts on an even seed and holds an even count (got first {first}, count {count})")
    names = tuple(f"decal-control-{k}" for k in range(first, first + count))

    def cases(out, binary):
        _decal_refuse_environment()
        root = pathlib.Path(out) / DECAL_GROUP
        return [{"name": name, "folder": str(root / name), "env": {},
                 "command": decal_clip_command(binary, root / name, "off", str(DECAL_SEED_BASE + first + i), ("--reflection-samples", "8"),
                                               width, height, frames)}
                for i, name in enumerate(names)]

    return ClipGroup(name=DECAL_GROUP, owner=DECAL_OWNER, cases=cases, config=lambda: decal_config(width, height, appear, disappear),
                     control="control", candidates=(), negative_delay=1, control_seeds=count, seeds=names, frames=frames)


def decal_groups(seeds=DECAL_SEED_COUNTS[0], block=DECAL_SEED_BLOCK, width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES,
                 appear=DECAL_APPEAR, disappear=DECAL_DISAPPEAR):
    """`decal-seeds-<b>` (one block each) followed by `decal`; every entry shares the folder <out>/decal."""
    if block < 2 or block % 2 or seeds % block:
        raise ValueError(f"decal clip: block must be even, at least 2 and divide seeds (got seeds {seeds}, block {block})")
    groups = {f"decal-seeds-{b}": decal_seed_group(b * block, block, width, height, frames, appear, disappear) for b in range(seeds // block)}
    groups[DECAL_GROUP] = decal_group(seeds, width, height, frames, appear, disappear)
    return groups


CLIP_GROUPS.update(decal_groups(decal_seed_count(os.environ.get(DECAL_SEEDS_VARIABLE)) or DECAL_SEED_COUNTS[0]))


if __name__ == "__main__":
    raise SystemExit(main())
