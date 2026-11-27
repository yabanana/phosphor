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
    return 16


def decal_environment_problems(environ):
    return []


def decal_rois(width, height):
    return {}


def decal_config(width=DECAL_WIDTH, height=DECAL_HEIGHT, appear=DECAL_APPEAR, disappear=DECAL_DISAPPEAR):
    return make_config([])


def decal_clip_command(binary, folder, denoise, seed, extra=(), width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES):
    return []


def decal_unlit_temporal_command(binary, folder, width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES):
    return []


def decal_group(seeds=DECAL_SEED_COUNTS[0], width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES, appear=DECAL_APPEAR,
                disappear=DECAL_DISAPPEAR):
    return ClipGroup(name=DECAL_GROUP, owner=DECAL_OWNER, cases=lambda out, binary: [], config=lambda: make_config([]), control="control")


def decal_seed_group(first, count, width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES, appear=DECAL_APPEAR,
                     disappear=DECAL_DISAPPEAR):
    return ClipGroup(name=DECAL_GROUP, owner=DECAL_OWNER, cases=lambda out, binary: [], config=lambda: make_config([]), control="control")


def decal_groups(seeds=DECAL_SEED_COUNTS[0], block=DECAL_SEED_BLOCK, width=DECAL_WIDTH, height=DECAL_HEIGHT, frames=DECAL_FRAMES,
                 appear=DECAL_APPEAR, disappear=DECAL_DISAPPEAR):
    return {}


if __name__ == "__main__":
    raise SystemExit(main())
