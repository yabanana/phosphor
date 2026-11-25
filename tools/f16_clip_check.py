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


def evaluate_group(group, out):
    """Every candidate against the control, and the control delayed against itself (must fail the ghost bound of some ROI)."""
    out = pathlib.Path(out)
    config = group.config()
    control = out / group.name / group.control / "linear"
    entry = {"group": group.name, "owner": group.owner, "candidates": {}, "negative": None}
    for name in group.candidates:
        entry["candidates"][name] = evaluate(control, out / group.name / name / "linear", config)
    negative = stale_clip(control, control, config, group.negative_delay)
    negative["fails_ghost"] = any(not row["checks"]["ghost_support"] for row in negative["rois"].values())
    negative["fails_gate"] = negative["fails_ghost"]  # the delayed control must exceed the ghost bound, not merely fail some check
    entry["negative"] = negative
    return entry


def verdict(entries):
    """(status, exit code): a negative control that does not fail first, then the judged cases."""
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


if __name__ == "__main__":
    raise SystemExit(main())
