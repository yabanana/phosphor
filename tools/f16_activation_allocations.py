#!/usr/bin/env python3
"""F16 ticket 22, box "GPU allocations during measured frames" (closure round): the allocation check of a finished activation run.

  python3 -I tools/f16_activation_allocations.py declared --report R.json [--log ENGINE.log] [--warmup 120]
  python3 -I tools/f16_activation_allocations.py runtime  --report R.json --log ENGINE.log --warmup 120 --toggle-every 150 [--trace T.csv]

The ticket's wording: `GPU allocations` during measured frames: 0 on `declared=1`; on the run-time case only at the first activation, listed
with their frame index.  The engine already prints that list: one `TRANSPARENCY-ACTIVATION frame F | allocations N | measured 0|1` line per
marked frame (src/renderer/blend_gate.h, F = the produced frame index, warm-up included) and the end-of-run `TRANSPARENCY-GATE ...` line;
the report's `gpu_allocations` counts the measured frames only.  This tool judges a finished run of either rig (no GPU, no lock):

  declared  `gpu_allocations == 0`, no `measured 1` activation line (a `measured 0` line is a warm-up allocation of the deferred lists and
            is listed), and the gate line, if printed, has `held-frames 0` (a declared scene never defers).
  runtime   (a) `gpu_allocations` equals the sum of N over the `measured 1` lines: every allocation of a measured frame is listed with its
            frame index; (b) at least one `measured 1` line exists; (c) every `measured 1` line lies in the FIRST activation: the produced
            frames [T1, A], T1 = the first toggle frame >= warm-up (the edit frame of toggle k is k * every - 1, 22's R23) and A the frame
            its held edit APPLIES (review 2 of WP EXCL: the gate line's held-frames count the whole run, a later held edit included, so
            T1 + held-frames is not A; the rule is tools/f16_activation_gate.py first_activation_end, the O7 twin's: the last held frame of
            the run's own frame trace (`--trace`, default `trace.csv` beside the report; its indexes are measured ones, produced = warm-up +
            index) plus one, else T1 + held-frames capped before the next logged flip when several edits applied); the later edits (the
            OPAQUE edit, the next BLEND edit) find every pipeline cached and allocate nothing (22's R4); (d) the gate line's
            activation-allocations equals the sum over ALL lines (the engine's own sum); (e) the schedule held: an `ACTIVATION RIG TIMEOUT`
            line in the log (the engine then exits 1) or a first activation still held at the last frame of the run is NOT MET (exit 1).

The listing is printed first (frame index, measured index = F - warm-up, N), so a failure shows where the allocations happened.  A run is
valid only when the log ends with `EXIT 0` (or `EXIT 1` after an `ACTIVATION RIG TIMEOUT` line: a cut schedule, not met) and the report parses;
otherwise exit 3.
Negative control: the same `declared` judgement on a `--warmup 0` run of the declared rig (the measurement starts before frame 0, so the
first frames' allocations are counted: 15 in the final battery's 6.22c.d1) must exit 1.
Exit: 0 met, 1 not met, 2 usage, 3 invalid input.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_activation_gate as gate  # noqa: E402  (the line formats: GATE_LINE, ACTIVATION_LINE, EXIT_LINE)

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3


class Invalid(Exception):
    pass


def read_log(path):
    try:
        lines = pathlib.Path(path).read_text(errors="replace").splitlines()
    except OSError as problem:
        raise Invalid(f"cannot read the log {path}: {problem}")
    meaningful = [line for line in lines if line.strip()]
    cut_run = bool(meaningful) and meaningful[-1].strip() == "EXIT 1" and any(gate.TIMEOUT_LINE.fullmatch(line.strip()) for line in lines)
    if not meaningful or (meaningful[-1].strip() != "EXIT 0" and not cut_run):
        raise Invalid(f"the log {path} does not end with the EXIT 0 marker (last line: {meaningful[-1][:80] if meaningful else 'none'!r})")
    activations, gate_line = [], None
    for line in lines:
        match = gate.ACTIVATION_LINE.fullmatch(line.strip())
        if match:
            activations.append({"frame": int(match.group(1)), "allocations": int(match.group(2)), "measured": int(match.group(3))})
        match = gate.GATE_LINE.fullmatch(line.strip())
        if match:
            gate_line = dict(zip(("held_frames", "applies", "applied_absent_frames", "uncovered_blend_frames", "activation_allocations"),
                                 map(int, match.groups())))
    return activations, gate_line


def read_allocations(path):
    try:
        report = json.loads(pathlib.Path(path).read_text())
        value = report["gpu_allocations"]
    except (OSError, ValueError, KeyError) as problem:
        raise Invalid(f"cannot read gpu_allocations from {path}: {problem!r}")
    if isinstance(value, bool) or not isinstance(value, int):
        raise Invalid(f"gpu_allocations of {path} is {value!r}, not an integer")
    return value


def read_schedule(path):
    """(the logged flip frames, the `ACTIVATION RIG TIMEOUT` lines) of the engine log."""
    try:
        text = pathlib.Path(path).read_text(errors="replace")
    except OSError as problem:
        raise Invalid(f"cannot read the log {path}: {problem}")
    return gate.toggle_lines(text), [line.strip() for line in text.splitlines() if gate.TIMEOUT_LINE.fullmatch(line.strip())]


def read_frames(path):
    """The report's `frames` (the measured frame count), or None."""
    try:
        value = json.loads(pathlib.Path(path).read_text()).get("frames")
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def read_held(path, warmup):
    """(the PRODUCED frames the trace flags held, the run's produced frame count) of a frame trace (measured indexes + warm-up)."""
    try:
        frames, _ = gate.read_trace(path)
    except gate.InvalidRun as problem:
        raise Invalid(str(problem))
    if not frames:
        raise Invalid(f"{path}: no frame rows")
    return [warmup + index for index, row in sorted(frames.items()) if row["flags"] & gate.HELD_FLAG], warmup + len(frames)


def first_toggle_frame(warmup, every):
    """The produced index of the first edit at or after the warm-up: toggle k edits at k * every - 1 (22's R23)."""
    if every < 1:
        raise Invalid("--toggle-every must be at least 1")
    k = max(1, -(-(warmup + 1) // every))  # smallest k with k * every - 1 >= warmup
    return k * every - 1


def listing(activations, warmup):
    return [f"  TRANSPARENCY-ACTIVATION frame {a['frame']} (measured index {a['frame'] - warmup}) | allocations {a['allocations']} | "
            f"measured {a['measured']}" for a in activations] or ["  no TRANSPARENCY-ACTIVATION line"]


def judge_declared(allocations, activations, gate_line):
    reasons = []
    if allocations != 0:
        reasons.append(f"gpu_allocations {allocations}, expected 0 on the declared rig")
    measured = [a for a in activations if a["measured"] == 1]
    if measured:
        reasons.append("measured activation line(s) on the declared rig: " + ", ".join(
            f"frame {a['frame']} ({a['allocations']})" for a in measured))
    if gate_line is not None and gate_line["held_frames"] != 0:
        reasons.append(f"the gate line has held-frames {gate_line['held_frames']}, a declared scene never defers")
    return reasons


def first_window(gate_line, warmup, every, schedule=None):
    """(T1, A, why, source): the first activation's produced frames [T1, A] (gate.first_activation_end: the apply frame from the run's
    frame trace, else T1 + the gate line's held-frames capped before the next flip); A None with `why` when the held edit never applied.
    `schedule` is None (the gate line alone) or {"toggles", "held", "frames", "cut"}."""
    schedule = schedule or {}
    first = first_toggle_frame(warmup, every)
    held, applies = (gate_line["held_frames"], gate_line["applies"]) if gate_line is not None else (0, 0)
    end, why = gate.first_activation_end(first, held, applies, schedule.get("toggles", []), schedule.get("held"), schedule.get("frames"))
    return first, end, why, ("the run's frame trace" if schedule.get("held") is not None else "the gate line's held-frames")


def judge_runtime(allocations, activations, gate_line, warmup, every, schedule=None):
    reasons = []
    measured = [a for a in activations if a["measured"] == 1]
    total = sum(a["allocations"] for a in measured)
    if allocations != total:
        reasons.append(f"gpu_allocations {allocations} differs from the sum of the measured activation lines {total}: "
                       "an allocation of a measured frame is not listed")
    if not measured:
        reasons.append("no measured activation line: the first activation allocated nothing in the measured frames, so the "
                       "run did not exercise the activation (a toggle inside the warm-up?)")
    for line in (schedule or {}).get("cut", []):
        reasons.append(f"the run's schedule was cut, the held edit never applied: {line}")
    first, end, why, _ = first_window(gate_line, warmup, every, schedule)
    if end is None:
        if not (schedule or {}).get("cut"):
            reasons.append(f"the first activation (first edit at frame {first}) never completed: {why}")
    else:
        outside = [a for a in measured if not first <= a["frame"] <= end]
        if outside:
            reasons.append(f"allocation(s) outside the first activation [{first}, {end}] (the first edit at frame {first}, its held edit "
                           f"applies at frame {end}): " + ", ".join(f"frame {a['frame']} ({a['allocations']})" for a in outside))
    if gate_line is not None:
        every_line = sum(a["allocations"] for a in activations)
        if gate_line["activation_allocations"] != every_line:
            reasons.append(f"the gate line's activation-allocations {gate_line['activation_allocations']} differs from the sum of every "
                           f"activation line {every_line}")
    return reasons


def build_parser():
    parser = argparse.ArgumentParser(prog="f16_activation_allocations.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["declared", "runtime"])
    parser.add_argument("--report", required=True, type=pathlib.Path)
    parser.add_argument("--log", type=pathlib.Path, default=None,
                        help="the run's stdout (EXIT 0 last); optional only for `declared`, which then judges gpu_allocations alone")
    parser.add_argument("--warmup", type=int, default=gate.WARMUP, help="warm-up frames of the run (default 120, the activation script's)")
    parser.add_argument("--toggle-every", type=int, default=None, help="runtime: the --material-toggle-every of the run")
    parser.add_argument("--trace", type=pathlib.Path, default=None,
                        help="runtime: the run's --frame-trace CSV (default: trace.csv beside the report, when it exists); its FrameHeldBlend "
                             "flags place the apply frame of the first activation")
    return parser


def main(argv=None):
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as stop:
        return EXIT_USAGE if stop.code not in (0, None) else EXIT_MET
    if args.warmup < 0 or (args.mode == "runtime" and (args.toggle_every is None or args.log is None)):
        print("usage: runtime needs --toggle-every N and --log, and --warmup must not be negative", file=sys.stderr)
        return EXIT_USAGE
    try:
        activations, gate_line = read_log(args.log) if args.log is not None else ([], None)
        allocations = read_allocations(args.report)
        print(f"{args.mode}: gpu_allocations {allocations} (the report counts the measured frames), warm-up {args.warmup}; "
              f"gate line: {gate_line if gate_line is not None else 'none'}")
        print("\n".join(listing(activations, args.warmup)))
        schedule = None
        if args.mode == "runtime":
            toggles, cut = read_schedule(args.log)
            trace = args.trace if args.trace is not None else args.report.parent / "trace.csv"
            held, frames = read_held(trace, args.warmup) if args.trace is not None or trace.is_file() else (None, None)
            if frames is None:
                measured_frames = read_frames(args.report)
                frames = args.warmup + measured_frames if measured_frames is not None else None
            schedule = {"toggles": toggles, "held": held, "frames": frames, "cut": cut}
        reasons = (judge_declared(allocations, activations, gate_line) if args.mode == "declared"
                   else judge_runtime(allocations, activations, gate_line, args.warmup, args.toggle_every, schedule))
        if args.mode == "runtime":
            first, end, why, source = first_window(gate_line, args.warmup, args.toggle_every, schedule)
            print(f"first activation window: produced frames [{first}, {end if end is not None else 'never applied'}] (from {source})")
    except Invalid as problem:
        print(f"invalid: {problem}")
        return EXIT_INVALID
    if reasons:
        for reason in reasons:
            print(f"not met: {reason}")
        return EXIT_FAILED
    print("met")
    return EXIT_MET


if __name__ == "__main__":
    raise SystemExit(main())
