#!/usr/bin/env python3
"""Reference for the temporal signals of the motion-rest lighting scene.

The renderer draws every scene instant many times (--settled-reference); the mean of the repeats is what a moving frame of that
instant would converge to.  Nothing here starts the renderer.

  plan OUT                        command lines: reference, one-view and two-view candidate of every signal
  reduce RAW OUT --signal NAME    OUT/{mean,variance,first,second}: one frame per instant; deletes the raw frames
  judge REFERENCE CANDIDATE       temporal_light_metrics on the protocol's segments and regions (view 0 only)

first and second are the means of the two halves of the averaged repeats: judging one against the other measures the noise left
in the reference.
"""
from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import math
from operator import add, mul
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pfm  # noqa: E402
import temporal_light_metrics as metrics  # noqa: E402

PROTOCOL = Path(__file__).resolve().parent / "testdata" / "temporal_reference_protocol.json"


def commands(protocol, app, out):
    instants, repeats = protocol["instants"], protocol["repeats"]
    for name, signal in protocol["signals"].items():
        base = [app, *protocol["common"], *signal.get("flags", []), "--capture-linear-signal", signal["capture"]]

        def run(folder, frames, *extra):
            # The extra flags come last: they replace a flag of the common set.
            return [*base, *extra, "--frames", str(frames), "--capture-linear-sequence", str(Path(out) / name / folder)]

        yield run("raw", instants * repeats, "--settled-reference", str(repeats), *signal["reference"])
        yield run("candidate", instants)
        yield run("two-views", instants, "--temporal-views", "2")


def reduce(raw, out, repeats, last, keep_raw=False):
    """Mean, variance and half means of the last `last` of the `repeats` captures of every instant."""
    if not 2 <= last <= repeats or last % 2:
        raise ValueError(f"the averaged repeats must be an even number in 2..{repeats}, not {last}")
    files, ids = metrics.clip_files(raw)
    if ids != list(range(len(ids))) or len(ids) % repeats:
        raise ValueError(f"{raw}: missing repeat: {len(ids)} frames are not whole instants of {repeats} counted from 0")
    folders = [Path(out) / name for name in ("mean", "variance", "first", "second")]
    for folder in folders:
        folder.mkdir(parents=True)
    half = last // 2
    for instant in range(len(ids) // repeats):
        group = files[(instant + 1) * repeats - last:(instant + 1) * repeats]
        extent, sums, squares = None, [], None
        for part in (group[:half], group[half:]):
            total = None
            for path in part:
                width, height, values = pfm.read(path)
                if extent is None:
                    extent, squares = (width, height), [0.0] * len(values)
                if (width, height) != extent:
                    raise ValueError(f"{path}: extent differs from the other repeats")
                total = list(map(add, total, values)) if total else list(values)
                squares = list(map(add, squares, map(mul, values, values)))
            sums.append(total)
        mean = [(a + b) / last for a, b in zip(*sums)]
        if not all(map(math.isfinite, mean)):
            raise ValueError(f"{raw}: nonfinite pixels in instant {instant}")
        variance = (max(0.0, s / last - m * m) for s, m in zip(squares, mean))
        images = (mean, variance, (v / half for v in sums[0]), (v / half for v in sums[1]))
        for folder, image in zip(folders, images):
            pfm.write(folder / f"frame-{instant:06d}.pfm", *extent, array("f", image))
    if not keep_raw:
        for path in files:
            path.unlink()


def judge(reference, candidate, protocol, signal, views=1):
    """A candidate with `views` temporal views renders view 0 on the frames divisible by it; only those have a reference."""
    expected = list(range(protocol["instants"]))
    references, reference_ids = metrics.clip_files(reference)
    candidates, candidate_ids = metrics.clip_files(candidate)
    if reference_ids != expected or candidate_ids != expected:
        raise ValueError(f"both clips need the frames 0..{expected[-1]}")
    rois = [{"name": name, "normalized": box, "scale": protocol["signals"][signal]["scale"],
             "thresholds": protocol["thresholds"]} for name, box in protocol["rois"].items()]
    segments = []
    for first, end in protocol["segments"]:
        frames = [i for i in range(first, end) if i % views == 0]
        config = {key: protocol[key] for key in ("linear", "frozen_before_run", "reconstruction_support_radius")}
        config.update(rois=rois, events=[e for e in protocol["events"] if first <= e["frame"] < end])
        result = metrics.analyse_clips((metrics.read_pfm(references[i]) for i in frames),
                                       (metrics.read_pfm(candidates[i]) for i in frames), config, frames)
        segments.append({"frames": [first, end], "passed": result["passed"], "regions": result["regions"]})
    return {"signal": signal, "views": views, "passed": all(s["passed"] for s in segments), "segments": segments}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    plan = modes.add_parser("plan")
    plan.add_argument("out")
    plan.add_argument("--app", default="build/app/phosphor")
    reducer = modes.add_parser("reduce")
    reducer.add_argument("raw")
    reducer.add_argument("out")
    reducer.add_argument("--last", type=int, help="average fewer repeats than the protocol (control of the reference noise)")
    reducer.add_argument("--keep-raw", action="store_true")
    judger = modes.add_parser("judge")
    judger.add_argument("reference")
    judger.add_argument("candidate")
    judger.add_argument("--views", type=int, choices=(1, 2), default=1)
    judger.add_argument("--output", required=True)
    text = PROTOCOL.read_bytes()
    protocol = json.loads(text)
    for mode in (reducer, judger):
        mode.add_argument("--signal", required=True, choices=protocol["signals"])
    args = parser.parse_args(argv)
    try:
        if args.mode == "plan":
            for command in commands(protocol, args.app, args.out):
                print(shlex.join(command))
        elif args.mode == "reduce":
            last = args.last or protocol["signals"][args.signal]["average_last"]
            reduce(args.raw, args.out, protocol["repeats"], last, args.keep_raw)
        else:
            result = judge(args.reference, args.candidate, protocol, args.signal, args.views)
            result["protocol_sha256"] = hashlib.sha256(text).hexdigest()
            Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
            return 0 if result["passed"] else 1
    except (ValueError, OSError) as error:
        print(f"temporal reference failure: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
