#!/usr/bin/env python3
"""Reference for the temporal signals of the motion-rest lighting scene.

The renderer draws every scene instant many times (--settled-reference); the mean of the repeats is what a moving frame of that
instant would converge to.  Nothing here starts the renderer.

  plan OUT                        command lines: reference, one-view and two-view candidate of every signal
  reduce RAW OUT --signal NAME    OUT/{mean,variance,first,second}: one frame per instant; deletes the raw frames
  judge REFERENCE CANDIDATE       temporal_light_metrics on the protocol's segments and regions (view 0 only)

variance is the noise of one repeat, which is lost with the raw frames.  judge does not read it: the gate on the noise of a shorter
history (.scratch/refactoring/tickets/45a-local-motion.md) does.
judge first compares two independent estimates of the reference with the RMSE limits; if they differ more, the signal has no
reference.  The estimates are first and second, the means of the two halves of the averaged repeats.  A signal whose repeats
are one recursive history has no independent halves: its protocol names noise_instants, instants of one still pose, each
rendered from a restarted history, and neighbouring means are compared.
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


def clip(folder, instants):
    files, ids = metrics.clip_files(folder)
    if ids != list(range(instants)):
        raise ValueError(f"{folder}: the clip needs the frames 0..{instants - 1}")
    return files


def compare(reference, candidate, frames, config):
    return metrics.analyse_clips(map(metrics.read_pfm, reference), map(metrics.read_pfm, candidate), config, frames)


def judge(reference, candidate, protocol, signal, views=1):
    """`reference` is the folder reduce wrote.  A candidate with `views` temporal views renders view 0 on the frames divisible by
    it; only those have a reference."""
    instants, spec = protocol["instants"], protocol["signals"][signal]
    means = clip(Path(reference) / "mean", instants)
    # The support ghost reads a static bias under a monotone trend as lag; the ghost gates on the change of the error.
    rois = [{"name": name, "normalized": box, "scale": spec["scale"], "thresholds": protocol["thresholds"],
             "ghost_metric": "error-change"} for name, box in protocol["rois"].items()]
    config = {key: protocol[key] for key in ("linear", "frozen_before_run", "reconstruction_support_radius")}
    config["rois"] = rois
    result = {"signal": signal, "views": views}
    if views == 2:
        result["unjudged_views"] = [1]

    if "noise_instants" in spec:
        first, end = spec["noise_instants"]
        estimates, frames = (means[first:end - 1], means[first + 1:end]), range(first, end - 1)
    else:
        estimates = [clip(Path(reference) / half, instants) for half in ("first", "second")]
        frames = range(instants)
    noise = compare(*estimates, frames, config)["regions"]
    result["reference_noise"] = {name: {key: region["metrics"][key] for key in ("linear_rmse_p95", "linear_rmse_max")}
                                 for name, region in noise.items()}
    if not all(region["checks"]["spatial_p95"] and region["checks"]["worst_frame"] for region in noise.values()):
        return result | {"state": "no reference"}

    candidates = clip(candidate, instants)
    # A segment starts before its event: the change-of-error ghost needs two earlier judged frames.
    segments = []
    for first, end in protocol["segments"]:
        frames = [i for i in range(first, end) if i % views == 0]
        config["events"] = [e for e in protocol["events"] if first <= e["frame"] < end]
        judged = compare([means[i] for i in frames], [candidates[i] for i in frames], frames, config)
        segments.append({"frames": [first, end], "passed": judged["passed"], "regions": judged["regions"]})
    return result | {"passed": all(s["passed"] for s in segments), "segments": segments}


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
            return 0 if result.get("passed") else 1
    except (ValueError, OSError) as error:
        print(f"temporal reference failure: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
