#!/usr/bin/env python3
"""F17 ticket 09d: the float64 mean of a capture sequence and the analytic validators of the accumulation reference."""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys


def read_pfm(path):
    """float64 (H, W, 3), row 0 at the top (the file stores the bottom row first)."""
    import re
    import numpy as np
    raw = pathlib.Path(path).read_bytes()
    match = re.match(rb"(P[Ff])\s+(\d+)\s+(\d+)\s+(\S+)\s", raw)
    if not match or match.group(1) != b"PF":
        raise ValueError(f"{path}: not a colour PFM")
    try:
        scale = float(match.group(4))
    except ValueError:
        scale = 0.0
    if scale != -1.0:
        raise ValueError(f"{path}: PFM scale {match.group(4).decode(errors='replace')!r}, only little-endian -1.0 is read")
    width, height = int(match.group(2)), int(match.group(3))
    data = raw[match.end():]
    if len(data) != width * height * 12:
        raise ValueError(f"{path}: PFM payload is {len(data)} bytes, expected {width * height * 12}")
    image = np.frombuffer(data, dtype="<f4").reshape(height, width, 3)
    if not np.all(np.isfinite(image)):
        raise ValueError(f"{path}: PFM holds a value that is not finite")
    return np.ascontiguousarray(image[::-1]).astype(np.float64)


def write_pfm(path, image):
    """Writes the image (H, W, 3, row 0 at the top) as float32, bottom row first."""
    import numpy as np
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("a PFM image is (H, W, 3)")
    header = b"PF\n%d %d\n-1.0\n" % (image.shape[1], image.shape[0])
    pathlib.Path(path).write_bytes(header + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes())


def mean_of(paths):
    """Float64 sum in the given order, one division by the number of frames."""
    paths = list(paths)
    if not paths:
        raise ValueError("no frames")
    total = None
    first = None
    for path in paths:
        image = read_pfm(path)
        size = (image.shape[1], image.shape[0])
        if total is None:
            first = size
            total = image
            continue
        if size != first:
            raise ValueError(f"frame {os.path.basename(str(path))} is {size[0]}x{size[1]}, expected {first[0]}x{first[1]}")
        total = total + image
    return total / len(paths)


def luminance(image):
    return 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]


def moments(image, background=0.0):
    import numpy as np
    weight = np.maximum(luminance(image) - background, 0.0)
    total = float(weight.sum())
    if total == 0.0:
        raise ValueError("no marker in the window")
    height, width = weight.shape
    px = np.arange(width, dtype=np.float64)[None, :] + 0.5
    py = np.arange(height, dtype=np.float64)[:, None] + 0.5
    cx = float((weight * px).sum() / total)
    cy = float((weight * py).sum() / total)
    dx = px - cx
    dy = py - cy
    cxx = float((weight * dx * dx).sum() / total)
    cyy = float((weight * dy * dy).sum() / total)
    cxy = float((weight * dx * dy).sum() / total)
    r2 = dx * dx + dy * dy
    m2 = float((weight * r2).sum() / total)
    m4 = float((weight * r2 * r2).sum() / total)
    return {"sum": total, "cx": cx, "cy": cy, "cxx": cxx, "cyy": cyy, "cxy": cxy, "m2": m2, "m4": m4,
            "flatness": m4 / (m2 * m2)}


def predicted_coc_px(fov_y_deg, sensor_height_m, f_number, focus_distance_m, distance_m, target_height_px):
    """Signed circle-of-confusion diameter in pixels (D06); negative in front of the focus plane."""
    f = sensor_height_m / (2.0 * math.tan(math.radians(fov_y_deg) / 2.0))
    aperture = f / f_number
    s = focus_distance_m
    z = distance_m
    c = aperture * f * (z - s) / (z * (s - f))
    return c * target_height_px / sensor_height_m


def predicted_blur_px(motion_px, render_size_px, output_size_px, shutter_fraction):
    """(vx, vy, length) of the blur segment in output pixels (D10)."""
    vx = motion_px[0] * (output_size_px[0] / render_size_px[0]) * shutter_fraction
    vy = motion_px[1] * (output_size_px[1] / render_size_px[1]) * shutter_fraction
    return (vx, vy, math.sqrt(vx * vx + vy * vy))


def measure_disc(image, background=0.0, point_variance_px2=0.0):
    m = moments(image, background)
    diameter = 4.0 * math.sqrt(max((m["cxx"] + m["cyy"]) / 2.0 - point_variance_px2, 0.0))
    return {"diameter_px": float(diameter), "flatness": float(m["flatness"]), "centre": [float(m["cx"]), float(m["cy"])]}


def measure_segment(image, background=0.0):
    m = moments(image, background)
    gap = 2.0 * math.sqrt(((m["cxx"] - m["cyy"]) / 2.0) ** 2 + m["cxy"] ** 2)
    angle = math.degrees(0.5 * math.atan2(2.0 * m["cxy"], m["cxx"] - m["cyy"]))
    return {"length_px": float(math.sqrt(12.0 * gap)), "angle_deg": float(angle), "centre": [float(m["cx"]), float(m["cy"])]}


def segment_bias(subframes):
    """sqrt(1 - 1/n^2): the measured length of n equally spaced sub-frames over the path length."""
    if subframes < 1:
        raise ValueError(f"subframes must be >= 1, got {subframes}")
    return math.sqrt(1.0 - 1.0 / (subframes * subframes))


def validate_disc(image, predicted_px, tolerance_px, flatness_tolerance, background=0.0, point_variance_px2=0.0):
    result = measure_disc(image, background, point_variance_px2)
    error = abs(result["diameter_px"] - abs(predicted_px))
    result["predicted_px"] = float(predicted_px)
    result["error_px"] = float(error)
    result["pass"] = bool(error <= tolerance_px and abs(result["flatness"] - 4.0 / 3.0) <= flatness_tolerance)
    return result


def validate_segment(image, predicted_px, tolerance_px, background=0.0, subframes=None):
    result = measure_segment(image, background)
    expected = predicted_px if subframes is None else predicted_px * segment_bias(subframes)
    error = abs(result["length_px"] - expected)
    result["predicted_px"] = float(predicted_px)
    result["expected_px"] = float(expected)
    result["error_px"] = float(error)
    result["pass"] = bool(error <= tolerance_px)
    return result


def _cmd_disc(args):
    image = read_pfm(args.image)
    predicted = predicted_coc_px(args.fov_y, args.sensor_height, args.f_number, args.focus_distance, args.distance,
                                 image.shape[0])
    result = validate_disc(image, predicted, args.tolerance_px, args.flatness_tolerance, args.background,
                           args.point_variance)
    print(json.dumps(result))
    return 0 if result["pass"] else 1


def _cmd_segment(args):
    image = read_pfm(args.image)
    _, _, length = predicted_blur_px(args.motion, args.render, args.output, args.shutter)
    result = validate_segment(image, length, args.tolerance_px, args.background, args.subframes)
    print(json.dumps(result))
    return 0 if result["pass"] else 1


def _cmd_mean(args):
    out = pathlib.Path(args.out)
    if out.exists():
        print(f"error: {out} exists", file=sys.stderr)
        return 2
    if args.sequence:
        if args.files:
            print("error: give --sequence or files, not both", file=sys.stderr)
            return 2
        folder = pathlib.Path(args.sequence)
        paths = sorted(str(p) for p in folder.iterdir() if p.name.endswith(".pfm"))
    else:
        paths = list(args.files)
    mean = mean_of(paths)
    write_pfm(out, mean)
    height, width = mean.shape[0], mean.shape[1]
    record = {"schema": "phos.f17-accumulate.v1", "frames": len(paths), "width": width, "height": height,
              "inputs": [os.path.basename(p) for p in paths]}
    out.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"mean of {len(paths)} frames {width}x{height}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="f17_accumulate.py")
    sub = parser.add_subparsers(dest="command", required=True)
    mean = sub.add_parser("mean")
    mean.add_argument("--out", required=True)
    mean.add_argument("--sequence")
    mean.add_argument("files", nargs="*")
    disc = sub.add_parser("disc")
    disc.add_argument("--image", required=True)
    disc.add_argument("--fov-y", type=float, required=True)
    disc.add_argument("--sensor-height", type=float, required=True)
    disc.add_argument("--f-number", type=float, required=True)
    disc.add_argument("--focus-distance", type=float, required=True)
    disc.add_argument("--distance", type=float, required=True)
    disc.add_argument("--tolerance-px", type=float, required=True)
    disc.add_argument("--flatness-tolerance", type=float, required=True)
    disc.add_argument("--background", type=float, default=0.0)
    disc.add_argument("--point-variance", type=float, default=0.0)
    segment = sub.add_parser("segment")
    segment.add_argument("--image", required=True)
    segment.add_argument("--motion", type=float, nargs=2, required=True)
    segment.add_argument("--render", type=float, nargs=2, required=True)
    segment.add_argument("--output", type=float, nargs=2, required=True)
    segment.add_argument("--shutter", type=float, required=True)
    segment.add_argument("--tolerance-px", type=float, required=True)
    segment.add_argument("--background", type=float, default=0.0)
    segment.add_argument("--subframes", type=int)
    args = parser.parse_args(argv)
    handler = {"mean": _cmd_mean, "disc": _cmd_disc, "segment": _cmd_segment}[args.command]
    try:
        return handler(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
