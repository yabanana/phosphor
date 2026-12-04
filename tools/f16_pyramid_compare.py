#!/usr/bin/env python3
"""F16 ticket 23: the numpy evaluator of PYR-1 (decision 12), the judge of one arm of tools/f16_pyramid_check.py.

  python3 -I tools/f16_pyramid_compare.py DIR WIDTHxHEIGHT      (through uv with numpy: see tools/f16_pyramid_check.py)

DIR holds `opaque.pfm` (the lit and fogged opaque image the pyramid reads) and `level<k>.pfm` for k = 0 .. L - 1 (the engine's own
levels, `--capture-linear-signal opaque-pyramid --capture-linear-level k`).  The twin is the independent filter of ticket 25
(tools/f16_raster_reference.py `source_level`, `reduce_level`, `level_sizes`: imported, never re-implemented):

  level 0       the clamped source converted to half by truncation, as the GPU texture write (source_level), against the engine's level 0,
                distance in half ULPs (the ordered key of the uint16
                pattern, +0 and -0 equal); met when the largest distance is at most the `level0_ulp` of the threshold object
  level k >= 1  the twin applied to the engine's OWN level k - 1 (as float16) against the engine's level k, relative difference in
                float64 with the absolute floor of the threshold object; met when the largest one is at most `relative`

The threshold values come from tools/f16_thresholds.json through f16_check.THRESHOLDS["gates"][THRESHOLD_KEY], read at call time:
no number of the gate is written in this file.  The last line printed is one JSON object
{"resolution", "threshold", "level0", "levels", "met", "failures"}; the exit status is 0 whether the arm is met or not (the verdict
is the backend's), 2 for a missing file or a bad argument.
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402
import f16_raster_reference as rr  # noqa: E402
from f12_reference import read_pfm  # noqa: E402

import numpy as np  # noqa: E402

THRESHOLD_KEY = "pyr1"


class MissingFile(Exception):
    """A capture the evaluation needs is not in the folder (exit 2)."""


def ulp_distance(a_bits, b_bits):
    """Distance in half ULPs of two uint16 patterns (arrays or scalars): ordered keys, so +0 and -0 are equal and the distance
    across zero counts the patterns between them."""
    def key(bits):
        b = np.asarray(bits).astype(np.int64)
        return np.where(b < 0x8000, 0x8000 + b, 0x8000 - (b & 0x7FFF))
    return np.abs(key(a_bits) - key(b_bits))


def _read(folder, name):
    path = pathlib.Path(folder) / name
    if not path.is_file():
        raise MissingFile(f"{path}: not found")
    return read_pfm(path)


def compare_dir(folder, width, height):
    """The evaluation of one arm folder: a dict, see the module docstring."""
    gate = f16_check.THRESHOLDS["gates"][THRESHOLD_KEY]
    sizes = rr.level_sizes(width, height)
    opaque = _read(folder, "opaque.pfm")
    engine = [_read(folder, f"level{k}.pfm") for k in range(len(sizes))]
    failures = []

    # Level 0: the clamped source rounded to half, in half ULPs.
    level0 = {"width": width, "height": height}
    if engine[0].shape[:2] != (height, width) or opaque.shape[:2] != (height, width):
        level0.update(max_ulp=None, differing=None, met=False)
        failures.append(f"level 0 has the size {engine[0].shape[1]}x{engine[0].shape[0]} (opaque {opaque.shape[1]}x{opaque.shape[0]}), "
                        f"expected {width}x{height}")
    else:
        twin0 = rr.source_level(opaque).view(np.uint16)
        got0 = engine[0].astype(np.float16).view(np.uint16)
        distance = ulp_distance(got0, twin0)
        max_ulp = int(distance.max())
        level0.update(max_ulp=max_ulp, differing=int(np.count_nonzero((distance > 0).any(axis=2))), met=bool(max_ulp <= gate["level0_ulp"]))
        if not level0["met"]:
            failures.append(f"level 0: {level0['differing']} texels differ from the clamped source rounded to half (largest distance {max_ulp} ULP)")

    # Levels >= 1: the twin of the engine's own previous level.
    rows = []
    right_size = [level0["max_ulp"] is not None]  # per level: the engine's level has the expected size
    for k in range(1, len(sizes)):
        w_k, h_k = sizes[k]
        shape = engine[k].shape[:2]
        right_size.append(shape == (h_k, w_k))
        if not right_size[k]:
            reason = f"level {k} has the size {shape[1]}x{shape[0]}, expected {w_k}x{h_k}"
            rows.append({"level": k, "width": int(shape[1]), "height": int(shape[0]), "max_rel": None, "above": None, "texels": None,
                         "met": False, "reason": reason})
            failures.append(reason)
            continue
        if not right_size[k - 1]:
            reason = f"level {k}: the level below has a wrong size, no twin"
            rows.append({"level": k, "width": w_k, "height": h_k, "max_rel": None, "above": None, "texels": None, "met": False,
                         "reason": reason})
            failures.append(reason)
            continue
        twin = rr.reduce_level(engine[k - 1].astype(np.float16), w_k, h_k).astype(np.float64)
        got = engine[k].astype(np.float64)
        rel = np.abs(got - twin) / np.maximum(np.abs(twin), gate["floor"])
        max_rel = float(rel.max())
        above = int(np.count_nonzero((rel > gate["relative"]).any(axis=2)))
        row = {"level": k, "width": w_k, "height": h_k, "max_rel": max_rel, "above": above, "texels": w_k * h_k,
               "met": bool(max_rel <= gate["relative"])}
        rows.append(row)
        if not row["met"]:
            failures.append(f"level {k}: largest relative difference {max_rel:.6e} ({above} of {w_k * h_k} texels above the threshold)")
    met = bool(level0["met"] and all(r["met"] for r in rows))
    return {"resolution": f"{width}x{height}", "threshold": THRESHOLD_KEY, "level0": level0, "levels": rows, "met": met,
            "failures": failures}


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 2 or "x" not in arguments[1]:
        print("usage: f16_pyramid_compare.py DIR WIDTHxHEIGHT", file=sys.stderr)
        return 2
    try:
        width, height = (int(v) for v in arguments[1].split("x", 1))
    except ValueError:
        print(f"bad resolution {arguments[1]!r}", file=sys.stderr)
        return 2
    try:
        result = compare_dir(arguments[0], width, height)
    except MissingFile as error:
        print(f"f16_pyramid_compare: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
