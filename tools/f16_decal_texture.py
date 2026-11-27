#!/usr/bin/env python3
"""F16 ticket 39 (brief 39b): the backend of the DEC-5 keys of tools/f16_keys/39.py (textured decals, analytic gradients) and of their
path-matrix acceptance keys.

  uv run ... python -I tools/f16_decal_texture.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_decal_texture_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock.  It REUSES tools/f16_decal_check.py (`dc`): the run
executor and its validity rules (EXIT line, return code, fallback draws, decals.count_last 4 in the textured family and 1 in the 1x1 rigs,
no deferred frames), the readers and the pair comparisons.  Every run captures frame 127; `G-*` runs are the plain scene.
Rigs (RIGS below; each a list of (run, mode)):
  textured            G-guide-albedo (snap), G-guide-material, G-shadow-position on decal-textured (R).  DEC-5: the guide-albedo capture against
                      the analytic textured reference (tools/f16_reference.py decal_textured_reference: the position capture names the plane of
                      a pixel, the intersection is analytic) over ROI = footprint minus the 1-pixel box band; p99 of decision 12's relative
                      error `e` (floor 0.05 of the ROI mean) <= dec5.p99.  Void (exit 3): the ROI holds fewer than 90 % of the footprint, more
                      than NO_PLANE_MAX_FRACTION of the valid pixels have no plane (the position capture shows a surface the reference does not
                      model), validation (c) (the reference LOD against its finite differences) fails, validation (a) has fewer than
                      D0_MAGNIFIED_MIN_PX pixels.  Validation (a) (decal D0's magnified set: p99 <= D0_VALIDATION_P99) failing is exit 1.
                      Published, not judged: p99 on ROI_edge, p99 per guide-material channel, the excluded fraction, the LODs.
  textured-mirrored   the same on decal-textured-mirrored
  textured-apple9     the textured runs with --force-family apple9 (A-*) judged as above, plus native G-guide-albedo / G-guide-material:
                      byte-identical to the Apple9 ones
  textured-clustered  G-guide-albedo (R) and C-guide-albedo (decal-textured-clustered, C): byte-identical
  textured-async / textured-transients   G-guide-albedo against the --debug-async-compute / --debug-graph-transients run: byte-identical
  textured-alpha-edge the textured runs plus W-guide-albedo / W-guide-material on decal-textured-away: on every pixel whose texture footprint
                      has alpha 0 (reference `alpha_zero`) the guides are bitwise equal; no such pixel is exit 3
  textured-1x1-unlit / textured-1x1-restir   decal-textured-1x1-* (A) against decal-equals-material-*-ref (B): at most dec1.px pixels differ
                      in 8 bit per signal (hdr; restir also the four guides)
  textured-unlit-temporal   U-hdr and T-hdr (MetalFX temporal) on decal-textured-unlit: report only (mean abs difference, mip_bias_last)
Control quad-derivatives (rig textured only): G-guide-albedo-quad (snap) and G-guide-material-quad with `--debug-decals-corrupt
quad-derivatives` (src/core/launch_options_f16.cpp:359) plus G-shadow-position unchanged.  The exit is decided ONLY by p99(e) over ROI and
ROI_edge: 1 above dec5.p99 (the control fails the gate, as the runner requires), 0 otherwise (the runner then flags the control).  An empty
ROI_edge, a failing validation (a) or a log without the engine's quad line exactly once (src/app/engine_f16_decals.cpp:71) is exit 3.

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks included, a failed write of
summary.json included).  Budget dc.BUDGET_SECONDS per invocation.  OUTDIR/summary.json is written for 0, 1 and 3.
"""
from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_decal_check as dc  # noqa: E402
import f16_reference  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = dc.EXIT_MET, dc.EXIT_FAILED, dc.EXIT_USAGE, dc.EXIT_INVALID
InvalidRun = dc.InvalidRun
USAGE = "usage: f16_decal_texture.py BINARY OUTDIR RIG [--control NAME]"
BUDGET_SECONDS = dc.BUDGET_SECONDS  # 270 s, below the runner's default --timeout 300
# Fixture validity rules (like the 90 % rule), not gate thresholds.
D0_MAGNIFIED_MIN_PX = 40000  # brief 39 R23: 50 734 pixels of decal D0 at LOD <= -0.5 with a non-zero alpha tap at mipScale 1
D0_VALIDATION_P99 = 0.005  # validation (a): level 0 only, p99 of e over D0's magnified set
NO_PLANE_MAX_FRACTION = 0.001
ROI_MIN_FRACTION = 0.9
FLOOR_FRACTION = 0.05  # decision 12's floor of `e`
QUAD = ("--debug-decals-corrupt", "quad-derivatives")
# src/app/engine_f16_decals.cpp:71 (LOG_INFO inside Engine::initF16Decals), once per run under the control
QUAD_LINE = "Decals: the guides kernel applies decals with 2x2-quad UV differences (--debug-decals-corrupt quad-derivatives, ticket 39)"
TEXTURED, MIRRORED, AWAY = "decal-textured", "decal-textured-mirrored", "decal-textured-away"
D0_MAGNIFIED_LOD = -0.5


def textured_runs(scene, tag="G", extras=()):
    """guide-albedo (snapping the exported reference), guide-material and shadow-position (the plane of every pixel)."""
    return [(dc.Run(f"{tag}-guide-albedo", scene, "guide-albedo", extras=tuple(extras), snap=True), "R"),
            (dc.Run(f"{tag}-guide-material", scene, "guide-material", extras=tuple(extras)), "R"),
            (dc.Run(f"{tag}-shadow-position", scene, "shadow-position", extras=tuple(extras)), "R")]


def single(name, scene, signal, mode="R", extras=()):
    return (dc.Run(name, scene, signal, extras=tuple(extras)), mode)


def build_rigs():
    names = ("G-guide-albedo", "G-guide-material", "G-shadow-position")
    rigs = {"textured": {"runs": textured_runs(TEXTURED), "judge": "dec5", "names": names},
            "textured-mirrored": {"runs": textured_runs(MIRRORED), "judge": "dec5", "names": names},
            "textured-clustered": {"runs": [single("G-guide-albedo", TEXTURED, "guide-albedo"),
                                            single("C-guide-albedo", "decal-textured-clustered", "guide-albedo", "C")],
                                   "judge": "identical", "identical": [("G-guide-albedo", "C-guide-albedo")]},
            "textured-apple9": {"runs": textured_runs(TEXTURED, "A", dc.APPLE9) + [single("G-guide-albedo", TEXTURED, "guide-albedo"),
                                                                                   single("G-guide-material", TEXTURED, "guide-material")],
                                "judge": "dec5", "names": ("A-guide-albedo", "A-guide-material", "A-shadow-position"),
                                "identical": [("A-guide-albedo", "G-guide-albedo"), ("A-guide-material", "G-guide-material")]},
            "textured-alpha-edge": {"runs": textured_runs(TEXTURED) + [single("W-guide-albedo", AWAY, "guide-albedo"),
                                                                       single("W-guide-material", AWAY, "guide-material")],
                                    "judge": "alpha-edge", "names": names,
                                    "away": (("G-guide-albedo", "W-guide-albedo"), ("G-guide-material", "W-guide-material"))},
            "textured-1x1-unlit": {"runs": [single("A-hdr", "decal-textured-1x1-unlit", "hdr", "U"),
                                            single("B-hdr", dc.equals_scene("unlit", "B"), "hdr", "U")],
                                   "judge": "pairs", "pairs": [("A-hdr", "B-hdr", "hdr")]},
            "textured-unlit-temporal": {"runs": [single("U-hdr", "decal-textured-unlit", "hdr", "U"),
                                                 single("T-hdr", "decal-textured-unlit", "hdr", "U", dc.TEMPORAL)],
                                        "judge": "temporal"}}
    for name, flag in (("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
        rigs[f"textured-{name}"] = {"runs": [single("G-guide-albedo", TEXTURED, "guide-albedo"),
                                             single(f"G-guide-albedo-{name}", TEXTURED, "guide-albedo", "R", (flag,))],
                                    "judge": "identical", "identical": [("G-guide-albedo", f"G-guide-albedo-{name}")]}
    signals = ("hdr",) + dc.GUIDES
    restir = []
    for signal in signals:
        restir.append(single(f"A-{signal}", "decal-textured-1x1-restir", signal))
        restir.append(single(f"B-{signal}", dc.equals_scene("restir", "B"), signal))
    rigs["textured-1x1-restir"] = {"runs": restir, "judge": "pairs", "pairs": [(f"A-{s}", f"B-{s}", s) for s in signals]}
    return rigs


RIGS = build_rigs()
CONTROLS = {"quad-derivatives": ("textured",)}
QUAD_NAMES = ("G-guide-albedo-quad", "G-guide-material-quad", "G-shadow-position")


def control_runs(rig, control):
    """The runs a control needs: the `-quad` guides (the albedo one snaps) and the unchanged position capture."""
    if control != "quad-derivatives" or rig not in CONTROLS[control]:
        raise KeyError((rig, control))
    return [(dc.Run("G-guide-albedo-quad", TEXTURED, "guide-albedo", extras=QUAD, snap=True), "R"),
            (dc.Run("G-guide-material-quad", TEXTURED, "guide-material", extras=QUAD), "R"),
            (dc.Run("G-shadow-position", TEXTURED, "shadow-position"), "R")]


# --- the reference and DEC-5 -------------------------------------------------------------------------------------------------------------

def reference_context(names, data):
    """The reference of the snapping guide-albedo run with the planes of the position capture, and the validity rules of the fixture."""
    albedo_run, _, position_run = names
    report = data[albedo_run]["report"]
    try:
        mip_scale = 2.0 ** float(report["rendering"]["mip_bias_last"])
    except (KeyError, TypeError, ValueError) as error:
        raise InvalidRun(f"{albedo_run}: the report has no rendering.mip_bias_last ({type(error).__name__})") from error
    albedo = data[albedo_run]["pfm"]
    valid = (albedo != 0).any(axis=2)
    snap = data[albedo_run]["snap"]
    reference = f16_reference.decal_textured_reference(snap, data[position_run]["pfm"], valid, "textured", mip_scale)
    plane = np.asarray(reference["plane"]).astype(np.int64)
    no_plane = int((valid & (plane < 0)).sum())
    if not valid.any() or no_plane > NO_PLANE_MAX_FRACTION * valid.sum():
        raise InvalidRun(f"{no_plane} of {int(valid.sum())} valid pixels have no plane (at most {NO_PLANE_MAX_FRACTION:.1%}): the position capture "
                         "shows a surface the reference does not model")
    inside = np.asarray(reference["inside"]).astype(np.int64)
    return {"albedo": albedo, "valid": valid, "snap": snap, "mip_scale": mip_scale, "plane": plane, "inside": inside, "no_plane": no_plane,
            "band": np.asarray(reference["band"]) != 0, "edge": np.asarray(reference["edge"]) != 0,
            "alpha_zero": np.asarray(reference["alpha_zero"]) != 0, "lod0": np.asarray(reference["lod0"]),
            "ref_albedo": reference["albedo"], "ref_material": reference["material"]}


def p99(values):
    return float(np.percentile(values, 99)) if len(values) else None


def judge_dec5(names, data, summary, reasons, control=False):
    limit = dc.threshold("dec5", "p99")
    ctx = reference_context(names, data)
    footprint = ctx["valid"] & (ctx["plane"] >= 0) & (ctx["inside"] != 0)
    if not footprint.any():
        raise InvalidRun("no footprint pixel in the reference")
    roi = footprint & ~ctx["band"]
    if roi.sum() < ROI_MIN_FRACTION * footprint.sum():
        raise InvalidRun(f"the ROI holds {int(roi.sum())} of {int(footprint.sum())} footprint pixels (void below {ROI_MIN_FRACTION:.0%})")
    albedo = ctx["albedo"]
    e, floor = f16_reference.relative_error(albedo, ctx["ref_albedo"], roi, FLOOR_FRACTION)
    edge_in_roi = ctx["edge"][roi]
    document = summary["dec5"] = {
        "mip_scale": ctx["mip_scale"], "footprint_pixels": int(footprint.sum()), "roi_pixels": int(roi.sum()),
        "excluded_fraction": float(1.0 - roi.sum() / footprint.sum()), "no_plane": ctx["no_plane"], "floor": floor, "p99": p99(e), "bound": limit,
        "roi_edge_pixels": int(edge_in_roi.sum()), "p99_edge": p99(e[edge_in_roi])}
    material = data[names[1]]["pfm"]
    document["material_p99"] = []
    for channel in range(3):
        em, _ = f16_reference.relative_error(np.repeat(material[..., channel:channel + 1], 3, axis=2),
                                             np.repeat(ctx["ref_material"][..., channel:channel + 1], 3, axis=2), roi, FLOOR_FRACTION)
        document["material_p99"].append(p99(em))
    # validation (a): decal D0's magnified set, level 0 only (LOD <= -0.5 keeps the device's trilinear on level 0)
    magnified = roi & ((ctx["inside"] & 1) != 0) & (ctx["lod0"] <= D0_MAGNIFIED_LOD) & ~ctx["alpha_zero"]
    d0 = footprint & ((ctx["inside"] & 1) != 0)
    lods = ctx["lod0"][d0]
    document["validation_a"] = {"pixels": int(magnified.sum()), "min_pixels": D0_MAGNIFIED_MIN_PX, "d0_pixels": int(d0.sum()),
                                "max_lod0": float(np.nanmax(lods)) if lods.size and not np.isnan(lods).all() else None,
                                "p99": None, "bound": D0_VALIDATION_P99, "ok": False}
    if magnified.sum() < D0_MAGNIFIED_MIN_PX:
        raise InvalidRun(f"validation (a): {int(magnified.sum())} magnified pixels of decal D0 (at least {D0_MAGNIFIED_MIN_PX}): the fixture is not magnified")
    ea, _ = f16_reference.relative_error(albedo, ctx["ref_albedo"], magnified, FLOOR_FRACTION)
    document["validation_a"]["p99"] = p99(ea)
    document["validation_a"]["ok"] = bool(p99(ea) <= D0_VALIDATION_P99)
    validation_c = document["validation_c"] = f16_reference.decal_textured_validate(ctx["snap"], ctx["mip_scale"])
    if not validation_c["ok"]:
        raise InvalidRun(f"validation (c): the analytic LOD {validation_c['lod_centre']} and its finite differences {validation_c['lod_hand']} disagree")
    if control:
        if not document["validation_a"]["ok"]:
            raise InvalidRun(f"control: validation (a) fails (p99 {p99(ea)} over D0's magnified set, at most {D0_VALIDATION_P99}): the baseline is broken")
        edge_roi = roi & ctx["edge"]
        if not edge_roi.any():
            raise InvalidRun("control: ROI and ROI_edge have no common pixel")
        document["p99_roi_edge_control"] = p99(e[edge_in_roi])
        if not document["p99_roi_edge_control"] <= limit:
            reasons.append(f"p99 of e over ROI and ROI_edge is {document['p99_roi_edge_control']} (at most {limit})")
        return
    if not document["p99"] <= limit:
        reasons.append(f"guide-albedo: p99 of e {document['p99']} over the ROI (at most {limit})")
    if not document["validation_a"]["ok"]:
        reasons.append(f"validation (a): p99 of e {document['validation_a']['p99']} over D0's magnified set (at most {D0_VALIDATION_P99})")


def judge_alpha_edge(spec, data, summary, reasons):
    ctx = reference_context(spec["names"], data)
    zero = ctx["alpha_zero"] & (ctx["plane"] >= 0)
    document = summary["alpha_edge"] = {"alpha_zero_pixels": int(zero.sum()), "differing": {}}
    if not zero.any():
        raise InvalidRun("no pixel whose texture footprint has alpha 0 in the reference")
    for base, away in spec["away"]:
        count = int((dc.bit_differs(data[base]["pfm"], data[away]["pfm"]) & zero).sum())
        document["differing"][base] = count
        if count:
            reasons.append(f"{base} and {away} differ bitwise at {count} pixels whose texture footprint has alpha 0")


def judge_temporal(data, summary):
    a, b = data["U-hdr"]["pfm"].astype(np.float64), data["T-hdr"]["pfm"].astype(np.float64)
    both = (a != 0).any(axis=2) & (b != 0).any(axis=2)
    summary["temporal"] = {"mean_abs": float(np.abs(a - b)[both].mean()) if both.any() else None, "pixels": int(both.sum()),
                           "mip_bias_last": {name: ((data[name]["report"] or {}).get("rendering") or {}).get("mip_bias_last")
                                             for name in ("U-hdr", "T-hdr")}}


def judge(rig, data, summary):
    spec = RIGS[rig]
    reasons = []
    kind = spec["judge"]
    if kind == "dec5":
        judge_dec5(spec["names"], data, summary, reasons)
    elif kind == "alpha-edge":
        judge_alpha_edge(spec, data, summary, reasons)
    elif kind == "pairs":
        dc.judge_pairs(spec, data, summary, reasons)
    elif kind == "temporal":
        judge_temporal(data, summary)
    dc.check_identical(spec, data, summary, reasons)
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def judge_control(runs, data, summary):
    reasons = []
    for name in QUAD_NAMES[:2]:
        seen = data[name]["log"].count(QUAD_LINE)
        if seen != 1:
            raise InvalidRun(f"{name}: the engine's quad-derivatives line appears {seen} times in the log, expected once")
    judge_dec5(QUAD_NAMES, data, summary, reasons, control=True)
    summary["control_discriminates"] = bool(reasons)
    if reasons:
        return EXIT_FAILED, "the control fails the gate, as it must: " + "; ".join(reasons)
    return EXIT_MET, "the control did not discriminate"


def run_rig(binary, outdir, rig, control, summary):
    runs = control_runs(rig, control) if control else RIGS[rig]["runs"]
    deadline = time.monotonic() + BUDGET_SECONDS
    data = {}
    for run, mode in runs:
        record, run_data = dc.execute_run(binary, outdir, run, mode, False, False, deadline)
        summary["runs"].append(record)
        summary["report_checks"][run.name] = record["checks"]
        if record["problems"]:
            raise InvalidRun(f"{run.name}: " + "; ".join(record["problems"]))
        data[run.name] = run_data
    if control:
        return judge_control(runs, data, summary)
    return judge(rig, data, summary)


def parse_arguments(argv):
    """(binary, outdir, rig, control) or an error text."""
    arguments, control = list(argv), None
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


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    summary = {"rig": rig, "control": control, "exit": EXIT_INVALID, "reason": "", "runs": [], "pairs": {}, "identical": {},
               "report_checks": {}, "dec5": None, "alpha_edge": None, "temporal": None}
    run_error = write_error = None
    try:
        pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
        verdict, reason = run_rig(binary, outdir, rig, control, summary)
    except Exception as error:  # noqa: BLE001 - ANY failure of this script is an invalid run, never a failed gate (exit 1)
        verdict = EXIT_INVALID
        reason = run_error = str(error) if isinstance(error, InvalidRun) else f"{type(error).__name__}: {error}"
    reason = dc.one_line(reason)
    summary["exit"], summary["reason"] = verdict, reason
    try:
        dc.write_summary(outdir, summary)
    except Exception as error:  # noqa: BLE001 - a failed write is an invalid run too
        write_error = f"cannot write summary.json: {type(error).__name__}: {error}"
        verdict = EXIT_INVALID
    problems = ([f"invalid run: {dc.one_line(run_error)}"] if run_error else []) + ([dc.one_line(write_error)] if write_error else [])
    if problems:
        print(f"decal texture rig {rig}: " + "; ".join(problems), file=sys.stderr)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"decal texture rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
