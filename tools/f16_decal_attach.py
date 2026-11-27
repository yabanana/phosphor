#!/usr/bin/env python3
"""F16 ticket 41 (brief 41b): the backend of the keys of tools/f16_keys/41.py (attached decals and decal order: DEC-8, DEC-9 and the DEC-2 /
DEC-3 rows of ticket 41, plus the acceptance and path-matrix keys).

  uv run ... python -I tools/f16_decal_attach.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_decal_attach_check.sh)

One run list per rig (RIGS below; scene, signal, frame, extras per run), executed through dc.execute_run (tools/f16_decal_check.py, the
runner, the readers and the validity rules are REUSED).  Judges (every 0-ULP gate is bit for bit: `bit_differs(...)[roi].sum() != 0` when
the limit is 0, else `ulp_distance(...)[roi].max() > limit`):
  attach            DEC-8: the post pixels that lie inside the decal box (reference `foreign`, minus the band) of the attached, hier and mirrored
                    variants against the `-away` scene: dec8.  The mask must hold DEC8_MIN_MASK_PIXELS (invalid below it, R3).
  order             DEC-9: the 21 pairs of -o0 ... -o6 over the whole image: dec9
  attached-footprint  DEC-2 on the panel (reference `inside`, minus the band): max |albedo - reference| <= dec2.max_abs, validations (a) / (b)
  order-footprint / swapped  dc.judge_footprint on the reference rigs `order` / `order-swapped`
  attached-outside  DEC-3: outside the footprint (and band) of the attached reference: dec3 per signal
  rows              `--debug-decals 1`: 128 `DECALS check` lines each followed by its `DECALS rows` line, all PASS, attached 1
  orphan / orphan-reuse  outside the panel's old area (frames 59 and 70, grown by a pixel): dec3 per signal
  apple9 / async / transients / temporal  path matrix (byte identity, rows rule, published numbers)
Controls (the runner requires exit 1): attach, order (R11: the 0-ULP judge fails AND at least roi_min_fraction of the mask moves by the
margin), box-scaled, identity, mask.  A control that does not discriminate exits 0.
Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks, a failed write of summary.json
included).  summary.json is written for 0, 1 and 3.  Budget: dc.BUDGET_SECONDS per invocation, at most ten runs per rig.
Engine forms relied on: the log lines of src/app/engine_f16_decals.cpp:71-72, the DECALS lines of src/renderer/decal_mask.cpp:205-209 and
:273-276, the exit 1 of a failed check (src/app/engine.cpp:2094), decals.rejected_last and the "Decal rows" pass (brief 41 report).
"""
from __future__ import annotations

import pathlib
import re
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_decal_check as dc  # noqa: E402
import f16_reference  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = dc.EXIT_MET, dc.EXIT_FAILED, dc.EXIT_USAGE, dc.EXIT_INVALID
InvalidRun = dc.InvalidRun
USAGE = "usage: f16_decal_attach.py BINARY OUTDIR RIG [--control NAME]"
BUDGET_SECONDS = dc.BUDGET_SECONDS  # 270 s, below the runner's default --timeout 300
# Ticket-41 constants (brief 41b R3 and R11): validity of the DEC-8 mask and the discrimination margins of the two controls.  Not gate
# thresholds: they are not in tools/f16_thresholds.json and can only make a KEY fail (a control that does not discriminate).
DEC8_MIN_MASK_PIXELS = 500  # about 754 px expected without the band (the ticket's 28 x 31 = 868 with it)
ATTACH_MARGIN = np.float32(0.3)  # expected f32(0.5) - f32(0.1) = 0.4000000059604645
ORDER_MARGIN = np.float32(0.9) - np.float32(0.1)  # float32: 0.7999999523162842 = |f32(0.1) - f32(0.9)|, met with equality
ORPHAN_FRAME, SNAP59_FRAME = 70, 59  # the capture and the last frame that shows the panel (update 60 destroys it)
CORRUPT = "--debug-decals-corrupt"
CONTROL_LOG = {  # src/app/engine_f16_decals.cpp:71-72 (LOG_INFO lines, matched as substrings)
    "attach": "Decals: the attachment slot test is skipped (--debug-decals-corrupt attach, ticket 41)",
    "order": "Decals: the decal table is left in component creation order (--debug-decals-corrupt order, ticket 41)",
}
CHECK_LINE = re.compile(r"^DECALS check frame (\d+) \| (?:absent|(PASS|FAIL) missing (\d+) outside-band (\d+) band (\d+) counter (\d+) nonzero (\d+))\s*$")
ROWS_LINE = re.compile(r"^DECALS rows frame (\d+) \| (PASS|FAIL) attached (\d+) mismatched (\d+) rejected (\d+) counter (\d+)\s*$")
SIGNALS_OUTSIDE = dc.GUIDES + ("resolve-normal",)
ATTACHED, HIER, MIRRORED, AWAY = "decal-attached", "decal-attached-hier", "decal-attached-mirrored", "decal-attached-away"
UNLIT, AWAY_UNLIT = "decal-attached-unlit", "decal-attached-away-unlit"
ORPHAN, REUSE = "decal-attached-orphan", "decal-attached-orphan-reuse"
CHECK_EXTRA = ("--debug-decals", "1")
VARIANTS = (("attached", "AT", ATTACHED, "attached"), ("hier", "AH", HIER, "attached-hier"), ("mirrored", "AM", MIRRORED, "attached-mirrored"))


def run(name, scene, signal, extras=(), snap=False, frame=dc.CAPTURE_FRAME):
    return dc.Run(name, scene, signal, frame=frame, extras=tuple(extras), snap=snap)


def albedo(name, scene, extras=(), snap=False):
    return run(name, scene, "guide-albedo", extras, snap)


def decal_check_of(item):
    """True for a run that carries `--debug-decals N` (every such run passes decal_check=True to dc.execute_run, R13)."""
    return "--debug-decals" in item.extras


def rig(runs, judge, controls=None, mode="R", **params):
    controls = controls or {}
    return dict(params, mode=mode, modes=dict(params.pop("modes", {})), runs=runs, judge=judge, controls=tuple(controls), control_runs=controls)


def build_rigs():
    rigs = {}
    rigs["attach"] = rig(
        [albedo(f"{tag}-guide-albedo", scene, snap=True) for _, tag, scene, _ in VARIANTS] + [albedo("AW-guide-albedo", AWAY)], "attach",
        {"attach": [albedo("AT-guide-albedo-corrupt", ATTACHED, (CORRUPT, "attach"), True), albedo("AW-guide-albedo", AWAY)]})
    rigs["order"] = rig([albedo(f"OR-o{k}", f"decal-order-o{k}") for k in range(7)], "order",
                        {"order": [albedo("OR-o0", "decal-order-o0", snap=True), albedo("OR-o1-corrupt", "decal-order-o1", (CORRUPT, "order"))]})
    footprint_runs = []
    for _, tag, scene, _ in VARIANTS:
        footprint_runs += [albedo(f"{tag}-guide-albedo", scene, snap=True), run(f"{tag}-shadow-position", scene, "shadow-position")]
    rigs["attached-footprint"] = rig(footprint_runs, "attached-footprint", {"box-scaled": [albedo("AT-guide-albedo", ATTACHED, snap=True)]})
    rigs["order-footprint"] = rig([albedo("OF-guide-albedo", "decal-order", snap=True), run("OF-guide-material", "decal-order", "guide-material")],
                                  "order-footprint", {"box-scaled": [albedo("OF-guide-albedo", "decal-order", snap=True)]})
    outside = []
    for signal in SIGNALS_OUTSIDE:
        outside += [run(f"FP-{signal}", ATTACHED, signal, snap=signal == "guide-albedo"), run(f"AW-{signal}", AWAY, signal)]
    rigs["attached-outside"] = rig(outside, "outside", {"identity": [albedo("FP-guide-albedo", ATTACHED), albedo("AW-guide-albedo", AWAY)]},
                                   pairs=[(f"FP-{s}", f"AW-{s}", s) for s in SIGNALS_OUTSIDE], snap="FP-guide-albedo", reference="attached")
    rigs["attached-outside-unlit"] = rig([run("FP-hdr", UNLIT, "hdr", snap=True), run("AW-hdr", AWAY_UNLIT, "hdr")], "outside", mode="U",
                                         pairs=[("FP-hdr", "AW-hdr", "hdr")], snap="FP-hdr", reference="attached")
    rigs["swapped"] = rig([albedo("SW-guide-albedo", "decal-order-swapped", snap=True), run("SW-guide-material", "decal-order-swapped", "guide-material")],
                          "swapped")
    rigs["rows"] = rig([albedo("RW-attached", ATTACHED, CHECK_EXTRA), albedo("RW-hier", HIER, CHECK_EXTRA)], "rows",
                       {"mask": [albedo("RW-mask", ATTACHED, CHECK_EXTRA + (CORRUPT, "mask"))]})
    for name, scene in (("orphan", ORPHAN), ("orphan-reuse", REUSE)):
        runs = []
        for signal in SIGNALS_OUTSIDE:
            runs += [run(f"SU-{signal}", scene, signal, frame=ORPHAN_FRAME),
                     run(f"TW-{signal}", AWAY, signal, snap=signal == "guide-albedo", frame=ORPHAN_FRAME)]
        rigs[name] = rig(runs, "orphan", timing=True, pairs=[(f"SU-{s}", f"TW-{s}", s) for s in SIGNALS_OUTSIDE], snap59="SU-guide-albedo")
    apple9 = [albedo("AT-guide-albedo", ATTACHED, snap=True), albedo("AT-guide-albedo-apple9", ATTACHED, dc.APPLE9),
              run("AT-guide-material", ATTACHED, "guide-material"), run("AT-guide-material-apple9", ATTACHED, "guide-material", dc.APPLE9),
              run("U-hdr", UNLIT, "hdr"), run("U-hdr-apple9", UNLIT, "hdr", dc.APPLE9)]
    rigs["apple9"] = rig(apple9, "apple9", modes={"U-hdr": "U", "U-hdr-apple9": "U"},
                         identical=[("AT-guide-albedo", "AT-guide-albedo-apple9"), ("AT-guide-material", "AT-guide-material-apple9"),
                                    ("U-hdr", "U-hdr-apple9")])
    for name, flag in (("async", "--debug-async-compute"), ("transients", "--debug-graph-transients")):
        rigs[name] = rig([albedo("AT-plain", ATTACHED, CHECK_EXTRA), albedo(f"AT-{name}", ATTACHED, CHECK_EXTRA + (flag,))], "path",
                         identical=[("AT-plain", f"AT-{name}")])
    rigs["temporal"] = rig([run(f"{side}-{signal}", scene, signal, dc.TEMPORAL) for signal in ("hdr", "reactive")
                            for side, scene in (("FP", UNLIT), ("AW", AWAY_UNLIT))], "temporal", mode="U",
                           pairs=[(f"FP-{s}", f"AW-{s}", s) for s in ("hdr", "reactive")])
    return rigs


RIGS = build_rigs()
CONTROLS = {}
for _rig, _spec in RIGS.items():
    for _control in _spec["controls"]:
        CONTROLS.setdefault(_control, []).append(_rig)
CONTROLS = {name: tuple(rigs) for name, rigs in CONTROLS.items()}


def plan(rig_name, control=None, outdir="."):
    """The plan of a rig (a copy of its table with `runs` = the control's runs under a control); a usage error raises ValueError."""
    if rig_name not in RIGS:
        raise ValueError(f"unknown rig {rig_name!r} (one of {', '.join(RIGS)})")
    spec = RIGS[rig_name]
    if control is not None and control not in spec["controls"]:
        raise ValueError(f"the control {control!r} is not defined for the rig {rig_name} (it has: {', '.join(spec['controls']) or 'none'})")
    runs = list(spec["control_runs"][control] if control else spec["runs"])
    result = dict(spec, rig=rig_name, control=control, runs=runs)
    if spec.get("snap59") and not control:
        folder = pathlib.Path(outdir) / f"{spec['snap59']}-snap59"
        result["snap59_dir"] = str(folder)
        result["runs"] = [item._replace(extras=("--export-reference", str(folder), "--export-reference-frame", str(SNAP59_FRAME)))
                          if item.name == spec["snap59"] else item for item in runs]
    return result


# --- the comparisons --------------------------------------------------------------------------------------------------------------------

def reference_of(snap, rig_name, scale=1.0):
    """The analytic reference (tools/f16_reference.py decal_reference; it dispatches the attached rigs) of an exported snapshot."""
    return f16_reference.decal_reference(snap, rig_name, scale)


def bit_gate(gate, a, b, region):
    """(failed, bitwise pixels, worst ULP) of the 0-ULP judge of `gate` over `region`: bit for bit when the limit is 0."""
    limit = dc.threshold(gate, "ulp")
    bitwise = int(dc.bit_differs(a, b)[region].sum())
    worst = int(dc.ulp_distance(a, b)[region].max()) if region.any() else 0
    return ((bitwise != 0) if limit == 0 else (worst > limit)), bitwise, worst


def roi_fraction():
    return dc.f16_check.THRESHOLDS["common"]["roi_min_fraction"]


def discriminates(gate, a, b, mask, margin):
    """R11: the 0-ULP judge fails on `mask` AND at least roi_min_fraction of the mask pixels differ in channel 0 by `margin` (float32)."""
    failed, bitwise, worst = bit_gate(gate, a, b, mask)
    delta = np.abs(np.asarray(a, dtype=np.float32)[..., 0] - np.asarray(b, dtype=np.float32)[..., 0])
    at_margin = int((delta[mask] >= margin).sum())
    fraction = at_margin / int(mask.sum())
    entry = {"mask_pixels": int(mask.sum()), "differing_pixels": bitwise, "worst_ulp": worst, "at_margin_pixels": at_margin,
             "at_margin_fraction": fraction, "margin": float(margin), "fraction_required": roi_fraction()}
    return bool(failed and fraction >= roi_fraction()), entry


def foreign_mask(snap, rig_name):
    """R3: the reference's `foreign` pixels (post pixels inside the decal box) without the one-pixel band; invalid below the minimum."""
    reference = reference_of(snap, rig_name)
    mask = (np.asarray(reference["foreign"]) != 0) & (np.asarray(reference["band"]) == 0)
    if int(mask.sum()) < DEC8_MIN_MASK_PIXELS:
        raise InvalidRun(f"the DEC-8 mask of {rig_name} holds {int(mask.sum())} pixels, fewer than {DEC8_MIN_MASK_PIXELS}: the fixture would not discriminate")
    return mask


def judge_attach(spec, data, summary, reasons):
    away = data["AW-guide-albedo"]["pfm"]
    document = summary["attach"] = {}
    for variant, tag, _, rig_name in VARIANTS:
        name = f"{tag}-guide-albedo"
        mask = foreign_mask(data[name]["snap"], rig_name)
        failed, bitwise, worst = bit_gate("dec8", data[name]["pfm"], away, mask)
        document[variant] = {"mask_pixels": int(mask.sum()), "differing_pixels": bitwise, "worst_ulp": worst}
        if failed:
            reasons.append(f"{variant}: {bitwise} of {int(mask.sum())} post pixels inside the decal box differ from the -away scene (worst {worst} ULP)")


def judge_order(spec, data, summary, reasons):
    names = [f"OR-o{k}" for k in range(7)]
    document = summary["order"] = {}
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            a, b = data[first]["pfm"], data[second]["pfm"]
            roi = np.ones(a.shape[:2], dtype=bool)
            failed, bitwise, worst = bit_gate("dec9", a, b, roi)
            document[f"{first}~{second}"] = {"differing_pixels": bitwise, "worst_ulp": worst}
            if failed:
                reasons.append(f"{first} and {second} differ in {bitwise} pixels (worst {worst} ULP): the draw order depends on the creation order")


def footprint_entry(snap, rig_name, image, scale=1.0):
    """(entry, max abs) of the albedo over the attached reference's footprint minus the band; invalid when the footprint is empty."""
    reference = reference_of(snap, rig_name, scale)
    roi = (np.asarray(reference["inside"]) != 0) & (np.asarray(reference["band"]) == 0)
    if not roi.any():
        raise InvalidRun(f"{rig_name}: no panel footprint pixel outside the band in the reference")
    error = np.abs(np.asarray(image, dtype=np.float64) - np.asarray(reference["albedo"]))[roi]
    per_channel = [float(v) for v in error.max(axis=0)]
    return {"roi_pixels": int(roi.sum()), "max_abs_per_channel": per_channel, "max_abs": max(per_channel), "scale": scale}, max(per_channel)


def judge_attached_footprint(spec, data, summary, reasons, scale=1.0, control=False):
    limit = dc.threshold("dec2", "max_abs")
    document = summary["attached_footprint"] = {}
    for variant, tag, _, rig_name in VARIANTS[:1] if control else VARIANTS:
        snap = data[f"{tag}-guide-albedo"]["snap"]
        entry, worst = footprint_entry(snap, rig_name, data[f"{tag}-guide-albedo"]["pfm"], scale)
        document[variant] = entry
        if not worst <= limit:
            reasons.append(f"{variant}: max abs {worst} inside the panel footprint (at most {limit})")
        if not control:
            validation = f16_reference.decal_attached_validate(snap, rig_name, data[f"{tag}-shadow-position"]["pfm"])
            entry["validation_a"], entry["validation_b"] = validation["validation_a"], validation["validation_b"]
            if not validation["ok"]:
                reasons.append(f"{variant}: validation (a) / (b) failed ({validation['validation_a']}, {validation['validation_b']})")


def judge_footprint_rig(reference_rig, albedo_run, material_run, data, summary, reasons, scale=1.0, control=False):
    dc.judge_footprint({"reference": reference_rig, "sets": [(albedo_run, material_run)], "away": None}, data, summary, reasons,
                       scale=scale, control=control)


def judge_outside(spec, data, summary, reasons, whole=False):
    pairs = [p for p in spec["pairs"] if p[0] in data and p[1] in data]
    if whole:
        roi = np.ones(data[pairs[0][0]]["pfm"].shape[:2], dtype=bool)
    else:
        reference = reference_of(data[spec["snap"]]["snap"], spec["reference"])
        roi = (np.asarray(reference["inside"]) == 0) & (np.asarray(reference["band"]) == 0)
    if not roi.any():
        raise InvalidRun("no pixel outside the footprint and its band")
    signals = {}
    for first, second, signal in pairs:
        failed, bitwise, worst = bit_gate("dec3", data[first]["pfm"], data[second]["pfm"], roi)
        signals[signal] = {"worst_ulp": worst, "bitwise_px": bitwise}
        if failed:
            reasons.append(f"{signal}: {first} and {second} differ outside the footprint (worst {worst} ULP, {bitwise} pixels)")
    summary["outside"] = {"roi_pixels": int(roi.sum()), "whole_image": whole, "signals": signals}


def parse_decal_lines(text):
    """(parsed, unparsed): every log line starting with `DECALS `, as ("check", frame, verdict or None) or ("rows", frame, verdict, attached)."""
    parsed, unparsed = [], []
    for line in text.splitlines():
        if not line.startswith("DECALS "):
            continue
        match = CHECK_LINE.match(line)
        if match:
            parsed.append(("check", int(match.group(1)), match.group(2)))
            continue
        match = ROWS_LINE.match(line)
        if match:
            parsed.append(("rows", int(match.group(1)), match.group(2), int(match.group(3))))
            continue
        unparsed.append(line)
    return parsed, unparsed


def rows_reasons(label, text):
    """The line rule of the rows rig for one log: frames 0 ... frames - 1 once each, in order, each check line a PASS followed by its
    rows line (PASS, attached 1).  Returns (reasons, parsed lines)."""
    parsed, unparsed = parse_decal_lines(text)
    found = {}

    def note(category, frame):
        found.setdefault(category, []).append(frame)

    for line in unparsed:
        note(f"unparsed DECALS line {line!r}", -1)
    checks = [item[1] for item in parsed if item[0] == "check"]
    expected = list(range(dc.frames()))
    for frame in expected:
        if checks.count(frame) == 0:
            note("missing check frame", frame)
        elif checks.count(frame) > 1:
            note("duplicated check frame", frame)
    if sorted(checks) == sorted(set(checks)) and checks != sorted(checks):
        note("check frames out of order", -1)
    for at, item in enumerate(parsed):
        following = parsed[at + 1] if at + 1 < len(parsed) else None
        preceding = parsed[at - 1] if at else None
        if item[0] == "check":
            if item[2] is None:
                note("absent check frame", item[1])
            elif item[2] == "FAIL":
                note("DECALS check FAIL", item[1])
            if not (following and following[0] == "rows" and following[1] == item[1]):
                note("check line without its rows line", item[1])
        else:
            if item[2] == "FAIL":
                note("DECALS rows FAIL", item[1])
            if item[3] != 1:
                note(f"rows line with attached {item[3]} (expected 1)", item[1])
            if not (preceding and preceding[0] == "check" and preceding[1] == item[1]):
                note("rows line without its check line", item[1])
    reasons = [f"{label}: {category} ({len(frames_)} times, first frames {frames_[:5]})" for category, frames_ in found.items()
               for frames_ in [sorted(frames_)]]
    return reasons, parsed


def judge_rows(spec, data, summary, reasons):
    document = summary["rows"] = {}
    for item in spec["runs"]:
        found, parsed = rows_reasons(item.name, data[item.name]["log"])
        reasons += found
        document[item.name] = {"check_lines": sum(1 for p in parsed if p[0] == "check"), "rows_lines": sum(1 for p in parsed if p[0] == "rows")}


def dilate(mask):
    """3 x 3 dilation (the width of the reference band)."""
    padded = np.pad(mask, 1, mode="constant")
    out = np.zeros_like(mask)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return out


def judge_orphan(spec, data, summary, reasons):
    p59 = np.asarray(reference_of(spec["snap59_dir"], "attached")["plane"]) == f16_reference.DECAL_SURFACE_PANEL
    p70 = np.asarray(reference_of(data["TW-guide-albedo"]["snap"], "attached-away")["plane"]) == f16_reference.DECAL_SURFACE_PANEL
    roi = ~(dilate(p59) | dilate(p70))
    if not roi.any():
        raise InvalidRun("the orphan ROI is empty")
    signals = {}
    for first, second, signal in spec["pairs"]:
        failed, bitwise, worst = bit_gate("dec3", data[first]["pfm"], data[second]["pfm"], roi)
        signals[signal] = {"worst_ulp": worst, "bitwise_px": bitwise}
        if failed:
            reasons.append(f"{signal}: {first} and {second} differ outside the former panel area (worst {worst} ULP, {bitwise} pixels)")
    summary["orphan"] = {"roi_pixels": int(roi.sum()), "panel_59_pixels": int(p59.sum()), "panel_70_pixels": int(p70.sum()), "signals": signals}
    for item in spec["runs"]:
        if not item.name.startswith("SU-"):
            continue
        report = data[item.name]["report"]
        rejected = (report.get("decals") or {}).get("rejected_last")
        if rejected != 1:
            reasons.append(f"{item.name}: decals.rejected_last is {rejected!r}, expected 1")
        if "Decal rows" in dc.pass_names(report):
            reasons.append(f"{item.name}: 'Decal rows' is among the passes of a run without an attached row")


def judge_apple9(spec, data, summary, reasons):
    entry, worst = footprint_entry(data["AT-guide-albedo"]["snap"], "attached", data["AT-guide-albedo-apple9"]["pfm"])
    summary["apple9"] = entry
    limit = dc.threshold("dec2", "max_abs")
    if not worst <= limit:
        reasons.append(f"AT-guide-albedo-apple9: max abs {worst} inside the panel footprint (at most {limit})")


def judge_path(spec, data, summary, reasons):
    for item in spec["runs"]:
        found, parsed = rows_reasons(item.name, data[item.name]["log"])
        reasons += found


def judge_temporal(spec, data, summary, reasons):
    summary["temporal"] = {"note": "no_reactive_rule_for_moving_decals_metalfx_temporal", "pairs": {}}
    for first, second, signal in spec["pairs"]:
        summary["temporal"]["pairs"][signal] = dc.compare_pair(data[first]["pfm"], data[second]["pfm"], signal)


def judge(spec, data, summary):
    reasons = []
    kind = spec["judge"]
    if kind == "attach":
        judge_attach(spec, data, summary, reasons)
    elif kind == "order":
        judge_order(spec, data, summary, reasons)
    elif kind == "attached-footprint":
        judge_attached_footprint(spec, data, summary, reasons)
    elif kind == "order-footprint":
        judge_footprint_rig("order", "OF-guide-albedo", "OF-guide-material", data, summary, reasons)
    elif kind == "swapped":
        judge_footprint_rig("order-swapped", "SW-guide-albedo", "SW-guide-material", data, summary, reasons)
    elif kind == "outside":
        judge_outside(spec, data, summary, reasons)
    elif kind == "rows":
        judge_rows(spec, data, summary, reasons)
    elif kind == "orphan":
        judge_orphan(spec, data, summary, reasons)
    elif kind == "apple9":
        judge_apple9(spec, data, summary, reasons)
    elif kind == "path":
        judge_path(spec, data, summary, reasons)
    elif kind == "temporal":
        judge_temporal(spec, data, summary, reasons)
    dc.check_identical(spec, data, summary, reasons)
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def judge_control(spec, control, data, summary):
    reasons = []
    if control == "attach":
        mask = foreign_mask(data["AT-guide-albedo-corrupt"]["snap"], "attached")
        found, entry = discriminates("dec8", data["AT-guide-albedo-corrupt"]["pfm"], data["AW-guide-albedo"]["pfm"], mask, ATTACH_MARGIN)
        summary["control"] = entry
    elif control == "order":
        reference = reference_of(data["OR-o0"]["snap"], "order")
        inside, band = np.asarray(reference["inside"]).astype(np.int64), np.asarray(reference["band"]) == 0
        mask = (inside == 0b011) & band
        if not mask.any():
            raise InvalidRun("the A and B overlap outside C is empty in the reference of decal-order-o0")
        corrupt, plain = data["OR-o1-corrupt"]["pfm"], data["OR-o0"]["pfm"]
        found, entry = discriminates("dec9", corrupt, plain, mask, ORDER_MARGIN)
        bc = (inside == 0b110) & band
        entry["b_and_c_pixels"] = int(bc.sum())
        entry["b_and_c_differing_pixels"] = int((dc.bit_differs(corrupt, plain) & bc).sum())  # published only
        summary["control"] = entry
    elif control == "box-scaled":
        if spec["judge"] == "attached-footprint":
            judge_attached_footprint(spec, data, summary, reasons, scale=dc.BOX_SCALE_CONTROL, control=True)
        else:
            judge_footprint_rig("order", "OF-guide-albedo", None, data, summary, reasons, scale=dc.BOX_SCALE_CONTROL, control=True)
        found = bool(reasons)
    elif control == "identity":
        judge_outside(spec, data, summary, reasons, whole=True)
        found = bool(reasons)
    else:  # mask: the check frames of the corrupted mask must fail
        parsed, _ = parse_decal_lines(data["RW-mask"]["log"])
        failing = [p[1] for p in parsed if p[0] == "check" and p[2] == "FAIL"]
        summary["rows"] = {"fail_check_frames": len(failing), "rows_lines": [p for p in parsed if p[0] == "rows"]}
        found = bool(failing)
    summary["control_discriminates"] = found
    if found:
        return EXIT_FAILED, "the control fails the gate, as it must"
    return EXIT_MET, "the control did not discriminate"


# --- running ----------------------------------------------------------------------------------------------------------------------------

def corrupt_of(item):
    extras = list(item.extras)
    return extras[extras.index(CORRUPT) + 1] if CORRUPT in extras else None


def run_rig(binary, outdir, spec, summary):
    deadline = time.monotonic() + BUDGET_SECONDS
    data = {}
    for item in spec["runs"]:
        if "--export-reference" in item.extras:  # a stale extra snapshot folder (the engine creates it itself)
            dc.shutil.rmtree(item.extras[item.extras.index("--export-reference") + 1], ignore_errors=True)
        record, run_data = dc.execute_run(binary, outdir, item, spec["modes"].get(item.name, spec["mode"]), bool(spec.get("timing", False)), False,
                                          deadline, False, decal_check=decal_check_of(item))
        summary["runs"].append(record)
        summary["report_checks"][item.name] = record["checks"]
        if record["problems"]:
            raise InvalidRun(f"{item.name}: " + "; ".join(record["problems"]))
        line = CONTROL_LOG.get(corrupt_of(item))
        if line is not None and line not in run_data["log"]:
            raise InvalidRun(f"{item.name}: the control log line {line!r} is missing")
        data[item.name] = run_data
    if spec["control"]:
        return judge_control(spec, spec["control"], data, summary)
    return judge(spec, data, summary)


def parse_arguments(argv):
    """(binary, outdir, rig, control, plan) or an error text."""
    arguments, control = list(argv), None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            return "--control needs a value"
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 3:
        return "expected BINARY OUTDIR RIG"
    binary, outdir, rig_name = arguments
    try:
        the_plan = plan(rig_name, control, outdir)
    except ValueError as error:
        return str(error)
    if not pathlib.Path(binary).is_file():
        return f"BINARY {binary!r} is not a file"
    return binary, outdir, rig_name, control, the_plan


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig_name, control, the_plan = parsed
    summary = {"rig": rig_name, "control": control, "exit": EXIT_INVALID, "reason": "", "runs": [], "pairs": {}, "identical": {},
               "footprint": None, "outside": None, "report_checks": {}}
    run_error = write_error = None
    try:
        pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
        verdict, reason = run_rig(binary, outdir, the_plan, summary)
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
        print(f"decal attach rig {rig_name}: " + "; ".join(problems), file=sys.stderr)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"decal attach rig {rig_name}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
