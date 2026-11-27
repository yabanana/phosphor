#!/usr/bin/env python3
"""F16 ticket 38c (brief 38c1): the backend of 04's `script` keys `dec-overflow*` (DEC-6) and of the acceptance keys of tools/f16_keys/38c.py.

  uv run ... python -I tools/f16_decal_overflow.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_decal_overflow_check.sh)

RIG = SCENE or SCENE+FORM; SCENE is a key of SCENES (the comparator form is chosen by the scene), FORM one of hdr, material, fog, async,
transients, lobe-guide, apple9, pair, temporal.  M-runs are the meshlet path (no overflow), O-runs the forced indexed overflow
(`dc.OVERFLOW`); one capture per signal per run, frame 127.  The plan (`plan(rig, control)`):
  no form, U      per signal of SIGNALS["U"] an M and an O run (M-hdr snaps for the reference); judge hdr
  no form, lit    per signal of SIGNALS["lit"] an M and an O run (M-guide-albedo snaps when the scene has a reference); judge dec6
  +hdr / +material (lit)  as no form; judge hdr / material.  +fog / +async / +transients (lit): extras on every run; judge dec6
  +lobe-guide     dc.LOBE_GUIDE on every run (decal-features-restir only); judge dec6 plus the lobe-guide lines
  +apple9 (lit)   the four guides as M-<s>-apple9, O-<s>-apple9 and native O-<s>; dec6 on the Apple9 pair, native against Apple9 byte-identical
  +pair / +temporal  A (scene) and B (scene-ref) under forced overflow; judge pair
  --control no-overflow  (lit, no form) M-guide-albedo, M-guide-material, O-guide-albedo-noov, O-guide-material-noov (`NO_OVERFLOW`); dec6
  decal-textured (form "textured", no FORM): the lit plan or the control plan plus `M-shadow-position` (snap, signal shadow-position, last)
  decal-normal-plane / decal-normal-sphere (form "normal", no FORM; ticket 40, brief 40b): the lit plan with M-guide-normal as the snapping run; the
                  control plan is M-guide-normal (snap) and O-guide-normal-noov (forced, `NO_OVERFLOW`), one pair on guide-normal
Comparator table (every number goes into summary["signals"]):
  normal    (ticket 40, brief 40b) max angle in degrees of guide-normal M against O over inside the footprint minus the band, both captures
            non-zero <= dec6.normal_degrees; masks from f16_reference.decal_normal_surfaces of the M-guide-normal snapshot; void below 90 % of
            the footprint valid in both captures (roi() unused); the sphere's facing >= 0.3 subset is published, not judged
  textured  (ticket 39, brief 39b; scene decal-textured, no form, plan plus the run M-shadow-position that snaps) mean |M - O| per channel of
            guide-albedo (r, g, b) and guide-material (roughness, metallic, occlusion) over each decal footprint and their union <=
            dec6.textured_mean_abs; plane and inside bits from the textured reference; void below 90 % of the footprint (no band, roi() unused)
  dec6      max abs over the ROI of guide-albedo (rgb) and of channel 0 (roughness) of guide-material <= dec6.constant_max_abs
  material  max abs over the ROI of channels 1 (metallic) and 2 (occlusion) of guide-material, per channel <= the same field
  hdr       mean abs of hdr over the ROI and over every footprint <= F15_OVERFLOW_MEAN_ABS
  pair      8-bit pixels differing per signal <= dec1.px
The ROI is the pixels valid in both captures minus the band (item 5 of the brief); a lobe-guide FAIL on an M-run and an unapplied overflow
counter on an O-run outside the control are gate reasons; an O-run with a FAIL line is an invalid run (f16_check.overflow_problems).
Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks, a failed write of summary.json
included).  summary.json is written for 0, 1 and 3.  Budget: dc.BUDGET_SECONDS per invocation.
"""
from __future__ import annotations

import json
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
USAGE = "usage: f16_decal_overflow.py BINARY OUTDIR RIG [--control NAME]"
BUDGET_SECONDS = dc.BUDGET_SECONDS  # 270 s (tools/f16_decal_check.py:58), below the runner's default --timeout 300 (tools/f16_check.py:747): R3
# ticket 38c control: src/core/launch_options_f16.cpp:358 (refused only with --decals off, :376)
NO_OVERFLOW = ("--debug-decals-corrupt", "no-overflow")
ASYNC = ("--debug-async-compute",)
TRANSIENTS = ("--debug-graph-transients",)
F15_OVERFLOW_MEAN_ABS = 2e-3  # the F15 overflow rule (tools/f15_transport_overflow_check.sh:7, tools/f13_overflow_emission_check.sh): ticket acceptance, not a decision-12 id
VOID_FRACTION = 0.9  # ticket: void below 90 % of the valid pixels
CAPTURE_BAND_STEP = 1e-3  # a 3 x 3 window whose guide-albedo spread exceeds this is band (piecewise-constant decals)
SIGNALS = {"U": ("hdr", "resolve-normal", "reactive"),
           "lit": ("hdr", "guide-albedo", "guide-material", "guide-normal", "guide-emission", "resolve-normal")}
GATE_SIGNALS = ("guide-albedo", "guide-material")
SCENES = {  # scene -> (rig of tools/f16_reference.py for the band and the footprints, or None; comparator form)
    "decal-footprint": ("footprint", "constant"),
    "decal-footprint-half": ("footprint-half", "constant"),
    "decal-footprint-mirrored": ("footprint", "constant"),
    "decal-footprint-away": ("footprint-away", "constant"),
    "decal-footprint-vc": ("footprint", "constant"),
    "decal-footprint-unlit": ("footprint", "constant"),
    "decal-equals-material-restir": (None, "constant"),
    "decal-equals-material-unlit": (None, "constant"),
    "decal-features-restir": (None, "constant"),
    "decal-textured": (None, "textured"),  # ticket 39 (brief 39b): the plane of each pixel comes from the M-shadow-position capture
    "decal-attached": ("attached", "constant"),  # ticket 41 (brief 41b): the band and footprints come from decal_attached_reference
    "decal-order": ("order", "constant"),  # ticket 41 (brief 41b): the order rig of tools/f16_reference.py
    "decal-normal-plane": (None, "normal"),  # ticket 40 (brief 40b): the masks come from f16_reference.decal_normal_surfaces of the M-guide-normal snapshot
    "decal-normal-sphere": (None, "normal"),  # ticket 40 (brief 40b)
}
FORMS = ("hdr", "material", "fog", "async", "transients", "lobe-guide", "apple9", "pair", "temporal")
FORM_EXTRAS = {"fog": dc.ATMOSPHERE, "async": ASYNC, "transients": TRANSIENTS, "lobe-guide": dc.LOBE_GUIDE}
CONTROLS = ("no-overflow",)
# Engine forms: decals.* and meshlets.overflow_frames (src/diagnostics/bench_report.cpp:256-259), the 38c lane counts a measured overflow
# frame only under the control (src/app/engine_f16_decals.cpp, DECAL_CORRUPT_NO_OVERFLOW); guide captures write 0 in every channel for an
# invalid record (shaders/guide_capture.metal:3,6).


def mode_of(scene):
    """38b1's conventions: suffix -unlit U, -clustered C, -ddgi D, -rtrefl X, otherwise R."""
    for suffix, mode in (("-unlit", "U"), ("-clustered", "C"), ("-ddgi", "D"), ("-rtrefl", "X")):
        if scene.endswith(suffix):
            return mode
    return "R"


def parse_rig(rig):
    scene, _, form = rig.partition("+")
    if scene not in SCENES:
        raise ValueError(f"unknown scene {scene!r} (one of {', '.join(SCENES)})")
    if form and form not in FORMS:
        raise ValueError(f"unknown form {form!r} (one of {', '.join(FORMS)})")
    return scene, form or None


def plan(rig, control=None):
    """The plan of a rig; a usage error raises ValueError."""
    scene, form = parse_rig(rig)
    mode = mode_of(scene)
    lit = mode != "U"
    reference = SCENES[scene][0]
    textured = SCENES[scene][1] == "textured"  # ticket 39 (brief 39b)
    if textured and form is not None:
        raise ValueError(f"{scene} is defined without a form only (ticket 39: the textured comparator reads the M-shadow-position capture)")
    normal = SCENES[scene][1] == "normal"  # ticket 40 (brief 40b)
    if normal and form is not None:  # ticket 40 (brief 40b)
        raise ValueError(f"{scene} is defined without a form only (ticket 40: the normal comparator reads the M-guide-normal capture and snapshot)")
    if control is not None and (control not in CONTROLS or form is not None or not lit):
        raise ValueError(f"the control {control!r} is defined for a lit rig without a form only")
    if form in ("hdr", "material", "fog", "async", "transients", "apple9") and not lit:
        raise ValueError(f"the form {form} needs a lit scene")
    if form == "hdr" and reference is None:
        raise ValueError("the form hdr needs a scene with a reference (ROI and footprints)")
    if form == "lobe-guide" and scene != "decal-features-restir":
        raise ValueError("the form lobe-guide is defined for decal-features-restir only")
    if form == "pair" and not scene.startswith("decal-equals-material-"):
        raise ValueError("the form pair is defined for decal-equals-material scenes only")
    if form == "temporal" and scene != "decal-equals-material-unlit":
        raise ValueError("the form temporal is defined for decal-equals-material-unlit only")
    if not lit and reference is None and form not in ("pair", "temporal"):
        raise ValueError(f"{scene} has no reference: a U rig needs one (ROI and footprints) unless the form is pair or temporal")
    extras = tuple(FORM_EXTRAS.get(form, ()))
    result = {"scene": scene, "form": form, "mode": mode, "runs": [], "reference": reference, "verdict": "dec6", "pairs": [],
              "native": [], "snap": None, "overflow_runs": set(), "lobe_guide": form == "lobe-guide", "control": control}

    def add(name, run_scene, signal, run_extras, snap=False, forced=False):
        result["runs"].append(dc.Run(name, run_scene, signal, extras=tuple(run_extras), snap=snap))
        if forced:
            result["overflow_runs"].add(name)
        if snap:
            result["snap"] = name

    if form in ("pair", "temporal"):
        result["verdict"] = "pair"
        signals = ("hdr", "reactive") if form == "temporal" else ("hdr",) if not lit else ("hdr",) + dc.GUIDES
        run_extras = (dc.TEMPORAL if form == "temporal" else ()) + dc.OVERFLOW
        for signal in signals:
            add(f"A-{signal}", scene, signal, run_extras, forced=True)
            add(f"B-{signal}", scene + "-ref", signal, run_extras, forced=True)
            result["pairs"].append((signal, f"A-{signal}", f"B-{signal}"))
        return result
    if control and normal:  # ticket 40 (brief 40b): one pair on guide-normal, the meshlet run snaps
        add("M-guide-normal", scene, "guide-normal", (), snap=True)
        add("O-guide-normal-noov", scene, "guide-normal", dc.OVERFLOW + NO_OVERFLOW, forced=True)
        result["pairs"].append(("guide-normal", "M-guide-normal", "O-guide-normal-noov"))
        return result
    if control:
        for signal in GATE_SIGNALS:
            add(f"M-{signal}", scene, signal, (), snap=signal == "guide-albedo" and reference is not None)
        for signal in GATE_SIGNALS:
            add(f"O-{signal}-noov", scene, signal, dc.OVERFLOW + NO_OVERFLOW, forced=True)
            result["pairs"].append((signal, f"M-{signal}", f"O-{signal}-noov"))
        if textured:  # ticket 39 (brief 39b): the plane and inside bits of the textured reference
            add("M-shadow-position", scene, "shadow-position", (), snap=True)
        return result
    if form == "apple9":
        for signal in dc.GUIDES:
            add(f"M-{signal}-apple9", scene, signal, dc.APPLE9, snap=signal == "guide-albedo" and reference is not None)
            add(f"O-{signal}-apple9", scene, signal, dc.APPLE9 + dc.OVERFLOW, forced=True)
            add(f"O-{signal}", scene, signal, dc.OVERFLOW, forced=True)
            result["pairs"].append((signal, f"M-{signal}-apple9", f"O-{signal}-apple9"))
            result["native"].append((signal, f"O-{signal}", f"O-{signal}-apple9"))
        return result
    result["verdict"] = {"hdr": "hdr", "material": "material"}.get(form, "hdr" if not lit else "dec6")
    for signal in SIGNALS["lit" if lit else "U"]:
        snap = (signal == ("guide-albedo" if lit else "hdr")) and reference is not None
        snap = snap or (normal and signal == "guide-normal")  # ticket 40 (brief 40b): the normal scenes snap M-guide-normal
        add(f"M-{signal}", scene, signal, extras, snap=snap)
        add(f"O-{signal}", scene, signal, extras + dc.OVERFLOW, forced=True)
        result["pairs"].append((signal, f"M-{signal}", f"O-{signal}"))
    if textured:  # ticket 39 (brief 39b)
        add("M-shadow-position", scene, "shadow-position", (), snap=True)
    return result


# --- ROI and band ---------------------------------------------------------------------------------------------------------------------

def reference_masks(snap_dir, rig):
    """Band, plane and inside masks of the analytic decal reference (tools/f16_reference.py decal_reference) from an exported snapshot."""
    reference = f16_reference.decal_reference(snap_dir, rig)
    return {"band": np.asarray(reference["band"]) != 0, "plane": np.asarray(reference["plane"]),
            "inside": np.asarray(reference["inside"]).astype(np.int64)}


def nonzero(image):
    return (np.asarray(image) != 0).any(axis=2)


def capture_band(image):
    """The 3 x 3 neighbourhood (edge-padded) of a guide-albedo holds a channel spread above CAPTURE_BAND_STEP or a validity change."""
    image = np.asarray(image, dtype=np.float64)
    valid = nonzero(image)
    height, width = valid.shape
    padded, padded_valid = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge"), np.pad(valid, 1, mode="edge")
    low, high, band = image.copy(), image.copy(), np.zeros(valid.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
            low, high = np.minimum(low, shifted), np.maximum(high, shifted)
            band |= padded_valid[1 + dy:1 + dy + height, 1 + dx:1 + dx + width] != valid
    return band | ((high - low).max(axis=2) > CAPTURE_BAND_STEP)


def roi(p, data):
    """valid, band, roi, only_one and footprints of the plan (None for the pair verdict)."""
    if p["verdict"] == "pair":
        return None
    first = p["pairs"][0]
    snap = data[p["snap"]]["snap"] if p["snap"] else None
    masks = reference_masks(snap, p["reference"]) if p["reference"] else None
    if p["mode"] == "U":
        if masks is None:
            raise InvalidRun("a U rig needs the reference for its ROI")
        pair = next(item for item in p["pairs"] if item[0] == "hdr")
        in_m, in_o = nonzero(data[pair[1]]["pfm"]), nonzero(data[pair[2]]["pfm"])
        plane = np.asarray(masks["plane"]) >= 0
        valid = plane & in_m & in_o
        only_one = int(((in_m ^ in_o) & plane).sum())
        band = np.asarray(masks["band"], dtype=bool)
    else:
        pair = next(item for item in p["pairs"] if item[0] == "guide-albedo")
        in_m, in_o = nonzero(data[pair[1]]["pfm"]), nonzero(data[pair[2]]["pfm"])
        valid = in_m & in_o
        only_one = int((in_m ^ in_o).sum())
        band = capture_band(data[pair[1]]["pfm"])
        if masks is not None:
            band = band | np.asarray(masks["band"], dtype=bool)
    region = valid & ~band
    if not valid.any() or region.sum() < VOID_FRACTION * valid.sum():
        raise InvalidRun(f"the ROI holds {int(region.sum())} of {int(valid.sum())} valid pixels (void below {VOID_FRACTION:.0%})")
    footprints = []
    if masks is not None:
        inside = np.asarray(masks["inside"]).astype(np.int64)
        for bit in range(int(inside.max()).bit_length()):
            footprints.append(region & (((inside >> bit) & 1) != 0))
    return {"valid": valid, "band": band, "roi": region, "only_one": only_one, "footprints": footprints}


# --- the comparators ---------------------------------------------------------------------------------------------------------------------

def angles(a, b, region):
    """Max and mean angle in degrees between the normalised vectors over `region` where both are non-zero (None, None when none)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    use = region & (na > 0) & (nb > 0)
    if not use.any():
        return None, None
    cosine = np.clip((a * b).sum(axis=2)[use] / (na[use] * nb[use]), -1.0, 1.0)
    degrees = np.degrees(np.arccos(cosine))
    return float(degrees.max()), float(degrees.mean())


def difference(a, b, region):
    return np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))[region]


def report_signal(signal, a, b, region):
    """The numbers of a signal that is reported, never judged."""
    if signal in ("guide-normal", "resolve-normal"):
        worst, mean = angles(a, b, region)
        return {"max_angle_degrees": worst, "mean_angle_degrees": mean}
    entry = {"max_abs": float(difference(a, b, region).max()) if region.any() else 0.0}
    if signal == "reactive":
        entry["bitwise_px"] = int((dc.bit_differs(a, b) & region).sum())
    return entry


def judge_pair_verdict(p, data, summary, reasons):
    limit = dc.threshold("dec1", "px")
    for signal, a, b in p["pairs"]:
        result = dc.compare_pair(data[a]["pfm"], data[b]["pfm"], signal)
        summary["signals"][signal] = result
        if result["px8"] > limit:
            reasons.append(f"{signal}: {result['px8']} pixels differ in 8 bit between {a} and {b} (at most {limit})")


def judge_masked(p, data, summary, reasons, masks):
    limit = dc.threshold("dec6", "constant_max_abs")
    kind = p["verdict"]
    for signal, m_name, o_name in p["pairs"]:
        a, b = data[m_name]["pfm"], data[o_name]["pfm"]
        region = masks["roi"]
        if signal == "guide-albedo":
            worst = float(difference(a, b, region).max())
            entry = {"max_abs": worst, "judged": kind == "dec6", "bound": limit}
            if p["control"] and masks["footprints"]:  # reported only: the gate failing is the control's verdict
                entry["footprints_max_abs"] = [float(difference(a, b, f).max()) if f.any() else 0.0 for f in masks["footprints"]]
            if kind == "dec6" and not worst <= limit:
                reasons.append(f"{o_name}: guide-albedo max abs {worst} inside the ROI (at most {limit})")
        elif signal == "guide-material":
            per_channel = [float(v) for v in difference(a, b, region).max(axis=0)]
            judged = (0,) if kind == "dec6" else (1, 2) if kind == "material" else ()
            entry = {"max_abs_per_channel": per_channel, "judged_channels": list(judged), "bound": limit}
            for channel in judged:
                if not per_channel[channel] <= limit:
                    reasons.append(f"{o_name}: guide-material channel {channel} max abs {per_channel[channel]} inside the ROI (at most {limit})")
        elif signal == "hdr" and kind == "hdr":
            regions = [("roi", region)] + [(f"footprint-{k}", f) for k, f in enumerate(masks["footprints"])]
            entry = {"mean_abs": {}, "bound": F15_OVERFLOW_MEAN_ABS}
            for label, area in regions:
                if not area.any():
                    raise InvalidRun(f"hdr: the {label} holds no ROI pixel")
                mean = float(difference(a, b, area).mean())
                entry["mean_abs"][label] = mean
                if not mean <= F15_OVERFLOW_MEAN_ABS:
                    reasons.append(f"{o_name}: hdr mean abs {mean} over the {label} (at most {F15_OVERFLOW_MEAN_ABS})")
        else:
            entry = report_signal(signal, a, b, region)
        summary["signals"][signal] = entry


TEXTURED_CHANNELS = (("guide-albedo", ("r", "g", "b")), ("guide-material", ("roughness", "metallic", "occlusion")))


def judge_textured(p, data, summary, reasons):
    """ticket 39 (brief 39b): the textured form of DEC-6.  M = the meshlet run, O = the overflow run of each pair; F = pixels with a plane and
    an inside decal where M's guide-albedo is valid (plane and inside bits of the textured reference, built from the M-shadow-position capture
    and its snapshot); judged region of decal k = footprint k and O's guide-albedo non-zero; mean |M - O| per channel over each judged
    footprint and their union <= dec6.textured_mean_abs.  The 1-pixel box band is removed in the numbers that are published, not judged.
    Never calls roi(): its capture_band would mark the textured interiors as band."""
    limit = dc.threshold("dec6", "textured_mean_abs")
    shadow = data[p["snap"]]
    albedo_pair = next(item for item in p["pairs"] if item[0] == "guide-albedo")
    m_albedo, o_albedo = data[albedo_pair[1]]["pfm"], data[albedo_pair[2]]["pfm"]
    try:
        mip_scale = 2.0 ** float(data[albedo_pair[1]]["report"]["rendering"]["mip_bias_last"])
    except (KeyError, TypeError, ValueError) as error:
        raise InvalidRun(f"{albedo_pair[1]}: the report has no rendering.mip_bias_last ({type(error).__name__})") from error
    valid = nonzero(m_albedo)
    reference = f16_reference.decal_textured_reference(shadow["snap"], shadow["pfm"], valid, "textured", mip_scale)
    plane = np.asarray(reference["plane"]).astype(np.int64)
    inside = np.asarray(reference["inside"]).astype(np.int64)
    band = np.asarray(reference["band"]) != 0
    whole = (plane >= 0) & (inside != 0) & valid
    in_o = nonzero(o_albedo)
    footprints = [whole & (((inside >> bit) & 1) != 0) & in_o for bit in range(int(inside.max()).bit_length())]
    union = np.zeros(whole.shape, dtype=bool)
    for region in footprints:
        union |= region
    if not whole.any() or union.sum() < VOID_FRACTION * whole.sum():
        raise InvalidRun(f"the judged footprints hold {int(union.sum())} of {int(whole.sum())} footprint pixels (void below {VOID_FRACTION:.0%})")
    for bit, region in enumerate(footprints):
        if not region.any():
            raise InvalidRun(f"decal {bit} has no judged pixel")
    summary["roi"] = {"footprint": int(whole.sum()), "union": int(union.sum()), "footprints": [int(r.sum()) for r in footprints]}
    regions = [(f"footprint-{bit}", region) for bit, region in enumerate(footprints)] + [("union", union)]
    for signal, m_name, o_name in p["pairs"]:
        a, b = data[m_name]["pfm"], data[o_name]["pfm"]
        channels = dict(TEXTURED_CHANNELS).get(signal)
        if channels is None:
            summary["signals"][signal] = report_signal(signal, a, b, union)
            continue
        entry = {"mean_abs": {}, "mean_abs_band_removed": {}, "bound": limit, "judged": True}
        for channel, name in enumerate(channels):
            entry["mean_abs"][name], entry["mean_abs_band_removed"][name] = {}, {}
            for label, region in regions:
                mean = float(difference(a[..., channel], b[..., channel], region).mean())
                entry["mean_abs"][name][label] = mean
                trimmed = region & ~band
                entry["mean_abs_band_removed"][name][label] = float(difference(a[..., channel], b[..., channel], trimmed).mean()) if trimmed.any() else None
                if not mean <= limit:
                    reasons.append(f"{o_name}: {signal} {name} mean abs {mean} over the {label} (at most {limit})")
        summary["signals"][signal] = entry


def judge_normal(p, data, summary, reasons):
    """ticket 40 (brief 40b): the normal form of DEC-6.  The masks come from f16_reference.decal_normal_surfaces of the M-guide-normal snapshot
    (rig normal-sphere on decal-normal-sphere, normal-plane otherwise); ROI = inside the footprint, outside the band and non-zero in both captures
    of the guide-normal pair; void below 90 % of the footprint pixels valid in both captures; max angle of M against O over the ROI <=
    dec6.normal_degrees.  The sphere's facing >= 0.3 subset is published, not judged; the other signals are published with report_signal.
    Never calls roi(): its capture_band works on guide-albedo."""
    limit = dc.threshold("dec6", "normal_degrees")
    sphere = p["scene"].startswith("decal-normal-sphere")
    surfaces = f16_reference.decal_normal_surfaces(data[p["snap"]]["snap"], "normal-sphere" if sphere else "normal-plane")
    pair = next(item for item in p["pairs"] if item[0] == "guide-normal")
    m, o = data[pair[1]]["pfm"], data[pair[2]]["pfm"]
    footprint = (np.asarray(surfaces["inside"]) != 0) & nonzero(m) & nonzero(o)
    band = np.asarray(surfaces["band"]) != 0
    region = footprint & ~band
    if not footprint.any() or region.sum() < VOID_FRACTION * footprint.sum():
        raise InvalidRun(f"the ROI holds {int(region.sum())} of {int(footprint.sum())} footprint pixels valid in both captures "
                         f"(void below {VOID_FRACTION:.0%})")
    summary["roi"] = {"footprint": int(footprint.sum()), "roi": int(region.sum()), "band": int((footprint & band).sum())}
    for signal, m_name, o_name in p["pairs"]:
        a, b = data[m_name]["pfm"], data[o_name]["pfm"]
        if signal != "guide-normal":
            summary["signals"][signal] = report_signal(signal, a, b, region)
            continue
        worst, mean = angles(a, b, region)
        entry = {"max_angle_degrees": worst, "mean_angle_degrees": mean, "judged": True, "bound": limit}
        if sphere:
            entry["facing_subset_max_angle_degrees"], _ = angles(a, b, region & (np.asarray(surfaces["facing"]) >= f16_reference.DECAL_NORMAL_FACING_MIN))
        summary["signals"][signal] = entry
        if worst is None:
            raise InvalidRun(f"{o_name}: no ROI pixel is non-zero in both normal captures")
        if not worst <= limit:
            reasons.append(f"{o_name}: guide-normal max angle {worst} degrees inside the ROI (at most {limit})")


def judge(p, data, summary):
    """(exit, reasons) of a plan whose runs all executed validly."""
    reasons = []
    form = SCENES[p["scene"]][1]  # ticket 39 (brief 39b): dispatch on the form BEFORE roi() is called
    if form not in ("constant", "textured", "normal"):  # ticket 40 (brief 40b): "normal" is written; any other form is not
        raise InvalidRun(f"the comparator form {form!r} of {p['scene']} is not written here (no ticket writes it)")
    if form == "textured":
        judge_textured(p, data, summary, reasons)
    elif form == "normal":  # ticket 40 (brief 40b): before roi() is called
        judge_normal(p, data, summary, reasons)
    else:
        masks = roi(p, data)
        if masks is None:
            summary["roi"] = None
            judge_pair_verdict(p, data, summary, reasons)
        else:
            summary["roi"] = {"valid": int(masks["valid"].sum()), "band": int(masks["band"].sum()), "roi": int(masks["roi"].sum()),
                              "only_one": masks["only_one"], "footprints": [int(f.sum()) for f in masks["footprints"]]}
            judge_masked(p, data, summary, reasons, masks)
    for signal, native, apple9 in p["native"]:
        same = data[native]["pfm_bytes"] == data[apple9]["pfm_bytes"]
        summary["signals"].setdefault("apple9-identity", {})[signal] = same
        if not same:
            reasons.append(f"{signal}: {native} and {apple9} are not byte-identical (0 ULP between native and Apple9)")
    for name in sorted(p["overflow_runs"]):
        if not p["control"] and data[name]["report"]["decals"].get("unapplied_overflow_frames_total") != 0:
            reasons.append(f"{name}: decals.unapplied_overflow_frames_total is "
                           f"{data[name]['report']['decals'].get('unapplied_overflow_frames_total')!r}, expected 0 "
                           "(regression guard on the decorated overflow sites, brief 38c item 8 (c))")
    if p["lobe_guide"]:
        for run in p["runs"]:
            lines = dc.lobe_guide_lines(data[run.name]["log"])
            summary["lobe_guide"][run.name] = lines
            for line in lines:
                if isinstance(line, tuple) and line[5] == "FAIL":
                    reasons.append(f"{run.name}: lobe guide FAIL at frame {line[0]} ({line[6]} mismatches)")
    return (EXIT_FAILED if reasons else EXIT_MET), reasons


# --- running ---------------------------------------------------------------------------------------------------------------------------

def run_rig(binary, outdir, p, summary):
    deadline = time.monotonic() + BUDGET_SECONDS
    data = {}
    for run in p["runs"]:
        forced = run.name in p["overflow_runs"]
        record, run_data = dc.execute_run(binary, outdir, run, p["mode"], False, forced, deadline, p["lobe_guide"])
        summary["runs"].append(record)
        if forced:
            checks = record["checks"]
            summary["report_checks"][run.name] = {key: checks.get(key) for key in
                                                  ("unapplied_overflow_frames_total", "overflow_frames", "deferred_frames_total")}
        if record["problems"]:
            raise InvalidRun(f"{run.name}: " + "; ".join(record["problems"]))
        if forced and p["control"]:
            checks = record["checks"]
            if checks["unapplied_overflow_frames_total"] != checks["overflow_frames"]:
                raise InvalidRun(f"{run.name}: the no-overflow switch did not act (decals.unapplied_overflow_frames_total "
                                 f"{checks['unapplied_overflow_frames_total']!r}, meshlets.overflow_frames {checks['overflow_frames']!r})")
        data[run.name] = run_data
    exit_code, reasons = judge(p, data, summary)
    if p["control"]:
        summary["control_discriminates"] = exit_code == EXIT_FAILED
    return exit_code, "; ".join(reasons)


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
    binary, outdir, rig = arguments
    try:
        the_plan = plan(rig, control)
    except ValueError as error:
        return str(error)
    if not pathlib.Path(binary).is_file():
        return f"BINARY {binary!r} is not a file"
    return binary, outdir, rig, control, the_plan


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control, the_plan = parsed
    summary = {"rig": rig, "scene": the_plan["scene"], "form": the_plan["form"], "mode": the_plan["mode"], "control": control,
               "exit": EXIT_INVALID, "reason": "", "runs": [], "signals": {}, "roi": None, "report_checks": {}, "lobe_guide": {}}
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
        print(f"decal overflow rig {rig}: " + "; ".join(problems), file=sys.stderr)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"decal overflow rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
