#!/usr/bin/env python3
"""F16 ticket 40 (brief 40b): the backend of the DEC-4 / DEC-7 keys of tools/f16_keys/40.py (decal normals and emission) and of their acceptance
and path-matrix keys.

  uv run ... python -I tools/f16_decal_shade.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_decal_shade_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock.  It REUSES tools/f16_decal_check.py (`dc`): the run executor
and its validity rules (EXIT line, return code, fallback draws, decals.count_last 1 on the decal-normal-* rigs and 3 on the emission and footprint
rigs, no deferred frames), the readers and `bit_differs`.  Every run captures frame 127; a run with problems is exit 3.  `snap` runs export the
reference snapshot (the camera).  Rigs (RIGS below; each a list of (run, mode)):
  normal            G / W (decal-normal-plane, its `-away` twin) and S / V (decal-normal-sphere): DEC-4, the angle between the engine's guide-normal
                    and the reference normal (tools/f16_reference.py decal_normal_reference with the `-away` capture as the receiver) over the
                    reference roi that the engine captured, <= dec4.degrees on BOTH rigs.  Void (exit 3): F = inside the footprint with both captures
                    non-zero; |F minus the band| < 0.9 |F| or F empty (the sphere's facing >= 0.3 exclusion is declared and published, not part
                    of the void rule).  Published: max / mean / p99 per rig and per floor patch, the roi / F / facing-excluded counts, the
                    validations of the `-away` capture (decal_normal_validate) and the plain patch against the reference WITHOUT engine input.
                    Control normal-lerp: S-guide-normal-lerp (engine's normal-lerp switch) and V-guide-normal; exit 1 when the max angle over the
                    sphere roi exceeds dec4.degrees, 0 when it does not; the log holds the engine's line exactly once (else exit 3).
  normal-half / normal-mirrored   the same on decal-normal-plane-half / -mirrored (with their away twins)
  normal-apple9     A (sphere, --force-family apple9) judged as above and byte-identical to S
  normal-resolve    the DEC-4 metric on resolve-normal and the per-component max abs between guide and resolve over the roi <= 2^-10
  normal-rtrefl / normal-async / normal-transients   byte-identical captures (X mode on decal-normal-plane-rtrefl; the debug switches)
  outside-normal    DEC-3 re-run: outside the footprint plus its band, guide-normal and resolve-normal bitwise equal to the `-away` twin
  outside-shade     DEC-3 re-run: whole-image guide-normal / resolve-normal of decal-emission and decal-footprint against their away twins
  emission          E1: D = E - F inside D1 minus the band equals (2, 1, 0.5) within dec7.max_abs; outside every footprint and band bitwise equal
                    (dec7.outside_ulp); masks from decal_reference(snapshot, "footprint") (decal-emission is decal-footprint's scene)
  emission-guide    E2: guide-emission of E and F bitwise equal (dec7.guide_emission_ulp), also under the SSR arm.  Control emission-guide:
                    exit 1 when the pair differs, the log holds the engine's line exactly once
  emission-ssr      E3: E1's D1 rule with dec7.max_abs_ssr; the wall pixels and the control run are published
  emission-overflow E4: E1 on the forced overflow pair (decals.unapplied_overflow_frames_total must be 0)
  emission-unlit / emission-fog   reported only (exit 0 when the runs are valid)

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
USAGE = "usage: f16_decal_shade.py BINARY OUTDIR RIG [--control NAME]"
BUDGET_SECONDS = dc.BUDGET_SECONDS  # 270 s, below the runner's default --timeout 300
VOID_FRACTION = 0.9  # fixture validity rule (brief 40b R5), not a gate threshold
RESOLVE_GUIDE_MAX_ABS = 2.0 ** -10  # ticket 40 acceptance: guide vs resolve normal per component (half-float resolve target, brief 40b R10)
EMISSIVE = np.array([2.0, 1.0, 0.5])  # decal_validation.cpp emissionDecals: D1's emissive (brief 40 "Frozen for brief 40b")
SSR = ("--reflections", "ssr", "--lighting-denoise", "custom")  # replaces R's two values
LERP = ("--debug-decals-corrupt", "normal-lerp")  # src/core/launch_options_f16.cpp kDecalCorrupt
EMISSION_GUIDE = ("--debug-decals-corrupt", "emission-guide")
ASYNC, TRANSIENTS = ("--debug-async-compute",), ("--debug-graph-transients",)
# src/app/engine_f16_decals.cpp:80 / :82 (LOG_INFO inside Engine::initF16Decals), once per run under the control
LERP_LINE = "Decals: the guides kernel blends decal normals with the projector direction (--debug-decals-corrupt normal-lerp, ticket 40)"
EMISSION_LINE = "Decals: the guides kernel adds the decal emission to the DI emission guide (--debug-decals-corrupt emission-guide, ticket 40)"
PL = "decal-normal-plane"
SP = "decal-normal-sphere"
EM, EMA, EMU, EMAU = "decal-emission", "decal-emission-away", "decal-emission-unlit", "decal-emission-away-unlit"
GN, RN, GE, HDR = "guide-normal", "resolve-normal", "guide-emission", "hdr"


def single(name, scene, signal, mode="R", extras=(), snap=False):
    return (dc.Run(name, scene, signal, extras=tuple(extras), snap=snap), mode)


def case(rig, snap, engine, away, guide=None):
    """One DEC-4 evaluation: the reference rig, the snapping run, the engine capture, the `-away` capture and (resolve) the guide capture."""
    return {"rig": rig, "snap": snap, "engine": engine, "away": away, "guide": guide}


def build_rigs():
    rigs = {
        "normal": {"runs": [single("G-guide-normal", PL, GN, snap=True), single("W-guide-normal", PL + "-away", GN),
                            single("S-guide-normal", SP, GN, snap=True), single("V-guide-normal", SP + "-away", GN)],
                   "judge": "dec4", "cases": [case("normal-plane", "G-guide-normal", "G-guide-normal", "W-guide-normal"),
                                              case("normal-sphere", "S-guide-normal", "S-guide-normal", "V-guide-normal")]},
        "normal-half": {"runs": [single("H-guide-normal", PL + "-half", GN, snap=True), single("W-guide-normal", PL + "-away", GN)],
                        "judge": "dec4", "cases": [case("normal-plane-half", "H-guide-normal", "H-guide-normal", "W-guide-normal")]},
        "normal-mirrored": {"runs": [single("M-guide-normal", PL + "-mirrored", GN, snap=True),
                                     single("N-guide-normal", PL + "-mirrored-away", GN)],
                            "judge": "dec4", "cases": [case("normal-plane-mirrored", "M-guide-normal", "M-guide-normal", "N-guide-normal")]},
        "normal-apple9": {"runs": [single("A-guide-normal", SP, GN, extras=dc.APPLE9, snap=True), single("S-guide-normal", SP, GN),
                                   single("V-guide-normal", SP + "-away", GN)],
                          "judge": "dec4", "cases": [case("normal-sphere", "A-guide-normal", "A-guide-normal", "V-guide-normal")],
                          "identical": [("A-guide-normal", "S-guide-normal")]},
        "normal-resolve": {"runs": [single("G-guide-normal", PL, GN, snap=True), single("G-resolve-normal", PL, RN),
                                    single("W-guide-normal", PL + "-away", GN), single("S-guide-normal", SP, GN, snap=True),
                                    single("S-resolve-normal", SP, RN), single("V-guide-normal", SP + "-away", GN)],
                           "judge": "dec4",
                           "cases": [case("normal-plane", "G-guide-normal", "G-resolve-normal", "W-guide-normal", "G-guide-normal"),
                                     case("normal-sphere", "S-guide-normal", "S-resolve-normal", "V-guide-normal", "S-guide-normal")]},
        "normal-rtrefl": {"runs": [single("G-guide-normal", PL, GN), single("X-guide-normal", PL + "-rtrefl", GN, "X")],
                          "judge": "identical", "identical": [("G-guide-normal", "X-guide-normal")]},
        "outside-normal": {"runs": [single("G-guide-normal", PL, GN, snap=True), single("W-guide-normal", PL + "-away", GN),
                                    single("G-resolve-normal", PL, RN), single("W-resolve-normal", PL + "-away", RN),
                                    single("S-guide-normal", SP, GN, snap=True), single("V-guide-normal", SP + "-away", GN),
                                    single("S-resolve-normal", SP, RN), single("V-resolve-normal", SP + "-away", RN)],
                           "judge": "outside",
                           "groups": [("normal-plane", "G-guide-normal", [("G-guide-normal", "W-guide-normal"), ("G-resolve-normal", "W-resolve-normal")]),
                                      ("normal-sphere", "S-guide-normal", [("S-guide-normal", "V-guide-normal"), ("S-resolve-normal", "V-resolve-normal")])]},
        "outside-shade": {"runs": [single("E-guide-normal", EM, GN), single("F-guide-normal", EMA, GN), single("E-resolve-normal", EM, RN),
                                   single("F-resolve-normal", EMA, RN), single("K-guide-normal", "decal-footprint", GN),
                                   single("L-guide-normal", "decal-footprint-away", GN)],
                          "judge": "whole", "pairs": [("E-guide-normal", "F-guide-normal"), ("E-resolve-normal", "F-resolve-normal"),
                                                      ("K-guide-normal", "L-guide-normal")]},
        "emission": {"runs": [single("E-hdr", EM, HDR, snap=True), single("F-hdr", EMA, HDR)], "judge": "e1", "snap": "E-hdr", "pair": ("E-hdr", "F-hdr")},
        "emission-guide": {"runs": [single("E-guide-emission", EM, GE), single("F-guide-emission", EMA, GE),
                                    single("E-guide-emission-ssr", EM, GE, extras=SSR), single("F-guide-emission-ssr", EMA, GE, extras=SSR)],
                           "judge": "guide-pairs", "pairs": [("E-guide-emission", "F-guide-emission"), ("E-guide-emission-ssr", "F-guide-emission-ssr")]},
        "emission-ssr": {"runs": [single("E-hdr-ssr", EM, HDR, extras=SSR, snap=True), single("F-hdr-ssr", EMA, HDR, extras=SSR),
                                  single("E-hdr-ssr-control", EM, HDR, extras=SSR + EMISSION_GUIDE)],
                         "judge": "e3", "snap": "E-hdr-ssr", "pair": ("E-hdr-ssr", "F-hdr-ssr"), "control_run": "E-hdr-ssr-control"},
        "emission-overflow": {"runs": [single("O-hdr", EM, HDR, extras=dc.OVERFLOW, snap=True), single("P-hdr", EMA, HDR, extras=dc.OVERFLOW)],
                              "judge": "e1", "snap": "O-hdr", "pair": ("O-hdr", "P-hdr"), "forced": {"O-hdr", "P-hdr"}, "unapplied": True},
        "emission-unlit": {"runs": [single("U-hdr", EMU, HDR, "U", snap=True), single("Q-hdr", EMAU, HDR, "U"),
                                    single("UO-hdr", EMU, HDR, "U", dc.OVERFLOW), single("QO-hdr", EMAU, HDR, "U", dc.OVERFLOW)],
                           "judge": "unlit", "snap": "U-hdr", "pairs": [("U-hdr", "Q-hdr"), ("UO-hdr", "QO-hdr")], "forced": {"UO-hdr", "QO-hdr"}},
        "emission-fog": {"runs": [single("E-hdr-fog", EM, HDR, extras=dc.ATMOSPHERE, snap=True), single("F-hdr-fog", EMA, HDR, extras=dc.ATMOSPHERE)],
                         "judge": "fog", "snap": "E-hdr-fog", "pair": ("E-hdr-fog", "F-hdr-fog")},
    }
    for name, flag in (("async", ASYNC), ("transients", TRANSIENTS)):
        rigs[f"normal-{name}"] = {"runs": [single("G-guide-normal", PL, GN), single(f"G-guide-normal-{name}", PL, GN, extras=flag)],
                                  "judge": "identical", "identical": [("G-guide-normal", f"G-guide-normal-{name}")]}
    return rigs


RIGS = build_rigs()
CONTROLS = {"normal-lerp": ("normal",), "emission-guide": ("emission-guide",)}


def control_runs(rig, control):
    """The runs a control needs: normal-lerp the sphere run with the switch plus the unchanged away twin, emission-guide the E run with the
    switch against the plain F run."""
    if control not in CONTROLS or rig not in CONTROLS[control]:
        raise KeyError((rig, control))
    if control == "normal-lerp":
        return [single("S-guide-normal-lerp", SP, GN, extras=LERP, snap=True), single("V-guide-normal", SP + "-away", GN)]
    return [single("E-guide-emission-control", EM, GE, extras=EMISSION_GUIDE), single("F-guide-emission", EMA, GE)]


# --- the judges ------------------------------------------------------------------------------------------------------------------------

def nonzero(image):
    return (np.asarray(image) != 0).any(axis=2)


def degrees_between(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    cosine = (a * b).sum(axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def angle_numbers(angles):
    if not len(angles):
        return {"pixels": 0, "max": None, "mean": None, "p99": None}
    return {"pixels": int(len(angles)), "max": float(angles.max()), "mean": float(angles.mean()), "p99": float(np.percentile(angles, 99))}


def judge_case(item, data, summary, reasons, limit):
    """DEC-4 on one rig: the engine's normal against the reference over the roi; returns the max angle over the roi."""
    snapshot, rig = data[item["snap"]]["snap"], item["rig"]
    engine, away = data[item["engine"]]["pfm"], data[item["away"]]["pfm"]
    reference = f16_reference.decal_normal_reference(snapshot, rig, away)
    valid = nonzero(engine) & nonzero(away)
    footprint = np.asarray(reference["inside"]) & valid
    band = np.asarray(reference["band"])
    if not footprint.any() or (footprint & ~band).sum() < VOID_FRACTION * footprint.sum():
        raise InvalidRun(f"{rig}: the footprint holds {int((footprint & ~band).sum())} of {int(footprint.sum())} valid pixels outside the band "
                         f"(void below {VOID_FRACTION:.0%})")
    roi = np.asarray(reference["roi"]) & nonzero(engine)
    if not roi.any():
        raise InvalidRun(f"{rig}: the roi is empty")
    angles = degrees_between(engine[roi], reference["normal"][roi])
    sphere = f16_reference.DECAL_NORMAL_RIGS[rig]["surface"] == "sphere"
    excluded = footprint & ~band & (np.asarray(reference["facing"]) < f16_reference.DECAL_NORMAL_FACING_MIN)
    document = {"roi": angle_numbers(angles), "footprint_pixels": int(footprint.sum()), "footprint_outside_band_pixels": int((footprint & ~band).sum()),
                "bound": limit, "facing_excluded_pixels": int(excluded.sum()) if sphere else 0, "patches": {}}
    if not sphere:
        angle_map = np.full(roi.shape, np.nan)
        angle_map[roi] = angles
        for patch in range(3):
            document["patches"][str(patch)] = angle_numbers(angle_map[roi & (np.asarray(reference["patch"]) == patch)])
        plain = f16_reference.decal_normal_reference(snapshot, rig)
        free = np.asarray(plain["roi"]) & nonzero(engine) & (np.asarray(plain["patch"]) == 0)
        document["plain_without_engine_input"] = angle_numbers(degrees_between(engine[free], plain["normal"][free])) if free.any() else None
    document["validation"] = f16_reference.decal_normal_validate(snapshot, rig, away)
    worst = document["roi"]["max"]
    if not worst <= limit:
        reasons.append(f"{item['engine']}: {rig} normal max angle {worst} degrees over the roi (at most {limit})")
    if item["guide"] is not None:
        guide = data[item["guide"]]["pfm"]
        both = roi & nonzero(guide)
        deviation = float(np.abs(guide.astype(np.float64) - engine.astype(np.float64))[both].max()) if both.any() else None
        document["guide_resolve_max_abs"] = {"value": deviation, "pixels": int(both.sum()), "bound": RESOLVE_GUIDE_MAX_ABS}
        if deviation is None:
            raise InvalidRun(f"{rig}: no roi pixel is non-zero in both the guide and the resolve capture")
        if not deviation <= RESOLVE_GUIDE_MAX_ABS:
            reasons.append(f"{item['engine']}: guide and resolve normal differ by {deviation} per component over the roi (at most {RESOLVE_GUIDE_MAX_ABS})")
    summary["published"].setdefault("dec4", {})[item["engine"] + "@" + rig] = document
    return worst


def judge_dec4(spec, data, summary, reasons):
    limit = dc.threshold("dec4", "degrees")
    for item in spec["cases"]:
        judge_case(item, data, summary, reasons, limit)


def judge_outside(spec, data, summary, reasons):
    limit = dc.threshold("dec3", "ulp")
    counts = summary["published"].setdefault("outside", {})
    for rig, snap, pairs in spec["groups"]:
        surfaces = f16_reference.decal_normal_surfaces(data[snap]["snap"], rig)
        outside = ~np.asarray(surfaces["inside"]) & ~np.asarray(surfaces["band"])
        for a, b in pairs:
            region = outside & nonzero(data[a]["pfm"]) & nonzero(data[b]["pfm"])
            if not region.any():
                raise InvalidRun(f"{rig}: no pixel outside the footprint and its band is non-zero in both {a} and {b}")
            differing = int((dc.bit_differs(data[a]["pfm"], data[b]["pfm"]) & region).sum())
            counts[f"{a}=={b}"] = {"pixels": int(region.sum()), "differing": differing}
            if differing > limit:
                reasons.append(f"{a} and {b}: {differing} pixels outside the footprint plus its band differ bitwise (at most {limit})")


def judge_whole(spec, data, summary, reasons):
    limit = dc.threshold("dec3", "ulp")
    counts = summary["published"].setdefault("whole", {})
    for a, b in spec["pairs"]:
        differing = int(dc.bit_differs(data[a]["pfm"], data[b]["pfm"]).sum())
        counts[f"{a}=={b}"] = {"differing": differing}
        if differing > limit:
            reasons.append(f"{a} and {b}: {differing} pixels differ bitwise on the whole image (at most {limit})")


def emission_masks(snapshot):
    """Footprint masks of decal-footprint's reference (decal-emission is its scene: D1 = bit 0): (D1 minus the band, outside every footprint
    and band, plane, inside)."""
    reference = f16_reference.decal_reference(snapshot, "footprint")
    inside = np.asarray(reference["inside"]).astype(np.int64)
    band = np.asarray(reference["band"]) != 0
    return (((inside & 1) != 0) & ~band), ((inside == 0) & ~band), np.asarray(reference["plane"]).astype(np.int64), inside, band


def difference(data, e_name, f_name):
    return data[e_name]["pfm"].astype(np.float64) - data[f_name]["pfm"].astype(np.float64)


def d1_numbers(delta, d1):
    deviation = np.abs(delta - EMISSIVE)[d1]
    return {"pixels": int(d1.sum()), "max_abs": float(deviation.max()), "mean_abs": float(deviation.mean())}


def judge_e1(spec, data, summary, reasons, key="e1"):
    limit = dc.threshold("dec7", "max_abs")
    outside_limit = dc.threshold("dec7", "outside_ulp")
    e_name, f_name = spec["pair"]
    d1, outside, _, _, _ = emission_masks(data[spec["snap"]]["snap"])
    if not d1.any():
        raise InvalidRun("decal D1 has no judged pixel outside the band")
    document = d1_numbers(difference(data, e_name, f_name), d1)
    document["bound"] = limit
    differing = int((dc.bit_differs(data[e_name]["pfm"], data[f_name]["pfm"]) & outside).sum())
    document["outside_pixels"], document["outside_differing"], document["outside_bound"] = int(outside.sum()), differing, outside_limit
    summary["published"][key] = document
    if not document["max_abs"] <= limit:
        reasons.append(f"{e_name} - {f_name}: D1 differs from the emissive (2, 1, 0.5) by {document['max_abs']} (at most {limit})")
    if differing > outside_limit:
        reasons.append(f"{e_name} and {f_name}: {differing} pixels outside every footprint differ bitwise (at most {outside_limit})")
    if spec.get("unapplied"):
        for name in sorted(spec["forced"]):
            value = data[name]["report"]["decals"].get("unapplied_overflow_frames_total")
            if value != 0:
                reasons.append(f"{name}: decals.unapplied_overflow_frames_total is {value!r}, expected 0 (regression guard on the decorated overflow sites)")


def wall_numbers(delta, plane, inside, band):
    wall = (plane == 1) & (inside == 0) & ~band
    changed = (delta != 0).any(axis=2) & wall
    return {"pixels": int(changed.sum()), "mean_of_channel_mean": float(delta.mean(axis=2)[changed].mean()) if changed.any() else None}


def judge_e3(spec, data, summary, reasons):
    limit = dc.threshold("dec7", "max_abs_ssr")
    e_name, f_name = spec["pair"]
    d1, _, plane, inside, band = emission_masks(data[spec["snap"]]["snap"])
    if not d1.any():
        raise InvalidRun("decal D1 has no judged pixel outside the band")
    delta = difference(data, e_name, f_name)
    document = d1_numbers(delta, d1)
    document["bound"] = limit
    document["wall"] = wall_numbers(delta, plane, inside, band)  # published, not judged (the ticket's "> 0.05")
    control = spec["control_run"]
    document["control_wall"] = wall_numbers(difference(data, control, f_name), plane, inside, band)  # reported only
    summary["published"]["e3"] = document
    if not document["max_abs"] <= limit:
        reasons.append(f"{e_name} - {f_name}: D1 differs from the emissive (2, 1, 0.5) by {document['max_abs']} (at most {limit})")


def judge_guide_pairs(spec, data, summary, reasons):
    limit = dc.threshold("dec7", "guide_emission_ulp")
    counts = summary["published"].setdefault("guide_emission", {})
    for e_name, f_name in spec["pairs"]:
        differing = int(dc.bit_differs(data[e_name]["pfm"], data[f_name]["pfm"]).sum())
        counts[f"{e_name}=={f_name}"] = {"differing": differing}
        if differing > limit:
            reasons.append(f"{e_name} and {f_name}: {differing} guide-emission pixels differ bitwise (at most {limit})")


def judge_unlit(spec, data, summary, reasons):
    d1, outside, _, _, _ = emission_masks(data[spec["snap"]]["snap"])
    if not d1.any():
        raise InvalidRun("decal D1 has no judged pixel outside the band")
    for e_name, f_name in spec["pairs"]:
        document = d1_numbers(difference(data, e_name, f_name), d1)
        document["outside_differing"] = int((dc.bit_differs(data[e_name]["pfm"], data[f_name]["pfm"]) & outside).sum())
        summary["published"].setdefault("unlit", {})[f"{e_name}-{f_name}"] = document


def judge_fog(spec, data, summary, reasons):
    d1, _, _, _, _ = emission_masks(data[spec["snap"]]["snap"])
    if not d1.any():
        raise InvalidRun("decal D1 has no judged pixel outside the band")
    ratio = (difference(data, *spec["pair"]) / EMISSIVE)[d1]
    summary["published"]["fog"] = {"pixels": int(d1.sum()), "min": [float(v) for v in ratio.min(axis=0)], "mean": [float(v) for v in ratio.mean(axis=0)],
                                   "max": [float(v) for v in ratio.max(axis=0)]}


JUDGES = {"dec4": judge_dec4, "outside": judge_outside, "whole": judge_whole, "e1": judge_e1, "e3": judge_e3, "guide-pairs": judge_guide_pairs,
          "unlit": judge_unlit, "fog": judge_fog}


def judge(rig, data, summary):
    spec = RIGS[rig]
    reasons = []
    if spec["judge"] != "identical":
        JUDGES[spec["judge"]](spec, data, summary, reasons)
    dc.check_identical(spec, data, summary, reasons)
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def expect_line(data, name, line):
    seen = data[name]["log"].count(line)
    if seen != 1:
        raise InvalidRun(f"{name}: the engine's control line appears {seen} times in the log, expected once")


def judge_control(rig, control, data, summary):
    reasons = []
    if control == "normal-lerp":
        expect_line(data, "S-guide-normal-lerp", LERP_LINE)
        judge_case(case("normal-sphere", "S-guide-normal-lerp", "S-guide-normal-lerp", "V-guide-normal"), data, summary, reasons,
                   dc.threshold("dec4", "degrees"))
    else:
        expect_line(data, "E-guide-emission-control", EMISSION_LINE)
        limit = dc.threshold("dec7", "guide_emission_ulp")
        differing = int(dc.bit_differs(data["E-guide-emission-control"]["pfm"], data["F-guide-emission"]["pfm"]).sum())
        summary["published"]["guide_emission_control"] = {"differing": differing, "bound": limit}
        if differing > limit:
            reasons.append(f"{differing} guide-emission pixels differ between the control run and the plain run (at most {limit})")
    summary["control_discriminates"] = bool(reasons)
    if reasons:
        return EXIT_FAILED, "the control fails the gate, as it must: " + "; ".join(reasons)
    return EXIT_MET, "the control did not discriminate"


def run_rig(binary, outdir, rig, control, summary):
    runs = control_runs(rig, control) if control else RIGS[rig]["runs"]
    forced = set() if control else set(RIGS[rig].get("forced", ()))
    deadline = time.monotonic() + BUDGET_SECONDS
    data = {}
    for run, mode in runs:
        record, run_data = dc.execute_run(binary, outdir, run, mode, False, run.name in forced, deadline)
        summary["runs"].append(record)
        summary["report_checks"][run.name] = record["checks"]
        if record["problems"]:
            raise InvalidRun(f"{run.name}: " + "; ".join(record["problems"]))
        data[run.name] = run_data
    if control:
        return judge_control(rig, control, data, summary)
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
    summary = {"rig": rig, "control": control, "exit": EXIT_INVALID, "reason": "", "runs": [], "identical": {}, "report_checks": {}, "published": {}}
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
        print(f"decal shade rig {rig}: " + "; ".join(problems), file=sys.stderr)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"decal shade rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
