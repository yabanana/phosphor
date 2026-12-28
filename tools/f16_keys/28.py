"""F16 ticket 28 (brief 28a1): the runner side of liquids with a scene-depth thickness -- RAS-4 on the flat-bed rigs `ras-liquid-flat-bed` and
`ras-liquid-flat-bed/hint=0` (the closed form of a plane-parallel layer, `tools/f16_raster_reference.py liquid`, frozen control
`thickness-from-hint`), the identity and report-only keys of the rig, the budget glass made liquid (`ras-budget-pane/liquid=1`, a cost capture)
and the row of ticket 29's dispersive check -- with the rigs of `TransparencyValidation::rasterLiquidScenarios()`
(src/testbench/transparency_validation.{h,cpp}).

Kinds (evaluated over the captures of the key's folder and of its needs, which sit next to it):
  ras4-liquid        RAS-4: the engine's own `hdr` capture against the closed form of `tools/f16_raster_reference.py liquid` over the water
                     ROI (the reference reads no opaque capture: the bed is unlit and the form is absolute); routing (one routed liquid) and,
                     for the `@rt` key, the effective transmission `rt`; its control `thickness-from-hint`.  Under brief 26's F4 (ii) the
                     overflow run is not applicable.
  ras4-mirrored      `@mirrored`: byte identity of the mirrored run with the rig, else the pre-declared RAS-4 fallback on the own capture.
  ras4-fog-report    report-only: the fogged rig beside the unfogged capture (finite, non-negative, ROI luminance statistics, two 8-bit images).
  ras4-route-report  report-only: the `--transparency off` run (`transparency.effective`, the routed count, the image's finiteness).
`ras-identity` (`@async`, `@transients`) is registered by tools/f16_keys/26.py and evaluates the keys of this module as well;
`ras4-liquid-dispersion` (key 11) is ticket 29's: tools/f16_keys/29.py registers the kind.
Module level is stdlib only: a plan runs without numpy.  No number appears in KEYS; the thresholds come from
tools/f16_thresholds.json through f16_reference.
"""
import json
import pathlib

from f16_evaluation import capture_inputs, finish, import_tools, instance_flags, key_module, missing, sibling

# R11_EXTRA, VARIANT_EXTRA, FOG_EXTRA and MIRROR_FIELD of tools/f16_keys/25b.py, copied (registry modules are loaded by path, never
# imported; the test compares them).
R11_EXTRA = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
VARIANT_EXTRA = {"@apple9": ["--force-family", "apple9"], "@async": ["--debug-async-compute"], "@transients": ["--debug-graph-transients"]}
FOG_EXTRA = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous",
             "--debug-lighting", "1"]
MIRROR_FIELD = "/mirror=1"
# The ticket's "a liquid is routed in every mode": R11 with `--transmission auto`.
R11_AUTO = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]
# The ticket's `ras-liquid-flat-bed@rt` (accepted: --lighting restir and --shadows rt need --rt on, src/core/launch_options.cpp:1379, :1386;
# --transmission auto stays: the raster transport still draws the liquid).
RT_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "restir"]
# Routed instances / materials of the rig (`transparency.raster_transport_instances` / `_materials`, src/diagnostics/bench_report.cpp:235-236): the water.
LIQUID_ROUTED = 1
INSTANCE_FLAG_MIRRORED = 8  # src/renderer/gpu_types.h:50 (1u << 3), as in tools/f16_keys/26.py

# f16-keys begin
KEYS = {
    "ras-liquid-flat-bed": {"gate": "RAS-4", "kind": "ras4-liquid", "threshold": "ras4", "controls": ["thickness-from-hint"], "scene": "ras-liquid-flat-bed", "gated": True, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-liquid-flat-bed/hint=0": {"gate": "RAS-4", "kind": "ras4-liquid", "threshold": "ras4", "controls": ["thickness-from-hint"], "scene": "ras-liquid-flat-bed/hint=0", "gated": True, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-liquid-flat-bed@rt": {"gate": "RAS-4", "kind": "ras4-liquid", "threshold": "ras4", "controls": [], "scene": "ras-liquid-flat-bed", "gated": True, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--rt", "on", "--shadows", "rt", "--lighting", "restir"]},
    "ras-liquid-flat-bed/mirror=1@opaque": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed/mirror=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--capture-linear-signal", "opaque"]},
    "ras-liquid-flat-bed@mirrored": {"gate": None, "kind": "ras4-mirrored", "threshold": "ras4", "controls": [], "scene": "ras-liquid-flat-bed/mirror=1", "gated": True, "needs": ["ras-liquid-flat-bed"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-liquid-flat-bed@async": {"gate": None, "kind": "ras-identity", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed", "gated": True, "needs": ["ras-liquid-flat-bed"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--debug-async-compute"]},
    "ras-liquid-flat-bed@transients": {"gate": None, "kind": "ras-identity", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed", "gated": True, "needs": ["ras-liquid-flat-bed"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--debug-graph-transients"]},
    "ras-liquid-flat-bed@fog": {"gate": None, "kind": "ras4-fog-report", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed", "gated": False, "needs": ["ras-liquid-flat-bed"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1"], "folder_extra": ["--volume-oracle", "oracle"]},
    "ras-liquid-flat-bed@transparency-off": {"gate": None, "kind": "ras4-route-report", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--transparency", "off"]},
    "ras-budget-pane/liquid=1@load-raster": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-budget-pane/liquid=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--resolution", "1920x1080"]},
    "ras-liquid-flat-bed/dispersion=20": {"gate": None, "kind": "ras4-liquid-dispersion", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed/dispersion=20", "gated": False, "needs": ["ras-liquid-flat-bed"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
}
# f16-keys end


def _line(name, result):
    print(f"{name}: mean {result['mean']:.6f} p95 {result['p95']:.6f} roi {result['roi_pixels']}")


def _not_applicable(context):
    """Brief 26's F4 (ii) (brief 28 R18): under OVERFLOW_MODEL "scalar" the indexed liquid fragments take the scalar row, so a
    `--variant overflow` run has nothing to judge against the closed form: a distinct report-only verdict (never `pass` False: the column
    does not fail, it is absent; the orchestrator records it in the battery ledger), else None."""
    if (context or {}).get("variant") == "overflow" and key_module(__file__, "26").OVERFLOW_MODEL == "scalar":
        return {"pass": True, "report_only": True, "controls": {},
                "not_applicable": "26 F4 (ii): indexed liquid fragments take the scalar row; RAS-4 is not judged on @overflow (brief 28 R18)"}
    return None


def _liquid_reference(raster, ref, snapshot, out, control=None):
    """tools/f16_raster_reference.py liquid (in process, no opaque capture) over `snapshot`: (render, mask, roi, report) of `out`; a non-zero
    exit (a refusal) is an error naming its code."""
    out = pathlib.Path(out)
    argv = ["liquid", str(snapshot), "--specular-ms", "on", "--out", str(out)] + (["--control", control] if control else [])
    code = raster.main(argv)
    if code != 0:
        raise RuntimeError(f"f16_raster_reference liquid exit {code}")
    return (ref.read_pfm(out / "render.pfm"), ref.read_pfm(out / "mask.pfm")[..., 0] > 0.5, ref.read_pfm(out / "roi.pfm")[..., 0] > 0.5,
            json.loads((out / "report.json").read_text()))


def _judge_liquid(context, name, spec, folder, ref, compare):
    """The judgement of `ras4-liquid` as a result dict (nothing written, nothing printed): RAS-4 of the own `hdr` capture against the closed
    form over the water ROI, the routing evidence and the controls of `spec`."""
    not_applicable = _not_applicable(context)
    if not_applicable:
        return not_applicable
    problem, data = capture_inputs(ref, name, spec, folder, [])
    if problem:
        return problem
    import f16_raster_reference as raster
    folder = pathlib.Path(folder)
    thresholds, g, candidate = data["thresholds"], data["gate"], data["candidate"]
    floor_fraction = thresholds["common"]["floor_fraction"]
    # The routing evidence: the water counted as one raster-transport instance and material (`transparency.raster_transport_instances` /
    # `_materials`, src/diagnostics/bench_report.cpp:235-236: 28 added no report field, a routed liquid is counted there); the `@rt` key also
    # needs the effective transmission `rt` (`transparency.transmission_effective`, src/diagnostics/bench_report.cpp:221).
    transparency = data["report"]["transparency"]
    instances, materials = transparency["raster_transport_instances"], transparency["raster_transport_materials"]
    effective = transparency.get("transmission_effective")
    reasons = []
    if instances != LIQUID_ROUTED:
        reasons.append(f"raster_transport_instances {instances}, expected {LIQUID_ROUTED}")
    if materials != LIQUID_ROUTED:
        reasons.append(f"raster_transport_materials {materials}, expected {LIQUID_ROUTED}")
    if name.rsplit("@", 1)[-1] == "rt" and effective != "rt":
        reasons.append(f"transmission_effective {effective!r}, expected 'rt'")
    routing_ok = not reasons
    render, mask, roi, report = _liquid_reference(raster, ref, data["snapshot"], folder / "reference")
    e, _ = ref.relative_error(candidate, render, roi, floor_fraction)
    s = compare.stats(e)
    kept = float(roi.sum()) / float(mask.sum()) if mask.sum() else 0.0
    void = bool(kept < thresholds["common"]["roi_min_fraction"])
    if void:
        reasons.append(f"the ROI keeps {kept:.4f} of the mask (void)")
    if s["mean"] > g["mean"] or s["p95"] > g["p95"]:
        reasons.append(f"RAS-4: mean {s['mean']:.6f} (gate {g['mean']}), p95 {s['p95']:.6f} (gate {g['p95']})")
    passed = (not void) and routing_ok and s["mean"] <= g["mean"] and s["p95"] <= g["p95"]
    controls = {}
    for control in spec["controls"]:
        control_render, _, _, _ = _liquid_reference(raster, ref, data["snapshot"], folder / f"control-{control}", control)
        ce, _ = ref.relative_error(candidate, control_render, roi, floor_fraction)
        cs = compare.stats(ce)
        controls[control] = {"fails_gate": bool(cs["mean"] > g["mean"] or cs["p95"] > g["p95"]), "mean": cs["mean"], "p95": cs["p95"]}
    result = {"pass": bool(passed), "mean": s["mean"], "p95": s["p95"], "roi_pixels": int(roi.sum()), "kept": kept,
              "routing": "ok" if routing_ok else "mismatch", "raster_transport_instances": instances, "raster_transport_materials": materials,
              "transmission_effective": effective, "path_mean": report["path_mean"], "exit_margin_min": report["exit_margin_min"],
              "controls": controls}
    if not passed:
        result["reason"] = "; ".join(reasons) if reasons else "RAS-4 not met"
    return result


def ras4_liquid(context, name, spec, folder):
    """RAS-4: the engine's own `hdr` capture against the closed form of `tools/f16_raster_reference.py liquid` over the water ROI (the
    reference reads no opaque capture: the bed is unlit and the closed form is absolute), mean / p95 of `e` against `gates.ras4`; its
    control `thickness-from-hint` is the same tool with the world hint as the path and must exceed the gate."""
    ref, compare = import_tools("f16_reference", "f16_raster_compare")
    folder = pathlib.Path(folder)
    result = _judge_liquid(context, name, spec, folder, ref, compare)
    if "mean" in result:
        _line(name, result)
    return finish(folder, result)


def ras4_mirrored(context, name, spec, folder):
    """`@mirrored` (RB5): the mirrored run's capture is byte-identical to the rig's (need 0) -- the ticket's "0 px against the rig", on the
    linear capture -- else the pre-declared RAS-4 fallback: `ras4-liquid`'s judgement of the own capture (no control).  Evidence from the
    snapshots: exactly one instance carries INSTANCE_FLAG_MIRRORED in the own run and none in the rig's."""
    ref, compare, layers = import_tools("f16_reference", "f16_raster_compare", "f16_raster_layers")
    folder = pathlib.Path(folder)
    needs = spec.get("needs", [])
    problem = missing(folder, name, [(name, "engine.pfm"), (name, "snapshot/scene.json"), (needs[0], "engine.pfm"),
                                      (needs[0], "snapshot/scene.json")])
    if problem:
        return finish(folder, problem)
    need_folder = sibling(folder, name, needs[0])
    a, b = folder / "engine.pfm", need_folder / "engine.pfm"
    equal = a.read_bytes() == b.read_bytes()
    differing = layers.differing_pixels(ref.read_pfm(a), ref.read_pfm(b))
    own = sum(1 for flags in instance_flags(folder / "snapshot" / "scene.json") if flags & INSTANCE_FLAG_MIRRORED)
    plain = sum(1 for flags in instance_flags(need_folder / "snapshot" / "scene.json") if flags & INSTANCE_FLAG_MIRRORED)
    evidence = {"mirrored_instances": own, "plain_capture_mirrored_instances": plain, "ok": own == 1 and plain == 0}
    reasons = []
    if not evidence["ok"]:
        reasons.append(f"mirrored instances: {own} in {name} (expected 1) and {plain} in {needs[0]} (expected 0)")
    result = {"pass": False, "rule": "0-byte", "equal": bool(equal), "differing_pixels": differing, "evidence": evidence, "controls": {}}
    passed = bool(equal and evidence["ok"])
    if not equal:
        fallback = _judge_liquid(context, name, dict(spec, controls=[]), folder, ref, compare)
        result["rule"] = "ras4-fallback"
        result["fallback"] = {key: value for key, value in fallback.items() if key != "controls"}
        passed = bool(evidence["ok"] and fallback["pass"])
        if not fallback["pass"]:
            reasons.append(f"{differing} pixels differ from {needs[0]} and the RAS-4 fallback fails: {fallback.get('reason', 'RAS-4 not met')}")
    result["pass"] = passed
    if not passed:
        result["reason"] = "; ".join(reasons) if reasons else "identity not met"
    print(f"{name}: rule {result['rule']} equal {equal} differing {differing}")
    return finish(folder, result)


def ras4_fog_report(context, name, spec, folder):
    """Report-only (directive S12; the ticket withdrew "against ticket 17's reference"): the fogged rig (own capture F) beside the unfogged
    capture M of need 0.  Published: finite, no negative channel, mean and p99 of F's and M's luminance over the ROI (need 0's
    `reference/roi.pfm`, written by its `ras4-liquid` evaluation; missing: "not available" and only the image checks), and the two 8-bit sRGB
    images `fog-8bit.ppm` / `unfogged-8bit.ppm` (the runner checks `fallbackDraws == 0` and validation itself)."""
    np, ref, compare = import_tools("numpy", "f16_reference", "f16_raster_compare")
    folder = pathlib.Path(folder)
    need = spec.get("needs", [])[0]
    problem = missing(folder, name, [(name, "engine.pfm"), (need, "engine.pfm")])
    if problem:
        return finish(folder, problem)
    need_folder = sibling(folder, name, need)
    fog, plain = ref.read_pfm(folder / "engine.pfm"), ref.read_pfm(need_folder / "engine.pfm")
    if fog.shape != plain.shape:
        raise ValueError(f"the fogged capture is {fog.shape}, the unfogged one {plain.shape}")
    finite_pixels = np.isfinite(fog).all(axis=-1)
    nonfinite = int((~finite_pixels).sum())
    negative = int((finite_pixels & (np.nan_to_num(fog) < 0.0).any(axis=-1)).sum())
    finite, non_negative = nonfinite == 0, negative == 0
    compare.write_srgb8(folder / "fog-8bit.ppm", fog)
    compare.write_srgb8(folder / "unfogged-8bit.ppm", plain)
    result = {"pass": bool(finite and non_negative), "report_only": True, "finite": finite, "non_negative": non_negative,
              "nonfinite_pixels": nonfinite, "negative_pixels": negative,
              "images": {"hdr": str(folder / "engine.pfm"), "unfogged_hdr": str(need_folder / "engine.pfm"),
                         "srgb8": str(folder / "fog-8bit.ppm"), "unfogged_srgb8": str(folder / "unfogged-8bit.ppm")},
              "controls": {}}
    reasons = []
    if nonfinite:
        reasons.append(f"{nonfinite} non-finite pixels")
    if negative:
        reasons.append(f"{negative} negative pixels")
    roi_path = need_folder / "reference" / "roi.pfm"
    if roi_path.is_file():
        roi = ref.read_pfm(roi_path)[..., 0] > 0.5
        luma = np.asarray(ref.LUMA, dtype=np.float64)
        fog_y = np.nan_to_num(fog.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) @ luma
        plain_y = np.nan_to_num(plain.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) @ luma
        f, u = compare.stats(fog_y[roi]), compare.stats(plain_y[roi])
        result["roi"] = {"pixels": int(roi.sum()), "fog": {"mean": f["mean"], "p99": f["p99"]}, "unfogged": {"mean": u["mean"], "p99": u["p99"]}}
        roi_text = str(int(roi.sum()))
    else:
        result["roi"] = "not available"
        roi_text = "not available"
    if reasons:
        result["reason"] = "; ".join(reasons)
    print(f"{name}: finite {finite} non_negative {non_negative} roi {roi_text}")
    return finish(folder, result)


def ras4_route_report(context, name, spec, folder):
    """Report-only (the ticket's `--transparency off` acceptance): from the own report.json `transparency.effective` (expected false: routing
    is enabled only with `--transparency on`, src/app/engine.cpp:1335; src/diagnostics/f16_report_state.cpp:39-40, written at
    src/diagnostics/bench_report.cpp:219) and `transparency.raster_transport_instances` (expected 0), published with the image's finiteness."""
    np, ref = import_tools("numpy", "f16_reference")
    folder = pathlib.Path(folder)
    problem = missing(folder, name, [(name, "engine.pfm"), (name, "report.json")])
    if problem:
        return finish(folder, problem)
    image = ref.read_pfm(folder / "engine.pfm")
    transparency = json.loads((folder / "report.json").read_text())["transparency"]
    effective, routed = transparency["effective"], transparency["raster_transport_instances"]
    finite = bool(np.isfinite(image).all())
    result = {"pass": finite, "report_only": True, "finite": finite, "effective": effective, "raster_transport_instances": routed,
              "as_expected": bool(effective is False and routed == 0), "controls": {}}
    if not finite:
        result["reason"] = "the capture holds non-finite pixels"
    print(f"{name}: effective {effective} routed {routed} finite {finite}")
    return finish(folder, result)


KINDS = {"ras4-liquid": ras4_liquid, "ras4-mirrored": ras4_mirrored, "ras4-fog-report": ras4_fog_report, "ras4-route-report": ras4_route_report}
