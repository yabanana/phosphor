"""F16 ticket 25b (brief 25b): the raster-transport keys of decision 12 -- RAS-1 model, RAS-2 physics, the measured residual of the
declared terms, the support captures and the absence key -- with the four thin rigs of ticket 04's bench
(`TransparencyValidation::rasterScenarios()`: ras-thin-smooth, ras-thin-rough, ras-blended-pane, ras-budget-pane).

Kinds (evaluated over the captures of the key's folder and of its needs, which sit next to it):
  ras1-model    RAS-1: the engine's own `hdr` capture against `tools/f16_raster_reference.py render` fed with the `opaque` capture of the same
                run (need 0), mean / p99 of `e` over the glass ROI against `gates.ras1`; each control (`lod-zero`, `coverage-ignored`) is the
                same tool run with `--control NAME` and must exceed the gate.  Routing (`transparency.raster_transport_instances`) and backdrop
                coverage are checked for the rigs of `f16_raster_compare.PANES` only.
  ras2-mitsuba  RAS-2: the raster capture against Mitsuba 3.9.1 (`tools/f15_transmission_reference.py`, seeds 1 and 2: the noise rule), mean /
                p95 against `gates.ras2`; the F15 RT capture of need 0 must meet the F15 transmission gate against the same Mitsuba image.
  ras2-rt       RAS-2: the raster capture against the engine's F15 RT transport (needs: seed 1, seed 2, the untinted control).
  ras-residual  the residual of the declared reflection and weight terms (`--transmission auto`, exact module, and the fast module) against
                the tool's `--control background-env` image; report-only (RB17).
  ras-bg-absence the `/bg=1` twin reports no Transparency pass and no pyramid.
Variant suffixes (declared here as engine-argument lists, run by tickets 26, 26b, 27, 27b, 28, 29): `@apple9`, `@async`, `@transients`
(`VARIANT_EXTRA`), `@fog` (`FOG_EXTRA`; the consumer appends `--volume-oracle <dir>`; report-only), `@mirrored` (`MIRROR_FIELD`, a suffix of
the rig's scene), `@overflow` = the runner's `--variant overflow` (NOT an extra: its capture expects exit 1) and `@rt` per consuming ticket
(`ras-blended-pane@rt` = `["--rt", "on", "--transmission", "auto"]`).
Module level is stdlib only: a plan runs without numpy.  No number appears in KEYS; the thresholds come from tools/f16_thresholds.json
through f16_reference.
"""
import json
import pathlib

from f16_evaluation import capture_inputs, finish, import_tools

# The common arguments R11 (the base command of tools/f16_check.py supplies the rest): the rigs declare an environment of 0.5, which the
# launcher accepts only with --lighting-denoise custom (src/core/launch_options.cpp:1407); --transmission raster needs --transparency on.
R11_EXTRA = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
# The F15 RT transport convention (tools/f15_check.py:261-265); each key adds its own --lighting-seed (1 or 2).
F15_RT_EXTRA = ["--lighting-denoise", "off", "--specular-ms", "on", "--transmission", "rt", "--rt", "on", "--reflections", "rt",
                "--reflection-samples", "8", "--frames", "128", "--capture-linear-frame", "127", "--capture-linear-accumulate", "112"]
VARIANT_EXTRA = {"@apple9": ["--force-family", "apple9"], "@async": ["--debug-async-compute"], "@transients": ["--debug-graph-transients"]}
FOG_EXTRA = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous",
             "--debug-lighting", "1"]
MIRROR_FIELD = "/mirror=1"

# f16-keys begin
KEYS = {
    "ras-thin-smooth@opaque": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-thin-rough@opaque": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-blended-pane@opaque": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-blended-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--capture-linear-signal", "opaque"]},
    "ras-thin-smooth@f15-rt-seed1": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "off", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt", "--reflection-samples", "8", "--frames", "128", "--capture-linear-frame", "127", "--capture-linear-accumulate", "112"]},
    "ras-thin-smooth@f15-rt-seed2": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "off", "--specular-ms", "on", "--lighting-seed", "2", "--transmission", "rt", "--rt", "on", "--reflections", "rt", "--reflection-samples", "8", "--frames", "128", "--capture-linear-frame", "127", "--capture-linear-accumulate", "112"]},
    "ras-thin-smooth/untinted=1@f15-rt-seed1": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-smooth/untinted=1", "gated": False, "extra": ["--lighting-denoise", "off", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt", "--reflection-samples", "8", "--frames", "128", "--capture-linear-frame", "127", "--capture-linear-accumulate", "112"]},
    "ras-thin-smooth@declared-residual-fast": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--debug-material-module", "fast"]},
    "ras-thin-rough@declared-residual-fast": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--debug-material-module", "fast"]},
    "ras-thin-smooth@load-raster": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-smooth@load-auto": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-smooth@load-rt-transport": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt"]},
    "ras-thin-rough@load-raster": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-rough@load-auto": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-rough@load-rt-transport": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt"]},
    "ras-blended-pane@load-raster": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-blended-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-blended-pane@load-auto": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-blended-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-blended-pane@load-rt-transport": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-blended-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt"]},
    "ras-budget-pane@load-raster": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-budget-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--resolution", "1920x1080"]},
    "ras-budget-pane@load-auto": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-budget-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--resolution", "1920x1080"]},
    "ras-budget-pane@load-rt-transport": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-budget-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt", "--resolution", "1920x1080"]},
    "ras-thin-smooth@model": {"gate": "RAS-1", "kind": "ras1-model", "threshold": "ras1", "controls": [], "scene": "ras-thin-smooth", "gated": False, "needs": ["ras-thin-smooth@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-rough@model": {"gate": "RAS-1", "kind": "ras1-model", "threshold": "ras1", "controls": ["lod-zero"], "scene": "ras-thin-rough", "gated": True, "needs": ["ras-thin-rough@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-blended-pane@model": {"gate": "RAS-1", "kind": "ras1-model", "threshold": "ras1", "controls": ["lod-zero", "coverage-ignored"], "scene": "ras-blended-pane", "gated": True, "needs": ["ras-blended-pane@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-smooth@physics-mitsuba": {"gate": "RAS-2", "kind": "ras2-mitsuba", "threshold": "ras2", "controls": ["transmission-not-tinted"], "scene": "ras-thin-smooth", "gated": True, "needs": ["ras-thin-smooth@f15-rt-seed1"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-smooth@physics-rt": {"gate": "RAS-2", "kind": "ras2-rt", "threshold": "ras2", "controls": ["transmission-not-tinted"], "scene": "ras-thin-smooth", "gated": True, "needs": ["ras-thin-smooth@f15-rt-seed1", "ras-thin-smooth@f15-rt-seed2", "ras-thin-smooth/untinted=1@f15-rt-seed1"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-smooth@declared-residual": {"gate": None, "kind": "ras-residual", "threshold": "ras1", "controls": [], "scene": "ras-thin-smooth", "gated": False, "needs": ["ras-thin-smooth@declared-residual-fast", "ras-thin-smooth@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-rough@declared-residual": {"gate": None, "kind": "ras-residual", "threshold": "ras1", "controls": [], "scene": "ras-thin-rough", "gated": False, "needs": ["ras-thin-rough@declared-residual-fast", "ras-thin-rough@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-budget-pane/bg=1@absence": {"gate": None, "kind": "ras-bg-absence", "threshold": None, "controls": [], "scene": "ras-budget-pane/bg=1", "gated": True, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--resolution", "1920x1080"]},
}
# f16-keys end


def _routing(compare, data, expected_zero=False):
    """RB22: (routed, expected, ok); the routed count of the own report against the rig's pane count (0 for the residual)."""
    routed = data["report"]["transparency"]["raster_transport_instances"]
    expected = 0 if expected_zero else len(compare.PANES[data["rig"]])
    return routed, expected, routed == expected


def _line(name, m, dropped, misses):
    print(f"{name}: mask {m['mask_pixels']} band {m['band_pixels']} roi {m['roi_pixels']} kept {m['kept_fraction']:.4f} "
          f"dropped {dropped} misses {misses}")


def ras1_model(context, name, spec, folder):
    """RAS-1: the engine's hdr capture against the raster reference fed with the opaque capture of the same run (need 0).  Routing and
    backdrop coverage are checked for a rig of compare.PANES only; any other rig records "not checked" for both (RB22)."""
    ref, compare = import_tools("f16_reference", "f16_raster_compare")
    folder = pathlib.Path(folder)
    needs = spec.get("needs", [])
    problem, data = capture_inputs(ref, name, spec, folder, needs)
    if problem:
        return finish(folder, problem)
    thresholds, g, candidate, rig = data["thresholds"], data["gate"], data["candidate"], data["rig"]
    main = compare.raster_reference(data["snapshot"], data["paths"][0], folder / "reference")
    m, e = compare.ras_metric(candidate, main["image"], main["roi"], main["mask"], thresholds)
    reasons = []
    known = rig in compare.PANES
    result = {"pass": False, **m, "dropped_pixels": main["report"]["dropped_pixels"],
              "unrefracted_pixels": main["report"].get("unrefracted_pixels", 0)}
    passed = (not m["void"]) and m["mean"] <= g["mean"] and m["p99"] <= g["p99"]
    if m["void"]:
        reasons.append(f"the ROI keeps {m['kept_fraction']:.4f} of the mask (void)")
    if known:
        height, width = candidate.shape[:2]
        misses = compare.backdrop_misses(main["roi"], "wide" if rig == "ras-budget-pane" else "narrow")
        routed, expected, routing_ok = _routing(compare, data)
        result.update({"backdrop_misses": misses, "raster_transport_instances": routed, "routing": "ok" if routing_ok else "mismatch",
                       "per_pane": compare.per_pane(e, main["roi"], compare.pane_map(rig, width, height))})
        if misses:
            reasons.append(f"{misses} ROI pixels see no backdrop")
        if not routing_ok:
            reasons.append(f"raster_transport_instances {routed}, expected {expected}")
        passed = passed and misses == 0 and routing_ok
    else:
        misses = "n/a"
        result.update({"backdrop_misses": "not checked", "routing": "not checked",
                       "raster_transport_instances": data["report"]["transparency"].get("raster_transport_instances")})
    if m["mean"] > g["mean"] or m["p99"] > g["p99"]:
        reasons.append(f"RAS-1: mean {m['mean']:.6f} (gate {g['mean']}), p99 {m['p99']:.6f} (gate {g['p99']})")
    controls = {}
    for control in spec["controls"]:
        r = compare.raster_reference(data["snapshot"], data["paths"][0], folder / f"control-{control}", control)
        cm, _ = compare.ras_metric(candidate, r["image"], main["roi"], main["mask"], thresholds)
        controls[control] = {"fails_gate": bool(cm["mean"] > g["mean"] or cm["p99"] > g["p99"]), "mean": cm["mean"], "p99": cm["p99"]}
    result["pass"] = bool(passed)
    result["controls"] = controls
    if not passed:
        result["reason"] = "; ".join(reasons) if reasons else "RAS-1 not met"
    _line(name, m, main["report"]["dropped_pixels"], misses)
    return finish(folder, result)


def _physics(compare, name, data, folder, m, e, n, roi, controls, extra_ok, extra_reasons, pair, misses, mask_note):
    """The shared tail of the two RAS-2 kinds: verdict, reasons and the result dict."""
    g = data["gate"]
    routed, expected, routing_ok = _routing(compare, data)
    height, width = data["candidate"].shape[:2]
    result = {"pass": False, **m, "backdrop_misses": misses, "raster_transport_instances": routed, "routing": "ok" if routing_ok else "mismatch",
              "per_pane": compare.per_pane(e, roi, compare.pane_map(data["rig"], width, height)), "controls": controls,
              "noise": {**n, **pair}}
    passed = ((not m["void"]) and (not n["noisy"]) and extra_ok and misses == 0 and routing_ok and m["mean"] <= g["mean"] and m["p95"] <= g["p95"])
    reasons = list(extra_reasons)
    if m["void"]:
        reasons.append(f"the ROI keeps {m['kept_fraction']:.4f} of the mask (void)")
    if misses:
        reasons.append(f"{misses} ROI pixels see no backdrop")
    if not routing_ok:
        reasons.append(f"raster_transport_instances {routed}, expected {expected}")
    if m["mean"] > g["mean"] or m["p95"] > g["p95"]:
        reasons.append(f"RAS-2: mean {m['mean']:.6f} (gate {g['mean']}), p95 {m['p95']:.6f} (gate {g['p95']})")
    result["pass"] = bool(passed)
    if not passed:
        result["reason"] = "; ".join(reasons) if reasons else "RAS-2 not met"
    return result


def ras2_mitsuba(context, name, spec, folder):
    """RAS-2 against Mitsuba (seeds 1 and 2: the noise rule), and the F15 RT capture (need 0) against the same Mitsuba image (RB12)."""
    ref, compare = import_tools("f16_reference", "f16_raster_compare")
    folder = pathlib.Path(folder)
    problem, data = capture_inputs(ref, name, spec, folder, spec.get("needs", []))
    if problem:
        return finish(folder, problem)
    thresholds, g, candidate = data["thresholds"], data["gate"], data["candidate"]
    s1 = compare.mitsuba_reference(data["snapshot"], folder / "mitsuba-seed1", 1, ["transmission-not-tinted"])
    s2 = compare.mitsuba_reference(data["snapshot"], folder / "mitsuba-seed2", 2, [])
    roi, mask = s1["masks"]["roi"], s1["masks"]["glass"]
    n = compare.noise(s2["image"], s1["image"], roi, g, thresholds)
    m, e = compare.ras_metric(candidate, s1["image"], roi, mask, thresholds)
    agree = compare.references_agree(data["images"][0], s1["image"], s1["masks"], s1["report"]["objects"])
    misses = compare.backdrop_misses(roi, "narrow")
    c, _ = compare.ras_metric(candidate, s1["controls"]["transmission-not-tinted"], roi, mask, thresholds)
    controls = {"transmission-not-tinted": {"fails_gate": bool(c["mean"] > g["mean"] or c["p95"] > g["p95"]), "mean": c["mean"], "p95": c["p95"]}}
    reasons = []
    if n["noisy"]:
        reasons.append("the Mitsuba pair is noisy (seeds 1 / 2 above a third of the gate): raise the Mitsuba sample count (x4)")
    if not agree["pass"]:
        reasons.append("the two physical references disagree: explain before judging")
    result = _physics(compare, name, data, folder, m, e, n, roi, controls, agree["pass"], reasons,
                      {"pair": "mitsuba seeds 1 / 2", "spp": compare.MITSUBA_SPP}, misses, "glass")
    result["references_agree"] = agree
    _line(name, m, "n/a", misses)
    return finish(folder, result)


def ras2_rt(context, name, spec, folder):
    """RAS-2 against the engine's F15 RT transport (needs: seed 1, seed 2, the untinted control capture)."""
    ref, compare = import_tools("f16_reference", "f16_raster_compare")
    folder = pathlib.Path(folder)
    problem, data = capture_inputs(ref, name, spec, folder, spec.get("needs", []))
    if problem:
        return finish(folder, problem)
    thresholds, g, candidate = data["thresholds"], data["gate"], data["candidate"]
    seed1, seed2, untinted = data["images"]
    height, width = candidate.shape[:2]
    pmap = compare.pane_map("ras-thin-smooth", width, height)
    roi, mask = compare.erode_same(pmap), pmap >= 0
    n = compare.noise(seed2, seed1, roi, g, thresholds)
    m, e = compare.ras_metric(candidate, seed1, roi, mask, thresholds)
    misses = compare.backdrop_misses(roi, "narrow")
    c, _ = compare.ras_metric(candidate, untinted, roi, mask, thresholds)
    controls = {"transmission-not-tinted": {"fails_gate": bool(c["mean"] > g["mean"] or c["p95"] > g["p95"]), "mean": c["mean"], "p95": c["p95"]}}
    reasons = []
    if n["noisy"]:
        reasons.append("the RT pair is noisy (seeds 1 / 2 above a third of the gate): raise --capture-linear-accumulate / --frames")
    result = _physics(compare, name, data, folder, m, e, n, roi, controls, True, reasons,
                      {"pair": "F15 RT transport, --lighting-seed 1 / 2"}, misses, "pane map")
    _line(name, m, "n/a", misses)
    return finish(folder, result)


def ras_residual(context, name, spec, folder):
    """The residual of the declared reflection and weight terms (RB17): the exact-module capture (own) and the fast-module capture
    (need 0) against the tool's `background-env` image fed with need 1 (the opaque capture); report-only."""
    ref, compare = import_tools("f16_reference", "f16_raster_compare")
    folder = pathlib.Path(folder)
    problem, data = capture_inputs(ref, name, spec, folder, spec.get("needs", []))
    if problem:
        return finish(folder, problem)
    thresholds, g, candidate, rig = data["thresholds"], data["gate"], data["candidate"], data["rig"]
    fast = data["images"][0]
    r = compare.raster_reference(data["snapshot"], data["paths"][1], folder / "reference", "background-env")
    height, width = candidate.shape[:2]
    pmap = compare.pane_map(rig, width, height)
    out = {}
    for label, image in (("exact", candidate), ("fast", fast)):
        m, e = compare.ras_metric(image, r["image"], r["roi"], r["mask"], thresholds)
        out[label] = {"pooled": m, "per_pane": compare.per_pane(e, r["roi"], pmap)}
    within = all(p["mean"] < g["mean"] and p["p99"] < g["p99"] for p in out["exact"]["per_pane"])
    routed, expected, routing_ok = _routing(compare, data, expected_zero=True)
    misses = compare.backdrop_misses(r["roi"], "narrow")
    passed = bool(within and routing_ok)
    result = {"pass": passed, "exact": out["exact"], "fast": out["fast"], "raster_transport_instances": routed,
              "backdrop_misses": misses, "controls": {}}
    reasons = []
    if not within:
        reasons.append("the residual of the declared terms reaches the RAS-1 bounds: correct the reference before ticket 26")
    if not routing_ok:
        reasons.append(f"raster_transport_instances {routed}, expected {expected}")
    if reasons:
        result["reason"] = "; ".join(reasons)
    _line(name, out["exact"]["pooled"], r["report"]["dropped_pixels"], misses)
    return finish(folder, result)


def ras_bg_absence(context, name, spec, folder):
    """The `/bg=1` twin of the budget rig: no Transparency pass and no pyramid (reads the own report.json only)."""
    folder = pathlib.Path(folder)
    path = folder / "report.json"
    if not path.is_file():
        return finish(folder, {"pass": False, "reason": f"missing {path}: select {name}", "controls": {}})
    transparency = json.loads(path.read_text())["transparency"]
    pass_present, pyramid_bytes = transparency["pass_present"], transparency["pyramid_bytes"]
    passed = bool(pass_present is False and pyramid_bytes == 0)
    result = {"pass": passed, "pass_present": pass_present, "pyramid_bytes": pyramid_bytes}
    if not passed:
        result["reason"] = f"pass_present {pass_present}, pyramid_bytes {pyramid_bytes}: the scene without glass must have neither"
    print(f"{name}: pass_present {pass_present} pyramid_bytes {pyramid_bytes}")
    return finish(folder, result)


KINDS = {"ras1-model": ras1_model, "ras2-mitsuba": ras2_mitsuba, "ras2-rt": ras2_rt, "ras-residual": ras_residual,
         "ras-bg-absence": ras_bg_absence}
