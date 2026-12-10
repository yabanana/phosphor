"""F16 ticket 27b (brief 27b1): the runner side of the raster transport foreground test and off-screen fallback -- RAS-1 on `ras-foreground`
(frozen control `no-foreground-test`, lod 1.18 control `lod-zero`) and on `ras-offscreen` (frozen control `edge-clamp`), RAS-5 on the
off-screen class of `ras-offscreen`, the depth cross-check of the opaque depth copy, the identity keys of the two rigs, the report-only
atmosphere key, the two script keys of `ras-volume-toggle` (activation and deferral, backend `tools/f16_raster_toggle_check.py`) and the
R16 pair `ras-foreground/emitter=1@opaque` / `ras-foreground@emitter` (a routed volume next to a non-soft emitter: brief 27b R16's
argument-table assumption) -- with the rigs of `TransparencyValidation::rasterExitScenarios()`
(src/testbench/transparency_validation.{h,cpp}: ras-foreground, ras-offscreen; ras-volume-toggle is a script rig).

Kinds (evaluated over the captures of the key's folder and of its needs, which sit next to it):
  ras1-exit             RAS-1 on an exit rig: the engine's own `hdr` capture against `tools/f16_raster_reference.py render` fed with the `opaque`
                        capture of the same run (need 0); routing (`EXIT_RIGS`), backdrop coverage, the pre-measurement preconditions of the
                        ticket's Fixture (the reference's own counts, never the engine's), and for the emitter variant the evidence
                        `particles.drawn_last >= 1` of the own report.  Under brief 26's F4 (ii) the overflow column is not applicable.
  ras5-fallback         RAS-5: `e` over the ROI pixels whose exit point is off screen (class 4 of the reference's `classes.pfm`), p99 against
                        `gates.ras5`; its control `edge-clamp`.
  ras-depth             the engine's `opaque-depth` capture against the reference's ray-cast depth over the ROI (relative 1e-5); its control
                        scales the engine depth by 1.0001.
  ras-atmosphere-report report-only: the off-screen rig under `--atmosphere on` beside the plain capture; finite and non-negative, per-class
                        mean luminance.
`ras-identity` (`@mirrored`, `@async`, `@transients`) is registered by tools/f16_keys/26.py and evaluates the keys of this module as well.
Module level is stdlib only (plan mode runs without numpy); numpy, tools/f16_reference.py, tools/f16_raster_compare.py and
tools/f16_raster_reference.py are imported inside the evaluators (an ImportError is a RuntimeError naming the command), and any other failure
after the argument checks is an invalid run (RuntimeError, verdict 3).  No number appears in KEYS; the thresholds come from
tools/f16_thresholds.json through f16_reference.
"""
import importlib.util
import json
import pathlib
import re
import sys

UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py "
              "--evaluate ...")

# Copied from tools/f16_keys/25b.py:35-42 (registry modules are loaded by path, never imported; the test compares them).
R11_EXTRA = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
VARIANT_EXTRA = {"@apple9": ["--force-family", "apple9"], "@async": ["--debug-async-compute"], "@transients": ["--debug-graph-transients"]}
MIRROR_FIELD = "/mirror=1"
# The ticket's `ras-foreground@rt` arguments (equal to tools/f16_keys/26.py:38; accepted: --lighting restir, --shadows rt and --reflections rt
# need --rt on, src/core/launch_options.cpp:1379, :1386-1387).
RT_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]
ATMOSPHERE_EXTRA = ["--atmosphere", "on"]
# The ticket's pre-measurement numbers ("Fixture": not decision-12 thresholds): the reference's own counts must reach them, else the run is
# void and the rig is widened, never the threshold.
FOREGROUND_MIN = 1500
SILHOUETTE_MAX_FRACTION = 0.01
OFFSCREEN_MIN = 5000
FADE_MIN = 2000
# The ticket's acceptance of the depth cross-check (relative 1e-5 over every ROI pixel) and the scale of its control (relative 1e-4).
DEPTH_RELATIVE = 1e-5
DEPTH_CONTROL_SCALE = 1.0001
# (checker, routed instances: `transparency.raster_transport_instances`, src/diagnostics/bench_report.cpp:236) of each exit rig; the emitter
# variant's rig is `ras-foreground` (`_inputs` takes `spec["scene"].split("/")[0]`, as tools/f16_keys/25b.py:138).
EXIT_RIGS = {"ras-foreground": ("narrow", 1), "ras-offscreen": ("wide", 1)}
EMITTER_FIELD = "emitter=1"
EMITTER_SOFT_FIELD = "emitter=soft"  # F16 closure round (ticket 27c case iv, tools/f16_keys/27c.py): the same emitter with a soft-fade distance

# f16-keys begin
KEYS = {
    "ras-foreground@opaque": {"gate": None, "kind": "support", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-foreground@model": {"gate": "RAS-1", "kind": "ras1-exit", "owner": "27b", "threshold": "ras1", "controls": ["lod-zero", "no-foreground-test"], "scene": "ras-foreground", "gated": True, "needs": ["ras-foreground@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-offscreen@opaque": {"gate": None, "kind": "support", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-offscreen", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-offscreen@fallback": {"gate": "RAS-5", "kind": "ras5-fallback", "owner": "27b", "threshold": "ras5", "controls": ["edge-clamp"], "scene": "ras-offscreen", "gated": True, "needs": ["ras-offscreen@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-offscreen@model": {"gate": "RAS-1", "kind": "ras1-exit", "owner": "27b", "threshold": "ras1", "controls": ["edge-clamp"], "scene": "ras-offscreen", "gated": True, "needs": ["ras-offscreen@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-foreground@rt-opaque": {"gate": None, "kind": "support", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt", "--capture-linear-signal", "opaque"]},
    "ras-foreground@rt": {"gate": "RAS-1", "kind": "ras1-exit", "owner": "27b", "threshold": "ras1", "controls": [], "scene": "ras-foreground", "gated": True, "needs": ["ras-foreground@rt-opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]},
    "ras-foreground/mirror=1@opaque": {"gate": None, "kind": "support", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground/mirror=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-foreground@mirrored": {"gate": None, "kind": "ras-identity", "owner": "27b", "threshold": "ras1", "controls": [], "scene": "ras-foreground/mirror=1", "gated": True, "needs": ["ras-foreground@model", "ras-foreground/mirror=1@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-foreground@async": {"gate": None, "kind": "ras-identity", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground", "gated": True, "needs": ["ras-foreground@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-async-compute"]},
    "ras-foreground@transients": {"gate": None, "kind": "ras-identity", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground", "gated": True, "needs": ["ras-foreground@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-graph-transients"]},
    "ras-offscreen@async": {"gate": None, "kind": "ras-identity", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-offscreen", "gated": True, "needs": ["ras-offscreen@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-async-compute"]},
    "ras-offscreen@transients": {"gate": None, "kind": "ras-identity", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-offscreen", "gated": True, "needs": ["ras-offscreen@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-graph-transients"]},
    "ras-offscreen@atmosphere": {"gate": None, "kind": "ras-atmosphere-report", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-offscreen", "gated": False, "needs": ["ras-offscreen@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--atmosphere", "on"]},
    "ras-foreground@depth": {"gate": None, "kind": "ras-depth", "owner": "27b", "threshold": None, "controls": ["depth-scaled"], "scene": "ras-foreground", "gated": True, "needs": ["ras-foreground@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque-depth"]},
    "ras-volume-toggle@activation": {"gate": None, "kind": "script", "owner": "27b", "threshold": None, "controls": ["no-toggle"], "scene": None, "gated": True, "script": "tools/f16_raster_toggle_check.sh", "rig": "activation"},
    "ras-volume-toggle@deferral": {"gate": None, "kind": "script", "owner": "27b", "threshold": None, "controls": ["pipeline-sync"], "scene": None, "gated": True, "script": "tools/f16_raster_toggle_check.sh", "rig": "deferral", "async": True, "async_why": "rig deferral asserts the frames deferred while the toggled volume pipelines compile without --pipeline-sync (its control pipeline-sync must fail the gate)"},
    "ras-foreground/emitter=1@opaque": {"gate": None, "kind": "support", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground/emitter=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-foreground@emitter": {"gate": "RAS-1", "kind": "ras1-exit", "owner": "27b", "threshold": "ras1", "controls": ["no-foreground-test"], "scene": "ras-foreground/emitter=1", "gated": True, "needs": ["ras-foreground/emitter=1@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
}
# f16-keys end

# The two placeholders this ticket retires, then the fourteen judged keys of this module in key order (the five support captures need no
# activation).
ACTIVATES = ["pending:RAS-1:27b", "pending:RAS-5:27b", "ras-foreground@model", "ras-offscreen@fallback", "ras-offscreen@model", "ras-foreground@rt",
             "ras-foreground@mirrored", "ras-foreground@async", "ras-foreground@transients", "ras-offscreen@async", "ras-offscreen@transients",
             "ras-offscreen@atmosphere", "ras-foreground@depth", "ras-volume-toggle@activation", "ras-volume-toggle@deferral",
             "ras-foreground@emitter"]


# The reference's own counts (tools/f16_raster_reference.py `render`, report.json; `exit_classes`): the pre-measurement assertions read them, no
# engine image is involved.  `mask_pixels` is the tool's mask size (the base of the silhouette fraction).
COUNT_KEYS = ("foreground_pixels", "offscreen_pixels", "fade_band_pixels", "foreground_silhouette_pixels", "mask_pixels")


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory and suffix), as tools/f16_keys/15a.py."""
    folder = pathlib.Path(folder)
    return folder.parent / (sanitize(other_name) + folder.name[len(sanitize(own_name)):])


def _tools():
    try:
        import numpy as np
        tools = str(pathlib.Path(__file__).resolve().parents[1])
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import f16_reference as ref
        import f16_raster_compare as compare
    except ImportError as error:
        raise RuntimeError(f"the exit-rig kinds need numpy, tools/f16_reference.py and tools/f16_raster_compare.py ({error}); "
                           f"run the runner as: {UV_COMMAND}") from error
    return np, ref, compare


def _keys_26():
    """26a1's module (its OVERFLOW_MODEL decides the overflow column), loaded by path as the registry loads every module (the pattern of
    tools/f16_keys/26.py:109-112)."""
    spec = importlib.util.spec_from_file_location("f16_keys_26_for_27b", pathlib.Path(__file__).with_name("26.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _load(ref, folder, name, others):
    """({other: image}, None) or (None, the failing result) when a sibling capture is missing."""
    images = {}
    for other in others:
        path = sibling(folder, name, other) / "engine.pfm"
        if not path.is_file():
            return None, {"pass": False, "reason": f"missing {path}: select {other}", "controls": {}}
        images[other] = ref.read_pfm(path)
    return images, None


def _inputs(ref, name, spec, folder, needs):
    """(problem, data): the own capture, snapshot and report of `folder`, the thresholds and the images of `needs` (in order); the rig is
    the scene's base (`ras-foreground` for `ras-foreground/emitter=1`), as tools/f16_keys/25b.py:138."""
    folder = pathlib.Path(folder)
    for path in (folder / "engine.pfm", folder / "snapshot"):
        if not path.exists():
            return {"pass": False, "reason": f"missing {path}: select {name}", "controls": {}}, None
    images, problem = _load(ref, folder, name, needs)
    if problem:
        return problem, None
    report_path = folder / "report.json"
    if not report_path.is_file():
        return {"pass": False, "reason": f"missing {report_path}: select {name}", "controls": {}}, None
    thresholds = ref.load_thresholds()
    data = {"candidate": ref.read_pfm(folder / "engine.pfm"), "snapshot": folder / "snapshot", "thresholds": thresholds,
            "report": json.loads(report_path.read_text()), "images": [images[need] for need in needs],
            "paths": [sibling(folder, name, need) / "engine.pfm" for need in needs], "rig": spec["scene"].split("/")[0]}
    if spec["threshold"]:
        data["gate"] = thresholds["gates"][spec["threshold"]]
    return None, data


def _line(name, m, dropped, misses, suffix=""):
    print(f"{name}: mask {m['mask_pixels']} band {m['band_pixels']} roi {m['roi_pixels']} kept {m['kept_fraction']:.4f} "
          f"dropped {dropped} misses {misses}{suffix}")


def _counts(report):
    """The reference's counts of its own report.json (an absent key is a KeyError: an invalid run, the tool does not publish them)."""
    return {key: int(report[key]) for key in COUNT_KEYS}


def _precondition(rig, counts):
    """The ticket's pre-measurement assertions (Fixture; RB3): None when the rig's counts meet them, else the text of the first miss.  The
    remedy is the ticket's: the rig is widened before measurement, never the threshold."""
    if rig == "ras-foreground":
        if counts["foreground_pixels"] < FOREGROUND_MIN:
            return f"foreground_pixels {counts['foreground_pixels']} is below {FOREGROUND_MIN}"
        limit = SILHOUETTE_MAX_FRACTION * counts["mask_pixels"]
        if not counts["foreground_silhouette_pixels"] < limit:  # strict: exactly 1 % of the mask is not below it
            return (f"foreground_silhouette_pixels {counts['foreground_silhouette_pixels']} is not below {SILHOUETTE_MAX_FRACTION:g} of the "
                    f"mask ({counts['mask_pixels']} pixels)")
    elif rig == "ras-offscreen":
        if counts["offscreen_pixels"] < OFFSCREEN_MIN:
            return f"offscreen_pixels {counts['offscreen_pixels']} is below {OFFSCREEN_MIN}"
        if counts["fade_band_pixels"] < FADE_MIN:
            return f"fade_band_pixels {counts['fade_band_pixels']} is below {FADE_MIN}"
    return None


def _precondition_reason(text):
    return f"precondition {text}: the rig must be widened, never the threshold"


def _not_applicable(context):
    """Brief 26's F4 (ii) (brief 27b R17): under OVERFLOW_MODEL "scalar" the overflow column of RAS-1 / RAS-5 does not exist, so a
    `--variant overflow` run has nothing to judge: a distinct report-only verdict (never `pass` False: the column does not fail, it is
    absent; the orchestrator records it in the battery ledger), else None."""
    if (context or {}).get("variant") == "overflow" and _keys_26().OVERFLOW_MODEL == "scalar":
        return {"pass": True, "report_only": True, "controls": {},
                "not_applicable": "the overflow column of RAS-1 / RAS-5 under brief 26's F4 (ii) (brief 27b R17)"}
    return None


def _routing(data, expected):
    """(routed, ok): `transparency.raster_transport_instances` of the own report (src/diagnostics/bench_report.cpp:236) against the rig's count."""
    routed = data["report"]["transparency"]["raster_transport_instances"]
    return routed, routed == expected


def ras1_exit(context, name, spec, folder):
    """RAS-1 on an exit rig: the engine's hdr capture against the raster reference fed with the opaque capture of the same run (need 0);
    routing, backdrop coverage and the ticket's pre-measurement preconditions (the reference's own counts); for the emitter variant
    (`/emitter=1`, RB11) the evidence `particles.drawn_last >= 1` of the own report: without it the key could pass with no particle draw."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        not_applicable = _not_applicable(context)
        if not_applicable:
            return _finish(folder, not_applicable)
        problem, data = _inputs(ref, name, spec, folder, spec.get("needs", []))
        if problem:
            return _finish(folder, problem)
        thresholds, g, candidate, rig = data["thresholds"], data["gate"], data["candidate"], data["rig"]
        checker, expected = EXIT_RIGS[rig]  # a rig outside EXIT_RIGS is a KeyError: an invalid run
        main = compare.raster_reference(data["snapshot"], data["paths"][0], folder / "reference")
        m, e = compare.ras_metric(candidate, main["image"], main["roi"], main["mask"], thresholds)
        counts = _counts(main["report"])
        precondition = _precondition(rig, counts)
        misses = compare.backdrop_misses(main["roi"], checker)
        routed, routing_ok = _routing(data, expected)
        result = {"pass": False, **m, "dropped_pixels": main["report"]["dropped_pixels"],
                  "unrefracted_pixels": main["report"].get("unrefracted_pixels", 0), "backdrop_misses": misses,
                  "raster_transport_instances": routed, "routing": "ok" if routing_ok else "mismatch", **counts}
        passed = ((not m["void"]) and precondition is None and misses == 0 and routing_ok and m["mean"] <= g["mean"] and m["p99"] <= g["p99"])
        reasons = []
        if m["void"]:
            reasons.append(f"the ROI keeps {m['kept_fraction']:.4f} of the mask (void)")
        if precondition is not None:
            result["void_precondition"] = precondition
            reasons.append(_precondition_reason(precondition))
        if misses:
            reasons.append(f"{misses} ROI pixels see no backdrop")
        if not routing_ok:
            reasons.append(f"raster_transport_instances {routed}, expected {expected}")
        if m["mean"] > g["mean"] or m["p99"] > g["p99"]:
            reasons.append(f"RAS-1: mean {m['mean']:.6f} (gate {g['mean']}), p99 {m['p99']:.6f} (gate {g['p99']})")
        if any(field in spec["scene"].split("/")[1:] for field in (EMITTER_FIELD, EMITTER_SOFT_FIELD)):
            # particles.drawn_last: src/diagnostics/bench_report.cpp:248, set from the particle draw's counter (src/app/engine_f16_particles.cpp:123);
            # the `particles` object is emitted only while the particle module is present (bench_report.cpp:240).
            drawn = int(((data["report"].get("particles") or {}).get("drawn_last")) or 0)
            evidence = {"particles_drawn_last": drawn, "ok": drawn >= 1}
            result["evidence"] = evidence
            passed = passed and evidence["ok"]
            if not evidence["ok"]:
                reasons.append(f"particle draw evidence: drawn_last {drawn} (the particle draw must run after the volume's surface draw: brief 27b R16)")
        controls = {}
        for control in spec["controls"]:
            r = compare.raster_reference(data["snapshot"], data["paths"][0], folder / f"control-{control}", control)
            cm, _ = compare.ras_metric(candidate, r["image"], main["roi"], main["mask"], thresholds)
            controls[control] = {"fails_gate": bool(cm["mean"] > g["mean"] or cm["p99"] > g["p99"]), "mean": cm["mean"], "p99": cm["p99"]}
        result["pass"] = bool(passed)
        result["controls"] = controls
        if not passed:
            result["reason"] = "; ".join(reasons) if reasons else "RAS-1 not met"
        _line(name, m, main["report"]["dropped_pixels"], misses,
              f" foreground {counts['foreground_pixels']} offscreen {counts['offscreen_pixels']} fade {counts['fade_band_pixels']} "
              f"silhouette {counts['foreground_silhouette_pixels']}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras1-exit: invalid run: {type(error).__name__}: {error}") from error


def ras5_fallback(context, name, spec, folder):
    """RAS-5: `e` over the ROI pixels whose exit point is off screen (class 4 of the reference's classes.pfm) against `gates.ras5` (p99); its
    control `edge-clamp` is the tool's image with the sample clamped instead of the declared fallback, over the same pixels."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        not_applicable = _not_applicable(context)
        if not_applicable:
            return _finish(folder, not_applicable)
        problem, data = _inputs(ref, name, spec, folder, spec.get("needs", []))
        if problem:
            return _finish(folder, problem)
        thresholds, g, candidate, rig = data["thresholds"], data["gate"], data["candidate"], data["rig"]
        _, expected = EXIT_RIGS[rig]
        floor_fraction = thresholds["common"]["floor_fraction"]
        main = compare.raster_reference(data["snapshot"], data["paths"][0], folder / "reference")
        counts = _counts(main["report"])
        precondition = _precondition(rig, counts)
        classes = ref.read_pfm(folder / "reference" / "classes.pfm")[..., 0]
        sel = main["roi"] & (classes == 4)
        e, _ = ref.relative_error(candidate, main["image"], sel, floor_fraction)
        s = compare.stats(e)
        routed, routing_ok = _routing(data, expected)
        pixels = int(sel.sum())
        passed = precondition is None and routing_ok and pixels > 0 and s["p99"] <= g["p99"]
        reasons = []
        result = {"pass": False, "offscreen_roi_pixels": pixels, "mean": s["mean"], "p99": s["p99"], "max": s["max"],
                  "routing": "ok" if routing_ok else "mismatch", "raster_transport_instances": routed,
                  **{key: counts[key] for key in COUNT_KEYS[:4]}}
        if precondition is not None:
            result["void_precondition"] = precondition
            reasons.append(_precondition_reason(precondition))
        if not routing_ok:
            reasons.append(f"raster_transport_instances {routed}, expected {expected}")
        if pixels == 0:
            reasons.append("no ROI pixel has an off-screen exit point (class 4)")
        if s["p99"] > g["p99"]:
            reasons.append(f"RAS-5: p99 {s['p99']:.6f} (gate {g['p99']}) over {pixels} off-screen ROI pixels")
        controls = {}
        for control in spec["controls"]:
            r = compare.raster_reference(data["snapshot"], data["paths"][0], folder / f"control-{control}", control)
            ce, _ = ref.relative_error(candidate, r["image"], sel, floor_fraction)
            cs = compare.stats(ce)
            controls[control] = {"fails_gate": bool(cs["p99"] > g["p99"]), "mean": cs["mean"], "p99": cs["p99"]}
        result["pass"] = bool(passed)
        result["controls"] = controls
        if not passed:
            result["reason"] = "; ".join(reasons) if reasons else "RAS-5 not met"
        print(f"{name}: offscreen roi {pixels} mean {s['mean']:.6f} p99 {s['p99']:.6f} max {s['max']:.6f} routed {routed}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras5-fallback: invalid run: {type(error).__name__}: {error}") from error


def _render_depth(raster, snapshot, opaque, depth, out):
    """tools/f16_raster_reference.py render (in process) with `--depth`: the report.json of `out` (a non-zero exit is an error)."""
    out = pathlib.Path(out)
    code = raster.main(["render", str(snapshot), "--specular-ms", "on", "--out", str(out), "--opaque", str(opaque), "--depth", str(depth)])
    if code != 0:
        raise RuntimeError(f"f16_raster_reference render exit {code}")
    return json.loads((out / "report.json").read_text())


def _view_depth(np, raster, snapshot):
    """(zmap, near): the reference tool's view depth of the nearest opaque hit per pixel (`analyse`, `an.zmap`, flat height x width) over the
    snapshot, and the snapshot camera's near plane (scene.json camera.near: 0.05, src/app/engine.cpp:432)."""
    root = pathlib.Path(snapshot).resolve()
    data = json.loads((root / "scene.json").read_text())
    scene = raster.scene_from_snapshot(root, data)
    an = raster.analyse(scene, raster.MitsubaCaster(root, data))
    return np.asarray(an.zmap, dtype=np.float64).reshape(-1), float(scene.camera.near)


def _roi_relative(np, roi, zmap, depth, near):
    """max |zmap - near / depth| / (near / depth) over the ROI pixels where both are finite (the engine's depth is raw reverse-Z, 0 = nothing
    drawn); None when no ROI pixel qualifies."""
    depth = np.asarray(depth, dtype=np.float64).reshape(-1)
    with np.errstate(all="ignore"):
        view = np.where(depth > 0, near / depth, np.inf)
        pick = np.asarray(roi, dtype=bool).reshape(-1) & np.isfinite(zmap) & np.isfinite(view)
        if not pick.any():
            return None
        return float(np.max(np.abs(zmap[pick] - view[pick]) / view[pick]))


def ras_depth(context, name, spec, folder):
    """The depth cross-check of the opaque depth copy: the engine's `opaque-depth` capture (own, raw reverse-Z) against the reference's ray-cast
    view depth over every ROI pixel (relative DEPTH_RELATIVE, the ticket's acceptance); the tool's full-image maximum is published, not judged.
    The control scales the engine depth by DEPTH_CONTROL_SCALE (relative error 1e-4 on every pixel)."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        problem, data = _inputs(ref, name, spec, folder, spec.get("needs", []))
        if problem:
            return _finish(folder, problem)
        import f16_raster_reference as raster
        snapshot, opaque = data["snapshot"], data["paths"][0]
        own = folder / "engine.pfm"
        report = _render_depth(raster, snapshot, opaque, own, folder / "reference")
        roi = ref.read_pfm(folder / "reference" / "roi.pfm")[..., 0] > 0.5
        zmap, near = _view_depth(np, raster, snapshot)
        rel_roi = _roi_relative(np, roi, zmap, data["candidate"][..., 0], near)
        if rel_roi is None:
            raise ValueError("no ROI pixel with a finite reference depth and a finite engine depth")
        result = {"pass": bool(rel_roi <= DEPTH_RELATIVE), "rel_roi": rel_roi, "rel_full": report.get("depth_cross_check_max_relative"),
                  "roi_pixels": int(roi.sum())}
        controls = {}
        if "depth-scaled" in spec["controls"]:
            control_dir = folder / "control-depth-scaled"
            control_dir.mkdir(parents=True, exist_ok=True)
            scaled = control_dir / "depth.pfm"
            ref.write_pfm(scaled, np.asarray(data["candidate"], dtype=np.float32) * np.float32(DEPTH_CONTROL_SCALE))
            _render_depth(raster, snapshot, opaque, scaled, control_dir / "reference")
            rel_control = _roi_relative(np, roi, zmap, ref.read_pfm(scaled)[..., 0], near)
            if rel_control is None:
                raise ValueError("no ROI pixel with a finite reference depth and a finite scaled engine depth")
            result["rel_roi_control"] = rel_control
            controls["depth-scaled"] = {"fails_gate": bool(rel_control > DEPTH_RELATIVE), "rel_roi": rel_control}
        result["controls"] = controls
        if not result["pass"]:
            result["reason"] = f"rel_roi {rel_roi:.3e} is above {DEPTH_RELATIVE:g} over {result['roi_pixels']} ROI pixels"
        print(f"{name}: rel_roi {rel_roi:.3e} rel_full {result['rel_full']} roi {result['roi_pixels']}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras-depth: invalid run: {type(error).__name__}: {error}") from error


def ras_atmosphere_report(context, name, spec, folder):
    """Report-only (glass review m2): the off-screen rig under `--atmosphere on` (own capture A) beside the plain capture (need 0): A is
    finite and non-negative; per exit class 2 / 3 / 4 inside the ROI the mean luminance of A and of the plain capture, from need 0's
    `reference/classes.pfm` and `reference/roi.pfm` (written by `ras-offscreen@model`; absent: `classes` is "not available" and only the
    finiteness checks run).  The fallback is the atmosphere's isotropic environment, the pyramid holds the directional sky: the seam is
    published, never gated."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        needs = spec.get("needs", [])
        problem, data = _inputs(ref, name, spec, folder, needs)
        if problem:
            return _finish(folder, problem)
        own, plain = data["candidate"], data["images"][0]
        if own.shape != plain.shape:
            raise ValueError(f"the captures differ in size: {own.shape} against {plain.shape}")
        nonfinite_pixel = (~np.isfinite(own)).any(axis=-1)
        negative_pixels = int((np.isfinite(own) & (own < 0)).any(axis=-1).sum())
        nonfinite_pixels = int(nonfinite_pixel.sum())
        need_folder = sibling(folder, name, needs[0])
        classes_path, roi_path = need_folder / "reference" / "classes.pfm", need_folder / "reference" / "roi.pfm"
        table = "not available"
        if classes_path.is_file() and roi_path.is_file():
            classes = ref.read_pfm(classes_path)[..., 0]
            roi = ref.read_pfm(roi_path)[..., 0] > 0.5
            usable = ~nonfinite_pixel & ~(~np.isfinite(plain)).any(axis=-1)
            own_luminance, plain_luminance = ref.luminance(np.where(np.isfinite(own), own, 0.0)), ref.luminance(np.where(np.isfinite(plain), plain, 0.0))
            table = {}
            for k in (2, 3, 4):
                sel = roi & (classes == k)
                pick = sel & usable
                table[str(k)] = {"pixels": int(sel.sum()),
                                 "atmosphere_mean_luminance": float(own_luminance[pick].mean()) if pick.any() else None,
                                 "plain_mean_luminance": float(plain_luminance[pick].mean()) if pick.any() else None}
        finite, non_negative = nonfinite_pixels == 0, negative_pixels == 0
        result = {"pass": bool(finite and non_negative), "report_only": True, "finite": bool(finite), "non_negative": bool(non_negative),
                  "nonfinite_pixels": nonfinite_pixels, "negative_pixels": negative_pixels, "classes": table, "controls": {}}
        if not result["pass"]:
            result["reason"] = (f"the capture holds {nonfinite_pixels} non-finite and {negative_pixels} negative pixel(s): finite and "
                                f"non-negative values are required")
        print(f"{name}: finite {finite} non_negative {non_negative} classes {'not available' if table == 'not available' else sorted(table)}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras-atmosphere-report: invalid run: {type(error).__name__}: {error}") from error


KINDS = {"ras1-exit": ras1_exit, "ras5-fallback": ras5_fallback, "ras-depth": ras_depth, "ras-atmosphere-report": ras_atmosphere_report}
