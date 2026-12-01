"""F16 ticket 26 (brief 26a1): the runner side of raster transport of thin-walled glass -- the matrix variants of RAS-1, the identity
proofs, `ras-thin-overlap`, `route-glass@model` and the M1 judge -- and the activation of 25b's keys 22-25.

This module activates the four keys 25b listed for ticket 26 (`ras-thin-rough@model`, `ras-blended-pane@model`,
`ras-thin-smooth@physics-mitsuba`, `ras-thin-smooth@physics-rt`), retires `pending:RAS-1:26` and `pending:RAS-2:26` (RAS-2 becomes active;
RAS-1 stays pending on tickets 27, 27b and 28) and lands its own eleven judged keys (ACTIVATES).

Kinds (evaluated over the captures of the key's folder and of its needs, which sit next to it):
  ras1-variant  RAS-1 on a matrix variant: the variant is the last `@` part of the key name (no registry field, R5).  `overflow` is evaluated
                in a `--variant overflow` run (the forcing is the runner's switch, not an extra: its capture expects exit 1), `apple9` and `rt`
                check that the flag took effect in the own and the need's report; the model is 25b's `ras1_model` (loaded by path) against the
                reference fed with the `opaque` capture of the same run (need 0), or, under OVERFLOW_MODEL = "scalar", the scalar row.  Every
                variant also records the opaque-image identity outside the glass (published; for `rt` a difference voids the comparison).
  ras-identity  `async`, `transients`: byte identity with the plain capture (need 0) and the probe's PASS line; `mirrored`: byte identity
                with the rig first, else the pre-declared RAS-1 fallback against the mirrored run's own opaque capture (R20).
  ras-overlap   `ras-thin-overlap`: no negative and no non-finite pixel, five routed instances, the declared two-row model published.
  m1-roi        the M1 comparison of `route-mixed@m1` and `route-glass@m1` (forced overflow): 0 ULP over the image rows of
                `f16_route_check.MIXED_COMPARED_ROWS`, else the OVF-1 lit rule over the transmissive-surface pixels of those rows.
The helpers are `tools/f16_raster_layers.py`.  Module level is stdlib only (plan mode runs without numpy); numpy and the tools are imported
inside the evaluators (an ImportError is a RuntimeError naming the command), and any other failure after the argument checks is an invalid
run (RuntimeError, verdict 3).  No number appears in KEYS; the thresholds come from tools/f16_thresholds.json through f16_reference.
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
# The ticket's `ras-thin-smooth@rt` arguments (accepted: --lighting restir, --shadows rt and --reflections rt need --rt on,
# src/core/launch_options.cpp:1379, :1386-1387).
RT_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]
OVERFLOW_MODEL = "pyramid"  # brief 26 review F4 (ii): "scalar" in the same commit that applies the indexed pyramidLevels = 0 fallback (brief 26a1 R8)
# The image rows of 24b1's route-mixed comparison (tools/f16_route_check.py:67): a superset of the opaque-alpha glass objects, below the blended pane.
M1_ROWS = (240, 720)
NOT_SERVED = "overflow skip not served"  # src/renderer/overflow_skip.cpp:46: `<pass>: overflow skip not served (...`
# ASYNC-COMPUTE frames=... PASS|FAIL (src/platform/metal/async_compute_probe.cpp:170), GRAPH-TRANSIENTS frames=... PASS|FAIL
# (src/platform/metal/graph_debug_passes.cpp:192).
PROBES = {"async": "ASYNC-COMPUTE ", "transients": "GRAPH-TRANSIENTS "}
INSTANCE_FLAG_MIRRORED = 8  # src/renderer/gpu_types.h:50 (1u << 3)
RAS1_VARIANTS = ("overflow", "apple9", "rt")
IDENTITY_VARIANTS = ("async", "transients", "mirrored")

# f16-keys begin
KEYS = {
    "ras-thin-rough@opaque-apple9": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--force-family", "apple9", "--capture-linear-signal", "opaque"]},
    "ras-thin-smooth@opaque-rt": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt", "--capture-linear-signal", "opaque"]},
    "ras-blended-pane@opaque-rt": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-blended-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--rt", "on", "--capture-linear-signal", "opaque"]},
    "ras-thin-overlap@opaque": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-overlap", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-thin-overlap/back=1@opaque": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-overlap/back=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "route-glass@opaque": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "route-glass", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "route-mixed@m1": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "route-mixed", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "route-glass@m1": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "route-glass", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-rough@overflow": {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": ["lod-zero"], "scene": "ras-thin-rough", "gated": True, "needs": ["ras-thin-rough@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-blended-pane@overflow": {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": ["lod-zero", "coverage-ignored"], "scene": "ras-blended-pane", "gated": True, "needs": ["ras-blended-pane@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-rough@apple9": {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": ["lod-zero"], "scene": "ras-thin-rough", "gated": True, "needs": ["ras-thin-rough@opaque-apple9"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--force-family", "apple9"]},
    "ras-thin-smooth@rt": {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": ["tint-removed"], "scene": "ras-thin-smooth", "gated": True, "needs": ["ras-thin-smooth@opaque-rt"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]},
    "ras-blended-pane@rt": {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": ["lod-zero", "coverage-ignored"], "scene": "ras-blended-pane", "gated": True, "needs": ["ras-blended-pane@opaque-rt"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--rt", "on"]},
    "ras-thin-rough@async": {"gate": None, "kind": "ras-identity", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": True, "needs": ["ras-thin-rough@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-async-compute"]},
    "ras-thin-rough@transients": {"gate": None, "kind": "ras-identity", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": True, "needs": ["ras-thin-rough@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-graph-transients"]},
    "ras-thin-smooth@mirrored": {"gate": None, "kind": "ras-identity", "owner": "26", "threshold": "ras1", "controls": [], "scene": "ras-thin-smooth/mirror=1", "gated": True, "needs": ["ras-thin-smooth@model", "ras-thin-smooth/mirror=1@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-overlap": {"gate": None, "kind": "ras-overlap", "owner": "26", "threshold": "ras1", "controls": [], "scene": "ras-thin-overlap", "gated": True, "needs": ["ras-thin-overlap@opaque", "ras-thin-smooth@opaque", "ras-thin-overlap/back=1@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "route-glass@model": {"gate": "RAS-1", "kind": "ras1-model", "owner": "26", "threshold": "ras1", "controls": [], "scene": "route-glass", "gated": False, "needs": ["route-glass@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "route-mixed@m1-roi": {"gate": None, "kind": "m1-roi", "owner": "26", "threshold": "ovf1", "controls": [], "scene": "route-mixed", "gated": True, "own_capture": False, "needs": ["route-mixed@m1", "route-glass@m1"]},
    "ras-thin-smooth/mirror=1@opaque": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-smooth/mirror=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
}
# f16-keys end

# 25b's keys 22-25, the two placeholders this ticket retires, then the eleven judged keys of this module (keys 9-19 of the brief's item 3;
# the nine support captures need no activation).
ACTIVATES = ["ras-thin-rough@model", "ras-blended-pane@model", "ras-thin-smooth@physics-mitsuba", "ras-thin-smooth@physics-rt",
             "pending:RAS-1:26", "pending:RAS-2:26",
             "ras-thin-rough@overflow", "ras-blended-pane@overflow", "ras-thin-rough@apple9", "ras-thin-smooth@rt", "ras-blended-pane@rt",
             "ras-thin-rough@async", "ras-thin-rough@transients", "ras-thin-smooth@mirrored", "ras-thin-overlap", "route-glass@model",
             "route-mixed@m1-roi"]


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
        import f16_raster_layers as layers
    except ImportError as error:
        raise RuntimeError(f"the raster kinds need numpy, tools/f16_reference.py, tools/f16_raster_compare.py and tools/f16_raster_layers.py "
                           f"({error}); run the runner as: {UV_COMMAND}") from error
    return np, ref, compare, layers


def _keys_25b():
    """25b's module (its `ras1_model` is reused, nothing duplicated), loaded by path as the registry loads every module."""
    spec = importlib.util.spec_from_file_location("f16_keys_25b_for_26", pathlib.Path(__file__).with_name("25b.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _missing(folder, name, wants):
    """The failing result for the first of `wants` ((key name, path relative to that key's folder); the key `name` is the own folder) that
    does not exist, else None: "missing <path>: select <key>"."""
    folder = pathlib.Path(folder)
    for key, relative in wants:
        path = (folder if key == name else sibling(folder, name, key)) / relative
        if not path.exists():
            return {"pass": False, "reason": f"missing {path}: select {key}", "controls": {}}
    return None


def _field(report, *path):
    """The value at `path` of a nested report dict, None when any step is absent."""
    value = report
    for part in path:
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _flags(path):
    """The GPU instance words of a snapshot's scene.json (`instances[].flags`, src/renderer/offline_reference.cpp:250-254)."""
    return [int(instance["flags"]) for instance in json.loads(pathlib.Path(path).read_text())["instances"]]


def _scalar_model(compare, layers, ref, mod25, name, spec, folder, opaque_path, opaque, candidate, thresholds, report):
    """F4 (ii) (R8): RAS-1 of the forced-overflow capture against the scalar row `lum(X) H + a R` instead of the pyramid model; the control
    is the pyramid reference itself (the KEYS controls are not run in this mode)."""
    g = thresholds["gates"][spec["threshold"]]
    height, width = candidate.shape[:2]
    rig = spec["scene"].split("/")[0]
    snapshot = folder / "snapshot"
    main = compare.raster_reference(snapshot, opaque_path, folder / "reference")
    terms = layers.layer_terms(snapshot, folder / "scalar", width, height)
    model = layers.scalar_expectation(terms, opaque)
    m, e = compare.ras_metric(candidate, model, main["roi"], main["mask"], thresholds)
    cm, _ = compare.ras_metric(candidate, main["image"], main["roi"], main["mask"], thresholds)
    controls = {"pyramid-model": {"fails_gate": bool(cm["mean"] > g["mean"] or cm["p99"] > g["p99"]), "mean": cm["mean"], "p99": cm["p99"]}}
    routed = _field(report, "transparency", "raster_transport_instances")
    result = {"pass": False, **m, "model": "scalar", "dropped_pixels": main["report"]["dropped_pixels"],
              "unrefracted_pixels": main["report"].get("unrefracted_pixels", 0), "raster_transport_instances": routed}
    reasons = []
    passed = (not m["void"]) and m["mean"] <= g["mean"] and m["p99"] <= g["p99"]
    if m["void"]:
        reasons.append(f"the ROI keeps {m['kept_fraction']:.4f} of the mask (void)")
    if rig in compare.PANES:
        misses = compare.backdrop_misses(main["roi"], "wide" if rig == "ras-budget-pane" else "narrow")
        expected = len(compare.PANES[rig])
        routing_ok = routed == expected
        result.update({"backdrop_misses": misses, "routing": "ok" if routing_ok else "mismatch",
                       "per_pane": compare.per_pane(e, main["roi"], compare.pane_map(rig, width, height))})
        if misses:
            reasons.append(f"{misses} ROI pixels see no backdrop")
        if not routing_ok:
            reasons.append(f"raster_transport_instances {routed}, expected {expected}")
        passed = passed and misses == 0 and routing_ok
    else:
        misses = "n/a"
        result.update({"backdrop_misses": "not checked", "routing": "not checked"})
    if m["mean"] > g["mean"] or m["p99"] > g["p99"]:
        reasons.append(f"RAS-1 (scalar row): mean {m['mean']:.6f} (gate {g['mean']}), p99 {m['p99']:.6f} (gate {g['p99']})")
    result["pass"] = bool(passed)
    result["controls"] = controls
    if not passed:
        result["reason"] = "; ".join(reasons) if reasons else "RAS-1 (scalar row) not met"
    mod25._line(name, m, main["report"]["dropped_pixels"], misses)
    return result


def ras1_variant(context, name, spec, folder):
    """RAS-1 on a matrix variant (the variant is the last `@` part of the key name, R5): `overflow` needs a `--variant overflow` run, `apple9`
    and `rt` check that the flag took effect (own and need-0 reports), then 25b's `ras1_model` (or the scalar row under OVERFLOW_MODEL) judges
    the capture against the reference fed with need 0's opaque capture, and the opaque image outside the glass is compared (R7)."""
    variant = name.rsplit("@", 1)[-1]
    if variant not in RAS1_VARIANTS:
        raise ValueError(f"ras1-variant: {name!r} does not end in one of the variants {RAS1_VARIANTS}")
    np, ref, compare, layers = _tools()
    folder = pathlib.Path(folder)
    try:
        if variant == "overflow" and (context or {}).get("variant") != "overflow":
            return _finish(folder, {"pass": False, "controls": {},
                                    "reason": "a ...@overflow key is evaluated in a --variant overflow run (tools/f16_check.py --variant overflow)"})
        needs = spec.get("needs", [])
        problem = _missing(folder, name, [(name, "engine.pfm"), (name, "report.json"), (name, "snapshot"),
                                          (needs[0], "engine.pfm"), (needs[0], "report.json")])
        if problem:
            return _finish(folder, problem)
        need_folder = sibling(folder, name, needs[0])
        report = json.loads((folder / "report.json").read_text())
        need_report = json.loads((need_folder / "report.json").read_text())
        evidence = {}
        if variant in ("apple9", "rt"):
            # hardware.effective_capabilities (src/diagnostics/bench_report.cpp:354; tools/f16_check.py:471 reads it as lower case),
            # rt.enabled (bench_report.cpp:78).
            field = ("hardware", "effective_capabilities") if variant == "apple9" else ("rt", "enabled")
            values = [_field(report, *field), _field(need_report, *field)]
            took_effect = all("apple9" in str(v).lower() for v in values) if variant == "apple9" else all(v is True for v in values)
            evidence = {"field": ".".join(field), "own": values[0], "need": values[1]}
            if not took_effect:
                result = {"pass": False, "variant": variant, "evidence": evidence, "controls": {},
                          "reason": f"the {variant} flag did not take effect: {'.'.join(field)} is {values[0]!r} in {name} and {values[1]!r} in {needs[0]}"}
                return _finish(folder, result)
        thresholds = ref.load_thresholds()
        candidate = ref.read_pfm(folder / "engine.pfm")
        opaque_path = need_folder / "engine.pfm"
        opaque = ref.read_pfm(opaque_path)
        height, width = candidate.shape[:2]
        mod25 = _keys_25b()
        if variant == "overflow" and OVERFLOW_MODEL == "scalar":
            result = _scalar_model(compare, layers, ref, mod25, name, spec, folder, opaque_path, opaque, candidate, thresholds, report)
        else:
            result = mod25.ras1_model(context, name, spec, folder)
        rig = spec["scene"].split("/")[0]
        if rig in compare.PANES:
            outside = layers.outside_glass(compare.pane_map(rig, width, height) >= 0)
            different = layers.differing_pixels(candidate, opaque, outside)
            result["opaque_outside_glass"] = {"differing_pixels": different, "pixels": int(outside.sum())}
            if variant == "rt" and different:
                void = ("the hdr and opaque processes rendered different opaque images outside the glass (RT not reproducible between two "
                        "processes): the RAS-1 comparison is void")
                result["pass"] = False
                result["reason"] = "; ".join(part for part in (result.get("reason"), void) if part)
        else:
            result["opaque_outside_glass"] = "not checked"  # no analytic glass mask for this rig (pane_map raises KeyError): no void rule
        result["variant"] = variant
        result["evidence"] = evidence
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras1-variant: invalid run: {type(error).__name__}: {error}") from error


def ras_identity(context, name, spec, folder):
    """0 ULP identities: `async` / `transients` against the plain capture (need 0) with the probe's PASS line; `mirrored` against the rig
    first, else the pre-declared RAS-1 fallback of the own capture against the reference fed with the mirrored run's own opaque capture (R20)."""
    variant = name.rsplit("@", 1)[-1]
    if variant not in IDENTITY_VARIANTS:
        raise ValueError(f"ras-identity: {name!r} does not end in one of the variants {IDENTITY_VARIANTS}")
    np, ref, compare, layers = _tools()
    folder = pathlib.Path(folder)
    try:
        needs = spec.get("needs", [])
        wants = [(name, "engine.pfm"), (needs[0], "engine.pfm")]
        if variant == "mirrored":
            wants += [(name, "snapshot/scene.json"), (needs[0], "snapshot/scene.json"), (needs[1], "engine.pfm")]
        else:
            wants += [(name, "engine.log")]
        problem = _missing(folder, name, wants)
        if problem:
            return _finish(folder, problem)
        need_folder = sibling(folder, name, needs[0])
        a, b = folder / "engine.pfm", need_folder / "engine.pfm"
        equal = a.read_bytes() == b.read_bytes()
        differing = layers.differing_pixels(ref.read_pfm(a), ref.read_pfm(b))
        reasons = []
        if variant == "mirrored":
            own = sum(1 for flags in _flags(folder / "snapshot" / "scene.json") if flags & INSTANCE_FLAG_MIRRORED)
            plain = sum(1 for flags in _flags(need_folder / "snapshot" / "scene.json") if flags & INSTANCE_FLAG_MIRRORED)
            evidence = {"mirrored_instances": own, "plain_capture_mirrored_instances": plain, "ok": own == 1 and plain == 0}
            if not evidence["ok"]:
                reasons.append(f"mirrored instances: {own} in {name} (expected 1) and {plain} in {needs[0]} (expected 0)")
        else:
            lines = [line.strip() for line in (folder / "engine.log").read_text(errors="replace").splitlines() if line.startswith(PROBES[variant])]
            evidence = {"probe": PROBES[variant].strip(), "lines": lines, "ok": len(lines) == 1 and lines[0].endswith(" PASS")}
            if not evidence["ok"]:
                reasons.append(f"expected exactly one {PROBES[variant].strip()} line ending in PASS, found {len(lines)}: {lines}")
        result = {"pass": False, "rule": "0-byte", "equal": bool(equal), "differing_pixels": differing, "variant": variant,
                  "evidence": evidence, "controls": {}}
        passed = bool(equal and evidence["ok"])
        if not equal and variant != "mirrored":
            reasons.append(f"{name} differs from {needs[0]} in {differing} pixels")
        if variant == "mirrored" and not equal:
            fallback = _keys_25b().ras1_model(context, name, dict(spec, needs=[needs[1]], controls=[]), folder)
            result["fallback"] = {key: value for key, value in fallback.items() if key != "controls"}
            result["rule"] = "ras1-fallback"
            passed = bool(evidence["ok"] and fallback["pass"])
            if not fallback["pass"]:
                reasons.append(f"{differing} pixels differ from {needs[0]} and the RAS-1 fallback fails: {fallback.get('reason', 'RAS-1 not met')}")
        result["pass"] = passed
        if not passed:
            result["reason"] = "; ".join(reasons) if reasons else "identity not met"
        print(f"{name}: rule {result['rule']} equal {equal} differing {differing}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras-identity: invalid run: {type(error).__name__}: {error}") from error


def ras_overlap(context, name, spec, folder):
    """`ras-thin-overlap`: no negative and no non-finite pixel in the capture (the composite clamp), five routed instances, and the declared
    two-row model (decision 07 item 6, R10) published on the overlap pixels; the model must be negative somewhere before the clamp, else the
    check cannot fail."""
    np, ref, compare, layers = _tools()
    folder = pathlib.Path(folder)
    try:
        needs = spec.get("needs", [])
        problem = _missing(folder, name, [(name, "engine.pfm"), (name, "report.json"), (name, "snapshot"), (needs[0], "engine.pfm"),
                                          (needs[1], "snapshot"), (needs[2], "snapshot")])
        if problem:
            return _finish(folder, problem)
        thresholds = ref.load_thresholds()
        g = thresholds["gates"][spec["threshold"]]
        candidate = ref.read_pfm(folder / "engine.pfm")
        opaque_path = sibling(folder, name, needs[0]) / "engine.pfm"
        opaque = ref.read_pfm(opaque_path)
        height, width = candidate.shape[:2]
        report = json.loads((folder / "report.json").read_text())
        routed = report["transparency"]["raster_transport_instances"]  # src/diagnostics/bench_report.cpp:236
        expected = len(compare.PANES[layers.OVERLAP_FRONT]) + 1
        maps = layers.overlap_maps(width, height)
        negative = layers.negative_pixels(candidate)
        nonfinite = layers.nonfinite_pixels(candidate)
        main = compare.raster_reference(folder / "snapshot", opaque_path, folder / "reference")
        single, _ = compare.ras_metric(candidate, main["image"], main["roi"], main["mask"], thresholds)
        front = layers.layer_terms(sibling(folder, name, needs[1]) / "snapshot", folder / "front", width, height)
        back = layers.layer_terms(sibling(folder, name, needs[2]) / "snapshot", folder / "back", width, height)
        roi = maps["roi"]
        if (roi & ~front["mask"]).any() or (roi & ~back["mask"]).any():
            raise ValueError("an overlap ROI pixel lies outside the glass mask of the front or the back layer")
        clamped, unclamped = layers.two_row_model(front, back, opaque)
        model = np.asarray(opaque, dtype=np.float64).copy()
        model[roi] = clamped[roi]
        e, floor = ref.relative_error(candidate, model, roi, thresholds["common"]["floor_fraction"])
        statistics = compare.stats(e)
        model_negative = layers.negative_pixels(unclamped, roi)
        overlap = {"pixels": int(maps["mask"].sum()), "roi_pixels": int(roi.sum()), "floor": float(floor), **statistics,
                   "within_ras1": bool(statistics["mean"] <= g["mean"] and statistics["p99"] <= g["p99"]),
                   "model_negative_pixels": model_negative}
        routing_ok = routed == expected
        passed = negative == 0 and nonfinite == 0 and routing_ok and overlap["roi_pixels"] > 0 and model_negative > 0
        reasons = []
        if negative:
            reasons.append(f"{negative} pixels with a negative channel (the composite clamp did not hold)")
        if nonfinite:
            reasons.append(f"{nonfinite} pixels with a non-finite channel")
        if not routing_ok:
            reasons.append(f"raster_transport_instances {routed}, expected {expected}")
        if overlap["roi_pixels"] == 0:
            reasons.append("the overlap ROI is empty")
        if model_negative == 0:
            reasons.append("the overlap does not exercise the composite clamp (non-discriminating fixture)")
        result = {"pass": bool(passed), "negative_pixels": negative, "nonfinite_pixels": nonfinite, "raster_transport_instances": routed,
                  "overlap": overlap, "single": single, "dropped_pixels": main["report"]["dropped_pixels"], "controls": {}}
        if not passed:
            result["reason"] = "; ".join(reasons)
        print(f"{name}: negative {negative} nonfinite {nonfinite} overlap {overlap['pixels']} roi {overlap['roi_pixels']} "
              f"model-negative {model_negative} dropped {main['report']['dropped_pixels']}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras-overlap: invalid run: {type(error).__name__}: {error}") from error


def m1_roi(context, name, spec, folder):
    """M1: the forced-overflow captures of `route-mixed` (need 0) and `route-glass` (need 1) agree over the image rows M1_ROWS, 0 ULP, else
    the OVF-1 lit rule over the transmissive-surface pixels of those rows (the geometry-only mask of the reference tool on the glass run's
    snapshot, tools/f16_raster_reference.py:443-470)."""
    np, ref, compare, layers = _tools()
    folder = pathlib.Path(folder)
    try:
        if (context or {}).get("variant") != "overflow":
            return _finish(folder, {"pass": False, "controls": {},
                                    "reason": "the M1 judge is evaluated in a --variant overflow run (tools/f16_check.py --variant overflow)"})
        needs = spec.get("needs", [])
        problem = _missing(folder, name, [(needs[0], "engine.pfm"), (needs[0], "engine.log"), (needs[1], "engine.pfm"),
                                          (needs[1], "engine.log"), (needs[1], "snapshot")])
        if problem:
            return _finish(folder, problem)
        mixed_folder, glass_folder = sibling(folder, name, needs[0]), sibling(folder, name, needs[1])
        for key, directory in ((needs[0], mixed_folder), (needs[1], glass_folder)):
            if NOT_SERVED in (directory / "engine.log").read_text(errors="replace"):
                return _finish(folder, {"pass": False, "controls": {},
                                        "reason": f"the forced-overflow log of {key} reports 13a's skip as unserved ({NOT_SERVED}): the M1 comparison is void"})
        thresholds = ref.load_thresholds()
        mixed, glass = ref.read_pfm(mixed_folder / "engine.pfm"), ref.read_pfm(glass_folder / "engine.pfm")
        if mixed.shape != glass.shape:
            raise ValueError(f"the captures differ in size: {mixed.shape} against {glass.shape}")
        height, width = mixed.shape[:2]
        rows = np.zeros((height, width), dtype=bool)
        rows[M1_ROWS[0]:M1_ROWS[1]] = True
        differing = layers.differing_pixels(mixed, glass, rows)
        glass_mask = compare.raster_reference(glass_folder / "snapshot", glass_folder / "engine.pfm", folder / "glass-mask")["mask"]
        region = np.asarray(glass_mask, dtype=bool) & rows
        difference = np.abs(mixed.astype(np.float64) - glass.astype(np.float64))
        mean_abs = float(difference[region].mean()) if region.any() else 0.0
        row_mean_abs = float(difference[rows].mean()) if rows.any() else 0.0
        bound = thresholds["gates"]["ovf1"]["lit_mean_abs"]
        region_pixels = int(region.sum())
        rule = "0-ulp" if differing == 0 else "ovf1-lit"
        passed = differing == 0 or (region_pixels > 0 and mean_abs <= bound)
        result = {"pass": bool(passed), "rule": rule, "differing_pixels": differing, "region_pixels": region_pixels, "mean_abs": mean_abs,
                  "row_mean_abs": row_mean_abs, "bound": bound, "rows": list(M1_ROWS), "controls": {}}
        if not passed:
            if region_pixels == 0:
                result["reason"] = f"the M1 region holds no transmissive-surface pixel of {needs[1]}"
            else:
                result["reason"] = (f"{differing} pixels differ in the rows {list(M1_ROWS)} and the mean abs {mean_abs:.6f} over the "
                                    f"transmissive-surface pixels exceeds {bound}")
        print(f"{name}: rule {rule} differing {differing} region {region_pixels} mean_abs {mean_abs:.3e} row_mean_abs {row_mean_abs:.3e}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"m1-roi: invalid run: {type(error).__name__}: {error}") from error


KINDS = {"ras1-variant": ras1_variant, "ras-identity": ras_identity, "ras-overlap": ras_overlap, "m1-roi": m1_roi}
