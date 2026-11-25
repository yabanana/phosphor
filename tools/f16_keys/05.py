"""F16 ticket 05: the evaluation kinds of the blending-array reference (tools/f16_reference.py).

Kinds: `oit-blend` (OIT-1, OIT-2, OIT-4, OIT-5, dispatched on the key's gate) and `oit-count` (OIT-3), each `evaluator(context, name, spec,
folder) -> {"pass", "reason"?, metrics..., "controls": {name: {"fails_gate": bool}}, "declared"?}` with plain Python values only (the runner
writes the result with json.dumps).  This module owns no key: the OIT keys of tools/f16_keys/04.py stay pending until 09b, 10 and 11
activate them in their own modules.  Module level is stdlib only (plan mode runs without numpy); numpy and f16_reference are imported
inside the evaluators, and an ImportError is a RuntimeError naming the command to use (the runner exits 5, never a quiet "red").

Background capture.  The model composites over the engine's capture of the `/bg=1` twin: `oit-occluded/bg=1` for the keys of the
`oit-occluded` rig, `oit-backdrop` for every other.  Both are support captures of tools/f16_keys/04.py, so a run that evaluates an OIT-1,
OIT-4 or OIT-5 key must also select its background key (`--only oit-backdrop`, `--only oit-occluded/bg=1`); a missing background is a
failing result naming the key to select.  Sibling captures live in the same output folder with the same variant suffix (`sibling`).
"""
import json
import pathlib
import re
import sys

DEFAULT_ROWS = 4  # K of decision 12 (the engine's four rows)
ABSORBER_MAX_FRAGMENTS = 8  # decision 12 OIT-4: "1..8 fragments per pixel"
IMAGE_CONTROLS = ("submission-order", "not-premultiplied", "alpha-one", "farthest-wins", "absorber-skipped")
UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --evaluate ...")


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory, same variant / signal / family suffix as the key's own)."""
    folder = pathlib.Path(folder)
    return folder.parent / (sanitize(other_name) + folder.name[len(sanitize(own_name)):])


def background_key(spec):
    return "oit-occluded/bg=1" if spec["scene"].split("/")[0] == "oit-occluded" else "oit-backdrop"


def _tools():
    try:
        import numpy as np
        tools = str(pathlib.Path(__file__).resolve().parents[1])
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import f16_reference as ref
    except ImportError as error:
        raise RuntimeError(f"the OIT evaluation kinds need numpy and tools/f16_reference.py ({error}); run the runner as: {UV_COMMAND}") from error
    return np, ref


def _missing(path, key):
    return {"pass": False, "reason": f"missing {path}: select {key}"}


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _report_rows_problem(folder):
    path = pathlib.Path(folder) / "report.json"
    if not path.is_file():
        return None
    rows = (json.loads(path.read_text()).get("transparency") or {}).get("rows")
    return None if rows is None or rows == DEFAULT_ROWS else rows


def _blend_inputs(name, spec, folder):
    folder = pathlib.Path(folder)
    background = sibling(folder, name, background_key(spec))
    for path, key in ((folder / "snapshot" / "scene.json", name), (folder / "engine.pfm", name), (background / "engine.pfm", background_key(spec))):
        if not path.is_file():
            return None, _missing(path.parent if path.name == "scene.json" else path, key)
    return (folder, background), None


def _errors(np, ref, spec, result, engine, domain, controls):
    """The shared ROI machinery of OIT-1, OIT-4 and OIT-5: ROI = domain minus tie band, void under roi_min_fraction, error statistics."""
    common = ref.load_thresholds()["common"]
    tie = result.analysis.tie
    roi = domain & ~tie
    out = {"domain_pixels": int(domain.sum()), "roi_pixels": int(roi.sum()), "tie_pixels_in_domain": int((domain & tie).sum())}
    fraction = float(roi.sum() / domain.sum()) if domain.any() else 0.0
    out["roi_fraction"] = fraction
    out["void"] = fraction < float(common["roi_min_fraction"])
    e, floor = ref.relative_error(engine, result.image, roi, common["floor_fraction"])
    out.update(floor=floor, p99=float(np.percentile(e, 99)) if e.size else 0.0, max=float(e.max()) if e.size else 0.0)
    judged = {}
    gate = ref.load_thresholds()["gates"][spec["threshold"]]
    for control, image in controls.items():
        ec, _ = ref.relative_error(image, result.image, roi, common["floor_fraction"])
        control_max = float(ec.max()) if ec.size else 0.0
        judged[control] = {"fails_gate": control_max > float(gate["max"]), "max": control_max}
    return out, gate, roi, floor, judged


def _blend_case(name, spec, folder, domain_of, wanted_controls):
    np, ref = _tools()
    inputs, problem = _blend_inputs(name, spec, folder)
    if problem:
        return None, problem
    folder, background = inputs
    snapshot = ref.read_snapshot(folder / "snapshot")
    result = ref.blend(snapshot, ref.read_pfm(background / "engine.pfm"), rows=DEFAULT_ROWS,
                       controls=[c for c in spec["controls"] if c in wanted_controls])
    ref.write_blend(result, folder / "reference")
    engine = ref.read_pfm(folder / "engine.pfm")
    out, gate, roi, floor, judged = _errors(np, ref, spec, result, engine, domain_of(result.analysis.count), result.controls)
    out["controls"] = judged
    return (np, ref, folder, result, engine, gate, roi, floor, out), None


def oit_exact(context, name, spec, folder):
    """OIT-1: the engine against the exactly sorted composite on the pixels with 1..K fragments, tie band excluded."""
    case, problem = _blend_case(name, spec, folder, lambda count: (count >= 1) & (count <= DEFAULT_ROWS), IMAGE_CONTROLS)
    if problem:
        return _finish(folder, problem)
    out, gate = case[8], case[5]
    out["pass"] = (not out["void"]) and out["p99"] <= float(gate["p99"]) and out["max"] <= float(gate["max"])
    if out["void"]:
        out["reason"] = "void"
    return _finish(folder, out)


def oit_absorbers(context, name, spec, folder):
    """OIT-4: pure absorbers, 1..ABSORBER_MAX_FRAGMENTS fragments per pixel, maximum error against the exact composite."""
    case, problem = _blend_case(name, spec, folder, lambda count: (count >= 1) & (count <= ABSORBER_MAX_FRAGMENTS), IMAGE_CONTROLS)
    if problem:
        return _finish(folder, problem)
    out, gate, result = case[8], case[5], case[3]
    out["pixels_above_domain"] = int((result.analysis.count > ABSORBER_MAX_FRAGMENTS).sum())
    out["pass"] = (not out["void"]) and out["max"] <= float(gate["max"])
    if out["void"]:
        out["reason"] = "void"
    return _finish(folder, out)


def oit_overflow(context, name, spec, folder):
    """OIT-5: the overflow pixels (more than K fragments) of a coherent submission against the exact composite; `unsorted` is declared."""
    case, problem = _blend_case(name, spec, folder, lambda count: count > DEFAULT_ROWS, ())
    if problem:
        return _finish(folder, problem)
    np, ref, folder, result, engine, gate, roi, floor, out = case
    out["controls"] = {}
    rows = _report_rows_problem(folder)
    out["pass"] = (not out["void"]) and out["p99"] <= float(gate["p99"])
    if rows is not None:
        out.update({"pass": False, "reason": "rows", "report_rows": int(rows)})
    elif out["void"]:
        out["reason"] = "void"
    if spec["scene"] == "oit-quads/order=sorted":
        unsorted = sibling(folder, name, "oit-quads") / "engine.pfm"
        if unsorted.is_file():
            e, _ = ref.relative_error(ref.read_pfm(unsorted), result.image, roi, ref.load_thresholds()["common"]["floor_fraction"])
            out["declared"] = {"unsorted": {"p99": float(np.percentile(e, 99)) if e.size else 0.0, "max": float(e.max()) if e.size else 0.0,
                                            "roi_pixels": int(roi.sum())}}
    return _finish(folder, out)


def oit_orders(context, name, spec, folder):
    """OIT-2: the seven creation orders are 0 ULP of each other over the whole image; `/dup=1` must differ (control)."""
    np, ref = _tools()
    folder = pathlib.Path(folder)
    needs = list(spec["needs"])
    paths = {key: sibling(folder, name, key) for key in needs}
    for key in needs:
        if not (paths[key] / "engine.pfm").is_file():
            return _finish(folder, _missing(paths[key] / "engine.pfm", key))
    orders = [k for k in needs if not k.endswith("/dup=1")]
    duplicates = [k for k in needs if k.endswith("/dup=1")]
    snapshot_dir = paths[orders[0]] / "snapshot"
    if not (snapshot_dir / "scene.json").is_file():
        return _finish(folder, _missing(snapshot_dir, orders[0]))
    exact = ref.analyse(snapshot_dir).summary["exact_tie_pixels"]
    if exact != 0:
        return _finish(folder, {"pass": False, "reason": "precondition", "exact_tie_pixels": int(exact), "controls": {}})
    gate = ref.load_thresholds()["gates"][spec["threshold"]]
    first = ref.read_pfm(paths[orders[0]] / "engine.pfm")
    worst = {k: int(ref.ulp_distance(ref.read_pfm(paths[k] / "engine.pfm"), first).max()) for k in orders[1:]}
    out = {"pass": all(v <= int(gate["ulp"]) for v in worst.values()), "ulp": worst, "exact_tie_pixels": 0, "controls": {}}
    for key in duplicates:
        d = int(ref.ulp_distance(ref.read_pfm(paths[key] / "engine.pfm"), first).max())
        out["controls"]["dup"] = {"fails_gate": d > int(gate["ulp"]), "ulp": d}
    return _finish(folder, out)


def oit_count(context, name, spec, folder):
    """OIT-3: the engine's overflow pixel count equals the reference's (K lowered by one must differ)."""
    np, ref = _tools()
    folder = pathlib.Path(folder)
    if ref.load_thresholds()["gates"][spec["threshold"]] != {"count": "exact"}:
        raise ValueError(f"oit-count: threshold {spec['threshold']!r} is not {{'count': 'exact'}}")
    key = spec["needs"][0]
    capture = sibling(folder, name, key)
    for path in (capture / "snapshot" / "scene.json", capture / "report.json"):
        if not path.is_file():
            return _finish(folder, _missing(path.parent if path.name == "scene.json" else path, key))
    transparency = json.loads((capture / "report.json").read_text()).get("transparency") or {}
    if transparency.get("rows", DEFAULT_ROWS) != DEFAULT_ROWS:
        return _finish(folder, {"pass": False, "reason": "rows", "report_rows": transparency["rows"], "controls": {}})
    engine = transparency.get("overflow_pixels_last")
    if engine is None:
        return _finish(folder, {"pass": False, "reason": f"{capture / 'report.json'} has no transparency.overflow_pixels_last", "controls": {}})
    analysis = ref.analyse(capture / "snapshot", DEFAULT_ROWS)
    reference = int(analysis.summary["overflow_pixels"])
    lowered = int(((analysis.count > DEFAULT_ROWS - 1) & ~analysis.tie).sum())
    return _finish(folder, {"pass": int(engine) == reference, "engine_count": int(engine), "reference_count": reference,
                            "controls": {"rows-minus-one": {"fails_gate": lowered != int(engine), "overflow_pixels": lowered}}})


def evaluate_oit_blend(context, name, spec, folder):
    handlers = {"OIT-1": oit_exact, "OIT-2": oit_orders, "OIT-4": oit_absorbers, "OIT-5": oit_overflow}
    if spec["gate"] not in handlers:
        raise ValueError(f"oit-blend: no evaluation for gate {spec['gate']!r} (key {name!r})")
    return handlers[spec["gate"]](context, name, spec, folder)


def evaluate_oit_count(context, name, spec, folder):
    return oit_count(context, name, spec, folder)


# f16-keys begin
KEYS = {}
# f16-keys end

ACTIVATES = []

KINDS = {"oit-blend": evaluate_oit_blend, "oit-count": evaluate_oit_count}
