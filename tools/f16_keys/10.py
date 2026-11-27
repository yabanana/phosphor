"""F16 ticket 10 (runner side, brief 10b): lands the OIT-3, OIT-4 and OIT-5 keys of tools/f16_keys/04.py whose owner is
10 and adds the `--oit-debug overflow` captures and the counter checks of the ticket.

Activated keys of 04, evaluated by ticket 05's kinds (tools/f16_keys/05.py): `oit-quads@count` (OIT-3: the report counter
`transparency.overflow_pixels_last` against the reference count), `oit-absorbers` and its `/order=sorted`, `/order=front`
twins (OIT-4), `oit-quads/order=sorted` (OIT-5; the declared unsorted arm reads the `oit-quads` capture, a key of ticket 11).
Keys of this module:
  oit-quads@overflow-view     OIT-3, the second half of the gate: the `--oit-debug overflow` capture of `oit-quads`, whose
                              HDR is the mask (1, 0, 1) on marked pixels and (0, 0, 0) on every other pixel; its magenta
                              count equals the report's `overflow_pixels_last` and the reference's overflow count; control
                              `rows-minus-one`.
  oit-planes-6@overflow-view  ticket acceptance: every pixel magenta, `overflow_pixels_last` == the pixel count == the
  oit-planes-8@overflow-view  reference's `pixels_above_rows` (a tie changes the order of two rows, never the count).
  oit-planes@counters         ticket acceptance (review m1): on the captures of oit-planes-1..4, `overflow_pixels_last` == 0
                              and `covered_pixels_last` == the reference's covered count.
Kinds: `oit-overflow-view`, `oit-counters`.  Module level is stdlib only (plan mode runs without numpy); numpy and
tools/f16_reference.py are imported inside the evaluators, and an ImportError is a RuntimeError naming the command to use.
No number appears in KEYS (OIT-3's threshold object in tools/f16_thresholds.json is {"count": "exact"}).  The module is
named after the ticket, not the brief: the runner lets a module activate only keys whose owner is its file stem.
"""
import json
import pathlib
import re
import sys

ROWS = 4  # K of decision 12 (the engine's four rows), as tools/f16_keys/05.py
UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py "
              "--evaluate ...")

# f16-keys begin
KEYS = {
    "oit-quads@overflow-view": {"gate": "OIT-3", "kind": "oit-overflow-view", "owner": "10", "threshold": "oit3", "controls": ["rows-minus-one"], "scene": "oit-quads", "gated": True, "extra": ["--oit-debug", "overflow"]},
    "oit-planes-6@overflow-view": {"gate": None, "kind": "oit-overflow-view", "owner": "10", "threshold": None, "controls": [], "scene": "oit-planes-6", "gated": True, "extra": ["--oit-debug", "overflow"]},
    "oit-planes-8@overflow-view": {"gate": None, "kind": "oit-overflow-view", "owner": "10", "threshold": None, "controls": [], "scene": "oit-planes-8", "gated": True, "extra": ["--oit-debug", "overflow"]},
    "oit-planes@counters": {"gate": None, "kind": "oit-counters", "owner": "10", "threshold": None, "controls": [], "scene": None, "gated": True, "own_capture": False, "needs": ["oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4"]},
}
# f16-keys end

# The three captures run no preset-dependent pass (unlit rigs): `--family apple9` must give the native bytes, as 04's.
for _spec in KEYS.values():
    if _spec["scene"] is not None:
        _spec["preset_dependent"] = False

ACTIVATES = ["oit-quads@count", "oit-absorbers", "oit-absorbers/order=sorted", "oit-absorbers/order=front",
             "oit-quads/order=sorted", *KEYS]


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory and suffix), as tools/f16_keys/05.py."""
    folder = pathlib.Path(folder)
    return folder.parent / (sanitize(other_name) + folder.name[len(sanitize(own_name)):])


def _tools():
    try:
        import numpy as np
        tools = str(pathlib.Path(__file__).resolve().parents[1])
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import f16_reference as ref
    except ImportError as error:
        raise RuntimeError(f"the OIT counter kinds need numpy and tools/f16_reference.py ({error}); "
                           f"run the runner as: {UV_COMMAND}") from error
    return np, ref


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _counters(capture, key):
    """(the report's transparency object, None) of a capture, or (None, the failing result)."""
    for path in (capture / "snapshot" / "scene.json", capture / "report.json"):
        if not path.is_file():
            shown = path.parent if path.name == "scene.json" else path
            return None, {"pass": False, "reason": f"missing {shown}: select {key}", "controls": {}}
    transparency = json.loads((capture / "report.json").read_text()).get("transparency") or {}
    if transparency.get("rows") != ROWS:
        return None, {"pass": False, "reason": "rows", "report_rows": transparency.get("rows"), "controls": {}}
    for field in ("covered_pixels_last", "overflow_pixels_last"):
        value = transparency.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            reason = f"{capture / 'report.json'} has no integer transparency.{field}"
            return None, {"pass": False, "reason": reason, "controls": {}}
    return transparency, None


def evaluate_overflow_view(context, name, spec, folder):
    """The `--oit-debug overflow` capture: magenta (1, 0, 1) count == report overflow == reference; every other pixel black."""
    np, ref = _tools()
    folder = pathlib.Path(folder)
    if not (folder / "engine.pfm").is_file():
        return _finish(folder, {"pass": False, "reason": f"missing {folder / 'engine.pfm'}: select {name}", "controls": {}})
    transparency, problem = _counters(folder, name)
    if problem:
        return _finish(folder, problem)
    image = ref.read_pfm(folder / "engine.pfm")
    pixels = int(image.shape[0] * image.shape[1])
    magenta = int(((image[..., 0] == 1.0) & (image[..., 1] == 0.0) & (image[..., 2] == 1.0)).sum())
    black = int((image == 0.0).all(axis=2).sum())
    analysis = ref.analyse(folder / "snapshot", ROWS)
    summary = analysis.summary
    out = {"pixels": pixels, "magenta_pixels": magenta, "black_pixels": black, "other_pixels": pixels - magenta - black,
           "report_overflow": int(transparency["overflow_pixels_last"]),
           "report_covered": int(transparency["covered_pixels_last"]),
           "reference_overflow": int(summary["overflow_pixels"]),
           "reference_above_rows": int(summary["pixels_above_rows"]),
           "reference_covered": int(summary["covered_pixels"])}
    if spec["gate"] == "OIT-3":
        if ref.load_thresholds()["gates"][spec["threshold"]] != {"count": "exact"}:
            raise ValueError(f"oit-overflow-view: threshold {spec['threshold']!r} is not {{'count': 'exact'}}")
        expected = out["reference_overflow"]
        lowered = int(((analysis.count > ROWS - 1) & ~analysis.tie).sum())
        out["controls"] = {"rows-minus-one": {"fails_gate": lowered != magenta, "overflow_pixels": lowered}}
    else:
        expected = pixels
        out["controls"] = {}
        if out["reference_above_rows"] != pixels:
            out["pass"] = False
            out["reason"] = f"the reference does not overflow every pixel ({out['reference_above_rows']} of {pixels})"
            return _finish(folder, out)
    problems = []
    if out["other_pixels"] != 0:
        problems.append(f"{out['other_pixels']} pixels are neither magenta nor black")
    if magenta != expected:
        problems.append(f"magenta {magenta}, expected {expected}")
    if out["report_overflow"] != magenta:
        problems.append(f"report overflow_pixels_last {out['report_overflow']}, magenta {magenta}")
    out["pass"] = not problems
    if problems:
        out["reason"] = "; ".join(problems)
    return _finish(folder, out)


def evaluate_counters(context, name, spec, folder):
    """The plain captures of the key's needs: overflow_pixels_last == 0 == the reference's pixels above K, covered ==
    the reference's covered count."""
    np, ref = _tools()
    folder = pathlib.Path(folder)
    out = {"captures": {}, "controls": {}}
    problems = []
    for key in spec["needs"]:
        capture = sibling(folder, name, key)
        transparency, problem = _counters(capture, key)
        if problem:
            return _finish(folder, problem)
        summary = ref.analyse(capture / "snapshot", ROWS).summary
        entry = {"report_covered": int(transparency["covered_pixels_last"]),
                 "report_overflow": int(transparency["overflow_pixels_last"]),
                 "reference_covered": int(summary["covered_pixels"]),
                 "reference_above_rows": int(summary["pixels_above_rows"])}
        if entry["reference_above_rows"] != 0:
            problems.append(f"{key}: the reference has {entry['reference_above_rows']} pixels above {ROWS} fragments")
        if entry["report_overflow"] != 0:
            problems.append(f"{key}: overflow_pixels_last {entry['report_overflow']}, expected 0")
        if entry["report_covered"] != entry["reference_covered"]:
            problems.append(f"{key}: covered_pixels_last {entry['report_covered']}, reference {entry['reference_covered']}")
        out["captures"][key] = entry
    out["pass"] = not problems
    if problems:
        out["reason"] = "; ".join(problems)
    return _finish(folder, out)


KINDS = {"oit-overflow-view": evaluate_overflow_view, "oit-counters": evaluate_counters}
