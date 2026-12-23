"""F16 ticket 11 (runner side, brief 11b): lands OIT-5's generated-order key of tools/f16_keys/04.py (`oit-quads`, owner 11)
and adds the keys of the back-to-front order of the transparent list.

Activated key of 04, evaluated by ticket 05's `oit-blend` kind (tools/f16_keys/05.py): `oit-quads` -- the generated (randomly
created) quads, which the engine now submits back to front, against the exact composite over the overflow pixels.
Keys of this module:
  oit-quads@unsorted       OIT-5's control: the same rig with `--debug-transparency-corrupt unsorted` (the engine keeps slot
                           order); measured with 05's OIT-5 metric (published as unsorted_p99 / unsorted_max), its p99 must
                           exceed the gate (decision 12 "reported, not gated"; the runner still requires it to fail the gate,
                           otherwise the fixture is non-discriminating).
  oit-quads@same-sequence  ticket acceptance: `oit-quads`, `oit-quads/order=sorted` and `oit-quads/order=front` give the same
                           bytes (one back-to-front sequence); control: the unsorted capture differs.
  oit-quads/n=2048@limit   ticket acceptance (sort limit): with `--debug-meshlets 1`, every frame's self-check passes and
  oit-quads/n=3000@limit   `transparency.unsorted_frames_total` is 0 at the limit and the number of checked frames above it;
                           each key's control is the other capture judged by its rule.
  oit-quads@meshlets       ticket acceptance: `--debug-meshlets 1` passes on every frame and every MESHLETS frame line carries
  oit-planes-4@meshlets    `| transparent N` (the transparent list compared bit for bit with the CPU back-to-front reference);
                           control: `--debug-meshlets-corrupt id` must FAIL and its log must name the transparent entry 0
                           (the option corrupts the opaque list too: its FAIL alone proves nothing about the order).
  oit-quads@meshlets-apple9    the same self-check of `oit-quads` with `--force-family apple9` / `--upscaler temporal` in its
  oit-quads@meshlets-temporal  own arguments (the runner's self-check keys ignore `--family` and `--extra`): the path-matrix
                               rows "forced Apple9: same list" and "MetalFX temporal: same list".
  oit-planes-4@lists       ticket acceptance "OIT-2 still varies the submission" (F16 closure, attempt 7): the seven
                           `--debug-oit-order` values of OIT-2 (generated, reversed, shuffle:1..5) on `oit-planes-4` with
                           `--debug-meshlets 1` (support keys `oit-planes-4@list-<order>`): every capture's self-check passes and
                           its GPU transparent list (the dump `MESHLET transparent list | instances N | materials fnv1a H |
                           slot:material,...` of src/renderer/meshlet_check.cpp, every checked frame the same list) is one
                           sequence of material indices; the seven sequences are pairwise distinct (the planes' keys are
                           bit-equal, the slot order of the creation order breaks the ties).  Control `sorted-keys`: the same rule
                           on `oit-quads` under the generated and reversed orders (support keys `oit-quads@list-<order>`), whose
                           distinct keys sort both to one back-to-front sequence, must fail it.
Kinds: `oit-unsorted-arm`, `oit-same-sequence`, `oit-sort-limit`, `oit-order-self-check` (the four `@meshlets` keys carry
`self_check`, so the runner runs them as self-check runs; their kind adds the transparent evidence to the runner's verdict),
`oit-lists-differ` (the key above).
Module level is stdlib only (plan mode runs without numpy); 05's evaluators are loaded by file path inside a kind and need
numpy, whose ImportError is a RuntimeError naming the command to use.  No number appears in KEYS.  The module is named after
the ticket, not the brief: the runner lets a module activate only keys whose owner is its file stem.
"""
import importlib.util
import json
import pathlib
import re
import sys

SORT_MAX = 2048  # TRANSPARENT_SORT_MAX, src/renderer/meshlet_layout.h: the most transparent slots the engine sorts
CHECK_ARGS = ["--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off",
              "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
              "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8",
              "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync",
              "--transparency", "on", "--debug-meshlets", "1"]
TEMPORAL_ARGS = ["temporal" if token == "native" else token for token in CHECK_ARGS]  # MetalFX temporal instead of native

# f16-keys begin
KEYS = {
    "oit-quads@unsorted": {"gate": "OIT-5", "kind": "oit-unsorted-arm", "owner": "11", "threshold": "oit5", "controls": ["unsorted"], "scene": "oit-quads", "gated": True, "extra": ["--debug-transparency-corrupt", "unsorted"], "needs": ["oit-quads", "oit-backdrop"]},
    "oit-quads@same-sequence": {"gate": None, "kind": "oit-same-sequence", "owner": "11", "threshold": None, "controls": ["unsorted"], "scene": None, "gated": True, "own_capture": False, "needs": ["oit-quads", "oit-quads/order=sorted", "oit-quads/order=front", "oit-quads@unsorted"]},
    "oit-quads/n=2048@limit": {"gate": None, "kind": "oit-sort-limit", "owner": "11", "threshold": None, "controls": ["above-limit"], "scene": "oit-quads/n=2048", "gated": True, "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"], "needs": ["oit-quads/n=3000@limit"]},
    "oit-quads/n=3000@limit": {"gate": None, "kind": "oit-sort-limit", "owner": "11", "threshold": None, "controls": ["below-limit"], "scene": "oit-quads/n=3000", "gated": True, "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"], "needs": ["oit-quads/n=2048@limit"]},
    "oit-quads@meshlets": {"gate": None, "kind": "oit-order-self-check", "owner": "11", "threshold": None, "controls": ["id"], "scene": None, "gated": True, "self_check": {"args": [*CHECK_ARGS[:4], "--material-scenario", "oit-quads", *CHECK_ARGS[4:]], "line": "MESHLETS checks", "control_args": {"id": ["--debug-meshlets-corrupt", "id"]}}},
    "oit-planes-4@meshlets": {"gate": None, "kind": "oit-order-self-check", "owner": "11", "threshold": None, "controls": ["id"], "scene": None, "gated": True, "self_check": {"args": [*CHECK_ARGS[:4], "--material-scenario", "oit-planes-4", *CHECK_ARGS[4:]], "line": "MESHLETS checks", "control_args": {"id": ["--debug-meshlets-corrupt", "id"]}}},
    "oit-quads@meshlets-apple9": {"gate": None, "kind": "oit-order-self-check", "owner": "11", "threshold": None, "controls": ["id"], "scene": None, "gated": True, "self_check": {"args": [*CHECK_ARGS[:4], "--material-scenario", "oit-quads", *CHECK_ARGS[4:], "--force-family", "apple9"], "line": "MESHLETS checks", "control_args": {"id": ["--debug-meshlets-corrupt", "id"]}}},
    "oit-quads@meshlets-temporal": {"gate": None, "kind": "oit-order-self-check", "owner": "11", "threshold": None, "controls": ["id"], "scene": None, "gated": True, "self_check": {"args": [*TEMPORAL_ARGS[:4], "--material-scenario", "oit-quads", *TEMPORAL_ARGS[4:]], "line": "MESHLETS checks", "control_args": {"id": ["--debug-meshlets-corrupt", "id"]}}},
    "oit-planes-4@lists": {"gate": None, "kind": "oit-lists-differ", "owner": "11", "threshold": None, "controls": ["sorted-keys"], "scene": None, "gated": True, "own_capture": False, "needs": ["oit-planes-4@list-generated", "oit-planes-4@list-reversed", "oit-planes-4@list-shuffle-1", "oit-planes-4@list-shuffle-2", "oit-planes-4@list-shuffle-3", "oit-planes-4@list-shuffle-4", "oit-planes-4@list-shuffle-5", "oit-quads@list-generated", "oit-quads@list-reversed"]},
    "oit-planes-4@list-generated": {"gate": None, "kind": "support", "owner": "11", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"]},
    "oit-planes-4@list-reversed": {"gate": None, "kind": "support", "owner": "11", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "reversed", "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"]},
    "oit-planes-4@list-shuffle-1": {"gate": None, "kind": "support", "owner": "11", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:1", "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"]},
    "oit-planes-4@list-shuffle-2": {"gate": None, "kind": "support", "owner": "11", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:2", "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"]},
    "oit-planes-4@list-shuffle-3": {"gate": None, "kind": "support", "owner": "11", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:3", "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"]},
    "oit-planes-4@list-shuffle-4": {"gate": None, "kind": "support", "owner": "11", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:4", "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"]},
    "oit-planes-4@list-shuffle-5": {"gate": None, "kind": "support", "owner": "11", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:5", "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"]},
    "oit-quads@list-generated": {"gate": None, "kind": "support", "owner": "11", "threshold": None, "controls": [], "scene": "oit-quads", "gated": False, "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"]},
    "oit-quads@list-reversed": {"gate": None, "kind": "support", "owner": "11", "threshold": None, "controls": [], "scene": "oit-quads", "gated": False, "order": "reversed", "extra": ["--debug-meshlets", "1"], "omit": ["--export-reference", "--export-reference-frame"]},
}
# f16-keys end

# The captures run no preset-dependent pass (unlit rigs): `--family apple9` must give the native bytes, as 04's.
for _spec in KEYS.values():
    if _spec["scene"] is not None:
        _spec["preset_dependent"] = False

ACTIVATES = ["oit-quads", *KEYS]

MESHLET_SUMMARY = re.compile(r"^MESHLETS checks (\d+) \| failures (\d+) \| (PASS|FAIL)$", re.M)
MESHLET_FRAME = re.compile(r"^MESHLETS frame \d+ \|.*$", re.M)  # SelfChecks::checkMeshlets, src/app/self_checks.cpp
TRANSPARENT_COMPARED = " | transparent "  # formatMeshletCheck (src/renderer/meshlet_check.cpp): the list was compared this frame
TRANSPARENT_MISMATCH = "transparent: entry 0 GPU"  # checkTransparentList's first-entry failure (src/renderer/meshlet_check.cpp)


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory and suffix), as tools/f16_keys/05.py."""
    folder = pathlib.Path(folder)
    return folder.parent / (sanitize(other_name) + folder.name[len(sanitize(own_name)):])


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _module_05():
    """Ticket 05's evaluators (tools/f16_keys/05.py is loaded by file path: `05` is not an importable name)."""
    path = pathlib.Path(__file__).resolve().parent / "05.py"
    spec = importlib.util.spec_from_file_location("f16_keys_05_for_11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _f16_check():
    """The runner (tools/f16_check.py), for its self-check verdict `eval_backend`; tools/f16_keys/42.py's import pattern."""
    tools = str(pathlib.Path(__file__).resolve().parents[1])
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import f16_check
    return f16_check


def _report(folder):
    path = pathlib.Path(folder) / "report.json"
    return json.loads(path.read_text()) if path.is_file() else None


def evaluate_unsorted_arm(context, name, spec, folder):
    """OIT-5's control: 05's OIT-5 metric on the `unsorted` capture; the control fails the gate when its p99 exceeds it."""
    folder = pathlib.Path(folder)
    m05 = _module_05()
    measured = m05.oit_overflow(context, name, spec, folder)  # numpy missing: 05 raises RuntimeError naming the uv command
    # The unsorted error is published under its own names: a top-level `p99` would read as OIT-5's acceptance number.
    out = {label: measured[key] for key, label in (("p99", "unsorted_p99"), ("max", "unsorted_max"), ("roi_pixels", "roi_pixels"),
                                                   ("void", "void")) if key in measured}
    _, ref = m05._tools()
    gate = ref.load_thresholds()["gates"][spec["threshold"]]
    problems = []
    if "p99" not in measured:
        problems.append(measured.get("reason", "no OIT-5 measurement"))
    elif measured.get("void"):
        problems.append("void")
    elif measured.get("reason") == "rows":
        problems.append("rows")
    generated = sibling(folder, name, "oit-quads") / "engine.pfm"
    if not generated.is_file():
        problems.append(f"missing {generated}: select oit-quads")
    elif (folder / "engine.pfm").is_file() and generated.read_bytes() == (folder / "engine.pfm").read_bytes():
        problems.append("the unsorted capture equals the generated one (the switch did not reach the frame)")
    report = _report(folder)
    unsorted_frames = ((report or {}).get("transparency") or {}).get("unsorted_frames_total")
    if unsorted_frames != 0:
        problems.append(f"transparency.unsorted_frames_total is {unsorted_frames}, expected 0 (the switch, not the sort limit)")
    # The control is judged only on a measurement: a missing or invalid capture fails the key (red), it never blocks the run.
    out["controls"] = {} if "p99" not in measured else {
        "unsorted": {"fails_gate": float(measured["p99"]) > float(gate["p99"]), "p99": float(measured["p99"]),
                     "max": float(measured["max"])}}
    out["pass"] = not problems
    if problems:
        out["reason"] = "; ".join(problems)
    return _finish(folder, out)


def evaluate_same_sequence(context, name, spec, folder):
    """The generated, sorted and front captures give the same bytes; the unsorted capture differs (control)."""
    folder = pathlib.Path(folder)
    images = {}
    for key in spec["needs"]:
        path = sibling(folder, name, key) / "engine.pfm"
        if not path.is_file():
            return _finish(folder, {"pass": False, "reason": f"missing {path}: select {key}", "controls": {}})
        images[key] = path.read_bytes()
    generated = images["oit-quads"]
    differing = [key for key in ("oit-quads/order=sorted", "oit-quads/order=front") if images[key] != generated]
    out = {"differing": differing,
           "controls": {"unsorted": {"fails_gate": images["oit-quads@unsorted"] != generated}}}
    out["pass"] = not differing
    if differing:
        out["reason"] = "differs from oit-quads: " + ", ".join(differing)
    return _finish(folder, out)


def _limit_rule(scene):
    """The expected `unsorted_frames_total` of a `/n=N` capture as a function of its checked frames."""
    count = int(re.search(r"/n=(\d+)", scene).group(1))
    return (lambda checks: checks) if count > SORT_MAX else (lambda checks: 0)


def _limit_facts(folder, key):
    """(checked frames, failures, unsorted frames, None) of a `/n=N` capture with `--debug-meshlets 1`, or a failing result."""
    log = pathlib.Path(folder) / "engine.log"
    report = _report(folder)
    if not log.is_file() or report is None:
        return None, {"pass": False, "reason": f"missing {folder}/engine.log or report.json: select {key}", "controls": {}}
    found = MESHLET_SUMMARY.findall(log.read_text(errors="replace"))
    unsorted = (report.get("transparency") or {}).get("unsorted_frames_total")
    if not found or isinstance(unsorted, bool) or not isinstance(unsorted, int):
        return None, {"pass": False, "reason": f"{key}: no MESHLETS summary line or no integer transparency.unsorted_frames_total",
                      "controls": {}}
    checks, failures, verdict = int(found[-1][0]), int(found[-1][1]), found[-1][2]
    return (checks, failures, verdict, unsorted), None


def evaluate_sort_limit(context, name, spec, folder):
    """`/n=N` with `--debug-meshlets 1`: every check passes and unsorted_frames_total follows the limit rule; the control is
    the other capture judged by this key's rule."""
    folder = pathlib.Path(folder)
    facts, problem = _limit_facts(folder, name)
    if problem:
        return _finish(folder, problem)
    checks, failures, verdict, unsorted = facts
    rule = _limit_rule(spec["scene"])
    other_key = spec["needs"][0]
    other, other_problem = _limit_facts(sibling(folder, name, other_key), other_key)
    if other_problem:
        return _finish(folder, other_problem)
    out = {"checks": checks, "failures": failures, "unsorted_frames_total": unsorted, "expected": rule(checks),
           "controls": {spec["controls"][0]: {"fails_gate": other[3] != rule(other[0]), "unsorted_frames_total": other[3]}}}
    problems = []
    if checks < 1 or failures != 0 or verdict != "PASS":
        problems.append(f"MESHLETS checks {checks} | failures {failures} | {verdict}")
    if unsorted != rule(checks):
        problems.append(f"unsorted_frames_total {unsorted}, expected {rule(checks)}")
    out["pass"] = not problems
    if problems:
        out["reason"] = "; ".join(problems)
    return _finish(folder, out)


def evaluate_order_self_check(context, name, spec, folder):
    """A `@meshlets` key: the runner's self-check verdict (f16_check.eval_backend: the gate run exit 0 with `MESHLETS checks ...
    | PASS`, each control exit 1 with `| FAIL`) plus the evidence that the TRANSPARENT list was compared -- every MESHLETS frame
    line of the gate run carries `| transparent N`, and a control counts as failing its gate only when its log names the
    transparent entry 0 (`--debug-meshlets-corrupt id` also corrupts the opaque list, whose failure alone proves nothing)."""
    folder = pathlib.Path(folder)
    result = _f16_check().eval_backend(context, name, spec, folder)
    problems = [] if result["pass"] else [result.get("reason", f"self-check gate run outcome {result.get('exit')}")]
    log = folder / "engine.log"
    frames = MESHLET_FRAME.findall(log.read_text(errors="replace")) if log.is_file() else []
    if not frames or any(TRANSPARENT_COMPARED not in line for line in frames):
        problems.append("the MESHLETS frame lines of the gate run do not all carry `| transparent N` (the list was not compared)")
    controls = {}
    for control, judged in result.get("controls", {}).items():
        control_log = folder / f"control-{control}" / "engine.log"
        named = control_log.is_file() and TRANSPARENT_MISMATCH in control_log.read_text(errors="replace")
        controls[control] = dict(judged, transparent_mismatch=named, fails_gate=bool(judged["fails_gate"]) and named)
    out = {"exit": result.get("exit"), "frames": len(frames), "controls": controls, "pass": not problems}
    if problems:
        out["reason"] = "; ".join(problems)
    return _finish(folder, out)


LIST_DUMP = re.compile(r"^MESHLET transparent list \| instances (\d+) \| materials fnv1a ([0-9a-f]{8}) \| (.*)$", re.M)
LIST_CONTROL_KEYS = 2  # the trailing needs of an `oit-lists-differ` key: the control captures (sorted keys)


def _list_of(folder, key):
    """(material sequence, None) of one `@list-<order>` capture, or (None, problem).  The capture's self-check must pass and every
    dump line (one per checked frame) must be the same list; the sequence is the materials of the `slot:material` pairs, or the
    hash when the dump is truncated ("...")."""
    log = pathlib.Path(folder) / "engine.log"
    if not log.is_file():
        return None, f"missing {log}: select {key}"
    text = log.read_text(errors="replace")
    found = MESHLET_SUMMARY.findall(text)
    if not found or found[-1][1] != "0" or found[-1][2] != "PASS":
        return None, f"{key}: no passing `MESHLETS checks N | failures 0 | PASS` line"
    dumps = set(LIST_DUMP.findall(text))
    if len(dumps) != 1:
        return None, f"{key}: {len(dumps)} distinct transparent list dumps (expected one list on every checked frame)"
    count, digest, tokens = next(iter(dumps))
    if tokens.endswith("..."):
        return ("hash", digest), None
    pairs = [token.split(":") for token in tokens.split(",")] if tokens else []
    if len(pairs) != int(count) or any(len(pair) != 2 or not all(part.isdigit() for part in pair) for pair in pairs):
        return None, f"{key}: malformed transparent list dump {tokens!r}"
    if int(count) < 2:
        return None, f"{key}: {count} transparent instance(s), no order to vary"
    return tuple(int(material) for _, material in pairs), None


def evaluate_lists_differ(context, name, spec, folder):
    """OIT-2 still varies the submission: the transparent lists of the `@list-<order>` captures are pairwise distinct material
    sequences; the control applies the same rule to the trailing needs (sorted keys), which must fail it."""
    folder = pathlib.Path(folder)
    gate_keys, control_keys = spec["needs"][:-LIST_CONTROL_KEYS], spec["needs"][-LIST_CONTROL_KEYS:]
    lists = {}
    for key in spec["needs"]:
        sequence, problem = _list_of(sibling(folder, name, key), key)
        if problem:
            return _finish(folder, {"pass": False, "reason": problem, "controls": {}})
        lists[key] = sequence
    distinct = len({lists[key] for key in gate_keys})
    control_distinct = len({lists[key] for key in control_keys})
    out = {"lists": {key: list(lists[key]) for key in spec["needs"]}, "distinct": distinct, "expected": len(gate_keys),
           "controls": {spec["controls"][0]: {"fails_gate": control_distinct != len(control_keys), "distinct": control_distinct}}}
    out["pass"] = distinct == len(gate_keys)
    if not out["pass"]:
        out["reason"] = f"{distinct} distinct transparent lists among the {len(gate_keys)} orders"
    return _finish(folder, out)


KINDS = {"oit-unsorted-arm": evaluate_unsorted_arm, "oit-same-sequence": evaluate_same_sequence,
         "oit-sort-limit": evaluate_sort_limit, "oit-order-self-check": evaluate_order_self_check,
         "oit-lists-differ": evaluate_lists_differ}
