"""F16 ticket 42 (runner side, brief 42b): the key `clip-decal`, the decal temporal probe of tools/f16_check.py (schema: tools/f16_keys/04.py).

The key judges the captures of the invocations `tools/f16_clip_check.py --run --only decal-seeds-<b>` (every seed block, b = 0 ... N / 8 - 1)
and the final `--only decal`, all with `--out <f16_check out>/clip-decal` (brief 42b R7): `f16_check --run` starts no process for it.  The seed
count N is read from the capture (`control-state/state.json`, written by the clip tool's fold), never from the environment.

Arm A is the product (`decal-custom`: the custom denoiser with the decal pass before the guides, no history key); arm B is the fallback of
brief 42 behind PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1 (`decal-custom-key`).  Controls: 04's `stale-clip` (the converged control delayed one
frame), the engine's stale decal `decal-stale` (`--debug-decals-corrupt stale`), and, when A is missed and the B arm was captured,
`decal-stale-key`; each must exceed the error-change ghost bound of the F13.6 metrics, otherwise the run is a non-discriminating fixture
(f16_check exit 3).  The key gates the product arm only: it passes exactly when `decal-custom` meets every F13.6 check on R_path, R_far and
R_wall (outcome A); the outcomes B, neither and b-not-captured are reported and read by the orchestrator (brief 42 "Timebox and decision").

`gpu_allocations` (R4): no expected count.  Under `--warmup 0` every frame-0 lazy allocation counts, so the values are recorded per case and
validity encodes only what the code fixes: every lit report holds an integer, all the seeds report one value, and the cases of
`SHARED_ALLOCATION_CASES` report one value (the stale switch and the history key allocate nothing: src/renderer/decal_probe.h:25-36,
src/platform/metal/decal_passes.cpp:157).  No other pair is compared.

The key is NATIVE-ONLY (R5): under `--family apple9`, `--variant`, `--signal` or `--validate` f16_check hands the evaluator a
`clip-decal@...` folder that no clip run fills and has no not-applicable result form, so the evaluator judges the suffix-free folder of the
same out and says so in a `note`.  The module is named `42` (not `42b`): load_registry lets a module activate only keys whose owner equals its
file stem, and it retires 04's placeholder `pending:temporal:42`.  No number appears in KEYS.

Module-level imports are json, pathlib, re and sys only: load_registry executes every module in every f16_check run (some under plain
`python3 -I` without numpy); f16_clip_check, temporal_light_metrics and f15_clip_bias are imported inside the evaluator.
"""

import json
import pathlib
import re
import sys

# f16-keys begin
KEYS = {
    "clip-decal": {"gate": "temporal", "kind": "decal-clip", "owner": "42", "threshold": None, "controls": ["stale-clip", "decal-stale"], "scene": None, "gated": True},
}
# f16-keys end

ACTIVATES = ["clip-decal", "pending:temporal:42"]

SEED_PREFIX = "decal-control-"
SEED_NAME = re.compile(r"decal-control-(0|[1-9][0-9]*)")
# The stale switch and the history key allocate nothing (decal_probe.h:25-36, decal_passes.cpp:157): these four report one value.
SHARED_ALLOCATION_CASES = ("decal-custom", "decal-stale", "decal-custom-key", "decal-stale-key")
HISTORY_KEY_LINE = "Decals: the history key of ticket 42 is on (PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1)"  # engine_f16_decals.cpp:59
KEYED_CASES = ("decal-custom-key", "decal-stale-key")
INFORMATION_CASES = ("decal-raw", "decal-after-guides")
UNLIT_CASE = "decal-clip-unlit-temporal"
ATTACHED_CASE = "decal-attached"  # ticket 41 (brief 41b): information (another scene), never compared
CASE_NAMES = ("decal-custom", "decal-stale", "decal-custom-key", "decal-stale-key", "decal-raw", "decal-after-guides", UNLIT_CASE,
              ATTACHED_CASE)  # ticket 41 (brief 41b): ATTACHED_CASE appended last
OUTCOMES = {
    "stop-control": "STOP: the converged control is not converged; raise F16_CLIP_DECAL_SEEDS (32, then 64) in a new out.",
    "stop-stale": "STOP: a stale-decal control (stale-clip or decal-stale) does not exceed the ghost bound; the fixture cannot discriminate.",
    "A": "A: decal-custom meets every F13.6 check on R_path, R_far and R_wall; the product needs no history key.",
    "stop-stale-key": "STOP: decal-stale-key does not exceed the ghost bound; the B arm cannot be judged.",
    "B": "B: decal-custom misses, decal-custom-key meets every check and decal-stale-key exceeds the bound; adopt the history key.",
    "neither": "NEITHER: decal-custom and decal-custom-key both miss; partial, to the owner (K2).",
    "b-not-captured": "decal-custom misses and the B arm was not captured; capture decal-custom-key and decal-stale-key.",
}


def _f16_clip_check():
    tools = str(pathlib.Path(__file__).resolve().parents[1])
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import f16_clip_check
    return f16_clip_check


def _read_report(case_dir):
    """The parsed report.json of a case folder, or None when missing or not JSON."""
    try:
        data = json.loads((pathlib.Path(case_dir) / "report.json").read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def case_problems(case_dir, keyed, lit):
    """Validity problems of one case folder (empty = valid): log, history-key line, fallback draws, report, decals object, allocations."""
    f16_clip_check = _f16_clip_check()
    case_dir = pathlib.Path(case_dir)
    problems = []
    log = case_dir / "log.txt"
    if not log.is_file():
        problems.append("no log.txt")
    else:
        text = log.read_text(errors="replace")
        lines = sum(1 for line in text.splitlines() if HISTORY_KEY_LINE in line)
        if lines != (1 if keyed else 0):
            problems.append(f"{lines} history-key log lines in the {'B' if keyed else 'A'} arm, expected {1 if keyed else 0}")
        draws = f16_clip_check.fallback_draws(text)
        if draws is None or draws > 0:
            problems.append(f"fallback draws {draws} (the capture must have none)")
    report = _read_report(case_dir)
    if report is None:
        problems.append("no readable report.json")
        return problems
    decals = report.get("decals")
    if not isinstance(decals, dict):
        problems.append("report.json has no decals object")
    else:
        if decals.get("present") is not True:
            problems.append(f"decals.present is {decals.get('present')!r}, expected true")
        if decals.get("effective") is not True:
            problems.append(f"decals.effective is {decals.get('effective')!r}, expected true")
        for field in ("count_last", "deferred_frames_total"):
            value = decals.get(field)
            if type(value) is not int or value != 0:
                problems.append(f"decals.{field} is {value!r}, expected 0")
    if lit:
        value = report.get("gpu_allocations")
        if type(value) is not int:
            problems.append(f"gpu_allocations {value!r} is not an integer")
    return problems


def _captured(case_dir):
    return pathlib.Path(case_dir).is_dir()


def _distinct(values_by_name):
    """{value: [names]} in first-seen order."""
    grouped = {}
    for name, value in values_by_name.items():
        grouped.setdefault(value, []).append(name)
    return grouped


def _validity(group, group_dir, f16_clip_check):
    """Raise CaptureFailed naming every `case: problem`; returns the seeds' one gpu_allocations value."""
    problems = []
    state = f16_clip_check.control_state(group_dir)
    a, b, names = state.get("A"), state.get("B"), state.get("seeds")
    seeds_ok = (type(a) is int and type(b) is int and a == b >= 1 and isinstance(names, list) and len(names) == a + b
                and len(set(names)) == len(names) and all(isinstance(n, str) and SEED_NAME.fullmatch(n) for n in names)
                and set(names) == {f"{SEED_PREFIX}{k}" for k in range(a + b)} and a + b in f16_clip_check.DECAL_SEED_COUNTS)
    if not seeds_ok:
        problems.append(f"seeds: control-state is not a complete frozen seed set (A {a!r}, B {b!r}, seeds {names!r}; "
                        f"N must be one of {list(f16_clip_check.DECAL_SEED_COUNTS)}, halves equal, names decal-control-0 ... N-1)")
        names = []
    valid_reports = {}  # case name -> gpu_allocations, only for folders without problems

    def check(name, keyed, lit):
        found = case_problems(group_dir / name, keyed, lit)
        problems.extend(f"{name}: {p}" for p in found)
        if not found and lit:
            valid_reports[name] = _read_report(group_dir / name)["gpu_allocations"]

    for name in names:
        check(name, False, True)
    for name in ("decal-custom", "decal-stale"):
        if not list((group_dir / name / "linear").glob("frame-*.pfm")):
            problems.append(f"{name}: not captured (no frame-*.pfm in {group_dir / name / 'linear'})")
        else:
            check(name, False, True)
    for name in INFORMATION_CASES:
        if _captured(group_dir / name):
            check(name, False, True)
    keyed = [name for name in KEYED_CASES if _captured(group_dir / name)]
    for name in keyed:
        check(name, True, True)
    if len(keyed) == 1:
        problems.append("keyed cases: the B arm needs both decal-custom-key and decal-stale-key")
    if _captured(group_dir / UNLIT_CASE):
        found = case_problems(group_dir / UNLIT_CASE, False, False)
        problems.extend(f"{UNLIT_CASE}: {p}" for p in found)
        frames = len(list((group_dir / UNLIT_CASE / "linear").glob("frame-*.pfm")))
        if frames != group.frames:
            problems.append(f"{UNLIT_CASE}: {frames} frames, expected {group.frames}")
    seed_values = {n: valid_reports[n] for n in names if n in valid_reports}
    grouped = _distinct(seed_values)
    if len(grouped) > 1:
        problems.append("seeds: gpu_allocations differ: " + ", ".join(f"{v} ({members[0]})" for v, members in grouped.items()))
    grouped = _distinct({n: valid_reports[n] for n in SHARED_ALLOCATION_CASES if n in valid_reports})
    if len(grouped) > 1:
        problems.append("shared-allocation cases: gpu_allocations differ: " + ", ".join(f"{v} ({', '.join(m)})" for v, m in grouped.items()))
    if problems:
        raise f16_clip_check.CaptureFailed("; ".join(problems))
    return next(iter(seed_values.values()))


def _failed_checks(result):
    return sorted(f"{roi}.{check}" for roi, row in result["rois"].items() for check, ok in row["checks"].items() if not ok)


def _gated(folder, group):
    """Steps 1-7 of the brief: validity and the judgement.  Returns a context dict; raises on any invalid run."""
    f16_clip_check = _f16_clip_check()
    import temporal_light_metrics  # noqa: F401  (a missing numpy-free dependency fails here, inside the gated try)
    group = group or f16_clip_check.CLIP_GROUPS["decal"]
    group_dir = pathlib.Path(folder) / group.name
    control = group_dir / group.control / "linear"
    seeds_allocations = _validity(group, group_dir, f16_clip_check)
    state = f16_clip_check.control_state(group_dir)
    seeds = {"A": state["A"], "B": state["B"], "names": state["seeds"], "gpu_allocations": seeds_allocations}
    entry = f16_clip_check.evaluate_group(group, folder)
    ctx = {"group": group, "group_dir": group_dir, "control": control, "entry": entry, "seeds": seeds, "keyed": {}}
    if entry["control_self_test"]["converged"] is False:
        not_judged = {"fails_gate": False, "reason": "not judged: the control is not converged"}
        ctx["outcome"] = "stop-control"
        ctx["controls"] = {"stale-clip": dict(not_judged), "decal-stale": dict(not_judged)}
        ctx["stop"] = True
        return ctx
    config = group.config()
    stale = f16_clip_check.evaluate(control, group_dir / "decal-stale" / "linear", config)
    decal_stale_fails = not stale["rois"]["R_path"]["checks"]["ghost_support"]
    stale_clip_fails = entry["negative"]["fails_gate"]
    controls = {"stale-clip": {"fails_gate": stale_clip_fails, "rois": entry["negative"]["rois"]},
                "decal-stale": {"fails_gate": decal_stale_fails, "R_path": stale["rois"]["R_path"]}}
    candidate = entry["candidates"]["decal-custom"]
    a_met = candidate["passed"]
    if not stale_clip_fails or not decal_stale_fails:
        outcome = "stop-stale"
    elif a_met:
        outcome = "A"
    elif all(_captured(group_dir / name) for name in KEYED_CASES):
        custom_key = f16_clip_check.evaluate(control, group_dir / "decal-custom-key" / "linear", config)
        stale_key = f16_clip_check.evaluate(control, group_dir / "decal-stale-key" / "linear", config)
        stale_key_fails = not stale_key["rois"]["R_path"]["checks"]["ghost_support"]
        controls["decal-stale-key"] = {"fails_gate": stale_key_fails, "R_path": stale_key["rois"]["R_path"]}
        ctx["keyed"] = {"decal-custom-key": custom_key, "decal-stale-key": stale_key}
        outcome = "stop-stale-key" if not stale_key_fails else "B" if custom_key["passed"] else "neither"
    else:
        outcome = "b-not-captured"
    ctx.update(config=config, stale=stale, candidate=candidate, a_met=a_met, outcome=outcome, controls=controls)
    return ctx


def _error(error):
    return {"error": f"{type(error).__name__}: {error}"}


def _table(ctx):
    """Step 8: the information table; every computation in its own try, never changing the verdict."""
    group_dir, control, config = ctx["group_dir"], ctx["control"], ctx["config"]
    reused = {"decal-custom": ctx["candidate"], "decal-stale": ctx["stale"], **ctx["keyed"]}
    rows = {}
    for name in CASE_NAMES:
        case_dir = group_dir / name
        if not _captured(case_dir):
            rows[name] = {"captured": False}
            continue
        report = _read_report(case_dir)
        row = {"captured": True, "gpu_allocations": report.get("gpu_allocations") if report else None}
        rows[name] = row
        if name == UNLIT_CASE:
            row["frames"] = len(list((case_dir / "linear").glob("frame-*.pfm")))
            row["note"] = ("information: unlit against the lit control, not compared "
                           "(no_reactive_rule_for_moving_decals_metalfx_temporal)")
            continue
        if name == ATTACHED_CASE:  # ticket 41 (brief 41b)
            row["frames"] = len(list((case_dir / "linear").glob("frame-*.pfm")))
            row["note"] = "information: the attached panel of ticket 41 (another scene), not compared with the decal-clip control"
            continue
        if name in reused:
            row["rois"], row["passed"] = reused[name]["rois"], reused[name]["passed"]
        else:
            try:
                result = _f16_clip_check().evaluate(control, case_dir / "linear", config)
                row["rois"], row["passed"] = result["rois"], result["passed"]
            except Exception as error:  # noqa: BLE001 - information only
                row["error"] = f"{type(error).__name__}: {error}"
        if name in ("decal-raw", "decal-custom"):
            try:
                import f15_clip_bias
                row["bias"] = f15_clip_bias.analyse(control, group_dir / "control-A" / "linear", group_dir / "control-B" / "linear",
                                                    case_dir / "linear", config)
            except Exception as error:  # noqa: BLE001
                row["bias"] = _error(error)
            try:
                import temporal_light_metrics
                result = temporal_light_metrics.analyse_paths(control, case_dir / "linear", config)
                row["signed_bias_mean"] = {roi: region["metrics"]["signed_bias_mean"] for roi, region in result["regions"].items()}
            except Exception as error:  # noqa: BLE001
                row["signed_bias_mean"] = _error(error)
    return rows


def judge_decal(folder, group=None):
    """The result dict of the key for the clip runner's out `folder`; NEVER raises (an invalid run is `pass` false with `invalid` true)."""
    try:
        ctx = _gated(folder, group)
    except Exception as error:  # noqa: BLE001 - validity failures and every gated-path failure are an invalid run (R6)
        return {"pass": False, "invalid": True, "reason": f"invalid run: {type(error).__name__}: {error}"}
    outcome = ctx["outcome"]
    result = {"pass": False, "outcome": outcome, "decision": OUTCOMES[outcome], "seeds": ctx["seeds"],
              "control_self_test": ctx["entry"]["control_self_test"], "controls": ctx["controls"]}
    if ctx.get("stop"):
        result["reason"] = "outcome stop-control: the control is not converged"
        return result
    result["pass"] = ctx["a_met"]
    result["candidate"] = ctx["candidate"]
    result["cases"] = _table(ctx)
    if not ctx["a_met"]:
        result["reason"] = f"outcome {outcome}: decal-custom failed {_failed_checks(ctx['candidate'])}"
    return result


def evaluate_decal_clip(context, name, spec, folder):
    folder = pathlib.Path(folder)
    if folder.name == "clip-decal":
        return judge_decal(folder)
    native = pathlib.Path(context["out"]) / "clip-decal"
    result = judge_decal(native)
    result["note"] = f"native-only key: judged in {native}, not in {folder.name}"
    return result


KINDS = {"decal-clip": evaluate_decal_clip}
