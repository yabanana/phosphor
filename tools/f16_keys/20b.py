"""F16 ticket 20b (runner side, brief 20b1): the key `clip-blend-orbit`, the blended-pane temporal probe of tools/f16_check.py (schema: tools/f16_keys/04.py).

The key `clip-blend-orbit` judges the captures of `tools/f16_clip_check.py --run --only blend-seeds-<b>` (b = 0 ... 3) then `--only blend`, all
with `--out <f16_check out>/clip-blend-orbit`, and f16_check starts no process for it; it passes exactly when `clip-blend-orbit` meets every
F13.6 check (thresholds of `tools/f13_f14_check.py`, imported by the clip tool) on `pane-a` and `pane-b` against the converged control (8 seeds,
halves A / B, self-test at a third of the gates).  Its controls `stale-clip` (04's delayed control) and `lag` (the engine's one-frame lag of the
transparent composite, `--debug-transparency-corrupt lag`) must each exceed the error-change ghost bound (the lag on `pane-a`).

04's reserved row `clip-blend-orbit/lag=1` (kind `clip`) passes when the lag clip exceeds that bound, with `stale-clip` as its control; 04's
reserved row `blend-fog` (kind `clip`) judges the fog group in `<out>/clip-blend-fog` the same way; it stayed pending until ticket 17's merge
and is activated by pending P2 (orchestrator, 2026-12-02; brief 20b1 R10: 20b1.json's steps 20b1.f1-f5 write the fog group).  This module registers the generic kind `clip` (a kind may
be registered only once, tools/f16_check.py:187-189).

Module-level imports are json, pathlib and sys only: load_registry executes every module in every f16_check run (some under plain `python3 -I`
without numpy) and registry tests copy the module into a temporary folder, so f16_clip_check and the metrics are imported inside functions.
No number appears in KEYS.
"""

import json
import pathlib
import sys

# f16-keys begin
KEYS = {
    "clip-blend-orbit": {"gate": "temporal", "kind": "blend-clip", "owner": "20b", "threshold": None, "controls": ["stale-clip", "lag"], "scene": None, "gated": True},
}
# f16-keys end

ACTIVATES = ["clip-blend-orbit", "pending:temporal:20b", "clip-blend-orbit/lag=1", "blend-fog"]
CLIP_OUT = {"blend": "clip-blend-orbit", "blend-fog": "clip-blend-fog"}   # the clip tool's --out inside the f16_check out (R6)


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


def case_problems(case_dir, frames=None):
    """Validity problems of one case folder (empty = valid): log, fallback draws, report, the Transparency pass, the frame count."""
    f16_clip_check = _f16_clip_check()
    case_dir = pathlib.Path(case_dir)
    problems = []
    log = case_dir / "log.txt"
    if not log.is_file():
        problems.append("no log.txt")
    else:
        draws = f16_clip_check.fallback_draws(log.read_text(errors="replace"))   # src/pipeline/pipeline_registry.cpp:24-30
        if draws is None or draws > 0:
            problems.append(f"fallback draws {draws} (the capture must have none)")
    report = _read_report(case_dir)
    if report is None:
        problems.append("no readable report.json")
    else:
        transparency = report.get("transparency")
        # the Transparency pass ran at the last frame (src/diagnostics/bench_report.cpp:221)
        if not isinstance(transparency, dict) or transparency.get("pass_present") is not True:
            problems.append("report.json transparency.pass_present is not true")
    if frames is not None:
        count = len(list((case_dir / "linear").glob("frame-*.pfm")))
        if count != frames:
            problems.append(f"{count} linear frames, expected {frames}")
    return problems


def _validity(group, group_dir, lag):
    """Raise CaptureFailed naming every `case: problem`."""
    f16_clip_check = _f16_clip_check()
    problems = []
    state = f16_clip_check.control_state(group_dir)
    a, b, names = state.get("A"), state.get("B"), state.get("seeds")
    expected = {f"{group.name}-control-{k}" for k in range(group.control_seeds)}
    seeds_ok = (type(a) is int and type(b) is int and a == b == group.control_seeds // 2 and isinstance(names, list)
                and len(set(map(str, names))) == len(names) and set(names) == expected)
    if not seeds_ok:
        problems.append(f"seeds: control-state is not the complete seed set (A {a!r}, B {b!r}, seeds {names!r}; "
                        f"expected {group.control_seeds // 2} per half, names {group.name}-control-0 ... {group.control_seeds - 1})")
        names = []
    for name in names:
        problems.extend(f"{name}: {p}" for p in case_problems(group_dir / name))
    for name in (group.candidates[0], lag):
        problems.extend(f"{name}: {p}" for p in case_problems(group_dir / name, frames=group.frames))
    if problems:
        raise f16_clip_check.CaptureFailed("; ".join(problems))


def _failed_checks(result):
    return sorted(f"{roi}.{check}" for roi, row in result["rois"].items() for check, ok in row["checks"].items() if not ok)


def judge_blend(folder, group=None, fog=False):
    """The result dict for the clip runner's out `folder`; NEVER raises (an invalid run is `pass` false with `invalid` true)."""
    try:
        f16_clip_check = _f16_clip_check()
        folder = pathlib.Path(folder)
        group = group or f16_clip_check.CLIP_GROUPS["blend-fog" if fog else "blend"]
        lag = f16_clip_check.BLEND_FOG_LAG if fog else f16_clip_check.BLEND_LAG
        group_dir = folder / group.name
        _validity(group, group_dir, lag)
        entry = f16_clip_check.evaluate_group(group, folder)
        self_test = entry["control_self_test"]
        if self_test["converged"] is False:
            not_judged = {"fails_gate": False, "reason": "not judged"}
            return {"pass": False, "reason": "the converged control is not converged (self-test at a third of the gates): nothing is judged",
                    "control_self_test": self_test, "controls": {"stale-clip": dict(not_judged), "lag": dict(not_judged)}, "lag_pass": False}
        control = group_dir / group.control / "linear"
        lag_result = f16_clip_check.evaluate(control, group_dir / lag / "linear", group.config())
        lag_fails = not lag_result["rois"]["pane-a"]["checks"]["ghost_support"]
        stale_fails = entry["negative"]["fails_gate"]
        candidate = entry["candidates"][group.candidates[0]]
        state = f16_clip_check.control_state(group_dir)
        result = {"pass": candidate["passed"], "candidate": candidate, "lag_clip": lag_result, "control_self_test": self_test,
                  "seeds": {"A": state["A"], "B": state["B"], "names": state["seeds"]},
                  "controls": {"stale-clip": {"fails_gate": stale_fails, "rois": entry["negative"]["rois"]},
                               "lag": {"fails_gate": lag_fails, "pane-a": lag_result["rois"]["pane-a"]}},
                  "lag_pass": lag_fails}
        if not candidate["passed"]:
            result["reason"] = f"candidate failed {_failed_checks(candidate)}"
        return result
    except Exception as error:  # noqa: BLE001 - validity failures and every other failure are an invalid run
        return {"pass": False, "invalid": True, "reason": f"invalid run: {type(error).__name__}: {error}", "lag_pass": False}


def evaluate_blend_clip(context, name, spec, folder):
    path = pathlib.Path(context["out"]) / CLIP_OUT["blend"]
    result = judge_blend(path)
    result.pop("lag_pass", None)
    result["note"] = f"judged in {path}"
    return result


def evaluate_reserved_clip(context, name, spec, folder):
    """04's reserved rows of kind `clip`: `clip-blend-orbit/lag=1` (the lag control's own row) and `blend-fog`."""
    out = pathlib.Path(context["out"])
    if name == "clip-blend-orbit/lag=1":
        path = out / CLIP_OUT["blend"]
        r = judge_blend(path)
        if r.get("invalid"):
            return {"pass": False, "invalid": True, "reason": r["reason"]}
        result = {"pass": r["lag_pass"], "lag_clip": r.get("lag_clip"), "controls": {"stale-clip": r["controls"]["stale-clip"]},
                  "note": f"judged in {path}"}
        if not r["lag_pass"]:
            result["reason"] = r.get("reason") if "candidate" not in r else "the lag clip does not exceed the ghost bound on pane-a"
        return result
    if name == "blend-fog":
        path = out / CLIP_OUT["blend-fog"]
        result = judge_blend(path, fog=True)
        result.pop("lag_pass", None)
        result["note"] = f"judged in {path}"
        return result
    return {"pass": False, "reason": f"no rule for {name}"}


KINDS = {"blend-clip": evaluate_blend_clip, "clip": evaluate_reserved_clip}
