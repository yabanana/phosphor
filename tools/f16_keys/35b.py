"""F16 ticket 35b (runner side, brief 35b1): activates the PAR-6 / PAR-7 rows of tools/f16_keys/04.py (`particles-fog`, `particles-soft`, owner 35b,
script keys since brief 35b1's RB1 ruling) and the temporal placeholder `pending:temporal:35b`, and adds the keys of ticket 35b's path matrix,
acceptance and particle clip.  Twelve `script` keys on tools/f16_particle_media_check.sh (numpy, through uv; one process per renderer run, the
rigs and the judges are the backend's):
  particles-fog@apple9 / @rt-off        PAR-6 with that run's own fog export (forced Apple9; `--rt off --shadows off --lighting legacy`)
  particles-fog@additive                acceptance: the additive emitter's discs pass PAR-6's metric without an in-scatter term and miss it with one
  particles-soft@overflow / @temporal   PAR-7 against that run's background (forced meshlet overflow); PAR-7 with the snapshot's jitter (MetalFX)
  particles-soft@apple9 / @async / @transients   0 px against the plain soft capture (forced Apple9, async compute, graph transients)
  particles-soft@transparency-off       a clean `--transparency off` run equal to its `--particles off` background at 0 ULP
  particles-soft-late / @async-compile  run-time activation of the soft emitter, with and without `--pipeline-sync`
  particles-lit-sun@reseed              the `reseed` switch: the pool dump `.bin` byte-identical, the `.json` equal except params_words[43]
and the clip key `clip-particles-light` (gate `temporal`, kind `particles-clip`): it judges the captures of `tools/f16_clip_check.py --run --only
particles-seeds-0`, `--only particles-seeds-1`, then `--only particles`, all with `--out <f16_check out>/clip-particles`; f16_check starts no process
for it.  It passes exactly when `clip-particles-light` meets every F13.6 check (thresholds of tools/f13_f14_check.py, imported by the clip tool) on
both ROIs against the converged control (8 seeds, halves A / B, self-test at a third of the gates); its controls `stale-clip` (04's delayed control)
must exceed the error-change ghost bound on some ROI and `reseed` (the engine's per-frame re-randomised particle seed,
`--debug-particles-corrupt reseed`) must exceed the flicker bound on `lit sheet`.  Every case folder must hold a valid capture: no fallback draw and a
readable report with `particles.effective` (src/diagnostics/bench_report.cpp:241).

Module-level imports are json, pathlib and sys only (load_registry executes every module in every f16_check run, some under plain `python3 -I`
without numpy): f16_clip_check is imported inside the evaluator.  No number appears in this module.
"""

import json
import pathlib
import sys

# f16-keys begin
KEYS = {
    "particles-fog@apple9": {"gate": "PAR-6", "kind": "script", "owner": "35b", "threshold": "par6", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "fog-apple9"},
    "particles-fog@rt-off": {"gate": "PAR-6", "kind": "script", "owner": "35b", "threshold": "par6", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "fog-rt-off"},
    "particles-fog@additive": {"gate": None, "kind": "script", "owner": "35b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "fog-additive"},
    "particles-soft@overflow": {"gate": "PAR-7", "kind": "script", "owner": "35b", "threshold": "par7", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "soft-overflow"},
    "particles-soft@temporal": {"gate": "PAR-7", "kind": "script", "owner": "35b", "threshold": "par7", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "soft-temporal"},
    "particles-soft@apple9": {"gate": None, "kind": "script", "owner": "35b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "soft-apple9"},
    "particles-soft@async": {"gate": None, "kind": "script", "owner": "35b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "soft-async"},
    "particles-soft@transients": {"gate": None, "kind": "script", "owner": "35b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "soft-transients"},
    "particles-soft@transparency-off": {"gate": None, "kind": "script", "owner": "35b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "soft-transparency-off"},
    "particles-soft-late": {"gate": None, "kind": "script", "owner": "35b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "soft-late"},
    "particles-soft-late@async-compile": {"gate": None, "kind": "script", "owner": "35b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "soft-late-async", "async": True, "async_why": "rig soft-late-async removes --pipeline-sync: it asserts the soft emitter's run-time activation with the pipelines compiled asynchronously"},
    "particles-lit-sun@reseed": {"gate": None, "kind": "script", "owner": "35b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "lit-reseed"},
    "clip-particles-light": {"gate": "temporal", "kind": "particles-clip", "owner": "35b", "threshold": None, "controls": ["stale-clip", "reseed"], "scene": None, "gated": True},
}
# f16-keys end

ACTIVATES = ["particles-fog", "particles-soft", "pending:temporal:35b", *KEYS]
CLIP_OUT = "clip-particles"   # the clip tool's --out inside the f16_check out (brief 35b1 RB6)


def _f16_clip_check():
    tools = str(pathlib.Path(__file__).resolve().parent.parent)
    if tools not in sys.path:
        sys.path.append(tools)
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
    """Validity problems of one case folder (empty = valid): log, fallback draws, report, effective particles, the frame count."""
    f16_clip_check = _f16_clip_check()
    case_dir = pathlib.Path(case_dir)
    problems = []
    log = case_dir / "log.txt"
    if not log.is_file():
        problems.append("no log.txt")
    else:
        draws = f16_clip_check.fallback_draws(log.read_text(errors="replace"))   # src/pipeline/pipeline_registry.cpp:24-30
        if draws is None or draws:
            problems.append(f"fallback draws {draws} (the capture must have none)")
    report = _read_report(case_dir)
    if report is None:
        problems.append("no readable report.json")
    else:
        particles = report.get("particles")
        if not isinstance(particles, dict) or particles.get("effective") is not True:   # src/diagnostics/bench_report.cpp:241
            problems.append("report.json particles.effective is not true")
    if frames is not None:
        count = len(list((case_dir / "linear").glob("frame-*.pfm")))
        if count != frames:
            problems.append(f"{count} linear frames, expected {frames}")
    return problems


def _validity(group, group_dir, reseed_case):
    """Raise CaptureFailed naming every `case: problem`."""
    f16_clip_check = _f16_clip_check()
    problems = []
    state = f16_clip_check.control_state(group_dir)
    a, b, names = state.get("A"), state.get("B"), state.get("seeds")
    expected = {f"{group.name}-control-{k}" for k in range(group.control_seeds)}
    seeds_ok = (type(a) is int and type(b) is int and a == b and a + b == group.control_seeds and isinstance(names, list)
                and len(set(map(str, names))) == len(names) and set(names) == expected)
    if not seeds_ok:
        problems.append(f"seeds: control-state is not the complete seed set (A {a!r}, B {b!r}, seeds {names!r}; expected the "
                        f"{group.control_seeds} names {group.name}-control-<k>, equally many per half)")
        names = []
    for name in names:
        problems.extend(f"{name}: {p}" for p in case_problems(group_dir / name))
    (candidate_case,) = group.candidates
    for name in (candidate_case, reseed_case):
        problems.extend(f"{name}: {p}" for p in case_problems(group_dir / name, frames=group.frames))
    if problems:
        raise f16_clip_check.CaptureFailed("; ".join(problems))


def _failed_checks(result):
    return sorted(f"{roi}.{check}" for roi, row in result["rois"].items() for check, ok in row["checks"].items() if not ok)


def judge_particles(folder, group=None):
    """The result dict for the clip runner's out `folder`; NEVER raises (an invalid run is `pass` false with `invalid` true)."""
    try:
        f16_clip_check = _f16_clip_check()
        folder = pathlib.Path(folder)
        group = group or f16_clip_check.CLIP_GROUPS[f16_clip_check.PARTICLES_GROUP]
        roi = f16_clip_check.PARTICLES_LIT_ROI
        group_dir = folder / group.name
        _validity(group, group_dir, f16_clip_check.PARTICLES_RESEED_CASE)
        entry = f16_clip_check.evaluate_group(group, folder)
        self_test = entry["control_self_test"]
        if self_test["converged"] is False:
            not_judged = {"fails_gate": False, "reason": "not judged"}
            return {"pass": False, "reason": "the converged control is not converged (self-test at a third of the gates): nothing is judged",
                    "control_self_test": self_test, "controls": {"stale-clip": dict(not_judged), "reseed": dict(not_judged)}}
        control = group_dir / group.control / "linear"
        reseed_result = f16_clip_check.evaluate(control, group_dir / f16_clip_check.PARTICLES_RESEED_CASE / "linear", group.config())
        reseed_fails = not reseed_result["rois"][roi]["checks"]["flicker"]
        (candidate_case,) = group.candidates
        candidate = entry["candidates"][candidate_case]
        state = f16_clip_check.control_state(group_dir)
        result = {"pass": candidate["passed"], "candidate": candidate, "reseed_clip": reseed_result, "control_self_test": self_test,
                  "seeds": {"A": state["A"], "B": state["B"], "names": state["seeds"]},
                  "controls": {"stale-clip": {"fails_gate": entry["negative"]["fails_gate"], "rois": entry["negative"]["rois"]},
                               "reseed": {"fails_gate": reseed_fails, roi: reseed_result["rois"][roi]}}}
        if not candidate["passed"]:
            result["reason"] = f"candidate failed {_failed_checks(candidate)}"
        return result
    except Exception as error:  # noqa: BLE001 - validity failures and every other failure are an invalid run
        return {"pass": False, "invalid": True, "reason": f"invalid run: {type(error).__name__}: {error}"}


def evaluate_particles_clip(context, name, spec, folder):
    path = pathlib.Path(context["out"]) / CLIP_OUT
    result = judge_particles(path)
    result["note"] = f"judged in {path}"
    return result


KINDS = {"particles-clip": evaluate_particles_clip}
