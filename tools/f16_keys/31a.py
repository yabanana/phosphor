"""F16 ticket 31a: the particle pool keys of tools/f16_check.py (schema: tools/f16_keys/04.py).

Six COUNT keys compare the particle counts the engine reports (`particles.capacity`, `alive_last`, `spawned_total`, `dropped_total` at the
last frame) to the CPU re-simulation of the same script at the same step index (`build/<preset>/particle_resim_cli --scenario <scene>
--steps <particles.steps_total>`: ticket 30's ParticleResim, noise 0, no modelled approximation).  Their negative control `seed-plus-one`
runs the CLI with emitter 0's seed + 1 and must differ from the report in (alive, dropped): the comparison can fail.  The ticket's
`particles-pool@counts-overflow` and `@counts-apple9` are 04's global switches on the base key, `--variant overflow --only
particles-pool@counts` and `--family apple9 --only particles-pool@counts` (folders `...@overflow`, `...@apple9`).  Three SUPPORT keys
capture the particles-budget rigs (timing and report only, no gate).

Kinds: `particle-counts` (the count comparison above), `particle-counts-held` (the same, and the run must have held at least one frame:
`particles.deferred_frames_total > 0`, the late scene without `--pipeline-sync`).  A `particles-pool-late` scene also needs
`gpu_allocations == 0` (O7: the allocation lands in the warm-up).  The key option `omit` (tools/f16_check.py) removes options of the
capture command (`--pipeline-sync` for the held-frame key).  The held-frame key captures its last frame (599, closure attempt 7, WP EXCL):
without --pipeline-sync its first frames draw with the generic pipeline by design (F3), and f16_check judges the fallback draws from the
first captured frame or the warm-up (process_fallback_draws, report pipelines.lastFallbackFrame).  Captured at frame 7, the --validate
run (slower compiles under shader validation) drew fallbacks until frame 12, so its captured frame was not the engine's (device run,
2026-12-06); the counts the key judges are the report's and do not depend on the capture frame.

No number appears in KEYS (thresholds live in tools/f16_thresholds.json; these keys compare exact counts and have none).
"""

import json
import pathlib
import re
import subprocess

CLI_TIMEOUT = 300
TOTALS = re.compile(r"^TOTALS steps (\d+) capacity (\d+) alive (\d+) spawned (\d+) dropped (\d+) died (\d+)$", re.M)

# f16-keys begin
KEYS = {
    "particles-pool@counts": {"gate": None, "kind": "particle-counts", "owner": "31a", "threshold": None, "controls": ["seed-plus-one"], "scene": "particles-pool", "gated": True, "extra": ["--frames", "600", "--particle-capacity", "4096"]},
    "particles-pool@counts-rt": {"gate": None, "kind": "particle-counts", "owner": "31a", "threshold": None, "controls": ["seed-plus-one"], "scene": "particles-pool", "gated": True, "extra": ["--frames", "600", "--particle-capacity", "4096", "--rt", "on"]},
    "particles-pool@counts-async": {"gate": None, "kind": "particle-counts", "owner": "31a", "threshold": None, "controls": ["seed-plus-one"], "scene": "particles-pool", "gated": True, "extra": ["--frames", "600", "--particle-capacity", "4096", "--debug-async-compute"]},
    "particles-pool@counts-transients": {"gate": None, "kind": "particle-counts", "owner": "31a", "threshold": None, "controls": ["seed-plus-one"], "scene": "particles-pool", "gated": True, "extra": ["--frames", "600", "--particle-capacity", "4096", "--debug-graph-transients"]},
    "particles-pool-late@counts": {"gate": None, "kind": "particle-counts", "owner": "31a", "threshold": None, "controls": ["seed-plus-one"], "scene": "particles-pool-late", "gated": True, "extra": ["--warmup", "128", "--frames", "472", "--particle-capacity", "4096"]},
    "particles-pool-late@async-compile": {"gate": None, "kind": "particle-counts-held", "owner": "31a", "threshold": None, "controls": ["seed-plus-one"], "scene": "particles-pool-late", "gated": True, "extra": ["--warmup", "128", "--frames", "472", "--particle-capacity", "4096", "--capture-linear-frame", "599", "--export-reference-frame", "599"], "omit": ["--pipeline-sync"]},
    "particles-budget": {"gate": None, "kind": "support", "owner": "31a", "threshold": None, "controls": [], "scene": "particles-budget", "gated": False, "extra": ["--resolution", "1920x1080"]},
    "particles-budget/bg=1": {"gate": None, "kind": "support", "owner": "31a", "threshold": None, "controls": [], "scene": "particles-budget/bg=1", "gated": False, "extra": ["--resolution", "1920x1080"]},
    "particles-budget/n=1048576": {"gate": None, "kind": "support", "owner": "31a", "threshold": None, "controls": [], "scene": "particles-budget/n=1048576", "gated": False, "extra": ["--resolution", "1920x1080", "--particle-capacity", "1048576"]},
}
# f16-keys end

ACTIVATES = ["particles-pool@counts", "particles-pool@counts-rt", "particles-pool@counts-async", "particles-pool@counts-transients",
             "particles-pool-late@counts", "particles-pool-late@async-compile"]


def run_cli(context, scene, steps, seed_offset):
    """(totals dict, None) of `particle_resim_cli` next to the engine binary, or (None, reason)."""
    cli = pathlib.Path(context["binary"]).parent / "particle_resim_cli"
    command = [str(cli), "--scenario", scene, "--steps", str(steps), "--seed-offset", str(seed_offset)]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=CLI_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, f"particle_resim_cli did not run ({type(error).__name__}: {error})"
    if done.returncode != 0:
        return None, f"particle_resim_cli exited {done.returncode}: {done.stderr.strip()[:200]}"
    match = TOTALS.search(done.stdout)
    if not match:
        return None, "particle_resim_cli printed no TOTALS line"
    keys = ("steps", "capacity", "alive", "spawned", "dropped", "died")
    return dict(zip(keys, (int(v) for v in match.groups()))), None


def _evaluate(context, name, spec, folder, held):
    path = pathlib.Path(folder) / "report.json"
    if not path.is_file():
        return {"pass": False, "reason": f"no report.json in {folder}"}
    try:
        report = json.loads(path.read_text())
    except ValueError as error:
        return {"pass": False, "reason": f"report.json is not JSON: {error}"}
    particles = report.get("particles") or {}
    steps = particles.get("steps_total")
    if not particles.get("effective"):
        return {"pass": False, "reason": "particles.effective is false"}
    if not isinstance(steps, int) or steps <= 0:
        return {"pass": False, "reason": f"particles.steps_total is {steps!r}: no step was executed"}
    scene = spec["scene"]
    cpu, reason = run_cli(context, scene, steps, 0)
    if cpu is None:
        return {"pass": False, "reason": reason}
    reported = {"capacity": particles.get("capacity"), "alive": particles.get("alive_last"), "spawned": particles.get("spawned_total"),
                "dropped": particles.get("dropped_total")}
    expected = {key: cpu[key] for key in reported}
    problems = [f"{key}: report {reported[key]!r}, cpu {expected[key]!r}" for key in reported if reported[key] != expected[key]]
    if held and not (particles.get("deferred_frames_total") or 0) > 0:
        problems.append("particles.deferred_frames_total is 0: the run held no frame")
    if scene.split("/")[0] == "particles-pool-late" and report.get("gpu_allocations") != 0:
        problems.append(f"gpu_allocations is {report.get('gpu_allocations')!r}, expected 0 (O7)")
    result = {"pass": not problems, "steps": steps, "report": reported, "cpu": expected}
    if problems:
        result["reason"] = "; ".join(problems)
    # Control seed-plus-one: the CLI with emitter 0's seed + 1 must differ from the report in (alive, dropped).
    other, reason = run_cli(context, scene, steps, 1)
    if other is None:
        result["controls"] = {"seed-plus-one": {"fails_gate": False, "reason": reason}}
    else:
        differs = (other["alive"], other["dropped"]) != (reported["alive"], reported["dropped"])
        result["controls"] = {"seed-plus-one": {"fails_gate": differs}}
    return result


def evaluate_counts(context, name, spec, folder):
    return _evaluate(context, name, spec, folder, held=False)


def evaluate_counts_held(context, name, spec, folder):
    return _evaluate(context, name, spec, folder, held=True)


KINDS = {"particle-counts": evaluate_counts, "particle-counts-held": evaluate_counts_held}
