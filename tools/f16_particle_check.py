#!/usr/bin/env python3
"""The backend of the particle pool keys of tools/f16_keys/31b.py (`particles-pool`, ...).

  python3 -I tools/f16_particle_check.py BINARY OUTDIR RIG [--control order|seed|drop]

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_particle_check.sh while it holds the GPU lock, so this file
takes no lock.  It runs exactly ONE renderer process of the rig (the particle self-check `--debug-particles N` with the dump of every
check frame) and at most two `particle_resim_cli` runs (the CPU re-simulation next to the engine binary), and judges the `PARTICLES`
lines of the log, the report fields and the dumps against the CLI's pools, byte for byte (gate PAR-1, threshold ulp 0).

  RIG      pool | late | pause | overflow | apple9 | rt | async | transients | no-emitter
  control  order | seed | drop (rig pool only): the engine's own corrupt switch must make a check FAIL in the field it breaks (the gate
           is "failed" = exit 1, which is what the runner requires of a control)

Exit status: 0 gate met, 1 gate failed, 2 usage (wrong arguments, unknown rig or control, a control with another rig than pool, no
`particle_resim_cli` next to BINARY, a tolerance other than zero in the threshold file), 3 invalid run (timeout, signal, a return code
or EXIT line that disagrees, fallback pipelines, no report, a malformed line, forced Apple9 or overflow not effective, a control that
failed in another field, a CLI run that failed, any exception of the backend).  For the verdicts 0, 1 and 3 the backend writes
OUTDIR/summary.json (the runner refuses exit 0 without it).
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_run import EXIT_FAILED, EXIT_MET, InvalidRun, run_tool  # noqa: E402
import f16_check  # noqa: E402
from particle_run import (check_rig, cli_path, field_failed, invalid_reason, parse_particles, run_cli, run_renderer,  # noqa: E402
                          scene_command)

TIMEOUT_SECONDS = 200  # with two CLI runs of 30 s it stays below the runner's 300 s: a hung renderer is never orphaned by it
USAGE = "usage: f16_particle_check.py BINARY OUTDIR RIG [--control order|seed|drop]"

POOL_RIG = {"scene": "particles-pool", "frames": 600, "warmup": 0, "interval": 600, "tokens": [], "cli": "particles-pool",
            "expected": [599], "steps": "fixed"}
CONTROLS = {"order": "order", "seed": "state", "drop": "drops"}  # control -> the field its check lines must mark FAIL
RIGS = {
    "pool": dict(POOL_RIG, controls=tuple(CONTROLS)),
    "late": dict(POOL_RIG, scene="particles-pool-late", frames=472, warmup=128, cli="particles-pool-late", steps="free"),
    "pause": dict(POOL_RIG, scene="particles-pool/pause=1", frames=630, interval=1, expected=list(range(630)), steps="pause"),
    "overflow": dict(POOL_RIG, tokens=["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]),
    "apple9": dict(POOL_RIG, tokens=["--force-family", "apple9"]),
    "rt": dict(POOL_RIG, tokens=["--rt", "on"]),
    "async": dict(POOL_RIG, tokens=["--debug-async-compute"]),
    "transients": dict(POOL_RIG, tokens=["--debug-graph-transients"]),
    "no-emitter": dict(POOL_RIG, scene="particles-budget/bg=1", frames=8, interval=None, cli=None, expected=[], steps="none"),
}
PAUSE_RESUME_STEP = 400  # frames 399-429 hold step 400 (the pause window of `particles-pool/pause=1`)
FIXED_STEP = 600  # the step index at frame 599 of the pool scene
SIX = ("step", "alive", "capacity", "spawned", "dropped", "died")


def build_command(binary, outdir, rig, control=None):
    """The rig tokens replace an option in place or are appended."""
    spec, out = RIGS[rig], pathlib.Path(outdir)
    command = scene_command(binary, spec["scene"], spec["frames"], spec["warmup"]) + ["--particle-capacity", "4096"]
    if spec["interval"]:  # without emitters no check can run, and a requested check that never runs fails the run
        command += ["--debug-particles", str(spec["interval"]), "--debug-particles-dump", str(out / "dump")]
    command = f16_check.replace_options(command, spec["tokens"])
    if control:
        command += ["--debug-particles-corrupt", control]
    return command + ["--report", str(out / "report.json")]


def pause_step(frame):
    """The step index at a check frame of the pause rig: `f + 1` before the pause, 400 inside it, `f - 29` after it."""
    if frame < PAUSE_RESUME_STEP:
        return frame + 1
    return PAUSE_RESUME_STEP if frame < PAUSE_RESUME_STEP + 30 else frame - 29


def step_ok(rig, frame, step):
    rule = RIGS[rig]["steps"]
    if rule == "pause":
        return step == pause_step(frame)
    if rule == "free":
        return step >= 1  # the run's own count at its last frame (the late scene starts late): never pinned
    return step == FIXED_STEP


# --- the verdicts ------------------------------------------------------------------------------------------------------------------

def control_verdict(control, checks, returncode):
    field = CONTROLS[control]
    if returncode == 1 and not any(check["fields"].get(field) == "FAIL" for check in checks):
        raise InvalidRun(f"control {control} failed, but no check line marks its field {field} FAIL: it failed for another reason")
    failing = [check["frame"] for check in checks if field_failed(check)]
    return (EXIT_FAILED, f"control {control}: the checks of the frames {failing} fail, as required") if failing else (EXIT_MET, "")


def gate_reasons(rig, checks, summaries, report):
    """Why the check lines and the report are not the rig's (the CLI and the dumps come after, see `compare`)."""
    reasons = []
    spec = RIGS[rig]
    frames = [check["frame"] for check in checks]
    if frames != spec["expected"]:
        reasons.append(f"check frames {frames[:8]}{'...' if len(frames) > 8 else ''}, expected "
                       f"{spec['expected'][:8]}{'...' if len(spec['expected']) > 8 else ''}")
    for check in checks:
        if field_failed(check):
            bad = [name for name, value in check["fields"].items() if value == "FAIL"]
            reasons.append(f"frame {check['frame']}: {check['verdict']} (fields {bad})")
            break
    for check in checks:
        if not step_ok(rig, check["frame"], check["step"]):
            reasons.append(f"frame {check['frame']}: step {check['step']} is not the step the {rig} rig must reach")
            break
    if checks:
        if len(summaries) != 1 or summaries[0] != (len(checks), 0, "PASS"):
            reasons.append(f"the summary lines {summaries}, expected exactly one `checks {len(checks)} | failures 0 | PASS`")
    elif summaries:
        reasons.append(f"summary lines {summaries} although no check ran")
    particles = report.get("particles") or {}
    last_step = checks[-1]["step"] if checks else 0
    if particles.get("checks") != len(checks):
        reasons.append(f"particles.checks is {particles.get('checks')}, expected {len(checks)}")
    if particles.get("check_failures") != 0:
        reasons.append(f"particles.check_failures is {particles.get('check_failures')}, expected 0")
    if particles.get("steps_total") != last_step:
        reasons.append(f"particles.steps_total is {particles.get('steps_total')}, expected {last_step}")
    if rig == "late" and report.get("gpu_allocations") != 0:
        reasons.append(f"gpu_allocations is {report.get('gpu_allocations')}, expected 0 (O7)")
    return reasons


# --- the CLI and the dumps ---------------------------------------------------------------------------------------------------------

def load_json(path, reasons):
    """The JSON object of `path`, or None with its reason appended."""
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        reasons.append(f"{path.name}: {type(error).__name__}: {error}")
        return None
    if not isinstance(document, dict):
        reasons.append(f"{path.name}: not a JSON object")
        return None
    return document


def compare(binary, out, rig, checks, report, summary):
    """Why the CLI's totals and pools are not the report's and the dumps'."""
    spec = RIGS[rig]
    if spec["cli"] is None:
        return []
    dump, cli_dir = out / "dump", out / "cli"
    pairs = [(checks[-1]["frame"], checks[-1]["step"])] + ([(PAUSE_RESUME_STEP - 1, PAUSE_RESUME_STEP)] if rig == "pause" else [])
    totals = []
    for _, step in pairs:
        totals.append(run_cli(binary, spec["cli"], step, cli_dir))
        summary["cli_steps"].append(step)
    reasons, compared = [], summary["dumps_compared"]
    particles = report.get("particles") or {}
    for key, name in (("capacity", "capacity"), ("alive_last", "alive"), ("spawned_total", "spawned"), ("dropped_total", "dropped")):
        if particles.get(key) != totals[0][name]:
            reasons.append(f"particles.{key} is {particles.get(key)}, the CLI at step {pairs[0][1]} has {name} {totals[0][name]}")

    documents = {}
    for check in checks:
        frame = check["frame"]
        binary_file, json_file = dump / f"pool-{frame}.bin", dump / f"pool-{frame}.json"
        if not binary_file.is_file():
            reasons.append(f"{binary_file.name} is missing")
            continue
        document = load_json(json_file, reasons)
        if document is None:
            continue
        documents[frame] = document
        if document.get("frame") != frame or document.get("step") != check["step"]:
            reasons.append(f"{json_file.name}: frame {document.get('frame')} step {document.get('step')}, "
                           f"expected frame {frame} step {check['step']}")

    for frame, step in pairs:
        cli_document = load_json(cli_dir / f"pool-s{step}.json", reasons) if frame in documents else None
        if cli_document is None:
            continue
        name = f"pool-{frame}.bin"
        compared.append(name)
        if (dump / name).read_bytes() != (cli_dir / f"pool-s{step}.bin").read_bytes():
            reasons.append(f"{name} differs from the CLI's pool-s{step}.bin")
        differing = [key for key in SIX if documents[frame].get(key) != cli_document.get(key)]
        if differing:
            reasons.append(f"pool-{frame}.json differs from the CLI's pool-s{step}.json in {differing}")
    if rig == "pause":
        reference = dump / "pool-399.bin"
        for frame in range(400, 430):
            name = f"pool-{frame}.bin"
            if frame not in documents or not reference.is_file():
                continue
            compared.append(name)
            if (dump / name).read_bytes() != reference.read_bytes():
                reasons.append(f"{name} differs from pool-399.bin: the pool changed inside the pause")
            if documents[frame].get("step") != PAUSE_RESUME_STEP:
                reasons.append(f"pool-{frame}.json: step {documents[frame].get('step')}, expected {PAUSE_RESUME_STEP}")
    return reasons


# --- the run -----------------------------------------------------------------------------------------------------------------------

def check_case(binary, rig, control):
    check_rig(RIGS, rig, control)
    if f16_check.THRESHOLDS["gates"]["par1"]["ulp"] != 0:
        raise ValueError("gates.par1.ulp is not 0: the engine compares bit for bit, no code applies a tolerance")
    if RIGS[rig]["cli"] is not None and not cli_path(binary).is_file():
        raise ValueError(f"no particle_resim_cli next to {binary}")


def run_rig(binary, outdir, rig, control, summary):
    out, spec = pathlib.Path(outdir), RIGS[rig]
    summary.update({"returncode": None, "check_frames": [], "check_steps": [], "failed_fields": [], "summary_line": False, "steps_total": None,
                    "cli_steps": [], "dumps_compared": [], "threshold_ulp": f16_check.THRESHOLDS["gates"]["par1"]["ulp"]})
    run = run_renderer(build_command(binary, out, rig, control), out, TIMEOUT_SECONDS)
    checks, summaries, _ = parse_particles(run.text)
    summary.update({"returncode": run.returncode, "check_frames": [check["frame"] for check in checks],
                    "check_steps": [check["step"] for check in checks],
                    "failed_fields": [[name for name, value in check["fields"].items() if value == "FAIL"] for check in checks],
                    "summary_line": len(summaries) == 1, "steps_total": run.particles("steps_total")})
    problem = invalid_reason(run, TIMEOUT_SECONDS, rig == "apple9", spec["frames"] + spec["warmup"] if rig == "overflow" else None)
    if problem:
        raise InvalidRun(problem)
    if control:
        return control_verdict(control, checks, run.returncode)
    reasons = gate_reasons(rig, checks, summaries, run.report) or compare(binary, out, rig, checks, run.report, summary)
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def main(argv=None):
    return run_tool(argv, usage=USAGE, label="particle-check rig", check=check_case, run=run_rig)


if __name__ == "__main__":
    sys.exit(main())
