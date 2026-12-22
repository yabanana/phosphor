#!/usr/bin/env python3
"""F16 ticket 31b (runner side, brief 31c): the backend of the particle pool keys of tools/f16_keys/31b.py (`particles-pool`, ...).

  python3 -I tools/f16_particle_check.py BINARY OUTDIR RIG [--control order|seed|drop]

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_particle_check.sh while it holds the GPU lock, so this file
takes no lock.  It runs exactly ONE renderer process of the rig (the particle self-check `--debug-particles N` with the dump of every
check frame) and at most two `particle_resim_cli` runs (the CPU re-simulation next to the engine binary), and judges the `PARTICLES`
lines of the log, the report fields of ticket 03 and the dumps against the CLI's pools, byte for byte (gate PAR-1, threshold ulp 0).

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
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 200  # 200 + 2 x CLI_TIMEOUT_SECONDS stays below the runner's 300 s: a hung renderer is never orphaned by it
CLI_TIMEOUT_SECONDS = 30
USAGE = "usage: f16_particle_check.py BINARY OUTDIR RIG [--control order|seed|drop]"

POOL_RIG = {"scene": "particles-pool", "frames": 600, "warmup": 0, "interval": 600, "tokens": [], "cli": "particles-pool",
            "expected": [599], "steps": "fixed"}
RIGS = {
    "pool": POOL_RIG,
    "late": dict(POOL_RIG, scene="particles-pool-late", frames=472, warmup=128, cli="particles-pool-late", steps="free"),
    "pause": dict(POOL_RIG, scene="particles-pool/pause=1", frames=630, interval=1, expected=list(range(630)), steps="pause"),
    "overflow": dict(POOL_RIG, tokens=["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]),
    "apple9": dict(POOL_RIG, tokens=["--force-family", "apple9"]),
    "rt": dict(POOL_RIG, tokens=["--rt", "on"]),
    "async": dict(POOL_RIG, tokens=["--debug-async-compute"]),
    "transients": dict(POOL_RIG, tokens=["--debug-graph-transients"]),
    "no-emitter": dict(POOL_RIG, scene="particles-budget/bg=1", frames=8, interval=None, cli=None, expected=[], steps="none"),
}
CONTROLS = {"order": "order", "seed": "state", "drop": "drops"}  # control -> the field its check lines must mark FAIL
REQUIRED_FIELDS = ("count", "order", "drops", "state")
PAUSE_RESUME_STEP = 400  # frames 399-429 hold step 400 (the pause window of `particles-pool/pause=1`)
FIXED_STEP = 600  # the step index at frame 599 of the pool scene
SIX = ("step", "alive", "capacity", "spawned", "dropped", "died")

CHECK_HEAD = re.compile(r"^PARTICLES frame (\d+) step (\d+)$")
SUMMARY_LINE = re.compile(r"^PARTICLES checks (\d+) \| failures (\d+) \| (PASS|FAIL)$")
FIELD = re.compile(r"^([a-z]+) (ok|FAIL)\b")
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
TOTALS = re.compile(r"^TOTALS steps (\d+) capacity (\d+) alive (\d+) spawned (\d+) dropped (\d+) died (\d+)$", re.M)


def fixture(binary, outdir, rig):
    """The command of the ticket, in its order (the rig tokens replace an option in place or are appended)."""
    spec = RIGS[rig]
    command = [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", spec["scene"], "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720",
            "--frames", str(spec["frames"]), "--warmup", str(spec["warmup"]), "--fixed-timestep", "--no-ui", "--no-vsync",
            "--no-gpu-timing", "--pipeline-sync", "--transparency", "on", "--particle-capacity", "4096"]
    if spec["interval"]:  # without emitters no check can run, and a requested check that never runs fails the run
        command += ["--debug-particles", str(spec["interval"]), "--debug-particles-dump", str(pathlib.Path(outdir) / "dump")]
    return command


def build_command(binary, outdir, rig, control=None):
    command = f16_check.replace_options(fixture(binary, outdir, rig), RIGS[rig]["tokens"])
    if control:
        command += ["--debug-particles-corrupt", control]
    return command + ["--report", str(pathlib.Path(outdir) / "report.json")]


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


# --- the log -----------------------------------------------------------------------------------------------------------------------

def parse_check(line):
    """A check line as {frame, step, fields, verdict}, or None when it is malformed (every field `<name> ok|FAIL`, all four present)."""
    parts = line.split(" | ")
    head = CHECK_HEAD.match(parts[0]) if len(parts) >= 3 else None
    verdict = parts[-1].strip()
    if head is None or verdict not in ("PASS", "FAIL"):
        return None
    fields = {}
    for part in parts[1:-1]:
        match = FIELD.match(part)
        if match is None:
            return None
        fields[match.group(1)] = match.group(2)
    if any(name not in fields for name in REQUIRED_FIELDS):
        return None
    return {"frame": int(head.group(1)), "step": int(head.group(2)), "fields": fields, "verdict": verdict}


def parse_particles(text):
    """(check lines, summary lines as (checks, failures, verdict), malformed lines): every line that starts with PARTICLES is one of them."""
    checks, summaries, malformed = [], [], []
    for line in text.splitlines():
        if not line.startswith("PARTICLES"):
            continue
        line = line.rstrip()
        summary = SUMMARY_LINE.match(line)
        if summary:
            summaries.append((int(summary.group(1)), int(summary.group(2)), summary.group(3)))
            continue
        check = parse_check(line)
        if check is None:
            malformed.append(line)
        else:
            checks.append(check)
    return checks, summaries, malformed


def field_failed(check):
    return check["verdict"] == "FAIL" or any(value == "FAIL" for value in check["fields"].values())


def read_report_file(outdir):
    try:
        return f16_check.read_report(outdir)
    except (OSError, ValueError):
        return None


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def judge(rig, control, returncode, text, report, parsed):
    """(verdict, reason): the decision on the log and the report of one renderer run (the CLI and the dumps come after, see `compare`)."""
    checks, summaries, malformed = parsed
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in text.splitlines()) if m]
    if returncode is None:
        return EXIT_INVALID, f"the renderer timed out after {TIMEOUT_SECONDS} s"
    if returncode < 0 or returncode > 1:
        return EXIT_INVALID, f"return code {returncode}"
    if not exit_lines or int(exit_lines[-1]) != returncode:
        return EXIT_INVALID, f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}"
    draws = f16_check.fallback_draws(text)
    if draws is None or draws > 0:
        return EXIT_INVALID, f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines"
    if report is None:
        return EXIT_INVALID, "no readable report.json"
    if malformed:
        return EXIT_INVALID, f"malformed PARTICLES line: {malformed[0][:120]}"
    if rig == "apple9":
        effective = str(((report.get("hardware") or {}).get("effective_capabilities", ""))).lower()
        if "apple9" not in effective:
            return EXIT_INVALID, "hardware.effective_capabilities is not apple9"
    verdict_fail = any(check["verdict"] == "FAIL" for check in checks)
    if rig == "overflow":
        without = "\n".join(line for line in text.splitlines() if not line.startswith("PARTICLES"))
        spec = RIGS[rig]
        problems = f16_check.overflow_problems(returncode, without, report, spec["frames"] + spec["warmup"])
        if problems:
            return EXIT_INVALID, "forced overflow: " + "; ".join(problems)
    elif returncode == 1 and not verdict_fail:
        return EXIT_INVALID, "exit 1 without a PARTICLES ... | FAIL line"
    if returncode == 0 and (verdict_fail or any(failures > 0 or verdict == "FAIL" for _, failures, verdict in summaries)):
        return EXIT_INVALID, "exit 0 although a PARTICLES line reports FAIL"
    if control is not None:
        field = CONTROLS[control]
        if returncode == 1 and not any(check["fields"].get(field) == "FAIL" for check in checks):
            return EXIT_INVALID, f"control {control} failed, but no check line marks its field {field} FAIL: it failed for another reason"
        failing = [check["frame"] for check in checks if field_failed(check)]
        return (EXIT_FAILED, f"control {control}: the checks of the frames {failing} fail, as required") if failing else (EXIT_MET, "")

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
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


# --- the CLI and the dumps ---------------------------------------------------------------------------------------------------------

def cli_path(binary):
    return pathlib.Path(binary).parent / "particle_resim_cli"


def run_cli(binary, scene, steps, cli_dir):
    """(totals dict, None) of one `particle_resim_cli --dump` run, or (None, reason): an invalid run."""
    cli_dir.mkdir(parents=True, exist_ok=True)
    command = [str(cli_path(binary)), "--scenario", scene, "--steps", str(steps), "--dump", str(cli_dir)]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=CLI_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        return None, f"particle_resim_cli --steps {steps} timed out after {CLI_TIMEOUT_SECONDS} s"
    except OSError as error:
        return None, f"particle_resim_cli did not run ({type(error).__name__}: {error})"
    if done.returncode != 0:
        return None, f"particle_resim_cli --steps {steps} exited {done.returncode}: {done.stderr.strip()[:200]}"
    match = TOTALS.search(done.stdout)
    if not match:
        return None, f"particle_resim_cli --steps {steps} printed no TOTALS line"
    values = dict(zip(("steps", "capacity", "alive", "spawned", "dropped", "died"), (int(v) for v in match.groups())))
    if values["steps"] != steps:
        return None, f"particle_resim_cli printed TOTALS for step {values['steps']}, asked for {steps}"
    return values, None


def load_json(path):
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return None, f"{path.name}: {type(error).__name__}: {error}"
    return (document, None) if isinstance(document, dict) else (None, f"{path.name}: not a JSON object")


def six_keys_differ(document, reference):
    return [key for key in SIX if document.get(key) != reference.get(key)]


def compare(binary, outdir, rig, parsed, report):
    """(verdict, reason, cli steps, compared dump names): the CLI totals against the report (G6) and the dumps (G7) of a gate run."""
    spec = RIGS[rig]
    dump = pathlib.Path(outdir) / "dump"
    checks = parsed[0]
    if spec["cli"] is None:
        return EXIT_MET, "", [], []
    last = checks[-1]["step"]
    cli_dir = pathlib.Path(outdir) / "cli"
    steps = [last] + ([PAUSE_RESUME_STEP] if rig == "pause" else [])
    totals = {}
    for step in steps:
        values, why = run_cli(binary, spec["cli"], step, cli_dir)
        if values is None:
            return EXIT_INVALID, why, list(totals), []
        totals[step] = values
    reasons, compared = [], []
    particles = report.get("particles") or {}
    for key, name in (("capacity", "capacity"), ("alive_last", "alive"), ("spawned_total", "spawned"), ("dropped_total", "dropped")):
        if particles.get(key) != totals[last][name]:
            reasons.append(f"particles.{key} is {particles.get(key)}, the CLI at step {last} has {name} {totals[last][name]}")

    documents = {}
    for check in checks:
        frame = check["frame"]
        binary_file, json_file = dump / f"pool-{frame}.bin", dump / f"pool-{frame}.json"
        if not binary_file.is_file():
            reasons.append(f"{binary_file.name} is missing")
            continue
        document, why = load_json(json_file)
        if document is None:
            reasons.append(why)
            continue
        documents[frame] = document
        if document.get("frame") != frame or document.get("step") != check["step"]:
            reasons.append(f"{json_file.name}: frame {document.get('frame')} step {document.get('step')}, "
                           f"expected frame {frame} step {check['step']}")

    def against_cli(frame, step):
        name = f"pool-{frame}.bin"
        document = documents.get(frame)
        if document is None:
            return
        cli_document, why = load_json(cli_dir / f"pool-s{step}.json")
        if cli_document is None:
            reasons.append(why)
            return
        compared.append(name)
        if (dump / name).read_bytes() != (cli_dir / f"pool-s{step}.bin").read_bytes():
            reasons.append(f"{name} differs from the CLI's pool-s{step}.bin")
        differing = six_keys_differ(document, cli_document)
        if differing:
            reasons.append(f"pool-{frame}.json differs from the CLI's pool-s{step}.json in {differing}")

    against_cli(checks[-1]["frame"], last)
    if rig == "pause":
        against_cli(399, PAUSE_RESUME_STEP)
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
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons), steps, compared


# --- the run -----------------------------------------------------------------------------------------------------------------------

def parse_arguments(argv):
    """(binary, outdir, rig, control) or an error text."""
    arguments = list(argv)
    control = None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            return "--control needs a value"
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 3:
        return "expected BINARY OUTDIR RIG"
    binary, outdir, rig = arguments
    if rig not in RIGS:
        return f"unknown rig {rig!r} (one of {', '.join(RIGS)})"
    if control is not None and control not in CONTROLS:
        return f"unknown control {control!r} (one of {', '.join(CONTROLS)})"
    if control is not None and rig != "pool":
        return "the controls are defined for the rig pool only"
    return binary, outdir, rig, control


def summary_of(rig, control, verdict, returncode, parsed, report, cli_steps, compared, reason):
    checks, summaries, _ = parsed
    return {
        "rig": rig,
        "control": control,
        "exit": verdict,
        "returncode": returncode,
        "check_frames": [check["frame"] for check in checks],
        "check_steps": [check["step"] for check in checks],
        "failed_fields": [[name for name, value in check["fields"].items() if value == "FAIL"] for check in checks],
        "summary_line": len(summaries) == 1,
        "steps_total": ((report or {}).get("particles") or {}).get("steps_total"),
        "cli_steps": cli_steps,
        "dumps_compared": compared,
        "threshold_ulp": f16_check.THRESHOLDS["gates"]["par1"]["ulp"],
        "reason": reason,
    }


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    if f16_check.THRESHOLDS["gates"]["par1"]["ulp"] != 0:
        print(f"{USAGE}\nerror: gates.par1.ulp is not 0: the engine compares bit for bit, no code applies a tolerance", file=sys.stderr)
        return EXIT_USAGE
    if RIGS[rig]["cli"] is not None and not cli_path(binary).is_file():
        print(f"{USAGE}\nerror: no particle_resim_cli next to {binary}", file=sys.stderr)
        return EXIT_USAGE
    try:
        return run(binary, pathlib.Path(outdir), rig, control)
    except Exception as error:  # a crash of the backend is an invalid run (3), never a failed gate (1)
        reason = f"{type(error).__name__}: {error}"
        print(f"particle-check rig {rig}: backend crashed: {reason}", file=sys.stderr)
        try:
            pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
            write_summary(outdir, summary_of(rig, control, EXIT_INVALID, None, ([], [], []), None, [], [], reason))
        except Exception as write_error:  # the exit status still says invalid; the runner then refuses the missing summary too
            print(f"particle-check: cannot write summary.json: {type(write_error).__name__}: {write_error}", file=sys.stderr)
        return EXIT_INVALID


def run(binary, outdir, rig, control):
    """One renderer process and its verdict; any exception is turned into an invalid run by main."""
    outdir.mkdir(parents=True, exist_ok=True)
    command = build_command(binary, outdir, rig, control)
    log = outdir / "engine.log"
    returncode = None
    with log.open("wb") as output:
        try:
            returncode = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS, check=False).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    text = log.read_text(errors="replace")
    report = read_report_file(outdir)
    parsed = parse_particles(text)
    verdict, reason = judge(rig, control, returncode, text, report, parsed)
    cli_steps, compared = [], []
    if verdict == EXIT_MET and control is None:
        verdict, reason, cli_steps, compared = compare(binary, outdir, rig, parsed, report)
    write_summary(outdir, summary_of(rig, control, verdict, returncode, parsed, report, cli_steps, compared, reason))
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"particle-check rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
