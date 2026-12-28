"""What the particle device checks share: the renderer command they start from, the PARTICLES lines of a log, one renderer process and the
rules that make it evidence, and the CLI that replays the simulation.

Standard library only: three of the checks run on the plain interpreter.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import time
import typing

import f16_check
from capture_run import InvalidRun, bit_differs, exit_line_problem, read_report_file, start_renderer

CLI_TIMEOUT_SECONDS = 30

CHECK_HEAD = re.compile(r"^PARTICLES frame (\d+) step (\d+)$")
SUMMARY_LINE = re.compile(r"^PARTICLES checks (\d+) \| failures (\d+) \| (PASS|FAIL)$")
FIELD = re.compile(r"^([a-z]+) (ok|FAIL)\b")
SORT = re.compile(r"^sort (ok|FAIL) \((?:(\d+) of (\d+), first (\d+))?(?:; )?(?:bounds gpu (\d+) (\d+) cpu (\d+) (\d+))?(?:; )?"
                  r"(?:slices (\d+), control (\d+)|identity)\)$")
SKIPPED = re.compile(r"^state ok \((\d+) skipped: depth collision\)")
REQUIRED_FIELDS = ("count", "order", "drops", "state")
TOTALS = re.compile(r"^TOTALS steps (\d+) capacity (\d+) alive (\d+) spawned (\d+) dropped (\d+) died (\d+)$", re.M)
ACTIVATION_LINE = re.compile(r"^TRANSPARENCY-ACTIVATION frame (\d+) \| allocations (\d+) \| measured ([01])$")  # renderer/blend_gate.h
GATE_LINE = re.compile(r"^TRANSPARENCY-GATE held-frames (\d+) \| applies (\d+) \| applied-absent-frames (\d+) \| uncovered-blend-frames (\d+) \| "
                       r"activation-allocations (\d+)$")


def check_rig(rigs, rig, control):
    """ValueError unless `rig` is in the table and `control` is one of its controls."""
    if rig not in rigs:
        raise ValueError(f"unknown rig {rig!r} (one of {', '.join(rigs)})")
    controls = rigs[rig].get("controls", ())
    if control is not None and control not in controls:
        raise ValueError(f"the control {control!r} is not defined for the rig {rig} (its controls: {', '.join(controls)})")


# --- the commands --------------------------------------------------------------------------------------------------------------------

def scene_command(binary, scene, frames, warmup=0, resolution="1280x720"):
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", resolution,
            "--frames", str(frames), "--warmup", str(warmup), "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing",
            "--pipeline-sync", "--transparency", "on"]


def remove_options(command, options):
    """`command` without `options` and their values (the tokens up to the next option)."""
    kept, dropping = [], False
    for token in command:
        if token.startswith("--"):
            dropping = token in options
        if not dropping:
            kept.append(token)
    return kept


# --- the log -------------------------------------------------------------------------------------------------------------------------

def parse_check(line):
    """A check line as {frame, step, fields, sort, skipped, verdict}, or None when malformed: every middle part is `<name> ok|FAIL`, the four
    required fields are present and a `sort` part has one of its forms (sort: state, identity, k, m)."""
    parts = [part.strip() for part in line.split(" | ")]
    head = CHECK_HEAD.match(parts[0]) if len(parts) >= 3 else None
    if head is None or parts[-1] not in ("PASS", "FAIL"):
        return None
    fields, sort, skipped = {}, None, 0
    for part in parts[1:-1]:
        match = FIELD.match(part)
        if match is None:
            return None
        fields[match.group(1)] = match.group(2)
        if match.group(1) == "sort":
            form = SORT.match(part)
            if form is None or sort is not None:
                return None
            identity = form.group(9) is None
            sort = {"state": form.group(1), "identity": identity,
                    "k": None if identity else int(form.group(9)), "m": None if identity else int(form.group(10))}
        note = SKIPPED.match(part)
        if note:
            skipped = int(note.group(1))
    if any(name not in fields for name in REQUIRED_FIELDS):
        return None
    return {"frame": int(head.group(1)), "step": int(head.group(2)), "fields": fields, "sort": sort, "skipped": skipped, "verdict": parts[-1]}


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


def is_count(value):
    return isinstance(value, int) and not isinstance(value, bool)


def late_facts(text):
    """(activation lines as [frame, allocations, measured], gate dict) of a late run's log; InvalidRun unless the emitters were activated."""
    activations, gates = [], []
    for line in text.splitlines():
        line = line.strip()
        match = ACTIVATION_LINE.match(line)
        if match:
            activations.append([int(value) for value in match.groups()])
        match = GATE_LINE.match(line)
        if match:
            gates.append(dict(zip(("held_frames", "applies", "applied_absent_frames", "uncovered_blend_frames", "activation_allocations"),
                                  (int(value) for value in match.groups()))))
    if not activations:
        raise InvalidRun("the late run printed no TRANSPARENCY-ACTIVATION line: the emitters were not activated at run time")
    if len(gates) != 1:
        raise InvalidRun(f"the late run printed {len(gates)} TRANSPARENCY-GATE lines, expected exactly one")
    if gates[0]["activation_allocations"] <= 0:
        raise InvalidRun("TRANSPARENCY-GATE activation-allocations is 0: the emitters were not activated at run time")
    return activations, gates[0]


# --- one renderer process ------------------------------------------------------------------------------------------------------------

class Run(typing.NamedTuple):
    returncode: typing.Optional[int]  # None: timed out
    text: str
    report: typing.Optional[dict]
    command: tuple

    def particles(self, name):
        return ((self.report or {}).get("particles") or {}).get(name)


def run_renderer(command, folder, timeout):
    """One renderer process with its log and its report in `folder`."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "engine.log"
    returncode = start_renderer(folder.name, command, log, timeout)
    return Run(returncode, log.read_text(errors="replace"), read_report_file(folder / "report.json"), tuple(command))


def fallback_problem(run):
    report, total = run.report or {}, f16_check.fallback_draws(run.text)
    if total:  # the report excuses a draw of the log only with the same total and its last frame, never with its measured window
        report = {**report, "pipelines": {**(report.get("pipelines") or {}), "measured": None}}
    draws = None if total is None else f16_check.process_fallback_draws(run.text, report, run.command)
    if draws == 0:
        return None
    return f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines"


def invalid_reason(run, timeout, apple9=False, overflow_frames=None):
    """Why a run whose PARTICLES lines may report a failure (exit 1) is not evidence, None when it is.  `overflow_frames`: the frames of a run
    that forces the meshlet overflow, which exits 1 from the meshlet check while every PARTICLES line passes."""
    checks, summaries, malformed = parse_particles(run.text)
    if run.returncode is None:
        return f"the renderer timed out after {timeout} s"
    if run.returncode not in (0, 1):
        return f"return code {run.returncode}"
    problem = exit_line_problem(run.returncode, run.text) or fallback_problem(run)
    if problem:
        return problem
    if run.report is None:
        return "no readable report.json"
    if malformed:
        return f"malformed PARTICLES line: {malformed[0][:120]}"
    if apple9 and "apple9" not in str((run.report.get("hardware") or {}).get("effective_capabilities", "")).lower():
        return "hardware.effective_capabilities is not apple9"
    failed = any(check["verdict"] == "FAIL" for check in checks)
    if overflow_frames is not None:
        without = "\n".join(line for line in run.text.splitlines() if not line.startswith("PARTICLES"))
        problems = f16_check.overflow_problems(run.returncode, without, run.report, overflow_frames)
        if problems:
            return "forced overflow: " + "; ".join(problems)
    elif run.returncode == 1 and not failed:
        return "exit 1 without a PARTICLES ... | FAIL line"
    if run.returncode == 0 and (failed or any(failures > 0 or verdict == "FAIL" for _, failures, verdict in summaries)):
        return "exit 0 although a PARTICLES line reports FAIL"
    return None


# --- a run within a budget, which must exit 0 ----------------------------------------------------------------------------------------

class Deadline:
    """The end of an invocation's budget in seconds."""

    def __init__(self, budget):
        self.budget, self.end = budget, time.monotonic() + budget

    def remaining(self, limit):
        """`limit` or the seconds left, whichever is smaller."""
        left = self.end - time.monotonic()
        if left <= 0:
            raise InvalidRun(f"the {self.budget} s budget of the invocation is exhausted")
        return min(limit, left)


def launch(command, folder, deadline, timeout, summary):
    """run_renderer within the budget; the command and its wall time are recorded in `summary`."""
    timeout = deadline.remaining(timeout)
    summary["commands"].append(command)
    started = time.monotonic()
    run = run_renderer(command, folder, timeout)
    summary["facts"]["process_seconds"].append(round(time.monotonic() - started, 3))
    return run


def process_problems(run, overflow_frames=None):
    """Why a process that must exit 0 (1 when it forces the meshlet overflow for `overflow_frames` frames) is not evidence; empty when it is."""
    expected = 0 if overflow_frames is None else 1
    if run.returncode is None:
        return ["the renderer timed out"]
    if run.returncode < 0:
        return [f"return code {run.returncode}, expected {expected} (killed by signal {-run.returncode})"]
    problems = [exit_line_problem(run.returncode, run.text),
                f"return code {run.returncode}, expected 0" if expected == 0 and run.returncode != 0 else None,
                fallback_problem(run),
                None if run.report is not None else "no readable report.json"]
    if overflow_frames is not None:
        problems += f16_check.overflow_problems(run.returncode, run.text, run.report, frames=overflow_frames)
    return [problem for problem in problems if problem]


def particles_problems(run, frame, identity=False):
    """The PARTICLES lines and the report of a run with one check, at `frame` (`--debug-particles F` checks frame F - 1); `identity`: a
    `--particle-sort off` run."""
    checks, summaries, malformed = parse_particles(run.text)
    problems = []
    if malformed:
        problems.append(f"malformed PARTICLES line: {malformed[0][:120]}")
    if len(checks) != 1:
        problems.append(f"{len(checks)} PARTICLES check lines, expected exactly one")
    for check in checks:
        if check["frame"] != frame:
            problems.append(f"the check is at frame {check['frame']}, expected frame {frame}")
        if field_failed(check):
            problems.append(f"the check at frame {check['frame']} reports FAIL")
        sort = check["sort"]
        if sort is None or sort["identity"] is not identity or sort["state"] != "ok":
            problems.append(f"the check has no sort field of the form `sort ok ({'identity' if identity else 'slices K, control M'})`")
    if summaries != [(1, 0, "PASS")]:
        problems.append(f"summary lines {summaries}, expected exactly one `PARTICLES checks 1 | failures 0 | PASS`")
    if run.report is not None:
        found = [run.particles(name) for name in ("checks", "check_failures", "sorted")]
        if found[:2] != [1, 0] or found[2] is not (not identity):
            problems.append(f"report particles.checks {found[0]!r} / check_failures {found[1]!r} / sorted {found[2]!r}, expected 1 / 0 / "
                            f"{'false' if identity else 'true'}")
    return problems


def late_particles_problems(run, frame):
    """A run that checks every frame (`--debug-particles 1`): every line must pass, the last one is `frame`, the summary counts them."""
    checks, summaries, malformed = parse_particles(run.text)
    problems = []
    if malformed:
        problems.append(f"malformed PARTICLES line: {malformed[0][:120]}")
    if not checks:
        problems.append("no PARTICLES check line")
    problems += [f"the check at frame {check['frame']} reports FAIL" for check in checks if field_failed(check)]
    if checks and checks[-1]["frame"] != frame:
        problems.append(f"the last check is at frame {checks[-1]['frame']}, expected frame {frame}")
    if summaries != [(len(checks), 0, "PASS")]:
        problems.append(f"summary lines {summaries}, expected exactly one `PARTICLES checks {len(checks)} | failures 0 | PASS`")
    if run.report is not None and [run.particles("checks"), run.particles("check_failures")] != [len(checks), 0]:
        problems.append(f"report particles.checks {run.particles('checks')!r} / check_failures {run.particles('check_failures')!r}, "
                        f"expected {len(checks)} / 0")
    return problems


def deferred_draws(run):
    return ((run.report or {}).get("transparency") or {}).get("deferred_draws")


def deferred_problems(run):
    value = deferred_draws(run)
    if value is None or (is_count(value) and value <= 0):
        return []
    return [f"transparency.deferred_draws is {value!r}: a skipped particle draw is not the engine's image"]


def missing_files(base, names):
    missing = [name for name in names if not (pathlib.Path(base) / name).is_file()]
    return [f"missing: {', '.join(missing)}"] if missing else []


def note_main_run(summary, run):
    summary["returncode"] = run.returncode
    summary["check_frames"] = [check["frame"] for check in parse_particles(run.text)[0]]
    summary["deferred_draws"] = deferred_draws(run)


def require_apple9(run):
    capabilities = ((run.report or {}).get("hardware") or {}).get("effective_capabilities")
    if capabilities != "apple9":
        raise InvalidRun(f"hardware.effective_capabilities is {capabilities!r}, expected 'apple9'")


def background_process(command, folder, deadline, timeout, summary, overflow_frames=None):
    """The `--particles off` run of a rig, or InvalidRun."""
    run = launch(command, folder, deadline, timeout, summary)
    summary["background_returncode"] = run.returncode
    problems = process_problems(run, overflow_frames)
    if run.returncode is not None and run.returncode >= 0:
        if any(line.startswith("PARTICLES") for line in run.text.splitlines()):
            problems.append("the background run printed a PARTICLES line")
        if run.particles("effective") is True:
            problems.append("particles.effective is true in the background run")
        if not (pathlib.Path(folder) / "engine.pfm").is_file():
            problems.append("missing: background/engine.pfm")
    if problems:
        raise InvalidRun("background run: " + "; ".join(problems))


# --- the CLI and the captures --------------------------------------------------------------------------------------------------------

def cli_path(binary):
    return pathlib.Path(binary).parent / "particle_resim_cli"


def run_cli(binary, scene, steps, folder, *options, timeout=CLI_TIMEOUT_SECONDS):
    """The totals {steps, capacity, alive, spawned, dropped, died} of one `particle_resim_cli --dump` run, or InvalidRun."""
    folder.mkdir(parents=True, exist_ok=True)
    command = [str(cli_path(binary)), "--scenario", scene, "--steps", str(steps), "--dump", str(folder), *options]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise InvalidRun(f"particle_resim_cli --steps {steps} timed out") from None
    except OSError as error:
        raise InvalidRun(f"particle_resim_cli did not run ({type(error).__name__}: {error})") from error
    if done.returncode != 0:
        raise InvalidRun(f"particle_resim_cli --steps {steps} exited {done.returncode}: {done.stderr.strip()[:200]}")
    match = TOTALS.search(done.stdout)
    if not match or int(match.group(1)) != steps:
        raise InvalidRun(f"particle_resim_cli --steps {steps} printed no matching TOTALS line")
    return dict(zip(("steps", "capacity", "alive", "spawned", "dropped", "died"), (int(value) for value in match.groups())))


def cli_pool_reasons(binary, scene, out, frame, deadline):
    """The reasons why the pool dumped at `frame` is not the CLI's pool at the step of that frame, and the step."""
    step = json.loads((out / "dump" / f"pool-{frame}.json").read_text())["step"]
    run_cli(binary, scene, step, out / "cli", timeout=deadline.remaining(CLI_TIMEOUT_SECONDS))
    pool = out / "cli" / f"pool-s{step}.bin"
    if not pool.is_file():
        raise InvalidRun(f"missing: cli/pool-s{step}.bin")
    if pool.read_bytes() == (out / "dump" / f"pool-{frame}.bin").read_bytes():
        return [], step
    return [f"cli/pool-s{step}.bin differs from dump/pool-{frame}.bin (the CLI's pool at the run's step)"], step


def pixels_8bit(path_a, path_b):
    """(pixels whose 8-bit value differs in any channel, pixels that differ bitwise) of two PFM captures: floor(255 clamp(v, 0, 1) + 0.5)."""
    import numpy as np

    import f16_particles_reference as ref
    a, b = ref.read_pfm(path_a), ref.read_pfm(path_b)
    if a.shape != b.shape:
        raise InvalidRun(f"the captures differ in shape: {a.shape} against {b.shape}")

    def quantise(image):
        return np.floor(np.clip(image.astype(np.float64), 0.0, 1.0) * 255.0 + 0.5)
    eight = int(np.count_nonzero(np.any(quantise(a) != quantise(b), axis=-1)))
    return eight, int(np.count_nonzero(bit_differs(a, b)))
