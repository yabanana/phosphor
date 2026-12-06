#!/usr/bin/env python3
"""F16 ticket 35a (brief 35a1): the backend of the PAR-5 keys of tools/f16_keys/35a.py.

  uv run ... python -I tools/f16_particle_light_check.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_particle_light_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock, so this file takes none.  The reference and the judges are
tools/f16_particles_reference.py (the ticket's analytic model: a lit particle shows `E_sun V / (4 pi) + Lbar`); the model's inputs come from the
fixture constants, never from the engine's dump, except on the atmosphere row (brief 35a1 R5).  RIG:
  sun | gi                  PAR-5 on the sun fixture / in the open DDGI furnace: two runs (byte-identical captures and lit dumps), the
                            `--particles off` background, gate (a) on the lit records, gate (b) on the composite, the ticket's lit-dump
                            acceptance, the furnace pre-check (reported).  Control `lit-forced-unlit`: one run and the background, the records'
                            light replaced by 1 and the reference rendered with light 1: both judges must fail (exit 1).
  sun-apple9 | gi-apple9    the same under --force-family apple9 (hardware.effective_capabilities must say apple9), no repeat; control
                            `lit-forced-unlit` as above (F16 closure attempt 7: the control also fails on the forced Apple9 path).
  sun-rt-off                the same against the declared V = 1 model.
  sun-atmosphere            the same with the sun irradiance and the environment read from the dump.
  sun-clouds                one run: valid evidence, finite lit records, particles.effective; the image is published, not judged.
  sun-overflow              the plain run and the forced-overflow run: lit, pool and order dumps byte-identical.
  sun-async | sun-transients  the plain run and the variant run: 0 px at 8 bit and a byte-identical lit dump.
  sun-late-async            (closure round, coverage gap D9) the same late run WITHOUT --pipeline-sync, so the lit kernels compile in the
                            background and the lit pass is held: particles.deferred_frames_total >= 1, no held frame draws unwritten lit
                            records (the first lit frame equals the model), gpu_allocations == 0; control pipeline-sync keeps the flag and
                            must fail the held-frame gate (deferred_frames_total 0)
  sun-late                  the lit emitter appears at run time (frame 60): activation lines, the held-frame count (published, decision D9), gpu_allocations == 0, the first lit
                            dump equal to the model, the CLI's pool at the run's step.
Every run is invalid (3), not a failed gate, when the evidence is not of the declared configuration (a PARTICLES FAIL, a return code that is not
0, fallback pipelines, a skipped particle draw, a refused dump, flags that are not the row's, a snapshot that is not the fixture).  Disagreeing
lighting words of the dump, and every judge or acceptance miss, fail the gate (1).  A control that does not discriminate exits 0 (the runner
flags it).

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks included, a failed write of summary.json
included).  Budget 270 s per invocation, 120 s per renderer process.  OUTDIR/summary.json is written for 0, 1 and 3.  The backend never creates
OUTDIR/snapshot: the engine refuses an existing export destination.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import time
import typing

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402
import f16_particles_reference as ref  # noqa: E402
import gpu_lock  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
ROW_BUDGET_SECONDS = 270  # every invocation, below the runner's 300 s (brief 35a1 R9)
ROW_PROCESS_SECONDS = 120  # every renderer process (R9)
CLI_TIMEOUT_SECONDS = 30
OVERFLOW_TOKENS = tuple(f16_check.OVERFLOW_ARGS)
SUN_FRAMES, GI_FRAMES = 120, 256
LATE_FRAMES, LATE_WARMUP = 56, 64
LATE_CHECK_FRAME = LATE_WARMUP + LATE_FRAMES - 1  # frames are numbered from the first warm-up frame (the image backend's late row, same rule)
# Closure round (coverage gap D9): the asynchronous late row.  The frame counts of tools/f16_particle_collision_check.py's late-async rig (the
# kernels of a run-time activation need real time to compile, so the run is longer than the synchronous one).
LATE_ASYNC_FRAMES, LATE_ASYNC_WARMUP = 472, 128
USAGE = "usage: f16_particle_light_check.py BINARY OUTDIR RIG [--control NAME]"

LIGHT_TOKENS = {
    "sun": ("--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "custom"),
    "gi": ("--rt", "on", "--shadows", "off", "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "8x4x8", "--gi-rays", "64",
           "--gi-probe-anchor", "0.3,2.1,0.3", "--gi-spacing", "0.6", "--reflections", "off", "--ao", "off", "--lighting-denoise", "custom"),
    "rt-off": ("--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
               "--lighting-denoise", "custom"),
}
RIGS = {
    "sun": {"kind": "lit", "scene": "particles-lit-sun", "light": "sun", "tokens": LIGHT_TOKENS["sun"], "frames": SUN_FRAMES, "repeat": True,
            "rt": True, "gi": False, "inputs": "fixture", "controls": ("lit-forced-unlit",)},
    "gi": {"kind": "lit", "scene": "particles-lit-gi", "light": "gi", "tokens": LIGHT_TOKENS["gi"], "frames": GI_FRAMES, "repeat": True,
           "rt": True, "gi": True, "inputs": "fixture", "controls": ("lit-forced-unlit",)},
    "sun-apple9": {"kind": "lit", "scene": "particles-lit-sun", "light": "sun", "tokens": LIGHT_TOKENS["sun"] + ("--force-family", "apple9"),
                   "frames": SUN_FRAMES, "apple9": True, "rt": True, "gi": False, "inputs": "fixture",
                   "controls": ("lit-forced-unlit",)},  # F16 closure attempt 7: the control on the forced Apple9 path
    "gi-apple9": {"kind": "lit", "scene": "particles-lit-gi", "light": "gi", "tokens": LIGHT_TOKENS["gi"] + ("--force-family", "apple9"),
                  "frames": GI_FRAMES, "apple9": True, "rt": True, "gi": True, "inputs": "fixture",
                  "controls": ("lit-forced-unlit",)},  # F16 closure attempt 7: the control on the forced Apple9 path
    "sun-rt-off": {"kind": "lit", "scene": "particles-lit-sun", "light": "sun", "tokens": LIGHT_TOKENS["rt-off"], "frames": SUN_FRAMES,
                   "rt": False, "gi": False, "inputs": "fixture", "controls": ()},
    "sun-atmosphere": {"kind": "lit", "scene": "particles-lit-sun", "light": "sun", "tokens": LIGHT_TOKENS["sun"] + ("--atmosphere", "on"),
                       "frames": SUN_FRAMES, "rt": True, "gi": False, "inputs": "dump", "controls": ()},
    "sun-clouds": {"kind": "lit-clean", "scene": "particles-lit-sun", "light": "sun",
                   "tokens": LIGHT_TOKENS["sun"] + ("--atmosphere", "on", "--clouds", "on"), "frames": SUN_FRAMES, "rt": True, "gi": False,
                   "controls": ()},
    "sun-overflow": {"kind": "lit-variant", "scene": "particles-lit-sun", "light": "sun", "tokens": LIGHT_TOKENS["sun"] + OVERFLOW_TOKENS,
                     "frames": SUN_FRAMES, "overflow": True, "rt": True, "gi": False, "controls": ()},
    "sun-async": {"kind": "lit-variant", "scene": "particles-lit-sun", "light": "sun", "tokens": LIGHT_TOKENS["sun"] + ("--debug-async-compute",),
                  "frames": SUN_FRAMES, "rt": True, "gi": False, "controls": ()},
    "sun-transients": {"kind": "lit-variant", "scene": "particles-lit-sun", "light": "sun",
                       "tokens": LIGHT_TOKENS["sun"] + ("--debug-graph-transients",), "frames": SUN_FRAMES, "rt": True, "gi": False,
                       "controls": ()},
    "sun-late": {"kind": "lit-late", "scene": "particles-lit-sun/late=1", "light": "sun", "tokens": LIGHT_TOKENS["sun"], "frames": LATE_FRAMES,
                 "rt": True, "gi": False, "inputs": "fixture", "controls": ()},
    "sun-late-async": {"kind": "lit-late", "scene": "particles-lit-sun/late=1", "light": "sun", "tokens": LIGHT_TOKENS["sun"], "frames": LATE_ASYNC_FRAMES,
                       "warmup": LATE_ASYNC_WARMUP, "async": True, "rt": True, "gi": False, "inputs": "fixture", "controls": ("pipeline-sync",)},
}


def late_warmup(rig):
    return RIGS[rig].get("warmup", LATE_WARMUP)


def late_frames(rig):
    return RIGS[rig]["frames"] if RIGS[rig].get("async") else LATE_FRAMES


def late_check_frame(rig):
    """The frame of the capture, the export and the last check of a late rig (frames count from the first warm-up frame)."""
    return late_warmup(rig) + late_frames(rig) - 1

TOTALS = re.compile(r"^TOTALS steps (\d+) capacity (\d+) alive (\d+) spawned (\d+) dropped (\d+) died (\d+)$", re.M)  # tools/f16_particle_image_check.py
ACTIVATION_LINE = re.compile(r"^TRANSPARENCY-ACTIVATION frame (\d+) \| allocations (\d+) \| measured ([01])$")  # blend_gate.h:78-86
GATE_LINE = re.compile(r"^TRANSPARENCY-GATE held-frames (\d+) \| applies (\d+) \| applied-absent-frames (\d+) \| uncovered-blend-frames (\d+) \| "
                       r"activation-allocations (\d+)$")  # blend_gate.h:66-76
CHECK_HEAD = re.compile(r"^PARTICLES frame (\d+) step (\d+)$")
SUMMARY_LINE = re.compile(r"^PARTICLES checks (\d+) \| failures (\d+) \| (PASS|FAIL)$")
FIELD = re.compile(r"^([a-z]+) (ok|FAIL)\b")
SORT = re.compile(r"^sort (ok|FAIL) \((?:(\d+) of (\d+), first (\d+))?(?:; )?(?:bounds gpu (\d+) (\d+) cpu (\d+) (\d+))?(?:; )?"
                  r"(?:slices (\d+), control (\d+)|identity)\)$")
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
REQUIRED_FIELDS = ("count", "order", "drops", "state")


class InvalidRun(Exception):
    """A run (or the whole invocation) that is not evidence: exit 3."""


class Result(typing.NamedTuple):
    returncode: typing.Optional[int]
    text: str
    report: typing.Optional[dict]


# --- the commands (brief 35a1 item 3; the launcher accepts them: brief 35a's doctest R5) --------------------------------------------------

def head(binary, scene, resolution, frames):  # copied from tools/f16_particle_image_check.py (33a1)
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", resolution,
            "--frames", str(frames), "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync",
            "--transparency", "on"]


def lit_command(binary, outdir, rig):
    spec, out = RIGS[rig], pathlib.Path(outdir)
    frames = spec["frames"]
    last = str(frames - 1)
    command = f16_check.replace_options(head(binary, spec["scene"], "1280x720", frames), list(spec["tokens"]))
    return command + ["--particle-capacity", "4096", "--particle-sort", "on", "--lighting-seed", "1", "--debug-particles", str(frames),
                      "--debug-particles-dump", str(out / "dump"), "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", last,
                      "--capture-linear-signal", "hdr", "--export-reference", str(out / "snapshot"), "--export-reference-frame", last,
                      "--report", str(out / "report.json")]


def lit_background_command(binary, outdir, rig):
    spec, out = RIGS[rig], pathlib.Path(outdir) / "background"
    frames = spec["frames"]
    command = f16_check.replace_options(head(binary, spec["scene"], "1280x720", frames), list(spec["tokens"]))
    return command + ["--particles", "off", "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", str(frames - 1),
                      "--capture-linear-signal", "hdr", "--report", str(out / "report.json")]


def drop_option(command, option):
    """`command` without `option` (a flag of no value: --pipeline-sync)."""
    return [token for token in command if token != option]


def late_command(binary, outdir, rig, control=None):
    """The late run: the frame count and warm-up of the ticket, a check at every frame, capture / export / last check at frame 119; keeps
    --pipeline-sync (brief 35a1 R4).  The asynchronous rig drops --pipeline-sync (closure round, D9), unless its control puts it back."""
    command = f16_check.replace_options(lit_command(binary, outdir, rig), [
        "--frames", str(late_frames(rig)), "--warmup", str(late_warmup(rig)), "--debug-particles", "1",
        "--capture-linear-frame", str(late_check_frame(rig)), "--export-reference-frame", str(late_check_frame(rig))])
    if RIGS[rig].get("async") and control != "pipeline-sync":
        command = drop_option(command, "--pipeline-sync")
    return command


def late_background_command(binary, outdir, rig):
    return f16_check.replace_options(lit_background_command(binary, outdir, rig), [
        "--frames", str(late_frames(rig)), "--warmup", str(late_warmup(rig)), "--capture-linear-frame", str(late_check_frame(rig))])


# --- the log (copied from tools/f16_particle_image_check.py) -------------------------------------------------------------------------

def parse_check(line):
    """A check line as {frame, fields, sort, verdict}, or None when malformed."""
    parts = line.split(" | ")
    head_ = CHECK_HEAD.match(parts[0]) if len(parts) >= 3 else None
    verdict = parts[-1].strip()
    if head_ is None or verdict not in ("PASS", "FAIL"):
        return None
    fields, sort = {}, None
    for part in parts[1:-1]:
        part = part.strip()
        if part.startswith("sort "):
            match = SORT.match(part)
            if match is None or sort is not None:
                return None
            identity = match.group(9) is None
            sort = {"state": match.group(1), "identity": identity,
                    "k": None if identity else int(match.group(9)), "m": None if identity else int(match.group(10))}
            fields["sort"] = match.group(1)
            continue
        match = FIELD.match(part)
        if match is None:
            return None
        fields[match.group(1)] = match.group(2)
    if any(name not in fields for name in REQUIRED_FIELDS):
        return None
    return {"frame": int(head_.group(1)), "fields": fields, "sort": sort, "verdict": verdict}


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


# --- one renderer process ------------------------------------------------------------------------------------------------------------

def read_report_file(folder):
    try:
        document = f16_check.read_report(folder)
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def run_renderer(command, folder, deadline, timeout):
    """One renderer process into `folder`: refused when another GPU process runs or the budget is spent."""
    folder = pathlib.Path(folder)
    busy = gpu_lock.running_gpu_processes()
    if busy:
        raise InvalidRun(f"another GPU process is running ({', '.join(busy)})")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise InvalidRun(f"the {getattr(deadline, 'budget', ROW_BUDGET_SECONDS)} s budget of the invocation is exhausted")
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "engine.log"
    returncode = None
    with log.open("wb") as output:
        try:
            returncode = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=min(timeout, remaining),
                                        check=False).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    return Result(returncode, log.read_text(errors="replace"), read_report_file(folder))


def exit_line_problems(result):
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in result.text.splitlines()) if m]
    if not exit_lines or int(exit_lines[-1]) != result.returncode:
        return [f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {result.returncode}"]
    return []


def process_problems(result):
    """Why a renderer process is not valid evidence (empty list = valid)."""
    if result.returncode is None:
        return ["the renderer timed out"]
    if result.returncode < 0:
        return [f"return code {result.returncode}, expected 0 (killed by signal {-result.returncode})"]
    problems = exit_line_problems(result)
    if result.returncode != 0:
        problems.append(f"return code {result.returncode}, expected 0")
    draws = f16_check.fallback_draws(result.text)
    if draws is None or draws > 0:
        problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if result.report is None:
        problems.append("no readable report.json")
    return problems


def overflow_run_problems(result, frames):
    """A forced-overflow process (exit 1 by design): process_problems' rules except the return code, plus f16_check.overflow_problems."""
    if result.returncode is None:
        return ["the renderer timed out"]
    if result.returncode < 0:
        return [f"return code {result.returncode}, expected 1 (killed by signal {-result.returncode})"]
    problems = exit_line_problems(result)
    draws = f16_check.fallback_draws(result.text)
    if draws is None or draws > 0:
        problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if result.report is None:
        problems.append("no readable report.json")
    return problems + f16_check.overflow_problems(result.returncode, result.text, result.report, frames=frames)


def particles_problems(result, parsed, frame):
    """The PARTICLES lines and the particles object of the report of a run with ONE check (`--debug-particles F` checks frame F - 1)."""
    checks, summaries, malformed = parsed
    problems = []
    if malformed:
        problems.append(f"malformed PARTICLES line: {malformed[0][:120]}")
    if len(checks) != 1:
        problems.append(f"{len(checks)} PARTICLES check lines, expected exactly one")
    for line in checks:
        if line["frame"] != frame:
            problems.append(f"the check is at frame {line['frame']}, expected frame {frame}")
        if field_failed(line):
            problems.append(f"the check at frame {line['frame']} reports FAIL")
        sort = line["sort"]
        if sort is None or sort["identity"] or sort["state"] != "ok":
            problems.append("the check has no sort field of the form `sort ok (slices K, control M)`")
    if summaries != [(1, 0, "PASS")]:
        problems.append(f"summary lines {summaries}, expected exactly one `PARTICLES checks 1 | failures 0 | PASS`")
    if result.report is not None:
        particles = result.report.get("particles") or {}
        if particles.get("checks") != 1 or particles.get("check_failures") != 0 or particles.get("sorted") is not True:
            problems.append(f"report particles.checks {particles.get('checks')!r} / check_failures {particles.get('check_failures')!r} / "
                            f"sorted {particles.get('sorted')!r}, expected 1 / 0 / true")
    return problems


def late_particles_problems(result, parsed, frame):
    """The late run checks every frame (`--debug-particles 1`): every line must PASS, the last one is `frame`, the summary counts them."""
    checks, summaries, malformed = parsed
    problems = []
    if malformed:
        problems.append(f"malformed PARTICLES line: {malformed[0][:120]}")
    if not checks:
        problems.append("no PARTICLES check line")
    for line in checks:
        if field_failed(line):
            problems.append(f"the check at frame {line['frame']} reports FAIL")
    if checks and checks[-1]["frame"] != frame:
        problems.append(f"the last check is at frame {checks[-1]['frame']}, expected frame {frame}")
    if summaries != [(len(checks), 0, "PASS")]:
        problems.append(f"summary lines {summaries}, expected exactly one `PARTICLES checks {len(checks)} | failures 0 | PASS`")
    if result.report is not None:
        particles = result.report.get("particles") or {}
        if particles.get("checks") != len(checks) or particles.get("check_failures") != 0:
            problems.append(f"report particles.checks {particles.get('checks')!r} / check_failures {particles.get('check_failures')!r}, "
                            f"expected {len(checks)} / 0")
    return problems


def deferred_problems(report):
    value = ((report or {}).get("transparency") or {}).get("deferred_draws")
    if value is None:
        return []
    if not is_count(value) or value > 0:
        return [f"transparency.deferred_draws is {value!r}: a skipped particle draw is not the engine's image"]
    return []


def missing_files(base, names):
    missing = [name for name in names if not (pathlib.Path(base) / name).is_file()]
    return [f"missing: {', '.join(missing)}"] if missing else []


# --- the rigs ------------------------------------------------------------------------------------------------------------------------

def new_summary(rig, control):
    return {"rig": rig, "control": control, "exit": EXIT_INVALID, "returncode": None, "background_returncode": None, "reason": "",
            "commands": [], "check_frames": [], "reference": None, "judge_lit": None, "judge_composite": None, "acceptance": None,
            "precheck": None, "deferred_draws": None, "facts": {"process_seconds": []}}


class Deadline(float):
    """The monotonic deadline of an invocation, naming its budget for run_renderer's message."""
    budget = ROW_BUDGET_SECONDS


def launch(command, folder, deadline, timeout, summary):
    """run_renderer with the command and the wall time recorded in the summary (facts.process_seconds, command order)."""
    summary["commands"].append(command)
    started = time.monotonic()
    result = run_renderer(command, folder, deadline, timeout)
    summary["facts"]["process_seconds"].append(round(time.monotonic() - started, 3))
    return result


def lit_process(command, folder, rig, summary, deadline, label="", overflow=False, late=False):
    """One lit run (the run, its repeat, the plain run, a variant, the late run): the Result, or InvalidRun."""
    folder = pathlib.Path(folder)
    spec = RIGS[rig]
    frame = late_check_frame(rig) if late else spec["frames"] - 1
    result = launch(command, folder, deadline, ROW_PROCESS_SECONDS, summary)
    problems = overflow_run_problems(result, spec["frames"]) if overflow else process_problems(result)
    if result.returncode is not None and result.returncode >= 0:
        parsed = parse_particles(result.text)
        if late:
            problems += late_particles_problems(result, parsed, frame)  # held frames print deferred draws: recorded, not judged
        else:
            problems += particles_problems(result, parsed, frame) + deferred_problems(result.report)
        problems += missing_files(folder, [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json", f"dump/order-{frame}.bin",
                                           f"dump/lit-{frame}.bin", "snapshot/scene.json", "engine.pfm"])
    if problems:
        raise InvalidRun(label + "; ".join(problems))
    return result


def note_main_run(summary, result):
    summary["returncode"] = result.returncode
    checks = parse_particles(result.text)[0]
    summary["check_frames"] = [line["frame"] for line in checks]
    summary["deferred_draws"] = ((result.report or {}).get("transparency") or {}).get("deferred_draws")


def background_process(command, folder, summary, deadline):
    """The `--particles off` run of a row: the result, or InvalidRun."""
    folder = pathlib.Path(folder)
    result = launch(command, folder, deadline, ROW_PROCESS_SECONDS, summary)
    summary["background_returncode"] = result.returncode
    problems = process_problems(result)
    if result.returncode is not None and result.returncode >= 0:
        if any(line.startswith("PARTICLES") for line in result.text.splitlines()):
            problems.append("the background run printed a PARTICLES line")
        if ((result.report or {}).get("particles") or {}).get("effective") is True:
            problems.append("particles.effective is true in the background run")
        if not (folder / "engine.pfm").is_file():
            problems.append("missing: background/engine.pfm")
    if problems:
        raise InvalidRun("background run: " + "; ".join(problems))
    return result


def pixels_8bit(path_a, path_b):
    """(pixels whose 8-bit value differs in any channel, pixels that differ bitwise) of two PFM captures: floor(255 clamp(v, 0, 1) + 0.5)."""
    a, b = ref.read_pfm(path_a), ref.read_pfm(path_b)
    if a.shape != b.shape:
        raise InvalidRun(f"the captures differ in shape: {a.shape} against {b.shape}")

    def quantise(image):
        return np.floor(np.clip(image.astype(np.float64), 0.0, 1.0) * 255.0 + 0.5)
    eight = int(np.count_nonzero(np.any(quantise(a) != quantise(b), axis=-1)))
    bitwise = int(np.count_nonzero(np.any(np.ascontiguousarray(a).view(np.uint32) != np.ascontiguousarray(b).view(np.uint32), axis=-1)))
    return eight, bitwise


def late_facts(text):
    """(activation lines as [F, N, measured], gate dict) of the late run's log, or InvalidRun without them (tools/f16_particle_image_check.py)."""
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


def run_cli(binary, scene, steps, cli_dir, deadline):
    """One `particle_resim_cli --dump` run (the timeout the smaller of CLI_TIMEOUT_SECONDS and the remaining budget)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise InvalidRun(f"the {getattr(deadline, 'budget', ROW_BUDGET_SECONDS)} s budget of the invocation is exhausted before particle_resim_cli")
    cli_dir.mkdir(parents=True, exist_ok=True)
    command = [str(pathlib.Path(binary).parent / "particle_resim_cli"), "--scenario", scene, "--steps", str(steps), "--dump", str(cli_dir)]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=min(CLI_TIMEOUT_SECONDS, remaining), check=False)
    except subprocess.TimeoutExpired:
        raise InvalidRun(f"particle_resim_cli --steps {steps} timed out") from None
    except OSError as error:
        raise InvalidRun(f"particle_resim_cli did not run ({type(error).__name__}: {error})") from error
    if done.returncode != 0:
        raise InvalidRun(f"particle_resim_cli --steps {steps} exited {done.returncode}: {done.stderr.strip()[:200]}")
    match = TOTALS.search(done.stdout)
    if not match or int(match.group(1)) != steps:
        raise InvalidRun(f"particle_resim_cli --steps {steps} printed no matching TOTALS line")


# --- the model's inputs (brief 35a1 R5, R17) ---------------------------------------------------------------------------------------------

def lit_inputs(spec, dump, scene, summary, check_scene=True):
    """(inputs, input problems): the flags are the row's and (fixture rows) the snapshot's light is the declared one, else InvalidRun; a
    disagreement of the dump's lighting words is a list of problems for the gate."""
    flag = ref.flag_problem(dump, spec["rt"], spec["gi"])
    if flag:
        raise InvalidRun(f"the run is not the declared configuration: {flag}")
    if spec["inputs"] == "dump":
        inputs = ref.dump_inputs(dump)
        problems, source, found = [], "dump", None
    else:
        inputs = ref.fixture_inputs(spec["light"], spec["rt"])
        source = "fixture"
        found = ref.snapshot_sun(scene)
        if check_scene:
            if spec["light"] == "gi":
                if found is not None:
                    raise InvalidRun("snapshot/scene.json has a directional light on the furnace row: not the declared fixture")
            elif found is None:
                raise InvalidRun("snapshot/scene.json has no directional light: not the declared fixture")
            elif (found["sun"].tolist() != inputs["sun"].tolist()
                  or np.any(np.abs(found["direction"] - inputs["direction"]) > ref.DIRECTION_TOLERANCE)):
                raise InvalidRun(f"snapshot/scene.json light (sun {found['sun'].tolist()}, direction {found['direction'].tolist()}) is not the "
                                 f"fixture's (sun {inputs['sun'].tolist()}, direction {inputs['direction'].tolist()})")
        problems = ref.input_problems(dump, inputs)
    facts = summary["facts"]
    facts["inputs"] = {"source": source, "sun": inputs["sun"].tolist(), "direction": inputs["direction"].tolist(),
                       "environment": inputs["environment"].tolist(), "rt": inputs["rt"]}
    facts["input_problems"] = problems
    facts["snapshot_sun"] = None if found is None else {"sun": found["sun"].tolist(), "direction": found["direction"].tolist()}
    return inputs, problems


def read_scene(out):
    return json.loads((pathlib.Path(out) / "snapshot" / "scene.json").read_text())


def judge_text(judge, name):
    if judge["met"]:
        return None
    if judge.get("void"):
        return f"{name} void: kept fraction {judge['kept_fraction']:.4f}"
    return f"{name} mean {judge['mean']:.4g} above the threshold {judge['threshold']}"


def run_lit_rig(binary, outdir, rig, control, summary, deadline):
    spec = RIGS[rig]
    out = pathlib.Path(outdir)
    frame = spec["frames"] - 1
    result = lit_process(lit_command(binary, out, rig), out, rig, summary, deadline)
    note_main_run(summary, result)
    reasons = []
    if spec.get("repeat") and not control:
        second = out / "run-2"
        lit_process(lit_command(binary, second, rig), second, rig, summary, deadline, "second run: ")
        for name in ("engine.pfm", f"dump/lit-{frame}.bin", f"dump/pool-{frame}.bin"):
            if (out / name).read_bytes() != (second / name).read_bytes():
                reasons.append(f"{name} differs between the two runs")
    background_process(lit_background_command(binary, out, rig), out / "background", summary, deadline)
    if spec.get("apple9"):
        capabilities = ((result.report or {}).get("hardware") or {}).get("effective_capabilities")
        if capabilities != "apple9":
            raise InvalidRun(f"hardware.effective_capabilities is {capabilities!r}, expected 'apple9'")
    try:
        dump = ref.read_dump(out / "dump", frame)
        camera = ref.read_camera(out / "snapshot")
        engine = ref.read_pfm(out / "engine.pfm")
        background_image = ref.read_pfm(out / "background" / "engine.pfm")
        inputs, input_issues = lit_inputs(spec, dump, read_scene(out), summary)
        model = ref.light_model(dump, spec["light"], inputs)
        records = ref.read_lit(out / "dump", frame, dump["alive"])
        judge_a = ref.par5_lit_judge(records, model, "lit-forced-unlit" if control else None)
        light = np.ones((len(dump["pool"]), 3)) if control else model["light"]
        rendered = ref.render(dump, camera, background_image, light=light, exclude=model["edge"])
        summary["reference"] = rendered.summary
        if rendered.summary["order_matches_rule"] is not True:
            raise InvalidRun("the order file is not ticket 32's rule order for the dumped params: its own check should have failed")
        judge_b = ref.par5_composite_judge(engine, rendered)
        acceptance = ref.lit_acceptance(records, model, spec["light"])
        precheck = ref.furnace_precheck(dump) if spec["light"] == "gi" else None
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    summary.update(judge_lit=judge_a, judge_composite=judge_b, acceptance=acceptance, precheck=precheck)
    summary["facts"]["precheck"] = precheck
    if control:
        if judge_b["void"]:
            raise InvalidRun(f"void: kept fraction {judge_b['kept_fraction']:.4f} (a void ROI is not the control's failure)")
        if judge_a["met"] and judge_b["met"]:
            return EXIT_MET, "the control did not discriminate"
        return EXIT_FAILED, "the control fails the gate, as it must"
    reasons += [text for text in (judge_text(judge_a, "PAR-5 (a)"), judge_text(judge_b, "PAR-5 (b)")) if text]
    reasons += [f"lighting words: {problem}" for problem in input_issues]
    reasons += [f"acceptance: {problem}" for problem in acceptance]
    note = ""
    if precheck is not None and not precheck["ok"]:
        note = f"furnace pre-check failed: {precheck} (a fixture or GI defect to diagnose before the verdict is read)"
    return (EXIT_FAILED, "; ".join(reasons + ([note] if note else []))) if reasons else (EXIT_MET, note)


def run_clean_rig(binary, outdir, rig, control, summary, deadline):
    out = pathlib.Path(outdir)
    frame = RIGS[rig]["frames"] - 1
    result = lit_process(lit_command(binary, out, rig), out, rig, summary, deadline)
    note_main_run(summary, result)
    if ((result.report or {}).get("particles") or {}).get("effective") is not True:
        raise InvalidRun("particles.effective is not true: the run drew no particles")
    try:
        dump = ref.read_dump(out / "dump", frame)
        records = ref.read_lit(out / "dump", frame, dump["alive"])
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    summary["facts"]["published"] = [str(out / "engine.pfm")]
    if not np.isfinite(records).all():
        return EXIT_FAILED, "a lit record is not finite"
    return EXIT_MET, ""


def run_variant_rig(binary, outdir, rig, control, summary, deadline):
    spec = RIGS[rig]
    out = pathlib.Path(outdir)
    overflow = bool(spec.get("overflow"))
    frame = spec["frames"] - 1
    plain_dir = out / "plain"
    lit_process(lit_command(binary, plain_dir, "sun"), plain_dir, "sun", summary, deadline, "plain run: ")
    variant = lit_process(lit_command(binary, out, rig), out, rig, summary, deadline, overflow=overflow)
    note_main_run(summary, variant)
    reasons = []
    names = [f"dump/lit-{frame}.bin"] + ([f"dump/pool-{frame}.bin", f"dump/order-{frame}.bin"] if overflow else [])
    for name in names:
        if (out / name).read_bytes() != (plain_dir / name).read_bytes():
            reasons.append(f"{name} differs from the plain run's")
    if not overflow:
        eight, bitwise = pixels_8bit(out / "engine.pfm", plain_dir / "engine.pfm")
        summary["facts"].update({"pixels_8bit": eight, "pixels_bitwise": bitwise})
        if eight:
            reasons.append(f"{eight} pixels differ at 8 bit from the plain capture")
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


def first_lit_frame(dump_dir):
    """The first check frame whose pool has particles, or None."""
    frames = []
    for path in pathlib.Path(dump_dir).glob("pool-*.json"):
        match = re.fullmatch(r"pool-(\d+)\.json", path.name)
        if match:
            frames.append(int(match.group(1)))
    for frame in sorted(frames):
        if int(json.loads((pathlib.Path(dump_dir) / f"pool-{frame}.json").read_text()).get("alive", 0)) > 0:
            return frame
    return None


def run_late_rig(binary, outdir, rig, control, summary, deadline):
    spec = RIGS[rig]
    out = pathlib.Path(outdir)
    frame = late_check_frame(rig)
    result = lit_process(late_command(binary, out, rig, control), out, rig, summary, deadline, late=True)
    note_main_run(summary, result)
    activations, gate = late_facts(result.text)
    summary["facts"].update({"activation": activations, "gate": gate, "graph_compiles": "not observable"})  # no engine counter (brief 35a1 R8)
    background_process(late_background_command(binary, out, rig), out / "background", summary, deadline)
    report = result.report or {}
    deferred_frames = (report.get("particles") or {}).get("deferred_frames_total")
    if not is_count(deferred_frames):
        raise InvalidRun(f"particles.deferred_frames_total is {deferred_frames!r}: missing or not an integer")
    allocations = report.get("gpu_allocations")
    if not is_count(allocations):
        raise InvalidRun(f"gpu_allocations is {allocations!r}: missing or not an integer")
    summary["facts"].update({"deferred_frames_total": deferred_frames, "gpu_allocations": allocations})
    first = first_lit_frame(out / "dump")
    if first is None:
        raise InvalidRun("no check frame has particles")
    summary["facts"]["first_lit_frame"] = first
    step = json.loads((out / "dump" / f"pool-{frame}.json").read_text())["step"]
    run_cli(binary, spec["scene"], step, out / "cli", deadline)
    cli_pool = out / "cli" / f"pool-s{step}.bin"
    if not cli_pool.is_file():
        raise InvalidRun(f"missing: cli/pool-s{step}.bin")
    reasons = []
    try:
        scene = read_scene(out)
        last = ref.read_dump(out / "dump", frame)
        inputs, input_issues = lit_inputs(spec, last, scene, summary)
        first_dump = ref.read_dump(out / "dump", first)
        first_inputs, first_issues = lit_inputs(spec, first_dump, scene, {"facts": {}}, check_scene=False)
        model = ref.light_model(last, spec["light"], inputs)
        summary["judge_lit"] = ref.par5_lit_judge(ref.read_lit(out / "dump", frame, last["alive"]), model)  # reported here, gated by the sun key
        reasons += [f"lighting words: {problem}" for problem in input_issues]
        reasons += [f"first lit frame {first}: lighting words: {problem}" for problem in first_issues]
        try:
            first_records = ref.read_lit(out / "dump", first, first_dump["alive"])
        except ref.ReferenceRefused as error:
            reasons.append(f"first lit frame {first}: {error}")
        else:
            first_model = ref.light_model(first_dump, spec["light"], first_inputs)
            reasons += [f"first lit frame {first}: {problem}" for problem in ref.lit_acceptance(first_records, first_model, spec["light"])]
            first_judge = ref.par5_lit_judge(first_records, first_model)
            summary["facts"]["first_frame_judge"] = first_judge
            if not first_judge["met"]:
                reasons.append(f"first lit frame {first}: PAR-5 (a) mean {first_judge['mean']:.4g} above the threshold {first_judge['threshold']}")
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    # Battery attempt 4 (2026-12-04, delegated owner decision D9): the late run keeps --pipeline-sync (brief 35a R15), under which the run-time
    # lit kernels compile at their request and are final in that frame, so R14's hold leaves 0 held frames (attempt 4 and the fix build:
    # deferred_frames_total 0, every particle kernel requested at frame 60).  The count is published (facts), not gated; what R14 protects,
    # no frame drawing unwritten lit records, is gated above on the first lit frame (lit_acceptance), and the readiness term is pinned by
    # tests/test_particle_light.cpp (particleLightReady, modulePinsOk).
    if allocations != 0:
        reasons.append(f"gpu_allocations {allocations}, expected 0")
    if spec.get("async") and deferred_frames < 1:
        # Closure round, coverage gap D9: the asynchronous row exists to exercise R14's hold; a run that held no frame proves nothing about
        # it (the control, which keeps --pipeline-sync, ends here).
        reasons.append("particles.deferred_frames_total is 0: the run held no frame (the asynchronous lit hold was not exercised)")
    if cli_pool.read_bytes() != (out / "dump" / f"pool-{frame}.bin").read_bytes():
        reasons.append(f"cli/pool-s{step}.bin differs from dump/pool-{frame}.bin (the CLI's pool at the run's step)")
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


JUDGES = {"lit": run_lit_rig, "lit-clean": run_clean_rig, "lit-variant": run_variant_rig, "lit-late": run_late_rig}


def run_rig(binary, outdir, rig, control, summary):
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    deadline = Deadline(time.monotonic() + ROW_BUDGET_SECONDS)
    deadline.budget = ROW_BUDGET_SECONDS
    return JUDGES[RIGS[rig]["kind"]](binary, outdir, rig, control, summary, deadline)


# --- the command line ----------------------------------------------------------------------------------------------------------------

def plain(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2, default=plain) + "\n")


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
    if control is not None and control not in RIGS[rig]["controls"]:
        return f"the control {control!r} is not defined for the rig {rig} (its controls: {', '.join(RIGS[rig]['controls'])})"
    if not pathlib.Path(binary).is_file():
        return f"BINARY {binary!r} is not a file"
    return binary, outdir, rig, control


def one_line(text):
    return " ".join(str(text).split())


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    summary = new_summary(rig, control)
    run_error = write_error = None
    try:
        verdict, reason = run_rig(binary, outdir, rig, control, summary)
    except Exception as error:  # noqa: BLE001 - ANY failure of this script is an invalid run, never a failed gate (exit 1)
        verdict = EXIT_INVALID
        reason = run_error = str(error) if isinstance(error, InvalidRun) else f"{type(error).__name__}: {error}"
    reason = one_line(reason)
    summary["exit"], summary["reason"] = verdict, reason
    try:
        write_summary(outdir, summary)
    except Exception as error:  # noqa: BLE001 - a failed write is an invalid run too
        write_error = f"cannot write summary.json: {type(error).__name__}: {error}"
        verdict = EXIT_INVALID
    problems = ([f"invalid run: {one_line(run_error)}"] if run_error else []) + ([one_line(write_error)] if write_error else [])
    if problems:
        print(f"particle light rig {rig}: " + "; ".join(problems), file=sys.stderr)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"particle light rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
