#!/usr/bin/env python3
"""F16 ticket 33a (brief 33a1): the backend of the PAR-4 / PAR-4b keys of tools/f16_keys/33a.py.

  uv run ... python -I tools/f16_particle_image_check.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_particle_image_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock, so this file takes none.  RIG:
  sparse | dense   PAR-4: two renderer processes (the image run into OUTDIR with its dump, linear capture and reference snapshot, and the
                   `--particles off` background run into OUTDIR/background); the reference (tools/f16_particles_reference.py) renders the run's
                   own dump over the background and `par4_judge` compares it with the engine capture.  Control `pool-order`: the reference
                   composites in pool order instead of the dumped draw order (the same two processes).
  budget-count     PAR-4b: one renderer process of the budget scene; report particles.drawn_last must equal the reference count of the dump.
                   Control `skip-group`: the process runs with `--debug-particles-corrupt skip-group` and drawn_last must be count - deficit.
Every run is invalid (3), not a failed gate, when the pool or the order of the run is not the reference's (a PARTICLES FAIL, a return code that is
not 0, fallback pipelines, a skipped particle draw, a refused dump, an order that is not ticket 32's rule order).  A control that does not
discriminate exits 0 (the runner flags it).

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks included, a failed write of summary.json
included).  Budget 280 s per invocation, 130 s per renderer process (200 s for the count run), a busy GPU is refused.  The rows of ticket 33b:
260 s per invocation, 120 s per renderer process.  OUTDIR/summary.json is
written for 0, 1 and 3.  The backend never creates OUTDIR/snapshot: the engine refuses an existing export destination.

The rows of ticket 33b (brief 33b1; every renderer process is timed in summary.json facts.process_seconds):
  count rows          cap-count | budget-big-count: the count rig above on another scene, resolution, capacity or frame count (the dump and the
                      check at the last frame); cap-count keeps the skip-group control.
  cap-surfaces rows   cap-surfaces | cap-overflow: one count process, then ticket 12's typed surface counts under the static reservation
                      (transparency.triangles_last, capped_triangles, capped_instances) and drawn_last against the reference count;
                      cap-overflow runs 30 frames with --debug-meshlets 1 --debug-meshlets-corrupt count (exit 1 by design).
  repeat rows         budget-repeat | budget-big-repeat: two plain captures (no check, no dump) in OUTDIR/run-1 and run-2; engine.pfm byte-identical
                      and drawn_last equal.
  image-variant rows  sparse-overflow | sparse-apple9 | sparse-rt | sparse-async | sparse-transients: the plain run into OUTDIR/plain, the variant run
                      into OUTDIR; overflow and apple9 add PAR-4 against the variant's own background; the others compare the captures at 8 bit.
  image-identity row  dense-sort-off: PAR-4's metric with --particle-sort off, declared, not gated.
  image-late row      late: the emitters appear at run time (frame 60): activation lines, deferred frames, the CLI's pool at the run's step and PAR-4.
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
BUDGET_SECONDS = 280  # below the runner's 300 s
RUN_TIMEOUT_SECONDS = 130
COUNT_TIMEOUT_SECONDS = 200
USAGE = "usage: f16_particle_image_check.py BINARY OUTDIR RIG [--control NAME]"
RIGS = {
    "sparse": {"kind": "image", "scene": "particles-image-sparse", "controls": ("pool-order",)},
    "dense": {"kind": "image", "scene": "particles-image-dense", "controls": ("pool-order",)},
    "budget-count": {"kind": "count", "scene": "particles-budget", "controls": ("skip-group",)},
}
IMAGE_FRAMES, IMAGE_CHECK_FRAME = 120, 119
COUNT_FRAMES, COUNT_CHECK_FRAME = 300, 299

# --- ticket 33b (brief 33b1): the variant rows ---------------------------------------------------------------------------------------
FROZEN_RIGS = ("sparse", "dense", "budget-count")  # ticket 33b (brief 33b1): 33a1's rows keep BUDGET_SECONDS / RUN_TIMEOUT_SECONDS / COUNT_TIMEOUT_SECONDS
# ticket 33b (brief 33b1): ticket 33b "Fixtures", `particles-cap`: ticket 12's suffix rule with the budget 4 194 304 - 2 x 65 536 = 4 063 232;
# suffixes from the nearest P_near 2, burst 3 1 048 577, burst 2 2 097 152, burst 1 3 145 727, burst 0 4 194 302 > 4 063 232: burst 0 and P_far skipped
CAP_TRIANGLES_LAST = 3145727
CAP_TRIANGLES_CAPPED = 1048577
CAP_INSTANCES_CAPPED = 2
OVERFLOW_TOKENS = tuple(f16_check.OVERFLOW_ARGS)  # ticket 33b (brief 33b1)
LATE_FRAMES, LATE_WARMUP = 56, 64  # ticket 33b (brief 33b1): the ticket's `--warmup 64 --frames 56`, capture, check and dumps at frame 119
CLI_TIMEOUT_SECONDS = 30  # ticket 33b (brief 33b1): 31c's
ROW_BUDGET_SECONDS = 260  # ticket 33b (brief 33b1): every invocation of a new row, below the runner's 300 s (R9)
ROW_PROCESS_SECONDS = 120  # ticket 33b (brief 33b1): every renderer process of a new row (R9)
RIGS.update({  # ticket 33b (brief 33b1)
    "cap-count": {"kind": "count", "scene": "oit-partial-render/particles=1", "controls": ("skip-group",), "resolution": "1280x720",
                  "capacity": "65536", "tokens": ("--meshlet-cull", "frustum")},
    "cap-surfaces": {"kind": "cap-surfaces", "scene": "oit-partial-render/particles=1", "controls": (), "resolution": "1280x720",
                     "capacity": "65536", "tokens": ("--meshlet-cull", "frustum")},
    "cap-overflow": {"kind": "cap-surfaces", "scene": "oit-partial-render/particles=1", "controls": (), "resolution": "1280x720",
                     "capacity": "65536", "tokens": ("--meshlet-cull", "frustum") + OVERFLOW_TOKENS, "overflow": True, "frames": 30},
    "budget-big-count": {"kind": "count", "scene": "particles-budget/n=1048576", "controls": (), "capacity": "1048576", "frames": 150},
    "budget-repeat": {"kind": "repeat", "scene": "particles-budget", "controls": ()},
    "budget-big-repeat": {"kind": "repeat", "scene": "particles-budget/n=1048576", "controls": (), "capacity": "1048576", "frames": 150},
    "sparse-overflow": {"kind": "image-variant", "scene": "particles-image-sparse", "controls": (), "tokens": OVERFLOW_TOKENS,
                        "overflow": True, "background": True},
    "sparse-apple9": {"kind": "image-variant", "scene": "particles-image-sparse", "controls": (), "tokens": ("--force-family", "apple9"),
                      "background": True},
    "sparse-rt": {"kind": "image-variant", "scene": "particles-image-sparse", "controls": (), "tokens": ("--rt", "on")},
    "sparse-async": {"kind": "image-variant", "scene": "particles-image-sparse", "controls": (), "tokens": ("--debug-async-compute",)},
    "sparse-transients": {"kind": "image-variant", "scene": "particles-image-sparse", "controls": (), "tokens": ("--debug-graph-transients",)},
    "dense-sort-off": {"kind": "image-identity", "scene": "particles-image-dense", "controls": (), "tokens": ("--particle-sort", "off")},
    "late": {"kind": "image-late", "scene": "particles-image-sparse/late=1", "controls": ()},
})
TOTALS = re.compile(r"^TOTALS steps (\d+) capacity (\d+) alive (\d+) spawned (\d+) dropped (\d+) died (\d+)$", re.M)  # ticket 33b (brief 33b1): 31c's
ACTIVATION_LINE = re.compile(r"^TRANSPARENCY-ACTIVATION frame (\d+) \| allocations (\d+) \| measured ([01])$")  # ticket 33b (brief 33b1): blend_gate.h:78-86
GATE_LINE = re.compile(r"^TRANSPARENCY-GATE held-frames (\d+) \| applies (\d+) \| applied-absent-frames (\d+) \| uncovered-blend-frames (\d+) \| "
                       r"activation-allocations (\d+)$")  # ticket 33b (brief 33b1): blend_gate.h:66-76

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
    command: tuple = ()  # closure attempt 7 (WP EXCL): f16_check.process_fallback_draws judges the captured frames of this command


# --- the commands (frozen by brief 33a1, pinned through the launcher by brief 33a's doctest) -----------------------------------------------

def head(binary, scene, resolution, frames):
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", resolution,
            "--frames", str(frames), "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync",
            "--transparency", "on"]


def image_command(binary, outdir, rig):
    out = pathlib.Path(outdir)
    check = str(IMAGE_CHECK_FRAME)
    return head(binary, RIGS[rig]["scene"], "1280x720", IMAGE_FRAMES) + [
        "--particle-capacity", "4096", "--particle-sort", "on", "--debug-particles", str(IMAGE_FRAMES),
        "--debug-particles-dump", str(out / "dump"), "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", check,
        "--capture-linear-signal", "hdr", "--export-reference", str(out / "snapshot"), "--export-reference-frame", check,
        "--report", str(out / "report.json")]


def background_command(binary, outdir, rig):
    out = pathlib.Path(outdir) / "background"
    return head(binary, RIGS[rig]["scene"], "1280x720", IMAGE_FRAMES) + [
        "--particles", "off", "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", str(IMAGE_CHECK_FRAME),
        "--capture-linear-signal", "hdr", "--report", str(out / "report.json")]


def count_command(binary, outdir, rig, control=None):
    out = pathlib.Path(outdir)
    spec = RIGS[rig]  # ticket 33b (brief 33b1): a row may carry its own resolution, frames, tokens and capacity (budget-count: 33a1's command)
    frames = spec.get("frames", COUNT_FRAMES)
    command = head(binary, spec["scene"], spec.get("resolution", "1920x1080"), frames) + list(spec.get("tokens", ())) + [
        "--particle-capacity", spec.get("capacity", "65536"), "--particle-sort", "on", "--debug-particles", str(frames),
        "--debug-particles-dump", str(out / "dump")]
    if control == "skip-group":
        command += ["--debug-particles-corrupt", "skip-group"]
    return command + ["--report", str(out / "report.json")]


# --- ticket 33b (brief 33b1): the commands of the variant rows -----------------------------------------------------------------------

def count_frames(rig):
    return RIGS[rig].get("frames", COUNT_FRAMES)  # ticket 33b (brief 33b1)


def repeat_command(binary, folder, rig):
    """The count command without the check and the dump (no CPU twin, no readback) and with a plain linear capture at the last frame."""
    frames = count_frames(rig)
    command = count_command(binary, folder, rig)
    at = command.index("--debug-particles")
    del command[at:at + 4]  # --debug-particles F --debug-particles-dump folder/dump
    at = command.index("--report")
    command[at:at] = ["--capture-linear", str(pathlib.Path(folder) / "engine.pfm"), "--capture-linear-frame", str(frames - 1),
                      "--capture-linear-signal", "hdr"]
    return command


def variant_image_command(binary, outdir, rig):
    return f16_check.replace_options(image_command(binary, outdir, rig), list(RIGS[rig]["tokens"]))  # ticket 33b (brief 33b1)


def variant_background_command(binary, outdir, rig):
    command = background_command(binary, outdir, rig)
    if RIGS[rig].get("background"):
        command = f16_check.replace_options(command, list(RIGS[rig]["tokens"]))  # ticket 33b (brief 33b1): the variant's own background
    return command


def without_flag(command, flag):
    return [token for token in command if token != flag]  # ticket 33b (brief 33b1)


def late_command(binary, outdir, rig):
    command = f16_check.replace_options(image_command(binary, outdir, rig), ["--frames", str(LATE_FRAMES), "--warmup", str(LATE_WARMUP)])
    return without_flag(command, "--pipeline-sync")  # ticket 33b (brief 33b1): the only run without it


def late_background_command(binary, outdir, rig):
    command = f16_check.replace_options(background_command(binary, outdir, rig), ["--frames", str(LATE_FRAMES), "--warmup", str(LATE_WARMUP)])
    return without_flag(command, "--pipeline-sync")  # ticket 33b (brief 33b1)


# --- the log ---------------------------------------------------------------------------------------------------------------------------

def parse_check(line):
    """A check line as {frame, fields, sort, verdict}, or None when malformed (copied from tools/f16_particle_order_check.py)."""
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
        raise InvalidRun(f"the {getattr(deadline, 'budget', BUDGET_SECONDS)} s budget of the invocation is exhausted")  # ticket 33b (brief 33b1)
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "engine.log"
    returncode = None
    with log.open("wb") as output:
        try:
            returncode = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=min(timeout, remaining),
                                        check=False).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    return Result(returncode, log.read_text(errors="replace"), read_report_file(folder), tuple(command))


def process_problems(result):
    """Why a renderer process is not valid evidence, whatever its rig (empty list = valid)."""
    if result.returncode is None:
        return [f"the renderer timed out"]
    if result.returncode < 0:
        return [f"return code {result.returncode}, expected 0 (killed by signal {-result.returncode})"]
    problems = []
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in result.text.splitlines()) if m]
    if not exit_lines or int(exit_lines[-1]) != result.returncode:
        problems.append(f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {result.returncode}")
    if result.returncode != 0:
        problems.append(f"return code {result.returncode}, expected 0")
    draws = f16_check.process_fallback_draws(result.text, result.report, result.command)  # closure attempt 7 (WP EXCL)
    if draws is None or draws > 0:
        problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if result.report is None:
        problems.append("no readable report.json")
    return problems


def particles_problems(result, parsed, frame, identity=False):  # ticket 33b (brief 33b1): `identity` = a --particle-sort off run
    """The PARTICLES lines and the particles object of the report of a run that checks (the image run, the count run)."""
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
        if identity:  # ticket 33b (brief 33b1)
            if sort is None or not sort["identity"] or sort["state"] != "ok":
                problems.append("the check has no sort field of the form `sort ok (identity)`")
        elif sort is None or sort["identity"] or sort["state"] != "ok":
            problems.append("the check has no sort field of the form `sort ok (slices K, control M)`")
    if summaries != [(1, 0, "PASS")]:
        problems.append(f"summary lines {summaries}, expected exactly one `PARTICLES checks 1 | failures 0 | PASS`")
    if result.report is not None:
        particles = result.report.get("particles") or {}
        if particles.get("checks") != 1 or particles.get("check_failures") != 0 or particles.get("sorted") is not (not identity):
            problems.append(f"report particles.checks {particles.get('checks')!r} / check_failures {particles.get('check_failures')!r} / "
                            f"sorted {particles.get('sorted')!r}, expected 1 / 0 / {'false' if identity else 'true'}")
    return problems


def deferred_draws(report):
    return ((report or {}).get("transparency") or {}).get("deferred_draws")


def deferred_problems(report):
    value = deferred_draws(report)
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
            "commands": [], "check_frames": [], "reference": None, "judge": None, "drawn_last": None, "reference_count": None, "deficit": None,
            "deferred_draws": None, "facts": {"process_seconds": []}}  # ticket 33b (brief 33b1): facts


class Deadline(float):  # ticket 33b (brief 33b1): the monotonic deadline of an invocation, naming its budget for run_renderer's message
    budget = BUDGET_SECONDS


def launch(command, folder, deadline, timeout, summary):  # ticket 33b (brief 33b1)
    """run_renderer with the command and the wall time recorded in the summary (facts.process_seconds, command order)."""
    summary["commands"].append(command)
    started = time.monotonic()
    result = run_renderer(command, folder, deadline, timeout)
    summary["facts"]["process_seconds"].append(round(time.monotonic() - started, 3))
    return result


def run_image_rig(binary, outdir, rig, control, summary, deadline):
    out = pathlib.Path(outdir)
    frame = IMAGE_CHECK_FRAME
    command = image_command(binary, out, rig)
    result = launch(command, out, deadline, RUN_TIMEOUT_SECONDS, summary)  # ticket 33b (brief 33b1): was append + run_renderer
    summary["returncode"] = result.returncode
    problems = process_problems(result)
    if result.returncode is not None and result.returncode >= 0:
        parsed = parse_particles(result.text)
        summary["check_frames"] = [line["frame"] for line in parsed[0]]
        summary["deferred_draws"] = deferred_draws(result.report)
        problems += particles_problems(result, parsed, frame) + deferred_problems(result.report)
        problems += missing_files(out, [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json", f"dump/order-{frame}.bin", "snapshot/scene.json",
                                        "engine.pfm"])
    if problems:
        raise InvalidRun("; ".join(problems))
    background_dir = out / "background"
    command = background_command(binary, out, rig)
    background = launch(command, background_dir, deadline, RUN_TIMEOUT_SECONDS, summary)  # ticket 33b (brief 33b1)
    summary["background_returncode"] = background.returncode
    problems = process_problems(background)
    if background.returncode is not None and background.returncode >= 0:
        if any(line.startswith("PARTICLES") for line in background.text.splitlines()):
            problems.append("the background run printed a PARTICLES line")
        if ((background.report or {}).get("particles") or {}).get("effective") is True:
            problems.append("particles.effective is true in the background run")
        if not (background_dir / "engine.pfm").is_file():
            problems.append("missing: background/engine.pfm")
    if problems:
        raise InvalidRun("background run: " + "; ".join(problems))
    try:
        dump = ref.read_dump(out / "dump", frame)
        camera = ref.read_camera(out / "snapshot")
        engine = ref.read_pfm(out / "engine.pfm")
        background_image = ref.read_pfm(background_dir / "engine.pfm")
        rendered = ref.render(dump, camera, background_image, "pool-order" if control else None)
        summary["reference"] = rendered.summary
        if rendered.summary["order_matches_rule"] is not True:
            raise InvalidRun("the order file is not ticket 32's rule order for the dumped params: its own check should have failed")
        judge = ref.par4_judge(engine, rendered)
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    summary["judge"] = judge
    kept = judge["kept_fraction"]
    if control:
        if judge["void"]:
            raise InvalidRun(f"void: kept fraction {kept:.4f} (a void ROI is not the control's failure)")
        if judge["met"]:
            return EXIT_MET, "the control did not discriminate"
        return EXIT_FAILED, "the control fails the gate, as it must"
    if judge["void"]:
        return EXIT_FAILED, f"void: kept fraction {kept:.4f}"
    if not judge["met"]:
        return EXIT_FAILED, f"p99 {judge['p99']:.4g} above the threshold {judge['threshold']}"
    return EXIT_MET, ""


def overflow_run_problems(result, frames):  # ticket 33b (brief 33b1)
    """Why a forced-overflow renderer process (exit 1 by design) is not valid evidence: process_problems' rules except the return code 0,
    plus f16_check.overflow_problems for `frames` checked frames."""
    if result.returncode is None:
        return ["the renderer timed out"]
    if result.returncode < 0:
        return [f"return code {result.returncode}, expected 1 (killed by signal {-result.returncode})"]
    problems = []
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in result.text.splitlines()) if m]
    if not exit_lines or int(exit_lines[-1]) != result.returncode:
        problems.append(f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {result.returncode}")
    draws = f16_check.process_fallback_draws(result.text, result.report, result.command)  # closure attempt 7 (WP EXCL)
    if draws is None or draws > 0:
        problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if result.report is None:
        problems.append("no readable report.json")
    return problems + f16_check.overflow_problems(result.returncode, result.text, result.report, frames=frames)


def count_process(binary, out, rig, control, summary, deadline):
    """The one count process of a count or cap-surfaces row: (result, drawn_last, check frame), or InvalidRun."""
    spec = RIGS[rig]
    frame = count_frames(rig) - 1  # ticket 33b (brief 33b1): --debug-particles F checks once, at frame F - 1, the frame of the dump
    command = count_command(binary, out, rig, control)
    result = launch(command, out, deadline, COUNT_TIMEOUT_SECONDS if rig == "budget-count" else ROW_PROCESS_SECONDS, summary)
    summary["returncode"] = result.returncode
    problems = overflow_run_problems(result, count_frames(rig)) if spec.get("overflow") else process_problems(result)
    drawn_last = ((result.report or {}).get("particles") or {}).get("drawn_last")
    if result.returncode is not None and result.returncode >= 0:
        parsed = parse_particles(result.text)
        summary["check_frames"] = [line["frame"] for line in parsed[0]]
        summary["deferred_draws"] = deferred_draws(result.report)
        problems += particles_problems(result, parsed, frame) + deferred_problems(result.report)
        if result.report is not None and not is_count(drawn_last):
            problems.append(f"particles.drawn_last is {drawn_last!r}: missing or not an integer")
        problems += missing_files(out, [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json", f"dump/order-{frame}.bin"])
    if problems:
        raise InvalidRun("; ".join(problems))
    return result, drawn_last, frame


def run_count_rig(binary, outdir, rig, control, summary, deadline):
    out = pathlib.Path(outdir)
    result, drawn_last, frame = count_process(binary, out, rig, control, summary, deadline)  # ticket 33b (brief 33b1): shared with cap-surfaces
    summary["drawn_last"] = drawn_last
    try:
        dump = ref.read_dump(out / "dump", frame)
        counted = ref.count(dump)["count"]
        deficit = ref.skip_group_deficit(dump) if control else None
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    summary["reference_count"], summary["deficit"] = counted, deficit
    if not control:
        if drawn_last == counted:
            return EXIT_MET, ""
        return EXIT_FAILED, f"particles.drawn_last {drawn_last} differs from the reference count {counted}"
    if deficit == 0:
        raise InvalidRun("the skip-group deficit of the dump is 0: the control would lose nothing")
    if drawn_last == counted - deficit:
        return EXIT_FAILED, "the control fails the gate, as it must"
    if drawn_last == counted:
        return EXIT_MET, "the control did not discriminate"
    raise InvalidRun(f"control drawn_last {drawn_last} is neither the count {counted} nor count - deficit {counted - deficit}")


# --- ticket 33b (brief 33b1): the judges of the variant rows -------------------------------------------------------------------------

def image_process(command, folder, summary, deadline, label="", overflow=False, identity=False, deferred=True):
    """One image run (the plain run, a variant, the identity run, the late run): (result, parsed PARTICLES lines) or InvalidRun."""
    folder = pathlib.Path(folder)
    result = launch(command, folder, deadline, ROW_PROCESS_SECONDS, summary)
    problems = overflow_run_problems(result, IMAGE_FRAMES) if overflow else process_problems(result)
    parsed = None
    if result.returncode is not None and result.returncode >= 0:
        parsed = parse_particles(result.text)
        problems += particles_problems(result, parsed, IMAGE_CHECK_FRAME, identity) + (deferred_problems(result.report) if deferred else [])
        frame = IMAGE_CHECK_FRAME
        problems += missing_files(folder, [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json", f"dump/order-{frame}.bin", "snapshot/scene.json",
                                           "engine.pfm"])
    if problems:
        raise InvalidRun(label + "; ".join(problems))
    return result, parsed


def background_process(command, folder, summary, deadline, overflow=False):
    """The `--particles off` run of a row (its own variant tokens for overflow / apple9): the result, or InvalidRun."""
    folder = pathlib.Path(folder)
    result = launch(command, folder, deadline, ROW_PROCESS_SECONDS, summary)
    summary["background_returncode"] = result.returncode
    problems = overflow_run_problems(result, IMAGE_FRAMES) if overflow else process_problems(result)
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


def reference_judge(out, summary):
    """PAR-4's reference of the run in `out` (its own dump, snapshot and background) judged against its engine capture."""
    out = pathlib.Path(out)
    try:
        dump = ref.read_dump(out / "dump", IMAGE_CHECK_FRAME)
        camera = ref.read_camera(out / "snapshot")
        engine = ref.read_pfm(out / "engine.pfm")
        background_image = ref.read_pfm(out / "background" / "engine.pfm")
        rendered = ref.render(dump, camera, background_image)
        summary["reference"] = rendered.summary
        if rendered.summary["order_matches_rule"] is not True:
            raise InvalidRun("the order file is not ticket 32's rule order for the dumped params: its own check should have failed")
        judge = ref.par4_judge(engine, rendered)
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    summary["judge"] = judge
    return judge


def par4_problem(judge):
    if judge["void"]:
        return f"PAR-4 void: kept fraction {judge['kept_fraction']:.4f}"
    if not judge["met"]:
        return f"PAR-4 p99 {judge['p99']:.4g} above the threshold {judge['threshold']}"
    return None


def pixels_8bit(path_a, path_b):
    """(pixels whose 8-bit value differs in any channel, pixels that differ bitwise) of two PFM captures: floor(255 clamp(v, 0, 1) + 0.5), R7."""
    a, b = ref.read_pfm(path_a), ref.read_pfm(path_b)
    if a.shape != b.shape:
        raise InvalidRun(f"the captures differ in shape: {a.shape} against {b.shape}")
    def quantise(image):
        return np.floor(np.clip(image.astype(np.float64), 0.0, 1.0) * 255.0 + 0.5)
    eight = int(np.count_nonzero(np.any(quantise(a) != quantise(b), axis=-1)))
    bitwise = int(np.count_nonzero(np.any(np.ascontiguousarray(a).view(np.uint32) != np.ascontiguousarray(b).view(np.uint32), axis=-1)))
    return eight, bitwise


def run_surfaces_rig(binary, outdir, rig, control, summary, deadline):
    out = pathlib.Path(outdir)
    result, drawn_last, frame = count_process(binary, out, rig, control, summary, deadline)
    summary["drawn_last"] = drawn_last
    transparency = (result.report or {}).get("transparency") or {}
    expected = {"triangles_last": CAP_TRIANGLES_LAST, "capped_triangles": CAP_TRIANGLES_CAPPED, "capped_instances": CAP_INSTANCES_CAPPED}
    for name in expected:
        if not is_count(transparency.get(name)):
            raise InvalidRun(f"transparency.{name} is {transparency.get(name)!r}: missing or not an integer")
    try:
        counted = ref.count(ref.read_dump(out / "dump", frame))["count"]
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    summary["reference_count"] = counted
    summary["facts"].update({name: transparency[name] for name in expected})
    differing = [f"transparency.{name} is {transparency[name]}, expected {value}" for name, value in expected.items() if transparency[name] != value]
    if drawn_last != counted:
        differing.append(f"particles.drawn_last {drawn_last} differs from the reference count {counted}")
    if differing:
        return EXIT_FAILED, "; ".join(differing)
    return EXIT_MET, ""


def run_repeat_rig(binary, outdir, rig, control, summary, deadline):
    out = pathlib.Path(outdir)
    runs = []
    for name in ("run-1", "run-2"):
        folder = out / name
        result = launch(repeat_command(binary, folder, rig), folder, deadline, ROW_PROCESS_SECONDS, summary)
        problems = process_problems(result) + deferred_problems(result.report)
        drawn_last = ((result.report or {}).get("particles") or {}).get("drawn_last")
        if result.returncode is not None and result.returncode >= 0:
            if any(line.startswith("PARTICLES") for line in result.text.splitlines()):
                problems.append("the run printed a PARTICLES line: a repeat run checks nothing")
            if result.report is not None:
                if ((result.report.get("particles") or {}).get("sorted")) is not True:
                    problems.append("report particles.sorted is not true")
                if not is_count(drawn_last):
                    problems.append(f"particles.drawn_last is {drawn_last!r}: missing or not an integer")
            problems += missing_files(folder, ["engine.pfm"])
        if problems:
            raise InvalidRun(f"{name}: " + "; ".join(problems))
        runs.append((folder, drawn_last))
    summary["facts"]["drawn_last"] = [runs[0][1], runs[1][1]]
    differing = []
    if (runs[0][0] / "engine.pfm").read_bytes() != (runs[1][0] / "engine.pfm").read_bytes():
        differing.append("engine.pfm differs between the two runs")
    if runs[0][1] != runs[1][1]:
        differing.append(f"particles.drawn_last {runs[0][1]} differs from {runs[1][1]}")
    return (EXIT_FAILED, "; ".join(differing)) if differing else (EXIT_MET, "")


def run_variant_rig(binary, outdir, rig, control, summary, deadline):
    spec = RIGS[rig]
    out = pathlib.Path(outdir)
    overflow = bool(spec.get("overflow"))
    plain_dir = out / "plain"
    plain, _ = image_process(image_command(binary, plain_dir, rig), plain_dir, summary, deadline, "plain run: ")
    variant, parsed = image_process(variant_image_command(binary, out, rig), out, summary, deadline, "", overflow)
    summary["returncode"] = variant.returncode
    summary["check_frames"] = [line["frame"] for line in parsed[0]]
    summary["deferred_draws"] = deferred_draws(variant.report)
    if rig == "sparse-apple9":
        capabilities = ((variant.report or {}).get("hardware") or {}).get("effective_capabilities")
        if capabilities != "apple9":
            raise InvalidRun(f"hardware.effective_capabilities is {capabilities!r}, expected 'apple9'")
    if spec.get("background"):
        background_process(variant_background_command(binary, out, rig), out / "background", summary, deadline, overflow)
    reasons = []
    if overflow:
        for name in (f"dump/pool-{IMAGE_CHECK_FRAME}.bin", f"dump/order-{IMAGE_CHECK_FRAME}.bin"):
            if (out / name).read_bytes() != (plain_dir / name).read_bytes():
                reasons.append(f"{name} differs from the plain run's")
        drawn = [((run.report or {}).get("particles") or {}).get("drawn_last") for run in (variant, plain)]
        if not all(is_count(value) for value in drawn):
            raise InvalidRun(f"particles.drawn_last is {drawn[0]!r} / {drawn[1]!r}: missing or not an integer")
        summary["drawn_last"] = drawn[0]
        if drawn[0] != drawn[1]:
            reasons.append(f"particles.drawn_last {drawn[0]} differs from the plain run's {drawn[1]}")
    if spec.get("background"):
        problem = par4_problem(reference_judge(out, summary))
        if problem:
            reasons.append(problem)
    if not overflow:
        eight, bitwise = pixels_8bit(out / "engine.pfm", plain_dir / "engine.pfm")
        summary["facts"].update({"pixels_8bit": eight, "pixels_bitwise": bitwise})
        if eight:
            reasons.append(f"{eight} pixels differ at 8 bit from the plain capture")
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


def run_identity_rig(binary, outdir, rig, control, summary, deadline):
    out = pathlib.Path(outdir)
    result, parsed = image_process(variant_image_command(binary, out, rig), out, summary, deadline, "", identity=True)
    summary["returncode"] = result.returncode
    summary["check_frames"] = [line["frame"] for line in parsed[0]]
    summary["deferred_draws"] = deferred_draws(result.report)
    background_process(background_command(binary, out, rig), out / "background", summary, deadline)
    judge = reference_judge(out, summary)
    reason = f"declared: p99 {judge['p99']:.4g} max {judge['max']:.4g} (not gated)" + (", void ROI" if judge["void"] else "")
    return EXIT_MET, reason


def late_facts(text):
    """(activation lines as [F, N, measured], gate dict) of the late run's log, or InvalidRun without them (frozen f of brief 33b1)."""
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
    """One `particle_resim_cli --dump` run (31c's pattern, the timeout the smaller of CLI_TIMEOUT_SECONDS and the remaining budget)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise InvalidRun(f"the {getattr(deadline, 'budget', BUDGET_SECONDS)} s budget of the invocation is exhausted before particle_resim_cli")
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


def run_late_rig(binary, outdir, rig, control, summary, deadline):
    out = pathlib.Path(outdir)
    # fallback draws must be 0 for every pipeline (R15) and a skipped particle draw is recorded, not judged (R11): deferred=False
    result, parsed = image_process(late_command(binary, out, rig), out, summary, deadline, "", deferred=False)
    summary["returncode"] = result.returncode
    summary["check_frames"] = [line["frame"] for line in parsed[0]]
    summary["deferred_draws"] = deferred_draws(result.report)
    if not is_count(summary["deferred_draws"]):
        raise InvalidRun(f"transparency.deferred_draws is {summary['deferred_draws']!r}: missing or not an integer")
    activations, gate = late_facts(result.text)
    summary["facts"].update({"activation": activations, "gate": gate})
    background_process(late_background_command(binary, out, rig), out / "background", summary, deadline)
    deferred_frames = ((result.report or {}).get("particles") or {}).get("deferred_frames_total")
    if not is_count(deferred_frames):
        raise InvalidRun(f"particles.deferred_frames_total is {deferred_frames!r}: missing or not an integer")
    summary["facts"]["deferred_frames_total"] = deferred_frames
    step = json.loads((out / "dump" / f"pool-{IMAGE_CHECK_FRAME}.json").read_text())["step"]
    run_cli(binary, RIGS[rig]["scene"], step, out / "cli", deadline)
    cli_pool = out / "cli" / f"pool-s{step}.bin"
    if not cli_pool.is_file():
        raise InvalidRun(f"missing: cli/pool-s{step}.bin")
    judge = reference_judge(out, summary)  # order_matches_rule false = invalid: the CLI writes no order, the rule order is the check (R10)
    reasons = []
    if deferred_frames < 1:
        reasons.append(f"particles.deferred_frames_total is {deferred_frames}, expected at least 1")
    if cli_pool.read_bytes() != (out / "dump" / f"pool-{IMAGE_CHECK_FRAME}.bin").read_bytes():
        reasons.append(f"cli/pool-s{step}.bin differs from dump/pool-{IMAGE_CHECK_FRAME}.bin (the CLI's pool at the run's step)")
    problem = par4_problem(judge)
    if problem:
        reasons.append(problem)
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


JUDGES = {"image": run_image_rig, "count": run_count_rig, "cap-surfaces": run_surfaces_rig, "repeat": run_repeat_rig,
          "image-variant": run_variant_rig, "image-identity": run_identity_rig, "image-late": run_late_rig}  # ticket 33b (brief 33b1)


def run_rig(binary, outdir, rig, control, summary):
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    budget = BUDGET_SECONDS if rig in FROZEN_RIGS else ROW_BUDGET_SECONDS  # ticket 33b (brief 33b1): the deadline comes from the row
    deadline = Deadline(time.monotonic() + budget)
    deadline.budget = budget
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
        print(f"particle image rig {rig}: " + "; ".join(problems), file=sys.stderr)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"particle image rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
