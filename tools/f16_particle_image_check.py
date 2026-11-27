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
included).  Budget 280 s per invocation, 130 s per renderer process (200 s for the count run), a busy GPU is refused.  OUTDIR/summary.json is
written for 0, 1 and 3.  The backend never creates OUTDIR/snapshot: the engine refuses an existing export destination.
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
    command = head(binary, RIGS[rig]["scene"], "1920x1080", COUNT_FRAMES) + [
        "--particle-capacity", "65536", "--particle-sort", "on", "--debug-particles", str(COUNT_FRAMES),
        "--debug-particles-dump", str(out / "dump")]
    if control == "skip-group":
        command += ["--debug-particles-corrupt", "skip-group"]
    return command + ["--report", str(out / "report.json")]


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
        raise InvalidRun(f"the {BUDGET_SECONDS} s budget of the invocation is exhausted")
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
    draws = f16_check.fallback_draws(result.text)
    if draws is None or draws > 0:
        problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if result.report is None:
        problems.append("no readable report.json")
    return problems


def particles_problems(result, parsed, frame):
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
            "deferred_draws": None}


def run_image_rig(binary, outdir, rig, control, summary, deadline):
    out = pathlib.Path(outdir)
    frame = IMAGE_CHECK_FRAME
    command = image_command(binary, out, rig)
    summary["commands"].append(command)
    result = run_renderer(command, out, deadline, RUN_TIMEOUT_SECONDS)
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
    summary["commands"].append(command)
    background = run_renderer(command, background_dir, deadline, RUN_TIMEOUT_SECONDS)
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


def run_count_rig(binary, outdir, rig, control, summary, deadline):
    out = pathlib.Path(outdir)
    frame = COUNT_CHECK_FRAME
    command = count_command(binary, out, rig, control)
    summary["commands"].append(command)
    result = run_renderer(command, out, deadline, COUNT_TIMEOUT_SECONDS)
    summary["returncode"] = result.returncode
    problems = process_problems(result)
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


def run_rig(binary, outdir, rig, control, summary):
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + BUDGET_SECONDS
    runner = run_image_rig if RIGS[rig]["kind"] == "image" else run_count_rig
    return runner(binary, outdir, rig, control, summary, deadline)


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
