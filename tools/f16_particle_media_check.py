#!/usr/bin/env python3
"""F16 ticket 35b (brief 35b1): the backend of the PAR-6 / PAR-7 keys and of the path matrix of tools/f16_keys/35b.py.

  uv run ... python -I tools/f16_particle_media_check.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_particle_media_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock, so this file takes none.  The reference and the judges are
tools/f16_particles_reference.py (ticket 35b's model: fog `C T + L` for alpha rows and `C T` for additive ones from 17b's closed form at the
particle centre, the soft fade against the analytic floor); the model's inputs come from the run's own files (its snapshot camera, its fog export).
RIG:
  fog | fog-apple9 | fog-rt-off   PAR-6: the rig and its `--particles off` background; the reference is rendered over that background with the run's OWN
                                  fog export (`OUTDIR/fog`).  Control `fog-at-opaque-depth` (fog rig only).
  fog-additive                    acceptance: on the additive emitter's discs (the alpha particles excluded) the capture passes PAR-6's metric against
                                  the reference WITHOUT an in-scatter term and misses it against the reference WITH the term added.
  soft | soft-overflow | soft-temporal   PAR-7: the same against the analytic floor of the run's snapshot camera (its jitter included); `soft-overflow`
                                  forces the meshlet overflow (engine exit 1 by design) in the rig and its background.  Control `soft-fade-off` (soft only).
  soft-apple9 | soft-async | soft-transients   the rig and `soft`'s command as its twin: 0 px at 8 bit between the two captures.
  soft-transparency-off           a clean `--transparency off` run equal to its `--particles off` background at 0 ULP, `particles.reason`
                                  "transparency off".
  soft-late | soft-late-async     the soft emitter appears at run time (frame 60): the held frame counted, the pool against `particle_resim_cli` by step
                                  index (and, with `--pipeline-sync`, `gpu_allocations` 0); no background, no image.
  lit-reseed                      the `reseed` switch: the run and its twin without the switch: `pool-<F>.bin` byte-identical, `pool-<F>.json` identical
                                  except params_words[43] (5 in the run, 0 in the twin), `engine.pfm` different in at least one pixel.
A control invocation (`--control NAME`, OUTDIR = <key dir>/control-NAME, after the gate run of the same key) starts NO renderer process: it re-reads the
gate run's captures from OUTDIR.parent and judges them against the reference rendered with the control.
Every run is invalid (3), not a failed gate, when the evidence is not of the declared configuration (a PARTICLES FAIL, a return code that is not 0 - the
forced-overflow rigs excepted, which exit 1 by design -, fallback pipelines, a missing file, an export of another frame, a fixture whose control does not
discriminate).  Every judge or acceptance miss fails the gate (1).  A control that does not discriminate exits 0 (the runner flags it).

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks included, a failed write of summary.json
included).  Budget 270 s per invocation, 120 s per renderer process (200 s for `soft-late-async`), 30 s for the CLI.  OUTDIR/summary.json is written for
0, 1 and 3.  Every file the backend writes is under OUTDIR.  The backend never creates OUTDIR/snapshot, OUTDIR/oracle or OUTDIR/fog: the engine refuses an
existing export or oracle destination.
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
import f16_reference  # noqa: E402
import gpu_lock  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
ROW_BUDGET_SECONDS = 270  # every invocation, below the runner's 300 s (brief 35a1 R9)
ROW_PROCESS_SECONDS = 120  # every renderer process
LATE_ASYNC_PROCESS_SECONDS = 200  # `soft-late-async`: 472 + 128 frames (ticket 34's TIMEOUT_SECONDS for the same shape)
CLI_TIMEOUT_SECONDS = 30
USAGE = "usage: f16_particle_media_check.py BINARY OUTDIR RIG [--control fog-at-opaque-depth|soft-fade-off]"
FOG_FOLDER = ["--volume-oracle", "oracle", "--export-fog", "fog"]  # = tools/f16_keys/17.py:35 (17b's folder_extra; key modules are loaded by path, never imported)
JUDGE_STEP, JUDGE_PARTICLES = 120, 12  # brief 35b1 RB4: both image gates judge step 120, 12 particles (checked from the dump)
RESEED_WORD, RESEED_VALUE = 43, 5  # GPUParticleParams::corrupt (offset 172) = PARTICLE_CORRUPT_RESEED under the switch (src/renderer/gpu_types.h:1592)
CONTROL_REFERENCE = {"fog-at-opaque-depth": ref.FOG_CONTROL, "soft-fade-off": ref.SOFT_CONTROL}  # 04's control names -> the reference's `--control`
OVERFLOW_TOKENS = ("--debug-meshlets", "1", "--debug-meshlets-corrupt", "count")
LIT_TOKENS = ("--rt", "on", "--shadows", "rt", "--lighting", "restir", "--lighting-denoise", "custom", "--lighting-seed", "1")
BACKGROUND_REMOVED = ("--particle-capacity", "--particle-sort", "--debug-particles", "--debug-particles-dump", "--debug-particles-corrupt",
                      "--export-reference", "--export-reference-frame")
FOG_FILES = ("fog/params.json", "fog/integrated.bin", "fog/cells.bin")  # src/renderer/fog_export_files.h

CHECK_HEAD = re.compile(r"^PARTICLES frame (\d+) step (\d+)$")
SUMMARY_LINE = re.compile(r"^PARTICLES checks (\d+) \| failures (\d+) \| (PASS|FAIL)$")
FIELD = re.compile(r"^([a-z]+) (ok|FAIL)\b")
SORT = re.compile(r"^sort (ok|FAIL) \((?:(\d+) of (\d+), first (\d+))?(?:; )?(?:bounds gpu (\d+) (\d+) cpu (\d+) (\d+))?(?:; )?"
                  r"(?:slices (\d+), control (\d+)|identity)\)$")
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
TOTALS = re.compile(r"^TOTALS steps (\d+) capacity (\d+) alive (\d+) spawned (\d+) dropped (\d+) died (\d+)$", re.M)
ACTIVATION_LINE = re.compile(r"^TRANSPARENCY-ACTIVATION frame (\d+) \| allocations (\d+) \| measured ([01])$")  # blend_gate.h:78-86
REQUIRED_FIELDS = ("count", "order", "drops", "state")


def rig(kind, scene, frames, frame, tokens=(), removed=(), **extra):
    """One rig: its scene, `--frames`, capture frame (frames count from the first warm-up frame), the tokens that go through
    `f16_check.replace_options` and the options removed afterwards with their values (brief 35b "Frozen for brief 35b1")."""
    spec = {"kind": kind, "scene": scene, "frames": frames, "frame": frame, "tokens": tuple(tokens), "removed": tuple(removed), "controls": ()}
    spec.update(extra)
    return spec


APPLE9 = ("--force-family", "apple9")
RIGS = {
    "fog": rig("image", "particles-fog", 120, 119, fog=True, controls=("fog-at-opaque-depth",)),
    "fog-apple9": rig("image", "particles-fog", 120, 119, tokens=APPLE9, fog=True, apple9=True),
    "fog-rt-off": rig("image", "particles-fog", 120, 119, fog=True, rt_off=True),
    "fog-additive": rig("additive", "particles-fog", 120, 119, fog=True),
    "soft": rig("image", "particles-soft", 121, 120, soft=True, controls=("soft-fade-off",)),
    "soft-overflow": rig("image", "particles-soft", 121, 120, tokens=OVERFLOW_TOKENS, soft=True, overflow=True),
    "soft-apple9": rig("zero-px", "particles-soft", 121, 120, tokens=APPLE9, soft=True, apple9=True, twin="soft"),
    "soft-temporal": rig("image", "particles-soft", 121, 120, tokens=("--upscaler", "temporal"), soft=True),
    "soft-late": rig("late", "particles-soft/late=1", 56, 119, tokens=("--warmup", "64", "--debug-particles", "1"), soft=True, allocations=True,
                     seconds=ROW_PROCESS_SECONDS),
    "soft-late-async": rig("late", "particles-soft/late=1", 472, 599, tokens=("--warmup", "128", "--debug-particles", "1"),
                           removed=("--pipeline-sync",), soft=True, allocations=False, seconds=LATE_ASYNC_PROCESS_SECONDS),
    "soft-async": rig("zero-px", "particles-soft", 121, 120, tokens=("--debug-async-compute",), soft=True, twin="soft"),
    "soft-transients": rig("zero-px", "particles-soft", 121, 120, tokens=("--debug-graph-transients",), soft=True, twin="soft"),
    "soft-transparency-off": rig("transparency-off", "particles-soft", 121, 120, tokens=("--transparency", "off"),
                                 removed=("--debug-particles", "--debug-particles-dump"), soft=True),
    "lit-reseed": rig("reseed", "particles-lit-sun", 120, 119, tokens=LIT_TOKENS + ("--debug-particles-corrupt", "reseed")),
}
LIT_TWIN = rig("twin", "particles-lit-sun", 120, 119, tokens=LIT_TOKENS)  # lit-reseed's twin: the same without the corrupt switch


class InvalidRun(Exception):
    """A run (or the whole invocation) that is not evidence: exit 3."""


class Result(typing.NamedTuple):
    returncode: typing.Optional[int]
    text: str
    report: typing.Optional[dict]
    command: tuple = ()  # closure attempt 7 (WP EXCL): f16_check.process_fallback_draws judges the captured frames of this command


# --- the commands (brief 35b1 item 3; the launcher accepts them: brief 35b's doctest R6) -----------------------------------------------

def head(binary, scene, resolution, frames):  # copied from tools/f16_particle_light_check.py (35a1)
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", resolution,
            "--frames", str(frames), "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync",
            "--transparency", "on"]


def media_command(binary, outdir, scene, frames, frame):
    """MEDIA(SCENE, F, C): 33a1's image command with the dump of every frame F - 1 check, the capture and the snapshot at frame C."""
    out = pathlib.Path(outdir)
    return head(binary, scene, "1280x720", frames) + [
        "--particle-capacity", "4096", "--particle-sort", "on", "--debug-particles", str(frames), "--debug-particles-dump", str(out / "dump"),
        "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", str(frame), "--capture-linear-signal", "hdr",
        "--export-reference", str(out / "snapshot"), "--export-reference-frame", str(frame), "--report", str(out / "report.json")]


def fog_tokens(outdir, rt_off=False):
    """FOG (35b's `fogTokens`): the two folder values follow 17b's per-capture `folder_extra` rule through `f16_check.folder_tokens`, the first pair
    right after `--fog-homogeneous`, the second right after `--debug-lighting 1`; `rt_off` puts `--rt off --shadows off --lighting legacy` in the
    first six tokens."""
    folders = f16_check.folder_tokens({"folder_extra": FOG_FOLDER}, outdir)  # [--volume-oracle, <O>/oracle, --export-fog, <O>/fog]
    oracle, export = folders[:2], folders[2:]
    tokens = ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on",
              "--clouds", "off", "--fog-homogeneous", *oracle, "--debug-lighting", "1", *export]
    if rt_off:
        tokens[1], tokens[3], tokens[5] = "off", "off", "legacy"
    return tokens


def remove_option(command, option):  # copied from tools/f16_particle_collision_check.py: an option is matched by EQUALITY
    if option in command:
        start = command.index(option)
        end = start + 1
        while end < len(command) and not command[end].startswith("--"):
            end += 1
        del command[start:end]


def command_of(spec, binary, outdir):
    """A rig's command: MEDIA, then the rig's tokens through replace_options (in place when present, else right before `--capture-linear`), then
    the removed options."""
    tokens = (fog_tokens(outdir, bool(spec.get("rt_off"))) if spec.get("fog") else []) + list(spec["tokens"])
    command = f16_check.replace_options(media_command(binary, outdir, spec["scene"], spec["frames"], spec["frame"]), tokens)
    for option in spec["removed"]:
        remove_option(command, option)
    return command


def rig_command(binary, outdir, rig_name):
    return command_of(RIGS[rig_name], binary, outdir)


def background_command(binary, outdir, rig_name):
    """The rig's command built under `<outdir>/background` (a fog background keeps its own export and oracle directories), without the options that
    are refused with `--particles off` or useless there, and `--particles off` right before `--capture-linear`."""
    command = rig_command(binary, pathlib.Path(outdir) / "background", rig_name)
    for option in BACKGROUND_REMOVED:
        remove_option(command, option)
    return f16_check.replace_options(command, ["--particles", "off"])


def twin_command(binary, outdir, rig_name):
    """The twin of a 0-px rig (`soft`'s command) or of `lit-reseed` (the same without the switch), in `<outdir>/twin`."""
    spec = LIT_TWIN if rig_name == "lit-reseed" else RIGS[RIGS[rig_name]["twin"]]
    return command_of(spec, binary, pathlib.Path(outdir) / "twin")


# --- the log (copied from tools/f16_particle_light_check.py) ---------------------------------------------------------------------------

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


# --- one renderer process --------------------------------------------------------------------------------------------------------------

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
    return Result(returncode, log.read_text(errors="replace"), read_report_file(folder), tuple(command))


def exit_line_problems(result):
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in result.text.splitlines()) if m]
    if not exit_lines or int(exit_lines[-1]) != result.returncode:
        return [f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {result.returncode}"]
    return []


def process_problems(result):
    """Why a renderer process is not valid evidence (empty list = valid): the engine exits 1 when an oracle or lighting check fails
    (src/app/engine.cpp:2332-2337), which is an invalid run, never a gate result."""
    if result.returncode is None:
        return ["the renderer timed out"]
    if result.returncode < 0:
        return [f"return code {result.returncode}, expected 0 (killed by signal {-result.returncode})"]
    problems = exit_line_problems(result)
    if result.returncode != 0:
        problems.append(f"return code {result.returncode}, expected 0")
    draws = f16_check.process_fallback_draws(result.text, result.report, result.command)  # closure attempt 7 (WP EXCL)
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
    draws = f16_check.process_fallback_draws(result.text, result.report, result.command)  # closure attempt 7 (WP EXCL)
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


# --- the processes of a row --------------------------------------------------------------------------------------------------------------

def new_summary(rig_name, control):
    return {"rig": rig_name, "control": control, "exit": EXIT_INVALID, "returncode": None, "background_returncode": None, "reason": "",
            "commands": [], "check_frames": [], "reference": None, "judge": None, "control_discrimination": None, "deferred_draws": None,
            "facts": {"process_seconds": []}}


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


def dump_files(spec):
    """The pool files of the rig's capture frame (the dump of the one or every-frame check)."""
    frame = spec["frame"]
    return [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json"]


def rig_process(command, folder, spec, summary, deadline, label="", timeout=ROW_PROCESS_SECONDS, checks="one", files=()):
    """One run of a rig (the rig, its twin): the Result, or InvalidRun.  `checks`: "one" = one PARTICLES check at the capture frame, "late" = a check
    at every frame ending at the capture frame, "none" = no `--debug-particles`.  A soft rig holds its first frame, so its `deferred_draws` is
    recorded and not judged (a held frame is no skipped draw of the judged frame)."""
    folder = pathlib.Path(folder)
    overflow = bool(spec.get("overflow"))
    result = launch(command, folder, deadline, timeout, summary)
    problems = overflow_run_problems(result, spec["frames"]) if overflow else process_problems(result)
    if result.returncode is not None and result.returncode >= 0:
        parsed = parse_particles(result.text)
        if checks == "one":
            problems += particles_problems(result, parsed, spec["frame"])
            if not spec.get("soft"):
                problems += deferred_problems(result.report)
        elif checks == "late":
            problems += late_particles_problems(result, parsed, spec["frame"])
        problems += missing_files(folder, files)
    if problems:
        raise InvalidRun(label + "; ".join(problems))
    return result


def note_main_run(summary, result):
    summary["returncode"] = result.returncode
    checks = parse_particles(result.text)[0]
    summary["check_frames"] = [line["frame"] for line in checks]
    summary["deferred_draws"] = ((result.report or {}).get("transparency") or {}).get("deferred_draws")


def background_process(command, folder, spec, summary, deadline):
    """The `--particles off` run of a row: the result, or InvalidRun.  Forced-overflow rigs force the overflow in their background too."""
    folder = pathlib.Path(folder)
    result = launch(command, folder, deadline, ROW_PROCESS_SECONDS, summary)
    summary["background_returncode"] = result.returncode
    problems = overflow_run_problems(result, spec["frames"]) if spec.get("overflow") else process_problems(result)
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


# --- the model's inputs ------------------------------------------------------------------------------------------------------------------

def read_export(folder, frame):
    """17b's `read_fog_export` of a run's `--export-fog` directory; the exported frame must be the capture frame."""
    export = f16_reference.read_fog_export(folder)
    exported = export["params"].get("frame")
    if exported != frame:
        raise InvalidRun(f"{folder}: the fog export is of frame {exported!r}, expected the capture frame {frame}")
    return export


def read_inputs(out, frame):
    """(dump, camera, engine image) of a run; the dump must be step 120 with 12 particles (brief 35b1 RB4)."""
    out = pathlib.Path(out)
    dump = ref.read_dump(out / "dump", frame)
    if dump["step"] != JUDGE_STEP or dump["alive"] != JUDGE_PARTICLES:
        raise InvalidRun(f"the dump of frame {frame} is step {dump['step']} with {dump['alive']} particles, expected step {JUDGE_STEP} with "
                         f"{JUDGE_PARTICLES}")
    return dump, ref.read_camera(out / "snapshot"), ref.read_pfm(out / "engine.pfm")


def reference_render(dump, camera, background, export=None, control=None, **options):
    """The reference over `background`: fogged with `export` (control `fog-at-opaque` as asked) or soft against the analytic floor (control
    `soft-off`: factor 1 everywhere)."""
    if export is not None:
        return ref.render(dump, camera, background, fog=ref.particle_fog(dump, camera, export, control=control), **options)
    depth = np.full((int(camera["height"]), int(camera["width"])), np.inf) if control == ref.SOFT_CONTROL else ref.floor_depth(camera)
    return ref.render(dump, camera, background, soft=depth, **options)


def judge_text(judge, name):
    if judge["met"]:
        return None
    if judge.get("void"):
        return f"{name} void: kept fraction {judge['kept_fraction']:.4f}"
    return f"{name} p99 {judge['p99']:.4g} above the threshold {judge['threshold']}"


def note_oracle(summary, out, frame):
    """The oracle of the capture frame (RB2): PAR-6 does not judge it, a missing file is recorded."""
    path = pathlib.Path(out) / "oracle" / f"frame-{frame:06d}-view-0.json"
    summary["facts"]["oracle"] = {"path": str(path), "present": path.is_file()}


def check_apple9(spec, result):
    if spec.get("apple9"):
        capabilities = ((result.report or {}).get("hardware") or {}).get("effective_capabilities")
        if capabilities != "apple9":
            raise InvalidRun(f"hardware.effective_capabilities is {capabilities!r}, expected 'apple9'")


def main_files(spec):
    frame = spec["frame"]
    files = [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json", f"dump/order-{frame}.bin", "snapshot/scene.json", "engine.pfm"]
    return files + (list(FOG_FILES) if spec.get("fog") else [])


# --- the rows ----------------------------------------------------------------------------------------------------------------------------

def run_image_rig(binary, outdir, rig_name, summary, deadline):
    """PAR-6 / PAR-7: the rig and its background, the reference over that background, the PAR judge."""
    spec = RIGS[rig_name]
    out, frame = pathlib.Path(outdir), spec["frame"]
    result = rig_process(rig_command(binary, out, rig_name), out, spec, summary, deadline, files=main_files(spec))
    note_main_run(summary, result)
    background_process(background_command(binary, out, rig_name), out / "background", spec, summary, deadline)
    check_apple9(spec, result)
    try:
        dump, camera, engine = read_inputs(out, frame)
        background = ref.read_pfm(out / "background" / "engine.pfm")
        if spec.get("fog"):
            export = read_export(out / "fog", frame)
            note_oracle(summary, out, frame)
            summary["facts"]["export_frame"] = export["params"]["frame"]
            rendered = reference_render(dump, camera, background, export)
            judge, name = ref.par6_judge(engine, rendered), "PAR-6"
        else:
            rendered = reference_render(dump, camera, background)
            judge, name = ref.par7_judge(engine, rendered), "PAR-7"
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    summary["reference"], summary["judge"] = rendered.summary, judge
    if rendered.summary["order_matches_rule"] is not True:
        raise InvalidRun("the order file is not ticket 32's rule order for the dumped params: its own check should have failed")
    text = judge_text(judge, name)
    return (EXIT_FAILED, text) if text else (EXIT_MET, "")


def run_additive_rig(binary, outdir, rig_name, summary, deadline):
    """The additive acceptance: on the additive discs (the alpha particles excluded) the capture passes PAR-6's metric against the reference without
    an in-scatter term for the additive emitter, and exceeds the bound against the reference with the term added (`C T + L`)."""
    spec = RIGS[rig_name]
    out, frame = pathlib.Path(outdir), spec["frame"]
    result = rig_process(rig_command(binary, out, rig_name), out, spec, summary, deadline, files=main_files(spec))
    note_main_run(summary, result)
    background_process(background_command(binary, out, rig_name), out / "background", spec, summary, deadline)
    try:
        dump, camera, engine = read_inputs(out, frame)
        background = ref.read_pfm(out / "background" / "engine.pfm")
        export = read_export(out / "fog", frame)
        note_oracle(summary, out, frame)
        summary["facts"]["export_frame"] = export["params"]["frame"]
        additive = ref.look(dump)["additive"]
        if not additive.any():
            raise InvalidRun("the pool holds no additive particle: not the declared fixture")
        fog = ref.particle_fog(dump, camera, export)
        plain = ref.render(dump, camera, background, fog=fog, exclude=~additive)
        added = ref.render(dump, camera, background, fog=fog, exclude=~additive, additive_inscatter=True)
        void = plain.summary["roi_pixels"] == 0  # the judged subset is the additive discs, not the whole covered area: an empty one judges nothing
        discrimination = ref.par6_judge(added.image, plain, void=False)
        summary["facts"]["additive_discrimination"] = discrimination["p99"]
        print(f"additive discrimination: p99 {discrimination['p99']:.4g} (bound {discrimination['threshold']})")
        if discrimination["p99"] <= discrimination["threshold"]:
            raise InvalidRun(f"non-discriminating fixture: the term added to the additive emitter moves PAR-6's metric by p99 "
                             f"{discrimination['p99']:.4g}, at or below the bound {discrimination['threshold']}")
        judge_plain, judge_added = ref.par6_judge(engine, plain, void=void), ref.par6_judge(engine, added, void=void)
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    summary["reference"], summary["judge"] = plain.summary, {"plain": judge_plain, "added_term": judge_added}
    reasons = []
    if void:
        reasons.append("PAR-6 void: the additive discs leave no region of interest")
    if not judge_plain["met"] and not void:
        reasons.append(f"(a) the capture does not pass against the reference without the in-scatter term: p99 {judge_plain['p99']:.4g} above the "
                       f"threshold {judge_plain['threshold']}")
    if judge_added["met"] and not void:
        reasons.append(f"(b) the capture does not exceed the bound against the reference with the term added: p99 {judge_added['p99']:.4g}")
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


def run_zero_pixel_rig(binary, outdir, rig_name, summary, deadline):
    """The rig and `soft`'s command as its twin: 0 px at 8 bit between the two captures."""
    spec = RIGS[rig_name]
    out = pathlib.Path(outdir)
    files = [*dump_files(spec), "engine.pfm"]
    result = rig_process(rig_command(binary, out, rig_name), out, spec, summary, deadline, files=files)
    note_main_run(summary, result)
    twin = out / "twin"
    rig_process(twin_command(binary, out, rig_name), twin, RIGS[spec["twin"]], summary, deadline, "twin run: ", files=files)
    check_apple9(spec, result)
    eight, bitwise = pixels_8bit(out / "engine.pfm", twin / "engine.pfm")
    summary["facts"].update({"pixels_8bit": eight, "pixels_bitwise": bitwise})
    return (EXIT_FAILED, f"{eight} pixels differ at 8 bit from the plain soft capture") if eight else (EXIT_MET, "")


def run_transparency_off_rig(binary, outdir, rig_name, summary, deadline):
    """A clean `--transparency off` run equal to its `--particles off` background at 0 ULP."""
    spec = RIGS[rig_name]
    out = pathlib.Path(outdir)
    result = rig_process(rig_command(binary, out, rig_name), out, spec, summary, deadline, checks="none", files=["engine.pfm"])
    note_main_run(summary, result)
    background_process(background_command(binary, out, rig_name), out / "background", spec, summary, deadline)
    reason = ((result.report or {}).get("particles") or {}).get("reason")
    eight, bitwise = pixels_8bit(out / "engine.pfm", out / "background" / "engine.pfm")
    summary["facts"].update({"reason": reason, "pixels_8bit": eight, "pixels_bitwise": bitwise})
    reasons = []
    if reason != "transparency off":
        reasons.append(f"particles.reason is {reason!r}, expected 'transparency off'")
    if bitwise:
        reasons.append(f"{bitwise} pixels differ bitwise from the --particles off background ({eight} at 8 bit)")
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


def run_late_rig(binary, outdir, rig_name, summary, deadline):
    """The soft emitter appears at run time: the held frame counted, the pool against the CLI by step index, `gpu_allocations` 0 (with
    `--pipeline-sync`); the compile count is not observable (no engine counter, brief 35a1 R8)."""
    spec = RIGS[rig_name]
    out, frame = pathlib.Path(outdir), spec["frame"]
    result = rig_process(rig_command(binary, out, rig_name), out, spec, summary, deadline, timeout=spec["seconds"], checks="late",
                         files=dump_files(spec))
    note_main_run(summary, result)
    activations = [[int(v) for v in match.groups()] for match in (ACTIVATION_LINE.match(line.strip()) for line in result.text.splitlines()) if match]
    report = result.report or {}
    deferred_frames = (report.get("particles") or {}).get("deferred_frames_total")
    if not is_count(deferred_frames):
        raise InvalidRun(f"particles.deferred_frames_total is {deferred_frames!r}: missing or not an integer")
    allocations = report.get("gpu_allocations")
    if not is_count(allocations):
        raise InvalidRun(f"gpu_allocations is {allocations!r}: missing or not an integer")
    step = json.loads((out / "dump" / f"pool-{frame}.json").read_text())["step"]
    summary["facts"].update({"activation": activations, "graph_compiles": "not observable", "deferred_frames_total": deferred_frames,
                             "gpu_allocations": allocations, "step": step})
    run_cli(binary, spec["scene"], step, out / "cli", deadline)
    cli_pool = out / "cli" / f"pool-s{step}.bin"
    if not cli_pool.is_file():
        raise InvalidRun(f"missing: cli/pool-s{step}.bin")
    reasons = []
    if deferred_frames < 1:
        reasons.append(f"particles.deferred_frames_total is {deferred_frames}, expected at least 1 (the held soft frame)")
    if spec["allocations"] and allocations != 0:
        reasons.append(f"gpu_allocations {allocations}, expected 0")
    if cli_pool.read_bytes() != (out / "dump" / f"pool-{frame}.bin").read_bytes():
        reasons.append(f"cli/pool-s{step}.bin differs from dump/pool-{frame}.bin (the CLI's pool at the run's step)")
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


def run_reseed_rig(binary, outdir, rig_name, summary, deadline):
    """The `reseed` switch acts on the drawn centre only: `pool-<F>.bin` byte-identical to the twin's, `pool-<F>.json` identical except
    params_words[43] (the switch word: 5 here, 0 in the twin; anything else is not the declared configuration), the capture different."""
    spec = RIGS[rig_name]
    out, frame = pathlib.Path(outdir), spec["frame"]
    files = [*dump_files(spec), "engine.pfm"]
    result = rig_process(rig_command(binary, out, rig_name), out, spec, summary, deadline, files=files)
    note_main_run(summary, result)
    twin = out / "twin"
    rig_process(twin_command(binary, out, rig_name), twin, LIT_TWIN, summary, deadline, "twin run: ", files=files)
    documents = [json.loads((folder / "dump" / f"pool-{frame}.json").read_text()) for folder in (out, twin)]
    words = [document["params_words"][RESEED_WORD] for document in documents]
    summary["facts"]["params_word_43"] = {"reseed": words[0], "twin": words[1]}
    if words != [RESEED_VALUE, 0]:
        raise InvalidRun(f"params_words[{RESEED_WORD}] is {words[0]} in the reseed run and {words[1]} in the twin, expected {RESEED_VALUE} and 0: "
                         "not the declared configuration")
    reasons = []
    if (out / "dump" / f"pool-{frame}.bin").read_bytes() != (twin / "dump" / f"pool-{frame}.bin").read_bytes():
        reasons.append(f"dump/pool-{frame}.bin differs from the twin's: the switch must act on the drawn centre only")
    for document in documents:
        document["params_words"][RESEED_WORD] = None  # the switch word is the one allowed difference: both documents are compared with it masked
    if documents[0] != documents[1]:
        reasons.append(f"dump/pool-{frame}.json differs from the twin's in more than params_words[{RESEED_WORD}]")
    eight, bitwise = pixels_8bit(out / "engine.pfm", twin / "engine.pfm")
    summary["facts"].update({"engine_pixels_bitwise": bitwise, "engine_pixels_8bit": eight})
    if not bitwise:
        reasons.append("engine.pfm does not differ from the twin's in any pixel: the switch changed nothing")
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


def run_control(binary, outdir, rig_name, control, summary):
    """A control invocation (RB17): no renderer process; the gate run's files are read from OUTDIR.parent and judged against the reference rendered
    with the control.  The control's discrimination (PAR's metric of the control reference against the plain one over the plain reference's region of
    interest, from the BACKGROUND's export or the analytic floor) is printed first; at or below the bound the fixture is invalid."""
    spec = RIGS[rig_name]
    out = pathlib.Path(outdir)
    parent, frame = out.parent, spec["frame"]
    if out.name != f"control-{control}":
        raise InvalidRun(f"a control invocation runs in <key folder>/control-{control}, not in {out}")
    try:
        gate = json.loads((parent / "summary.json").read_text())
    except (OSError, ValueError) as error:
        raise InvalidRun(f"{parent / 'summary.json'}: the gate run left no readable summary.json ({type(error).__name__})") from error
    if not isinstance(gate, dict) or gate.get("exit") not in (EXIT_MET, EXIT_FAILED):
        raise InvalidRun(f"the gate run's summary says exit {gate.get('exit') if isinstance(gate, dict) else gate!r}: a control needs a gate run "
                         "that ended 0 or 1")
    if gate.get("rig") != rig_name:
        raise InvalidRun(f"the gate run's summary is of the rig {gate.get('rig')!r}, not {rig_name}")
    reference_control = CONTROL_REFERENCE[control]
    fog = bool(spec.get("fog"))
    problems = missing_files(parent, [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json", f"dump/order-{frame}.bin", "snapshot/scene.json",
                                      "engine.pfm", "background/engine.pfm"] + (list(FOG_FILES) + [f"background/{name}" for name in FOG_FILES] if fog else []))
    if problems:
        raise InvalidRun("; ".join(problems))
    try:
        dump, camera, engine = read_inputs(parent, frame)
        background = ref.read_pfm(parent / "background" / "engine.pfm")
        judge = ref.par6_judge if fog else ref.par7_judge
        export = read_export(parent / "fog", frame) if fog else None
        background_export = read_export(parent / "background" / "fog", frame) if fog else None
        plain = reference_render(dump, camera, background, background_export)
        controlled = reference_render(dump, camera, background, background_export, reference_control)
        discrimination = judge(controlled.image, plain)
        summary["control_discrimination"] = {"p99": discrimination["p99"], "threshold": discrimination["threshold"],
                                             "roi_pixels": discrimination["roi_pixels"]}
        print(f"control discrimination: p99 {discrimination['p99']:.4g} (bound {discrimination['threshold']}) for {control}")
        if discrimination["p99"] <= discrimination["threshold"]:
            raise InvalidRun(f"non-discriminating fixture: move the backdrop (the control's p99 {discrimination['p99']:.4g} is at or below the "
                             f"bound {discrimination['threshold']})")
        control_reference = reference_render(dump, camera, background, export, reference_control)
        judged = judge(engine, control_reference)
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    summary["reference"], summary["judge"] = control_reference.summary, judged
    if judged["void"]:
        raise InvalidRun(f"void: kept fraction {judged['kept_fraction']:.4f} (a void region of interest is not the control's failure)")
    if judged["met"]:
        return EXIT_MET, "the control did not discriminate"
    return EXIT_FAILED, "the control fails the gate, as it must"


JUDGES = {"image": run_image_rig, "additive": run_additive_rig, "zero-px": run_zero_pixel_rig, "transparency-off": run_transparency_off_rig,
          "late": run_late_rig, "reseed": run_reseed_rig}


def run_rig(binary, outdir, rig_name, control, summary):
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    if control:
        return run_control(binary, outdir, rig_name, control, summary)
    deadline = Deadline(time.monotonic() + ROW_BUDGET_SECONDS)
    deadline.budget = ROW_BUDGET_SECONDS
    return JUDGES[RIGS[rig_name]["kind"]](binary, outdir, rig_name, summary, deadline)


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
    binary, outdir, rig_name = arguments
    if rig_name not in RIGS:
        return f"unknown rig {rig_name!r} (one of {', '.join(RIGS)})"
    if control is not None and control not in RIGS[rig_name]["controls"]:
        return f"the control {control!r} is not defined for the rig {rig_name} (its controls: {', '.join(RIGS[rig_name]['controls']) or 'none'})"
    if not pathlib.Path(binary).is_file():
        return f"BINARY {binary!r} is not a file"
    return binary, outdir, rig_name, control


def one_line(text):
    return " ".join(str(text).split())


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig_name, control = parsed
    summary = new_summary(rig_name, control)
    run_error = write_error = None
    try:
        verdict, reason = run_rig(binary, outdir, rig_name, control, summary)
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
        print(f"particle media rig {rig_name}: " + "; ".join(problems), file=sys.stderr)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"particle media rig {rig_name}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
