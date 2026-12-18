#!/usr/bin/env python3
"""F16 ticket 34 (runner side, brief 34b): the backend of the particle collision keys of tools/f16_keys/34.py (`particles-bounce`, ...).

  python3 -I tools/f16_particle_collision_check.py BINARY OUTDIR RIG [--control restitution-1|onscreen]

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_particle_collision_check.sh while it holds the GPU lock, so
this file takes no lock.  It runs ONE renderer process of the rig (two for the byte-identity rows: the plain lit run first) with the
particle self-check `--debug-particles 1` and the dump of every check frame, and for the PAR-3 rigs one `particle_resim_cli` run (the
declared scheme against the analytic plane y = 0, with a dump of every step next to the engine binary).

  RIG      bounce | lit | overflow | apple9 | frustum | temporal | mirrored | late | late-async   gate PAR-3 (G1..G5 of the brief)
           offscreen                                             nothing collides off screen (acceptance)
           lit-fog | lit-async | lit-transients                  dumps byte-identical to the plain lit run (acceptance)
           transparency-off                                      no "Particle step", no "Opaque depth copy" in the graph (acceptance)
  control  restitution-1 (bounce, lit): the reference runs with restitution 1; the gate must fail (exit 1)
           onscreen (offscreen): the emitter is on screen; `collided_total > 0` fails the acceptance (exit 1)

The threshold is `gates.par3.max_fraction_of_fall_height` of tools/f16_thresholds.json (times the fall height read from the dump's
emitter words); the resting tolerance is `PARTICLE_REST_TOLERANCE` of src/renderer/gpu_types.h.

Exit status: 0 gate met, 1 gate failed (for a control: it fails, as required), 2 usage (wrong arguments, unknown rig or control, a
control with a rig it is not defined for, no `particle_resim_cli` next to BINARY, the threshold or the tolerance missing), 3 invalid
run (timeout, signal, a return code or EXIT line that disagrees, fallback pipelines, no report, a malformed line, forced Apple9 or
overflow not effective, a dump or CLI file unreadable or missing, a particle whose life the run did not cover, a control that failed
in another field, any exception of the backend).  For the verdicts 0, 1 and 3 the backend writes OUTDIR/summary.json (the runner
refuses exit 0 without it).
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 200  # one renderer + one CLI run (CLI_TIMEOUT_SECONDS) stays below the runner's 300 s
TIMEOUT_WITH_BASE_SECONDS = 135  # two renderer runs: 2 x 135 stays below the runner's 300 s
CLI_TIMEOUT_SECONDS = 30
USAGE = "usage: f16_particle_collision_check.py BINARY OUTDIR RIG [--control restitution-1|onscreen]"

LIT_TOKENS = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--lighting-denoise", "custom"]


def rig(scene, kind="par3", frames=256, warmup=0, tokens=(), omit=(), base=None):
    return {"scene": scene, "kind": kind, "frames": frames, "warmup": warmup, "tokens": list(tokens), "omit": list(omit), "base": base}


RIGS = {
    "bounce": rig("particles-bounce"),
    "lit": rig("particles-bounce-lit", tokens=LIT_TOKENS),
    "overflow": rig("particles-bounce", tokens=["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]),
    "apple9": rig("particles-bounce", tokens=["--force-family", "apple9"]),
    "frustum": rig("particles-bounce", tokens=["--meshlet-cull", "frustum"]),
    "temporal": rig("particles-bounce", tokens=["--upscaler", "temporal"]),
    "mirrored": rig("particles-bounce/mirror=1"),
    "late": rig("particles-bounce-late", warmup=64),
    "late-async": rig("particles-bounce-late", frames=472, warmup=128, omit=["--pipeline-sync"]),
    "offscreen": rig("particles-bounce-offscreen", kind="offscreen"),
    "lit-fog": rig("particles-bounce-lit", kind="identity", tokens=LIT_TOKENS + ["--fog", "on"], base="lit"),
    "lit-async": rig("particles-bounce-lit", kind="identity", tokens=LIT_TOKENS + ["--debug-async-compute"], base="lit"),
    "lit-transients": rig("particles-bounce-lit", kind="identity", tokens=LIT_TOKENS + ["--debug-graph-transients"], base="lit"),
    "transparency-off": rig("particles-bounce", kind="graph", tokens=["--transparency", "off"],
                            omit=["--debug-particles", "--debug-particles-dump"]),
}
CONTROLS = {"restitution-1": ("bounce", "lit"), "onscreen": ("offscreen",)}  # control -> the rigs it is defined for
ONSCREEN_SCENE = "particles-bounce-offscreen/onscreen=1"

RECORD = struct.Struct("<3ff3ffIIfI")  # position[3], age, velocity[3], lifetime, birthIndex, emitter, size, flags (48 bytes)
BOUNCED = 2  # PARTICLE_FLAG_BOUNCED
EVALUATED_SLOT = 0
EVALUATED_BIRTHS = range(8)
PLANE_Y = 0.0  # the analytic plane of the CLI (`--plane-collider 0`) and the floor of every rig
OFFSCREEN_BORN_STEP, OFFSCREEN_CHECK_STEP = 59, 120
GPU_TYPES = HERE.parent / "src" / "renderer" / "gpu_types.h"
REST_TOLERANCE = re.compile(r"PARTICLE_REST_TOLERANCE = ([0-9.eE+-]+)f;")

CHECK_HEAD = re.compile(r"^PARTICLES frame (\d+) step (\d+)$")
SUMMARY_LINE = re.compile(r"^PARTICLES checks (\d+) \| failures (\d+) \| (PASS|FAIL)$")
FIELD = re.compile(r"^([a-z]+) (ok|FAIL)\b")
SKIPPED = re.compile(r"^state ok \((\d+) skipped: depth collision\)")
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
TOTALS = re.compile(r"^TOTALS steps (\d+) capacity (\d+) alive (\d+) spawned (\d+) dropped (\d+) died (\d+)$", re.M)
REQUIRED_FIELDS = ("count", "order", "drops", "state")


class Invalid(Exception):
    """An invalid run (exit 3): the evidence cannot be trusted either way."""


def remove_option(command, option):
    if option in command:
        start = command.index(option)
        end = start + 1
        while end < len(command) and not command[end].startswith("--"):
            end += 1
        del command[start:end]


def fixture(binary, folder, scene, frames, warmup):
    """The command of the brief, in its order (the rig tokens replace an option in place or are appended)."""
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720",
            "--frames", str(frames), "--warmup", str(warmup), "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing",
            "--pipeline-sync", "--transparency", "on", "--particle-capacity", "4096", "--debug-particles", "1",
            "--debug-particles-dump", str(pathlib.Path(folder) / "dump")]


def build_command(binary, folder, rig_name, control=None):
    spec = RIGS[rig_name]
    folder = pathlib.Path(folder)
    scene = ONSCREEN_SCENE if control == "onscreen" else spec["scene"]
    command = fixture(binary, folder, scene, spec["frames"], spec["warmup"])
    tokens = spec["tokens"] + (["--dump-graph", str(folder / "graph.dot")] if spec["kind"] == "graph" else [])
    if tokens:
        command = f16_check.replace_options(command, tokens)
    for option in spec["omit"]:
        remove_option(command, option)
    return command + ["--report", str(folder / "report.json")]


# --- the log -----------------------------------------------------------------------------------------------------------------------

def parse_check(line):
    """A check line as {frame, step, fields, verdict, skipped}, or None when it is malformed (all four fields `<name> ok|FAIL`)."""
    parts = line.split(" | ")
    head = CHECK_HEAD.match(parts[0]) if len(parts) >= 3 else None
    verdict = parts[-1].strip()
    if head is None or verdict not in ("PASS", "FAIL"):
        return None
    fields, skipped = {}, 0
    for part in parts[1:-1]:
        match = FIELD.match(part)
        if match is None:
            return None
        fields[match.group(1)] = match.group(2)
        note = SKIPPED.match(part)
        if note:
            skipped = int(note.group(1))
    if any(name not in fields for name in REQUIRED_FIELDS):
        return None
    return {"frame": int(head.group(1)), "step": int(head.group(2)), "fields": fields, "verdict": verdict, "skipped": skipped}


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


def check_failed(check):
    return check["verdict"] == "FAIL" or any(value == "FAIL" for value in check["fields"].values())


def read_report_file(folder):
    try:
        return f16_check.read_report(folder)
    except (OSError, ValueError):
        return None


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def invalid_reason(rig_name, timeout, returncode, text, report, parsed, command=()):
    """Why one renderer run is not valid evidence (None = valid): the rules of every rig."""
    checks, summaries, malformed = parsed
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in text.splitlines()) if m]
    if returncode is None:
        return f"the renderer timed out after {timeout} s"
    if returncode < 0 or returncode > 1:
        return f"return code {returncode}"
    if not exit_lines or int(exit_lines[-1]) != returncode:
        return f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}"
    draws = f16_check.process_fallback_draws(text, report, command)  # closure attempt 7 (WP EXCL): the captured frames' window
    if draws is None or draws > 0:
        return f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines"
    if report is None:
        return "no readable report.json"
    if malformed:
        return f"malformed PARTICLES line: {malformed[0][:120]}"
    if rig_name == "apple9":
        effective = str(((report.get("hardware") or {}).get("effective_capabilities", ""))).lower()
        if "apple9" not in effective:
            return "hardware.effective_capabilities is not apple9"
    if rig_name == "overflow":
        spec = RIGS[rig_name]
        without = "\n".join(line for line in text.splitlines() if not line.startswith("PARTICLES"))
        problems = f16_check.overflow_problems(returncode, without, report, spec["frames"] + spec["warmup"])
        if problems:
            return "forced overflow: " + "; ".join(problems)
    elif returncode == 1 and not any(check["verdict"] == "FAIL" for check in checks):
        return "exit 1 without a PARTICLES ... | FAIL line"
    if returncode == 0 and (any(check_failed(check) for check in checks) or any(f > 0 or v == "FAIL" for _, f, v in summaries)):
        return "exit 0 although a PARTICLES line reports FAIL"
    return None


def execute(binary, folder, rig_name, control, timeout, label="", facts=None):
    """One renderer process of `folder`: {returncode, text, report, parsed}; an invalid run raises Invalid."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    command = build_command(binary, folder, rig_name, control)
    returncode = None
    with (folder / "engine.log").open("wb") as output:
        try:
            returncode = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    if facts is not None:
        facts["returncode"] = returncode
    text = (folder / "engine.log").read_text(errors="replace")
    report = read_report_file(folder)
    parsed = parse_particles(text)
    reason = invalid_reason(rig_name, timeout, returncode, text, report, parsed, command)
    if reason:
        raise Invalid((label + ": " if label else "") + reason)
    return {"returncode": returncode, "text": text, "report": report, "parsed": parsed}


# --- the dumps and the CLI ---------------------------------------------------------------------------------------------------------

def read_records(path):
    data = path.read_bytes()
    if len(data) % RECORD.size:
        raise Invalid(f"{path.name}: {len(data)} bytes is not a multiple of {RECORD.size}")
    records = []
    for offset in range(0, len(data), RECORD.size):
        px, py, pz, _age, _vx, _vy, _vz, _life, birth, emitter, size, flags = RECORD.unpack_from(data, offset)
        records.append({"slot": emitter & 0xFFFF, "birth": birth, "position": (px, py, pz), "size": size, "flags": flags})
    return records


def load_dump(folder, check):
    frame = check["frame"]
    binary_file, document_file = folder / f"pool-{frame}.bin", folder / f"pool-{frame}.json"
    if not binary_file.is_file():
        raise Invalid(f"{binary_file.name} is missing")
    try:
        document = json.loads(document_file.read_text())
    except (OSError, ValueError) as error:
        raise Invalid(f"{document_file.name}: {type(error).__name__}: {error}") from error
    if not isinstance(document, dict) or document.get("frame") != frame or document.get("step") != check["step"]:
        raise Invalid(f"{document_file.name} does not belong to the check line of frame {frame} step {check['step']}")
    return {"frame": frame, "step": check["step"], "words": document.get("emitter_words"), "records": read_records(binary_file)}


def float_of(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def fall_height(dump):
    """H = the emitter's world y (word 13) - its sizeStart (word 28) - the plane height, from the dump's emitter words."""
    try:
        words = dump["words"][0]
        height = float_of(words[13]) - float_of(words[28]) - PLANE_Y
    except (TypeError, IndexError, KeyError, struct.error) as error:
        raise Invalid(f"no usable emitter words in the dump of step {dump['step']} ({type(error).__name__})") from error
    if not height > 0:
        raise Invalid(f"fall height {height} is not positive")
    return height


def evaluated(records):
    return {r["birth"]: r for r in records if r["slot"] == EVALUATED_SLOT and r["birth"] in EVALUATED_BIRTHS}


def spans(dumps):
    """birthIndex -> (first step, last step) of each evaluated particle; a life the dumps did not cover is invalid."""
    found = {}
    for birth in EVALUATED_BIRTHS:
        present = [birth in evaluated(d["records"]) for d in dumps]
        first = present.index(True) if True in present else None
        last = first
        while last is not None and last + 1 < len(present) and present[last + 1]:
            last += 1
        if first is None or last + 1 >= len(present) or any(present[last + 1:]):
            raise Invalid(f"particle {birth} of the emitter slot {EVALUATED_SLOT} was not observed from its first dump to a dump where it is absent")
        found[birth] = (dumps[first]["step"], dumps[last]["step"])
    return found


def cli_path(binary):
    return pathlib.Path(binary).parent / "particle_resim_cli"


def run_cli(binary, scene, steps, folder, control):
    """The CLI against the analytic plane with a dump of every step; anything but a clean run with a TOTALS line is invalid."""
    folder.mkdir(parents=True, exist_ok=True)
    command = [str(cli_path(binary)), "--scenario", scene, "--steps", str(steps), "--plane-collider", "0", "--dump", str(folder), "--dump-steps"]
    if control == "restitution-1":
        command += ["--restitution", "1"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=CLI_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        raise Invalid(f"particle_resim_cli --steps {steps} timed out after {CLI_TIMEOUT_SECONDS} s") from None
    except OSError as error:
        raise Invalid(f"particle_resim_cli did not run ({type(error).__name__}: {error})") from error
    if done.returncode != 0:
        raise Invalid(f"particle_resim_cli --steps {steps} exited {done.returncode}: {done.stderr.strip()[:200]}")
    match = TOTALS.search(done.stdout)
    if not match:
        raise Invalid(f"particle_resim_cli --steps {steps} printed no TOTALS line")
    if int(match.group(1)) != steps:
        raise Invalid(f"particle_resim_cli printed TOTALS for step {match.group(1)}, asked for {steps}")


def par3_fraction():
    gates = f16_check.THRESHOLDS.get("gates") or {}
    value = (gates.get("par3") or {}).get("max_fraction_of_fall_height")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def rest_tolerance():
    try:
        match = REST_TOLERANCE.search(GPU_TYPES.read_text())
    except OSError:
        return None
    return float(match.group(1)) if match else None


def collided_total(report):
    value = (report.get("particles") or {}).get("collided_total")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


# --- the gates ---------------------------------------------------------------------------------------------------------------------

def failing_line_reasons(checks):
    for check in checks:
        if check_failed(check):
            return [f"frame {check['frame']}: the check line reports {check['verdict']} (fields {[n for n, v in check['fields'].items() if v == 'FAIL']})"]
    return []


def line_reasons(checks, summaries, report, dumps):
    """G1: every line PASS, the state skipped for the colliding emitter, one summary line, the report's counts."""
    reasons = failing_line_reasons(checks)
    alive = {d["frame"]: len(d["records"]) for d in dumps}
    for check in checks:
        if alive[check["frame"]] > 0 and check["skipped"] <= 0:
            reasons.append(f"frame {check['frame']}: the state field has no `(K skipped: depth collision)` note with {alive[check['frame']]} particles alive")
            break
    if len(summaries) != 1 or summaries[0] != (len(checks), 0, "PASS"):
        reasons.append(f"the summary lines {summaries}, expected exactly one `checks {len(checks)} | failures 0 | PASS`")
    particles = report.get("particles") or {}
    if particles.get("checks") != len(checks):
        reasons.append(f"particles.checks is {particles.get('checks')}, expected {len(checks)}")
    if particles.get("check_failures") != 0:
        reasons.append(f"particles.check_failures is {particles.get('check_failures')}, expected 0")
    return reasons


def evaluate_par3(binary, outdir, rig_name, control, run, facts):
    spec = RIGS[rig_name]
    checks, summaries, _ = run["parsed"]
    report = run["report"]
    if not checks:
        if control:
            raise Invalid("no PARTICLES check line ran")
        return EXIT_FAILED, "no PARTICLES check line ran"
    dumps = sorted((load_dump(outdir / "dump", c) for c in checks), key=lambda d: d["step"])
    facts["steps"] = {"first": dumps[0]["step"], "last": dumps[-1]["step"], "count": len(dumps)}
    facts["collided_total"] = collided_total(report)
    height = fall_height(dumps[0])
    bound = par3_fraction() * height
    facts["fall_height_m"], facts["bound_m"] = height, bound
    reasons = line_reasons(checks, summaries, report, dumps)
    if control and reasons:
        raise Invalid(f"control {control}: the check lines fail in another field than the control's: {reasons[0]}")
    life = spans(dumps)
    facts["evaluated"] = [{"birthIndex": b, "first_step": first, "last_step": last} for b, (first, last) in life.items()]

    cli_dir = outdir / "cli"
    run_cli(binary, spec["scene"], dumps[-1]["step"], cli_dir, control)
    sequence, error, worst, lowest = [], 0.0, None, None
    for dump in dumps:
        reference_file = cli_dir / f"pool-s{dump['step']}.bin"
        if not reference_file.is_file():
            raise Invalid(f"particle_resim_cli wrote no {reference_file.name}")
        reference = read_records(reference_file)
        facts["files_compared"].append(f"pool-{dump['frame']}.bin")
        if [(r["slot"], r["birth"]) for r in dump["records"]] != [(r["slot"], r["birth"]) for r in reference]:
            sequence.append(dump["step"])
        mine, theirs = evaluated(dump["records"]), evaluated(reference)
        for birth, record in mine.items():
            low = record["position"][1] - record["size"]
            lowest = low if lowest is None else min(lowest, low)
            if birth in theirs:
                distance = math.dist(record["position"], theirs[birth]["position"])
                if worst is None or distance > error:
                    error, worst = distance, {"step": dump["step"], "birthIndex": birth}
    facts["max_error_m"], facts["worst"], facts["min_y_m"] = error, worst, lowest
    if sequence:
        reasons.append(f"G2: the (emitter slot, birthIndex) sequence differs from the CLI's at step {sequence[0]} ({len(sequence)} dumps)")
    if control:
        if sequence:
            raise Invalid(f"control {control}: the particle sequence differs from the CLI's at step {sequence[0]}")
        if error > bound:
            return EXIT_FAILED, f"control {control}: max position error {error:.5f} m exceeds the bound {bound:.5f} m, as required"
        return EXIT_MET, ""
    if error > bound:
        reasons.append(f"G3: max position error {error:.5f} m (step {worst['step']}, particle {worst['birthIndex']}) exceeds the bound {bound:.5f} m")
    tolerance = rest_tolerance()
    if rig_name == "bounce" and lowest is not None and lowest < -tolerance:
        reasons.append(f"G4: an evaluated particle's lowest point is {lowest:.5f} m, below -{tolerance} m")
    if not (facts["collided_total"] or 0) > 0:
        reasons.append(f"particles.collided_total is {facts['collided_total']}, expected > 0")
    if rig_name == "late" and report.get("gpu_allocations") != 0:
        reasons.append(f"gpu_allocations is {report.get('gpu_allocations')}, expected 0 (O7)")
    if rig_name == "late-async" and not ((report.get("particles") or {}).get("deferred_frames_total") or 0) >= 1:
        reasons.append("particles.deferred_frames_total is 0: the run held no frame")
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def evaluate_offscreen(outdir, control, run, facts):
    checks = run["parsed"][0]
    dumps = sorted((load_dump(outdir / "dump", c) for c in checks), key=lambda d: d["step"])
    if dumps:
        facts["steps"] = {"first": dumps[0]["step"], "last": dumps[-1]["step"], "count": len(dumps)}
    collided = collided_total(run["report"])
    facts["collided_total"] = collided
    if collided is None:
        raise Invalid("no particles.collided_total in the report")
    if control == "onscreen":
        if failing_line_reasons(checks):
            raise Invalid("control onscreen: a check line fails")
        if collided > 0:
            return EXIT_FAILED, f"control onscreen: collided_total is {collided}, the acceptance fails, as required"
        return EXIT_MET, ""
    reasons = failing_line_reasons(checks)
    if collided != 0:
        reasons.append(f"particles.collided_total is {collided}, expected 0")
    if any(r["flags"] & BOUNCED for d in dumps for r in d["records"]):
        reasons.append("a particle carries PARTICLE_FLAG_BOUNCED")
    by_step = {d["step"]: d for d in dumps}
    if OFFSCREEN_BORN_STEP not in by_step or OFFSCREEN_CHECK_STEP not in by_step:
        raise Invalid(f"no dump of step {OFFSCREEN_BORN_STEP} or of step {OFFSCREEN_CHECK_STEP}")
    later = {(r["slot"], r["birth"]): r for r in by_step[OFFSCREEN_CHECK_STEP]["records"]}
    for record in by_step[OFFSCREEN_BORN_STEP]["records"]:
        found = later.get((record["slot"], record["birth"]))
        if found is None or not found["position"][1] < PLANE_Y:
            reasons.append(f"particle {record['birth']} born before step {OFFSCREEN_BORN_STEP + 1} is not below y = 0 at step {OFFSCREEN_CHECK_STEP}")
            break
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def dump_names(folder):
    folder = pathlib.Path(folder)
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def evaluate_identity(outdir, run, base, facts):
    reasons = failing_line_reasons(run["parsed"][0]) + [f"base run: {r}" for r in failing_line_reasons(base["parsed"][0])]
    mine, theirs = dump_names(outdir / "dump"), dump_names(outdir / "base" / "dump")
    if not any(name.endswith(".bin") for name in mine + theirs):
        raise Invalid("no dump file in either run")
    if mine != theirs:
        reasons.append(f"the dump files differ: only in the run {sorted(set(mine) - set(theirs))[:4]}, only in the base {sorted(set(theirs) - set(mine))[:4]}")
    for name in sorted(set(mine) & set(theirs)):
        if not name.endswith(".bin"):
            continue
        facts["files_compared"].append(name)
        if (outdir / "dump" / name).read_bytes() != (outdir / "base" / "dump" / name).read_bytes():
            reasons.append(f"{name} differs from the base run's")
            break
    facts["collided_total"] = collided_total(run["report"])
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def evaluate_graph(outdir, run, facts):
    reasons = []
    if run["parsed"][0] or run["parsed"][1]:
        reasons.append("a PARTICLES line was printed")
    if run["returncode"] != 0:
        reasons.append(f"return code {run['returncode']}, expected 0")
    if (run["report"].get("particles") or {}).get("effective") is not False:
        reasons.append("particles.effective is not false")
    graph = outdir / "graph.dot"
    if not graph.is_file() or not graph.read_text().strip():
        raise Invalid("graph.dot is missing or empty")
    text = graph.read_text()
    for name in ("Particle step", "Opaque depth copy"):
        if name in text:
            reasons.append(f"the graph contains {name!r}")
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def evaluate(binary, outdir, rig_name, control, facts):
    spec = RIGS[rig_name]
    timeout = TIMEOUT_WITH_BASE_SECONDS if spec["base"] else TIMEOUT_SECONDS
    base = execute(binary, outdir / "base", spec["base"], None, timeout, "base run") if spec["base"] else None
    run = execute(binary, outdir, rig_name, control, timeout, facts=facts)
    if spec["kind"] == "par3":
        return evaluate_par3(binary, outdir, rig_name, control, run, facts)
    if spec["kind"] == "offscreen":
        return evaluate_offscreen(outdir, control, run, facts)
    if spec["kind"] == "identity":
        return evaluate_identity(outdir, run, base, facts)
    return evaluate_graph(outdir, run, facts)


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
    binary, outdir, rig_name = arguments
    if rig_name not in RIGS:
        return f"unknown rig {rig_name!r} (one of {', '.join(RIGS)})"
    if control is not None and control not in CONTROLS:
        return f"unknown control {control!r} (one of {', '.join(CONTROLS)})"
    if control is not None and rig_name not in CONTROLS[control]:
        return f"the control {control} is defined for the rigs {', '.join(CONTROLS[control])} only"
    return binary, outdir, rig_name, control


def new_facts(rig_name, control):
    return {"rig": rig_name, "control": control, "exit": EXIT_INVALID, "returncode": None, "steps": {"first": None, "last": None, "count": 0},
            "fall_height_m": None, "bound_m": None, "max_error_m": None, "worst": None, "min_y_m": None, "collided_total": None,
            "evaluated": [], "files_compared": [], "reason": ""}


def preflight(binary, rig_name):
    """An error text for a usage error (the environment is wrong, no run is meaningful), else None."""
    if RIGS[rig_name]["kind"] != "par3":
        return None
    if par3_fraction() is None:
        return "gates.par3.max_fraction_of_fall_height is missing from tools/f16_thresholds.json"
    if rest_tolerance() is None:
        return f"no PARTICLE_REST_TOLERANCE in {GPU_TYPES}"
    if not cli_path(binary).is_file():
        return f"no particle_resim_cli next to {binary}"
    return None


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig_name, control = parsed
    problem = preflight(binary, rig_name)
    if problem:
        print(f"{USAGE}\nerror: {problem}", file=sys.stderr)
        return EXIT_USAGE
    facts = new_facts(rig_name, control)
    try:
        return run(binary, pathlib.Path(outdir), rig_name, control, facts)
    except Exception as error:  # a crash of the backend is an invalid run (3), never a failed gate (1)
        reason = f"{type(error).__name__}: {error}"
        print(f"particle-collision rig {rig_name}: backend crashed: {reason}", file=sys.stderr)
        try:
            pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
            write_summary(outdir, dict(facts, exit=EXIT_INVALID, reason=reason))
        except Exception as write_error:  # the exit status still says invalid; the runner then refuses the missing summary too
            print(f"particle-collision: cannot write summary.json: {type(write_error).__name__}: {write_error}", file=sys.stderr)
        return EXIT_INVALID


def run(binary, outdir, rig_name, control, facts):
    """The verdict of one rig; any exception but Invalid is turned into an invalid run by main."""
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        verdict, reason = evaluate(binary, outdir, rig_name, control, facts)
    except Invalid as error:
        verdict, reason = EXIT_INVALID, str(error)
    facts["exit"], facts["reason"] = verdict, reason
    write_summary(outdir, facts)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"particle-collision rig {rig_name}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
