#!/usr/bin/env python3
"""The backend of the particle collision keys of tools/f16_keys/34.py (`particles-bounce`, ...).

  python3 -I tools/f16_particle_collision_check.py BINARY OUTDIR RIG [--control restitution-1|onscreen]

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_particle_collision_check.sh while it holds the GPU lock, so
this file takes no lock.  It runs ONE renderer process of the rig (two for the byte-identity rows: the plain lit run first) with the
particle self-check `--debug-particles 1` and the dump of every check frame, and for the PAR-3 rigs one `particle_resim_cli` run (the
declared scheme against the analytic plane y = 0, with a dump of every step next to the engine binary).

  RIG      bounce | lit | overflow | apple9 | frustum | temporal | mirrored | late | late-async   gate PAR-3 (G1..G5)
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
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_run import EXIT_FAILED, EXIT_MET, InvalidRun, run_tool  # noqa: E402
import f16_check  # noqa: E402
from particle_run import (check_rig, cli_path, field_failed, invalid_reason, is_count, parse_particles, remove_options,  # noqa: E402
                          run_cli, run_renderer, scene_command)

TIMEOUT_SECONDS = 200  # one renderer + one CLI run of 30 s stays below the runner's 300 s
TIMEOUT_WITH_BASE_SECONDS = 135  # two renderer runs: 2 x 135 stays below the runner's 300 s
USAGE = "usage: f16_particle_collision_check.py BINARY OUTDIR RIG [--control restitution-1|onscreen]"

LIT_TOKENS = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--lighting-denoise", "custom"]


def rig(scene, kind="par3", frames=256, warmup=0, tokens=(), omit=(), base=None, controls=()):
    return {"scene": scene, "kind": kind, "frames": frames, "warmup": warmup, "tokens": list(tokens), "omit": omit, "base": base,
            "controls": controls}


RIGS = {
    "bounce": rig("particles-bounce", controls=("restitution-1",)),
    "lit": rig("particles-bounce-lit", tokens=LIT_TOKENS, controls=("restitution-1",)),
    "overflow": rig("particles-bounce", tokens=["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]),
    "apple9": rig("particles-bounce", tokens=["--force-family", "apple9"]),
    "frustum": rig("particles-bounce", tokens=["--meshlet-cull", "frustum"]),
    "temporal": rig("particles-bounce", tokens=["--upscaler", "temporal"]),
    "mirrored": rig("particles-bounce/mirror=1"),
    "late": rig("particles-bounce-late", warmup=64),
    "late-async": rig("particles-bounce-late", frames=472, warmup=128, omit=("--pipeline-sync",)),
    "offscreen": rig("particles-bounce-offscreen", kind="offscreen", controls=("onscreen",)),
    "lit-fog": rig("particles-bounce-lit", kind="identity", tokens=LIT_TOKENS + ["--fog", "on"], base="lit"),
    "lit-async": rig("particles-bounce-lit", kind="identity", tokens=LIT_TOKENS + ["--debug-async-compute"], base="lit"),
    "lit-transients": rig("particles-bounce-lit", kind="identity", tokens=LIT_TOKENS + ["--debug-graph-transients"], base="lit"),
    "transparency-off": rig("particles-bounce", kind="graph", tokens=["--transparency", "off"],
                            omit=("--debug-particles", "--debug-particles-dump")),
}
ONSCREEN_SCENE = "particles-bounce-offscreen/onscreen=1"

RECORD = struct.Struct("<3ff3ffIIfI")  # position[3], age, velocity[3], lifetime, birthIndex, emitter, size, flags (48 bytes)
BOUNCED = 2  # PARTICLE_FLAG_BOUNCED
EVALUATED_SLOT = 0
EVALUATED_BIRTHS = range(8)
PLANE_Y = 0.0  # the analytic plane of the CLI (`--plane-collider 0`) and the floor of every rig
OFFSCREEN_BORN_STEP, OFFSCREEN_CHECK_STEP = 59, 120
GPU_TYPES = HERE.parent / "src" / "renderer" / "gpu_types.h"
REST_TOLERANCE = re.compile(r"PARTICLE_REST_TOLERANCE = ([0-9.eE+-]+)f;")


def build_command(binary, folder, rig_name, control=None):
    """The rig tokens replace an option in place or are appended."""
    spec, folder = RIGS[rig_name], pathlib.Path(folder)
    command = scene_command(binary, ONSCREEN_SCENE if control == "onscreen" else spec["scene"], spec["frames"], spec["warmup"]) + [
        "--particle-capacity", "4096", "--debug-particles", "1", "--debug-particles-dump", str(folder / "dump")]
    tokens = spec["tokens"] + (["--dump-graph", str(folder / "graph.dot")] if spec["kind"] == "graph" else [])
    return remove_options(f16_check.replace_options(command, tokens), spec["omit"]) + ["--report", str(folder / "report.json")]


def execute(binary, folder, rig_name, control, timeout, facts, label=""):
    """One renderer process of `folder` (the run of the rig without `label`, or its base): (run, check lines, summary lines), or InvalidRun."""
    spec = RIGS[rig_name]
    run = run_renderer(build_command(binary, folder, rig_name, control), folder, timeout)
    if not label:
        facts["returncode"] = run.returncode
    reason = invalid_reason(run, timeout, rig_name == "apple9", spec["frames"] + spec["warmup"] if rig_name == "overflow" else None)
    if reason:
        raise InvalidRun(label + reason)
    return run, *parse_particles(run.text)[:2]


# --- the dumps and the CLI ---------------------------------------------------------------------------------------------------------

def read_records(path):
    data = path.read_bytes()
    if len(data) % RECORD.size:
        raise InvalidRun(f"{path.name}: {len(data)} bytes is not a multiple of {RECORD.size}")
    records = []
    for offset in range(0, len(data), RECORD.size):
        px, py, pz, _age, _vx, _vy, _vz, _life, birth, emitter, size, flags = RECORD.unpack_from(data, offset)
        records.append({"slot": emitter & 0xFFFF, "birth": birth, "position": (px, py, pz), "size": size, "flags": flags})
    return records


def load_dump(folder, check):
    frame = check["frame"]
    binary_file, document_file = folder / f"pool-{frame}.bin", folder / f"pool-{frame}.json"
    if not binary_file.is_file():
        raise InvalidRun(f"{binary_file.name} is missing")
    try:
        document = json.loads(document_file.read_text())
    except (OSError, ValueError) as error:
        raise InvalidRun(f"{document_file.name}: {type(error).__name__}: {error}") from error
    if not isinstance(document, dict) or document.get("frame") != frame or document.get("step") != check["step"]:
        raise InvalidRun(f"{document_file.name} does not belong to the check line of frame {frame} step {check['step']}")
    return {"frame": frame, "step": check["step"], "words": document.get("emitter_words"), "records": read_records(binary_file)}


def float_of(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def fall_height(dump):
    """H = the emitter's world y (word 13) - its sizeStart (word 28) - the plane height, from the dump's emitter words."""
    try:
        words = dump["words"][0]
        height = float_of(words[13]) - float_of(words[28]) - PLANE_Y
    except (TypeError, IndexError, KeyError, struct.error) as error:
        raise InvalidRun(f"no usable emitter words in the dump of step {dump['step']} ({type(error).__name__})") from error
    if not height > 0:
        raise InvalidRun(f"fall height {height} is not positive")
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
            raise InvalidRun(f"particle {birth} of the emitter slot {EVALUATED_SLOT} was not observed from its first dump to a dump where it is absent")
        found[birth] = (dumps[first]["step"], dumps[last]["step"])
    return found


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


def collided_total(run):
    value = run.particles("collided_total")
    return value if is_count(value) else None


# --- the gates ---------------------------------------------------------------------------------------------------------------------

def failing_line_reasons(checks):
    for check in checks:
        if field_failed(check):
            return [f"frame {check['frame']}: the check line reports {check['verdict']} (fields {[n for n, v in check['fields'].items() if v == 'FAIL']})"]
    return []


def line_reasons(run, checks, summaries, dumps):
    """G1: every line PASS, the state skipped for the colliding emitter, one summary line, the report's counts."""
    reasons = failing_line_reasons(checks)
    alive = {d["frame"]: len(d["records"]) for d in dumps}
    for check in checks:
        if alive[check["frame"]] > 0 and check["skipped"] <= 0:
            reasons.append(f"frame {check['frame']}: the state field has no `(K skipped: depth collision)` note with {alive[check['frame']]} particles alive")
            break
    if len(summaries) != 1 or summaries[0] != (len(checks), 0, "PASS"):
        reasons.append(f"the summary lines {summaries}, expected exactly one `checks {len(checks)} | failures 0 | PASS`")
    for name, expected in (("checks", len(checks)), ("check_failures", 0)):
        if run.particles(name) != expected:
            reasons.append(f"particles.{name} is {run.particles(name)}, expected {expected}")
    return reasons


def evaluate_par3(binary, outdir, rig_name, control, run, checks, summaries, facts):
    if not checks:
        if control:
            raise InvalidRun("no PARTICLES check line ran")
        return EXIT_FAILED, "no PARTICLES check line ran"
    dumps = sorted((load_dump(outdir / "dump", c) for c in checks), key=lambda d: d["step"])
    facts["steps"] = {"first": dumps[0]["step"], "last": dumps[-1]["step"], "count": len(dumps)}
    facts["collided_total"] = collided_total(run)
    height = fall_height(dumps[0])
    bound = par3_fraction() * height
    facts["fall_height_m"], facts["bound_m"] = height, bound
    reasons = line_reasons(run, checks, summaries, dumps)
    if control and reasons:
        raise InvalidRun(f"control {control}: the check lines fail in another field than the control's: {reasons[0]}")
    life = spans(dumps)
    facts["evaluated"] = [{"birthIndex": b, "first_step": first, "last_step": last} for b, (first, last) in life.items()]

    cli_dir = outdir / "cli"
    options = ["--plane-collider", "0", "--dump-steps"] + (["--restitution", "1"] if control else [])
    run_cli(binary, RIGS[rig_name]["scene"], dumps[-1]["step"], cli_dir, *options)
    sequence, error, worst, lowest = [], 0.0, None, None
    for dump in dumps:
        reference_file = cli_dir / f"pool-s{dump['step']}.bin"
        if not reference_file.is_file():
            raise InvalidRun(f"particle_resim_cli wrote no {reference_file.name}")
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
            raise InvalidRun(f"control {control}: the particle sequence differs from the CLI's at step {sequence[0]}")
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
    if rig_name == "late" and run.report.get("gpu_allocations") != 0:
        reasons.append(f"gpu_allocations is {run.report.get('gpu_allocations')}, expected 0 (O7)")
    if rig_name == "late-async" and not (run.particles("deferred_frames_total") or 0) >= 1:
        reasons.append("particles.deferred_frames_total is 0: the run held no frame")
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def evaluate_offscreen(outdir, control, run, checks, facts):
    dumps = sorted((load_dump(outdir / "dump", c) for c in checks), key=lambda d: d["step"])
    if dumps:
        facts["steps"] = {"first": dumps[0]["step"], "last": dumps[-1]["step"], "count": len(dumps)}
    collided = collided_total(run)
    facts["collided_total"] = collided
    if collided is None:
        raise InvalidRun("no particles.collided_total in the report")
    if control == "onscreen":
        if failing_line_reasons(checks):
            raise InvalidRun("control onscreen: a check line fails")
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
        raise InvalidRun(f"no dump of step {OFFSCREEN_BORN_STEP} or of step {OFFSCREEN_CHECK_STEP}")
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


def evaluate_identity(outdir, run, checks, base_checks, facts):
    reasons = failing_line_reasons(checks) + [f"base run: {r}" for r in failing_line_reasons(base_checks)]
    mine, theirs = dump_names(outdir / "dump"), dump_names(outdir / "base" / "dump")
    if not any(name.endswith(".bin") for name in mine + theirs):
        raise InvalidRun("no dump file in either run")
    if mine != theirs:
        reasons.append(f"the dump files differ: only in the run {sorted(set(mine) - set(theirs))[:4]}, only in the base {sorted(set(theirs) - set(mine))[:4]}")
    for name in sorted(set(mine) & set(theirs)):
        if not name.endswith(".bin"):
            continue
        facts["files_compared"].append(name)
        if (outdir / "dump" / name).read_bytes() != (outdir / "base" / "dump" / name).read_bytes():
            reasons.append(f"{name} differs from the base run's")
            break
    facts["collided_total"] = collided_total(run)
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def evaluate_graph(outdir, run, checks, summaries):
    reasons = []
    if checks or summaries:
        reasons.append("a PARTICLES line was printed")
    if run.returncode != 0:
        reasons.append(f"return code {run.returncode}, expected 0")
    if run.particles("effective") is not False:
        reasons.append("particles.effective is not false")
    graph = outdir / "graph.dot"
    if not graph.is_file() or not graph.read_text().strip():
        raise InvalidRun("graph.dot is missing or empty")
    text = graph.read_text()
    for name in ("Particle step", "Opaque depth copy"):
        if name in text:
            reasons.append(f"the graph contains {name!r}")
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


# --- the run -----------------------------------------------------------------------------------------------------------------------

def check_case(binary, rig_name, control):
    check_rig(RIGS, rig_name, control)
    if RIGS[rig_name]["kind"] != "par3":
        return
    if par3_fraction() is None:
        raise ValueError("gates.par3.max_fraction_of_fall_height is missing from tools/f16_thresholds.json")
    if rest_tolerance() is None:
        raise ValueError(f"no PARTICLE_REST_TOLERANCE in {GPU_TYPES}")
    if not cli_path(binary).is_file():
        raise ValueError(f"no particle_resim_cli next to {binary}")


def run_rig(binary, outdir, rig_name, control, facts):
    spec, out = RIGS[rig_name], pathlib.Path(outdir)
    facts.update({"returncode": None, "steps": {"first": None, "last": None, "count": 0}, "fall_height_m": None, "bound_m": None,
                  "max_error_m": None, "worst": None, "min_y_m": None, "collided_total": None, "evaluated": [], "files_compared": []})
    timeout = TIMEOUT_WITH_BASE_SECONDS if spec["base"] else TIMEOUT_SECONDS
    if spec["base"]:
        _, base_checks, _ = execute(binary, out / "base", spec["base"], None, timeout, facts, "base run: ")
    run, checks, summaries = execute(binary, out, rig_name, control, timeout, facts)
    if spec["kind"] == "par3":
        return evaluate_par3(binary, out, rig_name, control, run, checks, summaries, facts)
    if spec["kind"] == "offscreen":
        return evaluate_offscreen(out, control, run, checks, facts)
    if spec["kind"] == "identity":
        return evaluate_identity(out, run, checks, base_checks, facts)
    return evaluate_graph(out, run, checks, summaries)


def main(argv=None):
    return run_tool(argv, usage=USAGE, label="particle-collision rig", check=check_case, run=run_rig)


if __name__ == "__main__":
    sys.exit(main())
