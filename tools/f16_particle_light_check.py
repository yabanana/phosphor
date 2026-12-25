#!/usr/bin/env python3
"""The backend of the PAR-5 keys of tools/f16_keys/35a.py: lit particles against their analytic light model.

  uv run ... python -I tools/f16_particle_light_check.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_particle_light_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock, so this file takes none.  The reference and the judges are
tools/f16_particles_reference.py (the analytic model: a lit particle shows `E_sun V / (4 pi) + Lbar`); the model's inputs come from the
fixture constants, never from the engine's dump, except on the atmosphere row.  RIG:
  sun | gi                  PAR-5 on the sun fixture / in the open DDGI furnace: two runs (byte-identical captures and lit dumps), the
                            `--particles off` background, gate (a) on the lit records, gate (b) on the composite, the lit-dump
                            acceptance, the furnace pre-check (reported).  Control `lit-forced-unlit`: one run and the background, the records'
                            light replaced by 1 and the reference rendered with light 1: both judges must fail (exit 1).
  sun-apple9 | gi-apple9    the same under --force-family apple9 (hardware.effective_capabilities must say apple9), no repeat; control
                            `lit-forced-unlit` as above.
  sun-rt-off                the same against the declared V = 1 model.
  sun-atmosphere            the same with the sun irradiance and the environment read from the dump.
  sun-clouds                one run: valid evidence, finite lit records, particles.effective; the image is published, not judged.
  sun-overflow              the plain run and the forced-overflow run: lit, pool and order dumps byte-identical.
  sun-async | sun-transients  the plain run and the variant run: 0 px at 8 bit and a byte-identical lit dump.
  sun-late-async            the same late run WITHOUT --pipeline-sync, so the lit kernels compile in the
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
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_run import EXIT_FAILED, EXIT_MET, InvalidRun, run_tool  # noqa: E402
import f16_check  # noqa: E402
import f16_particles_reference as ref  # noqa: E402
from particle_run import (Deadline, background_process, check_rig, cli_pool_reasons, deferred_problems, is_count, late_facts,  # noqa: E402
                          late_particles_problems, launch, missing_files, note_main_run, particles_problems, pixels_8bit,
                          process_problems, remove_options, require_apple9, scene_command)

ROW_BUDGET_SECONDS = 270  # every invocation, below the runner's 300 s
ROW_PROCESS_SECONDS = 120  # every renderer process
OVERFLOW_TOKENS = tuple(f16_check.OVERFLOW_ARGS)
SUN_FRAMES, GI_FRAMES = 120, 256
LATE_FRAMES, LATE_WARMUP = 56, 64
# the kernels of a run-time activation need real time to compile, so the asynchronous late run is longer than the synchronous one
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
                   "controls": ("lit-forced-unlit",)},
    "gi-apple9": {"kind": "lit", "scene": "particles-lit-gi", "light": "gi", "tokens": LIGHT_TOKENS["gi"] + ("--force-family", "apple9"),
                  "frames": GI_FRAMES, "apple9": True, "rt": True, "gi": True, "inputs": "fixture",
                  "controls": ("lit-forced-unlit",)},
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
                 "warmup": LATE_WARMUP, "rt": True, "gi": False, "inputs": "fixture", "controls": ()},
    "sun-late-async": {"kind": "lit-late", "scene": "particles-lit-sun/late=1", "light": "sun", "tokens": LIGHT_TOKENS["sun"], "frames": LATE_ASYNC_FRAMES,
                       "warmup": LATE_ASYNC_WARMUP, "async": True, "rt": True, "gi": False, "inputs": "fixture", "controls": ("pipeline-sync",)},
}


def late_check_frame(rig):
    """The frame of the capture, the export and the last check of a late rig (frames count from the first warm-up frame)."""
    return RIGS[rig]["warmup"] + RIGS[rig]["frames"] - 1


# --- the commands ------------------------------------------------------------------------------------------------------------------------

def lit_command(binary, outdir, rig):
    spec, out = RIGS[rig], pathlib.Path(outdir)
    frames = spec["frames"]
    last = str(frames - 1)
    command = f16_check.replace_options(scene_command(binary, spec["scene"], frames), list(spec["tokens"]))
    return command + ["--particle-capacity", "4096", "--particle-sort", "on", "--lighting-seed", "1", "--debug-particles", str(frames),
                      "--debug-particles-dump", str(out / "dump"), "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", last,
                      "--capture-linear-signal", "hdr", "--export-reference", str(out / "snapshot"), "--export-reference-frame", last,
                      "--report", str(out / "report.json")]


def lit_background_command(binary, outdir, rig):
    spec, out = RIGS[rig], pathlib.Path(outdir) / "background"
    frames = spec["frames"]
    command = f16_check.replace_options(scene_command(binary, spec["scene"], frames), list(spec["tokens"]))
    return command + ["--particles", "off", "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", str(frames - 1),
                      "--capture-linear-signal", "hdr", "--report", str(out / "report.json")]


def late_options(rig):
    return ["--frames", str(RIGS[rig]["frames"]), "--warmup", str(RIGS[rig]["warmup"]), "--capture-linear-frame", str(late_check_frame(rig))]


def late_command(binary, outdir, rig, control=None):
    """The late run: the frame count and warm-up of the rig, a check at every frame, capture, export and last check at late_check_frame.  The
    asynchronous rig drops --pipeline-sync, unless its control keeps it."""
    command = f16_check.replace_options(lit_command(binary, outdir, rig), [
        *late_options(rig), "--debug-particles", "1", "--export-reference-frame", str(late_check_frame(rig))])
    if RIGS[rig].get("async") and control != "pipeline-sync":
        command = remove_options(command, ("--pipeline-sync",))
    return command


def late_background_command(binary, outdir, rig):
    return f16_check.replace_options(lit_background_command(binary, outdir, rig), late_options(rig))


# --- the rigs ------------------------------------------------------------------------------------------------------------------------

def lit_process(command, folder, rig, deadline, summary, label=""):
    """One lit run (the main run of a rig without `label`, or its repeat or plain twin), or InvalidRun."""
    spec = RIGS[rig]
    late = spec["kind"] == "lit-late"
    frame = late_check_frame(rig) if late else spec["frames"] - 1
    run = launch(command, folder, deadline, ROW_PROCESS_SECONDS, summary)
    if not label:
        note_main_run(summary, run)
    problems = process_problems(run, spec["frames"] if spec.get("overflow") else None)
    if run.returncode is not None and run.returncode >= 0:
        # the held frames of a late run have deferred draws: recorded, not judged
        problems += late_particles_problems(run, frame) if late else particles_problems(run, frame) + deferred_problems(run)
        problems += missing_files(folder, [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json", f"dump/order-{frame}.bin",
                                           f"dump/lit-{frame}.bin", "snapshot/scene.json", "engine.pfm"])
    if problems:
        raise InvalidRun(label + "; ".join(problems))
    return run


# --- the model's inputs ----------------------------------------------------------------------------------------------------------------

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


def run_lit_rig(binary, out, rig, control, summary, deadline):
    spec = RIGS[rig]
    frame = spec["frames"] - 1
    run = lit_process(lit_command(binary, out, rig), out, rig, deadline, summary)
    reasons = []
    if spec.get("repeat") and not control:
        second = out / "run-2"
        lit_process(lit_command(binary, second, rig), second, rig, deadline, summary, "second run: ")
        for name in ("engine.pfm", f"dump/lit-{frame}.bin", f"dump/pool-{frame}.bin"):
            if (out / name).read_bytes() != (second / name).read_bytes():
                reasons.append(f"{name} differs between the two runs")
    background_process(lit_background_command(binary, out, rig), out / "background", deadline, ROW_PROCESS_SECONDS, summary)
    if spec.get("apple9"):
        require_apple9(run)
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
            raise InvalidRun("the order file is not the rule order for the dumped params: its own check should have failed")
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


def run_clean_rig(binary, out, rig, control, summary, deadline):
    frame = RIGS[rig]["frames"] - 1
    run = lit_process(lit_command(binary, out, rig), out, rig, deadline, summary)
    if run.particles("effective") is not True:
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


def run_variant_rig(binary, out, rig, control, summary, deadline):
    spec = RIGS[rig]
    overflow = bool(spec.get("overflow"))
    frame = spec["frames"] - 1
    plain_dir = out / "plain"
    lit_process(lit_command(binary, plain_dir, "sun"), plain_dir, "sun", deadline, summary, "plain run: ")
    lit_process(lit_command(binary, out, rig), out, rig, deadline, summary)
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


def run_late_rig(binary, out, rig, control, summary, deadline):
    spec = RIGS[rig]
    frame = late_check_frame(rig)
    run = lit_process(late_command(binary, out, rig, control), out, rig, deadline, summary)
    activations, gate = late_facts(run.text)
    summary["facts"].update({"activation": activations, "gate": gate, "graph_compiles": "not observable"})  # no engine counter
    background_process(late_background_command(binary, out, rig), out / "background", deadline, ROW_PROCESS_SECONDS, summary)
    deferred_frames = run.particles("deferred_frames_total")
    if not is_count(deferred_frames):
        raise InvalidRun(f"particles.deferred_frames_total is {deferred_frames!r}: missing or not an integer")
    allocations = run.report.get("gpu_allocations")
    if not is_count(allocations):
        raise InvalidRun(f"gpu_allocations is {allocations!r}: missing or not an integer")
    summary["facts"].update({"deferred_frames_total": deferred_frames, "gpu_allocations": allocations})
    first = first_lit_frame(out / "dump")
    if first is None:
        raise InvalidRun("no check frame has particles")
    summary["facts"]["first_lit_frame"] = first
    pool_reasons, _ = cli_pool_reasons(binary, spec["scene"], out, frame, deadline)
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
    # A run with --pipeline-sync compiles the run-time lit kernels at their request, so it holds no frame: the count is published.  What the
    # hold protects, no frame drawing unwritten lit records, is judged above on the first lit frame.
    if allocations != 0:
        reasons.append(f"gpu_allocations {allocations}, expected 0")
    if spec.get("async") and deferred_frames < 1:
        # the asynchronous rig exists to exercise the hold; its control, which keeps --pipeline-sync, ends here
        reasons.append("particles.deferred_frames_total is 0: the run held no frame (the asynchronous lit hold was not exercised)")
    reasons += pool_reasons
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


JUDGES = {"lit": run_lit_rig, "lit-clean": run_clean_rig, "lit-variant": run_variant_rig, "lit-late": run_late_rig}


def run_rig(binary, outdir, rig, control, summary):
    summary.update({"returncode": None, "background_returncode": None, "commands": [], "check_frames": [], "reference": None, "judge_lit": None,
                    "judge_composite": None, "acceptance": None, "precheck": None, "deferred_draws": None, "facts": {"process_seconds": []}})
    return JUDGES[RIGS[rig]["kind"]](binary, pathlib.Path(outdir), rig, control, summary, Deadline(ROW_BUDGET_SECONDS))


def main(argv=None):
    return run_tool(argv, usage=USAGE, label="particle light rig", check=lambda binary, rig, control: check_rig(RIGS, rig, control), run=run_rig)


if __name__ == "__main__":
    sys.exit(main())
