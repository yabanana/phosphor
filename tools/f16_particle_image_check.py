#!/usr/bin/env python3
"""The backend of the PAR-4 / PAR-4b keys of tools/f16_keys/33a.py and 33b.py.

  uv run ... python -I tools/f16_particle_image_check.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_particle_image_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock, so this file takes none.  RIG:
  sparse | dense   PAR-4: two renderer processes (the image run into OUTDIR with its dump, linear capture and reference snapshot, and the
                   `--particles off` background run into OUTDIR/background); the reference (tools/f16_particles_reference.py) renders the run's
                   own dump over the background and `par4_judge` compares it with the engine capture.  Control `pool-order`: the reference
                   composites in pool order instead of the dumped draw order (the same two processes).
  budget-count     PAR-4b: one renderer process of the budget scene; report particles.drawn_last must equal the reference count of the dump.
                   Control `skip-group`: the process runs with `--debug-particles-corrupt skip-group` and drawn_last must be count - deficit.
Every run is invalid (3), not a failed gate, when the pool or the order of the run is not the reference's (a PARTICLES FAIL, a return code that is
not 0, fallback pipelines, a skipped particle draw, a refused dump, an order that is not the rule order).  A control that does not
discriminate exits 0 (the runner flags it).

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks included, a failed write of summary.json
included).  Budget 280 s per invocation, 130 s per renderer process (200 s for the count run), a busy GPU is refused.  The rows
below: 260 s per invocation, 120 s per renderer process.  OUTDIR/summary.json is
written for 0, 1 and 3.  The backend never creates OUTDIR/snapshot: the engine refuses an existing export destination.

The other rows (every renderer process is timed in summary.json facts.process_seconds):
  count rows          cap-count | budget-big-count: the count rig above on another scene, resolution, capacity or frame count (the dump and the
                      check at the last frame); cap-count keeps the skip-group control.
  cap-surfaces rows   cap-surfaces | cap-overflow: one count process, then the typed surface counts under the static reservation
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

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_run import EXIT_FAILED, EXIT_MET, InvalidRun, run_tool  # noqa: E402
import f16_check  # noqa: E402
import f16_particles_reference as ref  # noqa: E402
from particle_run import (Deadline, background_process, check_rig, cli_pool_reasons, deferred_problems, is_count, late_facts,  # noqa: E402
                          launch, missing_files, note_main_run, particles_problems, pixels_8bit, process_problems,
                          remove_options, require_apple9, scene_command)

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

# --- the variant rows ------------------------------------------------------------------------------------------------------------------
FROZEN_RIGS = ("sparse", "dense", "budget-count")  # keep BUDGET_SECONDS / RUN_TIMEOUT_SECONDS / COUNT_TIMEOUT_SECONDS
# oit-partial-render/particles=1, the suffix rule of the transparent reservation with the budget 4 194 304 - 2 x 65 536 = 4 063 232;
# suffixes from the nearest P_near 2, burst 3 1 048 577, burst 2 2 097 152, burst 1 3 145 727, burst 0 4 194 302 > 4 063 232: burst 0 and P_far skipped
CAP_TRIANGLES_LAST = 3145727
CAP_TRIANGLES_CAPPED = 1048577
CAP_INSTANCES_CAPPED = 2
OVERFLOW_TOKENS = tuple(f16_check.OVERFLOW_ARGS)
LATE_FRAMES, LATE_WARMUP = 56, 64  # capture, check and dumps at frame 119
ROW_BUDGET_SECONDS = 260  # every invocation of a new row, below the runner's 300 s (R9)
ROW_PROCESS_SECONDS = 120  # every renderer process of a new row (R9)
RIGS.update({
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


# --- the commands ------------------------------------------------------------------------------------------------------------------------


def image_command(binary, outdir, rig):
    out = pathlib.Path(outdir)
    check = str(IMAGE_CHECK_FRAME)
    return scene_command(binary, RIGS[rig]["scene"], IMAGE_FRAMES) + [
        "--particle-capacity", "4096", "--particle-sort", "on", "--debug-particles", str(IMAGE_FRAMES),
        "--debug-particles-dump", str(out / "dump"), "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", check,
        "--capture-linear-signal", "hdr", "--export-reference", str(out / "snapshot"), "--export-reference-frame", check,
        "--report", str(out / "report.json")]


def background_command(binary, outdir, rig):
    out = pathlib.Path(outdir) / "background"
    return scene_command(binary, RIGS[rig]["scene"], IMAGE_FRAMES) + [
        "--particles", "off", "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", str(IMAGE_CHECK_FRAME),
        "--capture-linear-signal", "hdr", "--report", str(out / "report.json")]


def count_command(binary, outdir, rig, control=None):
    out = pathlib.Path(outdir)
    spec = RIGS[rig]  # a row may carry its own resolution, frames, tokens and capacity (budget-count: 33a1's command)
    frames = spec.get("frames", COUNT_FRAMES)
    command = scene_command(binary, spec["scene"], frames, resolution=spec.get("resolution", "1920x1080")) + list(spec.get("tokens", ())) + [
        "--particle-capacity", spec.get("capacity", "65536"), "--particle-sort", "on", "--debug-particles", str(frames),
        "--debug-particles-dump", str(out / "dump")]
    if control == "skip-group":
        command += ["--debug-particles-corrupt", "skip-group"]
    return command + ["--report", str(out / "report.json")]


# --- the commands of the variant rows -----------------------------------------------------------------------

def count_frames(rig):
    return RIGS[rig].get("frames", COUNT_FRAMES)


def repeat_command(binary, folder, rig):
    """The count command without the check and the dump (no CPU twin, no readback) and with a plain linear capture at the last frame."""
    frames = count_frames(rig)
    command = remove_options(count_command(binary, folder, rig), ("--debug-particles", "--debug-particles-dump"))
    at = command.index("--report")
    command[at:at] = ["--capture-linear", str(pathlib.Path(folder) / "engine.pfm"), "--capture-linear-frame", str(frames - 1),
                      "--capture-linear-signal", "hdr"]
    return command


def variant_image_command(binary, outdir, rig):
    return f16_check.replace_options(image_command(binary, outdir, rig), list(RIGS[rig]["tokens"]))


def variant_background_command(binary, outdir, rig):
    command = background_command(binary, outdir, rig)
    if RIGS[rig].get("background"):
        command = f16_check.replace_options(command, list(RIGS[rig]["tokens"]))  # the variant's own background
    return command


def late_command(binary, outdir, rig):
    command = f16_check.replace_options(image_command(binary, outdir, rig), ["--frames", str(LATE_FRAMES), "--warmup", str(LATE_WARMUP)])
    return remove_options(command, ("--pipeline-sync",))  # the only run without it


def late_background_command(binary, outdir, rig):
    command = f16_check.replace_options(background_command(binary, outdir, rig), ["--frames", str(LATE_FRAMES), "--warmup", str(LATE_WARMUP)])
    return remove_options(command, ("--pipeline-sync",))


# --- the rigs ------------------------------------------------------------------------------------------------------------------------

def dump_files(frame):
    return [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json", f"dump/order-{frame}.bin"]


def image_process(command, folder, deadline, seconds, summary, label="", overflow_frames=None, identity=False, deferred=True):
    """One image run (the main run of a rig without `label`, or its plain twin), or InvalidRun."""
    run = launch(command, folder, deadline, seconds, summary)
    if not label:
        note_main_run(summary, run)
    problems = process_problems(run, overflow_frames)
    if run.returncode is not None and run.returncode >= 0:
        problems += particles_problems(run, IMAGE_CHECK_FRAME, identity) + (deferred_problems(run) if deferred else [])
        problems += missing_files(folder, [*dump_files(IMAGE_CHECK_FRAME), "snapshot/scene.json", "engine.pfm"])
    if problems:
        raise InvalidRun(label + "; ".join(problems))
    return run


def reference_judge(out, summary, control=None):
    """PAR-4's reference of the run in `out` (its own dump, snapshot and background) judged against its engine capture."""
    try:
        dump = ref.read_dump(out / "dump", IMAGE_CHECK_FRAME)
        camera = ref.read_camera(out / "snapshot")
        engine = ref.read_pfm(out / "engine.pfm")
        background_image = ref.read_pfm(out / "background" / "engine.pfm")
        rendered = ref.render(dump, camera, background_image, control)
        summary["reference"] = rendered.summary
        if rendered.summary["order_matches_rule"] is not True:
            raise InvalidRun("the order file is not the rule order for the dumped params: its own check should have failed")
        judge = ref.par4_judge(engine, rendered)
    except ref.ReferenceRefused as error:
        raise InvalidRun(f"reference refused: {error}") from error
    summary["judge"] = judge
    return judge


def judge_problem(judge):
    if judge["void"]:
        return f"void: kept fraction {judge['kept_fraction']:.4f}"
    if not judge["met"]:
        return f"p99 {judge['p99']:.4g} above the threshold {judge['threshold']}"
    return None


def run_image_rig(binary, out, rig, control, summary, deadline):
    image_process(image_command(binary, out, rig), out, deadline, RUN_TIMEOUT_SECONDS, summary)
    background_process(background_command(binary, out, rig), out / "background", deadline, RUN_TIMEOUT_SECONDS, summary)
    judge = reference_judge(out, summary, "pool-order" if control else None)
    problem = judge_problem(judge)
    if not control:
        return (EXIT_FAILED, problem) if problem else (EXIT_MET, "")
    if judge["void"]:
        raise InvalidRun(f"{problem} (a void ROI is not the control's failure)")
    return (EXIT_FAILED, "the control fails the gate, as it must") if problem else (EXIT_MET, "the control did not discriminate")


def count_process(binary, out, rig, control, summary, deadline):
    """The one count process of a count or cap-surfaces row: (run, drawn_last, check frame), or InvalidRun."""
    frames = count_frames(rig)
    frame = frames - 1  # --debug-particles F checks once, at frame F - 1, the frame of the dump
    run = launch(count_command(binary, out, rig, control), out, deadline,
                 COUNT_TIMEOUT_SECONDS if rig == "budget-count" else ROW_PROCESS_SECONDS, summary)
    note_main_run(summary, run)
    problems = process_problems(run, frames if RIGS[rig].get("overflow") else None)
    drawn_last = run.particles("drawn_last")
    if run.returncode is not None and run.returncode >= 0:
        problems += particles_problems(run, frame) + deferred_problems(run)
        if run.report is not None and not is_count(drawn_last):
            problems.append(f"particles.drawn_last is {drawn_last!r}: missing or not an integer")
        problems += missing_files(out, dump_files(frame))
    if problems:
        raise InvalidRun("; ".join(problems))
    summary["drawn_last"] = drawn_last
    return run, drawn_last, frame


def run_count_rig(binary, out, rig, control, summary, deadline):
    _, drawn_last, frame = count_process(binary, out, rig, control, summary, deadline)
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


def run_surfaces_rig(binary, out, rig, control, summary, deadline):
    run, drawn_last, frame = count_process(binary, out, rig, control, summary, deadline)
    transparency = run.report.get("transparency") or {}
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


def run_repeat_rig(binary, out, rig, control, summary, deadline):
    runs = []
    for name in ("run-1", "run-2"):
        folder = out / name
        run = launch(repeat_command(binary, folder, rig), folder, deadline, ROW_PROCESS_SECONDS, summary)
        problems = process_problems(run) + deferred_problems(run)
        drawn_last = run.particles("drawn_last")
        if run.returncode is not None and run.returncode >= 0:
            if any(line.startswith("PARTICLES") for line in run.text.splitlines()):
                problems.append("the run printed a PARTICLES line: a repeat run checks nothing")
            if run.report is not None:
                if run.particles("sorted") is not True:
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


def run_variant_rig(binary, out, rig, control, summary, deadline):
    spec = RIGS[rig]
    overflow_frames = IMAGE_FRAMES if spec.get("overflow") else None
    plain_dir = out / "plain"
    plain = image_process(image_command(binary, plain_dir, rig), plain_dir, deadline, ROW_PROCESS_SECONDS, summary, "plain run: ")
    variant = image_process(variant_image_command(binary, out, rig), out, deadline, ROW_PROCESS_SECONDS, summary, overflow_frames=overflow_frames)
    if rig == "sparse-apple9":
        require_apple9(variant)
    if spec.get("background"):
        background_process(variant_background_command(binary, out, rig), out / "background", deadline, ROW_PROCESS_SECONDS, summary, overflow_frames)
    reasons = []
    if overflow_frames is not None:
        for name in (f"dump/pool-{IMAGE_CHECK_FRAME}.bin", f"dump/order-{IMAGE_CHECK_FRAME}.bin"):
            if (out / name).read_bytes() != (plain_dir / name).read_bytes():
                reasons.append(f"{name} differs from the plain run's")
        drawn = [run.particles("drawn_last") for run in (variant, plain)]
        if not all(is_count(value) for value in drawn):
            raise InvalidRun(f"particles.drawn_last is {drawn[0]!r} / {drawn[1]!r}: missing or not an integer")
        summary["drawn_last"] = drawn[0]
        if drawn[0] != drawn[1]:
            reasons.append(f"particles.drawn_last {drawn[0]} differs from the plain run's {drawn[1]}")
    if spec.get("background"):
        problem = judge_problem(reference_judge(out, summary))
        if problem:
            reasons.append(f"PAR-4 {problem}")
    if overflow_frames is None:
        eight, bitwise = pixels_8bit(out / "engine.pfm", plain_dir / "engine.pfm")
        summary["facts"].update({"pixels_8bit": eight, "pixels_bitwise": bitwise})
        if eight:
            reasons.append(f"{eight} pixels differ at 8 bit from the plain capture")
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


def run_identity_rig(binary, out, rig, control, summary, deadline):
    image_process(variant_image_command(binary, out, rig), out, deadline, ROW_PROCESS_SECONDS, summary, identity=True)
    background_process(background_command(binary, out, rig), out / "background", deadline, ROW_PROCESS_SECONDS, summary)
    judge = reference_judge(out, summary)
    reason = f"declared: p99 {judge['p99']:.4g} max {judge['max']:.4g} (not gated)" + (", void ROI" if judge["void"] else "")
    return EXIT_MET, reason


def run_late_rig(binary, out, rig, control, summary, deadline):
    run = image_process(late_command(binary, out, rig), out, deadline, ROW_PROCESS_SECONDS, summary, deferred=False)  # recorded, not judged
    if not is_count(summary["deferred_draws"]):
        raise InvalidRun(f"transparency.deferred_draws is {summary['deferred_draws']!r}: missing or not an integer")
    activations, gate = late_facts(run.text)
    summary["facts"].update({"activation": activations, "gate": gate})
    background_process(late_background_command(binary, out, rig), out / "background", deadline, ROW_PROCESS_SECONDS, summary)
    deferred_frames = run.particles("deferred_frames_total")
    if not is_count(deferred_frames):
        raise InvalidRun(f"particles.deferred_frames_total is {deferred_frames!r}: missing or not an integer")
    summary["facts"]["deferred_frames_total"] = deferred_frames
    pool_reasons, _ = cli_pool_reasons(binary, RIGS[rig]["scene"], out, IMAGE_CHECK_FRAME, deadline)
    problem = judge_problem(reference_judge(out, summary))  # the CLI writes no order: the rule order is the reference's check
    reasons = [f"particles.deferred_frames_total is {deferred_frames}, expected at least 1"] if deferred_frames < 1 else []
    reasons += pool_reasons + ([f"PAR-4 {problem}"] if problem else [])
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


JUDGES = {"image": run_image_rig, "count": run_count_rig, "cap-surfaces": run_surfaces_rig, "repeat": run_repeat_rig,
          "image-variant": run_variant_rig, "image-identity": run_identity_rig, "image-late": run_late_rig}


def run_rig(binary, outdir, rig, control, summary):
    summary.update({"returncode": None, "background_returncode": None, "commands": [], "check_frames": [], "reference": None, "judge": None,
                    "drawn_last": None, "reference_count": None, "deficit": None, "deferred_draws": None, "facts": {"process_seconds": []}})
    deadline = Deadline(BUDGET_SECONDS if rig in FROZEN_RIGS else ROW_BUDGET_SECONDS)
    return JUDGES[RIGS[rig]["kind"]](binary, pathlib.Path(outdir), rig, control, summary, deadline)


def main(argv=None):
    return run_tool(argv, usage=USAGE, label="particle image rig", check=lambda binary, rig, control: check_rig(RIGS, rig, control), run=run_rig)


if __name__ == "__main__":
    sys.exit(main())
