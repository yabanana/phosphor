#!/usr/bin/env python3
"""The backend of the PAR-6 / PAR-7 keys and of the path matrix of tools/f16_keys/35b.py: particles in fog and against a soft depth.

  uv run ... python -I tools/f16_particle_media_check.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_particle_media_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock, so this file takes none.  The reference and the judges are
tools/f16_particles_reference.py (the model: fog `C T + L` for alpha rows and `C T` for additive ones from the closed form at the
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
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_run import EXIT_FAILED, EXIT_MET, InvalidRun, run_tool  # noqa: E402
import f16_check  # noqa: E402
import f16_particles_reference as ref  # noqa: E402
import f16_reference  # noqa: E402
from particle_run import (ACTIVATION_LINE, Deadline, background_process, check_rig, cli_pool_reasons, deferred_problems,  # noqa: E402
                          is_count, late_particles_problems, launch, missing_files, note_main_run, particles_problems,
                          pixels_8bit, process_problems, remove_options, require_apple9, scene_command)

ROW_BUDGET_SECONDS = 270  # every invocation, below the runner's 300 s
ROW_PROCESS_SECONDS = 120  # every renderer process
LATE_ASYNC_PROCESS_SECONDS = 200  # `soft-late-async`: 472 + 128 frames
USAGE = "usage: f16_particle_media_check.py BINARY OUTDIR RIG [--control fog-at-opaque-depth|soft-fade-off]"
FOG_FOLDER = ["--volume-oracle", "oracle", "--export-fog", "fog"]  # the folder_extra of tools/f16_keys/17.py
JUDGE_STEP, JUDGE_PARTICLES = 120, 12  # both image gates judge step 120, 12 particles (checked from the dump)
RESEED_WORD, RESEED_VALUE = 43, 5  # GPUParticleParams::corrupt (offset 172) = PARTICLE_CORRUPT_RESEED under the switch (src/renderer/gpu_types.h:1592)
CONTROL_REFERENCE = {"fog-at-opaque-depth": ref.FOG_CONTROL, "soft-fade-off": ref.SOFT_CONTROL}  # the key's control -> the reference's
OVERFLOW_TOKENS = tuple(f16_check.OVERFLOW_ARGS)
LIT_TOKENS = ("--rt", "on", "--shadows", "rt", "--lighting", "restir", "--lighting-denoise", "custom", "--lighting-seed", "1")
BACKGROUND_REMOVED = ("--particle-capacity", "--particle-sort", "--debug-particles", "--debug-particles-dump", "--debug-particles-corrupt",
                      "--export-reference", "--export-reference-frame")
FOG_FILES = ("fog/params.json", "fog/integrated.bin", "fog/cells.bin")  # src/renderer/fog_export_files.h


def rig(kind, scene, frames, frame, tokens=(), removed=(), **extra):
    """One rig: its scene, `--frames`, capture frame (frames count from the first warm-up frame), the tokens that go through
    `f16_check.replace_options` and the options removed afterwards with their values."""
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


# --- the commands ------------------------------------------------------------------------------------------------------------------------

def media_command(binary, outdir, scene, frames, frame):
    """The check and its dump at frame `frames` - 1, the capture and the snapshot at `frame`."""
    out = pathlib.Path(outdir)
    return scene_command(binary, scene, frames) + [
        "--particle-capacity", "4096", "--particle-sort", "on", "--debug-particles", str(frames), "--debug-particles-dump", str(out / "dump"),
        "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", str(frame), "--capture-linear-signal", "hdr",
        "--export-reference", str(out / "snapshot"), "--export-reference-frame", str(frame), "--report", str(out / "report.json")]


def fog_tokens(outdir, rt_off=False):
    """The fog options of a rig: the two folder values go through `f16_check.folder_tokens`, the first pair right after `--fog-homogeneous`, the
    second right after `--debug-lighting 1`; `rt_off` puts `--rt off --shadows off --lighting legacy` in the first six tokens."""
    folders = f16_check.folder_tokens({"folder_extra": FOG_FOLDER}, outdir)  # [--volume-oracle, <O>/oracle, --export-fog, <O>/fog]
    oracle, export = folders[:2], folders[2:]
    tokens = ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on",
              "--clouds", "off", "--fog-homogeneous", *oracle, "--debug-lighting", "1", *export]
    if rt_off:
        tokens[1], tokens[3], tokens[5] = "off", "off", "legacy"
    return tokens


def command_of(spec, binary, outdir):
    """A rig's command: MEDIA, then the rig's tokens through replace_options (in place when present, else right before `--capture-linear`), then
    the removed options."""
    tokens = (fog_tokens(outdir, bool(spec.get("rt_off"))) if spec.get("fog") else []) + list(spec["tokens"])
    command = f16_check.replace_options(media_command(binary, outdir, spec["scene"], spec["frames"], spec["frame"]), tokens)
    return remove_options(command, spec["removed"])


def rig_command(binary, outdir, rig_name):
    return command_of(RIGS[rig_name], binary, outdir)


def background_command(binary, outdir, rig_name):
    """The rig's command built under `<outdir>/background` (a fog background keeps its own export and oracle directories), without the options that
    are refused with `--particles off` or useless there, and `--particles off` right before `--capture-linear`."""
    command = rig_command(binary, pathlib.Path(outdir) / "background", rig_name)
    return f16_check.replace_options(remove_options(command, BACKGROUND_REMOVED), ["--particles", "off"])


def twin_command(binary, outdir, rig_name):
    """The twin of a 0-px rig (`soft`'s command) or of `lit-reseed` (the same without the switch), in `<outdir>/twin`."""
    spec = LIT_TWIN if rig_name == "lit-reseed" else RIGS[RIGS[rig_name]["twin"]]
    return command_of(spec, binary, pathlib.Path(outdir) / "twin")


# --- the processes of a row --------------------------------------------------------------------------------------------------------------

def dump_files(spec):
    """The pool files of the rig's capture frame (the dump of the one or every-frame check)."""
    frame = spec["frame"]
    return [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json"]


def rig_process(command, folder, spec, deadline, summary, files, label=""):
    """One run of a rig (the main run without `label`, or its twin), or InvalidRun.  A late rig checks every frame up to the capture frame, a rig
    without --debug-particles checks nothing, the others check the capture frame.  A soft rig holds its first frame, so its `deferred_draws` is
    recorded and not judged (a held frame is no skipped draw of the judged frame)."""
    run = launch(command, folder, deadline, spec.get("seconds", ROW_PROCESS_SECONDS), summary)
    if not label:
        note_main_run(summary, run)
    problems = process_problems(run, spec["frames"] if spec.get("overflow") else None)
    if run.returncode is not None and run.returncode >= 0:
        if spec["kind"] == "late":
            problems += late_particles_problems(run, spec["frame"])
        elif spec["kind"] != "transparency-off":
            problems += particles_problems(run, spec["frame"])
            if not spec.get("soft"):
                problems += deferred_problems(run)
        problems += missing_files(folder, files)
    if problems:
        raise InvalidRun(label + "; ".join(problems))
    return run


def rig_background(binary, out, rig_name, deadline, summary):
    spec = RIGS[rig_name]
    background_process(background_command(binary, out, rig_name), out / "background", deadline, ROW_PROCESS_SECONDS, summary,
                       spec["frames"] if spec.get("overflow") else None)


# --- the model's inputs ------------------------------------------------------------------------------------------------------------------

def read_export(folder, frame):
    """`read_fog_export` of a run's `--export-fog` directory; the exported frame must be the capture frame."""
    export = f16_reference.read_fog_export(folder)
    exported = export["params"].get("frame")
    if exported != frame:
        raise InvalidRun(f"{folder}: the fog export is of frame {exported!r}, expected the capture frame {frame}")
    return export


def read_inputs(out, frame):
    """(dump, camera, engine image) of a run; the dump must be step 120 with 12 particles."""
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
    """The oracle of the capture frame: PAR-6 does not judge it, a missing file is recorded."""
    path = out / "oracle" / f"frame-{frame:06d}-view-0.json"
    summary["facts"]["oracle"] = {"path": str(path), "present": path.is_file()}


def main_files(spec):
    frame = spec["frame"]
    files = [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json", f"dump/order-{frame}.bin", "snapshot/scene.json", "engine.pfm"]
    return files + (list(FOG_FILES) if spec.get("fog") else [])


# --- the rows ----------------------------------------------------------------------------------------------------------------------------

def run_image_rig(binary, out, rig_name, summary, deadline):
    """PAR-6 / PAR-7: the rig and its background, the reference over that background, the PAR judge."""
    spec = RIGS[rig_name]
    frame = spec["frame"]
    run = rig_process(rig_command(binary, out, rig_name), out, spec, deadline, summary, main_files(spec))
    rig_background(binary, out, rig_name, deadline, summary)
    if spec.get("apple9"):
        require_apple9(run)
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
        raise InvalidRun("the order file is not the rule order for the dumped params: its own check should have failed")
    text = judge_text(judge, name)
    return (EXIT_FAILED, text) if text else (EXIT_MET, "")


def run_additive_rig(binary, out, rig_name, summary, deadline):
    """The additive acceptance: on the additive discs (the alpha particles excluded) the capture passes PAR-6's metric against the reference without
    an in-scatter term for the additive emitter, and exceeds the bound against the reference with the term added (`C T + L`)."""
    spec = RIGS[rig_name]
    frame = spec["frame"]
    run = rig_process(rig_command(binary, out, rig_name), out, spec, deadline, summary, main_files(spec))
    rig_background(binary, out, rig_name, deadline, summary)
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


def run_zero_pixel_rig(binary, out, rig_name, summary, deadline):
    """The rig and `soft`'s command as its twin: 0 px at 8 bit between the two captures."""
    spec = RIGS[rig_name]
    files = [*dump_files(spec), "engine.pfm"]
    run = rig_process(rig_command(binary, out, rig_name), out, spec, deadline, summary, files)
    twin = out / "twin"
    rig_process(twin_command(binary, out, rig_name), twin, RIGS[spec["twin"]], deadline, summary, files, "twin run: ")
    if spec.get("apple9"):
        require_apple9(run)
    eight, bitwise = pixels_8bit(out / "engine.pfm", twin / "engine.pfm")
    summary["facts"].update({"pixels_8bit": eight, "pixels_bitwise": bitwise})
    return (EXIT_FAILED, f"{eight} pixels differ at 8 bit from the plain soft capture") if eight else (EXIT_MET, "")


def run_transparency_off_rig(binary, out, rig_name, summary, deadline):
    """A clean `--transparency off` run equal to its `--particles off` background at 0 ULP."""
    spec = RIGS[rig_name]
    run = rig_process(rig_command(binary, out, rig_name), out, spec, deadline, summary, ["engine.pfm"])
    rig_background(binary, out, rig_name, deadline, summary)
    reason = run.particles("reason")
    eight, bitwise = pixels_8bit(out / "engine.pfm", out / "background" / "engine.pfm")
    summary["facts"].update({"reason": reason, "pixels_8bit": eight, "pixels_bitwise": bitwise})
    reasons = []
    if reason != "transparency off":
        reasons.append(f"particles.reason is {reason!r}, expected 'transparency off'")
    if bitwise:
        reasons.append(f"{bitwise} pixels differ bitwise from the --particles off background ({eight} at 8 bit)")
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


def run_late_rig(binary, out, rig_name, summary, deadline):
    """The soft emitter appears at run time: the held frame counted, the pool against the CLI by step index, `gpu_allocations` 0 (with
    `--pipeline-sync`); the compile count is not observable (no engine counter)."""
    spec = RIGS[rig_name]
    frame = spec["frame"]
    run = rig_process(rig_command(binary, out, rig_name), out, spec, deadline, summary, dump_files(spec))
    activations = [[int(v) for v in match.groups()] for match in (ACTIVATION_LINE.match(line.strip()) for line in run.text.splitlines()) if match]
    deferred_frames = run.particles("deferred_frames_total")
    if not is_count(deferred_frames):
        raise InvalidRun(f"particles.deferred_frames_total is {deferred_frames!r}: missing or not an integer")
    allocations = run.report.get("gpu_allocations")
    if not is_count(allocations):
        raise InvalidRun(f"gpu_allocations is {allocations!r}: missing or not an integer")
    summary["facts"].update({"activation": activations, "graph_compiles": "not observable", "deferred_frames_total": deferred_frames,
                             "gpu_allocations": allocations})
    pool_reasons, summary["facts"]["step"] = cli_pool_reasons(binary, spec["scene"], out, frame, deadline)
    reasons = []
    if deferred_frames < 1:
        reasons.append(f"particles.deferred_frames_total is {deferred_frames}, expected at least 1 (the held soft frame)")
    if spec["allocations"] and allocations != 0:
        reasons.append(f"gpu_allocations {allocations}, expected 0")
    reasons += pool_reasons
    return (EXIT_FAILED, "; ".join(reasons)) if reasons else (EXIT_MET, "")


def run_reseed_rig(binary, out, rig_name, summary, deadline):
    """The `reseed` switch acts on the drawn centre only: `pool-<F>.bin` byte-identical to the twin's, `pool-<F>.json` identical except
    params_words[43] (the switch word: 5 here, 0 in the twin; anything else is not the declared configuration), the capture different."""
    spec = RIGS[rig_name]
    frame = spec["frame"]
    files = [*dump_files(spec), "engine.pfm"]
    run = rig_process(rig_command(binary, out, rig_name), out, spec, deadline, summary, files)
    twin = out / "twin"
    rig_process(twin_command(binary, out, rig_name), twin, LIT_TWIN, deadline, summary, files, "twin run: ")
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


def run_control(out, rig_name, control, summary):
    """A control invocation: no renderer process; the gate run's files are read from OUTDIR.parent and judged against the reference rendered
    with the control.  The control's discrimination (PAR's metric of the control reference against the plain one over the plain reference's region of
    interest, from the BACKGROUND's export or the analytic floor) is printed first; at or below the bound the fixture is invalid."""
    spec = RIGS[rig_name]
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
    out = pathlib.Path(outdir)
    summary.update({"returncode": None, "background_returncode": None, "commands": [], "check_frames": [], "reference": None, "judge": None,
                    "control_discrimination": None, "deferred_draws": None, "facts": {"process_seconds": []}})
    if control:
        return run_control(out, rig_name, control, summary)
    return JUDGES[RIGS[rig_name]["kind"]](binary, out, rig_name, summary, Deadline(ROW_BUDGET_SECONDS))


def main(argv=None):
    return run_tool(argv, usage=USAGE, label="particle media rig", check=lambda binary, name, control: check_rig(RIGS, name, control), run=run_rig)


if __name__ == "__main__":
    sys.exit(main())
