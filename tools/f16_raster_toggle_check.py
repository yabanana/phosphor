#!/usr/bin/env python3
"""F16 ticket 27b (brief 27b1): the backend of the script keys `ras-volume-toggle@activation` and `ras-volume-toggle@deferral` of
tools/f16_keys/27b.py.

  python3 -I tools/f16_raster_toggle_check.py BINARY OUTDIR RIG [--control NAME]        (through tools/f16_raster_toggle_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock, so this file takes no lock.  Stdlib only; the renderer
processes run one after the other, through tools/f16_activation_gate.py's helpers (`Context`, `run_engine`, `frame_path`, `digest`, ...), which
this file imports and reuses (no copy of their code).  Rigs (the app arguments are `APP`, the ticket's activation command token for token):
  activation  04's `tools/f16_activation_check.sh BUILD 600 APP --material-toggle-every 20`: hitches 0, a measured allocation of 0 (the depth
              copy is a graph transient), and one graph compile per applied flip plus at most one when the copy's pipeline becomes final.
              Control no-toggle (`--material-toggle-every 0`): valid only as 22's (the script's exit 1 with `SWITCH n=0`).
  deferral    the rule of directive R20: ras-volume-toggle WITHOUT --pipeline-sync and with --no-pipeline-archive: every frame of a 120-frame
              capture sequence equals, 0 px, the F15-glass state (`/state=opaque`), the raster state (`/state=blend`) or the frame with the
              slab deferred (`/state=absent`: the Transparency pass is present, only the surface draw is skipped, the composite leaves every
              uncovered pixel untouched), `opaque_depth_deferred_frames_total` and `deferred_draws` above 0, no validation message, no fallback
              draw outside F15's load transients (decision D8: named by PHOSPHOR_TRACE_FALLBACK_USE, F15_TRANSIENT_SITES below); and the `declared` run (brief 27b R14: a declared routed volume never defers) with both counters 0.
              Control pipeline-sync adds `--pipeline-sync` to the sequence only: nothing defers, the gate must fail.

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (a crash, a signal, a timeout, an exhausted budget, a missing or wrong EXIT line,
an unreadable output, ANY exception after the argument checks, a failure to write summary.json).  OUTDIR/summary.json is written for 0, 1 and 3:
{"rig", "control", "verdict", "reasons", "runs", "published"}.

Test seam: the environment variable F16_ACTIVATION_SCRIPT replaces tools/f16_activation_check.sh for `activation`; the tests use it and nothing
else does (read here, not by tools/f16_activation_gate.py: its `parse_arguments` refuses any rig outside its own table).
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_activation_gate as ag  # noqa: E402
import f16_check  # noqa: E402

REPO = HERE.parent
EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
USAGE = "usage: f16_raster_toggle_check.py BINARY OUTDIR RIG [--control NAME]"
RIGS = ("activation", "deferral")
CONTROLS = {"activation": ("no-toggle",), "deferral": ("pipeline-sync",)}
SCENARIO = "ras-volume-toggle"
# The ticket's activation command (ticket 27b, "Commands"), token for token; the scenario of the references and of the declared run replaces
# the value of --material-scenario.
APP = ["--scene", "procedural", "--bench", "2", "--material-scenario", SCENARIO, "--render-path", "visibility", "--geometry-path", "mesh",
       "--resolution", "1280x720", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
       "--ao", "off", "--lighting-denoise", "custom", "--post", "--upscaler", "native", "--transmission", "auto"]
TOGGLE_EVERY = "20"
ACTIVATION_FRAMES = "600"
SEQUENCE_FRAMES = 120
REFERENCE_FRAMES = 8
REFERENCE_FRAME = 7
# Battery attempt 4 (2026-12-04, delegated owner decision D8): the sequence's fallback draws are named by the engine's opt-in trace
# (PHOSPHOR_TRACE_FALLBACK_USE=1, src/pipeline/pipeline_registry.cpp: one "Pipeline fallback use N: SITE" line per use).  Directive R20 is
# about the F16 optional passes; the fallbacks this sequence may draw are F15's load transients of src/platform/metal/feature_pipelines.h:
# the material-union serve (F15.1, the scene's base pipeline while the union-specialised one compiles) and the temporal shadow kernel of a
# glass scene (TransmissionPipelines slot 1, F15 ticket 24).  On the device all 18 fell in the startup frames, before the first toggle
# (frame 19), and the 0 px classification of every frame proves them image-identical.  Every other site fails (the RT sun's slot 0 too: the
# F16 blended casters), and the trace must name exactly the measured count (--warmup 0).
FALLBACK_TRACE = {"PHOSPHOR_TRACE_FALLBACK_USE": "1"}
FALLBACK_USE = re.compile(r"Pipeline fallback use \d+: (.+)$", re.M)
F15_TRANSIENT_SITES = ("feature pipelines (material union)", "transmission pipelines (full payload, slot 1)")


def app(scenario=SCENARIO):
    """APP with `--material-scenario` set to `scenario`."""
    tokens = list(APP)
    tokens[tokens.index("--material-scenario") + 1] = scenario
    return tokens


# --- the activation rig -----------------------------------------------------------------------------------------------------------------
def judge_activation(ctx, rig, control):
    """04's acceptance through tools/f16_activation_check.sh (the script's own verdict is the observable; it hides the app log), then the
    report and the frame trace the app left: the allocation rule and the compile rule (RB7: switches <= compiles <= switches + 1)."""
    script = os.environ.get("F16_ACTIVATION_SCRIPT") or str(REPO / "tools" / "f16_activation_check.sh")  # the env var is a test seam (as tools/f16_activation_gate.py:560)
    build_dir = pathlib.Path(ctx.binary).parent
    every = "0" if control == "no-toggle" else TOGGLE_EVERY
    report_path = ctx.out / "report.json"
    argv = ["bash", script, str(build_dir), ACTIVATION_FRAMES, *APP, "--material-toggle-every", every, "--report", str(report_path)]
    ctx.out.mkdir(parents=True, exist_ok=True)
    report_path.unlink(missing_ok=True)
    stdout_path, stderr_path = ctx.out / "script.stdout", ctx.out / "script.stderr"
    timeout = ag.timeout_for(ctx, "activation")
    record = {"name": "activation", "argv": argv, "returncode": None, "seconds": None}
    ctx.state["runs"].append(record)
    begun = time.monotonic()
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        try:
            record["returncode"] = subprocess.run(argv, stdout=out, stderr=err, timeout=timeout, env=ag.environment(), check=False).returncode
        except subprocess.TimeoutExpired:
            raise ag.InvalidRun(f"activation: the script timed out after {timeout:.0f} s") from None
    record["seconds"] = round(time.monotonic() - begun, 2)
    code = record["returncode"]
    stdout, stderr = stdout_path.read_text(errors="replace"), stderr_path.read_text(errors="replace")
    trace = build_dir / "activation-trace.csv"
    if not trace.is_file():
        raise ag.InvalidRun("the script left no activation-trace.csv")
    shutil.copyfile(trace, ctx.out / "activation-trace.csv")
    switch_lines = [line for line in stdout.splitlines() if line.startswith("SWITCH ")]
    published = ctx.state["published"]
    published["script_exit"] = code
    published["switch_line"] = switch_lines[-1] if switch_lines else None
    if code not in (0, 1):
        raise ag.InvalidRun(f"the activation script exited {code}")
    if code == 1 and ("exited with a failure" in stderr or not switch_lines):  # tools/f16_activation_check.sh:37, :44
        raise ag.InvalidRun("the activation script reports an app failure or printed no SWITCH line")
    if control == "no-toggle":
        if code == 0:
            return []
        if re.match(r"^SWITCH n=0\b", switch_lines[-1]) and "FAIL: no switch record (SWITCH n=0" in stderr:  # tools/f16_activation_check.sh:47-49
            return ["the script reports SWITCH n=0 for a run that toggled nothing"]
        raise ag.InvalidRun("no-toggle: the script failed for another reason than SWITCH n=0")
    reasons = []
    if code == 1:
        reasons.append(f"the activation script failed: {stderr.strip().splitlines()[-1] if stderr.strip() else 'exit 1'}")
    report = ag.read_json(report_path)
    frames, _ = ag.read_trace(ctx.out / "activation-trace.csv")
    switches = ag.parse_switch(stdout)["n"]
    compiles = sum(1 for row in frames.values() if row["flags"] & ag.COMPILE_FLAG)
    allocations = ag.required(report, "gpu_allocations")
    published.update({"gpu_allocations": allocations, "switches": switches, "compiles": compiles,
                      "deferred_draws": ag.required(report, "transparency", "deferred_draws"),
                      "held_blend_materials_last": ag.required(report, "transparency", "held_blend_materials_last"),
                      "opaque_depth_bytes": ag.required(report, "transparency", "opaque_depth_bytes")})
    if allocations != 0:  # O7: the depth copy is a graph transient, never a GPU allocation in a measured frame
        reasons.append(f"gpu_allocations {allocations}, expected 0 (the depth copy is a graph transient)")
    if compiles < switches or compiles > switches + 1:
        # Every applied flip compiles the graph once; the copy's first compile adds at most one (and may fall in the warm-up).
        reasons.append(f"graph compiles {compiles} for {switches} applied flip(s): need switches <= compiles <= switches + 1")
    return reasons


# --- the deferral rig -------------------------------------------------------------------------------------------------------------------
def run_reference(ctx, state):
    """One 8-frame reference of `/state=<state>` (with --pipeline-sync, as the sequence's compile path: --no-pipeline-archive): the digest of
    frame 7 (the shared decoder: tools/f16_png.py through tools/f16_activation_gate.py)."""
    folder = ctx.out / f"ref-{state}"
    folder.mkdir(parents=True, exist_ok=True)
    ag.clear_frames(folder)
    argv = [ctx.binary, *app(f"{SCENARIO}/state={state}"), "--frames", str(REFERENCE_FRAMES), "--warmup", "0", "--pipeline-sync", "--no-ui", "--no-vsync",
            "--no-pipeline-archive", "--capture-sequence", str(folder)]
    ag.run_engine(ctx, f"ref-{state}", argv, folder, debug_layer=True)
    ag.require_frames(f"ref-{state}", folder, REFERENCE_FRAME + 1)
    return ag.digest(ag.frame_path(folder, REFERENCE_FRAME))


def judge_deferral(ctx, rig, control):
    published = ctx.state["published"]
    reasons = []
    folders = [ctx.out / "seq", ctx.out / "declared", *(ctx.out / f"ref-{state}" for state in ag.STATES)]
    sequence = ctx.out / "seq"
    sequence.mkdir(parents=True, exist_ok=True)
    ag.clear_frames(sequence)
    report_path = ctx.out / "report.json"
    report_path.unlink(missing_ok=True)
    argv = [ctx.binary, *APP, "--frames", str(SEQUENCE_FRAMES), "--warmup", "0", "--no-ui", "--no-vsync", "--no-pipeline-archive",
            "--material-toggle-every", TOGGLE_EVERY]
    if control == "pipeline-sync":
        argv.append("--pipeline-sync")  # the control: with the compiles on the render thread nothing is deferred
    argv += ["--capture-sequence", str(sequence), "--report", str(report_path)]
    _, sequence_log = ag.run_engine(ctx, "seq", argv, sequence, debug_layer=True, extra_env=FALLBACK_TRACE)
    ag.require_frames("seq", sequence, SEQUENCE_FRAMES)
    digests = {state: run_reference(ctx, state) for state in ag.STATES}
    if len(set(digests.values())) != len(ag.STATES):
        raise ag.InvalidRun("the three reference images do not differ pairwise")
    by_digest = {value: state for state, value in digests.items()}
    classes = [by_digest.get(ag.digest(ag.frame_path(sequence, index)), "neither") for index in range(SEQUENCE_FRAMES)]
    published["classes"] = {kind: classes.count(kind) for kind in (*ag.STATES, "neither")}
    ag.neither_diagnostics(ctx, classes)
    neither = [index for index, kind in enumerate(classes) if kind == "neither"]
    if neither:
        reasons.append(f"{len(neither)} sequence frame(s) equal none of the three references (first frame {neither[0]})")
    report = ag.read_json(report_path)
    deferred_total = ag.required(report, "transparency", "opaque_depth_deferred_frames_total")
    deferred_draws = ag.required(report, "transparency", "deferred_draws")
    fallback = ag.fallback_draws(report)
    published.update({"opaque_depth_deferred_frames_total": deferred_total, "deferred_draws": deferred_draws, "fallback_draws": fallback})
    if deferred_total == 0 or deferred_draws == 0:
        reasons.append(f"the deferral was not exercised: opaque_depth_deferred_frames_total {deferred_total}, deferred_draws {deferred_draws}")
    sites = [site.strip() for site in FALLBACK_USE.findall(sequence_log)]
    published["fallback_sites"] = {site: sites.count(site) for site in sorted(set(sites))}
    other = sorted({site for site in sites if site not in F15_TRANSIENT_SITES})
    if len(sites) != fallback:
        reasons.append(f"pipelines.measured.fallbackDraws {fallback}, but the fallback trace names {len(sites)} use(s)")
    if other:
        reasons.append(f"pipelines.measured.fallbackDraws {fallback}: fallback use outside F15's load transients ({', '.join(other)})")
    # The declared run (brief 27b R14, review decision 2): a declared routed volume never defers, so the load prewarm must hold.
    declared = ctx.out / "declared"
    declared.mkdir(parents=True, exist_ok=True)
    (declared / "report.json").unlink(missing_ok=True)
    argv = [ctx.binary, *app(f"{SCENARIO}/state=blend"), "--frames", str(REFERENCE_FRAMES), "--warmup", "0", "--no-ui", "--no-vsync",
            "--no-pipeline-archive", "--report", str(declared / "report.json")]
    ag.run_engine(ctx, "declared", argv, declared, debug_layer=True)
    declared_report = ag.read_json(declared / "report.json")
    declared_total = ag.required(declared_report, "transparency", "opaque_depth_deferred_frames_total")
    declared_draws = ag.required(declared_report, "transparency", "deferred_draws")
    published["declared"] = {"opaque_depth_deferred_frames_total": declared_total, "deferred_draws": declared_draws}
    if declared_total != 0 or declared_draws != 0:
        reasons.append(f"the load prewarm did not hold: a declared routed volume deferred (opaque_depth_deferred_frames_total {declared_total}, "
                       f"deferred_draws {declared_draws})")
    for folder in folders:  # API validation (MTL_DEBUG_LAYER, through run_engine); shader validation is brief 27b's battery item (1)
        reasons += [f"validation, {folder.name}: {problem}" for problem in f16_check.validation_problems(folder, None)]
    return reasons


# --- command line -----------------------------------------------------------------------------------------------------------------------
HANDLERS = {"activation": judge_activation, "deferral": judge_deferral}


def parse_arguments(argv):
    """(binary, outdir, rig, control) or the text of the usage error; `--control NAME` may stand anywhere, exactly three positionals."""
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
    if control is not None and control not in CONTROLS[rig]:
        return f"unknown control {control!r} for the rig {rig}"
    return binary, outdir, rig, control


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    state = {"rig": rig, "control": control, "verdict": None, "reasons": [], "runs": [], "published": {}}
    try:
        ctx = ag.Context(binary, outdir, state)
        pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
        reasons = HANDLERS[rig](ctx, rig, control)
        verdict = EXIT_FAILED if reasons else EXIT_MET
        state["reasons"] = list(reasons)
    except ag.InvalidRun as error:
        verdict, state["reasons"] = EXIT_INVALID, [str(error)]
    except Exception:  # a crash of the backend is an invalid run (3), never a failed gate (1)
        verdict, state["reasons"] = EXIT_INVALID, [traceback.format_exc().strip().splitlines()[-1]]
    state["verdict"] = verdict
    try:
        ag.write_summary(outdir, state)
    except Exception as error:  # a verdict without its evidence is an invalid run
        print(f"raster toggle: cannot write summary.json: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_INVALID
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"raster toggle rig {rig}{' control ' + control if control else ''}: {name}" + (f": {'; '.join(state['reasons'])}" if state["reasons"] else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
