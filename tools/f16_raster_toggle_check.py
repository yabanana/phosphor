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
              uncovered pixel untouched), `opaque_depth_deferred_frames_total`, `deferred_draws` and the absent frames above 0, no validation
              message, no fallback draw outside F15's load transients (decision D8: named by PHOSPHOR_TRACE_FALLBACK_USE, F15_TRANSIENT_SITES
              below; decision D18: a frame up to the report's pipelines.lastFallbackFrame, when that lies before the first flip, may
              equal none of the references: it drew with F15's material-union base, load_transient_frames); and the `declared` run (brief 27b R14: a declared routed volume never defers) with both counters 0.
              F16 R7: the routed hold (SceneStore::routeCovered: a routed volume applies only once the copy's pipeline is final; a held one
              prewarms it) makes that deferral unreachable in the product, so the sequence `seq` runs with the TEST switch
              --debug-route-depth-unheld (only the hold's copy term and the held prewarm dropped: the order before R7), which reaches a
              deferred frame by construction.  The product sequence `held` (same command, no switch) proves the replacement: every frame
              the F15-glass or the raster state (none absent), `opaque_depth_deferred_frames_total` 0, at least one routed hold
              (TRANSPARENCY-ROUTE-HOLD edits) and one raster frame, the same fallback rule.
              Control pipeline-sync adds `--pipeline-sync` to `seq` only: nothing defers, the gate must fail.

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
# F16 R7 regression (HARV, 6ced72eb): the TEST switch that drops only the routed hold's depth-copy term and the held prewarm of the copy
# (src/core/launch_options.h), and the routed holds' exit line (allowlisted: tools/testdata/metal_log_allowlist.txt).
UNHELD = "--debug-route-depth-unheld"
# Decision D18: a sequence frame drawn with one of F15's load transients (load_transient_frames), counted apart from the three states.
LOAD_TRANSIENT = "load-transient"
CLASS_KINDS = (*ag.STATES, "neither", LOAD_TRANSIENT)
ROUTE_HOLD_LINE = re.compile(r"^TRANSPARENCY-ROUTE-HOLD edits (\d+) \| placements \d+ \| held-last \d+$", re.M)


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


def run_sequence(ctx, name, extra):
    """One 120-frame toggle sequence of APP (no --pipeline-sync, --no-pipeline-archive, the fallback trace) into OUTDIR/<name>, its report
    in OUTDIR/report.json (`seq`) or OUTDIR/<name>/report.json; returns (folder, report path, log text)."""
    folder = ctx.out / name
    folder.mkdir(parents=True, exist_ok=True)
    ag.clear_frames(folder)
    report_path = ctx.out / "report.json" if name == "seq" else folder / "report.json"
    report_path.unlink(missing_ok=True)
    argv = [ctx.binary, *APP, "--frames", str(SEQUENCE_FRAMES), "--warmup", "0", "--no-ui", "--no-vsync", "--no-pipeline-archive",
            "--material-toggle-every", TOGGLE_EVERY, *extra, "--capture-sequence", str(folder), "--report", str(report_path)]
    _, log = ag.run_engine(ctx, name, argv, folder, debug_layer=True, extra_env=FALLBACK_TRACE)
    ag.require_frames(name, folder, SEQUENCE_FRAMES)
    return folder, report_path, log


def fallback_problems(name, report, log):
    """Decision D8: every fallback draw of a sequence is named by the trace and is one of F15's load transients."""
    fallback = ag.fallback_draws(report)
    sites = [site.strip() for site in FALLBACK_USE.findall(log)]
    other = sorted({site for site in sites if site not in F15_TRANSIENT_SITES})
    problems = []
    if len(sites) != fallback:
        problems.append(f"{name}: pipelines.measured.fallbackDraws {fallback}, but the fallback trace names {len(sites)} use(s)")
    if other:
        problems.append(f"{name}: pipelines.measured.fallbackDraws {fallback}: fallback use outside F15's load transients ({', '.join(other)})")
    return fallback, {site: sites.count(site) for site in sorted(set(sites))}, problems


def load_transient_frames(classes, report, problems):
    """Decision D18 (closure attempt 7b, 18.1): the frames of a sequence that may equal none of the three references because they drew
    with one of F15's load transients.  D8 admitted those fallbacks as image-identical from 18 draws all in the first frame; on attempt
    7b's binary the cold asynchronous compile (--no-pipeline-archive) served the material union's base pipeline through frame 6 (60
    draws, report pipelines.lastFallbackFrame 6) and frames 1-6 shaded the slab with it (F15.1's counted transient, wrong shading by
    contract).  Admitted only when every fallback use is a traced F15 load transient (`problems` empty: D8), the report carries
    lastFallbackFrame and the last fallback lies before the first flip (frame TOGGLE_EVERY): the unmatched frames at or before it.  Any
    unmatched frame after it, or a transient that reaches a flip, stays a failure."""
    pipelines = (report or {}).get("pipelines") or {}
    last = pipelines.get("lastFallbackFrame")
    if problems or not ag.fallback_draws(report) or type(last) is not int or not 0 <= last < int(TOGGLE_EVERY):
        return []
    return [index for index in range(min(last + 1, len(classes))) if classes[index] == "neither"]


def route_holds(log):
    """The routed holds of a run: the `edits` of its TRANSPARENCY-ROUTE-HOLD line (src/app/engine_f16_oit.cpp finishF16Oit; printed only
    when a routed hold started), 0 without the line."""
    found = ROUTE_HOLD_LINE.findall(log)
    return int(found[-1]) if found else 0


def judge_deferral(ctx, rig, control):
    published = ctx.state["published"]
    reasons = []
    folders = [ctx.out / "seq", ctx.out / "held", ctx.out / "declared", *(ctx.out / f"ref-{state}" for state in ag.STATES)]
    # The deferral sequence: R7's routed hold makes R20's routed-volume deferral unreachable in the product (a routed volume applies only
    # once the copy's pipeline is final, and a held one prewarms it), so the deferral path -- the volume's draw skipped while its copy
    # compiles, the composite leaving the uncovered pixels untouched -- is exercised through the TEST --debug-route-depth-unheld (the order
    # before R7).  By construction: nothing requests the copy before the flip that applies the slab (no routed volume at the load, no held
    # prewarm, no particles), and a request made in a frame is final at the earliest at the next PipelineCache::beginFrame.
    extra = [UNHELD] + (["--pipeline-sync"] if control == "pipeline-sync" else [])  # the control: compiled on the render thread, nothing defers
    sequence, report_path, sequence_log = run_sequence(ctx, "seq", extra)
    # The product sequence (no TEST switch): the routed hold replaces the deferral.
    held, held_report_path, held_log = run_sequence(ctx, "held", [])
    digests = {state: run_reference(ctx, state) for state in ag.STATES}
    if len(set(digests.values())) != len(ag.STATES):
        raise ag.InvalidRun("the three reference images do not differ pairwise")
    by_digest = {value: state for state, value in digests.items()}
    classes = [by_digest.get(ag.digest(ag.frame_path(sequence, index)), "neither") for index in range(SEQUENCE_FRAMES)]
    report = ag.read_json(report_path)
    deferred_total = ag.required(report, "transparency", "opaque_depth_deferred_frames_total")
    deferred_draws = ag.required(report, "transparency", "deferred_draws")
    fallback, sites, problems = fallback_problems("seq", report, sequence_log)
    ag.neither_diagnostics(ctx, classes)
    for index in load_transient_frames(classes, report, problems):  # decision D18
        classes[index] = LOAD_TRANSIENT
    published["classes"] = {kind: classes.count(kind) for kind in CLASS_KINDS}
    published["load_transient_frames"] = [index for index, kind in enumerate(classes) if kind == LOAD_TRANSIENT]
    neither = [index for index, kind in enumerate(classes) if kind == "neither"]
    if neither:
        reasons.append(f"{len(neither)} sequence frame(s) equal none of the three references (first frame {neither[0]})")
    published.update({"opaque_depth_deferred_frames_total": deferred_total, "deferred_draws": deferred_draws, "fallback_draws": fallback,
                      "fallback_sites": sites})
    if deferred_total == 0 or deferred_draws == 0 or published["classes"]["absent"] == 0:
        # deferred_draws also counts held frames (a held routed delta is a held frame): the absent frames prove the skipped draw itself
        reasons.append(f"the deferral was not exercised: opaque_depth_deferred_frames_total {deferred_total}, deferred_draws {deferred_draws}, "
                       f"absent frames {published['classes']['absent']}")
    reasons += problems
    # The product sequence: every frame is the F15-glass or the raster state (never the deferred one), the copy never deferred, and the
    # routed hold carried the flip (at least one held edit: the copy is first requested by the held prewarm, after the sync that held it).
    held_classes = [by_digest.get(ag.digest(ag.frame_path(held, index)), "neither") for index in range(SEQUENCE_FRAMES)]
    held_report = ag.read_json(held_report_path)
    held_total = ag.required(held_report, "transparency", "opaque_depth_deferred_frames_total")
    held_fallback, held_sites, held_problems = fallback_problems("held", held_report, held_log)
    for index in load_transient_frames(held_classes, held_report, held_problems):  # decision D18
        held_classes[index] = LOAD_TRANSIENT
    held_edits = route_holds(held_log)
    published["held"] = {"classes": {kind: held_classes.count(kind) for kind in CLASS_KINDS},
                         "opaque_depth_deferred_frames_total": held_total,
                         "deferred_draws": ag.required(held_report, "transparency", "deferred_draws"), "route_hold_edits": held_edits,
                         "fallback_draws": held_fallback, "fallback_sites": held_sites,
                         "unexpected_frames": [index for index, kind in enumerate(held_classes) if kind in ("absent", "neither")][:16]}
    counts = published["held"]["classes"]
    if counts["absent"] or counts["neither"]:
        reasons.append(f"held: {counts['absent']} deferred and {counts['neither']} unmatched frame(s) in the product sequence "
                       f"(first frame {published['held']['unexpected_frames'][0]}): the routed hold must replace the deferral")
    if held_total != 0:
        reasons.append(f"held: opaque_depth_deferred_frames_total {held_total} in the product sequence, expected 0 (the hold waits for the copy)")
    if held_edits == 0 or counts["blend"] == 0:
        reasons.append(f"held: the routed hold was not exercised (route-hold edits {held_edits}, raster frames {counts['blend']})")
    reasons += held_problems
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
