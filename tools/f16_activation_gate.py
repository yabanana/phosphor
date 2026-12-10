#!/usr/bin/env python3
"""F16 ticket 22 (brief 22b): the backend of the activation keys of tools/f16_keys/22.py.

  python3 -I tools/f16_activation_gate.py BINARY OUTDIR RIG [--control NAME]        (through tools/f16_activation_gate.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock, so this file takes no lock.  Stdlib only; the renderer
processes run one after the other.  Rigs (the command lines are, token for token, the 33 lines of `frozenLines()`,
tests/test_blend_gate.cpp:422-496, with `out/...` replaced by OUTDIR paths):
  hitch  hitch-declared  toggle-acceptance  sequence  sequence-cold  sequence-declared  matrix-overflow  matrix-apple9  matrix-rt
  matrix-csm  matrix-temporal  matrix-atmosphere  matrix-async  matrix-transients
F16 closure (OIT5, second review 1(e)), not a ticket-22 line: order-grow (activation-toggle/grow=1: a run-time BLEND edit, then 96
blended spheres spawned into recycled slots outgrow the transparent order ICB, which grows inside the frame's listed activation).
Controls (each must FAIL the gate, exit 1, or the runner exits 3): hitch/sync-cold, toggle-acceptance/no-toggle, sequence-cold/gate-off,
order-grow/no-spawn.

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (a crash, a signal, a timeout, an exhausted budget, a missing or wrong EXIT
line, an unreadable output, ANY exception after the argument checks, a failure to write summary.json).  OUTDIR/summary.json is written for 0, 1
and 3: {"rig", "control", "verdict", "reasons", "runs", "published"}.

Test seam: the environment variable F16_ACTIVATION_SCRIPT replaces tools/f16_activation_check.sh for `toggle-acceptance`; the tests use it and
nothing else does.

Frame-index spaces (22's R23): the trace `index` and the switch rows are MEASURED indices; the activation line's frame and the capture-sequence
file index are PRODUCED indices (warm-up included); measured = F - warm-up.

F16.46 (WP EXCL review, coordinator decision of 2026-12-07): activation-toggle's flips wait for a held BLEND edit (src/testbench/
toggle_schedule.h), so a slow first activation -- a cold compile of its pipelines under CPU contention, measured at 1985 ms against the
150-frame period, which left `applies 0` -- is never cut by the next flip.  Fast runs keep every flip on the period.  The sequence rows
take T1, T2, T3 from the engine's `Bench toggle (frame F)` lines (the period's frames are published as `period_frames`); the warm rows
publish the logged flips as `toggles`.  A flip that waits ActivationToggleWaitBound (900) updates, or one still due when the run ends,
makes the renderer print `ACTIVATION RIG TIMEOUT key=<scenario> held=<N> frame=<F>` and exit 1: the rig FAILS (verdict 1) with
`ACTIVATION RIG TIMEOUT key=<rig> held=<N> (...)`; the sequence rows first rerun a cut cycle with the doubled interval -- a timeout, or a
steady span ([A, T2), [T2, T3)) of fewer than STEADY_MIN frames (a flip that waited fires one update after the apply, so T2 = A + 1 when
the first activation outlasts the period) -- and FAIL when the rerun is still not evaluable.
"""
from __future__ import annotations

import csv
import hashlib
import json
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
import f16_check  # noqa: E402
import f16_png as png  # noqa: E402

REPO = HERE.parent
EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
USAGE = "usage: f16_activation_gate.py BINARY OUTDIR RIG [--control NAME]"
BUDGET_SECONDS = 270  # below the runner's 300 s (tools/f16_decal_check.py:58-59)
RUN_TIMEOUT_SECONDS = 120
NEITHER_DECODE_CAP = 4  # R11: the frames matching no reference that are decoded for diagnostics
WARMUP = 120  # tools/f16_activation_check.sh:35

# The ticket's command (tests/test_blend_gate.cpp benchArgs()); a later option replaces the value of the same option IN PLACE.
BASE = ["--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--resolution", "1920x1080",
        "--fixed-timestep", "--lighting-seed", "1"]
TOGGLE, DECLARED = "activation-toggle", "activation-toggle/declared=1"
GROW = "activation-toggle/grow=1"  # F16 closure (OIT5, second review 1(e))
GROW_EVERY, GROW_FRAMES, GROW_WARM_WARMUP, GROW_WARM_FRAMES = 150, 240, 360, 120
HALF = ["--resolution", "960x540"]
TWIN_FRAMES, TWIN_FIRST_JUDGED = 48, 16
REFERENCE_FRAME = 7
SEQUENCE_FRAMES = 360
STEADY_MIN = 3  # F16.46 (WP EXCL review 2): the frames a steady span needs to be judged (steady_shortfalls)
HELD_FLAG, COMPILE_FLAG = 32, 4  # src/diagnostics/frame_trace.h:34-39 (FrameHeldBlend, FrameGraphCompile)
STATES = ("opaque", "blend", "absent")

# src/renderer/blend_gate.h:70-71 and :83 (one full line each, no trailing text).
GATE_LINE = re.compile(r"^TRANSPARENCY-GATE held-frames (\d+) \| applies (\d+) \| applied-absent-frames (\d+) \| uncovered-blend-frames (\d+) \| "
                       r"activation-allocations (\d+)$")
ACTIVATION_LINE = re.compile(r"^TRANSPARENCY-ACTIVATION frame (\d+) \| allocations (\d+) \| measured ([01])$")
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
# src/platform/metal/mesh_renderer_transparent.cpp ensureTransparentOrderIcbs (a LOG_INFO line: searched, the log prefix precedes it).
ORDER_ICB_LINE = re.compile(r"Meshlet transparent order ICBs: (\d+) commands per frame slot \(bound: (\d+) transparent instances, (\d+) "
                            r"with held edits, (\d+) slots\)( -- grown at run time \(listed\))?$")
# F16.46 (WP EXCL review): src/app/engine_f16_oit.cpp noteF16ToggleTimeout / finishF16ActivationToggle (a flip that waited
# ActivationToggleWaitBound updates for a held BLEND edit, or one still due when the run ended; the engine exits 1), and the engine's
# `Bench toggle (frame F)` log line (src/app/engine.cpp: the produced frame of every flip, warm-up included).
TIMEOUT_LINE = re.compile(r"^ACTIVATION RIG TIMEOUT key=(\S+) held=(\d+) frame=(\d+)( \(the run ended\))?$")
TOGGLE_LINE = re.compile(r"Bench toggle \(frame (\d+)\)$")
# src/diagnostics/frame_trace.cpp:159-174; tools/f16_activation_check.sh:45, :51.
SWITCH_COUNT = re.compile(r"^SWITCH n=([0-9]+)")
SWITCH_HITCHES = re.compile(r" hitches ([0-9]+)")
SWITCH_COMPILE = re.compile(r"render-thread compile ([0-9.]+) ms")
SWITCH_THRESHOLD = re.compile(r"post-switch frames over ([0-9.]+) ms")
# src/platform/metal/async_compute_probe.cpp:170-172, src/platform/metal/graph_debug_passes.cpp:192-195 (the verdict is the last word).
SELF_CHECKS = {
    "matrix-async": ("async", "--debug-async-compute", "ASYNC-COMPUTE", r"frames=[0-9]+ checked=[0-9]+ mismatches=[0-9]+"),
    "matrix-transients": ("transients", "--debug-graph-transients", "GRAPH-TRANSIENTS",
                          r"frames=[0-9]+ checked=[0-9]+ mismatches=[0-9]+ heap=[0-9]+ unaliased=[0-9]+ aliased=[0-9]+"),
}
MATRIX_EXTRAS = {
    "matrix-apple9": ("apple9", ["--force-family", "apple9"]),
    "matrix-csm": ("csm", ["--rt", "off", "--shadows", "csm"]),
    "matrix-temporal": ("temporal", ["--post", "--upscaler", "temporal"]),
    "matrix-atmosphere": ("atmosphere", ["--atmosphere", "on", "--fog", "on"]),
    "matrix-rt": ("rt", ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi"]),
}
HANDLERS = {"hitch": "judge_hitch", "hitch-declared": "judge_hitch", "toggle-acceptance": "judge_acceptance",
            "sequence": "judge_sequence", "sequence-cold": "judge_sequence", "sequence-declared": "judge_sequence",
            "matrix-overflow": "judge_overflow", "matrix-async": "judge_self_check", "matrix-transients": "judge_self_check",
            **{rig: "judge_matrix" for rig in MATRIX_EXTRAS}, "order-grow": "judge_order_grow"}
CONTROLS = {"hitch": ("sync-cold",), "toggle-acceptance": ("no-toggle",), "sequence-cold": ("gate-off",), "order-grow": ("no-spawn",)}


class InvalidRun(Exception):
    """An invalid run (verdict 3): the reason goes into the summary."""


class RigTimeout(Exception):
    """F16.46 (WP EXCL review): the renderer printed ACTIVATION RIG TIMEOUT (a flip waited ActivationToggleWaitBound updates for a held
    BLEND edit, or the run ended with a flip still due): the rig's schedule did not hold, a FAILED gate (verdict 1), never a pass."""

    def __init__(self, name, lines):
        super().__init__(name)
        self.name, self.lines = name, lines

    def reason(self, rig, control):
        # A bound line names the bound (its held count); a run-end line names the cut; a run with both (device, delay 1200: the bound
        # at frame 1199, then a flip still due at 1320) names both, each with its own held count.
        bound = [int(line.group(2)) for line in self.lines if not line.group(4)]
        ended = [int(line.group(2)) for line in self.lines if line.group(4)]
        parts = [f"a flip waited the {max(bound)}-update bound"] if bound else []
        parts += [f"the run ended with a flip still due (held {ended[-1]})" if bound else "the run ended with a flip still due"] if ended else []
        held = max(bound) if bound else ended[-1]
        return f"ACTIVATION RIG TIMEOUT key={rig}{'/' + control if control else ''} held={held} ({self.name}: {'; '.join(parts)})"


class Context:
    def __init__(self, binary, outdir, state):
        self.binary = str(binary)
        self.out = pathlib.Path(outdir)
        self.state = state
        self.deadline = time.monotonic() + BUDGET_SECONDS


# --- command lines ----------------------------------------------------------------------------------------------------------------
def build(binary, *token_lists):
    """The binary, then each token list with an option already present REPLACED in place (else appended)."""
    command = [str(binary)]
    for tokens in token_lists:
        command = f16_check.replace_options(command, list(tokens))
    return command


def warm(frames, trace):
    """The activation script's own prefix (tools/f16_activation_check.sh:34-35)."""
    return ["--frames", str(frames), "--warmup", str(WARMUP), "--no-vsync", "--no-ui", "--frame-trace", str(trace)]


def toggles_150():
    """Measured indices of the edits of toggle 150 on WARM(600): produced frames k * 150 - 1 in [120, 719], minus the warm-up (22's R23)."""
    return [k * 150 - 1 - WARMUP for k in range(1, 5) if WARMUP <= k * 150 - 1 <= WARMUP + 599]


TOGGLES_150 = toggles_150()


def environment(debug_layer=False, extra=None):
    """The inherited environment without MTL_DEBUG_LAYER / MTL_SHADER_VALIDATION (tools/f16_activation_check.sh:34); the overflow row sets the
    debug layer only.  `extra`: variables added for one run (27b's deferral sequence: PHOSPHOR_TRACE_FALLBACK_USE)."""
    env = {key: value for key, value in os.environ.items() if key not in ("MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION")}
    if debug_layer:
        env["MTL_DEBUG_LAYER"] = "1"
    env.update(extra or {})
    return env


# --- one renderer process ---------------------------------------------------------------------------------------------------------
def timeout_for(ctx, name):
    left = ctx.deadline - time.monotonic()
    if left <= 0:
        raise InvalidRun(f"{name}: the {BUDGET_SECONDS} s budget of the call is exhausted")
    return min(RUN_TIMEOUT_SECONDS, left)


def run_engine(ctx, name, argv, folder, expected=(0,), debug_layer=False, extra_env=None):
    """Runs one renderer; returns (returncode, log text).  VALID only when it ended by itself, with a returncode in `expected` and a last
    non-blank log line `EXIT <returncode>`; otherwise InvalidRun (a crash, a signal or a timeout never counts as a failed gate)."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "engine.log"
    timeout = timeout_for(ctx, name)
    record = {"name": name, "argv": argv, "returncode": None, "seconds": None, "log": str(log)}
    ctx.state["runs"].append(record)
    begun = time.monotonic()
    with log.open("wb") as output:
        try:
            record["returncode"] = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, env=environment(debug_layer, extra_env),
                                                  check=False).returncode
        except subprocess.TimeoutExpired:
            record["seconds"] = round(time.monotonic() - begun, 2)
            raise InvalidRun(f"{name}: the renderer timed out after {timeout:.0f} s") from None
    record["seconds"] = round(time.monotonic() - begun, 2)
    code = record["returncode"]
    text = log.read_text(errors="replace")
    if code < 0:
        raise InvalidRun(f"{name}: the renderer died with signal {-code}")
    lines = [line for line in text.splitlines() if line.strip()]
    match = EXIT_LINE.fullmatch(lines[-1]) if lines else None
    if match is None:
        raise InvalidRun(f"{name}: the last log line is not an EXIT line")
    if int(match.group(1)) != code:
        raise InvalidRun(f"{name}: the last EXIT line ({match.group(1)}) differs from the return code {code}")
    timeouts = [found for found in (TIMEOUT_LINE.fullmatch(line.strip()) for line in lines) if found]
    if timeouts:
        if code != 1:
            raise InvalidRun(f"{name}: an ACTIVATION RIG TIMEOUT line with the return code {code} (the engine exits 1 on it)")
        raise RigTimeout(name, timeouts)
    if code not in expected:
        raise InvalidRun(f"{name}: return code {code}, expected {' or '.join(str(e) for e in expected)}")
    return code, text


# --- parsers ----------------------------------------------------------------------------------------------------------------------
def read_json(path):
    try:
        document = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError) as error:
        raise InvalidRun(f"{path}: unreadable ({type(error).__name__})") from None
    if not isinstance(document, dict):
        raise InvalidRun(f"{path}: not a JSON object")
    return document


def required(document, *keys, where="report"):
    """document[k1][k2]...; a missing key is an invalid run."""
    value = document
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise InvalidRun(f"{where}: missing {'.'.join(keys)}")
        value = value[key]
    return value


def parse_switch(text):
    """The LAST `SWITCH ` line (tools/f16_activation_check.sh:43-53): none or unparsable fields are an invalid run."""
    lines = [line for line in text.splitlines() if line.startswith("SWITCH ")]
    if not lines:
        raise InvalidRun("no SWITCH line in the log")
    line = lines[-1]
    count, hitches = SWITCH_COUNT.search(line), SWITCH_HITCHES.search(line)
    if count is None or hitches is None:
        raise InvalidRun(f"cannot parse the SWITCH line: {line[:100]}")
    compile_ms, threshold = SWITCH_COMPILE.search(line), SWITCH_THRESHOLD.search(line)
    return {"n": int(count.group(1)), "hitches": int(hitches.group(1)), "compile_ms": float(compile_ms.group(1)) if compile_ms else None,
            "threshold_ms": float(threshold.group(1)) if threshold else None}


def switch_reasons(switch):
    return [] if switch["n"] >= 1 and switch["hitches"] == 0 else [f"SWITCH n={switch['n']} hitches {switch['hitches']}: need n >= 1 and no hitch"]


def parse_gate(text):
    """The last TRANSPARENCY-GATE line as a dict, or None (no gate line printed)."""
    found = None
    for line in text.splitlines():
        match = GATE_LINE.fullmatch(line)
        if match:
            found = dict(zip(("held_frames", "applies", "applied_absent_frames", "uncovered_blend_frames", "activation_allocations"),
                             (int(v) for v in match.groups())))
    return found


def parse_activations(text, warmup):
    """Every TRANSPARENCY-ACTIVATION line of the WHOLE log (the last one follows the SWITCH and PIPELINES lines), in order."""
    lines = []
    for line in text.splitlines():
        match = ACTIVATION_LINE.fullmatch(line)
        if match:
            frame, allocations, measured = int(match.group(1)), int(match.group(2)), int(match.group(3))
            lines.append({"frame": frame, "allocations": allocations, "measured": measured,
                          "measured_index": frame - warmup if measured else None})
    return lines


def gate_reasons(gate, uncovered=False):
    """The row rule: the gate line with applies >= 1 and applied-absent-frames 0 (a gate that never opens applies nothing)."""
    if gate is None:
        return ["no TRANSPARENCY-GATE line"]
    reasons = []
    if gate["applies"] < 1:
        reasons.append(f"gate applies {gate['applies']}, need at least 1")
    if gate["applied_absent_frames"] != 0:
        reasons.append(f"applied-absent-frames {gate['applied_absent_frames']}")
    if uncovered and gate["uncovered_blend_frames"] != 0:
        reasons.append(f"uncovered-blend-frames {gate['uncovered_blend_frames']}")
    return reasons


def read_trace(path):
    """(frames {index: {flags, cpu, event}}, switch indices) of a frame-trace CSV (src/diagnostics/frame_trace.cpp:177-199)."""
    try:
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        frames, switches = {}, []
        for row in rows:
            if row["kind"] == "frame":
                frames[int(row["index"])] = {"flags": int(row["flags"]), "cpu": float(row["cpuMs"]), "event": float(row["eventMs"] or 0)}
            elif row["kind"] == "switch":
                switches.append(int(row["index"]))
    except (OSError, ValueError, KeyError) as error:
        raise InvalidRun(f"{path}: unreadable trace ({type(error).__name__})") from None
    return frames, switches


def held_frame_list(path):
    """The frame indexes a frame-trace CSV flags FrameHeldBlend, sorted; None when the file is missing, unreadable or has no frame rows."""
    try:
        with open(path, newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row.get("kind") == "frame"]
        flagged = sorted(int(row["index"]) for row in rows if int(row["flags"]) & HELD_FLAG)
    except (OSError, ValueError, KeyError):
        return None
    return flagged if rows else None


def first_activation_end(t1, held_total, applies, toggles, held_frames, frames):
    """(A, None) or (None, why): the frame A at which the first activation's held edit applies -- the one rule of the O7 twin
    (tools/f16_battery.py o7_twin_verdict) and of the run-time allocation check (tools/f16_activation_allocations.py), review 2 of WP EXCL.
    The gate line's held-frames count the held frames of the WHOLE run, a later held edit included (`applies` counts the edits), so
    T1 + held-frames is A only when one edit applied.  With the run's own frame trace (`held_frames`: the FrameHeldBlend flags, in the same
    frame numbering as T1) A is the last consecutive held frame from T1 on, plus one -- T1 when nothing is held from T1 on.  Without it:
    T1 + held-frames, capped at the frame before the next flip when several edits applied (a flip waits for the held edit, so the first
    one applies before it fires).  `toggles` are the logged flip frames, `frames` the run's frame count in the same numbering as T1 (None:
    unknown).  A held edit that is still held at the last frame of the run is (None, why): the schedule was cut."""
    if held_frames is not None:
        run = [frame for frame in held_frames if frame >= t1]
        if not run:
            return t1, None
        last = run[0]
        for frame in run[1:]:
            if frame != last + 1:
                break
            last = frame
        if frames is not None and last >= frames - 1:
            return None, f"frames {run[0]}-{last} are flagged held to the last frame of the run ({frames} frames): the held edit never applied"
        return last + 1, None
    if held_total == 0:
        return t1, None
    end = t1 + held_total
    later = [frame for frame in toggles if frame > t1]
    if applies >= 2 and later:
        end = min(end, later[0] - 1)
    if frames is not None and end >= frames - 1:
        return None, (f"held-frames {held_total} from T1 {t1} reach the last frame {frames - 1} of the run ({frames} frames): "
                      f"the held edit never applied")
    return end, None


def fallback_draws(report):
    return required(report, "pipelines", "measured", "fallbackDraws")


# --- the warm-up rows (hitch, matrix) ---------------------------------------------------------------------------------------------
def warm_row(ctx, folder_name, scenario, toggle, extra=(), read_files=True):
    """One WARM(600) run (22's lines 1-2) and everything its judgments read (a control reads the log only: `read_files` False)."""
    folder = ctx.out / folder_name
    for stale in (folder / "trace.csv", folder / "report.json"):
        stale.unlink(missing_ok=True)
    argv = build(ctx.binary, warm(600, folder / "trace.csv"), BASE,
                 ["--material-scenario", scenario, "--material-toggle-every", str(toggle), "--report", str(folder / "report.json")], extra)
    code, text = run_engine(ctx, folder_name, argv, folder)
    data = {"folder": folder, "text": text, "switch": parse_switch(text), "gate": parse_gate(text), "lines": parse_activations(text, WARMUP)}
    if read_files:
        data["report"] = read_json(folder / "report.json")
        data["frames"], data["switches"] = read_trace(folder / "trace.csv")
    return data


def allocation_reasons(ctx, data):
    """22's R11 / R15: on a warm-up row gpu_allocations equals the sum of N over the `measured 1` lines (both published)."""
    allocations = required(data["report"], "gpu_allocations")
    total = sum(line["allocations"] for line in data["lines"] if line["measured"] == 1)
    ctx.state["published"].update({"gpu_allocations": allocations, "activation_allocations_measured": total})
    return [] if allocations == total else [f"gpu_allocations {allocations} differs from the sum of the measured activation lines {total}"]


def toggle_lines(text):
    """F16.46 (WP EXCL review): the produced frames of the engine's `Bench toggle (frame F)` lines, in order (a flip that waited for a
    held BLEND edit is at its real frame, not on the fixed period)."""
    return [int(found.group(1)) for found in (TOGGLE_LINE.search(line) for line in text.splitlines()) if found]


def publish_warm(ctx, data):
    published = ctx.state["published"]
    published.update({"switch": data["switch"], "gate_line": data["gate"], "activation_lines": data["lines"], "toggles_150": TOGGLES_150})
    # The measured indices of the flips the engine logged (TOGGLES_150 when a fast run kept the period; a deferred flip moves).
    logged = [frame - WARMUP for frame in toggle_lines(data["text"]) if frame >= WARMUP]
    toggles = logged or TOGGLES_150
    published["toggles"] = toggles
    applies = []
    for index in sorted(set(data["switches"]) - set(toggles)):
        row = data["frames"].get(index)
        applies.append({"index": index, "cpu_minus_event_ms": round(row["cpu"] - row["event"], 4) if row else None,
                        "steady_threshold_ms": data["switch"]["threshold_ms"]})
    published["apply_frames"] = applies


def judge_hitch(ctx, rig, control):
    if control == "sync-cold":
        # 22's line 1 plus the cold flags: only a VALID run is read; it fails the gate only on hitches >= 1 AND a render-thread compile.
        data = warm_row(ctx, "hitch-cold", TOGGLE, 150, ["--pipeline-sync", "--no-pipeline-archive"], read_files=False)
        ctx.state["published"]["switch"] = data["switch"]
        switch = data["switch"]
        if switch["hitches"] >= 1 and (switch["compile_ms"] or 0) > 0:
            return [f"hitches {switch['hitches']} with render-thread compile {switch['compile_ms']} ms"]
        return []
    declared = rig == "hitch-declared"
    data = warm_row(ctx, rig, DECLARED if declared else TOGGLE, 20 if declared else 150)
    publish_warm(ctx, data)
    reasons = switch_reasons(data["switch"])
    if declared:
        # A declared scene never defers (22's R4): no allocation in a measured frame, no held frame (the gate line is optional).
        allocations = required(data["report"], "gpu_allocations")
        ctx.state["published"]["gpu_allocations"] = allocations
        if allocations != 0:
            reasons.append(f"gpu_allocations {allocations}, expected 0")
        measured = [line for line in data["lines"] if line["measured"] == 1]
        if measured:
            reasons.append(f"{len(measured)} TRANSPARENCY-ACTIVATION line(s) with measured 1")
        if data["gate"] is not None and data["gate"]["held_frames"] != 0:
            reasons.append(f"held-frames {data['gate']['held_frames']} on a declared scene")
        return reasons
    return reasons + gate_reasons(data["gate"]) + allocation_reasons(ctx, data)


def judge_matrix(ctx, rig, control):
    folder_name, extra = MATRIX_EXTRAS[rig]
    data = warm_row(ctx, folder_name, TOGGLE, 150, extra)
    publish_warm(ctx, data)
    reasons = switch_reasons(data["switch"]) + gate_reasons(data["gate"], uncovered=rig == "matrix-rt")
    fallback = fallback_draws(data["report"])
    ctx.state["published"]["fallback_draws"] = fallback
    if fallback != 0:
        reasons.append(f"pipelines.measured.fallbackDraws {fallback}")
    reasons += allocation_reasons(ctx, data)
    if rig == "matrix-rt":
        reasons += twin_reasons(ctx)
    return reasons


# --- capture sequences ------------------------------------------------------------------------------------------------------------
def frame_path(folder, index):
    return pathlib.Path(folder) / f"frame-{index:06d}.png"


def digest(path):
    header, data = png.png_signature(path)
    return hashlib.sha256(header + data).hexdigest()


def clear_frames(folder):
    for stale in pathlib.Path(folder).glob("frame-*.png"):
        stale.unlink()


def require_frames(name, folder, count):
    for index in range(count):
        if not frame_path(folder, index).is_file():
            raise InvalidRun(f"{name}: {frame_path(folder, index).name} is missing ({count} frames expected)")


def twin_reasons(ctx):
    """18a's R19 (22's line 6, R8): a refit run against a `--rt-tlas-rebuild-every 1` run; frames 16..47 must be equal by signature."""
    folders = {}
    for name, extra in (("twin-refit", []), ("twin-rebuild", ["--rt-tlas-rebuild-every", "1"])):
        folder = ctx.out / name
        folders[name] = folder
        folder.mkdir(parents=True, exist_ok=True)
        clear_frames(folder)
        argv = build(ctx.binary, BASE, HALF, ["--material-scenario", TOGGLE],
                     ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--frames", str(TWIN_FRAMES), "--warmup", "0",
                      "--material-toggle-every", "16", "--pipeline-sync", "--no-ui", "--no-vsync", "--capture-sequence", str(folder)], extra)
        run_engine(ctx, name, argv, folder)
        require_frames(name, folder, TWIN_FRAMES)
    first = None
    for index in range(TWIN_FIRST_JUDGED, TWIN_FRAMES):
        if digest(frame_path(folders["twin-refit"], index)) != digest(frame_path(folders["twin-rebuild"], index)):
            first = index
            break
    twin = {"first_differing_frame": first, "differing_pixels": None, "bbox": None}
    ctx.state["published"]["twin"] = twin
    if first is None:
        return []
    count, box = png.diff_box(png.decode(frame_path(folders["twin-refit"], first)), png.decode(frame_path(folders["twin-rebuild"], first)))
    twin["differing_pixels"], twin["bbox"] = count, list(box) if box else None
    return [f"the TLAS refit and rebuild runs differ at frame {first} ({count} pixels)"]


def toggle_frames(every):
    """The period's flip frames (published beside the logged ones: they differ only when a flip waited for a held BLEND edit)."""
    return [every * k - 1 for k in (1, 2, 3)]


def sequence_toggles(text, frames):
    """F16.46 (WP EXCL review): (T1, T2, T3), the first three flips the engine logged inside the run, or None with fewer."""
    logged = [frame for frame in toggle_lines(text) if frame < frames]
    return tuple(logged[:3]) if len(logged) >= 3 else None


def run_sequence(ctx, scenario, every, frames, extra):
    """22's line 4 (or its rerun); returns the trace and the report after the validity checks."""
    folder = ctx.out / "seq"
    folder.mkdir(parents=True, exist_ok=True)
    clear_frames(folder)
    for stale in (ctx.out / "trace.csv", ctx.out / "report.json"):
        stale.unlink(missing_ok=True)
    argv = build(ctx.binary, BASE, HALF, ["--material-scenario", scenario],
                 ["--frames", str(frames), "--warmup", "0", "--material-toggle-every", str(every), "--no-ui", "--no-vsync", "--capture-sequence",
                  str(folder), "--frame-trace", str(ctx.out / "trace.csv"), "--report", str(ctx.out / "report.json")], extra)
    code, text = run_engine(ctx, "seq", argv, folder)
    require_frames("seq", folder, frames)
    trace, _ = read_trace(ctx.out / "trace.csv")
    if len(trace) != frames:
        raise InvalidRun(f"seq: {len(trace)} trace frame rows, expected {frames}")
    return trace, read_json(ctx.out / "report.json"), text


def steady_shortfalls(toggles, first):
    """F16.46 (WP EXCL review 2, finding 3): the steady spans the sequence judge reads -- [A, T2) (state blend) and [T2, T3) (state opaque),
    A the first unheld frame -- that hold fewer than STEADY_MIN frames, as text.  A flip that waits for a held BLEND edit fires on the
    update after the apply (T2 = A + 1 when the edit outlasts the period) and the overdue flips fire on consecutive updates (T3 = T2 + 1,
    tests/test_blend_gate.cpp: 150, 471, 472), so such a span is one frame and `a < i < t2` is empty: a check that cannot be evaluated
    is never a pass.  Frames A and the one before T2 are not interior; STEADY_MIN = 3 leaves at least one interior frame."""
    t1, t2, t3 = toggles
    return [f"{label} = [{low}, {high}) holds {high - low} frame(s), the judge needs {STEADY_MIN}"
            for label, low, high in (("[A, T2)", first, t2), ("[T2, T3)", t2, t3)) if high - low < STEADY_MIN]


def first_unheld(trace, start, frames):
    for index in range(start, frames):
        if not trace[index]["flags"] & HELD_FLAG:
            return index
    return None


def reference_digests(ctx):
    digests = {}
    for state in STATES:
        folder = ctx.out / f"ref-{state}"
        folder.mkdir(parents=True, exist_ok=True)
        clear_frames(folder)
        argv = build(ctx.binary, BASE, HALF, ["--material-scenario", f"activation-toggle/state={state}"],
                     ["--frames", "8", "--warmup", "0", "--pipeline-sync", "--no-ui", "--no-vsync", "--capture-sequence", str(folder)])
        run_engine(ctx, f"ref-{state}", argv, folder)
        require_frames(f"ref-{state}", folder, REFERENCE_FRAME + 1)
        digests[state] = digest(frame_path(folder, REFERENCE_FRAME))
    if len(set(digests.values())) != len(STATES):
        raise InvalidRun("the three reference images do not differ pairwise")
    return digests


def classify(ctx, digests, frames):
    by_digest = {value: state for state, value in digests.items()}
    folder = ctx.out / "seq"
    return [by_digest.get(digest(frame_path(folder, index)), "neither") for index in range(frames)]


def neither_diagnostics(ctx, classes):
    """Decodes the first NEITHER_DECODE_CAP `neither` frames against the opaque and blend references (published only)."""
    frames = [index for index, kind in enumerate(classes) if kind == "neither"]
    ctx.state["published"]["neither_frames"] = frames
    decoded = []
    references = {state: png.decode(frame_path(ctx.out / f"ref-{state}", REFERENCE_FRAME)) for state in ("opaque", "blend")} if frames else {}
    for index in frames[:NEITHER_DECODE_CAP]:
        image = png.decode(frame_path(ctx.out / "seq", index))
        entry = {"frame": index}
        for state, reference in references.items():
            try:
                count, box = png.diff_box(image, reference)
                entry[f"vs_{state}"] = {"differing_pixels": count, "bbox": list(box) if box else None}
            except ValueError as error:
                entry[f"vs_{state}"] = {"error": str(error)}
        decoded.append(entry)
    ctx.state["published"]["neither_decoded"] = decoded


def spans_equal(classes, low, high, want, label):
    bad = [index for index in range(low, min(high, len(classes))) if classes[index] != want]
    return [f"{label}: {len(bad)} frame(s) in [{low}, {high}) are not state={want} (first {bad[0]}, is {classes[bad[0]]})"] if bad else []


def judge_sequence(ctx, rig, control):
    declared, gate_off = rig == "sequence-declared", control == "gate-off"
    scenario = DECLARED if declared else TOGGLE
    extra = (["--no-pipeline-archive"] if rig == "sequence-cold" else []) + (["--debug-transparency-corrupt", "blend-gate-off"] if gate_off else [])
    published = ctx.state["published"]
    every, frames = 120, SEQUENCE_FRAMES
    # F16.46 (WP EXCL review): T1, T2, T3 are the flips the engine logged (a flip waits for a held BLEND edit), never the period's frames.
    cut = None
    try:
        trace, report, text = run_sequence(ctx, scenario, every, frames, extra)
        toggles = sequence_toggles(text, frames)
    except RigTimeout as timeout:  # the run ended with a flip still due: a cut cycle, rerun below (a control or declared row fails)
        if declared or gate_off:
            raise
        cut, toggles, trace = timeout, None, None
    first = first_unheld(trace, toggles[0], frames) if toggles and not declared and not gate_off else None
    short = steady_shortfalls(toggles, first) if toggles and first is not None else []
    if not declared and not gate_off and (toggles is None or first is None or short):
        # The ticket: "never judged on a cut cycle": one rerun with the doubled interval (a timeout of the rerun fails the gate).  With the
        # held-edit deferral a slow first activation no longer overlaps T2 (the flip waits): the cycle is cut when a steady span is left
        # too short to judge (review 2, finding 3).
        every, frames = 240, 2 * SEQUENCE_FRAMES
        published["rerun"] = {"first_unheld_frame_of_first_run": first, "toggles_of_first_run": list(toggles) if toggles else None,
                              "steady_shortfalls_of_first_run": short,
                              "timeout_of_first_run": cut.reason(rig, control) if cut else None}
        trace, report, text = run_sequence(ctx, scenario, every, frames, extra)
        toggles = sequence_toggles(text, frames)
        if toggles is None:
            raise InvalidRun(f"fewer than three `Bench toggle (frame F)` lines in the {frames} frames even with the doubled interval: "
                             f"{toggle_lines(text)}")
        first = first_unheld(trace, toggles[0], frames)
        if first is None:
            raise InvalidRun(f"no unheld frame from the first toggle frame {toggles[0]} on, even with the doubled interval")
        short = steady_shortfalls(toggles, first)
        if short:   # not evaluable: never a pass (review 2, finding 3), a FAILED gate like a timeout of the rerun
            published["rerun"]["steady_shortfalls_of_second_run"] = short
            published.update({"toggle_frames": list(toggles), "first_unheld_frame": first, "period_frames": toggle_frames(every)})
            return [f"the steady spans cannot be evaluated even with the doubled interval (T1 {toggles[0]}, A {first}, T2 {toggles[1]}, "
                    f"T3 {toggles[2]}): " + "; ".join(short)]
    if toggles is None:
        raise InvalidRun(f"seq: fewer than three `Bench toggle (frame F)` lines in the {frames} frames: {toggle_lines(text)}")
    t1, t2, t3 = toggles
    if first is None:
        first = first_unheld(trace, t1, frames)  # published only (control and declared rows)
    published.update({"toggle_frames": [t1, t2, t3], "first_unheld_frame": first, "period_frames": toggle_frames(every)})
    digests = reference_digests(ctx)
    classes = classify(ctx, digests, frames)
    published["classes"] = {kind: classes.count(kind) for kind in (*STATES, "neither")}
    neither_diagnostics(ctx, classes)
    gate, lines = parse_gate(text), parse_activations(text, 0)
    allocations = required(report, "gpu_allocations")
    published.update({"gpu_allocations": allocations, "activation_allocations_measured": sum(l["allocations"] for l in lines if l["measured"] == 1),
                      "gate_line": gate, "activation_lines": lines})
    held = [index for index in range(frames) if trace[index]["flags"] & HELD_FLAG]
    published["held_frames_flagged"] = len(held)
    if gate_off:
        # The control reads only a valid run (exit 0, EXIT 0) with the gate line (always printed under blend-gate-off); 22's R9 / R5.
        if gate is None:
            raise InvalidRun("blend-gate-off printed no TRANSPARENCY-GATE line")
        published["deferred_frames_total"] = required(report, "transparency", "deferred_frames_total")
        published["image_violations"] = {"state_absent_frames": classes.count("absent"),
                                         "opaque_frames_without_held_flag_in_window": sum(
                                             1 for index in range(t1, t2) if classes[index] == "opaque" and index not in held)}
        return [f"applied-absent-frames {gate['applied_absent_frames']}"] if gate["applied_absent_frames"] >= 1 else []
    deferred = required(report, "transparency", "deferred_draws")
    total = required(report, "transparency", "deferred_frames_total")
    fallback = fallback_draws(report)
    published["deferred_draws"], published["fallback_draws"] = deferred, fallback
    reasons = []
    if declared:
        # 22's line 4, declared: never defers; blend from the toggle frame on.
        if deferred != 0 or held:
            reasons.append(f"a declared scene deferred (deferred_draws {deferred}, {len(held)} held frame(s))")
        reasons += spans_equal(classes, 0, t1, "opaque", "before the first toggle")
        reasons += spans_equal(classes, t1, t2, "blend", "from the first toggle")
        reasons += spans_equal(classes, t2, t3, "opaque", "after the second toggle")
        reasons += spans_equal(classes, t3, t3 + 1, "blend", "the third toggle frame")
    else:
        a = first
        reasons += spans_equal(classes, 0, a, "opaque", "before the first unheld frame")
        not_held = [index for index in range(t1, a) if index not in held]
        if not_held:
            reasons.append(f"frames {not_held[:3]} of [T1, A) carry no held flag")
        late = [index for index in held if index >= a]
        if late:
            reasons.append(f"held flag after A on frame {late[0]}")
        reasons += spans_equal(classes, a, t2, "blend", "[A, T2)")
        reasons += spans_equal(classes, t2, t3, "opaque", "[T2, T3)")
        reasons += spans_equal(classes, t3, t3 + 1, "blend", "T3 (22's R4)")
        stray = [index for index, kind in enumerate(classes) if kind in ("absent", "neither")]
        if stray:
            reasons.append(f"{len(stray)} frame(s) equal state=absent or no reference (first {stray[0]})")
        if deferred != len(held):
            reasons.append(f"deferred_draws {deferred} differs from the {len(held)} held frame(s)")
        compile_frames = {index for index in range(frames) if trace[index]["flags"] & COMPILE_FLAG}
        for needed in (a, t2):
            if needed not in compile_frames:
                reasons.append(f"no FrameGraphCompile flag on frame {needed}")
        inside = sorted(i for i in compile_frames if a < i < t2 or t2 < i < t3)
        if inside:
            reasons.append(f"FrameGraphCompile inside a steady span at frame {inside[0]}")
        reasons += gate_reasons(gate)
    if total != 0:
        reasons.append(f"deferred_frames_total {total}, expected 0")
    if fallback != 0:
        reasons.append(f"pipelines.measured.fallbackDraws {fallback}")
    return reasons


# --- toggle acceptance ------------------------------------------------------------------------------------------------------------
def judge_acceptance(ctx, rig, control):
    """04's acceptance through tools/f16_activation_check.sh (the script's own verdict is the observable; it hides the app log)."""
    script = os.environ.get("F16_ACTIVATION_SCRIPT") or str(REPO / "tools" / "f16_activation_check.sh")  # the env var is a test seam
    build_dir = pathlib.Path(ctx.binary).parent
    every = "0" if control == "no-toggle" else "20"
    argv = ["bash", script, str(build_dir), "600", *BASE, "--material-scenario", TOGGLE, "--material-toggle-every", every]
    ctx.out.mkdir(parents=True, exist_ok=True)
    stdout_path, stderr_path = ctx.out / "script.stdout", ctx.out / "script.stderr"
    timeout = timeout_for(ctx, "acceptance")
    record = {"name": "acceptance", "argv": argv, "returncode": None, "seconds": None}
    ctx.state["runs"].append(record)
    begun = time.monotonic()
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        try:
            record["returncode"] = subprocess.run(argv, stdout=out, stderr=err, timeout=timeout, env=environment(), check=False).returncode
        except subprocess.TimeoutExpired:
            raise InvalidRun(f"acceptance: the script timed out after {timeout:.0f} s") from None
    record["seconds"] = round(time.monotonic() - begun, 2)
    code = record["returncode"]
    stdout, stderr = stdout_path.read_text(errors="replace"), stderr_path.read_text(errors="replace")
    trace = build_dir / "activation-trace.csv"
    if not trace.is_file():
        raise InvalidRun("the script left no activation-trace.csv")
    shutil.copyfile(trace, ctx.out / "activation-trace.csv")
    switch_lines = [line for line in stdout.splitlines() if line.startswith("SWITCH ")]
    ctx.state["published"]["script_exit"] = code
    ctx.state["published"]["switch_line"] = switch_lines[-1] if switch_lines else None
    if code not in (0, 1):
        raise InvalidRun(f"the activation script exited {code}")
    if code == 1 and ("exited with a failure" in stderr or not switch_lines):  # tools/f16_activation_check.sh:37, :44
        raise InvalidRun("the activation script reports an app failure or printed no SWITCH line")
    if control == "no-toggle":
        if code == 0:
            return []
        if re.match(r"^SWITCH n=0\b", switch_lines[-1]) and "FAIL: no switch record (SWITCH n=0" in stderr:  # tools/f16_activation_check.sh:47-49
            return ["the script reports SWITCH n=0 for a run that toggles nothing"]
        raise InvalidRun("no-toggle: the script failed for another reason than SWITCH n=0")
    return [] if code == 0 else [f"the activation script failed: {stderr.strip().splitlines()[-1] if stderr.strip() else 'exit 1'}"]


# --- the order ICB's run-time growth (F16 closure, OIT5, second review 1(e)) ----------------------------------------------------
def parse_order_icb(text):
    """Every order-ICB sizing line of the log, in order: {commands, frame_bound, capacity_bound, slots, grown}."""
    lines = []
    for line in text.splitlines():
        match = ORDER_ICB_LINE.search(line)
        if match:
            commands, frame, capacity, slots = (int(match.group(i)) for i in range(1, 5))
            lines.append({"commands": commands, "frame_bound": frame, "capacity_bound": capacity, "slots": slots, "grown": bool(match.group(5))})
    return lines


def growths(sizes):
    """The run-time growths of a run's sizing lines: a line marked run-time whose commands exceed the previous line's.  The engine marks
    every run-time sizing `grown at run time (listed)`, also the CREATION of the first ICB at a run-time activation (device run of
    2026-12-06: the no-spawn control's single 64-command line), which is not a growth."""
    return [current for previous, current in zip(sizes, sizes[1:]) if current["grown"] and current["commands"] > previous["commands"]]


def shortfall_reasons(report):
    """No short order-ICB frame (tools/f16_check.py order_shortfall_problems); this rig's reports must carry the transparency object."""
    if not isinstance(report.get("transparency"), dict):
        return ["the report has no transparency object"]
    return f16_check.order_shortfall_problems(report, required=True)


def grow_edits(every):
    """(blend, destroy, spawn) produced frames of activation-toggle/grow=1 with toggle `every` (update k runs on produced frame k - 1)."""
    return every - 1, 2 * every - 1, 2 * every


def judge_order_grow(ctx, rig, control):
    """activation-toggle/grow=1 (src/testbench/transparency_validation.h ActivationGrow*): the pane turns BLEND at run time (the first
    activation sizes the order ICB), then 96 blended spheres are spawned into the slots of 96 destroyed opaque ones; the transparent
    instances (97) outgrow the ICB, which must grow at run time INSIDE the frame's listed activation.  Two runs:
      grow       WARM(240): every edit is measured -- gpu_allocations equals the sum of the measured activation lines (22's R11), a listed
                 line on the spawn frame, the grown ICB holds the bound, the gate line is clean, no short frame;
      grow-warm  the edits in a 360-frame warm-up, 120 measured frames: gpu_allocations 0 (O7 after the activation window), no measured
                 activation line, the ICB grew, no short frame.
    Control no-spawn (toggle 200: the spawn of update 401 is after the run's 360 frames) must fail: no run-time growth."""
    if control == "no-spawn":
        data = warm_row(ctx, "order-grow-nospawn", GROW, 200, ["--frames", str(GROW_FRAMES)], read_files=False)
        sizes = parse_order_icb(data["text"])
        ctx.state["published"].update({"order_icb_lines": sizes, "activation_lines": data["lines"]})
        return [] if growths(sizes) else ["no run-time growth of the transparent order ICB"]
    reasons = []
    blend, destroy, spawn = grow_edits(GROW_EVERY)
    data = warm_row(ctx, "order-grow", GROW, GROW_EVERY, ["--frames", str(GROW_FRAMES)])
    sizes = parse_order_icb(data["text"])
    published = ctx.state["published"]
    published.update({"edits": {"blend": blend, "destroy": destroy, "spawn": spawn}, "gate_line": data["gate"],
                      "activation_lines": data["lines"], "order_icb_lines": sizes})
    reasons += gate_reasons(data["gate"]) + allocation_reasons(ctx, data)
    reasons += shortfall_reasons(data["report"])
    frames = {line["frame"] for line in data["lines"] if line["measured"] == 1}
    if blend not in frames:
        reasons.append(f"no measured activation line on the blend frame {blend} (lines on {sorted(frames)})")
    if spawn not in frames:
        reasons.append(f"no measured activation line on the spawn frame {spawn}: the order ICB's growth is not listed (lines on {sorted(frames)})")
    grown = growths(sizes)
    if not grown:
        reasons.append("no run-time growth of the transparent order ICB")
    elif grown[-1]["commands"] < max(grown[-1]["frame_bound"], grown[-1]["capacity_bound"]) and grown[-1]["commands"] < grown[-1]["slots"]:
        reasons.append(f"the grown order ICB ({grown[-1]['commands']} commands) is below its bound {grown[-1]}")
    elif grown[-1]["commands"] > grown[-1]["slots"]:
        reasons.append(f"the grown order ICB ({grown[-1]['commands']} commands) exceeds the slot capacity {grown[-1]['slots']}")
    # O7 after the activation window: the same edits inside the warm-up.
    folder = ctx.out / "order-grow-warm"
    (folder / "report.json").unlink(missing_ok=True)
    argv = build(ctx.binary, ["--frames", str(GROW_WARM_FRAMES), "--warmup", str(GROW_WARM_WARMUP), "--no-vsync", "--no-ui"], BASE,
                 ["--material-scenario", GROW, "--material-toggle-every", str(GROW_EVERY), "--report", str(folder / "report.json")])
    _, text = run_engine(ctx, "order-grow-warm", argv, folder)
    report = read_json(folder / "report.json")
    warm_lines = parse_activations(text, GROW_WARM_WARMUP)
    warm_allocations = required(report, "gpu_allocations")
    published["warm"] = {"gpu_allocations": warm_allocations, "activation_lines": warm_lines, "order_icb_lines": parse_order_icb(text)}
    if warm_allocations != 0:
        reasons.append(f"warm: gpu_allocations {warm_allocations} after the activation window, expected 0 (O7)")
    if any(line["measured"] == 1 for line in warm_lines):
        reasons.append("warm: a measured TRANSPARENCY-ACTIVATION line after the activation window")
    if not growths(published["warm"]["order_icb_lines"]):
        reasons.append("warm: no run-time growth of the transparent order ICB in the warm-up")
    reasons += ["warm: " + problem for problem in shortfall_reasons(report)]
    return reasons


# --- overflow, async, transients --------------------------------------------------------------------------------------------------
def judge_overflow(ctx, rig, control):
    folder = ctx.out / "overflow"
    (folder / "report.json").unlink(missing_ok=True)
    argv = build(ctx.binary, BASE, ["--material-scenario", TOGGLE],
                 ["--frames", "120", "--warmup", "0", "--material-toggle-every", "30", "--no-ui", "--no-vsync", "--report", str(folder / "report.json"),
                  "--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"])
    code, text = run_engine(ctx, "overflow", argv, folder, expected=(1,), debug_layer=True)  # R7: the forced overflow exits 1
    report = read_json(folder / "report.json")
    problems = f16_check.overflow_problems(code, text, report, frames=120)
    if problems:
        raise InvalidRun("not a valid forced-overflow run: " + "; ".join(problems))
    gate = parse_gate(text)
    ctx.state["published"].update({"gate_line": gate, "activation_lines": parse_activations(text, 0)})
    reasons = list(f16_check.validation_problems(folder, "overflow"))
    reasons += gate_reasons(gate)
    fallback = fallback_draws(report)
    if fallback != 0:
        reasons.append(f"pipelines.measured.fallbackDraws {fallback}")
    return reasons


def judge_self_check(ctx, rig, control):
    folder_name, flag, label, fields = SELF_CHECKS[rig]
    folder = ctx.out / folder_name
    (folder / "report.json").unlink(missing_ok=True)
    argv = build(ctx.binary, BASE, ["--material-scenario", TOGGLE],
                 ["--frames", "240", "--warmup", "0", "--material-toggle-every", "60", "--no-ui", "--no-vsync", "--report", str(folder / "report.json")], [flag])
    code, text = run_engine(ctx, folder_name, argv, folder, expected=(0, 1))
    failing = re.search(rf"^{label} {fields} FAIL$", text, re.M)
    passing = re.search(rf"^{label} {fields} PASS$", text, re.M)
    if code == 1 and not failing:  # engine.cpp:724-725: the probe's failure sets the exit code; anything else is a crash
        raise InvalidRun("exit 1 without the self-check's own FAIL line")
    gate = parse_gate(text)
    ctx.state["published"].update({"gate_line": gate, "self_check": (failing or passing).group(0) if (failing or passing) else None})
    reasons = [] if passing and not failing else [f"the {label} self-check does not report PASS"]
    return reasons + gate_reasons(gate)


# --- command line -----------------------------------------------------------------------------------------------------------------
def parse_arguments(argv):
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
    if rig not in HANDLERS:
        return f"unknown rig {rig!r} (one of {', '.join(HANDLERS)})"
    if control is not None and control not in CONTROLS.get(rig, ()):
        return f"unknown control {control!r} for the rig {rig}"
    return binary, outdir, rig, control


def write_summary(outdir, state):
    folder = pathlib.Path(outdir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(state, indent=2) + "\n")


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    state = {"rig": rig, "control": control, "verdict": None, "reasons": [], "runs": [], "published": {}}
    try:
        ctx = Context(binary, outdir, state)
        pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
        reasons = globals()[HANDLERS[rig]](ctx, rig, control)
        verdict = EXIT_FAILED if reasons else EXIT_MET
        state["reasons"] = list(reasons)
    except RigTimeout as timeout:  # F16.46 (WP EXCL review): a failed gate with its own line, whatever the judgment would have said;
        # in a control it would pass for the control's designed failure, so a control run with a timeout is invalid instead.
        verdict, state["reasons"] = EXIT_INVALID if control else EXIT_FAILED, [timeout.reason(rig, control)]
    except InvalidRun as error:
        verdict, state["reasons"] = EXIT_INVALID, [str(error)]
    except Exception:  # a crash of the backend is an invalid run (3), never a failed gate (1)
        verdict, state["reasons"] = EXIT_INVALID, [traceback.format_exc().strip().splitlines()[-1]]
    state["verdict"] = verdict
    try:
        write_summary(outdir, state)
    except Exception as error:  # a verdict without its evidence is an invalid run
        print(f"activation: cannot write summary.json: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_INVALID
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"activation rig {rig}{' control ' + control if control else ''}: {name}" + (f": {'; '.join(state['reasons'])}" if state["reasons"] else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
