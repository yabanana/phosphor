#!/usr/bin/env python3
"""F16 battery row 23.2 (closure round, attempt 7): the O7 twin of every renderer process of a script key, in the first-use window form.

A script key's backend (tools/f16_*_check.sh, started as `zsh <script> <binary> <outdir> <rig>`) builds its renderer commands itself, so
23.2 cannot rebuild them.  23.2 instead gives the backend a shim folder (write_shim): `<folder>/phosphor` is this module's entry point and
every other entry of the real build folder is linked beside it (the backends find `particle_resim_cli` and the ctest folder next to the
binary).  For each renderer process the shim first runs the O7 TWIN -- the same arguments with `--warmup 0` (TWIN_WARMUP; a command
that warms up for W frames runs W more frames, so its timeline is unchanged), the one-shot
outputs dropped (TWIN_DROP; an output the command's own flags require, REQUIRED_BY, is redirected beside the twin report:
`<stem>.o7-volume-oracle`, never the original's folder, whose immutable snapshots would make the original fail), `--report` moved to
`<report stem>.o7.json` and
PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 in its environment (TRACE_ENV: src/platform/metal/gpu_memory.cpp logs every counted allocation with the
frame it happens in) -- then execs the original command, so the backend sees exactly its row-18 / 19 / 22 process (its verdict is not
23.2's concern).  A process without `--report` has nothing to classify: it is exec'd alone.  The twin's output goes to `<stem>.o7.log`.
`tokens` (write_shim) end both command lines: the --family / --extra forward of the row the key ran in (f16_check.forwarded_tokens), so a
key of row 19's `family-apple9/` folder gets its forced-Apple9 twin.

Rule O7 (WP EXCL, closure round; the owner ruling of 2026-12-06 that WP O7DEC applies in tools/f16_o7_sweep.py --window 2): under
`--warmup 0` frames 0 and 1 are the engine's first-use window (the first prepareFrame of every subsystem, the BLAS compaction of frame 1),
listed with their labels, and every later frame allocates nothing.  The earlier warmed twin (--warmup >= 64) hid every allocation of the
first 64 frames.  23.1 classes each script-key report `{CHECK}/<key folder>/<rel>/<name>.json` by its twin `<23.2 folder>/<key
folder>/<rel>/<name>.o7.json` and the trace in `<name>.o7.log` (tools/f16_battery.py o7_twin_verdict).
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

TWIN_WARMUP = 0                    # rule O7's first-use window form (module docstring)
TRACE_ENV = {"PHOSPHOR_TRACE_GPU_ALLOCATIONS": "1"}
# tools/f16_battery.py O7_OUTPUT_OPTIONS (a readback created at a capture frame inside the measured frames allocates), plus the outputs the
# script backends add: a PNG capture, a capture sequence and the particle dumps.
TWIN_DROP = ("--capture-linear", "--capture-linear-frame", "--capture-linear-signal", "--capture-linear-accumulate", "--export-reference",
             "--export-reference-frame", "--volume-oracle", "--export-fog", "--capture", "--capture-linear-sequence", "--debug-particles-dump",
             "--capture-sequence", "--capture-every",   # WP EXCL: the PNG sequence of the F15 clip commands (src/app/engine.cpp:491)
             "--capture-linear-level")   # 7c 23.2: the opaque-pyramid level count; refused without --capture-linear-signal
                                         # (src/core/launch_options_f16.cpp:434-441), so every pyr-checker level twin exited 1
# 7c 23.2: backend environment that only orders a dropped output.  PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE=pre-pack|post-pack places the guide
# capture pass (src/renderer/guide_capture.h:30-41, direct_lighting_passes.cpp:377-381) and is fatal without the linear capture the twin
# drops: guide-capture@overflow's control-pre-pack twins exited 1.  Without the capture the variable changes nothing in the frame.
TWIN_ENV_DROP = ("PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE",)
# tools/f16_battery.py O7_REQUIRED_BY: the volume oracle directory that the fog fixtures require (src/core/launch_options.cpp:1373, 1381)
REQUIRED_BY = {"--volume-oracle": ("--fog-homogeneous", "--fog-height-fixture")}
# Attempt 7b: renderer outputs a twin keeps (they can change what the run allocates, e.g. the lobe-guide readback) but must not write over
# the original's: a 23.2 command twin runs after its original, and `--dump-graph {STEP}/final.dot` of 18.46c.STEPS-23b-136-run rewrote the
# step's graph.  Each goes beside the twin report (src/core/launch_options.cpp: every option below takes an output path).
TWIN_REDIRECT = ("--dump-graph", "--harvest-pipelines", "--debug-lobe-guide-dump", "--export-class-manifest", "--gpu-capture-dir")
TWIN_TIMEOUT = 900


def twin_report(path):
    """`a/b/report.json` -> `a/b/report.o7.json`."""
    path = pathlib.PurePath(path)
    return str(path.with_name(f"{path.stem}.o7.json"))


def twin_trace(report):
    """The twin's own frame trace beside its report (review 2 of WP EXCL): `a/b/report.o7.json` -> `a/b/report.o7.trace.csv`.  The original
    command's `--frame-trace` file is rewritten by the original run that follows the twin: 23.1 reads this one."""
    return str(pathlib.PurePath(report).with_suffix(".trace.csv"))


def twin_log(report):
    """The twin's output beside its report: `a/b/report.o7.json` -> `a/b/report.o7.log`."""
    return str(pathlib.PurePath(report).with_suffix(".log"))


def _without(argv, options):
    out, skipping = [], False
    for token in argv:
        if token.startswith("--"):
            skipping = token in options
        if not skipping:
            out.append(token)
    return out


def _value(argv, option):
    indexes = [i for i, token in enumerate(argv) if token == option]
    return argv[indexes[-1] + 1] if indexes and indexes[-1] + 1 < len(argv) else None


def required(option, argv):
    """An output option the command's own flags require (REQUIRED_BY)."""
    return any(flag in argv for flag in REQUIRED_BY.get(option, ()))


def twin_argv(argv, twin=None):
    """The O7 twin of one renderer argv (without the binary), or None when the process writes no report.  `twin` is the twin report
    (default: twin_report of the original's); a required output goes beside it."""
    report = _value(argv, "--report")
    if report is None:
        return None
    twin = twin or twin_report(report)
    keep = {o for o in TWIN_DROP if required(o, argv)}
    drop = (set(TWIN_DROP) - keep) | {"--report", "--warmup"}
    warmup, frames = _value(argv, "--warmup"), _value(argv, "--frames")
    total = []   # a command that warms up keeps its timeline: its warm-up frames join the frame count (a toggle at frame T stays at frame T)
    if warmup not in (None, "0") and frames is not None and warmup.isdigit() and frames.isdigit():
        drop.add("--frames")
        total = ["--frames", str(int(frames) + int(warmup))]
    out = _without(argv, drop)
    for option in sorted(keep):   # the twin's own folder: the original's would hold the twin's snapshots first
        for i, token in enumerate(out[:-1]):
            if token == option:
                out[i + 1] = f"{str(pathlib.PurePath(twin).with_suffix(''))}-{option[2:]}"
    for i, token in enumerate(out[:-1]):   # review 2 of WP EXCL: the twin writes its own frame trace (its held-frame flags place the first activation)
        if token == "--frame-trace":
            out[i + 1] = twin_trace(twin)
        elif token in TWIN_REDIRECT:
            out[i + 1] = f"{str(pathlib.PurePath(twin).with_suffix(''))}-{token[2:]}{pathlib.PurePath(out[i + 1]).suffix}"
    return [*out, *total, "--warmup", str(TWIN_WARMUP), "--report", twin]


def twin_env(environ):
    """The twin's environment: the original's without TWIN_ENV_DROP, plus TRACE_ENV."""
    return {**{k: v for k, v in environ.items() if k not in TWIN_ENV_DROP}, **TRACE_ENV}


def main(real, argv, run=subprocess.run, execv=os.execv, tokens=()):
    argv = [*argv, *tokens]
    twin = twin_argv(argv)
    if twin is not None:
        log = pathlib.Path(twin_log(twin[-1]))
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "wb") as output:
            try:
                run([real, *twin], stdout=output, stderr=subprocess.STDOUT, timeout=TWIN_TIMEOUT, check=False, env=twin_env(os.environ))
            except subprocess.TimeoutExpired:
                pass   # no twin report: 23.1 classes the original O7-MISSING
    execv(real, [real, *argv])
    return 127


def write_shim(folder, real, build_dir, tokens=()):
    """The shim folder: `<folder>/phosphor` (this module's entry point for `real`, `tokens` appended to every renderer command line) and a
    link to every other entry of `build_dir`."""
    folder, real, build_dir = pathlib.Path(folder), pathlib.Path(real), pathlib.Path(build_dir)
    folder.mkdir(parents=True, exist_ok=False)
    for entry in sorted(build_dir.iterdir()):
        if entry.name != "phosphor":
            (folder / entry.name).symlink_to(entry)
    shim = folder / "phosphor"
    shim.write_text(f"#!{sys.executable} -I\n"
                    "import sys\n"
                    f"sys.path.insert(0, {str(pathlib.Path(__file__).resolve().parent)!r})\n"
                    "import f16_o7_shim\n"
                    f"sys.exit(f16_o7_shim.main({str(real)!r}, sys.argv[1:], tokens={list(tokens)!r}))\n")
    shim.chmod(0o755)
    return shim
