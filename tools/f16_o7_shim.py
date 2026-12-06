#!/usr/bin/env python3
"""F16 battery row 23.2 (closure round, attempt 7): the warmed-up O7 twin of every renderer process of a script key.

A script key's backend (tools/f16_*_check.sh, started as `zsh <script> <binary> <outdir> <rig>`) builds its renderer commands itself, so
23.2 cannot rebuild them.  23.2 instead gives the backend a shim folder (write_shim): `<folder>/phosphor` is this module's entry point and
every other entry of the real build folder is linked beside it (the backends find `particle_resim_cli` and the ctest folder next to the
binary).  For each renderer process the shim first runs the O7 TWIN -- the same arguments with `--warmup` raised to at least O7_WARMUP, the
one-shot outputs dropped (TWIN_DROP, except an option the command's own flags require, REQUIRED_BY) and `--report` moved to
`<report stem>.o7.json` -- then execs the original command unchanged, so the backend sees exactly its row-18 process (its verdict is not
23.2's concern).  A process without `--report` has nothing to classify: it is exec'd alone.  The twin's output goes to `<stem>.o7.log`.

23.1 classes each script-key report `{CHECK}/<key folder>/<rel>/<name>.json` by its twin `<23.2 folder>/<key folder>/<rel>/<name>.o7.json`.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

O7_WARMUP = 64                     # tools/f15_chess_check.py:12 (`--o7` runs with --warmup 64); tools/f16_battery.py O7_WARMUP
# tools/f16_battery.py O7_OUTPUT_OPTIONS (a readback created at a capture frame inside the measured frames allocates), plus the outputs the
# script backends add: a PNG capture, a capture sequence and the particle dumps.
TWIN_DROP = ("--capture-linear", "--capture-linear-frame", "--capture-linear-signal", "--capture-linear-accumulate", "--export-reference",
             "--export-reference-frame", "--volume-oracle", "--export-fog", "--capture", "--capture-linear-sequence", "--debug-particles-dump")
REQUIRED_BY = {"--volume-oracle": "--fog-homogeneous"}   # tools/f16_battery.py O7_REQUIRED_BY
TWIN_TIMEOUT = 900


def twin_report(path):
    """`a/b/report.json` -> `a/b/report.o7.json`."""
    path = pathlib.PurePath(path)
    return str(path.with_name(f"{path.stem}.o7.json"))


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


def twin_argv(argv):
    """The O7 twin of one renderer argv (without the binary), or None when the process writes no report."""
    report = _value(argv, "--report")
    if report is None:
        return None
    warm = _value(argv, "--warmup")
    warmup = max(O7_WARMUP, int(warm)) if warm is not None and warm.isdigit() else O7_WARMUP
    drop = {o for o in TWIN_DROP if REQUIRED_BY.get(o) not in argv} | {"--report", "--warmup"}
    return [*_without(argv, drop), "--warmup", str(warmup), "--report", twin_report(report)]


def main(real, argv, run=subprocess.run, execv=os.execv):
    twin = twin_argv(argv)
    if twin is not None:
        log = pathlib.Path(twin[-1]).with_suffix(".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "wb") as output:
            try:
                run([real, *twin], stdout=output, stderr=subprocess.STDOUT, timeout=TWIN_TIMEOUT, check=False)
            except subprocess.TimeoutExpired:
                pass   # no twin report: 23.1 classes the original O7-MISSING
    execv(real, [real, *argv])
    return 127


def write_shim(folder, real, build_dir):
    """The shim folder: `<folder>/phosphor` (this module's entry point for `real`) and a link to every other entry of `build_dir`."""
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
                    f"sys.exit(f16_o7_shim.main({str(real)!r}, sys.argv[1:]))\n")
    shim.chmod(0o755)
    return shim
