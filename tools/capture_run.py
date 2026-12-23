"""The command line, the renderer processes and the verdict of a capture tool: `BINARY OUTDIR RIG [--control NAME]`.

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run.  Any exception after the argument checks is an invalid run, a failed write of
summary.json included; OUTDIR/summary.json is written for 0, 1 and 3.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np

import f16_check
import gpu_lock
import pfm

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
VERDICTS = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}
BUDGET_SECONDS = 270  # of the renderer runs of an invocation, below the 300 s of tools/f16_check.py
RUN_TIMEOUT_SECONDS = 120
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")


class InvalidRun(Exception):
    """A run (or the whole invocation) that is not evidence: exit 3."""


def threshold(gate, field):
    try:
        return f16_check.THRESHOLDS["gates"][gate][field]
    except (KeyError, TypeError) as error:
        raise InvalidRun(f"tools/f16_thresholds.json has no gates.{gate}.{field}") from error


def start_renderer(name, command, log, timeout, env=()):
    """Runs one renderer process on a free GPU with its output in `log`: the return code, None on a timeout.  It sees the pairs of `env` and
    no other PHOSPHOR_DIAGNOSTIC_* variable: a switch left in the caller's shell must not reach a run."""
    busy = gpu_lock.running_gpu_processes()
    if busy:
        raise InvalidRun(f"{name}: another GPU process is running ({', '.join(busy)})")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("PHOSPHOR_DIAGNOSTIC_")} | dict(env)
    with log.open("wb") as output:
        try:
            return subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, check=False, env=environment).returncode
        except subprocess.TimeoutExpired:
            return None


def exit_line_problem(returncode, text):
    """The renderer prints `EXIT <code>` last: None, or why the log disagrees with the return code."""
    found = [m.group(1) for m in map(EXIT_LINE.match, text.splitlines()) if m]
    if found and int(found[-1]) == returncode:
        return None
    return f"the last EXIT line ({found[-1] if found else 'missing'}) differs from the return code {returncode}"


def read_report_file(path):
    try:
        document = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def read_pfm(data, width, height):
    """float32 (H, W, 3), top row first; ValueError when the capture is malformed or of another extent."""
    found_width, found_height, values = pfm.parse(data, "capture")
    if (found_width, found_height) != (width, height):
        raise ValueError(f"capture is {found_width} x {found_height}, expected {width} x {height}")
    return np.frombuffer(values, dtype=np.float32).reshape(height, width, 3)


def ordered_ints(image):
    bits = np.ascontiguousarray(image, dtype=np.float32).view(np.int32).astype(np.int64)
    return np.where(bits < 0, -(bits & 0x7FFFFFFF), bits)


def ulp_distance(a, b):
    """Distance in representable floats, per channel (+0 and -0 are the same value)."""
    return np.abs(ordered_ints(a) - ordered_ints(b))


def bit_differs(a, b):
    """Boolean (H, W): some channel differs bit for bit."""
    return (np.ascontiguousarray(a, dtype=np.float32).view(np.uint32) != np.ascontiguousarray(b, dtype=np.float32).view(np.uint32)).any(axis=2)


def table_plan(rigs, controls):
    """The `plan` of a tool with a fixed rig table; `controls` maps a control to the rigs that define it."""
    def plan(rig, control, outdir):
        if rig not in rigs:
            raise ValueError(f"unknown rig {rig!r} (one of {', '.join(rigs)})")
        if control is not None and control not in controls:
            raise ValueError(f"unknown control {control!r} (one of {', '.join(controls)})")
        if control is not None and rig not in controls[control]:
            raise ValueError(f"the control {control} is defined for the rigs {', '.join(controls[control])} only")
        return rig
    return plan


def parse_arguments(argv, plan):
    """(binary, outdir, rig, control, plan(rig, control, outdir)) or an error text."""
    arguments, control = list(argv), None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            return "--control needs a value"
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 3:
        return "expected BINARY OUTDIR RIG"
    binary, outdir, rig = arguments
    try:
        planned = plan(rig, control, outdir)
    except ValueError as error:
        return str(error)
    if not pathlib.Path(binary).is_file():
        return f"BINARY {binary!r} is not a file"
    return binary, outdir, rig, control, planned


def one_line(text):
    return " ".join(str(text).split())


def plain(value):
    if hasattr(value, "tolist"):  # numpy scalars and arrays
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2, default=plain) + "\n")


def run_tool(argv, *, usage, label, plan, run, fields):
    """Parses `argv` (None = the process's), runs `run(binary, outdir, planned, control, summary) -> (verdict, reason)` and returns the exit
    status.  `fields(planned)` gives the tool's own entries of the summary."""
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv, plan)
    if isinstance(parsed, str):
        print(f"{usage}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control, planned = parsed
    summary = {"rig": rig, "control": control, "exit": EXIT_INVALID, "reason": "", "runs": [], **fields(planned)}
    run_error = write_error = None
    try:
        pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
        verdict, reason = run(binary, outdir, planned, control, summary)
    except Exception as error:  # noqa: BLE001 - ANY failure of a tool is an invalid run, never a failed gate (exit 1)
        verdict = EXIT_INVALID
        reason = run_error = str(error) if isinstance(error, InvalidRun) else f"{type(error).__name__}: {error}"
    reason = one_line(reason)
    summary["exit"], summary["reason"] = verdict, reason
    try:
        write_summary(outdir, summary)
    except Exception as error:  # noqa: BLE001 - a failed write is an invalid run too
        write_error = f"cannot write summary.json: {type(error).__name__}: {error}"
        verdict = EXIT_INVALID
    problems = ([f"invalid run: {one_line(run_error)}"] if run_error else []) + ([one_line(write_error)] if write_error else [])
    if problems:
        print(f"{label} {rig}: " + "; ".join(problems), file=sys.stderr)
    print(f"{label} {rig}{' control ' + control if control else ''}: {VERDICTS[verdict]}" + (f": {reason}" if reason else ""))
    return verdict
