#!/usr/bin/env python3
"""F16 closure round (attempt 7), ticket 28.j3 / R11: the legacy forward-path half of `ras-liquid-flat-bed`'s report check.

Brief 28 (6): "`--transparency off` and the legacy forward path on `ras-liquid-flat-bed`: no validation message, report `effective: off`".  The
`--transparency off` half is the registered key `ras-liquid-flat-bed@transparency-off`.  The forward path takes no linear capture (the launcher
refuses --capture-linear without --render-path visibility, src/core/launch_options.cpp), so it cannot be a capture key: this script runs the
scenario on `--render-path forward` with API and shader validation and judges the process and its report.

  f16_forward_path_check.py BINARY OUTDIR [--control visibility]

Judged: the renderer exits 0 with no validation or error line (tools/run_checked.py's rule, under MTL_DEBUG_LAYER / MTL_SHADER_VALIDATION), and
report.json holds `transparency.requested` true, `transparency.effective` false, `transparency.reason` "forward path" (the reason is the
forward path's, not "off": the option is on).  The control `visibility` runs the same scenario on the visibility path, whose report says
effective true / reason "": the verdict of the same predicate must be "failed".

Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run (the renderer failed or printed a validation message, the report is missing or
unreadable); OUTDIR/summary.json for 0, 1 and 3.  One renderer process, no lock of its own (the runner holds the GPU lock).
"""
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_checked  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 180
USAGE = "usage: f16_forward_path_check.py BINARY OUTDIR [--control visibility]"
SCENARIO = "ras-liquid-flat-bed"
VALIDATE_ENV = {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog",
                "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}  # tools/f16_check.py VALIDATE_ENV
WANTED = {"requested": True, "effective": False, "reason": "forward path"}


class InvalidRun(Exception):
    """A run that is not evidence: exit 3."""


def command(binary, outdir, control=None):
    path = ["--render-path", "visibility", "--geometry-path", "mesh"] if control == "visibility" else ["--render-path", "forward"]
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", SCENARIO, *path, "--rt", "off", "--shadows", "off",
            "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--legacy-environment", "--resolution", "1280x720",
            "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--offscreen",
            "--no-pipeline-archive", "--transparency", "on", "--report", str(pathlib.Path(outdir) / "report.json")]


def judge(report):
    """[problems] of a parsed report against WANTED."""
    transparency = report.get("transparency") if isinstance(report, dict) else None
    if not isinstance(transparency, dict):
        return ["the report has no transparency object"]
    problems = []
    for field, wanted in WANTED.items():
        found = transparency.get(field, "<absent>")
        if type(found) is not type(wanted) or found != wanted:
            problems.append(f"transparency.{field} is {found!r}, expected {wanted!r}")
    return problems


def run(binary, outdir, control):
    out = pathlib.Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "engine.log"
    status = run_checked.run_checked(command(binary, out, control), log, expected=0, timeout=TIMEOUT_SECONDS,
                                     env=dict(os.environ, **VALIDATE_ENV))
    if not status["passed"]:
        raise InvalidRun("the renderer run failed: " + "; ".join(status["failures"]))
    report_path = out / "report.json"
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError) as error:
        raise InvalidRun(f"report.json is missing or unreadable: {error}") from None
    return judge(report), report


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    control = None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            print(f"{USAGE}\nerror: --control needs a value", file=sys.stderr)
            return EXIT_USAGE
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 2 or control not in (None, "visibility"):
        print(f"{USAGE}\nerror: expected BINARY OUTDIR [--control visibility]", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir = arguments
    if not pathlib.Path(binary).is_file():
        print(f"{USAGE}\nerror: BINARY {binary!r} is not a file", file=sys.stderr)
        return EXIT_USAGE
    summary = {"control": control, "scenario": SCENARIO}
    try:
        problems, report = run(binary, outdir, control)
        summary["transparency"] = report.get("transparency")
        verdict, reason = (EXIT_FAILED, "; ".join(problems)) if problems else (EXIT_MET, "")
    except InvalidRun as error:
        verdict, reason = EXIT_INVALID, str(error)
    except Exception as error:  # noqa: BLE001 - any failure of this script is an invalid run, never a failed gate
        verdict, reason = EXIT_INVALID, f"{type(error).__name__}: {error}"
    summary["exit"], summary["reason"] = verdict, reason
    (pathlib.Path(outdir)).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"forward path report{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
