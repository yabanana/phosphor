#!/usr/bin/env python3
"""Device checks of the decals: `BINARY OUTDIR CASE [--control NAME]` (through tools/decal_check.sh), started by tools/f16_check.py
(kind `script`) while it holds the GPU lock.  Exit status and summary.json: tools/capture_run.py.

The tile mask cases run one renderer process with `--debug-decals 1` and judge its `DECALS check frame` lines and the report.  The control
`mask` clears a bit of every 7th non-zero tile, so it must fail: every check prints FAIL with outside-band > 0.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from typing import NamedTuple

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_run import EXIT_FAILED, EXIT_MET, InvalidRun, run_tool, table_plan  # noqa: E402
import f16_check  # noqa: E402

USAGE = "usage: decal_check.py BINARY OUTDIR CASE [--control NAME]"
TIMEOUT_SECONDS = 240  # below the runner's 300 s: a hung renderer is never orphaned by the runner's timeout
BASE = ("--scene procedural --bench 2 --material-scenario decal-mask-64 --render-path visibility --geometry-path mesh --rt off "
        "--shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --resolution 1280x720 --warmup 32 "
        "--frames 32 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --debug-decals 1").split()
APPEAR_FRAME = 60  # the decal of `decal-mask-appear` is created by the 61st update
PASS_NAME = "Decal tile mask"


class Case(NamedTuple):
    options: str = ""              # replaces or extends BASE
    count: int = 64                # decals.count_last
    tiles: int | None = None       # exact decals.tiles_touched_last; None = more than zero
    no_allocations: bool = False   # gpu_allocations must be 0
    appears: bool = False          # no decal before APPEAR_FRAME
    cold: bool = False             # no --pipeline-sync: the decal pipelines compile during the run


APPEAR = "--material-scenario decal-mask-appear --warmup 64"
CASES = {
    "decal-mask-64": Case(no_allocations=True),
    "decal-mask-64-1080": Case("--resolution 1920x1080", no_allocations=True),
    "decal-mask-near": Case("--material-scenario decal-mask-near", count=1, tiles=3600, no_allocations=True),  # 80 x 45 tiles
    "decal-mask-behind": Case("--material-scenario decal-mask-behind", count=1, tiles=0, no_allocations=True),
    "decal-mask-appear": Case(APPEAR + " --frames 64", count=1, no_allocations=True, appears=True),
    # 600 frames in all: the pipelines compiled cold must be final before the last one
    "decal-mask-appear-nosync": Case(APPEAR + " --frames 536 --no-pipeline-archive", count=1, no_allocations=True, appears=True, cold=True),
    "decal-mask-64-apple9": Case("--force-family apple9", no_allocations=True),
    "decal-mask-64-async": Case("--debug-async-compute"),
    "decal-mask-64-transients": Case("--debug-graph-transients"),
    "decal-mask-64-temporal": Case("--post --upscaler temporal"),
    "decal-mask-64-resize": Case("--resize-every 20"),
    "decal-mask-64-scale": Case("--post --upscaler native --render-scale 0.75", no_allocations=True),
}
CONTROLS = {"mask": "--debug-decals-corrupt mask"}

DECALS_LINE = re.compile(r"^DECALS check frame (\d+) \| (?:absent|(PASS|FAIL) missing (\d+) outside-band (\d+) band (\d+) counter (\d+) "
                         r"nonzero (\d+))\s*$")
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")


def build_command(binary, outdir, name, control):
    case = CASES[name]
    command = [str(binary)] + f16_check.replace_options(BASE, case.options.split())
    if case.cold:
        command.remove("--pipeline-sync")
    if control:
        command += CONTROLS[control].split()
    return command + ["--report", str(pathlib.Path(outdir) / "report.json")]


def parse_decals(text):
    """Every DECALS check line in log order: dicts with `frame`, `verdict` (PASS | FAIL | absent) and, when checked, the counters."""
    found = []
    for match in filter(None, map(DECALS_LINE.match, text.splitlines())):
        entry = {"frame": int(match.group(1)), "verdict": match.group(2) or "absent"}
        if match.group(2):
            entry.update(zip(("missing", "outside_band", "band", "counter", "nonzero"), map(int, match.groups()[2:])))
        found.append(entry)
    return found


def pass_names(report):
    names = set()
    for unit in report.get("passes") or []:
        if isinstance(unit, dict):
            names.add(unit.get("name"))
            names.update(unit.get("passes") or [])
    return names


def metrics(lines, report, draws):
    checked = [e for e in lines if e["verdict"] != "absent"]
    return {
        "pass_frames": sum(1 for e in lines if e["verdict"] == "PASS"),
        "fail_frames": [e["frame"] for e in lines if e["verdict"] == "FAIL"],
        "absent_frames": [e["frame"] for e in lines if e["verdict"] == "absent"],
        "max_missing": max((e["missing"] for e in checked), default=0),
        "max_outside_band": max((e["outside_band"] for e in checked), default=0),
        "band_total": sum(e["band"] for e in checked),
        "band_max": max((e["band"] for e in checked), default=0),
        "decals": report.get("decals") if isinstance(report.get("decals"), dict) else None,
        "gpu_allocations": report.get("gpu_allocations"),
        "fallback_draws": draws,
        "decal_pass_in_report": PASS_NAME in pass_names(report),
    }


def is_count(value):
    return isinstance(value, int) and not isinstance(value, bool)


def gate_reasons(case, total, lines, report):
    reasons = []
    frames = [e["frame"] for e in lines]
    if frames != list(range(total)):
        missing = sorted(set(range(total)) - set(frames))
        duplicated = sorted({f for f in frames if frames.count(f) > 1})
        reasons.append(f"check frames are not 0 .. {total - 1} once each ({len(frames)} lines, missing {missing[:5]}, duplicated {duplicated[:5]})")
    absent = [e["frame"] for e in lines if e["verdict"] == "absent"]
    if case.cold:  # the pass also waits for its pipelines, so the absent prefix has no fixed end
        if absent != list(range(len(absent))) or len(absent) < APPEAR_FRAME:
            reasons.append(f"absent frames must be a prefix 0 .. k - 1 with k >= {APPEAR_FRAME}, got {len(absent)} lines")
        if not lines or lines[-1]["verdict"] != "PASS":
            reasons.append("the last frame is not a PASS line")
    elif case.appears:
        if absent != list(range(APPEAR_FRAME)):
            reasons.append(f"absent frames must be exactly 0 .. {APPEAR_FRAME - 1}, got {absent[:3]} .. {absent[-3:]} ({len(absent)})")
    elif absent:
        reasons.append(f"the pass was absent on frames {absent[:5]}")
    failed = next((e for e in lines if e["verdict"] == "FAIL"), None)
    if failed:
        reasons.append(f"frame {failed['frame']}: FAIL missing {failed['missing']} outside-band {failed['outside_band']}")

    decals = report.get("decals")
    if not isinstance(decals, dict):
        reasons.append("the report has no decals object")
        decals = {}
    passes = sum(1 for e in lines if e["verdict"] == "PASS")
    expected = {"effective": True, "count_last": case.count, "dropped_last": 0, "rejected_last": 0, "check_failures": 0, "checks": passes}
    for name, value in expected.items():
        if decals.get(name) != value:
            reasons.append(f"decals.{name} is {decals.get(name)!r}, expected {value!r}")
    deferred = decals.get("deferred_frames_total")
    if case.cold:
        if not is_count(deferred) or deferred < 1:
            reasons.append(f"decals.deferred_frames_total is {deferred!r}, expected >= 1")
    elif deferred != 0:
        reasons.append(f"decals.deferred_frames_total is {deferred!r}, expected 0")
    tiles = decals.get("tiles_touched_last")
    if case.tiles is not None:
        if tiles != case.tiles:
            reasons.append(f"decals.tiles_touched_last is {tiles!r}, expected {case.tiles}")
    elif not is_count(tiles) or tiles <= 0:
        reasons.append(f"decals.tiles_touched_last is {tiles!r}, expected > 0")
    if PASS_NAME not in pass_names(report):
        reasons.append(f"'{PASS_NAME}' is not among the report's passes")
    if case.no_allocations and report.get("gpu_allocations") != 0:
        reasons.append(f"gpu_allocations is {report.get('gpu_allocations')!r}, expected 0")
    return reasons


def check_validity(case, returncode, text, report, lines, draws):
    """Raises InvalidRun when the run is not evidence."""
    exit_lines = [m.group(1) for m in map(EXIT_LINE.match, text.splitlines()) if m]
    if returncode < 0 or returncode > 1:
        raise InvalidRun(f"return code {returncode}")
    if not exit_lines or int(exit_lines[-1]) != returncode:
        raise InvalidRun(f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}")
    if draws is None or (draws > 0 and not case.cold):
        raise InvalidRun(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if report is None:
        raise InvalidRun("no readable report.json")
    if "apple9" in case.options and "apple9" not in str((report.get("hardware") or {}).get("effective_capabilities", "")).lower():
        raise InvalidRun("hardware.effective_capabilities is not apple9")
    has_fail = any(e["verdict"] == "FAIL" for e in lines)
    if has_fail != (returncode == 1):
        raise InvalidRun("exit 1 without a DECALS ... | FAIL line" if returncode == 1 else "exit 0 with a DECALS ... | FAIL line")


def run_case(binary, outdir, name, control, summary):
    case = CASES[name]
    command = build_command(binary, outdir, name, control)
    record = {"command": command, "returncode": None}
    summary["runs"].append(record)
    log = pathlib.Path(outdir) / "engine.log"
    with log.open("wb") as output:
        try:
            record["returncode"] = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS,
                                                  check=False).returncode
        except subprocess.TimeoutExpired as error:
            raise InvalidRun(f"the renderer timed out after {TIMEOUT_SECONDS} s") from error
    text = log.read_text(errors="replace")
    try:
        report = f16_check.read_report(outdir)
    except (OSError, ValueError):
        report = None
    lines, draws = parse_decals(text), f16_check.fallback_draws(text)
    summary.update(metrics(lines, report or {}, draws))
    check_validity(case, record["returncode"], text, report, lines, draws)

    if control:
        if lines and all(e["verdict"] == "FAIL" and e["outside_band"] > 0 for e in lines):
            return EXIT_FAILED, ""
        return EXIT_MET, "the control did not fail every check with outside-band > 0"
    total = int(command[command.index("--warmup") + 1]) + int(command[command.index("--frames") + 1])
    reasons = gate_reasons(case, total, lines, report)
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def main(argv=None):
    return run_tool(argv, usage=USAGE, label="decal case", plan=table_plan(CASES, {"mask": ("decal-mask-64",)}), run=run_case,
                    fields=lambda name: {})


if __name__ == "__main__":
    sys.exit(main())
