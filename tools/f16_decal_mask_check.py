#!/usr/bin/env python3
"""F16 ticket 37 / brief 37b: the backend of the decal tile mask keys of tools/f16_keys/37b.py.

  python3 -I tools/f16_decal_mask_check.py BINARY OUTDIR RIG [--control mask]

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_decal_mask_check.sh while it holds the GPU lock, so this
file takes no lock.  It runs exactly ONE renderer process of the `DecalValidation` rig (`--debug-decals 1`) and judges the
`DECALS check frame` lines of its log and the `decals` object, `gpu_allocations` and `passes[]` of its report.

  RIG      mask-64 | mask-64-1080 | near | behind | appear | appear-nosync | apple9 | async | transients | temporal | resize | scale
  control  mask (rig mask-64 only): the kernel clears a bit of every 7th non-zero tile, so every check must print FAIL with
           outside-band > 0 (the gate is "failed" = exit 1, which is what the runner requires of a control)

Exit status: 0 gate met, 1 gate failed, 2 usage (unknown rig or control, control with another rig), 3 invalid run (timeout, signal, a
return code or EXIT line that disagrees, fallback draws, no report, forced Apple9 not effective, a FAIL line that disagrees with the
return code, any crash of this backend).  For the verdicts 0, 1 and 3 the backend writes OUTDIR/summary.json (the runner refuses exit
0 without it).
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 240  # below the runner's 300 s: a hung renderer is never orphaned by the runner's timeout
USAGE = "usage: f16_decal_mask_check.py BINARY OUTDIR RIG [--control mask]"

BASE = ["--scene", "procedural", "--bench", "2", "--material-scenario", "decal-mask-64", "--render-path", "visibility",
        "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
        "--ao", "off", "--lighting-denoise", "off", "--resolution", "1280x720", "--warmup", "32", "--frames", "32",
        "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--debug-decals", "1"]

RIGS = {
    "mask-64": [],
    "mask-64-1080": ["--resolution", "1920x1080"],
    "near": ["--material-scenario", "decal-mask-near"],
    "behind": ["--material-scenario", "decal-mask-behind"],
    "appear": ["--material-scenario", "decal-mask-appear", "--warmup", "64", "--frames", "64"],
    "appear-nosync": ["--material-scenario", "decal-mask-appear", "--warmup", "64", "--frames", "536", "--no-pipeline-archive"],
    "apple9": ["--force-family", "apple9"],
    "async": ["--debug-async-compute"],
    "transients": ["--debug-graph-transients"],
    "temporal": ["--post", "--upscaler", "temporal"],
    "resize": ["--resize-every", "20"],
    "scale": ["--post", "--upscaler", "native", "--render-scale", "0.75"],
}
CONTROLS = {"mask": ["--debug-decals-corrupt", "mask"]}

APPEAR_RIGS = ("appear", "appear-nosync")
APPEAR_FRAME = 60             # the decal of `decal-mask-appear` is created by the 61st update (frame 60)
NEAR_TILES = 3600             # 80 x 45 tiles at 1280x720
ONE_DECAL_RIGS = ("near", "behind", "appear", "appear-nosync")
ALLOCATION_RIGS = ("mask-64", "mask-64-1080", "near", "behind", "apple9", "scale", "appear", "appear-nosync")
PASS_NAME = "Decal tile mask"

DECALS_LINE = re.compile(r"^DECALS check frame (\d+) \| (?:absent|(PASS|FAIL) missing (\d+) outside-band (\d+) band (\d+) counter (\d+) nonzero (\d+))\s*$")
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")


def total_frames(rig):
    # appear-nosync: 600 frames in all (warmup 64 + 536): the decal site pipelines compile cold (ticket 38b1) and must be final before the last frame
    return 600 if rig == "appear-nosync" else 128 if rig in APPEAR_RIGS else 64


def build_command(binary, outdir, rig, control):
    command = [str(binary)] + f16_check.replace_options(BASE, RIGS[rig])
    if rig == "appear-nosync":
        command = [token for token in command if token != "--pipeline-sync"]
    if control:
        command += CONTROLS[control]
    return command + ["--report", str(pathlib.Path(outdir) / "report.json")]


def parse_decals(text):
    """Every DECALS check line in log order: dicts with `frame`, `verdict` (PASS | FAIL | absent) and, when checked, the counters."""
    found = []
    for line in text.splitlines():
        match = DECALS_LINE.match(line)
        if not match:
            continue
        entry = {"frame": int(match.group(1)), "verdict": match.group(2) or "absent"}
        if match.group(2):
            entry.update(missing=int(match.group(3)), outside_band=int(match.group(4)), band=int(match.group(5)),
                         counter=int(match.group(6)), nonzero=int(match.group(7)))
        found.append(entry)
    return found


def read_report_file(outdir):
    try:
        return f16_check.read_report(outdir)
    except (OSError, ValueError):
        return None


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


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
        "decals": (report or {}).get("decals") if isinstance((report or {}).get("decals"), dict) else None,
        "gpu_allocations": (report or {}).get("gpu_allocations"),
        "fallback_draws": draws,
        "decal_pass_in_report": PASS_NAME in pass_names(report or {}),
    }


def gate_reasons(rig, lines, report):
    reasons = []
    total = total_frames(rig)
    frames = [e["frame"] for e in lines]
    if frames != list(range(total)):
        missing = sorted(set(range(total)) - set(frames))
        duplicated = sorted({f for f in frames if frames.count(f) > 1})
        reasons.append(f"check frames are not 0 .. {total - 1} once each ({len(frames)} lines, missing {missing[:5]}, duplicated {duplicated[:5]})")
    absent = [e["frame"] for e in lines if e["verdict"] == "absent"]
    if rig == "appear":
        if absent != list(range(APPEAR_FRAME)):
            reasons.append(f"absent frames must be exactly 0 .. {APPEAR_FRAME - 1}, got {absent[:3]} .. {absent[-3:]} ({len(absent)})")
    elif rig == "appear-nosync":
        if absent != list(range(len(absent))) or len(absent) < APPEAR_FRAME:
            reasons.append(f"absent frames must be a prefix 0 .. k - 1 with k >= {APPEAR_FRAME}, got {len(absent)} lines")
        if not lines or lines[-1]["verdict"] != "PASS":
            reasons.append("the last frame is not a PASS line")
    elif absent:
        reasons.append(f"the pass was absent on frames {absent[:5]}")
    for entry in lines:
        if entry["verdict"] == "FAIL":
            reasons.append(f"frame {entry['frame']}: FAIL missing {entry['missing']} outside-band {entry['outside_band']}")
            break

    decals = report.get("decals")
    if not isinstance(decals, dict):
        reasons.append("the report has no decals object")
        decals = {}
    passes = sum(1 for e in lines if e["verdict"] == "PASS")
    expected = {"effective": True, "count_last": 1 if rig in ONE_DECAL_RIGS else 64, "dropped_last": 0, "rejected_last": 0,
                "check_failures": 0, "checks": passes}
    for name, value in expected.items():
        if decals.get(name) != value:
            reasons.append(f"decals.{name} is {decals.get(name)!r}, expected {value!r}")
    deferred = decals.get("deferred_frames_total")
    if rig == "appear-nosync":
        if not isinstance(deferred, int) or isinstance(deferred, bool) or deferred < 1:
            reasons.append(f"decals.deferred_frames_total is {deferred!r}, expected >= 1")
    elif deferred != 0:
        reasons.append(f"decals.deferred_frames_total is {deferred!r}, expected 0")
    tiles = decals.get("tiles_touched_last")
    if rig == "near":
        if tiles != NEAR_TILES:
            reasons.append(f"decals.tiles_touched_last is {tiles!r}, expected {NEAR_TILES}")
    elif rig == "behind":
        if tiles != 0:
            reasons.append(f"decals.tiles_touched_last is {tiles!r}, expected 0")
    elif not isinstance(tiles, int) or isinstance(tiles, bool) or tiles <= 0:
        reasons.append(f"decals.tiles_touched_last is {tiles!r}, expected > 0")
    if PASS_NAME not in pass_names(report):
        reasons.append(f"'{PASS_NAME}' is not among the report's passes")
    if rig in ALLOCATION_RIGS and report.get("gpu_allocations") != 0:
        reasons.append(f"gpu_allocations is {report.get('gpu_allocations')!r}, expected 0")
    return reasons


def judge(rig, control, returncode, text, report):
    """(verdict, reason, info): the whole decision on the log and the report of one run; info feeds summary.json."""
    lines = parse_decals(text)
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in text.splitlines()) if m]
    draws = f16_check.fallback_draws(text)

    def result(verdict, reason):
        return verdict, reason, metrics(lines, report, draws)

    if returncode is None:
        return result(EXIT_INVALID, f"the renderer timed out after {TIMEOUT_SECONDS} s")
    if returncode < 0 or returncode > 1:
        return result(EXIT_INVALID, f"return code {returncode}")
    if not exit_lines or int(exit_lines[-1]) != returncode:
        return result(EXIT_INVALID, f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}")
    if draws is None or (draws > 0 and rig != "appear-nosync"):
        return result(EXIT_INVALID, f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if report is None:
        return result(EXIT_INVALID, "no readable report.json")
    if rig == "apple9":
        effective = str(((report.get("hardware") or {}).get("effective_capabilities", ""))).lower()
        if "apple9" not in effective:
            return result(EXIT_INVALID, "hardware.effective_capabilities is not apple9")
    has_fail = any(e["verdict"] == "FAIL" for e in lines)
    if returncode == 1 and not has_fail:
        return result(EXIT_INVALID, "exit 1 without a DECALS ... | FAIL line")
    if returncode == 0 and has_fail:
        return result(EXIT_INVALID, "exit 0 with a DECALS ... | FAIL line")

    if control:
        discriminates = bool(lines) and all(e["verdict"] == "FAIL" and e["outside_band"] > 0 for e in lines)
        if discriminates:
            return result(EXIT_FAILED, "")
        return result(EXIT_MET, "the control did not fail every check with outside-band > 0")
    reasons = gate_reasons(rig, lines, report)
    return result(EXIT_FAILED if reasons else EXIT_MET, "; ".join(reasons))


def parse_arguments(argv):
    """(binary, outdir, rig, control) or an error text."""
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
    if control is not None and control not in CONTROLS:
        return f"unknown control {control!r} (mask)"
    if control is not None and rig != "mask-64":
        return "the control mask is defined for the rig mask-64 only"
    return binary, outdir, rig, control


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    try:
        return run(binary, pathlib.Path(outdir), rig, control)
    except Exception as error:  # a crash of the backend is an invalid run (3), never a failed gate (1)
        reason = f"{type(error).__name__}: {error}"
        print(f"decal-mask rig {rig}: backend crashed: {reason}", file=sys.stderr)
        try:
            pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
            write_summary(outdir, dict(metrics([], None, None), rig=rig, control=control, exit=EXIT_INVALID, returncode=None,
                                       command=None, reason=reason))
        except Exception as write_error:  # the exit status still says invalid; the runner then refuses the missing summary too
            print(f"decal-mask: cannot write summary.json: {type(write_error).__name__}: {write_error}", file=sys.stderr)
        return EXIT_INVALID


def run(binary, outdir, rig, control):
    """One renderer process and its verdict; any exception is turned into an invalid run by main."""
    outdir.mkdir(parents=True, exist_ok=True)
    command = build_command(binary, outdir, rig, control)
    log = outdir / "engine.log"
    returncode = None
    with log.open("wb") as output:
        try:
            returncode = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS, check=False).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    text = log.read_text(errors="replace")
    report = read_report_file(outdir)
    verdict, reason, info = judge(rig, control, returncode, text, report)
    write_summary(outdir, dict(info, rig=rig, control=control, exit=verdict, returncode=returncode, command=command, reason=reason))
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"decal-mask rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
