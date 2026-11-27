#!/usr/bin/env python3
"""F16 ticket 24 (brief 24b1): the backend of the route keys of tools/f16_keys/24.py (`route-pair`, `route-pair@overflow`, ...).

  python3 -I tools/f16_route_check.py BINARY OUTDIR RIG [--control route-off]

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_route_check.sh while it holds the GPU lock, so this file takes
no lock.  Every call runs at most TWO renderer processes on the route fixtures of brief 24 (`route-glass`, `route-twin-blend`,
`route-mixed`, 1280x720, 4 frames, capture of frame 3) and judges byte-identical image pairs (0 ULP), the report counts, the `LIGHTING`
lines, the probe lines and the materials JSON of the report.

  RIG      meshlet | overflow | overflow-drawn | overflow-background | apple9 | mirror | async | transients | mixed | rt | support
  control  route-off (rig meshlet only): `--debug-transmission-route off`, the glass stays F15 glass in the visibility buffer, so the
           gate's equality must FAIL (exit 1, what the runner requires of a control)

Exit status: 0 gate met, 1 gate failed, 2 usage (unknown rig or control, the control with another rig), 3 invalid run (timeout, signal, a
return code or EXIT line that disagrees, fallback pipelines, no report or image, forced Apple9 not effective, forced overflow not forced,
a probe line missing).  For the verdicts 0, 1 and 3 the backend writes OUTDIR/summary.json (the runner refuses exit 0 without it).
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
from typing import NamedTuple

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 120  # per renderer process; at most two processes per call: 2 x 120 = 240 s
BUDGET_SECONDS = 270  # the budget per backend call of the lane (tools/f16_decal_check.py:58, reused by tools/f16_blend_ray.py:58)
USAGE = "usage: f16_route_check.py BINARY OUTDIR RIG [--control route-off]"

FRAMES = 4
CAPTURE_FRAME = 3
GLASS, TWIN, MIXED, BACKDROP = "route-glass", "route-twin-blend", "route-mixed", "pyr-checker"
OVERFLOW_TOKENS = ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]
APPLE9_TOKENS = ["--force-family", "apple9"]
# `@rt` of brief 24: the values of --rt, --shadows, --lighting replaced in place, `--debug-lighting 1` appended.
RT_TOKENS = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--debug-lighting", "1"]
ROUTE_OFF_TOKENS = ["--debug-transmission-route", "off"]

# The base command of brief 24 ("Frozen for brief 24b1"); scenario and --transmission are filled per run.
BASE_HEAD = ["--scene", "procedural", "--bench", "2", "--material-scenario"]
BASE_TAIL = ["--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy",
             "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "custom", "--post", "--upscaler", "native",
             "--resolution", "1280x720", "--frames", str(FRAMES), "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui",
             "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--offscreen", "--debug-material-module", "exact-all", "--transmission"]

# Engine forms the judges rely on (cited as file:line of the merged tree).
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")  # the app prints `EXIT <code>` last (CLAUDE.md, F6 notes)
LIGHTING_LINE = re.compile(r"^LIGHTING check frame (\d+) \| (PASS|FAIL)\s*$")  # src/app/engine.cpp:2333
# ASYNC-COMPUTE: src/platform/metal/async_compute_probe.cpp:170; GRAPH-TRANSIENTS: src/platform/metal/graph_debug_passes.cpp:192;
# both printed once at the end of a flagged run (src/app/engine.cpp:724-725).
RASTER_APPROXIMATION = "one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale;"  # src/renderer/material_support.cpp:195
AUTO_APPROXIMATION = "rt_refraction_one_fresnel_chosen_sample;"  # src/renderer/material_support.cpp:153
SUPPORT_MATERIALS = ("route-glass-pane", "route-glass-slab", "route-glass-sphere")

# The PFM image (src/renderer/offline_reference.cpp:116-124, reader tools/f16_reference.py:71-89): `PF\n<w> <h>\n-1.0\n`, little-endian
# float32 RGB, rows bottom first.  route-mixed regions (brief 24b1 RB5): image rows (top row 0) [240, 720) are the file rows 0 ... 479,
# the blended pane's image rows [79, 236) are the file rows 484 ... 640.
WIDTH, HEIGHT = 1280, 720
ROW_BYTES = WIDTH * 12
MIXED_COMPARED_ROWS = (240, 720)
MIXED_PANE_ROWS = (79, 236)

PRECONDITION = ("precondition: the backdrop differs between its meshlet and forced-overflow captures; "
                "route-glass@overflow-drawn is not evaluated")


class InvalidRun(Exception):
    """An invalid run (verdict 3): the gate says nothing."""


class Run(NamedTuple):
    name: str
    scenario: str
    transmission: str
    tokens: tuple = ()
    counts: tuple | None = None  # (raster_transport_instances, raster_transport_materials)
    strict: bool = False  # counts that differ make the run invalid instead of the gate failed (the control's first run)
    overflow: bool = False
    apple9: bool = False
    probe: str | None = None  # the log line prefix the flag of this run must print exactly once
    rt: bool = False
    effective: str | None = None  # transmission_effective
    support: str | None = None  # raster | auto


class Rig(NamedTuple):
    runs: tuple
    mode: str  # pair | precondition | mixed | rt | support


def plan(rig, control):
    """The runs of a rig in order (typed from brief 24b1 item 4)."""
    glass3, twin0 = (3, 3), (0, 0)
    if rig == "meshlet":
        if control:
            return Rig((Run("glass-route-off", GLASS, "raster", tuple(ROUTE_OFF_TOKENS), (0, 0), strict=True),
                        Run("twin", TWIN, "raster", (), (0, 0))), "pair")
        return Rig((Run("glass", GLASS, "raster", (), glass3), Run("twin", TWIN, "raster", (), twin0)), "pair")
    if rig == "overflow":
        return Rig((Run("glass-overflow", GLASS, "raster", tuple(OVERFLOW_TOKENS), glass3, overflow=True),
                    Run("twin-overflow", TWIN, "raster", tuple(OVERFLOW_TOKENS), twin0, overflow=True)), "pair")
    if rig == "overflow-drawn":
        return Rig((Run("glass-overflow", GLASS, "raster", tuple(OVERFLOW_TOKENS), glass3, overflow=True),
                    Run("glass", GLASS, "raster", (), glass3)), "pair")
    if rig == "overflow-background":
        return Rig((Run("backdrop-overflow", BACKDROP, "raster", tuple(OVERFLOW_TOKENS), (0, 0), overflow=True),
                    Run("backdrop", BACKDROP, "raster", (), (0, 0))), "precondition")
    if rig == "apple9":
        return Rig((Run("glass-apple9", GLASS, "raster", tuple(APPLE9_TOKENS), glass3, apple9=True),
                    Run("twin-apple9", TWIN, "raster", tuple(APPLE9_TOKENS), twin0, apple9=True)), "pair")
    if rig == "mirror":
        return Rig((Run("glass-mirror", GLASS + "/mirror=1", "raster", (), glass3),
                    Run("twin-mirror", TWIN + "/mirror=1", "raster", (), twin0)), "pair")
    if rig == "async":
        return Rig((Run("glass", GLASS, "raster", (), glass3),
                    Run("glass-async", GLASS, "raster", ("--debug-async-compute",), glass3, probe="ASYNC-COMPUTE ")), "pair")
    if rig == "transients":
        return Rig((Run("glass", GLASS, "raster", (), glass3),
                    Run("glass-transients", GLASS, "raster", ("--debug-graph-transients",), glass3, probe="GRAPH-TRANSIENTS ")), "pair")
    if rig == "mixed":
        return Rig((Run("mixed", MIXED, "auto", (), (1, 1), effective="probes"),
                    Run("glass-auto", GLASS, "auto", (), (0, 0), effective="probes")), "mixed")
    if rig == "rt":
        return Rig((Run("glass-rt", GLASS, "raster", tuple(RT_TOKENS), glass3, rt=True, effective="raster"),), "rt")
    if rig == "support":
        return Rig((Run("glass-raster", GLASS, "raster", (), support="raster"), Run("glass-auto", GLASS, "auto", (), support="auto")), "support")
    raise KeyError(rig)


RIGS = ("meshlet", "overflow", "overflow-drawn", "overflow-background", "apple9", "mirror", "async", "transients", "mixed", "rt", "support")
CONTROLS = ("route-off",)


def build_command(binary, outdir, run):
    folder = pathlib.Path(outdir) / run.name
    command = [str(binary), *BASE_HEAD, run.scenario, *BASE_TAIL, run.transmission,
               "--capture-linear", str(folder / "engine.pfm"), "--capture-linear-frame", str(CAPTURE_FRAME),
               "--capture-linear-signal", "hdr", "--report", str(folder / "report.json")]
    return f16_check.replace_options(command, list(run.tokens)) if run.tokens else command


def read_report_file(folder):
    try:
        return f16_check.read_report(folder)
    except (OSError, ValueError):
        return None


def read_bytes(path):
    try:
        return pathlib.Path(path).read_bytes()
    except OSError:
        return None


def execute(run, binary, outdir):
    """One renderer process: its argv, return code (None = timeout), log, report and image."""
    folder = pathlib.Path(outdir) / run.name
    folder.mkdir(parents=True, exist_ok=True)
    argv = build_command(binary, outdir, run)
    returncode = None
    with (folder / "engine.log").open("wb") as output:
        try:
            returncode = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS, check=False).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    return {"run": run, "argv": argv, "returncode": returncode, "text": (folder / "engine.log").read_text(errors="replace"),
            "report": read_report_file(folder), "pfm": read_bytes(folder / "engine.pfm")}


def counts_of(report):
    transparency = (report or {}).get("transparency") or {}
    return transparency.get("raster_transport_instances"), transparency.get("raster_transport_materials")


def effective_of(report):
    return ((report or {}).get("transparency") or {}).get("transmission_effective")


def lighting_failures(text):
    """(number of LIGHTING check lines, frames whose line says FAIL)."""
    lines = [m for m in (LIGHTING_LINE.match(line) for line in text.splitlines()) if m]
    return len(lines), [int(m.group(1)) for m in lines if m.group(2) == "FAIL"]


def invalid_reason(run, result):
    """Why a run is not a valid capture (None = valid)."""
    returncode, text, report = result["returncode"], result["text"], result["report"]
    if returncode is None:
        return f"the renderer timed out after {TIMEOUT_SECONDS} s"
    if returncode < 0:
        return f"killed by signal {-returncode} (return code {returncode})"
    allowed = (1,) if run.overflow else ((0, 1) if run.rt else (0,))
    if returncode not in allowed:
        return f"return code {returncode}" + (" (overflow not forced)" if run.overflow and returncode == 0 else "")
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in text.splitlines()) if m]
    if not exit_lines or int(exit_lines[-1]) != returncode:
        return f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}"
    draws = f16_check.fallback_draws(text)
    if draws is None or draws > 0:
        return f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines"
    if report is None:
        return "no readable report.json"
    if result["pfm"] is None:
        return "no engine.pfm"
    if run.apple9:
        effective = str((report.get("hardware") or {}).get("effective_capabilities", "")).lower()
        if "apple9" not in effective:
            return "hardware.effective_capabilities is not apple9"
    if run.overflow:
        problems = f16_check.overflow_problems(returncode, text, report, FRAMES)
        if problems:
            return "forced overflow: " + "; ".join(problems)
    if run.rt:
        _, failed = lighting_failures(text)
        if returncode == 1 and not failed:
            return "exit 1 without a LIGHTING check frame N | FAIL line"
        if returncode == 0 and failed:
            return "a LIGHTING check FAIL line with exit 0"
    if run.probe:
        lines = [line for line in text.splitlines() if line.startswith(run.probe)]
        if len(lines) != 1:
            return f"{len(lines)} lines starting {run.probe!r}, expected exactly one (the flag did not take effect or ran twice)"
        if not lines[0].rstrip().endswith("PASS"):
            return f"the probe line does not end PASS: {lines[0].strip()[:120]}"
    return None


def first_difference(a, b, start=0, stop=None):
    """The offset of the first differing byte of a[start:stop] and b[start:stop] (None when equal)."""
    a, b = a[start:stop], b[start:stop]
    if a == b:
        return None
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return start + n
    low, high = 0, n  # a[:low] == b[:low], a[:high] != b[:high]
    while high - low > 1:
        middle = (low + high) // 2
        if a[:middle] == b[:middle]:
            low = middle
        else:
            high = middle
    return start + low


def pfm_header_length(data):
    """The byte length of the header of a 1280 x 720 PFM; InvalidRun for any other image."""
    parts = data.split(b"\n", 3)
    if len(parts) < 4 or parts[0] != b"PF" or parts[2] != b"-1.0":
        raise InvalidRun("route-mixed: the image is not a little-endian PFM")
    size = parts[1].split()
    if size != [str(WIDTH).encode(), str(HEIGHT).encode()]:
        raise InvalidRun(f"route-mixed: the image is {b' x '.join(size).decode(errors='replace')}, expected {WIDTH} x {HEIGHT}")
    length = len(parts[0]) + len(parts[1]) + len(parts[2]) + 3
    if len(data) != length + HEIGHT * ROW_BYTES:
        raise InvalidRun("route-mixed: the image size does not match its header")
    return length


def file_rows(top_rows):
    """The file row range (bottom row first) of the image rows [first, last) counted from the top."""
    return HEIGHT - top_rows[1], HEIGHT - top_rows[0]


def judge_support(result):
    """Reasons why the materials JSON of one run is not the contract of ticket 24 (empty = met)."""
    run, report = result["run"], result["report"]
    materials = (report.get("materials") or {}).get("materials") if isinstance(report.get("materials"), dict) else None
    if not isinstance(materials, list):
        return [f"{run.name}: the report has no materials object"]
    transport, prefix = ("raster", RASTER_APPROXIMATION) if run.support == "raster" else ("probes", AUTO_APPROXIMATION)
    reasons = []
    by_name = {entry.get("name"): entry for entry in materials if isinstance(entry, dict)}
    for name in SUPPORT_MATERIALS:
        entry = by_name.get(name)
        if entry is None:
            reasons.append(f"{run.name}: material {name} is missing")
            continue
        found = [f for f in entry.get("features") or [] if f.get("feature") == "transmission"]
        if len(found) != 1:
            reasons.append(f"{run.name}: {name} has {len(found)} transmission feature entries, expected one")
            continue
        if found[0].get("transport") != transport:
            reasons.append(f"{run.name}: {name} transport is {found[0].get('transport')!r}, expected {transport!r}")
        if not str(found[0].get("approximation", "")).startswith(prefix):
            reasons.append(f"{run.name}: {name} approximation does not start with {prefix}")
    for entry in by_name.values():
        for feature in entry.get("features") or []:
            if feature.get("feature") != "transmission" and "transport" in feature:
                reasons.append(f"{run.name}: {entry.get('name')} feature {feature.get('feature')} has a transport key")
    return reasons


def judge(rig, control, spec, results):
    """(verdict, reason, comparisons): the whole decision on the valid runs of one rig."""
    reasons, comparisons = [], []
    for result in results:
        run = result["run"]
        if run.counts is not None and counts_of(result["report"]) != run.counts:
            reasons.append(f"{run.name}: (raster_transport_instances, raster_transport_materials) is {counts_of(result['report'])}, "
                           f"expected {run.counts}")
        if run.effective is not None and effective_of(result["report"]) != run.effective:
            reasons.append(f"{run.name}: transmission_effective is {effective_of(result['report'])!r}, expected {run.effective!r}")
    first, second = (results + [None, None])[:2]
    if spec.mode in ("pair", "precondition"):
        offset = first_difference(first["pfm"], second["pfm"])
        names = (first["run"].name, second["run"].name)
        comparisons.append({"a": names[0], "b": names[1], "region": "all rows", "equal": offset is None})
        if offset is not None:
            where = f"{names[0]} and {names[1]} differ: first differing byte at offset {offset}"
            reasons.append(f"{PRECONDITION} ({where})" if spec.mode == "precondition" else where)
    elif spec.mode == "mixed":
        header = pfm_header_length(first["pfm"])
        pfm_header_length(second["pfm"])
        names = (first["run"].name, second["run"].name)
        low, high = file_rows(MIXED_COMPARED_ROWS)
        offset = first_difference(first["pfm"], second["pfm"], header + low * ROW_BYTES, header + high * ROW_BYTES)
        comparisons.append({"a": names[0], "b": names[1], "region": f"image rows [{MIXED_COMPARED_ROWS[0]}, {MIXED_COMPARED_ROWS[1]})",
                            "equal": offset is None})
        if offset is not None:
            reasons.append(f"{names[0]} and {names[1]} differ in the image rows [{MIXED_COMPARED_ROWS[0]}, {MIXED_COMPARED_ROWS[1]}): "
                           f"first differing byte at offset {offset}")
        low, high = file_rows(MIXED_PANE_ROWS)
        pane = first_difference(first["pfm"], second["pfm"], header + low * ROW_BYTES, header + high * ROW_BYTES)
        comparisons.append({"a": names[0], "b": names[1], "region": f"image rows [{MIXED_PANE_ROWS[0]}, {MIXED_PANE_ROWS[1]})",
                            "equal": pane is None})
        if pane is None:
            reasons.append("the blended pane of route-mixed is not in the image")
    elif spec.mode == "rt":
        count, failed = lighting_failures(first["text"])
        if failed:
            reasons.append(f"LIGHTING check failed on frames {failed}")
        elif count == 0:
            reasons.append("no LIGHTING check line in the log")
    elif spec.mode == "support":
        for result in results:
            reasons += judge_support(result)
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons), comparisons


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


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
        return f"unknown control {control!r} (route-off)"
    if control is not None and rig != "meshlet":
        return "the control route-off is defined for the rig meshlet only"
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
        print(f"route rig {rig}: backend crashed: {reason}", file=sys.stderr)
        try:
            pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
            write_summary(outdir, {"rig": rig, "control": control, "exit": EXIT_INVALID, "reason": reason, "runs": [], "comparisons": []})
        except Exception as write_error:  # the exit status still says invalid; the runner then refuses the missing summary too
            print(f"route: cannot write summary.json: {type(write_error).__name__}: {write_error}", file=sys.stderr)
        return EXIT_INVALID


def run(binary, outdir, rig, control):
    """At most two renderer processes and the verdict; any other exception is turned into an invalid run by main."""
    outdir.mkdir(parents=True, exist_ok=True)
    spec = plan(rig, control)
    summary = {"rig": rig, "control": control, "exit": None, "reason": "", "runs": [], "comparisons": []}
    results = []
    try:
        for item in spec.runs:
            result = execute(item, binary, outdir)
            instances, materials = counts_of(result["report"])
            summary["runs"].append({"name": item.name, "argv": result["argv"], "returncode": result["returncode"], "instances": instances,
                                    "materials": materials, "transmission_effective": effective_of(result["report"])})
            problem = invalid_reason(item, result)
            if problem:
                raise InvalidRun(f"run {item.name}: {problem}")
            if item.strict and (instances, materials) != item.counts:
                raise InvalidRun(f"run {item.name}: counts {(instances, materials)}, the control requires {item.counts}")
            results.append(result)
        verdict, reason, summary["comparisons"] = judge(rig, control, spec, results)
    except InvalidRun as error:
        verdict, reason = EXIT_INVALID, str(error)
    summary["exit"], summary["reason"] = verdict, reason
    write_summary(outdir, summary)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"route rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
