#!/usr/bin/env python3
"""Cost driver of F16 ticket 45: the eleven-row budget table of decision 13 (budgets frozen by the owner, H1-H3) over 01a's tools/f16_band.py.

The one method of directive R24: for every row the tool writes the window's `--scene-args` file and invokes `tools/f16_band.py run` once
(5 replicas, order reversed every replica, 20 s rest, one quiet-gate window, `--statistic p50`, `--pass` for the pass rows, `--forbid-pass`
for every A arm) with an A/A arm `aa`, the A arm `a` (the `/bg=1` twin: the feature's primitives are omitted, everything else kept) and the
B arm `b`; it then computes every statistic itself from the reports (f16_band's exit 0 / 1 only mean "valid, measured").

  f16_costs.py plan      [--only LIST] [--out DIR] [--binary B] [--base-binary B] [--known-cost N]   print every command, write nothing
  f16_costs.py run       --binary-sha256 SHA [--only LIST] [--out DIR] [--binary B] [--base-binary B] [--known-cost N]
                         [--smoke] [--control a-arm-clean|no-difference] [--rest S] [--timeout S]
                         [--script F] [--fat F] [--archive F] [--tests-binary B]            measure (GPU windows), resume, then summarize
  f16_costs.py summarize [--out DIR]                                                            re-evaluate every window of DIR

`--only` takes row numbers (1 .. 11; 5 and 6 include their cross-check), window names or `reported`.  Outputs under --out: meta.json (binary
and its sha256), <window>/{scene-args.txt, attempt-<k>/, attempt-<k>.log, attempts.json, costs.json}, row5.dot / row6.dot, results.json
(rows "1".."11": item, measures, verdict, window, sha256; reported values; window states) and summary.md (the table of the handoff).
A window whose rows are in PENDING_ROWS is printed as pending and never run.  Budgets live only in BUDGETS (decision 13, never widened).
Exit codes: 0 every row met, 1 a budget missed, 2 usage, 3 a control was not detected, 4 GPU busy, 5 internal failure, 6 invalid run,
7 void window (disturbed three times), 8 incomplete (pending, not measured, cross-check failed), 75 no quiet window.
"""
import argparse
import contextlib
import json
import os
import re
import shlex
import statistics
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import battery_pause  # noqa: E402
import f16_archive_metrics  # noqa: E402
import f16_band  # noqa: E402
import gpu_lock  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
MIB = 1048576
EXIT_OK, EXIT_MISSED, EXIT_USAGE, EXIT_CONTROL_UNDETECTED, EXIT_BUSY, EXIT_INTERNAL, EXIT_INVALID, EXIT_VOID = 0, 1, 2, 3, 4, 5, 6, 7
EXIT_INCOMPLETE, EXIT_NO_WINDOW = 8, 75
REST_S, RENDER_TIMEOUT_S, LAYOUT_TIMEOUT_S, VOID_LIMIT = 20.0, 120.0, 270.0, 3
BAND_TIMEOUT_S = 600.0  # f16_band --timeout: one renderer run of a window (f16_band.py:574, :636; its default 1200)
LAYOUT_MIN_CASES = 27   # 25 TEST_CASEs in tests/test_f16_layouts.cpp + 2 in tests/test_rt_payload_pins.cpp
DOCTEST_SUMMARY = r"^\[doctest\] test cases:\s*(\d+) \|\s*(\d+) passed \|\s*(\d+) failed"  # doctest.h ConsoleReporter (setw padding)
SMOKE_FRAMES, SMOKE_WARMUP, XCHECK_FRAMES, XCHECK_WARMUP, OVERFLOW_FRAMES, OVERFLOW_WARMUP = 8, 16, 8, 0, 64, 0
OVERFLOW_ARGS = ("--debug-meshlets", "1", "--debug-meshlets-corrupt", "count")  # tools/f16_check.py:61
FAST_STATE_MS, NOISE_DIVISOR, NOISE_RULE_CONFIRMED = 0.030, 3, False
PENDING_ROWS = {}  # pending P3 fired (orchestrator, 2026-12-02): 27b is merged, row 6 (opaque depth copy) runs in row 24
DEFAULT_BINARY, DEFAULT_BASE_BINARY = "build/release/phosphor", "build/f16-base/phosphor"
DEFAULT_TESTS_BINARY, DEFAULT_SCRIPT = "build/release/tests/phosphor_tests", "shaders/pipelines.mtl4-json"
LAYOUT_FILTER = "-sf=*test_f16_layouts.cpp,*test_rt_payload_pins.cpp"
F16_PASSES = ("Decal rows", "Decal tile mask", "Opaque depth copy", "Opaque colour pyramid", "Particle step", "Particle order",
              "Particle lighting", "Transparency", "Transparency composite", "Imageblock probe", "Opaque depth copy check",
              "Guide capture signal", "Decal mask snapshot", "Transparency lag copy",
              "Fog export snapshot")  # kPassNames, src/renderer/f16_names.h:37-44
MEASURED_PASSES = ("Transparency", "Transparency composite", "Opaque colour pyramid", "Opaque depth copy", "Particle step",
                   "Particle order", "Particle lighting", "Decal rows", "Decal tile mask")
PAIR = ("Transparency", "Transparency composite")
PARTICLE_PASSES = ("Particle step", "Particle order", "Particle lighting")
RESOLVE_PASSES = ("Material resolve", "Pre-resolve material lighting guides")
BUDGETS = {"1": {"band_ms": 0.10, "abs_ms": 16.67, "allocations": 0}, "2": {"frame_ms": 0.40, "memory_mib": 20},
           "3": {"pane_ms": 1.2}, "4": {"frame_ms": 2.8}, "5": {"pass_ms": 0.50, "memory_mib": 24},
           "6": {"pass_ms": 0.05, "memory_mib": 8, "bytes": 8294400}, "7": {"frame_ms": 1.6},
           "8": {"sim_ms": 0.8, "raster_ms": 1.5, "memory_mib": 12}, "9": {"resolve_ms": 0.6, "mask_ms": 0.05, "memory_mib": 1},
           "10": {"descriptors": 2876, "last_offset_below": 3800000000},
           "11": {"GPUMaterial": 80, "GPUDISurface": 96, "RtPayload": 128, "RtPayloadLite": 16}}
ITEMS = {"1": "Sponza D2 regression band",
         "2": "Transparency pass present, negligible coverage (one 64x64 px blended quad)",
         "3": "Lit blended coverage, per full-screen-equivalent pane at 1080p (RT sun, DDGI, fog)",
         "4": "Fixture \"four panes\" (4 lit blended panes, each 50 % of the screen)",
         "5": "Opaque colour pyramid at 1080p",
         "6": "Opaque depth copy at 1080p (R32F)",
         "7": "Raster glass fixture (one pane, 50 % of the screen, with pyramid)",
         "8": "Particles, 65 536 alive, mean 4x4 px, lit, ordered",
         "9": "Decals, 64 decals covering 25 % of the screen",
         "10": "Pipeline archive",
         "11": "Struct and payload growth"}
DECAL_COUNT = 64  # decision 13 row 9 (cost-decals: 64 constant decals, ticket 37)

COMMON = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt",
          "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--reflections", "off", "--ao", "off",
          "--lighting-denoise", "custom", "--fog", "on", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "256",
          "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync")
RT_OFF = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "csm",
          "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "custom", "--fog", "on", "--post",
          "--upscaler", "native", "--resolution", "1920x1080", "--frames", "256", "--warmup", "384", "--fixed-timestep", "--offscreen",
          "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync")
TEMPORAL = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off",
            "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--fog", "off", "--post",
            "--upscaler", "temporal", "--resolution", "1920x1080", "--frames", "256", "--warmup", "384", "--fixed-timestep", "--offscreen",
            "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync")
SCENES = {"common": COMMON, "rt-off": RT_OFF, "temporal": TEMPORAL}


class Usage(Exception):
    pass


def with_frames(tokens, frames, warmup):
    """A copy of `tokens` whose values after --frames and --warmup are replaced."""
    out = list(tokens)
    for flag, value in (("--frames", frames), ("--warmup", warmup)):
        out[out.index(flag) + 1] = str(value)
    return tuple(out)


def arm(name, rig, *extra):
    return {"name": name, "rig": rig, "extra": tuple(extra)}


R = ("--transmission", "raster")
OFF = ("--transparency", "off")
CAP = ("--particle-capacity", "1048576")


def _window(name, kind, rows, scene=None, arms=(), a_arms=(), passes=(), budget_ms=None, expect=None, **other):
    entry = {"name": name, "kind": kind, "rows": tuple(rows), "scene": scene, "arms": list(arms), "a_arms": tuple(a_arms),
             "passes": tuple(passes), "budget_ms": budget_ms, "expect": dict(expect or {}), "depth_bytes": None, "alive": False,
             "decals": None}
    entry.update(other)
    return entry


_PYRAMID = ("Opaque colour pyramid",)
_DEPTH = ("Opaque depth copy",)
_MASK = ("Decal tile mask",)
_WINDOW_LIST = (
    _window("row1", "d2", ("1",), None, [arm("base", None), arm("final", None), arm("cost", None)], ("base", "cost")),
    _window("row2-3", "budget", ("2", "3"), "common",
            [arm("aa", "cost-quad64/bg=1"), arm("a", "cost-quad64/bg=1"), arm("b", "cost-quad64"), arm("a3", "cost-pane-1/bg=1"),
             arm("b3", "cost-pane-1"), arm("t", "cost-quad64", *OFF)],
            ("aa", "a", "a3", "t"), (), BUDGETS["2"]["frame_ms"], {"b": PAIR, "b3": PAIR}),
    _window("row4", "budget", ("4",), "common",
            [arm("aa", "cost-four-panes/bg=1"), arm("a", "cost-four-panes/bg=1"), arm("b", "cost-four-panes"),
             arm("t", "cost-four-panes", *OFF)],
            ("aa", "a", "t"), (), BUDGETS["4"]["frame_ms"], {"b": PAIR}),
    _window("row5", "budget", ("5",), "common",
            [arm("aa", "cost-glass-pane/bg=1", *R), arm("a", "cost-glass-pane/bg=1", *R), arm("b", "cost-glass-pane", *R)],
            ("aa", "a"), _PYRAMID, BUDGETS["5"]["pass_ms"], {"b": PAIR + _PYRAMID}, depth_bytes=0),
    _window("row6", "budget", ("6",), "common",
            [arm("aa", "cost-glass-pane/bg=1", *R), arm("a", "cost-glass-pane/bg=1", *R), arm("b", "cost-glass-pane/volume=1", *R)],
            ("aa", "a"), _DEPTH, BUDGETS["6"]["pass_ms"], {"b": PAIR + _PYRAMID + _DEPTH}, depth_bytes=BUDGETS["6"]["bytes"]),
    _window("row7", "budget", ("7",), "common",
            [arm("aa", "cost-glass-pane/bg=1", *R), arm("a", "cost-glass-pane/bg=1", *R), arm("b", "cost-glass-pane", *R),
             arm("t", "cost-glass-pane", *OFF)],
            ("aa", "a", "t"), (), BUDGETS["7"]["frame_ms"], {"b": PAIR + _PYRAMID}, depth_bytes=0),
    _window("row8", "budget", ("8",), "common",
            [arm("aa", "cost-particles/bg=1"), arm("a", "cost-particles/bg=1"), arm("b", "cost-particles")],
            ("aa", "a"), PARTICLE_PASSES + PAIR, BUDGETS["8"]["sim_ms"], {"b": PARTICLE_PASSES + PAIR}, alive=True),
    _window("row9", "budget", ("9",), "common",
            [arm("aa", "cost-decals/bg=1"), arm("a", "cost-decals/bg=1"), arm("b", "cost-decals")],
            ("aa", "a"), RESOLVE_PASSES + _MASK, BUDGETS["9"]["resolve_ms"], {"b": _MASK}, decals=DECAL_COUNT),
    _window("rep3-linearity", "reported", (), "common",
            [arm("a", "cost-pane-1/bg=1"), arm("b", "cost-pane-1"), arm("la", "cost-pane-2/bg=1"), arm("l", "cost-pane-2")],
            ("a", "la"), (), None, {"b": PAIR, "l": PAIR}),
    _window("rep8-big", "reported", (), "common",
            [arm("a", "cost-particles/bg=1", *CAP), arm("b", "cost-particles/n=1048576", *CAP)],
            ("a",), (), None, {"b": PARTICLE_PASSES + PAIR}, alive=True),
    _window("rep9-variants", "reported", (), "common",
            [arm("a", "cost-decals/bg=1"), arm("x", "cost-decals/tex=1"), arm("y", "cost-decals/attached=1")],
            ("a",), (), None, {"x": _MASK, "y": ("Decal rows",) + _MASK}, decals=DECAL_COUNT),
    _window("rep-rt-off", "reported", (), "rt-off",
            [arm("a", "cost-quad64/bg=1"), arm("b", "cost-quad64"), arm("a3", "cost-pane-1/bg=1"), arm("b3", "cost-pane-1"),
             arm("a4", "cost-four-panes/bg=1"), arm("b4", "cost-four-panes")],
            ("a", "a3", "a4"), (), None, {"b": PAIR, "b3": PAIR, "b4": PAIR}),
    _window("rep-temporal", "reported", (), "temporal",
            [arm("a", "cost-quad64/env=0/bg=1"), arm("b", "cost-quad64/env=0")], ("a",), (), None, {"b": PAIR}),
    _window("xcheck-5", "xcheck", ("5",), "common", [arm("b", "cost-glass-pane", *R)], (), (), None, {},
            frames=XCHECK_FRAMES, warmup=XCHECK_WARMUP, texture="Opaque colour pyramid", field="pyramid_bytes", dot="row5.dot"),
    _window("xcheck-6", "xcheck", ("6",), "common", [arm("b", "cost-glass-pane/volume=1", *R)], (), (), None, {},
            frames=XCHECK_FRAMES, warmup=XCHECK_WARMUP, texture="Opaque depth copy", field="opaque_depth_bytes", dot="row6.dot"),
    _window("rep-overflow", "overflow", (), "common", [arm("b", "cost-four-panes", *OVERFLOW_ARGS)], (), (), None, {},
            frames=OVERFLOW_FRAMES, warmup=OVERFLOW_WARMUP),
    _window("row10", "archive", ("10",)),
    _window("row11", "layouts", ("11",)),
)
WINDOWS = {entry["name"]: entry for entry in _WINDOW_LIST}
ROW_WINDOWS = {"1": ("row1",), "2": ("row2-3",), "3": ("row2-3",), "4": ("row4",), "5": ("row5", "xcheck-5"), "6": ("row6", "xcheck-6"),
               "7": ("row7",), "8": ("row8",), "9": ("row9",), "10": ("row10",), "11": ("row11",)}
GPU_KINDS = ("d2", "budget", "reported", "xcheck", "overflow")
REPORTED_NAMES = ("rep3-linearity", "rep8-big", "rep9-variants", "rep-rt-off", "rep-temporal", "rep-overflow")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


# --- seams (replaced by the tests) -----------------------------------------------------------------------------------------------

def band_run(argv, log_path):
    """f16_band.main(argv) in process, output into `log_path` (then echoed); its exit code."""
    code = EXIT_INTERNAL
    with open(log_path, "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            code = f16_band.main(argv)
        except SystemExit as stop:
            code = stop.code if isinstance(stop.code, int) else (EXIT_OK if stop.code is None else EXIT_USAGE)
    print(Path(log_path).read_text(errors="replace"), end="")
    return code


def run_process(command, log_path, timeout):
    import subprocess
    with open(log_path, "w") as log:
        try:
            return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return None


def gpu_hold():
    return gpu_lock.hold(blocking=False)


def battery_rest(first):
    return battery_pause.main(["--low", "40", "--high", "60", "--keep-rest"] + ([] if first else ["--rest", "120"]))  # the rest is a cool-down too


def battery_state():
    return battery_pause.read()


class Pacer:
    """battery_rest(first) before every GPU window or single renderer run of one `run`."""

    def __init__(self):
        self.first = True

    def rest(self):
        battery_rest(self.first)
        self.first = False


# --- windows, commands -----------------------------------------------------------------------------------------------------------

def pending_ticket(name):
    for row in WINDOWS[name]["rows"]:
        if row in PENDING_ROWS:
            return PENDING_ROWS[row]
    return None


def select_windows(only, default):
    if not only:
        return list(default)
    chosen = set()
    for item in (part.strip() for part in only.split(",")):
        if item in ("2", "3"):
            chosen.add("row2-3")
        elif item in ("1", "4", "7", "8", "9", "10", "11"):
            chosen.add(f"row{item}")
        elif item in ("5", "6"):
            chosen.update((f"row{item}", f"xcheck-{item}"))
        elif item == "reported":
            chosen.update(REPORTED_NAMES)
        elif item in WINDOWS:
            chosen.add(item)
        else:
            raise Usage(f"unknown --only item {item!r}")
    return [name for name in WINDOWS if name in chosen]


def run_default():
    return [name for name in WINDOWS if name not in ("row1", "row10", "row11")]


def arm_text(a, binary):
    return ",".join([f"{a['name']}={binary}", "--material-scenario", a["rig"], *a["extra"]])


def band_argv(window, attempt, binary, base_binary, rest, scene_file=None, known_cost=None, sponza=None, forbids=True, arms=None):
    """The f16_band argv of a window (after `python3 -I tools/f16_band.py`)."""
    if window["kind"] == "d2":
        cost = "<N>" if known_cost is None else str(known_cost)
        argv = ["run", "--out", str(attempt), "--timeout", f"{BAND_TIMEOUT_S:g}", "--rest", f"{rest:g}", "--arm", f"base={base_binary}",
                "--arm", f"final={binary}", "--arm", f"cost={base_binary},--debug-gpu-cost,{cost}", "--control", "cost"]
        if sponza:
            argv += ["--sponza", str(sponza)]
        return argv
    argv = ["run", "--out", str(attempt), "--scene-args", str(scene_file), "--statistic", "p50", "--timeout", f"{BAND_TIMEOUT_S:g}",
            "--rest", f"{rest:g}"]
    for a in (arms if arms is not None else window["arms"]):
        argv += ["--arm", arm_text(a, binary)]
    for name in window["passes"]:
        argv += ["--pass", name]
    if forbids:
        for a in window["arms"]:
            if a["name"] in window["a_arms"]:
                for name in MEASURED_PASSES:
                    argv += ["--forbid-pass", f"{a['name']}={name}"]
    if window["budget_ms"] is not None:
        argv += ["--budget-ms", f"{window['budget_ms']:g}"]
    return argv


def single_command(window, binary, report, dot=None):
    a = window["arms"][0]
    command = [binary, *with_frames(SCENES[window["scene"]], window["frames"], window["warmup"]), "--material-scenario", a["rig"],
               *a["extra"], "--report", str(report)]
    if dot is not None:
        command += ["--dump-graph", str(dot)]
    return command


def control_window(window, control):
    """The window with its A arms `a` / `aa` replaced by the first B-type arm's rig and extras."""
    first_b = next(a for a in window["arms"] if a["name"] not in window["a_arms"])
    copy = dict(window)
    copy["arms"] = [arm(a["name"], first_b["rig"], *first_b["extra"]) if a["name"] in ("a", "aa") else a for a in window["arms"]]
    return copy


def attempt_index(folder):
    path = Path(folder) / "attempts.json"
    return json.loads(path.read_text()) if path.is_file() else []


def write_scene_args(path, window, frames=None, warmup=None):
    tokens = SCENES[window["scene"]]
    if frames is not None:
        tokens = with_frames(tokens, frames, warmup)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(tokens) + "\n")


# --- evaluation ------------------------------------------------------------------------------------------------------------------

def obj(report, key):
    value = report.get(key)
    return value if isinstance(value, dict) else None


def listed_passes(report):
    return set(f16_band.pass_table(report))


def read_reports(window, attempt_dir):
    """({arm: {replica: report}}, problems, meta, found)."""
    found, meta = f16_band.discover(attempt_dir)
    problems, reports = [], {}
    for a in window["arms"]:
        reports[a["name"]] = {}
        for replica, path in sorted(found.get(a["name"], {}).items()):
            try:
                reports[a["name"]][replica] = f16_band.read_json(path)
            except f16_band.Invalid as problem:
                problems.append(f"arm {a['name']} r{replica}: {problem}")
    return reports, problems, meta


def check_window(window, reports, replicas):
    """A-arm validity, feature difference and the per-rig assertions; problem strings."""
    problems = []
    names = [a["name"] for a in window["arms"]]
    a_arms = set(window["a_arms"])
    for x in names:
        for r in replicas:
            report = reports[x][r]
            table = listed_passes(report)
            if x in a_arms:
                for name in MEASURED_PASSES:
                    if name in table:
                        problems.append(f"arm {x} r{r}: lists F16 pass '{name}'")
                for key, field, zero in (("decals", "count_last", 0), ("particles", "alive_last", 0)):
                    section = obj(report, key)
                    if section is None:
                        problems.append(f"arm {x} r{r}: no {key} object in the report")
                    elif section.get(field) != zero:
                        problems.append(f"arm {x} r{r}: {key}.{field} is {section.get(field)}, expected {zero}")
                section = obj(report, "transparency")
                if section is None:
                    problems.append(f"arm {x} r{r}: no transparency object in the report")
                elif section.get("pass_present") is not False:
                    problems.append(f"arm {x} r{r}: transparency.pass_present is {section.get('pass_present')}, expected false")
                continue
            for name in window["expect"].get(x, ()):
                if name not in table:
                    problems.append(f"arm {x} r{r}: missing F16 pass '{name}'")
            if window["alive"]:
                alive = (obj(report, "particles") or {}).get("alive_last")
                if not isinstance(alive, (int, float)) or alive <= 0:
                    problems.append(f"arm {x} r{r}: particles.alive_last is {alive}, expected > 0")
            if window["decals"] is not None:
                count = (obj(report, "decals") or {}).get("count_last")
                if count != window["decals"]:
                    problems.append(f"arm {x} r{r}: decals.count_last is {count}, expected {window['decals']}")
            if window["depth_bytes"] is not None and x == "b":
                value = (obj(report, "transparency") or {}).get("opaque_depth_bytes")
                if value != window["depth_bytes"]:
                    problems.append(f"arm b r{r}: transparency.opaque_depth_bytes is {value}, expected {window['depth_bytes']}")
        if x not in a_arms and "a" in reports and replicas:
            first = replicas[0]
            lists = set(MEASURED_PASSES) & listed_passes(reports[x][first])
            base = set(MEASURED_PASSES) & listed_passes(reports["a"][first])
            if not (lists - base):
                problems.append(f"no feature difference: arm {x} lists no F16 pass that arm a lacks")
    reported = set(problems)
    for x in names:
        for r in replicas:
            table = listed_passes(reports[x][r])
            for name in window["passes"]:
                if name in table:
                    continue
                if x in a_arms and name in MEASURED_PASSES:
                    continue
                text = f"arm {x} r{r}: missing pass '{name}'"
                if f"arm {x} r{r}: missing F16 pass '{name}'" not in reported:
                    problems.append(text)
    return list(dict.fromkeys(problems))


def quiet_record(attempt_dir):
    path = Path(attempt_dir) / "quiet.json"
    if not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text())
    except ValueError:
        return None, None
    record = {key: data.get(key) for key in ("load_max", "waited_s", "busy_seen", "disturbed")}
    text = (f"disturbed (load max {record['load_max']}, busy {record['busy_seen']})" if record["disturbed"]
            else f"not disturbed (load max {record['load_max']}, waited {record['waited_s']} s)")
    return record, text


def verdict_of(value, budget):
    return "met" if value <= budget else "missed"


def noise_of(statistic, aa_ms, budget):
    limit = budget / NOISE_DIVISOR
    return {"statistic": statistic, "aa_ms": aa_ms, "limit_ms": limit, "within": abs(aa_ms) < limit,
            "rule": "proposed, not confirmed by the owner: voids nothing"}


def evaluate_d2(window, attempt_dir):
    reports, problems, meta = read_reports(window, attempt_dir)
    replicas = list(range(1, 6))
    for x in reports:
        if sorted(reports[x]) != replicas:
            problems.append("incomplete schedule")
            break
    result = {"window": window["name"], "kind": "d2", "measures": [], "reported": {}}
    if problems:
        return result, list(dict.fromkeys(problems))
    p95 = {x: [float(reports[x][r]["gpu_ms"]["p95"]) for r in replicas] for x in reports}
    band = statistics.median(f - b for f, b in zip(p95["final"], p95["base"]))
    cost = statistics.median(c - b for c, b in zip(p95["cost"], p95["base"]))
    allocations = max(int(reports[x][r].get("gpu_allocations") or 0) for x in reports for r in replicas)
    budgets = BUDGETS["1"]
    result["measures"] = [
        {"row": "1", "name": "1.band", "value": band, "unit": "ms", "budget": budgets["band_ms"], "verdict": verdict_of(band, budgets["band_ms"])},
        {"row": "1", "name": "1.abs", "value": statistics.median(p95["final"]), "unit": "ms", "budget": budgets["abs_ms"],
         "verdict": verdict_of(statistics.median(p95["final"]), budgets["abs_ms"])},
        {"row": "1", "name": "1.allocations", "value": allocations, "unit": "count", "budget": budgets["allocations"],
         "verdict": verdict_of(allocations, budgets["allocations"])}]
    result["reported"] = {"known_cost_shift": cost}
    if cost <= budgets["band_ms"]:
        problems.append("known-cost inside the band (the window does not discriminate)")
    for r in replicas:
        for name in F16_PASSES:
            if name in listed_passes(reports["final"][r]):
                problems.append(f"D2 final r{r} lists F16 pass '{name}'")
    attach_meta(result, window, attempt_dir, meta)
    return result, list(dict.fromkeys(problems))


def attach_meta(result, window, attempt_dir, meta):
    result["quiet"], result["quiet_text"] = quiet_record(attempt_dir)
    arms = meta.get("arms", {}) if isinstance(meta, dict) else {}
    result["sha256"] = {name: arms.get(name, {}).get("sha256") for name in (a["name"] for a in window["arms"])}


def evaluate_window(name, attempt_dir):
    """(result, problems) of a window's attempt folder; pure on files."""
    window = WINDOWS[name]
    if window["kind"] == "d2":
        return evaluate_d2(window, attempt_dir)
    reports, problems, meta = read_reports(window, attempt_dir)
    replicas = list(range(1, 6))
    for x in reports:
        if sorted(reports[x]) != replicas:
            problems.append("incomplete schedule")
            break
    result = {"window": name, "kind": window["kind"], "measures": [], "reported": {}}
    attach_meta(result, window, attempt_dir, meta)
    if problems:
        return result, list(dict.fromkeys(problems))
    problems += check_window(window, reports, replicas)
    try:
        measure_window(window, reports, replicas, result, problems)
    except (KeyError, TypeError, ValueError) as error:
        problems.append(f"cannot compute the measures: {error!r}")
    return result, list(dict.fromkeys(problems))


def measure_window(window, reports, replicas, result, problems):
    a_arms = set(window["a_arms"])
    name = window["name"]

    def med(function):
        return statistics.median(function(r) for r in replicas)

    def frame(x, r):
        return float(reports[x][r]["gpu_ms"]["p50"])

    def passed(x, r, pass_name, field="p50"):
        entry = f16_band.pass_table(reports[x][r]).get(pass_name)
        return 0.0 if entry is None else float(entry[field])  # an absence is a problem recorded by check_window

    def psum(x, r, names):
        return sum(passed(x, r, n) for n in names)

    def memory(x, r):
        return sum(f16_band.memory_bytes(reports[x][r]).values())

    def category(x, r, key):
        return f16_band.memory_bytes(reports[x][r])[key]

    def measure(row, mname, value, unit, budget, noise=None, **extra):
        entry = {"row": row, "name": mname, "value": value, "unit": unit, "budget": budget, "verdict": verdict_of(value, budget)}
        if noise is not None:
            entry["noise"] = noise
            if NOISE_RULE_CONFIRMED and not noise["within"]:
                entry["verdict"] = "void (noise)"
        entry.update(extra)
        result["measures"].append(entry)
        return entry

    def memory_delta(b, a):
        """(median M_b - M_a, {category: median delta}); a category absent from a report is a problem."""
        keys = list(dict.fromkeys(list(f16_band.memory_bytes(reports[b][1])) + list(f16_band.memory_bytes(reports[a][1]))))
        usable = []
        for key in keys:
            ok = True
            for x in (b, a):
                for r in replicas:
                    if key not in f16_band.memory_bytes(reports[x][r]):
                        problems.append(f"arm {x} r{r}: no memory category '{key}'")
                        ok = False
            if ok:
                usable.append(key)
        return (med(lambda r: memory(b, r) - memory(a, r)),
                {key: med(lambda r, key=key: category(b, r, key) - category(a, r, key)) for key in usable})

    def states(x, pass_name):
        out = []
        for r in replicas:
            entry = f16_band.pass_table(reports[x][r]).get(pass_name, {})
            p50 = float(entry.get("p50", 0.0))
            out.append({"p50": p50, "min": float(entry.get("min", p50)), "state": "fast" if p50 < FAST_STATE_MS else "slow"})
        return out

    reported = result["reported"]
    has_aa = "aa" in reports
    aa_frame = med(lambda r: frame("aa", r) - frame("a", r)) if has_aa else None
    if has_aa:
        reported["aa"] = aa_frame
    if name == "row2-3":
        b2 = BUDGETS["2"]
        fa = med(lambda r: frame("b", r) - frame("a", r))
        measure("2", "2.frame", fa, "ms", b2["frame_ms"], noise_of("frame", aa_frame, b2["frame_ms"]))
        value, categories = memory_delta("b", "a")
        measure("2", "2.memory", value, "bytes", b2["memory_mib"] * MIB, categories=categories)
        pane = med(lambda r: (frame("b3", r) - frame("a3", r)) - (frame("b", r) - frame("a", r)))
        measure("3", "3.pane", pane, "ms", BUDGETS["3"]["pane_ms"], noise_of("frame", aa_frame, BUDGETS["3"]["pane_ms"]))
        reported["3.raw"] = med(lambda r: frame("b3", r) - frame("a3", r))
        reported["opaque_drawn"] = med(lambda r: frame("b", r) - frame("t", r))
    elif name == "row4":
        budget = BUDGETS["4"]["frame_ms"]
        measure("4", "4.frame", med(lambda r: frame("b", r) - frame("a", r)), "ms", budget, noise_of("frame", aa_frame, budget))
        reported["opaque_drawn"] = med(lambda r: frame("b", r) - frame("t", r))
    elif name == "row5":
        b5 = BUDGETS["5"]
        measure("5", "5.pass", med(lambda r: passed("b", r, "Opaque colour pyramid")), "ms", b5["pass_ms"])
        value, categories = memory_delta("b", "a")
        measure("5", "5.memory", med(lambda r: float((obj(reports["b"][r], "transparency") or {})["pyramid_bytes"])), "bytes",
                b5["memory_mib"] * MIB, categories=categories)
        reported["5.transient"] = med(lambda r: category("b", r, "Transient") - category("a", r, "Transient"))
        reported["5.states"] = states("b", "Opaque colour pyramid")
        reported["frame"] = med(lambda r: frame("b", r) - frame("a", r))
    elif name == "row6":
        b6 = BUDGETS["6"]
        measure("6", "6.pass", med(lambda r: passed("b", r, "Opaque depth copy")), "ms", b6["pass_ms"])
        measure("6", "6.bytes", med(lambda r: float((obj(reports["b"][r], "transparency") or {})["opaque_depth_bytes"])), "bytes",
                b6["memory_mib"] * MIB)
        reported["6.states"] = states("b", "Opaque depth copy")
        reported["frame"] = med(lambda r: frame("b", r) - frame("a", r))
    elif name == "row7":
        budget = BUDGETS["7"]["frame_ms"]
        measure("7", "7.frame", med(lambda r: frame("b", r) - frame("a", r)), "ms", budget, noise_of("frame", aa_frame, budget))
        reported["opaque_drawn"] = med(lambda r: frame("b", r) - frame("t", r))
    elif name == "row8":
        b8 = BUDGETS["8"]
        measure("8", "8.sim", med(lambda r: psum("b", r, PARTICLE_PASSES)), "ms", b8["sim_ms"])
        measure("8", "8.raster", med(lambda r: psum("b", r, PAIR) - psum("a", r, PAIR)), "ms", b8["raster_ms"],
                noise_of("frame", aa_frame, b8["raster_ms"]))
        value, categories = memory_delta("b", "a")
        measure("8", "8.memory", value, "bytes", b8["memory_mib"] * MIB, categories=categories)
        reported["frame"] = med(lambda r: frame("b", r) - frame("a", r))
    elif name == "row9":
        b9 = BUDGETS["9"]
        resolve = med(lambda r: psum("b", r, RESOLVE_PASSES) - psum("a", r, RESOLVE_PASSES))
        resolve_aa = med(lambda r: psum("aa", r, RESOLVE_PASSES) - psum("a", r, RESOLVE_PASSES))
        measure("9", "9.resolve", resolve, "ms", b9["resolve_ms"], noise_of("resolve", resolve_aa, b9["resolve_ms"]))
        measure("9", "9.mask", med(lambda r: passed("b", r, "Decal tile mask")), "ms", b9["mask_ms"])
        value, categories = memory_delta("b", "a")
        measure("9", "9.memory", value, "bytes", b9["memory_mib"] * MIB, categories=categories)
        reported["9.states"] = states("b", "Decal tile mask")
        reported["frame"] = med(lambda r: frame("b", r) - frame("a", r))
    elif name == "rep3-linearity":
        one = med(lambda r: frame("b", r) - frame("a", r))
        two = med(lambda r: frame("l", r) - frame("la", r))
        reported.update({"one": one, "two": two,
                         "second_pane": med(lambda r: (frame("l", r) - frame("la", r)) - (frame("b", r) - frame("a", r)))})
    elif name == "rep8-big":
        value, categories = memory_delta("b", "a")
        reported.update({"frame": med(lambda r: frame("b", r) - frame("a", r)), "sim": med(lambda r: psum("b", r, PARTICLE_PASSES)),
                         "raster": med(lambda r: psum("b", r, PAIR) - psum("a", r, PAIR)), "memory": value, "categories": categories})
    elif name == "rep9-variants":
        reported.update({"tex": med(lambda r: frame("x", r) - frame("a", r)), "attached": med(lambda r: frame("y", r) - frame("a", r)),
                         "decal_rows": med(lambda r: passed("y", r, "Decal rows"))})
    elif name == "rep-rt-off":
        reported.update({"quad": med(lambda r: frame("b", r) - frame("a", r)),
                         "pane": med(lambda r: (frame("b3", r) - frame("a3", r)) - (frame("b", r) - frame("a", r))),
                         "four": med(lambda r: frame("b4", r) - frame("a4", r))})
    elif name == "rep-temporal":
        reported["frame"] = med(lambda r: frame("b", r) - frame("a", r))
    first_b = next(a["name"] for a in window["arms"] if a["name"] not in a_arms)
    for key in ("pyramid_bytes", "alive_last", "count_last"):
        section = {"pyramid_bytes": "transparency", "alive_last": "particles", "count_last": "decals"}[key]
        values = [(obj(reports[first_b][r], section) or {}).get(key) for r in replicas]
        if all(isinstance(v, (int, float)) for v in values) and any(values):
            reported[key] = statistics.median(values)
    reported["passes"] = {x: {n: statistics.median(passed(x, r, n) for r in replicas) for n in MEASURED_PASSES
                              if all(n in listed_passes(reports[x][r]) for r in replicas)} for x in reports}
    reported["max_allocations"] = max(int(reports[x][r].get("gpu_allocations") or 0) for x in reports for r in replicas)
    reported["max_fallback_draws"] = max(int(((obj(reports[x][r], "pipelines") or {}).get("measured") or {}).get("fallbackDraws") or 0)
                                         for x in reports for r in replicas)


def read_log_end(log_path):
    path = Path(log_path)
    if not path.is_file():
        return None
    lines = [line for line in path.read_text(errors="replace").splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def run_problems(code, log_path, report_path, timeout=None):
    """Why a single renderer run is not valid (exit 0, last log line `EXIT 0`, a report)."""
    problems = []
    if code is None:
        problems.append(f"no exit within {timeout:g} s" if timeout else "no exit")
    elif code != 0:
        problems.append(f"exit code {code}")
    if read_log_end(log_path) != "EXIT 0":
        problems.append("the log does not end with the EXIT 0 marker")
    if not Path(report_path).is_file():
        problems.append("no report written")
    return problems


def evaluate_xcheck(name, run_dir, dot_path, code=0):
    """(result, problems): the report's size field against the size label of the graph dump (graph_dump.cpp:318-327)."""
    window = WINDOWS[name]
    run_dir = Path(run_dir)
    problems = run_problems(code, run_dir / "log.txt", run_dir / "report.json")
    result = {"window": name, "equal": False, "bytes": None, "labels": [], "code": code}
    try:
        report = json.loads((run_dir / "report.json").read_text())
        value = (obj(report, "transparency") or {}).get(window["field"])
    except (OSError, ValueError):
        value = None
    if not isinstance(value, (int, float)):
        problems.append(f"no transparency.{window['field']} in the report")
        return result, problems
    result["bytes"] = value
    try:
        text = Path(dot_path).read_text()
    except OSError:
        text = ""
        problems.append(f"no graph dump at {dot_path}")
    pattern = r'label="' + re.escape(window["texture"]) + r'@\d+\\n\w+ \d+x\d+, ([0-9]+\.[0-9]{3}) MiB'
    labels = re.findall(pattern, text)
    result["labels"] = labels
    equal = bool(labels) and all(label == labels[0] for label in labels) and labels[0] == f"{value / MIB:.3f}"
    if name == "xcheck-6":
        equal = equal and value == BUDGETS["6"]["bytes"]
    result["equal"] = equal and not problems
    return result, problems


def evaluate_overflow(run_dir, code=0):
    import f16_check  # lazily: only the forced-overflow evaluation needs it
    run_dir = Path(run_dir)
    log_path = run_dir / "log.txt"
    log_text = log_path.read_text(errors="replace") if log_path.is_file() else ""
    try:
        report = json.loads((run_dir / "report.json").read_text())
    except (OSError, ValueError):
        report = None
    problems = list(f16_check.overflow_problems(code, log_text, report, frames=OVERFLOW_FRAMES))
    # F16 closure (OIT5, third review item 4): the measured report itself shows the overflow path ran and no frame was short of the
    # order ICB's commands (the key required).
    overflow = ((report or {}).get("meshlets") or {}).get("overflow_frames")
    if type(overflow) is not int or overflow <= 0:
        problems.append(f"meshlets.overflow_frames is {overflow!r}, expected > 0 (the forced overflow did not run)")
    problems += [p for p in f16_check.order_shortfall_problems(report, required=True) if p not in problems]
    gpu = (report or {}).get("gpu_ms") or {}
    return {"problems": problems, "frame_p50": gpu.get("p50"), "frame_p95": gpu.get("p95")}, problems


def layout_summary(log_path):
    path = Path(log_path)
    text = ANSI.sub("", path.read_text(errors="replace")) if path.is_file() else ""
    found = re.findall(DOCTEST_SUMMARY, text, re.M)
    if not found:
        return None, None, None
    cases, passed, failed = found[-1]
    return int(cases), int(passed), int(failed)


# --- running ---------------------------------------------------------------------------------------------------------------------

def check_binaries(args, active, smoke_or_control):
    needs_gpu = [w for w in active if WINDOWS[w]["kind"] in GPU_KINDS]
    if not needs_gpu:
        return
    binary = Path(args.binary)
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        raise Usage(f"{args.binary} is not an executable file")
    if not args.binary_sha256:
        raise Usage("run needs --binary-sha256")
    if f16_band.sha256_file(binary) != args.binary_sha256:
        raise Usage("binary sha256 differs from --binary-sha256")
    if "row1" in needs_gpu:
        if args.known_cost is None:
            raise Usage("row 1 needs --known-cost N (the known-cost of 01a)")
        base = Path(args.base_binary)
        if not (base.is_file() and os.access(base, os.X_OK)):
            raise Usage(f"{args.base_binary} is not an executable file")


def write_costs(out, name, record):
    folder = Path(out) / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "costs.json").write_text(json.dumps(record, indent=1) + "\n")


def run_band_window(out, name, args, pacer):
    """The attempt loop of one budget / reported / d2 window; None to go on, else the exit code to return."""
    window = WINDOWS[name]
    folder = Path(out) / name
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        pacer.rest()
        attempts = attempt_index(folder)
        k = len(attempts) + 1
        attempt = folder / f"attempt-{k}"
        scene_file = folder / "scene-args.txt"
        if window["kind"] != "d2":
            write_scene_args(scene_file, window)
        argv = band_argv(window, attempt, args.binary, args.base_binary, args.rest, scene_file, args.known_cost, args.sponza)
        code = band_run(argv, folder / f"attempt-{k}.log")
        attempts.append({"attempt": k, "exit": code, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "battery": battery_state()})
        (folder / "attempts.json").write_text(json.dumps(attempts, indent=1) + "\n")
        if code == EXIT_VOID:
            if sum(1 for a in attempts if a["exit"] == EXIT_VOID) >= VOID_LIMIT:
                write_costs(out, name, {"window": name, "state": "void", "attempts": len(attempts)})
                return None
            continue
        if code in (EXIT_OK, EXIT_MISSED) or (window["kind"] == "d2" and code == EXIT_CONTROL_UNDETECTED):
            result, problems = evaluate_window(name, attempt)
            if problems:
                for problem in problems:
                    print(f"invalid: {name}: {problem}")
                attempts[-1]["exit"] = EXIT_INVALID
                attempts[-1]["problems"] = problems
                (folder / "attempts.json").write_text(json.dumps(attempts, indent=1) + "\n")
                return EXIT_INVALID
            write_costs(out, name, {"window": name, "state": "measured", "attempt": k, "result": result})
            return None
        return code


def run_single_window(out, name, args, pacer):
    window = WINDOWS[name]
    folder = Path(out) / name / "run"
    folder.mkdir(parents=True, exist_ok=True)
    dot = Path(out) / window["dot"] if window["kind"] == "xcheck" else None
    command = single_command(window, args.binary, folder / "report.json", dot)
    pacer.rest()
    try:
        with gpu_hold():
            code = run_process(command, folder / "log.txt", args.timeout)
    except gpu_lock.GpuBusy as problem:
        print(f"GPU busy: {problem}", file=sys.stderr)
        return EXIT_BUSY
    if window["kind"] == "xcheck":
        result, problems = evaluate_xcheck(name, folder, dot, code)
        write_costs(out, name, {"window": name, "state": "measured", "code": code, "dot": window["dot"], "result": result,
                                "problems": problems})
        return None
    result, problems = evaluate_overflow(folder, code)
    for problem in problems:
        print(f'overflow: {name}: "{problem}"')
    write_costs(out, name, {"window": name, "state": "invalid (reported)" if problems else "measured", "code": code, "result": result})
    return None


def run_archive(out, args):
    script = Path(args.script) if args.script else REPO / DEFAULT_SCRIPT
    counts = f16_archive_metrics.descriptor_counts(script)
    record = {"window": "row10", "state": "measured", "descriptors": sum(counts.values()), "counts": counts, "fat": None, "archive": None}
    if args.fat:
        try:
            info = f16_archive_metrics.parse_fat_header(args.fat)
            record["fat"] = {"state": "ok", "slices": info["slices"], "last_offset": info["last_offset"], "total": info["total"],
                             "magic": info["magic"]}
        except ValueError as error:
            record["fat"] = {"state": "refused", "reason": str(error)}
    if args.archive:
        record["archive"] = {"bytes": Path(args.archive).stat().st_size}
    write_costs(out, "row10", record)


def run_layouts(out, args):
    folder = Path(out) / "row11"
    folder.mkdir(parents=True, exist_ok=True)
    code = run_process([args.tests_binary, LAYOUT_FILTER], folder / "log.txt", LAYOUT_TIMEOUT_S)
    cases, passed, failed = layout_summary(folder / "log.txt")
    write_costs(out, "row11", {"window": "row11", "state": "measured", "code": code, "cases": cases, "passed": passed, "failed": failed})


def run_smoke(out, args, selected):
    windows = [w for w in selected if WINDOWS[w]["kind"] in ("budget", "reported") and not pending_ticket(w)]
    for w in selected:
        if pending_ticket(w):
            print(f"# {w}: pending (ticket {pending_ticket(w)}): not run")
    cache, count, bad = {}, 0, []
    for name in windows:
        window = control_window(WINDOWS[name], args.control) if args.control else WINDOWS[name]
        a_arms = set(WINDOWS[name]["a_arms"])
        reports, lines = {}, []
        for a in window["arms"]:
            key = (window["scene"], a["rig"], a["extra"])
            if key not in cache:
                count += 1
                folder = Path(out) / "smoke" / str(count)
                folder.mkdir(parents=True, exist_ok=True)
                command = [args.binary, *with_frames(SCENES[window["scene"]], SMOKE_FRAMES, SMOKE_WARMUP), "--material-scenario", a["rig"],
                           *a["extra"], "--report", str(folder / "report.json")]
                try:
                    with gpu_hold():
                        code = run_process(command, folder / "log.txt", args.timeout)
                except gpu_lock.GpuBusy as problem:
                    print(f"GPU busy: {problem}", file=sys.stderr)
                    return EXIT_BUSY
                cache[key] = (folder, code)
            folder, code = cache[key]
            problems = [f"arm {a['name']} r1: {p}" for p in run_problems(code, folder / "log.txt", folder / "report.json", args.timeout)]
            report = None
            if (folder / "report.json").is_file():
                try:
                    report = json.loads((folder / "report.json").read_text())
                except ValueError:
                    problems.append(f"arm {a['name']} r1: the report is not valid JSON")
            if report is not None:
                reports[a["name"]] = {1: report}
                forbids = set(MEASURED_PASSES) if (a["name"] in a_arms and args.control != "no-difference") else set()
                problems += [f"arm {a['name']} r1: {p}" for p in f16_band.validate_report(report, forbids) if not p.startswith("gpu_allocations ")]
            lines.append((a, problems))
        if len(reports) == len(window["arms"]):
            shared = check_window(window, reports, [1])
        else:
            shared = []
        for a, problems in lines:
            if problems:
                for problem in problems:
                    print(f"smoke: {name} {a['name']} {a['rig']}: {problem}")
                bad += problems
            else:
                print(f"smoke: {name} {a['name']} {a['rig']}: ok")
        for problem in shared:
            print(f"smoke: {name}: {problem}")
        bad += shared
    if bad:
        return EXIT_INVALID
    print(f"smoke: {count} arms valid")
    return EXIT_OK


def run_control(out, args, selected, pacer):
    folder_root = Path(out) / f"control-{args.control}"
    ran = False
    for name in selected:
        if pending_ticket(name):
            print(f"# {name}: pending (ticket {pending_ticket(name)}): not run")
            continue
        window = control_window(WINDOWS[name], args.control)
        folder = folder_root / name
        folder.mkdir(parents=True, exist_ok=True)
        write_scene_args(folder / "scene-args.txt", window)
        argv = band_argv(window, folder / "attempt-1", args.binary, args.base_binary, args.rest, folder / "scene-args.txt",
                         forbids=args.control == "a-arm-clean")
        pacer.rest()
        code = band_run(argv, folder / "attempt-1.log")
        ran = True
        if code == EXIT_INVALID:
            return EXIT_INVALID
        if code in (EXIT_OK, EXIT_MISSED):
            _, problems = evaluate_window(name, folder / "attempt-1")
            if problems:
                for problem in problems:
                    print(f"invalid: {name}: {problem}")
                return EXIT_INVALID
            continue
        return code
    if not ran:
        return EXIT_INCOMPLETE
    print(f"control {args.control}: not detected")
    return EXIT_CONTROL_UNDETECTED


def cmd_run(args):
    out = Path(args.out).resolve()
    selected = select_windows(args.only, run_default())
    if args.control and any(WINDOWS[w]["kind"] != "budget" for w in selected):
        raise Usage("--control applies to budget windows only (rows 2 .. 9)")
    active = [w for w in selected if not pending_ticket(w)]
    needs_gpu = [w for w in active if WINDOWS[w]["kind"] in GPU_KINDS]
    if args.smoke:
        needs_gpu = [w for w in needs_gpu if WINDOWS[w]["kind"] in ("budget", "reported")]
    check_binaries(args, needs_gpu, args.smoke or bool(args.control))
    meta_path = out / "meta.json"
    if needs_gpu and meta_path.is_file():
        recorded = json.loads(meta_path.read_text()).get("binary_sha256")
        if recorded and recorded != args.binary_sha256:
            raise Usage(f"{meta_path} records another binary_sha256")
    pacer = Pacer()
    if args.smoke:
        return run_smoke(out, args, selected)
    if args.control:
        return run_control(out, args, selected, pacer)
    out.mkdir(parents=True, exist_ok=True)
    if needs_gpu and not meta_path.is_file():
        base = Path(args.base_binary)
        meta = {"binary": str(args.binary), "binary_sha256": args.binary_sha256, "base_binary": str(args.base_binary),
                "base_binary_sha256": f16_band.sha256_file(base) if base.is_file() else None, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    for name in selected:
        window = WINDOWS[name]
        if pending_ticket(name):
            print(f"# {name}: pending (ticket {pending_ticket(name)}): not run")
            continue
        if (out / name / "costs.json").is_file():
            continue
        kind = window["kind"]
        if kind in ("d2", "budget", "reported"):
            code = run_band_window(out, name, args, pacer)
        elif kind in ("xcheck", "overflow"):
            code = run_single_window(out, name, args, pacer)
        elif kind == "archive":
            run_archive(out, args)
            code = None
        else:
            run_layouts(out, args)
            code = None
        if code is not None:
            return code
    _, rows = summarize(out)
    chosen = [row for row in ROW_WINDOWS if any(w in selected for w in ROW_WINDOWS[row])]
    return exit_for([rows[row]["verdict"] for row in chosen])


# --- summarize -------------------------------------------------------------------------------------------------------------------

def load_window(out, name, binary_sha):
    window = WINDOWS[name]
    ticket = pending_ticket(name)
    if ticket:
        return {"state": "pending", "ticket": ticket}
    path = Path(out) / name / "costs.json"
    if not path.is_file():
        return {"state": "not run"}
    record = json.loads(path.read_text())
    info = {"state": record.get("state"), "record": record, "problems": []}
    if record.get("state") != "measured" and record.get("state") != "invalid (reported)":
        return info
    kind = window["kind"]
    if kind in ("d2", "budget", "reported"):
        attempt = Path(out) / name / f"attempt-{record['attempt']}"
        info["result"], info["problems"] = evaluate_window(name, attempt)
        if binary_sha:
            shas = info["result"].get("sha256", {})
            for a in window["arms"]:
                if a["name"] not in window["a_arms"] and shas.get(a["name"]) not in (None, binary_sha):
                    info["sha_mismatch"] = True
    elif kind == "xcheck":
        info["result"], info["problems"] = evaluate_xcheck(name, Path(out) / name / "run", Path(out) / window["dot"], record.get("code"))
    elif kind == "overflow":
        info["result"], info["problems"] = evaluate_overflow(Path(out) / name / "run", record.get("code"))
    return info


def row_verdict(row, infos):
    names = ROW_WINDOWS[row]
    first = infos[names[0]]
    state = first["state"]
    if state == "pending":
        return f"pending (ticket {first['ticket']})"
    if state == "not run":
        return "not measured"
    if state == "void":
        return "void"
    record = first["record"]
    if row == "10":
        limits = BUDGETS["10"]
        if record["descriptors"] > limits["descriptors"]:
            return "missed"
        fat = record.get("fat")
        if fat is not None and fat.get("state") != "ok":
            return "not measured"
        if fat is not None and fat["last_offset"] >= limits["last_offset_below"]:
            return "missed"
        return "met"
    if row == "11":
        met = (record.get("code") == 0 and record.get("cases") is not None and record["cases"] >= LAYOUT_MIN_CASES
               and record.get("passed") == record["cases"] and record.get("failed") == 0)
        return "met" if met else "missed"
    if first.get("sha_mismatch"):
        return "invalid (binary sha256 differs)"
    if first["problems"]:
        return "invalid"
    measures = [m for m in first["result"]["measures"] if m["row"] == row]
    if any(m["verdict"] == "missed" for m in measures):
        return "missed"
    if len(names) > 1:
        check = infos[names[1]]
        if check["state"] != "measured":
            return "not measured"
        if check["problems"] or not check["result"]["equal"]:
            return "cross-check failed"
    if any(m["verdict"].startswith("void") for m in measures):
        return "void (noise)"
    return "met"


def exit_for(verdicts):
    if any(v.startswith("invalid") for v in verdicts):
        return EXIT_INVALID
    if "missed" in verdicts:
        return EXIT_MISSED
    if any(v.startswith("void") for v in verdicts):
        return EXIT_VOID
    if any(v in ("not measured", "cross-check failed") or v.startswith("pending") for v in verdicts):
        return EXIT_INCOMPLETE
    return EXIT_OK


def cell(text):
    return str(text).replace("|", "/")


def measure_text(m):
    if m["unit"] == "bytes":
        return f"{m['name']} {m['value'] / MIB:.3f} MiB"
    if m["unit"] == "ms":
        return f"{m['name']} {m['value']:.3f} ms"
    return f"{m['name']} {m['value']}"


def budget_text(m):
    if m["unit"] == "bytes":
        return f"{m['name']} <= {m['budget'] / MIB:g} MiB"
    return f"{m['name']} <= {m['budget']:g}" + (" ms" if m["unit"] == "ms" else "")


def summarize(out):
    """Re-evaluate every window of `out`; writes results.json and summary.md; (standalone exit code, rows)."""
    out = Path(out)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    binary_sha = meta.get("binary_sha256")
    infos = {name: load_window(out, name, binary_sha) for name in WINDOWS}
    rows, reported, windows = {}, {}, {}
    for row in ROW_WINDOWS:
        verdict = row_verdict(row, infos)
        info = infos[ROW_WINDOWS[row][0]]
        result = info.get("result") or {}
        measures = [m for m in result.get("measures", []) if m["row"] == row]
        record = info.get("record") or {}
        if row in ("10", "11"):
            measures = [{"row": row, "name": key, "value": record[key], "unit": "count", "budget": None, "verdict": verdict}
                        for key in ("descriptors", "code", "cases", "passed", "failed") if key in record and record[key] is not None]
        rows[row] = {"item": ITEMS[row], "measures": measures, "verdict": verdict, "window": ROW_WINDOWS[row][0],
                     "sha256": {k: v for k, v in (result.get("sha256") or {}).items()
                                if k not in WINDOWS[ROW_WINDOWS[row][0]]["a_arms"]}}
    for name, info in infos.items():
        result = info.get("result") or {}
        windows[name] = {"state": info["state"], "problems": info.get("problems", []), "quiet": result.get("quiet"),
                         "quiet_text": result.get("quiet_text")}
        if "ticket" in info:
            windows[name]["ticket"] = info["ticket"]
        if result.get("reported"):
            reported[name] = result["reported"]
        elif name in ("xcheck-5", "xcheck-6", "rep-overflow") and result:
            reported[name] = result
    (out / "results.json").write_text(json.dumps({"meta": meta, "rows": rows, "reported": reported, "windows": windows}, indent=1) + "\n")
    (out / "summary.md").write_text(summary_text(meta, rows, reported, windows, infos))
    return exit_for([rows[row]["verdict"] for row in rows]), rows


def summary_text(meta, rows, reported, windows, infos):
    lines = ["# F16 costs (ticket 45, decision 13)", "",
             f"binary: {meta.get('binary')} sha256 {meta.get('binary_sha256')}", "",
             "| row | item | measured | budget | verdict | window | binary sha256 |", "|---|---|---|---|---|---|---|"]
    for row, entry in rows.items():
        measured = "; ".join(measure_text(m) for m in entry["measures"]) or "-"
        budget = "; ".join(budget_text(m) for m in entry["measures"] if m["budget"] is not None) or "-"
        shas = ", ".join(f"{k} {str(v)[:12]}" for k, v in entry["sha256"].items() if v) or "-"
        lines.append(f"| {row} | {cell(entry['item'])} | {cell(measured)} | {cell(budget)} | {cell(entry['verdict'])} | {entry['window']} | {shas} |")
    lines += ["", "## Reported (no verdict)", ""]
    for name, state in windows.items():
        suffix = f"; {state['quiet_text']}" if state.get("quiet_text") else ""
        lines.append(f"- {name}: {cell(state['state'])}{suffix}")
    for name, info in infos.items():
        result = info.get("result") or {}
        for m in result.get("measures", []):
            if "noise" in m:
                n = m["noise"]
                lines.append(f"- {name} A/A {m['name']} ({n['statistic']}): {n['aa_ms']:+.3f} ms, limit {n['limit_ms']:.3f} ms, "
                             f"{'within' if n['within'] else 'outside'} ({cell(n['rule'])})")
            if "categories" in m:
                parts = ", ".join(f"{k} {v / MIB:+.3f} MiB" for k, v in m["categories"].items())
                lines.append(f"- {m['name']} categories: {parts}")
    for name, values in reported.items():
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            if key in ("passes", "categories") or isinstance(value, (dict, list)):
                continue
            lines.append(f"- {name} {key}: {value if not isinstance(value, float) else format(value, '.4f')}")
        categories = values.get("categories")
        if categories:
            lines.append(f"- {name} memory categories: " + ", ".join(f"{k} {v / MIB:+.3f} MiB" for k, v in categories.items()))
    for name, info in infos.items():
        result = info.get("result") or {}
        value = (result.get("reported") or {}).get("5.transient")
        if value is not None:
            lines.append(f"- 5.transient: {value / MIB:+.3f} MiB (includes the transparency accumulation)")
    return "\n".join(lines) + "\n"


# --- plan, CLI -------------------------------------------------------------------------------------------------------------------

def cmd_plan(args):
    out = Path(args.out).resolve()
    selected = select_windows(args.only, list(WINDOWS))
    for name in selected:
        window = WINDOWS[name]
        ticket = pending_ticket(name)
        if ticket:
            print(f"# {name}: pending (ticket {ticket}): not run")
            continue
        rows = ",".join(window["rows"]) or "-"
        print(f"# {name}: {window['kind']} rows {rows}")
        kind = window["kind"]
        if kind in ("d2", "budget", "reported"):
            scene_file = out / name / "scene-args.txt"
            if kind != "d2":
                print(f"# scene-args {scene_file}: {' '.join(SCENES[window['scene']])}")
            argv = band_argv(window, out / name / "attempt-1", args.binary, args.base_binary, args.rest, scene_file, args.known_cost, args.sponza)
            print("python3 -I tools/f16_band.py " + shlex.join(argv))
        elif kind in ("xcheck", "overflow"):
            dot = out / window["dot"] if kind == "xcheck" else None
            print(shlex.join(single_command(window, args.binary, out / name / "run" / "report.json", dot)))
        elif kind == "archive":
            script = Path(args.script) if args.script else REPO / DEFAULT_SCRIPT
            print(f"python3 -I tools/f16_archive_metrics.py --script {script} --archive build/release/shaders/phosphor-archive.metallib")
            print("# the floor archive, outside every timing window:")
            print("cmake -S . -B build/archive-floor -G Ninja -DCMAKE_BUILD_TYPE=Release -DPHOSPHOR_ARCHIVE_ARCHS=floor "
                  "-DPHOSPHOR_SHADER_DEBUG_INFO=OFF")
            print("cmake --build build/archive-floor --target phosphor_archive -j 8")
            print("python3 -I tools/f16_archive_metrics.py --fat build/archive-floor/shaders/phosphor-archive.metallib")
        else:
            print(f"{args.tests_binary} {LAYOUT_FILTER}")
    return EXIT_OK


def cmd_summarize(args):
    out = Path(args.out).resolve()
    if not out.is_dir():
        raise Usage(f"{out} is not a folder")
    code, rows = summarize(out)
    for row, entry in rows.items():
        print(f"row {row}: {entry['verdict']}")
    return code


def build_parser():
    parser = argparse.ArgumentParser(prog="f16_costs.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["plan", "run", "summarize"])
    parser.add_argument("--out", type=Path, default=REPO / "build" / "f16-costs" / "final")
    parser.add_argument("--only")
    parser.add_argument("--binary", default=DEFAULT_BINARY)
    parser.add_argument("--binary-sha256")
    parser.add_argument("--base-binary", default=DEFAULT_BASE_BINARY)
    parser.add_argument("--known-cost", type=int)
    parser.add_argument("--sponza")
    parser.add_argument("--script")
    parser.add_argument("--fat")
    parser.add_argument("--archive")
    parser.add_argument("--tests-binary", default=DEFAULT_TESTS_BINARY)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--control", choices=["a-arm-clean", "no-difference"])
    parser.add_argument("--rest", type=float, default=REST_S)
    parser.add_argument("--timeout", type=float, default=RENDER_TIMEOUT_S)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.mode == "plan":
            return cmd_plan(args)
        if args.mode == "run":
            return cmd_run(args)
        return cmd_summarize(args)
    except Usage as problem:
        print(f"refused: {problem}", file=sys.stderr)
        return EXIT_USAGE
    except Exception:  # noqa: BLE001 - exit 5 is the internal-failure code (f16_band.py:659-661)
        traceback.print_exc()
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
