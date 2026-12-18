#!/usr/bin/env python3
"""F16 ticket 27b (brief 27b1): tests of tools/f16_raster_toggle_check.py (the backend of the script keys ras-volume-toggle@activation and
@deferral of tools/f16_keys/27b.py).  Stdlib only.  The backend's `main` runs in process against a `fake-renderer` script of a temporary
folder (no GPU process, no lock, no wrapper through zsh); the activation script of the `activation` rig is replaced by a fake through the
backend's own test seam F16_ACTIVATION_SCRIPT.  Every expected value is typed from the brief or the ticket (the command lines, the three
reference states, the compile rule `switches <= compiles <= switches + 1`).

Run offline (also `ctest -R f16_raster_toggle_check_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_raster_toggle_check.py [Class ...]
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_raster_toggle_check as toggle  # noqa: E402

BACKEND = REPO / "tools" / "f16_raster_toggle_check.py"
STATES = ("opaque", "blend", "absent")


# --- a stdlib PNG encoder (the test's own: colour type 2, filter 0) -------------------------------------------------------------------
def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def solid(colour, width=2, height=2):
    rows = b"".join(b"\x00" + bytes(colour) * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


IMAGES = {"opaque": solid((10, 10, 10)), "blend": solid((200, 10, 10)), "absent": solid((10, 200, 10)), "other": solid((1, 2, 3))}


# --- the ticket's command, typed token for token (B4's APP) ----------------------------------------------------------------------------
def app(scenario="ras-volume-toggle"):
    return ["--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--resolution", "1280x720", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "custom", "--post", "--upscaler", "native", "--transmission", "auto"]


def switch_line(n=2, hitches=0):
    # src/diagnostics/frame_trace.cpp:159-174 (the fields the backend parses)
    return (f"SWITCH n={n} hitches {hitches} | load ms mean/max: total 0.50/0.60, waitIdle 0.10/0.20, setup 0.10/0.20, upload 0.10/0.20, "
            "gc 0.00/0.00, pipelines 0.00/0.00 | render-thread compile 0.00 ms | post-switch frames over 3.20 ms: 0 (worst 1.00 ms, "
            "steady p99 1.10 ms, worst ratio 0.90) | event pump worst 0.20 ms, platform stalls 0")


def report_of(allocations=0, fallback=0, deferred_total=3, deferred_draws=3, held=0, depth_bytes=1048576, last_fallback=None):
    pipelines = {"measured": {"fallbackDraws": fallback}}
    if last_fallback is not None:
        pipelines.update({"fallbackDraws": fallback, "lastFallbackFrame": last_fallback})   # src/pipeline/pipeline_registry.cpp
    return {"gpu_allocations": allocations, "pipelines": pipelines,
            "transparency": {"opaque_depth_deferred_frames_total": deferred_total, "deferred_draws": deferred_draws,
                             "held_blend_materials_last": held, "opaque_depth_bytes": depth_bytes}}


def schedule(frames=120, odd=None):
    """The state of each sequence frame: the F15-glass state first, a few deferred frames (= absent), then the raster state."""
    states = ["opaque" if i < 19 else "absent" if i < 22 else "blend" for i in range(frames)]
    for index, image in (odd or {}).items():
        states[index] = image
    return states


def held_schedule(frames=120, odd=None):
    """The product sequence (F16 R7's routed hold): the F15-glass state through the held frame(s), then the raster state; never absent."""
    states = ["opaque" if i < 20 else "blend" for i in range(frames)]
    for index, image in (odd or {}).items():
        states[index] = image
    return states


USE = "[INFO] [t] /r/src/pipeline/pipeline_registry.cpp:143: Pipeline fallback use "   # the trace line, as allowlisted
ROUTE_HOLD = "TRANSPARENCY-ROUTE-HOLD edits 1 | placements 0 | held-last 0"  # src/app/engine_f16_oit.cpp finishF16Oit


def deferral_case(images=None, seq_report=None, declared_report=None, seq_log=(), refs=None, seq_exit=0, held_images=None, held_report=None,
                  held_log=(ROUTE_HOLD,)):
    runs = {"seq": {"images": schedule() if images is None else images, "report": report_of() if seq_report is None else seq_report,
                    "log": ["Validation Enabled", *seq_log], "exit": seq_exit},
            "held": {"images": held_schedule() if held_images is None else held_images,
                     "report": report_of(deferred_total=0, deferred_draws=1) if held_report is None else held_report,
                     "log": ["Validation Enabled", *held_log]},
            "declared": {"report": report_of(deferred_total=0, deferred_draws=0) if declared_report is None else declared_report,
                         "log": ["Validation Enabled"]}}
    for state in STATES:
        runs[f"ref-{state}"] = {"images": [(refs or {}).get(state, state)] * 8, "log": ["Validation Enabled"]}
    return {"runs": runs}


FAKE_RENDERER = """#!{python} -I
import json, pathlib, shutil, sys
here = pathlib.Path(__file__).resolve().parent
argv = sys.argv[1:]
with (here / "argv.jsonl").open("a") as record:
    record.write(json.dumps(argv) + "\\n")
import os
with (here / "env.jsonl").open("a") as record:
    record.write(json.dumps([argv, os.environ.get("PHOSPHOR_TRACE_FALLBACK_USE")]) + "\\n")
case = json.loads((here / "case.json").read_text())


def after(option):
    return argv[argv.index(option) + 1] if option in argv else None


sequence, report = after("--capture-sequence"), after("--report")
key = pathlib.Path(sequence).name if sequence else pathlib.Path(report).parent.name
run = case["runs"][key]
if report and run.get("report") is not None:
    pathlib.Path(report).write_text(json.dumps(run["report"]))
if sequence:
    folder = pathlib.Path(sequence)
    folder.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(run["images"]):
        shutil.copyfile(here / "images" / (image + ".png"), folder / ("frame-%06d.png" % index))
for line in run.get("log", []):
    print(line)
print("EXIT " + str(run.get("exit", 0)))
sys.stdout.flush()
sys.exit(run.get("exit", 0))
"""

# The activation script's fake: prints the stdout / stderr the test sets, writes the trace and the report, exits with the set code.
FAKE_SCRIPT = """#!/bin/bash
here=$(cd "$(dirname "$0")" && pwd)
printf '%s\\n' "$@" >> "$here/argv.txt"
cat "$here/stdout.txt"
cat "$here/stderr.txt" >&2
cat "$here/trace.csv" > "$1/activation-trace.csv"
previous=""
for argument in "$@"; do
    if [ "$previous" = "--report" ]; then cat "$here/report.json" > "$argument"; fi
    previous="$argument"
done
exit "$(cat "$here/code.txt")"
"""


def trace_text(compiles):
    """A frame-trace CSV (src/diagnostics/frame_trace.cpp:177-199 columns the backend reads) of 120 frames with `compiles` FrameGraphCompile rows."""
    lines = ["kind,index,flags,cpuMs,eventMs"]
    flagged = {19 + 20 * k for k in range(compiles)}
    for index in range(120):
        lines.append(f"frame,{index},{4 if index in flagged else 0},1.0,0.0")
    return "\n".join(lines) + "\n"


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-toggle-test-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.build = self.tmp / "build"
        self.build.mkdir()
        self.binary = self.build / "phosphor"
        self.binary.write_text(FAKE_RENDERER.replace("{python}", sys.executable))
        os.chmod(self.binary, 0o755)
        (self.build / "images").mkdir()
        for name, data in IMAGES.items():
            (self.build / "images" / f"{name}.png").write_bytes(data)
        self.out = self.tmp / "out"

    def run_main(self, argv, env=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), mock.patch.dict(os.environ, env or {}):
            code = toggle.main(argv)
        self.stdout, self.stderr = stdout.getvalue(), stderr.getvalue()
        summary_path = self.out / "summary.json"
        return code, (json.loads(summary_path.read_text()) if summary_path.is_file() else None)

    def run_rig(self, rig, case, control=None, env=None):
        (self.build / "case.json").write_text(json.dumps(case))
        shutil.rmtree(self.out, ignore_errors=True)
        (self.build / "argv.jsonl").unlink(missing_ok=True)
        (self.build / "env.jsonl").unlink(missing_ok=True)
        argv = [str(self.binary), str(self.out), rig] + (["--control", control] if control else [])
        return self.run_main(argv, env)

    def argv_records(self):
        path = self.build / "argv.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []

    def assert_verdict(self, code, summary, expected, text=None):
        self.assertEqual(code, expected, summary and summary.get("reasons"))
        self.assertEqual(summary["verdict"], expected)
        if text is not None:
            self.assertIn(text, " | ".join(summary["reasons"]))


# --- (a) the arguments --------------------------------------------------------------------------------------------------------------------
class Arguments(Env):
    def test_argument_errors_exit_two_with_the_backends_own_parser(self):
        binary, out = str(self.binary), str(self.out)
        for argv in ([binary, out, "hitch"],                                # a rig of ticket 22
                     [binary, out, "hitch-toggle"],
                     [binary, out, "toggle-acceptance"],                    # another rig of 22: refused here
                     [binary, out, "deferral", "--control", "no-toggle"],   # the control of the other rig
                     [binary, out, "activation", "--control", "pipeline-sync"],
                     [binary, out, "activation", "--control", "sync-cold"],  # a control of 22
                     [binary, out, "deferral", "extra"],                    # a fourth positional
                     [binary, out],
                     [binary, out, "deferral", "--control"]):
            code, summary = self.run_main(argv)
            self.assertEqual(code, 2, argv)
            self.assertIsNone(summary, argv)
            self.assertIn("usage: f16_raster_toggle_check.py BINARY OUTDIR RIG [--control NAME]", self.stderr, argv)

    def test_the_two_rigs_and_their_controls_parse(self):
        self.assertEqual(toggle.parse_arguments(["/b/phosphor", "/o", "activation"]), ("/b/phosphor", "/o", "activation", None))
        self.assertEqual(toggle.parse_arguments(["/b/phosphor", "/o", "activation", "--control", "no-toggle"]),
                         ("/b/phosphor", "/o", "activation", "no-toggle"))
        self.assertEqual(toggle.parse_arguments(["--control", "pipeline-sync", "/b/phosphor", "/o", "deferral"]),
                         ("/b/phosphor", "/o", "deferral", "pipeline-sync"))
        self.assertEqual(toggle.RIGS, ("activation", "deferral"))
        self.assertEqual(toggle.CONTROLS, {"activation": ("no-toggle",), "deferral": ("pipeline-sync",)})

    def test_every_subprocess_run_carries_a_timeout(self):
        calls = 0
        for node in ast.walk(ast.parse(BACKEND.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run"
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"):
                calls += 1
                self.assertIn("timeout", [keyword.arg for keyword in node.keywords], node.lineno)
        self.assertGreaterEqual(calls, 1)  # the activation script's run (the engine runs go through tools/f16_activation_gate.py)

    def test_a_crash_of_the_backend_is_an_invalid_run_with_a_summary(self):
        with mock.patch.dict(toggle.HANDLERS, {"deferral": mock.Mock(side_effect=RuntimeError("boom"))}):
            code, summary = self.run_rig("deferral", deferral_case())
        self.assert_verdict(code, summary, 3, "boom")


# --- (b) the deferral rig -----------------------------------------------------------------------------------------------------------------
class Deferral(Env):
    SEQUENCE_TAIL = ["--frames", "120", "--warmup", "0", "--no-ui", "--no-vsync", "--no-pipeline-archive", "--material-toggle-every", "20"]
    REFERENCE_TAIL = ["--frames", "8", "--warmup", "0", "--pipeline-sync", "--no-ui", "--no-vsync", "--no-pipeline-archive"]
    DECLARED_TAIL = ["--frames", "8", "--warmup", "0", "--no-ui", "--no-vsync", "--no-pipeline-archive"]

    def expected_argv(self, pipeline_sync=False):
        # F16 R7: the deferral sequence carries the TEST switch that drops only the routed hold's depth-copy term (typed from
        # src/core/launch_options.h); the product sequence `held` is the same command without it.
        seq = app() + self.SEQUENCE_TAIL + ["--debug-route-depth-unheld"] + (["--pipeline-sync"] if pipeline_sync else []) + \
            ["--capture-sequence", str(self.out / "seq"), "--report", str(self.out / "report.json")]
        held = app() + self.SEQUENCE_TAIL + ["--capture-sequence", str(self.out / "held"), "--report", str(self.out / "held" / "report.json")]
        refs = [app(f"ras-volume-toggle/state={state}") + self.REFERENCE_TAIL + ["--capture-sequence", str(self.out / f"ref-{state}")]
                for state in STATES]
        declared = app("ras-volume-toggle/state=blend") + self.DECLARED_TAIL + ["--report", str(self.out / "declared" / "report.json")]
        return seq, held, refs, declared

    def test_every_frame_one_of_the_three_references_and_both_counters_positive_is_met(self):
        code, summary = self.run_rig("deferral", deferral_case())
        self.assert_verdict(code, summary, 0)
        seq, held, refs, declared = self.expected_argv()
        records = self.argv_records()
        self.assertEqual(len(records), 6)
        for argv in (seq, held, *refs, declared):
            self.assertIn(argv, records)
        self.assertNotIn("--pipeline-sync", seq)   # the deferral run is WITHOUT --pipeline-sync, by construction
        self.assertNotIn("--pipeline-sync", held)
        self.assertNotIn("--debug-route-depth-unheld", held)   # the product sequence: no TEST switch
        self.assertNotIn("--pipeline-sync", declared)
        self.assertNotIn("--debug-route-depth-unheld", declared)
        published = summary["published"]
        self.assertEqual(published["classes"], {"opaque": 19, "blend": 98, "absent": 3, "neither": 0, "load-transient": 0})
        self.assertEqual(published["load_transient_frames"], [])
        self.assertEqual(published["opaque_depth_deferred_frames_total"], 3)
        self.assertEqual(published["deferred_draws"], 3)
        self.assertEqual(published["held"], {"classes": {"opaque": 20, "blend": 100, "absent": 0, "neither": 0, "load-transient": 0},
                                             "opaque_depth_deferred_frames_total": 0, "deferred_draws": 1, "route_hold_edits": 1,
                                             "fallback_draws": 0, "fallback_sites": {}, "unexpected_frames": []})
        self.assertEqual(published["declared"], {"opaque_depth_deferred_frames_total": 0, "deferred_draws": 0})
        self.assertEqual(summary["reasons"], [])
        for name in ("seq", "held", "declared"):
            self.assertTrue((self.out / name / "engine.log").is_file())

    def test_counters_without_an_absent_frame_are_not_a_deferral(self):
        # deferred_draws also counts held frames (a held routed delta): only an absent frame proves the skipped draw
        code, summary = self.run_rig("deferral", deferral_case(images=held_schedule()))
        self.assert_verdict(code, summary, 1, "absent frames 0")

    def test_the_product_sequence_must_never_show_the_deferred_state(self):
        code, summary = self.run_rig("deferral", deferral_case(held_images=held_schedule(odd={20: "absent", 21: "absent"})))
        self.assert_verdict(code, summary, 1, "held: 2 deferred and 0 unmatched frame(s) in the product sequence (first frame 20)")
        self.assertEqual(summary["published"]["held"]["unexpected_frames"], [20, 21])
        code, summary = self.run_rig("deferral", deferral_case(held_images=held_schedule(odd={70: "other"})))
        self.assert_verdict(code, summary, 1, "held: 0 deferred and 1 unmatched frame(s) in the product sequence (first frame 70)")

    def test_the_product_sequence_must_not_defer_the_copy(self):
        code, summary = self.run_rig("deferral", deferral_case(held_report=report_of(deferred_total=2, deferred_draws=3)))
        self.assert_verdict(code, summary, 1, "held: opaque_depth_deferred_frames_total 2")

    def test_the_product_sequence_must_exercise_the_routed_hold(self):
        for case in (deferral_case(held_log=()), deferral_case(held_log=("TRANSPARENCY-ROUTE-HOLD edits 0 | placements 1 | held-last 0",)),
                     deferral_case(held_images=["opaque"] * 120)):
            code, summary = self.run_rig("deferral", case)
            self.assert_verdict(code, summary, 1, "held: the routed hold was not exercised")
        code, summary = self.run_rig("deferral", deferral_case(held_log=("TRANSPARENCY-ROUTE-HOLD edits 3 | placements 0 | held-last 0",)))
        self.assert_verdict(code, summary, 0)
        self.assertEqual(summary["published"]["held"]["route_hold_edits"], 3)

    def test_the_product_sequence_has_the_same_fallback_and_validation_rules(self):
        code, summary = self.run_rig("deferral", deferral_case(held_report=report_of(deferred_total=0, deferred_draws=1, fallback=1)))
        self.assert_verdict(code, summary, 1, "held: pipelines.measured.fallbackDraws 1, but the fallback trace names 0 use(s)")
        line = "-[MTLDebugComputeCommandEncoder dispatchThreadgroups:] failed assertion `bad buffer'"
        code, summary = self.run_rig("deferral", deferral_case(held_log=(ROUTE_HOLD, line)))
        self.assert_verdict(code, summary, 1, "validation, held")

    def test_a_fourth_image_in_one_frame_fails_naming_the_frame(self):
        code, summary = self.run_rig("deferral", deferral_case(images=schedule(odd={50: "other"})))
        self.assert_verdict(code, summary, 1, "frame 50")
        self.assertEqual(summary["published"]["neither_frames"], [50])
        self.assertEqual(summary["published"]["classes"]["neither"], 1)
        self.assertEqual(len(summary["published"]["neither_decoded"]), 1)
        self.assertEqual(summary["published"]["neither_decoded"][0]["frame"], 50)

    def test_a_sequence_without_a_deferral_counter_fails(self):
        for report in (report_of(deferred_total=0), report_of(deferred_draws=0)):
            code, summary = self.run_rig("deferral", deferral_case(seq_report=report))
            self.assert_verdict(code, summary, 1, "not exercised")

    def test_a_declared_run_that_defers_names_the_load_prewarm(self):
        for report in (report_of(deferred_total=1, deferred_draws=0), report_of(deferred_total=0, deferred_draws=1)):
            code, summary = self.run_rig("deferral", deferral_case(declared_report=report))
            self.assert_verdict(code, summary, 1, "load prewarm")

    def test_a_validation_message_fails(self):
        line = "-[MTLDebugComputeCommandEncoder dispatchThreadgroups:] failed assertion `bad buffer'"
        code, summary = self.run_rig("deferral", deferral_case(seq_log=[line]))
        self.assert_verdict(code, summary, 1, "validation")

    def test_a_fallback_draw_fails(self):
        code, summary = self.run_rig("deferral", deferral_case(seq_report=report_of(fallback=2)))
        self.assert_verdict(code, summary, 1, "fallbackDraws 2")

    def test_the_f15_load_transients_named_by_the_trace_are_allowed(self):
        # decision D8: F15's material-union and glass temporal-shadow fallbacks (image-identical) may be drawn, when the trace names every use
        lines = [f"[INFO] [t] /r/src/pipeline/pipeline_registry.cpp:138: Pipeline fallback use {n}: feature pipelines (material union)" for n in (1, 2)]
        lines.append("[INFO] [t] /r/src/pipeline/pipeline_registry.cpp:138: Pipeline fallback use 3: transmission pipelines (full payload, slot 1)")
        code, summary = self.run_rig("deferral", deferral_case(seq_report=report_of(fallback=3), seq_log=lines))
        self.assert_verdict(code, summary, 0)
        self.assertEqual(summary["published"]["fallback_sites"], {"feature pipelines (material union)": 2,
                                                                  "transmission pipelines (full payload, slot 1)": 1})
        traced = [json.loads(line) for line in (self.build / "env.jsonl").read_text().splitlines()]
        sequences = (str(self.out / "seq"), str(self.out / "held"))
        self.assertEqual([value for argv, value in traced if any(s in argv for s in sequences)], ["1", "1"])   # only the sequences are traced
        self.assertEqual({value for argv, value in traced if not any(s in argv for s in sequences)}, {None})

    def test_unmatched_frames_up_to_a_traced_load_transient_before_the_first_flip_are_admitted(self):
        # decision D18 (attempt 7b, 18.1): the material union's base served through frame 6 shaded the slab in frames 1-6
        lines = [f"{USE}{n}: feature pipelines (material union)" for n in range(1, 60)]
        lines.append(f"{USE}60: transmission pipelines (full payload, slot 1)")
        odd = {index: "other" for index in range(1, 7)}
        report = report_of(fallback=60, last_fallback=6)
        code, summary = self.run_rig("deferral", deferral_case(images=schedule(odd=odd), seq_report=report, seq_log=lines,
                                                               held_images=held_schedule(odd={0: "other"}),
                                                               held_report=report_of(deferred_total=0, deferred_draws=1, fallback=1, last_fallback=0),
                                                               held_log=(ROUTE_HOLD, f"{USE}1: feature pipelines (material union)")))
        self.assert_verdict(code, summary, 0)
        published = summary["published"]
        self.assertEqual(published["load_transient_frames"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(published["classes"], {"opaque": 13, "blend": 98, "absent": 3, "neither": 0, "load-transient": 6})
        self.assertEqual(published["neither_frames"], [1, 2, 3, 4, 5, 6])   # still decoded, for the record
        self.assertEqual(published["held"]["classes"]["load-transient"], 1)

    def test_an_unmatched_frame_after_the_last_fallback_still_fails(self):
        lines = [f"{USE}{n}: feature pipelines (material union)" for n in range(1, 4)]
        odd = {index: "other" for index in range(1, 8)}   # frame 7 lies after lastFallbackFrame 6
        code, summary = self.run_rig("deferral", deferral_case(images=schedule(odd=odd), seq_report=report_of(fallback=3, last_fallback=6),
                                                               seq_log=lines))
        self.assert_verdict(code, summary, 1, "1 sequence frame(s) equal none of the three references (first frame 7)")
        self.assertEqual(summary["published"]["load_transient_frames"], [1, 2, 3, 4, 5, 6])

    def test_a_load_transient_is_not_admitted_without_its_conditions(self):
        lines = [f"{USE}{n}: feature pipelines (material union)" for n in range(1, 4)]
        odd = {index: "other" for index in range(1, 4)}
        cases = {"no lastFallbackFrame": (report_of(fallback=3), lines),
                 "reaches the first flip": (report_of(fallback=3, last_fallback=20), lines),
                 "a site outside F15's transients": (report_of(fallback=3, last_fallback=3),
                                                     lines[:2] + [f"{USE}3: transmission pipelines (full payload, slot 0)"]),
                 "a trace short of the report": (report_of(fallback=3, last_fallback=3), lines[:2]),
                 "no fallback draw": (report_of(fallback=0, last_fallback=3), [])}
        for name, (report, log) in cases.items():
            with self.subTest(name):
                code, summary = self.run_rig("deferral", deferral_case(images=schedule(odd=odd), seq_report=report, seq_log=log))
                self.assert_verdict(code, summary, 1, "3 sequence frame(s) equal none of the three references (first frame 1)")
                self.assertEqual(summary["published"]["load_transient_frames"], [])
        code, summary = self.run_rig("deferral", deferral_case(held_images=held_schedule(odd={1: "other"}),
                                                               held_report=report_of(deferred_total=0, deferred_draws=1)))
        self.assert_verdict(code, summary, 1, "held: 0 deferred and 1 unmatched frame(s) in the product sequence (first frame 1)")

    def test_a_traced_fallback_outside_the_material_union_fails_naming_its_site(self):
        # the RT sun's slot 0 serves the F16 blended casters: not one of F15's load transients
        lines = ["Pipeline fallback use 1: feature pipelines (material union)", "Pipeline fallback use 2: transmission pipelines (full payload, slot 0)"]
        code, summary = self.run_rig("deferral", deferral_case(seq_report=report_of(fallback=2), seq_log=lines))
        self.assert_verdict(code, summary, 1, "transmission pipelines (full payload, slot 0)")

    def test_a_trace_that_names_fewer_uses_than_the_report_fails(self):
        lines = ["Pipeline fallback use 1: feature pipelines (material union)"]
        code, summary = self.run_rig("deferral", deferral_case(seq_report=report_of(fallback=2), seq_log=lines))
        self.assert_verdict(code, summary, 1, "names 1 use(s)")

    def test_two_identical_references_are_an_invalid_run(self):
        code, summary = self.run_rig("deferral", deferral_case(refs={"blend": "opaque"}))
        self.assert_verdict(code, summary, 3, "pairwise")

    def test_a_missing_frame_or_a_failed_run_is_invalid(self):
        code, summary = self.run_rig("deferral", deferral_case(images=schedule(frames=119)))
        self.assert_verdict(code, summary, 3, "frame-000119.png")
        code, summary = self.run_rig("deferral", deferral_case(seq_exit=1))
        self.assert_verdict(code, summary, 3, "return code 1")

    def test_the_pipeline_sync_control_adds_the_flag_to_the_sequence_only(self):
        counters_zero = report_of(deferred_total=0, deferred_draws=0)
        code, summary = self.run_rig("deferral", deferral_case(seq_report=counters_zero), control="pipeline-sync")
        self.assert_verdict(code, summary, 1, "not exercised")  # with --pipeline-sync nothing defers: the control fails the gate
        seq, held, refs, declared = self.expected_argv(pipeline_sync=True)
        records = self.argv_records()
        for argv in (seq, held, *refs, declared):
            self.assertIn(argv, records)
        self.assertIn("--pipeline-sync", seq)
        self.assertNotIn("--pipeline-sync", held)       # the product sequence is unchanged
        self.assertNotIn("--pipeline-sync", declared)   # the declared run is unchanged
        self.assertEqual(summary["control"], "pipeline-sync")
        # Control of the control: a run that still defers meets the gate (the runner then reports a non-discriminating fixture).
        code, summary = self.run_rig("deferral", deferral_case(), control="pipeline-sync")
        self.assert_verdict(code, summary, 0)


# --- (c) the activation rig -----------------------------------------------------------------------------------------------------------------
class Activation(Env):
    def run_script(self, code, stdout, stderr, compiles=3, report=None, control=None):
        script_dir = self.tmp / "script"
        shutil.rmtree(script_dir, ignore_errors=True)
        script_dir.mkdir()
        script = script_dir / "f16_activation_check.sh"
        script.write_text(FAKE_SCRIPT)
        (script_dir / "code.txt").write_text(str(code))
        (script_dir / "stdout.txt").write_text(stdout)
        (script_dir / "stderr.txt").write_text(stderr)
        (script_dir / "trace.csv").write_text(trace_text(compiles))
        (script_dir / "report.json").write_text(json.dumps(report_of() if report is None else report))
        result = self.run_rig("activation", {}, control=control, env={"F16_ACTIVATION_SCRIPT": str(script)})
        self.script_argv = (script_dir / "argv.txt").read_text().splitlines()
        return result

    OK = switch_line(n=2) + "\nOK: 2 switch record(s), no hitches (trace: x)\n"

    def test_exit_zero_with_one_compile_per_flip_plus_the_copy_is_met(self):
        code, summary = self.run_script(0, self.OK, "", compiles=3)
        self.assert_verdict(code, summary, 0)
        self.assertEqual(self.script_argv, [str(self.build), "600", *app(), "--material-toggle-every", "20", "--report", str(self.out / "report.json")])
        published = summary["published"]
        self.assertEqual((published["compiles"], published["switches"]), (3, 2))
        self.assertEqual(published["deferred_draws"], 3)
        self.assertEqual(published["held_blend_materials_last"], 0)
        self.assertEqual(published["opaque_depth_bytes"], 1048576)
        self.assertTrue((self.out / "activation-trace.csv").is_file())

    def test_the_copy_compiled_in_the_warm_up_leaves_one_compile_per_flip(self):
        code, summary = self.run_script(0, self.OK, "", compiles=2)
        self.assert_verdict(code, summary, 0)
        self.assertEqual((summary["published"]["compiles"], summary["published"]["switches"]), (2, 2))

    def test_more_compiles_than_flips_plus_one_fail(self):
        code, summary = self.run_script(0, self.OK, "", compiles=4)
        self.assert_verdict(code, summary, 1, "compiles 4")

    def test_fewer_compiles_than_flips_fail(self):
        code, summary = self.run_script(0, self.OK, "", compiles=1)
        self.assert_verdict(code, summary, 1, "compiles 1")

    def test_a_measured_allocation_fails(self):
        code, summary = self.run_script(0, self.OK, "", compiles=3, report=report_of(allocations=1))
        self.assert_verdict(code, summary, 1, "gpu_allocations 1")

    def test_hitches_fail_and_an_app_failure_is_invalid(self):
        code, summary = self.run_script(1, switch_line(n=2, hitches=2) + "\n", "FAIL: 2 switch(es) with hitches (trace: x)\n")
        self.assert_verdict(code, summary, 1)
        for code_value, stdout, stderr in ((1, "", "FAIL: /b/phosphor exited with a failure\n"), (2, "", "usage: x\n"),
                                           (1, "", "FAIL: no switch record (no SWITCH line in the app output)\n")):
            code, summary = self.run_script(code_value, stdout, stderr)
            self.assert_verdict(code, summary, 3)

    def test_the_no_toggle_control(self):
        message = "FAIL: no switch record (SWITCH n=0: the run toggled nothing; trace: x)\n"
        code, summary = self.run_script(1, switch_line(n=0) + "\n", message, control="no-toggle")
        self.assert_verdict(code, summary, 1)
        self.assertEqual(self.script_argv[-4:-2], ["--material-toggle-every", "0"])
        code, summary = self.run_script(0, self.OK, "", control="no-toggle")  # a run that toggled and passed: the control did not fail
        self.assert_verdict(code, summary, 0)
        code, summary = self.run_script(1, switch_line(n=2, hitches=1) + "\n", "FAIL: 1 switch(es) with hitches (trace: x)\n", control="no-toggle")
        self.assert_verdict(code, summary, 3)
        code, summary = self.run_script(1, "", "FAIL: /b/phosphor exited with a failure\n", control="no-toggle")
        self.assert_verdict(code, summary, 3)


if __name__ == "__main__":
    unittest.main(verbosity=1)
