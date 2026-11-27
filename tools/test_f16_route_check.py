#!/usr/bin/env python3
"""F16 ticket 24 (brief 24b1): tests of tools/f16_route_check.py (stdlib only).  A `fake-renderer` shell script records its argv, prints the
canned log of the invocation, copies the canned report and PFM to the paths after `--report` / `--capture-linear` and exits with the
invocation's code; the backend's `main` runs in process.  No GPU process, no lock, no wrapper through zsh.

Every expected value is typed from the ticket, brief 24's frozen facts or brief 24b1 (never produced by the backend)."""
import contextlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_route_check as backend  # noqa: E402

GLASS, TWIN, MIXED, BACKDROP = "route-glass", "route-twin-blend", "route-mixed", "pyr-checker"
OVERFLOW_TOKENS = "--debug-meshlets 1 --debug-meshlets-corrupt count"
RT_MARK = "@rt"

# The base command of brief 24b1 "Frozen by brief 24" (engine arguments of the ticket; brief 24 "Frozen for brief 24b1").
BASE = ("--scene procedural --bench 2 --material-scenario {S} --render-path visibility --geometry-path mesh --rt off --shadows off "
        "--lighting legacy --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720 "
        "--frames 4 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen "
        "--debug-material-module exact-all --transmission {T}")

# rig -> the runs in order: (run name, material scenario, --transmission, tokens of the run)
RIG_RUNS = {
    "meshlet": [("glass", GLASS, "raster", ""), ("twin", TWIN, "raster", "")],
    "overflow": [("glass-overflow", GLASS, "raster", OVERFLOW_TOKENS), ("twin-overflow", TWIN, "raster", OVERFLOW_TOKENS)],
    "overflow-drawn": [("glass-overflow", GLASS, "raster", OVERFLOW_TOKENS), ("glass", GLASS, "raster", "")],
    "overflow-background": [("backdrop-overflow", BACKDROP, "raster", OVERFLOW_TOKENS), ("backdrop", BACKDROP, "raster", "")],
    "apple9": [("glass-apple9", GLASS, "raster", "--force-family apple9"), ("twin-apple9", TWIN, "raster", "--force-family apple9")],
    "mirror": [("glass-mirror", "route-glass/mirror=1", "raster", ""), ("twin-mirror", "route-twin-blend/mirror=1", "raster", "")],
    "async": [("glass", GLASS, "raster", ""), ("glass-async", GLASS, "raster", "--debug-async-compute")],
    "transients": [("glass", GLASS, "raster", ""), ("glass-transients", GLASS, "raster", "--debug-graph-transients")],
    "mixed": [("mixed", MIXED, "auto", ""), ("glass-auto", GLASS, "auto", "")],
    "rt": [("glass-rt", GLASS, "raster", RT_MARK)],
    "support": [("glass-raster", GLASS, "raster", ""), ("glass-auto", GLASS, "auto", "")],
}
CONTROL_RUNS = [("glass-route-off", GLASS, "raster", "--debug-transmission-route off"), ("twin", TWIN, "raster", "")]

FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
n=0
if [ -f "$here/count.txt" ]; then n="$(cat "$here/count.txt")"; fi
printf '%s\\n' "$@" > "$here/argv$n.txt"
printf '%s' "$((n + 1))" > "$here/count.txt"
cat "$here/log$n.txt"
previous=""
for argument in "$@"; do
    if [ "$previous" = "--report" ] && [ -f "$here/report$n.json" ]; then
        cp "$here/report$n.json" "$argument"
    fi
    if [ "$previous" = "--capture-linear" ] && [ -f "$here/pfm$n.bin" ]; then
        cp "$here/pfm$n.bin" "$argument"
    fi
    previous="$argument"
done
exit "$(cat "$here/exit$n.txt")"
"""

PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
MESHLETS_LINE = "MESHLETS checks 4 | failures 4 | FAIL\n"
ASYNC_PASS = "ASYNC-COMPUTE frames=4 checked=4 mismatches=0 PASS\n"
ASYNC_FAIL = "ASYNC-COMPUTE frames=4 checked=4 mismatches=3 FAIL\n"
TRANSIENTS_PASS = "GRAPH-TRANSIENTS frames=4 checked=4 mismatches=0 heap=1 unaliased=2 aliased=3 PASS\n"
LIGHTING_PASS = "LIGHTING check frame 1 | PASS\nLIGHTING check frame 3 | PASS\n"
LIGHTING_FAIL = "LIGHTING check frame 1 | PASS\nLIGHTING check frame 3 | FAIL\n"

# A tiny PFM (2 x 1, little endian): the header is 12 bytes, the data 24 bytes.
HEADER = b"PF\n2 1\n-1.0\n"
PFM_A = HEADER + bytes(24)
DIFF_AT = len(HEADER) + 5
PFM_B = PFM_A[:DIFF_AT] + b"\x01" + PFM_A[DIFF_AT + 1:]

# The mixed rig's image: 1280 x 720, 17 header bytes, rows bottom first, 1280 x 12 bytes per row (brief 24b1 item 4, RB5).
MIXED_HEADER = b"PF\n1280 720\n-1.0\n"
ROW_BYTES = 1280 * 12
MIXED_A = MIXED_HEADER + bytes(720 * ROW_BYTES)


def mixed_with(*file_rows):
    """MIXED_A with the first byte of each given FILE row (counted after the header, bottom row first) changed."""
    data = bytearray(MIXED_A)
    for row in file_rows:
        data[len(MIXED_HEADER) + row * ROW_BYTES] = 1
    return bytes(data)


# The blended pane's image rows [79, 236) are the file rows 484 ... 640; the image rows [240, 720) are the file rows 0 ... 479.
PANE_ROW, REGION_ROW, TOP_ROW = 500, 100, 700

RASTER_APPROX = "one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale"
AUTO_APPROX = "rt_refraction_one_fresnel_chosen_sample"


def materials_json(transport="raster", approximation=RASTER_APPROX + "; thickness hint", names=("route-glass-pane", "route-glass-slab", "route-glass-sphere"),
                   other_transport=False, features=1):
    materials = []
    for name in names:
        feature = [{"feature": "base_color", "support": "exact", "approximation": "none", "source": "s", "label": "l"}]
        if other_transport:
            feature[0]["transport"] = "raster"
        transmission = {"feature": "transmission", "support": "approximated", "approximation": approximation, "source": "s", "label": "l"}
        if transport is not None:
            transmission["transport"] = transport
        feature += [transmission] * features
        materials.append({"name": name, "features": feature})
    return {"materials": materials}


def invocation(instances=0, materials=0, effective="raster", exit_code=None, log_extra="", pfm=PFM_A, report=True, capabilities=None,
               overflow=False, overflow_frames=4, materials_object=None, pipelines=PIPELINES, exit_line=True):
    """One canned renderer invocation: its log, exit code, report (a dict, or None for no report file) and PFM bytes (or None)."""
    code = (1 if overflow else 0) if exit_code is None else exit_code
    log = log_extra + (MESHLETS_LINE if overflow else "") + pipelines
    if exit_line is True:
        log += f"EXIT {code}\n"
    elif exit_line is not False:
        log += f"EXIT {exit_line}\n"
    document = None
    if report:
        document = {"transparency": {"raster_transport_instances": instances, "raster_transport_materials": materials,
                                     "transmission_effective": effective}}
        if capabilities is not None:
            document["hardware"] = {"effective_capabilities": capabilities}
        if overflow:
            document["meshlets"] = {"overflow_frames": overflow_frames}
        if materials_object is not None:
            document["materials"] = materials_object
    return {"log": log, "exit": code, "report": document, "pfm": pfm}


def met_runs(rig, second_pfm=None):
    """The invocations that meet the gate of each rig (typed from brief 24b1 item 4)."""
    second = PFM_A if second_pfm is None else second_pfm
    if rig == "meshlet" or rig == "mirror":
        return [invocation(3, 3), invocation(0, 0, pfm=second)]
    if rig == "overflow":
        return [invocation(3, 3, overflow=True), invocation(0, 0, overflow=True, pfm=second)]
    if rig == "overflow-drawn":
        return [invocation(3, 3, overflow=True), invocation(3, 3, pfm=second)]
    if rig == "overflow-background":
        return [invocation(0, 0, overflow=True), invocation(0, 0, pfm=second)]
    if rig == "apple9":
        return [invocation(3, 3, capabilities="apple9"), invocation(0, 0, capabilities="Apple9", pfm=second)]
    if rig == "async":
        return [invocation(3, 3), invocation(3, 3, log_extra=ASYNC_PASS, pfm=second)]
    if rig == "transients":
        return [invocation(3, 3), invocation(3, 3, log_extra=TRANSIENTS_PASS, pfm=second)]
    if rig == "mixed":
        return [invocation(1, 1, effective="probes", pfm=MIXED_A), invocation(0, 0, effective="probes", pfm=mixed_with(PANE_ROW))]
    if rig == "rt":
        return [invocation(3, 3, log_extra=LIGHTING_PASS)]
    if rig == "support":
        return [invocation(3, 3, materials_object=materials_json("raster", RASTER_APPROX + "; hint")),
                invocation(0, 0, effective="probes", materials_object=materials_json("probes", AUTO_APPROX + "; hint"))]
    raise AssertionError(rig)


PAIR_RIGS = ("meshlet", "overflow", "overflow-drawn", "overflow-background", "apple9", "mirror", "async", "transients")
# rig -> the (instances, materials) typed for each run of RIG_RUNS (the support rig counts nothing).
COUNTS = {"meshlet": [(3, 3), (0, 0)], "overflow": [(3, 3), (0, 0)], "overflow-drawn": [(3, 3), (3, 3)], "overflow-background": [(0, 0), (0, 0)],
          "apple9": [(3, 3), (0, 0)], "mirror": [(3, 3), (0, 0)], "async": [(3, 3), (3, 3)], "transients": [(3, 3), (3, 3)],
          "mixed": [(1, 1), (0, 0)], "rt": [(3, 3)]}


def expected_argv(binary, outdir, run):
    name, scenario, transmission, tokens = run
    line = BASE.format(S=scenario, T=transmission)
    if tokens == RT_MARK:
        line = line.replace("--rt off --shadows off --lighting legacy", "--rt on --shadows rt --lighting restir")
        tokens = "--debug-lighting 1"
    folder = pathlib.Path(outdir) / name
    return ([str(binary)] + line.split() + tokens.split() +
            ["--capture-linear", str(folder / "engine.pfm"), "--capture-linear-frame", "3", "--capture-linear-signal", "hdr",
             "--report", str(folder / "report.json")])


class RouteCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-route-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cases = 0
        self.stdout = ""

    def run_case(self, rig, invocations, control=None, patched_run=None):
        self.cases += 1
        self.case = self.tmp / f"case{self.cases}"
        self.case.mkdir()
        self.renderer = self.case / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.outdir = self.case / "out"
        for n, item in enumerate(invocations):
            (self.case / f"log{n}.txt").write_text(item["log"])
            (self.case / f"exit{n}.txt").write_text(str(item["exit"]))
            if item["report"] is not None:
                (self.case / f"report{n}.json").write_text(json.dumps(item["report"]))
            if item["pfm"] is not None:
                (self.case / f"pfm{n}.bin").write_bytes(item["pfm"])
        argv = [str(self.renderer), str(self.outdir), rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if patched_run is None:
                code = backend.main(argv)
            else:
                with mock.patch.object(backend.subprocess, "run", patched_run):
                    code = backend.main(argv)
        self.stdout = out.getvalue() + err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.stdout)
        self.assertEqual(self.summary()["exit"], expected)

    def invoked(self):
        count = self.case / "count.txt"
        return int(count.read_text()) if count.exists() else 0

    def recorded_argv(self, n):
        # the fake records "$@", which has no argv[0]: the renderer path is the command's first word
        return [str(self.renderer)] + (self.case / f"argv{n}.txt").read_text().splitlines()

    # --- the commands -------------------------------------------------------------------------------------------------------

    def test_exact_argv_of_every_run_of_every_rig(self):
        for rig, runs in RIG_RUNS.items():
            with self.subTest(rig=rig):
                self.assert_verdict(self.run_case(rig, met_runs(rig)), 0)
                self.assertEqual(self.invoked(), len(runs))
                for n, run in enumerate(runs):
                    self.assertEqual(self.recorded_argv(n), expected_argv(self.renderer, self.outdir, run))
                self.assertEqual([r["name"] for r in self.summary()["runs"]], [run[0] for run in runs])
                self.assertEqual([r["argv"] for r in self.summary()["runs"]],
                                 [expected_argv(self.renderer, self.outdir, run) for run in runs])

    def test_exact_argv_of_the_control(self):
        code = self.run_case("meshlet", [invocation(0, 0), invocation(0, 0, pfm=PFM_B)], control="route-off")
        self.assert_verdict(code, 1)
        self.assertEqual(self.invoked(), 2)
        for n, run in enumerate(CONTROL_RUNS):
            self.assertEqual(self.recorded_argv(n), expected_argv(self.renderer, self.outdir, run))

    def test_a_call_runs_at_most_two_processes_within_the_budget(self):
        for rig in RIG_RUNS:
            with self.subTest(rig=rig):
                self.run_case(rig, met_runs(rig))
                self.assertLessEqual(self.invoked(), 2)
        self.assertEqual(backend.TIMEOUT_SECONDS, 120)
        self.assertLessEqual(2 * backend.TIMEOUT_SECONDS, backend.BUDGET_SECONDS)
        self.assertEqual(backend.BUDGET_SECONDS, 270)

    # --- the gates met -------------------------------------------------------------------------------------------------------

    def test_every_rig_is_met_and_the_summary_has_its_fields(self):
        for rig, runs in RIG_RUNS.items():
            with self.subTest(rig=rig):
                self.assert_verdict(self.run_case(rig, met_runs(rig)), 0)
                summary = self.summary()
                self.assertEqual(summary["rig"], rig)
                self.assertIsNone(summary["control"])
                self.assertEqual(summary["reason"], "")
                self.assertEqual(len(summary["runs"]), len(runs))
                for entry in summary["runs"]:
                    for field in ("name", "argv", "returncode", "instances", "materials", "transmission_effective"):
                        self.assertIn(field, entry)
                for entry, counts in zip(summary["runs"], COUNTS.get(rig, [])):
                    self.assertEqual((entry["instances"], entry["materials"]), counts)

    def test_met_pair_records_one_equal_comparison(self):
        self.assert_verdict(self.run_case("meshlet", met_runs("meshlet")), 0)
        comparisons = self.summary()["comparisons"]
        self.assertEqual(len(comparisons), 1)
        self.assertEqual((comparisons[0]["a"], comparisons[0]["b"]), ("glass", "twin"))
        self.assertTrue(comparisons[0]["equal"])

    # --- the gates failed ----------------------------------------------------------------------------------------------------

    def test_a_differing_byte_fails_every_pair_rig_and_names_the_runs_and_the_offset(self):
        for rig in PAIR_RIGS:
            with self.subTest(rig=rig):
                code = self.run_case(rig, met_runs(rig, second_pfm=PFM_B))
                self.assert_verdict(code, 1)
                reason = self.summary()["reason"]
                self.assertIn(RIG_RUNS[rig][0][0], reason)
                self.assertIn(RIG_RUNS[rig][1][0], reason)
                self.assertIn(f"offset {DIFF_AT}", reason)
                self.assertFalse(self.summary()["comparisons"][0]["equal"])

    def test_a_wrong_count_fails_every_rig(self):
        for rig, expected in COUNTS.items():
            for position in range(len(expected)):
                for field in (0, 1):
                    with self.subTest(rig=rig, run=position, field=field):
                        runs = met_runs(rig)
                        counts = list(expected[position])
                        counts[field] += 1
                        runs[position] = dict(runs[position], report=json.loads(json.dumps(runs[position]["report"])))
                        key = ("raster_transport_instances", "raster_transport_materials")[field]
                        runs[position]["report"]["transparency"][key] = counts[field]
                        self.assert_verdict(self.run_case(rig, runs), 1)

    def test_a_wrong_effective_transmission_fails_mixed_and_rt(self):
        runs = met_runs("mixed")
        runs[1] = invocation(0, 0, effective="raster", pfm=mixed_with(PANE_ROW))
        self.assert_verdict(self.run_case("mixed", runs), 1)
        self.assert_verdict(self.run_case("rt", [invocation(3, 3, effective="probes", log_extra=LIGHTING_PASS)]), 1)

    def test_overflow_background_precondition_reason(self):
        code = self.run_case("overflow-background", met_runs("overflow-background", second_pfm=PFM_B))
        self.assert_verdict(code, 1)
        self.assertIn("precondition: the backdrop differs between its meshlet and forced-overflow captures; "
                      "route-glass@overflow-drawn is not evaluated", self.summary()["reason"])

    # --- route-mixed ---------------------------------------------------------------------------------------------------------

    def mixed_case(self, second_pfm, first_pfm=MIXED_A):
        runs = [invocation(1, 1, effective="probes", pfm=first_pfm), invocation(0, 0, effective="probes", pfm=second_pfm)]
        return self.run_case("mixed", runs)

    def test_mixed_a_difference_below_the_pane_fails(self):
        self.assert_verdict(self.mixed_case(mixed_with(PANE_ROW, REGION_ROW)), 1)
        self.assertFalse(self.summary()["comparisons"][0]["equal"])
        self.assertIn("mixed", self.summary()["reason"])
        self.assertIn("glass-auto", self.summary()["reason"])

    def test_mixed_a_difference_above_row_240_does_not_fail(self):
        self.assert_verdict(self.mixed_case(mixed_with(PANE_ROW, TOP_ROW)), 0)
        self.assertTrue(self.summary()["comparisons"][0]["equal"])

    def test_mixed_equal_rows_in_the_pane_region_fail(self):
        self.assert_verdict(self.mixed_case(mixed_with(TOP_ROW)), 1)
        self.assertIn("the blended pane of route-mixed is not in the image", self.summary()["reason"])
        self.assert_verdict(self.mixed_case(MIXED_A), 1)

    def test_mixed_the_pane_region_rows_are_the_file_rows_484_to_640(self):
        for row, differs in ((483, False), (484, True), (640, True), (641, False)):
            with self.subTest(file_row=row):
                code = self.mixed_case(mixed_with(row))
                self.assert_verdict(code, 0 if differs else 1)

    def test_mixed_the_compared_rows_are_the_file_rows_0_to_479(self):
        for row, fails in ((479, True), (480, False)):
            with self.subTest(file_row=row):
                self.assert_verdict(self.mixed_case(mixed_with(PANE_ROW, row)), 1 if fails else 0)

    def test_mixed_with_another_image_size_is_invalid(self):
        self.assert_verdict(self.mixed_case(PFM_A, first_pfm=PFM_A), 3)

    # --- the probe lines of async / transients ---------------------------------------------------------------------------------

    def test_probe_line_missing_twice_or_failing_is_invalid(self):
        for rig, line, fail in (("async", ASYNC_PASS, ASYNC_FAIL), ("transients", TRANSIENTS_PASS, None)):
            with self.subTest(rig=rig, case="missing"):
                runs = [invocation(3, 3), invocation(3, 3)]
                self.assert_verdict(self.run_case(rig, runs), 3)
            with self.subTest(rig=rig, case="twice"):
                runs = [invocation(3, 3), invocation(3, 3, log_extra=line + line)]
                self.assert_verdict(self.run_case(rig, runs), 3)
            with self.subTest(rig=rig, case="fail"):
                failing = fail if fail is not None else TRANSIENTS_PASS.replace("PASS", "FAIL")
                runs = [invocation(3, 3), invocation(3, 3, log_extra=failing, exit_code=1)]
                self.assert_verdict(self.run_case(rig, runs), 3)

    def test_the_probe_line_on_the_unflagged_run_is_not_required(self):
        runs = [invocation(3, 3), invocation(3, 3, log_extra=ASYNC_PASS)]
        self.assert_verdict(self.run_case("async", runs), 0)

    # --- the rt rig (RB6) ------------------------------------------------------------------------------------------------------

    def test_rt_a_fail_line_with_exit_1_fails_the_gate(self):
        code = self.run_case("rt", [invocation(3, 3, log_extra=LIGHTING_FAIL, exit_code=1)])
        self.assert_verdict(code, 1)
        self.assertIn("frames [3]", self.summary()["reason"])

    def test_rt_no_lighting_line_with_exit_0_fails_the_gate(self):
        self.assert_verdict(self.run_case("rt", [invocation(3, 3)]), 1)

    def test_rt_exit_1_without_a_fail_line_is_invalid(self):
        self.assert_verdict(self.run_case("rt", [invocation(3, 3, log_extra=LIGHTING_PASS, exit_code=1)]), 3)

    def test_rt_a_fail_line_with_exit_0_is_invalid(self):
        self.assert_verdict(self.run_case("rt", [invocation(3, 3, log_extra=LIGHTING_FAIL, exit_code=0)]), 3)

    # --- route-support ---------------------------------------------------------------------------------------------------------

    def support_case(self, raster, auto):
        runs = [invocation(3, 3, materials_object=raster), invocation(0, 0, effective="probes", materials_object=auto)]
        return self.run_case("support", runs)

    def test_support_failures(self):
        good_raster = materials_json("raster", RASTER_APPROX + "; hint")
        good_auto = materials_json("probes", AUTO_APPROX + "; hint")
        cases = {
            "raster transport": (materials_json("probes", RASTER_APPROX + "; hint"), good_auto),
            "auto transport": (good_raster, materials_json("raster", AUTO_APPROX + "; hint")),
            "no transport": (materials_json(None, RASTER_APPROX + "; hint"), good_auto),
            "raster approximation": (materials_json("raster", AUTO_APPROX + "; hint"), good_auto),
            "approximation without the separator": (materials_json("raster", RASTER_APPROX), good_auto),
            "auto approximation": (good_raster, materials_json("probes", RASTER_APPROX + "; hint")),
            "a missing material": (materials_json("raster", RASTER_APPROX + "; hint", names=("route-glass-pane", "route-glass-slab")), good_auto),
            "two transmission entries": (materials_json("raster", RASTER_APPROX + "; hint", features=2), good_auto),
            "a transport on another feature": (materials_json("raster", RASTER_APPROX + "; hint", other_transport=True), good_auto),
        }
        for label, (raster, auto) in cases.items():
            with self.subTest(case=label):
                self.assert_verdict(self.support_case(raster, auto), 1)

    def test_support_without_the_materials_object_fails_the_gate(self):
        self.assert_verdict(self.support_case(None, materials_json("probes", AUTO_APPROX + "; hint")), 1)

    def test_support_names_the_failing_run(self):
        self.support_case(materials_json("probes", RASTER_APPROX + "; hint"), materials_json("probes", AUTO_APPROX + "; hint"))
        self.assertIn("glass-raster", self.summary()["reason"])

    # --- the control route-off -------------------------------------------------------------------------------------------------

    def test_control_unequal_images_and_zero_counts_fail_the_gate(self):
        code = self.run_case("meshlet", [invocation(0, 0), invocation(0, 0, pfm=PFM_B)], control="route-off")
        self.assert_verdict(code, 1)
        self.assertEqual(self.summary()["control"], "route-off")

    def test_control_equal_images_meet_the_gate(self):
        code = self.run_case("meshlet", [invocation(0, 0), invocation(0, 0)], control="route-off")
        self.assert_verdict(code, 0)

    def test_control_with_routed_instances_is_invalid(self):
        self.assert_verdict(self.run_case("meshlet", [invocation(3, 3), invocation(0, 0, pfm=PFM_B)], control="route-off"), 3)
        self.assertEqual(self.invoked(), 1)

    # --- invalid runs ----------------------------------------------------------------------------------------------------------

    def test_signal_is_invalid(self):
        real = subprocess.run

        def killed(*args, **kwargs):
            done = real(*args, **kwargs)  # the fake renderer really runs; only its status is replaced by a signal
            return subprocess.CompletedProcess(done.args, -6)
        code = self.run_case("meshlet", met_runs("meshlet"), patched_run=killed)
        self.assert_verdict(code, 3)
        self.assertEqual(self.summary()["runs"][0]["returncode"], -6)
        self.assertIn("glass", self.summary()["reason"])

    def test_timeout_is_invalid(self):
        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 120)
        code = self.run_case("meshlet", met_runs("meshlet"), patched_run=hung)
        self.assert_verdict(code, 3)
        self.assertIsNone(self.summary()["runs"][0]["returncode"])

    def test_the_timeout_passed_to_every_process_is_120_seconds(self):
        seen = []
        real = subprocess.run

        def spy(*args, **kwargs):
            seen.append(kwargs.get("timeout"))
            return real(*args, **kwargs)
        self.assert_verdict(self.run_case("meshlet", met_runs("meshlet"), patched_run=spy), 0)
        self.assertEqual(seen, [120, 120])

    def test_missing_exit_line_is_invalid(self):
        runs = met_runs("meshlet")
        runs[0] = invocation(3, 3, exit_line=False)
        self.assert_verdict(self.run_case("meshlet", runs), 3)

    def test_exit_line_differing_from_the_return_code_is_invalid(self):
        runs = met_runs("meshlet")
        runs[0] = invocation(3, 3, exit_line=1)
        self.assert_verdict(self.run_case("meshlet", runs), 3)

    def test_an_unexpected_return_code_is_invalid(self):
        runs = met_runs("meshlet")
        runs[0] = invocation(3, 3, exit_code=2)
        self.assert_verdict(self.run_case("meshlet", runs), 3)
        runs[0] = invocation(3, 3, exit_code=1)
        self.assert_verdict(self.run_case("meshlet", runs), 3)

    def test_fallback_draws_are_invalid_in_either_run(self):
        pipelines = "PIPELINES requests 120 | hits 118 | fallbacks 3 (draws 1) | compiled 2\n"
        first = met_runs("meshlet")
        first[0] = invocation(3, 3, pipelines=pipelines)
        self.assert_verdict(self.run_case("meshlet", first), 3)
        second = met_runs("meshlet")
        second[1] = invocation(0, 0, pipelines=pipelines)
        self.assert_verdict(self.run_case("meshlet", second), 3)
        self.assert_verdict(self.run_case("meshlet", [invocation(3, 3, pipelines=""), invocation(0, 0)]), 3)

    def test_missing_report_is_invalid(self):
        runs = met_runs("meshlet")
        runs[0] = invocation(3, 3, report=False)
        self.assert_verdict(self.run_case("meshlet", runs), 3)

    def test_missing_pfm_is_invalid(self):
        runs = met_runs("meshlet")
        runs[1] = invocation(0, 0, pfm=None)
        self.assert_verdict(self.run_case("meshlet", runs), 3)

    def test_apple9_needs_the_effective_capability_in_both_runs(self):
        runs = met_runs("apple9")
        runs[0] = invocation(3, 3, capabilities="apple10")
        self.assert_verdict(self.run_case("apple9", runs), 3)
        runs = met_runs("apple9")
        runs[1] = invocation(0, 0)
        self.assert_verdict(self.run_case("apple9", runs), 3)

    def test_forced_overflow_not_forced_is_invalid(self):
        for rig in ("overflow", "overflow-drawn", "overflow-background"):
            with self.subTest(rig=rig, case="exit 0"):
                runs = met_runs(rig)
                runs[0] = invocation(runs[0]["report"]["transparency"]["raster_transport_instances"], runs[0]["report"]["transparency"]["raster_transport_materials"])
                self.assert_verdict(self.run_case(rig, runs), 3)
            with self.subTest(rig=rig, case="overflow frames"):
                runs = met_runs(rig)
                t = runs[0]["report"]["transparency"]
                runs[0] = invocation(t["raster_transport_instances"], t["raster_transport_materials"], overflow=True, overflow_frames=0)
                self.assert_verdict(self.run_case(rig, runs), 3)

    def test_overflow_exit_1_on_the_unforced_run_is_invalid(self):
        runs = met_runs("overflow-drawn")
        runs[1] = invocation(3, 3, exit_code=1)
        self.assert_verdict(self.run_case("overflow-drawn", runs), 3)

    def test_an_invalid_first_run_starts_no_second_process(self):
        runs = met_runs("meshlet")
        runs[0] = invocation(3, 3, report=False)
        self.assert_verdict(self.run_case("meshlet", runs), 3)
        self.assertEqual(self.invoked(), 1)

    # --- usage -----------------------------------------------------------------------------------------------------------------

    def test_usage_errors_exit_2_without_a_run_or_a_summary(self):
        self.assertEqual(self.run_case("nonsense", []), 2)
        self.assertFalse((self.outdir / "summary.json").exists())
        self.assertEqual(self.run_case("overflow", [], control="route-off"), 2)
        self.assertEqual(self.invoked(), 0)
        self.assertEqual(self.run_case("meshlet", [], control="other"), 2)
        self.assertEqual(self.invoked(), 0)
        self.assertFalse((self.outdir / "summary.json").exists())

    # --- crashes ---------------------------------------------------------------------------------------------------------------

    def test_exception_inside_the_judgment_is_invalid_with_a_summary(self):
        with mock.patch.object(backend, "judge", side_effect=RuntimeError("boom")):
            self.assert_verdict(self.run_case("meshlet", met_runs("meshlet")), 3)
        self.assertIn("RuntimeError: boom", self.summary()["reason"])

    def test_an_unwritable_summary_after_a_met_verdict_is_invalid(self):
        calls = []

        def broken(outdir, summary):
            calls.append(summary["exit"])
            raise PermissionError(13, "Permission denied")
        with mock.patch.object(backend, "write_summary", broken):
            code = self.run_case("meshlet", met_runs("meshlet"))
        self.assertEqual(code, 3, self.stdout)
        self.assertEqual(calls[0], 0)  # the first attempt carried the met verdict; the crash handler then returned 3

    def test_a_renderer_that_cannot_start_is_invalid(self):
        def broken(*args, **kwargs):
            raise PermissionError(13, "Permission denied")
        self.assert_verdict(self.run_case("meshlet", met_runs("meshlet"), patched_run=broken), 3)
        self.assertIn("PermissionError", self.summary()["reason"])

    # --- the wrapper and the registry (static) -----------------------------------------------------------------------------------

    def test_wrapper_text(self):
        text = (REPO / "tools" / "f16_route_check.sh").read_text()
        self.assertTrue(text.startswith("#!/bin/zsh"))
        self.assertIn('exec python3 -I "${0:A:h}/f16_route_check.py" "$@"', text)

    def test_registry_names_the_eleven_rigs(self):
        text = (REPO / "tools" / "f16_keys" / "24.py").read_text()
        # (key, rig, has the control route-off, gated: RB3 case (a), 14a is merged: the five pair keys are report-only)
        keys = (("route-pair", "meshlet", True, False), ("route-pair@overflow", "overflow", False, False),
                ("route-background@overflow", "overflow-background", False, True), ("route-glass@overflow-drawn", "overflow-drawn", False, False),
                ("route-pair@apple9", "apple9", False, False), ("route-pair@mirror", "mirror", False, False),
                ("route-glass@async", "async", False, True), ("route-glass@transients", "transients", False, True),
                ("route-mixed", "mixed", False, True), ("route-glass@rt", "rt", False, True), ("route-support", "support", False, True))
        for key, rig, control, gated in keys:
            line = next(l for l in text.splitlines() if l.strip().startswith(f'"{key}":'))
            self.assertIn(f'"rig": "{rig}"', line)
            self.assertIn('"script": "tools/f16_route_check.sh"', line)
            self.assertIn('"owner": "24"', line)
            self.assertEqual(('"controls": ["route-off"]' in line), control)
            self.assertEqual(('"gated": True' in line), gated)
            self.assertIn(rig, backend.RIGS)


if __name__ == "__main__":
    unittest.main()
