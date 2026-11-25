#!/usr/bin/env python3
"""F16 ticket 23: tests of tools/f16_pyramid_compare.py (the numpy evaluator of PYR-1), of tools/f16_pyramid_check.py (the backend of the
keys of tools/f16_keys/23.py) and of the registry module.  Needs numpy (ctest runs it through uv, as the F15 list).  The backend's `main`
runs in process against a `fake-renderer` script of a temporary folder (no GPU process, no lock, no wrapper through zsh); the numpy
evaluator is replaced by canned results except in the one end-to-end case, which runs the real `uv` command on CPU only."""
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

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_check  # noqa: E402
import f16_pyramid_check as backend  # noqa: E402
import f16_pyramid_compare as compare  # noqa: E402
import f16_raster_reference as rr  # noqa: E402
from f12_reference import write_pfm  # noqa: E402

FIXTURE = ("--scene procedural --bench 2 --material-scenario pyr-checker --render-path visibility --geometry-path mesh --rt off "
           "--shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native "
           "--resolution 1280x720 --frames 4 --warmup 0 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync "
           "--debug-opaque-pyramid")

# The rigs of the ticket (typed here, not read from the backend): the number of renderer runs of each.
RUN_COUNTS = {"levels": 26, "overflow": 13, "apple9": 25, "rt": 13, "temporal": 15, "f14": 13, "async": 25, "transients": 25}

FAKE_RENDERER = """#!{python} -I
import json, os, pathlib, sys
here = pathlib.Path(__file__).resolve().parent
case = json.loads((here / "case.json").read_text())
argv = sys.argv[1:]
with (here / "argv.jsonl").open("a") as record:
    record.write(json.dumps(argv) + "\\n")

def after(option):
    return argv[argv.index(option) + 1] if option in argv else None

capture, report = after("--capture-linear"), after("--report")
width, height = (int(v) for v in (after("--resolution") or "1280x720").split("x"))
pyramid_on = "--debug-opaque-pyramid" in argv
if capture and pathlib.Path(capture).name != case.get("missing_name"):
    name = pathlib.Path(capture).name
    kind = "reactive" if name.startswith("reactive-") else "opaque" if name.startswith("opaque") else name  # one image per signal
    data = b"capture:" + kind.encode()
    if case.get("repeat_differs") and name == "opaque-repeat.pfm":
        data += b"+"
    if case.get("differ_flag") and case["differ_flag"] in argv:
        data += b"+"
    if case.get("reactive_off_differs") and name == "reactive-off.pfm":
        data += b"+"
    pathlib.Path(capture).write_bytes(data)
if report and not case.get("no_report"):
    levels = max(width, height).bit_length()
    total = sum(max(width >> l, 1) * max(height >> l, 1) * 8 for l in range(levels))
    fields = {{"pyramid_levels": levels, "pyramid_width": width, "pyramid_height": height,
              "pyramid_bytes": total + case.get("bytes_delta", 0), "pyramid_deferred_frames_total": case.get("deferred", 0)}}
    if not pyramid_on:
        fields = {{key: 0 for key in fields}}
        if case.get("off_pyramid_bytes"):
            fields["pyramid_bytes"] = 7
    document = {{"transparency": fields}}
    if "--force-family" in argv:
        document["hardware"] = {{"effective_capabilities": "apple9" if case.get("apple9_effective", True) else "apple10"}}
    if case.get("overflow_frames") is not None:
        document["meshlets"] = {{"overflow_frames": case["overflow_frames"]}}
    pathlib.Path(report).write_text(json.dumps(document))
for line in case.get("extra_log", []):
    print(line)
print(case.get("pipelines", "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2"))
print("EXIT " + str(case.get("exit_line", case.get("exit", 0))))
sys.stdout.flush()
if case.get("abort"):
    os.abort()
sys.exit(case.get("exit", 0))
"""

OVERFLOW_CASE = {"exit": 1, "overflow_frames": 4, "extra_log": ["MESHLETS checks 4 | failures 4 | FAIL"], "exit_line": 1}


def canned_compare(met=True, above=0, texels=230400):
    def run(arm_dir, width, height, timeout):
        return {"resolution": f"{width}x{height}", "threshold": "pyr1", "level0": {"max_ulp": 0, "differing": 0, "met": True},
                "levels": [{"level": 1, "width": width // 2, "height": height // 2, "max_rel": 0.0 if met else 0.25, "above": above,
                            "texels": texels, "met": met}],
                "met": met, "failures": [] if met else ["level 1: largest relative difference 2.5e-01"]}
    return run


# --- images of the compare tests -----------------------------------------------------------------------------------------------
def checker():
    """64 x 36 checker of 4 x 4-pixel cells: 2.0 where x // 4 + y // 4 is even, else 1.0."""
    ys, xs = np.mgrid[0:36, 0:64]
    plane = np.where((xs // 4 + ys // 4) % 2 == 0, 2.0, 1.0).astype(np.float32)
    return np.repeat(plane[:, :, None], 3, axis=2)


def twin_chain(image):
    levels = [rr.source_level(image)]
    h, w = image.shape[:2]
    for lw, lh in rr.level_sizes(w, h)[1:]:
        levels.append(rr.reduce_level(levels[-1], lw, lh))
    return levels


def box_chain(image):
    """25's construction (tools/f16_raster_reference.py selftest S1): level 0 of the twin, then 2 x 2 boxes in float32 stored as half."""
    boxed = [rr.source_level(image)]
    h, w = image.shape[:2]
    for lw, lh in rr.level_sizes(w, h)[1:]:
        prev = boxed[-1].astype(np.float32)
        ys, xs = np.arange(lh) * 2, np.arange(lw) * 2
        sh, sw = prev.shape[:2]
        acc = sum(prev[np.clip(ys + a, 0, sh - 1)][:, np.clip(xs + b, 0, sw - 1)] for a in (0, 1) for b in (0, 1)) * np.float32(0.25)
        boxed.append(acc.astype(np.float16))
    return boxed


def write_arm(folder, opaque, levels):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_pfm(folder / "opaque.pfm", opaque)
    for k, level in enumerate(levels):
        write_pfm(folder / f"level{k}.pfm", level.astype(np.float32))


class TempCase(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-pyramid-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class CompareEvaluator(TempCase):
    def evaluate(self, levels, opaque=None):
        opaque = checker() if opaque is None else opaque
        folder = self.tmp / "arm"
        write_arm(folder, opaque, levels)
        return compare.compare_dir(folder, 64, 36)

    def test_the_twin_chain_is_met_with_zero_distance(self):
        result = self.evaluate(twin_chain(checker()))
        self.assertTrue(result["met"], result["failures"])
        self.assertEqual(result["level0"]["max_ulp"], 0)
        self.assertEqual(result["level0"]["differing"], 0)
        self.assertEqual(len(result["levels"]), 6)
        for row in result["levels"]:
            self.assertEqual(row["max_rel"], 0.0)
            self.assertEqual(row["above"], 0)
        self.assertEqual(result["threshold"], "pyr1")
        self.assertEqual(result["resolution"], "64x36")

    def test_the_box_chain_fails_on_level_1(self):
        result = self.evaluate(box_chain(checker()))
        self.assertFalse(result["met"])
        self.assertGreater(result["levels"][0]["above"], 0)
        self.assertEqual(result["levels"][0]["level"], 1)

    def test_max_rel_equals_the_rows_of_the_cli_of_25(self):
        for name, chain in (("twin", twin_chain(checker())), ("box", box_chain(checker()))):
            with self.subTest(chain=name):
                result = self.evaluate(chain)
                rows = rr.compare_chain(chain, checker())
                for row in result["levels"]:
                    self.assertEqual(row["max_rel"], rows[row["level"]][1])

    def test_the_threshold_is_read_at_call_time(self):
        chain = box_chain(checker())
        largest = max(row["max_rel"] for row in self.evaluate(chain)["levels"])
        self.assertGreater(largest, 0.0)
        gate = f16_check.THRESHOLDS["gates"][compare.THRESHOLD_KEY]
        with mock.patch.dict(gate, {"relative": largest}):
            self.assertTrue(self.evaluate(chain)["met"])
        with mock.patch.dict(gate, {"relative": largest / 2}):
            self.assertFalse(self.evaluate(chain)["met"])

    def test_one_level_0_texel_off_by_one_half_ulp(self):
        chain = twin_chain(checker())
        bits = chain[0].copy().view(np.uint16)
        bits[5, 7, 0] += 1
        chain[0] = bits.view(np.float16)
        result = self.evaluate(chain)
        self.assertFalse(result["level0"]["met"])
        self.assertEqual(result["level0"]["max_ulp"], 1)
        self.assertEqual(result["level0"]["differing"], 1)
        self.assertFalse(result["met"])

    def test_a_level_of_another_size_is_named(self):
        chain = twin_chain(checker())
        chain[2] = np.zeros((5, 5, 3), dtype=np.float16)
        result = self.evaluate(chain)
        self.assertFalse(result["met"])
        self.assertTrue(any("level 2" in failure for failure in result["failures"]), result["failures"])
        row = next(r for r in result["levels"] if r["level"] == 2)
        self.assertFalse(row["met"])
        self.assertIsNone(row["max_rel"])

    def test_a_missing_opaque_capture_exits_2(self):
        folder = self.tmp / "arm"
        write_arm(folder, checker(), twin_chain(checker()))
        (folder / "opaque.pfm").unlink()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(compare.main([str(folder), "64x36"]), 2)
        self.assertIn("opaque.pfm", err.getvalue())

    def test_main_prints_one_json_object_and_exits_0_even_when_not_met(self):
        for name, chain, met in (("twin", twin_chain(checker()), True), ("box", box_chain(checker()), False)):
            with self.subTest(chain=name):
                folder = self.tmp / name
                write_arm(folder, checker(), chain)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(compare.main([str(folder), "64x36"]), 0)
                last = out.getvalue().strip().splitlines()[-1]
                self.assertEqual(json.loads(last)["met"], met)

    def test_ulp_keys(self):
        u16 = np.uint16
        self.assertEqual(int(compare.ulp_distance(u16(0x0000), u16(0x8000))), 0)
        self.assertEqual(int(compare.ulp_distance(u16(0x3C00), u16(0x3C01))), 1)
        self.assertEqual(int(compare.ulp_distance(u16(0x3C00), u16(0xBC00))), 30720)
        self.assertEqual(int(compare.ulp_distance(u16(0x7BFF), u16(0x7C00))), 1)

    def test_the_evaluator_does_not_hold_the_threshold_numbers(self):
        for name in ("f16_pyramid_compare.py", "f16_pyramid_check.py"):
            text = (REPO / "tools" / name).read_text()
            for literal in ("0.0009765625", "0.00006103515625", "6.103515625e-05"):
                self.assertNotIn(literal, text, name)


class RegistryModule(TempCase):
    def load(self):
        folder = self.tmp / "keys"
        folder.mkdir()
        for name in ("04.py", "23.py"):
            shutil.copy(REPO / "tools" / "f16_keys" / name, folder / name)
        return f16_check.load_registry(folder)

    def test_pyr_1_is_active_with_the_eight_keys(self):
        registry = self.load()
        table = f16_check.gate_table(registry)["PYR-1"]
        self.assertTrue(table["active"])
        self.assertEqual(sorted(table["keys"]), sorted(f"pyr-checker@{rig}" for rig in
                                                      ("levels", "overflow", "apple9", "rt", "temporal", "f14", "async", "transients")))
        self.assertIn("pending:PYR-1:23", registry.retired)

    def test_the_control_box_is_on_the_levels_key_only(self):
        registry = self.load()
        for name, spec in registry.keys.items():
            if spec["owner"] == "23" and not name.startswith("pending:"):
                self.assertEqual(spec["controls"], ["box"] if name == "pyr-checker@levels" else [], name)

    def test_thresholds_and_rigs_match_the_backend(self):
        registry = self.load()
        mine = {name: spec for name, spec in registry.keys.items() if spec["owner"] == "23" and not name.startswith("pending:")}
        for name, spec in mine.items():
            self.assertEqual(spec["threshold"], compare.THRESHOLD_KEY, name)
            self.assertEqual(spec["script"], "tools/f16_pyramid_check.sh", name)
            self.assertEqual(spec["kind"], "script", name)
        self.assertEqual({spec["rig"] for spec in mine.values()}, set(backend.RIGS))


class Commands(TempCase):
    BINARY = "BINARY"

    def find(self, rig, arm, capture, control=None):
        commands = backend.rig_commands(self.BINARY, self.tmp, rig, control)
        return next(argv for a, c, argv in commands if (a, c) == (arm, capture))

    def level_tokens(self, folder, k):
        return ["--capture-linear", str(self.tmp / folder / f"level{k}.pfm"), "--capture-linear-frame", "3", "--capture-linear-signal",
                "opaque-pyramid", "--capture-linear-level", str(k), "--report", str(self.tmp / folder / f"report-level{k}.json")]

    def test_the_number_of_runs_of_every_rig(self):
        for rig, count in RUN_COUNTS.items():
            with self.subTest(rig=rig):
                self.assertEqual(len(backend.rig_commands(self.BINARY, self.tmp, rig)), count)
        self.assertEqual(len(backend.rig_commands(self.BINARY, self.tmp, "levels", "box")), 26)

    def test_a_judged_arm_captures_opaque_first_and_last(self):
        commands = backend.rig_commands(self.BINARY, self.tmp, "levels")
        for arm in ("1280x720", "1920x1080"):
            names = [capture for a, capture, _ in commands if a == arm]
            self.assertEqual(names, ["opaque"] + [f"level{k}" for k in range(11)] + ["opaque-repeat"])
        plain = [capture for a, capture, _ in backend.rig_commands(self.BINARY, self.tmp, "apple9") if a == "native"]
        self.assertEqual(plain, [f"level{k}" for k in range(11)] + ["opaque"])
        repeat = self.find("levels", "1280x720", "opaque-repeat")
        self.assertEqual(repeat[repeat.index("--capture-linear") + 1], str(self.tmp / "1280x720" / "opaque-repeat.pfm"))
        self.assertEqual(repeat[repeat.index("--capture-linear-signal") + 1], "opaque")

    def test_levels_1920x1080_level_5(self):
        expected = ([self.BINARY] + FIXTURE.replace("--resolution 1280x720", "--resolution 1920x1080").split() +
                    self.level_tokens("1920x1080", 5))
        self.assertEqual(self.find("levels", "1920x1080", "level5"), expected)

    def test_levels_1280x720_opaque(self):
        expected = ([self.BINARY] + FIXTURE.split() + ["--capture-linear", str(self.tmp / "1280x720" / "opaque.pfm"),
                    "--capture-linear-frame", "3", "--capture-linear-signal", "opaque", "--report",
                    str(self.tmp / "1280x720" / "report-opaque.json")])
        self.assertEqual(self.find("levels", "1280x720", "opaque"), expected)

    def test_apple9_level_0(self):
        expected = [self.BINARY] + (FIXTURE + " --force-family apple9").split() + self.level_tokens("apple9", 0)
        self.assertEqual(self.find("apple9", "apple9", "level0"), expected)

    def test_temporal_reactive_off_has_no_pyramid_flag(self):
        base = FIXTURE.replace("--upscaler native", "--upscaler temporal").replace(" --debug-opaque-pyramid", "")
        expected = [self.BINARY] + base.split() + ["--capture-linear", str(self.tmp / "reactive" / "reactive-off.pfm"),
                    "--capture-linear-frame", "3", "--capture-linear-signal", "reactive", "--report",
                    str(self.tmp / "reactive" / "report-reactive-off.json")]
        self.assertEqual(self.find("temporal", "reactive", "reactive-off"), expected)
        on = self.find("temporal", "reactive", "reactive-on")
        self.assertIn("--debug-opaque-pyramid", on)
        self.assertEqual(on.count("--upscaler"), 1)
        self.assertEqual(on[on.index("--upscaler") + 1], "temporal")

    def test_the_box_control_level_1(self):
        expected = [self.BINARY] + (FIXTURE + " --debug-opaque-pyramid-corrupt box").split() + self.level_tokens("1280x720", 1)
        self.assertEqual(self.find("levels", "1280x720", "level1", "box"), expected)

    def test_overflow_and_rt_tokens(self):
        overflow = self.find("overflow", "overflow", "level0")
        self.assertEqual(overflow[1:1 + len((FIXTURE + " --debug-meshlets 1 --debug-meshlets-corrupt count").split())],
                         (FIXTURE + " --debug-meshlets 1 --debug-meshlets-corrupt count").split())
        rt = self.find("rt", "rt", "level0")
        base = FIXTURE.replace("--rt off --shadows off --lighting legacy", "--rt on --shadows rt --lighting restir").split()
        self.assertEqual(rt[1:1 + len(base)], base)

    def test_wrapper_text(self):
        text = (REPO / "tools" / "f16_pyramid_check.sh").read_text()
        self.assertTrue(text.startswith("#!/bin/zsh"))
        self.assertIn('exec python3 -I "${0:A:h}/f16_pyramid_check.py" "$@"', text)


class BackendVerdicts(TempCase):
    def setUp(self):
        super().setUp()
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER.format(python=sys.executable))
        os.chmod(self.renderer, 0o755)
        self.outdir = self.tmp / "out"
        self.stdout = ""
        self.stderr = ""

    def reset(self):
        shutil.rmtree(self.outdir, ignore_errors=True)
        (self.tmp / "argv.jsonl").unlink(missing_ok=True)

    def run_case(self, rig, case=None, control=None, compare=None, patched_run=None, environment=None):
        (self.tmp / "case.json").write_text(json.dumps(case or {}))
        argv = [str(self.renderer), str(self.outdir), rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        patches = [mock.patch.object(backend, "run_compare", compare or canned_compare())]
        if patched_run is not None:
            patches.append(mock.patch.object(backend.subprocess, "run", patched_run))
        if environment:
            patches.append(mock.patch.dict(os.environ, environment))
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            for patch in patches:
                stack.enter_context(patch)
            code = backend.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.stdout + self.stderr)
        self.assertEqual(self.summary()["exit"], expected)

    def recorded(self):
        path = self.tmp / "argv.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    # --- gate met ------------------------------------------------------------------------------------------------------------
    def case_for(self, rig):
        return OVERFLOW_CASE if rig == "overflow" else {}

    def test_every_rig_is_met_and_runs_exactly_its_commands(self):
        for rig, count in RUN_COUNTS.items():
            with self.subTest(rig=rig):
                self.reset()
                self.assert_verdict(self.run_case(rig, self.case_for(rig)), 0)
                recorded = self.recorded()
                self.assertEqual(len(recorded), count)
                self.assertEqual(recorded, [argv[1:] for _, _, argv in backend.rig_commands(self.renderer, self.outdir, rig)])
                summary = self.summary()
                self.assertEqual(summary["rig"], rig)
                self.assertIsNone(summary["control"])
                self.assertEqual(summary["reason"], "")
                self.assertEqual(len(summary["commands"]), count)
                self.assertIn(f"pyramid rig {rig}: gate met", self.stdout)

    def test_summary_fields(self):
        self.assert_verdict(self.run_case("levels"), 0)
        summary = self.summary()
        for key in ("rig", "control", "exit", "reason", "budget_seconds", "elapsed_seconds", "commands", "arms", "identity",
                    "level1_above_fraction"):
            self.assertIn(key, summary)
        self.assertEqual(summary["budget_seconds"], 280)
        arm = summary["arms"]["1920x1080"]
        self.assertEqual(arm["resolution"], "1920x1080")
        self.assertEqual([r["capture"] for r in arm["runs"]], ["opaque"] + [f"level{k}" for k in range(11)] + ["opaque-repeat"])
        self.assertEqual(summary["identity"]["1920x1080/repeat"], {"equal": True, "differing": []})
        self.assertEqual(arm["report"]["level3"], {"levels": 11, "width": 1920, "height": 1080, "bytes": 22117240,
                                                   "deferred_frames_total": 0})
        self.assertEqual(summary["arms"]["1280x720"]["report"]["opaque"]["bytes"], 9830104)
        self.assertEqual(arm["pyr1"]["threshold"], "pyr1")

    # --- gate failed -----------------------------------------------------------------------------------------------------------
    def test_a_compare_that_is_not_met_fails_the_gate(self):
        code = self.run_case("rt", compare=canned_compare(met=False))
        self.assert_verdict(code, 1)
        self.assertIn("PYR-1 not met", self.summary()["reason"])
        self.assertIn("pyramid rig rt: gate failed", self.stdout)

    def test_a_wrong_pyramid_bytes_fails_the_gate(self):
        self.assert_verdict(self.run_case("rt", {"bytes_delta": 8}), 1)
        self.assertIn("pyramid fields", self.summary()["reason"])

    def test_deferred_frames_fail_the_gate(self):
        self.assert_verdict(self.run_case("rt", {"deferred": 2}), 1)

    def test_apple9_differing_from_native_fails_the_gate(self):
        code = self.run_case("apple9", {"differ_flag": "--force-family"})
        self.assert_verdict(code, 1)
        self.assertFalse(self.summary()["identity"]["apple9/native"]["equal"])
        self.assertEqual(len(self.summary()["identity"]["apple9/native"]["differing"]), 12)

    def test_the_reactive_off_report_with_pyramid_bytes_fails_the_gate(self):
        self.assert_verdict(self.run_case("temporal", {"off_pyramid_bytes": True}), 1)
        self.assertIn("without --debug-opaque-pyramid", self.summary()["reason"])

    def test_a_reactive_mask_that_changes_with_the_flag_fails_the_gate(self):
        self.assert_verdict(self.run_case("temporal", {"reactive_off_differs": True}), 1)
        self.assertFalse(self.summary()["identity"]["reactive-on/reactive-off"]["equal"])

    def test_the_box_control_with_a_compare_that_is_not_met_fails_and_records_the_fraction(self):
        code = self.run_case("levels", control="box", compare=canned_compare(met=False, above=100, texels=1000))
        self.assert_verdict(code, 1)
        summary = self.summary()
        self.assertEqual(summary["control"], "box")
        self.assertEqual(summary["level1_above_fraction"], {"1280x720": 0.1, "1920x1080": 0.1})
        self.assertTrue(all("--debug-opaque-pyramid-corrupt" in argv for argv in self.recorded()))

    def test_the_box_control_with_a_compare_that_is_met_is_met(self):
        self.assert_verdict(self.run_case("levels", control="box"), 0)

    # --- invalid runs ----------------------------------------------------------------------------------------------------------
    def test_a_signal_is_invalid(self):
        self.assert_verdict(self.run_case("rt", {"abort": True}), 3)
        self.assertIn("-6", self.summary()["reason"])

    def test_an_exit_line_that_disagrees_is_invalid(self):
        self.assert_verdict(self.run_case("rt", {"exit": 0, "exit_line": 1}), 3)

    def test_fallback_draws_are_invalid(self):
        pipelines = "PIPELINES requests 120 | hits 118 | fallbacks 3 (draws 2) | compiled 2"
        self.assert_verdict(self.run_case("rt", {"pipelines": pipelines}), 3)

    def test_a_missing_capture_is_invalid(self):
        self.assert_verdict(self.run_case("rt", {"missing_name": "level3.pfm"}), 3)
        self.assertIn("level3.pfm", self.summary()["reason"])

    def test_no_report_is_invalid(self):
        self.assert_verdict(self.run_case("rt", {"no_report": True}), 3)

    def test_apple9_must_be_effective(self):
        self.assert_verdict(self.run_case("apple9", {"apple9_effective": False}), 3)

    def test_the_overflow_rig_exits_1_by_design(self):
        self.assert_verdict(self.run_case("overflow", OVERFLOW_CASE), 0)
        self.reset()
        self.assert_verdict(self.run_case("overflow", dict(OVERFLOW_CASE, overflow_frames=0)), 3)

    def test_exit_1_outside_the_overflow_rig_is_invalid(self):
        self.assert_verdict(self.run_case("rt", {"exit": 1, "exit_line": 1}), 3)

    def test_a_compare_that_exits_2_is_invalid(self):
        def failing(arm_dir, width, height, timeout):
            raise backend.CompareFailed("the evaluator exited 2")
        self.assert_verdict(self.run_case("rt", compare=failing), 3)
        self.assertIn("exited 2", self.summary()["reason"])

    def test_the_budget_stops_before_any_run(self):
        code = self.run_case("rt", environment={backend.BUDGET_VARIABLE: "19"})
        self.assert_verdict(code, 3)
        self.assertEqual(self.recorded(), [])
        self.assertIn("budget", self.summary()["reason"])
        self.assertEqual(self.summary()["budget_seconds"], 19)

    # --- crashes (a crash of the backend is an invalid run, never a failed gate) ---------------------------------------------------
    def test_a_renderer_that_cannot_start_is_invalid_for_the_gate_run_and_the_control(self):
        def broken(*args, **kwargs):
            raise PermissionError(13, "Permission denied")
        for rig, control in (("levels", None), ("levels", "box")):
            with self.subTest(control=control):
                self.reset()
                code = self.run_case(rig, control=control, patched_run=broken)
                self.assert_verdict(code, 3)
                self.assertIn("PermissionError", self.summary()["reason"])
                self.assertEqual(self.summary()["control"], control)
                self.assertIn("backend crashed", self.stderr)
                self.assertNotIn("Traceback", self.stderr)

    def test_oserror_is_invalid(self):
        def broken(*args, **kwargs):
            raise OSError(8, "Exec format error")
        self.assert_verdict(self.run_case("rt", patched_run=broken), 3)
        self.assertIn("OSError", self.summary()["reason"])

    def test_a_timeout_is_invalid(self):
        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 60)
        self.assert_verdict(self.run_case("rt", patched_run=hung), 3)
        self.assertIn("timed out", self.summary()["reason"])

    def test_an_exception_of_the_compare_is_invalid(self):
        def broken(arm_dir, width, height, timeout):
            raise ValueError("boom")
        self.assert_verdict(self.run_case("rt", compare=broken), 3)
        self.assertIn("ValueError: boom", self.summary()["reason"])
        self.assertTrue(len(self.summary()["arms"]["rt"]["runs"]) == 13)  # the arms gathered so far

    def test_a_summary_that_cannot_be_written_still_returns_3(self):
        with mock.patch.object(backend, "write_summary", side_effect=OSError("read-only")):
            code = self.run_case("rt", {"abort": True})
        self.assertEqual(code, 3)
        self.assertIn("cannot write summary.json", self.stderr)

    def test_a_summary_that_cannot_be_written_after_a_met_verdict_returns_3(self):
        with mock.patch.object(backend, "write_summary", side_effect=OSError("read-only")):
            code = self.run_case("rt")
        self.assertEqual(code, 3, self.stdout + self.stderr)
        self.assertIn("cannot write summary.json", self.stderr)

    def test_a_summary_that_cannot_be_written_after_a_failed_control_returns_3(self):
        with mock.patch.object(backend, "write_summary", side_effect=OSError("read-only")):
            code = self.run_case("levels", control="box", compare=canned_compare(met=False, above=100, texels=1000))
        self.assertEqual(code, 3, self.stdout + self.stderr)
        self.assertIn("cannot write summary.json", self.stderr)

    # --- cross-process determinism of the opaque capture (a precondition, verdict 3) ----------------------------------------------
    def test_identical_repeats_leave_the_verdict_to_the_levels(self):
        self.assert_verdict(self.run_case("rt", compare=canned_compare(met=False)), 1)
        self.assertEqual(self.summary()["identity"]["rt/repeat"], {"equal": True, "differing": []})

    def test_a_repeat_that_differs_is_invalid_before_any_level_comparison(self):
        calls = []

        def counting(arm_dir, width, height, timeout):
            calls.append(arm_dir)
            return canned_compare()(arm_dir, width, height, timeout)
        code = self.run_case("rt", {"repeat_differs": True}, compare=counting)
        self.assert_verdict(code, 3)
        self.assertEqual(calls, [])
        self.assertIn("arm rt: the opaque capture is not reproducible across processes", self.summary()["reason"])
        self.assertFalse(self.summary()["identity"]["rt/repeat"]["equal"])
        self.assertEqual(self.summary()["identity"]["rt/repeat"]["differing"], ["opaque.pfm", "opaque-repeat.pfm"])

    def test_the_process_count_per_arm_is_levels_plus_two(self):
        self.assert_verdict(self.run_case("levels"), 0)
        for arm, levels in (("1280x720", 11), ("1920x1080", 11)):
            self.assertEqual(len(self.summary()["arms"][arm]["runs"]), levels + 2)
        self.reset()
        self.assert_verdict(self.run_case("apple9"), 0)
        self.assertEqual(len(self.summary()["arms"]["apple9"]["runs"]), 13)
        self.assertEqual(len(self.summary()["arms"]["native"]["runs"]), 12)

    # --- usage -----------------------------------------------------------------------------------------------------------------
    def test_usage_errors_exit_2_without_a_run_or_a_summary(self):
        self.assertEqual(self.run_case("nonsense"), 2)
        self.assertEqual(self.run_case("rt", control="box"), 2)
        self.assertEqual(self.run_case("levels", control="other"), 2)
        self.assertEqual(self.run_case("levels", environment={backend.BUDGET_VARIABLE: "abc"}), 2)
        self.assertEqual(self.run_case("levels", environment={backend.BUDGET_VARIABLE: "0"}), 2)
        self.assertEqual(self.recorded(), [])
        self.assertFalse((self.outdir / "summary.json").exists())


class EndToEnd(TempCase):
    def test_the_real_uv_compare_of_the_twin_chain_is_met(self):
        self.assertIsNotNone(shutil.which("uv"), "uv is needed for the evaluator subprocess")
        folder = self.tmp / "arm"
        write_arm(folder, checker(), twin_chain(checker()))
        result = backend.run_compare(folder, 64, 36, 120)
        self.assertTrue(result["met"], result["failures"])
        self.assertTrue((folder / "compare.json").is_file())


if __name__ == "__main__":
    unittest.main()
