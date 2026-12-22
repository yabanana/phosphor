#!/usr/bin/env python3
"""Tests of tools/decal_check.py against tools/fake_renderer.py: every case passes on its good run, and every row of MUTANTS changes that
run in one way and names the verdict.  No GPU process, no lock."""
import contextlib
import io
import json
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import decal_check  # noqa: E402
import f16_check  # noqa: E402
from fake_renderer import FakeRenderer  # noqa: E402

# typed independently of the table under test
BASE = ("--scene procedural --bench 2 --material-scenario decal-mask-64 --render-path visibility --geometry-path mesh --rt off "
        "--shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --resolution 1280x720 --warmup 32 "
        "--frames 32 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --debug-decals 1")
APPEAR = BASE.replace("decal-mask-64", "decal-mask-appear").replace("--warmup 32 --frames 32", "--warmup 64 --frames 64")
COMMANDS = {
    "decal-mask-64": BASE,
    "decal-mask-64-1080": BASE.replace("--resolution 1280x720", "--resolution 1920x1080"),
    "decal-mask-near": BASE.replace("decal-mask-64", "decal-mask-near"),
    "decal-mask-behind": BASE.replace("decal-mask-64", "decal-mask-behind"),
    "decal-mask-appear": APPEAR,
    "decal-mask-appear-nosync": APPEAR.replace("--frames 64", "--frames 536").replace(" --pipeline-sync", "") + " --no-pipeline-archive",
    "decal-mask-64-apple9": BASE + " --force-family apple9",
    "decal-mask-64-async": BASE + " --debug-async-compute",
    "decal-mask-64-transients": BASE + " --debug-graph-transients",
    "decal-mask-64-temporal": BASE + " --post --upscaler temporal",
    "decal-mask-64-resize": BASE + " --resize-every 20",
    "decal-mask-64-scale": BASE + " --post --upscaler native --render-scale 0.75",
}
CONTROL_TOKENS = " --debug-decals-corrupt mask"

PIPELINES = ("PIPELINES requests 120 | archive hits 118, misses 2, unavailable 0 (miss rate 1.7%) | compiler calls 2 (3.0 ms, max 2.0 ms) | "
             "render-thread compiles 2 (3.0 ms) | fallbacks 0 (draws 0) | failures 0 | reloads 0 (failed 0) | compile retries 0\n")
FALLBACKS = PIPELINES.replace("fallbacks 0 (draws 0)", "fallbacks 3 (draws 2)")


def check_line(frame, kind, outside_band=5, missing=0):
    if kind == "absent":
        return f"DECALS check frame {frame} | absent\n"
    if kind == "FAIL":
        return f"DECALS check frame {frame} | FAIL missing {missing} outside-band {outside_band} band 0 counter 36 nonzero 35\n"
    return f"DECALS check frame {frame} | PASS missing 0 outside-band 0 band 0 counter 36 nonzero 36\n"


class Canned:
    """The good run of a case; a mutant edits it."""

    def __init__(self, case):
        total = {"decal-mask-appear": 128, "decal-mask-appear-nosync": 600}.get(case, 64)
        absent = {"decal-mask-appear": 60, "decal-mask-appear-nosync": 62}.get(case, 0)
        self.kinds = ["absent"] * absent + ["PASS"] * (total - absent)
        self.lines = [check_line(frame, kind) for frame, kind in enumerate(self.kinds)]
        self.status, self.exit_line, self.pipelines = 0, None, PIPELINES
        one = case.removeprefix("decal-mask-") in ("near", "behind", "appear", "appear-nosync")
        self.report = {
            "gpu_allocations": 0,
            "decals": {"effective": True, "count_last": 1 if one else 64, "dropped_last": 0, "rejected_last": 0, "check_failures": 0,
                       "tiles_touched_last": {"decal-mask-near": 3600, "decal-mask-behind": 0}.get(case, 1200),
                       "deferred_frames_total": 2 if case == "decal-mask-appear-nosync" else 0, "checks": total - absent},
            "passes": [{"name": "Scene transforms", "passes": []}, {"name": "Decal tile mask", "passes": []}],
        }
        if case == "decal-mask-64-apple9":
            self.report["hardware"] = {"effective_capabilities": "apple9"}

    def log(self):
        exit_line = self.status if self.exit_line is None else self.exit_line
        return "".join(self.lines) + self.pipelines + f"EXIT {exit_line}\n"


def replace(first, kind, last=None, status=None, **failure):
    """Frames first .. last become lines of `kind`; the report's check count follows."""
    def mutate(run):
        for frame in range(first, (first if last is None else last) + 1):
            run.lines[frame] = check_line(frame, kind, **failure)
            run.kinds[frame] = kind
        run.report["decals"]["checks"] = run.kinds.count("PASS")
        if status is not None:
            run.status = status
    return mutate


def decals(**values):
    return lambda run: run.report["decals"].update(values)


def report(**values):
    return lambda run: run.report.update(values)


def attribute(**values):
    return lambda run: vars(run).update(values)


def drop_line(frame):
    def mutate(run):
        del run.lines[frame]
        run.report["decals"]["checks"] -= 1
    return mutate


def double_line(frame):
    def mutate(run):
        run.lines.insert(frame, run.lines[frame])
        run.report["decals"]["checks"] += 1
    return mutate


NO_PASS = [{"name": "Scene transforms", "passes": []}]
FUSED = [{"name": "Compute group", "passes": ["Scene transforms", "Decal tile mask"]}]
NEAR, BEHIND, APPEARS, NOSYNC = "decal-mask-near", "decal-mask-behind", "decal-mask-appear", "decal-mask-appear-nosync"
MASK, APPLE9 = "decal-mask-64", "decal-mask-64-apple9"

# (name, case, mutation, exit status)
MUTANTS = [
    ("one FAIL line", MASK, replace(10, "FAIL", status=1), 1),
    ("a frame absent", MASK, replace(0, "absent"), 1),
    ("a frame missing", MASK, drop_line(30), 1),
    ("a frame duplicated", MASK, double_line(30), 1),
    ("3599 tiles", NEAR, decals(tiles_touched_last=3599), 1),
    ("one tile behind", BEHIND, decals(tiles_touched_last=1), 1),
    ("no tiles", MASK, decals(tiles_touched_last=0), 1),
    ("63 decals", MASK, decals(count_last=63), 1),
    ("a dropped decal", MASK, decals(dropped_last=1), 1),
    ("a rejected decal", MASK, decals(rejected_last=1), 1),
    ("not effective", MASK, decals(effective=False), 1),
    ("a check not counted", MASK, decals(checks=63), 1),
    ("a check failure", MASK, decals(check_failures=1), 1),
    ("no decals object", MASK, lambda run: run.report.pop("decals"), 1),
    ("a deferred frame", MASK, decals(deferred_frames_total=1), 1),
    ("pass not in the report", MASK, report(passes=NO_PASS), 1),
    ("pass in a fused unit", MASK, report(passes=FUSED), 0),
    *[(f"an allocation, {case}", case, report(gpu_allocations=1), 1)
      for case in (MASK, "decal-mask-64-1080", NEAR, BEHIND, APPLE9, "decal-mask-64-scale", APPEARS, NOSYNC)],
    *[(f"allocations allowed, {case}", case, report(gpu_allocations=2), 0)
      for case in ("decal-mask-64-async", "decal-mask-64-transients", "decal-mask-64-temporal", "decal-mask-64-resize")],
    ("appears one frame early", APPEARS, replace(59, "PASS"), 1),
    ("appears one frame late", APPEARS, replace(60, "absent"), 1),
    ("half the frames", APPEARS, lambda run: run.lines.__delitem__(slice(64, None)) or run.report["decals"].update(checks=4), 1),
    ("cold: nothing deferred", NOSYNC, decals(deferred_frames_total=0), 1),
    ("cold: prefix of 59", NOSYNC, replace(59, "PASS", last=61), 1),
    ("cold: prefix of 400", NOSYNC, replace(62, "absent", last=399), 0),
    ("cold: absent between passes", NOSYNC, replace(100, "absent"), 1),
    ("cold: last frame absent", NOSYNC, replace(599, "absent"), 1),
    ("cold: fallback draws", NOSYNC, attribute(pipelines=FALLBACKS), 0),
    ("return code 2", MASK, attribute(status=2), 3),
    ("signal", MASK, attribute(status=-9, exit_line=0), 3),
    ("EXIT line disagrees", MASK, attribute(exit_line=1), 3),
    ("no EXIT line", MASK, attribute(exit_line=""), 3),
    ("fallback draws", MASK, attribute(pipelines=FALLBACKS), 3),
    ("no pipelines line", MASK, attribute(pipelines=""), 3),
    ("no report", MASK, attribute(report=None), 3),
    ("report is not JSON", MASK, attribute(report="this is not json {"), 3),
    ("apple9 not effective", APPLE9, report(hardware={"effective_capabilities": "apple10"}), 3),
    ("exit 1 without FAIL", MASK, attribute(status=1), 3),
    ("exit 0 with FAIL", MASK, replace(5, "FAIL"), 3),
]


def all_fail(**failure):
    return replace(0, "FAIL", last=63, status=1, **failure)


def some_fail(run):
    all_fail()(run)
    replace(7, "PASS")(run)


# the control discriminates (1) only when every check fails outside the band
CONTROL_MUTANTS = [
    ("every check fails", all_fail(), 1),
    ("nothing outside the band", all_fail(outside_band=0, missing=2), 0),
    ("one check passes", some_fail, 0),
    ("nothing fails", lambda run: None, 0),
    ("no check line", lambda run: run.lines.clear(), 0),
    ("no check line, exit 1", lambda run: run.lines.clear() or setattr(run, "status", 1), 3),
]


class DecalCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="decal-check-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = FakeRenderer(self.tmp)
        self.outdir = self.tmp / "out"

    def run_case(self, case, mutate=lambda run: None, control=None):
        shutil.rmtree(self.outdir, ignore_errors=True)
        canned = Canned(case)
        mutate(canned)
        self.renderer.can(canned.log(), canned.status, canned.report)
        argv = [str(self.renderer.path), str(self.outdir), case] + (["--control", control] if control else [])
        self.output = io.StringIO()
        with contextlib.redirect_stdout(self.output), contextlib.redirect_stderr(self.output):
            return decal_check.main(argv)

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.output.getvalue())
        self.assertEqual(self.summary()["exit"], expected)

    def test_every_case_passes_with_its_command(self):
        self.assertEqual(set(decal_check.CASES), set(COMMANDS))
        for case, line in COMMANDS.items():
            with self.subTest(case=case):
                self.assert_verdict(self.run_case(case), 0)
                self.assertEqual(self.renderer.argv(), line.split() + ["--report", str(self.outdir / "report.json")])

    def test_mutants(self):
        for name, case, mutate, expected in MUTANTS:
            with self.subTest(mutant=name):
                self.assert_verdict(self.run_case(case, mutate), expected)

    def test_control_mutants(self):
        for name, mutate, expected in CONTROL_MUTANTS:
            with self.subTest(mutant=name):
                self.assert_verdict(self.run_case(MASK, mutate, control="mask"), expected)
                self.assertEqual(self.renderer.argv(), (BASE + CONTROL_TOKENS).split() + ["--report", str(self.outdir / "report.json")])

    def test_failure_of_the_tool_is_an_invalid_run(self):
        for where, error in (("subprocess.run", OSError(8, "Exec format error")), ("gate_reasons", RuntimeError("boom"))):
            with self.subTest(where=where), mock.patch(f"decal_check.{where}", side_effect=error):
                self.assert_verdict(self.run_case(MASK), 3)
                self.assertIn(type(error).__name__, self.summary()["reason"])

    def test_timeout_is_an_invalid_run(self):
        expired = decal_check.subprocess.TimeoutExpired("renderer", 1)
        with mock.patch("decal_check.subprocess.run", side_effect=expired):
            self.assert_verdict(self.run_case(MASK), 3)
        self.assertIn("timed out", self.summary()["reason"])

    def test_usage_errors_exit_2_without_a_run(self):
        self.renderer.can("", 0, None)
        for arguments in (["nonsense"], [NEAR, "--control", "mask"], [MASK, "--control", "other"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(decal_check.main([str(self.renderer.path), str(self.outdir), *arguments]), 2)
        self.assertFalse((self.tmp / "argv.txt").exists())
        self.assertFalse(self.outdir.exists())

    def test_every_key_of_the_wrapper_names_a_case(self):
        keys = {name: spec for name, spec in f16_check.load_registry().keys.items() if spec.get("script") == "tools/decal_check.sh"}
        self.assertEqual({name: spec["rig"] for name, spec in keys.items()}, {case: case for case in decal_check.CASES})
        for name, spec in keys.items():
            self.assertEqual(spec["controls"], ["mask"] if name == MASK else [], name)
        wrapper = (REPO / "tools" / "decal_check.sh").read_text()
        self.assertIn('exec python3 -I "${0:A:h}/decal_check.py" "$@"', wrapper)


if __name__ == "__main__":
    unittest.main()
