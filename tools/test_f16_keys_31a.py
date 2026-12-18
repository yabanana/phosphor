#!/usr/bin/env python3
"""F16 ticket 31a: tests of tools/f16_keys/31a.py and of the `omit` / `--frames` mechanics added to tools/f16_check.py (no GPU process:
a fake `capture`, a fake `particle_resim_cli` written by the test, temporary directories).

The capture commands below are typed literals (the ticket's Fixtures and the brief's item 10), not produced by the code under test.
"""
import contextlib
import io
import json
import os
import pathlib
import shutil
import stat
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_check  # noqa: E402

BIN = pathlib.Path("/b/phosphor")
DIR = pathlib.Path("/o/key")

COUNT_KEYS = ["particles-pool@counts", "particles-pool@counts-rt", "particles-pool@counts-async", "particles-pool@counts-transients",
              "particles-pool-late@counts", "particles-pool-late@async-compile"]
SUPPORT_KEYS = ["particles-budget", "particles-budget/bg=1", "particles-budget/n=1048576"]


def literal(scene, *, frames="8", warmup="0", resolution="1280x720", rt="off", pipeline_sync=True, before_capture=(), capture="7"):
    """The capture command of the ticket for a bench-2 scene, typed out; `before_capture` = options the key adds (after --transparency)."""
    argv = [str(BIN), "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", rt, "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", resolution, "--frames", frames,
            "--warmup", warmup, "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing"]
    if pipeline_sync:
        argv.append("--pipeline-sync")
    argv += ["--transparency", "on", *before_capture, "--capture-linear", f"{DIR}/engine.pfm", "--capture-linear-frame", capture,
             "--capture-linear-signal", "hdr", "--export-reference", f"{DIR}/snapshot", "--export-reference-frame", capture,
             "--report", f"{DIR}/report.json"]
    return argv


LITERALS = {
    "particles-pool@counts": literal("particles-pool", frames="600", before_capture=["--particle-capacity", "4096"]),
    "particles-pool@counts-rt": literal("particles-pool", frames="600", rt="on", before_capture=["--particle-capacity", "4096"]),
    "particles-pool@counts-async": literal("particles-pool", frames="600", before_capture=["--particle-capacity", "4096", "--debug-async-compute"]),
    "particles-pool@counts-transients": literal("particles-pool", frames="600",
                                                before_capture=["--particle-capacity", "4096", "--debug-graph-transients"]),
    "particles-pool-late@counts": literal("particles-pool-late", frames="472", warmup="128", before_capture=["--particle-capacity", "4096"]),
    "particles-pool-late@async-compile": literal("particles-pool-late", frames="472", warmup="128", pipeline_sync=False,
                                                 before_capture=["--particle-capacity", "4096"], capture="599"),  # closure attempt 7 (WP EXCL)
    "particles-budget": literal("particles-budget", resolution="1920x1080"),
    "particles-budget/bg=1": literal("particles-budget/bg=1", resolution="1920x1080"),
    "particles-budget/n=1048576": literal("particles-budget/n=1048576", resolution="1920x1080",
                                          before_capture=["--particle-capacity", "1048576"]),
}

OVERFLOW_LOG = ("PIPELINES requests 3 | fallbacks 0 (draws 0)\n"
                "MESHLETS frame 0 | history valid (generation 1, last reset: none) | candidates 0 | ambiguous A 0 B 0 | occluded B 0 | FAIL | overflow: overflow 1 gate 0 (capacity 4); \n"
                "MESHLETS checks 600 | failures 600 | FAIL\nGPU-SCENE checks 600 | failures 0 | PASS\nEXIT 1\n")


def fake_cli(path, seed0, seed1):
    """An executable /bin/sh `particle_resim_cli`: TOTALS of `seed0` for --seed-offset 0 and of `seed1` otherwise.  Each is
    (capacity, alive, spawned, dropped)."""
    def line(values):
        capacity, alive, spawned, dropped = values
        return f"TOTALS steps $STEPS capacity {capacity} alive {alive} spawned {spawned} dropped {dropped} died 7"
    script = ("#!/bin/sh\nSTEPS=0\nSEED=0\nwhile [ $# -gt 0 ]; do\n  case \"$1\" in\n    --steps) STEPS=$2; shift;;\n    --seed-offset) SEED=$2; shift;;\n  esac\n"
              "  shift\ndone\n"
              f"if [ \"$SEED\" = 0 ]; then echo \"STEP 0 x\"; echo \"{line(seed0)}\"; else echo \"{line(seed1)}\"; fi\n")
    path.write_text(script)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-31a-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.binary = self.bin / "phosphor"
        self.binary.write_text("#!/bin/sh\n")
        (self.tmp / "ps.txt").write_text("")
        env = mock.patch.dict(os.environ, {"F16_GPU_LOCK_FILE": str(self.tmp / "gpu.lock"), "F16_GPU_LOCK_PS_FILE": str(self.tmp / "ps.txt"),
                                           "F16_GPU_LOCK_POLL": "0.01"})
        env.start()
        self.addCleanup(env.stop)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def folder(self, report):
        self.counter += 1
        folder = self.tmp / f"key{self.counter}"
        folder.mkdir()
        if report is not None:
            (folder / "report.json").write_text(json.dumps(report))
        return folder

    def evaluate(self, name, report, cli=None):
        if cli is not None:
            fake_cli(self.bin / "particle_resim_cli", *cli)
        spec = self.registry.keys[name]
        return self.registry.kinds[spec["kind"]]({"binary": self.binary, "out": self.tmp}, name, spec, self.folder(report))


def report(**changes):
    particles = {"effective": True, "steps_total": 600, "capacity": 4096, "alive_last": 4000, "spawned_total": 20000, "dropped_total": 100,
                 "deferred_frames_total": 0}
    base = {"particles": particles, "gpu_allocations": 0}
    for key, value in changes.items():
        if key == "gpu_allocations":
            base[key] = value
        else:
            particles[key] = value
    return base


CLI_EQUAL = ((4096, 4000, 20000, 100), (4096, 3999, 20001, 101))  # seed 0 equals the report, seed 1 differs in (alive, dropped)


class Registry(Env):
    def test_the_real_registry_loads_and_the_six_count_keys_are_owned_and_activated_by_31a(self):
        for name in COUNT_KEYS:
            self.assertEqual(self.registry.keys[name]["owner"], "31a", name)
            self.assertEqual(self.registry.keys[name]["module"], "31a", name)
            self.assertIn(name, self.registry.activated)
            self.assertEqual(f16_check.key_state(self.registry, name), "active")
            self.assertEqual(self.registry.keys[name]["controls"], ["seed-plus-one"])
            self.assertTrue(self.registry.keys[name]["gated"])
            self.assertIsNone(self.registry.keys[name]["gate"])
            self.assertIsNone(self.registry.keys[name]["threshold"])
        for name in SUPPORT_KEYS:
            self.assertEqual(self.registry.keys[name]["owner"], "31a", name)
            self.assertEqual(self.registry.keys[name]["kind"], "support")
            self.assertEqual(self.registry.keys[name]["controls"], [])
            self.assertFalse(self.registry.keys[name]["gated"])
            self.assertNotIn(name, self.registry.activated)
        owned = sorted(n for n, s in self.registry.keys.items() if s["owner"] == "31a")
        self.assertEqual(owned, sorted(COUNT_KEYS + SUPPORT_KEYS))
        kinds = {n: self.registry.keys[n]["kind"] for n in COUNT_KEYS}
        self.assertEqual(kinds["particles-pool-late@async-compile"], "particle-counts-held")
        self.assertEqual({k for n, k in kinds.items() if n != "particles-pool-late@async-compile"}, {"particle-counts"})
        self.assertIn("particle-counts", self.registry.kinds)
        self.assertIn("particle-counts-held", self.registry.kinds)

    def test_the_registry_holds_no_number_in_a_31a_key(self):
        for name in COUNT_KEYS + SUPPORT_KEYS:
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)

    def test_the_overflow_and_apple9_keys_are_global_switches_not_keys(self):
        self.assertNotIn("particles-pool@counts-overflow", self.registry.keys)
        self.assertNotIn("particles-pool@counts-apple9", self.registry.keys)


class Commands(Env):
    def test_capture_command_of_each_key_equals_the_typed_literal(self):
        for name, expected in LITERALS.items():
            self.assertEqual(f16_check.capture_command(BIN, self.registry.keys[name], DIR), expected, name)

    def test_the_async_compile_key_has_no_pipeline_sync_and_the_late_count_key_has_it(self):
        async_compile = f16_check.capture_command(BIN, self.registry.keys["particles-pool-late@async-compile"], DIR)
        counts = f16_check.capture_command(BIN, self.registry.keys["particles-pool-late@counts"], DIR)
        self.assertNotIn("--pipeline-sync", async_compile)
        self.assertIn("--pipeline-sync", counts)
        # closure attempt 7 (WP EXCL): the held-frame key captures its last frame (599), in its measured window
        self.assertEqual(async_compile, [("599" if t == "7" else t) for t in counts if t != "--pipeline-sync"])
        self.assertTrue(f16_check.capture_window_measured(async_compile))

    def test_omit_also_applies_to_a_key_without_extras_and_removes_the_values_of_the_option(self):
        spec = dict(self.registry.keys["particles-pool@counts"], extra=[], omit=["--resolution", "--no-ui"])
        command = f16_check.capture_command(BIN, spec, DIR)
        self.assertNotIn("--resolution", command)
        self.assertNotIn("1280x720", command)
        self.assertNotIn("--no-ui", command)
        self.assertIn("--frames", command)
        self.assertEqual(command[command.index("--frames") + 1], "8")
        # an option the command does not have is ignored
        self.assertEqual(f16_check.capture_command(BIN, dict(spec, omit=["--not-there"]), DIR), f16_check.capture_command(BIN, dict(spec, omit=[]), DIR))

    def test_variant_overflow_and_family_apple9_append_their_options(self):
        spec = self.registry.keys["particles-pool@counts"]
        overflow = f16_check.capture_command(BIN, spec, DIR, variant="overflow")
        self.assertEqual(overflow, LITERALS["particles-pool@counts"] + ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"])
        apple = f16_check.capture_command(BIN, spec, DIR, family="apple9")
        self.assertEqual(apple, LITERALS["particles-pool@counts"] + ["--force-family", "apple9"])
        self.assertEqual(f16_check.key_dir(self.tmp, "particles-pool@counts", f16_check.variant_suffix("overflow")).name, "particles-pool@counts@overflow")
        self.assertEqual(f16_check.key_dir(self.tmp, "particles-pool@counts", f16_check.variant_suffix(family="apple9")).name, "particles-pool@counts@apple9")

    def test_omit_that_is_not_a_list_of_option_names_is_a_registry_error(self):
        good = dict(self.registry.keys["particles-pool-late@async-compile"])
        good.pop("module")
        f16_check.validate_key("k", good, "31a", f16_check.THRESHOLDS)  # control: the real key is valid
        for bad in ("--pipeline-sync", ["pipeline-sync"], ["--pipeline-sync", 3], [["--pipeline-sync"]], {"--pipeline-sync": 1}):
            with self.assertRaises(f16_check.RegistryError, msg=repr(bad)):
                f16_check.validate_key("k", dict(good, omit=bad), "31a", f16_check.THRESHOLDS)
        self.assertIn("omit", f16_check.OPTIONAL_FIELDS)


class Frames(Env):
    def check(self, folder_report, frames, variant="overflow"):
        folder = self.tmp / f"cap{self.counter}"
        self.counter += 1
        folder.mkdir()
        (folder / "engine.log").write_text(OVERFLOW_LOG)
        (folder / "report.json").write_text(json.dumps(folder_report))
        spec = self.registry.keys["particles-pool@counts"]
        return f16_check.capture_problems("particles-pool@counts", spec, folder, {"returncode": 1, "passed": False, "failures": []}, variant,
                                          frames=frames)

    def test_the_frames_of_a_command(self):
        self.assertEqual(f16_check.command_frames(LITERALS["particles-pool@counts"]), 600)
        self.assertEqual(f16_check.command_frames(LITERALS["particles-pool-late@counts"]), 472)
        self.assertEqual(f16_check.command_frames(["phosphor", "--bench", "2"]), f16_check.FRAMES)

    def test_a_600_frame_overflow_capture_is_valid_and_one_reporting_8_is_not(self):
        valid = {"transparency": {"pass_present": False, "order_shortfall_frames": 0}, "meshlets": {"overflow_frames": 600}}
        self.assertEqual(self.check(valid, 600), [])
        short = {"transparency": {"pass_present": False, "order_shortfall_frames": 0}, "meshlets": {"overflow_frames": 8}}
        problems = self.check(short, 600)
        self.assertTrue(any("overflow_frames is 8, expected 600" in p for p in problems), problems)
        # the default keeps the 8-frame rule of 04
        self.assertEqual(self.check(short, f16_check.FRAMES), [])
        self.assertTrue(self.check(valid, f16_check.FRAMES))


class Evaluators(Env):
    def test_equal_counts_pass_and_every_differing_count_or_capacity_fails(self):
        result = self.evaluate("particles-pool@counts", report(), cli=CLI_EQUAL)
        self.assertTrue(result["pass"], result)
        for field in ("capacity", "alive_last", "spawned_total", "dropped_total"):
            changed = report(**{field: report()["particles"][field] + 1})
            self.assertFalse(self.evaluate("particles-pool@counts", changed, cli=CLI_EQUAL)["pass"], field)

    def test_the_cli_is_run_for_the_steps_total_of_the_report(self):
        fake = self.bin / "particle_resim_cli"
        fake.write_text("#!/bin/sh\necho \"TOTALS steps $4 capacity 4096 alive 4000 spawned 20000 dropped 100 died 7\"\n")
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
        spec = self.registry.keys["particles-pool@counts"]
        totals, reason = self.registry.kinds["particle-counts"].__globals__["run_cli"]({"binary": self.binary}, spec["scene"], 473, 0)
        self.assertIsNone(reason)
        self.assertEqual(totals["steps"], 473)

    def test_the_seed_plus_one_control_fails_the_gate_only_when_the_cli_differs(self):
        result = self.evaluate("particles-pool@counts", report(), cli=CLI_EQUAL)
        self.assertEqual(result["controls"], {"seed-plus-one": {"fails_gate": True}})
        blind = self.evaluate("particles-pool@counts", report(), cli=((4096, 4000, 20000, 100), (4096, 4000, 20000, 100)))
        self.assertTrue(blind["pass"])
        self.assertEqual(blind["controls"], {"seed-plus-one": {"fails_gate": False}})
        # only (alive, dropped) count: a seed that changes spawned alone is not a discriminating control
        spawned_only = self.evaluate("particles-pool@counts", report(), cli=((4096, 4000, 20000, 100), (4096, 4000, 20001, 100)))
        self.assertEqual(spawned_only["controls"], {"seed-plus-one": {"fails_gate": False}})

    def test_the_held_kind_needs_deferred_frames(self):
        held = "particles-pool-late@async-compile"
        self.assertFalse(self.evaluate(held, report(deferred_frames_total=0), cli=CLI_EQUAL)["pass"])
        self.assertTrue(self.evaluate(held, report(deferred_frames_total=3), cli=CLI_EQUAL)["pass"])
        # the plain kind does not ask for it
        self.assertTrue(self.evaluate("particles-pool-late@counts", report(deferred_frames_total=0), cli=CLI_EQUAL)["pass"])

    def test_a_late_scene_needs_zero_gpu_allocations_and_a_pool_scene_does_not(self):
        late = "particles-pool-late@counts"
        self.assertTrue(self.evaluate(late, report(gpu_allocations=0), cli=CLI_EQUAL)["pass"])
        self.assertFalse(self.evaluate(late, report(gpu_allocations=2), cli=CLI_EQUAL)["pass"])
        missing = report()
        del missing["gpu_allocations"]
        self.assertFalse(self.evaluate(late, missing, cli=CLI_EQUAL)["pass"])
        self.assertTrue(self.evaluate("particles-pool@counts", report(gpu_allocations=2), cli=CLI_EQUAL)["pass"])

    def test_a_missing_report_a_run_without_steps_and_an_unavailable_cli_fail_with_a_reason(self):
        result = self.evaluate("particles-pool@counts", None, cli=CLI_EQUAL)
        self.assertFalse(result["pass"])
        self.assertIn("report.json", result["reason"])
        for bad in (report(steps_total=0), report(effective=False)):
            self.assertFalse(self.evaluate("particles-pool@counts", bad, cli=CLI_EQUAL)["pass"])
        (self.bin / "particle_resim_cli").unlink()
        result = self.evaluate("particles-pool@counts", report())
        self.assertFalse(result["pass"])
        self.assertIn("particle_resim_cli", result["reason"])
        fail = self.bin / "particle_resim_cli"
        fail.write_text("#!/bin/sh\necho oops >&2\nexit 2\n")
        os.chmod(fail, os.stat(fail).st_mode | stat.S_IXUSR)
        result = self.evaluate("particles-pool@counts", report())
        self.assertFalse(result["pass"])
        self.assertIn("exited 2", result["reason"])
        quiet = self.bin / "particle_resim_cli"
        quiet.write_text("#!/bin/sh\necho nothing\n")
        os.chmod(quiet, os.stat(quiet).st_mode | stat.S_IXUSR)
        result = self.evaluate("particles-pool@counts", report())
        self.assertFalse(result["pass"])
        self.assertIn("TOTALS", result["reason"])


class Run(Env):
    """`f16_check --run --variant overflow` on a 31a key, with a fake capture: the overflow check uses the --frames of the command."""

    def main(self, *args, capture):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(f16_check, "capture", capture), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = f16_check.main(["--binary", str(self.binary), *args])
            except SystemExit as exit_:
                code = exit_.code
        self.stdout, self.stderr = stdout.getvalue(), stderr.getvalue()
        return code

    def fake_capture(self, overflow_frames):
        def fake(command, log_path, timeout, expected=0, env=None):
            self.command = list(command)
            folder = pathlib.Path(log_path).parent
            folder.mkdir(parents=True, exist_ok=True)
            pathlib.Path(log_path).write_text(OVERFLOW_LOG)
            payload = report()
            payload["transparency"] = {"pass_present": False, "order_shortfall_frames": 0}  # F16 closure (OIT5): the count of the engine's reports
            payload["meshlets"] = {"overflow_frames": overflow_frames}
            (folder / "report.json").write_text(json.dumps(payload))
            (folder / "engine.pfm").write_bytes(b"x")
            return {"passed": expected == 1, "returncode": 1, "failures": []}
        return fake

    def test_a_forced_overflow_run_of_600_frames_is_valid_and_one_reporting_8_is_invalid(self):
        fake_cli(self.bin / "particle_resim_cli", *CLI_EQUAL)
        out = self.tmp / "out-valid"
        self.assertEqual(self.main("--run", "--variant", "overflow", "--out", str(out), "--only", "particles-pool@counts",
                                   capture=self.fake_capture(600)), 0, self.stderr + self.stdout)
        self.assertEqual(self.command[self.command.index("--frames") + 1], "600")
        self.assertTrue((out / "particles-pool@counts@overflow" / "report.json").is_file())
        self.assertEqual(self.main("--run", "--variant", "overflow", "--out", str(self.tmp / "out-short"), "--only", "particles-pool@counts",
                                   capture=self.fake_capture(8)), 6)


if __name__ == "__main__":
    unittest.main(verbosity=1)
