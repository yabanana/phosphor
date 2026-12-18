#!/usr/bin/env python3
"""F16 ticket 42 (runner side, brief 42b): tests of the clip group `decal` (tools/f16_clip_check.py), its seed blocks and the key
`clip-decal` (tools/f16_keys/42.py).  No GPU process: a fake capture that writes synthetic PFM frames, logs and reports shaped on the
engine forms the brief cites (the log line of src/app/engine_f16_decals.cpp:59, the `PIPELINES ...` line of
src/pipeline/pipeline_registry.cpp:24-26, the `decals` object of src/diagnostics/bench_report.cpp:252-261).  Every expected value is typed
from the brief or from a cited engine form, never produced by the code under test; the fake's `gpu_allocations` values are shaped on
F15's magnitudes (77 / 80 / 82), never an expected engine value.
"""
import contextlib
import importlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f13_f14_check  # noqa: E402
import f16_check  # noqa: E402
import f16_clip_check  # noqa: E402
import temporal_light_metrics  # noqa: E402

KEY_PATH = REPO / "tools" / "f16_keys" / "42.py"
CLIP_PATH = REPO / "tools" / "f16_clip_check.py"
HISTORY_KEY = "PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY"
HISTORY_LINE = "Decals: the history key of ticket 42 is on (PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1)"
ROI_NAMES = ["R_far", "R_path", "R_wall"]
SHARED = ("decal-custom", "decal-stale", "decal-custom-key", "decal-stale-key")
INFORMATION = ("decal-raw", "decal-after-guides")
UNLIT = "decal-clip-unlit-temporal"
CASE_ORDER = ["decal-custom", "decal-stale", "decal-custom-key", "decal-stale-key", "decal-raw", "decal-after-guides", UNLIT, "decal-attached"]
REGISTRATION = "CLIP_GROUPS.update(decal_groups(decal_seed_count(os.environ.get(DECAL_SEEDS_VARIABLE)) or DECAL_SEED_COUNTS[0]))"
SECTION_HEADER = "# --- clip group decal (F16 ticket 42, runner side: brief 42b) ---"

W, H, FRAMES, APPEAR, DISAPPEAR = 160, 90, 24, 6, 18


def load_key():
    spec = importlib.util.spec_from_file_location("f16_keys_42", KEY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_groups():
    return f16_clip_check.decal_groups(seeds=4, block=2, width=W, height=H, frames=FRAMES, appear=APPEAR, disappear=DISAPPEAR)


# --- synthetic scene (brief 42b item 4 (c)) ----------------------------------------------------------------------------------------
def scene(decal_frame=None):
    image = np.full((H, W, 3), 0.2)
    image[49:69, :, :] = 0.4           # R_path's rows
    image[38:45, 45:52, :] = 0.3       # R_far
    image[28:39, 59:104, :] = 0.25     # R_wall
    if decal_frame is not None and APPEAR <= decal_frame < DISAPPEAR:
        x0 = 46 + 3 * (decal_frame - APPEAR)
        image[51:67, x0:x0 + 12, :] = (0.9, 0.1, 0.1)
    return image


def frame_image(kind, frame, sign=1, amplitude=0.001):
    if kind == "clean":
        return scene(frame)
    if kind == "stale":  # the decal of frame f - 1 on frames 7-17, none on 6 and 18-23
        return scene(frame - 1 if 7 <= frame <= 17 else None)
    if kind == "static":
        return scene(None)
    if kind == "noise":
        pattern = np.where((np.add.outer(np.arange(H), np.arange(W)) + frame) % 2 == 0, 1.0, -1.0)
        return scene(frame) + sign * amplitude * pattern[:, :, None]
    raise ValueError(kind)


def write_pfm(path, image):
    """Little-endian RGB float32 PFM, rows bottom-up (tools/test_f16_clip_check.py:38-41)."""
    height, width = image.shape[:2]
    pathlib.Path(path).write_bytes(f"PF\n{width} {height}\n-1.0\n".encode() + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes())


def write_clip(folder, kind, frames=FRAMES, sign=1, amplitude=0.001):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for frame in range(frames):
        write_pfm(folder / f"frame-{frame:06d}.pfm", frame_image(kind, frame, sign, amplitude))


def column_zero_imports(text):
    return sorted(line.split()[1] for line in text.splitlines() if line.startswith(("import ", "from ")))


def last_line_before_main(text):
    lines = text.splitlines()
    index = lines.index('if __name__ == "__main__":')
    while not lines[index - 1].strip():
        index -= 1
    return lines[index - 1]


# --- the fake capture and the environment -----------------------------------------------------------------------------------------
class FakeCapture:
    """Patched over f16_clip_check.capture(command, log, timeout, env=None): writes the frames, the log and the report of one run."""

    def __init__(self, content=None):
        self.calls = []                   # (case name, command, value of the history-key variable)
        self.content = content or {}      # case name -> frame kind

    def __call__(self, command, log, timeout, env=None):
        def option(name):
            return command[command.index(name) + 1]
        folder, report = pathlib.Path(option("--capture-linear-sequence")), pathlib.Path(option("--report"))
        case, seed = report.parent.name, int(option("--lighting-seed"))
        corrupt = option("--debug-decals-corrupt") if "--debug-decals-corrupt" in command else None
        keyed = (env or {}).get(HISTORY_KEY)
        self.calls.append((case, list(command), keyed))
        kind = self.content.get(case) or ("noise" if seed >= 1000 else "stale" if corrupt == "stale" else "static" if corrupt == "after-guides" else "clean")
        write_clip(folder, kind, sign=1 if seed % 2 == 0 else -1)
        lines = []
        if keyed == "1":
            lines.append(f"[INFO] [2026-11-27 12:00:00] src/app/engine_f16_decals.cpp:59: {HISTORY_LINE}")
        lines.append("PIPELINES requests 3 | archive hits 3, misses 0, unavailable 0 (miss rate 0.0%) | compiler calls 0 (0.0 ms, max 0.0 ms) | "
                     "render-thread compiles 0 (0.0 ms) | fallbacks 0 (draws 0) | failures 0 | reloads 0 (failed 0) | compile retries 0")
        lines.append("EXIT 0")
        pathlib.Path(log).write_text("\n".join(lines) + "\n")
        allocations = 80 if seed >= 1000 else 15 if case == UNLIT else 77 if case == "decal-raw" else 82
        decals = {"present": True, "requested": True, "effective": True, "inactive_reason": "", "support": "", "approximation": "",
                  "count_last": 0, "tiles_touched_last": 0, "dropped_last": 0, "rejected_last": 0, "deferred_frames_total": 0,
                  "unapplied_overflow_frames_total": 0, "checks": 0, "check_failures": 0}
        report.write_text(json.dumps({"gpu_allocations": allocations, "decals": decals}))
        return {"passed": True, "failures": []}


def clean_environment(tmp):
    """The process environment without any renderer switch or seed-count variable, and the lock / ps-file variables of 04's test."""
    (tmp / "ps.txt").write_text("")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PHOSPHOR_DIAGNOSTIC_", "PHOSPHOR_METALFX_")) and k != "F16_CLIP_DECAL_SEEDS"}
    env.update({"F16_GPU_LOCK_FILE": str(tmp / "gpu.lock"), "F16_GPU_LOCK_PS_FILE": str(tmp / "ps.txt"), "F16_GPU_LOCK_POLL": "0.01"})
    return mock.patch.dict(os.environ, env, clear=True)


def invoke(out, binary, fake, groups, *args):
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(f16_clip_check, "capture", fake), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            code = f16_clip_check.main(["--binary", str(binary), "--out", str(out), *args], groups=groups)
        except SystemExit as exit_:
            code = exit_.code
    return code, stdout.getvalue(), stderr.getvalue()


def produce(out, binary, fake, groups):
    """The three invocations of the orchestrator procedure on ONE out: block 0, block 1, then `decal`."""
    return [invoke(out, binary, fake, groups, "--run", "--only", name)[0] for name in ("decal-seeds-0", "decal-seeds-1", "decal")]


def lit(binary, folder, denoise, seed, extra=()):
    """The frozen lit command of brief 42 (tests/test_decal_probe.cpp:271-293 builders), `--offscreen` last."""
    return [binary, "--scene", "procedural", "--bench", "2", "--material-scenario", "decal-clip", "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--reflections", "rt",
            "--ao", "rtao", "--lighting-denoise", denoise, "--atmosphere", "on", "--fog", "on", "--clouds", "on", "--post",
            "--upscaler", "native", "--resolution", "1280x720", "--frames", "240", "--warmup", "0", "--fixed-timestep",
            "--lighting-seed", seed, "--no-ui", "--no-vsync", "--no-gpu-timing", "--debug-lighting", "1", "--pipeline-sync",
            "--capture-linear-sequence", f"{folder}/linear", "--capture-linear-signal", "hdr", "--report", f"{folder}/report.json",
            *extra, "--offscreen"]


def unlit(binary, folder):
    return [binary, "--scene", "procedural", "--bench", "2", "--material-scenario", "decal-clip", "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "temporal", "--resolution", "1280x720", "--frames", "240",
            "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync",
            "--capture-linear-sequence", f"{folder}/linear", "--capture-linear-signal", "hdr", "--report", f"{folder}/report.json",
            "--offscreen"]


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = clean_environment(self.tmp)
        env.start()
        self.addCleanup(env.stop)
        self.binary = self.tmp / "phosphor"
        self.binary.write_text("#!/bin/sh\n")


class Static(Tmp):
    """Item 4 (a): ROIs, registry entries, configuration, commands."""

    def test_the_rois_at_1280x720_and_160x90(self):
        self.assertEqual(f16_clip_check.decal_rois(1280, 720),
                         {"R_path": [384, 422, 510, 100], "R_far": [343, 288, 87, 87], "R_wall": [455, 222, 377, 94]})
        self.assertEqual(f16_clip_check.decal_rois(160, 90),
                         {"R_path": [44, 49, 72, 20], "R_far": [45, 38, 7, 7], "R_wall": [59, 28, 45, 11]})

    def test_the_rois_follow_the_swept_footprint_and_refuse_a_tiny_image(self):
        with mock.patch.object(f16_clip_check, "DECAL_SWEEP_X", (-1.5, 2.0)):  # control: another sweep must change R_path
            self.assertNotEqual(f16_clip_check.decal_rois(1280, 720)["R_path"][2], 510)
        with self.assertRaises(ValueError):
            f16_clip_check.decal_rois(32, 18)

    def test_the_registered_entries(self):
        groups = f16_clip_check.CLIP_GROUPS
        self.assertEqual(sorted(k for k in groups if k.startswith("decal")), ["decal", "decal-seeds-0", "decal-seeds-1"])
        decal = groups["decal"]
        self.assertEqual((decal.name, decal.owner, decal.control, decal.candidates, decal.negative_delay, decal.control_seeds, decal.seeds, decal.frames),
                         ("decal", "42", "control", ("decal-custom",), 1, 16, (), 240))
        for block, first in (("decal-seeds-0", 0), ("decal-seeds-1", 8)):
            entry = groups[block]
            self.assertEqual((entry.name, entry.owner, entry.control, entry.candidates, entry.control_seeds, entry.frames),
                             ("decal", "42", "control", (), 8, 240))
            self.assertEqual(entry.seeds, tuple(f"decal-control-{k}" for k in range(first, first + 8)))

    def test_the_factories_refuse_bad_arguments(self):
        for call in (lambda: f16_clip_check.decal_seed_group(1, 2), lambda: f16_clip_check.decal_seed_group(0, 3),
                     lambda: f16_clip_check.decal_groups(seeds=16, block=6), lambda: f16_clip_check.decal_group(seeds=3),
                     lambda: f16_clip_check.decal_group(appear=180)):
            with self.assertRaises(ValueError):
                call()

    def test_the_configuration_of_every_entry(self):
        for name in ("decal", "decal-seeds-0", "decal-seeds-1"):
            config = f16_clip_check.CLIP_GROUPS[name].config()
            self.assertIs(config["linear"], True)
            self.assertIs(config["frozen_before_run"], True)
            self.assertEqual([r["name"] for r in config["rois"]], ["R_path", "R_far", "R_wall"])
            self.assertEqual([r["xywh"] for r in config["rois"]], [[384, 422, 510, 100], [343, 288, 87, 87], [455, 222, 377, 94]])
            self.assertEqual([r["scale"] for r in config["rois"]], [1.0, 1.0, 1.0])
            self.assertEqual([r["ghost_metric"] for r in config["rois"]], ["error-change"] * 3)
            self.assertEqual([r["require_change"] for r in config["rois"]], [True, False, False])
            for roi in config["rois"]:
                for field in f16_clip_check.THRESHOLD_FIELDS:
                    self.assertEqual(roi["thresholds"][field], f13_f14_check.THRESHOLDS[field])
            self.assertEqual(config["events"], [{"name": "appear-60", "frame": 60, "window": 16, "stable_frames": 2},
                                                {"name": "disappear-180", "frame": 180, "window": 16, "stable_frames": 2}])

    def test_the_commands_of_the_decal_entry(self):
        out = self.tmp / "o"
        cases = f16_clip_check.CLIP_GROUPS["decal"].cases(out, "/b/phosphor")
        self.assertEqual([c["name"] for c in cases], CASE_ORDER)
        keyed = {"decal-custom-key", "decal-stale-key"}
        for case in cases:
            folder = f"{out}/decal/{case['name']}"
            self.assertEqual(case["folder"], folder)
            self.assertEqual(case["env"], {HISTORY_KEY: "1"} if case["name"] in keyed else {})
        by_name = {c["name"]: c["command"] for c in cases}
        folder = lambda name: f"{out}/decal/{name}"  # noqa: E731
        self.assertEqual(by_name["decal-custom"], lit("/b/phosphor", folder("decal-custom"), "custom", "1"))
        self.assertEqual(by_name["decal-stale"], lit("/b/phosphor", folder("decal-stale"), "custom", "1", ("--debug-decals-corrupt", "stale")))
        self.assertEqual(by_name["decal-custom-key"], lit("/b/phosphor", folder("decal-custom-key"), "custom", "1"))
        self.assertEqual(by_name["decal-stale-key"], lit("/b/phosphor", folder("decal-stale-key"), "custom", "1", ("--debug-decals-corrupt", "stale")))
        self.assertEqual(by_name["decal-raw"], lit("/b/phosphor", folder("decal-raw"), "off", "1"))
        self.assertEqual(by_name["decal-after-guides"], lit("/b/phosphor", folder("decal-after-guides"), "custom", "1",
                                                            ("--debug-decals-corrupt", "after-guides")))
        self.assertEqual(by_name[UNLIT], unlit("/b/phosphor", folder(UNLIT)))

    def test_the_commands_of_the_seed_blocks(self):
        out = self.tmp / "o"
        seen = []
        for block, first in (("decal-seeds-0", 0), ("decal-seeds-1", 8)):
            cases = f16_clip_check.CLIP_GROUPS[block].cases(out, "/b/phosphor")
            self.assertEqual([c["name"] for c in cases], [f"decal-control-{k}" for k in range(first, first + 8)])
            for case in cases:
                self.assertEqual((case["env"], case["folder"]), ({}, f"{out}/decal/{case['name']}"))
            seen += cases
        self.assertEqual(seen[0]["command"], lit("/b/phosphor", f"{out}/decal/decal-control-0", "off", "1000", ("--reflection-samples", "8")))
        self.assertEqual(seen[15]["command"], lit("/b/phosphor", f"{out}/decal/decal-control-15", "off", "1015", ("--reflection-samples", "8")))


class Environment(Tmp):
    """Item 4 (b): the seed count variable and the refused renderer switches."""

    def test_the_seed_count_parser(self):
        parsed = [f16_clip_check.decal_seed_count(v) for v in (None, "", "16", "32", "64", "17", "8", "sixteen")]
        self.assertEqual(parsed, [16, 16, 16, 32, 64, None, None, None])

    def test_the_environment_problems(self):
        problems = f16_clip_check.decal_environment_problems({"PHOSPHOR_METALFX_UNVERIFIED": "1", "PATH": "/bin", "PHOSPHOR_DIAGNOSTIC_A": "1",
                                                              "F16_CLIP_DECAL_SEEDS": "9"})
        suffix = " is set in the environment (run_cases passes it to every renderer process: unset it)"
        self.assertEqual(problems, ["PHOSPHOR_DIAGNOSTIC_A" + suffix, "PHOSPHOR_METALFX_UNVERIFIED" + suffix,
                                    "F16_CLIP_DECAL_SEEDS must be 16, 32 or 64 (got '9')"])
        self.assertEqual(f16_clip_check.decal_environment_problems({"PATH": "/bin"}), [])

    def test_a_larger_seed_count_registers_more_blocks(self):
        self.addCleanup(importlib.reload, f16_clip_check)
        with mock.patch.dict(os.environ, {"F16_CLIP_DECAL_SEEDS": "32"}):
            importlib.reload(f16_clip_check)
            groups = f16_clip_check.CLIP_GROUPS
            self.assertEqual(sorted(k for k in groups if k.startswith("decal")),
                             ["decal", "decal-seeds-0", "decal-seeds-1", "decal-seeds-2", "decal-seeds-3"])
            self.assertEqual(groups["decal"].control_seeds, 32)
            self.assertEqual(sum(len(groups[k].cases(self.tmp / "o", "/b/phosphor")) for k in groups if k.startswith("decal")), 40)

    def test_an_invalid_seed_count_is_a_usage_error_before_any_process(self):
        self.addCleanup(importlib.reload, f16_clip_check)
        fake = FakeCapture()
        with mock.patch.dict(os.environ, {"F16_CLIP_DECAL_SEEDS": "17"}):
            importlib.reload(f16_clip_check)
            self.assertIn("decal-seeds-1", f16_clip_check.CLIP_GROUPS)  # the 16-seed entries are registered
            code, _, stderr = invoke(self.tmp / "o", "/b/phosphor", fake, None, "--only", "decal")
        self.assertEqual(code, 2)
        self.assertIn("F16_CLIP_DECAL_SEEDS", stderr)
        self.assertEqual(fake.calls, [])

    def test_inherited_renderer_switches_refuse_every_mode(self):
        for variable in (HISTORY_KEY, "PHOSPHOR_DIAGNOSTIC_DENOISE_HISTORY", "PHOSPHOR_METALFX_UNVERIFIED"):
            for entry in ("decal", "decal-seeds-0"):
                for mode in ((), ("--run",), ("--evaluate",)):
                    fake = FakeCapture()
                    with mock.patch.dict(os.environ, {variable: "1"}):
                        code, _, stderr = invoke(self.tmp / f"o-{variable}-{entry}", self.binary, fake, None, *mode, "--only", entry)
                    label = (variable, entry, mode)
                    self.assertEqual(code, 2, label)
                    self.assertIn(variable, stderr, label)
                    self.assertEqual(fake.calls, [], label)

    def test_plan_mode_on_a_clean_environment(self):
        code, stdout, _ = invoke(self.tmp / "o1", self.binary, FakeCapture(), None, "--only", "decal")
        self.assertEqual(code, 0)
        self.assertIn("NOT_EXECUTED: planned 8 cases of 1 clip groups", stdout)
        code, stdout, _ = invoke(self.tmp / "o2", self.binary, FakeCapture(), None, "--only", "decal", "--only", "decal-seeds-0",
                                 "--only", "decal-seeds-1")
        self.assertEqual(code, 0)
        self.assertIn("NOT_EXECUTED: planned 24 cases of 3 clip groups", stdout)
        self.assertEqual(len(json.loads((self.tmp / "o2" / "plan.json").read_text())["cases"]), 24)


class Runs(Tmp):
    """Item 4 (e): three invocations on one out, resumable by block, no double fold."""

    def setUp(self):
        super().setUp()
        # Closure attempt 7 (WP D1, device run of 10.10): these cases test a process that holds no GPU lock yet; the battery runs
        # f6_check's ctest inside its weight-2 GPU hold, whose F16_HEAVY_LOCK_WEIGHT=2 makes the tools (rightly) skip their own lock.
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("F16_HEAVY_LOCK_WEIGHT", None)

    def test_three_invocations_on_one_out(self):
        small, fake, out = small_groups(), FakeCapture(), self.tmp / "out"
        state_path = out / "decal" / "control-state" / "state.json"
        code, stdout, _ = invoke(out, self.binary, fake, small, "--run", "--only", "decal-seeds-0")
        self.assertEqual(code, 0)
        self.assertIn("CLIPS_PASS", stdout)
        self.assertEqual([c[1][c[1].index("--lighting-seed") + 1] for c in fake.calls], ["1000", "1001"])
        self.assertEqual(json.loads(state_path.read_text()), {"seeds": ["decal-control-0", "decal-control-1"], "A": 1, "B": 1})
        for name in ("control", "control-A", "control-B"):
            self.assertEqual(len(list((out / "decal" / name / "linear").glob("frame-*.pfm"))), FRAMES)
        self.assertEqual(list((out / "decal" / "decal-control-0" / "linear").glob("frame-*.pfm")), [])
        code, _, _ = invoke(out, self.binary, fake, small, "--run", "--only", "decal-seeds-1")
        self.assertEqual(code, 0)
        self.assertEqual([c[1][c[1].index("--lighting-seed") + 1] for c in fake.calls[2:]], ["1002", "1003"])
        self.assertEqual(json.loads(state_path.read_text()), {"seeds": [f"decal-control-{k}" for k in range(4)], "A": 2, "B": 2})
        self.assertEqual(list((out / "decal" / "decal-control-3" / "linear").glob("frame-*.pfm")), [])
        before = state_path.read_bytes()
        code, _, _ = invoke(out, self.binary, fake, small, "--run", "--only", "decal-seeds-1")  # the non-empty case folder
        self.assertEqual(code, 2)
        self.assertEqual(len(fake.calls), 4)
        self.assertEqual(state_path.read_bytes(), before)
        code, stdout, _ = invoke(out, self.binary, fake, small, "--run", "--only", "decal")
        self.assertEqual(code, 0)
        self.assertIn("CLIPS_PASS", stdout)
        self.assertEqual([c[0] for c in fake.calls[4:]], CASE_ORDER)
        self.assertEqual([c[0] for c in fake.calls if c[2] == "1"], ["decal-custom-key", "decal-stale-key"])
        self.assertEqual([c[0] for c in fake.calls if c[2] not in (None, "1")], [])

    def test_decal_before_any_block_has_no_control_clip(self):
        fake = FakeCapture()
        code, _, _ = invoke(self.tmp / "out", self.binary, fake, small_groups(), "--run", "--only", "decal")
        self.assertEqual(code, 6)
        self.assertEqual(len(fake.calls), 8)  # the block order is binding: the eight captures ran first

    def test_a_busy_gpu_refuses_before_any_process(self):
        fake = FakeCapture()
        (self.tmp / "ps.txt").write_text("4242 1 /opt/phosphor/phosphor\n")
        code, _, _ = invoke(self.tmp / "out1", self.binary, fake, small_groups(), "--run", "--only", "decal-seeds-0")
        self.assertEqual(code, 4)
        self.assertEqual(fake.calls, [])
        (self.tmp / "ps.txt").write_text("")
        import fcntl
        with open(self.tmp / "gpu.lock", "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                code, _, _ = invoke(self.tmp / "out2", self.binary, fake, small_groups(), "--run", "--only", "decal-seeds-0")
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
        self.assertEqual(code, 4)
        self.assertEqual(fake.calls, [])


class KeyBase(unittest.TestCase):
    """Item 4 (f): the key on the run's folder.  The clean set is built once (three invocations) and copied per case."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-key-"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        env = clean_environment(cls.tmp)
        env.start()
        cls.addClassCleanup(env.stop)
        binary = cls.tmp / "phosphor"
        binary.write_text("#!/bin/sh\n")
        cls.small = small_groups()
        cls.base = cls.tmp / "base"
        codes = produce(cls.base, binary, FakeCapture(), cls.small)
        assert codes == [0, 0, 0], codes
        cls.keys = cls.tmp / "keys"
        cls.keys.mkdir()
        for name in ("04.py", "42.py"):
            shutil.copy(REPO / "tools" / "f16_keys" / name, cls.keys / name)
        cls.counter = 0
        cls.key = load_key()

    # -- helpers
    def copy_set(self, drop=(), rewrite=None):
        type(self).counter += 1
        parent = self.tmp / f"case{self.counter}"
        shutil.copytree(self.base, parent / "clip-decal")
        group_dir = parent / "clip-decal" / "decal"
        for case in drop:
            shutil.rmtree(group_dir / case)
        for case, kind in (rewrite or {}).items():
            for frame in (group_dir / case / "linear").glob("frame-*.pfm"):
                frame.unlink()
            write_clip(group_dir / case / "linear", kind)
        return parent

    def group_dir(self, parent):
        return parent / "clip-decal" / "decal"

    def patched(self):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.dict(f16_clip_check.CLIP_GROUPS, self.small))
        stack.enter_context(mock.patch.object(f16_clip_check, "DECAL_SEED_COUNTS", (4,)))
        return stack

    def judge(self, parent):
        with self.patched():
            return self.key.judge_decal(parent / "clip-decal", self.small["decal"])

    def run_key(self, parent, *extra):
        stdout, stderr = io.StringIO(), io.StringIO()
        with self.patched(), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = f16_check.main(["--evaluate", "--only", "clip-decal", "--out", str(parent), "--keys-dir", str(self.keys), "--binary", "/b/phosphor",
                                   "--expect", "green", *extra])
        results = parent / "results.json"
        return code, (json.loads(results.read_text())["entries"][0] if results.is_file() else None)


EXTRA = ("decal-raw", "decal-after-guides", UNLIT)


class KeyOutcomes(KeyBase):
    def test_all_clean_is_outcome_a(self):
        result = self.judge(self.copy_set())
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["outcome"], "A")
        self.assertNotIn("reason", result)
        self.assertEqual(sorted(result["controls"]), ["decal-stale", "stale-clip"])
        self.assertIs(result["controls"]["stale-clip"]["fails_gate"], True)
        self.assertIs(result["controls"]["decal-stale"]["fails_gate"], True)
        self.assertEqual({k: result["seeds"][k] for k in ("A", "B", "names", "gpu_allocations")},
                         {"A": 2, "B": 2, "names": [f"decal-control-{k}" for k in range(4)], "gpu_allocations": 80})
        cases = result["cases"]
        # valid although the values differ across the uncompared pairs: seeds 80, the four shared cases 82, decal-raw 77, unlit 15
        for name, value in (("decal-custom", 82), ("decal-stale", 82), ("decal-custom-key", 82), ("decal-stale-key", 82), ("decal-raw", 77),
                            ("decal-after-guides", 82), (UNLIT, 15)):
            self.assertEqual(cases[name]["gpu_allocations"], value, name)
        for name in ("decal-raw", "decal-custom"):
            self.assertEqual(sorted(cases[name]["bias"]), ROI_NAMES)
            self.assertEqual(sorted(cases[name]["signed_bias_mean"]), ROI_NAMES)
        self.assertIs(cases[UNLIT]["captured"], True)
        self.assertEqual(cases[UNLIT]["frames"], 24)
        self.assertIs(cases["decal-custom"]["passed"], True)
        self.assertIs(cases["decal-stale"]["passed"], False)

    def test_the_runner_accepts_the_clean_set_and_every_family(self):
        parent = self.copy_set()
        code, entry = self.run_key(parent)
        self.assertEqual(code, 0)
        self.assertEqual((entry["state"], entry["result"]["outcome"]), ("active", "A"))
        self.assertEqual(sorted(entry["controls"]), ["decal-stale", "stale-clip"])
        code, entry = self.run_key(parent, "--family", "apple9")  # native-only: the key judges the suffix-free folder
        self.assertEqual(code, 0)
        self.assertIn("native-only", entry["result"]["note"])

    def test_native_only_call_on_a_suffixed_folder(self):
        parent = self.copy_set(drop=EXTRA)
        with self.patched():
            result = self.key.evaluate_decal_clip({"out": parent, "binary": None, "variant": None}, "clip-decal", {}, parent / "clip-decal@apple9")
        self.assertEqual((result["outcome"], result["pass"]), ("A", True))
        self.assertIn("native-only", result["note"])
        empty = self.tmp / "empty-out"
        empty.mkdir(exist_ok=True)
        with self.patched():
            result = self.key.evaluate_decal_clip({"out": empty, "binary": None, "variant": None}, "clip-decal", {}, empty / "clip-decal@apple9")
        self.assertIs(result["invalid"], True)

    def test_a_missed_product_arm_with_a_good_fallback_is_outcome_b(self):
        parent = self.copy_set(drop=EXTRA, rewrite={"decal-custom": "stale"})
        code, entry = self.run_key(parent)
        self.assertEqual(code, 1)
        result = entry["result"]
        self.assertEqual((result["pass"], result["outcome"]), (False, "B"))
        self.assertTrue(result["reason"].startswith("outcome B"), result["reason"])
        self.assertIs(entry["controls"]["decal-stale-key"]["fails_gate"], True)
        self.assertIs(result["cases"]["decal-custom-key"]["passed"], True)

    def test_both_arms_missed_is_neither(self):
        parent = self.copy_set(drop=EXTRA, rewrite={"decal-custom": "stale", "decal-custom-key": "stale"})
        result = self.judge(parent)
        self.assertEqual((result["pass"], result["outcome"]), (False, "neither"))
        self.assertIn("decal-stale-key", result["controls"])

    def test_a_missed_product_arm_without_the_fallback_is_b_not_captured(self):
        parent = self.copy_set(drop=EXTRA + ("decal-custom-key", "decal-stale-key"), rewrite={"decal-custom": "stale"})
        result = self.judge(parent)
        self.assertEqual((result["pass"], result["outcome"]), (False, "b-not-captured"))
        self.assertNotIn("decal-stale-key", result["controls"])
        self.assertEqual(result["cases"]["decal-raw"], {"captured": False})
        self.assertEqual(result["cases"]["decal-custom-key"], {"captured": False})

    def test_a_stale_decal_that_does_not_exceed_the_bound_stops(self):
        parent = self.copy_set(drop=EXTRA, rewrite={"decal-stale": "clean"})
        code, entry = self.run_key(parent)
        self.assertEqual(code, 3)
        self.assertEqual(entry["result"]["outcome"], "stop-stale")
        self.assertIs(entry["controls"]["decal-stale"]["fails_gate"], False)

    def test_a_stale_key_arm_that_does_not_exceed_the_bound_stops(self):
        parent = self.copy_set(drop=EXTRA, rewrite={"decal-custom": "stale", "decal-custom-key": "clean", "decal-stale-key": "clean"})
        code, entry = self.run_key(parent)
        self.assertEqual(code, 3)
        self.assertEqual(entry["result"]["outcome"], "stop-stale-key")
        self.assertIs(entry["controls"]["decal-stale-key"]["fails_gate"], False)

    def test_a_control_that_is_not_converged_stops(self):
        parent = self.copy_set(drop=EXTRA)
        group_dir = self.group_dir(parent)
        for half, sign in (("control-A", 1), ("control-B", -1)):
            for frame in (group_dir / half / "linear").glob("frame-*.pfm"):
                frame.unlink()
            write_clip(group_dir / half / "linear", "noise", sign=sign, amplitude=0.4)
        code, entry = self.run_key(parent)
        self.assertEqual(code, 3)
        self.assertEqual(entry["result"]["outcome"], "stop-control")
        self.assertEqual(sorted(entry["controls"]), ["decal-stale", "stale-clip"])
        self.assertEqual([entry["controls"][k]["fails_gate"] for k in ("stale-clip", "decal-stale")], [False, False])
        self.assertEqual(entry["result"]["seeds"]["A"], 2)

    def test_information_failures_never_invalidate(self):
        drop = ("decal-after-guides", UNLIT, "decal-custom-key", "decal-stale-key")
        parent = self.copy_set(drop=drop)
        with mock.patch("f15_clip_bias.analyse", side_effect=ImportError("numpy")):
            code, entry = self.run_key(parent)
        self.assertEqual(code, 0)
        self.assertNotIn("invalid", entry["result"])
        self.assertEqual((entry["result"]["pass"], entry["result"]["outcome"]), (True, "A"))
        self.assertEqual(entry["result"]["cases"]["decal-raw"]["bias"], {"error": "ImportError: numpy"})
        parent = self.copy_set(drop=drop)
        with mock.patch.object(temporal_light_metrics, "analyse_paths", side_effect=RuntimeError("bias")):
            code, entry = self.run_key(parent)
        self.assertEqual(code, 0)
        self.assertEqual((entry["result"]["pass"], entry["result"]["outcome"]), (True, "A"))
        self.assertEqual(entry["result"]["cases"]["decal-custom"]["signed_bias_mean"], {"error": "RuntimeError: bias"})


def edit_json(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


class KeyInvalid(KeyBase):
    """Every invalid run: `invalid` true, a reason naming the case and the rule, no `controls`; the runner exits 1."""

    def check(self, label, mutate, *words, runner=True):
        parent = self.copy_set()
        mutate(self.group_dir(parent), parent)
        result = self.judge(parent)
        self.assertIs(result.get("invalid"), True, (label, result))
        self.assertIs(result["pass"], False, label)
        self.assertNotIn("controls", result, label)
        for word in words:
            self.assertIn(word, result["reason"], label)
        if runner:
            code, entry = self.run_key(parent)
            self.assertEqual(code, 1, label)
            self.assertIs(entry["result"]["invalid"], True, label)

    def test_the_history_key_line_rules(self):
        def extra_line(group_dir, parent):
            with open(group_dir / "decal-custom" / "log.txt", "a") as log:
                log.write(f"[INFO] [2026-11-27 12:00:00] src/app/engine_f16_decals.cpp:59: {HISTORY_LINE}\n")

        def no_line(group_dir, parent):
            path = group_dir / "decal-custom-key" / "log.txt"
            path.write_text("".join(l for l in path.read_text().splitlines(True) if HISTORY_LINE not in l))

        def two_lines(group_dir, parent):
            path = group_dir / "decal-stale-key" / "log.txt"
            path.write_text(path.read_text() * 2)
        self.check("line in A", extra_line, "decal-custom")
        self.check("no line in B", no_line, "decal-custom-key")
        self.check("two lines in B", two_lines, "decal-stale-key")

    def test_the_allocation_sharing_rules(self):
        def set_alloc(case, value):
            return lambda group_dir, parent: edit_json(group_dir / case / "report.json", lambda d: d.update(gpu_allocations=value))
        self.check("seed differs", set_alloc("decal-control-1", 81), "seeds", "gpu_allocations differ", "decal-control-1")
        self.check("stale differs", set_alloc("decal-stale", 83), "decal-stale", "gpu_allocations differ")
        self.check("stale-key differs", set_alloc("decal-stale-key", 83), "decal-stale-key", "gpu_allocations differ")
        self.check("boolean", set_alloc("decal-custom", True), "decal-custom", "gpu_allocations True is not an integer")

    def test_report_rules(self):
        def absent(group_dir, parent):
            edit_json(group_dir / "decal-raw" / "report.json", lambda d: d.pop("gpu_allocations"))
        self.check("absent allocations", absent, "decal-raw", "gpu_allocations None is not an integer")
        self.check("not effective", lambda g, p: edit_json(g / "decal-custom" / "report.json", lambda d: d["decals"].update(effective=False)),
                   "decal-custom", "effective")
        self.check("count_last", lambda g, p: edit_json(g / "decal-custom" / "report.json", lambda d: d["decals"].update(count_last=1)),
                   "decal-custom", "count_last")
        self.check("deferred", lambda g, p: edit_json(g / "decal-stale" / "report.json", lambda d: d["decals"].update(deferred_frames_total=1)),
                   "decal-stale", "deferred_frames_total")
        self.check("no report of decal-raw", lambda g, p: (g / "decal-raw" / "report.json").unlink(), "decal-raw", "report.json")
        self.check("no report of a seed", lambda g, p: (g / "decal-control-2" / "report.json").unlink(), "decal-control-2", "report.json")
        self.check("fallback draws", lambda g, p: (g / "decal-after-guides" / "log.txt").write_text(
            "PIPELINES requests 3 | fallbacks 1 (draws 1)\nEXIT 0\n"), "decal-after-guides", "fallback")

    def test_the_seed_state_rules(self):
        def state(group_dir):
            return group_dir / "control-state" / "state.json"
        names = [f"decal-control-{k}" for k in range(4)]
        self.check("A 2 B 1", lambda g, p: state(g).write_text(json.dumps({"seeds": names[:3], "A": 2, "B": 1})), "seeds")
        self.check("partial set", lambda g, p: state(g).write_text(json.dumps({"seeds": names[:2], "A": 1, "B": 1})), "seeds")
        self.check("wrong name", lambda g, p: state(g).write_text(json.dumps({"seeds": names[:3] + ["decal-control-4"], "A": 2, "B": 2})), "seeds")
        self.check("no state", lambda g, p: state(g).unlink(), "seeds")

    def test_the_capture_set_rules(self):
        self.check("decal-stale missing", lambda g, p: shutil.rmtree(g / "decal-stale"), "decal-stale")
        self.check("one keyed case", lambda g, p: shutil.rmtree(g / "decal-stale-key"), "both decal-custom-key and decal-stale-key")
        self.check("unlit frames", lambda g, p: next((g / UNLIT / "linear").glob("frame-*.pfm")).unlink(), UNLIT)

    def test_a_clip_with_a_missing_frame_is_invalid(self):
        self.check("23 frames", lambda g, p: sorted((g / "decal-custom" / "linear").glob("frame-*.pfm"))[-1].unlink(), "misaligned", runner=False)

    def test_an_exception_of_the_judge_is_an_invalid_run(self):
        parent = self.copy_set()
        with mock.patch.object(f16_clip_check, "evaluate", side_effect=RuntimeError("boom")):
            result = self.judge(parent)
        self.assertIs(result["invalid"], True)
        self.assertIn("RuntimeError: boom", result["reason"])
        self.assertNotIn("controls", result)


class Registry(Tmp):
    """Item 4 (g): the registry facts."""

    def keys_folder(self, *names):
        folder = self.tmp / "keys"
        folder.mkdir(exist_ok=True)
        for name in names:
            shutil.copy(REPO / "tools" / "f16_keys" / name, folder / name)
        return folder

    def test_the_real_registry(self):
        registry = f16_check.load_registry()
        spec = dict(registry.keys["clip-decal"])
        self.assertEqual(spec.pop("module"), "42")
        self.assertEqual(spec, {"gate": "temporal", "kind": "decal-clip", "owner": "42", "threshold": None,
                                "controls": ["stale-clip", "decal-stale"], "scene": None, "gated": True})
        self.assertEqual(f16_check._numbers(spec), [])
        self.assertEqual(f16_check.key_state(registry, "clip-decal"), "active")
        self.assertEqual(f16_check.key_state(registry, "pending:temporal:42"), "retired")
        self.assertEqual(registry.kinds["decal-clip"].__module__, "f16_keys_42")

    def test_the_key_needs_its_module(self):
        registry = f16_check.load_registry(self.keys_folder("04.py"))
        with self.assertRaises(f16_check.RegistryError):
            f16_check.select(registry, ["clip-decal"])

    def test_the_module_retires_the_placeholder_and_the_temporal_row_stays_pending(self):
        registry = f16_check.load_registry(self.keys_folder("04.py", "42.py"))
        self.assertEqual(f16_check.key_state(registry, "clip-decal"), "active")
        self.assertEqual(f16_check.key_state(registry, "pending:temporal:42"), "retired")
        self.assertIs(f16_check.gate_table(registry)["temporal"]["active"], False)  # 20b / 26b / 35b are pending

    def test_the_module_must_carry_its_ticket_stem(self):
        folder = self.keys_folder("04.py")
        shutil.copyfile(KEY_PATH, folder / "42c.py")
        with self.assertRaisesRegex(f16_check.RegistryError, "owned by ticket 42"):
            f16_check.load_registry(folder)

    def test_plan_mode_lists_the_key_without_a_capture(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = f16_check.main(["--out", str(self.tmp / "plan"), "--only", "clip-decal"])
        self.assertEqual(code, 0)
        lines = stdout.getvalue().splitlines()
        self.assertEqual(lines[0], "# clip-decal: active (ticket 42, gate temporal)")
        self.assertTrue(lines[1].startswith("NOT_EXECUTED"), lines[1])


class ModuleText(unittest.TestCase):
    """Item 4 (h): the module text rules, each with a canary that the same scan can fail."""

    def test_the_key_line_and_the_imports(self):
        text = KEY_PATH.read_text()
        block = text.split("# f16-keys begin")[1].split("# f16-keys end")[0]
        key_lines = [l for l in block.splitlines() if l.startswith('    "')]
        self.assertEqual(len(key_lines), 1)
        self.assertLess(key_lines[0].index('"kind"'), key_lines[0].index('"scene"'))
        self.assertEqual(column_zero_imports(text), ["json", "pathlib", "re", "sys"])
        self.assertNotEqual(column_zero_imports(text + "\nimport numpy\n"), ["json", "pathlib", "re", "sys"])  # canary

    def test_the_section_of_the_clip_tool(self):
        text = CLIP_PATH.read_text()
        self.assertEqual(text.count(SECTION_HEADER), 1)
        self.assertEqual(last_line_before_main(text), REGISTRATION)
        broken = text.replace('if __name__ == "__main__":', 'x = 1\n\nif __name__ == "__main__":')
        self.assertNotEqual(last_line_before_main(broken), REGISTRATION)  # canary


if __name__ == "__main__":
    started = time.time()
    program = unittest.main(verbosity=1, exit=False)
    print(f"test duration {time.time() - started:.1f} s")
    raise SystemExit(0 if program.result.wasSuccessful() else 1)
