#!/usr/bin/env python3
"""F16 ticket 20b (runner side, brief 20b1): tests of the clip groups `blend*` of tools/f16_clip_check.py, the keys of
tools/f16_keys/20b.py and the pane entry of tools/f7_f8_check.py.  No GPU process: a fake capture writes synthetic PFM frames, logs and
reports shaped on the engine forms the brief cites (the `PIPELINES ...` line of src/pipeline/pipeline_registry.cpp:24-30, the report's
`transparency.pass_present` of src/diagnostics/bench_report.cpp:221).  Every expected value is typed from the ticket or the brief, never
produced by the code under test.

Run: uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_clip_blend.py [Class ...]
"""
import contextlib
import functools
import importlib.util
import io
import json
import math
import os
import pathlib
import re
import shutil
import sys
import tempfile
import time
import unittest
from array import array
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f13_f14_check  # noqa: E402
import f15_clip_check  # noqa: E402
import f16_check  # noqa: E402
import f16_clip_check  # noqa: E402
import temporal_light_metrics as tlm  # noqa: E402

HEADER = REPO / "src/testbench/transparency_validation.h"
KEY_PATH = REPO / "tools/f16_keys/20b.py"
CLIP_PATH = REPO / "tools/f16_clip_check.py"
F7F8_PATH = REPO / "tools/f7_f8_check.py"
SECTION_HEADER = "# --- clip groups blend / blend-fog (F16 ticket 20b, runner side: brief 20b1) ---"
DECAL_HEADER = "# --- clip group decal (F16 ticket 42, runner side: brief 42b) ---"
REGISTRATION = "CLIP_GROUPS.update(decal_groups(decal_seed_count(os.environ.get(DECAL_SEEDS_VARIABLE)) or DECAL_SEED_COUNTS[0]))"
BLEND_NAMES = ["blend", "blend-fog", "blend-fog-seeds-0", "blend-fog-seeds-1", "blend-fog-seeds-2", "blend-fog-seeds-3", "blend-lag",
               "blend-seeds-0", "blend-seeds-1", "blend-seeds-2", "blend-seeds-3"]
SEED_NAMES = [f"blend-control-{k}" for k in range(8)]
LOG_LINES = ("PIPELINES requests 3 | archive hits 3, misses 0, unavailable 0 (miss rate 0.0%) | compiler calls 0 (0.0 ms, max 0.0 ms) | "
             "render-thread compiles 0 (0.0 ms) | fallbacks 0 (draws 0) | failures 0 | reloads 0 (failed 0) | compile retries 0")
W, H, FRAMES = 160, 90, 24


def load_key():
    spec = importlib.util.spec_from_file_location("f16_keys_20b", KEY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_pfm(path, image):
    """A PFM of a tlm.Image: rows bottom-up, scale -1 (little endian)."""
    row = image.width * 3
    data = array("f")
    for y in range(image.height - 1, -1, -1):
        data.extend(image.rgb[y * row:(y + 1) * row])
    if sys.byteorder != "little":
        data.byteswap()
    pathlib.Path(path).write_bytes(f"PF\n{image.width} {image.height}\n-1.0\n".encode() + data.tobytes())


def odd_cover(u, cell):
    k = math.floor(u / (2 * cell))
    return cell * k + max(0, (u - 2 * cell * k) - cell)


def checker_frame(n, width, height, cell, amplitude, period, dark, bright, base=(1.0, 1.0, 1.0), alpha=1.0, background=0.0, offset=0.0):
    """A checker of `cell` px translated horizontally by amplitude * sin(2 pi n / period), area-weighted in x (exact cell rows in y):
    alpha * value * base + (1 - alpha) * background + offset per channel, value = dark on (column + row) even cells, else bright."""
    d = amplitude * math.sin(2.0 * math.pi * n / period)
    fx = [odd_cover(x + 1 - d, cell) - odd_cover(x - d, cell) for x in range(width)]
    rgb = array("f")
    for y in range(height):
        odd_row = (y // cell) % 2 == 1
        for x in range(width):
            f = 1.0 - fx[x] if odd_row else fx[x]
            v = dark * (1.0 - f) + bright * f
            rgb.extend(alpha * v * base[c] + (1.0 - alpha) * background + offset for c in range(3))
    return tlm.Image(width, height, rgb)


@functools.lru_cache(maxsize=None)
def pattern(n, offset=0.0):
    """The (g) / (h) synthetic: cell 8, amplitude 20 px, period 24 frames, 160 x 90."""
    return checker_frame(n, W, H, 8, 20.0, 24, 0.25, 0.75, offset=offset)


def write_clip(folder, frame_of, frames=FRAMES):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for n in range(frames):
        write_pfm(folder / f"frame-{n:06d}.pfm", frame_of(n))


def column_zero_imports(text):
    return sorted(line.split()[1] for line in text.splitlines() if line.startswith(("import ", "from ")))


def last_line_before_main(text):
    lines = text.splitlines()
    index = lines.index('if __name__ == "__main__":')
    while not lines[index - 1].strip():
        index -= 1
    return lines[index - 1]


def small_groups():
    return f16_clip_check.blend_groups(width=W, height=H, frames=FRAMES)


def write_case_files(folder):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "log.txt").write_text(LOG_LINES + "\nEXIT 0\n")
    (folder / "report.json").write_text(json.dumps({"transparency": {"pass_present": True}}))


def build(root, candidate=lambda n: pattern(n), lag=lambda n: pattern(max(n - 1, 0)), half_a=lambda n: pattern(n),
          half_b=lambda n: pattern(n), state_names=tuple(SEED_NAMES)):
    """<root>/blend with the control, its halves, the candidate and lag clips, the control state and the eight seed folders."""
    group_dir = pathlib.Path(root) / "blend"
    write_clip(group_dir / "control" / "linear", lambda n: pattern(n))
    write_clip(group_dir / "control-A" / "linear", half_a)
    write_clip(group_dir / "control-B" / "linear", half_b)
    write_clip(group_dir / "clip-blend-orbit" / "linear", candidate)
    write_clip(group_dir / "clip-blend-orbit-lag" / "linear", lag)
    (group_dir / "control-state").mkdir(parents=True, exist_ok=True)
    (group_dir / "control-state" / "state.json").write_text(json.dumps({"seeds": list(state_names), "A": 4, "B": 4}))
    for name in SEED_NAMES:
        write_case_files(group_dir / name)
    write_case_files(group_dir / "clip-blend-orbit")
    write_case_files(group_dir / "clip-blend-orbit-lag")
    return group_dir


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-blend-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(f16_clip_check.BLEND_REFUSED_PREFIXES)}
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.binary = self.tmp / "phosphor"
        self.binary.write_text("#!/bin/sh\n")


class Registry(Tmp):
    def test_the_entries(self):
        groups = f16_clip_check.CLIP_GROUPS
        self.assertEqual(sorted(k for k in groups if k.startswith("blend")), BLEND_NAMES)
        blend = groups["blend"]
        self.assertEqual((blend.name, blend.owner, blend.control, blend.candidates, blend.negative_delay, blend.control_seeds, blend.seeds,
                          blend.frames), ("blend", "20b", "control", ("clip-blend-orbit",), 1, 8, (), 240))
        self.assertEqual(groups["blend-fog"].candidates, ("clip-blend-orbit@fog",))
        lag = groups["blend-lag"]
        self.assertEqual((lag.name, lag.candidates), ("blend", ("clip-blend-orbit-lag",)))
        self.assertEqual(lag.cases(pathlib.Path("/o"), pathlib.Path("/b/phosphor")), [])
        seeds = groups["blend-seeds-2"]
        self.assertEqual((seeds.seeds, seeds.control_seeds), (("blend-control-4", "blend-control-5"), 2))
        self.assertEqual(groups["blend-fog-seeds-3"].seeds, ("blend-fog-control-6", "blend-fog-control-7"))
        for call in (lambda: f16_clip_check.blend_seed_group(1, 2), lambda: f16_clip_check.blend_seed_group(0, 3)):
            with self.assertRaises(ValueError):
                call()


class Commands(Tmp):
    CANDIDATE = ("--scene procedural --bench 2 --material-scenario clip-blend-orbit --render-path visibility --geometry-path mesh --rt on "
                 "--shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom "
                 "--post --upscaler native --transparency on --resolution 1280x720 --frames 240 --warmup 0 --fixed-timestep "
                 "--lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --capture-linear-sequence "
                 "/o/blend/clip-blend-orbit/linear --capture-linear-signal hdr --report /o/blend/clip-blend-orbit/report.json --offscreen")

    def cases(self, name):
        return f16_clip_check.CLIP_GROUPS[name].cases(pathlib.Path("/o"), pathlib.Path("/b/phosphor"))

    def test_the_candidate_and_the_lag_case(self):
        cases = self.cases("blend")
        self.assertEqual([c["name"] for c in cases], ["clip-blend-orbit", "clip-blend-orbit-lag"])
        self.assertEqual(" ".join(cases[0]["command"][1:]), self.CANDIDATE)
        self.assertEqual((cases[0]["folder"], cases[0]["env"]), ("/o/blend/clip-blend-orbit", {}))
        self.assertTrue(" ".join(cases[1]["command"]).endswith("--report /o/blend/clip-blend-orbit-lag/report.json "
                                                                "--debug-transparency-corrupt lag --offscreen"))
        self.assertEqual((cases[1]["folder"], cases[1]["env"]), ("/o/blend/clip-blend-orbit-lag", {}))

    def test_a_seed_block(self):
        second = self.cases("blend-seeds-1")[1]
        self.assertEqual(second["name"], "blend-control-3")
        self.assertIn("--lighting-seed 1003", " ".join(second["command"]))
        self.assertEqual((second["folder"], second["env"]), ("/o/blend/blend-control-3", {}))

    def test_the_fog_cases(self):
        cases = self.cases("blend-fog")
        self.assertTrue(" ".join(cases[0]["command"]).endswith("/o/blend-fog/clip-blend-orbit@fog/report.json --atmosphere on "
                                                                "--atmo-freeze-clock --fog on --clouds off --offscreen"))
        self.assertTrue(" ".join(cases[1]["command"]).endswith("--clouds off --debug-transparency-corrupt lag --offscreen"))

    def test_an_inherited_renderer_switch_is_refused_per_group(self):
        refused = [k for k in f16_clip_check.CLIP_GROUPS if k.startswith("blend") and k != "blend-lag"]
        self.assertEqual(len(refused), 10)
        with mock.patch.dict(os.environ, {"PHOSPHOR_DIAGNOSTIC_X": "1"}):
            for name in refused:
                with self.assertRaises(ValueError, msg=name):
                    self.cases(name)
            self.assertEqual(self.cases("blend-lag"), [])   # starts no process: the refusal is per group, not global (R17)


class Rois(unittest.TestCase):
    def test_the_rois_at_two_sizes(self):
        self.assertEqual(f16_clip_check.blend_rois(), {"pane-a": [592, 280, 96, 202], "pane-b": [733, 292, 75, 151]})
        self.assertEqual(f16_clip_check.blend_rois(160, 90), {"pane-a": [76, 37, 8, 21], "pane-b": [93, 38, 6, 16]})

    def test_the_rois_follow_the_camera_path_and_refuse_a_tiny_image(self):
        f16_clip_check._blend_rois.cache_clear()
        self.addCleanup(f16_clip_check._blend_rois.cache_clear)
        with mock.patch.object(f16_clip_check, "BLEND_ORBIT_AMPLITUDE_DEGREES", 6.0):   # control: another path must change the rectangle
            self.assertEqual(f16_clip_check.blend_rois()["pane-a"], [547, 281, 186, 199])
        f16_clip_check._blend_rois.cache_clear()
        with self.assertRaises(ValueError):
            f16_clip_check.blend_rois(32, 18)

    def test_the_configuration(self):
        config = f16_clip_check.blend_config()
        self.assertEqual([r["name"] for r in config["rois"]], ["pane-a", "pane-b"])
        self.assertEqual([r["xywh"] for r in config["rois"]], [[592, 280, 96, 202], [733, 292, 75, 151]])
        self.assertEqual([r["scale"] for r in config["rois"]], [1.0, 1.0])
        self.assertEqual([r["ghost_metric"] for r in config["rois"]], ["error-change"] * 2)
        self.assertEqual([r["require_change"] for r in config["rois"]], [True, True])
        for roi in config["rois"]:
            for field in f16_clip_check.THRESHOLD_FIELDS:
                self.assertEqual(roi["thresholds"][field], f13_f14_check.THRESHOLDS[field])
        self.assertEqual(config["events"], [])
        self.assertIs(config["frozen_before_run"], True)


def header_values(text):
    def number(name):
        match = re.search(rf"\b{name} = (-?\d+(?:\.\d+)?)f?[,;]", text)
        return float(match.group(1)) if match else None
    return {name: number(name) for name in ("ClipOrbitCentreY", "ClipOrbitCentreZ", "ClipOrbitRadius", "ClipOrbitHeight",
                                            "ClipOrbitAmplitudeDegrees", "ClipOrbitPeriod", "PaneAX", "PaneAY", "PaneAZ", "PaneAWidth",
                                            "PaneAHeight", "PaneBX", "PaneBY", "PaneBZ", "PaneBSide", "PaneBYawDegrees")}


def literal_mismatches(text):
    """Names whose value in the header text differs from the clip tool's literal."""
    v = header_values(text)
    pairs = {"ClipOrbitCentreY": f16_clip_check.BLEND_ORBIT_CENTRE[1], "ClipOrbitCentreZ": f16_clip_check.BLEND_ORBIT_CENTRE[2],
             "ClipOrbitRadius": f16_clip_check.BLEND_ORBIT_RADIUS, "ClipOrbitHeight": f16_clip_check.BLEND_ORBIT_HEIGHT,
             "ClipOrbitAmplitudeDegrees": f16_clip_check.BLEND_ORBIT_AMPLITUDE_DEGREES, "ClipOrbitPeriod": f16_clip_check.BLEND_ORBIT_PERIOD}
    bad = [name for name, value in pairs.items() if v[name] != value]
    a, b = f16_clip_check.BLEND_PANES
    if a != ("pane-a", (v["PaneAX"], v["PaneAY"], v["PaneAZ"]), 0.0, v["PaneAWidth"] / 2, v["PaneAHeight"] / 2):
        bad.append("pane-a")
    if b != ("pane-b", (v["PaneBX"], v["PaneBY"], v["PaneBZ"]), v["PaneBYawDegrees"], v["PaneBSide"] / 2, v["PaneBSide"] / 2):
        bad.append("pane-b")
    scenario = re.search(r'ClipBlendOrbit = "([^"]+)"', text)
    if scenario is None or scenario.group(1) != f16_clip_check.BLEND_SCENARIO:
        bad.append("scenario")
    return bad


class Constants(unittest.TestCase):
    def test_the_header_and_the_tool_share_the_literals(self):
        text = HEADER.read_text()
        self.assertEqual(literal_mismatches(text), [])
        self.assertIn("ClipOrbitRadius = 7.5f", text)
        self.assertEqual(literal_mismatches(text.replace("ClipOrbitRadius = 7.5f", "ClipOrbitRadius = 7.0f")), ["ClipOrbitRadius"])   # canary


class SyntheticLag(unittest.TestCase):
    def test_the_lag_control_exceeds_the_ghost_bound(self):
        """The ticket's acceptance item (R11, R16): a one-frame-lagged blended checker exceeds the ghost bound on a pane-sized ROI."""
        frames = [checker_frame(n, 100, 206, 17, 85.0, 120, 64 / 255, 1.0, (0.2, 0.5, 0.9), 0.5, 0.5) for n in range(240)]
        config = f16_clip_check.make_config([f16_clip_check.make_roi("pane-a", 1.0, xywh=[2, 2, 96, 202], require_change=True)])
        same = tlm.analyse_clips(frames, frames, config)
        region = same["regions"]["pane-a"]
        self.assertIs(same["passed"], True)
        self.assertEqual(region["metrics"]["error_change_ghost_fraction"], 0.0)
        self.assertEqual(region["metrics"]["support_ghost_fraction_max"], 0.0)
        lagged = tlm.analyse_clips(frames[1:], frames[:-1], config)   # exactly stale_clip's delay 1
        region = lagged["regions"]["pane-a"]
        self.assertIs(region["checks"]["ghost_support"], False)
        self.assertAlmostEqual(region["metrics"]["error_change_ghost_fraction"], 0.6347, delta=5e-4)
        self.assertAlmostEqual(region["metrics"]["support_ghost_fraction_max"], 0.7393, delta=5e-4)
        self.assertGreater(region["metrics"]["error_change_ghost_fraction"], f13_f14_check.THRESHOLDS["support_ghost_fraction_max"])
        self.assertGreater(region["metrics"]["support_ghost_fraction_max"], f13_f14_check.THRESHOLDS["support_ghost_fraction_max"])


class Key(Tmp):
    def test_the_registry(self):
        registry = f16_check.load_registry()
        spec = dict(registry.keys["clip-blend-orbit"])
        self.assertEqual(spec.pop("module"), "20b")
        self.assertEqual(spec, {"gate": "temporal", "kind": "blend-clip", "owner": "20b", "threshold": None,
                                "controls": ["stale-clip", "lag"], "scene": None, "gated": True})
        self.assertEqual(f16_check.key_state(registry, "clip-blend-orbit"), "active")
        self.assertEqual(f16_check.key_state(registry, "clip-blend-orbit/lag=1"), "active")
        self.assertEqual(f16_check.key_state(registry, "blend-fog"), "active")  # pending P2 fired after 17's merge
        self.assertEqual(f16_check.key_state(registry, "pending:temporal:20b"), "retired")
        self.assertIn("blend-clip", registry.kinds)
        self.assertIn("clip", registry.kinds)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = f16_check.main(["--out", str(self.tmp / "plan"), "--only", "clip-blend-orbit"])
        self.assertEqual(code, 0)
        self.assertEqual(stdout.getvalue().splitlines()[0], "# clip-blend-orbit: active (ticket 20b, gate temporal)")

    def test_the_module_text(self):
        text = KEY_PATH.read_text()
        block = text.split("# f16-keys begin")[1].split("# f16-keys end")[0]
        key_lines = [line for line in block.splitlines() if line.startswith('    "')]
        self.assertEqual(len(key_lines), 1)
        self.assertLess(key_lines[0].index('"kind"'), key_lines[0].index('"scene"'))
        self.assertEqual(column_zero_imports(text), ["json", "pathlib", "sys"])
        self.assertNotEqual(column_zero_imports(text + "\nimport numpy\n"), ["json", "pathlib", "sys"])  # canary


class Judge(Tmp):
    def judge(self, root, group=None):
        return load_key().judge_blend(root, group or f16_clip_check.blend_group(width=W, height=H, frames=FRAMES))

    def test_a_good_run(self):
        root = self.tmp / "o1"
        build(root)
        result = self.judge(root)
        self.assertIs(result["pass"], True)
        self.assertIs(result["controls"]["stale-clip"]["fails_gate"], True)
        self.assertIs(result["controls"]["lag"]["fails_gate"], True)
        self.assertIs(result["lag_pass"], True)
        self.assertEqual(result["seeds"]["names"], SEED_NAMES)

    def test_a_biased_candidate_fails(self):
        root = self.tmp / "o2"
        build(root, candidate=lambda n: pattern(n, 0.2))
        result = self.judge(root)
        self.assertIs(result["pass"], False)
        self.assertIn("worst_frame", result["reason"])

    def test_a_lag_clip_without_lag_does_not_exceed_the_bound(self):
        root = self.tmp / "o3"
        build(root, lag=lambda n: pattern(n))
        result = self.judge(root)
        self.assertIs(result["controls"]["lag"]["fails_gate"], False)
        self.assertIs(result["lag_pass"], False)

    def test_a_control_that_is_not_converged_judges_nothing(self):
        root = self.tmp / "o4"
        build(root, half_a=lambda n: pattern(n, 0.1), half_b=lambda n: pattern(n, -0.1))
        result = self.judge(root)
        self.assertIs(result["pass"], False)
        self.assertIn("not converged", result["reason"])
        self.assertIs(result["controls"]["stale-clip"]["fails_gate"], False)
        self.assertIs(result["controls"]["lag"]["fails_gate"], False)

    def test_invalid_runs(self):
        root = self.tmp / "o5"
        build(root)
        (root / "blend" / "clip-blend-orbit-lag" / "log.txt").write_text(LOG_LINES.replace("fallbacks 0 (draws 0)", "fallbacks 0 (draws 1)") + "\nEXIT 0\n")
        self.assertIs(self.judge(root)["invalid"], True)
        root = self.tmp / "o6"
        build(root, state_names=tuple(SEED_NAMES[:7]))
        self.assertIs(self.judge(root)["invalid"], True)
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertIs(self.judge(empty)["invalid"], True)   # never raises

    def test_an_exception_is_an_invalid_run(self):
        root = self.tmp / "o7"
        build(root)
        with mock.patch.object(f16_clip_check, "evaluate", side_effect=RuntimeError("boom")):
            result = self.judge(root)
        self.assertIs(result["invalid"], True)
        self.assertIn("RuntimeError: boom", result["reason"])

    def test_the_evaluators(self):
        small = f16_clip_check.blend_group(width=W, height=H, frames=FRAMES)
        key = load_key()
        good, no_lag = self.tmp / "good", self.tmp / "nolag"
        build(good / "clip-blend-orbit")
        build(no_lag / "clip-blend-orbit", lag=lambda n: pattern(n))
        with mock.patch.dict(f16_clip_check.CLIP_GROUPS, {"blend": small}):
            result = key.evaluate_reserved_clip({"out": str(good)}, "clip-blend-orbit/lag=1", {}, good)
            self.assertIs(result["pass"], True)
            self.assertIs(result["controls"]["stale-clip"]["fails_gate"], True)
            self.assertIs(key.evaluate_reserved_clip({"out": str(no_lag)}, "clip-blend-orbit/lag=1", {}, no_lag)["pass"], False)
            main = key.evaluate_blend_clip({"out": str(good)}, "clip-blend-orbit", {}, good)
            self.assertIs(main["pass"], True)
            self.assertTrue(main["note"].endswith("clip-blend-orbit"))
            self.assertNotIn("lag_pass", main)
            self.assertEqual(key.evaluate_reserved_clip({"out": str(good)}, "other", {}, good), {"pass": False, "reason": "no rule for other"})


class FakeCapture:
    """Patched over f16_clip_check.capture(command, log, timeout, env=None): writes the frames, the log and the report of one run."""

    def __init__(self):
        self.calls = []

    def __call__(self, command, log, timeout, env=None):
        def option(name):
            return command[command.index(name) + 1]
        folder, report = pathlib.Path(option("--capture-linear-sequence")), pathlib.Path(option("--report"))
        self.calls.append((report.parent.name, list(command)))
        lagged = "--debug-transparency-corrupt" in command
        write_clip(folder, (lambda n: pattern(max(n - 1, 0))) if lagged else (lambda n: pattern(n)), int(option("--frames")))
        pathlib.Path(log).write_text(LOG_LINES + "\nEXIT 0\n")
        report.write_text(json.dumps({"transparency": {"pass_present": True}}))
        return {"passed": True, "failures": []}


class EndToEnd(Tmp):
    def invoke(self, out, fake, groups, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (mock.patch.object(f16_clip_check, "capture", fake), mock.patch.object(f16_clip_check.gpu_lock, "hold", lambda blocking=False: contextlib.nullcontext()),
              mock.patch.object(f16_clip_check.gpu_lock, "running_gpu_processes", lambda: []),
              contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
            try:
                code = f16_clip_check.main(["--binary", str(self.binary), "--out", str(out), *args], groups=groups)
            except SystemExit as exit_:
                code = exit_.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_four_blocks_then_blend(self):
        groups, fake, out = small_groups(), FakeCapture(), self.tmp / "out"
        for b in range(4):
            code, _, _ = self.invoke(out, fake, groups, "--run", "--only", f"blend-seeds-{b}")
            self.assertIn(code, (0, 3), b)
        code, stdout, _ = self.invoke(out, fake, groups, "--run", "--only", "blend")
        self.assertEqual(code, 0)
        self.assertIn("CLIPS_PASS", stdout)
        code, stdout, _ = self.invoke(out, fake, groups, "--evaluate", "--only", "blend-lag")
        self.assertEqual(code, 1)
        self.assertIn("CLIPS_FAIL", stdout)
        self.assertIs(load_key().judge_blend(out, groups["blend"])["pass"], True)
        self.assertEqual(len(fake.calls), 10)
        self.assertEqual([c[1][c[1].index("--lighting-seed") + 1] for c in fake.calls], [str(1000 + k) for k in range(8)] + ["1", "1"])


class ControlFold(Tmp):
    def test_a_truncated_last_frame_leaves_the_sums_whole(self):
        frame = b"PF\n1 1\n-1.0\n" + bytes(12)
        for label, case, fold in (("f15", "control-seed-1000", lambda out: f15_clip_check.fold_seed(out, 1000, 0)),
                                  ("f16", "seed-0", lambda out: f16_clip_check.fold_seed(out, "seed-0", 0, 2))):
            with self.subTest(label), mock.patch.object(f15_clip_check, "CLIP_FRAMES", 2):
                out = self.tmp / label
                frames = out / case / "linear"
                frames.mkdir(parents=True)
                (frames / "frame-000000.pfm").write_bytes(frame)
                (frames / "frame-000001.pfm").write_bytes(frame[:-4])
                with self.assertRaisesRegex((f15_clip_check.CaptureFailed, f16_clip_check.CaptureFailed), "frame-000001"):
                    fold(out)
                self.assertEqual(list(out.rglob("*.npy")), [])


class F7F8(unittest.TestCase):
    def test_the_pane_entry(self):
        text = F7F8_PATH.read_text()
        for needle in ("pane=['--bench','2','--scene','procedural','--material-scenario','pane-room','--render-path','visibility',",
                       "('reactive-limit-1',['--upscaler','temporal','--render-scale','.75','--debug-transparency-corrupt','reactive-limit-1'])):",
                       "results.append({'name':'negative-quality-pane','passed':not negative['passed']})",
                       "    if not results or not all(r['passed'] for r in results if not r.get('report_only')):raise SystemExit(1)"):
            self.assertEqual(text.count(needle), 1, needle)
        self.assertEqual(text.count("for bench,scene in ((1,'procedural'),(4,'assets/sponza/Sponza.gltf')):"), 2)
        self.assertNotIn("    if not results or not all(r['passed'] for r in results):raise SystemExit(1)", text)   # canary: the old exit line


class Section(unittest.TestCase):
    def test_the_insertion(self):
        text = CLIP_PATH.read_text()
        registration = "CLIP_GROUPS.update(blend_groups())"
        self.assertEqual(text.count(SECTION_HEADER), 1)
        self.assertEqual(text.count(registration), 1)
        self.assertLess(text.index(SECTION_HEADER), text.index(DECAL_HEADER))
        self.assertLess(text.index(SECTION_HEADER), text.index(registration))
        self.assertLess(text.index(registration), text.index(DECAL_HEADER))
        self.assertEqual(last_line_before_main(text), REGISTRATION)
        broken = text.replace('if __name__ == "__main__":', 'x = 1\n\nif __name__ == "__main__":')
        self.assertNotEqual(last_line_before_main(broken), REGISTRATION)  # canary


if __name__ == "__main__":
    started = time.time()
    program = unittest.main(verbosity=1, exit=False)
    print(f"test duration {time.time() - started:.1f} s")
    raise SystemExit(0 if program.result.wasSuccessful() else 1)
