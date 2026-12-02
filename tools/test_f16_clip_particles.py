#!/usr/bin/env python3
"""F16 ticket 35b (brief 35b1): tests of the clip groups `particles*` of tools/f16_clip_check.py and of the key `clip-particles-light` and the
kind `particles-clip` of tools/f16_keys/35b.py.  No GPU process: a fake capture writes synthetic PFM frames, logs and reports shaped on the
engine forms the brief cites (the `PIPELINES ...` line of src/pipeline/pipeline_registry.cpp:24-30, the report's `particles.effective` of
src/diagnostics/bench_report.cpp:241).  Every expected value is typed from the ticket or the brief (items 5 and 6, RB5-RB7, RB15), never
produced by the code under test.  The helpers of 20b1's test (tools/test_f16_clip_blend.py) are imported, never copied.

Run: uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_clip_particles.py [Class ...]
"""
import contextlib
import importlib.util
import io
import json
import pathlib
import sys
import time
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f13_f14_check  # noqa: E402
import f16_check  # noqa: E402
import f16_clip_check  # noqa: E402
from test_f16_clip_blend import (DECAL_HEADER, FRAMES, H, LOG_LINES, REGISTRATION, SECTION_HEADER as BLEND_HEADER, Tmp, W,  # noqa: E402
                                 last_line_before_main, pattern, write_clip)

KEY_PATH = REPO / "tools/f16_keys/35b.py"
CLIP_PATH = REPO / "tools/f16_clip_check.py"
PARTICLES_HEADER = "# --- clip group particles (F16 ticket 35b, runner side: brief 35b1) ---"
GLASS_REGISTRATION = "CLIP_GROUPS.update(glass_groups())"
PARTICLES_REGISTRATION = "CLIP_GROUPS.update(particles_groups())"
NAMES = ["particles", "particles-seeds-0", "particles-seeds-1"]
SEEDS = [f"particles-control-{k}" for k in range(8)]
CANDIDATE, RESEED = "clip-particles-light", "clip-particles-light-reseed"
LIT, ADDITIVE = "lit sheet", "additive"
TYPED_ROIS = {"lit sheet": [282, 269, 716, 225], "additive": [706, 256, 192, 128]}
BAND_3_ROIS = {"lit sheet": [283, 270, 714, 223], "additive": [707, 257, 190, 126]}  # the same projected bounds inset by 3 px instead of 2
REPORT = {"particles": {"effective": True}}
FORM = ("--scene procedural --bench 2 --material-scenario particles-lit-sun/clip=1 --render-path visibility --geometry-path mesh --rt on "
        "--shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native "
        "--resolution {resolution} --frames {frames} --warmup 0 --fixed-timestep --lighting-seed {seed} --no-ui --no-vsync --no-gpu-timing "
        "--pipeline-sync --transparency on --particle-capacity 30 --capture-linear-sequence {folder}/linear --capture-linear-signal hdr "
        "--report {folder}/report.json{extra} --offscreen")


def form(folder, seed, extra="", resolution="1280x720", frames=360):
    return FORM.format(folder=folder, seed=seed, extra=extra, resolution=resolution, frames=frames)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def noisy(n):
    """The reseed clip of the synthetic runs: the candidate's pattern with a per-frame offset of -0.2 / +0.2 on every channel (a flicker of 0.4)."""
    return pattern(n, 0.2 if n % 2 else -0.2)


def case_files(folder, report=REPORT, log=LOG_LINES):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "log.txt").write_text(log + "\nEXIT 0\n")
    (folder / "report.json").write_text(json.dumps(report))


def build(root, candidate=lambda n: pattern(n), reseed=noisy, half_a=lambda n: pattern(n), half_b=lambda n: pattern(n), names=tuple(SEEDS),
          state=(4, 4), candidate_report=REPORT, reseed_report=REPORT, candidate_log=LOG_LINES, reseed_log=LOG_LINES):
    """<root>/particles with the control, its halves, the candidate and reseed clips, the control state and the eight seed folders (the shape
    of 26b's `build` with the particle names); `reseed` None writes no reseed case at all."""
    group_dir = pathlib.Path(root) / "particles"
    write_clip(group_dir / "control" / "linear", lambda n: pattern(n))
    write_clip(group_dir / "control-A" / "linear", half_a)
    write_clip(group_dir / "control-B" / "linear", half_b)
    write_clip(group_dir / CANDIDATE / "linear", candidate)
    (group_dir / "control-state").mkdir(parents=True, exist_ok=True)
    (group_dir / "control-state" / "state.json").write_text(json.dumps({"seeds": list(names), "A": state[0], "B": state[1]}))
    for name in SEEDS:
        case_files(group_dir / name)
    case_files(group_dir / CANDIDATE, report=candidate_report, log=candidate_log)
    if reseed is not None:
        write_clip(group_dir / RESEED / "linear", reseed)
        case_files(group_dir / RESEED, report=reseed_report, log=reseed_log)
    return group_dir


class ParticlesFake:
    """Patched over f16_clip_check.capture(command, log, timeout, env=None): writes the frames, the log and the report of one run; the
    `--debug-particles-corrupt reseed` run flickers (the reseed control's expected failure)."""

    def __init__(self):
        self.calls = []

    def __call__(self, command, log, timeout, env=None):
        def option(name):
            return command[command.index(name) + 1]
        folder, report = pathlib.Path(option("--capture-linear-sequence")), pathlib.Path(option("--report"))
        self.calls.append((report.parent.name, list(command)))
        write_clip(folder, noisy if "--debug-particles-corrupt" in command else (lambda n: pattern(n)), int(option("--frames")))
        pathlib.Path(log).write_text(LOG_LINES + "\nEXIT 0\n")
        report.write_text(json.dumps(REPORT))
        return {"passed": True, "failures": []}


class Registry(Tmp):
    def test_the_entries(self):
        groups = f16_clip_check.CLIP_GROUPS
        self.assertEqual(sorted(k for k in groups if k.startswith("particles")), NAMES)
        particles = groups["particles"]
        self.assertEqual((particles.name, particles.owner, particles.control, particles.candidates, particles.negative_delay,
                          particles.control_seeds, particles.seeds, particles.frames),
                         ("particles", "35b", "control", ("clip-particles-light",), 1, 8, (), 360))
        first, second = groups["particles-seeds-0"], groups["particles-seeds-1"]
        self.assertEqual((first.name, first.owner, first.control, first.candidates, first.control_seeds, first.frames),
                         ("particles", "35b", "control", (), 4, 360))
        self.assertEqual(first.seeds, ("particles-control-0", "particles-control-1", "particles-control-2", "particles-control-3"))
        self.assertEqual((second.name, second.control_seeds, second.frames), ("particles", 4, 360))
        self.assertEqual(second.seeds, ("particles-control-4", "particles-control-5", "particles-control-6", "particles-control-7"))
        self.assertEqual(groups["blend"].candidates, ("clip-blend-orbit",))   # control: the particles section overwrote nothing
        self.assertEqual(groups["glass"].candidates, ("clip-glass-orbit",))
        self.assertEqual(groups["decal"].candidates, ("decal-custom",))

    def test_the_seed_block_refusals(self):
        for call in (lambda: f16_clip_check.particles_seed_group(1, 4), lambda: f16_clip_check.particles_seed_group(0, 3),
                     lambda: f16_clip_check.particles_seed_group(2, 3), lambda: f16_clip_check.particles_seed_group(-2, 4)):
            with self.assertRaises(ValueError):
                call()
        block = f16_clip_check.particles_seed_group(2, 2)   # control: an even first and an even count are accepted
        self.assertEqual(block.seeds, ("particles-control-2", "particles-control-3"))

    def test_the_default_group_set_is_the_registered_one(self):
        groups = f16_clip_check.particles_groups()
        self.assertEqual(sorted(groups), NAMES)
        for name in NAMES:
            self.assertEqual(groups[name].seeds, f16_clip_check.CLIP_GROUPS[name].seeds)
            self.assertEqual(groups[name].frames, 360)

    def test_a_reduced_group_set_carries_its_size(self):
        groups = f16_clip_check.particles_groups(W, H, FRAMES)
        self.assertEqual(sorted(groups), NAMES)
        self.assertEqual({groups[name].frames for name in NAMES}, {FRAMES})
        command = groups["particles"].cases(pathlib.Path("/o"), pathlib.Path("/b/phosphor"))[0]["command"]
        self.assertEqual(" ".join(command[1:]), form("/o/particles/clip-particles-light", 1, resolution="160x90", frames=FRAMES))


class Commands(Tmp):
    def cases(self, name):
        return f16_clip_check.CLIP_GROUPS[name].cases(pathlib.Path("/o"), pathlib.Path("/b/phosphor"))

    def test_the_candidate_and_the_reseed_case(self):
        cases = self.cases("particles")
        self.assertEqual([c["name"] for c in cases], ["clip-particles-light", "clip-particles-light-reseed"])
        self.assertEqual(" ".join(cases[0]["command"]), "/b/phosphor " + form("/o/particles/clip-particles-light", 1))
        self.assertEqual(" ".join(cases[1]["command"]),
                         "/b/phosphor " + form("/o/particles/clip-particles-light-reseed", 1, extra=" --debug-particles-corrupt reseed"))
        self.assertEqual([(c["folder"], c["env"]) for c in cases],
                         [("/o/particles/clip-particles-light", {}), ("/o/particles/clip-particles-light-reseed", {})])
        self.assertEqual(cases[1]["command"][-3:], ["--debug-particles-corrupt", "reseed", "--offscreen"])
        self.assertNotIn("--debug-particles-corrupt", cases[0]["command"])

    def test_every_control_seed_block_command(self):
        for block, name in ((0, "particles-seeds-0"), (1, "particles-seeds-1")):
            cases = self.cases(name)
            self.assertEqual(len(cases), 4)
            for i, case in enumerate(cases):
                k = block * 4 + i
                self.assertEqual(case["name"], f"particles-control-{k}")
                self.assertEqual(" ".join(case["command"]), "/b/phosphor " + form(f"/o/particles/particles-control-{k}", 1000 + k))
                self.assertEqual((case["folder"], case["env"]), (f"/o/particles/particles-control-{k}", {}))

    def test_the_commands_start_with_the_binary_and_end_offscreen(self):
        for name in NAMES:
            for case in self.cases(name):
                self.assertEqual(case["command"][0], "/b/phosphor")
                self.assertEqual(case["command"][-1], "--offscreen")
                self.assertEqual(case["command"].count("--lighting-seed"), 1)

    def test_a_folder_is_the_case_name_under_the_group_folder(self):
        # RB15: the reseed case is a sibling of the candidate (the ticket's `/reseed=1` would nest its folder inside the candidate's)
        cases = self.cases("particles")
        self.assertNotEqual(cases[0]["folder"], cases[1]["folder"])
        self.assertFalse(cases[1]["folder"].startswith(cases[0]["folder"] + "/"))


class Rois(unittest.TestCase):
    def test_the_rois_equal_the_typed_rectangles(self):
        self.assertEqual(f16_clip_check.particles_rois(), TYPED_ROIS)
        self.assertEqual(list(f16_clip_check.particles_rois()), ["lit sheet", "additive"])

    def test_the_canary_the_band_three_gives_other_rectangles(self):
        with mock.patch.object(f16_clip_check, "PARTICLES_BAND", 3):
            rois = f16_clip_check.particles_rois()
        self.assertEqual(rois, BAND_3_ROIS)
        self.assertNotEqual(rois, TYPED_ROIS)

    def test_the_configuration(self):
        config = f16_clip_check.particles_config()
        self.assertEqual([r["name"] for r in config["rois"]], ["lit sheet", "additive"])
        self.assertEqual([r["xywh"] for r in config["rois"]], [[282, 269, 716, 225], [706, 256, 192, 128]])
        self.assertEqual([r["scale"] for r in config["rois"]], [1.0, 1.0])
        self.assertEqual([r["ghost_metric"] for r in config["rois"]], ["error-change", "error-change"])
        self.assertEqual([r["require_change"] for r in config["rois"]], [True, True])
        for roi in config["rois"]:
            for field in f16_clip_check.THRESHOLD_FIELDS:
                self.assertEqual(roi["thresholds"][field], f13_f14_check.THRESHOLDS[field])
        self.assertEqual(config["events"], [])
        self.assertIs(config["frozen_before_run"], True)

    def test_a_reduced_size_keeps_the_rectangles_inside_the_image_and_a_tiny_one_is_refused(self):
        for name, (x, y, w, h) in f16_clip_check.particles_rois(W, H).items():
            self.assertGreaterEqual(x, 0, name)
            self.assertGreaterEqual(y, 0, name)
            self.assertGreaterEqual(w, 1, name)
            self.assertGreaterEqual(h, 1, name)
            self.assertLessEqual(x + w, W, name)
            self.assertLessEqual(y + h, H, name)
        with self.assertRaises(ValueError):
            f16_clip_check.particles_rois(8, 4)

    def test_the_two_rectangles_overlap(self):
        # RB7: the metric allows overlapping rectangles (one result per ROI); the additive box lies in front of the lit sheet's volume
        (lx, ly, lw, lh), (ax, ay, aw, ah) = TYPED_ROIS["lit sheet"], TYPED_ROIS["additive"]
        self.assertTrue(lx < ax + aw and ax < lx + lw and ly < ay + ah and ay < ly + lh)


KEY_NAME = "clip-particles-light"


class Key(Tmp):
    def test_the_registry(self):
        registry = f16_check.load_registry()
        spec = dict(registry.keys[KEY_NAME])
        self.assertEqual(spec.pop("module"), "35b")
        self.assertEqual(spec, {"gate": "temporal", "kind": "particles-clip", "owner": "35b", "threshold": None,
                                "controls": ["stale-clip", "reseed"], "scene": None, "gated": True})
        self.assertEqual(f16_check.key_state(registry, KEY_NAME), "active")
        self.assertEqual(f16_check.key_state(registry, "pending:temporal:35b"), "retired")
        self.assertEqual(registry.kinds["particles-clip"].__module__, "f16_keys_35b")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = f16_check.main(["--out", str(self.tmp / "plan"), "--only", KEY_NAME])
        self.assertEqual(code, 0)
        lines = stdout.getvalue().splitlines()
        self.assertEqual(lines[0], "# clip-particles-light: active (ticket 35b, gate temporal)")
        self.assertTrue(lines[1].startswith("NOT_EXECUTED"), lines[1])   # no bench scene: f16_check starts no process for it

    def test_the_kind_has_the_module_evaluator(self):
        key = load_module(KEY_PATH, "f16_keys_35b")
        self.assertEqual(sorted(key.KINDS), ["particles-clip"])
        self.assertIs(key.KINDS["particles-clip"], key.evaluate_particles_clip)


class Judge(Tmp):
    def setUp(self):
        super().setUp()
        self.small = f16_clip_check.particles_groups(width=W, height=H, frames=FRAMES)["particles"]
        self.key = load_module(KEY_PATH, "f16_keys_35b")

    def judge(self, root):
        return self.key.judge_particles(root, self.small)

    def test_a_good_run(self):
        root = self.tmp / "o1"
        build(root)
        result = self.judge(root)
        self.assertIs(result["pass"], True)
        self.assertIs(result["controls"]["stale-clip"]["fails_gate"], True)
        self.assertIs(result["controls"]["reseed"]["fails_gate"], True)
        self.assertEqual(result["seeds"]["names"], SEEDS)
        self.assertEqual((result["seeds"]["A"], result["seeds"]["B"]), (4, 4))
        flicker = result["controls"]["reseed"]["lit sheet"]["metrics"]["residual_flicker_mean"]
        self.assertAlmostEqual(flicker, 23 * 0.4 / 24, delta=1e-3)   # |+0.2 - (-0.2)| on 23 of the 24 frame pairs
        self.assertIs(result["controls"]["reseed"]["lit sheet"]["checks"]["flicker"], False)

    def test_a_reseed_clip_without_flicker_does_not_exceed_the_bound(self):
        root = self.tmp / "o2"
        build(root, reseed=lambda n: pattern(n))
        result = self.judge(root)
        self.assertIs(result["controls"]["reseed"]["fails_gate"], False)
        self.assertIs(result["controls"]["stale-clip"]["fails_gate"], True)
        self.assertIs(result["pass"], True)

    def test_a_biased_candidate_fails(self):
        root = self.tmp / "o3"
        build(root, candidate=lambda n: pattern(n, 0.2))
        result = self.judge(root)
        self.assertIs(result["pass"], False)
        self.assertIn("lit sheet.worst_frame", result["reason"])
        self.assertNotIn("invalid", result)

    def test_a_control_that_is_not_converged_judges_nothing(self):
        root = self.tmp / "o4"
        build(root, half_a=lambda n: pattern(n, 0.1), half_b=lambda n: pattern(n, -0.1))
        result = self.judge(root)
        self.assertIs(result["pass"], False)
        self.assertIn("not converged", result["reason"])
        self.assertEqual(result["controls"], {"stale-clip": {"fails_gate": False, "reason": "not judged"},
                                              "reseed": {"fails_gate": False, "reason": "not judged"}})

    def test_invalid_runs(self):
        cases = {
            "a reseed log with a fallback draw": (dict(reseed_log=LOG_LINES.replace("fallbacks 0 (draws 0)", "fallbacks 0 (draws 1)")),
                                                  "clip-particles-light-reseed: fallback draws 1"),
            "a candidate whose particles are not effective": (dict(candidate_report={"particles": {"effective": False}}),
                                                              "clip-particles-light: report.json particles.effective is not true"),
            "a reseed report without a particles object": (dict(reseed_report={"transparency": {"pass_present": True}}),
                                                           "clip-particles-light-reseed: report.json particles.effective is not true"),
            "a control state with three seeds in half A": (dict(state=(3, 4)), "seeds: control-state is not the complete seed set"),
            "a control state with seven names": (dict(names=tuple(SEEDS[:7])), "seeds: control-state is not the complete seed set"),
            "no reseed case": (dict(reseed=None), "clip-particles-light-reseed: no log.txt"),
        }
        for index, (label, (options, reason)) in enumerate(cases.items()):
            with self.subTest(label):
                root = self.tmp / f"o5-{index}"
                build(root, **options)
                result = self.judge(root)
                self.assertIs(result["invalid"], True)
                self.assertIs(result["pass"], False)
                self.assertIn(reason, result["reason"])

    def test_a_short_candidate_clip_is_invalid(self):
        root = self.tmp / "o6"
        group_dir = build(root)
        sorted((group_dir / CANDIDATE / "linear").glob("frame-*.pfm"))[-1].unlink()   # the candidate clip loses its last frame
        result = self.judge(root)
        self.assertIs(result["invalid"], True)
        self.assertIn(f"clip-particles-light: {FRAMES - 1} linear frames, expected {FRAMES}", result["reason"])

    def test_an_empty_folder_is_an_invalid_run_not_an_exception(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        result = self.judge(empty)
        self.assertIs(result["invalid"], True)
        self.assertIs(result["pass"], False)

    def test_an_exception_is_an_invalid_run(self):
        root = self.tmp / "o7"
        build(root)
        with mock.patch.object(f16_clip_check, "evaluate", side_effect=RuntimeError("boom")):
            result = self.judge(root)
        self.assertIs(result["invalid"], True)
        self.assertIn("RuntimeError: boom", result["reason"])

    def test_the_evaluator_judges_the_clip_particles_folder(self):
        good = self.tmp / "good"
        build(good / "clip-particles")
        with mock.patch.dict(f16_clip_check.CLIP_GROUPS, {"particles": self.small}):
            result = self.key.evaluate_particles_clip({"out": str(good)}, "clip-particles-light", {}, good)
        self.assertIs(result["pass"], True)
        self.assertTrue(result["note"].endswith("clip-particles"), result["note"])

    def test_the_evaluator_never_raises_without_a_folder(self):
        with mock.patch.dict(f16_clip_check.CLIP_GROUPS, {"particles": self.small}):
            result = self.key.evaluate_particles_clip({"out": str(self.tmp / "missing")}, "clip-particles-light", {}, self.tmp)
        self.assertIs(result["invalid"], True)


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

    def test_two_blocks_then_particles(self):
        groups, fake, out = f16_clip_check.particles_groups(width=W, height=H, frames=FRAMES), ParticlesFake(), self.tmp / "out"
        for b in range(2):
            code, _, _ = self.invoke(out, fake, groups, "--run", "--only", f"particles-seeds-{b}")
            self.assertIn(code, (0, 3), b)
        code, stdout, _ = self.invoke(out, fake, groups, "--run", "--only", "particles")
        self.assertEqual(code, 0)
        self.assertIn("CLIPS_PASS", stdout)
        self.assertEqual(len(fake.calls), 10)
        self.assertEqual([name for name, _ in fake.calls], SEEDS + [CANDIDATE, RESEED])
        self.assertEqual([c[1][c[1].index("--lighting-seed") + 1] for c in fake.calls], [str(1000 + k) for k in range(8)] + ["1", "1"])
        self.assertEqual([("--debug-particles-corrupt" in command) for _, command in fake.calls], [False] * 9 + [True])
        result = load_module(KEY_PATH, "f16_keys_35b").judge_particles(out, groups["particles"])
        self.assertIs(result["pass"], True)
        self.assertIs(result["controls"]["stale-clip"]["fails_gate"], True)
        self.assertIs(result["controls"]["reseed"]["fails_gate"], True)

    def test_a_synthetic_converged_clip_passes_and_a_stale_one_fails_through_the_clip_tool(self):
        small = f16_clip_check.particles_groups(width=W, height=H, frames=FRAMES)
        good, stale = self.tmp / "good", self.tmp / "stale"
        build(good)
        build(stale, candidate=lambda n: pattern(max(n - 1, 0)))   # exactly `stale_clip`'s delay of one frame
        for root, expected, status in ((good, 0, "CLIPS_PASS"), (stale, 1, "CLIPS_FAIL")):
            stdout = io.StringIO()
            with mock.patch.dict(f16_clip_check.CLIP_GROUPS, small), contextlib.redirect_stdout(stdout):
                code = f16_clip_check.run(["--evaluate", "--only", "particles", "--out", str(root)])
            self.assertEqual(code, expected, status)
            self.assertIn(status, stdout.getvalue())


class Section(unittest.TestCase):
    def test_the_insertion(self):
        text = CLIP_PATH.read_text()
        self.assertEqual(text.count(PARTICLES_HEADER), 1)
        self.assertEqual(text.count(PARTICLES_REGISTRATION), 1)
        self.assertLess(text.index(BLEND_HEADER), text.index(PARTICLES_HEADER))
        self.assertLess(text.index(GLASS_REGISTRATION), text.index(PARTICLES_HEADER))
        self.assertLess(text.index(PARTICLES_HEADER), text.index(DECAL_HEADER))
        self.assertLess(text.index(PARTICLES_HEADER), text.index(PARTICLES_REGISTRATION))
        self.assertLess(text.index(PARTICLES_REGISTRATION), text.index(DECAL_HEADER))
        self.assertEqual(last_line_before_main(text), REGISTRATION)   # 42b's registration stays the last line before the main guard
        self.assertEqual(text.count("\n\n\n" + DECAL_HEADER), 1)      # two blank lines before 42b's header
        before = text[:text.index(DECAL_HEADER)]
        self.assertTrue(before.endswith(PARTICLES_REGISTRATION + "\n\n\n"))

    def test_the_canary_a_section_after_42bs_registration_is_caught(self):
        text = CLIP_PATH.read_text()
        broken = text.replace('if __name__ == "__main__":', "x = 1\n\nif __name__ == \"__main__\":")
        self.assertNotEqual(last_line_before_main(broken), REGISTRATION)
        moved = text.replace(PARTICLES_REGISTRATION + "\n\n\n", "", 1).replace('if __name__ == "__main__":',
                                                                                PARTICLES_REGISTRATION + '\n\n\nif __name__ == "__main__":')
        self.assertNotEqual(last_line_before_main(moved), REGISTRATION)
        self.assertGreater(moved.index(PARTICLES_REGISTRATION), moved.index(DECAL_HEADER))   # the section's registration sits after 42b's header


if __name__ == "__main__":
    started = time.time()
    program = unittest.main(verbosity=1, exit=False)
    print(f"test duration {time.time() - started:.1f} s")
    raise SystemExit(0 if program.result.wasSuccessful() else 1)
