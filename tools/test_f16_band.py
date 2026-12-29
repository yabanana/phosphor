#!/usr/bin/env python3
"""Tests for tools/f16_band.py (01a).  No GPU: reports are synthetic, the "binaries" of the run tests are small Python
scripts that write a prepared report.  Every child environment is built explicitly (see child_env).

Test-only variable F16_BAND_TEST_NO_REVERSE=1 (documented in f16_band.py) keeps replica 2 in the A B order; the schedule test
then prints exactly one stdout line `FAIL: schedule-replica-2-not-reversed` and the file exits 1: the control of gate 01a-UNIT.
Only the schedule test is affected by the variable."""
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_band  # noqa: E402,F401  (importable module is part of the contract)
import gpu_lock  # noqa: E402

TOOL = HERE / "f16_band.py"
REPLICAS = 5
NO_REVERSE_LINE = "FAIL: schedule-replica-2-not-reversed"


def child_env(lock_file, ps_file=None, quiet_ps_file=None, weight=None):
    """Explicit child environment: no heavy-lock variables of the caller, a temporary lock file, test process lists."""
    env = dict(os.environ)
    for key in (*gpu_lock.HELD, "F16_HEAVY_LOCK_HOLDER", "F16_GPU_LOCK_FILE", "F16_GPU_LOCK_PS_FILE", "F16_QUIET_GATE_PS_FILE"):
        env.pop(key, None)
    env["F16_GPU_LOCK_FILE"] = str(lock_file)
    if ps_file is not None:
        env["F16_GPU_LOCK_PS_FILE"] = str(ps_file)
    if quiet_ps_file is not None:
        env["F16_QUIET_GATE_PS_FILE"] = str(quiet_ps_file)
    if weight is not None:
        env["F16_HEAVY_LOCK_WEIGHT"] = str(weight)
    return env


def report(p50=9.0, p95=10.0, alloc=0, fallback=0, misses=0, overflow=0, passes=None, memory=None):
    r = {"schema_version": 13, "gpu_allocations": alloc,
         "frame_ms": {"p50": p50 + 1, "p95": p95 + 1},
         "gpu_ms": {"p50": p50, "p95": p95},
         "passes": [{"name": name, "gpu_ms": {"p50": v[0], "p95": v[1]}} for name, v in (passes or {}).items()],
         "pipelines": {"measured": {"requests": 0, "archiveMisses": misses, "compilerCalls": 0, "fallbackDraws": fallback,
                                    "renderThreadCompiles": 0}},
         "meshlets": {"overflow_frames": overflow}}
    if memory is not None:
        r["memory"] = {"categories": {name: {"bytes_max": value} for name, value in memory.items()}}
    return r


def write_arm(directory, arm, reports):
    for replica, rep in enumerate(reports, start=1):
        (Path(directory) / f"r{replica}-{arm}.json").write_text(json.dumps(rep))


def series(p95s, **kw):
    return [report(p50=p - 1.0, p95=p, **kw) for p in p95s]


class BandBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.lock = self.dir / "gpu.lock"
        self.ps = self.dir / "ps.txt"
        self.ps.write_text("")
        self.empty = self.dir / "empty.txt"
        self.empty.write_text("")
        self.holder = None

    def tearDown(self):
        if self.holder is not None:
            self.holder.close()
        self.tmp.cleanup()

    def band(self, args, env=None):
        env = env if env is not None else child_env(self.lock, self.ps, self.ps)
        done = subprocess.run([sys.executable, "-I", str(TOOL)] + [str(a) for a in args], capture_output=True, text=True,
                              timeout=120, env=env)
        return done.returncode, done.stdout, done.stderr

    def out_dir(self, name="out"):
        path = self.dir / name
        path.mkdir()
        return path

    def summarize(self, out, *extra):
        return self.band(["summarize", "--out", out] + list(extra))


class PlanTest(BandBase):
    def plan_lines(self, args):
        rc, out, _ = self.band(["plan"] + args)
        self.assertEqual(rc, 0)
        orders = []
        for line in out.splitlines():
            if line.startswith("replica "):
                orders.append(line.split(":", 1)[1].split())
        return orders

    def test_schedule_two_arms_is_reversed_every_replica(self):
        orders = self.plan_lines(["--arm", "A=x", "--arm", "B=y"])
        expected = [["A", "B"], ["B", "A"], ["A", "B"], ["B", "A"], ["A", "B"]]
        if len(orders) > 1 and orders[1] != list(reversed(orders[0])):
            print(NO_REVERSE_LINE)  # the control of gate 01a-UNIT: exactly this stdout line
            self.fail("replica 2 is not the reverse of replica 1")
        self.assertEqual(orders, expected)

    def test_schedule_three_arms_reverses_the_whole_order(self):
        orders = self.plan_lines(["--arm", "a=x", "--arm", "b=y", "--arm", "c=z"])
        self.assertEqual(orders[0], ["a", "b", "c"])
        self.assertEqual(orders[1], ["c", "b", "a"])
        self.assertEqual(orders[4], ["a", "b", "c"])

    def test_replicas_must_be_odd_and_at_least_five(self):
        base = ["plan", "--arm", "a=x", "--arm", "b=y"]
        self.assertEqual(self.band(base + ["--replicas", "3"])[0], 2)
        self.assertEqual(self.band(base + ["--replicas", "6"])[0], 2)
        self.assertEqual(self.band(base + ["--replicas", "7"])[0], 0)

    def test_two_arms_with_distinct_names_are_required(self):
        self.assertEqual(self.band(["plan", "--arm", "a=x"])[0], 2)
        self.assertEqual(self.band(["plan", "--arm", "a=x", "--arm", "a=y"])[0], 2)
        self.assertEqual(self.band(["plan", "--arm", "nobinary", "--arm", "b=y"])[0], 2)

    def test_default_scene_is_the_d2_command(self):
        sponza = self.dir / "Sponza.gltf"
        rc, out, _ = self.band(["plan", "--commands", "--sponza", sponza, "--arm", "a=bin_a,--debug-gpu-cost,64", "--arm", "b=bin_b"])
        self.assertEqual(rc, 0)
        for token in ("--bench 4", "--render-path visibility", "--geometry-path mesh", "--gi-grid 16x8x16", "--frames 256",
                      "--warmup 128", "--gpu-timing-serial", "--day-length 64", "--resolution 1920x1080", str(sponza),
                      "--debug-gpu-cost 64"):
            self.assertIn(token, out)

    def test_scene_args_file_replaces_the_d2_command(self):
        scene = self.dir / "scene.txt"
        scene.write_text("--fixture-flag\n--bench\n9\n--frames\n300\n--warmup\n84\n--offscreen\n")
        rc, out, _ = self.band(["plan", "--commands", "--scene-args", scene, "--arm", "a=x", "--arm", "b=y"])
        self.assertEqual(rc, 0)
        self.assertIn("--fixture-flag --bench 9 --frames 300 --warmup 84 --offscreen", out)
        self.assertNotIn("--bench 4", out)
        self.assertNotIn("--gi-grid", out)


class R18Test(BandBase):
    def refused(self, *arm_tail, scene_lines=None):
        args = ["plan", "--arm", "a=x", "--arm", "b=y" + "".join("," + t for t in arm_tail)]
        if scene_lines is not None:
            scene = self.dir / "scene.txt"
            scene.write_text("\n".join(scene_lines) + "\n")
            args += ["--scene-args", scene]
        return self.band(args)[0]

    def test_self_checks_and_corruptions_are_refused_with_exit_2(self):
        for flag in ("--debug-particles", "--debug-particles-dump", "--debug-decals", "--debug-meshlets", "--debug-gpu-scene",
                     "--debug-lighting", "--debug-rt", "--debug-lobe-guide", "--debug-meshlets-corrupt",
                     "--debug-gpu-scene-corrupt", "--debug-anything-corrupt"):
            self.assertEqual(self.refused(flag, "300"), 2, flag)

    def test_equals_form_is_refused_too(self):
        self.assertEqual(self.refused("--debug-particles=300"), 2)

    def test_scene_args_are_checked(self):
        self.assertEqual(self.refused(scene_lines=["--debug-lighting", "1", "--frames", "10", "--warmup", "1"]), 2)

    def test_presence_forcing_flags_stay_allowed(self):
        self.assertEqual(self.refused("--debug-opaque-pyramid"), 0)
        self.assertEqual(self.refused("--debug-gpu-cost", "64"), 0)
        self.assertEqual(self.refused("--debug-oit-burst"), 0)

    def test_opaque_depth_period_must_lie_beyond_the_run(self):
        self.assertEqual(self.refused("--debug-opaque-depth", "1000"), 0)
        self.assertEqual(self.refused("--debug-opaque-depth", "385"), 0)
        self.assertEqual(self.refused("--debug-opaque-depth", "384"), 2)
        self.assertEqual(self.refused("--debug-opaque-depth", "300"), 2)

    def test_opaque_depth_uses_the_frames_of_the_scene_args(self):
        lines = ["--frames", "100", "--warmup", "20", "--offscreen"]
        self.assertEqual(self.refused("--debug-opaque-depth", "120", scene_lines=lines), 2)
        self.assertEqual(self.refused("--debug-opaque-depth", "121", scene_lines=lines), 0)


class SummarizeTest(BandBase):
    def pair(self, a_p95, b_p95, name_b="b", **kw_b):
        out = self.out_dir()
        write_arm(out, "a", series(a_p95))
        write_arm(out, name_b, series(b_p95, **kw_b))
        return out

    def test_aa_inside_the_band_exits_0_and_prints_deltas_and_spread(self):
        out = self.pair([10.0] * 5, [10.02, 10.01, 10.03, 9.98, 10.02], name_b="b")
        rc, text, _ = self.summarize(out)
        self.assertEqual(rc, 0, text)
        for value in ("+0.020", "+0.010", "+0.030", "-0.020"):
            self.assertIn(value, text)
        self.assertRegex(text, r"spread[^\n]*0\.05")
        self.assertRegex(text, r"median[^\n]*\+0\.020")

    def test_band_exceeded_exits_1(self):
        out = self.pair([10.0] * 5, [10.15] * 5)
        rc, text, _ = self.summarize(out)
        self.assertEqual(rc, 1, text)

    def test_two_sided_option_catches_a_negative_shift(self):
        out = self.pair([10.0] * 5, [9.8] * 5)
        self.assertEqual(self.summarize(out)[0], 0)
        self.assertEqual(self.summarize(out, "--two-sided")[0], 1)

    def test_control_arm_outside_the_band_exits_1_and_inside_exits_3(self):
        out = self.out_dir("c1")
        write_arm(out, "base", series([10.0] * 5))
        write_arm(out, "cost", series([10.3] * 5))
        rc, text, _ = self.summarize(out, "--control", "cost")
        self.assertEqual(rc, 1, text)
        out = self.out_dir("c2")
        write_arm(out, "base", series([10.0] * 5))
        write_arm(out, "cost", series([10.02] * 5))
        self.assertEqual(self.summarize(out, "--control", "cost")[0], 3)

    def test_absolute_limit_applies_to_the_first_arm(self):
        out = self.pair([17.0] * 5, [17.0] * 5)
        self.assertEqual(self.summarize(out)[0], 1)
        out = self.out_dir("ok")
        write_arm(out, "a", series([16.5] * 5))
        write_arm(out, "b", series([16.5] * 5))
        self.assertEqual(self.summarize(out)[0], 0)

    def test_budget_mode_p50_verdict(self):
        out = self.out_dir("ok")
        write_arm(out, "a", [report(p50=5.0, p95=9.0) for _ in range(5)])
        write_arm(out, "b", [report(p50=5.30, p95=9.0) for _ in range(5)])
        rc, text, _ = self.summarize(out, "--statistic", "p50", "--budget-ms", "0.40")
        self.assertEqual(rc, 0, text)
        self.assertIn("+0.300", text)
        out = self.out_dir("over")
        write_arm(out, "a", [report(p50=5.0, p95=9.0) for _ in range(5)])
        write_arm(out, "b", [report(p50=5.50, p95=9.0) for _ in range(5)])
        rc, text, _ = self.summarize(out, "--statistic", "p50", "--budget-ms", "0.40")
        self.assertEqual(rc, 1, text)

    def test_invalid_runs_exit_6(self):
        for kw in ({"alloc": 1}, {"fallback": 1}, {"misses": 1}, {"overflow": 1}):
            out = self.out_dir("bad" + next(iter(kw)))
            write_arm(out, "a", series([10.0] * 5))
            write_arm(out, "b", series([10.0] * 5, **kw))
            self.assertEqual(self.summarize(out)[0], 6, kw)

    def test_incomplete_schedule_exits_6(self):
        out = self.out_dir()
        write_arm(out, "a", series([10.0] * 5))
        write_arm(out, "b", series([10.0] * 4))
        self.assertEqual(self.summarize(out)[0], 6)

    def test_per_pass_statistic_finds_the_known_cost_pass_only_in_its_own_row(self):
        out = self.out_dir()
        write_arm(out, "a", [report(passes={"Known cost": (0.01, 0.02), "Other": (2.0, 2.5)}) for _ in range(5)])
        write_arm(out, "b", [report(passes={"Known cost": (0.31, 0.33), "Other": (2.0, 2.5)}) for _ in range(5)])
        rc, text, _ = self.summarize(out, "--statistic", "p50", "--pass", "Known cost", "--budget-ms", "0.10")
        self.assertEqual(rc, 1, text)
        self.assertIn("+0.300", text)
        rc, text, _ = self.summarize(out, "--statistic", "p50", "--pass", "Other", "--budget-ms", "0.10")
        self.assertEqual(rc, 0, text)
        self.assertIn("+0.000", text)

    def test_pass_missing_from_an_arm_exits_6(self):
        out = self.out_dir()
        write_arm(out, "a", [report(passes={"Other": (2.0, 2.5)}) for _ in range(5)])
        write_arm(out, "b", [report(passes={"Other": (2.0, 2.5), "Known cost": (0.3, 0.3)}) for _ in range(5)])
        self.assertEqual(self.summarize(out, "--statistic", "p50", "--pass", "Known cost", "--budget-ms", "1")[0], 6)

    def test_forbid_pass_arm_contributes_zero(self):
        out = self.out_dir()
        write_arm(out, "a", [report(passes={"Other": (2.0, 2.5)}) for _ in range(5)])
        write_arm(out, "b", [report(passes={"Other": (2.0, 2.5), "Transparency": (0.35, 0.40)}) for _ in range(5)])
        args = ["--statistic", "p50", "--pass", "Transparency"]
        rc, text, _ = self.summarize(out, *args, "--budget-ms", "1", "--forbid-pass", "a=Transparency")
        self.assertEqual(rc, 0, text)
        self.assertIn("+0.350", text)
        rc, text, _ = self.summarize(out, *args, "--budget-ms", "0.20", "--forbid-pass", "a=Transparency")
        self.assertEqual(rc, 1, text)
        self.assertEqual(self.summarize(out, *args, "--budget-ms", "1")[0], 6, "without --forbid-pass the absent pass is invalid")

    def test_forbid_pass_exits_6_when_the_arm_lists_the_pass(self):
        out = self.out_dir()
        write_arm(out, "a", [report(passes={"Transparency": (0.1, 0.1)}) for _ in range(5)])
        write_arm(out, "b", [report() for _ in range(5)])
        self.assertEqual(self.summarize(out, "--forbid-pass", "a=Transparency")[0], 6)
        self.assertEqual(self.summarize(out)[0], 0)

    def test_memory_categories_are_printed_per_arm_and_as_a_delta(self):
        out = self.out_dir()
        write_arm(out, "a", [report(memory={"textures": 1048576}) for _ in range(5)])
        write_arm(out, "b", [report(memory={"textures": 3145728}) for _ in range(5)])
        rc, text, _ = self.summarize(out)
        self.assertEqual(rc, 0, text)
        self.assertIn("textures", text)
        self.assertIn("+2.00 MiB", text)

    def test_aba_estimator_only_on_request(self):
        out = self.pair([10.0] * 5, [10.02] * 5)
        self.assertNotIn("ABA estimator", self.summarize(out)[1])
        rc, text, _ = self.summarize(out, "--estimator", "aba")
        self.assertEqual(rc, 0)
        self.assertIn("ABA estimator", text)

    def test_sentinel_passes_are_printed(self):
        out = self.out_dir()
        passes = {"Physical sky and aerial perspective": (0.5, 0.6), "F13 reflection sample 0": (0.7, 0.8)}
        write_arm(out, "a", [report(passes=passes) for _ in range(5)])
        write_arm(out, "b", [report(passes=passes) for _ in range(5)])
        text = self.summarize(out)[1]
        self.assertIn("sky", text.lower())
        self.assertIn("0.600", text)
        self.assertIn("0.800", text)

    def test_disturbed_record_is_void_exit_7(self):
        out = self.pair([10.0] * 5, [10.0] * 5)
        (out / "quiet.json").write_text(json.dumps({"ran": True, "disturbed": True, "busy_seen": ["python3:99"], "exit": 0}))
        rc, text, _ = self.summarize(out)
        self.assertEqual(rc, 7)
        self.assertIn("VOID", text)
        self.assertIn("python3:99", text)
        (out / "quiet.json").write_text(json.dumps({"ran": True, "disturbed": False, "busy_seen": [], "exit": 0}))
        self.assertEqual(self.summarize(out)[0], 0)

    def test_quiet_option_names_another_record(self):
        out = self.pair([10.0] * 5, [10.0] * 5)
        record = self.dir / "elsewhere.json"
        record.write_text(json.dumps({"ran": True, "disturbed": True, "busy_seen": ["x:99"], "exit": 0}))
        rc, text, _ = self.summarize(out, "--quiet", record)
        self.assertEqual(rc, 7)
        self.assertIn("VOID", text)

    def test_void_names_who_caused_the_load_without_relaxing_the_verdict(self):
        out = self.pair([10.0] * 5, [10.0] * 5)
        (out / "quiet.json").write_text(json.dumps({
            "ran": True, "disturbed": True, "busy_seen": ["WindowServer:55"], "busy_during_runs": ["WindowServer:55"],
            "busy_between_runs": [], "exit": 0}))
        rc, text, _ = self.summarize(out)
        self.assertEqual(rc, 7)
        self.assertIn("attribution: WindowServer busy only while a renderer of this window ran", text)
        self.assertIn("--offscreen", text)
        (out / "quiet.json").write_text(json.dumps({
            "ran": True, "disturbed": True, "busy_seen": ["WindowServer:55"], "busy_during_runs": ["WindowServer:55"],
            "busy_between_runs": ["WindowServer:52"], "exit": 0}))
        rc, text, _ = self.summarize(out)
        self.assertEqual(rc, 7, "an external load is a void window as well")
        self.assertIn("WindowServer busy between the runs (external load)", text)
        self.assertNotIn("busy only while", text)


class OffscreenRuleTest(BandBase):
    """Directive R27: a timing window never presents (24.22.a8 was VOID three times on WindowServer 50-57 %)."""

    def scene(self, *tokens):
        path = self.dir / "scene.txt"
        path.write_text("\n".join(tokens) + "\n")
        return path

    def plan(self, scene, *arm_b_tail, extra=()):
        arms = ["--arm", "a=x", "--arm", "b=y" + "".join("," + t for t in arm_b_tail)]
        return self.band(["plan", "--scene-args", scene, *arms, *extra])

    def test_a_windowed_scene_is_refused_with_exit_2_and_names_the_reason(self):
        rc, _, err = self.plan(self.scene("--bench", "2", "--frames", "256", "--warmup", "128", "--no-vsync"))
        self.assertEqual(rc, 2)
        self.assertIn("--offscreen", err)
        self.assertIn("R27", err)

    def test_offscreen_in_the_scene_or_in_every_arm_is_accepted(self):
        self.assertEqual(self.plan(self.scene("--offscreen", "--frames", "256", "--warmup", "128"))[0], 0)
        windowed = self.scene("--frames", "256", "--warmup", "128")
        arms = ["--arm", "a=x,--offscreen", "--arm", "b=y,--offscreen"]
        self.assertEqual(self.band(["plan", "--scene-args", windowed, *arms])[0], 0)
        self.assertEqual(self.band(["plan", "--scene-args", windowed, "--arm", "a=x,--offscreen", "--arm", "b=y"])[0], 2,
                         "one windowed arm is enough to bias the pair")

    def test_the_equals_form_is_recognised_and_a_lookalike_is_not(self):
        self.assertEqual(self.plan(self.scene("--offscreen=1", "--frames", "1", "--warmup", "1"))[0], 0)
        self.assertEqual(self.plan(self.scene("--offscreen-x", "--frames", "1", "--warmup", "1"))[0], 2)

    def test_allow_windowed_lifts_the_rule(self):
        rc, _, _ = self.plan(self.scene("--frames", "256", "--warmup", "128"), extra=["--allow-windowed"])
        self.assertEqual(rc, 0)

    def test_the_d2_default_scene_is_offscreen(self):
        self.assertIn("--offscreen", f16_band.D2_SCENE_ARGS)

    def test_the_tiny_quad_file_is_offscreen(self):
        text = (HERE / "testdata" / "f16_tiny_quad_scene_args.txt").read_text().split()
        self.assertIn("--offscreen", text)


def tiny_arm(frame, transparency=None, composite=None, known=None, memory=None):
    """One report of the tiny-quad rig: the frame GPU p50, the F16 units when the arm lists them, the known-cost sentinel."""
    passes = {"Material resolve": (0.05, 0.06)}
    if transparency is not None:
        passes["Transparency"] = (transparency, transparency + 0.01)
    if composite is not None:
        passes["Transparency composite"] = (composite, composite + 0.01)
    if known is not None:
        passes["Known cost"] = (known, known + 0.01)
    return report(p50=frame, p95=frame + 0.05, passes=passes, memory=memory)


class TinyRigJudgingTest(BandBase):
    """The judging of the tiny-quad window (24.22.a8): frame row + unit sum + memory + A/A noise + a control, one window."""
    ARGS = ["--statistic", "p50", "--budget-ms", "0.40", "--pass", "Transparency", "--pass", "Transparency composite", "--sum-passes",
            "--with-frame", "--memory-budget-mib", "20", "--aa", "aa", "--control", "ctl", "--controls-apart",
            "--forbid-pass", "bg=Transparency", "--forbid-pass", "bg=Transparency composite",
            "--forbid-pass", "aa=Transparency", "--forbid-pass", "aa=Transparency composite",
            "--forbid-pass", "ctl=Transparency", "--forbid-pass", "ctl=Transparency composite"]
    MIB = 1048576

    def window(self, quad_shift=0.15, quad_units=(0.066, 0.026), aa_shift=0.002, ctl_shift=0.72, quad_memory=6 * 1048576, name="w"):
        out = self.out_dir(name)
        base = 1.31
        write_arm(out, "bg", [tiny_arm(base, known=1.05, memory={"Scene": 100 * self.MIB}) for _ in range(5)])
        write_arm(out, "aa", [tiny_arm(base + aa_shift, known=1.05, memory={"Scene": 100 * self.MIB}) for _ in range(5)])
        write_arm(out, "quad", [tiny_arm(base + quad_shift, *quad_units, known=1.05, memory={"Scene": 100 * self.MIB + quad_memory})
                                for _ in range(5)])
        write_arm(out, "ctl", [tiny_arm(base + ctl_shift, known=1.77, memory={"Scene": 100 * self.MIB}) for _ in range(5)])
        (out / "meta.json").write_text(json.dumps({"order": ["bg", "aa", "quad", "ctl"], "scene_args": True}))
        return out

    def test_met_window_exits_0_with_the_control_detected_and_prints_every_row(self):
        rc, text, _ = self.summarize(self.window(), *self.ARGS)
        self.assertEqual(rc, 0, text)
        self.assertIn("frame GPU time (p50)", text)
        self.assertIn("pass sum 'Transparency' + 'Transparency composite' (p50)", text)
        self.assertIn("verdict quad: met", text)
        self.assertIn("verdict ctl (control): outside the budget (detected, as it must be)", text)
        self.assertRegex(text, r"control ctl: \+0\.000 ms on this row \(printed, not judged")
        self.assertIn("A/A aa - bg: +0.002 ms against the noise limit 0.133 ms (limit / 3): within", text)
        self.assertRegex(text, r"memory total delta \(quad - bg\): median \+6\.00 MiB over the categories; budget 20 MiB: met")
        self.assertIn("known p50 1.05", text)
        self.assertIn("result: met", text)

    def test_a_frame_delta_over_the_budget_exits_1_even_when_the_units_are_small(self):
        rc, text, _ = self.summarize(self.window(quad_shift=0.45), *self.ARGS)
        self.assertEqual(rc, 1, text)
        self.assertIn("verdict quad: exceeded (+0.450 against 0.400 ms)", text)

    def test_a_unit_sum_over_the_budget_exits_1_with_a_small_frame_delta(self):
        rc, text, _ = self.summarize(self.window(quad_shift=0.30, quad_units=(0.36, 0.08)), *self.ARGS)
        self.assertEqual(rc, 1, text)
        self.assertRegex(text, r"verdict quad: exceeded \(\+0\.440 against 0\.400 ms\)")

    def test_the_unit_sum_is_the_sum_not_each_pass_alone(self):
        # 0.30 + 0.15 = 0.45 > 0.40 although neither pass alone exceeds it
        rc, text, _ = self.summarize(self.window(quad_shift=0.1, quad_units=(0.30, 0.15)), *self.ARGS)
        self.assertEqual(rc, 1, text)
        rc, text, _ = self.summarize(self.window(quad_shift=0.1, quad_units=(0.30, 0.09), name="w2"), *self.ARGS)
        self.assertEqual(rc, 0, text)

    def test_memory_over_the_budget_exits_1_and_missing_memory_is_invalid(self):
        rc, text, _ = self.summarize(self.window(quad_memory=25 * self.MIB), *self.ARGS)
        self.assertEqual(rc, 1, text)
        self.assertIn("budget 20 MiB: exceeded", text)
        out = self.window(name="nomem")
        for path in out.glob("r*-*.json"):
            data = json.loads(path.read_text())
            data.pop("memory", None)
            path.write_text(json.dumps(data))
        rc, text, _ = self.summarize(out, *self.ARGS)
        self.assertEqual(rc, 6, text)
        self.assertIn("--memory-budget-mib needs memory.categories", text)

    def test_an_ab_noise_at_the_limit_over_three_makes_the_window_void(self):
        rc, text, _ = self.summarize(self.window(aa_shift=0.14), *self.ARGS)
        self.assertEqual(rc, 7, text)
        self.assertIn("NOISY", text)
        self.assertIn("VOID (A/A noise)", text)
        rc, text, _ = self.summarize(self.window(aa_shift=0.13, name="w2"), *self.ARGS)
        self.assertEqual(rc, 0, text)
        rc, text, _ = self.summarize(self.window(aa_shift=-0.14, name="w3"), *self.ARGS)
        self.assertEqual(rc, 7, "the A/A rule is two-sided")

    def test_a_control_that_did_not_shift_the_frame_exits_3(self):
        rc, text, _ = self.summarize(self.window(ctl_shift=0.02), *self.ARGS)
        self.assertEqual(rc, 3, text)
        self.assertIn("verdict ctl (control): inside the budget (the control did not shift the statistic)", text)

    def test_noise_wins_over_a_control_inside(self):
        rc, _, _ = self.summarize(self.window(ctl_shift=0.02, aa_shift=0.2), *self.ARGS)
        self.assertEqual(rc, 7)

    def test_without_controls_apart_a_control_is_judged_on_every_row(self):
        # the classic semantics: the known cost does not move the unit sum, so the control is inside on that row (exit 3)
        args = [a for a in self.ARGS if a != "--controls-apart"]
        rc, text, _ = self.summarize(self.window(), *args)
        self.assertEqual(rc, 3, text)
        # frame row only: a detected control is outside the budget, which is exit 1 ("the tool reports the shift")
        args = [a for a in args if a not in ("--pass", "Transparency", "Transparency composite", "--sum-passes", "--with-frame")]
        args = [a for a in args if not a.startswith(("bg=", "aa=", "ctl="))]
        args = [a for a in args if a != "--forbid-pass"]
        rc, text, _ = self.summarize(self.window(name="frame-only"), *args)
        self.assertEqual(rc, 1, text)

    def test_a_listed_unit_in_the_arm_that_must_not_have_it_is_invalid(self):
        out = self.window()
        write_arm(out, "bg", [tiny_arm(1.31, 0.07, 0.03, known=1.05, memory={"Scene": 100 * self.MIB}) for _ in range(5)])
        self.assertEqual(self.summarize(out, *self.ARGS)[0], 6)

    def test_the_options_are_stored_with_the_window_and_repeated_by_summarize(self):
        out = self.window()
        stored = {"statistic": "p50", "passes": ["Transparency", "Transparency composite"], "budget_ms": 0.4, "sum_passes": True,
                  "with_frame": True, "memory_budget_mib": 20, "aa": ["aa"], "control": ["ctl"], "controls_apart": True,
                  "forbid_pass": [f"{arm}={name}" for arm in ("bg", "aa", "ctl") for name in ("Transparency", "Transparency composite")]}
        (out / "meta.json").write_text(json.dumps({"order": ["bg", "aa", "quad", "ctl"], "scene_args": True, "judge": stored}))
        rc, text, _ = self.summarize(out)
        self.assertEqual(rc, 0, text)
        self.assertIn("A/A aa - bg", text)

    def test_sum_passes_and_with_frame_need_a_pass(self):
        out = self.window()
        self.assertEqual(self.summarize(out, "--statistic", "p50", "--sum-passes")[0], 2)
        self.assertEqual(self.summarize(out, "--statistic", "p50", "--with-frame")[0], 2)

    def test_an_aa_arm_must_be_neither_the_first_nor_a_control(self):
        out = self.window()
        self.assertEqual(self.summarize(out, "--aa", "bg")[0], 2)
        self.assertEqual(self.summarize(out, "--aa", "ctl", "--control", "ctl")[0], 2)
        self.assertEqual(self.summarize(out, "--aa", "nope")[0], 2)

    def test_the_old_single_row_modes_are_unchanged(self):
        out = self.out_dir("old")
        write_arm(out, "a", [report(passes={"Transparency": (0.0, 0.0), "Other": (2.0, 2.5)}) for _ in range(5)])
        write_arm(out, "b", [report(passes={"Transparency": (0.35, 0.40), "Other": (2.0, 2.5)}) for _ in range(5)])
        rc, text, _ = self.summarize(out, "--statistic", "p50", "--pass", "Transparency", "--pass", "Other", "--budget-ms", "0.50")
        self.assertEqual(rc, 0, text)
        self.assertIn("pass 'Transparency' (p50)", text)
        self.assertIn("pass 'Other' (p50)", text)
        self.assertNotIn("pass sum", text)


class FakeBinaries:
    """Small Python 'binaries' that write a prepared report (one per invocation) and print the EXIT marker."""

    def __init__(self, directory):
        self.dir = Path(directory)

    def make(self, name, reports, marker=True):
        script = self.dir / name
        script.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "d = os.path.dirname(os.path.abspath(__file__)); name = os.path.basename(sys.argv[0])\n"
            "cf = os.path.join(d, name + '.count')\n"
            "n = int(open(cf).read()) if os.path.exists(cf) else 0\n"
            "open(cf, 'w').write(str(n + 1))\n"
            "spec = json.load(open(os.path.join(d, name + '.json')))\n"
            "json.dump(spec[min(n, len(spec) - 1)], open(sys.argv[sys.argv.index('--report') + 1], 'w'))\n"
            + ("print('EXIT 0')\n" if marker else "print('finished')\n"))
        script.chmod(0o755)
        (self.dir / (name + ".json")).write_text(json.dumps(reports))
        return script


class RunTest(BandBase):
    def setUp(self):
        super().setUp()
        self.fakes = FakeBinaries(self.dir)
        self.sponza = self.dir / "Sponza.gltf"
        self.sponza.write_text("{}")

    def run_args(self, out, a, b):
        return ["run", "--out", out, "--arm", f"a={a}", "--arm", f"b={b}", "--sponza", self.sponza, "--rest", "0",
                "--settle", "0", "--max-load", "1000", "--interval", "0.05"]

    def hold_lock(self):
        self.holder = open(self.lock, "a+")
        fcntl.flock(self.holder, fcntl.LOCK_EX)

    def test_held_lock_makes_run_exit_4(self):
        a = self.fakes.make("fake_a", series([10.0] * 5))
        b = self.fakes.make("fake_b", series([10.0] * 5))
        self.hold_lock()
        out = self.dir / "out4"
        rc, _, _ = self.band(self.run_args(out, a, b))
        self.assertEqual(rc, 4)
        self.assertFalse((out / "r1-a.json").exists())

    def test_weight_two_does_not_block_on_the_held_file(self):
        a = self.fakes.make("fake_a", series([10.0] * 5))
        b = self.fakes.make("fake_b", series([10.01, 10.02, 10.0, 10.03, 10.01]))
        self.hold_lock()
        out = self.dir / "out2"
        rc, text, err = self.band(self.run_args(out, a, b), env=child_env(self.lock, self.ps, self.ps, weight=2))
        self.assertEqual(rc, 0, text + err)
        quiet = json.loads((out / "quiet.json").read_text())
        self.assertFalse(quiet["disturbed"])
        meta = json.loads((out / "meta.json").read_text())
        self.assertEqual(sorted(meta["arms"]), ["a", "b"])
        self.assertRegex(json.dumps(meta), r"[0-9a-f]{64}")
        self.assertEqual(len(list(out.glob("r*-*.json"))), 10)

    def test_a_gpu_process_outside_the_tree_makes_run_exit_4(self):
        a = self.fakes.make("fake_a", series([10.0] * 5))
        b = self.fakes.make("fake_b", series([10.0] * 5))
        self.ps.write_text("4242 1 /elsewhere/phosphor\n")
        rc, _, _ = self.band(self.run_args(self.dir / "out4b", a, b))
        self.assertEqual(rc, 4)

    def test_a_gpu_process_that_appears_between_two_runs_makes_run_exit_4(self):
        a = self.fakes.make("fake_a", series([10.0] * 5))
        b = self.fakes.make("fake_b", series([10.0] * 5))
        with a.open("a") as script:
            script.write(f"open({str(self.ps)!r}, 'w').write('4242 1 /elsewhere/phosphor\\n')\n")
        out = self.dir / "out4c"
        rc, _, err = self.band(self.run_args(out, a, b), env=child_env(self.lock, self.ps, self.empty))
        self.assertEqual(rc, 4, err)
        self.assertIn("other GPU jobs are running: 4242:phosphor", err)
        self.assertEqual(json.loads((out / "quiet.json").read_text())["exit"], 4)
        self.assertFalse((out / "r1-b.json").exists())

    def test_disturbed_window_is_void_exit_7(self):
        a = self.fakes.make("fake_a", series([10.0] * 5))
        b = self.fakes.make("fake_b", series([10.0] * 5))
        self.ps.write_text("90.0 /bin/spinner\n")
        out = self.dir / "out7"
        rc, text, _ = self.band(self.run_args(out, a, b) + ["--allow", "spinner"],
                                env=child_env(self.lock, self.empty, self.ps))
        self.assertEqual(rc, 7, text)
        self.assertIn("VOID", text)
        quiet = json.loads((out / "quiet.json").read_text())
        self.assertTrue(quiet["disturbed"])
        self.assertIn("spinner:90", quiet["busy_seen"])

    def test_invalid_report_stops_the_run_with_exit_6(self):
        a = self.fakes.make("fake_a", series([10.0] * 5))
        b = self.fakes.make("fake_b", series([10.0] * 5, alloc=1))
        rc, _, _ = self.band(self.run_args(self.dir / "out6", a, b))
        self.assertEqual(rc, 6)

    def test_missing_exit_marker_is_invalid(self):
        a = self.fakes.make("fake_a", series([10.0] * 5), marker=False)
        b = self.fakes.make("fake_b", series([10.0] * 5))
        rc, _, _ = self.band(self.run_args(self.dir / "out6m", a, b))
        self.assertEqual(rc, 6)

    def test_run_refuses_a_non_empty_output_folder(self):
        a = self.fakes.make("fake_a", series([10.0] * 5))
        b = self.fakes.make("fake_b", series([10.0] * 5))
        out = self.out_dir("busy")
        (out / "something").write_text("x")
        self.assertEqual(self.band(self.run_args(out, a, b))[0], 2)

    def test_run_refuses_a_missing_binary(self):
        b = self.fakes.make("fake_b", series([10.0] * 5))
        self.assertEqual(self.band(self.run_args(self.dir / "o", self.dir / "absent", b))[0], 2)

    def test_run_refuses_a_windowed_scene_before_starting_anything(self):
        a = self.fakes.make("fake_a", series([10.0] * 5))
        b = self.fakes.make("fake_b", series([10.0] * 5))
        scene = self.dir / "windowed.txt"
        scene.write_text("--frames\n256\n--warmup\n128\n")
        out = self.dir / "outw"
        args = ["run", "--out", out, "--arm", f"a={a}", "--arm", f"b={b}", "--scene-args", scene, "--rest", "0", "--settle", "0",
                "--max-load", "1000", "--interval", "0.05"]
        rc, _, err = self.band(args)
        self.assertEqual(rc, 2)
        self.assertIn("R27", err)
        self.assertFalse(out.exists())
        self.assertFalse((self.dir / "fake_a.count").exists(), "no renderer was started")
        scene.write_text("--frames\n256\n--warmup\n128\n--offscreen\n")
        rc, text, err = self.band(args)
        self.assertEqual(rc, 0, text + err)

    def test_run_records_who_was_busy_while_a_renderer_ran(self):
        a = self.fakes.make("fake_a", series([10.0] * 5))
        b = self.fakes.make("fake_b", series([10.0] * 5))
        self.ps.write_text("90.0 /bin/spinner\n")
        out = self.dir / "outq"
        rc, text, _ = self.band(self.run_args(out, a, b) + ["--allow", "spinner"], env=child_env(self.lock, self.empty, self.ps))
        self.assertEqual(rc, 7, text)
        quiet = json.loads((out / "quiet.json").read_text())
        self.assertIn("spinner:90", quiet["busy_during_runs"])
        self.assertIn("attribution:", text)

    def test_run_refuses_a_self_check_arm(self):
        a = self.fakes.make("fake_a", series([10.0] * 5))
        b = self.fakes.make("fake_b", series([10.0] * 5))
        args = self.run_args(self.dir / "o", a, str(b) + ",--debug-particles,300")
        self.assertEqual(self.band(args)[0], 2)


if __name__ == "__main__":
    unittest.main()
