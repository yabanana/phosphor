#!/usr/bin/env python3
"""Tests of tools/f16_threadgroup_limits.py (F16 closure round, attempt 7): the maxTotalThreadsPerThreadgroup readout of the 1024-thread and
collision kernels.  No GPU: a fake renderer script prints the COMPUTE_LIMITS lines the real one logs.

  python3 -I tools/test_f16_threadgroup_limits.py [Class ...]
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

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_threadgroup_limits as tool  # noqa: E402

CONSTANTS = tool.read_constants()
ALL = ["oit", "particles", "collision", "decals", "decal_rows"]


def line(function, maximum=1024, static=0, label="label"):
    return f"[info] COMPUTE_LIMITS {label} fn={function} maxThreads={maximum} staticTG={static} c0=1"


def healthy_text(profiles=ALL, overrides=None, drop=()):
    """The log of a run whose pipelines all allow exactly their group (overrides: {function: maxThreads}; drop: functions never created)."""
    overrides = overrides or {}
    lines = []
    for function, need in tool.requirements(profiles, CONSTANTS).items():
        if function in drop:
            continue
        lines.append(line(function, overrides.get(function, max(need, 1024))))
    return "\n".join(lines) + "\n"


class Constants(unittest.TestCase):
    def test_the_group_sizes_come_from_the_headers(self):
        self.assertEqual(CONSTANTS["MESHLET_SCAN_GROUP"], 1024)
        self.assertEqual(CONSTANTS["TRANSPARENT_ORDER_THREADS"], 1024)
        self.assertEqual(CONSTANTS["PARTICLE_STEP_GROUP"], 1024)  # = SCENE_CULL_GROUP in another header
        self.assertEqual(CONSTANTS["PARTICLE_SPAWN_GROUP"], 64)
        needed = tool.requirements(ALL, CONSTANTS)
        self.assertEqual(needed["particle_update_depth"], 1024)
        self.assertEqual(needed["meshlet_tcand_scan"], 1024)
        self.assertEqual(needed["transparent_order_sort"], 1024)
        self.assertEqual(needed["decal_tile_mask"], 64)  # 8 x 8
        self.assertEqual(tool.requirements(["collision"], CONSTANTS, double=True)["particle_update_depth"], 2048)

    def test_a_changed_header_moves_the_requirement(self):
        # Injected defect: the table must read the header, not carry a copy of the number.
        folder = pathlib.Path(tempfile.mkdtemp(prefix="f16-tg-headers-"))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        for header in tool.HEADERS:
            target = folder / header
            target.parent.mkdir(parents=True, exist_ok=True)
            text = (tool.ROOT / header).read_text()
            if header.endswith("particle_layout.h"):
                text = text.replace("PARTICLE_STEP_GROUP = SCENE_CULL_GROUP;", "PARTICLE_STEP_GROUP = 512;")
            target.write_text(text)
        changed = tool.read_constants(folder)
        self.assertEqual(changed["PARTICLE_STEP_GROUP"], 512)
        self.assertEqual(tool.requirements(["collision"], changed)["particle_update_depth"], 512)

    def test_expressions_refuse_anything_but_arithmetic(self):
        self.assertEqual(tool.evaluate("A * B + 1u", {"A": 8, "B": 8}), 65)
        self.assertEqual(tool.evaluate("1u << 10", {}), 1024)
        self.assertEqual(tool.evaluate("0xFFu", {}), 255)
        for bad in ("__import__('os')", "A.b", "unknown + 1", "1 / 0.5", "(1, 2)"):
            with self.subTest(expression=bad), self.assertRaises(ValueError):
                tool.evaluate(bad, {"A": 1})


class Judging(unittest.TestCase):
    def verdicts(self, text, profiles=ALL, double=False):
        rows, problems = tool.judge([text], profiles, CONSTANTS, double)
        return {row["fn"]: row["verdict"] for row in rows}, problems

    def test_every_required_kernel_at_its_group_passes(self):
        verdicts, problems = self.verdicts(healthy_text())
        self.assertEqual(problems, [])
        self.assertEqual(set(verdicts.values()), {"ok"})
        self.assertEqual(len(verdicts), sum(len(tool.PROFILES[p]) for p in ALL))

    def test_a_limit_above_the_group_passes(self):
        _, problems = self.verdicts(healthy_text(overrides={"particle_update_depth": 1536}))
        self.assertEqual(problems, [])

    def test_the_collision_kernel_below_its_group_fails(self):
        for maximum in (1023, 896, 512, 1):
            with self.subTest(maxThreads=maximum):
                verdicts, problems = self.verdicts(healthy_text(overrides={"particle_update_depth": maximum}))
                self.assertEqual(verdicts["particle_update_depth"], "FAIL")
                self.assertEqual(len(problems), 1)
                self.assertIn("particle_update_depth: maxThreads", problems[0])

    def test_each_one_of_the_1024_kernels_is_judged(self):
        for profile in ("oit", "particles", "collision"):
            for function, need in tool.requirements([profile], CONSTANTS).items():
                if need != 1024:
                    continue
                with self.subTest(function=function):
                    verdicts, problems = self.verdicts(healthy_text(overrides={function: 512}))
                    self.assertEqual(verdicts[function], "FAIL")
                    self.assertEqual(len(problems), 1)

    def test_the_limit_of_the_spawn_kernel_is_judged_at_64(self):
        self.assertEqual(self.verdicts(healthy_text(overrides={"particle_spawn": 64}))[1], [])
        self.assertEqual(len(self.verdicts(healthy_text(overrides={"particle_spawn": 63}))[1]), 1)

    def test_a_kernel_that_was_never_created_is_not_logged_and_fails(self):
        verdicts, problems = self.verdicts(healthy_text(drop=("particle_update_depth",)))
        self.assertEqual(verdicts["particle_update_depth"], "NOT LOGGED")
        self.assertIn("never created", problems[0])

    def test_the_lowest_of_several_pipelines_of_one_function_counts(self):
        text = healthy_text() + line("transparent_order_sort", 640, label="variant") + "\n"
        verdicts, problems = self.verdicts(text)
        self.assertEqual(verdicts["transparent_order_sort"], "FAIL")
        self.assertIn("640", problems[0])

    def test_doubling_the_need_fails_every_kernel_of_1024(self):
        _, problems = self.verdicts(healthy_text(), double=True)
        self.assertEqual(len(problems), sum(1 for p in ALL for _, need in tool.requirements([p], CONSTANTS).items() if need == 1024))

    def test_only_the_named_profiles_are_required(self):
        verdicts, problems = self.verdicts(healthy_text(["oit"]), profiles=["oit"])
        self.assertEqual(problems, [])
        self.assertEqual(set(verdicts), {name for name, _ in tool.PROFILES["oit"]})

    def test_a_log_without_any_limit_line_is_an_invalid_run(self):
        with self.assertRaises(tool.InvalidRun) as raised:
            tool.judge(["Pipeline archive miss: x\nframe 1\n"], ALL, CONSTANTS)
        self.assertIn("was not honoured", str(raised.exception))

    def test_a_namespaced_function_is_judged_by_its_last_component(self):
        # Measured on the device (closure round): the exact-math variants log `fn=phx_exact::<function>`.
        text = healthy_text() + line("phx_exact::transparent_order_sort", 640, label="variant") + "\n"
        verdicts, problems = self.verdicts(text)
        self.assertEqual(verdicts["transparent_order_sort"], "FAIL")
        self.assertIn("640", problems[0])
        self.assertEqual(tool.parse_limits(line("phx_exact::visibility_resolve", 1024)), [("visibility_resolve", 1024)])
        self.assertEqual(tool.parse_limits(line("a::b::c", 7)), [("c", 7)])

    def test_a_malformed_limit_line_is_an_invalid_run(self):
        for bad in ("COMPUTE_LIMITS label fn=particle_update maxThreads=abc staticTG=0", "COMPUTE_LIMITS label",
                    "COMPUTE_LIMITS label fn=particle_update staticTG=0"):
            with self.subTest(line=bad), self.assertRaises(tool.InvalidRun):
                tool.judge([healthy_text() + bad + "\n"], ALL, CONSTANTS)

    def test_the_logs_of_several_runs_are_pooled(self):
        rows, problems = tool.judge([healthy_text(["oit"]), healthy_text(["particles", "collision", "decals", "decal_rows"])], ALL, CONSTANTS)
        self.assertEqual(problems, [])
        self.assertEqual({row["verdict"] for row in rows}, {"ok"})


FAKE_RENDERER = """#!/bin/sh
# prints the COMPUTE_LIMITS lines of the rig named by --material-scenario (only when the variable is set), exits like the file `exit`
here="$(dirname "$0")"
scene=""
previous=""
for argument in "$@"; do
    if [ "$previous" = "--material-scenario" ]; then scene="$argument"; fi
    previous="$argument"
done
echo "$scene" >> "$here/scenes.txt"
echo "$PHOSPHOR_LOG_COMPUTE_LIMITS" >> "$here/env.txt"
if [ -n "$PHOSPHOR_LOG_COMPUTE_LIMITS" ] && [ -f "$here/$scene.txt" ]; then cat "$here/$scene.txt"; fi
exit "$(cat "$here/exit.txt" 2>/dev/null || echo 0)"
"""


class Runs(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-tg-run-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        self.renderer.chmod(self.renderer.stat().st_mode | stat.S_IXUSR)
        self.out = self.tmp / "out"
        lock = mock.patch.dict(os.environ, F16_GPU_LOCK_FILE=str(self.tmp / "gpu.lock"), F16_GPU_LOCK_PS_FILE=os.devnull)
        lock.start()
        self.addCleanup(lock.stop)

    def canned(self, **overrides):
        drop = overrides.pop("drop", ())
        (self.tmp / "oit-quads.txt").write_text(healthy_text(["oit"], overrides, drop))
        (self.tmp / "particles-bounce.txt").write_text(healthy_text(["particles", "collision"], overrides, drop))
        (self.tmp / "particles-pool.txt").write_text(healthy_text(["particles"], overrides, drop))
        (self.tmp / "decal-mask-64.txt").write_text(healthy_text(["decals"], overrides, drop))
        (self.tmp / "decal-attached.txt").write_text(healthy_text(["decal_rows"], overrides, drop))

    def run_main(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tool.main([str(self.renderer), str(self.out), *extra])
        return code, out.getvalue(), err.getvalue()

    def summary(self):
        return json.loads((self.out / "summary.json").read_text())

    def test_a_healthy_device_meets_the_gate(self):
        self.canned()
        code, stdout, _ = self.run_main()
        self.assertEqual(code, 0, stdout)
        summary = self.summary()
        self.assertEqual(summary["exit"], 0)
        self.assertEqual(sorted(summary["runs"]), ["decal-rows", "decals", "oit", "particles"])
        self.assertEqual({row["verdict"] for row in summary["rows"]}, {"ok"})
        self.assertIn("particle_update_depth", stdout)
        self.assertEqual((self.tmp / "scenes.txt").read_text().split(), ["oit-quads", "particles-bounce", "decal-mask-64", "decal-attached"])
        self.assertEqual(set((self.tmp / "env.txt").read_text().split()), {"1"})

    def test_the_collision_kernel_below_its_group_fails_the_run(self):
        self.canned(particle_update_depth=768)
        code, stdout, _ = self.run_main()
        self.assertEqual(code, 1, stdout)
        self.assertIn("particle_update_depth: maxThreads 768 < 1024", self.summary()["reason"])

    def test_the_no_collision_control_fails_on_the_missing_kernel(self):
        self.canned()
        # the plain pool scene has no depth collision: its log has no particle_update_depth line (the canned file of that scene lacks it)
        (self.tmp / "particles-pool.txt").write_text(healthy_text(["particles"]))
        code, stdout, _ = self.run_main("--control", "no-collision")
        self.assertEqual(code, 1, stdout)
        self.assertIn("particle_update_depth: no COMPUTE_LIMITS line", self.summary()["reason"])
        self.assertIn("particles-pool", (self.tmp / "scenes.txt").read_text().split())

    def test_the_double_need_control_fails_a_healthy_device(self):
        self.canned()
        code, stdout, _ = self.run_main("--control", "double-need")
        self.assertEqual(code, 1, stdout)
        self.assertIn("< 2048", self.summary()["reason"])

    def test_a_renderer_that_fails_is_an_invalid_run(self):
        self.canned()
        (self.tmp / "exit.txt").write_text("7")
        code, _, _ = self.run_main()
        self.assertEqual(code, 3)
        self.assertIn("exited with 7", self.summary()["reason"])

    def test_a_variable_that_is_not_honoured_is_an_invalid_run(self):
        # the fake prints the lines only when the variable is set: dropping it from the environment must end in exit 3
        self.canned()
        saved = tool.ENV_VARIABLE
        tool.ENV_VARIABLE = "PHOSPHOR_NOT_THE_VARIABLE"
        self.addCleanup(setattr, tool, "ENV_VARIABLE", saved)
        os.environ.pop("PHOSPHOR_LOG_COMPUTE_LIMITS", None)
        code, _, _ = self.run_main()
        self.assertEqual(code, 3)
        self.assertIn("was not honoured", self.summary()["reason"])

    def test_the_rig_commands_carry_the_flags_that_create_the_kernels(self):
        commands = tool.commands("BIN")
        self.assertIn("oit-quads", commands["oit"])
        self.assertIn("--transparency", commands["oit"])
        self.assertEqual(commands["particles"][commands["particles"].index("--material-scenario") + 1], "particles-bounce")
        self.assertIn("--particle-sort", commands["particles"])
        self.assertIn("--pipeline-sync", commands["particles"])  # the pipelines are final at their request: every kernel is logged in 24 frames
        self.assertIn("decal-mask-64", commands["decals"])
        # the rows kernel exists only on a rig with an attached row (measured: decal-mask-64 never creates it)
        self.assertEqual(commands["decal-rows"][commands["decal-rows"].index("--material-scenario") + 1], "decal-attached")
        self.assertIn("decal_rows_resolve", [name for name, _ in tool.PROFILES["decal_rows"]])
        self.assertNotIn("decal_rows_resolve", [name for name, _ in tool.PROFILES["decals"]])
        self.assertEqual(tool.commands("BIN", "no-collision")["particles"][commands["particles"].index("--material-scenario") + 1],
                         "particles-pool")


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-tg-cli-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def main(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tool.main(list(arguments))
        return code, out.getvalue(), err.getvalue()

    def test_usage_errors_exit_two(self):
        renderer = self.tmp / "renderer"
        renderer.write_text("#!/bin/sh\n")
        for arguments in ([], [str(renderer)], [str(renderer), str(self.tmp / "o"), "--control", "bogus"], [str(renderer), str(self.tmp / "o"), "--control"],
                          [str(self.tmp / "missing"), str(self.tmp / "o")], ["--evaluate"], ["--evaluate", "bogus", "x"],
                          ["--evaluate", "oit", str(self.tmp / "missing.log")]):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.main(*arguments)[0], 2)

    def test_evaluate_judges_existing_logs(self):
        good = self.tmp / "good.log"
        good.write_text(healthy_text(["oit", "collision"]))
        code, stdout, _ = self.main("--evaluate", "oit,collision", str(good))
        self.assertEqual(code, 0, stdout)
        self.assertIn("gate met", stdout)
        bad = self.tmp / "bad.log"
        bad.write_text(healthy_text(["oit", "collision"], overrides={"particle_update_depth": 512}))
        code, stdout, _ = self.main("--evaluate", "oit,collision", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("particle_update_depth: maxThreads 512 < 1024", stdout)
        code, _, _ = self.main("--evaluate", "oit,collision", str(good), "--double-need")
        self.assertEqual(code, 1)
        empty = self.tmp / "empty.log"
        empty.write_text("nothing\n")
        self.assertEqual(self.main("--evaluate", "oit", str(empty))[0], 3)


if __name__ == "__main__":
    unittest.main()
