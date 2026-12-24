#!/usr/bin/env python3
"""The Python tools in RUNNERS start the renderer and obey tools/gpu_lock.py.  No GPU: the renderer is a script that leaves a mark, the
lock file and the process list are temporary files.

A shell script that starts the renderer, a backend of tools/f16_check.py and a tool whose docstring says so run under the lock of their
caller: they are not here."""
import concurrent.futures
import contextlib
import fcntl
import importlib
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import f16_battery  # noqa: E402
import gpu_lock  # noqa: E402
import rt_archive_reload_check  # noqa: E402

WAITS = None  # a runner that waits for its turn instead of leaving with a busy status

# command line: exit status when the GPU is busy.  {BIN} the fake renderer, {DIR} its folder, {OUT} a new folder.
RUNNERS = {
    "f7_f8_check.py --build {DIR} --out {OUT}": 1,
    "f9_check.py --build {DIR} --out {OUT} --only native-bench1": 1,
    "f10_f12_check.py --app {BIN} --output {OUT} --run --only f11_brute": 1,
    "f10_quality.py --app {BIN} --output {OUT} --run --only oracle_rt": WAITS,
    "f13_f14_check.py --binary {BIN} --out {OUT} --run --only mirror-ssr --source-root {DIR}": 1,
    "f13_ao_temporal_check.py --binary {BIN} --out {OUT} --run --source-root {DIR}": 1,
    "f15_aniso_lobe_check.py --run --binary {BIN} --out {OUT}": WAITS,
    "f15_check.py --run --binary {BIN} --out {OUT} --only base-grid-sun": 4,
    "f15_chess_check.py --run --binary {BIN} --out {OUT} --gltf {GLTF}": 4,
    "f15_chess_validate.py run {OUT} {BIN} --gltf {GLTF}": WAITS,
    "f15_clip_check.py --run --binary {BIN} --out {OUT} --only adapt-off": 3,
    "f15_corpus.py --run --binary {BIN} --out {OUT} --corpus {CORPUS} --only ToyCar": 4,
    "f15_costs.py run --binary {BIN} --out {OUT} --gltf {GLTF} --rest 0": 4,
    "f15_emissive_bound_check.py --binary {BIN} --out {OUT} --gltf {GLTF}": 3,
    "f15_encoding_check.py --binary {BIN} --out {OUT}": WAITS,
    "f15_export_manifests.py --binary {BIN} --out {OUT} --corpus {CORPUS} --only chess-shadow": 3,
    "f15_gi_environment_check.py --binary {BIN} --out {OUT}": WAITS,
    "f15_gi_glass_shadow_check.py --run --binary {BIN} --out {OUT}": WAITS,
    "f15_glass_receiver_check.py --run --binary {BIN} --out {OUT}": 4,
    "f15_glass_receiver_check.py --run --harvest {DIR} --binary {BIN} --out {OUT}": 4,
    "f15_layers_archive.py harvest --binary {BIN} --out {OUT}": 3,
    "f15_lobe_guide_coplanar_check.py run {OUT} {BIN}": WAITS,
    "f15_permutations.py harvest --binary {BIN} --out {OUT} --only chess:chess-shadow": 3,
    "f15_reactive_check.py --run --binary {BIN} --out {OUT}": 3,
    "f15_reflection_bounce_check.py --binary {BIN} --out {OUT}": WAITS,
    "f15_residue_check.py --binary {BIN} --out {OUT}": WAITS,
    "f15_shadowed_hit_check.py --binary {BIN} --out {OUT}": WAITS,
    "f15_spot_falloff_check.py run {OUT} {BIN}": WAITS,
    "f15_spot_falloff_check.py arms-run {OUT} {BIN}": WAITS,
    "f15_texture_transform_check.py --run --binary {BIN} --out {OUT}": WAITS,
    "f15_texture_transform_layers.py --run --binary {BIN} --out {OUT}": WAITS,
    "f15_texture_transform_secondary.py --run --binary {BIN} --out {OUT}": WAITS,
    "f15_thin_gi_back_check.py --run --binary {BIN} --out {OUT}": 4,
    "f15_thin_gi_back_check.py --run --harvest {DIR} --binary {BIN} --out {OUT}": 4,
    "f15_transport_check.py masked --binary {BIN} --out {OUT}": WAITS,
    "f15_unlit_gi_check.py run {OUT} {BIN}": WAITS,
    "f15_unlit_lights_check.py run {OUT} {BIN}": WAITS,
    "f15_vertex_color_check.py run {OUT} {BIN}": WAITS,
    "f15_vertex_color_secondary.py --run --binary {BIN} --out {OUT}": WAITS,
    "f15_walk_clip_check.py --run --binary {BIN} --out {OUT}": 4,
    "f16_battery/patches/run_controls.py --bins {BINS} --out {OUT} --only 28.h": WAITS,
    "f16_check.py --run --only oit-planes-4 --binary {BIN} --out {OUT}": 4,
    "f16_clip_check.py --run --only blend --binary {BIN} --out {OUT}": 4,
    "f16_threadgroup_limits.py {BIN} {OUT}": WAITS,
    "f9_bench.py --suite tlas --build {DIR} --out {OUT}": WAITS,
    "graph_select.py --app {BIN} --candidates {PLANS} --scenarios 0 --work {OUT}": WAITS,
    "metalfx_isolation_bench.py --build {DIR} --out {OUT}": WAITS,
    "metalfx_lifetime_check.py --build {DIR} --out {OUT}": WAITS,
    "metalfx_protocol_check.py --app {BIN} --out {OUT}": WAITS,
    "overflow_check.py f15_subsurface_overflow_check {BIN} {OUT}": 3,
    "refactor_identity.py run {BIN} {OUT}": WAITS,
}
# The runners that steps of the F16 battery start: a refusal must end such a step BUSY, not FAIL.
BATTERY = (*f16_battery.HEAVY_AWARE_TOOLS, *f16_battery.GPU_LOCK_TOOLS)
# The other runners that do not wait look for GPU processes again before each job of their hold.
ONE_JOB_PER_HOLD = ("f13_ao_temporal_check.py", "f15_corpus.py", "f15_thin_gi_back_check.py --run --harvest")
# Runners of a list of cases, with arguments that select more than one.
SEVERAL_CASES = {
    "f7_f8_check": "--build {DIR} --out {OUT} --keep-going",
    "f9_check": "--build {DIR} --out {OUT} --only native-bench1 --only native-bench5",
    "f10_f12_check": "--app {BIN} --output {OUT} --run --only f11_brute --only f11_clustered",
}
# Runs a tool for which another GPU process appears right after it has taken the lock.
LATE_PROCESS = """import runpy, sys
sys.path.insert(0, sys.argv[1])
import gpu_lock
answers = iter([[]])
gpu_lock.running_gpu_processes = lambda: next(answers, ["4242:phosphor"])
del sys.argv[:3]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


class Machine:
    """A lock file, a process list and a fake renderer in a folder of their own."""

    def __init__(self, folder, sources):
        self.lock, self.ps, self.mark = folder / "gpu.lock", folder / "ps.txt", folder / "started"
        self.ps.write_text("")
        renderer = folder / "build" / "phosphor"
        renderer.parent.mkdir()
        renderer.write_text(f"#!/bin/sh\ntouch '{self.mark}'\necho 'EXIT 9'\nexit 9\n")
        renderer.chmod(0o755)
        (renderer.parent / "CMakeCache.txt").write_text(f"CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_HOME_DIRECTORY:INTERNAL={sources}\n")
        for control in ("base", "28.h"):
            (folder / control).symlink_to(renderer.parent)
        gltf, corpus = folder / "scene.gltf", folder / "corpus"
        gltf.write_text("{}")
        for model in ("ToyCar", "ABeautifulGame"):
            (corpus / model / "glTF").mkdir(parents=True)
            (corpus / model / "glTF" / f"{model}.gltf").write_text("{}")
        plans = folder / "plans"
        plans.mkdir()
        (plans / "plans_0.json").write_text('{"plans": [{"family": "scenario:deferred:x:v1:x"}]}')
        self.log, self.heavy = folder / "runner.log", folder / "heavy"
        self.words = {"{BIN}": str(renderer), "{DIR}": str(renderer.parent), "{OUT}": str(folder / "out"), "{GLTF}": str(gltf),
                      "{CORPUS}": str(corpus), "{PLANS}": str(plans), "{BINS}": str(folder)}
        self.env = {k: v for k, v in os.environ.items() if k not in gpu_lock.HELD}
        self.env.update(F16_GPU_LOCK_FILE=str(self.lock), F16_GPU_LOCK_PS_FILE=str(self.ps), F16_GPU_LOCK_POLL="0.05",
                        KHRONOS_CORPUS_DIR=str(corpus), TMPDIR=str(folder))

    def arguments(self, line):
        return [self.words.get(word, word) for word in line.split()]

    def start(self, line, prefix=(), timeout=60):
        """(exit status, or None while it still waits; whether the renderer started; what the runner printed)."""
        tool, *arguments = self.arguments(line)
        with self.log.open("w") as output:
            process = subprocess.Popen([*prefix, sys.executable, str(TOOLS / tool), *arguments], cwd=TOOLS.parent, env=self.env,
                                       stdout=output, stderr=subprocess.STDOUT)
            try:
                code = process.wait(timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                code = None
        return code, self.mark.exists(), self.log.read_text()


class Runners(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.sources = folder.name  # the commit that refactor_identity records
        for words in ("init -q", "-c user.name=t -c user.email=t@t -c commit.gpgsign=false commit -q --allow-empty -m empty"):
            subprocess.run(["git", "-C", cls.sources, *words.split()], check=True)

    def machine(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Machine(pathlib.Path(folder.name), self.sources)

    def each(self, situation, lines=RUNNERS):
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            for line, done in [(line, pool.submit(situation, self.machine(), line)) for line in lines]:
                with self.subTest(line=line):
                    done.result()

    def refused(self, machine, line, prefix=()):
        code, started, text = machine.start(line, prefix, timeout=3 if RUNNERS[line] is WAITS else 60)
        self.assertFalse(started, f"the renderer started\n{text}")
        self.assertEqual(code, RUNNERS[line], text)
        tool = f"tools/{line.split()[0]}"
        self.assertEqual(f16_battery.is_busy(["python3", "-I", tool], code, text), code is not None and tool in BATTERY, text)

    def runs(self, machine, line, prefix=()):
        _, started, text = machine.start(line, prefix)
        self.assertTrue(started, f"the renderer did not start\n{text}")

    def test_free(self):
        self.each(self.runs)

    def test_another_process_holds_the_lock(self):
        def situation(machine, line):
            with machine.lock.open("a+") as holder:
                fcntl.flock(holder, fcntl.LOCK_EX)
                self.refused(machine, line)
        self.each(situation)

    def test_another_gpu_process_runs(self):
        def situation(machine, line):
            machine.ps.write_text("4242 1 /elsewhere/phosphor\n")
            self.refused(machine, line)
        self.each(situation)

    def test_a_gpu_process_that_appears_after_the_lock_was_taken(self):
        def situation(machine, line):
            self.refused(machine, line, [sys.executable, "-c", LATE_PROCESS, str(TOOLS)])
        self.each(situation, [line for line, busy in RUNNERS.items() if busy is not WAITS and not line.startswith(ONE_JOB_PER_HOLD)])

    def test_an_ancestor_holds_the_lock(self):
        def under_gpu_lock(machine, line):
            self.runs(machine, line, [sys.executable, "-I", str(TOOLS / "gpu_lock.py")])

        def under_heavy_lock(machine, line):
            self.runs(machine, line, [sys.executable, "-I", str(TOOLS / "heavy_lock.py"), "run", "--weight", "2", "--holder", "test",
                                      "--dir", str(machine.heavy), "--"])
        self.each(under_gpu_lock)
        self.each(under_heavy_lock)

    def several_cases(self, tool, after_first=lambda machine: None):
        """(cases started, locks taken, what the runner printed) with every case passing; `after_first` runs in the first one."""
        machine, module, starts = self.machine(), importlib.import_module(tool), []

        def passes(command, log, **_):
            starts.append(command)
            pathlib.Path(log).write_text("")
            if len(starts) == 1:
                after_first(machine)
            return {"passed": True, "failures": []}

        result = {"passed": True, "functional_passed": True, "state": "PASS", "failures": []}
        printed = io.StringIO()
        with (mock.patch.multiple(module, create=True, run_checked=passes, evaluate=lambda *_: dict(result), collect_outputs=lambda _: []),
              mock.patch.object(gpu_lock, "hold", wraps=gpu_lock.hold) as hold, mock.patch.dict(os.environ, machine.env, clear=True),
              mock.patch.object(sys, "argv", [tool, *machine.arguments(SEVERAL_CASES[tool])]),
              contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed)):
            try:
                module.main()
            except (gpu_lock.GpuBusy, FileNotFoundError) as error:  # f7_f8_check compares images that no renderer wrote
                print(error)
        return len(starts), hold.call_count, printed.getvalue()

    def test_one_hold_covers_every_case(self):
        for tool in SEVERAL_CASES:
            with self.subTest(tool=tool):
                starts, holds, text = self.several_cases(tool)
                self.assertGreater(starts, 1, text)
                self.assertEqual(holds, 1)

    def test_a_gpu_process_that_appears_during_the_first_case_stops_the_run(self):
        for tool in SEVERAL_CASES:
            with self.subTest(tool=tool):
                starts, _, text = self.several_cases(tool, lambda machine: machine.ps.write_text("4242 1 /elsewhere/phosphor\n"))
                self.assertEqual(starts, 1)
                self.assertIn("4242:phosphor", text)

    def test_the_reload_check_holds_the_lock_while_the_renderer_runs(self):
        """Its command line needs a Release build."""
        machine = self.machine()

        def renderer(_, log, **__):
            log.write_text("")
            with machine.lock.open("a+") as other, self.assertRaises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return {"passed": True, "failures": []}

        with (mock.patch.dict(os.environ, machine.env, clear=True), mock.patch.object(rt_archive_reload_check, "run_checked", renderer),
              contextlib.redirect_stdout(io.StringIO())):
            rt_archive_reload_check.run_case("positive", ["phosphor"], machine.lock.parent, {}, {}, 1, False)


if __name__ == "__main__":
    unittest.main()
