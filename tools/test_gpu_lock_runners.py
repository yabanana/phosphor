#!/usr/bin/env python3
"""Every runner that starts the renderer itself obeys tools/gpu_lock.py.  No GPU: the renderer is a script that leaves a mark, the
lock file and the process list are temporary files.

Four situations per runner: the GPU is free, another process holds the lock, an ancestor holds it, another GPU process runs."""
import contextlib
import fcntl
import importlib.util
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
import gpu_lock  # noqa: E402

WAITS = None  # a runner that waits for its turn instead of leaving with a busy status

# runner: (arguments, exit status when the GPU is busy).  {BIN} the fake renderer, {DIR} its folder, {OUT} a new folder, {GLTF} a file.
RUNNERS = {
    "f7_f8_check.py": (["--build", "{DIR}", "--out", "{OUT}"], 1),
    "f9_check.py": (["--build", "{DIR}", "--out", "{OUT}", "--only", "native-bench1"], 1),
    "f10_f12_check.py": (["--app", "{BIN}", "--output", "{OUT}", "--run", "--only", "f11_brute"], 1),
    "f13_f14_check.py": (["--binary", "{BIN}", "--out", "{OUT}", "--run", "--only", "mirror-ssr", "--source-root", "{DIR}"], 1),
    "f13_ao_temporal_check.py": (["--binary", "{BIN}", "--out", "{OUT}", "--run", "--source-root", "{DIR}"], 1),
    "f15_check.py": (["--run", "--binary", "{BIN}", "--out", "{OUT}", "--only", "base-grid-sun"], 4),
    "f15_chess_check.py": (["--run", "--binary", "{BIN}", "--out", "{OUT}", "--gltf", "{GLTF}"], 4),
    "f15_clip_check.py": (["--run", "--binary", "{BIN}", "--out", "{OUT}", "--only", "adapt-off"], 3),
    "f15_corpus.py": (["--run", "--binary", "{BIN}", "--out", "{OUT}", "--corpus", "{CORPUS}", "--only", "ToyCar"], 4),
    "f15_costs.py": (["run", "--binary", "{BIN}", "--out", "{OUT}", "--gltf", "{GLTF}", "--rest", "0"], 4),
    "f15_emissive_bound_check.py": (["--binary", "{BIN}", "--out", "{OUT}", "--gltf", "{GLTF}"], 3),
    "f15_encoding_check.py": (["--binary", "{BIN}", "--out", "{OUT}"], WAITS),
    "f15_export_manifests.py": (["--binary", "{BIN}", "--out", "{OUT}", "--corpus", "{CORPUS}", "--only", "chess-shadow"], 3),
    "f15_gi_environment_check.py": (["--binary", "{BIN}", "--out", "{OUT}"], WAITS),
    "f15_glass_receiver_check.py": (["--run", "--binary", "{BIN}", "--out", "{OUT}"], 4),
    "f15_layers_archive.py": (["harvest", "--binary", "{BIN}", "--out", "{OUT}"], 3),
    "f15_permutations.py": (["harvest", "--binary", "{BIN}", "--out", "{OUT}", "--only", "chess:chess-shadow"], 3),
    "f15_reactive_check.py": (["--run", "--binary", "{BIN}", "--out", "{OUT}"], 3),
    "f15_residue_check.py": (["--binary", "{BIN}", "--out", "{OUT}"], WAITS),
    "f15_shadowed_hit_check.py": (["--binary", "{BIN}", "--out", "{OUT}"], WAITS),
    "f15_thin_gi_back_check.py": (["--run", "--binary", "{BIN}", "--out", "{OUT}"], 4),
    "f15_transport_check.py": (["masked", "--binary", "{BIN}", "--out", "{OUT}"], WAITS),
    "f15_walk_clip_check.py": (["--run", "--binary", "{BIN}", "--out", "{OUT}"], 4),
    "overflow_check.py": (["f15_subsurface_overflow_check", "{BIN}", "{OUT}"], 3),
}
# Runners of a list of cases, with arguments that select more than one.
SEVERAL_CASES = {
    "f7_f8_check": ["--build", "{DIR}", "--out", "{OUT}", "--keep-going"],
    "f9_check": ["--build", "{DIR}", "--out", "{OUT}", "--only", "native-bench1", "--only", "native-bench5"],
    "f10_f12_check": ["--app", "{BIN}", "--output", "{OUT}", "--run", "--only", "f11_brute", "--only", "f11_clustered"],
}
NEEDS_NUMPY = {"f15_walk_clip_check.py", "overflow_check.py"}


class Runners(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = pathlib.Path(folder.name)
        self.lock, self.ps, self.mark = self.dir / "gpu.lock", self.dir / "ps.txt", self.dir / "started"
        self.ps.write_text("")
        build = self.dir / "build"
        build.mkdir()
        renderer = build / "phosphor"
        renderer.write_text(f"#!/bin/sh\ntouch '{self.mark}'\necho 'EXIT 9'\nexit 9\n")
        renderer.chmod(0o755)
        gltf = self.dir / "scene.gltf"
        gltf.write_text("{}")
        for model in ("ToyCar", "ABeautifulGame"):
            (self.dir / "corpus" / model / "glTF").mkdir(parents=True)
            (self.dir / "corpus" / model / "glTF" / f"{model}.gltf").write_text("{}")
        self.words = {"{BIN}": str(renderer), "{DIR}": str(build), "{OUT}": str(self.dir / "out"), "{GLTF}": str(gltf),
                      "{CORPUS}": str(self.dir / "corpus")}
        self.env = {k: v for k, v in os.environ.items() if k not in ("F16_HEAVY_LOCK_WEIGHT", "PHOSPHOR_GPU_LOCK_HELD")}
        self.env.update(F16_GPU_LOCK_FILE=str(self.lock), F16_GPU_LOCK_PS_FILE=str(self.ps), F16_GPU_LOCK_POLL="0.05",
                        KHRONOS_CORPUS_DIR=str(self.dir / "corpus"))

    def start(self, tool, prefix=(), timeout=60):
        """(exit status, or None while it still waits; whether the renderer started; what the runner printed)."""
        arguments = [self.words.get(word, word) for word in RUNNERS[tool][0]]
        log = self.dir / "runner.log"
        with log.open("w") as output:
            process = subprocess.Popen([*prefix, sys.executable, str(TOOLS / tool), *arguments], cwd=TOOLS.parent, env=self.env,
                                       stdout=output, stderr=subprocess.STDOUT)
            try:
                code = process.wait(timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                code = None
        return code, self.mark.exists(), log.read_text()

    def each(self, situation):
        for tool in RUNNERS:
            if tool in NEEDS_NUMPY and importlib.util.find_spec("numpy") is None:
                continue
            with self.subTest(tool=tool):
                self.setUp()
                situation(tool)

    def refused(self, tool):
        code, started, text = self.start(tool, timeout=2 if RUNNERS[tool][1] is WAITS else 60)
        self.assertFalse(started, f"the renderer started\n{text}")
        self.assertEqual(code, RUNNERS[tool][1], text)

    def runs(self, tool, prefix=()):
        _, started, text = self.start(tool, prefix)
        self.assertTrue(started, f"the renderer did not start\n{text}")

    def test_free(self):
        self.each(self.runs)

    def test_another_process_holds_the_lock(self):
        def situation(tool):
            with self.lock.open("a+") as holder:
                fcntl.flock(holder, fcntl.LOCK_EX)
                self.refused(tool)
        self.each(situation)

    def test_another_gpu_process_runs(self):
        def situation(tool):
            self.ps.write_text("4242 1 /elsewhere/phosphor\n")
            self.refused(tool)
        self.each(situation)

    def test_an_ancestor_holds_the_lock(self):
        def under_gpu_lock(tool):
            self.runs(tool, [sys.executable, "-I", str(TOOLS / "gpu_lock.py")])

        def under_heavy_lock(tool):
            self.runs(tool, [sys.executable, "-I", str(TOOLS / "heavy_lock.py"), "run", "--weight", "2", "--holder", "test",
                             "--dir", str(self.dir / "heavy"), "--"])
        self.each(under_gpu_lock)
        self.each(under_heavy_lock)

    def several_cases(self, tool, after_first=lambda: None):
        """(cases started, locks taken, what the runner printed) with every case passing; `after_first` runs in the first one."""
        module, starts = importlib.import_module(tool), []

        def passes(command, log, **_):
            starts.append(command)
            pathlib.Path(log).write_text("")
            if len(starts) == 1:
                after_first()
            return {"passed": True, "failures": []}

        result = {"passed": True, "functional_passed": True, "state": "PASS", "failures": []}
        printed = io.StringIO()
        arguments = [self.words.get(word, word) for word in SEVERAL_CASES[tool]]
        with (mock.patch.multiple(module, create=True, run_checked=passes, evaluate=lambda *_: dict(result), collect_outputs=lambda _: []),
              mock.patch.object(gpu_lock, "hold", wraps=gpu_lock.hold) as hold, mock.patch.dict(os.environ, self.env, clear=True),
              mock.patch.object(sys, "argv", [tool, *arguments]), contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed)):
            try:
                module.main()
            except (gpu_lock.GpuBusy, FileNotFoundError) as error:  # f7_f8_check compares images that no renderer wrote
                print(error)
        return len(starts), hold.call_count, printed.getvalue()

    def test_one_hold_covers_every_case(self):
        for tool in SEVERAL_CASES:
            with self.subTest(tool=tool):
                self.setUp()
                starts, holds, text = self.several_cases(tool)
                self.assertGreater(starts, 1, text)
                self.assertEqual(holds, 1)

    def test_a_gpu_process_that_appears_during_the_first_case_stops_the_run(self):
        for tool in SEVERAL_CASES:
            with self.subTest(tool=tool):
                self.setUp()
                starts, _, text = self.several_cases(tool, lambda: self.ps.write_text("4242 1 /elsewhere/phosphor\n"))
                self.assertEqual(starts, 1)
                self.assertIn("4242:phosphor", text)


if __name__ == "__main__":
    unittest.main()
