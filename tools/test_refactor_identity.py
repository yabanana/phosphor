#!/usr/bin/env python3
"""CPU tests of tools/refactor_identity.py: synthetic captures, a throwaway git repository, a fake binary."""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import refactor_identity  # noqa: E402

TOOL = pathlib.Path(refactor_identity.__file__)
MANIFEST = pathlib.Path(".scratch/refactoring/baseline/manifest.json")


def report(barriers=7, gpu_ms=1.0):
    graph = {"passes": 3, "render_passes": 1, "memoryless": 1, "barriers": barriers, "dram_bytes": 10, "heap_bytes": 20}
    return {"schema_version": 8, "gpu_allocations": 0, "frame_ms": gpu_ms, "graph": graph,
            "passes": [{"name": "Forward", "gpu_ms": gpu_ms}]}


class Fixture(unittest.TestCase):
    """History A (src v1), B (docs), C (docs), D (src v2); the candidate is D, its parent C."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = pathlib.Path(temporary.name)
        self.git("init", "-q")
        self.a = self.commit("src/x", "1")
        self.b = self.commit("docs/b", "b")
        self.c = self.commit("docs/c", "c")
        self.d = self.commit("src/x", "2")
        self.base = self.capture("base", self.b)
        self.new = self.capture("new", self.d)

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                               "commit.gpgsign=false", *args], check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, name, text):
        path = self.repo / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        self.git("add", name)
        self.git("commit", "-q", "-m", name)
        return self.git("rev-parse", "HEAD")

    def capture(self, name, commit, barriers=7, gpu_ms=1.0):
        folder = self.repo / name
        (folder / "bench1").mkdir(parents=True)
        (folder / "bench1/frame.png").write_bytes(b"png pixels")
        (folder / "bench1/graph.dot").write_text("digraph {}")
        (folder / "bench1/report.json").write_text(json.dumps(report(barriers, gpu_ms)))
        (folder / "run.json").write_text(json.dumps({"commit": commit, "build": "Release", "layers": {}}))
        return folder

    def tool(self, *args):
        return subprocess.run([sys.executable, "-I", str(TOOL), *map(str, args)], cwd=self.repo,
                              capture_output=True, text=True)

    def freeze(self, folder, commit, parent, *changed):
        return self.tool("freeze", folder, "--commit", commit, "--parent", parent, "--ticket", "07",
                         *(["--changed", *changed] if changed else []))

    def two_links(self):
        for commit, parent in ((self.a, "none"), (self.b, self.a)):
            result = self.freeze(self.base, commit, parent)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def compare(self, *args, parent=None):
        return self.tool("compare", self.base, self.new, "--parent", parent or self.b, *args)


class Compare(Fixture):
    def setUp(self):
        super().setUp()
        self.two_links()

    def assert_exit(self, status, result, needle=""):
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        self.assertIn(needle, result.stdout)

    def test_equal_folders_with_other_times_pass(self):
        (self.new / "bench1/report.json").write_text(json.dumps(report(gpu_ms=9.0)))
        self.assert_exit(0, self.compare())

    def test_flipped_byte_and_extra_barrier(self):
        (self.new / "bench1/frame.png").write_bytes(b"png pixelz")
        (self.new / "bench1/report.json").write_text(json.dumps(report(barriers=8)))
        result = self.compare()
        self.assert_exit(1, result, "bench1/frame.png")
        self.assertIn("graph.barriers 7 -> 8", result.stdout)

    def test_file_on_one_side_only(self):
        (self.new / "bench1/extra.pfm").write_bytes(b"x")
        self.assert_exit(1, self.compare(), "bench1/extra.pfm")

    def test_flip_byte_control(self):
        self.assert_exit(1, self.compare("--flip-byte"), "bench1/frame.png")
        self.assertEqual((self.new / "bench1/frame.png").read_bytes(), b"png pixels")

    def test_wrong_declared_parent(self):
        self.assert_exit(2, self.compare(parent=self.a), "last link")

    def test_base_folder_is_not_the_recorded_one(self):
        (self.base / "bench1/graph.dot").write_text("digraph { x }")
        self.assert_exit(2, self.compare(), "BASE")

    def test_two_runs_of_the_linked_commit(self):
        self.assertEqual(self.freeze(self.base, self.d, self.b).returncode, 0)
        self.assert_exit(0, self.compare(parent=self.d))

    def test_skipped_link(self):
        self.commit("src/x", "3")
        e = self.commit("docs/e", "e")
        (self.new / "run.json").write_text(json.dumps({"commit": e, "build": "Release", "layers": {}}))
        self.assert_exit(2, self.compare(), "skipped")

    def test_other_build_type(self):
        (self.new / "run.json").write_text(json.dumps({"commit": self.d, "build": "Debug", "layers": {}}))
        self.assert_exit(2, self.compare(), "build")


class Freeze(Fixture):
    def links(self):
        return json.loads((self.repo / MANIFEST).read_text())

    def test_chain_grows_only_by_declared_changes(self):
        self.two_links()
        (self.new / "bench1/frame.png").write_bytes(b"other")
        self.assertEqual(self.freeze(self.new, self.d, self.b).returncode, 1)
        self.assertEqual(self.freeze(self.new, self.d, self.b, "bench1/frame.png", "bench1/graph.dot").returncode, 1)
        self.assertEqual(len(self.links()), 2)
        self.assertEqual(self.freeze(self.new, self.d, self.b, "bench1/frame.png").returncode, 0)
        self.assertEqual(self.links()[-1]["changed"], ["bench1/frame.png"])

    def test_parent_is_not_the_last_link(self):
        self.two_links()
        self.assertEqual(self.freeze(self.new, self.d, self.a).returncode, 2)
        self.assertEqual(len(self.links()), 2)


def trace(flags_of_frame_31):
    return ("kind,index,bench,flags,frameMs\n" "frame,0,0,4,1.0\n" f"frame,31,0,{flags_of_frame_31},1.0\n"
            "switch,31,0,,,\n")


FAKE_BINARY = f"""#!{sys.executable}
import os, pathlib, sys
args = sys.argv[1:]
value = lambda name: pathlib.Path(args[args.index(name) + 1])
if "--capture-sequence" in args:
    value("--capture-sequence").mkdir()
    for frame in ("000000", "000031"):
        if frame != os.environ.get("FAKE_NO_FRAME"):
            (value("--capture-sequence") / f"frame-{{frame}}.png").write_bytes(b"png")
    value("--frame-trace").write_text({trace("FLAGS")!r}.replace("FLAGS", os.environ.get("FAKE_FLAGS", "0")))
else:
    value("--capture").write_bytes(b"png")
value("--report").write_text({json.dumps(report())!r})
value("--dump-graph").write_text("digraph {{}}")
status = 1 if "--debug-meshlets-corrupt" in args else 0
print("EXIT", status)
sys.exit(status)
"""


class CachedFrame(unittest.TestCase):
    def test_compile_flag_of_frame_31(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "trace.csv"
            for flags, compiled in ((0, False), (1, False), (4, True), (5, True)):
                path.write_text(trace(flags))
                self.assertEqual(refactor_identity.compiled_on_cached_frame(path), compiled, flags)


class Run(Fixture):
    CASES = [{"name": "pair", "args": [], "pair": True},
             {"name": "overflow", "args": ["--debug-meshlets-corrupt", "count"], "exit": 1}]

    def setUp(self):
        super().setUp()
        build = self.repo / "build"
        build.mkdir()
        (build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
        self.binary = build / "phosphor"
        self.binary.write_text(FAKE_BINARY)
        self.binary.chmod(0o755)
        (self.repo / "cases.json").write_text(json.dumps(self.CASES))

    def run_cases(self, out="out", **environment):
        return subprocess.run([sys.executable, "-I", str(TOOL), "run", str(self.binary), out, "--cases", "cases.json"],
                              cwd=self.repo, capture_output=True, text=True, env={**os.environ, **environment})

    def test_two_runs_give_identical_folders(self):
        for out in ("one", "two"):
            result = self.run_cases(out, MTL_DEBUG_LAYER="1")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        one, two = self.repo / "one", self.repo / "two"
        self.assertEqual(sorted(refactor_identity.outputs(one)),
                         ["overflow/frame.png", "overflow/graph.dot", "overflow/report.json", "pair/graph.dot",
                          "pair/report.json", "pair/sequence/frame-000000.png", "pair/sequence/frame-000031.png"])
        self.assertEqual(refactor_identity.outputs(one), refactor_identity.outputs(two))
        info = json.loads((one / "run.json").read_text())
        self.assertEqual((info["commit"], info["build"], info["layers"]["MTL_DEBUG_LAYER"]), (self.d, "Release", "1"))

    def assert_failed(self, result, needle):
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(needle, result.stdout)
        self.assertFalse((self.repo / "out/run.json").exists())

    def test_second_frame_compiled_the_graph(self):
        self.assert_failed(self.run_cases(FAKE_FLAGS="4"), "pair: frame 31 compiled the graph")

    def test_missing_image(self):
        self.assert_failed(self.run_cases(FAKE_NO_FRAME="000031"), "frame-000031.png")

    def test_unexpected_exit_status(self):
        (self.repo / "cases.json").write_text(json.dumps([{**self.CASES[1], "exit": 0}]))
        self.assert_failed(self.run_cases(), "overflow: process exit 1, expected 0")


if __name__ == "__main__":
    unittest.main()
