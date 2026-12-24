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
    """History O (docs), A (src v1), B (docs), C (docs), D (src v2); the candidate is D, its parent C, the last link B."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = pathlib.Path(temporary.name)
        self.git("init", "-q")
        self.o = self.commit("docs/o", "o")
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

    def capture(self, name, commit):
        folder = self.repo / name
        (folder / "bench1").mkdir(parents=True)
        (folder / "bench1/frame.png").write_bytes(b"png pixels")
        (folder / "bench1/graph.dot").write_text("digraph {}")
        (folder / "bench1/report.json").write_text(json.dumps(report()))
        self.describe(folder, commit)
        return folder

    @staticmethod
    def describe(folder, commit, build="Release", layers={}):
        (folder / "run.json").write_text(json.dumps({"commit": commit, "build": build, "layers": layers}))

    def tool(self, *args):
        return subprocess.run([sys.executable, "-I", str(TOOL), *map(str, args)], cwd=self.repo,
                              capture_output=True, text=True)

    def freeze(self, folder, *changed):
        return self.tool("freeze", folder, "--ticket", "07", *(["--changed", *changed] if changed else []))

    def two_links(self):
        for folder in (self.capture("first", self.a), self.base):
            self.assert_exit(0, self.freeze(folder))

    def links(self):
        return json.loads((self.repo / MANIFEST).read_text())

    def compare(self, *args):
        return self.tool("compare", self.base, self.new, *args)

    def assert_exit(self, status, result, needle=""):
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        self.assertIn(needle, result.stdout)


class Compare(Fixture):
    def setUp(self):
        super().setUp()
        self.two_links()

    def test_equal_folders_with_other_times_pass(self):
        (self.new / "bench1/report.json").write_text(json.dumps(report(gpu_ms=9.0)))
        self.assert_exit(0, self.compare())

    def test_flipped_byte_and_extra_barrier(self):
        (self.new / "bench1/frame.png").write_bytes(b"png pixelz")
        (self.new / "bench1/report.json").write_text(json.dumps(report(barriers=8)))
        result = self.compare()
        self.assert_exit(1, result, "bench1/frame.png")
        self.assertIn("graph.barriers 7 -> 8", result.stdout)

    def test_another_timed_unit(self):
        other = report()
        other["passes"].append({"name": "Transparent", "gpu_ms": 0.0})
        (self.new / "bench1/report.json").write_text(json.dumps(other))
        self.assert_exit(1, self.compare(), "timed units ['Forward'] -> ['Forward', 'Transparent']")

    def test_file_on_one_side_only(self):
        (self.new / "bench1/extra.pfm").write_bytes(b"x")
        self.assert_exit(1, self.compare(), "bench1/extra.pfm")

    def test_flip_byte_control(self):
        self.assert_exit(1, self.compare("--flip-byte"), "bench1/frame.png")
        self.assertEqual((self.new / "bench1/frame.png").read_bytes(), b"png pixels")

    def test_base_folder_is_not_the_recorded_one(self):
        (self.base / "bench1/graph.dot").write_text("digraph { x }")
        self.assert_exit(2, self.compare(), "BASE")

    def test_a_manifest_without_links(self):
        (self.repo / MANIFEST).unlink()
        self.assert_exit(2, self.compare(), "last link")

    def test_two_runs_of_the_linked_commit(self):
        self.assert_exit(0, self.freeze(self.new))
        self.assert_exit(0, self.compare())


class Follows(Fixture):
    """Both commands refuse a NEW that is not the next step after the last link."""

    def setUp(self):
        super().setUp()
        self.two_links()

    def assert_refused(self, needle):
        self.assert_exit(2, self.compare(), needle)
        self.assert_exit(2, self.freeze(self.new), needle)
        self.assertEqual(len(self.links()), 2)

    def test_skipped_link(self):
        for name in ("src/x", "shaders/x"):
            with self.subTest(name=name):
                self.git("reset", "-q", "--hard", self.c)
                self.commit(name, "3")
                self.describe(self.new, self.commit("docs/e", "e"))
                self.assert_refused("skipped")

    def test_other_build_type(self):
        self.describe(self.new, self.d, build="Debug")
        self.assert_refused("build")

    def test_other_validation_layers(self):
        self.describe(self.new, self.d, layers={"MTL_DEBUG_LAYER": "1"})
        self.assert_refused("layers")

    def test_a_commit_that_git_does_not_know(self):
        self.describe(self.new, "0" * 40)
        self.assert_refused("0" * 40)


class Freeze(Fixture):
    def test_links_name_the_captured_commits(self):
        self.two_links()
        self.assert_exit(0, self.freeze(self.new))
        self.assertEqual([(link["commit"], link["parent"]) for link in self.links()],
                         [(self.a, self.o), (self.b, self.a), (self.d, self.b)])

    def test_chain_grows_only_by_declared_changes(self):
        self.two_links()
        (self.new / "bench1/frame.png").write_bytes(b"other")
        self.assert_exit(1, self.freeze(self.new))
        self.assert_exit(1, self.freeze(self.new, "bench1/frame.png", "bench1/graph.dot"))
        self.assertEqual(len(self.links()), 2)
        self.assert_exit(0, self.freeze(self.new, "bench1/frame.png"))
        self.assertEqual(self.links()[-1]["changed"], ["bench1/frame.png"])

    def test_the_same_commit_is_not_a_second_link(self):
        self.two_links()
        self.assert_exit(2, self.freeze(self.base), "already")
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
        (build / "CMakeCache.txt").write_text(f"CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_HOME_DIRECTORY:INTERNAL={self.repo}\n")
        self.binary = build / "phosphor"
        self.binary.write_text(FAKE_BINARY)
        self.binary.chmod(0o755)
        (self.repo / "cases.json").write_text(json.dumps(self.CASES))

    def run_cases(self, out="out", cwd=None, **environment):
        return subprocess.run([sys.executable, "-I", str(TOOL), "run", str(self.binary), self.repo / out, "--cases", self.repo / "cases.json"],
                              cwd=cwd or self.repo, capture_output=True, text=True,
                              env={**os.environ, "F16_GPU_LOCK_FILE": str(self.repo / "gpu.lock"), "F16_GPU_LOCK_PS_FILE": os.devnull, **environment})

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

    def test_the_commit_is_the_one_of_the_sources_of_the_binary(self):
        with tempfile.TemporaryDirectory() as elsewhere:
            subprocess.run(["git", "clone", "-q", str(self.repo), elsewhere], check=True)
            subprocess.run(["git", "-C", elsewhere, "checkout", "-q", self.a], check=True)
            self.assert_exit(0, self.run_cases(cwd=elsewhere))
        self.assertEqual(json.loads((self.repo / "out/run.json").read_text())["commit"], self.d)

    def test_a_modified_tree_is_refused(self):
        for name in ("src/x", "src/new", "shaders/new", "cmake/new", "tools/variant_gen/new", "CMakeLists.txt"):
            with self.subTest(name=name):
                (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
                (self.repo / name).write_text("modified")
                refused = self.run_cases()
                self.git("checkout", "-q", "src")
                self.git("clean", "-qfd", "src", "shaders", "cmake", "tools", "CMakeLists.txt")
                self.assert_exit(2, refused, name.split("/")[0])
                self.assertFalse((self.repo / "out").exists())
        self.assert_exit(0, self.run_cases())  # captures and other files of the folder are not sources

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
