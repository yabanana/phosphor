#!/usr/bin/env python3
"""CPU tests of tools/refactor_identity.py: synthetic captures, a throwaway git repository, a fake binary."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

TOOL = pathlib.Path(__file__).resolve().parent / "refactor_identity.py"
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
        return json.loads((self.repo / MANIFEST).read_text())["links"]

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


if __name__ == "__main__":
    unittest.main()
