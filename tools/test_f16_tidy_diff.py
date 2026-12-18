#!/usr/bin/env python3
"""Tests of tools/f16_tidy_diff.sh (clang-tidy on added lines only).

CPU only, offline; every scenario runs in a throwaway git repository under tempfile with a tiny
compile_commands.json. Exit 77 (skip) when Homebrew LLVM's clang-tidy is missing.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "f16_tidy_diff.sh"
TIDY_CONFIG = ROOT / "tools" / "clang-tidy" / "f16.clang-tidy"

ENV = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0")


def llvm_prefix():
    try:
        r = subprocess.run(["brew", "--prefix", "llvm"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    prefix = r.stdout.strip()
    if r.returncode == 0 and prefix and (Path(prefix) / "bin" / "clang-tidy").exists():
        return prefix
    return None


def run(cmd, cwd, check=True):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=ENV)
    if check and r.returncode != 0:
        raise RuntimeError("%s failed: %s %s" % (cmd, r.stdout, r.stderr))
    return r


OLD = "int f() {\n    int old;\n    old = 1;\n    return old;\n}\n"
CLEAN = "int g() {\n    int a = 2;\n    return a;\n}\n"


class TidyDiffTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        run(["git", "init", "-q", "-b", "phase/f16"], self.repo)
        (self.repo / "tools").mkdir()
        shutil.copy(SCRIPT, self.repo / "tools" / "f16_tidy_diff.sh")
        (self.repo / "tools" / "clang-tidy").mkdir(parents=True, exist_ok=True)
        shutil.copy(TIDY_CONFIG, self.repo / "tools" / "clang-tidy" / "f16.clang-tidy")
        (self.repo / "src").mkdir()
        self.write("src/old.cpp", OLD)
        self.write("src/clean.cpp", CLEAN)
        self.build = self.repo / "build"
        self.build.mkdir()
        self.write_db(["src/old.cpp", "src/clean.cpp"])
        (self.repo / ".gitignore").write_text("build/\n")
        run(["git", "add", "-A"], self.repo)
        run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "base"],
            self.repo)
        run(["git", "checkout", "-q", "-b", "work"], self.repo)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, text):
        p = self.repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def write_db(self, files):
        db = [{"directory": str(self.repo), "command": "clang++ -std=c++20 -c " + f, "file": str(self.repo / f)}
              for f in files]
        (self.build / "compile_commands.json").write_text(json.dumps(db))

    def tidy(self, *args):
        env = dict(ENV, F16_LLVM_PREFIX=PREFIX)
        return subprocess.run(["bash", "tools/f16_tidy_diff.sh", "--build-dir", str(self.build), *args], cwd=self.repo,
                              capture_output=True, text=True, env=env)

    def test_unchanged_files_pass(self):
        r = self.tidy()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_old_violation_on_untouched_lines_passes(self):
        # old.cpp has an uninitialised variable on an old line; the diff only appends a clean function.
        self.write("src/old.cpp", OLD + CLEAN.replace("g()", "h()"))
        r = self.tidy()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_added_uninitialised_variable_is_reported(self):
        self.write("src/clean.cpp", CLEAN + "int h() {\n    int fresh;\n    fresh = 3;\n    return fresh;\n}\n")
        r = self.tidy()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("cppcoreguidelines-init-variables", r.stdout)
        self.assertRegex(r.stdout, r"src/clean\.cpp:6:\d+: ")

    def test_untracked_new_file_is_checked(self):
        self.write("src/new.cpp", "int n() {\n    int z;\n    z = 1;\n    return z;\n}\n")
        self.write_db(["src/old.cpp", "src/clean.cpp", "src/new.cpp"])
        r = self.tidy()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("src/new.cpp:2:", r.stdout)

    def test_msl_header_under_shaders_is_not_tidied(self):
        # Writer 02: an MSL header (it includes <metal_stdlib>) under shaders/ is not C++ and must not reach clang-tidy.
        msl = "#pragma once\n#include <metal_stdlib>\nint q();\n"
        self.write("shaders/m.h", msl)
        r = self.tidy()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # Control: the same header outside shaders/ reaches clang-tidy and fails on its added include line.
        self.write("src/m.h", msl)
        r = self.tidy()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("src/m.h:2:", r.stdout)
        self.assertNotIn("shaders/m.h", r.stdout)

    def test_explicit_base(self):
        self.write("src/clean.cpp", CLEAN + "int h() {\n    int fresh;\n    fresh = 3;\n    return fresh;\n}\n")
        run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", "commit", "-aqm", "v"], self.repo)
        self.assertEqual(self.tidy().returncode, 1)  # merge-base with phase/f16
        self.assertEqual(self.tidy("--base", "HEAD").returncode, 0)

    def test_missing_compilation_database_is_an_error(self):
        (self.build / "compile_commands.json").unlink()
        self.write("src/clean.cpp", CLEAN + "int k() { return 0; }\n")
        r = self.tidy()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_usage_error(self):
        r = subprocess.run(["bash", "tools/f16_tidy_diff.sh"], cwd=self.repo, capture_output=True, text=True,
                           env=dict(ENV, F16_LLVM_PREFIX=PREFIX))
        self.assertEqual(r.returncode, 2)


PREFIX = llvm_prefix()

if __name__ == "__main__":
    if PREFIX is None:
        print("SKIP: Homebrew LLVM clang-tidy not found")
        sys.exit(77)
    unittest.main()
