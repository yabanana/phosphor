"""Mutation checks use a tiny independent Git working tree."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import mutation


class Mutation(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name).resolve()
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        self.parser = argparse.ArgumentParser()
        mutation.add_arguments(self.parser)
        (self.root / "rule.py").write_text("def allow(x): return x >= 1\n")
        self.write_test("self.assertTrue(allow(1), 'boundary')")
        self.python = ["--file", "rule.py", "--test", "check.py::Rule::test_allow",
                       "--old", ">=", "--new", ">", "--expect", "boundary"]

    def write_test(self, body):
        (self.root / "check.py").write_text(
            "import unittest\nfrom rule import allow\nclass Rule(unittest.TestCase):\n"
            f"    def test_allow(self): {body}\n")

    def check(self, *args, status="incomplete"):
        parsed = self.parser.parse_args(args)
        result = mutation.run(parsed, root=self.root)
        self.assertEqual(status, result["status"], result)
        self.assertEqual((self.root / "rule.py").read_text(), "def allow(x): return x >= 1\n")
        return result

    def test_planning_and_execution(self):
        self.write_test("raise RuntimeError('must not run')")
        self.check(*self.python, status="planned")
        self.write_test("self.assertTrue(allow(1), 'boundary')")
        self.check(*self.python, "--execute", status="pass")
        self.check(*self.python, "--execute", status="pass")
        self.assertFalse((self.root / "__pycache__").exists())

    def test_survivor_wrong_assertion_and_broken_baseline(self):
        self.write_test("self.assertTrue(allow(2))")
        self.check(*self.python, "--execute", status="fail")
        self.write_test("self.assertTrue(allow(1), 'different reason')")
        self.check(*self.python, "--execute", status="fail")
        for body in ("self.fail('boundary')", "self.skipTest('no backend')", "raise RuntimeError('boundary')"):
            self.write_test(body)
            self.check(*self.python, "--execute")
        self.check(*self.python, "--test", "check.py::Rule::test_missing", "--execute")

    def test_timeout_and_syntax_error(self):
        self.write_test("import time; time.sleep(2)")
        self.check(*self.python, "--execute", "--timeout", "0.1")
        self.write_test("self.assertTrue(allow(1), 'boundary')")
        self.check(*self.python, "--execute", "--new", "invalid Python")

    def test_reject_ambiguous_patch_or_external_paths(self):
        for old in ("", "missing", "x", ">"):
            self.check(*self.python, "--old", old)
        (self.root / "link.py").symlink_to("rule.py")
        for name in ("../rule.py", "link.py", str(self.root / "rule.py")):
            self.check(*self.python, "--file", name)

    @unittest.skipUnless(shutil.which("clang++"), "clang++ unavailable")
    def test_cpp_requires_specific_runtime_failure(self):
        (self.root / "src").mkdir()
        (self.root / "src/guard.h").write_text('#include "limits.h"\nconstexpr bool allowed(int x){return x >= limit;}')
        (self.root / "src/limits.h").write_text("constexpr int limit = 1;")
        (self.root / "test.cpp").write_text(
            '#include "guard.h"\nextern "C" int puts(const char *);\n'
            'int main(){ if (allowed(1)) return 0; puts("boundary"); return 1; }')
        args = ["--file", "src/guard.h", "--test", "test.cpp", "--old", ">=", "--new", ">",
                "--expect", "boundary", "--execute", "--include", "src/limits.h"]
        self.check(*args, status="pass")
        self.check(*args, "--new", "boundary")  # The compiler can echo the expected text.
        self.check(*args, "--expect", "something else", status="fail")
