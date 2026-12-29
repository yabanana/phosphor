"""Black-box checks with a real, tiny Git history. No engine build or GPU."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cli

CLI = Path(__file__).resolve().parents[1] / "cli.py"


class QualityCLI(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.git("init", "-q")
        self.write("src/core/b.h", "#pragma once\n")
        self.write("src/core/a.cpp", '#include "core/b.h"\nint f(int x) { return x; }\n')
        self.git("add", "src")
        self.git("-c", "user.name=Test", "-c", "user.email=t@example.org", "commit", "-qm", "base")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def cli(self, *args, expected=0):
        result = subprocess.run([sys.executable, str(CLI), *args, "--json"],
                                text=True, capture_output=True, cwd=self.root)
        self.assertEqual(result.returncode, expected, result.stderr + result.stdout[:500])
        return json.loads(result.stdout)

    def test_diff_includes_staged_unstaged_new_and_removed(self):
        self.write("src/core/a.cpp", "int f(int x) { if (x > 0) return x; return -1; }\n")
        self.git("add", "src/core/a.cpp")
        self.write("src/core/a.cpp", "int f(int x) { if (x > 0) return x; if (x < 0) return -1; return 0; }\n")
        (self.root / "src/core/b.h").unlink()
        self.write("src/core/new file.cpp", "void added() {}\n")
        current = self.git("status", "--porcelain")
        report = self.cli("diff")
        self.assertEqual(report["metrics"]["decisions"], 2)
        self.assertEqual(report["changes"]["deleted"], ["src/core/b.h"])
        self.assertEqual(report["changes"]["added"], ["src/core/new file.cpp"])
        self.assertEqual(self.git("status", "--porcelain"), current)
        self.assertFalse(self.cli("diff", "--head", "HEAD")["changes"]["added"])

    def test_diff_keeps_unchanged_hotspots_in_touched_files(self):
        hard = "int hard(int x) { if (x) { if (x > 1) return x; } return 0; }\n"
        self.write("src/core/a.cpp", hard + "int easy(int x) { return x ? x : -1; }\n")
        self.write("src/core/b.h", "int elsewhere(int x) { return x && x && x && x; }\n")
        self.git("add", "src")
        self.git("-c", "user.name=Test", "-c", "user.email=t@example.org", "commit", "-qm", "base")
        self.write("src/core/a.cpp", hard + "int easy(int x) { return x; }\n")
        report = self.cli("review")
        self.assertLess(report["metrics"]["decisions"], 0)
        self.assertNotIn("hard", str(report["functions"]))
        for side in ("before", "after"):
            peak = report["touched_peaks"][side]["cyclomatic"]
            self.assertEqual((peak["name"], peak["cyclomatic"]), ("hard", 3))
            self.assertEqual(report["touched_peaks"][side]["cognitive"]["name"], "hard")
        self.assertEqual(self.cli("diff", "--head", "HEAD")["touched_peaks"], {"before": {}, "after": {}})

    def test_audit_identifies_stored_peaks_and_missing_data(self):
        (self.root / "src/core/a.cpp").unlink()
        report = self.cli("diff")
        ticket = dict(command="audit", ticket="t", base="a"*40, metrics={},
                      first=dict(commit="b"*40, report=report))
        with redirect_stdout(StringIO()) as out:
            cli.show_measurements(ticket, 1)
        self.assertIn("checkpoint " + "b"*40, out.getvalue())
        self.assertIn(report["touched_peaks"]["before"]["cyclomatic"]["signature"], out.getvalue())
        self.assertIn("(after) no measured definitions", out.getvalue())
        ticket.update(candidate=dict(commit="c"*40, report={}))
        with redirect_stdout(StringIO()) as out:
            cli.show_measurements(ticket, 1)
        self.assertIn("ready " + "c"*40, out.getvalue())
        self.assertIn("not recorded", out.getvalue())
        self.assertNotIn("checkpoint", out.getvalue())

    def test_block_new_portability_violation_and_preserve_known_debt(self):
        self.write("src/core/b.h", "#include <Metal/Metal.hpp>\n")
        self.write("src/options/o.h", "#include <Metal/Metal.hpp>\n")
        report = self.cli("review", expected=1)
        self.assertEqual({f["path"] for f in report["findings"] if f["rule"] == "architecture.apple-in-core"},
                         {"src/core/b.h", "src/options/o.h"})
        self.git("add", "src")
        self.git("-c", "user.name=Test", "-c", "user.email=t@example.org", "commit", "-qm", "legacy")
        self.write("src/core/b.h", "\n#include <Metal/Metal.hpp>\n")
        self.assertEqual(self.cli("review")["findings"], [])

    def test_missing_ref_and_missing_tool_input_are_incomplete(self):
        self.assertEqual(self.cli("diff", "--base", "missing", expected=2)["status"], "incomplete")
        self.assertEqual(self.cli("run", "tidy", "--execute", expected=2)["status"], "incomplete")

    def test_source_proof_requires_definitions_from_requested_revision(self):
        self.assertEqual(self.cli("prove", "--case", "ranges", expected=2)["status"], "incomplete")
        self.write("src/core/types.h", "namespace phosphor { using u32 = uint32_t; }")
        self.write("src/rendergraph/render_graph.h", """
            struct Lifetime {
                u32 first;
                u32 last;
                bool used() const { return first <= last; }
                bool overlaps(const Lifetime& o) const {
                    return used() && o.used() && first < o.last && o.first <= last;
                }
            };""")
        report = self.cli("prove", "--case", "lifetime", expected=1)
        self.assertIn("counterexample", report["obligations"][0])
        self.cli("prove", "--case", "lifetime", "--head", "HEAD", expected=2)
        automatic = self.cli("review", expected=1)
        self.assertIn("formal.fail", [entry["rule"] for entry in automatic["findings"]])
        self.cli("review", "--formal", expected=1)

    def test_history_minimality_and_shared_bit_control(self):
        report = self.cli("states")
        self.assertEqual(report["metrics"]["minimum_bits"], 2)
        self.assertEqual(len(report["model"]["witnesses"]), 6)
        bad = CLI.parent / "models/shared-history.json"
        result = self.cli("states", "--candidate", str(bad), expected=1)
        self.assertEqual(result["comparison"]["counterexample"]["inputs"], ["frame-A", "frame-B"])

    def test_float_contract_and_malformed_json(self):
        path = CLI.parent / "models/half-scale.json"
        result = self.cli("prove", "--contract", str(path), "--smt2")
        self.assertIn("smt2", result["obligations"][0])
        self.write("invalid.json", '{"states": {}, "states": null}')
        self.cli("states", "--candidate", "invalid.json", expected=2)
        self.cli("prove", "--contract", str(path), "--head", "HEAD", expected=2)

    def test_cycles_and_test_that_pins_text(self):
        self.write("src/core/b.h", '#include "core/c.h"\n')
        self.write("src/core/c.h", '#include "core/b.h"\n')
        self.write("tests/trap.cpp", 'auto s = readSource("src/core/b.h");\nCHECK(countOf(s, "foo();") == 1);\n')
        rules = {f["rule"] for f in self.cli("review")["findings"]}
        self.assertTrue({"architecture.include-cycle", "test.source-coupling"} <= rules)

    def test_duplicate_parameterized_logic_and_small_common_fragment(self):
        block = "\n".join(f"total += values[{i}] * 17;" for i in range(25))
        self.write("src/core/d.cpp", block)
        self.write("src/core/e.cpp", "// formatted\n" + block.replace("total", "sum"))
        self.assertGreater(self.cli("duplication")["metrics"]["clone_groups"], 0)
        self.git("add", "src")
        self.git("-c", "user.name=Test", "-c", "user.email=t@example.org", "commit", "-qm", "duplication")
        other = self.root / "src/core/e.cpp"
        other.write_text("\n" + other.read_text())
        self.assertFalse(self.cli("review")["findings"])

    def test_run_plans_are_inert(self):
        self.write("CMakeLists.txt", "option(PHOSPHOR_SANITIZE OFF)\n")
        data = self.cli("run", "asan")
        self.assertEqual(data["status"], "planned")
        self.assertFalse((self.root / "build").exists())
        short = subprocess.run([sys.executable, str(CLI), "run", "asan", "--ex"],
                               cwd=self.root, capture_output=True, text=True)
        self.assertIn("unrecognized arguments", short.stderr)
        self.assertFalse((self.root / ".cache").exists())

    def test_shader_reads_count_as_consumers_but_getter_calls_do_not(self):
        self.write("src/core/a.cpp", "void set() { a.used = 42; a.leftover = x.leftover(); }")
        self.write("shaders/test.metal", "int f() { return a.used; }")
        warnings = self.cli("dead-code")["findings"]
        self.assertEqual(["leftover"], [f["symbol"] for f in warnings if f["rule"] == "cpp.possible-write-only"])

    def test_bad_compile_database_and_ignored_revision(self):
        self.write("build/CMakeCache.txt", f"CMAKE_HOME_DIRECTORY:INTERNAL={self.root.resolve()}\n")
        self.write("build/compile_commands.json", '[{"file":"src/core/a.cpp"}]')
        self.cli("run", "tidy", "--file", "src/core/a.cpp", "--build-dir", "build", expected=2)
        self.cli("run", "format", "--head", "HEAD", "--file", "src/core/a.cpp", expected=2)

    def test_invalid_ref_is_readable_without_json(self):
        result = subprocess.run([sys.executable, str(CLI), "architecture", "--head", "missing"],
                                text=True, capture_output=True, cwd=self.root)
        self.assertEqual(result.returncode, 2)
        self.assertIn("INCOMPLETE", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_incomplete_if_parser_loses_a_whole_file(self):
        self.write("src/core/a.cpp", "int f(){ if (")
        self.cli("review", expected=2)

    def test_equal_totals_do_not_hide_moved_decisions(self):
        self.write("src/core/a.cpp", "int f(int x) { if(x) return 1; return 2; }")
        self.git("add", "src")
        self.git("-c", "user.name=Test", "-c", "user.email=t@example.org", "commit", "-qm", "condition")
        self.write("src/core/a.cpp", "int f(int x) { return detail(x); }")
        self.write("src/core/impl.hpp", "int detail(int x) { if(x) return 1; return 2; }")
        data = self.cli("review")
        self.assertEqual(data["metrics"]["decisions"], 0)
        self.assertEqual((data["added_decisions"], data["removed_decisions"]), (1, 1))
        self.assertIn("ctest", data["suggested_checks"])
        self.assertNotIn("validation", data["suggested_checks"])

    def test_filter_metal_abi_change(self):
        self.write("src/renderer/gpu_types.h", "struct X { u32 a; };\nstatic_assert(sizeof(X) == 8);")
        report = self.cli("review", expected=1)
        self.assertIn("metal.size", {f["rule"] for f in report["findings"]})

    def test_refuse_symlink_outside_tree(self):
        (self.root / "src/link.h").symlink_to(CLI)
        self.assertEqual(self.cli("inspect", expected=2)["status"], "incomplete")
