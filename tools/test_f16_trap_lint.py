#!/usr/bin/env python3
"""Tests of the F16 trap linter (tools/semgrep/phosphor-traps.yml, tools/f16_trap_lint.sh).

CPU only, offline; every scenario runs in a throwaway git repository under tempfile. Exit 77 (skip)
when semgrep is not installed.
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
SCRIPT = ROOT / "tools" / "f16_trap_lint.sh"
RULES = ROOT / "tools" / "semgrep" / "phosphor-traps.yml"
SEMGREP_DIR = ROOT / "tools" / "semgrep"

ENV = dict(os.environ, SEMGREP_ENABLE_VERSION_CHECK="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
           GIT_TERMINAL_PROMPT="0")

OLD_CPP = """#include <x>
void f(Enc* enc, Heap* h) {
    enc->writeTimestampIntoHeap(h, 0);
    int a = 1;
}
"""
CLEAN_CPP = """#include <x>
void f(Enc* enc, Heap* h) {
    enc->writeTimestamp(h, 0);
    int a = 1;
}
"""


def run(cmd, cwd, check=True):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=ENV)
    if check and r.returncode != 0:
        raise RuntimeError("%s failed: %s %s" % (cmd, r.stdout, r.stderr))
    return r


def semgrep_available():
    return shutil.which("semgrep") is not None and shutil.which("git") is not None


class SemgrepRuleTests(unittest.TestCase):
    def semgrep_test(self, tests_dir, config_dir):
        return run(["semgrep", "--test", "--metrics=off", "--disable-version-check", "--config", str(config_dir),
                    str(tests_dir)], cwd=ROOT, check=False)

    def test_semgrep_test_passes(self):
        r = self.semgrep_test(SEMGREP_DIR / "tests", SEMGREP_DIR)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("All tests passed", r.stdout + r.stderr)

    def test_semgrep_test_negative_control(self):
        # A wrong annotation (a real finding marked "ok") must make semgrep --test fail.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "semgrep"
            shutil.copytree(SEMGREP_DIR, cfg)
            sample = cfg / "tests" / "phosphor-traps" / "cpp" / "phosphor-traps.cpp"
            text = sample.read_text()
            self.assertIn("// ruleid: write-timestamp-into-heap", text)
            sample.write_text(text.replace("// ruleid: write-timestamp-into-heap", "// ok: write-timestamp-into-heap"))
            r = self.semgrep_test(cfg / "tests", cfg)
            self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_every_rule_has_a_positive_sample(self):
        import re
        rules = re.findall(r"^  - id: (\S+)", RULES.read_text(), re.M)
        self.assertGreaterEqual(len(rules), 10)
        blob = "".join(p.read_text() for p in (SEMGREP_DIR / "tests" / "phosphor-traps").rglob("*") if p.is_file())
        for rule in rules:
            self.assertIn("// ruleid: " + rule, blob, rule)

    def scan(self, path, cwd=ROOT):
        r = run(["semgrep", "scan", "--config", str(RULES), "--json", "--quiet", "--metrics=off",
                 "--disable-version-check", "--disable-nosem", str(path)], cwd=cwd)
        return [x["check_id"].rsplit(".", 1)[-1] for x in json.loads(r.stdout)["results"]]

    def test_path_exclusions(self):
        # bench/ spikes use the raw API on purpose; the macro-routed header is clean.
        samples = SEMGREP_DIR / "tests" / "path-excluded"
        self.assertEqual(self.scan(samples / "bench" / "sample.cpp"), [])
        self.assertEqual(self.scan(samples / "fp-contract-ok" / "sample.h"), [])

    def test_path_exclusions_negative_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            cpp = Path(tmp) / "src" / "sample.cpp"
            cpp.parent.mkdir()
            shutil.copy(SEMGREP_DIR / "tests" / "path-excluded" / "bench" / "sample.cpp", cpp)
            self.assertIn("gpu-resource-outside-gpumemory", self.scan("src/sample.cpp", tmp))
            hdr = Path(tmp) / "shaders" / "x.h"
            hdr.parent.mkdir()
            text = (SEMGREP_DIR / "tests" / "path-excluded" / "fp-contract-ok" / "sample.h").read_text()
            hdr.write_text("\n".join(l for l in text.split("\n") if "PHOSPHOR_FP_STRICT" not in l))
            self.assertIn("msl-header-fp-contract-without-strict-macro", self.scan("shaders/x.h", tmp))


class WrapperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        run(["git", "init", "-q", "-b", "phase/f16"], self.repo)
        (self.repo / "tools" / "semgrep").mkdir(parents=True)
        shutil.copy(SCRIPT, self.repo / "tools" / "f16_trap_lint.sh")
        shutil.copy(RULES, self.repo / "tools" / "semgrep" / "phosphor-traps.yml")
        (self.repo / "src").mkdir()
        self.write("src/old.cpp", OLD_CPP)
        self.write("src/other.cpp", CLEAN_CPP)
        self.commit("base")
        run(["git", "checkout", "-q", "-b", "work"], self.repo)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, text):
        p = self.repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self, msg):
        run(["git", "add", "-A"], self.repo)
        run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", "commit", "-q", "-m", msg],
            self.repo)

    def lint(self, *args):
        return run(["bash", "tools/f16_trap_lint.sh", *args], self.repo, check=False)

    def test_old_violation_on_unchanged_line_is_ignored(self):
        # old.cpp keeps its violation; the diff only adds an unrelated line.
        self.write("src/old.cpp", OLD_CPP + "int added_line = 2;\n")
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout, "")

    def test_clean_tree_passes(self):
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_new_violation_on_added_line_is_reported(self):
        self.write("src/other.cpp", CLEAN_CPP.replace("int a = 1;", "int a = 1;\n    enc->invalidateCounterRange(r);"))
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertRegex(r.stdout, r"^src/other\.cpp:5: invalidate-counter-range: ", )

    def test_negative_control_same_line_edited_back_to_old(self):
        # The same file without the violation passes (the check can fail and can pass).
        self.write("src/other.cpp", CLEAN_CPP.replace("int a = 1;", "int a = 1;\n    enc->resolveCounterRange(r);"))
        self.assertEqual(self.lint().returncode, 0)

    def test_untracked_new_file_is_scanned(self):
        self.write("src/new.cpp", "void g(MTL::Device* device) {\n    auto* b = device->newBuffer(16, 0);\n}\n")
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("src/new.cpp:2: gpu-resource-outside-gpumemory: ", r.stdout)

    def test_waiver_with_both_notes_passes(self):
        self.write("src/other.cpp", CLEAN_CPP + (
            "// F16-EXCEPTION(F16-12): no frame is in flight during teardown\n"
            "void g(Heap* h) { h->invalidateCounterRange(r); } // nosemgrep: invalidate-counter-range\n"))
        r = self.lint("--json", str(self.repo / "out.json"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("waived src/other.cpp:7: invalidate-counter-range (F16-12)", r.stderr)
        data = json.loads((self.repo / "out.json").read_text())
        self.assertEqual(data["findings"], [])
        self.assertEqual(data["waived"][0]["ticket"], "F16-12")

    def test_waiver_notes_on_separate_lines_above(self):
        self.write("src/other.cpp", CLEAN_CPP + (
            "// F16-EXCEPTION(F16-12): teardown only\n"
            "// nosemgrep: invalidate-counter-range\n"
            "void g(Heap* h) { h->invalidateCounterRange(r); }\n"))
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_nosemgrep_without_exception_note_is_reported(self):
        self.write("src/other.cpp", CLEAN_CPP + "void g(Heap* h) { h->invalidateCounterRange(r); } // nosemgrep: invalidate-counter-range\n")
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("src/other.cpp:6: missing-exception-note: ", r.stdout)
        self.assertIn("src/other.cpp:6: invalidate-counter-range: ", r.stdout)

    def test_bare_nosemgrep_is_reported(self):
        self.write("src/other.cpp", CLEAN_CPP + "int b = 3; // nosemgrep\n")
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("src/other.cpp:6: missing-exception-note: ", r.stdout)

    def test_waiver_for_another_rule_does_not_apply(self):
        self.write("src/other.cpp", CLEAN_CPP + (
            "// F16-EXCEPTION(F16-12): reason\n"
            "void g(Heap* h) { h->invalidateCounterRange(r); } // nosemgrep: write-timestamp-into-heap\n"))
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("src/other.cpp:7: invalidate-counter-range: ", r.stdout)

    def test_exception_note_without_ticket_text_is_not_a_note(self):
        self.write("src/other.cpp", CLEAN_CPP + (
            "// F16-EXCEPTION(): reason\n"
            "void g(Heap* h) { h->invalidateCounterRange(r); } // nosemgrep: invalidate-counter-range\n"))
        self.assertEqual(self.lint().returncode, 1)

    def test_explicit_base_and_committed_changes(self):
        self.write("src/other.cpp", CLEAN_CPP + "void g(Heap* h) { h->invalidateCounterRange(r); }\n")
        self.commit("violation")
        self.assertEqual(self.lint().returncode, 1)  # merge-base with phase/f16 is the base commit
        r = self.lint("--base", "HEAD")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)  # nothing added since HEAD

    def test_shader_and_header_rules_through_the_wrapper(self):
        self.write("shaders/k.metal", "kernel void k(uint t [[thread_position_in_grid]]) {\n    while (true) { break; }\n}\n")
        self.write("shaders/m.h", "#pragma clang fp contract(off)\nstatic inline float f(float a) { return a; }\n")
        self.write("src/renderer/gpu_types.h", "struct S {\n    float3 pos;\n    float x;\n};\n")
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        for expected in ("shaders/k.metal:2: msl-unbounded-loop", "shaders/m.h:1: msl-header-fp-contract-without-strict-macro",
                         "src/renderer/gpu_types.h:2: shared-struct-vector-member"):
            self.assertIn(expected, r.stdout)

    def test_fp_contract_with_macro_passes(self):
        self.write("shaders/m.h", '#define PHOSPHOR_FP_STRICT _Pragma("clang fp contract(off)")\n#pragma clang fp contract(off)\n')
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_excluded_paths_pass(self):
        self.write("src/platform/metal/gpu_memory.cpp", "void g(MTL::Device* device) { device->newBuffer(1, 0); }\n")
        self.write("src/platform/metal/pipeline_cache.cpp", "void g(MTL::Device* device) { device->newCompiler(d, &e); }\n")
        self.write("bench/spike/s.cpp", "void g(MTL::Device* device) { device->newBuffer(1, 0); }\n")
        self.write("src/platform/metal/legit.cpp", "void g(Ctx& c) { c.memory().newBuffer(1, 0, cat, \"x\"); heap_->newTexture(d); memory_->newTexture(d); }\n")
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # negative control: the same code elsewhere is reported
        self.write("src/platform/metal/other_memory.cpp", "void g(MTL::Device* device) { device->newBuffer(1, 0); }\n")
        self.assertEqual(self.lint().returncode, 1)

    def test_range_for_rule_through_the_wrapper(self):
        self.write("tests/t.cpp", "void f() {\n    for (const auto& m : Built(\"x\").store.materials()) { (void)m; }\n}\n")
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("tests/t.cpp:2: range-for-over-member-of-temporary", r.stdout)

    def test_all_reports_every_finding_and_exits_zero(self):
        r = self.lint("--all")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("src/old.cpp:3: write-timestamp-into-heap", r.stdout)

    def test_usage_errors(self):
        self.assertEqual(self.lint("--bogus").returncode, 2)
        self.assertEqual(self.lint("--base", "no-such-ref").returncode, 2)


class RealTreeTests(unittest.TestCase):
    KNOWN = [
        ("src/platform/metal/gpu_timestamps.cpp", "invalidate-counter-range"),
        ("src/platform/metal/scene_renderer.cpp", "execute-commands-in-buffer"),
        ("shaders/materials/exact_math_begin.h", "msl-header-fp-contract-without-strict-macro"),
    ]

    def test_all_on_the_real_tree_reports_the_known_sites(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "all.json"
            r = run(["bash", str(SCRIPT), "--all", "--json", str(out)], ROOT, check=False)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            data = json.loads(out.read_text())
        seen = {(f["file"], f["rule"]) for f in data["findings"] + data["waived"]}
        for site in self.KNOWN:
            self.assertIn(site, seen)
        # tests/test_terrain_fixture.cpp:152 (defect D08) is reported until the F16-B0 fix lands.
        terrain = [f for f in data["findings"] if f["file"] == "tests/test_terrain_fixture.cpp"]
        for f in terrain:
            self.assertEqual((f["line"], f["rule"]), (152, "range-for-over-member-of-temporary"))
        # every reported rule is a known rule: nothing spurious (for example the GpuMemory call sites)
        self.assertNotIn("gpu-resource-outside-gpumemory", {f["rule"] for f in data["findings"]})
        self.assertNotIn("missing-exception-note", {f["rule"] for f in data["findings"]})


if __name__ == "__main__":
    if not semgrep_available():
        print("SKIP: semgrep or git not found")
        sys.exit(77)
    unittest.main()
