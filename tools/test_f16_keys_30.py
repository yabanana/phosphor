#!/usr/bin/env python3
"""F16 ticket 30, runner side (brief 30b): tests of tools/f16_keys/30.py, the module that lands decision 12's PAR-2 key `par2-ballistic`
(ticket 30's ballistic doctest through the ctest f16_par2_ballistic of tests/f16/30b.cmake) and retires 04's placeholder
`pending:PAR-2:30`, and of the `ctest` backend of tools/f16_check.py (`run_ctest`, `ctest_outcome`, the ctest-name rule of
`validate_key`).  No GPU process: the registry, fake backends that write CTest junit files, and real `ctest` runs on a temporary CMake
project without a compiler (`project(... NONE)`).

Every expected value below is typed from ticket 30, from tools/f16_keys/04.py:106, from tests/f16/30b.cmake or from brief 30b, never
produced by the code under test.  Stdlib only.

Run offline (also `ctest -R f16_keys_30_python`):
  python3 -I tools/test_f16_keys_30.py [Class ...]
"""
import contextlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_check  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
KEY = "par2-ballistic"
PLACEHOLDER = "pending:PAR-2:30"
CTEST = "f16_par2_ballistic"
CONTROL = "gravity-flipped"
CONTROL_ENV = "PHOSPHOR_F16_CONTROL"
SPEC = {"gate": "PAR-2", "kind": "ctest", "owner": "30", "threshold": "par2", "controls": ["gravity-flipped"], "scene": None,
        "gated": True, "ctest": "f16_par2_ballistic"}
# The key-line pattern of 04's runner doctest (tests/test_transparency_validation.cpp:752), which skips kind "ctest" (:789).
DOCTEST_LINE = re.compile(r'^\s*"([^"]+)": \{.*"kind": "([a-z0-9-]+)".*"scene": (None|"([^"]*)")')

PASS = (CTEST, "run", "")
FAIL = (CTEST, "fail", '<failure message="Failed"/>')
SKIPPED = (CTEST, "notrun", '<skipped message="skip code 77"/>')
NOT_STARTED = (CTEST, "notrun", "")
TIMED_OUT = (CTEST, "fail", '<failure message="Timeout"/>')
CRASHED = (CTEST, "fail", '<failure message="SEGFAULT"/>')
NO_MESSAGE = (CTEST, "fail", "")
# The probes of RealCtest: a test registered like f16_par2_ballistic (a PASS_REGULAR_EXPRESSION decides, the exit status is ignored).
OBEYS = ('import os\nimport sys\nflipped = os.environ.get("PHOSPHOR_F16_CONTROL") == "gravity-flipped"\n'
         'print("probe failed" if flipped else "probe passed")\nsys.exit(1 if flipped else 0)\n')
IGNORES = 'print("probe passed")\n'
HANGS = ('import os\nimport time\nif os.environ.get("PHOSPHOR_F16_CONTROL") == "gravity-flipped":\n    time.sleep(60)\n'
         'print("probe passed")\n')


def junit_text(cases):
    """A CTest `--output-junit` file in the form CTest 4.5.1 writes (testsuite attributes, one <testcase> per test)."""
    body = "".join(f'\t<testcase name="{name}" classname="{name}" time="0.01" status="{status}">\n'
                   + (f"\t\t{child}\n" if child else "")
                   + "\t\t<properties/>\n\t\t<system-out>output</system-out>\n\t</testcase>\n"
                   for name, status, child in cases)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<testsuite name="(empty)"\n\ttests="' + str(len(cases)) + '"\n\tfailures="0"\n'
            '\tdisabled="0"\n\tskipped="0"\n\thostname=""\n\ttime="0"\n\ttimestamp="2026-12-02T00:00:00"\n\t>\n' + body + "</testsuite>\n")


def active_gates(registry):
    return {gate for gate, row in f16_check.gate_table(registry).items() if row["active"]}


def registered(text):
    """The ctest names a CMake text registers with `add_test(NAME <name>`."""
    return re.findall(r"add_test\(NAME (\S+)", text)


class Env(unittest.TestCase):
    """A resolved temporary folder (the runner resolves --out and --binary) and the test's own GPU lock and process table."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-30-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        (self.tmp / "ps.txt").write_text("")
        env = mock.patch.dict(os.environ, {"F16_GPU_LOCK_FILE": str(self.tmp / "gpu.lock"), "F16_GPU_LOCK_PS_FILE": str(self.tmp / "ps.txt"),
                                           "F16_GPU_LOCK_POLL": "0.01"})
        env.start()
        self.addCleanup(env.stop)
        self.counter = 0

    def fresh(self, stem="out"):
        self.counter += 1
        return self.tmp / f"{stem}{self.counter}"

    def keys_folder(self, include_30=True, text_30=None):
        folder = self.fresh("keys")
        folder.mkdir()
        for path in sorted(KEYS_DIR.glob("*.py")):
            if path.name != "30.py":
                shutil.copy(path, folder / path.name)
        if include_30:
            (folder / "30.py").write_text(text_30 if text_30 is not None else (KEYS_DIR / "30.py").read_text())
        return folder

    def main(self, *argv, backend=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            if backend is not None:
                stack.enter_context(mock.patch.object(f16_check, "run_backend", backend))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            try:
                code = f16_check.main(list(argv))
            except SystemExit as exit_:
                code = exit_.code
        self.stdout, self.stderr = stdout.getvalue(), stderr.getvalue()
        return code


class Registry(Env):
    def setUp(self):
        super().setUp()
        self.registry = f16_check.load_registry()

    def test_a_the_key_is_landed_by_30_and_retires_04s_placeholder(self):
        spec = self.registry.keys[KEY]
        self.assertEqual(spec, dict(SPEC, module="30"))
        self.assertEqual(f16_check.key_state(self.registry, KEY), "active")
        self.assertEqual(f16_check.key_state(self.registry, PLACEHOLDER), "retired")
        self.assertEqual(f16_check.gate_table(self.registry)["PAR-2"], {"keys": [KEY], "active": True})
        self.assertEqual(f16_check._numbers(spec), [])

    def test_a_the_control_and_the_threshold_are_04s(self):
        placeholder = self.registry.keys[PLACEHOLDER]
        self.assertEqual((placeholder["owner"], placeholder["threshold"], placeholder["controls"]), ("30", "par2", ["gravity-flipped"]))
        self.assertEqual(self.registry.keys[KEY]["controls"], placeholder["controls"])
        self.assertEqual(f16_check.THRESHOLDS["gates"]["par2"], {"bound": "analytic O(dt) bound of ticket 30 (asserted by its doctest)"})

    def test_b_without_the_module_par2_stays_pending_and_with_it_only_par2_turns_active(self):
        without = f16_check.load_registry(self.keys_folder(include_30=False))
        self.assertEqual(f16_check.gate_table(without)["PAR-2"], {"keys": [PLACEHOLDER], "active": False})
        with self.assertRaises(f16_check.RegistryError):
            f16_check.select(without, [KEY])
        with_module = f16_check.load_registry(self.keys_folder(include_30=True))
        self.assertEqual(active_gates(with_module) - active_gates(without), {"PAR-2"})
        self.assertEqual(active_gates(without) - active_gates(with_module), set())

    def test_c_a_module_of_another_name_may_not_activate_the_key(self):
        folder = self.fresh("keys-owner")
        folder.mkdir()
        shutil.copy(KEYS_DIR / "04.py", folder / "04.py")
        (folder / "30b.py").write_text((KEYS_DIR / "30.py").read_text())
        with self.assertRaises(f16_check.RegistryError) as caught:
            f16_check.load_registry(folder)
        self.assertIn("owned by ticket 30", str(caught.exception))

    def test_d_one_registry_line_that_the_bench_doctest_skips(self):
        text = (KEYS_DIR / "30.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        found = [m.groups()[:3] for m in map(DOCTEST_LINE.search, block.splitlines()) if m]
        self.assertEqual(found, [(KEY, "ctest", "None")])
        self.assertIn('key.kind == "ctest"', (REPO / "tests/test_transparency_validation.cpp").read_text())

    def test_e_the_ctest_name_rule(self):
        thresholds = f16_check.THRESHOLDS
        f16_check.validate_key(KEY, dict(SPEC), "30", thresholds)
        for bad in ("f16_par2.ballistic", "^f16_par2_ballistic$", "", None, ["f16_par2_ballistic"]):
            with self.subTest(ctest=bad), self.assertRaises(f16_check.RegistryError):
                f16_check.validate_key(KEY, dict(SPEC, ctest=bad), "30", thresholds)
        without = {k: v for k, v in SPEC.items() if k != "ctest"}
        with self.assertRaises(f16_check.RegistryError):
            f16_check.validate_key(KEY, without, "30", thresholds)
        # control: the rule applies to ctest keys only
        f16_check.validate_key("other", dict(without, kind="script", script="tools/f16_absence.sh", rig="structural"), "30", thresholds)

    def test_f_plan_mode_lists_the_key_active_without_a_capture(self):
        out = self.fresh()
        self.assertEqual(self.main("--out", str(out), "--binary", "/b/phosphor", "--only", KEY), 0, self.stderr)
        self.assertIn("# par2-ballistic: active (ticket 30, gate PAR-2)", self.stdout.splitlines())
        plan = json.loads((out / "plan.json").read_text())
        self.assertEqual(plan["plan"][KEY]["state"], "active")
        self.assertNotIn("capture", plan["plan"][KEY])
        self.assertEqual(plan["gates"]["PAR-2"], {"keys": [KEY], "active": True})


class Registration(unittest.TestCase):
    def test_the_two_ctests_and_the_runner_variable(self):
        text = (REPO / "tests/f16/30b.cmake").read_text()
        self.assertEqual(text.count("add_test(NAME f16_par2_ballistic\n"), 1)
        self.assertEqual(text.count("add_test(NAME f16_par2_ballistic_control\n"), 1)
        self.assertEqual(text.count('ENVIRONMENT "PHOSPHOR_F16_CONTROL=gravity-flipped"'), 1)
        self.assertEqual(text.count(r'PASS_REGULAR_EXPRESSION "test cases: *1 \\| *1 passed \\| *0 failed"'), 1)
        self.assertEqual(text.count(r'PASS_REGULAR_EXPRESSION "CHECK\\( err <= bound \\) is NOT correct!.*test cases: *1 \\| *0 passed '
                                    r'\\| *1 failed"'), 1)
        self.assertEqual(f16_check.CTEST_CONTROL_ENV, CONTROL_ENV)
        every = "".join(p.read_text() for p in sorted((REPO / "tests/f16").glob("*.cmake")))
        self.assertEqual(registered(every).count(f16_check.load_registry().keys[KEY]["ctest"]), 1)
        # control of the scan: the same text with the gate registration duplicated counts two
        self.assertEqual(registered(every + "\nadd_test(NAME f16_par2_ballistic\n").count(CTEST), 2)


class Outcome(Env):
    def outcome(self, cases, code, text=None):
        path = self.fresh("junit")
        path.write_text(text if text is not None else junit_text(cases))
        return f16_check.ctest_outcome(path, CTEST, code)

    def test_a_passed_and_failed(self):
        self.assertEqual(self.outcome([PASS], 0), 0)
        self.assertEqual(self.outcome([FAIL], 8), 1)

    def test_b_every_other_form_is_invalid(self):
        self.assertIsNone(f16_check.ctest_outcome(self.tmp / "missing.xml", CTEST, 0))
        cases = {"no test matched": ([], 0), "two tests": ([PASS, ("f16_par2_ballistic_control", "run", "")], 0),
                 "another name": ([("f16_par2_ballistic_other", "run", "")], 0), "skipped": ([SKIPPED], 0),
                 "unable to start": ([NOT_STARTED], 8), "passed with a failing exit": ([PASS], 8), "failed with exit 0": ([FAIL], 0),
                 "timeout": ([TIMED_OUT], 8), "crash": ([CRASHED], 8), "fail without a message": ([NO_MESSAGE], 8),
                 "passed with a failure child": ([(CTEST, "run", '<failure message="Failed"/>')], 0)}
        for label, (junit, code) in cases.items():
            with self.subTest(label):
                self.assertIsNone(self.outcome(junit, code))
        self.assertIsNone(self.outcome([], 0, text="<testsuite"))


class Backend(Env):
    """run_ctest through the runner's --run with a fake run_backend that writes the junit file the command names."""

    def setUp(self):
        super().setUp()
        (self.tmp / "build").mkdir()
        self.binary = self.tmp / "build" / "phosphor"
        self.binary.write_text("")
        self.commands = []

    def fake(self, gate, control):
        def backend(command, log, timeout):
            self.commands.append(list(command))
            cases, code = gate if command[1] == "-u" else control
            if cases is not None:
                pathlib.Path(command[command.index("--output-junit") + 1]).write_text(junit_text(cases))
            pathlib.Path(log).write_text("ctest output\n")
            return code
        return backend

    def run_key(self, gate, control):
        self.out = self.fresh()
        return self.main("--binary", str(self.binary), "--run", "--expect", "green", "--only", KEY, "--out", str(self.out),
                         backend=self.fake(gate, control))

    def test_a_gate_met_and_control_failed_make_the_key_green_with_its_control_recorded(self):
        self.assertEqual(self.run_key(([PASS], 0), ([FAIL], 8)), 0, self.stderr)
        folder = self.out / KEY
        tail = ["ctest", "--test-dir", str(self.tmp / "build"), "-R", "^f16_par2_ballistic$", "--output-on-failure", "--output-junit"]
        self.assertEqual(self.commands, [["env", "-u", "PHOSPHOR_F16_CONTROL", *tail, str(folder / "ctest.xml")],
                                         ["env", "PHOSPHOR_F16_CONTROL=gravity-flipped", *tail,
                                          str(folder / "control-gravity-flipped" / "ctest.xml")]])
        self.assertEqual(json.loads((folder / "script-result.json").read_text()), {"exit": 0, "controls": {"gravity-flipped": 1}})
        entry = next(e for e in json.loads((self.out / "results.json").read_text())["entries"] if e["key"] == KEY)
        self.assertEqual((entry["gate"], entry["state"], entry["result"]["pass"]), ("PAR-2", "active", True))
        self.assertEqual(entry["controls"], {"gravity-flipped": {"fails_gate": True, "exit": 1}})

    def test_b_a_control_that_passes_exits_3(self):
        self.assertEqual(self.run_key(([PASS], 0), ([PASS], 0)), 3)

    def test_c_a_failing_gate_is_red(self):
        self.assertEqual(self.run_key(([FAIL], 8), ([FAIL], 8)), 1)
        self.assertEqual(json.loads((self.out / KEY / "script-result.json").read_text()), {"exit": 1, "controls": {"gravity-flipped": 1}})

    def test_d_no_test_matched_is_invalid_and_stops_before_the_control(self):
        self.assertEqual(self.run_key(([], 0), ([FAIL], 8)), 6)
        self.assertEqual(len(self.commands), 1)
        self.assertIn(KEY, self.stderr)

    def test_e_a_control_run_without_junit_is_invalid(self):
        self.assertEqual(self.run_key(([PASS], 0), (None, 8)), 6)
        self.assertEqual(len(self.commands), 2)


class RealCtest(Env):
    """The ctest backend against the real ctest on a temporary CMake project without a compiler: the junit form of the installed CTest
    (a failure by a missing PASS_REGULAR_EXPRESSION, as f16_par2_ballistic fails under the control; a timeout), `env -u` removing a
    variable the parent environment holds, and the anchored selection (a second test shares the name's prefix)."""

    def setUp(self):
        super().setUp()
        cmake, ctest = shutil.which("cmake"), shutil.which("ctest")
        self.assertIsNotNone(cmake, "cmake is not on PATH")
        self.assertIsNotNone(ctest, "ctest is not on PATH")
        self.probe = self.tmp / "probe.py"
        project, build = self.tmp / "project", self.tmp / "build"
        project.mkdir()
        command = f'COMMAND "{sys.executable}" -I "{self.probe}"'
        (project / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.21)\nproject(f16_30b_probe NONE)\nenable_testing()\n"
            f"add_test(NAME f16_par2_ballistic {command})\n"
            'set_tests_properties(f16_par2_ballistic PROPERTIES PASS_REGULAR_EXPRESSION "probe passed" TIMEOUT 5)\n'
            f"add_test(NAME f16_par2_ballistic_other {command})\n")
        done = subprocess.run([cmake, "-S", str(project), "-B", str(build)], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr[-2000:])
        self.binary = build / "phosphor"
        self.binary.write_text("")

    def run_key(self, probe, keys=KEYS_DIR):
        self.probe.write_text(probe)
        self.out = self.fresh()
        with mock.patch.dict(os.environ, {CONTROL_ENV: CONTROL}):  # the parent holds the control: the gate run must remove it
            return self.main("--binary", str(self.binary), "--keys-dir", str(keys), "--run", "--expect", "green", "--only", KEY,
                             "--out", str(self.out))

    def test_a_the_gate_passes_and_the_control_fails_on_the_real_ctest(self):
        code = self.run_key(OBEYS)
        folder = self.out / KEY
        # the stated failure of the installed CTest (R5): a different message is a stop-and-report, never a looser rule
        failure = ET.parse(folder / "control-gravity-flipped" / "ctest.xml").getroot().find("testcase/failure")
        self.assertEqual(None if failure is None else failure.get("message"), "Failed")
        self.assertEqual(code, 0, self.stdout + self.stderr)
        self.assertEqual(json.loads((folder / "script-result.json").read_text()), {"exit": 0, "controls": {"gravity-flipped": 1}})
        self.assertEqual(f16_check.ctest_outcome(folder / "ctest.xml", CTEST, 0), 0)
        self.assertEqual(f16_check.ctest_outcome(folder / "control-gravity-flipped" / "ctest.xml", CTEST, 8), 1)  # any non-zero exit

    def test_b_a_test_that_ignores_the_control_exits_3(self):
        self.assertEqual(self.run_key(IGNORES), 3, self.stdout + self.stderr)

    def test_c_a_name_ctest_does_not_list_is_an_invalid_run(self):
        text = (KEYS_DIR / "30.py").read_text()
        self.assertEqual(text.count('"ctest": "f16_par2_ballistic"'), 1)
        keys = self.keys_folder(text_30=text.replace('"ctest": "f16_par2_ballistic"', '"ctest": "f16_par2_missing"'))
        self.assertEqual(self.run_key(OBEYS, keys), 6, self.stdout + self.stderr)

    def test_d_a_control_that_times_out_is_an_invalid_run_not_a_failed_gate(self):
        self.assertEqual(self.run_key(HANGS), 6, self.stdout + self.stderr)
        self.assertIn("control gravity-flipped ctest run is invalid", self.stderr)
        self.assertIsNone(f16_check.ctest_outcome(self.out / KEY / "control-gravity-flipped" / "ctest.xml", CTEST, 8))
        self.assertFalse((self.out / KEY / "script-result.json").exists())


if __name__ == "__main__":
    unittest.main()
