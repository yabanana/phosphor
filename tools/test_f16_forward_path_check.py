#!/usr/bin/env python3
"""Tests of tools/f16_forward_path_check.py (F16 closure round, ticket 28.j3 / R11 legacy forward-path half).  No GPU: a fake renderer writes the
report it is told to and prints the EXIT marker.

  python3 -I tools/test_f16_forward_path_check.py [Class ...]
"""
import contextlib
import io
import json
import pathlib
import shutil
import stat
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_forward_path_check as tool  # noqa: E402

FAKE = """#!/bin/sh
# copies the canned report to --report, records the argv and the validation variables, prints the log the case asks for
here="$(dirname "$0")"
printf '%s\\n' "$@" > "$here/argv.txt"
env | grep '^MTL_' | sort > "$here/env.txt"
report=""
previous=""
for argument in "$@"; do
    if [ "$previous" = "--report" ]; then report="$argument"; fi
    previous="$argument"
done
if [ -f "$here/report.json" ] && [ -n "$report" ]; then cp "$here/report.json" "$report"; fi
cat "$here/log.txt"
code="$(cat "$here/exit.txt")"
echo "EXIT $code"
exit "$code"
"""

FORWARD = {"transparency": {"present": True, "requested": True, "effective": False, "reason": "forward path"}}
VISIBILITY = {"transparency": {"present": True, "requested": True, "effective": True, "reason": ""}}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-forward-path-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE)
        self.renderer.chmod(self.renderer.stat().st_mode | stat.S_IXUSR)
        self.out = self.tmp / "out"

    def run_case(self, report=FORWARD, log="frame 7 done\n", exit_code=0, control=None):
        (self.tmp / "log.txt").write_text(log)
        (self.tmp / "exit.txt").write_text(str(exit_code))
        if report is None:
            (self.tmp / "report.json").unlink(missing_ok=True)
        else:
            (self.tmp / "report.json").write_text(report if isinstance(report, str) else json.dumps(report))
        out, err = io.StringIO(), io.StringIO()
        arguments = [str(self.renderer), str(self.out)] + (["--control", control] if control else [])
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tool.main(arguments)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.out / "summary.json").read_text())


class Command(unittest.TestCase):
    def test_the_forward_command_and_the_visibility_control(self):
        forward = tool.command("BIN", "OUT")
        self.assertEqual(forward[forward.index("--render-path") + 1], "forward")
        self.assertNotIn("--geometry-path", forward)  # the mesh path exists on the visibility path only
        self.assertEqual(forward[forward.index("--material-scenario") + 1], "ras-liquid-flat-bed")
        self.assertEqual(forward[forward.index("--transparency") + 1], "on")  # the option is on: the reason is the path's, not "off"
        self.assertNotIn("--capture-linear", forward)  # the launcher refuses a linear capture without --render-path visibility
        self.assertEqual(forward[-2:], ["--report", "OUT/report.json"])
        visibility = tool.command("BIN", "OUT", "visibility")
        self.assertEqual(visibility[visibility.index("--render-path") + 1], "visibility")
        self.assertEqual(visibility[visibility.index("--geometry-path") + 1], "mesh")
        # the two commands differ only in the path tokens
        self.assertEqual([t for t in forward if t != "forward"], [t for t in visibility if t not in ("visibility", "--geometry-path", "mesh")])


class Judging(unittest.TestCase):
    def test_the_forward_report_passes(self):
        self.assertEqual(tool.judge(FORWARD), [])

    def test_each_field_is_judged(self):
        for field, value in (("requested", False), ("effective", True), ("reason", "off"), ("reason", ""), ("reason", "forward")):
            with self.subTest(field=field, value=value):
                report = {"transparency": dict(FORWARD["transparency"], **{field: value})}
                problems = tool.judge(report)
                self.assertEqual(len(problems), 1)
                self.assertIn(f"transparency.{field}", problems[0])

    def test_a_number_is_never_a_boolean(self):
        self.assertEqual(len(tool.judge({"transparency": {"requested": 1, "effective": 0, "reason": "forward path"}})), 2)

    def test_the_visibility_report_fails(self):
        self.assertEqual(len(tool.judge(VISIBILITY)), 2)  # effective true, reason ""

    def test_a_report_without_the_object_fails(self):
        for report in ({}, {"transparency": None}, [], {"transparency": {}}):
            with self.subTest(report=report):
                self.assertTrue(tool.judge(report))


class Runs(Base):
    def test_a_forward_run_meets_the_gate(self):
        self.assertEqual(self.run_case(), 0, self.stdout)
        self.assertEqual(self.summary()["exit"], 0)
        argv = (self.tmp / "argv.txt").read_text().splitlines()
        self.assertEqual(argv[argv.index("--render-path") + 1], "forward")
        env = dict(line.split("=", 1) for line in (self.tmp / "env.txt").read_text().splitlines())
        self.assertEqual((env["MTL_DEBUG_LAYER"], env["MTL_SHADER_VALIDATION"]), ("1", "1"))
        self.assertIn("--no-pipeline-archive", argv)  # Metal rejects archive lookups under shader validation

    def test_the_control_on_the_visibility_path_fails_the_gate(self):
        self.assertEqual(self.run_case(report=VISIBILITY, control="visibility"), 1, self.stdout)
        self.assertIn("transparency.effective is True", self.summary()["reason"])
        argv = (self.tmp / "argv.txt").read_text().splitlines()
        self.assertEqual(argv[argv.index("--render-path") + 1], "visibility")

    def test_a_forward_run_whose_report_says_effective_fails(self):
        self.assertEqual(self.run_case(report=VISIBILITY), 1)

    def test_a_validation_message_is_an_invalid_run(self):
        for bad in ("[ERROR] something\n", "Metal Validation Error: x\n", "failed assertion `x'\n", "Shader Validation Error\n"):
            with self.subTest(log=bad):
                self.assertEqual(self.run_case(log=bad), 3)
                self.assertIn("error/validation failure in log", self.summary()["reason"])

    def test_a_failing_renderer_is_an_invalid_run(self):
        self.assertEqual(self.run_case(exit_code=7), 3)
        self.assertIn("process exit 7, expected 0", self.summary()["reason"])

    def test_a_missing_or_broken_report_is_an_invalid_run(self):
        self.assertEqual(self.run_case(report=None), 3)
        self.assertIn("report.json is missing", self.summary()["reason"])
        self.assertEqual(self.run_case(report="{not json"), 3)


class Usage(Base):
    def test_bad_arguments_exit_two(self):
        for arguments in ([], [str(self.renderer)], [str(self.renderer), str(self.out), "--control", "bogus"], [str(self.renderer), str(self.out), "--control"],
                          [str(self.tmp / "missing"), str(self.out)]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(tool.main(arguments), 2)


if __name__ == "__main__":
    unittest.main()
