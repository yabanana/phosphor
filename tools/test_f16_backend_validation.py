#!/usr/bin/env python3
"""Tests of tools/f16_backend_validation.py (closure round, decision D1): no GPU, the renderer is replaced by a fake runner or a Python
child.  Run directly or through tools/test_f16_battery.py (which imports these cases, so ctest runs them)."""
from __future__ import annotations

import contextlib
import io
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_backend_validation as bv  # noqa: E402
import f16_check  # noqa: E402
import f16_depth_copy_check  # noqa: E402
import f16_pyramid_check  # noqa: E402

CLEAN_LOG = "BENCH 2\nPIPELINES ready\nEXIT 0\n"
OVERFLOW_LOG = ("MESHLETS frame 0 | history valid (generation 1, last reset: scene) | candidates 4 | ambiguous A 0 B 0 | occluded B 0 | FAIL"
                " | overflow\nMESHLETS checks 4 | failures 4 | FAIL\nEXIT 1\n")
SHADER_MESSAGE = 'Invalid Metal usage executing fragment function: "forwardFragment" at offset 64, length: 32\n'


def quiet(function, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = function(*args, **kwargs)
    return code, out.getvalue()


class Commands(unittest.TestCase):
    def test_pyramid_commands_are_the_backends_with_the_d1_flags(self):
        for rig in f16_pyramid_check.RIGS:
            ours = bv.commands("pyramid", "BIN", "/o", rig)
            theirs = f16_pyramid_check.rig_commands("BIN", pathlib.Path("/o") / rig, rig)
            self.assertEqual(len(ours), len(theirs), rig)
            for (label, argv), (arm, capture, command) in zip(ours, theirs):
                self.assertEqual(label, f"{arm}/{capture}")
                self.assertEqual(argv[:len(command)], command, rig)   # the backend's argv, unchanged, then the missing flags
                self.assertIn("--no-pipeline-archive", argv)
                self.assertEqual(argv.count("--pipeline-sync"), 1)

    def test_depth_copy_command_is_the_backends_with_the_archive_flag(self):
        for rig in f16_depth_copy_check.RIGS:
            ((label, argv),) = bv.commands("depth-copy", "BIN", "/o", rig, sponza="S.gltf")
            command = f16_depth_copy_check.build_command("BIN", pathlib.Path("/o") / rig, rig, None, "S.gltf")
            self.assertEqual((label, argv), ("fixture/depth-copy", [*command, "--no-pipeline-archive"]), rig)

    def test_expected_exit(self):
        self.assertEqual(bv.expected_exit(["BIN", *f16_check.OVERFLOW_ARGS]), 1)
        self.assertEqual(bv.expected_exit(["BIN", "--rt", "on"]), 0)


class Main(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = pathlib.Path(self.tmp.name) / "out"
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def runner(self, logs):
        """A fake renderer: `logs(argv)` gives (return code, log text)."""
        def run(argv, log, timeout):
            self.calls.append(argv)
            code, text = logs(argv)
            pathlib.Path(log).write_text(text)
            return code
        return run

    def test_clean_rig_passes(self):
        code, text = quiet(bv.main, ["--backend", "depth-copy", "--binary", "BIN", "--out", str(self.out), "--rig", "rt",
                                     "--sponza", "S.gltf"], runner=self.runner(lambda argv: (0, CLEAN_LOG)))
        self.assertEqual(code, 0, text)
        self.assertIn("rt fixture/depth-copy: exit 0, messages 0", text)
        self.assertIn("backend validation: depth-copy: 1 processes, 0 messages, 0 runs with an unexpected exit", text)
        self.assertTrue((self.out / "rt" / "logs" / "001-fixture-depth-copy" / "validate-log.txt").is_file())

    def test_a_shader_validation_message_fails_and_is_counted(self):
        code, text = quiet(bv.main, ["--backend", "depth-copy", "--binary", "BIN", "--out", str(self.out), "--rig", "rt",
                                     "--sponza", "S.gltf"], runner=self.runner(lambda argv: (0, SHADER_MESSAGE + CLEAN_LOG)))
        self.assertEqual(code, 1, text)
        self.assertIn("1 processes, 1 messages", text)
        self.assertTrue((self.out / "rt" / "logs" / "001-fixture-depth-copy" / "metal.json").is_file())

    def test_forced_overflow_lines_are_not_messages_but_a_wrong_exit_is_a_failure(self):
        args = ["--backend", "depth-copy", "--binary", "BIN", "--out", str(self.out), "--rig", "overflow", "--sponza", "S.gltf"]
        code, text = quiet(bv.main, args, runner=self.runner(lambda argv: (1, OVERFLOW_LOG)))
        self.assertEqual(code, 0, text)
        self.out = pathlib.Path(self.tmp.name) / "again"
        args[5] = str(self.out)
        code, text = quiet(bv.main, args, runner=self.runner(lambda argv: (0, CLEAN_LOG)))   # overflow not forced: exit 0 is wrong
        self.assertEqual(code, 1, text)
        self.assertIn("exit 0 (expected 1)", text)

    def test_a_missing_exit_line_or_a_signal_fails(self):
        for result in ((0, "BENCH 2\n"), (-11, CLEAN_LOG), (None, "")):
            out = pathlib.Path(self.tmp.name) / f"o{len(self.calls)}"
            code, text = quiet(bv.main, ["--backend", "depth-copy", "--binary", "BIN", "--out", str(out), "--rig", "async",
                                         "--sponza", "S.gltf"], runner=self.runner(lambda argv, r=result: r))
            self.assertEqual(code, 1, (result, text))

    def test_every_pyramid_process_of_a_rig_runs_once_with_the_flags(self):
        code, text = quiet(bv.main, ["--backend", "pyramid", "--binary", "BIN", "--out", str(self.out), "--rig", "rt"],
                           runner=self.runner(lambda argv: (0, CLEAN_LOG)))
        self.assertEqual(code, 0, text)
        self.assertEqual(len(self.calls), len(f16_pyramid_check.rig_commands("BIN", self.out / "rt", "rt")))
        self.assertTrue(all("--no-pipeline-archive" in argv and "--pipeline-sync" in argv for argv in self.calls))

    def test_usage_errors(self):
        self.assertEqual(quiet(bv.main, ["--backend", "pyramid", "--binary", "B", "--out", str(self.out), "--rig", "nope"])[0], 2)
        self.assertEqual(quiet(bv.main, ["--backend", "nope", "--binary", "B", "--out", str(self.out)])[0], 2)

    def test_dry_run_starts_nothing(self):
        code, text = quiet(bv.main, ["--backend", "pyramid", "--binary", "BIN", "--out", str(self.out), "--rig", "f14", "--dry-run"],
                           runner=self.runner(lambda argv: self.fail("ran")))
        self.assertEqual(code, 0)
        self.assertEqual(len(text.splitlines()), len(f16_pyramid_check.rig_commands("BIN", self.out / "f14", "f14")))
        self.assertFalse(self.out.exists())


class SharedAllowlist(unittest.TestCase):
    """The D1 twins run tools/f16_collect.py --only metal over renderer self-checks: their PASS lines are not Metal messages.  The SV batch of
    2026-12-06 (22.46c.BAT-sv-41-e) collected 128 `DECALS rows frame N | PASS ...` lines of --debug-decals 1 (src/renderer/decal_mask.cpp:273)."""

    def test_decal_rows_pass_lines_are_allowed_and_fail_lines_stay(self):
        import f16_collect
        patterns = f16_collect.load_allowlist()
        allowed = lambda line: any(p.search(line) for p in patterns)  # noqa: E731
        self.assertTrue(allowed("DECALS rows frame 3 | PASS attached 1 mismatched 0 rejected 0 counter 0"))
        self.assertTrue(allowed("DECALS rows frame 127 | PASS attached 4 mismatched 0 rejected 2 counter 2"))
        self.assertFalse(allowed("DECALS rows frame 3 | FAIL attached 1 mismatched 1 rejected 0 counter 0"))
        self.assertFalse(allowed("DECALS rows frame 3 | PASS attached 1 mismatched 1 rejected 0 counter 0"))
        self.assertFalse(allowed(SHADER_MESSAGE.strip()))


class RealRunner(unittest.TestCase):
    def test_the_child_gets_the_validation_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = pathlib.Path(tmp) / "engine.log"
            script = "import os; print(' '.join(f'{k}={os.environ.get(k)}' for k in sorted(%r)))" % sorted(f16_check.VALIDATE_ENV)
            self.assertEqual(bv.run_process([sys.executable, "-I", "-c", script], log, 60), 0)
            self.assertEqual(log.read_text().split(), [f"{k}={v}" for k, v in sorted(f16_check.VALIDATE_ENV.items())])
            self.assertEqual(f16_check.VALIDATE_ENV.get("MTL_SHADER_VALIDATION"), "1")


if __name__ == "__main__":
    unittest.main()
