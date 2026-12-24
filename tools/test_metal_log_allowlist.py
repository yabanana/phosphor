#!/usr/bin/env python3
"""The list of log lines that a correct run may print (testdata/metal_log_allowlist.txt), and the shell tools that read it.  No GPU: the
renderer is a script that prints a log."""
import pathlib
import subprocess
import sys
import tempfile
import unittest

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from f16_collect import load_allowlist  # noqa: E402

LIST = TOOLS / "testdata" / "metal_log_allowlist.txt"
SAMPLES = (TOOLS / "testdata" / "metal_log_samples.txt").read_text()  # one line per pattern
UNKNOWN = "[WARN] [t] /r/src/app/engine.cpp:1: a warning that no list names\n"


class AllowlistTest(unittest.TestCase):
    def test_every_pattern_has_a_line_that_no_other_accepts(self):
        self.assertNotIn("", LIST.read_text().splitlines())  # for grep -f a blank line accepts everything
        alone = set()
        for line in SAMPLES.splitlines():
            accepting = [pattern.pattern for pattern in load_allowlist() if pattern.search(line)]
            self.assertTrue(accepting, line)
            if len(accepting) == 1:
                alone.add(accepting[0])
        self.assertEqual(alone, {pattern.pattern for pattern in load_allowlist()})

    def test_grep_reads_the_patterns_as_python_does(self):
        damaged = [line[1:] for line in SAMPLES.splitlines()] + [line + " x" for line in SAMPLES.splitlines()]
        text = SAMPLES + "\n".join(damaged) + "\n" + UNKNOWN
        kept = subprocess.run(["grep", "-Ev", "-f", str(LIST)], input=text, capture_output=True, text=True).stdout
        self.assertEqual(kept.splitlines(), [line for line in text.splitlines() if not any(p.search(line) for p in load_allowlist())])


class ShellToolsTest(unittest.TestCase):
    """Each tool runs on a copy of itself, with programs of the machine replaced where it needs them."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.log = self.root / "renderer.log"
        (self.root / "tools" / "testdata").mkdir(parents=True)
        (self.root / "tools" / "testdata" / LIST.name).write_text(LIST.read_text())
        self.program("build/phosphor", f"cat '{self.log}'\nfor code in $(sed -n 's/^EXIT //p' '{self.log}'); do exit $code; done")
        self.program("build/image_diff", "echo '0 of 9 pixels differ'")

    def program(self, name, body):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)

    def output(self, tool, *arguments, log):
        self.log.write_text(log)
        for name in (tool, "run_checked.py", "scenario_table.py"):
            (self.root / "tools" / name).write_text((TOOLS / name).read_text())
        (self.root / "tools" / tool).chmod(0o755)
        done = subprocess.run([str(self.root / "tools" / tool), *arguments], cwd=self.root, capture_output=True, text=True, timeout=60,
                              env={"PATH": f"{self.root / 'bin'}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(self.root), "GRAPH_SCENARIOS_CAFFEINATED": "1"})
        return done.stdout + done.stderr

    def judges(self, tool, *arguments, accepts, refuses, extra="", log=SAMPLES):
        """accepts and refuses: the verdict on the log, and on the log with one more line."""
        self.assertRegex(self.output(tool, *arguments, log=log + extra), accepts)
        self.assertRegex(self.output(tool, *arguments, log=log + extra + UNKNOWN), refuses)
        (self.root / "tools" / "testdata" / LIST.name).unlink()
        self.assertNotRegex(self.output(tool, *arguments, log=log + extra), accepts)

    def test_visual_check(self):
        self.judges("visual_check.sh", "build", "reference", accepts="bench 1: 0 of 9", refuses="bench 1: FAIL exit=0, 1 validation/log messages")

    def test_graph_scenarios(self):
        self.program("bin/pgrep", "exit 1")
        self.judges("graph_scenarios.sh", "--scenarios", "0", "--modes", "off", "--rounds", "1", "build", "build",
                    accepts=r"validation s0 v1 off: 0 unexpected line\(s\) \(exit 0\)", refuses=r"validation s0 v1 off: 1 unexpected")

    def test_hot_reload_self_test(self):
        self.program("build/shaders/hot-reload-probe.metallib", "")
        self.judges("hot_reload_check.sh", "build", accepts="self-test: PASS", refuses="self-test: FAIL .*1 unexpected lines",
                    extra="HOT-RELOAD magenta | PASS\n[INFO] Entering main loop\n[INFO] build failed, pipelines unchanged\n[INFO] Shaders reloaded: generation 2\n")

    def test_f6_check(self):
        self.program("bin/mise", "shift 2; exec \"$@\"")
        self.judges("f6_check.sh", "build", "build", "--quick", accepts="ok: switch \\+ resize", refuses="FAIL: switch \\+ resize: exit 0, 1 messages")
        self.setUp()
        self.program("bin/mise", "shift 2; exec \"$@\"")
        self.judges("f6_check.sh", "build", "build", "--quick", accepts="ok: forced overflow bench 7", refuses="FAIL: forced overflow bench 7: .*1 messages",
                    log=SAMPLES.replace("\nEXIT 0\n", "\n"), extra="MESHLETS frame 3 | FAIL | overflow\nEXIT 1\n")


if __name__ == "__main__":
    unittest.main()
