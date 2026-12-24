#!/usr/bin/env python3
"""The shell tools that start the renderer, with a script that prints a log in its place (no GPU), and the list of the log lines that a
correct run may print (testdata/metal_log_allowlist.txt)."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from f16_collect import load_allowlist  # noqa: E402
import rt_archive_reload_check  # noqa: E402
from rt_archive_reload_check import shader_modules  # noqa: E402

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

    def test_a_failed_check_is_no_allowed_line(self):
        for line in SAMPLES.splitlines():
            if "PASS" in line and not line.startswith(("GRAPH-TRANSIENTS", "ASYNC-COMPUTE")):  # the exit status tells these two
                self.assertFalse([p.pattern for p in load_allowlist() if p.search(line.replace("PASS", "FAIL"))], line)

    def test_grep_reads_the_patterns_as_python_does(self):
        damaged = [line[1:] for line in SAMPLES.splitlines()] + [line + " x" for line in SAMPLES.splitlines()]
        text = SAMPLES + "\n".join(damaged) + "\n" + UNKNOWN
        kept = subprocess.run(["grep", "-Ev", "-f", str(LIST)], input=text, capture_output=True, text=True).stdout
        self.assertEqual(kept.splitlines(), [line for line in text.splitlines() if not any(p.search(line) for p in load_allowlist())])


class RtArchiveReloadTest(unittest.TestCase):
    def test_the_check_of_the_tool_itself(self):
        rt_archive_reload_check.self_test()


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

    ROWS = ['{"material_passes", {"-std=metal4.0", "-I", "/with space/src", }},', '{"transparency_draw", {"-std=metal4.0", "-fmetal-math-mode=safe", }},',
            '{"ao", {"-std=metal4.0", }},']

    def archive_check(self, rows=ROWS):
        """archive_check with programs in place of the Metal toolchain; each writes its arguments."""
        for program in ("metal", "metallib", "metal-tt"):
            self.program(f"toolchain/usr/bin/{program}", f"""printf '%s\\n' "{program}|$*" >> '{self.root}/calls'
while [ $# -gt 0 ]; do if [ "$1" = -o ]; then touch "$2"; fi; shift; done""")
        self.program("toolchain/usr/bin/metal-arch", "echo applegpu_g17s")
        self.program("bin/sw_vers", "echo 27.0")
        script = {"libraries": [{"path": ""}], "function_descriptors": {"library_function_descriptors": [{"name": "forward_fs", "label": "f"}]},
                  "pipeline_descriptors": {"compute_pipeline_descriptors": [], "render_pipeline_descriptors": [
                      {"vertex_function_descriptor": "fnd:v", "fragment_function_descriptor": "fnd:f"}]}}
        for name, text in {"build/CMakeCache.txt": f"PHOSPHOR_METAL_TOOLCHAIN_DIR:PATH={self.root}/toolchain\n", "build/shaders/phosphor.metallib": "",
                           "build/shaders/pipelines.mtl4-json": json.dumps(script), "build/shaders/phosphor-archive.metallib": "",
                           "build/generated/shader_modules.inc": "\n".join(rows) + "\n", "build/reference/bench1.png": "",
                           "shaders/material_shading.h": "float3(0.30, 0.36, 0.45)", "shaders/forward.metal": "", "shaders/materials/x.h": ""}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)

    def test_archive_check_log(self):
        self.archive_check()
        self.judges("archive_check.sh", accepts="full: PASS", refuses="full: FAIL .*\n    - 1 unexpected log lines")
        self.setUp()
        self.archive_check()
        refused = "[WARN] [t] /r/src/platform/metal/pipeline_cache.cpp:334: Pipeline archive rejected\n"
        counts = SAMPLES.replace("hits 18, misses 0, unavailable 0", "hits 0, misses 0, unavailable 18")
        self.assertRegex(self.output("archive_check.sh", log=counts + refused), "(?s)full: FAIL .* 1 unexpected log lines.*e-missing: PASS")

    def test_archive_check_builds_the_stale_library_as_the_product(self):
        def plan(rows):
            self.setUp()
            self.archive_check(rows)
            self.output("archive_check.sh", log=SAMPLES)
            stale = f"{(self.root / 'build/archive-check/stale').relative_to(self.root)}"
            calls = [line.split("|", 1) for line in (self.root / "calls").read_text().splitlines()]
            return stale, [words for name, words in calls if name in ("metal", "metallib")]

        for rows in (self.ROWS, self.ROWS[::-1], [*self.ROWS, '{"added", {"-DNEW=1", }},']):
            stale, calls = plan(rows)
            modules = shader_modules("\n".join(rows))
            self.assertEqual(calls, [f"{' '.join(flags)} -c {stale}/{name}.metal -o {stale}/{name}.air" for name, flags in modules.items()]
                             + [" ".join(f"{stale}/{name}.air" for name in modules) + f" -o {stale}/stale.metallib"])

    def test_variant_check_forces_every_variant_of_the_build(self):
        self.program("build/phosphor", """while [ $# -gt 0 ]; do if [ "$1" = --force-variant ]; then forced=$2; fi; shift; done
echo "Forward variant ${forced:-0} requested: light types 0x1, emissive 0, debug mode 0"
if [ -n "$forced" ]; then echo "$forced" >> '""" + str(self.root / "forced") + "'; fi")
        table = self.root / "build/generated/pipeline/forward_variants.generated.h"
        table.parent.mkdir(parents=True)
        for count in (2, 5):
            (self.root / "forced").write_text("")
            table.write_text(f"inline constexpr u32 kAxisCount = 3;\ninline constexpr u32 kVariantCount = {count};\n")
            self.assertIn(f"{8 * count} compatible", self.output("variant_check.sh", "build", log=""))
            self.assertEqual((self.root / "forced").read_text().split(), [str(v) for v in range(count)] * 8)
        table.write_text("")
        self.assertNotIn("all pass", self.output("variant_check.sh", "build", log=""))

    def test_f6_check(self):
        self.program("bin/mise", "shift 2; exec \"$@\"")
        self.judges("f6_check.sh", "build", "build", "--quick", accepts="ok: switch \\+ resize", refuses="FAIL: switch \\+ resize: exit 0, 1 messages")
        self.setUp()
        self.program("bin/mise", "shift 2; exec \"$@\"")
        self.judges("f6_check.sh", "build", "build", "--quick", accepts="ok: forced overflow bench 7", refuses="FAIL: forced overflow bench 7: .*1 messages",
                    log=SAMPLES.replace("\nEXIT 0\n", "\n"), extra="MESHLETS frame 3 | FAIL | overflow\nEXIT 1\n")


if __name__ == "__main__":
    unittest.main()
