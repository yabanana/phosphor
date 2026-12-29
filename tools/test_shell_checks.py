#!/usr/bin/env python3
"""The shell tools that start the renderer, with a script that prints a log in its place (no GPU), and the list of the log lines that a
correct run may print (testdata/metal_log_allowlist.txt)."""
import itertools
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


# Prints the prepared log of a run in place of the renderer and writes its report.
RENDERER = f"""#!{sys.executable}
import json, pathlib, sys
build = pathlib.Path(__file__).resolve().parent
argument = lambda name: sys.argv[sys.argv.index(name) + 1]
name = "altered" if argument("--debug-hot-reload").endswith("poison.metallib") else "normal"
with (build / "started").open("a") as started:
    print(name, argument("--frames"), file=started)
run = json.loads((build / name).read_text())
pathlib.Path(argument("--report")).write_text(json.dumps(run["report"]))
print(run["log"])
sys.exit(run["exit"])
"""

RAY_CHECKS = {
    "P": "checked 512 | failures 0 opaque-alpha 0 invalid-mesh 0 | PASS",
    "F": "checked 512 | failures 0 opaque-alpha 21 invalid-mesh 0 | FAIL",  # the altered alpha function
    "X": "checked 512 | failures 5 opaque-alpha 21 invalid-mesh 0 | FAIL: ray 3: another mesh",  # a wrong hit beside it
    "I": "checked 512 | failures 0 opaque-alpha 21 invalid-mesh 2 | FAIL",  # an instance without a valid mesh beside it
    "V": "checked 512 | failures 0 opaque-alpha 0 invalid-mesh 0 | FAIL",  # another comparison of the frame
    "M": "FAIL: missing same-frame readback",
}
CAPTURES = {
    "new": "probe pixels 230400 | other pixels 0 in 0 colours | PASS",
    "old": "probe pixels 0 | other pixels 230400 in 4+ colours | FAIL",
    "mixed": "probe pixels 100000 | other pixels 130400 in 4+ colours | FAIL",
    "empty": "probe pixels 0 | other pixels 230400 in 1 colours | FAIL",
}


def reload_run(story, capture="new", extra="", code=None, **pipelines):
    """What the renderer leaves.  `story` has one letter of RAY_CHECKS per frame and > where the new shader library arrives."""
    frame = itertools.count()
    log = ["[INFO] Shaders reloaded: generation 1, 26 pipelines swapped" if letter == ">" else f"RT check frame {next(frame)} | {RAY_CHECKS[letter]}"
           for letter in story]
    reloads = story.count(">")
    checks = len(story) - reloads
    failures = checks - story.count("P")
    if code is None:
        code = int(failures > 0 or capture != "new")
    log += [extra, f"RT checks {checks} failures {failures} | {'FAIL' if failures else 'PASS'} | edge-excluded rays 0 of 1",
            f"HOT-RELOAD reloads {reloads} | {CAPTURES[capture]}", f"EXIT {code}"]
    report = {"frames": checks,
              "pipelines": {"archiveHits": 48, "archiveMisses": 2, "compilerCalls": 4, "reloads": reloads, "reloadFailures": 0, "failures": 0,
                            "renderThreadCompiles": 0, **pipelines},
              "rt": {"enabled": True, "checks": checks, "alpha_tests": 21, "check_failures": failures,
                     "opaque_alpha_tests": 21 * sum(map(story.count, "FXI"))}}
    return {"log": "\n".join(log), "exit": code, "report": report}


class RtArchiveReloadTest(unittest.TestCase):
    """The whole check runs on a copy of itself, with programs in place of the renderer and of xcrun."""

    NORMAL, ALTERED = reload_run("PPP>PPP"), reload_run("PPP>FFF")
    LATE = reload_run("PPP>P", "old")  # the library arrives while the captured last frame is prepared

    def test_the_check_of_the_tool_itself(self):
        rt_archive_reload_check.self_test()

    def check(self, normal, altered):
        """The state and the printed text of the check when its two runs leave this."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = pathlib.Path(folder.name).resolve()
        copied = ("tools/rt_archive_reload_check.py", "tools/run_checked.py", "tools/gpu_lock.py", "shaders/rt_intersections.metal",
                  "shaders/rt_common.h")
        only_hashed = ("src/renderer/gpu_types.h", "assets/sponza/Sponza.gltf", "build/shaders/phosphor.metallib",
                       "build/shaders/phosphor-archive.metallib", "build/shaders/hot-reload-probe.metallib",
                       "build/shaders/probe/rt_intersections.air")
        files = {name: (TOOLS.parent / name).read_text() for name in copied} | dict.fromkeys(only_hashed, "") | {
            "build/CMakeCache.txt": f"CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_HOME_DIRECTORY:INTERNAL={root}\n",
            "build/generated/shader_modules.inc": '{"rt_intersections", {"-std=metal4.0", }},\n',
            "build/normal": json.dumps(normal), "build/altered": json.dumps(altered),
            "build/phosphor": RENDERER, "bin/xcrun": '#!/bin/bash\necho built > "${@: -1}"\n'}
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        for name in ("build/phosphor", "bin/xcrun"):
            (root / name).chmod(0o755)
        done = subprocess.run([sys.executable, str(root / copied[0]), "--build", str(root / "build"), "--out", str(root / "out")],
                              capture_output=True, text=True, env={"PATH": f"{root}/bin:/usr/bin:/bin", "F16_GPU_LOCK_FILE": f"{root}/lock",
                                                                   "F16_GPU_LOCK_PS_FILE": "/dev/null"})
        self.started = (root / "build/started").read_text().splitlines()
        state = json.loads((root / "out/summary.json").read_text())["state"]
        self.assertEqual(done.returncode, {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3}[state], done.stderr)
        return state, done.stdout + done.stderr

    def refused(self, normal=NORMAL, altered=ALTERED):
        self.assertEqual(self.check(normal, altered)[0], "FAIL")

    def test_the_default_run_is_long_enough_for_an_uncached_library(self):
        self.check(self.NORMAL, self.ALTERED)
        self.assertEqual(self.started, ["normal 1500", "altered 1500"])

    def incomplete(self, normal=NORMAL, altered=ALTERED):
        state, text = self.check(normal, altered)
        self.assertEqual(state, "INCOMPLETE")
        return text

    def test_a_library_that_arrives_in_the_last_frame_is_an_incomplete_check(self):
        self.assertIn("INCOMPLETE: alpha-poison: frames after the new library: 1, needed: 3", self.incomplete(altered=self.LATE))

    def test_one_frame_with_the_new_library_is_too_few(self):
        self.incomplete(altered=reload_run("PPP>F"))
        self.incomplete(normal=reload_run("PPP>P"))

    def test_two_frames_with_the_new_library_are_too_few(self):
        text = self.incomplete(altered=reload_run("PPP>FF"))
        self.assertIn("INCOMPLETE: alpha-poison: frames after the new library: 2, needed: 3; repeat with more --frames\n", text)

    def test_the_message_names_the_old_raster_library_of_the_captured_frame(self):
        text = self.incomplete(altered=self.LATE)
        self.assertIn("repeat with more --frames. The captured last frame shows the old raster library, probably", text)
        self.assertIn("a longer run tells this from a reload that never reaches the raster pipeline: HOT-RELOAD reloads 1 | probe pixels 0 |", text)

    def test_a_normal_run_that_is_too_short_ends_the_check(self):
        for run in (self.LATE, reload_run("PPP>PP")):
            self.assertIn("INCOMPLETE: positive: ", self.incomplete(normal=run))
            self.assertEqual(self.started, ["normal 1500"])

    def test_three_frames_with_the_new_library_are_enough(self):
        self.assertEqual(self.check(self.NORMAL, self.ALTERED)[0], "PASS")

    def test_a_short_run_with_a_validation_error_is_a_failed_check(self):
        for error in ("Shader Validation Error", "[ERROR] a pipeline"):
            self.refused(altered=reload_run("PPP>P", "old", error))
            self.refused(altered=reload_run("PPP>FF", extra=error))
            self.refused(normal=reload_run("PPP>P", "old", error))

    def test_a_short_run_with_a_failed_ray_check_is_a_failed_check(self):
        for story in ("PPP>FX", "PPP>FI", "PPP>FV"):
            self.refused(altered=reload_run(story))
        self.refused(altered=reload_run("PPF>P", "old"))
        self.refused(normal=reload_run("PPP>PF"))
        self.refused(normal=reload_run("PPF>P", "old"))

    def test_a_ray_check_without_a_readback_is_a_failed_check(self):
        for story in ("PPP>FF" + "M" * 9, "PPP>FM", "PPM>FF"):
            self.refused(altered=reload_run(story))

    def test_a_frame_without_a_ray_check_is_a_failed_check(self):
        for name, story in (("altered", "PPP>FF"), ("normal", "PPP>PP")):
            run = reload_run(story)
            run["report"]["frames"] += 1
            self.refused(**{name: run})

    def test_a_report_that_contradicts_the_log_is_a_failed_check(self):
        for field in ("check_failures", "opaque_alpha_tests"):
            run = reload_run("PPP>FF")
            run["report"]["rt"][field] += 1
            self.refused(altered=run)
        late = reload_run("PPP>P", "old")
        late["log"] = late["log"].replace("HOT-RELOAD reloads 1 ", "HOT-RELOAD reloads 2 ")  # the report says 1
        self.refused(altered=late)

    def test_a_short_run_with_another_failed_line_is_a_failed_check(self):
        line = "SCENE CHECK frame 7 | FAIL"
        self.refused(altered=reload_run("PPP>P", "old", line))
        self.refused(altered=reload_run("PPP>FF", extra=line))
        self.refused(altered=reload_run("PPP>FP", extra=line))  # as many failed lines as two altered frames
        self.refused(normal=reload_run("PPP>P", "old", line))

    def test_a_short_run_with_a_stale_alpha_function_is_a_failed_check(self):
        for story in ("PPP>P", "PPP>PP", "PPP>FP"):
            self.refused(altered=reload_run(story, code=1))

    def test_an_old_raster_library_in_a_later_frame_is_a_failed_check(self):
        for story in ("PPP>F", "PPP>FF"):  # the ray check shows that the captured frame began with the new library
            self.refused(altered=reload_run(story, "old"))
        self.refused(normal=reload_run("PPP>PP", "old"))

    def test_an_image_that_is_not_the_old_scene_is_a_failed_check(self):
        for capture in ("mixed", "empty"):
            self.refused(altered=reload_run("PPP>P", capture))
            self.refused(normal=reload_run("PPP>P", capture))

    def test_a_library_without_a_ray_check_after_it_is_a_failed_check(self):
        for capture in ("old", "new"):
            self.refused(altered=reload_run("PPP>", capture, code=1))
            self.refused(normal=reload_run("PPP>", capture))

    def test_an_abandoned_reload_is_a_failed_check(self):
        self.refused(altered=reload_run("PPP", "old", reloadFailures=1))

    def test_a_short_run_with_a_failed_pipeline_is_a_failed_check(self):
        self.refused(altered=reload_run("PPP>P", "old", failures=1))

    def test_a_short_run_with_another_exit_status_is_a_failed_check(self):
        for code in (0, 5):
            self.refused(normal=reload_run("PPP>P", "old", code=code))
            self.refused(altered=reload_run("PPP>P", "old", code=code))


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
