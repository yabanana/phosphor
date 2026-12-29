#!/usr/bin/env python3
"""Tests for decision D1 inside the scripts a battery step runs (tools/f16_battery.py `sv_script_problems`, F16 closure attempt 7, WP D1).

A shader-validated renderer run carries --no-pipeline-archive, and --pipeline-sync unless its step declares `async: true` with `async_why`
(and, when the script sets shader validation itself, `sv_script: "<path>:<line>"`).  The scripts here are synthetic, written into a temporary
repository, and the registries are passed in; every rule has a fixture that breaks it (negative control) next to one that holds it.  The
real-tree tests check that each SV_SCRIPTS entry still matches its script's code, and run tools/f13_f14_check.py on a fake renderer (freeze
mode, and a run against a held lock file: subprocesses, no GPU).
"""
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import f16_battery as fb  # noqa: E402
import gpu_lock  # noqa: E402

SYNC = {"sites": 1, "why": "fixture: every launch carries both flags"}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        (self.root / "tools").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def script(self, name, text):
        path = self.root / "tools" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip("\n"))
        return f"tools/{name}"

    def problems(self, argv, registry, env=None, **args):
        step = fb.Step(id="9.x", argv=list(argv), env=dict(env or {}), args=dict(args, type="command"))
        return fb.sv_script_problems(step, self.root, registry=registry)

    def assertProblem(self, problems, *parts):
        self.assertTrue(any(all(part in p for part in parts) for p in problems), f"{parts} not in {problems}")


class PythonScripts(Fixture):
    BAD = '''
        """Docstring quoting MTL_SHADER_VALIDATION=1 is not a site."""
        import os, subprocess
        def run(app):
            env = dict(os.environ, MTL_DEBUG_LAYER="1", MTL_SHADER_VALIDATION="1")
            subprocess.run([app, "--scene", "procedural", "--capture", "a.png"], env=env)
        '''

    def test_a_script_without_the_flags_fails_and_with_them_holds(self):
        rel = self.script("check_a.py", self.BAD)
        self.assertEqual(fb.scan_script(self.root, rel).sites, [4])
        problems = self.problems(["python3", "-I", rel, "--run"], {rel: SYNC})
        self.assertProblem(problems, rel, "line 4", "--no-pipeline-archive", "--pipeline-sync")       # negative control
        rel = self.script("check_b.py", self.BAD.replace('"--capture"', '"--no-pipeline-archive", "--pipeline-sync", "--capture"'))
        self.assertEqual(self.problems(["python3", "-I", rel], {rel: SYNC}), [])

    def test_an_unregistered_script_that_sets_shader_validation_fails(self):
        rel = self.script("check_c.py", self.BAD)
        self.assertProblem(self.problems(["python3", rel], {}), rel, "not in SV_SCRIPTS")
        quiet = self.script("check_d.py", '"""MTL_SHADER_VALIDATION=1 in a docstring only."""\nprint("MTL_SHADER_VALIDATION=1 is quoted")\n')
        self.assertEqual(fb.scan_script(self.root, quiet).sites, [])                                   # messages are no sites
        self.assertEqual(self.problems(["python3", quiet], {}), [])

    def test_every_site_form_is_seen(self):
        rel = self.script("forms.py", '''
            import os
            os.environ["MTL_SHADER_VALIDATION"] = "1"
            os.environ.setdefault("MTL_SHADER_VALIDATION", "1")
            ENV = {"MTL_SHADER_VALIDATION": "1"}
            argv = ["env", "MTL_SHADER_VALIDATION=1", "phosphor"]
            ''')
        self.assertEqual(fb.scan_script(self.root, rel).sites, [2, 3, 4, 5])

    def test_an_imported_validation_dict_is_a_site_unless_only_its_keys_are_read(self):
        self.script("lib_env.py", 'VALIDATE_ENV = {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1"}\nFLAGS = ["--no-pipeline-archive"]\n')
        rel = self.script("user.py", '''
            import os
            from lib_env import VALIDATE_ENV
            def run(): return dict(os.environ, **VALIDATE_ENV)
            def strip(env): return {k: v for k, v in env.items() if k not in VALIDATE_ENV}
            ''')
        scan = fb.scan_script(self.root, rel)
        self.assertEqual(scan.sites, [3])
        self.assertEqual(scan.flags, {"--no-pipeline-archive"})                                      # the module's flags count
        self.assertProblem(self.problems(["python3", rel], {rel: SYNC}), rel, "--pipeline-sync")

    def test_a_site_count_change_fails_until_the_entry_is_reviewed(self):
        rel = self.script("check_e.py", self.BAD.replace('"--capture"', '"--no-pipeline-archive", "--pipeline-sync", "--capture"').rstrip(" ")
                          + '            os.environ["MTL_SHADER_VALIDATION"] = "1"\n')
        self.assertProblem(self.problems(["python3", rel], {rel: SYNC}), rel, "2 code line(s)", "records 1")
        self.assertEqual(self.problems(["python3", rel], {rel: dict(SYNC, sites=2)}), [])

    def test_scripts_are_followed_transitively(self):
        inner = self.script("inner.py", self.BAD)
        outer = self.script("outer.sh", '#!/bin/zsh\npython3 -I "$repo/tools/inner.py" --run\n')
        self.assertEqual(fb.step_scripts(self.root, ["{LOCK}", "zsh", outer]), [inner, outer])
        self.assertProblem(self.problems(["{LOCK}", "zsh", outer], {}), inner, "not in SV_SCRIPTS")
        self.script("driver.py", f'import f16_battery\n')                                             # the driver is never followed
        self.script("f16_battery.py", f'X = "{inner}"\n')
        self.assertEqual(fb.step_scripts(self.root, ["python3", "tools/driver.py"]), ["tools/driver.py"])


class ShellScripts(Fixture):
    WRAPPER = '''
        #!/bin/zsh
        val() { MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$@"; }
        # val "$app" --capture comment.png   (a comment is no launch)
        val run_app log 0 "$app" --scene procedural FLAGS --capture "$out/a.png"
        image_diff "$out/a.png" ref.png
        '''

    def test_every_wrapper_call_carries_the_flags(self):
        rel = self.script("wrap.sh", self.WRAPPER.replace("FLAGS", ""))
        scan = fb.scan_script(self.root, rel)
        self.assertEqual((scan.sites, [line for line, _ in scan.launches]), ([2], [4]))
        self.assertProblem(self.problems(["zsh", rel], {rel: SYNC}), f"{rel}:4", "--no-pipeline-archive and --pipeline-sync")   # negative
        good = self.script("wrap_ok.sh", self.WRAPPER.replace("FLAGS", "--no-pipeline-archive --pipeline-sync"))
        self.assertEqual(self.problems(["zsh", good], {good: SYNC}), [])
        half = self.script("wrap_half.sh", self.WRAPPER.replace("FLAGS", "--pipeline-sync") + 'X="--no-pipeline-archive"\n')
        self.assertProblem(self.problems(["zsh", half], {half: SYNC}), f"{half}:4", "without --no-pipeline-archive")

    def test_an_inline_launch_with_continuation_lines(self):
        text = '''
            MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \\
                "$app" --bench 3 --pipeline-sync ARCHIVE \\
                --capture "$out/x.png"
            '''
        rel = self.script("inline.sh", text.replace("ARCHIVE", ""))
        self.assertProblem(self.problems(["bash", rel], {rel: SYNC}), f"{rel}:1", "without --no-pipeline-archive")
        good = self.script("inline_ok.sh", text.replace("ARCHIVE", "--no-pipeline-archive"))
        self.assertEqual(self.problems(["bash", good], {good: SYNC}), [])


class AsyncBranches(Fixture):
    HOT = '''
        #!/bin/bash
        MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \\
            "$app" --bench 3 --no-pipeline-archive --debug-hot-reload probe --capture "$out/self.png"
        grep -q HOT-RELOAD "$log"
        '''
    LAG = '''
        import os, subprocess, sys
        ENV = dict(os.environ, MTL_SHADER_VALIDATION="1")
        COMMON = ["--no-pipeline-archive"]
        SYNC = ["--pipeline-sync"]
        rig = sys.argv[3]
        subprocess.run([sys.argv[1], *COMMON, *([] if rig == "epoch" else SYNC)], env=ENV)
        '''
    WHY = "fixture: hot reload is refused under --pipeline-sync"

    def test_an_always_async_script_needs_the_declaration(self):
        rel = self.script("hot.sh", self.HOT)
        registry = {rel: {"sites": 1, "async_when": True, "why": "hot reload"}}
        argv = ["{LOCK}", "bash", rel, "{DEBUG}"]
        self.assertProblem(self.problems(argv, registry), "asynchronous branch", rel, "sv_script")             # neither: refused
        self.assertProblem(self.problems(argv, registry, **{"async": True, "async_why": self.WHY}), "asynchronous branch", "sv_script")
        self.assertProblem(self.problems(argv, registry, **{"async": True, "async_why": self.WHY, "sv_script": f"{rel}:3"}),
                           f"sv_script {rel}:3", "does not set")
        self.assertProblem(self.problems(argv, registry, **{"async": True, "async_why": self.WHY, "sv_script": "tools/other.sh:1"}),
                           "runs no SV_SCRIPTS script")
        self.assertEqual(self.problems(argv, registry, **{"async": True, "async_why": self.WHY, "sv_script": f"{rel}:2"}), [])

    def test_an_async_script_never_judges_images(self):
        rel = self.script("hot_img.sh", self.HOT + 'image_diff "$out/self.png" ref.png\n')
        registry = {rel: {"sites": 1, "async_when": True, "why": "hot reload"}}
        self.assertProblem(self.problems(["bash", rel], registry, **{"async": True, "async_why": self.WHY, "sv_script": f"{rel}:2"}),
                           rel, "asynchronous branch", "image judge")

    def test_a_selected_branch_needs_async_and_the_other_branch_refuses_it(self):
        rel = self.script("lag.py", self.LAG)
        registry = {rel: {"sites": 1, "async_when": r"(?:^|\s)epoch(?:\s|$)", "why": "epoch hot-reloads"}}
        epoch, switch = ["python3", "-I", rel, "{BIN}", "{STEP}/epoch", "epoch"], ["python3", "-I", rel, "{BIN}", "{STEP}/switch", "switch"]
        declared = {"async": True, "async_why": self.WHY, "sv_script": f"{rel}:2"}
        self.assertProblem(self.problems(epoch, registry), "asynchronous branch", rel)
        self.assertEqual(self.problems(epoch, registry, **declared), [])
        self.assertEqual(self.problems(switch, registry), [])
        self.assertProblem(self.problems(switch, registry, **declared), f"sv_script {rel}:2", "synchronous launches")

    def test_a_refused_mode(self):
        rel = self.script("apple9.sh", '#!/bin/zsh\nenvs=(MTL_SHADER_VALIDATION=1)\nsv=(--no-pipeline-archive --pipeline-sync)\n')
        registry = {rel: dict(SYNC, refuse_when=[r"(?:^|\s)NO_SYNC=1(?:\s|$)", "NO_SYNC=1 drops --pipeline-sync"])}
        self.assertEqual(self.problems(["zsh", rel], registry), [])
        self.assertProblem(self.problems(["zsh", rel], registry, env={"NO_SYNC": "1"}), rel, "NO_SYNC=1 drops")


class ManifestFields(Fixture):
    def test_sv_script_reaches_the_step_args(self):
        rel = self.script("hot.sh", AsyncBranches.HOT)
        registry = {rel: {"sites": 1, "async_when": True, "why": "hot reload"}}
        with mock.patch.dict(fb.SV_SCRIPTS, registry):
            step = fb.Step(id="6.e9", argv=["bash", rel], args={"type": "command", "async": True, "sv_script": f"{rel}:2"})
            self.assertEqual(fb.sv_script_problems(step, self.root), [])
            self.assertEqual(fb.shader_validation_problems(step), [])                     # async without a direct SV word is allowed with sv_script
            bare = fb.Step(id="6.e9", argv=["bash", rel], args={"type": "command", "async": True})
            self.assertProblem(fb.shader_validation_problems(bare), "no shader-validated renderer", "sv_script")


class RealTree(unittest.TestCase):
    def test_every_registry_entry_matches_its_script(self):
        for rel, entry in sorted(fb.SV_SCRIPTS.items()):
            with self.subTest(script=rel):
                self.assertEqual(fb.sv_registry_problems(REPO, rel, entry, fb.scan_script(REPO, rel)), [])

    def test_the_async_scripts_hold_no_image_judge_and_their_declared_lines_are_sites(self):
        self.assertEqual(sorted(rel for rel, entry in fb.SV_SCRIPTS.items() if entry.get("async_when")),
                         ["tools/f16_lag_resets.py", "tools/hot_reload_check.sh"])
        self.assertIn(63, fb.scan_script(REPO, "tools/f16_lag_resets.py").sites)
        self.assertIn(188, fb.scan_script(REPO, "tools/hot_reload_check.sh").sites)


class F13Runner(unittest.TestCase):
    """The two f13_f14_check changes of WP D1: the D1 flags on its shader-validated cases, and a held GPU lock that the battery sees as BUSY."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.binary = self.dir / "phosphor"
        self.binary.write_text("#!/bin/sh\nexit 0\n")
        self.binary.chmod(0o755)

    def tearDown(self):
        self.tmp.cleanup()

    def runner(self, *args, **environment):
        return subprocess.run([sys.executable, str(HERE / "f13_f14_check.py"), "--binary", str(self.binary), *args], capture_output=True, text=True,
                              cwd=REPO, timeout=120,
                              env={**{k: v for k, v in os.environ.items() if k not in gpu_lock.HELD}, **environment})

    def test_shader_validated_cases_carry_both_flags_and_the_api_pair_neither(self):
        result = self.runner("--out", str(self.dir / "freeze"), "--only", "fog-slicing", "--only", "daynight-r1")
        self.assertEqual(result.returncode, 0, result.stderr)
        cases = {c["name"]: c for c in json.loads((self.dir / "freeze/frozen-manifest.json").read_text())["cases"]}
        for flag in fb.SHADER_VALIDATION_FLAGS:
            self.assertIn(flag, cases["fog-slicing"]["command"])
            self.assertNotIn(flag, cases["daynight-r1"]["command"])                                  # API-only: keeps the archive

    def test_a_held_lock_is_busy_for_the_battery(self):
        lock = self.dir / "gpu.lock"
        with open(lock, "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self.runner("--out", str(self.dir / "busy"), "--only", "fog-slicing", "--run", F16_GPU_LOCK_FILE=str(lock))
        argv = ["python3", "tools/f13_f14_check.py", "--run"]
        self.assertEqual(result.returncode, 1)
        self.assertIn("owns the lock", result.stderr)
        self.assertTrue(fb.is_busy(argv, result.returncode, result.stdout + result.stderr))
        self.assertFalse(fb.is_busy(argv, result.returncode, result.stdout))                         # the summary lines alone: not BUSY


if __name__ == "__main__":
    unittest.main()
