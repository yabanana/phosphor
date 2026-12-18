#!/usr/bin/env python3
"""Tests of the closure-round driver features (attempt 7, WP BAT): the `patch-run` step type, patch trees and prebuilt / reused markers
(tools/f16_patch_build.py), `prebuild`, the binary-identity tree delta and the row-24 quiet gate.  No GPU and no compiler: the patch-tree
tests use a real temporary git repository, real `cp -cR` clones and a fake build.  Run directly or through tools/test_f16_battery.py (which
imports these cases, so the registered ctest runs them)."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_battery as fb  # noqa: E402
import f16_patch_build as pb  # noqa: E402
from test_f16_battery_reader import CLOCK, COMMIT_M1, Base, Query, Runner, brief_file, entry, plan_registry  # noqa: E402

PATCH = b"--- a/src/x.cpp\n+++ b/src/x.cpp\n@@ -1 +1 @@\n-int x = 1;\n+int x = 2;\n"
PATCH_SHA = hashlib.sha256(PATCH).hexdigest()
F16_RUN = {"type": "f16-run", "only": ["A"], "out": "own", "expect": "green"}


def patch_run(sid="01a.p", row=4, base="root", run=None, expect="red", **kw):
    return entry(sid, row=row, type="patch-run", patch="tools/f16_battery/patches/p.patch", patch_sha256=PATCH_SHA, base=base,
                 run=dict(run or F16_RUN), expect=expect, **kw)


def git(root, *args):
    done = subprocess.run(["git", "-C", str(root), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    return done.stdout.strip()


def fake_build(argv, cwd=None, timeout=None, env=None):
    """pb.default_run, except the build (heavy_lock ... cmake --build), the configure and the user presets: the 'binaries' are the hash
    of src/x.cpp, so a patch changes them and a binary-neutral file does not."""
    words = [str(a) for a in argv]
    if any(w.endswith("heavy_lock.py") for w in words):
        tree = pathlib.Path(words[words.index("--build") + 1]).parent.parent
        digest = hashlib.sha256((tree / "src" / "x.cpp").read_bytes()).hexdigest()
        out = tree / "build" / "f16-reference"
        (out / "shaders").mkdir(parents=True, exist_ok=True)
        for name in pb.BINARIES:
            (out / name).write_text(f"{name} {digest}\n")
        fake_build.builds.append(str(tree))
        return 0, "ninja: built\n"
    if words[:2] == ["cmake", "--preset"]:
        (pathlib.Path(cwd) / "build" / "f16-reference").mkdir(parents=True, exist_ok=True)
        (pathlib.Path(cwd) / "build" / "f16-reference" / "build.ninja").write_text("# fake\n")
        return 0, ""
    if any(w.endswith("f16_user_presets.py") for w in words):
        (pathlib.Path(cwd) / "CMakeUserPresets.json").write_text("{}\n")
        return 0, ""
    return pb.default_run(words, cwd, timeout, env)


fake_build.builds = []


class GitCase(unittest.TestCase):
    """A temporary phase repository: src/x.cpp, tools/f16_user_presets.py, a README; build/, CMakeUserPresets.json and assets/sponza ignored."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name).resolve()
        self.phase = self.dir / "phase"
        (self.phase / "src").mkdir(parents=True)
        (self.phase / "tools").mkdir()
        (self.phase / "src" / "x.cpp").write_text("int x = 1;\n")
        (self.phase / "tools" / "f16_user_presets.py").write_text("# fake\n")
        (self.phase / "README.md").write_text("readme\n")
        (self.phase / ".gitignore").write_text("build/\nCMakeUserPresets.json\nassets/sponza\n")
        subprocess.run(["git", "init", "-q", "-b", "main", str(self.phase)], check=True)
        git(self.phase, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
        git(self.phase, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
        self.commit = git(self.phase, "rev-parse", "HEAD")
        self.main = self.dir / "main"
        (self.main / "assets" / "sponza").mkdir(parents=True)
        self.patch = self.dir / "p.patch"
        self.patch.write_bytes(PATCH)
        fake_build.builds = []

    def tearDown(self):
        subprocess.run(["git", "-C", str(self.phase), "worktree", "prune"], check=False)
        self.tmp.cleanup()

    def cache(self):
        return pb.PatchCache(self.phase, self.phase / "build" / "f16-patch-cache", self.main, (), "assets/sponza", run=fake_build)

    def commit_file(self, rel, text):
        (self.phase / rel).parent.mkdir(parents=True, exist_ok=True)
        (self.phase / rel).write_text(text)
        git(self.phase, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
        git(self.phase, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", rel)
        return git(self.phase, "rev-parse", "HEAD")


class BinaryRelevant(unittest.TestCase):
    def test_paths(self):
        for path in (".scratch/f16/x.md", "docs/a.md", "README.md", "tools/f16_battery.py", "tools/f16_battery/46c.json", "tools/x.sh",
                     "tools/testdata/metal_log_allowlist.txt", "tools/patches/f12.patch", ".gitignore", "legacy/vulkan/a.cpp"):
            self.assertFalse(pb.binary_relevant(path), path)
        for path in ("src/app/engine.cpp", "shaders/a.metal", "CMakeLists.txt", "CMakePresets.json", "cmake/x.cmake", "tests/f16/46a.cmake",
                     "tests/test_a.cpp", "bench/soc/a.cpp", "assets/README.md", "tools/variant_gen/gen.py", "tools/image_diff/main.cpp",
                     "tools/x/CMakeLists.txt", "tools/a.h", "shaders/variants.def"):
            self.assertTrue(pb.binary_relevant(path), path)


class PatchTrees(GitCase):
    def test_build_cache_tamper_and_neutral_clone(self):
        cache = self.cache()
        log = []
        folder, how = cache.ensure(self.commit, self.patch, PATCH_SHA, 0, log=log)
        self.assertIn("built in slot s0", how)
        root = folder / "root"
        self.assertEqual((root / "src" / "x.cpp").read_text(), "int x = 2;\n")                   # the patched tree
        self.assertEqual(git(root, "rev-parse", "HEAD"), self.commit)                             # a registered worktree of the base
        self.assertEqual(git(root, "status", "--porcelain"), "M src/x.cpp")                       # its diff is the patch
        self.assertEqual(os.readlink(root / "build" / "release"), "f16-reference")
        record = pb.PatchCache.record(folder)
        self.assertEqual(record["binaries"], pb.binary_hashes(root / "build" / "release"))
        self.assertEqual(record["status"], [" M src/x.cpp"])
        self.assertEqual(len(fake_build.builds), 1)
        self.assertTrue(any("apply --check" in line for line in log))
        # cached: no build
        again, how = self.cache().ensure(self.commit, self.patch, PATCH_SHA, 1)
        self.assertEqual((again, how.split(":")[0]), (folder, "cached"))
        self.assertEqual(len(fake_build.builds), 1)
        # a binary-neutral commit (README) clones the tree of the same source key instead of building
        neutral = self.commit_file("README.md", "readme 2\n")
        other, how = self.cache().ensure(neutral, self.patch, PATCH_SHA, 0)
        self.assertIn("cloned from", how)
        self.assertEqual(len(fake_build.builds), 1)
        self.assertEqual(pb.PatchCache.record(other)["binaries"], record["binaries"])
        self.assertEqual((other / "root" / "README.md").read_text(), "readme 2\n")
        self.assertEqual((other / "root" / "src" / "x.cpp").read_text(), "int x = 2;\n")
        # a source change builds again, incrementally in the same slot (reset to the new base, patched again)
        relevant = self.commit_file("src/y.cpp", "int y;\n")
        third, how = self.cache().ensure(relevant, self.patch, PATCH_SHA, 0)
        self.assertIn("built in slot s0", how)
        self.assertEqual(len(fake_build.builds), 2)
        self.assertTrue((third / "root" / "src" / "y.cpp").is_file())
        # a tampered binary: the cached tree no longer verifies and the battery never deletes it
        (root / "build" / "release" / "phosphor").write_text("tampered\n")
        with self.assertRaisesRegex(RuntimeError, "does not verify"):
            self.cache().ensure(self.commit, self.patch, PATCH_SHA, 0)

    def test_refusals(self):
        bad = self.dir / "bad.patch"
        bad.write_bytes(PATCH.replace(b"-int x = 1;", b"-int x = 9;"))
        with self.assertRaisesRegex(RuntimeError, "differs from the recorded"):
            self.cache().ensure(self.commit, bad, PATCH_SHA, 0)
        log = []
        with self.assertRaisesRegex(RuntimeError, "apply"):
            self.cache().ensure(self.commit, bad, hashlib.sha256(bad.read_bytes()).hexdigest(), 0, log=log)
        self.assertEqual(fake_build.builds, [])                                                   # a patch that does not apply is never built
        self.assertTrue(any("apply --check" in line for line in log))

    def test_a_patch_that_forces_a_cache_entry_is_refused(self):
        # bat3: the slots are reused across patches and `git checkout -f` does not reset build/f16-reference/CMakeCache.txt, so a patch that
        # writes `set(X ON CACHE BOOL "..." FORCE)` would leave X ON for every later patch built in that slot (option() keeps a cached value)
        self.commit_file("cmake/App.cmake", 'option(F "flag" OFF)\n')
        commit = git(self.phase, "rev-parse", "HEAD")
        forced = self.dir / "forced.patch"
        forced.write_bytes(b'--- a/cmake/App.cmake\n+++ b/cmake/App.cmake\n@@ -1 +1 @@\n-option(F "flag" OFF)\n+set(F ON CACHE BOOL "flag" FORCE)\n')
        with self.assertRaisesRegex(RuntimeError, "CACHE"):
            self.cache().ensure(commit, forced, hashlib.sha256(forced.read_bytes()).hexdigest(), 0)
        self.assertEqual(fake_build.builds, [])
        plain = self.dir / "plain.patch"   # a normal variable shadows the cached OFF only while the patch is applied: accepted
        plain.write_bytes(b'--- a/cmake/App.cmake\n+++ b/cmake/App.cmake\n@@ -1 +1 @@\n-option(F "flag" OFF)\n+set(F ON)\n')
        folder, how = self.cache().ensure(commit, plain, hashlib.sha256(plain.read_bytes()).hexdigest(), 0)
        self.assertIn("built in slot s0", how)

    def test_a_failed_build_leaves_no_key_folder(self):
        def failing(argv, cwd=None, timeout=None, env=None):
            if any(str(a).endswith("heavy_lock.py") for a in argv):
                return 1, "error: compile failed\n"
            return fake_build(argv, cwd, timeout, env)

        cache = pb.PatchCache(self.phase, self.phase / "build" / "f16-patch-cache", self.main, (), "assets/sponza", run=failing)
        with self.assertRaisesRegex(RuntimeError, "exit 1"):
            cache.ensure(self.commit, self.patch, PATCH_SHA, 0)
        self.assertFalse(cache.folder(self.commit, PATCH_SHA).exists())
        folder, how = self.cache().ensure(self.commit, self.patch, PATCH_SHA, 0)   # the re-run (e.g. after a lock timeout) builds
        self.assertIn("built in slot s0", how)
        self.assertEqual((folder / "root" / "src" / "x.cpp").read_text(), "int x = 2;\n")

    def test_reuse_marker(self):
        reuse = self.dir / "a6"
        src_root = reuse / "markers" / "m1" / "root"
        git(self.phase, "worktree", "add", "-q", "--detach", str(src_root), self.commit)
        fake_build(["python3", "-I", "heavy_lock.py", "run", "--", "cmake", "--build", str(src_root / "build" / "f16-reference")])
        (src_root / "build" / "release").symlink_to("f16-reference")
        paths = [os.path.realpath(src_root / "build" / "release" / n) for n in pb.BINARIES]
        (reuse / "markers" / "m1" / "binary.sha256").write_text("".join(f"{pb.file_sha256(p)}  {p}\n" for p in paths))
        out = self.dir / "out"
        tree = pb.Tree(self.phase)
        text = pb.reuse_marker(tree, "m1", self.commit, reuse, out / "markers" / "m1" / "root", out / "markers" / "m1")
        self.assertIn("hashes identical", text)
        record = (out / "markers" / "m1" / "binary.sha256").read_text().splitlines()
        self.assertEqual(len(record), 3)
        self.assertTrue(all(line.split("  ")[1].startswith(os.path.realpath(out)) for line in record))
        self.assertEqual(git(out / "markers" / "m1" / "root", "rev-parse", "HEAD"), self.commit)
        self.assertEqual(json.loads((out / "markers" / "m1" / "prebuilt.json").read_text())["reused_from"], str(reuse / "markers" / "m1"))
        with self.assertRaisesRegex(RuntimeError, "marker commit"):
            pb.reuse_marker(tree, "m1", "f" * 40, reuse, self.dir / "x" / "root", self.dir / "x")
        (src_root / "build" / "f16-reference" / "phosphor").write_text("changed\n")
        with self.assertRaisesRegex(RuntimeError, "no longer hashes"):
            pb.reuse_marker(tree, "m1", self.commit, reuse, self.dir / "y" / "root", self.dir / "y")


class ClosureQuery(Query):
    """Query plus: `phase_head` for the phase repository, `diff` for git diff, recorded checkouts, a heavy_lock status and a ps listing."""

    def __init__(self, phase, phase_head, diff="", status=None, ps="", heads=None):
        super().__init__(heads=heads)
        self.phase, self.phase_head, self.diff, self.lock_status, self.ps = str(phase), phase_head, diff, status, ps
        self.checkouts = []

    def __call__(self, argv, cwd, timeout):
        if argv[:2] == ["git", "-C"]:
            sub = argv[3:]
            if sub[:2] == ["rev-parse", "HEAD"] and argv[2] == self.phase:
                self.calls.append(list(argv))
                return 0, self.phase_head + "\n"
            if sub[0] == "diff":
                self.calls.append(list(argv))
                return 0, self.diff
            if sub[0] == "checkout":
                self.checkouts.append((argv[2], sub[-1]))
                self.heads[argv[2]] = sub[-1]
                return 0, ""
        if len(argv) > 3 and argv[2].endswith("heavy_lock.py") and argv[3] == "status":
            return (0, json.dumps(self.lock_status)) if self.lock_status is not None else (1, "Traceback")
        if argv[:1] == ["ps"]:
            return 0, self.ps
        return super().__call__(argv, cwd, timeout)


QUIET = {"holders": [], "pending": [], "slots_used": 0, "slots_total": 2}
NEW_HEAD = "b" * 40


class ClosureBattery(Base):
    def battery(self, files, rows, query, patch=PATCH, markers="required"):
        mdir = self.write_manifest(files, self.fresh_folder())
        (mdir / "patches").mkdir(exist_ok=True)
        (mdir / "patches" / "p.patch").write_bytes(patch)
        return fb.Battery(fb.Context(self.out, self.root, mdir), runner=Runner(), query=query, clock=CLOCK, registry=plan_registry(),
                          manifest=fb.load_manifest(mdir), options=fb.Options(rows=tuple(rows), markers=markers))

    def files(self, *steps, markers=None):
        files = {"01a.json": brief_file("01a", steps=list(steps))}
        if markers:
            files["markers.json"] = {"schema": "phos.f16-battery-markers.v1", "markers": markers}
        return files


class PatchRunPlan(ClosureBattery):
    def test_plan_expands_build_and_run_on_the_patch_tree(self):
        battery = self.battery(self.files(patch_run()), (4,), Query())
        lines = battery.render_plan(battery.build_plan())
        tree = self.root / "build" / "f16-patch-cache" / f"{'a' * 12}-{PATCH_SHA[:12]}" / "root"
        build = next(line for line in lines if line.startswith("4.01a.p.build "))
        self.assertEqual(build, "4.01a.p.build builtin patch-tree")
        run = next(line for line in lines if line.startswith("4.01a.p "))
        self.assertIn(f"--binary {tree}/build/release/phosphor", run)
        self.assertIn("--expect green", run)
        step = next(s for s in battery.planned if s.id == "4.01a.p")
        self.assertEqual((step.args["expect"], step.args["base_root"], battery.ctx_for(step).root), ("red", str(self.out / "root"), tree))
        self.assertEqual(step.pre[0][0], "patch-tree-ready")

    def test_a_marker_base_uses_the_marker_commit_and_needs_the_marker(self):
        markers = {"m1": {"commit": COMMIT_M1, "source": "branch f16-battery/m1", "why": "a marker"}}
        battery = self.battery(self.files(patch_run(base="m1"), markers=markers), (1, 4), Query())
        lines = battery.render_plan(battery.build_plan())
        self.assertTrue(any(line.startswith("1.8.m1.4 ") for line in lines))                        # a patch-run base makes the marker required
        build = next(s for s in battery.planned if s.id == "4.01a.p.build")
        self.assertEqual(build.args["commit"], COMMIT_M1)
        run = next(s for s in battery.planned if s.id == "4.01a.p")
        self.assertEqual(run.args["base_root"], str(self.out / "markers" / "m1" / "root"))
        command = {"type": "command", "argv": ["{LOCK}", "{BIN}", "--a", "{BASE_BIN}"], "expect_exit": 0}
        battery = self.battery(self.files(patch_run(base="m1", run=command), markers=markers), (1, 4), Query())
        line = next(line for line in battery.render_plan(battery.build_plan()) if line.startswith("4.01a.p "))
        self.assertIn(f"--a {self.out}/markers/m1/root/build/release/phosphor", line)

    def test_check_manifest_rules(self):
        def problems(step, patch=PATCH, write=True):
            root = self.new_repo()
            mdir = self.write_manifest(self.files(step), root / "tools/f16_battery")
            if write:
                (mdir / "patches").mkdir()
                (mdir / "patches" / "p.patch").write_bytes(patch)
            return fb.check_manifest(root, registry=plan_registry())[0]

        self.assertFalse([p for p in problems(patch_run()) if "patch" in p.lower() and "01a.p" in p], problems(patch_run()))
        self.assertTrue(any("does not exist" in p for p in problems(patch_run(), write=False)))
        self.assertTrue(any("differs from patch_sha256" in p for p in problems(patch_run(), patch=b"other\n")))
        for bad, text in ((dict(base="no such/marker"), "base must be"), (dict(expect="maybe"), "expect must be"),
                          (dict(run={"type": "gate", "ticket": "01a", "gates": []}), "run must be"),
                          (dict(run=dict(F16_RUN, out="row18")), "out 'own' only"),
                          (dict(run={"type": "command", "argv": ["{LOCK}", "{DEBUG}/phosphor"], "expect_exit": 0}), "{DEBUG}"),
                          (dict(run={"type": "command", "argv": ["{MBIN}"], "expect_exit": 0}), "{MBIN}"),
                          (dict(red_exit=[124]), "red_exit"), (dict(expect="green", red_regex=["x"]), "belong to expect 'red'"),
                          (dict(patch="tools/x.patch"), "patch must be")):
            step = patch_run(**{k: v for k, v in bad.items() if k not in ("patch",)})
            if "patch" in bad:
                step["patch"] = bad["patch"]
            self.assertTrue(any(text in p for p in problems(step)), (bad, problems(step)))

    def test_judge_red(self):
        f16 = fb.Step(id="4.p", row=4, name="p", argv=["x"], args={"type": "patch-run", "expect": "red", "run_type": "f16-run"})
        self.assertEqual(fb.judge_red(f16, ["x"], 1, "", {}), "PASS")
        for code in (0, 2, 4, 124, 139):
            self.assertEqual(fb.judge_red(f16, ["x"], code, "", {}), "FAIL", code)
        regex = fb.Step(id="4.p", row=4, name="p", argv=["x"], args={"type": "patch-run", "expect": "red", "run_type": "f16-run", "red_regex": ["unexpected"]})
        self.assertEqual(fb.judge_red(regex, ["x"], 1, "FAIL k: unexpected result\n", {}), "PASS")
        self.assertEqual(fb.judge_red(regex, ["x"], 1, "FAIL k: crashed\n", {}), "FAIL")
        command = fb.Step(id="4.p", row=4, name="p", argv=["x"], expect_exit=(0,), args={"type": "patch-run", "expect": "red", "run_type": "command"})
        self.assertEqual(fb.judge_red(command, ["x"], 3, "", {}), "PASS")
        for code in (0, 2, 4, 124, 126, 127, 134, 255):
            self.assertEqual(fb.judge_red(command, ["x"], code, "", {}), "FAIL", code)
        exits = fb.Step(id="4.p", row=4, name="p", argv=["x"], args={"type": "patch-run", "expect": "red", "run_type": "command", "red_exit": (6,)})
        self.assertEqual((fb.judge_red(exits, ["x"], 6, "", {}), fb.judge_red(exits, ["x"], 1, "", {})), ("PASS", "FAIL"))

    def test_run_with_a_cached_tree(self):
        battery = self.battery(self.files(patch_run()), (4,), Query())
        steps = [s for s in battery.build_plan() if isinstance(s, fb.Step) and s.id.startswith("4.01a.p")]
        tree = self.root / "build" / "f16-patch-cache" / f"{'a' * 12}-{PATCH_SHA[:12]}"
        release = tree / "root" / "build" / "release"
        (release / "shaders").mkdir(parents=True)
        for name in pb.BINARIES:
            (release / name).write_text(name)
        (tree / "build.json").write_text(json.dumps({"commit": "a" * 40, "patch_sha256": PATCH_SHA, "binaries": pb.binary_hashes(release),
                                                     "status": [" M src/x.cpp"]}))
        battery.runner = Runner(code=1, text="FAIL A: unexpected result\n")
        self.assertEqual(battery.execute(steps), 0)
        verdicts = {r.id: r.verdict for r in fb.read_steps(self.out)}
        self.assertEqual(verdicts, {"4.01a.p.build": "PASS", "4.01a.p": "PASS"})                    # exit 1 of the f16-run: the expected red
        self.assertIn("patched:  M src/x.cpp", fb.step_log(self.out, "4.01a.p.build", 1).read_text())
        self.assertEqual(battery.runner.calls[0]["cwd"], str(tree / "root"))
        battery.runner = Runner(code=0)                                                              # green on a red patch: FAIL
        self.assertEqual(battery.execute([steps[-1]]), 1)
        (release / "phosphor").write_text("tampered")                                                # the run's pre refuses a changed tree
        battery.runner = Runner(code=1)
        self.assertEqual(battery.execute([steps[-1]]), 1)
        self.assertIn("patch-tree-ready", fb.step_log(self.out, "4.01a.p", 3).read_text())
        self.assertEqual(len(battery.runner.calls), 0)


class Prebuild(ClosureBattery):
    def test_verified_markers_and_cached_trees_build_nothing(self):
        markers = {"m1": {"commit": COMMIT_M1, "source": "branch f16-battery/m1", "why": "a marker"}}
        marker_step = entry("01a.m", "marker", row=4, marker="m1", required=True, cwd="marker", type="command", argv=["{LOCK}", "{MBIN}"], expect_exit=0)
        query = Query(heads={str(self.out / "markers" / "m1" / "root"): COMMIT_M1})
        battery = self.battery(self.files(marker_step, patch_run(), markers=markers), (1, 4), query)
        root = self.out / "markers" / "m1" / "root"
        release = root / "build" / "f16-reference"
        (release / "shaders").mkdir(parents=True)
        for name in pb.BINARIES:
            (release / name).write_text(name)
        fb.write_binary_sha256(self.out / "markers" / "m1", [release / n for n in pb.BINARIES])
        tree = self.root / "build" / "f16-patch-cache" / f"{'a' * 12}-{PATCH_SHA[:12]}"
        (tree / "root" / "build" / "release" / "shaders").mkdir(parents=True)
        for name in pb.BINARIES:
            (tree / "root" / "build" / "release" / name).write_text(name + "p")
        (tree / "build.json").write_text(json.dumps({"commit": "a" * 40, "patch_sha256": PATCH_SHA,
                                                     "binaries": pb.binary_hashes(tree / "root" / "build" / "release")}))
        self.assertEqual([(kind, name) for kind, name, _ in fb.prebuild_jobs(battery)], [("marker", "m1"), ("patch", "4.01a.p")])
        calls = []
        ok, lines = fb.prebuild(battery, run=lambda argv, cwd=None, timeout=None, env=None: calls.append(argv) or (1, "no"))
        self.assertTrue(ok, lines)
        self.assertEqual(calls, [])
        self.assertEqual([line.split(":")[0] for line in lines], ["marker m1", "patch 4.01a.p"])
        self.assertIn("verified", lines[0])
        self.assertIn("cached", lines[1])
        self.assertEqual(len((self.out / "prebuild.jsonl").read_text().splitlines()), 2)
        # row 1.8 no longer builds a verified marker
        plan = battery.render_plan(battery.build_plan())
        self.assertIn(f"# 1.8.m1 skipped: marker root at {COMMIT_M1}, binary.sha256 verifies (prebuild)", plan)
        self.assertFalse(any(line.startswith("1.8.m1.") for line in plan))

    def test_a_marker_build_names_its_phosphor_target_and_the_phase_presets_tool_when_the_commit_lacks_one(self):
        # closure attempt 7: ctl-27-f3 (an old engine with newer tests) cannot compile `all`; pre-f15-cache has no presets tool
        markers = {"m1": {"commit": COMMIT_M1, "source": "branch f16-battery/m1", "why": "a marker"}}
        marker_step = entry("01a.m", "marker", row=4, marker="m1", required=True, cwd="marker", type="command", argv=["{LOCK}", "{MBIN}"], expect_exit=0)

        class NoTool(Query):
            def __call__(self, argv, cwd, timeout):
                if argv[3:5] == ["cat-file", "-e"]:
                    return 128, ""
                return super().__call__(argv, cwd, timeout)
        battery = self.battery(self.files(marker_step, markers=markers), (1, 4), NoTool())
        calls = []
        fb.prebuild(battery, run=lambda argv, cwd=None, timeout=None, env=None: calls.append([str(a) for a in argv]) or (0, ""))
        presets = next(c for c in calls if c[-3].endswith("f16_user_presets.py"))
        self.assertEqual(presets[-3], str(self.root / "tools" / "f16_user_presets.py"))
        build = next(c for c in calls if any(w.endswith("heavy_lock.py") for w in c))
        self.assertEqual(build[build.index("--target") + 1:], ["phosphor"])

    def test_the_cli(self):
        import contextlib
        import io
        mdir = self.write_manifest(self.files(), self.fresh_folder())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = fb.main(["prebuild", str(self.out), "--repo", str(self.root), "--manifest", str(mdir), "--reuse-markers", str(self.dir)],
                           query=Query())
        self.assertEqual((code, out.getvalue().strip()), (0, "prebuild: no marker and no patch-run in the plan"))

    def test_a_failed_job_fails_prebuild(self):
        battery = self.battery(self.files(patch_run()), (4,), Query(), patch=b"not the recorded patch\n")
        ok, lines = fb.prebuild(battery, run=lambda argv, cwd=None, timeout=None, env=None: (1, "no"))
        self.assertFalse(ok)
        self.assertIn("FAILED", lines[0])
        self.assertFalse(json.loads((self.out / "prebuild.jsonl").read_text())["ok"])


class TreeDelta(ClosureBattery):
    def setUp(self):
        super().setUp()
        self.out.mkdir()
        (self.out / "head.txt").write_text("a" * 40 + "\n")
        (self.out / "root").mkdir()
        binary = self.dir / "phosphor"
        binary.write_text("bin")
        fb.write_binary_sha256(self.out, [binary])

    def test_a_binary_neutral_delta_moves_the_root(self):
        query = ClosureQuery(self.root, NEW_HEAD, diff="tools/f16_battery.py\n.scratch/f16/x.md\n")
        battery = self.battery(self.files(), (4,), query)
        self.assertEqual(battery.advance_root(), ("a" * 40, NEW_HEAD, ["tools/f16_battery.py", ".scratch/f16/x.md"]))
        self.assertEqual(query.checkouts, [(str(self.out / "root"), NEW_HEAD)])
        entry_ = json.loads((self.out / "heads.jsonl").read_text())
        self.assertEqual((entry_["from"], entry_["head"], entry_["binary_sha256"]), ("a" * 40, NEW_HEAD, fb.read_sha(self.out)))
        self.assertEqual((battery.latest_head(), battery.root_state()), (NEW_HEAD, NEW_HEAD))
        plan = battery.build_plan()
        step = next(s for s in plan if isinstance(s, fb.Step) and s.id == "0.8")
        self.assertEqual(battery.execute([step]), 0)
        text = fb.step_log(self.out, "0.8", 1).read_text()
        self.assertIn(f"tree delta {'a' * 40} -> {NEW_HEAD}: 2 path(s), binary-relevant: 0", text)
        self.assertIn(f"binary identity: {fb.read_sha(self.out)}", text)
        # the next invocation: no delta any more
        again = self.battery(self.files(), (4,), ClosureQuery(self.root, NEW_HEAD, heads={str(self.out / "root"): NEW_HEAD}))
        self.assertIsNone(again.advance_root())
        self.assertFalse(any(isinstance(s, fb.Step) and s.id == "0.8" for s in again.build_plan()))

    def test_a_relevant_delta_refuses_without_moving_anything(self):
        query = ClosureQuery(self.root, NEW_HEAD, diff="tools/f16_battery.py\nsrc/app/engine.cpp\n")
        battery = self.battery(self.files(), (4,), query)
        with self.assertRaisesRegex(fb.UsageError, "src/app/engine.cpp"):
            battery.advance_root()
        self.assertEqual(query.checkouts, [])
        self.assertFalse((self.out / "heads.jsonl").exists())

    def test_a_changed_binary_fails_step_0_8(self):
        battery = self.battery(self.files(), (4,), ClosureQuery(self.root, NEW_HEAD, diff="tools/a.py\n"))
        battery.advance_root()
        (self.dir / "phosphor").write_text("rebuilt")
        step = next(s for s in battery.build_plan() if isinstance(s, fb.Step) and s.id == "0.8")
        self.assertEqual(battery.execute([step]), 1)
        self.assertIn("binary changed since row 1", fb.step_log(self.out, "0.8", 1).read_text())


class QuietGate(ClosureBattery):
    def check(self, status, ps=""):
        battery = self.battery(self.files(), (24,), ClosureQuery(self.root, "a" * 40, status=status, ps=ps))
        battery.check_quiet()

    def test_quiet_and_busy(self):
        self.check(QUIET, "  101 1 /usr/sbin/sshd sshd\n  102 1 /usr/bin/clangd clangd --background-index\n")
        # the battery's own ancestor may hold a lock for it; another heavy_lock.py run process (a weight-1 waiter shows no pending marker) blocks
        self.check(QUIET, f"  {os.getppid()} 1 python3 python3 -I tools/heavy_lock.py run --weight 2 --holder gpu:orchestrator -- zsh x\n"
                          f"  {os.getpid()} {os.getppid()} python3 python3 -I tools/test.py\n")
        with self.assertRaisesRegex(fb.UsageError, "build:mark"):
            self.check(QUIET, "  15811 1 python3 python3 -I tools/heavy_lock.py run --weight 1 --holder build:mark -- docker run x\n")
        with self.assertRaisesRegex(fb.UsageError, "build:bat"):
            self.check(dict(QUIET, holders=[{"holder": "build:bat", "weight": 1}]))
        with self.assertRaisesRegex(fb.UsageError, "waiting gpu:r7"):
            self.check(dict(QUIET, pending=[{"holder": "gpu:r7", "pid": 5}]))
        with self.assertRaisesRegex(fb.UsageError, "unreadable"):
            self.check(None)
        for line in ("  77 1 /opt/homebrew/bin/ninja ninja -C build", "  78 1 /usr/bin/clang++ clang++ -c a.cpp",
                     "  79 1 zsh zsh -c cmake --build build/x -j 4", "  80 1 /Applications/Xcode.app/Contents/Developer/usr/bin/metal metal -c a.metal"):
            with self.assertRaisesRegex(fb.UsageError, "build processes"):
                self.check(QUIET, line + "\n")

    def test_step_24_pre0(self):
        battery = self.battery(self.files(), (24,), ClosureQuery(self.root, "a" * 40, status=dict(QUIET, holders=[{"holder": "x", "weight": 1}])))
        step = next(s for s in fb.row_24(battery) if s.id == "24.pre0")
        self.assertTrue(step.fatal)
        self.assertEqual(battery.execute([step]), 1)
        self.assertIn("heavy_lock is in use", fb.step_log(self.out, "24.pre0", 1).read_text())


class PresetsToolchain(unittest.TestCase):
    """Attempt 7 (Xcode 27.3 update, 2026-12-15): PHOSPHOR_F16_METAL_TOOLCHAIN_DIR pins every configured tree to one Metal toolchain."""

    def setUp(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("f16_user_presets", HERE / "f16_user_presets.py")
        self.up = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.up)
        self.cache = pathlib.Path("/cache")

    def variables(self, toolchain=None):
        return self.up.user_presets(self.cache, toolchain)["configurePresets"][0]["cacheVariables"]

    def test_unset_leaves_the_presets_unchanged(self):
        self.assertIsNone(self.up.metal_toolchain({}))
        self.assertNotIn("PHOSPHOR_METAL_TOOLCHAIN_DIR", self.variables())

    def test_a_toolchain_directory_reaches_the_deps_preset(self):
        with tempfile.TemporaryDirectory() as d:
            tc = pathlib.Path(d) / "Metal.xctoolchain"
            (tc / "usr/bin").mkdir(parents=True)
            (tc / "usr/bin/metal").write_text("")
            (tc / "usr/bin/metal-tt").write_text("")
            got = self.up.metal_toolchain({self.up.TOOLCHAIN_ENV: str(tc)})
            self.assertEqual(got, str(tc))
            self.assertEqual(self.variables(got)["PHOSPHOR_METAL_TOOLCHAIN_DIR"], str(tc))

    def test_an_unusable_value_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            for value in ("relative/Metal.xctoolchain", d):
                with self.assertRaises(SystemExit):
                    self.up.metal_toolchain({self.up.TOOLCHAIN_ENV: value})


class StepReferences(unittest.TestCase):
    """Attempt 7 (2026-12-15): a whole plan refuses a `{STEP of <row>.<id>}` that names no planned step (row 2.46c.LINUX-36-lx2)."""

    def steps(self, ref):
        return [fb.Step(id="2.46c.LINUX-30-lx1", row=2, name="lx1", argv=["x"]),
                fb.Step(id="2.46c.LINUX-36-lx2", row=2, name="lx2", argv=["zsh", "-c", f"grep M {ref}/container.log"])]

    def test_a_reference_to_a_planned_step_passes(self):
        fb.Battery.check_step_references(self.steps("{STEP of 2.46c.LINUX-30-lx1}"))

    def test_a_reference_to_nothing_refuses_the_plan(self):
        with self.assertRaises(fb.UsageError) as caught:
            fb.Battery.check_step_references(self.steps("{STEP of 30.lx1}"))
        self.assertIn("2.46c.LINUX-36-lx2 -> 30.lx1", str(caught.exception))

    def test_a_resumed_plan_accepts_a_step_that_already_ran(self):
        steps = [fb.Step(id="22.46c.CSM-m11", row=22, name="m11", argv=["zsh", "-c", "cmp {STEP of 8.1}/a b"])]
        with self.assertRaises(fb.UsageError):
            fb.Battery.check_step_references(steps)
        fb.Battery.check_step_references(steps, {"8.1"})


if __name__ == "__main__":
    unittest.main()
