#!/usr/bin/env python3
"""Tests for tools/f16_battery.py (F16 ticket 46, brief 46a).  No GPU and no subprocess: the driver's two seams (`runner` for the commands
of steps, `query` for its own git / ctest / image_diff queries) are replaced by fakes; the process-group tests replace `POPEN`, `KILLPG` and
`SIGNAL`; `f16_check.main` and `f16_brief.parse_text` run in process.  Every expected value is typed from the ticket, the decisions or the
brief, never produced by the driver.
"""
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import f16_battery as fb  # noqa: E402
import f16_check  # noqa: E402
import f16_o7_shim  # noqa: E402
import f16_user_presets  # noqa: E402
import gpu_process_watch  # noqa: E402

SHA = "a" * 40
GIB = 1 << 30
UV_U = "uv run --offline --no-project --python 3.13 --with numpy --with pillow python -I".split()
UV_M = "uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy --with pillow python -I".split()
STEPS_LINE = re.compile(r"^\d\d:\d\d:\d\d row \d+ step \S+ r\d+ exit -?\d+ (PASS|FAIL|OPEN-OWNER|MANUAL|SKIPPED|BUSY) .+$")
BUSY_TEXT = "GPU busy: the verification lock is held"


# --- fakes -----------------------------------------------------------------------------------------------------------------------
def gate(gid, cmd, control_cmd=None, **extra):
    return dict({"id": gid, "cmd": cmd, "expect_exit": 0,
                 "control": {"cmd": control_cmd or ["false"], "expect": "fail", "expect_exit": 1}}, **extra)


def brief_text(ticket, gates):
    obj = {"ticket": ticket, "wave": 10, "base": SHA, "allow": ["tools/x.py"], "red": {"kind": "cpu", "tests": ["t"]}, "tests": ["t"],
           "gates": gates}
    return "# Brief\n\ntext\n\n```json f16-brief\n" + json.dumps(obj) + "\n```\n"


def default_briefs():
    return {
        "43": brief_text("43", [gate(g, ["python3", "-I", "tools/f16_corpus.py", "--run"], timeout=2400) for g in ("43-RUN", "43-APPLE9", "43-VALIDATE")]),
        "44a": brief_text("44a", [gate("44A-FIXTURE", UV_U + ["tools/f15_transport_check.py", "masked"])]),
        "44c": brief_text("44c", [gate("44c-FIXTURE", ["python3", "-I", "tools/f16_check.py", "--run"])]),
        "01a": brief_text("01a", [gate("01a-QUIET", ["python3", "-I", "tools/f16_band.py", "run"])]),
        "45": brief_text("45", [gate("45-SMOKE-A", ["python3", "-I", "tools/f16_costs.py", "run"]),
                                gate("45-SMOKE-B", ["python3", "-I", "tools/f16_costs.py", "run"])]),
    }


class FakeQuery:
    """query(argv, cwd, timeout) -> (exit, stdout): answers the driver's git queries; anything else is exit 0 and empty."""

    def __init__(self, head=SHA, main="/main/checkout", diff="", status="", briefs=None, ctest="{}", extra=None):
        self.head, self.main, self.diff, self.status = head, main, diff, status
        self.briefs = default_briefs() if briefs is None else briefs
        self.ctest, self.extra, self.calls = ctest, extra, []

    def __call__(self, argv, cwd, timeout):
        self.calls.append(list(argv))
        if argv[:2] == ["git", "-C"]:
            sub = argv[3:]
            if sub[0] == "rev-parse":
                return 0, self.head + "\n"
            if sub[:2] == ["worktree", "list"]:
                return 0, f"worktree {self.main}\nHEAD {self.head}\nbranch refs/heads/main\n\nworktree /other\nHEAD {self.head}\n"
            if sub[0] == "diff":
                return 0, self.diff
            if sub[0] == "status":
                return 0, self.status
            if sub[0] == "show":
                found = re.search(r"briefs/([^/]+)\.md$", sub[1])
                if found and found.group(1) in self.briefs:
                    return 0, self.briefs[found.group(1)]
                return 128, "fatal: path not found"
        if argv and argv[0] == "ctest":
            return 0, self.ctest
        if self.extra:
            return self.extra(argv)
        return 0, ""


class FakeRunner:
    """runner(argv, env, cwd, log_path, timeout) -> exit: outcomes are keyed by the LAST token of the argv."""

    def __init__(self, outcomes=None, default=(0, "")):
        self.outcomes, self.default, self.calls = outcomes or {}, default, []

    def __call__(self, argv, env, cwd, log_path, timeout):
        self.calls.append({"argv": list(argv), "env": dict(env), "cwd": cwd, "log": str(log_path), "timeout": timeout})
        code, text = self.outcomes.get(argv[-1] if argv else "", self.default)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(text)
        return code


def run_main(argv, query=None, runner=None):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = fb.main(argv, runner=runner, query=query or FakeQuery())
    return code, out.getvalue(), err.getvalue()


def step(sid, last="x", row=None, **kw):
    return fb.Step(id=sid, row=int(sid.split(".")[0]) if row is None else row, name=f"name {sid}",
                   argv=["python3", "-I", "tools/x.py", last], **kw)


def parse_steps(out):
    path = Path(out) / "steps.txt"
    return path.read_text().splitlines() if path.exists() else []


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name).resolve()
        self.out = self.dir / "out"
        self.empty_manifest = self.dir / "no-manifest"
        self.empty_manifest.mkdir()
        self.saved = {n: getattr(fb, n) for n in ("POPEN", "KILLPG", "SIGNAL")}

    def tearDown(self):
        for name, value in self.saved.items():
            setattr(fb, name, value)
        self.tmp.cleanup()

    def ctx(self, phase=None):
        return fb.Context(self.out, phase or REPO, self.empty_manifest)

    def battery(self, runner=None, query=None, **kw):
        return fb.Battery(self.ctx(), runner=runner or FakeRunner(), query=query or FakeQuery(),
                          clock=lambda: datetime(2026, 12, 2, 10, 0, 0), **kw)

    def plan_args(self, *extra):
        return ["plan", str(self.out), "--repo", str(REPO), "--manifest", str(self.empty_manifest), *extra]

    def plan_lines(self, *extra):
        code, text, err = run_main(self.plan_args(*extra))
        self.assertEqual(code, 0, err)
        return text.splitlines()

    def plan_steps(self):
        return [i for i in self.battery().build_plan() if isinstance(i, fb.Step)]

    def step_by_id(self, sid):
        found = [s for s in self.plan_steps() if s.id == sid]
        self.assertEqual(len(found), 1, sid)
        return found[0]

    def argv_of(self, sid):
        s = self.step_by_id(sid)
        return fb.expand_argv(s.argv, self.ctx(), s.id)



class PreflightCwd(TmpCase):
    """A command step planned before 1.1 (the `git worktree add` that creates {ROOT}) must not run in {ROOT}: the first device battery
    stopped at 0.7 with FileNotFoundError on the missing root (2026-12-02)."""

    def test_no_root_cwd_before_the_root_exists(self):
        steps = self.plan_steps()
        first = next(i for i, s in enumerate(steps) if s.id == "1.1")
        self.assertIn("{ROOT}", " ".join(steps[first].argv))   # control: 1.1 is the step that creates the root
        early = [(s.id, s.cwd) for s in steps[:first] if s.kind != "builtin" and "{ROOT}" in (s.cwd or "")]
        self.assertEqual(early, [])
        self.assertEqual(self.step_by_id("0.7").cwd, "{PHASE}")

# --- T1 -----------------------------------------------------------------------------------------------------------------------------
class RowSelection(TmpCase):
    def rows(self, *extra):
        return [int(m.group(1)) for line in self.plan_lines(*extra) for m in [re.match(r"^# row (\d+):", line)] if m]

    def test_default_rows(self):
        self.assertEqual(self.rows(), [0, *range(1, 24), 25, 26])

    def test_from_18(self):
        self.assertEqual(self.rows("--from", "18"), [0, 18, 19, 20, 21, 22, 23, 25, 26])

    def test_row_24_alone(self):
        self.assertEqual(self.rows("--row", "24"), [0, 24])

    def test_explicit_rows_add_preflight(self):
        self.assertEqual(self.rows("--row", "7", "--row", "2"), [0, 2, 7])

    def test_row_24_is_never_mixed(self):
        for extra in (["--row", "24", "--row", "2"], ["--from", "3", "--row", "24"]):
            code, _, err = run_main(self.plan_args(*extra))
            self.assertEqual(code, 2, extra)
            self.assertIn("24", err)

    def test_row_out_of_range_is_usage(self):
        code, _, _ = run_main(self.plan_args("--row", "27"))
        self.assertEqual(code, 2)


# --- T2 -----------------------------------------------------------------------------------------------------------------------------
class Placeholders(TmpCase):
    def test_splice_words(self):
        ctx = self.ctx()
        self.assertEqual(fb.expand_argv(["{M}", "tools/x.py"], ctx), UV_M + ["tools/x.py"])
        self.assertEqual(fb.expand_argv(["{U}", "tools/x.py"], ctx), UV_U + ["tools/x.py"])
        self.assertEqual(fb.expand_argv(["{LOCK}", "echo"], ctx), ["python3", "-I", f"{REPO}/tools/gpu_lock.py", "echo"])
        self.assertEqual(fb.expand_argv(["{HEAVY:build}", "echo"], ctx),
                         ["python3", "-I", f"{REPO}/tools/heavy_lock.py", "run", "--weight", "2", "--holder", "battery:build", "--", "echo"])

    def test_step_folder_numbering(self):
        self.assertEqual(fb.step_folder(self.out, "7.1"), self.out / "rows/07/7.1/r1")
        self.assertEqual(fb.step_log(self.out, "7.1"), self.out / "rows/07/7.1.r1.log")
        for r in ("r1", "r3"):
            (self.out / "rows/07/7.1" / r).mkdir(parents=True)
        self.assertEqual(fb.step_folder(self.out, "7.1"), self.out / "rows/07/7.1/r4")
        self.assertEqual(fb.step_log(self.out, "7.1", 2, ".control"), self.out / "rows/07/7.1.r2.control.log")
        self.assertEqual(fb.expand_argv(["{STEP}/x"], self.ctx(), "7.1"), [f"{self.out}/rows/07/7.1/r4/x"])

    def test_unknown_token_is_usage_error(self):
        with self.assertRaises(fb.UsageError) as caught:
            fb.expand_argv(["a", "{X}"], self.ctx())
        self.assertIn("{X}", str(caught.exception))

    def test_unknown_values_print_literally_in_plan(self):
        lines = self.plan_lines("--row", "24")
        costs = [line for line in lines if line.startswith("24.") and "f16_costs.py" in line and "--binary-sha256" in line]
        self.assertTrue(costs)
        self.assertTrue(all("--binary-sha256 {SHA}" in line for line in costs), costs)

    def test_sha_expands_once_the_hashes_exist(self):
        self.out.mkdir()
        (self.out / "binary.sha256").write_text("b" * 64 + "  /x/phosphor\n" + "c" * 64 + "  /x/m.metallib\n")
        self.assertEqual(fb.expand_argv(["--sha", "{SHA}"], self.ctx()), ["--sha", "b" * 64])

    def test_debug_configure_carries_the_dependency_cache(self):
        argv = self.argv_of("1.9")
        self.assertIn(f"-DFETCHCONTENT_SOURCE_DIR_GLM={f16_user_presets.DEFAULT_CACHE}/glm-src", argv)
        self.assertIn("-DCMAKE_BUILD_TYPE=Debug", argv)
        self.assertIn("-DFETCHCONTENT_FULLY_DISCONNECTED=ON", argv)


# --- T3 -----------------------------------------------------------------------------------------------------------------------------
LOCKW = ["python3", "-I", "/p/tools/gpu_lock.py"]


class LockClasses(TmpCase):
    def fake_read(self, cmd, gate_id="G"):
        brief = {"ticket": "x", "gates": [gate(gate_id, cmd)]}
        return lambda ticket: brief

    def test_table(self):
        table = [
            (["python3", "-I", "tools/f16_check.py", "--run"], "self"),
            (["bash", "tools/visual_check.sh", "build/release", "ref"], "gpu_lock"),
            (["python3", "-I", "tools/f16_gates.py", "--ticket", "44c", "--only", "44c-FIXTURE"], "self"),
            (["cmake", "--build", "build/x", "-j", "8"], "heavy2"),
            (["ctest", "--test-dir", "build/x"], "none"),
            (UV_U + ["tools/f15_chess_check.py", "--run"], "self"),
            (UV_U + ["tools/f15_chess_validate.py", "run", "o", "b"], "gpu_lock"),
            (["build/release/phosphor", "--scene", "procedural"], "gpu_lock"),
            (UV_U + ["tools/f15_residue_check.py", "--binary", "b"], "self"),
            (UV_U + ["tools/f15_reactive_check.py"], "self"),
            (["env", "A=1", "bash", "tools/visual_check.sh", "b", "r"], "gpu_lock"),
            (["/m/build/quality-venv/bin/python", "tools/f7_f8_check.py", "--run"], "gpu_lock"),
        ]
        self.assertEqual(len(table), 12)
        for argv, expected in table:
            self.assertEqual(fb.lock_class(argv), expected, argv)

    def test_the_cpu_particle_reference_needs_no_lock(self):
        # closure a7 (bat2): WP PAR5's steps run tools/f16_particles_reference.py (fixture-roi through the CPU particle_resim_cli,
        # lit-dump, furnace-walls): numpy on dumps, no renderer process
        self.assertEqual(fb.lock_class(UV_U + ["tools/f16_particles_reference.py", "fixture-roi", "--cli", "b/particle_resim_cli"]), "none")
        with self.assertRaises(fb.PlanError):   # control: a tool outside the tables still has no class (no default to none)
            fb.lock_class(UV_U + ["tools/f16_particle_light_check.py", "--run"])

    def test_wrapped_commands_keep_their_class(self):
        self.assertEqual(fb.lock_class(LOCKW + ["zsh", "tools/f16_exact.sh", "b", "o"]), "gpu_lock")

    def test_validation_accepts_the_right_wrappers(self):
        ok = [fb.Step(id="1.1", row=1, name="a", argv=LOCKW + ["bash", "tools/visual_check.sh", "b", "r"]),
              fb.Step(id="1.2", row=1, name="b", argv=["python3", "-I", "tools/f16_check.py", "--run"]),
              fb.Step(id="1.3", row=1, name="c", argv=["ctest", "--test-dir", "b"]),
              fb.Step(id="1.4", row=1, name="d", argv=["python3", "-I", "/p/tools/heavy_lock.py", "run", "--weight", "2", "--holder", "battery:b",
                                                      "--", "cmake", "--build", "b"])]
        self.assertEqual([fb.validate_step(s) for s in ok], ["gpu_lock", "self", "none", "heavy2"])

    def rejected(self, argv, pattern, declared=None, read_brief=None):
        s = fb.Step(id="9.9", row=9, name="control", argv=argv, declared_lock=declared)
        with self.assertRaisesRegex(fb.PlanError, pattern):
            fb.validate_step(s, read_brief=read_brief)

    def test_controls_are_rejected_with_their_message(self):
        self.rejected(LOCKW + UV_M + ["tools/f16_check.py", "--run"], "self-locking tool f16_check.py")
        self.rejected(["build/release/phosphor", "--scene", "procedural"], "phosphor needs the gpu_lock wrapper")
        self.rejected(LOCKW + ["python3", "-I", "tools/f16_gates.py", "--ticket", "44c"], "f16_gates.py is never wrapped")
        self.rejected(["python3", "-I", "tools/f16_gates.py", "--ticket", "43", "--only", "43-RUN"], "raw-flock tool f16_corpus.py",
                      read_brief=self.fake_read(["python3", "-I", "tools/f16_corpus.py", "--run"], "43-RUN"))
        self.rejected(["python3", "-I", "tools/unknown_tool.py"], "no lock class for unknown_tool.py")
        self.rejected(["zsh", "-c", "python3 -I tools/f16_check.py --run"], "declared lock none", declared="none")
        self.rejected(["zsh", "-c", "jq -e .pass x.json"], "needs a declared lock")

    def test_zsh_c_declared_none_is_accepted(self):
        s = fb.Step(id="9.9", row=9, name="jq", argv=["zsh", "-c", "jq -e .pass x.json"], declared_lock="none")
        self.assertEqual(fb.validate_step(s), "none")

    def test_zsh_c_scan_reads_phosphor_as_a_command_not_as_a_path(self):
        ok = fb.Step(id="9.9", row=9, name="corpus", argv=["zsh", "-c", "for c in c0 c1; do python3 -I tools/f16_corpus.py --run --binary build/release/phosphor; done"],
                     declared_lock="self")
        self.assertEqual(fb.validate_step(ok), "self")
        self.rejected(["zsh", "-c", "mkdir -p x; build/release/phosphor --scene procedural"], "declared lock self but the string names gpu_lock", declared="self")
        self.rejected(["zsh", "-c", "env A=1 leaks --atExit -- x"], "declared lock none", declared="none")

    def test_gates_without_a_raw_flock_tool_are_accepted(self):
        s = fb.Step(id="9.9", row=9, name="gates", argv=["python3", "-I", "tools/f16_gates.py", "--ticket", "44c", "--only", "G"])
        self.assertEqual(fb.validate_step(s, read_brief=self.fake_read(["python3", "-I", "tools/f16_check.py", "--run"])), "self")

    def test_raw_flock_constant_names_the_fourteen_tools(self):
        self.assertEqual(len(fb.RAW_FLOCK_TOOLS), 14)
        self.assertIn("tools/f15_transport_check.py", fb.RAW_FLOCK_TOOLS)
        self.assertNotIn("tools/f16_check.py", fb.RAW_FLOCK_TOOLS)


# --- T4 -----------------------------------------------------------------------------------------------------------------------------
class ExecutorTests(TmpCase):
    def test_records_continue_stop_and_verdicts(self):
        runner = FakeRunner({"s1": (0, "fine\n"), "s2": (1, "bad\n"), "s3": (0, "fine\n"), "s4": (0, "WARN oops here\n"),
                             "s5": (0, "fine\n"), "s6": (1, "bad\n"), "s7": (0, "never\n")})
        plan = [step("1.1", "s1"), step("1.2", "s2"), step("1.3", "s3", reject_regex="oops"), step("1.4", "s4", reject_regex="oops"),
                step("1.5", "s5", owner="W10-R5"), step("1.6", "s6", fatal=True), step("1.7", "s7")]
        code = self.battery(runner).execute(plan)
        lines = parse_steps(self.out)
        self.assertTrue(all(STEPS_LINE.match(line) for line in lines), lines)
        verdicts = [line.split()[8] for line in lines]
        self.assertEqual(verdicts, ["PASS", "FAIL", "PASS", "FAIL", "OPEN-OWNER", "FAIL"])
        self.assertNotIn("1.7", " ".join(lines))
        self.assertEqual(code, 1)
        self.assertEqual(len(runner.calls), 6)

    def test_busy_rules_per_tool(self):
        def run(argv_tool, code, text):
            runner = FakeRunner({"b": (code, text)})
            plan = [fb.Step(id="1.1", row=1, name="n", argv=["python3", "-I", argv_tool, "b"]), step("1.2", "later")]
            out = self.dir / f"o-{len(list(self.dir.glob('o-*')))}"
            fb.Battery(fb.Context(out, REPO, self.empty_manifest), runner=runner, query=FakeQuery(), clock=lambda: datetime(2026, 12, 2, 1, 2, 3)).execute(plan)
            return parse_steps(out)

        lines = run("tools/f15_permutations.py", 3, BUSY_TEXT)
        self.assertEqual([line.split()[8] for line in lines], ["BUSY"])  # busy stops the invocation: no later line
        lines = run("tools/f15_reactive_check.py", 4, BUSY_TEXT)
        self.assertEqual(lines[0].split()[8], "FAIL")  # its 4 is "capture failed"
        lines = run("tools/f13_f14_check.py", 1, "RuntimeError: another cooperating Phosphor GPU verification owns the lock")
        self.assertEqual(lines[0].split()[8], "BUSY")
        lines = run("tools/f13_f14_check.py", 1, "some other failure")
        self.assertEqual(lines[0].split()[8], "FAIL")

    def test_busy_rule_table(self):
        self.assertTrue(fb.is_busy(["python3", "-I", "tools/f15_permutations.py", "equivalence"], 3, BUSY_TEXT))
        self.assertFalse(fb.is_busy(["python3", "-I", "tools/f15_reactive_check.py"], 4, BUSY_TEXT))
        self.assertTrue(fb.is_busy(UV_U + ["tools/f16_check.py", "--run"], 4, BUSY_TEXT))
        self.assertFalse(fb.is_busy(UV_U + ["tools/f16_check.py", "--run"], 4, "no busy text"))
        self.assertEqual(fb.BUSY_RULES["f15_clip_check.py"], 3)

    def test_expect_exit_list_and_regex(self):
        runner = FakeRunner({"r": (8, "ok line\n"), "q": (8, "other\n")})
        plan = [step("1.1", "r", expect_exit=(0, 8), expect_regex=r"^ok line$"), step("1.2", "q", expect_exit=(0, 8), expect_regex=r"^ok line$")]
        self.battery(runner).execute(plan)
        self.assertEqual([line.split()[8] for line in parse_steps(self.out)], ["PASS", "FAIL"])

    def test_folders_logs_and_new_runs(self):
        runner = FakeRunner({"m": (0, "hello\n")})
        self.battery(runner).execute([step("2.1", "m")])
        self.battery(runner).execute([step("2.1", "m")])
        self.assertTrue((self.out / "rows/02/2.1/r1").is_dir() and (self.out / "rows/02/2.1/r2").is_dir())
        self.assertEqual((self.out / "rows/02/2.1.r2.log").read_text(), "hello\n")
        self.assertEqual(runner.calls[0]["cwd"], str(self.out / "root"))
        self.assertTrue(parse_steps(self.out)[1].split()[4] == "2.1" and parse_steps(self.out)[1].split()[5] == "r2")

    def test_step_of_without_a_pass_run_fails_the_reading_step(self):
        s = fb.Step(id="3.1", row=3, name="reader", argv=["python3", "-I", "tools/x.py", "{STEP of 3.0}/f"])
        runner = FakeRunner()
        self.battery(runner).execute([s])
        self.assertEqual(parse_steps(self.out)[0].split()[8], "FAIL")
        self.assertEqual(runner.calls, [])
        self.assertIn("no PASS run of 3.0", fb.step_log(self.out, "3.1", 1).read_text())

    def test_manual_steps_are_recorded_not_run(self):
        runner = FakeRunner()
        self.battery(runner).execute([fb.Step(id="4.1", row=4, name="by hand", kind="manual")])
        self.assertEqual(parse_steps(self.out)[0].split()[8], "MANUAL")
        self.assertEqual(runner.calls, [])


# --- T5 -----------------------------------------------------------------------------------------------------------------------------
class HashesResumeCodePaths(TmpCase):
    def test_binary_sha256_format_and_resume(self):
        paths = []
        for n, data in (("phosphor", b"one"), ("phosphor.metallib", b"two"), ("phosphor-archive.metallib", b"three")):
            p = self.dir / n
            p.write_bytes(data)
            paths.append(p)
        fb.write_binary_sha256(self.out, paths)
        lines = (self.out / "binary.sha256").read_text().splitlines()
        self.assertEqual(len(lines), 3)
        for line, p, data in zip(lines, paths, (b"one", b"two", b"three")):
            self.assertRegex(line, r"^[0-9a-f]{64}  /.+$")
            self.assertEqual(line, f"{hashlib.sha256(data).hexdigest()}  {os.path.realpath(p)}")
        self.assertIsNone(fb.check_resume(self.out))
        paths[1].write_bytes(b"changed")
        with self.assertRaises(fb.UsageError) as caught:
            fb.check_resume(self.out)
        self.assertIn(f"binary changed since row 1: {os.path.realpath(paths[1])}", str(caught.exception))

    def test_run_from_row_with_a_changed_file_exits_2(self):
        p = self.dir / "phosphor"
        p.write_bytes(b"one")
        fb.write_binary_sha256(self.out, [p])
        p.write_bytes(b"two")
        code, _, err = run_main(["run", str(self.out), "--repo", str(REPO), "--manifest", str(self.empty_manifest), "--from", "7"])
        self.assertEqual(code, 2)
        self.assertIn(os.path.realpath(p), err)

    def test_resume_line_precedes_the_rows(self):
        runner = FakeRunner()
        self.battery(runner).execute([step("7.1", "m")], resume_from=7)
        lines = parse_steps(self.out)
        self.assertRegex(lines[0], r"^\d\d:\d\d:\d\d resume from row 7$")
        self.assertRegex(lines[1], r"^\d\d:\d\d:\d\d row 7 step 7\.1 r1 exit 0 PASS ")

    def test_code_path_rule(self):
        self.out.mkdir()
        (self.out / "head.txt").write_text(SHA + "\n")
        head = "b" * 40   # HEAD moved past head.txt
        code, _, err = run_main(self.plan_args(), query=FakeQuery(head=head, diff=".scratch/f16/x.md\n"))
        self.assertEqual(code, 0, err)
        code, _, err = run_main(self.plan_args(), query=FakeQuery(head=head, diff="docs/x.md\ntools/f16_battery/a.json\n"))
        self.assertEqual(code, 0, err)
        # closure round (binary identity): a Python / shell tool change is binary-neutral, the plan logs it as step 0.8
        code, out, err = run_main(self.plan_args(), query=FakeQuery(head=head, diff="tools/f16_battery.py\ntools/f16_check.py\n"))
        self.assertEqual(code, 0, err)
        self.assertTrue(any(line.startswith("0.8 ") and "tree-delta" in line for line in out.splitlines()), out)
        for relevant in ("src/app/engine.cpp", "tools/variant_gen/main.cpp", "tests/test_procedural.cpp", "tools/soc_model/CMakeLists.txt",
                         "CMakeLists.txt", "shaders/forward.metal"):
            code, _, err = run_main(self.plan_args(), query=FakeQuery(head=head, diff=f".scratch/f16/x.md\n{relevant}\n"))
            self.assertEqual(code, 2, relevant)
            self.assertIn(relevant, err)
            self.assertNotIn(".scratch/f16/x.md", err)


# --- T6 -----------------------------------------------------------------------------------------------------------------------------
SIX = ["combo-all-lobes-sun", "subsurface-volumetric-sun", "layers-patch", "transmission-glass-behind-glass", "transmissive-shadow-pane-sun@rt",
       "texture-coat-sun"]


def f15_doc(rows, status="RED"):
    return {"status": status, "scenarios": [{"scenario": n, "gates_pass": g, "expectation_met": m, "discriminating": d, "pending": p}
                                            for n, g, m, d, p in rows]}


BASE_ROWS = [("s-a", True, True, True, None), ("aniso-narrow-sun", False, False, True, None), ("combo-all-lobes-env", False, False, True, None)]


class SelfTestTests(TmpCase):
    def inputs(self, pfm_same=False, swapped_same=False):
        root = self.dir / "inputs"
        (root / "reference-f16-base").mkdir(parents=True)
        (root / "reference-f16-base/bench1.png").write_bytes(b"png-one")
        (root / "reference-f16-base/bench2.png").write_bytes(b"png-two")
        exact = root / "f16-baseline/exact"
        exact.mkdir(parents=True)
        (exact / "sponza-d2.pfm").write_bytes(b"pfm-one")
        (exact / "grid-sky.pfm").write_bytes(b"pfm-one" if pfm_same else b"pfm-two")
        f15 = root / "f16-baseline/f15-check"
        f15.mkdir(parents=True)
        (f15 / "results.json").write_text(json.dumps(f15_doc([("base-grid-sun", True, True, True, None), ("other", True, True, True, None)])))
        a9 = root / "f16-baseline/apple9-f15"
        a9.mkdir(parents=True)
        steps = ["fa22a3594e2f28dc /x/phosphor", "14:48:08 sync=1"]
        for s in SIX:
            data = f"png-{s}".encode()
            for fam in ("native", "apple9"):
                (a9 / f"{s}-{fam}.png").write_bytes(data)
                (a9 / f"{s}-{fam}.log").write_text("log\n")
                (a9 / f"{s}-{fam}.json").write_text(json.dumps({"pipelines": {"measured": {"fallbackDraws": 0}},
                                                                "hardware": {"effective_capabilities": "apple9" if fam == "apple9" else "apple10"}}))
                steps.append(f"14:48:14 {s} {fam} (sv=1) exit 0 fallbackDraws 0 validation 0 effective ")
            steps.append(f"  {s} native vs apple9 (pipeline-sync 1):0 px differ, max delta 0")
        steps.append("14:48:46 done")
        (a9 / "steps.txt").write_text("\n".join(steps) + "\n")
        if swapped_same:
            (a9 / "texture-coat-sun-apple9.png").write_bytes(b"png-combo-all-lobes-sun")
        return root

    def image_query(self, text="5 of 100 pixels differ (tolerance 0), max delta 3, PSNR 40.00 dB", code=1):
        def answer(argv):
            return (code, text + "\n") if argv and argv[0] == "/fake/image_diff" else (0, "")
        return FakeQuery(extra=answer)

    def selftest(self, inputs, query=None, name="st"):
        return fb.battery_self_test(self.dir / name, inputs, "/fake/image_diff", repo=REPO, query=query or self.image_query())

    def test_all_six_detect(self):
        lines, ok = self.selftest(self.inputs())
        self.assertTrue(ok, lines)
        self.assertEqual(lines[:6], [f"battery-self-test: {n}: detected" for n in ("image_diff", "cmp", "f15-states", "green-on-red", "completeness", "apple9")])
        self.assertEqual(lines[-1], "battery-self-test: 6 of 6 comparators detected their difference")

    def test_the_image_diff_runs_on_bench1_and_bench2(self):
        query = self.image_query()
        inputs = self.inputs()
        self.selftest(inputs, query)
        calls = [c for c in query.calls if c[0] == "/fake/image_diff"]
        self.assertEqual(calls, [["/fake/image_diff", str(inputs / "reference-f16-base/bench1.png"), str(inputs / "reference-f16-base/bench2.png")]])

    def not_detected(self, name, **kw):
        query = kw.pop("query", None)
        lines, ok = self.selftest(self.inputs(**kw), query)
        self.assertFalse(ok)
        self.assertIn(f"battery-self-test: comparator {name} did not detect a difference", lines)
        self.assertNotIn("battery-self-test: 6 of 6 comparators detected their difference", lines)

    def test_image_diff_that_sees_nothing(self):
        self.not_detected("image_diff", query=self.image_query("0 of 100 pixels differ (tolerance 0), max delta 0, PSNR inf dB", 0))

    def test_cmp_that_sees_nothing(self):
        self.not_detected("cmp", pfm_same=True)

    def test_apple9_that_sees_nothing(self):
        self.not_detected("apple9", swapped_same=True)

    def test_green_on_red_runs_the_real_registry_file(self):
        lines, ok = self.selftest(self.inputs())
        self.assertIn("battery-self-test: green-on-red: detected", lines)
        out, err = io.StringIO(), io.StringIO()
        keys = self.dir / "keys04"
        keys.mkdir()
        (keys / "04.py").symlink_to(REPO / "tools/f16_keys/04.py")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = f16_check.main(["--evaluate", "--expect", "green", "--keys-dir", str(keys), "--out", str(self.dir / "red"), "--only", "oit-planes-4"])
        self.assertEqual(code, 1)

    def test_apple9_names_exactly_the_swapped_scenario(self):
        inputs = self.inputs()
        copy = self.dir / "copy"
        copy.mkdir()
        base = inputs / "f16-baseline/apple9-f15"
        for f in base.iterdir():
            (copy / f.name).symlink_to(f)
        (copy / "combo-all-lobes-sun-apple9.png").unlink()
        (copy / "combo-all-lobes-sun-apple9.png").symlink_to(base / "texture-coat-sun-apple9.png")
        self.assertEqual(fb.apple9_f15(copy, base).names(), ["combo-all-lobes-sun"])
        self.assertEqual(fb.apple9_f15(base, base).names(), [])

    def test_apple9_checks_the_json_and_the_step_lines(self):
        inputs = self.inputs()
        base = inputs / "f16-baseline/apple9-f15"
        bad = self.dir / "bad"
        bad.mkdir()
        for f in base.iterdir():
            (bad / f.name).write_bytes(f.read_bytes())
        doc = json.loads((bad / "layers-patch-apple9.json").read_text())
        doc["pipelines"]["measured"]["fallbackDraws"] = 3
        (bad / "layers-patch-apple9.json").write_text(json.dumps(doc))
        doc = json.loads((bad / "texture-coat-sun-apple9.json").read_text())
        doc["hardware"]["effective_capabilities"] = "apple10"
        (bad / "texture-coat-sun-apple9.json").write_text(json.dumps(doc))
        text = (bad / "steps.txt").read_text().replace("combo-all-lobes-sun apple9 (sv=1) exit 0 fallbackDraws 0 validation 0",
                                                       "combo-all-lobes-sun apple9 (sv=1) exit 0 fallbackDraws 0 validation 2")
        text = text.replace("subsurface-volumetric-sun native vs apple9 (pipeline-sync 1):0 px", "subsurface-volumetric-sun native vs apple9 (pipeline-sync 1):17 px")
        (bad / "steps.txt").write_text(text)
        names = fb.apple9_f15(bad, base).names()
        for expected in ("layers-patch", "texture-coat-sun", "combo-all-lobes-sun", "subsurface-volumetric-sun"):
            self.assertIn(expected, names)


# --- T7 / T8 --------------------------------------------------------------------------------------------------------------------------
class F15StatesTests(TmpCase):
    def test_equal_documents(self):
        doc = f15_doc(BASE_ROWS)
        self.assertEqual(fb.f15_states(doc, copy.deepcopy(doc)).names(), [])

    def test_flipped_gate_names_the_scenario(self):
        base = f15_doc(BASE_ROWS)
        cand = copy.deepcopy(base)
        cand["scenarios"][0]["gates_pass"] = False
        self.assertEqual(fb.f15_states(base, cand).names(), ["s-a"])

    def test_scenario_on_one_side_only(self):
        base = f15_doc(BASE_ROWS)
        cand = copy.deepcopy(base)
        cand["scenarios"].append({"scenario": "extra", "gates_pass": True, "expectation_met": True, "discriminating": True, "pending": None})
        self.assertEqual(fb.f15_states(base, cand).names(), ["extra"])

    def test_key_added_by_an_f16_ticket(self):
        # Battery triage 2026-12-02: a declared F16 key is accepted on the candidate side only when green and discriminating.
        base = f15_doc(BASE_ROWS)
        cand = copy.deepcopy(base)
        cand["scenarios"].append({"scenario": "new-key", "gates_pass": True, "expectation_met": True, "discriminating": True, "pending": None})
        found = fb.f15_states(base, cand, added={"new-key": "18a1"})
        self.assertEqual(found.names(), [])
        self.assertTrue(any("new-key" in n for n in found.notes))
        # Controls: the same key not green; not discriminating; undeclared; present in the baseline only.
        for field, value in (("gates_pass", False), ("discriminating", False), ("pending", "PAR-x")):
            bad = copy.deepcopy(cand)
            bad["scenarios"][-1][field] = value
            self.assertEqual(fb.f15_states(base, bad, added={"new-key": "18a1"}).names(), ["new-key"], field)
        self.assertEqual(fb.f15_states(base, cand, added={}).names(), ["new-key"])
        self.assertEqual(fb.f15_states(cand, base, added={"new-key": "18a1"}).names(), ["new-key"])
        self.assertEqual(set(fb.F16_ADDED_F15_KEYS), {"coverage-shadow-panes-sun@rt", "coverage-shadow-panes-sun@csm"})

    def test_pfm_difference_and_accepted_change(self):
        doc = f15_doc(BASE_ROWS)
        bdir, cdir = self.dir / "b", self.dir / "c"
        for d, data in ((bdir, b"one"), (cdir, b"two")):
            for n in ("s-a", "aniso-narrow-sun"):
                (d / n).mkdir(parents=True)
                (d / n / "engine.pfm").write_bytes(data if n == "s-a" else b"same")
        found = fb.f15_states(doc, copy.deepcopy(doc), baseline_dir=bdir, candidate_dir=cdir)
        self.assertEqual(found.names(), ["s-a"])
        self.assertIn("engine.pfm", str(found.problems[0]))
        accepted = fb.f15_states(doc, copy.deepcopy(doc), baseline_dir=bdir, candidate_dir=cdir, accepted={"s-a": "44a"})
        self.assertEqual(accepted.names(), [])

    def test_third_red_scenario_and_status(self):
        rows = BASE_ROWS + [("s-b", True, False, True, None)]
        base, cand = f15_doc(rows), f15_doc(rows)
        self.assertEqual(fb.f15_states(base, cand).names(), ["s-b"])
        cand = f15_doc(BASE_ROWS, status="GREEN")
        self.assertTrue(fb.f15_states(f15_doc(BASE_ROWS), cand).problems)
        self.assertEqual(fb.f15_states(base, copy.deepcopy(base), expected_red=None).names(), [])


def f13_doc(names=("c1", "c2", "c3")):
    return {"state": "EXECUTED_CHECKS_ONLY", "functional_passed": True, "corpus_complete": False,
            "results": [{"name": n, "state": "EXECUTED", "gating_passed": True, "functional_passed": True, "independent_reference_pending": False,
                         "errors": []} for n in names]}


class F13StatesTests(TmpCase):
    def test_equal(self):
        self.assertEqual(fb.f13_states(f13_doc(), f13_doc()).names(), [])

    def test_state_changed(self):
        cand = f13_doc()
        cand["results"][1]["state"] = "FAILURE"
        self.assertEqual(fb.f13_states(f13_doc(), cand).names(), ["c2"])

    def test_error_added(self):
        cand = f13_doc()
        cand["results"][2]["errors"].append("boom")
        self.assertEqual(fb.f13_states(f13_doc(), cand).names(), ["c3"])

    def test_top_level_and_missing_case(self):
        cand = f13_doc(("c1", "c2"))
        cand["corpus_complete"] = True
        names = fb.f13_states(f13_doc(), cand).names()
        self.assertIn("c3", names)
        self.assertEqual(len(names), 2)


# --- T9 -----------------------------------------------------------------------------------------------------------------------------
class RegistrationTests(TmpCase):
    def repo(self):
        for n in ("a", "b", "build", "writer_audit"):
            p = self.dir / "repo/tools" / f"test_f16_{n}.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("# test\n")
        return self.dir / "repo"

    def ctest(self, skip=()):
        tests = [{"name": f"t_{n}", "command": ["/usr/bin/python3", "-I", f"/r/tools/test_f16_{n}.py"]} for n in ("a", "b") if n not in skip]
        tests.append({"name": "phosphor_tests", "command": ["/x/phosphor_tests"]})
        return {"tests": tests}

    COMPILE = [{"file": "/r/tests/test_f16_layouts.cpp"}, {"file": "/r/tests/test_decal_scene.cpp"}, {"file": "/r/tests/test_decal_math.cpp"}]

    def test_every_registered_means_no_problem_and_the_exclusions_are_printed(self):
        found = fb.registration(self.ctest(), self.COMPILE, self.repo())
        self.assertEqual(found.names(), [])
        notes = "\n".join(found.notes)
        self.assertIn("tools/test_f16_build.py", notes)
        self.assertIn("tools/test_f16_writer_audit.py", notes)

    def test_a_dropped_file(self):
        found = fb.registration(self.ctest(skip=("b",)), self.COMPILE, self.repo())
        self.assertEqual(found.names(), ["tools/test_f16_b.py"])

    def test_missing_compile_entry_and_phosphor_tests(self):
        found = fb.registration(self.ctest(), [c for c in self.COMPILE if "decal_math" not in c["file"]], self.repo())
        self.assertEqual(found.names(), ["tests/test_decal_math.cpp"])
        ctest = self.ctest()
        ctest["tests"] = [t for t in ctest["tests"] if t["name"] != "phosphor_tests"]
        self.assertEqual(fb.registration(ctest, self.COMPILE, self.repo()).names(), ["phosphor_tests"])

    def test_the_twelve_named_files_are_reported_by_name(self):
        repo = self.repo()
        (repo / "tools/test_f16_band.py").write_text("# test\n")
        ctest = self.ctest()
        ctest["tests"].append({"name": "t_band", "command": ["/usr/bin/python3", "-I", "/r/tools/test_f16_band.py"]})
        notes = "\n".join(fb.registration(ctest, self.COMPILE, repo).notes)
        self.assertIn("test_f16_band", notes)


# --- T10 ----------------------------------------------------------------------------------------------------------------------------
def entry(key, gate_id, state="active", passed=True, controls=None, gated=True, met=True, owner="o"):
    return {"key": key, "gate": gate_id, "kind": "k", "state": state, "owner": owner, "gated": gated, "result": {"pass": passed},
            "controls": {c: {"fails_gate": f} for c, f in (controls or {}).items()}, "expectation": {"met": met}}


def spec(gate_id, controls=(), kind="oit-blend", gated=True, scene="s", **extra):
    return dict({"gate": gate_id, "kind": kind, "owner": "o", "threshold": None, "controls": list(controls), "scene": scene, "gated": gated}, **extra)


def synth_registry(keys, activated=None, retired=()):
    reg = f16_check.Registry()
    reg.keys = keys
    reg.activated = set(keys if activated is None else activated)
    reg.retired = set(retired)
    return reg


IDS3 = ("G1", "DEC-8", "DEC-3")


class CompletenessTests(TmpCase):
    def registry(self):
        return synth_registry({"k1": spec("G1", ["c1"]), "k8": spec("DEC-8", ["attach"]), "k3": spec("DEC-3", ["identity"])})

    def entries(self):
        return [entry("k1", "G1", controls={"c1": True}), entry("k8", "DEC-8", controls={"attach": True}),
                entry("k3", "DEC-3", controls={"identity": True})]

    def run_c(self, entries=None, reg=None, variant_docs=(), exclusions=None, required=None):
        docs = [{"variant": None, "entries": self.entries() if entries is None else entries}, *variant_docs]
        return fb.completeness(reg or self.registry(), docs, exclusions or {}, {"DEC-8": {"controls": ("attach",)}} if required is None else required,
                               gate_ids=IDS3, derived=())

    def test_all_green(self):
        self.assertEqual(self.run_c().names(), [])

    def test_gate_whose_keys_are_all_excluded_is_judged_elsewhere(self):
        entries = [e for e in self.entries() if e["key"] != "k1"]
        self.assertIn("G1", self.run_c(entries).names())                                   # no entry, no exclusion: named
        found = self.run_c(entries, exclusions={"k1": "one judging entry per key: 46c.X judges it"})
        self.assertNotIn("G1", found.names())
        self.assertTrue(any(n.startswith("G1: every gated key is excluded") for n in found.notes))
        reg = synth_registry({"k1": spec("G1", ["c1"]), "k1b": spec("G1", ["c1"]), "k8": spec("DEC-8", ["attach"]), "k3": spec("DEC-3", ["identity"])})
        partial = self.run_c(entries, reg=reg, exclusions={"k1": "judged elsewhere"})  # one live key of G1 is not excluded: named
        self.assertIn("G1", partial.names())

    def test_gated_pending_key_names_key_and_owner(self):
        entries = self.entries()
        entries[0] = entry("k1", "G1", state="pending", passed=False, controls={"c1": True}, owner="30b", met=False)
        found = self.run_c(entries)
        self.assertIn("k1", found.names())
        self.assertTrue(any("30b" in str(p) for p in found.problems))

    def test_gated_false_pending_is_listed_only(self):
        reg = self.registry()
        reg.keys["kp"] = spec("G1", gated=False)
        reg.activated.discard("kp")
        entries = self.entries() + [entry("kp", "G1", state="pending", passed=False, gated=False, owner="19b")]
        found = self.run_c(entries, reg)
        self.assertEqual(found.names(), [])
        self.assertIn("kp", " ".join(map(str, found.data["listed"])))

    def test_an_id_without_a_passing_gated_entry(self):
        entries = self.entries()
        entries[0] = entry("k1", "G1", passed=False, controls={"c1": True}, met=False)
        names = self.run_c(entries).names()
        self.assertIn("G1", names)

    def test_a_control_that_does_not_fail(self):
        entries = self.entries()
        entries[0] = entry("k1", "G1", controls={"c1": False})
        found = self.run_c(entries)
        self.assertTrue(any("G1" in str(p) and "c1" in str(p) for p in found.problems))

    def test_dec8_without_attach(self):
        entries = self.entries()
        entries[1] = entry("k8", "DEC-8", controls={"other": True})
        found = self.run_c(entries)
        self.assertTrue(any("DEC-8" in str(p) and "attach" in str(p) for p in found.problems))

    def test_an_id_without_a_control(self):
        entries = self.entries()
        entries[2] = entry("k3", "DEC-3", controls={})
        self.assertIn("DEC-3", self.run_c(entries).names())

    def test_a_key_without_an_entry_and_its_exclusion(self):
        entries = self.entries()[:2]
        self.assertIn("k3", self.run_c(entries).names())
        found = self.run_c(entries, exclusions={"k3": "owner accepted"})
        self.assertNotIn("k3", found.names())
        self.assertTrue(any("owner accepted" in n for n in found.notes))

    def test_expectation_not_met(self):
        entries = self.entries()
        entries[0] = entry("k1", "G1", controls={"c1": True}, met=False)
        self.assertIn("k1", self.run_c(entries).names())

    def test_rigless_script_covered_by_a_rig_entry(self):
        reg = self.registry()
        reg.keys["scr"] = spec("G1", ["c1"], kind="script", scene=None)
        base = self.entries()
        self.assertIn("scr", self.run_c(base, reg).names())
        with_rig = base + [entry("scr/rig=r1", "G1", controls={"c1": True})]
        self.assertEqual(self.run_c(with_rig, reg).names(), [])

    def test_variant_only_key_needs_a_variant_document_entry(self):
        reg = self.registry()
        reg.keys["ovf"] = spec("G1", ["c1"], kind="ovf-pair")
        plain = self.entries() + [entry("ovf", "G1", controls={"c1": True})]
        self.assertIn("ovf", self.run_c(plain, reg).names())
        variant = {"variant": "overflow", "entries": [entry("ovf", "G1", controls={"c1": True})]}
        self.assertEqual(self.run_c(self.entries(), reg, variant_docs=[variant]).names(), [])

    def real_documents(self, reg, drop_gate=None):
        plain, variant = [], []
        for name, s in reg.keys.items():
            if name in reg.retired or (drop_gate and s["gate"] == drop_gate):
                continue
            e = {"key": name, "gate": s["gate"], "kind": s["kind"], "state": "active", "owner": s["owner"], "gated": s["gated"],
                 "result": {"pass": True}, "controls": {c: {"fails_gate": True} for c in s["controls"]}, "expectation": {"met": True}}
            if fb.rigless_script(s, name):
                continue
            (variant if fb.variant_only(s, name) else plain).append(e)
        for name in fb.DEFAULT_DERIVED_RIG_KEYS:
            base = reg.keys[name.split("/rig=")[0]]
            if not (drop_gate and base["gate"] == drop_gate):
                plain.append({"key": name, "gate": base["gate"], "kind": "script", "state": "active", "owner": base["owner"], "gated": base["gated"],
                              "result": {"pass": True}, "controls": {c: {"fails_gate": True} for c in base["controls"]}, "expectation": {"met": True}})
        return [{"variant": None, "entries": plain}, {"variant": "overflow", "entries": variant}]

    def test_real_registry_names_pyr1_only_when_its_entries_are_removed(self):
        reg = f16_check.load_registry(REPO / "tools/f16_keys")
        kept = fb.completeness(reg, self.real_documents(reg), {}, None)
        self.assertFalse(any("PYR-1" in str(p) for p in kept.problems), [str(p) for p in kept.problems if "PYR-1" in str(p)])
        dropped = fb.completeness(reg, self.real_documents(reg, "PYR-1"), {}, None)
        self.assertTrue(any("PYR-1" in str(p) for p in dropped.problems))


# --- T11 ----------------------------------------------------------------------------------------------------------------------------
class AllocationsTests(TmpCase):
    def report(self, rel, alloc):
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"gpu_allocations": alloc}))
        return p

    def test_classes_and_failures(self):
        out, check, base = self.dir / "O", self.dir / "O/f16-check/a1", self.dir / "base"
        reports = {
            "pass": self.report("O/rows/10/10.1/r1/report.json", 0),
            "eq": self.report("O/rows/08/8.1/r1/f15-check/s1/report.json", 12),
            "hi": self.report("O/rows/08/8.1/r1/f15-check/s2/report.json", 15),
            "r9": self.report("O/rows/09/9.1/r1/f13-f14/c1/renderer.json", 70),
            "r11": self.report("O/rows/11/11.1/r1/x-apple9.json", 90),
            "clip": self.report("O/f16-check/a1/clip-decal/report.json", 80),
            "z": self.report("O/f16-check/a1/key-a/report.json", 20),
            "nz": self.report("O/f16-check/a1/key-b/report.json", 20),
            "miss": self.report("O/f16-check/a1/key-c/report.json", 20),
            "f15": self.report("O/rows/12/12.1/r1/foo/report.json", 30),
            "f15b": self.report("O/rows/12/12.1/r1/bar/report.json", 30),
            # closure attempt 7 (WP EXCL): a --family apple9 key folder lives in family-apple9/ and keeps its O7 lookup
            "fam": self.report("O/f16-check/a1/family-apple9/key-a@apple9/report.json", 20),
        }
        self.report("base/f15-check/s1/report.json", 12)
        self.report("base/f15-check/s2/report.json", 12)
        self.report("base/f13-f14/c1/renderer.json", 61)
        self.report("base/apple9-f15/x-apple9.json", 90)
        # WP EXCL (owner method 1): every non-zero report takes an O7 verdict (its twin's, by absolute path) or is O7-MISSING unless
        # rows.json o7_listed names it; NO-TWIN-F15, CLIP, TWIN-EQUAL and TWIN-LOWER no longer pass unjudged
        window = ("O7-WINDOW", "first-use window frames 0-1: 2 (A, B)")
        paths = {str(reports["eq"]): window, str(reports["hi"]): window, str(reports["r9"]): ("O7-ZERO", ""), str(reports["clip"]): window}
        listed = {"rows/12/12.1/r*/foo/report.json": "a fixture with no renderer command (test)"}
        found = fb.allocations(list(reports.values()), {"out": out, "check": check, "baseline": base}, {"key-a": 0, "key-b": 5}, paths, listed)
        classes = {e["path"]: e["class"] for e in found.data["entries"]}
        expected = {"pass": "PASS", "eq": "O7-WINDOW", "hi": "TWIN-HIGHER", "r9": "TWIN-HIGHER", "r11": "O7-MISSING", "clip": "O7-WINDOW",
                    "z": "O7-ZERO", "nz": "O7-NONZERO", "miss": "O7-MISSING", "f15": "O7-LISTED", "f15b": "O7-MISSING", "fam": "O7-ZERO"}
        self.assertEqual({k: classes[str(reports[k])] for k in expected}, expected)
        self.assertEqual(sorted(found.names()), sorted(str(reports[k]) for k in ("hi", "r9", "r11", "nz", "miss", "f15b")))
        self.assertEqual(found.data["counts"]["TWIN-HIGHER"], 2)
        self.assertNotIn("NO-TWIN-F15", found.data["counts"])
        self.assertIn("a fixture with no renderer command", next(e["detail"] for e in found.data["entries"] if e["path"] == str(reports["f15"])))


# --- T13 / T16 ------------------------------------------------------------------------------------------------------------------------
IDS = """0.1 0.2 0.4 0.6 0.7
1.1 1.2 1.3 1.4 1.5 1.6 1.7 1.9 1.10 1.11
2.1 2.2
3.1
4.1 4.2 4.3 4.4
5.1 5.2
6.1 6.2 6.3 6.4 6.5 6.6 6.7
7.1 7.2
8.1 8.2 8.pause
9.1 9.2 9.pause
10.1 10.2 10.3 10.4 10.5 10.6 10.7 10.8 10.9 10.10
11.1 11.2 11.3
12.1 12.2 12.3 12.4 12.5 12.6 12.7 12.8 12.9 12.10 12.11 12.12 12.13 12.14 12.15 12.16 12.17 12.18 12.19 12.20 12.pause
13.1 13.2 13.3 13.4
14.1 14.2
15.1
16.1 16.2 16.3 16.4 16.5 16.6
17.pre1 17.pre2 17.1 17.pause1 17.2 17.pause2 17.3 17.pause
18.pre0 18.1 18.2 18.R 18.C 18.pause
19.1 19.pause
20.1 20.2 20.3 20.pause
21.1 21.2 21.3 21.4
22.1 22.2 22.3
23.2 23.1 23.3
25.pre1 25.1 25.2 25.3
26.1 26.2""".split()


class PlanPurityAndSteps(TmpCase):
    def test_plan_is_pure_and_prints_the_anchor_lines(self):
        before = (self.out.exists(), (REPO / "build/f16-final").exists())
        code, text, err = run_main(self.plan_args())
        self.assertEqual(code, 0, err)
        self.assertEqual((self.out.exists(), (REPO / "build/f16-final").exists()), before)
        self.assertFalse(self.out.exists())
        lines = text.splitlines()
        self.assertIn(f"7.1 gpu_lock python3 -I {REPO}/tools/gpu_lock.py zsh tools/f16_exact.sh {self.out}/root/build/release {self.out}/rows/07/7.1/r1", lines)
        self.assertIn(f"# manifest: none at {self.empty_manifest} (A6a defaults)", lines)
        self.assertIn("# row 24 skipped: separate invocation (zsh tools/f16_battery.sh OUT --row 24)", lines)
        self.assertRegex(lines[-1], r"^planned: \d+ steps in rows [\d, -]+; manual 0; owner-open \d+; markers 0 \(\)$")

    def test_manifest_with_an_unreadable_file_is_refused(self):
        (self.empty_manifest / "x.json").write_text("{}")
        code, _, err = run_main(self.plan_args())
        self.assertEqual(code, 2)
        self.assertIn("manifest files present at", err)
        self.assertIn("x.json: schema None, expected 'phos.f16-battery-brief.v1'", err)

    def test_load_manifest_boundary(self):
        self.assertEqual(fb.load_manifest(self.dir / "absent"), fb.EMPTY_MANIFEST)
        self.assertEqual(fb.load_manifest(self.empty_manifest), fb.EMPTY_MANIFEST)
        for field in ("steps", "markers", "partition", "exclusions", "owner_answers", "accepted_changes"):
            self.assertFalse(getattr(fb.EMPTY_MANIFEST, field), field)

    def test_step_ids_match_the_brief(self):
        steps = self.plan_steps()
        self.assertEqual([s.id for s in steps], IDS)
        kinds = {s.id: s.kind for s in steps}
        for sid in ("17.1", "17.2", "17.3", "21.2"):
            self.assertEqual(kinds[sid], "gate-direct", sid)
        for sid in ("6.6", "6.7", "22.1", "22.2", "23.1", "23.2", "23.3"):
            self.assertIn(sid, kinds)
        self.assertEqual([s.id for s in self.plan_steps() if s.kind == "builtin"].count("23.1"), 1)

    def test_row_17_skips_a_gate_that_43_json_marks_superseded(self):
        # closure a7 (bat2): WP G43's 46c steps replace gates 43-RUN / 43-APPLE9 (17.1, 17.2); the merge marks them superseded in 43.json
        def row17(*coverage):
            plan = self.battery(manifest=fb.Manifest(coverage=tuple(coverage))).build_plan()
            return [i.id for i in plan if isinstance(i, fb.Step) and i.row == 17]

        both = (("43", "43-RUN", "superseded", "w"), ("43", "43-APPLE9", "superseded", "w"), ("43", "43-VALIDATE", "row", "w"))
        self.assertEqual(row17(*both), ["17.pre1", "17.pre2", "17.3", "17.pause"])
        self.assertEqual(row17(("43", "43-RUN", "superseded", "w")), ["17.pre1", "17.pre2", "17.2", "17.pause2", "17.3", "17.pause"])
        self.assertEqual(row17(("44", "43-RUN", "superseded", "w"), ("43", "43-RUN", "row", "w")),   # controls: another brief, another class
                         ["17.pre1", "17.pre2", "17.1", "17.pause1", "17.2", "17.pause2", "17.3", "17.pause"])

    def test_every_planned_command_has_a_valid_lock_class(self):
        for s in self.plan_steps():
            if s.kind == "command":
                self.assertIn(s.lock, ("none", "self", "gpu_lock", "heavy2"), s.id)

    def test_step_timeouts(self):
        by_id = {s.id: s for s in self.plan_steps()}
        self.assertEqual(by_id["8.1"].timeout, 21600)
        self.assertEqual(by_id["9.1"].timeout, 14400)
        self.assertEqual(by_id["18.1"].timeout, 28800)
        self.assertEqual(by_id["18.2"].timeout, 28800)
        self.assertEqual(by_id["2.1"].timeout, 7200)
        self.assertEqual(by_id["13.2"].timeout, 21600)  # battery triage 2026-12-03: the Mitsuba chess reference
        self.assertIn("/build/f16-chess-reference-cache", " ".join(by_id["13.2"].argv))
        self.assertIn("--reference-from", by_id["13.2"].argv)
        self.assertIn("KHRONOS_CORPUS_DIR={ROOT}/build/khronos-corpus", by_id["15.1"].argv)  # battery triage 2026-12-03

    def test_zsh_entry_text(self):
        text = (HERE / "f16_battery.sh").read_text()

        def entry_ok(t):
            lines = t.splitlines()
            return (lines[0] == "#!/bin/zsh" and 'exec caffeinate -dims python3 -I $ROOT/tools/f16_battery.py run "$@"' in lines
                    and "ROOT=${0:A:h:h}" in lines and "--plan" not in t)
        self.assertTrue(entry_ok(text))
        self.assertFalse(entry_ok(text.replace("caffeinate -dims ", "")))
        gset = gpu_process_watch.load_set()
        self.assertEqual(gpu_process_watch.match_process("zsh", "zsh tools/f16_battery.sh build/f16-final --from 7", gset), "script:f16_battery.sh")
        self.assertIsNone(gpu_process_watch.match_process("python3", "python3 -I tools/f16_battery.py plan build/x", gset))


# --- T17 ----------------------------------------------------------------------------------------------------------------------------
def selector_registry():
    keys = {
        "rigless": spec(None, kind="script", scene=None, script="tools/a.sh"),
        "withrig": spec(None, kind="script", scene=None, script="tools/a.sh", rig="r"),
        "ovf-pair-key": spec(None, kind="ovf-pair", scene="s-ovf"),
        "ovf-lit-key": spec(None, kind="ovf-lit", scene="s-lit", own_capture=False),
        "x@overflow": spec(None, kind="ras1-variant", scene="s-x"),
        "x@rt": spec(None, kind="ras1-variant", scene="s-x", extra=["--rt", "on"]),
        "d@overflow": spec(None, kind="ras6-dispersion", scene=None),
        "capon": spec(None, kind="oit-blend", scene="s-on", extra=["--rt", "on"]),
        "plain": spec(None, kind="oit-blend", scene="s-plain"),
        "clipk": spec(None, kind="blend-clip", scene="s-clip"),
        "sup": spec(None, kind="support", scene="s-sup"),
    }
    return synth_registry(keys)


class SelectorsTests(TmpCase):
    def test_rest_and_capture_rest(self):
        reg = selector_registry()
        self.assertEqual(fb.rest(reg), ["withrig", "x@rt", "capon", "plain", "clipk", "sup"])
        self.assertEqual(fb.capture_rest(reg), ["x@rt", "capon", "plain", "sup"])

    def test_backend_rest_and_its_selector(self):
        """WP EXCL decision 2: rows 19 / 22 never selected a script or self-check key.  The new selector adds them to capture_rest
        (minus the keys that force the family, and under validate minus the strip-all rigs of VALIDATION_STRIPPED: every f16_absence rig,
        the activation-gate rigs but matrix-overflow, the raster-toggle activation rig); capture-rest is unchanged."""
        reg = selector_registry()
        gate, toggle = "tools/f16_activation_gate.sh", "tools/f16_raster_toggle_check.sh"
        reg.keys.update({"strip": spec(None, kind="script", scene=None, script="tools/f16_absence.sh", rig="r"),
                         "ag-seq": spec(None, kind="script", scene=None, script=gate, rig="sequence"),
                         "ag-hitch": spec(None, kind="script", scene=None, script=gate, rig="hitch"),
                         "ag-ovf": spec(None, kind="script", scene=None, script=gate, rig="matrix-overflow"),
                         "rt-act": spec(None, kind="script", scene=None, script=toggle, rig="activation"),
                         "rt-def": spec(None, kind="script", scene=None, script=toggle, rig="deferral"),
                         "s@apple9": spec(None, kind="script", scene=None, script="tools/a.sh", rig="r"),
                         "sc": spec(None, kind="self-check", scene=None, self_check={"args": ["--x"], "line": "X"}),
                         "dead": spec(None, kind="script", scene=None, script="tools/a.sh", rig="r")})
        reg.activated = set(reg.keys) - {"dead"}
        backend = ["withrig", "strip", "ag-seq", "ag-hitch", "ag-ovf", "rt-act", "rt-def", "sc"]
        self.assertEqual(fb.backend_rest(reg), backend)
        self.assertEqual(fb.backend_rest(reg, validate=True), ["withrig", "ag-ovf", "rt-def", "sc"])
        self.assertEqual(fb.capture_rest(reg), ["x@rt", "capon", "plain", "sup"])
        partition = {"19": [fb.Invocation(step_id="19.1", only=[], family="apple9", selector=fb.BACKEND_SELECTOR)],
                     "22": [fb.Invocation(step_id="22.1", only=[], validate=True, selector=fb.BACKEND_SELECTOR)]}
        resolved = fb.resolve_partitions(reg, partition, {"22": {"plain": "excluded"}})
        self.assertEqual(resolved["19"][0].only, ["x@rt", "capon", "plain", "sup", *backend])
        plain, api, sv = resolved["22"]  # decision D1 (WP BAT): the RT part also runs shader-validated (`.sv`)
        self.assertEqual((plain.only, plain.validate), (["sup", "withrig", "ag-ovf", "rt-def", "sc"], True))  # backend keys run --validate
        self.assertEqual((api.only, api.api_only), (["x@rt", "capon"], True))
        self.assertEqual((sv.only, sv.shader_rt, sv.validate), (["x@rt", "capon"], True, True))

    def test_validation_stripped_rigs_match_the_backends(self):
        """WP EXCL (c) item 1: VALIDATION_STRIPPED is pinned to the backends.  f16_activation_gate keeps the API layer only in judge_overflow
        (debug_layer=True), f16_raster_toggle_check only in judge_deferral; every other handler's rig is listed, and every active registry
        key of the two scripts names a handled rig.  The environments strip both variables (absence: always; gate: API layer only)."""
        import f16_absence
        import f16_activation_gate as ag
        import f16_raster_toggle_check as rtc
        kept_gate = {rig for rig, handler in ag.HANDLERS.items() if handler == "judge_overflow"}
        self.assertEqual(kept_gate, {"matrix-overflow"})
        self.assertEqual(set(fb.VALIDATION_STRIPPED["tools/f16_activation_gate.sh"]), set(ag.HANDLERS) - kept_gate)
        kept_toggle = {rig for rig, handler in rtc.HANDLERS.items() if handler is rtc.judge_deferral}
        self.assertEqual(kept_toggle, {"deferral"})
        self.assertEqual(set(fb.VALIDATION_STRIPPED["tools/f16_raster_toggle_check.sh"]), set(rtc.HANDLERS) - kept_toggle)
        self.assertEqual(fb.VALIDATION_STRIPPED["tools/f16_absence.sh"], "*")
        layers = {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1"}
        with unittest.mock.patch.dict(os.environ, layers):
            self.assertFalse(set(layers) & set(f16_absence.environment()))
            self.assertFalse(set(layers) & set(ag.environment()))
            self.assertEqual({k: v for k, v in ag.environment(debug_layer=True).items() if k in layers}, {"MTL_DEBUG_LAYER": "1"})
        reg = f16_check.load_registry()
        handled = {"tools/f16_activation_gate.sh": set(ag.HANDLERS), "tools/f16_raster_toggle_check.sh": set(rtc.HANDLERS)}
        for name, s in reg.keys.items():
            if s.get("script") in handled and name not in reg.retired and f16_check.key_state(reg, name) == "active":
                self.assertIn(f16_check.script_rig(name, s), handled[s["script"]], name)

    def test_predicates(self):
        reg = selector_registry()
        self.assertTrue(fb.variant_only(reg.keys["ovf-pair-key"], "ovf-pair-key"))
        self.assertTrue(fb.variant_only(reg.keys["ovf-lit-key"], "ovf-lit-key"))
        self.assertTrue(fb.variant_only(reg.keys["x@overflow"], "x@overflow"))
        self.assertFalse(fb.variant_only(reg.keys["x@rt"], "x@rt"))
        self.assertTrue(fb.variant_only(reg.keys["d@overflow"], "d@overflow"))
        self.assertTrue(fb.rigless_script(reg.keys["rigless"], "rigless"))
        self.assertFalse(fb.rigless_script(reg.keys["withrig"], "withrig"))
        self.assertFalse(fb.rigless_script(reg.keys["rigless"], "rigless/rig=r1"))
        self.assertTrue(fb.rt_capture(reg.keys["capon"]))
        self.assertTrue(fb.rt_capture(reg.keys["x@rt"]))
        self.assertFalse(fb.rt_capture(reg.keys["plain"]))

    def test_default_partitions(self):
        reg = selector_registry()
        p = fb.default_partition(reg, derived=("rigless/rig=r1",))
        row18, row19, row22 = p["18"], p["19"], p["22"]
        self.assertEqual([i.step_id for i in row18], ["18.1", "18.2"])
        self.assertEqual(row18[0].only, ["withrig", "x@rt", "capon", "plain", "clipk", "sup", "rigless/rig=r1"])
        self.assertIsNone(row18[0].variant)
        self.assertEqual((row18[1].only, row18[1].variant), (["ovf-pair-key", "ovf-lit-key", "x@overflow", "d@overflow"], "overflow"))
        self.assertEqual((row19[0].step_id, row19[0].family, row19[0].only), ("19.1", "apple9", ["x@rt", "capon", "plain", "sup"]))
        self.assertEqual((row22[0].step_id, row22[0].validate, row22[0].only), ("22.1", True, ["plain", "sup"]))
        self.assertEqual((row22[1].step_id, row22[1].api_only, row22[1].only), ("22.2", True, ["x@rt", "capon"]))
        # decision D1 (closure round 2026-12-06): the RT capture keys again under API + shader validation
        self.assertEqual((row22[2].step_id, row22[2].shader_rt, row22[2].validate, row22[2].only), ("22.3", True, True, ["x@rt", "capon"]))

    def test_same_suffix_invocations_must_be_disjoint(self):
        reg = selector_registry()
        fb.check_partition(reg, [fb.Invocation(step_id="18.1", only=["plain"]), fb.Invocation(step_id="18.2", only=["sup"])])
        fb.check_partition(reg, [fb.Invocation(step_id="18.1", only=["plain"]), fb.Invocation(step_id="18.2", only=["plain"], variant="overflow")])
        with self.assertRaises(fb.PlanError) as caught:
            fb.check_partition(reg, [fb.Invocation(step_id="18.1", only=["plain", "sup"]), fb.Invocation(step_id="18.2", only=["sup"])])
        self.assertIn("sup", str(caught.exception))

    def test_real_plan_row18_has_the_nine_derived_keys_and_no_rigless_base(self):
        argv = self.argv_of("18.1")
        only = [argv[i + 1] for i, t in enumerate(argv) if t == "--only"]
        for derived in ("dec-overflow/rig=decal-footprint", "dec-overflow/rig=decal-attached", "dec-overflow-normal/rig=decal-normal-sphere"):
            self.assertIn(derived, only)
        for base in ("dec-overflow", "dec-overflow-textured", "dec-overflow-normal", "oit-planes-1@ovf"):
            self.assertNotIn(base, only)
        self.assertIn("--expect", argv)
        self.assertEqual(argv[argv.index("--expect") + 1], "green")
        self.assertEqual(argv[argv.index("--out") + 1], f"{self.out}/f16-check/a1")
        variant_argv = self.argv_of("18.2")
        self.assertIn("--variant", variant_argv)
        self.assertIn("oit-planes-1@ovf", [variant_argv[i + 1] for i, t in enumerate(variant_argv) if t == "--only"])


# --- T18 ----------------------------------------------------------------------------------------------------------------------------
class DirectGateTests(TmpCase):
    BRIEF = {"ticket": "43", "gates": [{"id": "G", "cmd": ["g"], "expect_exit": 0, "expect_regex": "^ok$",
                                         "control": {"cmd": ["c"], "expect": "fail", "expect_exit": 1, "expect_regex": "^bad$"}}]}

    def run_gate(self, gate_out, control_out):
        runner = FakeRunner({"g": gate_out, "c": control_out})
        s = fb.Step(id="17.1", row=17, name="gate G", kind="gate-direct", args={"ticket": "43", "gate": "G"})
        battery = fb.Battery(self.ctx(), runner=runner, query=FakeQuery(), read_brief=lambda ticket: self.BRIEF,
                             clock=lambda: datetime(2026, 12, 2, 10, 0, 0))
        battery.execute([s])
        return parse_steps(self.out)[0], runner

    def test_pass(self):
        line, runner = self.run_gate((0, "ok\n"), (1, "bad\n"))
        self.assertIn(" PASS ", line)
        self.assertEqual([c["cwd"] for c in runner.calls], [str(self.out / "root")] * 2)
        self.assertEqual(fb.step_log(self.out, "17.1", 1).read_text(), "ok\n")
        self.assertEqual(fb.step_log(self.out, "17.1", 1, ".control").read_text(), "bad\n")

    def test_control_that_passes_is_non_discriminating(self):
        line, _ = self.run_gate((0, "ok\n"), (0, "bad\n"))
        self.assertIn(" FAIL ", line)
        self.assertIn("non-discriminating", line)

    def test_control_that_crashes_is_not_the_stated_failure(self):
        line, _ = self.run_gate((0, "ok\n"), (134, "bad\n"))
        self.assertIn(" FAIL ", line)

    def test_gate_without_its_regex(self):
        line, _ = self.run_gate((0, "no\n"), (1, "bad\n"))
        self.assertIn(" FAIL ", line)

    def test_gate_with_the_wrong_exit(self):
        line, _ = self.run_gate((2, "ok\n"), (1, "bad\n"))
        self.assertIn(" FAIL ", line)


# --- T19 ----------------------------------------------------------------------------------------------------------------------------
class FakePopen:
    instances = []

    def __init__(self, argv, stdout=None, stderr=None, cwd=None, env=None, start_new_session=False):
        self.pid, self.argv, self.start_new_session, self.killed = 4242, argv, start_new_session, False
        FakePopen.instances.append(self)

    def wait(self, timeout=None):
        if timeout is not None:
            raise subprocess.TimeoutExpired(self.argv, timeout)
        return -9

    def kill(self):
        self.killed = True


class ProcessGroupTests(TmpCase):
    def test_timeout_kills_the_group(self):
        FakePopen.instances.clear()
        kills = []
        fb.POPEN = FakePopen
        fb.KILLPG = lambda pid, sig: kills.append((pid, sig))
        log = self.dir / "log.txt"
        code = fb.default_runner(["tool", "x"], {}, str(self.dir), str(log), 5)
        self.assertEqual(code, 124)
        self.assertEqual(kills, [(4242, signal.SIGKILL)])
        self.assertTrue(FakePopen.instances[0].start_new_session)
        self.assertTrue(log.read_text().rstrip().endswith("process group killed)"), log.read_text())
        self.assertIn("timeout after 5 s", log.read_text())

    def test_sigterm_during_a_step(self):
        kills, handlers = [], {}
        fb.KILLPG = lambda pid, sig: kills.append((pid, sig))
        fb.SIGNAL = lambda sig, handler: handlers.__setitem__(sig, handler)

        class TermPopen(FakePopen):
            def wait(inner, timeout=None):
                handlers[signal.SIGTERM](signal.SIGTERM, None)
                return 0

        fb.POPEN = TermPopen
        battery = fb.Battery(self.ctx(), runner=fb.default_runner, query=FakeQuery(), clock=lambda: datetime(2026, 12, 2, 10, 0, 0))
        with self.assertRaises(SystemExit) as caught:
            battery.execute([step("2.1", "x")])
        self.assertEqual(caught.exception.code, 1)
        self.assertEqual(kills, [(4242, signal.SIGKILL)])
        self.assertIn(signal.SIGINT, handlers)
        lines = parse_steps(self.out)
        self.assertRegex(lines[-1], r"^\d\d:\d\d:\d\d row 2 step 2\.1 r1 exit 143 FAIL interrupted$")
        self.assertTrue((self.out / "summary.json").is_file() and (self.out / "table.md").is_file())


# --- T20 ----------------------------------------------------------------------------------------------------------------------------
class AttemptsAndDisk(TmpCase):
    def test_new_attempt_is_highest_plus_one(self):
        self.assertEqual(fb.next_attempt(self.out), 1)
        for n in ("a1", "a3"):
            (self.out / "f16-check" / n).mkdir(parents=True)
        self.assertEqual(fb.next_attempt(self.out), 4)
        self.assertEqual(fb.attempt_folder(self.out, 4), self.out / "f16-check/a4")

    def test_attempt_choice_for_rows_19_and_22(self):
        self.assertIsNone(fb.choose_attempt(self.out))
        self.out.mkdir()
        (self.out / "steps.txt").write_text("10:00:00 row 18 step 18.C r1 exit 1 FAIL completeness a1\n"
                                            "11:00:00 row 18 step 18.C r1 exit 0 PASS completeness a2\n"
                                            "12:00:00 row 18 step 18.C r1 exit 1 FAIL completeness a3\n")
        self.assertEqual(fb.choose_attempt(self.out), 2)
        (self.out / "steps.txt").write_text("10:00:00 row 18 step 18.C r1 exit 1 FAIL completeness a1\n"
                                            "12:00:00 row 18 step 18.C r1 exit 1 FAIL completeness a3\n")
        self.assertEqual(fb.choose_attempt(self.out), 3)

    def test_disk_check_fails_fatally_and_prints_both(self):
        runner = FakeRunner()
        battery = self.battery(runner)
        battery.disk_free = lambda path: 5 * GIB
        plan = [fb.Step(id="0.6", row=0, name="disk", kind="builtin", builtin="disk", fatal=True),
                step("1.1", "a", disk_gib=10), step("1.2", "b", disk_gib=20), step("1.3", "c")]
        code = battery.execute(plan)
        self.assertEqual(code, 1)
        lines = parse_steps(self.out)
        self.assertEqual(len(lines), 1)
        self.assertIn(" FAIL ", lines[0])
        text = fb.step_log(self.out, "0.6", 1).read_text()
        self.assertIn("planned 30.0 GiB", text)
        self.assertIn("free 5.0 GiB", text)
        self.assertEqual(runner.calls, [])

    def test_step_with_a_free_space_bound_is_fatal_below_it(self):
        runner = FakeRunner()
        battery = self.battery(runner)
        battery.disk_free = lambda path: 10 * GIB
        self.assertEqual(battery.execute([step("1.1", "a", min_free_gib=50.0), step("1.2", "b")]), 1)
        self.assertEqual(len(parse_steps(self.out)), 1)
        self.assertIn(" FAIL ", parse_steps(self.out)[0])
        self.assertEqual(runner.calls, [])
        other = fb.Battery(fb.Context(self.dir / "o2", REPO, self.empty_manifest), runner=runner, query=FakeQuery(), clock=lambda: datetime(2026, 12, 2, 10, 0, 0))
        other.disk_free = lambda path: 100 * GIB
        self.assertEqual(other.execute([step("1.1", "a", min_free_gib=50.0)]), 0)

    def test_rows_19_and_22_refuse_without_a_completeness_line(self):
        p = self.dir / "phosphor"
        p.write_bytes(b"one")
        fb.write_binary_sha256(self.out, [p])
        code, _, err = run_main(["run", str(self.out), "--repo", str(REPO), "--manifest", str(self.empty_manifest), "--row", "19"])
        self.assertEqual(code, 2)
        self.assertIn("completeness", err)

    def test_disk_check_passes_with_room(self):
        battery = self.battery()
        battery.disk_free = lambda path: 100 * GIB
        plan = [fb.Step(id="0.6", row=0, name="disk", kind="builtin", builtin="disk", fatal=True), step("1.1", "a", disk_gib=10)]
        self.assertEqual(battery.execute(plan), 0)
        self.assertIn(" PASS ", parse_steps(self.out)[0])


# --- T21 ----------------------------------------------------------------------------------------------------------------------------
class Rows6And23(TmpCase):
    def test_row_6_3_jit_command(self):
        s = self.step_by_id("6.3")
        argv = self.argv_of("6.3")
        folder = f"{self.out}/rows/06/6.3/r1"
        for tokens in (["--rt", "on"], ["--reflections", "rt"], ["--no-pipeline-archive"], ["--harvest-pipelines", f"{folder}/harvest.mtl4-json"]):
            at = argv.index(tokens[0])
            self.assertEqual(argv[at:at + len(tokens)], tokens)
        self.assertEqual(argv[argv.index("--rt") + 1], "on")
        self.assertEqual(s.lock, "gpu_lock")
        self.assertIn("MTL_DEBUG_LAYER=1", argv)
        self.assertIn("MTL_DEBUG_LAYER_WARNING_MODE=nslog", argv)
        self.assertIn("specular-grid-sun", " ".join(argv))

    def test_row_6_3_file_contains_check(self):
        folder = self.dir / "step"
        folder.mkdir()
        (folder / "harvest.mtl4-json").write_text('{"functions": ["forward_generic"]}')
        battery = self.battery()
        s = self.step_by_id("6.3")
        self.assertTrue(battery.run_post_actions(s, 1, folder, "ignored"))
        (folder / "harvest.mtl4-json").write_text('{"functions": ["reflection_rt_lobe", "x"]}')
        self.assertFalse(battery.run_post_actions(s, 1, folder, "ignored"))

    def test_rows_6_6_and_6_7_typed_commands(self):
        b = f"{self.out}/root/build/release"
        lock = ["python3", "-I", f"{REPO}/tools/gpu_lock.py", "bash", "tools/f16_activation_check.sh", b, "600"]
        self.assertEqual(self.argv_of("6.6"), lock + [
            "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--resolution", "1920x1080",
            "--fixed-timestep", "--lighting-seed", "1", "--material-scenario", "activation-toggle", "--material-toggle-every", "20"])
        self.assertEqual(self.argv_of("6.7"), lock + [
            "--scene", "procedural", "--bench", "2", "--material-scenario", "particles-image-sparse/late=1", "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--fixed-timestep", "--no-gpu-timing",
            "--transparency", "on", "--particle-capacity", "4096", "--particle-sort", "on", "--warmup", "30"])
        # Battery triage 2026-12-02: the rig's emitters appear at frame 60, so the last --warmup (the app keeps it) is below 60.
        argv = self.argv_of("6.7")
        self.assertLess(int(argv[len(argv) - 1 - argv[::-1].index("--warmup") + 1]), 60)

    def record_captures(self, reg, check, keys):
        """run_checked status files of f16_check captures ({key: variant}) and the command index 23.2 reads from them."""
        for name, variant in keys.items():
            folder = f16_check.key_dir(check, name, f16_check.variant_suffix(variant, None, None, False))
            folder.mkdir(parents=True, exist_ok=True)
            command = f16_check.capture_command("/b/phosphor", reg.keys[name], folder, variant=variant)
            (folder / "engine.log.status.json").write_text(json.dumps({"command": command}))
        return fb.o7_command_index([check])

    def test_row_23_2_twins_each_capture_report_by_its_own_recorded_command(self):
        # WP EXCL (owner O7 ruling): a capture report takes the --warmup 0 twin of its own command; the warmed re-run of one key per scene
        # (--warmup 64) hid frames 2-63 and judged k2 by k1's command
        reg = synth_registry({"k1": spec(None, kind="oit-blend", scene="s1"), "k2": spec(None, kind="oit-blend", scene="s1"),
                              "k3": spec(None, kind="oit-blend", scene="s2"), "k4": spec(None, kind="oit-blend", scene="s3"),
                              "k5": spec(None, kind="oit-blend", scene="s1", order="reverse")})
        check = self.dir / "check"
        for key, alloc in (("k1", 10), ("k2", 20), ("k3", 0), ("k4", 5), ("k5", 7)):
            (check / key).mkdir(parents=True)
            (check / key / "report.json").write_text(json.dumps({"gpu_allocations": alloc}))
        commands = self.record_captures(reg, check, {k: None for k in ("k1", "k2", "k3", "k4", "k5")})
        step = self.dir / "step"
        jobs = fb.o7_jobs(reg, check, "/b/phosphor", step, [(k, None) for k in ("k1", "k2", "k3", "k4", "k5")],
                          reports=sorted(check.rglob("report.json")), commands=commands)
        self.assertTrue(all(j.kind == "command" for j in jobs))
        # k1 and k2 differ only in their outputs: one twin for both; k5 adds --debug-oit-order: its own; k3 allocates nothing
        self.assertEqual(sorted(sorted(Path(c).parent.name for c in j.covers) for j in jobs), [["k1", "k2"], ["k4"], ["k5"]])
        for job in jobs:
            argv = job.argv
            self.assertEqual(argv[0], "/b/phosphor")
            self.assertEqual(argv[argv.index("--warmup") + 1], "0")
            self.assertEqual(argv[-2:], ["--report", str(step / job.folder / "report.o7.json")])
            for option in fb.O7_OUTPUT_OPTIONS:   # battery attempt 4: an export in the measured frames allocated 1-3 GPU resources
                self.assertNotIn(option, argv)
            self.assertFalse(any(str(check) in token for token in argv))   # nothing of the twin is written into the original's folder
            self.assertIn("--pipeline-sync", argv)

    def test_row_23_2_redirects_the_volume_oracle_a_homogeneous_fog_scene_requires(self):
        # battery attempt 5 (2026-12-05): without it the app refuses --fog-homogeneous (fog-pane@fog / -bg / -black exited 1); WP EXCL: it
        # goes into the twin's own folder (the original's holds immutable snapshots, volume_diagnostics.cpp:143)
        fog = ["--fog", "on", "--fog-homogeneous", "--debug-lighting", "1"]
        folder = ["--volume-oracle", "oracle", "--export-fog", "fog"]
        reg = synth_registry({"fog": spec(None, kind="support", scene="f1", extra=fog, folder_extra=folder),
                              "plain": spec(None, kind="support", scene="f2", extra=["--fog", "on", "--debug-lighting", "1"], folder_extra=folder)})
        check = self.dir / "check"
        for key in ("fog", "plain"):
            (check / key).mkdir(parents=True)
            (check / key / "report.json").write_text(json.dumps({"gpu_allocations": 3}))
        commands = self.record_captures(reg, check, {"fog": None, "plain": None})
        step = self.dir / "step"
        jobs = fb.o7_jobs(reg, check, "/b/phosphor", step, [], reports=sorted(check.rglob("report.json")), commands=commands)
        by = {Path(j.covers[0]).parent.name: j for j in jobs}
        argv = by["fog"].argv
        self.assertEqual(argv[argv.index("--volume-oracle") + 1], str(step / by["fog"].folder / "report.o7-volume-oracle"))
        for option in set(fb.O7_OUTPUT_OPTIONS) - {"--volume-oracle"}:
            self.assertNotIn(option, argv)
        # negative control: the same folder tokens without --fog-homogeneous lose the oracle like every other one-shot output
        for option in fb.O7_OUTPUT_OPTIONS:
            self.assertNotIn(option, by["plain"].argv)

    def o7_fixture(self):
        """Attempt 6's 23.1 shapes: a script key with a control, a ras1-variant @overflow key under --variant overflow, an @apple9-named
        capture key (every one O7-MISSING in attempt 6), and a capture_rest key of zero allocations."""
        reg = synth_registry({"plain": spec(None, kind="oit-blend", scene="s1"),
                              "scr": spec(None, kind="script", scene=None, script="tools/a.sh", rig="r", controls=["c1"]),
                              "ras@apple9": spec(None, kind="ras1-variant", scene="s2", extra=["--force-family", "apple9"]),
                              "ras@overflow": spec(None, kind="ras1-variant", scene="s2")})
        check = self.dir / "check"
        for rel, alloc in (("plain/report.json", 0), ("scr/report.json", 20), ("scr/control-c1/report.json", 23),
                           ("scr/sub/A-hdr-apple9.json", 19), ("ras@apple9/report.json", 19), ("ras@overflow@overflow/report.json", 5)):
            (check / rel).parent.mkdir(parents=True, exist_ok=True)
            (check / rel).write_text(json.dumps({"gpu_allocations": alloc}))
        keys18 = [("plain", None), ("scr", None), ("ras@apple9", None), ("ras@overflow", "overflow")]
        return reg, check, keys18

    def test_row_23_2_covers_script_and_ras1_variant_keys(self):
        # closure round (attempt 7): attempt 6's 23.2 re-ran capture_rest keys only and 23.1 classed 231 reports O7-MISSING
        reg, check, keys18 = self.o7_fixture()
        jobs = fb.o7_jobs(reg, check, "/b/phosphor", self.dir / "step", keys18, shim="/s/phosphor")
        self.assertEqual([(j.key, j.kind, j.folder) for j in jobs], [("scr", "script", "scr"), ("scr", "script", "scr")])
        self.assertEqual(jobs[0].argv, ["zsh", "tools/a.sh", "/s/phosphor", str(self.dir / "step" / "scr"), "r"])
        self.assertEqual(jobs[1].argv, ["zsh", "tools/a.sh", "/s/phosphor", str(self.dir / "step" / "scr" / "control-c1"), "r", "--control", "c1"])
        # WP EXCL: the ras1-variant folders take the twins of their recorded capture commands (their own variant and family)
        commands = self.record_captures(reg, check, {"ras@apple9": None, "ras@overflow": "overflow"})
        jobs = fb.o7_jobs(reg, check, "/b/phosphor", self.dir / "step", keys18, shim="/s/phosphor", reports=sorted(check.rglob("*.json")),
                          commands=commands)
        twins = {Path(j.covers[0]).parent.name: j.argv for j in jobs if j.kind == "command"}
        self.assertEqual(sorted(twins), ["ras@apple9", "ras@overflow@overflow"])
        apple9, overflow = twins["ras@apple9"], twins["ras@overflow@overflow"]
        self.assertEqual(apple9[apple9.index("--force-family") + 1], "apple9")
        self.assertIn("--debug-meshlets-corrupt", overflow)                 # the --variant overflow command of 18.2
        for argv in (apple9, overflow):
            self.assertEqual(argv[argv.index("--warmup") + 1], "0")

    def write_twin(self, report, alloc, trace=(), extra_lines=(), exit_code=0, frames=None, held=None, report_extra=None):
        """A 23.2 twin: `<stem>.o7.json` with `alloc` (and the run's `frames`) and its `<stem>.o7.log` holding one trace line per (frame, label)
        of `trace` (src/platform/metal/gpu_memory.cpp's format; frame None = a binary without the frame index), `extra_lines` and the EXIT
        line; `held` (frame indexes flagged FrameHeldBlend) writes the twin's own frame trace `<stem>.trace.csv` over `frames` frames."""
        report = Path(report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({"gpu_allocations": alloc, **({"frames": frames} if frames is not None else {}), **(report_extra or {})}))
        if held is not None:
            rows = ["kind,index,bench,flags,frameMs,cpuMs"] + [f"frame,{i},1,{32 if i in set(held) else 0},1.0,0.5" for i in range(frames)]
            Path(f16_o7_shim.twin_trace(report)).write_text("\n".join(rows) + "\n")
        lines = [f"[INFO] [t] gpu_memory.cpp:170: GPU allocation {i}{'' if frame is None else f' (frame {frame})'}: Buffers '{label}' 64 bytes"
                 for i, (frame, label) in enumerate(trace, 1)]
        Path(f16_o7_shim.twin_log(report)).write_text("\n".join([*lines, *extra_lines, f"EXIT {exit_code}"]) + "\n")

    def test_row_23_1_lists_a_script_report_rerun_outside_the_shim(self):
        # 7c 23.2: tools/f16_absence.py re-runs its *-base.json with the pre-F16 base binary, not through the O7 shim: no twin, no twin log
        reg, check, keys18 = self.o7_fixture()
        rerun = self.dir / "rerun"
        jobs = fb.o7_jobs(reg, check, "/b/phosphor", rerun, keys18)
        base, listed = {"out": self.dir}, {"check/scr/sub/*-apple9.json": "a base-binary run"}
        key = str(check / "scr/sub/A-hdr-apple9.json")
        self.assertEqual(fb.o7_classes(jobs, check, rerun, None, listed, base)[1][key][0], "O7-MISSING")   # the backend did not write it again
        again = rerun / "scr/sub/A-hdr-apple9.json"
        again.parent.mkdir(parents=True)
        again.write_text(json.dumps({"gpu_allocations": 19}))
        self.assertEqual(fb.o7_classes(jobs, check, rerun, None, listed, base)[1][key],
                         ("O7-LISTED", "rows.json o7_listed (re-run outside the O7 shim): a base-binary run"))
        self.assertEqual(fb.o7_classes(jobs, check, rerun)[1][key][0], "O7-MISSING")                     # not named: still missing
        Path(f16_o7_shim.twin_log(f16_o7_shim.twin_report(again))).write_text("Fatal: crashed\nEXIT 1\n")   # a shimmed twin that failed
        self.assertEqual(fb.o7_classes(jobs, check, rerun, None, listed, base)[1][key][0], "O7-MISSING")

    def test_row_23_1_classes_script_twins_per_report_and_variants_per_folder(self):
        reg, check, keys18 = self.o7_fixture()
        rerun = self.dir / "rerun"
        self.write_twin(rerun / "scr/report.o7.json", 3, [(0, "Lighting reservoirs"), (0, "Lighting reservoirs"), (1, "RT compacted BLAS")])
        # the negative control of the rule: a doctored twin with one allocation at frame 10 (after the first-use window) must FAIL
        self.write_twin(rerun / "scr/control-c1/report.o7.json", 4, [(0, "Hi-Z"), (0, "Hi-Z"), (1, "RT compacted BLAS"), (10, "Transient heap")])
        commands = self.record_captures(reg, check, {"ras@apple9": None, "ras@overflow": "overflow"})
        jobs = fb.o7_jobs(reg, check, "/b/phosphor", rerun, keys18, reports=sorted(check.rglob("*.json")), commands=commands)
        for job in jobs:
            if job.kind == "command":
                self.write_twin(rerun / job.folder / "report.o7.json", 0)
        folders, every = fb.o7_classes(jobs, check, rerun)
        paths = {str(Path(k).relative_to(check)): v for k, v in every.items()}
        self.assertEqual(folders, {})
        self.assertEqual((paths.pop("ras@apple9/report.json")[0], paths.pop("ras@overflow@overflow/report.json")[0]), ("O7-ZERO", "O7-ZERO"))
        self.assertEqual({k: v[0] for k, v in paths.items()},
                         {"scr/report.json": "O7-WINDOW", "scr/control-c1/report.json": "O7-LATE", "scr/sub/A-hdr-apple9.json": "O7-MISSING"})
        self.assertEqual(paths["scr/report.json"][1], "first-use window frames 0-1: 3 (Lighting reservoirs x2, RT compacted BLAS)")
        self.assertIn("LATE: frame 10: Transient heap", paths["scr/control-c1/report.json"][1])
        reports = sorted(p for p in check.rglob("*.json") if not p.name.endswith(".status.json"))
        found = fb.allocations(reports, {"out": self.dir / "O", "check": check, "baseline": self.dir / "base"}, folders, every)
        classes = {str(Path(e["path"]).relative_to(check)): e["class"] for e in found.data["entries"]}
        self.assertEqual(classes, {"plain/report.json": "PASS", "scr/report.json": "O7-WINDOW", "scr/control-c1/report.json": "O7-LATE",
                                   "scr/sub/A-hdr-apple9.json": "O7-MISSING", "ras@apple9/report.json": "O7-ZERO",
                                   "ras@overflow@overflow/report.json": "O7-ZERO"})
        self.assertEqual(sorted(str(Path(p).relative_to(check)) for p in found.names()),
                         ["scr/control-c1/report.json", "scr/sub/A-hdr-apple9.json"])
        listed = {str(Path(e["path"]).relative_to(check)): e.get("detail") for e in found.data["entries"]}
        self.assertIn("Lighting reservoirs x2", listed["scr/report.json"])
        # negative control: attempt 6's lookups (capture_rest scenes only) leave every one of them O7-MISSING
        before = fb.allocations(reports, {"out": self.dir / "O", "check": check, "baseline": self.dir / "base"}, {})
        self.assertEqual(sorted(e["class"] for e in before.data["entries"]), ["O7-MISSING"] * 5 + ["PASS"])

    def test_o7_shim_twin_and_exec(self):
        # WP EXCL (row 23): the twin is the first-use window form, --warmup 0 under the allocation trace (it was --warmup >= 64)
        argv = ["--scene", "procedural", "--warmup", "8", "--frames", "8", "--capture-linear", "/o/a.pfm", "--capture-linear-frame", "7",
                "--debug-particles-dump", "/o/d", "--report", "/o/x/report.json"]
        twin = f16_o7_shim.twin_argv(argv)
        self.assertEqual(twin, ["--scene", "procedural", "--frames", "16", "--warmup", "0", "--report", "/o/x/report.o7.json"])   # timeline kept
        self.assertEqual(f16_o7_shim.twin_argv(["--frames", "8", "--warmup", "0", "--report", "r.json"]),
                         ["--frames", "8", "--warmup", "0", "--report", "r.o7.json"])
        self.assertIsNone(f16_o7_shim.twin_argv(["--scene", "procedural"]))   # no report: nothing to class
        self.assertEqual(f16_o7_shim.twin_argv(["--warmup", "90", "--report", "r.json"])[-3:], ["0", "--report", "r.o7.json"])
        self.assertEqual(f16_o7_shim.twin_log("/o/x/report.o7.json"), "/o/x/report.o7.log")
        # review 2 of WP EXCL: the twin writes its own frame trace beside its report (the original run that follows rewrites its own file;
        # the held-frame flags place the first activation); a command without --frame-trace gets none
        self.assertEqual(f16_o7_shim.twin_trace("/o/x/report.o7.json"), "/o/x/report.o7.trace.csv")
        self.assertEqual(f16_o7_shim.twin_argv(["--frame-trace", "/o/x/trace.csv", "--frames", "8", "--report", "/o/x/report.json"]),
                         ["--frame-trace", "/o/x/report.o7.trace.csv", "--frames", "8", "--warmup", "0", "--report", "/o/x/report.o7.json"])
        self.assertNotIn("--frame-trace", f16_o7_shim.twin_argv(["--frames", "8", "--report", "/o/x/report.json"]))
        # WP EXCL: a required output goes beside the twin report, never into the original's folder (whose immutable snapshots the twin
        # would write first: "Volume oracle output directory failed or immutable snapshot already exists", volume_diagnostics.cpp:143)
        fog = f16_o7_shim.twin_argv(["--fog-homogeneous", "--volume-oracle", "/o/v", "--export-fog", "/o/f", "--report", "/o/r.json"])
        self.assertEqual(fog[:3], ["--fog-homogeneous", "--volume-oracle", "/o/r.o7-volume-oracle"])
        self.assertNotIn("--export-fog", fog)
        height = f16_o7_shim.twin_argv(["--fog-height-fixture", "0.5", "--volume-oracle", "/o/v", "--report", "/o/r.json"], "/t/report.o7.json")
        self.assertEqual(height, ["--fog-height-fixture", "0.5", "--volume-oracle", "/t/report.o7-volume-oracle", "--warmup", "0", "--report",
                                  "/t/report.o7.json"])
        self.assertEqual(f16_o7_shim.twin_argv(["--volume-oracle", "/o/v", "--report", "/o/r.json"]), ["--warmup", "0", "--report", "/o/r.o7.json"])
        clip = f16_o7_shim.twin_argv(["--capture-sequence", "/o/clip", "--capture-every", "2", "--frames", "8", "--report", "/o/r.json"])
        self.assertEqual(clip, ["--frames", "8", "--warmup", "0", "--report", "/o/r.o7.json"])   # the F15 clip PNG sequence is an output
        # attempt 7b: kept outputs go beside the twin (a 23.2 command twin runs after its original: --dump-graph rewrote the step's final.dot)
        dot = f16_o7_shim.twin_argv(["--dump-graph", "/o/final.dot", "--debug-lobe-guide-dump", "/o/g.bin", "--gpu-capture-dir", "/o/cap",
                                     "--report", "/o/r.json"], "/t/report.o7.json")
        self.assertEqual(dot, ["--dump-graph", "/t/report.o7-dump-graph.dot", "--debug-lobe-guide-dump", "/t/report.o7-debug-lobe-guide-dump.bin",
                               "--gpu-capture-dir", "/t/report.o7-gpu-capture-dir", "--warmup", "0", "--report", "/t/report.o7.json"])
        self.assertEqual(set(f16_o7_shim.TWIN_REDIRECT) & set(f16_o7_shim.TWIN_DROP), set())
        # 7c 23.2: the opaque-pyramid level count goes with its signal (pyr-checker level twins: 'requires --capture-linear-signal')
        level = f16_o7_shim.twin_argv(["--capture-linear-signal", "opaque-pyramid", "--capture-linear-level", "3", "--capture-linear", "/o/l3",
                                       "--frames", "8", "--report", "/o/r.json"])
        self.assertEqual(level, ["--frames", "8", "--warmup", "0", "--report", "/o/r.o7.json"])
        self.assertIn("--capture-linear-level", fb.O7_OUTPUT_OPTIONS)
        # 7c 23.2: the guide-capture order variable is fatal without the dropped capture; every other variable reaches the twin
        env = f16_o7_shim.twin_env({"PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE": "pre-pack", "PHOSPHOR_DIAGNOSTIC_DENOISE_LOBE": "flip", "PATH": "/b"})
        self.assertEqual(env, {"PHOSPHOR_DIAGNOSTIC_DENOISE_LOBE": "flip", "PATH": "/b", "PHOSPHOR_TRACE_GPU_ALLOCATIONS": "1"})
        calls, local = [], [*argv[:-1], str(self.dir / "x" / "report.json")]
        f16_o7_shim.main("/real/phosphor", list(local), run=lambda cmd, **kw: calls.append(("run", cmd, kw["env"].get("PHOSPHOR_TRACE_GPU_ALLOCATIONS"))),
                         execv=lambda p, a: calls.append(("exec", a)))
        self.assertEqual(calls, [("run", ["/real/phosphor", *f16_o7_shim.twin_argv(local)], "1"), ("exec", ["/real/phosphor", *local])])
        calls.clear()   # the row's forward ends both command lines (a family-apple9 key's twin runs forced Apple9)
        tokens = ["--no-pipeline-archive", "--force-family", "apple9"]
        f16_o7_shim.main("/real/phosphor", list(local), run=lambda cmd, **kw: calls.append(("run", cmd)), execv=lambda p, a: calls.append(("exec", a)),
                         tokens=tokens)
        self.assertEqual(calls[0][1][-8:-6], ["--force-family", "apple9"])
        self.assertEqual(calls[1], ("exec", ["/real/phosphor", *local, *tokens]))
        self.assertEqual(f16_o7_shim.twin_argv(local)[-1], str(self.dir / "x" / "report.o7.json"))
        self.assertTrue((self.dir / "x").is_dir())   # the twin's log folder
        build = self.dir / "build"
        (build / "shaders").mkdir(parents=True)
        (build / "phosphor").write_text("real")
        (build / "particle_resim_cli").write_text("cli")
        shim = f16_o7_shim.write_shim(self.dir / "o7-bin", build / "phosphor", build)
        self.assertEqual(sorted(p.name for p in shim.parent.iterdir()), ["particle_resim_cli", "phosphor", "shaders"])
        self.assertEqual(os.readlink(shim.parent / "particle_resim_cli"), str(build / "particle_resim_cli"))
        self.assertTrue(os.access(shim, os.X_OK))
        self.assertIn("f16_o7_shim.main('" + str(build / "phosphor") + "', sys.argv[1:], tokens=[])", shim.read_text())
        forced = f16_o7_shim.write_shim(self.dir / "o7-bin1", build / "phosphor", build, ("--force-family", "apple9"))
        self.assertIn("tokens=['--force-family', 'apple9']", forced.read_text())

    def test_o7_twin_verdict_window_activation_and_controls(self):
        """WP EXCL (row 23): rule O7 on a script key's twin (owner ruling 2026-12-06: frames 0-1 are the first-use window, listed; later
        frames allocate nothing), ticket 22's activation listing for a rig that toggles on purpose, and the invalid forms."""
        d = self.dir / "v"
        toggles = [f"[INFO] [t] engine.cpp:1613: Bench toggle (frame {frame})" for frame in (150, 300, 450)]
        cases = {
            "zero": (0, [], []),
            "window": (2, [(0, "A"), (1, "B")], []),
            "late": (3, [(0, "A"), (1, "B"), (10, "Transient heap")], []),                       # negative control: frame 10 fails
            "noframe": (2, [(None, "A"), (None, "B")], []),                                       # a binary without the frame trace
            "short": (3, [(0, "A"), (1, "B")], []),                                               # fewer traced than counted
            "activation": (4, [(0, "A"), (1, "B"), (150, "Transparency counters"), (151, "Transient heap")],
                           [*toggles, "TRANSPARENCY-ACTIVATION frame 150 | allocations 1 | measured 1",
                            "TRANSPARENCY-ACTIVATION frame 151 | allocations 1 | measured 1",
                            "TRANSPARENCY-GATE held-frames 1 | applies 3 | applied-absent-frames 0 | uncovered-blend-frames 0 | activation-allocations 2"]),
            "second-activation": (5, [(0, "A"), (1, "B"), (150, "Transparency counters"), (151, "Transient heap"),   # control: a later toggle
                                      (450, "Transparency counters")],
                                  [*toggles, "TRANSPARENCY-ACTIVATION frame 150 | allocations 1 | measured 1",
                                   "TRANSPARENCY-ACTIVATION frame 151 | allocations 1 | measured 1",
                                   "TRANSPARENCY-GATE held-frames 1 | applies 3 | applied-absent-frames 0 | uncovered-blend-frames 0 | activation-allocations 2"]),
        }
        got = {}
        for name, (alloc, trace, lines) in cases.items():
            self.write_twin(d / name / "report.o7.json", alloc, trace, lines)
            got[name] = fb.o7_twin_verdict(d / name / "report.o7.json", d / name / "report.o7.log")
        got["missing"] = fb.o7_twin_verdict(d / "none" / "report.o7.json", d / "none" / "report.o7.log")
        self.assertEqual({k: v[0] for k, v in got.items()},
                         {"zero": "O7-ZERO", "window": "O7-WINDOW", "late": "O7-LATE", "noframe": "O7-NOTRACE", "short": "O7-NOTRACE",
                          "activation": "O7-ACTIVATION", "second-activation": "O7-LATE", "missing": "O7-MISSING"})
        self.assertEqual(got["window"][1], "first-use window frames 0-1: 2 (A, B)")
        self.assertIn("first activation frames [150, 151] (the first toggle at frame 150, ticket 22 listing): frame 150: Transparency counters; "
                      "frame 151: Transient heap", got["activation"][1])
        self.assertIn("outside it: frame 450: Transparency counters", got["second-activation"][1])
        self.assertIn("no frame index", got["noframe"][1])
        for name in ("late", "noframe", "short", "second-activation", "missing"):
            self.assertIn(got[name][0], fb.FAIL_CLASSES, name)
        for name in ("zero", "window", "activation"):
            self.assertNotIn(got[name][0], fb.FAIL_CLASSES, name)

    def test_o7_first_activation_ends_at_its_apply_frame_and_a_cut_schedule_is_never_a_pass(self):
        """Review 2 of WP EXCL (findings 1 and 2).  With the held-edit deferral (src/testbench/toggle_schedule.h) the gate line's held-frames
        count the whole run (`applies` edits), and a held edit that never applies ends the run in an ACTIVATION RIG TIMEOUT.  Failing first
        (before the fix): `total-held`, `trace-250`, `cut-timeout`, `cut-bound`, `cut-run-end` and `cut-trace` were O7-ACTIVATION, the window
        [T1, T1 + total held] covering the rest of the run.  The shapes of the device runs stay what they were: atmosphere (one listed
        frame, held 2), rt (three listed frames), ras-volume-toggle@deferral (held 20, applies 0), the declared scene (no held frame)."""
        d = self.dir / "cut"
        toggles = [f"[INFO] [t] engine.cpp:1613: Bench toggle (frame {frame})" for frame in (150, 300, 450, 600)]
        listed = lambda *pairs: [f"TRANSPARENCY-ACTIVATION frame {f} | allocations {n} | measured 1" for f, n in pairs]   # noqa: E731
        gate = lambda held, applies: (f"TRANSPARENCY-GATE held-frames {held} | applies {applies} | applied-absent-frames 0 | "   # noqa: E731
                                      f"uncovered-blend-frames 0 | activation-allocations 2")
        window = [(0, "A"), (1, "B")]
        first = window + [(150, "Transparency counters"), (200, "Transient heap")]   # the held edit at 150 applies at 200
        quiet = lambda frame: first + [(frame, "Transient heap")]                     # noqa: E731  an unrelated allocation after the apply
        timeout_ended = "ACTIVATION RIG TIMEOUT key=activation-toggle held=570 frame=719 (the run ended)"
        timeout_bound = "ACTIVATION RIG TIMEOUT key=activation-toggle held=900 frame=1049"
        held_150_199 = list(range(150, 200))
        cases = {   # name: (allocations, trace, log lines, exit code, held frames of the twin's own trace or None)
            "held-first": (4, first, [*toggles, *listed((150, 1), (200, 1)), gate(50, 1)], 0, None),
            # a later held edit lengthens the gate line's total to 301 (applies 2): without a trace the window is capped before the next
            # flip (299), so the frame-320 growth is outside it -- the old window [150, 451] swallowed it
            "total-held": (5, quiet(320), [*toggles, *listed((150, 1), (200, 1)), gate(301, 2)], 0, None),
            "late-after-apply": (5, quiet(320), [*toggles, *listed((150, 1), (200, 1)), gate(50, 1)], 0, None),
            # the cap is only a bound: frame 250 is inside it without a trace (the listing's count still refuses it), and outside the first
            # activation with the twin's own trace
            "no-trace-250": (5, quiet(250), [*toggles, *listed((150, 1), (200, 1)), gate(301, 2)], 0, None),
            "trace-250": (5, quiet(250), [*toggles, *listed((150, 1), (200, 1)), gate(301, 2)], 0, held_150_199 + list(range(450, 700))),
            "trace-held-first": (4, first, [*toggles, *listed((150, 1), (200, 1)), gate(301, 2)], 0, held_150_199 + list(range(450, 700))),
            # the cut schedules: the engine's own line, then held to the end of the run without it (log only, and with the trace)
            "cut-timeout": (4, first, [*toggles, *listed((150, 1), (200, 1)), gate(50, 1), timeout_ended], 1, None),
            "cut-bound": (4, first, [*toggles, *listed((150, 1), (200, 1)), gate(50, 1), timeout_bound], 1, None),
            "cut-run-end": (3, window + [(150, "Transparency counters")], [*toggles, *listed((150, 1)), gate(570, 1)], 0, None),
            "cut-trace": (3, window + [(150, "Transparency counters")], [*toggles, *listed((150, 1)), gate(570, 1)], 0, list(range(150, 720))),
            "cut-review": (3, window + [(150, "Transparency counters")], [*toggles, *listed((150, 1)), gate(570, 0), timeout_ended], 1, None),
            # the device shapes that must not change: a gate line without held frames, atmosphere (no apply frame listed), rt (three listed
            # frames), ras-volume-toggle@deferral (held 20, applies 0: the next flip ended the held edit)
            "immediate": (3, window + [(150, "Transparency counters")], [*toggles, *listed((150, 1)), gate(0, 0)], 0, None),
            "atmosphere": (3, window + [(150, "Transparency counters")], [*toggles, *listed((150, 1)), gate(2, 1)], 0, None),
            "rt": (5, window + [(150, "Transparency counters"), (151, "Transparency lit dummy colour"), (152, "Transient heap")],
                   [*toggles, *listed((150, 1), (151, 1), (152, 1)), gate(2, 1)], 0, None),
            "deferral": (3, window + [(19, "Transparency counters")],
                         ["[INFO] [t] engine.cpp:1613: Bench toggle (frame 19)", "[INFO] [t] engine.cpp:1613: Bench toggle (frame 39)",
                          *listed((19, 1)), gate(20, 0)], 0, None),
        }
        got, facts = {}, {}
        for name, (alloc, trace, lines, code, held) in cases.items():
            frames = 120 if name == "deferral" else 720
            self.write_twin(d / name / "report.o7.json", alloc, trace, lines, exit_code=code, frames=frames, held=held)
            facts[name] = {}
            got[name] = fb.o7_twin_verdict(d / name / "report.o7.json", d / name / "report.o7.log", facts=facts[name])
        self.assertEqual({k: v[0] for k, v in got.items()},
                         {"held-first": "O7-ACTIVATION", "total-held": "O7-LATE", "late-after-apply": "O7-LATE", "no-trace-250": "O7-LATE",
                          "trace-250": "O7-LATE", "trace-held-first": "O7-ACTIVATION", "cut-timeout": "O7-CUT", "cut-bound": "O7-CUT",
                          "cut-run-end": "O7-CUT", "cut-trace": "O7-CUT", "cut-review": "O7-CUT", "immediate": "O7-ACTIVATION",
                          "atmosphere": "O7-ACTIVATION", "rt": "O7-ACTIVATION", "deferral": "O7-ACTIVATION"})
        self.assertIn("first activation frames [150, 200]", got["held-first"][1])
        self.assertEqual((facts["held-first"]["held"], facts["held-first"]["held_total"]), (50, 50))
        self.assertIn("LATE against the first activation [150, 299]", got["total-held"][1])      # capped before the next flip (300)
        self.assertIn("outside it: frame 320: Transient heap", got["total-held"][1])
        self.assertIn("3 allocation(s) inside it, the listing counts 2", got["no-trace-250"][1])   # inside the cap, one more than listed
        self.assertIn("LATE against the first activation [150, 200]", got["trace-250"][1])        # the trace places the apply at 200
        self.assertIn("outside it: frame 250: Transient heap", got["trace-250"][1])
        self.assertEqual((facts["trace-held-first"]["held"], facts["trace-held-first"]["held_total"]), (50, 301))
        self.assertIn("first activation frames [150, 150]", got["immediate"][1])
        self.assertIn("first activation frames [150, 152]", got["atmosphere"][1])
        self.assertIn("first activation frames [150, 152]", got["rt"][1])
        self.assertIn("first activation frames [19, 39]", got["deferral"][1])
        self.assertIn(timeout_ended, got["cut-timeout"][1])
        self.assertIn(timeout_bound, got["cut-bound"][1])
        self.assertIn("reach the last frame 719 of the run", got["cut-run-end"][1])
        self.assertIn("flagged held to the last frame of the run (720 frames)", got["cut-trace"][1])
        for name in ("total-held", "late-after-apply", "trace-250", "cut-timeout", "cut-bound", "cut-run-end", "cut-trace", "cut-review"):
            self.assertIn(got[name][0], fb.FAIL_CLASSES, name)
        # a declared control's pin does not turn a cut into its expected LATE (o7_expected: any other class is CONTROL-BROKEN)
        controls = {"k": {"c": {"o7_expect": "late", "why": "w", "late": {"label": "Transient heap", "count": 1, "frame": "T1+0"}}}}
        broken = fb.o7_expected(got["cut-timeout"], "k", "c", controls, facts["cut-timeout"])
        self.assertEqual(broken[0], "O7-CONTROL-BROKEN")

    def test_o7_exit_mismatch_compares_the_twin_status_with_its_log(self):
        """Review 2 of WP EXCL, finding 1: b_o7 reads the twin's exit status.  A status its log does not show is not a complete run;
        a twin that exits non-zero by design (a corruption control) agrees with its own EXIT line."""
        d = self.dir / "exit"
        d.mkdir()
        for name, text in {"zero": "x\nEXIT 0\n", "one": "x\nEXIT 1\n", "none": "x\n"}.items():
            (d / f"{name}.log").write_text(text)
        self.assertIsNone(fb.o7_exit_mismatch(0, d / "zero.log"))
        self.assertIsNone(fb.o7_exit_mismatch(1, d / "one.log"))        # by design
        self.assertIsNone(fb.o7_exit_mismatch(0, d / "none.log"))
        self.assertIn("exited 1, its log ends with EXIT 0", fb.o7_exit_mismatch(1, d / "zero.log"))
        self.assertIn("exited 0, its log ends with EXIT 1", fb.o7_exit_mismatch(0, d / "one.log"))
        self.assertIn("exited -9 and its log has no EXIT line", fb.o7_exit_mismatch(-9, d / "none.log"))
        self.assertIsNone(fb.o7_exit_mismatch(0, d / "missing.log"))
        self.assertIn("no EXIT line", fb.o7_exit_mismatch(124, d / "missing.log"))

    def test_b_o7_judges_a_command_twin_by_its_class_and_its_exit_status(self):
        """Review 2 of WP EXCL, finding 1 (b_o7 ignored the twin's exit code): a command twin that timed out in its schedule is O7-CUT
        (not met), one whose status the log does not show is O7-MISSING (not met), a clean one is met."""
        folder = self.dir / "b7"
        toggles = [f"[INFO] [t] engine.cpp:1613: Bench toggle (frame {frame})" for frame in (150, 300)]
        gate = "TRANSPARENCY-GATE held-frames 50 | applies 1 | applied-absent-frames 0 | uncovered-blend-frames 0 | activation-allocations 2"
        timeout = "ACTIVATION RIG TIMEOUT key=activation-toggle held=571 frame=719 (the run ended)"
        lines = [*toggles, "TRANSPARENCY-ACTIVATION frame 150 | allocations 1 | measured 1",
                 "TRANSPARENCY-ACTIVATION frame 200 | allocations 1 | measured 1", gate]
        trace = [(0, "A"), (1, "B"), (150, "Transparency counters"), (200, "Transient heap")]
        outcomes = {}
        for name, (extra, status, logged) in {"clean": ([], 0, 0), "cut": ([timeout], 1, 1), "killed": ([], 1, 0)}.items():
            job = fb.O7Job(name, "command", f"cmd/{name}", ["/b/phosphor", "--frames", "720", "--report", str(folder / name / "report.o7.json")],
                           covers=[], cwd=None)
            self.write_twin(folder / job.folder / "report.o7.json", 4, trace, [*lines, *extra], exit_code=logged)
            status_of = {job.folder: status}
            battery = types.SimpleNamespace(
                check_for=lambda *a: Path("/c"), o7_scope=lambda check: ([], [], []), o7_keys=lambda: [], registry=None,
                ctx=types.SimpleNamespace(bin="/b/phosphor", b="/b", root=self.dir, out=self.dir, phase=self.dir),
                manifest=types.SimpleNamespace(o7_binaries={}, o7_controls={}),
                held=lambda hold, ident, words: words, held_wait=fb.Battery.held_wait,
                runner=lambda words, env, cwd, log, timeout, _s=status_of, _j=job: _s[_j.folder])
            step = types.SimpleNamespace(hold=None, id="23.2", timeout=60)
            with unittest.mock.patch.object(fb, "o7_jobs", return_value=[job]), unittest.mock.patch.object(fb, "_lock_words", return_value=[]):
                outcomes[name] = fb.b_o7(battery, step, 0, folder)
        self.assertTrue(outcomes["clean"][0], outcomes["clean"][1])
        self.assertIn("exit 0, O7-ACTIVATION: met", outcomes["clean"][1])
        self.assertFalse(outcomes["cut"][0])
        self.assertIn("exit 1, O7-CUT: not met", outcomes["cut"][1])
        self.assertFalse(outcomes["killed"][0])   # exit 1 while the log ends with EXIT 0: not a complete run
        self.assertIn("exit 1, O7-MISSING: not met", outcomes["killed"][1])
        self.assertIn("its log ends with EXIT 0", outcomes["killed"][1])

    def test_b_o7_a_control_declared_without_a_renderer_process(self):
        """Attempt 7b: particles-fog / particles-soft's controls (tools/f16_particle_media_check.py run_control) start no renderer process, so
        23.2 found 0 twins and called them not met (6 jobs).  rows.json o7_controls `"o7_expect": "none"` declares them: met only with zero
        twins; negative controls: a twin under the declared control fails (O7-CONTROL-BROKEN), and an undeclared control with 0 twins still
        fails."""
        folder = self.dir / "rl"
        controls = {"particles-fog": {"fog-at-opaque-depth": {"o7_expect": "none", "why": "no renderer process (test)"}}}
        outcomes = {}
        for name, (key, control, twin) in {"declared": ("particles-fog", "fog-at-opaque-depth", False),
                                           "declared-with-twin": ("particles-fog", "fog-at-opaque-depth", True),
                                           "undeclared": ("particles-soft", "soft-fade-off", False)}.items():
            out = folder / name / key / f"control-{control}"
            out.mkdir(parents=True)
            if twin:
                self.write_twin(out / "report.o7.json", 2, [(0, "A"), (1, "B")])
            job = fb.O7Job(key, "script", key, ["zsh", "tools/x.sh", "/s/phosphor", str(out), "fog", "--control", control])
            battery = types.SimpleNamespace(
                check_for=lambda *a: Path("/c"), o7_scope=lambda check: ([], [], []), o7_keys=lambda: [], registry=None,
                ctx=types.SimpleNamespace(bin="/b/phosphor", b="/b", root=self.dir, out=self.dir, phase=self.dir),
                manifest=types.SimpleNamespace(o7_binaries={}, o7_controls=controls),
                held=lambda hold, ident, words: words, held_wait=fb.Battery.held_wait, runner=lambda *a: 1)
            step = types.SimpleNamespace(hold=None, id="23.2", timeout=60)
            with unittest.mock.patch.object(fb, "o7_jobs", return_value=[job]), unittest.mock.patch.object(fb, "_lock_words", return_value=[]):
                outcomes[name] = fb.b_o7(battery, step, 0, folder / name)
        self.assertEqual({k: v[0] for k, v in outcomes.items()}, {"declared": True, "declared-with-twin": False, "undeclared": False})
        self.assertIn("0 twin report(s), declared without a renderer process (rows.json o7_controls: no renderer process (test)): met",
                      outcomes["declared"][1])
        self.assertIn("O7-CONTROL-BROKEN", outcomes["declared-with-twin"][1])
        self.assertIn("0 twin report(s), []: not met", outcomes["undeclared"][1])
        rows = json.loads((Path(fb.__file__).parent / "f16_battery" / "rows.json").read_text())["o7_controls"]
        self.assertEqual({k: {c: v["o7_expect"] for c, v in spec.items()} for k, spec in rows.items() if k.startswith("particles-")},
                         {"particles-fog": {"fog-at-opaque-depth": "none"}, "particles-soft": {"soft-fade-off": "none"}})

    def test_o7_activation_labels_and_the_first_toggle_frame(self):
        """Review 3 (2026-12-07): an activation frame owns only the labels an activation allocates (O7_ACTIVATION_PREFIXES / LABELS: the
        transparent lists, the transparency resources, the Transient heap, the sun RT shadow tables), and the window starts at the rig's
        first toggle frame (the engine's `Bench toggle (frame F)` lines), not at the first frame that allocated.  Failing first: before
        the review, "foreign" was O7-ACTIVATION (count and frames only) and "quiet-toggle" was O7-ACTIVATION (window [150, 151])."""
        d = self.dir / "al"
        window = [(0, "A"), (1, "B"), (0, "Lighting consumer per-slot alpha IFT")]
        gate = "TRANSPARENCY-GATE held-frames 1 | applies 3 | applied-absent-frames 0 | uncovered-blend-frames 0 | activation-allocations {}"
        toggle = lambda *frames: [f"[INFO] [t] engine.cpp:1613: Bench toggle (frame {f})" for f in frames]   # noqa: E731
        listed = lambda *pairs: [f"TRANSPARENCY-ACTIVATION frame {f} | allocations {n} | measured 1" for f, n in pairs]   # noqa: E731
        rt = [(149, "Meshlet transparent order"), (149, "Transparency lit zero bindings"), (150, "Sun shadow per-slot alpha IFT"),
              (150, "Transparency per-slot alpha IFT")]
        cases = {
            # activation-matrix@rt's shape: lists, lit bindings, the sun shadow tables of the full kernel and the RT pair's tables
            "rt": (7, window + rt, [*toggle(149, 299), *listed((149, 2), (150, 2)), gate.format(4)]),
            # negative control: a doctored unrelated label on the toggle frame, inside the listed count
            "foreign": (8, window + rt + [(149, "Hi-Z history")], [*toggle(149, 299), *listed((149, 3), (150, 2)), gate.format(5)]),
            # negative control: another consumer's table (the generic label) on an activation frame
            "other-consumer": (8, window + rt + [(150, "Lighting consumer per-slot alpha IFT")],
                               [*toggle(149, 299), *listed((149, 2), (150, 3)), gate.format(5)]),
            # negative control: the toggle frame 149 allocates nothing, so the window is [149, 150] and frame 151 lies outside it
            "quiet-toggle": (4, window + [(150, "Transparency counters"), (151, "Transient heap")],
                             [*toggle(149, 299), *listed((150, 1), (151, 1)), gate.format(2)]),
            # negative control: a listing without the toggle lines (a binary before them) places no window
            "no-toggle": (5, window + rt, [*listed((149, 2), (150, 2)), gate.format(4)]),
        }
        got = {}
        for name, (alloc, trace, extra) in cases.items():
            self.write_twin(d / name / "report.o7.json", alloc, trace, extra)
            got[name] = fb.o7_twin_verdict(d / name / "report.o7.json", d / name / "report.o7.log")
        self.assertEqual({k: v[0] for k, v in got.items()}, {"rt": "O7-ACTIVATION", "foreign": "O7-LATE", "other-consumer": "O7-LATE",
                                                             "quiet-toggle": "O7-LATE", "no-toggle": "O7-LATE"})
        self.assertIn("labels no activation allocates: frame 149: Hi-Z history", got["foreign"][1])
        self.assertIn("labels no activation allocates: frame 150: Lighting consumer per-slot alpha IFT", got["other-consumer"][1])
        self.assertIn("first activation [149, 150] (the first toggle at frame 149): outside it: frame 151: Transient heap", got["quiet-toggle"][1])
        self.assertIn("no `Bench toggle (frame F)` line", got["no-toggle"][1])

    def test_o7_resize_listing(self):
        """Decision O7-RESIZE (orchestrator, 2026-12-07): allocations after the window pass only on the frames of the engine's `Render graph
        resize (frame F)` lines (src/app/engine.cpp, a drawable or render-backing size change), listed with labels; any other frame stays
        O7-LATE.  Failing first: decal-mask-64-resize (--resize-every 20) was O7-LATE at frames 20 / 40 / 60 on the device.  Review 2
        (2026-12-07): a resize frame owns only reallocations (a label of an earlier frame) and the graph heaps; failing first, "new-label"
        was O7-RESIZE before it."""
        d = self.dir / "rs"
        window = [(0, "A"), (1, "B"), (0, "Offscreen benchmark target"), (1, "Hi-Z current")]
        resized = [(20, "Offscreen benchmark target"), (20, "Hi-Z current"), (20, "Transient heap"), (40, "Offscreen benchmark target"),
                   (40, "placement heap")]
        lines = ["[INFO] [t] engine.cpp:2040: Render graph resize (frame 20): drawable 1600x900 -> 1280x720, backing 1600x900 -> 1280x720",
                 "[INFO] [t] engine.cpp:2040: Render graph resize (frame 40): drawable 1280x720 -> 1600x900, backing 1280x720 -> 1600x900"]
        cases = {
            "resize": (9, window + resized, lines),
            # negative control: a doctored allocation one frame after a resize
            "after-resize": (10, window + resized + [(21, "Hi-Z history")], lines),
            # negative control: the same allocations without the engine's resize lines (a binary before the line)
            "no-line": (9, window + resized, []),
            # review 2, negative control: a label first allocated on a resize frame (a lazy allocation at graph build) is not a reallocation
            "new-label": (10, window + resized + [(40, "Opaque depth copy check readback")], lines),
        }
        got = {}
        for name, (alloc, trace, extra) in cases.items():
            self.write_twin(d / name / "report.o7.json", alloc, trace, extra)
            got[name] = fb.o7_twin_verdict(d / name / "report.o7.json", d / name / "report.o7.log")
        self.assertEqual({k: v[0] for k, v in got.items()},
                         {"resize": "O7-RESIZE", "after-resize": "O7-LATE", "no-line": "O7-LATE", "new-label": "O7-LATE"})
        self.assertIn("resize frames (decision O7-RESIZE, reallocations): frame 20: Hi-Z current, Offscreen benchmark target, Transient heap; "
                      "frame 40: Offscreen benchmark target, placement heap", got["resize"][1])
        self.assertIn("NEW labels on resize frames (no earlier allocation, review 2): frame 40: Opaque depth copy check readback", got["new-label"][1])
        self.assertIn("LATE: frame 40: Opaque depth copy check readback", got["new-label"][1])
        self.assertIn("LATE: frame 21: Hi-Z history", got["after-resize"][1])
        self.assertNotIn("O7-RESIZE", fb.FAIL_CLASSES)

    def test_o7_temporal_views_widen_the_window_and_the_resize_frames(self):
        """Attempt 7b: 9.1's lifecycle-views2 / -views4 twins (--temporal-views V --resize-every 90) were O7-LATE: the engine draws one view
        per frame (src/app/engine.cpp:1812), so view k is first prepared on frame k and rebuilds its Hi-Z / F13 view history on its next
        turn after a resize.  The window is frames 0..max(2, V)-1 and a resize frame F owns the reallocations of F..F+V-1 (rendering.views)."""
        d = self.dir / "tv"
        line = ["[INFO] [t] engine.cpp:2180: Render graph resize (frame 90): drawable 640x360 -> 2560x1440, backing 640x360 -> 2560x1440"]
        first = [(0, "A"), (1, "Hi-Z current"), (2, "Hi-Z current"), (3, "F13 view signal history")]
        resized = [(90, "Hi-Z current"), (91, "Hi-Z current"), (92, "placement heap"), (93, "F13 view signal history")]
        views4 = {"rendering": {"views": 4}}
        cases = {
            "views4": (8, first + resized, line, views4),
            # negative control: the same twin with one view -- frames 2 / 3 are after the window and 91..93 are not the resize frame
            "views1": (8, first + resized, line, {"rendering": {"views": 1}}),
            # negative control: a reallocation one frame after the views' turns
            "after-turns": (9, first + resized + [(94, "Hi-Z current")], line, views4),
            # negative control: a label first allocated on a view's turn after the resize is not a reallocation
            "new-label": (9, first + resized + [(91, "Opaque depth copy check readback")], line, views4),
        }
        got = {}
        for name, (alloc, trace, extra, doc) in cases.items():
            self.write_twin(d / name / "report.o7.json", alloc, trace, extra, report_extra=doc)
            got[name] = fb.o7_twin_verdict(d / name / "report.o7.json", d / name / "report.o7.log")
        self.assertEqual({k: v[0] for k, v in got.items()},
                         {"views4": "O7-RESIZE", "views1": "O7-LATE", "after-turns": "O7-LATE", "new-label": "O7-LATE"})
        self.assertIn("first-use window frames 0-3: 4", got["views4"][1])
        self.assertIn("4 temporal views): frame 90: Hi-Z current; frame 91: Hi-Z current; frame 92: placement heap; frame 93: F13 view signal",
                      got["views4"][1])
        self.assertIn("LATE: frame 2: Hi-Z current; frame 3: F13 view signal history; frame 91: Hi-Z current", got["views1"][1])
        self.assertIn("LATE: frame 94: Hi-Z current", got["after-turns"][1])
        self.assertIn("LATE: frame 91: Opaque depth copy check readback", got["new-label"][1])

    def test_o7_scene_burst_owns_its_reallocations(self):
        """Attempt 7b: 10.46c.OIT5-q / -u (bench 8 --scene-burst N --scene-burst-at 9) were O7-LATE: the declared burst grows the scene past
        its capacity on purpose.  Frame U of the engine's `MillionInstances: burst ... on update U` line owns reallocations and graph heaps,
        frame U+1 the reallocated `Scene check ...` mirrors (--debug-gpu-scene)."""
        d = self.dir / "burst"
        line = ["[INFO] [t] million_instances.cpp:383: MillionInstances: burst of 64 leaf instances on update 9 (--scene-burst, 20064 live)"]
        first = [(0, "Scene materials"), (0, "Scene check materials"), (1, "Scene instances")]
        burst = [(9, "Scene materials"), (9, "placement heap"), (9, "Scene instances"), (10, "Scene check materials")]
        cases = {
            "burst": (7, first + burst, line),
            # negative control: no burst line (a burst the run did not declare)
            "no-line": (7, first + burst, []),
            # negative control: a reallocation of a scene buffer on frame U+1 (only the check mirrors follow one frame later)
            "next-frame": (8, first + burst + [(10, "Scene materials")], line),
            # negative control: a label first allocated on the burst frame
            "new-label": (8, first + burst + [(9, "Scene motion slots")], line),
        }
        got = {}
        for name, (alloc, trace, extra) in cases.items():
            self.write_twin(d / name / "report.o7.json", alloc, trace, extra)
            got[name] = fb.o7_twin_verdict(d / name / "report.o7.json", d / name / "report.o7.log")
        self.assertEqual({k: v[0] for k, v in got.items()},
                         {"burst": "O7-BURST", "no-line": "O7-LATE", "next-frame": "O7-LATE", "new-label": "O7-LATE"})
        self.assertIn("scene burst at update [9] (--scene-burst, reallocations): frame 9: Scene instances, Scene materials, placement heap; "
                      "frame 10: Scene check materials", got["burst"][1])
        self.assertIn("LATE: frame 10: Scene materials", got["next-frame"][1])
        self.assertIn("LATE: frame 9: Scene motion slots", got["new-label"][1])
        self.assertNotIn("O7-BURST", fb.FAIL_CLASSES)

    def test_o7_scripted_creation_frame(self):
        """Attempt 7b: 18.46c.STEPS-31a-154-creation-run (particles-pool-late, no bench toggle) was O7-LATE: the scene creates its emitters at
        frame 120 (particle_validation.h:201 LateCreationFrame) and the engine lists that frame.  O7-CREATION: every allocation after the
        window on that frame, particle / transparency labels, as many as the engine's TRANSPARENCY-ACTIVATION line."""
        d = self.dir / "creation"
        bench = {"bench": "Particle validation: particles-pool-late"}
        first = [(0, "A"), (1, "B")]
        created = [(120, "Particle pool A"), (120, "Particle state"), (120, "Transparency counters")]
        listed = ["TRANSPARENCY-ACTIVATION frame 120 | allocations 3 | measured 1"]
        cases = {
            "created": (5, first + created, listed, bench),
            # negative control: another scene (no scripted creation frame): the listing has no toggle to place it
            "other-scene": (5, first + created, listed, {"bench": "Particle validation: particles-pool"}),
            # negative control: one allocation more than the engine lists
            "uncounted": (6, first + created + [(120, "Particle scratch")], listed, bench),
            # negative control: a non-particle label on the creation frame
            "foreign": (6, first + created + [(120, "Hi-Z current")], ["TRANSPARENCY-ACTIVATION frame 120 | allocations 4 | measured 1"], bench),
            # negative control: a particle allocation on a later frame
            "later": (6, first + created + [(121, "Particle scratch")], listed, bench),
        }
        got = {}
        for name, (alloc, trace, extra, doc) in cases.items():
            self.write_twin(d / name / "report.o7.json", alloc, trace, extra, report_extra=doc)
            got[name] = fb.o7_twin_verdict(d / name / "report.o7.json", d / name / "report.o7.log")
        self.assertEqual({k: v[0] for k, v in got.items()},
                         {"created": "O7-CREATION", "other-scene": "O7-LATE", "uncounted": "O7-LATE", "foreign": "O7-LATE", "later": "O7-LATE"})
        self.assertIn("scripted creation frame 120 of Particle validation: particles-pool-late (O7_SCRIPTED_CREATION, the engine lists 3)",
                      got["created"][1])
        self.assertIn("not a particle / transparency label: frame 120: Hi-Z current", got["foreign"][1])
        self.assertIn("4 allocation(s) after the window, the listing counts 3 on frame 120", got["uncounted"][1])
        self.assertNotIn("O7-CREATION", fb.FAIL_CLASSES)

    def test_o7_declared_toggle_and_the_gate_window(self):
        """Decision 5 (orchestrator, 2026-12-07): activation-sequence@declared grew the transient heap on its first toggle frame (119) and
        no TRANSPARENCY-ACTIVATION line listed it (a declared scene's lane allocates nothing, so the engine never marked it); the engine
        now lists a presence change on a toggle frame (src/app/engine_f16_oit.cpp).  The activation window stays [T1, T1 + held-frames]:
        a transient heap growth on any other frame is LATE, as the blend-gate-off control's frame 120 (applied at 119, held 0, its passes
        absent one frame)."""
        d = self.dir / "dc"
        window = [(0, "A"), (1, "B")]
        toggle = "[INFO] [t] engine.cpp:1613: Bench toggle (frame 119)"
        gate = "TRANSPARENCY-GATE held-frames {} | applies 6 | applied-absent-frames {} | uncovered-blend-frames 0 | activation-allocations {}"
        lanes = [(119, "Transparency counters")] * 3 + [(119, "Meshlet transparent range")] * 3
        cases = {
            "declared": (3, window + [(119, "Transient heap")],
                         [toggle, "TRANSPARENCY-ACTIVATION frame 119 | allocations 1 | measured 1", gate.format(0, 0, 1)]),
            # failing first: the same twin before the engine change (no listing of the toggle frame)
            "declared-unlisted": (3, window + [(119, "Transient heap")], [toggle, gate.format(0, 0, 0)]),
            # negative control: the heap grows on the frame after the listed toggle
            "declared-next-frame": (4, window + [(119, "Transient heap"), (120, "Transient heap")],
                                    [toggle, "TRANSPARENCY-ACTIVATION frame 119 | allocations 1 | measured 1",
                                     "TRANSPARENCY-ACTIVATION frame 120 | allocations 1 | measured 1", gate.format(0, 0, 2)]),
            # @cold: the working gate holds 2 frames and its apply frame 121 rebuilds the graph
            "cold": (9, window + lanes + [(121, "Transient heap")],
                     [toggle, "TRANSPARENCY-ACTIVATION frame 119 | allocations 6 | measured 1",
                      "TRANSPARENCY-ACTIVATION frame 121 | allocations 1 | measured 1", gate.format(2, 0, 7)]),
            # the blend-gate-off control: applied at 119 with nothing held, its passes absent one frame (attempt 6, the re-run)
            "gate-off": (9, window + lanes + [(120, "Transient heap")],
                         [toggle, "TRANSPARENCY-ACTIVATION frame 119 | allocations 6 | measured 1",
                          "TRANSPARENCY-ACTIVATION frame 120 | allocations 1 | measured 1", gate.format(0, 1, 7)]),
        }
        got = {}
        for name, (alloc, trace, extra) in cases.items():
            self.write_twin(d / name / "report.o7.json", alloc, trace, extra)
            got[name] = fb.o7_twin_verdict(d / name / "report.o7.json", d / name / "report.o7.log")
        self.assertEqual({k: v[0] for k, v in got.items()},
                         {"declared": "O7-ACTIVATION", "declared-unlisted": "O7-LATE", "declared-next-frame": "O7-LATE", "cold": "O7-ACTIVATION",
                          "gate-off": "O7-LATE"})
        self.assertIn("first activation frames [119, 119] (the first toggle at frame 119, ticket 22 listing): frame 119: Transient heap",
                      got["declared"][1])

    def test_o7_controls_expect_late(self):
        """Decision 2 (orchestrator, 2026-12-07): a control rows.json o7_controls declares `"o7_expect": "late"` PASSES only as O7-LATE
        (O7-EXPECTED-LATE) and FAILS otherwise (O7-CONTROL-BROKEN: a control that stops failing is a broken control); the key's own
        reports and undeclared controls keep their verdicts.  Review 5: the LATE detail must be exactly the control's pin (label, count,
        frame); failing first, every LATE twin of the control was O7-EXPECTED-LATE before it."""
        reg, check, keys18 = self.o7_fixture()
        rerun = self.dir / "rerun"
        lanes = [(119, "Transparency counters")] * 3 + [(119, "Meshlet transparent range")] * 3
        gate_off = ["[INFO] [t] engine.cpp:1613: Bench toggle (frame 119)", "TRANSPARENCY-ACTIVATION frame 119 | allocations 6 | measured 1",
                    "TRANSPARENCY-ACTIVATION frame 120 | allocations 1 | measured 1",
                    "TRANSPARENCY-GATE held-frames 0 | applies 0 | applied-absent-frames 1 | uncovered-blend-frames 0 | activation-allocations 7"]
        late = [(0, "A"), (1, "B"), *lanes, (120, "Transient heap")]
        self.write_twin(rerun / "scr/report.o7.json", 2, [(0, "A"), (1, "B")])
        self.write_twin(rerun / "scr/control-c1/report.o7.json", 9, late, gate_off)
        jobs = fb.o7_jobs(reg, check, "/b/phosphor", rerun, keys18)
        pin = {"label": "Transient heap", "count": 1, "frame": "T1+applied-absent-frames"}
        controls = {"scr": {"c1": {"o7_expect": "late", "late": pin, "why": "the gate-off control applies with nothing held"}}}
        rel = lambda paths: {str(Path(k).relative_to(check)): v for k, v in paths.items() if "scr/" in k}   # noqa: E731
        paths = rel(fb.o7_classes(jobs, check, rerun, controls)[1])
        self.assertEqual(paths["scr/report.json"][0], "O7-WINDOW")
        self.assertEqual(paths["scr/control-c1/report.json"][0], "O7-EXPECTED-LATE")
        self.assertIn("the gate-off control applies with nothing held; first-use window", paths["scr/control-c1/report.json"][1])
        self.assertNotIn("O7-EXPECTED-LATE", fb.FAIL_CLASSES)
        # without the declaration the same twin fails as O7-LATE (failing first)
        self.assertEqual(rel(fb.o7_classes(jobs, check, rerun)[1])["scr/control-c1/report.json"][0], "O7-LATE")
        # negative control: the control stops failing (its twin is inside the window) -> O7-CONTROL-BROKEN, a FAIL class
        self.write_twin(rerun / "scr/control-c1/report.o7.json", 2, [(0, "A"), (1, "B")])
        broken = rel(fb.o7_classes(jobs, check, rerun, controls)[1])["scr/control-c1/report.json"]
        self.assertEqual(broken[0], "O7-CONTROL-BROKEN")
        self.assertIn("expects O7-LATE, the twin is O7-WINDOW", broken[1])
        self.assertIn("O7-CONTROL-BROKEN", fb.FAIL_CLASSES)
        # review 5, negative controls: a LATE twin that is not exactly the pin is a broken control
        for name, trace, lines, why in (
                ("another late allocation", late + [(130, "Hi-Z history")], gate_off, "frame 130: Hi-Z history"),
                ("the heap on another frame", late[:-1] + [(121, "Transient heap")], gate_off, "frame 121: Transient heap, the pin 1 x"),
                ("a foreign label in the activation", late + [(119, "Hi-Z history")],
                 [line.replace("allocations 6 ", "allocations 7 ") for line in gate_off], "labels no activation allocates inside it"),
                ("no gate line", late, gate_off[:-1], "no TRANSPARENCY-GATE line")):
            self.write_twin(rerun / "scr/control-c1/report.o7.json", len(trace), trace, lines)
            broken = rel(fb.o7_classes(jobs, check, rerun, controls)[1])["scr/control-c1/report.json"]
            self.assertEqual(broken[0], "O7-CONTROL-BROKEN", name)
            self.assertIn(why, broken[1], name)
        # an integer offset pins a fixed frame
        self.write_twin(rerun / "scr/control-c1/report.o7.json", 9, late, gate_off)
        fixed = {"scr": {"c1": {**controls["scr"]["c1"], "late": {**pin, "frame": "T1+2"}}}}
        self.assertEqual(rel(fb.o7_classes(jobs, check, rerun, fixed)[1])["scr/control-c1/report.json"][0], "O7-CONTROL-BROKEN")
        fixed["scr"]["c1"]["late"]["frame"] = "T1+1"
        self.assertEqual(rel(fb.o7_classes(jobs, check, rerun, fixed)[1])["scr/control-c1/report.json"][0], "O7-EXPECTED-LATE")
        # the control's name: a control job's own --control, else a twin under control-<name>/
        self.assertEqual(fb.o7_control_name(jobs[1], "report.o7.json"), "c1")
        self.assertEqual(fb.o7_control_name(jobs[0], "control-c1/report.o7.json"), "c1")
        self.assertIsNone(fb.o7_control_name(jobs[0], "report.o7.json"))
        # rows.json o7_controls is read and checked
        data = fb.ManifestData()
        self.assertEqual(fb._read_rows(data, {"schema": fb.SUPPORT_SCHEMAS["rows.json"], "o7_controls": controls})["o7_controls"], controls)
        self.assertEqual(data.problems, [])
        for bad in ({"scr": {"c1": {"o7_expect": "pass", "late": pin, "why": "w"}}}, {"scr": {"c1": {"o7_expect": "late", "late": pin}}},
                    {"scr": {}}, {"scr": {"c1": {"o7_expect": "late", "late": pin, "why": "a\nb"}}}, ["scr"],
                    {"scr": {"c1": {"o7_expect": "late", "why": "w"}}},                                           # review 5: the pin is required
                    {"scr": {"c1": {"o7_expect": "late", "late": {**pin, "frame": "T2+1"}, "why": "w"}}},
                    {"scr": {"c1": {"o7_expect": "late", "late": {**pin, "count": 0}, "why": "w"}}},
                    {"scr": {"c1": {"o7_expect": "late", "late": {**pin, "count": True}, "why": "w"}}},
                    {"scr": {"c1": {"o7_expect": "late", "late": {"label": "Transient heap", "frame": "T1+1"}, "why": "w"}}}):
            data = fb.ManifestData()
            fb._read_rows(data, {"schema": fb.SUPPORT_SCHEMAS["rows.json"], "o7_controls": bad})
            self.assertTrue(any("o7_controls" in problem for problem in data.problems), (bad, data.problems))

    def test_row_23_covers_family_apple9_and_validate_script_folders(self):
        """WP EXCL (row 23): row 19's backend keys write `{CHECK}/family-apple9/<key>@apple9`, row 22's `<key>@validate`; each folder with a
        non-zero report gets its own twin job, the family one through a forced-Apple9 shim, and every report there is classed (none
        O7-MISSING once the twins exist).  Without the rows 19 / 22 items (attempt 6's selection) they stay O7-MISSING."""
        reg, check, keys18 = self.o7_fixture()
        for rel, alloc in (("family-apple9/scr@apple9/report.json", 21), ("family-apple9/scr@apple9/control-c1/report.json", 22),
                           ("scr@validate/report.json", 18)):
            (check / rel).parent.mkdir(parents=True, exist_ok=True)
            (check / rel).write_text(json.dumps({"gpu_allocations": alloc}))
        items = [*keys18, ("scr", None, None, "apple9", ("--no-pipeline-archive",), False), ("scr", None, None, None, (), True)]
        asked = []
        rerun = self.dir / "rerun"
        jobs = fb.o7_jobs(reg, check, "/b/phosphor", rerun, items, shim=lambda tokens: asked.append(tokens) or f"/s{len(tokens)}/phosphor")
        script = [(j.folder, j.tokens, j.argv[2]) for j in jobs if j.kind == "script"]
        self.assertEqual(script, [("scr", (), "/s0/phosphor"), ("scr", (), "/s0/phosphor"),
                                  ("family-apple9/scr@apple9", ("--no-pipeline-archive", "--force-family", "apple9"), "/s3/phosphor"),
                                  ("family-apple9/scr@apple9", ("--no-pipeline-archive", "--force-family", "apple9"), "/s3/phosphor"),
                                  ("scr@validate", ("--no-pipeline-archive",), "/s1/phosphor"), ("scr@validate", ("--no-pipeline-archive",), "/s1/phosphor")])
        self.assertEqual([j for j in jobs if j.kind == "script"][2].argv[3], str(rerun / "family-apple9" / "scr@apple9"))
        for rel in ("family-apple9/scr@apple9/report.o7.json", "family-apple9/scr@apple9/control-c1/report.o7.json", "scr@validate/report.o7.json"):
            self.write_twin(rerun / rel, 2, [(0, "A"), (1, "B")])
        _, paths = fb.o7_classes(jobs, check, rerun)
        reports = sorted(p for p in check.rglob("*.json") if "family-apple9" in p.parts or "scr@validate" in p.parts)
        found = fb.allocations(reports, {"out": self.dir / "O", "check": check, "baseline": self.dir / "base"}, {}, paths)
        self.assertEqual([e["class"] for e in found.data["entries"]], ["O7-WINDOW"] * 3)
        _, before = fb.o7_classes(fb.o7_jobs(reg, check, "/b/phosphor", rerun, keys18), check, rerun)   # the row-18 items alone
        found = fb.allocations(reports, {"out": self.dir / "O", "check": check, "baseline": self.dir / "base"}, {}, before)
        self.assertEqual([e["class"] for e in found.data["entries"]], ["O7-MISSING"] * 3)

    def test_23_1_reads_the_newest_23_2_run_even_when_it_failed(self):
        out = self.dir / "o7-out"
        out.mkdir()
        self.assertIsNone(fb.o7_rerun(out))
        (out / "steps.txt").write_text("10:00:00 row 23 step 23.2 r1 exit 1 FAIL warmed-up O7 sub-runs\n")
        self.assertEqual(fb.o7_rerun(out), fb.step_folder(out, "23.2", 1))   # an O7-LATE twin: 23.1 lists the classes, not O7-MISSING
        (out / "steps.txt").write_text("10:00:00 row 23 step 23.2 r1 exit 0 PASS warmed-up O7 sub-runs\n"
                                       "10:30:00 row 23 step 23.2 r2 exit 1 FAIL warmed-up O7 sub-runs\n")
        self.assertEqual(fb.o7_rerun(out), fb.step_folder(out, "23.2", 1))   # a PASS run is preferred

    def test_renderer_commands_and_run_number_folding(self):
        line = ("18.08.a4 gpu_lock python3 -I /r/tools/gpu_lock.py /o/root/build/x/phosphor --scene procedural --frames 8 "
                "--report /o/rows/18/18.08.a4/r1/q/report.json")
        words = fb._shell_words(line)
        self.assertEqual(fb.renderer_commands(words), [["/o/root/build/x/phosphor", "--scene", "procedural", "--frames", "8", "--report",
                                                         "/o/rows/18/18.08.a4/r1/q/report.json"]])
        script = ["python3", "-I", "/r/tools/gpu_lock.py", "zsh", "-c",
                  "setopt pipefail; /b/phosphor --a 1 --report /o/s/report.json 2>&1 | tee /o/s/log; /b/phosphor --b 2 > /o/x.txt"]
        self.assertEqual(fb.renderer_commands(script), [["/b/phosphor", "--a", "1", "--report", "/o/s/report.json"], ["/b/phosphor", "--b", "2"]])
        self.assertEqual(fb.renderer_commands(["phosphor", "--x"]), [])   # a bare word is not a binary path
        self.assertEqual(fb.o7_path_key("/o/rows/18/18.08.a4/r2/q/report.json"), "/o/rows/18/18.08.a4/r*/q/report.json")
        self.assertEqual(fb.o7_path_key("/o/f16-check/a3/k/report.json"), "/o/f16-check/a*/k/report.json")

    def o7_scope_fixture(self):
        """A battery out folder with an own-folder f16_check run (a script key, a capture with its run_checked status), a direct step in
        plan.txt and a report no command names."""
        out = self.dir / "out"
        reg, check, keys18 = self.o7_fixture()

        def report(rel, alloc, command=None, status=None):
            path = out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"gpu_allocations": alloc}))
            if command is not None:
                (status or path.parent / "engine.log.status.json").write_text(json.dumps({"command": command}))
            return path

        own = out / "rows/18/18.24b1.c1/r1"
        a = report("rows/18/18.24b1.c1/r1/cap/report.json", 40, ["/b/phosphor", "--scene", "s3", "--frames", "8", "--warmup", "0",
                                                               "--capture-linear", str(own / "cap/engine.pfm"), "--report", str(own / "cap/report.json")])
        b = report("rows/20/20.1/r1/clip/x/report.json", 41, ["/b/phosphor", "--scene", "s3", "--frames", "8", "--warmup", "0",
                                                            "--capture-linear", str(out / "rows/20/20.1/r1/clip/x/engine.pfm"),
                                                            "--report", str(out / "rows/20/20.1/r1/clip/x/report.json")])
        c = report("rows/20/20.1/r1/clip/y/report.json", 42, ["/b/phosphor", "--scene", "s4", "--frames", "8",
                                                            "--report", str(out / "rows/20/20.1/r1/clip/y/report.json")])
        d = report("rows/18/18.08.a4/r2/q/report.json", 43)   # the step's second run: plan.txt names r1
        (out / "plan.txt").write_text("18.08.a4 gpu_lock python3 -I /r/tools/gpu_lock.py /o/b/phosphor --scene s5 --frames 8 "
                                      f"--report {out}/rows/18/18.08.a4/r1/q/report.json\n")
        e = report("rows/18/18.08.b1/r1/q/report.json", 44)   # nothing records its command
        z = report("rows/20/20.1/r1/clip/z/report.json", 0, ["/b/phosphor", "--scene", "s6", "--report", str(out / "rows/20/20.1/r1/clip/z/report.json")])
        s = report("rows/18/18.24b1.c1/r1/scr/report.json", 21)
        report("rows/18/18.24b1.c1/r1/scr/control-c1/report.json", 22)
        (own / "results.json").write_text(json.dumps({"family": None, "extra": [], "variant": None, "signal": None, "keys": ["scr", "cap"]}))
        (own / "manifest.json").write_text("{}")
        return reg, check, keys18, out, dict(a=a, b=b, c=c, d=d, e=e, z=z, s=s)

    def test_row_23_twins_every_report_with_a_recorded_command_once_per_distinct_command(self):
        """WP EXCL (owner method 1): the 564 NO-TWIN-F15 reports of attempt 6 (rows/20, build/f16-gate*, row-18 own-folder runs) were never
        judged.  Every non-zero report now takes a twin: of its recorded command (run_checked status, plan.txt), one per distinct twin
        command line, or of its script key's backend (any f16_check output), shared with {CHECK}'s job for the same key and forward."""
        reg, check, keys18, out, r = self.o7_scope_fixture()
        roots = [out / "rows" / "18", out / "rows" / "20", check]
        reports = sorted({*check.rglob("*.json"), *(out / "rows").rglob("*.json")} - {p for p in (out / "rows").rglob("*.json")
                                                                                     if p.name in ("results.json", "manifest.json") or "status" in p.name})
        commands = fb.o7_command_index(roots, out / "plan.txt")
        self.assertEqual(sorted(commands), sorted(fb.o7_path_key(r[k]) for k in "abcdz"))
        rerun = self.dir / "rerun"
        jobs = fb.o7_jobs(reg, check, "/b/phosphor", rerun, keys18, shim="/s/phosphor", roots=roots, reports=reports, commands=commands)
        script = [j for j in jobs if j.kind == "script" and "--control" not in j.argv]
        self.assertEqual([(j.folder, j.covers) for j in script], [("scr", [str(check / "scr"), str(out / "rows/18/18.24b1.c1/r1/scr")])])
        command = {tuple(sorted(Path(c).name if False else str(c) for c in j.covers)) for j in jobs if j.kind == "command"}
        # a and b differ only in their outputs: one twin; c and d are distinct commands; e has none; z allocates nothing
        self.assertEqual(command, {tuple(sorted([str(r["a"]), str(r["b"])])), (str(r["c"]),), (str(r["d"]),)})
        twin_ab = next(j for j in jobs if j.kind == "command" and str(r["a"]) in j.covers)
        self.assertEqual(twin_ab.argv, ["/b/phosphor", "--scene", "s3", "--frames", "8", "--warmup", "0", "--report",
                                        str(rerun / twin_ab.folder / "report.o7.json")])
        self.assertTrue(all(j.cwd is None for j in jobs if j.kind == "command"))   # absolute recorded paths: the twin runs in {ROOT}
        fog = [["/b/phosphor", "--fog-homogeneous", "--volume-oracle", f"/o/{n}/oracle", "--report", f"/o/{n}/report.json"] for n in "xy"]
        self.assertEqual(fb.o7_twin_identity(fog[0]), fb.o7_twin_identity(fog[1]))
        self.assertEqual(fb.o7_twin_identity(fog[0]), ("--fog-homogeneous", "--volume-oracle", f"{fb.O7_TWIN_FOLDER}/report.o7-volume-oracle",
                                                        "--warmup", "0"))
        # 23.1: the twins' verdicts reach every covered report; a late allocation at frame 10 fails (negative control); e is O7-MISSING
        self.write_twin(rerun / twin_ab.folder / "report.o7.json", 2, [(0, "A"), (1, "B")])
        twin_c = next(j for j in jobs if j.kind == "command" and str(r["c"]) in j.covers)
        self.write_twin(rerun / twin_c.folder / "report.o7.json", 3, [(0, "A"), (1, "B"), (10, "Transient heap")])
        self.write_twin(rerun / "scr" / "report.o7.json", 2, [(0, "A"), (1, "B")])
        self.write_twin(rerun / "scr" / "control-c1" / "report.o7.json", 2, [(0, "A"), (1, "B")])
        folders, paths = fb.o7_classes(jobs, check, rerun)
        found = fb.allocations(reports, {"out": out, "root": self.dir / "root", "check": check, "baseline": self.dir / "base"}, folders, paths)
        classes = {e["path"]: e["class"] for e in found.data["entries"]}
        self.assertEqual({k: classes[str(r[k])] for k in "abcdesz"},
                         {"a": "O7-WINDOW", "b": "O7-WINDOW", "c": "O7-LATE", "d": "O7-MISSING", "e": "O7-MISSING", "s": "O7-WINDOW", "z": "PASS"})
        self.assertEqual(classes[str(out / "rows/18/18.24b1.c1/r1/scr/control-c1/report.json")], "O7-WINDOW")
        # rows.json o7_listed names e (with its reason): O7-LISTED, a pass; d's twin did not run (no twin report): O7-MISSING
        listed = {"rows/18/18.08.b1/r*/q/report.json": "the step records no renderer command (test)"}
        found = fb.allocations(reports, {"out": out, "root": self.dir / "root", "check": check, "baseline": self.dir / "base"}, folders, paths, listed)
        classes = {e["path"]: e["class"] for e in found.data["entries"]}
        self.assertEqual((classes[str(r["e"])], classes[str(r["d"])]), ("O7-LISTED", "O7-MISSING"))

    @unittest.skipUnless(shutil.which("zsh"), "the twin runs under zsh, like the battery (macOS); the Linux container has none")
    def test_o7_command_twin_keeps_the_script_prelude(self):
        """Attempt 7b: 18.46c.STEPS-23b-136-* (`zsh -c 'S=$(git worktree list ...)/assets/sponza/Sponza.gltf; setopt pipefail; {BIN} --scene
        "$S" ...'`) got twins that ran `--scene $S` literally (Failed to load glTF: $S).  The plan line's script prelude, assignments and
        setopt only, now precedes the twin under zsh -c; a prelude with any other statement is refused (the twin keeps the plain argv)."""
        out = self.dir / "o"
        report = out / "rows/18/s/report.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"gpu_allocations": 9}))
        script = ("S=$(git worktree list --porcelain | sed -n '1s/^worktree //p')/assets/sponza/Sponza.gltf; setopt pipefail; "
                  f"/b/phosphor --scene \"$S\" --frames 8 --warmup 0 --dump-graph {report.parent}/final.dot --report {report} 2>&1 | tee {report.parent}/e.log")
        self.assertEqual(fb.o7_script_prelude(f"18.46c.S gpu_lock zsh -c {script}", "/b/phosphor"),
                         "S=$(git worktree list --porcelain | sed -n '1s/^worktree //p')/assets/sponza/Sponza.gltf; setopt pipefail")
        self.assertIsNone(fb.o7_script_prelude("x zsh -c rm -rf /o; /b/phosphor --scene \"$S\" --report /o/r.json", "/b/phosphor"))
        self.assertIsNone(fb.o7_script_prelude("x zsh -c S=$(echo 'a; /b/phosphor --report /o/r.json", "/b/phosphor"))   # unbalanced
        (out / "plan.txt").write_text(f"18.46c.S gpu_lock python3 -I /p/tools/gpu_lock.py zsh -c {script}\n")
        commands = fb.o7_command_index([out / "rows"], out / "plan.txt")
        jobs = [j for j in fb.o7_command_jobs([], None, None, self.dir / "step", [report], commands) if j.kind == "command"]
        self.assertEqual(len(jobs), 1)
        argv = jobs[0].argv
        self.assertEqual(argv[:2], ["zsh", "-c"])
        words = shlex.split(argv[2].split("; exec ", 1)[1])
        self.assertEqual(words[:3], ["/b/phosphor", "--scene", "$S"])   # shlex drops the double quotes: zsh expands "$S"
        self.assertIn('--scene "$S"', argv[2])
        self.assertEqual(words[words.index("--dump-graph") + 1], str(self.dir / "step" / "cmd" / jobs[0].key / "report.o7-dump-graph.dot"))
        self.assertTrue(argv[2].startswith("S=$(git worktree list --porcelain | sed -n '1s/^worktree //p')/assets/sponza/Sponza.gltf; setopt pipefail; exec "))
        # the twin really runs the expanded value through zsh (a stand-in binary prints its argv)
        fake = self.dir / "echo.sh"
        fake.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
        fake.chmod(0o755)
        shown = subprocess.run(fb.o7_shell_twin("S=/a/b.gltf; setopt pipefail", [str(fake), "--scene", "$S", "--x", "it's"]),
                               capture_output=True, text=True, check=True).stdout.split("\n")
        self.assertEqual(shown[:4], ["--scene", "/a/b.gltf", "--x", "it's"])
        # negative control: without the prelude the same command keeps the literal word (the attempt 7b twin)
        plain = [j for j in fb.o7_command_jobs([], None, None, self.dir / "step", [report], {k: v[:2] for k, v in commands.items()}) if j.kind == "command"]
        self.assertEqual(plain[0].argv[:3], ["/b/phosphor", "--scene", "$S"])

    def test_o7_status_env_reaches_the_twin(self):
        """Attempt 7b: the F15 tools without a status file (f15_permutations, f15_aniso_lobe_check, f15_chess_validate,
        f15_gi_glass_shadow_check, f16_apple9.sh: 739 O7-MISSING) now write `<log>.status.json`; a recorded "env" (aniso's
        PHOSPHOR_DIAGNOSTIC_DENOISE_* change the run) is exported to the twin, the Metal debug layers are not, a literal argv is never
        expanded."""
        folder = self.dir / "a" / "aniso-flip"
        folder.mkdir(parents=True)
        report = folder / "report.json"
        report.write_text(json.dumps({"gpu_allocations": 4}))
        status = {"command": ["/b/phosphor", "--debug-lighting", "1", "--tag", "$HOME", "--report", str(report)], "returncode": 0,
                  "env": {"PHOSPHOR_DIAGNOSTIC_DENOISE_LOBE": "flip", "MTL_SHADER_VALIDATION": "1"}}
        (folder / "stdout.txt.status.json").write_text(json.dumps(status))
        self.assertEqual(fb.o7_env_prelude(folder / "stdout.txt.status.json"), "export PHOSPHOR_DIAGNOSTIC_DENOISE_LOBE=flip")
        commands = fb.o7_command_index([self.dir / "a"])
        jobs = [j for j in fb.o7_command_jobs([], None, None, self.dir / "step", [report], commands) if j.kind == "command"]
        self.assertEqual(jobs[0].argv[:2], ["zsh", "-c"])
        self.assertTrue(jobs[0].argv[2].startswith("export PHOSPHOR_DIAGNOSTIC_DENOISE_LOBE=flip; exec /b/phosphor --debug-lighting 1 --tag '$HOME' "))
        self.assertNotIn("MTL_", jobs[0].argv[2])
        status["env"]["PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE"] = "pre-pack"   # 7c 23.2: f16_o7_shim.TWIN_ENV_DROP (orders a dropped capture)
        (folder / "stdout.txt.status.json").write_text(json.dumps(status))
        self.assertEqual(fb.o7_env_prelude(folder / "stdout.txt.status.json"), "export PHOSPHOR_DIAGNOSTIC_DENOISE_LOBE=flip")
        # negative control: the same status without env keeps the plain argv twin
        status.pop("env")
        (folder / "stdout.txt.status.json").write_text(json.dumps(status))
        jobs = [j for j in fb.o7_command_jobs([], None, None, self.dir / "step", [report], fb.o7_command_index([self.dir / "a"])) if j.kind == "command"]
        self.assertEqual(jobs[0].argv[:4], ["/b/phosphor", "--debug-lighting", "1", "--tag"])
        # the tools write the record beside their log (source check: the battery cannot run them without a GPU)
        for tool, needle in (("f15_permutations.py", 'log.with_suffix(log.suffix + ".status.json")'),
                             ("f15_chess_validate.py", 'log.with_suffix(log.suffix + ".status.json")'),
                             ("f15_gi_glass_shadow_check.py", '"engine.log.status.json"'),
                             ("f15_aniso_lobe_check.py", '"stdout.txt.status.json"'), ("f16_apple9.sh", "$O/$k-$fam.log.status.json")):
            self.assertIn(needle, (Path(fb.__file__).parent / tool).read_text(), tool)

    def test_engine_reports_found_by_content(self):
        """Attempt 7b, coordinator decision (method 1): 23.1 classes every engine report whatever its name -- 1219 with allocations > 0 were
        outside REPORT_PATTERNS (18.39.d A-hdr.json, decal / pyr-checker captures, the STEPS flagged.json).  An engine report starts with
        "schema_version" and has a top-level "gpu_allocations" in its first ENGINE_REPORT_HEAD bytes; twins, status files and other tool
        outputs are not reports, and a large file is never read past its head."""
        d = self.dir / "scan"
        d.mkdir()
        engine = {"schema_version": 13, "bench": "b", "frames": 8, "gpu_allocations": 3, "passes": []}
        files = {
            "sub/A-hdr.json": json.dumps(engine, indent=2),                    # an engine report under another name
            "flagged.json": json.dumps(engine),                                 # compact form
            "report.json": json.dumps({"gpu_allocations": 0}),                  # a REPORT_PATTERNS name stays a report
            "sub/A-hdr.o7.json": json.dumps(engine, indent=2),                  # a twin
            "sub/A-hdr.log.status.json": json.dumps({"command": ["x"]}),        # a status file
            "summary.json": json.dumps({"keys": [], "gpu_allocations": 3, "schema_version": 1}),   # a tool output: schema not first
            "nested.json": json.dumps({"schema_version": 2, "runs": [{"x": 1}]}),                   # no top-level allocations
            "big.json": json.dumps({"schema_version": 13, "pad": "x" * (fb.ENGINE_REPORT_HEAD + 10), "gpu_allocations": 3}),
            "notes.txt": json.dumps(engine),
        }
        for rel, text in files.items():
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_text(text)
        found = sorted(str(p.relative_to(d)) for p in fb.find_reports(d))
        self.assertEqual(found, ["flagged.json", "report.json", "sub/A-hdr.json"])
        self.assertEqual([fb._reports_of(d)[i].name for i in range(3)], ["flagged.json", "report.json", "A-hdr.json"])
        reads = []
        real_open = Path.open

        def counting_open(path, mode="r", *args, **kwargs):
            handle = real_open(path, mode, *args, **kwargs)
            if path.name == "big.json":
                original = handle.read
                handle.read = lambda size=-1, _o=original: (reads.append(size), _o(size))[1]
            return handle
        with unittest.mock.patch.object(Path, "open", counting_open):
            self.assertFalse(fb.is_engine_report(d / "big.json"))
        self.assertEqual(reads, [fb.ENGINE_REPORT_HEAD])   # the head only, never a full read or parse

    def test_o7_logged_argv_and_plan_backend_runs(self):
        """Attempt 7b: the patch-run judges (run_controls.py) keep no status file but start each renderer log with `$ <argv>` (182 reports
        of 18.46c.CTRL-29-g5 / CTRL-09a-d3 / CTRL-09b1-f3 were O7-MISSING), and plan.txt lines start backend runs directly (OIT5-f / -g's
        tools/f16_activation_gate.sh, STEPS2-20a's tools/f16_reactive_check.sh on a patch-run tree).  The logged argv is indexed; a plan
        backend run of the HEAD binary is re-run through the shim, one of a binary rows.json o7_binaries names is listed."""
        out = self.dir / "out"
        phase = self.dir
        reg = synth_registry({"scr": spec(None, kind="script", scene=None, script="tools/a.sh", rig="r")})
        head, patched = str(out / "root/build/release/phosphor"), str(phase / "build/f16-patch-cache/x-y/root/build/release/phosphor")

        def report(rel, alloc):
            path = out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"gpu_allocations": alloc}))
            return path

        logged = report("rows/18/18.46c.CTRL-1/r1/arm/check/k/report.json", 30)
        (logged.parent / "engine.log").write_text(f"$ {head} --scene procedural --frames 8 --warmup 0 --report {logged}\n[INFO] ...\nEXIT 0\n")
        noise = report("rows/18/18.46c.CTRL-1/r1/arm/check/n/report.json", 31)
        (noise.parent / "engine.log").write_text(f"[INFO] {head} --report {noise}\n")   # not an argv line: not indexed
        a = report("rows/18/18.46c.G-a/r1/g/report.json", 12)
        b = report("rows/18/18.46c.G-b/r1/g/report.json", 13)
        (out / "plan.txt").write_text(f"18.46c.G-a gpu_lock python3 -I /p/tools/gpu_lock.py zsh -c zsh tools/a.sh {head} {a.parent} r --control c1\n"
                                      f"18.46c.G-b gpu_lock python3 -I /p/tools/gpu_lock.py zsh tools/a.sh {patched} {b.parent} r\n")
        roots = [out / "rows" / "18"]
        commands = fb.o7_command_index(roots, out / "plan.txt", cwds=(out / "root",))
        self.assertEqual(sorted(commands), [fb.o7_path_key(logged)])
        self.assertEqual(commands[fb.o7_path_key(logged)][0], [head, "--scene", "procedural", "--frames", "8", "--warmup", "0", "--report", str(logged)])
        binaries = {"build/f16-patch-cache/*/phosphor": "a patch-run tree (test)"}
        base = {"out": out, "root": out / "root", "phase": phase}
        jobs = fb.o7_jobs(reg, None, head, self.dir / "step", [], shim="/s/phosphor", roots=roots, reports=[logged, noise, a, b],
                          commands=commands, binaries=binaries, base=base, plan=out / "plan.txt")
        kinds = sorted((j.kind, tuple(Path(c).relative_to(out).as_posix() for c in j.covers)) for j in jobs)
        self.assertEqual(kinds, [("command", ("rows/18/18.46c.CTRL-1/r1/arm/check/k/report.json",)),
                                 ("listed", ("rows/18/18.46c.G-b/r1/g/report.json",)),
                                 ("script", ("rows/18/18.46c.G-a/r1/g",))])
        rec = next(j for j in jobs if j.kind == "script")
        self.assertEqual(rec.argv[:3] + rec.argv[4:], ["zsh", "tools/a.sh", "/s/phosphor", "r", "--control", "c1"])
        self.assertEqual(next(j for j in jobs if j.kind == "listed").why, "a patch-run tree (test)")
        # without plan.txt the backend runs are unknown and the logged-argv report keeps its twin (the attempt 7b behaviour for G-a / G-b)
        jobs = fb.o7_jobs(reg, None, head, self.dir / "step", [], shim="/s/phosphor", roots=roots, reports=[logged, noise, a, b],
                          commands=commands, binaries=binaries, base=base)
        self.assertEqual(sorted(j.kind for j in jobs), ["command"])

    def test_o7_program_names_relative_to_the_phase_worktree_and_the_manifest_patterns(self):
        """Attempt 7b: 8.24.d2 ran `--binary build/f16-base/phosphor` from the battery's cwd, the phase worktree, and the patch-run trees live
        in {PHASE}/build/f16-patch-cache: their absolute programs matched no rows.json o7_binaries pattern (3 O7-NOTRACE twins of the
        pre-F16 base binary, 9 twins of patched binaries).  A program is named relative to {ROOT}, then {OUT}, then {PHASE}; the shipped
        rows.json lists the base and patch-cache builds and still twins the HEAD builds."""
        import fnmatch
        phase = Path("/w/phase")
        base = {"out": phase / "build/out.noindex", "root": phase / "build/out.noindex/root", "phase": phase}
        names = {k: fb.o7_program_name(str(v), base) for k, v in {
            "base": phase / "build/f16-base/phosphor", "patch": phase / "build/f16-patch-cache/fc606f6c61c2-83bcfaa0048d/root/build/f16-reference/phosphor",
            "marker": phase / "build/out.noindex/markers/pre-10/root/build/f16-reference/phosphor",
            "head": phase / "build/out.noindex/root/build/release/phosphor", "ref": phase / "build/out.noindex/root/build/f16-reference/phosphor",
            "elsewhere": Path("/x/phosphor")}.items()}
        self.assertEqual(names, {"base": "build/f16-base/phosphor", "patch": "build/f16-patch-cache/fc606f6c61c2-83bcfaa0048d/root/build/f16-reference/phosphor",
                                 "marker": "markers/pre-10/root/build/f16-reference/phosphor", "head": "build/release/phosphor",
                                 "ref": "build/f16-reference/phosphor", "elsewhere": "/x/phosphor"})
        binaries = json.loads((Path(fb.__file__).parent / "f16_battery" / "rows.json").read_text())["o7_binaries"]
        listed = {k for k, name in names.items() if any(fnmatch.fnmatchcase(name, pattern) for pattern in binaries)}
        self.assertEqual(listed, {"base", "patch", "marker"})   # the HEAD builds (release, f16-reference) and an unknown binary keep twins

    def test_a_command_of_another_binary_is_listed_by_rows_json_o7_binaries_not_twinned(self):
        """WP EXCL: a marker worktree's pre-ticket build (a negative control that must fail) and an F15 base build are not the HEAD binary:
        rows.json o7_binaries names them, their reports are O7-LISTED with the reason; an unnamed other binary still gets its twin."""
        out = self.dir / "out"
        rows = {}
        for name, program in (("m", out / "markers/pre-09b/root/build/f16-reference/phosphor"), ("b", "build/f16-base-41/phosphor"),
                              ("h", out / "root/build/release/phosphor"), ("x", out / "elsewhere/phosphor")):
            folder = out / "rows/18" / f"18.{name}" / "r1" / "k"
            folder.mkdir(parents=True)
            (folder / "report.json").write_text(json.dumps({"gpu_allocations": 9}))
            (folder / "engine.log.status.json").write_text(json.dumps({"command": [str(program), "--frames", "8", "--report", str(folder / "report.json")]}))
            rows[name] = folder / "report.json"
        (out / "root").mkdir(exist_ok=True)
        roots = [out / "rows" / "18"]
        commands = fb.o7_command_index(roots, cwds=(out / "root",))
        binaries = {"markers/*/phosphor": "a marker's pre-ticket build (test)", "build/f16-base*/phosphor": "an F15 base build (test)"}
        base = {"out": out, "root": out / "root"}
        rerun = self.dir / "rerun"
        jobs = fb.o7_jobs(synth_registry({}), None, "/b/phosphor", rerun, [], reports=sorted(rows.values()), commands=commands, binaries=binaries,
                          base=base)
        listed = {j.key: (j.covers, j.why) for j in jobs if j.kind == "listed"}
        self.assertEqual(listed, {"markers/pre-09b/root/build/f16-reference/phosphor": ([str(rows["m"])], "a marker's pre-ticket build (test)"),
                                  "build/f16-base-41/phosphor": ([str(rows["b"])], "an F15 base build (test)")})
        self.assertEqual(sorted(c for j in jobs if j.kind == "command" for c in j.covers), sorted([str(rows["h"]), str(rows["x"])]))
        _, paths = fb.o7_classes(jobs, None, rerun)
        found = fb.allocations(sorted(rows.values()), {**base, "check": None, "baseline": self.dir / "base"}, {}, paths)
        classes = {Path(e["path"]).parent.parent.parent.name: e["class"] for e in found.data["entries"]}
        self.assertEqual(classes, {"18.m": "O7-LISTED", "18.b": "O7-LISTED", "18.h": "O7-MISSING", "18.x": "O7-MISSING"})   # h, x: no twin ran
        self.assertIn("an F15 base build (test)", next(e["detail"] for e in found.data["entries"] if e["path"] == str(rows["b"])))
        # negative control: without o7_binaries the marker's and the base build's commands are twinned like any other
        jobs = fb.o7_jobs(synth_registry({}), None, "/b/phosphor", rerun, [], reports=sorted(rows.values()), commands=commands, base=base)
        self.assertEqual([j.kind for j in jobs], ["command"] * 4)
        data = fb.ManifestData()
        self.assertEqual(fb._read_rows(data, {"schema": fb.SUPPORT_SCHEMAS["rows.json"], "o7_binaries": binaries})["o7_binaries"], binaries)
        self.assertEqual(data.problems, [])
        for bad in ({"markers/*": "why"}, {"/abs/phosphor": "why"}, {"build/x/phosphor": ""}):
            data = fb.ManifestData()
            fb._read_rows(data, {"schema": fb.SUPPORT_SCHEMAS["rows.json"], "o7_binaries": bad})
            self.assertTrue(any("o7_binaries" in problem for problem in data.problems), (bad, data.problems))

    def test_rows_json_o7_listed_is_read_and_checked(self):
        data = fb.ManifestData()
        rows = fb._read_rows(data, {"schema": fb.SUPPORT_SCHEMAS["rows.json"], "o7_listed": {"rows/18/18.x/r*/report.json": "why"}})
        self.assertEqual(rows["o7_listed"], {"rows/18/18.x/r*/report.json": "why"})
        self.assertEqual(data.problems, [])
        for bad in ({"rows/18/x": ""}, {"elsewhere/report.json": "why"}, {"rows/18/x": "a\nb"}, ["rows/18/x"]):
            data = fb.ManifestData()
            fb._read_rows(data, {"schema": fb.SUPPORT_SCHEMAS["rows.json"], "o7_listed": bad})
            self.assertTrue(any("o7_listed" in problem for problem in data.problems), (bad, data.problems))

    def test_o7_keys_adds_the_script_keys_of_rows_19_and_22(self):
        reg = synth_registry({"cap": spec(None, kind="oit-blend", scene="s1"),
                              "scr": spec(None, kind="script", scene=None, script="tools/a.sh", rig="r")})
        parts = {18: [fb.Invocation(step_id="18.1", only=["cap", "scr"], extras=["--no-pipeline-archive"])],
                 19: [fb.Invocation(step_id="19.1", only=["cap", "scr"], family="apple9", extras=["--no-pipeline-archive"])],
                 22: [fb.Invocation(step_id="22.1", only=["cap", "scr"], validate=True),
                      fb.Invocation(step_id="22.1.api", only=["scr"], api_only=True),
                      fb.Invocation(step_id="22.1.sv", only=["scr"], validate=True, shader_rt=True)]}
        stub = types.SimpleNamespace(partition=lambda row: parts[row], manifest=types.SimpleNamespace(steps={}), registry=reg)
        self.assertEqual(fb.Battery.o7_keys(stub),
                         [("cap", None, None, None, ("--no-pipeline-archive",), False), ("scr", None, None, None, ("--no-pipeline-archive",), False),
                          ("scr", None, None, "apple9", ("--no-pipeline-archive",), False), ("scr", None, None, None, (), True)])

    def test_without_options_drops_each_option_with_its_values_only(self):
        argv = ["/b", "--frames", "8", "--export-fog", "/o/fog", "--no-ui", "--volume-oracle", "/o/v", "--report", "/o/r.json"]
        self.assertEqual(fb.without_options(argv, ("--export-fog", "--volume-oracle")), ["/b", "--frames", "8", "--no-ui", "--report", "/o/r.json"])
        self.assertEqual(fb.without_options(argv, ()), argv)

    def test_row_23_2_plan_line(self):
        lines = self.plan_lines()
        self.assertIn("23.2 gpu_lock o7: a first-use window twin (--warmup 0, allocation trace) per distinct recorded renderer command and per script key and forward (every f16_check output), for every non-zero report, chosen after row 18", lines)


# --- T22 ----------------------------------------------------------------------------------------------------------------------------
class Row24Tests(TmpCase):
    def test_row_24_refuses_without_the_floor_archive_step(self):
        self.out.mkdir()
        (self.out / "steps.txt").write_text("10:00:00 row 25 step 25.2 r1 exit 1 FAIL floor archive build\n")
        code, _, err = run_main(["run", str(self.out), "--repo", str(REPO), "--manifest", str(self.empty_manifest), "--row", "24"])
        self.assertEqual(code, 2)
        self.assertIn("25.2", err)

    def test_row_24_refuses_without_the_floor_archive_file(self):
        self.out.mkdir()
        (self.out / "steps.txt").write_text("10:00:00 row 25 step 25.2 r1 exit 0 PASS floor archive build\n")
        code, _, err = run_main(["run", str(self.out), "--repo", str(REPO), "--manifest", str(self.empty_manifest), "--row", "24"])
        self.assertEqual(code, 2)
        self.assertIn("phosphor-archive.metallib", err)

    def test_row_24_plan_has_the_gate_and_costs_steps(self):
        lines = self.plan_lines("--row", "24")
        ids = [line.split()[0] for line in lines if re.match(r"^24\.", line)]
        self.assertEqual(ids[:2], ["24.pre0", "24.pre1"])   # closure round: the quiet-machine refusal comes first
        self.assertTrue(any("gate-direct" not in line and "f16_gates.py --ticket 01a --only 01a-QUIET" in line for line in lines))
        self.assertTrue(any("--control a-arm-clean --only 4" in line for line in lines))
        self.assertTrue(any("--known-cost 386" in line for line in lines))
        self.assertTrue(any(line.startswith("24.") and "f16_costs.py summarize" in line for line in lines))


# --- battery triage 2026-12-03: --step (targeted rerun: rows 0-1, the named steps, their row pauses, only the markers they use) ----------
class O7Rules7c(TmpCase):
    """7c 23.2 (orchestrator decisions 1-5 and the --o7-only re-run, 2026-12-18): each rule with its negative controls -- a new label, a
    wrong count, or the same allocation outside the declared frames stays O7-LATE."""

    def twin(self, name, items, bench=None):
        """A twin whose log keeps `items` in order: (frame, label[, bytes]) allocations (a label starting `placement heap` is written
        unquoted, as gpu_memory.cpp does) and plain lines; the report counts the allocations."""
        folder = self.dir / "t7" / name
        folder.mkdir(parents=True, exist_ok=True)
        lines, n = [], 0
        for item in items:
            if isinstance(item, str):
                lines.append(item)
                continue
            n += 1
            frame, label, size = (*item, 64) if len(item) == 2 else item
            text = f"{label} {size} bytes" if label == "placement heap" else f"Buffers '{label}' {size} bytes"
            lines.append(f"[INFO] [t] gpu_memory.cpp:170: GPU allocation {n} (frame {frame}): {text}")
        report = folder / "report.o7.json"
        report.write_text(json.dumps({"gpu_allocations": n, **({"bench": bench} if bench else {})}))
        Path(f16_o7_shim.twin_log(report)).write_text("\n".join([*lines, "EXIT 0"]) + "\n")
        return fb.o7_twin_verdict(report, f16_o7_shim.twin_log(report))

    WINDOW = [(0, "A"), (1, "B")]
    GATE = "TRANSPARENCY-GATE held-frames 0 | applies 1 | applied-absent-frames 0 | uncovered-blend-frames 0 | activation-allocations {}"

    @staticmethod
    def toggles(*frames):
        return [f"[INFO] [t] engine.cpp:1613: Bench toggle (frame {f})" for f in frames]

    @staticmethod
    def listed(*pairs):
        return [f"TRANSPARENCY-ACTIVATION frame {f} | allocations {n} | measured 1" for f, n in pairs]

    def test_every_listed_activation_with_its_own_toggle(self):
        first = [(149, "Transparency counters")]
        grow = [(300, "Meshlet transparent order ICB"), (300, "Meshlet transparent order ICB")]
        got = {
            "later": self.twin("later", [*self.WINDOW, *first, *grow, *self.toggles(149, 300), *self.listed((149, 1), (300, 2)), self.GATE.format(3)]),
            # negatives: the listing counts 3, the frame allocates 2; a label no activation allocates; no toggle of its own on frame 300
            "count": self.twin("count", [*self.WINDOW, *first, *grow, *self.toggles(149, 300), *self.listed((149, 1), (300, 3)), self.GATE.format(4)]),
            "foreign": self.twin("foreign", [*self.WINDOW, *first, grow[0], (300, "Hi-Z history"), *self.toggles(149, 300),
                                             *self.listed((149, 1), (300, 2)), self.GATE.format(3)]),
            "no-toggle": self.twin("no-toggle", [*self.WINDOW, *first, *grow, *self.toggles(149), *self.listed((149, 1), (300, 2)), self.GATE.format(3)]),
        }
        self.assertEqual({k: v[0] for k, v in got.items()}, {"later": "O7-ACTIVATION", "count": "O7-LATE", "foreign": "O7-LATE", "no-toggle": "O7-LATE"})
        self.assertIn("later listed activations (own toggle, exact count): frame 300: Meshlet transparent order ICB x2", got["later"][1])
        # decision 5 stays: the blend-gate-off control's T1+1 transient heap (listed, no toggle of its own) is outside the first activation
        facts = {}
        report = self.dir / "t7" / "gate-off" / "report.o7.json"
        self.twin("gate-off", [*self.WINDOW, (119, "Transparency counters"), (120, "Transient heap"), *self.toggles(119, 239),
                               *self.listed((119, 1), (120, 1)), self.GATE.format(2).replace("applied-absent-frames 0", "applied-absent-frames 1")])
        verdict = fb.o7_twin_verdict(report, f16_o7_shim.twin_log(report), facts=facts)
        self.assertEqual(verdict[0], "O7-LATE")
        self.assertEqual(facts["outside"], [(120, "Transient heap")])

    def test_lobe_guide_and_its_placement_heaps_inside_a_counted_activation(self):
        guide = [(29, "placement heap"), (29, "Lobe guide")] * 3
        got = {"counted": self.twin("counted", [*self.WINDOW, *guide, *self.toggles(29), *self.listed((29, 6)), self.GATE.format(6)]),
               "miscounted": self.twin("miscounted", [*self.WINDOW, *guide, *self.toggles(29), *self.listed((29, 3)), self.GATE.format(3)])}
        self.assertEqual({k: v[0] for k, v in got.items()}, {"counted": "O7-ACTIVATION", "miscounted": "O7-LATE"})
        self.assertIn("6 allocation(s) inside it, the listing counts 3", got["miscounted"][1])

    def test_first_gpu_scene_check_readbacks(self):
        check = lambda f: f"GPU-SCENE frame {f} | slots 610 | instances ok (0)"   # noqa: E731
        readbacks = [(10, "Scene check instances"), (10, "Scene check visible")]
        got = {"first": self.twin("first", [*self.WINDOW, *readbacks, check(9), check(19)]),
               # negatives: a later check allocating again, an unrelated label on the check frame
               "later": self.twin("later", [*self.WINDOW, *readbacks, check(9), (20, "Scene check instances"), check(19)]),
               "foreign": self.twin("foreign", [*self.WINDOW, *readbacks, (10, "Hi-Z history"), check(9)])}
        self.assertEqual({k: v[0] for k, v in got.items()}, {"first": "O7-CHECK", "later": "O7-LATE", "foreign": "O7-LATE"})
        self.assertIn("LATE: frame 20: Scene check instances", got["later"][1])

    def test_scripted_edits_own_reallocations_only(self):
        probe = "Full static scene probe slots"
        unroute = "ROUTE-LATE declared unroute-frame 20"
        reload = "Shaders reloaded: generation 1, 143 pipelines swapped"
        decal = "Decal validation: decal-attached-orphan-reuse"
        rig = "RT-PROXY-TRANSITION emissive mesh 2 applied 1 promoted 1 forced_full 1 | PASS"
        promote = "RT: material assignment promotes protected meshes to full geometry"
        rt = [(0, "RT BLAS"), (0, "RT readback"), (0, "Depth (memoryless)", 0), (1, "RT compacted BLAS")]
        reloaded = [promote, (8, "RT BLAS"), (9, "RT compacted BLAS"), (9, "Depth (memoryless)", 0), (12, "RT readback")]
        got = {
            "unroute": self.twin("unroute", [(0, probe), (1, "B"), unroute, (20, probe)]),
            "unroute-new": self.twin("unroute-new", [(0, probe), (1, "B"), unroute, (20, "New table")]),
            "unroute-outside": self.twin("unroute-outside", [(0, probe), (1, "B"), unroute, (23, probe)]),
            "reload": self.twin("reload", [(0, "IFT"), (1, "B"), reload, (7, "IFT"), (9, "IFT")]),
            "reload-outside": self.twin("reload-outside", [(0, "IFT"), (1, "B"), reload, (7, "IFT"), (10, "IFT")]),
            "decal": self.twin("decal", [(0, "Scene instances"), (1, "RT TLAS"), (61, "Scene instances"), (63, "RT TLAS")], bench=decal),
            "decal-outside": self.twin("decal-outside", [(0, "Scene instances"), (1, "RT TLAS"), (61, "Scene instances"), (64, "RT TLAS")], bench=decal),
            "decal-other-bench": self.twin("decal-other-bench", [(0, "Scene instances"), (1, "B"), (61, "Scene instances")], bench="Decal validation: x"),
            "proxy": self.twin("proxy", [rig, *rt, (2, "Depth (memoryless)", 0), *reloaded, (9, "Graph memoryless", 0)]),
            "proxy-new": self.twin("proxy-new", [rig, *rt, *reloaded, (9, "Graph memoryless", 64)]),
            "proxy-outside": self.twin("proxy-outside", [rig, *rt, *reloaded, (13, "RT readback")]),
            "promote-without-rig": self.twin("promote-without-rig", [*rt, *reloaded]),
        }
        self.assertEqual({k: v[0] for k, v in got.items()},
                         {"unroute": "O7-EDIT", "unroute-new": "O7-LATE", "unroute-outside": "O7-LATE", "reload": "O7-EDIT",
                          "reload-outside": "O7-LATE", "decal": "O7-EDIT", "decal-outside": "O7-LATE", "decal-other-bench": "O7-LATE", "proxy": "O7-EDIT",
                          "proxy-new": "O7-LATE", "proxy-outside": "O7-LATE", "promote-without-rig": "O7-LATE"})
        self.assertIn("route unroute frame 20 frames 20-22): frame 20: Full static scene probe slots", got["unroute"][1])
        self.assertIn("proxy-transition RT reload frame 8, compaction 9 frames 8-12", got["proxy"][1])
        self.assertIn("LATE: frame 9: Graph memoryless", got["proxy-new"][1])
        self.assertIn("LATE: frame 13: RT readback", got["proxy-outside"][1])
        for name, verdict in got.items():
            self.assertEqual(verdict[0] in fb.FAIL_CLASSES, verdict[0] == "O7-LATE", name)

    def test_declared_expected_late_report(self):
        name = "rows/06/6.46c.X-ctl/r*/c/report.json"
        specs = {name: {"o7_expect": "late", "frames": [16, 32], "why": "loads inside the measured window"}}
        covers = [self.dir / "rows/06/6.46c.X-ctl/r1/c/report.json"]
        base = {"out": self.dir}

        def judged(label, items):
            facts = {}
            self.twin(label, items)
            report = self.dir / "t7" / label / "report.o7.json"
            return fb.o7_expected_report(fb.o7_twin_verdict(report, f16_o7_shim.twin_log(report), facts=facts), covers, specs, base, facts)

        loads = [(0, "Indices"), (1, "Mesh infos")]
        got = {"pinned": judged("pinned", [*loads, (16, "Indices"), (32, "Indices"), (32, "Mesh infos")]),
               # negatives: a missing switch frame, a label the first load never allocated, a twin that stopped failing
               "frames": judged("frames", [*loads, (16, "Indices")]),
               "new": judged("new", [*loads, (16, "Indices"), (32, "Other")]),
               "window": judged("window", loads)}
        self.assertEqual({k: v[0] for k, v in got.items()}, {"pinned": "O7-EXPECTED-LATE", "frames": "O7-CONTROL-BROKEN",
                                                             "new": "O7-CONTROL-BROKEN", "window": "O7-CONTROL-BROKEN"})
        self.assertIn("loads inside the measured window", got["pinned"][1])
        facts = {}
        report = self.dir / "t7" / "pinned" / "report.o7.json"
        plain = fb.o7_twin_verdict(report, f16_o7_shim.twin_log(report), facts=facts)
        self.assertEqual(fb.o7_expected_report(plain, [self.dir / "rows/06/other/r1/report.json"], specs, base, facts), plain)   # not named
        # rows.json: the real declaration loads; malformed ones are refused
        data = fb.ManifestData()
        self.assertEqual(fb._read_rows(data, {"schema": fb.SUPPORT_SCHEMAS["rows.json"], "o7_expected_reports": specs})["o7_expected_reports"], specs)
        self.assertEqual(data.problems, [])
        for bad in ({name: {**specs[name], "frames": []}}, {name: {**specs[name], "frames": [32, 16]}}, {name: {**specs[name], "frames": [1]}},
                    {name: {**specs[name], "o7_expect": "none"}}, {"x/" + name: specs[name]}, {name: {"o7_expect": "late", "frames": [16]}}):
            data = fb.ManifestData()
            fb._read_rows(data, {"schema": fb.SUPPORT_SCHEMAS["rows.json"], "o7_expected_reports": bad})
            self.assertTrue(any("o7_expected_reports" in problem for problem in data.problems), bad)
        real = fb.load_manifest(Path(fb.__file__).parent / "f16_battery").o7_expected_reports
        self.assertEqual(real["rows/06/6.46c.STEPS-14a-d12-measured-ctl/r*/c/report.json"]["frames"], [16, 32, 48])

    def test_o7_only_links_the_other_jobs_to_the_previous_run(self):
        previous, folder = self.dir / "r1", self.dir / "r2"
        jobs = [fb.O7Job("pyr", "script", "pyr", ["zsh", "x.sh", "/s", str(folder / "pyr"), "r"]),
                fb.O7Job("pyr", "script", "pyr", ["zsh", "x.sh", "/s", str(folder / "pyr" / "control-c"), "r", "--control", "c"]),
                fb.O7Job("pyr@apple9", "script", "family-apple9/pyr@apple9", ["zsh", "x.sh", "/s", str(folder / "family-apple9/pyr@apple9"), "r"]),
                fb.O7Job("decal", "script", "decal", ["zsh", "x.sh", "/s", str(folder / "decal"), "r"]),
                fb.O7Job("c1", "command", "cmd/aaa", ["/b/phosphor"]), fb.O7Job("c2", "command", "cmd/bbb", ["/b/phosphor"]),
                fb.O7Job("base", "listed", "", [], why="a base binary")]
        for sub in ("pyr", "family-apple9/pyr@apple9", "decal", "cmd/aaa", "cmd/bbb"):
            (previous / sub).mkdir(parents=True)
        seeded, source = fb.o7_seed_jobs(jobs, ("pyr", "*/pyr@*", "cmd/bbb"), previous, folder)
        self.assertEqual((seeded, source), ({4, 5}, previous))
        self.assertEqual(os.readlink(folder / "decal"), str(previous / "decal"))
        self.assertEqual(os.readlink(folder / "cmd" / "aaa"), str(previous / "cmd" / "aaa"))
        for sub in ("pyr", "family-apple9/pyr@apple9", "cmd/bbb"):   # re-run: not linked
            self.assertFalse((folder / sub).exists() or (folder / sub).is_symlink(), sub)
        with self.assertRaises(fb.UsageError):
            fb.o7_seed_jobs(jobs, ("pyr-typo",), previous, self.dir / "r3")
        with self.assertRaises(fb.UsageError):
            fb.o7_seed_jobs(jobs, ("pyr",), None, self.dir / "r4")


class StepFilter(unittest.TestCase):
    def test_selected_rows_follow_the_steps(self):
        self.assertEqual(fb.selected_rows(fb.Options(rows=(1,), steps=("6.14a.e9", "13.2"))), [0, 1, 6, 13])
        with self.assertRaises(fb.UsageError):
            fb.selected_rows(fb.Options(steps=("bad",)))
        with self.assertRaises(fb.UsageError):
            fb.selected_rows(fb.Options(steps=("24.1", "6.1")))

    def test_explicit_rows_stay_whole(self):
        self.assertEqual(fb.selected_rows(fb.Options(from_row=18, rows=(1,), steps=("6.14a.e9",))), [0, 1, 6, 18, 19, 20, 21, 22, 23, 25, 26])
        text = Path(fb.__file__).read_text()
        self.assertIn("item.row in (0, 1) or item.row in whole or item.id in wanted", text)


# --- battery triage 2026-12-02: 10.10 builds f6_check's references from the same Debug build and judges every line ---------------------
class F6Lines(unittest.TestCase):
    TEXT = "ok: ctest\nok: visual_check mesh --meshlet-cull two-phase\nok: forced overflow bench 7: full frame via the indexed fallback\nf6 check: all pass\n"

    def test_all_ok_passes_and_every_fail_line_is_judged(self):
        self.assertEqual(fb.a_f6_lines(None, None, 0, None, {}, self.TEXT), [])
        for bad in ("FAIL: visual_check mesh --meshlet-cull two-phase: bench 1: 3 of 9 pixels differ",
                    "FAIL: forced overflow bench 8: 1 of 9 pixels differ (tolerance 0), max delta 67, PSNR 79.74 dB, 0 messages",
                    "FAIL: references missing: take build/reference-f6base", "FAIL: meshlet self-check bench 7: exit 1"):
            self.assertEqual(len(fb.a_f6_lines(None, None, 0, None, {}, self.TEXT + bad + "\n")), 1, bad)

    def test_step_takes_its_references_from_the_debug_build(self):
        text = Path(fb.__file__).read_text()
        self.assertIn("bash tools/visual_check.sh {DEBUG} $R/base --update", text)
        self.assertIn("EXTRA_ARGS='--geometry-path mesh --meshlet-cull off' bash tools/visual_check.sh {DEBUG} $R/mesh --update", text)
        self.assertIn("F6_REFERENCE_BASE=$R/base F6_REFERENCE_MESH=$R/mesh zsh tools/f6_check.sh {DEBUG} {B} --quick", text)
        self.assertNotIn("build/reference-f6base\",", text.split("@row_builder(10)")[1].split("@row_builder(11)")[0])



class SponzaLinks(TmpCase):
    """Battery attempt 4 (2026-12-04): 1.5 and a marker's release-link step link assets/sponza to the main checkout's."""

    def fake(self):
        import types
        main, root, phase = self.dir / "main", self.dir / "root", self.dir / "phase"
        (main / "assets" / "sponza").mkdir(parents=True)
        (root / "build" / "f16-reference").mkdir(parents=True)
        for name in fb.INPUT_LINKS:
            (phase / "build" / name).mkdir(parents=True)
        ctx = types.SimpleNamespace(root=root, phase=phase, marker_root=lambda: root)
        battery = types.SimpleNamespace(ctx=ctx, main_checkout=lambda: str(main), ctx_for=lambda step: ctx)
        return battery, main, root

    def test_the_root_and_a_marker_root_get_the_link_and_a_wrong_one_is_refused(self):
        battery, main, root = self.fake()
        ok, text = fb.b_links(battery, None, None, None)
        self.assertTrue(ok, text)
        link = root / "assets" / "sponza"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), str(main / "assets" / "sponza"))
        self.assertTrue(fb.b_links(battery, None, None, None)[0])  # idempotent
        ok, text = fb.b_marker_links(battery, None, None, None)  # the marker root is the same folder here: the link is accepted as is
        self.assertTrue(ok, text)
        # control: a link to another target is a problem, never replaced
        link.unlink()
        link.symlink_to(self.dir)
        ok, text = fb.b_links(battery, None, None, None)
        self.assertFalse(ok)
        self.assertIn("expected " + str(main / "assets" / "sponza"), text)
        self.assertFalse(fb.b_marker_links(battery, None, None, None)[0])
        self.assertEqual(os.readlink(link), str(self.dir))


# --- F16.46 GPU hold ------------------------------------------------------------------------------------------------------------------
HOLD_PROBE = """import fcntl, os, subprocess, sys
build = subprocess.run([sys.executable, "-I", sys.argv[1], "run", "--weight", "1", "--try", "--holder", "probe-build", "--", "true"],
                       capture_output=True).returncode
fd = os.open(os.environ["F16_GPU_LOCK_FILE"], os.O_RDWR | os.O_CREAT, 0o666)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    raw = "free"
except OSError:
    raw = "held"
print(f"weight {os.environ.get('F16_HEAVY_LOCK_WEIGHT')} build-try {build} raw-gpu-flock {raw}")
"""


class GpuHold(TmpCase):
    """F16.46 (WP EXCL review, coordinator decision 2026-12-07): every GPU job of a correctness row runs inside `tools/heavy_lock.py run
    --weight 2`, so no build (weight 1) overlaps it (module docstring "GPU hold")."""

    def setUp(self):
        super().setUp()
        # Closure attempt 7 (WP D1, device run of 10.10): these cases test a process that holds no GPU lock yet; the battery runs
        # f6_check's ctest inside its weight-2 GPU hold, whose F16_HEAVY_LOCK_WEIGHT=2 makes the tools (rightly) skip their own lock.
        env = unittest.mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("F16_HEAVY_LOCK_WEIGHT", None)

    def heavy(self, holder, private=False):
        words = ["python3", "-I", f"{REPO}/tools/heavy_lock.py", "run", "--weight", "2", "--holder", f"battery:gpu:{holder}",
                 "--timeout", str(fb.GPU_HOLD_WAIT_SECONDS)]   # review 2 of WP EXCL, finding 4: the wait for the hold is bounded
        return words + (["--gpu-lock", str(self.out / fb.PRIVATE_GPU_LOCK)] if private else []) + ["--"]

    def run_steps(self, steps, runner):
        battery = self.battery(runner=runner)
        for s in steps:
            battery.finalize(s)
        battery.execute(steps)
        return battery

    def test_the_plan_holds_rows_18_19_22_23_and_every_gpu_job(self):
        steps = self.plan_steps()
        battery = self.battery()
        for s in steps:
            if s.kind != "command":
                continue
            tool = fb.tool_name_of(battery.expand(s))
            expected = {"gpu_lock": "shared", "heavy2": None, "none": None}.get(s.lock)
            if s.lock == "self":
                expected = None if tool == "f16_gates.py" or s.declared_lock else ("private" if f"tools/{tool}" in fb.RAW_FLOCK_TOOLS else "shared")
            if s.lock == "self" and s.declared_lock:
                continue   # `zsh -c` strings: test_shell_strings
            self.assertEqual(s.hold, expected, (s.id, s.lock, tool))
        by_id = {s.id: s for s in steps}
        for row in (18, 19, 22):
            checks = [s for s in steps if s.row == row and s.kind == "command" and fb.tool_name_of(battery.expand(s)) == "f16_check.py"]
            self.assertTrue(checks, row)
            self.assertEqual({s.hold for s in checks}, {"shared"}, row)
        self.assertEqual((by_id["23.2"].hold, by_id["23.3"].hold, by_id["8.1"].hold), ("shared", "shared", "private"))
        self.assertTrue(any(line.startswith("# GPU hold (tools/heavy_lock.py run --weight 2 per job, F16.46): shared GPU lock ") and " 18.R " in line
                            and " 23.2 " in line and " 8.1 " in line for line in self.plan_lines()))
        # row 24, the timing window, is never held (it runs alone after its quiet check)
        row24 = [s for s in fb.Battery(self.ctx(), runner=FakeRunner(), query=FakeQuery(), options=fb.Options(rows=(24,))).build_plan()
                 if isinstance(s, fb.Step) and s.row == 24]
        self.assertTrue(row24)
        self.assertEqual({s.hold for s in row24}, {None})

    def test_the_runner_gets_the_hold_and_the_judge_the_step(self):
        runner = FakeRunner({"vc": (0, "ok\n"), "busy": (4, BUSY_TEXT + "\n")})
        steps = [fb.Step(id="4.1", row=4, name="visual", argv=["{LOCK}", "bash", "tools/visual_check.sh", "vc"], expect_regex=r"^ok$"),
                 fb.Step(id="8.1", row=8, name="raw", argv=["{M}", "tools/f15_check.py", "--run", "raw"]),
                 fb.Step(id="1.4", row=1, name="build", argv=["{HEAVY:build}", "cmake", "--build", "build"]),
                 fb.Step(id="24.9", row=24, name="timing", argv=["{LOCK}", "bash", "tools/visual_check.sh", "timing"]),
                 fb.Step(id="18.1", row=18, name="check", argv=["{M}", "tools/f16_check.py", "--run", "--wait-lock", "busy"])]
        battery = self.run_steps(steps, runner)
        calls = {c["argv"][-1]: c["argv"] for c in runner.calls}
        self.assertEqual(len(runner.calls), 5)
        self.assertEqual(calls["vc"], self.heavy("4.1") + battery.expand(steps[0]))
        self.assertEqual(calls["raw"], self.heavy("8.1", private=True) + battery.expand(steps[1]))
        self.assertEqual(calls["build"], battery.expand(steps[2]))   # a build keeps its own weight-2 wrapper, never a second hold
        self.assertEqual(calls["timing"], battery.expand(steps[3]))   # row 24: no hold
        self.assertEqual(calls["timing"][:3], ["python3", "-I", f"{REPO}/tools/gpu_lock.py"])
        self.assertEqual(calls["busy"], self.heavy("18.1") + battery.expand(steps[4]))
        lines = parse_steps(self.out)
        self.assertIn(" PASS ", lines[0])
        self.assertIn(" BUSY ", lines[4])   # judged on the step's own argv (f16_check.py's busy rule), not the held one

    def test_a_direct_gate_and_its_control_are_held(self):
        brief = {"ticket": "43", "gates": [{"id": "G", "cmd": ["python3", "-I", "tools/f15_check.py", "g"], "expect_exit": 0, "expect_regex": "^ok$",
                                            "control": {"cmd": ["python3", "-I", "tools/f15_check.py", "c"], "expect": "fail", "expect_exit": 1,
                                                        "expect_regex": "^bad$"}}]}
        runner = FakeRunner({"g": (0, "ok\n"), "c": (1, "bad\n")})
        s = fb.Step(id="17.1", row=17, name="gate G", kind="gate-direct", args={"ticket": "43", "gate": "G"})
        battery = fb.Battery(self.ctx(), runner=runner, query=FakeQuery(), read_brief=lambda ticket, branch=None: brief,
                             clock=lambda: datetime(2026, 12, 2, 10, 0, 0))
        battery.finalize(s)
        self.assertEqual(s.hold, "private")
        battery.execute([s])
        self.assertEqual([c["argv"] for c in runner.calls], [self.heavy("17.1", True) + brief["gates"][0]["cmd"],
                                                             self.heavy("17.1.control", True) + brief["gates"][0]["control"]["cmd"]])
        self.assertIn(" PASS ", parse_steps(self.out)[0])

    def test_the_wait_for_the_hold_is_bounded_and_a_timed_out_hold_is_busy(self):
        """Review 2 of WP EXCL, finding 4: heavy_lock polls the GPU file without blocking while it holds both slots, so a blocking
        gpu_lock.py waiter wins every release and the hold blocked every build until the step's timeout (up to 8 h), ending FAIL.  Every
        hold passes `--timeout`, the runner's budget grows by the same bound, and heavy_lock's busy exit ends the step BUSY and stops
        the battery.  Failing first: the words had no --timeout, the timeouts were the steps', and exit 4 was FAIL."""
        wait = fb.GPU_HOLD_WAIT_SECONDS
        busy = "heavy_lock: busy (weight 2, holder battery:gpu:4.1)\n"
        runner = FakeRunner({"vc": (4, busy), "after": (0, "ok\n")})
        steps = [fb.Step(id="4.1", row=4, name="visual", argv=["{LOCK}", "bash", "tools/visual_check.sh", "vc"], timeout=600),
                 fb.Step(id="4.2", row=4, name="after", argv=["{LOCK}", "bash", "tools/visual_check.sh", "after"], timeout=600)]
        battery = self.run_steps(steps, runner)
        words = runner.calls[0]["argv"][:len(self.heavy("4.1"))]
        self.assertEqual(words, self.heavy("4.1"))
        self.assertEqual(words[words.index("--timeout") + 1], str(wait))
        self.assertEqual(runner.calls[0]["timeout"], 600 + wait)       # the wait is not charged to the command
        lines = parse_steps(self.out)
        self.assertIn(" BUSY ", lines[0])
        self.assertEqual(len(runner.calls), 1)                          # BUSY stops the battery: the next step never ran
        # negative controls: exit 4 without heavy_lock's line is the tool's own failure (FAIL); the same line on an unheld step is no hold's
        for name, outcome, hold in (("no-line", (4, "bad\n"), "{LOCK}"), ("unheld", (4, busy), None)):
            shutil.rmtree(self.out, ignore_errors=True)
            runner = FakeRunner({"x": outcome})
            argv = ["{LOCK}", "bash", "tools/visual_check.sh", "x"] if hold else ["echo", "x"]
            self.run_steps([fb.Step(id="4.1", row=4, name=name, argv=argv, timeout=600)], runner)
            self.assertIn(" FAIL ", parse_steps(self.out)[0], name)
            self.assertEqual(runner.calls[0]["timeout"], 600 + (wait if hold else 0), name)
        self.assertTrue(fb.hold_busy("shared", 4, busy))
        self.assertFalse(fb.hold_busy("shared", 1, busy))
        self.assertFalse(fb.hold_busy(None, 4, busy))
        with unittest.mock.patch.dict(os.environ, {"F16_HEAVY_LOCK_WEIGHT": "2"}):   # under an outer holder nothing waits: the step's budget
            self.assertEqual(fb.Battery.held_wait("shared", 600), 600)
        self.assertEqual(fb.Battery.held_wait(None, 600), 600)
        self.assertIsNone(fb.Battery.held_wait("shared", None))

    def test_a_timed_out_hold_of_a_direct_gate_and_of_a_twin_is_busy(self):
        busy = "heavy_lock: busy (weight 2, holder battery:gpu:17.1)\n"
        brief = {"ticket": "43", "gates": [{"id": "G", "cmd": ["python3", "-I", "tools/f15_check.py", "g"], "expect_exit": 0, "expect_regex": "^ok$",
                                            "control": {"cmd": ["python3", "-I", "tools/f15_check.py", "c"], "expect": "fail", "expect_exit": 1,
                                                        "expect_regex": "^bad$"}}]}
        runner = FakeRunner({"g": (4, busy), "c": (1, "bad\n")})
        s = fb.Step(id="17.1", row=17, name="gate G", kind="gate-direct", args={"ticket": "43", "gate": "G"})
        battery = fb.Battery(self.ctx(), runner=runner, query=FakeQuery(), read_brief=lambda ticket, branch=None: brief,
                             clock=lambda: datetime(2026, 12, 2, 10, 0, 0))
        battery.finalize(s)
        battery.execute([s])
        self.assertIn(" BUSY ", parse_steps(self.out)[0])
        self.assertEqual(len(runner.calls), 1)                          # the control never ran
        self.assertEqual(runner.calls[0]["timeout"], fb.GATE_DEFAULT_TIMEOUT + fb.GPU_HOLD_WAIT_SECONDS)
        # 23.2: a twin job whose hold timed out raises HoldBusy (run_builtin: BUSY), where a missing twin would be O7-MISSING (FAIL)
        folder = self.dir / "busy23"
        job = fb.O7Job("j", "command", "cmd/j", ["/b/phosphor", "--report", str(folder / "cmd/j/report.o7.json")], covers=[], cwd=None)

        def run(words, env, cwd, log, timeout):
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            Path(log).write_text("heavy_lock: busy (weight 2, holder battery:gpu:23.2:001)\n")
            return 4
        namespace = types.SimpleNamespace(check_for=lambda *a: Path("/c"), o7_scope=lambda check: ([], [], []), o7_keys=lambda: [], registry=None,
                                          ctx=types.SimpleNamespace(bin="/b/phosphor", b="/b", root=self.dir, out=self.dir, phase=self.dir),
                                          manifest=types.SimpleNamespace(o7_binaries={}, o7_controls={}), held=lambda hold, ident, words: words,
                                          held_wait=fb.Battery.held_wait, runner=run)
        with unittest.mock.patch.object(fb, "o7_jobs", return_value=[job]), unittest.mock.patch.object(fb, "_lock_words", return_value=[]):
            with self.assertRaises(fb.HoldBusy):
                fb.b_o7(namespace, types.SimpleNamespace(hold="shared", id="23.2", timeout=60), 0, folder)
            self.assertIn(" BUSY ", self.run_builtin_verdict(fb.b_o7, namespace, folder))

    def run_builtin_verdict(self, function, namespace, folder):
        """run_builtin's verdict line for a builtin that raises HoldBusy (a real Battery around the fake namespace's function)."""
        battery = self.battery()
        step = fb.Step(id="23.2", row=23, name="o7", kind="builtin", builtin="o7", hold="shared")
        with unittest.mock.patch.dict(fb.BUILTINS, {"o7": lambda b, st, k, fo: function(namespace, st, k, fo)}):
            battery.finalize(step)
            battery.execute([step])
        return parse_steps(self.out)[-1]

    def test_every_23_2_twin_goes_through_the_hold(self):
        source = (REPO / "tools" / "f16_battery.py").read_text()
        self.assertEqual(source.count("battery.runner(battery.held(step.hold, f\"{step.id}:{index:03d}\", [*_lock_words(battery.ctx), *job.argv])"), 2)
        self.assertEqual(source.count("battery.runner("), 2)
        self.assertEqual(source.count("self.runner("), 3)
        self.assertEqual(source.count("self.runner(self.held(step.hold, "), 3)

    def test_shell_strings(self):
        def hold(text, declared="self"):
            return fb.gpu_hold(["zsh", "-c", text], declared)
        self.assertEqual(hold("python3 -I tools/f16_battery/patches/ctrl_step.py 09a.d3 --bin b"), "shared")
        self.assertEqual(hold("python3 -I tools/f15_corpus.py --run --binary b"), "private")
        self.assertIsNone(hold("bash tools/linux_container_check.sh --src r --heavy-lock battery:linux"))
        self.assertIsNone(hold("python3 -I tools/f16_check.py --run", declared="none"))
        for text in ("python3 -I tools/unknown_gpu_tool.py", "tools/f15_corpus.py; tools/f16_check.py", "tools/f16_gates.py; tools/f16_check.py"):
            with self.subTest(text=text), self.assertRaises(fb.PlanError):
                hold(text)
        self.assertEqual(fb.gpu_hold(["python3", "-I", "/p/tools/gpu_lock.py", "zsh", "-c", "x"], "gpu_lock"), "shared")
        self.assertIsNone(fb.gpu_hold(["python3", "-I", "/r/tools/f16_gates.py", "--ticket", "01a"]))
        self.assertIsNone(fb.gpu_hold(["python3", "-I", "/p/tools/heavy_lock.py", "run", "--weight", "2", "--holder", "b", "--", "cmake", "--build", "x"]))

    def test_an_outer_holder(self):
        battery = self.battery()
        with unittest.mock.patch.dict(os.environ, {"F16_HEAVY_LOCK_WEIGHT": "2"}):
            self.assertEqual(battery.held("shared", "4.1", ["a"]), ["a"])
            self.assertEqual(battery.held(None, "0.1", ["a"]), ["a"])
            # review 2 of WP EXCL, finding 5: a `private` step's raw-flock tool takes the shared GPU file the outer holder holds -- refused
            # (it used to run unwrapped and report busy); negative control: the same step without an outer holder is wrapped
            with self.assertRaises(fb.UsageError) as refused:
                battery.held("private", "8.1", ["a"])
            self.assertIn("holds the shared GPU lock file", str(refused.exception))
            self.assertIn("8.1", str(refused.exception))
        with unittest.mock.patch.dict(os.environ, {"F16_HEAVY_LOCK_WEIGHT": "1"}), self.assertRaises(fb.UsageError):
            battery.held("shared", "4.1", ["a"])
        with unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("F16_HEAVY_LOCK_WEIGHT", None)
            self.assertEqual(battery.held("private", "8.1", ["a"]), self.heavy("8.1", True) + ["a"])
            self.assertEqual(battery.held(None, "0.1", ["a"]), ["a"])

    def test_the_real_heavy_lock_keeps_builds_out_and_picks_the_gpu_file(self):
        # The real tools/heavy_lock.py through the real runner, in private lock folders: inside a hold a weight-1 `--try` (a build) is busy
        # (4); a shared hold holds the GPU lock file (a raw-flock tool would be busy), a private one leaves it free (the raw tool takes it).
        # Negative control: without a hold the build starts (0).  tools/gpu_lock.py inside a shared hold finishes (no flock of its own).
        self.out.mkdir(parents=True)
        probe, ps = self.dir / "probe.py", self.dir / "ps.txt"
        probe.write_text(HOLD_PROBE)
        ps.write_text("")
        env = {"F16_HEAVY_LOCK_DIR": str(self.dir / "heavy"), "F16_GPU_LOCK_FILE": str(self.dir / "gpu.lock"), "F16_GPU_LOCK_PS_FILE": str(ps),
               "F16_GPU_LOCK_POLL": "0.05", "F16_HEAVY_LOCK_POLL": "0.02"}
        battery = self.battery()
        command = [sys.executable, "-I", str(probe), str(REPO / "tools" / "heavy_lock.py")]
        got = {}
        with unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("F16_HEAVY_LOCK_WEIGHT", None)
            for name, mode, argv in (("shared", "shared", command), ("private", "private", command), ("none", None, command),
                                     ("gpu_lock", "shared", ["python3", "-I", str(REPO / "tools" / "gpu_lock.py"), *command])):
                log = self.dir / f"{name}.log"
                code = fb.default_runner(battery.held(mode, name, argv), env, str(self.dir), str(log), 60)
                got[name] = (code, log.read_text().strip().splitlines()[-1] if log.read_text().strip() else "")
        self.assertEqual(got["shared"], (0, "weight 2 build-try 4 raw-gpu-flock held"))
        self.assertEqual(got["private"], (0, "weight 2 build-try 4 raw-gpu-flock free"))
        self.assertEqual(got["none"], (0, "weight None build-try 0 raw-gpu-flock free"))
        self.assertEqual(got["gpu_lock"], (0, "weight 2 build-try 4 raw-gpu-flock held"))


# The closure round's new tools (attempt 7) are tested in their own files; importing their cases here makes the registered ctest
# f16_battery_python run them without a new registration under tests/ (a binary-neutral delta, see check_code_paths).
from test_f16_backend_validation import Commands as BackendValidationCommands, Main as BackendValidationMain  # noqa: E402,F401
from test_f16_backend_validation import RealRunner as BackendValidationRunner, SharedAllowlist as BackendSharedAllowlist  # noqa: E402,F401
from test_f16_closure_merge import Ids as ClosureMergeIds, Render as ClosureMergeRender, RealTree as ClosureMergeRealTree  # noqa: E402,F401
from test_f16_closure_merge import TicketIds as ClosureMergeTicketIds, Supersession as ClosureMergeSupersession  # noqa: E402,F401
from test_f16_battery_closure import (BinaryRelevant as ClosureBinaryRelevant, PatchTrees as ClosurePatchTrees,  # noqa: E402,F401
                                      PatchRunPlan as ClosurePatchRunPlan, Prebuild as ClosurePrebuild, TreeDelta as ClosureTreeDelta,
                                      QuietGate as ClosureQuietGate, PresetsToolchain as ClosurePresetsToolchain,
                                      StepReferences as ClosureStepReferences)


class O7OnlyOption(unittest.TestCase):
    """7c closure: --o7-only belongs to `run` (and `plan`), where the 23.2 re-run reads it; `prebuild` has no 23.2."""
    def test_run_and_plan_accept_o7_only(self):
        for command in ("run", "plan"):
            args = fb._parser().parse_args([command, "out", "--step", "23.2", "--o7-only", "pyr-checker*", "--o7-only", "cmd/abc"])
            self.assertEqual(args.o7_only, ["pyr-checker*", "cmd/abc"])

    def test_prebuild_rejects_o7_only(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            fb._parser().parse_args(["prebuild", "out", "--o7-only", "x"])


if __name__ == "__main__":
    unittest.main()
