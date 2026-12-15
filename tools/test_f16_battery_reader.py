#!/usr/bin/env python3
"""Tests for the manifest layer of tools/f16_battery.py (F16 ticket 46, brief 46a2): the schema, `load_manifest`, `check-manifest`, markers,
prep checks, pending triggers, row partitions, clip steps, hooks and executor ids.  No GPU and no subprocess: the driver's seams (`runner`,
`query`) are fakes, registries are synthetic and passed in (`registry=`), and every manifest folder is a temporary one: no test reads the real
`tools/f16_battery/` (46a3-46a5 fill it after this merge).  Every expected value is typed from brief 46a2 or the ticket, never produced by the
code under test; the real briefs folder is only read for the hashes of briefs 08 and 09c.
"""
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import f16_battery as fb  # noqa: E402
import f16_check  # noqa: E402

HEAD = "a" * 40
COMMIT_M1, COMMIT_M2, MERGE = "1" * 40, "3" * 40, "2" * 40
OTHER_SHA = "9" * 40
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
SHA_08 = "932887f1d177668b38bd5bb5c7a4942237158844c34974fbba113f55a00fc853"
SHA_09C = "c97295d49339fcd07f146a4bc7ddafccca078945984ad338aefe1fdf32ee2a62"
S_BRIEF, S_MARKERS, S_ROWS, S_PENDING, S_OWNER = ("phos.f16-battery-brief.v1", "phos.f16-battery-markers.v1", "phos.f16-battery-rows.v1",
                                                  "phos.f16-battery-pending.v1", "phos.f16-battery-owner.v1")
UV_U = "uv run --offline --no-project --python 3.13 --with numpy --with pillow python -I"
UV_M = "uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy --with pillow python -I"
CLOCK = lambda: datetime(2026, 12, 2, 10, 0, 0)  # noqa: E731


# --- fakes -----------------------------------------------------------------------------------------------------------------------
class Query:
    """query(argv, cwd, timeout) -> (exit, stdout): git answers only; `revs` maps a rev-parse argument to a sha, `heads` a repo path to its HEAD."""

    def __init__(self, revs=None, heads=None, status=""):
        self.revs, self.heads, self.status, self.calls = dict(revs or {}), dict(heads or {}), status, []

    def __call__(self, argv, cwd, timeout):
        self.calls.append(list(argv))
        if argv[:2] == ["git", "-C"]:
            sub = argv[3:]
            if sub[0] == "rev-parse":
                if sub[1] == "HEAD":
                    return 0, self.heads.get(argv[2], HEAD) + "\n"
                return 0, self.revs.get(sub[1], HEAD) + "\n"
            if sub[0] == "status":
                return 0, self.status
            if sub[:2] == ["worktree", "list"]:
                return 0, "worktree /main/checkout\nHEAD " + HEAD + "\n"
            if sub[0] == "show":
                return 128, "fatal: path not found"
        return 0, ""


class Runner:
    """runner(argv, env, cwd, log_path, timeout) -> exit; every call is recorded and its log written."""

    def __init__(self, code=0, text=""):
        self.code, self.text, self.calls = code, text, []

    def __call__(self, argv, env, cwd, log_path, timeout):
        self.calls.append({"argv": list(argv), "env": dict(env), "cwd": cwd, "log": str(log_path), "timeout": timeout})
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(self.text)
        return self.code


def run_main(argv, query=None):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = fb.main(argv, runner=None, query=query or Query())
    return code, out.getvalue(), err.getvalue()


def spec(gate_id=None, kind="oit-blend", scene="s", **extra):
    return dict({"gate": gate_id, "kind": kind, "owner": "o", "threshold": None, "controls": [], "scene": scene, "gated": True}, **extra)


def synth_registry(keys, retired=()):
    reg = f16_check.Registry()
    reg.keys = keys
    reg.activated = set(keys)
    reg.retired = set(retired)
    return reg


DEC_SCRIPTS = ("dec-overflow", "dec-overflow-textured", "dec-overflow-normal")  # 46a's default row 18 names their derived rig keys


def dec_script_keys():
    return {name: spec(None, kind="script", scene=None, script="tools/x.sh") for name in DEC_SCRIPTS}


def r1_registry():
    return synth_registry(dict(dec_script_keys(), k1=spec("G1", scene="s1"), k2=spec("G1", scene="s2"),
                               rl=spec(None, kind="script", scene=None, script="tools/x.sh"), vo=spec(None, kind="ovf-pair", scene="s3")))


def plan_registry():
    return synth_registry(dict(dec_script_keys(), A=spec(scene="sa"), B=spec(scene="sb"), C=spec(scene="sc"), D=spec(scene="sd", extra=["--rt", "on"]),
                               E=spec(scene="se")))


# --- the four synthetic briefs of R1 (procedure texts typed; the hash of each is computed from the typed text) -------------------------
BEFORE_01A = ("# Brief 01a\n\nProse before the procedure.\n\n## Orchestrator procedure (not yours)  \n"
              "Run the exactness capture twice and compare.   \nRebuild the archive afterwards with the floor options.\n")
PROC_01A = ("## Orchestrator procedure (not yours)\nRun the exactness capture twice and compare.\n"
            "Rebuild the archive afterwards with the floor options.")
BEFORE_02 = ("# Brief 02\n\nProse first.\nOrchestrator procedure (not yours): merge after 01a and rerun the gates.\n"
             "Then archive the logs and tell the owner.\n## Notes\nNot part of the procedure.\n")
PROC_02 = "Orchestrator procedure (not yours): merge after 01a and rerun the gates.\nThen archive the logs and tell the owner."
BEFORE_03 = "# Brief 03\n\nNothing here: Orchestrator procedure (not yours) is not at the start of a line.\n"
BEFORE_46X = "# Brief 46x\n\n## Orchestrator procedure (not yours)\nThe battery itself.\n"
H01A = hashlib.sha256(PROC_01A.encode()).hexdigest()
H02 = hashlib.sha256(PROC_02.encode()).hexdigest()
ANCHOR_02 = "rerun the gates"


def gate(gid, weight=None):
    out = {"id": gid, "cmd": ["true"], "expect_exit": 0, "control": {"cmd": ["false"], "expect": "fail", "expect_exit": 1}}
    if weight is not None:
        out["weight"] = weight
    return out


def brief_md(ticket, before, gates):
    block = {"ticket": ticket, "wave": 10, "base": HEAD, "allow": ["tools/x.py"], "red": {"kind": "cpu", "tests": ["t"]}, "tests": ["t"], "gates": gates}
    return before + "```json f16-brief\n" + json.dumps(block) + "\n```\n"


BRIEFS = {"01a": brief_md("01a", BEFORE_01A, [gate("01A-RUN"), gate("01A-CPU", 1)]),
          "02": brief_md("02", BEFORE_02, [gate("02-GPU", 2)]),
          "03": brief_md("03", BEFORE_03, []),
          "46x": brief_md("46a", BEFORE_46X, [gate("46X-G")])}


def entry(sid, cls="step", **kw):
    return dict({"id": sid, "anchor": "an anchor of twelve characters or more", "class": cls, "why": "typed reason"}, **kw)


def brief_file(brief, steps=(), gates=None, sha="0" * 64, **extra):
    return dict({"schema": S_BRIEF, "brief": brief, "procedure_sha256": sha, "gates": gates or {}, "steps": list(steps)}, **extra)


def command(sid, argv, row=4, **kw):
    return entry(sid, "step", row=row, type="command", argv=list(argv), expect_exit=0, **kw)


def good_files():
    """The correct manifest of the four briefs: 3 merged briefs, 2 weight-2 gates, 5 steps, 1 marker, 2 pending ids, 1 owner item."""
    return {
        "01a.json": brief_file("01a", sha=H01A, gates={"01A-RUN": {"class": "gate", "row": 18, "why": "run by the fixed row"}}, steps=[
            entry("01a.a", row=4, phase="pre", anchor="Run the exactness capture twice", type="command", argv=["ctest", "--test-dir", "{B}", "-R", "exact"],
                  expect_exit=0),
            entry("01a.b", "row", row=25, anchor="Rebuild the archive afterwards", why="row 25 rebuilds the archive"),
            entry("01a.m", "marker", row=4, anchor="with the floor options", marker="m1", required=True, cwd="marker", type="command",
                  argv=["{LOCK}", "{MBIN}", "--scene", "procedural"], expect_exit=0)]),
        "02.json": brief_file("02", sha=H02, gates={"02-GPU": {"class": "row", "row": 7, "why": "fixed row 7 runs it"}}, steps=[
            entry("02.a", "manual", anchor="merge after 01a and rerun the gates", why="the merge order is the orchestrator's"),
            entry("02.b", "prep", anchor="archive the logs and tell the owner", check={"allowlist": "known notice line"}, owner="O1")]),
        "03.json": brief_file("03", sha=EMPTY_SHA256, resolves=["P1"]),
        "markers.json": {"schema": S_MARKERS, "markers": {"m1": {"commit": COMMIT_M1, "source": f"first-parent {MERGE}", "why": "tree before the merge"}}},
        "owner.json": {"schema": S_OWNER, "items": {"O1": {"question": "Which allowlist?", "answer": None, "rows": [0]}}},
        "pending.json": {"schema": S_PENDING, "pending": [{"id": "P1", "trigger": {"merged": "03"}, "what": "brief 03 lands a key"},
                                                          {"id": "P2", "trigger": {"file": "tools/f16_keys/zz.py", "regex": "^KEYS"}, "what": "a key module"}]},
        "rows.json": {"schema": S_ROWS, "row18": [{"id": "18.1", "only": "rest", "why": "everything else"}],
                      "automatic": {"18": {"rl": "rigless script key", "vo": "variant-only key", "dec-overflow": "rigless script key",
                                           "dec-overflow-textured": "rigless script key", "dec-overflow-normal": "rigless script key"}}}}


class Base(unittest.TestCase):
    def setUp(self):
        # Attempt 7 freeze (2026-12-15): the driver reads the outer heavy_lock holder from the environment (Battery.held refuses a
        # weight-1 outer holder); a test run under `heavy_lock.py run` must not inherit it.
        for key in [k for k in os.environ if k.startswith("F16_HEAVY_LOCK_")]:
            self.addCleanup(os.environ.__setitem__, key, os.environ.pop(key))
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name).resolve()
        self.out = self.dir / "out"
        self.counter = 0
        self.root = self.new_repo()
        self.briefs = self.root / ".scratch/f16/briefs"
        self.mdir = self.root / "tools/f16_battery"

    def tearDown(self):
        self.tmp.cleanup()

    def new_repo(self):
        """A temporary repository holding the four synthetic briefs (each with its report) and no manifest."""
        self.counter += 1
        root = self.dir / f"repo{self.counter}"
        (root / ".scratch/f16/briefs").mkdir(parents=True)
        for name, text in BRIEFS.items():
            (root / ".scratch/f16/briefs" / f"{name}.md").write_text(text)
            (root / ".scratch/f16/briefs" / f"{name}-report.md").write_text("# Report\n")
        return root

    def fresh_folder(self, prefix="m"):
        self.counter += 1
        return self.dir / f"{prefix}{self.counter}"

    def write_manifest(self, files, folder=None):
        folder = folder or self.mdir
        folder.mkdir(parents=True, exist_ok=True)
        for name, obj in files.items():
            (folder / name).write_text(json.dumps(obj, indent=2))
        return folder

    def check(self, files=None, root=None, **kw):
        root = root or self.root
        if files is not None:
            self.write_manifest(files, root / "tools/f16_battery")
        kw.setdefault("registry", r1_registry())
        return fb.check_manifest(root, **kw)

    def assertProblem(self, problems, *parts):
        self.assertTrue(any(all(part in p for part in parts) for p in problems), f"{parts} not in {problems}")


# --- R1 -----------------------------------------------------------------------------------------------------------------------------
class ManifestValidation(Base):
    def mutate(self, change, setup=None):
        root = self.new_repo()
        if setup:
            setup(root)
        files = good_files()
        change(files)
        return self.check(files, root=root)

    def test_a_correct_manifest_prints_the_full_success_line(self):
        problems, lines = self.check(good_files())
        self.assertEqual(problems, [])
        self.assertEqual(lines[-1], "manifest: 3 merged briefs, 2 weight-2 gates classified, 5 steps (manual=1 marker=1 prep=1 row=1 step=1), 1 markers, 2 pending, "
                                    "1 owner items (1 open); 0 problems")

    def test_procedure_hashes_of_the_synthetic_briefs(self):
        self.assertEqual(fb.procedure_text(self.briefs / "01a.md"), PROC_01A)
        self.assertEqual(fb.procedure_text(self.briefs / "02.md"), PROC_02)
        self.assertEqual(fb.procedure_text(self.briefs / "03.md"), "")
        self.assertEqual(hashlib.sha256(fb.procedure_text(self.briefs / "03.md").encode()).hexdigest(), EMPTY_SHA256)
        self.assertEqual(hashlib.sha256(fb.procedure_text(self.briefs / "01a.md").encode()).hexdigest(), H01A)
        self.assertEqual(hashlib.sha256(fb.procedure_text(self.briefs / "02.md").encode()).hexdigest(), H02)

    def test_merged_briefs_exclude_ticket_46_and_need_both_files(self):
        self.assertEqual(fb.merged_briefs(self.briefs), ["01a", "02", "03"])
        (self.briefs / "04.md").write_text("# no report\n")
        (self.briefs / "05-report.md").write_text("# no brief\n")
        self.assertEqual(fb.merged_briefs(self.briefs), ["01a", "02", "03"])

    def test_the_real_hashes_of_briefs_08_and_09c(self):
        real = REPO / ".scratch/f16/briefs"
        self.assertEqual(hashlib.sha256(fb.procedure_text(real / "08.md").encode()).hexdigest(), SHA_08)
        self.assertEqual(hashlib.sha256(fb.procedure_text(real / "09c.md").encode()).hexdigest(), SHA_09C)
        problems, lines = fb.check_manifest(REPO, manifest_dir=self.dir / "absent", registry=r1_registry())
        self.assertIn(f"08: procedure sha256 {SHA_08}", lines)
        self.assertIn(f"09c: procedure sha256 {SHA_09C}", lines)
        self.assertIn(f"B0: procedure sha256 {EMPTY_SHA256}", lines)
        # ticket 46 is the battery itself; the closure round's generated brief 46c (CLOSURE_BRIEFS) is the one manifest brief among its ids
        self.assertEqual({line.split(":")[0] for line in lines if line.startswith("46")}, {"46c"} if (real / "46c.md").is_file() else set())
        self.assertEqual(len(problems), 1)

    def test_absent_directory_prints_the_hash_line_of_every_merged_brief(self):
        problems, lines = self.check(None, manifest_dir=self.dir / "absent")
        self.assertEqual(problems, [f"manifest directory {self.dir / 'absent'} is absent"])
        self.assertEqual(lines[0], f"manifest directory {self.dir / 'absent'} is absent")
        for brief, text in (("01a", PROC_01A), ("02", PROC_02), ("03", "")):
            self.assertIn(f"{brief}: procedure sha256 {hashlib.sha256(text.encode()).hexdigest()}", lines)
        self.assertFalse(any(line.startswith("46x") for line in lines))
        self.assertEqual(lines[-1], "manifest: 1 problems")

    def test_a_missing_file_prints_its_hash_line(self):
        def drop_file(files):
            del files["02.json"]
        problems, lines = self.mutate(drop_file)
        self.assertProblem(problems, "02.json")
        self.assertIn(f"02: procedure sha256 {H02}", lines)
        self.assertEqual(lines[-1], f"manifest: {len(problems)} problems")

    def test_brief_level_problems(self):
        def stale(files):
            files["01a.json"]["procedure_sha256"] = "0" * 64
        self.assertProblem(self.mutate(stale)[0], "01a.json", "stale", H01A)

        def file_of_46(files):
            files["46x.json"] = brief_file("46x", sha="0" * 64)
        self.assertProblem(self.mutate(file_of_46)[0], "46x.json")

        def unclassified(files):
            files["01a.json"]["gates"] = {}
        self.assertProblem(self.mutate(unclassified)[0], "01a.json", "01A-RUN")

        def extra_gate(files):
            files["01a.json"]["gates"]["01A-CPU"] = {"class": "retired", "why": "weight 1 is not classified"}
        self.assertProblem(self.mutate(extra_gate)[0], "01a.json", "01A-CPU")

    def test_step_level_problems(self):
        def anchor_absent(files):
            files["01a.json"]["steps"][0]["anchor"] = "this text is nowhere in the brief"
        self.assertProblem(self.mutate(anchor_absent)[0], "01a.json", "01a.a", "anchor")

        def anchor_short(files):
            files["01a.json"]["steps"][0]["anchor"] = "Run the"
        self.assertProblem(self.mutate(anchor_short)[0], "01a.json", "01a.a", "12")

        def bad_class(files):
            files["01a.json"]["steps"][1]["class"] = "bogus"
        self.assertProblem(self.mutate(bad_class)[0], "01a.json", "unknown class")

        def unknown_marker(files):
            files["01a.json"]["steps"][2]["marker"] = "zz"
        self.assertProblem(self.mutate(unknown_marker)[0], "01a.json", "unknown marker", "zz")

        def unused_marker(files):
            files["markers.json"]["markers"]["m2"] = {"commit": COMMIT_M2, "source": "commit " + COMMIT_M2, "why": "nobody uses it"}
        self.assertProblem(self.mutate(unused_marker)[0], "markers.json", "m2")

        def unknown_owner(files):
            files["02.json"]["steps"][1]["owner"] = "ZZ"
        self.assertProblem(self.mutate(unknown_owner)[0], "02.json", "unknown owner", "ZZ")

    def test_rows_json_problems(self):
        def unknown_key(files):
            files["rows.json"]["row18"] = [{"id": "18.1", "only": ["nope"], "why": "a key that does not exist"}]
        self.assertProblem(self.mutate(unknown_key)[0], "rows.json", "unknown key", "nope")

        def same_suffix(files):
            files["rows.json"]["row18"] = [{"id": "18.1", "only": ["k1"], "why": "first"}, {"id": "18.2", "only": ["k1", "k2"], "why": "second"}]
        self.assertProblem(self.mutate(same_suffix)[0], "k1")

        def automatic_missing(files):
            del files["rows.json"]["automatic"]["18"]["rl"]
        self.assertProblem(self.mutate(automatic_missing)[0], "rows.json", "automatic", "rl")

        def automatic_extra(files):
            files["rows.json"]["automatic"]["18"]["k1"] = "not dropped by any rule"
        self.assertProblem(self.mutate(automatic_extra)[0], "rows.json", "automatic", "k1")

    def test_pending_triggers(self):
        def zz_exists(root):
            (root / "tools/f16_keys").mkdir(parents=True)
            (root / "tools/f16_keys/zz.py").write_text("KEYS = {}\n")
        problems, _ = self.mutate(lambda files: None, setup=zz_exists)
        self.assertProblem(problems, "pending P2 triggered (tools/f16_keys/zz.py) and not resolved")

        def merged_unresolved(files):
            del files["03.json"]["resolves"]
        self.assertProblem(self.mutate(merged_unresolved)[0], "pending P1 triggered (03) and not resolved")

        def resolved_not_fired(files):
            files["03.json"]["resolves"] = ["P1", "P2"]
        self.assertProblem(self.mutate(resolved_not_fired)[0], "03.json", "P2", "did not fire")

        def unknown_pending(files):
            files["03.json"]["resolves"] = ["P1", "P9"]
        self.assertProblem(self.mutate(unknown_pending)[0], "03.json", "unknown pending id", "P9")

    def test_step_checks(self):
        def add(step):
            return lambda files: files["02.json"]["steps"].append(dict(step, anchor=ANCHOR_02))

        self.assertProblem(self.mutate(add(command("02.c", ["zsh", "-c", "echo hello"])))[0], "02.json", "02.c", "lock")
        self.assertEqual(self.mutate(add(command("02.c", ["zsh", "-c", "echo hello"], lock="none")))[0], [])
        self.assertProblem(self.mutate(add(command("02.c", ["git", "status"], lock="none")))[0], "02.c", "lock")
        self.assertProblem(self.mutate(add(entry("02.c", row=1, phase="pre", type="command", argv=["git", "status"], expect_exit=0)))[0], "02.c", "pre", "row 1")
        self.assertProblem(self.mutate(add(command("02.c", ["echo", "{X}"])))[0], "02.c", "{X}")
        self.assertProblem(self.mutate(add(command("02.c", ["echo", "{MBIN}"])))[0], "02.c", "{MBIN}")
        self.assertProblem(self.mutate(add(command("02.c", ["{LOCK}", "python3", "-I", "tools/f16_check.py", "--run"])))[0], "02.c", "f16_check")
        marker_debug = entry("02.c", "marker", row=4, marker="m1", required=True, cwd="root", type="command", argv=["echo", "{MDEBUG}"], expect_exit=0)
        self.assertProblem(self.mutate(add(marker_debug))[0], "02.c", "debug")
        # decision D1 (closure round 2026-12-06): shader validation with --rt on is allowed, with both flags
        shader = command("02.c", ["{LOCK}", "{BIN}", "--rt", "on"], env={"MTL_SHADER_VALIDATION": "1"})
        self.assertProblem(self.mutate(add(shader))[0], "02.c", "MTL_SHADER_VALIDATION", "--no-pipeline-archive", "--pipeline-sync")
        half = command("02.c", ["{LOCK}", "{BIN}", "--rt", "on", "--pipeline-sync"], env={"MTL_SHADER_VALIDATION": "1"})
        self.assertProblem(self.mutate(add(half))[0], "02.c", "--no-pipeline-archive")
        flagged = command("02.c", ["{LOCK}", "{BIN}", "--rt", "on", "--pipeline-sync", "--no-pipeline-archive"], env={"MTL_SHADER_VALIDATION": "1"})
        self.assertEqual(self.mutate(add(flagged))[0], [])
        in_shell = command("02.c", ["{LOCK}", "zsh", "-c", "MTL_SHADER_VALIDATION=1 {BIN} --rt on --pipeline-sync"], lock="gpu_lock")
        self.assertProblem(self.mutate(add(in_shell))[0], "02.c", "--no-pipeline-archive")
        ok_shader = command("02.c", ["{LOCK}", "{BIN}", "--rt", "on"], env={"MTL_SHADER_VALIDATION": "0"})
        self.assertEqual(self.mutate(add(ok_shader))[0], [])
        # closure round: timing tools run only in row 24 (the last, quiet invocation)
        costs = ["python3", "-I", "tools/f16_costs.py", "run", "--only", "4"]
        self.assertProblem(self.mutate(add(entry("02.c", row=22, type="command", argv=costs, expect_exit=0)))[0], "02.c", "f16_costs.py", "row 24")
        self.assertEqual(self.mutate(add(entry("02.c", row=24, type="command", argv=costs, expect_exit=0)))[0], [])

    def test_a_gate_step_is_checked_against_the_brief_of_its_ticket(self):
        def add(step):
            return lambda files: files["02.json"]["steps"].append(dict(step, anchor=ANCHOR_02))

        good = entry("02.c", row=16, type="gate", ticket="02", gates=["02-GPU"])
        self.assertEqual(self.mutate(add(good))[0], [])
        unknown = entry("02.c", row=16, type="gate", ticket="02", gates=["02-NOPE"])
        self.assertProblem(self.mutate(add(unknown))[0], "02.c", "02-NOPE")

        def raw_flock_brief(root):
            text = brief_md("44c", "# Brief 44c\n", [dict(gate("44c-RAW"), cmd=["python3", "-I", "tools/f16_corpus.py", "--run"])])
            (root / ".scratch/f16/briefs/44c.md").write_text(text)
        raw = entry("02.c", row=16, type="gate", ticket="44c", gates=["44c-RAW"])
        self.assertProblem(self.mutate(add(raw), setup=raw_flock_brief)[0], "02.c", "f16_corpus")

    # decision D1 refined (2026-12-06, orchestrator): a shader-validated run always needs --no-pipeline-archive, and --pipeline-sync
    # unless it declares `async: true` with `async_why`; an async step's images are never compared (they depend on compile timing)
    SV_PLAIN = command("02.c", ["{LOCK}", "{BIN}", "--no-pipeline-archive", "--report", "{STEP}/report.json"], env={"MTL_SHADER_VALIDATION": "1"})
    SV_ASYNC = dict(SV_PLAIN, **{"async": True, "async_why": "the ticket asserts deferred frames of a run without --pipeline-sync"})

    @staticmethod
    def add_02(*steps):
        return lambda files: files["02.json"]["steps"].extend(dict(s, anchor=ANCHOR_02) for s in steps)

    def test_shader_validation_without_sync_needs_async(self):
        add, plain, asynchronous = self.add_02, self.SV_PLAIN, self.SV_ASYNC
        self.assertProblem(self.mutate(add(plain))[0], "02.c", "without --pipeline-sync", "async")   # neither sync nor async: refused
        self.assertEqual(self.mutate(add(asynchronous))[0], [])
        self.assertProblem(self.mutate(add(asynchronous | {"argv": [*plain["argv"], "--pipeline-sync"]}))[0], "02.c", "async", "--pipeline-sync")
        self.assertProblem(self.mutate(add(asynchronous | {"env": {}}))[0], "02.c", "async", "no shader-validated")
        self.assertProblem(self.mutate(add(asynchronous | {"argv": ["{LOCK}", "{BIN}", "--report", "{STEP}/r.json"]}))[0], "02.c", "--no-pipeline-archive")
        self.assertProblem(self.mutate(add(plain | {"async": True}))[0], "02.c", "async_why")
        self.assertProblem(self.mutate(add(plain | {"async": "yes", "async_why": "w"}))[0], "02.c", "async must be true")

    def test_an_async_step_is_never_image_compared(self):
        add, plain, asynchronous = self.add_02, self.SV_PLAIN, self.SV_ASYNC
        side = {"out": "step:02.c", "key": "k1", "files": ["engine.pfm"]}
        compare = entry("02.d", row=4, type="compare-files", left=side, right={"out": "row18", "key": "k1", "files": ["engine.pfm"]})
        self.assertProblem(self.mutate(add(asynchronous, compare))[0], "02.d", "02.c", "async step")
        image = command("02.d", ["cmp", "{STEP of 4.02.c}/engine.png", "{STEP of 4.02.e}/engine.png"])
        self.assertProblem(self.mutate(add(asynchronous, image))[0], "02.d", "image", "async step 02.c")
        judge = command("02.d", ["zsh", "-c", "R={STEP of 4.02.c}; python3 -I tools/f16_lit_compare.py $R/a.pfm ref.pfm"], lock="none")
        self.assertProblem(self.mutate(add(asynchronous, judge))[0], "02.d", "image judge", "async step 02.c")
        synced = plain | {"argv": [*plain["argv"], "--pipeline-sync"]}
        self.assertEqual(self.mutate(add(synced, image))[0], [])                                           # controls: a synced run,
        self.assertEqual(self.mutate(add(synced, compare))[0], [])
        report = command("02.d", ["jq", "-e", ".frames > 0", "{STEP of 4.02.c}/report.json"])
        self.assertEqual(self.mutate(add(asynchronous, report))[0], [])                                    # and the async run's report
        own =asynchronous | {"argv": ["{LOCK}", "zsh", "-c", "{BIN} --no-pipeline-archive --capture {STEP}/a.png; cmp {STEP}/a.png ref.png"],
                              "lock": "gpu_lock"}
        self.assertProblem(self.mutate(add(own))[0], "02.c", "compares images itself")

    # closure attempt 7 (WP D1): check-manifest also reads the scripts a step runs (tools/test_f16_sv_scripts.py holds the scanner's cases)
    def test_a_script_that_sets_shader_validation_is_checked(self):
        def tool(text):
            def setup(root):
                (root / "tools").mkdir(exist_ok=True)
                (root / "tools/sv_tool.py").write_text(text)
            return setup
        bad = 'import os, subprocess\nsubprocess.run(["phosphor", "--capture", "a.png"], env=dict(os.environ, MTL_SHADER_VALIDATION="1"))\n'
        step = command("02.c", ["{LOCK}", "zsh", "-c", "python3 -I tools/sv_tool.py {BIN}"], lock="gpu_lock")
        self.assertProblem(self.mutate(self.add_02(step), setup=tool(bad))[0], "02.c", "tools/sv_tool.py:2", "not in SV_SCRIPTS")   # negative
        self.assertEqual(self.mutate(self.add_02(step), setup=tool(bad.replace("MTL_SHADER_VALIDATION", "MTL_DEBUG_LAYER")))[0], [])
        hot = 'import os, subprocess\nENV = dict(os.environ, MTL_SHADER_VALIDATION="1")\nsubprocess.run(["phosphor", "--no-pipeline-archive"], env=ENV)\n'
        registry = {"tools/sv_tool.py": {"sites": 1, "async_when": True, "why": "fixture: hot reload"}}
        declared = dict(step, **{"async": True, "async_why": "fixture: --debug-hot-reload is refused under --pipeline-sync",
                                 "sv_script": "tools/sv_tool.py:2"})
        with mock.patch.dict(fb.SV_SCRIPTS, registry):
            self.assertProblem(self.mutate(self.add_02(step), setup=tool(hot))[0], "02.c", "asynchronous branch", "sv_script")
            self.assertEqual(self.mutate(self.add_02(declared), setup=tool(hot))[0], [])
        self.assertProblem(self.mutate(self.add_02(dict(declared, sv_script="tools/sv_tool.py")))[0], "02.c", "sv_script must be")
        no_async = {k: v for k, v in declared.items() if k not in ("async", "async_why")}
        self.assertProblem(self.mutate(self.add_02(no_async))[0], "02.c", "sv_script names the script of an async step")

    def test_f16_run_sharing_a_key_with_rows_json(self):
        run = entry("01a.r", row=18, phase="post", anchor="Run the exactness capture twice", type="f16-run", only=["k1"], out="row18", expect="green")

        def add(files):
            files["01a.json"]["steps"].append(dict(run))
        self.assertProblem(self.mutate(add)[0], "k1")

        def add_overflow(files):
            files["01a.json"]["steps"].append(dict(run, variant="overflow"))
        self.assertEqual(self.mutate(add_overflow)[0], [])

    def test_references_between_steps(self):
        def add(step):
            return lambda files: files["02.json"]["steps"].append(dict(step, anchor=ANCHOR_02))

        right = {"out": "row18", "key": "k1", "files": ["engine.pfm"]}
        left = {"out": "step:01a.zz", "key": "k1", "files": ["engine.pfm"]}
        self.assertProblem(self.mutate(add(entry("02.c", row=4, type="compare-files", left=left, right=right)))[0], "02.c", "01a.zz")
        left = {"out": "marker:m1:01a.a", "key": "k1", "files": ["engine.pfm"]}
        self.assertProblem(self.mutate(add(entry("02.c", row=4, type="compare-files", left=left, right=right)))[0], "02.c", "01a.a", "marker")
        left = {"out": "marker:m1:01a.m", "key": "k1", "files": ["engine.pfm"]}
        self.assertEqual(self.mutate(add(entry("02.c", row=4, type="compare-files", left=left, right=right)))[0], [])


# --- R2 -----------------------------------------------------------------------------------------------------------------------------
class PerBriefMode(Base):
    def test_one_correct_brief_with_the_markers_file_absent(self):
        files = good_files()
        del files["markers.json"]
        problems, lines = self.check(files, only=["01a"])
        self.assertEqual(problems, [])
        self.assertIn("unchecked: 1 references (markers.json absent)", lines)
        self.assertEqual(lines[-1], "manifest (briefs 01a): 3 steps, 1 weight-2 gates classified; 0 problems")

    def test_a_missing_file_of_another_brief_is_not_reported(self):
        files = good_files()
        del files["02.json"]
        problems, lines = self.check(files, only=["01a"])
        self.assertEqual(problems, [])
        self.assertFalse(any(line.startswith("02:") for line in lines))

    def test_a_merged_brief_without_a_file(self):
        files = good_files()
        del files["02.json"]
        problems, lines = self.check(files, only=["02"])
        self.assertProblem(problems, "02.json")
        self.assertIn(f"02: procedure sha256 {H02}", lines)
        self.assertEqual(lines[-1], f"manifest: {len(problems)} problems")

    def test_a_brief_that_is_not_merged(self):
        problems, lines = self.check(good_files(), only=["46x"])
        self.assertIn("46x: not a merged brief", problems)
        self.assertIn("46x: not a merged brief", lines)

    def test_the_stale_hash_of_a_correct_brief(self):
        files = good_files()
        files["01a.json"]["procedure_sha256"] = "f" * 64
        problems, _ = self.check(files, only=["01a"])
        self.assertProblem(problems, "01a.json", "stale")

    def test_several_briefs_in_argument_order(self):
        problems, lines = self.check(good_files(), only=["02", "01a"])
        self.assertEqual(problems, [])
        self.assertEqual(lines[-1], "manifest (briefs 02,01a): 5 steps, 2 weight-2 gates classified; 0 problems")


# --- plan-level tests ---------------------------------------------------------------------------------------------------------------
def fake_brief(ticket):
    """read_brief of the planner (row 24's f16_gates steps read the gates of their ticket): gates that name no raw-flock tool."""
    return {"ticket": ticket, "gates": [gate_of(g) for g in ("01a-QUIET", "01A-RUN", "45-SMOKE-A", "45-SMOKE-B")]}


def gate_of(gid):
    return {"id": gid, "cmd": ["true"], "expect_exit": 0, "control": {"cmd": ["false"], "expect": "fail", "expect_exit": 1}}


class PlanCase(Base):
    def battery(self, files, rows, registry=None, markers="required", allow=False, query=None, mdir=None):
        mdir = self.write_manifest(files, mdir or self.fresh_folder())
        self.last_mdir = mdir
        return fb.Battery(fb.Context(self.out, REPO, mdir), runner=Runner(), query=query or Query(), read_brief=fake_brief, clock=CLOCK,
                          registry=registry or plan_registry(), manifest=fb.load_manifest(mdir),
                          options=fb.Options(rows=tuple(rows), markers=markers, allow_open_prep=allow))

    def plan(self, files, rows, **kw):
        battery = self.battery(files, rows, **kw)
        return battery, battery.render_plan(battery.build_plan())

    @staticmethod
    def ids(lines):
        return [line.split()[0] for line in lines if re.match(r"^\d+\.", line)]


def marker_files(debug=False):
    argv = ["{LOCK}", "{MBIN}", "--scene", "procedural"] + (["--debug-dir", "{MDEBUG}"] if debug else [])
    extra = {"debug": True} if debug else {}
    return {"01a.json": brief_file("01a", steps=[
                entry("01a.m", "marker", row=4, marker="m1", required=True, cwd="marker", type="command", argv=argv, expect_exit=0, **extra),
                entry("01a.o", "marker", row=4, marker="m2", required=False, cwd="root", type="command", argv=["echo", "{MROOT}"], expect_exit=0)]),
            "markers.json": {"schema": S_MARKERS, "markers": {
                "m1": {"commit": COMMIT_M1, "source": f"first-parent {MERGE}", "why": "required marker"},
                "m2": {"commit": COMMIT_M2, "source": "branch f16-battery/m2", "why": "optional marker"}}}}


# --- R3 -----------------------------------------------------------------------------------------------------------------------------
class Markers(PlanCase):
    def test_a_required_marker_is_built_in_order(self):
        mroot = f"{self.out}/markers/m1/root"
        _, lines = self.plan(marker_files(), (1, 4))
        wanted = [f"1.8.m1.1 none git -C {REPO} worktree add --detach {mroot} {COMMIT_M1}",
                  f"1.8.m1.2 none python3 -I {mroot}/tools/f16_user_presets.py --worktree {mroot}",
                  "1.8.m1.3 none cmake --preset f16-reference",
                  f"1.8.m1.4 heavy2 python3 -I {REPO}/tools/heavy_lock.py run --weight 2 --holder battery:marker-m1 -- cmake --build {mroot}/build/f16-reference -j 8 "
                  "--target phosphor",
                  "1.8.m1.5 builtin marker-links", "1.8.m1.6 builtin marker-hashes"]
        positions = [lines.index(line) for line in wanted]
        self.assertEqual(positions, list(range(positions[0], positions[0] + 6)))
        self.assertIn(f"4.01a.m gpu_lock python3 -I {REPO}/tools/gpu_lock.py {mroot}/build/release/phosphor --scene procedural", lines)

    def test_a_marker_commit_without_the_presets_tool_uses_the_phase_tool(self):
        # closure attempt 7 (pre-f15-cache: an F15 commit + the F16-B0 CMakePresets.json has no tools/f16_user_presets.py)
        class NoTool(Query):
            def __call__(self, argv, cwd, timeout):
                if argv[3:5] == ["cat-file", "-e"]:
                    self.calls.append(list(argv))
                    return 128, ""
                return super().__call__(argv, cwd, timeout)
        mroot = f"{self.out}/markers/m1/root"
        _, lines = self.plan(marker_files(), (1, 4), query=NoTool())
        self.assertIn(f"1.8.m1.2 none python3 -I {self.out}/root/tools/f16_user_presets.py --worktree {mroot}", lines)   # {ROOT}: the battery tree
        _, lines = self.plan(marker_files(), (1, 4))
        self.assertIn(f"1.8.m1.2 none python3 -I {mroot}/tools/f16_user_presets.py --worktree {mroot}", lines)

    def test_an_optional_only_marker_is_not_built_with_required(self):
        _, lines = self.plan(marker_files(), (1, 4))
        self.assertFalse(any(line.startswith("1.8.m2.") for line in lines))
        self.assertIn("# 4.01a.o skipped: marker m2 not built (--markers all)", lines)
        _, lines = self.plan(marker_files(), (1, 4), markers="all")
        self.assertTrue(any(line.startswith("1.8.m2.4 heavy2") for line in lines))
        self.assertIn(f"4.01a.o none echo {self.out}/markers/m2/root", lines)

    def test_the_debug_build_of_a_marker(self):
        mroot = f"{self.out}/markers/m1/root"
        _, lines = self.plan(marker_files(debug=True), (1, 4))
        by_id = {line.split()[0]: line for line in lines if line.startswith("1.8.m1.")}
        self.assertIn(f"cmake -S {mroot} -B {mroot}/build/debug -G Ninja -DCMAKE_BUILD_TYPE=Debug", by_id["1.8.m1.7"])
        self.assertEqual(by_id["1.8.m1.8"], f"1.8.m1.8 heavy2 python3 -I {REPO}/tools/heavy_lock.py run --weight 2 --holder battery:marker-m1-debug -- "
                                            f"cmake --build {mroot}/build/debug -j 8")
        self.assertEqual(by_id["1.8.m1.9"], "1.8.m1.9 builtin marker-hash-debug")
        self.assertIn(f"--debug-dir {mroot}/build/debug", [line for line in lines if line.startswith("4.01a.m ")][0])
        _, plain = self.plan(marker_files(), (1, 4))
        self.assertFalse(any(line.startswith("1.8.m1.7") for line in plain))

    def test_without_a_marker_the_plan_has_no_0_5(self):
        files = {"01a.json": brief_file("01a", steps=[command("01a.a", ["ctest", "--test-dir", "{B}"])])}
        _, lines = self.plan(files, (1, 4))
        self.assertIn("# 1.8 not planned: no marker to build (--markers required)", lines)
        self.assertNotIn("0.5", self.ids(lines))
        self.assertTrue(lines[-1].endswith("markers 0 ()"))
        _, lines = self.plan(files, (1, 4), markers="all")
        self.assertIn("# 1.8 not planned: no marker to build (--markers all)", lines)

    def test_0_5_resolves_every_source(self):
        good = Query(revs={f"{MERGE}^1": COMMIT_M1})
        battery, lines = self.plan(marker_files(), (1, 4), query=good)
        ids = self.ids(lines)
        self.assertEqual(ids.index("0.5"), ids.index("0.4") + 1)
        self.assertEqual(ids.index("0.6"), ids.index("0.5") + 1)
        step = next(s for s in battery.planned if s.id == "0.5")
        self.assertEqual(battery.execute([step]), 0)
        self.assertEqual(fb.read_steps(self.out)[-1].verdict, "PASS")
        other = self.dir / "o2"
        wrong = fb.Battery(fb.Context(other, REPO, self.last_mdir), runner=Runner(), query=Query(revs={f"{MERGE}^1": OTHER_SHA}), clock=CLOCK,
                           registry=plan_registry(), manifest=fb.load_manifest(self.last_mdir), options=fb.Options(rows=(1, 4)))
        step = next(s for s in wrong.build_plan() if isinstance(s, fb.Step) and s.id == "0.5")
        self.assertEqual(wrong.execute([step]), 1)
        self.assertEqual(fb.read_steps(other)[-1].verdict, "FAIL")
        self.assertIn("m1", fb.step_log(other, "0.5", 1).read_text())

    def test_an_existing_marker_root(self):
        root = self.out / "markers/m1/root"
        root.mkdir(parents=True)
        _, lines = self.plan(marker_files(), (1, 4), query=Query(heads={str(root): COMMIT_M1}))
        self.assertIn(f"# 1.8.m1.1 skipped: marker root exists at {COMMIT_M1}", lines)
        with self.assertRaises(fb.UsageError):
            self.plan(marker_files(), (1, 4), query=Query(heads={str(root): OTHER_SHA}))

    def test_a_built_marker_counts_for_later_invocations(self):
        folder = self.out / "markers/m2"
        folder.mkdir(parents=True)
        (folder / "binary.sha256").write_text("a" * 64 + "  /x/phosphor\n")
        _, lines = self.plan(marker_files(), (4,))
        self.assertNotIn("# 4.01a.o skipped: marker m2 not built (--markers all)", lines)
        self.assertTrue(any(line.startswith("4.01a.o ") for line in lines))


# --- R4 -----------------------------------------------------------------------------------------------------------------------------
def clip(sid, group, subdir, **kw):
    return entry(sid, row=18, phase="pre", type="clip", group=group, subdir=subdir, timeout=3600, min_free_gib=35, continue_exits=[0, 1], **kw)


class Clips(PlanCase):
    FILES = {"01a.json": brief_file("01a", steps=[clip("01a.c1", "blend", "clip-blend", disk_gib=30), clip("01a.c2", "blend-b", "clip-blend")])}

    def test_a_clip_is_a_pause_and_a_run(self):
        battery, lines = self.plan(self.FILES, (18,))
        check = f"{self.out}/f16-check/a1"
        pause = f"python3 -I {REPO}/tools/battery_pause.py --rest 120 --low 40 --high 60"
        binary = f"{self.out}/root/build/release/phosphor"
        wanted = ["18.pre0 builtin attempt",
                  f"18.01a.c1.pause none {pause}",
                  f"18.01a.c1 self {UV_U} tools/f16_clip_check.py --binary {binary} --run --only blend --out {check}/clip-blend --timeout 3600",
                  f"18.01a.c2.pause none {pause}",
                  f"18.01a.c2 self {UV_U} tools/f16_clip_check.py --binary {binary} --run --only blend-b --out {check}/clip-blend --timeout 3600"]
        positions = [lines.index(line) for line in wanted]
        self.assertEqual(positions, list(range(positions[0], positions[0] + 5)))
        first = next(s for s in battery.planned if s.id == "18.01a.c1")
        self.assertEqual((first.min_free_gib, first.expect_exit, first.disk_gib), (35, (0, 1), 30))
        second = next(s for s in battery.planned if s.id == "18.01a.c2")
        self.assertIsNone(second.disk_gib)
        ids = self.ids(lines)
        self.assertEqual(ids[ids.index("18.01a.c2") + 1], "18.1")

    def previous_attempt(self, second_verdict="PASS"):
        (self.out / "f16-check/a1/clip-blend").mkdir(parents=True)
        (self.out / "steps.txt").write_text("10:00:00 row 18 step 18.01a.c1 r1 exit 0 PASS 01a: typed reason a1\n"
                                            f"10:05:00 row 18 step 18.01a.c2 r1 exit 0 {second_verdict} 01a: typed reason a1\n")

    def test_a_passed_previous_attempt_is_linked(self):
        self.previous_attempt()
        _, lines = self.plan(self.FILES, (18,))
        self.assertIn("18.01a.c1 builtin link-clip a1/clip-blend", lines)
        self.assertIn("# 18.01a.c2 skipped: clip-blend linked from a1", lines)
        self.assertFalse(any(line.startswith(("18.01a.c1.pause", "18.01a.c2.pause", "18.01a.c2 ")) for line in lines))

    def test_a_failed_clip_step_means_every_step_runs_again(self):
        self.previous_attempt("FAIL")
        _, lines = self.plan(self.FILES, (18,))
        self.assertFalse(any("link-clip" in line for line in lines))
        for sid in ("18.01a.c1.pause", "18.01a.c1", "18.01a.c2.pause", "18.01a.c2"):
            self.assertIn(sid, self.ids(lines))

    def test_the_folder_must_exist_for_a_link(self):
        (self.out / "f16-check/a1").mkdir(parents=True)
        (self.out / "steps.txt").write_text("10:00:00 row 18 step 18.01a.c1 r1 exit 0 PASS 01a: typed reason a1\n"
                                            "10:05:00 row 18 step 18.01a.c2 r1 exit 0 PASS 01a: typed reason a1\n")
        _, lines = self.plan(self.FILES, (18,))
        self.assertFalse(any("link-clip" in line for line in lines))

    def test_link_clip_creates_the_symlink_and_never_overwrites(self):
        self.previous_attempt()
        battery, _ = self.plan(self.FILES, (18,))
        link = next(s for s in battery.planned if s.id == "18.01a.c1")
        (self.out / "f16-check/a2").mkdir()
        self.assertEqual(battery.execute([link]), 0)
        self.assertTrue((self.out / "f16-check/a2/clip-blend").is_symlink())
        self.assertEqual((self.out / "f16-check/a2/clip-blend").resolve(), (self.out / "f16-check/a1/clip-blend").resolve())
        self.assertEqual(battery.execute([link]), 1)
        self.assertEqual(fb.read_steps(self.out)[-1].verdict, "FAIL")


# --- R5 -----------------------------------------------------------------------------------------------------------------------------
class Partitions(PlanCase):
    def test_row_18_selector_minus_other_invocations_and_exclusions(self):
        files = {"rows.json": {"schema": S_ROWS, "row18": [{"id": "18.1", "only": "rest", "why": "the rest"},
                                                           {"id": "18.2", "only": ["A"], "variant": "overflow", "why": "A on the overflow path"},
                                                           {"id": "18.3", "only": ["B"], "why": "B alone"}],
                              "exclusions": {"18": {"C": "excluded on purpose"}}},
                 "01a.json": brief_file("01a")}
        battery, _ = self.plan(files, (18,))
        first, second, third = battery.partition(18)
        self.assertEqual((first.step_id, first.only, first.selector), ("18.1", ["A", "D", "E"], "rest"))
        self.assertEqual((second.step_id, second.only, second.variant), ("18.2", ["A"], "overflow"))
        self.assertEqual((third.step_id, third.only), ("18.3", ["B"]))

    def test_row_22_capture_rest_is_split_by_rt(self):
        files = {"rows.json": {"schema": S_ROWS, "row22": [{"id": "22.1", "only": "capture-rest", "validate": True, "why": "every capture"}]},
                 "01a.json": brief_file("01a")}
        battery, lines = self.plan(files, (18, 22))
        plain, api, shader = battery.partition(22)
        self.assertEqual((plain.step_id, plain.only, plain.validate, plain.api_only), ("22.1", ["A", "B", "C", "E"], True, False))
        self.assertEqual((api.step_id, api.only, api.validate, api.api_only), ("22.1.api", ["D"], False, True))
        # decision D1 (closure round 2026-12-06): the RT key runs again under API + shader validation, into its own folder
        self.assertEqual((shader.step_id, shader.only, shader.validate, shader.api_only, shader.shader_rt), ("22.1.sv", ["D"], True, False, True))
        sv_line = next(line for line in lines if line.startswith("22.1.sv "))
        self.assertIn(f"--out {self.out}/rows/22/22.1.sv/r1 --validate --only D", sv_line)
        self.assertNotIn("MTL_DEBUG_LAYER=1", sv_line)   # f16_check --validate sets the four MTL_* variables in the child itself
        sv_step = next(s for s in battery.planned if s.id == "22.1.sv")
        self.assertEqual(sv_step.post, [("validation-count", {"keys": ["D"], "suffix": "@validate"}, True)])
        plain_line = next(line for line in lines if line.startswith("22.1 "))
        self.assertIn("--validate --only A --only B --only C --only E", plain_line)
        api_line = next(line for line in lines if line.startswith("22.1.api "))
        self.assertIn("env MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog", api_line)
        self.assertIn(f"--out {self.out}/rows/22/22.1.api/r1 --only D", api_line)
        self.assertNotIn("--validate", api_line)
        step = next(s for s in battery.planned if s.id == "22.1.api")
        self.assertEqual(step.post, [("api-validation", {"keys": ["D"]}, False)])

    def test_a_row_absent_from_the_file_keeps_the_default(self):
        files = {"rows.json": {"schema": S_ROWS, "row18": [{"id": "18.1", "only": "rest", "why": "the rest"}]}, "01a.json": brief_file("01a")}
        battery, lines = self.plan(files, (18, 19))
        (nineteen,) = battery.partition(19)
        self.assertEqual((nineteen.step_id, nineteen.family, nineteen.only), ("19.1", "apple9", ["A", "B", "C", "D", "E"]))
        self.assertIn("--family apple9", next(line for line in lines if line.startswith("19.1 ")))

    def test_two_selectors_in_a_row_are_refused(self):
        files = {"rows.json": {"schema": S_ROWS, "row18": [{"id": "18.1", "only": "rest", "why": "one"}, {"id": "18.2", "only": "capture-rest", "why": "two"}]}}
        with self.assertRaises(fb.UsageError) as caught:
            fb.load_manifest(self.write_manifest(files, self.fresh_folder()))
        self.assertIn("rows.json", str(caught.exception))
        self.assertIn("selector", str(caught.exception))

    def test_row_19_invocations_get_the_family_option(self):
        files = {"rows.json": {"schema": S_ROWS, "row19": [{"id": "19.1", "only": ["A"], "why": "A on apple9"}]}, "01a.json": brief_file("01a")}
        _, lines = self.plan(files, (18, 19))
        self.assertIn("--family apple9", next(line for line in lines if line.startswith("19.1 ")))


# --- R6 -----------------------------------------------------------------------------------------------------------------------------
def prep(sid, check, **kw):
    return entry(sid, "prep", check=check, **kw)


WATCH = {"interpreters": ["zsh"], "scripts": [{"name": "f16_battery.sh"}]}


class PrepOwnerPending(PlanCase):
    def prep_battery(self, entries, allow=False):
        owner = {"O1": {"question": "Open?", "answer": None, "rows": [0]}, "O2": {"question": "Answered?", "answer": "yes", "rows": [0]}}
        files = {"01a.json": brief_file("01a", steps=entries), "owner.json": {"schema": S_OWNER, "items": owner}}
        mdir = self.write_manifest(files, self.mdir)
        battery = fb.Battery(fb.Context(self.out, self.root, mdir), runner=Runner(), query=Query(), clock=CLOCK, registry=plan_registry(),
                             manifest=fb.load_manifest(mdir), options=fb.Options(rows=(2,), allow_open_prep=allow))
        battery.watch_set = WATCH
        return battery

    def run_prep(self, battery, sid):
        step = next(s for s in battery.build_plan() if isinstance(s, fb.Step) and s.id == sid)
        code = battery.execute([step])
        record = fb.read_steps(self.out)[-1]
        return code, step, record, fb.step_log(self.out, sid, record.k).read_text()

    def test_allowlist_present_and_absent(self):
        allow = self.root / "tools/testdata/metal_log_allowlist.txt"
        allow.parent.mkdir(parents=True)
        allow.write_text("first line\nknown notice line\n")
        battery = self.prep_battery([prep("01a.p1", {"allowlist": "known notice line"}), prep("01a.p2", {"allowlist": "unknown line"})])
        code, _, record, _ = self.run_prep(battery, "0.3.01a.p1")
        self.assertEqual((code, record.verdict), (0, "PASS"))
        code, step, record, text = self.run_prep(battery, "0.3.01a.p2")
        self.assertEqual((code, record.verdict, step.fatal), (1, "FAIL", True))
        self.assertIn("unknown line", text)

    def test_process_set_matched_and_unmatched(self):
        battery = self.prep_battery([prep("01a.p1", {"process_set": "zsh tools/f16_battery.sh build/f16-final"}),
                                     prep("01a.p2", {"process_set": "vim notes.txt"})])
        self.assertEqual(self.run_prep(battery, "0.3.01a.p1")[2].verdict, "PASS")
        self.assertEqual(self.run_prep(battery, "0.3.01a.p2")[2].verdict, "FAIL")

    def test_script_functions(self):
        script = self.root / "shaders/pipelines.mtl4-json"
        script.parent.mkdir(parents=True)
        script.write_text('{"functions": ["forward_generic", "reflection_rt_lobe"]}')
        battery = self.prep_battery([prep("01a.p1", {"script_functions": ["forward_generic", "reflection_rt_lobe"]}),
                                     prep("01a.p2", {"script_functions": ["forward_generic", "no_such_function"]})])
        self.assertEqual(self.run_prep(battery, "0.3.01a.p1")[2].verdict, "PASS")
        code, _, record, text = self.run_prep(battery, "0.3.01a.p2")
        self.assertEqual((code, record.verdict), (1, "FAIL"))
        self.assertIn("no_such_function", text)

    def test_an_unmet_check_with_an_unanswered_owner_is_open_owner(self):
        battery = self.prep_battery([prep("01a.p1", {"process_set": "vim notes.txt"}, owner="O1"), prep("01a.p2", {"process_set": "vim notes.txt"}, owner="O2"),
                                     prep("01a.p3", {"process_set": "zsh tools/f16_battery.sh x"}, owner="O1")])
        code, _, record, text = self.run_prep(battery, "0.3.01a.p1")
        self.assertEqual((code, record.verdict), (0, "OPEN-OWNER"))
        self.assertTrue(text.startswith("unmet;"), text)
        self.assertEqual(self.run_prep(battery, "0.3.01a.p2")[2].verdict, "FAIL")
        self.assertEqual(self.run_prep(battery, "0.3.01a.p3")[2].verdict, "OPEN-OWNER")

    def test_allow_open_prep_makes_an_unmet_check_not_fatal(self):
        battery = self.prep_battery([prep("01a.p1", {"process_set": "vim notes.txt"})], allow=True)
        _, step, record, text = self.run_prep(battery, "0.3.01a.p1")
        self.assertEqual((step.fatal, record.verdict), (False, "FAIL"))
        self.assertTrue(text.startswith("OPEN (--allow-open-prep):"), text)

    def test_no_prep_entry_means_no_0_3_and_prep_sits_between_0_2_and_0_4(self):
        _, lines = self.plan({"01a.json": brief_file("01a", steps=[command("01a.a", ["ctest", "--test-dir", "{B}"])])}, (2,))
        self.assertFalse(any(i.startswith("0.3") for i in self.ids(lines)))
        battery = self.prep_battery([prep("01a.p1", {"process_set": "x"}), prep("01a.p2", {"process_set": "y"})])
        ids = self.ids(battery.render_plan(battery.build_plan()))
        self.assertEqual(ids[:6], ["0.1", "0.2", "0.3.01a.p1", "0.3.01a.p2", "0.4", "0.6"])

    def test_merged_trigger_fires_only_when_both_files_exist(self):
        doc = {"schema": S_PENDING, "pending": [{"id": "P1", "trigger": {"merged": "05"}, "what": "key of 05"}]}
        self.assertEqual(fb.fired_pending(self.root, doc, self.briefs), set())
        (self.briefs / "05.md").write_text("# brief\n")
        self.assertEqual(fb.fired_pending(self.root, doc, self.briefs), set())
        (self.briefs / "05-report.md").write_text("# report\n")
        self.assertEqual(fb.fired_pending(self.root, doc, self.briefs), {"P1"})

    def test_file_trigger_needs_the_file_and_the_regex(self):
        doc = {"schema": S_PENDING, "pending": [{"id": "P2", "trigger": {"file": "tools/f16_keys/zz.py", "regex": "^KEYS"}, "what": "a key module"}]}
        self.assertEqual(fb.fired_pending(self.root, doc, self.briefs), set())
        (self.root / "tools/f16_keys").mkdir(parents=True)
        (self.root / "tools/f16_keys/zz.py").write_text("# nothing\n")
        self.assertEqual(fb.fired_pending(self.root, doc, self.briefs), set())
        (self.root / "tools/f16_keys/zz.py").write_text("# nothing\nKEYS = {}\n")
        self.assertEqual(fb.fired_pending(self.root, doc, self.briefs), {"P2"})


# --- R7 -----------------------------------------------------------------------------------------------------------------------------
class ValidateSplit(PlanCase):
    def test_validate_splits_the_selection_by_rt(self):
        run = entry("01a.v", row=4, type="f16-run", only=["A", "D"], out="own", expect="green", validate=True)
        battery, lines = self.plan({"01a.json": brief_file("01a", steps=[run])}, (4,))
        binary = f"{self.out}/root/build/release/phosphor"
        plain = f"4.01a.v self {UV_M} tools/f16_check.py --run --expect green --binary {binary} --out {self.out}/rows/04/4.01a.v/r1 --validate --only A"
        api = (f"4.01a.v.api self env MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog {UV_M} tools/f16_check.py --run --expect green --binary {binary} "
               f"--out {self.out}/rows/04/4.01a.v.api/r1 --only D")
        self.assertEqual(lines.index(plain) + 1, lines.index(api))
        step = next(s for s in battery.planned if s.id == "4.01a.v.api")
        self.assertEqual(step.post, [("api-validation", {"keys": ["D"]}, False)])

    def test_a_part_without_keys_is_skipped(self):
        run = entry("01a.v", row=4, type="f16-run", only=["A"], out="own", expect="green", validate=True)
        _, lines = self.plan({"01a.json": brief_file("01a", steps=[run])}, (4,))
        self.assertIn("# 4.01a.v.api skipped: no selected keys", lines)

    def test_expect_red_timeout_and_out_row18(self):
        run = entry("01a.v", row=18, phase="post", type="f16-run", only=["A"], out="row18", expect="red", timeout=120, extra=["--debug-x", "1"], signal="shadow")
        battery, lines = self.plan({"01a.json": brief_file("01a", steps=[run])}, (18,))
        line = next(line for line in lines if line.startswith("18.01a.v "))
        self.assertIn(f"--expect red --binary {self.out}/root/build/release/phosphor --out {self.out}/f16-check/a1 --signal shadow --timeout 120 "
                      "--extra=--debug-x --extra=1 --only A", line)
        self.assertEqual(next(s for s in battery.planned if s.id == "18.01a.v").timeout, 28800)
        own = entry("01a.w", row=4, type="f16-run", only=["A"], out="own", expect="green")
        battery, _ = self.plan({"01a.json": brief_file("01a", steps=[own])}, (4,))
        self.assertEqual(next(s for s in battery.planned if s.id == "4.01a.w").timeout, 7200)


# --- R8 -----------------------------------------------------------------------------------------------------------------------------
class IdsHooksFolders(PlanCase):
    def test_a_step_of_brief_13b_lands_in_row_18(self):
        files = {"13b.json": brief_file("13b", steps=[command("13b.c", ["ctest", "--test-dir", "{B}"], row=18, phase="post")])}
        battery, lines = self.plan(files, (18,))
        self.assertIn("18.13b.c", self.ids(lines))
        runner = Runner()
        battery.runner = runner
        step = next(s for s in battery.planned if s.id == "18.13b.c")
        self.assertEqual(battery.execute([step]), 0)
        self.assertTrue((self.out / "rows/18/18.13b.c/r1").is_dir())
        self.assertRegex((self.out / "steps.txt").read_text(), r"\d\d:\d\d:\d\d row 18 step 18\.13b\.c r1 exit 0 PASS ")
        self.assertEqual(runner.calls[0]["argv"], ["ctest", "--test-dir", f"{self.out}/root/build/release"])
        self.assertEqual(runner.calls[0]["cwd"], f"{self.out}/root")
        self.assertEqual(runner.calls[0]["log"], str(self.out / "rows/18/18.13b.c.r1.log"))

    def test_a_dotted_brief_id_lands_in_its_row_folder(self):
        files = {"08.json": brief_file("08", steps=[command("08.a1", ["ctest", "--test-dir", "{B}"], row=4, phase="post")])}
        battery, _ = self.plan(files, (4,))
        step = next(s for s in battery.planned if s.id == "4.08.a1")
        self.assertEqual(battery.execute([step]), 0)
        self.assertTrue((self.out / "rows/04/4.08.a1/r1").is_dir())
        self.assertFalse((self.out / "rows/08").exists())

    def test_a_pre_step_runs_before_the_fixed_steps_of_its_row(self):
        files = {"01a.json": brief_file("01a", steps=[command("01a.p", ["ctest", "--test-dir", "{B}"], row=4, phase="pre")])}
        _, lines = self.plan(files, (4,))
        heading = lines.index("# row 4: visual_check, 8 benches, API + shader validation, each graph debug flag")
        self.assertEqual(lines[heading + 1].split()[0], "4.01a.p")
        ids = self.ids(lines)
        self.assertEqual(ids[ids.index("4.01a.p") + 1], "4.1")

    def test_a_row_24_step_follows_24_10(self):
        files = {"01a.json": brief_file("01a", steps=[command("01a.z", ["ctest", "--test-dir", "{B}"], row=24, phase="post")])}
        _, lines = self.plan(files, (24,))
        ids = self.ids(lines)
        self.assertEqual(ids[ids.index("24.10") + 1], "24.01a.z")

    def test_an_empty_manifest_keeps_46a_plan_text(self):
        _, lines = self.plan({}, (2, 18))
        self.assertIn("# 18.pre: no manifest steps", lines)
        self.assertIn("# 2.post: no manifest steps", lines)
        self.assertFalse(any(line.startswith("# 2.pre") for line in lines))
        _, lines = self.plan({}, (24,))
        self.assertFalse(any(line.startswith(("# 24.pre", "# 24.post")) for line in lines))

    def test_a_manual_entry_without_a_row_is_a_manual_step_of_row_26(self):
        files = {"02.json": brief_file("02", steps=[entry("02.m", "manual", why="the owner confirms the display stayed on")])}
        battery, lines = self.plan(files, (26,))
        self.assertIn("26.02.m manual 02: the owner confirms the display stayed on", lines)
        self.assertRegex(lines[-1], r"manual 1;")
        step = next(s for s in battery.planned if s.id == "26.02.m")
        self.assertEqual(battery.execute([step]), 0)
        self.assertEqual(fb.read_steps(self.out)[-1].verdict, "MANUAL")

    def test_plan_prints_the_manifest_line(self):
        mdir = self.write_manifest({"01a.json": brief_file("01a"), "02.json": brief_file("02")}, self.fresh_folder())
        code, out, err = run_main(["plan", str(self.out), "--repo", str(REPO), "--manifest", str(mdir), "--row", "2"])
        self.assertEqual(code, 0, err)
        self.assertIn(f"# manifest: {mdir} (2 files)", out.splitlines())
        empty = self.fresh_folder("empty")
        empty.mkdir()
        code, out, err = run_main(["plan", str(self.out), "--repo", str(REPO), "--manifest", str(empty), "--row", "2"])
        self.assertEqual(code, 0, err)
        self.assertIn(f"# manifest: none at {empty} (A6a defaults)", out.splitlines())

    def test_manifest_folder_of_plan_and_run(self):
        out = self.dir / "battery"
        self.assertEqual(fb.manifest_folder("plan", self.root, out), self.root / "tools/f16_battery")
        self.assertEqual(fb.manifest_folder("run", self.root, out), self.root / "tools/f16_battery")
        (out / "root/tools/f16_battery").mkdir(parents=True)
        self.assertEqual(fb.manifest_folder("run", self.root, out), out / "root/tools/f16_battery")
        self.assertEqual(fb.manifest_folder("plan", self.root, out), self.root / "tools/f16_battery")

    def test_load_manifest_of_an_unreadable_file(self):
        folder = self.fresh_folder()
        folder.mkdir()
        (folder / "x.json").write_text("{}")
        with self.assertRaises(fb.UsageError) as caught:
            fb.load_manifest(folder)
        self.assertIn("manifest files present at", str(caught.exception))
        self.assertIn("x.json: schema None, expected 'phos.f16-battery-brief.v1'", str(caught.exception))
        self.assertEqual(fb.load_manifest(self.dir / "absent"), fb.EMPTY_MANIFEST)

    def test_gate_steps_of_a_row_a_marker_and_the_gates_map(self):
        files = {"01a.json": brief_file("01a", gates={"01A-RUN": {"class": "marker", "row": 4, "marker": "m1", "required": True, "why": "run on the marker"}}, steps=[
                     entry("01a.g", row=4, type="gate", ticket="01a", gates=["01a-QUIET"]),
                     entry("01a.h", "marker", row=4, marker="m1", required=False, cwd="marker", type="gate", ticket="01a", gates=["01a-QUIET", "45-SMOKE-A"])]),
                 "markers.json": {"schema": S_MARKERS, "markers": {"m1": {"commit": COMMIT_M1, "source": f"commit {COMMIT_M1}", "why": "marker"}}}}
        battery, lines = self.plan(files, (1, 4))
        root, mroot = f"{self.out}/root", f"{self.out}/markers/m1/root"
        self.assertIn(f"4.01a.g self python3 -I {root}/tools/f16_gates.py --ticket 01a --only 01a-QUIET --repo {root} --out {self.out}/rows/04/4.01a.g/r1/gates", lines)
        self.assertIn(f"4.01a.h self python3 -I {root}/tools/f16_gates.py --ticket 01a --only 01a-QUIET --only 45-SMOKE-A --repo {mroot} "
                      f"--out {self.out}/rows/04/4.01a.h/r1/gates", lines)
        self.assertIn(f"4.01a.01A-RUN self python3 -I {root}/tools/f16_gates.py --ticket 01a --only 01A-RUN --repo {mroot} --out {self.out}/rows/04/4.01a.01A-RUN/r1/gates",
                      lines)
        gate_step = next(s for s in battery.planned if s.id == "4.01a.01A-RUN")
        self.assertEqual((gate_step.marker, gate_step.cwd, gate_step.source), ("m1", "{MROOT}", "01a.json:gates/01A-RUN"))
        self.assertTrue(battery.manifest.marker_specs["m1"]["required"])

    def test_an_owner_entry_with_a_type_is_open_while_its_item_is_open(self):
        owner = {"schema": S_OWNER, "items": {"O1": {"question": "Open?", "answer": None, "rows": [4]}, "O2": {"question": "Answered?", "answer": "yes", "rows": [4]}}}
        files = {"01a.json": brief_file("01a", steps=[entry("01a.o", "owner", owner="O1", row=4, type="command", argv=["ctest", "--test-dir", "{B}"], expect_exit=0),
                                                      entry("01a.p", "owner", owner="O2", row=4, type="command", argv=["ctest", "--test-dir", "{B}"], expect_exit=0),
                                                      entry("01a.n", "owner", owner="O1", why="the owner decides")]),
                 "owner.json": owner}
        battery, lines = self.plan(files, (4,))
        by_id = {s.id: s for s in battery.planned}   # execute() replaces `planned` by the steps it is given
        self.assertEqual(battery.execute([by_id["4.01a.o"]]), 0)
        self.assertEqual(fb.read_steps(self.out)[-1].verdict, "OPEN-OWNER")
        self.assertEqual(battery.execute([by_id["4.01a.p"]]), 0)
        self.assertEqual(fb.read_steps(self.out)[-1].verdict, "PASS")
        self.assertNotIn("4.01a.n", self.ids(lines))
        self.assertIn(("01a", "01a.n", "owner", "the owner decides"), battery.manifest.coverage)

    def test_table_md_lists_the_coverage_and_the_markers(self):
        battery = self.battery(good_files(), ())
        battery.execute([])
        text = (self.out / "table.md").read_text()
        self.assertIn("## Manifest coverage\n- 01a 01a.b row: row 25 rebuilds the archive\n- 02 02-GPU row: fixed row 7 runs it", text)
        self.assertIn(f"## Markers\n- m1 {COMMIT_M1} not built", text)
        folder = self.out / "markers/m1"
        folder.mkdir(parents=True)
        (folder / "binary.sha256").write_text("c" * 64 + "  /x/phosphor\n" + "d" * 64 + "  /x/m.metallib\n")
        battery.execute([])
        self.assertIn(f"- m1 {COMMIT_M1} {'c' * 64}", (self.out / "table.md").read_text())

    def test_the_manifest_in_memory(self):
        manifest = fb.load_manifest(self.write_manifest(good_files(), self.fresh_folder()))
        self.assertEqual(manifest.markers, ("m1",))
        self.assertEqual(manifest.marker_specs, {"m1": {"commit": COMMIT_M1, "source": f"first-parent {MERGE}", "required": True, "debug": False}})
        self.assertEqual(manifest.owner_answers, {"O1": None})
        self.assertEqual(manifest.files, ("01a.json", "02.json", "03.json", "markers.json", "owner.json", "pending.json", "rows.json"))
        self.assertEqual([s.id for s in manifest.prep], ["0.3.02.b"])
        self.assertEqual(sorted((c[0], c[1], c[2]) for c in manifest.coverage), [("01a", "01a.b", "row"), ("02", "02-GPU", "row")])
        self.assertEqual([s.id for s in manifest.steps[(4, "pre")]], ["4.01a.a"])
        self.assertEqual([s.id for s in manifest.steps[(4, "post")]], ["4.01a.m"])
        self.assertEqual([s.id for s in manifest.steps[(18, "post")]], ["18.01a.01A-RUN"])
        self.assertEqual([s.id for s in manifest.steps[(26, "post")]], ["26.02.a"])
        self.assertEqual(manifest.steps[(4, "post")][0].marker, "m1")
        self.assertEqual(manifest.steps[(4, "post")][0].source, "01a.json:01a.m")
        self.assertEqual([i.step_id for i in manifest.partition["18"]], ["18.1"])
        self.assertEqual((manifest.partition["18"][0].selector, manifest.partition["18"][0].only), ("rest", []))


# --- the builtins the manifest steps use ------------------------------------------------------------------------------------------
class ManifestBuiltins(PlanCase):
    def write_run(self, step_id, k):
        (self.out / f"rows/{int(step_id.split('.')[0]):02d}/{step_id}/r{k}").mkdir(parents=True)
        with open(self.out / "steps.txt", "a") as handle:
            handle.write(f"10:00:00 row {step_id.split('.')[0]} step {step_id} r{k} exit 0 PASS typed name\n")

    def key_file(self, base, key, name, text, suffix=""):
        folder = f16_check.key_dir(base, key, suffix)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
        return folder / name

    def test_compare_files_between_a_step_and_the_attempt(self):
        compare = entry("01a.c", row=4, type="compare-files", left={"out": "step:01a.s", "key": "A", "files": ["engine.pfm"]},
                        right={"out": "row18", "key": "A", "suffix": "@overflow", "files": ["engine.pfm"]})
        files = {"01a.json": brief_file("01a", steps=[command("01a.s", ["ctest", "--test-dir", "{B}"], row=4), compare])}
        battery, _ = self.plan(files, (4,))
        self.write_run("4.01a.s", 1)
        with open(self.out / "steps.txt", "a") as handle:
            handle.write("10:00:00 row 18 step 18.C r1 exit 0 PASS completeness a1\n")
        self.key_file(self.out / "rows/04/4.01a.s/r1", "A", "engine.pfm", "same")
        right = self.key_file(self.out / "f16-check/a1", "A", "engine.pfm", "same", "@overflow")
        step = next(s for s in battery.planned if s.id == "4.01a.c")
        self.assertEqual(step.kind, "builtin")
        self.assertEqual(battery.execute([step]), 0)
        right.write_text("other")
        self.assertEqual(battery.execute([step]), 1)
        right.unlink()
        self.assertEqual(battery.execute([step]), 1)

    def test_log_check_and_report_check(self):
        log = entry("01a.l", row=4, type="log-check", out="step:01a.s", keys=["A"], require=[r"^PIPELINES .*\(draws 0\)"], forbid=["Validation Error"])
        report = entry("01a.r", row=4, type="report-check", out="step:01a.s", keys=["A"], fields={"pipelines.measured.fallbackDraws": 0})
        files = {"01a.json": brief_file("01a", steps=[command("01a.s", ["ctest", "--test-dir", "{B}"], row=4), log, report])}
        battery, _ = self.plan(files, (4,))
        self.write_run("4.01a.s", 1)
        base = self.out / "rows/04/4.01a.s/r1"
        self.key_file(base, "A", "engine.log", "PIPELINES requests 3 fallbacks 0 (draws 0)\n")
        self.key_file(base, "A", "report.json", json.dumps({"pipelines": {"measured": {"fallbackDraws": 0}}}))
        by_id = {s.id: s for s in battery.planned}
        self.assertEqual(battery.execute([by_id["4.01a.l"]]), 0)
        self.assertEqual(battery.execute([by_id["4.01a.r"]]), 0)
        self.key_file(base, "A", "engine.log", "PIPELINES requests 3 fallbacks 0 (draws 0)\nMetal Validation Error: x\n")
        self.key_file(base, "A", "report.json", json.dumps({"pipelines": {"measured": {"fallbackDraws": 2}}}))
        self.assertEqual(battery.execute([by_id["4.01a.l"]]), 1)
        self.assertEqual(battery.execute([by_id["4.01a.r"]]), 1)

    def test_0_2_runs_check_manifest_and_refuses_untracked_files(self):
        self.write_manifest(good_files())
        step = fb.Step(id="0.2", row=0, name="manifest", kind="builtin", builtin="manifest", fatal=True)
        for status, code in (("", 0), ("?? tools/f16_battery/new.json\n", 1)):
            battery = fb.Battery(fb.Context(self.dir / f"o{code}", self.root, self.mdir), runner=Runner(), query=Query(status=status), clock=CLOCK,
                                 registry=r1_registry(), manifest=fb.EMPTY_MANIFEST)
            self.assertEqual(battery.execute([step]), code, status)
        broken = good_files()
        broken["01a.json"]["procedure_sha256"] = "0" * 64
        self.write_manifest(broken)
        battery = fb.Battery(fb.Context(self.dir / "o3", self.root, self.mdir), runner=Runner(), query=Query(), clock=CLOCK, registry=r1_registry())
        self.assertEqual(battery.execute([step]), 1)
        self.assertIn("stale", fb.step_log(self.dir / "o3", "0.2", 1).read_text())

    def test_check_manifest_command_line(self):
        code, out, err = run_main(["check-manifest", "--repo", str(REPO), "--manifest", str(self.dir / "absent"), "--briefs", str(self.briefs)])
        self.assertEqual(code, 1, err)
        self.assertIn(f"01a: procedure sha256 {H01A}", out.splitlines())
        code, _, err = run_main(["check-manifest", "--repo", str(self.root), "--briefs", str(self.dir / "no-briefs")])
        self.assertEqual(code, 2)
        self.assertIn("briefs", err)
        code, _, err = run_main(["check-manifest", "--repo", str(self.root)])
        self.assertEqual(code, 2)
        self.assertIn("registry", err)


if __name__ == "__main__":
    unittest.main()
