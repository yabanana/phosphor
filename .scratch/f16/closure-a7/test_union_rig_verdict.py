#!/usr/bin/env python3
"""F16.46 (WP UNION): CPU tests of union_rig_verdict.py, union-rigs.sh's decision-D1 refusals and the UNION step fragment.
Stdlib only:  python3 -I .scratch/f16/closure-a7/test_union_rig_verdict.py

The verdict runs against a stub r7_rig_verdict.py (copied beside it in a temporary folder) whose exit code the test chooses, so only the
union evidence is judged here (the hold judge has its own tests in test_r7_rig_verdict.py)."""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
STUB = "import sys, os\nprint('R7-RUN stub')\nsys.exit(int(os.environ.get('STUB_RC', '0')))\n"


def log_text(gate=(1, 0, 0), owners=((30, "ready"),), edit=29, applied=30, scope=False, unions=(0x44, 0x04)):
    lines = []
    if edit is not None: lines.append(f"ROUTE-HOLD sheen-new edit at frame {edit}")
    lines += [f"[INFO] UNION-GATE frame {f}: target 0x{unions[0]:08x} current 0x{unions[1]:08x} owners {o}" for f, o in owners]
    if applied is not None: lines.append(f"ROUTE-HOLD sheen-new add-frame {edit} applied-frame {applied} held-observed 1")
    if gate is not None: lines.append("UNION-GATE moving-syncs %d | waited %d | control %d" % gate)
    if scope: lines.append("PIPELINE-DELAY-SCOPE union")
    lines.append("EXIT 0")
    return "\n".join(lines) + "\n"


# The owner-delay rigs (--debug-pipeline-delay 12 --debug-pipeline-delay-scope union): the owners wait 12 syncs (frames 30-41), the
# apply follows at 42 with the owners ready; the control applies at 30 (unwaited) and binds fallbacks after the edit.
OD = 12
OD_OWNERS = tuple((f, "waiting") for f in range(30, 42)) + ((42, "ready"),)


def od_text(gate=(13, 12, 0), owners=OD_OWNERS, applied=42, scope=True):
    return log_text(gate=gate, owners=owners, applied=applied, scope=scope)


class Verdict(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        shutil.copy(HERE / "union_rig_verdict.py", self.dir / "union_rig_verdict.py")
        (self.dir / "r7_rig_verdict.py").write_text(STUB)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def judge(self, expect, text, last=0, stub_rc=0, owner_delay=None, draws=0, move="grow"):
        (self.dir / "run.log").write_text(text)
        (self.dir / "run.json").write_text(json.dumps({"pipelines": {"lastFallbackFrame": last, "fallbackDraws": draws}}))
        extra = [] if owner_delay is None else [str(owner_delay)]
        p = subprocess.run([sys.executable, "-I", str(self.dir / "union_rig_verdict.py"), "U-x", expect, move, "0",
                            str(self.dir / "run.log"), str(self.dir / "run.json"), "1", "0", *extra],
                           capture_output=True, text=True, env=dict(os.environ, STUB_RC=str(stub_rc)))
        return p.returncode, p.stdout.strip().splitlines()[-1]

    def test_pass(self):
        self.assertEqual(self.judge("pass", log_text()), (0, "UNION-RUN U-x GREEN"))

    def test_pass_red_cases(self):
        cases = {
            "the hold judge is RED": dict(stub_rc=1),
            "no UNION-GATE line": dict(text=log_text(gate=None)),
            "the union never moved": dict(text=log_text(gate=(0, 0, 0))),
            "control set": dict(text=log_text(gate=(1, 0, 1))),
            "without the owners ready (waiting)": dict(text=log_text(owners=((30, "waiting"),))),
            "without the owners ready (None)": dict(text=log_text(owners=((29, "ready"),))),
            "a fallback use at frame 29 >= the edit frame 29": dict(last=29),
        }
        for reason, kw in cases.items():
            with self.subTest(reason=reason):
                rc, line = self.judge("pass", kw.get("text", log_text()), kw.get("last", 0), kw.get("stub_rc", 0))
                self.assertEqual(rc, 1)
                self.assertTrue(line.startswith("UNION-RUN U-x RED: ") and reason in line, line)

    def test_control(self):
        unwaited = ((30, "unwaited"),)
        self.assertEqual(self.judge("fail", log_text(gate=(1, 0, 1), owners=unwaited), last=31), (0, "UNION-RUN U-x FAILS-AS-REQUIRED"))
        for kw in (dict(last=0), dict(last=31, stub_rc=1), dict(last=31, text=log_text(gate=(1, 0, 0), owners=unwaited)),
                   dict(last=31, text=log_text(gate=None, owners=unwaited))):
            with self.subTest(**{k: v for k, v in kw.items() if k != "text"}):
                rc, line = self.judge("fail", kw.get("text", log_text(gate=(1, 0, 1), owners=unwaited)), kw["last"], kw.get("stub_rc", 0))
                self.assertEqual((rc, line), (1, "UNION-RUN U-x DID-NOT-FAIL"))

    def test_owner_delay_pass(self):
        self.assertEqual(self.judge("pass", od_text(), owner_delay=OD), (0, "UNION-RUN U-x GREEN"))
        self.assertEqual(self.judge("pass", log_text(), owner_delay=0), (0, "UNION-RUN U-x GREEN"))   # 0: the plain rigs

    def test_owner_delay_red_cases(self):
        cases = {
            "no PIPELINE-DELAY-SCOPE union line": dict(text=od_text(scope=False)),
            "the owners' term waited 11 < 12 syncs": dict(text=od_text(gate=(12, 11, 0), owners=OD_OWNERS[1:])),
            "the apply at frame 40 < the edit 29 + the delay 12": dict(text=od_text(applied=40, owners=OD_OWNERS[:10] + ((40, "ready"),))),
            "without the owners ready (waiting)": dict(text=od_text(applied=41)),
            "a fallback use at frame 35 >= the edit frame 29": dict(last=35),
        }
        for reason, kw in cases.items():
            with self.subTest(reason=reason):
                rc, line = self.judge("pass", kw.get("text", od_text()), kw.get("last", 0), owner_delay=OD)
                self.assertEqual(rc, 1)
                self.assertTrue(line.startswith("UNION-RUN U-x RED: ") and reason in line, line)

    def test_owner_delay_control(self):
        unwaited = ((30, "unwaited"),)
        ctl = lambda **kw: log_text(gate=(1, 0, 1), owners=unwaited, scope=kw.get("scope", True))
        self.assertEqual(self.judge("fail", ctl(), last=46, owner_delay=OD, draws=43), (0, "UNION-RUN U-x FAILS-AS-REQUIRED"))
        for kw in (dict(draws=0), dict(text=ctl(scope=False)), dict(last=0)):
            with self.subTest(**{k: v for k, v in kw.items() if k != "text"}):
                rc, line = self.judge("fail", kw.get("text", ctl()), kw.get("last", 46), owner_delay=OD, draws=kw.get("draws", 43))
                self.assertEqual((rc, line), (1, "UNION-RUN U-x DID-NOT-FAIL"))

    def test_episode_and_move(self):
        # Review round 1 (T2): every sync of the episode (edit + 1 .. the applied frame) logs a UNION-GATE line, each "waiting" or "ready"
        # (never "unwaited" in a pass), and each target gains bits over its current union (the held delta grows it; for MOVE shrink the held
        # release grows back the union the unheld edit shrank).  MOVE is grow or shrink.
        three = ((30, "waiting"), (31, "waiting"), (32, "ready"))
        self.assertEqual(self.judge("pass", log_text(gate=(3, 2, 0), owners=three, applied=32)), (0, "UNION-RUN U-x GREEN"))
        self.assertEqual(self.judge("pass", log_text(), move="shrink"), (0, "UNION-RUN U-x GREEN"))
        cases = {
            "the episode sync 31 owners unwaited": log_text(gate=(3, 2, 0), owners=((30, "waiting"), (31, "unwaited"), (32, "ready")), applied=32),
            "no UNION-GATE line for the episode sync 31": log_text(gate=(3, 2, 0), owners=((30, "waiting"), (32, "ready")), applied=32),
            "the target 0x00000004 does not grow the current union 0x00000044": log_text(unions=(0x04, 0x44)),
            "the target 0x00000044 does not grow the current union 0x00000044": log_text(unions=(0x44, 0x44)),
        }
        for reason, text in cases.items():
            with self.subTest(reason=reason):
                rc, line = self.judge("pass", text)
                self.assertEqual(rc, 1)
                self.assertTrue(line.startswith("UNION-RUN U-x RED: ") and reason in line, line)
        rc, line = self.judge("pass", log_text(), move="sideways")
        self.assertEqual(rc, 1)
        self.assertIn("INVALID (MOVE sideways: grow or shrink)", line)

    def test_no_edit_line_is_invalid(self):
        for expect in ("pass", "fail"):
            rc, line = self.judge(expect, log_text(edit=None, applied=None))
            self.assertEqual(rc, 1)
            self.assertIn("INVALID (no ROUTE-HOLD edit line)", line)


class Script(unittest.TestCase):
    """union-rigs.sh refuses a call whose decision-D1 declarations do not match its rig (before any launch: a missing binary is fine)."""

    def call(self, rig, sv, decl):
        out = tempfile.mkdtemp()
        env = {k: v for k, v in os.environ.items() if k != "MTL_SHADER_VALIDATION"}
        if sv: env["MTL_SHADER_VALIDATION"] = "1"
        p = subprocess.run(["zsh", str(HERE / "union-rigs.sh"), "/nonexistent/phosphor", out, rig, *([decl] if decl else [])],
                           capture_output=True, text=True, env=env)
        shutil.rmtree(out)
        return p.returncode, p.stdout

    def test_refusals(self):
        for rig in ("sheen-new", "sheen-new-d3", "sheen-new-control", "tt-new", "tt-new-d3", "tt-new-control", "sheen-new-owner-delay",
                    "sheen-new-owner-delay-control", "tt-new-owner-delay", "tt-new-owner-delay-control"):
            for sv, decl in ((0, None), (1, None), (0, "--no-pipeline-archive")):
                rc, out = self.call(rig, sv, decl)
                self.assertEqual(rc, 3, (rig, sv, decl, out))
                self.assertIn(f"UNION-RIG REFUSED {rig}: a shader-validated rig", out)
        for rig in ("shrink", "shrink-control"):
            for sv, decl in ((1, None), (1, "--no-pipeline-archive"), (0, "--no-pipeline-archive")):
                rc, out = self.call(rig, sv, decl)
                self.assertEqual(rc, 3, (rig, sv, decl, out))
                self.assertIn(f"UNION-RIG REFUSED {rig}: runs without shader validation", out)
        self.assertEqual(self.call("sheen-new", 1, "--bogus")[0], 2)
        self.assertEqual(self.call("nope", 0, None)[0], 3)   # an unknown rig is a shader-validated name first: refused, never launched

    def test_every_launch_line_carries_the_archive_rule(self):
        text = (HERE / "union-rigs.sh").read_text()
        launches = [l for l in text.splitlines() if re.match(r"\s+[\w-]+\) .*run U", l)]
        self.assertEqual(len(launches), 12)
        for line in launches:
            sv = "$VAL" in line
            rig = line.split(")")[0].strip()
            self.assertEqual(sv, "$NPA" in line, line)          # shader validation <=> --no-pipeline-archive
            self.assertEqual(not sv, "$API" in line, line)      # the shrink rigs: API validation with the archive
            self.assertEqual("control" in rig, "$CTRL" in line, line)
            owner = "owner-delay" in rig                        # the owner-delay rigs: the union scope, the judge told the delay
            self.assertEqual(owner, "$ODA" in line, line)
            self.assertEqual(owner, "OWNER_DELAY=$OD" in line, line)
            self.assertEqual(owner and "control" not in rig, "MIN_HELD=$OD" in line, line)
        self.assertIn("ODA=(--debug-pipeline-delay $OD --debug-pipeline-delay-scope union)", text)


class Fragment(unittest.TestCase):
    def test_steps_match_the_script_and_the_procedure(self):
        steps = json.loads((HERE / "steps" / "UNION.json").read_text())
        text = (HERE / "steps" / "UNION.md").read_text()
        script = (HERE / "union-rigs.sh").read_text()
        self.assertEqual(len(steps), 12)
        for s in steps:
            rig = s["id"].split(".", 1)[1]
            cmd = s["argv"][3]
            sv = not rig.startswith("shrink")
            self.assertIn(s["anchor"], text)
            self.assertEqual(s["argv"][:3], ["{LOCK}", "zsh", "-c"])
            self.assertIn(f" {rig}) ", script)
            self.assertEqual(cmd.startswith("MTL_SHADER_VALIDATION=1 "), sv, cmd)
            self.assertEqual(cmd.endswith(" --no-pipeline-archive"), sv, cmd)
            self.assertEqual("async" in s and "async_why" in s, sv, s["id"])
            self.assertNotIn("--pipeline-sync", cmd)
            verdict = "FAILS-AS-REQUIRED" if rig.endswith("-control") else "GREEN"
            self.assertEqual(s["expect_regex"], [f"^UNION-RIG {rig} {verdict}$"])


if __name__ == "__main__":
    unittest.main()
