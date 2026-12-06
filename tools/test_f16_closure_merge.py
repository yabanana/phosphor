#!/usr/bin/env python3
"""Tests of tools/f16_closure_merge.py (closure round, attempt 7).  No GPU.  Run directly or through tools/test_f16_battery.py (which imports
these cases, so the registered ctest runs them)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_battery as fb  # noqa: E402
import f16_brief  # noqa: E402
import f16_closure_merge as cm  # noqa: E402

BASE = "a" * 40


def quiet(function, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = function(*args, **kwargs)
    return code, out.getvalue()


def command(sid, argv, **kw):
    return {"id": sid, "anchor": "the twelve-char anchor", "class": "step", "row": 22, "type": "command", "why": "w", "argv": argv,
            "expect_exit": 0, **kw}


class Ids(unittest.TestCase):
    def test_both_written_forms_become_the_46c_form(self):
        self.assertEqual(cm.new_id("CTRL", "CTRL.09b1.d3"), "46c.CTRL-09b1-d3")
        self.assertEqual(cm.new_id("CTRL", "46c.CTRL-09b1-d3"), "46c.CTRL-09b1-d3")

    def test_foreign_or_malformed_ids_are_refused(self):
        for wp, sid in (("CTRL", "STEPS.x"), ("CTRL", "46c.STEPS-x"), ("CTRL", "CTRL.a b"), ("CTRL", 7), ("CTRL", "CTRL.")):
            with self.assertRaises(cm.MergeError, msg=sid):
                cm.new_id(wp, sid)

    def test_references_inside_the_fragment_follow_the_ids(self):
        entries = [command("STEPS.a", ["{LOCK}", "{BIN}", "--x", "{STEP of 22.STEPS.b}/f.json"]),
                   {"id": "STEPS.b", "anchor": "the twelve-char anchor", "class": "step", "row": 22, "type": "compare-files", "why": "w",
                    "left": {"out": "step:STEPS.a", "key": "k", "files": ["a"]}, "right": {"out": "marker:pre-16:STEPS.a", "key": "k", "files": ["a"]}},
                   {"id": "STEPS.c", "anchor": "the twelve-char anchor", "class": "step", "row": 22, "type": "patch-run", "why": "w",
                    "run": {"type": "command", "argv": ["cat", "{STEP of 22.46c.STEPS-a}/x"], "expect_exit": 0}},
                   command("STEPS.d", ["cat", "{STEP of 22.13b.x}/f"])]
        merged = cm.merge_fragment("STEPS", entries)
        self.assertEqual([e["id"] for e in merged], ["46c.STEPS-a", "46c.STEPS-b", "46c.STEPS-c", "46c.STEPS-d"])
        self.assertEqual(merged[0]["argv"][-1], "{STEP of 22.46c.STEPS-b}/f.json")
        self.assertEqual((merged[1]["left"]["out"], merged[1]["right"]["out"]), ("step:46c.STEPS-a", "marker:pre-16:46c.STEPS-a"))
        self.assertEqual(merged[2]["run"]["argv"][1], "{STEP of 22.46c.STEPS-a}/x")
        self.assertEqual(merged[3]["argv"][1], "{STEP of 22.13b.x}/f")   # another brief's id is never rewritten
        self.assertEqual(entries[0]["id"], "STEPS.a")                    # the input is not mutated

    def test_two_entries_that_collide_are_refused(self):
        with self.assertRaises(cm.MergeError):
            cm.merge_fragment("STEPS", [command("STEPS.a.b", ["true"]), command("STEPS.a-b", ["true"])])


class Render(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.steps = self.root / ".scratch/f16/closure-a7/steps"
        self.steps.mkdir(parents=True)
        (self.root / ".scratch/f16/briefs").mkdir(parents=True)
        (self.root / "tools/f16_battery").mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def fragment(self, wp, entries, text):
        (self.steps / f"{wp}.json").write_text(json.dumps(entries))
        (self.steps / f"{wp}.md").write_text(text)

    def test_brief_and_manifest(self):
        self.fragment("BAT", [command("BAT.x", ["true"], anchor="anchor text of BAT")], "anchor text of BAT\n## a heading\n")
        self.fragment("CTRL", [command("CTRL.y", ["true"], anchor="anchor text of CTRL")], "anchor text of CTRL\n")
        md, steps, notes = cm.render(cm.read_fragments(self.steps), BASE)
        self.assertEqual(notes, ["BAT.md: 1 heading line(s) `## ` demoted to `#### `"])
        self.assertEqual([s["id"] for s in steps], ["46c.BAT-x", "46c.CTRL-y"])
        brief = f16_brief.parse_text(md)
        self.assertEqual((brief["ticket"], brief["wave"], brief["base"], brief["gates"]), ("46c", 17, BASE, []))
        path = self.root / ".scratch/f16/briefs/46c.md"
        path.write_text(md)
        procedure = fb.procedure_text(path)
        for text in ("anchor text of BAT", "anchor text of CTRL", "### BAT", "### CTRL", "#### a heading"):
            self.assertIn(text, procedure)
        document = cm.manifest_document(path, steps)
        self.assertEqual(document["procedure_sha256"], hashlib.sha256(procedure.encode()).hexdigest())
        self.assertEqual((document["schema"], document["brief"], document["gates"]), (fb.SCHEMA_BRIEF, "46c", {}))

    def test_fragment_errors(self):
        self.fragment("BAT", [], "text ```json f16-brief\n")
        with self.assertRaises(cm.MergeError):
            cm.read_fragments(self.steps)
        (self.steps / "BAT.md").unlink()
        with self.assertRaises(cm.MergeError):
            cm.read_fragments(self.steps)
        (self.steps / "BAT.json").unlink()
        (self.steps / "bat.json").write_text("[]")
        (self.steps / "bat.md").write_text("x")
        with self.assertRaises(cm.MergeError):
            cm.read_fragments(self.steps)
        with self.assertRaises(cm.MergeError):
            cm.render([], "not-a-sha")

    def test_check_mode_reports_stale_outputs_and_writes_nothing(self):
        self.fragment("BAT", [command("BAT.x", ["true"], anchor="anchor text of BAT")], "anchor text of BAT\n")
        args = ["--repo", str(self.root), "--base", BASE, "--check"]
        code, text = quiet(cm.main, args)
        self.assertEqual(code, 1, text)
        self.assertIn("stale", text)
        self.assertFalse((self.root / ".scratch/f16/briefs/46c.md").exists())
        md, steps, _ = cm.render(cm.read_fragments(self.steps), BASE)
        path = self.root / ".scratch/f16/briefs/46c.md"
        path.write_text(md)
        (self.root / "tools/f16_battery/46c.json").write_text(json.dumps(cm.manifest_document(path, steps), indent=2) + "\n")
        code, text = quiet(cm.main, args)
        self.assertEqual(code, 0, text)
        self.assertIn("up to date (1 steps from 1 fragments)", text)
        self.fragment("BAT", [command("BAT.x", ["false"], anchor="anchor text of BAT")], "anchor text of BAT\n")   # a fragment edit
        self.assertEqual(quiet(cm.main, args)[0], 1)


class RealTree(unittest.TestCase):
    def test_the_committed_closure_brief_and_manifest_match_the_fragments(self):
        repo = HERE.parent
        if not (repo / ".scratch/f16/closure-a7/steps").is_dir():
            self.skipTest("no closure fragments in this tree")
        code, text = quiet(cm.main, ["--repo", str(repo), "--check"])
        self.assertEqual(code, 0, text)


if __name__ == "__main__":
    unittest.main()
