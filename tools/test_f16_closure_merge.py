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


class TicketIds(unittest.TestCase):
    """bat2: TINY / PAR5 / G43 / STEPS wrote their ids with a ticket or stem prefix (`22.a8r`, `35a.p5k1`, `43.run-a7`, `a7s.x`)."""

    def test_a_ticket_or_stem_prefix_stays_in_the_label(self):
        self.assertEqual(cm.new_id("TINY", "22.a8r"), "46c.TINY-22-a8r")
        self.assertEqual(cm.new_id("PAR5", "35a.p5k1"), "46c.PAR5-35a-p5k1")
        self.assertEqual(cm.new_id("STEPS", "a7s.14a-d12-hitch"), "46c.STEPS-a7s-14a-d12-hitch")
        for sid in ("STEPS.x", "46c.x", "46c.STEPS-x", "22.", ".x", "22.a b"):   # another WP's name, the 46c brief, malformed
            with self.assertRaises(cm.MergeError, msg=sid):
                cm.new_id("TINY", sid)

    def test_references_follow_inside_and_across_fragments(self):
        g43 = [command("43.run", ["true"]), command("43.ctl", ["cat", "{STEP of 17.43.run}/x"]), command("22.same", ["true"])]
        tiny = [command("22.a8r", ["cat", "{STEP of 17.43.run}/y", "{STEP of 22.22.same}/z"]), command("22.same", ["true"])]
        steps = cm.render([("G43", g43, "t"), ("TINY", tiny, "t")], BASE)[1]
        by_id = {s["id"]: s for s in steps}
        self.assertEqual(by_id["46c.G43-43-ctl"]["argv"][1], "{STEP of 17.46c.G43-43-run}/x")
        self.assertEqual(by_id["46c.TINY-22-a8r"]["argv"][1], "{STEP of 17.46c.G43-43-run}/y")   # another fragment's id
        self.assertEqual(by_id["46c.TINY-22-a8r"]["argv"][2], "{STEP of 22.46c.TINY-22-same}/z")  # own id first when two fragments write it

    def test_an_id_of_another_manifest_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)
            (folder / "22.json").write_text(json.dumps({"schema": fb.SCHEMA_BRIEF, "brief": "22", "steps": [{"id": "22.a8"}]}))
            cm.check_ids([("TINY", [command("22.a8r", ["true"])], "t")], folder)
            with self.assertRaises(cm.MergeError):
                cm.check_ids([("TINY", [command("22.a8", ["true"])], "t")], folder)


INDENTED_22 = """{
  "schema": "phos.f16-battery-brief.v1",
  "brief": "22",
  "gates": {},
  "steps": [
    {
      "id": "22.a7",
      "anchor": "Final battery (device, W5-R2):",
      "class": "row",
      "why": "row 18",
      "row": 18
    },
    {
      "id": "22.a8",
      "anchor": "Final battery (device, W5-R2):",
      "class": "step",
      "why": "row 24, the literal band",
      "row": 24,
      "type": "command",
      "argv": ["python3", "-I", "tools/f16_band.py", "run"],
      "expect_exit": 0
    }
  ]
}
"""
ONE_LINE_43 = """{
  "schema": "phos.f16-battery-brief.v1", "brief": "43",
  "gates": {
    "43-RUN": {"class": "row", "row": 17, "why": "runs as 17.1"},
    "43-VALIDATE": {"class": "row", "row": 17, "why": "runs as 17.3"}
  },
  "steps": [
    {"id": "43.g1", "anchor": "5. the page", "class": "step", "row": 17, "type": "command", "argv": ["true"], "lock": "self", "expect_exit": 0, "why": "the page"},
    {"id": "43.h", "anchor": "the h text", "class": "none", "why": "h"}
  ]
}
"""
ROWS = """{
  "schema": "phos.f16-battery-rows.v1",
  "exclusions": {
    "18": {
      "k1": "r1"
    },
    "19": {
      "k1": "r1"
    }
  }
}
"""


class Supersession(unittest.TestCase):
    """bat2: a fragment entry's `supersedes` items turn the old entries into `superseded` ones, idempotently, in the files' own layout."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        for name, text in (("22.json", INDENTED_22), ("43.json", ONE_LINE_43), ("rows.json", ROWS)):
            (self.dir / name).write_text(text)
        run = {"id": "35a.k", "anchor": "the twelve-char anchor", "class": "step", "row": 18, "type": "f16-run", "only": ["k2", "k3"],
               "out": "own", "expect": "green", "why": "w", "supersedes": ["selector:18:k2", "selector:18:k3"]}
        self.fragments = [("G43", [command("43.run-a7", ["true"], supersedes=["gate:43:43-RUN"]), command("43.page-a7", ["true"], supersedes=["43.g1"])], "t"),
                          ("PAR5", [run], "t"),
                          ("TINY", [command("22.a8r", ["true"], supersedes=["22.a8"]), command("22.a8s", ["true"], supersedes=["22.a8"])], "t")]

    def tearDown(self):
        self.tmp.cleanup()

    def apply(self, fragments=None):
        edits = cm.supersede(self.dir, cm.supersession_claims(fragments or self.fragments))
        for path, text in edits.items():
            path.write_text(text)
        return edits

    def test_the_old_entries_become_superseded_and_a_rerun_changes_nothing(self):
        self.assertEqual(sorted(p.name for p in self.apply()), ["22.json", "43.json", "rows.json"])
        doc22, doc43, rows = (json.loads((self.dir / n).read_text()) for n in ("22.json", "43.json", "rows.json"))
        self.assertEqual(doc22["steps"][1], {"id": "22.a8", "anchor": "Final battery (device, W5-R2):", "class": "superseded",
                                             "by": "46c.TINY-22-a8r, 46c.TINY-22-a8s",
                                             "why": "row 24, the literal band || closure merge: superseded by 46c.TINY-22-a8r, 46c.TINY-22-a8s "
                                                    "(closure fragment TINY, merged by tools/f16_closure_merge.py)"})
        self.assertEqual(doc22["steps"][0]["class"], "row")
        self.assertEqual((doc43["gates"]["43-RUN"]["class"], doc43["gates"]["43-RUN"]["by"]), ("superseded", "46c.G43-43-run-a7"))
        self.assertEqual(doc43["gates"]["43-VALIDATE"]["class"], "row")
        self.assertEqual((doc43["steps"][0]["class"], doc43["steps"][0]["by"]), ("superseded", "46c.G43-43-page-a7"))
        self.assertEqual(set(rows["exclusions"]["18"]), {"k1", "k2", "k3"})
        self.assertIn("46c.PAR5-35a-k", rows["exclusions"]["18"]["k2"])
        self.assertEqual(rows["exclusions"]["19"], {"k1": "r1"})
        text43 = (self.dir / "43.json").read_text()   # the layout is kept: one-line entries stay on one line, the rest is untouched
        self.assertEqual(len(text43.splitlines()), len(ONE_LINE_43.splitlines()))
        self.assertIn('    {"id": "43.h", "anchor": "the h text", "class": "none", "why": "h"}\n', text43)
        text22 = (self.dir / "22.json").read_text()
        self.assertTrue(text22.startswith(INDENTED_22[:INDENTED_22.index('    {\n      "id": "22.a8"')]))
        self.assertIn('      "class": "superseded",\n', text22)
        self.assertEqual(self.apply(), {})                                   # re-run: nothing to change
        once = text22
        self.assertEqual((self.dir / "22.json").read_text(), once)

    def test_a_claim_that_changes_rewrites_by_and_keeps_the_old_why(self):
        self.apply()
        fragments = [f if f[0] != "TINY" else ("TINY", [command("22.a8r", ["true"], supersedes=["22.a8"])], "t") for f in self.fragments]
        self.assertEqual([p.name for p in self.apply(fragments)], ["22.json"])
        entry = json.loads((self.dir / "22.json").read_text())["steps"][1]
        self.assertEqual(entry["by"], "46c.TINY-22-a8r")
        self.assertTrue(entry["why"].startswith("row 24, the literal band || closure merge: superseded by 46c.TINY-22-a8r ("), entry["why"])

    def test_bad_claims_are_refused(self):
        bad = [
            command("22.x", ["true"], supersedes="22.a8"),                    # not a list
            command("22.x", ["true"], supersedes=["22.nope"]),                # no such entry
            command("22.x", ["true"], supersedes=["gate:43:43-NOPE"]),        # no such gate
            command("22.x", ["true"], supersedes=["46c.BAT-x"]),              # a generated entry
            command("22.x", ["true"], supersedes=["row 24"]),                 # no form
            command("22.x", ["true"], supersedes=["selector:18:k2"]),         # a selector claim needs an f16-run of that row
            {"id": "35a.k", "anchor": "the twelve-char anchor", "class": "step", "row": 18, "type": "f16-run", "only": ["k3"], "out": "own",
             "expect": "green", "why": "w", "supersedes": ["selector:18:k2"]},  # ... whose only names the key
            {"id": "35a.k", "anchor": "the twelve-char anchor", "class": "step", "row": 18, "type": "f16-run", "only": ["k2"], "out": "own",
             "expect": "green", "why": "w", "supersedes": ["selector:22:k2"]},  # ... of that row (and rows.json holds no 22 object)
        ]
        for entry in bad:
            with self.assertRaises(cm.MergeError, msg=json.dumps(entry)):
                cm.supersede(self.dir, cm.supersession_claims([("TINY", [entry], "t")]))
        self.assertEqual((self.dir / "22.json").read_text(), INDENTED_22)   # nothing written

    def test_a_patch_run_embedding_an_f16_run_takes_an_excluded_key_and_keeps_the_old_reason(self):
        # bat3: STEPS2's 20a gate is a patch-run whose embedded f16-run judges reactive-pane-denoised, a key rows.json already excludes
        gate = {"id": "STEPS2.g", "anchor": "the twelve-char anchor", "class": "step", "row": 18, "type": "patch-run", "base": "root",
                "patch": "p.patch", "patch_sha256": "0" * 64, "expect": "green", "why": "w", "supersedes": ["selector:18:k1"],
                "run": {"type": "f16-run", "only": ["k1"], "out": "own", "expect": "green"}}
        self.assertEqual([p.name for p in self.apply([("STEPS2", [gate], "t")])], ["rows.json"])
        reason = json.loads((self.dir / "rows.json").read_text())["exclusions"]["18"]["k1"]
        self.assertEqual(reason, "one judging entry per key: 46c.STEPS2-g judges it in its own invocation (closure fragment STEPS2, merged by "
                                 "tools/f16_closure_merge.py) || r1")
        self.assertEqual(self.apply([("STEPS2", [gate], "t")]), {})                                   # re-run: nothing to change
        command_run = dict(gate, run={"type": "command", "argv": ["true"], "expect_exit": 0})
        with self.assertRaises(cm.MergeError):                                                       # the embedded run must be an f16-run
            cm.supersede(self.dir, cm.supersession_claims([("STEPS2", [command_run], "t")]))

    def test_an_indented_gates_entry_keeps_the_file_layout(self):
        # bat3: 20a1.json's gates map is indented (43.json's is one line per gate): the rewritten member stays under its key's indentation
        (self.dir / "20a1.json").write_text('{\n  "brief": "20a1",\n  "gates": {\n    "G-A": {\n      "class": "gate",\n      "why": "a",\n'
                                            '      "row": 18\n    },\n    "G-B": {\n      "class": "gate",\n      "why": "b",\n      "row": 18\n'
                                            '    }\n  },\n  "steps": []\n}\n')
        self.apply([("TINY", [command("20a1.x", ["true"], supersedes=["gate:20a1:G-A"])], "t")])
        text = (self.dir / "20a1.json").read_text()
        self.assertIn('    "G-A": {\n      "class": "superseded",\n      "by": "46c.TINY-20a1-x",\n', text)
        self.assertIn('(closure fragment TINY, merged by tools/f16_closure_merge.py)"\n    },\n    "G-B": {\n', text)

    def test_the_merged_entry_carries_no_supersedes_field(self):
        steps = cm.render(self.fragments, BASE)[1]
        self.assertFalse([s["id"] for s in steps if cm.SUPERSEDES in s])
        self.assertIn(cm.SUPERSEDES, self.fragments[2][1][0])   # the input is not mutated

    def test_check_mode_reports_a_pending_supersession(self):
        root = self.dir / "repo"
        steps_dir = root / ".scratch/f16/closure-a7/steps"
        steps_dir.mkdir(parents=True)
        (root / ".scratch/f16/briefs").mkdir(parents=True)
        manifest = root / "tools/f16_battery"
        manifest.mkdir(parents=True)
        for name in ("22.json", "43.json", "rows.json"):
            (manifest / name).write_text((self.dir / name).read_text())
        entries = [command("22.a8r", ["true"], anchor="anchor text of TINY", supersedes=["22.a8"])]
        (steps_dir / "TINY.json").write_text(json.dumps(entries))
        (steps_dir / "TINY.md").write_text("anchor text of TINY\n")
        md, steps, _ = cm.render(cm.read_fragments(steps_dir), BASE)
        path = root / ".scratch/f16/briefs/46c.md"
        path.write_text(md)
        (manifest / "46c.json").write_text(json.dumps(cm.manifest_document(path, steps), indent=2) + "\n")
        args = ["--repo", str(root), "--base", BASE, "--check"]
        code, text = quiet(cm.main, args)
        self.assertEqual(code, 1, text)
        self.assertIn("22.json (supersession pending)", text)
        self.assertEqual((manifest / "22.json").read_text(), INDENTED_22)
        for target, text in cm.supersede(manifest, cm.supersession_claims(cm.read_fragments(steps_dir))).items():
            target.write_text(text)
        code, text = quiet(cm.main, args)
        self.assertEqual(code, 0, text)
        self.assertIn("1 item(s) claimed", text)


class RealTree(unittest.TestCase):
    def test_the_committed_closure_brief_and_manifest_match_the_fragments(self):
        repo = HERE.parent
        if not (repo / ".scratch/f16/closure-a7/steps").is_dir():
            self.skipTest("no closure fragments in this tree")
        code, text = quiet(cm.main, ["--repo", str(repo), "--check"])
        self.assertEqual(code, 0, text)


class Accepted(unittest.TestCase):
    """Attempt 7 (2026-12-15, row 8.2): accepted-changes.json next to the steps folder becomes the brief's accepted_changes."""

    def test_absent_file_gives_no_field_and_present_file_is_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            steps = pathlib.Path(tmp) / "steps"
            steps.mkdir()
            md = pathlib.Path(tmp) / "46c.md"
            md.write_text("# 46c\n", encoding="utf-8")
            self.assertIsNone(cm.read_accepted(steps))
            self.assertNotIn("accepted_changes", cm.manifest_document(md, [], cm.read_accepted(steps)))
            accepted = {"row": 8, "scenarios": ["a@csm"], "ticket": "t", "why": "w"}
            (pathlib.Path(tmp) / "accepted-changes.json").write_text(json.dumps(accepted), encoding="utf-8")
            self.assertEqual(cm.manifest_document(md, [], cm.read_accepted(steps))["accepted_changes"], accepted)

    def test_unreadable_file_is_a_merge_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            steps = pathlib.Path(tmp) / "steps"
            steps.mkdir()
            (pathlib.Path(tmp) / "accepted-changes.json").write_text("{", encoding="utf-8")
            with self.assertRaises(cm.MergeError):
                cm.read_accepted(steps)


if __name__ == "__main__":
    unittest.main()
