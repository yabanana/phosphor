#!/usr/bin/env python3
"""Tests for the final-battery manifest files of briefs 27b1, 27c, 28, 28a1, 29, 29a1 and 29b, the pending items P10 / P11 and the marker
at-27b1 (F16 ticket 46, brief 46a6).

CPU only: `check_manifest` in its per-brief mode, the files read as JSON, the briefs folder read for the procedure texts and the weight-2
gates, and a few pure functions called in process (`f16_check.load_registry` / `select` / `expand` / `key_dir` / `has_capture`,
`f16_battery.variant_only` / `rt_capture` / `fired_pending`, `f16_brief.parse_text`).  No runner is started, no subprocess, no GPU; every
control works on a temporary copy or a deep copy.  Every expected value is typed from brief 46a6 (C3-C5, R1-R17); the procedure rule of
M2 is typed here from 46a2 B2 and is not imported.
"""
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import f16_battery as fb  # noqa: E402
import f16_brief  # noqa: E402
import f16_check  # noqa: E402

MANIFEST = REPO / "tools" / "f16_battery"
BRIEFS = REPO / ".scratch" / "f16" / "briefs"
SCHEMA = "phos.f16-battery-brief.v1"

RANGE_D = ["27b1", "27c", "28", "28a1", "29", "29a1", "29b"]
HASHES = {  # brief 46a6 "Code at the base"
    "27b1": "7633ba4a2e2a0dbcc54e82b5602869e1defb17d902fcac6e2112adfb4d9971bd",
    "27c": "91c7ab0ca620baf44f1408390798abd2fd3c32ce1c1ae8753d0ccf4a400eb4e4",
    "28": "2fe9778cefa7bb3eaa2e230096be0762f75caba6b09e5ceb2525fbc679acf35b",
    "28a1": "5d64dd070c400b9425941b4cfd828c76249c61092877d4e59a3d35442014214a",
    "29": "344c092618d20137c0729841f81d18d749b9a98122028db8ef0e31e94099d27f",
    "29a1": "ec0d2e553eb960d30dbb3a3ac2d6f81502e2621c1a344824468e98003a03c643",
    "29b": "3cf0f79df07529e5bf47e9caac61eaf294316dc0101fa9c8dbf8f892f6000fc7"}
COUNTS = {"27b1": 13, "27c": 17, "28": 32, "28a1": 11, "29": 30, "29a1": 12, "29b": 3}
GATES = {  # the seven weight-2 gates: id -> (class, row)
    "27B1-RAS": ("row", 18),
    "28-VISUAL-IDENTITY": ("row", 4), "28-EXACT-IDENTITY": ("row", 7),
    "28A1-RAS": ("row", 18),
    "29-VISUAL-IDENTITY": ("row", 4), "29-EXACT-IDENTITY": ("row", 7),
    "29A1-RAS6": ("row", 18)}
MARKER_RUNS = {  # run id -> (marker, only, pair id)
    "27c.g1": ("at-27b1", ["ras-foreground@emitter", "ras-foreground@model", "ras-offscreen@model"], "27c.g2"),
    "27c.h1": ("pre-27c", ["ras-thin-smooth@model", "ras-thin-rough@model", "ras-blended-pane@model", "ras-absorption",
                           "ras-volume-slab@model", "particles-soft"], "27c.h2"),
    "28.i3": ("pre-28", ["ras-thin-smooth@model", "ras-thin-rough@model", "ras-blended-pane@model", "ras-volume-slab@model", "ras-absorption",
                         "ras-foreground@model", "ras-offscreen@model", "lit-grid", "vc-lit-blend-alpha1", "lit-shadow-alpha1@rt",
                         "lit-shadow@csm", "particles-soft"], "28.i4"),
    "29.g3": ("pre-29", ["lit-grid", "vc-lit-blend-alpha1", "lit-shadow-alpha1@rt", "lit-shadow@csm", "particles-soft"], "29.g4")}
MARKERS = {  # name -> (commit, source)
    "pre-27c": ("c8844988e2847cbe43ea6122b42c3fbf57fa84dd", "branch f16-battery/pre-27c"),
    "pre-28": ("35c35b882be657df6f824c9bc071db274802b75f", "branch f16-battery/pre-28"),
    "pre-29": ("4384eacc4450a852ed702b411674c44a28cbdf76", "branch f16-battery/pre-29"),
    "at-27b1": ("aec1051f04879ff3ba8f92313d44ebefc6c81c9d", "commit aec1051f04879ff3ba8f92313d44ebefc6c81c9d")}
LAST_46A3_MARKER = "at-22"
AT27B1_OWNER = "27b"
INDEXED = ["--debug-transparency-indexed"]
VALIDATE_RUNS = {  # id -> (only, extra, variant)
    "27b1.c3": (["ras-foreground@model", "ras-offscreen@fallback"], INDEXED, None),
    "27b1.c4": (["ras-foreground@model", "ras-offscreen@fallback"], None, "overflow"),
    "27c.e2": (["ras-foreground@emitter"], INDEXED, None),
    "27c.e3": (["ras-foreground@emitter"], None, "overflow"),
    "28.e2": (["ras-liquid-flat-bed", "ras-liquid-flat-bed/hint=0"], INDEXED, None),
    "28.e3": (["ras-liquid-flat-bed", "ras-liquid-flat-bed/hint=0"], None, "overflow"),
    "29.d2": (["ras-dispersion"], INDEXED, None),
    "29.d3": (["ras-dispersion"], None, "overflow")}
OWN_OVERFLOW = {  # id -> only
    "27b1.c5": ["ras-foreground@model", "ras-offscreen@fallback", "ras-foreground@depth"],
    "28a1.c2": ["ras-liquid-flat-bed", "ras-liquid-flat-bed/hint=0"]}
MANUAL = ["27b1.b", "28.f1", "28.h", "28.k2", "28a1.b", "29.e1", "29.g5", "29.h1", "29.h2", "29a1.b"]
REPORT_CHECKS = {  # id -> (keys, fields)
    "28.g2": (["ras-liquid-flat-bed"], {"transparency.opaque_depth_deferred_frames_total": 0}),
    "28.j3": (["ras-liquid-flat-bed@transparency-off"], {"transparency.effective": False, "transparency.reason": "off"})}
C8_ARGV = ["jq", "-e", ".fade_band_pixels == 0", "{CHECK}/ras-volume-slab@model/reference/report.json"]
PENDING_NEW = {"P10": {"merged": "27b1"}, "P11": {"merged": "19c"}}
P11_INVOCATION = "18.4"
RESOLVES = {"27b1": ["P10"]}
STALE_OLD, STALE_NEW = "No device gate: nothing changes", "No device gate: nothing changed"
PLACEHOLDER_WORDS = re.compile(r"\{(?:BIN|B|ROOT|DEBUG|STEP|CHECK|STEP of [^{}]+)\}")
RT_ON = re.compile(r"--rt(?:=| )on(?![A-Za-z0-9_-])")


# --- helpers ---------------------------------------------------------------------------------------------------------------------------
def own_procedure_text(path):
    """46a2 B2 procedure rule, typed here: from the first `## Orchestrator procedure` line (else the first line that starts with
    `Orchestrator procedure (not yours)`) up to the next `## ` line or the f16-brief fence, lines right-stripped, joined with a newline."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("## Orchestrator procedure")), None)
    if start is None:
        start = next((i for i, line in enumerate(lines) if line.startswith("Orchestrator procedure (not yours)")), None)
    if start is None:
        return ""
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("## ") or lines[index].startswith("```json f16-brief"):
            end = index
            break
    return "\n".join(line.rstrip() for line in lines[start:end])


def own_procedure_hash(path):
    return hashlib.sha256(own_procedure_text(path).encode("utf-8")).hexdigest()


def load_file(brief):
    return json.loads((MANIFEST / f"{brief}.json").read_text(encoding="utf-8"))


def load_entries():
    entries = []
    for brief in RANGE_D:
        entries += load_file(brief)["steps"]
    return entries


def commands(entries):
    return [e for e in entries if e.get("type") == "command"]


def shell_words(argv):
    """The words of a zsh -c / bash -c command after an optional leading {LOCK}; None for any other command."""
    words = argv[1:] if argv and argv[0] == "{LOCK}" else argv
    if len(words) >= 2 and os.path.basename(words[0]) in ("zsh", "bash") and words[1] == "-c":
        return words
    return None


def selection(registry, only):
    """The keys of an `only` list with their needs (f16_check.select expands; expand is idempotent), on a scratch registry: select registers derived rig keys."""
    scratch = copy.deepcopy(registry)
    names = f16_check.expand(scratch, f16_check.select(scratch, list(only)))
    return scratch, names


def foreign_marker_runs(entries, registry, marker, accepts_owner):
    """The ids (sorted) of the runs on `marker` whose selection holds a key whose owner `accepts_owner` refuses."""
    found = []
    for entry in entries:
        if entry.get("class") != "marker" or entry.get("marker") != marker:
            continue
        scratch, names = selection(registry, entry["only"])
        if any(not accepts_owner(scratch.keys[name]["owner"]) for name in names):
            found.append(entry["id"])
    return sorted(found)


def pre27c_foreign(entries, registry):
    """The `pre-27c` marker runs whose selection holds a key of owner `27b` (27b1's rigs do not exist at c8844988)."""
    return foreign_marker_runs(entries, registry, "pre-27c", lambda owner: owner != AT27B1_OWNER)


def at27b1_foreign(entries, registry):
    """The `at-27b1` marker runs whose selection holds a key whose owner is not 27b (the marker holds 27b1's rigs only)."""
    return foreign_marker_runs(entries, registry, "at-27b1", lambda owner: owner == AT27B1_OWNER)


def rt_validated(entries, registry):
    """The ids (sorted) of the validate f16-runs whose selection holds a key with a capture whose --rt is on (M7: RT keys run API-layer only)."""
    found = []
    for entry in entries:
        if entry.get("type") != "f16-run" or not entry.get("validate"):
            continue
        scratch, names = selection(registry, entry["only"])
        if any(f16_check.has_capture(scratch.keys[name]) and fb.rt_capture(scratch.keys[name]) for name in names):
            found.append(entry["id"])
    return sorted(found)


def plain_variant_only(entries, registry):
    """The ids (sorted) of the f16-run entries without `variant: overflow` whose selection, needs included, holds a variant-only key."""
    found = []
    for entry in entries:
        if entry.get("type") != "f16-run" or entry.get("variant") == "overflow":
            continue
        scratch, names = selection(registry, entry["only"])
        if any(fb.variant_only(scratch.keys[name], name) for name in names):
            found.append(entry["id"])
    return sorted(found)


def copy_trees(tmp):
    battery, briefs = Path(tmp) / "battery", Path(tmp) / "briefs"
    shutil.copytree(MANIFEST, battery)
    shutil.copytree(BRIEFS, briefs)
    return battery, briefs


def rewrite_json(path, change):
    doc = json.loads(path.read_text(encoding="utf-8"))
    change(doc)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class ManifestDTests(unittest.TestCase):
    def test_m1_per_brief_check_of_the_range_is_clean(self):
        problems, lines = fb.check_manifest(REPO, only=RANGE_D)
        self.assertEqual(problems, [])
        pattern = r"^manifest \(briefs " + re.escape(",".join(RANGE_D)) + r"\): 118 steps, 7 weight-2 gates classified; 0 problems$"
        self.assertRegex(lines[-1], pattern)
        for brief, count in COUNTS.items():
            self.assertEqual(len(load_file(brief)["steps"]), count, brief)

    def test_m2_files_exist_and_carry_the_procedure_hash_and_anchors(self):
        for brief in RANGE_D:
            path = MANIFEST / f"{brief}.json"
            self.assertTrue(path.is_file(), f"{brief}.json is missing")
            data = load_file(brief)
            self.assertEqual(data["schema"], SCHEMA, brief)
            self.assertEqual(data["brief"], brief)
            digest = own_procedure_hash(BRIEFS / f"{brief}.md")
            self.assertEqual(data["procedure_sha256"], digest, brief)
            self.assertEqual(data["procedure_sha256"], HASHES[brief], brief)
            text = own_procedure_text(BRIEFS / f"{brief}.md")
            ids = [e["id"] for e in data["steps"]]
            self.assertEqual(len(ids), len(set(ids)), brief)
            for entry in data["steps"]:
                self.assertTrue(entry["id"].startswith(f"{brief}."), entry["id"])
                self.assertGreaterEqual(len(entry["anchor"]), 12, entry["id"])
                self.assertNotIn("\n", entry["anchor"], entry["id"])
                self.assertIn(entry["anchor"], text, entry["id"])

    def test_m3_gates_are_the_weight_two_gates_of_each_brief(self):
        union = {}
        for brief in RANGE_D:
            parsed = f16_brief.parse_text((BRIEFS / f"{brief}.md").read_text(encoding="utf-8"))
            weight2 = sorted(g["id"] for g in parsed["gates"] if g.get("weight", 2) == 2)
            gates = load_file(brief)["gates"]
            self.assertEqual(sorted(gates), weight2, brief)
            union.update(gates)
        self.assertEqual(sorted(union), sorted(GATES))
        for gate, (cls, row) in GATES.items():
            self.assertEqual(union[gate]["class"], cls, gate)
            self.assertEqual(union[gate].get("row"), row, gate)

    def test_m4_controls_missing_file_stale_hash_marker_pending_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            battery, briefs = copy_trees(tmp)
            (battery / "28.json").unlink()
            problems, lines = fb.check_manifest(REPO, manifest_dir=battery, briefs_dir=briefs, only=["27c", "28"])
            self.assertIn("28.json: no manifest file for merged brief 28", problems)
            self.assertIn(f"28: procedure sha256 {HASHES['28']}", lines)
        with tempfile.TemporaryDirectory() as tmp:
            battery, briefs = copy_trees(tmp)
            text = (briefs / "29b.md").read_text(encoding="utf-8")
            self.assertEqual(text.count(STALE_OLD), 1)
            (briefs / "29b.md").write_text(text.replace(STALE_OLD, STALE_NEW, 1), encoding="utf-8")
            problems, _lines = fb.check_manifest(REPO, manifest_dir=battery, briefs_dir=briefs, only=["29b"])
            self.assertTrue(any(p.startswith(f"29b.json: procedure_sha256 {HASHES['29b']} is stale") for p in problems), problems)
        with tempfile.TemporaryDirectory() as tmp:
            battery, briefs = copy_trees(tmp)

            def rename_marker(doc):
                entry = next(e for e in doc["steps"] if e["id"] == "28.i3")
                self.assertEqual(entry["marker"], "pre-28")
                entry["marker"] = "pre-28x"

            rewrite_json(battery / "28.json", rename_marker)
            problems, _lines = fb.check_manifest(REPO, manifest_dir=battery, briefs_dir=briefs, only=["28"])
            self.assertTrue(any("pre-28x" in p for p in problems), problems)
        with tempfile.TemporaryDirectory() as tmp:
            battery, briefs = copy_trees(tmp)
            rewrite_json(battery / "27b1.json", lambda doc: doc.update(resolves=["P-none"]))
            problems, _lines = fb.check_manifest(REPO, manifest_dir=battery, briefs_dir=briefs, only=["27b1"])
            self.assertTrue(any("P-none" in p for p in problems), problems)
        with tempfile.TemporaryDirectory() as tmp:
            battery, briefs = copy_trees(tmp)

            def wrong_source(doc):
                self.assertEqual(doc["markers"]["at-27b1"]["source"], MARKERS["at-27b1"][1])
                doc["markers"]["at-27b1"]["source"] = "branch f16-battery/pre-27c"

            rewrite_json(battery / "markers.json", wrong_source)
            problems, _lines = fb.check_manifest(REPO, manifest_dir=battery, briefs_dir=briefs, only=["27c"])
            self.assertTrue(any("at-27b1" in p for p in problems), problems)

    def test_m5_markers_marker_runs_and_their_pair_steps(self):
        doc = json.loads((MANIFEST / "markers.json").read_text(encoding="utf-8"))
        names = list(doc["markers"])
        for name, (commit, source) in MARKERS.items():
            self.assertEqual(doc["markers"][name]["commit"], commit, name)
            self.assertEqual(doc["markers"][name]["source"], source, name)
        self.assertGreater(names.index("at-27b1"), names.index(LAST_46A3_MARKER))
        self.assertTrue(doc["markers"]["at-27b1"]["why"].strip())
        entries = load_entries()
        by_id = {e["id"]: e for e in entries}
        self.assertEqual(sorted(e["id"] for e in entries if e["class"] == "marker"), sorted(MARKER_RUNS))
        for run_id, (marker, only, pair_id) in MARKER_RUNS.items():
            run, pair = by_id[run_id], by_id[pair_id]
            self.assertEqual((run["class"], run["type"], run["marker"], run["required"], run["cwd"], run["out"], run["expect"], run["row"]),
                             ("marker", "f16-run", marker, True, "root", "own", "green", 18), run_id)
            self.assertEqual(run["only"], only, run_id)
            self.assertNotIn("variant", run, run_id)
            self.assertEqual((pair["class"], pair["row"], pair["type"], pair["lock"]), ("step", 18, "command", "none"), pair_id)
            self.assertEqual(pair["argv"][:2], ["zsh", "-c"], pair_id)
            self.assertEqual(len(pair["argv"]), 3, pair_id)
            for needle in ("cd {STEP of 18." + run_id + "}", "f=(**/*.pfm(.N)); (( $#f > 0 ))", "cmp $p {CHECK}/$p"):
                self.assertIn(needle, pair["argv"][2], pair_id)
            self.assertEqual(pair["expect_regex"], "^pairs identical: [1-9][0-9]*$", pair_id)
            same_file = [e["id"] for e in load_file(run_id.split(".")[0])["steps"]]
            self.assertEqual(same_file.index(pair_id), same_file.index(run_id) + 1, pair_id)
        registry = f16_check.load_registry()
        self.assertEqual(pre27c_foreign(entries, registry), [])
        mutated = copy.deepcopy(entries)
        next(e for e in mutated if e["id"] == "27c.h1")["only"].append("ras-foreground@model")
        self.assertEqual(pre27c_foreign(mutated, registry), ["27c.h1"])
        self.assertEqual(at27b1_foreign(entries, registry), [])
        mutated = copy.deepcopy(entries)
        next(e for e in mutated if e["id"] == "27c.g1")["only"].append("ras-liquid-flat-bed")
        self.assertEqual(at27b1_foreign(mutated, registry), ["27c.g1"])

    def test_m6_pending_items_fired_ids_and_resolves(self):
        doc = json.loads((MANIFEST / "pending.json").read_text(encoding="utf-8"))
        ids = [item["id"] for item in doc["pending"]]
        triggers = {item["id"]: item["trigger"] for item in doc["pending"]}
        whats = {item["id"]: item["what"] for item in doc["pending"]}
        self.assertIn("P9", ids)
        for pending_id, trigger in PENDING_NEW.items():
            self.assertEqual(ids.count(pending_id), 1, pending_id)
            self.assertEqual(triggers[pending_id], trigger, pending_id)
            self.assertGreater(ids.index(pending_id), ids.index("P9"), pending_id)
        self.assertIn(P11_INVOCATION, whats["P11"])
        fired = fb.fired_pending(REPO, doc)
        self.assertIn("P10", fired)
        both = (BRIEFS / "19c.md").is_file() and (BRIEFS / "19c-report.md").is_file()
        self.assertEqual("P11" in fired, both)
        for brief in RANGE_D:
            self.assertEqual(load_file(brief).get("resolves"), RESOLVES.get(brief), brief)
        with tempfile.TemporaryDirectory() as tmp:
            _battery, briefs = copy_trees(tmp)
            for name in ("19c.md", "19c-report.md"):
                if (briefs / name).exists():
                    (briefs / name).unlink()
            self.assertNotIn("P11", fb.fired_pending(REPO, doc, briefs))
            (briefs / "19c.md").write_text("stub\n", encoding="utf-8")
            (briefs / "19c-report.md").write_text("stub\n", encoding="utf-8")
            self.assertIn("P11", fb.fired_pending(REPO, doc, briefs))
            (briefs / "27b1-report.md").unlink()
            self.assertNotIn("P10", fb.fired_pending(REPO, doc, briefs))

    def test_m7_validate_runs_overflow_runs_manual_entries_and_checks(self):
        entries = load_entries()
        by_id = {e["id"]: e for e in entries}
        for run_id, (only, extra, variant) in VALIDATE_RUNS.items():
            run = by_id[run_id]
            self.assertEqual((run["class"], run["row"], run["type"], run["out"], run["expect"], run["validate"]),
                             ("step", 22, "f16-run", "own", "green", True), run_id)
            self.assertEqual(run["only"], only, run_id)
            self.assertEqual(run.get("extra"), extra, run_id)
            self.assertEqual(run.get("variant"), variant, run_id)
        registry = f16_check.load_registry()
        self.assertEqual(rt_validated(entries, registry), [])
        mutated = copy.deepcopy(entries)
        next(e for e in mutated if e["id"] == "29.d2")["only"].append("ras-dispersion@rt")
        self.assertEqual(rt_validated(mutated, registry), ["29.d2"])
        for run_id, only in OWN_OVERFLOW.items():
            run = by_id[run_id]
            self.assertEqual((run["class"], run["row"], run["type"], run["out"], run["expect"], run["variant"]),
                             ("step", 18, "f16-run", "own", "green", "overflow"), run_id)
            self.assertEqual(run["only"], only, run_id)
        # Closure attempt 7: every former manual entry is superseded by a closure-fragment step of 46c (tools/f16_closure_merge.py
        # writes `by`); a manual entry left behind, or a `by` naming no 46c step, fails.
        manual = [e for e in entries if e["class"] == "manual"]
        self.assertEqual([e["id"] for e in manual], [])
        closure_ids = {e["id"] for e in load_file("46c")["steps"]}
        for entry_id in MANUAL:
            entry = by_id[entry_id]
            self.assertEqual(entry["class"], "superseded", entry_id)
            self.assertIn(entry.get("by"), closure_ids, entry_id)
            self.assertNotIn("row", entry, entry_id)
        for entry_id, (keys, fields) in REPORT_CHECKS.items():
            check = by_id[entry_id]
            self.assertEqual((check["class"], check["row"], check["type"], check["out"]), ("step", 18, "report-check", "row18"), entry_id)
            self.assertEqual(check["keys"], keys, entry_id)
            self.assertEqual(json.dumps(check["fields"], sort_keys=True), json.dumps(fields, sort_keys=True), entry_id)
        fade = by_id["27b1.c8"]
        self.assertEqual((fade["class"], fade["row"], fade["type"]), ("step", 18, "command"))
        self.assertEqual(fade["argv"], C8_ARGV)
        self.assertEqual(fade["argv"][3], str(f16_check.key_dir("{CHECK}", "ras-volume-slab@model") / "reference" / "report.json"))
        self.assertNotIn("lock", fade)
        self.assertEqual(plain_variant_only(entries, registry), [])
        mutated = copy.deepcopy(entries)
        target = next(e for e in mutated if e["id"] == "27b1.c5")
        del target["variant"]
        target["only"].append("ras-dispersion@overflow")
        self.assertEqual(plain_variant_only(mutated, registry), ["27b1.c5"])

    def test_m8_command_forms(self):
        entries = load_entries()
        for entry in commands(entries):
            words = shell_words(entry["argv"])
            self.assertEqual("lock" in entry, words is not None, entry["id"])
            if entry.get("env", {}).get("MTL_SHADER_VALIDATION") == "1":   # decision D1: both flags, RT allowed
                for flag in ("--no-pipeline-archive", "--pipeline-sync"):
                    self.assertRegex(" ".join(entry["argv"]), rf"(^|\s){flag}(\s|$)", entry["id"])
            if words is None:
                continue
            self.assertEqual(len(words), 3, entry["id"])
            self.assertNotRegex(PLACEHOLDER_WORDS.sub("", words[2]), r"[{}]", entry["id"])
        for entry in entries:
            if entry["class"] != "marker":
                self.assertNotIn("debug", entry, entry["id"])
            self.assertNotIn("\n", entry["why"], entry["id"])


if __name__ == "__main__":
    unittest.main()
