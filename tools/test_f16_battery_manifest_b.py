#!/usr/bin/env python3
"""Tests for the final-battery manifest files of briefs 14a-26c without 17b, 19 and 26b (F16 ticket 46, brief 46a4): the 33 files
`tools/f16_battery/<brief>.json` against the merged briefs, the registry and the reader of tools/f16_battery.py.  No GPU and no subprocess:
the reader and the pure capture builders (`f16_check.capture_command`, `f15_check.capture_command`) run in process, every control works on a
temporary copy.  Every expected value is typed from brief 46a4 (items C2, C3, C3a, C4), never produced by the code under test, and nothing
here asserts anything about another range's files or about the support files (markers.json, owner.json, pending.json, rows.json).
"""
import copy
import hashlib
import json
import pathlib
import re
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import f15_check  # noqa: E402
import f16_battery as fb  # noqa: E402
import f16_brief  # noqa: E402
import f16_check  # noqa: E402

MANIFEST = REPO / "tools" / "f16_battery"
BRIEFS = REPO / ".scratch" / "f16" / "briefs"
RANGE_B = ("14a", "14a1", "14b", "14b1", "15a", "15a1", "15a2", "15b", "15b1", "16", "16b", "17", "18a", "18a1", "18b", "18b1", "20a", "20a1",
           "20b", "20b1", "22", "22b", "22c", "23", "23b", "24", "24b1", "25", "25b", "25c", "26", "26a1", "26c")
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
M1_LINE = r"^manifest \(briefs 14a,14a1,.*,26a1,26c\): \d+ steps, 15 weight-2 gates classified; 0 problems$"
QUALITY_PYTHON = "/Users/danielsan/Documents/phosphor/build/quality-venv/bin/python"
PLACEHOLDERS = frozenset("O PHASE ROOT B BIN DEBUG STEP MB MBIN MROOT MDEBUG SHA CHECK M U LOCK".split())
# C3: the 15 weight-2 gates of the range: id -> (brief, class, row); 25B-RED is a marker gate, 20B1-CLIP is superseded, 20A1-DENOISED is
# superseded by the closure judge 46c.STEPS2-20a-gate (bat3: the denoised path is judged only on the denoised-factory variant).
GATES = {
    "20A-EXACT-IDENTITY": ("20a", "row", 7), "20A-VISUAL-IDENTITY": ("20a", "row", 4),
    "20A1-PANE": ("20a1", "gate", 18), "20A1-DENOISED": ("20a1", "superseded", None), "20A1-PARTICLES": ("20a1", "gate", 18),
    "20B-LAG-FLAGS": ("20b", "gate", 22), "20B-EXACT-IDENTITY": ("20b", "row", 7), "20B-VISUAL-IDENTITY": ("20b", "row", 4),
    "20B1-CLIP": ("20b1", "superseded", None), "20B1-F7F8": ("20b1", "gate", 20),
    "25B-RED": ("25b", "superseded", None),   # closure 7c: MARK's a7m.25bred (F3 twin pre-26-f3) judges it
    "26-VISUAL-IDENTITY": ("26", "row", 4), "26-EXACT-IDENTITY": ("26", "row", 7),
    "26A1-RAS-GREEN": ("26a1", "gate", 18), "26A1-OVERFLOW-M1": ("26a1", "gate", 18)}
# C3 / C4 M5: the briefs that must hold a REQUIRED marker step on a marker, and the optional ones.
REQUIRED_MARKERS = (("14a", "pre-14a"), ("24b1", "pre-14a"), ("15a2", "pre-15a2"), ("15b", "pre-15b"))   # pre-17: 46c.STEPS-17-pre17-fog
# Closure 7c: every plain-marker step of these briefs is superseded by its MARK F3 twin (decision D4): brief -> {entry id: 46c id}
D4_SUPERSEDED = {"16": {"16.c1": "46c.MARK-a7m-16c1", "16.c2": "46c.MARK-a7m-16c2"}, "26": {"26.i2": "46c.MARK-a7m-26i2"},
                 "17": {f"17.d{k}": f"46c.MARK-a7m-17d{k}" for k in range(1, 5)},
                 "26c": {"26c.c3": "46c.MARK-a7m-26cc3"}}
OPTIONAL_MARKERS = (("18b", "pre-18b"), ("22c", "at-22"))
DROPPED_MARKERS = ("pre-14b", "pre-15a")
SUPERSEDED_BY_ROWS = ("14b", "15a", "15b", "17", "26", "26c")
CLIP_GROUPS = ("blend-seeds-0", "blend-seeds-1", "blend-seeds-2", "blend-seeds-3", "blend")
SIX_OUTPUTS = ["--capture-linear", "--capture-linear-frame", "--capture-linear-signal", "--export-reference", "--export-reference-frame", "--report"]
# C3a: the seven derived capture argv, as recipes typed from the brief (never parsed from it).
RECIPES = {
    "14a.c1": {"builder": "f15", "key": "base-grid-sun", "folder": "{STEP}", "variant": None, "extras": [], "remove": [], "append": []},
    "14a.c2": {"builder": "f15", "key": "base-grid-sun", "folder": "{STEP}", "variant": None, "extras": [], "remove": [],
               "append": ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]},
    "15a.c3": {"builder": "f16", "key": "vc-lit-blend-alpha1", "folder": "{STEP}/vc-lit-blend-alpha1", "variant": None,
               "extras": ["--rt", "on", "--shadows", "rt", "--no-pipeline-archive"], "remove": SIX_OUTPUTS, "append": []},
    "17.d6": {"builder": "f16", "key": "lit-grid-alpha1", "folder": "{STEP}/lit-grid-alpha1", "variant": None,
              "extras": ["--no-pipeline-archive"], "remove": SIX_OUTPUTS, "append": []},
    "26.b1": {"builder": "f16", "key": "ras-thin-rough@load-raster", "folder": "{STEP}/ras-thin-rough@load-raster", "variant": None,
              "extras": ["--no-pipeline-archive"], "remove": SIX_OUTPUTS, "append": []},
    "26.b2": {"builder": "f16", "key": "ras-thin-rough@load-raster", "folder": "{STEP}/ras-thin-rough@load-raster", "variant": None,
              "extras": ["--debug-transparency-indexed", "--no-pipeline-archive"], "remove": SIX_OUTPUTS, "append": []},
    "26.b3": {"builder": "f16", "key": "ras-thin-rough@load-raster", "folder": "{STEP}/ras-thin-rough@load-raster", "variant": "overflow",
              "extras": ["--no-pipeline-archive"], "remove": SIX_OUTPUTS, "append": []}}
COVERED = tuple(sorted(RECIPES))

_REGISTRY = []


def registry():
    """The real registry, loaded once (in process, no subprocess)."""
    if not _REGISTRY:
        _REGISTRY.append(f16_check.load_registry())
    return _REGISTRY[0]


def own_procedure_text(md_text):
    """46a2 B2's procedure rule, typed here (not imported): from the first `^## Orchestrator procedure` line, else the first line that
    starts `Orchestrator procedure (not yours)`, up to the next `^## ` or ```json f16-brief line; lines right-stripped, joined with a newline."""
    lines = md_text.splitlines()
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


def own_sha(brief, folder=BRIEFS):
    text = (pathlib.Path(folder) / f"{brief}.md").read_text(encoding="utf-8")
    return hashlib.sha256(own_procedure_text(text).encode("utf-8")).hexdigest()


def load_docs(folder=MANIFEST):
    """{brief: parsed JSON} of the range's files that exist in `folder`."""
    docs = {}
    for brief in RANGE_B:
        path = pathlib.Path(folder) / f"{brief}.json"
        if path.is_file():
            docs[brief] = json.loads(path.read_text(encoding="utf-8"))
    return docs


def all_entries(docs):
    return {entry["id"]: entry for doc in docs.values() for entry in doc["steps"]}


def commands(docs):
    return [entry for doc in docs.values() for entry in doc["steps"] if entry.get("type") == "command"]


def words_of(entry):
    """Every word of an entry's argv and env values."""
    return [*entry.get("argv", []), *entry.get("env", {}).values()]


def shell_string(argv):
    """True when the argv, after an optional leading {LOCK}, starts with `zsh -c` or `bash -c`."""
    words = list(argv)
    if words and words[0] == "{LOCK}":
        words = words[1:]
    return len(words) >= 2 and words[0].rsplit("/", 1)[-1] in ("zsh", "bash") and words[1] == "-c"


def rt_on(argv):
    """`--rt on` as adjacent words, `--rt=on`, or either form inside a word (a `zsh -c` string)."""
    for index, word in enumerate(argv):
        if re.search(r"--rt[= ]on(\s|$)", word):
            return True
        if word == "--rt" and index + 1 < len(argv) and argv[index + 1] == "on":
            return True
    return False


def remove_option(command, option):
    """The builder's own `omit` rule: the option goes together with the words after it up to the next `--` word."""
    command = list(command)
    if option in command:
        start = command.index(option)
        end = start + 1
        while end < len(command) and not command[end].startswith("--"):
            end += 1
        del command[start:end]
    return command


def rebuild(recipe):
    """C3a's recipe: {LOCK} + the builder's command (the options of `remove` deleted, the `append` tokens added)."""
    if recipe["builder"] == "f16":
        command = f16_check.capture_command("{BIN}", registry().keys[recipe["key"]], recipe["folder"], variant=recipe["variant"],
                                            extras=tuple(recipe["extras"]))
    else:
        command = f15_check.capture_command("{BIN}", recipe["key"], pathlib.Path(recipe["folder"]))
    for option in recipe["remove"]:
        command = remove_option(command, option)
    return ["{LOCK}", *command, *recipe["append"]]


def derived_mismatches(steps):
    """The sorted covered ids whose entry is missing, is not a `command`, or has an argv different from the rebuilt one."""
    bad = []
    for entry_id in COVERED:
        entry = steps.get(entry_id)
        if entry is None or entry.get("type") != "command" or entry.get("argv") != rebuild(RECIPES[entry_id]):
            bad.append(entry_id)
    return sorted(bad)


class RangeCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = load_docs()
        cls.steps = all_entries(cls.docs)

    # --- M1 ------------------------------------------------------------------------------------------------------------------------
    def test_m1_check_manifest_is_clean(self):
        problems, lines = fb.check_manifest(REPO, only=list(RANGE_B))
        self.assertEqual(problems, [])
        self.assertRegex(lines[-1], M1_LINE)

    # --- M2 ------------------------------------------------------------------------------------------------------------------------
    def test_m2_files_and_procedure_hashes(self):
        missing = [brief for brief in RANGE_B if brief not in self.docs]
        self.assertEqual(missing, [])
        for brief, doc in self.docs.items():
            self.assertEqual(doc["brief"], brief)
            self.assertEqual(doc["procedure_sha256"], own_sha(brief), brief)

    def test_m2_brief_25_has_no_procedure(self):
        self.assertEqual(self.docs["25"]["procedure_sha256"], EMPTY_SHA256)
        self.assertEqual(self.docs["25"]["steps"], [])
        self.assertEqual(self.docs["25"]["gates"], {})

    # --- M3 ------------------------------------------------------------------------------------------------------------------------
    def test_m3_gates_match_the_brief_blocks(self):
        union = set()
        for brief, doc in self.docs.items():
            parsed = f16_brief.parse_text((BRIEFS / f"{brief}.md").read_text(encoding="utf-8"))
            weight2 = sorted(gate["id"] for gate in parsed["gates"] if gate.get("weight", 2) == 2)
            self.assertEqual(weight2, sorted(doc["gates"]), brief)
            union.update(doc["gates"])
        self.assertEqual(sorted(union), sorted(GATES))

    def test_m3_gate_classes_and_rows(self):
        for gate_id, (brief, cls, row) in GATES.items():
            item = self.docs[brief]["gates"][gate_id]
            self.assertEqual(item["class"], cls, gate_id)
            if row is not None:
                self.assertEqual(item["row"], row, gate_id)
        red = self.docs["25b"]["gates"]["25B-RED"]
        self.assertEqual(red["by"], "46c.MARK-a7m-25bred")
        self.assertEqual(self.docs["20a1"]["gates"]["20A1-DENOISED"]["by"], "46c.STEPS2-20a-gate")

    def test_m3_blend_air_is_superseded_by_27b(self):
        self.assertNotIn("26C-BLEND-AIR", self.docs["26c"]["gates"])
        found = [entry for entry in self.docs["26c"]["steps"] if "26C-BLEND-AIR" in entry["anchor"]]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["class"], "superseded")
        self.assertIn("27B-BLEND-IR", found[0]["by"])

    # --- M4 ------------------------------------------------------------------------------------------------------------------------
    def test_m4_missing_file_and_stale_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, briefs = pathlib.Path(tmp) / "manifest", pathlib.Path(tmp) / "briefs"
            manifest.mkdir()
            briefs.mkdir()
            for brief in RANGE_B:
                shutil.copy(BRIEFS / f"{brief}.md", briefs)
                shutil.copy(BRIEFS / f"{brief}-report.md", briefs)
                if (MANIFEST / f"{brief}.json").is_file():
                    shutil.copy(MANIFEST / f"{brief}.json", manifest)
            (manifest / "20b1.json").unlink()
            problems, lines = fb.check_manifest(REPO, manifest_dir=manifest, briefs_dir=briefs, only=list(RANGE_B), registry=registry())
            self.assertIn("20b1.json: no manifest file for merged brief 20b1", problems)
            self.assertIn(f"20b1: procedure sha256 {own_sha('20b1')}", lines)
            shutil.copy(MANIFEST / "20b1.json", manifest)
            text = (briefs / "14a.md").read_text(encoding="utf-8")
            start = text.index("## Orchestrator procedure")
            needle = "(4) D2 band (`pipeline_cache.cpp` changed)"
            at = text.index(needle, start)
            (briefs / "14a.md").write_text(text[:at] + "(4) D2 bane" + text[at + len("(4) D2 band"):], encoding="utf-8")
            problems, _ = fb.check_manifest(REPO, manifest_dir=manifest, briefs_dir=briefs, only=list(RANGE_B), registry=registry())
            stale = [p for p in problems if p.startswith("14a.json: procedure_sha256 ")]
            self.assertEqual(len(stale), 1)
            self.assertIn("is stale", stale[0])

    # --- M5 ------------------------------------------------------------------------------------------------------------------------
    def marker_entries(self, brief, marker):
        return [e for e in self.docs[brief]["steps"] if e["class"] == "marker" and e["marker"] == marker]

    def test_m5_required_marker_uses(self):
        for brief, marker in REQUIRED_MARKERS:
            found = self.marker_entries(brief, marker)
            self.assertTrue(found, f"{brief} / {marker}")
            self.assertTrue(any(e["required"] is True for e in found), f"{brief} / {marker}")

    def test_m5_d4_marker_uses_are_superseded_by_mark(self):
        for brief, ids in D4_SUPERSEDED.items():
            by_id = {e["id"]: e for e in self.docs[brief]["steps"]}
            for entry_id, by in ids.items():
                self.assertEqual((by_id[entry_id]["class"], by_id[entry_id]["by"]), ("superseded", by), entry_id)

    def test_m5_optional_marker_uses(self):
        for brief, marker in OPTIONAL_MARKERS:
            found = self.marker_entries(brief, marker)
            self.assertTrue(found, f"{brief} / {marker}")
            for entry in found:
                self.assertIs(entry["required"], False, entry["id"])

    def test_m5_dropped_markers_and_cwd(self):
        self.assertTrue(self.steps)
        for entry in self.steps.values():
            names = [entry.get("marker")]
            for side in ("out", "left", "right"):
                value = entry.get(side)
                value = value.get("out") if isinstance(value, dict) else value
                if isinstance(value, str) and value.startswith("marker:"):
                    names.append(value.split(":")[1])
            names.extend(words_of(entry))
            for dropped in DROPPED_MARKERS:
                pattern = rf"(?<![\w-]){re.escape(dropped)}(?![\w-])"
                self.assertFalse(any(re.search(pattern, n) for n in names if isinstance(n, str)), f"{entry['id']} names {dropped}")
            if entry.get("marker") == "pre-14a":
                self.assertEqual(entry["cwd"], "root", entry["id"])

    def test_m5_debug_only_on_marker_entries(self):
        self.assertTrue(self.steps)
        for entry in self.steps.values():
            if entry["class"] != "marker":
                self.assertNotIn("debug", entry, entry["id"])
            if "{MDEBUG}" in json.dumps(entry):
                self.assertIs(entry.get("debug"), True, entry["id"])
        self.assertTrue(any(e.get("debug") is True for e in self.docs["15a2"]["steps"]))

    def test_m5_per_merge_identity_is_superseded(self):
        for brief in SUPERSEDED_BY_ROWS:
            found = [e for e in self.docs[brief]["steps"] if e["class"] == "superseded" and "rows 4 / 7 / 11" in e["by"]]
            self.assertTrue(found, brief)

    # --- M6 ------------------------------------------------------------------------------------------------------------------------
    def test_m6_reactive_check_and_f7_f8_locks(self):
        steps = [e for e in self.docs["20a"]["steps"] if e.get("type") == "command"]
        reactive = [e for e in steps if any("tools/f15_reactive_check.py" in word for word in e["argv"])]
        self.assertEqual(len(reactive), 1)
        self.assertNotIn("{LOCK}", reactive[0]["argv"])
        quality = [e for e in steps if any("tools/f7_f8_check.py" in word for word in e["argv"])]
        self.assertEqual(len(quality), 2)
        for entry in quality:
            self.assertEqual(entry["argv"][:2], ["{LOCK}", QUALITY_PYTHON], entry["id"])

    def test_m6_lock_field_follows_the_argv(self):
        self.assertTrue(commands(self.docs))
        for entry in commands(self.docs):
            self.assertEqual("lock" in entry, shell_string(entry["argv"]), entry["id"])

    def test_m6_shader_validation_carries_both_flags(self):
        # decision D1 (closure round 2026-12-06) replaced "no shader validation with --rt on": a shader-validated renderer run
        # carries --no-pipeline-archive and --pipeline-sync.
        self.assertTrue(commands(self.docs))
        for entry in commands(self.docs):
            if entry.get("env", {}).get("MTL_SHADER_VALIDATION") == "1":
                for flag in ("--no-pipeline-archive", "--pipeline-sync"):
                    self.assertIn(flag, words_of(entry), entry["id"])

    def test_m6_placeholders_are_known(self):
        self.assertTrue(commands(self.docs))
        for entry in commands(self.docs):
            for word in words_of(entry):
                for name in re.findall(r"\{([^{}]*)\}", word):
                    known = name in PLACEHOLDERS or name.startswith("STEP of ") or name.startswith("HEAVY:")
                    self.assertTrue(known, f"{entry['id']}: {{{name}}}")

    def test_m6_f16_runs_declare_expect_and_keep_rt_out_of_validation(self):
        runs = [e for e in self.steps.values() if e.get("type") == "f16-run"]
        self.assertTrue(runs)
        for entry in runs:
            self.assertIn("expect", entry, entry["id"])
            self.assertFalse(entry.get("validate") is True and "--rt" in entry.get("extra", []), entry["id"])

    # --- M7 ------------------------------------------------------------------------------------------------------------------------
    def test_m7_clips_of_20b1(self):
        clips = [e for e in self.docs["20b1"]["steps"] if e.get("type") == "clip"]
        self.assertEqual([e["group"] for e in clips], list(CLIP_GROUPS) + [f"blend-fog{g[5:]}" for g in CLIP_GROUPS])  # + P2's fog set
        for entry in clips:
            self.assertEqual(entry["subdir"], "clip-blend-fog" if entry["group"].startswith("blend-fog") else "clip-blend-orbit", entry["id"])
            self.assertEqual(entry["timeout"], 120, entry["id"])
            self.assertEqual(entry["min_free_gib"], 35, entry["id"])
            self.assertEqual(entry["row"], 18, entry["id"])
            self.assertEqual(entry.get("phase"), "pre", entry["id"])
        self.assertEqual([e["continue_exits"] for e in clips], ([[0, 3]] * 4 + [[0]]) * 2)
        self.assertEqual([e.get("disk_gib") for e in clips], [22.259, None, None, None, None] * 2)

    def test_m7_summary_reader_sits_in_row_21_pre(self):
        readers = [e for e in commands(self.docs) if any("f16-gates-20b1/f7-f8/summary.json" in w for w in words_of(e))]
        self.assertEqual(len(readers), 1)
        self.assertEqual(readers[0]["row"], 21)
        self.assertEqual(readers[0].get("phase"), "pre")

    # --- M8 ------------------------------------------------------------------------------------------------------------------------
    def test_m8_derived_capture_argv_equal_the_builders(self):
        self.assertEqual(derived_mismatches(self.steps), [])

    def test_m8_canary_on_the_last_word_is_caught(self):
        for entry_id in COVERED:
            steps = copy.deepcopy({k: v for k, v in self.steps.items() if k in RECIPES})
            steps[entry_id]["argv"][-1] += "-canary"
            self.assertEqual(derived_mismatches(steps), [entry_id])

    def test_m8_rt_off_on_15a_c3_is_caught(self):
        steps = copy.deepcopy({k: v for k, v in self.steps.items() if k in RECIPES})
        argv = steps["15a.c3"]["argv"]
        argv[argv.index("--rt") + 1] = "off"
        self.assertEqual(derived_mismatches(steps), ["15a.c3"])

    def test_m8_missing_forced_overflow_on_26_b3_is_caught(self):
        steps = copy.deepcopy({k: v for k, v in self.steps.items() if k in RECIPES})
        del steps["26.b3"]["argv"][-4:]
        self.assertEqual(derived_mismatches(steps), ["26.b3"])

    def test_m8_a_missing_or_untyped_entry_is_caught(self):
        steps = copy.deepcopy({k: v for k, v in self.steps.items() if k in RECIPES})
        del steps["17.d6"]
        steps["26.b1"]["type"] = "f16-run"
        self.assertEqual(derived_mismatches(steps), ["17.d6", "26.b1"])


if __name__ == "__main__":
    unittest.main()
