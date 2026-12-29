#!/usr/bin/env python3
"""Tests for the final-battery manifest files of briefs 01a-13b1 and the four support files (F16 ticket 46, brief 46a3).  No GPU and no
subprocess: the test reads `tools/f16_battery/`, the briefs folder and the real key registry in process, and imports `f16_battery` (the
reader) and `f16_check` (only its pure functions `load_registry`, `key_dir`, `capture_command`; the runner is never run).  Every control
works on a temporary copy.  The test asserts nothing about the files of other ranges (46a4, 46a5, 46a6): completeness is
`check-manifest`'s full mode and preflight 0.2.  Support-file assertions are "contains the typed items with their typed values" or
"equals the rule computed from the real registry", so a later merge may extend the files.  Every expected value is typed from brief 46a3,
ticket 46 or the decisions file of 2026-12-02, never produced by the code under test (the procedure hash rule is typed from brief 46a2 B2).
"""
import contextlib
import copy
import hashlib
import io
import json
import re
import shlex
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
RANGE = ("01a", "02", "03", "04", "05", "06", "07", "08", "09a", "09b", "09b1", "09b2", "09c", "10", "10b", "11", "11b", "12", "12b", "13a", "13b",
         "13b1")
NONE_FORM = ("01a", "02", "03")
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
S_BRIEF = "phos.f16-battery-brief.v1"

# the 14 weight-2 gates of the range: gate id -> (class, row) (C3; 03-CAPTURE-GUARD is retired, W7-R7, no row)
GATES = {"01a-QUIET": ("row", 24),
         "02-VISUAL": ("row", 4), "02-VISUAL-ASYNC": ("row", 4), "02-VISUAL-TRANSIENTS": ("row", 4), "02-VISUAL-SPLIT": ("row", 4),
         "02-EXACT": ("row", 7), "02-EXACT-APPLE9": ("row", 11),
         "03-REPORT": ("gate", 21), "03-CAPTURE-GUARD": ("retired", None), "03-VISUAL": ("row", 4), "03-VISUAL-ASYNC": ("row", 4),
         "03-VISUAL-TRANSIENTS": ("row", 4), "03-VISUAL-SPLIT": ("row", 4), "03-EXACT": ("row", 7)}

# Closure attempt 7c (2026-12-17): plain markers whose every step MARK supersedes (decision D4, formal `supersedes` claims) leave
# markers.json; their F3 twin's `why` records the plain commit and source.
D4_DROPPED_MARKERS = {"pre-16": "pre-16-f3", "pre-19": "pre-19-f3", "pre-26": "pre-26-f3", "pre-26c": "pre-26c-f3", "pre-27": "pre-27-f3",
                      "pre-27b": "pre-27b-f3", "pre-27c": "pre-27c-f3", "pre-28": "pre-28-f3-rig", "pre-29": "pre-29-f3", "at-27b1": "at-27b1-f3-rig"}
# C4: the 19 markers, name -> (commit, source)
MARKERS = {
    "pre-09b": ("efc35ad8cb9fdb224ac4a081055ad14aa588c55f", "branch f16-battery/pre-09b"),
    "pre-13b": ("7a16504129c0b3e2712605ff839e8a49efedfb6e", "branch f16-battery/pre-13b"),
    "pre-14a": ("1865e01c65d98c632717c629fcdfa6f27a8b5bad", "branch f16-battery/pre-14a"),
    "pre-15a2": ("94fa00baea5bb8775ebd414c9f8801a09c04a10f", "first-parent 32dd45cfd1c4030b22065b9b029877e9fd67d8b9"),
    "pre-15b": ("f2b5c5af62f8013504b505d7c30309a13cbc16ff", "first-parent 3a0865e312ec945e27d72b6063e3800c992bbcfe"),
    "pre-16": ("e9a796b5078648a982fdd8b9df96d35218af4205", "first-parent edb2499ac40873974caaac8c6ed258311c2224e5"),
    "pre-17": ("76265d0ecf39fc8ceac0f9fd77cf13ed47f29645", "first-parent c5a5b6f10447ddafad54f128a1553e2de495e801"),
    "pre-18b": ("0f90b09501fa6ed71cf558a8bdddb3ccb470b73f", "first-parent d0759b2a96c6e8b9492243e2c125561c1dad5372"),
    "pre-19": ("540a3206dfce6ac7d2d04d2708542681839c64a7", "branch f16-battery/pre-19"),
    "pre-26": ("a24854bad20cb8f217fc422cb7c9014f8b720b64", "first-parent 53531b4d25faf21fd240e9fb3f029d890a0bd29f"),
    "pre-26c": ("35c90369f1c6c0135de49ff210a9664740b5516c", "first-parent 3373bc19fb978d2a1c783d35fe6f92b3146d09ff"),
    "pre-27": ("89eb99e5030c1de333ae68e5e5c1aa8c88004430", "branch f16-battery/pre-27"),
    "pre-27b": ("2c94c83c50dd3e8f82ab71e1bd96512f152355f9", "branch f16-battery/pre-27b"),
    "pre-27c": ("c8844988e2847cbe43ea6122b42c3fbf57fa84dd", "branch f16-battery/pre-27c"),
    "pre-28": ("35c35b882be657df6f824c9bc071db274802b75f", "branch f16-battery/pre-28"),
    "pre-29": ("4384eacc4450a852ed702b411674c44a28cbdf76", "branch f16-battery/pre-29"),
    "pre-35b": ("a64bc9b9fef427a04c42dcf17506a359d5c88385", "branch f16-battery/pre-35b"),
    "pre-39": ("27e82239439a8e14896fad5db76021df64f1cbf2", "branch f16-battery/pre-39"),
    "at-22": ("1e03a4e1a0bd61e4805eb37a444efd1daa597c22", "commit 1e03a4e1a0bd61e4805eb37a444efd1daa597c22"),
}

# C4's users inside this range: (brief, letter, marker, required); 13b.d is the optional measurement
MARKER_USERS = (("06", "b", "pre-09b", True), ("08", "b", "pre-09b", True), ("09a", "a", "pre-09b", True), ("09a", "b", "pre-09b", True),
                ("09b1", "g", "pre-09b", True), ("09b1", "g", "pre-13b", True), ("13a", "a", "pre-13b", True),
                ("13a", "c", "pre-13b", True), ("13b", "b", "pre-13b", True), ("13b", "d", "pre-13b", False))

# C5: the keys 18.2 runs with --variant overflow: the 16 variant-only keys, 29a1's two plain keys and the 17 keys the procedures name
VARIANT_ONLY = ("oit-partial-render@ovf", "oit-partial-render/over=1@ovf", "oit-planes-1@ovf", "oit-planes-2@ovf", "oit-planes-3@ovf",
                "oit-planes-4@ovf", "oit-occluded@ovf", "oit-quads/order=sorted@ovf", "cull-classes@ovf", "vc-unlit-blend/alpha=0.5@ovf",
                "lit-grid-half@ovf", "lit-shadow-half@rt@ovf", "ras-thin-rough@overflow", "ras-blended-pane@overflow", "route-mixed@m1-roi",
                "ras-dispersion@overflow")
ROW18_VARIANT_KEYS = (*VARIANT_ONLY, "ras-dispersion", "ras-dispersion@opaque",
                      "oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-occluded", "oit-planes-4@orders", "oit-absorbers",
                      "oit-quads/order=sorted", "oit-planes-4/bg=1", "oit-occluded/bg=1", "oit-quads/bg=1", "oit-backdrop", "oit-quads@count",
                      "oit-quads@overflow-view", "oit-absorbers/order=sorted", "oit-absorbers/order=front", "particles-pool@counts")
DERIVED_RIG_KEYS = ("dec-overflow/rig=decal-footprint", "dec-overflow/rig=decal-footprint-half", "dec-overflow/rig=decal-footprint-mirrored",
                    "dec-overflow/rig=decal-equals-material-restir", "dec-overflow-textured/rig=decal-textured",
                    "dec-overflow-normal/rig=decal-normal-plane", "dec-overflow-normal/rig=decal-normal-sphere", "dec-overflow/rig=decal-attached",
                    "dec-overflow/rig=decal-order")
AUTOMATIC_18 = ("dec-overflow", "dec-overflow-textured", "dec-overflow-normal", *VARIANT_ONLY)
AUTOMATIC_RAS1 = ("ras-thin-rough@overflow", "ras-blended-pane@overflow")
CLIP_KEYS = ("clip-decal", "clip-blend-orbit", "clip-glass-orbit", "clip-blend-orbit/lag=1")

# C6: the pending items and their triggers
PENDING = {
    "P1": {"file": "tools/f16_keys/26b.py", "regex": "^\\s*\"ras-thin-smooth@fog\"\\s*:"},
    "P2": {"file": "tools/f16_keys/04.py", "regex": "^    \"blend-fog\": "},
    "P3": {"file": "tools/f16_costs.py", "regex": "^PENDING_ROWS = \\{\\}"},
    "P4a": {"file": "src/renderer/material_support.cpp",
            "regex": "indexed_transparent_draws_without_csm_sun_visibility|indexed_transparent_draws_without_fog|"
                     "indexed_raster_transport_without_pyramid_scalar_transmittance|transparent_indexed_draw_without_rt_sun_ray"},
    "P4b": {"file": "tools/f16_keys/26.py", "regex": "^OVERFLOW_MODEL = \"scalar\""},
    "P5": {"merged": "30b"}, "P6": {"merged": "27b"}, "P7": {"merged": "27a1"}, "P8": {"merged": "19b"}, "P9": {"merged": "35b1"},
}
FIRED = {"P1", "P5", "P6", "P7", "P8", "P9"}

# C7: the owner items: id -> (rows, strings the answer holds)
OWNER = {"W10-R5": ([6, 24, 25], ("Option (a)", "link order O1")), "RAS-1-28": ([18], ("5f1619d9",)),
         "G1": ([17], ("ClearCoatTest", "DiffuseTransmissionTest", "IridescenceDielectricSpheres", "IridescenceMetallicSpheres"))}

# C3a: the capture argvs, entry id -> (key, binary placeholder, tokens added (the builder's `extras`), options removed)
DMC = ["--debug-meshlets", "1"]
CORRUPT_COUNT = ["--debug-meshlets-corrupt", "count"]
OVERFLOW_OPAQUE = ["--debug-transparency-corrupt", "overflow-opaque"]
LIT1, LIT1_BG = "oit-planes-4/light=1", "oit-planes-4/light=1/bg=1"
SHADOW, DIRECT = ["--capture-linear-signal", "shadow-position"], ["--capture-linear-signal", "direct"]
RECIPES = {
    "08.a4": ("oit-quads", "{BIN}", [*DMC, "--debug-meshlets-corrupt", "id"], []),
    "08.b1": ("oit-planes-4", "{MBIN}", DMC, []),
    "08.b2": ("oit-planes-4/bg=1", "{MBIN}", DMC, []),
    "08.b3": ("oit-planes-4", "{MBIN}", [*DMC, "--transparency", "off"], []),
    "08.c1": ("oit-quads", "{BIN}", [*DMC, *CORRUPT_COUNT], []),
    "08.c2": ("oit-quads", "{BIN}", [*DMC, "--debug-meshlets-corrupt", "tcount"], []),
    "08.d4": ("oit-quads", "{BIN}", DMC, []),
    "09a.d1": ("oit-planes-4", "{BIN}", [*DMC, "--no-pipeline-archive"], ["--pipeline-sync"]),  # battery attempt 5: the final binary
    "09b1.f1": ("oit-planes-4", "{BIN}", ["--no-pipeline-archive"], ["--pipeline-sync"]),
    "09b1.g1": ("oit-planes-4", "{MBIN}", [*DMC, *CORRUPT_COUNT, *OVERFLOW_OPAQUE], []),
    "09b1.g2": ("oit-planes-4", "{MBIN}", [*DMC, *CORRUPT_COUNT, *OVERFLOW_OPAQUE], []),
    "10.d12": ("oit-planes-8", "{BIN}", ["--resolution", "1279x719", "--offscreen"], []),  # battery attempt 4: odd size needs --offscreen
    "12.c4": ("oit-partial-render/over=1", "{BIN}", DMC, []),
    "12.c5": ("oit-partial-render/over=1", "{BIN}", [*DMC, "--debug-meshlets-corrupt", "id"], []),
    "12.d": ("oit-partial-render@cap", "{BIN}", ["--frames", "40", "--warmup", "25", "--gpu-timing-serial", "--no-vsync"], ["--no-gpu-timing"]),
    "13a.b1": (LIT1, "{BIN}", [*SHADOW, *DMC, *CORRUPT_COUNT], []),
    "13a.b2": (LIT1_BG, "{BIN}", [*SHADOW, *DMC, *CORRUPT_COUNT], []),
    "13a.b4": (LIT1, "{BIN}", [*DIRECT, *DMC, *CORRUPT_COUNT], []),
    "13a.b5": (LIT1_BG, "{BIN}", [*DIRECT, *DMC, *CORRUPT_COUNT], []),
    "13a.b7": (LIT1, "{BIN}", [*SHADOW, *DMC], []),
    "13a.b8": (LIT1_BG, "{BIN}", [*SHADOW, *DMC], []),
    "13a.b10": (LIT1, "{BIN}", [*DIRECT, *DMC], []),
    "13a.b11": (LIT1_BG, "{BIN}", [*DIRECT, *DMC], []),
    "13a.b13": (LIT1, "{BIN}", [*SHADOW, *DMC, *CORRUPT_COUNT, *OVERFLOW_OPAQUE], []),
    "13a.b15": (LIT1, "{BIN}", [*DIRECT, *DMC, *CORRUPT_COUNT, *OVERFLOW_OPAQUE], []),
}


# --- helpers -----------------------------------------------------------------------------------------------------------------------------
def load(brief):
    return json.loads((MANIFEST / f"{brief}.json").read_text(encoding="utf-8"))


def entries_of(brief):
    return load(brief)["steps"]


def procedure_sha256(path):
    """Brief 46a2 B2 "Procedure text rule", typed here: from the first `## Orchestrator procedure` line (else the first line that starts with
    `Orchestrator procedure (not yours)`) up to the next `## ` line or the f16-brief fence, every line right-stripped, joined with a newline;
    the empty text without a start line."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("## Orchestrator procedure")), None)
    if start is None:
        start = next((i for i, line in enumerate(lines) if line.startswith("Orchestrator procedure (not yours)")), None)
    text = ""
    if start is not None:
        end = len(lines)
        for index in range(start + 1, len(lines)):
            if lines[index].startswith("## ") or lines[index].startswith("```json f16-brief"):
                end = index
                break
        text = "\n".join(line.rstrip() for line in lines[start:end])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_REGISTRY = []


def real_registry():
    """The real key registry, loaded once (the test never mutates it: `select` is never called on it)."""
    if not _REGISTRY:
        _REGISTRY.append(f16_check.load_registry())
    return _REGISTRY[0]


def capture_mismatches(recipes, entries):
    """The ids whose entry (`entries`: id -> entry object) is not a `command` with exactly the argv the builder prints for the recipe."""
    registry = real_registry()
    bad = []
    for entry_id, (key, binary, added, removed) in recipes.items():
        spec = registry.keys[key]
        expected = ["{LOCK}", *map(str, f16_check.capture_command(binary, dict(spec, omit=[*spec.get("omit", []), *removed]),
                                                                  f16_check.key_dir("{STEP}", key), extras=added))]
        entry = entries.get(entry_id)
        if entry is None or entry.get("type") != "command" or entry.get("argv") != expected:
            bad.append(entry_id)
    return bad


def real_entries(recipes):
    out = {}
    for entry_id in recipes:
        for entry in entries_of(entry_id.split(".")[0]):
            if entry["id"] == entry_id:
                out[entry_id] = entry
    return out


def copy_trees(case):
    """Temporary copies of the 22 briefs (and their reports, so they stay merged) and of the manifest folder."""
    tmp = Path(tempfile.mkdtemp(prefix="f16-46a3-"))
    case.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    briefs, manifest = tmp / "briefs", tmp / "f16_battery"
    briefs.mkdir()
    for brief in RANGE:
        shutil.copy(BRIEFS / f"{brief}.md", briefs / f"{brief}.md")
        shutil.copy(BRIEFS / f"{brief}-report.md", briefs / f"{brief}-report.md")
    shutil.copytree(MANIFEST, manifest)
    return briefs, manifest


def check_copy(briefs, manifest):
    return fb.check_manifest(REPO, manifest_dir=manifest, briefs_dir=briefs, only=list(RANGE))


# --- M1 / M2 / M3: the 22 files ---------------------------------------------------------------------------------------------------------
class RangeFiles(unittest.TestCase):
    def test_m1_check_manifest_of_the_range_has_no_problem(self):
        problems, lines = fb.check_manifest(REPO, only=list(RANGE))
        self.assertEqual(problems, [], "\n".join(lines))
        self.assertRegex(lines[-1], r"^manifest \(briefs 01a,02,03,04,05,06,07,08,09a,09b,09b1,09b2,09c,10,10b,11,11b,12,12b,13a,13b,13b1\): "
                                    r"[0-9]+ steps, [0-9]+ weight-2 gates classified; 0 problems$")

    def test_m2_the_files_exist_with_the_procedure_hash_of_their_brief(self):
        for brief in RANGE:
            with self.subTest(brief=brief):
                path = MANIFEST / f"{brief}.json"
                self.assertTrue(path.is_file(), f"{path} is missing")
                doc = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(doc["schema"], S_BRIEF)
                self.assertEqual(doc["brief"], brief)
                self.assertEqual(doc["procedure_sha256"], procedure_sha256(BRIEFS / f"{brief}.md"))
                if brief in NONE_FORM:
                    self.assertEqual(doc["procedure_sha256"], EMPTY_SHA256)
                    self.assertEqual(doc["steps"], [])
                else:
                    self.assertNotEqual(doc["procedure_sha256"], EMPTY_SHA256)
                    self.assertTrue(doc["steps"], f"{brief}.json has a procedure and no step")

    def test_m3_every_weight_two_gate_is_classified_as_typed(self):
        found = {}
        for brief in RANGE:
            parsed = f16_brief.parse_text((BRIEFS / f"{brief}.md").read_text(encoding="utf-8"))
            weight2 = [gate["id"] for gate in parsed["gates"] if gate.get("weight", 2) == 2]
            gates = load(brief)["gates"]
            for gate_id in weight2:
                self.assertIn(gate_id, gates, f"{brief}.json does not classify {gate_id}")
            for gate_id, item in gates.items():
                found[gate_id] = (item["class"], item.get("row"))
        self.assertEqual(found, GATES)


# --- M4: controls ------------------------------------------------------------------------------------------------------------------------
class Controls(unittest.TestCase):
    def test_m4_a_missing_file_is_a_problem_with_its_hash_line(self):
        briefs, manifest = copy_trees(self)
        (manifest / "02.json").unlink()
        problems, lines = check_copy(briefs, manifest)
        self.assertIn("02.json: no manifest file for merged brief 02", problems)
        self.assertTrue(any(re.fullmatch(r"02: procedure sha256 [0-9a-f]{64}", line) for line in lines), "\n".join(lines))

    def test_m4_one_byte_of_the_procedure_of_08_makes_its_hash_stale(self):
        briefs, manifest = copy_trees(self)
        path = briefs / "08.md"
        text = path.read_text(encoding="utf-8")
        start = re.search(r"^Orchestrator procedure \(not yours\)", text, re.M).start()
        changed = text[:start] + text[start:].replace("binding ready check", "binding ready chack", 1)
        self.assertNotEqual(changed, text)
        path.write_text(changed, encoding="utf-8")
        problems, _ = check_copy(briefs, manifest)
        self.assertTrue(any(p.startswith("08.json: procedure_sha256 ") and " is stale, expected " in p for p in problems), "\n".join(problems))

    def test_m4_rows_without_dec_overflow_in_automatic_18_is_a_problem(self):
        briefs, manifest = copy_trees(self)
        rows = json.loads((manifest / "rows.json").read_text(encoding="utf-8"))
        del rows["automatic"]["18"]["dec-overflow"]
        (manifest / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        problems, _ = check_copy(briefs, manifest)
        self.assertIn("rows.json: automatic[18]: missing 'dec-overflow' (a key the selectors drop by rule)", problems)


# --- M5: markers.json and its users --------------------------------------------------------------------------------------------------------
class Markers(unittest.TestCase):
    def test_m5_markers_json_holds_the_19_typed_markers(self):
        doc = json.loads((MANIFEST / "markers.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "phos.f16-battery-markers.v1")
        for name, (commit, source) in MARKERS.items():
            with self.subTest(marker=name):
                if name in D4_DROPPED_MARKERS:  # closure 7c: its steps are superseded by MARK's F3 twins; the twin keeps its provenance
                    self.assertNotIn(name, doc["markers"])
                    self.assertIn(f"Plain marker {name} = {commit} ({source};", doc["markers"][D4_DROPPED_MARKERS[name]]["why"])
                    continue
                self.assertIn(name, doc["markers"])
                self.assertEqual(doc["markers"][name]["commit"], commit)
                self.assertEqual(doc["markers"][name]["source"], source)

    def test_m5_every_typed_user_of_this_range_exists_with_its_required_flag(self):
        for brief, letter, marker, required in MARKER_USERS:
            with self.subTest(user=f"{brief}.{letter}", marker=marker):
                pattern = re.compile(rf"^{re.escape(brief)}\.{letter}[0-9]*$")
                users = [e for e in entries_of(brief) if pattern.match(e["id"]) and e["class"] == "marker" and e["marker"] == marker
                         and e["required"] is required]
                self.assertTrue(users, f"no marker entry {brief}.{letter}[k] on {marker} with required {required}")

    def test_m5_no_entry_on_pre_13b_or_pre_14a_runs_in_the_marker_tree(self):
        for brief in RANGE:
            for entry in entries_of(brief):
                if entry.get("marker") in ("pre-13b", "pre-14a"):
                    self.assertEqual(entry["cwd"], "root", f"{entry['id']} on {entry['marker']} must not use cwd marker")


# --- M6: rows.json -----------------------------------------------------------------------------------------------------------------------
class Rows(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads((MANIFEST / "rows.json").read_text(encoding="utf-8"))
        self.registry = real_registry()

    def invocation(self, row, ident):
        found = [inv for inv in self.rows[row] if inv["id"] == ident]
        self.assertEqual(len(found), 1, f"{ident} in {row}")
        return found[0]

    def test_m6_row18_invocations(self):
        run2 = self.invocation("row18", "18.2")
        self.assertEqual(run2["variant"], "overflow")
        for key in ROW18_VARIANT_KEYS:
            self.assertIn(key, run2["only"])
        run3 = self.invocation("row18", "18.3")
        for key in DERIVED_RIG_KEYS:
            self.assertIn(key, run3["only"])

    def test_m6_automatic_lists_follow_the_selector_rules_of_the_real_registry(self):
        row18 = {n for n in self.registry.keys if fb.rigless_script(self.registry.keys[n], n) or fb.variant_only(self.registry.keys[n], n)}
        self.assertEqual(set(self.rows["automatic"]["18"]), row18)
        for key in AUTOMATIC_18:
            self.assertIn(key, self.rows["automatic"]["18"])
        for row in ("19", "22"):
            for key in AUTOMATIC_RAS1:
                self.assertIn(key, self.rows["automatic"][row])

    def test_m6_the_four_clip_keys_are_registered_and_never_captured_by_the_rest_selector(self):
        capture = set(fb.capture_rest(self.registry))
        for key in CLIP_KEYS:
            self.assertIn(key, self.registry.keys)
            self.assertNotIn(key, capture)


# --- M7: pending.json --------------------------------------------------------------------------------------------------------------------
class Pending(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((MANIFEST / "pending.json").read_text(encoding="utf-8"))

    def test_m7_the_typed_triggers_are_present(self):
        self.assertEqual(self.doc["schema"], "phos.f16-battery-pending.v1")
        triggers = {item["id"]: item["trigger"] for item in self.doc["pending"]}
        for ident, trigger in PENDING.items():
            with self.subTest(pending=ident):
                self.assertEqual(triggers.get(ident), trigger)

    def test_m7_the_fired_ids_of_the_real_tree_hold_the_typed_set(self):
        fired = fb.fired_pending(REPO, self.doc)
        self.assertTrue(FIRED <= fired, f"not fired: {sorted(FIRED - fired)}")

    def test_m7_the_trigger_regex_not_the_folder_decides(self):
        tmp = Path(tempfile.mkdtemp(prefix="f16-46a3-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        keys = tmp / "tools" / "f16_keys"
        keys.mkdir(parents=True)
        source = (REPO / "tools" / "f16_keys" / "26b.py").read_text(encoding="utf-8")
        (keys / "26b.py").write_text(source, encoding="utf-8")
        self.assertIn("P1", fb.fired_pending(tmp, self.doc, BRIEFS))
        stripped = "".join(line for line in source.splitlines(keepends=True) if '"ras-thin-smooth@fog"' not in line)
        self.assertNotEqual(stripped, source)
        (keys / "26b.py").write_text(stripped, encoding="utf-8")
        fired = fb.fired_pending(tmp, self.doc, BRIEFS)
        self.assertNotIn("P1", fired)
        self.assertIn("P5", fired)


# --- M8: owner.json ----------------------------------------------------------------------------------------------------------------------
class Owner(unittest.TestCase):
    def test_m8_the_three_items_are_answered_with_their_typed_rows(self):
        doc = json.loads((MANIFEST / "owner.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "phos.f16-battery-owner.v1")
        for ident, (rows, needles) in OWNER.items():
            with self.subTest(item=ident):
                self.assertIn(ident, doc["items"])
                item = doc["items"][ident]
                self.assertEqual(item["rows"], rows)
                self.assertIsInstance(item["answer"], str)
                self.assertTrue(item["answer"].strip(), "the answer is empty")
                for needle in needles:
                    self.assertIn(needle, item["answer"])


# --- M9: 04 ----------------------------------------------------------------------------------------------------------------------
class Spot(unittest.TestCase):
    def test_m9_04_a2_is_the_row_6_toggle_event_of_46a_6_6(self):
        found = [e for e in entries_of("04") if e["id"] == "04.a2"]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["row"], 6)
        self.assertIn("6.6", found[0]["why"])


# --- the runner's command lines ----------------------------------------------------------------------------------------------------------
def runner_commands(steps):
    """[(entry id, runs in a marker tree, argument list)] of every command of the entries that starts tools/f16_check.py."""
    found = []
    for step in steps:
        run = step.get("run", step)
        for token in run.get("argv", []):
            if " tools/f16_check.py " in token:  # a shell line: the runner's arguments end at the first operator
                for line in token.split(" tools/f16_check.py ")[1:]:
                    found.append((step["id"], step.get("cwd") == "marker", shlex.split(re.split(r"[;|&>]", line)[0])))
            elif token.endswith("tools/f16_check.py"):
                found.append((step["id"], step.get("cwd") == "marker", run["argv"][run["argv"].index(token) + 1:]))
    return found


class RunnerCommands(unittest.TestCase):
    def test_this_trees_runner_accepts_every_command_and_a_marker_tree_is_told_its_mode(self):
        commands = [c for path in MANIFEST.glob("*.json") for c in runner_commands(json.loads(path.read_text(encoding="utf-8")).get("steps", []))]
        self.assertGreater(len([c for c in commands if c[1]]), 0)
        for ident, marker, args in commands:
            with self.subTest(step=ident), contextlib.redirect_stderr(io.StringIO()) as error:
                if marker:  # the runner of an older tree: without the option it takes a pending key that fails for a success
                    self.assertIn("--expect", args)
                else:
                    try:
                        f16_check.build_parser().parse_args(args)
                    except SystemExit:
                        self.fail(error.getvalue())

    def test_an_f16_run_names_its_mode_only_in_a_marker_tree(self):
        for cwd, marker, expected in (("root", None, []), ("marker", "pre-33b", ["--expect", "green"])):
            spec = {"only": ["oit-planes-4"], "out": "own", "expect": "green"}
            step = fb.entry_step(fb.Entry(stem="b", id="x", cls="step", row=18, type="f16-run", spec=spec, cwd=cwd, marker=marker))
            at = step.argv.index("--expect") if "--expect" in step.argv else len(step.argv)
            self.assertEqual(step.argv[at:at + 2], expected)


# --- M10: the capture argvs of C3a -----------------------------------------------------------------------------------------------------
class CaptureArgvs(unittest.TestCase):
    def test_m10_every_capture_argv_equals_the_builder_output(self):
        self.assertEqual(capture_mismatches(RECIPES, real_entries(RECIPES)), [])

    def test_m10_control_one_changed_token_is_a_mismatch(self):
        entries = copy.deepcopy(real_entries(RECIPES))
        argv = entries["08.b1"]["argv"]
        index = argv.index("--debug-meshlets")
        self.assertEqual(argv[index + 1], "1")
        argv[index + 1] = "2"
        self.assertEqual(capture_mismatches(RECIPES, entries), ["08.b1"])

    def test_m10_control_a_dropped_lock_prefix_is_a_mismatch(self):
        entries = copy.deepcopy(real_entries(RECIPES))
        argv = entries["12.d"]["argv"]
        self.assertEqual(argv[0], "{LOCK}")
        del argv[0]
        self.assertEqual(capture_mismatches(RECIPES, entries), ["12.d"])


if __name__ == "__main__":
    unittest.main()
