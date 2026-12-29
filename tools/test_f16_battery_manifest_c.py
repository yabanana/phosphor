#!/usr/bin/env python3
"""Tests for the final-battery manifest files of briefs 17b, 19, 19b, 26b, 27, 27a1, 27b, 30, 30b, 31a-35b1, 36-45 and B0 (F16 ticket 46, brief 46a5).

CPU only: `check_manifest` in its per-brief mode, the files read as JSON, the briefs folder read for the procedure hashes and the weight-2 gates,
and three pure functions called in process (`decal_check.build_command` / `RIGS`, `f16_clip_check.decal_clip_command` / `DECAL_CASES`,
`f16_check.load_registry` / `select`).  No runner is started, no subprocess, no GPU; every control works on a temporary copy or a deep copy.  Every
expected value is typed from brief 46a5 (C2-C4); the procedure rule of M2 is typed here from 46a2 B2 and is not imported.  Registered under uv with
numpy because `decal_check` imports numpy (M7).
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
import f16_clip_check  # noqa: E402
import decal_check  # noqa: E402

MANIFEST = REPO / "tools" / "f16_battery"
BRIEFS = REPO / ".scratch" / "f16" / "briefs"
SCHEMA = "phos.f16-battery-brief.v1"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

# the 48 briefs in the order of the gate 46A1C-CHECK-RANGE
RANGE_C = ["17b", "19", "26b", "27", "30", "31a", "31b", "31c", "32", "32b", "33a", "33a1", "33b", "33b1", "34", "34b", "35a", "35a1", "35b",
           "36", "37", "37b", "38a", "38b1", "38b2", "38b3", "38b4", "38c", "38c1", "39", "39b", "40", "40b", "41", "41b", "42", "42b", "43",
           "44a", "44b", "44c", "45", "B0", "19b", "27a1", "35b1", "30b", "27b"]
HASHES = {  # brief 46a5 "Code at the base"
    "17b": "0c79a0ba03e0063cbba4c7c95b9a8f93bbe309aecba94a1f34a24f7931ac3354",
    "19": "9083ec360bbb54dffef9c4cac8ce0bd999a2f83293ba38dd7e2b3ec552c87f95",
    "26b": "84dc611366bb372c5e7e81bb197e998aaa87fdfd364f7bef7019d94072cb4fde",
    "27": "a91152e383ffc51272375074bfc343edf80fa5457cf55652083ca9b322d2f18c",
    "35b": "aea7c3e0d2536fb6c9c6eaa5984b95170f99cb3737fb1e4957983b4617c6f47a",
    "19b": "314db7c5813f1899fe0f84bf121ad7f992856e5a64a1ee96eb7ca738c991a613",
    "27a1": "c47880c8e32538ee639ac07a29b89404f2a54f4ba642f15e6a088ff641cc87d1",
    "35b1": "a87d54554749db2dba76b7feb4ee93776ac7d4f7fd54f4ab3efb61de1a56a619",
    "30b": "fbc1a9b7482408ce0200f22a012ad05f8a8f5514da7815b89fdaeb5b10dc57fd",
    "27b": "504e5268e483deb8a2de4be2c2b4286d494ed42e5725ec1279441d187f67cca1"}
NO_PROCEDURE = ["30", "36", "44c", "B0"]
GATES = {  # the 20 weight-2 gates: id -> (class, row)
    "26B-CLIP": ("superseded", None),
    "27-VISUAL-IDENTITY": ("row", 4), "27-EXACT-IDENTITY": ("row", 7),
    "27A1-RAS": ("row", 18),
    "27B-VISUAL-IDENTITY": ("row", 4), "27B-EXACT-IDENTITY": ("row", 7),
    "43-RUN": ("superseded", None), "43-APPLE9": ("superseded", None), "43-VALIDATE": ("row", 17),   # closure a7: WP G43's 46c steps
    "44A-FIXTURE": ("row", 21), "44A-VISUAL-IDENTITY": ("row", 4), "44A-EXACT-IDENTITY": ("row", 7),
    "44B-VISUAL-IDENTITY": ("row", 4), "44B-EXACT-IDENTITY": ("row", 7),
    "44c-FIXTURE": ("row", 16), "44c-VISUAL-IDENTITY": ("row", 4), "44c-EXACT-IDENTITY": ("row", 7),
    "45-SMOKE-A": ("row", 24), "45-SMOKE-B": ("row", 24),
    "B0-SL-1": ("gate", 21)}
OIT_KEYS = ["oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-occluded"]
D4_PLAIN_MARKERS = ("pre-19", "pre-27", "pre-27b")   # closure 7c: dropped from markers.json, their runs superseded
MARKER_RUNS = {  # run id -> (marker, only, variant, pair id)
    # Battery triage 2026-12-03 (attempt 3): an OIT-1 / OIT-4 / OIT-5 key composites over its background capture, which the same run
    # must select (tools/f16_keys/05.py:9-11): oit-backdrop, and oit-occluded/bg=1 for the oit-occluded rig.
    "19.c3": ("pre-19", OIT_KEYS + ["oit-planes-4@orders", "lit-grid", "vc-lit-blend", "oit-backdrop", "oit-occluded/bg=1"], None, "19.c3-cmp"),
    "19.c4": ("pre-19", OIT_KEYS + ["oit-quads/order=sorted", "oit-backdrop", "oit-occluded/bg=1"], "overflow", "19.c4-cmp"),
    "27.g3": ("pre-27", ["ras-thin-smooth@model", "ras-thin-rough@model", "ras-blended-pane@model", "lit-grid", "vc-lit-blend-alpha1",
                         "lit-shadow-alpha1@rt", "lit-shadow@csm"], None, "27.g4"),
    "27b.h3": ("pre-27b", ["ras-thin-smooth@model", "ras-thin-rough@model", "ras-blended-pane@model", "ras-absorption", "ras-volume-slab@model",
                           "lit-grid", "vc-lit-blend-alpha1", "lit-shadow-alpha1@rt", "lit-shadow@csm", "particles-soft"], None, "27b.h4"),
    # battery attempt 5 (2026-12-04): particles-lit-sun (row-18 exclusion, PAR-5 calibration) and the two pre-39 temporal keys
    # (the tree predates ee95ed08: METALFX-LIFETIME fails under 41.1) are dropped: their invalid runs hid the other keys
    "35b.e1": ("pre-35b", ["particles-image-sparse", "particles-image-dense", "particles-budget@count"], None, "35b.e2"),
    "39.d": ("pre-39", ["dec-equal-unlit", "dec-equal-clustered", "dec-equal-restir", "dec-equal-ddgi", "dec-equal-rtrefl",
                        "dec-equal-restir-atmosphere", "dec-equal-restir@apple9", "dec-equal-unlit@apple9",
                        "dec-equal-ddgi@hdr", "dec-equal-rtrefl@hdr", "dec-equal-features", "dec-equal-features@unlit",
                        "dec-equal-features@apple9", "dec-footprint", "decal-footprint-half",
                        "decal-footprint-mirrored", "dec-footprint@apple9", "dec-outside", "dec-outside@restir-resolve",
                        "dec-outside@clustered", "dec-outside@clustered-resolve", "dec-outside@ddgi", "dec-outside@ddgi-resolve",
                        "dec-outside@rtrefl", "dec-outside@rtrefl-resolve", "dec-outside@unlit"], None, "39.d-cmp")}
SUPERSEDED_IDENTITY = ["33b.e1", "35a.c2", "40.d", "35b.h5"]
NOT_NAMED = ["pre-33b", "pre-35a", "pre-40"]  # markers dropped by the per-merge identity decision
CLIPS = {  # id -> (group, subdir, timeout, min_free_gib, disk_gib, continue_exits)
    "26b.c1": ("glass-seeds-0", "clip-glass-orbit", 130, 35, 22.259, [0, 3]),
    "26b.c2": ("glass-seeds-1", "clip-glass-orbit", 130, 35, None, [0, 3]),
    "26b.c3": ("glass-seeds-2", "clip-glass-orbit", 130, 35, None, [0, 3]),
    "26b.c4": ("glass-seeds-3", "clip-glass-orbit", 130, 35, None, [0, 3]),
    "26b.c5": ("glass", "clip-glass-orbit", 130, 35, None, [0, 3]),
    "26b.d3": ("glass-fog-seeds-0", "clip-glass-fog", 130, 35, 22.259, [0, 1, 3]),
    "26b.d4": ("glass-fog-seeds-1", "clip-glass-fog", 130, 35, None, [0, 1, 3]),
    "26b.d5": ("glass-fog-seeds-2", "clip-glass-fog", 130, 35, None, [0, 1, 3]),
    "26b.d6": ("glass-fog-seeds-3", "clip-glass-fog", 130, 35, None, [0, 1, 3]),
    "26b.d7": ("glass-fog", "clip-glass-fog", 130, 35, None, [0, 1, 3]),
    "35b1.c1": ("particles-seeds-0", "clip-particles", 240, 50.291, 33.341, [0, 3]),
    "35b1.c2": ("particles-seeds-1", "clip-particles", 240, 50.291, None, [0, 3]),
    "35b1.c3": ("particles", "clip-particles", 240, 42.841, None, [0, 3]),
    "42b.b1": ("decal-seeds-0", "clip-decal", 600, 46.752, 34.645, [0, 3]),
    "42b.b2": ("decal-seeds-1", "clip-decal", 600, 46.752, None, [0, 3]),
    "42b.b3": ("decal", "clip-decal", 600, 44.284, None, [0, 3])}
RESOLVES = {"26b": ["P1"], "30b": ["P5"], "27b": ["P6"], "27a1": ["P7"], "19b": ["P8"], "35b1": ["P9"],
            "45": ["P3"]}  # P3 fired by the orchestrator, 2026-12-02 (45.d)
PLACEHOLDERS = {"19.d": "P8", "19.e": "P8", "27.e2": "P7", "27.f": "P7", "35b.d": "P9"}
# the entry whose argv comes from the clip runner's plan (Amendment A1.1): id -> the case row of f16_clip_check.DECAL_CASES
DERIVED = {"42b.d": ("decal-custom", "custom", "1", ())}
FORM_V_HEAD = "set -e; python3 -I tools/run_checked.py --record {STEP} --timeout 300 -- "
FORM_V_TAIL = "; python3 -I tools/f16_collect.py {STEP} --only metal"
STALE_OLD, STALE_NEW = "3. Device (final battery", "4. Device (final battery"
PLACEHOLDER_WORDS = re.compile(r"\{(?:BIN|B|ROOT|DEBUG|STEP|CHECK|STEP of [^{}]+)\}")
RT_ON = re.compile(r"--rt(?:=| )on(?![A-Za-z0-9_-])")


# --- helpers ---------------------------------------------------------------------------------------------------------------------------
def own_procedure_hash(path):
    """46a2 B2 procedure rule, typed here: from the first `## Orchestrator procedure` line (else the first line that starts with
    `Orchestrator procedure (not yours)`) up to the next `## ` line or the f16-brief fence, lines right-stripped, joined with a newline."""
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


def load_file(brief):
    return json.loads((MANIFEST / f"{brief}.json").read_text(encoding="utf-8"))


def load_entries():
    entries = []
    for brief in RANGE_C:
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


def derived_mismatches(entries):
    """The ids of DERIVED whose argv differs from form V around the clip plan's command for the case (Amendment A1.1)."""
    by_id = {e["id"]: e for e in entries}
    wrong = []
    for entry_id, (case, denoise, seed, extra) in DERIVED.items():
        words = f16_clip_check.decal_clip_command("{BIN}", "{STEP}/" + case, denoise, seed, extra)
        expected = ["{LOCK}", "zsh", "-c", FORM_V_HEAD + " ".join(words) + FORM_V_TAIL]
        if by_id[entry_id]["argv"] != expected:
            wrong.append(entry_id)
    return wrong


def plain_variant_only(entries, registry):
    """The ids (sorted) of the f16-run entries without `variant: overflow` whose selection, needs included, holds a variant-only key."""
    found = []
    for entry in entries:
        if entry.get("type") != "f16-run" or entry.get("variant") == "overflow":
            continue
        scratch = copy.deepcopy(registry)
        names = f16_check.select(scratch, entry["only"])
        if any(fb.variant_only(scratch.keys[name], name) for name in names):
            found.append(entry["id"])
    return sorted(found)


class ManifestCTests(unittest.TestCase):
    def test_m1_per_brief_check_of_the_range_is_clean(self):
        problems, lines = fb.check_manifest(REPO, only=RANGE_C)
        self.assertEqual(problems, [])
        pattern = r"^manifest \(briefs " + re.escape(",".join(RANGE_C)) + r"\): 425 steps, 20 weight-2 gates classified; 0 problems$"
        self.assertRegex(lines[-1], pattern)

    def test_m2_files_exist_and_carry_the_procedure_hash(self):
        for brief in RANGE_C:
            path = MANIFEST / f"{brief}.json"
            self.assertTrue(path.is_file(), f"{brief}.json is missing")
            data = load_file(brief)
            self.assertEqual(data["schema"], SCHEMA, brief)
            self.assertEqual(data["brief"], brief)
            self.assertEqual(data["procedure_sha256"], own_procedure_hash(BRIEFS / f"{brief}.md"), brief)
        for brief, digest in HASHES.items():
            self.assertEqual(load_file(brief)["procedure_sha256"], digest, brief)
        for brief in NO_PROCEDURE:
            data = load_file(brief)
            self.assertEqual(data["procedure_sha256"], EMPTY_SHA256, brief)
            self.assertEqual(data["steps"], [], brief)

    def test_m3_gates_are_the_weight_two_gates_of_each_brief(self):
        union = {}
        for brief in RANGE_C:
            parsed = f16_brief.parse_text((BRIEFS / f"{brief}.md").read_text(encoding="utf-8"))
            weight2 = sorted(g["id"] for g in parsed["gates"] if g.get("weight", 2) == 2)
            gates = load_file(brief)["gates"]
            self.assertEqual(sorted(gates), weight2, brief)
            union.update(gates)
        self.assertEqual(sorted(union), sorted(GATES))
        for gate, (cls, row) in GATES.items():
            self.assertEqual(union[gate]["class"], cls, gate)
            self.assertEqual(union[gate].get("row"), row, gate)
        # closure a7 (bat2, tools/f16_closure_merge.py): G43's attribution-column steps replace the literal gate runs 17.1 / 17.2
        self.assertEqual((union["43-RUN"]["by"], union["43-APPLE9"]["by"]), ("46c.G43-43-run-a7", "46c.G43-43-apple9-a7"))

    def test_m4_controls_missing_file_and_stale_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            battery, briefs = Path(tmp) / "battery", Path(tmp) / "briefs"
            shutil.copytree(MANIFEST, battery)
            shutil.copytree(BRIEFS, briefs)
            (battery / "27.json").unlink()
            problems, lines = fb.check_manifest(REPO, manifest_dir=battery, briefs_dir=briefs, only=["26b", "27"])
            self.assertIn("27.json: no manifest file for merged brief 27", problems)
            self.assertIn(f"27: procedure sha256 {HASHES['27']}", lines)
        with tempfile.TemporaryDirectory() as tmp:
            battery, briefs = Path(tmp) / "battery", Path(tmp) / "briefs"
            shutil.copytree(MANIFEST, battery)
            shutil.copytree(BRIEFS, briefs)
            text = (briefs / "19.md").read_text(encoding="utf-8")
            self.assertEqual(text.count(STALE_OLD), 1)
            (briefs / "19.md").write_text(text.replace(STALE_OLD, STALE_NEW, 1), encoding="utf-8")
            problems, _lines = fb.check_manifest(REPO, manifest_dir=battery, briefs_dir=briefs, only=["19"])
            self.assertTrue(any(p.startswith(f"19.json: procedure_sha256 {HASHES['19']} is stale") for p in problems), problems)

    def test_m5_marker_runs_and_their_pair_steps(self):
        entries = load_entries()
        by_id = {e["id"]: e for e in entries}
        for run_id, (marker, only, variant, pair_id) in MARKER_RUNS.items():
            run, pair = by_id[run_id], by_id[pair_id]
            if marker in D4_PLAIN_MARKERS:  # closure 7c (decision D4): run and pair are superseded by MARK's F3 twins
                for entry in (run, pair):
                    self.assertEqual((entry["class"], entry["by"]),
                                     ("superseded", "46c.MARK-a7m-" + entry["id"].replace(".", "").replace("-", "")), entry["id"])
                continue
            self.assertEqual((run["class"], run["type"], run["marker"], run["required"], run["cwd"], run["out"], run["row"]),
                             ("marker", "f16-run", marker, True, "root", "own", 18), run_id)
            self.assertEqual(run["only"], only, run_id)
            self.assertEqual(run.get("variant"), variant, run_id)
            self.assertEqual((pair["class"], pair["row"], pair["type"], pair["lock"]), ("step", 18, "command", "none"), pair_id)
            self.assertEqual(pair["argv"][:2], ["zsh", "-c"], pair_id)
            self.assertEqual(len(pair["argv"]), 3, pair_id)
            for needle in ("cd {STEP of 18." + run_id + "}", "f=(**/*.pfm(.N)); (( $#f > 0 ))", "cmp $p {CHECK}/$p"):
                self.assertIn(needle, pair["argv"][2], pair_id)
            same_file = [e["id"] for e in load_file(run_id.split(".")[0])["steps"]]
            self.assertEqual(same_file.index(pair_id), same_file.index(run_id) + 1, pair_id)
        for entry in entries:
            visible = {key: value for key, value in entry.items() if key not in ("anchor", "why")}
            for name in NOT_NAMED:
                self.assertNotIn(name, json.dumps(visible), entry["id"])
        for entry_id in SUPERSEDED_IDENTITY:
            self.assertEqual(by_id[entry_id]["class"], "superseded", entry_id)
            self.assertIn("rows 4 / 7 / 11", by_id[entry_id]["by"], entry_id)

    def test_m6_resolves_clips_and_placeholders(self):
        for brief in RANGE_C:
            self.assertEqual(load_file(brief).get("resolves"), RESOLVES.get(brief), brief)
        entries = load_entries()
        clips = {e["id"]: e for e in entries if e.get("type") == "clip"}
        self.assertEqual(sorted(clips), sorted(CLIPS))
        for entry_id, (group, subdir, timeout, free, disk, exits) in CLIPS.items():
            clip = clips[entry_id]
            self.assertEqual((clip["row"], clip["phase"], clip["group"], clip["subdir"], clip["timeout"], clip["min_free_gib"]),
                             (18, "pre", group, subdir, timeout, free), entry_id)
            self.assertEqual(clip.get("disk_gib"), disk, entry_id)
            self.assertEqual(clip["continue_exits"], exits, entry_id)
        by_id = {e["id"]: e for e in entries}
        for entry_id, pending in PLACEHOLDERS.items():
            self.assertEqual(by_id[entry_id]["class"], "none", entry_id)
            self.assertIn(pending, by_id[entry_id]["why"], entry_id)

    def test_m7_decal_leaks_command(self):
        entry = next(e for e in load_entries() if e["id"] == "38b1.h6")
        run = decal_check.RIGS["footprint"]["runs"][0]
        expected = ["{LOCK}", "leaks", "--atExit", "--", *decal_check.build_command("{BIN}", "{STEP}", run)]
        self.assertEqual(entry["argv"], expected)

    def test_m8_command_forms(self):
        entries = load_entries()
        by_id = {e["id"]: e for e in entries}
        # closure a7 (bat2): 43.g1 / 43.g2 (newest run-* folder, zsh -c, lock self) are superseded by G43's steps over 43.run-a7's folder
        self.assertEqual([(by_id[i]["class"], by_id[i]["by"]) for i in ("43.g1", "43.g2", "43.g3")],
                         [("superseded", "46c.G43-43-page-a7"), ("superseded", "46c.G43-43-addendum-a7"), ("superseded", "46c.G43-43-g3-a7")])
        for entry in commands(entries):
            words = shell_words(entry["argv"])
            self.assertEqual("lock" in entry, words is not None, entry["id"])
            if entry.get("env", {}).get("MTL_SHADER_VALIDATION") == "1":   # decision D1: both flags, RT allowed
                for flag in ("--no-pipeline-archive", "--pipeline-sync"):
                    self.assertRegex(" ".join(entry["argv"]), rf"(^|\s){flag}(\s|$)", entry["id"])
            if words is None:
                continue
            text = words[2]
            self.assertEqual(len(words), 3, entry["id"])
            self.assertNotRegex(PLACEHOLDER_WORDS.sub("", text), r"[{}]", entry["id"])
            if "tools/f16_collect.py" in text:
                self.assertEqual(entry["argv"][0], "{LOCK}", entry["id"])
                self.assertEqual(entry["lock"], "gpu_lock", entry["id"])
                self.assertIn("python3 -I tools/run_checked.py --record {STEP} ", text, entry["id"])
                self.assertIn("^PASS: ", entry["expect_regex"], entry["id"])
                self.assertIn("^collected: nothing$", entry["expect_regex"], entry["id"])
        for entry in entries:
            if entry["class"] != "marker":
                self.assertNotIn("debug", entry, entry["id"])
        self.assertEqual(by_id["35b.g"]["argv"][1], "{DEBUG}/phosphor")
        self.assertEqual(by_id["19b.c1"]["argv"], ["python3", "-I", "tools/f16_vc_assets.py", "--module", "19"])
        self.assertEqual(by_id["19b.c1"]["phase"], "pre")
        self.assertIn("{STEP of 22.19b.c11.api}/lit-shadow-alpha1@rt@overflow/report.json", by_id["19b.c12"]["argv"])

    def test_every_tool_a_step_starts_exists(self):
        for path in sorted(MANIFEST.glob("*.json")):
            for entry in json.loads(path.read_text(encoding="utf-8")).get("steps", []):
                started = [*entry.get("argv", []), *entry.get("run", {}).get("argv", []), entry.get("check", {}).get("process_set", "")]
                tools = re.findall(r"(?<![\w/.-])tools/[\w./-]*\w", " ".join(started))
                self.assertEqual([tool for tool in tools if not (REPO / tool).exists()], [], entry["id"])

    def test_m9_derived_argv_and_variant_only_keys(self):
        self.assertEqual([case for case in f16_clip_check.DECAL_CASES if case[0] == "decal-custom"], [DERIVED["42b.d"]])
        entries = load_entries()
        self.assertEqual(derived_mismatches(entries), [])
        mutated = copy.deepcopy(entries)
        target = next(e for e in mutated if e["id"] == "42b.d")
        target["argv"][3] = target["argv"][3].replace("--lighting restir", "--lighting clustered", 1)
        self.assertEqual(derived_mismatches(mutated), ["42b.d"])
        registry = f16_check.load_registry()
        self.assertEqual(plain_variant_only(entries, registry), [])
        mutated = copy.deepcopy(entries)
        next(e for e in mutated if e["id"] == "19b.c5")["only"] = ["lit-grid-half@ovf"]
        self.assertEqual(plain_variant_only(mutated, registry), ["19b.c5"])


if __name__ == "__main__":
    unittest.main()
