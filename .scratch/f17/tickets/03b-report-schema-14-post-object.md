```json plan-ticket
{
 "id": "03b",
 "title": "Contract: report schema 14 with one post object; every pin of schema 13 moved",
 "epic": "F17.0",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "04",
   "why": "the post object reports the fields of PostSettings with their units and defaults"
  },
  {
   "id": "02",
   "why": "03b.cmake registers its test through the helper f17_add_doctest that ticket 02 adds"
  },
  {
   "id": "03a",
   "why": "fillF17ReportState reads the F17 fields of LaunchOptions and the name functions of launch_options_f17.h"
  }
 ],
 "needs": [],
 "decisions": [
  "D14"
 ],
 "lane": "foundation",
 "owns": [
  "src/diagnostics/bench_report.h",
  "src/diagnostics/bench_report.cpp",
  "src/diagnostics/f17_report_state.h",
  "tests/test_f16_options.cpp",
  "tests/test_f16_report.cpp",
  "tests/test_bench_report.cpp",
  "tests/f17/test_f17_report.cpp",
  "tests/f17/03b.cmake"
 ],
 "anchors": [
  {
   "file": "src/diagnostics/bench_report.h",
   "find": "constexpr u32 BENCH_REPORT_SCHEMA_VERSION = 13;",
   "why": "the schema number: 13 becomes 14 here"
  },
  {
   "file": "src/diagnostics/bench_report.h",
   "find": "std::string denoisedFixtureJson",
   "why": "the new member `PostReport post;` of BenchReport goes directly before this member"
  },
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "decalsToJson(r.decals) +",
   "why": "postToJson(r.post) is concatenated directly after the decals object"
  },
  {
   "file": "tests/test_f16_options.cpp",
   "find": "CHECK(BENCH_REPORT_SCHEMA_VERSION == 13);",
   "why": "pin 1 of 5 (case \"F16 03: the report schema is 13\")"
  },
  {
   "file": "tests/test_f16_report.cpp",
   "find": "CHECK(BENCH_REPORT_SCHEMA_VERSION == 13);",
   "why": "pin 2 of 5 (case \"F16 03 report: schema 13 objects carry exactly the keys ...\")"
  },
  {
   "file": "tests/test_f16_report.cpp",
   "find": "CHECK(doc.at(\"schema_version\") == 13);",
   "why": "pin 3 of 5, same case"
  },
  {
   "file": "tests/test_bench_report.cpp",
   "find": "CHECK(BENCH_REPORT_SCHEMA_VERSION == 13);",
   "why": "pin 4 of 5 (case \"F15 bench report: schema 12 carries the materials support section only when present\")"
  },
  {
   "file": "tests/test_bench_report.cpp",
   "find": "CHECK(document.at(\"schema_version\") == 13);",
   "why": "pin 5 of 5, same case"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "fillF16ReportState(options_, facts, report);",
   "why": "where the engine fills the report state; the F17 call next to it is added by ticket 07b (read only here)"
  }
 ],
 "tests": [
  {
   "id": "F17 03b: the report schema is 14",
   "level": "L1",
   "mutant": "leave BENCH_REPORT_SCHEMA_VERSION at 13: the case fails on 13 == 14"
  },
  {
   "id": "F17 03b: the post object carries exactly the keys of the table",
   "level": "L1",
   "mutant": "drop the key pre_exposed from postToJson: the top-level key set of post lacks pre_exposed"
  },
  {
   "id": "F17 03b: defaults report every effect off",
   "level": "L1",
   "mutant": "write bloom.levels from motionBlur.samples: bloom.levels reads 12 instead of 6"
  },
  {
   "id": "F17 03b: each option reaches its field in its unit",
   "level": "L1",
   "mutant": "report sensor_height_mm without multiplying by 1000: 0.036 instead of 36"
  },
  {
   "id": "F17 03b: the object is absent unless present",
   "level": "L1",
   "mutant": "emit the object when present is false: the report of a default BenchReport contains the key post"
  },
  {
   "id": "F17 03b: runtime fields are written as given",
   "level": "L1",
   "mutant": "serialise passes from referenceSamples: a report with passes = 3 shows 0"
  }
 ],
 "gates": [],
 "state": "merged"
}
```

## Objective
The report JSON is schema 14 and can carry one `post` object that states the chain mode, the fixture and reference modes, each
effect's request and main parameters, and the number of F17 passes; every test that named schema 13 names 14.

## Contracts
Decision D14 (status `owner`, default implemented: schema 13 → 14 with one `post` object; hence `needs: owner`, rule R6).
Rule R1: the settings carry the two file paths and no `lutEnabled` / `lutSize`; the report follows them.

### A. Schema number and its pins
`src/diagnostics/bench_report.h`: `BENCH_REPORT_SCHEMA_VERSION` becomes 14 (anchor), and its trailing comment gains a new
head: `// 14: F17 \`post\` object (13: F16 …` followed by the rest of today's comment unchanged. The tests that hold the literal 13 were
found with `rg -n "schema_version|BENCH_REPORT_SCHEMA_VERSION" tests` on the tree of 2026-12-02: five assertions in three files
(the five anchors of this ticket whose `why` starts with "pin"; open item E8: `map.md` says "four tests", which is wrong). In each, the literal `13` becomes `14` and nothing else
changes; the names of the three test cases keep their wording (`"F16 03: the report schema is 13"` and the two others), because
a case name is an identifier that the F16 records cite, and a comment `// F17 ticket 03b: schema 14 since F17` is added above
each changed assertion. The other uses in `tests/test_bench_report.cpp` and `tests/test_launch_options.cpp` compare with
`BENCH_REPORT_SCHEMA_VERSION` itself and need no edit. No Python or shell file under `tools/` compares the number for equality
(`rg -n "schema_version" tools` shows only `< 9`, `< 10` and `>= 2` checks and one test fixture dictionary in
`tools/test_f16_band.py` that no code compares), so no tool changes.

One pin exists outside the unit tests and is NOT moved by this ticket: the F16 device gate `03-REPORT` (brief
`.scratch/f16/briefs/03.md`, mapped to battery row 21 by `tools/f16_battery/03.json`) runs
`jq -e '.schema_version == 13 and …'` on a report of the application. It is a frozen F16 battery record, a runner artefact
that an engine ticket may not own. From this ticket on that gate fails on the number alone; the regression ticket of the
phase (ticket 94) must run it with the number replaced or list it as an expected, explained difference.

### B. `PostReport` (in `src/diagnostics/bench_report.h`, before `struct BenchReport`)
```
struct PostReport {
    bool        present = false;          // emitted only when set
    std::string chain = "explicit";       // "explicit" | "fused"
    std::string fixture = "none";         // requested --post-fixture word
    std::string scene;                    // the name of --post-scene, empty = none
    bool        fixturePresent = false;   // runtime: the pass "Post fixture" exists
    std::string reference = "none";       // "none" | "lens" | "shutter"
    u32         referenceSamples = 0;
    u32         passes = 0;               // runtime: passes DECLARED in the frame graph whose name starts with "Post " (culled ones included; ticket 07b)
    bool        preExposed = false;       // runtime: the chain ran on pre-exposed radiance in the last compiled graph
    bool        bloomRequested = false, bloomPresent = false;
    float       bloomStrength = 0.04f;  u32 bloomLevels = 6;  float bloomDirtIntensity = 0;
    std::string bloomDirt;                // the path of --bloom-dirt as given, empty = none
    bool        dofRequested = false, dofPresent = false;
    float       dofMaxRadiusPx = 32;
    bool        motionBlurRequested = false, motionBlurPresent = false;
    float       motionBlurShutter = 0.5f, motionBlurMaxRadiusPx = 32;  u32 motionBlurSamples = 12;
    bool        displayPresent = false;
    std::string gradeLut;                 // the path of --grade-lut as given, empty = no look table
    float       evMin = -12, evMax = 12;
    float       chromaticAberration = 0, vignette = 0, grain = 0;  u32 grainSeed = 0;
    float       fovYDegrees = 60, sensorHeightMm = 24, fNumber = 2.8f, focusDistanceM = 3;
    u32         blades = 0;  float bladeRotationDegrees = 0;
    std::string debugView = "none";       // the word of --debug-post-view; "bloom-level:<n>" with its level
    std::string debugCorrupt;             // the name of --debug-post-corrupt, empty = none
};
```
`BenchReport` gets the member `PostReport post; // F17 (schema 14), emitted only when present` directly before
`denoisedFixtureJson` (anchor). The fields marked "runtime" stay at their defaults in this ticket; ticket 07b fills them.

### C. JSON (`postToJson` in `src/diagnostics/bench_report.cpp`, a static function next to `decalsToJson`)
Returns the empty string when `present` is false; otherwise `",\n  \"post\": {…}"` with exactly these keys:
The contract is the SET of keys of each object and their values. `postToJson` writes them in the order of the row, but that
order is not part of the contract and no test checks it: every reader parses the JSON (the test does so with
`nlohmann::json`, whose object is a sorted map), and no tool compares report text.

| object | keys → field |
|---|---|
| `post` | `present` (true), `chain`, `fixture`, `fixture_present`, `scene`, `reference`, `reference_samples`, `passes`, `pre_exposed`, `bloom`, `dof`, `motion_blur`, `display`, `lens`, `debug_view`, `debug_corrupt` |
| `post.bloom` | `requested` ← `bloomRequested`, `present` ← `bloomPresent`, `strength`, `levels`, `dirt` ← `bloomDirt`, `dirt_intensity` |
| `post.dof` | `requested`, `present`, `max_radius_px` |
| `post.motion_blur` | `requested`, `present`, `shutter`, `max_radius_px`, `samples` |
| `post.display` | `present` ← `displayPresent`, `grade_lut` ← `gradeLut` (a string: the path, empty without a table), `ev_min`, `ev_max`, `chromatic_aberration`, `vignette`, `grain`, `grain_seed` |
| `post.lens` | `fov_y_degrees`, `sensor_height_mm`, `f_number`, `focus_distance_m`, `blades`, `blade_rotation_degrees` |

Booleans through the existing `jsonBool`, strings through `jsonStr`, unsigned integers through `jsonNum`, `float` values
through `std::to_string(v)` (six decimals; the tests parse the JSON and compare numbers with a tolerance of 1e-4). The key
`post` is top-level; the existing boolean `rendering.post` is another key and is not touched. In `reportToJson` the call
`postToJson(r.post) +` is added directly after `decalsToJson(r.decals) +` (anchor), so a report without the object is
byte-identical to today's except for the schema number.

### D. `fillF17ReportState` (`src/diagnostics/f17_report_state.h`, header-only, `inline`, `namespace phosphor`)
The header starts `#pragma once` and includes exactly, in this order: `"core/launch_options.h"`, `"core/launch_options_f17.h"`,
`"core/types.h"`, `"diagnostics/bench_report.h"`, `<string>` (model: `src/diagnostics/f16_report_state.h`). The include of
`core/launch_options_f17.h` is required: today only `src/core/launch_options.cpp` and two F17 tests include it, and the four
name/focus functions below are defined there (header-only, all `inline`, portable).
`void fillF17ReportState(const LaunchOptions& o, PostReport& out)` sets `present = true` and the requested state:
`chain` = "fused" when `o.postSettings.fused`, else "explicit"; `fixture` = `f17FixtureName(o.postFixture)`; `scene` = `o.postScene`; `reference` =
`f17ReferenceName(o.postReference)`; `referenceSamples` = `o.postReferenceSamples`. The members of `PostSettings`
(`src/renderer/post/post_settings.h`, ticket 04, merged), written `field ← member`:
`bloomRequested` ← `bloom.enabled`, `bloomStrength` ← `bloom.strength`, `bloomLevels` ← `bloom.levels`, `bloomDirt` ←
`bloom.dirtPath`, `bloomDirtIntensity` ← `bloom.dirtIntensity`; `dofRequested` ← `dof.enabled`, `dofMaxRadiusPx` ←
`dof.maxRadiusPx`; `motionBlurRequested` ← `motionBlur.enabled`, `motionBlurShutter` ← `motionBlur.shutterFraction`,
`motionBlurMaxRadiusPx` ← `motionBlur.maxRadiusPx`, `motionBlurSamples` ← `motionBlur.samples`;
`gradeLut` ← `grade.lutPath`, `evMin` ← `grade.evMin`, `evMax` ← `grade.evMax` (the size of the table is read from
the file by the display-operator stage and is not in the report);
`chromaticAberration` ← `lensEffects.chromaticStrength`, `vignette` ← `lensEffects.vignetteStrength`, `grain` ←
`lensEffects.grainStrength`, `grainSeed` ← `lensEffects.grainSeed` (every member above and every `lens.` member below is read through `o.postSettings.`);
`fovYDegrees` = `o.fovYDegrees`;
`sensorHeightMm` = `lens.sensorHeight * 1000`; `fNumber` ← `lens.fNumber`; `focusDistanceM` = `lens.focusDistance` (with
`--lens-focus-script` the start distance: `f17FocusDistanceAtFrame(o, 0)`); `blades` =
`lens.bladeCount`; `bladeRotationDegrees` = `lens.bladeRotation * 180 / 3.14159265358979323846f`; `debugView` =
`f17DebugViewName(o.debugPostView)`, with `":" + std::to_string(o.debugPostViewLevel)` appended when the view is `BloomLevel`
(`PostDebugView::BloomLevel`, name `"bloom-level"`; the function returns `const char*`, so write
`std::string(f17DebugViewName(o.debugPostView)) + ":" + std::to_string(o.debugPostViewLevel)`);
`debugCorrupt` = `o.debugPostCorrupt`. It leaves the six runtime fields untouched. The engine call is added by ticket 07b: until
then a report of the application has no `post` object.

## Steps
### Step 1 — Stubs and tests (red)
- **Do:** Write `tests/f17/03b.cmake` (one line: `f17_add_doctest(03b test_f17_report.cpp)`, the helper of ticket 02; it
  registers the ctest `f17_03b_doctest`). Add the stubs so that the test file builds: `struct PostReport` and the member
  `BenchReport::post` exactly as in section B (data only), and `src/diagnostics/f17_report_state.h` with
  `fillF17ReportState` as an empty function (it sets nothing, not even `present`). `postToJson` and the schema number are
  NOT written yet. Write `tests/f17/test_f17_report.cpp` with the six cases. A helper parses an argv with the real `parseLaunchOptions`
  (bench count 8), builds a `BenchReport`, calls `fillF17ReportState(o, report.post)` and parses `reportToJson(report)` with
  `nlohmann::json`. Case contents:
  1. `BENCH_REPORT_SCHEMA_VERSION == 14`, and the parsed document of a default `BenchReport` has `schema_version` 14.
  2. For the empty argv: the key set of `post` and of each of its five objects equals the row of table C, typed in the test as
     literal lists.
  3. For the empty argv: `chain` "explicit", `fixture` "none", `fixture_present` false, `reference` "none",
     `reference_samples` 0, `passes` 0, `pre_exposed` false; `bloom` = requested false, present false, strength 0.04, levels 6,
     dirt "", dirt_intensity 0; `dof` = false, false, 32; `motion_blur` = false, false, 0.5, 32, 12; `display` = false, "",
     −12, 12, 0, 0, 0, 0; `scene` ""; `lens` = 60, 24, 2.8, 3, 0, 0; `debug_view` "none"; `debug_corrupt` "". These are the defaults of the
     table of ticket 04 and of the option table of `conventions.md`, in the report's units.
  4. For the argv `--bloom on --bloom-strength 0.1 --bloom-levels 4 --dof on --dof-max-radius 16 --motion-blur on
     --motion-blur-shutter 0.25 --motion-blur-samples 8 --grade-lut look.cube --vignette 0.5 --chromatic-aberration 0.25
     --grain 0.125 --grain-seed 7 --post-chain fused --post-fixture edge --fov-y 45 --lens-f-number 4 --lens-focus-distance 5
     --lens-blades 6 --lens-blade-rotation 30 --lens-sensor-height 36 --debug-post-view bloom-level:2`: `chain` "fused",
     `fixture` "edge", `bloom` = true, false, 0.1, 4, "", 0; `dof` = true, false, 16; `motion_blur` = true, false, 0.25, 32,
     8; `display` = false, "look.cube", −12, 12, 0.25, 0.5, 0.125, 7; `lens` = 45, 36, 4, 5, 6, 30; `debug_view` "bloom-level:2".
  5. A default `BenchReport` (no fill): the document has no key `post` and is valid JSON; after the fill (options of the empty
     argv) it has the key; after setting `report.post.present = false` again it has none.
  6. After the fill with the options of the empty argv, set `passes = 3`, `preExposed = true`, `fixturePresent = true`, `bloomPresent = true`,
     `dofPresent = true`, `motionBlurPresent = true`, `displayPresent = true`: the document shows 3 and the six `true` values in
     their keys (`pre_exposed`, `fixture_present`, `bloom.present`, `dof.present`, `motion_blur.present`, `display.present`).
  Case 4 holds three argvs, each parsed on its own into its own `LaunchOptions` and its own `BenchReport` (the second and third
  do not extend the first: `--post-scene` with the first argv's `--post-fixture edge` is refused). The second:
  `--bench 2 --post-scene dof-pane --post --bloom on --bloom-dirt dirt.png --lens-focus-script
  2:6:5 --fixed-timestep --frames 8` → `scene` "dof-pane", `bloom.dirt` "dirt.png", `lens.focus_distance_m` 2.
  The third: `--post-reference lens:4 --fixed-timestep --warmup 0 --frames 8` → `reference` "lens", `reference_samples` 4
  (the merged 03a case "reference lens" in `tests/f17/test_f17_options.cpp` parses this exact argv and checks
  `PostReference::Lens` and 4). It is the only argv with a non-default reference: it fails when `reference` is always
  "none" ("none" instead of "lens") or `referenceSamples` is not copied or comes from `passes` (0 instead of 4).
- **Red:** `{TESTS} -tc="F17 03b:*"` builds and reports `test cases: 6 | 0 passed | 6 failed` (red by value: the schema
  number is still 13; a report never holds the key `post`, because nothing emits it and the stub fill does not set
  `present`, so cases 2 to 6 fail at their first `REQUIRE` on that key). Here and in every step the numbers of doctest's
  summary line are compared, not its spacing: doctest pads each count to a width set by the larger of the case and assertion
  counts (`build/_deps/doctest-src/doctest/doctest.h`, `std::setw(totwidth)` / `passwidth` / `failwidth` in the summary) and
  appends `| <k> skipped`, where `<k>` is the number of cases outside the filter.
- **Green:** the red run above, recorded before step 2; after step 3, `{TESTS} -tc="F17 03b:*"` reports
  `test cases: 6 | 6 passed`.
- **Stop if:** an argv of case 4 is refused by `parseLaunchOptions` (report the message; ticket 03a owns the table); or a
  case passes against the stubs (case 5 must `REQUIRE` the key after the fill before it checks its absence).

### Step 2 — Schema 14 and the five pins
- **Do:** Change the constant (anchor) and the five assertions of section A, each with its comment line.
- **Red:** with the constant at 14 and the pins untouched, `{TESTS} -tc="F16 03*"` reports `test cases: 34 | 32 passed |
  2 failed` (the cases `"F16 03: the report schema is 13"`, 1 failed assertion, and `"F16 03 report: schema 13 objects carry
  exactly the keys …"`, 2 failed assertions; the filter also matches the other 32 cases of `tests/test_f16_options.cpp`,
  `tests/test_f16_report.cpp` and `tests/test_f16_support_table.cpp`, which stay green) and `{TESTS} -tc="F15 bench report*"`
  reports `test cases: 1 | 0 passed | 1 failed` (2 failed assertions, lines `== 13`). The case counts come from
  `python3 -I -c "import re,pathlib; fs=[p for p in pathlib.Path('tests').rglob('*') if p.suffix in ('.cpp','.h','.hpp')]; print(*[len([m for p in fs for m in re.findall(r'TEST_CASE\(\s*\"(' + k + r'[^\"]*)\"', p.read_text(errors='ignore'), re.I)]) for k in ('f16 03', 'f15 bench report')])"`
  → `34 1` (run 2026-12-20; case-insensitive, as doctest's `-tc` filter is by default); the failed ones from
  `rg -n "== 13\)" tests` → the five pins plus `CAPTURE_SIGNAL_OPAQUE == 13` and `TF_PARTICLE_DRAW_RANGE == 13`, which
  are not schema numbers.
- **Green:** `{TESTS} -tc="F16 03*"` reports `test cases: 34 | 34 passed | 0 failed` and `{TESTS} -tc="F15 bench report*"`
  reports `test cases: 1 | 1 passed | 0 failed`.
- **Stop if:** after the five edits another existing case still fails on the schema number: a sixth pin exists that the search
  of section A did not find (report its file and line; do not edit a file outside `owns`).

### Step 3 — The object and the fill function
- **Do:** Write `postToJson` and its call (section C) and the body of `fillF17ReportState` (section D).
- **Green:** `{TESTS} -tc="F17 03b:*"` → 6 passed; the whole `{TESTS}` run → 0 failed; `{SYNTAX}` → exit 0.
- **Stop if:** a case of `tests/test_launch_options.cpp` that compares report text fails (the report without `post` is no longer
  byte-identical to the previous one apart from the number); or the whole `{TESTS}` run has a failing case outside the
  three filters of this ticket (report its name and message; do not edit a file outside `owns`).

## Done when
ctest `f17_03b_doctest` passes (`{TESTS} -tc="F17 03b:*"` → 6 passed) and the whole `{TESTS}` → 0 failed (writer, L1);
`{SYNTAX}` → exit 0. Nothing runs on the device. Ticket 94 handles the F16 gate `03-REPORT` (section A).

## Out of scope
Calling `fillF17ReportState` from the engine and filling the runtime fields (ticket 07b). Runner code that reads the object
(the runner tickets). Per-effect measurements beyond the listed parameters (each effect's own tickets add nothing to this
object: a need for a new key is reported, not added locally).

## Cold-read answer key
- Files touched: the eight files of `owns`.
- Where the schema number is pinned: five assertions in `tests/test_f16_options.cpp` (1), `tests/test_f16_report.cpp` (2) and
  `tests/test_bench_report.cpp` (2); all five become 14, the case names stay.
- First red test: `F17 03b: the report schema is 14` (by value: the constant is still 13).
- Who fills the runtime fields and calls the fill function in the engine: ticket 07b.
- Command that proves the ticket is written: ctest `f17_03b_doctest` (`{TESTS} -tc="F17 03b:*"` reporting 6 passed), then
  the whole `{TESTS}`.
- Stops: case 4's argv refused; a sixth pin; a report-text comparison of `tests/test_launch_options.cpp` failing.
