```json plan-ticket
{
 "id": "03a",
 "title": "Contract: every pass name, capture signal, closed list and command-line option of F17, frozen at once",
 "epic": "F17.0",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "04",
   "why": "the parser stores every effect value into the fields of PostSettings (the two file paths included) and calls validatePostSettings, anyEffect and lensFocalLength of post_settings.h"
  },
  {
   "id": "02",
   "why": "its two test files are registered through tests/f17/03a.cmake with the helper f17_add_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D10",
  "D14",
  "D15",
  "D20"
 ],
 "lane": "foundation",
 "owns": [
  "src/renderer/f17_names.h",
  "src/core/launch_options_f17.h",
  "src/core/launch_options.h",
  "src/core/launch_options.cpp",
  "tests/f17/test_f17_names.cpp",
  "tests/f17/test_f17_options.cpp",
  "tests/f17/03a.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/f16_names.h",
   "find": "inline constexpr std::array<std::string_view, 15> kPassNames{",
   "why": "the F16 pass-name table whose form (array, uniqueness static_assert) f17_names.h copies"
  },
  {
   "file": "src/core/launch_options.h",
   "find": "#include \"renderer/gpu_types.h\"",
   "why": "the two new includes go directly after this line"
  },
  {
   "file": "src/core/launch_options.h",
   "find": "// F16 options (ticket 03) end",
   "why": "the F17 field block of LaunchOptions goes directly after this line"
  },
  {
   "file": "src/core/launch_options.h",
   "find": "//                      memory-stress and transient-only tests cannot use RT.",
   "why": "last option line of the help comment: the F17 help lines go directly after it"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "#include \"core/launch_options_f16.h\"",
   "why": "the include of the F17 parser header goes directly after this line"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "else if(const auto f16Signal=f16CaptureSignalId(*v))out.captureLinearSignal=*f16Signal;",
   "why": "hook 1: the F17 capture-signal names are tried directly after the F16 names"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "error = \"unknown option \" + std::string(arg);",
   "why": "hook 2: the F17 parser is tried after the F16 parser, before this error"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "|| !out.denoisedFixture.empty())out.post=true;",
   "why": "hook 3: applyF17Implications(out) goes directly before this statement, so that the next lines turn the visibility path on"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "if (!validateF16Options(out, error)) return false;",
   "why": "hook 4: validateF17Options(out, error) goes directly after this line"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "auto needFloat",
   "why": "the launcher's reader of a finite decimal number, wrapped by F17ArgReader::number"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "{error=\"--material-scenario requires --bench 2 and exclusive scene fixture\";return false;}",
   "why": "the existing rule for a named scenario of bench 2 (0-based index 1), whose form the --post-scene refusal copies (read only)"
  },
  {
   "file": "src/testbench/scene_viewer.cpp",
   "find": "constexpr float fovY = glm::radians(60.0f);",
   "why": "the corpus rig frames with its own 60 degree constant: the reason --fov-y is refused with --corpus-rig (read only)"
  }
 ],
 "tests": [
  {
   "id": "F17 03a: pass names are unique, start with Post and contain every name of the list",
   "level": "L1",
   "mutant": "write kBloomDown[3] as \"Bloom down 3\": the prefix check fails for that name and the list check reports \"Post bloom down 3\" missing"
  },
  {
   "id": "F17 03a: capture signals 21-28 by name and id",
   "level": "L1",
   "mutant": "swap the names of ids 22 and 23 in kCaptureSignals: f17CaptureSignalId(\"post-dof\") returns 23 instead of 22"
  },
  {
   "id": "F17 03a: the signal before an effect skips the stages that are off",
   "level": "L1",
   "mutant": "ignore motionBlur.enabled in f17CaptureSignalBefore: for bloom with DoF, motion blur and bloom on it returns 22 instead of 23"
  },
  {
   "id": "F17 03a: fixture, reference, debug-view and scene words map to their values",
   "level": "L1",
   "mutant": "swap the values of Edge and FocusChart in PostFixture (Edge = 3, FocusChart = 2; ImpulseSweep stays 6, so the static_assert of kFixtureNames still holds and the mutant builds): static_cast<u32>(PostFixture::Edge) == 2 fails with 3"
  },
  {
   "id": "F17 03a: corruption names are the closed list and an unknown name is refused by name",
   "level": "L1",
   "mutant": "accept every well-formed name in parseF17Option: {--bloom, on, --debug-post-corrupt, bloom-phaze} parses (row 34 skips a name that findCorruption does not know) instead of failing with a message that holds bloom-phaze"
  },
  {
   "id": "F17 03a: the focus script is linear in frames and holds its end",
   "level": "L1",
   "mutant": "divide by frames instead of frames - 1: frame 4 of the script 2:6:5 gives 5.2 m instead of 6 m"
  },
  {
   "id": "F17 03a: every option of the table is accepted and stored",
   "level": "L1",
   "mutant": "store --lens-sensor-height without dividing by 1000: the row {--lens-sensor-height, 36} stores 36 instead of 0.036"
  },
  {
   "id": "F17 03a: every range of the table is refused with the option name",
   "level": "L1",
   "mutant": "accept --lens-blades 2 in parseF17Option: the safety net validatePostSettings still refuses the argv, with \"lens.bladeCount out of range\", so parse stays false and the row {--lens-blades, 2} fails on the check that the message contains --lens-blades"
  },
  {
   "id": "F17 03a: an option that turns something on implies post and the visibility path",
   "level": "L1",
   "mutant": "remove the hook line applyF17Implications(out): after {--bloom, on} out.post is false"
  },
  {
   "id": "F17 03a: defaults mean no effect",
   "level": "L1",
   "mutant": "default postFixture to PostFixture::Impulse: parsing an empty argv leaves postFixture != None and out.post true"
  },
  {
   "id": "F17 03a: combinations are refused with every option of the row",
   "level": "L1",
   "mutant": "delete the row --post-reference with --upscaler temporal from validateF17Options: that argv parses"
  },
  {
   "id": "F17 03a: a capture signal or a corruption whose stage is off is refused",
   "level": "L1",
   "mutant": "delete the motion-blur row of the capture refusals: {C, --capture-linear-signal, post-blur-tiles} without --motion-blur on parses and stores 27"
  },
  {
   "id": "F17 03a: every option is in the help block",
   "level": "L1",
   "mutant": "delete the --grain-seed line from the help comment of launch_options.h: the case fails for --grain-seed"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
After this ticket every pass name, capture signal, fixture, scene and corruption name and every command-line option of F17
exists, parses into fields that later tickets only read, and is refused outside its range; nothing renders differently yet.

## Contracts
Decisions: D14 (status `owner`; default implemented: every effect off, each effect has its own option, an option that turns
something on implies `--post`), D10 as amended (no camera-only motion option exists), D15 (a tier-A fixture has only its numpy
reference, so `--post-fixture` and `--post-reference` exclude each other), D20 (named scenes). Conventions
(`.scratch/f17/conventions.md`): the option table, the pass-name list, the capture ids and rules R1, R3, R5, R6.

Rule R6: the F17 parser is header-only (`src/core/launch_options_f17.h`, `inline` functions). This ticket adds no `.cpp` and
does not touch the root `CMakeLists.txt`.

Choices made by this ticket (proposals until the grilling ticket P04 confirms them; a change reopens only this ticket):
the eight capture names and the four `post-before-…` words of section A; `<n>` of `--post-reference` in 2…1024; `--frames` a
multiple of `<n>`; `--post-reference` never runs with `--settled-reference` (refused by the existing rule of the settled
reference or by row 12, no row of its own); the two foundation corruption names
`identity-offset` and `fixture-shift`; a corruption or a capture signal whose stage is off is refused; `--post-scene` needs
`--bench 2`; the frame rule of `--lens-focus-script`.

### A. `src/renderer/f17_names.h` (portable, C++ only, header-only)
Includes `core/types.h`, `<array>`, `<string_view>`. Follows the form of the first anchor.

- In `namespace phosphor`:
  - `enum class PostFixture : u8 { None = 0, Impulse = 1, Edge = 2, FocusChart = 3, MotionBars = 4, GamutChart = 5, ImpulseSweep = 6 };`
    The values 1…6 are the fixture ids the kernel of ticket 08a switches on.
  - `enum class PostReference : u8 { None = 0, Lens = 1, Shutter = 2 };`
  - `enum class PostDebugView : u8 { None = 0, Coc = 1, DofNear = 2, DofFar = 3, BlurVector = 4, BlurTiles = 5, BloomLevel = 6 };`
- In `namespace phosphor::f17`, word tables indexed by the enum value:
  `kFixtureNames` = `none`, `impulse`, `edge`, `focus-chart`, `motion-bars`, `gamut-chart`, `impulse-sweep` (7);
  `kReferenceNames` = `none`, `lens`, `shutter` (3);
  `kDebugViewNames` = `none`, `coc`, `dof-near`, `dof-far`, `blur-vector`, `blur-tiles`, `bloom-level` (7); each table is
  followed by a `static_assert` that its size is the last enum value + 1 (for example
  `static_assert(kFixtureNames.size() == static_cast<size_t>(PostFixture::ImpulseSweep) + 1);`), so the Step 2 stop is a
  compile error.
- In `namespace phosphor::f17::pass`, `inline constexpr std::string_view` constants, name → value:
  `kFixture` "Post fixture", `kPreExposure` "Post pre-exposure", `kCoc` "Post CoC", `kDofPrefilter` "Post DoF prefilter",
  `kDofNearTiles` "Post DoF near tiles", `kDofGather` "Post DoF gather", `kDofComposite` "Post DoF composite",
  `kBlurVector` "Post blur vector", `kBlurTileMax` "Post blur tile max", `kBlurNeighbourMax` "Post blur neighbour max",
  `kMotionBlur` "Post motion blur", `kBloomComposite` "Post bloom composite",
  `kChromaticAberration` "Post chromatic aberration", `kVignette` "Post vignette", `kGrade` "Post grade",
  `kFusedDisplay` "Post fused display", `kDebugView` "Post debug view"; and two arrays
  `inline constexpr std::array<std::string_view, 8> kBloomDown` and `kBloomUp` whose element `n` is the literal
  "Post bloom down n" and "Post bloom up n" for n = 0, 1, 2, 3, 4, 5, 6, 7 (sixteen literals written out).
- In `namespace phosphor::f17`: `inline constexpr std::array<std::string_view, 33> kPassNames` listing the seventeen scalars in
  the order above (the eight `kBloomDown` then the eight `kBloomUp` between `kMotionBlur` and `kBloomComposite`), and a
  `static_assert` that the names are unique and non-empty (same helper form as `f16_names.h`). The count 33 was computed by
  `python3 -I -c "n=['Post fixture','Post pre-exposure','Post CoC','Post DoF prefilter','Post DoF near tiles','Post DoF gather','Post DoF composite','Post blur vector','Post blur tile max','Post blur neighbour max','Post motion blur']+['Post bloom down %d'%i for i in range(8)]+['Post bloom up %d'%i for i in range(8)]+['Post bloom composite','Post chromatic aberration','Post vignette','Post grade','Post fused display','Post debug view']; print(len(n), len(set(n)), all(x.startswith('Post ') for x in n))"`
  → `33 33 True`. No other ticket adds a name to this table. `Post debug view` is ONE name used by whichever stage owns the
  requested view (at most one view per run), so it occurs at most once in a graph. The list "Pass names" of `conventions.md` has the other 32 names only; its rule R3
(a later section, which wins) and tickets 06, 07, 12, 23, 33 and 34 use `f17::pass::kDebugView` = `Post debug view`, so the table
has 33 entries (the list of `conventions.md` is to be completed by the planner; this ticket does not wait for it).
- Capture signals (`--capture-linear-signal`), in `namespace phosphor::f17`:
  `struct CaptureSignal { u32 id; std::string_view name; };` and `inline constexpr std::array<CaptureSignal, 8> kCaptureSignals`:

  | id | constant in `f17::capture` | name | meaning | source (ticket 07a) |
  |---|---|---|---|---|
  | 21 | `kChainInput` | `post-input` | chain input, pre-exposed | chain colour, slot 0 |
  | 22 | `kAfterDof` | `post-dof` | after depth of field | chain colour after the stage |
  | 23 | `kAfterMotionBlur` | `post-motion-blur` | after motion blur | chain colour after the stage |
  | 24 | `kAfterBloom` | `post-bloom` | after bloom | chain colour after the stage |
  | 25 | `kCoc` | `post-coc` | circle of confusion | view texture of `Post debug view`, view `coc` |
  | 26 | `kBlurVector` | `post-blur-vector` | blur vector | view texture of `Post debug view`, view `blur-vector` |
  | 27 | `kBlurTileMax` | `post-blur-tiles` | blur tile maximum | view texture of `Post debug view`, view `blur-tiles` |
  | 28 | `kAfterDisplayOps` | `post-display` | after the display operators, before the tone curve | chain colour after the stage |

  In `namespace phosphor::f17::capture` each constant of the second column is `inline constexpr u32 <constant> = <id>;`
  (`inline constexpr u32 kChainInput = 21;` … `inline constexpr u32 kAfterDisplayOps = 28;`), and each element of
  `kCaptureSignals` is written with its constant, in the order of the table: `{capture::kChainInput, "post-input"}`, …,
  `{capture::kAfterDisplayOps, "post-display"}`.
  `inline constexpr bool captureSignalIsF17(u32 id)` = `id >= 21 && id <= 28`, in `namespace phosphor::f17` (callers write
  `f17::captureSignalIsF17`, as ticket 07b does). Every source is an output-sized RGBA16Float texture
  (rule R3), so NO F17 signal is scalar: the existing scalar test of the capture
  (`captureSignalIsScalarF16(options_.captureLinearSignal)` in `src/app/engine.cpp`) stays as it is and is false for 21…28.
  How a view encodes its value in the four channels is defined by the maths ticket of the effect and written by its stage
  ticket (`coc`: `dofDebugCoc` of ticket 22, written by the kernel of ticket 24; the two blur views: ticket 34).
- "The image without an effect" (rule R3) is the signal before that effect in the same run. Four more words are accepted by
  `--capture-linear-signal`, each resolved by the parser to one of the ids 21…24 so that no runner derives the rule:
  `inline constexpr u32 kCaptureBeforeBase = 256;` and the words `post-before-dof` → `256 + 22`, `post-before-motion-blur` →
  `256 + 23`, `post-before-bloom` → `256 + 24`, `post-before-display` → `256 + 28` (pseudo ids that exist only between the
  argument loop and hook 3, section F).
- Scenes of `--post-scene` (rule R5), `inline constexpr std::array<std::string_view, 10> kPostScenes` in this order:
  `dof-pane`, `dof-occluders`, `mb-object`, `mb-camera`, `mb-spin`, `mb-disocclusion`, `mb-cut`, `mb-paused`,
  `mb-transparent`, `grade-rig`; `inline constexpr bool postSceneKnown(std::string_view name)`, both in
  `namespace phosphor::f17` (callers write `f17::postSceneKnown`). The scenes themselves are ticket 08c
  (the host and ten stubs) and the fixture tickets 26, 28, 35b (the six `mb-*` scenes), 36 (`mb-transparent`) and 47.
- Corruption names of `--debug-post-corrupt` (rule R3), in `namespace phosphor::f17::corrupt`:
  `enum class Needs : u8 { Nothing, Fixture, Bloom, Dof, MotionBlur, Chromatic, Vignette, Grain, Lut, Fused };`
  `struct Corruption { std::string_view name; Needs needs; };`
  `inline constexpr std::array<Corruption, 23> kCorruptions` with these rows, in this order, and one
  `inline constexpr std::string_view` constant per name, `k` followed by each hyphen-separated word of the name with its
  first letter in upper case and the rest unchanged; the 23 constants, in the order of the rows (computed by
  `python3 -I -c "c='identity-offset fixture-shift bloom-weights bloom-border-clamp bloom-phase coc-sign dof-radius-half dof-near-bleed dof-far-bleed dof-unnormalised dof-radius-quantise dof-depth-jitter blur-scale blur-sign blur-stale blur-depth blur-sky ca-swap vignette-cos2 grain-unseeded lut-shift grade-abs fused-order'.split(); print(', '.join('k'+''.join(w[:1].upper()+w[1:] for w in n.split('-')) for n in c))"`):
  `kIdentityOffset, kFixtureShift, kBloomWeights, kBloomBorderClamp, kBloomPhase, kCocSign, kDofRadiusHalf, kDofNearBleed,
  kDofFarBleed, kDofUnnormalised, kDofRadiusQuantise, kDofDepthJitter, kBlurScale, kBlurSign, kBlurStale, kBlurDepth,
  kBlurSky, kCaSwap, kVignetteCos2, kGrainUnseeded, kLutShift, kGradeAbs, kFusedOrder`
  (`kIdentityOffset = "identity-offset"`, and so on):

  | name | defined by ticket | `needs` (the run must have) |
  |---|---|---|
  | `identity-offset` | 06 | `Nothing` |
  | `fixture-shift` | 08a | `Fixture`: `--post-fixture` other than `none` |
  | `bloom-weights`, `bloom-border-clamp`, `bloom-phase` | 11 | `Bloom`: `--bloom on` |
  | `coc-sign`, `dof-radius-half`, `dof-near-bleed`, `dof-far-bleed`, `dof-unnormalised`, `dof-radius-quantise`, `dof-depth-jitter` | 22 | `Dof`: `--dof on` |
  | `blur-scale`, `blur-sign`, `blur-stale`, `blur-depth`, `blur-sky` | 32 | `MotionBlur`: `--motion-blur on` |
  | `ca-swap` | 43 | `Chromatic`: `--chromatic-aberration` above 0 |
  | `vignette-cos2` | 43 | `Vignette`: `--vignette` above 0 |
  | `grain-unseeded` | 43 | `Grain`: `--grain` above 0 |
  | `lut-shift`, `grade-abs` | 42 | `Lut`: `--grade-lut` given |
  | `fused-order` | 51 | `Fused`: `--post-chain fused` |

  `inline constexpr const Corruption *findCorruption(std::string_view name)`, in `namespace phosphor::f17::corrupt` (callers
  write `f17::corrupt::findCorruption`), returns the row or `nullptr`. The count, computed by
  `python3 -I -c "c='identity-offset fixture-shift bloom-weights bloom-border-clamp bloom-phase coc-sign dof-radius-half dof-near-bleed dof-far-bleed dof-unnormalised dof-radius-quantise dof-depth-jitter blur-scale blur-sign blur-stale blur-depth blur-sky ca-swap vignette-cos2 grain-unseeded lut-shift grade-abs fused-order'.split(); print(len(c), len(set(c)))"`
  → `23 23`. A kernel ticket maps ITS names to its own flag bits in its own header; this table only says which names exist
  and what each needs. A ticket that needs another name asks for it here (the list is closed: rule R3).

### B. Fields of `LaunchOptions` (`src/core/launch_options.h`)
Add `#include "renderer/f17_names.h"` and `#include "renderer/post/post_settings.h"` directly after the second anchor. Directly
after the anchor line `// F16 options (ticket 03) end` add:

```
    // F17 options (ticket 03a) begin
    // Parsing and refusals only (core/launch_options_f17.h); the behaviour behind each field belongs to its first user's ticket.
    PostSettings  postSettings;                         // every effect setting, the two file paths included (ticket 04)
    PostFixture   postFixture = PostFixture::None;      // --post-fixture
    std::string   postScene;                            // --post-scene <name>, empty = none (bench of ticket 08c)
    PostReference postReference = PostReference::None;  // --post-reference none|lens:<n>|shutter:<n>
    u32           postReferenceSamples = 0;             // the <n> of --post-reference (0 with none)
    float         fovYDegrees = 60.0f;                  // --fov-y (applied to the camera by ticket 07b)
    bool          fovYGiven = false;
    bool          lensFocusGiven = false;               // --lens-focus-distance was given
    u32           lensFocusScriptFrames = 0;            // --lens-focus-script <start>:<end>:<frames>; 0 = no script
    float         lensFocusScriptStart = 0.0f;          // metres
    float         lensFocusScriptEnd = 0.0f;            // metres
    PostDebugView debugPostView = PostDebugView::None;  // --debug-post-view
    u32           debugPostViewLevel = 0;               // the <n> of bloom-level:<n>
    std::string   debugPostCorrupt;                     // --debug-post-corrupt <name>, empty = none; always a name of f17::corrupt
    float         debugDisplayHeadroom = 0.0f;          // --debug-display-headroom <h>; 0 = not forced (applied by ticket 07b)
    // F17 options (ticket 03a) end
```

There is no `bloomDirtPath` and no `gradeLutPath` in `LaunchOptions`: the two paths live in
`postSettings.bloom.dirtPath` and `postSettings.grade.lutPath` (rule R1), which is what a stage factory receives.

### C. Option table (parsed by `parseF17Option`)
"number" = a finite decimal read by `reader.number`; "count" = a non-negative integer read by `reader.count`; "word" = read by
`reader.value`. A value outside the range fails with the message `<option>: expected <range text>, got '<value>'`.
`<value>` is the argument as given for a word, path or composite option (read by `reader.value`); for a number it is the
stored float printed with `std::snprintf` and `%g` (`reader.number` returns no text; 1.5 prints `1.5`, 100.5 prints
`100.5`), for a count `std::to_string` of the stored value. `<range text>` is the `accepted` cell of the row in ASCII
without its parenthesis and without what follows a `;` (`≤` as `<=`; for example
`--bloom-strength: expected 0 <= v <= 1, got '1.5'`, `--lens-blades: expected 0, or 3 <= v <= 16, got '2'`,
`--lens-focus-distance: expected v > 0, got '0'`); a word option writes its words in the order of its `value` cell (for
`--post-fixture` the order of `f17::kFixtureNames`), joined by `, ` with ` or ` before the last
(`expected explicit or fused`, `expected on or off`), a path option `expected a file path`, and the three composite options these texts:
`none, lens:<n> or shutter:<n> with 2 <= n <= 1024`,
`<start>:<end>:<frames> with start > 0, end > 0 and 2 <= frames <= 100000` and
`none, coc, dof-near, dof-far, blur-vector, blur-tiles or bloom-level:<n> with n <= 7`. The
tests check only that the option name is in the message (and the value for the two `unknown` rows).

Composite values (`lens:<n>`, `shutter:<n>`, `bloom-level:<n>`, `<start>:<end>:<frames>`) are read whole by `reader.value`
and split at `:`; each piece is converted by one of two `inline` helpers of section D: `f17ParseCount(piece, u32&)` is
the launcher's `parseU32` rule (`std::from_chars` in base 10 over the whole piece: digits only, no sign, no space; `04` is
4), and `f17ParseNumber(piece, float&)` is the rule of `needFloat` (`std::strtof` on a `std::string` copy; the piece is
non-empty, fully consumed and finite). A piece that fails, a missing `:` or a wrong number of pieces fails the option with
the message above. `parseU32` cannot be called from the header: it is in an anonymous namespace of
`src/core/launch_options.cpp`.

| option | value | stored in | accepted |
|---|---|---|---|
| `--post-chain` | `explicit` or `fused` | `postSettings.fused` (true for `fused`) | the two words |
| `--post-fixture` | a word of `f17::kFixtureNames` | `postFixture` | the seven words |
| `--post-scene` | a word of `f17::kPostScenes` | `postScene` | the ten words; any other fails with `--post-scene: unknown scene '<value>'` |
| `--post-reference` | `none`, `lens:<n>`, `shutter:<n>` | `postReference`, `postReferenceSamples` = n (0 for `none`) | exactly `none` (`none:4` fails), or `lens:` or `shutter:` followed by n, a count piece with 2 ≤ n ≤ 1024 (`lens` and `lens:` fail) |
| `--fov-y` | number, degrees | `fovYDegrees`; sets `fovYGiven` | 1 < v < 150 |
| `--lens-sensor-height` | number, millimetres | `postSettings.lens.sensorHeight` = `v / 1000.0f` (metres; a float division) | 0 < v ≤ 100 |
| `--lens-f-number` | number | `postSettings.lens.fNumber` | 0.5 ≤ v ≤ 64 |
| `--lens-focus-distance` | number, metres | `postSettings.lens.focusDistance`; sets `lensFocusGiven` | v > 0 (and section E, row 1) |
| `--lens-focus-script` | `<start>:<end>:<frames>`: two number pieces in metres and a count piece, separated by exactly two `:` | `lensFocusScriptStart`, `lensFocusScriptEnd`, `lensFocusScriptFrames` | start > 0, end > 0, 2 ≤ frames ≤ 100000 (and section E, rows 2–4) |
| `--lens-blades` | count | `postSettings.lens.bladeCount` | 0, or 3 ≤ v ≤ 16 |
| `--lens-blade-rotation` | number, degrees | `postSettings.lens.bladeRotation` = v · π / 180 (radians) | any finite |
| `--bloom` | `on` or `off` | `postSettings.bloom.enabled` | the two words |
| `--bloom-strength` | number | `postSettings.bloom.strength` | 0 ≤ v ≤ 1 |
| `--bloom-levels` | count | `postSettings.bloom.levels` | 1 ≤ v ≤ 8 |
| `--bloom-dirt` | file path | `postSettings.bloom.dirtPath` | non-empty and not starting with `--` (the launcher's rule for a path value, as `--reflection-probe`; the file is not opened here) |
| `--bloom-dirt-intensity` | number | `postSettings.bloom.dirtIntensity` | 0 ≤ v ≤ 16 |
| `--dof` | `on` or `off` | `postSettings.dof.enabled` | the two words |
| `--dof-max-radius` | number, output pixels | `postSettings.dof.maxRadiusPx` | 1 ≤ v ≤ 64 |
| `--motion-blur` | `on` or `off` | `postSettings.motionBlur.enabled` | the two words |
| `--motion-blur-shutter` | number | `postSettings.motionBlur.shutterFraction` | 0 < v ≤ 1 |
| `--motion-blur-max-radius` | number, output pixels: the half-spread `R` (the blur vector is clamped to length `2R`, the tile size is `R`; D09 amended 2026-12-17, [R123], [R124]; tile [R122], [R123]) | `postSettings.motionBlur.maxRadiusPx` | 1 ≤ v ≤ 64 |
| `--motion-blur-samples` | count | `postSettings.motionBlur.samples` | 4 ≤ v ≤ 32 |
| `--grade-lut` | file path | `postSettings.grade.lutPath` | non-empty and not starting with `--` (as `--bloom-dirt`; the file is not opened here) |
| `--grade-ev-min` | number, stops | `postSettings.grade.evMin` | any finite (and section E, row 5); the kernel holds the exponent in [−21, 18] (ticket 42), a value outside it is accepted and not applied beyond that range |
| `--grade-ev-max` | number, stops | `postSettings.grade.evMax` | any finite (and section E, row 5); held in [−21, 18] by the kernel like `--grade-ev-min` |
| `--chromatic-aberration` | number | `postSettings.lensEffects.chromaticStrength` | 0 ≤ v ≤ 1 |
| `--vignette` | number | `postSettings.lensEffects.vignetteStrength` | 0 ≤ v ≤ 1 |
| `--grain` | number | `postSettings.lensEffects.grainStrength` | 0 ≤ v ≤ 1 |
| `--grain-seed` | count | `postSettings.lensEffects.grainSeed` | any count |
| `--debug-post-view` | `none`, `coc`, `dof-near`, `dof-far`, `blur-vector`, `blur-tiles`, `bloom-level:<n>` | `debugPostView`, `debugPostViewLevel` = n | one of the six words exactly, or `bloom-level:` followed by n, a count piece with n ≤ 7; the bare word `bloom-level` (an element of `kDebugViewNames`) fails |
| `--debug-post-corrupt` | a name of `f17::corrupt::kCorruptions` | `debugPostCorrupt` | the 23 names; any other fails with `--debug-post-corrupt: unknown name '<value>'` |
| `--debug-display-headroom` | number | `debugDisplayHeadroom` | 1 ≤ v ≤ 16 (and section E, row 35) |

The table has 32 options (`python3 -I -c "print(1+1+1+1+1+2+2+2+5+2+4+3+4+3)"` → `32`: chain, fixture, scene, reference,
field of view, sensor and f-number, the two focus options, the two blade options, five bloom options, two depth-of-field
options, four motion-blur options, three grade options, four lens-effect options, three debug options). The ranges are those of
ticket 04's table converted to the option's unit. Because `validatePostSettings` (ticket 04) runs last as a safety net and
refuses with `<field> out of range` (`fail("lens.bladeCount")` and the sixteen other `fail` calls of
`src/renderer/post/post_settings.h`), a parser that skips a range check of `--lens-sensor-height`, `--lens-f-number`,
`--lens-blades`, `--bloom-strength`, `--bloom-levels`, `--bloom-dirt-intensity`, `--dof-max-radius`,
`--motion-blur-shutter`, `--motion-blur-max-radius`, `--motion-blur-samples`, `--chromatic-aberration`, `--vignette` or
`--grain` still fails the argv, but with a message without the option name: for those rows the test's check that the
message contains the option is what refuses that parser, so a refused row of these options must also avoid every row of
section E that names the option. `--lens-focus-distance` with v ≤ 0 is also refused by row 1, whose message names it: its
parser range is observably redundant and the test does not separate the two. Conversions checked by
`python3 -I -c "import math; h=0.024; print(h/(2*math.tan(math.radians(60)/2)), math.radians(90), 24/1000)"` →
`0.020784609690826534 1.5707963267948966 0.024` (focal length in metres at the defaults; 90 degrees in radians; 24 mm in
metres). There is no option for a camera-only motion mode (D10 as amended) and none for the look-table size (D11).

### D. Functions (`src/core/launch_options_f17.h`, all `inline`, in `namespace phosphor`)
Includes `core/launch_options.h`, `renderer/f17_names.h`, `renderer/post/post_settings.h`, `<charconv>`, `<cmath>`,
`<cstdlib>`, `<functional>`, `<optional>`, `<string>`, `<string_view>`. No Metal header, no glm (π is written as
`3.14159265358979323846f`).
```
enum class F17ParseResult : u8 { NotMine, Parsed, Failed };
struct F17ArgReader {
    std::function<std::optional<std::string_view>()> value;  // the launcher's needValue
    std::function<bool(u32&)>                        count;  // the launcher's needCount
    std::function<bool(float&)>                      number; // the launcher's needFloat
};
F17ParseResult parseF17Option(std::string_view arg, F17ArgReader& reader, LaunchOptions& out, std::string& error);
void applyF17Implications(LaunchOptions& out);
bool validateF17Options(const LaunchOptions& o, std::string& error);
bool f17ChainRequested(const LaunchOptions& o);
std::optional<u32> f17CaptureSignalId(std::string_view name); // 8 names -> 21...28; 4 "post-before-" words -> 256 + effect id
const char*        f17CaptureSignalName(u32 id);              // the name of 21...28, nullptr otherwise
u32                f17CaptureSignalBefore(u32 effectSignal, const PostSettings& s);
PostDebugView      f17DebugViewOfSignal(u32 signal);          // 25 -> Coc, 26 -> BlurVector, 27 -> BlurTiles, else None
PostDebugView      f17EffectiveDebugView(const LaunchOptions& o);
const char* f17FixtureName(PostFixture f);     // f17::kFixtureNames; "" for a value outside the table (also below)
const char* f17ReferenceName(PostReference r); // f17::kReferenceNames
const char* f17DebugViewName(PostDebugView v); // f17::kDebugViewNames
float f17FocusDistanceAtFrame(const LaunchOptions& o, u64 frame);
bool  f17ParseCount(std::string_view piece, u32& value);    // the parseU32 rule (section C)
bool  f17ParseNumber(std::string_view piece, float& value); // the needFloat rule (section C)
```
- `parseF17Option`: `NotMine` when `arg` is not in the table of section C (nothing consumed, `error` untouched); `Failed` with
  `error` set; `Parsed` otherwise. It never sets `out.post`.
- `f17ChainRequested(o)` is true when at least one of these holds: `o.postSettings.dof.enabled`,
  `o.postSettings.motionBlur.enabled`, `o.postSettings.bloom.enabled`, `!o.postSettings.grade.lutPath.empty()`,
  `o.postSettings.lensEffects.chromaticStrength > 0`, `o.postSettings.lensEffects.vignetteStrength > 0`,
  `o.postFixture != PostFixture::None`, `o.postReference != PostReference::None`,
  `o.debugPostCorrupt == f17::corrupt::kIdentityOffset`. Grain alone is not in the list: it has no pass. Ticket 06 computes
  the same predicate from its own request structure and a test there compares the two.
- `f17CaptureSignalBefore(effectSignal, s)` — the one statement of "the image without an effect" (rule R3). With
  `dofOn = s.dof.enabled`, `mbOn = s.motionBlur.enabled`, `bloomOn = s.bloom.enabled`,
  `displayOn = !s.grade.lutPath.empty() || s.lensEffects.chromaticStrength > 0 || s.lensEffects.vignetteStrength > 0`:

  | `effectSignal` | result when the effect is on | result when it is off |
  |---|---|---|
  | 22 (depth of field) | 21 | 0 |
  | 23 (motion blur) | 22 if `dofOn`, else 21 | 0 |
  | 24 (bloom) | 23 if `mbOn`, else 22 if `dofOn`, else 21 | 0 |
  | 28 (display operators) | 24 if `bloomOn`, else 23 if `mbOn`, else 22 if `dofOn`, else 21 | 0 |
  | any other value | 0 | 0 |
- `f17EffectiveDebugView(o)` = `o.debugPostView` when it is not `None`, otherwise
  `f17DebugViewOfSignal(o.captureLinearSignal)`. It is the view the chain asks its stages for (ticket 07a); the view is shown
  on screen only when `o.debugPostView` is not `None`.
- `applyF17Implications(out)`, in this order:
  1. when `out.captureLinearSignal >= f17::kCaptureBeforeBase`: `r = f17CaptureSignalBefore(out.captureLinearSignal - 256,
     out.postSettings)`; when `r != 0`, `out.captureLinearSignal = r` (when it is 0 the pseudo id stays and row 33 refuses it);
  2. `out.post = true` when `anyEffect(out.postSettings)` (ticket 04) or `out.postFixture != PostFixture::None` or
     `out.postReference != PostReference::None` or `out.debugPostView != PostDebugView::None` or
     `!out.debugPostCorrupt.empty()`. It never clears `out.post`. `--post-scene` alone implies nothing.
- `f17FocusDistanceAtFrame(o, frame)` — the focus distance in metres of step `frame` (0-based). Without a script
  (`o.lensFocusScriptFrames == 0`) it is `o.postSettings.lens.focusDistance`. With a script of `K = lensFocusScriptFrames`
  steps: `i = min(frame, K − 1)`; result `= start + (end − start) · (float(i) / float(K − 1))`. Step 0 is `start`, step
  `K − 1` is `end`, every later step holds `end`. The caller supplies the step: the index of the presented frame counted from
  the first frame of the run (ticket 07b), or the group index under `--post-reference` (ticket 09e). Values computed by
  `python3 -I -c "f=lambda a,b,k,i: a+(b-a)*(min(i,k-1)/(k-1)); print([f(2.0,6.0,5,i) for i in (0,1,2,4,7)], 2.0+(6.0-2.0)*(4/5))"`
  → `[2.0, 3.0, 4.0, 6.0, 6.0] 5.2` (script `2:6:5` at steps 0, 1, 2, 4, 7; the last number is the mutant's value at step 4).
  "Linear in time" (rule R5) is linear in frames because row 4 requires a fixed time step.

### E. Refusals of `validateF17Options` (run last, in this order; every message contains every text of the third column)
Notation: `ref` = `postReference != None`; `n` = `postReferenceSamples`; `fLen` =
`lensFocalLength(fovYDegrees · π / 180, lens.sensorHeight)`; `script` = `lensFocusScriptFrames != 0`.

| # | refused when | the message contains |
|---|---|---|
| 1 | not `script` and `lens.focusDistance ≤ fLen` | `--lens-focus-distance`, `--fov-y`, `--lens-sensor-height` |
| 2 | `script` and (`lensFocusScriptStart ≤ fLen` or `lensFocusScriptEnd ≤ fLen`) | `--lens-focus-script`, `--fov-y`, `--lens-sensor-height` |
| 3 | `script` and `lensFocusGiven` | `--lens-focus-script`, `--lens-focus-distance` |
| 4 | `script` and not (`fixedTimestep` and `benchmark()`) | `--lens-focus-script`, `--fixed-timestep`, `--frames` |
| 5 | `grade.evMin ≥ grade.evMax` | `--grade-ev-min`, `--grade-ev-max` |
| 6 | `fovYGiven` and `corpusRig` | `--fov-y`, `--corpus-rig` |
| 7 | `bloom.dirtIntensity > 0` and `bloom.dirtPath` empty | `--bloom-dirt-intensity`, `--bloom-dirt` |
| 8 | `bloom.dirtPath` not empty and not `bloom.enabled` | `--bloom-dirt`, `--bloom` |
| 9 | `postScene` not empty and (`!bench` or `*bench != 1` or `materialScene`, `lightingScene` or `reflectionScene` not empty) | `--post-scene`, `--bench 2` |
| 10 | `postScene` not empty and `postFixture != None` | `--post-scene`, `--post-fixture` |
| 11 | `postFixture != None` and `ref` | `--post-fixture`, `--post-reference` |
| 12 | `ref` and `temporalUpscale` | `--post-reference`, `--upscaler` |
| 13 | `ref` and `lightingDenoise == LightingDenoiseMode::MetalFX` | `--post-reference`, `--lighting-denoise` |
| 14 | `ref` and not `fixedTimestep` | `--post-reference`, `--fixed-timestep` |
| 15 | `ref` and `warmup != 0` | `--post-reference`, `--warmup` |
| 16 | `ref` and not `benchmark()` | `--post-reference`, `--frames` |
| 17 | `ref` and `temporalViews != 1` | `--post-reference`, `--temporal-views` |
| 18 | `ref` and (`dynamicResolution` or `resolutionScript != 0`) | `--post-reference`, `--dynamic-resolution`, `--resolution-script` |
| 19 | `ref` and `autoExposure` | `--post-reference`, `--auto-exposure` |
| 20 | `postReference == Lens` and `dof.enabled` | `--post-reference`, `--dof` |
| 21 | `postReference == Shutter` and `motionBlur.enabled` | `--post-reference`, `--motion-blur` |
| 22 | — not a row of the function: number left vacant so that no other row is renumbered (see "Why there is no row 22") | — |
| 23 | `ref` and `frames % n != 0` | `--post-reference`, `--frames` |
| 24 | `debugPostView` is Coc, DofNear or DofFar and not `dof.enabled` | `--debug-post-view`, `--dof` |
| 25 | `debugPostView` is BlurVector or BlurTiles and not `motionBlur.enabled` | `--debug-post-view`, `--motion-blur` |
| 26 | `debugPostView == BloomLevel` and (not `bloom.enabled` or `debugPostViewLevel >= bloom.levels`) | `--debug-post-view`, `--bloom`, `--bloom-levels` |
| 27 | `captureLinearSignal == 21` and not `f17ChainRequested(o)` | `--capture-linear-signal`, `post-input` |
| 28 | `captureLinearSignal` is 22 or 25 and not `dof.enabled` | `--capture-linear-signal`, `--dof` |
| 29 | `captureLinearSignal` is 23, 26 or 27 and not `motionBlur.enabled` | `--capture-linear-signal`, `--motion-blur` |
| 30 | `captureLinearSignal == 24` and not `bloom.enabled` | `--capture-linear-signal`, `--bloom` |
| 31 | `captureLinearSignal == 28` and not `displayOn` (section D) | `--capture-linear-signal`, `--grade-lut`, `--chromatic-aberration`, `--vignette` |
| 32 | `captureLinearSignal` is 25, 26 or 27, `debugPostView != None` and `debugPostView != f17DebugViewOfSignal(captureLinearSignal)` | `--capture-linear-signal`, `--debug-post-view` |
| 33 | `captureLinearSignal >= 256` (a `post-before-…` word whose effect is off) | `--capture-linear-signal` and the ONE option of that effect (pseudo id − 256): `--dof` for 22, `--motion-blur` for 23, `--bloom` for 24, `--grade-lut` for 28 |
| 34 | `debugPostCorrupt` not empty, `f17::corrupt::findCorruption(debugPostCorrupt)` is not `nullptr`, and the `needs` of that row does not hold (a name the table does not know is refused only by the parser; row 34 skips it and never dereferences `nullptr`) | `--debug-post-corrupt`, the name, and the option of the `needs` column (`--post-fixture`, `--bloom`, `--dof`, `--motion-blur`, `--chromatic-aberration`, `--vignette`, `--grain`, `--grade-lut`, `--post-chain`) |
| 35 | `debugDisplayHeadroom != 0` and (`displayOutput == 0` or not `post`) | `--debug-display-headroom`, `--output` |

Why row 11 (open item F8): a tier-A fixture replaces the scene signals and is compared with its numpy reference only (D15); an
accumulation reference of a fixture would average identical sub-frames.
Why there is no row 22 (review finding 03a B1): a reference run must not use `--settled-reference`, which zeroes the time
step of every frame that does not start one of its groups (`if (!referenceStart)` / `dt = 0;` in `Engine::frame`), while
the sub-frame schedule of ticket 09e needs the unmodified step. The pair is already refused before `validateF17Options`
runs, so a row for it could never be reached and its test could never pass. Read in `src/core/launch_options.cpp`: the
option accepts only 16 … 64 (`error = "--settled-reference: expected 16..64 samples";`), and after the argument loop the
existing rule `if (out.settledReference > 1 && (!out.temporalUpscale || !out.fixedTimestep || out.warmup != 0 ||
out.dynamicResolution || out.resolutionScript || out.temporalViews != 1 || !out.benchmark()))` refuses with
`Settled reference requires fixed timestep, temporal upscaling, one view, zero warmup and fixed resolution`. A reference
with `--settled-reference` therefore either has no temporal upscaling and is refused by that existing rule, or has it and
is refused by row 12. The function implements the 34 rows numbered 1–21 and 23–35; the test checks both ways out.
Why row 23: a run of ticket 09e is a whole number of groups of n sub-frames; a remainder would be an incomplete group.
Why rows 28–30 refuse a signal whose stage is off, and row 34 a corruption whose stage is off: a capture would silently equal
the previous signal and a control would silently select nothing and pass as "not corrupted" (rule R3).
Why the option of row 35 exists (request of the grading lane, open item G13): the display headroom is read from the
physical screen (`maximumExtendedDynamicRangeColorComponentValue` in `src/platform/metal/display_output.mm`) and stays near
1.0 while no EDR content is on that screen, which is the state of an offscreen test run; the EDR branch of the tone map
would then never be exercised by gates GRD-4 and GRD-5. The option forces only the NUMBER the tone map receives, and only
when the layer was really configured for EDR (`--output edr` or `auto` on a display whose potential headroom is above 1):
it never makes `rendering.edr` true on a layer that is not EDR, so a run on a display without EDR still reports `edr`
false and the gate reports its leg invalid instead of passing on a mislabelled image. `--output` implies `--post` already.
Accepted on purpose (no row refuses them; the runner keys of other tickets rely on it): `--motion-blur-shutter` without
`--motion-blur on` (a shutter reference passes it with `--post-reference shutter:<n>`, which row 21 forbids to combine with
`--motion-blur on`), and likewise every numeric parameter of an effect that is off; `--post-scene` at any `--resolution`
the launcher accepts (3840x2160 included) and together with `--fov-y`, every `--lens-*` option, `--lens-focus-script`,
`--upscaler temporal`, `--render-scale`, `--settled-reference <n>` or `--auto-exposure` (only rows 9 and 10 look at the
scene: the resolution, the field of view and the lens of a scene run are those of the run's options, which every runner
key states).
Why row 32: a run has ONE view texture (pass `Post debug view`); signal 25 needs the view `coc`, 26 `blur-vector`, 27
`blur-tiles`.
Why row 6: `--fov-y` is applied to the one engine camera by ticket 07b at the camera construction in `src/app/engine.cpp`
(`std::make_unique<Camera>(glm::radians(60.0f), …`); the corpus rig frames its scene with the second 60 degree constant at the
last anchor, which no F17 ticket edits.
Why row 9: the scene host of ticket 08c is created by the factory of bench 2 (0-based index 1), like the F16 validation
scenarios (eleventh anchor).

After the 34 rows (numbers 1–21 and 23–35) the function calls
`validatePostSettings(o.postSettings, o.fovYDegrees * 3.14159265358979323846f / 180.0f, error)` (ticket 04) and returns its
result; with a script it is called with `lens.focusDistance` replaced by `lensFocusScriptStart` in a copy. That call is a
safety net and has no test row of its own here.

### F. Hooks in `src/core/launch_options.cpp` (the only edits of that file)
- Include: `#include "core/launch_options_f17.h"` directly after the F16 include (anchor).
- Hook 1 (anchor `f16Signal=f16CaptureSignalId`): as a new line directly after the anchor's line (its comment
  `// F16 ticket 03: ids 13-20` stays where it is) add
  `else if(const auto f17Signal=f17CaptureSignalId(*v))out.captureLinearSignal=*f17Signal; // F17 ticket 03a: ids 21-28 and the post-before words`,
  and in the error string of the following `else` replace the last 18 characters before its closing quote,
  ` or resolve-normal` WITH its leading space, by `, resolve-normal, post-input, post-dof,
  post-motion-blur, post-bloom, post-coc, post-blur-vector, post-blur-tiles, post-display, post-before-dof,
  post-before-motion-blur, post-before-bloom or post-before-display` (one line of text: each line break inside these
  backticks is wrapping of this document and stands for ONE space; no newline goes into the C++ literal), so that the message reads `…, guide-emission,
  resolve-normal, post-input, …, post-before-bloom or post-before-display` (`python3 -I -c "print(len(' or resolve-normal'))"`
  → `18`). A pseudo id (≥ 256) written here is replaced by hook 3;
  no statement between the argument loop and hook 3 compares `captureLinearSignal` (checked on 2026-12-13:
  `rg -n captureLinearSignal src/core/launch_options.cpp` lists equality tests with the ids 1…11 only, all after hook 3).
- Hook 2 (anchor `unknown option`): inside the existing `if (f16 == F16ParseResult::NotMine) {` block, before the two existing
  lines that set the error and return, add
  ```
  F17ArgReader f17Reader{needValue, needCount, needFloat};
  const F17ParseResult f17 = parseF17Option(arg, f17Reader, out, error);
  if (f17 == F17ParseResult::Failed) return false;
  if (f17 == F17ParseResult::Parsed) continue;
  ```
  (`continue` goes to the next argument of the surrounding `for` loop over `argv`).
- Hook 3 (anchor `out.denoisedFixture.empty())out.post=true;`): directly before that `if` statement add
  `applyF17Implications(out); // F17 ticket 03a`. The existing next statement `if (out.post) out.visibility = true;` then
  selects the visibility path.
- Hook 4 (anchor `validateF16Options`): directly after it add `if (!validateF17Options(out, error)) return false;`.

### G. Help block
In the documentation comment of `src/core/launch_options.h`, directly after the anchor line that ends with
`cannot use RT.`, add one comment line per option of section C in the form `//   <option> <values>  F17: <meaning, unit, default>`,
and one more line that lists the eight capture names and the four `post-before-…` words of section A. The meaning of
`--motion-blur-max-radius` is the half-spread of decision D09 as amended on 2026-12-17, not a clamp of the whole vector;
its line is
`//   --motion-blur-max-radius <px>  F17: half-spread R of the motion blur, output pixels (vector clamped to 2R, tile R), default 32`.

## Steps
### Step 1 — Stubs and tests (red)
- **Do:**
  1. Write `src/renderer/f17_names.h` complete (section A: it is data and three `constexpr` lookups).
  2. Add the two includes and the field block of section B to `src/core/launch_options.h`.
  3. Write `src/core/launch_options_f17.h` with the declarations of section D defined as stubs: `parseF17Option` returns
     `NotMine`; `applyF17Implications` does nothing; `validateF17Options` returns true; `f17ChainRequested` returns false;
     `f17CaptureSignalId` returns `std::nullopt`; `f17CaptureSignalName` returns `nullptr`; `f17CaptureSignalBefore` returns
     0; the two debug-view functions return `PostDebugView::None`; the three name functions return `""`;
     `f17FocusDistanceAtFrame` returns 0; `f17ParseCount` and `f17ParseNumber` return false.
  4. Write `tests/f17/03a.cmake` with the one line `f17_add_doctest(03a test_f17_names.cpp test_f17_options.cpp)` (helper of
     ticket 02; it registers ctest `f17_03a_doctest`).
  5. Write `tests/f17/test_f17_names.cpp` with the first six cases of the JSON block; it has its own copy, in an anonymous
     namespace, of the parse helper of item 6 (the corruption and focus-script cases parse an argv). Both test files include `core/launch_options_f17.h` (it brings `core/launch_options.h`,
     `renderer/f17_names.h` and `renderer/post/post_settings.h`), `<doctest/doctest.h>`, `<cmath>`, `<string>`, `<string_view>` and
     `<vector>`; `test_f17_names.cpp` also includes `renderer/f16_names.h` (the comparison with `f16::kPassNames`) and
     `test_f17_options.cpp` also `<fstream>` and `<sstream>` (the help case reads a file), as `tests/test_f16_options.cpp`.
     Both test files start with
     `using namespace phosphor;` and call the functions of section A with their namespace (`f17::captureSignalIsF17`,
     `f17::postSceneKnown`, `f17::corrupt::findCorruption`); the functions of section D are in `phosphor` itself:
     - (pass names) every element of `f17::kPassNames` starts with "Post ", the elements are pairwise different, none equals
       "Exposure", "Temporal reconstruction" or "Display tone map", none is an element of `f16::kPassNames`, and each of the
       33 literal names typed in the test (seventeen scalars, `"Post bloom down " + std::to_string(n)` and
       `"Post bloom up " + std::to_string(n)` for n = 0 … 7) is found in `kPassNames`, whose size equals the size of that
       typed list;
     - (capture signals) for each row of the capture table typed in the test: `f17CaptureSignalId(name) == id`,
       `REQUIRE(f17CaptureSignalName(id) != nullptr)` and only then `std::string(f17CaptureSignalName(id)) == name` (the
       stub of item 3 returns a null pointer: the case must fail by value, not by dereferencing it — the order of
       `tests/test_f16_options.cpp`), `f17::captureSignalIsF17(id)`; `f17CaptureSignalName(20) == nullptr`,
       `f17CaptureSignalName(29) == nullptr`, `!f17CaptureSignalId("hdr")`, `!f17::captureSignalIsF17(20)`;
       `f17CaptureSignalId("post-before-bloom") == 280`, `"post-before-dof"` → 278, `"post-before-motion-blur"` → 279,
       `"post-before-display"` → 284 (`python3 -I -c "print(256+22, 256+23, 256+24, 256+28)"` → `278 279 280 284`);
       `f17DebugViewOfSignal(25) == PostDebugView::Coc`, 26 → `BlurVector`, 27 → `BlurTiles`, 24 → `None`; with a
       `LaunchOptions o` whose `captureLinearSignal = 26`: `f17EffectiveDebugView(o) == PostDebugView::BlurVector`, and
       with `o.debugPostView = PostDebugView::Coc` as well, `PostDebugView::Coc`;
     - (signal before) with `PostSettings s`: all off → `f17CaptureSignalBefore(24, s) == 0`; `bloom.enabled` only → 21;
       bloom and DoF → 22; bloom, DoF and motion blur → 23; motion blur only, signal 23 → 21; motion blur and DoF, signal
       23 → 22; DoF only, signal 22 → 21; `grade.lutPath = "look.cube"` with bloom, signal 28 → 24; with
       `lensEffects.vignetteStrength = 0.5f` only, signal 28 → 21; signal 25 → 0;
     - (words) `static_cast<u32>(PostFixture::Edge) == 2`, `static_cast<u32>(PostFixture::ImpulseSweep) == 6`; for each
       index i of `f17::kFixtureNames`, `std::string(f17FixtureName(static_cast<PostFixture>(i))) == kFixtureNames[i]`;
       `f17ReferenceName(PostReference::Shutter)` is "shutter"; `f17DebugViewName(PostDebugView::BlurTiles)` is
       "blur-tiles"; `f17::kPostScenes.size() == 10`, `f17::postSceneKnown("mb-paused")`, `!f17::postSceneKnown("mb-pause")`;
     - (corruptions) `f17::corrupt::kCorruptions.size() == 23`; the 23 names typed in the test are each found by
       `f17::corrupt::findCorruption` with the `needs` of the table; `f17::corrupt::findCorruption("bloom-phaze") == nullptr`; the argv
       `{--bloom, on, --debug-post-corrupt, bloom-phase}` parses and stores the name; `{--bloom, on, --debug-post-corrupt,
       bloom-phaze}` fails with a message that contains `--debug-post-corrupt` and `bloom-phaze`;
     - (focus script) after parsing `{--lens-focus-script, 2:6:5, --fixed-timestep, --frames, 8}`:
       `f17FocusDistanceAtFrame(o, i)` for i = 0, 1, 2, 4, 7 is 2, 3, 4, 6, 6 (tolerance 1e-6); after parsing
       `{--lens-focus-distance, 4.5}` it is 4.5 for i = 0 and i = 100.
  6. Write `tests/f17/test_f17_options.cpp` with the remaining seven cases. A helper inserts "phosphor" in front of the argv
     and calls the real `parseLaunchOptions(argc, argv, 8, out, error)` (the third argument is the bench count), as
     `tests/test_f16_options.cpp` does. Every "refused" check requires `parse == false`, the listed texts inside `error`, and
     `error.find("unknown option") == std::string::npos`. Tables typed from this ticket:
     - accepted and stored (check the field after each row): `{--post-chain, fused}` → `fused`; `{--post-chain, explicit}`;
       `{--post-fixture, focus-chart}` → `FocusChart`; `{--post-fixture, impulse-sweep}` → `ImpulseSweep`;
       `{--bench, 2, --post-scene, dof-pane}` → `postScene == "dof-pane"`; `{--fov-y, 45}` → 45 and `fovYGiven`;
       `{--fov-y, 1.5}`; `{--fov-y, 149}`; `{--lens-sensor-height, 36}` → 0.036 (tolerance 1e-7); `{--lens-sensor-height, 100}` →
       `postSettings.lens.sensorHeight == 0.1f` exactly (`100.0f / 1000.0f` rounds to `0.1f`, which the safety net accepts:
       `python3 -I -c "import struct; f=lambda x: struct.unpack('f',struct.pack('f',x))[0]; print(f(f(100.0)/f(1000.0))==f(0.1), f(f(100.5)/f(1000.0))>f(0.1))"`
       → `True True`); `{--lens-f-number, 0.5}`;
       `{--lens-f-number, 64}`; `{--lens-focus-distance, 10}` → 10 and `lensFocusGiven`;
       `{--lens-focus-script, 2:6:5, --fixed-timestep, --frames, 8}` → 2, 6, 5; `{--lens-blades, 0}`; `{--lens-blades, 3}`;
       `{--lens-blades, 16}`; `{--lens-blade-rotation, 90}` → 1.5707964 (tolerance 1e-6); `{--bloom, on}`;
       `{--bloom-strength, 1}`; `{--bloom-levels, 1}`; `{--bloom-levels, 8}`;
       `{--bloom, on, --bloom-dirt, dirt.png, --bloom-dirt-intensity, 16}` → `postSettings.bloom.dirtPath == "dirt.png"`,
       16; `{--dof, on}`; `{--dof-max-radius, 1}`; `{--dof-max-radius, 64}`; `{--motion-blur, on}`;
       `{--motion-blur-shutter, 1}`; `{--motion-blur-max-radius, 64}`; `{--motion-blur-samples, 4}`;
       `{--motion-blur-samples, 32}`; `{--grade-lut, look.cube}` → `postSettings.grade.lutPath == "look.cube"`;
       `{--grade-ev-min, -8, --grade-ev-max, 8}`; `{--chromatic-aberration, 1}`; `{--vignette, 0.5}`; `{--grain, 0.25}`;
       `{--grain-seed, 7}`; `{--dof, on, --debug-post-view, coc}` → `Coc`;
       `{--bloom, on, --debug-post-view, bloom-level:5}` → `BloomLevel`, level 5;
       `{--debug-post-corrupt, identity-offset}` → the string;
       `{--post-reference, lens:4, --fixed-timestep, --warmup, 0, --frames, 8}` → `Lens`, 4;
       `{--post-reference, shutter:1024, --fixed-timestep, --warmup, 0, --frames, 1024}` → `Shutter`, 1024.
     - refused, message contains the option: `{--post-chain, bogus}`; `{--post-fixture, bogus}`;
       `{--bench, 2, --post-scene, bogus}` (and the message contains `bogus`); `{--post-reference, lens}`;
       `{--post-reference, lens:1}`; `{--post-reference, lens:1025}`; `{--post-reference, orbit:4}`;
       `{--post-reference, lens:4x}`; `{--post-reference, none:4}`; `{--fov-y, 1}`; `{--fov-y, 150}`; `{--fov-y, wide}`; `{--lens-sensor-height, 0}`;
       `{--lens-sensor-height, 100.5}`; `{--lens-f-number, 0.4}`; `{--lens-f-number, 65}`; `{--lens-focus-distance, 0}`;
       `{--lens-focus-script, 2:6}`; `{--lens-focus-script, 2:6:1}`; `{--lens-focus-script, 0:6:5}`;
       `{--lens-focus-script, 2:6:5:1}`; `{--lens-focus-script, a:6:5}`; `{--lens-blades, 1}`; `{--lens-blades, 2}`;
       `{--lens-blades, 17}`; `{--lens-blade-rotation, quarter}`; `{--bloom, maybe}`; `{--bloom-strength, -0.1}`;
       `{--bloom-strength, 1.5}`; `{--bloom-levels, 0}`; `{--bloom-levels, 9}`; `{--bloom-dirt}`; `{--bloom, on, --bloom-dirt, --dof}` (a path value never
       starts with `--`; a parser that took `--dof` as the path would store it, and no row of section E refuses that, so
       only the path rule of section C refuses this argv);
       `{--bloom, on, --bloom-dirt, dirt.png, --bloom-dirt-intensity, 16.5}` (bloom and path given, so rows 7 and 8 of
       section E, whose messages name `--bloom-dirt-intensity` or `--bloom-dirt`, cannot refuse it in place of the parser);
       `{--dof, maybe}`; `{--dof-max-radius, 0.5}`; `{--dof-max-radius, 65}`;
       `{--motion-blur, maybe}`; `{--motion-blur-shutter, 0}`; `{--motion-blur-shutter, 1.5}`;
       `{--motion-blur-max-radius, 65}`; `{--motion-blur-samples, 3}`; `{--motion-blur-samples, 33}`; `{--grade-lut}`;
       `{--grade-lut, --dof}`;
       `{--chromatic-aberration, 1.1}`; `{--vignette, -0.1}`; `{--grain, 1.1}`; `{--grain-seed, -1}`;
       `{--debug-post-view, bogus}`; `{--debug-post-view, bloom-level:8}`;
       `{--bloom, on, --debug-post-view, bloom-level}` (the bare word of `kDebugViewNames` is not a value; with the bloom on,
       row 26 does not refuse level 0, so only the parser refuses this argv); `{--debug-post-corrupt, Identity}`.
     - implication: after each of `{--bloom, on}`, `{--dof, on}`, `{--motion-blur, on}`, `{--grade-lut, look.cube}`,
       `{--chromatic-aberration, 0.5}`, `{--vignette, 0.5}`, `{--grain, 0.5}`, `{--post-fixture, impulse}`,
       `{--debug-post-corrupt, identity-offset}`: `out.post && out.visibility`. After each of `{--bloom, off}`,
       `{--bloom-strength, 0.5}`, `{--post-chain, fused}`, `{--fov-y, 45}`, `{--chromatic-aberration, 0}`,
       `{--post-fixture, none}`, `{--bench, 2, --post-scene, dof-pane}`: parse succeeds and `!out.post`.
     - defaults (empty argv): `!out.post`; `!anyEffect(out.postSettings)`; `!f17ChainRequested(out)`; `postFixture == None`;
       `postScene.empty()`; `postReference == None`; `postReferenceSamples == 0`; `fovYDegrees == 60.0f`; `!fovYGiven`;
       `!lensFocusGiven`; `lensFocusScriptFrames == 0`; `debugPostView == None`; `debugPostCorrupt.empty()`;
       `postSettings.bloom.dirtPath.empty()`; `postSettings.grade.lutPath.empty()`; `!postSettings.fused`;
       `captureLinearSignal == 0`.
     - combinations (one argv per row 1–21 and 23–26 of section E, each message checked for every text of the row, plus
       the two argv of the vacant number 22). With
       `R = --post-reference, lens:4, --fixed-timestep, --warmup, 0, --frames, 8` and
       `S = --fixed-timestep, --frames, 8`: row 1 `{--lens-focus-distance, 0.02}` (below the focal length 0.0207846 m of the
       defaults); row 2 `{--lens-focus-script, 0.02:6:5, S}`; row 3 `{--lens-focus-script, 2:6:5, --lens-focus-distance, 3,
       S}`; row 4 `{--lens-focus-script, 2:6:5, --frames, 8}`; row 5 `{--grade-ev-min, 13}`; row 6
       `{--fov-y, 45, --bench, 4, --scene, a.gltf, --corpus-rig, "30,10"}` (the value of `--corpus-rig` is the one argument
       `30,10`); row 7 `{--bloom, on, --bloom-dirt-intensity, 1}`; row 8 `{--bloom-dirt, dirt.png}`; row 9
       `{--post-scene, dof-pane}` and `{--bench, 3, --post-scene, dof-pane}`; row 10
       `{--bench, 2, --post-scene, dof-pane, --post-fixture, impulse}`; row 11 `{R, --post-fixture, impulse}`; row 12
       `{R, --upscaler, temporal}`; row 13 `{R, --lighting-denoise, metalfx}`; row 14 `{--post-reference, lens:4, --warmup, 0,
       --frames, 8}`; row 15 `{--post-reference, lens:4, --fixed-timestep, --frames, 8}` (the default warm-up is 120); row 16
       `{--post-reference, lens:4, --fixed-timestep, --warmup, 0}`; row 17 `{R, --temporal-views, 2}`; row 18
       `{R, --dynamic-resolution}`; row 19 `{R, --auto-exposure}`; row 20 `{R, --dof, on}`; row 21 the `R` of `shutter:4`
       with `--motion-blur, on`; number 22 (no row; two argv that show the pair is refused elsewhere):
       `{R, --settled-reference, 16}` is refused and its message contains `Settled reference requires` (the EXISTING rule:
       `R` has no temporal upscaling), and `{R, --upscaler, temporal, --settled-reference, 16}` is refused with the two
       texts of row 12 (`--post-reference`, `--upscaler`); row 23 `{--post-reference, lens:4, --fixed-timestep,
       --warmup, 0, --frames, 6}` (6 is not a multiple of 4); row 24 `{--debug-post-view, coc}`; row 25
       `{--debug-post-view, blur-tiles}`; row 26 `{--bloom, on, --bloom-levels, 4, --debug-post-view, bloom-level:4}`.
     - stage off (rows 27–34), with `C = --capture-linear, c.pfm, --frames, 4, --post`: row 27
       `{C, --capture-linear-signal, post-input}`; row 28 `{C, --capture-linear-signal, post-coc}` and `…, post-dof}`; row 29
       `{C, --capture-linear-signal, post-blur-tiles}` and `…, post-motion-blur}`; row 30 `{C, --capture-linear-signal,
       post-bloom}`; row 31 `{C, --capture-linear-signal, post-display}`; row 32
       `{C, --dof, on, --capture-linear-signal, post-coc, --debug-post-view, dof-near}`; row 33
       `{C, --capture-linear-signal, post-before-bloom}` (message contains `--bloom`); row 34
       `{--debug-post-corrupt, bloom-phase}` (contains `bloom-phase` and `--bloom`), `{--debug-post-corrupt, fixture-shift}`
       (`--post-fixture`), `{--bloom, on, --debug-post-corrupt, fused-order}` (`--post-chain`),
       `{--debug-post-corrupt, lut-shift}` (`--grade-lut`). Accepted counterparts, each checked for the stored id:
       `{C, --bloom, on, --capture-linear-signal, post-bloom}` → 24;
       `{C, --bloom, on, --capture-linear-signal, post-before-bloom}` → 21;
       `{C, --bloom, on, --motion-blur, on, --capture-linear-signal, post-before-bloom}` → 23;
       `{C, --dof, on, --capture-linear-signal, post-coc, --debug-post-view, coc}` → 25;
       `{C, --capture-linear-signal, post-before-bloom, --capture-linear-signal, hdr}` → 0 (the last value wins).
       Row 35: `{--post, --debug-display-headroom, 4}` is refused (the default output is `sdr`; message contains
       `--debug-display-headroom` and `--output`); `{--output, edr, --debug-display-headroom, 4}` →
       `debugDisplayHeadroom == 4.0f` and `post`; `{--output, edr, --debug-display-headroom, 0.5}` and `{…, 17}` fail with a
       message that contains `--debug-display-headroom`.
       Accepted on purpose: `{--post-reference, shutter:4, --fixed-timestep, --warmup, 0, --frames, 8,
       --motion-blur-shutter, 0.25}` → `postSettings.motionBlur.shutterFraction == 0.25f` and `!motionBlur.enabled`;
       `{--bench, 2, --post-scene, mb-paused, --post, --upscaler, temporal, --settled-reference, 16, --fixed-timestep,
       --warmup, 0, --frames, 32, --resolution, 3840x2160}` → `postScene == "mb-paused"`, `resolutionWidth == 3840` (the
       existing rule of the settled reference asks for the fixed timestep, temporal upscaling, zero warm-up and a
       benchmark run).
     - help: read `src/core/launch_options.h` from `PHOSPHOR_SOURCE_DIR`, take the text between
       `// LaunchOptions -- command-line switches of the app.` and
       `// (e.g. -NSDocumentRevisionsDebugMode when launched from Xcode).` and check that it contains, for each of the 32
       option names of section C, the name FOLLOWED BY ONE SPACE (`"--bloom "`, `"--dof "`, `"--motion-blur "`,
       `"--grain "`: four names are prefixes of other options, `--bloom-strength`, `--dof-max-radius`,
       `--motion-blur-shutter`, `--grain-seed`, and a bare substring search would find them in those lines when their own
       line is missing), and each of the twelve capture words of section A. Every help line therefore writes the option
       name, one space, then its value or its description. The twelve words are searched as bare substrings, whatever
       separates them on their line: none occurs in the block before this ticket and none is a substring of another
       (`python3 -I -c "t=open('src/core/launch_options.h').read(); h=t[t.find('// LaunchOptions -- command-line switches of the app.'):t.find('// (e.g. -NSDocumentRevisionsDebugMode when launched from Xcode).')]; w='post-input post-dof post-motion-blur post-bloom post-coc post-blur-vector post-blur-tiles post-display post-before-dof post-before-motion-blur post-before-bloom post-before-display'.split(); print([x for x in w if x in h], [(x,y) for x in w for y in w if x!=y and x in y])"`
       → `[] []`, run on 2026-12-18).
- **Red:** the build `tools/f16_build.sh f16-writer` (`conventions.md`, "Commands in tickets"; every later step builds the
  same way before running `{TESTS}`) exits 0 and `{TESTS} -tc="F17 03a:*"` reports `test cases: 13 | 2 passed | 11 failed` (here and in
  every step the numbers of doctest's summary line are compared: doctest pads the counts to one width and appends
  `| 0 skipped`, which is why ticket 02 matches `test cases: +0 \|`). The two that
  pass are `pass names …` (the table is data) and `defaults mean no effect` (a stub changes nothing); each of the other
  eleven holds a check the stubs fail (`f17CaptureSignalId` gives no id; `f17CaptureSignalBefore` gives 0; `f17FixtureName`
  gives ""; a known corruption does not parse; the focus distance is 0; every accepted row fails with `unknown option`;
  every refused row carries `unknown option`; the help text lacks the names).
- **Green:** the red run above, recorded before any stub is replaced.
- **Stop if:** a name of section A equals a name of `f16::kPassNames` (the `static_assert` fails with correct data), or the
  stub header does not compile because `PostSettings` has no member with a name used in sections B–D (ticket 04 froze other
  names: report them, do not rename here).

### Step 2 — Lookup functions
- **Do:** Replace the stubs of `f17CaptureSignalId`, `f17CaptureSignalName`, `f17CaptureSignalBefore`,
  `f17DebugViewOfSignal`, `f17EffectiveDebugView`, the three name functions and `f17FocusDistanceAtFrame` by the definitions
  of section D.
- **Green:** `{TESTS} -tc="F17 03a:*"` reports `test cases: 13 | 5 passed | 8 failed`: the cases `capture signals …`,
  `the signal before …` and `fixture, reference, debug-view and scene words …` now pass; `the focus script …` and
  `corruption names …` still fail because they parse an argv.
- **Stop if:** a word table of section A has another length than its enum has values (its `static_assert` fails, from the
  Step 1 build on).

### Step 3 — The option parser and its two hooks
- **Do:** Write `f17ParseCount`, `f17ParseNumber` (section C, composite values) and `parseF17Option` for the 32 rows of
  section C. Apply the include, hook 1 and hook 2 of section F.
- **Green:** `{TESTS} -tc="F17 03a:*"` reports `test cases: 13 | 9 passed | 4 failed`: `every option … accepted and stored`,
  `every range … refused`, `corruption names …` and `the focus script …` now pass; the four that still fail are the
  implication case, the two refusal cases of section E and the help case. `{TESTS} -tc="F16 03*"` reports 0 failed.
- **Stop if:** an accepted row is refused by a launcher rule that is not in this ticket (report the argv and the message; do
  not weaken the row).

### Step 4 — Implications and help
- **Do:** Write `applyF17Implications` and `f17ChainRequested` (section D); apply hook 3 and section G.
- **Green:** `{TESTS} -tc="F17 03a:*"` reports `test cases: 13 | 11 passed | 2 failed` (the two refusal cases of section E).
- **Stop if:** an anchor of this ticket no longer occurs exactly once (`{PY} tools/phase_plan.py lint --anchors` names it).

### Step 5 — Refusals
- **Do:** Implement the 34 rows of section E (numbers 1–21 and 23–35; number 22 is vacant) in `validateF17Options`, then the final call of `validatePostSettings`; apply
  hook 4.
- **Green:** `{TESTS} -tc="F17 03a:*"` reports `test cases: 13 | 13 passed | 0 failed`; the whole `{TESTS}` run reports 0
  failed; `{SYNTAX}` exits 0.
- **Stop if:** a row of section E cannot be reached because an earlier launcher rule refuses its argv with another message
  (report the argv and the message that came first).

## Done when
After `tools/f16_build.sh f16-writer` exits 0: `ctest --test-dir build/f16-writer -R "^f17_03a_doctest$"` passes (it runs `{TESTS} -tc="F17 03a:*"`: 13 cases, 0 failed); the whole `{TESTS}` reports 0 failed;
`{SYNTAX}` exits 0. Writer, levels L0 and L1. Nothing runs on the device.

## Out of scope
Any behaviour behind a field: applying `--fov-y` and the focus script, the capture sources and the report call are ticket 07b;
the report object is ticket 03b; the scene host is ticket 08c; opening `--grade-lut` and `--bloom-dirt` files belongs to the
stage constructors (tickets 45 and 14); what a corruption name does belongs to the kernel ticket of its row. No pass is added
and no pipeline requested. Changing the default of `--post-chain` after an adoption (ticket 54) reopens this ticket and the
baselines of ticket 01.

## Cold-read answer key
- Files touched: the seven files of `owns`, nothing else; no `.cpp` is added and `CMakeLists.txt` is not edited.
- First red test: `F17 03a: capture signals 21-28 by name and id` fails by value against the stub (no id for `post-input`);
  the red run reports 11 failed of 13.
- Where each option is stored: the table of section C; the hooks are the five insertions of section F.
- What `--capture-linear-signal post-before-bloom` stores: 23 with motion blur on, else 22 with depth of field on, else 21;
  it is refused when bloom is off.
- What happens to `--debug-post-corrupt bloom-phaze`: refused at parse time with the name in the message.
- Which ticket applies `--fov-y`: 07b, at the camera construction in `src/app/engine.cpp`; this ticket refuses it with
  `--corpus-rig`.
- Command that proves the ticket is written: ctest `f17_03a_doctest` passing with 13 cases, then the whole `{TESTS}`.
- Stops: a launcher rule refuses an accepted row; `PostSettings` member names differ; an anchor is not unique; a row of
  section E is unreachable.
