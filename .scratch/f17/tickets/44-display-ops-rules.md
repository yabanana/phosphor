```json plan-ticket
{
 "id": "44",
 "title": "Display-operator rules: which of Post chromatic aberration, Post vignette and Post grade exist, in which order, with which accesses",
 "epic": "F17.4",
 "kind": "integration",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "42",
   "why": "displayOpsCorruptMask joins postGradeCorruptMask and the two grade bits of grade_math.h, and the test proves they do not collide with the lens bits"
  },
  {
   "id": "43",
   "why": "displayOpsCorruptMask joins postLensCorruptMask and the three lens bits of lens_effects_math.h"
  },
  {
   "id": "06",
   "why": "the chain rules it owns place the display-operator stage last, at output size, and decide with postStageRequested whether the stage is constructed: a test of this ticket proves that displayOpsPlan agrees with it"
  },
  {
   "id": "03a",
   "why": "the three pass names are constants of src/renderer/f17_names.h, which it writes"
  },
  {
   "id": "04",
   "why": "displayOpsPlan reads GradeSettings::lutPath and LensEffectSettings::chromaticStrength and vignetteStrength of post_settings.h"
  },
  {
   "id": "02",
   "why": "tests/f17/44.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_44_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D02",
  "D12",
  "D13",
  "D18"
 ],
 "lane": "grading",
 "owns": [
  "src/renderer/post/display_ops_rules.h",
  "tests/f17/test_display_ops_rules.cpp",
  "tests/f17/44.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/opaque_depth_copy_rules.h",
   "find": "inline rg::TextureRef addOpaqueDepthCopyPasses(",
   "why": "the model: a portable function that declares a compute pass with exact accesses and takes its execution callback as a parameter"
  },
  {
   "file": "tests/test_opaque_depth_copy.cpp",
   "find": "int passIndex(const rg::RenderGraph& g, const std::string& name) {",
   "why": "the two test helpers (passIndex, passesNamed) to copy into the new test file"
  },
  {
   "file": "src/rendergraph/render_graph.h",
   "find": "TextureRef createTexture(const std::string& name, const TextureDesc& desc);",
   "why": "the PassBuilder call that creates the output image of each pass"
  }
 ],
 "tests": [
  {
   "id": "F17 44: strength 0 adds no pass",
   "level": "L1",
   "mutant": "test chromaticStrength >= 0 in place of > 0 in displayOpsPlan: default settings add one pass named Post chromatic aberration and the graph has 2 passes instead of 1"
  },
  {
   "id": "F17 44: grain alone adds no pass",
   "level": "L1",
   "mutant": "set plan.vignette when grainStrength > 0: grain 0.5 alone adds the pass Post vignette and the graph has 2 passes instead of 1"
  },
  {
   "id": "F17 44: each operator alone adds exactly its pass",
   "level": "L1",
   "mutant": "pass the vignette name constant when declaring the grade pass: with only the look-table path set the count of passes named Post grade is 0 instead of 1"
  },
  {
   "id": "F17 44: the three passes run in the order chromatic aberration, vignette, grade",
   "level": "L1",
   "mutant": "declare the grade pass before the vignette pass: the index of Post grade is lower than the index of Post vignette and Post vignette no longer reads the chromatic output"
  },
  {
   "id": "F17 44: every pass reads one image and writes one RGBA16Float image at the output size",
   "level": "L1",
   "mutant": "create the output texture with width / 2: the written texture of Post vignette is 1280 wide instead of 2560"
  },
  {
   "id": "F17 44: the eight plans agree with postStageRequested of the chain rules",
   "level": "L1",
   "mutant": "set plan.grade from grade.evMin < grade.evMax in place of !grade.lutPath.empty(): default settings give a plan with any() true while postStageRequested is false"
  },
  {
   "id": "F17 44: the five corruption names give five distinct bits",
   "level": "L1",
   "mutant": "type POST_CORRUPT_LUT_SHIFT as 1u << 2 in grade_math.h: displayOpsCorruptMask of lut-shift and of grain-unseeded are both 4"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One portable header decides, from the grade and lens-effect settings, which of the three display-operator passes exist, and
declares them into the frame graph in the fixed order with exact accesses, so that "strength 0 adds no pass" is proven on the
CPU.

## Contracts
- Decision D02 (default implemented): the display operators are the last stage of the chain, at output resolution, in the
  order chromatic aberration → vignette → look LUT, before the existing `Display tone map`. Decision D12: an operator at
  strength 0 is absent from the graph. Decision D13: this is the explicit chain, one pass per operator. Decision D18: every
  intermediate is `RGBA16Float` and holds pre-exposed radiance.
- Model: the anchor in `src/renderer/opaque_depth_copy_rules.h`. File `src/renderer/post/display_ops_rules.h`: C++ only,
  header-only, portable (no Metal or Apple header), everything `inline` inside `namespace phosphor`. Includes:
  `core/types.h`, `renderer/f17_names.h` (ticket 03a), `renderer/post/post_settings.h` (ticket 04),
  `renderer/post/grade_math.h`, `renderer/post/lens_effects_math.h`, `rendergraph/render_graph.h`, `<string>`,
  `<string_view>`, `<utility>`.
- Pass names: the constants `f17::pass::kChromaticAberration`, `f17::pass::kVignette`, `f17::pass::kGrade` of
  `renderer/f17_names.h` (ticket 03a), whose values are the strings `Post chromatic aberration`, `Post vignette`,
  `Post grade`. The tests compare with the string literals, never with the constants.
- Agreement with the chain rules of ticket 06: `postStageRequested(settings, POST_STAGE_DISPLAY_OPS)` is true exactly when
  `displayOpsPlan(settings.grade, settings.lensEffects).any()` is true (both read `!grade.lutPath.empty()`,
  `lensEffects.chromaticStrength > 0`, `lensEffects.vignetteStrength > 0`). Case 6 of the tests checks it for the eight plans.
- Conventions rule R1: the look table is on exactly when `GradeSettings::lutPath` (a `std::string`) is not empty. There is
  no `lutEnabled` and no `lutSize` in the settings. This header never opens the file: a path that names no file still gives
  `plan.grade == true` (the stage of ticket 45 throws at construction, before any graph exists).
- Grain adds no pass (conventions: it acts inside `Display tone map`, ticket 46).
- `--post-chain fused` (conventions rule R6): the chain then replaces the three passes of this header by the single pass
  `Post fused display` of ticket 52. This header is not told about the mode: the stage of ticket 45 calls
  `addDisplayOpsPasses` only in the explicit mode.

Declarations:

```
inline constexpr const char *kDisplayOpsChromaticKernel = "post_chromatic_aberration";   // kernels of ticket 45
inline constexpr const char *kDisplayOpsVignetteKernel  = "post_vignette";
inline constexpr const char *kDisplayOpsGradeKernel     = "post_grade";

struct DisplayOpsPlan {
    bool chromatic = false, vignette = false, grade = false;
    bool any() const { return chromatic || vignette || grade; }
};
DisplayOpsPlan displayOpsPlan(const GradeSettings &grade, const LensEffectSettings &lens);
u32 displayOpsPlanBits(const DisplayOpsPlan &plan);
struct DisplayOpsExecute { rg::ExecuteFn chromatic, vignette, grade; };
struct DisplayOpsRefs { rg::TextureRef chromatic, vignette, grade, output; };
DisplayOpsRefs addDisplayOpsPasses(rg::RenderGraph &graph, const DisplayOpsPlan &plan, rg::TextureRef input,
                                   u32 width, u32 height, DisplayOpsExecute execute);
u32 displayOpsCorruptMask(std::string_view name);
```

Rules:
1. `displayOpsPlan`: `chromatic = lens.chromaticStrength > 0.0f`; `vignette = lens.vignetteStrength > 0.0f`;
   `grade = !grade.lutPath.empty()`. `lens.grainStrength` and `lens.grainSeed` are not read.
2. `displayOpsPlanBits` = `(chromatic ? 1u : 0u) | (vignette ? 2u : 0u) | (grade ? 4u : 0u)`: the operator selection that the
   fused kernel of ticket 51 reads. The plan depends only on the settings of the run, which never change after start-up, so
   the stage of ticket 45 derives no version from it (the chain of ticket 07 keys the graph on its own plan and on the
   stage's readiness).
3. `addDisplayOpsPasses` keeps a running ref `current = input` and, for each operator **in the order chromatic, vignette,
   grade** whose plan flag is true, calls
   `graph.addPass(std::string(<name constant>), rg::PassType::Compute, setup, std::move(<its callback>))` whose setup does,
   in this order: `b.read(current, rg::Usage::ShaderRead, rg::StageDispatch)`;
   `out = b.createTexture(<the same name string>, {rg::Format::RGBA16Float, width, height})`;
   `out = b.write(out, rg::Usage::ShaderWrite, rg::StageDispatch)`; `b.setProfileShaders(<its kernel constant>)`. After the
   pass, `current = out` and the matching member of the result is `out`. No pass sets a side effect: the display pass
   reads the output. The result's `output` is `current` (equal to `input` when no pass was added); the member of an absent
   operator stays an invalid ref.
   `width`, `height` are the output size in pixels (`GPUPostChainParams::outputWidth`, `outputHeight`).
4. `displayOpsCorruptMask(name)` = `postLensCorruptMask(name) | postGradeCorruptMask(name)`. The five names and bits,
   from tickets 43 and 42: `ca-swap` 1, `vignette-cos2` 2, `grain-unseeded` 4, `lut-shift` 8, `grade-abs` 16
   (`python3 -c "print([1<<n for n in range(5)])"` → `[1, 2, 4, 8, 16]`); any other string gives 0. The five names are
   members of the closed list of `--debug-post-corrupt` that ticket 03a freezes (conventions rule R3), so a name this
   function maps to 0 is either another effect's corruption or was refused at parse time.

How the mask reaches the kernels is the business of ticket 45: the stage receives the name as `PostStageIO::corrupt`
(ticket 07: "each stage maps the name itself"), maps it with `displayOpsCorruptMask` and uploads the word itself (one
`u32` per pass and frame), because `GPUDisplayOpsParams` of ticket 04 has no corruption field (its `pad` is written as 0).
The function above only maps a name to bits.

## Steps
### Step 1 — Stubs and tests
- **Do:** Write `src/renderer/post/display_ops_rules.h` with the three kernel-name constants, the structs and the four
  functions as stubs: `displayOpsPlan` returns `DisplayOpsPlan{}`, `displayOpsPlanBits` returns `0u`,
  `addDisplayOpsPasses` adds nothing and returns `DisplayOpsRefs{}` (four invalid refs: NOT `output = input`),
  `displayOpsCorruptMask` returns `0u`. Write `tests/f17/44.cmake` (one line:
  `f17_add_doctest(44 test_display_ops_rules.cpp)`) and `tests/f17/test_display_ops_rules.cpp` with the seven cases of the
  JSON block, named exactly as their `id`. Copy the helpers `passIndex` and `passesNamed` from the anchor in
  `tests/test_opaque_depth_copy.cpp`. A case that reads a pass through an index first does `REQUIRE(index >= 0)`, so a
  missing pass is a failed check and never an out-of-range read. Every case builds an `rg::RenderGraph g`, adds one producer
  pass
  `g.addPass("producer", rg::PassType::Compute, [&](rg::PassBuilder &b) { input = b.write(b.createTexture("chain", {rg::Format::RGBA16Float, 2560, 1440}), rg::Usage::ShaderWrite, rg::StageDispatch); }, {});`
  and calls `addDisplayOpsPasses(g, plan, input, 2560, 1440, {})`. Case contents:
  1. default `GradeSettings{}` and `LensEffectSettings{}`: `plan.any()` is false, `g.passes().size() == 1`,
     `refs.output == input`, and the three other refs are not valid.
  2. `grainStrength = 0.5f`, `grainSeed = 7`, the rest default: the same four checks.
  3. three sub-cases (`chromaticStrength = 0.5f`; `vignetteStrength = 0.5f`; `lutPath = "look.cube"`, a name that is never
     opened): `g.passes().size() == 2`, `passesNamed` is 1 for the operator's literal name and 0 for the two other names,
     `refs.output` equals the ref of that operator and differs from `input`.
  4. all three on: `g.passes().size() == 4`; `passIndex` gives 1, 2, 3 for `Post chromatic aberration`, `Post vignette`,
     `Post grade`; `reads[0].resource` of each equals `input.resource`, `refs.chromatic.resource`,
     `refs.vignette.resource` in that order; `refs.output == refs.grade`; after adding a consumer pass that reads
     `refs.output` with `rg::Usage::ShaderRead, rg::StageDispatch` and calls `setSideEffect()`, `rg::compile(g).ok` is true
     and `position` of the three passes is strictly increasing.
  5. all three on: for each of the three passes `type == rg::PassType::Compute`, `reads.size() == 1`,
     `reads[0].usage == rg::Usage::ShaderRead`, `reads[0].stages == rg::StageDispatch`, `writes.size() == 1`,
     `writes[0].usage == rg::Usage::ShaderWrite`, `writes[0].stages == rg::StageDispatch`, `sideEffect == false`, and the
     written resource has `texture.format == rg::Format::RGBA16Float`, `texture.width == 2560`, `texture.height == 1440`;
     `profileShaders` is exactly one entry equal to `post_chromatic_aberration`, `post_vignette`, `post_grade`.
  6. for each of the eight combinations of `chromaticStrength` 0 or 0.5, `vignetteStrength` 0 or 0.5, `lutPath` empty or
     `"look.cube"`, a `PostSettings s` with those members set gives a plan whose three flags equal the three choices,
     `postStageRequested(s, POST_STAGE_DISPLAY_OPS) == displayOpsPlan(s.grade, s.lensEffects).any()`
     (include `renderer/post/post_chain_rules.h` in the test file only), and `displayOpsPlanBits` of the plan with only
     chromatic, only vignette, only grade and all three is the literal 1, 2, 4 and 7.
  7. `displayOpsCorruptMask` of `ca-swap`, `vignette-cos2`, `grain-unseeded`, `lut-shift`, `grade-abs` is 1, 2, 4, 8, 16;
     of `""`, `"none"` and `"lut_shift"` it is 0.
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 44:*"` reports `test cases: 7 | 0 passed | 7 failed` (cases 1
  and 2 fail on `refs.output == input`, because the stub returns an invalid ref; case 3 reports 1 pass where 2 are expected).
- **Green:** after step 2.
- **Stop if:** `renderer/f17_names.h` lacks one of `f17::pass::kChromaticAberration`, `kVignette`, `kGrade`, or its value is
  not the string of Contracts; or `GradeSettings` has no member `lutPath` of type `std::string`, or `LensEffectSettings` no
  member `chromaticStrength`, `vignetteStrength`, `grainStrength`; or `PostSettings` names its two members otherwise than
  `grade` and `lensEffects`; or the red run reports fewer than 7 failed cases (a case passes against the stubs: report it).

### Step 2 — The rules
- **Do:** Replace the four stubs in `src/renderer/post/display_ops_rules.h` by the rules of Contracts.
- **Green:** `{TESTS} -tc="F17 44:*"` reports `test cases: 7 | 7 passed | 0 failed`.
- **Stop if:** `rg::compile` of case 4 reports `ok == false` (print `graph.errors()` and the compile message: an access of
  rule 3 is refused by the graph compiler); or case 6 finds a plan for which `postStageRequested` and `displayOpsPlan`
  disagree (the chain would construct the stage without a pass, or the reverse: report the settings, change nothing in
  ticket 06).

## Done when
1. `{TESTS} -tc="F17 44:*"` → exit 0, `test cases: 7 | 7 passed | 0 failed` (writer, L1).
2. ctest `f17_44_doctest` passes (writer, L1; the name the generated brief lists).

No Metal host file changes, so `{SYNTAX}` is not affected. Nothing in this ticket runs on the device.

## Out of scope
The execution callbacks, the kernels, the 3D texture and the pipelines (ticket 45). Grain inside `post_fs` (ticket 46).
Inserting the stage into the frame and the graph key (tickets 07 and 07b). The fused pass `Post fused display` (tickets 51
and 52). Opening or parsing the look-table file (tickets 41 and 45).

## Cold-read answer key
- Files touched: `src/renderer/post/display_ops_rules.h`, `tests/f17/test_display_ops_rules.cpp`, `tests/f17/44.cmake`.
- First red test: `F17 44: strength 0 adds no pass`; it builds and fails by value because the stub of
  `addDisplayOpsPasses` returns an invalid `output` where `input` is expected (the red run reports 7 failed cases of 7).
- Command that proves the ticket is written: `{TESTS} -tc="F17 44:*"` reporting `test cases: 7 | 7 passed | 0 failed`; the
  ctest is `f17_44_doctest`.
- What switches the grade pass on: a non-empty `GradeSettings::lutPath`; the file is not opened here.
- Stops: a pass-name constant or a settings member is missing; a case passes against the stubs; the graph compiler refuses
  the accesses; `postStageRequested` of ticket 06 and `displayOpsPlan` disagree for a plan.
