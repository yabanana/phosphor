```json plan-ticket
{
 "id": "54",
 "title": "Remove the discarded decal history key and the decal and particle rules, fields and copies without effect",
 "epic": "R3",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "07",
   "why": "case list and comparison against the parent revision"
  }
 ],
 "needs": [
  "gpu-window"
 ],
 "decisions": [],
 "lane": "particles-decals",
 "owns": [
  "src/renderer/decal_apply.h",
  "src/renderer/decal_layout.h",
  "src/renderer/decal_mask.h",
  "src/renderer/decal_mask.cpp",
  "src/renderer/decal_probe.h",
  "src/platform/metal/decal_passes.h",
  "src/platform/metal/decal_passes.cpp",
  "src/app/engine_f16_decals.cpp",
  "shaders/decal_hook.h",
  "shaders/material_shading.h",
  "shaders/visibility_resolve.metal",
  "tests/test_decal_probe.cpp",
  "tests/test_decal_texture.cpp",
  "tests/test_decal_sites.cpp",
  "tests/test_decal_attach.cpp",
  "tests/test_decal_normal.cpp",
  "tests/f16/42.cmake",
  "tests/f16/msl/42_decal_key.metal",
  "tests/f16/msl/39_decal_texture.metal",
  "tests/f16/msl/40_decal_normal.metal",
  "tools/f16_clip_check.py",
  "tools/f16_keys/42.py",
  "tools/test_f16_clip_decal.py",
  "tools/test_f16_decal_module.py",
  "tools/test_f16_o7_sweep.py",
  "src/renderer/decal_sites.h",
  "src/renderer/decal_sites.cpp",
  "src/renderer/decal_math.h",
  "src/renderer/particle_order_reference.h",
  "src/renderer/particle_order_reference.cpp",
  "src/platform/metal/particle_passes.h",
  "src/platform/metal/particle_passes.cpp",
  "tests/test_decal_exact_module.cpp",
  "tests/test_particle_order.cpp",
  "tests/test_particle_raster.cpp",
  "tests/test_decal_apply.cpp",
  "tests/support/decal_constant_path.h",
  "tests/f16/msl/38b1_decal_apply.metal"
 ],
 "shares": [
  "src/renderer/decal_apply.h",
  "src/platform/metal/decal_passes.h",
  "src/platform/metal/decal_passes.cpp",
  "src/app/engine_f16_decals.cpp",
  "shaders/decal_hook.h",
  "shaders/material_shading.h",
  "shaders/visibility_resolve.metal",
  "tests/test_decal_probe.cpp",
  "tests/test_decal_texture.cpp",
  "tests/test_decal_sites.cpp",
  "tests/test_decal_attach.cpp",
  "tests/test_decal_normal.cpp",
  "tests/f16/msl/39_decal_texture.metal",
  "tools/f16_clip_check.py",
  "tools/f16_keys/42.py",
  "tools/test_f16_clip_decal.py",
  "tools/test_f16_decal_module.py",
  "tools/test_f16_o7_sweep.py",
  "src/renderer/decal_sites.h",
  "src/renderer/decal_sites.cpp",
  "src/renderer/decal_math.h",
  "src/renderer/particle_order_reference.h",
  "src/renderer/particle_order_reference.cpp",
  "src/platform/metal/particle_passes.h",
  "src/platform/metal/particle_passes.cpp",
  "tests/test_decal_exact_module.cpp",
  "tests/test_particle_order.cpp",
  "tests/test_particle_raster.cpp",
  "tests/test_decal_apply.cpp",
  "tests/support/decal_constant_path.h",
  "tests/f16/msl/38b1_decal_apply.metal"
 ],
 "anchors": [
  {
   "file": "docs/opt-log.md",
   "find": "## 2026-12-05 — F16 ticket 42: decal histories (DISCARDED for the fallback; outcome A)",
   "why": "the measured decision this ticket completes"
  },
  {
   "file": "shaders/visibility_resolve.metal",
   "find": "guide.materialRevision=decalMaterialRevision(di.historyEpoch,value.decalKey);",
   "why": "the only shader consumer of the key"
  },
  {
   "file": "src/app/engine_f16_decals.cpp",
   "find": "const bool historyKey = decalHistoryKeyDiagnostic(",
   "why": "the only way to switch the key on"
  },
  {
   "file": "tools/f16_clip_check.py",
   "find": "    (\"decal-custom-key\", \"custom\", \"1\", (), {DECAL_HISTORY_KEY_VARIABLE: \"1\"}),",
   "why": "the captured case that needs the switch"
  },
  {
   "file": "src/renderer/decal_sites.cpp",
   "find": "return nullptr; // F16 ticket 38b2 lifted every rule; kept for the reasons a later ticket may add",
   "why": "the rule that is empty for every input"
  },
  {
   "file": "src/renderer/decal_math.h",
   "find": "DECAL_FN DecalAffine decalInverseAffine(DecalMat4 m) {",
   "why": "second of the three copies of the adjugate"
  }
 ],
 "tests": [
  {
   "id": "rf.54.sites",
   "level": "L1",
   "mutant": "ignore the after-guides control in decalGuidesRequested: it returns true where the control needs the guides kernel without DECALS"
  }
 ],
 "gates": [
  {
   "id": "RF54-1",
   "level": "L2",
   "metric": "pixels of the decal cases (tools/f16_decal_check.sh, tools/f16_decal_shade_check.sh, tools/f16_decal_texture_check.sh) against the parent revision, captured with the case list of ticket 07 plus these rigs",
   "threshold": "0 different pixels",
   "control": "--debug-decals-corrupt stale must change pixels"
  },
  {
   "id": "RF54-2",
   "level": "L2",
   "metric": "verdicts of tools/f16_decal_mask_check.sh, tools/f16_decal_attach_check.sh and tools/f16_particle_order_check.sh",
   "threshold": "PASS",
   "control": "the mask, attach and after-guides corruptions must still FAIL"
  }
 ],
 "state": "draft",
 "size_waiver": "38 files, deletions only, in five commits: the key must leave engine, tests and tools together, and the other deletions touch the same decal files, so one ticket avoids four rebases and four device runs"
}
```

## Classification
- L11-04 · S3 · P2 · behaviour-preserving for every product run; removes one test-only environment switch (Steps 2, 3) · certainty: deduced from source, decision recorded with measurements.
- L11-07 (Step 1), L11-05 (Step 5) · S3 · P3; L11-11 (Step 4), L11-12 (Step 6) · S4 · P3 · behaviour-preserving · certainty: deduced from source; Step 6 also run in a CPU prototype.

## Objective
The decal and particle code holds only the state, rules and functions that a product run or a live negative control uses.

## Evidence
- Key: `docs/opt-log.md:2728-2743` says "the product needs no history key" and "no code follows"; the code is still there. Maths `src/renderer/decal_apply.h:76-128`, `DecalApplyResult::key` (`:68`, `:409`), parameter `keyed` (`:404`, `:441`, `:451`); shaders `decal_hook.h:46,49,56`, `material_shading.h:80-82,831`, `visibility_resolve.metal:529-533`; host `decal_layout.h:45`, `decal_mask.h:72`, `decal_mask.cpp:45`, `decal_passes.h:54`, `decal_passes.cpp:211`, `decal_probe.h:39-64`, `engine_f16_decals.cpp:56,62,70`. Without `PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1` the key is 0 and `historyEpoch ^ 0 == historyEpoch`.
- Site rules, `src/renderer/decal_sites.cpp`: `decalSiteUnsupportedReason` returns `nullptr` for every input (`:39-41`), so the warning at `decal_passes.cpp:145-148` is unreachable. `featureUnion`, `materialBinning`, `exactModuleAll` (`:19-21`) are read only by tests. `supported` and `requestResolve` equal `rows` (`:29-30`), and both engine callers pass `rows = true` (`engine_f16_decals.cpp:96, 120`).
- No producer or reader: `ParticleOrderMode::None` (`src/renderer/particle_order_reference.cpp:23-25`; handled at `:77` and `particle_passes.cpp:152, 426, 735`); `poolRef`, `stateRef`, `orderRef` (`particle_passes.cpp:806-808`); `countersRef` (`decal_passes.h:114`); `SlotRecord::prepared` (`decal_passes.cpp:217`).
- No shader calls `decalBlendRow`, `DecalWhiteTexels`, `decalApplyConstant` (`decal_apply.h:130-145, 157-159, 450-455`): they are the oracle of the tests.
- The adjugate of an affine map is written three times in `decal_math.h` (`:196-228`, `:378-408`, `:513-539`).

## Contracts
- `guide.materialRevision == di.historyEpoch` in every module. Surface, `applied` and `shade` of `decalApply` keep their bits; one bit scan in the file.
- `DECAL_FRAME_FLAG_SLOT_TEST` stays 4, `..._CORRUPT_MASK` stays 1. `GPUDecalFrame` and `GPUParticleParams` keep their layout, unused words included.
- The clip check still judges the product arm and its controls `stale-clip` and `decal-stale`, which must still fail. `DecalStaleRows` stays.
- A decorated frame needs every requested DECALS handle final (R20). `after-guides`, or no guides kernel, requests no DECALS guides kernel.
- The three inverses keep their bits, their guards (`|det| >= 1e-12` in two, none in `decalBoxToWorld`) and their determinant.
- `DecalResolveFacts::featureUnion` and the private members `orderRef`, `stateRef`, `countersRef_` are read and stay.

## Solution
Delete; do not replace, except:
- `decal_sites`: the two structs and three functions become `bool decalGuidesRequested(bool guidesKernel, const LaunchOptions& o)` = `guidesKernel && o.debugDecalsCorrupt != DECAL_CORRUPT_AFTER_GUIDES` and `bool decalSitesReady(bool requestGuides, bool resolveFinal, bool guidesFinal)` = `resolveFinal && (!requestGuides || guidesFinal)`. `setSitesReady(bool)` loses its text parameter and `unsupportedWarned_`.
- `applyDecalParameters` returns `void`; the `#ifdef / #else` of `visibility_resolve.metal:529-533` becomes the plain line.
- `decal_math.h`: `template <typename T> struct DecalAffineOf { T r[12]; T det; };`, `using DecalAffine = DecalAffineOf<float>;` and one `decalInverseRows(DecalAffineOf<T>)` without guard, with the present products in their present operand order, `inv = T(1) / det` and `r[4i+3] = -(r[4i]*a.r[3] + r[4i+1]*a.r[7] + r[4i+2]*a.r[11])`. The three functions copy the 12 values into rows, call it, apply their own guard and convert (`double` only under `#ifndef __METAL_VERSION__`).

Rejected: keep the key as an option (every reader of the row loop pays for it); a determinant threshold relative to the scale (it would accept instances scaled below 1e-4: another contract).

## Removable
- Key: 53 lines of maths, 26 of the switch, 2 members, 1 parameter, 1 frame flag, 1 config field, 1 frame input, 1 environment variable, 2 captured cases, 1 MSL probe with its ctest.
- Rest: 2 structs, 3 functions, 2 bits, 1 enumerator with 4 branches, 4 accessors, 2 copies of the adjugate. New: 2 small functions, 1 template, 1 test header.

## Callers, dependencies, risks
- Pinned texts: `tests/test_particle_raster.cpp:1136, 952` (name `None`: change them), `tests/test_decal_overflow.cpp:805-814` (needs `bool requestDecalSites(` and its receiver lines), `tests/test_visibility_feature_union.cpp:996` (needs the `hasRows` line of `loadF16Decals`), `tests/test_decal_normal.cpp:1230` (uses `decalApplyConstant(` as end marker: take the next line of the header), `tools/linux_container_check.sh:199-207` (edits `decalTileRect` by text: do not touch it).
- `tools/test_f16_decal_module.py` counts the preprocessor hunks that differ between modules; two disappear. Recount them, do not relax the comparison.
- Old result folders with the two keyed cases are no longer judged completely; they stay on disk.

## Metrics
- Lines: `decal_apply.h` 470 → about 385; `decal_math.h` 546 → 515 (prototype). Compare with `./phosphor quality diff --base`.

## Steps
### Step 1 — Site rules
- **Do:** add `decalGuidesRequested` as a stub that returns `guidesKernel` and the new `decalSitesReady`. In `tests/test_decal_sites.cpp` replace the truth tables of the old types (`:119-196`, the plan parts of `:222-316`) by `rf.54.sites`: 4 rows for the first function, 8 for the second. Then implement, switch the engine, delete the old types and `tests/test_decal_exact_module.cpp:1115-1135`.
- **Red:** with the stub, the row "guides kernel, after-guides" is true instead of false.
- **Green:** the case passes.
- **Stop if:** a caller passes `rows = false`.

### Step 2 — Key: engine, shaders, C++ tests
- **Do:** apply the deletions. In `test_decal_probe.cpp` delete the cases about the key and its switch; keep the stale-table and `decal-clip` cases; turn the flag case (`:365`) into the four combinations of `corruptMask` and `slotTest`: 0, 1, 4, 5. Elsewhere drop only the `keyed` argument and the `key` comparisons (MSL: `39_decal_texture.metal:95`, `40_decal_normal.metal:92`).
- **Green:** the remaining decal cases pass with unchanged expected values.
- **Stop if:** an expected surface, `applied` or `shade` value must change.

### Step 3 — Key: tools, same commit
- **Do:** in `tools/f16_keys/42.py` remove `HISTORY_KEY_LINE`, `KEYED_CASES`, the two case names and the outcomes `stop-stale-key`, `B`, `neither`, `b-not-captured`; add one outcome `miss` ("decal-custom fails an F13.6 check; to the owner"). Remove the two cases and the variable from `f16_clip_check.py` (keep its refusal of every `PHOSPHOR_DIAGNOSTIC_*` variable) and the names from the three Python tests; in `test_f16_decal_module.py` check instead that the plain guide line occurs once per module.
- **Green:** the ctests that run these files pass.
- **Stop if:** `stale-clip` or `decal-stale` would no longer be judged.

### Step 4 — Modes and accessors
- **Do:** `enum class ParticleOrderMode : u8 { Sorted, Identity }`, `orderMode` set in the initialiser list, no test against `None`; delete the four accessors, `prepared` and the assertions at `tests/test_particle_order.cpp:485-488`.
- **Green:** `phosphor_tests` and `metal_syntax_check` pass.
- **Stop if:** the syntax check reports a use.

### Step 5 — Reference path to the tests
- **Do:** move the three items unchanged to `tests/support/decal_constant_path.h` (C++ and MSL; it spells `inline`, `device` and the clamp itself, because `decal_apply.h` undefines its macros); add the include to the files that use them.
- **Green:** every decal case and MSL syntax ctest passes with no changed assertion.
- **Stop if:** a shader needs one of the three.

### Step 6 — One inverse
- **Do:** first run a scratch program (not committed) that prints the bits of the three functions for 100,000 matrices with column scales 1e-5, 0.01, 1 and 100, every eleventh with two equal columns (skip `decalBoxToWorld` there). Apply the template and run it again.
- **Green:** identical output at -O0 and -O2; `F16 41 T1` passes.
- **Stop if:** one bit differs.

## Verification
- Formal: `x ^ 0 = x`; truth tables of 4 and 8 rows are exhaustive. The bit equality of Step 6 is empirical; every operation keeps its operands and order with contraction off.
- CPU: full `phosphor_tests`, `metal_syntax_check`, ctests labelled `f16` (MSL syntax and Python). Device, coordinator: RF54-1 and RF54-2 with API validation.

## Done when
- `build/tests/phosphor_tests -tc="rf.54.*"` reports 1 case passed; `ctest --test-dir build -L f16` passes.
- `rg -n "decalKey|decalRowKey|decalMaterialRevision|DECAL_HISTORY_KEY|FLAG_HISTORY_KEY|decal-(custom|stale)-key|DecalSiteFacts|DecalSitePlan|UnsupportedReason|ParticleOrderMode::None" src shaders tests tools` and `rg -n "decalApplyConstant|decalBlendRow\(|DecalWhiteTexels" src shaders` print nothing.
- RF54-1 and RF54-2 pass.

## Rollback
Steps 2 and 3 are one commit; Steps 1, 4, 5 and 6 are one commit each and revert alone.

## Out of scope
- Slot filter: ticket 97. Particle kernels: ticket 86. Decal controls still called by shaders: kept.

## Cold-read answer key
- Files touched: the files of `owns`. First red test: `rf.54.sites`, true instead of false.
- Command that proves it: `build/tests/phosphor_tests -tc="rf.54.*"` and the two empty searches.
- Stops: `rows = false`; a changed surface; a control no longer judged; an accessor in use; a differing bit.
