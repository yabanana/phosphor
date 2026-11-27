# Brief 39 report (engine side: textured decals with analytic gradients) - STATUS: written (ready script GREEN at 42780a76)

## R24 change (after the stop below)
Orchestrator amendment R24 allowed `tests/test_decal_sites.cpp:711`. Done exactly as R24 says: new `constexpr std::string_view kBlockQuadControl` after
`kBlockGuideRevision` (item 6's block byte for byte), line 711 now ends `..., kBlockGuideRevision, "\nd\n", kBlockQuadControl, "\ne\n"});`. No other existing
line changed. Commit `6cf60603` (step 5 completion). `F16 38b1*` and `F16 39*` green afterwards (0 failed). A first full ready run was RED at tidy
(`bugprone-throwing-static-initialization` on four static `std::string` / `std::vector<std::string>` constants of `tests/test_decal_texture.cpp`: `kSamplerLine`,
`kSampleLine`, `kQuadBlock`, `kSetBitsLine`); fixed in `42780a76` by making them `constexpr std::string_view` / `std::to_array<std::string_view>` (no assertion changed).
Final full ready run: `f16_ticket_ready 39: GREEN at 42780a763b` (lint, tidy, both builds, ctest release, ctest asan, shaders `syntax_check_macos.sh`).
Commits after the WIP: `6cf60603`, `42780a76`.

## Why it had stopped (history)
Brief rule: "Stop and report (commit `39: WIP (blocked)`) if ... an existing test line beyond those of R13 would have to change."
After step 5 (item 6's block added to `shaders/visibility_resolve.metal`), with R13's `tests/test_decal_sites.cpp:322` (`kResolveDecalBlocks = 4`),
exactly two assertions fail, both in the EXISTING case `F16 38b1: the scanners flag their canaries` (`tests/test_decal_sites.cpp:712` and `:716`):

    CHECK( resolveProblems(sites).empty() )                                              // :712
    CHECK( resolveProblems(cat({sites, "    if (surface.pixel == pixel) {}\n"})).empty() )  // :716

Cause: the synthetic text `sites` (`tests/test_decal_sites.cpp:711`, `cat({"a\n", kBlockSite, "\nb\n", kBlockSite, "\nc\n", kBlockGuideRevision, "\nd\n"})`)
holds 3 decal blocks; `resolveProblems` (`:591`) now demands `kResolveDecalBlocks` = 4, so its positive canary reports "block count".
The real `visibility_resolve.metal` passes the real scan (`F16 38b1` A11 (b) on the file is green). R13 / `allow_test_change` list `:322` but not `:711`.
Needed fix (one line, orchestrator to decide / put in `allow_test_change`): `tests/test_decal_sites.cpp:711` gets a fourth block, e.g.
`const std::string sites = cat({"a\n", kBlockSite, "\nb\n", kBlockSite, "\nc\n", kBlockGuideRevision, "\nd\n", kBlockQuadControl, "\ne\n"});`
with a new constant `kBlockQuadControl` holding item 6's block text (or any `#ifdef PHOSPHOR_DECAL_MODULE ... #endif` block). `oneSite` (`:713`) stays a count failure.
Nothing else is red: the ready script was NOT run (blocked before step 6).

## Steps and commits (branch f16/39, base ffb220f7)
- Step 0 (no commit): `phosphor_variants` built; the four modules compiled to `build/39-scratch/air-base/` (all succeeded; only the usual texXf* unused-function warnings). Anchors of "Code at the base" checked by name; no anchor missing (line numbers not re-verified one by one; every named symbol was found where the brief says).
- Step 1 (red) `c6589b15`: tests/f16/39.cmake (doctest source only), tests/test_decal_texture.cpp (T1, T3-T8), Python class `TexturedDecalText` (8a: FETCH_LINE, LOOP_CALL, HOOK_CALL), inert stubs (decal_math.h, decal_apply.h, decal_validation.h fields/members). `--red` recorded: "recorded 2 failing tests at c6589b15c0" (phosphor_tests and f16_38b1_decal_module_python).
  Red doctest run (F16 39*): 10 test cases, 0 passed, 10 failed, 39 failed assertions. Three messages:
  - `test_decal_texture.cpp:326: ERROR: CHECK( worst <= 1.0e-3 ) is NOT correct!` (T1, stub zeros)
  - `test_decal_texture.cpp:524: FATAL ERROR: REQUIRE( calls.size() == 2u ) is NOT correct!` (T6: no fetch call)
  - `test_decal_texture.cpp:709: FATAL ERROR: REQUIRE( names.size() == 36 ) is NOT correct!` (T8: 29 names); T4 end-to-end / T8 specs / T8 store threw `Unknown decal validation scenario: decal-textured`.
- Step 2 `90466176`: items 1, 2 (gradients, textured loop, wrapper), `tests/f16/msl/39_decal_texture.metal` + three ctests, T2. T1-T7 green (T4 end-to-end and T8 needed step 3). `f16_38b1_msl_decal_apply|f16_42_msl_decal_key|f16_37_msl_decals|f16_39_*` 6/6 passed; `F16 38b*`, `F16 42*` green.
- Step 3 `cc174872`: item 8 (seven rigs, tex=1, T1/T2 textures, receiver box, setup/createDecals/teardown), T8, T9, R13 count lines. `F16 39*` green.
- Step 4 `4bb9ea28`: items 3, 4, 5, T11 (a) (b) (d), R13 lines of test_decal_sites (:540, :609, :718-722 + insertion) and test_decal_probe (:1436, :1481, :1533, :1536), Python :103/:138/:158. `phosphor` target built; ctests `f16_38b1_msl_decal_module`, `f16_38b2_msl_exact_decal_module`, `f16_38b1_decal_module_python` passed; doctests `F16 39*,38*,42*,37*` all green (81269 assertions, 0 failed).
- Step 5 (WIP commit `39: WIP (blocked)`, this commit): items 6, 7, T10, T11 (c) (e), QUAD_LINE in (8a), class (8b), `test_decal_sites.cpp:322`, Python `:31`. One build round of `phosphor` and one of `phosphor_tests` (item 12's trigger not reached). Module ctests passed (6/6: `f16_38b1_msl_decal_module`, `f16_38b2_msl_exact_decal_module`, `f16_38b1_decal_module_python` with 7 added / 1 changed / 0 deleted, `f16_39_msl_decal_texture`, `f16_39_ir_fp_strict`, `f16_39_ir_fp_strict_control`). Doctests: 142 cases, 141 passed, 1 failed (the two assertions above, 81297 assertions, 2 failed). T10 and T11 (c) (e) pass.
  The four `cmp` results of step 5 (air-base vs air-head, done after the step 5 edits): material_passes IDENTICAL, material_passes_exact IDENTICAL, forward_overflow_skip IDENTICAL, decals IDENTICAL.

## Numbers the tests printed
None printed (no MESSAGE output). Worst relative errors are not logged; T1/T3/T4 thresholds (1e-3, 1e-6, 1e-5, 1e-3) all hold with the brief's literals unchanged.

## Deviations
1. T4's end-to-end part ("D1 of decal-textured", needs the rig) is its own TEST_CASE (second case named `F16 39 T4: ...`); it is red until step 3, so step 2 was green for every other T1-T7 case only.
2. T2 is written in step 2 (not in the red commit): it passes against the inert stubs.
3. T9 includes two extra accepted commands beyond the brief's list (`decal-textured-away` extras, `cost-decals/tex=1` in the ticket-37 budget command; the first attempt with the frozen R command was refused by the launcher because `--reflections off` needs `--lighting-denoise custom` for a cost scenario, so the budget command of `test_decal_mask.cpp:costArgs` is used).
4. T11 predicates are written without including other test files (own copies of `readSource`, `codeLines`, `wordCount`); (c)/(e) use trimmed-line predicates with typed block lines.
5. The rig-count line edits used `replace_all` for the lines identical at two places (R13 lists both).
6. The `:711` canary line needed R24 (resolved above).

## Not sure about
- `tests/test_decal_texture.cpp` `planeSamples` skips a sample after 64 failed normal draws (never happens in practice; T1 checks `samples.size() == 10000`).
- clang-tidy passes in the final ready run.
- `src/testbench/decal_validation.h` private members `baseTexture_` / `ormTexture_` were unused in the red commit (a possible `-Wunused-private-field` at red); used from step 3.

## For brief 39b and ticket 41 (names exactly as implemented)
- Rigs in `kAll` order 29-35: `decal-textured`, `decal-textured-mirrored`, `decal-textured-away`, `decal-textured-unlit`, `decal-textured-clustered`, `decal-textured-1x1-unlit`, `decal-textured-1x1-restir`; `cost-decals/tex=1` (one field only: `cost-decals/bg=1/tex=1`, `tex=2`, `tex` refused).
- T1 (sRGB) at bindless index 4, T2 (linear) at 5 (after the four default textures), 256 x 256; 1x1 rigs: 1 x 1 white at 4 (sRGB) / 5 (linear). Decals D0..D3 (sort orders 0..3): D0 (1.8, 0, 3.2) size (3.2, 3.2, 0.6) R_x(-90); D1 (0, 0, 0.5) (2, 2, 0.6) R_y(20) R_x(-90); D2 (-1.5, 0, -1.2) (3, 3, 0.6) R_x(-90); D3 (2.2, 0.3, 0.5) (1.6, 1.6, 1.4) R_x(-90); factors 1, opacity 1, channels 29. Receiver box: `generateCube(0.5f)` scaled (1, 0.5, 1) at (2.2, 0.25, 0.3). `-away` shifts centres by (0, -50, 0); `-mirrored` floor scale (-1, 1, 1).
- `DecalScenarioSpec`: `tex`, `decalTextures` (`DecalTextureSet::{None, Procedural, White1x1}`), `receiverBox`.
- Maths (src/renderer/decal_math.h): `DECAL_GRAZING_COS` 1e-4, `DecalPositionGradients{dPdx, dPdy, normal, grazing}`, `DecalUvGradients{dx, dy}`, `decalDot`, `decalFacingNormal`, `decalPositionGradients(p, ng, px, py, eye, ray00, rayDx, rayDy)`, `decalUvGradients(row, g, mipScale)` (grazing: dx = (1, 0), dy = (0, 1), no mipScale).
- Loop (src/renderer/decal_apply.h): `DecalTexel`, `DECAL_ORM_CHANNELS` (28), `decalWhiteTexel`, `DecalWhiteTexels`, `decalRowWeight`, `decalBlendRowTexel`, `decalNoGradients`, `decalFrameGradients(f, p, ng, eye, px, py)`, `decalQuadGradients(p, px, pxValid, py, pyValid)`, `decalFactorSurface(m)`, `template decalApply<Fetch>(rows, count, mask, worldPos, s, keyed, g, mipScale, fetch)` (THE loop; 41's slot test goes before `const DecalVec3 local = decalLocal(row, worldPos);`), `decalApplyConstant` (white wrapper). Macro `DECAL_APPLY_THREAD`.
- `shaders/decal_texture.h`: `kDecalSampler` (linear, mip linear, clamp_to_edge), `DecalTextureTable`, `DecalTextureFetch`. Hook signature: `applyDecalParameters(in, frame, textures, baseColor, roughness, metallic, occlusion)`.
- Control: `pipe::forward::setDecalDebugBits(u32)` / `decalDebugBits()`; `withDecals` gives the guides twin 29 = 1 | bits (513 under `quad-derivatives`), every other descriptor 1. Lane log once: `Decals: the guides kernel applies decals with 2x2-quad UV differences (--debug-decals-corrupt quad-derivatives, ticket 39)`.
- Python: `ADDED_HUNKS = 7`; `FETCH_LINE`, `QUAD_LINE`, `LOOP_CALL`, `HOOK_CALL` and class `TexturedDecalText` (8a, 8b). 41 changes `LOOP_CALL` and `tests/test_decal_probe.cpp:1481/:1533/:1536` if it adds a loop argument.

## Needs the GPU
DEC-5 on `decal-textured` (guide-albedo, guide-material, ROI_edge) and its control `quad-derivatives`; DEC-6 textured and its control `no-overflow`; `-mirrored`, `-clustered`, forced Apple9, async, transients, MetalFX temporal on `-unlit`; the 1x1 pairs (0 px); the alpha edge against `-away` (0 ULP); that the decal module's pipelines compile on the device, sample the decal textures and that the GPU's `gradient2d` LOD matches the reference rule; the control twin (29 = 513) compiling and acting; the textures' residency and mips on the device; `GPU allocations` 0; validation layers; the identity battery (`tools/f16_exact.sh` 5 PFM, `visual_check`, DEC-1/2/3 0 ULP against pre-39 captures, Sponza `PIPELINES` count, `archive_check`, `hitch_check`); the budget on `cost-decals` and `cost-decals/tex=1`.

## Ready script
`--red` run at c6589b15 (above). Full run at 42780a76:

    f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders: bash tools/syntax_check_macos.sh
    f16_ticket_ready 39: GREEN at 42780a763b

(The preceding run was RED at tidy only, see "R24 change".)

The runner side (reference, backend, keys) is brief 39b; the archive build and the device gates are the orchestrator's.
