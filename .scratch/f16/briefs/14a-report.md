# Brief 14a report — status: written (ready script GREEN at 1867e32545)

## Orchestrator amendments applied
1. `allow_test_change` for `tests/test_transmission_route.cpp` is ONE range `685-701` (git emits one hunk across the unchanged blank line 694; the first ready run stopped at scope on this brief defect).
2. clang-tidy `bugprone-suspicious-missing-comma` at `tests/test_transparency_lit.cpp:493` (P7's `if(loading){...}` needle, two adjacent literals): fixed by joining them into ONE literal on one line (form (a), no NOLINT); the needle is byte for byte identical, no assertion changed. `F16 14a P7*`: 1 case, 14 assertions passed after the change.

## Steps and commits
- Step 0: all anchors as stated; `tools/f16_keys/24.py` does NOT exist at the base (R29; not touched).
- Step 1 red `5ce008a0`; `--red` recorded "2 failing tests at 5ce008a03b" (phosphor_tests, f16_14a_msl_transparency_lit). Doctest at red: 16 cases failed / 0 passed (L1-L4, P1-P8, S1-S4), 68 failed assertions. Messages: L1 `CHECK( d.kind == pipe::PipelineKind::Mesh ) is NOT correct! values: CHECK( 0 == 2 )`; P7 `REQUIRE( code.find("voidTransparencyPasses::bindLitSlots(") != std::string::npos ) is NOT correct!`; S2 `REQUIRE( selectTransparentLights(lights, glm::vec3(0.0f), 8, 5u, false, out, sunOut) ) is NOT correct! values: REQUIRE( false )`.
- Step 2 portable (H1, H2, all T4 test lines) `54420584`: `-tc="F16 14a L*,F16 14a S*,F16 09a*,F16 13b I*,F16 24 R5*"` 35 cases / 901 assertions passed.
- Step 3 shaders, module, host, lane (S1, S2, H3-H10) `4fc1b6c5`: `-tc="F16 14a*,F16 09b*,F16 10 *,F16 13b*,F16 24*"` 103 cases passed, 0 failed (13795701 assertions); ctest `f16_14a_msl_transparency_lit|f16_09a_msl_transparency|f16_09b_msl_transparency_draw` 3/3; `--target phosphor` exit 0.
- `3cfb340f` WIP (blocked) commit (the earlier report); `1867e325` tidy fix (above).
- Deleted-line counts vs 1865e01c: test_transparency_draw 14, test_transparency_pass 1, test_overflow_indexed 14, test_transmission_route 22 (as the brief).

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders (syntax_check_macos.sh)
f16_ticket_ready 14a: GREEN at 1867e32545
```

## Addendum: gate 14A-DELETED-LINES fix (orchestrator message 3)
`transparency_passes.h` showed 7 deleted lines instead of 5: my H3 edit had trimmed the alignment spaces of the untouched member line
`    MetalContext&                      context_;` (117). Restored byte for byte from the base in commit `5a21ccd0`
("14a: restore the context_ member alignment (H3 leaves that line unchanged)"); `git diff --numstat b3bb4812` of the file is now 40 added / 5 deleted.
No other change. Ready rerun (lint, tidy, builds, ctest release and asan, shaders):
```
f16_ticket_ready 14a: GREEN at 5a21ccd06e
```


## Deviations
T4's source-scan test lines (09b2 D7 b', 13b P2 b/c, 24 R11(c)) were applied in the step-2 commit rather than step 3 (same files as step-2 lines); green after step 3. No rule broken. Nothing I am unsure of.

## Frozen for 14a1, 14b, 22 and 24b1
- `TRANSPARENCY_FRAGMENT_ARGS(StageIn)` (shaders/transparency_shading.h; frozen list of 02's slots; the stage-in type is the only parameter).
- `transparencyLitMeshDesc(u32 union, u32 listBits = 1)`: label "Transparency lit", functions {transparency_object, transparency_mesh, transparency_lit_fs}; `transparencyLitIndexedDesc`: label "Transparency lit indexed", {transparency_vs, transparency_lit_fs, ""}; constant 28 = listBits | 8 (9, 11, 15); constant 22 = lobe union (`union & MATERIAL_FEATURES_ALL`, absent for 0).
- `transparencyRequestList()` = 09a's three; `setListBits` only stores (0 ignored); `requestLit(loading, union)` called right after every `requestAll` (both lane sites, only when `transparentKernelsWanted`) creates the dummies on first call and requests the (union, bits) pair once with the caller's loading flag, waiting for both when loading (R22, R23); `litReady()` = both pipelines of the drawn pair final with objects and the dummies exist.
- `--debug-transparency-corrupt sun` drops the sun record: `sunIn` if it indexes the light list, else the first directional light (R10); `selectTransparentLights` returns false (engine list bound unchanged) when at most 8 local lights and no sun dropped.
- Added: `SceneRenderer::frameConstantsData()`, `VisibilityRenderer::lightingParams()`, `transparencyLitParams`, `transparentFrameConstants`, `TransparencyFrameParams` lighting fields. No option, report field, struct or graph access was added.

## Needs the GPU (T6)
Pipeline compile/link across the two modules for bits 9/11/15 with the explicit imageblock; ICB commands seeing argument-table texture bindings 1-6; 13b1 `ovf-pair` keys through the lit fragment (R26); LIT-1 (p99 <= 1 %, max <= 3 %) and its control (max > 3 %); lit-limit-12 == lit-limit-8ref at 0 ULP and != lit-limit-7ref; 09b OIT rigs through the lit fragment; raster-order gate `--debug-oit-skew 2000`; forced Apple9, `--rt on`, async-compute and graph-transients identity; API + shader validation 0 messages, fallbackDraws 0, GPU allocations 0; dummies' residency; absence (`memory.categories`); identity of scenes without a blended material; archive update and the F7/F8 metal-tt hazard (R21); D2 band; R18 pre-measurement.
