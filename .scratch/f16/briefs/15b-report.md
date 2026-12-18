# Report 15b (engine side: CSM sun visibility on lit transparent fragments)

Status: written (ready script GREEN at 2b2c1cdf70). Branch f16/15b, slot f16-slot-B, base 7c53320d.

## Steps and commits
- Step 0: 33b (9f5ba83d), 14b (daa5d68c), 15a (ffbe66ec) ancestors of HEAD (exit 0). All named 15a anchors found by text; no 15b names present; test helper lines 29 / 191 match; shadows.metal four anchors found (lines 17, 430, 441, 535). No line drift recorded beyond those.
- Step 1 red: ccd16560 (tests/f16/15b.cmake, tests/test_transparency_lit_csm.cpp, stubs + final fields in transparency_pass_rules.h). `--red` recorded "2 failing tests at ccd165600b" (phosphor_tests, f16_15b_msl_transparency_lit_csm). The script printed no per-case messages, so I cannot quote three failing messages (count: 2 failing tests).
- Step 2 portable: c30bbdca (H1 complete). `F16 15b R*` 3/3 green (70 assertions); earlier-pin filter (15a R, 14a L, 14b V, 09a, 09b D, 13b I, 24 R5, 33b) 82 cases green.
- Step 3 shaders/module/lane: 2b2c1cdf (S1, S2, H2-H8). `F16 15b*` 8/8 green (150 assertions); wide earlier-pin filter 193 cases / 13841994 assertions, 0 failed; ctest of the six msl syntax tests (15b, 15a, 14a, 14b, 09b, 18b) all pass; `f16_build.sh f16-writer --target phosphor` exit 0.
- Step 4 ready: GREEN at 2b2c1cdf70 (lint, tidy, build, ctest release, ctest asan, shaders syntax_check_macos).

## Deleted lines (gate 15B-DELETED-LINES, git diff --numstat 7c53320d)
transparency_passes_lit.cpp 8/2, pipeline_cache.cpp 1/1, transparency_pass_rules.h 43/0, transparency_passes.h 20/0, transparency_passes.cpp 4/0, engine_f16_oit.cpp 6/0, cmake/App.cmake 1/0. Matches the brief (2 and 1).

## Deviations
None. Every hunk applied by hand with Edit at its context; no hunk re-located. The red commit's stubs were replaced by the final text in step 2.

## Not sure of
Nothing. I did not see the red failure messages (script prints only the count).

## Frozen for 15b1, 16, 17 and 19
- Descriptors: transparencyLitCsmDesc(lit, label), transparencyLitCsmMeshDesc(u32, u32 = TRANSPARENCY_BLEND) label "Transparency lit csm" (transparency_object / transparency_mesh / transparency_lit_csm_fs), transparencyLitCsmIndexedDesc label "Transparency lit csm indexed" (transparency_vs / transparency_lit_csm_fs); _vc twins via 14b's servedDesc: transparency_mesh_vc / transparency_vs_vc with transparency_lit_csm_fs_vc; nothing linked.
- Switch: TransparencyPasses::setSunCsm(bool) (lane: `transparency_ && !rt_ && options_.shadows == ShadowMode::CSM`, once in initF16Oit after setSunRaySource); sunCsm() = sunCsm_ && rt_ == nullptr (excludes sunRay()).
- Selection: requestLit / prewarmLit: `if (sunCsm()) {CSM} else if (sunRay()) {RT} else {lit}`.
- Bit: TransparencyFrameParams::sunCsm (lane copies sunCsm()); transparencyLitParams sets TRANSPARENCY_PARAM_SUN_CSM unless corrupt == TRANSPARENCY_CORRUPT_VISIBILITY.
- Bindings: bindSunCsmSlots(table) after bindSunRaySlots in both draws: TF_SHADOW = shadowParams_, TF_TEX_CASCADE0..3 = csmMaps_; textures resolved in bindFrame by prepareSunCsm(executor) (after prepareSunRay) through MetalGraphExecutor::texture, only when sunCsm() && drawEncoded().
- Graph: declareSunCsmReads(reads) after declareSunRayReads in addToGraph; reads (StageFragment, Usage::ShaderRead) of TransparencyDrawRefs::cascadeMaps in the "Transparency" pass; gated by sunCsm() && present() (not by the bit or drawEncoded); lane fills cascadeMaps = shadows_->readResources().maps only while sunCsm(). Profile shaders list uses transparency_lit_csm_fs when the maps are read.
- pipeline_cache.cpp runsShadeSurface names gained "transparency_lit_csm_fs" (the _vc twin through the suffix rule).
- No option, report field, GPU struct or slot added. New files: shaders/transparency_lit_csm.metal, shaders/shadow_csm_lookup.h (csmSurfaceVisibility(worldPos, geometricNormal, viewDepth, shadow, m0..m3)), src/platform/metal/transparency_passes_csm.cpp.

## Needs the GPU (T4)
CSM mesh pipeline (09b object/mesh stages, transparency_lit_csm_fs, 56-byte explicit imageblock) and CSM indexed pipeline (transparency_vs, ICB support) compile and pass imageblock admission for list bits 9 / 11 / 15, and their _vc twins; cascade maps written as depth attachments visible to the fragment after the Fragment -> Fragment queue barrier; ICB-executed draws (13b indexed draw, inheritBuffers) see argument-table textures 3-6 (14a R30; orchestrator's pre-fixed fallback if not); LIT-2 (p99 <= 1 %, max <= 3 % on lit-shadow@csm) and the visibility control failing it; shadow-signal precondition and determinism record (15b1); API + shader validation 0 messages, fallbackDraws == 0; forced Apple9; async-compute / graph-transients 0 ULP; identity of scenes without blended material and of blended scenes under --shadows off|rt or --rt on; shadows.metal / fog.metal byte-identical (CPU gate); f15 transmissive-shadow-*@csm keys; transient heap growth (graph.heap_bytes on lit-shadow-alpha1@csm, R8); metal-tt translation of the CSM pair (W10-R5); --debug-oit-burst with --shadows csm (R14).

## Ready-script output
lint, tidy, build f16-writer / f16-writer-asan, ctest release, ctest asan, shaders syntax_check_macos, then `f16_ticket_ready 15b: GREEN at 2b2c1cdf70`.

## Rules
No rule broken. One remark: I ran the doctest binary once with `-sf=nothing` (a filter option that skipped all cases, harmless) and with `-q` / `-nv`; no `-nr`.
