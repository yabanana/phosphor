# Report — brief 14b (engine side, lit transparent variants)

Status: written, ready script GREEN at a38b4ef814 (code commit). Slot f16-slot-A, branch f16/14b, base 7b86268e.

## Step 0 record
- 12 (0f90b095) and 22 (1e03a4e1) are ancestors of HEAD; 15a not merged (no `15a: merge` subject in the last 40).
- The rg printed exactly the 21 lines of the brief, no line drift (test_transparency_lit.cpp 512, 514, 519, 638, 643 etc. as listed).
- `fd transparency_lit_vc` found nothing; T3 base texts and H2 anchors (forward_variants.cpp:150, :161) matched.
- Base lines: `transparency_lit_fs` transparency_lit.metal:20; `transparency_mesh` transparency_draw.metal:125; `transparency_vs` :160; 12's `admitted` :166 and :196.

## Steps and commits
1. Red: e1e73426 (T1, T2, inert stub of transparencyLitMask). `-tc="F16 14b*"`: 10 cases, 0 passed, 10 failed (29 assertions failed). Sample messages: V1 `CHECK( 0 == 2147483648 )`; V2 `REQUIRE( 1 == 2 )` (tt.constantCount); P1 `REQUIRE_FALSE( vc.empty() )` (module missing). `--red` recorded 2 failing tests at e1e7342696.
2. Portable: fd0d15e5 (H1 complete, H2, L1 lines of T3). V*: 4/4 green; 14a L / 13b I / 24 R5 / 09b D / 38b2 / COLOR_0 / 12 filter: 64 cases green.
3. Shaders and host: a38b4ef8 (S1, H3, H4, H5, T3 P7/P8, test_blend_gate, test_transmission_route). `F16 14b*`: 10 cases / 148 assertions green; 14a/09b/12/13b/22/24 filter: 113 cases / 31856 assertions green; ctest f16_14b_msl_transparency_lit_vc, f16_14a_msl_transparency_lit, f16_09b_msl_transparency_draw passed; `f16_build.sh f16-writer --target phosphor` exit 0.
4. Green: ready script GREEN at a38b4ef814 (see output below). This report commit follows.

## Deleted lines (git diff --numstat 7b86268e)
transparency_pass_rules.h 2, forward_variants.cpp 0, transparency_passes.h 3, transparency_passes_lit.cpp 3, engine_f16_oit.cpp 4, test_transparency_lit.cpp 9, test_blend_gate.cpp 4, test_transmission_route.cpp 1 — all equal to gate 14B-DELETED-LINES.

## Deviations
- At the red step V3 FAILED (brief says it passes): its control `canonicalString(transparencyLitMeshDesc(0x40000000u, 1u)) != litMesh14a(0u, 1u)` is equal with the stub (the stub masks the marker out). Expected consequence of the stub; V3 is green from step 2. Test text unchanged. Red set reported by the ready script is unaffected (phosphor_tests and the msl ctest).
- Nothing else. No rule broken. `-r=summary` printed no summary line once; reran with the default reporter.

## Not sure of
- Nothing found. The CPU gates 14B-* of the brief were not run by me (orchestrator's).

## Frozen for 14b1 / 15a
- `transparencyLitMask(u32 pipelineUnion)` = `pipelineUnion & (MATERIAL_FEATURES_ALL | FEATURE_UNION_TEXTURE_TRANSFORM | FEATURE_UNION_VERTEX_COLOR)` (0x1FF | 0x80000000 | 0x40000000).
- `transparencyLitMeshDesc` / `transparencyLitIndexedDesc` return `pipe::forward::servedDesc(d, transparencyLitMask(featureUnion))`. Labels "Transparency lit" / "Transparency lit indexed". Union 0x40000000, bits 1: constants {28:9, 27:1}, functions mesh {transparency_object, transparency_mesh_vc, transparency_lit_fs_vc}, indexed {transparency_vs_vc, transparency_lit_fs_vc, ""}. Union 0x80000000: {28:9, 26:1}, base names. Bits 3 -> 28:11, bits 7 -> 28:15 (lobe constant 22 between 28 and 26 when lobes set).
- applyVertexColorTwins: new flags `transparentMesh`, `transparentIndexed`.
- Shader module `shaders/transparency_lit_vc.metal`: `TransparencyVertexOutVC`, `transparency_mesh_vc`, `transparency_vs_vc`, `transparency_lit_fs_vc`, `TransparencyMeshVC`.
- `requestLit` (`litMask_`), `prewarmLit` and `litReadyFor` (`mask`) key with `transparencyLitMask(featureUnion)`; the lane passes `store_->pipelineFeatureUnion()` at engine_f16_oit.cpp's four sites (:106, :134, :135, :224; local keeps the name `featureUnion`).

## Needs the GPU (orchestrator's battery)
Compile/link/imageblock admission of the four new pipelines (mixed-module object/mesh payload); ICB run of transparency_vs_vc; LIT-1 on vc-lit-blend and controls; vc-unlit-blend and lit-textured-tt acceptance; report-only statistics; forced Apple9, --rt on, async-compute, graph-transients identity; API + shader validation, fallbackDraws == 0, GPU allocations 0; identity (a)/(b); D2 PIPELINES line; metal-tt probes and archive under W10-R5.

## Ready-script output (tail)
```
f16_ticket_ready: 20:23:51 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 20:23:52 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 20:24:17 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 20:24:18 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 20:24:24 ctest release
f16_ticket_ready: 20:28:36 ctest asan
f16_ticket_ready: 20:34:34 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 14b: GREEN at a38b4ef814
```
Red run: `f16_ticket_ready --red: recorded 2 failing tests at e1e7342696`.
