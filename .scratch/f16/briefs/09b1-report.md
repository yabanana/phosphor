# Report 09b1 (part B of ticket 09b): the transparent draw and the unstaging

Status: written. Ready script GREEN at 408b45a415 (lint, tidy, both builds, ctest release and asan, `tools/syntax_check_macos.sh`). Nothing ran on a GPU.

## Commits
- Step 0: all checks passed (four names in `transparency_pass_rules.h`, `shaders/transparency_draw.metal` present, the two B4 base lines identical, part A's report declares no deviation touching the brief).
- Step 1, red: 16bf012a (D5c, D7, D8 appended to `tests/test_transparency_draw.cpp`; inert `transparencySkipWarning(bool, bool, bool&)` returning false). `--red` recorded "1 failing tests at 16bf012a2a". Failing messages:
  1. `test_transparency_draw.cpp:1071: CHECK( transparentListRuns(f, 0) ) is NOT correct!` (D5c, staged rule)
  2. `test_transparency_draw.cpp:1221: CHECK( encodeRasterOk(code) ) is NOT correct!` (D7 a, text missing)
  3. `test_transparency_draw.cpp:1291: CHECK( transparencySkipWarning(wanted[i], encoded[i], warned) == expectedWarn[i] ) is NOT correct!` (D8, stub)
- Step 2, code and unstaging in one commit: 408b45a4 (B1-B5 and B4's two test changes). `-tc="F16 09b*,F16 08 T10:*,F16 09a G:*,F16 13a S1:*,F16 13a S7:*"`: 40 test cases, 28365 assertions, all pass. `f16_build.sh f16-writer --target phosphor` compiles.
- Step 3: this report.

## Deleted-line counts vs be7ae2d0da (gate 09B1-DELETED-LINES)
transparent_list.h 1, transparent_list.cpp 1, transparency_pass_rules.h 0, transparency_passes.h 1, transparency_passes.cpp 2, engine_f16_oit.cpp 3, mesh_renderer.h 0, mesh_renderer_transparent.cpp 0. Tests: test_transparent_candidates.cpp T10 case (allowed hunk), test_transparency_pass.cpp line 825 (allowed hunk). No shader, engine.cpp/h, CMake or tools file changed.

## Deviations
- None from B1-B8 / RB1-RB7. The brief gives `transparencySkipWarning`'s stub without parameter names; the real one has them as written in B5.
- D7 predicates take the stripped, whitespace-free text and return false on a missing anchor (no out-of-bounds read); canaries call a `damage()` helper that REQUIREs the anchor exists exactly once. Canaries implemented: raster call moved after the resolve state, call twice, clockwise restore before the draw, `setCullMode` after the bind, depth-state call removed, `updateDraw` before `update`, `drawReady` operand removed, `warning text altered`, `scene_.kernelsReady()` removed, one slot line removed, `transparentArgsAddress` without the ready operand, lane skew line removed. D7 e does not scan `overflowSkipRuns` in the lane (the brief does not list it).
- Rule breaches: one early read-only command used `cd <slot>` with a `2>/dev/null` redirect and a `head -0` (a rg/sed lookup; wrote no file). The red build and later builds were run plain.

## Not sure of
- Nothing at file:line level beyond the device checks. `drawReady()` requires `depthTest_`, which exists only after the first `requestAll`; it is created inside `if (handles_.empty())` as the brief prescribes.

## Needs the GPU (B8)
An explicit imageblock in a MESH pipeline's fragment (S2 / S3 used vertex pipelines; the ticket's timebox fallback); OIT-1 on the five rigs and OIT-2 on the seven orders against 05's reference; the exact-tie precondition on 05's float32 snapshot; the mesh-path raster-order gate (`--debug-oit-skew 2000` == plain, 0 ULP) and its nested-struct control; the object stage's culling on device (`--debug-meshlets 1` green on the rigs); the facing rule on device rasters; the depth test against the opaque depth; the depth state kept for the resolve; API + shader validation (one winding set and one restore, no cull-mode call, table rebound at Object | Mesh | Fragment) and the R10 control; `fallbackDraws == 0`; GPU allocations 0 in measured frames; readiness at load and the skipped-draw count / warning without `--pipeline-sync` on a run-time edit; the product-frame image of the blended rigs and corpus models; the interim overflow frame; forced Apple9, `--rt on`, `--debug-async-compute`, `--debug-graph-transients`, MetalFX temporal; the cost; the archive (+1 descriptor), `archive_check`, `hitch_check`, `variant_check`. The orchestrator adds `^\[WARN\].*Transparent draw skipped: ` to `tools/testdata/metal_log_allowlist.txt` at merge.

## Frozen for brief 09c
- `transparentListRuns(facts, debugMeshlets)` returns `transparentListWanted(facts);` (product frames run the list; the second parameter is dead). `overflowSkipRuns` unchanged (13a's operand stays).
- Report fields a rig capture carries: `transparency.pass_present`, `transparency.deferred_draws` (= `skippedDraws()`), `transparency.deferred_frames_total`.
- Log lines: `Pipeline Transparency unlit: imageblock sample length declared 56, reported 56` (09a's cache line) and the RB2 warning `Transparent draw skipped: the Transparency pass or its draw is not ready; blended instances are not drawn` (once per episode).
- No capture option, rig or scenario changed: the six keys of `tools/f16_keys/04.py` capture as planned. New names: `MeshRenderer::transparentDrawReady()`, `bindTransparentDraw(table)`, `transparentArgsAddress()`, `hizFinalRef()`; `TransparencyPasses::setDrawSource`, `drawReady()`, `encodeTransparentDraws(enc)`; `transparencySkipWarning(wanted, drawEncoded, warned&)`. Metal API signatures used (metal-cpp MTL4RenderCommandEncoder.hpp): `drawMeshThreadgroups(GPUAddress, Size, Size)`, `setArgumentTable(const ArgumentTable*, RenderStages)`, `setFrontFacingWinding`, `setRenderPipelineState`; all already used in the tree.

## Ready output (tail)
```
f16_ticket_ready: ... ctest release
f16_ticket_ready: ... ctest asan
f16_ticket_ready: ... shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 09b1: GREEN at 408b45a415
```
