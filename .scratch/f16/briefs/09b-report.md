# Report 09b (part A): row maths, transparent stream module, unlit pipeline request

Status: written. Ready script GREEN at a5032c24b4 (`f16_ticket_ready 09b: GREEN`). Nothing was run on a GPU.

## Commits
- Red: 624c108b (inert stubs, both test files, tests/f16/09b.cmake). `--red` recorded "1 failing tests at 624c108bbc". Failing messages (doctest binary on the red build):
  1. `test_oit_rows.cpp: CHECK( empty.t == 1.0f ) is NOT correct! values: CHECK( 0 == 1 )`
  2. `test_oit_rows.cpp: CHECK( oitInFront(0.5f, 0.5f) ) is NOT correct! values: CHECK( false )`
  3. `test_transparency_draw.cpp: FATAL ERROR: REQUIRE_FALSE( text.empty() ) is NOT correct!` (D6, module file missing); also D3: `CHECK( s.skippedDraws() == 3u )  values: 0 == 3`.
- Step 2 (portable): 92c42fa8. `oit_rows.h`, descriptor, skew word, accounting, graph reads; H1 R1-R7 V1 P1 O1-O3 D1 D2 D3 D4 D5 green (D1b not yet, expected).
- Step 3 (shader): a5032c24. `shaders/transparency_draw.metal`, the request-list line, `tests/test_transparency_pass.cpp:539` (3 -> 4), the ctest `f16_09b_msl_transparency_draw`; D1b and D6 green; `ctest -R f16_09b` passes; `f16_build.sh f16-writer --target phosphor` (metallib) built.
- Step 4: this report.

## Deviations
- None from item 1, item 2 or item 3 texts. The module's text from `constant uint OIT_SKEW_MAX` equals the brief's (D6 a passes); `xcrun metal -fsyntax-only -Wall -Werror` clean without changes.
- Red stub of `addTransparencyPasses` carried a `(void)draw;` line; removed in step 2.
- Test-side choices not spelled out by the brief: O1's ROI tie band also detects a fragment hit slightly behind the opaque limit (hit searched to `tLimit * 1.0001`, kept only when `t <= tLimit`); the floor of `statsOf` is the mean of the reference in use over the ROI; D5 uses a test-local `World` / `passWantedFor`.

## Deleted-line counts vs base e4ce30c2cf
transparency_pass_rules.h 2; tests/test_transparency_pass.cpp 1; every other tracked file 0 (new files only: oit_rows.h, transparency_draw.metal, tests/f16/09b.cmake, test_oit_rows.cpp, test_transparency_draw.cpp).

## MESSAGE numbers
- P1: sets 10000, sets with n >= 2: 7363, reverse-order bound violations 7358 (99.9 %; bound check on the forward order: 0 violations; rows and pixels identical in every permutation).
- O1 (stride 2): planes-1 covered 205560, ROI 205560, p99 0, max 0, not-premultiplied control max 0.641136; planes-2 covered 230400, ROI 230400, p99 0, max 0, submission control 0.0917243; planes-3 covered 230400, ROI 230391, 0 / 0, control 1.12896; planes-4 covered 230400, ROI 230391, 0 / 0, control 0.847338; occluded covered 202090, ROI 202086, 0 / 0, control 1.01962.
- O2: exact-tie pixels 0; oit-planes-4/dup=1 differs on 205560 pixels; all six other orders bit-identical on tie-free pixels.
- O3 (stride 4): pixels with more than 4 fragments 25120, p99 0.0766033, max 0.0943013 (approximate, not gated); ROI 25664, max 0.000389023.

## Not sure of
- test_oit_rows.cpp preview(): the backdrop row formula and the column-major reading of `modelMatrix` are the brief's; they reproduce the brief's control maxima, so I consider them right.
- Doctest file lines reported by doctest are larger than the source line count I wrote; no effect.

## For part B (09b1), exactly as implemented (src/renderer/transparency_pass_rules.h)
- `inline constexpr u32 TRANSPARENCY_UNLIT_PIPELINE = TRANSPARENCY_BASE_PIPELINES;` (3); `transparencyUnlitMeshDesc()`; the request list has 4 entries, the unlit one last, label "Transparency unlit", functions {transparency_object, transparency_mesh, transparency_unlit_fs}, mesh limits {32,128,384,32}, output RGBA16Float, sample length 56, constant 28 = 9.
- `TransparencyFrameParams::skewIterations` (copied by `transparencyParams`).
- `TransparencyPassState`: `bool drawEncoded() const`, `u64 skippedDraws() const`, protected `void updateDraw(bool drawReady)` (call once per frame after `update()`), `fill` sets `deferredDraws = skippedDraws_`.
- `struct TransparencyDrawRefs { rg::BufferRef sceneData; rg::BufferRef frameLists; rg::TextureRef hiz; }`; `addTransparencyPasses(graph, state, hdr, depth, raster, composite, const TransparencyDrawRefs& draw = {})`. Reads: sceneData ShaderRead Object|Mesh|Fragment, frameLists IndirectArgs Object|Mesh, hiz ShaderRead Object; profile shaders switch to six names when `frameLists` is valid.
- Shader entry points in `transparency_draw.metal`: `transparency_object` (buffers 2, 3, 9, 10, 11, 12, texture 0), `transparency_mesh` (buffers 0, 1, 2, 6, 7, 8), `transparency_unlit_fs` (buffers 3, 5, 17; reads `p.skewIterations`; texture handles via `TransparencyTextureHandle`), `transparency_vs` (indexed twin, buffers 0, 1, 2, 3, 6; reads constant 28 through `kTransparency`).
- Row maths: `oitInsert(OitRows, OitRow)` in `src/renderer/oit_rows.h`; the staging operand of `transparentListRuns` is untouched.

## Needs the GPU
"Transparency unlit" compiles, links and becomes final on a scene declaring a blended material (the load-time wait does not hang) and the cache logs `Pipeline Transparency unlit: imageblock sample length declared 56, reported 56`; part A's product identity (+1 PIPELINES request on such scenes, nothing else); the metallib build of the new module on a full macOS build (the `phosphor` target built here and `syntax_check_macos.sh` passed in the ready run); the archive update for the three functions (RA6); everything of 09b1.

## Ready output (tail)
```
f16_ticket_ready: lint, tidy, builds (f16-writer, f16-writer-asan), ctest release, ctest asan, shaders: tools/syntax_check_macos.sh
f16_ticket_ready 09b: GREEN at a5032c24b4
```

Rules: no GPU process, no heredoc, no cp/mv/rm; I ran the red, step and ready commands in the background and made no calls while they ran.

The draw and the unstaging are brief 09b1; the runner keys are brief 09c.
