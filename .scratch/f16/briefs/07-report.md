# Ticket 07 report (writer, slot B, branch f16/07)

Status: written. The ready script is GREEN at 618b4ca8c6 (scope, tests, lint, tidy, both builds, both ctest runs, shaders incl. `tools/syntax_check_macos.sh`, hygiene).

## Steps and commits
- Step 0: scratch MSL including `renderer/oit_layout.h` (with `static_assert(sizeof(OitBlendingArray)==48)`) passes `xcrun metal -fsyntax-only -std=metal4.0 -I src`; the final `shaders/imageblock_probe.metal` also passes it.
- Step 1 red, 8cc56c40: inert stubs + `tests/test_imageblock_capacity.cpp` (+ `tests/f16/07.cmake`) + appended cases in `test_tbdr_passes.cpp` / `test_pipeline_key.cpp`. 12 of 13 new cases failed (the 13th pins zero fields); `--red` recorded `phosphor_tests` failing at 8cc56c402a (`build/f16-ready/red-07.json`).
- Step 2 code: e5d2bbc1 (graph compiler, executor, key, cache), 18ccf017 (probe class, lane file, shader, hooks, GraphKey, f16 name), 97c3b658 and 618b4ca8 (analyzer-clean fallback guard, below).
- Step 3: ready GREEN; this report committed after it.

## What was done
- `PassBuilder::setExplicitImageblock` errors on a non-raster pass, no tile size, not standalone, or 0 bytes. `buildGroup` checks formats (RGBA8Unorm, R8Unorm, RGBA16Float, RGBA32Float; depth ignored), then `imageblockFits`; messages exactly as the ticket (four numbers / "colour format F not measured for explicit imageblocks"); sets `RenderGroup::imageblockBytes/sampleLength`. `canJoin` refuses any pass with `imageblockBytes`.
- Executor sets `setImageblockSampleLength(group.sampleLength)` when non-zero (`metal_graph_executor.cpp:409`).
- Key: `|ib<N>` last, only when non-zero; comment updated.
- Cache: `admitImageblock` (`pipeline_cache.cpp:250`) at the archive hit and both final-compile points; log "declared N, reported M"; refused object released, entry fails. Fallback skipped through new `PipelineDesc::allowsFlexibleFallback` (`pipeline_desc.cpp`), also under `fallbackOnly`.
- Probe: `imageblock_probe_pass.{h,cpp}`, `engine_f16_oit.cpp` (`initF16Oit`, `addF16OitPasses`, `finishF16Oit`), markers in `engine.h`, `GraphKey::imageblockProbe`, hooks in `engine.cpp`, pass name `kImageblockProbe` (array now 10), shader with `imageblock_probe_fill/vs/fold`.

## Deviations
1. N = 60 (brief 4a): `initF16Oit` compiles the declaration on the CPU first; failure prints the graph message, `IMAGEBLOCK probe | FAIL`, sets `exitCode_ = 1`, `running_ = false` and the existing `captureGuardFailed_` so `run()` returns before any frame (same path as ticket 03's guard; `engine_f16_oit.cpp:30`).
2. Readback: not an `ImportOutput` buffer. An imported buffer needs a per-frame `graphExecutor_->bindBuffer` hook in `engine.cpp`, which the brief does not allow, and binding at declare time is impossible (`compile` resets `buffers_`). The Blit pass reads the probe colour (CopySrc/StageBlit), has `setSideEffect`, and copies into the probe-owned shared buffer through the class pointer (the `FrameCapture::encode` pattern). It declares no write.
3. Analyzer: clang-tidy `NewDeleteLeaks` false positives on `retainLibrary` paths fired when the request()/resolve() guard lines were edited inline; the guard is now an out-of-line `PipelineDesc::allowsFlexibleFallback` (extra doctest appended to `test_pipeline_key.cpp`). `request()` is unchanged.
4. Probe frames-without-pass count = presented frames minus frames whose graph held the pass (counted when the blit is encoded).

## Not sure about (device only)
- `shaders/imageblock_probe.metal:50`: fragment `OitBlendingArray in [[imageblock_data]]` as read-only input of a namespaced type with half4 members; kernel `imageblock<OitBlendingArray, imageblock_layout_explicit>` (precedent: `bench/f16_spike/shaders/s1_capacity.metal`, which uses uint members). The pattern assumes tile origins at multiples of 32x16.
- `imageblock_probe_pass.cpp:113`: an argument table with 1 unused buffer slot is set although no shader reads a buffer; may be unnecessary or may trigger a validation message.
- Whether the tile-kernel pipeline (TileRenderPipelineDescriptor, RGBA16F attachment) reports 56 like the fragment pipeline (S1 says yes).
- `MTL4::RenderPassDescriptor::setImageblockSampleLength` (`MTL4RenderPass.hpp:75`) and `MTL::RenderPipelineState::imageblockSampleLength` (`MTLRenderPipeline.hpp:405`) exist as used.
- With `--pipeline-sync` the refusal path is `request()` then `resolve()` then `LOG_ERROR("Pipeline ... failed")` after startup; not run.

## Needs the GPU (not run by me)
Declared == reported on the device (N = 48: log lines "declared 56, reported 56"), probe image PASS, N = 52 (cache refusal "declared 60 ... reported 56", exit 1, pass never present), N = 60 (CPU refusal, exit 1, no frame), `--force-family apple9`, validation layers, `visual_check` x4, `f16_exact.sh` identity, `--dump-graph` of the eight shapes (covered only by the doctest that existing groups keep 0/0), `PIPELINES` request counts. I ran no GPU process, no `MTL_*`.

## Ready output
```
f16_ticket_ready: 12:38:00 lint
f16_ticket_ready: 12:38:01 tidy
f16_ticket_ready: 12:38:09 build: f16-writer
f16_ticket_ready: 12:38:21 build: f16-writer-asan
f16_ticket_ready: 12:38:25 ctest release
f16_ticket_ready: 12:41:51 ctest asan
f16_ticket_ready: 12:45:12 shaders: tools/syntax_check_macos.sh
f16_ticket_ready 07: GREEN at 618b4ca8c6
```
## Merge-review fixes
- Item 11, commit cfeacda7: an explicit-imageblock pass refuses a depth attachment that is not Depth32Float with `pass '<name>': depth format <F> not measured for explicit imageblocks` (`tbdr_passes.cpp`). Test that failed before (run alone, `REQUIRE_FALSE(stencil.ok)` failed): `f16 07: only Depth32Float is accepted as the depth of an explicit-imageblock pass` in `tests/test_imageblock_capacity.cpp` (Depth32Float fits as set C with sampleLength 56; Depth32FloatStencil8 and Depth16Unorm refused with the message).
- Item 12, commit 154f7e7c: the zero-field case now covers `buildEngineFrame` both fused and unfused, plus the tile-shading shape. `buildEngineFrame` is the only graph-building helper in `tests/test_tbdr_passes.cpp` (`colorDesc`, `depthDesc`, `clearColor`, `findAttachment`, `build` build no graph). The graph helpers of `tests/test_render_graph.cpp` are file-local (anonymous namespace) and left alone. This case passes on the old code too (it pins existing behaviour; the zero fields were already zero).
- Ready script after both fixes: GREEN at cfeacda767.
- Item 13, commit 5f1564ac: `imageblockProbe_` moved in `src/app/engine.h` between its own markers `// F16 section: oit members begin` / `end`, right after `knownCost_`. Declaration order before: imageblockProbe_ (line 109) < context_ (147) < pipelines_ (148), so a constructor throw after `initF16Oit()` destroyed the probe after the context. After: context_ (146) < pipelines_ (147) < imageblockProbe_ (198), so the probe is destroyed first. The three method declarations and the `oit begin`/`end` markers stay. Ready script: GREEN at 5f1564ac29.

Earlier ready runs: RED at tidy twice (analyzer false positives, deviation 3), then green.
