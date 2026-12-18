# Brief 11 report (engine side, back-to-front order of the transparent candidate list)

Status: written, ready script GREEN at 9e0ca7f1e6 (`f16_ticket_ready 11: GREEN at 9e0ca7f1e6`). Timebox: no rule fired.

## Commits (branch f16/11, base 807b7f78)
- Step 0 (no commit): every anchor matched (MB_T_ORDER 18, MB_T_PREFIX 19, TRANSPARENT_SORT_MAX 2048; three tcand kernels; line 18 text; countCommands(13) and tSlotEnabled_ line; the three engine lines; the three new files absent; test helpers present).
- Step 1 red: b7c2bbf3 (tests/f16/11.cmake target_sources, tests/test_transparent_order.cpp, inert stubs). `--red` recorded "1 failing tests at b7c2bbf34d" (the phosphor_tests binary). Doctest run of `F16 11 *` at red: 13 cases failed, A8 passed; 101 assertions failed. Three messages:
  - `CHECK( transparentViewDepth(0.0f, 0.0f, -1.0f, 5.0f, 0.0f, 1.0f, 2.0f) == 3.0f ) is NOT correct! values: CHECK( 0 == 3 )`
  - `CHECK( transparentDepthKey(2.0f) == 0x3FFFFFFFu ) is NOT correct! values: CHECK( 0 == 1073741823 )`
  - `CHECK( transparentOrderLess(1, 5, 2, 0) ) is NOT correct! values: CHECK( false )` (P4 / P5 also failed: `countOf(code, flagLine) == 1u` 0 == 1).
- Step 2 portable: 6dc3a9e9 (items 1, 4, 5, 9). `F16 11 A*` and `F16 08 *` green: 30 cases, 2250212 assertions, 0 failed.
- Step 3 shaders / MeshRenderer / hooks: 4cc5bf99 (items 2, 3, 6, 7, 8, 10 msl test). P1-P5, `F16 09b1 D7*`, `F16 08 T9*` green (11 cases, 150 assertions). ctest `f16_08_msl_transparent` and `f16_11_msl_transparent_order` passed. `f16_build.sh f16-writer --target phosphor` exit 0.
- Tidy-only fix: 9e0ca7f1 (reserve before four push loops in the test; clang-tidy performance-inefficient-vector-operation at test lines 674, 785, 850, 856; no assertion changed). The first ready run (after step 3) was RED at tidy only for these four findings; the second ran GREEN.
- Report commit follows this file.

## Numbers the tests printed
A4 (a): 1783 transparent slots, 3567 transparent meshlets (also asserted: (b) 1783 / unsorted 0, (c) 2194 / unsorted 1). A6 (d): n=2048 sorted, first two quads of the order 210, 224. All typed literals (1783, 2194, key bit patterns, lattice cells and distances, the seven OIT-2 plane sequences) reproduced; none disagreed.

## Per-file deleted lines (gate 11-DELETED-LINES, `git diff --numstat 807b7f78`)
meshlet_transparent.metal 1, transparent_list.h 0, transparent_list.cpp 0, meshlet_check.cpp 1, mesh_renderer.h 0, mesh_renderer.cpp 0, mesh_renderer_transparent.cpp 2, transparency_validation.h 0, transparency_validation.cpp 2, engine.cpp 0 (3 added lines, 3 hunks).

## Deviations
- A5 assertion: the brief says "slot 3's key equals slot 0's"; `ref.keys` is in sorted order ({1,2,0,3}), so the test compares `ref.keys[2] == ref.keys[3]` (my first draft indexed [0] and [3]; test-side fix, same fact).
- Red stub header also kept `<bit>` and the transparent_list.cpp stub includes `<algorithm>/<numeric>` (unused at red only).
- Otherwise the code is the brief's text.

## Not sure of
- `tests/f16/11.cmake` ctest `f16_11_msl_transparent_order` took 0.03 s: it passed, but I did not inspect whether xcrun compiled the file (08's twin takes 0.04 s).
- `src/app/engine.cpp` compiles only through the `phosphor` target (exit 0).

## Needs the GPU (item 13, copied)
The bitonic network, the prefix and the rewrite executing on the device (barriers, threadgroup memory 16 KiB with 1024 threads: `maxTotalThreadsPerThreadgroup() >= 1024` for the three order kernels; otherwise `transparentKernelsReady()` stays false, the list never runs, the blended instances are drawn opaque and counted in `transparentDeferredFrames_` with 08's deferred warning, and item 7's one-time `LOG_WARN` names the kernel and its limit); the key bit-equal between the GPU (fast-math library, `PHOSPHOR_FP_STRICT`) and the CPU reference; `--debug-meshlets 1` exit 0 on `oit-quads`, `oit-quads/n=2048`, `oit-planes-4` (and FAIL with `--debug-meshlets-corrupt id`); `oit-quads/n=3000`: `transparency.unsorted_frames_total` equal to the frame count with the self-check passing; OIT-5 on the generated `oit-quads` (p99 <= 0.5 %) and its unsorted control above the bound; generated, sorted and front captures 0 ULP; OIT-1..OIT-4 unchanged; OIT-2's seven orders; forced Apple9, `--debug-async-compute`, `--debug-graph-transients`, MetalFX temporal; API and shader validation; GPU allocations 0 in measured frames; `PIPELINES` +3 on blended scenes and unchanged elsewhere; archive (+6 descriptors), `archive_check`, `hitch_check`, `visual_check` x4; the cost of "Meshlet candidates" (< 0.02 ms at 64, < 0.05 ms at 2048); the D2 band. Also: the log allowlist line of the orchestrator procedure (7).

## Frozen for brief 11b (from the code as written)
- Report field: `transparency.unsorted_frames_total` = `MeshRenderer::transparentUnsortedFrames()` (R10): frames whose recorded slot ran the transparent kernels (`frame_.transparentList && scene_.kernelsReady() && ready()`) and read back `GPUTransparentCounters::unsortedRegions == 1`, counted once per recorded frame by `Engine::onSceneCounters` (`consumeTransparentOrder(slot)`), warm-up included; 0 on every scene without the list.
- `--debug-transparency-corrupt unsorted` (`TRANSPARENCY_CORRUPT_UNSORTED`) sets `FrameParams::transparentUnsorted`, applied as `MESHLET_CULL_TRANSPARENT_UNSORTED` only on frames that run the list: slot order, `unsortedRegions` 0 (when <= 2048 slots).
- Rigs `oit-quads/n=N`: N decimal 1..4096 without a leading zero, only on `oit-quads`, allowed with `/bg=1`, refused with `/order=`, with a repeated `/n=`, and on any other rig. Generated order only. `n=2048` is sorted, `n=3000` is over the limit (slot order, `unsortedRegions` 1 per frame).
- The MESHLETS line format is unchanged; the new failure text is `transparent order: unsorted regions GPU <g> CPU <c> (<n> transparent slots)`; the list comparison now uses the ordered reference (failure text still `transparent: entry 0 GPU {..} CPU {..}`). `--debug-meshlets-corrupt id` is applied to entry 0 of the ordered list by `transparent_order_write` (and, as before, to the opaque list).
- Kernel names: `transparent_order_sort`, `transparent_order_prefix`, `transparent_order_write` (constant 28); one-time warning text starts `Transparent order kernel %s runs at most %llu threads per threadgroup, needs %u: the transparent list stays off, blended instances stay in the opaque list (F16 ticket 11)`.
- No other capture option, rig or scenario changed.

## Ready-script output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders (tools/syntax_check_macos.sh)
f16_ticket_ready 11: GREEN at 9e0ca7f1e6
```
Rules broken: none. (I used a trivial `echo waiting` background command once as a placeholder wait before the build finished; it ran no GPU or build work.)
