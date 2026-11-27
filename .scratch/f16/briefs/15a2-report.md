# Report 15a2

Status: written (ready script GREEN at c7e42a7b2d). Nothing GPU-verified.

## Steps and commits
- Step 0: all anchors matched the brief at the base (no moved lines): 15a merged (ffbe66ec ancestor of HEAD); no prior setIcbRayTracing / icbRayTracing_ / setSupportRayTracing / "F16 15a2"; gpu_scene_buffers.cpp :66 :125 :138 :149 :155 :166 :178; headers :114 :115 :134 :156; engine_f16_oit.cpp :41 :44 :46 :48 :49; transparency_passes_rt.cpp :31 :34; test :599 = base line; file ended with P8.
- Step 1 (red): 2d7417fb50 (item 6 (a) only). `--red` recorded 1 failing test (phosphor_tests) at 2d7417fb50. Doctest at that commit: 3 cases failed, 23 assertions failed (14 passed). Three messages:
  1. test_transparency_lit_rt.cpp:910 `CHECK( icbRayTracingOk(code) ) is NOT correct! values: CHECK( false )`
  2. :924 `CHECK( icbSwitchOk(buffersHeader, sceneHeader, lane, engine) ) is NOT correct!`
  3. :948 `CHECK( prepareRemakesOk(rt, engine, cache) ) is NOT correct!` (the canary REQUIREs then threw, as the brief predicted).
- Step 2 (host): c7e42a7b2d (items 1-5 and item 6 (b)). `phosphor_tests` and `phosphor` built, no warnings found in the phosphor build output. `-tc="F16 15a2*"`: 3 cases, 40 assertions, all green. Regression filter (F16 15a*, 13b*, 12 *, 14a*, 14b*, 10 *, 09b*, 22 *, 22c*, 24*, 33b*): 196 cases passed, 0 failed.
- Step 3 (green): ready script GREEN at c7e42a7b2d (lint, tidy, release build, asan build, ctest release, ctest asan, shaders syntax check). Report commit follows.

## Deleted-line counts (git diff --numstat beed33136d)
gpu_scene_buffers.h 0, gpu_scene_buffers.cpp 0, scene_renderer.h 0, engine_f16_oit.cpp 0, transparency_passes_rt.cpp 0, test_transparency_lit_rt.cpp 1 (line 599 only).

## Deviations
None. Texts of items 1-6 written as given.

## Not sure of
Nothing found. metal-cpp `setSupportRayTracing` compiled in the real phosphor target.

## Rules
No rule broken known. Ran the doctest binary directly (allowed form); the large regression output was saved by the harness to a tool-results file and grepped with `rg` for the summary line.

## What needs the GPU (orchestrator)
- (a) RT indexed pipeline in the Scene/transparent ICB with supportRayTracing under validation, and the pre-15a2 control.
- (b) Reload committed by the capture wait (Debug build, --debug-hot-reload, capture frame), and its control.
- (c) D2 band / exact suite / hot_reload_check with RT-capable ICBs (R3).

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders
f16_ticket_ready 15a2: GREEN at c7e42a7b2d
```
