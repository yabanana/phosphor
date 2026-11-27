# Report 09b2

Status: written (ready script GREEN at cbcb19bbcd).

## Steps
- Step 0: all checks passed (09b1 ancestor, three lane lines at 126-128, four transparency_passes lines at 111/137/147/148, laneOk 1210 / encodeDrawsOk 1154 / D8 1284, last line `}`).
- Step 1 red, commit a52fdc45: block appended with stub predicates. `-tc='F16 09b2*'`: 2 cases failed, 41 assertions, 24 passed, 17 failed (8 in D7 e', 9 in D7 b'); positives and REQUIREs passed. `-tc='F16 09b1 D7*'`: 5 passed. `ready --red` recorded 1 failing test (phosphor_tests) at a52fdc456e.
  Failing messages:
  - D7 e' Hi-Z: `CHECK_FALSE( laneRefsOk(damage(code, LANE_REF_HIZ, "")) ) is NOT correct! values: CHECK_FALSE( true )` (test_transparency_draw.cpp:1341)
  - D7 b' unlit: `CHECK_FALSE( drawStateOk(damage(code, DRAW_UNLIT_STATE, "")) ) is NOT correct!` (:1360)
  - D7 b' viewport: `CHECK_FALSE( drawStateOk(damage(code, depth + DRAW_VIEWPORT, depth)) ) is NOT correct!` (:1368)
- Step 2 code, commit cbcb19bb: item 3 predicates and `noneBetween`. `-tc='F16 09b2*'`: 2 passed, 41/41 assertions. `-tc='F16 09b*'`: 37 passed, 28249/28249 assertions.
- Step 3: ready script GREEN at cbcb19bbcd (lint, tidy, builds, ctest release, ctest asan, shaders syntax check). This report is committed after it.

## Item 4 pins (as in the brief's table, confirmed by the canaries all passing)
- draw.sceneData / frameLists / hiz lines: removed -> `eachOnce(code, ...)`; invalid handle -> text gone; hiz after the call -> `inOrderOnce`; hiz overwritten -> `eachOnce(body, "draw.hiz=")`.
- Draw viewport: removed -> body `inOrderOnce`; transposed -> text gone; after the draw -> order; another viewport before the draw -> `noneBetween`.
- `enc->setRenderPipelineState(unlit);`: removed -> count 1 check; clear pipeline -> count 0; after the draw -> order; another pipeline before the draw -> `noneBetween`. The `unlit` declaration is pinned too (R3).

## What cannot be checked (item 5)
These are source pins. That a valid Hi-Z ref makes the graph insert the Dispatch->Object barrier after "Hi-Z final" is 09b's D4 on a stand-in graph; that the unlit pipeline, viewport and barrier are right on the GPU is brief 09b1's device list (B8) in the final battery. The resolve viewport at transparency_passes.cpp:111 is pinned by no case (R4).

## Deviations
None. No rule broken. I ran no GPU process, no gate commands. Commit 2 shows "2 deletions": the two stub lines added by the red commit.

## Unsure
Nothing.
