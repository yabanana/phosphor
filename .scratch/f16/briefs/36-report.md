# Report 36 (writer, slot B, branch f16/36, base de862d97)

Status: **blocked** (one ticket threshold is not reachable by any implementation inside the frozen `GPUDecal` layout; everything else is written and green).
The ready script was NOT run green (it would be red at the ctest step because of item 4's `maxError <= 2e-5`).

## Blocker
Fixture item 4: "`decalLocal(rows, M p)` equals p within 2e-5" with scale in [0.05, 5]^3 and position in [-10, 10]^3.
Measured (10 000 boxes x 16 points = 160 000 samples, reference = glm double inverse of the same float matrix, applied to the same
float-rounded world position, so the input rounding is excluded): max error 2.43e-5; 12 of 160 000 samples are above 2e-5, all in boxes
with a min |scale| < 0.1; max 1.51e-5 for min scale >= 0.1 and 7.4e-6 for min scale >= 0.2.
Cause: rows hold 1/scale (up to 20) and an offset up to ~350 stored as float (half-ulp 1.5e-5 by itself), so float evaluation of
`dot(row.xyz, P) + row.w` cannot reach 2e-5 for a 0.05 scale at distance 10. The layout is frozen (02), so the arithmetic cannot be improved.
I did not weaken the test: the `CHECK(maxError <= 2e-5)` stays and fails. The diagnostic counts are printed by a MESSAGE next to it.
Options for Opus / owner: min scale 0.1 with 2e-5 (measured 1.5e-5), or a tolerance relative to the conditioning (e.g. 2e-5 x max(1, 0.2 / minScale)), or position range [-5, 5].
Item 4's other checks (decalInside agreement outside the 1e-4 band, 0 mismatches over > 100 000 points) pass.

## Steps
1. red commit 2b216115 ("36: red - registration case ..."): `tests/f16/36.cmake` (only `test_decal_scene.cpp`) + one case reading the root CMakeLists
   and checking `decal_math.h`. `--red` recorded: "recorded 1 failing tests at 2b21611556".
2. code commit 1ac6080b ("36: WIP (blocked)"): `DecalComponent` (components.h, after LightComponent), `decal_scene.h/.cpp`, `decal_math.h`,
   CMakeLists line after scene_extract.cpp, `tests/test_decal_scene.cpp` (red case kept + items 1, 2, 3, 8 + a row-content case),
   `tests/test_decal_math.cpp` (items 4, 5, 6, 7), `36.cmake` second line. Local run of `phosphor_tests` (Release writer build): 1031 cases,
   1030 pass, the only failure is item 4's 2e-5 check. Item 5: 120 618 tested points, 0 misses, 272 FULL rectangles; item 6 control:
   4 696 misses with the shrunk rectangles; item 7: 200 behind, 200 beside, 50 containing the eye, swapped-rule control FULL for all 200.
3. green: not reached (blocked). ASan build/run and the ready script were not executed.

## Deviations
- Macros: `cull_math.h` `#undef`s `PHOSPHOR_CULL_FN`, `PHOSPHOR_DEV`, `PHOSPHOR_CONSTANT_AS` at its end (lines 223-225), so the brief's addition 5 cannot
  use them. `decal_math.h` defines `DECAL_FN`, `DECAL_DEV`, `DECAL_FLOOR` with the same meaning and undefines them at its end; it uses
  `PHOSPHOR_FP_STRICT` (first statement of every function) and `PHOSPHOR_ABS` from cull_math.h, which stay defined. `PHOSPHOR_SQRT` is not needed (no sqrt).
- Warning cap (addition 4): `warned_` holds the first 64 (entity, incarnation, reason) triples; after that one final LOG_WARN says further rejections are only counted.
  So one warning per entity holds only for the first 64 rejected entity/reason pairs.
- Extra rejection reason `NoTransform` (a decal entity without a TransformComponent has no box): the ticket is silent; counted in `rejected`.
- `flags` = `channels & 0x3F` (the six channel bits) so a stray bit can never set DECAL_FLAG_ATTACHED before ticket 41.
- Table members are private (`heap_`, `warned_`, `warnedCount_`, `warnedOverflow_`), `extractDecals` is a friend, as brief addition 4.
- `decalTileRect` takes the box and view-projection matrices as `DecalMat4` by value (column-major), plus width and height.
- Item 1 interpretation: entity ids are fixed (created first), only the order in which the DecalComponents are added changes; ties then resolve by id.

## Final signatures (decal_math.h, namespace phosphor)
- `DecalVec3 decalLocal(const DECAL_DEV GPUDecal& d, DecalVec3 p)`
- `bool decalInside(DecalVec3 c)`
- `DecalUv decalUv(DecalVec3 c)`
- `DecalRows decalWorldToLocalRows(DecalMat4 mat)` (C++ only; `DecalRows { float rows[12]; double det; }`, zero rows when |det| < 1e-12)
- `DecalTileRect decalTileRect(DecalMat4 boxToWorld, DecalMat4 viewProj, u32 width, u32 height)` (`DecalTileRect { u32 x0, y0, x1, y1; }`, tile ranges [x0, x1) x [y0, y1))
- helpers `decalTileRectEmpty()`, `decalTileRectFull(u32 width, u32 height)`; constant `DECAL_W_EPS = 1e-4f`.
- `void extractDecals(const ECS&, const SceneStore&, DecalTable&)` (decal_scene.h).

## Uncertain points
- src/renderer/decal_math.h `decalTileRect`: the rectangle is computed in float; a corner with w just above 1e-4 has a large amplification of rounding,
  not exercised by the fixture (no miss in 120 618 points). Pixel convention (y down, NDC y up) is stated in the header; 37 must match it.
- src/renderer/decal_scene.cpp: the warning memory is never cleared, so a decal that stops being rejected keeps its slot.
- tests/test_decal_math.cpp item 5/7: boxes crossing the near plane are defined as min corner w < 0.1 < max corner w.

## MSL syntax check
`xcrun metal -std=metal4.0 -fsyntax-only -x metal -I src -I shaders src/renderer/decal_math.h` prints only
`warning: #pragma once in main file [-Wpragma-once-outside-header]` ("1 warning generated."), exit 0, no errors. Not verified by a shader that includes it (first: 37).

## Ready script
Not run (blocked, see above). Red evidence: "f16_ticket_ready --red: recorded 1 failing tests at 2b21611556".
