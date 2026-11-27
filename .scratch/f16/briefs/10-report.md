# Brief 10 report (writer, slot C, branch f16/10)

Status: written, ready script GREEN at 13e1fe7eda (`f16_ticket_ready 10: GREEN`). Nothing was run on the GPU.

## Commits
- c6f89cf7 red: tests/f16/10.cmake, tests/test_oit_overflow.cpp (all cases), item 9's three lines, inert stubs (oitRowDepth, three predicates, recordCounters, importTransparencyCounters, struct members, accessors, include).
- 18969940 items 1, 2, 4 real (mark in oitInsert, predicates, recordCounters/fill, import, counters write); M1-M4, C, D, H, O4, O5 green.
- 13e1fe7e items 3, 5, 6, 7 (shader, module, lane, engine.h, two engine.cpp lines); P1-P5 green.
- (this report: committed after it)

## Red
`--red` recorded "1 failing tests at c6f89cf7e2" (the ctest entry phosphor_tests). Doctest run of `F16 10 *` at red, failing messages (quoted):
- `CHECK( oitRowDepth(-0.5f) == 0.5f )` values `-0.5 == 0.5` (M1)
- `CHECK( rows.r3.z == -0.3f )` values `0.3 == -0.3` (M2, repeated per order)
- `CHECK( oitPixelCovered(0.5f) == 1u )` values `0 == 1` (C2); M4 `badSign == 0u` 13384 == 0 and `wrongSets * 2u >= multi` 0 >= 11732.
I did not count the total failing assertions (output truncated); P1-P5 fail at red through `damage` REQUIREs on absent anchors.

## Green
- `F16 10 M*,C*,D*,H*,O*`: 13 cases, 13 765 447 assertions, all passed. `F16 10 P*, F16 09b2*, F16 09a*, F16 09b*`: 64 cases, 28 844 assertions, passed.
- ctest `f16_09a_msl_transparency|f16_09b_msl_transparency_draw|f16_33a_msl_particle_appearance`: 3/3 passed. `f16_build.sh f16-writer --target phosphor` built (app + metallib).
- Ready output: lint, tidy, build release/asan, ctest release, ctest asan, shaders (`syntax_check_macos.sh`), GREEN at 13e1fe7eda.

## Numbers printed
- M4: sets 20000, n > 4: 13384, tie sets 4984, n >= 6: 11732, control (signed-z3 comparison differs) 8890; mismatches rows 0-2: 0, row 3 colour: 0, |z3|: 0, sign: 0, resolve sums: 0, rows view: 0. (Identical to the brief's drafting-agent numbers.)
- O4 (each of oit-absorbers, /order=sorted, /order=front): covered 744960, marked 92928, rows-minus-one 182528, ROI 744960, p99 0.000186873, max 0.000406387; control max 0.062881 / 0.812576 / 0.3125 (control floor taken from the control reference's own mean).
- O5 sorted and front: covered 812544, marked 401920, rows-minus-one 507648, ROI 401920, p99 0.000547337, max 0.000617636; generated order: p99 0.0766035, max 0.0943014.

## Deleted lines per file (gate 10-DELETED-LINES, numstat vs 3ea3edd5)
oit_rows.h 2, oit_composite_math.h 0, transparency.metal 3, transparency_pass_rules.h 0, transparency_passes.h 1, transparency_passes.cpp 1, engine_f16_oit.cpp 0, engine.h 0, engine.cpp 0 (2 added lines, 2 hunks), test_oit_rows.cpp 3.

## Deviations
- None from the brief's code or literals. Control reference of O4 uses its own floor (brief ambiguous); the assertion (> 0.005) holds by a factor of 12+.
- Test-only: MESSAGE prints rig names through std::string (a raw `const char*` printed "1").
- Rule breach: one `cd` into the slot in a Bash call during step 0 (an `rg`/`sed` read command; nothing was changed by it).

## Stale frozen comments (R4; src/renderer/transparency_bindings.h, not edited)
- `:68` `// Buffers 16 (TF_COUNTERS), 17 (TF_PARAMS) and 23-25 (TF_FOG_*) are the slots above; every other slot is unbound.` (the composite table binds no TF_COUNTERS).
- `:70` `PHOSPHOR_GPU_CONSTANT u32 TF_COUNTERS_READBACK = 15; // the frame slot's 16-byte shared readback, thread (0, 0) fills it` (stays unbound; the counters are the three per-slot shared buffers of TransparencyPasses).
Also, `oit_composite_math.h:17` still says "ticket 10 adds overflow = 2" (gate keeps oit_composite_math.h at 0 deleted lines).

## Not sure of
- engine.cpp hooks placed per brief anchors (`bindF16Decals(); // F16 ticket 37` and `consumeF16Decals(slot);` lines); `frame.slot` compiled, so it is in scope.
- Nothing else uncertain on CPU; every device behaviour is below.

## Needs the GPU (item 12)
SIMD-group functions and relaxed atomics in the resolve fragment of the explicit-imageblock pipeline count every pixel exactly once (helper lanes, partial SIMD-groups; fallback one atomic per pixel is the orchestrator's); the mark reaching the imageblock through the unlit fragment's `out.ib.z3 = rows.r3.z;`; OIT-3 (count == 401 920 == magenta count == 05's reference) and its rows-minus-one control; OIT-4 on three absorber orders; OIT-5 p99/max on `oit-quads/order=sorted` with unsorted arm declared; acceptance rows (`oit-planes-6/-8` all marked and 921 600; `oit-planes-1..4` overflow 0, covered 821 520 / 921 600); 0 ULP against the 09b1 build on every OIT rig; HDR mask exactly 1.0 / 0.0 in the PFM; forced Apple9, `--rt on`, `--debug-async-compute`, `--debug-graph-transients`, MetalFX temporal; API and shader validation (buffer write at slot 16, residency of the shared buffers); GPU allocations 0 in measured frames; absence (`memory.categories` of a featureless run == `--transparency off`); cost of the counting (`oit-planes-8`).

## Frozen for brief 10b
- Report keys (written by `TransparencyPassState::fill`): `transparency.covered_pixels_last`, `transparency.overflow_pixels_last`, `transparency.overflow_pixels_max` (u64). `_last` = values of the last frame slot whose counters were read (0 / 0 when the pass was absent in that frame); `_max` = largest overflow count over every such frame, warm-up included (R7).
- Option: `--oit-debug overflow` -> `GPUTransparencyParams::debugMode == 2` (`OIT_DEBUG_OVERFLOW`). View: resolve writes (m, 0, m, 0); composite gives (1, 0, 1) magenta on marked pixels, (0, 0, 0) on every other pixel of the region, alpha of the HDR kept. Counters are counted in every debug mode.
- Predicates: covered = row 0 occupied (`z0 != 0`, R3); marked = `z3 < 0` (R2), mark set by `oitInsert` when `carry.z != 0` after the compare-and-shift, sticky, comparisons read |z|.
- Names: `OIT_COUNTER_COVERED = 0`, `OIT_COUNTER_OVERFLOW = 1`, `OIT_COUNTER_WORDS = 4`, `TF_COUNTERS = 16` (buffer 16, resolve fragment only); graph import "Transparency counters" (`ImportPerFrame | ImportOutput`, 16 bytes), written ShaderWrite at StageFragment by "Transparency" (second write, no barrier); `TransparencyPasses::bindFrame(executor, slot)` / `consume(slot)`; `Engine::bindF16Transparency` / `consumeF16Transparency`; three shared `MemoryCategory::Other` buffers labelled "Transparency counters" created at the first `requestAll`.
- No capture option, rig or scenario changed. For 13b: the indexed draw must rebind `rasterTable_` at `MTL::RenderStageFragment` before the resolve's pipeline state (slot 16 unbound in its table).
