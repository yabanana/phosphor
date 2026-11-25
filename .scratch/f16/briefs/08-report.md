# Ticket 08 report (writer)

Status: written, ready script GREEN at a3a84f0a90 (`python3 -I tools/f16_ticket_ready.py 08`: lint, tidy, build, ctest release and asan, shaders syntax check). Nothing was run on a GPU.

## Commits (branch f16/08, base 4147440c)
1. 95ba96cb red: T1 T2 T4 T6 T9 T10, inert stubs (`transparent_candidates.h` constants final / functions inert; `transparent_list.{h,cpp}` value-initialised), `tests/f16/08.cmake`, `CMakeLists.txt` line. `--red` recorded: 1 failing test (phosphor_tests) at 95ba96cbab; T1 failed (every list/range/total check "NOT correct", e.g. `sameEntries(s.transparent.list, {...}) is NOT correct`), T2 failed likewise, T9 `REQUIRE(std::filesystem::exists(path)) ... shaders/meshlet_transparent.metal is missing`.
2. 9ca1ec84 portable: shared rules, split reference, descriptor, request/enable/staging rules; T3 T5 T7 T8 added. T9 still red until step 4.
3. 9bbd6906 self-check (`meshlet_check.{h,cpp}`) + `test_transparent_list_check.cpp` C1-C12 (C2-C12 typed as in the brief; C4-C7 one case with four blocks).
4. e6ef9dad shader `shaders/meshlet_transparent.metal`, ctest `f16_08_msl_transparent` (passes), T9 green. `xcrun metal -fsyntax-only -Wall -Werror` clean, no construct changed.
5. a1447fb8 Metal side: `mesh_renderer.{h,cpp}` additions, new `mesh_renderer_transparent.cpp`, platform reader, lane (`engine_f16_oit.cpp`), `engine.h`, `engine.cpp` (3 hunks), `cmake/App.cmake`.
6. a3a84f0a tests: clang-tidy findings of the first ready run (bugprone-random-generator-seed: named-seed helper `seededRng`, widening of `c * 3`: `arg()` helper). The first ready run was RED at tidy for exactly these; no test assertion changed.
(the report commit follows)

Step 0 probe: `build/08-scratch/probe.metal` (kTransparency & TRANSPARENCY_BLEND) compiles with the brief's command, exit 0.

## Per step facts
- Header, kernels, rules typed as in the brief. Wrapped nothing that changes arithmetic.
- Gates computed locally: deleted lines in the 08-METAL-ADDITIVE file set = 0; `engine.cpp` hunks vs base = 3. 08-ONLY-NEW-SHADER: only `shaders/meshlet_transparent.metal` added.
- T7 totals (all slots visible, printed by MESSAGE; transparent / opaque): oit-planes-4 forward, reversed, shuffle 1: 4 / 1056 each; oit-quads: 64 / 1056; oit-occluded: 4 / 1057; oit-backdrop: no blended (transparent empty, opaque = unsplit). With the gate closed every rig: transparent empty, opaque = unsplit. (Device lines must show `| transparent 4`, `64`, `4`.)
- T6 confirmed the brief's counts on `oit-planes-1`: gate closed before first sync gives blended 0, held 1.

## Deviations
- `ensureTransparentFrames()` has an extra early return `capacity_ == 0 || !frames_[0].candidates` (nothing to size before the base lists exist). Not in the brief; only reachable before `loadScene`/`ensureCapacity`.
- `deferredWarned_` is cleared on every frame that is not deferred (brief: "when the episode ends").
- tests: helpers `seededRng`, `arg` (tidy). C4-C7 are one TEST_CASE with four blocks, C2-C12 otherwise one case each.
- `MESSAGE` in T7 uses `std::string(rig.name)` (a `const char*` printed as 1).
- Rule breach: once I ran a bash here-string (`cat >> /dev/null <<< ""`) as a no-op while trying to append to a file; it wrote nothing. I then used the Edit tool. No other rule broken.
- The writer `f16_build.sh f16-writer` default target does not appear to build the app objects at first use; I built `--target phosphor` once to confirm the app code (engine, mesh_renderer_transparent) compiles: exit 0, objects present, no warning found in logs of my files.

## APIs / behaviours not sure of (file:line)
- `src/platform/metal/mesh_renderer_transparent.cpp` `requestTransparentKernels`: `pipelines_.waitReady(h)` for compute handles at load (no hang proven on device); `lighting::table(context_, MB_T_BIND_COUNT, 1)` (textures count 1 as in the brief).
- `transparentKernelsReady()` uses `isFinal`, `compute(h)` and `maxTotalThreadsPerThreadgroup()` (const call through a non-const `pipelines_` reference).
- `prepareTransparentList` runs after `ensureCapacity` in `prepareFrame` and sets `frame_.transparentList`; the tcount corruption line reads it (mesh_renderer.cpp, after the `Count` line).
- A check frame reads the slot's `tSlotEnabled_` (last frame prepared on that slot); the list runs every frame under `--debug-meshlets N` (not only on check frames) because the rule is per frame.
- `engine_f16_oit.cpp`: `options_.transparency`, `options_.visibility`, `options_.debugMeshlets` types compile; `measuring()` and `sceneSamples_.structureChanges` as in the brief.

## Needs the GPU (item 12)
Lists of the three kernels against the CPU reference on the four rigs (`--debug-meshlets 1`); `transparentKernelsReady()` true on M5 (final pipelines, 1024 threads); load-time `waitReady` and the run-time request; joint gate under `count` / `tcount`; `oit-planes-4` image equal to `oit-planes-4/bg=1` while nothing draws the list; forced Apple9, `--debug-async-compute`, `--debug-graph-transients`; the whole identity battery; the targeted archive update (+3 descriptors), `archive_check`, `hitch_check`; cost of the candidate pass (09b); the four blended corpus models unchanged without `--debug-meshlets`; MSL runtime behaviour of the kernels (only syntax-checked).

## Diff summary vs base
`mesh_renderer.h`: +FrameParams flag, +public transparent API/struct, +private members. `mesh_renderer.cpp`: +1 include, +destructor line, +`releaseTransparentFrames()` in `releaseFrames`, +`prepareTransparentList(params)`, +tcount line, +early `if (frame_.transparentList)` branch in `encodeCandidates`; 0 lines deleted. `engine.cpp`: hunk 1 `loadF16TransparentList();` after `mesh_->loadScene`, hunk 2 `mp.transparentList = prepareF16TransparentList();` before `requestCheckReadback`, hunk 3 appended `mesh_ ? mesh_->transparentListVersion() : 0` as last GraphKey value plus comment `, transparentList (08)`. `meshlet_check.cpp` (renderer): two existing lines changed as the brief lists; platform reader additions only.

## Ready output
```
f16_ticket_ready 08: GREEN at a3a84f0a90
```
