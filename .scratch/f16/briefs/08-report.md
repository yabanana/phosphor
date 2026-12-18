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

## Merge-review fixes
Ready script after the fixes: `f16_ticket_ready 08: GREEN at d91a93a085`. Kernel text and `engine.cpp` untouched (3 hunks), `mesh_renderer.{h,cpp}` still 0 deleted lines against 4147440c.

- F1, commits 7d8bbe1c (test, red) then 08f826be (fix). New portable `transparentFramesRegrow(allocated, setCapacity, setSlotCap, baseCapacity, baseSlotCap, listRuns)` in `transparent_list.{h,cpp}`; `prepareTransparentList` (mesh_renderer_transparent.cpp) now calls `ensureTransparentFrames()` whenever the rule says so, i.e. whenever the set is allocated and its sizes differ from the base's after `ensureCapacity`, whether or not the list runs. Old rule: `(listRuns || !allocated) && sizes differ`; new rule: `(allocated || listRuns) && sizes differ`. Doctests `F16 08 F1` (sequence: load, 3 product frames, growth on frame N 1024/1024 -> 3072/2048, 3 more frames; model of lane + prepareFrame order) and the rule table. Failed before the fix: `CHECK(sim.setCap == 3072)` (1024 == 3072), `CHECK(sim.bumps == 0)` at N+1 (1 == 0), `CHECK(sim.counted == 0)` at N+1 (1 == 0), and three rows of the rule table. After: one bump and one counted change (the base's) on frame N, none on N+1. The lane needs no change: it runs before prepareFrame against equal sizes, so it allocates nothing and counts nothing for a growth. The test is a model of the frame order (the engine and MeshRenderer are Metal code); only the device confirms: that `transparentListVersion()` bumps exactly once and `structureChanges` counts once on a real capacity growth of a declared scene (e.g. a bench switch or an instance burst on oit-quads without `--debug-meshlets`), the GPU allocation count in frame N + 1 is 0, and the graph compiles once.
- F2, commit d91a93a0 (tests). `pinProblems` in T9 pins in the stripped kernel: `transparent ? 3u : cls` twice, `c < 3u ? gid * 3u + c : p.groupCount * 3u + gid`, `groupOffsets[p.groupCount * 3u + gid] + part[3][sg] + mine`, `const uint tCount = overflow ? 0u : tTotal;`, `candidateTransparentCapacity(p.candidateCapacity, p.corruptId)`, the bounds check twice, and the write kernel's early return positioned after the last `threadgroup_barrier(`. Canaries: the channel mapping replaced by `cls`, and the early return moved before the last barrier, must each leave problems. No red run applies (the kernel text already satisfied the pins; the canaries prove they can fail).
- F3, commit d91a93a0. `identityHalves` returns the rule half and the split half separately; T8 asserts both true on every procedural bench and, on `oit-planes-1`, `rulesFalse` false AND `splitEqual` false, each on its own.
- F4, commit d91a93a0. T3 now classifies each expected opaque entry from its instance and material, compares first/count/class/phase of the three ranges (`rangesAre`), and its control (all opaque entries in class 0 with cumulative first) must be rejected on every scene that uses another class (`scenesWithOtherClasses > 1000` guards against a vacuous control).
- F5, commit d91a93a0. T2: the control now calls the code under test (`candidateListsOverflow(5, 0, 8, candidateTransparentCapacity(8, 2))` false, `candidateTransparentOverflow(3, ...)` true under tcount, false without it). T4: the "identity statement" is deleted (the base descriptor is built by `kernelDesc` in mesh_renderer.cpp, a Metal file a portable test cannot reach; its identity is gate 08-METAL-ADDITIVE and `ctest -R pipelines` on the device). T10: the control is now `transparentListWanted(on) != transparentListRuns(on, 0)`.
- Nothing weakened; no rule broken in this round.
