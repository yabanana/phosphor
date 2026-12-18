# Report 38b1 (engine side): constant decals in the base-module resolve and the guides kernel

Status: written (the ready script is GREEN at `64101399d2`; the report commit follows it).

Slot `/Users/danielsan/Documents/phosphor/.claude/worktrees/f16-slot-A`, branch `f16/38b1`, base `86eaf3f8d9`. No GPU process of any kind was run. The runner side (keys, backend, reference) is brief 38b3.

## Commits (one per step, plus two tidy fixes found by the ready script)

| step | sha | what |
|---|---|---|
| 0 | none | `mkdir -p` of the two scratch folders; `f16_build.sh f16-writer --target phosphor_variants`; both modules of the untouched tree compiled to AIR with the build's flags (`air-base/material_passes.air` 867 KB, `air-base/material_passes_exact.air` 166 KB; both succeeded, only the existing `texXf*` unused-function warnings) |
| 1 red | `2b0320e2` | `tests/f16/38b1.cmake` (target_sources), `tests/test_decal_apply.cpp` (A1, the mix control, A8 red part), `tests/test_decal_sites.cpp` (A9, A10 truth table), inert stubs (`decal_apply.h`, `decal_sites.{h,cpp}` + its `CMakeLists.txt` line, `decalsConstantIndex` = 0, `decalModuleKernel` = identity, `withDecals` = identity) |
| 2 | `5c0f719c` | items 1, 6, 9: final `decal_apply.h`, `withDecals` / `decalModuleKernel` / `decalsConstantIndex`, `decal_sites.cpp`; A2, A3; `tests/f16/msl/38b1_decal_apply.metal` and ctest `f16_38b1_msl_decal_apply` |
| 3 | `8fdec54c` | item 14: the seventeen rigs in `DecalValidation`; A4-A8, the real-store part of A10, the launcher check; the one changed line of `tests/test_decal_mask.cpp` (`:953`) |
| 4 | `671d5262` | items 2-5: `shaders/decal_hook.h`, `shaders/material_passes_decals.metal`, the three blocks of `material_shading.h`, the two blocks of `visibility_resolve.metal`, `cmake/App.cmake` (decal module linked third), ctests `f16_38b1_msl_decal_module` and `f16_38b1_decal_module_python`, `tools/test_f16_decal_module.py`, A11 (a)-(d), (f), (g) |
| 5 | `4f0924fa` | items 7, 8, 10-13 and A11 (e) |
| fix | `235971b7`, `64101399` | clang-tidy findings of the ready script in my two test files (static-storage `std::string` constants, `operator+` chains inside loops / doctest macros, `(1.0f - 1.0f)`, an unchecked optional, an `emplace_back` in a loop). No assertion changed; the DEC-1 occlusion expectation `1.0f + (1.0f - 1.0f) * x` is now `one + (texel - one) * x` with three named floats of value 1 (same float) |
| 6 | the commit of this report | |

### The red run (step 1)

`python3 -I tools/f16_ticket_ready.py 38b1 --repo SLOT --red` at `2b0320e280`: `recorded 1 failing tests at 2b0320e280` (`phosphor_tests`). The failing messages (doctest, run directly before committing), for their stated reasons:

- A1: `test_decal_apply.cpp:56: CHECK( bitsOf(out.r) == bitsOf(0.8f) ) is NOT correct` (and g, b, roughness, and the same four against the material-path floats): the stub returns the base surface.
- A1 opacity 0.5, the clamps, the channel bits, the `decalApplyConstant` control row: `applied == 1u` is NOT correct (the stub applies nothing).
- A8: `CHECK( names.size() == 22 ) is NOT correct` (5 at the base); `CHECK( DecalValidation::validScenario(name) )`, `isDecalBenchScenario(name)` NOT correct and `CHECK_NOTHROW( (void)DecalValidation(name) ) THREW exception: "Unknown decal validation scenario: decal-equals-material-unlit"` for each of the 17 new names.
- A9: `REQUIRE( out.constantCount == base.constantCount + 1 ) is NOT correct, values: 0 == 1` (the stub returns the descriptor), `CHECK_THROWS_AS( withDecals(...) , std::logic_error ) did NOT throw at all`, `decalModuleKernel("visibility_resolve") == "phx_decal::visibility_resolve"` NOT correct (`visibility_resolve == phx_decal::visibility_resolve`), `decalsConstantIndex() == 29` NOT correct.
- A10: `CHECK( p.supported ) is NOT correct, values: CHECK( false )`, `REQUIRE( decalSiteUnsupportedReason(f) != nullptr )` NOT correct (`nullptr != nullptr`), `decalSitesReady(both, true, true)` false.
- The mix control passes (it needs no code under test).

## Step 0 / step 4: the AIR comparison (gate 38B1-BASE-AIR, by hand)

`xcrun metal -std=metal4.0 -mmacosx-version-min=26.0 -I SLOT/src -I SLOT/build/f16-writer/generated -Wall -fpreserve-invariance -c` (and, for the exact module, `-fmetal-math-mode=safe -DPHOSPHOR_EXACT_MODULE=1 -Wno-modules-import-nested-redundant`), tree at `671d5262` (all five shader blocks present), outputs under `SLOT/build/38b1-scratch/air-head/`:

- `cmp air-base/material_passes.air air-head/material_passes.air`: exit 0, no output (IDENTICAL).
- `cmp air-base/material_passes_exact.air air-head/material_passes_exact.air`: exit 0, no output (IDENTICAL).

The five-hunk structure and the "no decal code in any other module" claim are `tools/test_f16_decal_module.py` (ctest `f16_38b1_decal_module_python`, passes: `ADDED_HUNKS = 5`, `CHANGED_HUNKS = 0`, 55 modules x 3 libraries preprocessed).

## What was done per item (brief items 1-19)

1. `src/renderer/decal_apply.h`: exactly the brief's code, header comment mine. MSL syntax check `f16_38b1_msl_decal_apply` passes (`-Wall -Werror`).
2. `shaders/decal_hook.h`: exactly the brief's code (copies only; A11 (c) green).
3. `shaders/material_shading.h`: three `#ifdef PHOSPHOR_DECAL_MODULE` blocks, 9 added lines, 0 removed.
4. `shaders/visibility_resolve.metal`: two blocks, 14 added lines, 0 removed.
5. `shaders/material_passes_decals.metal`: header comment + exactly the six code lines; `cmake/App.cmake` inserts the REMOVE_ITEM / PREPEND pair after the exact module's REMOVE_ITEM line (final order: `material_passes`, `material_passes_exact`, `material_passes_decals`). The metallib build (`f16_build.sh f16-writer --target phosphor`) compiles it in the normal, hot-reload-probe and (on request) shader-log libraries; only the three existing `texXf*` unused-function warnings.
6. `withDecals`, `decalModuleKernel`, `decalsConstantIndex`, `kDecalModulePrefix` (A9 green).
7. `pipeline_cache.cpp`: the one added line in `runsShadeSurface` (A11 (e) green).
8. `FeaturePipelines::handleFor` (DECALS last) and the public `request`.
9. `decal_sites.{h,cpp}` (truth table and real-store tests green).
10. `VisibilityRenderer`: `requestDecalResolve`, `setDecalsApplied`, `setDecalMasks`, the members, the guard + `decalShade`, the one modified `servedGeneric_` line, the not-final guard, the mask read in "Material resolve".
11. `DirectLightingPasses`: `Impl` members and `requestDecalGuides`, the modified slot-200 serve line + guard, the mask read on the long "Pre-resolve material lighting guides" line, the three wrappers, `#include "pipeline/pipeline_registry.h"` and `<stdexcept>`.
12. `DecalPasses`: `Totals::unappliedOverflowFramesTotal`, `consume(slot, meshletOverflow)`, `setSitesReady`, `hasRows`, `sitesReady_` / `unsupportedWarned_` / `unappliedOverflowFrames_`, `ready() && sitesReady_`, the `readiness_` comment.
13. Lane `engine_f16_decals.cpp`: `requestDecalSites`, load prewarm, `prepareF16Decals` (plan, `setSitesReady`, then `setDecalsApplied` on both renderers), `addF16DecalPasses` (the mask refs), `consumeF16Decals` (the overflow filter), `fillF16DecalReport`. `engine.h` / `engine.cpp` untouched.
14. Rigs: `kAll` has the 22 names in the brief's order; `DecalScenarioSpec` fields `stage`, `mirroredFloor`, `sphere`, `sphereDecalParameters`, `pointLight`; `setup` stage block (floor, wall, [sphere], sun, [point light], then the decals), `light_` member and teardown; helpers `addStageMaterial`, `addStageInstance`, `addStageLight`, `equalsDecals`, `footprintDecals`, `fillStageSpec`; `tests/test_decal_mask.cpp:953` is now `REQUIRE(names.size() == 22); // F16 ticket 38b1: ...`.
15. `tests/f16/38b1.cmake`: `target_sources`, `f16_38b1_msl_decal_apply`, `f16_38b1_msl_decal_module` (`-Wall -Werror -Wno-unused-function`, `-I src -I build/generated`), `f16_38b1_decal_module_python`; labels `f16;38b1`, timeout 300.
16. CPU evidence A1-A11, see below.
17. Red that builds: done (above).
18. No split was needed.

## CPU evidence (all green in `phosphor_tests -tc="F16 38b1*"`: 29 cases, 955 assertions)

- A1: DEC-1 at w = 1 bit for bit against the material path of the `-ref` sphere; opacity 0.5; the four clamps; each channel bit alone; the NORMAL | EMISSION row is skipped; the mix control (`p + (d - p) w` differs from `d` at w = 1 for 96 of 455 (p, d) pairs of the grid p = i/64, d in {0.8, 0.2, 0.1, 0.35, 0.3, 0.7, 0.9}).
- A2, A3: mask words of a 3 x 2-tile frame, the 64-row iteration (rows 0, 5, 31, 32, 63 in order, `count` 33, a bit >= `count`, `count` 70 = 64), table order with its control.
- A4: D1's centre, +0.7 m / +0.8 m along D1's rotated x axis, D2's and D3's centres, (0, -50, 0); `-away`: D1's centre inside none (control: the parked point (0.3, -50, 0.4) is inside D1).
- A5 (DEC-1 on the CPU, `decal-equals-material-restir` against `-ref`, 1280x720, 37's `decalMasksOnCpu`): **18118 sphere pixels** (ticket estimate about 17 000); every one has `applied == 1` and the `-ref` parameters bit for bit; the `-ref` side has `applied == 0` everywhere and counter 0; floor and wall pixels `applied == 0`; control: the A base differs from the B base on every sphere pixel.
- A6 (DEC-2 / DEC-3 on the CPU): `decal-footprint` non-band footprint pixels **D1 17561, D2 11361, D3 9390**, **band 6617**, other non-band plane pixels 737469; zero mismatches (exact floats at opacity 1); control (extents x 1.05): **2527** non-band pixels disagree. `decal-footprint-half`: same counts, within 0.0009765625 of the double reference. `decal-footprint-away`: counter 0, every pixel `applied == 0`. `decal-footprint-mirrored`: rows `memcmp`-equal to `decal-footprint`'s, exactly one mirrored valid instance (`modelMatrix[0] == -1`, y translation 0), footprint check green. 37's masks missed no non-band footprint pixel.
- A7: `decal-appear`: 0 rows after setup and 60 updates, 3 after the 61st, `memcmp`-equal to `decal-footprint`, 3 after 100.
- A8: the 22 names in order; spec flags, camera (0, 2.5, 4) -> (0, 0.5, 0), environment 0, appear update 60; through the real store: 2 valid instances (3 with the sphere), the sun direction normalize(-0.4, -1, -0.3) within 1e-6 and intensity 3, the point light at (1.5, 2, 1) intensity 20 range 10 on the `-ddgi` / `-rtrefl` rigs, the `-ref` sphere record (0.8, 0.2, 0.1, 1), roughness 0.35, metallic 0, occlusion strength 1; the launcher accepts every command of "Frozen for brief 38b3" (see below) and refuses the `--decals off` + `--debug-decals-corrupt after-guides` control (and a `guide-albedo` capture in mode U).
- A9, A10 (truth table and the real-store facts for the frozen R command with `--material-binning on`, `--debug-decals-corrupt after-guides`, `--debug-material-module exact-all`).
- A11 (a)-(g): block counts 3 and 2, the exact block texts, nothing outside the blocks, hook copies only, the module's six code lines, item 7's line inside `runsShadeSurface`, the define in no build file, and the canaries.

## Deviations from the brief and the ticket

1. A4 (it needs the `decal-footprint` rig) is in the step 3 commit, not step 2.
2. The doctest binary is `build/f16-writer/tests/phosphor_tests` (the brief writes `build/f16-writer/phosphor_tests`, which does not exist).
3. A5 / A6 rays: the direction is `q.xyz - eye` with `q` at NDC z = 1 divided by w, so the parameter t = 1 is the near plane; I test `t > 1` where the brief says "t > near". No pixel of the stage is near the near plane, so the two readings give the same classes.
4. A11 (a) / (b) scan the code outside the blocks with comments removed: `shaders/material_shading.h:52-53` (ticket 02's comment on `SurfaceInput`) names `kDecals` in a comment, which the brief's "strip comments" already excludes.
5. A8 additionally pins `decal-appear` at setup (0 rows) and `spec.appearAtUpdate == 60`; the table-size check per rig uses 1 row for the equals rigs and 3 for the footprint rigs.
6. Tidy-driven rewrites only (see the fix commits); the doctest text constants are `constexpr std::string_view`.
7. `f16_build.sh` stdout was redirected to files in the session scratchpad (outside the slot, not the build tree) for most of my builds.

## Not sure of (file:line at the tip)

- `src/platform/metal/visibility_renderer.cpp` (`requestDecalResolve`, `prepareFrame` guard): the handle equality with `serve`'s `servedGeneric_` handle rests on both using slot 110, mask `pipelineFeatureUnion() | DECALS` and the descriptor `compute(kernel)`; proved by reading, not by a run (needs the GPU: `--pipeline-sync` makes `request` compile at once).
- `src/app/engine_f16_decals.cpp` `prepareF16Decals`: `directLighting_->setDecalsApplied(applied && plan.requestGuides)`; for a scene whose `DirectLightingPasses` exists but whose guides kernel was never requested (a DI-only run) the guides handle is requested by `requestDecalSites` and must become final before decals appear; untested on the device.
- `consumeF16Decals`: `lastMeshletCounters_.overflow` is the counter of the slot read just before in `onSceneCounters`; the equality with `meshlets.overflow_frames` is the brief's R6 statement.
- `VisibilityRenderer::prepareFrame` throws `std::logic_error` when decals are applied and `binning_` is set: the lane never applies decals with `--material-binning on` (the plan is unsupported), so the throw is unreachable by the readiness rule.

## Frozen outputs for brief 38b3 (as implemented)

- Scenario names (22, in `DecalValidation::scenarios()` order): `decal-mask-64`, `decal-mask-near`, `decal-mask-behind`, `decal-mask-appear`, `cost-decals` (37's), then `decal-equals-material-{unlit,clustered,restir,ddgi,rtrefl}` and the same with `-ref`, `decal-footprint`, `decal-footprint-half`, `decal-footprint-mirrored`, `decal-footprint-away`, `decal-footprint-unlit`, `decal-footprint-away-unlit`, `decal-appear` (`cost-decals/bg=1` stays the only field).
- Scenes: camera (0, 2.5, 4) -> (0, 0.5, 0), environment 0, floor 8 x 8 (scale (-1, 1, 1) on `-mirrored`), wall at z = -2, material "decal-stage" (0.5, roughness 0.8, metallic 0), sun normalize(-0.4, -1, -0.3) intensity 3; equals rigs: sphere r 0.5 at (0, 1.2, 0) with material "decal-sphere" (stage grey) or "decal-sphere-ref" (0.8, 0.2, 0.1, 1, roughness 0.35, metallic 0), one decal (1 row; parked at (0, -50, 0) on `-ref`), point light (1.5, 2, 1) on `-ddgi` / `-rtrefl`; footprint rigs D1, D2, D3 (3 rows; every centre + (0, -50, 0) on `-away*`; opacity 0.5 on `-half`); `decal-appear`: no row for the first 60 updates, the three rows from the 61st.
- Command (verified accepted by `parseLaunchOptions`, test "the launcher accepts every command of the runner side"): `[BINARY] --scene procedural --bench 2 --material-scenario <name> --render-path visibility --geometry-path mesh --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen` + mode U `--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off`, C `--rt on --shadows rt --lighting clustered --gi off --reflections off --ao off --lighting-denoise off`, R the same with `--lighting restir`, D = R with `--gi ddgi`, X = R with `--reflections rt --ao rtao --lighting-denoise custom` + `--capture-linear OUT.pfm --capture-linear-frame F --capture-linear-signal SIGNAL [--export-reference SNAPDIR --export-reference-frame F] --report OUT.json`, F = 127 (59 and 60 on `decal-appear` and its `--decals off` twin). Accepted signal sets: equals pairs `hdr` (U, C, R, D, X), `guide-albedo|normal|material|emission` (C, R, D, X), `direct` (D, X); footprint family `guide-*`, `resolve-normal`, `reactive`, `hdr` in R, C, D, X (the `--export-reference` tail on `decal-footprint` in R); unlit rigs `hdr`, `reactive`, `resolve-normal` in U (`guide-albedo` in U is refused by 03's rule); `decal-appear` in R with `guide-albedo` and `hdr` at 59 and 60. Extras accepted: `--decals off`; `--debug-decals-corrupt after-guides` (not with `--decals off`: refused); `--force-family apple9`; `--post --upscaler temporal` (U); `--tile-resolve`, `--adaptive-shading` (U, on `decal-footprint-unlit`); `--atmosphere on --fog on --clouds on` (R); `--debug-async-compute`; `--debug-graph-transients`; `--debug-meshlets 1 --debug-meshlets-corrupt count`. The ticket's readiness command (no `--pipeline-sync`, `--no-pipeline-archive`, `--capture-linear-sequence`, 80 frames) is accepted too.
- Report fields: `decals.effective`, `decals.inactive_reason` (03's strings, unchanged), `decals.count_last` (3 on the footprint rigs, 1 on the equals rigs, 0 before frame 60 of `decal-appear`), `decals.deferred_frames_total` (counts a frame with a row whose site handles or kernels are not final, and every frame of an unsupported scene), `decals.unapplied_overflow_frames_total` (new meaning: measured frames whose slot had the pass and whose meshlet overflow word was set, one frame late), `meshlets.overflow_frames`, `passes[]` ("Decal tile mask" while present; no pass was added), `gpu_allocations`, `hardware.effective_capabilities`, and the `PIPELINES ... fallbacks <n> (draws <d>)` line. The decal pipelines are `phx_decal::visibility_resolve` / `phx_decal::visibility_lit_resolve` (slot 110) and `phx_decal::material_lighting_guides` (slot 200) with constants 25 (SPECULAR_MS, default on) and 29 = 1.
- Log (once per run, on a scene the plan cannot decorate): `Decals not applied: <reason> (ticket 38b2); the frames count in decals.deferred_frames_total` with `<reason>` one of `the scene has material features (exact-module resolve)`, `--material-binning on (class pipelines)`, `--debug-material-module exact-all (exact-module resolve)`. It is a `LOG_WARN` line and is not in `tools/testdata/metal_log_allowlist.txt`.

## What needs the GPU (brief item 19, unchanged)

DEC-1 (0 px HDR in U / C / R, guides and `direct` in D / X), DEC-2 (max abs <= 2^-10 inside the footprint minus a 1-px band), DEC-3 (0 ULP outside), their controls, every path-matrix arm (forced Apple9, `--rt on/off`, MetalFX temporal, fog / atmosphere / clouds, mirrored, runtime activation with and without `--pipeline-sync`, async / transients, tile / adaptive inactivity, the interim overflow count); that the decal module's pipelines compile on the device and that `frame.decalFrame[0]`, `f.decals` and `f.tileMasks` read the frame's upload-ring block, rows and masks (first SHADER reader of `decalFrame`); the GPU rounding of `decalLocal` (fast maths, contraction / reassociation off) against the CPU; SPECULAR_MS on the `phx_decal::*` descriptors (`PIPELINES` / `--harvest-pipelines`); API + shader validation clean, `GPU allocations` 0; the identity battery (`visual_check` x3, `f16_exact.sh`, `f15_check` states, Sponza `PIPELINES` line, `archive_check` with the in-file define); the budget; the metallib size / load time growth. The CPU archive build with a third material module is the orchestrator's step.

## Rules: what I ran and what I did not

- No `phosphor`, `soc_bench`, spike, `tools/*_check.sh`, `visual_check`, `bench_all`, no `MTL_*`, no network, no push / fetch / pull / `gh`, no `kill`, `sudo`, `chmod`, `sed -i`, bare `git stash`; no inline interpreter code, no heredoc or here-string.
- Commands I ran outside the brief's list, for the record: two pointless no-op shell lines (`cat >> /dev/null 2>&1 < /dev/null` and `cat > /dev/null 2>&1; echo skip`: no here-string, no heredoc, they read and wrote nothing); `rg`, `fd`, `eza` (the `ls` alias), `date` polls while background runs executed, including read-only `ls` / `tail` of `build/f16-ready/` and of the build logs during the `--red` run (I wrote nothing there and ran nothing on the build trees while a ready run executed); `xcrun metal -fsyntax-only` on the decal module and on the MSL test file, and `xcrun metal -E -P` on two modules, all before the ctests existed; `python3 -I tools/test_f16_decal_module.py` directly once.
- The ready script was run three times at the green stage: the first two ended RED at the tidy step (findings fixed in `235971b7` and `64101399`, no assertion changed); the third is GREEN (below). I did not commit while a run executed (the untracked report file was written during the third run and committed after it).

## Ready script (green stage)

`python3 -I tools/f16_ticket_ready.py 38b1 --repo SLOT` at `64101399d2` (output as printed):

```
f16_ticket_ready: 18:39:30 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 18:39:32 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 18:39:45 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 18:39:47 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 18:39:51 ctest release
f16_ticket_ready: 18:43:54 ctest asan
f16_ticket_ready: 18:48:22 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 38b1: GREEN at 64101399d2
```

`build/f16-ready/ready.json`: scope, tests (no weakening markers), lint, tidy, both builds, ctest (`deferred to merge: []; base red: []`), shaders, hygiene all passed. After it, `phosphor_tests -tc="F16 38b1*"`: 29 test cases, 955 assertions, all passed. The red evidence is `build/f16-ready/red-38b1.json` (`failing: [phosphor_tests]`, sha `2b0320e280`).

Earlier red/green stage runs of the ready script: the first two green-stage runs ended RED at the tidy step only (logs `build/f16-ready/tidy.log`, overwritten by the next run).
