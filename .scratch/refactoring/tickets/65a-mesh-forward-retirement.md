```json plan-ticket
{
 "id": "65a",
 "title": "Retire the mesh forward path and the two F6 spike options",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"65","why":"it removes the duplicates and dead functions of the same shader and headers first; this ticket deletes whole entry points"},
  {"id":"07","why":"its case list and compare command capture the parent revision, against which the indexed and visibility images must not move"},
  {"id":"04","why":"its option oracle shows that only the intended command lines change verdict"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D11"],
 "lane": "geometry",
 "size_waiver": "one path removed end to end: its gates must move before the code goes, and parser, host, shader, archive list and tests stop building or passing if separated. Step 1 changes tools only and lands alone; step 2 lands alone.",
 "owns": ["tools/f6_check.sh","tools/f16_battery.py","tools/test_f16_battery.py","tools/f15_vertex_color_check.py","src/core/launch_options.h","src/core/launch_options.cpp","src/app/engine.cpp","src/platform/metal/mesh_renderer.h","src/platform/metal/mesh_renderer.cpp","src/platform/metal/scene_renderer.h","src/platform/metal/scene_renderer.cpp","src/renderer/meshlet_layout.h","src/renderer/gpu_types.h","shaders/meshlet.metal","shaders/meshlet_transparent.metal","shaders/hiz.metal","shaders/pipelines.mtl4-json","tests/test_launch_options.cpp","tests/test_transparent_candidates.cpp","tests/test_union_owner_readiness.cpp","tests/test_f16_layouts.cpp","tests/data/launch_options/expected.tsv"],
 "shares": ["shaders/pipelines.mtl4-json","tools/f16_battery.py","src/core/launch_options.h","src/core/launch_options.cpp","src/app/engine.cpp","src/platform/metal/mesh_renderer.h","src/platform/metal/mesh_renderer.cpp","src/platform/metal/scene_renderer.h","src/platform/metal/scene_renderer.cpp","src/renderer/meshlet_layout.h","src/renderer/gpu_types.h","shaders/meshlet.metal","tests/test_launch_options.cpp","tests/test_transparent_candidates.cpp","tests/test_union_owner_readiness.cpp","tests/test_f16_layouts.cpp","tests/data/launch_options/expected.tsv"],
 "anchors": [
  {"file":"tools/f6_check.sh","find":"if EXTRA_ARGS=\"--geometry-path mesh $v\" tools/visual_check.sh","why":"the first gate that uses the forward mesh path as its subject"},
  {"file":"tools/f16_battery.py","find":"command_step(\"5.2\", \"variant_check mesh\"","why":"a battery row that exists only for this path"},
  {"file":"src/platform/metal/mesh_renderer.cpp","find":"bool gObjectStage  = true;","why":"spike state in a file global"},
  {"file":"src/platform/metal/mesh_renderer.cpp","find":"if (phase == MESHLET_PHASE_A && !options_.visibility) {","why":"the forward overflow fallback, only caller of encodeFallbackClass"},
  {"file":"src/core/launch_options.cpp","find":"// F6: combinations the engine cannot honour are refused, never ignored.","why":"where the new refusal goes"},
  {"file":"shaders/meshlet.metal","find":"[[mesh]] void meshlet_mesh(MeshletMesh out","why":"first of the entry points removed"}
 ],
 "tests": [
  {"id":"rf.65a.mesh-needs-visibility","level":"L1","mutant":"drop the new check: --geometry-path mesh without --render-path visibility is accepted and draws the indexed path in silence"},
  {"id":"rf.65a.args-layout","level":"L1","mutant":"leave MESHLET_ARGS_WORDS at 27: the reference candidate builder still writes nine unread words"}
 ],
 "gates": [
  {"id":"RF65a-1","level":"L2","metric":"tools/f6_check.sh after step 1, on the parent binary","threshold":"all pass, the seven corruptions failing for their own reason","control":"the seven corruption runs of the script: three meshlet kinds, four GPU-scene kinds"},
  {"id":"RF65a-2","level":"L2","metric":"visibility image against the indexed image of the same build: benches 1 to 8, the forced overflow of benches 7 and 8, the ten event frames","threshold":"open: largest difference and pixel count per bench, measured on the parent in step 1 and frozen before any code is removed","control":"a scratch build that skips the last meshlet of every mesh: each bench must exceed its limit"},
  {"id":"RF65a-3","level":"L2","metric":"pixels different from the parent revision, captured with the case list of ticket 07 on the indexed path and on the visibility path","threshold":"0","control":"swap the front-face winding of one cull class: the visibility images must differ"},
  {"id":"RF65a-4","level":"L2","metric":"pipelines.mtl4-json after the harvest: removed names present, other names lost","threshold":"0 and 0","control":"the file before the change contains the removed names"}
 ],
 "state": "draft"
}
```

## Classification
- L06-08, whole · severity S3 · priority P3 · certainty: demonstrated from the source.
- Nature: intentional contract change. One rendering path, two options and three debug views disappear. The indexed path and the visibility path keep their images, and the indexed path stays the independent oracle of the meshlet path.
- Default of D11 is "leave it": this ticket does not start without the owner's yes, which must cover the loss of `--debug-view meshlets|cull|hiz`.

## Objective
Meshlets are drawn in one way, through the visibility buffer; the indexed path is the only forward renderer.

## Evidence
- Three opaque paths exist: indexed forward (default, `launch_options.h:521`), mesh forward, visibility. `--render-path visibility` forces the mesh geometry path (`launch_options.cpp:1421`) and the lighting of F10 and later requires visibility (`:1427-1430`): the mesh forward path cannot use it.
- Even in visibility mode `MeshRenderer` requests the generic forward, debug and Hi-Z view pipelines (`mesh_renderer.cpp:104,113-118,126-132`), which visibility never draws and whose debug views it refuses (`:107-108`).
- `--meshlet-object off` (spike S2) and `--meshlet-triangle-cull on` (F6.3, off by default, A/B inconclusive in `docs/opt-log.md`) live in two file globals (`mesh_renderer.cpp:58-59`). They own four entry points, `shaders/meshlet.metal:531-616,618-661,699-774,776-818`: 249 lines.
- Every frame writes nine argument words for the spike (`meshlet.metal:159-161`, `meshlet_transparent.metal:187-189`) that only `--meshlet-object off` reads (`mesh_renderer.cpp:814`). `MeshRenderer::bindFrame` (`:700`) is empty and has no caller.

Uses in the gates, found with `rg "geometry-path.*mesh" tools tests bench` and checked for a visibility flag. None of these eight `tools/f6_check.sh` uses passes one:
| line | what it proves | replacement |
|---|---|---|
| 68 | seven cull variants equal the indexed references | the same variants with visibility, still against the indexed references, within the limits of RF65a-2 |
| 81 | `--debug-meshlets 9` on five scenes | add `--render-path visibility` |
| 90 | three meshlet corruptions fail | the same |
| 100 | GPU scene check and four corruptions | the same |
| 110 | forced overflow equals the indexed image | the same comparison, limits of RF65a-2 |
| 122 | ten event frames, two-phase equals indexed | two-phase visibility against indexed, limits of RF65a-2; and 0 pixels against visibility with culling off, which finds a lost surface smaller than the limit |
| 130 | switch and resize under validation | add the flag |
| 142 | gate preset, p95 and allocations | add the flag; numbers are not comparable with the F6 history |

Other uses: `tools/f16_battery.py:5593` (row 5.2, forward variants on mesh pipelines: retired with them), `:5657` (rows 10.6 to 10.9: add the flag), `:5673` (reference for `f6_check`); `tools/f15_vertex_color_check.py:207,212,213` (three `meshforward` cases: retired, the `forward` and `mesh` cases stay). `tools/harvest_pipelines.sh:40` passes `--post`, which implies visibility: unchanged.

## Contracts
- Indexed and visibility images do not change; the transparent direct words `TRANSPARENT_ARGS_DIRECT` are another buffer and stay.
- `--geometry-path mesh` stays accepted together with visibility, because most tools pass both flags. Alone it is refused with a message that names `--render-path visibility`.
- The independent oracle survives: the indexed image proves the meshlet cook and the mesh stage on eight benches. Today the comparison asks for 0 pixels because both sides use the same forward fragment. The visibility resolve computes derivatives in another way, so equality becomes a limit. `tools/f7_f8_check.py:112-121` already compares the two paths with limits on benches 1 and 4; the other benches need a measured one.
- A comparison of visibility with itself is an addition, never a replacement: it cannot see an error of the cook.

## Solution
Step 1 moves the gates while both paths exist and records that the new form still catches every corruption. Then delete the spike, then the forward raster passes, their pipelines, entry points and debug views. `MeshletDebugView` keeps `None` and `RT`.

Rejected: option A of D11, keeping the path as a reference. It is the least covered path: no F10 or later feature runs on it, and it is the subject of the F6 gates, not their oracle. Rejected: porting the three debug views to the visibility resolve now. No gate uses them; do it when someone needs them.

## Removable
- Options `--meshlet-object`, `--meshlet-triangle-cull` and their fields; `gObjectStage`, `gTriangleCull`; `generic_`, `variants_`, `debug_`, `hizView_`, `featurePipelines_` and the forward branch of `prepareFrame` (`mesh_renderer.cpp:445-472`); `encodeFallbackClass`; `bindFrame`.
- In `meshlet.metal`, the forward and debug stages between lines 449 and 881, except the two `loadMatrix` helpers the visibility stage uses; `meshlet_object`; the two Hi-Z view functions; `MESHLET_ARGS_DIRECT`; `MESHLET_CULL_DEBUG_ALL`. Counter 13 (`MESHLET_COUNTER_EMITTED`) becomes a reserved word so that readback offsets do not move.

## Callers, dependencies, risks
- `engine.cpp:301,303,2539` and the path name `forward-mesh` (`:1063`). The report field `emitted` stays and equals the primitive count, as it does today with the option off.
- `docs/plans/HARDWARE_VALIDATION.md:86` and `docs/ROADMAP.md:415,419` cite this path as F6 evidence: the coordinator records the retirement there, history is not rewritten.
- `tests/test_union_owner_readiness.cpp:428` pins the forward fallback as text and must change with it.
- Tickets 43, 76 and 77 rewrite the parser, 60 and 85 the mesh renderer: rebase on whichever landed.

## Metrics
- Opaque paths 3 to 2; meshlet options 2 fewer; pipelines requested and never drawn in visibility mode 3 to 0; direct argument words 9 to 0. Lines: report `./phosphor quality diff --base`, no target.

## Steps
### Step 1 — Move the gates
**Do:** apply the table to `f6_check.sh` and the battery; measure and freeze the limits of RF65a-2; run old and new form on the parent.
**Green:** RF65a-1 passes on the parent binary, RF65a-2 has a limit per bench and its control exceeds every one.
**Stop if:** a corruption is not detected on the visibility path, or a limit is so wide that the control passes: report it, the path cannot be retired.

### Step 2 — Spike options
**Do:** delete the two options, globals, four entry points, direct words, and the two `meshforward-*` tool cases.
**Red:** `rf.65a.args-layout` fails on the parent.
**Green:** CPU suite green; the option oracle changes only on these two options.
**Stop if:** a reader of words 18 to 26 of the opaque argument buffer appears.

### Step 3 — Forward mesh raster
**Do:** add the refusal, delete the forward and debug stages, their pipelines and `encodeFallbackClass`; the coordinator regenerates `pipelines.mtl4-json` on the device.
**Red:** `rf.65a.mesh-needs-visibility` fails: today the line is accepted.
**Green:** CPU suite, `metal_syntax_check`, RF65a-3 and RF65a-4.
**Stop if:** `meshlet_object` or `meshlet_mesh` is requested by a pass outside `MeshRenderer`.

## Verification
- CPU: `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure`; `cmake --build build/linux --target metal_syntax_check`; `python3 tools/test_f16_battery.py`.
- Device, coordinator only: RF65a-1 to RF65a-4, API and shader validation, the gate preset recorded as a new baseline.

## Done when
- `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` passes, and `rg "meshlet_mesh_(direct|tricull)|meshletObjectStage|encodeFallbackClass" src shaders tools` and `rg "meshlet-object|meshlet-triangle-cull" src tools` find nothing.
- The four gates are recorded with their controls.
- New base recorded: parent sha, list of removed captures (mesh forward and its debug views), no other changed image.
- The coordinator updates the F6 section of `CLAUDE.md`, which documents the removed path and options.

## Rollback
Revert step 3, then step 2. Step 1 stays valid: the visibility gates also pass with the old code.

## Out of scope
- The unused `cameraForward` of `makeCullParams` and the duplicated surface reconstruction: not promoted, see ticket 65. Also out: visibility as the default path, and removing the redundant `--geometry-path` option.

## Cold-read answer key
- Files touched: the twenty-two in `owns`; step 1 touches the first three only.
- First red test: `rf.65a.args-layout`.
- Command that proves it: the `ctest` line, then `tools/f6_check.sh` on the device.
- Stops: no owner decision on D11; an undetected corruption in step 1; another reader of the direct words; another user of the removed stages.
