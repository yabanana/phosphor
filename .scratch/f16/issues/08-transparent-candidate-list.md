# 08: Transparent candidate list (blended instances leave the opaque list; one transparent stream)
Roadmap: F16.1   Blocked by: 06 — the kernels test `MATERIAL_FLAG_BLEND`, the enable condition is `SceneStore::blendedInstanceCount() > 0` (applied bits only) and the run-time BLEND gate of R7 is 06's; 02 — `GPUTransparentCounters`, the constant `TRANSPARENCY`, the candidate-kernel slots `MB_T_*` / `MB_T_BIND_COUNT` and the `MB_GROUP_SUMS` layout; 03 — `--transparency` and the `tcount` corruption value; 04 — the OIT rigs and the runner the gates run through; 01a — `tools/gpu_lock.py`, `tools/f16_band.py`, `tools/f16_exact.sh`; 01b — base references   Blocks: 09a, 09b, 11, 12, 13a, 18a, 18b, 22, 24, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device (wave 8, 2026-11-25: 1516e3ee + d072f5ca; residues W5-R2, W8-R1, W8-R4): the doctest, MSL-syntax and Python gates are green on the merged tree; no box is ticked — the kernel lists against the CPU reference on the four rigs, `transparentKernelsReady()` on M5, the joint gate under `count` / `tcount`, the same-frame regrow on a real capacity growth and the identity battery wait for the final battery. STAGED: the list runs only with `--debug-meshlets > 0` until 09b. Planning status before writing: ready (round 3 corrected) — nothing written yet. One agent-day. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 18.08.a1-a4 PASS (`--debug-meshlets 1` exit 0 on the four rigs, 8 checked frames, `| transparent N |` field present on the blended rigs and absent on `oit-backdrop`, `--debug-meshlets-corrupt id` control exits 1 on `oit-quads`), 18.08.b1-b5 PASS (pre-09b marker tree: `oit-planes-4` equals its `/bg=1` twin, the `--transparency off` control differs), 18.08.c1 / c2 PASS (`corrupt count` / `tcount` exit 1 with the joint-gate overflow line), 18.08.d2-d4 PASS (async compute, graph transients, compute limits >= 1024); ctest 182/182 (list, six-slot fixture and enable-invariant doctests); verified on M5 for its gates

Objective: with `--transparency on` on the visibility path and a referenced blended instance in the scene, the "Meshlet candidates" pass
writes the blended instances' meshlets into **one** transparent candidate list (one range, one set of indirect arguments for ONE draw:
the spec's single transparent stream, directive A2), removes them from the opaque list, and raises one joint overflow gate when either
list overflows; `--debug-meshlets N` checks both lists against an extended CPU reference. Scenes without a referenced blended instance run
the unchanged kernels (descriptors byte-identical).

Design: inside the existing kernels. `slotWeight` (`shaders/meshlet.metal:54-63`) already loads the material record for the class
(`slotClass`, `:48-51`); behind `kTransparency & TRANSPARENCY_BLEND` a new predicate `slotTransparent(material)` (ticket 24 extends it
with the raster-transport bits) routes the slot's weight to a fourth, class-agnostic channel. The count kernel produces 3 opaque sums per
slot group (unchanged layout) plus 1 transparent sum in a separate array; the scan scans the opaque triples as today and the transparent
singles with the same chunked pattern, decides both overflows; the write kernel scatters each slot to its list. The transparent list is in
(slot, meshlet) order; back-to-front order needs a per-instance key and a sort: ticket 11. No per-class transparent regions: culling is off
for the transparent draw and back faces of single-sided materials are discarded in the fragment (spec "One transparent draw stream", 09b).

Contracts touched:
- `shaders/meshlet.metal` (behind `kTransparency & TRANSPARENCY_BLEND`, ticket 02's constant; undefined ⇒ 0 ⇒ the code is absent,
  `shaders/variants.def:22-26`):
  - `slotWeight` (`:54-63`) gains `thread bool& transparent` (always false without the constant).
  - `meshlet_cand_count` (`:66-87`): opaque `groupSums[gid*3 + c]` unchanged and excluding transparent slots; transparent `groupSums[groups*3
    + gid]` (ticket 02's `MB_GROUP_SUMS` layout: channel `[3g, 4g)`).
  - `meshlet_cand_scan` (`:137-169`): `scanTriples` (`:92-123`) as today, then `scanSingles` (same chunked carry pattern, one channel) on
    `groupSums + groups*3`; `overflow = opaqueSum > cap || transparentSum > cap` (the joint gate, spec "either candidate list overflows →
    the frame takes the indexed path"); on overflow both lists' counts are 0 and `gate[0] = 1` (`:165`); writes the transparent range
    `{0, count, 2u, MESHLET_PHASE_A}` (the class word is informational: the object stage of 09b derives the class of each candidate from
    its instance and material, `slotClass`), the object-grid arguments (`writeArgs` pattern `:125-129`) and the direct 2D mesh-grid
    arguments (`:157-159` pattern, x <= 32768) of the ONE transparent draw, and `GPUTransparentCounters::candidates` / `overflow`.
  - `meshlet_cand_write` (`:173-209`): a transparent slot writes its meshlets at `tGroupOffsets[gid] + intra-group prefix`, bounds-checked
    as `:199`. The id corruption test `p.corruptId != 0u && pos == 0u` (`:205`) becomes `p.corruptId == 1u && …`; `p.corruptId == 2u` is
    the new `tcount` corruption (ticket 03): the scan treats the transparent capacity as 0.
  - The phase-B kernels (`:222-288`) never see transparent candidates.
- Kernel slots (frozen by ticket 02 in `src/renderer/meshlet_layout.h:87-102`, directive R1; this ticket binds them): `MB_T_RANGE` (14,
  one `GPUMeshletDrawRange`), `MB_T_ARGS` (15, `u32[6]`: object grid, then direct 2D mesh grid), `MB_T_CANDIDATES` (16,
  `GPUMeshletCandidate[capacity]`), `MB_T_COUNTERS` (17, `GPUTransparentCounters`). The two candidate argument tables
  (`src/platform/metal/mesh_renderer.cpp:131-132`) are created with `MB_T_BIND_COUNT` (21, ticket 02) instead of `MB_BIND_COUNT` (14): the
  base kernels bind slots 0–13 only and their code is unchanged. `GPUMeshletCullParams` unchanged by this ticket (the transparent list
  shares `candidateCapacity`; the triangle budget word of ticket 02 is written by 12).
- `src/platform/metal/mesh_renderer.cpp:241-279` `ensureCapacity`: `FrameSet` (`mesh_renderer.h:125-137`) gains `tCandidates` (cap × 8 B),
  `tRange` (16 B), `tArgs` (24 B), `tCounters` (32 B), allocated through `context.memory()` only while the transparent list is enabled
  (structure change, logged, outside measured frames: O7); `groupSums` grows by `groups × 4 B` (`:264`). `:339-342`: `tcount` sets
  `p.corruptId = 2`. `:440` the "Meshlet frame lists" import size grows by `cap × 8 + 72` B (the transparent buffers belong to the same
  logical resource, bound by address); `:441-451` the pass keeps its accesses and profile string. `:632-667` `encodeCandidates`: binds the
  four `MB_T_*` slots and clears `tCounters` with the existing fill (`:655`). New `MeshRenderer::Options` field `transparentList(bool)`,
  getters `transparentFrame(slot)` and `transparentCounters(slot)` (readback as `counters(u32 slot)`, `mesh_renderer.h:139`).
- Activation without a wrong image (directives N20, R7, R20; decision 11 "nothing falls back to a wrong image silently"): a scene that
  declares a blended material at load requests the three kernels a second time with constant 28 = `TRANSPARENCY_BLEND` **with `loading =
  true`** at load (`PipelineCache::request`, `src/platform/metal/pipeline_cache.h:89-91`: the caller waits for the final object, no
  flexible fallback; prewarm, outside the measured frames; an archive hit with the targeted update below). A run-time edit that makes a
  material BLEND reaches the GPU only through ticket 06's SceneStore BLEND gate, which ticket 22 opens when these kernels (and the
  Transparency pipelines) are final; until then the material is uploaded with bit 4 cleared and `blendedInstanceCount()` does not count it
  (R7). This ticket exposes `MeshRenderer::transparentKernelsReady()` (the three `c28` handles `isFinal`, and 11's once it lands) and
  `MeshRenderer::requestTransparentKernels(bool loading)`. Request rule (planner decision 2, round 2: no R7 deadlock): the kernels are
  requested whenever transparency is effective (`visibility && options.transparency`) and the scene has DECLARED or HELD blended
  materials (06's `blendMaterialCount() + heldBlendMaterialCount() > 0`) — never on applied instances, which cannot exist before the
  gate opens: at load with `loading = true` (the prewarm above), later with `loading = false` on the first frame that meets the rule (22's
  wiring calls it). Invariant, asserted every frame in debug
  builds: the transparent list is enabled only when `transparentKernelsReady()` (R20: no non-final compute pipeline is bound); since the
  enable condition counts applied bits only, a blended surface is never drawn opaque by the visibility path.
- Enable condition (engine, `src/app/engine.cpp:1710`, before `mesh_->prepareFrame`): `visibility && options.transparency &&
  store.blendedInstanceCount() > 0` (presence = referenced blended instances, spec `:194-195`, review M5b). Legacy and mesh-forward paths
  never set it: blended materials stay opaque there (owner G3).
- CPU reference: `src/renderer/meshlet_cull_reference.h:69-86` `buildCandidatesReference` gains `bool splitTransparent` and returns a
  second `MeshletListRef transparent` (one region, slot order); `src/renderer/meshlet_check.cpp:110-121` compares the transparent range and
  list like the opaque ones (message prefix "transparent") and the joint gate.
- Consumers of the changed lists: visibility IDs index the opaque list only (`shaders/visibility_resolve.metal:18-22`), unchanged; "Draw
  build" reads the gate (`shaders/gpu_scene.metal:178-185`; pass declared at `scene_renderer.cpp:427-430` after the candidate hook) with
  joint semantics (13a / 13b); the report `MESHLET` / `SCENE` counters exclude blended meshlets (expected change for blended scenes only);
  `--debug-view meshlets|cull` no longer shows blended meshlets (declared); 09b's object stage reads `tRange` / `tCandidates`; 11 replaces
  the transparent write with the sorted one; 12 adds the triangle counting.
- Pipeline descriptors added (Compute): `meshlet_cand_count`, `meshlet_cand_scan`, `meshlet_cand_write`, each with `c28:u=1`. Targeted
  archive update (`tools/filter_pipeline_harvest.py RAW --constant 28 --skip-present shaders/pipelines.mtl4-json --output KEPT`,
  `tools/merge_pipeline_harvests.py`, `jq -S`): 3 descriptors (2663 → 2666 of the 2876 allowed).
- Graph: no new pass; "Meshlet candidates" keeps its accesses (Dispatch). Graph key unchanged (the candidate pass exists in every mesh frame).

F16 path matrix:
- meshlet: `--debug-meshlets 1` exit 0 on `oit-planes-4`, `oit-quads`, `oit-occluded` and on `oit-backdrop` (no blend: base kernels).
- indexed overflow: `--debug-meshlets 1 --debug-meshlets-corrupt count` on `oit-quads` (both capacities 0) and `--debug-meshlets-corrupt
  tcount` (transparent capacity 0 only): joint gate 1, both counts 0, self-check FAIL by design (exit 1) with the reason "overflow";
  blended surfaces drawn by the opaque fallback until 13a / 13b (declared interim, never merged to main alone).
- forced Apple9: `oit-quads` with `--force-family apple9 --pipeline-sync --debug-meshlets 1`: exit 0 (lists are integer data, identical).
- `--rt on/off`: N/A — the candidate list does not depend on RT; the TLAS reads instances (ticket 18).
- reconstruction (native, MetalFX temporal; MetalFX denoised excluded by owner B3), fog/atmosphere/clouds: N/A (list building only).
- mirrored instances: doctest — a mirrored blended instance and a double-sided one land in the same single transparent list.
- runtime activation: doctest of the enable rule (applied bits only; the held edit of 06's gate enables nothing); the gate is driven by 22,
  which reads `transparentKernelsReady()`.
- partial render: N/A (12). async-compute and graph-transients: `oit-quads` self-check green with each flag; split encoding N/A (it acts
  only on the indexed Forward pass).
- scenes without the feature: `visual_check` 0 px; `MESHLET` counters of the 8 benches identical to the base log.

Fixtures: ticket 04's rigs `oit-backdrop`, `oit-planes-4`, `oit-quads`, `oit-occluded` and their `/bg=1` twins (1280×720, 8 frames, frame
7, seed 1, ticket 04's capture command with `--debug-meshlets 1` added). Doctest fixture: 6 slots (one invalid, one culled, one mirrored
blended single-sided, two blended double-sided, one opaque) with meshes of 1, 3 and 2 meshlets: expected transparent list = the slots in
slot order (one region), opaque list = the one opaque slot.

Reference: `buildCandidatesReference` (portable, `meshlet_cull_reference.cpp:80-112`) extended from the spec text ("excluded where the
opaque list is built … own candidate list … one joint overflow gate"); independent check: the image — with this ticket and no Transparency
pass yet, a blended instance is drawn by nothing, so the `oit-planes-4` capture must equal its `/bg=1` capture.

Gates (no decision-12 id applies; contract checks):
- [x] `--debug-meshlets 1` exit 0, 8 checked frames, on the four rigs — negative controls: `--debug-meshlets-corrupt id` must FAIL on
      `oit-quads` (exit 1, "candidate" mismatch); a reference built with `splitTransparent = false` (doctest) must mismatch the GPU list.
- [x] `oit-planes-4` linear capture == `oit-planes-4/bg=1` capture, 0 ULP (`cmp`) — negative control: the same pair with `--transparency
      off` must differ (the planes are drawn opaque). — final battery (attempt 6): evidenced on the pre-09b marker tree (18.08.b1-b5); the equality cannot hold on the final binary, where the planes are blended
- [x] Joint gate: with `count` and with `tcount`, gate = 1 and both counts 0 on every checked frame (report and self-check log) —
      negative control: a doctest scan with the transparent overflow excluded from the gate (opaque-only rule) must leave the gate at 0
      for `tcount`.
- [x] Doctest: the six-slot fixture gives the expected two lists (literal), a 7th slot index beyond `slotCount` is ignored.
- [x] Enable invariant (R7, R20): a CPU SceneStore with the gate closed and one held blended material gives `transparentList == false`;
      after `setBlendGate(true)` it gives `true` — negative control: an enable rule written on `heldBlend + applied` instances (the
      library-inclusive count) enables the list while the gate is closed and fails the doctest.

Feasibility: one more material-flag test per slot in kernels already reading the record; the scan grows by one single-channel pass (one
threadgroup); measured cost reported by the candidate pass timing on `oit-quads` (expected < 0.01 ms, 64 slots).
Identity: scenes without blended materials: 0 px and 0 ULP, both resolve modules (base kernels, descriptors byte-identical: `ctest -R
pipelines`, `git diff --exit-code 06750122 -- shaders/pipelines.mtl4-json` before the targeted update and only `c28` entries after);
`visual_check` 8 benches + the three graph debug flags; `tools/f16_exact.sh` against `build/f16-baseline/exact` (and the forced-Apple9
baseline, N2); F13/F14 corpus subsets and `f15_check` states unchanged (no blended material there except the four corpus models, whose
captures change by design only once 09b draws them; here they lose their blended surfaces: interim, never merged alone).
Determinism: bit-reproducible (stable scans; the lists are a pure function of slots and flags).
Cost: featureless scenes 0 (base kernels); blended scenes +1 single-channel scan inside the existing dispatch, + cap × 8 B per frame slot
(`oit-quads`: < 1 MiB). D2 band once (the candidate kernels' source text changed): `tools/f16_band.py` defaults (5-replica paired
rotation, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms, quiet gate). No GPU struct growth here.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I
tools/f16_check.py --run --expect red --out build/f16-check/t08 --only oit-backdrop --only oit-planes-4 --only oit-planes-4/bg=1 --only
oit-quads --only oit-occluded --extra=--debug-meshlets --extra=1` (≈1 min GPU; the runner holds the lock and passes `--pipeline-sync`);
the two overflow runs directly (exit 1 expected by design, which the runner would reject): `python3 tools/gpu_lock.py build/release/phosphor
<oit-quads capture command of ticket 04> --debug-meshlets 1 --debug-meshlets-corrupt count --report build/f16-check/t08/ovf.json` and
the same with `tcount` (seconds each); harvest: `python3 tools/gpu_lock.py build/release/phosphor <oit-quads capture command>
--harvest-pipelines build/f16-harvest/t08.raw.json`, then the three archive steps; `tools/archive_check.sh build/release
build/reference-f16-base` and `tools/hitch_check.sh build/release` through `gpu_lock.py` (≈10 min); `visual_check` ×4 (plain and `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min); D2 band
(≈25 min, quiet, AC). Battery: `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.
Timebox and fallback: one day. If the specialised kernels cannot be served as `loading` requests (compute pipelines have no fallback
object, `pipeline_cache.h:103-107`), the transparent list is built by three separate always-requested `c28` kernels in the same pass (same
layout, requested at scene load when the scene has a blended material), declared.
Out of this ticket: drawing the list (09b), the object-stage test against the final Hi-Z (09b), back-to-front order (11), the triangle cap
(12), the indexed fallback for blended instances (13a / 13b), raster-transport instances (24), facing verification (19), activation
counting (22).

## Findings recorded while writing

1. The spec's first-draft "Transparent candidates" pass cannot honour "either list overflows → indexed": "Draw build" reads the gate right
   after "Meshlet candidates" (`scene_renderer.cpp:427-430`, gate `mesh_renderer.cpp:350-351`). The list is built inside "Meshlet
   candidates" (the spec now says so; directive A7).
2. The visibility path clamps the capacity to `VISIBILITY_CLUSTER_LIMIT / 2` (`mesh_renderer.cpp:242-244`); the transparent list is not in
   the visibility IDs and could use the unclamped bound, but shares the clamp for one capacity value in `GPUMeshletCullParams` (declared,
   writer finding C-m19).
3. After this ticket alone, blended instances are drawn by nothing on the visibility path (and opaque in forced-overflow frames) until 09b
   and 13a / 13b: the phase branch must not be released between them.

## Round 1 changes

- OIT lane: B1 / A2 (one transparent range and one draw's arguments, no per-class regions), M5a / A7 (list inside "Meshlet candidates",
  no extra pass), M5b (enable on referenced blended instances), M5c / N20 (prewarm at load as `loading`; run-time BLEND edits deferred by 22 until the kernels are final, so
  activation never draws blended surfaces opaque), B3 / A1 (band text).
- New `tcount` control for the transparent half of the joint gate (03's value; 13's proposed addition adopted); `GPUTransparentCounters`
  from 02.
- Dependencies (N17): blocked by 01, 02, 03, 04, 06.

## Round 2 changes

- OIT review B1 / directive R7: the run-time BLEND deferral is no longer "22's alone": it is 06's SceneStore gate driven by 22; this
  ticket exposes `transparentKernelsReady()`, requests the kernels when an edit is held, and enables the list on applied bits only
  (doctest with control). Directive R20: the list is enabled only with final `c28` kernels (asserted).
- Directive R1 / OIT review m5: the `MB_T_*` slots, `MB_T_BIND_COUNT` and the `MB_GROUP_SUMS` layout are ticket 02's; this ticket binds
  them (no slot is declared here).
- Directive R8: the order is produced inside "Meshlet candidates" (11); no "Transparent order" pass exists.
- Blocked by split into 01a / 01b (R6); Blocks adds 22. Directive R19: the capture and overflow commands are 04's capture command plus
  `--debug-meshlets 1 [--debug-meshlets-corrupt count|tcount]`, accepted on the mesh path (`src/core/launch_options.cpp:1492-1497`).
- Planner decision 2 (round 2): `requestTransparentKernels(bool loading)` requests on declared or held blended materials (06's counts),
  never on applied instances (no R7 deadlock).

## Round 3 changes

- No round-3 review item targets this ticket (OIT review: every precision item satisfied).
- Directive S13: Blocks regenerated as the reverse of the Blocked-by lines (09a, 18a, 18b, 45, 46 added; 13b removed: its line does not
  name 08).
