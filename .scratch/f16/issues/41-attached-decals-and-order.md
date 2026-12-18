# 41: Decals attached to instances ("Decal rows" pass) and overlap order
Roadmap: F16.4
Blocked by: 01a — GPU lock, `tools/f16_exact.sh`, `tools/f16_band.py` (D2 band and the budget rotation); 01b — `build/reference-f16-base`,
`build/f16-baseline/exact` (identity proofs); 03 — `--debug-decals-corrupt order | attach`, `decals.rejected_last`,
`decals.deferred_frames_total`; 04 — bench class `TransparencyValidation`
(the rigs below), `tools/f16_check.py` with the DEC-8 / DEC-9 entries of its runner table (directive S2) and the DEC-6 key
`dec-overflow` (directive S3); 36 — `DecalComponent`, `extractDecals` and `decal_math.h`, which this ticket edits;
37 — `DecalPasses`, the frame block and "Decal tile mask", which read the resolved rows; 38b1 — the hook, the decal stage, the guide
gates and `tools/f16_reference.py decal`; 38c — the overflow hook (the flat `instanceSlot` statement) and the DEC-6 backend
`tools/f16_decal_overflow_check.sh` (DEC-6 on the attached and order rigs is a gate here)
Blocks: 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: 98bbf809, 41b eb65c26e; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): DEC-8 1/1 (1/1), DEC-9 1/1 (1/1), DEC-2 2/2 (2/2), DEC-3 2/2 (1/1), 14/14 keys including `decal-attached-rows` (control `mask` fails); 6.41.e and 22.41.f1 PASS; D2 band met (+0.008 ms) and cost row 9 met (resolve 0.049 ms, mask 0.014 ms, 0.190 MiB); PARTIAL: device gates met; open boxes: shader validation not run on its RT rig (battery rule) and GPU allocations 0 not evidenced on the capture rig. Planning status before writing: ready (round 3 corrected) — about 1.5 agent-days, argued exception to the one-day rule (directive S14): the attachment
contract (incarnation rule, "Decal rows" pass with readiness, slot test) is one result that DEC-2 / DEC-8 can only verify together.
Named split point if the day is exceeded: 41a = attachment, "Decal rows", the slot test, the `decal-attached` family with DEC-2, DEC-3,
DEC-6, DEC-8 and the readiness case; 41b = the `decal-order` family (DEC-9, `-swapped`, DEC-6 on it), the budget rotation and the D2
band. Owner of DEC-8 and DEC-9 (directive S2). Nothing built yet.

Orchestrator note (2026-11-25, brief 38b1, reviewed; binding for this ticket's brief): 38b1 applies decals through `#ifdef PHOSPHOR_DECAL_MODULE` blocks compiled only in a NEW shader module (`shaders/material_passes_decals.metal`, functions `phx_decal::…`, plus function constant 29), not through `if (kDecals)` branches in existing functions, so the existing modules' AIR stays byte-identical (gate 38B1-BASE-AIR). The decal arithmetic lives in `src/renderer/decal_apply.h` (C++ / MSL, `PHOSPHOR_FP_STRICT`); `shaders/decal_hook.h` only copies values (a doctest forbids arithmetic there). Where this ticket's text below says otherwise, this note wins: attachment and order extend `src/renderer/decal_apply.h` (one shared header) and 37's `readiness_` list (38b1 does NOT append to it: its site handles are checked per frame through `setSitesReady`).

Objective: a decal with `attachedTo` follows the CURRENT world transform of that instance, including transforms that exist only on
the GPU (motion roots, hierarchy children), and modifies only pixels of that instance's slot; overlapping decals apply in (sort order,
entity id) order whatever the creation order. Verified with DEC-2 / DEC-3 on a moving receiver whose decal box contains pixels of a
foreign slot, and with creation-order permutation captures. One agent-day: one CPU rule, one compute pass, one hook line, two rig
families.

## Contracts touched
- `src/scene/components.h` (`DecalComponent` of 36): `attachedTo` (EntityID) becomes live and a CPU-only `u32 attachedIncarnation`
  is added (no GPU layout change). With `attachedTo` set, the decal's `TransformComponent` is LOCAL to the attached instance (the
  convention of `HierarchyComponent`, `src/scene/components.h:23-30`).
- EntityID recycling (review m15): `ECS::createEntity` reuses destroyed ids LIFO (`src/scene/ecs.cpp:9-14`) but gives every entity a
  globally unique incarnation (`src/scene/ecs.cpp:21`, accessor `ECS::incarnation`, `src/scene/ecs.h:279`, 0 for a dead id). The
  attaching code stores `attachedIncarnation = ecs.incarnation(attachedTo)`; `extractDecals` rejects (counts in `rejected`, never
  uploads) a decal whose `ecs.incarnation(attachedTo) != attachedIncarnation`, so a recycled id never inherits the decal. Tested by
  `decal-attached-orphan-reuse` below.
- `src/renderer/decal_scene.cpp` (36): an attached decal gets `flags |= DECAL_FLAG_ATTACHED` (256, ticket 02), `instanceSlot =
  store.slotOf(attachedTo)` (`src/renderer/scene_store.h:185`; `~0u` -> rejected), `worldToDecal` = the inverse of its LOCAL matrix
  (instance space -> decal space). The slot and the incarnation are read from the same frame's store and ECS.
- Why the CPU cannot finish the row: the world matrix of a hierarchy child or of a `MotionComponent` root is computed on the GPU by
  "Scene transforms" (`src/scene/components.h:23-43`; world = translate(orbit(t)) * rotateY(a(t)) * transform.worldMatrix; pass
  `PASS_SCENE_TRANSFORMS`, `src/renderer/gpu_scene_layout.h:138`, added at `src/platform/metal/scene_renderer.cpp:407-408`);
  `GPUInstance::modelMatrix` (`src/renderer/gpu_types.h:37-43`) in the instance buffer is the only current value.
- New graph pass "Decal rows" (review m16: the spec's pass table, `spec.md:450`, is followed: a separate compute pass). Presence
  (review round 2 M1, directive R20): the frame's table has at least one attached row AND `decalsReady` (38b1), which from this ticket
  includes `PipelineCache::isFinal(decal_rows_resolve)` while an attached row exists; `pipelines_.compute(h)` is never called on a
  non-final handle (`src/platform/metal/feature_pipelines.h:50`, precedent `visibility_renderer.cpp:220`). While the pipeline compiles,
  no decal is applied in the frame (all or nothing: free rows included), 37's mask pass is absent and `decals.deferred_frames_total`
  counts the frame. The pipeline is requested at scene load when the scene declares an attached decal, else at the first frame with
  one. kernel `decal_rows_resolve` in `shaders/decals.metal` (37), <= `DECAL_MAX`
  threads, one dispatch: for an attached row `worldToDecal = localRows x decalInverseAffine(instances[instanceSlot].modelMatrix)`
  (`decalInverseAffine` added to `src/renderer/decal_math.h`, contraction off like the rest of the header); a row whose instance has
  `INSTANCE_FLAG_VALID` clear (`gpu_types.h:53`) or a singular matrix (|det| < 1e-12) gets its channel bits cleared and adds 1 to a
  counter word; free rows are copied unchanged. Reads the upload rows (frame ring) and `scene_.dataRef()` (instances,
  `src/platform/metal/scene_renderer.h:94`) at `StageDispatch`, which orders it after "Scene transforms"; writes "Decal rows (resolved)"
  (64 x 128 B buffer per frame slot through `context.memory()`, `ImportPerFrame`) at `StageDispatch`.
- `src/platform/metal/decal_passes.cpp` (37): declared in `declareFrameGraph` right after the scene passes
  (`src/app/engine.cpp:2399-2404`), before "Decal tile mask"; when present, "Decal tile mask" reads "Decal rows (resolved)" at
  `StageDispatch` (queue-order Dispatch barrier) instead of the upload rows, and the frame block's `decals` address
  (`GPUDecalFrame::decals`, offset 0, ticket 02) points at the resolved buffer. `DecalPasses::version()` also flips with the presence
  of an attached row (graph key member `decalResources` of 37): one graph compile when the first attached decal appears or the last one
  goes.
- Readers of the resolved rows (graph reads declared next to the masks): "Material resolve" and "Pre-resolve material lighting guides"
  at `StageDispatch` (38b1), "Visibility overflow fallback" and "Indexed overflow material receivers" at `StageFragment` (38c; a Fragment
  consumer of a queue barrier is legal, nothing in those encoders produces the rows).
- `shaders/decal_apply.h` (38b1), one statement in the row loop: `if ((row.flags & DECAL_FLAG_ATTACHED) != 0u && row.instanceSlot !=
  in.instanceSlot) continue;` — `SurfaceInput::instanceSlot` (02) is `candidate.slot` in the resolve and the guides kernel
  (`shaders/visibility_resolve.metal:126-127`, `:456-457`) and the flat `instanceSlot` interpolant in the overflow fragments
  (`shaders/forward_surface.inc:16`, written at `:53`), set by 38b1 / 38c.
- Order: the table order of 36 = ascending (sortOrder, entity id); the hook iterates set bits in ascending order, so a higher sort order
  is applied later (on top); ties by entity id (deterministic for a given creation script; with recycled ids the tie order follows the
  recycled id). Not a support id, by 03's ruling ("Not support ids (stated by their tickets): the overlap tie order of decals that
  follows a recycled EntityID (41: order is a contract, not an approximation)", review round 2 m5): the order rule (sort order, then
  entity id) is the contract and is stated here, in the spec's decal section and in the handoff; content that needs a defined order
  between two decals gives them different sort orders.
- Readiness (38b1's all-or-nothing `decalsReady`): with an attached row, `decal_rows_resolve` is one of the pipelines that must be
  final before decals are applied and before "Decal rows" / "Decal tile mask" enter the graph; until then `decals.deferred_frames_total`
  counts the frame. `DecalPasses::version()` flips when it becomes final (one graph compile).
- Structs: `GPUDecal` unchanged (02; `reserved[2]` stays 0, A10). Function constants: none new. Pipeline descriptors: +1 compute
  (`decal_rows_resolve`, no constants), requested at the first attached decal; targeted archive update by function name as in 37
  (harvest `decal-attached`, `tools/filter_pipeline_harvest.py --function decal_rows_resolve` (the option 37 adds), merge, `jq -S`):
  +1 descriptor.
- Negative-control switches (03, N15): `--debug-decals-corrupt order` (table left in creation order) and `attach` (the slot test
  skipped).
- Self-check `--debug-decals N` (37): also reads back "Decal rows (resolved)" and compares each attached row with the CPU twin
  (`motionWorld` / hierarchy composition of `src/renderer/transform_math.h:52-58`, the F5 reference, evaluated from the uploaded motion
  table) within 1e-5 relative; line `DECALS check frame F | PASS|FAIL`.
- Consumers of the changed data: the hook at every site (same address field, no other shader change); the report (`decals.rejected_last`).

## F16 path matrix
- meshlet: every gate below.
- indexed overflow: DEC-6 (constant form) on `decal-attached` and `decal-order` through the runner key `dec-overflow` (directive S3:
  this ticket adds `/rig=decal-attached` and `/rig=decal-order` to the key; 38c's backend `tools/f16_decal_overflow_check.sh`, forced overflow `--debug-meshlets 1 --debug-meshlets-corrupt
  count`, A11): the overflow fragments test the slot through the flat interpolant.
- forced Apple9 (N2): `decal-attached` with `--force-family apple9 --pipeline-sync`: `guide-albedo` and `guide-material` 0 ULP against
  the native run (guides are written before every preset-dependent pass; "Scene transforms" and "Decal rows" do not depend on the
  family), DEC-2 / DEC-3 verdicts re-evaluated on the Apple9 run, `fallbackDraws == 0`, `hardware.effective_capabilities == apple9`.
  The HDR is not compared (ReSTIR presets, `src/platform/metal/direct_lighting_passes.cpp:95,174`). `decal-attached-unlit`: HDR 0 px
  native vs Apple9 (no preset-dependent pass in U).
- `--rt on/off`: guide gates in mode R (`--rt on`); `decal-attached-unlit` (U, `--rt off`): HDR outside the footprint 0 ULP against
  `decal-attached-away-unlit` (DEC-3 HDR form) and the post pixels of the box unchanged in the HDR.
- reconstruction: native in every gate. MetalFX temporal (N10, U + `--post --upscaler temporal`): `decal-attached-unlit` 128 frames,
  reported only (an attached decal moves with its receiver, so the motion vectors of the receiver describe it; no reactive rule for
  decals, declared `no_reactive_rule_for_moving_decals_metalfx_temporal`); clip evidence belongs to 42 (case `decal-attached`,
  information). MetalFX denoised: N/A (excluded from F16, owner B3).
- fog / atmosphere / clouds: N/A — the gates read guides, written before them.
- mirrored instances: `decal-attached-mirrored` (panel instance with scale (-1, 1, 1)): DEC-2 and DEC-3 with the same reference.
- runtime activation: `decal-attached-orphan` (panel destroyed at frame 60) and `-orphan-reuse` (frame 61 creates a quad that reuses
  the panel's EntityID): from frame 60 the decal is absent everywhere, `decals.rejected_last == 1`, the guide capture of frame 70 equals
  `decal-attached-away` on every pixel outside the panel's former area. The "Decal rows" pass leaves the graph at frame 60 (one graph
  compile, report pass list). Readiness without `--pipeline-sync` (M1): `decal-attached` run with `--no-pipeline-archive` and without
  `--pipeline-sync`, `MTL_DEBUG_LAYER=1`: no crash, exit 0, 0 validation lines, `decals.deferred_frames_total >= 1`, "Decal rows" present
  in the last frame's `passes[]`, `--debug-decals 1` PASS on every frame in which the passes are present.
- partial render: N/A — compute only, no geometry.
- async-compute and graph-transients: `decal-attached` with each flag and `--debug-decals 1`: self-check green, `guide-albedo` 0 ULP
  against the plain run. Split encoding: N/A (acts only on the indexed Forward pass).
- scenes without the feature: scenes without attached decals have no "Decal rows" pass (pass list) and run the 38b1-40 code unchanged;
  scenes without decals unchanged (0 px, no descriptor).

## Fixture (rigs of `TransparencyValidation` (04), `--bench 2 --material-scenario NAME`; the decal stage of 38b1: floor, wall, sun,
## camera (0, 2.5, 4.0) -> (0, 0.5, 0), fovY 60 deg, no local light, environment 0; mode R unless suffixed; 1280x720, 128 frames,
## capture of frame 127, `--fixed-timestep`, `--lighting-seed 1`, `--pipeline-sync`)
- `decal-attached`:
  - post (foreign slot): static root, box 0.2 x 1.0 x 0.2 m centred (0, 0.5, 0), stage grey, no motion.
  - panel: quad 1.0 x 1.0 m (8 x 8 quads), stage grey, double sided, base rotation R_x(-90 deg) (local +Z -> world +Y, local +Y ->
    world -Z), `MotionComponent` root: centre (0, 0.3, 0), radius 0.2, phase 0, height 0, speed class 40. The post pierces the panel.
  - decal attached to the panel: local centre (0, 0, 0), local size (0.8, 0.8, 0.5), identity local rotation (projects along the panel
    normal = world Y), colour (0.1, 0.8, 0.2), colour channel only, opacity 1, sort order 0. 1 decal.
  - Motion at the captured frame (computed): `sceneTime_` is advanced before the motion table is filled (`src/app/engine.cpp:1506`,
    `:1668`), so frame 127 has t = 128/60 = 2.13333 s; class 40 has speed 0.05 + 1.5 x 40/63 = 1.002381 rad/s, even = forward
    (`src/renderer/transform_math.h:79-82`, `SCENE_MOTION_CLASSES = 64`, `gpu_types.h:526`); a = 2.13841 rad (122.5 deg); panel centre
    (0.2 cos a, 0.3, 0.2 sin a) = (-0.1075, 0.3, 0.1686). The panel moves 3.3 mm and turns 0.96 deg per frame.
  - Foreign-slot overlap (review M8, N19), at every frame and at frame 127: in the panel's frame the decal box spans +-0.4 m along both
    in-plane axes and world y in [0.3 - 0.25, 0.3 + 0.25] = [0.05, 0.55]; the post centre is 0.2 m from the panel centre and its corners
    are at most 0.2 + 0.1 sqrt(2) = 0.341 m < 0.4 m from it along any panel axis, for every angle a. So the post segment y in [0.05,
    0.55] lies inside the box; the part above the panel, y in [0.3, 0.55], is visible from the camera (above the panel plane, nothing
    in front of it). Its +z face (x in [-0.1, 0.1], z = 0.1) at about 4.42 m from the camera covers 0.2 x 623.5 / 4.42 = 28 px by
    0.25 x cos(28.0 deg) x 623.5 / 4.42 = 31 px: about 870 pixels of slot "post" inside the attached box (focal length 360 /
    tan 30 deg = 623.5 px). The floor (y = 0) is outside the box (y >= 0.05): the post is the only foreign surface inside it.
  - Variants: `-hier` (the post is a `MotionComponent` root, centre (0, 0.5, 0), radius 0, speed class 40, and the panel a
    `HierarchyComponent` child of it with local position (0.2, -0.2, 0) and rotation R_x(-90 deg): the relative geometry, hence the
    overlap argument, is the same), `-mirrored` (panel scale (-1, 1, 1)), `-away` (the decal's local centre displaced to (0, 0, -50)),
    `-unlit` / `-away-unlit` (mode U), `-orphan` (panel entity destroyed at frame 60, capture of frame 70), `-orphan-reuse` (as
    `-orphan`, plus at frame 61 a new quad entity 0.5 x 0.5 m at (2.0, 0.01, 1.0), facing up, which reuses the panel's EntityID through
    the LIFO free list; capture of frame 70).
- `decal-order`: floor; decal A centre (-0.2, 0, 0.4), size (1.2, 1.2, 0.6), R_x(-90 deg), colour (0.9, 0.1, 0.1), sort 0; decal B
  centre (0.3, 0, 0.6), same size and rotation, colour (0.1, 0.1, 0.9), sort 1; decal C centre (0.0, 0, 0.9), same size and rotation,
  colour (0.1, 0.9, 0.1), sort 1, opacity 0.5 (tie with B, resolved by entity id). Variants: `-o0`..`-o6` = seven creation orders
  (forward, reversed, five shuffles with std::mt19937 seeds 1..5); `-swapped` (sort orders of A and B exchanged); `-away`. 3 decals.
- Budget variant `cost-decals/attached=1` (the `cost-decals` rig of 37 with its 64 decals attached to the back-wall instance; A arm
  `cost-decals/bg=1`): makes "Decal rows" present.

## Reference
`tools/f16_reference.py decal` (38b1) extended with attachment and order. Instance matrices (review checklist item 4, decided now): the
`--export-reference DIR --export-reference-frame 127` snapshot, whose `instances[].world` are the WORLD matrices copied from the GPU
instance buffer after the scene producers of the same frame (`src/platform/metal/reference_snapshot.h:7`, copy at
`src/platform/metal/reference_snapshot.cpp:41`, JSON at `src/renderer/offline_reference.cpp:251-254`, with slot and generation); the
reference takes the panel's and the post's matrices from it by slot (the report lists the slots). The Python twin of
`transform_math.h` is NOT used for the reference (it is the independent check below). Geometry: panel and floor are analytic planes,
the post an analytic box (occluder and foreign receiver); pixel-centre rays in double precision; rows from the rig constants composed
with the exported instance matrix (not from the engine's resolved rows); the slot rule applied by surface identity. No noise.
Independent validation: (a) the panel matrix of the snapshot against the closed-form motion of the fixture (a = 2.13841 rad, centre
above): max element difference <= 1e-5; (b) the panel plane of the reference against the engine's `--capture-linear-signal
shadow-position` capture (allowed in mode R: `src/core/launch_options.cpp:1408` needs a lighting producer): max distance <= 1e-4 m on
panel pixels.

## Gates (frozen before measurement; ids and thresholds verbatim from decisions/12)
- [x] DEC-2 footprint | analytic projection of the box on planes, constant decal | albedo guide (`guide-albedo`) inside the footprint
      minus a 1-pixel band | max abs <= 2^-10 | negative control: box scaled by 1.05 in the reference (expected max abs >= 0.3 on the
      enlarged rim: decal green against stage grey) — on `decal-attached`, `-hier`, `-mirrored`, `decal-order` (each decal's visible
      part, the overlaps with the order rule applied).
- [x] DEC-3 outside | capture with the decal parked out of view (`-away`) | guides outside the footprint plus a 1-pixel band, every mode;
      HDR only in legacy mode (realised by mode U, conventions) | 0 ULP | none (identity) — on `decal-attached` (signals `guide-albedo`,
      `guide-normal`, `guide-material`, `guide-emission`, `resolve-normal`) and `decal-attached-unlit` (HDR). The ~870 post pixels inside
      the box belong to another slot and count as "outside".
- [x] DEC-6 overflow | meshlet capture vs forced indexed overflow capture | constant decals: max abs on the albedo / roughness guides
      minus a 1-pixel footprint band | <= 2e-3 | decal hook removed from the overflow fragment (`--debug-decals-corrupt no-overflow`;
      expected max abs >= 0.3 inside the footprint) — on `decal-attached` and `decal-order` (runner key `dec-overflow`, red control
      `dec-overflow-no-overflow` of 38c).
- [x] DEC-8 attachment slot | the parked-decal twin | `guide-albedo` on pixels of a foreign instance slot inside an attached decal's
      box | 0 ULP | negative control: `--debug-decals-corrupt attach` (about 870 pixels must change). (Copied verbatim from decision
      12.) Realised as: runner key `dec-attach` = `guide-albedo` of `decal-attached` (and `-hier`, `-mirrored`) against `-away` on the
      pixels of slot "post" inside the attached box (the mask comes from the reference's surface identity, ~870 pixels at frame 127):
      0 ULP; red key `dec-attach-control` = the same with `--debug-decals-corrupt attach`: expected about 870 pixels with |delta R| =
      0.4 (decal green 0.1 against grey 0.5), runner exit 3 if it does not differ.
- [x] DEC-9 creation-order independence | captures of the same decals created in 7 orders | `guide-albedo` between any two | 0 ULP |
      negative control: `--debug-decals-corrupt order` (reversed tie order must differ in the overlap). (Copied verbatim from decision
      12.) Realised as: runner key `dec-order` = `guide-albedo` of `decal-order-o0`..`-o6`, 0 ULP between any two (21 pairs); red key
      `dec-order-control` = `--debug-decals-corrupt order` on `-o1` (reversed creation, table left in creation order): must differ from
      `-o0` in A∩B (A over B instead of B over A, delta >= 0.8) and in B∩C (the B / C tie reversed).
Ticket acceptance:
- [x] `-swapped`: in A∩B minus C the albedo is A's colour (B's in the unswapped rig); in B∩C: B x 0.5 + C x 0.5 when C has the higher
      entity id (the reference decides from the entity ids in the report).
- [x] `--debug-decals 1`: resolved rows match the CPU twin on `decal-attached` and `-hier` every frame; `--debug-decals-corrupt mask`
      still fails (37's control unaffected).
- [x] `-orphan` and `-orphan-reuse`: frame-70 guide captures equal `decal-attached-away` outside the panel's former area (0 ULP) and the
      reused-id quad is not decorated; `decals.rejected_last == 1`.
- [ ] API + shader validation clean on `decal-attached`; `GPU allocations` 0 in measured frames; earlier decal gates unchanged
      (DEC-1/2/3 of 38b1 re-run: free rows are copies). — open at the final battery (attempt 6): shader validation not run (RT rig, 22.41.f1 API layer only) and GPU allocations 0 not evidenced (capture runs report 84-87 one-shot readback allocations, no warmed twin)
- [x] Readiness without `--pipeline-sync` (path matrix, M1): as stated there.
- [x] Budget (decision 13, verbatim row "Decals, 64 decals covering 25 % of the screen | resolve + guides delta <= 0.6 ms; tile mask
      <= 0.05 ms; <= 1 MiB") re-measured on `cost-decals` and on `cost-decals/attached=1` with the band tool's rotation (directive R24;
      A arm `cost-decals/bg=1` for both); the "Decal rows" p50 (median over replicas, minima published) is reported next to it.
- [x] D2 band (review round 2 m9): `tools/f16_band.py` defaults (5 replicas, median of the per-replica GPU p95 deltas <= 0.10 ms against
      main 06750122, absolute <= 16.67 ms, 0 allocations, quiet gate): the slot test adds a guarded statement inside the hook.

## Feasibility
DEC-2 on the moving receiver: the engine inverts a float32 instance matrix on the GPU, the reference composes double-precision rows
with the same float32 matrix from the snapshot; the box boundary moves by about 1e-6 m, inside the 1-pixel band (about 7 mm at
4.4 m); inside the footprint the albedo is the constant colour (opacity 1: `base x 0 + decal x 1`, exact). The slot test is an integer
compare, so DEC-3 on the post pixels is exact and the `attach` control changes about 870 pixels by 0.4: discriminating by construction
(computed above, at every frame). Order: one table, one iteration order; creation order cannot reach the GPU except through the `order`
switch. The recycled-id test is a CPU integer compare.

## Identity
0 ULP between creation orders; 0 ULP outside footprints (guides; HDR in U); the declared DEC-2 / DEC-6 bounds inside. Module: fast
(featureless rigs).

## Determinism
Bit-reproducible with the fixed timestep (the motion angle is a function of the frame time, the sin/cos table is computed in double and
cast once, `transform_math.h:84-93`); entity-id ties are deterministic for a given creation script (declared content-order dependent).

## Cost
Estimate: "Decal rows" = one dispatch of <= 64 threads with one affine inverse each (< 5 us of GPU time, but a separate small encoder:
the measured bimodal cost of small encoders applies, compare per-round minima); 8 KiB per frame slot. Budget (decision 13): "tile mask
<= 0.05 ms; <= 1 MiB" unchanged in meaning ("Decal rows" is not part of the tile-mask row: reported). D2 band: run (review round 2 m9:
`decal_apply.h`'s new statement is behind `kDecals` inside `shadeSurface`; evidence = `tools/f16_exact.sh` byte-identical AND the band).
`f15_check` / F13-F14 corpus: evidence of record in 46 rows 8-9 (not re-run here). Struct growth: none (the `attachedIncarnation` is
CPU-only).

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync`; battery pacing between blocks)
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
cmake --build build/release -j 8 && ctest --test-dir build/release -R "decal" --output-on-failure            # ~3 min CPU
$F16 --run --expect green --only decal-attached --only decal-attached-hier --only decal-attached-mirrored \
     --only decal-attached-unlit --only decal-attached-orphan --only decal-attached-orphan-reuse              # ~14 captures, ~6 min GPU
$F16 --run --expect green --only dec-attach --only dec-order --only decal-order-swapped                      # DEC-8, DEC-9: ~12 captures, ~4 min
$F16 --run --expect red   --only dec-attach-control --only dec-order-control                                  # controls: must FAIL (exit 3 otherwise)
$F16 --run --expect green --only decal-attached-apple9 --only decal-attached-async --only decal-attached-transients   # ~3 min
$F16 --run --expect green --only dec-overflow          # DEC-6 constant form, now with decal-attached and decal-order in its rig list, ~10 min
# readiness without --pipeline-sync (M1; not a runner key), ~20 s
MTL_DEBUG_LAYER=1 python3 tools/gpu_lock.py build/release/phosphor --scene procedural --bench 2 --material-scenario decal-attached \
  --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi off --reflections off --ao off \
  --lighting-denoise off --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync \
  --no-pipeline-archive --debug-decals 1 --report build/f16-t41/attached-nosync.json
# budget (R24) and D2 band, quiet window, ~45 min; the args file of 37 and 01a's `--scene-args` / `--statistic p50` / `--pass` (all defined by 01a)
python3 -I tools/f16_band.py run --out build/f16-band/t41-cost --scene-args build/f16-args/cost-decals.args --statistic p50 \
  --pass "Material resolve" --pass "Pre-resolve material lighting guides" --pass "Decal tile mask" --pass "Decal rows" \
  --arm bg=build/release/phosphor,--material-scenario,cost-decals/bg=1 --arm decals=build/release/phosphor,--material-scenario,cost-decals \
  --arm attached=build/release/phosphor,--material-scenario,cost-decals/attached=1
python3 -I tools/f16_band.py run --out build/f16-band/t41 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor
python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t41 && for f in build/f16-baseline/exact/*.pfm; do cmp $f build/f16-exact/t41/${f:t}; done
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base   # 0 px, ~3 min; again with EXTRA_ARGS=--debug-async-compute and --debug-graph-transients
python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base   # ~5 min
python3 tools/battery_pause.py --rest 120 --low 40 --high 60                               # between blocks
```
Total about 90 min of GPU including the rotations. Launcher check (R19): mode R carries `--rt on`
(`src/core/launch_options.cpp:1371-1372`) and allows the `shadow-position` capture of the reference validation (`:1408`); mode U has no
lighting flag (`--upscaler temporal` accepted, `:1360`); environment 0 (`:1391`).

## Timebox and fallback
About 1.5 agent-days (review round 2 m16: incarnation rule, compute pass with readiness, self-check twin, reference extension, two rig
families, archive update, budget variant). Fallback if the GPU row resolve cannot be finished in the timebox: attachment is limited to instances whose world matrix the
CPU owns (roots without `MotionComponent` or `HierarchyComponent`), the others are counted in `rejected`, and the support table
declares it — an owner item (F3 of the batch says dynamic objects are in), so the ticket closes partial, not "done".

## Effect on existing checks
Scenes without decals: unchanged (no pass, no descriptor). Scenes with free decals only (38b1-40 rigs): no "Decal rows" pass, the hook's
new statement is skipped for unattached rows, so every earlier decal gate gives the same numbers (re-run DEC-1/2/3). `visual_check`,
the F13/F14 corpus, `f15_check`: 0 px (no constant-29 descriptor changes; `decal_rows_resolve` is requested only with an attached decal).
Proof: the archive diff shows only the added `decal_rows_resolve` descriptor; `tools/f16_exact.sh` 5 PFM byte-identical.

## Out of this ticket
Decals that follow skinned or deformed geometry (no such geometry in the engine). Which 64 decals survive when the scene has more
(36 keeps the smallest keys). Temporal behaviour of attached decals: 42 (information case).

## Proposed additions (for the planner)
- A decision-13 row (or a "reported" note) for the "Decal rows" pass cost.

## Round 1 changes
- M8, N19: fixture redesigned: a foreign-slot post inside the attached box at every frame, overlap computed (about 870 px); the
  `attach` control is discriminating by construction.
- Checklist item 4: instance matrices taken from the `--export-reference` snapshot (GPU world matrices of the frame, verified in code);
  the Python twin is the independent check.
- m15: recycled EntityIDs handled by a CPU-only `attachedIncarnation` checked against `ECS::incarnation`; fixture `-orphan-reuse`.
- m16: "Decal rows" is a separate compute pass present only with an attached decal (spec pass table), not a dispatch of "Decal tile mask".
- B1, N1: guide gates in mode R; `-legacy` dropped; HDR identity in mode U; environment 0, no local light (decal stage of 38b1).
- M4, N17: Blocked by 01, 04, 36, 37, 38b1, 38c (DEC-6 on the attached rig is a gate) with reasons.
- M3, N15: `order`, `attach` (and `no-overflow`, `mask`) kinds from 03.
- M14 / DEC-6 (constant form) gated on the attached and order rigs.
- N2: forced Apple9 compared on guides (0 ULP) and U HDR, verdicts re-evaluated; no native-vs-Apple9 HDR comparison under ReSTIR.
- m5: budget re-measured on the single rig `cost-decals` (37), plus `attached=1`.
- A10: no angle fade; N10: MetalFX temporal on the unlit path only, reported.

## Round 2 changes
- Review round 2 M1 / directive R20: "Decal rows" is present only while an attached row exists AND `decal_rows_resolve` is final
  (inside 38b1's `decalsReady`); no null compute pipeline is bound; readiness acceptance without `--pipeline-sync`.
- Review round 2 m4 / directive R24: the runner keys `cost-decals-budget` / `cost-decals-attached-budget` are removed; the budget uses
  the band tool's rotation with the `/bg=1` A arm.
- Review round 2 m5: the recycled-id tie order is stated as part of the order contract (03 rules it is not a support id; quoted).
- Review round 2 m9: the D2 band and `tools/f16_exact.sh` are run here; `f15_check` / F13-F14 corpus evidence stated as 46 rows 8-9.
- Review round 2 m16: re-estimated at 1.5 agent-days; a possible split proposed to the planner.
- Directive R4 / R6: Blocked by 01a / 01b, and 03 (control kinds, report fields). R19: commands checked against
  `src/core/launch_options.cpp` (`:1360`, `:1371-1372`, `:1391`, `:1408`).

## Round 3 changes
- Review round 3 M1 / directive S2: DEC-8 (attachment slot) and DEC-9 (creation-order independence) are cited verbatim from decision
  12 as this ticket's gates (keys `dec-attach`, `dec-order`; red controls `dec-attach-control`, `dec-order-control`, replacing the
  former acceptance keys `decal-attached-attach-control` / `decal-order-order-control`); the stale "no decision-12 id" text and the
  gate-id proposal are removed.
- Review round 3 M2 / directive S3: DEC-6 on the attached and order rigs runs through the runner key `dec-overflow` (this ticket adds
  the two rigs to its rig list; 38c's backend).
- Review round 3 m8 / directive S13: Blocks = 45, 46 (42 is not blocked by 41; its attached clip case is information).
- Review round 3 m7: `--pass` is 01a's option. Review round 3 m13: the rejection reasons this ticket adds to `decals.rejected_last`
  (dead or recycled attached instance, no slot) are reported to 03 with 36's (36, "Names cited from 03").
- Directive S14: the 1.5-day size is argued in the Status line with the split point 41a / 41b named; the size proposal is removed.
- Checklist re-run: (2) `ecs.cpp:9-14,21`, `ecs.h:279`, `scene_store.h:185`, `transform_math.h:52-58,79-93`,
  `reference_snapshot.cpp:41`, `offline_reference.cpp:251-254`, `engine.cpp:1506,1668,2399-2404` re-verified; (5) DEC-8 / DEC-9 by id
  with their decision-12 controls; (11) commands accepted (`src/core/launch_options.cpp:1360,1371-1372,1391,1408`; R19); (13) Blocked
  by unchanged in ids (01a, 01b, 03, 04, 36, 37, 38b1, 38c).

## Wave 4 notes (planner, 2026-11-24)
- W4-R9: 36 counts an entity without a `TransformComponent` in `rejected` (`DecalRejectReason::NoTransform`); the reason stays
  for attached decals too (no local matrix to invert). 03's `decals.rejected_last` row lists it.
