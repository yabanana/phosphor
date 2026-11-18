# 41: Decals attached to instances and overlap order
Roadmap: F16.4   Blocked by: 38b — hook and rigs; 37 — the pass that gains the row-resolve step; 38c — only for the indexed-overflow
column   Blocks: 45, 46
Status: ready once 38b lands — "follows its transform" needs a GPU step that the spec does not list (finding F7)

Objective: a decal with `attachedTo` follows the CURRENT transform of that instance, including transforms that exist only on the GPU,
and modifies only pixels of that instance; overlapping decals apply in (sort order, entity id) order whatever the creation order.
Verified with DEC-2's metric on a moving receiver and with order-permutation captures.

## Contracts touched
- `src/scene/components.h`: `DecalComponent::attachedTo` (36) becomes live: the decal's `TransformComponent` is then LOCAL to the
  attached instance (the convention of `HierarchyComponent`, `:24-30`).
- `src/renderer/decal_scene.cpp` (36): an attached decal gets `flags |= DECAL_FLAG_ATTACHED`, `instanceSlot =
  store.slotOf(attachedTo)` (`src/renderer/scene_store.h:185`; `~0u` -> the decal is counted in `rejected`, never uploaded), and
  `worldToDecal` = the inverse of its LOCAL matrix (instance space -> decal space). Stale slots cannot occur: the slot is read from
  the same frame's store and the layout has no generation word (02).
- Why the CPU cannot finish the row: the world matrix of a hierarchy child or of a `MotionComponent` root is computed on the GPU by
  "Scene transforms" (`components.h:24-43`; pass at `src/platform/metal/scene_renderer.cpp:407`); `GPUInstance::modelMatrix` in the
  instance buffer is the only current value.
- `shaders/decals.metal` (37): new first dispatch `decal_rows_resolve` (<= `DECAL_MAX` threads) in the "Decal tile mask" pass: for an
  attached row, `worldToDecal = localRows x inverseAffine(instances[instanceSlot].modelMatrix)` (`decalInverseAffine` in
  `decal_math.h`, contraction off; a singular or invalid instance (`INSTANCE_FLAG_VALID` clear) clears the row's channel bits and
  adds to a counter); free rows are copied. Output: "Decal rows (resolved)", a device buffer of 64 x 128 B per frame slot. The
  rectangle and mask dispatches then read the resolved rows. Three dispatches chained by Dispatch -> Dispatch encoder barriers.
- `src/platform/metal/decal_passes.cpp`: the frame block's row address points at the resolved buffer; the pass reads
  `scene_.dataRef()` (instances) at `StageDispatch`, which orders it after "Scene transforms" (already declared after the scene
  passes, 37) and writes the resolved rows (`ImportPerFrame`).
- Consumers of the resolved rows: the hook at every site (no shader change: same address field). Graph: "Material resolve",
  "Pre-resolve material lighting guides" (`StageDispatch`), "Visibility overflow fallback", "Indexed overflow material receivers"
  (`StageFragment`) declare a read of the resolved rows next to the masks (38b, 38c).
- `shaders/decal_apply.h`: `if ((row.flags & DECAL_FLAG_ATTACHED) != 0u && row.instanceSlot != in.decalSlot) continue;` — the slot
  is `candidate.slot` in the resolve and guides kernels (`shaders/visibility_resolve.metal:126-127`, `:456-457`) and the flat
  `instanceSlot` interpolant in the overflow fragments (`shaders/forward_surface.inc:16`, `:53`) (set by 38b / 38c).
- Order: the table order of 36 = ascending (sortOrder, entity id); the hook iterates ascending bits, so a higher sort order is applied
  later, i.e. on top; ties by entity id (deterministic within a run; entity ids are recycled: declared).
- Structs: `GPUDecal` unchanged (02: `DECAL_FLAG_ATTACHED = 256`, `instanceSlot` at 124). Function constants: none new.
  Pipeline descriptors: +1 compute (`decal_rows_resolve`), targeted archive update by function name as in 37. Graph key: unchanged
  (the pass exists whenever decals do).
- Negative-control switches: `--debug-decals-corrupt order` (table left in creation order), `attach` (slot test skipped).
- Self-check: `--debug-decals N` (37) also reads back the resolved rows and compares them with the CPU twin of the instance
  transform (`renderer/transform_math.h`, the F5 reference) within 1e-5 relative.

## F16 path matrix
- meshlet: all items. indexed overflow: `tools/f16_decal_overflow_check.sh` on `decal-attached` and `decal-order`: DEC-6's metric.
- forced Apple9: `decal-attached` with `--force-family apple9`: same verdict, `fallbackDraws == 0`.
- `--rt on/off`: guide-level gates with `--rt off`; `decal-attached` with `--rt on --lighting restir`: `guide-albedo` 0 ULP against
  the `--rt off` run at the same frame.
- reconstruction: native. MetalFX temporal / history: an attached decal moves with its receiver, so motion vectors describe it; the
  clip evidence belongs to 42 (case `attached`). MetalFX denoised: N/A (same guides).
- fog / atmosphere / clouds: N/A — guides only.
- mirrored instances: `decal-attached-mirrored`: the receiver instance has scale (-1, 1, 1): DEC-2's metric with the same reference.
- runtime activation: an attached decal whose instance is destroyed at frame 60 (`decal-attached-orphan`): from frame 60 the decal
  is absent everywhere (`decals.rejected_last` + 1), no stale slot is decorated (guide capture of frame 61 equals `-away`).
- partial render: N/A — compute only.
- async-compute and graph-transients: `decal-attached` with each flag and `--debug-decals 1`: self-checks green.
- scenes without the feature: unchanged (0 px).

## Fixture (stage, camera, lights of 38b; 1280x720, 128 frames, capture of frame 127, seed 1, legacy lighting, `--pipeline-sync`)
- `decal-attached`: a panel (quad 1.5 x 1.5 m, 8 x 8 quads, stage grey) as a `MotionComponent` root: centre (0, 1.0, 0), radius 0.8,
  phase 0, height 0, speed class 1, base rotation R_x(-60 deg); one decal attached to it, local centre (0, 0, 0), local size (0.8,
  0.8, 0.4), identity local rotation, colour (0.1, 0.8, 0.2), colour channel, opacity 1. The box's depth (0.4) reaches below the
  panel; at frame 127 the panel passes 0.15 m above the floor patch under it, so the box contains floor pixels: they must stay grey.
  Variants: `-hier` (the panel is a hierarchy child of a rotating parent instead), `-mirrored`, `-orphan`, `-away`.
- `decal-order`: floor; decal A centre (-0.2, 0, 0.4), size (1.2, 1.2, 0.6), R_x(-90 deg), colour (0.9, 0.1, 0.1), sort 0; decal B
  centre (0.3, 0, 0.6), same size and rotation, colour (0.1, 0.1, 0.9), sort 1; decal C centre (0.0, 0, 0.9), colour (0.1, 0.9, 0.1),
  sort 1, opacity 0.5 (tie with B, resolved by entity id). Variants: `-o0`..`-o6` = seven creation orders (forward, reversed, five
  shuffles, seeds 1..5); `-swapped` (sort orders of A and B exchanged). 3 decals.

## Reference
`tools/f16_reference.py decal` (38b) extended with attachment (the instance matrix at the captured frame) and order. The instance
matrix comes from the engine's exported snapshot if it carries GPU-evaluated matrices (to be confirmed at the start of the ticket),
otherwise from the Python twin of `transform_math.h` evaluated at the frame time of the report; the panel and floor are analytic
planes. No noise. Independent validation: the panel's silhouette in the reference against the engine's `shadow-position` capture
(the reference's instance matrix is right when the planes coincide: max distance <= 1e-4 m on panel pixels).

## Gates (frozen before measurement; ids from decisions/12)
No decision-12 gate names attachment or order (proposed addition). The existing gates are applied to the new rigs, unchanged:
- [ ] DEC-2 footprint | analytic projection of the box on planes, constant decal | albedo guide inside the footprint minus a
      1-pixel band | max abs <= 2^-10 — on `decal-attached`, `-hier`, `-mirrored`, `decal-order`; negative control: box scaled by
      1.05 in the reference (must exceed).
- [ ] DEC-3 outside | capture without the decal | pixels outside the footprint plus a 1-pixel band | 0 ULP — on `decal-attached`:
      the floor pixels inside the box belong to another slot and count as "outside"; negative control for this use:
      `--debug-decals-corrupt attach` (slot test skipped): those floor pixels must differ.
Ticket acceptance:
- [ ] Order independence of creation: `guide-albedo` of `decal-order-o0`..`-o6` 0 ULP between any two — negative control:
      `--debug-decals-corrupt order` on `-o1` (reversed): must differ from `-o0`.
- [ ] `-swapped`: in A∩B the albedo is A's colour (and B's in the unswapped rig); in B∩C: `B x 0.5 + C x 0.5` when C has the higher
      entity id (reference decides from the report's entity ids).
- [ ] `--debug-decals 1`: resolved rows match the CPU twin on `decal-attached` and `-hier` every frame.
- [ ] `-orphan`: frame 61 guide captures 0 ULP against `-away`.
- [ ] API + shader validation clean; `GPU allocations` 0 in measured frames; "Decal tile mask" still within "tile mask <= 0.05 ms"
      on `decal-cost-64` (three dispatches).

## Feasibility
DEC-2 on the attached rig: the engine inverts a float32 instance matrix on the GPU and the reference uses double precision; the
resulting box boundary moves by about 1e-6 m, inside the 1-pixel band (5 mm at this distance); inside the footprint the albedo is
the constant colour, exact. The slot test is an integer compare. Order: one table, one iteration order; creation order cannot
reach the GPU.

## Identity
0 ULP between creation orders; 0 ULP outside footprints; the declared DEC-2 bound inside. Module: fast (featureless rigs).

## Determinism
Bit-reproducible with the fixed timestep (the motion angle is a function of the frame time); entity-id ties are deterministic for a
given creation script and are declared content-order dependent.

## Cost
Estimate: +64 affine inverses per frame (< 5 us of GPU time) and one more dispatch in the mask pass; 8 KiB per frame slot. Budget
(decision 13): "tile mask <= 0.05 ms; <= 1 MiB" re-measured. D2 band: N/A (pass absent on Sponza). Struct growth: none.

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync`)
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
ctest --test-dir build/release -R "decal" --output-on-failure
$F16 --run --expect green --only decal-attached --only decal-attached-hier --only decal-attached-mirrored --only decal-attached-orphan   # ~4 min
$F16 --run --expect green --only decal-order --only decal-order-swapped       # 9 captures, ~3 min
$F16 --run --expect red   --only decal-attached-noslot --only decal-order-unsorted                    # controls: must FAIL
python3 tools/gpu_lock.py zsh tools/f16_decal_overflow_check.sh build/release/phosphor build/f16-decal-overflow/attached decal-attached
$F16 --run --expect green --only decal-cost-64-mask      # quiet machine
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
```

## Timebox and fallback
One day. Fallback if the GPU row resolve cannot be finished in the timebox: attachment is limited to instances whose world matrix
the CPU owns (roots without `MotionComponent`), the others are counted in `rejected`, and the support table declares it — an owner
item (F3 of the batch says dynamic objects are in).

## Effect on existing checks
Scenes without decals: unchanged. Scenes with free decals only (38b-40 rigs): the resolved rows are copies, so every earlier decal
gate must give the same numbers (re-run DEC-1/2/3). `visual_check`, the F13/F14 corpus, `f15_check`: 0 px.

## Out of this ticket
Decals that follow skinned or deformed geometry (no such geometry in the engine). Which 64 decals survive when the scene has more
(36 keeps the smallest keys: open question). Temporal behaviour of attached decals: 42.

## Proposed additions (for the planner)
- Gate ids for attachment (footprint on a moving instance, slot restriction) and for overlap order, with their controls.
- The spec's pass table must list the row-resolve step and the instance read of "Decal tile mask" (`spec.md:363`).
