# 11: Back-to-front instance ordering of transparent candidates (TIMEBOXED: 1 day, owner item K4)
Roadmap: F16.1   Blocked by: 08 — the transparent list and its kernels; 10 — OIT-5 is evaluated on the overflow rigs with the mark and counter   Blocks: 33 (particles follow the blended surfaces in the pass), 45
Status: ready after 10. **Timeboxed to one agent-day**; fallback fixed in advance (below).

Objective: the transparent candidate list is written in back-to-front order of the instances — view depth of the world bounding-sphere
centre, farthest first, ties by scene-store slot (decision 02 answer 4) — inside each cull-class range, computed on the GPU in the
"Meshlet candidates" pass and checked bit for bit by a CPU reference in `--debug-meshlets`; the generated (randomly ordered) `oit-quads`
then meets OIT-5 like its sorted twin.

Where the order is produced (and why on the GPU): world matrices of hierarchy children and of roots with motion exist only on the GPU
("Scene transforms", `src/platform/metal/scene_renderer.cpp:407`; writer finding D-M4), and the instance cull already computes the world
sphere there (`shaders/gpu_scene.metal:86`, `cullWorldSphere`); a CPU sort would be wrong for dynamic instances. The order is produced
after "Scene transforms" and "Instance cull" inside "Meshlet candidates" (`src/platform/metal/mesh_renderer.cpp:441-449`), so the
transparent list written by that pass follows it with no new graph pass.

Contracts touched:
- `shaders/meshlet.metal` (behind `kTransparency & TRANSPARENCY_BLEND`, i.e. code absent without blended materials):
  - `meshlet_cand_count` / `meshlet_cand_scan` / `meshlet_cand_write` (`:66-209`, extended by 08): three more channels per slot group —
    blended visible **slots** per class — so the write kernel compacts `(key, slot)` pairs into class regions of a new buffer `tOrder`
    (stable by slot) instead of writing transparent meshlets directly. Key: `w = cullWorldSphere(in.modelMatrix,
    meshes[in.meshIndex].boundingSphere)` (`src/renderer/cull_math.h:120`, contraction off), view depth `d = dot(row3(viewProj), (w.xyz, 1))`
    (`GPUMeshletCullParams::viewProj`, `src/renderer/gpu_types.h:700-701`; clip w of the reverse-Z infinite projection = view depth),
    `key = ~orderedBits(d)` (IEEE bits mapped to a monotone u32, inverted so that the farthest sorts first).
  - `transparent_order_sort`: ONE threadgroup of 1024 threads, per class region a bitonic sort of `(key, slot)` in threadgroup memory
    (≤ `TRANSPARENT_SORT_MAX = 2048` entries = 16 KiB; every loop bounded by log2 2048); a region above the limit keeps slot order this
    frame and increments a counter word (declared fallback per frame, never silent).
  - `transparent_order_prefix`: ONE threadgroup, exclusive prefix of the meshlet counts in sorted order per region (chunks of 1024,
    pattern `scanTriples`, `:92-123`); writes the transparent ranges and arguments that 08's scan wrote.
  - `transparent_order_write`: one thread per `tOrder` entry (grid = blended-slot capacity, early out beyond the count): writes its
    meshlets at `range.first + prefix`, bounds-checked as `:199`.
  Dispatch → Dispatch barriers between the kernels (`mesh_renderer.cpp:660-665` pattern).
- `src/renderer/meshlet_layout.h`: `MB_T_ORDER = 18`, `MB_T_PREFIX = 19`, `TRANSPARENT_SORT_MAX = 2048`, counter word
  `TRANSPARENT_COUNTER_UNSORTED`; `GPUMeshletCullParams` unchanged (272 B; `viewProj` already there).
- `src/platform/metal/mesh_renderer.cpp:632-667` `encodeCandidates`: three more dispatches while the transparent list is enabled;
  `FrameSet` gains `tOrder` (slot capacity × 8 B) and `tPrefix` (slot capacity × 4 B), allocated with 08's buffers (O7).
- CPU reference: `src/renderer/meshlet_cull_reference.{h,cpp}` `transparentOrderReference(instances, meshes, materials, sceneFlags,
  slotCount, viewProj)` with the same key from `cull_math.h` (the shared header guarantees bit-equal spheres and depths, CLAUDE.md
  "fp contract(off)"); `buildCandidatesReference(splitBlend = true)` (08) writes the transparent list in that order;
  `src/renderer/meshlet_check.cpp:110-121` already compares the list (08). The scene-store slot is the tie key.
- Pipeline descriptors: three new compute kernels with `c28:u=1`, and the three 08 kernels change source (their `c28` keys stay, the
  archive entries are refreshed by the targeted update: `--constant 28 --skip-present` keeps only new state, so the three changed ones
  are re-harvested after removing their old entries with `jq`). Expected archive change: +3 descriptors.
- Consumers: 09b draws the list unchanged (order only); 13's indexed path keeps ICB order (declared: overflow frames are not sorted);
  33 appends particles after the blended surfaces.

F16 path matrix:
- meshlet: gates below. indexed overflow: N/A — the ICB order (bucket, slot) is kept in overflow frames (declared in the support table
  entry `alphaBlend`; ticket 13 states it).
- forced Apple9: `oit-quads` with `--force-family apple9 --pipeline-sync`: same list (self-check) and same capture as on Apple10.
- `--rt on/off`: N/A (order does not depend on RT). reconstruction, fog/atmosphere/clouds: N/A (list order only).
- mirrored instances: doctest — a mirrored instance (negative determinant) has the same sphere centre and key as its twin.
- runtime activation: N/A (22). partial render: 12's fixture is designed for this order (burst between the planes by depth).
- async-compute and graph-transients: `oit-quads` capture identical with each flag.
- scenes without the feature: base kernels (no constant), descriptors byte-identical, 0 px.

Fixtures (ticket 04, frozen): `oit-quads` (generated order: creation order uncorrelated with depth, distances `3.0 + 0.05·π(q)`),
`oit-quads/order=sorted`, `oit-quads/order=front`, `oit-planes-4/order=0…6`; 1280×720, 8 frames, frame 7, seed 1, `--pipeline-sync`.
Added by this ticket to the bench: `oit-quads/n=N` (N ≤ 4096 quads from the same generator, 8 px squares on a 16-px lattice) for the
sort limit and cost: N = 2048 (sorted) and N = 3000 (above the limit: one frame-counter increment per frame).

Reference: the CPU order reference (portable, doctest) and ticket 05's image reference; deterministic.

Gates (decision 12, frozen 2026-11-18; copied verbatim):
- [ ] OIT-5 overflow error — `e` over overflow pixels, coherent submission (sorted): p99 <= 0.5 % (a sorted stream is exact with one
      row); measured here on the **generated** `oit-quads` (the engine now sorts it) — negative control: the same capture with the sort
      disabled (`--debug-transparency-corrupt unsorted`, Proposed additions) must exceed the bound (F16-S2: random order 0.28 max error,
      28 953 of 262 144 pixels above 0.05).
Ticket acceptance:
- [ ] `oit-quads` (generated) capture == `oit-quads/order=sorted` capture, 0 ULP, and == `oit-quads/order=front` capture, 0 ULP (all
      three submit the same back-to-front sequence).
- [ ] `--debug-meshlets 1` exit 0 on `oit-quads`, `oit-quads/n=2048`, `oit-planes-4` — negative control: the reference with ties broken
      by descending slot must mismatch on `oit-planes-4` (equal keys).
- [ ] `oit-quads/n=3000`: the unsorted counter is 1 per frame and the self-check compares against slot order for that frame.
- [ ] OIT-2 still varies the submission: the 7 `oit-planes-4/order=K` transparent lists differ (self-check dump); if the planes' keys are
      not bit-equal (sphere centres from different meshes), OIT-2 needs `--debug-oit-order` (Proposed additions).
- [ ] OIT-1…4 unchanged (0 ULP on every rig whose order did not change).

Feasibility: the key uses the cull sphere of `shaders/gpu_scene.metal:86`, already bit-shared with the CPU; a bitonic sort of ≤ 2048
pairs in one threadgroup is ~66 compare-exchange steps; S2 measured sorted submission at 0.004–0.006 max error vs 0.28 unsorted, so
OIT-5 on the sorted stream is the case ticket 10 already passes on `/order=sorted`.
Identity: scenes without blended materials: 0 px, descriptors byte-identical, D2 band. In-feature: 0 ULP between the three `oit-quads`
orders (same sequence).
Determinism: bit-reproducible: unique `(key, slot)` pairs make the unstable bitonic sort deterministic; keys from a contraction-off header.
Cost: estimate < 0.02 ms for 64 instances and < 0.05 ms for 2048 (measured on `oit-quads` and `/n=2048`, GPU timing of "Meshlet
candidates" with and without blended materials); + 12 B per slot of capacity per frame slot. D2 band: not required — Sponza runs the base
kernels (no blended material), `PIPELINES` counts equal the base; run once anyway if the base kernels' text changed.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I
tools/f16_check.py --run --expect green --only oit-quads --only oit-quads/order=sorted --only oit-quads/order=front --only
oit-planes-4@orders --out build/f16-check/t11 --extra=--debug-meshlets --extra=1` (≈2 min GPU, lock and `--pipeline-sync` by the
runner); `/n=2048` and `/n=3000` (≈30 s); control run with the corrupt switch (≈10 s); `--family apple9` rerun; harvest + targeted
archive update, `archive_check`, `hitch_check` via `python3 tools/gpu_lock.py` (≈10 min); `visual_check` ×3 (≈9 min).
Timebox and fallback: **one day** (owner K4). Fallback if the sorted list is not green within the day: slot order (08 unchanged) with
the larger declared overflow error — the support-table entry keeps `beyond_4_farthest_rows_merged_weakly_order_dependent_counted` and
gains the unsorted error of `oit-quads` (p99, max) measured and published; OIT-5 stays gated on `/order=sorted` only; decision 02
answer 4 is reported to the owner as not implemented. No threshold changes.
Out of this ticket: particle depth ordering (32); the order of indexed-overflow frames (13, declared); cross-class order (19 / finding).

## Findings recorded while writing

1. **Major — the order is class-major** (also 08 finding 2, ticket 19 F10): three per-class draws mean "back to front by instance"
   holds only inside a cull class. Decision 02's promise needs either one draw with per-primitive facing culling in the mesh stage or
   the declared restriction.
2. Minor — OIT-2's 7 orders vary the submission only through equal sort keys (ticket 04 finding 1); this depends on the rig's planes
   having bit-equal sphere centres.
3. Minor — overflow frames (indexed, ticket 13) are submitted in ICB order (bucket, slot), so an overflow frame's beyond-K error is the
   unsorted one; the support table must say so.

## Proposed additions (for the planner)

- `--debug-transparency-corrupt unsorted` (ticket 03's value list): the negative control of the ordering; without it the K4 decision
  has no discriminating evidence.
- `transparency.unsorted_frames_total` in report schema 13 (frames whose class region exceeded `TRANSPARENT_SORT_MAX`).
- `--debug-oit-order forward|reversed|shuffle:N` (already proposed by ticket 04) if finding 2 holds.
