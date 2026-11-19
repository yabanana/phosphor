# 11: Back-to-front instance ordering of transparent candidates (TIMEBOXED: 1 day, owner item K4)
Roadmap: F16.1   Blocked by: 08 — the transparent list and its kernels; 10 — OIT-5 is evaluated on the overflow rigs with the mark and counter; 03 — `--debug-transparency-corrupt unsorted` and `transparency.unsorted_frames_total`; 02 — `MESHLET_CULL_TRANSPARENT_UNSORTED`, `GPUTransparentCounters::unsortedRegions`; 04 — rigs and runner; 01 — lock and base references   Blocks: 33a (particles follow the blended surfaces in the pass), 45
Status: ready (round 1 corrected) — nothing written yet. **Timeboxed to one agent-day**; fallback fixed in advance (below).

Objective: the single transparent candidate list (one region: the spec's one draw stream, directive A2) is written in back-to-front order
of the instances — view depth of the world bounding-sphere centre, farthest first, ties by scene-store slot (decision 02 answer 4) —
computed on the GPU in the "Meshlet candidates" pass and checked bit for bit by a CPU reference in `--debug-meshlets`; the generated
(randomly ordered) `oit-quads` then meets OIT-5, and the corrupt switch `unsorted` fails it.

Where the order is produced (and why on the GPU): world matrices of hierarchy children and of roots with motion exist only on the GPU
("Scene transforms", `src/platform/metal/scene_renderer.cpp:407`; writer finding D-M4), and the instance cull already computes the world
sphere there (`shaders/gpu_scene.metal:86`, `cullWorldSphere`); a CPU sort would be wrong for dynamic instances. The order is produced after
"Scene transforms" and "Instance cull" inside "Meshlet candidates" (`src/platform/metal/mesh_renderer.cpp:441-451`), so the transparent list
written by that pass follows it with no new graph pass. Because the list is one region, the order is back to front across every cull
class (review B1: no class-major order).

Contracts touched:
- `shaders/meshlet.metal` (behind `kTransparency & TRANSPARENCY_BLEND`, i.e. code absent without blended materials):
  - `meshlet_cand_count` / `meshlet_cand_scan` / `meshlet_cand_write` (`:66-209`, extended by 08): one more single channel per slot group
    — visible transparent **slots** — so the write kernel compacts `(key, slot)` pairs into a new buffer `tOrder` (stable by slot) instead
    of writing transparent meshlets directly; the compaction (and the sort below) runs in every frame, overflow frames included — only the
    meshlet scatter is skipped when the gate is set (12 computes the cap admission from this list in overflow frames too). Key: `w = cullWorldSphere(in.modelMatrix, meshes[in.meshIndex].boundingSphere)`
    (`src/renderer/cull_math.h:120`, contraction off), view depth `d = dot(row3(viewProj), (w.xyz, 1))` (`GPUMeshletCullParams::viewProj`,
    `src/renderer/gpu_types.h:700-701`; the clip w of the reverse-Z infinite projection is the view depth), `key = ~orderedBits(d)` (IEEE
    bits mapped to a monotone u32, inverted so that the farthest sorts first).
  - `transparent_order_sort`: ONE threadgroup of 1024 threads, a bitonic sort of `(key, slot)` in threadgroup memory (≤
    `TRANSPARENT_SORT_MAX = 2048` entries = 16 KiB; every loop bounded by log2 2048). Above the limit, or with
    `MESHLET_CULL_TRANSPARENT_UNSORTED` set (ticket 02's flag, raised by `--debug-transparency-corrupt unsorted`), the region keeps slot
    order this frame; above the limit `GPUTransparentCounters::unsortedRegions` is set to 1 (declared fallback per frame, never silent).
  - `transparent_order_prefix`: ONE threadgroup, exclusive prefix of the meshlet counts in sorted order (chunks of 1024, pattern
    `scanTriples`, `:92-123`); writes the transparent range and arguments that 08's scan wrote. When ticket 12 has landed, the same
    kernel carries 12's triangle suffix in submission order (the cap rule of 12 then applies to the sorted order: the farthest instances
    are skipped first).
  - `transparent_order_write`: one thread per `tOrder` entry (grid = transparent-slot capacity, early out beyond the count): writes its
    meshlets at `range.first + prefix`, bounds-checked as `:199`.
  Dispatch → Dispatch barriers between the kernels (`mesh_renderer.cpp:660-665` pattern).
- `src/renderer/meshlet_layout.h`: `MB_T_ORDER = 18`, `MB_T_PREFIX = 19`, `MB_BIND_COUNT` 18 → 20, `TRANSPARENT_SORT_MAX = 2048`;
  `GPUMeshletCullParams` unchanged beyond ticket 02 (`viewProj` already there; the `unsorted` flag is bit 7 of `flags`).
- `src/platform/metal/mesh_renderer.cpp:632-667` `encodeCandidates`: three more dispatches while the transparent list is enabled;
  `FrameSet` gains `tOrder` (slot capacity × 8 B) and `tPrefix` (slot capacity × 4 B), allocated with 08's buffers (O7); `:339`
  sets the `unsorted` flag from `--debug-transparency-corrupt unsorted` (check frames and normal frames alike).
- Report: `transparency.unsorted_frames_total` (ticket 03) = frames whose `unsortedRegions` read back as 1 (via
  `MeshRenderer::transparentCounters`, 08).
- CPU reference: `src/renderer/meshlet_cull_reference.{h,cpp}` `transparentOrderReference(instances, meshes, materials, sceneFlags,
  slotCount, viewProj)` with the same key from `cull_math.h` (the shared header guarantees bit-equal spheres and depths, CLAUDE.md "fp
  contract(off)"); `buildCandidatesReference(splitTransparent = true)` (08) writes the transparent list in that order;
  `src/renderer/meshlet_check.cpp:110-121` already compares the list (08). The scene-store slot is the tie key.
- Pipeline descriptors: the three new compute kernels with `c28:u=1` prewarmed as `loading` at load with 08's (same activation rule, directive
  N20: never a base-kernel frame while an applied blended instance exists; run-time edits wait for them, 22), and the three 08 kernels change source (their `c28` keys stay, the archive entries are
  refreshed: the old entries are removed with `jq`, then re-harvested with `--constant 28 --skip-present`). Expected archive change: +3
  descriptors.
- Consumers: 09b draws the list unchanged (order only); 13b's indexed path keeps ICB order (declared: overflow frames are not sorted, support
  id `indexed_overflow_frames_not_sorted_back_to_front`, ticket 03); 33a appends particles after the blended surfaces.

F16 path matrix:
- meshlet: gates below. indexed overflow: N/A — the ICB order (bucket, slot) is kept in overflow frames (declared; 13b states it).
- forced Apple9: `oit-quads` with `--force-family apple9 --pipeline-sync`: same list (self-check) and same capture as native (unlit rig,
  no preset-dependent pass: directive N2).
- `--rt on/off`: N/A (order does not depend on RT). reconstruction (native, MetalFX temporal; MetalFX denoised excluded by owner B3),
  fog/atmosphere/clouds: N/A (list order only).
- mirrored instances: doctest — a mirrored instance (negative determinant) has the same sphere centre and key as its twin; with one region
  a mirrored, a double-sided and a single-sided instance interleave by depth (review B1).
- runtime activation: N/A (22; the kernels follow 08's prewarm rule and N20's edit deferral). partial render: 12's fixture is ordered by this sort (burst
  between the planes by depth).
- async-compute and graph-transients: `oit-quads` capture identical with each flag; split encoding N/A.
- scenes without the feature: base kernels (no constant), descriptors byte-identical, 0 px.

Fixtures (ticket 04, frozen): `oit-quads` (generated order: creation order uncorrelated with depth, distances `3.0 + 0.05·π(q)`),
`oit-quads/order=sorted`, `oit-quads/order=front`, `oit-planes-4` under the 7 `--debug-oit-order` values; 1280×720, 8 frames, frame 7,
seed 1, `--pipeline-sync`, no lighting flag. Added by this ticket to the bench: `oit-quads/n=N` (N ≤ 4096 quads from the same generator,
8 px squares on a 16-px lattice) for the sort limit and cost: N = 2048 (sorted) and N = 3000 (above the limit: `unsorted_frames_total`
grows by one per frame).

Reference: the CPU order reference (portable, doctest) and ticket 05's image reference; deterministic.

Gates (decision 12, frozen 2026-11-18; copied verbatim):
- [ ] OIT-5 overflow error — `e` over overflow pixels, coherent submission (sorted): p99 <= 0.5 % (a sorted stream is exact with one row);
      measured here on the **generated** `oit-quads` (the engine now sorts it) — control: unsorted submission of the same fixture
      reported next to it, now produced by the engine with `--debug-transparency-corrupt unsorted` (review M4: before this switch existed
      the control and the gated capture would be the same image); expected far above the bound (F16-S2: random order 0.28 max error,
      28 953 of 262 144 pixels above 0.05). Decision 12 declares this control "reported, not gated"; the runner still requires it to
      exceed the bound, so a control that does not exceed redesigns the fixture.
Ticket acceptance:
- [ ] `oit-quads` (generated) capture == `oit-quads/order=sorted` capture, 0 ULP, and == `oit-quads/order=front` capture, 0 ULP (all three
      submit the same back-to-front sequence).
- [ ] `--debug-meshlets 1` exit 0 on `oit-quads`, `oit-quads/n=2048`, `oit-planes-4` — negative control: the reference with ties broken by
      descending slot must mismatch on `oit-planes-4` (equal keys).
- [ ] `oit-quads/n=3000`: `unsorted_frames_total` equals the frame count and the self-check compares against slot order for those frames.
- [ ] OIT-2 still varies the submission: the 7 transparent lists of `oit-planes-4` differ (self-check dump) — the planes' keys are
      bit-equal (centre exactly C, ticket 04) and `--debug-oit-order` sets the slot order that breaks the ties.
- [ ] OIT-1…4 unchanged (0 ULP on every rig whose order did not change).

Feasibility: the key uses the cull sphere of `shaders/gpu_scene.metal:86`, already bit-shared with the CPU; a bitonic sort of ≤ 2048 pairs
in one threadgroup is ~66 compare-exchange steps; S2 measured sorted submission at 0.004–0.006 max error vs 0.28 unsorted, so OIT-5 on the
sorted stream is the case ticket 10 already passes on `/order=sorted`.
Identity: scenes without blended materials: 0 px, descriptors byte-identical, D2 band. In-feature: 0 ULP between the three `oit-quads`
orders (same sequence).
Determinism: bit-reproducible: unique `(key, slot)` pairs make the unstable bitonic sort deterministic; keys from a contraction-off header.
Cost: estimate < 0.02 ms for 64 instances and < 0.05 ms for 2048 (measured on `oit-quads` and `/n=2048`, GPU timing of "Meshlet
candidates" with and without blended materials); + 12 B per slot of capacity per frame slot. D2 band: Sponza runs the base kernels (no
blended material); run once with `tools/f16_band.py` defaults (5-replica paired rotation, median of the per-replica GPU p95 deltas <= 0.10
ms, absolute <= 16.67 ms, quiet gate) because the base kernels' source text changed.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I tools/f16_check.py
--run --expect green --only oit-quads --only oit-quads/order=sorted --only oit-quads/order=front --only oit-planes-4@orders --out
build/f16-check/t11 --extra=--debug-meshlets --extra=1` (≈2 min GPU, lock and `--pipeline-sync` by the runner); `/n=2048` and `/n=3000`
(≈30 s); the control capture with `--extra=--debug-transparency-corrupt --extra=unsorted` (≈10 s); `--family apple9` rerun; harvest +
targeted archive update, `archive_check`, `hitch_check` via `python3 tools/gpu_lock.py` (≈10 min); `visual_check` ×4 (plain and `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min); D2 band
(≈25 min, quiet, AC). Battery: `tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.
Timebox and fallback: **one day** (owner K4). Fallback if the sorted list is not green within the day: slot order (08 unchanged) with the
larger declared overflow error — the support id `beyond_4_farthest_rows_merged_weakly_order_dependent_counted` stays, the unsorted error
of `oit-quads` (p99, max) is measured and published; OIT-5 stays gated on `/order=sorted` only; decision 02 answer 4 is reported to the
owner as not implemented. No threshold changes.
Out of this ticket: particle depth ordering (32); the order of indexed-overflow frames (13b, declared); the triangle cap (12).

## Findings recorded while writing

1. Overflow frames (indexed, ticket 13b) are submitted in ICB order (bucket, slot), so an overflow frame's beyond-K error is the unsorted
   one; the support table says so (ticket 03).

## Round 1 changes

- OIT lane: B1 / A2 (one sorted region across classes; the class-major finding is resolved by the single stream), M4 / M7 (`unsorted`
  control owned by 03, implemented through `MESHLET_CULL_TRANSPARENT_UNSORTED`), m11 (OIT-2 ties broken by the slot order that
  `--debug-oit-order` sets), report field `unsorted_frames_total` (03), the 4 M cap of 12 carried by the sorted prefix (A3), B3 / A1
  (band text).
- Dependencies (N17): blocked by 01, 02, 03, 04, 08, 10.
