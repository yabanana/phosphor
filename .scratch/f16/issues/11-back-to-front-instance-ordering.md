# 11: Back-to-front instance ordering of transparent candidates (TIMEBOXED: 1 day, owner item K4)
Roadmap: F16.1   Blocked by: 08 — the transparent list and its kernels; 09b — the pass that draws the list (OIT-5 is an image gate); 05 — the reference whose overflow mask (`count.npy` > K) is OIT-5's ROI; 02 — `MB_T_ORDER`, `MB_T_PREFIX`, `TRANSPARENT_SORT_MAX`, `MESHLET_CULL_TRANSPARENT_UNSORTED`, `GPUTransparentCounters::unsortedRegions`, the `MB_GROUP_SUMS` layout; 03 — `--debug-transparency-corrupt unsorted` and `transparency.unsorted_frames_total`; 04 — rigs and runner; 01a — lock, band tool; 01b — base references   Blocks: 12, 19, 43, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: 7a165041, 11b c0fc8c9c; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): OIT-5 on the generated `oit-quads`: met on the meshlet path (18.1, control `oit-quads@unsorted` fails) and NOT met on the indexed overflow path (18.2, unsorted by declaration, the ICB order is kept, ticket 13b); 18.11.d2-d7, 18.11b.c1-c6 and 22.11.e1 / e2 PASS; PARTIAL: OIT-5 `oit-quads` unmet on the indexed overflow path (declared). Planning status before writing: ready (round 3 corrected) — nothing written yet. **Timeboxed to one agent-day**; fallback fixed in advance (below).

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
    — visible transparent **slots**, channel `[4g, 5g)` of ticket 02's `MB_GROUP_SUMS` layout (OIT review m5: `groupSums` grows by
    `groups × 4 B` more, `mesh_renderer.cpp:264`) — so the write kernel compacts `(key, slot)` pairs into the buffer `tOrder` (stable by slot) instead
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
- Slots and constants (frozen by ticket 02 in `src/renderer/meshlet_layout.h:87-102`, directive R1; bound here): `MB_T_ORDER` (18),
  `MB_T_PREFIX` (19), `TRANSPARENT_SORT_MAX` (2048); the candidate tables already have `MB_T_BIND_COUNT` slots (08).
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
- Pipeline descriptors: the three new compute kernels with `c28:u=1` prewarmed as `loading` at load with 08's (same activation rule,
  directives R7 / R20: they join `MeshRenderer::transparentKernelsReady()`, so 06's BLEND gate opens only when they are final and no
  frame binds them non-final), and the three 08 kernels change source (their `c28` keys stay, the archive entries are
  refreshed: the old entries are removed with `jq`, then re-harvested with `--constant 28 --skip-present`). Expected archive change: +3
  descriptors.
- Consumers: 09b draws the list unchanged (order only); 13b's indexed path keeps ICB order (declared: overflow frames are not sorted, support
  id `indexed_overflow_frames_not_sorted_back_to_front`, ticket 03 — superseded by the closure fix 9cc079cd (overflow frames drawn in sorted order)); 33a appends particles after the blended surfaces.

F16 path matrix:
- meshlet: gates below. indexed overflow: N/A — the ICB order (bucket, slot) is kept in overflow frames (declared; 13b states it). — superseded by the closure fix 9cc079cd (overflow frames drawn in sorted order)
- forced Apple9: `oit-quads` with `--force-family apple9 --pipeline-sync`: same list (self-check) and same capture as native (unlit rig,
  no preset-dependent pass: directive N2).
- `--rt on/off`: N/A (order does not depend on RT). reconstruction (native, MetalFX temporal; MetalFX denoised excluded by owner B3),
  fog/atmosphere/clouds: N/A (list order only).
- mirrored instances: doctest — a mirrored instance (negative determinant) has the same sphere centre and key as its twin; with one region
  a mirrored, a double-sided and a single-sided instance interleave by depth (review B1).
- runtime activation: N/A (22; the kernels follow 08's prewarm rule and join `transparentKernelsReady()`, which 22 reads before opening
  06's BLEND gate, R7). partial render: 12's fixture is ordered by this sort (burst between the planes by depth).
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
      exceed the bound, so a control that does not exceed redesigns the fixture. — open at the final battery (attempt 6): OIT-5 `oit-quads` unmet on the indexed overflow path (18.2: p99 0.0766 against 0.5 %, unsorted by declaration, ticket 13b); met on the meshlet path (18.1: p99 0.00079, control `oit-quads@unsorted` p99 0.0766 fails the gate)
Ticket acceptance:
- [x] `oit-quads` (generated) capture == `oit-quads/order=sorted` capture, 0 ULP, and == `oit-quads/order=front` capture, 0 ULP (all three
      submit the same back-to-front sequence).
- [x] `--debug-meshlets 1` exit 0 on `oit-quads`, `oit-quads/n=2048`, `oit-planes-4` — negative control: the reference with ties broken by
      descending slot must mismatch on `oit-planes-4` (equal keys).
- [x] `oit-quads/n=3000`: `unsorted_frames_total` equals the frame count and the self-check compares against slot order for those frames.
- [ ] OIT-2 still varies the submission: the 7 transparent lists of `oit-planes-4` differ (self-check dump) — the planes' keys are
      bit-equal (centre exactly C, ticket 04) and `--debug-oit-order` sets the slot order that breaks the ties. — open at the final battery (attempt 6): no battery step dumps the seven transparent lists of `oit-planes-4` (self-check dump); the OIT-2 key shows the orders reach the image (six orders 0 ULP, `differing_in_band` 1 / 1 / 1 / 0 / 1 / 0 px)
- [ ] OIT-1…4 unchanged (0 ULP on every rig whose order did not change). — open at the final battery (attempt 6): '0 ULP on every rig whose order did not change' not measured literally: OIT-1 12 / 12, OIT-2 2 / 2, OIT-3 4 / 4, OIT-4 6 / 6 met on the final binary; no step compares with the pre-11 captures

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
Timebox and fallback: **one day** (owner K4). Before the fallback is taken, an OIT-5 failure on the generated order whose self-check list
is correct (sorted) is tested against 13b's mesh-vs-indexed pair (OIT review M6, directive R9): a failure there is mesh-shader primitive
order, whose fixed fallback is the indexed path every frame (09b / 13b), not this ticket's fallback and not A5. Fallback if the sorted
list itself is not green within the day: slot order (08 unchanged) with the larger declared overflow error — the support id
`beyond_4_farthest_rows_merged_weakly_order_dependent_counted` stays, the unsorted error of `oit-quads` (p99, max) is measured and
published; OIT-5 stays gated on `/order=sorted` only (10); decision 02 answer 4 is reported to the owner as not implemented; ticket 12
then adds `transparent_order_prefix` and `transparent_order_write` without the sort (12's timebox). No threshold changes.
Out of this ticket: particle depth ordering (32); the order of indexed-overflow frames (13b, declared); the triangle cap (12); the
overflow mark and counter (10: not needed here, OIT-5's ROI is the reference's mask).

## Findings recorded while writing

1. Overflow frames (indexed, ticket 13b) are submitted in ICB order (bucket, slot), so an overflow frame's beyond-K error is the unsorted
   one; the support table says so (ticket 03).

## Round 1 changes

- OIT lane: B1 / A2 (one sorted region across classes; the class-major finding is resolved by the single stream), M4 / M7 (`unsorted`
  control owned by 03, implemented through `MESHLET_CULL_TRANSPARENT_UNSORTED`), m11 (OIT-2 ties broken by the slot order that
  `--debug-oit-order` sets), report field `unsorted_frames_total` (03), the 4 M cap of 12 carried by the sorted prefix (A3), B3 / A1
  (band text).
- Dependencies (N17): blocked by 01, 02, 03, 04, 08, 10.

## Round 2 changes

- Directive R5 / OIT review m3: 11 ← 10 removed (OIT-5's ROI is the reference's `count.npy`, not the engine mark); 11 ← 09b and 11 ← 05
  stated as the real reasons (the gate is an image of the drawn list against the reference). Blocks: 12 (real), 45; 33a dropped (no
  dependency: particles are drawn after the surfaces in the same encoder whatever their order).
- Directive R1 / OIT review m5: `MB_T_ORDER`, `MB_T_PREFIX`, `TRANSPARENT_SORT_MAX` are ticket 02's; the `groupSums` growth of the slot
  channel is stated.
- Directive R8: the order is produced inside "Meshlet candidates"; no "Transparent order" pass exists (the spec table and 22 follow).
- Directive R7 / R20: the order kernels join `transparentKernelsReady()` (06's gate, driven by 22).
- OIT review M6 / directive R9: an OIT-5 failure with a correct list is routed first to 13b's mesh-order pair.
- Blocked by split into 01a / 01b (R6). Directive R19: every capture is 04's capture command plus `--debug-meshlets 1`,
  `--debug-transparency-corrupt unsorted` (visibility path, transparency on) or `--force-family apple9`.

## Round 3 changes

- No round-3 review item targets this ticket (OIT review: every precision item satisfied).
- Directive S13: Blocks regenerated as the reverse of the Blocked-by lines (19, 43, 46 added).
