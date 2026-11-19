# 12: Partial render in the Transparency pass: the counted 4 M triangle cap and the fixture at the cap
Roadmap: F16.1   Blocked by: 11 — the cap is applied in `transparent_order_prefix`, the one-threadgroup prefix over the transparent list in submission order (a contiguous admitted tail needs a global prefix; see Timebox for 11's fallback); 09b — the pass with real transparent draws, `transparency_vs` and the explicit imageblock; 07 — the sample-length declaration; 02 — `TRANSPARENT_TRIANGLE_CAP`, `GPUMeshletCullParams::transparentTriangleBudget`, `GPUTransparentCounters`; 03 — `transparency.capped_triangles` and companions, `--debug-oit-burst`; 04 — rigs and runner; 05 — the N = 0 reference; 01 — lock and base references   Blocks: 33a (the particle term of the budget), 45, 46 (the fixture is part of the final battery)
Status: ready (round 1 corrected) — rewritten to decision 03 and owner K3 (directive A3); nothing written yet. One agent-day.

Decision 03 (verbatim in substance, `decisions/03-partial-render.md`): no loss of imageblock contents was observed in any executed case of
F16-S4 (up to 40 M triangles × 16 float4 varyings, 26 M × 28; 44 M × 16 and 28 M × 28 fail with `MTL4CommandQueueErrorDomain error 1`);
the undocumented flush case remains unverified (declared). The transparent geometry of one pass — blended and raster-transport triangles
drawn plus two triangles per drawn particle — is counted by the candidate builder and capped at **4 M triangles** (10× below the largest
verified burst); above the cap the excess transparent instances are not drawn, counted per frame in the report, and the pass stays correct
for what it draws. No timing-based detection, no load-time budget, no "transparency off" fallback. Engine fixture: the S4 sequence rebuilt
on the frozen struct inside the Transparency pass at the cap (4 M triangles of 16-varying geometry), image equal to the CPU result;
negative control: the same with the store draw skipped.

Objective: every frame, "Meshlet candidates" counts the triangles of the visible transparent instances in submission order, admits the
contiguous tail whose triangle total fits the per-scene budget (`TRANSPARENT_TRIANGLE_CAP` = 4 194 304 minus 2 × the particle capacity),
skips and counts the rest (also in indexed-overflow frames); `report.transparency.capped_triangles` publishes it; the fixture at the cap
renders exactly the CPU result, and its over-cap twin drops exactly the expected instances.

Contracts touched:
- `shaders/meshlet.metal` (11's kernels, behind `kTransparency`): the transparent slot channel of 08 / 11 also carries the slot's triangle
  count `meshes[in.meshIndex].indexCount / 3` (`GPUMeshInfo::indexCount`, `src/renderer/gpu_types.h:371-380`; whole meshes, before
  meshlet culling: the count is what the pass may bin). `transparent_order_prefix` (11, ONE threadgroup, chunked, every loop bounded) makes
  two passes over the list in submission order: (1) the inclusive suffix sum of triangles from the end of the list (the last submitted =
  the nearest after 11's sort); entry i is **admitted** iff its suffix <= `p.transparentTriangleBudget` — since the suffix grows towards
  the front, the admitted entries form a contiguous tail and the farthest instances are the ones skipped; (2) the exclusive meshlet prefix
  over admitted entries only, which sets the transparent range and arguments. It writes `GPUTransparentCounters::trianglesDrawn` (admitted
  triangles), `trianglesCapped`, `instancesCapped` (ticket 02 layout) and one admission word per listed instance into a new buffer
  `tAdmitted`, indexed by scene-store slot (`tAdmitted[slot]`, 0 = skipped), computed in every frame including overflow frames: it depends
  on triangle counts only, never on the meshlet capacity, and 11's `(key, slot)` compaction and sort run whatever the gate (only the
  meshlet scatter of `transparent_order_write` is skipped in an overflow frame; 11 states it). Slots that are not listed this frame are
  never read: `transparency_vs` rejects non-transparent instances first and the ICB draws only this frame's visible instances.
  `transparent_order_write` writes only admitted entries.
- `shaders/transparency.metal` `transparency_vs` (09b's stage): an instance whose `tAdmitted[slot]` is 0 gets `position = float4(2, 2, 2,
  1)` on every vertex (the 13a / 09b reject), so the cap also holds when 13b draws the transparent instances indexed. Bound at slot 8
  (`TF_INDEXED_ADMITTED`) of ticket 02's "Transparency indexed arguments".
- `src/platform/metal/mesh_renderer.cpp`: `FrameSet` gains `tAdmitted` (scene-store slot capacity × 4 B, allocated with 08's buffers: O7);
  `prepareFrame` writes `GPUMeshletCullParams::transparentTriangleBudget` = `TRANSPARENT_TRIANGLE_CAP − PARTICLE_TRIANGLES_PER_PARTICLE ×
  particleCapacity` while the transparent list is enabled, with `particleCapacity` = 0 until ticket 33a passes the scene's pool capacity
  (`setParticleCapacity(u32)`, a structure-time value: the term is static, so total transparent triangles never exceed 4 M whatever the
  drawn particle count; at the 1 048 576 maximum, surfaces keep 2 097 152).
- Report (ticket 03 fields): `transparency.triangles_last`, `capped_triangles`, `capped_instances` (last completed frame, from
  `MeshRenderer::transparentCounters`, 08), `capped_frames_total`; the support ids `transparent_geometry_capped_at_4m_triangles_per_pass_
  excess_not_drawn_counted` and `partial_render_flush_not_reproducible` (ticket 03) are this ticket's.
- Debug burst pipeline (decision 03's "16-varying geometry"): with `--debug-oit-burst` (ticket 03) the unlit transparent pipeline is
  replaced by `{transparency_object, transparency_mesh_burst, transparency_burst_fs}`: `transparency_mesh_burst` = `transparency_mesh` plus
  12 extra `float4` outputs (`extra[k] = world · (k + 1)`), so the stage writes about 16 float4 varyings; `transparency_burst_fs` =
  `transparency_unlit_fs` that also adds `Σ extra[k]` to the colour under `p.corrupt == 0xFFFFFFFF` (a run-time condition never true, which
  keeps the varyings live). Pipeline kind `Mesh`, `c28:u=9`, `imageblockSampleLength 56`, final-only; not archived (debug).
- `src/testbench/transparency_validation.cpp` (ticket 04's class): new rig `oit-partial-render` with parameters below.
- No graph pass, no graph-key change (presence follows 22).

Fixture `oit-partial-render` (ticket 04's camera, backdrop and capture command, plus `--meshlet-cull frustum` so that no occlusion test
removes the burst, `--debug-oit-burst`, `--pipeline-sync`; 1280×720, 8 frames, frame 7, seed 1; every material unlit, double sided):
P_far = screen-filling quad at view distance 4.0 m, colour (2, 0.5, 0.25), alpha 0.5 (the store); burst = 4 instances of one grid mesh at
3.0 m covering the screen (1024 × 512 quads with the last triangle removed: 1 048 575 triangles, 525 825 vertices, ≈ 1.2 px triangles),
identical transforms (equal sort keys, ties by creation slot), unlit blended alpha 0 (every fragment discarded: rows unchanged, S2; every
triangle binned); P_near = screen-filling quad at 2.0 m, colour (0.25, 1.5, 3), alpha 0.25 (the read-modify-write). Transparent triangles
= 2 + 4 × 1 048 575 + 2 = 4 194 304 = exactly the cap. Submission order after 11: P_far, burst 0…3, P_near (the S4 "main" sequence).
Variants: `/bursts=0` (N = 0: P_far and P_near only), `/no-far` (P_far omitted: decision 03's "store draw skipped"), `/over=1` (a fifth
burst instance: 5 242 879 triangles; by the suffix rule P_far and burst 0 are skipped — `capped_triangles = 1 048 577`, `capped_instances =
2` — and the image equals the `/no-far` image).

Reference: the N = 0 capture (exact, same binary) and ticket 05's `blend` reference for N = 0 (two planes over the backdrop; alpha-0
fragments contribute exactly nothing: `0·c + 1·C = C`).

F16 path matrix:
- meshlet: the fixture. indexed overflow: `oit-partial-render --variant overflow` (after 13b): the ICB draws the transparent instances
  indexed, `transparency_vs` rejects non-admitted ones; at the cap the capture equals the meshlet capture (0 ULP) and `/over=1` drops the
  same two instances.
- forced Apple9: the counting is integer data: `/over=1` with `--force-family apple9 --pipeline-sync` reports the same counts; the burst
  capture is not repeated (tile memory and parameter buffer are the physical device's; Apple9 is `EXTERNAL_VALIDATION_PENDING`).
- `--rt on/off`, reconstruction (native, MetalFX temporal; MetalFX denoised excluded by owner B3), fog/atmosphere/clouds, mirrored
  instances: N/A — the burst is invisible and the count does not depend on them; fixture at `--rt off`, native, no fog, double-sided.
- runtime activation: N/A (the budget is a structure-time value; the per-frame count needs no graph change).
- partial render: this ticket.
- async-compute and graph-transients: the at-cap fixture with each flag == plain capture, 0 ULP; split encoding N/A.
- scenes without the feature: no transparent list, no count; `capped_triangles == 0` on every OIT rig below the cap (doctest of the rule
  on a 3-instance list as well).

Gates (no decision-12 id covers partial render; decision 03 fixes the fixture; ticket acceptance only, see Proposed additions):
- [ ] At the cap (`oit-partial-render`): `triangles_last == 4 194 304`, `capped_triangles == 0`, and the capture == the `/bursts=0` capture,
      0 ULP (`cmp`) — negative control `/no-far` (store draw skipped): must differ from `/bursts=0` on every active-region pixel.
- [ ] `/bursts=0` meets OIT-1 against ticket 05's reference (p99 <= 0.3 %, max <= 0.5 %; decision 12, rows not exceeded: 2 fragments).
- [ ] Over the cap (`/over=1`): `capped_triangles == 1 048 577`, `capped_instances == 2`, `capped_frames_total` == frames, and the capture
      == the `/no-far` capture, 0 ULP — negative control: a doctest of the admission rule with the prefix taken from the front (keeping
      the farthest) must give a different admitted set on the same list.
- [ ] Doctest (portable twin of the suffix rule): lists of 0, 1, 3 and 2049 entries, budgets 0, exact, exact − 1; with a particle capacity
      of 1 048 576 the budget is 2 097 152.
- [ ] Cost: the Transparency unit's GPU time at the cap (`--gpu-timing-serial --no-vsync`, median of 15 measured frames) reported in
      `docs/perf-log.md` (S4: ≈ 5.3 ns per triangle at 16 varyings, ≈ 22 ms; a measurement, not a budget); every command buffer stays far
      below 1 s (GPU safety).

Feasibility: S4 kept the explicit contents intact up to 40 M triangles at 16 varyings in every variant, 10× the cap; the count is integer
arithmetic on one threadgroup; the fixture's triangle numbers are exact by construction.
Identity: the fixture's own images (0 ULP at the cap and over it against their twins); scenes below the cap unchanged (`capped_* == 0`);
scenes without blended materials: 0 px, descriptors byte-identical.
Determinism: bit-reproducible (discarded fragments, fixed order, integer counts).
Cost: per frame, one more channel in the transparent scan and one suffix pass in `transparent_order_prefix` (< 0.01 ms for 64 instances,
measured with 11's timing); + 4 B per transparent slot of capacity per frame slot. The fixture: ≈ 22 ms of GPU per frame at the cap (a
measurement). Memory: the grid mesh ≈ 25 MB vertices + 12.6 MB indices + meshlets. D2 band not required (Sponza: base kernels, pass absent;
`PIPELINES` counts equal the base).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); captures, one process per
variant (4 runs + 2 graph-flag reruns, ≈ 15 s each): `python3 -I tools/f16_check.py --run --expect green --only oit-partial-render --only
oit-partial-render/bursts=0 --only oit-partial-render/no-far --only oit-partial-render/over=1 --out build/f16-check/t12`; the timing run
`python3 tools/gpu_lock.py build/release/phosphor <at-cap capture command> --frames 40 --warmup 25 --gpu-timing-serial --no-vsync
--report build/f16-check/t12/time.json` (≈ 1 min). Heavy GPU load: `python3 tools/battery_pause.py --status` before, `--rest 120 --low 40
--high 60` after; AC power, display on.
Timebox and fallback: one day. If 11 lands with its timebox fallback (slot order, no order kernels), this ticket adds
`transparent_order_prefix` and `transparent_order_write` without the sort (11's compaction minus the bitonic step), so the cap still has
its prefix. If the at-cap fixture differs from N = 0 (contents lost), decision 03's fallback applies: a lower cap, decided by the owner
from the measured N; the ticket is reported partial with the numbers. No timing detection is added.
Out of this ticket: the particle term itself (33a passes the capacity); MetalFX / fog interplay (none: the burst is invisible).

## Findings recorded while writing

1. S4 found a hard per-pass limit (≈ 0.7 G float4 varying-vertices, command-queue error) that no document mentioned: it applies to every
   raster pass, not only to transparency; the opaque visibility passes have no cap today (recorded for the planner, outside F16 scope).

## Proposed additions (for the planner)

- A partial-render gate id in decision 12 (for example "PR-1: capture at the cap == capture at N = 0, 0 ULP; over-cap drops exactly the
  counted instances; control: store draw skipped"); until then this ticket's checks are acceptance, as decision 03 states.

## Round 1 changes

- OIT lane B2 / directive A3: rewritten to decision 03 — counted per-frame cap of 4 M triangles in "Meshlet candidates", excess skipped and
  counted (`capped_triangles` in ticket 03), fixture at the cap with the store-skipped control; the 64 M load-time budget and the "effective
  off / drawn opaque" fallback removed; the stale "decision 03 is missing" text removed (m4).
- Glass and particles lane m14: the particle term is a static budget reduction (2 × capacity) that 33a only passes; the cap counts
  particles as decision 03 says without a cross-pass dependency.
- Dependencies (N17): blocked by 01, 02, 03, 04, 05, 07, 09b, 11.
