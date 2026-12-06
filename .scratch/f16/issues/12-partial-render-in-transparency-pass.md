# 12: Partial render in the Transparency pass: the counted 4 M triangle cap and the fixture at the cap
Roadmap: F16.1   Blocked by: 11 — the cap is applied in `transparent_order_prefix`, the one-threadgroup prefix over the transparent list in submission order (a contiguous admitted tail needs a global prefix; see Timebox for 11's fallback); 13b — this ticket binds `TF_INDEXED_ADMITTED` in 13b's indexed table, makes `transparency_vs` read it and gates the at-cap fixture on the indexed path; 09b — the pass with real transparent draws, `transparency_vs` and the explicit imageblock; 09a — the burst pipeline replaces the unlit one in 09a's request list (`requestAll`, `passReady()`); 08 — `MeshRenderer::transparentCounters`, the `FrameSet` buffers `tAdmitted` is allocated with and the transparent-list enable condition; 07 — the sample-length declaration; 02 — `TRANSPARENT_TRIANGLE_CAP`, `PARTICLE_TRIANGLES_PER_PARTICLE`, `GPUMeshletCullParams::transparentTriangleBudget`, `GPUTransparentCounters`, `MB_T_ADMITTED`; 03 — `transparency.capped_triangles` and companions, `--debug-oit-burst`; 04 — rigs and runner; 05 — the N = 0 reference; 01a — lock; 01b — base references   Blocks: 33b, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: 0f90b095, 12b 2d0e648d; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): PR-1 1/1 (control no-far fails), `@n0` (no-far fails), `/over=1@capped` (at-cap fails), `/over=1@meshlets` (id fails), `@ovf` pair and `@counts-apple9` met, 14/14 keys; 18.12.b2-e8, 18.12b.d1-d4 and the at-cap timing run 24.12.d PASS; manual local-patch controls 26.12.c2 / 26.12b.c covered by device key `oit-partial-render/over=1@ovf` (manual-26-audit.md); PARTIAL: device gates met; open boxes: one reporting box of the at-cap timing run open. Planning status before writing: ready (round 3 corrected) — rewritten to decision 03 and owner K3 (directive A3) in round 1, cap contract unified in round 2
(directive R12), owner of the frozen gate PR-1 since round 3 (directive S2); nothing written yet. One agent-day.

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
renders exactly the CPU result of the two planes (decision 12 PR-1, 0 ULP), and its over-cap twin drops exactly the expected instances.

Contracts touched:
- `shaders/meshlet.metal` (11's kernels, behind `kTransparency`): `transparent_order_prefix` reads each listed slot's triangle count
  `meshes[instances[slot].meshIndex].indexCount / 3` directly (`GPUMeshInfo::indexCount`, `src/renderer/gpu_types.h:371-380`, bound at
  `MB_MESHES`; whole meshes, before meshlet culling: the count is what the pass may bin) — no extra `groupSums` channel (ticket 02's
  layout). `transparent_order_prefix` (11, ONE threadgroup, chunked, every loop bounded) makes
  two passes over the list in submission order: (1) the inclusive suffix sum of triangles from the end of the list (the last submitted =
  the nearest after 11's sort); entry i is **admitted** iff its suffix <= `p.transparentTriangleBudget` — since the suffix grows towards
  the front, the admitted entries form a contiguous tail and the farthest instances are the ones skipped; (2) the exclusive meshlet prefix
  over admitted entries only, which sets the transparent range and arguments. It writes `GPUTransparentCounters::trianglesDrawn` (admitted
  triangles), `trianglesCapped`, `instancesCapped` (ticket 02 layout) and one admission word per listed instance into a new buffer
  `tAdmitted` (slot `MB_T_ADMITTED` = 20 of ticket 02, `u32[slotCapacity]`; OIT review m5), indexed by scene-store slot
  (`tAdmitted[slot]`, 0 = skipped), computed in every frame including overflow frames: it depends
  on triangle counts only, never on the meshlet capacity, and 11's `(key, slot)` compaction and sort run whatever the gate (only the
  meshlet scatter of `transparent_order_write` is skipped in an overflow frame; 11 states it). Slots that are not listed this frame are
  never read: `transparency_vs` rejects non-transparent instances first and the ICB draws only this frame's visible instances.
  `transparent_order_write` writes only admitted entries.
- `shaders/transparency.metal` `transparency_vs` (09b's stage): an instance whose `tAdmitted[slot]` is 0 gets `position = float4(2, 2, 2,
  1)` on every vertex (the 13a / 09b reject), so the cap also holds when 13b draws the transparent instances indexed. This ticket binds
  the buffer at slot 8 (`TF_INDEXED_ADMITTED`) of ticket 02's "Transparency indexed arguments" in 13b's `indexedTable`
  (`src/platform/metal/transparency_passes.cpp`, 13b's encode), which 13b leaves unbound.
- `src/platform/metal/mesh_renderer.cpp`: `FrameSet` gains `tAdmitted` (scene-store slot capacity × 4 B, allocated with 08's buffers: O7);
  new `void MeshRenderer::setParticleCapacity(u32)` (declared and defined here, called by ticket 33b with the scene's pool capacity at
  pool allocation; a structure-time value, default 0); `prepareFrame` writes `GPUMeshletCullParams::transparentTriangleBudget` =
  `TRANSPARENT_TRIANGLE_CAP − PARTICLE_TRIANGLES_PER_PARTICLE × particleCapacity` while the transparent list is enabled.
- **The one particle-cap contract (directive R12, glass review B2; decision 03 "two triangles per particle of the pool capacity reserved
  up front").** The particle term is a static reservation of `2 × capacity` triangles out of the 4 M cap: total transparent triangles
  never exceed 4 M whatever the alive or drawn particle count; at the 1 048 576 maximum, surfaces keep 2 097 152. Consequences fixed
  here, adopted by 33a / 33b: (1) particles are never capped by the triangle budget — every alive particle that survives culling is
  drawn (`GPUParticleDrawRange{base = 0, count = alive}`, ticket 02), so `particle_draw_args` reads no surface count S; (2) the surface
  instances absorb the cap through the suffix rule above; (3) in a scene with emitters and no blended or raster-transport instance the
  transparent list is disabled, S = 0, `triangles_last == capped_triangles == 0`; (4) recomputed expectation of the `particles-cap`
  fixture for 33b (its owner; 33a writes no rig): this ticket's at-cap list (P_far, burst 0…3, P_near = 4 194 304 surface triangles) plus one emitter of capacity
  C = 65 536: budget = 4 194 304 − 131 072 = 4 063 232; suffix from the nearest: P_near 2, + burst 3 = 1 048 577, + burst 2 = 2 097 152,
  + burst 1 = 3 145 727, + burst 0 = 4 194 302 > budget ⇒ burst 0 and P_far skipped: `capped_triangles == 1 048 577`, `capped_instances ==
  2`, and `particles.drawn_last == particles.alive_last` (65 536 once the pool is full). The former "n = (cap − S) / 2 nearest particles"
  rule of 33a / 33b is withdrawn.
- Report (ticket 03 fields): `transparency.triangles_last`, `capped_triangles`, `capped_instances` (last completed frame, from
  `MeshRenderer::transparentCounters`, 08), `capped_frames_total`; the support ids `transparent_geometry_capped_at_4m_triangles_per_pass_
  excess_not_drawn_counted` and `partial_render_flush_not_reproducible` (ticket 03) are this ticket's.
- Debug burst pipeline (decision 03's "16-varying geometry"): with `--debug-oit-burst` (ticket 03) the unlit transparent pipeline is
  replaced by `{transparency_object, transparency_mesh_burst, transparency_burst_fs}`: `transparency_mesh_burst` = `transparency_mesh` plus
  12 extra `float4` outputs (`extra[k] = world · (k + 1)`), so the stage writes about 16 float4 varyings; `transparency_burst_fs` =
  `transparency_unlit_fs` that also adds `Σ extra[k]` to the colour under `p.corrupt == 0xFFFFFFFF` (a run-time condition never true, which
  keeps the varyings live). Pipeline kind `Mesh`, `c28:u=9`, `imageblockSampleLength 56`, final-only; not archived (debug).
- `src/testbench/transparency_validation.cpp` (ticket 04's class): new rig `oit-partial-render` with parameters below.
- No graph pass, no graph-key change (presence follows 09a's rule; with `--debug-oit-burst` the burst pipeline replaces the unlit one in
  09a's request list, final from frame 0 under `--pipeline-sync`; a non-final burst pipeline is never bound, directive R20).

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

Reference (PR-1, "the CPU result of the two planes"): `tools/f16_reference.py blend` (ticket 05) run on the snapshot of
`oit-partial-render/bursts=0` (P_far and P_near only: same camera and planes; the burst contributes exactly nothing, alpha-0 fragments
are discarded and `0·c + 1·C = C`, and a 4 M-triangle snapshot would be outside the tool's CPU budget) over the engine's
`oit-partial-render/bg=1` capture (backdrop only), float64, written as float32 PFM. Every value of the fixture is a short dyadic, exact in
half and float32: e.g. red over the 0.75 checker cell, far plane then near plane, `0.5·2 + 0.5·0.75 = 1.375`, `0.25·0.25 + 0.75·1.375 =
1.09375`; the engine computes the same value as `in·T + C` with `C = 0.0625 + 0.75·1 = 0.8125`, `T = 0.375`: `0.75·0.375 + 0.8125 =
1.09375` (every intermediate representable in half); likewise green 0.65625 and blue 0.890625 / 1.21875 on the two cells. The reference
is validated independently by 05's `alpha-one` check; it is deterministic (no noise). The N = 0 engine capture (same binary) is the
second, acceptance-level reference.

F16 path matrix:
- meshlet: the fixture. indexed overflow: gated here (13b has landed: directive R5): `oit-partial-render --variant overflow` — the ICB draws
  the transparent instances indexed, `transparency_vs` rejects non-admitted ones; at the cap the capture equals the meshlet capture (0
  ULP) and `/over=1 --variant overflow` drops the same two instances (same counters, capture == the meshlet `/over=1` capture, 0 ULP).
- forced Apple9: the counting is integer data: `/over=1` with `--force-family apple9 --pipeline-sync` reports the same counts; the burst
  capture is not repeated (tile memory and parameter buffer are the physical device's; Apple9 is `EXTERNAL_VALIDATION_PENDING`).
- `--rt on/off`, reconstruction (native, MetalFX temporal; MetalFX denoised excluded by owner B3), fog/atmosphere/clouds, mirrored
  instances: N/A — the burst is invisible and the count does not depend on them; fixture at `--rt off`, native, no fog, double-sided.
- runtime activation: N/A (the budget is a structure-time value; the per-frame count needs no graph change).
- partial render: this ticket.
- async-compute and graph-transients: the at-cap fixture with each flag == plain capture, 0 ULP; split encoding N/A.
- scenes without the feature: no transparent list, no count; `capped_triangles == 0` on every OIT rig below the cap (doctest of the rule
  on a 3-instance list as well).

Gates (decision 12, frozen; copied verbatim; directive S2: this ticket owns PR-1):
- [x] PR-1 at the cap — the Transparency pass at the 4 M-triangle cap (16-varying burst between two planes) vs the CPU result of the two
      planes: 0 ULP — key `oit-partial-render` (ticket 04's row, evaluation kind `pr-exact` added here: the float32 pixel words of the
      engine PFM and of the reference PFM above compared bit for bit after parsing both headers — 0 ULP; the tool writes the engine's PFM
      header, `src/renderer/offline_reference.h:76-78`, so `cmp` of the two files holds too — plus `triangles_last == 4 194 304` and `capped_triangles == 0` in the key's report) — negative control:
      the store draw skipped (`oit-partial-render/no-far`, P_far omitted): every pixel must differ from the reference (P_far's colour
      (2, 0.5, 0.25) at alpha 0.5 changes every channel of both checker colours).
Ticket acceptance:
- [x] At the cap, the capture == the `/bursts=0` capture, 0 ULP (`cmp`; the N = 0 engine equality of decision 03), and `/bursts=0` == the
      reference, 0 ULP.
- [x] Over the cap (`/over=1`): `capped_triangles == 1 048 577`, `capped_instances == 2`, `capped_frames_total` == frames, and the capture
      == the `/no-far` capture, 0 ULP — negative control: a doctest of the admission rule with the prefix taken from the front (keeping
      the farthest) must give a different admitted set on the same list.
- [x] Doctest (portable twin of the suffix rule): lists of 0, 1, 3 and 2049 entries, budgets 0, exact, exact − 1; with a particle capacity
      of 1 048 576 the budget is 2 097 152; the at-cap list with C = 65 536 skips exactly burst 0 and P_far (1 048 577 triangles, 2
      instances: the `particles-cap` numbers above); an empty list (emitter-only scene) gives 0 / 0.
- [x] Indexed path (R5): `oit-partial-render --variant overflow` == `oit-partial-render` (meshlet), 0 ULP, `triangles_last == 4 194 304`;
      `/over=1 --variant overflow` == `/over=1`, 0 ULP, `capped_triangles == 1 048 577` — negative control: the same `/over=1` overflow run
      with slot 8 left unbound (local patch, recorded: `transparency_vs` treats every slot as admitted) must differ (P_far and burst 0
      drawn).
- [ ] Cost: the Transparency unit's GPU time at the cap (`--gpu-timing-serial --no-vsync`, median of 15 measured frames) reported in
      `docs/perf-log.md` (S4: ≈ 5.3 ns per triangle at 16 varyings, ≈ 22 ms; a measurement, not a budget); every command buffer stays far
      below 1 s (GPU safety). — open at the final battery (attempt 6): the at-cap timing run 24.12.d ran (exit 0 on both attempts, frame GPU 4.236 / 4.277 ms, 40 frames) but its Transparency-unit time is not recorded in `docs/perf-log.md`

Feasibility: S4 kept the explicit contents intact up to 40 M triangles at 16 varyings in every variant, 10× the cap; the count is integer
arithmetic on one threadgroup; the fixture's triangle numbers are exact by construction.
Identity: PR-1 (0 ULP against the CPU result) and the fixture's own images (0 ULP at the cap and over it against their twins); scenes below the cap unchanged (`capped_* == 0`);
scenes without blended materials: 0 px, descriptors byte-identical.
Determinism: bit-reproducible (discarded fragments, fixed order, integer counts).
Cost: per frame, one more channel in the transparent scan and one suffix pass in `transparent_order_prefix` (< 0.01 ms for 64 instances,
measured with 11's timing); + 4 B per transparent slot of capacity per frame slot. The fixture: ≈ 22 ms of GPU per frame at the cap (a
measurement). Memory: the grid mesh ≈ 25 MB vertices + 12.6 MB indices + meshlets. D2 band not required (Sponza: base kernels, pass absent;
`PIPELINES` counts equal the base).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); captures, one process per
variant (5 runs + 2 graph-flag reruns, ≈ 15 s each): `python3 -I tools/f16_check.py --run --expect green --only oit-partial-render --only
oit-partial-render/bursts=0 --only oit-partial-render/bg=1 --only oit-partial-render/no-far --only oit-partial-render/over=1 --out
build/f16-check/t12` (the `pr-exact` evaluation runs the reference itself: `uv run --offline --no-project --python 3.13 --with numpy
python -I tools/f16_reference.py blend build/f16-check/t12/oit-partial-render/bursts=0/snapshot --background
build/f16-check/t12/oit-partial-render/bg=1/engine.pfm --out build/f16-check/t12/pr1-reference`, under 30 s of CPU), then the indexed pair
with `--variant overflow` on `oit-partial-render` and `/over=1` (≈ 30 s); the timing run
`python3 tools/gpu_lock.py build/release/phosphor <at-cap capture command> --frames 40 --warmup 25 --gpu-timing-serial --no-vsync
--report build/f16-check/t12/time.json` (≈ 1 min); identity of scenes without blended materials: `python3 tools/gpu_lock.py
tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph debug flag:
`--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈ 12 min) and `python3
tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t12` (≈ 2 min, `cmp` against `build/f16-baseline/exact`). Heavy GPU load: `python3 tools/battery_pause.py --status` before, `--rest 120 --low 40
--high 60` after; AC power, display on.
Timebox and fallback: one day. If 11 lands with its timebox fallback (slot order, no order kernels), this ticket adds
`transparent_order_prefix` and `transparent_order_write` without the sort (11's compaction minus the bitonic step), so the cap still has
its prefix. If PR-1 fails (the at-cap capture differs from the reference while `/bursts=0` equals it: contents lost), decision 03's fallback applies: a lower cap, decided by the owner
from the measured N; the ticket is reported partial with the numbers. No timing detection is added.
Out of this ticket: the call of `setParticleCapacity` and the particle draw (33b); the `particles-cap` rig itself (33b, which owns it, with the numbers
above; S13, glass review m2); MetalFX / fog interplay (none: the burst is invisible).

## Findings recorded while writing

1. S4 found a hard per-pass limit (≈ 0.7 G float4 varying-vertices, command-queue error) that no document mentioned: it applies to every
   raster pass, not only to transparency; the opaque visibility passes have no cap today (recorded for the planner, outside F16 scope).


## Round 1 changes

- OIT lane B2 / directive A3: rewritten to decision 03 — counted per-frame cap of 4 M triangles in "Meshlet candidates", excess skipped and
  counted (`capped_triangles` in ticket 03), fixture at the cap with the store-skipped control; the 64 M load-time budget and the "effective
  off / drawn opaque" fallback removed; the stale "decision 03 is missing" text removed (m4).
- Glass and particles lane m14: the particle term is a static budget reduction (2 × capacity); the cap counts particles as decision 03
  says without a cross-pass dependency.
- Dependencies (N17): blocked by 01, 02, 03, 04, 05, 07, 09b, 11.

## Round 2 changes

- Directive R12 / glass review B2: one cap contract — the static `2 × capacity` reservation; particles are never capped in the draw;
  `setParticleCapacity` is declared here and called by 33b (not 33a: 33a writes no engine code); S = 0 in emitter-only scenes; the
  `particles-cap` expectation recomputed (burst 0 and P_far skipped, 1 048 577 triangles, 2 instances, every alive particle drawn); 33a /
  33b withdraw the `n = (cap − S) / 2` rule. Blocks: 33b (was 33a).
- OIT review m5 / directive R1: `tAdmitted` is ticket 02's slot `MB_T_ADMITTED`; the triangle count is read from `GPUMeshInfo` in the
  prefix kernel (no unnamed channel).
- Directive R5: the indexed-path check of the fixture is gated here; 12 now lands after 13b (real dependency: this ticket binds slot 8 in
  13b's indexed table and makes `transparency_vs` read it), with a negative control.
- Directive R20: the burst pipeline replaces the unlit one in 09a's request list; presence follows 09a's rule.
- Blocked by split into 01a / 01b (R6). Directive R19: the fixture command is 04's capture command plus `--meshlet-cull frustum` and
  `--debug-oit-burst` (visibility path, transparency on), accepted by the launcher; the timing run adds `--gpu-timing-serial --no-vsync`
  and no debug check (R18).

## Round 3 changes

- Directive S2 / OIT review M1 / decals review M1: PR-1 is gated here verbatim from decision 12 (0 ULP at the cap against
  `tools/f16_reference.py blend` of the two planes over the `/bg=1` capture, `cmp` of the PFM, key `oit-partial-render` of 04's table,
  evaluation kind `pr-exact`; control `/no-far`, every pixel must differ); the 0 ULP feasibility is argued from the dyadic fixture values;
  the `/bursts=0` equality is kept as acceptance; the stale "no decision-12 id" text and its proposed addition are deleted.
- Directive S13 / glass review m2: the `particles-cap` rig is 33b's (33a writes no rig).
- Precision item 13 (glass review m7 rule "every real dependency with its reason"): Blocked by adds 09a (request list) and 08
  (`transparentCounters`, `FrameSet` buffers), both already reached transitively (no schedule change).
- OIT review m14 (one `visual_check` rule): the identity commands now run `visual_check` four times and `tools/f16_exact.sh`; the
  `/bg=1` capture and the indexed pair are in the command list.
