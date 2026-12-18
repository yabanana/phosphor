# 13b: Indexed overflow, part b: the Transparency pass draws transparent instances indexed (OVF-1)
Roadmap: F16.1   Blocked by: 13a — the opaque overflow passes must leave transparent instances out; 09b — `transparency_vs`, `transparency_unlit_fs`, `shaders/oit_rows.h` and the encoder's winding state; 10 — the overflow counter and mark that OIT-3 reads on the indexed path; 05 — the blending-array reference; 09a — the request list (`requestAll`) and `passReady()` the indexed pipeline joins; 07 — the pipeline-descriptor field `imageblockSampleLength` and the cache's sample-length check; 02 — the "Transparency indexed arguments" table; 03 — options, the `overflow-opaque` control and `--debug-transparency-indexed` (the switch of the always-built every-frame ICB, directive S7); 04 — rigs, runner and its `--variant overflow` switch (implemented by 04, directive S5); 01a — lock; 01b — base references   Blocks: 12, 19, 20a, 22, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: 599bcffd, 13b1 266cf44d; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): OVF-1 5/5 keys met (5/5 controls fail; 12/12 over 13b, 19 and 19c), 24/24 keys; 41 steps 18.13b.* / 18.13b1.c and 22.13b.e1 / e2 PASS; manual local-patch controls 26.13b.d16 covered by device key 18.13b.d5, e3 / e4 pin-level only (manual-26-audit.md); PARTIAL: device gates met; open boxes: the Transparency-unit and empty-ICB costs are not reported. Planning status before writing: ready (round 3 corrected) — split from ticket 13 (review m9). Nothing written yet. One agent-day (the every-frame ICB of directive
S7 reuses "Draw build" and `encodeIcb` unchanged: one extra dispatch, one buffer, one switch).

Orchestrator note (2026-11-25, after the merges of 09a 3cbc05bb and 13a a2cc7557; binding for this ticket's brief): 13a's skip is STAGED: `overflowSkipRuns(listRan, debugMeshlets)` returns `listRan && debugMeshlets > 0` (`src/renderer/transparent_list.{h,cpp}`, line marked `// F16 ticket 13a staging`). This ticket deletes the second operand IN THE SAME COMMIT that lets its indexed transparent draw run on product frames — otherwise a product overflow frame draws every blended instance twice (opaque through the base overflow pipelines and transparent here) — and lists 13a's doctest S1 product-run lines in its `allow_test_change`. Owner API of the three passes (`VisibilityRenderer`, `ShadowPasses`, `DirectLightingPasses`): `requestTransparentOverflow(bool loading)`, `transparentOverflowReady() const`, `setTransparentOverflowSkip(bool skip, bool control, bool wanted)`, `transparentOverflowServed() const`. A not-final twin FAILS the meshlet check on frames whose skip ran (reason `overflow skip: not served by K of N passes (<names>); `). The support keys `oit-planes-4/bg=1`, `oit-quads/bg=1`, `oit-planes-4/light=1`, `oit-planes-4/light=1/bg=1` that this ticket's precondition gate needs are NOT registered: register them under this ticket's own stem and update `tests/test_transparency_validation.cpp` (`withScene == 34`) through `allow_test_change`.

Orchestrator note (2026-11-26, after the review of 09b part A; binding): the clip position of a transparent draw must use the SAME expression as the pass that wrote the depth it is tested against ([[invariant]] holds only for equal expressions). 09b part A's `transparency_mesh` was aligned on `visibility_mesh` (`(VP * M) * p`); `transparency_vs` in `shaders/transparency_draw.metal`, which this ticket draws on overflow frames, keeps `VP * world` because those frames' depth is written by `forward_surface_vs` (`shaders/forward_surface.inc`: `VP * world`) — keep them matched if either changes.

Orchestrator note (2026-11-27, review of brief 10; binding for this ticket's brief): after ticket 10 the Transparency resolve fragment reads `TF_COUNTERS` (`[[buffer(16)]]`) from the Fragment-stage table. 09b1's mesh draw rebinds `rasterTable_` (`transparency_passes.cpp:149`), so the resolve sees slot 16; this ticket's indexed draw binds the "Transparency indexed arguments" table at Vertex|Fragment, where slot 16 is unbound (`transparency_bindings.h:12, :40`). Obligation: after the indexed draw and before the resolve's `setRenderPipelineState(...)`, rebind `rasterTable_` at `MTL::RenderStageFragment` (any draw between the clear and the resolve that binds another table at Fragment has the same obligation — 33b too if its table is not `rasterTable_`); pin it with a text scan and canary, and check the validation layer's redundant-state rule (CLAUDE.md: passes fused in one render encoder share its state) on the device.

Objective: in a frame where either candidate list overflowed, the Transparency pass draws the transparent instances through the F5 ICB
with `transparency_vs` (which keeps only transparent instances) and 09b's fragment, encoding the draw itself with its own argument table
and no render state of its own (09b's counter-clockwise winding, culling at Metal's default None; directives A2, N9, R10); the
forced-overflow capture of the unlit OIT rigs equals the meshlet capture (OVF-1, 0 ULP), meets OIT-1…4 on the indexed path, and the
sorted beyond-K rig proves that mesh-shader primitives rasterise in list order (directive R9: meshlet == forced overflow, 0 ULP).

Contracts touched:
- `src/platform/metal/scene_renderer.{h,cpp}`: new entry `void encodeIcb(MTL4::RenderCommandEncoder* enc, MTL::RenderPipelineState*
  pipeline, MTL::DepthStencilState* depth, MTL4::ArgumentTable* table, MTL::Viewport viewport) const` (directive N9): the GPU-driven
  branch of `encodeForward` (`:641-722`; ranges loop `:676-697`) without its own table (`arguments_`, `:651`) and viewport (`:652`): it
  sets the pipeline, binds the caller's table for Vertex|Fragment, sets the caller's depth state and viewport through the tracked helpers
  `metal_state::setDepthStencil` / `metal_state::setViewport` (no redundant call), and executes the three class ranges of
  `store_->classRanges()` in order (one `executeCommandsInBuffer` per non-empty range; never an indirect execution range; never inside a
  render encoder resumed in another command buffer: the pass is standalone and never split). **It sets no winding and no cull mode**
  (directive R10, OIT review m1): the caller (09b's encoder sequence) has set counter-clockwise winding before it and restores clockwise
  after it; the cull mode stays Metal's default None (back faces of single-sided materials are discarded by 09b's fragment, review B1).
  `encodeOverlay` is unchanged (its table cannot carry the Transparency bindings).
- `src/platform/metal/transparency_passes.cpp`: after the meshlet draw (09b) and before the resolve, `scene_.encodeIcb(enc, indexed,
  greaterEqualNoWrite, indexedTable, activeRegionViewport)`; `indexedTable` = ticket 02's "Transparency indexed arguments": vertex slots
  0–7 as the forward pass binds them (the ICB inherits buffers, `src/platform/metal/gpu_scene_buffers.cpp:123`; `visible` at 6), slot 8
  `TF_INDEXED_ADMITTED` left unbound (ticket 12, which lands after this one, binds it and adds its read to `transparency_vs`), fragment slots 0, 3,
  4, 5, 17–27 and textures 1–9 identical to the meshlet table (slot 16 `TF_COUNTERS` is read by the resolve only and stays unbound here, ticket 02). The ICB commands are reset unless the gate is set
  (`shaders/gpu_scene.metal:185-197`), so normal frames execute empty commands (precedent: "Visibility overflow fallback" runs every frame).
- Pipeline descriptor: kind `Render`, `{transparency_vs, transparency_unlit_fs}` (09b), `indirectCommandBuffers = true`, `output(0,
  RGBA16Float)`, `c28:u=9` (`TRANSPARENCY_BLEND | TRANSPARENCY_FRAGMENT`, N6), `imageblockSampleLength 56` (ticket 07), final-only,
  requested as `loading` at scene load when the scene declares a blended material (prewarm) and non-blocking on the first held BLEND
  edit; it joins 09a's request list and 22's `transparencyReady()` (directives R7, R20), so 06's BLEND gate opens only when it is final;
  a frame whose indexed pipeline is not final skips the indexed draw and counts it (22), never binding it.
- Graph additions to "Transparency": `scene_.declareDrawReads(b)` (`scene_renderer.h:104`: ICB and indirect arguments at the **Vertex**
  stage — the F5 rule; the meshlet arguments stay at Object|Mesh), `b.read(poses, …)` not needed (no motion output). Consumer Vertex of
  compute-written ICB / arguments: a queue barrier at Vertex (legal, F5-S5).
- Parameters: `GPUTransparencyParams::flags` bit `TRANSPARENCY_PARAM_INDEXED` (ticket 02) set on frames whose gate the CPU reads late —
  informational only (the GPU gate decides).
- `tools/f16_check.py` (ticket 04): the switch `--variant overflow` is 04's (directive S5: appends `--debug-meshlets 1
  --debug-meshlets-corrupt count`, expects exit 1 with the reason "overflow" only); this ticket adds only the evaluation kind `ovf-pair`
  (meshlet vs overflow capture of the same rig and binary, 0 ULP or the lit mean-abs rule).
- **Always-built every-frame transparent ICB (directive S7; OIT review M5).** The "indexed draw in every frame" path that the fallbacks
  of 09b (mesh-path raster order), of this ticket (R9 mesh-order gate) and of 15a (timebox) select is delivered HERE, unconditionally,
  as an owned contract: `GpuSceneBuffers` (`src/platform/metal/gpu_scene_buffers.cpp`, next to the opaque ICB of `:123`) gains a second
  per-slot ICB "Transparent ICB" with the same command layout; "Draw build" (`shaders/gpu_scene.metal:178-197`) is dispatched a second
  time into it with its gate forced to 1: `scene_draw_build` is unchanged and the second dispatch binds its own ICB container (buffer 4),
  its own draw-argument and counter buffers (6, 7: the opaque ones keep feeding the host self-check) and, at the gate slot 8, a persistent
  4-byte word holding 1 instead of the meshlet gate (`shaders/gpu_scene.metal:178-185`, `enabled = gate[0] != 0u`); the opaque dispatch is
  unchanged, so the three opaque overflow passes keep their overflow-only commands, and `encodeIcb` executes it with this ticket's pipeline and
  `indexedTable` in place of the overflow ICB (`transparency_vs` keeps only transparent instances; 12's `tAdmitted` read applies
  unchanged). Selection: one host switch `TransparencyPasses::indexedEveryFrame`, set by `--debug-transparency-indexed` (ticket 03) or
  by a fallback when a ticket takes it (then also the support id `transparent_draws_indexed_every_frame`, 03's fallback-only id); when
  set, the Transparency pass encodes no meshlet transparent draw and the second ICB is allocated through `context.memory()` at scene
  build (structure time, outside measured frames: O7); when clear (the product default), nothing is allocated or dispatched (cost 0).
  The graph declares the extra dispatch inside "Draw build" (same pass, Dispatch → Dispatch encoder barrier) and the ICB read at the
  Vertex stage (F5 rule), exactly like the overflow ICB.
- Targeted archive update: 1 descriptor (the transparent indexed pipeline).
- Consumers: 12 (slot 8 and the at-cap indexed check), 14a (`transparency_lit_fs` on the same indexed draw and table; the lit OVF-1 form is
  gated by the lit tickets that land after this one — directive R5 removed the 14a ← 13b edge), 17 (FOG-1 rerun on the indexed path), 19
  (facing in overflow frames), 22 (readiness), 24 / 27 (raster transport on the indexed path), 38c (pattern).

F16 path matrix:
- meshlet: unchanged (normal frames: empty ICB execution in the pass). indexed overflow: this ticket — gates below with `--variant overflow`.
- forced Apple9: `oit-planes-4 --variant overflow` with `--force-family apple9 --pipeline-sync`: OIT-1 and OVF-1 (unlit rig: no
  preset-dependent pass, directive N2).
- `--rt on/off`: OIT rigs at `--rt off`; `oit-planes-4 --variant overflow` rerun with `--rt on`: 0 ULP against the `--rt off` overflow
  capture.
- reconstruction: native = gates; MetalFX temporal: the unlit chain allows it, reported (the reactive mask is 20's); MetalFX denoised:
  excluded (owner B3).
- fog/atmosphere/clouds: N/A until 17 (17 reruns FOG-1 with `--variant overflow`).
- mirrored instances: N/A here (19 runs its rigs with `--variant overflow`; the one-state rule is this ticket's).
- runtime activation: 22 (`activation-toggle` with forced overflow). partial render: 12 (the at-cap fixture with `--variant overflow`).
- async-compute and graph-transients: `oit-planes-4 --variant overflow` with each flag == plain overflow capture, 0 ULP; split encoding N/A.
- scenes without the feature: no transparent pipeline, no indexed draw; 13a's identity holds.

Fixtures: ticket 04's rigs `oit-planes-1…4`, `oit-occluded`, `oit-planes-4` under the 7 `--debug-oit-order` values, `oit-quads`,
`oit-quads/order=sorted`, `oit-absorbers`, each with and without `--variant overflow` (1280×720, 8 frames, frame 7, seed 1,
`--pipeline-sync`, no lighting flag); comparison pairs (meshlet, overflow) of the same rig and binary, the pattern of
`tools/f15_transport_overflow_check.sh`.

Reference: the meshlet capture of the same rig (OVF-1) and ticket 05's blending-array reference (OIT-1…4).

Gates (decision 12, frozen; copied verbatim; directive A11 replaces decision 12's `--debug-meshlet-capacity`, which does not exist, by
`--debug-meshlets 1 --debug-meshlets-corrupt count`):
- [x] Precondition of OVF-1 (OIT review m9): `oit-planes-4/bg=1`, `oit-occluded/bg=1` and `oit-quads/bg=1` (`oit-backdrop`) meshlet
      captures == their `--variant overflow` captures, 0 ULP — the opaque background is drawn by "Visibility overflow fallback"
      (`visibility_renderer.cpp:615-633`, fast-module forward fragment) in the overflow frame and resolved by the exact-module resolve in
      the meshlet frame (`forward_variants.cpp:102-104`; the unlit rigs are feature scenes); OVF-1 is evaluated only when this holds. If it
      fails, the background difference is localised and reported to the owner (OVF-1 would fail by construction; the threshold is not
      changed) — negative control: none needed (identity of an existing F15 path), the pair is the F15 overflow rule.
- [x] OVF-1 forced overflow = meshlet — capture with the forced indexed path vs the meshlet capture, same rig: unlit blended rigs: 0 ULP
      (same fragment function, same rows, same order for tied sort keys); keys `oit-planes-1…4`, `oit-occluded` (rows not exceeded:
      order independent, so the ICB order (class, bucket, slot) cannot change the image) — negative control: blended instances left in the
      opaque overflow passes (`--debug-transparency-corrupt overflow-opaque`, ticket 13a: must differ; every plane of these rigs has alpha
      < 1 — 0.25 to 0.75 — so an opaque draw changes every covered pixel and the control can fail, the intent of directive N22). The lit form (mean abs <= 2e-3) is
      gated by 14a–17 on their rigs.
- [x] OIT-1 rows not exceeded on the `--variant overflow` captures of `oit-planes-1…4`, `oit-occluded`: p99 <= 0.3 %, max <= 0.5 % — negative
      control: reference composited in submission order on `-2`, `-3`, `-4`, `oit-occluded`; `not-premultiplied` on `oit-planes-1` (as 09b).
- [x] OIT-2 order independence on the 7 overflow captures of `oit-planes-4`: 0 ULP between any two — negative control: `oit-planes-4/dup=1`.
- [x] OIT-3 overflow counted on `oit-quads --variant overflow`: engine count == reference count (exact) — control `rows-minus-one`.
- [x] OIT-4 background weight on `oit-absorbers --variant overflow`: max <= 0.5 % — control `absorber-skipped`.
- [x] Mesh-shader raster order beyond K (directive R9, OIT review M6; a contract gate, no decision-12 id): `oit-quads/order=sorted`
      meshlet capture == its `--variant overflow` capture, 0 ULP. Both submit the same back-to-front sequence: the quads share one mesh and
      are double sided (one ICB bucket of class None, slot order = creation order = back to front, ticket 04), and the meshlet list is the
      same sequence (slot order before 11, the sorted order after it: the keys `3.0 + 0.05·π(q)` are distinct and follow creation); every
      pixel beyond 4 fragments merges the same rows in the same order iff both pipelines rasterise primitives in submission order —
      negative control: `oit-quads` as generated with `--variant overflow` (ICB order = creation order, not sorted) against the meshlet
      `oit-quads/order=sorted` capture must differ on the overflow pixels (F16-S2: 0.28 vs 0.004–0.006). If the gate fails, the fixed
      fallback below applies.
- [x] Every-frame ICB (directive S7; a contract gate, no decision-12 id): with `--debug-transparency-indexed` (the always-built path
      selected, no meshlet transparent draw), `oit-planes-1…4` and `oit-occluded` == their meshlet captures, 0 ULP, and the 7
      `oit-planes-4` orders are 0 ULP between any two (same fragment and rows, at most 4 fragments per pixel: order independent, the OVF-1
      argument); `oit-quads/order=sorted` with the switch == its `--variant overflow` capture, 0 ULP (both draw the same sorted creation
      order through an ICB) — negative control (local patch, recorded, not committed): the second dispatch bound to the meshlet gate
      instead of the forced word resets its commands in normal frames, so the switched `oit-planes-4` capture equals `oit-planes-4/bg=1`
      and differs from the meshlet capture on every plane pixel.
Ticket acceptance:
- [ ] Every-frame ICB cost and memory: `oit-quads` with the switch, GPU time of the Transparency unit reported next to the meshlet draw
      (the cost a fallback would declare); 0 GPU allocations in measured frames with the switch; without it no "Transparent ICB"
      allocation and no second "Draw build" dispatch (report `memory.categories` and `passes[]` of `oit-planes-4` equal to the run with the
      path compiled out, local patch). — open at the final battery (attempt 6): the Transparency-unit cost with `--debug-transparency-indexed` is not reported (no step or perf-log entry); `memory.categories` / `passes[]` equality was read against `build/f16-pre13b` (18.13b.d17, optional step), not against the compiled-out patch
- [x] `oit-quads` (beyond K: ICB order vs back-to-front order): `e` against the reference reported; OIT-5 does not apply to overflow frames
      (not sorted; declared, support id `indexed_overflow_frames_not_sorted_back_to_front`, ticket 03). — final battery (attempt 6): `e` reported (18.2 `oit-quads` p99 0.0766, max 0.0943); the registry still evaluates OIT-5 on this key and reports it unmet (declared, ticket 11) — superseded by the closure fix 9cc079cd (overflow frames drawn in sorted order)
- [x] `fallbackDraws == 0`, API + shader validation 0 messages on `oit-planes-4 --variant overflow`; 0 GPU allocations in measured frames.
- [ ] Normal frames: the empty ICB execution in the Transparency pass costs < 0.01 ms on `oit-planes-4` (measured, reported). — open at the final battery (attempt 6): no step or perf-log entry reports the empty-ICB execution cost on `oit-planes-4` (< 0.01 ms); the final-against-base band (+0.008 ms, 24.4) is a whole-frame figure

Feasibility: `transparency_vs` is `forward_vs`'s body, and `meshlet_mesh` (twin of `transparency_mesh`) shares those vertex maths
(`shaders/meshlet.metal:491-494`: "The vertex maths are forward_vs's"; `position` is `[[invariant]]`), so coverage and depth are identical;
the fragment and the rows are the same functions; within 4 fragments per pixel the image does not depend on the submission order (OIT-2,
F16-S2). Hence OVF-1's 0 ULP on the rows-not-exceeded rigs.
Identity: scenes without blended materials: 0 px (`visual_check` 8 benches + graph flags, F13/F14 corpus, `f15_check`, the three F15
overflow scripts), descriptors byte-identical; in-feature: OVF-1 and OIT-2 0 ULP on the overflow path.
Determinism: bit-reproducible; overflow frames are submitted in ICB order (class range, bucket, slot), not back to front (declared). — superseded by the closure fix 9cc079cd (overflow frames drawn in sorted order)
Cost: normal frames: one empty ICB execution (3 `executeCommandsInBuffer`, commands reset); overflow frames: every visible instance's
vertices run once more in the Transparency pass (rare, F5 overflow only). D2 band not required: the pass is absent on Sponza and no Sponza
shader changes (`PIPELINES` counts equal the base, `tools/f16_exact.sh` byte-identical).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I tools/f16_check.py
--run --expect green --variant overflow --only oit-planes-1 --only oit-planes-2 --only oit-planes-3 --only oit-planes-4 --only oit-occluded
--only oit-planes-4@orders --only oit-quads@count --only oit-absorbers --only oit-quads --only oit-quads/order=sorted --only
oit-planes-4/bg=1 --only oit-occluded/bg=1 --only oit-backdrop --out build/f16-check/t13b` (≈3 min GPU; lock and `--pipeline-sync` by
the runner); the same set without `--variant` for the pairs (≈2 min); the OVF-1 control rerun with
`--extra=--debug-transparency-corrupt --extra=overflow-opaque` (≈30 s); the every-frame ICB runs: the OIT-1 / OIT-2 set and
`oit-quads/order=sorted` with `--extra=--debug-transparency-indexed` (≈ 2 min); `--family apple9` rerun of `oit-planes-4`; harvest + targeted
archive update, `archive_check`, `hitch_check`, `variant_check` (≈15 min); `visual_check` ×4 (plain and `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min); battery pause between blocks.
Timebox and fallback: one day. If OVF-1's 0 ULP fails on a rows-not-exceeded rig, the differing pixels are localised (coverage, depth or
order) and reported to the owner; the threshold is frozen and is not changed. **Fixed fallback of the mesh-order gate (directive R9):**
if `oit-quads/order=sorted` meshlet ≠ overflow, the transparent draw goes through the indexed path in every frame: the always-built
every-frame ICB above (directive S7) becomes the product setting (`TransparencyPasses::indexedEveryFrame` set whenever the Transparency
pass is present; its gate above has already proven it); declared with support id `transparent_draws_indexed_every_frame` (ticket 03's fallback-only id), cost measured on
`oit-quads` and reported; OIT-1…5 re-run on that path; the support entry `indexed_overflow_frames_not_sorted_back_to_front` then applies
to every frame (ICB order), so OIT-5 is reported, not gated, and the owner is told (decision 02 answer 4 not met).
Out of this ticket: the opaque skip (13a); the decision to take a fallback that selects the every-frame ICB (09b, 15a, this ticket's R9 gate — each states it); lit indexed fragments (14a serves `transparency_lit_fs` through this draw; their OVF-1 keys are
the lit tickets'); `_vc` twins (14b); decal overflow (38c); facing verification in overflow frames (19); activation and the BLEND gate
(06, 22); the cap admission word and slot 8 (12).

## Findings recorded while writing

1. Decision 12 now freezes OVF-1 (writer finding C-M6); its configuration names `--debug-meshlet-capacity`, which does not exist:
   directive A11 replaces it by the F15 forced-overflow arguments.
2. Indexed overflow submission order is (class range, bucket, slot), not back to front (see 11); within 4 fragments per pixel it does not
   matter, beyond 4 it is the declared unsorted error.

## Round 1 changes

- OIT lane: M3 (OVF-1 adopted verbatim on the unlit rigs with its decision-12 control; the lit form is 14a–17's), M6 / N9 (the Transparency
  module encodes the ICB with its own table and viewport through `SceneRenderer::encodeIcb`), B1 / A2 (one state, culling off, for every
  class range), m9 (split from 13), M7 (`overflow-opaque` owned by 03), directive A11.
- Glass lane B2 / N7 (`transparency_vs` is 09b's; this ticket draws it).
- Dependencies (N17): blocked by 01, 02, 03, 04, 05, 09b, 10, 13a.

## Round 2 changes

- Directive R9 / OIT review M6: `oit-quads/order=sorted` meshlet == forced overflow is a gate (0 ULP) with a negative control, and its
  fallback is fixed now (transparent draws indexed every frame through a second always-enabled ICB; support id of 03).
- Directive R10 / OIT review m1: `encodeIcb` sets no winding and no cull mode (tracked depth / viewport helpers only); the encoder's
  winding is 09b's single set / restore.
- OIT review m9: the `/bg=1` meshlet == overflow precondition before OVF-1.
- Directive R5 / OIT review m3: 13b no longer blocks 14a (the lit OVF-1 gates move to the lit tickets that land later); 12 now lands
  after 13b and binds slot 8 (`TF_INDEXED_ADMITTED`) — this ticket leaves it unbound.
- Directives R7, R20: the indexed pipeline joins 09a's request list and 22's `transparencyReady()`; requested on a held BLEND edit.
- OIT review M5: this ticket's Blocked-by line (13a, 09b, 10, 05, 02, 03, 04, 01a, 01b) is the one the index copies; 08, 11, 12 are not
  blockers.
- Blocked by split into 01a / 01b (R6). Directive R19: every run is 04's capture command plus `--variant overflow` (`--debug-meshlets 1
  --debug-meshlets-corrupt count`, mesh path, `src/core/launch_options.cpp:1492-1497`), `--rt on`, `--force-family apple9`,
  `--debug-transparency-corrupt overflow-opaque` or a graph debug flag.

## Round 3 changes

- Directive S7 / OIT review M5: the "indexed draw in every frame" path is delivered unconditionally by this ticket as an owned contract —
  a second per-slot "Transparent ICB" in `GpuSceneBuffers`, a second "Draw build" dispatch with the gate forced to 1 (own container,
  draw-argument and counter buffers), executed by `encodeIcb`, selected by `TransparencyPasses::indexedEveryFrame` through 03's
  `--debug-transparency-indexed` or by a fallback; allocated only when selected (O7); gated here (0 ULP against the meshlet captures,
  orders, sorted pair) with a negative control; 09b and 15a cite it for their fallbacks. The R9 fallback now selects it.
- Directive S5 / OIT review M3: `--variant overflow` is 04's switch; this ticket adds only `ovf-pair`.
- OIT review m12 / directive S13: Blocks regenerated (15a and 20a added; 17, 24, 27, 38c removed: their Blocked-by lines do not name
  13b; 46 added). Blocked by adds 09a (request list) and 07 (`imageblockSampleLength`), both already transitive (no schedule change).
- OIT review m4 (02's slot equality): the indexed table's fragment slots are 0, 3, 4, 5, 17–27 (16 is resolve-only).
