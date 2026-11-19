# 13b: Indexed overflow, part b: the Transparency pass draws transparent instances indexed (OVF-1)
Roadmap: F16.1   Blocked by: 13a — the opaque overflow passes must leave transparent instances out; 09b — `transparency_vs`, `transparency_unlit_fs` and `shaders/oit_rows.h`; 10 — the overflow counters OIT-3 reads on the indexed path; 05 — the blending-array reference; 02 — the "Transparency indexed arguments" table; 03, 04 — options, rigs, runner; 01 — lock, base references, band tool   Blocks: 14a (the lit fragment reuses this indexed draw and table), 17, 19, 22 (deferred indexed draws), 24, 27, 38c (decal overflow follows the pattern), 45
Status: ready (round 1 corrected) — split from ticket 13 (review m9). Nothing written yet. One agent-day.

Objective: in a frame where either candidate list overflowed, the Transparency pass draws the transparent instances through the F5 ICB
with `transparency_vs` (which keeps only transparent instances) and 09b's fragment, encoding the draw itself with its own argument table
and ONE render state (culling off; directive A2, N9); the forced-overflow capture of the unlit OIT rigs equals the meshlet capture (OVF-1,
0 ULP) and meets OIT-1…4 on the indexed path.

Contracts touched:
- `src/platform/metal/scene_renderer.{h,cpp}`: new entry `void encodeIcb(MTL4::RenderCommandEncoder* enc, MTL::RenderPipelineState*
  pipeline, MTL::DepthStencilState* depth, MTL4::ArgumentTable* table, MTL::Viewport viewport) const` (review M6, directive N9): the GPU-driven
  branch of `encodeForward` (`:641-722`; ranges loop `:676-697`) without its own table (`arguments_`, `:651`) and viewport (`:652`): it
  binds the caller's table for Vertex|Fragment and the caller's viewport, sets ONE state — winding counter-clockwise, `CullModeNone` (no
  per-class states: back faces of single-sided materials are discarded by 09b's fragment, review B1) — executes the three class ranges of
  `store_->classRanges()` in order (one `executeCommandsInBuffer` per non-empty range; never an indirect execution range; never inside a
  render encoder resumed in another command buffer: the pass is standalone and never split), and restores Metal's defaults (winding
  clockwise; cull none) at the end. `encodeOverlay` is unchanged (its table cannot carry the Transparency bindings: review M6).
- `src/platform/metal/transparency_passes.cpp`: after the meshlet draw (09b) and before the resolve, `scene_.encodeIcb(enc, indexed,
  greaterEqualNoWrite, indexedTable, activeRegionViewport)`; `indexedTable` = ticket 02's "Transparency indexed arguments": vertex slots
  0–7 as the forward pass binds them (the ICB inherits buffers, `src/platform/metal/gpu_scene_buffers.cpp:123`; `visible` at 6), slot 8
  `TF_INDEXED_ADMITTED` once ticket 12 has landed (unbound before: `transparency_vs` reads it only behind 12's code), fragment slots 0, 3,
  4, 5, 16–27 and textures 1–9 identical to the meshlet table. The ICB commands are reset unless the gate is set
  (`shaders/gpu_scene.metal:185-197`), so normal frames execute empty commands (precedent: "Visibility overflow fallback" runs every frame).
- Pipeline descriptor: kind `Render`, `{transparency_vs, transparency_unlit_fs}` (09b), `indirectCommandBuffers = true`, `output(0,
  RGBA16Float)`, `c28:u=9` (`TRANSPARENCY_BLEND | TRANSPARENCY_FRAGMENT`, N6), `imageblockSampleLength 56` (ticket 07), final-only,
  requested as `loading` at scene load when the scene declares a blended material (prewarm, directive N20; run-time edits wait for it, 22); a frame whose indexed pipeline is not final
  skips the indexed draw (counted by 22).
- Graph additions to "Transparency": `scene_.declareDrawReads(b)` (`scene_renderer.h:104`: ICB and indirect arguments at the **Vertex**
  stage — the F5 rule; the meshlet arguments stay at Object|Mesh), `b.read(poses, …)` not needed (no motion output). Consumer Vertex of
  compute-written ICB / arguments: a queue barrier at Vertex (legal, F5-S5).
- Parameters: `GPUTransparencyParams::flags` bit `TRANSPARENCY_PARAM_INDEXED` (ticket 02) set on frames whose gate the CPU reads late —
  informational only (the GPU gate decides).
- `tools/f16_check.py` (ticket 04): the switch `--variant overflow` (refused until this ticket) is enabled: it appends `--debug-meshlets 1
  --debug-meshlets-corrupt count` (directive A11) and accepts exit code 1 with the self-check reason "overflow" only
  (`tools/f15_transport_overflow_check.sh:20-21`); evaluation kind `ovf-pair` (meshlet vs overflow capture of the same rig and binary).
- Targeted archive update: 1 descriptor (the transparent indexed pipeline).
- Consumers: 14a (`transparency_lit_fs` on the same indexed draw and table: the lit OVF-1 form is 14a's), 17 (FOG-1 rerun on the indexed
  path), 19 (facing in overflow frames), 22 (deferred count), 24 / 27 (raster transport on the indexed path), 38c (pattern).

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
- [ ] OVF-1 forced overflow = meshlet — capture with the forced indexed path vs the meshlet capture, same rig: unlit blended rigs: 0 ULP
      (same fragment function, same rows, same order for tied sort keys); keys `oit-planes-1…4`, `oit-occluded` (rows not exceeded:
      order independent, so the ICB order (class, bucket, slot) cannot change the image) — negative control: blended instances left in the
      opaque overflow passes (`--debug-transparency-corrupt overflow-opaque`, ticket 13a: must differ; every plane of these rigs has alpha
      < 1 — 0.25 to 0.75 — so an opaque draw changes every covered pixel and the control can fail, the intent of directive N22). The lit form (mean abs <= 2e-3) is
      gated by 14a–17 on their rigs.
- [ ] OIT-1 rows not exceeded on the `--variant overflow` captures of `oit-planes-1…4`, `oit-occluded`: p99 <= 0.3 %, max <= 0.5 % — negative
      control: reference composited in submission order on `-2`, `-3`, `-4`, `oit-occluded`; `not-premultiplied` on `oit-planes-1` (as 09b).
- [ ] OIT-2 order independence on the 7 overflow captures of `oit-planes-4`: 0 ULP between any two — negative control: `oit-planes-4/dup=1`.
- [ ] OIT-3 overflow counted on `oit-quads --variant overflow`: engine count == reference count (exact) — control `rows-minus-one`.
- [ ] OIT-4 background weight on `oit-absorbers --variant overflow`: max <= 0.5 % — control `absorber-skipped`.
Ticket acceptance:
- [ ] `oit-quads` (beyond K: ICB order vs back-to-front order): `e` against the reference reported; OIT-5 does not apply to overflow frames
      (not sorted; declared, support id `indexed_overflow_frames_not_sorted_back_to_front`, ticket 03).
- [ ] `fallbackDraws == 0`, API + shader validation 0 messages on `oit-planes-4 --variant overflow`; 0 GPU allocations in measured frames.
- [ ] Normal frames: the empty ICB execution in the Transparency pass costs < 0.01 ms on `oit-planes-4` (measured, reported).

Feasibility: `transparency_vs` is `forward_vs`'s body, and `meshlet_mesh` (twin of `transparency_mesh`) shares those vertex maths
(`shaders/meshlet.metal:491-494`: "The vertex maths are forward_vs's"; `position` is `[[invariant]]`), so coverage and depth are identical;
the fragment and the rows are the same functions; within 4 fragments per pixel the image does not depend on the submission order (OIT-2,
F16-S2). Hence OVF-1's 0 ULP on the rows-not-exceeded rigs.
Identity: scenes without blended materials: 0 px (`visual_check` 8 benches + graph flags, F13/F14 corpus, `f15_check`, the three F15
overflow scripts), descriptors byte-identical; in-feature: OVF-1 and OIT-2 0 ULP on the overflow path.
Determinism: bit-reproducible; overflow frames are submitted in ICB order (class range, bucket, slot), not back to front (declared).
Cost: normal frames: one empty ICB execution (3 `executeCommandsInBuffer`, commands reset); overflow frames: every visible instance's
vertices run once more in the Transparency pass (rare, F5 overflow only). D2 band not required: the pass is absent on Sponza and no Sponza
shader changes (`PIPELINES` counts equal the base, `tools/f16_exact.sh` byte-identical).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I tools/f16_check.py
--run --expect green --variant overflow --only oit-planes-1 --only oit-planes-2 --only oit-planes-3 --only oit-planes-4 --only oit-occluded
--only oit-planes-4@orders --only oit-quads@count --only oit-absorbers --only oit-quads --out build/f16-check/t13b` (≈3 min GPU; lock and
`--pipeline-sync` by the runner); the same set without `--variant` for the pairs (≈2 min); the OVF-1 control rerun with
`--extra=--debug-transparency-corrupt --extra=overflow-opaque` (≈30 s); `--family apple9` rerun of `oit-planes-4`; harvest + targeted
archive update, `archive_check`, `hitch_check`, `variant_check` (≈15 min); `visual_check` ×4 (plain and `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min); battery pause between blocks.
Timebox and fallback: one day. If OVF-1's 0 ULP fails on a rows-not-exceeded rig, the differing pixels are localised (coverage, depth or
order) and reported to the owner; the threshold is frozen and is not changed.
Out of this ticket: the opaque skip (13a); lit indexed fragments (14a serves `transparency_lit_fs` through this draw); `_vc` twins (14b);
decal overflow (38c); facing verification in overflow frames (19); activation counting (22); the cap admission word (12).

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
