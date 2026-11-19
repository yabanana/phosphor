# 13: Indexed overflow fallback for blended instances
Roadmap: F16.1   Blocked by: 09b — the transparent fragment and `shaders/oit_rows.h` that the indexed draw reuses; 08 — the joint overflow gate; 02 — `MAX_FUNCTION_CONSTANTS` 12 (the overflow pipelines carry up to 11 constants with `TRANSPARENCY`)   Blocks: 19 (classes in overflow frames), 22 (deferred indexed draws), 38c (decal overflow follows the same pattern), 45
Status: ready after 09b — nothing written yet.

Objective: in a frame where either candidate list overflowed (joint gate of 08), the three opaque indexed-overflow passes skip blended
instances in their vertex stage and the Transparency pass draws them through the same F5 ICB with a vertex stage that keeps only blended
instances; the forced-overflow capture of the OIT rigs meets the same OIT gates as the meshlet capture and, within 4 fragments per
pixel, equals it.

Contracts touched:
- Opaque skip, behind `kTransparency & TRANSPARENCY_BLEND` (undefined ⇒ 0 ⇒ code absent, `shaders/variants.def:22-26`):
  - `shaders/forward_surface.inc:23-66` `forward_surface_vs` (and its `_vc` twin, same text under `SFV_VC`): new parameter `const device
    GPUMaterial* materials [[buffer(3)]]` (already bound for both stages by `SceneRenderer::encodeForward`,
    `src/platform/metal/scene_renderer.cpp:651`); `if (kTransparency & TRANSPARENCY_BLEND && (materials[gi.materialIndex].flags &
    MATERIAL_FLAG_BLEND)) out.position = float4(2, 2, 2, 1);` — every vertex of the instance outside the clip volume: the triangles are
    rejected before rasterisation.
  - `shaders/forward_plain.inc:18-49` `forward_vs` (and `_vc`): the same two lines.
  - Pipelines that run them in overflow frames: "Visibility overflow fallback" (`src/platform/metal/visibility_renderer.cpp:615-633`,
    served by `features_.serve(…)` at `:254`, unlit `forward_vs`/`forward_surface_fs` or lit `forward_surface_vs`/`forward_surface_lit_fs`),
    "Indexed overflow receiver prepass" (`src/platform/metal/shadow_passes.cpp:594-597`, `receiverDesc` `:39-44`), "Indexed overflow
    material receivers" (`src/platform/metal/direct_lighting_passes.cpp:258`, `receiverDesc` `:67-70`). Each requests its descriptor with
    `c28:u=1` while the transparent list is enabled (08's condition) and serves it only when final; until then the frame's overflow
    passes keep the base pipeline (blended drawn opaque in an overflow frame: counted as deferred, ticket 22).
- Transparent indexed draw:
  - `shaders/transparency.metal`: `vertex VertexOut transparency_vs(…)` = `forward_vs`'s body and bindings (`forward_plain.inc:18-49`:
    frame 0, vertices 1, instances 2, materials 3, visible 6) with the inverse test (non-blended instance → `float4(2, 2, 2, 1)`);
    `VertexOut` is member for member the struct of `meshlet.metal:451-459` (= `forward_vs`'s `PLN_OUT` without colour), so 09b's
    `transparency_unlit_fs` (and 14's `transparency_lit_fs`) serve both paths unchanged. The `_vc` twin arrives with 14b (registered in
    `src/pipeline/forward_variants.cpp:136-160` `applyVertexColorTwins`, list `:143-146`).
  - `src/platform/metal/transparency_passes.cpp`: after the three meshlet draws (09b) and before the resolve,
    `scene_.encodeOverlay(enc, indexedHandle, true, greaterEqualNoWrite)` (`scene_renderer.cpp:637-639` → `encodeForward` `:641-722`, defaults restored at `:721`:
    per-class F5 cull states, one `executeCommandsInBuffer` per class range, defaults restored at the end). The ICB commands are reset
    unless the gate is set (`shaders/gpu_scene.metal:185-197`), so normal frames execute empty commands (the precedent: "Visibility
    overflow fallback" runs every frame). Never inside a render encoder resumed in another command buffer (the pass is standalone and
    never split: CLAUDE.md, GPU scene rules); no indirect execution range.
  - Pipeline descriptor: kind `Render`, `{transparency_vs, transparency_unlit_fs}`, `indirectCommandBuffers = true`,
    `output(0, RGBA16Float)`, `c28:u=1`, `imageblockSampleLength 56` (ticket 07), final-only.
  - Graph additions to "Transparency": `scene_.declareDrawReads(b)` (ICB, indirect arguments at the **Vertex** stage — F5 rule; the
    meshlet arguments stay at Object|Mesh), `b.read(poses, …)` is not needed (no motion output). Consumer Vertex of compute-written
    ICB/arguments: a queue barrier at Vertex (legal, F5-S5).
- Parameters: `GPUTransparencyParams::flags` bit `TRANSPARENCY_PARAM_INDEXED` (ticket 02) is set on frames whose gate the CPU sees
  late — informational only (the GPU gate decides); report `transparency.deferred_draws_total` unchanged here.
- Pipeline constant count: the lit overflow fragment pipeline carries 3 axes + salt + 22 + 23 + 25 + 26 + 27 + 28 (+ 29 with decals) ≤
  11 — the limit of 12 of ticket 02.
- Targeted archive update: the `c28` variants of the three overflow pipelines per fixture (4–6 descriptors: unlit and lit fallback,
  receiver prepass, DI receivers; `_vc` with 14b) + 1 transparent indexed descriptor.
- `tools/f16_check.py` (ticket 04): the switch `--variant overflow` (refused until this ticket) appends `--debug-meshlets 1
  --debug-meshlets-corrupt count` and accepts exit code 1 with the self-check reason "overflow" only (the F15 scripts' rule,
  `tools/f15_transport_overflow_check.sh:20-21`).

F16 path matrix:
- meshlet: unchanged (normal frames: empty ICB execution). indexed overflow: this ticket — gates below with `--variant overflow`.
- forced Apple9: `oit-planes-4 --variant overflow` with `--force-family apple9 --pipeline-sync`, OIT-1.
- `--rt on/off`: OIT rigs at `--rt off`; one lit-path run (`--shadows rt --rt on`) of `oit-planes-4 --variant overflow` checks that the
  receiver prepass skip keeps the RT receivers opaque-only (report RT counters equal the meshlet run's).
- reconstruction: native = gates; MetalFX temporal: N/A until 20 (reactive); MetalFX denoised: N/A until 21.
- fog/atmosphere/clouds: N/A until 17 (17 reruns FOG-1 with `--variant overflow`).
- mirrored instances: N/A here (19 runs `cull-classes --variant overflow`; the ICB states are F5's per class).
- runtime activation: 22 (`activation-toggle` with forced overflow). partial render: 12 (one N with overflow).
- async-compute and graph-transients: `oit-planes-4 --variant overflow` with each flag == plain overflow capture, 0 ULP.
- scenes without the feature: the overflow pipelines without `c28` are unchanged (descriptors byte-identical); `tools/f15_*_overflow_check.sh`
  (three scripts) still PASS, unchanged numbers.

Fixtures: ticket 04's rigs `oit-planes-1…4`, `oit-occluded`, `oit-planes-4/order=0…6`, `oit-quads`, `oit-quads/order=sorted`,
`oit-absorbers`, each with `--variant overflow` (1280×720, 8 frames, frame 7, seed 1, `--pipeline-sync`; every frame overflows because
`count` sets the capacity to 0, `mesh_renderer.cpp:340-342`); comparison pairs (meshlet, overflow) of the same rig and binary, the
pattern of `tools/f15_transport_overflow_check.sh`.

Reference: ticket 05's blending-array reference (same as the meshlet path) and the meshlet capture of the same rig.

Gates (decision 12 ids applied on the indexed path; frozen thresholds, copied verbatim):
- [ ] OIT-1 rows not exceeded on `--variant overflow` captures: p99 <= 0.3 %, max <= 0.5 % — negative control: reference composited in
      submission order.
- [ ] OIT-2 order independence on the 7 overflow captures: 0 ULP between any two — negative control: `oit-planes-4/dup=1`.
- [ ] OIT-3 overflow counted on `oit-quads --variant overflow`: engine count == reference count (exact) — control `rows-minus-one`.
- [ ] OIT-4 background weight on `oit-absorbers --variant overflow`: max <= 0.5 % — control `absorber-skipped`.
Ticket acceptance:
- [ ] Meshlet vs forced-overflow capture of `oit-planes-1…4` and `oit-occluded`: max abs difference **reported** (expected 0: the vertex
      maths are the mesh stage's, `meshlet.metal:504-511`, and the image is order independent within K); `oit-quads` (beyond K, ICB order
      vs back-to-front order): `e` against the reference reported (OIT-5 does not apply: the stream is not sorted; declared).
- [ ] Skip control: with the opaque skip disabled (`--debug-transparency-corrupt overflow-opaque`, Proposed additions) the overflow capture
      of `oit-planes-4` must fail OIT-1 (the planes are drawn opaque and occlude the backdrop).
- [ ] `fallbackDraws == 0`, API + shader validation 0 messages on `oit-planes-4 --variant overflow`; `tools/f15_lobe_guide_overflow_check.sh`,
      `f15_subsurface_overflow_check.sh`, `f15_transport_overflow_check.sh` PASS (no blended material: base pipelines).

Feasibility: the ICB already draws every visible instance in overflow frames; a vertex-stage reject is two loads and a compare per vertex
(materials are bound for the vertex stage by `encodeForward`); the transparent indexed fragment is 09b's, whose gates hold on the meshlet
path; `forward_vs` and `meshlet_mesh` share the vertex maths, so coverage and depth are identical.
Identity: scenes without blended materials: 0 px (`visual_check` 8 benches + graph flags, F13/F14 corpus, `f15_check`, the three F15
overflow scripts), descriptors byte-identical; in-feature: OIT-2 0 ULP across orders on the overflow path.
Determinism: bit-reproducible; overflow frames are submitted in ICB order (bucket, slot), not back to front (declared: support table
entry `alphaBlend`, finding 11-3).
Cost: normal frames: one empty ICB execution in the Transparency pass (3 `executeCommandsInBuffer`, commands reset) — measured on
`oit-planes-4` (expected < 0.01 ms); overflow frames: every visible instance's vertices run twice more (rare, F5 overflow only). D2: the
skip is compiled out without `TRANSPARENCY`; A/B/A once because `forward_surface.inc` and `forward_plain.inc` changed (metallib change).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I
tools/f16_check.py --run --expect green --variant overflow --only oit-planes-1 --only oit-planes-2 --only oit-planes-3 --only
oit-planes-4 --only oit-occluded --only oit-planes-4@orders --only oit-quads@count --only oit-absorbers --out build/f16-check/t13` (≈3 min
GPU; lock and `--pipeline-sync` by the runner); the same set without `--variant` for the pairs (≈2 min); the three F15 overflow scripts
through `python3 tools/gpu_lock.py zsh tools/f15_<name>_overflow_check.sh build/release/phosphor build/f15-ovf/t13-<name>` (≈3 min);
harvest + targeted archive update, `archive_check`, `hitch_check`, `variant_check` (≈15 min); `visual_check` ×3 (≈9 min); D2 band (≈12
min, quiet, AC); battery pause between blocks.
Timebox and fallback: one day. If the vertex-stage reject interacts with the receiver passes' depth (`Preserve` depth written by the
prepass), the skip moves to a `discard_fragment()` at the top of the three receiver fragments (declared cost: blended fragments are
rasterised and discarded in overflow frames).
Out of this ticket: lit indexed fragments (14 serves `transparency_lit_fs` here unchanged), `_vc` twins (14b), decal overflow (38c),
cull-class verification in overflow frames (19), activation (22).

## Findings recorded while writing

1. Spec: "when either candidate list overflows, the opaque overflow fallback skips blended instances (vertex stage)" — there are three
   opaque overflow passes, not one (visibility fallback, shadow receiver prepass, DI receivers), all on the same ICB; all three need the
   skip or blended surfaces become shadow receivers and DI receivers in overflow frames.
2. Decision 12 has no gate for "the forced-overflow image equals the meshlet image" (spec, "(gate)"); DEC-6 is decals only. This ticket
   applies OIT-1…4 to the indexed path and reports the pairwise difference.
3. Indexed overflow submission order is (bucket, slot) — not back to front (see 11).

## Proposed additions (for the planner)

- "OVF-1 transparent overflow equality": meshlet vs `--variant overflow` capture of the OIT rigs with rows not exceeded, max abs <= 0
  (0 ULP) or the F15 bound mean |d| <= 2e-3 (`tools/f15_transport_overflow_check.sh:7`) — owner choice; negative control: skip disabled.
- `--debug-transparency-corrupt overflow-opaque` (ticket 03's value list): disables the opaque skip.
- A forced overflow of the transparent list alone (`--debug-meshlets-corrupt tcount`), so that the transparent half of the joint gate
  has its own negative control.
