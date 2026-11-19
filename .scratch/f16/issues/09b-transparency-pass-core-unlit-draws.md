# 09b: Transparency pass core (part b): transparent meshlet draws, row insertion, unlit blended surfaces (OIT-1, OIT-2)
Roadmap: F16.1   Blocked by: 09a — the pass, the clear, the resolve and the composite; 08 — the transparent list, ranges and arguments; 05 — the blending-array reference of OIT-1/OIT-2   Blocks: 10, 11, 12, 13, 14, 17, 19, 22, 24, 33
Status: ready after 09a. Second half of ticket 09 (split: 09a + 09b, about one agent-day each).

Objective: the "Transparency" pass draws the transparent candidate list with one indirect mesh draw per cull class through a new object
stage that tests every meshlet once (frustum, cone, final Hi-Z), the mesh stage `meshlet_mesh`, and the fragment `transparency_unlit_fs`
that inserts `(a·C, 1 − a, z)` into the blending array in depth order (merging the two farthest rows beyond 4); unlit blended surfaces
then meet OIT-1 and OIT-2 against ticket 05's reference.

Contracts touched:
- New shared MSL header `shaders/oit_rows.h` (used by 09b, 13, 14, 33): `void oitInsert(thread OitBlendingArray& ib, half3 premul, half
  transmittance, float z)` — ordered insertion front to back by z (reverse-Z: larger is nearer), a fragment whose z equals a stored
  row's goes **in front** of it (decision 02 answer 1, R57); when the 4 rows are full the two farthest of the 5 merge: colour `A_i +
  A_{i+1}·T_i`, transmittance `T_i·T_{i+1}`, depth of the nearer (spec "Blending array"); `float z` comparisons, all loops bounded by
  `OIT_ROWS`; `#pragma clang fp contract(off)` (the S2 header does the same, `bench/f16_spike/shaders/s23_mlab.h:19`). The merge lands
  here because the pass is wrong without it; ticket 10 adds the overflow mark and verifies the merge (OIT-3…5).
- `shaders/transparency.metal`: `fragment OitOut transparency_unlit_fs(VertexOut in [[stage_in]], OitBlendingArray ib [[imageblock_data]],
  constant FrameConstants& frame [[buffer(0)]], const device GPUMaterial* materials [[buffer(3)]], const device TextureHandle* textures
  [[buffer(5)]])` with `struct OitOut { OitBlendingArray ib [[imageblock_data]]; }` (MSL §5.6.3.2, research `apple-tile-memory.md` §2.4);
  `VertexOut` declared member for member as `shaders/meshlet.metal:451-459`. Coverage `a = saturate(m.baseColor[3] · baseTex.a)`; `a ==
  0` → `discard_fragment()` (rows unchanged, measured F16-S2); colour = the emission term of `shadeSurface` for an unlit material,
  `m.emissive · emissiveTex.rgb` (`shaders/material_shading.h:1290-1297`; `lowerUnlit` moved the base colour there,
  `src/renderer/material_description.cpp:51-79`), raster derivatives for the two texture samples; `z = in.position.z`. No texture
  transform, no COLOR_0 twin, no lighting: those arrive with 14a/14b, which replace this fragment by `transparency_lit_fs`. Interim
  (declared): a **lit** blended material is drawn with its emission only until 14a.
- `shaders/meshlet.metal`: `meshletObject` (`:316-406`) gains `Pass == 3u` (transparent): frustum, cone (not class None), size, and —
  when `MESHLET_CULL_OCCLUSION` is set — the occlusion test of phase B against the **final** pyramid under the current view (`:353-354`
  logic, texture = "Hi-Z history" after "Hi-Z final"); no B flags, no decisions, no counters (`Pass != 2u` guards become `Pass < 2u`).
  New entry `[[object]] void transparency_object(…)` with the slots of `meshlet_object` (`:408-419`). Instances 0–2 compile unchanged.
- `src/platform/metal/transparency_passes.cpp` (09a's module): per class c in 0..2 the F5 state (`mesh_renderer.cpp:722-727`: winding
  CCW; Back → `CullModeBack`, BackMirrored → `CullModeFront`, None → `CullModeNone`), a draw table on the `MR_*` layout
  (`src/renderer/meshlet_layout.h:106-118`: `MR_LIST` = transparent candidates, `MR_RANGE` = `tRanges + c`, `MR_PARAMS` = the frame's cull
  parameters, `MR_TEX_HIZ` = the history pyramid), `drawMeshThreadgroups(tArgs + c·3·4, (32,1,1), (128,1,1))` (`:736`); the encoder is
  left at Metal's defaults afterwards (`:751`). Order inside the encoder: tile clear (09a) → three draws → resolve (09a). Depth state
  GreaterEqual / no write: the existing pattern `direct_lighting_passes.cpp:79`. A draw whose pipeline is not final is skipped
  (decision 11; counting the deferred draws is 22's).
- Graph additions to "Transparency" (09a): `b.read(scene_.dataRef(), ShaderRead, StageObject | StageMesh | StageFragment)`,
  `b.read(mesh_.frameListsRef(), IndirectArgs, StageObject | StageMesh)` (mesh arguments and object-stage reads of compute data at
  Object|Mesh, never Vertex — F6 rule), `b.read(<Hi-Z history ref>, ShaderRead, StageObject)` — a new getter `MeshRenderer::hizFinalRef()`
  returning `hizHistoryRef_` after "Hi-Z final" (`mesh_renderer.cpp:564-575`; invalid without two-phase culling → no read, no occlusion
  flag). All producers are compute passes earlier in the frame: queue barriers, consumer stages Object/Mesh/Fragment (legal).
- Pipeline descriptor: kind `Mesh`, `{transparency_object, meshlet_mesh, transparency_unlit_fs}`, limits as the visibility mesh
  pipelines (`MeshRenderer::visibilityRasterDesc`, `mesh_renderer.cpp:78-86`), `output(0, RGBA16Float)`, `c28:u=1`,
  `imageblockSampleLength 56`, final-only. Targeted archive update: 1 descriptor (filter `--constant 28`).
- Consumers: 10 (mark, counters), 11 (order of the list), 13 (indexed twin of the fragment through `oit_rows.h`), 14 (lit fragment), 19
  (per-class verification), 33 (particles insert with the same function).

F16 path matrix:
- meshlet: OIT-1 and OIT-2 below. indexed overflow: N/A here — forced overflow draws blended instances opaque until 13 (declared).
- forced Apple9: OIT-1 on `oit-planes-4` and OIT-2 on its 7 orders with `--force-family apple9 --pipeline-sync`, same thresholds.
- `--rt on/off`: gates at `--rt off`; `oit-planes-4` rerun with `--rt on`: 0 ULP against the `--rt off` capture (no RT consumer yet).
- reconstruction: native = gates; MetalFX temporal (RGBA16F HDR, no lighting flag): `oit-planes-4` captured, reported, not gated (the
  reactive mask is 20); MetalFX denoised: N/A until 21.
- fog/atmosphere/clouds: N/A — transparent fragments carry no fog until 17 (interim: composited over the fogged opaque image).
- mirrored instances: N/A — rigs are double sided (class None); 19 owns the classes.
- runtime activation: N/A (22). partial render: N/A (12).
- async-compute and graph-transients: `oit-planes-4` with each flag == plain capture, 0 ULP.
- scenes without the feature: unchanged from 09a (pass absent, 0 px, descriptors byte-identical).

Fixtures (ticket 04, frozen): `oit-planes-1…4`, `oit-occluded` (OIT-1); `oit-planes-4/order=0…6` (OIT-2, planes share the centre C so
the 7 creation orders are 7 submission orders) and `oit-planes-4/dup=1`; backgrounds `oit-backdrop` and `oit-occluded/bg=1`; 1280×720,
8 frames, capture frame 7, seed 1, camera (0, 1, 5) → (0, 1, 0), every colour/alpha of ticket 04's plane table, `--pipeline-sync`.
Skewed-cost ordering fixture (decision 02 answer 2): `oit-planes-4` with `--debug-oit-skew 2000` (2000 dummy iterations in the
fragments of even slots; Proposed additions).

Reference: `tools/f16_reference.py blend` (ticket 05), float64, exact sorted composite over the engine's opaque capture, tie band 1e-5
relative, edge guard 1/64 px, deterministic (no noise); independently validated by ticket 05's `alpha-one` check.

Gates (decision 12, frozen 2026-11-18; copied verbatim):
- [ ] OIT-1 rows not exceeded — `e` over pixels with 1..K fragments, depth-tie band excluded (two reference depths closer than 1e-5
      relative): p99 <= 0.3 %, max <= 0.5 %; on `oit-planes-1`, `-2`, `-3`, `-4`, `oit-occluded` — negative control: reference composited
      in submission order (must exceed max); expected for `oit-planes-4` (S2 control: up to 0.47 absolute) far above 0.5 %.
- [ ] OIT-2 order independence — captures of 7 submission orders (forward, reversed, 5 seeded shuffles), rows not exceeded: 0 ULP
      between any two — negative control: one fragment drawn twice in one of the orders (`oit-planes-4/dup=1`, must differ).
Ticket acceptance:
- [ ] Skewed-cost fixture == plain capture, 0 ULP (the GPU ordering guarantee as the engine relies on it; S2 measured it bit-identical).
- [ ] `--debug-meshlets 1` stays green on the OIT rigs (the object stage writes no B flags and no counters).
- [ ] API + shader validation on `oit-planes-4` and `oit-quads`: 0 messages; `fallbackDraws == 0`; 0 GPU allocations in measured frames.
- [ ] `oit-quads` (overflow) captured and its `e` reported against the reference (not gated here: OIT-5 is 10's).

Feasibility: F16-S2 (512², HDR colours in [0, 4], K = 4, `half4 + float` rows): max abs error 0.0012–0.0022 against the sorted CPU
reference with 1..4 interpenetrating planes, the half-float floor of the test target being 9.8e-4; relative rounding 2^-11 = 0.049 % per
row, at most 0.2 % over four rows (decision 12 feasibility) < 0.3 % p99 / 0.5 % max; 7 orders bit-identical; depth test against the
opaque depth rejects occluded fragments before the rows (S2 case e).
Identity: scenes without blended materials unchanged (0 px, descriptors byte-identical, D2 band); OIT-2 is the in-feature identity
(0 ULP across orders, fast resolve module: the rigs' unlit materials carry the SpecularIor feature bit after `lowerUnlit` — the pass's
own pipelines take no feature constant, so the module rule does not apply to them).
Determinism: bit-reproducible with the same scene, camera and seed; image independent of submission order up to 4 fragments per pixel.
Cost: F16-S3 at 1080p, 32×16, RGBA16F: +0.022 ms per full-screen layer of row insertion (`P1`…`P8`: 0.066 → 0.218 ms); object stage per
transparent meshlet as the opaque phase A. Budget (decision 13): part of "present, negligible coverage" <= 0.40 ms (22's `tiny-quad`) and
of the lit layer budget (14). D2 band: Sponza has no blended material (pass absent); A/B/A once because `meshlet.metal` changed.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I
tools/f16_check.py --run --expect green --only oit-planes-1 --only oit-planes-2 --only oit-planes-3 --only oit-planes-4 --only
oit-occluded --only oit-planes-4@orders --out build/f16-check/t09b` (≈2 min GPU, lock and `--pipeline-sync` by the runner; OIT-1 and
OIT-2 keys turn green, all others stay pending); `--family apple9` rerun (≈2 min); `--validate` (≈4 min); skew fixture: two captures via
the runner's `--extra=--debug-oit-skew --extra=2000` (≈20 s); harvest + targeted archive update, `archive_check`, `hitch_check`,
`variant_check build/release` (≈15 min); `visual_check` ×3 (≈9 min); D2 band (≈12 min, quiet, AC); battery pause between blocks.
Timebox and fallback: one day. If an explicit imageblock in a **mesh** pipeline's fragment misbehaves (S2/S3 used vertex pipelines
only), the pass draws blended instances through ticket 13's indexed path (ICB + vertex stage, the spikes' pipeline shape) in every frame,
declared with its cost; if that fails too, owner item A5 (weighted blended OIT for the pass, declared). No threshold changes.
Out of this ticket: overflow mark, counters, debug overflow view, OIT-3…5 (10); instance order (11); partial render (12); indexed overflow
(13); lighting (14–16); fog (17); cull-class verification (19); reactive mask (20); activation and deferred draws (22).

## Findings recorded while writing

1. Unlit rigs are feature scenes (SpecularIor bit set by `lowerUnlit`, `material_description.cpp:66-69` with the feature test at
   `:30-33`), so the opaque references of 05 run the exact resolve module when the module rule applies; OIT gates compare against
   ticket 05's analytic reference, not against another engine module, so they are unaffected — ticket 05's "fast module" statement is wrong.
2. Hi-Z history is a farthest-depth (min reverse-Z) 2×2 reduction (`shaders/hiz.metal:5-7`) and is all zero after an overflow frame's
   empty depth (`hizOccluded`, `src/renderer/meshlet_cull_math.h:253-255`, never true for a zero texel): the object-stage test stays
   conservative in every case; only the exact depth test rejects per pixel. The scene depth itself is the pass's depth attachment and is
   not sampled (undocumented, research §5.2): culling uses the Hi-Z only (answer to finding P-F1 for this consumer).

## Proposed additions (for the planner)

- `--debug-oit-skew N` (debug option, ticket 03's list): dummy iterations in the transparent fragments of even slots — decision 02
  names the skewed-cost fixture as the engine's ordering proof but no option or gate exists.
