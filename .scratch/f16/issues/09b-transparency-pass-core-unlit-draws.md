# 09b: Transparency pass core (part b): the transparent stream, the Transparency stages, row insertion, unlit blended surfaces (OIT-1, OIT-2)
Roadmap: F16.1   Blocked by: 09a — the pass, the clear, the resolve, the composite, `requestAll` and `passReady()`; 08 — the transparent list, range and arguments; 05 — the blending-array reference of OIT-1 / OIT-2; 02 — the Transparency argument tables (`transparency_bindings.h`) and `TRANSPARENCY_FRAGMENT`; 03 — `--debug-oit-skew`, `--debug-oit-order`; 04 — rigs and runner; 07 — the pipeline-descriptor field `imageblockSampleLength` and the cache's sample-length check (already reached through 09a); 01a — lock, band tool; 01b — base references (no edge to 13b: the fallback branch only, see Timebox; 13b depends on this ticket)   Blocks: 10, 11, 12, 13b, 14a, 14b, 18a, 18b, 19, 20a, 22, 24, 27, 33b, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device (wave 9, 2026-11-26: part A 4d2e8f1d + be7ae2d0, part B (brief 09b1) 2f40d229, runner side (brief 09c) 29147b27; residues W5-R2, W9-R2, W9-R3): doctests, MSL syntax and CPU gates green; reviews of both parts done (part B: two test gaps open); no box is ticked — OIT-1 / OIT-2, the mesh-path imageblock, the raster-order gate, readiness and the identity battery wait for the final battery; the pre-09b build is the local branch f16-battery/pre-09b. Planning status before writing: ready (round 3 corrected) — nothing written yet. Second half of ticket 09 (split: 09a + 09b, about one agent-day each). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 18.1 OIT-1 12 / 12 keys met (14 / 14 controls fail the gate), OIT-2 2 / 2 (2 / 2), 7 submission orders 0 ULP and the `dup=1` control differs, 0 exact-tie pixels on `oit-planes-1`-`4`; 18.09b.a1 PASS (declared 56, reported 56); 18.09b1 19 / 19 steps PASS (pass present, `deferred_draws 0`, `--rt on` / async / transients captures equal the plain one, `--debug-meshlets 1` valid, skew 2000 capture equals the plain one at 0 ULP, `oit-quads` e reported); 22.1 API + shader validation PASS; PARTIAL: the nested-struct skew control (26.09b1.d3) was not run and is not covered at engine level, and the R10 redundant-state control (26.09b1.e2) is covered by a doctest pin only

Orchestrator note (2026-11-25, after the merges of 09a 3cbc05bb and 13a a2cc7557; binding for this ticket's brief): 08 and 09a are STAGED: `transparentListRuns(facts, debugMeshlets)` (`src/renderer/transparent_list.cpp`) lets the transparent list run only with `--debug-meshlets > 0`, and 09a's `present()` requires `MeshRenderer::transparentListEnabled()`, so the Transparency pass exists only where the list runs. This ticket deletes the `debugMeshlets > 0` operand of `transparentListRuns` in the commit that draws the list (the pass then appears on product frames with it) and lists the staging doctests (08's T10, 09a's presence cases) in its `allow_test_change`. 09a sets no depth-stencil state (its R5): this ticket decides whether to restore Always before the resolve. Hooks left by 09a: `addTransparencyPasses`, the marked comment in `TransparencyPasses::encodeRaster`, `transparencyRequestList()`. On a product OVERFLOW frame after this ticket and before 13b: the joint gate zeroes the transparent list, so this ticket draws nothing there and the F5 ICB fallback draws the blended instances opaque as today (13a's skip is still staged) — state it in the brief; do not unstage 13a here.

Objective: the "Transparency" pass draws the transparent candidate list as **one indirect mesh draw with culling off** (spec "One
transparent draw stream", directive A2) through a new object stage that tests every meshlet once (frustum, cone for single-sided
materials, final Hi-Z), the new mesh stage `transparency_mesh` and the fragment `transparency_unlit_fs`, which discards back faces of
single-sided materials (the F5 mirrored rule decides the back face) and inserts `(a·C, 1 − a, z)` into the blending array in depth order
(merging the two farthest rows beyond 4); unlit blended surfaces then meet OIT-1 and OIT-2 against ticket 05's reference. The ticket also
owns the indexed twin `transparency_vs` (directive N7), first drawn by 13b.

Contracts touched:
- New shared MSL header `shaders/oit_rows.h` (used by 09b, 13b, 14a, 26, 33b): `void oitInsert(thread OitBlendingArray& ib, half3
  premul, half transmittance, float z)` — ordered insertion front to back by z (reverse-Z: larger is nearer), a fragment whose z equals a
  stored row's goes **in front** of it (decision 02 answer 1, R57); when the 4 rows are full the two farthest of the 5 merge: colour `A_i +
  A_{i+1}·T_i`, transmittance `T_i·T_{i+1}`, depth of the nearer (spec "Blending array"). **Written on the eight named members `c0..c3`,
  `z0..z3` (decision 01, review M1)**: the insertion is an unrolled compare-and-shift over four rows (no array indexing, no loop over a
  member array); `float z` comparisons; `#pragma clang fp contract(off)` (as the S2 header, `bench/f16_spike/shaders/s23_mlab.h:19`). The
  merge lands here because the pass is wrong without it; ticket 10 adds the overflow mark and verifies the merge (OIT-3…5). A portable C++
  twin (`src/renderer/oit_rows_ref.h`, scalar floats, the same unrolled order) is doctested (equal-depth rule, merge formula) and serves
  10's doctest.
- `shaders/transparency.metal`:
  - Stage-out struct `TransparencyVertexOut` (directive N7: ONE fragment input layout for both stages) = `VertexOut` of
    `shaders/meshlet.metal:451-459` member for member, plus `float volumeScale [[flat]]` = `min(length(model[0].xyz),
    min(length(model[1].xyz), length(model[2].xyz)))` (the rule of `shaders/forward_surface.inc:54`; consumed by 26 / 27).
  - `[[mesh]] void transparency_mesh(…)` = `meshlet_mesh` (`shaders/meshlet.metal:495-530`, same bindings 0, 1, 2, 6, 7, 8) with
    `TransparencyVertexOut` and `volumeScale`.
  - `vertex TransparencyVertexOut transparency_vs(…)` = `forward_vs`'s body and bindings (`shaders/forward_plain.inc:18-49`: frame 0,
    vertices 1, instances 2, visible 6) plus materials 3 and `volumeScale`, with the inverse test of 13a's opaque skip: an instance whose
    material is not transparent (`slotTransparent`, the predicate of 08) gets `position = float4(2, 2, 2, 1)` on every vertex (outside the
    clip volume: rejected before rasterisation). Compiled here (macOS metallib build) and first drawn by 13b; the `_vc` twins of both
    stages are 14b's.
  - `fragment OitOut transparency_unlit_fs(TransparencyVertexOut in [[stage_in]], bool frontFacing [[front_facing]], OitBlendingArray ib
    [[imageblock_data]], constant FrameConstants& frame [[buffer(MR_FRAME)]], const device GPUMaterial* materials [[buffer(MR_MATERIALS)]],
    const device TextureHandle* textures [[buffer(MR_TEXTURES)]], constant GPUTransparencyParams& p [[buffer(TF_PARAMS)]])` with `struct
    OitOut { OitBlendingArray ib [[imageblock_data]]; }` (MSL §5.6.3.2, research `apple-tile-memory.md` §2.4); slots of ticket 02's table.
    First statement, the facing rule (A2; ticket 19 verifies it): `const bool front = frontFacing != (in.mirrored != 0u);`
    (`shaders/material_shading.h:938`); a material without `MATERIAL_FLAG_DOUBLE_SIDED` and `!front` → `discard_fragment()` (rows
    unchanged, measured F16-S2). Coverage `a = saturate(m.baseColor[3] · baseTex.a)`; `a == 0` → `discard_fragment()`; colour = the emission
    term of `shadeSurface` for an unlit material, `m.emissive · emissiveTex.rgb` (`shaders/material_shading.h:1290-1297`; `lowerUnlit` moved
    the base colour there, `src/renderer/material_description.cpp:51-79`), raster derivatives for the two samples; `z = in.position.z`.
    Skew (decision 02 answer 2): `p.skewIterations` dummy iterations (bounded by the value, at most 100 000 by ticket 03's range) before
    the imageblock access on fragments of materials with an even index. No texture transform, no COLOR_0 twin, no lighting: those arrive
    with 14a / 14b, which add `transparency_lit_fs` beside it. Interim (declared): a **lit** blended material is drawn with its emission only
    until 14a.
- `shaders/meshlet.metal`: `meshletObject` (`:316-406`) gains `Pass == 3u` (transparent): the material filter at `:366-367`
  (`materialPass = Pass == 0u || (Pass == 2u ? masked : !masked)`) becomes `Pass == 0u || Pass == 3u || …` — every listed transparent
  candidate is kept whatever its `alphaCutoff` (OIT review m14; 06 also writes cutoff 0 for blended ECS materials); frustum, cone only when
  the candidate's class is not None (derived per candidate by `slotClass(in, materials)`, `:48-51`, because the single transparent range
  carries no class; the opaque passes keep `range.cullClass`, `:337`), size, and — when `MESHLET_CULL_OCCLUSION` is set — the occlusion test of phase B against
  the **final** pyramid under the current view (`:353-354` logic, texture = the Hi-Z history after "Hi-Z final"); no B flags, no
  decisions, no counters (`Pass != 2u` guards become `Pass < 2u`). New entry `[[object]] void transparency_object(…)` that declares
  ONLY the slots it reads (OIT review m9): buffers 2 `MR_INSTANCES`, 3 `MR_MATERIALS`, 6 `MR_MESHLETS`, 9 `MR_BOUNDS`, 10 `MR_PARAMS`, 11
  `MR_RANGE`, 12 `MR_LIST` and texture 0 `MR_TEX_HIZ` of ticket 02's table — never 13, 14 (the particle-draw slots `TF_PARTICLE_DRAW_RANGE`,
  `TF_PARTICLE_DRAWN`, unbound in surface draws) or 15 (unbound) — and passes `nullptr` for the template's `bFlags`, `counters` and
  `decisions` pointers, which `Pass == 3u` never dereferences (every access is behind `Pass < 2u`); `meshlet_object` (`:408-419`) keeps
  its signature. Instances 0–2 compile unchanged.
- `src/platform/metal/transparency_passes.cpp` (09a's module): ONE draw. Render state tracked from Metal's defaults as `encodeForward`
  does (`src/platform/metal/scene_renderer.cpp:661-675`, reset at `:721`; directive R10, OIT review m1 — the validation layer rejects
  redundant state): before the first transparent draw `setFrontFacingWinding(CounterClockwise)` (the glTF convention, so `frontFacing`
  keeps its meaning, N24); the cull mode is **never set** (Metal's default is `CullModeNone`: back faces reach the fragment's discard);
  after the last transparent draw of the encoder (09b's, or 13b's indexed draw, or 33b's particle draw, which run between these two
  points and set no winding of their own) the winding is restored to clockwise, before the resolve. The draw table on ticket 02's
  "Transparency arguments" layout (`MR_LIST` = transparent candidates, `MR_RANGE` = `tRange`, `MR_PARAMS` = the frame's cull parameters,
  `MR_TEX_HIZ` = the history pyramid, `TF_PARAMS`), `drawMeshThreadgroups(tArgs, (32,1,1), (128,1,1))` (pattern
  `mesh_renderer.cpp:736`; the direct 2D grid of 08 when the object stage is off). Order inside the encoder: tile clear (09a) → winding
  CCW → the transparent draw → winding CW → resolve (09a). Depth state GreaterEqual / no write (pattern `direct_lighting_passes.cpp:79`,
  set through the tracked `metal_state::setDepthStencil`). This ticket's pipeline joins 09a's request list (`requestAll`) and therefore
  22's `transparencyReady()`: 06's gate applies a BLEND edit only when it is final, declared scenes prewarm it; a draw whose pipeline is
  not final is skipped and counted (`transparency.deferred_draws`, 22), never served by a fallback (R20).
- Graph additions to "Transparency" (09a): `b.read(scene_.dataRef(), ShaderRead, StageObject | StageMesh | StageFragment)`,
  `b.read(mesh_.frameListsRef(), IndirectArgs, StageObject | StageMesh)` (mesh arguments and object-stage reads of compute data at
  Object|Mesh, never Vertex — F6 rule), `b.read(<Hi-Z history ref>, ShaderRead, StageObject)` — a new getter `MeshRenderer::hizFinalRef()`
  returning `hizHistoryRef_` after "Hi-Z final" (`mesh_renderer.cpp:564-575`; invalid without two-phase culling → no read, no occlusion
  flag). All producers are compute passes earlier in the frame: queue barriers, consumer stages Object/Mesh/Fragment (legal).
- Pipeline descriptor: kind `Mesh`, `{transparency_object, transparency_mesh, transparency_unlit_fs}`, limits as the visibility mesh
  pipelines (`MeshRenderer::visibilityRasterDesc`, `mesh_renderer.cpp:78-86`), `output(0, RGBA16Float)`, `c28:u=9`
  (`TRANSPARENCY_BLEND | TRANSPARENCY_FRAGMENT`, directive N6), `imageblockSampleLength 56`, final-only. Targeted archive update: 1
  descriptor (filter `--constant 28`).
- Consumers: 10 (mark, counters), 11 (order of the list), 13b (`transparency_vs`, the indexed draw), 14a (lit fragment on the same stages
  and slots), 19 (facing verification, mirrored and double-sided rigs), 26 / 27 (`volumeScale`), 33a (particles insert with `oitInsert`).

F16 path matrix:
- meshlet: OIT-1 and OIT-2 below. indexed overflow: N/A here — forced overflow draws blended instances opaque until 13a / 13b (declared).
- forced Apple9: OIT-1 on `oit-planes-4` and OIT-2 on its 7 orders with `--force-family apple9 --pipeline-sync`, same thresholds; the
  unlit rigs have no preset-dependent pass, so the forced-Apple9 captures also equal the native ones (directive N2).
- `--rt on/off`: gates at `--rt off`; `oit-planes-4` rerun with `--rt on`: 0 ULP against the `--rt off` capture (no RT consumer yet).
- reconstruction: native = gates; MetalFX temporal (the unlit RGBA16F chain of 04, `--upscaler temporal`): `oit-planes-4` captured,
  reported, not gated (the reactive mask is 20's); MetalFX temporal denoised: excluded from F16 (owner B3; the reactive-1 rule is 20's).
- fog/atmosphere/clouds: N/A — transparent fragments carry no fog until 17 (interim: composited over the fogged opaque image).
- mirrored instances: the facing rule is implemented here (one stream, culling off); the OIT rigs are double sided; 19 gates
  single-sided and mirrored rigs and owns the `cull-mirrored` control.
- runtime activation: N/A (22). partial render: N/A (12).
- async-compute and graph-transients: `oit-planes-4` with each flag == plain capture, 0 ULP; split encoding N/A (indexed Forward only).
- scenes without the feature: unchanged from 09a (pass absent, 0 px, descriptors byte-identical).

Fixtures (ticket 04, frozen): `oit-planes-1…4`, `oit-occluded` (OIT-1); `oit-planes-4` under `--debug-oit-order forward | reversed |
shuffle:1…5` (OIT-2: the planes share the centre C and one bucket, so the 7 creation orders are 7 submission orders) and `oit-planes-4/dup=1`;
backgrounds `oit-backdrop` and `oit-occluded/bg=1`; 1280×720, 8 frames, capture frame 7, seed 1, camera (0, 1, 5) → (0, 1, 0), field of
view 60°, every colour / alpha of ticket 04's plane table, `--pipeline-sync`, no lighting flag (RGBA16F chain). Skewed-cost ordering
fixture (decision 02 answer 2): `oit-planes-4` with `--debug-oit-skew 2000`.

Reference: `tools/f16_reference.py blend` (ticket 05), float64, exact sorted composite over the engine's opaque capture, tie band 1e-5
relative, edge guard 1/64 px, deterministic (no noise); independently validated by ticket 05's `alpha-one` check (0 ULP outside the tie band).

Gates (decision 12, frozen 2026-11-18; copied verbatim):
- [x] OIT-1 rows not exceeded — `e` over pixels with 1..K fragments, depth-tie band excluded (two reference depths closer than 1e-5
      relative): p99 <= 0.3 %, max <= 0.5 %; on `oit-planes-1`, `-2`, `-3`, `-4`, `oit-occluded` — negative control: reference composited
      in submission order (must exceed max), evaluated on `-2`, `-3`, `-4` and `oit-occluded`, where interpenetrating planes make
      submission order differ from depth order (S2 control: up to 0.47 absolute); on `oit-planes-1`, where one fragment per pixel makes
      both orders equal (review M4), the control is `not-premultiplied` (P0's colour 4 composited without its alpha 0.25: e ≫ 0.5 %).
- [x] OIT-2 order independence — captures of 7 submission orders (forward, reversed, 5 seeded shuffles), rows not exceeded: 0 ULP between
      any two — negative control: one fragment drawn twice in one of the orders (`oit-planes-4/dup=1`, must differ). Precondition (review
      m2): ticket 05's reference reports 0 float32 exact-tie candidates on `oit-planes-4` (computed for ticket 04: 0 px); a non-zero count
      redesigns the rig angles before measurement, never the threshold.
- [ ] Mesh-path raster order (directive R9, OIT review M6; decision 01 item 5 — a contract gate, no decision-12 id): the skewed-cost
      fixture `oit-planes-4 --debug-oit-skew 2000` drawn by the **mesh** pipeline (`transparency_object` / `transparency_mesh`, the only
      path in this ticket) == its plain capture, 0 ULP — negative control: the nested-struct build (recorded, not committed: the eight
      members moved into a nested struct carrying the raster order group) must make the skewed-cost capture differ from the plain capture
      (F16-S1: 75–100 % of pixels read the pre-update value); if the control does not differ, the skew fixture cannot discriminate and is
      strengthened (more iterations, more planes) before this ticket closes. Beyond K rows the order of mesh-shader primitives is gated by
      13b (`oit-quads/order=sorted` meshlet == forced overflow, 0 ULP, R9). — open at the final battery (attempt 6): open: the nested-struct negative control (manual step 26.09b1.d3, recorded in the ticket as F16-S1) was not run and is not covered at engine level (`.scratch/f16/battery/46b/manual-26-audit.md:42`); the positive half PASSES (18.09b1.d1 / d2: skew 2000 capture equals the plain capture, 0 ULP)
Ticket acceptance:
- [x] `--debug-meshlets 1` stays green on the OIT rigs (the object stage writes no B flags and no counters).
- [ ] Render state (R10): API validation 0 messages with the state sequence above (one winding set, one restore, no cull-mode call) —
      negative control (local patch, recorded): an added `setCullMode(CullModeNone)` at encoder start must produce the validation
      layer's redundant-state message. — open at the final battery (attempt 6): open: the `setCullMode(CullModeNone)` negative control (manual step 26.09b1.e2) was not run (COVERED-PIN by `tests/test_transparency_draw.cpp:1256`, device effect unobserved); the positive half PASSES (22.13b.e2 `--validate` no redundant-state message, row 22 validation 0 messages)
- [x] API + shader validation on `oit-planes-4` and `oit-quads`: 0 messages; `fallbackDraws == 0`; 0 GPU allocations in measured frames.
- [x] `oit-quads` (overflow) captured and its `e` reported against the reference (not gated here: OIT-5 is 10's).

Feasibility: F16-S2 (512², HDR colours in [0, 4], K = 4, `half4 + float` rows): max abs error 0.0012–0.0022 against the sorted CPU
reference with 1..4 interpenetrating planes, the half-float floor of the test target being 9.8e-4; relative rounding 2^-11 = 0.049 % per
row, at most 0.2 % over four rows (decision 12 feasibility), plus at most 2^-12 relative for the RGBA16F HDR store of the composite: <
0.3 % p99 / 0.5 % max; 7 orders bit-identical; the depth test against the opaque depth rejects occluded fragments before the rows (S2 case e).
Identity: scenes without blended materials unchanged (0 px, descriptors byte-identical, D2 band); OIT-2 is the in-feature identity (0 ULP
across orders). Module: the rigs' unlit materials carry the SpecularIor feature bit after `lowerUnlit`, but the pass's own pipelines take no
feature constant, so the resolve-module rule does not apply to them; the opaque background comes from the rig's own `/bg=1` capture.
Determinism: bit-reproducible with the same scene, camera and seed; image independent of submission order up to 4 fragments per pixel.
Cost: F16-S3 at 1080p, 32×16, RGBA16F: +0.022 ms per full-screen layer of row insertion (`P1`…`P8`: 0.066 → 0.218 ms); object stage per
transparent meshlet as the opaque phase A; culling off rasterises back faces of single-sided materials, which the fragment discards
(declared cost, measured on `oit-planes-4` against a single-sided twin by 19). Budget (decision 13): part of "present, negligible
coverage" <= 0.40 ms (22's fixture) and of the lit layer budget (14a). D2 band: Sponza has no blended material (pass absent); once with
`tools/f16_band.py` defaults (5-replica paired rotation, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms, quiet
gate) because `meshlet.metal` changed.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I
tools/f16_check.py --run --expect green --only oit-planes-1 --only oit-planes-2 --only oit-planes-3 --only oit-planes-4 --only
oit-occluded --only oit-planes-4@orders --out build/f16-check/t09b` (≈2 min GPU, lock and `--pipeline-sync` by the runner; OIT-1 and
OIT-2 keys turn green, all others stay pending); `--family apple9` rerun (≈2 min); `--validate` (≈4 min); skew fixture: two captures via
the runner's `--extra=--debug-oit-skew --extra=2000` (≈20 s); the nested-struct build (≈5 min build + 20 s GPU, reverted); harvest +
targeted archive update, `archive_check`, `hitch_check`, `variant_check build/release` (≈15 min); `visual_check` ×4 (plain and `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min); D2 band (≈25
min, quiet, AC); battery pause between blocks.
Timebox and fallback: one day. If an explicit imageblock in a **mesh** pipeline's fragment misbehaves, or the mesh-path raster-order gate
above fails (S2 / S3 used vertex pipelines only), the pass draws blended instances through `transparency_vs` in every frame (the spikes' pipeline
shape; the same fixed fallback as 13b's R9 gate) using **13b's always-built every-frame ICB** (directive S7: the second "Draw build"
dispatch into the per-slot "Transparent ICB" with its gate forced to 1, executed by `encodeIcb`, selected by
`TransparencyPasses::indexedEveryFrame`), declared with its cost (measured by 13b on `oit-quads`) and the support id
`transparent_draws_indexed_every_frame` (03's fallback-only id). Taking this fallback makes this ticket depend on 13b for that branch
only (S7: no Blocked-by edge — 13b is blocked by this ticket; this ticket then stays `partial` until 13b's every-frame ICB gate is green
and OIT-1 / OIT-2 are re-run on it); owner item A5 (weighted blended OIT for the pass, declared) applies only
if that indexed path also fails a blending-array gate — a mesh-order failure never routes to A5. No threshold changes.
Out of this ticket: overflow mark, counters, debug overflow view, OIT-3…5 (10); instance order (11); partial render (12); indexed
overflow (13a, 13b); lighting (14a–16); fog (17); facing verification (19); reactive mask (20); activation and deferred draws (22).

## Findings recorded while writing

1. Unlit rigs are feature scenes (SpecularIor bit set by `lowerUnlit`, `material_description.cpp:66-69`, feature test at `:30-33`): OIT
   gates compare against ticket 05's analytic reference, not against another engine module, so they are unaffected.
2. The Hi-Z history is a farthest-depth (min reverse-Z) 2×2 reduction (`shaders/hiz.metal:5-7`) and is all zero after an overflow frame's
   empty depth (`hizOccluded`, `src/renderer/meshlet_cull_math.h:253-255`, never true for a zero texel): the object-stage test stays
   conservative; only the exact depth test rejects per pixel. The scene depth itself is the pass's depth attachment and is not sampled.

## Round 1 changes

- OIT lane: B1 / A2 (one draw, culling off, back faces of single-sided materials discarded with the mirrored rule; per-candidate class for
  the cone test), M1 / A4 (`oitInsert` on the eight named members; decision 01's nested-struct negative control), M4 (OIT-1 control per
  key), m2 (exact-tie precondition of OIT-2), M7 (`--debug-oit-skew`, `--debug-oit-order` are ticket 03's), M8 (slots of ticket 02's
  table), M2 / A6 (MetalFX denoised column), m5 (blocks 14a / 13b, not "09"), B3 / A1 (band text).
- Glass lane B2 / directive N7: `transparency_mesh` and `transparency_vs` with one stage-out struct carrying `volumeScale` are owned here.
- Directive N6: `c28 = 9`.
- Dependencies (N17): blocked by 01, 03, 04, 05, 08, 09a.

## Round 2 changes

- Directive R9 / OIT review M6: the skewed-cost ordering fixture on the mesh path is a gate (with the nested-struct control), not
  acceptance; the fallback for a mesh-order failure is the indexed path every frame (13b's fixed fallback), never A5; the beyond-K mesh
  order is 13b's gate.
- Directive R10 / OIT review m1: no `setCullMode` (default None); only the winding is set once and restored once around every
  transparent draw of the encoder (13b and 33b set none); validation check with a control.
- OIT review m14: pass 3 keeps every listed candidate (`materialPass` true).
- Directives R7, R20: this ticket's pipeline joins 09a's request list and 22's `transparencyReady()`; a non-final pipeline is never
  bound (skipped draw, counted).
- Consumers renamed for the splits (33b); Blocked by adds 02 (the tables) and is split into 01a / 01b (R6). Directive R19: every capture is
  04's capture command plus `--debug-oit-order`, `--debug-oit-skew`, `--rt on`, `--upscaler temporal` or `--force-family apple9`, each
  accepted on the environment-0 unlit rig.

## Round 3 changes

- Directive S7 / OIT review M5: the mesh-order fallback cites 13b's always-built every-frame ICB (second per-slot ICB, forced gate,
  `indexedEveryFrame` switch) and depends on 13b for that branch only, stated in Timebox (no edge: it would be a cycle).
- OIT review m9: `transparency_object` declares only buffers 2, 3, 6, 9, 10, 11, 12 and texture 0; the template receives `nullptr` for
  the unused pointers (no declared-but-unbound object-stage buffer).
- OIT review m12 / directive S13: Blocks regenerated as the reverse of the Blocked-by lines (14b, 18a, 18b, 20a, 45, 46 added; 17 removed).
  Blocked by adds 07 (`imageblockSampleLength`, transitive through 09a).
