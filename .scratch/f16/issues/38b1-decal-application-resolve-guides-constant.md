# 38b1: Decal application in the base-module resolve and the guides kernel: constant decals (DEC-1, DEC-2, DEC-3)
Roadmap: F16.4   Split from ticket 38b (directive N16): 38b1 = hook, sites, readiness, constant decals, DEC-1..3 on featureless rigs
(fast module); 38b2 = exact-module copies, material-binning classes, the targeted archive update.
Blocked by: 01a — GPU lock, `tools/f16_exact.sh`, `tools/f16_band.py` (D2 band and the budget rotation), `tools/quiet_gate.py`;
01b — `build/reference-f16-base`, `build/f16-baseline/exact`, the forced-Apple9 baselines and the `f15_check` state table; 02 — `DECALS` = 29, the limit of 12 constants, `GPUDecal`, `GPUDecalFrame`, `FrameConstants::decalFrame`, the `SurfaceInput` members
`pixel`, `instanceSlot`, `geometricNormal`; 03 — `--decals`, `--debug-decals-corrupt after-guides`, report fields
`decals.deferred_frames_total`, `decals.inactive_reason`, `decals.unapplied_overflow_frames_total` (R28) and the `decals` support ids
listed under 38b1 in 03's table; 04 — bench class `TransparencyValidation` (rigs) and `tools/f16_check.py`
(keys `dec-equal-*`, `dec-footprint`, `dec-outside`); 37 — tile mask pass, `masksRef()`, the frame block written by
`DecalPasses::prepareFrame`; 38a — the `guide-*` / `resolve-normal` captures that DEC-1..3 read.
Blocks: 38b2, 38c, 39, 40, 41, 42, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 8, 2026-11-25: engine side 86d7abce, runner side brief 38b3 merged later, d42474c8 + 88e34cd8; residues W5-R2, W8-R5, W8-R8): doctests, MSL syntax, the base-AIR gate and the CPU archive build green on the merged tree; read-only review found no defect in the engine side; no box is ticked — DEC-1 / DEC-2 / DEC-3, the path matrix and the identity battery wait for the final battery. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): DEC-1 11/11 (7/7 controls fail), DEC-2 4/4 (1/1), DEC-3 8/8, 31/31 keys; 6.38b1.d1 / d2 (readiness), 18.38b1.f, 22.38b1.e (API layer only: mode R runs `--rt on`) and 23.38b1.h6 (leaks 0) PASS; cost row 9 met (resolve 0.049 ms against 0.6 ms); the validation / GPU-allocation clause of `decal-footprint` stays open (shader validation not run on an RT rig; 84-85 one-shot capture allocations, no warmed twin); PARTIAL: device gates met; open boxes: shader validation not run on its RT rig (battery rule) and GPU allocations 0 not evidenced on the capture rig. Planning status before writing: ready (round 3 corrected) — about 1.5 agent-days, argued exception to the one-day rule (directive S14): the hook, the four
site statements and the readiness rule are one contract that DEC-1 can only verify together (a site without the hook, or the hook
without readiness, gives a wrong image). Named split point if the day is exceeded: 38b1a = hook, sites, readiness, rigs, DEC-1 in U /
C / R, DEC-2, DEC-3 and the reference tool; 38b1b = the D / X guide pairs, forced Apple9, MetalFX temporal, tile / adaptive inactivity,
the interim-overflow key, the budget rotation and the D2 band. Nothing built yet.

Orchestrator note (2026-11-25, brief 38b3, after the writer measured it; binding): independent validation (b) below ("pixel count within 0.5 % of the closed-form projected area") cannot hold at 1280 x 720 for footprints with screen-aligned edges (measured on the footprint rig: D2 wall 0.753 %, D3 floor 1.869 %; D1 floor 0.022 %, D3 wall 0.085 %). It is replaced by the lattice bound for convex polygons A − P/2 − 1 <= N <= A + P/2 + 1 (A area, P perimeter in pixels, N pixel centres inside; Nosarzewska), judged on every footprint, with the 1.05-scaled box as its control. DEC-2 itself (max abs <= 2^-10 inside the footprint minus a 1-pixel band) is unchanged.

Objective: with decals active, `applyDecals` inside `shadeSurface` modifies base colour, roughness, metallic and occlusion in the
base-module resolve kernels (`visibility_resolve`, `visibility_lit_resolve`, generic dispatch) and in `material_lighting_guides`, so
the image and every guide reader see one surface; DEC-1, DEC-2, DEC-3 hold on the meshlet path on featureless rigs (fast module).
Not here: exact-module copies, material-binning classes and the archive (38b2); overflow fragments (38c); textures (39); normals and
emission (40); attachment (41). Until 38b2 lands, a frame whose resolve would be served by a class pipeline is not decorated and is
counted (readiness rule below). Until 38c lands (directive R28, review round 2 m1), decals are ABSENT on the pixels that the indexed
overflow fallback draws in a natural overflow frame (the meshlet-path pixels of the same frame are decorated): declared, counted from
the existing GPU overflow counter read back one frame late, and not shippable alone (38c removes it; no phase PR is cut between 38b1
and 38c). No claim is made that such frames are "never wrong".

## Contracts touched
- `shaders/variants.def:69` (reserved block, rule `:22-26`): `reserved DECALS uint 29` is added by 02; this ticket fixes its values:
  undefined => `kDecals == 0` => no decal code (generator `tools/variant_gen/variant_gen.cpp:274-280`); 1 = apply; bits 8, 9 and 10 are
  reserved here for the debug variants of 40 (`normal-lerp`, bit 8), 39 (`quad-derivatives`, bit 9) and 40 (`emission-guide`,
  bit 10), compiled only for their negative controls, never archived or served in product runs.
- `src/renderer/gpu_types.h:94-100` (host-only markers next to `FEATURE_UNION_TEXTURE_TRANSFORM` `:98` and
  `FEATURE_UNION_VERTEX_COLOR` `:100`): `FEATURE_UNION_DECALS = 1u << 29`, outside `MATERIAL_FEATURES_ALL` (`:94`, bits 0-8); `rg
  "1u << 29" src shaders` finds no other use.
- `src/pipeline/forward_variants.h/.cpp`: `withDecals(desc)` = constant 29 = 1 (pattern `withTextureTransform`,
  `forward_variants.cpp:118-128`). `withMaterialFeatures(desc, 0)` returns the base-module descriptor unchanged (`:102-104`), so a
  featureless decal scene gets the base-module kernel + `DECALS`.
- `src/platform/metal/feature_pipelines.h:80-82` (`handleFor`): `if (mask & FEATURE_UNION_DECALS) desc = withDecals(desc)`. No
  all-lobes `DECALS` twin exists (review round 3 M3, directive S4): under the readiness rule below the marker reaches `serve` only once
  the specialised handle is final, so `serve` returns it at `:43` and never asks for the all-lobes handle (`:44-47`); the marker
  filter `tt` of `serve` (`:41`) and `requestBoth` (`:63-68`) are changed by no decal ticket.
- `src/platform/metal/visibility_renderer.cpp`: `shadeMask` (`:209`) is NOT changed (it also serves classes, tile and fallback);
  a separate `decalShade = shadeMask | (decalsActive ? FEATURE_UNION_DECALS : 0u)` is passed to `servedGeneric_` (`:239-240`, the
  generic dispatch of the featureless lighting and unlit paths). Legacy class handles `servedResolve_` (`:228-237`) and class bins
  (`binPipeline`, `:100-123`): 38b2. Tile (`:248-253`) and adaptive (`:239`, `visibility_adaptive`): never with decals (N3, below).
  Fallback (`:254-255`): 38c.
- `src/platform/metal/direct_lighting_passes.cpp:127-128`: `shadeUnion | FEATURE_UNION_DECALS` for `guideServed` (slot 200) while
  decals are active; the receiver (slot 201, `:129`) is 38c's.
- Hook points (review round 2 m6): decals act at TWO points of `shadeSurface`, both behind `kDecals`: (1) this ticket's parameter hook
  after the base parameters and the layer block, before the feature blocks (below); (2) ticket 40's normal step after the tangent-frame
  and coat-normal block (`material_shading.h:993`) and its emission term before `out.color` (`:1299-1305`). The spec's sentence "after
  material sampling and the tangent-frame block" describes (2) only; reported to the planner. Entry points: two of the four resolve
  kernels (`visibility_resolve`, `visibility_lit_resolve`) and their exact-module copies (38b2); `visibility_adaptive` and
  `visibility_tile` never apply decals (N3).
- `shaders/material_shading.h` (inside the exact-maths region `:35` .. `:1415`): new `shaders/decal_apply.h` included before
  `shadeSurface` (`:713`), `decal_math.h` (36) included between `exact_pragma_on.h` / `exact_pragma_off.h` like `layer_blend.h`
  (`:4-7`). The hook sits after the base parameters (`:757-759`) and the layer block (`:765-805`), before the feature blocks
  (`:807`): `if (kDecals != 0u && in.instanceSlot != ~0u) applyDecals(in, frame, textures, baseColor, roughness, metallic,
  occlusion);`. The `SurfaceInput` members are 02's (`pixel = uint2(0)`, `instanceSlot = ~0u`, `geometricNormal = float3(0)`, review
  m18); `instanceSlot == ~0u` means "site did not fill the decal inputs" (the plain forward shader, any site before 38c), so the hook
  is a no-op there. Inputs of the hook: the frame block at `FrameConstants::decalFrame` (precedent `materialExtensions`,
  `vertexColors`, `src/renderer/gpu_types.h:487-513`; the resolve's argument table is full, 18 buffers,
  `visibility_renderer.cpp:91`), the `DECAL_MASK_WORDS` words of tile `pixel / DECAL_TILE`, rows in ascending bit order (bounded by
  `DECAL_MAX`), `decalInside(decalLocal(row, worldPos))`, channels from `GPUDecal::flags` (`DECAL_CHANNEL_*`).
  Blend per enabled channel, in table order: `p = p * (1 - w) + d * w`, `w = opacity x baseColor.a` (texture alpha: 39). Never `mix`
  (`x + (y - x) a`, not exact at a = 1). A pixel that no decal covers executes no assignment. Roughness is re-clamped to [0.04, 1] and
  metallic saturated as at `:757-758`. Feature lobes (coat, sheen, ...) are not modified (declared; support id requested from 03,
  `feature_lobes_not_modified_by_decals`, 03).
- `shaders/visibility_resolve.metal`: `resolveVisibilityPixel` fills the three members after `:181`, before `shadeSurface` `:183`,
  under `if (kDecals != 0u)` so that a pipeline without `DECALS` compiles no new statement (the F15 codegen precedent,
  `material_shading.h:104-105, 728-732`): `pixel`, `candidate.slot` (`:126-127`), `cross(w1.xyz - w0.xyz, w2.xyz - w0.xyz)` (the
  product already formed at `:182`). `material_lighting_guides` the same after `:505` (`pixel`, `candidate.slot` `:456-457`, cross at
  `:506`). `visibility_adaptive` (`:289-353`) and `visibility_tile` (`:376-430`): untouched (N3).
- Exact module: no second copy of the source. `shaders/material_passes_exact.metal:10-12` re-includes the whole file in `phx_exact`;
  serving those pipelines with `DECALS` is 38b2.
- Legacy forward path: `shaders/forward_plain.inc:63-68` also calls `shadeSurface`; its `SurfaceInput` keeps `instanceSlot = ~0u` and
  its pipelines never receive `DECALS` (declared exclusion, byte-stable).
- N3 (review M1), tile and adaptive resolve: when the scene has a decal row and `--tile-resolve` or `--adaptive-shading` is set,
  decals are NOT applied: `DecalPasses` is not present (37's presence rule), no pipeline gets the marker, report `decals.effective =
  false`, `decals.inactive_reason = "tile resolve"` / `"adaptive shading"` (03's values, verbatim, directive R27). No launch refusal (the
  `--decals` default is on and `tools/f7_f8_check.py:79`, `tools/f15_clip_check.py:352`, `tools/f15_vertex_color_check.py:189` pass
  those flags on scenes without decals: nothing changes for them). The launcher already refuses both flags with any lighting flag
  (`src/core/launch_options.cpp:1334`), so only the unlit path can meet the rule. The adaptive edit of the earlier draft is removed.
- Readiness, all or nothing (decision 11: "decals are not applied; nothing falls back to a wrong image silently"; directive R20):
  `decalsReady` = a decal row exists, decals are not inactive (N3), and every pipeline below is final (`PipelineCache::isFinal`): 37's
  `decal_rects` and `decal_tile_mask`, the generic resolve handle with `DECALS` and, when `DirectLightingPasses` exists, the guides
  handle with `DECALS`; from 38b2 also the class handles in use, from 38c the two raster handles, from 41 `decal_rows_resolve` while an
  attached row exists. The `DECALS` site handles are requested at scene load (scene declares a decal) or at the first frame with a row,
  through a new public `FeaturePipelines::request(cache, slot, mask, makeDesc)` that returns `handleFor(...)`
  (`src/platform/metal/feature_pipelines.h:75-84`) without serving it; the marker enters the mask passed to `serve` only once
  `decalsReady` holds. Reason: `serve` on a non-final compute handle falls back to the base pipeline and calls `noteFallbackUse()`
  (`feature_pipelines.h:49-57`), which would count fallback draws and serve an undecorated pixel silently. While `decalsReady` is
  false and a row exists: every site is served with the marker-free mask, 37's passes are absent (their presence IS `decalsReady`
  from this ticket on), `FrameConstants::decalFrame` = 0, and `decals.deferred_frames_total` counts the frame. In this ticket a frame
  whose resolve would be served by class pipelines (`--material-binning on`) is counted, not decorated (removed by 38b2).
- Interim overflow rule (R28, review round 2 m1): the overflow fallback (`servedFallback_`, `visibility_renderer.cpp:254-255`) and the
  receiver (`receiverServed`, `direct_lighting_passes.cpp:129`) keep their marker-free masks until 38c; the GPU decides per frame
  whether the fallback draws (`encodeOverlay` is encoded every frame, `visibility_renderer.cpp:616-633`), so the CPU cannot gate the
  frame. Counting: in a frame with `decalsReady`, a set meshlet overflow word of `GPUMeshletCounters` (read back like every meshlet
  counter, `MeshRenderer::counters`, `src/platform/metal/mesh_renderer.h:139`; the source of `meshlets.overflow_frames`,
  `src/diagnostics/bench_report.cpp:302`) adds one to `decals.unapplied_overflow_frames_total` when it is read back (one frame late).
  38c makes the field stay 0.
- Graph: "Material resolve" (`visibility_renderer.cpp:556-557`) and "Pre-resolve material lighting guides"
  (`direct_lighting_passes.cpp:256`) add `b.read(decals.masksRef(), Usage::ShaderRead, StageDispatch)` while `decalsReady` (queue-order
  Dispatch barrier after "Decal tile mask"). Graph key: `decalResources` (37) flips with `decalsReady` (one graph compile when the
  pipelines become final).
- Pipeline descriptors added (existing descriptor + constant 29 = 1): `visibility_resolve` and `visibility_lit_resolve` (base
  module, generic), `material_lighting_guides` (base module). Archive: NOT updated here; all `DECALS` descriptors enter the archive in
  38b2 (until then they compile under `--pipeline-sync` in every capture of this ticket; no archive or hitch check of this ticket
  touches a decal scene).
- Report: `decals.inactive_reason` with 03's strings; `decals.deferred_frames_total`; `decals.unapplied_overflow_frames_total`
  (03, R28). The `decals` support entry of 03 lists this ticket's declared items verbatim: `opaque_and_alpha_tested_receivers_only`,
  `absent_at_secondary_rt_hits`, `absent_on_legacy_forward_path`, `feature_lobes_not_modified_by_decals`,
  `volumetric_subsurface_walk_ignores_decal_base_color` (the RT walk recomputes the subsurface colour from `materials[]`,
  `shaders/material_shading.h:1262-1264`; verified on a feature rig by 38b2), `inactive_with_tile_resolve_or_adaptive_shading`. The interim
  overflow absence is not a support id (03: "counted by `decals.unapplied_overflow_frames_total`, never shipped alone").
- `tools/f16_reference.py`: subcommand `decal` (self-contained code, no use of the blending-array reference of 05, directive N17). If
  05 has not landed, this ticket creates the file with the argparse shell and the `decal` subcommand only; 05 adds its own
  subcommand to the same shell later (no shared function). Unit test `tools/test_f16_reference_decal.py` (stdlib `unittest`),
  registered in ctest by this ticket (directive R27, review round 2 m11) as `f16_reference_decal_python` next to `f15_corpus_python`
  (`tests/CMakeLists.txt:167-168`, `${PYTHON3_EXECUTABLE} -I`).
- Consumers of the changed data, and the proof that each sees the decal:
  | data | readers | proof |
  |---|---|---|
  | resolve outputs (HDR, normal + roughness, diffuse and specular albedo; `visibility_resolve.metal:186-194`) | reflection composite, atmosphere / cloud / fog, post; MetalFX denoised guides (`src/app/engine.cpp:2425-2428`) | DEC-1 HDR (U, C, R); `resolve-normal` capture |
  | `GPUDISurface` albedo / roughness / metallic / occlusion (`visibility_resolve.metal:508-517`) | `restir_common.h`, `restir_di.metal`, `light_cluster.metal`, `reflections.metal`, `reflection_probes.metal`, `reflection_composite.metal`, `ao.metal`, `denoise.metal`, `reflection_lobe.h`, `lighting_checks.metal` | DEC-1 guides + `direct` in D and X; `guide-*` captures 0 px on both sides |
  | motion, reactive mask, depth | reconstruction | not written by the hook (DEC-3 on `reactive`) |

## F16 path matrix
- meshlet: every gate below. indexed overflow: 38c. Until then (R28) the overflow-drawn pixels are undecorated and the frames are
  counted; checked once (key `decal-footprint-overflow-undecorated`): `decal-footprint` with `--debug-meshlets 1
  --debug-meshlets-corrupt count` (every pixel is drawn by the fallback in that mode) reports `decals.unapplied_overflow_frames_total
  == meshlets.overflow_frames > 0` and `deferred_frames_total == 0`, and its `guide-albedo` is 0 ULP against `decal-footprint-away`
  under the same switch (the declared absence, measured, not hidden).
- forced Apple9 (N2): `decal-equals-material-restir` pair, `decal-footprint` and `decal-equals-material-unlit` pair with
  `--force-family apple9 --pipeline-sync`: DEC-1 and DEC-2 verdicts re-evaluated on the Apple9 runs (same verdicts);
  `guide-albedo` / `guide-material` of `decal-footprint` 0 ULP native vs Apple9 (the guides kernel has no preset); unlit HDR of
  the pair 0 px native vs Apple9 (no preset-dependent pass in U); restir HDR is not compared across families (ReSTIR presets,
  `direct_lighting_passes.cpp:95,174`); `fallbackDraws == 0`, `hardware.effective_capabilities == apple9`.
- `--rt on/off`: U runs `--rt off`; C, R, D, X run `--rt on` (`--lighting clustered/restir` require it,
  `src/core/launch_options.cpp:1371-1373`, review m4).
- reconstruction: native in every gate. MetalFX temporal (N10: U + `--post --upscaler temporal`): `decal-equals-material-unlit`
  pair 0 px; `reactive` capture of `decal-footprint-unlit` 0 ULP against `decal-footprint-away-unlit` (a static decal raises
  nothing; moving decals: 42). MetalFX denoised: not run (excluded from F16, owner B3; the scaler encodes only under
  `--metalfx-native-diagnostic`, `src/platform/metal/metalfx_denoise.cpp:324-334`).
- fog / atmosphere / clouds: `decal-equals-material-restir` pair with `--atmosphere on --fog on --clouds on`: HDR 0 px between A and
  B (identical inputs to those passes).
- mirrored instances: `decal-footprint-mirrored` (floor instance scaled (-1, 1, 1)): DEC-2 unchanged.
- runtime activation: `decal-appear` with `--pipeline-sync` (review round 2 m3: each frame is compared with a run whose pipelines are
  the same specialisation): frame 59 `guide-albedo` 0 ULP against frame 59 of the same rig run with `--decals off` (no row, no marker on
  either side); frame 60 0 ULP against `decal-footprint` (both `DECALS` pipelines, same rows; with `--pipeline-sync` the requests
  compile on the render thread, `src/platform/metal/pipeline_cache.cpp:467-478`, so frame 60 is already ready). Without
  `--pipeline-sync` and with `--no-pipeline-archive`, frames 60-75 (`--capture-linear-sequence` of `guide-albedo` and a second run of
  `hdr`): every frame shows either no footprint in both signals or the full footprint in both (all-or-nothing rule),
  `decals.deferred_frames_total >= 1` reported, no crash, 0 API-validation lines. The hitch gate is 38c's.
- partial render: N/A — compute kernels submit no geometry.
- async-compute and graph-transients: `decal-footprint` with each flag: `guide-albedo` 0 ULP against the plain run.
- tile / adaptive (N3): `decal-footprint-unlit` with `--tile-resolve`, and with `--adaptive-shading` (accepted: mode U has no lighting
  flag, `src/core/launch_options.cpp:1334-1335`): `decals.inactive_reason` = `"tile resolve"` / `"adaptive shading"`, HDR 0 px against
  the same run with `--decals off`.
- scenes without the feature: "Effect on existing checks".

## Fixture (rigs added to `TransparencyValidation` of 04; base command, modes and stage of the lane conventions)
Base command: `--scene procedural --bench 2 --material-scenario <rig> --render-path visibility --geometry-path mesh --resolution
1280x720 --frames 128 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync`, capture of
frame 127. Modes (N1): `-unlit` U = `--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise
off` (no lighting module: `src/app/engine.cpp:269-272`, `:363-368`; the resolve is `visibility_resolve`); `-clustered` C = `--rt on
--shadows rt --lighting clustered --gi off --reflections off --ao off --lighting-denoise off`; `-restir` R = the same with
`--lighting restir` (THE guide mode: a rig without suffix runs R); `-ddgi` D = R + `--gi ddgi`; `-rtrefl` X = R + `--reflections rt
--ao rtao --lighting-denoise custom`. The `-legacy` arm is dropped: with every lighting flag off `--lighting legacy` is the
configuration U (review B1).
Decal stage (frozen here, referenced as "the decal stage of 38b1"): floor y = 0, x,z in [-4, 4] (32 x 32 quads); wall z = -2,
x in [-4, 4], y in [0, 4]; base colour (0.5, 0.5, 0.5), roughness 0.8, metallic 0, no texture; camera (0, 2.5, 4.0) -> (0, 0.5, 0),
fovY 60 deg, near 0.1; sun direction normalize(-0.4, -1.0, -0.3), colour 1, intensity 3; no local light; environment 0 (the launcher
refuses a `--material-scenario` with `--reflections off --lighting-denoise off` and an environment > 0,
`src/core/launch_options.cpp:1391`; 04 applies the rule unchanged).
- `decal-equals-material-<mode>` (A) / `decal-equals-material-<mode>-ref` (B), modes unlit, clustered, restir, ddgi, rtrefl: sphere
  radius 0.5 at (0, 1.2, 0), 128 x 64 segments. A: sphere material = stage grey; one decal, centre (0, 1.2, 0), size (1.1, 1.1, 1.1),
  rotation R = R_y(30 deg) R_x(20 deg) applied to column vectors (local vectors are rotated about X first, then about Y), colour
  (0.8, 0.2, 0.1, alpha 1), roughness 0.35, metallic 0, occlusion 1, channels colour | roughness | metallic | occlusion, opacity 1.
  Box extent check (review m3): R_y does not change y, so the lowest corner is at y = 1.2 - 0.55 (cos 20 deg + sin 20 deg) =
  1.2 - 0.7049 = 0.495 m (the floor at y = 0 is untouched); the farthest corner is 0.55 sqrt(3) = 0.953 m from the centre, so the wall
  at z = -2 is untouched; the box contains the whole sphere (inscribed radius 0.55 > 0.5). B: sphere material = those parameters
  (factor (0.8, 0.2, 0.1, 1), roughness 0.35, metallic 0, no texture, occlusion strength 1); the same decal entity displaced to
  (0, -50, 0), so the table still has one row and both sides run the SAME pipelines. In `-ddgi` and `-rtrefl` only, the rig also has
  one point light at (1.5, 2.0, 1.0), colour (1.0, 0.9, 0.8), intensity 20, range 10, so that the gated `direct` signal and the
  guide readers are non-trivial there (directive N28: N1's "no local lights" applies to the HDR modes U, C, R only).
- `decal-footprint` (R): three decals, opacity 1: D1 centre (0.3, 0, 0.4), size (1.5, 1.0, 0.6), R_y(25 deg) R_x(-90 deg), colour
  (0.1, 0.6, 0.9), roughness 0.2, metallic 1, occlusion 0.5, channels colour | roughness | metallic | occlusion; D2 on the wall,
  centre (-1.5, 1.5, -2.0), size (1.0, 1.0, 0.4), identity, colour (0.9, 0.8, 0.1), colour channel only; D3 across the floor-wall
  corner, centre (2.0, 0.2, -1.9), size (1, 1, 1), R_x(-45 deg), colour (0.7, 0.1, 0.7), colour channel only. Variants: `-half`
  (every opacity 0.5), `-mirrored` (floor instance scale (-1, 1, 1)), `-away` (the three decals displaced by (0, -50, 0)),
  `decal-footprint-unlit` and `decal-footprint-away-unlit` (the same in U). 3 decals.
- `decal-appear`: `decal-footprint` whose decal entities are created at frame 60 (frames 0-59: no decal, pass absent).

## Reference
DEC-1: the engine itself (rig B). DEC-2: `tools/f16_reference.py decal`: pixel-centre rays from the camera of the `--export-reference`
snapshot of the same run, double precision, the floor and wall as analytic planes, decal rows built from the rig constants (not from
the engine table), blend in table order; outputs expected albedo / roughness / metallic / occlusion and the band mask (pixels within
1 pixel of a footprint boundary or of a plane boundary). No noise. Modelled approximations: none (constant decals on planes).
Independent validation: (a) on `-away` the reference must equal the engine's `guide-albedo` (0.5 grey) on 100 % of the ROI; (b) the
pixel count of each footprint must match the closed-form projected area of the footprint polygon within 0.5 %; (c) the unit test
recomputes two footprint corners by hand (in the test file, not with the tool's code). DEC-3: rig `-away`.

## Gates (frozen before measurement; rows copied verbatim from decisions/12)
- [x] DEC-1 decal = material | the same object with the decal's parameters as its material; both sides carry a decal (the reference
      side's decal is parked out of view) so both run `DECALS` pipelines; occlusion 1 | HDR in unlit (no lighting module), clustered DI
      and ReSTIR DI modes (each with GI, reflections, AO and denoise off, no local lights); guides and the `direct` signal in DDGI and
      RT-reflection modes (secondary hits do not see decals: declared, the HDR difference is published) | 0 px — negative control:
      decal applied after the guides (`--debug-decals-corrupt after-guides`: the guides kernel served without `DECALS`).
      Realised as: keys `dec-equal-unlit`, `dec-equal-clustered`, `dec-equal-restir` = HDR of the pairs U, C, R (0 px);
      `dec-equal-ddgi`, `dec-equal-rtrefl` = `guide-albedo`, `guide-normal`, `guide-material`, `guide-emission` and `direct` of the pairs
      D and X (0 px; the 8-bit image of each PFM, the runner's `image_diff` form), HDR of D and X published. The C and R pairs also
      capture the four `guide-*` signals (0 px).
      Negative controls, per signal (directive R21, review round 2 M2), each registered `--expect red` in the same commit as its key:
      (i) HDR of U, C, R: the `--decals off` arm — rig A run with `--decals off` must differ from rig B (expected: the sphere grey 0.5
      against B's (0.8, 0.2, 0.1): > 0 px on the sphere, about 17 000 pixels: radius 0.5 m at 4.2 m, focal 623.5 px); key `dec-equal-decals-off` (U, C, R). The decision-12
      control "decal applied after the guides" cannot change these HDRs (in U no guides kernel exists; in C and R without local lights the
      sun is shaded by the resolve from its own surface, `shaders/material_shading.h:1046`, `:1146`), so it is not used there.
      (ii) guide captures of C, R, D, X and `direct` / HDR of D and X: decision 12's control "decal applied after the guides"
      (`--debug-decals-corrupt after-guides`: the guides kernel served without `DECALS`); expected `guide-albedo` of A = stage grey 0.5
      against B's (0.8, 0.2, 0.1) inside the sphere: > 0 px; key `dec-equal-after-guides`.
- [x] DEC-2 footprint | analytic projection of the box on planes, constant decal | albedo guide (`--capture-linear-signal
      guide-albedo`) inside the footprint minus a 1-pixel band | max abs <= 2^-10 — negative control: box scaled by 1.05 in the
      reference; expected max abs >= 0.3 (decal colour against grey 0.5 in the 5 % rim). Rig `decal-footprint` (R).
- [x] DEC-3 outside | capture with the decal parked out of view | guides outside the footprint plus a 1-pixel band, every mode; HDR
      only in legacy mode (spatial reuse, denoisers and SSR legitimately change it elsewhere) | 0 ULP — negative control: none
      (identity). Realised as: `guide-albedo`, `guide-normal`, `guide-material`, `guide-emission`, `resolve-normal` and `reactive` of
      `decal-footprint` vs `decal-footprint-away` in R, C, D and X; `hdr` and `reactive` of `decal-footprint-unlit` vs
      `decal-footprint-away-unlit` (decision 12's "legacy mode" is the configuration U, review B1).
Ticket acceptance:
- [x] DEC-2's metric and threshold also on `guide-material` (roughness, metallic, occlusion) of `decal-footprint`, and on
      `decal-footprint-half` and `decal-footprint-mirrored`.
- [x] N3: `decal-footprint-unlit` with `--tile-resolve` and with `--adaptive-shading`: `decals.inactive_reason` = `"tile resolve"` /
      `"adaptive shading"` (03's strings, R27, review round 2 m2), "Decal tile mask" absent from `passes[]`, HDR 0 px against the same
      run with `--decals off`.
- [x] Readiness (R20): `decal-appear` without `--pipeline-sync` (above): all-or-nothing frames only, `deferred_frames_total >= 1`, no
      crash, `fallbackDraws == 0` (the marker never reaches `serve` before it is final).
- [x] Interim overflow (R28): `decal-footprint-overflow-undecorated` as stated in the path matrix.
- [ ] API + shader validation clean on `decal-footprint`; `GPU allocations` 0 in measured frames; report `decals.count_last == 3`,
      `deferred_frames_total == 0` under `--pipeline-sync` on the meshlet path. — open at the final battery (attempt 6): shader validation not run (RT rig, 22.38b1.e API layer only) and GPU allocations 0 not evidenced (capture runs report 84-85 one-shot readback allocations, no warmed twin)
- [x] Budget (decision 13, verbatim): "resolve + guides delta <= 0.6 ms" on `cost-decals` (rig and args file frozen by 37) at
      1920x1080 with the band tool's rotation (directive R24: 5 replicas, order reversed every replica, one quiet-gate window, A
      `cost-decals/bg=1`, B `cost-decals`): median over the replicas of the per-replica delta of the p50 of "Material resolve" +
      "Pre-resolve material lighting guides". Constant decals only here (textures: 39, 40 re-measure); 45 measures the row of record.
- [x] `tools/test_f16_reference_decal.py` green inside `ctest` (`f16_reference_decal_python`); its control (a reference with the box
      half extent 0.5 x 1.05) fails validation (b).

## Feasibility
DEC-1: rigs A and B run byte-identical pipelines (both have one table row) and identical scene buffers except the sphere material and
the tile mask. On a covered pixel A computes `base * 0 + decal * 1` per channel: `1 - w` is exactly 0, the products are exact, the sum
is the decal value bit for bit, also under contraction (`fma(base, 0, decal)`); B computes `factor x texel(1.0)`, the same float. The
clamp of roughness and the saturate of metallic receive equal inputs. From that statement on both sides execute the same machine code
on equal inputs, so guides and image are bit-equal. What prevents it: (1) occlusion — a material expresses occlusion only as `mix(1,
texel, strength)` (`material_shading.h:759`), not exact for a texel != 1, so DEC-1 runs with occlusion 1 and the occlusion channel is
gated through DEC-2 on `guide-material`; (2) a reference without any decal would run a pipeline with `DECALS` undefined: two
specialisations of one source are not bit-equal under fast maths (`shaders/materials/exact_math_begin.h:4-11`,
`material_shading.h:104-105, 728-732`) — hence rig B keeps a displaced decal; (3) DDGI and RT reflections shade secondary hits from
`materials[]` without decals (decision 10): the grey sphere of A and the red sphere of B differ in every bounce and reflection, so only
guides and `direct` are gated in D and X (decision 12). In D and X the point light makes `direct` non-zero; DI reads only
`GPUDISurface`, which is bit-equal on both sides.
DEC-2: guide albedo is float32, opacity 1 is exact, opacity 0.5 rounds once (<= 6e-8); the band absorbs the float32 / double
disagreement at boundaries. DEC-3: an uncovered pixel executes no decal assignment in the same pipeline.

## Identity
0 px (DEC-1) and 0 ULP (DEC-3), each within one resolve module: fast (base) module for every rig of this ticket (featureless).

## Determinism
Bit-reproducible with the same seed: ascending bit order, no atomics, no race (each pixel writes its own outputs).

## Cost
Estimate: per pixel one 8-byte mask read; per set bit a 48-byte row read and a box test; per covered pixel four blends. 0.15-0.35 ms
for resolve + guides on `cost-decals` at 1080p (estimate; budget 0.6 ms). D2 band: applicable — `material_shading.h` and
`visibility_resolve.metal` are compiled into Sponza's pipelines; expected 0 (descriptors unchanged, new statements behind
`kDecals`), measured with `tools/f16_band.py` (ticket 01a defaults: 5-replica paired rotation, median of the per-replica GPU p95
deltas <= 0.10 ms, absolute <= 16.67 ms, quiet gate). Struct growth: none here (`FrameConstants` 192 -> 200 B and the `SurfaceInput`
members are 02's); none on `GPUMaterial`, `GPUDISurface`, `RtPayload`, `RtPayloadLite`.

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync`)
Runner keys: 04 reserves the DEC-1..3 keys (pending until this ticket); this ticket binds `dec-equal-unlit`, `-clustered`, `-restir`,
`-ddgi`, `-rtrefl`, `dec-footprint`, `dec-outside` to the rigs above, removes `pending`, and registers the controls
`dec-equal-decals-off`, `dec-equal-after-guides`, `dec-footprint-scaled` and the variant keys below in the same commit. Launcher check
(R19): U has no lighting flag (temporal upscale, tile and adaptive resolve accepted, `src/core/launch_options.cpp:1334-1335,1360`);
C, R, D, X carry `--rt on` (`:1371-1372`); D's `--gi ddgi` has a non-legacy lighting mode (`:1424-1425`); X's `--reflections rt --ao rtao`
have `--rt on` (`:1364`); every rig has environment 0, so `--reflections off --lighting-denoise off` is accepted (`:1391`).
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
python3 -I tools/test_f16_reference_decal.py                                                        # seconds, no GPU
$F16 --run --expect green --only dec-equal-unlit --only dec-equal-clustered --only dec-equal-restir --only dec-equal-ddgi --only dec-equal-rtrefl   # 5 pairs, ~40 captures, ~8 min
$F16 --run --expect red   --only dec-equal-decals-off                                                 # HDR control on U, C, R: must differ (R21)
$F16 --run --expect red   --only dec-equal-after-guides                                               # guide control on C, R, D, X: must differ
$F16 --run --expect green --only dec-footprint --only decal-footprint-half --only decal-footprint-mirrored --only dec-outside   # ~50 captures, ~10 min
$F16 --run --expect red   --only dec-footprint-scaled                                                 # DEC-2 control (reference x 1.05)
$F16 --run --expect green --only decal-tile-inactive --only decal-adaptive-inactive --only decal-appear --only decal-footprint-overflow-undecorated
$F16 --run --expect green --family apple9 --only dec-equal-restir --only dec-equal-unlit --only dec-footprint          # ~5 min
# readiness without --pipeline-sync (not a runner key: the runner always adds --pipeline-sync), two runs of ~15 s
MTL_DEBUG_LAYER=1 python3 tools/gpu_lock.py build/release/phosphor --scene procedural --bench 2 --material-scenario decal-appear \
  --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi off --reflections off --ao off \
  --lighting-denoise off --resolution 1280x720 --frames 80 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync \
  --no-pipeline-archive --capture-linear-sequence build/f16-t38b1/appear-guide --capture-linear-signal guide-albedo \
  --report build/f16-t38b1/appear-guide.json                                    # and the same with --capture-linear-signal hdr
# budget (R24), quiet window, ~12 min; the args file of 37 and 01a's `--scene-args` / `--statistic p50` / `--pass` (all defined by 01a)
python3 -I tools/f16_band.py run --out build/f16-band/t38b1-cost --scene-args build/f16-args/cost-decals.args --statistic p50 \
  --pass "Material resolve" --pass "Pre-resolve material lighting guides" \
  --arm bg=build/release/phosphor,--material-scenario,cost-decals/bg=1 --arm decals=build/release/phosphor,--material-scenario,cost-decals
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base   # 0 px, ~3 min; again with EXTRA_ARGS=--debug-async-compute and --debug-graph-transients
python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact-38b1 && for f in build/f16-exact-38b1/*.pfm; do cmp "$f" build/f16-baseline/exact/$(basename "$f"); done   # 5 PFM, 0 ULP
python3 tools/gpu_lock.py tools/variant_check.sh build/release; python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base
python3 -I tools/f16_band.py run --out build/f16-band/t38b1 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor   # ~10 min, quiet window
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f15_check.py --run --expect green --binary build/release/phosphor --out build/f16-regress/f15-38b1   # 33 min; states equal to 01b
python3 tools/battery_pause.py --rest 120 --low 40 --high 60    # between blocks
```
GPU total about 1 h 50 min (f15_check included); battery pacing between blocks.

## Timebox and fallback
About 1.5 agent-days (review round 2 m16: five modes, readiness, Apple9, reference tool, ~1 h 50 GPU); not split in this round. If any capture of a scene without decals moves by one ULP after the site / hook edit (precedent `material_shading.h:104-105`):
restructure (decal inputs set only under `kDecals`, hook as a guarded block, no shared temporaries) until 0 ULP; never a new
baseline. If DEC-1 fails in a mode where it is argued: diagnose with `--debug-material-module exact-all`, no threshold change.

## Effect on existing checks
`visual_check` (8 benches, each graph debug flag), the F13/F14 corpus, `f15_check` (287 keys), Sponza D2: no pipeline carries constant
29 without a decal row, descriptors byte-identical (`git diff --exit-code 06750122 -- shaders/pipelines.mtl4-json`: unchanged in this
ticket), 0 px. Proof: `tests/test_pipeline_script` green; `tools/f16_exact.sh` five PFM byte-identical to `build/f16-baseline/exact`;
`f15_check` states equal to the 01b table; D2 band. The runners that pass `--tile-resolve` / `--adaptive-shading` run scenes without
decals: unaffected (N3).

## Out of this ticket
Exact module, binning classes, archive: 38b2. Overflow fragments and DI receivers, activation hitch: 38c. Textures, alpha, gradients:
39. Normals, emission: 40. Attachment, order: 41. Temporal: 42.

## Names cited from 03 (directive R1)
- Report field `decals.unapplied_overflow_frames_total` (R28; 0 from 38c on) and support ids `feature_lobes_not_modified_by_decals`,
  `volumetric_subsurface_walk_ignores_decal_base_color`, exactly as 03 lists them.

## Proposed additions (for the planner)
- Spec "Decals" (`spec.md:386-388`): the hook is two points (parameters before the feature blocks, 38b1; normal and emission after the
  tangent-frame block, 40) and runs in two of the four resolve kernels (tile and adaptive excluded by N3).

## Round 1 changes
B1 (modes U / C / R / D / X with environment 0 and no local light in U / C / R; `-legacy` dropped; DEC-3 HDR in U with the B1
argument; guide gates in R), B3 (band through `tools/f16_band.py` defaults, 5 replicas), M1 + N3 (adaptive edit removed; decals
inactive with `decals.inactive_reason` under `--tile-resolve` / `--adaptive-shading`, no launch refusal, acceptance 0 px vs
`--decals off`), M2 (DEC-1 row verbatim; `dec-equal-ddgi`, `dec-equal-rtrefl` gated on guides + `direct`, HDR published), M4 + N17
(Blocked by 01, 02, 03, 04, 37, 38a; not 05: the `decal` subcommand is self-contained), M15 + N16 (split: exact module, classes and
archive moved to 38b2), m3 (box corner recomputed: 0.495 m with R = R_y(30) R_x(20)), m4 (C needs `--rt on`), m5 (budget on
`cost-decals` with the `/bg=1` A arm), m18 (02's `SurfaceInput` member names; this ticket only fills them under `kDecals`), N2
(forced Apple9 per signal), N10 (MetalFX temporal on U only), N12 (capture names of 03), N15 (option and field names of 03), A1.

## Round 2 changes
- Review round 2 M2 / directive R21: the DEC-1 HDR keys of U, C, R get the `--decals off` arm as negative control
  (`dec-equal-decals-off`, `--expect red`, rig A with `--decals off` must differ from rig B); "after the guides" stays the control of
  the guide signals (`dec-equal-after-guides`); the former proposed addition is adopted and removed.
- Review round 2 M1 / directive R20: `decalsReady` includes 37's `decal_rects` / `decal_tile_mask` (and 41's `decal_rows_resolve`);
  the `DECALS` handles are requested without serving (`FeaturePipelines::request`) and the marker reaches `serve` only when final, so
  no fallback use is counted and no null compute pipeline is bound; 37's passes are present exactly when `decalsReady`; readiness
  acceptance without `--pipeline-sync`.
- Review round 2 m1 / directive R28: the interim overflow rule is stated honestly (overflow-drawn pixels undecorated before 38c,
  counted one frame late from the existing meshlet overflow counter into `decals.unapplied_overflow_frames_total`, not shippable
  alone); the "never a wrong image" claim is removed.
- Review round 2 m2 / R27: `inactive_reason` values are 03's `"tile resolve"` / `"adaptive shading"` everywhere.
- Review round 2 m3: `decal-appear` frame 59 is compared with the same rig under `--decals off` (same specialisation), frame 60 with
  `decal-footprint`.
- Review round 2 m4 / directive R24: the budget runs the band tool's rotation on `cost-decals` (no runner key `decal-cost-resolve`).
- Review round 2 m5: the feature-lobe and subsurface-walk exclusions cite 03's ids (`feature_lobes_not_modified_by_decals`,
  `volumetric_subsurface_walk_ignores_decal_base_color`).
- Review round 2 m6: the two hook points and the two (of four) resolve kernels are stated; the spec sentence is reported to the planner.
- Review round 2 m11 / R27: `tools/test_f16_reference_decal.py` is registered in ctest by this ticket.
- Review round 2 m16: re-estimated at 1.5 agent-days.
- N28: the D / X point light is confirmed by the directive (proposal removed). R4 / R6: Blocked by 01a and 01b. R19: every command
  checked against `src/core/launch_options.cpp` (`:1334-1335`, `:1360`, `:1364`, `:1371-1372`, `:1391`, `:1424-1425`).

## Round 3 changes
- Review round 3 M3 / directive S4: the readiness rule makes the all-lobes `DECALS` twin unreachable (`serve` returns the final
  specialised handle at `feature_pipelines.h:43`); the former hand-over of the `:41` / `:63-68` edits to 38b2 is removed (38b2 drops
  them too).
- Review round 3 m7: `--pass` is cited as 01a's option (round-2 late addition of 01a), not "requested".
- Review round 3 m8 / directive S13: Blocks = the reverse of the Blocked-by lines (38b2, 38c, 39, 40, 41, 42, 45, 46).
- Directive S14: the 1.5-day size is argued in the Status line with the split point 38b1a / 38b1b named.
- Checklist re-run: (2) hook points `material_shading.h:742-807, 993, 1299-1305`, sites `visibility_resolve.metal:158-184, 482-507`,
  serve slots 110 + so (`visibility_renderer.cpp:239-240`) and 200 (`direct_lighting_passes.cpp:127-128`) re-verified; (11) commands
  unchanged and accepted (`src/core/launch_options.cpp:1334-1335,1360,1364,1371-1372,1391,1424-1425`); (13) Blocked by unchanged.
