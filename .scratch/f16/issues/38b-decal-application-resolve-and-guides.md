# 38b: Decal application in the resolve and guides kernels: colour, roughness, metallic, occlusion (DEC-1, DEC-2, DEC-3)
Roadmap: F16.4   Split from index ticket 38 (38a capture seam, 38b compute sites, 38c indexed-overflow sites).
Blocked by: 37 — tile mask and frame block; 38a — guide captures; 02 — `DECALS` = 29 and the constant limit 12;
03 — `--decals`, report; 04 — validation bench class and `tools/f16_check.py` (the index lists 37 only: finding)
Blocks: 38c, 39, 40, 41, 42
Status: ready once the blockers land — DEC-1 is reachable as written in three of five lighting modes only (finding F1 below)

Objective: with decals active, `applyDecals` inside `shadeSurface` modifies base colour, roughness, metallic and occlusion in every
visibility-resolve kernel (both maths modules) and in `material_lighting_guides`, so the image and every guide reader see one
surface; gates DEC-1, DEC-2, DEC-3 on the meshlet path. An overflow frame stays undecorated until 38c (declared in the status line).

## Contracts touched
- `shaders/variants.def`: `reserved DECALS uint 29` is added by 02; this ticket gives it its values. Undefined => `kDecals == 0` => no decal code
  (generator rule `tools/variant_gen/variant_gen.cpp:272-279`, `variants.def:22-26`); 1 = apply; bits 8-9 = debug variants of 39/40.
- `src/renderer/gpu_types.h:98-100`: host-only `FEATURE_UNION_DECALS = 1u << 29` (disjoint from `MATERIAL_FEATURES_ALL`, bits 30, 31).
- `src/pipeline/forward_variants.h/.cpp`: `withDecals(desc)` (pattern `withTextureTransform`, `forward_variants.cpp:118`).
- `src/platform/metal/feature_pipelines.h`: the marker rides the mask at `:41`, is applied at `:80-81`, and `requestBoth` (`:63-68`)
  forwards every marker (today `:67` forwards only TEXTURE_TRANSFORM). A featureless decal scene has mask = marker only:
  `withMaterialFeatures(desc, 0)` returns the base-module kernel (`forward_variants.cpp:103-104`) + `DECALS`.
- `src/platform/metal/visibility_renderer.cpp`: `shadeMask` (`:209`) gains the marker; served handles: generic / adaptive (`:239`),
  legacy classes (`:228-238`), tile (`:248-253`), class bins (`binPipeline`, `:100-123`: key bit 61 and `withDecals` in `describe`).
- `src/platform/metal/direct_lighting_passes.cpp:127-128`: `shadeUnion` gains the marker (guides kernel, slot 200).
- `shaders/material_shading.h`: `SurfaceInput` (`:36-52`) gains defaulted fields `decalSite = false`, `decalPixel`, `decalSlot = ~0u`,
  `decalNg` (geometric normal, unnormalised); new `shaders/decal_apply.h` included before `shadeSurface` (`:713`), inside the
  exact-maths region (`:35` .. `:1415`); the hook call sits after the base parameters (`:757-759`) and the layer block (`:775-805`),
  before the feature blocks (`:807`): `if (kDecals != 0u && in.decalSite) applyDecals(in, frame, textures, baseColor, roughness,
  metallic, occlusion)`. Inputs it reads: the frame block through the address in `FrameConstants` (precedent: `materialExtensions`,
  `vertexColors`, `src/renderer/gpu_types.h:487-513`; the resolve's argument table is full, 18 buffers, `visibility_renderer.cpp:91`),
  the `DECAL_MASK_WORDS` words of tile `decalPixel / DECAL_TILE`, rows in ascending bit order (bounded: <= `DECAL_MAX`),
  `decalInside(decalLocal(row, worldPos))`, channels by `GPUDecal::flags` (`DECAL_CHANNEL_*`).
  Blend per enabled channel, in table order: `p = p * (1 - w) + d * w`, `w = opacity x baseColorFactor.a` (texture alpha: 39).
  Never `mix` (it is `x + (y - x) a`, not exact at a = 1). A pixel that no decal covers executes no assignment. Roughness is
  re-clamped to [0.04, 1] and metallic saturated as at `:757-758`. Feature lobes (coat, sheen, ...) are not modified (declared).
- `shaders/visibility_resolve.metal`: `resolveVisibilityPixel` fills the four fields after `:173` (`pixel`, `candidate.slot` `:126-127`,
  the cross product already computed at `:182`); `material_lighting_guides` after `:497` (`pixel`, `candidate.slot` `:456`, cross at
  `:506`). `visibility_adaptive` (`:313-335`): `coarse` is also false when the tile's mask is non-zero (a reused `ShadingResult`
  would smear a decal over the 2x2 group). `visibility_tile` (`:376-405`) needs nothing (it calls `resolveVisibilityPixel`).
- Exact module: no second copy to edit. `shaders/material_passes_exact.metal:10-12` re-includes the whole file in `phx_exact`; the
  hook is inside the exact region, `decal_math.h` is included between `exact_pragma_on.h` / `exact_pragma_off.h` like
  `layer_blend.h` (`material_shading.h:4-7`). Only `visibility_resolve` / `visibility_lit_resolve` have an exact twin
  (`src/pipeline/forward_variants.cpp:86-89`): `material_lighting_guides` always runs fast maths (F15 state, unchanged).
  `--debug-material-module fast|exact|exact-all` keep their meaning for the DECALS pipelines.
- Legacy forward path: `shaders/forward_plain.inc:63-68` also calls `shadeSurface`; its `SurfaceInput` keeps `decalSite = false` and
  its pipelines never receive `DECALS` (not added by `PipelineCache::request`, unlike SPECULAR_MS): declared exclusion, byte-stable.
- Readiness, all or nothing: decals are applied in a frame only when every site pipeline of the frame is final (resolve handles in
  use, guides kernel; from 38c also the two raster pipelines); otherwise every site serves its DECALS-free handle and
  `decals.deferred_frames_total` counts the frame (decision 11: "decals are not applied; nothing falls back to a wrong image silently").
- Graph: "Material resolve" (`visibility_renderer.cpp:557-576`) and "Pre-resolve material lighting guides"
  (`direct_lighting_passes.cpp:256`) add `b.read(decals.masksRef(), Usage::ShaderRead, StageDispatch)` while active (queue-order
  Dispatch barrier after "Decal tile mask"). Graph key: `decalResources` (37) also flips with the active state.
- Pipeline descriptors added (all = existing descriptor + constant 29 = 1): `visibility_resolve`, `visibility_lit_resolve` (base
  module), their four legacy-class variants each (constant 21), `phx_exact::visibility_[lit_]resolve` union-specialised and all-lobes
  for the one feature rig, `material_lighting_guides`, `visibility_adaptive`, `visibility_tile`. Targeted archive update: harvest the
  rigs below, `tools/filter_pipeline_harvest.py RAW --constant 29 --skip-present shaders/pipelines.mtl4-json --output KEPT`, merge,
  `jq -S`; expected <= 24 descriptors (phase budget 2663 -> <= 2876). Class bins with `DECALS` (binning on + features + decals) are
  compiled on demand and not archived: `tools/material_class_archive.py` only accepts planned class pipelines (finding).
- Consumers of the changed data, and the proof that each sees the decal:
  | data | readers | proof |
  |---|---|---|
  | resolve outputs 0-3 (HDR, normal + roughness, diffuse and specular albedo; `visibility_resolve.metal:186-194`) | reflection composite, atmosphere / cloud / fog, post; MetalFX denoised guides (`src/app/engine.cpp:2425-2428`); adaptive history | DEC-1 image; `resolve-normal` capture |
  | `GPUDISurface` albedo / roughness / metallic / occlusion (`:508-517`) | `restir_common.h:158-182, 279-289`, `restir_di.metal`, `light_cluster.metal`, `reflections.metal:102-136, 324, 364-375`, `reflection_probes.metal:157-160`, `reflection_composite.metal:105-131, 196-211`, `ao.metal`, `denoise.metal:120-149`, `reflection_lobe.h:80, 165`, `lighting_checks.metal` | DEC-1 in the mode that runs the reader (ReSTIR, clustered, RT reflections + AO + custom denoise, probes) + `guide-*` captures equal on both sides |
  | lobe guide (`:518`) | lobe kernels | unchanged by decals (feature parameters are not decal channels): `--debug-lobe-guide 1` PASS on the feature rig |
  | motion, reactive mask, depth | reconstruction | not written by the hook (0 ULP in DEC-3 captures) |

## F16 path matrix
- meshlet: every gate below. indexed overflow: 38c (until then an overflow frame serves DECALS-free pipelines at every site).
- forced Apple9: `decal-equals-material-restir` pair and `decal-footprint` with `--force-family apple9`: same verdicts, `fallbackDraws == 0`.
- `--rt on/off`: legacy and unlit run `--rt off`; ReSTIR, clustered, DDGI, RT reflections run `--rt on`.
- reconstruction: native in every gate. MetalFX temporal (unlit visibility path, jitter on): `decal-equals-material-unlit` pair with
  `--upscaler temporal`, 0 px; reactive mask capture (`--capture-linear-signal reactive`) equal with and without the decal (a static
  decal raises nothing; moving decals: 42). MetalFX denoised: the pair with `--lighting-denoise metalfx`: `resolve-normal` and HDR reported,
  gated only on the guide captures (determinism of the scaler is not established).
- fog / atmosphere / clouds: the ReSTIR pair with `--atmosphere on --fog on --clouds on`: 0 px.
- mirrored instances: `decal-footprint-mirrored` (floor instance scaled (-1, 1, 1)): DEC-2 unchanged.
- runtime activation: `decal-appear` with `--pipeline-sync`: frame 59 equals the no-decal capture, frame 60 the decal capture
  (`--capture-linear-frame`); without `--pipeline-sync`, frames 60-75: the footprint in `guide-albedo` and in the HDR appear in the
  same frame (all-or-nothing rule), `decals.deferred_frames_total` reported.
- partial render: N/A — compute kernels submit no geometry.
- async-compute and graph-transients: `decal-footprint` with each flag: self-check green, `guide-albedo` 0 ULP against the plain run.
- scenes without the feature: see "Effect on existing checks".

## Fixture (rigs added to `TransparencyValidation` of 04, `--bench 2 --material-scenario NAME`; 1280x720, 128 frames, capture of frame 127, `--lighting-seed 1`, `--fixed-timestep`, `--pipeline-sync`)
Stage: floor y = 0, x,z in [-4, 4] (32 x 32 quads); wall z = -2, x in [-4, 4], y in [0, 4]; both base colour (0.5, 0.5, 0.5), roughness
0.8, metallic 0, no texture. Camera (0, 2.5, 4.0) -> (0, 0.5, 0), fovY 60 deg, near 0.1. Sun: direction normalize(-0.4, -1.0, -0.3),
colour 1, intensity 3. Point light: (1.5, 2.0, 1.0), colour (1.0, 0.9, 0.8), intensity 20, range 10. Declared environment 0.5.
- `decal-equals-material` (A) / `-ref` (B): sphere radius 0.5 at (0, 1.2, 0), 128 x 64 segments. A: sphere material = stage grey;
  one decal, centre (0, 1.2, 0), size (1.1, 1.1, 1.1), rotation R_y(30 deg) R_x(20 deg), colour (0.8, 0.2, 0.1), roughness 0.35,
  metallic 0 (variant `-metal`: 1), occlusion 1, channels colour | roughness | metallic | occlusion, opacity 1 (lowest box corner at
  y = 0.247: the floor is untouched). B: sphere material = those parameters; the same decal entity displaced to (0, -50, 0), so
  the table still has one row and both sides run the SAME pipelines. Modes: `-unlit` (visibility path, no lighting flag);
  `-legacy` (`--rt off --shadows off --lighting legacy --gi off --reflections off --ao off`); `-restir` (`--rt on --shadows rt
  --lighting restir --lighting-denoise custom`); `-clustered` (`--lighting clustered`); `-ddgi` (restir + `--gi ddgi`);
  `-rtrefl` (restir + `--reflections rt --ao rtao`); `-probes` (restir + `--reflections probes`).
- `decal-features` (A/B): the same with a clearcoat sphere material (feature union != 0: exact-module resolve), modes legacy, restir.
- `decal-footprint`: three decals, opacity 1: D1 centre (0.3, 0, 0.4), size (1.5, 1.0, 0.6), R_y(25 deg) R_x(-90 deg), colour
  (0.1, 0.6, 0.9), roughness 0.2, metallic 1, occlusion 0.5; D2 on the wall, centre (-1.5, 1.5, -2.0), size (1.0, 1.0, 0.4), identity,
  colour (0.9, 0.8, 0.1), colour channel only; D3 across the corner, centre (2.0, 0.2, -1.9), size (1, 1, 1), R_x(-45 deg), colour
  (0.7, 0.1, 0.7). Variants: `-half` (opacity 0.5), `-mirrored`, `-away` (the three decals displaced by (0, -50, 0)). Mode: legacy.
- `decal-appear`: `decal-footprint` whose decal entities are created at frame 60.

## Reference
DEC-1: the engine itself (rig B). DEC-2: `tools/f16_reference.py decal` (file created by 05; the decal part is self-contained):
pixel-centre rays from the camera of the `--export-reference` snapshot, double precision, analytic planes, rows from the rig
constants (not from the engine table), blend in table order; outputs expected albedo / roughness / metallic / occlusion and the band
mask (pixels within 1 pixel of a footprint boundary or of a plane boundary). No noise. Modelled approximations: none (constant
decals on planes). Independent validation: on `-away` the reference must equal the engine's `guide-albedo` on 100 % of the ROI; the
pixel count of each footprint must match the closed-form projected area within 0.5 %. DEC-3: rig `-away`.

## Gates (frozen before measurement; verbatim from decisions/12)
- [ ] DEC-1 decal = material | reference: the same object with the decal's parameters as its material | image, every lighting
      mode, same seed | 0 px — negative control: decal applied after the guides (`--debug-decals-corrupt after-guides`: guides kernel
      served without `DECALS`); expected: `image_diff` > 0 px in ReSTIR, clustered, RT reflections, probes; the control cannot fail
      in `-unlit` / `-legacy` with reflections and AO off (no guide reader runs): there it is not evaluated (runner exit 3 guard off).
- [ ] DEC-2 footprint | analytic projection of the box on planes, constant decal | albedo guide inside the footprint minus a
      1-pixel band | max abs <= 2^-10 — negative control: box scaled by 1.05 in the reference; expected max abs >= 0.3.
- [ ] DEC-3 outside | capture without the decal | pixels outside the footprint plus a 1-pixel band | 0 ULP — negative control:
      none (identity). Signals judged: `guide-albedo`, `guide-normal`, `guide-material`, `guide-emission`, `resolve-normal`,
      `reactive` in every mode; `hdr` in `-legacy` only (finding F10).
Ticket acceptance:
- [ ] DEC-2's metric and threshold also on `guide-material` (roughness, metallic, occlusion), `-half`, `-mirrored`.
- [ ] `decal-features`: 0 px in legacy and restir with the exact module; `--debug-lobe-guide 1` PASS.
- [ ] Adaptive (`--adaptive-shading`) and tile (`--tile-resolve`) unlit runs of `decal-footprint`: 0 px against the generic unlit resolve.
- [ ] API + shader validation clean on `decal-footprint`; `GPU allocations` 0 in measured frames; report `decals.count_last == 3`,
      `deferred_frames_total == 0` under `--pipeline-sync`.
- [ ] Budget (decision 13, verbatim): "resolve + guides delta <= 0.6 ms" on `decal-cost-64` (37) at 1920x1080, `--decals on` vs `off`.

## Feasibility
DEC-1: rigs A and B run byte-identical pipelines (both have one table row) and identical scene buffers except the sphere material and
the mask. On a covered pixel A computes `base * 0 + decal * 1` per channel: `1 - w` is exactly 0, the products are exact, the sum is
the decal value bit for bit, also under contraction (`fma(base, 0, decal)`); B computes `factor x texel(1.0)`, the same float. The
clamp of roughness and the saturate of metallic receive equal inputs. From that statement on both sides execute the same machine code
on equal inputs, so guides and image are bit-equal, in either maths module. What prevents it: (1) occlusion — a material expresses
occlusion only as `mix(1, texel, strength)` (`material_shading.h:759`), not exact for a texel != 1, so DEC-1 runs with occlusion 1
and the occlusion channel is gated through DEC-2 on `guide-material`; (2) a reference without any decal would run a pipeline with
`DECALS` undefined: two specialisations of one source are not bit-equal under fast maths (measured in F15:
`shaders/materials/exact_math_begin.h:5-7`, `material_shading.h:104-105, 728-732`) and the guides kernel has no exact twin — hence
rig B keeps a displaced decal (finding F2); (3) DDGI and RT reflections shade secondary hits from `materials[]` without decals
(decision 10): the grey sphere of A and the red sphere of B differ in every bounce and reflection, so the image cannot be equal in
`-ddgi`, `-rtrefl`, `-probes` (finding F1). Reported there: guide captures and the `direct` signal (expected 0 ULP).
DEC-2: guide albedo is float32, opacity 1 is exact, opacity 0.5 rounds once (<= 6e-8); the band absorbs the float32 / double
disagreement at boundaries. DEC-3: an uncovered pixel executes no decal assignment in the same pipeline.

## Identity
0 px (DEC-1) and 0 ULP (DEC-3), each within one resolve module: fast for the featureless rigs, exact for `decal-features`.

## Determinism
Bit-reproducible with the same seed: ascending bit order, no atomics, no race (each pixel writes its own outputs).

## Cost
Estimate: per pixel one 8-byte mask read; per set bit a 48-byte row read and a box test; per covered pixel four blends. 0.15-0.35 ms
for resolve + guides on `decal-cost-64` at 1080p (estimate; budget 0.6 ms). D2 band: applicable — `material_shading.h` is compiled
into Sponza's pipelines; expected 0 (descriptors and code unchanged), measured with `tools/f16_band.py` of ticket 01 (three A/B/A against
main 06750122, <= 0.10 ms). Struct growth: `FrameConstants` 192 -> 200 B (amendment of 02 requested by 37; assert at `gpu_types.h:515`), `SurfaceInput`
(shader only); none on `GPUMaterial`, `GPUDISurface`, `RtPayload`, `RtPayloadLite`.

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync`)
Runner keys: 04 reserves `dec-equal`, `dec-footprint`, `dec-outside` (pending until 38); this ticket binds them to the rigs above,
removes `pending`, and registers the per-mode and variant keys used below (same commit as their controls).
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
$F16 --run --expect green --only decal-equals-material-unlit --only decal-equals-material-legacy --only decal-equals-material-restir \
     --only decal-equals-material-clustered --only decal-features-legacy --only decal-features-restir       # 12 captures, ~5 min
$F16 --run --expect green --only decal-footprint --only decal-footprint-half --only decal-footprint-mirrored --only decal-outside
$F16 --run --only decal-equals-material-ddgi --only decal-equals-material-rtrefl --only decal-equals-material-probes   # F1: reported
$F16 --run --expect green --only decal-cost-64        # quiet machine, 1920x1080, 384 frames per arm
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base   # also EXTRA_ARGS=--debug-async-compute, --debug-graph-transients
python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact-38b && cmp build/f16-exact-38b/*.pfm against build/f16-baseline/exact   # 5 PFM, 0 ULP
python3 tools/gpu_lock.py tools/variant_check.sh build/release; python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base
python3 -I tools/f16_band.py run --out build/f16-band/t38b --arm base=build/f16-base/phosphor --arm new=build/release/phosphor   # ~5 min, quiet window
python3 tools/battery_pause.py --rest 120 --low 40 --high 60    # between blocks
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f15_check.py --evaluate --expect green      # states unchanged after a --run
```

## Timebox and fallback
One day. If any capture of a scene without decals moves by one ULP after the `SurfaceInput` / hook edit (precedent
`material_shading.h:104-105`): restructure (decal inputs in a separate defaulted argument, hook as a guarded block) until 0 ULP;
never a new baseline. If DEC-1 fails in a mode where it is argued: diagnose with `--debug-material-module exact-all`, no threshold change.

## Effect on existing checks
`visual_check` (8 benches, each graph debug flag), the F13/F14 corpus, `f15_check` (287 keys), Sponza D2: no pipeline carries
constant 29, descriptors byte-identical, 0 px. Proof: the archive diff contains only added entries with constant 29;
`tests/test_pipeline_script` green; `tools/f16_exact.sh` five PFM byte-identical to `build/f16-baseline/exact`; D2 band.

## Out of this ticket
Overflow fragments and DI receivers, hitch: 38c. Textures, alpha, gradients: 39. Normals, emission: 40. Attachment, order: 41. Temporal: 42.

## Proposed additions (for the planner)
- DEC-1 needs a rule for modes with secondary-hit shading (F1), and the reference side must be allowed to keep a non-covering decal (F2).
- DEC-3 needs its signals named (F10): guides in every mode, HDR only where no spatial reuse, denoiser or screen-space reader runs.
- Report field `decals.deferred_frames_total`; a rule for decals under `--adaptive-shading` (here: no reuse in decal tiles).
