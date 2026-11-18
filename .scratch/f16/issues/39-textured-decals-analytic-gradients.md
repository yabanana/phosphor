# 39: Textured decals with analytic gradients (DEC-5)
Roadmap: F16.4   Blocked by: 38b — hook, rigs, guide captures (resolve and guides sites); 38c — only for the indexed-overflow column;
the 02 amendment requested by 37 — the frame block must carry the pixel-ray basis and the mip scale
Blocks: 40 (the normal texture uses these gradients)
Status: ready once 38b lands — the DEC-5 negative control needs an emulation (finding F8)

Objective: a decal samples its base-colour + alpha and occlusion-roughness-metallic textures at uv = decal.xy + 0.5 with explicit
gradients computed analytically from the pixel's ray differential and the plane of the geometric normal, identically at every
site; the textured result matches a trilinear reference (DEC-5), including across a depth discontinuity inside the footprint.

## Contracts touched
- `src/renderer/decal_math.h` (36): `decalPositionGradients(P, Ng, pixel, ray0, rayDx, rayDy)` -> dP/dx, dP/dy per pixel. The pixel
  ray is `r(x, y) = ray0 + (x + 0.5) rayDx + (y + 0.5) rayDy` (world space, unnormalised); with D = P - eye and the plane through P
  with normal Ng: `dP/dx = s rayDx - D (Ng . (s rayDx)) / (Ng . D)`, `s = (D . r) / (r . r)`; when `|Ng . D| < 1e-4 |Ng| |D|` (grazing)
  the gradients are clamped to one decal box per pixel (coarsest mip). `decalUvGradients(rows, dPdx, dPdy)` = (row0.xyz . dP,
  row1.xyz . dP) x mipScale. Doctests against central finite differences of the exact ray-plane intersection in double precision
  (10 000 random planes / pixels, relative error <= 1e-3 away from the grazing clamp).
- Frame block (amendment of 02): `ray0`, `rayDx`, `rayDy` (3 x float3) and `mipScale` = `exp2(mipBias)`, written by
  `DecalPasses::prepareFrame` (37) from the inverse of `FrameConstants::viewProjection` at render size. Reason: the resolve scales its
  UV gradients by `exp2(p.mipBias)` (`shaders/visibility_resolve.metal:169-171`), the fragments by `exp2(temporal.mipBias)`
  (`shaders/forward_surface.inc:138-139`); the hook sees neither parameter block, only `FrameConstants`.
- `shaders/decal_apply.h` (38b): `constexpr sampler kDecalSampler(filter::linear, mip_filter::linear, address::clamp_to_edge)` — no
  anisotropy (the reference's rule), clamp (no wrap at the box border); `textures[index].tex.sample(kDecalSampler, uv, gradient2d(dx,
  dy))` through the bindless table every site already binds (`shaders/material_shading.h:32-34, 89-94`). `w = opacity x baseColor.a x
  texel.a`; colour = `baseColor.rgb x texel.rgb`; ORM texel: R occlusion, G roughness, B metallic (02), each times its factor.
- Inputs per site (set by 38b / 38c, no new statement here): the resolve and the guides kernel pass the exact triangle normal
  `cross(w1 - w0, w2 - w0)` (`visibility_resolve.metal:182`, `:506`); the overflow fragments pass `cross(dfdx(worldPos),
  dfdy(worldPos))` (`forward_surface.inc:89` construction). The fragments have no analytic triangle normal (finding F13): that cross
  product is a raster derivative of an interpolant of ONE triangle, so it never crosses a depth discontinuity, but it is not the
  "no raster derivative" of decision 09.
- Debug variant for the negative control: `DECALS` bit 9 (`DECALS_DEBUG_QUAD_DERIVATIVES`, `--debug-decals-corrupt
  quad-derivatives`), resolve kernels only: decal UV differences between the pixel and its 2x2-quad partners (x ^ 1, y ^ 1), the
  partner's world position rebuilt from ITS visibility sample by a helper factored out of `resolveVisibilityPixel` (`:126-159`).
  Compiled only when the control runs (never archived, never served in product runs).
- Pipeline descriptors: none new in product runs (same `DECALS = 1` pipelines; the code inside changes). Archive: no descriptor
  change; the metallib is rebuilt. Graph passes, barriers, graph key: unchanged.
- Consumers: the same as 38b (the decal's colour, roughness, metallic, occlusion now vary per pixel); proof = DEC-5 on `guide-albedo`
  and `guide-material`, DEC-1's pair re-run with a 1x1 texture (below).

## F16 path matrix
- meshlet: DEC-5. indexed overflow: `tools/f16_decal_overflow_check.sh ... decal-textured`: DEC-6 metric reported; gate applicability
  is a proposed addition (the two paths feed different normals into the gradient: rounding-level LOD differences).
- forced Apple9: `decal-textured` with `--force-family apple9`: same verdict, `fallbackDraws == 0`.
- `--rt on/off`: N/A for the gate (guide capture, legacy lighting, `--rt off`); one `--rt on --lighting restir` capture of the rig
  shows `guide-albedo` 0 ULP against the legacy run (the hook does not depend on lighting).
- reconstruction: native. MetalFX temporal (unlit path, jittered): `guide`-free check — HDR of `decal-textured-unlit` reported at
  render scale 1; the mip scale follows `mipBias`: `decal-textured` with the temporal upscaler's bias must select the reference LOD
  shifted by `mipBias` (reference takes the bias from the report). Reactive mask: unchanged (38b). MetalFX denoised: N/A (same guides).
- fog / atmosphere / clouds: N/A — gate on guides, written before them.
- mirrored instances: `decal-textured-mirrored` (floor instance scaled (-1, 1, 1)): DEC-5 (the decal's uv is world-anchored).
- runtime activation: N/A — no new pipeline or pass (38c's hitch test covers activation).
- partial render: N/A — no geometry.
- async-compute and graph-transients: `decal-textured` with each flag: `guide-albedo` 0 ULP against the plain run.
- scenes without the feature: unchanged pipelines (0 px), as in 38b.

## Fixture (stage, camera, lights of 38b; 1280x720, 128 frames, seed 1, legacy lighting, `--pipeline-sync`)
Texture T1, 256 x 256 RGBA8, procedural at load (no file): with u, v = (texel + 0.5) / 256, s(t) = clamp(4 sin(8 pi t), -1, 1),
c = 0.5 + 0.25 s(u) s(v): R = c, G = 1 - c, B = 0.5 (stored sRGB-encoded), A = 1 - smoothstep(0.42, 0.48, |(u, v) - 0.5|) (linear).
Texture T2 (ORM), 256 x 256, linear: R = 0.5 + 0.5 u, G = 0.2 + 0.6 v, B = step(0.5, u). Mips: the engine's `generateMipmaps`
(`src/platform/metal/metal_texture_manager.cpp:96`).
- `decal-textured`: D1 floor, centre (0, 0, 0.5), size (2.0, 2.0, 0.6), R_y(20 deg) R_x(-90 deg) (LOD about 0..1); D2 floor far,
  centre (-1.5, 0, -1.2), size (3.0, 3.0, 0.6), R_x(-90 deg) (LOD about 1..2.5); D0 magnified, centre (1.2, 0, 1.8), size (0.3, 0.3,
  0.6), R_x(-90 deg) (LOD < 0); D3 over a step: receiver box 1.0 x 0.5 x 1.0 centred (2.2, 0.25, 0.3), decal centre (2.2, 0.3, 0.5),
  size (1.6, 1.6, 1.4), R_x(-90 deg): its footprint holds the box top, the floor around it and the depth edge between them.
  All four: T1 + T2, factors 1, opacity 1, channels colour | roughness | metallic | occlusion. 4 decals.
- `decal-textured-1x1`: DEC-1 rig A of 38b with a 1 x 1 white base-colour texture and a 1 x 1 white ORM texture on the decal.

## Reference
`tools/f16_reference.py decal --textured`: inputs = the `--export-reference` snapshot (camera; the device mip chain of T1 / T2 as
read back, `metal_texture_manager.cpp:66-75`), the rig constants, and the engine's `--capture-linear-signal shadow-position` capture
(RGBA32F world position) as the declared source of WHICH surface a pixel shows (so no band is needed at the depth edge). Per pixel,
in double precision: the analytic plane of that surface, uv, analytic uv gradients (closed-form derivative of the ray-plane
intersection), LOD = log2(max(|(du/dx W, dv/dx H)|, |(du/dy W, dv/dy H)|)) + mipBias clamped to the chain, trilinear between the two
levels, bilinear with clamp-to-edge inside a level, sRGB decode before filtering as exported; blend over the receiver.
No noise. Modelled approximations: isotropic trilinear filtering (the declared sampler), 8-bit texels.
Independent validation: (a) D0 (magnified, level 0 only: no LOD rule involved) must match within p99 <= 0.5 %; (b) with T1 replaced
by a constant texture the reference equals the DEC-2 reference exactly; (c) the reference LOD of D1 at the image centre equals the
value computed by hand from the camera distance and the texel density in the ticket's log.

## Gates (frozen before measurement; verbatim from decisions/12)
- [ ] DEC-5 texture | procedural textured decal, reference with the same trilinear rule | `e` inside the footprint | p99 <= 2 % —
      negative control: raster derivatives instead of analytic ones at a depth discontinuity (2x2 blocks must appear). Realised as
      `--debug-decals-corrupt quad-derivatives` (see Feasibility). ROIs, declared now: (i) each footprint minus a 1-pixel band at the
      box boundary; (ii) ROI_edge = pixels of D3's footprint that have a 2x2-quad partner on the other surface (from the position
      capture). The gate must hold on (i) and (ii); the control must exceed 2 % (p99) on (ii) and show LOD blocks there.
      `e` is decision 12's relative error on linear luminance of `guide-albedo`, floor 0.05 x mean_ROI.
Ticket acceptance:
- [ ] The same metric and threshold on `guide-material` (roughness, metallic, occlusion from T2).
- [ ] `decal-textured-1x1` A against rig B: 0 px in `-legacy` and `-restir` (a white texel leaves DEC-1's exactness: `value x 1.0`).
- [ ] Doctests of `decalPositionGradients` / `decalUvGradients` (control: gradients computed without the plane term must fail).
- [ ] Alpha edge of T1: no pixel outside the alpha disc differs from the `-away` capture (0 ULP where texel.a == 0).
- [ ] API + shader validation clean; `GPU allocations` 0; budget of 38b re-measured on `decal-cost-64` with T1 / T2 bound
      (still "resolve + guides delta <= 0.6 ms").

## Feasibility
The gradients are exact derivatives of the surface the pixel shows, so nothing changes at the depth edge: ROI_edge behaves like the
interior. Error sources against the reference: the GPU's LOD computation for `gradient2d` (implementation defined in its last bits),
8-bit weights of the bilinear filter (<= 1/256 of the local contrast, 0.5 on T1: 0.2 %), LOD fraction quantisation (assume 1/256
level: negligible), float32 gradients (1e-6). T1 is band limited (ramps of about 10 texels), so one mip level changes a texel by at
most about 15 %; a LOD disagreement of 0.1 level stays below 2 %. The control: a quad partner on the other surface gives a uv jump
of order 0.1-1 per pixel, i.e. LOD 4-8 instead of 0-1, a change of tens of percent on T1 in ROI_edge.
What decision 12's wording cannot be: the resolve and the guides kernel are compute kernels (no raster derivative exists there), and
in the overflow fragments `dfdx` of a decal uv is evaluated per triangle with helper lanes on the same triangle, so it shows no
2x2 block at a depth discontinuity either; the artefact belongs to decals reconstructed from a depth buffer. The control therefore
EMULATES hardware quad differences in the resolve (finding F8). A 1-pixel exclusion band at the depth edge would remove exactly the
pixels the control changes, hence the position capture as input and no band there.

## Identity
Declared statistical bound (p99 <= 2 %), fast module (featureless rig). `decal-textured-1x1`: 0 px, same module on both sides.

## Determinism
Bit-reproducible (same seed and order); the reference is deterministic.

## Cost
Estimate: two texture samples per covering decal per site (+ one in 40), about +0.1 ms on `decal-cost-64` at 1080p; budget (decision
13) resolve + guides delta <= 0.6 ms. D2 band: N/A beyond 38b (code behind `kDecals`; Sponza's pipelines unchanged); the frame block
grows by 40 B per frame. Struct growth: none on frozen structs other than the frame-block amendment.

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync`)
Runner key `dec-texture` (reserved by 04, pending until 39) is bound to `decal-textured`; the other keys are registered here.
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
ctest --test-dir build/release -R "decal" --output-on-failure
$F16 --run --expect green --only decal-textured --only decal-textured-mirrored --only decal-textured-1x1-legacy --only decal-textured-1x1-restir   # ~4 min
$F16 --run --expect red --only decal-textured-quad-derivatives       # control: must exceed on ROI_edge (exit 3 if it does not)
python3 tools/gpu_lock.py zsh tools/f16_decal_overflow_check.sh build/release/phosphor build/f16-decal-overflow/textured decal-textured   # reported
$F16 --run --expect green --only decal-cost-64-textured              # quiet machine
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
```

## Timebox and fallback
One day. If the GPU's `gradient2d` LOD disagrees with the reference rule beyond the gate on interior pixels (validation (a) passing):
the hook computes the LOD itself with the reference's formula and samples with `level(lod)` (still isotropic trilinear, now fully
specified); the threshold stays. If the quad-derivative emulation does not fit the day, the ticket closes partial with the control
missing — a gate without its control is not a pass.

## Effect on existing checks
Scenes without decals: no decal code in their pipelines, descriptors byte-identical, 0 px on `visual_check`, the F13/F14 corpus and
`f15_check`; proof as in 38b (`tools/f16_exact.sh`, archive diff empty for this ticket). DEC-1/2/3 of 38b are re-run and must hold.

## Out of this ticket
Normal texture and emission: 40. Anisotropic filtering of decals: not planned (declared: isotropic). A texture atlas: not needed
(bindless handles). Angle fade (`angleFadeStart/End` of `GPUDecal`): applied here as a factor on `w` from `Ng` and the projector
axis only if the planner confirms the rule (open question: no decision defines the fade curve or its gate).

## Proposed additions (for the planner)
- DEC-5's negative control as worded is not realisable; the emulation above, or "gradients forced to zero on a minified decal", needs
  the planner's choice. The ROI_edge definition and the use of the engine's position capture should be added to decision 12.
- A bound for textured decals under forced overflow (DEC-6 was argued for constant decals).
- Angle fade has fields in `GPUDecal` and no rule, fixture or gate.
