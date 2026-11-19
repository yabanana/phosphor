# 09: Deferred decals on the visibility buffer

Type: research
Status: resolved (owner 2026-11-19: F1–F4 and D3 as recommended)
Blocked by: 11

## Question

Where is a decal applied so that the resolve, the DI/GI guides, the indexed
overflow path, the denoisers and the MetalFX guides all see the same modified
surface; how are decals culled, ordered, filtered and blended; what happens to
the F15.2 pipeline classes?

## Facts

- Albedo, normal, roughness and metallic of a pixel are produced by
  `shadeSurface` (`shaders/material_shading.h:713`) at three lit-path sites:
  `resolveVisibilityPixel` (`shaders/visibility_resolve.metal:183`),
  `material_lighting_guides` (`:507`) and the indexed-overflow fragments
  (`shaders/forward_surface.inc:147,186,217`). DI, GI, reflections and the
  custom denoiser read the `GPUDISurface` buffer written from the guides
  kernel; MetalFX denoised reads the resolve's guide textures (code map 2,
  section 4 and fact g). The F13.1 overflow-emission defect came from one site
  diverging.
- The resolve has analytic barycentric derivatives
  (`src/renderer/visibility_math.h:37-71`); forward pipelines diverge between
  generic and specialised variants when raster derivatives are used (OPT-2.0).
- `GPUDISurface` has no free word; `GPUMaterial` has no padding
  (`src/renderer/gpu_types.h:1011-1023,107-124`).
- Published practice: decals applied in the shading loop from a per-cluster or
  per-tile list ("0 drawcalls", own derivatives that "work across geometry
  edges and depth discontinuities": idTech 666; a 64-decal bit mask per
  cluster iterated in index order with analytic UV gradients from the surface
  position gradients: MJP); hardware 2×2 derivatives cause block artefacts at
  edges (Unreal) (`research/refraction-temporal-particles-decals.md` E.1–E.5).
- Normals: the surface-gradient framework treats a decal projector as a volume
  bump map, `grad = d.x · axisX + d.y · axisY`, accumulated over decals and
  projected once on the surface; common "blend with the projector direction"
  practice degrades on curved or misaligned surfaces (research note F.2). The
  engine already blends layer normals with surface gradients
  (`src/renderer/layer_blend.h:29,141`).

## Answer

**One hook, inside `shadeSurface`.** After the material is sampled (base
colour, metallic, roughness, occlusion, emissive, tangent-space normal) and
before the BSDF, `applyDecals(...)` modifies those parameters. Because the
three sites call `shadeSurface`, every consumer sees the decal. The hook is
behind the reserved function constant `DECALS` (undefined = 0 = no code), so
pipelines of scenes without decals are byte-identical (decision 11).

**Data.** A new ECS component `DecalComponent` (box from the entity transform,
texture slots base colour + alpha, normal, occlusion-roughness-metallic,
emissive; factors; per-channel enable; opacity; sort order; optional attached
instance). Angle fade is not part of F16. The CPU builds a per-frame table of 128-byte
`GPUDecal` records sorted by (sort order, entity id), with the world-to-decal
matrix; a decal attached to an instance uses that instance's current transform
and applies only to pixels of that instance slot (the visibility ID gives the
slot at all three sites). Owner: maximum count (recommended 64).

**Binding.** `shadeSurface` receives frame constants, materials, lights and
textures (`shaders/material_shading.h:713-720`), and the resolve argument
table is full (`src/platform/metal/visibility_renderer.cpp:91`). The decal
data reaches every site through a `GPUDecalFrame` block whose GPU address is
appended to `FrameConstants` (192 → 200 bytes: flagged struct growth, no
per-pixel cost); `SurfaceInput` gains the pixel, the instance slot and the
geometric normal, read only behind `kDecals`. Attached decals whose instance
matrix exists only on the GPU (hierarchy children, motion roots,
`src/scene/components.h:24-43`) get their rows resolved by a compute pass
"Decal rows" after "Scene transforms".

**Sites.** One code path, many entry points: the four resolve kernels (the
exact-module copies of the two lit ones included), the guides kernel, the
overflow fragments and DI receivers with their `_vc` twins. Decals are refused
with `--tile-resolve` and `--adaptive-shading` (the adaptive path reuses a 2×2
shading result); the plain forward shader never defines `DECALS`.

**Culling.** A compute pass builds one 64-bit mask per screen tile from the
projected boxes (conservative: the screen bounding rectangle of the eight
corners, clipped at the near plane); the shader iterates the set bits in
ascending index order, tests the pixel's world position against the box, and
applies. The loop is bounded by the mask width. The pass exists only while the
scene has decals.

**Filtering.** Decal UVs are the decal-space position; their gradients are
analytic at every site: the world-position derivative per pixel comes from the
pixel's ray differential intersected with the plane of the geometric normal
(inputs available at the three sites), transformed by the world-to-decal
matrix; sampling uses explicit gradients. No 2×2 quad difference of texture coordinates at any site. Declared exception (audit
R27, ticket 38c, support id `overflow_fragments_plane_from_triangle_derivatives`): the indexed-overflow fragments obtain the plane of
the geometric normal from `cross(dfdx(worldPos), dfdy(worldPos))`, a raster derivative of one triangle's interpolant (helper lanes
run the same primitive, so it never spans a depth discontinuity); the UV gradients are still analytic from the ray and that plane.

**Blending.** Colour, roughness, metallic, occlusion: linear interpolation by
the decal alpha times opacity, per enabled channel, in table order. Normal:
the decal's tangent-space normal becomes a volume gradient in world space
through the projector axes; gradients accumulate over the decals of the pixel
(scaled by alpha) and are projected on the surface once, added to the
material's own surface gradient, then resolved (Mikkelsen 2020, the convention
of `layer_blend.h`); the decal step comes after the tangent-frame block
(`shaders/material_shading.h:947,993`). Emission: added to the colour at the
resolve and at the overflow fragments, never to `ShadingResult::emission` /
the guide's packed emission, which means "emission integrated by DI" and is
subtracted from the SSR source (`shaders/visibility_resolve.metal:516`,
`shaders/reflection_composite.metal:112`); an emissive decal is not a light
source (declared). DDGI irradiance is read at the geometric normal, so decal
normals do not bend it (declared, as for normal maps).

**Scope limits (owner).** Decals apply to opaque and alpha-tested surfaces of
the visibility buffer; not to blended surfaces, raster glass or particles; not
at secondary RT hits (reflections of a decal show the undecorated material:
declared); the legacy forward path ignores decals (declared).

**Consistency gate.** A decal with opacity 1 covering a whole object with
constant parameters must give the same image as the object with those
parameters as its material (0 px at 8 bit, same seed) in the modes without
secondary-hit shading (unlit, legacy, ReSTIR DI, clustered DI), and in the
guides in every mode; the forced-overflow capture must equal the meshlet
capture (DEC-6). Negative control: the decal applied
after the guides are written must fail the equality.

**Temporal.** A moving decal changes the guides without changing slot or
material revision; the early probe of decision 04 decides whether the lighting
histories need a per-pixel decal revision.

## Comments

- Decal textures are procedural in the fixtures (checker, gradient, a baked
  normal bump): no download.
- An atlas is not needed: the engine samples through bindless texture handles
  (`const device TextureHandle *textures` in `shadeSurface`).
