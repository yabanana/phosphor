# 28: Liquids: scene-depth thickness (RAS-4)
Roadmap: F16.2   Blocked by: 27 — exit point and absorption on the raster transport; 27b — the opaque depth
copy that gives the path length (and its foreground test)   Blocks: 45
Status: ready — written 2026-11-18, nothing built or run. Owner item C2 (liquids in) is assumed as recommended.

Objective: a transmission + volume material whose thickness source is the scene depth (a liquid) always uses
the raster transport and takes its path length from one lookup of the opaque depth under the fragment; over a
plane-parallel layer its refraction offset and its absorption equal the exact solution within RAS-4.

Contracts touched:
- Description (version 2, spec "GPU layouts, constants, options"): `VolumeBlock`
  (`src/renderer/material_description.h:154-159`) gains `ThicknessSource thicknessSource = ThicknessSource::Hint`
  (`enum class ThicknessSource : u8 { Hint, SceneDepth }`). If ticket 06 has not added it with the version
  bump, this ticket does, under the same version 2 (`MATERIAL_DESCRIPTION_VERSION`, `:28`).
- `src/renderer/material_description_io.cpp:238-243` (`visitVolume`): key `"thicknessSource": "hint" |
  "scene-depth"`, omitted when hint (version-1 files load unchanged); version check `:366-368`.
- `src/renderer/material_description.cpp:44` `featureActive(Volume)`: FINDING — today it is `thickness > 0`, so
  a liquid authored with thickness 0 would have no volume bit and `shadeSurface` would never read its
  attenuation (`shaders/material_shading.h:833-834,848-852`). New rule: `thickness > 0 || thicknessSource ==
  SceneDepth`. `validate()` (`material_description.h:307`): scene depth requires an active transmission block
  and is refused on a layer material and with a volumetric subsurface block.
- GPU flag `MATERIAL_FLAG_SCENE_THICKNESS` (bit 5, frozen by ticket 02): set from the description in
  `SceneStore::applyMaterial` next to the feature bits (`src/renderer/scene_store.cpp:391-393`), so that
  component materials and library materials (`GpuScene::setMaterialDescription`,
  `src/renderer/gpu_scene.cpp:172`) agree; `rasterDepthInUse()` and `rasterTransmissionCount_` (tickets 27b, 24)
  already count the flag. No extension-record change (`GPUMaterialExt1`, `gpu_types.h:159-177`, keeps its three
  spare words).
- Source of the field: Phosphor description files and material overrides
  (`applyMaterialOverridesToScene`, `material_description_io.cpp:492-532`) and the bench; no glTF encoding
  (`InputLabel::Phosphor`, `src/renderer/material_support.h:26`). The loader is untouched.
- `shaders/material_shading.h:1190`: inside the code gated by `kTransparency & TRANSPARENCY_RASTER_TRANSPORT`
  (ticket 26), a material with the flag gets absorption 1 in `transWeight` (the fragment applies the scene
  path instead). Other pipelines keep the hint: a liquid drawn by the F15 routing (`--transparency off`, legacy
  path) is a thin-walled or hint-thick F15 glass (declared).
- `src/renderer/raster_transport_math.h`: `rasterTransportLiquidPath(viewDistance, depthFragment, depthOpaque,
  cosSurfaceView, cosSurfaceRefracted)`: `s = viewDistance * (depthFragment / depthOpaque - 1)` (reverse-Z,
  infinite projection: `z_view = near / depth`; `depthOpaque == 0` -> `s = 1e4`), `x = min(s * cosSurfaceView /
  max(cosSurfaceRefracted, 0.1), 1e4)` metres. Doctests: plane-parallel cases of the reference (below) and the
  background case.
- `shaders/transparency_shading.h` `transparencyShade`, for a fragment whose material has the flag (tested
  before the thin-walled branch of ticket 26): `d_o = depthCopy.read(pixel)`; `N_g` = normalised interpolated
  vertex normal facing the viewer (the plane of the surface), `N` = shading normal; `r = refract(-V, N,
  1 / max(ior, 1))`; `x` from the helper with `cosSurfaceView = |N_g . V|`, `cosSurfaceRefracted = |N_g . r|`;
  exit point `P + r * x`, then the projection, foreground test and edge fade of tickets 27 / 27b unchanged;
  weight `transmittedWeight * bsdfVolumeAbsorption(color, distance, x)` (`shaders/materials/bsdf.h:620-624`,
  parameters from `value.lobes`, `src/renderer/lobe_guide_pack.h:77-78`). One depth lookup for the thickness
  (declared), one more for the foreground test.
- Pipelines: no new descriptor (same fragments; the flag is read at run time). Graph: unchanged. Report: the
  `raster_transport_materials` count includes liquids. Support report: the id
  `liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer` (ticket 03) is listed for
  materials with the flag, with encoding `thickness_source` labelled Phosphor.
- Rig and key: this ticket adds `ras-liquid-flat-bed` to the validation bench and `ras-liquid-flat-bed`
  (RAS-4) to `tools/f16_check.py`, written red first (before the shader change the water is drawn with the
  hint: the image of the negative control).
- Consumers of the changed data: lobe-guide expectations (`src/renderer/lobe_guide_reference.cpp:16-28,88`:
  they derive the volume bit from the material flags, so they follow); class table and feature union
  (a liquid adds the volume bit to the union: only scenes with the new field).

Fixture `ras-liquid-flat-bed`: water = unit plane (normal +Y) scaled (4.8, 1, 4.5), centre (0, 0, -1.75)
(x in [-2.4, 2.4], z in [-4, 0.5]); material: transmission 1, ior 1.33, roughness 0, white, metallic 0,
single-sided, alphaMode OPAQUE, thicknessSource scene depth, thicknessFactor 0.05 (a deliberately wrong hint),
attenuationColor (0.25, 0.6, 0.8), attenuationDistance 1.0 m. Bed = plane at y = -0.5 (layer depth H = 0.5 m),
12 x 12 m, centre (0, -0.5, -2), KHR_materials_unlit, base colour texture 1024 x 1024 (8-bit sRGB, repeat off)
holding `f(x, z) = 0.6 + 0.3 sin(2 pi x / 0.8) sin(2 pi z / 0.8)` on R = G = B, `u = (x + 6) / 12`,
`v = (z + 8) / 12`. Environment 0.5; no analytic light. Camera (0, 3, 2) -> (0, 0, -1), fov_y 60 degrees
(incidence about 45 degrees at the centre, refracted 32 degrees, path 0.59 m). 1280x720, 8 frames, capture
frame 7, seed 1. Arguments of 25b plus `--transmission auto` (a liquid is routed in every mode). The water
quad projects inside u in [0.13, 0.87], v in [0.21, 0.79]: every exit point stays outside the 5 % fade band
(asserted by the reference before measurement).

F16 path matrix:
- meshlet: RAS-4 on `ras-liquid-flat-bed`.
- indexed overflow: the rig with `--debug-meshlets 1 --debug-meshlets-corrupt count`: same thresholds (the
  depth copy holds the bed drawn by the overflow fallback; with the Hi-Z it would be empty).
- forced Apple9: `--force-family apple9 --pipeline-sync`: 0 ULP against native.
- --rt on/off: gate at `--rt off`; with `--rt on --shadows rt --lighting restir --transmission auto` the
  liquid is still on the raster transport (report: `transmission_effective: rt`, `raster_transport_materials: 1`)
  and RAS-4 holds (the bed is unlit, so the opaque image does not depend on RT).
- reconstruction: native = gate. MetalFX temporal (unlit path): RAS-4 thresholds on the pre-upscale capture
  with the jittered matrix in the reference. MetalFX denoised: N/A — ticket 21.
- fog/atmosphere/clouds: N/A for the gate (the exact reference has no medium above the water); `@fog` variant
  measured against ticket 17's reference and reported.
- mirrored instances: the water plane with scale (-4.8, 1, 4.5): 0 px against the rig.
- runtime activation: the field toggled on a live material by a material override (hitch script of ticket
  22): the instance moves from the visibility buffer to the Transparency pass in one graph compile, deferred
  draws counted, no frame with the liquid drawn twice or not at all once pipelines are final.
- partial render: N/A. async-compute and graph-transients: the rig with each flag, 0 ULP.
- scenes without the feature: no material has the field: flags, feature bits and descriptors unchanged.

Reference: `tools/f16_raster_reference.py liquid` (new subcommand, closed form only, no pyramid and no depth
image): per ROI pixel `P` on the plane y = 0, `r = refract(-V, +Y, 1 / 1.33)`, `x = H / |r.y|`, `Q = P + r x`,
`b = L_env E + (1 - max E) c^(x / d) f(Q.x, Q.z)` with `E` from the DFG table at `N.V` and roughness 0.04 (the
declared weight of ticket 25, step 8). This is the exact refraction and path length of a plane-parallel layer.
Control `thickness-from-hint`: `x = 0.05`, `Q = P + 0.05 r`. Deterministic. Independent validation: the
doctest of `rasterTransportLiquidPath` reproduces `x` from synthetic depths of the same planes (C++ against
Python), and ticket 25's S3 validates the projection.

Gates (decision 12, verbatim; frozen):
- [ ] RAS-4 liquid, flat bed — exact refraction and path length of a plane-parallel layer over a
      procedurally textured bed; `e` over the water mask minus a 2-pixel band; mean <= 2 %, p95 <= 5 % —
      negative control: thickness taken from the hint instead of the scene (expected: transmittance
      `c^0.05 = (0.93, 0.97, 0.99)` against `c^0.59 = (0.44, 0.74, 0.88)`: about 29 % of luminance, plus the
      displaced bed lookup).
Ticket-specific acceptance:
- [ ] description round trip: a version-2 file with `"thicknessSource": "scene-depth"` saves and loads
      identically; a version-1 file loads with `Hint`; `validate()` refuses the three illegal combinations
      (`tests/test_material_description.cpp`, `tests/test_material_description_io.cpp`).
- [ ] `featureActive(Volume)` true for (thickness 0, scene depth) and unchanged for every F15 description
      (the existing feature-mask tests pass unchanged).
- [ ] with `--transparency off` the rig renders through the F15 routing without a validation message and
      the report says `effective: off`; with the legacy forward path likewise (declared, not measured).
- [ ] the F15 key `transmissive-shadow-water-sun@rt` (`tools/f15_check.py:848`) keeps its state (its water has
      no scene-depth source; proves the feature-mask rule did not move it).

Feasibility: for parallel planes the view ray travels `s = H / cos(theta_i)` between the surface and the
bed, so `s cos(theta_i) = H` and `x = H / cos(theta_t)` exactly, with any shading normal as long as the plane
normal is the geometric one. Error budget against the 2 % mean: depth is float32 and `depthFragment /
depthOpaque` is about 1.15 (relative 1e-6); bilinear resampling of the bed image at `uv_r` (pattern period
0.8 m = 100 px or more: below 0.05 %); 8-bit sRGB texture against the analytic `f` (below 0.5 %); half-float
pyramid (0.05 %); the reflection term is 1-5 % of the radiance and is the same closed form on both sides. No
term approaches 2 %. The 2-pixel band removes the quad's silhouette, where the bed lookup crosses the quad
edge.

Identity: 0 px on every existing check (no existing description has the field; `featureActive` returns the
same value for them); 0 ULP on the rigs of tickets 26, 27, 27b against the previous ticket. New rig = new
key, no baseline to replace. Resolve module: exact.
Determinism: bit-reproducible.
Cost: one extra depth read per liquid fragment; estimate below 0.03 ms per full-screen-equivalent at 1080p;
inside the raster-glass budget of decision 13 (1.6 ms on a 50 % pane; a `ras-budget-pane` variant with the
flag is timed and reported). D2 band: `featureActive` and `applyMaterial` are CPU load-time code, the shader
edit is behind constant 28: band run once. No struct growth; description version 2 (already planned).

Commands (GPU lock; every capture `--pipeline-sync`, `fallbackDraws == 0`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (CPU);
  `cmake --build build/linux --target metal_syntax_check`.
- red first: `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I
  tools/f16_check.py --run --expect red --only ras-liquid-flat-bed` on the tree before the shader change, then
  `--expect green` after it (2 captures each, under 1 min GPU); variants `@overflow @apple9 @rt @mirrored`.
- regression of the earlier rigs: `... tools/f16_check.py --run --expect green --only ras-thin-rough@model
  --only ras-volume-slab@model --only ras-absorption --only ras-offscreen@fallback --only ras-foreground@model`.
- `uv run ... python -I tools/f15_check.py --run --expect green --only transmissive-shadow-water-sun@rt --only
  transmission-rtoff --out build/f15-material-f16-28` (about 5 min GPU).
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (three modes);
  `tools/archive_check.sh`; `python3 -I tools/f16_band.py run --out build/f16-band/t28 --arm
  base=build/f16-base/phosphor --arm new=build/release/phosphor`.

Timebox and fallback: 1 day. Fallback if the owner removes liquids (C2 alternative): the field, the flag and
the rig are not added; `MATERIAL_FLAG_SCENE_THICKNESS` stays reserved and unused; RAS-4 is reported as not
applicable.

Out of this ticket: waves and normal-mapped water against a reference (the formula accepts a shading
normal; only the flat case is gated); scattering in the liquid (KHR_materials_volume has none); caustics;
shadows and RT rays through an open liquid surface (F15 rules, unchanged); a glTF encoding of the field;
particles under water.

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` and Sponza D2
contain no material with the field: material records byte-identical (`--debug-gpu-scene 1` on bench 8
passes), feature unions unchanged, 0 px, no pass added.

## Proposed additions (for the planner)
- Numbers of the liquid path that decision 07 leaves open: lower bound 0.1 on the refracted cosine, path cap
  1e4 m, background depth = cap.
- The plane normal of the layer is the interpolated vertex normal; a liquid mesh whose vertex normals are not
  its geometric plane (smoothed waves in the mesh) is outside "exact for a plane-parallel layer".
