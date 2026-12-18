# 28: Liquids: scene-depth thickness (RAS-4)
Roadmap: F16.2   Blocked by: 27 — exit point and absorption on the raster transport, and the back-face discard keyed on the volume
feature bit; 27b — the foreground test and the edge fade it reuses; 23b — the opaque depth copy that gives the path length (sole owner,
A8) and its consumer mask; 06 — material description version 2 (the version bump this field joins); 02 — `MATERIAL_FLAG_SCENE_THICKNESS`
(bit 5); 03 — the support ids of the liquid; 25 / 25b — the declared terms (steps 8-9) the closed-form reference reuses, the common
engine arguments and variant suffixes; 04 — bench class and runner; 01a — GPU lock, band tool; 01b — baselines
(`build/reference-f16-base`, `build/f16-base/phosphor`)   Blocks: 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: 6e4fc56a, 28a1 858dbfa2; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): RAS-4 3/3 (2/2 controls fail), 10/10 keys; 18.28.g2 / j3, 18.28a1.c2 and 22.28.e2 / e3 PASS; the pre-28 marker identity runs 18.28.i3 (exit 6) and i4 (exit 2) FAIL (pre-F3 marker class), the cost A/B 26.28.k2 (manual, no typed argv) and patched-control items 26.28.f1 / h / 28a1.b not run; PARTIAL: identity against pre-28 and the cost A/B not demonstrated. Planning status before writing: ready (round 3 corrected). Owner item C2 answered "in" (2026-11-19). (The dispersive-liquid branch is shared with 29 without an
edge: written by whichever of 28 / 29 lands second, see Contracts.)

Objective: a transmission + volume material whose thickness source is the scene depth (a liquid) always uses the raster transport and
takes its path length from one lookup of the opaque depth copy at the fragment's own pixel (decision 07 as ratified by directive R17);
over a plane-parallel layer its refraction offset and its absorption equal the exact solution within RAS-4, with a deliberately wrong
thickness hint and with a hint of 0 on a closed liquid volume (directive R17, glass review m7).

Contracts touched:
- Description (version 2, spec "GPU layouts, constants, options"): `VolumeBlock` (`src/renderer/material_description.h:154-159`) gains
  `ThicknessSource thicknessSource = ThicknessSource::Hint` (`enum class ThicknessSource : u8 { Hint, SceneDepth }`), under the version 2
  of ticket 06 (`MATERIAL_DESCRIPTION_VERSION`, `:28`).
- `src/renderer/material_description_io.cpp:238-243` (`visitVolume`): key `"thicknessSource": "hint" | "scene-depth"`, omitted when hint
  (version-1 files load unchanged); version check `:366-368`.
- `src/renderer/material_description.cpp:44` `featureActive(Volume)`: today `thickness > 0`, so a liquid authored with thickness 0 would
  have no volume bit and `shadeSurface` would never read its attenuation (`shaders/material_shading.h:833-834,848-852`). New rule:
  `thickness > 0 || thicknessSource == SceneDepth` (decision 07, "Liquids"). `validate()` (`material_description.h:307`): scene depth
  requires an active transmission block and is refused on a layer material and with a volumetric subsurface block.
- GPU flag `MATERIAL_FLAG_SCENE_THICKNESS` (bit 5, frozen by ticket 02): set from the description in `SceneStore::applyMaterial` next to
  the feature bits (`src/renderer/scene_store.cpp:391-393`), so that component materials and library materials
  (`GpuScene::setMaterialDescription`, `src/renderer/gpu_scene.cpp:172`) agree; ticket 24's predicate already routes the flag, so
  `rasterTransportInstances()` counts liquids. Consumer bit: this ticket sets `OpaqueDepthCopy::Liquid` (ticket 23b) while at least one
  live instance references a material with the flag (per referencing instance, A7, next to ticket 24's count). No extension-record change
  (`GPUMaterialExt1`, `gpu_types.h:159-177`; its word at offset 68 is 02's `dispersion`, ticket 29).
- Source of the field: Phosphor description files and material overrides (`applyMaterialOverridesToScene`,
  `material_description_io.cpp:492-532`) and the bench; no glTF encoding (`InputLabel::Phosphor`, `src/renderer/material_support.h:26`).
  The loader is untouched.
- `shaders/material_shading.h:1190` (the absorption of `transWeight`): under `(kTransparency & TRANSPARENCY_FRAGMENT) != 0u` (bit 3,
  directive N6, the same key as ticket 26's edit; the opaque overflow pipelines with bits 0–2 never take it) a material with
  `MATERIAL_FLAG_SCENE_THICKNESS` gets absorption 1 in `transWeight` (the fragment applies the scene path instead). Other pipelines keep
  the hint: a liquid drawn by the F15 routing (`--transparency off`, legacy path) is a hint-thick F15 glass (declared).
- `src/renderer/raster_transport_math.h`: `rasterTransportLiquidPath(viewDistance, depthFragment, depthOpaque, cosSurfaceView,
  cosSurfaceRefracted)`: `s = viewDistance * (depthFragment / depthOpaque - 1)` (reverse-Z, infinite projection: `z_view = near / depth`;
  `depthOpaque == 0` → `s = 1e4`), `x = min(s * cosSurfaceView / max(cosSurfaceRefracted, 0.1), 1e4)` metres (decision 07: cosine floor
  0.1, cap 1e4 m). Doctests: plane-parallel cases of the reference (below) and the background case.
- `shaders/transparency_shading.h`, the raster branch of `transparencyRow` (26 / 27 / 27b), for a fragment whose material has the flag
  (tested before the thin-walled branch of ticket 26, so a hint of 0 never makes a liquid thin-walled): `d_o = depthCopy.read(pixel).x`
  at the FRAGMENT'S OWN pixel (decision 07 "Liquids" as ratified by directive R17: the refracted texel depends on the path length being
  computed, so a lookup there would be circular; for a plane-parallel layer the own-pixel lookup gives the exact `x`; support id
  `liquid_depth_lookup_at_own_pixel_not_refracted_texel`, 03); `N_g` = normalised interpolated vertex normal facing the viewer (the plane of
  the surface), `N` = shading normal; `r = refract(-V, N, 1 / max(ior, 1))`; `x` from the helper with `cosSurfaceView = |N_g . V|`,
  `cosSurfaceRefracted = |N_g . r|`; exit point `P + r * x`, then the projection, foreground test and edge fade of tickets 27 / 27b
  unchanged; weight `transmittedWeight * bsdfVolumeAbsorption(color, distance, x)` (`shaders/materials/bsdf.h:620-624`, parameters from
  `value.lobes`, `src/renderer/lobe_guide_pack.h:77-78`). One depth lookup for the thickness (declared), one more for the foreground test.
  The Transparency pass's read of the copy at `StageFragment` is the one of 27b; back faces of the liquid volume are discarded by 27's
  rule (volume feature bit), which this ticket's `featureActive` change makes true at hint 0.
- Serving rule (directive R20, 23b's interim rule): liquid draws are encoded only while the copy and the pyramid are present; otherwise
  skipped and counted in `transparency.deferred_draws`.
- Pipelines: no new descriptor (same fragments; the flag is read at run time). Graph: unchanged. Report: `raster_transport_materials`
  includes liquids. Support report: the ids `liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer` and
  `liquid_depth_lookup_at_own_pixel_not_refracted_texel` (ticket 03, `rasterTransport` entry) are listed for materials with the flag, with
  encoding `thickness_source` labelled Phosphor.
- Dispersive liquids: a liquid with `dispersion > 0` evaluates its path per channel ior (three `x`, three exit points). The branch is
  written by whichever of 28 and 29 lands second (directive R5, decals review: the 29 → 28 edge is removed), with the check
  `ras-liquid-flat-bed/dispersion=20` (reported, not gated: RAS-4's reference has no dispersion) registered `pending` on the other ticket.
- Rig and keys: this ticket adds `ras-liquid-flat-bed` and `ras-liquid-flat-bed/hint=0` to the validation bench and their keys (RAS-4) to
  `tools/f16_check.py`, written red first (before the shader change the water is drawn with the hint: the image of the negative control).
- Consumers of the changed data: lobe-guide expectations (`src/renderer/lobe_guide_reference.cpp:16-28,88`: they derive the volume bit
  from the material flags, so they follow); class table and feature union (a liquid adds the volume bit to the union: only scenes with the
  new field).

Fixture `ras-liquid-flat-bed`: water = unit plane (normal +Y) scaled (4.8, 1, 4.5), centre (0, 0, -1.75) (x in [-2.4, 2.4], z in
[-4, 0.5]); material: transmission 1, ior 1.33, roughness 0, white, metallic 0, single-sided, alphaMode OPAQUE, thicknessSource scene
depth, thicknessFactor 0.05 (a deliberately wrong hint), attenuationColor (0.25, 0.6, 0.8), attenuationDistance 1.0 m. Bed = plane at
y = -0.5 (layer depth H = 0.5 m), 12 × 12 m, centre (0, -0.5, -2), KHR_materials_unlit, base colour texture 1024 × 1024 (8-bit sRGB,
repeat off, generated by the bench) holding `f(x, z) = 0.6 + 0.3 sin(2 pi x / 0.8) sin(2 pi z / 0.8)` on R = G = B, `u = (x + 6) / 12`,
`v = (z + 8) / 12`. Declared environment 0.5; no analytic light. Camera (0, 3, 2) → (0, 0, -1), fov_y 60 degrees (incidence about 45
degrees at the centre, refracted 32 degrees, path 0.59 m). 1280×720, 8 frames, capture frame 7, seed 1. 25b's common engine arguments
(`--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise custom --specular-ms on --post
--upscaler native --pipeline-sync`; directive R11: the rig declares an environment, so `--lighting-denoise custom`) with `--transmission
auto` (a liquid is routed in every mode). The water quad projects inside u in [0.13, 0.87], v in [0.21, 0.79]: every exit point stays
outside the 5 % fade band (asserted by the reference before measurement).

Fixture `ras-liquid-flat-bed/hint=0` (directive R17, glass review m7): the same scene, but the water is a CLOSED liquid volume with
thicknessFactor 0: a box (unit cube scaled (4.8, 0.45, 4.5), centre (0, -0.225, -1.75): top face y = 0 over the same footprint, bottom
face y = -0.45, 5 cm above the bed), the same material with `thicknessFactor = 0` and thicknessSource scene depth. From the camera the top
face is front facing, the bottom face and the side walls x = ±2.4, z = -4 are seen from inside (back faces of a volume boundary,
discarded by 27's rule keyed on the volume bit: with the old `volumeThickness > 0` key they would be drawn as second rows); the near wall
z = 0.5 is front facing and forms a strip at the near edge of the water, excluded from the ROI by the reference's ray cast (pixels whose
nearest counted hit is not the top face). The scene depth under the top face is still the bed (the box is not in the depth), so the
expected path is the base rig's.

F16 path matrix:
- meshlet: RAS-4 on `ras-liquid-flat-bed` and `ras-liquid-flat-bed/hint=0`.
- indexed overflow: both rigs + `--debug-meshlets 1 --debug-meshlets-corrupt count` (`@overflow`): same thresholds (the copy holds the bed
  drawn by the overflow fallback; with the Hi-Z it would be empty). They use 04's `--variant overflow` switch (directive S5) and need 13b's
  indexed TRANSPARENT draw: `pending: "13b"`, run by whichever of 13b / 28 lands second (R5).
- forced Apple9: `ras-liquid-flat-bed@apple9` (`--force-family apple9 --pipeline-sync`): RAS-4 against the closed form (the reference
  does not read the opaque capture: the bed is unlit and the closed form is absolute), `fallbackDraws == 0`; no native identity asserted
  (custom denoiser preset-dependent, N2).
- `--rt on/off`: gate at `--rt off`; `ras-liquid-flat-bed@rt` with `--rt on --shadows rt --lighting restir --transmission auto`
  (accepted with `--rt on`, `launch_options.cpp:1371-1373`): the liquid is still on the raster transport (report: `transmission_effective:
  rt`, `raster_transport_materials: 1`) and RAS-4 holds (the bed is unlit, so the opaque image does not depend on RT).
- reconstruction: native = gate. MetalFX temporal: N/A — raster glass, liquids included, is not tested under MetalFX temporal (directive
  N10). MetalFX denoised: N/A — a liquid is always on the raster transport, which is unavailable there (A6, declared by 03: a liquid then
  composites with reactive 1 like any blended material, ticket 20a).
- fog/atmosphere/clouds: N/A for the gate (the exact reference has no medium above the water); `ras-liquid-flat-bed@fog` (directive S12,
  review M3): 25b's `@fog` suffix on 25b's R11 arguments with `--transmission auto`, a report-only key (`"gated": False`): HDR and 8-bit
  images, mean and p99 of the HDR water pixels next to the unfogged capture, 0 validation messages, `fallbackDraws == 0`, no non-finite or
  negative pixel; no reference comparison (none models a raster row with fog; the round-2 "against ticket 17's reference" is withdrawn);
  run by whichever of 17 / 28 lands second (R5: `pending: "17"`).
- mirrored instances: `/mirror=1` (25b's local mirror `M · S`, `S = scale(-1, 1, 1)`: the water plane's matrix becomes scale (-4.8, 1, 4.5)
  about its own centre (0, 0, -1.75), which it keeps; review m16): 0 px against the rig.
- runtime activation: N/A here — the thickness source has no run-time edit path in F16 (`--material-overrides` acts at load only,
  `src/testbench/scene_viewer.cpp:59-79`); the appearance of the routed path and of the copy is tested by tickets 24 (`route-toggle`) and
  27b (`ras-volume-toggle`).
- partial render: N/A. async-compute and graph-transients: the rig with each flag (`@async`, `@transients`), 0 ULP.
- scenes without the feature: no material has the field: flags, feature bits and descriptors unchanged; on the visibility path (directive
  S9): the Sponza D2 command, `tools/f15_check.py --run --expect green --only transmissive-shadow-water-sun@rt --only transmission-rtoff`
  and `tools/f13_f14_check.py --run --only fog-slicing --only fog-homogeneous-oracle`: no copy, no pyramid, no Transparency pass, 0 px.

Reference: `tools/f16_raster_reference.py liquid` (new subcommand, closed form only, no pyramid and no depth image): per ROI pixel `P` on
the plane y = 0, `r = refract(-V, +Y, 1 / 1.33)`, `x = H / |r.y|`, `Q = P + r x`, `b = R + T_rgb(x) f(Q.x, Q.z)` with `R` and `T_rgb`
from steps 8-9 of ticket 25 (the declared reflection and weight terms with the multiple-scattering complement, `--specular-ms on`, at
`N.V` and roughness 0.04; M4 applies to RAS-4 too) and `A = c^(x / d)`. This is the exact refraction and path length of a plane-parallel
layer. Control `thickness-from-hint`: `x = hint` (0.05 m on the base rig, 0 on `/hint=0`), `Q = P + x r`. Deterministic. Independent
validation: the doctest of `rasterTransportLiquidPath` reproduces `x` from synthetic depths of the same planes (C++ against Python), and
ticket 25's S3 and S9 validate the projection and the declared terms.

Gates (decision 12, verbatim; frozen):
- [x] RAS-4 liquid, flat bed — reference: exact refraction and path length of a plane-parallel layer over a procedurally textured bed;
      metric: `e` over the water mask minus a 2-pixel band; threshold: mean <= 2 %, p95 <= 5 % — negative control: thickness taken from the
      hint instead of the scene (expected on the base rig: transmittance `c^0.05 = (0.93, 0.97, 0.99)` against `c^0.59 = (0.44, 0.74,
      0.88)`: luminance 0.963 against 0.686, `e` about 40 %, plus the displaced bed lookup; on `/hint=0`: transmittance 1 and no
      displacement, `e` about 46 %). Keys
      `ras-liquid-flat-bed`, `ras-liquid-flat-bed/hint=0`, `ras-liquid-flat-bed@overflow` and `ras-liquid-flat-bed/hint=0@overflow` (pending
      13b), `ras-liquid-flat-bed@rt`, `ras-liquid-flat-bed@apple9`. — final battery (attempt 6): `ras-liquid-flat-bed` and `/hint=0` met in 18.1 (mean 0.0016, p95 0.0037 against 2 % / 5 %; control `thickness-from-hint` fails), `@rt` met, apple9 in 19.1, overflow in 18.28a1.c2 (PASS); the engine-level image of the control is not produced (judge level)
Ticket-specific acceptance:
- [x] description round trip: a version-2 file with `"thicknessSource": "scene-depth"` saves and loads identically; a version-1 file loads
      with `Hint`; `validate()` refuses the three illegal combinations (`tests/test_material_description.cpp`,
      `tests/test_material_description_io.cpp`).
- [x] `featureActive(Volume)` true for (thickness 0, scene depth) and unchanged for every F15 description (the existing feature-mask tests
      pass unchanged).
- [ ] the m7 discriminator, recorded once (local patch, not committed): with 27's discard keyed on `volumeThickness > 0` instead of the
      volume bit, `ras-liquid-flat-bed/hint=0` must FAIL RAS-4 (the bottom face's second row). — open at the final battery (attempt 6): manual 26.28.h is COVERED-PIN only: `tests/test_raster_transport_volume.cpp:391-405` pins the `transparencyVolumeBoundary` body so a `return false;` patch fails a doctest, but the device effect (`hint=0` failing RAS-4) was never observed
- [x] with `--transparency off` the rig renders through the F15 routing without a validation message and the report says `effective:
      off`; with the legacy forward path likewise (declared, not measured). — final battery (attempt 6): `ras-liquid-flat-bed@transparency-off` met in 18.1 and under validation in 22.1 (report `effective: false`, 0 raster instances), 18.28.j3 PASS; the legacy forward half stays declared, not measured
- [x] the F15 key `transmissive-shadow-water-sun@rt` (`tools/f15_check.py:848`) keeps its state (its water has no scene-depth source;
      proves the feature-mask rule did not move it). — final battery (attempt 6): `transmissive-shadow-water-sun@rt` pass, met in 8.1 / 8.2 (attempt 5, carried; states equal 01b)

Feasibility: for parallel planes the view ray travels `s = H / cos(theta_i)` between the surface and the bed, so `s cos(theta_i) = H` and
`x = H / cos(theta_t)` exactly, with any shading normal as long as the plane normal is the geometric one, and the own-pixel depth lookup
gives exactly that `s`. Error budget against the 2 % mean: depth is float32 and `depthFragment / depthOpaque` is about 1.15 (relative
1e-6); bilinear resampling of the bed image at `uv_r` (pattern period 0.8 m = 100 px or more: below 0.05 %); 8-bit sRGB texture against
the analytic `f` (below 0.5 %); half-float pyramid (0.05 %); the reflection and weight terms are the same declared closed form on both
sides, with the residual 25b measures (`@declared-residual`). No term approaches 2 %. The 2-pixel band removes the quad's silhouette, where
the bed lookup crosses the quad edge. On `/hint=0` the discarded back faces leave the rows unchanged (spec), so the top-face ROI is the
base rig's case.

Identity: 0 px on every existing check (no existing description has the field; `featureActive` returns the same value for them); 0 ULP on
the rigs of tickets 26, 27, 27b against the previous ticket. New rigs = new keys, no baseline to replace. Resolve module: exact (opaque
side), fast (transparent fragments).
Determinism: bit-reproducible.
Cost: one extra depth read per liquid fragment; estimate below 0.03 ms per full-screen-equivalent at 1080p; inside the raster-glass budget
of decision 13 (1.6 ms on a 50 % pane), checked on 25b's `ras-budget-pane/liquid=1` against `ras-budget-pane/bg=1` through the band tool's
rotation (R24; provisional, 45 re-measures); the copy is 23b's row. D2 band: `featureActive` and `applyMaterial` are CPU load-time code,
the shader edit is behind bit 3: `tools/f16_band.py` at its default once. No struct growth; description version 2 (ticket 06).

Commands (every capture `--pipeline-sync`, `fallbackDraws == 0`; the runners take the GPU lock themselves, every other GPU run under
`python3 tools/gpu_lock.py`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (CPU); `cmake --build build/linux --target
  metal_syntax_check`.
- red first: `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run --expect
  red --only ras-liquid-flat-bed --only ras-liquid-flat-bed/hint=0 --out build/f16-check/t28-red` on the tree before the shader change,
  then `--expect green` with the same keys after it (under 1 min GPU); variants `@apple9 @rt @mirrored @async @transients` (and `@overflow`
  when 13b is merged; `--report-only --only ras-liquid-flat-bed@fog` when 17 is).
- regression of the earlier rigs: `... tools/f16_check.py --run --expect green --only ras-thin-rough@model --only ras-blended-pane@model
  --only ras-volume-slab@model --only ras-absorption --only ras-offscreen@fallback --only ras-foreground@model --out build/f16-check/t28`.
- `uv run ... python -I tools/f15_check.py --run --expect green --only transmissive-shadow-water-sun@rt --only transmission-rtoff --out
  build/f15-material-f16-28` (about 5 min GPU).
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (three modes); `tools/archive_check.sh`;
  budget: `python3 -I tools/f16_band.py run --out build/f16-band/t28-liquid --arm a=build/release/phosphor --arm b=build/release/phosphor`
  with 01a's arm extra arguments (A `ras-budget-pane/bg=1`, B `ras-budget-pane/liquid=1`); `python3 -I tools/f16_band.py run --out
  build/f16-band/t28 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`. Battery pacing between blocks.

Timebox and fallback: 1 day. The own-pixel lookup is ratified (R17), so the former fixed-point-iteration fallback is not needed; if the
`/hint=0` box shows a defect of 27's discard key, it goes back to 27 (never a threshold change).

Out of this ticket: waves and normal-mapped water against a reference (the formula accepts a shading normal; only the flat case is gated);
scattering in the liquid (KHR_materials_volume has none); caustics; shadows and RT rays through an open liquid surface (F15 rules,
unchanged); a glTF encoding of the field; particles under water.

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` and Sponza D2 contain no material with the
field: material records byte-identical (`--debug-gpu-scene 1` on bench 8 passes), feature unions unchanged, 0 px, no pass added.

## Proposed additions (for the planner)
- The plane normal of the layer is the interpolated vertex normal; a liquid mesh whose vertex normals are not its geometric plane (smoothed
  waves in the mesh) is outside "exact for a plane-parallel layer" (wording for the text of 03's
  `liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer`).

## Round 1 changes
B1 / A8 (depth from 23b's copy, consumer bit `Liquid`, no copy via 27b), N6 (absorption edit keyed on `TRANSPARENCY_FRAGMENT`), M4 (RAS-4
reference uses ticket 25's declared terms with the multiple-scattering complement), M2 / N10 (no MetalFX-temporal test), m6 (own-pixel
lookup declared as a deviation and sent to decision 07), m7 (status: C2 answered "in"), N17 (01, 04, 23b, 06 in the header), runtime
activation reasoned (no run-time edit path; covered by 24 and 27b); the decision-07 numbers (cosine floor 0.1, cap 1e4 m) are no longer
proposals.

## Round 2 changes
- Glass review m7 / directive R17: hint-0 rig `ras-liquid-flat-bed/hint=0` (a closed liquid box with thickness 0) gated by RAS-4; it
  exercises the `featureActive(Volume)` rule and 27's discard keyed on the volume bit (discriminator patch recorded).
- Glass review m1 / directive R17: the own-pixel lookup is ratified; 03's id `liquid_depth_lookup_at_own_pixel_not_refracted_texel` is
  cited; the proposal and the fallback for a rejection are removed.
- Glass review B1 / directive R11: 25b's common arguments with `--lighting-denoise custom`; forced Apple9 no longer asserts native identity.
- Decals review gate-only edge 29 → 28 / R5: the dispersive-liquid branch is written by whichever of 28 / 29 lands second; 28 no longer
  blocks 29. The `@overflow` keys are `pending: "13b"` (R5). 02, 03, 25 / 25b listed explicitly; "01" split into 01a / 01b.
- Directive R20: liquid draws wait for the copy and the pyramid. R24: cost check through the band tool with the `/bg=1` twin. R19:
  every command checked against `src/core/launch_options.cpp`.

## Round 3 changes
- Review M3 / directive S12: `ras-liquid-flat-bed@fog` is a report-only key on 25b's `@fog` suffix, measured and published without a
  reference.
- Review m16: `/mirror=1` is 25b's local `M · S` (the plane keeps its centre).
- Directive S13: the Blocks line lists only real reverse edges (43, 45); the 28 / 29 dispersive branch, which is not an edge, moved to the
  Status note. Directive S5: `@overflow` from 04's switch. Directive S9: absence on the visibility path.

