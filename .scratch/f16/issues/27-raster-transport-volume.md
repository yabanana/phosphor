# 27: Raster transport, volume: exit point and absorption (RAS-1, RAS-3)
Roadmap: F16.2   Blocked by: 26 — the thin-walled path, `transmittedWeight` and the pyramid binding that this
ticket extends   Blocks: 27b, 28, 29, 45
Status: ready — written 2026-11-18, nothing built or run. SPLIT: the foreground test and the off-screen
fallback (RAS-5), with the opaque depth they need, are ticket 27b (`27b-raster-transport-foreground-offscreen.md`).

Objective: a transmissive surface with a volume (thickness > 0) on the raster transport samples the pyramid
at the projection of its exit point `P + refract(-V, N, 1/ior) * thickness` and absorbs by `c^(x/d)` over the
thickness hint; RAS-1 holds on `ras-volume-slab` and RAS-3 on `ras-absorption`.

Contracts touched:
- Thickness in world units needs the instance scale in the fragment. The mesh stage that ticket 14 reuses
  (`meshlet_mesh`, `shaders/meshlet.metal:495`) emits `VertexOut` (`:451-459`), which must match
  `shaders/forward.metal` member for member and has no `volumeScale`; `SurfaceInput::volumeScale` defaults to 1
  (`shaders/material_shading.h:48`), so a scaled instance would use a mesh-local thickness (FINDING). NEW
  mesh-stage twins `transparency_mesh` / `transparency_mesh_vc` in `shaders/transparency.metal` with the same
  body and one more flat varying `volumeScale = min(|M col 0|, |M col 1|, |M col 2|)` (the rule of
  `shaders/visibility_resolve.metal:180` and `shaders/forward_surface.inc:54`); `transparency_lit_fs` / `_vc`
  take that stage-in and pass it to `SurfaceInput`. The indexed entry (ticket 13) already has it
  (`forward_surface.inc:17`). `src/pipeline/forward_variants.cpp:136-160` (`_vc` twin rename) gains the pair.
- `src/renderer/raster_transport_math.h` (ticket 26): `rasterTransportRefract(v, n, eta)` (GLSL `refract`,
  zero vector on total internal reflection), `rasterTransportExit(position, direction, thickness)`; doctests
  with the S3 numbers of ticket 25 (incidence 0 and 30 degrees, ior 1.33 and 1.5).
- `shaders/raster_transport.h`: `rasterTransportExitUv(P, N, V, ior, thickness, viewProjection, out clipW)`:
  `d = refract(-V, N, 1 / max(ior, 1))`, `-V` when zero; `clip = viewProjection * float4(P + normalize(d) *
  thickness, 1)`; `uv = clip.xy / clip.w * float2(0.5, -0.5) + 0.5` (`shaders/reflection_common.h:248`).
  `viewProjection` = `FrameConstants::viewProjection` (`src/renderer/gpu_types.h:476`), the matrix that
  rasterised the frame (jitter included when a temporal mode is active). `N` = `value.normal` (the shading
  normal `shadeSurface` returns, facing the viewer), `ior` = `value.lobes.ior` (`material_shading.h:1351`),
  `thickness` = `value.lobes.volumeThickness` (world units, `:1347`).
- `shaders/transparency_shading.h` `transparencyShade`: when `volumeThickness > 0`: `bgR = pyramid.sample(
  trilinear, clamp(uv_r, 0, 1), level(lod))`; until ticket 27b the sample is edge-clamped and no depth is
  consulted (declared interim state: `ras-offscreen` and `ras-foreground` stay red).
- Absorption: no new code. `transmittedWeight` already holds `bsdfVolumeAbsorption(color, distance,
  volThickness)` (`material_shading.h:1190`, `shaders/materials/bsdf.h:620-624`,
  `src/renderer/transmission_math.h:87-91`): the declared path length is the thickness hint, not
  `thickness / cos(theta_t)`. RAS-3 is the proof.
- Back faces: `doubleSided` has no effect on a volume boundary (KHR_materials_volume; research note A.1). A
  double-sided volume material is drawn with cull class None (`src/renderer/scene_store.cpp:563-576`), so the
  fragment discards `!frontFacing` when `volumeThickness > 0` (a discarded fragment leaves the rows unchanged,
  spec); thin-walled surfaces keep both faces.
- Pipelines: the Transparency descriptors with the new mesh stage replace those of ticket 26 for pipelines
  whose constant 28 has `TRANSPARENCY_RASTER_TRANSPORT` (others keep `meshlet_mesh`): <= 8 descriptors,
  targeted archive update `--constant 28`; the ticket-26 descriptors that become unused are removed from the
  script in the same change (`tools/merge_pipeline_harvests.py --replace-compute` does not apply: remove by
  `jq` and re-run the "pipelines script" test).
- Graph, graph key, report, support table: unchanged (the ids of ticket 03 already name the hint and the
  single refraction).
- Consumers: 27b (replaces the clamp), 28 (replaces the path length), 29 (per-channel `ior`).

Fixture (ticket 25b, numbers there): `ras-volume-slab` (two yawed slabs, 0.2 m world thickness, ior 1.5
roughness 0 and ior 1.33 roughness 0.3, 2.0 / 1.0 checker at z = -3, environment 0.5) and `ras-absorption` /
`ras-absorption@clear` (six 0.6 m slabs, 0.1 m world thickness, two attenuation colours x three distances,
uniform backdrop of radiance 1.0, environment 0, no light). Camera (0, 1, 4) -> (0, 1, 0), fov_y 60 degrees,
1280x720, 8 frames, capture frame 7, seed 1.

F16 path matrix:
- meshlet: RAS-1 on `ras-volume-slab@model`; RAS-3 on `ras-absorption`.
- indexed overflow: `ras-volume-slab@overflow` and `ras-absorption@overflow` (`--debug-meshlets 1
  --debug-meshlets-corrupt count`): same thresholds, reference fed with that run's `opaque` capture; proves
  that the indexed vertex stage and the mesh twin give the same `volumeScale`.
- forced Apple9: `ras-volume-slab@apple9` (`--force-family apple9 --pipeline-sync`): 0 ULP against native.
- --rt on/off: gates at `--rt off`; `ras-volume-slab@rt`: RAS-1 thresholds with that run's `opaque` capture.
- reconstruction: native = gates. MetalFX temporal (unlit path, jittered): `ras-volume-slab` with
  `--upscaler temporal`: RAS-1 thresholds on the pre-upscale capture with the snapshot's jitter given to the
  reference (the projection of the exit point must use the jittered matrix). MetalFX denoised: N/A — ticket 21.
- fog/atmosphere/clouds: `ras-volume-slab@fog`: declared, not exact (decision 05: exact only when the offset
  is zero); measured against ticket 17's reference and reported, no gate. Runs when 17 is resolved.
- mirrored instances: `ras-volume-slab@mirrored` (slab 0 with scale (-1, 1, 1) x its own scale): 0 px against
  the rig (a yawed box mirrored in its local X is the same solid; `volumeScale` uses column norms, sign-free).
- runtime activation: covered by ticket 26's hitch run (same pipelines family); one run with this rig.
- partial render: N/A — as ticket 26.
- async-compute and graph-transients: `ras-volume-slab` with each flag: 0 ULP against the plain capture.
- scenes without the feature: identity block.

Reference: RAS-1: `tools/f16_raster_reference.py render` (ticket 25, steps 1-4, 6, 8-10 with the control flags
`lod-zero` and `no-offset`), deterministic. RAS-3: closed form: `b = capture(ras-absorption@clear) *
c^(0.1 / d)` per channel (environment 0 and no light make the reflection term exactly 0, so the ratio of the
two engine captures is the absorption alone); cross-check with ticket 25's `render` on the same rig (it models
the same factor from the snapshot). Noise: none. Independent validation: S3 and S4 of ticket 25.

Gates (decision 12, verbatim; frozen):
- [ ] RAS-1 model — independent Python implementation of the declared model applied to the engine's opaque
      capture and its own pyramid; `e` over the glass mask minus a 2-pixel band; mean <= 0.5 %, p99 <= 2 % —
      negative control: level of detail forced to 0 on a rough fixture (`lod-zero`; slab 1 has roughness 0.3,
      level of detail 1.84: expected mean above 2 % on that slab).
- [ ] RAS-3 absorption — closed form `c^(x/d)` over the declared path; per-pane mean; <= 1 % — negative
      control: attenuation distance doubled (expected: the pane with exponent 2 and c = 0.5 is 0.25 in the
      engine against 0.5 in the control: 50 %).
Ticket-specific acceptance:
- [ ] doctests of the refraction and exit-point helpers (ticket 25's S3 numbers).
- [ ] `ras-volume-slab@model` with the reference control `no-offset` exceeds the RAS-1 bound (proposed extra
      control, see 25b): it is the control that tests this ticket's feature.
- [ ] a double-sided copy of slab 0 gives the same image as the single-sided one (0 px): back faces discarded.
- [ ] published, not gated: `transmission-roughness-ior`, `transmission-attenuation`, `transmission-single-sided`
      (F15 keys, curved thick glass) with `--transmission raster --rt off` against Mitsuba: per-object mean and
      p95, and the analytic slab gap printed by ticket 25's S3 (declared model against two refractions).

Feasibility: RAS-1: the exit `uv` is computed in float32 against double (1e-6 of a pixel at these depths); the
bilinear tap at a non-centre position uses fixed-point weights (1/256 of the contrast between neighbours:
0.4 % on the 2.0 / 1.0 edges, a few per cent of the pixels), far inside p99 2 %. The slab normal is constant
per face, so the interpolated normal and the reference's ray-cast normal agree. RAS-3: both captures are
deterministic and differ only by the factor under test; the row colour is half float (0.05 %), `exp(log(c)
x / d)` in float32 (1e-6); 1 % has margin on every pane (smallest transmittance 0.16).

Identity: 0 px on every existing check; the `shadeSurface` edit of ticket 26 is unchanged here; 0 ULP between
this ticket and ticket 26 on `ras-thin-smooth` and `ras-thin-rough` (thin-walled fragments must not change:
the new mesh stage carries the same varyings plus one). Resolve module: exact.
Determinism: bit-reproducible with `--rt off`.
Cost: estimate + one matrix product and one refraction per volume fragment, the same two pyramid taps:
below 0.05 ms per full-screen-equivalent at 1080p; inside the 1.6 ms budget of decision 13 for the raster
glass fixture (re-measured on `ras-budget-pane` with thicknessFactor 0.05). D2 band: no code that Sponza runs
changes (the band is run once: `PipelineCache` requests change). One flat varying added to the Transparency
mesh output (4 bytes per vertex in the parameter buffer; B-12 knee unaffected at these triangle counts).

Commands (GPU lock; every capture `--pipeline-sync`, report `fallbackDraws == 0`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure`;
  `cmake --build build/linux --target metal_syntax_check`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run
  --expect green --only ras-volume-slab@model --only ras-absorption --only ras-thin-rough@model --only
  ras-thin-smooth@model --out build/f16-check` (6 captures, about 1 min GPU), then the variants
  `@overflow @apple9 @rt @mirrored`.
- published keys: `uv run ... python -I tools/f15_check.py --run --only transmission-roughness-ior --only
  transmission-attenuation --only transmission-single-sided --out build/f15-raster-t27` with the engine
  arguments `--transmission raster --rt off` (runner option of ticket 04 for extra engine arguments; about
  3 min GPU, Mitsuba references reused from the F15 cache).
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (three modes),
  `tools/archive_check.sh`, `tools/hitch_check.sh`, `tools/variant_check.sh build/release`;
  `python3 -I tools/f16_band.py run --out build/f16-band/t27 --arm base=build/f16-base/phosphor --arm
  new=build/release/phosphor`.

Timebox and fallback: 1 day. If a second mesh stage per Transparency pipeline is rejected (archive budget),
fallback: the fragment reads the instance matrix through a flat instance-slot varying that ticket 08's object
stage already has, and computes the scale itself (three `length` per fragment).

Out of this ticket: foreground test, off-screen fallback, opaque depth (27b); scene-depth thickness (28);
per-channel ior (29); a second refraction at the exit (candidate, decision 07 comments); thickness texture
validation against a reference (the F15 declaration stays: "thickness textures are not validated").

Effect on existing checks: none beyond ticket 26 — every changed function is reached only by pipelines with
constant 28; `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` (auto) and Sponza D2: 0 px,
states unchanged, pass and pyramid absent.

## Proposed additions (for the planner)
- The `no-offset` control for RAS-1 on volume rigs (decision 12 names only the level-of-detail control).
- A declared rule for double-sided volume materials on the raster transport (back faces discarded), absent
  from decision 07.
