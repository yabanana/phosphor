# 27: Raster transport, volume: exit point and absorption (RAS-1, RAS-3)
Roadmap: F16.2   Blocked by: 26 — the thin-walled path, `transmittedWeight`, the raster branch of `transparencyRow` and the pyramid
binding this ticket extends; 09b — the Transparency stages `transparency_mesh` and `transparency_vs` that output the instance volume scale
(directive N7); 25 / 25b — the reference (steps 4, 8, controls `no-offset`, `attenuation-distance-doubled`) and the common engine
arguments, backdrop and variant suffixes of the raster keys; 04 — bench class and runner; 01a — GPU lock, band tool; 01b — baselines
(`build/reference-f16-base`, `build/f16-base/phosphor`)   Blocks: 27b, 28, 29, 43, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: b88b0525, 27a1 f757cd4a; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): RAS-1 2/2 (2/2), RAS-3 1/1 (1/1), 15/15 keys; 18.27a1.c2 / d3, 22.27.d2 / d3, 22.27a1.d4, 7.27.g6 and 8.27.h PASS (rows 7 and 8: attempt 5, carried); the pre-27 marker identity runs 18.27.g3 (exit 6) and g4 (exit 2) FAIL (pre-F3 marker class), patched-control items 26.27.e1 / 26.27a1.b not run; PARTIAL: per-merge identity against pre-27 not demonstrated. Planning status before writing: ready (round 3 corrected). Split already made: the foreground test and the off-screen fallback (RAS-5) are ticket 27b; the opaque
depth they read is ticket 23b's.

Objective: a transmissive surface with a volume on the raster transport samples the pyramid at the projection of its exit point `P +
refract(-V, N, 1/ior) * thickness * scale` and absorbs by `c^(x/d)` over the thickness hint; back faces of volume boundaries are
discarded (keyed on the volume feature bit); RAS-1 holds on `ras-volume-slab` (with the frozen feature control `no-offset`) and RAS-3 on
`ras-absorption`; the same keys in the forced indexed-overflow path once 13b's indexed transparent draw exists.

Contracts touched:
- Instance scale in the fragment (B2, N7): ticket 09b owns the Transparency mesh stage `transparency_mesh` (twin of `meshlet_mesh`,
  `shaders/meshlet.metal:451-459,495`, whose `VertexOut` has no volume scale) and the indexed vertex stage `transparency_vs`, both writing
  the same output struct with `volumeScale = min(|M col 0|, |M col 1|, |M col 2|)` (the rule of `shaders/visibility_resolve.metal:180`
  and `shaders/forward_surface.inc:54`); the one fragment `transparency_lit_fs` (ticket 14a) has that single input layout and fills
  `SurfaceInput::volumeScale` (`shaders/material_shading.h:48`) from it. This ticket adds no stage and no fragment entry; it relies on
  `value.lobes.volumeThickness` being the world thickness (`material_shading.h:1347`) in both paths, which the `@overflow` keys prove.
- `src/renderer/raster_transport_math.h` (ticket 26): `rasterTransportRefract(v, n, eta)` (GLSL `refract`, zero vector on total internal
  reflection), `rasterTransportExit(position, direction, thickness)`; doctests with the S3 numbers of ticket 25 (incidence 0 and 30
  degrees, ior 1.33 and 1.5).
- `shaders/raster_transport.h`: `rasterTransportExitUv(P, N, V, ior, thickness, viewProjection, out clipW)`: `d = refract(-V, N, 1 /
  max(ior, 1))`, `-V` when zero; `clip = viewProjection * float4(P + normalize(d) * thickness, 1)`; `uv = clip.xy / clip.w * float2(0.5,
  -0.5) + 0.5` (`shaders/reflection_common.h:248`). `viewProjection` = `FrameConstants::viewProjection` (`src/renderer/gpu_types.h:476`),
  the matrix that rasterised the frame. `N` = `value.normal` (the shading normal `shadeSurface` returns, facing the viewer), `ior` =
  `value.lobes.ior` (`material_shading.h:1351`), `thickness` = `value.lobes.volumeThickness` (world units, `:1347`).
- `shaders/transparency_shading.h`, the raster branch of `transparencyRow` (26): when the fragment has the volume feature
  (`lobeHas(value.lobes.features, MATERIAL_FEATURE_VOLUME)`, `src/renderer/lobe_guide_pack.h:169`, `src/renderer/gpu_types.h:90`) and
  `volumeThickness > 0`: `bgR = pyramid.sample(trilinear, clamp(uv_r, 0, 1), level(lod))`; until ticket 27b the sample is edge-clamped and
  no depth is consulted (declared interim state: 27b's `ras-offscreen` and `ras-foreground` do not exist yet). A liquid (ticket 28) has
  the volume bit with the thickness from the scene; this ticket's branch takes the hint.
- Absorption: no new code. `transmittedWeight` already holds `bsdfVolumeAbsorption(color, distance, volThickness)`
  (`material_shading.h:1190`, `shaders/materials/bsdf.h:620-624`, `src/renderer/transmission_math.h:87-91`): the declared path length is
  the thickness hint, not `thickness / cos(theta_t)`. RAS-3 is the proof.
- Back faces of volume boundaries (decision 07 item 5b): `doubleSided` has no effect on a volume boundary (KHR_materials_volume). With
  the one transparent draw stream and culling off (A2), the fragment discards `!frontFacing` when the material has the volume feature bit
  (`MATERIAL_FEATURE_VOLUME`, NOT `volumeThickness > 0`: glass review m7 / directive R17 — a liquid authored with thickness 0 has the bit
  through ticket 28's `featureActive(Volume)` rule and must not be drawn on both faces); the front face is decided by the F5 mirrored rule
  (ticket 19); a discarded fragment leaves the rows unchanged (spec); thin-walled surfaces keep both faces. The same rule holds for
  single-sided volume materials (ticket 19 discards their back faces already: no double discard needed). Support id
  `back_faces_of_volume_boundaries_discarded` (03) is verified here.
- Pipelines: no new descriptor (same stages and fragment as ticket 26; the code change is inside the fragment): the archive entries of
  the ticket-26 descriptors are re-harvested (targeted update `--constant 28`, `tools/merge_pipeline_harvests.py`).
- Bench and runner (rigs moved here from 25b, glass review m14; 04's rule: a rig lands with its gate): `ras-volume-slab`,
  `ras-volume-slab/double-sided=1`, `ras-absorption`, `ras-absorption/clear=1` in the validation bench (doctest of names and constants
  against the runner) and their keys in `tools/f16_check.py`, written red first.
- Graph, graph key, report: unchanged. Support id `one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale` (03) verified.
- Consumers: 27b (replaces the clamp), 28 (replaces the path length), 29 (per-channel `ior`).

Fixture (25b's common engine arguments `--render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off
--reflections off --ao off --lighting-denoise custom --specular-ms on --post --upscaler native --transmission raster --pipeline-sync`;
camera (0, 1, 4) → (0, 1, 0), fov_y 60 degrees, 1280×720, 8 frames, capture frame 7, seed 1; no analytic light):
- `ras-volume-slab`: 25b's `checker` backdrop, declared environment 0.5; two slabs (cube of half extent 0.5 scaled (1.0, 1.0, 0.2)),
  centres (-0.75, 1, 0) and (0.75, 1, 0), yaw +25 and -35 degrees, thicknessFactor 1.0 (0.2 m world), white, t 1, metallic 0, alphaMode
  OPAQUE, single-sided; slab 0 ior 1.5 roughness 0; slab 1 ior 1.33 roughness 0.3 (lod 1.84). `/double-sided=1`: slab 0's material with
  `doubleSided` true.
- `ras-absorption` (+ twin `ras-absorption/clear=1`, attenuationDistance +inf): declared environment 0 (the R11 rule does not apply; the
  common arguments are kept for uniformity); backdrop = one emissive quad 10 × 8 m, radiance 1.0, at z = -3; six slabs (cube scaled (0.6,
  0.6, 0.1), yaw 0, thicknessFactor 1.0 = 0.1 m world, ior 1.5, roughness 0, white, single-sided) at x in {-0.8, 0, 0.8}, y in {0.6, 1.4};
  attenuationColor (0.5, 0.75, 1.0) on the lower row and (1.0, 0.65, 0.4) on the upper row; attenuationDistance {0.05, 0.1, 0.3} by column
  (exponents 2, 1, 1/3).

F16 path matrix:
- meshlet: RAS-1 on `ras-volume-slab@model`; RAS-3 on `ras-absorption`.
- indexed overflow: `ras-volume-slab@overflow` and `ras-absorption@overflow` (`--debug-meshlets 1 --debug-meshlets-corrupt count`):
  same thresholds, reference fed with that run's `opaque` capture; proves that `transparency_vs` and `transparency_mesh` give the same
  world thickness (with a mesh-local thickness the 0.2 m / 0.1 m slabs would refract and absorb over 1.0 m and both gates would fail).
  These keys use 04's `--variant overflow` switch (directive S5) and need 13b's indexed TRANSPARENT draw: registered here with `pending:
  "13b"` and run by whichever of 13b and 27 lands second (directive R5; decals review: 27 → 13b was a gate-only edge).
- forced Apple9: `ras-volume-slab@apple9` (`--force-family apple9 --pipeline-sync`): RAS-1 against the reference fed with the Apple9 run's
  own `opaque` capture (the custom denoiser is preset-dependent, N2: no native identity asserted), `fallbackDraws == 0`.
- `--rt on/off`: gates at `--rt off`; `ras-volume-slab@rt` (`--rt on --shadows rt --lighting restir --reflections rt`, accepted with
  `--rt on`, `launch_options.cpp:1364,1371-1373`): RAS-1 thresholds with that run's `opaque` capture.
- reconstruction: native = gates. MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10). MetalFX
  denoised: N/A — `--transmission raster` refused there (A6).
- fog/atmosphere/clouds: `ras-volume-slab@fog` (directive S12, review M3): 25b's `@fog` suffix on 25b's R11 arguments, a report-only key
  (`"gated": False`): measured and published — HDR and 8-bit images, per-slab mean and p99 of the HDR glass pixels next to the unfogged
  `ras-volume-slab@model` capture, 0 validation messages, `fallbackDraws == 0`, no non-finite or negative pixel — never compared with a
  reference (none models a raster row with fog: the `@fog` run has the atmosphere's sun and environment, which ticket 25's tool refuses,
  and ticket 17's reference models unlit constant panes; decision 05 is exact only at zero offset anyway). It needs 17's bindings and runs
  in whichever of 17 / 27 lands second (R5: `pending: "17"`).
- mirrored instances: `ras-volume-slab@mirrored` (25b's `/mirror=1`: slab 0's model matrix `M · S`, `S = scale(-1, 1, 1)` applied in its
  local space, review m16; the slab keeps its world position x = −0.75): 0 px against the rig (a yawed box mirrored in its local X is the
  same solid; `volumeScale` uses column norms, sign-free; the front face follows the mirrored rule). A world-space `S · M` would move slab
  0 onto slab 1's place and is not what the rig does.
- runtime activation: covered by 24's `route-toggle` (same pipelines, re-run by 26) and by 27b's `ras-volume-toggle` (built on this
  ticket's rig); N/A here.
- partial render: N/A — as ticket 26.
- async-compute and graph-transients: `ras-volume-slab@async`, `@transients`: 0 ULP against the plain capture.
- scenes without the feature (directive S9, on the visibility path): the Sponza D2 command, `tools/f15_check.py --run --expect green --only
  transmission-rtoff --only transmission-attenuation` and `tools/f13_f14_check.py --run --only fog-slicing --only fog-homogeneous-oracle`:
  no Transparency or pyramid pass, `pyramid_bytes == 0`, 0 px against 01b; identity block.

Reference: RAS-1: `tools/f16_raster_reference.py render` (ticket 25, steps 1-4, 6, 8-11, the mask counting front faces only, N8, with the
control flags `lod-zero` and `no-offset`), deterministic. RAS-3: closed form: `b = capture(ras-absorption/clear=1) * c^(0.1 / d)` per
channel (environment 0 and no light make the reflection term exactly 0, so the ratio of the two engine captures is the absorption alone);
cross-check with ticket 25's `render` on the same rig. Noise: none. Independent validation: S3, S4 and S8 of ticket 25.

Gates (decision 12, verbatim; frozen; directive R3 for the feature control):
- [x] RAS-1 model — reference: independent Python implementation of the declared model applied to the engine's opaque capture and its
      own pyramid; metric: `e` over the glass mask minus a 2-pixel band; threshold: mean <= 0.5 %, p99 <= 2 % — negative controls: level
      of detail forced to 0 on a rough fixture (`lod-zero`; slab 1 has roughness 0.3, level of detail 1.84: expected mean above 2 % on
      that slab) and the frozen feature control `no-offset` (decision 12: "volume slab"; the exit offset removed in the reference: slab 0
      at 0.2 m and 25 degrees moves the lookup by about 0.03 m = 2.7 px on 35.6 px cells, slab 1 by about 0.06 m: about 15 % of the slab
      pixels change by half the 2.0 / 1.0 contrast, expected mean above 2 %, p99 above 20 %). Keys `ras-volume-slab@model`,
      `ras-volume-slab@overflow` (pending 13b), `ras-volume-slab@apple9`, `ras-volume-slab@rt`. — final battery (attempt 6): `ras-volume-slab@model` and `@rt` met in 18.1 (controls `lod-zero` and `no-offset` fail); overflow in 18.27a1.c2 (PASS); apple9 in 19.1 (`ras-volume-slab@model` met)
- [x] RAS-3 absorption — reference: closed form `c^(x/d)` over the declared path; metric: per-pane mean; threshold: <= 1 % — negative
      control: attenuation distance doubled (expected: the pane with exponent 2 and c = 0.5 is 0.25 in the engine against 0.5 in the
      control: 50 %). Keys `ras-absorption`, `ras-absorption@overflow` (pending 13b). — final battery (attempt 6): `ras-absorption` met in 18.1 (worst 0.0004 against 1 %, control `attenuation-distance-doubled` fails); overflow in 18.27a1.c2 (PASS)
Ticket-specific acceptance:
- [x] doctests of the refraction and exit-point helpers (ticket 25's S3 numbers).
- [x] `ras-volume-slab/double-sided=1` gives the same capture as `ras-volume-slab` (0 px): back faces discarded by the volume bit.
- [ ] red first: before the shader change, `ras-volume-slab@model` and `ras-absorption` fail (thin-walled sample of 26, no absorption
      path change is needed for RAS-3, so `ras-absorption` may already pass: recorded either way; the red proof of this ticket is
      `ras-volume-slab@model` and the `no-offset` control). — open at the final battery (attempt 6): no run of the keys against a pre-27 build in the battery (the pre-27 marker is pre-F3 and cannot render lit transparency; 18.27.g3 / g4 FAIL); the feature controls `lod-zero` / `no-offset` failing on the final binary are the substitute
- [ ] published, not gated: `transmission-roughness-ior`, `transmission-attenuation`, `transmission-single-sided` (F15 keys, curved thick
      glass) with `--engine-arg=--transmission --engine-arg=raster` (R14, 24's option) in their own RT configuration (`--rt on --reflections
      rt`; adding `--rt off` would be refused, `launch_options.cpp:1364`) against Mitsuba: per-object mean and p95, and the analytic slab
      gap printed by ticket 25's S3 (declared model against two refractions). — open at the final battery (attempt 6): 8.27.h published the per-object mean and p95 of the three F15 keys in its log (attempt 5, carried; EXPECTED_RED_CONFIRMED) but the analytic slab gap of ticket 25's S3 is not printed there

Feasibility: RAS-1: the exit `uv` is computed in float32 against double (1e-6 of a pixel at these depths); the bilinear tap at a
non-centre position uses fixed-point weights (1/256 of the contrast between neighbours: 0.4 % on the 2.0 / 1.0 edges, a few per cent of
the pixels), inside p99 2 %; the reflection and weight terms are those 25b's residual bounds (cited by ticket 26). The slab normal is
constant per face, so the interpolated normal and the reference's ray-cast normal agree. RAS-3: both captures are deterministic and
differ only by the factor under test; the row colour is half float (0.05 %), `exp(log(c) x / d)` in float32 (1e-6); 1 % has margin on
every pane (smallest transmittance 0.16).

Identity: 0 px on every existing check; the `shadeSurface` edit of ticket 26 is unchanged here; 0 ULP between this ticket and ticket 26
on `ras-thin-smooth`, `ras-thin-rough` and `ras-blended-pane` (thin-walled fragments must not change). Resolve module: exact (opaque side);
fast for the transparent fragments.
Determinism: bit-reproducible with `--rt off`.
Cost: estimate + one matrix product and one refraction per volume fragment, the same pyramid taps: below 0.05 ms per
full-screen-equivalent at 1080p; inside the 1.6 ms budget of decision 13 for the raster glass fixture, checked on 25b's
`ras-budget-pane/thickness=0.05` against `ras-budget-pane/bg=1` through the band tool's rotation (R24; provisional, 45 re-measures). D2
band: `tools/f16_band.py` at its default once (the archive entries change; no code Sponza runs changes). No struct growth; the
volume-scale varying is ticket 09b's.

Commands (every capture `--pipeline-sync`, report `fallbackDraws == 0`; the runners take the GPU lock themselves, every other GPU run under
`python3 tools/gpu_lock.py`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure`; `cmake --build build/linux --target
  metal_syntax_check`.
- red first: `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run --expect
  red --only ras-volume-slab@model --out build/f16-check/t27-red` on the tree before the shader change.
- `uv run ... python -I tools/f16_check.py --run --expect green --only ras-volume-slab@model --only ras-absorption --only
  ras-thin-rough@model --only ras-thin-smooth@model --only ras-blended-pane@model --out build/f16-check/t27` (about 2 min GPU), then
  `ras-volume-slab@apple9 @rt @mirrored @async @transients`, `ras-volume-slab/double-sided=1` (and the `@overflow` keys when 13b is
  merged; `--report-only --only ras-volume-slab@fog` when 17 is); the S9 absence set above (about 10 min GPU).
- published keys: `uv run ... python -I tools/f15_check.py --run --only transmission-roughness-ior --only transmission-attenuation --only
  transmission-single-sided --engine-arg=--transmission --engine-arg=raster --out build/f15-raster-t27` (about 3 min GPU, Mitsuba
  references reused from the F15 cache).
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (three modes), `tools/archive_check.sh`,
  `tools/hitch_check.sh`, `tools/variant_check.sh build/release`; budget: `python3 -I tools/f16_band.py run --out build/f16-band/t27-glass
  --arm a=build/release/phosphor --arm b=build/release/phosphor` with 01a's arm extra arguments (A `ras-budget-pane/bg=1`, B
  `ras-budget-pane/thickness=0.05`); `python3 -I tools/f16_band.py run --out build/f16-band/t27 --arm base=build/f16-base/phosphor --arm
  new=build/release/phosphor`. Battery pacing between blocks.

Timebox and fallback: 1 day. No fallback for the instance scale is needed any more (the stages are 09b's, N7); if `@overflow` shows a
thickness different from the meshlet path, it is a defect of 09b's `transparency_vs` and goes back there.

Out of this ticket: foreground test, off-screen fallback (27b); the opaque depth copy (23b); scene-depth thickness (28); per-channel ior
(29); a second refraction at the exit (candidate, decision 07 comments); thickness texture validation (the F15 declaration stays:
"thickness textures are not validated").

Effect on existing checks: none beyond ticket 26 — every changed function is reached only by Transparency pipelines (bit 3);
`tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` (auto) and Sponza D2: 0 px, states unchanged, pass and pyramid absent.

## Round 1 changes
B2 / N7 (no own stage or fragment: 09b's `transparency_mesh` and `transparency_vs` carry `volumeScale` with one fragment input layout;
the false `forward_surface.inc:17` claim and the instance-slot fallback removed; 13 and 09b added as dependencies; the `@overflow`
variants now hold by construction), M2 / N10 (no MetalFX-temporal test), N8 (front-face mask), decision 07 item 5b (back faces of volume
boundaries discarded: no longer a proposal), N17 (01, 04 added).

## Round 2 changes
- Glass review M1 / directive R3: `no-offset` is a gated (frozen) RAS-1 control on `ras-volume-slab@model` with an expected value; the
  proposal is removed.
- Glass review m7 / directive R17: the back-face discard is keyed on `MATERIAL_FEATURE_VOLUME`, not on `volumeThickness > 0`, so a hint-0
  liquid is not drawn on both faces.
- Glass review B1 / directive R11: 25b's common arguments (`--lighting-denoise custom`); forced Apple9 gated on its own capture (N2).
- Glass review M6 / directive R14: the published F15 keys use 24's `--engine-arg`, without the refused `--rt off`.
- Glass review m14: `ras-volume-slab` and `ras-absorption` (with their twins) are defined here, with their gates.
- Decals review gate-only edge 27 → 13b / R5: 13b removed from "Blocked by"; the `@overflow` keys are registered `pending: "13b"` and run
  by whichever of 13b / 27 lands second; 25 / 25b listed explicitly (reference and arguments); "01" split into 01a / 01b.
- R24: the cost check uses the band tool's rotation with the `/bg=1` twin. R19: every command checked against
  `src/core/launch_options.cpp`.

## Round 3 changes
- Review M3 / directive S12: `ras-volume-slab@fog` is a report-only key on 25b's `@fog` suffix (R11 arguments plus fog, accepted by the
  launcher), measured and published, no reference comparison; the round-2 "against ticket 17's reference" wording is withdrawn.
- Review m16: the mirror is 25b's local `M · S` (slab 0 keeps x = −0.75), stated with the reason the 0 px claim needs it.
- Directive S5: the `@overflow` keys use 04's switch; `pending: "13b"` is for the indexed transparent draw. Directive S9: absence checked on
  the visibility path.

