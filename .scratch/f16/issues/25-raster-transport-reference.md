# 25: Raster-transport reference (pyramid twin, declared model, coverage term)
Roadmap: F16.2   Blocked by: — (a CPU tool on the existing snapshot export of `--export-reference` and on PFM captures; no engine
code, no GPU process, no runner key: it can start at once; the comparison with the engine's pyramid is ticket 23's PYR-1 gate, directive
R5 / glass review m4)   Blocks: 23, 25b, 26, 27, 27b, 28, 29, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, CPU-verified in wave 1 (d3a1daba, status commit 749debc7); residue W7-R3 closed by brief 25c (768c9605, 2026-11-26; residue W9-R3); device items (depth cross-check on a real capture, mirrored export, render cost) wait for 25b / 26 / 27b. Planning status before writing: ready (round 3 corrected). Split already made: the rigs, the red runner keys and the measured residual of the declared terms are
ticket 25b; this ticket is the CPU tool only (about one agent-day). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): ctest 182/182 on a2eb6287 (`tools/test_f16_raster_reference.py`: self-test S1-S11 and the refusal exit codes); the tool judges the real captures of the row-18 raster keys on the final binary (RAS-1 15 / 15, RAS-2 2 / 2, RAS-3 1 / 1, RAS-4 3 / 3, RAS-5 1 / 1, RAS-6 4 / 4 keys met, controls failing); no decision-12 gate applies to the tool; verified on M5 for its gates

Objective: `tools/f16_raster_reference.py`, written from this text and decision 07 / 12 and never from the MSL, evaluates the declared
raster model of decision 07 for every pixel of a raster-transport surface (including alpha as coverage for alphaMode BLEND, directive
R16) from an exported snapshot and the engine's opaque capture; it carries the pyramid twin PYR-1 compares against; its self-tests
(analytic plane-parallel slab, filter properties, coverage closed form, consistency with the F15 declared model) pass.

Contracts touched (new files only; no engine code):
- NEW `tools/f16_raster_reference.py` (numpy; Mitsuba 3.9.1 only to cast pixel-centre rays, the rule of `tools/f15_reference.py:1-40`),
  subcommands `pyramid`, `render`, `selftest`; NEW `tools/test_f16_raster_reference.py` (script-style tests like
  `tools/test_f15_transmission_reference.py:1-10`), registered in ctest by this ticket (directive R27): the name `f16_raster_reference`
  joins the F16 `foreach` that ticket 04 adds to the uv block next to the F15 list (`tests/CMakeLists.txt:151-156`, which builds
  `${name}_python` → test `f16_raster_reference_python`); if that `foreach` does not exist yet when this ticket lands, this ticket
  creates it in the same form and 04 appends its own names (no edge either way).
- Reads: the snapshot of `--export-reference` (camera position, direction, up, `fovYRadians`, `nearPlane`, `jitterPixels`: `ReferenceCamera`,
  `src/renderer/offline_reference.h:23-28`; per material `base` (4 components: the alpha is the coverage) and `flags` (bit 4 =
  `MATERIAL_FLAG_BLEND` of ticket 02 / 06, bit 5 = `MATERIAL_FLAG_SCENE_THICKNESS`), written by `src/renderer/offline_reference.cpp:237-242`;
  material extension records with the word offsets of `tools/f15_transmission_reference.py:11-13`: record 0 ior, record 1 word 9
  transmissionFactor, 11 thicknessFactor, 13-15 attenuationColor, 16 attenuationDistance; textures refused), `opaque.pfm` (capture signal
  `opaque` of ticket 23), optionally `depth.pfm` = the `opaque-depth` capture of ticket 23b: RAW reverse-Z depth (not view depth),
  converted by the tool with `z_view = near / depth` (reverse-Z infinite projection, depth 0 = no surface) for a cross-check only; the DFG
  table through the loader of `tools/f15_reference.py`; the multiple-scattering tables through `tools/f15_ms.py` (imported, not edited).
- Imports, never edits: `tools/f15_reference.py`, `tools/f15_transmission_reference.py` (`declared_pixel`, `:1002-1062`),
  `tools/f15_ms.py`.
- Consumers: `tools/f16_check.py` keys of 23 (PYR-1, `pyramid`), 25b, 26, 27, 27b, 28, 29 (gates RAS-1, RAS-3, RAS-4, RAS-5, RAS-6).

Engine configuration the tool assumes (directive R11): every raster-transport key runs with `--reflections off --lighting-denoise custom`
(25b's engine arguments): the declared environment reaches the opaque image through the resolve's deterministic environment terms (F15
`base-grid-env-resolve` precedent, `tools/f15_check.py:358-363`) and the Transparency fragment's ambient terms through
`TRANSPARENCY_PARAM_PHYSICAL_GI` with `externalDiffuse = false` (ticket 14a, directive N25). The tool never models the opaque image: it
takes the engine's `opaque` capture as the background, so the opaque environment terms are whatever the engine computed; `L_env` below is
the snapshot's declared isotropic environment.

The declared model, as the tool implements it (D = double precision unless stated):
1. Primary surface. Pixel-centre rays `(x + 0.5, y + 0.5)` from the snapshot camera. COUNTED transparent surfaces are the ones the
   engine draws (N8): the front faces of volume boundaries (materials with the volume feature: their back faces are discarded by the
   engine, decision 07 item 5b, ticket 27) and every face of a thin-walled surface. The nearest counted hit gives `P`, the interpolated
   normal `N` (flipped to face the viewer), `V`, the view depth `z_f`; the pixel is in the mask when that hit is nearer than the nearest
   opaque hit and no second COUNTED surface lies between it and the opaque hit (such pixels are counted and left out; the exit through a
   volume's own back face is not a second counted surface). ROI = mask eroded by 2 pixels (`EROSION`,
   `tools/f15_transmission_reference.py:106`).
2. Pyramid twin (float32 arithmetic, float16 storage, the kernels of ticket 23): level 0 = `float16(min(max(opaque, 0), 65504))`,
   non-finite → 0; `levels = floor(log2(max(W0, H0))) + 1`; size of level l = `max(size0 >> l, 1)`; texel `(x, y)` of level l =
   `sum_{r,c=-1..2} w[r+1] w[c+1] * prev(clamp(2x + c, 0, sw - 1), clamp(2y + r, 0, sh - 1))`, `w = {1, 3, 3, 1} / 8`, rows first.
   `pyramid --compare DIR` applies it to the engine's OWN previous level (PYR-1: "applied to the engine's own previous level") and prints,
   per level, the maximum relative difference with floor 2^-14 and the number of texels above 2^-10; `render` builds its own chain from
   `opaque.pfm` (RAS-1: "applied to the engine's opaque capture and its own pyramid").
3. Level of detail (decision 07): `r' = (roughness - 0.04) / 0.96` with `roughness = clamp(factor * texture.g, 0.04, 1)` (the engine's
   value, `shaders/material_shading.h:757`); `lod = clamp(log2(W0) * r' * clamp(2 * ior - 2, 0, 1), 0, levels - 1)`, `W0` = level-0 width
   in pixels.
4. Exit point. `thickness_w = thicknessFactor * min(|M col 0|, |M col 1|, |M col 2|)` (`shaders/visibility_resolve.metal:180`).
   Thin-walled (`thickness_w == 0` and no scene-thickness flag): `uv_r = uv_0` = the pixel centre, no projection. Otherwise `d =
   refract(-V, N, 1 / max(ior, 1))` (GLSL definition; zero vector → `-V`), `P_exit = P + normalize(d) * thickness_w`, `clip =
   viewProjection * (P_exit, 1)`, `uv_r = (clip.x / clip.w * 0.5 + 0.5, -clip.y / clip.w * 0.5 + 0.5)` (`shaders/reflection_common.h:248`).
   Liquids (path from the scene) are ticket 28's subcommand; per-channel ior is ticket 29's flag.
5. Foreground test (decision 07 item 4 as ratified by directive R17: the margin is relative, 1e-3 of the fragment's view depth), made only
   when the exit point is on screen (`clip.w > 1e-6` and `uv_r` in `[0, 1)²`): `z_s` = view depth of the nearest opaque hit of the
   pixel-centre ray of texel `floor(uv_r * (W0, H0))` (the tool's own ray cast; `depth.pfm` is only a cross-check); when `z_s < z_f * (1 -
   1e-3)` then `uv_r = uv_0` and the pixel is marked "unrefracted".
6. Sample: trilinear, clamp to edge, texel centres at `(i + 0.5) / size`: bilinear in `floor(lod)` and `min(floor(lod) + 1, levels - 1)`,
   mixed by `lod - floor(lod)`; no emulation of fixed-point sampler weights.
7. Missing background (decision 07 item 5 as ratified by R17: the 0.05 edge band lies inside the screen): `w = 1` for a thin-walled pixel
   and for a pixel marked "unrefracted" by step 5 (one rule with ticket 27b, review m9: the unrefracted sample is the fragment's own pixel,
   which always exists, so the edge weight is not recomputed on `uv_0`); otherwise `w = 0` when `clip.w <= 1e-6`, else `m = min(u, 1 - u,
   v, 1 - v)` of the refracted `uv_r`, `w = clamp(m / 0.05, 0, 1)`; `L_t = w * sample(clamp(uv_r, 0, 1), lod) + (1 - w) * L_env`, `L_env`
   = the declared isotropic environment of the snapshot. Refracted on-screen samples within 0.05 of an edge therefore blend towards the
   environment (linear ramp).
8. Transmitted weight, modelling the multiple-scattering complement that the engine applies with `--specular-ms on` (default,
   `src/core/launch_options.h:556`; `shaders/material_shading.h:1179-1181` rewrites the diffuse weight before `transWeight` is formed at
   `:1187-1194`): `T_rgb = t * (1 - metallic) * max(1 - E - C_ms, 0) * tint * A`, with `E = clamp(f0 * A_dfg + B_dfg, 0, 1)` at the clamped
   roughness and `N.V` (`bsdfTransmissionEnvWeight`, `shaders/materials/bsdf.h:616-618`), `C_ms = max_rgb f15_ms.declared_complement(f0,
   1, roughness, N.V, "table")` (0 with `--specular-ms off`; the expression `declared_pixel` uses, `tools/f15_transmission_reference.py:
   1042-1044`), `tint` = base colour, `A_c = c^(x / d)` per channel with the guards of `transmissionBeerLambert`
   (`src/renderer/transmission_math.h:87-91`), `x = thickness_w` (liquids: ticket 28). Scalar layer transmittance
   `t_l = dot(T_rgb, (0.2126, 0.7152, 0.0722))` (weights of `shaders/reflection_common.h:211`).
9. Reflection term: `R = declared_pixel(base, roughness, ior, t, thickness_w, c, d, N.V, L_env, ms) - L_env * T_rgb`
   (`tools/f15_transmission_reference.py:1002-1062`: the F15 declared model, which already carries the multiple-scattering complement and
   the `msEnvironment` lobe, `:1039-1053`, the terms the engine adds at `shaders/material_shading.h:1277`); i.e. the declared model with its
   transmitted environment term removed. Snapshots with analytic lights, metallic > 0 on a raster-transport surface or textures are
   refused (the lit terms are gated by LIT-1..3, not here).
10. Coverage (directive R16, glass review M8; decision 07: "transmission + alphaMode BLEND → F16 raster, alpha as coverage"): `a =
    base.alpha` when the material has `MATERIAL_FLAG_BLEND`, else `a = 1`; snapshots with vertex colours on a raster-transport surface
    are refused (COLOR_0 alpha would also be coverage; no fixture uses it).
11. Image: `b = (1 - a) * opaque + a * (R + T_rgb * L_t)`; outside the mask `b = opaque`. With `a = 1` this is `R + T_rgb * L_t`, the
    form of the opaque-alpha rigs. Controls (flags): `lod-zero`, `no-offset`, `no-foreground-test`, `edge-clamp` (step 7 replaced by the
    clamped sample), `tint-removed`, `attenuation-distance-doubled`, `thickness-from-hint`, `coverage-ignored` (`a` forced to 1, R16), and
    `background-env` (`L_t = L_env` everywhere: the image of the F15 declared model, used by 25b's residual measurement).
`--specular-ms on|off` is an argument of `render`, required to equal the engine run's option (25b pins it explicitly).

F16 path matrix: the tool is CPU-only; the columns apply to it only as inputs it must accept.
- meshlet | indexed overflow | forced Apple9 | `--rt on/off` | atmosphere/clouds: N/A — the tool reads whatever `opaque.pfm` holds;
  the tickets that use it choose the engine configuration. Fog on the transparent fragment itself is not modelled here (reference of
  FOG-1, ticket 17): snapshots with fog are refused, which is why the raster `@fog` keys are report-only (directive S12).
- reconstruction: N/A — captures are at render resolution before the upscale; no raster-transport key runs under MetalFX temporal (N10),
  so jittered snapshots are refused (exit code), and the denoised mode refuses the raster transport (A6).
- mirrored instances: the ray cast returns world-space normals; self-test with a negative-scale instance (S10).
- runtime activation | partial render | async-compute and graph-transients: N/A — no engine code.
- scenes without the feature: a snapshot without a raster-transport instance returns the opaque capture unchanged (self-test).

Fixture (self-tests, all synthetic, no GPU, seedless and deterministic):
- S1 filter: 64×36 constant image 0.37 → every level constant; unit impulse at (10, 6) of a 64×36 zero image → level 1 holds exactly
  `{9, 3, 3, 1} / 64` on texels (5, 3), (4, 3), (5, 2), (4, 2); mean of level l equals the mean of level l-1 for even sizes. `pyramid
  --compare` on a synthetic chain built by the twin itself reports 0 for every level, and on a chain built with the 2×2 box reports more
  than 2^-10 on level 1 (the PYR-1 control is discriminating on the tool side).
- S2 level of detail: W0 = 1280: (roughness, ior) (0.04, 1.5) → 0; (0.2, 1.5) → 1.7203; (0.5, 1.5) → 4.9459; (0.5, 1.33) → 3.2643;
  (1.0, 1.5) → 10 (clamped).
- S3 plane-parallel slab, analytic: camera (0, 1, 4) → (0, 1, 0), fov_y 60 degrees, 1280×720; backdrop plane z = -3 with radiance
  `f(x, y) = 1 + 0.5 sin(2 pi x / 1.6) sin(2 pi y / 1.6)`; the "opaque capture" is `f` at the backdrop hit of each pixel-centre ray,
  computed in closed form. Slab front face = plane through (0, 1, 0) with normal yawed 0 and 30 degrees, 2 × 2 m, `thickness_w` in
  {0, 0.1, 0.3}, ior in {1.33, 1.5}, roughness 0, white, environment 0 (R = 0). Expected: `T * f(Q)`, `Q` = backdrop hit of the camera ray
  through `P_exit`, closed form. Beside it the tool prints the exact two-refraction solution (path `h / cos(theta_t)`, exit direction
  `-V`): the gap is the declared approximation, published, never asserted.
- S4 absorption: `c^(x/d)` for c in {0.25, 0.6, 1}, d in {0.5, 1, inf}, x in {0, 0.3}: equal to the values of
  `tests/test_transmission_math.cpp` for the same inputs.
- S5 edge fade: m in {-0.01, 0, 0.025, 0.05, 0.2} → w = {0, 0, 0.5, 1, 1}; behind the camera → 0.
- S6 foreground: S3 plus a synthetic opaque occluder that covers a 40-pixel-wide column at half the slab's view depth: every pixel whose
  `uv_r` falls in the column returns the unrefracted sample; the same with the slab moved so that the column lies within 0.03 of the left
  screen edge: those pixels return the unrefracted sample with weight 1 (no blend towards `L_env`, step 7, m9).
- S7 negative controls: each control flag changes the S3/S5/S6/S8/S11 result by more than the self-test tolerance.
- S8 closed slab (M3): a closed box (2 × 2 × 0.3 m, ior 1.5, thickness 0.3, front face as S3): 100 % of its front-face pixels are in the
  mask (none dropped for the back face); the same box marked thin-walled: its pixels are dropped as "second counted surface" (both faces
  are drawn), reported.
- S9 consistency with the F15 declared model (M4): with `--control background-env` and `--specular-ms on`, and also `off`, the tool's
  image equals `declared_pixel` of the same pixels to 1e-12 (the decomposition `R + T_rgb L_env` is exact).
- S10 mirrored: S3's slab with a negative-scale instance matrix gives the same image as S3 to 1e-12.
- S11 coverage (R16): S3 with the thin pane marked BLEND and alpha in {1, 0.5, 0}: alpha 1 equals S3 to 1e-12; alpha 0 equals the opaque
  capture exactly; alpha 0.5 equals `0.5 * opaque + 0.5 * S3` to 1e-12; with `coverage-ignored` alpha 0.5 equals S3 (the control
  differs from the gated expectation on every pixel whose S3 value differs from the opaque capture).

Reference (of the reference): deterministic, noise 0. Tool and versions: Python 3.13, numpy, Mitsuba 3.9.1 (ray casts only). Modelled
approximations: exactly steps 1-11 (one refraction, thickness hint, opaque background only, scalar transmittance behind, declared
environment fallback with the edge fade inside the screen, relative foreground margin, half-float pyramid, the F15 declared reflection and
multiple-scattering terms, alpha as coverage). Independent validation: S1-S8, S10, S11 use closed forms that share no code with steps 2-7
and 10-11; S9 checks steps 8-9 against the F15 tool; the comparison with the engine's levels is PYR-1 (ticket 23). The residual of steps
8-9 against the ENGINE is measured by ticket 25b (directive N8).

Gates (decision 12 names this tool as the reference of RAS-1, RAS-6 and PYR-1; the tool has no gate of its own):
- [x] no decision-12 gate applies to the tool.
Ticket-specific acceptance:
- [x] `selftest` S1 (exact), S2 (5 values to 4 decimals), S4 (float32 equality with the C++ doctest values), S5 (exact), S8 (100 %),
      S9, S10, S11 (1e-12) pass.
- [x] S3 and S6 pass with the tool self-test tolerance (relative error <= 1e-3 with absolute floor 1e-4: a property of the tool, not an
      engine gate); S7: every control fails it.
- [x] the tool refuses, with distinct exit codes, snapshots with textures on the glass, analytic lights, fog, metallic > 0 on a
      raster-transport surface, vertex colours on a raster-transport surface, a jitter, or more than one COUNTED transparent surface on
      more than 10 % of the mask (S8 proves a closed volume is not refused).
- [x] `ctest -R f16_raster_reference` runs `tools/test_f16_raster_reference.py` (registered by this ticket, R27).

Feasibility: S3's pattern has a period of 1.6 m = 142 px at the backdrop (89 px/m at 7 m); bilinear interpolation of a sinusoid of
period p pixels has a relative error below `(pi / p)^2 / 2 = 2.4e-4`, so a tolerance of 1e-3 is reachable and still more than one order
below the controls (a 0.1 m thickness at 30 degrees of incidence moves the lookup by about 0.03 m on the backdrop: 0.12 rad of phase, a
change of about 3 % of the radiance). S9, S10 and S11 are algebraic identities evaluated in float64.

Identity: N/A — no engine change; the imported F15 tools are not edited (their own tests must stay green).
Determinism: bit-reproducible (no random number is drawn).
Cost: CPU only: `render` of a 1280×720 snapshot under 30 s; no GPU, no D2 band (no engine code), no struct.

Commands:
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_raster_reference.py` (about
  1 min, CPU); `ctest --test-dir build/release -R f16_raster_reference` after the CMake registration.
- `uv run ... python -I tools/f16_raster_reference.py selftest`.
- `uv run ... python -I tools/test_f15_transmission_reference.py` and `python3 -I tools/test_f15_ms.py` (unchanged tests of the imported
  modules).
No GPU process is started by this ticket; the GPU lock is not taken.

Timebox and fallback: 1 day. If Mitsuba ray casts on the snapshot meshes prove unusable for open planes, fallback: analytic intersection
for the rig primitives only (planes, boxes, spheres), declared in the tool.

Out of this ticket: the rigs, keys and the measured residual (25b); the PYR-1 comparison on engine captures (23); the engine
implementation (26, 27, 27b); liquids' path length (28) and per-channel ior (29) extend steps 4 and 8 in their own tickets; fog on the
fragment (17); lit reflection terms (14a-16).

Effect on existing checks: none — no file used by `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` or Sponza D2 changes;
`tests/CMakeLists.txt` gains one test entry.

## Proposed additions (for the planner)
- None. (The round-2 proposal is applied: decision 12's RAS-1 feature controls now list `coverage-ignored`.)

## Round 1 changes
M3 (mask counts the surfaces the engine draws, N8; S8 closed-slab self-test; refusal rule restated), M4 / N8 (steps 8-9 model the
multiple-scattering complement and `msEnvironment` through `tools/f15_ms.py` and `declared_pixel`; S9 consistency test; residual measured
by 25b), m17 (`depth.pfm` = raw reverse-Z of 23b's `opaque-depth` capture, converted by the tool), m18 (fade on on-screen samples sent to
the planner as a decision-07 wording item), the step-3 finding removed (decision 07 now carries the remap), N10 / A6 (no jittered or
denoised snapshots).

## Round 2 changes
- Glass review M8 / directive R16: step 10 (alpha as coverage), the image formula of step 11, the control `coverage-ignored` and the
  self-test S11.
- Glass review m4 / directive R5: the dependency on 23 is removed (it served only the `pyramid --compare` acceptance, now ticket 23's
  PYR-1 gate); the tool has no blocker; 23 is blocked by this ticket instead (the twin PYR-1 needs). `pyramid --compare` compares each
  level with the twin of the engine's own previous level, as PYR-1 states; S1 adds the tool-side discrimination of the `box` control.
- Glass review m1 / directive R17: steps 5 and 7 cite the ratified decision-07 rulings (relative margin, band inside the screen); the
  two former proposals are removed.
- Glass review B1 / directive R11: the engine configuration the tool assumes (`--reflections off --lighting-denoise custom`) is stated;
  the tool takes the opaque environment terms from the engine's capture and `L_env` from the snapshot.
- Decals review m11 / directive R27: `tools/test_f16_raster_reference.py` is registered in ctest by this ticket.
- Mirrored self-test S10 added (the matrix promised one); the snapshot fields read for coverage are named with their writer.

## Round 3 changes
- Review m9: one rule with ticket 27b — step 7 gives `w = 1` to a pixel whose sample step 5 replaced by the unrefracted one (as to a
  thin-walled pixel); the edge weight applies only to refracted samples; the foreground test is made only for on-screen exit points; S6
  gains the edge case.
- Directive S12: the fog refusal is the reason the raster `@fog` keys are report-only (stated in the matrix); no other change (the tool
  passed review round 3).

