# F16 — starting audit

Base: `origin/main` 06750122 (F15 merged as b438ce98, PR #32), 2026-11-18.
Sources: `docs/F15_HANDOFF.md` as merged (round 5), the F15 ticket status lines,
`docs/F10_F14_HANDOFF.md`, `docs/implementation/F13-F14-*.md`, `rg -n "F16"`,
the four code maps in `research/code-map/` (re-verified against 06750122).
Every item below gets exactly one disposition: **ticket** (an implementation
ticket covers it; since round 3 every such disposition names its ticket ids,
directive S13), **owner** (an exclusion or a scope choice proposed to the
owner in the decision batch), **off-topic** (outside F16, with the reason).

## 1. Inherited residues

### 1.1 Transparency

| ID | Residue | Evidence | Disposition |
|---|---|---|---|
| R01 | glTF `alphaMode BLEND` is rendered opaque; the mode is lost at parse time (only `alphaCutoff` survives) | `src/scene/gltf_loader.cpp:525-527`, `src/scene/gltf_material_extensions.cpp:184` | ticket 06 (blend mode end to end: description, loader, GPU flag; the loader message R03 quotes) |
| R02 | Khronos corpus models with BLEND rendered opaque: ClearCoatTest label planes, DiffuseTransmissionTest "textbehind", and (not in the notes) the BLEND "Guides Material" of IridescenceDielectricSpheres and IridescenceMetallicSpheres | `tools/f15_corpus_notes.json:13,195`, `:151-168` | ticket 43 (corpus re-run; new baselines for the four models decided by the owner, G1) |
| R03 | The corpus test fixture and the notes quote the warning text | `tools/test_f15_corpus.py:14,33`, `tools/f15_corpus_notes.json` | ticket 43 (single owner: rewrites the notes and the fixture `tools/test_f15_corpus.py:14,33`; the loader message they quote is R01's, ticket 06; 43 checks that no source, tool or note says "until F16") |
| R04 | "Future translucent rendering (F16) follows both phases" of the two-phase culling | `docs/RENDERING_F7_F8.md:52` | ticket 09b (transparent candidates drawn after phase A, phase-B occlusion test against the Hi-Z history; contract in the spec) and ticket 46 (rewrites `docs/RENDERING_F7_F8.md:52`) |
| R05 | F8.7 motion-quality suite must be extended "quando arrivano ... trasparenze (F16)" | `docs/ROADMAP.md:458` | tickets 20b (blended-pane clip), 26 (raster-glass half of the orbit clip, directive S11), 35b (particle clip), 42 (decal clip), all in 04's `tools/f16_clip_check.py`; ticket 46 edits `docs/ROADMAP.md:458` |
| R06 | The reactive mask documentation says 0.75 for alpha-tested materials only; the code also gives 0.75 to transmissive pixels | `docs/RENDERING_F7_F8.md:47` vs `shaders/visibility_resolve.metal:210-217` | ticket 20a (single owner: corrects `docs/RENDERING_F7_F8.md:47` with the F16 reactive contract in its commit; 46 only verifies it in the residue audit) |
| R07 | BLEND surfaces are opaque casters and opaque hits in every RT ray type, in CSM, in the DI/GI guides, and a BLEND emissive mesh becomes per-triangle DI lights | `shaders/rt_scene.metal:76`, `src/renderer/local_light_scene.cpp:13-35` | owner (inside / declared exclusion per system: RT shadows, CSM, reflections, GI, AO, emissive lights) |
| R08 | `COLOR_0` alpha multiplies the base alpha; every alpha entry point has a `_vc` twin | `shaders/material_shading.h:750`, `src/pipeline/forward_variants.cpp:125-152` | tickets 09b (`_vc` twins of the Transparency stages) and 14b (COLOR_0 variants of the blended fragments, vertex-alpha rig) |
| R09 | `KHR_materials_unlit` + BLEND (labels, particles-as-meshes) has no path | `src/scene/gltf_loader.cpp:548-549` | tickets 06 (unlit + BLEND parsed and routed), 09b (unlit blended draws), 14a and 14b (the unlit branch of the lit fragment table and its variants) |

### 1.2 Glass, liquids and the F15 transport (ADR-0004)

| ID | Residue | Evidence | Disposition |
|---|---|---|---|
| R10 | Blended transparency, OIT, the opaque colour pyramid, liquids and dispersion "belong to F16" | `docs/adr/0004-transmission-rt-in-f15-raster-in-f16.md:10-11` | tickets 23, 23b, 24, 25, 25b, 26, 27, 27b, 28, 29 (pyramid, depth copy, raster refraction, liquids, dispersion; owner C2, C3: liquids and dispersion in) |
| R11 | Without `--rt on` transmitted radiance comes from probes or the environment (declared approximation) | `shaders/reflection_common.h:225-242`, `src/renderer/material_support.cpp:130-159` | tickets 24, 25, 25b, 26, 27, 27b (raster refraction from the opaque colour pyramid as `--transmission raster`; owner C1: `auto` keeps the F15 `--rt off` model, no new baselines) |
| R12 | The shallow-water case was left out of F15 | `.scratch/f15/review-2026-11-13.md:9`, decision 11 amendments | ticket 28 (liquid rigs incl. the hint-0 rig, RAS-4 against the plane-parallel layer reference) |
| R13 | Dispersion: `KHR_materials_dispersion` is not parsed and a required one refuses the asset; "candidate for F16.2" | `src/scene/gltf_material_extensions.cpp:32-35,398-419`, `.scratch/f15/decisions/01-khr-material-extensions.md:44`, `tests/test_gltf_loader.cpp:534-546` | owner (in or out) |
| R14 | Rough-glass temporal ROIs (roughness <= 0.3) are out of the F13.6 gate by owner decision; named fix: a sub-pixel, gradient-aware history | `docs/F15_HANDOFF.md:34,233`, `.scratch/f15/issues/13-transmission-and-volume.md` status line | owner (in F16 or not; it belongs to the RT transport and its denoiser, not to raster transparency) |
| R15 | Virtual-image reprojection (EDGE/F16) | `docs/opt-log.md` ("virtual-image reprojection (EDGE/F16)"), ticket 13 | owner, together with R14 (the endpoint-matched history already closed the smooth case: p95 0.0230 / 0.0234 / 0.0307 vs 0.06, `docs/F15_HANDOFF.md:94,300`) |
| R16 | Exclusion (a): AO, froxel fog, ReSTIR reconnection and sky rays see glass as opaque | `docs/F15_HANDOFF.md:32-33,238`, `src/renderer/material_support.cpp:141-142,155` | owner (kept as is for F15 glass; the same rule proposed for blended surfaces) |
| R17 | Exclusion (b): secondary RT hits are shaded with the base reduction | `docs/F15_HANDOFF.md:33,238` | owner (decals and blended surfaces at secondary hits: proposed exclusion) |
| R18 | Transmission cost: +12.24 ms frame p50 on the chess back-light rig (`Local clustered RT shading` +9.24) | `docs/F15_HANDOFF.md:182,197` | off-topic (the cost of the F15 RT transport is an F15 follow-up; owner C1: the raster transport is selectable with `--rt on` through `--transmission raster`, ticket 24, without a cost claim) |
| R19 | CSM transmittance map: single layer, fog with CSM sees glass as opaque | `docs/F15_HANDOFF.md:239`, `src/renderer/shadow_math.h:68-79` | owner (blended casters in the map: inside or excluded) |
| R20 | One Fresnel-chosen transmission sample per pixel, <= 4 crossings | `docs/F15_HANDOFF.md:237` | off-topic (F15 contract, unchanged) |
| R21 | Transmission, volume and volumetric subsurface are not blendable in layer stacks | `docs/F15_HANDOFF.md:241-242` | off-topic (F15.4) |

### 1.3 Particles, weather, VFX

| ID | Residue | Evidence | Disposition |
|---|---|---|---|
| R22 | F14.5 weather "remains unactivated pending real particle/material consumers"; `docs/plans/F14.md:16` "Particelle del meteo integrate quando disponibili" | `docs/implementation/F13-F14-INCREMENTAL-HANDOFF.md:69`, `docs/F10_F14_HANDOFF.md:36` | off-topic (F14.5 stays a candidate that the owner has not activated; F16.3 only has to leave an emitter contract weather could use) |
| R23 | Roadmap says particles are lit "dalla radiance cache"; the F12 radiance cache is a sparse hash of outgoing surface radiance, and the world-point lookup is `giIrradiance` on the DDGI atlas, called only from compute kernels | `shaders/gi_cache_common.h:33-47`, `shaders/gi_common.h:51-79` | ticket 35a (particle lighting from the DDGI irradiance field; owner E7: "radiance cache" read as the DDGI field) |
| R24 | GI is off by default and needs `--rt on` and a non-legacy lighting mode | `src/core/launch_options.h:463`, `src/core/launch_options.cpp:1370,1423` | tickets 14a (ambient source of the Transparency fragment equals the resolve's, directive N25), 16 (DDGI term when GI is on) and 35a (particle lighting: DDGI field or declared environment) |
| R25 | An unbounded emissive mesh once hung clustered DI (fix: 128 lights per pixel, stratified) | `docs/implementation/F13-F14-CLOSURE-2026-11-12.md:125` | owner (emissive particles as lights: proposed exclusion; particles never enter `LocalLightScene`) |

### 1.4 Decals

| ID | Residue | Evidence | Disposition |
|---|---|---|---|
| R26 | Material albedo / normal / roughness are computed at three independent sites (guides kernel, resolve, indexed-overflow fragments); the F13.1 overflow-emission defect and review M5 are the precedent | `shaders/visibility_resolve.metal:432-525`, `:105-218`, `shaders/forward_surface.inc:128,165,226,258` | tickets 38b1 (one decal function in the resolve and guides sites), 38b2 (exact-module and class sites), 38c (indexed-overflow sites, DEC-6 forced-overflow gate) |
| R27 | Analytic derivatives exist in the resolve; forward pipelines diverge between generic and specialised variants in texture filtering (OPT-2.0) | `src/renderer/visibility_math.h:37-71`, `CLAUDE.md` (post-F8 review) | ticket 39 (decal UV gradients analytic at every site from the pixel ray differential and the geometric plane). Declared deviation, recorded by 38c and by 03's support id `overflow_fragments_plane_from_triangle_derivatives`: the indexed-overflow fragments take the plane normal from the per-triangle `cross(dfdx(worldPos), dfdy(worldPos))` — a raster derivative of one triangle's interpolant, never a 2×2 block across a depth discontinuity; decision 09's "Filtering" paragraph states this exception (amended in round 2), so decision, audit and tickets agree |
| R28 | Secondary RT hits read `materials[]` directly | code map 2, section 4 | owner (decals at secondary hits: proposed exclusion, same as R17) |

### 1.5 Method, tooling and budgets inherited from F15

| ID | Residue | Evidence | Disposition |
|---|---|---|---|
| R29 | Every roadmap box F15.1–F15.4 is unticked; open items by owner decision (`combo-all-lobes-env`, chess subsurface bound, `aniso-narrow-sun`, archive build time, spot falloff on secondary paths) | `docs/F15_HANDOFF.md:206-233` | off-topic (F15 follow-ups, none touches transparency, particles or decals); F16 must keep their state unchanged (`f15_check` RED only by the two declared keys) |
| R30 | The exact resolve module is the default for every scene with material features; identity is stated within one resolve module | `docs/F15_HANDOFF.md:124-135,152-154` | every ticket's Identity field names the module (template); ticket 46 verifies it in the residue audit (item 5) |
| R31 | Archive: 2663 pipeline descriptors, 495.9 MB; the all-architecture archive exceeded the 4 GiB fat limit and CI now builds 8 Apple9+ slices (3.98 GB, last slice offset 3.48 GB); the F15.2 archive build-time budget is not demonstrably met | `docs/F15_HANDOFF.md:190,224-225`, commit 06750122 | ticket 01a (descriptors, native size and slice offsets measured before, `tools/f16_archive_metrics.py`) and 45 row 10 (the same after; owner H3: at most +8 % descriptors, last slice offset < 3.8 GB). The build-time sub-item is NOT an F16 budget: an F15 follow-up (`docs/F15_HANDOFF.md:224-225`), carried by 46 as the reported row 26 (`tools/archive_build_time.py`, status as F15 left it) |
| R32 | The forced-Apple9 battery step ran without `--pipeline-sync` and compared compile-timing artefacts | `docs/F15_HANDOFF.md:307-319` | tickets 04 (the runner appends `--pipeline-sync` and refuses `fallbackDraws > 0`), 01b (forced-Apple9 baselines with `--pipeline-sync`) and 46 (row 11) |
| R33 | The round-5 timing window was flagged disturbed; `f15_d2_aba.sh`, `f15_d2_rotation.sh`, `gpulock.py` and the quiet gate are not versioned in the repository | `docs/F15_HANDOFF.md:168-177`, code map 4 section 5 | ticket 01a (versioned D2 band tool, quiet gate and GPU lock, first in the graph) |
| R34 | Two thresholds were fixed after the first measurement in F15 and the owner rejected two post-hoc fixture changes | `docs/F15_HANDOFF.md:231-232` | decisions 12 / 13 (frozen before measurement), ticket 04 (`THRESHOLDS` pinned against a literal copy of decision 12) and ticket 46 (audit item 7) |
| R35 | `MAX_FUNCTION_CONSTANTS = 8`: the committed archive script peaks at 6 constants per pipeline, 8 is reachable with salt + 22 + 25 + 26 + 27; a ninth constant is dropped silently in release builds | `src/pipeline/pipeline_desc.h:38`, `src/pipeline/pipeline_desc.cpp:12-17` | ticket 02 (12 constants, a 13th is a hard error) |
| R36 | `--debug-split-encoding` has no effect in the mesh / visibility path | `src/app/engine.cpp:2475` | every ticket's path matrix (template): N/A with this reason for the split column, async and transients columns stay; ticket 46 row 4 keeps the regression run with `--debug-split-encoding` |
| R37 | The Khronos Render Fidelity goldens are not approved for download | `docs/F15_HANDOFF.md:144,255` | off-topic (no new request) |

### 1.6 Defects and stale declarations found by this audit

| ID | Finding | Evidence | Disposition |
|---|---|---|---|
| D01 | RT and CSM disagree on a transmissive AND alpha-masked caster: RT accumulates the transmittance of kept texels (ticket 14 closure), CSM keeps it an opaque-masked caster; the comment in `shadow_math.h` and the unit test `tests/test_shadows.cpp:320` still assert the old rule | `shaders/rt_intersections.metal:152-161`, `src/renderer/shadow_math.h:69-80` | ticket 44a (owner J2: fixed; the RT fixture `masked` run with CSM must fail before the fix) |
| D02 | The support table still declares `csm_static_cache_keeps_casters_opaque` although the static cache renders the transmittance map since round 2 | `src/renderer/material_support.cpp:149,156`, `src/platform/metal/shadow_passes.cpp:281-287,618` | ticket 44b (owner J2) |
| D03 | `RtPayloadLite` has no `static_assert`; comments still say "124-byte" payload while the pin is 128 | `shaders/rt_common.h:54-59`, `shaders/reflections.metal:416`, `shaders/shadows.metal:516` | ticket 02 (assert) and ticket 44b (comments, `rg -n "124-byte" shaders src` incl. `src/platform/metal/feature_pipelines.h:91`); F16 must not grow either payload |
| D04 | The subsurface walk's shadow rays see glass as opaque, which is not in the declared exclusion list (a) | `shaders/subsurface_walk.metal:32-35` on 06750122: the glass variant `subsurface_walk_glass` (served while the scene's feature union has transmission) traces a transmitted exit shadow ray (`RT_PROBE_SHADOW_TRANSMITTED`, full `RtPayload`); the plain variant's opaque shadow ray is exact without glass | off-topic (not reproduced on 06750122: closed by the re-read of round 1; ticket 46 quotes it in the residue audit) |
| D05 | `docs/plans/SEQUENCING.md` does not mention F16; its dependencies (F8, F12, F15) live only in `docs/plans/dependencies.json:200-207` | code map 4, section 8 | ticket 46 (A8: `docs/plans/SEQUENCING.md` and the rewritten `docs/plans/F16.md` state them) |
| D07 | The indexed-overflow lit fragments pass a black declared environment and a zero sun angular radius to `shadeSurface`, while the resolve passes the declared values | `shaders/forward_surface.inc:190` vs `shaders/visibility_resolve.metal:285` | ticket 44c (owner J2: fixed in F16 with a fixture that fails first, `tools/f16_overflow_environment_check.sh`) |
| D06 | `GLOSSARY.md` has no term for transparency, visibility buffer, overflow, reactive mask | code map 4, section 9 | ticket 46 (glossary entries; commit 59f36ed9 already carries the terms, 46 re-reads them against the code names) |

## 2. Code map

The re-verification against 06750122 is carried by the tickets: every
`Contracts touched` section names its `file:line` and consumers and was
re-checked against the code in refinement round 1 (reviews `reviews/round-1-*.md`).
Facts of the code maps that changed a disposition above: D04 (re-read,
`shaders/subsurface_walk.metal:32-35`, off-topic); D07 (confirmed,
`shaders/forward_surface.inc:190` vs `shaders/visibility_resolve.metal:285`).

## 3. Known defects reproduced as fixtures

Owner J2 (2026-11-19) puts D01, D02, D03 and D07 inside F16, each with a
fixture that fails first, in separate commits:

| defect | ticket | fixture that fails before the fix |
|---|---|---|
| D01 | 44a | `tools/f15_transport_check.py masked` with the CSM arm (right half T ≈ 0 against the tint) and the inverted `tests/test_shadows.cpp:320` |
| D02 | 44b | doctest: the transmission entry of `currentSupportTable()` without `csm_static_cache_keeps_casters_opaque` |
| D03 | 02 (assert), 44b (comments) | `static_assert(sizeof(RtPayloadLite) == 16)`; `rg -n "124-byte" shaders src` empty |
| D07 | 44c | `tools/f16_overflow_environment_check.sh`: forced-overflow vs meshlet HDR on a lit rig with a declared environment |
| D08 (found by the B0 probes, 2026-11-19) | B0 (the ASan preset cannot be green without it) | the ASan run of `terrain fixture: the stack's feature class…`: heap-use-after-free at `tests/test_terrain_fixture.cpp:152` (range-for over `Built(…).store.materials()`, a member of a temporary), `research/b0-probes/asan-d08-report.txt` |
| B0-T1 (third-party, recorded only) | none: excluded by the project-only sanitizer option | UBSan shift by 32 at `mikktspace.c:1667` (`QuickSortEdges`), `research/b0-probes/ubsan-mikktspace-report.txt` |
