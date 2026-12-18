# 46b residue audit, items 1, 2 and 8 (read-only coverage mapping)

Auditor: read-only, 2026-12-02, worktree `phase-f16` at HEAD `92fe164f` plus the dirty files of the status snapshot. Nothing was built or run.
A verdict here says whether a gate, test, battery step or declared exclusion EXISTS for the phrase; it does not say the battery result is green
(battery attempt 2 was still running; no 46a artefact was read). Verdicts: COVERED, EXCLUDED-DECLARED (quote given), PARTIAL, UNCOVERED.

Notation: `reg` = key registry `tools/f16_keys/<ticket>.py:<line>`; `B<row>` = row of the closure ticket table
(`.scratch/f16/issues/46-phase-closure.md:42-67`: row 18 = f16_check every key, 19 = Apple9, 20 = clips, 21 = self-checks, 22 = validation
layers, 23 = allocations, 24 = D2 band and costs); `man:<step>` = step of `tools/f16_battery/<ticket>.json`; gate ids are the 39 keys of
`tools/f16_thresholds.json` ("ids"); `dec12` = `.scratch/f16/decisions/12-references-metrics-thresholds.md`.

## Anchor drift found while reading (cosmetic but the closure ticket quotes them)
- `docs/plans/F16.md:43-81` does not exist: the file is now 50 lines (rewritten at e631920b). The "task sections" with the words of item 2
  (interpenetrating, tile memory, flat and thick glass, kill/reuse, capsule, overlaps, edges ...) are the PRE-rewrite F16.1-F16.4 sections,
  readable with `git show 0c801de8:docs/plans/F16.md | sed -n 40,85p`. Item 2 below audits BOTH: part A = the current 50-line plan, part B =
  the old per-task implementation / acceptance words (they are what the ticket lists, and they are also what the writer finding F-m18..21
  at `.scratch/f16/reviews/writer-findings.md:107` refers to).
- `docs/ROADMAP.md:718-721` is correct (header 716, F16.5 at 722).
- Spec anchors: the declared approximations are `.scratch/f16/spec.md:532-553` (not 517-538; the doctest comment says 528-549); capsule
  collision is in "Out of Scope" at `.scratch/f16/spec.md:560` (not 545-546; those lines hold approximation (6), particles).

---------------------------------------------------------------------------------------------------------------------------------------
# ITEM 1: `docs/ROADMAP.md:718-721` read literally

Code anchors used (all read): `src/renderer/oit_layout.h:22-45` (constants, `OitBlendingArray`, 8 members each `raster_order_group(0)`);
`src/renderer/oit_rows.h:59-81` (`oitRowDepth`, `oitMergeRows`, `oitInsert`); `shaders/transparency.metal:39` (clear), `:60` (resolve);
`shaders/transparency_draw.metal:211` (`transparency_unlit_fs`), `shaders/transparency_lit.metal:22` (`transparency_lit_fs`);
`src/platform/metal/transparency_passes.cpp:146-168` (`encodeRaster`); `src/rendergraph/tbdr_passes.cpp:319` (`imageblockFits` refusal);
`src/platform/metal/pipeline_cache.cpp:270-285` (driver sample length vs declared).

| # | roadmap phrase | implementing code | tickets | gate ids / battery steps | verdict |
|---|---|---|---|---|---|
| 1.1 | F16.1 "OIT on-tile" | `transparency_passes.cpp:146-168` (clear tile kernel, transparent draws, resolve full-screen triangle), `transparency.metal:39,60`, `transparency_draw.metal:211-262`, composite `transparency.metal:~90` | 07, 09a, 09b, 10, 11, 12, 14a | OIT-1 (reg `04.py:39-43`), OIT-2 (`04.py:45`), OIT-3 (`04.py:47`), OIT-4 (`04.py:49`), OIT-5 (`04.py:53-54`), PR-1 (`04.py:73`), OVF-1 (reg `13b.py:30`, `19.py:118`); B18 + B19 (`09a.a1-a24`, `10.d1-d13`, `09b.a1`) | COVERED |
| 1.2 | F16.1 "imageblock" | `oit_layout.h:22-45` (explicit 48 B imageblock + RGBA16F accumulation = 56 of 64 B sample, tile 32x16); `tbdr_passes.cpp:319` refuses a group that does not fit; `pipeline_cache.cpp:270-285` compares the driver's `imageblockSampleLength()` with the declared 56; `transparency_pass_rules.h:46,58,95,111,173` set `imageblockSampleLength` | 02, 07, 09a | tests `tests/test_imageblock_capacity.cpp:148-225` (16 rows, F16-S1 first-refused sizes, depth costs nothing, 56 B control compiles); GPU probe `--debug-imageblock N`: `man:07.a1` (N=48 served), `07.a2` (N=52 cache refuses), `07.a3` (N=60 graph refuses), all B4; `man:09b.a1` + `09b1.b3` log line `imageblock sample length declared 56, reported 56` in B18 | COVERED |
| 1.3 | F16.1 "raster order group" | `oit_layout.h:35-42`: eight named members each `[[raster_order_group(0)]]`, no array / nested struct (comment `:30-33`); `transparency_draw.metal:234-240` `--debug-oit-skew` dummy loop | 02, 09b | `man:09b1.d1-d2` (B18): `oit-planes-4 --debug-oit-skew 2000` equals the plain capture 0 ULP (mesh path, helper of OIT-2); control `man:09b1.d3` (nested-struct patch must differ) is class "manual" (not an automated battery step). The skew gate runs on the unlit meshlet rig only; lit, indexed, burst and particle fragments share the struct and are covered indirectly (OIT-1/2, PAR-4) | COVERED (control manual) |
| 1.4 | F16.1 "(strumenti TBDR che il desktop non ha)" | rationale, no separate deliverable | | follows 1.1-1.3 | COVERED |
| 2.1 | F16.2 "Vetro" | raster transport: `shaders/transparency_shading.h:~170-242` (`transparencyRowAt`), `shaders/raster_transport.h:10-125`, `src/renderer/raster_transport_math.h`; routing (24) `src/app/engine_f16_glass.cpp`, `SceneStore::routedToRasterTransport` (`scene_store.cpp:1653`); F15 RT/probes transport stays for `--transmission auto` | 23, 24, 25, 25b, 26, 26b, 27, 27b | RAS-1 (reg `25b.py:66`, `26.py`, `27.py:59`, `27b.py:63`), RAS-2 vs F15 RT and Mitsuba (reg `25b.py:69-70`), clip `clip-glass-orbit` (reg `26b.py:31`, B20), route keys `24.py` (B18) | COVERED |
| 2.2 | F16.2 "e liquidi" | `raster_transport.h:80-93` (`rasterTransportLiquidThickness`), `transparency_shading.h:193-203` (liquid path from one opaque-depth read), `raster_transport_math.h:192` (`rasterTransportLiquidPath`) | 28 | RAS-4 (reg `28.py:48`, `ras-liquid-flat-bed/hint=0` control arm), RAS-5; `tests/test_raster_transport_liquid.cpp:526-557` | COVERED |
| 2.3 | F16.2 "rifrazione approssimata" | `raster_transport.h:33-44` (one refraction at entry, exit from thickness hint x scale), `raster_transport_math.h:72` (LOD from roughness and ior), `:115-131` (refract / exit); the approximation is the declared `rasterTransport` table entry (`material_support.cpp:199-217`) | 26, 27, 27b | RAS-1 model (independent Python `tools/f16_raster_reference.py`), RAS-2 physics (thin-walled smooth glass only), RAS-5; thick curved glass published not gated (dec12 "Thick curved glass ... measured and published, not gated") | COVERED |
| 2.4 | F16.2 "assorbimento" | `shaders/materials/bsdf.h:620` (`bsdfVolumeAbsorption`), `shaders/material_shading.h:1218-1220` (volume absorption of the transmitted weight), `transparency_shading.h:201-203` (liquid absorption over the scene path) | 27, 28 | RAS-3 (reg `27.py:69`, closed form `c^(x/d)`, control `attenuation-distance-doubled`), RAS-4 | COVERED |
| 3.1 | F16.3 "Particelle GPU" | `src/platform/metal/particle_passes.cpp`, `src/app/engine_f16_particles.cpp:90` (pass added after the atmosphere, before the Transparency pass) | 30, 31a, 31b, 32, 33a, 33b, 34, 35a, 35b | PAR-1..PAR-7 incl. PAR-4b; B18, B21 (`--debug-particles 8` + `order|seed|drop` corruptions) | COVERED |
| 3.2 | F16.3 "simulazione in compute" | `shaders/particles.metal:45` (`particle_update`), `:75`/`:104` (`particle_compact_scan`/`_write`), `:122` (`particle_spawn`); order `shaders/particle_order.metal:30-96`; maths `src/renderer/particle_math.h` (no division/exp/pow, FP strict: `tests/test_particle_math.cpp:139,155`) | 30, 31a, 31b, 32 | PAR-1 (reg `31b.py:17-25`: 0 ULP against the CPU re-simulation `src/renderer/particle_resim.cpp`, controls `order`, `seed`, `drop`), PAR-2 (reg `30.py:13`, ctest `par2-ballistic`) | COVERED |
| 3.3 | F16.3 "rendering con mesh shader" | `shaders/particles_raster.metal:53` (`particle_draw_args`), `:84` (`[[mesh]] particle_mesh`, no object stage, 2D grid), `:176` (`particle_fs` on the OIT imageblock); host `src/platform/metal/transparency_passes_particles.cpp:91` (`drawMeshThreadgroups`) | 33a, 33b | PAR-4 (reg `33a.py:15-16`, control "pool order when depth ordering is on"), PAR-4b (reg `33a.py:17`, `33b.py:20`), PAR-6, PAR-7 | COVERED |
| 3.4 | F16.3 "collisione con la depth" | `shaders/particles_collide.metal:71` (`particle_update_depth`), `src/renderer/particle_collide.h:1-16` (contract), opaque depth copy `src/platform/metal/opaque_depth_copy.cpp` | 23b, 34 | PAR-3 (reg `34.py:17` + 9 path keys, control `restitution-1`), `--debug-opaque-depth` self-check (B21) | COVERED |
| 3.5 | F16.3 "luce dalla radiance cache" read literally (the F12 radiance cache) | not implemented as such | | owner item E7, `.scratch/f16/decisions/00-owner-batch.md:83-84`: "'Luce dalla radiance cache' of the roadmap is read as **the DDGI irradiance field** (the F12 radiance cache is a surface hash, not a field)" | EXCLUDED-DECLARED |
| 3.6 | the E7 reading: light from the DDGI irradiance field | `shaders/particles_light.metal:27-37` (`particleAmbient`: six-axis `giIrradiance` mean), `:56` (`particle_light`), `:73` (`particle_light_rt`); `src/renderer/particle_light_math.h` | 35a | PAR-5 (reg `35a.py:20-21`: `particles-lit-sun`, `particles-lit-gi` open DDGI furnace, control `lit-forced-unlit`, + @apple9 @rt-off @atmosphere) | COVERED |
| 4.1 | F16.4 "Decal" | `src/platform/metal/decal_passes.cpp:218-300` (graph, rows, mask), `src/app/engine_f16_decals.cpp:137`, `shaders/decals.metal:32,45,67`, `src/renderer/decal_math.h`, `decal_apply.h` | 36, 37, 38a, 38b1, 38b2, 38c, 39, 40, 41, 42 | DEC-1..DEC-9 (reg `38b1.py:14-35`, `39.py:12`, `40.py:13-26`, `41.py:13-18`, `04.py:119`), clip `clip-decal` (reg `42.py:35`) | COVERED |
| 4.2 | F16.4 "deferred" | decals applied in the resolve, after the visibility pass: `shaders/decal_hook.h:17` (`applyDecalParameters`), `material_shading.h:825,1016,1346`, `visibility_resolve.metal:549` (guide capture); module `shaders/material_passes_decals.metal` | 38b1, 38b2, 38c | DEC-1 (decal = material, controls `decals-off`, `after-guides`), DEC-3 (outside footprint 0 ULP) | COVERED |
| 4.3 | F16.4 "sul visibility buffer" | surface rebuilt from the visibility buffer: `SurfaceInput` of the resolve (`decal_hook.h:17`), analytic gradients `decal_math.h`, tile mask `decals.metal:45`; overflow twin `forward_surface.inc` blocks (38c) | 37, 38c, 39 | DEC-2 (footprint), DEC-5 (per-pixel surface from the position capture), DEC-6 (meshlet vs forced overflow) | COVERED |
| 1.5 | F16.5 (`ROADMAP.md:722`, "[CANDIDATO] [EDGE]") | none | | `.scratch/f16/spec.md:557` "F16.5 (simulated volumetric smoke and fire) unless promoted"; `docs/plans/F16.md` "F16.5 resta candidato" | EXCLUDED-DECLARED |

Item 1 counts: 18 rows: COVERED 16, EXCLUDED-DECLARED 2 (3.5 literal radiance cache, 1.5 F16.5), PARTIAL 0, UNCOVERED 0.

---------------------------------------------------------------------------------------------------------------------------------------
# ITEM 2: `docs/plans/F16.md`, every implementation and acceptance word

## Part A: the current 50-line plan, statement by statement

| # | plan statement (line of `docs/plans/F16.md`) | implementing code | gates / tests / battery | verdict |
|---|---|---|---|---|
| A1 | Composition order (L12): opaque + F13 lighting -> sky, clouds, froxel fog -> opaque depth copy and colour pyramid -> particle sim -> Transparency pass -> composition -> reconstruction -> post; fog of the fragment's own distance, no double count | `src/app/engine.cpp:2543-2548` (resolve, reflections, atmosphere, `addF16GlassPasses`, `addF16ParticlePasses`, `addF16TransparencyPasses`, then reconstruction); `engine_f16_glass.cpp:65-68` | FOG-1/FOG-2 (reg `04.py:86-87`, `17.py`, control "fog applied at the opaque depth"), PAR-6 (reg `04.py:111`); B18 | COVERED |
| A2 | OIT: MLAB 4 rows, `half4` + `float` = 48 B, eight members each `raster_order_group(0)`, tile 32x16, RGBA16F accumulation (sample 56 of 64) (L13) | `oit_layout.h:22-45` | item 1.2; `tests/test_imageblock_capacity.cpp`; `man:09b.a1`, `07.a1-a3` | COVERED |
| A3 | exact and order independent up to 4 fragments (measured F16-S2) (L13) | `oit_rows.h:81` | OIT-1 (control `submission-order`), OIT-2 (control `dup`); `tests/test_oit_rows.cpp:188-221` (R3 four fragments are a pure sort, R4 five merge nearest-4th/5th, R5 weak order dependence beyond) | COVERED |
| A4 | beyond: merge of the two farthest rows, counted and reported, per-instance back-to-front submission (L13) | `oit_rows.h:59-81` (mark = sign bit of z3), resolve counters `transparency.metal:60-75`, order `src/renderer/transparent_order_math.h`, `shaders/meshlet_transparent_order.metal` | OIT-3 (`oit-quads@count`, control `rows-minus-one`), OIT-5 (`oit-quads`, `oit-quads/order=sorted`, `oit-quads@unsorted` declared arm: reg `11.py:45`), `tests/test_oit_overflow.cpp:364-526` (M2..C3), `--oit-debug overflow` view (`oit-quads@overflow-view`, reg `10.py:32`); `man:10.d13` | COVERED |
| A5 | a-priori capacity check `imageblockFits`, 0 errors on 315 measured cases (L13) | `oit_layout.h:76-85`, `tbdr_passes.cpp:319` | `tests/test_imageblock_capacity.cpp:148,153` (16 rows + first-refused sizes), `man:07.a1-a3`; the "315 cases" figure is the F16-S1 spike's (not re-measured by a gate) | COVERED |
| A6 | cap 4 M transparent triangles per pass; F16-S4: no loss up to 40 M, hardware error beyond (L13) | `src/renderer/transparent_cap_math.h`, `gpu_types.h:1603`, `shaders/meshlet_transparent_order.metal`, `transparency_burst.metal` | PR-1 `oit-partial-render` (reg `04.py:73`, control `no-far`), `tests/test_partial_render.cpp:872-1081`; `man:12.b1-b3`, `12.c1-c5`, `12.e5-e8` (B18); cap fixture B21. The "no loss to 40 M / error beyond" is a spike claim (F16-S4), the gate only exercises the 4 M cap | COVERED |
| A7 | one transparent draw stream (culling off, back faces discarded in the fragment) (L14) | `transparency_draw.metal:218-219`, `encodeTransparentDraws` (`transparency_passes.cpp:201`) | cull-class rigs `cull-classes` (OIT-1, reg `19.py:92`), `cull-mixed-overflow` (OIT-5, `19.py:96`), `cull-lit` (LIT-1, `19.py:101`); `man:09b1.e2` validation control (manual) | COVERED |
| A8 | candidate list built inside "Meshlet candidates"; indexed path in overflow (L14) | `shaders/meshlet_transparent.metal`, `src/platform/metal/mesh_renderer_transparent.cpp`, `transparency_draw.metal:160` (`transparency_vs`) | OVF-1 (15 keys: `13b.py:30-35`, `19.py:118-128`, `19c.py`; control `overflow-opaque`); B18 rows `18.2`, `18.4` (`tools/f16_battery/rows.json`) | COVERED |
| A9 | raster order of mesh-shader primitives verified by a gate before relying on it, fallback to indexed draw (L14, L47) | skew dummy loop `transparency_draw.metal:234-240`, `transparency_lit*.metal` | `man:09b1.d1-d2` (B18), control `09b1.d3` manual; fallback id `transparent_draws_indexed_every_frame` is fallback-only and absent (completeness doctest `test_f16_support_table.cpp:136-141,237-245`); battery pending P4a (ICB fallback) is conditional (`tools/f16_battery/pending.json`) | COVERED (control manual) |
| A10 | lighting of transparent fragments (decision 06): `shadeSurface` in the fragment, directionals + up to 8 local lights, one lite shadow ray with RT (CSM without), DDGI irradiance at the geometric normal or declared environment, ambient specular; no ReSTIR / RT reflections / probes / denoiser (L15) | `transparency_lit.metal:22`, `transparency_lit_rt.metal`, `transparency_lit_csm.metal`, `transparency_lit_vc.metal`, `transparency_shading.h:63` | LIT-1 (reg `14a.py:29`, `14b.py`, `19.py:101`), LIT-2 (`15a.py`, `15b.py:38`), LIT-3 (`16.py:32`), OVF-1 lit arms (`19.py:125`) | COVERED |
| A11 | measured costs: 0.56 ms per unlit full-screen layer (F16-S5), about 1.2 ms per lit layer, four lit full-screen layers do not fit 60 fps (L15, L47-48) | | ticket 45 `tools/f16_costs.py:63-78` (decision-13 rows 3 "lit blended per pane" 1.2 ms, 4 "four panes" 2.8 ms), B24 (`man:45.json`); not yet measured | COVERED (pending B24) |
| A12 | glass and liquids (decision 07): `--transmission auto` keeps F15 (RT with `--rt on`, probes without); raster transport samples the opaque pyramid (Khronos model: one refraction, thickness x scale, LOD from roughness and ior, `c^(x/d)`, foreground test, off-screen fallback to the environment); mandatory for BLEND glass and liquids; dispersion only on raster (L16) | `engine_f16_glass.cpp`, `scene_store.cpp:1650-1660`, `raster_transport.h`, `transparency_shading.h:~170-242` | RAS-1..RAS-6 (reg `25b.py`, `26.py`, `27.py`, `27b.py`, `28.py`, `04.py:99`), PYR-1 (reg `23.py:13`), route keys (`24.py:32` `route-support`, B18 row `24b1.json`), `man:24b1`; F15 default unchanged: B8, B12 | COVERED |
| A13a | particles (decision 08): pool 65 536 (to 1 048 576), bit-reproducible sim, back-to-front list, mesh shader on a 2D grid, depth-copy collision, isotropic light (sun with shadow ray + mean of six DDGI reads) (L17) | item 1.2-1.4 anchors; `particles_raster.metal:84`; pool cap `particles-cap@count` | PAR-1..PAR-7 (see 3.2-3.6); cap 1 048 576 arm `cost-particles/n=1048576` (`tools/f16_costs.py:160`) reported not gated | COVERED |
| A13b | particles outside the TLAS, shadows and light list (L17) | structural (particles are not scene instances; `.scratch/f16/issues/31b-...md:62` "mirrored instances: N/A — particles are not instances") | declared approximation (6), ids `not_in_tlas_reflections_or_gi`, `no_shadows_cast`, `not_light_sources`; no gate asserts the absence | EXCLUDED-DECLARED |
| A14 | decals (decision 09): max 64, per-frame table, tile mask, two hook points in `shadeSurface` (base parameters; normal and emission) active at every site of the lit path, analytic gradients, normals by surface gradient (Mikkelsen), decals attachable to instances, absent at secondary RT hits (L18) | `decal_hook.h:17,60,72`, `material_shading.h:825,1016,1346`, `decals.metal:67` (`decal_rows_resolve`, attached rows), `decal_layout.h` (DECAL_MAX) | DEC-1 (modes unlit, clustered, restir, ddgi, rtrefl: reg `38b1.py:14-24`), DEC-2, DEC-4, DEC-5, DEC-6, DEC-8, DEC-9; secondary-hit absence = declared (id `absent_at_secondary_rt_hits`, HDR difference published by `dec-equal-ddgi@hdr` / `dec-equal-rtrefl@hdr`, `38b1.py:23-24`, ungated) | COVERED |
| A15 | rays and shadows (decision 10): blended surfaces shade by coverage (transmitted rays, CSM transmittance map), invisible to reflections, GI, AO and fog, outside the light list (L19) | `src/renderer/rt_blend_rules.h`, `shadows.metal` (CSM coverage) | SHD-1 (`18a.py` `shd1-coverage@rt`), SHD-2 (`18b.py` `shd2-coverage@csm`, `@csm-cache`), SHD-3 ghost identity in lighting modes A/B/C incl. RT reflections, RTAO, DDGI/cache GI, fog (`18a.py`, `tools/f16_blend_ray.py:75-78`, control `tlas-opaque`) | COVERED |
| A16 | zero cost without F16 features (decision 11): passes and code only when the scene uses the feature, reserved function constants 28 and 29 (undefined = absent), descriptors of existing scenes identical to the byte, passes enter the graph only with ready pipelines, runtime BLEND edit waits for pipelines (L20) | `transparency_passes.cpp:87` (`passReady`), `engine_f16_*.cpp` lanes | absence key `tools/f16_absence.py` (B18 `18.1`), B4, B6 (`tools/f16_activation_check.sh` on the toggle rigs), B7 (`f16_exact.sh` 5/5), `man:09b1.f1-f3` | COVERED |
| A17 | MetalFX temporal with denoise out of F16 (L21) | launch refusal: `--transmission raster --lighting-denoise metalfx` (`tests/test_f16_options.cpp:88,556`) | declared (3), owner B3; ids `refused_with_metalfx_temporal_denoised`, `metalfx_temporal_denoised_composited_with_reactive_1` | EXCLUDED-DECLARED |
| A18 | owner decisions (L25): new baselines for four corpus models, raster transport optional, budgets of decision 13, archive <= +8 % descriptors and last slice < 3.8 GB, D01-D03 and D07 fixed with fixtures | | B17 (`tools/f16_corpus.py`, ticket 43), B24 (`f16_costs.py`, budgets `:65-77`), B25 (`f16_archive_metrics.py`), tickets 44a/44b/44c | COVERED |
| A19 | verification (L29): independent references per subsystem (CPU ordered compositing, Python raster model, F15 RT and Mitsuba 3.9.1, CPU re-simulation, analytic decal projection); 39 frozen gates with threshold, floor, ROI, negative control; clips with F13.6 thresholds; regression after every ticket | `tools/f16_reference.py`, `f16_raster_reference.py`, `f16_particles_reference.py`, `particle_resim.cpp`, `f16_check.py` THRESHOLDS | the 39 ids (`tools/f16_thresholds.json`), clips B20 (`f16_clip_check.py`: `blend`, `glass`, `particles`, `decal` groups), regression rows B2-B10 | COVERED |
| A20 | declared approximations paragraph (L35) | `material_support.cpp:169-257` | audited in item 8(b) | COVERED (see item 8) |
| A21 | open risk: raster order of mesh shaders with imageblock (L39) | = A9 | `man:09b1.d1-d3` | COVERED (control manual) |
| A22 | open risk: static linking of intersection functions in mesh pipelines with imageblock, one-day timebox, indexed fallback (L40) | `transparency_lit_rt.metal`, pipeline linking (ticket 15a "Timebox and fallback" `15a-...md:143-146`) | LIT-2 `lit-shadow@rt` (reg `15a.py`) and the RT arms; no fallback id present in the table (fallback-only `transparent_draws_indexed_every_frame` absent), so the mesh+RT path is the shipped one | COVERED |
| A23 | open risk: partial render undocumented by Apple; cap and cap fixture (L41) | = A6 | PR-1, B21 | COVERED |
| A24 | open risk: archive growth near the CI fat-file limit (L42) | | B25 `tools/f16_archive_metrics.py` (<= 2876 descriptors, last slice offset < 3.8e9 B), B26 build time reported | COVERED |
| A25 | open risk: cost of lit transparents, about 1.2 ms per full-screen layer, four layers not 60 fps (L43) | | = A11 | COVERED (pending B24) |

Not audited here (other items): "Uso/Attivazione" (L9), "Ticket e grafo" (L33; item 5), "Consegna" process text (L47; item 4/handoff).

## Part B: the words of the old task sections (= the words listed in item 2 of the closure ticket)

| # | word (old plan section, `git show 0c801de8:docs/plans/F16.md`) | implementing code | gate / test / battery step | verdict |
|---|---|---|---|---|
| B1 | F16.1 impl "numero layer bounded e merge deterministico" | `OIT_ROWS = 4` (`oit_layout.h:22`), `oitInsert` (`oit_rows.h:81`) | `tests/test_oit_rows.cpp:150-242` (R1..R6), OIT-2, OIT-5 | COVERED |
| B2 | "overflow conta e usa approssimazione documentata" | sticky overflow mark `oit_rows.h:59-81`; resolve counters `transparency.metal:60-75` | OIT-3, `transparency.overflow_pixels_last` (`man:10.d13`), support ids `beyond_4_farthest_rows_merged_weakly_order_dependent_counted` (`material_support.cpp:172`) | COVERED |
| B3 | F16.1 verif "strati interpenetranti" | rigs `oit-planes-2/3/4`, `oit-occluded` (`.scratch/f16/issues/04-...md:173`: planes listed in slot order interpenetrate; `09b-...md:111`) | OIT-1 (reg `04.py:39-43`, control `submission-order`; reference `tools/f16_reference.py`, `tools/test_f16_reference.py:251` two interpenetrating planes swap order and tie on the line) | COVERED |
| B4 | "ordine invertito vs sort reference" | `--debug-oit-order forward|reversed|shuffle:N` | OIT-2 `oit-planes-4@orders` (reg `04.py:45-55`: forward, reversed, 5 shuffles, control `dup` = one fragment drawn twice) vs CPU back-to-front composite `tools/f16_reference.py` | COVERED |
| B5 | "memoria tile" | `imageblockFits` (`oit_layout.h`, `tbdr_passes.cpp:319`) | `tests/test_imageblock_capacity.cpp:148-225`, `man:07.a1-a3` (B4), `man:09b.a1` log 56/56 (B18) | COVERED |
| B6 | "partial render" | cap `transparent_cap_math.h`, burst pipeline `transparency_burst.metal` | PR-1 (reg `04.py:73`), `man:12.b1-c5`; declared approximation (10) | COVERED |
| B7 | "qualità dell'overflow" | oitInsert merge, back-to-front per-instance dispatch | OIT-5 (sorted p99 <= 0.5 %), OIT-3, OVF-1; unsorted arm reported not gated (`11.py:45`) | COVERED |
| B8 | F16.2 impl "Thickness e indice rifrazione" | `raster_transport.h:33-44`, volume thickness x instance scale, KHR ior | RAS-1 (`ras-volume-slab@model`, control `no-offset`), `tests/test_raster_transport_volume.cpp` | COVERED |
| B9 | "sample scene-color separato dal target scritto" | the pyramid is a graph transient built from the lit and fogged opaque image (`src/platform/metal/opaque_pyramid.h:15-24`), read at Fragment stage (`transparency_pass_rules.h:621`) | PYR-1 (reg `23.py:13`, 9 keys, control `box`), `tests/test_raster_transport.cpp:5` (G1: Transparency pass reads the pyramid at Fragment stage behind a Dispatch -> Fragment barrier) | COVERED |
| B10 | "Beer-Lambert absorption" | `bsdf.h:620`, `material_shading.h:1218-1220` | RAS-3 (reg `27.py:69`), RAS-4 | COVERED |
| B11 | F16.2 verif "Vetro piano" (flat) | thin-walled smooth pane | RAS-1 `ras-thin-smooth@model` (reg `25b.py:66`), RAS-2 RT + Mitsuba (`25b.py:69-70`), `ras-thin-rough` arms | COVERED |
| B12a | "Vetro spesso" (thick slab) | volume boundary rule `raster_transport_math.h:145` | RAS-1 `ras-volume-slab@model` (reg `27.py:59`, slabs 0.2 m, yaw +25 / -35 degrees), `ras-absorption` | COVERED |
| B12b | thick curved glass against ground truth | | dec12: "Thick curved glass against ground truth is measured and published, not gated: the difference is the declared approximation" | EXCLUDED-DECLARED |
| B13 | "sfondo mancante" (missing background) | `rasterTransportEdgeWeight`, `transparencyFallbackRadiance` (`transparency_shading.h:~136-142`), `raster_transport.h:58-78` | RAS-5 (reg `27b.py:62`, control `edge-clamp`), RAS-1 `ras-offscreen@model` (`27b.py:63`) | COVERED |
| B14 | "grazing angle" (ticket: "in the rigs of 27, writer finding F-m18..21") | exit-point handling at or behind the camera plane `raster_transport_math.h:157-176` | NO rig is grazing. Ticket 27 rigs: slabs at yaw +25 and -35 degrees (`27-...md:55-58`); 27b `ras-offscreen` incidence about 68 degrees (`27b-...md:60-61`). No `grazing`/`oblique` token in any F16 ticket for glass (`rg -i grazing .scratch/f16/issues` hits only the decal ticket 39); writer finding F-m18..21 says "grazing-angle case added to ticket 27 rigs" but ticket 27 does not contain it | PARTIAL |
| B15 | "fallback reflection/colore" (fallback colour when the refracted exit is unavailable) | environment along the refracted direction with edge fade (`transparency_shading.h:136-142`, `raster_transport.h:58-78`); F15 probes/RT keep reflection for `--transmission auto` | RAS-5 (control `edge-clamp`), `tests/test_raster_transport_foreground.cpp` (ids `offscreen_exit_uses_declared_environment_edge_fade_0_05_inside_screen`) | COVERED |
| B16 | "senza feedback illegale" (glass: no sampling of a target while written) | structural: pyramid and depth copy are separate transients (`opaque_pyramid.h:15-17`, `transparency_passes_raster.cpp:25-34`) declared as Fragment-stage reads (`transparency_pass_rules.h:621,632`) | test G1 `tests/test_raster_transport.cpp:5`; B22 validation layers on every F16 rig (Metal 4 has no hazard tracking, so the layer cannot prove it); no gate id, no negative control that the glass path cannot sample a written target | PARTIAL |
| B17 | F16.3 impl "Spawn/update/compact GPU in fixed buffers" | `particles.metal:45,75,104,122`, buffers via `context.memory()` | PAR-1 0 ULP vs CPU re-sim, `tests/test_particle_check.cpp:573` (kernel stand-in equals ParticleResim after 600 steps) | COVERED |
| B18 | "collisioni depth" | `particles_collide.metal:71`, `particle_collide.h` | PAR-3 (reg `34.py:17`, 9 keys, control `restitution-1`, resting-contact bound) | COVERED |
| B19 | "collisioni ... capsule" | not implemented | `.scratch/f16/spec.md:560` (Out of Scope): "capsule collision"; `.scratch/f16/issues/34-particle-depth-collision.md:198` "capsule collision (out of F16)"; writer finding F-m18..21: "capsule collision declared out" | EXCLUDED-DECLARED |
| B20 | "emissione mesh indiretta" | `particles_raster.metal:53` (`particle_draw_args`), `transparency_passes_particles.cpp:91` (indirect `drawMeshThreadgroups`) | PAR-4b `particles-budget@count` (`33a.py:17`), `particles-cap@count` (`33b.py:20`), PAR-4 | COVERED |
| B21 | F16.3 verif "Pool pieno" | pool capacity, drop counter | PAR-1 rig `--particle-capacity 4096`, demand about 4800, drops from step 110 (`31a-...md:104-106`, `30-...md:94-99`), control `drop`; PAR-4b cap rig | COVERED |
| B22 | "kill/reuse" | orphan kill, stable compaction, emitter id reuse | PAR-1: E1 destroyed before step 300 and re-created before 301 with the same id (`30-...md:94-99`), controls `order` (unstable compaction), `drop`; `--debug-particles-corrupt` (B21) | COVERED |
| B23 | "pausa" | `dt = 0` writes nothing (`31a-...md:26`, `30-...md:19-21`) | acceptance key `particles-pool-pause` (reg `31b.py:21`, gate None, gated True, 31 byte-identical dumps); its control `pause-kills` is a recorded local patch (`31b-...md:84-85`), not an automated step | COVERED (control manual) |
| B24 | "seed" | counter hash `particles_math.h`, `seed` corruption switch | PAR-1 control `seed` (`--debug-particles-corrupt seed`), clip `clip-particles-light` control `reseed` (reg `35b.py:42`) | COVERED |
| B25 | "nessun overflow nascosto" | `dropped_total`, id `full_pool_drops_counted`, capped list counted | PAR-1 `drops ok` + control `drop`; PAR-4b cap counts; `particles.dropped_total` report field | COVERED |
| B26 | "costi sim+raster inclusi" | | ticket 45 `tools/f16_costs.py:67` budget row 8 (sim 0.8 ms, raster 1.5 ms, 12 MiB) and `:151-161`, B24 / `man:45.json`; not yet measured | COVERED (pending B24) |
| B27 | F16.4 impl "Ricostruire superficie dal V-buffer" | resolve hook `decal_hook.h:17`, `visibility_resolve.metal:549` | DEC-1, DEC-2, DEC-5 | COVERED |
| B28 | "proiettare materiali" | `decal_apply.h` (per channel `p*(1-w)+d*w`), analytic gradients `decal_math.h` | DEC-1 (decal = material 0 px), DEC-5 texture, DEC-4 normal | COVERED |
| B29 | "applicare ordine esplicito prima del lighting" | rows in table order, tie order (sort order, id); hook before the lighting terms `material_shading.h:825` | DEC-9 `dec-order` (reg `41.py:14`, control `order`), DEC-1 control `after-guides` (`38b1.py:15-18`) | COVERED |
| B30 | F16.4 verif "Sovrapposizioni" | | DEC-9, DEC-2 `dec-order-footprint` (`41.py:16`), `dec-attach` DEC-8 (foreign-slot overlap about 870 px) | COVERED |
| B31 | "bordi" (edges) | | DEC-2 footprint (control `box-scaled`), DEC-5 incl. ROI_edge at depth discontinuities (control `decal-textured-quad-derivatives`, `39-...md:113-123`) | COVERED |
| B32 | "alpha" | `w = opacity x baseColor.a x texel.a` (`decal_apply.h` header) | DEC-5 (reg `39.py:12`), DEC-1 `decal-textured-1x1-*` (`39.py:19-20`), `39-...md:137` "Alpha edge of T1: 0 ULP against `-away`" | COVERED |
| B33 | "normal blend" | `applyDecalNormal` (`decal_hook.h:60`), surface-gradient normal rows | DEC-4 (reg `40.py:13`, planes and sphere, control "blend with the projector direction"), DEC-7 emission | COVERED |
| B34 | "nessun sampling di target mentre scritto senza contratto legale" (decals) | decal path reads the bindless decal textures (`shaders/decal_texture.h`) and the already-produced visibility data; no render target is sampled | no gate, no test keyed to the claim, no negative control; only B22 validation layers (no hazard tracking in Metal 4) | PARTIAL |

Item 2 counts (part A 26 rows + part B 35 rows = 61 rows; B12 is split into B12a and B12b): COVERED 54 (rows marked "control manual" or
"pending B24" are counted COVERED: they have a gate, only the control or the measurement is not yet an automated result), EXCLUDED-DECLARED 4
(A13b, A17, B12b, B19), PARTIAL 3 (B14 grazing angle, B16 no illegal feedback glass, B34 no target sampling decals), UNCOVERED 0.
(Part A: COVERED 24, EXCLUDED-DECLARED 2. Part B: COVERED 30, EXCLUDED-DECLARED 2, PARTIAL 3.)

---------------------------------------------------------------------------------------------------------------------------------------
# ITEM 8: declared approximations

## 8(a) The support table (`src/renderer/material_support.cpp:167-257`, header `material_support.h:49-58`)

Table check: 5 F16 entries hold 79 ids (alphaBlend 28, rasterTransport 17, dispersion 3, particles 15, decals 16): `material_support.cpp:169-257`;
`tests/test_f16_support_table.cpp:197-224` (literal list typed from ticket 03, each id in exactly one entry, in order, control missing /
duplicate id at `:226-246`). Fallback-only ids `transparent_draws_indexed_every_frame`, `attached_decal_local_transform_change_not_a_history_revision`
are absent by rule (`test_f16_support_table.cpp:112-115,136-141`).

Emission into the run report (all by whole entry string, never per id):
- P-A materials JSON `materials[].encodings[]` / `features[]`: `material_support.cpp:363-364` (`alpha_blend` encoding for alphaMode BLEND, alphaBlend ids),
  `:371-376` (`dispersion` encoding, dispersion ids), `:366-367` + `:330-332` (`thickness_source` encoding with the two liquid ids), `:531-548`
  (`withTransmissionTransport`: a routed material's `transmission` feature gets the rasterTransport ids and `transport: "raster"`); serialised by
  `supportToJson` (`:466-529`, encodings `:500-503`), stored in `report.materialsJson` at `src/app/engine.cpp:889-893` (only when at least one valid
  material report exists; validation scenes get one through `GpuScene::setMaterialDescription`, `gpu_scene.cpp:204-216`) and rewritten with the transports at
  `src/app/engine_f16_glass.cpp:127-132`.
- P-B `systems[]` (particles, decals) inside the same materials JSON: `material_support.cpp:517-527` (so only when P-A is emitted).
- P-C report objects `particles.support/approximation` and `decals.support/approximation`: `src/diagnostics/f16_report_state.cpp:55-56,66-67`, serialised
  `src/diagnostics/bench_report.cpp:243,256`, filled by `fillF16ReportState` at `src/app/engine.cpp:919` for every report on the visibility path and the
  forward path (objects are `present` even without the feature).

| entry | ids | tickets (ticket 03 table) | emission | check that a scene using the feature reports it | verdict |
|---|---|---|---|---|---|
| alphaBlend | 28 (listed below) | 09a..22, 38b1 | P-A `alpha_blend` encoding of every BLEND material | `tests/test_blend_mode.cpp:150-165` (glTF-loaded scene: `materialSupport()[0].encodings` has `alpha_blend` iff BLEND), `:248-288` (builder + JSON + `MATERIALS` line; approximation equals `table.alphaBlend.approximation`); the F16 corpus publishes it for four Khronos models (`tools/f15_corpus_notes.json:13,157,167,197`, guard `tools/test_f16_corpus.py:35`) | COVERED (doctest) |
| rasterTransport (15 ids on the transmission feature + 2 liquid ids) | 17 | 24, 26-28, 03, 20a | P-A: transmission feature of a ROUTED material (`material_support.cpp:541`), liquid ids also as `thickness_source` | `tests/test_transmission_route.cpp:930-973` (R8: transport attached at report time, routed gets `rasterIds`, omitted when empty), `tests/test_raster_transport_liquid.cpp:526-557` (S2 incl. table comparison `:545`), `tests/test_raster_transport_foreground.cpp:433`; real run: key `route-support` (reg `24.py:32`, `tools/f16_route_check.py:276-296`) asserts only `transport` and the first raster id prefix `one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale;` | COVERED (doctest) |
| dispersion | 3 | 29 | P-A `dispersion` encoding (volume + transmission active, dispersion > 0) | `tests/test_raster_transport_dispersion.cpp:387-431` (D4: listed with the transmission's transport, `approximation == table.dispersion`, absent when dispersion 0 / no transmission) | COVERED (doctest) |
| particles | 15 | 31a-35b, 20a | P-C always (visibility and forward path), P-B when P-A exists | `tests/test_f16_report.cpp:240-250` (objects repeat the table entries, whole string equal), `tests/test_f16_support_table.cpp:263-280` (systems array) | COVERED (doctest) |
| decals | 16 | 36-42, 38b1, 38c | P-C always, P-B when P-A exists | same two doctests | COVERED (doctest) |

Per-id list (every id: entry, implementing ticket from ticket 03, extra references found outside the table and its doctest; all emitted through the entry's path above):

| id | entry | ticket | other references (rg over src tests tools shaders docs) | verdict |
|---|---|---|---|---|
| blending_array_exact_up_to_4_fragments_per_pixel | alphaBlend | 09b | none | COVERED |
| beyond_4_farthest_rows_merged_weakly_order_dependent_counted | alphaBlend | 10 | none | COVERED |
| transparent_geometry_capped_at_4m_triangles_per_pass_excess_not_drawn_counted | alphaBlend | 12 | none | COVERED |
| partial_render_flush_not_reproducible | alphaBlend | 12 | none | COVERED |
| indexed_overflow_frames_not_sorted_back_to_front | alphaBlend | 13b | none (counter `transparency.unsorted_frames_total`, ticket 03 table) | COVERED |
| lighting_sun_one_unfiltered_shadow_ray | alphaBlend | 15a | `tools/f15_corpus_notes.json`, `tools/test_f16_corpus.py` | COVERED |
| local_lights_unshadowed_at_most_8_nearest | alphaBlend | 14a | none | COVERED |
| no_restir_rt_reflections_probes_or_emissive_triangle_lights | alphaBlend | 14a | corpus notes | COVERED |
| lite_shadow_rays_see_glass_opaque | alphaBlend | 15a | none | COVERED |
| rt_sun_ray_on_transparent_fragments_with_csm_opaque_receivers | alphaBlend | 15a | none | COVERED |
| textured_surfaces_use_raster_derivatives | alphaBlend | 14a | none | COVERED |
| transparent_fragments_use_fast_resolve_module | alphaBlend | 14b | corpus notes | COVERED |
| no_csm_shadow_from_blended_casters_on_transparent_fragments | alphaBlend | 15b | none | COVERED |
| thin_subsurface_back_lobe_uses_own_front_irradiance | alphaBlend | 16 | none | COVERED |
| no_aerial_perspective | alphaBlend | 17 | none | COVERED |
| excluded_inside_or_above_cloud_layer | alphaBlend | 17 | none | COVERED |
| invisible_to_reflection_gi_ao_fog_rays | alphaBlend | 18a | corpus notes | COVERED |
| coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map | alphaBlend | 18a | corpus notes | COVERED |
| blended_transmissive_casts_coverage_only | alphaBlend | 18a | none | COVERED |
| blended_emissive_mesh_not_a_light | alphaBlend | 18a | none | COVERED |
| csm_coverage_of_blended_casters_ignores_color0_alpha | alphaBlend | 18b | `shaders/shadows.metal` (comment) | COVERED |
| no_decals_on_blended_surfaces | alphaBlend | 38b1 | none | COVERED |
| no_depth_or_motion_written | alphaBlend | 09a | corpus notes | COVERED |
| lit_blended_surfaces_not_under_metalfx_temporal | alphaBlend | 20a | none | COVERED |
| metalfx_temporal_denoised_composited_with_reactive_1 | alphaBlend | 20a | none | COVERED |
| runtime_blend_edit_held_until_pipelines_final_counted | alphaBlend | 22 | none (counters `held_blend_materials_last`, `deferred_draws`) | COVERED |
| legacy_forward_path_renders_opaque | alphaBlend | 06 | none (report reason `forward path`, warning `f16OpaqueBlendWarning`, `f16_report_state.cpp:~77`) | COVERED |
| csm_lookup_on_transparent_fragments_single_cascade_no_blend | alphaBlend | 15b | none | COVERED |
| one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale | rasterTransport | 27 | `tools/f16_route_check.py:58` (real-run prefix assert) | COVERED |
| one_pyramid_sample_roughness_lod | rasterTransport | 26 | none | COVERED |
| no_transparents_in_the_refraction | rasterTransport | 26 | none | COVERED |
| scalar_transmittance_for_what_is_behind | rasterTransport | 26 | none | COVERED |
| refraction_samples_fogged_opaque_image_layer_adds_own_in_scatter | rasterTransport | 26 | none | COVERED |
| thin_walled_closed_meshes_refract_on_both_faces | rasterTransport | 26 | none | COVERED |
| composite_clamped_at_zero | rasterTransport | 26 | none | COVERED |
| blend_alpha_is_coverage_on_raster_transport | rasterTransport | 26 | none | COVERED |
| back_faces_of_volume_boundaries_discarded | rasterTransport | 27 | none | COVERED |
| foreground_test_relative_view_depth_margin_0_001 | rasterTransport | 27b | `tests/test_raster_transport_foreground.cpp` | COVERED |
| offscreen_exit_uses_declared_environment_edge_fade_0_05_inside_screen | rasterTransport | 27b | `tests/test_raster_transport_foreground.cpp` | COVERED |
| liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer | rasterTransport (+ `kThicknessSource`, `material_support.cpp:330-332`) | 28 | `tests/test_raster_transport_liquid.cpp` | COVERED |
| liquid_depth_lookup_at_own_pixel_not_refracted_texel | rasterTransport (+ `kThicknessSource`) | 28 | `shaders/raster_transport.h:81`, liquid test | COVERED |
| glass_opaque_to_ao_gi_fog_reflection_rays | rasterTransport | 24 | none | COVERED |
| refused_with_metalfx_temporal_denoised | rasterTransport | 03 | refusal at launch (`tests/test_f16_options.cpp:88,556`); a refused run never reports it | COVERED |
| not_validated_under_metalfx_temporal | rasterTransport | 20a | none | COVERED |
| raster_transport_under_fog_measured_not_validated | rasterTransport | 26b | none | COVERED |
| three_pyramid_taps_per_channel_ior | dispersion | 29 | `raster_transport.h`, `test_raster_transport_dispersion.cpp` | COVERED |
| green_channel_decides_path_foreground_and_fade | dispersion | 29 | `raster_transport.h`, dispersion test | COVERED |
| ignored_on_rt_transport_and_probes | dispersion | 29 | dispersion test (D4, probes / rt transport) | COVERED |
| collision_only_against_camera_visible_depth_thickness_window | particles | 34 | none | COVERED |
| collision_resting_contact_tolerance_1mm_put_back_on_surface | particles | 34 | none | COVERED |
| collision_against_tangent_plane_per_pixel | particles | 34 | none | COVERED |
| no_shadows_cast | particles | 31a | `tests/test_f16_report.cpp:~247` | COVERED |
| not_in_tlas_reflections_or_gi | particles | 31a | none | COVERED |
| not_light_sources | particles | 31a | none | COVERED |
| no_local_light_di | particles | 35a | none | COVERED |
| lighting_isotropic_no_normal | particles | 35a | none | COVERED |
| sun_visibility_1_without_rt | particles | 35a | none | COVERED |
| additive_particles_add_no_in_scatter | particles | 35b | `src/renderer/particle_fog_math.h`, `tests/test_particle_fog.cpp` | COVERED |
| additive_particles_do_not_raise_reactive_mask | particles | 20a | none | COVERED |
| no_decals_on_particles | particles | 31a | none | COVERED |
| no_motion_vectors | particles | 33b | none | COVERED |
| not_drawn_on_legacy_forward_path | particles | 31a | report `reason: "forward path"` (`f16_report_state.cpp:52`) | COVERED |
| full_pool_drops_counted | particles | 31a | none | COVERED |
| opaque_and_alpha_tested_receivers_only | decals | 38b1 | `tests/test_f16_report.cpp:~248` | COVERED |
| absent_at_secondary_rt_hits | decals | 38b1 | none (DEC-1 `@hdr` keys publish the difference) | COVERED |
| absent_on_legacy_forward_path | decals | 38b1 | report `inactive_reason: "forward path"` (`f16_report_state.cpp:62`) | COVERED |
| feature_lobes_not_modified_by_decals | decals | 38b1 | none | COVERED |
| volumetric_subsurface_walk_ignores_decal_base_color | decals | 38b1 | none | COVERED |
| inactive_with_tile_resolve_or_adaptive_shading | decals | 38b1 | `tests/test_f16_report.cpp:208-220` (inactive reasons) | COVERED |
| class_pipelines_compile_on_demand_with_material_binning | decals | 38b2 | none | COVERED |
| at_most_64_excess_dropped_counted | decals | 37 | none (`decals.dropped_last`) | COVERED |
| free_decals_under_hierarchy_or_motion_rejected_counted | decals | 36 | none (`decals.rejected_last`) | COVERED |
| overflow_fragments_plane_from_triangle_derivatives | decals | 38c | none outside table + doctest (deviation measured by DEC-6, reg `04.py:119`) | COVERED |
| decal_textures_isotropic_trilinear | decals | 39 | `shaders/decal_texture.h` | COVERED |
| emissive_decal_not_a_light | decals | 40 | none | COVERED |
| decal_emission_not_attenuated_by_coat | decals | 40 | none | COVERED |
| decal_normal_not_applied_to_clearcoat_or_anisotropy_direction | decals | 40 | none | COVERED |
| ddgi_irradiance_ignores_decal_normal | decals | 40 | none | COVERED |
| no_reactive_rule_for_moving_decals_metalfx_temporal | decals | 42 | `tools/f16_keys/42.py:251`, `tools/f16_decal_attach.py:384` | COVERED |

Cross-cutting rows for 8(a):

| # | finding | evidence | verdict |
|---|---|---|---|
| X1 | No key of `tools/f16_keys/*.py` asserts the F16 ids in a real run's report; the only real-run assert is `route-support` (transport + first id prefix of the raster list, `tools/f16_route_check.py:276-296`). The per-id "scene that uses the feature reports it" evidence is the builder-level doctests above; the corpus (B17) publishes the lists, ungated. The audit must therefore read the 46a report artefacts to discharge "in the report of a scene that uses the feature" | `rg alpha_blend|thickness_source tools` has no assertion hit; `tools/f16_corpus.py:500-519`, `tools/f15_corpus.py:222-234` only summarise | PARTIAL |
| X2a | fallback-only id `attached_decal_local_transform_change_not_a_history_revision` joins the decals entry only if the clip of ticket 42 lands on outcome B (`42-...md:196-203`, `briefs/42.md:634`); the outcome is decided by B20 (`man:42b.b3-b4`, `CLIPS_PASS = A met`); today the table has the A-state | `test_f16_support_table.cpp:112-115` | PARTIAL (open until the decal clip runs) |
| X2b | fallback-only id `transparent_draws_indexed_every_frame` absent: no ICB fallback fired (`tools/f16_battery/pending.json` P4a conditional; the orchestrator draft `.scratch/f16/battery/46b-audit-draft.md` records "not fired") | | COVERED |
| X3 | the handoff leg ("word for word in the handoff", closure ticket item 8; E7 quote and the 38c deviation text) cannot be checked: `docs/F16_HANDOFF.md` does not exist at this commit (46b writes it after the audit) | `ls docs` | UNCOVERED (expected: written by 46b) |
| X4 | `materials`/`systems` JSON is omitted when no valid material report exists (`engine.cpp:889-893`); particle and decal approximations still reach the report through the `particles` / `decals` objects (P-C) | | note, not counted |

## 8(b) The spec's eleven declared approximations (`.scratch/f16/spec.md:534-553`) mapped to support ids

The mapping below equals the doctest table `tests/test_f16_support_table.cpp:94-109` (`specCoverage()`, checked against the real table at `:248-261`).

| # | spec text | support ids (entry) | gate / evidence that the approximation is the measured behaviour | verdict |
|---|---|---|---|---|
| (1) | blending array exact to 4 fragments, merge beyond, overflow counted (`spec.md:534-535`) | `blending_array_exact_up_to_4_fragments_per_pixel`, `beyond_4_farthest_rows_merged_weakly_order_dependent_counted` (alphaBlend) | OIT-1, OIT-3, OIT-5; `tests/test_oit_rows.cpp:204-221` | COVERED |
| (2) | reduced light set, one unfiltered shadow ray, lite rays see glass as opaque (`:536-537`) | `lighting_sun_one_unfiltered_shadow_ray`, `local_lights_unshadowed_at_most_8_nearest`, `no_restir_rt_reflections_probes_or_emissive_triangle_lights`, `lite_shadow_rays_see_glass_opaque` (alphaBlend) | LIT-1/2/3, SHD-1/2 | COVERED |
| (3) | no aerial perspective, none inside or above the clouds, MetalFX temporal denoised: reactive 1 and raster transport refused (`:538-540`) | `no_aerial_perspective`, `excluded_inside_or_above_cloud_layer`, `metalfx_temporal_denoised_composited_with_reactive_1` (alphaBlend), `refused_with_metalfx_temporal_denoised` (rasterTransport) | FOG-1/2 (fog yes, aerial perspective declared no); refusal parsed by `tests/test_f16_options.cpp:88,556`; reactive rules ticket 20a | COVERED |
| (4) | raster-transport model: one refraction, thickness hint, no transparents in the refraction, scalar transmittance behind (`:541-543`) | `one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale`, `one_pyramid_sample_roughness_lod`, `no_transparents_in_the_refraction`, `scalar_transmittance_for_what_is_behind` (rasterTransport) | RAS-1 (model), RAS-2 (physics bound), clip `clip-glass-orbit` | COVERED |
| (5) | liquids by one scene-depth lookup, exact for a plane-parallel layer (`:544`) | `liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer` (rasterTransport; also `thickness_source`), companion `liquid_depth_lookup_at_own_pixel_not_refracted_texel` | RAS-4 (`ras-liquid-flat-bed`, control thickness from the hint) | COVERED |
| (6) | particle collision against the visible depth only, no shadows, not in reflections or GI (`:545-546`) | `collision_only_against_camera_visible_depth_thickness_window`, `no_shadows_cast`, `not_in_tlas_reflections_or_gi` (particles) | PAR-3; absence of shadows / TLAS is structural (no gate) | COVERED |
| (7) | decals on opaque receivers only, absent at secondary hits (`:547`) | `opaque_and_alpha_tested_receivers_only`, `absent_at_secondary_rt_hits` (decals) | DEC-1 guide modes (restir, ddgi, rtrefl), HDR difference published `dec-equal-ddgi@hdr`, `dec-equal-rtrefl@hdr` | COVERED |
| (8) | blended surfaces invisible to reflection, GI, AO and fog rays, coverage shadows only (`:548-549`) | `invisible_to_reflection_gi_ao_fog_rays`, `coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map` (alphaBlend) | SHD-1, SHD-2, SHD-3 (ghost A/B/C incl. RT reflections, RTAO, GI, fog) | COVERED |
| (9) | legacy forward path: blended opaque, no decals, no particles (`:550`) | `legacy_forward_path_renders_opaque` (alphaBlend), `not_drawn_on_legacy_forward_path` (particles), `absent_on_legacy_forward_path` (decals) | report reasons `f16_report_state.cpp:52,62,77`, `tests/test_f16_report.cpp:134-148`; key `oit-planes-4@transparency-off` (`04.py` support), B4/B7 | COVERED |
| (10) | partial render: no loss observed, flush not reproducible, 4 M triangles per pass (`:551-552`) | `transparent_geometry_capped_at_4m_triangles_per_pass_excess_not_drawn_counted`, `partial_render_flush_not_reproducible` (alphaBlend) | PR-1 and the cap fixture; "no loss observed" is the F16-S4 spike measurement, not a table id | COVERED |
| (11) | particle lighting isotropic; decal normals do not bend DDGI (`:553`) | `lighting_isotropic_no_normal` (particles), `ddgi_irradiance_ignores_decal_normal` (decals) | PAR-5 against the declared isotropic model; DEC-4 / DEC-1 ddgi | COVERED |

Item 8 counts: 8(a) 5 entry rows (alphaBlend, rasterTransport, dispersion, particles, decals; the two liquid ids ride on rasterTransport) -> 5 COVERED (doctest); cross rows X1 PARTIAL, X2a PARTIAL, X2b COVERED, X3 UNCOVERED; the 79 per-id rows are all COVERED at doctest level.
8(b) 11 rows: COVERED 11.
Combined item 8 (5 entry rows + 4 cross rows + 11 approximations = 20 rows): COVERED 17, PARTIAL 2 (X1, X2a), UNCOVERED 1 (X3), EXCLUDED-DECLARED 0. (Per-id table: 79 COVERED.)

---------------------------------------------------------------------------------------------------------------------------------------
# Summary of findings that need action

PARTIAL
1. B14 (item 2): "grazing angle" has no glass rig: ticket 27 rigs are yaw +25 / -35 degrees, 27b `ras-offscreen` about 68 degrees; the writer finding says a grazing case was added to ticket 27, it was not.
2. B16 (item 2): "no illegal feedback" (glass fallback / colour sampling) rests on structure (separate pyramid and depth-copy transients, Fragment-stage read declarations, test G1 `tests/test_raster_transport.cpp:5`) and the validation row B22; no gate, no negative control.
3. B34 (item 2): same for decals, "no target sampling while written" (F16.4 old plan word): no keyed check at all.
4. X1 (item 8): no key asserts the F16 ids in a real run's report (only `route-support`, a prefix); builder-level doctests only.
5. X2a (item 8): `attached_decal_local_transform_change_not_a_history_revision` is open until the decal clip (B20, ticket 42) decides outcome A or B.

UNCOVERED
6. X3 (item 8): handoff leg: `docs/F16_HANDOFF.md` does not exist yet (to be written by 46b).

Notes: the closure ticket's anchors `docs/plans/F16.md:43-81`, `spec.md:517-538` and `spec.md:545-546` are stale (see top); several controls are classed "manual" in the manifest (`09b1.d3`, `31b` pause control, `12.c2`, `09b1.e2`) and are not automated battery steps.
