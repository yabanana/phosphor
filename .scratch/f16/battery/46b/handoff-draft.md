<!-- DRAFT 2026-12-03 (46b, orchestrator input). Every battery-dependent placeholder (double square brackets, tag BATTERY) and every unverified point (tag CHECK) is resolved before this text moves to docs/F16_HANDOFF.md. -->
# F16: transparencies, glass, particles and decals — handoff

Branch `phase/f16`, base 06750122 (`main` after the F15 PR #32 and the archive CI fix of 2026-11-17), M5 Max 128 GB (the only device; physical
Apple9/T0 certification stays `EXTERNAL_VALIDATION_PENDING`). Plan: [plans/F16.md](plans/F16.md); spec `.scratch/f16/spec.md`; decisions 00-13
`.scratch/f16/decisions/` plus `2026-12-02-delegated-owner-decisions.md`; 64 tickets `.scratch/f16/issues/` (index `00-index.md`); residue ledger
`.scratch/f16/residues.md` (W-ids below); battery triage `.scratch/f16/battery/triage-2026-12-02.md`; audit working files
`.scratch/f16/battery/46b/`. Roadmap: `docs/ROADMAP.md:716-722` (F16.1-F16.4 implemented, F16.5 not).

F16 adds, behind `--transparency`, `--particles`, `--decals` and `--transmission` (all inert for scenes that do not use them):
(F16.1) an on-tile order-independent transparency pass, a 4-row blending array in an explicit imageblock composited before the upscale,
with lit blended surfaces (sun by RT or CSM, DDGI, fog, coverage shadows) and a forced-overflow indexed path; (F16.2) a raster transport
for glass and liquids that samples an opaque colour pyramid and an opaque depth copy (thin-walled, volume, foreground and off-screen rules,
scene-depth liquids, dispersion); (F16.3) GPU particles (pool kernels, stable depth ordering, mesh-shader raster, depth collision, isotropic
light, fog and soft fade) with a bit-exact CPU re-simulator; (F16.4) deferred decals applied inside `shadeSurface` on the visibility path
(table, tile mask, analytic gradients, normals, emission, attached decals). 1109 commits at 75e912d0 (`git log 06750122..HEAD`); every code
ticket was merged on 2026-11-20..12-02 as "written, not verified" because the owner moved all device verification to one final battery
(W5-R2, 2026-11-25); all code was merged on 2026-12-02 (W11-R7). Three battery attempts (0-2, 2026-12-02/03) found the defects listed below;
attempt 3 is `build/f16-final-a3`. Nothing is pushed; a PR opens only on the owner's request.

Status: [[BATTERY: final verdict]]

Roadmap boxes F16.1-F16.4 are unticked in this draft. They are ticked only where every audit line has device evidence (ticket 46, rule 1);
tick decision per ID: [[BATTERY: tick or leave per F16.1, F16.2, F16.3, F16.4 after the residue audit]].

## Owner decisions

All decisions of 2026-11-19 were answered "Sì, come raccomandato" in four AskUserQuestion blocks (`.scratch/f16/decisions/00-owner-batch.md:150-162`;
summary `docs/plans/F16.md:23-25`). Items and where they are recorded:

- 2026-11-10: after F13/F14 proceed to F15 and F16 (CLAUDE.md owner update); implementation starts at the part-B gate (`docs/plans/F16.md:5`).
- 2026-11-19, A1-A5 (OIT; batch `:11-26`, decision 01/02): multi-layer alpha blending in an explicit imageblock, 4 rows (half4 premultiplied colour
  + transmittance + float depth, 48 B), tile 32x16, beyond 4 fragments the two farthest rows merge (counted, back-to-front by instance);
  weighted-blended OIT is the declared fallback if a blending-array gate cannot be met (never invoked).
- B1-B3 (reconstruction, decision 04): transparents composite before the upscale, reactive mask = min(1 - total transmittance, 0.9); **B3: MetalFX
  temporal denoised is OUT** (the scaler runs only under `--metalfx-native-diagnostic`, `src/platform/metal/metalfx_denoise.cpp:324-334`), so
  **ticket 21 is OUT of F16** and the declared exclusion is implemented by tickets 03 and 20a (launch refusal `src/core/launch_options_f16.cpp:209`).
- C1-C4 (glass, decision 07): `--transmission auto` keeps F15 (RT with `--rt on`, probes otherwise), `raster` is an option, BLEND glass and liquids
  always use the raster transport; **C2 liquids IN**; **C3 dispersion IN, raster transport only**; C4 the F15 carries (rough-glass sub-pixel history,
  virtual-image reprojection) are out.
- D1-D4 (rays, decision 10): blended surfaces cast coverage shadows only and are invisible to reflection, GI, AO and fog rays and the light list;
  particles are outside the TLAS, cast no shadows, are no lights; decals are in every guide and absent at secondary RT hits; raster glass keeps the
  F15 exclusion (a) (opaque to AO, GI, fog, reflection rays).
- E1-E7 (particles, decision 08): pool 65 536 (option to 1 048 576, cost reported not gated), bit-reproducible, depth ordering on, soft particles in,
  isotropic lighting (sun x shadow-ray visibility / 4 pi + mean of six DDGI axis irradiances / pi), shadows on particles in, from particles out;
  **E7: the roadmap's "luce dalla radiance cache" is read as the DDGI irradiance field** (the F12 radiance cache is a surface hash, not a field).
- F1-F4 (decals, decision 09): at most 64; channels base colour, normal, roughness, metallic, occlusion, emission; attachable to instances; secondary
  RT hits out. G1-G4: `--transparency` ON by default (**new baselines for exactly four corpus models**: ClearCoatTest, DiffuseTransmissionTest,
  IridescenceDielectricSpheres, IridescenceMetallicSpheres), `--particles` / `--decals` on, legacy forward path keeps blended materials opaque, no aerial
  perspective and nothing inside or above the cloud layer. H1-H3: Sponza D2 band (5-replica paired rotation, median per-replica GPU p95 delta
  <= 0.10 ms against 06750122, absolute <= 16.67 ms, quiet gate), budgets of decision 13, archive <= +8 % descriptors and last CI slice < 3.8 GB.
  I1: no downloads. **J1: F16.5 stays a candidate (not implemented)**. J2: inherited defects D01, D02, D03, D07 fixed in F16, each with a fixture that
  fails first (tickets 44a, 44b, 44c). J3: Track Studio out.
- K1-K4 (timeboxes): K1 = B3 (21 OUT); K2 decal temporal probe (ticket 42, fallback a per-pixel decal revision): outcome
  [[BATTERY: clip-decal outcome A or B, rows 20 and 42b.b3-b4]]; K3 partial render: a counted cap of 4 M transparent triangles with a fixture at the cap (ticket 12); K4 back-to-front instance
  ordering (ticket 11): written and merged, the slot-order fallback was not taken.
- 2026-11-20: the full step B0 (tools, protections, spikes D1-D3, D5a-D5b, `--debug-shader-log`) is done before wave 1, no reduced version
  (`640951e5`, `docs/plans/F16.md:49`); no Claude Code hooks (b0-spec section 10.1; residues B0-R1).
- 2026-11-23/24: ticket 36 `decalLocal` tolerance `2e-5 * max(1, 0.1 / s_min)`, full domain kept (answer "Tolerance scales with size", W4-R5, `46669f8a`).
- 2026-11-25: verification at the end, as few GPU runs as possible in between (W5-R2: "preferirei le prove alla fine ..."); more than two writers allowed when
  file sets are disjoint (wave 6 header). 2026-11-26: brief 10 R4, per-slot CPU-zeroed overflow counters instead of one persistent buffer (`36cfe36f`).
- 2026-12-02, disk for the battery: delete the F15 writer scratch folders (answer "Scratch agenti F15", W11-R10). 2026-12-03: deletion of the raw images
  (.pfm/.npy/.png/.ply) of the battery outputs approved; manifest `build/f16-final/deleted-raw-images-2026-12-03.txt` (15 067 paths; logs, status, reports,
  results and summaries kept). Same day, answers "Sì, anche F15" and "Sì, entrambi": the raw images of the F15 worktree batteries (127.9 GiB, 34 001 files)
  and of the old agent worktrees' build folders (35.1 GiB, 13 366 files), each with its own `deleted-raw-images-2026-12-03.txt`, and attempt 2's 18 marker
  worktrees (`git worktree remove --force`, binary.sha256 kept). Records: `.scratch/f16/battery/triage-2026-12-03.md` "Space".
- 2026-12-03 10:05, owner: test windows must not take the foreground ("non riesco a lavorare ad altro"). Correctness steps run with SDL3's
  `SDL_MAC_BACKGROUND_APP=1`, `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0`, `SDL_WINDOW_ACTIVATE_WHEN_RAISED=0`; timing steps (6.2, rows 24, 26) run in the
  foreground without them, because the window state changes timing (131.6 vs 270.8 fps measured).
- 2026-12-02, delegation: "prendi le dicisioni migliori al posto mio poi fai tutto il necessario per chiudere F16"
  (`.scratch/f16/decisions/2026-12-02-delegated-owner-decisions.md`, `c2e0e1f9`; residue W11-R8): D1 the plan-mode `f16_check` command the permission
  system denied to the 46a3 writer is never re-run, manifest briefs derive the capture argv instead; D2 `pending:RAS-1:28` retired without a ticket-28 RAS-1
  key (`5f1619d9`); D3 (revised the same day) the metal-tt link-order defect of the constant-28 pipelines is fixed by link order O1 (`4791cad2`), not by
  excluding them from the harvest; D4 the freeze of the four corpus baselines is approved only if 43-RUN is PASS or attributed through declared causes and the four
  c1 images are inspected; D5 four declared limitations (see "Declared limitations"); D6 brief 19c (OVF-1 reruns on the 15b / 16 / 17 rigs) added.
- 2026-12-02: F17 is planning only until the F16 merge (`docs/plans/SEQUENCING.md`, `75e912d0`). F16 and F17 never start without the owner's word; nothing is pushed.
- 2026-12-04, under the same delegation, rig decisions taken on attempt-4 findings (each with a device run on the fix build, recorded in the decisions file):
  D7 OIT-2 is judged outside decision 12's depth-tie band, like OIT-1 (`1aa51bc1`): `oit-planes-4@orders` differed on one tie-band pixel in four of six orders,
  0 ULP outside the band, control `dup` still fails; D8 `ras-volume-toggle@deferral` admits only the named F15 load transients (17 material-union serves and one glass
  temporal-shadow serve in the startup frames, named by `PHOSPHOR_TRACE_FALLBACK_USE`, `a056b19a`); D9 `particles-lit-sun-late` publishes its held-frame count instead of
  requiring at least one (`--pipeline-sync` makes the lit kernels final, `d15ae96e`; coverage gap: no device key exercises the asynchronous lit hold); D10
  `lit-textured-tt` compares both columns on the transformed branch, the twin column with a whole-period offset (`a592353b`: the raster plain branch folds
  `gradient2d(dfdx, dfdy)` into the implicit sample while the transformed branch samples with explicit gradients, up to 0.21 apart at checker edges in a
  fragment probe; device max 0.00098 against 0.002, control 914 px; blind spot: a transformed-branch error that does not depend on the offset cancels);
  D11 `lit-shadow@csm`'s precondition tolerates a deficit of half the p99 gate on the unoccluded pane (`e3eabef3`: the F15 CSM signal reads 1 - 2^-11 on 13 % of it;
  device p99 0.000812, max 0.00333, control 21.2); D12 `blend-ghost@csm` runs its CSM set with F14 off (`b7b6baaf`: with any F14 volume on, the clock sun replaces
  the scene sun and lies behind the ghost room's back wall, so pane and none were both fully shadowed; device 0 ULP, control 47 918 px; coverage gap: the CSM froxel
  source with a ghost pane).
- 2026-12-04, disk for attempt 5 (answer "Sì, anche durante"): attempt 4's raw capture data (.pfm/.npy/.png/.ply/.bin and `primary-surfaces.json`, 90.7 GiB), attempt 2's
  leftovers (6.5 GiB), the partial-attempt zstd archives (57.3 GiB) and 19 battery worktrees deleted, each with a manifest; during attempt 5 the raw data of triaged
  rows may be deleted the same way below 40 GiB free.

## Delivered scope per roadmap ID

Ticket ids are those of `.scratch/f16/issues/00-index.md`; "a / b" are engine side / runner side briefs of one ticket. The merge commit is the commit that
brought the branch into `phase/f16` (subject "<ticket>: merge ..."); merge-review fix rounds are listed with their ticket. Gate ids (OIT-1 ... DEC-9) are the 39 frozen
gates of decision 12 (`tools/f16_thresholds.json`, written once in `333754a6`, never changed). Pre-phase spike figures (F16-S1..S5: 315 imageblock sizes,
exact to 4 fragments, no loss to 40 M triangles, 0.56 ms per unlit full-screen layer) are in the plan and `docs/opt-log.md`, not re-measured here.

### F16.1 — on-tile OIT and the Transparency pass

- Transparency pass (09a `3cbc05bb`; 09b part A `4d2e8f1d` + `be7ae2d0`, part B 09b1 `2f40d229` = the transparent draw and the unstaging, 09b2 `3ea3edd5`
  test pins, 09c `29147b27` keys): standalone raster pass "Transparency" (tile 32x16, `OitBlendingArray` 48 B with eight members each
  `raster_order_group(0)`, RGBA16F accumulation 56 of 64 B per sample, cleared to (0,0,0,1)); the tile kernel clears the rows, the resolve writes
  (sum of premultiplied colour, product of transmittance), a compute composite adds it to the scene. One indirect mesh draw, culling off, object stage
  tests every meshlet, back faces discarded in the fragment. OIT-1, OIT-2.
- Transparent candidate list (08 `1516e3ee` + `d072f5ca`): "Meshlet candidates" writes blended instances' meshlets into ONE transparent list, removes them
  from the opaque list, raises one joint overflow gate. Ordering (11 `7a165041`, 11b `c0fc8c9c`): back-to-front by view depth of the bounding-sphere centre,
  ties by slot, checked bit for bit against a CPU reference in `--debug-meshlets`; OIT-5.
- Blending-array overflow (10 `77b6eb99`, 10b `290abf33`): sticky overflow mark (sign bit of the last row depth), per-slot CPU-zeroed counters (owner R4),
  `transparency.covered_pixels_last / overflow_pixels_last / overflow_pixels_max`, `--oit-debug overflow`; OIT-3, OIT-4. Partial render (12 `0f90b095`, 12b
  `2d0e648d`): counted cap `TRANSPARENT_TRIANGLE_CAP` = 4 194 304 - 2 x particle capacity, excess skipped and reported (`capped_triangles`), burst
  pipeline, fixture at the cap; PR-1.
- Indexed overflow fallback (13a `a2cc7557` + `6d6a38c5`, 13b `599bcffd`, 13b1 `266cf44d`, clip-position fix `e758523d`): in overflow frames the three
  opaque overflow passes skip transparent instances (13a) and the Transparency pass draws them through the F5 ICB with `transparency_vs` (13b); OVF-1.
- Lit blended surfaces (14a `ed39ccf9` + 14a1 `34ef7844`; 14b `daa5d68c` + 14b1 `072b2155`): `transparency_lit_fs` runs `shadeSurface` with every
  directional light, at most 8 unshadowed local lights, the resolve-owned ambient terms and emission, inserts the row (a*C, 1-a); texture-transform and
  COLOR_0 variants (`_vc` twins); LIT-1. Battery fix F3 `ed4654e8` (texture handle table, see defects).
- Sun visibility, GI and fog on transparent fragments: RT (15a `ffbe66ec`, 15a1 `b539ce2b`, 15a2 `32dd45cf`: one lite any-hit shadow ray in the fragment);
  CSM (15b `3a0865e3`, 15b1 `f2b5c5af`: hard cascade comparison without RT); DDGI (16 `edb2499a`, 16b `f67999ef`: `giIrradiance` at the geometric normal);
  fog (17 `c5a5b6f1`, 17b `e7c84dcd`: each fragment carries the fog of its own distance, row (a*(C*T+I), 1-a), nothing fogged twice). LIT-2, LIT-3, FOG-1, FOG-2.
- Rays, light list and CSM casters (18a `9795c32f` + 18a1 `84e3c066`; 18b `d0759b2a` + 18b1 `3bd9ac7f`): transmitted shadow rays attenuate by coverage
  ln(1-alpha) and continue, every other ray rejects blended hits, a blended emissive mesh is no light; blended casters stay out of the CSM depth maps and
  attenuate the transmittance map by coverage. SHD-1, SHD-2, SHD-3.
- Cull classes (19 `a64bc9b9`, 19b `74282748`, 19c `2f403c23`): one stream with culling off, mirrored and double-sided instances, the OVF-1 reruns on the
  14a-17 rigs (retires `pending:OVF-1:19c`).
- Reactive mask and temporal clips (20a `50094844` + 20a1 `beed3313`; 20b `493a2c4e` + 20b1 `dbd734b0`, blend-fog activation `92fe164f`): the composite writes
  nothing for reconstruction except the reactive mask (MetalFX temporal, unlit path); clips `clip-blend-orbit`, `clip-blend-fog` against the converged control,
  F8.7 pane entry (`b86ab0bc`).
- Activation and absence: ticket 22 (see the cross-cutting table). Ticket 21 is OUT.
- Device evidence: [[BATTERY: row 18 OIT-1..5, PR-1, OVF-1, LIT-1..3, SHD-1..3, FOG-1..2 verdicts with controls; rows 4, 7, 16, 19, 20 (blend, blend-fog), 21, 22, 23]].

### F16.2 — glass and liquids

- Raster transport (decision 07; the F15 RT / probe transport of ADR-0004 stays for `--transmission auto`): one refraction at entry, exit from thickness hint x instance
  scale, LOD from roughness and ior, `c^(x/d)` absorption, foreground test, off-screen fallback to the declared environment.
- Routing (24 `1865e01c` + 24b1 `af234bb5`): `--transmission rt|probes|raster|auto` per material; routed instances leave the visibility buffer and are drawn by
  the Transparency pass; support-table transport attached at report time. Reference and rigs (25 `d3a1daba` + 25c `768c9605`, 25b `ab23615a`): independent
  Python model `tools/f16_raster_reference.py`, rigs `ras-thin-smooth`, `ras-thin-rough`, `ras-blended-pane`, `ras-budget-pane`. RAS-1, RAS-2.
- Thin-walled and BLEND glass (26 `53531b4d`, 26a1 `877bc580`, fix 26c `3373bc19`, clip and fog report 26b `38b87319` + fog-key activation `89eb99e5`): reflection
  + T * one pyramid sample at the pixel's own position with the roughness LOD; BLEND alpha is coverage; routed MASK/OPAQUE glass keeps its cut-out (26c).
  Clip `clip-glass-orbit`. Volume (27 `b88b0525` + 27a1 `f757cd4a`): sample at the projection of the exit point, absorption over the thickness hint (RAS-3).
- Foreground and off-screen (27b `8c218ba2`, 27b1 `686e5d27`, 27c `9d3ca522`): unrefracted sample when the refracted texel is an opaque surface in front
  (relative margin 1e-3), declared environment with a 0.05 edge fade when the exit leaves the screen; RAS-5; 27b1's `ras-foreground@emitter` checks the
  argument-table capture assumption. Liquids (28 `6e4fc56a` + 28a1 `858dbfa2`): path length from one opaque-depth read at the fragment's own pixel; RAS-4.
  Dispersion (29 `aa9b4f76`, 29a1 `00a25207`, 29b `60a88330`): three pyramid taps with per-channel ior, ignored on RT and probes; RAS-6.
- Opaque colour pyramid (23) and opaque depth copy (23b): see the cross-cutting table.
- Device evidence: [[BATTERY: row 18 PYR-1, RAS-1..6 verdicts with controls; row 20 clip-glass-orbit; row 17 transport matrix and C0..C3 columns; row 19; row 24 rows 5-6]].

### F16.3 — particles

- Emitters and CPU re-simulator (30 `449e783a` + `bc89cf3d`, 30b `2970706a` = PAR-2 ctest key): ECS emitter component, per-step emitter table, portable CPU pool
  re-simulator (counter hash, restricted arithmetic shared with MSL). Pool kernels (31a `6fb47b0a`): update, stable compaction, spawn with counted drops.
- Readback check (31b `096130be` + `b9f4c4c8`, 31c `c721f9fb`): `--debug-particles N` compares the read-back pool with the CPU re-simulation bit for bit; corruption
  switches `order`, `seed`, `drop` must fail; PAR-1. Depth ordering (32 `6df0bdd7`, 32b `ba632356` + `7abc8b2e`): stable counting sort by view-depth slice, pool order inside a slice.
- Image reference (33a `eefd113d`, 33a1 `779ae062`): independent `tools/f16_particles_reference.py`, appearance contract. Raster (33b `9f5ba83d`, 33b1 `6b925c78`):
  one indirect mesh draw (2D grid, no object stage) into the Transparency pass, alpha-blended or additive rows; PAR-4, PAR-4b.
- Collision (34 `4967c6cf`, 34b `ac7c9813`): bounce on the opaque depth copy, resting contact held on the surface; PAR-3. Lighting (35a `d2832b13`, 35a1 `74e51cf9`):
  sun (one lite shadow ray with RT, 1 without) plus the DDGI field or declared environment, once per particle in compute; PAR-5. Fog and soft fade (35b `fefca4f9`,
  35b1 `e9b241ef`): fog of the particle's own distance, fade against the opaque depth copy, reseed control; PAR-6, PAR-7, clip `clip-particles-light`.
- Device evidence: [[BATTERY: row 18 PAR-1..7 incl. PAR-4b with controls; row 20 particles; row 21 --debug-particles 8 and the three corruptions; row 19; row 6 emitter activation 6.7]].

### F16.4 — decals

- Component, table, tile mask (36 `43a2b038` + `8f24d758`; 37 `7cea38dd` + `5f6f918f`, 37b `4147440c`): `DecalComponent` to a per-frame table of at most 64 `GPUDecal` rows sorted
  by (sort order, entity id), excess counted; compute pass "Decal tile mask" (64-bit mask per 16x16 tile). Guide capture (38a `4037c3d5`): `--capture-linear-signal
  guide-albedo | guide-normal | guide-material | guide-emission | resolve-normal`.
- Application (38b1 `86d7abce`, runner 38b3 `d42474c8` + `88e34cd8`): `applyDecals` inside `shadeSurface` in the base-module resolve kernels and the guides kernel
  (module `shaders/material_passes_decals.metal`, constant 29, existing modules' AIR byte-identical); DEC-1, DEC-2, DEC-3. Exact module and binning classes (38b2 `a76e21de`,
  runner 38b4 `8d78fdfb`): fourth module `material_passes_exact_decals.metal`. Indexed overflow and DI receivers (38c `f34bd0c9`, 38c1 `9290a7be`): DEC-6.
- Textured decals with analytic gradients (39 `f346984b`, 39b `9be56d64`): DEC-5. Normals by surface gradient and emission (40 `7b86268e`, 40b `ff8e5c24`): DEC-4, DEC-7.
  Attached decals and overlap order (41 `98bbf809`, 41b `eb65c26e`): "Decal rows" pass, DEC-8, DEC-9. Temporal probe (42 `ab13d6bf`, 42b `eeb64ee4`): clip `clip-decal`, outcome A or B.
- Device evidence: [[BATTERY: row 18 DEC-1..9 with controls; row 16 DEC-6 keys; row 20 decal clip and K2 outcome; row 21 --debug-decals 1 and corruption mask; row 19]].

### F16.5 — not implemented

F16.5 (simulated volumetric smoke and fire) is `[CANDIDATO]` / `[EDGE]` (`docs/ROADMAP.md:722`), kept a candidate by owner J1 (`.scratch/f16/spec.md:557`,
`docs/plans/F16.md`). No ticket exists; the box stays unticked.

### Cross-cutting tickets

| ticket | merge | what | device evidence |
|---|---|---|---|
| 01a | `c89aad69` | `tools/f16_band.py` (D2 band, 5 replicas), quiet gate, GPU and heavy locks, archive metrics, versioned F15 helpers; status partial (timing gates need a valid quiet window, W1-R2) | [[BATTERY: row 24 01a-QUIET, A/A, known cost, absolute]] |
| 01b | `de862d97` (steps `3df4d0b4`) | frozen native and forced-Apple9 identity baselines of 06750122 (`build/f16-base`, `build/f16-baseline/`, MANIFEST 37 709 / 37 709 OK); done 2026-11-23, reproduces the F15 record | [[BATTERY: rows 4, 7, 8, 9, 11, 17 against the 01b baselines]] |
| 02 | `4688a2ae` | frozen GPU layouts, flags, argument tables, 12-constant budget (13th is a hard error); status partial (D2 band pending, W3-R10) | [[BATTERY: row 24 D2 band with 44c; rows 4, 6, 7]] |
| 03 | `17c1d326` + `ae785d5d` | options, report schema 13 (`transparency`, `particles`, `decals`, `memory`), support table (79 ids), capture-signal ids 13-20 | [[BATTERY: rows 4, 18 report checks]] |
| 04 | `83ac299a` + `117f23fb` | ten OIT rigs, `tools/f16_check.py` (all 39 gates, controls), `f16_clip_check.py`, `f16_activation_check.sh` | [[BATTERY: rows 18-20 runner verdicts, red-mode runs]] |
| 05 | `9d302494` | independent blending-array reference `tools/f16_reference.py` (exact sorted composite in double, tie masks, controls) | [[BATTERY: row 18 oit-blend / oit-count kinds on real captures]] |
| 06 | `97b7c473` | blend mode end to end (description, glTF, GPU flag, referenced-instance count, SceneStore BLEND gate, rigs) | [[BATTERY: rows 4, 17, 18 presence counts]] |
| 07 | `af1a1f51` + `c548b794` | explicit imageblocks in graph, executor, pipeline cache; `imageblockFits`; probe N = 48 / 52 / 60 | [[BATTERY: 07.a1-a3 probe lines, 09b.a1 sample length 56]] |
| 22 | `1e03a4e1`, 22b `fbc71606`, 22c `a8ed1fd7` | runtime activation and absence: no pass, pipeline or allocation without the feature, BLEND edits held until pipelines are final; 22c fixed three defects; manual 6.22c.c3 and 6.22c.d3 were MET in attempt 2 | [[BATTERY: row 6 activation / absence / hitch, 6.22c.c1 d1 d2 on the final binary]] |
| 23, 23b | `67684d27` + `706483c5` (25c `768c9605`); `06f64989` + `84ff13fb` | "Opaque colour pyramid" (RGBA16F, {1,3,3,1}/8 filter; PYR-1) and "Opaque depth copy" (R32Float, bit-identical readback), each in the graph only while requested and final | [[BATTERY: row 18 PYR-1 keys with box control; --debug-opaque-depth self-check row 21]] |
| 43 | `3dc60941` | `tools/f16_corpus.py`: 24 Khronos models, C0 identity with `--transparency off`, the four owner baselines, C3 against base and 44a, A9 | [[BATTERY: row 17 43-RUN, 43-APPLE9, 43-VALIDATE; G1 freeze]] |
| 44a, 44b, 44c | `2ad8f60a`, `ce18558e`, `f7763ebb` | D01 CSM shadow of transmissive AND alpha-masked casters (red `ac62149b`, `5af55eca`, fix `7cedd895`); D02 stale support declaration and D03 "124-byte" comments (red `ba952910`, fix `88996f82`); D07 overflow fragments got a black environment and zero sun radius (red `ecc7cbbb`, fix `9c17850b`) | [[BATTERY: 44A-FIXTURE row 21 before/after; 44c overflow procedure row 16]] |
| 45 | `e8c67e32` | cost rigs and `tools/f16_costs.py`: decision-13 table (11 rows), D2 band, archive, memory | [[BATTERY: row 24 cost table and quiet-window state]] |
| 46 | `84773747` (46a), `38f5dcb2`, `67079886`, `1f3b02ba`, `330d8efa`, `5076ff2e` | final battery driver `tools/f16_battery.sh` (743 planned steps in rows 0-23 and 25-26, row 24 its own invocation, 38 manual steps, 0 owner-open), manifest of 111 briefs; 46b = this document | see "Closure verification" |

B0 tooling (not a ticket): trap linter and tidy driver `26842f1f`, run records and triage `34f77f9c`, heavy lock, build wrapper, GPU-process watch, writer audit `c85f45b4`,
spikes D1-D3 `c1af35c7` and D5a-D5b `841e156f`, `--debug-shader-log` `48699f1d`. Inherited defect found by the B0 sanitizer probe: use-after-free in
`tests/test_terrain_fixture.cpp` (D08, `4b69352b`).

## Defects found during the final battery and fixed

Attempt 0 (2dcbca8f) and 1 (35ea705f, 2026-12-02), attempt 2 (d37ecc90, launched 14:36, stopped 03:20 by the disk rule). Records: `triage-2026-12-02.md`, residues W11-R11.

- 0.7 preflight: the step ran with cwd `{ROOT}` before the root existed. Fix `35ea705f` (test PreflightCwd, control bites).
- 6.7 particle emitter activation rig, `SWITCH n=0`: late emitters appear at frame 60 but the script warmed up 120 frames and the switch is recorded only while
  measuring. Fix `d0cb93df` (`--warmup 30`; device: SWITCH n=1, hitches 0).
- **F3 (engine)** 6.15a2.d1, 6.22c.c1, 6.22c.d1 / d2, 8.1 `coverage-shadow-panes-sun@rt`: "Fragment shader cannot be used with indirect command buffers". A device probe
  (`.scratch/f16/battery/icb-texture-probe.swift`) showed Metal refuses an ICB-capable render pipeline whose fragment reads an argument-table texture, and accepts
  textures read through a handle in a buffer, ray tracing, queries and linked intersection functions; the 7 archived ICB lit pipelines had every texture read dead.
  Fix `ed4654e8`: the lit fragments read their textures through a `TF_TEXTURES` handle table (11 source pins updated, new test with six canaries). Device after the
  fix: 6.22c.d1 deferred_draws 0, 6.22c.c1 held-frames 10 and applies 1, both lit RT pipelines compile, `f15_check` coverage@rt / @csm green with the control failing.
- 6.14a.e9 `hot_reload_check` (Debug), twice: (1) the tool copied only `shaders/*.metal|*.h`, but `material_shading.h` includes `materials/exact_pragma_on.h` since F15.2
  (pre-F16 tool bug), fix `898a2c2a`; (2) the reloader compiled `denoise_lobe.metal` alone, its exclusion list missing material modules bundled by App.cmake since
  F15.1 (pre-F16 engine bug), fix `f88009b9` (all seven bundled sources excluded, doctest pins the list against App.cmake).
- 6.35b.g particles-lit-sun with `--debug-hot-reload`: capture signal `specular` refused without `--reflections` (manifest typo), fix `b1966550` (`resolve-normal`);
  then `HOT-RELOAD FAIL: needs --capture` (the flag always ends with a probe verdict), fix `e5995cf6` (capture, expect exit 1 and the verdict lines).
- 8.2 f15 states vs 01b: `coverage-shadow-panes-sun@rt / @csm` exist only in the candidate. Fix `8669986d` (`F16_ADDED_F15_KEYS`, accepted only green and discriminating).
- 8.24.d4, 8.26b.f, 17.1 c3 / c4, 18.26b.c1: archive misses of constants 28 / 22 / 26 specialisations fail `run_checked`'s log rule. **Archive harvest `6f628209`**: targeted
  specialisations that attempt 2's captures missed (`transparency_lit_fs` / `_csm_fs`, `forward_fs` in the glass-fog clip, `phx_exact::visibility_resolve` 22=1,
  `reflection_probe_only_lobe` and `light_cluster_shade_lobe` 22=106, `visibility_tile` 25=1 26=1), script +12 compute, +8 mesh, +21 render, +1 tile, no
  descriptor lost; verified by rerunning all 32 capture commands against the rebuilt archive: 0 archive misses, exit 0, ctest pipeline tests pass.
- 9.22b.c3 / c4: `python3 -I` dropped the script directory (import of `run_checked`). Fix `a1c4dc8a`.
- 10.10 `f6_check --quick`: references in the main checkout date from 2026-10-04 (F6). Fix `509664b2` (references from the same Debug build via `visual_check --update`,
  every line judged). 12.7 / 12.8 / 12.9 / 12.11: `No module named PIL`. Fix `3eb3224d` (uv environments carry pillow).
- 13.2 chess king / queen bound: exit 124 after 7200 s inside the Mitsuba reference (F15 used 6 classes / 512 spp, the tool default was 8 / 2048). Fixes `759e95ed`
  (persistent reference cache, 6 h timeout) and `f1b795ce` (F15's defaults, `--reference-from` with digest / script / settings checks; F15's battery-r5 reference
  reused, RED in 6 s with F15's numbers). 15.1 permutation equivalence: `KHRONOS_CORPUS_DIR` unset. Fix `3bc13cce`.
- 18.16.b3 OVF-1 indexed vs meshlet, `gi-room-alpha1@gi`: 21 px differ by one half-float step because the indexed twins computed the clip position as `VP * world` while the
  meshlet twins use `(VP * model) * v`, the product the visibility pass writes depth with. Fix `e758523d` (`transparency_vs` / `_vc` take the meshlet product; doctest pins it).
- 18.42b.b2 decal clip seed 1: disk (33.3 GiB free, 46.8 GiB needed; attempt 2's OUT held 154 GiB). The battery stopped at 03:20. Owner-approved deletion of the raw
  images (manifest `build/f16-final/deleted-raw-images-2026-12-03.txt`), rows 18 (from 42b.b2) to 23 move to a new OUT because the code paths changed.
- Battery driver and tooling fixes: `ce81db66` (`--step ID` targeted reruns with rows 0-1 and the row pauses), `c0d2621c` (`--step` keeps rows named by `--row` / `--from`
  whole); manual verdicts of attempt 2: 6.22c.c3 and 6.22c.d3 MET, 17.26c.c4 not judgeable as written (see "Open and partial").
- Found by the 46b audit: pending items P2 (blend-fog clip) and P3 (cost row 6) never fired although their conditions held; fixed `92fe164f`, `66208649`. The required grazing-angle
  glass rig (old plan, finding F-m18..21) did not exist; added `4628b342` (`/grazing=1`, panes at 79.96 degrees) + `2a9655fa` (report-only key `ras-thin-smooth/grazing=1@report`).
- Inherited defects fixed on purpose (owner J2): D01, D02, D03, D07 (table above), plus harness defects found on the way: `.inc` shader files were not metallib dependencies
  (`5bbae129`, defect of main), `run_checked` crashed on long arguments (`ead2bac8`), the GPU-process watch race (`3bc2b79f`, `f516a0d9`).

Attempt 3 (`build/f16-final-a3`, head 75e912d0, launched 2026-12-03 09:09, resumed 10:14 (local time) with the focus hints; records `triage-2026-12-03.md`):
- 6.14a.e9 `hot_reload_check`: the watcher ran 1500 frames (12.5 s) but the reloader rebuilds every App.cmake source, one `metal` process each (70 sources,
  17.6 s on M5 Max), so the run ended before the swap. Fix `904f6aaa` (4800 frames). Observation, not a gate: Debug hot reload latency 17.6 s (serial compile).
- 6.35b.g particles-lit-sun + `--debug-hot-reload`: `HOT-RELOAD reloads 0` because the step passed `--pipeline-sync`, under which `PipelineCache::reload`
  returns false. Fix `904f6aaa` (flag removed, expects `HOT-RELOAD reloads 1`).
- 9.22b.c3 / c4: the F13/F14 subset runs without `--references` (22b.md:613), so probe-box-t0 stays `independent_reference_pending` and the checker exits 1
  with every gate met (control 1/1, numerical 3/3); its independent-clip verdict is the full corpus's (row 9.1, attempt 2: 12/12). The absence comparison
  on that run: `gate met`. Fix `319047b8` (expects exit 1 and the exact summary lines).
- 10.10 `f6_check --quick`: the reference command of `509664b2` ran the bash script `visual_check.sh` with zsh, where `status` is read-only
  (`visual_check.sh:42`). Fix `874ab439` (bash).
- Archive `6f628209` confirmed on the device: 8.24.d4, 8.26b.f PASS and 17.1 PATH-CHECKS PASS for 24 models (attempt 2: lobe / Transparency misses).
- 18.2 (and every `--debug-oit-burst` capture of ticket 12): the device refused the burst pipeline ("Total mesh size (36864) exceeds the maximum mesh size
  allowed (32768)": 128 x 276 B vertices + 128 x 12 B indices). Fix `4e0b570d`, brief 12's pre-fixed timebox D2: the output is declared 64 / 124 (the default cook's
  `MESHLET_MAX_VERTICES` / `MESHLET_MAX_TRIANGLES`, 19 152 B), pinned by `tests/test_partial_render.cpp`. The never-archived burst pipeline's own archive-miss INFO line
  then quoted Metal's "Failed with error:" and tripped `run_checked`'s error rule: `b65cf5ce` lets `f16_check` allow exactly that line, only in burst captures
  (test with three controls). On the device at the tip every ticket-12 key is green (PR-1, `@n0`, `/over=1@capped`, `@counts-apple9`, `/over=1@meshlets`, and the
  `@ovf` pair in a `--variant overflow` run); the pipeline reports imageblock sample length 56 = 56, deferred draws 0.
- Row 18 manifests (`3034a68e`): 45 f16-run steps named OIT-1/4/5 keys without the background key the evaluator needs in the same run (`tools/f16_keys/05.py:9-11`:
  `oit-occluded/bg=1` for oit-occluded, `oit-backdrop` otherwise), so each invocation aborted at its first such key (exit 6); 05.b was a red run of keys that are
  active since 09b (now a command step expecting `UNEXPECTED_RESULT (exit 1)`); the twelve marker steps on pre-archive trees missed their own archive and pass
  `--no-pipeline-archive`.
- MetalFX 41.1 (macOS 27.3 26C5047e, installed 2026-11-27): the first `--upscaler temporal` capture (`decal-clip` unlit temporal) failed `METALFX-LIFETIME ...
  retained 1 unknown 1 ... release off`, the F8.4 rule on an unverified framework version. The F8.4 procedure for a new version, rerun on the device: plain
  reduction 1 live scaler (control fails); matrix temporal4 plain 8/8 live, 167 133 184 B, leaks 3476; `--release-cycle` with 41.1 listed 0/8 live, cycle_released 8;
  `leaks --atExit` temporal3 / temporal4 0; `tools/metalfx_lifetime_check.py` adopted 16, cycle-released 16, retained 0, PASS; the failing capture PASS, and with
  `PHOSPHOR_METALFX_UNVERIFIED=1` still FAIL. Fix `ee95ed08` (41.1 in `VerifiedFrameworkVersions`; research note updated). Same class and leak size as 40.9.
- Attempt 3 was stopped at 21:14 (step 19.pause interrupted) by the orchestrator: rows 18+ had hit the burst and MetalFX blockers (every f16_check invocation aborts at
  its first invalid key, losing the rest), the disk was falling ~5 GiB / 15 min, and a new folder at the fixed tip reruns rows 18-26 anyway. Rows 0-17 of attempt 3 are
  kept as evidence; its raw images were deleted with the owner's approval (manifest `build/f16-final-a3/deleted-raw-images-2026-12-03.txt`).

Attempt 4 (`build/f16-final-a4`, head b65cf5ce, launched 2026-12-03 21:32 local with the focus hints): rows 1, 18-23 and 25 plus 6.14a.e9, 6.35b.g, 9.22b.c3 / c4,
10.10. Rows 0-1, 6.14a.e9, 6.35b.g (`904f6aaa` verified on the device), 9.22b.c3 / c4 and 10.10 PASS. 18.14a.c3 (R18) repeats max 3.949 % for the third time.
Rows 18-23 and 25 ran through five row-18 attempts in one OUT (records `triage-2026-12-03.md` from "18.1 rest invocation (a1)"); every fix went to branch
`fix/f16-a4-probe`, was verified key by key on its own build and merged as `475d7393`:
- Archive coverage: rows 18-25 had never completed, so the specialisations they request were never harvested and every `Pipeline archive miss ... Failed with error`
  tripped `run_checked`. Archive and run-time compiles were measured byte-identical (72 + 63 pipelines, PFMs), so rows 18-25 run `--no-pipeline-archive` (`690a071c`) and
  the archive is reported apart; harvest `ef9d7a6f` (+8 compute, +4 render; misses 0 on the commands that missed).
- **Engine**: a flat scene with `--lighting-denoise` aborted on `invalid probe capture` (zero-extent probe box; ticket 23's `pyr-checker`): `efb86ce8` widens only flat axes
  (valid boxes bit for bit); every CSM caster pass skips unchanged pipeline states (1024 redundant-call validation errors in 128 frames under `lit-shadow-alpha1@csm --validate`,
  `7574c35a`); the RT consumer keeps one alpha IFT per pipeline and slot and capture outputs reserve their buffers before the capture frame (`20a95d3a`, `342a6889`: the 1-3
  measured allocations of 41 warmed-up scenes, named by `PHOSPHOR_TRACE_GPU_ALLOCATIONS`, `c2a7b362`); fallback uses are named and held-only blend casters no longer count as
  an RT-sun fallback (`4c50bdfa`).
- Rigs and tools: the pyramid twin's level 0 truncates like the GPU texture write (`9c53f426`); the ras-foreground slab widens to 2.0 for the RAS-1 precondition (`69d23b36`);
  `f16_check` judges a capture's fallback draws in its measured window (`e4633899`), fails a refused CPU reference as its key instead of the run (`a7ff26d0`) and names suffix
  collisions (`f79f3419`); the shared Metal log allowlist gains the F16 self-check PASS lines, the lobe-guide PASS line and the flexible-pipeline blending notice (`e1ae1cfa`,
  `e6fa5cf8`); decisions D7-D12 above.
- Manifest and driver: row 20 runs the F15 clip groups in F15's order (`3c5f288c`), row 23 runs the warmed-up O7 re-runs before the allocation table (`14ebb875`), the
  battery root builds the shader-log metallib (`27a0fc51`) and links `assets/sponza` (`4af154a5`, `435c1dc2`), 38c.e2 / 10.e2 expect their designed failures (`60f48d4e`,
  `a8c48bcf`), and the marker, 09a, 25B-RED and row-19 manifest fixes (`9256e12e`, `a0cff4d2`, `e0c1b888`, `285dc753`, `839a8e92`).
- Not fixed, declared or owner items: `oit-quads` OIT-5 on the overflow path is unsorted by declaration (ticket 11); PAR-5 (b) void ROI of `particles-lit-sun` / `-gi`
  (calibration); `reactive-pane-denoised` is void with the denoised factory off (gate 20A1-DENOISED records it).
Row 19 of attempt 4 was not rerun: attempt 5 on the merged head supersedes it.

Attempt 5 (`build/f16-final-a5`, head `475d7393`, launched 2026-12-04 08:45 with the focus hints): rows 0-23 and 25 without 6.2 (723 steps); 6.2 and rows 24, 26 in the
quiet window on the same OUT. [[BATTERY: attempt 5 verdicts per row]]

## Declared limitations

Four declared exclusions (audit items 1-2):
- Capsule collision for particles (`.scratch/f16/spec.md:560`, ticket 34): only the camera-visible depth is collided.
- Thick curved glass against ground truth: measured and published, not gated (decision 12); the difference is the declared raster-transport approximation.
- Particles outside the TLAS, shadows and light list (E6, D2; support ids `not_in_tlas_reflections_or_gi`, `no_shadows_cast`, `not_light_sources`; structural, no gate asserts it).
- MetalFX temporal denoised with transparents (owner B3): composited with reactive 1, raster transport refused (`tests/test_f16_options.cpp:88,556`).

Declared by the 2026-12-02 delegation (D5): (1) ticket 28 R14: a liquid with thickness hint 0 is still thin-walled for analytic lights inside `shadeSurface`;
(2) ticket 28 R12: with `levels == 0` (reachable only if ticket 26's indexed fallback F4 (ii) is enabled; it is not) a liquid loses its absorption; (3) ticket 19: on
the default meshlet path the cone test culls Q4, so "Q4 appears under cull-mirrored" holds on the indexed path only; (4) the MTL4 argument-table capture assumption
behind slots 6-10 (shared by particle and surface draws since 33b) is checked by 27b1 `ras-foreground@emitter`: [[BATTERY: 27b1 verdict; a failure is a defect, not an approximation]].

The spec's eleven approximations (`.scratch/f16/spec.md:532-553`; support table `src/renderer/material_support.cpp:167-257`, 79 ids: alphaBlend 28, rasterTransport 17,
dispersion 3, particles 15, decals 16; doctest `tests/test_f16_support_table.cpp:197-261` maps each approximation to its ids):
1. blending array exact to 4 fragments per pixel, beyond that a weakly order-dependent merge, counted (`:534-535`); 2. reduced light set, one unfiltered shadow ray, lite rays
see glass as opaque (`:536-537`); 3. no aerial perspective, nothing inside or above the cloud layer, MetalFX temporal denoised composited with reactive 1 (`:538-540`);
4. raster-transport model: one refraction, thickness hint, no transparents in the refraction, scalar transmittance behind (`:541-543`); 5. liquids by one scene-depth
lookup, exact for a plane-parallel layer (`:544`); 6. particle collision against the visible depth only, no shadows, not in reflections or GI (`:545-546`); 7. decals on
opaque receivers only, absent at secondary hits (`:547`); 8. blended surfaces invisible to reflection, GI, AO and fog rays, coverage shadows only (`:548-549`);
9. legacy forward path: blended opaque, no decals, no particles (`:550`); 10. partial render with an imageblock: no loss observed, flush not reproducible, cap 4 M
triangles per pass (`:551-552`); 11. particle lighting isotropic, decal normals do not bend DDGI (`:553`). Ticket 03 names 79 ids against its stated 77 (W4-R1, declared).
Fallback-only ids absent by rule: `transparent_draws_indexed_every_frame`; `attached_decal_local_transform_change_not_a_history_revision` joins only if the decal clip lands on outcome B.

Other declared deviations recorded as owner-report items (residues): 18a R18 shadows at reflection hits ignore blended casters in featureless blended scenes (W10-R6);
SHD-1 ROI keeps a 0.03 m ring on the checker pane (18a1 R16); 15b R2 separate CSM pipeline pair; 33b R2 particles vanish during a mid-run pipeline hold; 35a R8 lit records
allocated at the first lit emitter; 19b edge band in 05's reference; 16 R13 and 17 R13 runtime GI / fog branches kept (identity is a device acceptance); 26a1 R20 mirrored
panes judged 0 ULP with a declared fallback (the ticket says 0 px 8-bit); 38c: with `--debug-pipeline-fallback` a decal scene is never decorated; 42b: `gpu_allocations`
of the clips is not 0 under the frozen `--warmup 0` (open declared deviation, O7); under forced Apple9 the decal clip is N/A; 22c: the one-frame hold remains under
`--debug-oit-burst` (debug fixture); 41 observations (a) GPU-rejected attached rows and (b) `--graph-scenario` with an attached decal are unreachable paths.

Checks that are structural only (audit item 2, B16 and B34): glass "no illegal feedback" (pyramid and depth copy are separate transients read at the Fragment stage,
`tests/test_raster_transport.cpp` G1, validation row 22) and decals "no target sampling while written" (decal textures are bindless, no render target is sampled) have
no gate and no negative control; Metal 4 has no hazard tracking, so the validation layer cannot prove either. Also: no `f16_check` key asserts the F16 support ids in a real
run's report except `route-support` (prefix only); the per-id evidence is the builder-level doctests (audit X1).

## Open and partial

Every roadmap box stays unticked until the audit lines below close. 20 of 425 ticket gate boxes were ticked at the audit; boxes are reconciled from the battery record.

**Not depending on the battery**
- Ticket status lines are stale for 35 merged tickets ("ready ... nothing written": 10, 11, 12, 13b, 14a, 14b, 15a, 15b, 16, 17, 18a, 18b, 19, 20a, 20b, 22, 24, 25b, 26, 26b, 27, 27b, 28,
  29, 33b, 35a, 35b, 38c, 39, 40, 41, 43, 44a, 44b, 45; shas in `.scratch/f16/battery/46b/merge-shas.txt`); 01a, 02, 44c say "gate boxes not yet reconciled". [[CHECK: status lines rewritten in 46b before the handoff is final]]
- Document edits named by ticket 46: `docs/ROADMAP.md:458` (F8.7 suite extended with transparencies, audit R05) and the F16 boxes and status lines at `:716-722`, `docs/RENDERER.md` pass
  table, `docs/plans/HARDWARE_VALIDATION.md` F16 row, `CLAUDE.md` F16 lines, `GLOSSARY.md`, perf-log and opt-log entries, `docs/RENDERING_F7_F8.md:52`. D05 is done (`75e912d0`).
  [[CHECK: which of these are committed at handoff time]]
- Identity per ticket (audit R30, partial): the resolve module is stated per ticket only where the template field says so; a crude scan did not find it in tickets 10, 11, 12, 13a, 13b, 25b, 26b,
  32, 33a. Weak or superseded gate carriers: 04 G13, red-mode runs of 05, 10, 33a G5 (superseded by row 18), 25b G5/G6 (indirect through RAS-2 keys), 01a G1 (no base-vs-base A/A step), 44c G2/G3
  (no reading step), 44a G2/G4 (inside 44A-FIXTURE), 43 G8 (manual); shader validation is API-layer only on the RT rigs of 34b, 35a, 37, 38b1, 38b2, 38c, 39, 40, 41, 42b (F15 rule).
  Manual local-patch controls (not automated steps): 09b1.d3, 09b1.e2, 12.c2, the `pause-kills` control of 31b, and the controls of tickets 09a, 10, 12b, 13b, 26, 27, 27a1, 27b, 28, 29, 31c, 32, 33b, 34, 39, 40, 42, 43, 44a.
- Registry (at `92fe164f`; the grazing keys added later): 418 active keys, 153 support, 40 retired, 3 pending (`lit-grid-half/bg=1`, `vc-unlit-blend/bg=1`, `fog-pane@csm`: ungated placeholders whose owners registered the evaluated keys
  under other names; no gate reads them). Battery pending items P4a / P4b (ICB fallback, scalar OVERFLOW_MODEL) never fired: nothing to run.
- Proposed additions still owner-unconfirmed (implemented as written, reported open): tickets 04, 05 (moot), 24 (two), 30, 33b, 34, 38b1, 38c, 40, 41, 42 (two), 43 (two), 44a, 45 (four: per-pane
  subtraction rule, Decal rows reported not gated, noise rule, cost-rig room from the corpus rig), 46 (two); ticket 21's are moot.
- Coverage gaps from the attempt-4 decisions: no device key exercises the asynchronous lit hold of late particles (D9); `lit-textured-tt` cannot see a transformed-branch
  error that does not depend on the offset (D10); the CSM froxel source with a ghost pane is not exercised (D12: inside the ghost room the F14 clock sun never reaches the
  froxels the pane could shadow; RT mode A keeps atmosphere and fog on). Observed, not fixed: horizontal CSM acne bands on the ghost room floor with F14 off, and the F15 CSM
  signal of a fully lit receiver at 1 - 2^-11 (D11), both F15 CSM paths. `ras-dispersion` under forced Apple9 is judged only as the registered RAS-6 key (the
  @mirrored / @async / @transients variants collide with its folder, `839a8e92`).
- Coverage gaps named by manifests: ticket 28.j3 / R11 legacy forward-path half has no key (only `--transparency off` is checked); 27c case (iv) uncovered (46a6 R16); 28.k2 and 29.h2 cost A/Bs are
  manual (no typed argv); R18 (14a's pre-measurement, `base-grid-sun` normal vs forced overflow, LIT-1 metric): the F15 binary itself gives p99 0.116 %, max 18.46 %; the final 0.099 % /
  3.95 % (same roi): the 3 % stop rule measures the F15 indexed overflow fallback, not 14a; 14a stays accepted on its LIT-1 keys; recorded in `docs/opt-log.md`
  (2026-12-05), the residual goes to the planner (D14).
- Review findings carried as LOW (residues W9-W11): weak assertions in `tests/test_oit_overflow.cpp`, `tests/test_decal_normal.cpp` (T5 vii, T7), `tools/test_f16_decal_module.py` (8a), test O5 title in
  `tests/test_decal_overflow.cpp`; 20b lag-reset hazards (debug only, fix candidates named in W10-R10). [[CHECK: which were fixed by later briefs]]
- Archive: the committed script holds 2811 descriptors (1728 compute, 270 mesh, 717 render, 96 tile) against 2663 at 06750122: +148, +5.56 %, limit 2876 (+8 %). Link order O1 (`4791cad2`) leaves the last static-init
  function about 34 functions below the private-metadata offset where metal-tt fails (about 186 functions): a module linked before `denoise` could break existing entries (build-time failure, a risk for later phases).

**Depending on the battery**
- Row 24 quiet-window timing: D2 band (01a, 02, 44c, final binary), costs table of ticket 45, 01a-QUIET / A/A / known cost; attempts 2026-11-20 and 2026-11-24 were VOID (W1-R2, W3-R10): [[BATTERY: row 24 verdict, window state, D2 median delta and absolute p95, 01a D2 band]].
- R31 archive size and build time, rows 25 and 26: [[BATTERY: descriptors and last-slice offset of the built archive; build time vs the 06750122 script]].
- Gate 43-RUN (attempt 5's run folder, binary 475d7393; the corpus captures use `--pipeline-sync`, so the later held-twin fix cannot change them):
  FAIL, kept by the gate's rule ("unattributed pixels keep the ticket open", 43.md:890; delegated decision D13).  C0-IDENTITY, C1-UNCHANGED, C1-REPEAT,
  C1-GRAPH-FLAGS, C2-C4-TRANSPORT and PATH-CHECKS PASS; the four controls FAIL as required.  (a) C3-IDENTITY TransmissionThinwallTestGrid 299 px, max delta 1
  (deterministic in attempts 2-5) is attributed by a strip experiment to the single `// 44A-BRANCH` line of `shaders/shadows.metal`: the tip's shaders rebuilt
  unchanged 299 px, without that line 0 px, without 18b's lines 299 px, archive and JIT identical.  Thinwall has no alpha-masked material (13 of 13 OPAQUE), so the
  branch is never taken: the 1-LSB change is backend code generation, the risk 44a declared (44a.md:507-509) and asked to list with its cause; accepted, no shader
  change.  (b) C1-BLEND after the diag column: outside 8910 / 11702 / 27436 px -> unattributed 566 (ClearCoatTest, 4 components) / 19
  (IridescenceDielectricSpheres) / 612 (IridescenceMetallicSpheres); thousands of components attributed to shadows, reflections or alpha-zero; Apple9 565 / 19 / 612.
  Per pixel (CPU, the gate's own helpers): every pixel of the two Iridescence models' components is explained by a declared cause (reflections and alpha-zero mixed
  inside one component, which the per-component rule cannot express); ClearCoatTest keeps 14 px without a cause, two of them holes of the coverage mask over
  alpha-0 texels that the cutoff-2^-24 override does not drop on the opaque path.  G1 (D4): the four baselines are NOT frozen; FREEZE_CANDIDATE hashes in
  `build/f16-final-a5/root/build/f16-gate-43/run-475d73935ece-64278/freeze-candidates.json` for the owner.
- Manual 17.26c.c4: the pre-26c marker capture covers 0 px (that tree predates fix F3 `ed4654e8`: `Transparency lit rt indexed` fails with "Fragment shader cannot be used with indirect command buffers", deferred_draws 96; same in attempts 2, 3 and 5, final build 21 285 px); judge the second clause with `--transmission auto` on the tip and the first one on a counterfactual control (pre-26c + cherry-picked `ed4654e8`): [[BATTERY: c4 verdict]].
  Manual 6.14a.d12 (bench switch between a declared and a routed scene) had no command in the brief: [[BATTERY: --switch-every run, validation on, hitches 0]].
- Device-only risks recorded by writers and reviewers: depth-collision kernel `maxTotalThreadsPerThreadgroup` below 1024 (34), 1024-thread prefix and order kernels (11, 12, 31a), burst mesh output ~36 KiB per
  threadgroup (12), 56 B imageblock admission (07), argument-table capture (27b1); ICB plus imageblock pipelines compiled in attempt 2 after F3 (6.22c.d1 PASS): [[BATTERY: which risks occurred on the final binary]].
- Decal clip outcome (K2) and the support id `attached_decal_local_transform_change_not_a_history_revision`; D01 before/after on the device (44A-FIXTURE); grazing key invariants: [[BATTERY: row 20 / 21 / 18 results]].

## Closure verification

Attempt 3: `build/f16-final-a3`, head commit [[BATTERY: head commit of the final tip (build/f16-final-a3/head.txt)]]; sha256 phosphor [[BATTERY: sha256]], metallib [[BATTERY: sha256]], archive [[BATTERY: sha256]];
quiet-machine state of row 24 [[BATTERY: quietgate verdict]].
The binary differs from attempt 2's: since its launch (d37ecc90) four commits changed `src` or `shaders` (`e758523d` indexed twins, `4628b342` bench `/grazing=1`, `f88009b9` ShaderReloader, `6f628209` archive script).
Re-verification table (attempt-2 rows carried or rerun): [[BATTERY: for each row that passed in attempt 2, rerun on the final binary or carried with the reason]].
CPU results measured on earlier tips: `ctest --test-dir build/f16-reference -R "phosphor_tests|_unit|_python"` 102 / 102 on 6f628209; full ctest 182 / 182 at `ed4654e8` (`terrain_materials_verify` skipped: no CC0 set in
the worktree); `phosphor_tests` 1937 / 1937 at `e758523d` and `f88009b9`; `test_f16_battery` 104 OK at `c0d2621c`; `f16_battery.py check-manifest` 0 problems (111 briefs, 1220 steps, 56 weight-2 gates).

| row | check (expected, `.scratch/f16/issues/46-phase-closure.md`) | result |
|---|---|---|
| 1 | build and sha256 (recorded) | [[BATTERY: row 1]] |
| 2 | ctest, every F16 Python test registered | [[BATTERY: row 2]] |
| 3 | metal syntax check (macOS emulation 48 / 49 as F15) | [[BATTERY: row 3]] |
| 4 | `visual_check` x4 (plain and three graph debug flags), 0 px | [[BATTERY: row 4]] |
| 5 | `variant_check` indexed + mesh (F15: 284 compatible, worst 26 px) | [[BATTERY: row 5]] |
| 6 | archive_check, hitch_check, JIT, XPC N=2 / N=4, activation rigs | [[BATTERY: row 6]] |
| 7 | exactness 5 / 5 against 01b | [[BATTERY: row 7]] |
| 8 | `f15_check` states equal 01b (RED only `aniso-narrow-sun`, `combo-all-lobes-env`) | [[BATTERY: row 8]] |
| 9 | F13/F14 corpus equal to 01b | [[BATTERY: row 9]] |
| 10 | F5 / F6 self-checks and corruption controls | [[BATTERY: row 10]] |
| 11 | forced Apple9 with `--pipeline-sync`, six F15 scenarios | [[BATTERY: row 11]] |
| 12 | F15 fixtures (transport, receivers, texture transforms, COLOR_0, glass shadow rays, ...) | [[BATTERY: row 12]] |
| 13 | chess rigs GREEN; king / queen bound RED as declared | [[BATTERY: row 13]] |
| 14 | spot falloff (DI pass, secondary arms RED as declared) | [[BATTERY: row 14]] |
| 15 | F15.2 permutation equivalence (238 cases / 168 scenes, 0 ULP) | [[BATTERY: row 15]] |
| 16 | forced indexed overflow: F15 scripts, OVF-1, DEC-6, D07 | [[BATTERY: row 16]] |
| 17 | Khronos corpus 24 / 24, 43-RUN, 43-APPLE9, 43-VALIDATE | [[BATTERY: row 17]] |
| 18 | `f16_check`: every one of the 39 ids green with its control failing | [[BATTERY: row 18]] |
| 19 | `f16_check --family apple9` with `--pipeline-sync` | [[BATTERY: row 19]] |
| 20 | temporal clips: blend, blend-fog, glass, particles, decal; F15 transmission clip | [[BATTERY: row 20]] |
| 21 | F16 self-checks (particles, decals, guide capture, depth copy, cap fixture, 44a, 44b) | [[BATTERY: row 21]] |
| 22 | validation layers on every F16 rig, 0 unknown messages | [[BATTERY: row 22]] |
| 23 | `gpu_allocations == 0`, `leaks --atExit` clean | [[BATTERY: row 23]] |
| 24 | D2 band and costs in quiet windows | [[BATTERY: row 24]] |
| 25 | archive: <= 2876 descriptors, last slice < 3.8e9 B | [[BATTERY: row 25]] |
| 26 | archive build time (reported, F15 status "not demonstrably met" unchanged) | [[BATTERY: row 26]] |

Measured cost (ticket 45, decision 13 budgets, none widened after measurement): [[BATTERY: cost table with window state]].

## Next steps

1. Owner review of the battery record, this document and the pull request; merge `phase/f16` only on the owner's word. No PR exists and nothing is pushed; the PR opens on the owner's request.
2. F17 is planning only until the F16 merge (owner, 2026-12-02): branch `plan/f17` (c99bd57e, local only), resume from `.scratch/f17/open-items.md` on that branch (review round 1); F17 code after the merge, because its post-processing hooks into the final F16 graph.
3. Physical Apple9 / T0 certification stays `EXTERNAL_VALIDATION_PENDING` (only the M5 Max is available; forced-Apple9 runs are effective-capability runs, never "M3 verified").
4. Follow-ups named above: the open battery items, the unconfirmed proposed additions, the LOW review findings, a clearcoat branch of `DI_LOBE_GUIDE_CORRUPT` (the lobe-guide corruption control adopted in 38b4 cannot fail on clearcoat),
   an F3 / OPT task if a later module must be linked before `denoise` (link-order margin), and ticking the roadmap boxes where the audit allows.
