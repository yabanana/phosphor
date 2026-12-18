# F16 plan — adversarial review, round 3, lane glass and particles (2026-11-19)

Base: worktree `phase/f16` at 98cab009 (plan files of round 2; code = main 06750122 plus planning commits, no engine change). Read:
`spec.md`, decisions 00, 05–08, 12, 13 (10, 11 by reference), `issues/TEMPLATE.md`, `issues/00-index.md`, the lane tickets 23, 23b, 24,
25, 25b, 26, 27, 27b, 28, 29, 30, 31a, 31b, 32, 33a, 33b, 34, 35a, 35b (31, 33, 35 are pointer files and point correctly), the foundation
tickets they cite (02, 03, 04 in full; 12, 14a, 17, 20a, 20b, 46 where cited). Every finding below was checked against the code at the
cited line. `.scratch/f16/reviews/` was not read. Nothing was built or run.

Verified sound (not repeated below): every index row of the lane equals the ticket's own Blocked-by line; every threshold of RAS-1…6,
PYR-1, PAR-1…7 and PAR-4b is verbatim from decision 12 and every budget verbatim from decision 13; the S2 level-of-detail table of 25,
the 25b/27 lod values, the dispersion iors of 29, the PAR-2 discrete closed form of 30, the `particles-cap` suffix arithmetic of 33b, the
PAR-3 impact numbers of 34, the PAR-6 transmittances of 35b; the opaque-overflow/`isFinal` precedents, `GPUMaterialExt1` offset 68, the
`--debug-material-module exact-all` option (`src/core/launch_options.cpp:259-263`), the launcher rules cited by every glass and particle
command except the one in M3 (`:1332-1335`, `:1341-1342`, `:1360`, `:1364`, `:1371-1373`, `:1391`), the insertion point
`src/app/engine.cpp:2420-2424`, the depth version read by 23b (`visibility_renderer.cpp:615-621`), the Hi-Z level-read precedent
(`shaders/hiz.metal:60-63`, `hiz_builder.cpp:156-167`), the reverse-Z infinite projection (`src/scene/camera.cpp:107-119`, near 0.05 at
`engine.cpp:432`), the GI-anchor arithmetic of 35a (`gi_passes.cpp:75-77`).

## Blockers

### B1 — PAR-5 "DDGI furnace" fails by construction: the DDGI atlas never contains emission, and part of the sheet lies outside the probe grid (35a)

`particles-lit-gi` (35a:61-66) is a closed box whose inner faces have base colour 0 and emitted radiance 2.0; the ticket expects
`Lbar = 2.0`, `C = 1.8`. The probe trace removes the emission of the first hit before it writes the atlas, unconditionally:
`if(candidate.flags&GI_SAMPLE_VALID) L=max(L-material.emissive,0.0f);` with the comment "Atlas removes Le at this first segment because
F11 samples direct emissive separately" (`shaders/ddgi.metal:57-59`; the band rule is restated at `shaders/gi_common.h:93`). With albedo 0
the walls reflect nothing, so every probe holds 0 and `giIrradiance` returns 0: `Lbar = 0` against the expected 2.0. Particles receive no
local-light DI (decision 08, owner D2/E5), so the emissive walls reach them by no path at all. Gate (a) and gate (b) of PAR-5 fail on the
furnace for any engine implementation; 35a's fallback ("If the furnace misses 5 % … the ticket is partial", 35a:147) would then declare a
correct implementation partial.

Second, independent defect of the same fixture: the emitter box is `centre (0, 2, 0), BOX extent (1.2, 0.8, 0)` (35a:62), i.e. particle
centres at y in [1.2, 2.8] (30 rule 4: `shapeExtent ⊙ (2u − 1)`), while the explicit grid `--gi-grid 8x4x8 --gi-probe-anchor 0,2,0
--gi-spacing 0.6` puts the probes at y in [0.8, 2.6] (origin = anchor − (counts/2)·spacing, `gi_passes.cpp:77`). `giIrradiance` returns 0
outside the grid (`any(coordinate > count − 1)`, `shaders/gi_common.h:57-58`), so about one particle in eight (y > 2.6, plus the +y
lookups biased upward) reads 0 for most of the six directions: its `e` is near 100 % and alone lifts the mean above 5 %.

Fix (before measurement, never a threshold): an open DDGI furnace — no walls (or walls far outside the grid), the scenario's declared
environment L as the escape radiance (`giEscapeRadiance` returns `p.skyRadiance` on a miss, `shaders/gi_common.h:85-96`; all-miss probes
classify ACTIVE, `shaders/ddgi.metal:81-90`), the F15 `furnace-base` precedent (`tools/f15_check.py:356-357`, constant environment
furnace); and an emitter box strictly inside the probe grid minus the normal bias. Recompute the expected values and the two control
magnitudes of gate (a)/(b) for the new fixture.

## Major

### M1 — The raster-glass half of decision 04's orbit clip has no owner (20b ↔ 26)

Decision 04 item 5 (`decisions/04-temporal-and-reconstruction.md:65-74`) freezes three clips, the first being "a blended pane and a raster
glass under a camera orbit"; spec user story 40 asks for it. 20b covers only the blended pane and lists "the raster-glass half of the
orbit clip (26)" as out of its scope (`issues/20b-…:95`). Ticket 26 has no clip, no clip group and no clip command; its own "Out of this
ticket" sends "reactive mask and clips" to 20a / 20b (26:219-220). Ticket 04's clip registry names its group owners as 20b, 35b and 42 only
(04:43, :155), and 46 row 20 runs the groups of 20, 35 and 42 (46:58). Result: the raster transport ships without the temporal gate the
decision froze. Fix: assign it (26 or a small 26-follow-up after 27b), native lit configuration as `clip-blend-orbit`, the judge and
control-noise rule of 04, the lag control of 20b applied to the raster row, a group in `tools/f16_clip_check.py`, and the row in 46.

### M2 — The particle clip of decision 04 (emitter under a moving light, `reseed` control) has no owner (20b ↔ 35b)

20b: "the particle clip (35b)" (`issues/20b-…:95`). 35b: "Out of this ticket: … the particle clip with the `reseed` control (20b / decision
04)" (35b:143-144). 04 registers 35b as the owner of that clip group (04:43, :155) and 46 row 20 expects "35 (particles under a moving
light)" (46:58). 03 lists `--debug-particles-corrupt reseed` (index 5) with first user 35b (03:68), but neither 35a nor 35b implements or
uses it. Spec user story 40 ("a moving light over particles") and decision 04's negative control ("a particle seed re-randomised every
frame (flicker must exceed)") are therefore unimplemented and ungated. Fix: put the clip group, the `reseed` switch and its expected
failing value in 35b (it already owns the last particle shading change), or in a dedicated ticket after 35b; 20b's and 35b's
out-of-scope lines must agree.

### M3 — The raster-glass fog column is unrunnable as written: the command is refused and no reference models it (26, 27, 28)

26 runs `ras-thin-smooth@fog` with "ticket 17's FOG-1 arguments" (26:105-107; also 26:61-68), 27 `ras-volume-slab@fog` (27:79-80), 28
`@fog` (28:104-105). 17's FOG-1 argument set contains `--reflections off … --lighting-denoise off` (17:78-80, copied verbatim by 35b:51).
The raster rigs declare environment 0.5 (25b:55-56, 27:56, 28:74), and `src/core/launch_options.cpp:1391` refuses a material scenario with
environment > 0, `--reflections off` and `--lighting-denoise off` ("--material-scenario with --reflections off requires
--lighting-denoise custom"). If the key instead keeps 25b's `--lighting-denoise custom`, the comparison still has no reference: 17's tool
evaluates `(1 − a)·bg + a·(C·T + I)` for unlit panes of constant colour `C` (17:85-90), not a shaded reflection plus the signed refraction
term; 25's tool refuses snapshots with fog (25:94-95, :145-147). With `--atmosphere on` (part of FOG-1's set) the declared environment also
becomes the atmosphere's (`src/app/engine.cpp:96`), not the 0.5 the raster reference assumes. So 26's derivation of the fogged raster row
(26:61-68) is delivered unverified while the path matrix claims a test. Fix: either define the fog column as 25's tool extended with the
prefix `(I, T)` from the exported buffers (the 26:64-66 formula, scalar `t_l`), on an environment-0 raster rig with 17's media flags and an
argument set the launcher accepts, with a threshold (FOG-1's p99 <= 1 % at zero offset is the natural one for the thin rig) and the
`fog-opaque-depth` control; or mark the column "N/A — declared, not measured" with that reason.

## Minor

- m1 (02, 32) — The slice count is defined twice under two names: `PARTICLE_DEPTH_SLICES = 1024` in 02's constants list (02:167-168, round
  2 change :286, and the `GPUParticleParams::sortSlices` row "<= `PARTICLE_DEPTH_SLICES`", 02:84) and `PARTICLE_SORT_SLICES = 1024u`
  (02:303, "first user 32"); 32 uses the second (32:25-26). Keep one name.
- m2 (12, 33a, 33b) — 12 still says "the `particles-cap` rig itself (33a, with the numbers above)" (`issues/12-…:133`), while 33a moved the
  rig to 33b (33a:47-48, :126-127) and 33b owns it (33b:74, :79-87).
- m3 (23) — The level capture cannot pass `LinearCapture`'s size check: the slot is sized at the render size
  (`linearCapture_->prepareFrame(…, renderWidth, renderHeight, …)`, `src/app/engine.cpp:1873`; `slot.width = width`,
  `linear_capture.cpp:108`) and a source narrower than the slot throws (`source->width() < slot.width` → `invalid_argument`,
  `linear_capture.cpp:135-138`). A level-N view (N >= 1) is narrower, so every `opaque-pyramid --capture-linear-level N>=1` capture of the
  PYR-1 key aborts. Name the size change (slot = `opaquePyramidLevelSize(render, N)` when signal 14) in Contracts touched; the graph ref is
  the whole mip chain, so also state how the view of level N reaches the capture kernel.
- m4 (04 vs 23 and the particle overflow keys) — 04's runner refuses `--variant overflow` "until 13b" (04:169-171), but 23 cites "its
  `--variant overflow` … switches" (23:6-7) for `pyr-checker@overflow` and is not blocked by 13b; the same holds for the overflow keys of
  23b, 31a, 31b, 32 and 34 if they are built on the switch. Scope 04's refusal to keys with transparent instances, or add the edge.
- m5 (23b) — The presence acceptance asks for "one extra `FrameGraphCompile` when the pipeline becomes final" in a run with
  `--debug-opaque-depth 4` (23b:130-134), but the check pass "exists only on check frames (graph key: `capture` pattern)" (23b:72-73;
  `GraphKey::capture`, `src/app/engine.h:297`), so that run recompiles at every check frame and the frame after. Run the presence check
  with a check period beyond the run (as the budget arm does, `--debug-opaque-depth 1000`) or count compiles net of check frames.
- m6 (30) — PAR-2's rounding term: the feasibility bounds rounding by "240 additions of magnitude below 32 m" (30:138-140), but the
  `ballistic` particle reaches y = 6·4 − 9.81·16/2 = −54.5 m at 4 s, and velocity rounding (|v| up to 33 m/s) propagates into x. Worst-case
  sums exceed the 1e-3 m term (≈ 1.6e-3 from position additions alone). The bound is the ticket's own (decision 12: "stated in the
  ticket"), so restate the term from the correct magnitudes (or argue the random-walk size) before measurement.
- m7 (26, 27, 27b, 35a) — Direct uses of 02 / 03 names without the edge: 26 writes `GPUTransparencyParams::pyramidLevels` and binds
  `TF_TEX_PYRAMID` (02) and first-verifies 03's ids; 27b binds `TF_TEX_OPAQUE_DEPTH` (02); 35a verifies 03's `particles` ids. All are
  satisfied transitively (no schedule change), but the tickets' own rule is "every real dependency with its reason".
- m8 (24) — When bit 1 `TRANSPARENCY_RASTER_TRANSPORT` is set without bit 2 is never stated: 24:28-30 reads as "bits 1 and 2 only when the
  effective transport is Raster", yet 24:66-67 lists constant values 2, 3, 10, 11 (bit 1 without bit 2), which 26 (pyramid serving rule on
  bit 1, 26:53-55) and 28 (liquids under `auto`) need. Add the rule "bit 1 while `rasterTransportInstances() > 0`".
- m9 (27b vs 25) — After the foreground test the engine sets `uv_r = uv_0` "weight 1" and then recomputes `w` (27b:37-38); 25 computes step
  7's `w` on the replaced `uv_r = uv_0` (25:61-68). For a foreground pixel within 5 % of the screen edge the two disagree. One rule.
- m10 (31a, 33b, 34, 35b, 03) — No rule for emitters with `--transparency off`: the particles would be simulated (31a constructs the module
  with `--particles on`, 31a:68) but nothing draws them, and the depth-copy consumers (collision, soft fade) have no stated behaviour;
  `--debug-opaque-depth` is refused with `--transparency off` (03:74) while a colliding emitter would still request the copy. State the
  rule (refuse, or no particles with a report reason) in 03 and 31a.
- m11 (34) — `particles-bounce-lit` (34:110-111): lights and declared environment of the `--lighting restir` rig unspecified (fixture rule).
- m12 (23, 26, 31a, 33b) — Each holds more than one agent-day of work (23: module, two kernels, capture seam, graph doctest, key with seven
  variants, presence run, budget; 26: `shadeSurface` edit, math header, shader header, serving rule, fog row, new rig, nine keys, published
  F15 runs, budget; 31a: four kernels, module, readiness/held frames, bench hook, CLI target, three rigs, six keys, band; 33b: mesh stage,
  draw args, reservation call, reactive check, ten keys, band) without an argued exception; 24 argues its size, these do not.
- m13 (23) — PYR-1 level 0 "0 ULP" on the RGBA32F sources of `@rt` and `@f14` assumes the GPU's float → half texture-write rounding equals
  numpy's round-to-nearest-even and that `non-finite → 0` survives the fast-math build (`cmake/App.cmake:91-92`); the feasibility calls it
  "exact" (23:149) without a measurement. State it as a precondition checked on the first capture.
- m14 (33a) — The path matrix lists only reconstruction and "scenes without the feature"; the other columns are deferred to 33b by a
  sentence, not filled (TEMPLATE: "each: test, or N/A + reason").
- m15 (24) — `FeatureSupport::transport` (24:68-72) is "empty for other features", but whether `supportToJson` omits an empty value is
  unstated; written as `""` it changes every existing materials JSON entry.
- m16 (25b, 27) — `/mirror=1` "model matrix multiplied by scale (-1, 1, 1)" (25b:74) does not say local (M·S) or world (S·M); for
  `ras-volume-slab` slab 0 at x = −0.75 a world mirror moves it onto slab 1, and the 0 px claims (26:108, 27:81-83) hold only for M·S
  (27 says "× its own scale", 25b does not).

## Precision checklist per ticket

Items: (1) one result / ~1 day / one owner; (2) file:line and consumers; (3) fixture; (4) reference; (5) gate complete; (6) negative
control with expected value; (7) feasibility; (8) path matrix; (9) effect on existing checks; (10) cost; (11) commands; (12) timebox and
fallback; (13) real dependencies.

| ticket | failing or partial items (all others pass) |
|---|---|
| 23 | (1) m12; (2) m3; (7) m13; (8) `@overflow` through a runner switch 04 refuses (m4); (13) m4 |
| 23b | (8) presence acceptance compile count (m5); everything else complete |
| 24 | (2) m8, m15; all others pass (size argued, twin identity, F15 captures and shadow keys proven) |
| 25 | pass (CPU tool; self-tests S1–S11 cover every step; refusals listed) |
| 25b | (3) m16; otherwise pass (noise rule, residual measurement, red keys) |
| 26 | (1) m12; (8) fog column M3; (13) m7; the raster-glass orbit clip 20b assigns here is absent (M1) |
| 27 | (3) m16; (8) fog column M3 |
| 27b | (2)/(4) m9; (13) m7 |
| 28 | (8) `@fog` column M3; otherwise pass (closed form, hint-0 discriminator, F15 water key) |
| 29 | pass |
| 30 | (7) m6 |
| 31a | (1) m12; (8)/(13) m4 if the overflow key uses the runner switch; m10 |
| 31b | pass |
| 32 | (2) m1 (constant name) |
| 33a | (8) m14; m2 |
| 33b | (1) m12; m2; m10 |
| 34 | (3) m11; m10 |
| 35a | (3)/(5)/(7) B1 (furnace fixture fails by construction; emitter partly outside the probe grid); (13) m7 |
| 35b | particle clip and `reseed` control disowned (M2); m10 |
| 31, 33, 35 | pointer files, correct |

## Counts

Blockers 1 (B1). Major 3 (M1, M2, M3). Minor 16 (m1–m16).
