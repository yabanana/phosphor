# F16 plan — adversarial review, round 2, lane glass and particles (2026-11-19)
Base: commit 910ce2d8 (branch phase/f16). Read-only review: no build, no GPU run. Earlier reviews and planner notes were not read.
Scope: tickets 23, 23b, 24, 25, 25b, 26, 27, 27b, 28, 29, 30, 31a, 31b, 32, 33a, 33b, 34, 35a, 35b (31, 33 and 35 are pointer files),
checked against spec.md, decisions 00, 05–08, 10–13, the foundation tickets 02, 03, 04, 09a/09b, 12, 13a/13b, 14a, 17 and 22, and the code.

## Blockers

### B1 — The launcher refuses every `ras-*` rig with a declared environment, or the environment the references assume is 0
- Problem: tickets 25b, 26, 27, 27b, 28 and 29 run the raster-transport rigs with `--reflections off --ao off --lighting-denoise off
  --shadows csm` and a declared environment of 0.5 (25b "Fixture", "Engine arguments (M2, M4)"; 28 "Fixture"; 29 "Fixture"). The
  references assume that 0.5: the reflection term R, `L_env` in RAS-5, the `edge-clamp` control "2.0 or 1.0 against the environment
  0.5" (27b), RAS-2's Bernoulli noise estimate (25b Feasibility). The engine reads a material scenario's environment only through
  `MaterialValidation::environmentRadiance` (`src/app/engine.cpp:100`). That function delegates to each validation class
  (`src/testbench/material_validation.cpp:875-881`). Two cases follow:
  (a) Ticket 04 adds the F16 class to that chain, so the rig reports 0.5. Then `src/core/launch_options.cpp:1391` refuses the run:
      `!legacyEnvironment && materialScene non-empty && reflections==Off && lightingDenoise==Off && environmentRadiance > 0` gives
      "--material-scenario with --reflections off requires --lighting-denoise custom (lit resolve)". The `--shadows csm` trick of 25b
      does not change this condition.
  (b) Ticket 04 does not add the class. Then the declared environment is 0, and every R term, `L_env` and control magnitude above is wrong.
  Ticket 04 says the :1391 rule applies "unchanged" because the OIT rigs declare 0 (`04:21-23`). No ticket changes the rule. F15 never met
  the rule because its capture defaults are `--reflections ssr --lighting-denoise custom` (`tools/f15_check.py:1433-1434`). The same
  applies to `pyr-checker` (23) and `route-*` (24), which declare 0.5 with `--lighting-denoise off`: they are either refused or their
  stated environment is silently 0. That is harmless for their gates, but the fixtures are not what they say.
- Effect: 25b cannot even reach its red state; RAS-1…RAS-5 and the RAS-6 measurement stall at the first capture.
- Fix: in 25b (or 04), add the F16 class to `environmentRadiance`, and relax the `launch_options.cpp:1391` rule for that class. The rule
  should test the lit resolve it actually needs (a lighting module exists, e.g. `--shadows csm`) instead of `lightingDenoise == Off`.
  Pin both with a launch-options doctest: accepted for `ras-*` with `--shadows csm`; still refused for F15 scenarios. Prove the F15
  keys unchanged (the rule only gains an accepted case). Alternatively, restate every RAS rig and reference under `--reflections ssr
  --lighting-denoise custom`; this reopens the M2 / N10 reasoning of 25b.

### B2 — Two incompatible particle-cap contracts; `particles-cap@count` (PAR-4b) fails by construction under one of them
- Problem: tickets 12 and 02 and tickets 33a and 33b define two different particle caps.
  - Ticket 12 makes the particle share a static reduction of the surface budget: `transparentTriangleBudget = CAP − 2 × particleCapacity`
    ("the term is static, so total transparent triangles never exceed 4 M whatever the drawn particle count", 12 "Contracts",
    `mesh_renderer.cpp` item). It says ticket 33a passes the capacity through `setParticleCapacity(u32)`. Ticket 02 (table row
    `GPUMeshletCullParams`) says the word is "set to the cap until 33 lands".
  - Tickets 33a and 33b cap the PARTICLES dynamically instead: `n = min(alive, max(0, cap − S)/2)`, nearest particles kept (33a
    "Appearance contract", cap item; 33b `particle_draw_args`).
  - The fixture `particles-cap` (cap − 65 536 surface triangles plus 65 536 particles) expects `drawn_last == 32 768` and
    `capped_triangles == 65 536` (33a Fixtures, 33b partial-render column). Under ticket 12's rule the surface budget is
    cap − 131 072. Whole surface instances are skipped, by the suffix rule, until S ≤ cap − 131 072, so all 65 536 particles are drawn
    and the expected values are wrong.
  - No ticket implements the `setParticleCapacity` call that 12 assigns to 33a: 33a is "new files only; no engine code", and 33b does not
    mention the call.
- Fix: choose one rule in decision 03 and apply it in 02, 12, 33a and 33b.
  - Either keep the static budget (then 33b's `particle_draw_args` needs no cap, `particles-cap` expects all particles drawn and
    surfaces capped, and 33b owns the `setParticleCapacity` call),
  - or keep the dynamic particle cap (then drop `transparentTriangleBudget`'s particle term from 02 and 12, and remove 12's
    "Blocks: 33a").
  - Recompute the fixture's expected counts from the chosen rule.

## Major

### M1 — Gates and controls frozen in decision 12 are still treated as "proposals": not gated, not in the runner
- Evidence: decision 12 lists PYR-1, RAS-6, PAR-6 and PAR-7 as frozen gates ("Gates added before any measurement (round 1)",
  `decisions/12:9-10`, rows at `:127-128,:146-147`). It also adds the RAS-1 feature controls `no-offset`, `no-foreground-test` and
  `edge-clamp` (`:130-132`). The tickets still treat them as open:
  - 23: "decision 12 has no gate for the pyramid"; the level comparison is only "reported per level"; PYR-1 sits under Proposed additions.
  - 29: "decision 12 defines no gate for dispersion … RAS-6 stays a proposal"; `ras-dispersion@model` is only "measured and reported".
  - 35b: "Gates: no decision-12 id covers fog or soft fade … not gates until the planner freezes them".
  - 25b, 27 and 27b list `no-offset`, `no-foreground-test` and `edge-clamp` as "proposed extra controls". 27b gates `ras-offscreen@model`
    only "if the planner accepts".
  - Ticket 04's runner test pins "31 ids" (`04:138`), without these four, so `THRESHOLDS` cannot be the "second literal copy of
    decision 12" it claims to be.
- Effect: four frozen gates have no owner. The phase closure audit would find them ungated, or they would be judged against bounds
  never copied verbatim.
- Fix:
  - 23: gate PYR-1 verbatim (level 0: 0 ULP; levels ≥ 1: relative ≤ 2^-10 with floor 2^-14; control `box`).
  - 29: gate RAS-6 verbatim (per-channel max over RGB; mean ≤ 0.5 %, p99 ≤ 2 %; control `single-ior`) on `ras-dispersion@model` and `@overflow`.
  - 35b: gate PAR-6 on `particles-fog` (p99 ≤ 1 %, control `--fog-at-opaque`) and PAR-7 on `particles-soft` (PAR-4's metric, p99
    ≤ 1 %, control soft fade off).
  - 25b, 27 and 27b: name the three RAS-1 feature controls as frozen controls; gate `ras-offscreen@model` under RAS-1 with
    `edge-clamp`.
  - 04: extend the id list to 35.

### M2 — Ticket 29 writes a GPU layout word that ticket 02 does not freeze
- Evidence: 29 says "`GPUMaterialExt1::pad[0]` becomes `float dispersion` as frozen by ticket 02" and records "the GPUMaterialExt1 word now
  frozen by 02 (no amendment asked)". Ticket 02 never mentions `GPUMaterialExt1` or dispersion (`rg "GPUMaterialExt1|dispersion"
  issues/02-*.md` finds nothing); only `spec.md:416` says it. Ticket 02 declares itself the single owner of every F16 GPU layout: "a ticket
  that needs another field stops and comes back here" (`02:3-4`). The word today is `u32 pad[3]` (`src/renderer/gpu_types.h:175`).
- Fix: add `float dispersion` at `GPUMaterialExt1` offset 68 (renaming `pad[0]`, `pad[1..2]` stay) to 02's frozen table, with its
  `offsetof` doctest. Otherwise 29 must stop at implementation.

### M3 — The particle draw reads data that has no frozen slot, and a triangle count that is undefined in scenes with emitters only
- Problem 1 (slots): `particle_mesh` reads "`base` and `n` … from the argument block" and adds to "the drawn counter" with an atomic
  (33b Contracts). Ticket 02's particle rebinding lists only `GPUParticle` (6), `GPUParticleLit` (7), the draw-order list (8),
  `GPUParticleParams` (9) and `GPUEmitter` (10). "Every slot not listed is unbound and never read" (`02:71-74`). Neither the draw-range
  block nor the drawn-counter buffer has a slot, and 33b does not name one. (35a's lit records and 35b's fog and depth-copy reads do fit
  the table.)
- Problem 2 (S): `particle_draw_args` reads "the frame's transparent triangle count S of ticket 12". That count is written by "Meshlet
  candidates" only behind `kTransparency`, which is set only when blended or raster-transport instances exist (02 bits; 08 and 09a never
  mention emitters). Every PAR fixture (33a, 34, 35a, 35b) is emitter-only. No ticket says whether the counter buffer exists there, or
  whether it is zero or stale after a run-time toggle.
- Fix:
  - Freeze in 02 the particle slots for the draw-range/argument words and the drawn counter, for example as offsets inside the
    order-lists buffer at slot 8 plus slot 13 for the counters, which is unbound today.
  - In 33b, bind a zeroed word as S when the transparent list is disabled, and add a doctest of `particleCapRange` with S = 0.

### M4 — `particles-image-late` asserts 0 ULP against a `--pipeline-sync` run that the simulation contract makes different
- Evidence: 31a — "until then `EmitterTable::sync` is called with `dt = 0` … without [--pipeline-sync] the first executed step depends on
  compile timing; declared". 33b runtime activation: emitters created at frame 60, "no `--pipeline-sync` on this one run …
  final image 0 ULP against the `--pipeline-sync` capture of the same frame (the simulation does not depend on the draw pipeline)".
- Why it fails: the particle compute pipelines are requested only when the first emitter appears (31a: no request without an emitter).
  Even an archive hit becomes visible at the next `PipelineCache::beginFrame()`, so the asynchronous run skips at least the frame-60
  step. At rate 2/s the spawn count `floor(rate × emitTime)` reaches 2 at 60 steps but only 1 at 59 steps. The particle count differs at
  frame 119.
- Fix: compare the late run against a synchronous run shifted by the number of held steps (the report can count them). Or request the
  particle pipelines at load whenever `--particles on`, and accept that scenes without emitters then request them, which conflicts with
  31a's absence claim. Or drop the 0 ULP claim and assert counts against `particle_resim_cli` started at the first executed step.

### M5 — The pause acceptance of 31b collides with the emitter destroy/recreate script, and ticket 30 contradicts itself at dt = 0
- Evidence: in 30 rule 1, a particle dies when its emitter slot is invalid or its generation differs, regardless of `dt`; rule 5 says
  "`dt = 0` (pause) gives 0 spawns and an unchanged pool". The `pool` script destroys E1 at step 300 and recreates it at 301 (30
  Fixture). 31b's `particles-pool-pause` sets `dt = 0` for frames 300–329 and requires "PASS on every frame and the 30 dumps of frames
  300–329 byte-identical".
- Why it fails: if the bench script is keyed on frames (as bench `update()` hooks are), E1's particles die during the pause. The dumps of
  300 and 301 then differ, and the acceptance fails by construction. If the script is keyed on executed steps, it is not stated anywhere.
- Fix: state in 30 that the script is keyed on simulation steps (paused frames do not advance it), and that orphan kills are deferred
  to the next non-zero step. Alternatively, move the pause window away from steps 300–301 (for example frames 400–429), and amend rule 5
  to "unchanged pool unless an emitter was removed".

### M6 — Runs of F15 keys with `--transmission raster` have no runner mechanism and no owner
- Evidence: the following tickets run F15 keys with extra engine arguments:
  - 24 re-runs `transmissive-shadow-pane-sun@rt` and `@csm` "with `--transmission raster`";
  - 26 publishes four F15 transmission keys "with `--transmission raster --rt off`";
  - 27 publishes three, with "the engine arguments `--transmission raster --rt off` (runner option of ticket 04 for extra engine
    arguments)".
  `tools/f15_check.py` has no option for extra engine arguments: `capture_command` builds a fixed list (`tools/f15_check.py:1427-1451`). 25
  states the F15 tools are "imported, never edited". Ticket 04's `--extra` exists only in `tools/f16_check.py` (`04:125`).
- Fix: assign one ticket (24, the first user) to add `--engine-args` to `tools/f15_check.py`. It must be additive, keep the manifest
  stable when the option is unused, and come with a unit test in `tools/test_f15_check.py`. Name it in 26 and 27.

### M7 — The toggle rigs of 24 and 27b cannot run: no ticket extends `--material-toggle-every` to them
- Evidence:
  - 24 (`route-toggle`) and 27b (`ras-volume-toggle`) rely on `--material-toggle-every 20` and `tools/f16_activation_check.sh`, and only ask
    22 to accept the rigs under "Proposed additions".
  - Ticket 22 extends the option to its own `activation-toggle` only (`22:51-56`). The current launcher refuses the option for anything
    but a MaterialValidation specular grid (`src/core/launch_options.cpp:1385`).
  - The script's signature is `tools/f16_activation_check.sh BUILD FRAMES [app args…]` (`22:57`); 24 and 27b call it as
    `… build/release route-toggle`.
  - 24's run is also the only runtime-activation test of ticket 23's pass, and 27b's is the only one for the depth copy.
- Fix: ticket 22 (or 24) generalises the acceptance to every F16 bench rig that declares a toggle target, and states whether the target is
  an entity or a library material. Fix the call syntax in 24, 26 and 27b.

### M8 — Blended transmissive glass (alpha as coverage), the only path for blended glass under the default `auto`, has no gate
- Evidence: decision 07's table routes "transmission + alphaMode BLEND" to the raster transport with alpha as coverage, in every mode
  (owner C1). 26 introduces the coverage formula: row colour `a·(value.color + T·bgR − t_l·bg0)`, transmittance `1 − a(1 − t_l)`.
  However:
  - every RAS rig is alphaMode OPAQUE with `--transmission raster` (25b "Glass materials … alphaMode OPAQUE");
  - the reference tool has no coverage term (25 step 10);
  - `route-mixed`'s blended pane has an unspecified alpha and is only an identity check on the opaque objects.
  So the formula that every BLEND glass in product scenes takes is never compared with a reference.
- Fix: add coverage to the tool, `b = (1 − a)·opaque + a·(R + T_rgb·L_t)` (25), and a key `ras-thin-rough/alpha=0.5` (alphaMode BLEND,
  `--transmission auto`) gated by RAS-1 in 26. A negative control that ignores coverage (`a` forced to 1 in the reference) must exceed it.

## Minor

- m1 — Decision 07 still carries three items the tickets change:
  - foreground margin "1e-3 in view depth", absolute; 25 and 27b use a relative margin;
  - edge band "of the screen dimension"; 25 and 27b put it inside the screen and fade on-screen samples;
  - liquid lookup "at the refracted texel"; 28 uses the own pixel (`decisions/07:62-66,87-89`).
  These are sent as "Proposed additions" but are needed before 27b and 28 are implemented. Fix: ratify them in decision 07 and spec
  §Transmission, and update the 03 support text.
- m2 — 27b `ras-offscreen@atmosphere` says "`L_env` stays the declared constant environment while the pyramid holds the sky". With
  `--atmosphere on`, `declaredEnvironment` returns the atmosphere's environment (`src/app/engine.cpp:97`), so `L_env` is the
  atmosphere sky radiance. Fix the text (the measurement is published only).
- m3 — Report names:
  - 33b writes `transparency.deferred_draws_total`; ticket 03 renamed it `transparency.deferred_draws` (`03:108`);
  - 03 assigns `particles.drawn_last` to 33a, but 33b fills it (`03:116`).
  Align both.
- m4 — Dependencies:
  - 23 fills `GPUTransparencyParams::pyramidLevels` "through the Transparency module's parameter upload" without depending on 09a. Move
    the fill to 26, or add the dependency.
  - 25's dependency on 23 serves only the `pyramid --compare` acceptance (gate-only edge). The tool can start in parallel; mark the edge
    as acceptance-only.
- m5 — Header and index disagree:
  - 24: "09", "13" in the header; 09a, 09b, 13b in the index;
  - 26: "14" in the header; 14a, 14b in the index;
  - 33a: 12 is in the index (`00-index:70`), not in the header;
  - 35a: the index lists 16, which 35a does not use (it calls `giIrradiance` in compute, which exists);
  - 17 lists 26 in "Blocks", while 26 says 17 is not a blocker;
  - 23b lists 02 as a blocker while stating "nothing in its table is read".
- m6 — 26's fog row formula needs `transmittedWeight`, but 17's `transparencyFog(half3 C, float a, float4 fog)` (`17:16`) takes none.
  Name the extended signature in 17, or own the raster variant in 26.
- m7 — 28: the `featureActive(Volume)` change exists for liquids authored with thickness 0, but the gated fixture uses a hint of 0.05.
  Also, 27's back-face discard is keyed on `volumeThickness > 0`, so a hint-0 liquid would be treated as thin-walled (both faces drawn).
  Add a `ras-liquid-flat-bed/hint=0` variant, and key the discard on the volume feature bit, not the thickness.
- m8 — The `particles-budget` fixture (33a) carries `--debug-particles 300`. The engine then steps a CPU re-simulation of 65 536
  particles every frame (31b) and waits idle at the check frame, but only in the `--particles on` arm of the cost rotation. Unequal CPU
  time biases `--gpu-timing-serial` (CLAUDE.md DVFS note). Strip the flag from timing arms.
- m9 — 31a measures its cost on `particles-budget`, which is defined by 33a, a later ticket. Either define the fixture in 31a or defer
  the measurement to 45 explicitly.
- m10 — 32 uses two sources for the view depth: `GPUParticleParams::viewRow` in the order contract and `FrameConstants::view` in the
  Graph item. Pick one (bit-equal values must come from one upload). "Rank loop 16 times longer" is wrong: the loop is ≤ 1023 per
  thread at any capacity, and the total work scales linearly.
- m11 — 34 `particles-bounce-offscreen` puts the emitter at x = 30 "above a floor that exists there", but the floor is 20 × 20 m around
  the origin. The depth-tap normal's orientation (towards the camera) is also unstated.
- m12 — 33b's reactive check says the mask "equals `min(1 − ΠT, 0.9)`". The rule is `max(existing, min(…))` (spec §Reconstruction), and
  no tolerance is given for an R16/R8 mask against a float64 reference.
- m13 — 35a evaluates PAR-5 on the composite. On the furnace a 5 % lighting error moves the composite by about 1.2 %, so the gate
  admits lighting errors up to about 20 %. The `lit-dump` acceptance (records within 5 %) compensates; consider making the record
  comparison the PAR-5 evaluation.
- m14 — 24 bundles routing, per-instance counts, per-material support transport, four rigs, F15 re-runs and the band. 25b bundles seven
  rigs, eleven keys, two two-seed noise studies and a residual study. Both exceed one agent-day; split the rigs and noise study of 25b,
  and the support-report part of 24.
- m15 — 27b's RAS-1 control on `ras-foreground` (`lod-zero`, lod 1.18) has no expected failing value (checklist item 6).
- m16 — 23 asks 03 to refuse `--debug-opaque-pyramid` with `--lighting-denoise metalfx`; 03's table row refuses it only with
  `--transparency off` or off the visibility path (`03:69`).

## Precision checklist per ticket

Items: 1 one result / ~1 day / one owner; 2 file:line and consumers; 3 fixture; 4 reference; 5 gate; 6 negative control with value;
7 feasibility; 8 path matrix; 9 effect on existing checks; 10 cost / band / budget / growth; 11 commands; 12 timebox / fallback;
13 real dependencies. ✓ = met; ✗ = not met; ~ = partly met.

| ticket | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 23 | ✓ | ✓ | ~ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | PYR-1 reported, not gated (M1); env 0.5 vs :1391 (B1); 09a missing (m4) |
| 23b | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | 02 listed though nothing is read (m5) |
| 24 | ✗ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ~ | >1 day (m14); env vs :1391 (B1); toggle rig (M7); F15 re-runs lack a mechanism (M6) |
| 25 | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | no coverage term (M8); 23 is acceptance-only (m4) |
| 25b | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | engine arguments refused by :1391 (B1); controls of decision 12 called proposals (M1); >1 day (m14) |
| 26 | ✓ | ✓ | ✗ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ~ | B1; no BLEND coverage key (M8); published F15 runs (M6); fog signature (m6) |
| 27 | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | B1 on `ras-volume-slab` (`ras-absorption` has env 0: runs); `no-offset` frozen (M1); M6 |
| 27b | ✓ | ✓ | ✗ | ✓ | ~ | ~ | ✓ | ~ | ✓ | ✓ | ~ | ✓ | ✓ | B1; `ras-offscreen@model` ungated (M1); control without value (m15); atmosphere claim (m2); toggle (M7) |
| 28 | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | B1; own-pixel deviation unratified (m1); hint-0 untested (m7) |
| 29 | ✓ | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | layout word not frozen by 02 (M2); RAS-6 ungated (M1); B1 |
| 30 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | rule 1 vs rule 5 at dt = 0 (M5) |
| 31a | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | cost fixture from a later ticket (m9) |
| 31b | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | pause window vs destroy script (M5) |
| 32 | ~ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | view source ambiguity (m10) |
| 33a | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | cap contract vs 12 (B2); 12 missing in header (m5) |
| 33b | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | unfrozen slots, undefined S (M3); B2; late key (M4); budget fixture flag (m8); names (m3) |
| 34 | ~ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | offscreen floor, normal orientation (m11) |
| 35a | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | composite dilution (m13); index lists 16 (m5) |
| 35b | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | PAR-6 / PAR-7 ungated (M1) |
| 31, 33, 35 | — | — | — | — | — | — | — | — | — | — | — | — | — | pointer files, consistent with the split tickets |

Items checked and found correct (no finding):
- Decision-12 thresholds are verbatim in 25b, 26, 27, 27b, 28, 31b, 33a, 33b, 34 and 35a.
- The decision-07 LOD numbers of 25 S2 hold: 1.7203, 4.9459 and 3.2643, clamped to 10 at 1280 px.
- PAR-2's bound and its discrete closed form are correct.
- 34's impact numbers hold: step 54, 8.8 m/s, 0.147 m per step against tau = 0.25.
- 28's path numbers hold: 45°/32°, 0.59 m, and the `c^x` values of the control.
- The 2D-grid argument rule of 33b matches `shaders/meshlet.metal:155-159`, and the no-object draw matches
  `src/platform/metal/mesh_renderer.cpp:63-66,738-739`.
- 23b's version claim holds: the overflow fallback writes depth after the resolve (`src/platform/metal/visibility_renderer.cpp:614-621`).
- The geometric-normal guide includes overflow receivers (`src/platform/metal/shadow_passes.cpp:594-606`).
- The `GPUMaterialExt1` record has spare words (`gpu_types.h:175`), so M2 needs only a doc and ownership fix, not growth.
- The F15 transmitted-term edit point of 26 is `material_shading.h:1279`, and `transWeight` already carries the ms complement
  (`material_shading.h:1179-1194`).

## Counts
Blockers: 2. Major: 8. Minor: 16.
