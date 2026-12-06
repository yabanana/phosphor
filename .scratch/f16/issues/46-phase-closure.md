# 46: Phase closure: residue audit, final battery, handoff
Roadmap: F16.1–F16.4
Blocked by: every other ticket of the index — 01a, 01b, 02, 03, 04, 05, 06, 07, 08, 09a, 09b, 10, 11, 12, 13a, 13b, 14a, 14b, 15a,
15b, 16, 17, 18a, 18b, 19, 20a, 20b, 22, 23, 23b, 24, 25, 25b, 26, 26b, 27, 27b, 28, 29, 30, 31a, 31b, 32, 33a, 33b, 34, 35a, 35b, 36, 37,
38a, 38b1, 38b2, 38c, 39, 40, 41, 42, 43, 44a, 44b, 44c, 45 — the battery runs on the final binary and the audit reads every final
status line; 21 is OUT of F16 (owner B3) and is not a dependency; 29 and 44a/44b/44c are IN (owner C3, J2).
Blocks: no ticket (reverse of the Blocked-by lines, regenerated in round 4); then the phase PR (merge only on the owner's word); F17 is not authorised.
Status: ready (round 3 corrected) — nothing run. Declared size: TWO agent-days, argued exception to the one-day rule (directive S14):

Orchestrator note (2026-11-27, brief 42b; binding for this ticket): the key `clip-decal` (`tools/f16_keys/42.py`, active) is native-only and is judged from `<out>/clip-decal`, which only the decal clip invocations fill (`tools/f16_clip_check.py --run --only decal-seeds-<b>` per seed block, then `--only decal`, each after a battery pause and the free-space check of brief 42b). Run those invocations BEFORE row 18 (`f16_check --run --expect green`), or row 18 sees an empty folder; row 19 (`--family apple9`) writes to another out folder where the key is invalid — exclude the key there with `--only` lists or record it as N/A (ticket 42's path matrix: Apple9 N/A for the clip). Also: `gpu_allocations` of the clips is not 0 under the frozen `--warmup 0` (F15 equivalents 77-82): O7 for the clip is an open declared deviation, not a failure.
the battery of record and the audit must read one set of hashes, so they are one result. Named split point: 46a = the battery (rows
1–26 on one binary, with its record); 46b = the residue audit and the handoff written from 46a's record (46b is blocked by 46a only). Model: `.scratch/f15/issues/24-phase-closure.md` and the
"Closure verification" table of `docs/F15_HANDOFF.md:274-305`, with its two declared limits removed (the forced-Apple9 step without
`--pipeline-sync`, `:307-319`; the disturbed timing window, `:168-177`).

Objective: one complete battery on ONE binary, metallib and archive (sha256 recorded) that reproduces every row of the F15 closure
battery and adds every F16 runner and self-check, every row with its command, result and artefact folder; the severe residue audit of
CLAUDE.md rule 1 written line by line over the roadmap, the plan, the spec, every audit item (R01–R37, D01–D07) and the spec's eleven
declared approximations; the handoff of rule 4 in `docs/F16_HANDOFF.md`, in the PR description and in the final chat message (Italian);
roadmap boxes F16.1–F16.4 ticked only where every line of the audit has evidence.

## Contracts touched (documents and the battery script only; a code change found necessary here reopens its ticket)
- New `tools/f16_battery.sh` (zsh; the F15 `closure_battery.sh` / `closure_part2.sh` / `post_battery.sh` were never versioned:
  `.scratch/f16/research/f15-battery-scripts/`): sequential steps, every GPU step through `tools/gpu_lock.py` or a tool that takes the
  lock itself, `steps.txt` with time, step and exit code, `binary.sha256`, resumable per row (`--from N`).
- New `docs/F16_HANDOFF.md`; `docs/ROADMAP.md:718-721` (boxes and one status line per ID) and `:458` (F8.7: the motion-quality suite
  extended with transparencies, audit R05); `docs/plans/F16.md` (rewritten from the spec: its task sections `:43-81` are audited
  literally first); `docs/plans/SEQUENCING.md` (F16 and its dependencies F8, F12, F15, audit D05; today only
  `docs/plans/dependencies.json:200-207`); `docs/RENDERING_F7_F8.md:52` ("Future translucent rendering (F16) follows both phases",
  R04). `docs/RENDERING_F7_F8.md:47` (reactive-mask contract, audit R06) is edited by its single owner 20a in 20a's commit (review
  round 2 m19); this ticket only verifies the line in the audit (item 4); `docs/RENDERER.md` (pass table and status); `docs/perf-log.md`, `docs/opt-log.md`;
  `docs/plans/HARDWARE_VALIDATION.md` (ledger row F16); `CLAUDE.md` (owner-direction lines and the F16 commands, as each phase added its
  own); `GLOSSARY.md` (D06: terms added with the spec; re-read against the code names).
- Support table (`src/renderer/material_support.cpp`, ticket 03): read-only comparison with the audit list below.
- Consumers: the owner (PR review), the next phase's audit.

## Final battery (all on the same hashes; base = `build/f16-base` and the artefacts of 01b under `build/f16-baseline/`; `B` = `build/release`; `O` = `build/f16-final`)
Rows marked F15 reproduce a row of `docs/F15_HANDOFF.md:284-305` (directive N18); rows marked F16 add the F16 runners and self-checks.

| # | origin | step | command | expected |
|---|---|---|---|---|
| 1 | F15 | build and hashes | `cmake --build B -j 8`; `shasum -a 256 B/phosphor B/shaders/phosphor.metallib B/shaders/phosphor-archive.metallib > O/binary.sha256` | recorded; every later row quotes them |
| 2 | F15 | unit tests | `ctest --test-dir B --output-on-failure` | all pass (C++ and Python), including EVERY Python test an F16 ticket creates, each registered in ctest by its ticket (directive R27; review round 3 m5, directive S13): `tools/test_f16_band.py`, `tools/test_f16_archive_metrics.py` (01a), `tools/test_f16_check.py`, `tools/test_f16_clip_check.py`, `tools/test_f16_activation_check.py` (04), `tools/test_f16_reference.py` (05), `tools/test_f16_raster_reference.py` (25; 29 extends it), `tools/test_f16_particles_reference.py` (33a), `tools/test_f16_reference_decal.py` (38b1), `tools/test_f16_decal_overflow.py` (38c), `tools/test_f16_corpus.py` (43), `tools/test_f16_costs.py` (45); the battery fails the row if `ctest -N` does not list each of them; and the doctests `test_f16_layouts` (02), `test_decal_scene`, `test_decal_math` (36) |
| 3 | F15 | Metal host syntax | `cmake --build build/linux --target metal_syntax_check` on CI (non-Apple host); on macOS `zsh tools/syntax_check_macos.sh` (01) | CI pass; macOS emulation: the F15 result 48 / 49 (the known `__APPLE__` block of `metalfx_lifetime.cpp`), stated as an emulation |
| 4 | F15 + m12 | `visual_check`, 8 benches, API + shader validation, each graph debug flag | `BENCH8_ARGS="--instances 100000" tools/visual_check.sh B build/reference-f16-base`, then with `EXTRA_ARGS=--debug-async-compute`, `EXTRA_ARGS=--debug-graph-transients` and `EXTRA_ARGS=--debug-split-encoding` (it acts on the indexed benches of `visual_check`, `src/app/engine.cpp:2476`; decision 12 "Regression": "with each graph debug flag") | 0 px, four times |
| 5 | F15 | variants | `tools/variant_check.sh B`; `EXTRA_ARGS="--geometry-path mesh --meshlet-cull off" tools/variant_check.sh B` | the F15 result (284 compatible, worst 26 px, delta <= 1; 52 incompatible differ), `docs/F15_HANDOFF.md:289` |
| 6 | F15 + F16 | archive, hitches, JIT, XPC, runtime activation | `tools/archive_check.sh B build/reference-f16-base`; `tools/hitch_check.sh B`; the runtime-JIT check of F15 (every pipeline compiled at run time with `--no-pipeline-archive --pipeline-sync`, as `tools/archive_check.sh:66-69` captures its no-archive baseline); XPC retry fixture `--debug-pipeline-xpc-fail 2` (recovers) and `4` (fails as required) (`docs/F15_HANDOFF.md:159-160`); F16: 04's generic `tools/f16_activation_check.sh` (directive R26) on every toggle rig that `--material-toggle-every` accepts (directive R15: `activation-toggle`, `route-toggle`, `ras-volume-toggle`, `decal-toggle`) and on the emitter activation rig of the particle lane, each without `--pipeline-sync` (decision 11) | all scenarios pass; 0 hitches; N=2 recovers, N=4 fails; every F16 fixture 0 archive misses |
| 7 | F15 | exactness | `zsh tools/f16_exact.sh B O/exact`; `cmp` with `build/f16-baseline/exact` | 5 / 5 byte-identical (both resolve modules as recorded by 01b) |
| 8 | F15 | `f15_check` | `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --expect green --binary B/phosphor --out O/f15-check --reference-cache <01b reference cache>` | per-key states equal to the 01b table (RED only by `aniso-narrow-sun`, `combo-all-lobes-env`); every `engine.pfm` byte-identical to 01b |
| 9 | F15 | F13/F14 corpus | `python3 tools/f13_f14_check.py --run --binary B/phosphor --out O/f13-f14 …` (01b's frozen manifest) | every case's state and verdict equal to 01b |
| 10 | F15 | F5 / F6 self-checks | `tools/f6_check.sh build B --quick`; bench 8 with `--debug-gpu-scene 8` and each `--debug-gpu-scene-corrupt`; bench 7 with `--debug-meshlets 8` and each `--debug-meshlets-corrupt` | pass; every corruption switch fails |
| 11 | F15 + N2 | F15 forced Apple9, WITH `--pipeline-sync` | `zsh tools/f16_apple9.sh B/phosphor O/apple9-f15` (01: the six F15 scenarios `combo-all-lobes-sun`, `subsurface-volumetric-sun`, `layers-patch`, glass-behind-glass, pane@rt, `texture-coat-sun`, native and apple9); `EXTRA="--force-family apple9 --pipeline-sync" zsh tools/f16_exact.sh B O/exact-apple9`; `EXTRA_ARGS="--force-family apple9 --pipeline-sync" tools/visual_check.sh B build/reference-f16-base-apple9` | apple9 captures byte-identical to 01b's forced-Apple9 baselines (`build/f16-baseline/apple9-f15`, `exact-apple9`, `reference-f16-base-apple9`; N2); native vs apple9 0 px only where F15 measured it (the six scenarios: no preset-dependent pass); 0 fallback draws; effective capabilities apple9; 0 validation lines |
| 12 | F15 | F15 round-2/3 fixtures | `tools/f15_transport_check.py` (transport), `tools/f15_glass_receiver_check.py` (glass receivers), `tools/f15_texture_transform_check.py`, `_secondary.py`, `_layers.py` (texture transforms), `tools/f15_vertex_color_check.py`, `_secondary.py` (COLOR_0), `tools/f15_gi_glass_shadow_check.py` (glass shadow rays), `tools/f15_unlit_gi_check.py`, `tools/f15_unlit_lights_check.py` (unlit / punctual), `tools/f15_residue_check.py`, `tools/f15_shadowed_hit_check.py`, `tools/f15_gi_environment_check.py`, `tools/f15_walk_clip_check.py`, `tools/f15_aniso_lobe_check.py`, each in its own documented mode (`--run`, `run`, the `masked` / `volume` / `thin-backlit` / `glass-weights` / `csm-thin` cases of `f15_transport_check.py`, `f15_residue_check.py all`) with the binary B/phosphor, as the F15 closure ran them | pass, each with the F15 verdict; the changes accepted under J2 (44a, 44c; directive N5) appear only in the rows they list, with their recorded values |
| 13 | F15 | chess rigs, O7, validation; chess king / queen bound | `tools/f15_chess_check.py --run` (rigs `backlight`, `sidelight`, `shadow`, `sssbound`); `tools/f15_chess_validate.py run` | GREEN; the king / queen bound RED as declared |
| 14 | F15 | spot falloff | `tools/f15_spot_falloff_check.py run` and `arms-run` | DI paths pass; secondary arms RED as declared |
| 15 | F15 | F15.2 permutation equivalence | `uv run … python -I tools/f15_permutations.py equivalence --binary B/phosphor` | 238 cases / 168 scenes 0 px / 0 ULP, every feature bit discriminated (decals add constant 29 to the same exact-module kernels only in decal scenes) |
| 16 | F15 + F16 | forced indexed overflow | F15: `tools/f13_overflow_emission_check.sh`, `tools/f15_lobe_guide_overflow_check.sh`, `tools/f15_subsurface_overflow_check.sh`, `tools/f15_transport_overflow_check.sh`; F16: the OVF-1 keys of 13b (and of 09b's rigs re-run there) through `tools/f16_check.py`; the DEC-6 runner keys `dec-overflow` (rigs of 38c and 41), `dec-overflow-textured` (39), `dec-overflow-normal` (40) and DEC-7's `dec-emission-overflow` (40) through `tools/f16_check.py` (04's `script` keys with the parameter `/rig=`), whose backend is 38c's `tools/f16_decal_overflow_check.sh` (it takes no lock of its own, writes a summary JSON per key; directive S3); the overflow acceptance keys `decal-overflow-*` of 38c; `tools/f16_overflow_environment_check.sh` (44c, D07) | F15 checks pass (values of D07-affected arms as recorded by 44c); OVF-1 green; DEC-6 green in its three forms; D07 check green; every `no-overflow` control key (`dec-overflow-no-overflow`, `dec-overflow-textured-no-overflow`, `dec-overflow-normal-no-overflow`) fails |
| 17 | F15 + F16 | Khronos corpus | `python3 -I tools/f16_corpus.py --run …`, `--validate`, `--apple9` (43) | 24 / 24 render, 0 archive misses; 43's gates (C0 identity, the four owner baselines, C3 against base and 44a, A9 by N2); 0 validation failures |
| 18 | F16 | `f16_check`: every decision-12 id through the runner (directives R2, R25; review round 2 M6) | `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green --binary B/phosphor --out O/f16-check`; then the completeness assertion of the battery script on `O/f16-check/plan.json` and its verdicts | exit 0, no `pending` key; and for EACH of the 39 ids of decision 12 (directive S2; review round 3 M1) — OIT-1, OIT-2, OIT-3, OIT-4, OIT-5, OVF-1, PR-1, LIT-1, LIT-2, LIT-3, SHD-1, SHD-2, SHD-3, FOG-1, FOG-2, RAS-1, RAS-2, RAS-3, RAS-4, RAS-5, RAS-6, PYR-1, PAR-1, PAR-2, PAR-3, PAR-4, PAR-4b, PAR-5, PAR-6, PAR-7, DEC-1, DEC-2, DEC-3, DEC-4, DEC-5, DEC-6, DEC-7, DEC-8, DEC-9 — at least one gated key is green and its named negative control failed in the same run (DEC-3: identity, no control by decision 12), PYR-1 as a runner key with the control `--debug-opaque-pyramid-corrupt box` (23), PR-1 with the control "store draw skipped" (12), DEC-6 through its three keys (S3), DEC-7 with `--debug-decals-corrupt emission-guide` (40), DEC-8 with `attach` and DEC-9 with `order` (41), the RAS-1 feature controls `no-offset`, `no-foreground-test`, `edge-clamp` (25b, 27, 27b) and the DEC-1 HDR control `--decals off` (38b1, R21) each failing; an id with no gated key fails the row |
| 19 | F16 + N2 | F16 forced Apple9, WITH `--pipeline-sync` | `… tools/f16_check.py --run --family apple9 --expect green --binary B/phosphor --out O/f16-check-apple9` (every key; the runner appends `--force-family apple9`, keeps `--pipeline-sync`) | every gate verdict green on the Apple9 runs; native vs Apple9 0 px / 0 ULP ONLY on signals that no preset changes (the unlit OIT keys, the unlit decal HDR keys, every `guide-*` capture); keys with fog (`atmosphere_passes.cpp:119`), DDGI (`gi_passes.cpp:57`), ReSTIR (`direct_lighting_passes.cpp:95,174`), the custom denoiser (`denoise_passes.cpp:82`), RTAO (`reflection_passes.cpp:121`) or CSM (`shadow_passes.cpp:169`) are judged by verdict only; 0 fallback draws, effective capabilities apple9, 0 validation lines |
| 20 | F15 + F16 | temporal clips | `uv run … python -I tools/f16_clip_check.py --run --group control …` then `--run` / `--evaluate` for the groups `blend` (20b: the blended-pane clip), `glass` (26b: the raster-glass half of the orbit clip, directive S11), `particles` (35b: emitter under a moving light) and `decal` (42); `tools/f15_clip_check.py` transmission clip with its converged control rebuilt for this binary | F13.6 thresholds (`tools/f13_f14_check.py:28-29`) on every gated ROI; every control fails (lag of 20b and of 26b's glass clip, re-randomised seed `reseed` of 35b, stale decal of 42); F15 smooth p95 within 0.06, refract-axis control fails |
| 21 | F16 | F16 self-checks | particles: `--debug-particles 8` on the readback rig of 31b and each `--debug-particles-corrupt order`, `seed`, `drop`; decals: `--debug-decals 1` on the rigs of 37 and 41 and `--debug-decals-corrupt mask`; guide capture: `tools/f16_guide_capture_check.sh` (38a) with its pre-pack control; opaque depth copy: `--debug-opaque-depth` and its corruption switch (23b); partial-render cap fixture (12); 44a: `tools/f15_transport_check.py masked` (RT and CSM arms, cache / indexed / mirrored / Apple9 arms) and `tools/f15_glass_receiver_check.py` case `cache@csm` with `cachebefore@csm`; 44b: the support-table doctest (in row 2) and `rg -n "124-byte" shaders src` empty | every check exit 0; every corruption exits 1 / fails as its ticket states |
| 22 | F15 + F16 | validation layers | every F16 rig once with `MTL_DEBUG_LAYER=1` (and `MTL_SHADER_VALIDATION=1` where no RT kernel runs, as F15 `a9_sync` did) | 0 messages beyond the known notices |
| 23 | F15 + F16 | allocations and leaks | `gpu_allocations == 0` in every report of rows 8–21; `leaks --atExit -- B/phosphor <one OIT rig command of 09b>` and `<decal-footprint command of 38b1>` | 0; no leak |
| 24 | F15 + F16 | D2 band and costs | ticket 45 (`tools/f16_band.py` with its defaults, `tools/f16_costs.py`) in quiet-gated windows | Sponza D2: median of the five per-replica GPU p95 deltas <= 0.10 ms against 06750122, absolute GPU p95 <= 16.67 ms, 0 allocations; every row of decision 13 within its budget; window not disturbed (a disturbed window is void and re-run) |
| 25 | F15 + F16 | archive | `tools/f16_archive_metrics.py` on the script, the native archive and the floor archive | <= 2876 descriptors; last slice offset < 3.8e9 B |
| 26 | F15 | archive build time (the F15 row, `docs/F15_HANDOFF.md:304`; directive R25, review round 2 m13) | `python3 -I tools/archive_build_time.py --build-dir B --runs 3` and the same with `--script` = the pipelines script of 06750122 (`git show 06750122:shaders/pipelines.mtl4-json`), both outside any timing window | reported, never gated by F16: the F15.2 budget status is reported as F15 left it ("not demonstrably met", owner decision, `docs/F15_HANDOFF.md:224-225`), with the F16 growth (final script vs 06750122 script, median of 3) next to it |

Battery rules: one GPU process at a time under `/tmp/phosphor-gpu-verification.lock`; every capture with `--pipeline-sync` except the
hitch and activation runs (decision 11); timing rows never share a window with a build, an archive translation or a reference render
(no Mitsuba running); `python3 tools/battery_pause.py --rest 300 --low 40 --high 60` between rows 8, 9, 12, 17, 18, 19, 20 and 24; a row
that fails intermittently is reproduced and explained before it counts (rule 1). Anything that changes the binary after the battery
gets the F15 treatment (`docs/F15_HANDOFF.md:321-352`): the new hash is named and a targeted re-verification table states what was and
was not re-run.

## Residue audit (rule 1), each line with its evidence or reported partial and left unticked
1. `docs/ROADMAP.md:718-721` read literally: F16.1 "OIT on-tile con imageblock + raster order group"; F16.2 "vetro e liquidi con
   rifrazione approssimata e assorbimento"; F16.3 "simulazione in compute, rendering con mesh shader, collisione con la depth, luce dalla
   radiance cache" (owner item E7: read as the DDGI irradiance field, quoted in the handoff); F16.4 "decal deferred sul visibility buffer".
2. `docs/plans/F16.md:43-81`, every implementation and acceptance word: interpenetrating and reversed order, tile memory, partial
   render, overflow quality; flat and thick glass, missing background, grazing angle (in the rigs of 27, writer finding F-m18..21), no
   illegal feedback; full pool, kill / reuse, pause, seed, no hidden overflow, sim + raster cost, "collisioni depth/capsule" (capsule
   collision is Out of Scope in the spec, `spec.md:560`: quoted as a declared exclusion); decal overlaps, edges, alpha and normal
   blend.
3. The spec: 40 user stories (each mapped to a gate, a test or a declared exclusion), the composition-order contract, every "owner"
   placeholder resolved, "Out of Scope" unchanged.
4. `audit.md`: every item R01–R37 and D01–D07, the disposition of each ("ticket", "owner", "off-topic") matched to a ticket status
   line, an owner answer or an unchanged state, each with the single owner its disposition names (every "ticket" disposition names its
   ticket ids since round 3, directive S13; R03: 43; R06: 20a; R27: 39 with 38c's recorded deviation
   and decision 09's amended sentence; R31: 01a / 45 for descriptors and slice offset, build time quoted as an F15 follow-up by row 26); D04 closed as off-topic with its evidence (the glass walk variant traces a transmitted
   exit shadow ray, `shaders/subsurface_walk.metal:32-35`); D07 carried by 44c; `decisions/00-owner-batch.md` items A–K with the
   recorded answers (21 OUT by B3; 28, 29 IN by C2, C3; 44a/44b/44c IN by J2).
5. Every ticket of the index (01–45 with the split files): status line, every gate box, every "Timebox and fallback" that fired
   (K1–K4), every "Proposed addition" either adopted, rejected or open; 21 recorded as OUT.
6. `rg -n "TODO|FIXME|later|arrives with|until F1[67]" src shaders tools docs/plans/F16.md` and `rg -n "F16" src shaders docs`: each
   hit explained.
7. Thresholds: `THRESHOLDS` of `tools/f16_check.py` equals decision 12 byte for byte, all 39 ids (directive S2: PR-1, DEC-7, DEC-8,
   DEC-9 included; 04 pins the same 39 in its id test); any gate fixed or changed after a measurement is listed with its date and owner
   decision (F15 lesson, audit R34).
8. Declared approximations: every id of 03's support table is in the table, in the report of a scene that uses the feature, and in
   the handoff, word for word; and the spec's ELEVEN (`spec.md:534-553`), each matched to its ids: (1) blending array exact to 4
   fragments, merge beyond, overflow counted; (2) reduced light set, one unfiltered shadow ray, lite rays see glass as opaque; (3) no
   aerial perspective, none inside or above the clouds, MetalFX temporal denoised: reactive 1 and raster transport refused; (4)
   raster-transport model; (5) liquids by one scene-depth lookup; (6) particle collision against the visible depth only, no shadows,
   not in reflections or GI; (7) decals on opaque receivers only, absent at secondary hits; (8) blended surfaces invisible to
   reflection, GI, AO and fog rays, coverage shadows only; (9) legacy forward path: blended opaque, no decals, no particles; (10)
   partial render: no loss observed, flush not reproducible, 4 M transparent triangles per pass; (11) particle lighting isotropic,
   decal normals do not bend DDGI.
9. Hardware (`docs/plans/HARDWARE_VALIDATION.md`): `DEVELOPMENT_ACCEPTED` on the M5 Max for the delivered scope, the forced-Apple9
   path exercised (rows 11, 19), physical Apple9 / T0 `EXTERNAL_VALIDATION_PENDING`; never "M3 verified".

## Handoff (rule 4; `docs/F16_HANDOFF.md`, PR body, final chat message)
Per task ID what was done (tickets and commits); how it was verified (the battery table with numbers and hashes); bugs found, in F16
code and outside it (D01, D02, D03, D07 with their before / after fixtures); deviations from the spec and from `docs/plans/F16.md`
(e.g. the per-triangle plane normal of the overflow fragments, 38c, support id `overflow_fragments_plane_from_triangle_derivatives`);
the images changed under J2 (44a, 44c, directive N5) and the four owner baselines (G1); what is open and why; risks; exact next steps;
the cost table of ticket 45; the limits of the verification itself.

## F16 path matrix (the battery row that exercises each column)
meshlet — 8, 17, 18; indexed overflow — 16; forced Apple9 — 11, 19 (directive N2); `--rt on/off` — 17 (columns C1–C4), 18 (keys of
both kinds); reconstruction and reactive mask — 20 and the keys of ticket 20; MetalFX temporal denoised: excluded (owner B3), the
declared refusal is a key of 20 / 03; fog/atmosphere/clouds — 18 (FOG keys), 24 (D2 has all three on); mirrored instances — 18 (keys of
ticket 19); runtime activation — 6; partial render — 21 (the cap fixture of 12); async-compute and graph-transients — 4 and the F16
keys re-run with each flag by their tickets; split encoding — 4 (regression on the indexed benches; N/A for F16 features, it acts only
on the indexed Forward pass, `src/app/engine.cpp:2475-2476`); scenes without the feature — 4, 7, 8, 9, 24 (0 px, states unchanged, D2
inside the band, no F16 pass in the report).

## Reference
The frozen base of ticket 01b (`build/f16-base`, `build/f16-baseline/*`, the forced-Apple9 baselines) and the references of the
feature tickets; this ticket adds none.

## Gates
- [ ] Rows 1–26 as "expected", on one set of hashes — negative control `battery-self-test` (first step of the script): each comparator
      is shown to detect a difference before it is trusted: `image_diff` on the references of bench 1 against bench 2 must report
      differing pixels, `cmp` on two different exactness PFMs must fail, the state comparison of row 8 with one key's state flipped in a
      copy must report that key, `f16_check.py --expect green` on the red folder of ticket 04 must exit 1, the row-18 completeness assertion fed
      a copy of the green plan with the PYR-1 key removed must fail, the apple9 comparison of row
      11 fed a native capture as the "apple9" side of a preset-dependent scene must report differing pixels. — open at the final battery (attempt 6):
      battery-self-test PASS (step 1.7, every comparator detected its difference), but rows 17, 18, 23 and 24 are not as expected (gate 43 by rule,
      PAR-5 / `oit-quads` / pre-F3 marker runs, 23.1 tool scope, cost row 7 missed, 24.22.a8 VOID); see docs/F16_HANDOFF.md "Closure verification".
- [ ] Identity (spec, decision 12 "Regression"): rows 4, 7, 8, 9, 11 and the C0 column of row 17 at 0 px / 0 ULP / state unchanged;
      the only changed images are the four owner-decided corpus baselines (G1, ticket 43) and the images accepted under J2 that 44a
      and 44c list per fixture (directive N5). — open at the final battery (attempt 6): rows 4 (0 px x4), 7 (5 / 5 PFMs identical), 8, 9 and 11
      PASS (rows 7-11 attempt 5, carried); row 17's C0 column and the corpus keep unattributed C1-BLEND pixels (566 / 19 / 612 px, D13) and the
      Thinwall 299 px accepted under D13; G1 baselines not frozen.
- [x] Row 24: Sponza D2 median of the five per-replica GPU p95 deltas <= 0.10 ms against 06750122, absolute <= 16.67 ms, 0
      allocations, window not disturbed — negative control: the known-cost arm of 01 in the same window must be reported outside.
      Final battery (attempt 6, window 3, `build/f16-final-a6/costs/row1`): +0.008 ms (replicas -0.036 / +0.046 / +0.008 / +0.008 / +0.053),
      absolute 14.951 ms base / 14.963 ms final, 0 allocations, not disturbed (load max 1.57); known cost +0.298 ms, outside the band.
- [x] Residue audit items 1–9 written in the handoff with evidence per line; no roadmap box ticked for an ID that has a partial line —
      negative control: a second reader (a read-only review agent) is given the audit and one randomly chosen ticket and must find its
      status line consistent with the audit; a mismatch reopens the audit.
      Final battery (2026-12-06): no F16 roadmap box ticked; second reader (read-only agent) given the handoff and the randomly drawn ticket 44c
      (`secrets.choice` over 67 tickets): CONSISTENT (every cited number, step id and box checked against steps.txt / logs); its one rationale
      remark (the carry argument for scripts without `--pipeline-sync`) was folded into the handoff.

## Feasibility
Every row is an existing tool or a tool delivered by a ticket (01a, 04, 38a, 38c, 43, 44c, 45); the F15 part took about 6 h of GPU
(08:14–14:17, `docs/F15_HANDOFF.md:277-281`), the F16 rows (f16_check native and apple9, clips, corpus columns, overflow and self-checks,
costs) about 3 h more.

## Identity
As the gate above; exact resolve module for scenes with material features, fast otherwise (F15 rule, audit R30).

## Determinism
Every image row is bit-reproducible (the battery re-captures three keys twice: one OIT key of 09b, the particle image key of 33b, the
DEC-1 unlit pair of 38b1); timing rows are declared statistical.

## Cost
About 9–10 h of GPU with battery rests over two days; no engine change. Row 24 is the D2 band of record for the phase.

## Commands
`zsh tools/f16_battery.sh build/f16-final` (resumable per row with `--from N`; prints the table above with exit codes; about 9 h with
rests, 30–40 % battery per block: never start a block below 40 %); rows 24 and 25 are launched separately inside a quiet gate
(`python3 -I tools/f16_band.py run …`, `python3 -I tools/f16_costs.py run …`, `python3 -I tools/f16_archive_metrics.py …`, ticket 45),
row 26 outside every timing window (CPU only);
document checks: `git diff --check`, links and ticket IDs (`docs/plans/METHOD.md`, "Soli piani/documenti").

## Timebox and fallback
Two working days for one battery and its record. A failing row is not waived: it is fixed in its ticket and the battery is re-run on
the new hashes (one complete battery of record), or the row is reported open with the owner's decision. No fallback for the audit.

## Out of this ticket
Merging (owner's word only; no auto-merge), F16.5, F17, the F15 follow-ups (`docs/F15_HANDOFF.md:354-359`), physical Apple9 / T0
certification.

## Proposed additions (for the planner)
- The keys re-captured twice for reproducibility (row "Determinism") are chosen here.
- A rule for the review of the audit by a second reader (the negative control of the last gate) is new; F15 did it informally
  ("three read-only audits", `.scratch/f15/issues/24-phase-closure.md:53`).

## Round 1 changes
- N18 / M11: the battery reproduces every row of the F15 closure verification (`docs/F15_HANDOFF.md:284-305`): forced-Apple9 six
  scenarios WITH `--pipeline-sync` (row 11), runtime JIT and XPC N=2 / N=4 (row 6), the round-2/3 fixture scripts (row 12), chess rigs,
  O7, validation and the king / queen bound (row 13), spot falloff (row 14), F15.2 permutation equivalence (row 15), subsurface overflow
  (row 16), transmission clip (row 20); and adds every F16 runner (f16_check native and apple9, clip tool, corpus, decal / D07 overflow
  checks, activation checks, costs) and the decal, particle, guide-capture, depth-copy and 44 self-checks (row 21).
- N2 / M11: forced Apple9 compared against 01b's forced-Apple9 baselines (row 11) and, for F16 keys, by verdict with 0 px only on
  preset-free signals (row 19); the old "0 px against native for every key" row (which failed by construction for fog / DDGI / ReSTIR
  / denoise keys) is removed.
- B3 / A1: row 24 is the 5-replica band ("median of the five per-replica GPU p95 deltas").
- M12: the residue audit covers R01–R37 and D01–D07 (D04 closed off-topic with `shaders/subsurface_walk.metal:32-35`, D07 by 44c) and
  the spec's eleven approximations; 21 recorded OUT (B3), 29 and 44a/44b/44c IN.
- m12: `visual_check` also with `--debug-split-encoding` (row 4).
- m21 and stale findings removed: capsule collision is Out of Scope in the spec, the grazing-angle case is in 27's rigs, the spike
  records exist (writer findings F-B2, F-m18..21); the owner-conditional wording is gone (all answers recorded).
- Identity gate: the images accepted under J2 come from 44a / 44c's per-fixture lists (N5), not a single "declared CSM image".
- Status: two agent-days declared (checklist item 1); Blocked by lists the split ticket files.

## Round 2 changes
- Review round 2 M6 / directives R2, R25: row 18 asserts, id by id, that all 35 decision-12 ids (PYR-1, RAS-6, PAR-6, PAR-7 included)
  have a green gated key with a failing control in the runner; PYR-1 is a runner key with the `box` control; the battery self-test
  shows the assertion can fail.
- Review round 2 m13 / directive R25: the F15 "archive build time" row is kept as row 26 (reported, budget status as F15 left it, F16
  growth next to it; `tools/archive_build_time.py`).
- Review round 2 m11 / R27: row 2 names the Python tests that each ticket registers in ctest.
- Review round 2 m19: `docs/RENDERING_F7_F8.md:47` (R06) is edited by 20a only; this ticket verifies it. R03's single owner is 43.
- Directive R15 / R26: row 6 runs 04's generic activation script on the R15 toggle rigs. Split names (01a, 01b, 13a, 13b, 20a, 20b,
  33b) used in Blocked by, rows 16 and Determinism.

## Round 3 changes
- Review round 3 M1 / directive S2: row 18 and audit item 7 count the 39 decision-12 ids (PR-1 → 12, DEC-7 → 40, DEC-8 and DEC-9 → 41
  added, each with its decision-12 control); row 18 can no longer fail by construction against the frozen decision.
- Review round 3 M2 / directive S3: row 16 evaluates DEC-6 through the runner keys `dec-overflow`, `dec-overflow-textured`,
  `dec-overflow-normal` (04's `script` keys, parameter `/rig=`; backend: 38c's `tools/f16_decal_overflow_check.sh`) and DEC-7's overflow arm through `dec-emission-overflow`.
- Review round 3 m5 / directive S13: row 2 lists every Python test an F16 ticket creates (01a ×2, 04 ×3, 05, 25, 33a, 38b1, 38c, 43,
  45); `ctest -N` must list each.
- Review round 3 m14 / directive S13: audit item 4 reads the ticket ids now named in every "ticket" disposition of `audit.md`.
- Directive S14: the two-day size is argued in the Status line with the split point 46a / 46b named.
- Lane 23–35 (round 3): the new ticket 26b is in the Blocked-by line; row 20 runs the clip groups `blend` (20b), `glass` (26b),
  `particles` (35b) and `decal` (42).
- Checklist re-run: (5)/(7) row 18 reachable (39 ids, each with a key and a control); (11) commands unchanged; (13) Blocked by every
  other ticket of the index (21 excluded), unchanged.
