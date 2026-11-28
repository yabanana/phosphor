# Report 35a (engine side of particle lighting)

Status: written (ready script GREEN at 14aab1a49d). Nothing verified on a device.

## Commits
- ab4759e8 step 1 red: tests/test_particle_light.cpp complete, tests/f16/35a.cmake (target_sources only), inert stubs of the three headers, `TransparencyDrawRefs::particleLit`, rig declarations + `LitLateFrame` + stub definitions, item 13's G2 fix (hunks at base 537-541, 642-650 and the two helper insertions). `--red` recorded: "1 failing tests" (the phosphor_tests binary).
- 8fdd2685 step 2: real headers (items 1-3), item 11 (rigs, `material_validation.cpp` hook), item 6 read of the lit records. L, G, D, R green; regression filter green.
- 4cd33f58 step 3: shaders (items 4, 5), host (7, 8, 9, 10), item 12 add_test blocks, item 13 line-1041 hunk. P1-P5 green.
- 14aab1a4 tidy-only fix: two adjacent string literals in test_particle_light.cpp (bugprone-suspicious-missing-comma) joined into single literals; needle text unchanged.

## Red failures
I did not read the red run's failure messages (the ready script printed only "recorded 1 failing tests at ab4759e80e"); no count or three messages to quote. The stubs make L1-L4, G1/G2 (35a), R1-R5 and P1-P5 fail by construction.

## Green counts
`F16 35a *` plus the regression filters (33b, 33a, 32, 31a, 31b, 34, F31a, 22, 09b, 13b, 14, 15a, 15b, 20a) all exit 0 (quiet mode, no counts printed). ctest: f16_35a_msl_particles_light, f16_33b_msl_particles_raster, f16_33a_msl, particle_resim_cli_lit_sun / _lit_gi / _image_* pass. `--target phosphor` (app + metallib) builds. Ready script: lint, tidy, build, ctest release, ctest asan, shaders syntax check: GREEN.

## Numbers
Deleted lines (gate 35A-DELETED-LINES, numstat against dfe8b796): particles_raster.metal 5, particle_passes.cpp 2, particle_validation.cpp 2, test_particle_raster.cpp 13, all other listed files 0. Matches the brief's 5 / 2 / 2 / 13. Threadgroup 64, resim totals (24 at step 120, 12 at step 256) and frames matched the brief.

## Deviations
- Step 0: the pre-existing `build/f16-writer/tests/phosphor_tests` binary was stale (built before 15a2's sources); the first baseline run failed `F16 15a P6` on it. After `f16_build.sh f16-writer --target phosphor_tests` the baseline filter was green. Not a base defect.
- `particle_resim_cli` target had to be built separately before the two `particle_resim_cli_lit_*` ctests passed (the stale binary failed them first).
- Tidy-only commit 14aab1a4 (see above); the ready script was therefore run three times in total (red, RED at tidy, GREEN), per T1's exception.
- Test file text of item 14 was written by me from the brief's case list; `litCommand` builds the R5 command lines (`--gi-grid 8x4x8` etc. accepted by the launcher as written).
- Rule breaches (read-only, no effect): one `cd /dev/null 2>&1; rg ...` command and one `cat ... 2>/dev/null` command (a redirection and a `cd`) while looking up API names / waiting. Also read the ready-script log once while it ran.

## Not sure of
- tests/test_particle_light.cpp: G2 (d) pin and P3 `ready()` head `[[nodiscard]]boolready()const{` matched the code (cases green).
- src/platform/metal/particle_passes.cpp `encodeLight`, `activateLighting`: unexecuted on a device (see below).

## Frozen for 35a1 / 35b (as implemented)
- Rigs: `particles-lit-sun` (24 at step 120; box x in [-1.75,-0.25], y [2.4,2.6], z [-1.5,1.5]; sun travel direction normalize(0.2,-1,0.1), colour 1, intensity 10; floor 20x20 m at y=0; camera (0,3.5,5)->(0,1,0)), `particles-lit-sun/late=1` (emitter at frame 60, `LitLateFrame`), `particles-lit-gi` (12 at step 256; walls x in [-1.85,-1.75] and [1.75,1.85], y [1.2,2.4], z [-1.2,1.2], base colour 1; environment 0.5; camera (0,1.8,3)->(0,1.8,0)), `particles-budget/lit=1` (refused with bg=1). `ParticleValidation::litScenarios()`, `environmentRadiance`, `LitLateFrame`, `ParticleRigSpec::litSun/litGi/environment`. `particle_resim_cli --scenario <name> --steps N` accepts them.
- Dumps (`--debug-particles N --debug-particles-dump DIR`): `pool-<F>.bin/.json`, `order-<F>.bin` unchanged; lit run: params_words 24-26 sunDirection (unit, towards the sun), 28-30 sunIrradiance, 32-34 environment, word 39 bit 4 (SUN_RT) when particle_light_rt served, bit 8 (GI) with a GI mode; unlit run those words 0. `lit-<F>.bin` = 16 * min(alive, capacity) bytes, record i = pool record i: light[3] float32, sunVisibility float32; unlit-emitter particle has the zero record; file only with a lit emitter and a lit-allocated module.
- Pipelines: compute labels `particle_light`, `particle_light_rt` (RT one linked `rt_alpha_lite`, never archived).
- Graph: pass `Particle lighting` exists exactly while a lit emitter exists and the particle passes are present.
- Commands: R5 forms as in `litCommand` of tests/test_particle_light.cpp; the furnace without `--lighting-denoise custom` is refused.
- No option, report field or log line was added.

## Needs the GPU (item 15)
Every ticket gate: PAR-5 (a) on lit records and (b) on the composite, both fixtures, with the `lit-forced-unlit` control; furnace pre-check and wall capture; path matrix (overflow, Apple9, `@rt-off`, atmosphere, clouds, late key, async, transients); that `particle_light` / `particle_light_rt` compile on device (RT links `rt_alpha_lite`) and allow 64 threads per threadgroup (`kernelState` throws otherwise); `giIrradiance` with `currentAtlas = true` returning the furnace field; RtConsumer per-slot IFT creation and allocation timing (R15); the Dispatch -> Object|Mesh barrier; identity runs (0 ULP / 0 px) and unchanged PIPELINES / graph dumps of unlit scenes; validation messages; archive (W10-R5, R27); cost.

## Ready-script output
```
f16_ticket_ready: 00:50:04 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 00:50:06 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 00:50:20 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 00:50:22 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 00:50:35 ctest release
f16_ticket_ready: 00:54:41 ctest asan
f16_ticket_ready: 01:00:08 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 35a: GREEN at 14aab1a49d
```
Timebox: no condition fired (T1 not reached: the one RED was tidy-only, fixed, third run green).
