# 35a1 report (runner side of ticket 35a)

Status: written (ready script GREEN at 6a84a04f10). No GPU process was run; the backend, the wrapper and the keys were never run on a real build.

## Steps and commits
- Step 0: 35a merge d2832b13 in the base; rig names found in particle_validation.cpp, `writeParticleLitDump` / `lit-` in particle_passes.cpp:659-660; `pending:PAR-5:35a` only in 04.py; no 35a.py. 35a-report.md "Frozen for 35a1 / 35b" matches the brief's "Frozen by brief 35a" (rigs, dump words 24-26 / 28-30 / 32-34 / flags 4 and 8, lit-<F>.bin, commands, labels).
- Step 1 (red) 191e1dfc: key module, light-check tests, reference test classes, stub backend, wrapper, tests/f16/35a1.cmake.
- Step 2 558c77ab: the reference (item 2).
- Step 3 6a84a04f: the backend (item 3).
- Step 4: this report (committed after the green ready run).

## Red failures (ready --red recorded 2 failing tests at 191e1dfc94)
- f16_particles_reference_python: 89 tests, 50 errors. Messages: `AttributeError: module 'f16_particles_reference' has no attribute 'light_model'`; `... no attribute 'par5_lit_judge'`; `... no attribute 'furnace_precheck'` (also input_problems, fixture_inputs, read_lit, axis_mean, ...).
- f16_particle_light_check_python: 46 tests, 41 errors. Messages: `AttributeError: module 'f16_particle_light_check' has no attribute 'lit_command'`; `... no attribute 'late_command'`; `... no attribute 'ROW_BUDGET_SECONDS'`.
- Source: build/f16-ready/ctest-release.log.

## Green counts
- test_f16_particle_light_check.py: 46 tests OK. test_f16_particles_reference.py: 83 tests run by hand, all pass except the pre-existing `Exported` class, which needs F16_33A_TESTS_BINARY from ctest (it passes under ctest). `ctest -R 'f16_.*python|f16_keys'`: 44 tests passed. Full ready script: GREEN.

## Numbers the tests printed
None beyond pass/fail (no GPU).

## Resolutions
R1-R17 followed. Notes on choices the brief left open:
- `par5_lit_judge` returns `particles` = all particles, plus an extra key `judged` (non-edge count).
- `render` adds `excluded_particles` / `excluded_pixels` to the summary only when `exclude` is given (so base outputs are unchanged). `screen` gained an optional `light` argument (needed because it called `look(dump)`); `look` / `render` / `screen` edits are delimited `# ticket 35a (brief 35a1)`.
- Late row: the `--debug-particles 1` run is checked with a late-specific rule (every check line PASS, last check at frame 119, one summary `checks N | failures 0 | PASS` with N = number of lines, report particles.checks == N), since 33b's one-check rule does not apply. The first lit frame is the first `dump/pool-<F>.json` with alive > 0; its records go through `lit_acceptance` and `par5_lit_judge` (a miss fails the gate); a missing `lit-<F>.bin` for that frame fails the gate (not invalid).
- A failed furnace pre-check is appended to the reason text of both failed and met runs (R7); a met run with a failed pre-check still exits 0.
- A control run still computes the acceptance but the verdict uses only the two judges. Void ROI in the control is invalid (as in the image backend).
- `sun-clouds`: `particles.effective` not true is an invalid run; non-finite records fail the gate (exit 1); `summary.facts.published` lists engine.pfm.

## Deviations
None from the allow list; only the seven allowed files plus this report changed. Nothing weakened or skipped. No rule broken that I know of. (The wrapper file is written non-executable by the Write tool, as the Wrapper test requires.)

## Not sure about
- tools/f16_particle_light_check.py: the engine's real log shape of a `--debug-particles 1` run (whether warm-up frames print check lines, and the summary line count) is assumed from the single-line forms; if the engine prints no `PARTICLES checks N` summary for every-frame runs, `late_particles_problems` will mark the late run invalid (needs the device).
- tools/f16_particles_reference.py `light_model`: edge band uses 8 ring points at 0.05 m; blocked() uses the slab test only (no floor) and refuses a horizon-or-below sun when RT is on (R16).

## Frozen for 35b
- Reference: `look(dump, light=None)`, `screen(dump, camera, light=None)`, `render(dump, camera, background, control=None, light=None, exclude=None)`; `light` is an (n, 3) array, tint colour = colour * (lit ? light : 1) + colour * emissive, opacity unchanged; soft > 0 still refused; `light_model`, `fixture_inputs`, `dump_inputs`, `snapshot_sun`, `par5_lit_judge`, `par5_composite_judge`, `lit_acceptance`, `furnace_precheck`, constants P_SUN_DIRECTION/P_SUN_IRRADIANCE/P_ENVIRONMENT = 24/28/32, LIT_BYTES.
- Subcommands: `render ... --light sun|gi|unlit [--rt on|off] [--inputs fixture|dump] [--exclude-edge]`, `lit-dump DUMP --frame F --light sun|gi [--control lit-forced-unlit]`.
- Backend `tools/f16_particle_light_check.{sh,py}` rigs and commands as in the brief; key module `tools/f16_keys/35a.py` (11 keys); registration tests/f16/35a1.cmake (`f16_particle_light_check_python`).

## Needs the GPU
Every key on the device; the engine's log, report, dump and PFM forms as frozen by 35a; each process under 120 s and each invocation under 270 s (record `process_seconds`, esp. the 256-frame furnace runs); that the open furnace converges to L (pre-check); gate (b) ROI fraction on the real fixtures (dense sheet: read excluded_pixels, tie_pixels, pixels_over_rows first); that the engine's lighting words and the snapshot's first directional light equal the fixture constants within tolerance; the atmosphere sun's elevation (R16); the late row's `gpu_allocations == 0` and the every-frame check-line form.

## Ready-script output
```
f16_ticket_ready: 01:34:15 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 01:34:15 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 01:34:15 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 01:34:15 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 01:34:15 ctest release
f16_ticket_ready: 01:39:01 ctest asan
f16_ticket_ready: 01:44:39 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 35a1: GREEN at 6a84a04f10
```
