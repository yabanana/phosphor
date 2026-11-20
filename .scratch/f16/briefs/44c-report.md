# 44c report

Status: written

## Steps
1. red `ecc7cbbb` "44c: red fixture ...": adds only `tools/f16_overflow_environment_check.sh` (zsh, `zsh -n` clean, executable).
2. fix `9c17850b` "44c: lit overflow fragment passes the declared environment and sun angular radius": `shaders/forward_surface.inc:190`
   `float3(0), 0.0f` -> `float3(lighting.environment[0], lighting.environment[1], lighting.environment[2]), lighting.sunAngularRadius`
   (the resolve's expression; nothing else in the file changed).
3. green: this report commit.

## Ready output (at 9c17850b)
`f16_ticket_ready 44c: GREEN at 9c17850b92` (lint, tidy, build f16-writer and f16-writer-asan, ctest release and asan, shaders).
`syntax check: 50 files, 1 failed (1 known), 5 warnings`

## Build finding (not mine to fix: outside `allow`)
`shaders/forward_surface.inc` is not in `PHOSPHOR_SHADER_HEADERS` (cmake/App.cmake globs only `*.h` and listed `.metal`), so after the edit
`tools/f16_build.sh f16-writer` said "ninja: no work to do" and the metallib stayed stale (the ready run therefore did not compile the
fix). I compiled it with `tools/f16_build.sh f16-writer --target phosphor_shaders --clean-first`: 53 steps, material_passes.metal
(which includes forward.metal and the .inc) and material_passes_exact.metal recompiled, `Linking phosphor.metallib` OK, no `error:` in
the log, only the 5 existing warnings. build/f16-writer/shaders/phosphor.metallib is now fresh (15:21). Opus: any later build of the fix
(`build/f16-reference`, `build/release`) needs a clean shader rebuild for the same reason, or the fixture will falsely stay FAIL; a
one-line addition of `shaders/*.inc` to the header glob would remove the trap (suggest as a separate change).

## Script contract as implemented
`tools/f16_overflow_environment_check.sh BINARY OUTDIR [SCENARIO]` (default `roughness-extremes`); `EXTRA_ARGS` word-split, appended to both
runs; OUTDIR created. Flags = those of `f15_subsurface_overflow_check.sh:12` + `--pipeline-sync`; overflow-only array named `OVF`
(`--debug-meshlets 1 --debug-meshlets-corrupt count`). Metallib: none passed; the app resolves `shaders/phosphor.metallib` beside BINARY.
Runs: `normal` (must exit 0), `overflow` (exit 0 or 1 by design); logs and PFMs in OUTDIR (`normal|overflow.log|.pfm`).
fallbackDraws = the last `M` of `fallbacks N (draws M)` in each log (`sed -nE`). Means via `uv run --offline ... numpy` (copied from the
F15 script): frame mean and covered mean (covered = any channel of either capture > 0.01); verdict computed on the unrounded values.
Output: only the last line, `f16_overflow_environment_check: PASS|FAIL frame_mean=%.6f covered_mean=%.6f draws=N,M`;
exit 0 PASS, 1 FAIL (mean > 2e-3 or any draws != 0), 2 usage/missing binary/mkdir failure/another phosphor running (deviation: the
F15 scripts use 3 there; the contract has no 3), 4 crash (`f16_overflow_environment_check: CRASH <normal|overflow|compare> exit <code>`:
bad exit, missing PFM or PIPELINES line, failed compare). Engine log lines are never echoed.

## Deviations
- Exit 2 for "another phosphor running" (contract lists 0/1/2/4 only).
- `--clean-first` shader build described above (needed to compile the MSL at all).

## For Opus (GPU, not run by me)
Red: `zsh tools/f16_overflow_environment_check.sh build/f16-base/phosphor build/f16-defects/d07-base` must print FAIL with covered_mean
>= 0.002, draws=0,0 (exit 1); same on a build of ecc7cbbb (needs its own shader build; the script alone is the only change there).
Green: build of 9c17850b with a forced shader rebuild, then PASS (exit 0). Then the brief's Opus procedure: the four F13/F15 overflow
scripts before and after, `roughness-extremes-sun` (reported), EXTRA_ARGS arms (`--force-family apple9`, `--debug-async-compute`,
`--debug-graph-transients`, `--rt on --shadows rt --lighting restir`), archive_check, D2 band, the three gates 44c-FIXTURE /
VISUAL-IDENTITY / EXACT-IDENTITY.
Not verified: the script itself never ran (numpy step, log parsing of a real run, zsh `$(...)` heredoc beyond `zsh -n`); the fix has
no GPU evidence.
