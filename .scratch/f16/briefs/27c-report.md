# Brief 27c report (27b correctness fixes, engine side: the particle draw rebinds the surface draws' opaque depth copy in a routed-volume frame, the band blend's NaN guard)

Status: written. The ready script is GREEN at b30e24758f (scope, tests "no weakening markers", lint, tidy, build x2, ctest release 170/170 and asan 1/1, shaders `tools/syntax_check_macos.sh`, hygiene; 724.4 s, first full run, no tidy finding). Base 38f5dcb2f0 (slot B, branch `f16/27c`; 27b merged at 8c218ba2, 35b at fefca4f9). The followed brief is `/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/.scratch/f16/briefs/27c.md` (the slot has no copy). Nothing was run on a GPU.

## Step 0 (no commit)
- `git log --oneline -1 --grep '^27b: merge'` prints `8c218ba2 27b: merge raster transport foreground test and off-screen fallback, engine side (written, not verified)`; `merge-base --is-ancestor 8c218ba2 HEAD` exited 0 (no output, no error).
- `rg -n 'surfaceDepthTexture_'` over `src` and `tests` found nothing (27c not merged).
- `git log --oneline 83f96eb2..HEAD -- <the six allow files>` printed nothing: no 28 commit at my base (28 is NOT merged at this base), no other commit.
- Anchors, each exactly one line, at the brief's numbers, no drift: H1 `transparency_passes.h:341` (`depthCopyRef_`, the last member, `};` `:342`), H2 `transparency_passes_raster.cpp:64`, H3 old line `transparency_passes_particles.cpp:72`, E1 a `shaders/raster_transport.h:63`, E1 b `:75`.
- T2 lines at exactly their entries' numbers: `if(w<=0.0f)returnfallback;` in `tests/test_raster_transport_volume.cpp` at 363 and 377 only; in `tests/test_raster_transport_foreground.cpp` at 633 and 661 only; `indexedTable_->setTexture(texture->gpuResourceID(),TF_TEX_OPAQUE_DEPTH);";` at 757 only; `wc -l` of the foreground test prints 842.
- Baseline: `phosphor_tests` rebuilt in the slot at the base (exit 0), then `-tc="F16 12 *,F16 13b*,F16 15a*,F16 15b*,F16 16*,F16 17*,F16 20a*,F16 26*,F16 27 *,F16 27b*,F16 33b*,F16 34*,F16 35a*,F16 35b*"` (one string): 218 cases, 78014 assertions, all passed (exit 0).

## Steps and commits
- Step 1 red: ae7c484b (T1: the two `F16 27c *` cases appended to `tests/test_raster_transport_foreground.cpp`, +96 lines, no existing line changed). Built `phosphor_tests` (exit 0), `-tc="F16 27c*"` before the commit: 2 cases, both failing, 26 assertions, 10 passed, 16 failed. `python3 -I tools/f16_ticket_ready.py 27c --repo <slot> --red` recorded "1 failing tests at ae7c484b30" (`build/f16-ready/red-27c.json`: failing = `phosphor_tests`).
- Step 2 code and T2: b30e2475 (H1, H2, H3, E1 a, E1 b, T2 a-e; 6 files, +16 -8). Built `phosphor_tests` (exit 0). `-tc="F16 27c*"`: 2 cases, 26 assertions, all passed. The regression filter above: 218 cases, 78014 assertions, all passed (same numbers as the baseline). `ctest -R 'f16_27_msl_volume|f16_27b_msl_foreground|f16_14a_msl_transparency_lit|f16_14b_msl_transparency_lit_vc|f16_15a_msl_transparency_lit_rt|f16_15b_msl_transparency_lit_csm|f16_33b_msl_particles_raster'`: 7/7 passed. `f16_build.sh f16-writer --target phosphor`: exit 0; the four lit metal modules and the hot-reload probes recompiled; the log holds 115 `warning:` lines, all in other headers (e.g. `shaders/atmosphere_common.h`, `shaders/texture_transform_core.h`), none in a touched file (`rg` of the log for a warning or error naming `raster_transport`, `transparency_passes` or `transparency_lit` prints nothing).
- Step 3: ready run GREEN at b30e24758f; this report is the last commit.

## Red failures (the `--red` run, ae7c484b30)
`build/f16-ready/ctest-release.log` of the red run: `[doctest] test cases: 1897 | 1895 passed | 2 failed`, `assertions: 19309358 | 19309342 passed | 16 failed`. The two failing cases are exactly `F16 27c P1: the particle draw rebinds the surface draws' depth copy in a frame whose routed volume reads it` and `F16 27c P2: the band blend of rasterTransportVolume returns the fallback for a NaN weight`; no other case failed. Three messages:
- `tests/test_raster_transport_foreground.cpp:896: ERROR: CHECK( particleDepth27cOk(raster, particles, passes, header) ) is NOT correct!  values: CHECK( false )` (P1: no cache, no rule, no member)
- `tests/test_raster_transport_foreground.cpp:931: ERROR: CHECK( guardOk(code) ) is NOT correct!  values: CHECK( false )` (P2: the body holds `if(w<=0.0f)`)
- `tests/test_raster_transport_foreground.cpp:160: FATAL ERROR: REQUIRE( countOf(code, from) == 1 ) is NOT correct!  values: REQUIRE( 0 == 1 )` (the `damage` REQUIRE of a canary whose from-text does not exist yet; it appears 5 times in P1 and 2 times in P2, each followed by `... THREW exception: "unknown exception"` of its enclosing CHECK_FALSE)

## Green counts
`F16 27c*` 2 cases / 26 assertions; regression filter 218 / 78014 (baseline 218 / 78014); named ctests 7/7; ready run: ctest release 170 / 170, ctest asan 1 / 1.

## Deleted lines (`git diff --numstat 38f5dcb2f0`, gate 27C-DELETED-LINES, file order of the gate; I did not run the gate commands themselves)
transparency_passes.h 0 (added 1), transparency_passes_raster.cpp 0 (1), transparency_passes_particles.cpp 1 (7), raster_transport.h 2 (2), test_raster_transport_foreground.cpp 3 (99), test_raster_transport_volume.cpp 2 (2): equal to the expected 0, 0, 1, 2, 3, 2. `git diff --check 38f5dcb2f0` prints nothing. `git status --short` after the ready run: clean.

## Deviations
- None in the code: H1, H2, H3, E1 a, E1 b, T1 and T2 a-e were applied as typed (the H3 comment is the brief's four lines verbatim).
- T2 edits: after T1's append the needle `if(w<=0.0f)returnfallback;` is no longer unique in `tests/test_raster_transport_foreground.cpp` (the P2 canary on the appended text spells it as its to-text), so the Edits for T2 c and d carried the text around the changed part (`rasterTransportEdgeWeight(uv.x,uv.y,clipW);` before it, `const std::string noFallback = damage(code, ` before it); only the prescribed text changed on each line (numstat 3 deleted lines in that file, `diff --check` clean). In the volume file the same long form was used for T2 a.
- I ran a baseline run before step 1 (the brief's step 0 has none; the task message asked for it): it costs one extra `phosphor_tests` build at the base.
- In the red run, a canary's `damage` REQUIRE does not abort the whole case as the brief's text says ("its first `damage` aborts"): the REQUIRE throws inside the enclosing `CHECK_FALSE(...)`, which doctest reports as `THREW exception` and the case continues with the next check, hence 16 failed assertions over the 2 cases (P1 6 failed checks beside 5 REQUIRE reports, P2 3 beside 2; the doctest count is 16). Both cases are red for the reasons T1 states.

## Rule breaches
None known. No GPU process, no `MTL_*`, no push / fetch / pull / `gh`, no `cd`, no heredoc, no redirection, no pipe, no `cp` / `mv` / `rm`, no `sed -i`, no amend, no subagent, no Artifact tool, no gate command of the brief. I made no tool call while a background command ran. I read output files only after the background command had finished.

## Not sure of
- `src/platform/metal/transparency_passes_particles.cpp:76-78` and `src/platform/metal/transparency_passes_raster.cpp:65` compile, pass their pins and the tidy gate of the ready script; never run on a device.
- R7 (the compare under the lit modules' fast maths) and the IR identity (27C-BLEND-IR) were not checked by me: I ran no gate and no IR compile; the ready script's shader step is the syntax check of `tools/syntax_check_macos.sh`.
- The log of the app build holds 115 pre-existing `-Wunused-function` style warnings of other headers; I did not check them against the base build.

## Frozen for 27b1, 28 and 29 (as implemented at b30e2475)
- `src/platform/metal/transparency_passes.h:342` (the LAST member, after `depthCopyRef_` `:341`, before `};`): `    mutable MTL::Texture*              surfaceDepthTexture_ = nullptr; // F16 ticket 27c: what bindDepthCopy bound at TF_TEX_OPAQUE_DEPTH last`. It is written once, by `bindDepthCopy`, as its last statement (`transparency_passes_raster.cpp:65`, `    surfaceDepthTexture_ = texture; // F16 ticket 27c: the particle draw rebinds it in a frame whose routed volume fragments read it`, after the `rasterTable_` and `indexedTable_` `setTexture` calls) and read once, by `encodeParticleDraw` (`transparency_passes_particles.cpp:76-78`). It is never reset (a stale value is never dereferenced: `surfaceReadsDepth` contains `drawEncoded()`, and `encodeRaster` calls `bindDepthCopy` before `encodeParticleDraw`).
- The particle draw's slot 8 (`TF_TEX_OPAQUE_DEPTH` of `rasterTable_`): `softDepth` = `particleDepth_` if non-null (the soft copy of this graph, first), else `surfaceDepthTexture_` while `surfaceReadsDepth` = `drawEncoded() && transparencyNeedsDepthCopy(listBits_, rasterVolumeRequested())`, else `particleDepthStandIn_` (35b's 1 x 1 R32Float stand-in). Exactly:
  `    const bool surfaceReadsDepth = drawEncoded() && transparencyNeedsDepthCopy(listBits_, rasterVolumeRequested());`
  `    MTL::Texture* const softDepth =`
  `        particleDepth_ != nullptr ? particleDepth_ : (surfaceReadsDepth ? surfaceDepthTexture_ : particleDepthStandIn_);`
  The null check, the `TF_FOG_*` lines and `rasterTable_->setTexture(softDepth->gpuResourceID(), TF_TEX_OPAQUE_DEPTH);` are unchanged. A later ticket whose surface fragments read `TF_TEX_OPAQUE_DEPTH` in a frame where `surfaceReadsDepth` is false must widen the predicate (28: a routed liquid counts in `rasterVolumeInstances()`, so its frames satisfy it; 29: dispersive fragments are routed volumes too). `indexedTable_` is unchanged in every frame.
- `shaders/raster_transport.h`: the comment `:63` reads `// texel read, no sample; F16 ticket 27c: a NaN w too, NaN-safe form), w = 1 deeper than the 0.05 band (the sample exactly), a linear blend inside the band.`; the guard `:75`, the statement alone on its line: `    if (!(w > 0.0f)) return fallback;` (27b's frozen "`w <= 0` returns `fallback`" is now "not above 0, NaN included"). The file stays 78 lines; nothing else changed. Pin needles (whitespace-free `codeOf` text): `if(!(w>0.0f))returnfallback;constfloat3sampled=` (T2 b in `tests/test_raster_transport_volume.cpp:377` and T2 d in `tests/test_raster_transport_foreground.cpp:661`, each the `damage` from-text, unique beside 29's own guard which is followed by `constfloatiorR`), `constfloatw=rasterTransportEdgeWeight(uv.x,uv.y,clipW);if(!(w>0.0f))returnfallback;constfloat3sampled=` (T1 P2, counted once inside `rasterTransportVolume`'s body), and the absence of `if(w<=0.0f)` over the whole file (P2). The expected-body literals `tests/test_raster_transport_volume.cpp:363` and `tests/test_raster_transport_foreground.cpp:633` carry the new guard; `:757` ends with `surfaceDepthTexture_=texture;`.
- Tests: `F16 27c P1` and `F16 27c P2` are the last two cases of `tests/test_raster_transport_foreground.cpp` (registered by `tests/f16/27b.cmake`); the appended block starts at the line `// ===== F16 ticket 27c (brief 27c): ...` after the `}` of 27b P5 (the file's old line 842), so 28's T3 `:672` and 29's sentinel keep their numbers. No option, report field, capture signal, log line, GPU struct, slot, pipeline, pass, graph key or allocation was added.

## What needs the GPU (not checked; copied from the brief)
Validation (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`) of the particle draw with the copy bound at slot 8 in a routed-volume frame without a soft emitter, and RAS-1 on that frame's volume pixels (27b1's combined rig); the Metal 4 argument-table capture semantics (27c removes slot 8's dependence on them, not the dependence of 33b's slots 6-10, R6); the 0-ULP identity of every class against `f16-battery/pre-27c` (the particle image in case (v), the routed rigs of class (c) with the changed compare, 35b's `particles-soft`); whether the GPU compiler keeps the NaN distinction of E1 b under the lit modules' fast maths (R7); the lit raster pipelines' creation and metal-tt (W10-R5). The orchestrator's CPU gates (27C-PINS-BITE, -SHADER-FILES, -INCLUDERS, -BLEND-IR, -DELETED-LINES, -UNCHANGED) were not run by me.

## Ready-script output
Red run (at ae7c484b30):
```
f16_ticket_ready: 03:52:10 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 03:52:28 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 03:52:56 ctest release
f16_ticket_ready: 03:57:39 ctest asan
f16_ticket_ready --red: recorded 1 failing tests at ae7c484b30
```
Green run (at b30e24758f):
```
f16_ticket_ready: 04:05:22 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 04:05:24 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 04:05:34 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 04:05:34 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 04:05:37 ctest release
f16_ticket_ready: 04:11:10 ctest asan
f16_ticket_ready: 04:16:50 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 27c: GREEN at b30e24758f
```
(`ready.json`: scope, tests "no weakening markers", lint, tidy, build, build, ctest "deferred to merge: []; base red: []", shaders, hygiene all passed; 724.4 s; ctest release 170 / 170 and asan 1 / 1.)
