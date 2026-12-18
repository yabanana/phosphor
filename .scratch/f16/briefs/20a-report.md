# Report 20a (engine side)

Status: written (ready script GREEN at 58bdd25610).

## Steps and commits
- Step 0: base ab23615a is an ancestor of HEAD (33b and 15a are inside it). Every anchor was found by name. The slot tree was clean. The final `rg` for `pane-room|reactiveOut|REACTIVE_COVERAGE|oitReactiveValue` found nothing. Moved lines (not a stop): the rules header lines shifted by about 17 after the red edits. The pyramid line at `transparency_validation.cpp` carries 25b's clause. The docs Reactive row reads "1 for invalid history/background; ..." and was replaced as the brief says.
- Step 1, red: 829ec42d. `-tc="F16 20a*"` gave 9 test cases failed, 53 assertions failed. M1: `CHECK( 0 == 0.5 )`. M2: `transparencyReactiveMode(true,false,NONE) == R::Temporal`, `0 == 1`. M3: `(flags & both) == 16u`, `0 == 16`. M7, M8 and M9 failed on the absent anchors (the `damage` REQUIREs and the docs counts). `--red` recorded 1 failing test at 829ec42d95.
- Step 2, portable: 14e05e76. M1-M6 green (6 cases, 163 assertions). The step 2 neighbour filter was green: 227 cases, 13817114 assertions. First run of M1 failed because I had left `oitReactiveValue` inert; I wrote the real body before committing.
- Step 3, shader, host, docs: 58bdd256. `f16_build.sh f16-writer --target phosphor` built. `xcrun metal -fsyntax-only -Wall -Werror` on `shaders/transparency.metal` was clean. ctest `f16_09a_msl_transparency` passed. `-tc="F16 20a*"`: 9 cases, 199 assertions, all green. The step 2 and step 3 neighbour filters ran green with `-q`: no ERROR line, no non-zero exit.
- Step 4: ready script `f16_ticket_ready 20a: GREEN at 58bdd25610` (lint, tidy, build, ctest release, ctest asan, shaders syntax). The report is committed after it.

## Numbers the tests printed
M1 to M6: 163 assertions green. All of `F16 20a*`: 199 assertions green.

## Deviations
None. All typed values (flag 256, 144 bytes, counts 259 / 257) matched the code.

## Unsure
None known. Items 1-6 were written as the brief gives them.

## Frozen for 20a1 / 20b
- Flag `TRANSPARENCY_PARAM_REACTIVE_COVERAGE = 256` (`gpu_types.h`). The denoised rule sets 16|256 and `reactiveLimit` 1.0. The temporal rule sets 16 and `reactiveLimit` 0.9, or 1.0 under `reactive-limit-1`.
- `TransparencyReactive { Off, Temporal, Denoised }`, `transparencyReactiveMode(temporalUpscale, denoisedReady, corrupt)`, `TransparencyFrameParams::reactive`, `TransparencyDrawRefs::reactive`, `TransparencyGraphRefs::reactive`. `oitReactiveValue(existing, t, limit, coverage)`. `TransparencyPasses::reactiveWritten()` and `reactiveOut()`. `VisibilityRenderer::replaceReactive`; `reactiveMask()` returns the replaced version.
- Graph resource "Reactive mask with transparents" (R8Unorm, backing size), written by "Transparency composite" at StageDispatch only in the two MetalFX modes. Log lines: none new. Report fields: none new.
- Rig `pane-room` and `pane-room/bg=1`, with the `PaneRoom*`, `PaneA*` and `PaneB*` constants on `TransparencyValidation`. `TransparencyScenarioSpec::paneRoom`.
- `encodeComposite` throws `std::logic_error` if the flag and the graph disagree.

## Needs the GPU
- Mask values on pane-room, the bit copy of uncovered pixels, R8Unorm rounding.
- Validation layers with the stand-in bindings of slots 3 and 4 and the parameter buffer in native frames (R5).
- MetalFX reading the new transient (in-process and isolated worker), and the denoised scaler's packing of it.
- Identity: `f16_exact` PFMs, `visual_check` with the three debug flags, `f15_reactive_check`, `f7_f8_check --quality`.
- Gates 20A-SHADER-FILES, 20A-UNCHANGED and 20A-BASE-AIR were not run by me (they are the orchestrator's).

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders
f16_ticket_ready 20a: GREEN at 58bdd25610
```

## Rules broken
None.
