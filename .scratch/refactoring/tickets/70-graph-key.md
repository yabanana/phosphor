```json plan-ticket
{
 "id": "70",
 "title": "Graph key: a forgotten field does not compile, and the lobe guide has a version",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"traces and dumps of the parent prove that the same frames recompile"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D01"],
 "lane": "engine-orchestration",
 "owns": ["src/app/engine.h","src/app/engine.cpp","src/platform/metal/direct_lighting_passes.cpp"],
 "shares": ["src/app/engine.h","src/app/engine.cpp","src/platform/metal/direct_lighting_passes.cpp"],
 "anchors": [
  {"file":"src/app/engine.h","find":"struct GraphKey {","why":"37 fields, each with a default that hides an omission"},
  {"file":"src/app/engine.cpp","find":"const GraphKey key{width,","why":"the positional initialiser"},
  {"file":"src/platform/metal/direct_lighting_passes.cpp","find":"guideValid=featureUnion!=0&&guideServed!=kernels[Guide]&&receiverServed!=receiver&&p.isFinal(guideServed)&&p.isFinal(receiverServed);","why":"a condition read by a declaration that moves no version"},
  {"file":"src/platform/metal/gi_passes.cpp","find":"const bool guided=direct.lobeGuideValid()&&direct.lobeGuideRef().valid();","why":"the declaration that reads it"}
 ],
 "tests": [
  {"id":"rf.70.missing-field","level":"L0","mutant":"delete the line .giResources from the initialiser: metal_syntax_check must stop with a missing field error"}
 ],
 "gates": [
  {"id":"RF70-1","level":"L2","metric":"frames with the graph-compile flag in the frame trace, against the parent revision, over the case list of ticket 07","threshold":"equal, except one more per activation of the lobe guide with thin GI back","control":"--resize-every 10 must add compile frames in both"},
  {"id":"RF70-2","level":"L2","metric":"differing pass names between the dump of a cached graph at the last frame and the dump forced on that frame by --capture-linear, capture pass excluded","threshold":"0","control":"the parent binary, started without --pipeline-sync on subsurface-thin-gi-back, is expected to differ in the GI back pass name"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L01-05, L04-08, L14-07 (key) | S3 | P2 | behaviour-preserving (step 1) | deduced from source, fields counted; the compiler check was tried on a small example with the installed Clang |
| L01-05, lobe guide | S3 | P2 | optimisation (step 2): same image, cheaper pass served | deduced from source, time not measured |

## Objective
A field added to the graph key and not filled is a compile error, and every condition read by a declaration is in the key.

## Evidence
- `GraphKey` has 37 fields (`src/app/engine.h:526-556`) filled by position (`src/app/engine.cpp:2147-2172`). Each has a default, so a missing one compiles and keeps an old graph with old resource references.
- Exchanging two versions is harmless: only equality of keys built the same way matters (L14-07). The defect to prevent is omission.
- Six fields never change during a run: `ui`, `capture`, `splitEncoding`, `asyncCompute`, `gpuDriven`, `debugView` (options or construction).
- `GiPasses` chooses between a guided and an "every receiver" back pass from `lobeGuideValid()` (`src/platform/metal/gi_passes.cpp:149`). `guideValid` (`src/platform/metal/direct_lighting_passes.cpp:252`) becomes true when two pipelines are final, without a version change. If the graph was compiled earlier, the more expensive pass stays until an unrelated recompile.

## Contracts
- The graph is compiled when and only when the key changes or the executor is invalid.
- The log line `Render graph resize` (`engine.cpp:2179-2183`) and the flags `FrameResize` and `FrameGraphCompile` keep their conditions.
- The guided and the unguided pass give the same value on every pixel that reads the back irradiance (comment at `src/platform/metal/gi_passes.h:23`). RF70 images check it.

## Solution
- In `engine.h`: remove the six constant fields and the default initialisers of the other 31. The member becomes `GraphKey graphKey_{};`, because without defaults a bare declaration would hold indeterminate values.
- In `engine.cpp`: designated initialisers, one field per line, between `#pragma clang diagnostic push / error "-Wmissing-designated-field-initializers" / pop`. It is the diagnostic `-Wmissing-designated-field-initializers`; the pragma covers the app build and `metal_syntax_check` without touching two CMake files. An older Clang that does not know it prints an unknown-option warning: the macOS build is the reference.
- `DirectLightingPasses` increments its graph version when `guideValid` changes.
- Rejected: an enumeration of the modules with an array of versions and a run-time completeness check. It adds two types and moves to the first frame an error that the compiler reports.
- Rejected: one `FramePass` interface with `version`, `addToGraph` and `bindFrame`. The declarations take different inputs, and the interface would remove no decision.

## Removable
6 fields, 31 default initialisers, the order comment of `engine.cpp:2172`.

## Callers, dependencies, risks
- Readers of `graphKey_` outside the comparison: `outputFormat`, `reflectionReady`, `fixtureReady` and the extents. They keep their names.
- Ticket 51 removes `splitEncoding` from the options; whichever lands second drops the reference. F17 adds a chain version: one more field.
- Risk: a field believed constant that can change. Step 1 stops on it.
- Risk of step 2: one more compile when the guide becomes final, in measured frames without `--pipeline-sync`.
- Works on files owned by F17 07b: starts after that integration (D01).

## Metrics
- Initial: 37 fields, 0 checks of completeness. Target: 31 fields, checked by the compiler.
- `./phosphor quality diff --base <sha>` on `Engine::frame`.

## Steps
### Step 1 — Named fields, checked by the compiler
- **Do:** remove the defaults and the six fields, write the designated initialiser with one field left out.
- **Red:** `cmake --build build/linux --target metal_syntax_check` stops on the missing field.
- **Green:** with the field restored it exits 0; RF70-1 without the guide case shows equal compile frames.
- **Stop if:** one of the six fields has a writer after the constructor, or the compiler of the syntax check does not know the diagnostic.
### Step 2 — Version of the lobe guide
- **Do:** increment the version of `DirectLightingPasses` on a change of `guideValid`.
- **Red:** RF70-2 on the parent (coordinator).
- **Green:** RF70-2 is 0 on the new binary; images identical.
- **Stop if:** `guideValid` alternates between frames in any case: it would compile every frame.

## Verification
- Regression: the existing suites. No test names `GraphKey` today, and none is added: the build is the check.
- Formal: not needed for the omission. That each module's version covers what its own declaration reads is an assumption, sampled by RF70-2.
- Device (coordinator): RF70-1, RF70-2, `refactor_identity.py compare` against the parent: images 0 differences, dumps only where the back pass changes its name.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` passes and `metal_syntax_check` exits 0.
2. RF70-1 and RF70-2 are recorded.
3. If a dump changed: new base recorded with `refactor_identity.py freeze`, sha of the parent, list of the changed dumps.

## Rollback
Two independent commits.

## Out of scope
- What a declaration may write: 74. The served-pipeline readiness rules: 61. The split-encoding option: 51. Configuration structs of the passes: not promoted (L14-05).

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `rf.70.missing-field`, the initialiser with one field left out does not compile.
- Command that proves the ticket is written: `cmake --build build/linux --target metal_syntax_check`.
- Stops: a constant field with a late writer; a guide that alternates; a compiler without the diagnostic.
