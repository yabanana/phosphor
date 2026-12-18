# Report, brief 20b (engine side)

Status: written, ready script GREEN at 5dca98e5e4 (before this report commit).

## Steps and commits
- Step 0: ancestors 50094844 and 3a0865e3 in base; 16's merge (edb2499a) present; no 20b files or names in src/tests. 16's statements found by `// F16 ticket 16` comments: `giRefs_ = giReads();` / `reads.gi = giRefs_;` in addToGraph, `prepareGi(executor);` last in bindFrame, `TransparencyGiRefs gi;` last member of TransparencyDrawRefs, `giRefs_`/`gi_` members after `csmMaps_`. Moved lines (all by text, no stop): TransparencyDrawRefs `reactive` / `cascadeMaps` / `gi` at rules.h 471/475/477; bindSunCsmSlots declaration at passes.h 197; csmMaps_ at passes.h 260; bindFrame at passes.cpp 221. 16b and 19 not in the log.
- Step 1 red: 965e1050 (test_blend_clip.cpp, 20b.cmake, inert stubs); `--red` recorded 1 failing test (phosphor_tests) at 965e105044.
- Step 2 engine: df87852e (A1-A6).
- Tidy fix: 5dca98e5 (size_t texel indices in B2; no assertion changed).
- Step 3: ready GREEN at 5dca98e5e4; this report commit follows.

## Red failures
Doctest `-tc="F16 20b*"` on the stubs: 10 cases, 2 passed (L3, L5), 8 failed, 13 failed assertions. Three messages:
1. `CHECK( TransparencyValidation::validScenario("clip-blend-orbit") ) is NOT correct! values: CHECK( false )` (B1)
2. `REQUIRE( rgba.size() == 196608u ) is NOT correct! values: REQUIRE( 0 == 196608 )` (B2)
3. `CHECK( transparencyLagIdentityRow(3) == expected ) is NOT correct! values: CHECK( {} == {0, 0, 0, 15360, ...} )` (L4)
Also failing: B3, B4, L1, L2, L6 as A9 predicted.

## Green counts
- `F16 20b*`: 10 cases, 173 assertions, all passed.
- Regression filter of step 2: 254 cases, 13817674 assertions, all passed.
- `phosphor` target built, no warning in the build output.

## Deviations
None. Notes: the red stubs use unnamed parameters; the helper `hasBarrierFor` / `anyBlitBarrier` / `nearVec` are test-local additions (the brief lists copies only; L2 needed them). L6 canaries are built into named variables (tidy rule against string chains in macros).

## Unsure
- test_blend_clip.cpp B4: the checker texture index is asserted equal to `uploads.size() - 1` (passes, so the checker is the last upload).
- transparency_passes.cpp declareLag: `graph.resources().at(depth.resource).texture` is the depth descriptor, as the brief says (the accumulation has the depth's size).

## Frozen for 20b1
Header lines in src/testbench/transparency_validation.h, exactly as in brief A1 (committed unchanged):
- `static constexpr std::string_view ClipBlendOrbit = "clip-blend-orbit";`
- `static constexpr float ClipOrbitCentreY = 1.2f, ClipOrbitCentreZ = -3.0f, ClipOrbitRadius = 7.5f, ClipOrbitHeight = 1.6f;`
- `static constexpr double ClipOrbitAmplitudeDegrees = 12.0, ClipOrbitPeriod = 2.0;`
- `static constexpr float ClipOrbitDistance = 7.511f;`
- `static constexpr float ClipPaneRoughness = 0.3f;`
- `static constexpr u32 ClipCheckerWidth = 256, ClipCheckerHeight = 192, ClipCheckerCell = 16;`
- `static constexpr u8  ClipCheckerDark = 64, ClipCheckerBright = 255;`
- `clipChecker()`, `clipOrbitCamera(double, glm::vec3&, glm::vec3&)`, `scriptedCamera` (never a cut), `TransparencyScenarioSpec::clipOrbit`.
Lag switch: `--debug-transparency-corrupt lag`; pass "Transparency lag copy" (`f16::pass::kTransparencyLagCopy`, kPassNames 14); import "Transparency lag" (RGBA16Float, ContentsDefined | Output, not PerFrame); `TransparencyDrawRefs::lag` / `lagCopy`, `TransparencyGraphRefs::lag`; identity row (0, 0, 0, 0x3C00).

## Needs the GPU
The lag switch on the device (binding and barriers under --debug-async-compute / --debug-graph-transients, blit into a Shared texture, API validation: gate 20B-LAG-FLAGS); the lit textured panes' pipelines (14a / 14b, 15a RT sun ray, 16 DDGI) under the clip's flags and the orbit as rendered; the clips (20b1); identity on the device (f16_exact.sh, visual_check 0 px plain and with the three graph debug flags).

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders
f16_ticket_ready 20b: GREEN at 5dca98e5e4
```
(First full run was RED at tidy for two implicit-widening findings in test_blend_clip.cpp B2, fixed in 5dca98e5.)

Rules: none broken.
