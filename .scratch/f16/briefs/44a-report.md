# 44a report

Status: written (ready script GREEN at 076f3e2f56).

## Steps and commits
- Step 0: five base SHA-256 values matched the brief; `n*=rsqrt(len2);` found once at shadows.metal:386.
- Step 1 (red) ac62149b: tests/test_csm_masked_transmissive.cpp (T1, T2, T3, T6), tests/f16/44a.cmake, tests/test_shadows.cpp:320 inverted. `--red` recorded 1 failing test (phosphor_tests).
- Step 2 (fixture) 5af55eca: tools/f15_transport_check.py items 6 (a)-(f), tools/test_f15_transport_check.py class MaskedArms (P1-P6); `ctest -R f15_transport_check_python` passed.
- Step 3 (fix) 7cedd895: shadow_math.h and shadows.metal items 1-2. SHA-256 after: shadows.metal d175b4f9...7980, shadow_math.h db8b3468...4738, test_shadows.cpp 166a6203...4438 (all three equal gate 44A-TEXT). `f16_build.sh f16-writer --target phosphor` ok; `ctest -R f16_18b_msl` 2/2 passed; `F16 44a*`, `F16 18b*`, `CSM transmittance*` green (16 cases, 813 assertions).
- Step 4 076f3e2f: T4 and T5 added; `F16 44a*` 6 cases, 494 assertions, all pass.
- Step 5: ready GREEN; this report.

## Red failures
Count: 5 doctest cases failed, 54 assertions (of 10 cases / 458 assertions run, filter `F16 44a*` + `CSM transmittance map*`). Messages:
- `CHECK( shadowCasterTransmissive(kTransmission, 0u, 0.5f) ) is NOT correct! values: CHECK( false )` (T1, five true cases)
- `CHECK( differing == 40u ) is NOT correct! values: CHECK( 0 == 40 )` (T2, plus 40 `actual == (base || masked)` failures)
- `CHECK( rig.castScan(false) == 3u ) is NOT correct! values: CHECK( 0 == 3 )` (T3); T6: `CHECK( cutOutHolds(raw) )` false, and the canaries threw (REQUIRE on the missing marker); test_shadows.cpp:320 `CHECK( shadowCasterTransmissive(transmissive, 0u, 0.5f) )` false.
Green counts: see step 3 and 4.

## Numbers
T2 differing = 40; T3 scan 3 before and after the edit, base expression 3 before / 0 after; edited 3 materials; T5 all rigs 0 masked transmissive slots, 0 differing slots.

## Deviations
- None from the brief's text. Item 1 (a) was first typed with a wrong line break and corrected before any commit; the file hash matches.
- Rule slip: I ran the doctest binary once with `-nr` (listing only, no test executed, empty output), then re-ran it as a real run. No effect on files.
- Red-step output of the ready script printed only "recorded 1 failing tests"; the failing messages above come from a direct doctest run of the same commit.

## Not sure of
- tests/test_csm_masked_transmissive.cpp: T6 canaries use `REQUIRE` inside helpers (eraseLine, replaceOnce) so at the base they throw instead of returning false (red as intended; green after the fix).
- Python test P6 relies on `corpus.PIPELINES_LINE` group 7 = draws; it passed.

## Frozen for 44b
- shadows.metal marked line (exact): `    if(m.alphaCutoff>0 && shadowTransmitCutOut(m,materials,textures,extensions,in)) discard_fragment(); // 44A-BRANCH`, directly after `    n*=rsqrt(len2);` in `shadow_transmit_fragment`; 18b's marked line and the `dfdx` line are unchanged and adjacent.
- Helper `static bool shadowTransmitCutOut(...)` placed right before `fragment float4 shadow_transmit_fragment(`; shadows.metal is 745 lines (the "124-byte" comment moves from :551 to :565).
- Predicate: `SHADOW_FN bool shadowCasterTransmissive(...)` body `return (materialFlags & (MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT)) != 0u &&` / `           extensionIndex != MATERIAL_EXTENSION_INVALID;`.
- Hashes above.

## Needs the GPU
The fixture first (csm arm fails on the base binary, right half T ~ 0), six CSM arms and the rt arm within 5 % with failing controls, CSM against RT, byte identity of async / transients arms, `fallbackDraws == 0`, effective Apple9 family, TransmissionTest RT-off image (twice, byte-identical), identity battery (`visual_check` x3, `f16_exact.sh` 5 PFM, 8 `transmissive-shadow-*` keys, glass-receiver check, `archive_check`), `hitch_check`, validation layers, `GPU allocations` 0, D2 band; that the transmit pipelines compile with the cut-out under `--pipeline-sync`; gate 44A-BASE-AIR (needs xcrun metal-opt, not run).

Every device gate (fixture first, the CSM arms, CSM against RT, TransmissionTest RT-off, identity, D2 band) is the orchestrator's.

## Ready output
```
f16_ticket_ready: lint, tidy, build, ctest release, ctest asan, shaders (syntax_check_macos.sh)
f16_ticket_ready 44a: GREEN at 076f3e2f56
```
