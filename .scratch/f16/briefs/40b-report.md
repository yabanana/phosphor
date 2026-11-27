# Brief 40b report

Status: written (ready script GREEN at e726800a8c).

## Steps and commits
0. Anchors checked by name (41b eb65c26e and 40 7b86268e in the log); line drift not recorded beyond what the edits needed (reference `# --- command line` moved by the new section).
1. Red 87c73862 (`--red` recorded: 1 failing test, f16_decal_shade_python). In red: 14 of 18 cases failed (6 failures, 8 errors; ReferenceRefused "not written", empty RIGS / CONTROLS, empty KEYS, `expected_count` 3 != 1). Four passed by design (usage errors, the without-40 registry mirror, and two refusal cases - the latter two tightened to match the real message afterwards).
2. Reference 5eaa32b0: constants, `decal_normal_gradient`, `_decal_normal_bend`, `_decal_class_band`, `decal_normal_surfaces`, `decal_normal_reference`, `decal_normal_validate`, CLI `decal --normal --away`. P1/P2 and extra reference / CLI cases green; N17 and test_f16_reference_decal green.
3. Backend d89234a0: `tools/f16_decal_shade.py` (16 rigs, 2 controls), wrapper (no exec bit), `dc.expected_count` normal branch (item 1), P3 / P4 / P5.
4. DEC-6 form 53eda810: SCENES rows, plan, `judge_normal`, docstring, R12 line 242 ("polar"), P7 / P8. test_f16_decal_overflow 48 tests green.
5. Keys e726800a: `tools/f16_keys/40.py` (16 keys), registry doctest case green, ctest of the 27 consumers green, plan prints `# dec-normal: active (ticket 40, gate DEC-4)`.
6. Ready script GREEN; this report.

Green counts: test_f16_decal_shade 45 cases; test_f16_decal_overflow 48; ctest 27 Python tests; doctest "F16 04: the bench and the runner registry" 1 case, 70 assertions.

## Deviations
- The end-to-end harness (P3 / P5) uses 512 x 256, not the brief's 64 x 32: at 64 x 32 the plane footprint is 237 pixels of which 84 are band, so every canned run is void under the 90 % rule (tools/test_f16_decal_shade.py `FIXTURE_WIDTH`). P1 / P2 stay at 64 x 32.
- Canned engine normals outside the footprint are the receiver's own capture (not re-normalised), else float rounding breaks the 0-ULP outside judge in the fake.
- Test P8 band fixture uses a 2-pixel band (a 4-pixel band is over 10 % of the 32-pixel footprint).
- Added: `_decal_normal_rig`, `_decal_normal_rotation`, `_decal_unit_or_zero`, `_decal_angle_degrees` (own helpers of the section), `_decal_class_band` (named helper for the band test).
- `decal_normal_validate` returns `{"degrees", "pixels"}` per item (or None).
- `normal-resolve` / `normal-apple9` etc. publish under `published.dec4["<engine run>@<rig>"]`.
- A normal rig without `--normal` is refused through `decal_rig`'s unknown-rig error (exit 2), no extra branch.

## Not sure of
- tools/f16_decal_shade.py `judge_case`: the footprint void rule uses `reference["inside"]` of all surfaces; on the sphere rig the floor under the box is also inside (box 2.2 wide), so the F set includes floor pixels with a non-bent receiver; roi excludes them only by `facing`, not by surface. If the engine treats floor pixels in the sphere box as bent (they are: the decal volume covers them) the judge is right; on the device this is unverified.
- Typed numbers all matched (P1 gradient / bend values, 514 no-plane pixels, facing > 0.9).
- tools/f16_reference.py: N17 passes; the red stub section header comment "STUBS of the red commit" was replaced by the real header text.

## Orchestrator's device commands
`f16_check.py --only` of: dec-normal (with control), decal-normal-plane-half, decal-normal-plane-mirrored, decal-normal-sphere-apple9, decal-normal-resolve, decal-normal-plane-rtrefl, decal-normal-plane-async, decal-normal-plane-transients, decal-normal-outside, decal-shade-outside, dec-emission, dec-emission-guide (with control), dec-emission-ssr, dec-emission-overflow, decal-emission-unlit, decal-emission-fog, dec-overflow-normal/rig=decal-normal-plane and /rig=decal-normal-sphere (control no-overflow).

## Needs the GPU
Every key on the device, the real captures and snapshots, the engine's agreement with the reference, the budget re-measurement and D2 band (R14), `tools/f13_overflow_emission_check.sh`, `tools/f16_exact.sh`.

## Rules
No rule broken that I know of: no GPU process, no redirection / pipe / heredoc, no cp / mv / rm, no subagents. The tests read files only via Python (shutil in temp dirs).

## Ready output
```
f16_ticket_ready: lint / tidy / build x2 / ctest release / ctest asan / shaders
f16_ticket_ready 40b: GREEN at e726800a8c
```
