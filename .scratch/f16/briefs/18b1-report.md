# Report brief 18b1 (runner side of ticket 18b)

Status: written (ready script GREEN at 1fd7e657b8).

## Steps and commits
- Step 0 (no commit): all anchors found by text; line counts as the brief (f15_check.py:886 anchor one line; ring file :50/:84/:504/:576; backend :84/:182/:184/:197/:289/:305/:443; test_f16_blend_ray :100/:685/:793; 04.py one line; 18b.py absent; shd2 {mean 0.05, p95 0.15}, shd3 {ulp 0}). Registry consumers re-derived with the rg: same 20 test files + f16_check.py + f16_keys/42.py as the brief (14a included). No anchor moved beyond the brief's lines.
- Step 1 red: 888dfb8c (tests/f16/18b1.cmake, tools/test_f16_keys_18b.py K1-K4, test_f16_blend_ray.py insertion (i) + C1). `--red` recorded 2 failing tests (f16_blend_ray_python, f16_keys_18b_python); the script does not print the failure messages, so I did not quote three (not run separately).
- Step 2: a79f7bbf (items 1, 2: COVERAGE_RING_CSM, --coverage-ring, f15 key; G1-G3 in test_f15_shadow_reference.py). G1-G3 green; f15_check_python and f15_shadow_reference_python green; f15 plan prints the reference line ending `--margin 0.08 --no-ground-truth --coverage-ring 0.045 --controls caster-opaque` and the capture line of brief 18b's frozen form.
- Step 3: 6c2795cd (backend item 3; C2-C4 added to CsmCases). Whole test_f16_blend_ray.py: 38 tests OK.
- Step 4: 1fd7e657 (tools/f16_keys/18b.py). K1-K4 OK; `-tc="F16 04*"`: 20 cases, 1716 assertions passed (04's count line unchanged).
- Step 5: 22 registry-consumer ctests green (incl. f16_keys_18b_python); ready script GREEN. This report is committed after it.

## Printed region counts
Checker region at 640 x 360 with ring 0.045: 104 pixels, mean T 0.4944 (matches the replica); C3 checker region 104. Ring 0.03 control keeps more than 300 (G1 assertion passes).

## Deviations
- Item 1: the existing R16 `interpretations.append(...)` lines were re-indented under `if args.coverage_ring == COVERAGE_RING:` (text unchanged); the 18b1 R3 text is the else branch. The docstring sentence was appended on the same line as "(brief 18a1 R16)." rather than a new line.
- C2 "different sizes -> 3": with the harness's patched `extent`, a size-mismatched PFM is rejected by the per-arm PFM read (invalid, exit 3) before `judge_ulp`'s shape check, so the judge's own size guard is not exercised by that case.
- Tests use `WIDTH, HEIGHT = 20, 10` in CsmCases (200 pixels) so 1 % is exactly 2 pixels; exact-1 % -> 0, 2 % -> 1.
- C3 ring-mismatch case: gate run valid, then `reference` of the gate folder replaced with a fixture rendered at the default ring and a control run seeded from it -> exit 3 (a pre-seeded gate folder is impossible: execute_arm refuses an existing folder).
- Ready script prints no failing messages for --red.

## Not sure of
- tools/f16_blend_ray.py `_judge_coverage_shadow`: the ring check reads `folder/reference/reference.json` after `evaluate_shadow_scenario` (as the brief says); the evaluator may have already rendered/seeded it.
- The engine forms (`--shadow-cache on` launch_options.cpp:599-602, caster-opaque launch_options_f16.cpp:106-107) are cited from the brief, not re-read.

## Orchestrator device commands (final battery)
`uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run --expect green --out build/f16-check/t18b` with one `--only` per key: shd2-coverage@csm, shd2-coverage@csm-cache, shd2-coverage@csm-apple9, coverage-csm-async, coverage-csm-transients, blend-ghost@csm; plus `tools/f15_check.py --run --only coverage-shadow-panes-sun@csm --expect green`. Record R3 (ring 0.045, interpretation of decision 12) for the owner.

## Needs the GPU
Every capture and verdict: SHD-2 native and cache with the caster-opaque control, forced Apple9, async, transients, blend-ghost@csm 0 ULP and its control (>1 % pixels differ), the 555-pixel checker region at 1280x720 (whether the engine blur stays inside 0.045 m + half a texel), the 128-frame capture under the 120 s timeout, the engine acceptance of the R8 launcher forms.

## Ready output
f16_ticket_ready 18b1: GREEN at 1fd7e657b8 (lint, tidy, builds, ctest release and asan, shader syntax check).

Rules broken: none known.
