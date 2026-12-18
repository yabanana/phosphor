# Brief 14a1 report (runner side of ticket 14a)

Status: written, ready script GREEN at 6de2e20731 (code commit; this report is the next commit).

## Steps
- Step 0: all anchors found by name; `withScene == 56` at tests/test_transparency_validation.cpp:789; no lit-grid/lit-limit/kLit/litScenarios in the bench; no 14a file in tools/f16_keys; read_pfm and relative_error found (2 lines). No difference.
- Step 1 (red) b9dcd3f4: doctests R1-R3, count 56 -> 65 with the extended comment, the inserted `litScenarios()` bench line, test_f16_keys_14a.py, tests/f16/14a1.cmake, inert stubs (litScenarios() empty span, 14a.py evaluators stubbed, f16_lit_compare.py zero dicts; header fields/constants added). `--red`: "recorded 2 failing tests at b9dcd3f44b" (phosphor_tests, f16_keys_14a_python).
- Step 2 (code) 6de2e207: B1 (kLit, litStable, parse/stableBase clauses, addLitMaterial, spec lit fields, setup branch, lit_ in guard/teardown, camera), B2 f16_lit_compare.py, B3 14a.py evaluators. Doctests `F16 14a1*,F16 04*,F16 06*,F16 11*,F16 23*,F16 24*`: 124 cases, 11328 assertions, all passed. Python test: 17 tests OK.
- Step 3: ready script `f16_ticket_ready 14a1: GREEN at 6de2e20731` (lint, tidy, build release+asan, ctest release+asan, shaders syntax check); this report.

## Red failures
The three red failure messages were NOT captured (I only read the ready script's one-line "recorded 2 failing tests"); the expected causes are the stubs (litScenarios empty, spec().base == "oit-backdrop" for lit names, evaluators "stub").

## Deviations
- Header fields/constants (B1) went into the red commit so the doctests compile; the cpp stub was only `litScenarios() { return {}; }`.
- `#include "renderer/scene_extract.h"` and `<cstring>` are placed at the start of the appended block (mid-file), as the brief allows.
- Result dicts of the evaluators carry extra fields `same` / `other` (lit-limit); an exception after the argument checks is re-raised as RuntimeError (invalid run). CLI also accepts `--rig pane`.
- A void lit1 (empty eroded ROI) returns p99 = max = 0.0 with `void` True.
- Spheres of lit-grid come first, then the back plane, then the lights (brief fixes only that lights come last). Directional light range 10, cone angles default 0 / 0.7854 where unspecified.
- Rule slip: none known. I did not re-run `f16_check.py` plan mode beyond the one plan command below (plan mode only).

## Unsure
- tests/test_transparency_validation.cpp R2: exact float equality of material roughness 0.7f / metallic / baseColor passed; light x positions compared exactly against the same expression as the bench.
- Kept fraction on a real image is device-measured (not asserted).

## Orchestrator device commands as implemented
`python3 -I tools/f16_check.py --out OUT --only lit-grid --only lit-limit --run ...` (keys: lit-grid-opaque, lit-grid-alpha1, lit-grid-alpha1@sun, lit-grid; lit-limit-12, lit-limit-8ref, lit-limit-7ref, lit-limit; lit-grid-half support). Pre-measurement: `python3 -I tools/f16_lit_compare.py CANDIDATE.pfm REFERENCE.pfm --rig grid`.
Plan-mode capture lines for the three lit-grid captures: base command + `--frames 128 --capture-linear-frame 127 --export-reference-frame 127 --lighting-seed 1 --specular-ms on --atmosphere off --fog off --clouds off` (`lit-grid-alpha1@sun` adds `--debug-transparency-corrupt sun`); scenes lit-grid-opaque / lit-grid-alpha1 / lit-grid-alpha1. Plan: `# lit-grid: active (ticket 14a, gate LIT-1)`, 4 keys planned.

## Needs the GPU
All captures of the nine keys, LIT-1 (p99 <= 1 %, max <= 3 %, kept >= 0.9) and its sun control, lit-limit 0 ULP and the 7ref control, apple9 / rt on / async / transients reruns, the pre-measurement, analytic-mask vs engine projection.

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders syntax_check_macos
f16_ticket_ready 14a1: GREEN at 6de2e20731
```
