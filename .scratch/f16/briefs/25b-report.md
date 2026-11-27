# 25b report

Status: written, ready script GREEN at c84ea69ecd.

## Commits
- 9fbda317 red: four doctests R1-R4, count 86 -> 114 plus the `rasterScenarios()` bench line, `tools/test_f16_keys_25b.py`, `tests/f16/25b.cmake`, the bench / key module / metric as inert stubs.
- c84ea69e code: B1 (rigs), B2 (`tools/f16_raster_compare.py`), B3 (`tools/f16_keys/25b.py`, five kinds).
- this report commit.

## Red
`--red` recorded 2 failing tests at 9fbda3178c: `phosphor_tests` and `f16_keys_25b_python` (failure messages were not read: the script prints counts only).

## Green
- `f16_keys_25b_python`: 23 tests OK (direct uv run).
- doctest `-tc="F16 04*,...,F16 25b*"`: 139 cases, 11651 assertions, all passed.
- 32 registry-consumer ctest python tests: 100% passed.
- Ready: lint, tidy, builds, ctest release + asan, shader syntax check: `f16_ticket_ready 25b: GREEN at c84ea69ecd`.

## B5 (d) values as computed (match the brief)
24 336 px per pane, pane 0 columns 461-616 rows 181-336, erosion keeps 23 104 (0.94938 within 1e-5), blended pane 0 rows 282-437, backdrop_misses 0 / 1, KeyError for `ras-volume-slab`.

## Deviations
- Result field `"routing"` is `"ok"` / `"mismatch"` / `"not checked"` (the brief fixes only the last).
- `ras-residual` pass = within bounds and routing count 0 (the brief's global routing rule).
- `_physics` has an unused `mask_note` parameter.
- `mitsuba_reference` reads controls from `control-<name>.pfm` per the brief.
- No rule broken.

## Not sure
- `tools/f16_keys/25b.py` `_physics` / `_inputs`: a missing `report.json` or missing `transparency.raster_transport_instances` becomes an invalid run or a "missing" result.
- Doctest `near` helper is a global-namespace-in-anonymous-namespace name (tests/test_transparency_validation.cpp).

## Orchestrator device commands
As the brief's "Orchestrator procedure" (1) load + absence, (2) 25B-RED gate, (3) residual; all `--timeout 120`.

## Needs the GPU
All 28 captures, reference tools on real exports, Mitsuba noise, RT-vs-Mitsuba agreement, residual values, routing counts, backdrop coverage, `/bg=1` absence, validation messages.
