# Brief 12b report

Status: written (ready script GREEN at 24e485a34c).

## Steps
- Step 0 (no commit): all anchors as quoted (log shows ce18558e / b539ce2b; no 12.py; 04.py:73; pr1 ulp 0; PartialRenderRig :238; pipeline_cache.cpp:255/:261; `runs at most` :210; bench_report :227/:229; overflow_skip.cpp:46; doctest :778 / :792 count 80 / :779 `size_t withScene`; 26 registry-consumer test files + f16_check.py + 42.py). No anchor moved. (I did not re-run the `transparency_pass_rules.h:121`, `oit_layout.h:26`, `transparency_passes.cpp:230` and "Frozen for brief 12b" checks.)
- Step 1, red: 61a70717 (tests/f16/12b.cmake, tools/test_f16_keys_12.py). `--red` recorded 1 failing ctest test (f16_keys_12_python). Test run without the module: 30 tests, 29 failing (the Evaluators cases fail in setUp with `FileNotFoundError: .../tools/f16_keys/12.py`; registry/plan cases fail with e.g. `'# oit-partial-render: active (ticket 12, gate PR-1)' not found in ['# oit-partial-render: pending ...']` and `error: unknown key 'oit-partial-render@cap'`).
- Step 2, module: 24e485a3 (tools/f16_keys/12.py exactly as the brief, doctest line inserted after :778, count 80 -> 86 with the comment appended). Cases (a)-(k): 30 tests OK. Registry consumers via ctest: 30/30 passed (incl. f16_keys_12_python). Doctest "F16 04: the bench and the runner registry*": 1 passed, 91 assertions (86 confirmed).
- Step 3, green: ready script GREEN at 24e485a34c; this report committed after.

## Deviations
- None to the module or the doctest. The test file is my own writing (the brief gave cases, not code); a first run had a test bug (missing call of a build closure), fixed before the module commit (the fix is inside the green commit).

## Unsure
- tools/test_f16_keys_12.py: case-structure choices (fixture helpers, short names) are mine; every expected value is typed from the brief.

## Orchestrator device commands
As the brief's "Orchestrator procedure" (1)-(5).

## Needs the GPU
Every key on a real build; the burst pipeline admission line (else brief 12 timebox D2); PR-1 0 ULP on device and its control (every pixel differs); at-cap capture cmp /bursts=0 capture; the reference of the real snapshot (edge guard on border-touching rectangles, backdrop depth behind 4 m); capped_triangles 1048577, capped_instances 2, capped_frames_total 8 on /over=1; the forced-Apple9 counts; the indexed pair under --variant overflow and its slot-8 control; the self-check on /over=1 within 120 s; each capture's run time (~15 s).

## Ready output
```
f16_ticket_ready: lint, tidy, build (writer, asan), ctest release, ctest asan, shaders: syntax_check_macos.sh
f16_ticket_ready 12b: GREEN at 24e485a34c
```

## Rules broken
None known.
