# Brief 33b1 report

Status: written (ready script GREEN at 1f8955be79; the report commit follows it).

## Steps
- Step 0 anchors: 33b merge (9f5ba83d) in base; rig fields found; `particleSortGiven) return` absent; drawn_last line at engine_f16_particles.cpp:109; no 33b.py. OK.
- Step 1 red, 1d38ec4e: tools/f16_keys/33b.py, VariantRigs / VariantRegistry / DepthComposite tests, the `:286` change, the 32b test hunks. `--red` recorded 3 failing tests (f16_particle_image_check_python, f16_particles_reference_python, f16_particle_order_check_python).
  Red failures quoted (DepthComposite run by hand): `KeyError: 'composite'`; `ValueError: buffer size must be a multiple of element size` (read_dump); `Lists differ: [0.0, 1.0, 0.0] != [1.0, 0.0, 0.0]`.
- Step 2, 4d642b29: reference depth composite + truncated-order refusal; 32b `default` rig sorted (docstring, row, graph rule). Order check 60 tests OK; reference tests 35 OK.
- Step 3, 1f8955be: backend rows (item 4). Image check 91 tests OK. ctest of the 27 consumers: 100% passed.
- Step 4: ready script GREEN.

## Deviations / choices
- `Deadline(float)` subclass carries the budget for run_renderer's message; `launch()` wraps run_renderer to record `facts.process_seconds` (also for the frozen rows; their commands unchanged).
- `count_process` factored out of `run_count_rig` (budget-count behaviour unchanged; 33a1 tests green).
- `overflow_run_problems` includes `f16_check.overflow_problems` itself.
- `run_image_rig` left as 33a1 wrote it except for `launch`; the new reference code is `reference_judge` (duplicate logic, no refactor of the frozen row).
- CLI call is not listed in `summary.commands` or `process_seconds` (renderer processes only).
- dense-sort-off always exits 0 when valid; a void ROI is appended to the reason.
- Test-only: VariantRegistry is a separate class from VariantRigs.
- `test_f16_particle_image_check.py` is longer than a quick estimate (1376 lines); no duplication found.
- No rule broken. I edited the backend before the red commit and reverted those edits by hand with Edit before committing red (backend rows absent in the red commit).

## Unsure
- tools/f16_particle_image_check.py `run_variant_rig`: for `sparse-apple9` the plain base run is not forced to apple9 (per brief); the background of apple9/overflow uses the variant tokens.
- Late-row activation / gate regexes are fullmatch on the stripped line; engine lines with a prefix would be invalid (3).

## Orchestrator device commands
Final battery per the brief's procedure: `tools/f16_check.py --run --expect green --out build/f16/t33b` with the 33a and 33b keys; record `process_seconds` of every new row (esp. budget-big-count, repeats); cap rig `no-reservation` local patch; re-run 31c / 32b / 34b keys.

## Needs the GPU
Every key on the device; engine log/report/dump/PFM forms; each new process under 120 s and each invocation under 260 s; 8-bit equality of the variants; the late run's held frames and activation lines.

## Ready output
f16_ticket_ready 33b1: GREEN at 1f8955be79
