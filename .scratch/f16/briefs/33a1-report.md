# Brief 33a1 report

Status: written, but the full ready run is RED on one test I did not touch (f16_b0_heavy_lock); not rerun (see "Ready output"). So not `written` with a green ready script.

## Commits (branch f16/33a1, base 36c2dc50 after the orchestrator's rebase)
- b5abc822 step 1: red stub backend, wrapper, Python test (command, verdict, invalid-run, count, crash, usage, wrapper cases), tests/f16/33a1.cmake. `--red` recorded: "recorded 1 failing tests at 264004e8af".
- 264004e8 WIP (blocked) report of the first, rebased-away block (scope problem caused by the brief-fill commit; the orchestrator rebased).
- bcc340bd steps 2 and 3: real backend `tools/f16_particle_image_check.py`, key module `tools/f16_keys/33a.py` (three keys, owner 33b, ACTIVATES = [], exactly the brief's lines), registry cases of the test. (The commit carries only the files of the allow list.)
- this report commit.

## Red evidence (three failing messages, from the run of the stub)
- `test_image_and_background_commands_of_every_image_rig`: `AssertionError: Lists differ: [] != ['/var/.../fake-renderer', '--scene', ...]`
- `test_the_rig_table`: `check.RIGS` (empty) differs from the three-rig table.
- `test_a_crash_is_an_invalid_run_never_a_failed_gate`: `AssertionError: 2 != 3`

## Test counts
- `f16_particle_image_check_python`: 57 tests, OK (dev command and ctest).
- Registry consumers through ctest (13 tests: check, keys_31a, keys_09b, reference, pyramid_check, decal_mask_check, guide_capture_check, particle_check, decal_check, particle_order_check, particle_collision_check, particle_image_check, particles_reference): 100% passed.

## Deviations / notes
- Messages of the backend were chosen so each negative test case asserts its own reason substring; one backend message was reworded after a test failed (the test was not changed).
- The count rig applies the same check-line, summary and report rules as the image run with frame 299 (brief: "the check / summary rules above").
- Control void on an image rig and a zero deficit on the count rig raise an invalid run (3), as the brief says.
- Added one test case beyond the brief (zero deficit -> 3, drawn_last types, image engine of another size, missing engine.pfm).

## Ready output (full run, `f16_ticket_ready.py 33a1 --repo <slot>`)
lint, tidy, builds and ctest release passed up to: `RED at ctest (test-failure): failing tests: ['f16_b0_heavy_lock']`. The test is tools/test_heavy_lock.py (`test_try_busy_returns_4_and_free_returns_child_code`, a `wait_until(holders == ["W"])` timing wait), run in parallel with the whole suite. Run alone afterwards with `ctest -R f16_b0_heavy_lock` it PASSED (7.99 s). I read this as a timing flake under load (other slots were building), but I did not reproduce the failure and did not rerun the ready script (the rules allow a rerun only after a fix). The orchestrator must decide: rerun ready at a quiet moment or investigate the test. Nothing in my files touches tools/test_heavy_lock.py or the lock.

## For 33b
- Activation (R1): a module `tools/f16_keys/33b.py` with `ACTIVATES = ["particles-image-sparse", "particles-image-dense", "particles-budget@count", "pending:PAR-4:33b", "pending:PAR-4b:33b"]` (tested in a temporary folder). Keys use script `tools/f16_particle_image_check.sh`, rigs `sparse`, `dense`, `budget-count`; controls `pool-order` (image) and `skip-group` (count).
- Backend command line: `zsh tools/f16_particle_image_check.sh BINARY OUTDIR RIG [--control NAME]`; exit 0/1/2/3; `OUTDIR/summary.json` keys: rig, control, exit, returncode, background_returncode, reason, commands, check_frames, reference, judge, drawn_last, reference_count, deficit, deferred_draws. Verdict line: `particle image rig <rig>[ control <name>]: gate met|gate failed|invalid run[: reason]`.
- 33b must implement `--debug-particles-corrupt skip-group` (mesh stage threadgroup 0 emits and counts nothing), the `--particles off` option, fill `particles.drawn_last` and `particles.effective`, and `transparency.deferred_draws`.
- R7 rows (variants `@overflow`, `@apple9`, `@rt`, `@async`, `@transients`, `@temporal`, `@sort-off`, `particles-image-late`, `particles-cap@count`, `particles-budget/n=1048576@count`) are 33b's: add rows to `RIGS` (an `@overflow` row judges its expected exit 1 through `f16_check.overflow_problems`; the late row runs without `--pipeline-sync` and exempts the particle draw pipelines from the fallback rule).

## Needs the GPU
The three keys on the device (only after 33b draws particles and activates them); the controls failing on real captures; backend plus `f16_check.py --run` within 300 s and the uv wrapper under the runner; that the frozen outputs match a real engine log, report, dump, snapshot and PFM.

## Rules
No rule broken. Commands run: rg/sed/cat/wc reads, the dev test command (several times), ctest (the consumer regex, and `-R f16_b0_heavy_lock` once), the ready script (`--red` twice, full once), git add/commit/status/diff/log.
