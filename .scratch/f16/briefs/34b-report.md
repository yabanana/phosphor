# Brief 34b report (runner side of ticket 34)

Status: written, ready script GREEN at 8e954f0dd9 (`f16_ticket_ready 34b: GREEN at 8e954f0dd9`). Nothing GPU was run; the backend was only run in process against a fake renderer and a fake `particle_resim_cli`.

## Commits
- b552cc41 step 1 red: stub backend (`RIGS = {}`, `build_command` returns `[]`, `main` returns 2), wrapper, Python test (46 tests), `tests/f16/34b.cmake`. `--red` recorded "1 failing tests at b552cc414f". Failing messages seen when running the test on the stub: `AssertionError: 2 != 1` (test_state_without_the_skip_note_is_gate_failed), `AssertionError: 2 != 0` (test_the_threshold_comes_from_the_threshold_file), `AssertionError: 2 != 0` (test_transparency_off); the stub also failed every command literal (`test_command_of_every_rig_and_control`).
- 5d6c1e97 step 2: backend (46 tests green).
- 8e954f0d step 3: `tools/f16_keys/34.py` and the `Registry` test class (51 tests green).
- Step 4: ready script GREEN at 8e954f0dd9 (this report is committed after it).

## Per brief item
- Key module: fourteen `script` keys, nine PAR-3 (controls `restitution-1` on `particles-bounce` and `particles-bounce-lit`), five acceptance keys (`particles-bounce-offscreen` with control `onscreen`), `ACTIVATES = [*KEYS, "pending:PAR-3:34"]`, no number.
- Backend: structure of 23b; G1 to G5, controls, offscreen, identity rows, graph row, exit codes 0/1/2/3, summary fields as listed; timeouts 200 s / 135 s (CLI 30 s). Threshold from `f16_check.THRESHOLDS["gates"]["par3"]`, rest tolerance read from `src/renderer/gpu_types.h` (usage error 2 when absent), H from the dump's `emitter_words[0]` words 13 and 28.
- Wrapper without the executable bit (test checks it statically).
- Registration `tests/f16/34b.cmake`.

## Decisions where the brief is silent (not deviations)
- Dumps are taken from the check lines' frames only; a missing dump, a dump json whose frame/step disagrees with its check line, or a CLI file missing for a dump step is invalid (3).
- `min_y_m` in the summary is the lowest point `y - size` of the evaluated particles (the quantity G4 bounds).
- A `PARTICLES` FAIL line in a PAR-3 control run is invalid (3), as is any G2 failure in a control.
- G1 "k > 0" is checked only as k > 0 on lines with alive > 0 (alive taken from the dump), not k == alive.
- Identity rows: dump file name sets (bin and json) must be equal, bytes compared for `.bin` only; at least one `.bin` is required (else invalid).
- `transparency-off`: return code 0, no PARTICLES line, `particles.effective is False`, `graph.dot` non-empty (empty or missing is invalid) without the two pass names.
- offscreen: a particle of the step-59 dump absent at step 120 counts as failure; dumps of steps 59 and 120 missing is invalid; BOUNCED is checked on every record of every check-frame dump.
- `onscreen` is a control only, not a rig (it is not in `RIGS`); the `RIGS` of the backend are exactly the fourteen rigs of the keys.

## Rule breaches
None known. I did not use `cp`, heredocs, inline interpreter code or any GPU process. The ready scripts were the only long commands (run in background).

## Unsure
- Frozen (e) rig tokens were typed into the test from the brief and into the backend from the same text; real engine option acceptance is pinned only by brief 34's doctest n (CPU).
- `tools/f16_particle_collision_check.py` `evaluate_offscreen`: absent-at-step-120 treated as failure (lifetime 240 steps makes it unreachable on the real rig).
- The 8-evaluated-particle coverage rule assumes a dump at every stepping frame (`--debug-particles 1`); a real run with fewer dumps would be reported invalid.

## Needs the GPU
The fourteen keys on the device and the two controls failing as required (`restitution-1` on two fixtures, `onscreen`); the `rest-strict` local patch (orchestrator's); that the backend and `tools/f16_check.py --run` work together on a real run within 300 s; that the frozen outputs (check line, report fields, dump files, graph, CLI `--dump-steps` output) match a real engine run (brief 34's doctests pin them on the CPU only); run-to-run byte identity of the dumps.

## Ready output
```
f16_ticket_ready: 19:41:42 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 19:41:42 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 19:41:42 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 19:41:43 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 19:41:43 ctest release
f16_ticket_ready: 19:45:07 ctest asan
f16_ticket_ready: 19:49:39 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 34b: GREEN at 8e954f0dd9
```
