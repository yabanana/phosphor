# Report 31c (runner side of ticket 31b) — status: written (ready script GREEN at 7b2f8090e9)

## Steps and commits
- Step 1 red, 9ef9ffa7: stub `tools/f16_particle_check.py` (`RIGS = {}`, `build_command` returns `[]`, `main` returns 2), wrapper `tools/f16_particle_check.sh`, full `tools/test_f16_particle_check.py` (61 tests), `tests/f16/31c.cmake`. `--red`: "recorded 1 failing tests at 9ef9ffa7fb" (f16_particle_check_python). Three failing messages of the Python test on the stub: `AssertionError: 2 != 0 :` (11 verdict cases, `main` returns the stub's 2), `AssertionError: 2 != 1 :` (26), `AssertionError: Lists differ: [] != ['BINARY', '--scene', 'procedural', '--ben[729 chars]son']` (the command of a rig; the registry cases failed with `Items in the second set but not the first: 'particles-pool@rt' ...`).
- Step 2, 8753fe2c: the backend (command, parsing, judge, CLI runs, dump comparison, crash rule, summary.json). `python3 -I tools/test_f16_particle_check.py`: 61 tests, only the two registry tests red until step 3.
- Step 3, 7b2f8090: `tools/f16_keys/31b.py` (nine `script` keys, `ACTIVATES = [*KEYS, "pending:PAR-1:31b"]`). `test_f16_particle_check.py` 61 OK; `test_f16_check.py` (65 OK) and `test_f16_keys_31a.py` (17 OK) through `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I <abs path>`.
- Step 4: ready script GREEN (output below); this report.

## Deviations / decisions inside the brief
1. Validity vs verdict of a FAIL: "code 0 with a FAIL check line -> 3" uses the line's verdict (`| FAIL`), as the brief words it. A line whose verdict is PASS but with a field `FAIL` (code 0) is not invalid: gate rule G2 (every field ok) fails it with exit 1 (test `test_a_field_that_is_not_ok_on_a_pass_line_fails`).
2. The CLI and dump comparison (G6, G7) run only when the renderer run and G1-G5, G8 already pass (a gate that already failed by G1-G5 or G8 is exit 1 without starting the CLI). A CLI failure then gives 3.
3. G7 file lists: `dumps_compared` in summary.json names the files compared byte for byte (the last check's `.bin`; for `pause` also `pool-399.bin` and `pool-400.bin`...`pool-429.bin`); the existence and `frame`/`step` checks of every check frame's pair are done for all frames but not listed. The six-key comparison is done for the last check and for `pool-399.json`; the window files are compared by bytes and `"step": 400` only (as the brief words it).
4. A missing CLI-written `pool-s<S>.bin/.json` after an exit-0 CLI run is not specially handled: it raises, and `main` turns it into an invalid run (3).
5. The pause rig runs the CLI for the last step first, then 400 (order of the two runs is mine; the test sorts it).
6. `tools/f16_particle_check.py` and the wrapper are committed without the executable bit (the runner starts it with `zsh`; no `chmod` used).

## Brief vs code
No disagreement found: line formats, report fields and dump names quoted by the brief match `31b-report.md` "Frozen outputs" as implemented. Registry rule `load_registry` accepts module `31b.py` activating 31b-owned keys and the placeholder (checked by the real `load_registry()` in the test).

## Not sure of
- `tools/f16_particle_check.py` `compare()`: the CLI is assumed to create/accept the dump dir (the backend creates `OUTDIR/cli` first) and to write `pool-s<S>.bin/.json` as 31b's report says; only a fake CLI exercised it.
- `judge()`: `particles.check_failures` / `particles.checks` are read from the report as integers (0 when the engine writes them); a real report with the field absent fails the gate (exit 1), not invalid.
- Check-line parsing splits on ` | `; a future FAIL detail containing that separator would be read as malformed (invalid run).

## What needs the GPU (brief item 6)
- The nine keys on the device and the three controls (`order` -> `order`, `seed` -> `state`, `drop` -> `drops`) failing on their field.
- That the backend and `tools/f16_check.py --run` work together on a real run within 300 s (renderer 200 s + 2 x 30 s CLI cap).
- That the frozen outputs match a real engine log, report and dump (31b's doctests pin them on the CPU only), including the CLI's `--dump` files and `TOTALS` line.
- Orchestrator side (not mine): add `tools/f16_particle_check.sh/.py` to `tools/f16_gpu_process_set.json`.

## Ready script (`python3 -I tools/f16_ticket_ready.py 31c --repo <slot>`)
```
f16_ticket_ready: 17:18:13 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 17:18:13 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 17:18:13 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 17:18:13 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 17:18:13 ctest release
f16_ticket_ready: 17:22:54 ctest asan
f16_ticket_ready: 17:28:27 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 31c: GREEN at 7b2f8090e9
```

## What I ran
`python3 -I tools/test_f16_particle_check.py` (several times), the two uv numpy tests above, the ready script `--red` and in full, `git` add/commit/log/status, `rg`, `date`, Read/Write/Edit. No GPU process, no `MTL_*`, no network, no push/fetch/gh, no heredoc, no inline interpreter, no chmod, no `sed -i`. One rule-adjacent event: while the ready script ran I used repeated `rg` scans of the tree as a blocking wait (and plain file reads of its output); the permission classifier denied the last such scan and I did not retry it. The ready run's result was not affected (no write to the slot or build dirs during runs).
