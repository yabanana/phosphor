# Brief 32b report (runner side of ticket 32)

Status: written, ready script GREEN at c64556ef9a (before this report commit).

## Steps and commits
1. Red 63e086fe55: backend stub (`RIGS = {}`, `build_command` returns `[]`, `main` returns 2), wrapper, Python test (57 tests), `tests/f16/32b.cmake`. `--red`: "recorded 1 failing tests at 63e086fe55". Failing messages seen from the test run on the stub: `AssertionError: Lists differ: [] != ['/var/folders/.../fake-renderer', '--scene', ...]` (test_command_for_every_rig, rig orbit); `AssertionError: 2 != 1` (test_summary_line_absent_or_doubled_is_gate_failed); `AssertionError: 2 != 3` (an invalid-run case).
2. Backend d398b507: full `tools/f16_particle_order_check.py` (rig table, command, log parsing, invalid-run rules, gates G1-G9, summary.json, crash handling). 56 of 57 tests passed (registry test needed step 3).
3. Key module c64556ef: `tools/f16_keys/32.py`, twelve script keys, ACTIVATES = list(KEYS). All 57 tests pass.
4. This report. Ready script run in full once at c64556ef9a: GREEN.

## Deviations
- None from the brief. Choices where it was silent: when the base run of `rt` / `overflow` is invalid the main run is skipped (verdict 3, reason starts "base run"); the K <= 1 void-control rule looks only at lines that have a `slices K` sort field (a Sorted rig with no sort fields is gate failure through G2, not invalid); `summary_line` is true when the log has exactly one summary line equal to `checks n | failures 0 | PASS`; the single stderr line of a crash has newlines collapsed; the sort regex of the brief has groups 9 and 10 for K and M (first attempt used 10/11, fixed before the step 2 commit).
- Rule breaches: none that I know of. The only extra command was one more run of the unit test on the stub to read three failure messages (allowed form). No heredoc, no GPU process, no cp / chmod.

## Not sure of
- `tools/f16_particle_order_check.py` `SORT` regex and `parse_check`: the sort part is recognized by the prefix `sort `; the real engine log was never seen (brief 32's `particle_order_reference.cpp:110-116` strings were read and agree).
- `order_problems`: alive = size of `pool-<f>.bin` / 48 as the brief states; if the real pool dump holds the whole capacity, this fails on the device (needs the GPU to confirm).
- Test line numbers in tracebacks looked larger than the file's length; the test passes, so ignored.

## What 33b must change in this backend (restoring the default ordering)
- `RIGS["default"]`: `remove: ["--particle-sort"]` stays valid as a launch form, but `mode` must become `sorted` (sort field `sort ok (slices K, control M)` with the permutation checks, `particles.sorted` true, `slices` 1024, order files required); drop the "no order-*.bin" rule and probably the graph rule (`graph`: the default graph then contains `Particle order`) for that rig, or change it to require it; the key name `particles-pool@sort-default` and the test cases `test_default_*` / `good("default")` flip accordingly. `sort-off` is unchanged.

## Needs the GPU
The twelve keys on the device; the `no-clear` local patch (orchestrator's); that the backend and `tools/f16_check.py --run` work together on a real run within 300 s; that the frozen outputs (check line, report fields, dump files, graph labels) match a real engine log, report, dump and graph.

## Ready script output
```
f16_ticket_ready: 19:37:18 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 19:37:18 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 19:37:18 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 19:37:18 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 19:37:18 ctest release
f16_ticket_ready: 19:40:47 ctest asan
f16_ticket_ready: 19:45:33 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 32b: GREEN at c64556ef9a
```
## For 33b (addition)
- `late-async` treats any fallback draw as an invalid run; if 33b's draw requests render pipelines at the late activation that rig must exempt them, as `tools/f16_decal_mask_check.py` does for its no-sync rig.

## Merge-review fix (F1)
Commits: fd916059 `32b: graph rule cases (red)`, 835c4469 `32b: G8 matches the pass node only (graph_has_pass)`.
Red evidence (run before the fix, 60 tests, 5 failures): test_order_resource_without_the_order_pass_is_accepted (sort-off, default), test_particle_step_only_as_a_resource_name_prefix_is_gate_failed (sort-off, default), test_pass_name_that_only_starts_with_the_wanted_name_does_not_count. After the fix: 60 tests OK.
Fix: `graph_has_pass(text, name)` matches `^\s*p\d+ \[shape=box, label="<name>\\n` (multiline) and is used for both `Particle step` and `Particle order`; the test's fake graphs are built from the two node forms.
Quoted lines of `src/rendergraph/graph_dump.cpp`:
- pass node, line 257 + 280: `std::string label = esc(pass.name) + "\\n" + passTypeName(pass.type) + ", " + queueName(pass.queue);` then `return std::string(indent) + "p" + std::to_string(p) + " [shape=box, label=\"" + label + "\"" + ...`
- resource node, lines 322 + 353: `std::string label = esc(res.name) + "@" + std::to_string(v) + "\\n";` then `out += "  r" + std::to_string(r) + "_v" + std::to_string(v) + " [shape=ellipse, label=\"" + label + "\"];\n";`
Ready script after the fix: see the final line below.

Commands run: the unit test (`python3 -I .../tools/test_f16_particle_order_check.py`) several times, the ready script (`--red` once, full once), git add/commit/rev-parse, rg, tail. Not run: any renderer, wrapper, runner, uv test, ctest by hand.
