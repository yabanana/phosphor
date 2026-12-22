```json plan-ticket
{
 "id": "42",
 "title": "A requested self-check that never ran is a failure",
 "epic": "R2",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [],
 "needs": ["owner","gpu-window"],
 "decisions": ["D15"],
 "lane": "options-and-report",
 "owns": ["src/diagnostics/self_check.h","src/app/engine.cpp","src/app/engine.h","tests/test_self_check.cpp","tests/CMakeLists.txt"],
 "shares": ["src/app/engine.cpp","src/app/engine.h","tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/app/engine.cpp","find":"if (gpuSceneChecks_ > 0) {","why":"the summary line that disappears with zero checks"},
  {"file":"src/app/engine.cpp","find":"if (meshletChecks_ > 0) {","why":"same for the meshlet check"},
  {"file":"src/app/engine.cpp","find":"if (visibility_ && options_.debugVisibility) {","why":"a check without a counter"},
  {"file":"src/app/engine.cpp","find":"void Engine::finishBenchmark() {","why":"where the verdict is formed"},
  {"file":"src/app/engine_f16_decals.cpp","find":"bool Engine::checkF16Decals(u32 slot) {","why":"a check frame can report \"absent\""},
  {"file":"src/app/engine_f16_particles.cpp","find":"bool Engine::checkF16Particles() {","why":"a check frame can print nothing"}
 ],
 "tests": [
  {"id":"rf.42.missing","level":"L1","mutant":"return an empty text for requested with zero performed: the row (true, 0) no longer gives the FAIL line"},
  {"id":"rf.42.silent","level":"L1","mutant":"return the line whenever the check is requested: the row (true, 3) must be empty, because tools/visual_check.sh accepts a fixed list of lines"}
 ],
 "gates": [
  {"id":"RF42-1","level":"L2","metric":"exit status of --debug-gpu-scene 100 with --frames 8 --warmup 0","threshold":"exit 1 and the line SELF-CHECK gpu-scene | performed 0 | FAIL","control":"the same command with --debug-gpu-scene 4: exit 0, two GPU-SCENE frame lines, no SELF-CHECK line"},
  {"id":"RF42-2","level":"L2","metric":"exit status of a run whose only lobe-guide check frame is skipped: --scene procedural --bench 2 --material-scenario specular-grid-sun --render-path visibility --geometry-path mesh --lighting legacy --reflections ssr --frames 1 --warmup 0 --debug-lobe-guide 1","threshold":"exit 1, a LOBE-GUIDE SKIP line and SELF-CHECK lobe-guide | performed 0 | FAIL","control":"the same command with --pipeline-sync: exit 0, one LOBE-GUIDE PASS line, no SELF-CHECK line"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L02-02 | S2 | P1 | contract change (exit status and one output line) | acceptance run on the real parser; missing execution read from source |

## Objective
A benchmark run that requested a periodic self-check and performed none of it exits 1 and names the check.

## Evidence
- `src/app/engine.cpp:1236` and `1257`: the `GPU-SCENE checks` and `MESHLETS checks` lines are printed only with more than zero checks. With N larger than warm-up plus frames nothing is printed and the exit status is 0.
- `engine.cpp:1230-1232`: RT prints `FAIL` with zero checks, but does not set `exitCode_` either.
- `engine.cpp:2283`: `--debug-visibility` runs only when `visibility_` exists. Before ticket 15 a forward run accepts the option and performs nothing.
- `engine.cpp:1719-1720, 1917` and `1929, 1948`: `--debug-gpu-scene-corrupt` and `--debug-meshlets-corrupt` act only in check frames. Without the matching period they do nothing, exit 0. `tests/test_launch_options.cpp:467` and `665` accept them alone, as a parsing test.
- `src/app/engine_f16_decals.cpp:158-165`: a check frame whose pass was absent prints `absent` and is "never a pass", yet a run of only such frames exits 0.

## Contracts
- Check frames, lines and failures of runs that perform at least one check stay byte-identical. `tools/visual_check.sh` accepts a fixed list of lines, so a passing run must print nothing new.
- `--debug-opaque-depth N` with N beyond the run is a supported use: `tools/f16_band.py:49-50` lists it among the options that force the presence of a pass and run no check. It stays outside this rule.
- `--debug-meshlets-corrupt count` is read without `--debug-meshlets` by `src/app/engine_f16_oit.cpp:626`: refusing it in the parser would remove a working use.
- The rule applies to runs with `--frames`. An interactive session has no planned number of frames.

## Solution
- One portable function, `std::string selfCheckMissingLine(std::string_view name, bool requested, u64 performed)`: `SELF-CHECK <name> | performed 0 | FAIL` for a requested check with zero performed, an empty text otherwise.
- `finishBenchmark` calls it for eight checks, prints a non-empty line and sets `exitCode_ = 1`: GPU scene, meshlets, RT, lighting, visibility, lobe guide, particles, decals. A corruption of GPU scene or meshlets counts as a request, except `count`, `tcount` and `ocount`.
- A failed check already sets the exit status where it runs (`engine.cpp:2272-2305`, `2517`), so the function does not need the number of failures.
- One new counter, in `DirectLightingPasses`, for the lobe guide: a skipped check frame does not count; the `guide not allocated | PASS` verdict of a featureless scene does, because runners rely on it. The others exist: `visibility_->checkCount()`, `particles_->checks()`, `decals_->totals().checks` and four members of `Engine`.
- Rejected: a tally type with a three-valued verdict. "Failed" would repeat an exit status that is already set.
- Rejected (D15, option B): refusing in the parser. It cannot see "absent" passes or a period beyond the run without repeating the frame arithmetic of the engine.

## Removable
Nothing. The RT summary line keeps its text.

## Callers, dependencies, risks
- Census of 568 distinct recorded command lines: periods larger than warm-up plus frames occur 0 times for the eight checks (122 uses in total). Runners that build their argv at run time are not covered by it.
- Lighting is checked when a frame slot is consumed again (`engine.cpp:2515`). A check frame among the last frames in flight is never consumed: `--debug-lighting N` with N equal to the total number of frames performs zero checks. The new FAIL is correct; step 2 lists such commands first.
- A scene without emitters performs no particle check. A run that asks for `--debug-particles` there will fail: intended, and to be told to the owner with D15.
- Ticket 72 moves the self-checks out of `Engine` and is blocked by this one. If the owner declines D15, this ticket is closed as declined and 72 moves the present behaviour.

## Metrics
- Checks whose absence is silent: 7 of 8 → 0. RT reports it but exits 0.

## Steps
### Step 1 — Missing check
- **Do:** create `self_check.h` with a stub that returns an empty text, and `tests/test_self_check.cpp` with the four rows: requested or not, 0 or 3 performed.
- **Red:** `rf.42.missing` gets an empty text for (true, 0).
- **Green:** `phosphor_tests -tc="RF 42:*"` passes.
- **Stop if:** never at this step; it has no caller.
### Step 2 — Engine
- **Do:** list the commands of the active runners that use one of the eight options with a period above warm-up plus frames minus the frames in flight; then add the counter and the calls.
- **Red:** gate RF42-1 on the base binary exits 0.
- **Green:** `metal_syntax_check` passes, and the CPU tests of the runners pass unchanged.
- **Stop if:** a runner relies on exit 0 with zero checks: add it to the contract list or change its command, with the owner informed.

## Verification
- CPU: the four rows are the complete domain of the rule: only `performed == 0` is distinguished.
- Device (coordinator): RF42-1 with its control; one existing negative control per check still exits 1; `tools/visual_check.sh` shows no new message.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` reports 0 failures and `metal_syntax_check` exits 0.
2. The coordinator records RF42-1 and the negative controls.
3. D15 is decided by the owner. Until then the current exit status stays.

## Rollback
Revert the engine commit; the header can stay without effect.

## Out of scope
- Refusing contradictory options: 43. Extracting the self-checks: 72. Opaque depth: contract above.

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `rf.42.missing`, row (true, 0).
- Command that proves the ticket is written: `ctest --test-dir build/linux -R phosphor_tests` and `metal_syntax_check`.
- Stops: a runner that relies on a silent absence.
