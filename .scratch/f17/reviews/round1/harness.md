# Round 1 — resolution note of the lane `harness`

Tickets revised: 00a, 00b, 01, 02, 09a, 09b, 09c, 09d. Tickets added: 08d, 09f, 03c. Written on 2026-12-13 against the tree
merged with the current F16 branch. Nothing was built or run except the linter.

## 1. Assigned open items

- H1 — fixed in 00a, 00b, 09a: the machine fields of a gate are read by `phase_brief.brief_block` (00a) and by the manifest
  (00b); 09a adds the mode `control`, which gives every runner gate a uniform `control_argv` with `control_expect_exit` 1.
  The gates of 90–96 belong to the closure lane.
- H2 — fixed in 00a: `{OUT}` and `{NPY}` are resolved (see E10).
- H3 — fixed in 00a, 00b, 01, 02, 09a, 09b, 09d, 08d, 09f, 03c (09c already was): step 1 writes a stub plus the tests, the
  red is `FAILED <n>` by value with the count stated and a "test passes against the stub" stop.
- H4 — fixed in 02 and 00a: ticket 02 adds the helpers `f17_add_doctest` and `f17_add_python` that register
  `f17_<id>_doctest` (with a guard against a filter that matches no case, itself proven by `f17_02_zero_case_line`) and
  `f17_<id>_python`; 00a maps a ticket's tests to those ctest names. Every "Done when" of this lane quotes ctest names.
- H5 — fixed in 00a, 00b: both state that the orchestrator applies them (protected files), as before.
- H6 — fixed in 00a: id pattern `^(B0|\d\d[a-z]?\d?)$`, phase parameter in `f16_brief.py`, `f16_ticket_ready.py`,
  `f16_writer_audit.py`. The list of literal `f16` places was incomplete in round 0: `red_record()`, the default of
  `--phase-ref` and the call of `read_from_phase` are now listed, each with an anchor.
- H7 — fixed in 00b and 09a: 00b generates `tools/f17_thresholds.json` from the gate objects (`threshold` text plus a new
  optional machine field `threshold_value`); 09a passes the values to the evaluators as `context["thresholds"]` and refuses
  a `threshold` field in a key. Needs request R-2 below.
- H8 — fixed in 09c: verified in `src/core/launch_options.cpp` (`if (!arg.starts_with("--")) continue;`), stated as a limit.
- H9 — fixed in 00a: verified in `CMakePresets.json` and `tools/f16_user_presets.py`: `f16-writer`, `f16-writer-asan`,
  `f16-reference` keep their names; no preset builds a Debug application.
- H10 — not mine (tickets 92, 92b). Superseded by section 5: 09b has no harvest of its own and no `--harvest-arg`; it
  starts the targeted update tool of ticket 92b.
- H11 — fixed in 09c, 01, 00b as far as reading the source can: the four parser messages of 09c are quoted from the source;
  the merge subject is corrected in 00b (the history does not follow the protocol text: 116 of 195 first-parent merges match
  `^<id>: merge.*\(written, not verified\)$`, 12 carry the exact text); the lock handling of each baseline script is read
  and corrected in 01. Still unverified: section 3.
- H12 — fixed in 09d: the bias `L·sqrt(1 − 1/n²)` is derived (variance of n equally spaced points), exported as
  `segment_bias(n)`, applied by `validate_segment(..., subframes=n)` and tested on two more cases (n = 4, n = 64) whose
  literals come from standard-library commands. It holds only for samples spaced by 1/n of the interval: request R-7.
- F4, M3 — fixed in 09a: output kind `sequence` (`--capture-linear-sequence <folder>/sequence`, field `sequence_frames`, the
  file count checked after the run). 09e is not mine: request R-6.
- M11 — fixed in 09a: `planned_bytes(spec)` and the lines `BYTES <key> <n>` / `TOTAL BYTES <sum>` of `plan`; the result file
  records planned and written bytes. Ticket 95 sums by calling `plan` (request R-9).
- E1 — fixed in 09f: keys `chain-absent` (CHN-2), `chain-exposure-*` (CHN-3), `chain-fixture-<f>` (CHN-10) and the command
  `identity` (CHN-1), with the argv each gate object should carry (request R-4).
- E2, M8, G9 — fixed in 08d: `tools/f17_fixtures.py`, `fixture(name, width, height) -> dict`, tied to ticket 08a by an
  exported points file (request R-3). The rehearsal-record sentence of G9 is already in rule R4.
- E10, G8 — fixed in 00a: `resolve_argv` handles all eight placeholders; `{NPY}` is the twelve elements `uv run --offline
  --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I`, the only interpreter line the configure probe
  of `tests/CMakeLists.txt` proves.
- G2 — fixed in 00a: `{APP_DEBUG}` = `<debug build>/phosphor`, option `--debug-build` (default `build/f17-debug`, a folder
  the orchestrator configures: no preset builds a Debug application). Ticket 46 still has to use it (request R-8).
- G14 (runner parts) — fixed in 09a, 09c: control tokens REPLACE an option (no command of the runner holds an option twice;
  09c prints a `NOTE` line for a repeated option); `--capture` records the last frame (anchor in `src/app/engine.cpp`);
  every capture runs before any evaluation; a key that needs numpy declares it and the runner refuses to start without it.
- B4 — fixed in 03c: `tools/f17_presets.py`, rows `native`, `temporal` (a), `denoised` (b) at 2560×1440 → 3840×2160. One
  point stays open: section 3, U-9.

## 2. Requests

- R-1 (rule R3 / ticket 03a, names). This lane adds NO corruption name. It uses `identity-offset` and `fixture-shift` (09f)
  and the existing option `--debug-exposure-corrupt`. Ticket 03a must accept the fixture name `impulse-sweep` and the six
  argv lists of the keys `chain-fixture-<f>` (`... --post-fixture <f> --capture-linear-frame 0 --capture-linear-signal
  post-input`).
- R-2 (`TEMPLATE.md`, `conventions.md`, all lanes). Add to the gate object the optional field `"threshold_value"`: "the
  machine value of the threshold (a number, or an object of numbers per row), copied from the rehearsal record when the
  ticket is frozen; `threshold` stays the text". Runner keys carry no `threshold` field (09a refuses it): tickets 15, 27, 37
  and every other key module read `context["thresholds"][<gate id>]`.
- R-3 (ticket 08a). (a) Define `impulse-sweep` exactly as section "Definitions" of ticket 08d: 8 × 8 grid, pitch 88 px,
  origin `(W // 2 − 308, H // 2 − 308)`, impulse `i` at row `i // 8`, column `i % 8`, shifted right by `i / 8` px = the
  whole shift `i // 8` plus the fraction `(i % 8) / 8`, written with bilinear weights on two pixels, colour (1024, 512,
  256), distance 6 m, motion 0. If 08a chooses otherwise, 08d follows 08a (its step 1 stops). (b) Export the literal points
  of its doctest as `tests/f17/08a_fixture_points.json`: `{"points": [{"fixture", "width", "height", "x", "y", "color":
  [r, g, b], "distance", "motion": [mx, my]}]}`, at least one point per fixture, decimal literals with 9 significant
  digits, and read the same file in its doctest (`PHOSPHOR_SOURCE_DIR` is already defined for `phosphor_tests`). If the
  planner prefers the reference first, invert it: 08d owns the file and 08a reads it; one line of each ticket changes.
- R-4 (tickets 07b, 08b). Add `blocked_by` 09f and take the gate `argv` / `control_argv` of the table "What the gate
  objects call" of ticket 09f for CHN-1, CHN-2, CHN-3 and CHN-10. For CHN-10: six fixtures (with `impulse-sweep`), and the
  threshold of `gamut-chart` is no longer open: "0 pixels outside the two admitted half values per component (nearest, or
  toward zero), computed by `evaluate_fixture` of ticket 09f". CHN-2 needs the orchestrator to run
  `tools/f17_chain_check.py baseline-dump` once (the dump lives in `build/f17-chain-baseline/`, outside the manifest of
  ticket 01).
- R-5 (every lane with runner keys). Key format of 09a: fields `gate, owner, argv, outputs, controls, cpu_controls, needs,
  numpy, timeout, sequence_frames, evaluate`; no other field. A `linear` key states `--resolution` and
  `--capture-linear-frame`; a key whose evaluator imports numpy sets `"numpy": True` and its gate `argv` starts with
  `{NPY}`; a key that reads a sibling's capture lists it in `needs`; an extra output file uses the element `{FOLDER}`; a
  control that must end with a non-zero exit is `{"argv": [...], "expect_exit": n, "expect_regex": "..."}`. Gate commands
  call `tools/f17_check.py run ... --wait-lock` and are never wrapped in `gpu_lock.py` or `heavy_lock.py`.
- R-6 (ticket 09e, tickets 27 and 37). Rule R4: a reference is one engine-accumulated capture. Remove "the exported
  sub-frames are averaged by tools/f17_accumulate.py" and the `mean` step of smoke CHN-S6; 09e depends on 09d only for
  `disc` and `segment`. Tickets 27 and 37: replace "the runner cannot capture a sequence" and `mean_of` by the accumulated
  capture, or by the output kind `sequence` where consecutive frames are really needed.
- R-7 (ticket 09e and the owner of `shutterSampleOffset`). State the shutter sample times as `(i + 0.5) / n` of the open
  interval (or any equal spacing of `1 / n`); only then may a gate pass `--subframes n` to `f17_accumulate.py segment`.
- R-8 (ticket 46). Gate LNS-R2: `argv` starting with `{APP_DEBUG}`; the orchestrator builds `build/f17-debug`.
- R-9 (tickets 90, 93, 94, 95, 50). 50 and 93: `blocked_by` 03c and `f17_presets.preset(<name>)`; 50 drops its own
  `PRESET_ROWS` and reads the reconstruction and render size in the first report (section 3, U-9). 95: the disk budget is
  the last line of `tools/f17_check.py plan` and of `plan --variant apple9`; ticket 95 decides the lock policy of its own
  battery (the F16 battery's weight-2 hold is not copied by 00a/00b). 90: may call `tools/f17_chain_check.py identity`.
- R-10 (`conventions.md`). (a) Placeholder table: add `{APP_DEBUG}`; say that `{OUT}` may start an element (`{OUT}/x`) and
  that `{NPY}` is the mitsuba + numpy line. (b) "Test names": mention the helpers of ticket 02 and the second-file name
  `f17_<id>_python_<stem>`. (c) Locks, one sentence: "a correctness run takes `tools/gpu_lock.py` only; `heavy_lock.py`
  weight 2 only for a ticket that needs `quiet-window`". (d) Merge subject of a ticket on `phase/f17`:
  `<id>: merge <free text> (written, not verified)`.
- R-11 (planner / owner). `tools/f16_ticket_ready.py` requires one fixed co-author line (the constant `CO_AUTHOR`, one
  model). 00a relaxes it for phases other than `f16` to "starts with `Co-Authored-By: Claude `, same address". Confirm, or
  name the line F17 writers must use.
- R-12 (decision D17). Row (b): the F13 policy runs the custom Float32 path when `--lighting-denoise metalfx` is asked.
  Say whether row (b) is then "the custom fallback" or needs a flag; 03c writes the row without a diagnostic flag.

## 3. Statements still unverified

- U-1 — doctest prints `test cases: 0 |` (with padding) for a filter that matches nothing: ctest `f17_02_zero_case_line`
  (ticket 02, step 1) fails otherwise.
- U-2 — a copy of the reference binary starts with four files (`phosphor`, `image_diff`, the metallib, the archive): the
  start command of ticket 01, step 2.
- U-3 — the `--only` lists of `tools/f16_check.py` for the baseline (steps 18.1 and 19.1 of the F16 battery plan) and the
  red keys of `f15_check` at the F16 merge commit: `python3 -I tools/f16_battery.py plan` and row 8.2 of the F16 record,
  read by the orchestrator in ticket 01, steps 3 and 4. The merge sha and the durations stay `open:` there.
- U-4 — the words the log uses for the Apple9 family: first log of ticket 01, step 3.2.
- U-5 — `SDL_MAC_BACKGROUND_APP=1` and `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0` do not change a capture and do not break the
  input-injection step of `tools/visual_check.sh`: the A/A rerun of ticket 01, step 5.
- U-6 — the Graphviz dump is byte-identical between two runs of one binary: `f17_chain_check.py baseline-dump` (ticket 09f)
  exits 1 otherwise; and no existing label starts with `Post ` (`rg` over `src` found none; step 4 of 09f).
- U-7 — a write to an RGBA16Float texture stores the nearest half or the half toward zero and nothing else: gate CHN-10
  itself (a third value fails it; then the admitted set of `evaluate_fixture` is wrong, not the engine).
- U-8 — `uv` provides numpy offline on the device for the runner (`{NPY} tools/f17_check.py run`): the first run of gate
  CHN-10; the runner exits 2 with a message when numpy is missing.
- U-9 — what row (b) of 03c renders (denoised scaler or custom fallback) and that the three rows render 2560 × 1440: the
  first report of key `fused-baseline-denoised` (key of ticket 50, gate FUS-0 of ticket 50b).
- U-10 — the bias of a real shutter accumulation equals `segment_bias(n)`: the analytic validation of ticket 09e (tier B
  of D15), once R-7 holds.
- U-11 — `{TESTS}` and `{ARGS}` live in `<writer build>/tests/`: step 6 of 00a (render and validate one real brief) and
  step 2 of 09c.
- U-12 — the exported points file of 08a exists in the form of R-3: step 1 of 08d stops otherwise.

## 4. Counts

- Tickets changed: 8 (00a, 00b, 01, 02, 09a, 09b, 09c, 09d). Tickets added: 3 (08d, 09f, 03c).
- Gates declared by this lane: 1 (CHN-0, ticket 01) — with argv: 1, without: 0. Ticket 09f declares none and supplies the
  argv of four gates of other lanes (CHN-1, CHN-2, CHN-3, CHN-10: request R-4).
- Thresholds still `open:`: 1 (CHN-0: the number of files verified, printed by `f17_baseline.py write` on the device).
  Other `open:` statements that are not thresholds: in ticket 01 the merge sha, the durations and the two `--only` lists;
  in ticket 03c what row (b) renders.
- Tests: 02 has 4, 00a 11, 00b 10, 01 7, 09a 17, 09b 10, 09c 7, 09d 10, 08d 9, 09f 11, 03c 7.
- Linter (`python3 -I tools/phase_plan.py lint --anchors`): no problem names a file of this lane.

## 5. After the independent review (2026-12-13, second pass)

Every finding of the eleven review files has its line in the section `## Resolution` of that file. Sections 1 to 4 above
describe the first pass; where this section differs, this section holds.

### 5.1 What tickets 92 and 92b may rely on (pipeline script; reviews 09b-r1 B1, 92-r1 B1, B2, M1)

The first form of this pass made the smoke only RECORD the archive misses. That left the unit test `pipelines script` of
every effect ticket red until ticket 92 (ticket 45 and `map.md` count on the smoke harvest), and the closure lane had
meanwhile written ticket 92b with a tool for the smoke to call. Ticket 09b is aligned with ticket 92b:

1. `tools/f17_smoke.py` never starts `tools/harvest_pipelines.sh`, passes no `--harvest-pipelines` option and never writes
   `shaders/pipelines.mtl4-json` itself. The options `--harvest-arg` and `--harvest-script` of round 0 are gone.
2. When every smoke run of the ticket passed, and still inside its one `gpu_lock.hold`, it starts ONCE
   `[sys.executable, "-I", "tools/f17_pipeline_harvest.py", "add", "--binary", <resolved binary>, "--ticket", <id>,
   "--lock", "held", "--out", "<smoke folder>/harvest"]`; output in `<smoke folder>/harvest.log`. It relies on exactly
   this of ticket 92b: those four options; exit 0 = written or unchanged; exit 3 = the ticket has no row (smoke passes,
   `harvest.status` `skipped`); any other status = smoke exit 6 with `HARVEST FAILED (exit <n>)`; a last line that starts
   with `pipelines script: `, which the smoke prints unchanged. With `--lock held` the tool of 92b must take no lock, and
   its process guard, if it has one, must not count the smoke's own children. The step-5 stop of 09b compares these with
   the text of 92b.
3. The tool is not started when a run failed (`pipelines script: not updated (smoke failed)`) or with `--no-harvest`.
4. Neither tool commits. After a line `changed` the orchestrator commits the script on the phase branch and rebuilds
   before the next merge. Ticket 09b does not define the subject of that commit: the closure lane should (ticket 92b or
   its note), and ticket 92's `blocked_by` reason for 09b ("the smoke tool regenerates the pipeline script") should read
   "the smoke starts the targeted update of ticket 92b at each merge".
5. 09b is now `blocked_by` 92b (the graph stays acyclic: 92b is blocked by 02, 03a, 04, 09a, 09c). Tickets 07b and 08b
   have rows (`chain`, `fixture`) and are not blocked by 09b today: their first smoke needs both 09b and 92b.
6. Archive misses: a smoke run and every process of the runner (09a) pass the miss line as an allowed error line (5.2).
   `smoke.json` records per run `"archive": {"hits", "misses", "unavailable", "missed": [labels]}`; `results.json` of the
   runner records `archive_misses` per key. Neither judges a miss: whether the archive serves a row is the evaluators of
   the keys `archive-<row>` of ticket 92b, which read the counts of the report. The runner has no strict option (a first
   form had `--strict-archive`; no ticket called it).
7. `tools/f17_smoke.py plan --ticket ID --argv-json FILE` gives the smoke argv of a ticket for `{ARGS}`.
8. Decision D19 needs no change: "regenerates the pipeline script in the same run" now means the targeted update.

### 5.2 A defect found while fixing 09b B1 (not in any review)

`run_checked` fails a log that holds `error:` at a word boundary when the expected exit is 0
(`tools/run_checked.py`: `...|Metal Validation Error|\berror:`), and an archive miss is logged as
`[INFO] [...] .../pipeline_cache.cpp:<n>: Pipeline archive miss: <label> (Failed with error: ...)`. So a device run with
the archive on that requests a pipeline the archive lacks FAILS in `run_checked`, as in F16 ("any other archive miss
still fails the capture", `tools/f16_check.py`). The smoke of a ticket that adds a pipeline always runs on an archive
built before the update of the script, so without a provision each such smoke would be red for this reason alone. Fixed
in 09a and 09b: both pass the miss line as `allowed_error_lines` (the practice of `tools/f13_f14_check.py` for its
API-validation cases); any other `error:` line still fails. Not covered: an application command that `tools/f16_gates.py`
runs directly (an `{APP}` row of the manifest) goes through `run_checked` without an allowed line; such a row is green
only on a build whose archive holds every pipeline it requests, that is after the script update of its ticket is
committed and built, and with an option set some row of ticket 92b harvested (ticket 92b prints `UNLISTED` otherwise).

### 5.3 Requests to other lanes that follow from the review

- R-13 (tickets 34, 35b, 36, motion-blur lane). The smoke gates MBL-S1 … MBL-S6 and MBL-S8 name fixed capture paths
  (`build/f17-smoke/<id>-s<n>.pfm`). 09b now refuses an output option whose value does not start with `{OUT}/` (exit 2,
  `gate <id>: <option> must write under {OUT}`): write `{OUT}/<file>.pfm`.
- R-14 (tickets 22, 25, 32; dof and motion-blur lanes). List the probe ctest (`f17_22_msl_math`, `f17_25_msl_math`,
  `f17_32_msl_math`) as a test id of the JSON block (level L0, with a mutant), as tickets 11, 34 and 51 do, and register
  it with `f17_add_msl(<id> <stem> <file>)` of ticket 02. `phase_brief render` (00a) refuses a ticket whose text names a
  `f17_<id>_msl_<stem>` that is not a test id; the generated brief keeps probe ctests out of `red.tests`.
- R-15 (ticket 07b, engine lane). (a) Gate CHN-1: `argv` and `control_argv` gain the last element `"--wait-lock"` (table
  of ticket 09f); (b) its control text must read "the `.png` of `sponza-d2` differs (`image_diff` exit 1) and its `.pfm`
  stays equal": the `.pfm` is the scene radiance captured before the post chain and cannot show `identity-offset`.
- R-16 (tickets 15 and 37). Quote the byte sum and write the argv file of your own keys with
  `tools/f17_check.py plan --owner <id> --argv-json <file>`: the unrestricted `plan` sums every registered key.
- R-17 (ticket 37 or 38, motion-blur lane; planner) — review 09d-r1 M1, OPEN. No ticket calls `validate_segment`. Either
  a reference-validation key whose evaluator calls `validate_segment(image, predicted, tolerance, background,
  subframes=64)` on a moving-point reference, with `blocked_by` 09d, or the decision that shutter references have no
  analytic check (then the segment half leaves 09d and D15 changes).
- R-18 (`conventions.md`). (a) Placeholder table: add `{DEBUG_DIR}` (the Debug build folder, may start an element; asked
  by the grading lane, resolved by 00a); ticket 46 may then write `{DEBUG_DIR}/shaders/hot-reload-probe.metallib`.
  (b) Rule R7, "never wrapped in a lock tool": add "by a ticket or a person; the gate runner of ticket 00b holds the
  shared lock outside the gate's time limit and hands the command a private lock file". (c) The Debug configure command
  is `cmake --preset f16-reference -B build/f17-debug -DCMAKE_BUILD_TYPE=Debug` (offline dependency cache), not a plain
  `cmake -S . -B`.
- R-19 (ticket 95 / orchestrator). Tickets 02, 00a and 00b are applied by the orchestrator on the phase branch, in that
  order, without a brief and without a ready record (02 before the phase parameter exists; 00a and 00b change protected
  tools). The first ticket with a generated brief is the first one after them.
- Answers to the lanes' requests to this lane: bloom 8 — done in 00b (`"threshold_value": null` or no field gives
  `value: null`, never a `check-thresholds` problem; test added); bloom 9 — done in 02 (`f17_add_msl`); dof 4(a) — done in
  00b and 09a (`threshold_value` may be an object per row, handed to the evaluator unchanged); dof 4(b) — a record field,
  rule R4, not a harness matter; dof 4(c) — stated in 09a (bytes, file names and counts do not depend on the signal);
  dof 6 — `quiet-window` stays a mark of the ticket (rule R7: such a ticket holds only timing gates); grading 4 — done in
  00a (`{DEBUG_DIR}`); grading 5 — noted in 09f (ticket 90 may run `identity` on a tip that holds ticket 46).

### 5.4 More statements still unverified

- U-13 — `cmake --preset f16-reference -B build/f17-debug -DCMAKE_BUILD_TYPE=Debug` configures the Debug folder offline
  (command-line `-B`/`-D` override the preset): `build/f17-debug/CMakeCache.txt` after the configure command (00a).
- U-14 — the probe `tests/f17/msl/02_probe.metal` compiles with `-Wall -Werror`: ctest `f17_02_msl_probe` (ticket 02,
  step 1 stops otherwise).
- U-15 — `identity-offset` changes at least one 8-bit pixel of the presented `sponza-d2` image: the first device run of
  the control of CHN-1 (09f states the stop).
- U-16 — settled by reading, no longer open: a busy shared lock makes `tools/f13_f14_check.py` end with status 1 and the
  line `F13/F14 run stopped: another cooperating Phosphor GPU verification owns the lock` (the error is caught and
  printed; the function ends with `return 0 if selected_evidence_complete else 1`; no path returns 4, so the retry loop of
  `tools/f16_corpus_freeze.sh` never fires). Ticket 01 says what the orchestrator does then.
- U-18 — the interface of `tools/f17_pipeline_harvest.py add` is the one of 5.1, point 2: ticket 92b was being written
  while 09b was aligned with it (step 5 of 09b stops on a difference).
- U-17 — the number of models `tools/f16_apple9.sh --corpus build/khronos-corpus` runs (24 in the F16 record): the count
  of `corpus` lines of `steps.txt` (ticket 01, step 4).

### 5.5 Counts after the second pass

- Review findings: 39 (6 blockers, 12 majors, 21 minors). Fixed: 38. Rejected: 0. Open: 1 (09d M1, request R-17).
- Tests: 02 has 5, 00a 14, 00b 15, 01 8, 09a 20, 09b 16, 09c 8, 09d 10, 08d 9, 09f 14, 03c 7.
- Linter (`python3 -I tools/phase_plan.py lint --anchors`): 0 problems (94 tickets at the last run).
