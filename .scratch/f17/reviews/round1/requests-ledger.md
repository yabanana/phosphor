# Round 1 — cross-lane requests ledger (reconciler, 2026-12-17)

Scope: the requests in `reviews/round1/{harness,closure,engine,bloom,dof,grading,motion-blur}.md` (every numbered
request, the numbered requests after the independent review included). These are documents only: no build, no test and no
commit. Only ticket files were edited. Contracts, decisions, `map.md` and the lane notes are left as they are; text proposed
for them is in "For the planner".

Status words: `applied` = already in the target before this pass (the literal found is quoted); `applied*` = applied in
this pass; `superseded` = replaced by the named rule or request; `conflict` = contradicts the named rule or ticket;
`planner` = needs a contract or decision change (see "For the planner").

## Counts

| | harness | closure | engine | bloom | dof | grading | motion-blur | total |
|---|---|---|---|---|---|---|---|---|
| requests | 27 | 9 | 22 | 17 | 14 | 11 | 14 | 114 |
| applied (found) | 19 | 3 | 18 | 8 | 9 | 5 | 7 | 69 |
| applied* (this pass) | 6 | 6 | 4 | 7 | 1 | 3 | 5 | 32 |
| superseded | 0 | 0 | 0 | 1 | 1 | 2 | 1 | 5 |
| conflict | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| planner | 1 | 0 | 0 | 1 | 3 | 1 | 1 | 7 |

Tickets edited in this pass (55): 00a 00b 01 04 05 06 07a 07b 08a 08b 08c 09a 09b 09d 09e 09f 11 13 14 15 16 16b 17 22 24 25
26 27 28 29b 31 32 34 35b 36 37 38b 42 43 45 46 47 48 49c 50b 51 52 53 54b 91 92b 96 P03 P08 P09.

## harness

| id | target | request | status | literal found / note |
|---|---|---|---|---|
| harness:R-1 | 03a | accept `impulse-sweep` and the `chain-fixture-<f>` argv | applied | 03a: `impulse-sweep` in `kFixtureNames`, signal `post-input` |
| harness:R-2 | R7, key tickets | `threshold_value`; keys read `context["thresholds"]` | applied | R7 first bullet; `context["thresholds"]` in 15, 27, 37, 48, 53 |
| harness:R-3 | 08a | define `impulse-sweep`; export `tests/f17/08a_fixture_points.json` | applied | 08a `owns` holds the file (33 points); R7 bullet "The fixture `impulse-sweep`" |
| harness:R-4 | 07b, 08b | `blocked_by` 09f; argv of the 09f table; CHN-10 six fixtures | applied | both list 09f; CHN-2/3/10 argv equal the 09f table |
| harness:R-5 | all key tickets | 09a key format; no lock wrapper around a gate | conflict | the format holds (sweep check 5). It conflicts with R7 "never wrapped in a lock tool": 93 CST-5 and 94 CHN-8d0…8d3, CHN-8e, CHN-8h, CHN-8i start with `python3 -I tools/gpu_lock.py`. See planner item P-1 |
| harness:R-6 | 09e, 27, 37 | one accumulated capture; no `mean` step; no `mean_of` | applied | 09e has no 09d edge; CHN-S6/S7 have no mean step; 27/37 have no `mean_of` |
| harness:R-7 | 09e, 31 | sample time `(i + 0.5) / n` | applied | R7 "Shutter sample times"; 09e Contracts; 31 lines 99–104 |
| harness:R-8 | 46 | LNS-R2 argv starts with `{APP_DEBUG}` | applied | gate dump: `["{APP_DEBUG}", …]` |
| harness:R-9 | 50, 93, 95, 90 | `f17_presets.preset()`; 03c edge; disk from `plan` | applied | 50/93 `blocked_by` 03c; `f17_presets.preset(name)`; 95b sums `TOTAL BYTES`; 90 runs `identity` |
| harness:R-10 | conventions | placeholders, helpers, locks, merge subject | applied | R4 placeholder line has `{APP_DEBUG}`; R7 "merge subject … (written, not verified)" |
| harness:R-11 | planner | co-author line | applied | R7 "starts with `Co-Authored-By: Claude `"; 00a line 258 |
| harness:R-12 | D17 | row (b) | applied | decisions.md "Amended 2026-12-13 (harness request R-12): row (b) is the lit preset as the product runs it" |
| harness:R-13 | 34, 35b, 36 | smoke captures under `{OUT}/` | applied | every `{APP}` L2 argv writes under `{OUT}/` (34 of 34) |
| harness:R-14 | 22, 25, 32 | probe ctest as a test id; `f17_add_msl` | applied* | new L0 ids `f17_22_msl_math`, `f17_25_msl_math`, `f17_31_msl_shutter`, `f17_32_msl_math` |
| harness:R-15 | 07b | CHN-1 `--wait-lock`; control text `.png` differs, `.pfm` equal | applied* | `argv` and `control_argv` end with `"--wait-lock"` |
| harness:R-16 | 15, 37 | `plan --owner <id>` for the sum and the argv file | applied* | 15 `plan --owner 15 --argv-json build/f17-args/15.json`; also 16, 27, 48, 53. 37 already had it |
| harness:R-17 | 37 (or 38) | a caller of `validate_segment` | applied | 37 `evaluate_reference_segment` … `subframes=64`, `blocked_by` 09d; stale text of 09d/09e fixed (closure:3) |
| harness:R-18 | conventions | (a) `{DEBUG_DIR}`, (b) the lock sentence, (c) the Debug configure command | planner | (c) is in 00a line 236; (a) and (b) are absent from conventions. Item P-4 |
| harness:R-19 | 95 / orchestrator | 02, 00a, 00b applied without a brief, in order | applied* | 02 already; 00a and 00b cold-read keys now say "Applied by the orchestrator … without a brief and without a ready record" |
| harness:5.1-1 | 09b | never starts `harvest_pipelines.sh` | applied | 09b Contracts |
| harness:5.1-2 | 09b ↔ 92b | `add --binary --ticket --lock held --out`, exits, last line | applied* | compared literally; 09b and 92b now state the same mapping: 0 changed/unchanged, 3 skipped, 1/4/6 `not written (<e> errors)`, 2 = no line (`harvest.line` null, `HARVEST FAILED (exit 2)`); the fake update tool prints the same lines |
| harness:5.1-3 | 09b | not started after a failed run or with `--no-harvest` | applied | 09b line 181 `not updated (smoke failed)` |
| harness:5.1-4 | 92b, 92 | commit subject; 92's reason for 09b | applied | 92b line 233 `F17 <ticket id>: pipeline script, targeted update`; 92 no longer lists 09b |
| harness:5.1-5 | 09b, 07b, 08b | 09b `blocked_by` 92b; the first smoke of 07b/08b needs 09b and 92b | applied* | 09b had 92b. Added `blocked_by` 09b to 07b, 08b, 08c, 09e (the only smoke tickets without it; acyclic, 09b's ancestors are 02, 00a, 92b, 09a, 03a, 09c, 04) |
| harness:5.1-6 | 09a, 09b | archive misses as allowed error lines | applied | 09a `run_checked(…, allowed_error_lines=...)`, `archive_misses` in `results.json` |
| harness:5.1-7 | 09b | `plan --ticket ID --argv-json FILE` | applied | 09b line 314 |
| harness:5.1-8 | D19 | no change | applied | — |

## closure

| id | target | request | status | literal found / note |
|---|---|---|---|---|
| closure:1 | 09b ↔ 92b | compare `add` literally | applied* | see harness:5.1-2 |
| closure:2 | 02 | MSL probe helper | applied* | 02 Helper 3 `f17_add_msl(<id> <stem> <file>)` existed; 04, 05, 06, 07a, 08a, 11, 22, 25, 31, 32, 34, 42, 43, 51 now register through it (for example `f17_add_msl(04 layout tests/f17/msl/04_post_chain_layout.metal)`) |
| closure:3 | 09b, 09d, 09e | stale sentences | applied* | 09b "no L2 gate", "several", MBL-S paths; 09d "Who calls the validators" closed (`evaluate_reference_segment`, `motion-blur-object-reference`, 0.5 px at 720 rows); 09e Contracts 4 the same |
| closure:4 | 93 | `blocked_by` 54b | applied | 93 lists 54b and not 54 |
| closure:5 | 16b 17 29b 38b 49c 50b 53 54b 93 93b P09 | no write to the two logs | applied* | records: `.scratch/f17/rehearsal/{BLM-4,DOF-8,MBL-9,GRD-6,FUS-0,FUS-2}.md`, `BLM-8-firefly.md`, P09 `spikes.md`; 53/93/93b read only; 96 copies; anchors say "read only here" |
| closure:6 | other lanes | fixed `build/` folders move to `.stale-<k>` | applied* | 92b `DIR`, 09f `identity` now rename; 09a, 09b, 90b already. Frozen baselines (01, 09f `baseline-dump`) still refuse: item P-2 |
| closure:7 | listed gates | `timeout` on every device gate | applied* | 41 gate changes (R10): 600 on L2 smokes (19 added, 13 raised from 300); L3 01 CHN-0 600, 07b CHN-1 7200, CHN-2 600, CHN-3 1800, 08b CHN-10 3600, 46 LNS-R1 600, LNS-R2 1200. The value follows R10, not "measured plus margin" |
| closure:8 | 91 | apple9 reason holds only without family-dependent constructs | applied | 91 row "covered only if step 1 finds no family-dependent construct" |
| closure:9 | 48 | `needs: owner` | applied | 48 `"needs": ["owner"]` |

## engine

| id | target | request | status | literal found / note |
|---|---|---|---|---|
| engine:1 | R3 | fixture refused with reference and scene | applied | R8 first bullet |
| engine:2a | R1, map, 46 | the host anchors are 07a's | applied | R8; 46 "ticket 07a (…): the host of the chain is ticket 07a's since rule R8". `map.md` line 71 still says `PostChain` (ticket 07): item P-6 |
| engine:2b | R1 | `exposure`, `focusDistance` in the facts | applied | R8 third bullet |
| engine:2c | R1 | stubs refuse unreadable files | applied | R8 fourth bullet |
| engine:3 | R5 | scene form; resolution/fov/lens from the run | applied | R8 "A scene (rule R5) fixes its geometry …" |
| engine:4 | 26 28 35b 36 47 | stub body; own smoke; test not edited | applied | `return std::make_unique<…>` in 26, 28, 35b, 36; 47 line 309; each has a `--post-scene` L2 smoke with `--fov-y` |
| engine:5 | 13 24 34 45 | do not edit the sites test | applied* | 24 named `tests/f17/test_post_stage_stubs.cpp`: corrected to `test_post_stage_stub_sites.cpp` (ticket 07) |
| engine:6 | 09f | 07b/08b take the 09f argv | applied | see harness:R-4 |
| engine:7 | 08d | points file, 33 points | applied | 08d reads the file and pins no count |
| engine:8 | 27 35b 37 | reference argv of 09e C; 09e without 09d | applied | 09e `blocked_by` has no 09d |
| engine:9 | 48, 49 | narrow `--debug-display-headroom` | applied | 49 line 298 "replaces the headroom NUMBER only when the layer is really EDR" |
| engine:10 | 48, 53 | `grade_lut` path, no `lut_size`; `scene`, `dirt` | applied | 48/53 `post.display.grade_lut`; 03b fields `scene`, `dirt` |
| engine:11 | 46 | nothing beyond 2a | applied | — |
| engine:12 | motion-blur answers | — | applied | — |
| engine:13 | dof answers | — | applied | 03a "`coc`: `dofDebugCoc` of ticket 22" |
| engine:14 | reconciliation | jitter 0, coc, scene declarations, debug view | applied | 26/28 `makeDofPane`, `makeDofOccluders` |
| engine:15a | 13 24 34 45 | green reruns `f17_07` with `2 passed` | applied* | 34 Green now has `{TESTS} -tc="F17 07:*"` reporting `2 passed`; 13, 24, 45 had it |
| engine:15b | 11 13 22 24 32 34 42 43 45 46 51 52 | namespace in both languages; first lines of a `.metal` file | applied* | 11, 51 "everything is in `namespace phosphor` in BOTH languages"; 13, 24, 51 probe "starts with the first lines of ticket 05"; no "when compiled as C++" remains |
| engine:15c | 02 | probe helper | applied* | see closure:2 |
| engine:15d | 35b | stale "row 22" | applied | no "row 22" in 35b |
| engine:15e | 48 53 93 | `post.passes` counts declared passes | applied | 03b "passes DECLARED … (culled ones included)" |
| engine:15f | 12 23 33 44 52 | import with `ImportContentsDefined` or produce | applied | 12, 23, 33, 52 `ImportContentsDefined`; 44 adds a producer pass |

## bloom

| id | target | request | status | literal found / note |
|---|---|---|---|---|
| bloom:1 | open-items, map | 50 split; 93 may keep 54 | superseded | by bloom:12 (93 → 54b) |
| bloom:2 | 08a | sweep properties | applied | R7 definition; 08d Definitions |
| bloom:3 | P03 | flicker bound, D04 weights, log2/exp2 ulp | applied* | P03 step 1 "Sub-pixel flicker bound", step 5 "Accuracy of log2 and exp2" |
| bloom:4 | P08 | BLM-4 share | applied* | P08 step 1 lists BLM-4, DOF-8, MBL-9, GRD-6 shares of the D16 line |
| bloom:5 | 92/92b | fused harvest row | applied | 92b row: `post_fused_display`, `post_fused_display_grade` |
| bloom:6 | 91 | bloom and fused `@apple9` keys | applied* | see bloom:16 |
| bloom:7 | R4 | records of measured gates | applied | R7 "its record is written by the runner tool of its epic" |
| bloom:8 | 00b | `value: null` for gates without a number | applied | 00b mutant "report a null value as missing … FUS-0" |
| bloom:9 | 02 / R7 | MSL helper | applied* | see closure:2 (11, 51 switched) |
| bloom:10 | — | information | applied | — |
| bloom:11 | map, open-items, 95, 96 | tickets 16b, 54b | applied | 95 `blocked_by` 16b, 54b; 96 lists them. `map.md` names neither 16b, 50b nor 54b: item P-6 |
| bloom:12 | 93 | `blocked_by` 54b | applied | — |
| bloom:13 | 23 | `ImportContentsDefined` | applied | 23 line 252 |
| bloom:14 | R7 | MSL helper | applied* | same edit as bloom:9 |
| bloom:15 | R4 | records with more than six fields | planner | item P-3 |
| bloom:16 | 91 | thirteen bloom `@apple9` keys | applied* | 91 now "every key but `bloom-cost`, the two dirt keys of BLM-5 included"; BLM-5 moved to the variant row; no count typed |
| bloom:17 | 09a | controls run after their main run | applied* | 09a "the device controls of a key run right after its main run, in the order of its `controls`" |

## dof

| id | target | request | status | literal found / note |
|---|---|---|---|---|
| dof:1 | 08c | none (information) | applied | — |
| dof:2 | R5 | withdrawn | superseded | withdrawn by the lane; R8 scene bullet |
| dof:3 | 06 | fixture jitter 0 | applied | R8; 06 case 12 |
| dof:4 | R4, 09a, 00b | (a) row objects, (b) `reference_samples`, (c) any signal | planner | (a) R7 rows/object; (c) 09a line 315 "of any signal"; (b) not in R4: item P-3 |
| dof:5 | R3/R7 | cost control = effect off | applied | R7 "The control of a cost gate …" |
| dof:6 | 00a | `quiet-window` per ticket | applied | R7 "timing gates live in their own ticket (29b, 49c, 50b)"; 38b split |
| dof:7 | — | cross-check | applied | — |
| dof:8 | P08, P09 | DOF-8 two numbers after S3 | applied* | P08 `{"1080": ms, "2160": ms}`, "after spike S3 of ticket P09 has fixed `kDofDefaultRings`" |
| dof:9 | 93 | GPU-timing trust at chain level | applied | 29b line 87; 93 off-cost control `--debug-gpu-cost 4000` |
| dof:10 | 03a | `coc` defined by 22 | applied | 03a line 237 |
| dof:11 | — | information | applied | — |
| dof:12 | R3/R7 | DOF-9 option controls | planner | item P-5 |
| dof:13 | R4, 00b | `DOF-9.json` rows + `reference_samples` | planner | item P-3 |
| dof:14 | 03a | blade rotation in degrees | applied | 03a "`--lens-blade-rotation` \| number, degrees" |

## grading

| id | target | request | status | literal found / note |
|---|---|---|---|---|
| grading:1 | R3 | ticket list 11, 22, 32, 42, 43, 51 | applied | R3 "and those of tickets 11, 22, 32, 42, 43, 51" |
| grading:2 | 08c | stub form | applied | 08c section A |
| grading:3 | 03a | forcing headroom option | superseded | by engine:9 / R8 narrow form (`rendering.edr` never forced) |
| grading:4 | 00a | `{DEBUG_DIR}` | planner | in 00a, missing from the conventions table: item P-4 |
| grading:5 | 09f, 90 | CHN-1 after 46 | applied | 90 "gate CHN-1 run again after tickets 46, 52 and 92" |
| grading:6 | 91 | nine `@apple9` keys of 48 | applied | 48 line 301; 91 now cites "the `@apple9` variants of `tools/f17_keys/48.py`" (count removed, M1) |
| grading:7 | P08 | GRD-6 share | applied* | P08 step 1 |
| grading:8 | 95 | size-65 table | applied | 95 "covered on the CPU only … no device row uses one" |
| grading:9 | P03/P04 | `.cube` grammar, constants, parabola, test look | applied* | P03 step 4 |
| grading:5.1 | R8 vs 03b | `post.grade_lut` vs `post.display.grade_lut` | superseded | R8 no longer types a path ("reported as its path string"; 03b is the truth) |
| grading:5.2 | R7 vs 02 | probe helper | applied* | 42, 43 switched to `f17_add_msl` |

## motion-blur

| id | target | request | status | literal found / note |
|---|---|---|---|---|
| motion-blur:2.1 | 08c | stub text, update every frame | applied | 08c "the engine calls its `update` once per frame, also when `dt == 0`" |
| motion-blur:2.2 | 03a | 35b in the list; shutter alone; scene at 3840x2160 | applied | 03a line 246 "26, 28, 35b …"; "Accepted on purpose" paragraph |
| motion-blur:2.3 | 07, 07a | no change | applied | — |
| motion-blur:2.4 | 07b | facts from the temporal block | applied | 07b lines 401–402 |
| motion-blur:2.5 | 04, 06 | tile size in output pixels; samples 4…32, 12 | applied | 04 table; 06 line 353 |
| motion-blur:2.6 | 09e | drain and capture index | applied | 09e anchor "drainFrameReadbacks"; test "presented frame" |
| motion-blur:2.7 | P08 | MBL-9 share | applied* | P08 step 1 |
| motion-blur:2.8 | 91, 95 | 398131200 bytes twice | superseded | by motion-blur:last-4 and harness:R-9 (95b sums `TOTAL BYTES`) |
| motion-blur:2.9 | R5 | name the ticket of each scene | planner | optional; item P-6 |
| motion-blur:last-1 | 02 / R7 | probe helper | applied* | 31, 32, 34 switched |
| motion-blur:last-2 | 09b | stale MBL-S path sentence | applied* | 09b "MBL-S1 … MBL-S9 … included" |
| motion-blur:last-3 | 09d, 09e | caller of the validators | applied* | see closure:3 |
| motion-blur:last-4 | 00b, 95 | gate ids MBL-S9, MBL-9; 895795200 bytes | applied | 35b `MBL-S9`, 38b `MBL-9` (the manifest of 00b is generated from the JSON blocks); 37 quotes `895795200`; 95 computes it, no number typed |
| motion-blur:last-5 | 93, P08 | MBL-9 share | applied* | P08 step 1 |

## For the planner

**P-1 (conflict harness:R-5 against tickets 93, 94).** R7 says "Gate commands call `tools/f17_check.py run … --wait-lock`;
they are never wrapped in a lock tool." The F16 shell tools `visual_check.sh`, `hitch_check.sh` and `hot_reload_check.sh`
take no lock (read in source), and 93 CST-5 and 94 CHN-8d0…8d3, 8e, 8h, 8i wrap them in `tools/gpu_lock.py`. Options: (a)
amend R7; (b) give every such gate a wrapper inside a runner tool. Recommendation (a), together with R-18(b). Proposed
replacement text for R7: "Gate commands that run the application call `tools/f17_check.py run … --wait-lock`. A gate that
calls an F16 shell tool that takes no lock (`visual_check.sh`, `hitch_check.sh`, `hot_reload_check.sh`) starts it under
`python3 -I tools/gpu_lock.py`. No ticket or person wraps any other gate in a lock tool. The gate runner of ticket 00b holds
the shared lock outside the gate's time limit and hands the command a private lock file (`F16_GPU_LOCK_FILE`)."

**P-2 (R10, frozen baselines).** `tools/f17_baseline.py write` (01) exits 2 when FILE exists, and `f17_chain_check.py
baseline-dump` (09f) exits 2 when `graph.dot` exists. Both are deliberate. Recommendation: add to R10 "A frozen baseline
(ticket 01's manifest, ticket 09f's `build/f17-chain-baseline/`) refuses to overwrite (exit 2) and is never moved; only an
explicit new freeze by the orchestrator replaces it."

**P-3 (R4, record format).** Proposed text for R4, after "Rehearsal records": "A record may add fields to the six:
`rows` (R7), `reference_samples` (DOF-2, DOF-3, DOF-6, DOF-9), `verdict` and `control_state` (FUS-2). `value`,
`control_value` and `noise` may be `null` until a measured gate runs (BLM-4). The cost table of a timing gate is the
Markdown file `.scratch/f17/rehearsal/<gate id>.md` written beside its record (16b, 29b, 38b, 49c, 50b, 54b; the firefly
spike of 17 writes `BLM-8-firefly.md`, ticket P09 writes `.scratch/f17/spikes.md`), and ticket 96 copies them into the two
logs." The `.md` convention is the one this pass chose for closure:5; confirm it or name another.

**P-4 (placeholders and the Debug build; harness:R-18, grading:4).** In R4 "Placeholders", add after `{APP_DEBUG}`:
"`{DEBUG_DIR}` (the Debug build folder; it may start an element: `{DEBUG_DIR}/shaders/hot-reload-probe.metallib`). The Debug
build is configured with `cmake --preset f16-reference -B build/f17-debug -DCMAKE_BUILD_TYPE=Debug` (offline dependency
cache), never a plain `cmake -S . -B`." Also say that `{FOLDER}` is an element of a runner key (ticket 09a), not a
placeholder of the brief. In R7, last bullet: "registered by the helper `f17_add_msl(<id> <stem> <file>)` of ticket 02".
Ticket 46 can then swap its literal `build/f17-debug/...` for `{DEBUG_DIR}/...`; this pass did not change 46.

**P-5 (dof:12, option controls of an image gate).** DOF-9 uses `blades-rotated` (`--lens-blade-rotation 36`) and
`blades-off` (`--lens-blades 0`). R7 allows an option control for a cost gate only. Options: (a) extend R7 with "or of an
image gate whose effect under test is an option value (DOF-9)"; (b) a new corruption `dof-blades-mirror` in 03a's closed
list (24 names). Recommendation (a): it keeps the closed list frozen and asks for no new kernel path.

**P-6 (`map.md` and R5, out-of-date text).** `map.md` line 71: replace "executed by `PostChain` (ticket 07)" with
"executed by `PostChain` (declared by ticket 07, implemented by ticket 07a)". `map.md` and `open-items.md` name neither
16b (BLM-4), 50b (FUS-0) nor 54b (FUS-2, the F17.5 verdict): add them beside 16, 50 and 54. Optional (motion-blur:2.9), R5
closed list: "`mb-object` … `mb-paused` (ticket 35b), `mb-transparent` (36), `dof-pane` (26), `dof-occluders` (28),
`grade-rig` (47)".

**P-7 (planning-ticket additions made in this pass, to confirm).** P03 (bloom:3, grading:9) and P08 (bloom:4, dof:8,
grading:7, motion-blur:2.7/last-5) now carry the requested headings and owner numbers. P08 asks for numbers only; their
values stay with the owner (rule M1).

## Final sweep (stdlib script, after every edit)

| check | result |
|---|---|
| every `blocked_by` id exists | 0 missing |
| every file in `shares` is owned by a ticket on a `blocked_by` path | 0 violations; 0 shared files that no ticket owns |
| corruption names in gate argv and ticket text in 03a's closed list (23 names) | 0 real violations. Two are deliberate refusal controls: 07b CHN-S2 `not-a-corruption` and 24 DOF-S2 `dof-depth-jiter` (both expect exit 1 and quote the name). The other hits were prose words after the option |
| options in `{APP}`/`{APP_DEBUG}` argv and in prose argv lists exist in `src/core/launch_options*.cpp` or 03a | 2118 uses checked; 1 outside: 09c `--no-such-option` (a deliberate negative test) |
| runner key fields in 09a's closed list | 0 violations. 54 quoted dict keys were read by hand: they are evaluator results (`pass`, `reason`, `metrics`), control objects (`argv`, `expect_exit`, `expect_regex`), the `context` dict and the 92b row file, none of them a key field |
| placeholders in gate argv in the conventions table | 0 outside |
| `{UPPER}` tokens in ticket text outside the table | `{DEBUG_DIR}` (00a, 46: P-4), `{FOLDER}` (09a, 09c, 09f, 90b: a 09a key element, P-4), `{BIN}`/`{STEP}`/`{TERRAIN_MATERIALS_DIR}` (01: format fields of the frozen F16 manifest tool) |
| L2/L3 gates without `timeout`; L2 below 600 | 0; 0 |
| tickets other than 96 that own or share a log | 0 (the remaining mentions are read-only anchors and "ticket 96 copies") |
| 93 depends on 54b; 95 on 16b, 29b, 38b, 49c, 50b, 54b, 93 | yes; yes |
| `python3 -I tools/phase_plan.py lint --anchors` | `96 tickets, 20 decisions: 0 problems` |
