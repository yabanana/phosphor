# Independent review of DRAFT brief 30b (2026-12-02, Opus reviewer, at ce524992; nothing edited)

Decision (orchestrator): every finding accepted; the drafter applies them.

1. MEDIUM — `ctest_outcome` counts a timeout, a crash or a start failure as "ran and failed" (brief B(c) 151-157, R5 576-580, tests
   445-453): any `status="fail"` returns 1 whatever `<failure message=...>` says; a control that times out / crashes / BAD_COMMAND is then
   recorded `fails_gate: true`. Row 18 runs `--timeout 28800` (46a.md:461), so the ctest's own TIMEOUT 300 fires first. Every other
   backend accepts only a stated failure (`run_script` exit 0/1 else invalid, `tools/f16_check.py:551-552`, `:560-561`;
   `self_check_outcome` exit 1 + `| FAIL`, `:567-573`; brief 04 item 15, `.scratch/f16/briefs/04.md:158-162`: anything else = invalid,
   exit 6). Correction: outcome 1 only when `status == "fail"` and the only `<failure>` child has `message="Failed"` (CTest writes its
   status text there: Failed / Timeout / SEGFAULT / ... / BAD_COMMAND — from CMake source knowledge, to be confirmed by RealCtest); any
   other message -> None (invalid, exit 6). Update item B(a) / `ctest_outcome` docstrings and R5; Outcome cases `<failure
   message="Timeout"/>` and `<failure message="SEGFAULT"/>` with exit 8 -> None; a RealCtest case (a probe sleeping 30 s only under the
   control, `set_tests_properties(f16_par2_ballistic PROPERTIES TIMEOUT 3)` in the temp project -> exit 6); stop rule: if the installed
   CTest writes another message for a failed test, stop and report the text.
2. MEDIUM-LOW — R4's rejection of a key-module KIND is false (lines 571-575, 718): evaluators run at evaluation time with
   `context["binary"]`; 31a's `particle-counts` evaluator runs a CPU subprocess with its control (`tools/f16_keys/31a.py:44-60`); brief 04
   names KINDS as the way to avoid editing `f16_check.py` (`04.md:58`). R3 (566-570) omits `* doctest::should_fail()`. Correction: rewrite
   R3 / R4 with the real reasons, keeping the decision: 04's table fixes kind `ctest` for PAR-2 (04 ticket `:48`, `:191`); the built-in
   ctest backend was never exercised (04-report:82-83) and would keep its vacuous green for any later ctest key (`-R` with no match exits
   0); an evaluator has no exit-6 path and re-runs ctest under `--evaluate`; later tickets edited the runner before (087cee45, c1a8014b,
   d005ba45); `should_fail` keeps `phosphor_tests` green but its ctest passes when the case fails (inverted control contract; the control
   would be a copy of the check, not the gate check with one defect).
3. LOW — nothing pins the control's failure to the gate check (229-234 item D control, 881-894 30B-PAR2-CTEST control): with
   `--abort-after=1` any failing assertion or a crash satisfies "1 | 0 passed | 1 failed"; doctest prints `CHECK( err <= bound ) is NOT
   correct!` (`doctest.h:6812`, `:6846`). Correction: ONE regex `PASS_REGULAR_EXPRESSION "CHECK\\( err <= bound \\) is NOT correct!.*test
   cases: *1 \\| *0 passed \\| *1 failed"` (several PASS_REGULAR_EXPRESSION values are alternatives; kwsys `.` matches newlines); gate
   control `expect_regex` `"(?s)CHECK\\( err <= bound \\) is NOT correct!.*test cases: *1 \\| *0 passed \\| *1 failed"`; item D's comment.
4. LOW — stale against the 46a split (717, 608-609, 611-618): the manifest now lives in 46a3 (pending trigger `P5 {"merged": "30b"}`,
   46a3.md:253-254) and 46a5 (tickets 30-45, 46a5.md:145, :407). If 46a2's `check-manifest` merges before 30b: the 30b merge commit adds
   `tools/f16_battery/30b.json` with `"resolves": ["P5"]`, and once `30b-report.md` exists `f16_battery_manifest_python` fails in the
   canonical ready until the merge (use `deferred_to_merge` if the manifest chain merges first). Line drift: 30b shifts `f16_check.py` by
   +7 after `:172` and ~+52 after `:601`; affected citations in 27a1 (`:323-325`, `:340-344`, `:776`), 35b1 (`:307-320`, `:548-562`,
   `:785-788`), 46a / 46a2-5 (`:509-512`, `:517`, `:534-576`). Correction: name 46a3 / 46a5 and P5, add the 30b.json condition to the
   launch checklist, list the drifting citations.
5. NIT — a step-0 `rg` pattern wraps inside its quotes (689-690). Keep each `rg` on one line.
6. NIT — vacuous "control" in the Registration test (line 432: `names.count("f16_par2_missing") == 0`). Drop the label or use a scan that
   can fail (a text with the `add_test` line duplicated must count 2).

Checked clean: PAR-2 sources agree (decision 12 `:151`, ticket 04 `:191`, ticket 30 `:110-115`, `04.py:106`; `gravity-flipped`,
`f16_thresholds.json:47`); the env switch in the merged test is acceptable (fails safe); the separate-doctest-case design is insufficient
(unfiltered `tests/CMakeLists.txt:112`, `doctest::skip` is a SKIP_MARKER, base backend records `"controls": {}`); `run_ctest` callers;
`env -u` on macOS and GNU; junit handling; process groups; RealCtest tools on PATH; doctest `--abort-after` and the n = 2 first failure
(0.013625 vs 0.006725; n = 1 passes 0.0040875 vs 0.0053625); brief block, red step, tests, allow_test_change `:172`; gates and controls;
Common rules; no file overlap with 19b / 27a1 / 35b1 / 27b / 27b1 / 28 / 28a1 / 46a-46a5.
