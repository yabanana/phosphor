# Round-2 fix pass — engine and harness lanes (2026-12-18)

Tickets: engine 03a, 03b, 04, 05, 06, 07, 07a, 07b, 08a, 08b, 08c, 09e; harness 00a, 00b, 01, 02, 03c, 08d, 09a, 09b, 09c,
09d, 09f. Every `reviews/<id>-r2.md` of these 23 tickets has a `## Resolution` section. Documents only: no build, no test, no
GPU process. `python3 -I tools/phase_plan.py lint --anchors` → `96 tickets, 20 decisions: 0 problems`.

## 1. Counts

| severity | found | fixed | rejected |
|---|---|---|---|
| blocker | 0 | 0 | 0 |
| major | 3 (07 M1, 08c M1, 09f M1) | 3 | 0 |
| minor | 17 (00a m1 m2, 00b m1 m2, 01 m1, 02 m1, 03c m1, 07b m1, 08b m1, 08d m1 m2, 09a m1 m2 m3, 09b m1, 09d m1, 09f m1) | 17 | 0 |
| `not closed` round-1 lines | 0 | — | — |
| decision rows | D09 (03a, 03b, 04, 06) | applied in 03a, 04, 06; 03b states no meaning (no edit) | 0 |

Tickets edited: 00a, 00b, 01, 02, 03a, 03c, 04, 06, 07, 07b, 08a, 08b, 08c, 08d, 09a, 09b, 09d, 09f (18). Unchanged: 03b,
05, 07a, 09c, 09e. No ticket added. Changed counts: 09a has 21 tests (new `test_09a_process_control_keeps_the_key_argv`,
red `FAILED 21`); 09f gains the edge 09f → 03b (stdlib DFS over all 96 `blocked_by` lists: acyclic, 09f not reachable from
03b). Gates: all 13 gates of these tickets carry `argv`, `expect_exit` and `control_argv`. Not touched, as asked: 03a's refusal
table (row 8, `bloom-off` with `--bloom-dirt`) and 05's `post_common_probe` (used by tickets 93 and 92b).

Evidence for the two INFO → MESSAGE majors (doctest of the build, read-only): `DOCTEST_MESSAGE` →
`DOCTEST_ADD_MESSAGE_AT(…, is_warn, …)`, `MessageBuilder::log()` calls every reporter's `log_message` unconditionally, and
`ConsoleReporter::log_message` prints `<file>:<line>: MESSAGE: <text>` (doctest.h lines 3159–3166, 4414–4420, 7290–7301 of
`build/release/_deps/doctest-src/doctest/doctest.h` in the main checkout). The greens now quote "a line ending in
`MESSAGE: stub files: 5`" (07) and "`MESSAGE: stub scenes: 10`" (08c).

## 2. Requests to other lanes and to the contracts

1. **Contracts, rule R11 "Locks" (from 07b m1).** R11 says a gate that calls an F16 shell tool starts it under
   `python3 -I tools/gpu_lock.py`; ticket 09f's `identity` command (a Python gate command) holds `gpu_lock.hold` and must
   start `tools/visual_check.sh` and `tools/f16_exact.sh` directly (a wrapped child would wait for the held file). 07b now
   explains this locally; to make the rule itself unambiguous, append to R11 "Locks": "A gate command that is an F17 Python
   tool holding `gpu_lock.hold` itself around its children (`tools/f17_chain_check.py identity`, ticket 09f) starts the F16
   shell tools directly; the `python3 -I tools/gpu_lock.py` wrapper applies only to a gate whose own argv starts the shell
   tool."
2. **Bloom lane (13), DoF lane (24), grading lane (45) — optional wording (from 07 M1).** Their greens hold as written now
   that 07 prints the line with `MESSAGE`. For a literal match, replace "its `stub files:` line" by "its line ending in
   `MESSAGE: stub files: <n>`" (13 line ~305, 24 lines ~540 and ~621, 45 line ~688). Motion-blur lane (34) quotes no
   count; it may add the same sentence to the green of the step that replaces `post_f17_motion_blur.cpp`.
3. **DoF lane (29) and motion-blur lane (38) — stop text (from 08b m1).** They hold the first device runs that read the
   fixture depth and motion (DOF-1 key `dof-chart-coc`, MBL-1 key `motion-blur-bars`). Suggested addition to their "Stop
   if": "a CoC map or blur that looks transposed between depth and motion, or scaled by the render/output ratio, on a
   kernel whose doctest twin is green: check first the fixture bindings pinned by case 6 of ticket 08b and case 11 of
   ticket 08a, and report them before changing the effect kernel."
4. **Fixture tickets 26, 28, 35b, 36, 47 — optional.** Case 2 of 08c now prints `MESSAGE: stub scenes: <n>`; each may quote
   the value after its replacement (35b replaces six headers at once) in its green of `f17_08c_doctest`.

## 3. Still open, and what closes it

- Whether the 1/255 offset of `identity-offset` changes an 8-bit pixel of `sponza-d2.png` (09f, CHN-1 control): `open:` in
  09f, closed by the first device run of the CHN-1 control (07b step on the device). Unchanged by this pass.
- CHN-0's verified-file count: `open:` the count `tools/f17_baseline.py write` prints on the device (ticket 01, step 6).
- Exact console form of the `MESSAGE` line on the writer build (path prefix, line number): read from the doctest header
  of the release build; the first run of `f17_07_doctest` / `f17_08c_doctest` shows it. The greens quote only the suffix
  `MESSAGE: stub files: <n>` / `MESSAGE: stub scenes: <n>`, which does not depend on the prefix.
- 00a's Done when now runs `tools/test_f16_closure_merge.py` and `tools/test_f16_battery_reader.py` (existing ctests of
  `tests/f16/46closure.cmake` and `tests/f16/46a2.cmake`); not run here (no test runs in this pass).
