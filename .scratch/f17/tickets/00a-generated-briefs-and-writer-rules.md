```json plan-ticket
{
 "id": "00a",
 "title": "Harness: briefs generated from the ticket file, one copy of the writer rules, a phase parameter in the F16 checking tools",
 "epic": "F17.0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its Python test becomes a ctest through the helper f17_add_python that 02 adds, and the test list of a generated brief is made of the ctest names (f17_<id>_doctest, f17_<id>_python) that the helpers of 02 produce"
  }
 ],
 "needs": [],
 "decisions": [],
 "lane": "foundation",
 "owns": [
  "tools/phase_brief.py",
  "tools/test_phase_brief.py",
  "tests/f17/00a.cmake",
  ".scratch/f17/writer-rules.md",
  "tools/f16_brief.py",
  "tools/f16_ticket_ready.py",
  "tools/f16_writer_audit.py"
 ],
 "anchors": [
  {
   "file": "tools/f16_brief.py",
   "find": "TICKET = re.compile(r'^(B0|\\d\\d[a-c]?\\d?)$')",
   "why": "the ticket-id pattern of the brief parser: it refuses the F17 id 09d"
  },
  {
   "file": "tools/f16_brief.py",
   "find": "path = f'{branch}:.scratch/f16/briefs/{ticket}.md'",
   "why": "the hard-coded phase folder of read_from_phase"
  },
  {
   "file": "tools/f16_ticket_ready.py",
   "find": "PROTECTED = [",
   "why": "the paths no writer diff may touch; the F17 planning files are added for a phase other than f16"
  },
  {
   "file": "tools/f16_ticket_ready.py",
   "find": "if branch != f'f16/{self.ticket}':",
   "why": "the hard-coded ticket branch prefix"
  },
  {
   "file": "tools/f16_ticket_ready.py",
   "find": "allow = set(self.brief['allow']) | {f'.scratch/f16/briefs/{self.ticket}-report.md'}",
   "why": "the hard-coded report path that is always allowed"
  },
  {
   "file": "tools/f16_ticket_ready.py",
   "find": "out = Path(repo) / 'build/f16-ready'",
   "why": "the hard-coded folder of ready.json and triage.json"
  },
  {
   "file": "tools/f16_ticket_ready.py",
   "find": "return Path(repo) / 'build/f16-ready' / f'red-{ticket}.json'",
   "why": "the same folder, hard-coded a second time in red_record() for the red records"
  },
  {
   "file": "tools/f16_ticket_ready.py",
   "find": "parser.add_argument('--phase-ref', default='phase/f16')",
   "why": "the hard-coded default of the phase branch the canonical tools and the brief are read from"
  },
  {
   "file": "tools/f16_ticket_ready.py",
   "find": "brief = f16_brief.read_from_phase(args.ticket, str(repo), args.phase_ref)",
   "why": "the one call that reads the brief: it must pass the phase so that the folder .scratch/<phase>/briefs is read"
  },
  {
   "file": "tools/f16_ticket_ready.py",
   "find": "if CO_AUTHOR not in body:",
   "why": "the hygiene check of the commit trailer against one model-specific constant"
  },
  {
   "file": "tools/f16_brief.py",
   "find": "def read_from_phase(ticket, repo='.', branch='phase/f16'):",
   "why": "the signature that gains the phase parameter"
  },
  {
   "file": "CMakePresets.json",
   "find": "\"binaryDir\": \"${sourceDir}/build/f16-reference\"",
   "why": "the reference build folder {APP} resolves into; the writer presets build/f16-writer and build/f16-writer-asan are declared the same way (open item H9)"
  },
  {
   "file": "tools/f16_ticket_ready.py",
   "find": "argv = [sys.executable, '-I', str(temp / 'f16_ticket_ready.py'), args.ticket, '--repo', str(repo)]",
   "why": "the canonical re-execution rebuilds its argv: a new option must be forwarded here"
  },
  {
   "file": "tools/f16_writer_audit.py",
   "find": "want = \"f16/%s\" % snap[\"ticket\"]",
   "why": "the hard-coded ticket branch prefix of the writer audit"
  },
  {
   "file": ".scratch/f16/writer-protocol.md",
   "find": "## 4. Rules for writers",
   "why": "first source of the standing rules that move to the one F17 file"
  },
  {
   "file": ".scratch/f16/writer-protocol.md",
   "find": "## 6. Writer report",
   "why": "the report format every writer ends with"
  },
  {
   "file": ".scratch/f16/b0-spec.md",
   "find": "### 3.2 Rules stated in the brief (the writer's contract)",
   "why": "second source of the standing rules: the allowed command forms"
  }
 ],
 "tests": [
  {
   "id": "test_00a_anchor_resolves_to_line",
   "level": "L1",
   "mutant": "number lines from 0 in resolve_anchor: the fixture string on the third line is reported at line 2 instead of 3"
  },
  {
   "id": "test_00a_broken_anchor_refuses_the_brief",
   "level": "L1",
   "mutant": "accept the first occurrence when the string occurs twice: render exits 0 and writes a brief instead of exiting 1 without a file"
  },
  {
   "id": "test_00a_block_validates_with_the_brief_parser",
   "level": "L1",
   "mutant": "leave the TICKET pattern at [a-c]: f16_brief.parse_text raises BriefError \"ticket '09d' is not a ticket id\" on the rendered brief"
  },
  {
   "id": "test_00a_tests_map_to_ctest_names",
   "level": "L1",
   "mutant": "copy the ticket's test ids verbatim into the block: the list holds 'F17 12: x' instead of 'f17_12_doctest'"
  },
  {
   "id": "test_00a_red_leaves_out_the_msl_probe_ctests",
   "level": "L1",
   "mutant": "use the whole test list as red.tests: for the fixture ticket 34 the red list holds 'f17_34_msl_blur', a ctest that does not exist at the red commit, instead of ['f17_34_doctest'] alone"
  },
  {
   "id": "test_00a_probe_ctest_named_in_the_text_must_be_a_test_id",
   "level": "L1",
   "mutant": "do not scan the ticket body for probe names: a fixture ticket whose step registers f17_22_msl_math without listing it renders with exit 0 instead of exit 1 and 'probe ctest f17_22_msl_math is not a test id'"
  },
  {
   "id": "test_00a_protected_list_spares_rehearsal_records",
   "level": "L1",
   "mutant": "write the first new pattern as ^\\.scratch/<NAME>/(tickets|reviews|cold-read|rehearsal)/ (rehearsal added to the planning folders): f16_ticket_ready.protected('f17') matches '.scratch/f17/rehearsal/DOF-2.json', a file ticket 27 owns, instead of matching no entry"
  },
  {
   "id": "test_00a_gate_argv_without_control_is_refused",
   "level": "L1",
   "mutant": "drop the control check in brief_block: render exits 0 and the block holds a gate without a control instead of exiting 1 with 'gate BLM-1: argv without control_argv'"
  },
  {
   "id": "test_00a_placeholders_resolve_whole_elements",
   "level": "L1",
   "mutant": "expand {PY} to the single element 'python3 -I': the resolved list has 2 elements instead of 3"
  },
  {
   "id": "test_00a_npy_out_and_debug_binary_resolve",
   "level": "L1",
   "mutant": "leave the form {OUT}/<rest> unresolved: the control argv holds '{OUT}/k/control-c' instead of 'build/f17-gates/12/BLM-1/out/k/control-c'"
  },
  {
   "id": "test_00a_application_gate_runs_under_the_gpu_lock",
   "level": "L1",
   "mutant": "copy an argv that starts with {APP} into cmd unchanged: cmd starts with the binary instead of python3 -I tools/gpu_lock.py"
  },
  {
   "id": "test_00a_weight_two_only_for_a_quiet_window",
   "level": "L1",
   "mutant": "give every L3 gate weight 2: the gate of a fixture ticket without quiet-window in needs has weight 2 instead of 1"
  },
  {
   "id": "test_00a_brief_is_deterministic_and_references_rules",
   "level": "L1",
   "mutant": "write time.strftime('%Y-%m-%d %H:%M:%S') into the title line: the two renders, which the test separates with time.sleep(1.1), differ in that line instead of being byte-identical"
  },
  {
   "id": "test_00a_phase_default_keeps_f16_paths",
   "level": "L1",
   "mutant": "ignore the phase argument when building the path in read_from_phase: read_from_phase('06', repo, 'phase/f16', phase='zz') returns the base 'a'*40 of the f16 fixture brief instead of 'b'*40"
  },
  {
   "id": "test_00a_answer_key_stays_out_of_the_brief",
   "level": "L1",
   "mutant": "keep the whole text after the plan-ticket block as the body: the rendered brief holds the fixture line '- KEY-LINE-00a' of the section '## Cold-read answer key'"
  },
  {
   "id": "test_00a_ready_run_reads_the_phase",
   "level": "L1",
   "mutant": "keep the literal f16 in the branch check of check_scope: run_ready(repo, '06', brief, skip_build=True, phase='zz') on branch zz/06 exits 1 ('expected f16/06') instead of 0"
  },
  {
   "id": "test_00a_ready_command_line_reads_the_phase_branch",
   "level": "L1",
   "mutant": "do not forward --phase in the argv that --canonical rebuilds: the canonical copy reads phase/f16, a branch the fixture does not have, and exits 1 instead of 0"
  },
  {
   "id": "test_00a_audit_snapshot_keeps_the_phase",
   "level": "L1",
   "mutant": "keep \"f16/%s\" in check: the snapshot taken with --phase zz on branch zz/06 yields a failure with item slot-branch instead of none"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
`tools/phase_brief.py` writes the complete writer brief of one ticket from the ticket file and a base commit, in the block format
the existing ready script and writer audit read, with the standing writer rules included by reference to one file.

## Contracts

**Who executes this ticket.** Three owned files (`tools/f16_brief.py`, `tools/f16_ticket_ready.py`, `tools/f16_writer_audit.py`)
match the `PROTECTED` list of the ready script (first anchor in `tools/f16_ticket_ready.py`), and that list is checked before the
brief's allowed files. A writer diff that touches them always fails the item `scope`. This ticket is therefore applied by the
orchestrator directly on the phase branch, as step B0 of F16 was; its proof is the "Done when" list, not a ready record.

**What the three F16 tools read (re-read in the source on 2026-12-13: `f16_brief.py` 239 lines, `f16_ticket_ready.py` 593,
`f16_writer_audit.py` 319).**
- `tools/f16_brief.py` parses a brief file that holds exactly one fenced block with the info string `json f16-brief`. Required
  keys: `ticket`, `wave`, `base`, `allow`, `red`, `tests`, `gates`. Optional keys: `allow_section`, `allow_test_change`,
  `deferred_to_merge`, `base_red`, `layout_map`. Any other key is refused. `ticket` must match the pattern at the first anchor;
  `wave` is an integer 0..17; `base` a 40-hex commit id; `allow` a list of repo-relative paths, none under `.claude/`; `red` is
  `{"kind": "cpu", "tests": [...]}` or `{"kind": "gpu", "reason": "..."}`; each gate is `{id, cmd, expect_exit, control}` with
  optional `expect_regex`, `artifacts`, `weight` (1 or 2, default 2), `timeout`; `control` is `{cmd, expect: "fail"}` plus
  `expect_exit` (non-zero) and/or `expect_regex`. A `cmd` element with a zsh modifier is refused.
- `tools/f16_ticket_ready.py` reads the brief keys `base`, `allow`, `allow_section`, `allow_test_change`, `base_red`,
  `deferred_to_merge`, `tests`, `red`. `tests` and `red.tests` are **ctest names** (the names `ctest -N` lists), not doctest case
  names. Its `--red` mode records `build/f16-ready/red-<id>.json` (`{"ticket", "sha", "failing"}`) only at a commit whose
  scope item and two writer builds succeed: a red that does not compile cannot be recorded; `failing` holds the ctest names
  that failed or did not run, and the mode exits 1 with `NOT red: [...]` when a test of `red.tests` passed. Every name of
  `tests` must be registered (`ctest -N`) and executed in the release build. It never reads `wave`, `gates` or `layout_map`.
  Its item `hygiene` requires every commit body to hold the constant `CO_AUTHOR`, one co-author line that names one model
  (anchor `if CO_AUTHOR not in body:`). With `--canonical` it re-executes the copies of `f16_ticket_ready.py` and
  `f16_brief.py` taken from `--phase-ref` (default `phase/f16`).
- `tools/f16_writer_audit.py` reads no brief. It takes the base commit from `--brief-base` and the ticket id from its snapshot.
- `wave` is read by no tool that reads an F17 brief: `rg -n "'wave'|\"wave\"" tools` (re-run on 2026-12-18, phase/f16 tip
  93379072 merged) lists the validator lines of `tools/f16_brief.py`, the fixture literals of the self-tests of
  `f16_brief.py` and `f16_ticket_ready.py` and of two battery tests (`tools/test_f16_battery.py`,
  `tools/test_f16_battery_reader.py`), and the F16 closure merge pair (`tools/f16_closure_merge.py`, a writer of the F16
  fence brief with `"wave": 17`, and `tools/test_f16_closure_merge.py`, its reader); none of them reads an F17 brief, so an
  F17 brief may carry `wave` 0 (round-2 finding 00a m1).

**The presets keep their F16 names (open item H9, verified).** The committed `CMakePresets.json` declares hidden base
presets only: `f16-base` (offline: `FETCHCONTENT_FULLY_DISCONNECTED` on), `f16-writer-base` (Release, folder
`build/f16-writer`, no pipeline archive, no GPU run), `f16-writer-asan-base` (Debug, no application, sanitizers, folder
`build/f16-writer-asan`) and `f16-reference-base` (Release, folder `build/f16-reference`). The names people build with —
`f16-writer`, `f16-writer-asan`, `f16-reference` — are in the untracked `CMakeUserPresets.json` that
`python3 -I tools/f16_user_presets.py --worktree <dir>` writes; each inherits its base and a hidden `f16-deps` preset that
points every FetchContent dependency at a read-only local cache, so configuring never downloads. `tools/f16_build.sh`
refuses any preset whose name does not start with `f16-writer` (unless `F16_BUILD_ALLOW_ANY_PRESET=1`). They are names of
presets, not of the phase, and stay. No preset builds a Debug application: the Debug binary of `{APP_DEBUG}` comes from a
folder the orchestrator configures itself, with the same offline settings, by overriding the folder and the build type of
the reference preset on the command line (after `tools/f16_user_presets.py` has run in that worktree):
`["cmake", "--preset", "f16-reference", "-B", "build/f17-debug", "-DCMAKE_BUILD_TYPE=Debug"]`, then
`["python3", "-I", "tools/heavy_lock.py", "run", "--weight", "1", "--holder", "f17-debug-build", "--", "cmake", "--build",
"build/f17-debug", "-j", "4"]`. A plain `cmake -S . -B build/f17-debug` is not used: without the presets FetchContent may
reach for the network. That `-B` and `-D` on the command line override the preset's `binaryDir` and `CMAKE_BUILD_TYPE` is
`open:the folder and the build type printed in build/f17-debug/CMakeCache.txt after the configure command`.

**Minimal change to the three tools (no copy, no fork).** Each gains one phase parameter whose default `f16` keeps today's
behaviour byte for byte.
- `tools/f16_brief.py`: the pattern at the first anchor becomes `^(B0|\d\d[a-z]?\d?)$`. Evidence that it is needed:
  `python3 -c "import re; p=re.compile(r'^(B0|\d\d[a-c]?\d?)\$'); print([i for i in ['00a','00b','01','02','09a','09b','09c','09d','07b','90','P06'] if not p.match(i)])"`
  prints `['09d', 'P06']` (planning tickets `Pnn` get no brief). `read_from_phase(ticket, repo='.', branch='phase/f16',
  phase='f16')` reads `<branch>:.scratch/<phase>/briefs/<ticket>.md` (second anchor; the signature is the anchor
  `def read_from_phase(`). The command line gains `--phase NAME`
  (default `f16`); with `--from-phase ID` it selects the branch `phase/<NAME>` and the folder `.scratch/<NAME>/briefs/`. The
  info string `json f16-brief` and the key set stay as they are.
- `tools/f16_ticket_ready.py`: new option `--phase NAME` (default `f16`). It replaces the literal `f16` in exactly these
  places: the ticket branch `<NAME>/<id>` (and the text of its failure message on the next line); the report path
  `.scratch/<NAME>/briefs/<id>-report.md`; the output folder `build/<NAME>-ready`, in `run_ready` AND in `red_record()`
  (which gains a `phase='f16'` parameter, passed by its callers); the default of `--phase-ref` (`None` in the parser,
  resolved to `phase/<NAME>` when not given, before the `--canonical` branch); the call that reads the brief, which passes
  `phase=<NAME>`. `--canonical` forwards `--phase <NAME>` in the argv it rebuilds (anchor). The phase reaches the checks
  through two keyword parameters with default `'f16'`: `run_ready(repo, ticket, brief, red=False, skip_build=False,
  runner=None, phase='f16')` and `Ready(repo, ticket, brief, out, runner=None, phase='f16')`, which stores it as
  `self.phase`; `main` passes `args.phase`. Trap for the red of the tests: before this change argparse takes `--phase zz` as
  an abbreviation of `--phase-ref` (here) and of `--phase-worktree` (writer audit) — `python3 -I` with
  `p.add_argument('t'); p.add_argument('--phase-ref'); print(p.parse_args(['06', '--phase', 'zz']))` prints
  `Namespace(t='06', phase_ref='zz')` — so the tests of these options fail by value, not by a usage error. The preset names, the build folders `build/f16-writer*`, the constant
  `WRITER_METALLIB`, `tools/f16_build.sh`, the tool file names (`tools/f16_*`, `tools/clang-tidy/f16.clang-tidy` in
  `CANONICAL_TOOLS`) and the environment variables `F16_READY_CANONICAL`, `F16_READY_TOOLS` stay unchanged. For a phase other than `f16` the item `hygiene` accepts a commit
  body when one line `l` of `body.splitlines()` satisfies `l.startswith('Co-Authored-By: Claude ')` and
  `l.endswith(CO_AUTHOR[CO_AUTHOR.rindex(' <') + 1:])` (the angle-bracket address of `CO_AUTHOR`; the model name is free:
  F17 writers are not all the model the constant names); for `f16` the check stays `CO_AUTHOR not in body`.
  The protected list becomes a function, `protected(phase='f16') -> list`: for `f16` it returns `PROTECTED` unchanged; for
  another phase it returns `PROTECTED` plus `^\.scratch/<NAME>/(tickets|reviews|cold-read)/`,
  `^\.scratch/<NAME>/briefs/(?!.*-report\.md$)`, `^\.scratch/<NAME>/(method|conventions|decisions|writer-rules|TEMPLATE)\.md$`,
  `^\.scratch/<NAME>/epics\.json$` and `^tools/phase_(plan|brief|status)\.py$`; the scope item reads the list through it.
  The folder `.scratch/<NAME>/rehearsal/` is NOT protected: the protected list is tested before the brief's allowed files,
  so a protected pattern would refuse the rehearsal records that tickets own and commit (twelve F17 tickets own a
  `.scratch/f17/rehearsal/<gate id>.json`, conventions rule R4). A rehearsal record is guarded like any other file: a diff
  may touch it only when the ticket's `owns` lists it. One literal `f16` stays on purpose: the prefix of the temporary
  folder of `--canonical` (`tempfile.mkdtemp(prefix='f16-ready-')`), which names no path a ticket reads.
- `tools/f16_writer_audit.py`: `snapshot` gains `--phase NAME` (default `f16`) and stores it in the snapshot as `"phase"`;
  `check` builds the expected branch from `snap.get("phase", "f16")` (anchor). Nothing else changes: `check_builds` keeps
  `build/f16-build-logs` (the folder `tools/f16_build.sh` writes its logs to, `logdir="$root/build/f16-build-logs"`, a tool
  that stays) and `f16_gpu_process_set.json` is a tool file name.

**Ticket fields this tool reads, and the brief key each becomes.**

| brief key | value |
|---|---|
| `ticket` | the ticket `id` |
| `wave` | always `0` (required by the validator, read by nothing) |
| `base` | the `--base` argument, resolved to 40 hex digits with `git rev-parse` |
| `allow` | the ticket's `owns`, in the ticket's order (the ready script adds the report file itself) |
| `tests` | ctest names (conventions, "Test names and red runs"), in this order and without duplicates: `<phase>_<id>_doctest` when any test id starts with `F17 ` (upper-cased phase name and a space); `<phase>_<id>_python` for the first owned file `tools/test_<stem>.py` in the order of `owns`, and `<phase>_<id>_python_<stem>` for every further one (`<stem>` = the file name without `test_` and `.py`; the ticket's
registration must pass that stem to `f17_add_python`, otherwise the ready script finds the name missing from `ctest -N`); every test id that starts with `<phase>_<id>_` and matches `^[a-z0-9_]+$`, verbatim (a ctest declared by the ticket's own registration file, such as `f17_09c_accepts`). A name already in the list is not added again (its first position stays). A doctest case name or a Python function name never enters the list. An MSL probe ctest `<phase>_<id>_msl_<stem>` (helper `f17_add_msl` of ticket 02, conventions rule R7) enters through this last rule: the ticket lists it as a test id |
| `red` | `{"kind": "cpu", "tests": <the list of `tests` without every name that starts with `<phase>_<id>_msl_`>}` when that list is not empty, otherwise `{"kind": "gpu", "reason": "no CPU test: the red is shown by the orchestrator at merge"}` |
| `gates` | one entry per ticket gate that carries the machine fields below; a gate without them yields no entry and one line `gate <id>: no argv (not runnable from the brief)` on standard error, which does not change the exit code |

**Why `red.tests` is a subset (review 00a-r1, B1).** The `--red` mode of the ready script exits 1 with `NOT red: [...]` when
a name of `red.tests` did not fail at the red commit, and its item `hygiene` requires every name of `red.tests` among the
recorded failures. An MSL probe compiles a `.metal` file that the ticket writes in a later step, so at the red commit
(step 1: stub and tests) its ctest is not registered and cannot be recorded as failing: tickets 11, 34 and 51 would never
get a red record. The F16 briefs did the same by hand (brief 23: `tests` lists `f16_23_msl_math`, `f16_23_msl_pyramid` and
`f16_23_msl_capture`, `red.tests` is `["phosphor_tests"]`). The probe stays in `tests`: the ready script requires it
registered, executed and passing at the head. Its registration is guarded by `if(APPLE AND PHOSPHOR_XCRUN)`; the ready
script runs only where that guard is true (it starts `tools/syntax_check_macos.sh`, which needs the same compiler), so on
the machine that judges a brief the ctest exists. **One rule for probes (m3):** `render` searches the ticket body for names
that match `\b<phase>_<id>_msl_[a-z0-9_]+\b`; a name found there that is not a test id of the JSON block is refused with
exit 1 and the line `probe ctest <name> is not a test id` (a probe registered in a step and not listed would never be
required by the brief). Every other ctest of `tests` is registered in the ticket's first step together with its stub
(conventions, "Test names and red runs"; ticket 09c registers its ten verbatim ctests in its Step 1), so it exists at the
red commit. A ticket that registers a non-probe ctest in a later step is a ticket defect: the `--red` run reports it as
`NOT red: [...]` and the orchestrator returns the ticket to planning; `render` does not try to detect it.

Machine fields of a gate object (optional keys next to `id`, `level`, `metric`, `threshold`, `control`; the linter accepts
extra keys inside a gate): `argv` (list of strings, the command), `expect_exit` (integer, default 0), `expect_regex`
(optional), `control_argv` (list of strings), `control_expect_exit` (non-zero integer) and/or `control_expect_regex`, `timeout`
(seconds, optional). A gate with `argv` and without `control_argv`, or without any of the two control expectations, is refused:
exit 1 with `gate <id>: argv without control_argv`. `weight` (below) reads the gate's own field `level` and the ticket's
top-level list `needs` of strings (both in the `plan-ticket` block). Mapping: `cmd` = resolved `argv`; `control` = `{"cmd": resolved
control_argv, "expect": "fail", ...the control expectations}`; `timeout` is copied when the gate has it, `weight` is always
written, `expect_regex` only when given, and `artifacts` is never written.

**Locks of a generated gate (lesson of the F16 closure, 2026-12-06).** `tools/f16_gates.py` wraps every gate and every
control in `tools/heavy_lock.py run --weight W`. A correctness run takes the GPU lock of `tools/gpu_lock.py` and nothing
heavier: weight 2 has strict priority over the builds and is reserved for timing windows. Therefore `weight` = 2 only for a
gate of level `L2` or `L3` whose ticket lists `quiet-window` in `needs`; every other gate has `weight` 1 (it occupies one of
the two build slots). A resolved `argv` or `control_argv` whose first element is the application binary (`{APP}` or
`{APP_DEBUG}`) is prefixed with the three elements `python3`, `-I`, `tools/gpu_lock.py` (blocking wait, exit code of the
command), unless `weight` is 2 (under weight 2 the heavy lock already holds the GPU lock file). The gate's one `weight`
decides for both its `argv` and its `control_argv`. A command that starts with
`{PY}` or `{NPY}` is copied as it is: the F17 runners take the GPU lock themselves, with their option `--wait-lock`, and a
ticket never wraps them (ticket 09a).

**The wait for the GPU lock is not charged to the gate's time limit (review 00a-r1, M1).** `tools/f16_gates.py` hands the
gate's `timeout` (default 600 s) to `tools/run_checked.py --timeout`, which wraps the whole command; a blocking wait inside
the command — the `tools/gpu_lock.py` prefix, or a runner's `--wait-lock` — would count against it, and a gate queued
behind a long holder would be killed and recorded red. Under weight 2 this cannot happen (the heavy lock takes the GPU lock
file before it starts `run_checked`). For weight 1 ticket 00b changes the gate runner, for a phase other than `f16`: a
command that starts with the three prefix elements, or that holds the element `--wait-lock`, is a GPU command; the runner
takes the shared GPU lock OUTSIDE `run_checked` and gives the command a private lock file through `F16_GPU_LOCK_FILE`, so
the lock code inside the command finds a free file and waits for nothing (the technique of the F16 battery for its
raw-flock tools). The prefix this ticket writes is therefore a mark the gate runner reads and removes, and the rule for
every F17 tool that starts a GPU process from a gate is: accept `--wait-lock` and take the lock with `gpu_lock.hold`
(tickets 09a, 09f). The test of the wrapping is in ticket 00b.

**Placeholders** (`conventions.md`, "Commands in tickets" and rule R4: eight of them, plus `{DEBUG_DIR}`, asked for by the
grading lane for the hot-reload gate). `resolve_argv(argv, builds, out)` takes `builds`, a dict with exactly the keys
`"writer"`, `"reference"` and `"debug"` whose values are folder paths as strings (relative to the repository, used
verbatim), and `out`, a string used verbatim as `<out>`; it
replaces a whole element `{PY}` by the two elements `python3`, `-I`; `{NPY}` by the twelve elements `uv`, `run`, `--offline`,
`--no-project`, `--python`, `3.13`, `--with`, `mitsuba==3.9.1`, `--with`, `numpy`, `python`, `-I` (the interpreter line the
configure step of `tests/CMakeLists.txt` probes and every numpy ctest uses; no other line is proven to work offline);
`{TESTS}` by `<writer build>/tests/phosphor_tests`; `{SYNTAX}` by the three elements `bash`, `tools/syntax_check_macos.sh`,
`<writer build>` (a bash script: the ready script starts it with `bash` too); `{ARGS}` by `<writer build>/tests/launch_args_check` (ticket 09c); `{APP}` by `<reference build>/phosphor`;
`{APP_DEBUG}` by `<debug build>/phosphor`. `{OUT}` is the only placeholder that may also START an element: `{OUT}` and
`{OUT}/<rest>` become `<out>` and `<out>/<rest>`, with `<out>` = `build/<phase>-gates/<ticket id>/<gate id>/out` (inside the
record folder `tools/f16_gates.py` gives the gate; ticket 00b makes the gate runner create it). The argv and the control argv
of one gate get the same `<out>`. `{DEBUG_DIR}` has the same two forms: `{DEBUG_DIR}` and `{DEBUG_DIR}/<rest>` become
`<debug build>` and `<debug build>/<rest>` (for example `{DEBUG_DIR}/shaders/hot-reload-probe.metallib`), so that no gate
types the Debug folder. `<writer build>` is `--writer-build` (default `build/f16-writer`), `<reference build>` is
`--reference-build` (default `build/f16-reference`), `<debug build>` is `--debug-build` (default `build/f17-debug`). An
element that contains `{` and is none of these forms (for example `--out={OUT}/k`, where `{OUT}` does not start the element) is
refused with exit 1 and `unknown placeholder <element>`.

**Anchors.** For each `{file, find, why}` of the ticket: read `git show <base>:<file>`; `find` must occur exactly once;
`resolve_anchor` returns the 1-based number of the line that holds the first character of `find` and an excerpt of that line
with the two lines before and the two after, each cut at 160 characters. Any other count: exit 1, the line
`anchor broken: <file>: <find> occurs <n> times at <base>`, and no brief file.

**The ticket file.** `render` reads the ticket from the working tree of `--repo`: the one file that matches
`.scratch/<phase>/tickets/<id>-*.md`; no match or more than one: exit 2 and `unknown ticket <id>` (the orchestrator renders
after committing the ticket; `render` does not compare the file with the base). Anchors and the rules file are read at the
base (`git show`). `load_ticket(path)` returns the `plan-ticket` object plus `"file"` (the `path` argument as given) and
`"body"`: the text after the line that closes the `plan-ticket` fence, up to and excluding the first line equal to
`## Cold-read answer key`; that line and everything after it never enter `body` (a ticket without that line keeps its
whole text after the block). The answer key is the cold reader's control and must not reach the writer. A file without
exactly one `plan-ticket` block makes `load_ticket` raise `ValueError("<path>: expected one plan-ticket block, found <n>")`;
`render` then exits 2 with that message.

**The brief file** (default `--out`: `<repo>/.scratch/<phase>/briefs/<id>.md`), in this order: a title line
`# Brief <id> — <title>`; the line `Ticket: .scratch/<phase>/tickets/<file name> sha256 <64 hex of the file bytes> base
<40 hex>`; one line `Standing rules: .scratch/<phase>/writer-rules.md sha256 <hex>` (the hash of
the file at the base; the rules text is never copied into the brief; a base without that file: exit 1 and
`rules file .scratch/<phase>/writer-rules.md missing at <base>`, no brief file); `## Anchors` (per anchor one line
`<file>:<line> — <why>` followed by its excerpt in a plain triple-backtick fence, each excerpt line written
`<line number>: <text>`); `## Commands` (one line per placeholder, in the order `{PY}`, `{NPY}`, `{TESTS}`, `{SYNTAX}`,
`{ARGS}`, `{APP}`, `{APP_DEBUG}`, `{OUT}`, `{DEBUG_DIR}`: the placeholder, ` = `, and its resolved elements joined by one
space, with `{OUT}` shown as `build/<phase>-gates/<id>/<gate id>/out` where `<gate id>` stays literal text, also in a brief
with no gate (each gate's resolved folder is in its `cmd`)); `## Ticket` (`load_ticket(...)["body"]`,
verbatim: never the answer key); the machine block. Two renders of the same ticket at the same base are byte-identical: no
time, no host name, no absolute path.

**Module interface** (imported by tickets 00b and 09b): `load_ticket(path) -> dict` (the `plan-ticket` object plus `"body"` and
`"file"`), `resolve_argv(argv, builds, out) -> list`, `resolve_anchor(repo, base, anchor) -> (line, excerpt)`,
`brief_block(ticket, base, builds, phase) -> dict` (`ticket` as `load_ticket` returns it, `base` the 40-hex commit id,
`builds` as for `resolve_argv`, `phase` the lower-case phase name: it forms the ctest names, the `F17 ` prefix and the
`<out>` of each gate), `render(repo, phase, ticket_id, base, builds) -> str`. Command line:
`{PY} tools/phase_brief.py render --phase f17 --ticket ID --base SHA [--repo DIR] [--writer-build DIR]
[--reference-build DIR] [--debug-build DIR] [--out FILE]`. Exit 0 written, 1 refused (anchor, gate, placeholder), 2 usage or unknown ticket.

**The rules file** `.scratch/f17/writer-rules.md` is the only place where a standing writer rule is written. Sections:
`## Rules` (the bullets under the anchor `## 4. Rules for writers`), `## Commands` (the bullets under the anchor in
`.scratch/f16/b0-spec.md`, plus the three F17 command forms `{TESTS} -tc="F17 <id>:*"`, `{ARGS} <file>` and `{SYNTAX}`, which
the F16 list does not allow), `## Report` (the bullets under the anchor `## 6. Writer report`). A bullet is copied with its continuation lines. In the
copied text `f16` in a path or branch name becomes `<phase>` and a literal ticket id becomes `<id>`; a reference to a
section of an F16 document (`section 6`, `§3.3`, `b0-spec §3`) becomes the section of this file it now points to, or names
the F16 file and section (`.scratch/f16/b0-spec.md §3.3`) when that text was not copied; the co-author line is referred to as "the
co-author line of the ready script" and is not written out.

## Steps
### Step 1 — One copy of the writer rules
- **Do:** Write `.scratch/f17/writer-rules.md` as in Contracts. Change no F16 document.
- **Green:** `rg -c "^- " .scratch/f17/writer-rules.md` prints `20`: the top-level bullets under the three anchors plus the 3
  F17 command forms, computed (2026-12-20) by
  `python3 -I -c "import re; n=lambda f,h,s=0: [s:=s+l.startswith('- ') for l in __import__('itertools').takewhile(lambda l: not re.match('#{1,%d} ' % len(h.split()[0]), l), open(f).read().split(h+chr(10),1)[1].splitlines())] and s; a=n('.scratch/f16/writer-protocol.md','## 4. Rules for writers'); b=n('.scratch/f16/b0-spec.md','### 3.2 Rules stated in the brief (the writer\'s contract)'); c=n('.scratch/f16/writer-protocol.md','## 6. Writer report'); print(a, b, c, a+b+c+3)"`
  → `6 5 6 20` (run it again; if it prints another total, that total is the expected count).
  `rg -n "f16" .scratch/f17/writer-rules.md` lists only the preset names `f16-writer`, `f16-writer-asan`, tool file names
  that start with `tools/f16_` and the F16 file names of the references Contracts keeps (`.scratch/f16/...`).
- **Stop if:** a copied bullet names a file or tool that does not exist in the tree (report the bullet, do not rewrite it).

### Step 2 — Stub and tests of the generator
- **Do:** Write `tools/phase_brief.py` as a stub with the module interface of Contracts: `load_ticket` returns `{}`,
  `resolve_argv` returns its argument unchanged, `resolve_anchor` returns `(0, "")`, `brief_block` returns `{}`, `render`
  returns `""`, and the command line writes an empty file and exits 0. Write `tools/test_phase_brief.py` with the eighteen
  tests of the JSON block. `tools/test_phase_brief.py` is a plain script, no `unittest`: it inserts its own folder
  (`Path(__file__).resolve().parent`) into `sys.path` before `import phase_brief`, `import f16_brief`,
  `import f16_ticket_ready` and `import f16_writer_audit` (`python3 -I` does not add the script's folder:
  `python3 -I -c "import sys; print(sys.flags.safe_path)"` prints `True`; the same rule as `tools/test_f17_registry.py` of
  ticket 02). Each test builds its own temporary git repository; none reads the real `.scratch/f17/` or
  `.scratch/f16/` folders, none uses the network. The script runs every function whose name starts with `test_` (or only
  the ones named as arguments), catches every exception and `SystemExit` of a test and reports it as that test's failure,
  prints one line `FAIL <name>: <reason>` per failing test and a last line `OK` (exit 0) or `FAILED <n>` (exit 1). Register
  it in `tests/f17/00a.cmake` with `f17_add_python(00a stdlib tools/test_phase_brief.py)` (ctest `f17_00a_python`, helper
  of ticket 02). Fixtures and assertions beyond the mutants:
  - **Generator tests** (the thirteen that the Red below lists as failing against the stub of `tools/phase_brief.py`, the
    answer-key test among them): a repository
    (`git init`, one commit) holding fixture tickets under `.scratch/f17/tickets/`, fixture source files for the anchors and
    a fixture `.scratch/f17/writer-rules.md`; phase `f17`, `builds` = `{"writer": "build/f16-writer", "reference":
    "build/f16-reference", "debug": "build/f17-debug"}`. The fixture rules file holds the marker line `RULES-MARKER-00a`.
    `test_00a_block_validates_with_the_brief_parser` renders a ticket `09d` (one gate with `argv`, `control_argv` and `control_expect_exit`) and parses it with
    `f16_brief.parse_text`. Ticket 12 carries gate `BLM-1` (level `L2`) with `argv` `["{APP}", "--frames", "2", "--report",
    "{OUT}/r.json"]`, `control_argv` `["{NPY}", "tools/x.py", "{OUT}/k/control-c", "{APP_DEBUG}"]` and
    `control_expect_exit` 1, and gate `BLM-2` (level `L3`) with a `["{PY}", "tools/x.py"]` argv and control; its `needs`
    is `[]`. Ticket 13 is the same with `needs` `["quiet-window"]`. The placeholder tests call `resolve_argv` on these lists
    with `out` = `build/f17-gates/12/BLM-1/out`; the lock and weight tests read `brief_block` of tickets 12 and 13 (ticket
    13's `{APP}` gate has weight 2 and no `tools/gpu_lock.py` prefix). `test_00a_tests_map_to_ctest_names` uses ticket 12 with test ids
    `F17 12: x`, `F17 12: y`, `f17_12_accepts` and owns `tools/test_f17_a.py`, `tools/test_f17_b.py` and asserts `tests` ==
    `["f17_12_doctest", "f17_12_python", "f17_12_python_f17_b", "f17_12_accepts"]` (order and no duplicate).
    `test_00a_red_leaves_out_the_msl_probe_ctests` uses ticket 34 (test ids `F17 34: a`, `f17_34_msl_blur`) and asserts
    `red` == `{"kind": "cpu", "tests": ["f17_34_doctest"]}`, and ticket 35 (only test id `f17_35_msl_x`) and asserts the
    `gpu` red of Contracts. `test_00a_brief_is_deterministic_and_references_rules` clones the fixture repository twice
    (two different absolute folders), renders ticket 12 at the same base in the first, sleeps 1.1 s, renders in the second,
    and asserts: the two texts are byte-identical, they hold the line `Standing rules: .scratch/f17/writer-rules.md sha256
    <hex>` with `<hex>` = `hashlib.sha256` of the fixture rules file, and they contain neither the fixture marker line of
    that rules file nor the absolute folder of either clone. `test_00a_answer_key_stays_out_of_the_brief` uses a ticket
    whose text ends with `## Out of scope`, `Nothing.`, a blank line, `## Cold-read answer key` and `- KEY-LINE-00a`, and
    asserts that the render holds `## Ticket` and `Nothing.` and holds neither `Cold-read answer key` nor `KEY-LINE-00a`,
    and that `load_ticket(path)["body"]` holds neither.
  - **Protected list:** `protected('f16') == PROTECTED`; for `protected('f17')` each of `.scratch/f17/tickets/12-x.md`,
    `.scratch/f17/reviews/12-r1.md`, `.scratch/f17/cold-read/12-r1.json`, `.scratch/f17/briefs/12.md`,
    `.scratch/f17/conventions.md`, `.scratch/f17/epics.json`, `tools/phase_brief.py` is matched by some pattern (`re.search`),
    and neither `.scratch/f17/briefs/12-report.md` nor `.scratch/f17/rehearsal/DOF-2.json` is matched by any. A
    `protected` that returns `PROTECTED` alone, or that protects all of `.scratch/<NAME>/`, fails.
  - **Phase of the parser** (`test_00a_phase_default_keeps_f16_paths`): a repository created with `git init -b phase/f16`
    whose commit holds `.scratch/f16/briefs/06.md` (a valid brief of ticket 06 with base `'a'*40`) and
    `.scratch/zz/briefs/06.md` (the same with base `'b'*40`); a second branch `phase/zz` adds a commit that changes
    `.scratch/zz/briefs/06.md` to base `'c'*40`. Asserts: `read_from_phase('06', repo)['base'] == 'a'*40` (the default
    keeps the F16 path); `read_from_phase('06', repo, 'phase/f16', phase='zz')['base'] == 'b'*40`; and
    `{PY} tools/f16_brief.py get base --from-phase 06 --repo <repo> --phase zz` prints `"` + `'c'*40` + `"` (branch
    `phase/zz`, folder `.scratch/zz/briefs/`).
  - **Ready script and audit** (`test_00a_ready_run_reads_the_phase`, `test_00a_ready_command_line_reads_the_phase_branch`,
    `test_00a_audit_snapshot_keeps_the_phase`) share one builder: `git init -b phase/zz`; commit A (the base) holds
    `.gitignore` (`build/`), `src/a.txt`, copies of `tools/f16_ticket_ready.py` and `tools/f16_brief.py` taken from the tree
    under test, and the four paths of `CANONICAL_TOOLS` with any text; commit B on `phase/zz` adds
    `.scratch/zz/briefs/06.md` = `{"ticket": "06", "wave": 0, "base": <A>, "allow": ["src/a.txt"], "red": {"kind": "gpu",
    "reason": "fixture"}, "tests": [], "gates": []}` in a `json f16-brief` fence; then `git checkout -b zz/06 <A>`, a change
    to `src/a.txt`, a new `.scratch/zz/briefs/06-report.md`, and one commit with subject `06: change` and body line
    `'Co-Authored-By: Claude Sonnet 5.5 ' + CO_AUTHOR[CO_AUTHOR.rindex(' <') + 1:]` (the address of `CO_AUTHOR`, a model other
    than the one it names).
    `test_00a_ready_run_reads_the_phase` asserts: `run_ready(repo, '06', brief, skip_build=True, phase='zz') == 0`,
    `build/zz-ready/ready.json` exists and `build/f16-ready` does not (checked before the next call, which creates it); `red_record(repo, '06', 'zz') == repo /
    'build/zz-ready/red-06.json'`; the same `run_ready` without `phase` returns 1; on a fresh `zz/06` from A, a commit that
    adds `.scratch/zz/tickets/06-x.md` (also added to the `allow` of the brief passed) returns 1 with `.scratch/zz/tickets/06-x.md: protected path`
    in the evidence of `build/zz-ready/triage.json`; a commit whose only co-author line is
    `'Co-Authored-By: Claude Sonnet 5.5 <someone>'` (another address) returns 1 at the item `hygiene`. Any one place of Contracts that
    ignores the phase (branch, report path, hygiene, output folder, `red_record`, protected list) fails one of these.
    `test_00a_ready_command_line_reads_the_phase_branch` runs, on the `zz/06` commit with the Sonnet line,
    `[sys.executable, '-I', <tools>/f16_ticket_ready.py, '06', '--repo', <repo>, '--phase', 'zz', '--skip-build']` and the
    same with `--canonical` added; each exits 0 and prints `f16_ticket_ready 06: GREEN` (the fixture has no branch
    `phase/f16`, so a `--phase-ref` default left at `phase/f16`, or a canonical child that did not get `--phase`, exits 1).
    `test_00a_audit_snapshot_keeps_the_phase` uses the repository on `zz/06` as `--slot`, `--phase-worktree` and
    `--main-checkout`, writes the snapshots outside it, and calls `f16_writer_audit.main(['snapshot', '--phase', 'zz', '--slot', R, '--ticket', '06',
    '--phase-worktree', R, '--main-checkout', R, '--out', F1])` — `--phase zz` pinned right after `'snapshot'`, before the
    real `--phase-worktree`, so that before the change argparse takes it as `--phase-worktree zz` and the later
    `--phase-worktree R` overwrites it (`python3 -I` with the snapshot subparser of the tool rebuilt and this argv prints
    `Namespace(verb='snapshot', slot='R', ticket='06', phase_worktree='R', main_checkout='R', out='F')`): the stub-era
    snapshot is valid and lacks only `"phase"` — and the same argv without `'--phase', 'zz'` into F2. It asserts first
    that `"phase"` is `"zz"` in F1 and `"f16"` in F2, and that
    `f16_writer_audit.check(snap, <A>, None, None, None, <tools>/f16_gpu_process_set.json)` returns no failure with item
    `slot-branch` for the first and one for the second (it asserts on that item only).
- **Red:** `{PY} tools/test_phase_brief.py` ends with `FAILED 18` (the JSON block lists 18 tests:
  `python3 -I -c "import json; t=open('.scratch/f17/tickets/00a-generated-briefs-and-writer-rules.md').read(); print(len(json.loads(t.split(chr(10)+chr(96)*3,1)[0].split(chr(10),1)[1])['tests']))"`
  → `18`). Thirteen fail against the stub of `tools/phase_brief.py` by value: line 0 instead of 3
  (`test_00a_anchor_resolves_to_line`); exit 0 instead of 1, three times (`test_00a_broken_anchor_refuses_the_brief`,
  `test_00a_gate_argv_without_control_is_refused`, `test_00a_probe_ctest_named_in_the_text_must_be_a_test_id`); an empty
  render, three times (`test_00a_block_validates_with_the_brief_parser`: no `json f16-brief` block;
  `test_00a_brief_is_deterministic_and_references_rules`: no `Standing rules` line;
  `test_00a_answer_key_stays_out_of_the_brief`: no `## Ticket`); an empty block, four times
  (`test_00a_tests_map_to_ctest_names`, `test_00a_red_leaves_out_the_msl_probe_ctests`,
  `test_00a_application_gate_runs_under_the_gpu_lock`, `test_00a_weight_two_only_for_a_quiet_window`); a list returned
  unchanged, twice (`test_00a_placeholders_resolve_whole_elements`, `test_00a_npy_out_and_debug_binary_resolve`). Five fail
  against the unchanged F16 tools: `test_00a_protected_list_spares_rehearsal_records` (`AttributeError`, reported as
  `no protected(phase)`), `test_00a_phase_default_keeps_f16_paths` (`TypeError`: `read_from_phase` has no `phase`),
  `test_00a_ready_run_reads_the_phase` (`TypeError`: `run_ready` has no `phase`),
  `test_00a_ready_command_line_reads_the_phase_branch` (exit 1 instead of 0: argparse reads `--phase zz` as `--phase-ref
  zz`, see Contracts) and `test_00a_audit_snapshot_keeps_the_phase` (the snapshot has no `"phase"`: argparse reads
  `--phase` as `--phase-worktree`).
- **Green:** after steps 3 to 5 it prints `OK`.
- **Stop if:** a test needs the real ticket folder or the network to pass; or a test passes against the stub.

### Step 3 — Phase parameter in the brief parser
- **Do:** Change `tools/f16_brief.py` as in Contracts (pattern, `read_from_phase`, `--phase`).
- **Green:** `{PY} tools/f16_brief.py --self-test` exits 0 and prints a line starting with `f16_brief: valid brief accepted;`.
  `{PY} tools/test_phase_brief.py test_00a_phase_default_keeps_f16_paths` prints `OK`.
- **Stop if:** a case of the existing self-test relies on a ticket id with a letter after `c` being refused.

### Step 4 — Phase parameter in the ready script and the writer audit
- **Do:** Change `tools/f16_ticket_ready.py` and `tools/f16_writer_audit.py` as in Contracts.
- **Green:** `{PY} tools/f16_ticket_ready.py --self-test` exits 0 and prints a line starting with
  `f16_ticket_ready: valid change green;`. `{PY} tools/test_f16_writer_audit.py` exits 0.
  `{PY} tools/test_phase_brief.py test_00a_protected_list_spares_rehearsal_records test_00a_ready_run_reads_the_phase
  test_00a_ready_command_line_reads_the_phase_branch test_00a_audit_snapshot_keeps_the_phase` prints `OK`.
  `rg -n "f16/|f16-ready|phase/f16|scratch/f16" tools/f16_ticket_ready.py` lists only lines of these kinds: the module
  docstring (before the first `import`), the `PROTECTED` assignment, an `add_argument(... help=...)` string, a line inside
  `def self_test`, and the line `tempfile.mkdtemp(prefix='f16-ready-')` (kept, see Contracts). A comment or docstring this ticket adds does
not contain any of the four searched strings.
- **Stop if:** another place of either file builds a path or a branch name from the literal `f16` and is not in the list of
  Contracts (report the line; the list is then incomplete).

### Step 5 — The generator
- **Do:** Replace the stub of `tools/phase_brief.py` by the code of Contracts.
- **Green:** `{PY} tools/test_phase_brief.py` prints `OK`.
- **Stop if:** the block of a real ticket cannot satisfy `f16_brief.validate` without a key this ticket does not map.

### Step 6 — Render one real brief
- **Do:** First the orchestrator commits `.scratch/f17/writer-rules.md` (step 1) on `phase/f17`: `render` reads the rules
  file at the base and refuses a base without it. Then run `{PY} tools/phase_brief.py render --phase f17 --ticket 02 --base phase/f17 --out <a file in the
  scratch folder of the session>`, then `{PY} tools/f16_brief.py validate <that file>`.
- **Green:** the second command exits 0 and prints `f16_brief: brief 02 valid (0 gates)`.
- **Stop if:** an anchor of ticket 02 is reported broken (the tree is not the one ticket 02 was written for).

## Done when
In this order, all L0/L1 and all run by the orchestrator on the CPU: ctest `f17_00a_python` passes
(`{PY} tools/test_phase_brief.py` → `OK`, 18 tests);
`{PY} tools/f16_brief.py --self-test` → exit 0; `{PY} tools/f16_ticket_ready.py --self-test` → exit 0;
`{PY} tools/f16_gates.py --self-test` → exit 0 (it imports the changed parser); `{PY} tools/test_f16_writer_audit.py` → exit 0;
`{PY} tools/test_f16_closure_merge.py` → exit 0 and `{PY} tools/test_f16_battery_reader.py` → exit 0 (the other importers
of `f16_brief`: `tools/f16_battery.py` matches gate tickets with `f16_brief.TICKET.match` and the closure-merge test imports
the module, `tools/test_f16_closure_merge.py:18`; the four battery manifest tests `tools/test_f16_battery_manifest.py:24`,
`tools/test_f16_battery_manifest_b.py:23`, `tools/test_f16_battery_manifest_c.py:25` and
`tools/test_f16_battery_manifest_d.py:26` (each `import f16_brief`, read 2026-12-18) import it too and are not run here;
the widened pattern `[a-z]` only admits more ids, so nothing they accepted is refused, and these two runs show it);
the render and validation of step 6.

## Out of scope
The computed implementation state, the device manifest and the pending registry (ticket 00b). The device smoke (ticket 09b).
Changes to `tools/phase_plan.py` and `TEMPLATE.md` (planning tickets). Renaming the F16 tools or presets. The lock policy of
the final battery (ticket 95: the F16 battery holds weight 2 around its correctness rows for a reason of its own, the
compile latency of the activation rigs; that decision is not copied here). Creating `{OUT}` and the phase parameter of
`tools/f16_gates.py` (ticket 00b, Contracts, "Minimal change to `tools/f16_gates.py`").

## Cold-read answer key
- Files touched: the seven files of `owns`. Applied by the orchestrator on the phase branch after ticket 02 and before
  ticket 00b, without a brief and without a ready record (it changes protected tools); the first ticket with a generated
  brief is the first one after 00b.
- First red test: `test_00a_anchor_resolves_to_line`, which fails by value against the stub (line 0 instead of 3); the
  script ends with `FAILED 18` (thirteen against the generator stub, five against the unchanged F16 tools).
- The brief's `## Ticket` section stops before `## Cold-read answer key` (`load_ticket` cuts `body` there).
- `--phase` of the ready script and the audit is proven by three tests on a fixture with a branch `phase/zz` and no
  `phase/f16`.
- Red list of a brief: the test list without the `<phase>_<id>_msl_*` probes; a probe named in the text must be a test id.
- Protected for a phase other than `f16`: the planning folders `tickets`, `reviews`, `cold-read`, never `rehearsal`.
- Locks of a generated gate: weight 2 only with `quiet-window`; an `{APP}` command is prefixed with `tools/gpu_lock.py`;
  a `{PY}` / `{NPY}` runner command is never wrapped by a ticket; the gate runner of ticket 00b keeps the lock wait
  outside the time limit.
- Command that proves the ticket is written: `{PY} tools/test_phase_brief.py` printing `OK` (ctest `f17_00a_python`), then
  the three self-tests of the F16 tools exiting 0.
- Stops: a copied rule naming a missing file; a self-test relying on the old id pattern; a literal `f16` outside the listed
  places; a real ticket whose block cannot be validated; a broken anchor of ticket 02.
