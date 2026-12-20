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
   "mutant": "keep 'rehearsal' in the protected expression: f16_ticket_ready.protected('f17') matches '.scratch/f17/rehearsal/DOF-2.json', a file ticket 27 owns, instead of matching no entry"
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
   "mutant": "leave {OUT} unresolved inside an element: the control argv holds '{OUT}/k/control-c' instead of 'build/f17-gates/12/BLM-1/out/k/control-c'"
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
   "mutant": "write the generation time into the header: two renders of the same ticket at the same base differ"
  },
  {
   "id": "test_00a_phase_default_keeps_f16_paths",
   "level": "L1",
   "mutant": "ignore the phase argument when building the path in read_from_phase: the f17 call returns the base sha of the f16 fixture brief"
  }
 ],
 "gates": [],
 "state": "reviewed"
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
  resolved to `phase/<NAME>` when not given); the call that reads the brief, which passes `phase=<NAME>`. `--canonical`
  forwards `--phase` in the argv it rebuilds (anchor). The preset names, the build folders `build/f16-writer*`, the constant
  `WRITER_METALLIB` and `tools/f16_build.sh` stay unchanged. For a phase other than `f16` the item `hygiene` accepts a commit
  body with a line that starts with `Co-Authored-By: Claude ` and ends with the same angle-bracket address as `CO_AUTHOR`
  (the model name is free: F17 writers are not all the model the constant names); for `f16` the check stays the equality.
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
  `check` builds the expected branch from `snap.get("phase", "f16")` (anchor).

**Ticket fields this tool reads, and the brief key each becomes.**

| brief key | value |
|---|---|
| `ticket` | the ticket `id` |
| `wave` | always `0` (required by the validator, read by nothing) |
| `base` | the `--base` argument, resolved to 40 hex digits with `git rev-parse` |
| `allow` | the ticket's `owns`, in the ticket's order (the ready script adds the report file itself) |
| `tests` | ctest names (conventions, "Test names and red runs"), in this order and without duplicates: `<phase>_<id>_doctest` when any test id starts with `F17 ` (upper-cased phase name and a space); `<phase>_<id>_python` for the first owned file `tools/test_<stem>.py` in the order of `owns`, and `<phase>_<id>_python_<stem>` for every further one; every test id that starts with `<phase>_<id>_` and matches `^[a-z0-9_]+$`, verbatim (a ctest declared by the ticket's own registration file, such as `f17_09c_accepts`). A doctest case name or a Python function name never enters the list. An MSL probe ctest `<phase>_<id>_msl_<stem>` (helper `f17_add_msl` of ticket 02, conventions rule R7) enters through this last rule: the ticket lists it as a test id |
| `red` | `{"kind": "cpu", "tests": <the list of `tests` without every name that starts with `<phase>_<id>_msl_`>}` when that list is not empty, otherwise `{"kind": "gpu", "reason": "no CPU test: the red is shown by the orchestrator at merge"}` |
| `gates` | one entry per ticket gate that carries the machine fields below; a gate without them yields no entry and one output line `gate <id>: no argv (not runnable from the brief)` |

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
required by the brief).

Machine fields of a gate object (optional keys next to `id`, `level`, `metric`, `threshold`, `control`; the linter accepts
extra keys inside a gate): `argv` (list of strings, the command), `expect_exit` (integer, default 0), `expect_regex`
(optional), `control_argv` (list of strings), `control_expect_exit` (non-zero integer) and/or `control_expect_regex`, `timeout`
(seconds, optional). A gate with `argv` and without `control_argv`, or without any of the two control expectations, is refused:
exit 1 with `gate <id>: argv without control_argv`. Mapping: `cmd` = resolved `argv`; `control` = `{"cmd": resolved
control_argv, "expect": "fail", ...the control expectations}`.

**Locks of a generated gate (lesson of the F16 closure, 2026-12-06).** `tools/f16_gates.py` wraps every gate and every
control in `tools/heavy_lock.py run --weight W`. A correctness run takes the GPU lock of `tools/gpu_lock.py` and nothing
heavier: weight 2 has strict priority over the builds and is reserved for timing windows. Therefore `weight` = 2 only for a
gate of level `L2` or `L3` whose ticket lists `quiet-window` in `needs`; every other gate has `weight` 1 (it occupies one of
the two build slots). A resolved `argv` or `control_argv` whose first element is the application binary (`{APP}` or
`{APP_DEBUG}`) is prefixed with the three elements `python3`, `-I`, `tools/gpu_lock.py` (blocking wait, exit code of the
command), unless `weight` is 2 (under weight 2 the heavy lock already holds the GPU lock file). A command that starts with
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
grading lane for the hot-reload gate). `resolve_argv(argv, builds, out)`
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
element that contains `{` and is none of these forms is refused with exit 1 and `unknown placeholder <element>`.

**Anchors.** For each `{file, find, why}` of the ticket: read `git show <base>:<file>`; `find` must occur exactly once;
`resolve_anchor` returns the 1-based number of the line that holds the first character of `find` and an excerpt of that line
with the two lines before and the two after, each cut at 160 characters. Any other count: exit 1, the line
`anchor broken: <file>: <find> occurs <n> times at <base>`, and no brief file.

**The brief file** `.scratch/<phase>/briefs/<id>.md`, in this order: a title line `# Brief <id> — <title>`; one line naming the
ticket file with its sha256 and the base; one line `Standing rules: .scratch/<phase>/writer-rules.md sha256 <hex>` (the hash of
the file at the base; the rules text is never copied into the brief); `## Anchors` (one `<file>:<line> — <why>` and its
excerpt per anchor); `## Commands` (each placeholder with its resolved value); `## Ticket` (the ticket body after the
`plan-ticket` block, verbatim); the machine block. Two renders of the same ticket at the same base are byte-identical: no
time, no host name, no absolute path.

**Module interface** (imported by tickets 00b and 09b): `load_ticket(path) -> dict` (the `plan-ticket` object plus `"body"` and
`"file"`), `resolve_argv(argv, builds, out) -> list`, `resolve_anchor(repo, base, anchor) -> (line, excerpt)`,
`brief_block(ticket, base, builds) -> dict`, `render(repo, phase, ticket_id, base, builds) -> str`. Command line:
`{PY} tools/phase_brief.py render --phase f17 --ticket ID --base SHA [--repo DIR] [--writer-build DIR]
[--reference-build DIR] [--debug-build DIR] [--out FILE]`. Exit 0 written, 1 refused (anchor, gate, placeholder), 2 usage or unknown ticket.

**The rules file** `.scratch/f17/writer-rules.md` is the only place where a standing writer rule is written. Sections:
`## Rules` (the bullets under the anchor `## 4. Rules for writers`), `## Commands` (the bullets under the anchor in
`.scratch/f16/b0-spec.md`, plus the three F17 command forms `{TESTS} -tc="F17 <id>:*"`, `{ARGS} <file>` and `{SYNTAX}`, which
the F16 list does not allow), `## Report` (the bullets under the anchor `## 6. Writer report`). In the copied text `f16` in a
path or branch name becomes `<phase>` and a literal ticket id becomes `<id>`; the co-author line is referred to as "the
co-author line of the ready script" and is not written out.

## Steps
### Step 1 — One copy of the writer rules
- **Do:** Write `.scratch/f17/writer-rules.md` as in Contracts. Change no F16 document.
- **Green:** `rg -c "^- " .scratch/f17/writer-rules.md` prints a count equal to the number of bullets under the three anchors
  plus 3 (the F17 command forms); `rg -n "f16" .scratch/f17/writer-rules.md` lists only the preset names `f16-writer`,
  `f16-writer-asan` and tool file names that start with `tools/f16_`.
- **Stop if:** a copied bullet names a file or tool that does not exist in the tree (report the bullet, do not rewrite it).

### Step 2 — Stub and tests of the generator
- **Do:** Write `tools/phase_brief.py` as a stub with the module interface of Contracts: `load_ticket` returns `{}`,
  `resolve_argv` returns its argument unchanged, `resolve_anchor` returns `(0, "")`, `brief_block` returns `{}`, `render`
  returns `""`, and the command line writes an empty file and exits 0. Write `tools/test_phase_brief.py` with the fourteen
  tests of the JSON block. Each test builds a temporary git repository (`git init`, one commit) holding a fixture ticket,
  fixture source files for the anchors and a fixture rules file; none reads the real `.scratch/f17/tickets/`. The script
  runs every function whose name starts with `test_`, prints one line `FAIL <name>: <reason>` per failing test and a last
  line `OK` (exit 0) or `FAILED <n>` (exit 1). Register it in `tests/f17/00a.cmake` with
  `f17_add_python(00a stdlib tools/test_phase_brief.py)` (ctest `f17_00a_python`, helper of ticket 02).
- **Red:** `{PY} tools/test_phase_brief.py` ends with `FAILED 14`: twelve tests fail against the stub by value (line 0
  instead of 3; exit 0 instead of 1, three times — the broken anchor, the gate without a control, the unlisted probe; an
  empty block, five times — the four of round 1 and the red list; an empty render; a list returned unchanged, twice — the
  `{PY}` test and the `{OUT}` test), `test_00a_phase_default_keeps_f16_paths` fails because `read_from_phase` does not
  accept `phase` yet, and `test_00a_protected_list_spares_rehearsal_records` fails because the ready script has no
  `protected` function yet (the test catches the `AttributeError` and reports `no protected(phase)`).
- **Green:** after steps 3 to 5 it prints `OK`.
- **Stop if:** a test needs the real ticket folder or the network to pass; or a test passes against the stub.

### Step 3 — Phase parameter in the brief parser
- **Do:** Change `tools/f16_brief.py` as in Contracts (pattern, `read_from_phase`, `--phase`).
- **Green:** `{PY} tools/f16_brief.py --self-test` exits 0 and prints a line starting with `f16_brief: valid brief accepted;`.
  `test_00a_phase_default_keeps_f16_paths` passes.
- **Stop if:** a case of the existing self-test relies on a ticket id with a letter after `c` being refused.

### Step 4 — Phase parameter in the ready script and the writer audit
- **Do:** Change `tools/f16_ticket_ready.py` and `tools/f16_writer_audit.py` as in Contracts.
- **Green:** `{PY} tools/f16_ticket_ready.py --self-test` exits 0 and prints a line starting with
  `f16_ticket_ready: valid change green;`. `{PY} tools/test_f16_writer_audit.py` exits 0.
  `test_00a_protected_list_spares_rehearsal_records` passes. `rg -n "f16/|f16-ready|phase/f16|scratch/f16" tools/f16_ticket_ready.py`
  lists, outside the docstring, the help strings, the `PROTECTED` list, the self-test and the one line
  `tempfile.mkdtemp(prefix='f16-ready-')` (kept, see Contracts), only lines that now read the phase.
- **Stop if:** another place of either file builds a path or a branch name from the literal `f16` and is not in the list of
  Contracts (report the line; the list is then incomplete).

### Step 5 — The generator
- **Do:** Replace the stub of `tools/phase_brief.py` by the code of Contracts.
- **Green:** `{PY} tools/test_phase_brief.py` prints `OK`.
- **Stop if:** the block of a real ticket cannot satisfy `f16_brief.validate` without a key this ticket does not map.

### Step 6 — Render one real brief
- **Do:** Run `{PY} tools/phase_brief.py render --phase f17 --ticket 02 --base <tip of the phase branch> --out <a file in the
  scratch folder of the session>`, then `{PY} tools/f16_brief.py validate <that file>`.
- **Green:** the second command exits 0 and prints `f16_brief: brief 02 valid (0 gates)`.
- **Stop if:** an anchor of ticket 02 is reported broken (the tree is not the one ticket 02 was written for).

## Done when
In this order, all L0/L1 and all run by the orchestrator on the CPU: ctest `f17_00a_python` passes
(`{PY} tools/test_phase_brief.py` → `OK`, 14 tests);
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
`tools/f16_gates.py` (ticket 00b).

## Cold-read answer key
- Files touched: the seven files of `owns`. Applied by the orchestrator on the phase branch after ticket 02 and before
  ticket 00b, without a brief and without a ready record (it changes protected tools); the first ticket with a generated
  brief is the first one after 00b.
- First red test: `test_00a_anchor_resolves_to_line`, which fails by value against the stub (line 0 instead of 3); the
  script ends with `FAILED 14`.
- Red list of a brief: the test list without the `<phase>_<id>_msl_*` probes; a probe named in the text must be a test id.
- Protected for a phase other than `f16`: the planning folders `tickets`, `reviews`, `cold-read`, never `rehearsal`.
- Locks of a generated gate: weight 2 only with `quiet-window`; an `{APP}` command is prefixed with `tools/gpu_lock.py`;
  a `{PY}` / `{NPY}` runner command is never wrapped by a ticket; the gate runner of ticket 00b keeps the lock wait
  outside the time limit.
- Command that proves the ticket is written: `{PY} tools/test_phase_brief.py` printing `OK` (ctest `f17_00a_python`), then
  the three self-tests of the F16 tools exiting 0.
- Stops: a copied rule naming a missing file; a self-test relying on the old id pattern; a literal `f16` outside the listed
  places; a real ticket whose block cannot be validated; a broken anchor of ticket 02.
