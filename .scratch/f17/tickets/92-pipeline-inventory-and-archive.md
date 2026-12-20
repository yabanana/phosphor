```json plan-ticket
{
 "id": "92",
 "title": "Pipelines at the tip: the script completed by the targeted harvest, nothing of earlier phases dropped, an F17 case in the pipeline-script test, the archive serving every F17 pipeline",
 "epic": "F17.9",
 "kind": "integration",
 "roadmap": [
  "F17.1",
  "F17.2",
  "F17.3",
  "F17.4",
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "92b",
   "why": "the commands add, audit and lost, the row table and the keys archive-<row> are its files"
  },
  {
   "id": "02",
   "why": "the doctest file is registered as f17_92_doctest through the helper f17_add_doctest"
  },
  {
   "id": "01",
   "why": "the baseline manifest names the commit whose script is the 'before' of gate CHN-7b, and holds the baseline archive the control of CHN-7c passes"
  },
  {
   "id": "07b",
   "why": "the chain host requests the pipeline post_pre_exposure of ticket 07a in a run"
  },
  {
   "id": "08b",
   "why": "the fixture pass requests post_fixture"
  },
  {
   "id": "13",
   "why": "the bloom stage requests its four pipelines"
  },
  {
   "id": "14",
   "why": "the lens dirt requests post_bloom_composite_dirt"
  },
  {
   "id": "24",
   "why": "the depth-of-field stage requests its seven pipelines"
  },
  {
   "id": "34",
   "why": "the motion-blur stage requests its five pipelines"
  },
  {
   "id": "45",
   "why": "the display operators request their three pipelines"
  },
  {
   "id": "52",
   "why": "the fused display pass requests its two pipelines"
  },
  {
   "id": "46",
   "why": "it is the last ticket that changes the display kernel: the harvest and the archive are taken after it"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D19"
 ],
 "lane": "closure",
 "owns": [
  "shaders/pipelines.mtl4-json",
  "tests/f17/test_pipeline_script_f17.cpp",
  "tests/f17/92.cmake",
  ".scratch/f17/pipelines.md"
 ],
 "anchors": [
  {
   "file": "tests/test_pipeline_script.cpp",
   "find": "covers the F16 transparency, particle and decal pipelines (targeted harvest prep)",
   "why": "the existing cases name the pipelines of earlier phases by hand: they must stay green after every change of the script, and no existing case knows an F17 kernel"
  },
  {
   "file": "tests/test_pipeline_script.cpp",
   "find": "#include <json.hpp> // nlohmann::json, bundled with tinygltf",
   "why": "the JSON reader the new test file uses, with the same include"
  },
  {
   "file": "cmake/PipelineArchive.cmake",
   "find": "set(PHOSPHOR_ARCHIVE_ARCHS \"native\" CACHE STRING \"GPU architectures of the pipeline archive: native | floor | all\")",
   "why": "the archive is built from the committed script at build time; floor builds the multi-architecture archive whose slice offsets have a budget"
  },
  {
   "file": "tools/f16_archive_metrics.py",
   "find": "print(f\"fat: within budget (last offset below {budget})\")",
   "why": "the line gate CHN-7d expects from the archive metrics tool"
  },
  {
   "file": "tools/archive_build_time.py",
   "find": "Runs exactly the metal-tt command of the build (taken from `ninja -t commands phosphor_archive`) `--runs` times on the",
   "why": "the existing measure of the archive build time, reported in step 5"
  }
 ],
 "tests": [
  {
   "id": "F17 92: a script without one F17 kernel is reported by name",
   "level": "L1",
   "mutant": "return an empty list from f17MissingKernels: the fixture script without post_grade reports nothing instead of {post_grade}"
  },
  {
   "id": "F17 92: a kernel listed twice or only as a specialised function is reported",
   "level": "L1",
   "mutant": "count a specialised descriptor as the kernel itself: the fixture whose only post_fixture pipeline is specialised reports nothing instead of {post_fixture}"
  },
  {
   "id": "F17 92: control case fails only when F17_CONTROL_FAIL is set",
   "level": "L1",
   "mutant": "ignore the variable: with F17_CONTROL_FAIL=1 in the environment the suite reports 0 failed and the control of gate CHN-8a (ticket 94) is not detected"
  },
  {
   "id": "F17 92: the committed pipeline script holds one compute pipeline per F17 kernel",
   "level": "L1",
   "mutant": "delete the compute descriptor of post_dof_gather from shaders/pipelines.mtl4-json: the case lists post_dof_gather instead of an empty list"
  }
 ],
 "gates": [
  {
   "id": "CHN-7a",
   "level": "L1",
   "metric": "the command audit of tools/f17_pipeline_harvest.py (ticket 92b) on the tip: kernels of the files shaders/post_*.metal that no row lists (the compile probes the row table excludes by name in not_pipelines, today post_common_probe of ticket 05, are not kernels of a pipeline and are subtracted; an excluded name the scan does not find is a problem), listed functions without a kernel, listed functions without a pipeline in the committed script",
   "threshold": "0 problems (the last line reads 'audit: <k> kernels, <l> listed, <m> in the script, 0 problems')",
   "threshold_value": 0,
   "control": "the same audit on the script of the baseline commit (--script-manifest names the manifest of ticket 01): every listed function is MISSING and the command exits 1",
   "argv": [
    "{PY}",
    "tools/f17_pipeline_harvest.py",
    "audit"
   ],
   "expect_exit": 0,
   "expect_regex": "^audit: [0-9]+ kernels, [0-9]+ listed, [0-9]+ in the script, 0 problems$",
   "control_argv": [
    "{PY}",
    "tools/f17_pipeline_harvest.py",
    "audit",
    "--script-manifest",
    "build/f17-baseline/MANIFEST.json"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^MISSING ",
   "timeout": 300
  },
  {
   "id": "CHN-7b",
   "level": "L1",
   "metric": "pipeline descriptors of the script at the baseline commit of ticket 01 whose semantic key is absent from the committed script of the tip (command lost of ticket 92b): what a full re-harvest would have dropped",
   "threshold": "0 missing (the last line reads 'lost: 0 of <m> descriptors are missing')",
   "threshold_value": 0,
   "control": "the same command with --reverse: the descriptors this phase added are missing from the baseline script, so the count is above 0 and the command exits 1 (the comparison sees a missing descriptor, and the tip script really holds more than the baseline)",
   "argv": [
    "{PY}",
    "tools/f17_pipeline_harvest.py",
    "lost",
    "--old-manifest",
    "build/f17-baseline/MANIFEST.json",
    "--new",
    "shaders/pipelines.mtl4-json"
   ],
   "expect_exit": 0,
   "expect_regex": "^lost: 0 of [0-9]+ descriptors are missing$",
   "control_argv": [
    "{PY}",
    "tools/f17_pipeline_harvest.py",
    "lost",
    "--old-manifest",
    "build/f17-baseline/MANIFEST.json",
    "--new",
    "shaders/pipelines.mtl4-json",
    "--reverse"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^lost: [1-9][0-9]* of [0-9]+ descriptors are missing$",
   "timeout": 300
  },
  {
   "id": "CHN-7c",
   "level": "L3",
   "metric": "for each row of the table of ticket 92b (keys archive-<row>, API validation off as Metal requires for archive lookups): pipelines.archiveHits, archiveMisses, archiveUnavailable and failures of the run with the archive built from the committed script, against the same counters of the run without any F17 option (key archive-base)",
   "threshold": "per row: failures 0, misses and unavailable not above the base run, hits above the base run (the pipelines the row adds were found in the archive)",
   "threshold_value": 0,
   "control": "the runner control baseline-archive of each key (--pipeline-archive naming the frozen archive of the baseline build, which holds no F17 pipeline): hits cannot grow and the evaluator must fail on the control folder; the runner exits 3 when a control does not fail",
   "argv": [
    "{PY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "archive-chain",
    "--only",
    "archive-fixture",
    "--only",
    "archive-bloom",
    "--only",
    "archive-bloom-dirt",
    "--only",
    "archive-dof",
    "--only",
    "archive-motion-blur",
    "--only",
    "archive-display",
    "--only",
    "archive-fused",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_check.py",
    "control",
    "--out",
    "{OUT}",
    "--key",
    "archive-bloom",
    "--control",
    "baseline-archive"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS archive-bloom baseline-archive",
   "timeout": 1800
  },
  {
   "id": "CHN-7d",
   "level": "L3",
   "metric": "tools/f16_archive_metrics.py on the committed script, the native archive of the reference build and the multi-architecture archive of build/f17-archive-floor: descriptor total, archive bytes, offset of the last slice",
   "threshold": "the last slice starts below the budget of the tool (3 800 000 000 bytes, its default; the line 'fat: within budget'); the descriptor total and the archive bytes are recorded in .scratch/f17/pipelines.md, not gated",
   "control": "the same command with --budget-bytes 1: the tool prints 'fat: over budget' and exits 1",
   "argv": [
    "{PY}",
    "tools/f16_archive_metrics.py",
    "--script",
    "shaders/pipelines.mtl4-json",
    "--archive",
    "build/f16-reference/shaders/phosphor-archive.metallib",
    "--fat",
    "build/f17-archive-floor/shaders/phosphor-archive.metallib"
   ],
   "expect_exit": 0,
   "expect_regex": "^fat: within budget",
   "control_argv": [
    "{PY}",
    "tools/f16_archive_metrics.py",
    "--fat",
    "build/f17-archive-floor/shaders/phosphor-archive.metallib",
    "--budget-bytes",
    "1"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^fat: over budget",
   "timeout": 300
  }
 ],
 "state": "reviewed"
}
```

## Objective
At the tip the committed pipeline script holds every pipeline an F17 run requests and every pipeline it held before the
phase; a test on every platform says so; the archive built from it serves the F17 pipelines at run time.

## Contracts

**The one rule for the script in this phase (review finding 92/B1; open item H10).** `shaders/pipelines.mtl4-json` is
changed only by `tools/f17_pipeline_harvest.py add` (ticket 92b), which adds descriptors and removes none.
`tools/harvest_pipelines.sh` is never started: it replaces the file with what one option set recorded. Decision D19
(owner) asks that the script be regenerated in the smoke run of each merge; the smoke tool of ticket 09b does that by
calling `add --ticket <id> --lock held` (the change that ticket needs is written in the resolution note of the closure
lane). This ticket is correct whether or not the smokes did it: step 3 runs every row again, and the two CPU gates judge
the result. No unit test is red between the merges: the existing cases of `tests/test_pipeline_script.cpp` name no F17
kernel (first anchor), and an F17 pipeline that the archive lacks is compiled at run time (an archive miss, not a failure).

**Which options request the F17 pipelines (H10).** The eight rows of `tools/f17_pipeline_rows.json` (ticket 92b), the
fused row included (`--post-chain fused` with the three display operators on, as the bloom lane asked). The table is
checked against the shader files by `audit`, not trusted.

**`tests/f17/test_pipeline_script_f17.cpp`** (doctest; includes `<doctest/doctest.h>`, `<json.hpp>` as the second
anchor, `<fstream>`, `<set>`, `<string>`, `<vector>`; one unnamed namespace):
- `const std::vector<std::string> kF17Kernels`: the 24 kernel names of the row table of ticket 92b, typed in the order of
  that table (`python3 -I -c "import json; print(sum(len(r['functions']) for r in json.load(open('tools/f17_pipeline_rows.json'))['rows']))"`
  → `24` once ticket 92b is merged).
- `std::vector<std::string> f17MissingKernels(const nlohmann::json& script)`: for each name of `kF17Kernels`, the number
  of entries of `script["pipeline_descriptors"]["compute_pipeline_descriptors"]` whose `compute_function_descriptor`,
  with the prefix `fnd:` removed, is the `label` of an entry of
  `script["function_descriptors"]["library_function_descriptors"]` whose `name` is that kernel. A reference to a
  specialised function (a label of `specialized_function_descriptors`) does not count: no F17 kernel is specialised
  (conventions: no function constant for a control). The kernel is returned when the number is not exactly 1.
- Case `F17 92: a script without one F17 kernel is reported by name`: a script the test builds in memory with one
  library function and one compute descriptor per kernel except `post_grade` → the result is `{"post_grade"}`.
- Case `F17 92: a kernel listed twice or only as a specialised function is reported`: the same script with two
  descriptors of `post_bloom_up` and with the only descriptor of `post_fixture` pointing to a specialised function →
  the result is `{"post_fixture", "post_bloom_up"}` as a set.
- Case `F17 92: the committed pipeline script holds one compute pipeline per F17 kernel`: the file
  `PHOSPHOR_SOURCE_DIR "/shaders/pipelines.mtl4-json"` parsed → `f17MissingKernels` is empty (the message of the check
  lists the names and says `run tools/f17_pipeline_harvest.py add`).
- Case `F17 92: control case fails only when F17_CONTROL_FAIL is set`: `CHECK(std::getenv("F17_CONTROL_FAIL") ==
  nullptr)` (`<cstdlib>`). It passes in every normal run. It is the control of the suite rows of ticket 94 (gates CHN-8a
  and CHN-8b): the same ctest command with that variable set must report a failed test.
- `tests/f17/92.cmake`: `f17_add_doctest(92 test_pipeline_script_f17.cpp)` (ctest `f17_92_doctest`).

**`.scratch/f17/pipelines.md`** — the record of this ticket: per row the options, the functions, the `ADD` line of the
last run; the `lost` and `audit` last lines; the descriptor total before and after (`descriptors: total:` of the metrics
tool on the baseline script and on the tip script); the bytes of the native archive and the last offset of the
multi-architecture one; the three archive build times and their median for the tip script and for the baseline script.

**What is recorded and not gated.** The descriptor total and the archive build time: the F15 budget "archive build time
+25 %" belongs to F15 and was reported, never gated, in F16; the growth caused by the F17 descriptors is reported the
same way in step 5. A hitch statement is not made by this ticket: ticket 93 runs `tools/hitch_check.sh` with the effects
on in its quiet window (gate CST-5), and ticket 94 runs `tools/archive_check.sh` as a regression row (review finding
92/M3).

## Steps
### Step 1 — The test file with a stub checker (writer)
- **Do:** Write `tests/f17/test_pipeline_script_f17.cpp` with `kF17Kernels`, the four cases and `f17MissingKernels`
  returning an empty vector; write `tests/f17/92.cmake`.
- **Red:** `{TESTS} -tc="F17 92:*"` builds and reports 2 failed cases by value: the two fixture cases expect
  `{"post_grade"}` and `{"post_fixture", "post_bloom_up"}` and get an empty list. The case on the committed script
  passes against the stub (it expects an empty list) and is judged in step 3; the control case is final and passes
  (`["env", "F17_CONTROL_FAIL=1", "{TESTS}", "-tc=F17 92: control*"]` reports 1 failed: quote the line).
- **Green:** after step 2.
- **Stop if:** the two fixture cases pass against the stub; or `kF17Kernels` does not have the 24 names of the table of
  ticket 92b (the two lists are compared by eye here and by `audit` in step 3).

### Step 2 — The checker (writer)
- **Do:** Write `f17MissingKernels` as in Contracts.
- **Green:** the two fixture cases pass. The case on the committed script passes when the script already holds every kernel, and otherwise
  lists the missing ones: on a base where a smoke harvest is missing this is the expected state before step 3, quoted in
  the report with the names.
- **Stop if:** the committed script has another shape than the fields Contracts names (quote the keys found).

### Step 3 — Targeted harvest of every row (orchestrator, device)
- **Do:** On the tip, with the reference build of the tip: `{PY} tools/f17_pipeline_harvest.py add --binary
  build/f16-reference/phosphor --all --strict --wait-lock --out build/f17-harvest/tip`. Then `{TESTS} -tc="pipelines
  script*"` and `{TESTS} -tc="F17 92:*"` (the test binary reads the script at run time: no rebuild is needed for them).
  When the script changed, commit it alone with the subject `F17 92: pipeline script, targeted harvest of the F17 rows`.
- **Green:** eight `ADD <row>` lines, no `NOT REQUESTED` and no `UNLISTED` line; the last line is `pipelines script:
  changed (…)` or `unchanged (…)`; both test filters pass (the existing cases and the four cases of this ticket).
- **Stop if:** a `NOT REQUESTED` line (a stage does not request a pipeline in a harvest run: a defect of that stage's
  ticket, reported with the row); an `UNLISTED` line (a pipeline the table does not know: report its functions; when it is
  an F17 kernel the table of ticket 92b is corrected first, when it is a pipeline of an earlier phase it is reported and
  not added silently); an existing case of the pipeline-script test red (a descriptor of an earlier phase was lost
  before this step: gate CHN-7b names it).

### Step 4 — The two CPU gates and the builds (orchestrator)
- **Do:** Gates CHN-7a and CHN-7b through `["python3", "-I", "tools/f16_gates.py", "--phase", "f17", "--ticket", "92",
  "--only", "CHN-7a"]` and `"CHN-7b"`. Rebuild the reference build from the committed script:
  `["env", "F16_BUILD_ALLOW_ANY_PRESET=1", "bash", "tools/f16_build.sh", "f16-reference"]`. Configure and build the
  multi-architecture archive: `["cmake", "-S", ".", "-B", "build/f17-archive-floor", "-G", "Ninja",
  "-DCMAKE_BUILD_TYPE=Release", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON", "-DPHOSPHOR_ARCHIVE_ARCHS=floor"]`, then
  `["python3", "-I", "tools/heavy_lock.py", "run", "--weight", "1", "--holder", "build:f17-archive-floor", "--", "cmake",
  "--build", "build/f17-archive-floor", "--target", "phosphor_archive", "-j", "8"]`.
- **Green:** both gates green with their controls failing; both builds exit 0. From here on the reference build is the
  binary of tickets 90, 91, 93, 94 and of the battery; nothing is merged after it.
- **Stop if:** `metal-tt` refuses a descriptor of the script (the build prints it): the descriptor and its row are
  reported; nothing is removed from the script by hand.

### Step 5 — The archive on the device, and the record (orchestrator)
- **Do:** Gates CHN-7c and CHN-7d. Before CHN-7c run the base key twice and compare its counters:
  `{PY} tools/f17_check.py run --binary build/f16-reference/phosphor --out build/f17-harvest/base-1 --only archive-base
  --wait-lock`, the same into `base-2`. Archive build time, reported: `["python3", "-I", "tools/heavy_lock.py", "run",
  "--weight", "2", "--holder", "f17-archive-build-time", "--", "python3", "-I", "tools/archive_build_time.py",
  "--build-dir", "build/f16-reference", "--runs", "3"]`, and once more with `"--script",
  "build/f17-harvest/baseline-script.mtl4-json"` (the file `["git", "show", "<commit of the baseline manifest>:shaders/
  pipelines.mtl4-json"]` prints, saved by the orchestrator). Write `.scratch/f17/pipelines.md`.
- **Green:** CHN-7c `GREEN` with `CONTROL FAILS archive-bloom baseline-archive`; CHN-7d `fat: within budget` with its
  control over budget; the two base runs report the same `archiveHits` and `archiveMisses`; the record holds every line
  Contracts lists, each number next to the command that printed it.
- **Stop if:** the two base runs differ (the counters are then not a stable reference: report both and do not judge
  CHN-7c); a control run with the baseline archive does not end with exit 0 (the key is then `capture-failed`: build the
  control archive from the baseline script with the tip metallib instead — `xcrun -sdk macosx metal-tt <script> -o
  <file>`, the command `make_archive` of `tools/archive_check.sh` — and report the change before using it).

## Done when
ctest `f17_92_doctest` passes and the existing `pipelines script` cases pass on the committed script; gates CHN-7a to
CHN-7d are green with their controls failing; the script commit adds descriptors only (`lost: 0 of <m>`); the record
`.scratch/f17/pipelines.md` is committed. The forced-Apple9 twins of the archive keys run in the matrix of ticket 91.

## Out of scope
The harvest tool, the table and the keys (ticket 92b). The call from the smoke tool (ticket 09b). `tools/archive_check.sh`
as a regression row (ticket 94) and `tools/hitch_check.sh` (ticket 93). Reducing the number of pipelines. A full re-harvest.

## Cold-read answer key
- Files touched: the four files of `owns` (the script only through the command `add`).
- First red test: `F17 92: a script without one F17 kernel is reported by name`, which builds and fails by value in
  step 1 (an empty list instead of `{"post_grade"}`).
- Command that proves the writer part: `{TESTS} -tc="F17 92:*"` with the two fixture cases green.
- Command that changes the script: `tools/f17_pipeline_harvest.py add --all --strict`, and no other.
- How "nothing was dropped" is known: gate CHN-7b compares the tip script with the script of the baseline commit by
  semantic key; its control is the reverse comparison.
- How "the archive serves the F17 pipelines" is known: gate CHN-7c, hits above and misses not above the run without any
  F17 option; the control uses the baseline archive.
- Stops: fixture cases green against the stub; a `NOT REQUESTED` or `UNLISTED` line; a red existing case; `metal-tt`
  refusing a descriptor; unstable base counters; a control run that does not end.
