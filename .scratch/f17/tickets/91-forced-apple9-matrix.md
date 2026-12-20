```json plan-ticket
{
 "id": "91",
 "title": "Forced-Apple9 matrix: every runner key with an @apple9 variant runs with the Apple9 effective capabilities, and the reports prove the family",
 "epic": "F17.9",
 "kind": "gate",
 "roadmap": [
  "F17.1",
  "F17.2",
  "F17.3",
  "F17.4",
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "15",
   "why": "the @apple9 keys of tools/f17_keys/15.py (every key but bloom-cost, the two dirt keys of BLM-5 included) and the control bloom-weights of bloom-impulse@apple9"
  },
  {
   "id": "27",
   "why": "the @apple9 keys of tools/f17_keys/27.py"
  },
  {
   "id": "37",
   "why": "the @apple9 variants of every motion-blur key but the keys of gate MBL-9"
  },
  {
   "id": "48",
   "why": "the @apple9 keys of tools/f17_keys/48.py"
  },
  {
   "id": "53",
   "why": "fused-reference-gamut-chart@apple9 and fused-equivalence-gamut-chart@apple9"
  },
  {
   "id": "92b",
   "why": "the nine archive keys with the suffix @apple9"
  },
  {
   "id": "16",
   "why": "the thresholds of the bloom gates are frozen: an @apple9 key is judged against the threshold of its base gate"
  },
  {
   "id": "29",
   "why": "the thresholds of the depth-of-field gates are frozen"
  },
  {
   "id": "38",
   "why": "the thresholds of the motion-blur gates are frozen"
  },
  {
   "id": "49",
   "why": "the thresholds of the grade gates are frozen"
  },
  {
   "id": "49b",
   "why": "the thresholds of the lens gates are frozen"
  },
  {
   "id": "54",
   "why": "the three ulp numbers of FUS-1 are frozen: the two fused @apple9 keys read them"
  },
  {
   "id": "92",
   "why": "the reference build is the tip build with the committed pipeline script: the archive twins look pipelines up in its archive"
  },
  {
   "id": "90",
   "why": "the control of CHN-6b reads the native reports gate CHN-5 leaves, and the family check is a command of its runner ticket 90b"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "closure",
 "owns": [
  ".scratch/f17/apple9-matrix.md"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/metal_context.h",
   "find": "[[nodiscard]] bool                effectiveApple10() const { return apple10_ && !forceApple9_; }",
   "why": "the accessor a host file uses when it chooses a path by the effective family: one of the constructs step 1 searches"
  },
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "effective_capabilities",
   "why": "the report key the family check reads; hardware has no key effective_family"
  },
  {
   "file": "docs/plans/HARDWARE_VALIDATION.md",
   "find": "## Percorsi Apple9 sul M5",
   "why": "the project rule for forced Apple9 on the M5: it verifies the compatible software path and nothing about an M3; the acceptance of the flag alone does not prove a fallback was traversed"
  }
 ],
 "tests": [],
 "gates": [
  {
   "id": "CHN-6a",
   "level": "L3",
   "metric": "every runner key whose name ends in @apple9 (the selection --variant apple9 of tools/f17_check.py: bloom, depth of field, motion blur, grade, lens, fused gamut chart, archive), run with --force-family apple9 and judged by the evaluator of its key against the threshold of its base gate, with every device control of every key",
   "threshold": "the runner ends GREEN: every key green and every control failing (exit 0); the thresholds are the ones of the base gates, read from tools/f17_thresholds.json",
   "control": "the runner control bloom-weights of key bloom-impulse@apple9 (--debug-post-corrupt bloom-weights under the forced family): the evaluator must fail on the control folder; every other key's control is run by the same command and a control that does not fail makes it exit 3",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--variant",
    "apple9",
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
    "bloom-impulse@apple9",
    "--control",
    "bloom-weights"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS bloom-impulse@apple9 bloom-weights",
   "timeout": 10800
  },
  {
   "id": "CHN-6b",
   "level": "L3",
   "metric": "hardware.effective_capabilities and hardware.physical_family of every report gate CHN-6a wrote (command family of tools/f17_tip_check.py, ticket 90b)",
   "threshold": "every report states effective_capabilities apple9 and a physical family other than apple9 (0 mismatched)",
   "threshold_value": 0,
   "control": "the same command on the native reports of gate CHN-5 (ticket 90): every one states the device family as effective, so the command prints FAMILY MISMATCH and exits 1 — a run that lost the option is seen",
   "argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "family",
    "--expect",
    "apple9",
    "--runs",
    "build/f17-gates/91/CHN-6a/out"
   ],
   "expect_exit": 0,
   "expect_regex": "^family: [0-9]+ reports, 0 mismatched$",
   "control_argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "family",
    "--expect",
    "apple9",
    "--runs",
    "build/f17-gates/90/CHN-5/out"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^FAMILY MISMATCH ",
   "timeout": 300
  }
 ],
 "state": "reviewed"
}
```

## Objective
The effect keys that have a forced-Apple9 variant are run with `--force-family apple9` on the available device, each
report is shown to have run with the Apple9 effective capabilities, and the result is recorded as what it is: the
compatible software path on an M5, never an M3 measurement.

## What the matrix is, and what it cannot be
- **Project rule** (third anchor): forcing the family limits the effective capabilities used to choose shaders and API
  paths; device, driver, memory and speed stay those of the M5. Accepting the flag proves nothing by itself: the report
  must name the path (gate CHN-6b), and a fallback is proven only where the code has one (step 1).
- **Which gates have a variant, and why the others have none** (review finding 91/m1; coverage review). The variants are
  declared by the runner tickets of the lanes; this ticket adds none.

  | gates | `@apple9` keys | when there is none: the reason |
  |---|---|---|
  | BLM-1, BLM-2, BLM-3, BLM-5, BLM-7, BLM-8 | the `@apple9` variants of `tools/f17_keys/15.py` (every key but `bloom-cost`) | — |
  | DOF-1, DOF-2, DOF-4, DOF-5, DOF-6 | the `@apple9` variants of `tools/f17_keys/27.py` | — |
  | MBL-1 to MBL-8 | the variant of every key of `tools/f17_keys/37.py` but the keys of gate MBL-9 | — |
  | GRD-1, GRD-2, GRD-3, LNS-1, LNS-2, LNS-3 | the `@apple9` variants of `tools/f17_keys/48.py` | — |
  | FUS-1 | `fused-reference-gamut-chart@apple9`, `fused-equivalence-gamut-chart@apple9` | the other pairs repeat the same kernel on other inputs |
  | CHN-7c | the nine archive variants of `tools/f17_keys/92b.py` | — |
  | CHN-1, CHN-4a, CHN-4c, CHN-4f | not runner keys: these gates force the family inside their own commands | — |
  | BLM-4, DOF-8, MBL-9, GRD-6, FUS-0, FUS-2, CST-1, CST-2 | none | a time under forced capabilities on this device is not an Apple9 measurement; the budget rows are reported by gate CST-4 (ticket 93), not judged |
  | BLM-6, DOF-3, DOF-7, GRD-4, GRD-5, LNS-4, LNS-5, CHN-2, CHN-3, CHN-5, CHN-10 | none | covered only if step 1 finds no family-dependent construct in the stage: then the forced run repeats the native one through the same kernels. If step 1 finds one, the gate is a gap and the ticket stops |
  | every `…-S<n>` smoke, LNS-R1, LNS-R2 | none | merge-time and hot-reload checks, judged natively |
  | DOF-9 | none | ticket 27: `dof-blades` runs the same seven kernels and the same pipelines as `dof-occluders@apple9` on the same scene; the blade count changes only the sample table built on the CPU, no code path or pipeline |
  | CHN-6a, CHN-6b, CST-4 | — | they are the forced-Apple9 rows themselves (the effect keys, their family check, the budget rows) |
  | CHN-0, CHN-4b, CHN-4d, CHN-4e | none | CHN-0 checks the frozen baseline files on the CPU; CHN-4b: no baseline holds a forced-Apple9 F13/F14 corpus and its script has no family option (the forced corpus of the F15 scenarios and glTF models is CHN-4c); CHN-4d: the six F15 scenarios are captured under forced Apple9 by CHN-4c; no baseline holds a forced f15-check run (the runner could force the family only through `--engine-arg`, `tools/f15_check.py` parser); CHN-4e is the native twin of CHN-4f |
  | CHN-7a, CHN-7b, CHN-7d, CHN-8a, CHN-8b, CHN-8c, CHN-9 | none | no GPU process: the pipeline audit, the lost-descriptor check, the archive size, the two ctest rows, the syntax check, the battery pre-flight |
  | CHN-8r, CHN-8d0, CHN-8d1, CHN-8d2, CHN-8d3, CHN-8e, CHN-8f, CHN-8g, CHN-8h, CHN-8i, CST-5 | none | regression rows of the standing checks with the effects on, judged natively as the F16 battery judged them; the forced-Apple9 identity of the visual check and the exactness cases is CHN-4a and CHN-4f, the forced-Apple9 images of the effects are CHN-6a, and a hitch time under forced capabilities is not an Apple9 measurement |
  | CHN-8j | none | covered only if step 1 finds no family-dependent construct in the F17 stages: then a forced run allocates the same textures and buffers as the native one; if step 1 finds one, the allocation row under forced Apple9 is a gap and the ticket stops with it |

- **Number of keys and runs.** Not typed: `{PY} tools/f17_check.py plan --variant apple9` prints one `KEY` line per key
  and one `RUN` or `CONTROL` line per process (step 2 quotes both counts). Each process has the per-key time limit of
  ticket 09a; the gate's own limit is three hours.
- **Ownership** (review finding 91/M5): this ticket writes one file, `.scratch/f17/apple9-matrix.md` (the audit of
  step 1 is its first section). The ledger `docs/plans/HARDWARE_VALIDATION.md` is written once, by ticket 96, from that
  file; `.scratch/f17/pipelines.md` belongs to ticket 92 and is only read here.

## Steps
### Step 1 — Audit: what in F17 depends on the family (CPU)
- **Do:** On the tip run `["rg", "-n", "-e", "effectiveApple10|isApple10OrLater|effectiveFamilyName|supportsFamily|GPUFamily|forceApple9|force-family",
  "-g", "post_f17_*", "-g", "post_*.metal", "-g", "**/renderer/post/*.h", "src", "shaders"]` and read every hit. Then read
  the F17 shader files for the constructs whose availability depends on the family and that a forced run on the M5 cannot
  refuse: a sampler with non-normalised coordinates, linear filtering of a 32-bit float texture, a `read_write` texture
  access, a texture wider than 16384, a threadgroup size above the limit the pipeline reports, more bindings than the
  argument table declares. Write the section "Family-dependent code" of `.scratch/f17/apple9-matrix.md`: the command, its
  output, and per construct found the file, the line, the fallback and the ticket that owns it.
- **Green:** the section exists; either it states "no hit, no construct" with the command output, or every entry names
  its fallback and the `@apple9` key that traverses it.
- A construct without a fallback, or a fallback without a key, stops the ticket: the stage's ticket owes the fallback
  (project rule: anything that needs Apple10 has a fallback or is an explicitly higher tier), and the row of the table
  above that claimed "repeats the native run" is false for that stage.

### Step 2 — The command lines (CPU)
- **Do:** `{PY} tools/f17_check.py plan --variant apple9 --argv-json build/f17-args/91.json`, then `{ARGS}
  build/f17-args/91.json`.
- **Green:** the checker prints `0 refused`; the numbers of `KEY`, `RUN` and `CONTROL` lines are recorded.
- A refused entry is a defect of the key's ticket (quote the line).

### Step 3 — CHN-6a: the runs
- **Do:** `["python3", "-I", "tools/f16_gates.py", "--phase", "f17", "--ticket", "91", "--only", "CHN-6a"]`.
- **Green:** the runner prints `GREEN`; the control prints `CONTROL FAILS bloom-impulse@apple9 bloom-weights`.
- A red key is reported with its reason, next to the result of the same key without the variant (from the battery or
  from a run of `--only <key without suffix>`): a key red in both is not a family finding.

### Step 4 — CHN-6b: the family of every report
- **Do:** the gate command with `--only CHN-6b`.
- **Green:** `family: <n> reports, 0 mismatched` with `<n>` equal to the number of keys of step 2 that write a report;
  the control prints `FAMILY MISMATCH` lines for the native folders and exits 1.
- A key whose outputs hold no report is listed by name in the record (its family is then proven only by its argv).

### Step 5 — Record
- **Do:** Complete `.scratch/f17/apple9-matrix.md`: device, OS build, commit, the counts of step 2, the result of each
  key, the family lines, the list of gates without a variant with the reason of the table, and the sentence "forced
  Apple9 effective capabilities on an M5 Max; physical M3 / T0 `EXTERNAL_VALIDATION_PENDING`" with the command to run on
  such a device (the argv of CHN-6a without `--variant`, and with it).
- **Green:** the file exists and ticket 96 can copy its summary into the ledger without adding a number.

## Done when
CHN-6a and CHN-6b are green with their controls failing, the audit section and the matrix record are committed, and every
gate without a variant is listed with its reason. No sentence of the record presents a forced run as an M3 measurement.

## Out of scope
Any statement about performance on an M3 or a T0 device. New variants (the runner tickets of the lanes own them). The
budget rows under forced Apple9 (gate CST-4, ticket 93). The ledger file (ticket 96).
