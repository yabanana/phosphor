# Ticket model (F17)

Every file `tickets/<id>-<slug>.md` follows this model. `python3 -I tools/phase_plan.py lint --anchors` must print 0 problems
before a ticket is committed. Tickets are written in English. The reader of a ticket is a writer agent of the weakest class we
use (Sonnet): it has only the ticket, the files the ticket names and the standard writer rules; it has not read the spec, the
other tickets or this conversation. Write for that reader.

````
```json plan-ticket
{
 "id": "12",                         // NN or NNa (code and gates), Pnn (planning)
 "title": "Bloom kernels: shared C++/MSL header and its CPU twin",
 "epic": "F17.1",                    // one id of epics.json
 "kind": "kernel",                   // planning decision spike harness contract reference kernel integration runner fixture gate closure
 "roadmap": ["F17.1"],               // roadmap task lines this ticket contributes to ([] for harness / planning)
 "blocked_by": [{"id": "11", "why": "its reference defines the impulse response this kernel must reproduce"}],
 "needs": ["f16-merge"],             // outside preconditions: f16-merge gpu-window quiet-window owner spike
 "decisions": ["D04"],               // decisions.md ids whose outcome this ticket implements
 "lane": "bloom",                    // tickets of one lane are written by one writer after another
 "owns": ["src/renderer/post/bloom_math.h", "tests/test_bloom_math.cpp"],   // exclusive: no other ticket lists these
 "anchors": [{"file": "src/app/engine.cpp", "find": "void Engine::buildFrameGraph(", "why": "where the pass is added"}],
 "tests": [{"id": "post.bloom.impulse_energy", "level": "L1",
            "mutant": "change one downsample weight from 0.125 to 0.25: the energy sum becomes 1.125 and the test fails"}],
 "gates": [{"id": "BLM-1", "level": "L3", "metric": "integrated energy of the impulse image, bloom on / off",
            "threshold": "open:round-2", "control": "kernel with weights summing to 1.1: ratio 1.1, must fail"}],
 // a device gate (L2, L3) also carries, at the latest when it is frozen: "argv": ["{APP}", "--frames", "30", ...],
 // "expect_exit": 0, "expect_regex": "...", "control_argv": [...], "control_expect_exit": 1, "timeout": 600
 // and, when frozen, "threshold_value": the machine value copied from the rehearsal record (conventions, rule R7)
 "state": "draft"                    // draft -> reviewed -> cold-read -> frozen (each needs its evidence file)
}
```

## Objective
One sentence: the single verifiable result. If it needs "and", split the ticket.

## Contracts
What the writer may rely on and must not change: structs and their sizes, units, coordinate conventions, pass names, option
names, formulas (written out, with every symbol defined and its unit), which ticket owns each contract. Formulas are given, not
left to be derived. Every code location is an anchor of the JSON block (a literal string that occurs once in the file), never a
bare line number.

## Steps
### Step 1 — <imperative title>
- **Do:** what to write, in which owned file, using which named symbol.
- **Red:** the test that BUILDS and FAILS BY VALUE before the code of this step exists, and the value it reports. A compile
  error is not a red: the ready script records a red run only when the build succeeds. So the first step creates the header
  with the declared functions as stubs (returning 0, false or the input unchanged) together with the tests.
- **Green:** the command that passes afterwards and what it prints.
- **Stop if:** the observable condition that means the ticket is wrong (never "if something is unclear").

(1 to 6 steps; one commit per step, message `<id>: <step title>`.)

## Done when
The exact commands, in order, with the expected exit code and output line; which of them a writer may run (L0, L1) and which only
the orchestrator runs on the device (L2, L3).

## Out of scope
What looks related and is not done here, each with the ticket that does it.

## Cold-read answer key
- Files touched: …
- First red test: … fails because …
- Command that proves the ticket is written: …
- Stops: …
````

## Kinds and the feature slice

A feature is never one ticket. It is cut along the same five planes every time, so the engine half and the runner half are separate
tickets from the first day (in F16 they were split late, at brief time):

| order | kind | what it delivers | verified where |
|---|---|---|---|
| 1 | `reference` | an independent ground truth (analytic formula, numpy model, accumulation render) and its fixtures | CPU (L1) |
| 2 | `kernel` | the maths in a header compiled both as C++ and as MSL, with a doctest twin against the reference | CPU (L1) |
| 3 | `integration` | passes, resources, barriers, options, pipeline requests: plumbing only, no new maths | syntax (L0), device smoke (L2) |
| 4 | `runner` | the check script, its keys, its negative controls, its own unit tests | CPU (L1) |
| 5 | `gate` | the device gates of the feature against the reference, thresholds frozen beforehand | device (L3) |

`contract` tickets freeze layouts, constants and names before any slice starts; `fixture` tickets add scenes and rigs; `harness`
tickets change the tooling; `spike` tickets answer one device question with a timebox and a negative control.

## Verification levels

- **L0** static: `metal_syntax_check`, lint, layout `static_assert`s. Writer runs it.
- **L1** CPU: doctest and Python unit tests, including the twin of every shared kernel. Writer runs it.
- **L2** device smoke: the orchestrator runs the feature for a few frames under API validation and checks the exit code and the
  log (seconds per ticket, at merge). It finds what the CPU cannot: a pipeline Metal refuses, a missing barrier that the
  validation layer reports, a wrong format.
- **L3** device gates: images and metrics against the reference with negative controls, budgets, timing in quiet windows. Final
  battery.

## Precision checklist (every ticket, every round)

- [ ] One verifiable result; at most 6 steps, 8 owned files, one shader module; engine and runner files never in one ticket.
- [ ] Every owned file is owned by no other ticket; anything appended to a shared table goes through a per-ticket registry file.
- [ ] Every formula is written out with units; every constant has a name and an owner; nothing is "as usual" or "like the others".
- [ ] Every code location is an anchor that resolves exactly once (`lint --anchors`).
- [ ] Every test names its mutant: the concrete code change that turns it red. A test whose mutant cannot be named is vacuous.
- [ ] Every gate has metric, ROI, numeric threshold with an absolute floor (or `open:<round>` while it is not frozen), and a named
      negative control with its expected failing value.
- [ ] Every gate can run at the final tip of the phase (the feature has its own option; nothing is valid "only before ticket X").
- [ ] Fixture fully specified: scene, camera, lens, lights, resolution, frames, seed.
- [ ] Reference specified: tool, parameters, measured noise below one third of the gate, declared approximations.
- [ ] Effect on images without the feature stated: 0 px, or a new baseline decided by the owner.
- [ ] Every command is an argv list a POSIX `sh`, `bash` and `zsh` all run alike: no shell modifiers, no heredoc, nothing deleted.
- [ ] `Stop if` conditions are observable; the cold-read answer key is filled.
