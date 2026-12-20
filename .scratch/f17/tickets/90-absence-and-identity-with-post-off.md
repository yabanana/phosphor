```json plan-ticket
{
 "id": "90",
 "title": "Absence and identity at the final tip: every effect off changes no capture of any earlier phase, each effect alone adds only its own passes",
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
   "id": "01",
   "why": "the frozen binaries, references and capture folders are what 'nothing changed' is compared with"
  },
  {
   "id": "09f",
   "why": "gate CHN-4a is the command identity of tools/f17_chain_check.py (gate CHN-1) run again on the tip"
  },
  {
   "id": "90b",
   "why": "the legs of CHN-4b to CHN-4f and the keys chain-alone-<effect> of CHN-5 are its commands and keys"
  },
  {
   "id": "16",
   "why": "the bloom is complete (gates BLM-1 to BLM-8) before it is switched on alone"
  },
  {
   "id": "29",
   "why": "depth of field is complete before it is switched on alone"
  },
  {
   "id": "38",
   "why": "motion blur is complete before it is switched on alone"
  },
  {
   "id": "49",
   "why": "the grade is complete before it is switched on alone"
  },
  {
   "id": "49b",
   "why": "chromatic aberration, vignette and grain are complete; it brings ticket 46, which changes the display kernel every capture of this ticket goes through"
  },
  {
   "id": "54",
   "why": "the fused display pass exists and gate FUS-1 is closed"
  },
  {
   "id": "54b",
   "why": "the fused-pass verdict is recorded: the tip is the last engine state of the phase"
  },
  {
   "id": "92",
   "why": "the pipeline script is committed and the reference build is rebuilt from it: the binary this ticket judges is the one the battery and the hand-off name"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D14"
 ],
 "lane": "closure",
 "owns": [],
 "anchors": [
  {
   "file": "tools/f16_battery.py",
   "find": "TIMEOUT_9_1 = 14400             # 4 h: the F13/F14 corpus took 2 h 45 (docs/F15_HANDOFF.md:278-280)",
   "why": "the measured duration of the F13/F14 corpus: the timeout of leg f13"
  },
  {
   "file": "tools/f16_battery.py",
   "find": "command_step(\"11.1\", \"forced Apple9, six F15 scenarios\", [\"zsh\", \"tools/f16_apple9.sh\", \"{BIN}\", \"{STEP}\"]",
   "why": "F16 ran the Apple9 script without --corpus, under the default step limit DEFAULT_TIMEOUT = 7200; the leg apple9 adds the 24 corpus runs, so its safety bound is 14400 until ticket 01 records the duration of the same command"
  },
  {
   "file": "tools/f16_battery.py",
   "find": "TIMEOUT_8_1 = 21600             # 6 h: the f15 run may re-render references (review F8)",
   "why": "the time limit the F16 battery gave the f15 run; ticket 01 records 6 h 21 min for it, so the leg gets 8 h"
  },
  {
   "file": "tools/f16_battery.py",
   "find": "TIMEOUT_ROW18 = 28800           # 8 h: about 450 keys plus the clip evaluations (review F8)",
   "why": "the time limit of the F16 runner over its keys: the timeout of the two f16 legs"
  }
 ],
 "tests": [],
 "gates": [
  {
   "id": "CHN-4a",
   "level": "L3",
   "metric": "at the final tip, with every F17 option at its default: pixels that differ from the references of ticket 01 in the eight captures of tools/visual_check.sh and different .pfm or .png files in the five cases of tools/f16_exact.sh, native and forced Apple9 (the command identity of tools/f17_chain_check.py, ticket 09f: gate CHN-1 run again after tickets 46, 52 and 92)",
   "threshold": "0 px in every capture and 0 different cases (the command exits 0)",
   "threshold_value": 0,
   "control": "the command identity with --control: the case sponza-d2 (the one case of the baseline that runs with --post) under --debug-post-corrupt identity-offset must differ; only that case is judged, because the option implies --post and changes the other four for that reason alone",
   "argv": [
    "{PY}",
    "tools/f17_chain_check.py",
    "identity",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}/identity"
   ],
   "expect_exit": 0,
   "expect_regex": "^identity: [0-9]+ cases identical, 0 different, visual check pass$",
   "control_argv": [
    "{PY}",
    "tools/f17_chain_check.py",
    "identity",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}/identity-control",
    "--control"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "CONTROL FAILS sponza-d2",
   "timeout": 7200
  },
  {
   "id": "CHN-4b",
   "level": "L3",
   "metric": "the F13/F14 corpus (tools/f16_corpus_freeze.sh, started directly by the leg under the lock the leg holds), captured again with the tip binary and every F17 option at its default: the result.json of every case (per-frame and per-region metrics of the captures against the frozen references, coverage, cross-check, repeatability, numerical checks, states and errors; the two path fields lighting.volume_oracle and cross_check.twin removed) and every volume-oracle frame file (its provenance object removed) that differ from the baseline of ticket 01, plus files present on one side only; the script deletes its .pfm captures, so no pixel outside these metrics is compared (command leg f13 of tools/f17_tip_check.py, ticket 90b)",
   "threshold": "0 different, 0 missing, 0 extra (the command exits 0 with the line LEG f13: IDENTICAL)",
   "threshold_value": 0,
   "control": "the command leg f13 --control: in a copy of the first case's result.json one metric (linear_rmse_max of the first region) is moved by one ulp with math.nextafter and the same comparison must report it (a comparator control on the data of the leg; a corruption option cannot be used because it implies --post, which changes the captures the baseline took without it)",
   "argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leg",
    "f13",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^LEG f13: IDENTICAL",
   "control_argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leg",
    "f13",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--control"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS f13 ",
   "timeout": 14400
  },
  {
   "id": "CHN-4c",
   "level": "L3",
   "metric": "the forced-Apple9 corpus (tools/f16_apple9.sh with --corpus build/khronos-corpus: six F15 scenarios native and forced Apple9, and the glTF models forced Apple9), captured again with the tip binary and every F17 option at its default: the runs judged from steps.txt (no run with a non-zero exit or a validation line, the done line, as many corpus runs as the baseline), then .png captures whose sha256 differs from the baseline of ticket 01, plus files present on one side only (command leg apple9 of tools/f17_tip_check.py, ticket 90b)",
   "threshold": "0 different, 0 missing, 0 extra (the command exits 0 with the line LEG apple9: IDENTICAL)",
   "threshold_value": 0,
   "control": "the command leg apple9 --control: one bit of one newly captured .png is inverted in a copy and the same comparison must report it (a comparator control on the data of the leg; a corruption option cannot be used because it implies --post, which changes the captures the baseline took without it)",
   "argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leg",
    "apple9",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^LEG apple9: IDENTICAL",
   "control_argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leg",
    "apple9",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--control"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS apple9 ",
   "timeout": 14400
  },
  {
   "id": "CHN-4d",
   "level": "L3",
   "metric": "the captures of tools/f15_check.py (native; the run ends RED (exit 1) as the baseline run did), captured again with the tip binary and every F17 option at its default: .pfm files whose sha256 differs from the baseline of ticket 01, plus files present on one side only (the leg takes the GPU lock once with --wait-lock and runs its child under it, ticket 90b; command leg f15 of tools/f17_tip_check.py, ticket 90b)",
   "threshold": "0 different, 0 missing, 0 extra (the command exits 0 with the line LEG f15: IDENTICAL)",
   "threshold_value": 0,
   "control": "the command leg f15 --control: one bit of one newly captured .pfm is inverted in a copy and the same comparison must report it (a comparator control on the data of the leg; a corruption option cannot be used because it implies --post, which changes the captures the baseline took without it)",
   "argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leg",
    "f15",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^LEG f15: IDENTICAL",
   "control_argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leg",
    "f15",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--control"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS f15 ",
   "timeout": 28800
  },
  {
   "id": "CHN-4e",
   "level": "L3",
   "metric": "the captures of tools/f16_check.py for the keys the baseline holds, native, captured again with the tip binary and every F17 option at its default: .pfm files whose sha256 differs from the baseline of ticket 01, plus files present on one side only (the leg takes the GPU lock once with --wait-lock and runs its child under it, ticket 90b; command leg f16 of tools/f17_tip_check.py, ticket 90b)",
   "threshold": "0 different, 0 missing, 0 extra (the command exits 0 with the line LEG f16: IDENTICAL)",
   "threshold_value": 0,
   "control": "the command leg f16 --control: one bit of one newly captured .pfm is inverted in a copy and the same comparison must report it (a comparator control on the data of the leg; a corruption option cannot be used because it implies --post, which changes the captures the baseline took without it)",
   "argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leg",
    "f16",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^LEG f16: IDENTICAL",
   "control_argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leg",
    "f16",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--control"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS f16 ",
   "timeout": 28800
  },
  {
   "id": "CHN-4f",
   "level": "L3",
   "metric": "the captures of tools/f16_check.py --family apple9 for the keys the baseline holds, captured again with the tip binary and every F17 option at its default: .pfm files whose sha256 differs from the baseline of ticket 01, plus files present on one side only (the leg takes the GPU lock once with --wait-lock and runs its child under it, ticket 90b; command leg f16-apple9 of tools/f17_tip_check.py, ticket 90b)",
   "threshold": "0 different, 0 missing, 0 extra (the command exits 0 with the line LEG f16-apple9: IDENTICAL)",
   "threshold_value": 0,
   "control": "the command leg f16-apple9 --control: one bit of one newly captured .pfm is inverted in a copy and the same comparison must report it (a comparator control on the data of the leg; a corruption option cannot be used because it implies --post, which changes the captures the baseline took without it)",
   "argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leg",
    "f16-apple9",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^LEG f16-apple9: IDENTICAL",
   "control_argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leg",
    "f16-apple9",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--control"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS f16-apple9 ",
   "timeout": 28800
  },
  {
   "id": "CHN-5",
   "level": "L3",
   "metric": "for each of bloom, depth of field, motion blur, chromatic aberration, vignette, grade and grain switched on alone (keys chain-alone-<effect> of ticket 90b): the pass labels of the Graphviz dump of the run that start with 'Post ', the value post.passes of the report and the present flags of the other stages",
   "threshold": "every 'Post ' label belongs to the effect or is 'Post pre-exposure', at least one belongs to the effect, post.passes equals the number of labels, no other stage is present; for grain alone: 0 labels, post.passes 0, post.display.grain 0.5",
   "threshold_value": 0,
   "control": "the runner control second-effect of each key (a second effect switched on: --vignette 0.5 for the bloom key, --bloom on for the others): the dump then holds a label of another effect and the evaluator must fail on the control folder; the runner exits 3 when a control does not fail",
   "argv": [
    "{PY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "chain-alone-bloom",
    "--only",
    "chain-alone-dof",
    "--only",
    "chain-alone-motion-blur",
    "--only",
    "chain-alone-chromatic",
    "--only",
    "chain-alone-vignette",
    "--only",
    "chain-alone-grade",
    "--only",
    "chain-alone-grain",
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
    "chain-alone-bloom",
    "--control",
    "second-effect"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS chain-alone-bloom second-effect",
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
At the last engine commit of the phase, the statement of decision D14 is proven on the device: with every F17 option at
its default no capture of any earlier phase changes, and each effect switched on alone adds its own passes and no other.

## What is judged, and what is not
- **Decision D14 is an owner decision** (`needs: owner`): this ticket verifies it, it does not choose the defaults. If
  the owner changes a default, the baselines of ticket 01 and this ticket are reopened.
- **The binary.** `{APP}` is the reference build of the tip of `phase/f17` after the commit of ticket 92 (the pipeline
  script regenerated, the archive rebuilt). Nothing is merged between that build and the last gate of this ticket.
- **Seven gates, one command each** (review finding 90/M1). CHN-4a is gate CHN-1 of ticket 07b run again: that gate
  first ran when only the chain host existed; here the same command runs after the display kernel changed (ticket 46,
  grain) and after the fused pass exists (ticket 52). CHN-4b to CHN-4f are the corpora of the earlier phases, one leg each
  (ticket 90b). CHN-5 is the one-effect check.
- **What each leg compares** (review findings 90/B1, 90b/B1, 90b/B2): `f13` — the `result.json` of every case and every
  volume-oracle frame file, without the two path fields and the build provenance (the corpus script deletes its `.pfm`
  captures and keeps only the authored probe inputs, `tools/f16_corpus_freeze.sh` line `find $P -name "*.pfm" ! -path
  "*/probe-inputs/*" -delete` (PR #33), so the metrics the checker computed from the
  captures against the frozen references are what is compared, not pixels outside them); `apple9` — the 36 `.png` captures
  of `tools/f16_apple9.sh` with `--corpus build/khronos-corpus`, after `steps.txt` shows every run green; `f15`, `f16`,
  `f16-apple9` — the `engine.pfm` captures.
- **Locks** (review finding 90/M1). Every leg argv holds `--wait-lock`: the gate runner of ticket 00b waits for the shared
  lock outside the time limit and hands the leg a private file, the leg takes it once with `gpu_lock.hold` and starts its
  child with `F16_HEAVY_LOCK_WEIGHT=2` (the f15 child also gets a private `--gpu-lock` file); ticket 90b states what each
  child does with it. No leg is wrapped in `tools/gpu_lock.py`.
- **How the family is forced** (review finding 90/m2), by the commands and not by this ticket: `tools/visual_check.sh`
  and `tools/f16_exact.sh` through their environment variables (inside the command `identity`), the corpus through
  `tools/f16_apple9.sh`, the F16 runner through `--family apple9`; `tools/f15_check.py` has no family option, so there
  is no forced-Apple9 f15 leg and none is claimed.
- **Controls** (review finding 90/B1). `--debug-post-corrupt identity-offset` implies `--post`: on a capture the
  baseline took without `--post` it changes the image for that reason alone and proves nothing. CHN-4a therefore judges
  its control on `sponza-d2` only; the legs use a flipped bit of their own new capture.
- **Not judged here:** the cost with every effect off (gate CST-2, ticket 93: a timing statement needs a quiet window,
  rule R7); the F16 report conditions on schema 14 (ticket 94); the chain's absence in the graph with `--post` (gate
  CHN-2, ticket 07b, run again by the final battery on the tip like every gate).
- **States equal, not "reproducible".** Ticket 01 reran only the visual check and the exactness cases against
  themselves. For the other corpora a red leg may be a capture that differs from itself. The rule of step 3 decides
  which it is before anything is concluded.

## Steps
### Step 1 — Preconditions (CPU)
- **Do:** `{PY} tools/f17_baseline.py verify --base build --manifest build/f17-baseline/MANIFEST.json` (gate CHN-0 of
  ticket 01: the baseline is the frozen one). `["git", "status", "--porcelain", "shaders/pipelines.mtl4-json"]` (empty:
  the script is committed). `{PY} tools/f17_check.py plan --only chain-alone-bloom --only chain-alone-dof --only
  chain-alone-motion-blur --only chain-alone-chromatic --only chain-alone-vignette --only chain-alone-grade --only
  chain-alone-grain --argv-json build/f17-args/90.json`, then `{ARGS} build/f17-args/90.json`.
- **Green:** `verify` exits 0 with `0 mismatched, 0 missing, 0 extra`; the status output is empty; the checker prints 14
  `ACCEPT` lines (seven runs, seven controls) and `0 refused`.
- When `verify` fails the ticket stops: a changed baseline is a finding of ticket 01, never regenerated here.

### Step 2 — CHN-4a: the visual check and the exactness cases
- **Do:** `["python3", "-I", "tools/f16_gates.py", "--phase", "f17", "--ticket", "90", "--only", "CHN-4a"]`.
- **Green:** `IDENTICAL` for the ten cases (five per family) and both visual checks pass; the control prints `CONTROL
  FAILS sponza-d2`.
- A different capture is reported with its case, family and file kind; the three F2 debug flags are not part of this
  gate (ticket 94 runs them with the effects on).

### Step 3 — CHN-4b to CHN-4f: the corpora
- **Do:** the same command with `--only CHN-4b`, then `CHN-4c`, `CHN-4e`, `CHN-4f`, and `CHN-4d` last (the f15 leg is the
  long one: ticket 01 records 6 h 21 min and 15.4 GiB for it; it needs `TERRAIN_MATERIALS_DIR` in the environment). The f13
  leg needs up to 63037440000 bytes free while it runs (its `.pfm` captures exist until the script deletes them; ticket
  90b computes the number).
- **Green:** every leg prints `LEG <name>: IDENTICAL (<n> files)` and its control `CONTROL FAILS <name> <path>`.
- `LEG <name>: capture failed …` (exit 6) is not a comparison: the line names the exit, the `steps.txt` rule (apple9) or the
  checker's reason (f13, e.g. `source tree changed between corpus cases`: the worktree moved during the run, the corpus is
  void and is run again on a quiet tree); `LEG <name>: GPU busy` cannot occur under the gate runner.
- **When a leg is red:** before any conclusion run the same leg with the baseline binary:
  `{PY} tools/f17_tip_check.py leg <name> --binary build/f17-base/phosphor --out build/f17-aa/<name> --wait-lock`. When that run is
  also different, the captures listed by both runs are not bit-reproducible: they are reported as "not an identity
  baseline" with their paths and counts, excluded by name from the verdict of the leg, and the request to add an A/A
  rerun to ticket 01 is repeated in the hand-off. A capture that differs only with the tip binary is a defect of the
  phase: stop and report it.

### Step 4 — CHN-5: one effect alone
- **Do:** the gate command with `--only CHN-5`.
- **Green:** `GREEN` (seven keys green, each with its control failing); the control command prints `CONTROL FAILS
  chain-alone-bloom second-effect`.
- A `foreign pass` reason names the pass and the effect it belongs to; it is a defect of the chain rules (ticket 06) or
  of the stage that added it.

### Step 5 — Record
- **Do:** Hand to ticket 96 one table: gate, command, result, control result, number of captures compared, duration,
  and — per leg — the captures excluded by the rule of step 3, if any.
- **Green:** the table has seven rows; anything excluded or not run is listed with its reason.

## Done when
The seven gates are green with their controls failing as declared, or a red gate is reported with the captures or the pass
that made it red; captures excluded by the A/A rule are listed by name. Nothing is ticked in the roadmap by this ticket.

## Out of scope
The tool and the keys (ticket 90b). The baselines and their regeneration (ticket 01). The zero-cost statement (ticket 93).
The forced-Apple9 runs of the effect gates (ticket 91). Any change of a default (owner, decision D14).
