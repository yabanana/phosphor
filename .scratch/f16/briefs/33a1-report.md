# Brief 33a1 report

Status: blocked (at step 1, the `--red` run).

## Done
- Step 0: `par4_judge`, `skip_group_deficit`, `render`, `count` found in tools/f16_particles_reference.py; `imageScenarios` found in src/testbench/particle_validation.h.
- Step 1 commit 0a23f10d: red stub backend (`tools/f16_particle_image_check.py`: constants, `RIGS = {}`, builders return [], `main` returns 2), wrapper `tools/f16_particle_image_check.sh` (final text, not executable), `tests/f16/33a1.cmake`, and `tools/test_f16_particle_image_check.py` (command, verdict, invalid-run, count, crash, usage and wrapper cases; the registry cases of step 3 are not written yet). The dev command ran the test once against the stub: almost every case fails, as required (the one error was a test bug, fixed before the commit).

## Block
`python3 -I .../tools/f16_ticket_ready.py 33a1 --repo <slot> --red` exited 1 with
`cannot record red evidence: scope: 1 scope problem(s)`.
Cause (from reading f16_ticket_ready.py `check_scope`/`changed_hunks`, not confirmed by the script's own detail line): the scope check diffs `base..HEAD` with base 36c2dc505e, but the slot branch contains the extra commit 90762d60 ("brief 33a1 filled"), which adds `.scratch/f16/briefs/33a1.md` (and probably `.scratch/f16/briefs/active.json`). Those paths are not in the brief's `allow` list, so the check reports them. This is not a file I wrote. I did not work around it.

## Not done
Steps 2-4 (real backend, key module `tools/f16_keys/33a.py`, registry cases, registry consumers through ctest, green ready run) and the `--red` evidence with three failing messages.

## Needs the orchestrator
Either rebase the slot branch so that 36c2dc50 is its direct base (brief file outside the diff), or add the brief files to the scope exemption, then re-run `--red`. Worktree is clean; HEAD contains my red commit plus this report.

## For 33b
Nothing implemented yet beyond the design in the brief: keys `particles-image-sparse`, `particles-image-dense`, `particles-budget@count`, backend usage `BINARY OUTDIR RIG [--control NAME]`.

## Needs the GPU
Everything in item 6 of the brief (nothing was run on the GPU).

## Rules
No rule broken. Ran only: the rg/sed/cat reads, the dev test command once, git add/commit/status/diff/log, and the ready script once with `--red`.
