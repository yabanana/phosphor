# Closure round (attempt 7), writer TESTS: procedure text of the step fragments

The `anchor` of every step in `TESTS.json` quotes a sentence of this file.  Every step is a correctness run (no timing); the device steps run
inside the GPU lock the battery holds (`{LOCK}`), one renderer process at a time.  Boxes are the ledger items of
`.scratch/f16/closure-a7/handoff-open.md` (the OPEN coverage gaps of battery attempt 4 and the open residues W9-W11).

## (1) Direct readout of the threadgroup limits (box: 46 "maxTotalThreadsPerThreadgroup of the 1024-thread and collision kernels")

(1a) readout gate: `python3 -I tools/f16_threadgroup_limits.py BINARY OUTDIR` runs four short rigs with `PHOSPHOR_LOG_COMPUTE_LIMITS=1` (oit-quads,
particles-bounce with the order sort, decal-mask-64, and decal-attached for the rows kernel that exists only with an attached row) and requires, for every kernel of the 1024-thread and collision profiles, that each logged
pipeline reports `maxThreads` at or above the group size its dispatch uses (the group sizes are read from the layout headers).  Exit 0.

(1b) control no-collision: `python3 -I tools/f16_threadgroup_limits.py BINARY OUTDIR --control no-collision` runs the particle rig on a scene without
depth collision; the collision kernel is never logged, so the gate must fail (exit 1).

(1c) control double-need: `python3 -I tools/f16_threadgroup_limits.py BINARY OUTDIR --control double-need` doubles every requirement; a correct
1024 limit must then fail the comparison (exit 1).

## (2) The legacy forward-path half of row (6) of brief 28 (box: 28.j4 "the legacy forward path on `ras-liquid-flat-bed`")

(2a) forward path report: `python3 -I tools/f16_forward_path_check.py BINARY OUTDIR` runs `ras-liquid-flat-bed` on `--render-path forward` under
API and shader validation and requires the report to say `transparency.requested` true, `transparency.effective` false and `transparency.reason`
"forward path".  Exit 0.  (The forward path takes no linear capture: the launcher refuses `--capture-linear` without `--render-path visibility`.)

(2b) control visibility: `python3 -I tools/f16_forward_path_check.py BINARY OUTDIR --control visibility` runs the same scenario on the visibility
path, whose report says effective true and an empty reason; the check must fail (exit 1).

## (3) The asynchronous lit hold of late particles (box: 35a decision D9 coverage gap)

(3a) `particles-lit-sun-late@async-compile`: the late-emitter run without `--pipeline-sync` (the lit kernels compile in the background), with
the control `pipeline-sync` run by the runner (the held-frame count must disappear).  `--expect green`.

## (4) A routed volume beside a SOFT emitter in one frame (box: 27c final-battery row (4), case (iv))

(4a) `ras-foreground@emitter-soft`: RAS-1 on the slab of `ras-foreground/emitter=soft` against the reference fed with the rig's own opaque
capture, with the `particles.drawn_last >= 1` evidence, and the soft fade of the emitter over its footprint (the ratio of |soft - plain| to
|hard - plain| strictly between 0.2 and 0.8); controls `no-foreground-test` and `no-fade` must fail.  `--expect green`.

## (5) The CSM froxel source with a ghost pane (box: 18b decision D12 coverage gap)

(5a) `blend-ghost@csm-fog`: the open scenes `blend-ghost-open` and `blend-ghost-open-none` with F14 on (`--atmosphere on --atmo-freeze-clock --fog on`)
in the CSM set, pane against none 0 ULP; the control `caster-opaque` (the pane in the CSM depth maps the froxel fog reads) must change more than 1 %
of the pixels.  `--expect green`.

## (6) The 20b lag target under bench switches (box: 20b W10-R10, presence gaps and switch resets)

(6a) lag switch run: `--debug-transparency-corrupt lag --temporal-views 1` with `--switch-every 20` on `oit-quads` under API and shader validation
ends with `EXIT 0` and no validation message (the lag target is replaced at every presence gap and at every bench switch; the identity rule is
pinned by doctests L6, L7 and L8, the refusal of several temporal views by G4).
