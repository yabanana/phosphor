# O7DEC: rule O7 and shader validation for the decal rigs and the decal clips (closure attempt 7)

Procedure text of the steps in `O7DEC.json`.  Every step runs `tools/f16_o7_sweep.sh` (backend `tools/f16_o7_sweep.py`, tests
`tools/test_f16_o7_sweep.py`) inside the GPU lock; the sweep runs each rig of the ticket once (the first run of every rig named by
`tools/f16_keys/<ticket>.py`, one run per runner key), reads the report's `gpu_allocations`, traces every counted allocation with its frame
(`PHOSPHOR_TRACE_GPU_ALLOCATIONS=1`) and prints `PASS: N runs, 0 failed` only when every run met its check.

Why two forms.  The measured frames of a `--warmup 0` run start at the main loop, so the first-use allocations of the lighting stack
(shadow, direct-lighting, GI, reflection, denoise and atmosphere targets, the transient heap: about 70-150 allocations in frame 0, one set per
mode) and the BLAS compaction of frame 1 (its size needs a GPU read-back) count there for every rig, decal or not.  Frames 0 and 1 are the
engine's first-use window, not steady-state measured frames (owner ruling 2026-12-06, the criterion of ticket 22:213's runtime first-activation
window).  Rule O7 is therefore judged in two ways: `.o7c` runs the frozen command and requires 0 allocations in every frame after the window
(the window's allocations are listed with their labels), and `.o7a` runs the warmed twin and requires `gpu_allocations == 0`.  The two closure
fixes (decal buffers and capture readbacks taken at scene load) are what moves the clips' frame-60 decal buffers and the capture readbacks out
of the measured frames.

The warmed twin is row 23.2's form: the rig's own command with `--warmup 8 --frames <frames-8>` (same rendered frame total, same capture frame)
and without the one-shot outputs (`--capture-linear*`, `--export-reference*`).  A guide-signal or reference-snapshot capture adds passes to its
capture frame's graph and the transient heap regrows there by one 'Transient heap' allocation (52 of the 85 rigs: the capture frame 127 in 49, 59 in
decal-appear, 70 in the two decal-attached-orphan rigs; identical on the phase binary): those rigs are evidenced by the twin (`.o7a`) and are
not part of `.o7c`.  `rig.dc.attached-orphan-reuse` also relocates the SceneStore buffers at frames 61-63 and is the negative control `41.o7c-neg`.
The clips' `.o7a` keeps the sequence capture (their readbacks exist from scene load).

38b1: GPU allocations 0 in the measured frames of every 38b1 capture rig (warmed twin of its runner keys).

38b1: frozen first-use window, 0 GPU allocations after frame 1 (the 14 38b1 rigs whose capture frame does not regrow the transient heap, `--warmup 0`, capture options kept).

38b1: API and shader validation clean on decal-footprint (the 38b1.e command with MTL_SHADER_VALIDATION=1; the RT ban of the earlier battery is lifted by plan decision D1).

38b2: GPU allocations 0 in the measured frames of every 38b2 capture rig (warmed twin of its runner keys).

38b2: frozen first-use window, 0 GPU allocations after frame 1 (the 12 38b2 rigs whose capture frame does not regrow the transient heap, `--warmup 0`, capture options kept).

38b2: API and shader validation clean on a 38b2 RT rig (equal-features-restir, mode R, `--rt on`).

39: GPU allocations 0 in the measured frames of every 39 capture rig (warmed twin of its runner keys).

39: frozen first-use window, 0 GPU allocations after frame 1 (the 3 39 rigs whose capture frame does not regrow the transient heap, `--warmup 0`, capture options kept).

39: API and shader validation clean on decal-textured (the 39.e1 command with MTL_SHADER_VALIDATION=1).

40: GPU allocations 0 in the measured frames of every 40 capture rig (warmed twin of its runner keys).

40: frozen first-use window, 0 GPU allocations after frame 1 (the 2 40 rigs whose capture frame does not regrow the transient heap, `--warmup 0`, capture options kept).

40: API and shader validation clean on decal-normal-plane and decal-emission (the 40.e1 and 40.e2 commands with MTL_SHADER_VALIDATION=1).

41: GPU allocations 0 in the measured frames of every 41 capture rig (warmed twin of its runner keys; orphan-reuse, which allocates at update 61, is left out and reported).

41: frozen first-use window, 0 GPU allocations after frame 1 (the 2 41 rigs whose capture frame does not regrow the transient heap, `--warmup 0`, capture options kept).

41: negative control, an allocation after frame 1 fails the first-use window (decal-attached-orphan-reuse on the closure binary: 33 allocations in frame 61, the step expects exit 1 and the `LATE:` line).

41: API and shader validation clean on decal-attached (the 41.f1 command with MTL_SHADER_VALIDATION=1).

42b: GPU allocations 0 in the measured frames of the decal clips (warmed sweep of the eight decal clip commands: decal-custom, decal-stale, decal-custom-key, decal-stale-key, decal-raw, decal-after-guides, decal-clip-unlit-temporal, decal-attached).  The clip creates its decal at update 60 and destroys it at update 180: the module's buffers are taken at scene load.

42b: frozen first-use window, 0 GPU allocations after frame 1 in the decal clips (the eight clip commands with their own `--warmup 0`; frames 0-1 listed with labels).

42b: API and shader validation clean on decal-custom (the 42b.d command, RT kernels included, with MTL_SHADER_VALIDATION=1 and --no-pipeline-archive).
