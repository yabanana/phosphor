# OIT5: procedure text of the step fragments `OIT5.json` (ticket 11, closure round attempt 7)

Boxes closed: 11:80 (OIT-5 overflow error, coherent submission, `oit-quads` generated: p99 <= 0.5 % on the indexed overflow path) and
11:92 ("OIT-2 still varies the submission: the 7 transparent lists of `oit-planes-4` differ (self-check dump)").

Engine change (commits on `closure/a7-oit5`): on an overflow frame the Transparency pass no longer executes the F5 ICB in its
(class, bucket, slot) order.  `transparent_order_write` (shaders/meshlet_transparent_order.metal) rewrites, every frame, the frame's
commands of the frame slot's transparent order ICB: on an overflow frame command i draws ordered pair i (back to front; slot order
above the sort limit or with `unsorted`) when the 4 M cap admitted it, every other command is reset.  Review R1 and the second
review, owner choice (C) "guard = detection, bound proven": the frame's commands are min(B, slots), B the valid instances that
can be candidates under the CURRENT routing (applied BLEND, or routing on and a transmissive feature with scene thickness or
routeAll); the ICB holds that bound plus the held BLEND edits (never above the slot capacity) and grows only in the load or in the
frame's listed activation.  pairs <= min(B, slots) on every route and gate state, so no command is ever missing; a short frame
(only the `ocount` control) resets every command, draws no partial list and is detected: report
`transparency.order_shortfall_frames` (+ first frame), a WARN, the self-checks fail (`order icb`, GPU-scene counter error), and
tools/f16_check.py rejects any capture whose count is not 0.  The indexed overflow draw executes commands [0, commands) of the
order ICB alone (identity visible list, base instance = slot; no F5 fallback draw);
directive S7's every-frame ICB is unchanged.  The R9 control `oit-quads@generated` (tools/f16_keys/13b.py) now carries `--debug-transparency-corrupt unsorted`: without it
the generated quads are sorted on the overflow path too and the control would equal the rig.

### OIT-5 on the indexed overflow path (OIT5.a, OIT5.b)

The forced-overflow run of the generated quads (`--variant overflow` appends `--debug-meshlets 1 --debug-meshlets-corrupt count`, every
frame overflows and draws through the indexed path) with its control and the same-sequence key:

    f16_check.py --run --binary <BIN> --out <STEP> --variant overflow --expect green --extra=--no-pipeline-archive
      --only oit-quads --only oit-backdrop --only oit-quads@unsorted --only oit-quads@same-sequence

- `oit-quads@overflow`: OIT-5 (05's `oit-blend` over the overflow pixels) p99 <= 0.5 %; phase binary (attempt 6, a2eb6287):
  p99 0.0766, FAIL (its capture is byte-identical to the slot-order `oit-quads@unsorted` capture); closure/a7-oit5 9cc079cd: p99 0.000787.
- control `oit-quads@unsorted@overflow` (slot order on the same path) must exceed the gate.
- `oit-quads@same-sequence@overflow`: the generated, `/order=sorted` and `/order=front` overflow captures are one byte sequence.

OIT5.b: the indexed overflow capture of the generated quads equals row 18's meshlet capture byte for byte (the overflow path is exact
for the sorted stream, as directive R9 already shows for `/order=sorted`).

### The seven transparent lists of oit-planes-4 (OIT5.c)

    f16_check.py --run --binary <BIN> --out <STEP> --expect green --extra=--no-pipeline-archive --only oit-planes-4@lists

Key `oit-planes-4@lists` (tools/f16_keys/11.py): the seven `--debug-oit-order` values of OIT-2 (generated, reversed, shuffle:1..5)
on `oit-planes-4` with `--debug-meshlets 1`; each capture's self-check passes and prints the dump
`MESHLET transparent list | instances N | materials fnv1a H | slot:material,...` (src/renderer/meshlet_check.cpp) of the GPU list
it compared, one list per capture; the seven material sequences must be pairwise distinct.  Control `sorted-keys`: the same rule on
`oit-quads` under the generated and reversed orders must fail (distinct keys sort both to one sequence).  Phase binary: no dump line,
the key fails.  Row 18.1's rest selector also runs this key (it is a live plain key).

### Validation (OIT5.d)

    f16_check.py --run --binary <BIN> --out <STEP> --variant overflow --validate --expect green --only oit-quads --only oit-backdrop
      --only oit-quads/order=front --only lit-shadow-half@rt

API + shader validation on the order ICB's draws: the unlit quads (generated and front) and the RT sun-ray rig `lit-shadow-half@rt`
(the order ICB is created with ray tracing support when the sun ray is on), every capture valid (no validation message).  The OIT-5
evaluation of `oit-quads` reads the `oit-backdrop` capture (selected).  The battery splits the RT capture into an API-only part
(`OIT5.d.api`, as row 22.2); the device check also ran it under shader validation: valid.

### OIT5.e: the order ICB's detection control

    {LOCK} zsh -c 'mkdir -p {STEP} || exit 2; {BIN} --scene procedural --bench 2 --material-scenario oit-quads --render-path visibility
      --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post
      --upscaler native --resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync
      --transparency on --debug-meshlets 1 --debug-meshlets-corrupt ocount --report {STEP}/report.json; c=$?;
      jq -e ".transparency.order_shortfall_frames == 8 and .transparency.order_shortfall_first_frame == 0" {STEP}/report.json || exit 9; exit $c'

`--debug-meshlets-corrupt ocount` gives the order ICB one command on a forced-overflow frame (capacity 0, as `count`): the 64 ordered
pairs of `oit-quads` exceed it and the detection must fire on every frame: `order icb: pairs CPU 64 commands 1 GPU shortfall 63`
before the overflow reasons on all 8 checked frames (exit 1), one WARN naming frame 0, `transparency.order_shortfall_frames` 8 with
first frame 0, no GPU error.  The image is not compared (a short frame draws no transparent instance by design).

### OIT5.f: the order ICB's listed run-time growth (OIT5.g: the growth rig's control)

    {LOCK} zsh -c 'zsh tools/f16_activation_gate.sh {BIN} {STEP}/order-grow order-grow'
    {LOCK} zsh -c 'zsh tools/f16_activation_gate.sh {BIN} {STEP}/order-grow-nospawn order-grow --control no-spawn'

`activation-toggle/grow=1` (src/testbench/transparency_validation.h): update N turns the pane BLEND (the first activation creates the
order ICB), update 2N destroys 96 small opaque spheres, update 2N + 1 spawns them blended into the recycled ids, slots and material
records: the 97 transparent instances outgrow the ICB, which must grow inside the frame's listed activation.  The rig (toggle 150)
runs WARM(240) with every edit measured -- `gpu_allocations` equals the sum of the measured `TRANSPARENCY-ACTIVATION` lines, one is on
the spawn frame 300, the grown ICB holds its bound within the slots, clean `TRANSPARENCY-GATE` line, `order_shortfall_frames` 0 -- and
the same edits in a 360-frame warm-up (120 measured frames, `gpu_allocations` 0: O7 after the activation window).  The control
no-spawn (toggle 200: the spawn after the run) must fail with `no run-time growth of the transparent order ICB`.

### Unacquired iterations: the whole-mirror upload (OIT5.h .. OIT5.q, third to fifth reviews)

When `beginFrame` finds no drawable, the iteration's scene sync never reaches the GPU and the next sync clears its deltas (a
pre-existing F5 loss; the order ICB's bound reads the applied flags, so the closure makes it matter).  The engine now calls
`SceneStore::requestFullUpload()` in the unacquired branch when the lost sync produced GPU work (`SceneSyncStats::hasGpuWork`,
fourth review item 2): the next acquired frame uploads the whole mirror through the staging ring in ring-sized chunks, never the
frame ring (fourth review item 1; fifth review item 1: a reallocation, forced or not, returns after `loadAll` too), and the particle
step of the unsubmitted sync is undone (`ParticleStepControl::dropUnsubmittedSync`).  One-off, reported: `scene.unacquired_frames`,
`scene.forced_full_uploads`; every whole upload is listed in `scene.full_upload_frames` with its trace index and reason (forced,
realloc, forced+realloc, threshold) and its frame carries `FrameFullUpload`, excluded with its window from the steady statistics like a
bench switch (fifth review item 2, sixth review item 5); `structure_changes` counts each sync's own structure change, the
lost sync's included, never the forced full itself (item 3); `Scene sync: whole scene mirror uploaded on frame N after an
unacquired iteration`.  The copy runs in the staging ring's own command buffer (`flushUploads`), so its GPU time is outside the
frame's GPU timing.  The F9 transition check (`--debug-rt-proxy-transition`) defers its edit past a pending forced full and redoes
an edit whose iteration was unacquired; its line prints `forced_full N unacquired_redo M` and tools/f9_check.py names them (item 4).  The emitter
table, decals and lights are rebuilt and uploaded whole every sync (stateless).  `--debug-drop-drawable N` (debug only) treats
`beginFrame` as unacquired once before every N-th produced frame (`DROP-DRAWABLE before frame N`).  Bench 8 rig (`--scene-blend 16`:
library material i is BLEND when i % 16 == 15):

    B8 = {BIN} --scene procedural --bench 8 --instances 20000 --scene-blend 16 --churn 64 --render-path visibility --geometry-path mesh
         --transparency on --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync
    OIT5.h  B8 --frames 32 --warmup 0 --debug-gpu-scene 1 --debug-drop-drawable 5          exit 0, GPU-SCENE 32/32 PASS, 6 + 6 lines
    OIT5.i  the same + --debug-meshlets 1 --debug-meshlets-corrupt count                   exit 1, GPU-SCENE PASS, shortfall 0, overflow 32
    OIT5.j / OIT5.k  OIT5.h / OIT5.i under API + shader validation (--no-pipeline-archive)  run_checked PASS, f16_collect metal: nothing
    OIT5.l  B8 --frames 60 --warmup 30 --debug-drop-drawable 5                              gpu_allocations 0, 18 whole-mirror uploads
    OIT5.m  patch-run tools/f16_battery/patches/OIT5.drop-drawable-nofull.patch, OIT5.h's command: must FAIL GPU-SCENE (exit 1)
    OIT5.n  B8 at --instances 1000000 --frames 60 --warmup 30 --debug-drop-drawable 40    gpu_allocations 0, rings without overflow
    OIT5.o  oit-quads (static) with and without --debug-drop-drawable 5                   no forced full, frame 20 byte-identical
    OIT5.p  1M, --scene-burst 300000 on update 39, (i) drop before frame 39, (ii) no drop  same counted allocations, rings unchanged
    OIT5.q  OIT5.p's two cases, 16 frames, burst on update 9, --debug-gpu-scene 1         GPU-SCENE 16/16 PASS in both

OIT5.h: bench 8 with unacquired iterations -- `--debug-gpu-scene 1` (exact readback of every GPU scene buffer and
`SceneStore::verifyAgainstEcs`) passes on every frame; the log (tee'd to `{STEP}/log.txt`) holds six `DROP-DRAWABLE` and six
whole-mirror lines (exit 8 otherwise).  OIT5.i: the same with every frame overflowing (forced indexed overflow, exit 1 by design):
GPU-SCENE passes, no `order icb` failure, the report's `transparency.order_shortfall_frames` 0 and `meshlets.overflow_frames` 32.
OIT5.j: OIT5.h and OIT5.i under API + shader validation (OIT5.k is the overflow twin), both clean.
OIT5.l: O7 with unacquired iterations in the measured frames -- the uploads reuse the store's buffers, `gpu_allocations` 0.
OIT5.m: the control without the whole-mirror upload -- the patch removes the (conditional) `store_->requestFullUpload();` from the
unacquired branch (the pre-fix engine); OIT5.h's command must fail the GPU-scene self-check on the first acquired frame after the
first unacquired iteration.
OIT5.n: the whole-mirror upload at 1M instances -- unacquired iterations before frames 39 and 79 (both measured): each forced full is
~300 MB, more than the frame ring (<= 128 MiB) holds; through the staging ring `gpu_allocations` is 0, the report's
`scene.unacquired_frames` and `scene.forced_full_uploads` are 2, and the exit line `Upload rings at exit: ...` shows both rings
without an overflow buffer (no `UploadRing ... growing` line); `full_upload_frames` [[9, forced], [49, forced]], `structure_changes` 0.
OIT5.p: a forced full that also reallocates at 1M instances (fifth review item 1) -- bench 8 at 1M without blended materials, a spawn burst of 300000
leaf roots on update 39 (past the buckets' 25 % slack: the store relocates, the GPU buffers grow).  (i) The burst lands in the
unacquired iteration (log order burst, DROP, reallocation), so frame 39 is a forced full that reallocates; (ii) the same burst
without drops.  With `PHOSPHOR_TRACE_GPU_ALLOCATIONS=1` the counted allocations from the burst on equal `gpu_allocations` and are one
labelled list in both runs (the capacity growth, no `Upload overflow`), both rings keep their capacity without an overflow buffer,
`structure_changes` 1 in both; (i) `full_upload_frames` [[9, forced+realloc], [49, forced]], (ii) [[9, realloc]].  OIT5.q: both cases pass `--debug-gpu-scene 1` on every frame.
OIT5.o: a static scene behind unacquired iterations -- no sync produces GPU work, so no forced full: no whole-mirror line,
`structure_changes` 0, `forced_full_uploads` 0, `unacquired_frames` 4, and the frame-20 capture equals the run without drops.

### Sixth and seventh reviews: whole uploads past a quarter of the frame ring, static parents, transitions behind drops (OIT5.r .. OIT5.y)

`GpuSceneBuffers::stageFrame` takes the staging route (`waitIdle` + `loadAll` in staging-ring-sized chunks) by one rate-based rule
(seventh review; `WholeUploadGate`, renderer/scene_upload_route.h, unit-tested): a forced full or a reallocation always (one-off by
nature; capacity grows geometrically); any other sync whose frame-ring bytes (`SceneSyncStats::uploadBytes`: records, whole-buffer
copies, motion parent queue, structure buffers) plus the frame's earlier ring bytes exceed a quarter of the frame ring
(`wholeUploadThresholdBytes`: with 3 frames in flight, three frames under a quarter fill at most three quarters, leaving a quarter
for the uploads after the scene sync; past its capacity the ring takes a one-off `Upload overflow` buffer and grows for good) is a
candidate, whatever its cause (structure change, relocation, slack growth, dirty-fraction promotion, rebuild), and is staged only
when no other candidate and no staging-route load occurred in the previous 60 stageFrame syncs (`kWholeUploadWindowSyncs`; lost
iterations do not advance the window: an unacquired iteration runs no stageFrame).  Every candidate
and every staging-route load -- the bench load's `loadScene`, a forced full, a reallocation (`loadAll` notes it) -- restarts the
window, which is keyed on candidates only: small per-buffer promotions below the threshold never refresh it.  So at most one
threshold staging per 60 syncs, structurally: steady heavy traffic (`--dynamic-cpu 25` = 3 syncs in 4, `--dynamic-cpu 100` = every
sync, 113 MiB, docs/perf-log.md; a moving spawn every frame) stays in the frame ring, which grows a bounded number of times
(UploadRing sizes the new ring from the overflowing frame's in-ring bytes, which exclude its same-frame overflow and the wasted end
of a lap: about two growth events at 1M with `--dynamic-cpu 100`, each logged and counted), and no frame waits for the GPU every
frame; growth inside measured frames is an O7 allocation (visible, not silent; the overflowing frame's data goes to a one-off
`Upload overflow` buffer, nothing is lost).  The first promotion right after a switch
is inside the load's window and stays in the frame ring (no second ~300 MB blocking load); such a frame may grow the ring right after
the load frame, which is excluded from measurement with its window (D5).  Candidates kept in the frame ring log `... they stay in the
frame ring (N such frames)`, paced (the first 3, then powers of two; the counts restart on a bench switch).  Cases the rule
accepts by design, all flagged and bounded: a threshold staging followed on the next sync by a reallocation gives two consecutive
waitIdles (the reallocation is always staged; capacity grows geometrically, so it cannot recur steadily); under alternating
drawable drops every acquired frame is a forced full and staged (each flagged `forced`; the iteration already stalled in
`nextDrawable`, and the per-frame log lines are paced with their total at exit); a rebuild inside a sync (not a bench switch) is an
ordinary candidate (staged when first in the window, else the frame ring).  Every whole upload is flagged (`FrameFullUpload`, `scene.full_upload_frames` with its reason; a
full-upload frame opens its own steady-set window and ends a bench switch's window like the next switch, item 5) -- realloc frames
included: since the sixth review a mid-run reallocation is flagged `realloc` and opens its own exclusion window (seventh review
item 6), where before it was an unflagged measured frame.  After any `loadAll` (this frame's or the bench load's)
`SceneRenderer::prepareFrame` queues `SceneStore::wholeUploadRoots()` (every non-motion root with children, plus the dirty ones),
not only the dirty roots: `loadAll` overwrote their children's GPU-computed world matrices with CPU placeholders (item 2).

    M1 = {BIN} --scene procedural --bench 8 --instances 1000000 --churn 64 --render-path visibility --geometry-path mesh
         --transparency on --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync     (PHOSPHOR_TRACE_GPU_ALLOCATIONS=1)
    OIT5.r  M1 --scene-burst 200000 (inside the slack) on update 70, 80 frames, GPU-SCENE  full_upload_frames [[70, threshold]]
    OIT5.s  M1 --scene-meshes 32, bursts of 12000 on updates 70 and 140, 150 frames     [[70, realloc], [140, threshold]]
    OIT5.t  M1 --dynamic-cpu 25 and 100, 30 + 60 frames, GPU-SCENE   no staging; measured full_upload_frames [], 0 allocations
    OIT5.y  M1 --dynamic-cpu 100 + a moving spawn per update, 30 + 60, GPU-SCENE   the same; structure_changes 60
    OIT5.u  20K static hierarchy: (i) the load, (ii) static touch + 64 own-material leaves  GPU-SCENE 16/16 PASS in both
    OIT5.x  patch-run tools/f16_battery/patches/OIT5.static-roots-dirty-only.patch, OIT5.u's command: both runs FAIL, exit 1
    OIT5.v  tools/f9_check.py --only '*proxy-transition-*-drop' (native + apple9)        8 PASS (forced_full, unacquired_redo >= 1)
    OIT5.w  patch-run tools/f16_battery/patches/OIT5.transition-noscatter.patch: native mask / emissive / reassign drop FAIL, exit 1

OIT5.r: whole-buffer syncs past a quarter of the frame ring at 1M instances -- OIT5.r and OIT5.s each pass `--debug-gpu-scene 1`
on every frame; the only `Upload` allocations are the two rings of start-up (exit 5), the exit line `Upload rings at exit: frame ring
134217728 bytes (0 overflow buffers), staging ring 268435456 bytes (0 overflow buffers)` (exit 8), no `UploadRing ... growing`, the
threshold line `... bytes to stage exceed a quarter of the frame upload ring ...`, and `full_upload_frames` printed and checked (jq,
exit 9).  Each burst lands 70 updates (71 syncs) after the bench load or the reallocation, outside their windows: r's burst is a
promotion without structure change, s's second burst a relocation inside the GPU slack.  The old binary (OIT5.md): r staged
100973320 bytes through the frame ring; s staged 389040288 bytes for the relocation (two `Upload overflow` buffers, the ring grown
to 899930688 bytes).
OIT5.t: steady promotion stays in the frame ring at 1M instances -- `--dynamic-cpu 25` and `100`, 30 warm-up + 60 measured frames,
`--debug-gpu-scene 1`: each run GPU-SCENE 90/90 PASS (exit 8), no staged sync (the first promotion is inside the load's window) and
the frame-ring candidate line (exit 6), and in the measured frames `gpu_allocations` 0, `full_upload_frames` [],
`forced_full_uploads` 0, `structure_changes` 0 (jq, exit 9); the ring grows in the warm-up (expected).  Device (OIT5.md): the same
`Frame uploads` re-allocations as the attempt-6 phase binary.
OIT5.y: a moving spawn every frame on top of steady promotion at 1M instances -- `--scene-burst 1 --scene-burst-every 1
--scene-burst-motion` spawns one moving root per update (a structure change every frame: the store's motion list changes) on top of
`--dynamic-cpu 100`; the same checks as OIT5.t with `structure_changes` 60.  The sixth-review classification called every such sync
one-off and staged it: the before binary flagged all 60 measured frames `threshold` (waitIdle + a 126.9 MB loadAll every frame).
OIT5.u: static parents after a whole upload -- `--scene-static-hierarchy` parents depth-1 satellites to static leaf roots (out of the
churn pool); (i) the bench load's `loadAll` alone; (ii) `--scene-static-touch` moves every static parent once on update 0, then a
burst of 64 leaf roots with their own material on update 9 (`--scene-burst-material own`): the material buffer grows, the slots stay
at 25008 (jq), one reallocation (exit 8), `full_upload_frames` [[9, realloc]].  The old binary failed (i) on all 16 frames and (ii)
on frames 9-15 (matrices WRONG 2000); OIT5.x is the same command with prepareFrame queueing only the dirty roots ('static hierarchy
runs failed: 2').
OIT5.v: proxy transitions behind unacquired iterations -- item 4: the drop cases require the transition evidence fields and
forced_full >= 1, unacquired_redo >= 1 (tools/f9_check.py --self-test fixture 36); item 3: each redo differs from both the undo state
and the previous application (cutoff 0.5 / 0.375, emissive 2 / 3, an alternating reassign target, a new material per full-upload
application), so a redo that never reaches the GPU fails the same-frame readback.  OIT5.w: the patch drops the material and
instance scatter records after the first forced full; full-upload is outside its loop (its redo adds a material, copied whole, not a
scatter record: it passes on the control).
