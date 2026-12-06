# O7DEC: rule O7 for the decal rigs and the temporal decal clips (closure attempt 7)

Branch `closure/a7-o7dec` (base 48201b7a), not pushed.  Raw evidence in `build/o7dec/sweep/` (`<tag>-{frozen,warmed,twin,window}-*/results.json`: per run `gpu_allocations`, allocations per frame, labels, capture sha256, `labels_window`, `late`) and `build/o7dec/steps-mine2/*/step.log`.

## What allocated (`PHOSPHOR_TRACE_GPU_ALLOCATIONS=1` names the frame, commit 4ccf292a)
- Clip `decal-custom`, `--warmup 0`, pre-fix 159 = frame 0: 144 first-use allocations of the lighting stack (30 'Lighting consumer per-slot alpha IFT', 27 placement heaps, F13/DI/GI reservoirs, cloud/fog, Hi-Z, transient heap) + frame 1: 3 'RT compacted BLAS' + frame 2: 1 and frames 0-2: 3 capture readbacks + **frame 60: 9 'Decal tile rects / counters / tile masks'** (the update that creates the decal).
- Decal rigs (66-91): frame 0: 80-105, frame 1: 3-6, plus 1 'Transient heap' regrow at the capture frame in 52 of 85 rigs (frame 127 in 49, 59 in decal-appear, 70 in the two orphan rigs; the capture frame's graph keeps more passes alive); the same on the phase binary.

## What changed (43c13bc8 + review fixes d14e508a)
- `DecalPasses::reserve` + `TestBench::createsDecalsLate` (decal-clip, decal-appear, decal-mask-appear, decal-toggle only with a toggle period): the 9 buffers are taken at scene load.  CORRECTION of the 43c13bc8 message: reserve DOES move `version()` once (mask capacity 0 -> N, before the first graph key); comments fixed.  The first activation still counts as a structure change (`allocationEvents()` +1 without an allocation: ticket 37 contract).
- `LinearCapture::reserve` takes only the slots the capture records in (`renderer/capture_slot_rules.h`, shared with `prepareFrame`): a single capture 1 slot (was 3: -2 x W*H*16 B), a sequence of every 3rd frame slot 0; an extent over 8192 is not reserved.  Render scale is one function (`Engine::renderScaleAt`) for `frame()` and the reservation.
- Doctests (1941/1941): createsDecalsLate vs the rig's own decal components over every scenario; slot rules vs an enumeration of the frames.  Sweep tool `tools/f16_o7_sweep.{py,sh}` (+ `--window N`, 20 tests).

## Evidence (phase f16-final-a6 -> reviewed build; GPU only via gpu_lock)
- Identity: frozen and warmed, 85 rigs + 33 replay + 2 clip sequences (480 PFM frames) + 6 clips: 0 capture hashes differ (`f16_o7_sweep.sh --compare`).  Frozen: 126 of 126 runs lower or equal (decal-custom 159 -> 147, raw 146 -> 137, rigs -1); warmed: clips 8/8 at 0 (7 were 9), the rest equal to the phase binary (30 of 33 replay at 0; 3 runtime toggles 31/1/30 on both).  Single capture now 1 readback at load (log line before the main loop), the sequence 3.
- First-use window (owner ruling: frames 0-1 are first use, O7 = 0 in every later frame, labels listed): `--mode frozen --window 2` FAILS on any allocation at frame >= 2, on a binary without the frame trace, or on a trace shorter than the report count.  Reviewed build: 8/8 clips PASS (window 147/147/147/147/137/147/18/148 allocations, labels in `labels_window`); 85 rigs: 33 PASS, 52 FAIL = the capture-frame 'Transient heap' regrow above (+ orphan-reuse frames 61-63 'Scene ...').  Negative controls: pre-fix binary 4ccf292a (built from `git archive`): 8/8 clips FAIL with `9 allocation(s) in frame 60: Decal counters x3, Decal tile masks x3, Decal tile rects x3` and 1 readback in frame 2; its decal-appear rig FAILS at frames 2, 59, 60; the phase binary FAILS 8/8 (no frame index).
- Validation (API + shader, `--no-pipeline-archive --pipeline-sync`, the six `.o7b` steps on the reviewed build): 7 runs (38b1 footprint, 38b2 equal-features-restir, 39 textured, 40 normal + emission, 41 attached, 42 decal-custom with RT kernels), 0 unmatched messages (the earlier validated sweep, 9 runs, equal).

## Steps (`steps/O7DEC.json`/`.md`, 19, all PASS on d14e508a in `steps-mine2`) and boxes
- `<t>.o7a` warmed twin (row 23.2 form) of every rig of 38b1/38b2/39/40/41 (42b: warmed clips with the sequence); `<t>.o7b` validation; `<t>.o7c` frozen window with capture options kept: 38b1 14 of 31 rigs, 38b2 12 of 14, 39 3 of 10, 40 2 of 16, 41 2 of 14, 42b all 8 clips; `41.o7c-neg` (orphan-reuse must FAIL at frame 61).  The rigs left to `.o7a` regrow the transient heap at their capture frame (stated in each step's why).
- Boxes 38b1:243, 38b2:134, 39:140, 40:152, 41:196, 42:134, 42b.b1-b5 (O7 and validation parts).

## What remains
- Literal 0 under `--warmup 0` including frames 0-1: engine-wide first-use (80-148) + BLAS compaction (needs a GPU read-back); evidenced as window + 0 after, and 0 in the warmed twin.
- Capture-frame 'Transient heap' regrow in 52 rigs (1 allocation): needs a sizing compile of the capture variant graph (`buildFrameGraph`), not done.  `rig.attach.orphan-reuse`: 39 allocations at update 61 (SceneStore structure change), both builds.
- `docs/F16_HANDOFF.md` "declared limitation 42b O7" is the doc owner's to update.  Not covered: no unit test sees the Metal-side `reserve` calls (GPU traces above do).

Files outside ownership: engine, decal and capture code, testbench headers, one test file, `renderer/capture_slot_rules.h` (all inside the decal/capture scope).
