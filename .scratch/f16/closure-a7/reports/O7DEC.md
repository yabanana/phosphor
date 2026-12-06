# O7DEC: rule O7 for the decal rigs and the temporal decal clips (closure attempt 7)

Branch `closure/a7-o7dec` (base 48201b7a), not pushed.  Raw evidence: `build/o7dec/sweep/{phase,mine}-{frozen,warmed,twin}-*/results.json` (per run: `gpu_allocations`, allocations per frame, labels of frame 0 and after, sha256 of every capture), `mine-validated-*`, `build/o7dec/steps-mine/*/step.log`.

## What allocated (labels per frame, `PHOSPHOR_TRACE_GPU_ALLOCATIONS=1` now prints the frame)
- Clip `decal-custom`, phase binary, `--warmup 0`: 159 = frame 0: 144 (first use of the lighting stack: 30 'Lighting consumer per-slot alpha IFT', 27 placement heaps, GI/DI/F13 reservoirs, cloud and fog targets, Hi-Z, meshlet checks, transient heap; engine-wide, no decal or capture label) + frame 1: 3 ('RT compacted BLAS') + frames 0-2: 3 capture readbacks ('Linear HDR RGBA32Float readback') + **frame 60: 9 decal buffers** ('Decal tile rects / counters / tile masks' x3 slots, allocated by the first decal row = the update that creates the decal).
- Decal rigs (66-91 in the old triage): frame 0: 80-105 (same stack), frame 1: 3-6 (BLAS compaction, reference witnesses pre-reserve), one capture-frame allocation in 52 of 85 rigs: 'Transient heap' regrows (63.19 -> 85.88 MiB on `decal-footprint`) because the capture frame's graph keeps more passes alive (guide-signal capture or the `--export-reference` snapshot: 39 -> 41 passes, 9 -> 5 culled).  Not capture readbacks.

## What changed (commit 43c13bc8, 4ccf292a)
- `DecalPasses::reserve(w, h)` + `TestBench::createsDecalsLate()` (decal-clip, decal-appear, decal-mask-appear, decal-toggle): the 9 per-slot buffers are taken in `Engine::loadF16Decals` at scene load; the module stays inactive (no pipelines, `version()` unchanged).
- `LinearCapture::reserve(w, h)` from `Engine::switchTestBench`: every slot's readback exists before the main loop (extent of frame 0: render/reference/dynamic scale).  A different extent still grows in `prepareFrame`.
- Doctest `F16 closure O7` (1939/1939 cases of `phosphor_tests` pass); `tools/f16_o7_sweep.{py,sh}` + `tools/test_f16_o7_sweep.py` (13 tests): per-run totals/frames/labels, modes frozen / warmed / twin / `--validate`, `--compare` of capture hashes.

## Evidence (phase binary f16-final-a6 -> closure build; GPU, one process at a time)
- Failing first, warmed twin (`--warmup 8`, capture outputs dropped as row 23.2): clips 7/8 at 9 -> 0/8; rig `decal-appear` 9 -> 0.  Warmed WITH the clip's own sequence capture: clips 7/8 at 9 -> 0/8 (the hdr readbacks are in the load).
- Twin over 85 decal rigs (first run of every rig of tickets 38b1/38b2/39/40/41) + 8 clips: 84 of 85 at 0 on the closure build; `attach orphan-reuse` 39 on both builds (the quad of a new draw bucket at update 61 is a counted SceneStore structure change, `scene_store.h:25-31`).  33-run non-decal sample replayed from `build/f16-o7-a6/evidence/records.jsonl`: 30 at 0, 3 at 31/1/30 (`activation-toggle`, `ras-volume-toggle`: runtime toggles) identical on both builds.
- Frozen (`--warmup 0`, as the boxes read): no run is higher (126 of 126 lower or equal): `decal-custom` 159 -> 147, stale / after-guides 156 -> 147, raw 146 -> 137, unlit-temporal 27 -> 18, attached 148 -> 148; 84 of 85 rigs -1 (capture readback), `decal-appear` -11; replay sample -1 (14), -3 (1), 0 (18).  What is left is frame 0 (80-144) + frame 1 (BLAS compaction) + the capture-frame heap regrow.
- Images: frozen and warmed, 85 rigs + 33 replay + 2 clip sequences (480 PFM frames) + 6 clips: all capture hashes byte-identical between the two builds (`f16_o7_sweep.sh --compare`, 0 different).
- Validation (API + `MTL_SHADER_VALIDATION=1`, `--no-pipeline-archive --pipeline-sync`, weight 2): 38b1 footprint, 38b1 appear x2, 38b2 equal-features-restir, 39 textured, 40 normal-plane + emission, 41 attached, 42 `decal-custom` (full command, RT kernels): 9 runs, `collected: nothing`, 0 messages (the logs say "Metal API/GPU Validation Enabled").

## Boxes and steps (`steps/O7DEC.json`, `.md`; all 12 pass on the closure build in `build/o7dec/steps-mine`)
38b1:243, 38b2:134, 39:140, 40:152, 41:196, 42:134, 42b.b1-b5: `<t>.o7a` (twin sweep of the ticket's keys; 42b: warmed clips with the sequence) and `<t>.o7b` (shader validation).  Not touched: `decals.count_last == 3` (38b1), DEC gates, doctests of `decal_math.h`, `f16_exact.sh`.

## What remains and why
- A literal 0 under frozen `--warmup 0` is not reachable by a decal or capture fix: frame 0 holds 80-144 engine-wide first-use allocations (about 12 subsystems create per-resolution targets in their first `prepareFrame`; the transient heap needs the compiled graph) and frame 1 holds the BLAS compaction (size known only after the GPU build).  Moving the counter's baseline would hide them; an eager redesign is outside the decal/capture scope.  Row 23.2's warmed twin is the form that evidences O7 for every other key.
- Capture-frame 'Transient heap' regrow (52 rigs, 1 allocation, same on the phase binary): a sizing compile of the capture variant at frame 0 would remove it but touches `buildFrameGraph` and the compile counters; not done.  Twin steps avoid it, as 23.2 does.
- `decal-attached-orphan-reuse`: 39 allocations at update 61, both builds (excluded from `41.o7a`).
- `docs/F16_HANDOFF.md` "declared limitation 42b O7" still names the clip's 149-159: now explained (9 decal buffers fixed; 144 + 3 engine-wide); the doc owner updates it.

Files outside ownership: none (engine, testbench, tools, tests and `.scratch/f16/closure-a7/{steps,reports}` only).
