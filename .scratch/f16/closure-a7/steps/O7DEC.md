# O7DEC: rule O7 and shader validation for the decal rigs and the decal clips (closure attempt 7)

Procedure text of the steps in `O7DEC.json`.  Every step runs `tools/f16_o7_sweep.sh` (backend `tools/f16_o7_sweep.py`, tests
`tools/test_f16_o7_sweep.py`) inside the GPU lock; the sweep runs each rig of the ticket once (the first run of every rig named by
`tools/f16_keys/<ticket>.py`, one run per runner key), reads the report's `gpu_allocations`, traces every counted allocation with its frame
(`PHOSPHOR_TRACE_GPU_ALLOCATIONS=1`) and prints `PASS: N runs, 0 failed` only when every run met its check.

Why a warmed run: the measured frames of a `--warmup 0` run start at the main loop, so the first-use allocations of the lighting stack
(shadow, direct-lighting, GI, reflection, denoise and atmosphere targets, the transient heap: about 70-150 allocations in frame 0, one set per
mode) count there for every rig, decal or not (the same reason rows 8/9/11 compare against a twin and row 23.2 re-runs with a warm-up).  The
warmed sweep takes the rig's own command with `--warmup 8 --frames <frames-8>` (same rendered frame total, same capture frame): rule O7 is
`gpu_allocations == 0` there.  The two closure fixes (decal buffers at scene load, capture readbacks at scene load) are what makes the warmed
count 0 for the benches that create their decals at update 60 and for the one-shot capture readbacks.

38b1: GPU allocations 0 in the measured frames of every 38b1 capture rig (warmed sweep of its runner keys).

38b1: API and shader validation clean on decal-footprint (the 38b1.e command with MTL_SHADER_VALIDATION=1; the RT ban of the earlier battery is lifted by plan decision D1).

38b2: GPU allocations 0 in the measured frames of every 38b2 capture rig (warmed sweep of its runner keys).

38b2: API and shader validation clean on a 38b2 RT rig (equal-features-restir, mode R, `--rt on`).

39: GPU allocations 0 in the measured frames of every 39 capture rig (warmed sweep of its runner keys).

39: API and shader validation clean on decal-textured (the 39.e1 command with MTL_SHADER_VALIDATION=1).

40: GPU allocations 0 in the measured frames of every 40 capture rig (warmed sweep of its runner keys).

40: API and shader validation clean on decal-normal-plane and decal-emission (the 40.e1 and 40.e2 commands with MTL_SHADER_VALIDATION=1).

41: GPU allocations 0 in the measured frames of every 41 capture rig (warmed sweep of its runner keys).

41: API and shader validation clean on decal-attached (the 41.f1 command with MTL_SHADER_VALIDATION=1).

42b: GPU allocations 0 in the measured frames of the decal clips (warmed sweep of the eight decal clip commands: decal-custom, decal-stale, decal-custom-key, decal-stale-key, decal-raw, decal-after-guides, decal-clip-unlit-temporal, decal-attached).  The clip creates its decal at update 60 and destroys it at update 180: the module's buffers are taken at scene load.

42b: API and shader validation clean on decal-custom (the 42b.d command, RT kernels included, with MTL_SHADER_VALIDATION=1 and --no-pipeline-archive).
