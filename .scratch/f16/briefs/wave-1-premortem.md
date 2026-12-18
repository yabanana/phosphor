# Wave 1 pre-mortem (01a, 25) — 2026-11-20

Three ways wave 1 could fail, and the check added for each (writer-protocol §9.2).

1. **Double GPU locking.** Opus runs every GPU command under `tools/heavy_lock.py --weight 2`, which already holds
   `/tmp/phosphor-gpu-verification.lock`; 01a's `tools/gpu_lock.py` takes the same `flock` and `f16_band.py run` would block or exit 4
   inside its own caller. Check (brief 01a): `gpu_lock.hold()` does not take the flock when `F16_HEAVY_LOCK_WEIGHT=2` is in its
   environment (exported by the heavy lock to its child) but still waits while another GPU process runs; a unit test runs a fake holder
   in each mode, and its control (the variable unset while the file is held) must time out with exit 4.
2. **Timing windows voided by our own work.** The quiet gate flags builds (`clang`, `ninja`, `metal`, `metal-tt` …) and any process
   above 50 % CPU: writer builds, the floor-archive build (435 s of metal-tt) or a running subagent would void the A/A and known-cost
   runs. Check (Opus procedure, brief 01a): timing runs only after both writers have finished and nothing else runs; the floor archive is
   built before or after, never inside a window; the quiet record (`busy_seen`) is read before any number is used.
3. **Environment drift of the F15 Python tests and Mitsuba.** The offline uv cache had lost Mitsuba's index metadata (restored
   2026-11-20 with the owner's OK); ticket 25 needs it and the F15 `*_python` tests became registered again. Check (brief 25 and the base
   run): the F15 `*_python` tests are run at the base before the briefs are written, their failures go into `base_red`, and 25's
   registration uses the same uv probe variables (`UV_EXECUTABLE`, `F15_PYTHON_PROBE_RESULT`) so it is never registered without them.
