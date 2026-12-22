# bench/f9_spike — RT proxy cook (F9-S4), measurement tool, not engine code

It produces `assets/manifests/sponza.rtproxy.json`; the procedure is in
[tools/rt_proxy_cook](../../tools/rt_proxy_cook/README.md).  The other F9
spikes are in the history up to revision `635f0134`; their results stay in
`bench/results/f9-spike/` and in `docs/opt-log.md`, "F9 — Spike".

Runner: the bench/soc harness (`--list`, `--only F9-S4`, `--runs N`,
`--quick`, `--validate`, `--force-family apple9`, `--out FILE`).  Shared
helpers: `f9_common.{h,cpp}` (CPU reference, Sponza through the engine's
GltfLoader, BLAS and TLAS setup).  MSL: `shaders/` (`f9_rt.h` = ray/hit
layout).

GPU safety: bounded loops, no inter-threadgroup waits, command buffers far
below 1 s, one GPU process at a time.

## S4 — RT proxy geometry (`F9-S4`, `s4_proxy.cpp`)

Index-only proxies (meshoptimizer) over the original GPUVertex buffer.
Levels per mesh: full (identity control), r50/r25/r10 (ratio, border free),
r50b/r25b/r10b (border locked), e3/e2 (error driven), s10/s01 (sloppy).  A
reference TLAS (full BLAS) and a proxy TLAS with identical instances are
traced: primary hit/miss and |dt| (3 cameras at 960x540), sun shadows from
the full-geometry hit points against all instances and against the
receiver's own instance (acne), error by distance and blame per mesh.  Three
policies start coarse and upgrade the blamed meshes until shadow <= 0.5%,
primary bad <= 0.2%, dt95 <= 1 cm, acne <= 0.5%.  Controls: full-vs-full is
exactly 0, s01 exceeds the thresholds, a sabotaged mesh is detected.
