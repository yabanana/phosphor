# 23b: Opaque depth copy pass
Roadmap: F16.2 / F16.3   Blocked by: 02 — reserves the pass name in the module list and the report memory category   Blocks: 27b (foreground test), 28 (liquid thickness), 34 (collision), 35b (soft fade)
Status: ready

Objective: a compute pass "Opaque depth copy" writes the scene depth, after the indexed overflow fallback
has written it, into an R32F texture at the depth's allocation size, present in the graph only while a
consumer is present; the copy is bit-identical to the depth texture.

Contracts touched:
- `src/app/engine.cpp:2418-2420` — the copy is declared after `visibility_->addResolve` (the overflow fallback
  writes depth inside it, `src/platform/metal/visibility_renderer.cpp:615-621`) and after the atmosphere
  composites, before the Transparency pass; it reads `visibility_->depth()`
  (`src/platform/metal/visibility_renderer.h:110`).
- New `src/platform/metal/transparency_passes.{h,cpp}` (owned by ticket 09; this ticket adds only the
  `addDepthCopy(graph, depth)` function and its consumer mask) — if ticket 09 has not landed, a stand-alone
  `src/platform/metal/opaque_depth_copy.{h,cpp}` with the same interface, merged into the module by 09.
- New kernel `opaque_depth_copy` in `shaders/transparency.metal` (texture2d<float, read> depth → texture2d<float,
  write> R32F), one thread per pixel of the active region, no loop.
- Pipeline: one compute descriptor through `PipelineCache::request` (no function constants); targeted archive
  update of that one descriptor (`tools/filter_pipeline_harvest.py`, `tools/merge_pipeline_harvests.py`).
- Graph: Compute pass, read depth at StageDispatch (a depth written by a raster pass and read by compute:
  queue barrier with Dispatch on the consumer side, the existing rule for Hi-Z and the atmosphere passes);
  writes "Opaque depth copy" (transient, R32Float, size = depth descriptor). Consumers read it at Dispatch
  (particles, compute) or Fragment (Transparency pass): legal consumer stages (`src/rendergraph/barrier_plan.cpp:65-75`).
- Graph key: the module `version()` changes when the consumer mask (raster transport present, liquid present,
  soft emitter present, colliding emitter present) changes from empty to non-empty or back.
- Report: `memory.categories` gains the transient (ticket 03 field).

F16 path matrix:
- meshlet: test `depth-copy-meshlet` (copy vs depth readback, 0 ULP).
- indexed overflow: test `depth-copy-overflow` with `--debug-meshlet-capacity 1` forcing the fallback; the copy
  must contain the overflow geometry (0 ULP vs depth; negative control: a copy declared before the fallback
  must differ).
- forced Apple9: same test with `--force-family apple9 --pipeline-sync`, 0 ULP.
- `--rt on/off`: no dependency (depth only); both runs of the meshlet test.
- reconstruction mode: N/A — the copy is at render resolution before the upscale and is not read by post.
- fog / atmosphere / clouds: run with `--atmosphere on --fog on --clouds on`; depth is not modified by them (test).
- mirrored instances: N/A — depth is rasterised with the F5 rules, the copy does not interpret it.
- runtime activation: toggling a consumer adds / removes the pass with one graph compile (hitch test of ticket 22).
- partial render: N/A — compute pass.
- async compute and graph transients: `visual_check` with `--debug-async-compute` and `--debug-graph-transients`
  on a fixture with a consumer; 0 px against the run without the flag.
- split encoding: N/A (acts only on the indexed Forward pass, `src/app/engine.cpp:2475`).
- scenes without a consumer: pass absent (`--dump-graph` has no "Opaque depth copy"), `visual_check` 0 px,
  Sponza D2 descriptors byte-identical.

Reference: the depth texture itself, read back with the existing capture of the depth signal (the copy must be
bit-identical); independent check: the reverse-Z value of a full-screen plane at known depth computed on the CPU.
Gates (frozen before measurement):
- [ ] copy == depth, 0 ULP over the active region, meshlet and forced overflow — negative control: copy
      declared before the overflow fallback (the overflow geometry's pixels must differ).
- [ ] absent without consumers (graph dump), 0 px on `visual_check` (8 benches) — negative control: pass forced
      present by `--debug-transparency-corrupt always-present` (graph dump must show it).
- [ ] 0 GPU allocations in measured frames; validation layers clean (API + shader validation).
Feasibility: a texel copy from Depth32Float read as float into R32Float is exact (same 32-bit float).
Identity: 0 ULP (copy vs depth); scenes without consumers unchanged at 0 px and descriptor identity.
Determinism: bit-reproducible.
Cost: estimate 0.03 ms at 1080p (one read + one write of 7.9 MiB); budget 0.05 ms and 8 MiB (decision 13);
      D2 band: not applicable (absent in Sponza D2: no consumer). No struct growth.
Commands (each GPU run under `python3 tools/gpu_lock.py --` from ticket 01):
- `cmake --build build/release -j 4` (about 3 min); `ctest --test-dir build/release` (about 2 min).
- `python3 tools/f16_check.py --run --only depth-copy --expect green` (about 1 min, 4 captures, low GPU cost).
- `tools/visual_check.sh build/release build/reference-f16-base` (about 3 min).
Timebox and fallback: N/A (low risk).
Out of this ticket: the consumers (27b, 28, 34, 35b) and their gates.
