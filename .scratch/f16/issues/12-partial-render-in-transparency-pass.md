# 12: Partial render in the Transparency pass
Roadmap: F16.1   Blocked by: 09b — the pass with real transparent draws and the explicit imageblock; 07 — the sample-length declaration   Blocks: 33 (particles add geometry to the same pass and inherit the budget), 45
Status: ready after 09b. Written with both branches of the missing decision 03 (owner item K3); the data supports branch A (below).

What F16-S1 and F16-S4 show (M5 Max, macOS 27.2, commit 4f9b8f5e; `bench/results/f16-spike/m5max-macos27.2-f16-s{1,4}.json` of
worktree `agent-ae39604df26c6bece`):
- S1, capacity next to real attachments in **fragment** functions (2048², tiles 32×32 / 32×16 / 16×16, sets A RGBA16F, B RGBA32F,
  C RGBA32F+R8, D = C + Depth32F, E RGBA16F+RGBA32F, hold-outs F RGBA8 and G R8+R8): sample length = explicit + roundUp8(Σ colour bytes);
  it must be ≤ 64 B and × tile pixels ≤ 32 768 B; RGBA16F fits 56 B explicit at 32×16 and 16×16 and 24 B at 32×32; depth costs nothing;
  above the limit the pass completes without error and **nothing** of it runs (kernel, update, resolve 0 of 4 194 304); predicate 315
  cases, 0 mismatches; negative control pass (21/21). A nested struct carrying the raster order group does not order draws.
- S4, partial render with a 48-byte explicit imageblock (12 scalar floats), RGBA16F colour, tile 16×16, 2048²: sample length 56 (48 +
  8); bursts of N small triangles between a full-screen store and a full-screen read-modify-write: **0 differing pixels for every N and
  every variant** (main, burst first, colour-only) up to N = 40 M with 16 float4 varyings and N = 26 M with 28; the negative control
  (store skipped) differs on all 4 194 304 pixels. The steady-state cost per triangle stays flat (4.93 → 5.32 ns, 16 varyings; 16.4 →
  16.8 ns, 28 varyings), below the 1.3× knee rule: **no partial render was proven** in the final runs (one earlier run inferred
  first-run flushes at 4–40 M from timing and found the contents intact). N = 44 M × 16 and 28 M × 28 abort deterministically with
  "MTL4CommandQueueErrorDomain error 1" — a loud hard limit near 0.7 G triangle-varyings per pass, not a silent loss. B-12's knee
  (~23.7 M triangles, 16 float4 varyings, `docs/APPLE_SOC_PLAYBOOK.md:167`) was not reproduced in this configuration. Status `partial`.
- Reading: no loss was ever observed at any size the GPU accepts, but no flush was proven either. Data supports **branch A** (contents
  survive or no flush occurs below the hard limit); the engine fixture decides, and the budget below is needed in both branches because
  the hard limit is a command-buffer error.

Objective: the engine fixture `oit-partial-render` proves, on the real Transparency pass (mesh pipeline, 32×16, 56 B), that the image
is bit-identical for every burst size N up to the verified maximum, and the engine enforces a counted per-pass triangle budget with a
declared fallback above it, so neither a lost imageblock nor the hard command-buffer limit can silently corrupt a frame.

Contracts touched:
- `src/testbench/transparency_validation.cpp` (ticket 04's class): new rig `oit-partial-render/tris=N[/order=burst-first|no-far]`.
- `src/platform/metal/transparency_passes.cpp` (09a/09b): `u64 trianglesUpperBound` per structure change = Σ over blended instances of
  their mesh's triangles (`GPUMeshInfo::indexCount / 3`, `src/renderer/gpu_types.h:371-380`, from `SceneStore` buckets and
  `GpuScene::meshInfos()`), plus `2 × particleCapacity` once ticket 33 lands; constant `TRANSPARENCY_TRIANGLE_BUDGET` in
  `transparency_passes.h` (value from this ticket's measurement). Above it: the scene's Transparency is **effective off** —
  `report.transparency.effective = false`, `reason = "triangle budget"`, blended materials drawn opaque as with `--transparency off`
  (the candidate split of 08 disabled), one `LOG_WARN` with both numbers. Decided at load / structure change, never per frame (no
  graph churn, no hitch).
- Report: `transparency.reason` (ticket 03) carries the refusal; the bound and the budget are new fields (Proposed additions).
- No shader, pipeline descriptor, graph pass or GPU layout change. Graph key unchanged (presence already follows `present()`).

Branches (owner K3 / decision 03 absent):
- **A — contents survive** (expected from S4): the fixture is identical for every N ≤ N_max; `TRANSPARENCY_TRIANGLE_BUDGET = N_max`
  verified (64 M planned: ≈ 290 M triangle-varyings at 4.5 float4 varyings, far below the ≈ 0.7 G hard limit).
- **B — contents lost** at N_fail: budget = the largest identical N below N_fail divided by 2 (margin for varyings and attachments: B-12
  says the knee moves with both), the same declared fallback, and the finding reported to the owner as a blocker for large transparent
  scenes (and for particles at 1 M).

F16 path matrix:
- meshlet: the fixture. indexed overflow: N/A — the indexed path draws the same triangles through the ICB; one run of N = 16 M with
  `--debug-meshlets 1 --debug-meshlets-corrupt count` after ticket 13, reported.
- forced Apple9: N/A for the measurement (tile memory and parameter buffer are the physical device's; Apple9 is
  `EXTERNAL_VALIDATION_PENDING`); the budget check is portable (doctest).
- `--rt on/off`, reconstruction, fog/atmosphere/clouds, mirrored instances: N/A — the burst does not depend on them; fixture at
  `--rt off`, native, no fog, double-sided instances.
- runtime activation: doctest — a structure change that crosses the budget flips `effective` and the graph key once.
- partial render: this ticket.
- async-compute and graph-transients: N = 32 M rerun with each flag: identical to N = 0.
- scenes without the feature: unchanged (no blended material → no bound computed).

Fixture `oit-partial-render/tris=N` (1280×720, 8 frames, frame 7, seed 1, `--meshlet-cull frustum` so that no occlusion test removes the
burst, `--pipeline-sync`, otherwise ticket 04's capture command): backdrop of ticket 04; P_far = screen-filling quad at view distance
4.0 m, colour (2, 0.5, 0.25), alpha 0.5; burst = N / 1 048 576 instances of one grid mesh (1024 × 512 quads, 1 048 576 triangles, 525 825
vertices, ≈ 1.2 px triangles) covering the screen at 3.0 m, unlit blended alpha 0 → every fragment is discarded (rows unchanged,
measured S2) while every triangle is binned; P_near = screen-filling quad at 2.0 m, colour (0.25, 1.5, 3), alpha 0.25. Sorted by
ticket 11 (or created in this order before 11): P_far, burst, P_near — the S4 "main" sequence. Variants: `/order=burst-first` (burst at
5.0 m, sorted first: S4's control that must be identical), `/order=no-far` (P_far omitted: must differ). N ∈ {0, 4 M, 16 M, 24 M,
32 M, 48 M, 64 M}; a variant stops after the first frame above 500 ms (GPU safety: command buffers far below 1 s).

Reference: the N = 0 capture (exact, same binary) and ticket 05's reference for N = 0 (two planes over the backdrop; alpha-0 fragments
contribute exactly nothing: `0·c + 1·C = C`).

Gates (no decision-12 id covers partial render: see Proposed additions; ticket acceptance only):
- [ ] Every N captured is 0 ULP equal to N = 0 (`cmp`), and `/order=burst-first` is 0 ULP equal to N = 0 for every N — negative control:
      `/order=no-far` must differ from N = 0 on every active-region pixel.
- [ ] N = 0 meets OIT-1 against ticket 05's reference (p99 <= 0.3 %, max <= 0.5 %: decision 12, rows not exceeded: 2 fragments).
- [ ] The marginal cost per triangle of the Transparency unit (`--gpu-timing-serial --no-vsync`, median of 15 frames per N) is
      reported per N with the first-run rule of S4; a knee (> 1.3× the 4 M value) is recorded as an inferred flush.
- [ ] The budget refusal works: doctest on the bound; one run of a scene above the budget reports `effective: false, reason: "triangle
      budget"` and renders the blended surfaces opaque (== its `--transparency off` capture, 0 ULP).

Feasibility: S4 kept the explicit contents intact up to 40 M triangles at 16 varyings in every variant; the engine's transparent
interpolants are ≈ 4.5 float4 (`VertexOut`, `shaders/meshlet.metal:451-459`), so 64 M triangles stay at ≈ 41 % of S4's hard limit.
Identity: the fixture's own images (0 ULP across N); scenes below the budget unchanged; scenes without blended materials: 0 px.
Determinism: bit-reproducible (discarded fragments, fixed order).
Cost: none per frame (a load-time bound); the fixture's GPU time ≈ 5.3 ns/triangle (S4) → ≈ 340 ms per frame at 64 M (measured, not a
budget). Memory: the grid mesh ≈ 25 MB vertices + 12.6 MB indices + meshlets, and the transparent list of up to 64 × 8 456 meshlets.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); captures, one process per
N and variant (21 runs, ≈ 15 s each, ≈ 6 min GPU at full load): `python3 -I tools/f16_check.py --run --expect green --only
oit-partial-render --out build/f16-check/t12`; timing runs `python3 tools/gpu_lock.py build/release/phosphor <rig args> --frames 40
--warmup 25 --gpu-timing-serial --no-vsync --report build/f16-check/t12/time-N.json` per N (≈ 5 min). Heavy GPU load: `python3
tools/battery_pause.py --status` before, `--rest 120 --low 40 --high 60` between N blocks; quiet machine, AC; display kept on.
Timebox and fallback: one day. If the fixture shows a difference at some N (branch B) or the GPU errors before 64 M, the budget follows
branch B and the ticket is reported partial with the numbers; the declared fallback (Transparency effective off above the budget) stays.
Out of this ticket: particle geometry in the budget (33 adds `2 × capacity`); MetalFX/fog interplay (none: the burst is invisible).

## Findings recorded while writing

1. **Major — decision 03 is missing** (`decisions/` has no 03; spec "Partial render: [D03]"); S4 is `partial` (no flush proven), so the
   spec cannot state a contract yet. This ticket replaces it with an engine measurement and a budget.
2. **Major — S4 found a hard per-pass limit** (≈ 0.7 G triangle-varyings, command-queue error) that no document mentions: it applies to
   every raster pass, not only to transparency; the opaque visibility passes have no budget today.
3. Minor — the S4 source comment says "S1: arrays do not compile" (`s4_partial_render.cpp`, notes): true only for the bound-before-
   attribute spelling; ticket 02's `half4 c [[raster_order_group(0)]] [K]` is the S2 spelling that compiles.

## Proposed additions (for the planner)

- A partial-render gate id (e.g. "PR-1: capture at N triangles == capture at N = 0, 0 ULP, for N up to the declared budget; control:
  far plane omitted") in decision 12.
- Report fields `transparency.triangle_bound` and `transparency.triangle_budget` (schema 13).
- Decision 03 written from this ticket's result (branch A or B) and the budget value.
