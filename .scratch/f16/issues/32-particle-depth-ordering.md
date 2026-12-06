# 32: Particle depth ordering
Roadmap: F16.3   Blocked by: 31a — the pool, the alive word, the readiness list and `particles-budget`; 31b — the readback check and the
dump it extends; 30 — `particle_math.h`; 02 — `GPUParticleParams::viewRow` / `nearPlane` / `sortSlices` and the slice-count constant; 03 —
report fields `particles.sorted`, `particles.slices` and option `--particle-sort`; 01a — GPU lock, band tool; 04 — runner keys   Blocks: 33a, 33b, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 8, 2026-11-25: engine side 6df0bdd7, runner side brief 32b merged later, ba632356 + 7abc8b2e; residues W5-R2, W8-R6, W8-R9): doctests, MSL syntax and CPU gates green; review running; no box is ticked — the order list against the reference on the device, the controls, the cost band and the archive wait for the final battery. STAGED against E3 until 33b. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): no decision-12 gate; 11/11 keys met (`particles-pool-orbit` and its `@still` / `@overflow` / `@apple9` / `@rt` / `@async` / `@transients` variants, `particles-pool-late@sort`, `particles-budget@sort`, `particles-pool@sort-off` / `@sort-default`; the control `reference-front-to-back` runs inside every sorted check); 18.32b.d1 / d2 (two runs, `order-599.bin` byte-identical), 22.32b.e (shader validation) and 6.1 PASS, 23.2 `particles-budget` 0 allocations; key `particles-pool-late@sort-async-compile` excluded from row 18 (late / async-compile tool-rule defect, no verdict) and patched control 26.32.c (`no-clear`) not run; PARTIAL: `particles-pool-late@sort-async-compile` has no verdict on the final binary. Planning status before writing: ready (round 3 corrected). Owner item E3 answered: ordering on by default.

Orchestrator note (2026-11-25, brief 32, reviewed; binding): STAGING, a temporary deviation from owner decision E3 (sorting on by default). Until ticket 33b draws the ordered list, `particleOrderMode` is None without a `--particle-sort` option (nothing created, no pass, no params word, no sort field), Sorted with `--particle-sort on`, Identity with `off`, so every existing particle run (31a / 31b / 31c rigs) stays byte-identical while device verification is deferred. 33b restores E3 (`particleSort ? Sorted : Identity`): the six-point hand-off is in brief 32, R2. The owner was told (2026-11-25). PAR-2 is not this ticket's gate (decision 12: PAR-2 belongs to ticket 30); the runner keys of brief 32b carry no gate id.

Objective: every frame the GPU produces the particle draw order, a list of `alive` pool indices sorted back to front
by view-depth slice and stable inside a slice (pool order), and `--debug-particles N` proves it equals the portable
CPU reference exactly; `--particle-sort off` gives the identity order with no ordering kernels in the graph.

The pool itself is not permuted: the order is a separate draw-order index list (spec "Particles", decision 08; a permuted
pool would make PAR-1 depend on the camera, finding P-F10). The Transparency pass draws `pool[order[i]]`.

Order contract (normative, portable, integer only after the depth is computed):
1. `d_i = dot(viewRow.xyz, x_i) + viewRow.w` with `GPUParticleParams::viewRow` (offset 64, ticket 02: "view depth =
   dot(viewRow.xyz, P) + viewRow.w"), evaluated by `particleViewDepth` in `particle_math.h` (three products and three
   sums in a fixed order, contraction and reassociation off); `d_i` is clamped below to `GPUParticleParams::nearPlane`
   (108; the camera near plane, 0.05 at `src/app/engine.cpp:432`). Single source (review m10): the kernels and the
   reference read only these two words of the step's `GPUParticleParams`; ticket 31a fills `viewRow` on the CPU from
   the negated row 2 of the frame's view matrix (`FrameConstants::view`, `src/renderer/gpu_types.h:477`, the matrix
   the raster uses), once per step, and the dump JSON of 31b carries the uploaded words, so both sides read the same
   bits.
2. key bits `b_i` = the IEEE-754 bit pattern of `d_i` as `u32` (monotonic for positive floats).
3. `b_min`, `b_max` = minimum and maximum over the alive particles; `shift` = the smallest value with
   `(b_max − b_min) >> shift < sortSlices` (`GPUParticleParams::sortSlices`, offset 168, written from 02's constant
   `PARTICLE_SORT_SLICES` = 1024u — the ONE name of the slice count, directive S13 / review m1; 02's duplicate
   `PARTICLE_DEPTH_SLICES` is removed by 02); slice `s_i = (b_i − b_min) >> shift`.
   `GPUParticleParams::sortNear` / `sortFar` (176 / 180) are not used by this contract (the range is the GPU min / max)
   and are written 0.
4. output position of particle `i` = number of particles with a larger slice + number of particles `j < i` with
   the same slice. Larger slice = farther = drawn first.
No division and no logarithm: the slices are uniform in float bit space (finer near the camera), and both sides
compute them with integer operations, so the order is exact by construction.

Contracts touched:
- `src/renderer/particle_math.h` (ticket 30): add `particleViewDepth`, `particleSliceShift`, `particleSlice` (the slice
  count is a parameter, never a local constant); consumers: the kernels below, the reference, ticket 33a's Python twin (same rule
  written from this ticket's text).
- new `src/renderer/particle_order_reference.{h,cpp}` (follows `src/renderer/cull_reference.cpp`,
  `CMakeLists.txt:71`): `particleOrderReference(pool, alive, view, out)`; doctests in new
  `tests/test_particle_order.cpp` (`tests/CMakeLists.txt` next to `:16`).
- `shaders/particles.metal` (ticket 31a), five kernels with bounded loops:
  `particle_order_clear` (m12: one thread per histogram word, `ceil(capacity / 1024) × 1024` threads, writes 0; thread 0 also
  sets the bounds to `(0xFFFFFFFF, 0)`; followed by a Dispatch → Dispatch barrier, so every frame's histogram and bounds start
  from zero whatever the previous frame left),
  `particle_order_keys` (one thread per pool index `< capacity`, indices `>= alive` skipped: writes `b_i`; SIMD-group minimum and maximum, then
  `atomic_fetch_min/max` on two words: exact whatever the thread order),
  `particle_order_count` (1024-thread groups, `SCENE_CULL_GROUP`: per-group histogram `hist[g][s]` in a device
  buffer, each thread adds 1 to its slice with an atomic; the thread's rank among earlier threads of its group
  with the same slice is counted by a loop over the group's keys in threadgroup memory, at most 1023
  iterations, and stored in `rank[i]`),
  `particle_order_scan` (one thread per slice: running sum of `hist[g][s]` over the groups, at most
  `capacity / 1024` iterations, turning it into group offsets; then the slice totals become exclusive prefixes
  from the far end with the SIMD prefix pattern of `shaders/gpu_scene.metal:115-141`),
  `particle_order_write` (`order[sliceBase[s] + hist[g][s] + rank[i]] = i`).
- `src/platform/metal/particle_passes.cpp` (ticket 31a): buffers through `context.memory()`: keys `u32[capacity]`,
  rank `u32[capacity]`, order `u32[capacity]`, histogram `u32[ceil(capacity / 1024) × 1024]`, bounds `u32[2]`
  (0.25 + 0.25 + 0.25 + 0.25 MiB at 65 536; 4 + 4 + 4 + 4 MiB at 1 048 576). An identity list
  `order[i] = i` written once at allocation serves `--particle-sort off` (the precedent is
  `GpuSceneBuffers::identity()`, `src/platform/metal/gpu_scene_buffers.h:88`, bound at
  `src/platform/metal/scene_renderer.cpp:350`).
- pipelines: five compute descriptors without constants (`lighting::kernel`,
  `src/platform/metal/lighting_dispatch.h:12-16`); targeted archive update as in ticket 31a with
  `--function particle_order_clear --function particle_order_keys --function particle_order_count --function particle_order_scan --function
  particle_order_write`; +5 descriptors.
- graph: compute pass "Particle order" after "Particle step", present only while an emitter exists,
  `--particle-sort on` and 31a's `ready()` holds: the five order pipelines join 31a's readiness list (directive R20; a
  held frame declares neither pass and keeps the last order list). Reads "Particle pool current" and "Particle counters" (`StageDispatch`); writes
  "Particle order lists" (persistent import written by the graph, so its first access waits for the previous
  frame, `src/rendergraph/barrier_plan.h:28-31`). Encoder barriers Dispatch → Dispatch between the five
  dispatches (`barrier_plan.h:65-67`). `setSideEffect()` until ticket 33b reads the list. The view depth comes only from
  `GPUParticleParams::viewRow` (contract item 1).
- graph key: `particles_->version()` (member added by 31a) is bumped when `--particle-sort` or the capacity
  changes; no new key member.
- readback check (`src/renderer/particle_check.{h,cpp}`, `src/platform/metal/particle_check.{h,cpp}` of 31b):
  reads the order list and the bounds back and compares with `particleOrderReference` on the read-back pool:
  `PARTICLES … | sort ok | …`. The dump of 31b gains `order-<frame>.bin`; `particle_resim_cli` (31a) writes it too, as `order-s<steps>.bin`.
- report `particles`: `sorted` (bool) and `slices` (fields of ticket 03's schema, first user 32).
- consumers of the order list: ticket 33b (mesh stage), 33a (reference: draw order of the dump), 35a (none: lighting is per pool index).

F16 path matrix:
- meshlet: the checked run. indexed overflow: `particles-pool-orbit@overflow` (04's `--variant overflow` switch, `--debug-meshlets 1
  --debug-meshlets-corrupt count`; directive S5: no 13b edge, the order kernels do not depend on the transparent indexed draw): order dump
  byte-identical. forced Apple9: `--force-family apple9`: PASS (SIMD-group functions and atomics of the F5/F6
  kernels only). `--rt on/off`: `--rt on`: order dump byte-identical.
- reconstruction and reactive mask: N/A — no image before ticket 33b; the order depends only on `viewRow`, taken
  from `FrameConstants::view`, which carries no jitter (the raster jitter is applied to the view-projection only,
  `src/app/engine.cpp:1644-1646`).
- fog / atmosphere / clouds: N/A — not read.
- mirrored instances: N/A — particles are not instances.
- runtime activation: key `particles-pool-late` of ticket 31b with the check on: `sort ok` from the first frame
  with particles; `particles-pool-late@async-compile` of 31a (no `--pipeline-sync`) with `--debug-particles 60`: no
  "Particle order" before every order pipeline is final (held frames counted), `sort ok` on every check; toggling
  `--particle-sort` is a launch option, not a runtime switch.
- partial render: N/A — no raster pass.
- async-compute and graph-transients: the key with each flag: PASS.
- scenes without the feature: pass absent on 31a's visibility-path absence set (directive S9: Sponza D2, F15 material scenarios, F13/F14
  fog cases), `visual_check` 0 px; with emitters and `--particle-sort off` the graph dump shows no "Particle order" pass.

Fixture: `particles-pool` of ticket 31a with a moving camera so that the order changes every frame:
`--material-scenario particles-pool-orbit` = same rig, camera on a circle of radius 8 m at height 2 m around
(0, 1, 0), 1 revolution in 600 frames (angle = 2π·frame/600, positions computed in double and cast), 1280×720,
`--particle-capacity 4096`, `--fixed-timestep`, `--frames 600 --warmup 0 --debug-particles 60` (10 checks).
Second run at capacity: `particles-budget` (ticket 31a: about 65 536 alive) as a check run with `--debug-particles 300
--pipeline-sync` (not a timing arm, R18).

Reference: `particleOrderReference` (C++, written from the order contract above, `std::stable_sort` on the slice
with a descending comparison — a different algorithm from the GPU's counting sort), noise 0, no modelled
approximation. Independent validation: doctest that the reference order is a permutation, is non-increasing in
slice, and that particles of equal slice appear in ascending pool index.

Gates: none of decision 12 is owned by this ticket — the ordering reaches a frozen gate only through the image
(PAR-4 and its control "particles composited in pool order when depth ordering is on", ticket 33b).
Ticket acceptance (exact equalities, no threshold):
- [x] order list == reference on all 10 checks of `particles-pool-orbit` and on `particles-budget`.
      Negative control `reference-front-to-back` (reference with the ascending comparison): the check must
      report a mismatch on every checked frame with more than one occupied slice.
- [x] stability control: doctest with 2048 particles at one depth: order == identity.
- [x] `--particle-sort off`: order list == identity, no "Particle order" pass in `--dump-graph`.
- [x] two runs: `order-<frame>.bin` byte-identical; PAR-1 of ticket 31b still PASS on the same runs (the pool is
      untouched by ordering).
- [ ] histogram reset (m12): two consecutive check frames of `particles-pool-orbit` with the camera held still between them
      (bench variant `@still`) give identical order lists — negative control `no-clear` (local patch, recorded, not committed:
      `particle_order_clear` not dispatched): the second frame's slice bases accumulate and the order check fails. — open at the final battery (attempt 6): patched control `no-clear` not run (manual patch control, 26.32.c); `particles-pool-orbit@still` met
- [x] `gpu_allocations == 0` on the `particles-budget` run (warm-up 128), 0 validation messages, `fallbackDraws == 0`,
      `archive_check` and the `pipelines script` test green.

Feasibility: after `d_i` every step is integer arithmetic, atomics with commutative operations (min, max, add)
and prefix sums, all independent of thread scheduling; `d_i` uses the strict-arithmetic mechanism that PAR-1
proves. The intra-group rank loop is bounded by 1023 iterations per thread at any capacity (one 1024-thread group's
keys); the total work grows linearly with the alive count (review m10).

Identity: no image in this ticket; scenes without emitters 0 px 8 bit. Order list: exact.
Determinism: bit-reproducible with the same pool and view matrix.
Cost: estimate 0.10–0.25 ms GPU at 65 536 alive (share of the frozen "simulation + ordering + lighting <= 0.8 ms"
of decision 13; the running sum of tickets 31a + 32 is reported). Provisional measurement (R24): the "Particle order"
`passes[]` p50 in the `tools/f16_band.py` rotation of 31a (A = `particles-budget/bg=1`, B = `particles-budget`, timing
arms without debug flags, R18); the budget row is ticket 45's (row 8). The 1 048 576 case (`particles-budget/n=1048576`)
is measured and reported, not gated (decision 13); its total ordering work is 16 times that of 65 536 (same per-thread
loop bound, 16 times the threads) and may reach several ms: recorded in `docs/opt-log.md`. Memory +1 MiB at 65 536 (feature budget <= 12 MiB). D2 band: not triggered (no emitter in
Sponza). Struct growth: none.
Commands (GPU lock `python3 tools/gpu_lock.py`, one process at a time, `--pipeline-sync` on every run; about 10 min of
GPU time, battery pacing `tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure -R "particle"
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-pool-orbit --only particles-pool-orbit@still --only particles-pool-orbit@overflow \
   --only particles-pool-orbit@apple9 --only particles-pool-orbit@rt --only particles-pool-orbit@async \
   --only particles-pool-orbit@transients --out build/f16/t32                        # 7 x ~15 s
python3 tools/gpu_lock.py build/release/phosphor --scene procedural --bench 2 --material-scenario particles-budget \
   --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off \
   --lighting-denoise off --post --upscaler native --offscreen --resolution 1920x1080 --frames 384 --warmup 128 \
   --fixed-timestep --no-ui --no-vsync --pipeline-sync --debug-particles 300 --report build/f16/t32/budget.json   # check run: PASS
python3 -I tools/f16_band.py run --out build/f16-band/t32 --arm bg=<particles-budget/bg=1 timing arm> --arm on=<particles-budget timing arm>
                                                                       # provisional cost, ~25 min, quiet machine, AC, display on
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
tools/archive_check.sh build/release build/reference-release
```
Timebox and fallback: 1 day. Fallback if the cost at 65 536 breaks the shared budget: two passes of 8-bit digits
(256 buckets, the same kernels run twice, 65 536 slices) with 256-thread groups; if still too slow the ticket is
partial and the owner chooses between `--particle-sort off` by default (the declared overflow error of unsorted
particles, decision 02) and a larger budget.
Out of this ticket: the draw arguments and the mesh stage that consume the list (33b); the image gate (33b); the
ordering of blended instances (11).

Effect on existing checks: none without emitters (pass absent, 0 px, 0 ms): `tools/visual_check.sh` run above;
F13/F14 corpus and `tools/f15_check.py` untouched (no shared shader or descriptor edited — `particles.metal`
and five new descriptors only; the `jq` diff of `shaders/pipelines.mtl4-json` shows additions only).

## Proposed additions (for the planner)
- Ticket 02 (directive S13, review m1): keep the single name `PARTICLE_SORT_SLICES = 1024u` (already in 02's round-2 late additions);
  delete `PARTICLE_DEPTH_SLICES` from 02's constants list and change the `GPUParticleParams::sortSlices` row to "<= `PARTICLE_SORT_SLICES`".
  (`sortNear` / `sortFar` written 0: already stated by 02.)

## Round 1 changes
m12 (per-frame reset: `particle_order_clear` dispatch, acceptance with a still camera and the `no-clear` control), N16 / N17
(31a / 31b and 33a / 33b references; 01, 04, 30 in the header), status (E3 answered); the former depth-tie proposal is now in
decision 12's PAR-4 row (applied by 33b).

## Round 2 changes
- Glass-particles review m10: one view-depth source (`GPUParticleParams::viewRow` and `nearPlane`, filled once per step from
  `FrameConstants::view`, read by kernels and reference from the same uploaded words); the rank-loop text corrected (<= 1023 iterations per
  thread at any capacity, total work linear).
- Directive R1: the slice count is `GPUParticleParams::sortSlices` written from 02's requested `PARTICLE_SORT_SLICES`; report fields cited
  from 03 (no longer a proposal).
- Directive R20: the order pipelines join 31a's readiness list; late async-compile check added.
- Directives R18, R24 / review m9: `particles-budget` is 31a's; the budget run is a check run without timing flags; cost is a provisional
  band rotation against `/bg=1`, the row is 45's.
- R19: every command checked (no lighting option); `gpu_lock` wrapper added to the direct run. Code lines re-verified
  (`engine.cpp:432,1644-1646`, `gpu_types.h:477`).
- Dependencies (R5): 02 and 03 added with their reasons (layout words, report fields, option); 31a, 31b, 30, 01, 04 kept.
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool) and / or 01b (baselines).

## Round 3 changes
- Review m1 / directive S13: one slice-count name, `PARTICLE_SORT_SLICES` (02's round-2 late addition); the duplicate
  `PARTICLE_DEPTH_SLICES` and the `sortSlices` row wording are sent to 02; the stale proposal is replaced.
- Directive S5: the `@overflow` key uses 04's switch, no 13b edge. Directive S9: absence on 31a's visibility-path set.

