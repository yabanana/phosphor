# 35b: Particle fog and soft fade
Roadmap: F16.3   Blocked by: 35a — the lit `C` this ticket fogs (and the reference options it extends); 17 — the shared fog lookup header,
the fog-buffer accessor and `--export-fog DIR`; 23b — the opaque depth copy (sole owner, A8) the soft fade reads; 33a / 33b — the reference
and the particle draw; 01, 04 — GPU lock, baselines, runner keys   Blocks: 45
Status: ready (round 1 corrected). Split of ticket 35 (directive N16). No frozen decision-12 gate covers fog or soft fade on particles:
the bounds are proposed below (PAR-6, PAR-7), not invented; this ticket delivers the implementation, the references and the measured values.

Objective: with fog on, a particle carries the fog of its own distance, evaluated once per particle in the mesh stage (decision 05); with a
soft-fade distance its opacity fades against the opaque depth copy; both match their declared references, and the fixtures of tickets 33b
and 35a without fog or soft fade stay at 0 ULP.

Declared model (normative; decision 05 and decision 08):
- fog, `(I, T)` = the four-column prefix at the particle centre's view depth (ticket 17's lookup): alpha particle row `(a·(C·T + I), 1 −
  a)`; additive particle row `(a·C·T, 1)` — no in-scatter term for an additive particle (decision 05, writer finding P-F12; support id).
- soft fade (`GPUEmitter::softDistance > 0`): `a ← a × saturate((d_scene − d_fragment) / softDistance)`, view depths, `d_scene = near / z`
  from the copy's raw reverse-Z at the fragment's pixel (reverse-Z infinite projection; `z == 0` → no surface → no fade).

Contracts touched:
- `shaders/particles_raster.metal`: `particle_mesh` evaluates the fog lookup through the shared header that ticket 17 creates from
  `fogPrefix` and the four-column blend (`shaders/fog.metal:139-149,158-163`) at the particle centre; `(T, I)` travel as flat interpolants;
  `particle_fs` applies the row formulas above and, for soft emitters, reads the copy at `uint2(position.xy)` (integer pixels of the active
  region, 23b's addressing rule).
- Transparency pass (module of ticket 09a): reads the fog parameter block, the integrated and the filtered froxel buffers at `StageMesh`
  (today bound only to fog kernels and not exposed: `AtmospherePasses::ReadResources`, `src/platform/metal/atmosphere_passes.h:14-21`; the
  accessor is ticket 17's), and 23b's "Opaque depth copy" at `StageFragment` (compute → fragment read: queue barrier, legal,
  `src/rendergraph/barrier_plan.cpp:65-75`). The copy is a texture, never the attachment (the pass keeps the scene depth as its depth
  attachment). This ticket sets the consumer bit `OpaqueDepthCopy::SoftParticles` while at least one live emitter has `softDistance > 0`; it
  creates no copy, pass or kernel (B1).
- Pipelines: the mesh descriptor of 33b is unchanged in state (same functions, new code): archive entry re-harvested; no new descriptor.
- Graph key: `particles_->version()` is bumped when soft presence or fog availability changes; the copy's presence is 23b's `version()`.
- Reference: `tools/f16_particles_reference.py` (33a, 35a) gains `--fog DIR` (prefix from the exported fog buffers of `--export-fog`, at
  particle centres) and `--soft` (the analytic scene depth of the fixture's planes).
- Consumers of the changed data: none outside the Transparency rows.

Fixtures (`--scene procedural --bench 2 --material-scenario <name>`, 1280×720, fovY 60°, `--fixed-timestep`, static particles as in ticket
33a, `--warmup 0 --pipeline-sync`, capture and dumps at frame 119):
- `particles-fog`: `particles-image-sparse` (33a, three emitters, the third additive) with the engine arguments of ticket 17's FOG-1 key
  (homogeneous fog, `--export-fog DIR` at the capture frame).
- `particles-soft`: `particles-image-sparse` with an unlit floor 12×12 m at y = 0, emitter box centre (0, 0.3, 0), extent (2.5, 0.3, 1),
  `softDistance` 0.5 m (every disc intersects the floor), unlit configuration of 33a (no lighting option).

F16 path matrix:
- meshlet: the measured captures.
- indexed overflow: `particles-soft` + `--debug-meshlets 1 --debug-meshlets-corrupt count`: the soft-fade metric holds with the reference
  fed with that run's background (the copy contains the fallback's depth).
- forced Apple9: `particles-soft` + `--force-family apple9`: 0 px against native (unlit, no preset-dependent pass, N2); `particles-fog` +
  `--force-family apple9`: evaluated against its reference with the Apple9 run's own exported fog buffers (Apple9 changes the fog preset;
  N2).
- `--rt on/off`: `particles-fog` at `--rt off` (ticket 17's FOG-1 arguments); once with `--rt on`: evaluated with that run's fog export.
- reconstruction: native. MetalFX temporal on the unlit path (N10): `particles-soft@temporal` (`--post --upscaler temporal`): clean run,
  the copy and the raster share the frame's jitter (the metric holds against the reference with the snapshot's jitter). `particles-fog`
  under the temporal upscaler: N/A — `--fog on` is a lighting option and the launcher refuses the combination
  (`src/core/launch_options.cpp:1332-1333,1360`). MetalFX denoised: N/A — excluded (B3).
- fog / atmosphere / clouds: `particles-fog` (fog); with `--atmosphere on`: no aerial perspective on particles (declared, G4), image
  published; with `--clouds on`, camera below the layer: clean, published.
- mirrored instances: N/A — particles are not instances.
- runtime activation: `particles-soft-late` (the soft emitter created at frame 60, `--warmup 64 --frames 56`): one graph compile, the copy
  appears (consumer bit), `gpu_allocations == 0`.
- partial render: N/A — no geometry added.
- async-compute and graph-transients: `particles-soft` with each flag: 0 px.
- scenes without the feature: no soft emitter → no consumer bit (the copy absent unless another consumer sets one); fog off → no fog
  binding; the fixtures of 33a / 35a: 0 ULP before / after.

Reference: `tools/f16_particles_reference.py --fog DIR` (the prefix computed by ticket 17's closed form from the exported buffers at each
particle centre) and `--soft` (analytic floor depth); deterministic (noise 0; backgrounds = the engine's `--particles off` captures of the
same frame and seed). Modelled approximations: fog at the particle centre (one value per particle), no aerial perspective, the soft fade
against the opaque depth (decision 08). Independent validation: unit tests of the tool — with zero extinction the fogged colour equals the
unfogged; the soft factor is 0 at the floor plane and 1 at `softDistance` above it.

Gates: no decision-12 id covers fog or soft fade on particles (M8; see Proposed additions). Measured and reported, with discrimination
shown (not gates until the planner freezes them):
- [ ] `particles-fog`: `e` over covered pixels minus the 1-pixel rim band (the PAR-4 metric) against `--fog DIR`: p99 reported — and the
      control "fog applied at the opaque depth instead of the particle's" (reference flag `--fog-at-opaque`) reported next to it; the
      control must exceed 1 % p99 (else the fixture is redesigned before the planner freezes a bound).
- [ ] `particles-soft`: the PAR-4 metric against `--soft`: p99 reported — control "soft fade off" (reference without the fade) must exceed
      1 % p99 on the pixels within `softDistance` of the floor.
Ticket acceptance:
- [ ] the fixtures of 33a and 35a without fog or soft fade: 0 ULP against 35a's captures.
- [ ] additive emitter of `particles-fog`: its rows carry no in-scatter (the reference with the term added must differ on its pixels).
- [ ] two runs: captures byte-identical; `fallbackDraws == 0`; 0 validation messages on `particles-soft` and `particles-fog`;
      `archive_check`, `hitch_check`, `pipelines script` green.

Feasibility: fog — one prefix per particle evaluated by the same header the transparent fragments use (ticket 17), against the closed form
of the exported buffers: the remaining differences are float32 against double and the half-float row (2^-11), far below 1 %. Soft fade —
the copy is the depth bit for bit (23b), the floor depth is analytic: float32 reconstruction (1e-6 relative) against a 0.5 m fade distance.

Identity: fixtures without fog or soft fade: 0 ULP against 35a; scenes without emitters 0 px 8 bit; resolve module untouched.
Determinism: bit-reproducible with the same seeds, camera and timestep (under `--pipeline-sync`).
Cost: fog: 8 buffer reads per particle in the mesh stage, inside "raster + rows <= 1.5 ms" (decision 13); soft fade: one copy read per
fragment; the copy itself is 23b's row (<= 0.05 ms, <= 8 MiB at 1080p), present only with a soft emitter (the 12 MiB particle budget
fixture has none). D2 band: not triggered. Struct growth: none.
Commands (GPU lock `python3 tools/gpu_lock.py`, one process at a time, `--pipeline-sync` everywhere; about 15 min GPU, battery pacing):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure
python3 -I tools/test_f16_particles_reference.py
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run \
   --only particles-fog --only particles-soft --only particles-soft@overflow --only particles-soft@apple9 \
   --only particles-fog@apple9 --only particles-fog@rt --only particles-soft@temporal --only particles-soft-late \
   --only particles-soft@async --only particles-soft@transients --only particles-image-sparse --only particles-lit-sun \
   --out build/f16/t35b                                                                      # ~4 min
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
```
Timebox and fallback: 1 day. Soft fade: if the copy's cost is refused by the owner, soft particles are declared unavailable (`softDistance`
ignored, support table) rather than read from the Hi-Z. Fog: if ticket 17's header cannot be evaluated in the mesh stage (bindings), the only
alternative is a per-particle fog evaluation in 35a's lighting kernel, which needs two more words per particle than `GPUParticleLit` (16 B,
full) holds: the ticket then stops and goes back to ticket 02 for a layout change (no silent fallback).
Out of this ticket: lighting (35a); aerial perspective on particles (declared); particles inside or above the cloud layer (declared); cost
closure (45).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus and `tools/f15_check.py` have no emitter: no binding, no descriptor of
theirs changes (0 px, 0 ms). `shaders/fog.metal` is edited by ticket 17, not here. Proof: the `visual_check` run, the fog and DDGI cases of
`tools/f13_f14_check.py` named by ticket 17, and the additions-only `jq` diff of the archive JSON.

## Proposed additions (for the planner)
- PAR-6 fog on particles: reference = the closed form from the engine's exported fog buffers at the particle centres (`--export-fog`, the
  FOG-1 method); metric = `e` over covered pixels minus a 1-pixel band and the depth-tie band; proposed threshold = FOG-1's (p99 <= 1 %);
  negative control = fog applied at the opaque depth instead of the particle's. Or: a sentence in decision 12 that PAR-4 covers fogged
  fixtures with the reference modelling fog.
- PAR-7 soft fade: reference = the analytic scene depth of the fixture's planes; metric = PAR-4's; proposed threshold = PAR-4's (p99 <= 1 %);
  negative control = soft fade off.

## Round 1 changes
Split of 35 (N16); B1 / A8 (no "Particle soft depth" pass, no `particle_depth_copy` kernel: reads 23b's copy, consumer bit
`SoftParticles`), M8 (fog and soft fade have no frozen id: PAR-6 / PAR-7 proposed, measured with discriminating controls, not gated by an
invented bound), m4 (17 and 23b in the header; N17: 01, 04), N10 (temporal only on the unlit soft fixture), N2 (forced Apple9 fog compared
with its own export).
