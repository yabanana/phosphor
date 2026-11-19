# 35b: Particle fog and soft fade (PAR-6, PAR-7)
Roadmap: F16.3   Blocked by: 35a — the lit `C` this ticket fogs, and the same `particle_mesh` / `particle_fs` and reference tool it edits
after 35a; 17 — the shared fog lookup header `shaders/fog_lookup.h`, the fog-buffer accessor, `--export-fog DIR` behaviour and the FOG-1
argument set; 23b — the opaque depth copy (sole owner, A8) the soft fade reads, its consumer mask and its presence; 33a / 33b — the
reference and the particle draw; 31a — the readiness list; 02 — `GPUEmitter::softDistance` and the Transparency slots `TF_FOG_PARAMS`,
`TF_FOG_INTEGRATED`, `TF_FOG_CELLS` (23–25) and `TF_TEX_OPAQUE_DEPTH` (texture 8); 01a — GPU lock, band tool; 01b — baselines; 04 — runner keys   Blocks: 45
Status: ready (round 2 corrected). Split of ticket 35 (directive N16). PAR-6 and PAR-7 are frozen gates of decision 12 (round 1, N27;
directive R3): gated here, runner keys, thresholds verbatim.

Objective: with fog on, a particle carries the fog of its own distance, evaluated once per particle in the mesh stage (decision 05); with a
soft-fade distance its opacity fades against the opaque depth copy; PAR-6 and PAR-7 hold against their references with failing controls,
and the fixtures of tickets 33b and 35a without fog or soft fade stay at 0 ULP.

Declared model (normative; decision 05 and decision 08):
- fog, `(I, T)` = the four-column prefix at the particle centre's view depth (ticket 17's `fogLookup`): alpha particle row `(a·(C·T + I),
  1 − a)`; additive particle row `(a·C·T, 1)` — no in-scatter term for an additive particle (decision 05, writer finding P-F12; support id
  `additive_particles_add_no_in_scatter`, ticket 03).
- soft fade (`GPUEmitter::softDistance > 0`): `a ← a × saturate((d_scene − d_fragment) / softDistance)`, view depths, `d_scene = near / z`
  from the copy's raw reverse-Z at the fragment's pixel (reverse-Z infinite projection; `z == 0` → no surface → no fade), `d_fragment =
  1 / position.w`.

Contracts touched:
- `shaders/particles_raster.metal`: `particle_mesh` evaluates `fogLookup` (ticket 17's header, moved verbatim from `shaders/fog.metal:139-149,
  158-163`) at the particle centre; `(T, I)` travel as flat interpolants; `particle_fs` applies the row formulas above and, for soft emitters,
  reads the copy at `uint2(position.xy)` (integer pixels of the active region, 23b's addressing rule).
- Transparency pass (module of ticket 09a): reads the fog parameter block, the integrated and the filtered froxel buffers at slots 23–25
  (`TF_FOG_*`, ticket 02) at `StageMesh` (today bound only to fog kernels: `AtmospherePasses::ReadResources`,
  `src/platform/metal/atmosphere_passes.h:14-21`; the accessor is ticket 17's), and 23b's "Opaque depth copy" at texture 8
  (`TF_TEX_OPAQUE_DEPTH`) at `StageFragment` (compute → fragment read: queue barrier, legal, `src/rendergraph/barrier_plan.cpp:65-75`). The
  copy is a texture, never the attachment (the pass keeps the scene depth as its depth attachment). This ticket sets the consumer bit
  `OpaqueDepthCopy::SoftParticles` (23b) while at least one live emitter has `softDistance > 0`; it creates no copy, pass or kernel (B1).
- Readiness (directive R20): while a soft emitter exists, the presence of 23b's copy in the frame joins 31a's readiness list (a held frame
  otherwise, `particles.deferred_frames_total`), and the particle draw is encoded only when the copy is present in that frame (else skipped
  and counted in `transparency.deferred_draws`): a soft draw never runs without its depth source.
- Pipelines: the mesh descriptor of 33b is unchanged in state (same functions, new code): archive entry re-harvested; no new descriptor.
- Graph key: `particles_->version()` is bumped when soft presence or fog availability changes; the copy's presence is 23b's `version()`.
- Reference: `tools/f16_particles_reference.py` (33a, 35a) gains `--fog DIR` (prefix from the exported fog buffers of `--export-fog`, at
  particle centres, the closed form of ticket 17's FOG-1), `--soft` (the analytic scene depth of the fixture's floor) and the controls
  `--control fog-at-opaque` (the prefix evaluated at the opaque depth of the pixel instead of the particle's) and `--control soft-off` (no
  fade).
- Bench and runner: rigs `particles-fog`, `particles-soft` and the keys below in `tools/f16_check.py`, `THRESHOLDS["PAR-6"]`,
  `["PAR-7"]` copied verbatim from decision 12 by ticket 04 (R2).
- Consumers of the changed data: none outside the Transparency rows.

Fixtures (`--scene procedural --bench 2 --material-scenario <name>`, 1280×720, fovY 60°, declared environment 0, `--fixed-timestep`,
static particles as in ticket 33a, `--warmup 0 --pipeline-sync --frames 120`, capture and dumps at frame 119 (`--debug-particles 120
--debug-particles-dump DIR`); each key also captures its `--particles off` background at the same frame and seed):
- `particles-fog`: the emitters and camera of `particles-image-sparse` (33a: three emitters, the third additive, 12 particles at view
  depths 5–7 m) with the opaque unlit backdrop moved to z = −30 (view depth 36 m) and scaled to 48×28 m (the same screen coverage as 33a's
  12×7 m at 9 m), so the opaque depth differs from every particle's by about 30 m; the engine arguments of ticket 17's FOG-1 key: `--rt on
  --shadows rt --lighting brute --gi off --reflections off --ao off --lighting-denoise off --atmosphere on --atmo-freeze-clock
  --start-hour 12 --fog on --clouds off --fog-homogeneous --volume-oracle <out>/oracle.json --debug-lighting 1 --export-fog <out>/fog`
  (homogeneous extinction 0.01 /m; accepted by the launcher: `--lighting brute` and `--shadows rt` with `--rt on` (`:1371-1373`),
  `--fog-homogeneous` with `--fog on` and `--volume-oracle` (`:1342`), the oracle with F14 and `--debug-lighting` (`:1341`); environment 0,
  so :1391 does not apply).
- `particles-soft`: the three sparse emitters (radius 0.5 m, colours and opacities of 33a) with box centre (0, 0.3, 0), half extent
  (2.5, 0.3, 1), `softDistance` 0.5 m; unlit opaque floor 30×30 m at y = 0, base colour 0.25; camera (0, 6, 2) → (0, 0, 0) (pitch 71.6°
  down, distance about 6.3 m, radius about 49 px >= 32 px); unlit configuration of 33a (no lighting option). The view-aligned discs stand at
  heights 0–0.76 m and the floor is seen almost from above, so the depth gap between a disc pixel and the floor behind it is about 1.05 ×
  its height: most covered pixels lie within `softDistance` and fade; the part of a disc below the floor is rejected by the depth test.

F16 path matrix:
- meshlet: the gated captures.
- indexed overflow: `particles-soft` + `--debug-meshlets 1 --debug-meshlets-corrupt count`: PAR-7 holds with the reference fed with that
  run's background (the copy contains the fallback's depth).
- forced Apple9: `particles-soft` + `--force-family apple9`: 0 px against native (unlit, no preset-dependent pass, N2); `particles-fog` +
  `--force-family apple9`: PAR-6 against its reference with the Apple9 run's own exported fog buffers (Apple9 changes the fog preset; N2).
- `--rt on/off`: `particles-fog` is `--rt on` (FOG-1's arguments); `particles-fog@rt-off` (`--rt off --shadows off --lighting legacy`, the
  other FOG-1 arguments unchanged; accepted: fog makes the lighting path exist for `--debug-lighting` and the oracle): PAR-6 with that run's
  own export.
- reconstruction: native gated. MetalFX temporal on the unlit path (N10): `particles-soft@temporal` (`--post --upscaler temporal`, no
  lighting option, accepted, `src/core/launch_options.cpp:1360`): clean run, PAR-7's metric holds against the reference with the
  snapshot's jitter (the copy and the raster share the frame's jitter). `particles-fog` under the temporal upscaler: N/A — `--fog on` is a
  lighting option and the launcher refuses the combination (`src/core/launch_options.cpp:1332-1333,1360`). MetalFX denoised: N/A —
  excluded (B3).
- fog / atmosphere / clouds: `particles-fog` (fog); with `--atmosphere on` alone: no aerial perspective on particles (declared, G4), image
  published; with `--clouds on`, camera below the layer: clean, published.
- mirrored instances: N/A — particles are not instances.
- runtime activation: `particles-soft-late` (the soft emitter created at frame 60, `--warmup 64 --frames 56`): one graph compile, the copy
  appears (consumer bit), no particle step and no particle draw before the copy is present (held frames counted), the pool compared with
  the CLI by step index (R13), `gpu_allocations == 0`.
- partial render: N/A — no geometry added.
- async-compute and graph-transients: `particles-soft` with each flag: 0 px.
- scenes without the feature: no soft emitter → no consumer bit (the copy absent unless another consumer sets one); fog off → no fog
  binding; the fixtures of 33a / 35a: 0 ULP before / after.

Reference: `tools/f16_particles_reference.py --fog DIR` (the prefix computed by ticket 17's closed form from the exported buffers at each
particle centre) and `--soft` (analytic floor depth along each pixel-centre ray); deterministic (noise 0; backgrounds = the engine's
`--particles off` captures of the same frame and seed). Modelled approximations: fog at the particle centre (one value per particle), no
aerial perspective, the soft fade against the opaque depth (decision 08). Independent validation: unit tests of the tool — with zero
extinction the fogged colour equals the unfogged; the soft factor is 0 at the floor plane and 1 at `softDistance` above it; the
`fog-at-opaque` control with the backdrop at the particle depth equals the plain evaluation.

Gates (frozen, decision 12, verbatim; directive R3):
- [ ] PAR-6 fog on particles — reference: the closed form from the exported fog buffers at the particle centres (FOG-1's method); metric:
      `e` over covered pixels minus a 1-pixel band and the depth-tie band; threshold: p99 <= 1 % (FOG-1's) — negative control: fog applied
      at the opaque depth instead of the particle's (`--control fog-at-opaque`, must exceed the bound). Key `particles-fog` (and
      `@apple9`, `@rt-off` with their own exports).
- [ ] PAR-7 soft fade — reference: the analytic scene depth of the fixture's planes; metric: PAR-4's (`e` over covered pixels minus a
      1-pixel band and the depth-tie band); threshold: p99 <= 1 % (PAR-4's) — negative control: soft fade off (`--control soft-off`, must
      exceed the bound). Key `particles-soft` (and `@overflow`, `@temporal`).
Ticket acceptance:
- [ ] control discrimination computed before any engine measurement (decision 12: a fixture whose control passes is redesigned, never the
      threshold): PAR-6 — at the particle centres `T(0, 6 m) = 0.942` vs `T(0, 36 m) = 0.698` (σ = 0.01 /m): the `fog-at-opaque` row
      changes by `a·C·0.244` plus the in-scatter difference; the tool prints the control's p99 from the first `--particles off` export (the
      fog buffers do not depend on the particles); if it is not above 1 %, the backdrop moves farther before measurement. PAR-7 — the
      `soft-off` control changes `a` by a factor 1 − saturate(gap / 0.5) on most covered pixels; its p99 is printed the same way.
- [ ] the fixtures of 33a and 35a without fog or soft fade: 0 ULP against 35a's captures.
- [ ] additive emitter of `particles-fog`: its rows carry no in-scatter (the reference with the term added must differ on its pixels).
- [ ] two runs: captures byte-identical; `fallbackDraws == 0`; 0 validation messages on `particles-soft` and `particles-fog`;
      `archive_check`, `hitch_check`, `pipelines script` green.

Feasibility: PAR-6 — one prefix per particle evaluated by the same header the transparent fragments use (ticket 17), against the closed
form of the exported buffers: the remaining differences are float32 against double and the half-float row (2^-11), far below 1 %. PAR-7 —
the copy is the depth bit for bit (23b), the floor depth is analytic: float32 reconstruction (about 1e-7 relative at 6 m, i.e. below 1e-6
of the 0.5 m fade distance) and the half-float row. ROI: 12 particles of about 49–52 px radius; the 1-pixel rim band and the depth-tie band
remove well under 10 % (33a's bookkeeping printed per key; a void ROI redesigns the fixture).

Identity: fixtures without fog or soft fade: 0 ULP against 35a; scenes without emitters 0 px 8 bit; resolve module untouched.
Determinism: bit-reproducible with the same seeds, camera and timestep at the same step index (31a's rule, R13).
Cost: fog: 8 buffer reads per particle in the mesh stage, inside "raster + rows <= 1.5 ms" (decision 13); soft fade: one copy read per
fragment; the copy itself is 23b's row (<= 0.05 ms, <= 8 MiB at 1080p), present only with a soft emitter (the budget fixture has none).
Not measured here (no timing arm in this ticket, R18); ticket 45 owns the particle row. D2 band: not triggered (Sponza has no emitter).
Struct growth: none.
Commands (one GPU process at a time; the runner takes the GPU lock; `--pipeline-sync` everywhere except the late key; about 15 min GPU,
battery pacing `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure
python3 -I tools/test_f16_particles_reference.py
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-fog --only particles-soft --only particles-soft@overflow --only particles-soft@apple9 \
   --only particles-fog@apple9 --only particles-fog@rt-off --only particles-soft@temporal --only particles-soft-late \
   --only particles-soft@async --only particles-soft@transients --only particles-image-sparse --only particles-lit-sun \
   --out build/f16/t35b                                                                      # ~4 min
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
```
Timebox and fallback: 1 day. Soft fade: if the copy's cost is refused by the owner, soft particles are declared unavailable (`softDistance`
ignored, support table) rather than read from the Hi-Z, and PAR-7 stays red (reported partial). Fog: if ticket 17's header cannot be
evaluated in the mesh stage (bindings), the only alternative is a per-particle fog evaluation in 35a's lighting kernel, which needs two more
words per particle than `GPUParticleLit` (16 B, full) holds: the ticket then stops and goes back to ticket 02 for a layout change (no silent
fallback).
Out of this ticket: lighting (35a); aerial perspective on particles (declared); particles inside or above the cloud layer (declared); cost
closure (45); the particle clip with the `reseed` control (20b / decision 04).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus and `tools/f15_check.py` have no emitter: no binding, no descriptor of
theirs changes (0 px, 0 ms). `shaders/fog.metal` is edited by ticket 17, not here. Proof: the `visual_check` run, the fog and DDGI cases of
`tools/f13_f14_check.py` named by ticket 17, and the additions-only `jq` diff of the archive JSON.

## Proposed additions (for the planner)
- None. (PAR-6 and PAR-7 are decision-12 rows since round 1; their controls are reference-side, like PAR-4's `pool-order`, so no option
  value is needed from ticket 03.)

## Round 1 changes
Split of 35 (N16); B1 / A8 (no "Particle soft depth" pass, no `particle_depth_copy` kernel: reads 23b's copy, consumer bit
`SoftParticles`), M8 (fog and soft fade have no frozen id: PAR-6 / PAR-7 proposed, measured with discriminating controls, not gated by an
invented bound), m4 (17 and 23b in the header; N17: 01, 04), N10 (temporal only on the unlit soft fixture), N2 (forced Apple9 fog compared
with its own export).

## Round 2 changes
- Glass-particles review M1 / directive R3: PAR-6 (`particles-fog`, p99 <= 1 %, control fog at the opaque depth) and PAR-7
  (`particles-soft`, PAR-4's metric, p99 <= 1 %, control soft fade off) are gated runner keys with thresholds verbatim from decision 12;
  the round-1 "proposed" text is removed.
- Fixtures redesigned for discrimination before measurement: the fog backdrop moved to 36 m (control ΔT 0.244 at the particles), the soft
  rig seen from above (gap ≈ 1.05 × height, most covered pixels faded); control magnitudes printed before engine measurement.
- R19: `particles-fog@rt` (which contradicted FOG-1's `--rt on` arguments) becomes `particles-fog@rt-off` with `--lighting legacy`;
  every command checked against `src/core/launch_options.cpp` (:1341, :1342, :1360, :1371-1373, :1391).
- Directive R20: the copy's presence joins the readiness list while a soft emitter exists; a soft draw never runs without the copy.
- Directive R13: the late key compares by step index. Directive R18: no timing arm here; cost is 45's.
- Dependencies (R5): 02 and 31a added with reasons (slots, `softDistance`; readiness list); 35a, 17, 23b, 33a / 33b, 01, 04 kept.
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool) and / or 01b (baselines).
