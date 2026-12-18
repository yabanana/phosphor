# 35b: Particle fog, soft fade and the particle clip (PAR-6, PAR-7, decision 04 particle clip)
Roadmap: F16.3   Blocked by: 35a — the lit `C` this ticket fogs, and the same `particle_mesh` / `particle_fs` and reference tool it edits
after 35a; 17 — the shared fog lookup header `shaders/fog_lookup.h`, the fog-buffer accessor, `--export-fog DIR` behaviour and the FOG-1
argument set; 23b — the opaque depth copy (sole owner, A8) the soft fade reads, its consumer mask and its presence; 33a / 33b — the
reference and the particle draw; 31a — the readiness list; 02 — `GPUEmitter::softDistance` and the Transparency slots `TF_FOG_PARAMS`,
`TF_FOG_INTEGRATED`, `TF_FOG_CELLS` (23–25), `TF_TEX_OPAQUE_DEPTH` (texture 8) and `PARTICLE_CORRUPT_RESEED` = 5 (`GPUParticleParams::corrupt`,
offset 172); 03 — the option value `--debug-particles-corrupt reseed` (index 5, first user 35b) and the `particles` support id
`additive_particles_add_no_in_scatter`; 01a — GPU lock, band tool; 01b — baselines; 04 — runner keys and `tools/f16_clip_check.py` (the clip
tool, its converged-control judge and its registry, to which this ticket adds the group `particles`, directive N4)   Blocks: 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: fefca4f9, 35b1 e9b241ef; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): PAR-6 3/3 (1/1), PAR-7 3/3 (1/1), `clip-particles-light` met (controls stale-clip and reseed fail), 14/14 keys; 18.35b1.c1-c3, 18.35b.e1 / e2, 22.35b.f1 / f2 and 6.35b.g PASS; key `particles-soft-late@async-compile` excluded from row 18 (late / async-compile tool-rule defect, no verdict); PARTIAL: `particles-soft-late@async-compile` has no verdict on the final binary. Planning status before writing: ready (round 3 corrected). Split of ticket 35 (directive N16). PAR-6 and PAR-7 are frozen gates of decision 12 (round 1, N27;
directive R3): gated here, runner keys, thresholds verbatim. Directive S11: this ticket owns decision 04's particle clip (an emitter under a
moving light) and implements its `reseed` control; about one agent-day: the shader edits are two formulas and one switch, the clip is one
group of the existing tool (most of the time is GPU time).

Orchestrator note (2026-11-26, brief 33a reviewed; binding): the rim band of PAR-6 / PAR-7 is the crossed-pixel band of brief 33a's R7 ("the pixels whose square a drawn particle's rim circle crosses"), not |d - R| <= 1.

Objective: with fog on, a particle carries the fog of its own distance, evaluated once per particle in the mesh stage (decision 05); with a
soft-fade distance its opacity fades against the opaque depth copy; PAR-6 and PAR-7 hold against their references with failing controls;
the particle clip of decision 04 item 5 (`clip-particles-light`, lit emitter under a moving light, native) passes the F13.6 thresholds
against its converged control while the `reseed` control fails them; the fixtures of tickets 33b and 35a without fog or soft fade stay at
0 ULP.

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
- `reseed` control (directive S11; decision 04 item 5: "a particle seed re-randomised every frame (flicker must exceed)"; option value of
  03, index 02's `PARTICLE_CORRUPT_RESEED` = 5, written to `GPUParticleParams::corrupt`, offset 172, every frame while the switch is set):
  `particle_mesh` replaces the centre it draws by `particleSpawnPosition(emitter, seed_e ^ GPUParticleParams::frameIndex, birthIndex)`
  (ticket 30's rule-4 position sampled with a seed re-randomised every frame; `particleSpawnPosition` is added to ticket 30's
  `src/renderer/particle_math.h` by extracting the position part of `particleSpawn` — the same operations in the same order, called by
  `particleSpawn`, so 30's doctests and PAR-1 re-run unchanged prove the extraction; `frameIndex` at offset 184; the emitter record is already bound
  at buffer 10 of the particle draw, 33b); everything else of the particle (age, colour, size, lit record) is unchanged. The pool and the
  simulation are not touched, so PAR-1 and every dump are unaffected; the switch is a run-time branch on a parameter word (no function
  constant, no new descriptor) and is refused with `--particles off` (03's row). Doctest: `particleSpawnPosition` with seed `s` equals the
  rule-4 spawn position of `particleSpawn` (shared header `particle_math.h`, no new arithmetic).
- Clip (directive S11, decision 04 item 5 "an emitter under a moving light"): `tools/f16_clip_check.py` (ticket 04) gains the group
  `particles` — the candidate clip `clip-particles-light`, its negative control `clip-particles-light/reseed=1`, and the control seeds
  (`--group control --control-seeds N`, the judge and A / B self-test of 20b's group: one third of each gate, else exit 5 "control not
  converged"); metrics `tools/temporal_light_metrics.py`, thresholds imported from `tools/f13_f14_check.py:28-29` by the tool, never copied.
  No other edit of the tool. The bench rig rotates its directional light through mutable ECS access every frame (the light set is
  re-extracted each frame, `src/app/engine.cpp:1515`).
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
- `clip-particles-light` (the particle clip of decision 04, native lit path; `tools/f16_clip_check.py` group `particles`): ticket 35a's
  `particles-lit-sun` scene (floor 20×20 m base 0.02 roughness 1, opaque blocker box 1.5×0.2×3 m at (−1, 2.5, 0), declared environment 0,
  camera (0, 3.5, 5) → (0, 1, 0), fovY 60°, 1280×720) with its lit alpha emitter (centre (0, 1, 0), BOX extent (2, 0, 1), rate 12 /s,
  static particles, radius 0.4 m, colour 0.9, opacity 0.8, lit, seed 51) plus one unlit ADDITIVE emitter (centre (1.2, 1.6, 0.5), BOX extent
  (0.4, 0.2, 0), rate 3 /s, static, radius 0.25 m, colour (0.6, 0.8, 1.0), opacity 0.5, seed 53: additive rows in the clip, review 33b's
  proposal), `--particle-capacity 30`: the births per step are `floor(n / 5)` (lit, 12 /s at 1/60 s) and `floor(n / 20)` (additive, 3 /s),
  whose sum stays <= 30 up to step 120 and equals 30 there (24 + 6), so the pool is full at step 120 and every later birth is dropped and
  counted (ticket 30 rule 3): the particle set is fixed for the whole clip window without any emitter script; the moving light: one directional light, colour 1, intensity
  10, direction `normalize(0.2 + 0.6 · sin(2π · (n − 120) / 240), −1, 0.1)` at step `n` (the bench sets it from `setSimulationStep`,
  31a), which sweeps the blocker's shadow across the sheet (shadow edge displacement about 1.5 · 0.6 = 0.9 m at the sheet height);
  `--fixed-timestep`, frames 120…359 recorded (240 frames, `--warmup 0`, the first 120 frames build the pool); flags `--rt on --shadows rt
  --lighting restir --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native` (35a's sun-fixture set:
  `--lighting restir` and `--shadows rt` need `--rt on`, `src/core/launch_options.cpp:1371-1373`; environment 0, so `:1391` does not
  apply); candidate `--lighting-seed 1`; control: per-frame mean of N seeds 1000 + k with the A / B self-test. ROIs declared before any run:
  the projections of the 30 particle discs (static: one ROI for the whole clip) minus a 2-pixel band, split into "lit sheet" and "additive".

F16 path matrix:
- meshlet: the gated captures.
- indexed overflow: `particles-soft` + `--debug-meshlets 1 --debug-meshlets-corrupt count`: PAR-7 holds with the reference fed with that
  run's background (the copy contains the fallback's depth).
- forced Apple9: `particles-soft` + `--force-family apple9`: 0 px against native (unlit, no preset-dependent pass, N2); `particles-fog` +
  `--force-family apple9`: PAR-6 against its reference with the Apple9 run's own exported fog buffers (Apple9 changes the fog preset; N2).
- `--rt on/off`: `particles-fog` is `--rt on` (FOG-1's arguments); `particles-fog@rt-off` (`--rt off --shadows off --lighting legacy`, the
  other FOG-1 arguments unchanged; accepted: fog makes the lighting path exist for `--debug-lighting` and the oracle): PAR-6 with that run's
  own export.
- reconstruction: native gated, and the particle clip `clip-particles-light` (native: decision 04 item 2, no history after the composite,
  the clip proves it under a moving light). MetalFX temporal on the unlit path (N10): `particles-soft@temporal` (`--post --upscaler temporal`, no
  lighting option, accepted, `src/core/launch_options.cpp:1360`): clean run, PAR-7's metric holds against the reference with the
  snapshot's jitter (the copy and the raster share the frame's jitter). `particles-fog` under the temporal upscaler: N/A — `--fog on` is a
  lighting option and the launcher refuses the combination (`src/core/launch_options.cpp:1332-1333,1360`). MetalFX denoised: N/A —
  excluded (B3).
- fog / atmosphere / clouds: `particles-fog` (fog); with `--atmosphere on` alone: no aerial perspective on particles (declared, G4), image
  published; with `--clouds on`, camera below the layer: clean, published. The particle clip runs without media (decision 04 names none).
- mirrored instances: N/A — particles are not instances.
- runtime activation: `particles-soft-late` (the soft emitter created at frame 60, `--warmup 64 --frames 56`): one graph compile, the copy
  appears (consumer bit), no particle step and no particle draw before the copy is present (held frames counted), the pool compared with
  the CLI by step index (R13), `gpu_allocations == 0`.
- partial render: N/A — no geometry added.
- async-compute and graph-transients: `particles-soft` with each flag: 0 px.
- scenes without the feature: no soft emitter → no consumer bit (the copy absent unless another consumer sets one); fog off → no fog
  binding; the fixtures of 33a / 35a: 0 ULP before / after (the `reseed` branch is dead without the switch); scenes without emitters, on the
  visibility path (directive S9): the Sponza D2 command, `tools/f15_check.py --run --expect green --only base-grid-sun --only
  specular-grid-env` and `tools/f13_f14_check.py --run --only fog-slicing --only fog-homogeneous-oracle`: no particle pass, no copy, 0 px
  against 01b.
- `--transparency off` (review m10; rule of 31a, to be stated by 03): no particle module is constructed, so no soft emitter sets the
  `SoftParticles` bit and no copy is requested; `particles.reason == "transparency off"` (03); `particles-soft --transparency off`
  runs without a validation message and equals its `--particles off` background (0 ULP).

Reference: `tools/f16_particles_reference.py --fog DIR` (the prefix computed by ticket 17's closed form from the exported buffers at each
particle centre) and `--soft` (analytic floor depth along each pixel-centre ray); deterministic (noise 0; backgrounds = the engine's
`--particles off` captures of the same frame and seed). Modelled approximations: fog at the particle centre (one value per particle), no
aerial perspective, the soft fade against the opaque depth (decision 08). Independent validation: unit tests of the tool — with zero
extinction the fogged colour equals the unfogged; the soft factor is 0 at the floor plane and 1 at `softDistance` above it; the
`fog-at-opaque` control with the backdrop at the particle depth equals the plain evaluation.

Gates (frozen, decision 12, verbatim; directive R3):
- [x] PAR-6 fog on particles — reference: the closed form from the exported fog buffers at the particle centres (FOG-1's method); metric:
      `e` over covered pixels minus a 1-pixel band and the depth-tie band; threshold: p99 <= 1 % (FOG-1's) — negative control: fog applied
      at the opaque depth instead of the particle's (`--control fog-at-opaque`, must exceed the bound). Key `particles-fog` (and
      `@apple9`, `@rt-off` with their own exports).
- [x] PAR-7 soft fade — reference: the analytic scene depth of the fixture's planes; metric: PAR-4's (`e` over covered pixels minus a
      1-pixel band and the depth-tie band); threshold: p99 <= 1 % (PAR-4's) — negative control: soft fade off (`--control soft-off`, must
      exceed the bound). Key `particles-soft` (and `@overflow`, `@temporal`).
- [x] Particle clip (decision 04 item 5; decision 12 "Temporal", F13.6 thresholds unchanged, imported from `tools/f13_f14_check.py:28-29`)
      — `clip-particles-light`, per ROI ("lit sheet", "additive"): linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02,
      ghost fraction <= 0.25, recovery <= 4 frames, against the converged control of the same configuration — negative control (decision
      04): a particle seed re-randomised every frame (`--debug-particles-corrupt reseed`, `clip-particles-light/reseed=1`); expected: every
      disc jumps to a new position inside its emitter box every frame (box 4 × 2 m for discs of 0.4 m radius), so most ROI pixels toggle
      between the floor (radiance about 0.06) and a lit disc (`C·a` up to 0.57) from frame to frame: residual flicker mean of order 0.1 or
      more, must exceed 0.02 (the flicker bound).
Ticket acceptance:
- [x] control discrimination computed before any engine measurement (decision 12: a fixture whose control passes is redesigned, never the
      threshold): PAR-6 — at the particle centres `T(0, 6 m) = 0.942` vs `T(0, 36 m) = 0.698` (σ = 0.01 /m): the `fog-at-opaque` row
      changes by `a·C·0.244` plus the in-scatter difference; the tool prints the control's p99 from the first `--particles off` export (the
      fog buffers do not depend on the particles); if it is not above 1 %, the backdrop moves farther before measurement. PAR-7 — the
      `soft-off` control changes `a` by a factor 1 − saturate(gap / 0.5) on most covered pixels; its p99 is printed the same way.
- [x] the fixtures of 33a and 35a without fog or soft fade: 0 ULP against 35a's captures.
- [x] additive emitter of `particles-fog`: its rows carry no in-scatter (the reference with the term added must differ on its pixels).
- [ ] two runs: captures byte-identical; `fallbackDraws == 0`; 0 validation messages on `particles-soft` and `particles-fog`;
      `archive_check`, `hitch_check`, `pipelines script` green. — open at the final battery (attempt 6): no two-run byte-identity step for the `particles-fog` / `particles-soft` captures (18.R re-captures `particles-image-sparse` only)
- [x] `reseed`: with the switch, the pool dump of `particles-lit-sun` is byte-identical to the run without it (the switch acts only on the
      drawn centre) and the capture differs; the `particle_math.h` doctests of ticket 30 pass unchanged after the extraction of
      `particleSpawnPosition`.
- [x] clip control noise: the A / B self-test of the control seeds passes (one third of each gate), else the seed count is raised before
      the candidate is judged (exit 5 otherwise).

Feasibility: particle clip — the particle term is a deterministic function of the frame (static centres, one unjittered shadow ray per
particle, no history after the composite, decision 04 item 2), identical in the candidate and every control seed; inside a disc ROI the
candidate's error against the control is `(1 − a)` times the error of the stochastic opaque image behind it (the ReSTIR floor), which
passes F13.6 on the corpus (20b's argument). The moving shadow edge changes the lit record of a particle from one frame to the next by up to
`E/(4π)` = 0.8 — a real change, present in the control too, so it is not flicker against the control. What breaks it: a lit record lagging
one frame behind the light (the lighting pass reading the previous frame's sun word), which the clip would show as ghosting.
PAR-6 — one prefix per particle evaluated by the same header the transparent fragments use (ticket 17), against the closed
form of the exported buffers: the remaining differences are float32 against double and the half-float row (2^-11), far below 1 %. PAR-7 —
the copy is the depth bit for bit (23b), the floor depth is analytic: float32 reconstruction (about 1e-7 relative at 6 m, i.e. below 1e-6
of the 0.5 m fade distance) and the half-float row. ROI: 12 particles of about 49–52 px radius; the 1-pixel rim band and the depth-tie band
remove well under 10 % (33a's bookkeeping printed per key; a void ROI redesigns the fixture).

Identity: fixtures without fog or soft fade: 0 ULP against 35a; scenes without emitters 0 px 8 bit; resolve module untouched.
Determinism: bit-reproducible with the same seeds, camera and timestep at the same step index (31a's rule, R13).
Cost: fog: 8 buffer reads per particle in the mesh stage, inside "raster + rows <= 1.5 ms" (decision 13); soft fade: one copy read per
fragment; the copy itself is 23b's row (<= 0.05 ms, <= 8 MiB at 1080p), present only with a soft emitter (the budget fixture has none).
Not measured here (no timing arm in this ticket, R18); ticket 45 owns the particle row. D2 band: not triggered (Sponza has no emitter).
Struct growth: none. GPU time of the clip: control seeds 8 × 360 frames, candidate and control clip: about 25 min.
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
python3 -I tools/f16_clip_check.py --run --group control --control-seeds 8 --out build/f16-clip     # particles group seeds, ~18 min
python3 -I tools/f16_clip_check.py --run --group particles --out build/f16-clip                    # candidate + reseed, ~5 min
python3 -I tools/f16_clip_check.py --evaluate --out build/f16-clip                                 # CPU
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
```
(The clip tool takes the GPU lock itself; its command lines are checked against the launcher above, R19.)
Timebox and fallback: 1 day. Soft fade: if the copy's cost is refused by the owner, soft particles are declared unavailable (`softDistance`
ignored, support table) rather than read from the Hi-Z, and PAR-7 stays red (reported partial). Fog: if ticket 17's header cannot be
evaluated in the mesh stage (bindings), the only alternative is a per-particle fog evaluation in 35a's lighting kernel, which needs two more
words per particle than `GPUParticleLit` (16 B, full) holds: the ticket then stops and goes back to ticket 02 for a layout change (no silent
fallback).
Out of this ticket: lighting (35a); aerial perspective on particles (declared); particles inside or above the cloud layer (declared); cost
closure (45); the blended-pane clip (20b) and the raster-glass clip (26b); particles under MetalFX temporal in a clip (lit particles are
refused with the temporal upscaler, N10; unlit particles under a moving light would show no change).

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

## Round 3 changes
- Glass-particles review M2 / directive S11: this ticket owns decision 04's particle clip — group `particles` of `tools/f16_clip_check.py`
  with `clip-particles-light` (35a's sun scene, a lit and an additive emitter, a directional light swept by the rig, native lit flags,
  converged control, F13.6 thresholds imported) — and implements the `reseed` control (`--debug-particles-corrupt reseed`, 03 index 5,
  02's `PARTICLE_CORRUPT_RESEED`: the drawn centre re-sampled every frame from the rule-4 spawn position with `seed ^ frameIndex`), with
  its expected failing flicker. Out-of-scope line now agrees with 20b (blended pane only) and 26b (raster glass). 03 and the clip tool of
  04 added to "Blocked by"; Blocks gains 46 (row 20).
- Review m10: behaviour with `--transparency off` stated (no particle module, no copy request; 31a's rule).
- Review 33b proposal (additive emitter in the particle clip) applied here.
- Directive S9: absence checked on the visibility path.

## Round 4 changes (planner, targeted review)

- Round 4 m3: the clip ROIs are fixed rectangles for the whole clip (the metric accepts rectangles only, `tools/temporal_light_metrics.py:69-77`), computed by the plan step as the intersection of the emitter's projected bounds over the clip.

## Orchestrator note (2026-11-28)

`--volume-oracle` takes an output DIRECTORY, not a file (`src/core/launch_options.cpp:728`; `src/platform/metal/volume_diagnostics.cpp:142-143` creates it and writes `frame-%06d-view-%u.json` inside, one per `--debug-lighting` interval). The `oracle.json` form in this ticket is wrong; the brief reads `<folder>/oracle/frame-<F>-view-0.json` as 17b does (review of 17b, finding 1).

## Orchestrator note (2026-11-28, 35a correctness review — fold into 35b)

The 35b brief also fixes two low items of the 35a merge (review of d2832b13), since it edits the same lane:
1. `lightConsumer->prepare(slot, lightTraced)` runs in `prepareF16Particles` before `if(linearCapture_&&options_.captureLinearSignal>=6)pipelines_->waitAllFinal();` (`src/app/engine.cpp:1896-1897`); a reload generation committed by that drain leaves the slot's intersection function table built for the old `particle_light_rt` object. Move the per-slot prepare to the bind step (as `TransparencyPasses::prepareSunRay` in `bindFrame`) or re-prepare in `encodeLight` when the slot's pipeline differs from `pipelines.compute(lightTraced)`.
2. `prepareF16ParticleLighting(declaredEnvironment(...))` evaluates its argument every frame even without a particle module; compute the environment inside the lane after the lit check.
