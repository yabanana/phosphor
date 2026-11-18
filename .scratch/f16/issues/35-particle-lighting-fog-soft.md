# 35: Particle lighting, fog and soft particles (PAR-5)
Roadmap: F16.3   Blocked by: 33 — the particle draw and the raster reference this ticket extends; for the fog part also 17 — the shared fog lookup header, the fog-buffer accessor and export (the index lists only 33: finding F4)   Blocks: 45
Status: ready — not started. Three results in one ticket, more than one agent-day: proposed split 35a (lighting, PAR-5) / 35b (fog and soft fade, PAR-4 re-applied); kept in one file because only this file name was authorised.

Objective: a lit particle shows the sun (one lite shadow ray when RT is active) and the DDGI field or the declared
environment, computed once per particle in compute and stored in its lit record (PAR-5); with fog on it carries the
fog of its own distance, evaluated once per particle in the mesh stage; with a soft-fade distance its opacity fades
against the opaque depth. The fixtures of ticket 33 stay at 0 ULP.

Declared model (normative; decisions 06 and 08 name the inputs but no formula — finding F3; owner to confirm):
- a particle is an isotropic scatterer, the froxel-fog model with anisotropy 0 (`src/renderer/fog_gi.h:7-17`):
  `light = E_sun·V/(4π) + Lbar`, with `Lbar = (ΣE(±x, ±y, ±z))/(6π)` from six `giIrradiance` lookups at the
  particle centre with `currentAtlas = true`, as `fogGi` (`shaders/fog.metal:31-40`; `giIrradiance` needs a
  normal and returns 0 for a zero one, `shaders/gi_common.h:51-53`), or `Lbar = GiEnvironment::skyRadiance`
  (`src/renderer/gi_lighting_epoch.h:7-12`) when GI is off.
- `E_sun` = colour × intensity of the directional light at `ShadowPasses::sunIndex()`
  (`src/platform/metal/shadow_passes.h:51`; without the module: the first `LIGHT_DIRECTIONAL` of the frame's
  lights). `V` = 1 lite any-hit shadow ray from the centre towards the sun when RT is active (origin unbiased:
  a volume point has no normal, `fog.metal:25-27`; `RtPayloadLite`, `shaders/rt_common.h:54-62,126`; mask
  `RT_MASK_SHADOW`); `V = 1` when RT is not active (declared: decision 06 gives particles no CSM path).
- shaded radiance `C = colour × (EMITTER_FLAG_LIT ? light : 1) + colour × emissiveStrength`; ticket 33's
  `colour·a` becomes `C·a`.
- fog (decision 05), `(I, T)` = the four-column prefix at the particle centre's view depth: alpha particle row
  `(a·(C·T + I), 1 − a)`; additive particle row `(a·C·T, 1)` — an additive particle has no opacity, so the
  in-scatter term is dropped (decision 05 states the formula only for opacity; finding F12).
- soft fade (`GPUEmitter::softDistance > 0`): `a ← a × saturate((d_scene − d_fragment)/softDistance)`, view depths, `d_scene = near / z` from the
  opaque depth of the pixel (reverse-Z infinite projection).

Contracts touched:
- `shaders/particles.metal`: kernels `particle_light` and `particle_light_rt` (one thread per pool index, `>= alive` skipped,
  bounded loops 6 × 8 probes; write `GPUParticleLit` of ticket 02: `light[3]` = the `light` above, radiance per
  unit albedo, and `sunVisibility` = `V`); the RT variant is
  `lighting::kernel("particle_light_rt", true, true)` (`src/platform/metal/lighting_dispatch.h:12-16`) and gets
  its TLAS and intersection table from an `RtConsumer` (`src/platform/metal/rt_consumer.cpp:13-48`), as the fog
  does (`src/platform/metal/atmosphere_passes.cpp:134`). Kernel `particle_depth_copy` (soft fade).
- `shaders/particles_raster.metal`: `particle_mesh` reads the lit record and evaluates the fog lookup through the
  shared header that ticket 17 creates from `fogPrefix` and the four-column blend (`shaders/fog.metal:139-149,
  158-163`); the result travels as flat interpolants; `particle_fs` reads the depth copy.
- `src/platform/metal/particle_passes.cpp`: lit-record buffer `capacity × 16` B through `context.memory()`;
  compute pass "Particle lighting" after "Particle order", present while a lit emitter exists: reads pool
  current, the frame lights, `rt.declareTraceReads(b)` when RT is active (`gi_passes.cpp:131`), DDGI states and
  both atlases from `GiPasses::readResources()` when GI is on (`src/platform/metal/gi_passes.cpp:186-189`;
  declaration pattern `reflection_passes.cpp:309-315`, dummies when off), all `StageDispatch`; writes "Particle
  lit records". Compute pass "Particle soft depth", present while an emitter has a soft distance: reads the
  final scene depth (`visibility_renderer.h:110`) at Dispatch, writes the graph transient "Opaque depth copy"
  (R32Float, size of the scene depth).
- Transparency pass (module of ticket 09): reads lit records at `StageObject | StageMesh`; the fog parameter
  block, the integrated and the filtered froxel buffers at `StageMesh` (today bound only to fog kernels and not
  exposed: `AtmospherePasses::ReadResources`, `src/platform/metal/atmosphere_passes.h:14-21`; the accessor is
  ticket 17's); "Opaque depth copy" at `StageFragment` (compute → fragment read: queue barrier Dispatch →
  Fragment, `src/rendergraph/barrier_plan.h:52,74-76`). The depth copy is a texture, never the attachment
  (the pass keeps the scene depth as its depth attachment). Not the final Hi-Z level 0 of `spec.md:288-289`:
  that is a 2×2 farthest reduction at half resolution, absent without two-phase culling and stale in an
  indexed-overflow frame (finding F1; code in ticket 34).
- pipelines: +3 Compute descriptors (`particle_light`, `particle_light_rt` with the linked `rt_alpha_lite`,
  `particle_depth_copy`); the mesh descriptor of 33 is unchanged in state (same functions, new code), so its
  archive entry is re-harvested, not added: targeted update with `--function` for the three kernels and
  `tools/merge_pipeline_harvests.py` for the mesh entry; `archive_check`, `hitch_check`.
- graph key: `particles_->version()` is bumped when lit presence, soft presence, RT activity or GI availability
  changes (the precedent is `fogUsesRt`, `atmosphere_passes.cpp:244`); no new key member.
- reference: `tools/f16_particles_reference.py` gains `--light sun|gi|unlit` (analytic model from the snapshot
  lights and scene), `--fog DIR` (prefix from the exported fog buffers, at particle centres), `--soft`
  (analytic scene depth of the fixture's planes). Bench and runner keys below.
- consumers of the lit record: `particle_mesh` only.

F16 path matrix:
- meshlet: the gated captures.
- indexed overflow: `particles-lit-sun` and `particles-soft` with `--debug-meshlets 1 --debug-meshlets-corrupt
  count`: lit dump byte-identical; PAR-4 passes on the soft run (the depth copy contains the fallback's depth).
- forced Apple9: `particles-lit-sun` and `particles-lit-gi` with `--force-family apple9` (reduced probe grid,
  `gi_passes.cpp:57`): PAR-5 evaluated, `fallbackDraws == 0`.
- `--rt on/off`: `particles-lit-sun` with `--rt off --shadows csm`: PAR-5 against the declared `V = 1` model.
- reconstruction: native gated. MetalFX temporal: N/A for lit fixtures — the temporal upscaler is refused with
  lighting (`post_processor.cpp:83-84`); `particles-soft` (unlit) with `--upscaler temporal`: clean run,
  depth copy and raster share the frame's jitter. MetalFX denoised: N/A — ticket 21.
- fog / atmosphere / clouds: `particles-fog` gated; `particles-lit-sun` with `--atmosphere on` (the sun is then
  the physical light inserted at `src/app/engine.cpp:1516-1520`; no aerial perspective on particles, declared):
  PAR-5 with the exported sun; one run with `--clouds on`, camera below the layer: clean, image published.
- mirrored instances: N/A — particles are not instances.
- runtime activation: a lit emitter created at frame 60: one graph compile; the lit dump of the first frame
  with particles is finite and equals the model (no frame with unwritten records).
- partial render: N/A — no geometry added to ticket 33's draw.
- async-compute and graph-transients: `particles-lit-sun` with each flag: 0 px.
- scenes without the feature: no lit emitter → no "Particle lighting" pass; no soft emitter → no depth copy;
  fog off → no fog binding; the three ticket-33 fixtures 0 ULP before/after; scenes without emitters 0 px.

Fixtures (`--bench 2 --material-scenario <name>`, 1280×720, fovY 60°, `--fixed-timestep`, static particles as in
ticket 33, `--warmup 0`, capture and dumps at the last frame, `--lighting-seed 1`):
- `particles-lit-sun`: floor 20×20 m at y = 0, base colour 0.8, roughness 1; opaque blocker box 1.5×0.2×3 m at
  (−1, 2.5, 0); one directional light, direction normalize(0.2, −1, 0.1), colour 1, intensity 10; environment
  0; emitter centre (0, 1, 0), BOX extent (2, 0, 1), rate 12 /s (24 particles at frame 119), radius 0.4 m,
  colour 0.9, opacity 0.8, lit, seed 51; camera (0, 3.5, 5) → (0, 1, 0); `--rt on --shadows rt --lighting restir
  --gi off --reflections off --ao off --lighting-denoise custom`, 120 frames. Expected `C = 0.9·10/(4π) = 0.716`
  in the sun, 0 in the blocker's shadow.
- `particles-lit-gi`: closed box 6×4×6 m, inner faces base colour 0, emitted radiance 2.0; no directional light;
  emitter centre (0, 2, 0), BOX extent (1.2, 0.8, 0), rate 3 /s (12 particles at frame 255), radius 0.3 m, colour
  0.9, opacity 0.8, lit, seed 52; camera (0, 2, 2.5) → (0, 2, 0); `--rt on --shadows off --lighting restir --gi
  ddgi --gi-grid 8x4x8 --gi-rays 64`, 256 frames. Expected `Lbar = 2.0`, `C = 1.8`.
- `particles-fog`: `particles-image-sparse` (ticket 33) with the engine arguments of ticket 17's FOG-1 key
  (homogeneous fog, fog-buffer export).
- `particles-soft`: `particles-image-sparse` with an unlit floor 12×12 m at y = 0, emitter box centre (0, 0.3, 0),
  extent (2.5, 0.3, 1), `softDistance` 0.5 m (every disc intersects the floor).

Reference: `tools/f16_particles_reference.py` (ticket 33) with the options above; deterministic (noise 0: one
unjittered shadow ray per particle; the backgrounds are the engine's own `--particles off` captures of the same
frame and seed). Modelled approximations: the declared model above, lighting and fog at the particle centre,
hard shadow. Independent validation: unit tests of the tool — the sun term of an unshadowed particle equals
`E/(4π)`; a constant field `E = π·L` gives `Lbar = L`; with zero extinction the fogged colour equals the unfogged.

Gates (frozen, decision 12):
- [ ] PAR-5 lighting — reference: a particle sheet on a receiver of known irradiance; metric: mean of `e`;
      threshold: <= 5 %; negative control: lit record forced to the unlit colour (`--light unlit` in the
      reference; must exceed the bound: 26 % on the sun fixture, 50 % on the GI fixture). Evaluated on
      `particles-lit-sun` (ROI: covered pixels minus the 1-pixel rim band and minus particles whose centre is
      within 0.05 m of the blocker's shadow edge; ROI >= 90 % or void) and on `particles-lit-gi`.
- [ ] PAR-4 image (p99 <= 1 % over covered pixels minus a 1-pixel band; control `pool-order`) on
      `particles-fog` and `particles-soft`, the reference modelling fog and fade as declared (see Proposed
      additions: decision 12 does not name these two fixtures).
Ticket acceptance:
- [ ] `particles-image-sparse`, `-dense`, `particles-budget`: captures 0 ULP against ticket 33's.
- [ ] lit dump: every record finite; shadowed particles of the sun fixture have `light == 0` exactly, lit ones
      `E/(4π)` within 1e-6 relative (dump check, CPU).
- [ ] two runs: captures and lit dumps byte-identical; `gpu_allocations == 0`; `fallbackDraws == 0`; 0
      validation messages on `particles-lit-sun`; `archive_check`, `hitch_check`, `pipelines script` green.

Feasibility: the sun term is closed form and the ray is exact against the box (F16-S5: 0 of 518 400 lite rays
disagreed with the CPU BVH), so the sun fixture's error is the PAR-4 raster error (<= 1 %). The GI fixture is a
constant field: constant radiance `L` gives `E = πL` in every direction, any probe weighting of `giIrradiance`
returns it, and `ΣE/(6π) = L` (`fog_gi.h:10`); the remaining error is DDGI convergence after 256 frames and the
octahedral filtering, the same sources LIT-3 bounds at 5 %. What could break it: probes classified inactive next to the emissive walls (the grid keeps
0.5 m from them) or `p.reset` (hence `currentAtlas = true`).

Identity: fixtures without lit, fog or soft: 0 ULP against ticket 33; scenes without emitters 0 px 8 bit;
resolve module untouched. Determinism: bit-reproducible with the same seeds, camera and timestep.
Cost: lighting at 65 536 lit particles: 65 536 rays + 6.3 M atlas samples, estimate 0.05–0.15 ms — the last
share of the frozen "simulation + ordering + lighting <= 0.8 ms" (decision 13; the sum of 31 + 32 + 35 is the
number compared with the budget, on `particles-budget` with the lit flag and the D2 lighting options). Fog: 8
buffer reads per particle in the mesh stage, inside "raster + rows <= 1.5 ms". Soft fade: one full-screen copy,
estimate 0.03–0.06 ms and 7.9 MiB at 1920×1080, only with a soft emitter; the frozen 12 MiB budget fixture has
none (see Proposed additions). Memory: +1.0 MiB lit records. D2 band: not triggered. Struct growth: none.
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one process at a time, `--pipeline-sync` everywhere;
about 40 min GPU, battery above 40 %):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure
python3 -I tools/test_f16_particles_reference.py
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-lit-sun --only particles-lit-gi --only particles-fog --only particles-soft \
   --only particles-image-sparse --only particles-image-dense --out build/f16/t35      # ~12 captures, ~4 min
tools/visual_check.sh build build/reference
EXTRA_ARGS=--debug-async-compute tools/visual_check.sh build build/reference
EXTRA_ARGS=--debug-graph-transients tools/visual_check.sh build build/reference
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
```
plus the `particles-budget` on/off pair of ticket 32 with `--rt on --shadows rt --lighting restir --gi ddgi`.
Timebox and fallback: 2 days (1 + 1 if split). Lighting: if the GI fixture misses 5 % because of the probe
field, the ticket is partial with the measured table (no threshold change). Soft fade: if the copy's cost is
refused, soft particles are declared unavailable (`softDistance` ignored, support table) rather than read from
the Hi-Z.
Out of this ticket: local-light DI, shadows cast by particles, particles in reflections or GI (declared
exclusions, decision 08); CSM visibility for particles; aerial perspective; cost closure (45).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus and `tools/f15_check.py` have no emitter:
no pass, no binding, no descriptor of theirs changes (0 px, 0 ms). `shaders/fog.metal` is edited by ticket 17,
not here. Proof: the three `visual_check` runs, `tools/f15_check.py --run --expect green --only base-grid-sun
--only specular-grid-env`, the fog and DDGI cases of `tools/f13_f14_check.py` named by ticket 17, and the
additions-only `jq` diff of the archive JSON.

## Proposed additions (for the planner)
- Confirm the particle lighting model (isotropic, `E/(4π)` + order-0 DDGI radiance) or name another; PAR-5 is
  defined only once the model is.
- Fog and soft fade on particles have no gate id in decision 12; this ticket applies PAR-4 to them. Alternative:
  ids PAR-6 (fog, FOG-1's metric) and PAR-7 (soft fade).
- A memory and time budget for the opaque depth copy (not in decision 13), and one owner for it if ticket 28
  (liquids) needs the same texture in the fragment stage.
- Sun visibility of particles without RT (CSM lookup as `fogCsm`, `shaders/fog.metal:13-20`): not in decision 06.
