# 35a: Particle lighting (PAR-5)
Roadmap: F16.3   Blocked by: 33b — the particle draw (`particle_mesh`) this ticket feeds; 33a — the reference it extends; 31a — pool,
module and `particle_resim_cli`; 31b — the dump; 02 — `GPUParticleLit` (16 B); 01, 04 — GPU lock, baselines, runner keys   Blocks: 35b, 45
Status: ready (round 1 corrected). Split of ticket 35 (directive N16): this part is the lighting and PAR-5; fog and soft fade are 35b.

Objective: a lit particle shows the sun (one lite shadow ray when RT is active, visibility 1 otherwise) and the DDGI field or the declared
environment, computed once per particle in compute by the owner's isotropic model and stored in its lit record; PAR-5 holds on a particle
sheet under a known sun and in a DDGI furnace; the unlit fixtures of ticket 33b stay at 0 ULP.

Declared model (owner E5, `decisions/00-owner-batch.md:77-81`; decision 08; spec approximation 11 — normative, the reference implements it):
- a particle is an isotropic scatterer (the froxel-fog model with anisotropy 0, `src/renderer/fog_gi.h:7-17`): `light = E_sun·V/(4π) +
  Lbar`, with `Lbar = (ΣE(±x, ±y, ±z))/(6π)` from six `giIrradiance` lookups at the particle centre with `currentAtlas = true`, as `fogGi`
  (`shaders/fog.metal:31-40`; `giIrradiance` needs a normal and returns 0 for a zero one, `shaders/gi_common.h:51-53`), or `Lbar` = the
  declared environment radiance (`GiEnvironment::skyRadiance`, `src/renderer/gi_lighting_epoch.h:7-12`; `GPUParticleParams::environment`,
  ticket 02) when GI is off.
- `E_sun` = colour × intensity of the directional light at `ShadowPasses::sunIndex()` (`src/platform/metal/shadow_passes.h:51`; without the
  module: the first `LIGHT_DIRECTIONAL` of the frame's lights), uploaded in `GPUParticleParams::sunDirection` / `sunIrradiance` (ticket 02).
  `V` = 1 lite any-hit shadow ray from the centre towards the sun when RT is active (origin unbiased: a volume point has no normal,
  `shaders/fog.metal:25-27`; `RtPayloadLite`, `shaders/rt_common.h:54-62,126`; mask `RT_MASK_SHADOW`); `V = 1` when RT is not active
  (declared: decision 06 gives particles no CSM path; support text, m10).
- shaded radiance `C = colour × (EMITTER_FLAG_LIT ? light : 1) + colour × emissiveStrength`; ticket 33a's `colour·a` becomes `C·a`.
  Particles receive no local-light DI (declared exclusion, decision 08).

Contracts touched:
- `shaders/particles.metal`: kernels `particle_light` and `particle_light_rt` (one thread per pool index, `>= alive` skipped, bounded loops
  6 × 8 probes; write `GPUParticleLit` of ticket 02: `light[3]` = the `light` above, radiance per unit albedo, and `sunVisibility` = `V`);
  the RT variant is `lighting::kernel("particle_light_rt", true, true)` (`src/platform/metal/lighting_dispatch.h:12-16`) and gets its TLAS
  and intersection table from an `RtConsumer` (`src/platform/metal/rt_consumer.cpp:13-48`), as the fog does
  (`src/platform/metal/atmosphere_passes.cpp:134`).
- `shaders/particles_raster.metal` (ticket 33b): `particle_mesh` reads the lit record of its particle (`StageMesh`) and forms `C`; the
  result travels as flat interpolants.
- `src/platform/metal/particle_passes.cpp`: lit-record buffer `capacity × 16` B through `context.memory()` (allocated with the pool);
  compute pass "Particle lighting" after "Particle order", present while a lit emitter exists: reads pool current, the frame lights,
  `rt.declareTraceReads(b)` when RT is active (`src/platform/metal/gi_passes.cpp:131`), DDGI states and both atlases from
  `GiPasses::readResources()` when GI is on (`gi_passes.cpp:186-189`; declaration pattern `reflection_passes.cpp:309-315`, dummies when off),
  all `StageDispatch`; writes "Particle lit records".
- Transparency pass (module of ticket 09a): reads lit records at `StageObject | StageMesh` (compute data read by the mesh stage: ordered at
  Object|Mesh, `src/renderer/meshlet_layout.h:34-36`).
- Pipelines: +2 Compute descriptors (`particle_light`, `particle_light_rt` with the linked `rt_alpha_lite`); the mesh descriptor of 33b is
  unchanged in state (same functions, new code), so its archive entry is re-harvested, not added: targeted update with `--function` for the
  two kernels and `tools/merge_pipeline_harvests.py` for the mesh entry; `archive_check`, `hitch_check`.
- Graph key: `particles_->version()` is bumped when lit presence, RT activity or GI availability changes (the precedent is `fogUsesRt`,
  `atmosphere_passes.cpp:244`); no new key member.
- Reference: `tools/f16_particles_reference.py` (33a) gains `--light sun|gi|unlit` (the analytic model from the snapshot lights, the
  fixture's blocker for `V`, and the furnace constant), and `lit-dump` (compares the read-back lit records with the model per particle).
- Consumers of the lit record: `particle_mesh` only.

Fixtures (`--scene procedural --bench 2 --material-scenario <name>`, 1280×720, fovY 60°, `--fixed-timestep`, static particles as in ticket
33a, `--warmup 0 --pipeline-sync`, capture and dumps at the last frame, `--lighting-seed 1`, `--debug-particles <frames>
--debug-particles-dump DIR`):
- `particles-lit-sun`: floor 20×20 m at y = 0, base colour 0.02 (dark, m13: so that the composite is dominated by the particles), roughness
  1; opaque blocker box 1.5×0.2×3 m at (−1, 2.5, 0); one directional light, direction normalize(0.2, −1, 0.1), colour 1, intensity 10;
  environment 0; emitter centre (0, 1, 0), BOX extent (2, 0, 1), rate 12 /s (24 particles at frame 119), radius 0.4 m, colour 0.9, opacity
  0.8, lit, seed 51; camera (0, 3.5, 5) → (0, 1, 0); `--rt on --shadows rt --lighting restir --gi off --reflections off --ao off
  --lighting-denoise custom`, 120 frames. Expected `C = 0.9·10/(4π) = 0.716` in the sun, 0 in the blocker's shadow.
- `particles-lit-gi` (the DDGI furnace): closed box 6×4×6 m (x, z in [−3, 3], y in [0, 4]), inner faces base colour 0, emitted radiance 2.0;
  no directional light; emitter centre (0, 2, 0), BOX extent (1.2, 0.8, 0), rate 3 /s (12 particles at frame 255), radius 0.3 m, colour 0.9,
  opacity 0.8, lit, seed 52; camera (0, 2, 2.5) → (0, 2, 0); `--rt on --shadows off --lighting restir --gi ddgi --gi-grid 8x4x8 --gi-rays 64
  --gi-probe-anchor 0,2,0 --gi-spacing 0.6` (m13: the probes span x, z in [−2.4, 1.8], y in [0.8, 2.6], at least 0.6 m inside every wall —
  the automatic grid would start 0.25 m outside the scene bounds, `src/platform/metal/gi_passes.cpp:75`, and classify its outer probes from
  the walls' back faces), 256 frames. Expected `Lbar = 2.0`, `C = 1.8`.

F16 path matrix:
- meshlet: the gated captures.
- indexed overflow: `particles-lit-sun` + `--debug-meshlets 1 --debug-meshlets-corrupt count`: lit dump byte-identical to the meshlet run.
- forced Apple9: `particles-lit-sun` and `particles-lit-gi` + `--force-family apple9` (the DDGI rays preset changes, `gi_passes.cpp:57`;
  the explicit grid is kept): PAR-5 evaluated against the model (a model comparison; N2: no comparison with the native run), `fallbackDraws
  == 0`.
- `--rt on/off`: `particles-lit-sun@rt-off` (`--rt off --shadows csm`): PAR-5 against the declared `V = 1` model.
- reconstruction: native gated. MetalFX temporal: N/A — the lit fixtures use lighting options and the launcher refuses the temporal upscaler
  with them (`src/core/launch_options.cpp:1332-1333,1360`; N10); unlit particles under the temporal upscaler are 33b's and 35b's runs.
  MetalFX denoised: N/A — excluded from F16 (B3).
- fog / atmosphere / clouds: `particles-lit-sun` + `--atmosphere on` (the sun is then the physical light inserted at
  `src/app/engine.cpp:1516-1520`; no aerial perspective on particles, declared): PAR-5 with the exported sun; one run with `--clouds on`,
  camera below the layer: clean, image published. Fog: ticket 35b.
- mirrored instances: N/A — particles are not instances.
- runtime activation: `particles-lit-sun-late` (a lit emitter created at frame 60, `--warmup 64 --frames 56`): one graph compile; the lit
  dump of the first frame with particles is finite and equals the model (no frame with unwritten records); `gpu_allocations == 0`.
- partial render: N/A — no geometry added to 33b's draw.
- async-compute and graph-transients: `particles-lit-sun` with each flag: 0 px.
- scenes without the feature: no lit emitter → no "Particle lighting" pass; the three unlit fixtures of 33a: 0 ULP before / after; scenes
  without emitters 0 px.

Reference: `tools/f16_particles_reference.py` (33a) with `--light`; deterministic (noise 0: one unjittered shadow ray per particle, tested
against the analytic blocker; the backgrounds are the engine's own `--particles off` captures of the same frame and seed). Modelled
approximations: the declared model above, lighting at the particle centre, hard shadow. Independent validation: unit tests of the tool — the
sun term of an unshadowed particle equals `E/(4π)`; a constant field `E = π·L` gives `Lbar = L`.

Gates (frozen, decision 12, verbatim):
- [ ] PAR-5 lighting — reference: a particle sheet under a known sun and a DDGI furnace, against the declared isotropic model (sun irradiance
      × visibility / 4π + mean of six axis irradiances / π); metric: mean of `e`; threshold: <= 5 % — negative control: lit record forced
      to the unlit colour (`--light unlit` in the reference; must exceed the bound: computed over covered pixels of the composite, about
      16 % on the sun fixture's lit particles with the dark floor and far above 100 % on the shadowed ones, about 13 % on the furnace).
      Evaluated on `particles-lit-sun` (ROI: covered pixels minus the 1-pixel rim band and minus particles whose centre is within 0.05 m of
      the blocker's shadow edge; ROI >= 90 % or void) and on `particles-lit-gi` (ROI: covered pixels minus the rim band).
Ticket acceptance:
- [ ] `particles-image-sparse`, `-dense`, `particles-budget`: captures 0 ULP against ticket 33b's.
- [ ] lit dump (`lit-dump`, CPU): every record finite; shadowed particles of the sun fixture have `light == 0` exactly, lit ones `E/(4π)`
      within 1e-6 relative; furnace records within 5 % of `Lbar = 2.0` (reported per particle).
- [ ] two runs: captures and lit dumps byte-identical; `fallbackDraws == 0`; 0 validation messages on `particles-lit-sun`;
      `archive_check`, `hitch_check`, `pipelines script` green.

Feasibility: the sun term is closed form and the ray is exact against the box (F16-S5: 0 of 518 400 lite rays disagreed with the CPU BVH),
so the sun fixture's error is the PAR-4 raster error (<= 1 %). The furnace is a constant field: constant radiance `L` gives `E = πL` in every
direction, any probe weighting of `giIrradiance` returns it, and `ΣE/(6π) = L` (`fog_gi.h:10`); the remaining error is DDGI convergence after
256 frames and the octahedral filtering, the sources LIT-3 bounds at 5 %, here further diluted by the composite (a particle covers at most
80 % of a pixel). The probes keep 0.6 m from the walls (explicit anchor and spacing) and `currentAtlas = true` avoids `p.reset`.

Identity: fixtures without lit emitters: 0 ULP against 33b; scenes without emitters 0 px 8 bit; resolve module untouched.
Determinism: bit-reproducible with the same seeds, camera and timestep (under `--pipeline-sync`).
Cost: lighting at 65 536 lit particles: 65 536 rays + 6.3 M atlas samples, estimate 0.05–0.15 ms — the last share of the frozen
"simulation + ordering + lighting <= 0.8 ms" (decision 13; the sum of 31a + 32 + 34 + 35a is the number compared with the budget, on
`particles-budget` with the lit flag and the D2 lighting options, in the band tool's rotation). Memory: +1.0 MiB lit records at 65 536.
D2 band: not triggered. Struct growth: none (layouts of ticket 02).
Commands (GPU lock `python3 tools/gpu_lock.py`, one process at a time, `--pipeline-sync` everywhere; about 25 min GPU, battery pacing):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure
python3 -I tools/test_f16_particles_reference.py
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-lit-sun --only particles-lit-gi --only particles-lit-sun@overflow --only particles-lit-sun@apple9 \
   --only particles-lit-gi@apple9 --only particles-lit-sun@rt-off --only particles-lit-sun@atmosphere \
   --only particles-lit-sun-late --only particles-lit-sun@async --only particles-lit-sun@transients \
   --only particles-image-sparse --only particles-image-dense --out build/f16/t35a                 # ~5 min
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
```
plus the `particles-budget` on / off pair with `--rt on --shadows rt --lighting restir --gi ddgi` in the band tool's rotation.
Timebox and fallback: 1 day. If the furnace misses 5 % because of the probe field, the ticket is partial with the measured table (no
threshold change).
Out of this ticket: fog and soft fade (35b); local-light DI, shadows cast by particles, particles in reflections or GI (declared exclusions,
decision 08); CSM visibility for particles (declared `V = 1`); aerial perspective; cost closure (45).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus and `tools/f15_check.py` have no emitter: no pass, no binding, no
descriptor of theirs changes (0 px, 0 ms). Proof: the `visual_check` run, `tools/f15_check.py --run --expect green --only base-grid-sun
--only specular-grid-env`, and the additions-only `jq` diff of the archive JSON.

## Proposed additions (for the planner)
- Ticket 03 (m10): the `particles` support entry gains `isotropic_lighting_no_normal` (spec approximation 11),
  `sun_visibility_1_without_rt`, `additive_particles_no_in_scattering` (35b), `additive_particles_do_not_raise_reactive` (N10).

## Round 1 changes
Split of 35 (N16); M8 (PAR-5 copied verbatim: "a particle sheet under a known sun and a DDGI furnace"; the owner-confirmation request
removed, E5 fixed the model), m13 (furnace grid anchored and inset 0.6 m with `--gi-probe-anchor` / `--gi-spacing`; dark floor and control
magnitudes computed on the composite), m10 (support ids routed to 03), m11 (late key warmed up), N2 (forced Apple9 compared with the model),
N10 (no temporal run with lighting), N17 (01, 02, 04, 31b in the header).
