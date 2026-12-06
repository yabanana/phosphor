# 35a: Particle lighting (PAR-5)
Roadmap: F16.3   Blocked by: 33b — the particle draw (`particle_mesh`) this ticket feeds; 33a — the reference it extends; 31a — pool,
module, readiness list, `particles-budget` and `particle_resim_cli`; 31b — the dump; 02 — `GPUParticleLit` (16 B) and the
`GPUParticleParams` sun / environment words; 03 — the support ids of the `particles` entry this ticket verifies
(`lighting_isotropic_no_normal`, `sun_visibility_1_without_rt`, `no_local_light_di`; review m7); 01a — GPU lock, band tool; 01b —
baselines; 04 — runner keys   Blocks: 35b, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: d2832b13, 35a1 74e51cf9; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): PAR-5 not verified: its 4 judged keys (`particles-lit-sun@apple9`, `particles-lit-gi@apple9`, `particles-lit-sun@rt-off`, `particles-lit-sun@atmosphere`) are 0/4 met (void-ROI (b) precondition) and the base keys `particles-lit-sun` / `particles-lit-gi` are excluded as the owner's calibration item ("PAR-5: no passing gated active entry"); 5 of its 9 keys are met (including `particles-lit-sun-late`) and 22.35a.d1 / d2 PASS; PARTIAL: PAR-5 has no passing gated entry. Planning status before writing: ready (round 3 corrected). Split of ticket 35 (directive N16): this part is the lighting and PAR-5; fog, soft fade and the particle
clip are 35b.

Objective: a lit particle shows the sun (one lite shadow ray when RT is active, visibility 1 otherwise) and the DDGI field or the declared
environment, computed once per particle in compute by the owner's isotropic model and stored in its lit record; PAR-5 holds on a particle
sheet under a known sun and in an open DDGI furnace (directive S10); the unlit fixtures of ticket 33b stay at 0 ULP.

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
  compute pass "Particle lighting" after "Particle order", present while a lit emitter exists and 31a's `ready()` holds (directive R20: the
  served kernel, `particle_light` or `particle_light_rt`, joins 31a's readiness list while a lit emitter exists; a held frame keeps the
  last lit records): reads pool current, the frame lights,
  `rt.declareTraceReads(b)` when RT is active (`src/platform/metal/gi_passes.cpp:131`), DDGI states and both atlases from
  `GiPasses::readResources()` when GI is on (`gi_passes.cpp:186-189`; declaration pattern `reflection_passes.cpp:309-315`, dummies when off),
  all `StageDispatch`; writes "Particle lit records".
- Transparency pass (module of ticket 09a): reads lit records at `StageObject | StageMesh` (compute data read by the mesh stage: ordered at
  Object|Mesh, `src/renderer/meshlet_layout.h:34-36`).
- Pipelines: +2 Compute descriptors (`particle_light`, `particle_light_rt` with the linked `rt_alpha_lite`); the mesh descriptor of 33b is
  unchanged in state (same functions, new code), so its archive entry is re-harvested, not added: targeted update with `--function` for the
  two kernels and `tools/merge_pipeline_harvests.py` for the mesh entry; `archive_check`, `hitch_check`.
- Note (review m5): `giIrradiance` (`shaders/gi_common.h:51`) and the DDGI resources already exist for compute (`fogGi`,
  `shaders/fog.metal:31-40`); this ticket uses nothing of ticket 16 (DDGI on transparent FRAGMENTS), so 16 is not a dependency.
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
- `particles-lit-gi` (the OPEN DDGI furnace, directive S10, decision 12 PAR-5 row; replaces the round-2 closed emissive box, which failed
  by construction: the probe trace removes the first hit's emission before it writes the atlas, `shaders/ddgi.metal:57-59`, band rule
  `shaders/gi_common.h:93`, so emissive walls of albedo 0 give an atlas of 0, and part of the old sheet lay outside the grid, where
  `giIrradiance` returns 0, `shaders/gi_common.h:57-58`):
  - declared environment `L = 0.5` (material-scenario environment, `MaterialValidation::environmentRadiance`, through 04's hook): with GI
    on it is the escape radiance of every probe ray that misses (`giEscapeRadiance` returns `p.skyRadiance`, `shaders/gi_common.h:94-96`;
    `ddgi_trace` uses it on a miss, `shaders/ddgi.metal:36`; all-miss probes classify ACTIVE, `:81-90`) — the F15 constant-environment
    furnace precedent (`furnace-base`, `tools/f15_check.py:356-357`, radiance 1, albedo 1);
  - walls of albedo 1 WITHOUT emission: two opaque boxes 0.1 × 1.2 × 2.4 m (x, y, z), base colour 1, metallic 0, roughness 1, emission 0,
    centred at (−1.8, 1.8, 0) and (1.8, 1.8, 0) (a corridor open in ±y and ±z, so the environment reaches every point); no floor, no
    other geometry; no light (no directional light: `E_sun = 0`);
  - explicit probe grid (`gi_passes.cpp:77`: origin = anchor − (counts / 2) · spacing): `--gi-grid 8x4x8 --gi-probe-anchor 0.3,2.1,0.3
    --gi-spacing 0.6` → origin (−2.1, 0.9, −2.1), probes at x, z ∈ {−2.1, −1.5, …, 2.1}, y ∈ {0.9, 1.5, 2.1, 2.7}. Every wall face lies
    strictly inside the grid (wall x ∈ [−1.85, −1.75] and [1.75, 1.85], y ∈ [1.2, 2.4], z ∈ [−1.2, 1.2]; the face lookups biased by
    `normalBias` 0.02 m, `src/renderer/probe_grid.h:16`, stay inside), and no probe lies inside a wall (the walls sit 0.25 m from the probe
    columns x = ±1.5 and ±2.1);
  - emitter centre (0, 1.8, 0), BOX extent (0.9, 0.45, 0) → particle centres x ∈ [−0.9, 0.9], y ∈ [1.35, 2.25], z = 0, i.e. at least
    0.43 m inside the grid in y and 1.2 m in x, z; all six axis lookups (centre ± 0.02 m) are inside the grid; rate 3 /s (12 particles at
    frame 255), radius 0.3 m (62 px at 3 m), colour 0.9, opacity 0.8, lit, static (33a's rule), seed 52; the particles stay 0.25 m away from
    the walls (x + radius <= 1.2 < 1.75);
  - camera (0, 1.8, 3) → (0, 1.8, 0); `--rt on --shadows off --lighting restir --gi ddgi --gi-grid 8x4x8 --gi-rays 64 --gi-probe-anchor
    0.3,2.1,0.3 --gi-spacing 0.6 --reflections off --ao off --lighting-denoise custom` (directive R11 / R19: environment > 0 with
    `--reflections off` needs `--lighting-denoise custom`, `src/core/launch_options.cpp:1391`; GI needs `--rt on`, `:1371-1373`; GI volume
    controls need `--gi`, `:1397`), 256 frames. With the reflection module the no-geometry background shows `L` (`src/app/engine.cpp:1717`).
  - Expected (decision 12 model; constant environment `L` with albedo-1, non-emissive walls gives a converged field of radiance `L`
    everywhere, so every axis irradiance is `E = π·L`): `Lbar = ΣE/(6π) = L = 0.5`, `light = 0.5`, `C = 0.9 · 0.5 = 0.45`.

F16 path matrix:
- meshlet: the gated captures.
- indexed overflow: `particles-lit-sun@overflow` (04's runner switch `--variant overflow` = `--debug-meshlets 1 --debug-meshlets-corrupt
  count`, accepted exit 1 with the reason "overflow"; directive S5: the switch is 04's and particles are not meshlet instances, so no 13b
  edge): lit dump byte-identical to the meshlet run.
- forced Apple9: `particles-lit-sun` and `particles-lit-gi` + `--force-family apple9` (the DDGI rays preset changes, `gi_passes.cpp:57`;
  the explicit grid is kept): PAR-5 evaluated against the model (a model comparison; N2: no comparison with the native run), `fallbackDraws
  == 0`.
- `--rt on/off`: `particles-lit-sun@rt-off` (`--rt off --shadows csm --lighting legacy --gi off --reflections off --ao off
  --lighting-denoise custom`: `--lighting restir` would be refused without `--rt on`, `src/core/launch_options.cpp:1371-1373`, R19; the
  shadow module gives `sunIndex()`): PAR-5 against the declared `V = 1` model (the blocker's shadow is not seen by particles: declared).
- reconstruction: native gated. MetalFX temporal: N/A — the lit fixtures use lighting options and the launcher refuses the temporal upscaler
  with them (`src/core/launch_options.cpp:1332-1333,1360`; N10); unlit particles under the temporal upscaler are 33b's and 35b's runs.
  MetalFX denoised: N/A — excluded from F16 (B3).
- fog / atmosphere / clouds: `particles-lit-sun` + `--atmosphere on` (the sun is then the physical light inserted at
  `src/app/engine.cpp:1517-1522`, and the declared environment is the atmosphere's, `src/app/engine.cpp:96`; no aerial perspective on
  particles, declared): PAR-5 with the sun irradiance and environment read from the dump's `GPUParticleParams`; one run with `--clouds on`,
  camera below the layer: clean, image published. Fog: ticket 35b.
- mirrored instances: N/A — particles are not instances.
- runtime activation: `particles-lit-sun-late` (a lit emitter created at frame 60, `--warmup 64 --frames 56`, `--debug-particles 1`): one
  graph compile; the lit dump of the first frame with particles is finite and equals the model (no frame with unwritten records: the
  lighting kernel is in the readiness list, so a step never runs without it); the pool is compared with the CLI by step index (R13);
  `gpu_allocations == 0`.
- partial render: N/A — no geometry added to 33b's draw.
- async-compute and graph-transients: `particles-lit-sun` with each flag: 0 px.
- scenes without the feature: no lit emitter → no "Particle lighting" pass; the three unlit fixtures of 33a: 0 ULP before / after; scenes
  without emitters, on the visibility path (directive S9): the Sponza D2 command (decision 13, `--render-path visibility`),
  `tools/f15_check.py --run --expect green --only base-grid-sun --only specular-grid-env` and `tools/f13_f14_check.py --run --only
  fog-slicing --only fog-homogeneous-oracle`: no particle pass in `--dump-graph` / report `passes`, `particles.effective == false`, 0 px
  against 01b (`visual_check` stays the forward-path regression, not the absence proof).

Reference: `tools/f16_particles_reference.py` (33a) with `--light`; deterministic (noise 0: one unjittered shadow ray per particle, tested
against the analytic blocker; the backgrounds are the engine's own `--particles off` captures of the same frame and seed). Modelled
approximations: the declared model above, lighting at the particle centre, hard shadow; for the furnace, the model input is the declared
environment `L` (the converged field of an open albedo-1, emission-free furnace is `L` everywhere, decision 12 / S10: `E = π·L` on every
axis), so the reference needs no DDGI twin. Independent validation: unit tests of the tool — the sun term of an unshadowed particle equals
`E/(4π)`; a constant field `E = π·L` gives `Lbar = L`; with `E_sun = 0` (no directional light) the sun term is exactly 0.

Gates (frozen, decision 12, verbatim; review m13: evaluated twice, both must pass — a tightening, never a widening):
- [ ] PAR-5 lighting — reference: a particle sheet under a known sun and an open DDGI furnace (declared environment as escape radiance,
      walls of albedo 1 without emission, emitter inside the probe grid), against the declared isotropic model (sun irradiance × visibility
      / 4π + mean of six axis irradiances / π); metric: mean of `e`; threshold: <= 5 % — negative control: lit record forced to the unlit
      colour.
      (a) On the lit records (`lit-dump`, the evaluation that is not diluted by the composite, m13): `e` per particle on the luminance of
      `GPUParticleLit::light` against the model, floor `0.05 · mean` of the model over the fixture's particles (decision 12 common rule),
      mean over the particles (sun fixture: minus the particles whose centre is within 0.05 m of the shadow edge); control: `light`
      replaced by 1 (the unlit colour factor): 26 % on the sun fixture's lit particles (1 vs `E/(4π)` = 10/(4π) = 0.796; the round-2 text
      compared `C` = 0.716 instead of `light`), on the shadowed ones `|1 − 0| / (0.05 · mean model)` >= 25 (the mean model is at most
      0.796), 100 % on the furnace (1 vs 0.5) — must exceed 5 %.
      (b) On the composite: covered pixels of `particles-lit-sun` minus the 1-pixel rim band and minus particles whose centre is within
      0.05 m of the blocker's shadow edge (ROI >= 90 % or void) and of `particles-lit-gi` minus the rim band; control `--light unlit` in the
      reference: about 16 % on the sun fixture's lit particles with the dark floor, far above 100 % on the shadowed ones; on the furnace,
      over the open background `bg = L = 0.5`: engine `(1 − a)·0.5 + a·0.45`, control `(1 − a)·0.5 + a·0.9`, `e = 0.45·a / (0.5 − 0.05·a)`,
      78 % at a disc centre (a = 0.8) and about 24 % averaged over the disc (mean `a` = 0.8 · 1/3) — must exceed 5 %. — open at the final battery (attempt 6): PAR-5 unverified: 0/4 judged keys met (void-ROI (b) precondition), base keys `particles-lit-sun` / `-gi` excluded as the owner's calibration item
Ticket acceptance:
- [ ] `particles-image-sparse`, `-dense`, `particles-budget`: captures 0 ULP against ticket 33b's. — open at the final battery (attempt 6): step 35a.c2 is superseded: no 0 ULP comparison against 33b's captures on the final binary
- [ ] lit dump (`lit-dump`, CPU): every record finite; shadowed particles of the sun fixture have `light == 0` exactly, lit ones `E/(4π)`
      within 1e-6 relative; furnace records reported per particle (their mean is gate (a)) with `sunVisibility` irrelevant (`E_sun = 0`). — open at the final battery (attempt 6): PAR-5 unverified: no passing lit-dump key (`particles-lit-sun` excluded)
- [ ] furnace pre-check (before PAR-5 is read, reported, not a gate): the dump's `GPUParticleParams::environment` equals `L = 0.5` and
      `sunIrradiance == 0`; the reference asserts that every particle centre ± 0.02 m lies inside the grid and that no probe lies inside a
      wall (both from the fixture's numbers); the `hdr` capture of the two albedo-1 walls is published next to `L` (a Lambertian albedo-1
      wall in the converged field shows `L` plus its small dielectric specular term): a field visibly away from `L` is a fixture or GI defect,
      diagnosed before the ticket is declared partial (never a threshold change). — open at the final battery (attempt 6): PAR-5 unverified: furnace key `particles-lit-gi` excluded (void ROI, kept fraction 0.4699)
- [ ] two runs: captures and lit dumps byte-identical; `fallbackDraws == 0`; 0 validation messages on `particles-lit-sun`;
      `archive_check`, `hitch_check`, `pipelines script` green. — open at the final battery (attempt 6): PAR-5 unverified: no two-run byte-identity step for the lit captures and dumps; 22.35a.d1 is API layer only (RT rig)

Feasibility: the sun term is closed form and the ray is exact against the box (F16-S5: 0 of 518 400 lite rays disagreed with the CPU BVH),
so the sun fixture's error is the PAR-4 raster error (<= 1 %). The open furnace converges to a constant field by construction: a probe ray
that escapes returns `L` (`ddgi.metal:36`); a ray that hits an albedo-1 wall returns the wall's reflected radiance `albedo · E_wall / π`
from the previous atlas (`giSecondaryRadiance` returns `emissive + diffuse · E / π`, `shaders/gi_common.h:174-224`, with `diffuse = base · (1 − metallic)` = 1 for these walls, `:146`; no emission to remove, so the first-hit `L − Le` of
`ddgi.metal:57-59` changes nothing), which converges to `L` because the walls' own lookups lie inside the grid (no 0 from
`gi_common.h:57-58`); constant radiance gives `E = πL` on every axis, every probe weighting of `giIrradiance` (trilinear, wrap, Chebyshev
visibility, inactive probes skipped and renormalised, `:59-75`) returns it, and `ΣE/(6π) = L` (`fog_gi.h:10`). The particle lookups are
all inside the grid (fixture numbers). Remaining error: DDGI convergence after 256 frames (hysteresis 0.95, `probe_grid.h:16`: 0.95^256 ≈
2e-6 for a converged input; the wall bounce converges one feedback level per frame) and the DDGI near-wall bias of the walls' own lookups,
which only affects the directions that see a wall: the +x / −x axes of the outermost particles see a wall over about half their
hemisphere, so a 10 % short wall radiance costs about 5 % on one axis and below 2 % on `Lbar`; well under 5 %, further diluted in gate (b)
by the composite. `currentAtlas = true` avoids `p.reset`.

Identity: fixtures without lit emitters: 0 ULP against 33b; scenes without emitters 0 px 8 bit; resolve module untouched.
Determinism: bit-reproducible with the same seeds, camera and timestep (under `--pipeline-sync`).
Cost: lighting at 65 536 lit particles: 65 536 rays + 6.3 M atlas samples, estimate 0.05–0.15 ms — the last share of the frozen
"simulation + ordering + lighting <= 0.8 ms" (decision 13). Provisional measurement (R24): the "Particle lighting" `passes[]` p50 (and the
running sum with 31a, 32) in the `tools/f16_band.py` rotation with A = `particles-budget/bg=1` and B = `particles-budget/lit=1` (31a's rig
with `EMITTER_FLAG_LIT`, a bench variant added here), both arms with `--rt on --shadows rt --lighting restir --gi ddgi` (accepted: RT on,
non-legacy lighting, environment 0) and no debug flag (R18); the budget row is ticket 45's (row 8 on `cost-particles`). Memory: +1.0 MiB
lit records at 65 536.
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
plus `python3 -I tools/f16_band.py run --out build/f16-band/t35a --arm bg=<particles-budget/bg=1 timing arm> --arm
on=<particles-budget/lit=1 timing arm>` (both with the lighting options above; provisional, ~25 min, quiet machine, AC, display on).
Timebox and fallback: 1 day. If the furnace misses 5 %, the furnace pre-check above is read first: a fixture defect (a lookup outside the
grid, a probe inside a wall) is fixed before measurement; a measured DDGI field away from `L` with a correct fixture makes the ticket partial
with the measured table and the wall capture (no threshold change).
Out of this ticket: fog and soft fade (35b); local-light DI, shadows cast by particles, particles in reflections or GI (declared exclusions,
decision 08); CSM visibility for particles (declared `V = 1`); aerial perspective; cost closure (45).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus and `tools/f15_check.py` have no emitter: no pass, no binding, no
descriptor of theirs changes (0 px, 0 ms). Proof: the `visual_check` run, `tools/f15_check.py --run --expect green --only base-grid-sun
--only specular-grid-env`, and the additions-only `jq` diff of the archive JSON.

## Proposed additions (for the planner)
- None. (The round-1 support-id proposal is answered by ticket 03: `lighting_isotropic_no_normal`, `sun_visibility_1_without_rt`,
  `no_local_light_di` are this ticket's ids in 03's `particles` entry.)

## Round 1 changes
Split of 35 (N16); M8 (PAR-5 copied verbatim: "a particle sheet under a known sun and a DDGI furnace"; the owner-confirmation request
removed, E5 fixed the model), m13 (furnace grid anchored and inset 0.6 m with `--gi-probe-anchor` / `--gi-spacing`; dark floor and control
magnitudes computed on the composite), m10 (support ids routed to 03), m11 (late key warmed up), N2 (forced Apple9 compared with the model),
N10 (no temporal run with lighting), N17 (01, 02, 04, 31b in the header).

## Round 2 changes
- Glass-particles review m13: PAR-5 is evaluated on the lit records (undiluted) and on the composite; both must pass (tightening only),
  with control magnitudes computed for each.
- Glass-particles review m5 / decals-closure index edge 35a → 16: 35a uses `giIrradiance` in compute (existing), nothing of ticket 16; the
  index row must drop 16.
- R19: `particles-lit-sun@rt-off` now uses `--lighting legacy` (`--lighting restir` without `--rt on` is refused,
  `src/core/launch_options.cpp:1371-1373`); every other command re-checked.
- Directive R20: the lighting kernel joins 31a's readiness list; directive R13: the late key compares by step index.
- Directives R18, R24: provisional band rotation of `particles-budget/lit=1` against `/bg=1` without debug flags; the row is 45's.
- Stale support-id proposal replaced by 03's ids; atmosphere environment source cited (`engine.cpp:96`).
- Dependencies (R5): 33b, 33a, 31a, 31b, 02, 01, 04 with reasons; no 16.
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool) and / or 01b (baselines).

## Round 3 changes
- Glass-particles review B1 / directive S10: `particles-lit-gi` is now an OPEN DDGI furnace (declared environment 0.5 as escape radiance,
  two albedo-1 walls without emission, no light), with an explicit grid anchored at (0.3, 2.1, 0.3) so the walls and the whole emitter box
  (x ∈ [−0.9, 0.9], y ∈ [1.35, 2.25]) lie inside it and no probe lies inside a wall; `--lighting-denoise custom` added (R11 / R19:
  environment > 0 with reflections off, `launch_options.cpp:1391`); expected values (`Lbar = 0.5`, `C = 0.45`) and both control magnitudes
  recomputed; the gate text copies decision 12's updated PAR-5 row verbatim; feasibility argued from the escape and bounce rules
  (`ddgi.metal:36,57-59`, `gi_common.h:57-58,174-182`); a furnace pre-check precedes the partial fallback.
- Gate (a) control on the sun fixture corrected: `light` = 0.796 against 1 (26 %), not `C` = 0.716.
- Review m7: 03 added to "Blocked by" (the `particles` support ids this ticket verifies).
- Directive S5: the `@overflow` key uses 04's switch, no 13b edge. Directive S9: absence checked on the visibility path.

