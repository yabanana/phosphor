# 34: Depth collision (PAR-3)
Roadmap: F16.3   Blocked by: 31a — the update kernel, the "Particle step" pass, its readiness list and `particle_resim_cli`; 31b — the
pool dump and the check line this ticket extends; 30 — the step contract and the empty `PlaneCollider` hook of `ParticleResim`; 23b — the
opaque depth copy (sole owner, A8) this ticket reads, its consumer mask and its presence; 02 — `GPUParticleParams::inverseViewProjection`
(256 B, N13), `GPUEmitter::collisionThickness` / `restitution` and the resting-tolerance constant requested below; 03 — report field
`particles.collided_total`; 01a — GPU lock, band tool; 04 — runner keys   Blocks: 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 8, 2026-11-25: engine side 4967c6cf, runner side brief 34b merged later, ac7c9813; residues W5-R2, W8-R6, W8-R11): doctests, MSL syntax and CPU gates green; read-only review found no defect; no box is ticked — PAR-3 on the bounce rigs with its controls, the path matrix and the thread-group size of the depth kernel wait for the final battery. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): PAR-3 8/8 (2/2 controls `restitution-1` fail), 13/13 keys including `particles-bounce-offscreen` (control `onscreen` fails); 18.34b.c1 / c2 (every key a second time, dumps byte-identical) and 22.34b.f (API layer only: the lit rig runs `--rt on`) PASS, `particles-bounce-late` 0 allocations; key `particles-bounce-late@async-compile` excluded from row 18 (late / async-compile tool-rule defect, no verdict) and patched control 26.34.c (`rest-strict`) not run; PARTIAL: `particles-bounce-late@async-compile` has no verdict on the final binary. Planning status before writing: ready (round 3 corrected)

Orchestrator note (2026-11-25, brief 34, reviewed; binding): independent validation (a) below is WRONG as written ("returns to its start height within 1e-3 m after each bounce") and is replaced by: for restitution 1 and no drag the reference conserves Q = v²/2 + g·y − (g·dt/2)·v between impacts (v the stored velocity after the step; semi-implicit Euler of `particle_math.h`); a reflection at the fraction f = d0/(d0 − d1) of a step changes Q by g·|v|·dt·(1 − 2f) (v the integrated velocity of the impact step), so each apex equals the previous one plus |v|·dt·(1 − 2f), up to g·dt²/8 = 0.34 mm. On particles-bounce the first impact has f = 0.513 (−3.9 mm); with the analytic plane at y = +0.06 / −0.06 m, f = 0.106 / 0.921 (+0.116 / −0.124 m). Returning to the start height is a property of the continuous bounce, not of the declared scheme. Derived by the drafter and re-derived independently by the brief reviewer from the code. PAR-3 is unaffected (it compares the GPU with the same discrete scheme). Also: "rebound heights halve" below reads "rebound speeds halve (heights ×1/4)". The rigs run 256 frames (the first colliding frame is always held), the late rig 320, the late-async rig 128 + 472.

Objective: a particle of an emitter with depth collision bounces on the opaque surface the camera sees in the current frame, with the
emitter's restitution, and a particle at rest never falls through that surface; on a planar floor the read-back positions of every step
equal the declared discrete scheme run against the analytic plane within PAR-3; off screen, behind an occluder or deeper than the thickness
window nothing collides (declared).

Inputs:
- Depth: the "Opaque depth copy" of ticket 23b (R32Float, raw reverse-Z of the final scene depth, after the overflow fallback), read by the
  compute kernel as `texture2d<float, access::read>` at integer pixels of the active region; this ticket sets the consumer bit
  `OpaqueDepthCopy::ParticleCollision` while at least one live emitter has `EMITTER_FLAG_COLLIDE_DEPTH` (B1: the spec and A8 make the copy
  the source; the final Hi-Z is not one — half resolution, farthest of 2×2, absent without two-phase culling, stale in an overflow frame,
  `shaders/hiz.metal:5-7,36-50`, `src/platform/metal/mesh_renderer.cpp:528,564-575`).
- Normal: the geometric-normal guide ("Receiver geometric normal", RGBA16F, w = validity, `src/platform/metal/shadow_passes.cpp:588`,
  `shaders/shadows.metal:115`, accessor `shadow_passes.h:46`) when the shadow module exists; that module is created only with a lighting,
  atmosphere or fog option (`src/app/engine.cpp:363-364`), so without it the normal is the normalised cross product of the view-space
  differences of three reconstructed points of the copy (pixel, pixel + (2, 0), pixel + (0, 2)), declared lower quality (finding P-F5).
  Orientation (review m11): either normal is turned towards the camera — with `q = inverseViewProjection × (ndc.x, ndc.y, 1, 1)` (the point
  of the same pixel on the near plane, reverse-Z, `q.w > 0`), `n` is negated when `dot(n, q.xyz − S·q.w) < 0`; the sign test needs no
  division (it equals the sign of `dot(n, S_near − S)`, and the camera lies on the same ray).
- Camera: `GPUParticleParams::viewProjection` and `inverseViewProjection` (ticket 02, N13: the struct grows 192 → 256 B; offsets as ticket 02 freezes them),
  both filled by ticket 31a's upload from `FrameConstants::viewProjection` of the frame (jitter included: the matrix the depth was rendered
  with, `src/app/engine.cpp:1645-1646`) and its inverse computed on the CPU in double (`glm::inverse`); `depthWidth/Height` (160 / 164) =
  the active region; `nearPlane` (108).

Collision contract (normative; NEW header `src/renderer/particle_collide.h`, shared C++/MSL, strict arithmetic as `particle_math.h`
(`PHOSPHOR_FP_STRICT`), plus the divisions documented here — the collided state is not bit-gated (31b skips the state of colliding
emitters), so they are allowed; `particle_math.h` stays division-free and its doctest of ticket 30 does not scan this file):
1. after the integration of step contract 1 (ticket 30) let `p0`, `p1` be the old and new positions, `v` the integrated velocity and `r`
   the particle's radius (`GPUParticle::size`).
2. project `p1` with `viewProjection`; `clip.w <= 0` or a pixel outside `[0, depthWidth) × [0, depthHeight)` → no collision.
3. read `z` at that pixel (reverse-Z infinite projection: `z == 0` → no surface → no collision); reconstruct the surface point `S` of the
   pixel centre: `q = inverseViewProjection × (ndc.x, ndc.y, z, 1)`, `S = q.xyz / q.w` (division 1); read the normal `n` (guide invalid →
   depth-tap normal; degenerate, i.e. `|cross| < 1e-12`, → no collision).
4. signed distances to the tangent plane: `d0 = dot(p0 − S, n) − r`, `d1 = dot(p1 − S, n) − r`. Collision iff `d1 < 0`, `d1 > −tau`
   (`GPUEmitter::collisionThickness`), `d0 >= −kRestTolerance` (`kRestTolerance` = `PARTICLE_REST_TOLERANCE` = 1e-3 m, a constant
   requested from ticket 02, R1; the resting-contact tolerance: covers the
   reconstruction error of `S` between steps, N14, and limits the "lift" of a particle already slightly behind the surface to 1 mm) and
   `dot(v, n) < 0`; a collided particle gets `PARTICLE_FLAG_BOUNCED`.
5. response: `f = d0 > 0 ? d0 / (d0 − d1) : 0` (division 2; `d0 − d1 > 0` whenever `d0 > 0 > d1`); `h = p0 + f·(p1 − p0) − min(d0, 0)·n`
   (a particle at or below the plane is first put on it); `v' = v − (1 + e)·dot(v, n)·n`; `p1' = h + v'·(1 − f)·dt`; then the clamp
   `c = dot(p1' − S, n) − r; if (c < 0) p1' = p1' − c·n` — so after a collision the particle is never below the tangent plane: a particle at
   rest chatters ON the plane and never falls through (N14). One collision per particle and step (bounded: no loop).
Using the tangent plane `(S, n)` instead of the depth value at the particle makes the result independent of where inside the pixel the
particle projects when the surface is planar.

Contracts touched:
- `src/renderer/particle_collide.h` (above): `particleCollide(p0, p1, v, r, S, n, e, tau, dt, out p, out v, out bounced)`; consumers: the
  kernel, `ParticleResim` (its `PlaneCollider` hook of ticket 30 supplies an analytic `(S, n)` — for the plane y = 0, `S = (p1.x, 0, p1.z)`,
  `n = (0, 1, 0)`), doctests in `tests/test_particle_resim.cpp`.
- `shaders/particles.metal`: a second entry `particle_update_depth` (the update body plus the collision block behind
  `EMITTER_FLAG_COLLIDE_DEPTH`, with the copy and the guide bound) so that scenes whose emitters never collide keep the texture-free
  `particle_update` of 31a (one more Compute descriptor; targeted archive update with `--function particle_update_depth`; +1 descriptor).
- `src/platform/metal/particle_passes.cpp`: "Particle step" additionally declares `b.read(depthCopy_->texture(), Usage::ShaderRead,
  StageDispatch)` and, when the shadow module exists, `b.read(shadows.geometricNormal(), Usage::ShaderRead, StageDispatch)`; both only while
  a colliding emitter exists (presence bit → `particles_->version()` → graph key, member of 31a). "Particle step" is declared after 23b's
  copy (31a's insertion rule). Barriers: compute → compute on the copy (Dispatch → Dispatch, queue barrier between passes), raster or compute
  producer → compute consumer on the guide, both generated by the plan from the declared stages (`src/rendergraph/barrier_plan.h:55`).
  Reading the guide extends that transient's lifetime to this pass (aliasing changes only in scenes with such emitters). Readiness
  (directive R20, replacing the round-1 interim rule): while a colliding emitter exists, `particle_update_depth` and the presence of 23b's
  "Opaque depth copy" in the frame (its pipeline final) join 31a's readiness list; until both hold the frame is a held frame (no particle
  pass, no step, `particles.deferred_frames_total` counted, ticket 31a; 23b counts its own deferred frames) — a colliding emitter never
  steps without collision, so the step index of ticket 30 rule 6 always means "steps with collision".
- Counters (per-slot buffer of 31a): `collided` (atomic add per SIMD-group); report `particles.collided_total` (field of ticket 03, first
  user 34).
- Readback check (31b): for particles of colliding emitters `--debug-particles` compares count, order and drops but not the state: the line
  says `state ok (N skipped: depth collision)`.
- `particle_resim_cli` (31a) gains `--plane-collider Y` (the analytic plane), the reference of PAR-3.
- Bench and runner: scenarios `particles-bounce`, `particles-bounce-lit`, `particles-bounce-offscreen`; evaluation in `tools/f16_check.py`
  from the per-step pool dumps (`--debug-particles 1 --debug-particles-dump`, 31b) against the CLI's per-step dumps.

F16 path matrix:
- meshlet: the gated runs.
- indexed overflow: `particles-bounce@overflow` (04's `--variant overflow` switch = `--debug-meshlets 1 --debug-meshlets-corrupt count`;
  directive S5 / review m4: the floor is opaque and the collision reads 23b's copy, so nothing of 13b is needed): PAR-3 passes (the floor is
  in the copy only after the fallback; this is the case the final Hi-Z would fail).
- forced Apple9: `particles-bounce` + `--force-family apple9`: PAR-3 passes (a reference comparison, not a native comparison: N2 does not
  bite). One run with `--meshlet-cull frustum` (no Hi-Z at all): PAR-3 passes.
- `--rt on/off`: `particles-bounce` is `--rt off` (depth-tap normal), `particles-bounce-lit` is `--rt on` (guide normal): both gated.
- reconstruction: native gated. MetalFX temporal on the unlit path (N10: `particles-bounce` + `--post --upscaler temporal`, no lighting
  option; jittered projection, render size as the mode sets it): PAR-3 passes — the projection of rule 2 is the jittered matrix the copy was
  rendered with. MetalFX denoised: N/A — excluded from F16 (B3); the kernel is independent of the reconstruction.
- fog / atmosphere / clouds: `particles-bounce-lit` + `--fog on` (the shadow module then exists for another reason): dumps byte-identical to
  the fog-off run.
- mirrored instances: `particles-bounce` variant with the floor quad mirrored (scale x = −1): PAR-3 passes (the guide normal is the world
  geometric normal; the depth-tap normal does not depend on winding).
- runtime activation: `particles-bounce-late` (the emitter created at frame 60, `--warmup 64 --frames 248`): one graph compile (the copy
  and the depth entry appear), PAR-3 passes on the steps counted from the first executed step (ticket 30 rule 6, R13: the reference is
  `particle_resim_cli` run for the dump's `"step"` count); a second run without `--pipeline-sync` (`@async-compile`) shows held frames
  (`particles.deferred_frames_total >= 1`) and the same PAR-3 result at the same step indices.
- partial render: N/A — compute only; it reads the copy after the raster passes completed.
- async-compute and graph-transients: `particles-bounce-lit` with each flag: dumps byte-identical.
- scenes without the feature: scenes with emitters that do not collide keep `particle_update`, set no consumer bit and declare no copy read
  (graph dump identical to ticket 31a's); scenes without emitters: 31a's visibility-path absence set (directive S9: Sponza D2, F15
  material scenarios, F13/F14 fog cases), pass and copy absent, 0 px. `--transparency off` (review m10, 31a's rule): no particle module, so
  a colliding emitter sets no `ParticleCollision` bit and requests no copy (consistent with 03 refusing `--debug-opaque-depth` there);
  `particles-bounce --transparency off`: no "Particle step", no "Opaque depth copy" in `--dump-graph`, `particles.effective == false`.

Fixtures (`--scene procedural --bench 2 --material-scenario <name>`, 1280×720, fovY 60°, `--fixed-timestep`, `--particle-capacity 4096`,
`--frames 248 --warmup 0 --pipeline-sync`, `--debug-particles 1 --debug-particles-dump DIR`):
- `particles-bounce`: opaque unlit floor quad 20×20 m at y = 0; camera (0, 6, 8) → target (0, 0.5, 0); one emitter at (0, 4, 0), shape
  POINT, rate 60 /s, lifetime 4–4 s, velocity (0.5, 0, 0), spread 0, jitters 0, gravity scale 1, drag 0, radius 0.025 m, restitution 0.5,
  collision thickness 0.25 m, seed 41. Fall height H = 3.975 m; first impact at step 54 (speed 8.8 m/s, 0.147 m per step < tau); rebound
  heights halve, so the particle chatters on the floor from about 160 steps after its birth (resting contact, N14). Every trajectory stays
  on screen and more than 5 m from the floor's rim. Evaluated particles: the first 8 (birth steps 0–7), every step of their whole life (240
  steps each, the run's 248 frames cover them): about 75 steps of resting contact per particle. `--rt off --shadows off --lighting legacy
  --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native`.
- `particles-bounce-lit` (review m11: every light and the environment named): same geometry, camera, emitter and frames; the floor lit
  (base colour 0.5, roughness 1, metallic 0, OPAQUE, not unlit); one directional light, colour 1, intensity 3, direction normalize(0.3, −1,
  0.2); no other light; declared environment 0; particles unlit; `--rt on --shadows rt --lighting restir --gi off --reflections off --ao
  off --lighting-denoise custom` (guide normal from the shadow module; accepted: `--lighting restir` / `--shadows rt` with `--rt on`,
  `src/core/launch_options.cpp:1371-1373`; environment 0, so `:1391` does not apply). The light does not enter the collision (the guide
  is geometric); it only makes the configuration a realistic lit one.
- `particles-bounce-offscreen` (review m11): the floor quad enlarged to 100×100 m centred on the origin (so it exists under the emitter),
  same camera, the emitter at (30, 4, 0). Off screen by construction: the vector from the camera to the emitter (30, −2, −8) has a
  forward component 7.7 m along the view direction normalize(0, −5.5, −8) and a lateral component 30 m, ratio 3.9 > tan(45.7°) = 1.03 (the
  horizontal half angle at 60° vertical, 16:9); the landing region x ∈ [30, 32] keeps a ratio above 3.

Reference: the declared scheme (semi-implicit Euler of ticket 30 + the collision contract above, `particle_collide.h`) on the analytic
plane y = 0 with normal (0, 1, 0), evaluated by `particle_resim_cli --plane-collider 0` (float, the engine's arithmetic) at every step;
noise 0. Modelled approximations: the timestep, the single reflection per step and the resting tolerance (the engine's declared model),
so the error measured is the depth-buffer collision itself: surface reconstruction, normal, thickness window, pixel quantisation.
Independent validation: doctests that (a) for restitution 1, no drag and a start exactly on a step boundary the reference returns to its
start height within 1e-3 m after each bounce; (b) PAR-2 holds between impacts; (c) a particle placed at rest on the plane (`v = 0`,
`d = 0`) stays at `d >= 0` for 10 000 steps (N14); (d) the same with the plane offset by −5e-4 m in the collider between steps (a
reconstruction error inside the tolerance) still never goes below the offset plane. The continuous-time bounce is printed next to it and
not gated (decision 12: the integrator alone is off by `g·t·dt/2` = 7.4 cm, 1.9 % of H, at the first impact).

Gates (frozen, decision 12, verbatim):
- [x] PAR-3 collision — reference: the declared integration scheme (semi-implicit Euler at the fixed step, the declared response) run
      against the analytic plane (discrete reference; the difference to the continuous-time solution is published, not gated); metric: max
      position error over the run; threshold: <= 1 % of the fall height (= 3.975 cm here) — negative control: restitution set to 1 (in the
      reference: at step 90 after birth the heights differ by more than 1 m, must exceed the bound). Evaluated on `particles-bounce` and
      `particles-bounce-lit` over the 8 particles × every step of their lives, resting contact included.
Ticket acceptance:
- [x] `particles-bounce-offscreen`: `particles.collided_total == 0` and every particle born before step 60 below y = 0 at step 120
      (an on-screen particle would hit at step 54 of its life; declared limit shown, not hidden) — negative control: the same rig with the
      emitter at (0, 4, 0) on the enlarged floor gives `collided_total > 0`.
- [x] tunnelling control (doctest): a particle crossing more than tau in one step does not collide.
- [ ] resting contact (N14): on `particles-bounce`, no evaluated particle is ever more than `kRestTolerance` below y = 0 in any dump —
      negative control `rest-strict` (local patch, recorded, not committed: rule 4 with `d0 >= 0` and no clamp, the round-0 contract): at
      least one evaluated particle falls below y = −0.1 m before its death. — open at the final battery (attempt 6): patched control `rest-strict` not run (manual patch control, 26.34.c); `particles-bounce` met
- [x] two runs of each key: dumps byte-identical (the collision reads a deterministic depth).
- [x] PAR-1 of ticket 31b still PASS on `particles-pool` (no collision there: the texture-free kernel, no consumer bit).
- [x] `fallbackDraws == 0`, 0 validation messages on `particles-bounce-lit`, `archive_check` and `pipelines script` green; O7
      (`gpu_allocations == 0`) on `particles-bounce-late` (warm-up past creation).

Feasibility: for a planar floor the tangent plane `(S, n)` is the true plane up to the precision of its inputs. Depth: float32 reverse-Z at
7–10 m (`z ≈ 0.05 / 8 = 6.25e-3`, ulp 4.7e-10, relative 7.5e-8) reconstructs `S` within about 1e-6 m (the rasteriser's interpolation may
add a few ulp; the copy is the depth bit for bit, 23b). Normal: the guide holds the triangle's geometric normal, exactly (0, 1, 0) in half
float for the axis-aligned floor; the depth-tap normal over a 2-pixel baseline (about 3–8 cm on the floor) tilts by at most 1e-6 / 0.03 =
3e-5 rad. Vertical error: collision times agree with the reference to the step while the bounce is large; in resting contact both sides
chatter on the plane with an amplitude below `(1 + e)·g·dt² = 4 mm`, so a step offset between them moves the height by at most 4 mm.
Horizontal error: each collision injects at most `(1 + e)·|v_n|·tilt` of horizontal velocity; the sum of `|v_n|` over the life (bounces
17.6 m/s, resting chatter about 75 × 0.16 = 12 m/s) gives, in the worst aligned case for the depth-tap normal, `1.5 × 30 × 3e-5 = 1.4 mm/s`,
under 6 mm over 4 s (the tilt is per-pixel rounding, not systematic, so the real drift is far smaller). Total well inside 39.75 mm. What could
break it: a particle near the rim of the floor reading a background pixel (the fixture keeps every impact more than 5 m from the rim); a
reconstruction error beyond `kRestTolerance` (excluded by the depth precision above, and caught by acceptance item "resting contact").

Identity: scenes without colliding emitters: pool dumps byte-identical to ticket 31b (same kernel); scenes without emitters 0 px 8 bit.
Resolve module: untouched.
Determinism: bit-reproducible run to run with the same camera script (under `--pipeline-sync`); the pool now depends on the camera
(declared in decision 08).
Cost: estimate +0.02–0.05 ms at 65 536 colliding particles (two texture reads and one matrix product per particle), inside the frozen
"simulation + ordering + lighting <= 0.8 ms" (decision 13). Provisional measurement (R24): the "Particle step" `passes[]` p50 in the
`tools/f16_band.py` rotation with A = `particles-budget/bg=1` and B = `particles-budget/collide=1` (31a's rig with the emitter's
`EMITTER_FLAG_COLLIDE_DEPTH` set, a bench variant added here; it collides with the backdrop), timing arms without debug flags (R18); the
budget row is ticket 45's; the copy is 23b's row (<= 0.05 ms, <= 8 MiB). D2 band: not triggered. Struct growth: none here (the
256-byte `GPUParticleParams` is ticket 02's, flagged there).
Commands (GPU lock `python3 tools/gpu_lock.py`, one process at a time, `--pipeline-sync` on every run; about 15 min GPU, battery pacing):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure -R "particle"
build/release/particle_resim_cli --scenario particles-bounce --steps 248 --plane-collider 0 --dump build/f16/t34/ref
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-bounce --only particles-bounce-lit --only particles-bounce-offscreen --only particles-bounce@overflow \
   --only particles-bounce@apple9 --only particles-bounce@frustum --only particles-bounce@temporal \
   --only particles-bounce@mirrored --only particles-bounce-late --only particles-bounce-late@async-compile \
   --only particles-bounce-lit@fog \
   --only particles-bounce-lit@async --only particles-bounce-lit@transients --out build/f16/t34
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-pool --out build/f16/t34-par1                                   # PAR-1 regression
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
tools/archive_check.sh build/release build/reference-release
python3 -I tools/f16_band.py run --out build/f16-band/t34 --arm bg=<particles-budget/bg=1 timing arm> \
   --arm on=<particles-budget/collide=1 timing arm>                    # provisional cost, ~25 min, quiet machine, AC
```
Timebox and fallback: 1 day. If the guide normal is unusable (invalid on the fixture), the depth-tap normal serves both configurations
and the guide becomes a recorded follow-up; if PAR-3 fails on the planar fixture the ticket is partial (no threshold change).
Out of this ticket: curved or moving colliders as gated cases (measured and published only); collision with blended surfaces or particles
(they write no depth); off-screen collision (declared exclusion); kill-on-collision; capsule collision (out of F16).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py`: no emitter, so no consumer bit, no copy and no
read of the normal guide are declared, and the graph, the transient aliasing and the images are unchanged (0 px, 0 ms); proof = the
`visual_check` run above and an identical `--dump-graph` of Sponza D2's configuration before / after.

## Proposed additions (for the planner)
- Ticket 02 (R1): constant `PARTICLE_REST_TOLERANCE = 0.001f` (m), shared C++/MSL, first user 34.
- (Answered by 03 in round 2: the support ids `collision_resting_contact_tolerance_1mm_put_back_on_surface` and
  `collision_against_tangent_plane_per_pixel` exist in 03's `particles` entry; this ticket verifies both.)
- A second, ungated published measurement: bounce on a sphere of radius 1 m (the declared tangent-plane approximation,
  `collision_against_tangent_plane_per_pixel`).

## Round 1 changes
B1 / A8 (reads 23b's copy, consumer bit `ParticleCollision`; no direct depth read), M6 / N14 (contract keeps resting particles on the plane:
`d0 >= −kRestTolerance`, lift and clamp; evaluated over 8 particles × every step of their lives, resting contact included; PAR-3 row copied
verbatim; the "fixed step counts" wording removed; `rest-strict` control), M7 / N13 (`GPUParticleParams::inverseViewProjection`, no
per-particle 4×4 inverse), m8 (collision maths in `particle_collide.h`, outside the division-free header), m11 (late key warmed up), N10
(temporal run on the unlit path), N17 (01, 02, 03, 04, 23b, 31b in the header).

## Round 2 changes
- Glass-particles review m11: the off-screen rig has a floor under the emitter (100×100 m), the off-screen geometry is computed and given
  a positive control; the depth-tap (and guide) normal is oriented towards the camera by a division-free sign test.
- Directive R20 (and R13): the round-1 interim rule (stepping without collision while the copy compiles) is replaced by held frames: a
  colliding emitter steps only with `particle_update_depth` final and the copy present; late keys compare by step index (new
  `particles-bounce-late@async-compile`).
- Directive R1: `kRestTolerance` is 02's requested `PARTICLE_REST_TOLERANCE`; `particles.collided_total` cited from 03.
- Directives R18, R24: cost through a provisional band rotation of `particles-budget/collide=1` against `/bg=1`; the row is 45's.
- R19: commands checked (`--lighting restir`, `--shadows rt` with `--rt on`; the temporal run has no lighting option; environment 0).
- Dependencies (R5): 30 added (step contract, `PlaneCollider` hook); 31a, 31b, 23b, 02, 03, 01, 04 kept with reasons.
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool) and / or 01b (baselines).
- Support ids aligned with 03's frozen names: `collision_resting_contact_tolerance_1mm_put_back_on_surface`, `collision_against_tangent_plane_per_pixel`.

## Round 3 changes
- Review m11: `particles-bounce-lit` names its light (one directional light, intensity 3), its environment (0), the floor material and the
  complete flag set, checked against the launcher.
- Review m10: `--transparency off` behaviour stated (31a's rule: no module, no consumer bit, no copy).
- Review m4 / directive S5: `@overflow` from 04's switch, no 13b edge. Directive S9: absence on 31a's visibility-path set.

