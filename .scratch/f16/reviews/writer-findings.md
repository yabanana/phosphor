# Findings reported by the ticket writers (input of refinement round 1)

Each ticket writer read the code its tickets touch and reported where the spec
or a decision contradicts it. Findings are kept verbatim in substance, with the
planner's disposition; they are fixed in round 1 together with the adversarial
review.

## Particles (tickets 30–35)

| id | sev | finding | evidence | disposition |
|---|---|---|---|---|
| P-F2 | blocker | PAR-3 as worded ("analytic bounce ... position at fixed step counts", <= 1 % of the fall height) fails by construction against a continuous-time solution: semi-implicit Euler at dt = 1/60 is off by g·t·dt/2 (1.9 % of a 3.975 m fall at first impact) | `decisions/12:102`, `decisions/08:53`, `src/app/engine.cpp:627` | clarify decision 12 before any measurement: the reference is the declared scheme on the analytic plane (discrete); the continuous difference is published |
| P-F3 | blocker | "DDGI irradiance at its position" is undefined for a particle: `giIrradiance` needs a normal and returns 0 for a zero one; the only volume precedent is `fogGi` (six axis lookups) | `shaders/gi_common.h:51-53`, `shaders/fog.metal:31-40`, `src/renderer/fog_gi.h:7-17` | decision 08 declares an isotropic model (sun·V/(4π) + mean of six axis irradiances/π); owner item |
| P-F1 | major | "final Hi-Z level 0" is not the opaque depth: it is a 2×2 farthest reduction at a power-of-two half resolution, exists only with two-phase culling and is stale in an overflow frame; the Transparency row declares no fragment-stage depth source | `shaders/hiz.metal:5-7,36-50`, `src/platform/metal/hiz_builder.h:22-24`, `src/platform/metal/mesh_renderer.cpp:528,564-575` | spec: consumers read an "opaque depth copy" (R32F, compute copy of the scene depth, present only when a consumer needs it); new ticket owns it; the transparent candidates are culled against the scene depth through the same copy or not at all (see round 1) |
| P-F4 | major | missing dependencies: 31 needs 03 and 04; 35 needs 17 | `issues/00-index.md` | index corrected |
| P-F5 | major | the geometric-normal guide exists only when the shadow module exists (a lighting, atmosphere or fog option) | `src/platform/metal/shadow_passes.cpp:588`, `src/app/engine.cpp:363-364` | ticket 34 keeps its depth-tap normal fallback; spec says so |
| P-F6 | major | "contraction off" is not enough for 0 ULP: shaders build in fast-math; the existing shared header also disables reassociation, avoids division and documents non-equality at decision boundaries | `cmake/App.cmake:91-92,105`, `src/renderer/cull_math.h:35-42,51` | spec: the particle integrator is restricted to + − ×, comparisons, integer ops and precise sqrt; emitter shapes sampled without trigonometry on the GPU |
| P-F11 | major | PAR-4 has no ROI on small particles (1-pixel band + 90 % rule) | `decisions/12:103` | PAR-4 fixtures use large radii; the budget fixture is gated by the drawn count only (stated in decision 12) |
| P-F7 | minor | "capacity share" is undefined | `decisions/08:44` | removed |
| P-F8 | minor | no per-step parameter block; `GPUEmitter` lacks a spawn prefix and sin(spread) | spec, ticket 02 | ticket 02 freezes `GPUParticleParams` and the two words |
| P-F9 | minor | lights are rebuilt from the dense ECS array whose order changes on removal: emitters need persistent slots and generations | `src/scene/ecs.h:108-139`, `src/renderer/scene_extract.cpp:40-76` | spec and decision 08 corrected (emitter table with stable slots) |
| P-F10 | minor | "particles in pool order (back to front)" contradicts sorting the alive list: a permuted pool would make PAR-1 camera dependent | `spec.md`, `decisions/08:58` | the pool keeps slot order; depth ordering writes a separate draw-order index list |
| P-F12 | minor | an additive particle must contribute `a·C·T` without the in-scatter term | `decisions/05:27` | decision 05 states the additive case |
| P-F13 | minor | no option exports the read-back pool | spec, ticket 03 | `--debug-particles-dump DIR` added to ticket 03 |
| P-F14 | minor | the readback check cannot compare colliding emitters (the CPU has no depth) | spec | spec: state compare for non-colliding emitters; count, order and drops for all |
| P-F15 | minor | wrong citation `scene_renderer.cpp:205` (light upload is `:236-240`) | decision 08 | corrected |
| P-F16 | minor | the opaque depth copy (7.9 MiB at 1080p) has no budget | decision 13 | budget row added |

Writer's proposals: split 31 (kernels / readback check) and 35 (lighting /
fog + soft); PAR-6 / PAR-7 ids for fog and soft fade on particles or an
extension of PAR-4; a depth-tie band for PAR-4; sun visibility of particles
without RT; the scenario names to be frozen by ticket 04.
