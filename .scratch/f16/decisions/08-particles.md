# 08: GPU particles — pool, determinism, order, lighting, collision, raster

Type: research + prototype (F16-S2 case "dense", F16-S5)
Status: resolved (owner 2026-11-19: E1–E7 as recommended)
Blocked by: 01, 06

## Question

Roadmap F16.3: "simulazione in compute, rendering con mesh shader, collisione
con la depth, luce dalla radiance cache". What is the pool contract, how is the
simulation made reproducible, in which order do particles reach the OIT, where
is their light computed, and what does depth collision promise?

## Facts

- No particle code exists (code map 1, section 7). Published GPU systems use a
  pool with dead and alive lists filled by append/consume; alpha blending needs
  a per-frame sort; Unity states that the unsorted compacted order "is not
  deterministic" and flickers; no source describes a stable compaction
  (`research/refraction-temporal-particles-decals.md` D.1, D.3, D.4).
- The engine already has a stable reduce-then-scan compaction for instance
  culling (`shaders/gpu_scene.metal:69-162`, F5.5 decision D4).
- MLAB composites a stream sorted front-to-back or back-to-front exactly with a
  single row, and published results recommend "sorting all particles and
  rendering them after" the meshes (`research/oit-algorithms.md` 1.4, 3.6).
- Non-mesh scene data reaches the GPU either through SceneStore deltas (meshes,
  materials) or as a per-frame table in the frame upload ring (lights:
  `src/renderer/scene_extract.cpp:40-76`,
  `src/platform/metal/scene_renderer.cpp:205,236-240`).
- The world-point light lookup is `giIrradiance` on the DDGI atlas, called only
  from compute kernels today (`shaders/gi_common.h:51-79`); the lite shadow ray
  exists for compute (`shaders/rt_common.h:54-62`).
- Depth collision in the surveyed systems: project, compare view depth inside a
  thickness window, normal from the G-buffer, no collision off screen (D.1,
  D.2, D.3). The engine has a geometric-normal guide at depth size ("Receiver
  geometric normal", `src/platform/metal/shadow_passes.cpp:581`) and no
  framebuffer fetch of depth exists in MSL (`research/apple-tile-memory.md` 5.1).

## Answer

**Emitters.** A new ECS component `ParticleEmitterComponent` (shape, rate,
lifetime range, initial velocity and spread, gravity scale, drag, size and
colour over life, emissive strength, blend mode alpha | additive, collision
off | depth, restitution, seed, lit flag). The CPU keeps an emitter table with
stable slots and generations (lights are rebuilt from the dense ECS array,
whose order changes on removal: `src/scene/ecs.h:108-139`) and uploads it per
frame through the frame upload ring (`src/platform/metal/scene_renderer.cpp:236-240`),
with the spawn count of each emitter for this step computed on the CPU from
the fixed timestep.

**Pool.** One fixed pool (owner: capacity, recommended 65 536, tested at
1 048 576), 48-byte particles in two ping-pong buffers plus a 16-byte lit
record; allocated when the scene declares an emitter (O7: a counted structure
change, never inside measured frames).

**Step (compute, all bounded loops).** (1) update: integrate (semi-implicit
Euler), age, collide, mark dead; (2) stable compaction, slot order preserved
(the F5 reduce-then-scan pattern); (3) spawn: append `spawn_e` particles per
emitter in emitter order at `[alive, alive + spawn)`, clamped to the capacity,
the dropped count per emitter written to a counter buffer; (4) order: a stable
counting sort into view-depth slices, back to front, written as a separate
draw-order index list (the pool keeps slot order, so PAR-1 does not depend on
the camera) (owner:
on by default, recommended); (5) light: per particle, the isotropic model of decision 06 (owner E5),
written to the lit record.

**Reproducibility.** Random numbers are a counter-based hash of (emitter seed,
birth index, channel): no sequence state on the GPU. The integrator and the
emitter sampling live in a header shared by C++ and MSL restricted to
`+ − ×`, comparisons, integer operations and the precise square root (the
shaders build in fast math, `cmake/App.cmake:91-92`, and the existing shared
header documents that contraction-off alone is not enough,
`src/renderer/cull_math.h:35-42`): shapes are sampled by rejection, the
spread cone around the emitter's local +Z with a CPU-computed `sinSpread`. With a fixed timestep, the
same seed and the same camera script the pool is bit-identical run to run;
pause is a zero timestep and leaves every buffer unchanged. A debug readback
(`--debug-particles N`, the F5 `--debug-gpu-scene` pattern) compares the pool
with a CPU re-simulation and fails on any difference in count, order or dropped
count; its corruption switches (order, seed, drop) must each fail. State is
compared for non-colliding emitters (the CPU has no depth); count, order and
drops for all.

**Raster.** One indirect mesh draw over a 2D grid; a mesh threadgroup emits
the quads of up to 32 particles (128 vertices, 64 triangles); the argument
buffer written by compute is ordered at Object|Mesh; fragments insert into the
blending array (alpha) or add a row with transmittance 1 (additive). Soft
particles read the opaque depth copy (R32F, full resolution, a compute copy of
the scene depth after the overflow fallback), never the depth attachment and
never the Hi-Z (half resolution, farthest of 2×2, built before the overflow
geometry: `shaders/hiz.metal:36-50`, `src/platform/metal/mesh_renderer.cpp:564-575`).

**Collision.** Against the opaque depth copy: a particle whose next position
lies behind the depth surface by less than a thickness `tau` reflects about
the geometric-normal guide (when the shadow module exists,
`src/platform/metal/shadow_passes.cpp:588`; otherwise a normal from three
depth taps) with the emitter's restitution. Declared
limits: no collision off screen or behind occluders, thickness window, camera
dependent.

**Declared exclusions (owner).** Particles cast no shadows, are not in the
TLAS, are not light sources, receive no local-light DI (sun + DDGI or declared
environment only), are not affected by decals.

**References.** Closed-form ballistic trajectories validate the CPU
re-simulation (bound O(dt), stated analytically); the GPU pool is compared with
the CPU re-simulation (exact order and counts, positions within a float bound);
the image is compared with a CPU raster of the same pool composited in sorted
order (decision 12).

## Measured

(filled from `docs/opt-log.md`, "F16 — Spike": dense overlap error unsorted vs
sorted, F16-S2 case a.)
