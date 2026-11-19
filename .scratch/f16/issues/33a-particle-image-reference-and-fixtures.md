# 33a: Particle appearance contract, image reference and fixtures (PAR-4, PAR-4b keys, red)
Roadmap: F16.3   Blocked by: 31b — the pool dump (`--debug-particles-dump`); 32 — the order dump and the slice rule the depth-tie band uses;
31a — `particle_resim_cli`; 04 — bench class, `tools/f16_check.py`, `THRESHOLDS["PAR-4"]` / `["PAR-4b"]`; 01 — GPU lock   Blocks: 33b,
35a, 35b
Status: ready (round 1 corrected). Split of ticket 33 (directive N16): this part is the CPU reference, the normative appearance contract
and the red keys; the engine raster is 33b.

Objective: `tools/f16_particles_reference.py`, written from the appearance contract below and never from the MSL, renders the read-back pool
of a capture frame (analytic disc alpha at pixel centres, composited in the engine's draw order over the engine's `--particles off`
background) and computes the PAR-4b reference count; its self-tests pass; the fixtures and keys exist and are red for the right reason
(no particle is drawn before 33b).

Appearance contract (normative for 33b; the reference implements exactly this text):
- life fraction `f = age / lifetime`; `(colour, opacity) = mix(colorStart, colorEnd, f)` (`GPUEmitter`, ticket 02); world radius
  `R = size × mix(1, sizeEnd / sizeStart, f)` (`GPUParticle::size` is the radius at birth). The image path is not bit-gated, so these
  divisions are allowed (they are outside `particle_math.h`).
- quad: centre `x`, corners `x ± R·right ± R·up` with `right`, `up` = rows 0 and 1 of the view matrix (view-plane aligned: all four corners
  share the centre's depth, so the row depth of a particle is one value and `uv ∈ [−1, 1]²` is affine on screen). A particle whose centre
  view depth is below the near plane is culled (not drawn, not counted as drawn).
- coverage `w(r²) = (1 − r²)²` for `r² = dot(uv, uv) < 1`; the fragment is discarded for `r² >= 1` (a discarded fragment leaves the rows
  unchanged, spec).
- alpha particle: row (premultiplied `colour·a`, transmittance `1 − a`) with `a = opacity·w`. Additive particle (`EMITTER_FLAG_ADDITIVE`):
  row (`colour·a`, transmittance 1). Row depth = the fragment depth (reverse-Z). Equal depths: the later submission goes in front (decision
  02), i.e. the later entry of the draw order.
- draw order: `order[]` of ticket 32 (back to front by slice, pool order inside a slice); with `--particle-sort off` the identity.
- cap (A3, decision 03): when the frame's transparent triangles `S` (ticket 12's counted word) plus `2 × N` exceed the cap of ticket 12,
  only `n = max(0, cap − S) / 2` particles are drawn: the LAST `n` entries of the draw order (the nearest), the others are counted in
  `transparency.capped_triangles` (2 per particle).
- reference count (PAR-4b): number of drawn particles = entries of the drawn range whose centre view depth is at or beyond the near plane.

Contracts touched (new files only; no engine code):
- NEW `tools/f16_particles_reference.py` (numpy only; follows the conventions of `tools/f15_reference.py`): inputs = the snapshot camera of
  `--export-reference` (`ReferenceCamera`, `src/renderer/offline_reference.h:23-28`), the pool and order dumps of tickets 31b / 32 at the
  capture frame (`pool-<frame>.bin/.json`, `order-<frame>.bin`; the JSON carries the emitter table and `GPUParticleParams` of the step), the
  engine's capture with `--particles off` as background (same frame, same seed); float64; per pixel centre it evaluates every covering
  particle, composites back to front in the draw order (ties by draw-order position) over the background; reports per pixel the number of
  covering particles and whether two of them share a depth slice (the slice rule of ticket 32 recomputed from the dump: `b = float_bits(d)`,
  `shift`, `s = (b − b_min) >> shift`), the rim band (pixels within 1 px of any particle rim) and the PAR-4b count; `--control pool-order`
  composites in pool order; `--count-only` prints the PAR-4b count. Subcommands `render`, `count`, `selftest`.
- NEW `tools/test_f16_particles_reference.py` (script-style unit tests).
- Bench and runner: scenarios `particles-image-sparse`, `particles-image-dense`, `particles-budget`, `particles-cap` in the ticket-04 bench
  table and `tools/f16_check.py` (`SCENARIOS`; `THRESHOLDS["PAR-4"]`, `["PAR-4b"]` copied verbatim by 04 from decision 12); each key runs two
  captures (`--particles on` with the dump, `--particles off` background) from the same frame and seed.
- Consumers: 33b (turns the keys green), 35a / 35b (extend the reference with lighting, fog and soft fade).

Fixtures (all: `--scene procedural --bench 2 --material-scenario <name>`, camera (0, 1.5, 6) → target (0, 1.5, 0), fovY 60°, 1280×720,
one unlit opaque backdrop quad 12×7 m at z = −3, base colour 0.25, no lights, `--rt off --shadows off --lighting legacy --gi off
--reflections off --ao off --lighting-denoise off --post --upscaler native`, fog / atmosphere / clouds off, `--fixed-timestep`, `--frames 120
--warmup 0 --pipeline-sync`, capture and dumps at frame 119 (`--debug-particles 120 --debug-particles-dump DIR`); the two image fixtures have
static particles: velocity 0, spread 0, jitters 0, gravity scale 0, drag 0, lifetime 60–60 s, shape BOX):
- `particles-image-sparse`: three emitters, box centre (0, 1.5, 0), half extent (2.5, 1.2, 1.0), rate 2 /s each (4 particles each, 12 in
  all), `sizeStart = sizeEnd` = 0.5 m radius (about 52 px), seeds 21 / 22 / 23; colours (4, 0.5, 0.5), (0.5, 3, 0.5), (0.4, 0.6, 5), opacity
  0.6 / 0.4 / 0.8; the third emitter additive. At most 4 fragments per pixel expected (reported by the reference).
- `particles-image-dense`: four emitters, same box with half extent (2.0, 1.0, 1.0), rate 2 /s each (16 particles), radius 1.6 m (about
  166 px), opacity 0.35, colours (3, 1, 0.5), (0.5, 2, 1), (1, 0.5, 4), (2, 2, 2), seeds 31–34, all alpha: pixels with more than 4 fragments
  exist (fraction reported).
- `particles-budget` (cost and PAR-4b): one emitter, box centre (0, 1.5, −4), half extent (4, 2, 2), rate 32 768 /s, lifetime 2–2 s (65 536
  alive from step 120), radius 0.0215 m (about 4 px across at 10 m, 1920×1080), opacity 0.3, moving: velocity (0, 0, 0.2), spread 1.0 rad,
  gravity scale 0; `--resolution 1920x1080 --frames 384 --warmup 128 --gpu-timing-serial --debug-particles 300`; every particle in front of
  the near plane.
- `particles-cap` (A3 / m14): ticket 12's cap-fixture geometry generator with `cap − 65 536` blended triangles plus the `particles-budget`
  emitter at 65 536 alive: by the contract exactly `n = 32 768` particles are drawn and `capped_triangles = 65 536`.

F16 path matrix: the tool is CPU-only; the columns apply to the fixtures as inputs; each is run and gated by 33b (variants `@overflow`,
`@apple9`, `@rt`, `@async`, `@transients`, `@temporal`, `@sort-off` declared here as engine-argument suffixes).
- reconstruction: the `@temporal` variant (unlit path, `--post --upscaler temporal`, N10) is declared for the reactive check of 33b;
  jittered snapshots are accepted (the reference applies `jitterPixels` to the projection).
- scenes without the feature: a dump without particles returns the background unchanged (self-test).

Reference (of the reference): deterministic, noise 0, Python 3.13 + numpy. Modelled approximations: none beyond the appearance contract
(the reference composites every fragment in exact order; the blending-array merge is the engine's declared approximation). Independent
validation (self-tests): (a) one particle alone: the sum of its alpha over pixels equals `opacity·π R²/3` within 0.1 % (closed form of
`(1 − r²)²`); (b) two particles with opacity 1 at their centres: the centre pixel equals the nearer colour; (c) an additive particle over a
background `B` gives `B + colour·a` exactly; (d) the slice rule of the tool equals ticket 32's `particleOrderReference` on the order dump
of `particles-pool-orbit` (the order recomputed from the slices equals the dump); (e) the cap rule: synthetic `S`, `N` give the stated `n`.

Gates (decision 12, verbatim; this ticket creates the keys red, 33b turns them green):
- [ ] PAR-4 image — reference: CPU raster of the read-back pool (`--debug-particles-dump`, analytic disc alpha at pixel centres) composited
      in the engine's draw order; metric: `e` over covered pixels minus a 1-pixel band and a depth-tie band (two particles of one depth
      slice), on fixtures with particle radii >= 32 px; threshold: p99 <= 1 % — negative control: particles composited in pool order when
      depth ordering is on. Keys `particles-image-sparse`, `particles-image-dense`.
- [ ] PAR-4b small particles — reference: drawn-particle count of the budget fixture (radii of a few pixels have no ROI); metric: equal to
      the alive count after culling; threshold: exact — negative control: one particle group skipped. Keys `particles-budget@count`,
      `particles-cap@count` (the cap fixture's expected count is the contract's `n`).
Ticket acceptance:
- [ ] self-tests (a)–(e) pass.
- [ ] before any engine image is gated, the reference reports `same_slice_pairs == 0` for the dense fixture at frame 119 (CPU only, from
      `particle_resim_cli`'s dump); a non-zero value changes the seed before measurement (recorded here). The ROI bookkeeping (covered
      pixels, rim band, depth-tie band, kept fraction >= 90 %) is printed per key: estimated excluded 6 % sparse, 8 % dense.
- [ ] `tools/f16_check.py --run --expect red --only particles-image-sparse --only particles-image-dense --only particles-budget@count`:
      every gated key FAILS (no particle drawn: the image equals the background; `particles.drawn_last` 0 against 65 536) and the PAR-4
      control fails its bound too on the reference side (pool order against draw order differs by more than 1 % p99 on the sparse fixture:
      about 30 % of its covered pixels hold two or more particles of different colour whose pool order is not their depth order).

Feasibility: the reference is a closed-form evaluation; the controls discriminate by construction (above). The 90 % ROI rule is met by
the large radii (PAR-4) and is not applied to PAR-4b (a count).

Identity: N/A — no engine change. Determinism: bit-reproducible.
Cost: CPU only (a 1280×720 render of 16 particles under 5 s; the 65 536-particle count under 1 s); GPU only for the red captures (about 2
min). No D2 band, no struct growth.
Commands:
- `python3 -I tools/test_f16_particles_reference.py`; `python3 -I tools/f16_particles_reference.py selftest` (CPU, about 1 min).
- `build/release/particle_resim_cli --scenario particles-image-dense --steps 120 --dump build/f16/t33a/cli` then `python3 -I
  tools/f16_particles_reference.py count build/f16/t33a/cli --report-slices` (CPU).
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect red --only particles-image-sparse
  --only particles-image-dense --only particles-budget@count --out build/f16/t33a` (GPU lock, about 2 min).
Timebox and fallback: 1 day. If the depth-tie band removes more than 10 % of a fixture's covered pixels at every tried seed, the fixture
geometry is spread (box half extent in z doubled) before measurement, never the threshold.
Out of this ticket: the engine raster (33b); lighting, fog and soft fade terms of the reference (35a, 35b); the reactive value rule (20).

Effect on existing checks: none — new tool, new rigs; no file used by `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` or
Sponza D2 changes.

## Round 1 changes
Split of 33 (N16); M8 (PAR-4 copied verbatim with the depth-tie band; PAR-4b adopted with its control; the reference count is "after
culling", defined by the contract), m14 / A3 (particle triangles counted against ticket 12's cap; `particles-cap` fixture), N17 (01, 04,
31a, 31b, 32 in the header); the former proposals (depth-tie band, small-particle gate) are now decision 12 rows.
