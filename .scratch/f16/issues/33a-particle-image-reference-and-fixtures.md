# 33a: Particle appearance contract, image reference and fixtures (PAR-4, PAR-4b keys, red)
Roadmap: F16.3   Blocked by: 31b — the pool dump (`--debug-particles-dump`, with `"step"`); 32 — the order dump and the slice rule the
depth-tie band uses; 31a — `particle_resim_cli` and the `particles-budget` rig; 04 — bench class, `tools/f16_check.py`,
`THRESHOLDS["PAR-4"]` / `["PAR-4b"]`; 01a — GPU lock   Blocks: 33b, 35a, 35b, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 9, 2026-11-26: reference side eefd113d, runner side brief 33a1 merged later, 779ae062; residues W5-R2, W9-R3): doctests, MSL syntax, Python reference tests and CPU gates green; keys stay pending until 33b. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): PAR-4 2/2 (2/2) and PAR-4b 2/2 (2/2) judged through 33b's keys (`particles-image-sparse`, `particles-image-dense`, `particles-budget@count`, `particles-cap@count`); the CPU reference reports `same_slice_pairs` 0 on both image fixtures and kept fractions 0.947 sparse / 0.932 dense, its self-tests are inside ctest 182/182 (2.1); the red-mode run (`--expect red`) has no battery step; PARTIAL: device gates met; open boxes: red-mode run has no battery step. Planning status before writing: ready (round 3 corrected). Split of ticket 33 (directive N16): this part is the CPU reference, the normative appearance contract
and the red keys; the engine raster is 33b.

Orchestrator note (2026-11-26, brief 33a reviewed; binding): (1) the runner keys of PAR-4 / PAR-4b are DEFINED by this ticket (`tools/f16_keys/33a.py`, owner "33b", `ACTIVATES = []`) and stay PENDING until 33b activates them — 04's placeholders are owned by 33b; this ticket's acceptance item 3 (`--expect red`) is superseded: vacuous under the runner (a pending script key starts no backend), replaced by the backend's CPU cases of brief 33a1. (2) The rim band of PAR-4: "pixels within 1 px of any particle rim" becomes "the pixels whose square a drawn particle's rim circle crosses" (decision 12's "1-pixel band" read literally): |d - R| <= 1 would keep only 89.6 % of the dense fixture and void the gate; the crossed set is a strict subset of it on covered pixels. (3) The CLI dumps cannot feed the reference (no emitter / params words, no order file): engine-form CPU dumps are written by an export doctest. (4) The image and count commands carry `--particle-sort on` (32 is staged).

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
- cap (decision 03, directive R12 — one contract, ticket 12's): particles are never capped per frame. Ticket 12 reserves
  `PARTICLE_TRIANGLES_PER_PARTICLE × particleCapacity` = 2 × capacity triangles of `TRANSPARENT_TRIANGLE_CAP` statically
  (`GPUMeshletCullParams::transparentTriangleBudget`, ticket 02), so the 4 M cap is never exceeded whatever the drawn particle count; the
  cap skips blended and raster-transport surface instances only (12's suffix rule), and `transparency.capped_triangles` never counts a
  particle. The drawn range is the whole draw order: `base = 0`, `n = alive`. In a scene with emitters only, the surface triangle count S
  is 0 (no transparent list: `kTransparency` is not set by an emitter, ticket 08).
- reference count (PAR-4b): number of drawn particles = alive particles whose centre view depth is at or beyond the near plane.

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
- Bench and runner: scenarios `particles-image-sparse`, `particles-image-dense` in the ticket-04 bench table and keys
  `particles-image-sparse`, `particles-image-dense`, `particles-budget@count` (on 31a's `particles-budget` rig) in `tools/f16_check.py`
  (`SCENARIOS`; `THRESHOLDS["PAR-4"]`, `["PAR-4b"]` copied verbatim by 04 from decision 12); each image key runs two captures
  (`--particles on` with the dump, `--particles off` background) from the same frame and seed. The surface-cap key `particles-cap@count`
  is ticket 33b's (it needs ticket 12's mechanism, review m5 / decals-closure index edge 33a → 12 removed).
- Consumers: 33b (turns the keys green), 35a / 35b (extend the reference with lighting, fog and soft fade).

Fixtures (all: `--scene procedural --bench 2 --material-scenario <name>`, camera (0, 1.5, 6) → target (0, 1.5, 0), fovY 60°, 1280×720,
one unlit opaque backdrop quad 12×7 m at z = −3, base colour 0.25, no lights, declared environment 0, `--rt off --shadows off --lighting
legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native` (no lighting option, environment 0: accepted
by `src/core/launch_options.cpp`, :1391 does not apply), fog / atmosphere / clouds off, `--fixed-timestep`, `--frames 120
--warmup 0 --pipeline-sync`, capture and dumps at frame 119 (`--debug-particles 120 --debug-particles-dump DIR`); the two image fixtures have
static particles: velocity 0, spread 0, jitters 0, gravity scale 0, drag 0, lifetime 60–60 s, shape BOX):
- `particles-image-sparse`: three emitters, box centre (0, 1.5, 0), half extent (2.5, 1.2, 1.0), rate 2 /s each (4 particles each, 12 in
  all), `sizeStart = sizeEnd` = 0.5 m radius (about 52 px), seeds 21 / 22 / 23; colours (4, 0.5, 0.5), (0.5, 3, 0.5), (0.4, 0.6, 5), opacity
  0.6 / 0.4 / 0.8; the third emitter additive. At most 4 fragments per pixel expected (reported by the reference).
- `particles-image-dense`: four emitters, same box with half extent (2.0, 1.0, 1.0), rate 2 /s each (16 particles), radius 1.6 m (about
  166 px), opacity 0.35, colours (3, 1, 0.5), (0.5, 2, 1), (1, 0.5, 4), (2, 2, 2), seeds 31–34, all alpha: pixels with more than 4 fragments
  exist (fraction reported).
- `particles-budget@count` (PAR-4b): ticket 31a's `particles-budget` rig (1920×1080, about 65 536 alive from step 120, radius 0.0215 m,
  every particle in front of the near plane) as a check run, never a timing arm (review m8, directive R18): `--frames 300 --warmup 0
  --pipeline-sync --debug-particles 300 --debug-particles-dump DIR` (the check, the dump and `particles.drawn_last` all at frame 299, step
  300). Expected count: the dump's alive count (all in front of the near plane).

F16 path matrix (review m14: every column filled; this ticket changes no engine code, so each column says what the TOOL accepts or does
and which ticket gates the engine run; the variants `@overflow`, `@apple9`, `@rt`, `@async`, `@transients`, `@temporal`, `@sort-off` are
declared here as engine-argument suffixes and run by 33b):
- meshlet: the red keys of this ticket run on the mesh path (`--geometry-path mesh`, the runner's capture command); the tool reads the
  dump, not the geometry path.
- indexed overflow: N/A for the tool (the dump and the `--particles off` background are path-independent inputs); `@overflow` = 04's
  `--variant overflow` switch (directive S5, no 13b edge), run by 33b on the sparse key.
- forced Apple9: N/A for the tool (no device code); `@apple9` declared, run by 33b (0 px against native: no preset-dependent pass).
- `--rt on/off`: N/A for the tool (unlit particles, the background is the engine's own capture); `@rt` declared, run by 33b.
- reconstruction: the `@temporal` variant (unlit path, `--post --upscaler temporal`, N10) is declared for the reactive check of 33b;
  jittered snapshots are accepted (the reference applies `jitterPixels` to the projection; self-test: a snapshot with a 0.5-pixel jitter
  moves the disc centres by exactly 0.5 px). MetalFX denoised: N/A — excluded from F16 (B3).
- fog / atmosphere / clouds: N/A here — the fixtures run without media (the unlit, unfogged appearance contract); the fog term of the
  reference is 35b's `--fog DIR`, the lighting term 35a's `--light`.
- mirrored instances: N/A — particles are not instances.
- runtime activation: N/A for the tool; the late image key `particles-image-late` (33b) is evaluated by this tool on that run's own dump
  and background (step-index pairing, R13).
- partial render: the PAR-4b count is independent of the surface triangle count (self-test (e), R12); the `particles-cap` rig is 33b's.
- async-compute and graph-transients: N/A for the tool; `@async` / `@transients` declared, run by 33b (0 px against the plain capture).
- scenes without the feature: a dump without particles returns the background unchanged (self-test); engine absence is 31a's visibility-
  path set (directive S9).

Reference (of the reference): deterministic, noise 0, Python 3.13 + numpy. Modelled approximations: none beyond the appearance contract
(the reference composites every fragment in exact order; the blending-array merge is the engine's declared approximation). Independent
validation (self-tests): (a) one particle alone: the sum of its alpha over pixels equals `opacity·π R²/3` within 0.1 % (closed form of
`(1 − r²)²`); (b) two particles with opacity 1 at their centres: the centre pixel equals the nearer colour; (c) an additive particle over a
background `B` gives `B + colour·a` exactly; (d) the slice rule of the tool equals ticket 32's `particleOrderReference` on the order dump
of `particles-pool-orbit` (the order recomputed from the slices equals the dump); (e) the count rule: a synthetic dump of 10 particles,
3 of them with the centre view depth below the near plane, gives 7, whatever surface triangle count is passed (R12: no particle cap).

Gates (decision 12, verbatim; this ticket creates the keys red, 33b turns them green):
- [x] PAR-4 image — reference: CPU raster of the read-back pool (`--debug-particles-dump`, analytic disc alpha at pixel centres) composited
      in the engine's draw order; metric: `e` over covered pixels minus a 1-pixel band and a depth-tie band (two particles of one depth
      slice), on fixtures with particle radii >= 32 px; threshold: p99 <= 1 % — negative control: particles composited in pool order when
      depth ordering is on. Keys `particles-image-sparse`, `particles-image-dense`.
- [x] PAR-4b small particles — reference: drawn-particle count of the budget fixture (radii of a few pixels have no ROI); metric: equal to
      the alive count after culling; threshold: exact — negative control: one particle group skipped. Key `particles-budget@count` (33b
      adds `particles-cap@count`).
Ticket acceptance:
- [x] self-tests (a)–(e) pass.
- [x] before any engine image is gated, the reference reports `same_slice_pairs == 0` for the dense fixture at frame 119 (CPU only, from
      `particle_resim_cli`'s dump); a non-zero value changes the seed before measurement (recorded here). The ROI bookkeeping (covered
      pixels, rim band, depth-tie band, kept fraction >= 90 %) is printed per key: estimated excluded 6 % sparse, 8 % dense.
- [ ] `tools/f16_check.py --run --expect red --only particles-image-sparse --only particles-image-dense --only particles-budget@count`:
      every gated key FAILS (no particle drawn: the image equals the background; `particles.drawn_last` 0 against about 65 536) and the PAR-4
      control fails its bound too on the reference side (pool order against draw order differs by more than 1 % p99 on the sparse fixture:
      about 30 % of its covered pixels hold two or more particles of different colour whose pool order is not their depth order). — open at the final battery (attempt 6): red-mode run (`--expect red`) has no battery step (superseded by the green row 18; weak carrier)

Feasibility: the reference is a closed-form evaluation; the controls discriminate by construction (above). The 90 % ROI rule is met by
the large radii (PAR-4) and is not applied to PAR-4b (a count).

Identity: N/A — no engine change. Determinism: bit-reproducible.
Cost: CPU only (a 1280×720 render of 16 particles under 5 s; the 65 536-particle count under 1 s); GPU only for the red captures (about 2
min, none timed). No D2 band (no engine change), no budget row (45), no struct growth.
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

## Round 2 changes
- Glass-particles review B2 / directive R12: one cap contract, ticket 12's static reservation of 2 × capacity; the dynamic particle cap
  (`n = max(0, cap − S)/2`) is removed from the appearance contract; the drawn range is the whole draw order; S is 0 in emitter-only scenes;
  self-test (e) rewritten; `particles-cap` moved to 33b with expectations recomputed there.
- Glass-particles review m5 / decals-closure index edge 33a → 12: 33a no longer needs ticket 12 (the cap key is 33b's); the index row must
  drop 12.
- Glass-particles review m8 / directive R18: `particles-budget` is 31a's rig; the PAR-4b key is a check run with its own frames, never a
  timing arm (no `--gpu-timing-serial` next to `--debug-particles`).
- Review m3: `particles.drawn_last` is filled by 33b (03's first-user column must say 33b).
- R19: fixture flags checked against `src/core/launch_options.cpp` (environment 0 stated).
- Dependencies (R5): 31b, 32, 31a, 04, 01 with their reasons.
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool) and / or 01b (baselines).

## Round 3 changes
- Review m14: the path matrix fills every column (test of the tool, or N/A with the reason and the ticket that runs the engine variant);
  self-test of the jitter added to the reconstruction column.
- Review m2: this ticket already hands `particles-cap` to 33b (directive S13: 33b owns it); ticket 12's stale sentence "the
  `particles-cap` rig itself (33a, …)" (`issues/12-…:133`) is reported to the 01–13 lane.
- Directives S5 (`@overflow` from 04) and S9 (absence on the visibility path) stated.

