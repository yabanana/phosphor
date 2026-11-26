# 33a report (reference side)

Status: written, ready script GREEN at 7dfdc9ad59 (`f16_ticket_ready: 11:42..11:52, GREEN`). The runner side (keys, backend, Python test) is brief 33a1.

## Commits
- 0480a3d0 red: stub header, `imageScenarios()` stub, doctests a-i, stub tool, Python tests, 33a.cmake (target_sources + Python test). `--red` recorded 2 failing tests at 0480a3d00a.
- 1177ce81 contract: `src/renderer/particle_appearance.h`, `tests/f16/msl/33a_particle_appearance.metal`, MSL ctest. (Deviation: this commit's 33a.cmake already also holds the two `particle_resim_cli_image_*` ctests, which need step 3's rigs; they pass at the final tree only.)
- eda7c09d rigs: `particle_validation.{h,cpp}` (kImage, parse two lines, imageEmitters, spec branch, imageScenarios).
- 7dfdc9ad reference: `tools/f16_particles_reference.py`.
Step 0: the scratch MSL probe compiled with exit 0, no output.

## Red failures (stub state)
Doctest: `test_particle_appearance.cpp:287 CHECK( particleLifeFraction(1.5f, 60.0f) == 0.025f ) is NOT correct!`; `:293 CHECK( particleMix(2.0f, 6.0f, 0.25f) == 3.0f ) is NOT correct!`; `:311 CHECK( tint.r == 0.75f ) is NOT correct!`.
Python: `TypeError: float() argument must be a string or a real number, not 'NoneType'`; `FAIL: test_the_life_terms ... AssertionError: None != 0.025`.

## Numbers printed
- b (R=52): relative sum error 1.16e-7 / 1.63e-7 / 3.0e-8, N 8485 / 8492 / 8495 in [8330.5, 8659.23]; control N' 9364, distance 0.1025.
- e: sparse radius px min 45.9279 max 61.9238; dense 149.951 / 191.6. Orders, shifts, slices as typed: all pass.
- i: rows 2.444 0.876 2.21 in both orders.
- h export: alive/drawn 12/12, 16/16, 4096/4096 (orbit), 65536/65536 (budget).
- Exported: sparse covered 76894, kept 0.94706, max fragments 4, over-rows 0, radius 45.9278/61.9238; dense covered 287193, kept 0.93236, max fragments 15, over-rows 128645, radius 149.951/191.599; same_slice_pairs 0 / 0; control p99 0.1575 / 0.1193. Render times 0.01 s / 0.06 s, count 0.000-0.001 s (budget 65536). orbit same_slice_pairs 30842, budget 4030630 (informational).
- selftest values: a_radius_px 51.9615, a_sum_error 3.97e-8 (brief says drafter 7.9e-8; bound met either way), control distance 0.3333, covered 8483 in [8318.06, 8646.54], control 9350; jitter dx 0.5, dy 0, shift error 0.

## Deviations / choices
- Tool has one extra public function `slice_shift(key_min, key_max, slices)` (tests use it).
- `fraction_over_rows` = pixels_over_rows / covered_pixels (brief does not define the denominator).
- With `--control pool-order` and no order file, `order_matches_rule` is None; `order_matches_rule` always refers to the dump's order.
- `slices()` uses `params[42]` (when the dump has SORT params and it is non-zero) else 1024.
- `render` ignores `radius_px <= 0`; `read_dump` takes `step`/`capacity` from the JSON.
- doctest f uses real-looking `/tmp/f16-33a/...` paths for the capture/dump tokens; the launcher accepted all four command lists.
- Nothing else outside the allow list changed (no engine, shader, launcher, key file).

## Not sure of
- tests/test_particle_appearance.cpp doctest h `projectParticle` radiusY convention (py0 - py2)/2 as in the brief.
- tools/f16_particles_reference.py:`look` orphan check compares generations of all particles of a slot with the table's low 16 bits.

## For 33a1 / 33b
- Tool API as in brief item 6 (names, returned keys as implemented): `render DUMP --frame F --snapshot SNAP --background PFM --out DIR [--control pool-order] [--engine PFM]` writes reference.pfm, masks.npz (count, covered, rim, roi, tie), summary.json (+ "judge" with --engine) and prints the summary JSON on one line; `count DUMP --frame F [--snapshot SNAP] [--report-slices]` prints one JSON line (`count, alive, culled` + `same_slice_pairs, slices, shift, key_min, key_max, view_source`); `selftest` prints one JSON line, exit 0 iff all bools true; refusals exit 2 with `f16_particles_reference: refused: <Type>: <message>`; usage errors exit 2.
- Dumps/export: `$F16_33A_EXPORT_DIR/<folder>/{pool-F.bin/.json, order-F.bin, contract.json[, snapshot/]}` for particles-image-sparse, particles-image-dense (F 119), particles-pool-orbit (599), particles-budget (299); contract.json keys as brief item 5.
- Header API: `particleLifeFraction, particleMix, particleRadius, particleTint(const device GPUEmitter&, f), particleDrawn, particleCornerU/V, particleCornerAxis, particleCovered, particleCoverage, particleRow(ParticleTint, w, flags) -> ParticleRow{r,g,b,t}`, `PARTICLE_QUAD_CORNERS`. 33b must write viewRow/nearPlane in every order mode (R4), convert rows with `half(oitHalfRange(..))`, discard a == 0.
- R1, R4, R7, R17, R18 residues as in the brief.

## Needs the GPU
Engine dumps/captures of the image rigs (frame 119) and budget rig (299) once 33b draws; PAR-4/PAR-4b and controls on device; `--particles off` background equals the opaque image; snapshot export on device; `@temporal` jitter convention; the header's arithmetic on the GPU; the `--expect red` run; cost on target.

## What I ran
f16_build.sh (phosphor_tests, particle_resim_cli), doctest binary with `F16 33a*`, ctest `-R f16_33a|particle_resim_cli|f16_particles_reference_python`, the Python test classes and `selftest` via uv, `xcrun metal -fsyntax-only` on the scratch copy, the ready script (`--red` and full). No GPU process, no rule broken.
