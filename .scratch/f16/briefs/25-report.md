# Report 25 (raster-transport reference tool)

Status: written (ready script GREEN at e4902c1374; the report commit follows).

## Steps
1. red, commit 6bcfe609: `tools/test_f16_raster_reference.py` (pyramid twin, formulas, selftest end to end, `--control` behaviour, pyramid CLI,
   Mitsuba render of generated snapshots, no-feature scene, closed volume, seven refusals with distinct codes, Mitsuba vs analytic caster),
   `tests/f16/25.cmake` (test `f16_raster_reference_python`, guard of the F15 uv tests), stub `tools/f16_raster_reference.py`.
2. code, commit e4902c13: the tool (`pyramid`, `render`, `selftest`), single file, imports `f15_reference`, `f15_ms`,
   `f15_transmission_reference` (`declared_pixel`) and `f12_reference` without editing them.
3. green + this report.

## `--red` output
`f16_ticket_ready --red: recorded 1 failing tests at 6bcfe609f1` (red.json failing: `f16_raster_reference_python`).

## Final ready output
`f16_ticket_ready 25: GREEN at e4902c1374` (lint, tidy, builds f16-writer and f16-writer-asan, ctest release and asan).

## Selftest (15 s on this machine; the budget is 5 min)
S1 PASS constant, impulse {9,3,3,1}/64, mean kept, twin compare 0, box control 1617 texels above 2^-10 on level 1
S2 PASS lod 0.0000 1.7203 4.9459 3.2643 10.0000
S3 PASS 14 slabs, worst relative error 8.43e-04 (limit 1e-3); declared vs exact two-refraction slab (30 deg, 0.3 m, ior 1.5): mean 2.70e-02, max 7.38e-02 (published, not asserted)
S4 PASS c^(x/d) over 18 inputs and doctest literals, worst float32 gap 5.7e-08
S5 PASS w = [0, 0, 0.5, 1, 1], behind the camera 0
S6 PASS column: 2742 unrefracted pixels, worst 7.71e-04; left edge: 4132 unrefracted pixels (all would be blended by the edge fade), worst 7.66e-04
S7 PASS every control moves its scene by more than 1e-3 (smallest: coverage-ignored 2.1e-2)
S8 PASS closed volume box 104976 of 104976 front pixels in the mask, none dropped; thin box: all 104976 dropped and refused
S9 PASS image equals declared_pixel, ms on and off, max difference 5.6e-17
S10 PASS negative-scale instance, max difference 0
S11 PASS alpha 1 / 0.5 / 0 at 0 difference; control differs on 86774 of 86774 pixels
selftest: PASS
`selftest --control coverage-ignored`: `S11 FAIL ...`, `S7 PASS control ... caught by S11`, `selftest: FAIL S11`, exit 1.

## Deviations and interpretations
- Casting: `render` uses Mitsuba ray casts (stepping through successive hits). The self-tests use the ticket's declared analytic fallback
  (planes and boxes, `AnalyticCaster`), by choice (exact closed forms), not because Mitsuba failed; the test file proves both casters agree
  on a generated pane snapshot (instance, distance 2e-3, normals 0.999).
- `thickness-from-hint` is not defined in the ticket: I implemented it as the unscaled thicknessFactor used as path length.
- Refused as unsupported (exit 17, not in the ticket's list): scene-thickness flag (liquids, ticket 28), ior < 1, alpha-masked glass,
  non-grey sky. Fog is refused when the snapshot carries a `fog` key (the exporter writes none today).
- Output files of `render` (render/mask/roi/unrefracted .pfm, report.json) and the `pyramid` file layout (level<k>.pfm, optional opaque.pfm) are my choice; ticket 23 and 25b must match them.
- Slab rigs use a local Y scale of 0.5 so that the instance-scale rule (min column norm) is exercised.
- S3 worst error 8.4e-4 sits close to the 1e-3 limit (half-float storage 4.9e-4 plus bilinear 2.4e-4), at 1280x720 as required.
- Control mode: under `--control X` the control is applied to every render; S7 then reports whether some other S line caught it. Only coverage-ignored (S11) and background-env were exercised (the latter in the test file).
- `selftest --only S1,S6` exists as a development aid.

## Not verified
- The Mitsuba render was exercised on 320x180 generated pane and cube snapshots only; no real engine export, `opaque.pfm` capture or `depth.pfm` (the depth cross-check path is untested).
- `pyramid --compare` was tested on twin and box chains, not on engine levels (ticket 23's PYR-1).
- Mirrored instances in the Mitsuba path (S10 uses the analytic caster only).
