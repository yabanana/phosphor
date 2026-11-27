# Report 39b (runner side of ticket 39: textured reference, DEC-5 backend, textured DEC-6 form, keys)

Status: written, ready script GREEN at 827f3ff6cc (`f16_ticket_ready 39b: GREEN at 827f3ff6cc`). Nothing verified on a device.

## Commits
- Step 1 red: ea46136a (`--red` recorded: 1 failing test, f16_decal_texture_python, at ea46136ad0)
- Step 2 reference + CLI (P1-P6): c38a3529
- Step 3 backend, wrapper, expected_count, P7/P8: f76881ee
- Step 4 DEC-6 textured form, P10/P11, R12 line: fa5f049f
- Step 5 keys 39.py, P9: 827f3ff6
- Step 6: this report (committed after the ready run).

## Red
Stubs raised ReferenceRefused("not written"), an empty backend rig table (KeyError on RIGS), empty KEYS; the three failure kinds were the stubs' refusal (P1-P6), `RIGS` KeyError (P7) and `module.KEYS` mismatch (P9).

## Numbers printed by P8 (64 x 32, the brief's camera)
roi 1875, footprint 1910, A0 628 (brief's replica: about 606; D0_MAGNIFIED_MIN_PX patched to 1), roi_edge 480, alpha_zero 267, validation (c) pixel [-48, -34] (off image), lod_centre 5.9162, lod_hand 5.9196, ok. Green counts: ready ctest release and asan green; P1-P6 12 tests, P7/P8 16 tests, overflow file 39 tests (P10/P11 included), 19 ctest python consumers green, doctest registry case 61 assertions green.

## Deviations
- `decal_textured_reference` returns inside, plane, band, edge, alpha_zero as float64 (38b3's convention), lod / lod0 float with NaN.
- Extra private helpers in the reference section (all `_decal_*`): `_decal_plane_hit`, `_decal_position_gradients`, `_decal_uv_gradients`, `_decal_lod`, `_decal_taps`, `_decal_bilinear`, `_decal_levels`, `_decal_sample`, `_decal_alpha_zero`, `_decal_depth_edges`, `_decal_row_box`; P3/P4/P6 call some of them. `decal_surfaces` returns `(plane, depth)`.
- `alpha_zero` = every alpha tap of both trilinear levels is 0 for every covering decal (covered pixels only).
- `f16_decal_overflow.plan` raises ValueError for any FORM on `decal-textured` (not in the brief; the forms would lack the snapshot run). Tested in P10.
- Validation (c) LOD is unclamped; `lod` (D1) is clamped to [0, 8], `lod0` is not.
- P8 control cases apply the 30 % error to ROI and ROI_edge minus D0's magnified set, so that validation (a) stays clean (overlap not measured).
- Module docstring of f16_reference.py not touched (usage line for `--textured` missing there).
- No rule broken; no commit amended.

## Unsure
- tools/f16_reference.py `decal_textured_reference`: per-row clamp vs 38b3's final clamp (identical in P5; differs only if a row leaves [0.04,1]/[0,1] and a later row blends over it).
- tools/f16_decal_texture.py `judge_dec5`: edge of ROI uses `edge[roi]` for both published and control p99.

## Orchestrator's device commands (as implemented)
`--only dec-texture` (control quad-derivatives inside), `decal-textured-mirrored`, `decal-textured-apple9`, `decal-textured-clustered`, `decal-textured-async`, `decal-textured-transients`, `decal-textured-alpha-edge`, `decal-textured-1x1-unlit`, `decal-textured-1x1-restir`, `decal-textured-unlit-temporal`, `dec-overflow-textured/rig=decal-textured` (control no-overflow inside). Add tools/f16_decal_texture_check.sh and tools/f16_decal_texture.py to the protected GPU process set.

## Needs the GPU (item 9)
Every key on the device (DEC-5 and quad-derivatives control, DEC-6 textured and no-overflow control, path matrix, 1x1 pairs, alpha edge, temporal information), the real exported texture chains and position captures, the GPU LOD agreement, the real A0 count (>= 40000 expected) and the textured mean-abs numbers.

## Moved anchors
None; all step 0 `rg` checks found their lines (decal_validation.cpp:66, 547; engine_f16_decals.cpp:71; bench_report.cpp:416).

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 39b: GREEN at 827f3ff6cc
```
