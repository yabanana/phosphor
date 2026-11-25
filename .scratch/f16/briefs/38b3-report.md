# Report 38b3 (runner side of 38b1)

Status: blocked at step 2. The brief's validation (b) bound (pixel count within 0.5 % of the projected polygon area at 1280x720) fails on the brief's own rig for two footprints.

## Commits
- b8c15fc3 step 1 red: `tests/f16/38b3.cmake`, `tools/test_f16_decal_check.py`, `tools/test_f16_reference_decal.py`, inert `decal` subparser, `tools/f16_decal_check.py` (rig table only). `--red` recorded 2 failing tests at b8c15fc37e (f16_decal_check_python, f16_reference_decal_python).
- b7cb1502 `38b3: WIP (blocked)`: the reference (`decal_*` functions, subparser, CLI) implemented, test fixes.

## The blocking numbers
`decal_validate_areas` on a synthetic snapshot of the stage camera (1280x720, fov 60, near 0.05), rig `footprint`, class count (band included) vs shoelace area of the polygon (plane clipped to the box, floor clipped to its visible rectangle z >= -2), both computed by `tools/f16_reference.py`:

| decal, plane | area (px) | count (px) | error |
|---|---|---|---|
| D1 floor | 18337.09 | 18333 | 0.022 % |
| D2 wall | 11906.61 | 11817 | 0.753 % (over 0.5 %) |
| D3 floor | 2469.84 | 2516 | 1.869 % (over 0.5 %) |
| D3 wall | 7527.43 | 7521 | 0.085 % |

D2's area was checked by hand: 1 m wide, top width 111.6 px, bottom 103.3 px, height 110.8 px, area about 11906, which matches. The count differs because the quad has screen-aligned edges (no roll camera): the pixel-centre count deviates by up to half a pixel along each edge. It is a discretisation effect, not a polygon error. Only D1 (diagonal edges) averages out. The brief says the 0.5 % bound holds at 1280x720 and that the polygons under 200 px are the only ones not judged. It does not hold for D2 and the D3 floor piece (area 2470, over the 200 px floor). The test `test_every_judged_footprint_count_is_within_half_a_percent_of_its_area` asserts the brief's bound and I did not relax it. The CLI test fails for the same reason (`ok` is false, exit 1).

Decision needed from the orchestrator (not made by me): a looser bound (e.g. 2 % with the 200 px floor raised above 2470), a rule such as "count within perimeter/2 px of the area", or judging only D1 / D3 wall. Everything else in the reference test passes (9 of 11 pass in the other cases; the two failures are the bound above).

## Other findings
- Two of my own test bugs found and fixed in b7cb1502 (top-row sky assumption, an off-screen floor pixel).
- Counts of the engine side (D1 17561, D2 11361, D3 9390 non-band, band 6617) are in the 38b1 report and are consistent with the table above.

## Not done
Steps 3-5: backend body (`tools/f16_decal_check.py` is still inert except the rig table and command constants), wrapper `.sh`, key module `tools/f16_keys/38b1.py`, registry consumers run, ready script green, final report. `tools/test_f16_decal_check.py` is written in full but has not been run (it needs the backend). The ready script was run once, with `--red` only.

## Needs the GPU
Nothing was run on a GPU. Items 7 of the brief are unchanged (all keys on a real build, controls, budget, reference camera against a real snapshot).

## Rules
No GPU process, no push/fetch/pull/gh, no heredoc or here-string, no inline interpreter code, no chmod, no sed -i. Commands run: git add/commit/log/status, `python3 -I ... f16_ticket_ready.py 38b3 --repo SLOT --red`, `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I SLOT/tools/test_f16_reference_decal.py` (three times), rg and Read. No ready run at the green stage.
