# 87d — Move the decal attach and overflow families into the table

Continues [87a](87a-decal-tool-table.md), whose contract, watch-outs and stop rule apply. `mask` is the finished example: same table, same wrapper, same fake renderer, same mutant table.

## Steps
As 87b, for `tools/f16_decal_attach.py` and `tools/f16_decal_overflow.py`: one commit per family, oracle first. `tools/f16_blend_ray.py` is not a decal family: it only keeps using `tools/capture_run.py`.

## Done when
The oracle has 0 differences for both families, and no `f16_decal_*` tool of the six families, wrapper or alias is left.

## Accepted differences
The command lines are identical. A verdict differs only where the old tools accepted less than proof:

| input | old | new | reason |
|---|---|---|---|
| a normal that is not a number in a DEC-6 normal case | 0 | 1 | the gate is `not worst <= limit`, so NaN fails it |
| a capture that is not finite in a control | 1 in most controls | 3 | NaN fails any gate, so it would stand in for the planted difference |
| a `FAIL` line of the lobe guide check with exit 0 | 1 | 3 | the engine exits 1 on a failed check, so the log contradicts the exit status |
| a `DECALS rows` `FAIL` line with exit 0 in a tile case | 0 | 3 | same rule for every check line |
| a tile case that writes no report over the one of an earlier run | verdict of the old report | 3 | the report is removed before the run |

The engine cannot reach the third and fourth rows. `summary.json` no longer repeats the `decals`, `rendering` and `meshlets` values of a run: they are in the run's own report beside it.
