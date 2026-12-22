# 87d — Move the decal attach and overflow families into the table

Continues [87a](87a-decal-tool-table.md), whose contract, watch-outs and stop rule apply. `mask` is the finished example: same table, same wrapper, same fake renderer, same mutant table.

## Steps
As 87b, for `tools/f16_decal_attach.py` and `tools/f16_decal_overflow.py`: one commit per family, oracle first. `tools/f16_blend_ray_check.py` is not a decal family: it only keeps using `tools/capture_run.py`.

## Done when
The oracle has 0 differences for both families, and no `f16_decal_*` tool of the six families, wrapper or alias is left.
