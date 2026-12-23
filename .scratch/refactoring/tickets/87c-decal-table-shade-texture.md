# 87c — Move the decal shade and texture families into the table

Continues [87a](87a-decal-tool-table.md), whose contract, watch-outs and stop rule apply. `mask` is the finished example: same table, same wrapper, same fake renderer, same mutant table.

## Steps
As 87b, for `tools/f16_decal_shade_check.py` and `tools/f16_decal_texture_check.py`: one commit per family, oracle first.

## Done when
The oracle has 0 differences for both families, and their old tools, wrappers, tests and typed key tables are gone.
