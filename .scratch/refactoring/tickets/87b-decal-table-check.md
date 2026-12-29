# 87b — Move the decal check family into the table

Continues [87a](87a-decal-tool-table.md), whose contract, watch-outs and stop rule apply. `mask` is the finished example: same table, same wrapper, same fake renderer, same mutant table.

## Steps
1. Extend the parity oracle to `tools/f16_decal_check.py`: command lines and verdicts of the old tool on canned runs, for every case and mutant, outside the repository.
2. Move the family into `tools/decal_check.py`. The other four tools import its run executor: put what they share in `tools/capture_run.py` or `tools/decal_check.py`, once.
3. Delete the old tool, its wrapper, its test and its typed key table. Update the callers: battery, manifests, sweep, `tools/f16_gpu_process_set.json`, `tests/f16/*.cmake`, documents.

## Done when
The oracle has 0 differences, and every defect that the old test caught is a row of the mutant table.
