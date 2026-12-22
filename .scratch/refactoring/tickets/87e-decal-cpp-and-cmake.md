# 87e — Decal C++ tests check behaviour, and their CMake files are one

Continues [87a](87a-decal-tool-table.md), whose contract, watch-outs and stop rule apply. `mask` is the finished example: same table, same wrapper, same fake renderer, same mutant table.

## Steps
1. C++ decal tests that read shader or product text: delete one only after a behaviour check kills the same mutant. Otherwise keep the text check once and say why.
2. Merge the decal `tests/f16/*.cmake` files that differ only by names. The list of registered tests stays the same, except for declared renames.
3. Count with `.scratch/refactoring/proofs/count_code.py` at `f8f7df38` and at the end of this ticket: tools, Python tests, C++ tests. Put the table in the report, with the part that is deleted duplication. The owner decides from it about the other tool families: do not extrapolate.

## Done when
The decal tests pass, each mutant named in the deleted tests is killed by a remaining one, and the table is in the report.
