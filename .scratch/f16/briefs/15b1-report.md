# Report 15b1

Status: written (ready script result below; see final message for the recorded output).

Commits: red 1abfbdfd (count 121, C1 doctest, 15b Python test, 15b1.cmake, 15a LIT-2 row lines); code 7236aae9 (tools/f16_keys/15b.py).

Red (`--red` recorded 3 failing tests at 1abfbdfd): phosphor_tests, f16_keys_15b_python, f16_keys_15a_python. Individual failure messages were not inspected (the ready script printed only the count).

Green: f16_keys_15b_python 9 tests OK, f16_keys_15a_python 14 tests OK (run through the uv command line). Typed values matched: unoccluded_pixels 125532, max 0.004.

Deviations: none. CSM_EXTRA is defined as a module constant but the key lines spell it out (as the brief says), so it is unused.

Not sure of: the C1 doctest numbers (12.22-12.23, 11.0-11.01, 3.3-6.7, indices) are verified only by the ready script run.

Orchestrator device commands: the final battery of brief 15b (`--only lit-shadow@csm`, `--family apple9 --only lit-shadow@csm`, `--validate --only lit-shadow@csm`).

Needs the GPU: all seven keys' captures, LIT-2, the precondition and determinism on real captures.
