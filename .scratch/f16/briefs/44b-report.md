# 44b report

Status: written (ready script GREEN at 88996f8226).

Step 0: all checks passed. `// 44A-BRANCH` 1, `static bool shadowTransmitCutOut(` 1, `extensionIndex != MATERIAL_EXTENSION_INVALID;` 1; 44a merge = `2ad8f60a 44a: merge inherited defect D01, CSM masked transmissive casters (written, not verified)`. All 14 anchors found once at the quoted lines (material_support.cpp 141/147/149/150/156 (148 is the long CSM line), reflections.metal 416, shadows.metal 565, feature_pipelines.h 96, transmission_route.h 5-6, test 283/285, rt_common.h 47/60). No line drift.

Steps:
1. Red commit ba952910: items 6 (a)(b), 7, 8. `--red` recorded 1 failing test (phosphor_tests). The failure messages were not printed by the script and I did not rerun the binary on the red tree (not captured: failing messages unavailable).
2. Edits commit 88996f82: items 1-5. `git diff -U0` shows 7 hunks, 11 removed / 14 added (reflections 1/1, shadows 1/1, feature_pipelines 1/1, material_support 1/1, 4/6, 1/2, transmission_route 2/2). `rg -n "124-byte" shaders src` prints nothing. Built `phosphor` (metallib) and `phosphor_tests`. `-tc="F16 44b*,F16 03 support*"`: 9 cases, 107 assertions, all passed.
3. Green: ready script `f16_ticket_ready 44b: GREEN at 88996f8226` (lint, tidy, build, ctest release and asan, shader syntax check all ran).

Deviations: none. Test lines changed outside additions: only tests/test_f16_support_table.cpp 283-285 (allowed). Not sure: the red failure messages are not quoted (see above). Rules broken: none.

Needs the GPU: `visual_check` 0 px against `build/reference-f16-base`, `tools/f16_exact.sh` 5 PFM cmp-identical, glass-receiver `cache@csm` case and controls (R10), metallib identity on device (AIR gate).

The identity battery and the glass-receiver cache@csm case are the orchestrator's.
