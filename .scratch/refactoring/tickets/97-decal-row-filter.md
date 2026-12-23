```json plan-ticket
{
 "id": "97",
 "title": "One decal row loop: the slot test of attached decals replaces the separate mask filter",
 "epic": "R6",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "one test pins the helper by name (T15b); it is replaced under the rule for source-text tests"
  },
  {
   "id": "54",
   "why": "it removes the keyed parameter of the same decalApply signature and call"
  },
  {
   "id": "07",
   "why": "case list and comparison against the parent revision"
  }
 ],
 "needs": [
  "gpu-window"
 ],
 "decisions": [],
 "lane": "decals",
 "owns": [
  "src/renderer/decal_apply.h",
  "shaders/decal_hook.h",
  "tests/test_decal_attach.cpp",
  "tests/test_decal_probe.cpp",
  "tools/test_f16_decal_module.py"
 ],
 "shares": [
  "src/renderer/decal_apply.h",
  "shaders/decal_hook.h",
  "tests/test_decal_attach.cpp",
  "tests/test_decal_probe.cpp",
  "tools/test_f16_decal_module.py"
 ],
 "anchors": [
  {
   "file": "src/renderer/decal_apply.h",
   "find": "DECAL_APPLY_FN DecalMaskPair decalSlotMask(",
   "why": "the helper to delete"
  },
  {
   "file": "src/renderer/decal_apply.h",
   "find": "if ((row.flags & DECAL_VISIT_CHANNELS) == 0u) continue;",
   "why": "the slot test goes right before this line"
  },
  {
   "file": "shaders/decal_hook.h",
   "find": "const DecalMaskPair mask = decalSlotMask(",
   "why": "the call that visits every row before the empty-mask return"
  },
  {
   "file": "tests/test_decal_attach.cpp",
   "find": "if (countOf(code, \"decalSlotMask(\") != 1) problems.emplace_back(\"decalSlotMask count\");",
   "why": "the test that requires the helper by name"
  },
  {
   "file": "tools/test_f16_decal_module.py",
   "find": "LOOP_CALL = ",
   "why": "the exact text of the hook call, compared in the preprocessed modules"
  }
 ],
 "tests": [
  {
   "id": "rf.97.slot-test-in-loop",
   "level": "L1",
   "mutant": "compare row.instanceSlot without testing DECAL_FLAG_ATTACHED: free rows (slot 0xFFFFFFFF) disappear from every pixel"
  }
 ],
 "gates": [
  {
   "id": "RF97-1",
   "level": "L2",
   "metric": "pixels of the attached-decal cases (tools/decal_check.sh: attach, order, order-swapped, attached-*) against the parent revision, captured with the case list of ticket 07 plus these rigs",
   "threshold": "0 different pixels",
   "control": "--debug-decals-corrupt attach must change pixels"
  }
 ],
 "state": "draft",
 "size_waiver": "one constant of a Python test (the exact text of the hook call) must change in the same commit as the call"
}
```

## Classification
- L11-02 · S3 · P2 · behaviour-preserving simplification · certainty: proved on a model for the visited rows.

## Objective
One loop decides which rows a pixel uses, and the second pass over the whole table is deleted.

## Evidence
- `src/renderer/decal_apply.h:369-391`, `decalSlotMask`: a loop over `min(count, DECAL_MAX)` rows that clears mask bits. `decalApply` (`:412-443`) then loops over the remaining bits with the same bound.
- `shaders/decal_hook.h:21-23` calls it before the return for an empty mask, so with one attached row in the scene every shaded pixel scans the table.
- The reason for the second loop is a test: `decal_apply.h:373` says that it avoids a second bit scan because T11 (`tests/test_decal_texture.cpp:1020`) allows one per file. `tests/test_decal_attach.cpp:1266-1274` then requires the helper by name.
- Equivalence: `../proofs/L11-slot-filter.cpp`, 3,670,016 exhaustive cases (up to 6 rows, at the start of the table and across the two mask words), 0 differences between "filter, then loop" and "test inside the loop". Control without a filter: 1,122,798 differences.

## Contracts
- An attached row affects only pixels whose instance slot equals its `instanceSlot`; free rows affect every covered pixel.
- The test is active only with `DECAL_FRAME_FLAG_SLOT_TEST` (clear without attached rows and under `--debug-decals-corrupt attach`).
- Rows are blended in table order. A set bit at or beyond `min(count, DECAL_MAX)` ends the loop before any read of that row.
- A pixel with no applied row keeps its parameters bit for bit, and `shade` is the zero `DecalShade`.
- The quad-derivatives control (`shaders/visibility_resolve.metal:549`) calls the loop with the unfiltered mask today and keeps doing so.

## Solution
Two trailing parameters with defaults on `decalApply`: `u32 instanceSlot = 0u, bool slotTest = false`. Right after `const DECAL_APPLY_DEV GPUDecal& row = rows[i];`:
```
if (slotTest && (row.flags & DECAL_FLAG_ATTACHED) != 0u && row.instanceSlot != instanceSlot) continue;
```
The hook reads the raw mask, returns when it is empty, and passes `in.instanceSlot, (f.flags & DECAL_FRAME_FLAG_SLOT_TEST) != 0u`. Delete `decalSlotMask` and correct the comments that name it.

Rejected: return on an empty mask before the filter. The file keeps two loops with the same bound and the scan stays on covered pixels.

## Removable
- `decalSlotMask` with its comment, 23 lines; one loop, one word and bit selection, one bound check. Added: 1 line, 2 parameters.

## Callers, dependencies, risks
- Callers of `decalSlotMask`: the hook and T3 of `tests/test_decal_attach.cpp`. Other callers of `decalApply` do not change.
- A pixel whose mask holds only foreign attached rows now computes the plane gradients before it finds nothing to apply; empty pixels no longer scan the table. No time is claimed.

## Metrics
- Loops over rows in `decal_apply.h`: 2 → 1. Lines: −22. Compare with `./phosphor quality diff --base`.

## Steps
### Step 1 — Test the loop itself
- **Do:** add the two parameters, ignored. In `tests/test_decal_attach.cpp` turn T3 (`:288-356`) into `rf.97.slot-test-in-loop`: same rows and the same 10,000 random cases; compare `decalApply` with `slotTest = true` on the raw mask with `decalApply` without it on the mask of the test's own `referenceSlotMask`: surface, `applied` and `shade`, bit for bit. Keep the bound case: count 2, bit 2 set, a visible row 2: `applied == 0`. Keep the check `applied > 0`.
- **Red:** the build succeeds and the random cases report mismatches.
- **Green:** none; record the mismatch count.
- **Stop if:** no random case applies a row.

### Step 2 — Move the test, delete the helper
- **Do:** add the `continue` line, change the hook, delete `decalSlotMask`. T15b keeps its check on the frame flag and drops the helper's name. Update the call text at `tests/test_decal_probe.cpp:1484` (if ticket 54 left it) and `LOOP_CALL` in `tools/test_f16_decal_module.py`.
- **Green:** the case passes; T11 passes unchanged.
- **Stop if:** an expected value of another decal test must change.

## Verification
- Formal: the exhaustive model above. Assumption: both forms visit rows in ascending bit order, which the loop keeps.
- CPU: full `phosphor_tests`; ctests labelled `f16` (MSL syntax of the decal modules and the Python module test).
- Device, coordinator: RF97-1 with API validation.

## Done when
- `build/tests/phosphor_tests -tc="rf.97.*"` reports 1 case passed; `ctest --test-dir build -L f16` passes.
- `rg -n "decalSlotMask" src shaders tests tools` prints nothing.
- RF97-1 passes.

## Rollback
Revert the commit: helper, hook call and tests go back together.

## Out of scope
- Timing of the filter with 64 rows: not promoted, recorded as P2 in `../review/L11.md`.
- History key and test-only functions of the header: ticket 54.

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `rf.97.slot-test-in-loop`, mismatches against `referenceSlotMask`.
- Command that proves it: `build/tests/phosphor_tests -tc="rf.97.*"`.
- Stops: vacuous random cases; a changed expected value; a different pixel.
