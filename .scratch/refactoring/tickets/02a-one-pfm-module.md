```json plan-ticket
{
 "id": "02a",
 "title": "One reader and one writer for PFM captures in the tools",
 "epic": "R0",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "tools",
 "owns": ["tools/pfm.py","tools/test_pfm.py","tools/f12_reference.py","tools/temporal_light_metrics.py","tools/f16_reference.py","tools/f16_particles_reference.py","tools/f15_unlit_lights_check.py","tools/f15_permutations.py","tools/f15_reflection_bounce_check.py","tools/f15_gi_glass_shadow_check.py","tools/f15_clip_check.py","tools/f16_clip_check.py","tools/f16_guide_capture_check.py","tools/f16_decal_check.py","tests/CMakeLists.txt"],
 "shares": ["tests/CMakeLists.txt"],
 "size_waiver": "twelve scripts each lose one local parser for the same format; a smaller ticket would leave two rules in force",
 "anchors": [
  {"file":"tools/f12_reference.py","find":"def read_pfm(path):","why":"reader imported by most F12-F16 references"},
  {"file":"tools/temporal_light_metrics.py","find":"def read_pfm(path):","why":"second reader with importers"},
  {"file":"tools/f16_clip_check.py","find":"def read_pfm_raw(path):","why":"accepts a truncated file"},
  {"file":"tools/f15_unlit_lights_check.py","find":"def read_pfm(path):","why":"accepts a truncated file"},
  {"file":"tools/f16_reference.py","find":"def _decal_read_pfm(path):","why":"second copy inside one file"}
 ],
 "tests": [
  {"id":"rf.02a.rows","level":"L1","mutant":"return the rows in file order: the top pixel of the two-row literal file becomes 1,2,3 instead of 4,5,6"},
  {"id":"rf.02a.refusals","level":"L1","mutant":"compare the payload length with >= 0 instead of the exact size: the truncated literal file is accepted"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification

| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L12-12 | S3 | P2 | contract change for malformed files only; valid captures give the same numbers | empirical: 18 readers run on six small files |

## Objective
Every live tool gives the same pixels for the same PFM file, or refuses it.

## Evidence
- `tools/` holds 19 definitions named `read_pfm*` and 16 named `write_pfm*`; `f16_reference.py:978` has a twentieth reader. One of the 19, in `f13_reference_clip.py:290`, only wraps another. Ten of the 16 writers are in tests.
- **Truncated file** (half of the payload missing): accepted without error by `f15_unlit_lights_check.py:161`, `f15_clip_check.py:245`, `f16_clip_check.py:122`, `f15_permutations.py:161` and `f15_coat_only_check.py:30`. The others refuse it.
- **Scale -2**: doubled by `f12_reference`, `temporal_light_metrics`, `f10_quality` and `f11_energy_check`; ignored by six f15 readers and `f16_clip_check`; refused by the other f16 and the f17 readers.
- **Big-endian file**: the two `read_pfm_raw` functions return meaningless numbers.
- **Row order**: `f15_unlit_lights_check`, `f15_coat_only_check` and the raw readers return the bottom row first, the others the top row.
- **No recorded result changes.** The 3,291 PFM files found under the local checkout and its worktrees all have the magic `PF`, scale `-1.0` and an exact payload. The engine (`src/renderer/offline_reference.cpp:119`) and every writer in `tools/` write `-1.0`. Files deleted earlier could not be checked.

## Contracts
- Accepted: `PF`, positive size, scale equal to -1, exact payload. Everything else raises `ValueError` with the path.
- Result: width, height and RGB float32 values, top row first.
- The module does not judge values. Readers that refuse non-finite pixels today keep that check, because some gates count such pixels.
- Standard library only: several callers run without numpy.
- Tests that write PFM bytes by hand stay independent: they protect the row order of the shared module.

## Solution
`tools/pfm.py` with `parse(data, name)`, `read(path)` and `write(path, width, height, pixels)`. `f12_reference.read_pfm`, `temporal_light_metrics.read_pfm` and `f16_reference.read_pfm` keep name, return type and exception type as thin adapters, so their importers do not change. The other scripts call the module.

Rejected: honouring the scale as a factor. No writer uses it, and it is the rule on which the tools disagree.

Rejected: replacing the writers in tests. A shared error in reader and writer would cancel out.

## Removable
Nine local parsers and the second reader in `f16_reference.py`; the parsing code in the three adapters. Lines: not quantified.

## Callers, dependencies, risks
- About 25 scripts import the reader or writer of `f12_reference` or `temporal_light_metrics`; the adapters protect them.
- Risk: the clip checks keep partial sums as `.npy` files in the old row order. A run started before this ticket must not be resumed after it.
- Risk: `f15_unlit_lights_check` uses pixel positions; its row order changes and its region code must follow.

## Metrics
- Initial: 19 functions that parse the format. Target: 1 for the live tools; 6 remain, listed in Out of scope. Count with `rg "def .*read_pfm" tools`.

## Steps
### Step 1 — The module
- **Do:** write `tools/test_pfm.py` first, from literal bytes: canonical, truncated, padded, scale -2, big-endian, `Pf`, zero width. Register it in CTest.
- **Red:** with a stub that returns the rows in file order and checks nothing, `rf.02a.rows` and `rf.02a.refusals` fail.
- **Green:** both pass; `read` after `write` returns the same values.
- **Stop if:** a live writer produces a header the module refuses.

### Step 2 — The adapters
- **Do:** make the three imported readers call the module and keep their own value checks.
- **Red:** the file with scale -2 through `temporal_light_metrics.read_pfm` still gives doubled values; the test expects a refusal.
- **Green:** the existing tests of the three modules pass without edits.
- **Stop if:** an existing test expects a scale other than -1 to be accepted.

### Step 3 — The remaining live scripts
- **Do:** convert one script per commit and delete its parser. For each, compare the output of its reader on one local capture before and after.
- **Red:** the truncated file through `f16_clip_check.read_pfm_raw` is still accepted; the test expects a refusal.
- **Green:** equal values for the capture, after the declared change of row order.
- **Stop if:** a script's verdict on an existing capture changes.

## Verification
- CPU only: `tools/test_pfm.py` and the existing Python tests. Formal proof: not applicable; the refusal rules are a finite list, each with a file. Device: none.

## Done when
- `python3 -I tools/test_pfm.py` and `ctest --test-dir build` exit 0.
- `rg "def .*read_pfm" tools` shows only the three adapters and the six readers listed below, plus the wrapper in `f13_reference_clip.py`.

## Rollback
Each conversion reverts alone; the module goes last.

## Out of scope
- `f10_quality.py`, `f11_energy_check.py`, `f15_coat_only_check.py`: no gate reaches them; 98 decides whether they stay.
- `f17_check.py` and `f17_accumulate.py`: active F17 tools, already strict; follow-up of this ticket after F17. `f16_battery/patches/run_controls.py`: a recorded patch that must stay self-contained.

## Cold-read answer key
- Files touched: the fifteen owned files.
- First red test: `rf.02a.rows` fails because the stub returns the bottom row first.
- Command: `python3 -I tools/test_pfm.py`.
- Stops: refused live header, changed verdict, test that needs another scale.
