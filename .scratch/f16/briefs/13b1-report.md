# Brief 13b1 report (runner side of ticket 13b, OVF-1)

Status: written (ready script GREEN at af702b4842). No GPU process was run.

Step 0: all checks matched. `pending:OVF-1:13b` at 04.py:70; 13b.py absent; `transparencyIndexedDesc` present
(transparency_pass_rules.h:87); `CHECK(withScene ==` at line 789 with N = 40; `tools/f16_keys/11.py` exists (11b merged,
`oit-quads` active); no `@generated` elsewhere; `ovf1.unlit_ulp` = 0.

Steps:
- 1 red, commit 64758ff3: `tests/f16/13b1.cmake`, `tools/test_f16_keys_13b.py` (19 tests, cases a-i), line 789 changed to
  `== 56` (N + 16) with the comment suffix. `--red` recorded 2 failing tests at 64758ff3cd. Failure messages (direct run of the
  Python test, 14 errors and 5 failures): `FileNotFoundError: ... tools/f16_keys/13b.py` (module load in Evaluators.setUp);
  `AssertionError: 'pending:OVF-1:13b' not found in {'pending:PAR-3:34', ...}` (registry retired set); third:
  `RegistryError`/unknown key `oit-planes-1@ovf` (assertion output ending `: oit-planes-1@ovf`).
- 2 module, commit af702b48: `tools/f16_keys/13b.py` exactly as item 1. Python test 19/19 OK; `phosphor_tests -tc="F16 04*"`
  20 test cases, 1707 assertions passed (count line 56).
- 3 green: ready script GREEN at af702b4842; report committed after.

Deviations: none. Test (a) control branch: 11.py exists, so `oit-quads` is asserted "active".

Not sure of: nothing flagged. The reason text of the missing-key checks relies on the path containing the sanitized key name
(asserted in test e).

Orchestrator device commands as implemented: keys `oit-planes-{1..4}@ovf`, `oit-occluded@ovf`, `oit-quads/order=sorted@ovf`
(kind `ovf-pair`), run first without and then with `--variant overflow` into the same `--out`, plus the support keys
(`<rig>@overflow-opaque`, `oit-quads@generated`, `oit-planes-4/bg=1`, `oit-quads/bg=1`, `oit-planes-4/light=1`,
`oit-planes-4/light=1/bg=1`; `oit-occluded/bg=1` is 04's). Control capture adds `--debug-transparency-corrupt overflow-opaque`
before `--capture-linear`.

Needs the GPU (cannot check): every capture and verdict on a real build; the precondition on the three backgrounds; OVF-1 0 ULP
on the five rigs; each `overflow-opaque` control differing from the meshlet capture and logging 13a's control line; no
`overflow skip not served` line in rig and background overflow logs; the R9 gate and its `generated-order` control
(F16-S2: 0.28 vs 0.004-0.006); forced-overflow validity of every capture (`overflow_problems`); `--family apple9` byte identity.

Ready output:
```
f16_ticket_ready 13b1: GREEN at af702b4842
```
Rules broken: none.
