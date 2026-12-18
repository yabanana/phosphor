# Report 09c (runner side of ticket 09b): the OIT-1 / OIT-2 keys module

Status: written. Ready script GREEN at 2968fe65e9. Nothing ran on a GPU.

## Commits
- Step 0 (no commit): `rg` found `return transparentListWanted(facts);` at `src/renderer/transparent_list.cpp:72`.
- Step 1, red: 99cfeb44 (`tests/f16/09c.cmake`, `tools/test_f16_keys_09b.py`, cases a-f). `--red` recorded "1 failing tests at 99cfeb4447". Two failing messages (from the direct Python run of the same tree):
  1. (a) `AssertionError: 'oit-planes-1' not found in {...activated...}`
  2. (d) `FileNotFoundError: ... tools/f16_keys/09b.py` (the copy source is missing); (e) `'# oit-planes-1: active (ticket 09b, gate OIT-1)' not found in ['# oit-planes-1: pending (ticket 09b, gate OIT-1)', ...]`. (f) passed, as the brief says.
- Step 2: 2968fe65 (`tools/f16_keys/09b.py`, only `KEYS = {}` between the markers). Python test 7/7 OK. ctest of the 11 registry consumers (the brief's regex; the `rg` re-listing found the same set): 100% passed.
- Step 3: this report.

## Plan lines asserted (case e, f)
- `# <key>: active (ticket 09b, gate OIT-1)` for oit-planes-1..4 and oit-occluded, with the typed capture literal (scene, 8 frames, warmup 0, 1280x720, `--rt off`, `--pipeline-sync`, no extra option, folder `<resolved tmp>/<sanitized key>`).
- `# oit-planes-4@orders: active (ticket 09b, gate OIT-2)`, no `capture` entry, plan order `[orders, oit-planes-4, 6 order keys, oit-planes-4/dup=1]`; order keys carry `--debug-oit-order reversed` / `shuffle:1..5` right after `--transparency on`; dup has its own scene.
- `# oit-backdrop: support (ticket 04, gate None)` and `# oit-occluded/bg=1: support (ticket 04, gate None)`.

## Deviations
- None. Case (c) also asserts no 09b key is activated without the module.
- Rule breaches: none known.

## Needs the GPU (item 5)
The captures and their evaluation by 05's `oit-blend` kind (OIT-1 and OIT-2 met on the device), which need the engine side (briefs 09b, 09b1) and a GPU; the orchestrator selects each of the six keys plus `--only oit-backdrop --only oit-occluded/bg=1`. The assumptions at the end of the brief's orchestrator procedure (rigs draw the transparent list and match the backdrop captures; unlit pipeline final under `--pipeline-sync`; `PIPELINES ... (draws 0)` log line; frame-7 snapshot reads cleanly; `--debug-oit-order` really permutes submission; exact-tie count 0 on `oit-planes-4`) are unchecked.

## Ready output (tail)
```
f16_ticket_ready: 11:44:10 ctest asan
f16_ticket_ready: 11:49:27 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 09c: GREEN at 2968fe65e9
```
