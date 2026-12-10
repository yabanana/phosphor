# WP EXCL pause notes (2026-12-07 ~10:00, branch `closure/a7-excl`)

Paused on the owner's request. Nothing was running when the pause arrived: the
last job (a one-file `build/o7` relink, see "Binary") had finished; no
heavy_lock/gpu_lock is held; no process of this worktree is alive.

## Item state

| Item | State |
|---|---|
| 1. Activation-matrix / activation-sequence rig latency robustness (held-edit deferral, bound 900, `ACTIVATION RIG TIMEOUT`, rig judges logged flips) | done, verified (4c5dda98, 3c087c7b, b9ba1fd9) |
| 2. Battery runner: every GPU correctness job inside `heavy_lock.py` weight 2, documented, mock-tested | done, verified (65a85b8f) |
| 3. Rebase onto phase/f16 b5b1e31b (OIT5 + R7) | done, complete and clean (no rebase in progress); semantic fixes folded/added: aa3d603f (fixup: `encodeFrame_` replaces the duplicate `frame_`), ad13062d (`order-grow` in `VALIDATION_STRIPPED`) |
| 4. Re-verification on the rebased binary | done except one explanation (see "Open"); the EXCL report is NOT yet updated to the rebased SHAs |

Base b5b1e31b, 39 commits; HEAD before this note b9ba1fd9. Backup of the
pre-rebase branch: `backup/a7-excl-pre-r7-rebase` = 986fb609 (local only).

## Binary

- `build/o7/phosphor` sha256 37b8bc35cbced9f08cc65f61806ec2a2649dc930d2855ca3cf2072699c1b3fee,
  `build/o7/shaders/phosphor.metallib` bde055db91941072addd334b46fce26aa1e4e875649b14f6bee91b82b0298eb4
  (recorded in `build/excl-device/binary-r7.sha256`; the archive metallib hash
  changes on every build and is not an identity). Current build/o7 = these two
  hashes, from the clean HEAD tree (C++ tree identical to a5616582/65a85b8f).
- d28d9009... (copy: scratchpad `phosphor-d28d`) was linked at 09:42 by the
  cold-edit build, which recompiled the objects the autosquash rebase had
  re-touched (identical sources). It differs from 37b8bc35 in 119 bytes
  (offset 2009 = load commands/UUID, end = code signature). Recompiling only
  `src/app/engine_f16_oit.cpp` from unchanged source gave 37b8bc35 again.

## Verified, and with which binary

- 37b8bc35 (built 09:17): warm rerun 42/42 identical toggle frames and classes
  (`build/excl-device/toggles-r7.txt` against the pre-rebase
  `toggles-before.txt`/`toggles-after.txt`,
  `build/excl-device/o7-a6v2/`), controls still fail, reclassify 1863 with
  unchanged counts and 0 changed; R7 `--debug-pipeline-delay` 200 PASS
  (flip 299->352), 1000 run-ended FAIL, 1200 bound FAIL held=900 frame=1199
  (`build/excl-device/o7-salt/delay-batch.out`, `delay1000-*`, `delay1200-bound`).
- d28d9009 + cold metallib edits: cold rig coldH PASS (OIT_SKEW_MAX edit,
  24 busy loops, weight-2 hold; compiler max 3007 ms, held 331, flip 299->481,
  `build/excl-device/o7-salt/coldH.out`); cold twin coldI O7-ACTIVATION
  (edit 100008u; compiler max 1901.8 ms, held 186, applies 1, window [149, 335],
  EXIT 0, `build/excl-device/o7-salt/coldI.out`, `verdicts.txt`).
- CPU: doctests 2071/2071 on the rebased head; test_f16_battery 182 OK (with
  outputs regenerated, then restored), test_f16_check 105, activation_gate 67,
  activation_allocations 21, lag_resets 45, heavy_lock 10, gpu_lock 13,
  closure_merge 18, battery_closure 19; plan 1263 steps (495 shared + 50
  private holds; unheld only f16_gates and the Linux check); Linux check on
  ad13062d PASS (ctest 83/83, metal_syntax_check PASS).

## Open

1. Explain d28d9009 vs 37b8bc35 (the cold runs used d28d9009), or rerun the
   cold rig and twin on 37b8bc35 so all device evidence names one binary.
2. Update `.scratch/f16/closure-a7/reports/EXCL.md` (still says "rebased
   onto phase/f16 6726069f" with pre-rebase SHAs) and commit it.
3. Hand back to the coordinator: SHAs, binary sha256, numbers, files outside
   EXCL ownership, risk (a heavy_lock weight-2 poller can lose to blocking
   gpu_lock waiters; bounded by the step timeout).

## Next steps (exact)

Scratch scripts live in the session scratchpad
`/private/tmp/claude-501/-Users-danielsan-Documents-phosphor/1597acae-cc91-42e7-b254-a2edb4a749ce/scratchpad`
(`S` below); a reboot may clear it.

1. `df -g /System/Volumes/Data` (stop below 25 GB free).
2. Optional explanation: `cmp -l $S/phosphor-d28d build/o7/phosphor`,
   `otool -l` / `otool -tV` both copies around the differing page.
3. Cold rerun on 37b8bc35: set `OIT_SKEW_MAX` in
   `shaders/transparency_lit_csm.metal` to a fresh value (e.g. 100012u), then
   `python3 -I tools/heavy_lock.py run --weight 1 --holder excl-cold -- cmake --build build/o7 --target phosphor`
   (check that phosphor is NOT relinked: its sha256 must stay 37b8bc35),
   `zsh $S/cold_rig.zsh $PWD rig coldJ-rig-load24-r7`,
   new value again (100016u) + rebuild, `zsh $S/cold_rig.zsh $PWD twin coldK-twin-load24-r7`;
   then `git checkout -- shaders/transparency_lit_csm.metal`, rebuild, and
   compare with `build/excl-device/binary-r7.sha256` (phosphor and metallib).
4. Report: `python3 -I $S/sha_map3.py $PWD .scratch/f16/closure-a7/reports/EXCL.md`,
   `python3 -I $S/report_r7.py $PWD "twin O7-ACTIVATION (<ms> ms, held <N>, window [149, <M>])"`,
   check `wc -l` <= 40, commit
   `F16.46: EXCL report for review 2 on phase/f16 b5b1e31b (WP EXCL review 2)`.
5. `git status` clean, no regenerated 46c/rows outputs committed; hand back.
