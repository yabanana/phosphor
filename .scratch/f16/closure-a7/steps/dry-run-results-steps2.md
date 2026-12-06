Dry run of the fragment STEPS2 (14 steps) through the driver's own executor (`dry_run.py`, 2026-12-06, device: Apple M5 Max), inside `python3 -I tools/gpu_lock.py` with a private inner lock file; builds through `heavy_lock.py run --weight 1`. The two variant binaries were built beforehand (what WP BAT's `prebuild` does for a patch-run): the final tree with `-DPHOSPHOR_METALFX_DENOISED_FACTORY=ON` (in place, incremental, 120 compile steps) and the marker `pre-09b-fix` (67d649d4) with `tools/f16_battery/patches/20a-denoised-factory.patch` applied and the `f16-reference` preset. The `patch-run` entries ran as plain steps on those binaries (this worktree's driver predates `patch-run`; the fragment itself was validated with WP BAT's driver, 0 problems).

| box | step | verdict | exit | evidence (last log line) |
|---|---|---|---|---|
| 04:272 | 04-red-literal (marker pre-09b, `--expect red`, the marker's own tools) | PASS | 0 | EXPECTED_RED_CONFIRMED (exit 0): ten gated keys pending and failing, thirteen support captures |
| 04:272 | 04-red-literal-res | PASS | 0 | gated keys 10, pending and failing as asserted 10, support 13; 23 reports with 0 fallback draws |
| 20a:80 | 20a-gate (gate 20A1-DENOISED, `f16_check --expect green --only reactive-pane-denoised`) | PASS | 0 | GREEN (exit 0), control reactive-off included |
| 20a:80 | 20a-rig (`f16_reactive_check.sh BIN OUT pane-denoised`) | PASS | 0 | reactive rig pane-denoised: gate met |
| 20a:80 | 20a-ctl (`--control reactive-off`) | PASS | 1 | gate failed: the control fails the gate, as it must (not_one 67973 of 67973 pane pixels) |
| 20a:80 | 20a-ready (three report.json) | PASS | 0 | denoise_effective metalfx, 11 native frames, 1 factory request, empty fallback |
| 09a:121 | 09a-fallback-run (marker pre-09b-fix, `--lighting-denoise metalfx`) | PASS | 1 | RED (exit 1) by design |
| 09a:121 | 09a-fallback | PASS | 0 | custom, 0 native frames, UnqualifiedRadiometricDomain on all four rigs |
| 09a:121 | 09a-native (marker pre-09b-fix + patch, 300 frames, native diagnostic) | PASS | 1 | RED (exit 1) by design |
| 09a:121 | 09a-native-planes | PASS | 0 | 1 / 1 byte-identical |
| 09a:121 | 09a-native-quads | PASS | 0 | 1 / 1 byte-identical |
| 09a:121 | 09a-native-ready | PASS | 0 | four rigs metalfx, 234 to 288 native frames, 0 fallback draws |
| 09a:121 | 09a-native-ctl (final tree + patch, same captures) | PASS | 0 | GREEN (exit 0) |
| 09a:121 | 09a-native-ctl-neq | PASS | 0 | each rig differs from its /bg=1 twin (cmp exit 1) with the scaler Ready |

First session: 10 of 14 steps PASS; the four others failed for harness reasons and passed in the second session (the marker folder of the variant tree lacked the driver's `build/release` link; the control's capture set lacked the `oit-backdrop` reference the rigs need). Every step's judge was also run offline against a deliberately wrong input and failed (a doctored results.json for the red run, a custom-fallback report for the ready step).
