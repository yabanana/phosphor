# TINY report (F16 closure attempt 7, branch closure/a7-tiny, ticket 22 boxes 22:179 and 22:213)

Commits (all on closure/a7-tiny, `git log phase/f16..closure/a7-tiny`): F16.22 rig + band judging + quiet-gate attribution; F16.22 allocation
check; F16.22 step fragments + this report.  Nothing pushed.  No timing verdict is claimed; the dry runs below are functional.

1. WindowServer hypothesis (task 1), PARTIALLY confirmed.  Under heavy lock weight 2, `top -l` sampling of WindowServer around single runs
   (scratchpad `tiny/dry1.out`): the windowed rig (no --offscreen, --no-vsync) is display-paced at 120.0 fps (offscreen: 1500-1800 fps), its GPU
   clocks flip between two states (rig fps flipped 7x inside one window), WindowServer 17-18 % vs 16 % idle (+1-2 points).  The 50-57 % of
   24.22.a8 was NOT reproduced in two dry runs; WS 50 % appeared in offscreen windows only while other agents' processes were busy.  So the
   windowed rig is the biased, display-coupled part (removed by R27); the WS spike itself is not proven self-inflicted.
2. Rig (box 22:179): `tools/testdata/f16_tiny_quad_scene_args.txt` now carries `--offscreen`; `tools/f16_band.py` refuses a scene or arm
   without it (Directive R27, exit 2, `--allow-windowed` lifts it).  Each arm also runs `--debug-gpu-cost 1500` (known 1.05 ms compute pass, R18
   allows it): it saturates the GPU so the clock state is equal in all arms.  New judging options: `--sum-passes` (exclusive GPU time of the
   F16 units = Transparency + Transparency composite, decision 13's primary statistic), `--with-frame` (the ticket's frame p50 delta as a second
   row; both must be met), `--memory-budget-mib 20`, `--aa aa` (A/A arm; |aa-bg| >= budget/3 -> VOID, exit 7, ticket 45 rule), `--controls-apart`
   (the control, +1040 known cost = about +0.72 ms, is judged on the frame row only, must be OUTSIDE the budget, exit 3 otherwise).
   `tools/quiet_gate.py` records who was busy during renderer runs vs between them and the band prints `attribution:`; `disturbed` is never
   relaxed (a busy machine still voids the window, exit 7).  Dry run 3 of the exact command (scratchpad `tiny/dry3.out`, `tiny/dry3-band`) ended
   VOID exit 7 because another agent's python3 (61 %) ran during it: the gate worked.  Re-summarized WITHOUT the quiet record, functional only:
   frame delta quad-bg +0.148 ms (spread 0.004), unit sum +0.092 ms, memory +5.9 MiB, A/A +0.001 ms, control +0.724 ms detected (5 replicas).
3. Box 22:213: `tools/f16_activation_allocations.py` (declared / runtime), judged on real final-battery files
   (`build/f16-final-a6/f16-check/a1/activation-hitch*`): declared met (0), runtime met (31 = 30 at frame 149 + 1 at 151, first activation
   window [149,151]); controls exit 1: declared judged as runtime, runtime judged as declared, and 6.22c.d1's `--warmup 0` report (15).
   Engine lists frame indices, not labels (the ticket text says "labels"): the tool prints each with its measured index.
4. Tests (stdlib, run with `python3 -I`): test_f16_band 61 ok, test_quiet_gate 19 ok, test_f16_absence 27 ok, test_f16_costs 26 ok,
   test_f16_activation_allocations 21 ok (ctest entry `f16_activation_allocations_python` in `tests/f16/22d.cmake`), test_f16_activation_gate 50,
   test_f16_battery 107, manifest/reader suites ok (manifest_c needs `uv run --with numpy`).  Negative controls in the band tests: noisy A/A
   (exit 7), control inside (exit 3), windowed scene (exit 2), unit in a forbidden arm (exit 6), memory over budget (exit 1).
5. Step fragments `.scratch/f16/closure-a7/steps/TINY.json` + `TINY.md` (validated 0 problems with check-manifest --brief 22 on a scratch merge):
   `22.a8r` (replaces literal 22.a8, which stays superseded), `22.alloc-declared`, `22.alloc-runtime`, `22.alloc-ctl-runtime`,
   `22.alloc-ctl-declared`, `22.alloc-ctl-warmup0`.  TINY.md headings are `###` so BAT can splice it into the `22.md` procedure text.
6. EXACT COMMAND for the quiet window (orchestrator; takes the heavy lock itself; B = phosphor binary of the final build; run from the repo root):
   `python3 -I tools/f16_band.py run --out <OUT> --scene-args tools/testdata/f16_tiny_quad_scene_args.txt --arm bg=$B,--material-scenario,tiny-quad/bg=1,--debug-gpu-cost,1500 --arm aa=$B,--material-scenario,tiny-quad/bg=1,--debug-gpu-cost,1500 --arm quad=$B,--material-scenario,tiny-quad,--debug-gpu-cost,1500 --arm ctl=$B,--material-scenario,tiny-quad/bg=1,--debug-gpu-cost,2540 --statistic p50 --budget-ms 0.40 --pass Transparency --pass "Transparency composite" --sum-passes --with-frame --memory-budget-mib 20 --aa aa --control ctl --controls-apart --forbid-pass bg=Transparency --forbid-pass "bg=Transparency composite" --forbid-pass aa=Transparency --forbid-pass "aa=Transparency composite" --forbid-pass ctl=Transparency --forbid-pass "ctl=Transparency composite"`
   Exit 0 = met (box 22:179 closes), 1 exceeded, 3 control inside, 6 invalid, 7 void (noise or busy machine: repeat), 75 no quiet window.
   Re-read an old window with `python3 -I tools/f16_band.py summarize --out <OUT>` (options are stored in meta.json).
7. Open: box 22:179 stays unticked until that command runs in a quiet window (exit 0).  The attribution cannot prove causation for a foreign
   process busy only during runs (it says so).  Outside ownership: tools/quiet_gate.py, tools/test_f16_absence.py (band scene args test),
   tools/test_quiet_gate.py, tools/f16_activation_allocations.py (+ test, tests/f16/22d.cmake), tools/f16_battery.py (one NONE_TOOLS entry so the
   allocation steps classify; BAT may see a trivial one-line conflict).
