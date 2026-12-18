# TINY: procedure text of the step fragments `TINY.json` (ticket 22, closure round attempt 7)

Boxes closed: 22:179 (budget "Transparency pass present, negligible coverage (one 64x64 px blended quad) <= 0.40 ms, <= 20 MiB on
tiny-quad") and 22:213 (box "GPU allocations during measured frames: 0 on declared=1; on the run-time case only at the first activation,
listed with their labels/frame index").  Both steps below replace nothing else; the literal 22.a8 argv is superseded by 22.a8r.

### Tiny-quad budget window (22.a8r)

Why 22.a8 was VOID three times: the rig ran windowed (no `--offscreen`), so the run was paced by the display and the clocks flipped between
two states while WindowServer sat at 50-57 % CPU, and the quiet gate (correctly) refused the window.  Directive R27: a timing window never
presents; `tools/f16_band.py` refuses a scene without `--offscreen` (exit 2) and `tools/testdata/f16_tiny_quad_scene_args.txt` carries it.

Orchestrator procedure of the quiet window (one heavy-lock weight-2 job, nothing else running; the band tool takes the lock itself):

    python3 -I tools/f16_band.py run --out <OUT> --scene-args tools/testdata/f16_tiny_quad_scene_args.txt
      --arm bg=<BIN>,--material-scenario,tiny-quad/bg=1,--debug-gpu-cost,1500
      --arm aa=<BIN>,--material-scenario,tiny-quad/bg=1,--debug-gpu-cost,1500
      --arm quad=<BIN>,--material-scenario,tiny-quad,--debug-gpu-cost,1500
      --arm ctl=<BIN>,--material-scenario,tiny-quad/bg=1,--debug-gpu-cost,2540
      --statistic p50 --budget-ms 0.40 --pass Transparency --pass "Transparency composite" --sum-passes --with-frame
      --memory-budget-mib 20 --aa aa --control ctl --controls-apart
      --forbid-pass bg=Transparency --forbid-pass "bg=Transparency composite" --forbid-pass aa=Transparency
      --forbid-pass "aa=Transparency composite" --forbid-pass ctl=Transparency --forbid-pass "ctl=Transparency composite"

Design (decision 13: the exclusive GPU time of the F16 units is the primary statistic, the quiet gate attributes a busy machine and never
relaxes it):

- `--offscreen` rig: no present, no display pacing, no compositor coupling; the only judged load is the engine's own.
- `--debug-gpu-cost 1500` in every arm: a known 1.05 ms compute pass saturates the GPU (the tiny rig is CPU-bound, duty about 50 %, clocks
  bimodal), so the clock state is the same in all arms; the A/A delta of two identical arms is then about 0.002 ms.
- Judged rows (each: median over 5 paired replicas of arm minus `bg`, budget 0.40 ms): `frame GPU time (p50)` (the ticket's own
  statistic) and `pass sum 'Transparency' + 'Transparency composite' (p50)` (the exclusive GPU time of the F16 units).  Both must be met.
- `--memory-budget-mib 20`: sum over the report's memory categories of the quad arm minus `bg`, median over replicas, at most 20 MiB.
- `--aa aa`: an arm identical to `bg`; its delta must stay below one third of the budget (ticket 45's noise rule, 0.133 ms), else the window
  is `VOID (A/A noise)` (exit 7) and is repeated, never judged.
- `--control ctl --controls-apart`: the known cost raised by 1040 (about +0.72 ms) is judged on the frame row only and must be OUTSIDE the
  budget (detected, exit 3 otherwise); on the unit-sum row it is printed, not judged (the known cost is not a Transparency unit).
- `--forbid-pass`: the arms that must not own a Transparency unit (`bg`, `aa`, `ctl` are the bg=1 twin) fail the window as invalid (exit 6)
  when the report lists one.
- Quiet gate: a busy machine still voids the window (exit 7); its record now names who was busy while a renderer of the window ran and who
  between the runs (`attribution:` line), so a self-inflicted load is told from an external one.

Exit codes: 0 met, 1 exceeded, 2 usage (including a windowed scene), 3 control inside the band, 4 GPU busy, 6 invalid, 7 void (noise or busy
machine), 75 no quiet window.

### GPU allocations during measured frames (22.alloc-*)

`tools/f16_activation_allocations.py` judges a finished activation run: `declared` needs `gpu_allocations` 0, no `measured 1` activation
line and no held frame; `runtime` needs `gpu_allocations` equal to the sum of the `measured 1` lines, at least one such line, every one
inside the first activation (produced frames from the first edit at or after the warm-up to that frame plus the gate line's
held-frames), and the gate line's own sum equal to the sum of all lines.  The engine lists frame indices (`TRANSPARENCY-ACTIVATION frame F`),
not labels: the tool prints each with its measured index.  Steps run on the row-18 attempt folder (activation-hitch rigs) after the check:
the declared rig on `activation-hitch@declared`, the run-time rig on `activation-hitch`.  Negative controls: the declared files judged as
run-time, the run-time files judged as declared, and the `--warmup 0` declared run of step 22c.d1 (15 allocations) judged as declared; each
must exit 1.
