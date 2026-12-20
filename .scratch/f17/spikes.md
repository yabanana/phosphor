# F17 device spikes (ticket P09)

Each protocol states the question, the two outcomes and what each changes, the fixture, the metric, the negative control
that must fail, the timebox and the GPU cost. A result is written under its protocol with the commit, the build, the
command and the raw numbers; ticket 96 copies the results into `docs/opt-log.md`.

## Schedule (decided 2026-12-18, owner delegation "prendi tu le decisioni migliori possibili")

Four tickets wait for a spike: 29 (S3, S5), 29b (S3, S8), 34 (S7), 38b (S7, S8). Only S8 measures code that exists on
main; S3, S5 and S7 measure kernels that F17 tickets write (the depth-of-field gather of tickets 22/27, the tile-maximum
reduction of ticket 34), and each has a stated default in its ticket. So:

- **S8 runs now**, before freeze, on main's application: its `R` sets the budget `E` of decision D16 that the four cost
  gates 16b, 29b, 38b and 49c freeze from.
- **S3, S5 and S7 run during F17 development**, inside their tickets, on the tickets' own kernels (a spike binary that
  re-implements a kernel before the ticket writes it would measure a different program). Until then the defaults of
  tickets 22/29 (ring count), 29 (depth of field before the scaler) and 34 (single-pass tile reduction) hold.
- **S1, S2, S4 and S6** are candidates no ticket waits for: they stay unscheduled (method rule: planning detail does not
  activate an experiment) and are run only if a cost gate fails on the cost they would explain.

## S8 — the part `R` of the CST-1 sum that is not F17

- Question: at the budget preset (3840 × 2160 output, render 2560 × 1440), how many milliseconds do the passes CST-1 sums
  take when no F17 effect runs?
- Outcomes: `R ≤ 1.2` ms → `E = 2.0 − R` and the five slices of D16 follow; `R > 1.2` ms → `E = 0.8` ms, CST-1 is expected
  red and the phase reports it partial with `R` as the cause (D16 item 4).
- Fixture: rows `temporal` and `denoised` of ticket 03c, typed: `SCENE + UNLIT + ("--upscaler", "temporal") + SIZE` and
  `SCENE + LIT + ("--lighting-denoise", "metalfx", "--upscaler", "native") + SIZE`, followed by `--frames 256 --warmup 384
  --fixed-timestep --offscreen --no-ui --no-vsync --gpu-timing-serial --pipeline-sync --report <file>`.
- Metric: per run, the sum of `gpu_ms` of the timed units named `Post *`, `MetalFX *`, `Histogram clear`, `Luminance
  histogram`, `Exposure`, `Temporal reconstruction`, `Display tone map`, `Denoised roughness channel` (ticket 93b
  budget-pass rule); three repetitions per row; `R` = the larger of the two row medians. A run counts only with the render
  and output sizes of the row, `gpu_allocations` 0, no timed unit mixing a member with another pass, and the
  reconstruction it ran named in the report.
- Negative control: row `temporal` with `--debug-gpu-cost 4000` and `--debug-gpu-cost 8000`, `Known cost` counted in the sum
  for these two runs only: `known(8000) / known(4000)` in [1.5, 2.5] and `(sum(8000) − sum(4000)) / (known(8000) −
  known(4000))` in [0.5, 1.5], else no `R` is recorded.
- Timebox: one quiet window, 8 application runs, under the GPU lock, one process at a time.
- Result (2026-12-18, commit 560aa5b2 of `plan/f17` = main 9d7b1f53 plus planning files; build `build/f16-reference`,
  Release, `xcrun metal` 32023.928; M5 Max on AC power, quiet window after the CPU stayed below 40 % for 90 s; runner
  `.scratch/f17/spikes-data/s8.py run` (paths made relative), each run under `tools/gpu_lock.py`; the per-run analysis is
  `.scratch/f17/spikes-data/S8-analysis.json`):

  | run | Histogram clear | Luminance histogram | Exposure | Temporal reconstruction | Display tone map | sum |
  |---|---|---|---|---|---|---|
  | temporal-1 | 0.0 | 0.0483 | 0.0036 | 6.7153 | 0.0690 | 6.8362 |
  | temporal-2 | 0.0 | 0.0483 | 0.0037 | 6.6317 | 0.0692 | 6.7529 |
  | temporal-3 | 0.0 | 0.0483 | 0.0036 | 6.5819 | 0.0689 | 6.7027 |
  | denoised-1 | 0.0022 | 0.0499 | 0.0032 | 0.1555 | 0.1392 | 0.3500 |
  | denoised-2 | 0.0022 | 0.0510 | 0.0032 | 0.1523 | 0.1390 | 0.3477 |
  | denoised-3 | 0.0021 | 0.0489 | 0.0031 | 0.1574 | 0.1385 | 0.3500 |
  | control-4000 (`Known cost` 2.7843) | 0.0 | 0.0483 | 0.0035 | 3.4298 | 0.0691 | 3.5507 |
  | control-8000 (`Known cost` 5.5577) | 0.0 | 0.0470 | 0.0035 | 2.1307 | 0.0693 | 2.2505 |

  Per-unit medians in ms; every run: sizes of its row, `gpu_allocations` 0, no mixed unit. Medians: `temporal` 6.7529
  (spread 0.1335), `denoised` 0.3500 (spread 0.0023). Control: `known(8000)/known(4000)` = 1.996 (in [1.5, 2.5]); the sum
  moved by 0.531 of the added known cost (in [0.5, 1.5], at its lower edge) → trusted by the protocol, `R` = 6.7529 ms.
- Finding: the unit `Temporal reconstruction` (the MetalFX temporal scaler, 2560 × 1440 → 3840 × 2160) is not pure work.
  Adding known GPU work before it made it shorter (6.63 → 3.43 → 2.13 ms) and the whole GPU frame span fell from 7.42 to
  6.95 ms with 2.78 ms of work added, so the unit contains a stall that other work fills. Its work is at most 2.13 ms
  (control-8000), which bounds the non-F17 part of row (a) to at most 2.25 ms.
- Decision (D16 item 4): `R > 1.2` ms under both the measured value (6.75) and the work bound (2.25), so `E = 0.8` ms:
  bloom 0.176 ms, depth of field 0.256 ms (row 1080: 0.0768 ms), motion blur 0.176 ms, display operators 0.112 ms,
  reserve 0.08 ms (`python3 -I -c "E=max(2.0-6.7529,0.8); print(E, 0.22*E, 0.32*E, 0.3*0.32*E, 0.22*E, 0.14*E, 0.10*E)"` →
  `0.8 0.17600000000000002 0.256 0.07680000000000001 0.17600000000000002 0.11200000000000002 0.08000000000000002`). CST-1 row (a) is expected red with the
  reconstruction as the measured cause; row (b) (`denoised`, native upscale) leaves 1.65 ms. OPT candidate for
  `docs/opt-log.md` (ticket 96): the stall inside `Temporal reconstruction` at 4K output (what it waits for; whether a
  render scale or scaler choice removes it) — to diagnose before CST-1 runs, not a reason to lower the 2.0 ms line.
- Follow-up timebox (2026-12-20, same build, one run per row, `--frames 128 --warmup 256`, the machine NOT quiet: browser
  and another app at 15–40 % CPU; runner `.scratch/f17/spikes-data/stall/run.py`, reports beside it). `gpu_ms` of
  `Temporal reconstruction`: 3840 × 2160 output from 2560 × 1440 input, serial timing 6.5447; the same without
  `--gpu-timing-serial` 7.4437; 3840 × 2160 from 1920 × 1080 input 6.7449; 1920 × 1080 output from 1280 × 720 input 1.3537.
  Reading: the unit scales with the output pixels (6.5447 / 1.3537 = 4.83 for 4× the pixels) and not with the input pixels,
  so it is mostly work of the 4K output, not a fixed wait. In S8 the small units (`Luminance histogram` 0.048, `Display
  tone map` 0.069) did not change with the added known cost, so a clock rise does not explain the shorter unit; the likelier
  reading is that the scaler's own encoders overlap the independent known-cost pass and the unit keeps only its exclusive
  part. Not settled (one unquiet window, no trace); what it changes: removing the cost in our code is unlikely, CST-1 row
  (a) stays expected partial as D16 item 4 already says, and the OPT candidate becomes the scaler configuration at 4K
  output (render scale, spatial scaler, output size), measured with a Metal System Trace in a quiet window.
