# 04: Transparency validation bench and `f16_check` runner (red)
Roadmap: F16.1   Blocked by: 03 — the runner passes `--transparency` and reads `report.transparency`; 06 — the rigs are authored with `alphaMode blend`, which does not exist before it   Blocks: 05 (rigs and snapshots), 09–20, 25, and every ticket that adds a gate key
Status: ready after 03 and 06 — nothing written yet.

Objective: `--bench 2 --material-scenario oit-*` loads ten frozen blending-array rigs, and `tools/f16_check.py` (plan / `--run` /
`--evaluate`) lists every gate id of decision 12 with its frozen threshold and negative control; on the tree of this ticket
`--expect red` exits 0 (every key pending or failing) and `--expect green` exits 1.

Contracts touched:
- New `src/testbench/transparency_validation.h/.cpp`: class `TransparencyValidation` on the model of `TransmissionValidation`
  (`src/testbench/transmission_validation.h:61-112`: `validScenario`, `scenarios()`, `spec()`), names in a `constexpr std::array` as
  `transmission_validation.cpp:20`, `name[/key=value…]` parsing as `ChessFixture::parse` (`src/testbench/chess_fixture.h:60-61`,
  `chess_fixture.cpp:59`). Source list: `CMakeLists.txt:137`.
- `src/testbench/testbench.cpp:62-68`: the factory chain of `TestBenchType::PBRGrid` gains the class before `MaterialValidation`.
- `src/core/launch_options.cpp:649`: the `validScenario` chain of `--material-scenario`; the rule "requires --bench 2" (`:1386`) and the
  environment rule (`:1391`, `MaterialValidation::environmentRadiance`, `src/testbench/material_validation.cpp:877-880`) apply unchanged:
  every OIT rig declares environment 0.
- New `tests/test_transparency_validation.cpp`: name count and literal list (as `tests/test_transmission_validation.cpp:33-41`), spec
  values, generated quads, bench-versus-runner equality (as `tests/test_material_validation.cpp:184-214`, which stays at 95 names, `:25`).
- New `tools/f16_check.py` on the model of `tools/f15_check.py`: exit codes `:189-198`, `THRESHOLDS` `:209-256`, `SCENARIOS` `:351`,
  `gpu_lock` `:1337-1348`, `running_gpu_processes` `:1351-1360`, manifest `:1389-1406`, `capture_command` `:1427-1451`, `expectation`
  (`pending` keys are asserted to fail) `:1920-1939`, `control_verdicts` `:1941-1947`, `run_captures` with the fallback-draw refusal
  `:2559-2582`, parser `:2540-2556`. New `tools/test_f16_check.py`, registered as `f15_corpus_python` is (`tests/CMakeLists.txt:167-168`).
- No shader, pipeline descriptor, graph pass or GPU layout. Consumers: tickets 05, 09–20 (OIT, LIT, FOG keys), 25–28 (RAS), 30–35 (PAR),
  36–42 (DEC), 45 (cost rigs), 46.

Fixtures (frozen; 1280×720; camera position (0, 1, 5), target (0, 1, 0), the engine's default vertical field of view as exported in the
snapshot (`src/app/engine.cpp:1841`); no lights; environment 0; every material unlit (`MATERIAL_FLAG_UNLIT`) and double sided; colours
and alphas are dyadic, exact in float32; the snapshot prints floats with `max_digits10`, `src/renderer/offline_reference.cpp:215`):
- Backdrop (every rig): opaque unlit checker at z = −3, 44 × 24 cells of 0.4 m centred on (0, 1), colours (0.75, 0.25, 0.125) and
  (0.125, 0.25, 1.0) alternating.
- Planes P0…P7: quads of half extent 20 m centred on C = (0, 1, 0), rotation R = Ry(yaw)·Rx(pitch), blended:

  | i | colour | alpha | yaw° | pitch° |   | i | colour | alpha | yaw° | pitch° |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 0 | (4, 0.5, 0.25) | 0.25 | +25 | 0 |   | 4 | (2, 2, 0.125) | 0.3125 | +12 | +12 |
  | 1 | (0.25, 3, 0.5) | 0.5 | −25 | 0 |   | 5 | (0.125, 2, 2) | 0.625 | −12 | −12 |
  | 2 | (0.5, 0.25, 2) | 0.75 | 0 | +20 |   | 6 | (3, 0.125, 3) | 0.1875 | +30 | −8 |
  | 3 | (1, 1, 1) | 0.375 | 0 | −20 |   | 7 | (0.625, 0.625, 0.625) | 0.875 | −30 | +8 |

  Every plane covers the whole screen and every pair interpenetrates along a line through the screen centre.
- Quads Q0…Q63: screen-aligned rectangles whose edges lie on multiples of 16 px (no pixel centre is nearer than 0.5 px to an edge).
  Generator, seed 7: `s ← (1664525·s + 1013904223) mod 2³²`, `r(n) = (s >> 16) mod n`; per quad in this order `x0 = 16·r(64)`,
  `w = 16·(4 + r(28))`, `y0 = 16·r(32)`, `h = 16·(4 + r(20))` (clipped to the screen), colour channels `(1 + r(63))/16` (r, g, b),
  alpha `(1 + r(15))/16`; then a Fisher–Yates permutation π of 0…63 from the same stream (`j = r(i + 1)`, i = 63…1); view distance
  `d_q = 3.0 + 0.05·π(q)` m. World rectangle of a pixel rectangle at distance d: `m = 2·d·tan(fov/2)/720`, `X = (x − 640)·m`,
  `Y = 1 − (y − 360)·m`, `Z = 5 − d`. Computed for this ticket: Q0 = (512, 192)–(608, 416), alpha 0.0625, d 5.35; Q1 = (432, 144)–(928, 464),
  alpha 0.5625, d 4.05; at most 15 fragments per pixel, 43.6 % of the pixels above 4, 88.2 % covered; the first 32 quads give at most 8
  fragments per pixel with 10.1 % above 4. The doctest pins these numbers.
- Rigs (10 names): `oit-backdrop`; `oit-planes-1`, `-2`, `-3`, `-4` (P0…Pn−1: rows not exceeded); `oit-planes-6`, `oit-planes-8`
  (overflow everywhere); `oit-quads` (Q0…Q63); `oit-absorbers` (Q0…Q31 with colour 0: at most 8 fragments); `oit-occluded`
  (`oit-planes-4` plus an opaque unlit quad on pixels (320, 160)–(960, 560) at view distance 4.5 m, colour (0.5, 0.5, 0.5)).
- Parameters: `/order=K` instance creation order, K = 0 as listed, 1 reversed, 2…6 Fisher–Yates shuffles with generator seeds 1…5 (planes
  share the centre C, so the back-to-front instance order of decision 02 ties and the slot order decides); `oit-quads/order=sorted`
  (back to front), `/order=front` (front to back), default as generated; `/dup=1` creates P0 twice; `/bg=1` omits every blended primitive.
- Capture (one process per key, 8 frames, frame 7 captured, seed 1): `build/release/phosphor --scene procedural --bench 2
  --material-scenario <rig> --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections
  off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui
  --no-vsync --no-gpu-timing --pipeline-sync --transparency on --capture-linear <dir>/engine.pfm --capture-linear-frame 7
  --capture-linear-signal hdr --export-reference <dir>/snapshot --export-reference-frame 7 --report <dir>/report.json` (the lighting flags
  are the F15 combination of the keys with `"reflections": "off"`, `tools/f15_check.py:899`: Float32 HDR, the product chain).

Runner keys (thresholds copied from decision 12, never edited here; `floor_fraction` 0.05, tie band 1e-5 relative, ROI at least 90 %):

| gate | keys | threshold | negative control | pending until |
|---|---|---|---|---|
| OIT-1 | `oit-planes-1…4`, `oit-occluded` | p99 <= 0.3 %, max <= 0.5 % | `submission-order` | 09 |
| OIT-2 | `oit-planes-4@orders` (7 captures) | 0 ULP between any two | `oit-planes-4/dup=1` must differ | 09 |
| OIT-3 | `oit-quads@count` | engine count == reference count | `rows-minus-one` | 10 |
| OIT-4 | `oit-absorbers` | max <= 0.5 % | `absorber-skipped` | 10 |
| OIT-5 | `oit-quads/order=sorted` | p99 <= 0.5 % on overflow pixels | `oit-quads` as generated: reported, not gated | 10, 11 |
| LIT-1, LIT-2, LIT-3 | `lit-pane-sun`, `lit-pane-shadow`, `lit-ddgi` | p99 <= 1 % / max <= 3 %; same; mean <= 5 % | sun dropped; visibility 1; lookup at −N | 14, 15, 16 |
| FOG-1, FOG-2 | `fog-pane` | p99 <= 1 %; mean <= 5 % | fog at the opaque depth; extinction doubled | 17 |
| RAS-1…RAS-5 | `ras-model`, `ras-thin-physics`, `ras-absorption`, `ras-liquid`, `ras-offscreen` | decision 12 rows | decision 12 rows | 26, 27, 28 |
| PAR-1…PAR-5 | `par-pool`, `par-ballistic`, `par-bounce`, `par-image`, `par-lit` | decision 12 rows | decision 12 rows | 31, 30, 34, 33, 35 |
| DEC-1…DEC-6 | `dec-equal`, `dec-footprint`, `dec-outside`, `dec-normal`, `dec-texture`, `dec-overflow` | decision 12 rows | decision 12 rows | 38, 38, 38, 40, 39, 38 |
| temporal | `clip-blend-orbit`, `clip-particles-light`, `clip-decal` | F13.6 values (`tools/f13_f14_check.py:28-29`) | decision 04 item 5 | 20, 35, 42 |

A key without a bench scene yet carries `"scene": None, "pending": "ticket NN"`: it is listed in `plan.json`, never captured, and makes
`--expect green` fail. The ticket that lands a gate adds the scene, removes `pending` and proves its control in the same commit.

F16 path matrix (what the bench and the runner provide for later tickets; nothing is rendered differently here): meshlet — every
capture uses `--geometry-path mesh`; indexed overflow — runner switch `--variant overflow` appends the forced-overflow arguments of ticket
13 (N/A until then: the switch refuses to run); forced Apple9 — `--family apple9` appends `--force-family apple9`, keeps `--pipeline-sync`
and checks `hardware.effective_capabilities` (`docs/F15_HANDOFF.md:307-319`); `--rt on/off` — per key (`"rt"` field), OIT keys are `off`;
reconstruction — per key (`"upscaler"`), native here; fog/atmosphere/clouds — off in the OIT rigs (17 adds its own); mirrored instances —
N/A here (19 adds `/mirror=1`); runtime activation — N/A (22); partial render — N/A (12); async-compute and graph-transients — `--extra`
passes `--debug-async-compute` / `--debug-graph-transients` to every capture; scenes without the feature — `oit-backdrop` and every
`/bg=1` twin: `report.transparency.pass_present` must be false.

Reference: none in this ticket (05 adds the blending-array reference; until then every OIT key is `pending`).

Gates:
- [ ] Bench: exactly the ten names; plane table, backdrop and the generated quads equal the literals above (doctest) — negative control:
      the doctest's own generator with seed 8 must not reproduce Q0.
- [ ] Runner table: `THRESHOLDS` equals a second literal copy of decision 12 in `tools/test_f16_check.py`; every gate id of decision 12
      (26 ids and the temporal row) has at least one key — negative control `threshold-edit`: the test with `oit1.p99` changed to 0.004 fails.
- [ ] Red state: `f16_check.py --evaluate --expect red` exits 0 and `--expect green` exits 1 on the same folder — negative control: a
      unit test in which a `pending` key passes its gate must exit 1 (an unexpected green is an error, `f15_check.py:1923-1924`).
- [ ] A control that passes its gate exits 3; a held lock exits 4; a capture whose log reports fallback draws exits 6 (unit tests with a
      fake `capture`, as `tools/test_f15_check.py:921,1081,1233`; the lock test holds a real `flock`).
- [ ] GPU: `--run --only` on the 21 OIT captures (backdrop, six plane rigs, three quad orders, absorbers, occluded and its `/bg=1`, six extra
      orders, `/dup=1`, one `--transparency off` twin) exits 0 in red mode with 0 fallback draws; the same set under API + shader validation
      shows 0 messages — negative control: `oit-planes-4` captured now equals its `--transparency off` capture byte for byte (blended
      surfaces are still drawn opaque: the visible proof that the keys are red for the right reason).

Feasibility: bench and runner are data plus the F15 runner mechanics; the only GPU dependency is that `--export-reference` writes a
snapshot with the lighting flags above (first step; the flags are an existing F15 combination).
Identity: 0 px, both resolve modules, for every existing scene: no shader or renderer source changes. Proof: `visual_check` 8 benches
against `build/reference-f16-base` (plain, async-compute, graph-transients); `python3 -I tools/f15_check.py --out build/f15-plan-t04`
(plan mode, no GPU) gives a `plan.json` whose commands equal those of the base tree; `MaterialValidation::scenarios().size() == 95`.
Determinism: bit-reproducible (integer generator, fixed order, `--fixed-timestep`); the runner's plan is deterministic.
Cost: none for existing scenes. 21 captures of about 5 s. No struct or payload growth; D2 band not required (no shader change; the
metallib hash equals the parent commit's).
Commands: `ctest --test-dir build/release --output-on-failure` (2 min); `python3 -I tools/test_f16_check.py` (seconds);
`python3 -I tools/f16_check.py --out build/f16-check/t04` (plan); `python3 -I tools/f16_check.py --run --expect red --out
build/f16-check/t04 --only oit-backdrop --only oit-planes-4 …` (2 min of GPU; the runner takes the lock itself: never wrapped in
`gpu_lock.py`); the validation pass with `--validate` (5 min); `python3 tools/gpu_lock.py tools/visual_check.sh build/release
build/reference-f16-base` three times (9 min). Battery: `tools/battery_pause.py --status` before, `--rest 120 --low 40 --high 60` after.
Timebox and fallback: one day. If the snapshot export refuses the flag set, the OIT keys add `--reflections ssr` (the default of
`f15_check.py:1433`) and the ticket records that unlit surfaces are unaffected (capture equality with and without it on `oit-backdrop`).
Out of this ticket: the reference and the OIT evaluation functions (05); the LIT / FOG / RAS / PAR / DEC rigs (their tickets, inside
this class and this runner); clips (20, 35, 42); cost rigs (45).

## Findings recorded while writing

1. OIT-2 asks for 7 submission orders, but decision 02 makes the engine sort blended instances back to front (ticket 11). The orders stay
   controllable only because the rig's planes share one centre (equal sort keys, ties by slot). No option forces an order.
2. OIT-4 says "any fragment count": the half-float argument of decision 12 gives a worst case of n·2⁻¹¹ for n fragments (one rounding at
   insertion, one per merge), which exceeds 0.5 % above 10 fragments per pixel. The rig is limited to 8 (worst case 0.39 %).
3. OIT-5: F16-S2 measured a maximum absolute error of 0.004–0.006 for sorted streams on values of order 1 (decision 02): the p99 <= 0.5 %
   gate has a thin margin; ticket 10 must report p99 and max.
4. OIT-3 cannot use the plane rigs: with 6 or 8 full-screen planes every pixel overflows and the `rows-minus-one` control would not
   change the count. The quads rig is used.

## Proposed additions (for the planner)

- `--debug-oit-order forward|reversed|shuffle:N` (ticket 03 or 11) so that OIT-2 does not depend on equal sort keys.
- Names and owners of the keys that this ticket only reserves (`lit-*`, `fog-*`, `ras-*`, `par-*`, `dec-*`, `clip-*`): confirm against
  the tickets of their lanes.
- Frame count of deterministic captures (8 here; the F15 runner uses 128 for stochastic ones): no decision fixes it.
