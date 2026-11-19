# 04: Transparency validation bench, `f16_check` runner and `f16_clip_check` skeleton (red)
Roadmap: F16.1   Blocked by: 01 — `tools/gpu_lock.py`, `build/reference-f16-base` (identity proof) and the forced-Apple9 baselines the runner's `--family apple9` compares against; 03 — the runner passes `--transparency`, `--debug-oit-order`, `--oit-debug` and reads `report.transparency`; 06 — the rigs are authored with `alphaMode blend`, which does not exist before it   Blocks: 05 (rigs and snapshots), 08–20, 22, 25, 25b, 31–35, 37–42, 45 (every ticket that adds a gate key or a clip)
Status: ready (round 1 corrected) — nothing written yet. One agent-day: data, runner mechanics copied from F15, a clip-runner skeleton.

Objective: `--bench 2 --material-scenario oit-*` loads ten frozen blending-array rigs; `tools/f16_check.py` (plan / `--run` /
`--evaluate`) lists every gate id of decision 12 with its frozen threshold and negative control; `tools/f16_clip_check.py` (plan /
`--run` / `--evaluate`) exists with the F13.6 judge and no clip group yet (directive N4); on the tree of this ticket `f16_check --expect
red` exits 0 (every key pending or failing) and `--expect green` exits 1.

Contracts touched:
- New `src/testbench/transparency_validation.h/.cpp`: class `TransparencyValidation` on the model of `TransmissionValidation`
  (`src/testbench/transmission_validation.h:61-112`: `validScenario`, `scenarios()`, `spec()`), names in a `constexpr std::array` as
  `transmission_validation.cpp:20`, `name[/key=value…]` parsing as `ChessFixture::parse` (`src/testbench/chess_fixture.h:60-61`,
  `chess_fixture.cpp:59`). Materials are **library materials** (`GpuScene::addMaterial(gpu, desc, …)`, precedent
  `src/testbench/terrain_fixture.cpp:481`; the ECS path cannot set `MATERIAL_FLAG_UNLIT`, `scene_extract.cpp:31-34`), lowered with
  `lowerUnlit`. **One shared unit-quad mesh** (two triangles, bounding-sphere centre at the origin) serves every plane, quad and the
  occluder, so all blended instances of a rig fall in one SceneStore bucket (class None, one mesh: `scene_store.cpp:574-576`) whose
  slots follow entity creation order (review m11; verified by a doctest that reads the slots back). Source list `CMakeLists.txt:137`.
- `src/testbench/testbench.cpp:62-68`: the factory chain of `TestBenchType::PBRGrid` gains the class before `MaterialValidation`, built
  with `params.oitOrder` (`TestBenchParams`, ticket 03).
- `src/core/launch_options.cpp:649`: the `validScenario` chain of `--material-scenario`; the rule "requires --bench 2" (`:1386`) and the
  environment rule (`:1391`, `MaterialValidation::environmentRadiance`, `src/testbench/material_validation.cpp:877-880`) apply unchanged:
  every OIT rig declares environment 0, so `--reflections off --lighting-denoise off` is accepted.
- New `tests/test_transparency_validation.cpp`: name count and literal list (as `tests/test_transmission_validation.cpp:33-41`), spec
  values, generated quads, the computed coverage numbers below, slot order, bench-versus-runner equality (as
  `tests/test_material_validation.cpp:184-214`, which stays at 95 names, `:25`).
- New `tools/f16_check.py` on the model of `tools/f15_check.py`: exit codes `:189-198`, `THRESHOLDS` `:209-256`, `SCENARIOS` `:351`,
  `gpu_lock` `:1337-1348` (imports `tools/gpu_lock.py` of 01), `running_gpu_processes` `:1351-1360`, manifest `:1389-1406`,
  `capture_command` `:1427-1451`, `expectation` (`pending` keys are asserted to fail) `:1920-1939`, `control_verdicts` `:1941-1947`,
  `run_captures` with the fallback-draw refusal `:2559-2582`, parser `:2540-2556`. New `tools/test_f16_check.py`, registered as
  `f15_corpus_python` is (`tests/CMakeLists.txt:167-168`).
- New `tools/f16_clip_check.py` (directive N4; skeleton only, groups added by 20 and 42): on the model of `tools/f15_clip_check.py`
  (`case_table` `:322`, `gpu_lock` `:383`, `run_cases` `:400`, `fallback_draws` `:428`, `control_state` / `write_control` `:282-301`,
  `stale_clip` `:465`, `evaluate_clips` `:492`, parser `:727-733`); metrics from `tools/temporal_light_metrics.py`
  (`analyse_paths` `:231`, `clip_files` `:219`, `validate_config` `:108`); thresholds IMPORTED from `tools/f13_f14_check.py:28-29`
  (`THRESHOLDS`, never copied: linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02, ghost fraction <= 0.25, recovery
  <= 4 frames); per-frame converged control of the same configuration (the control-noise-corrected judge of F15 ticket 13); a registry
  `CLIP_GROUPS: dict[str, ClipGroup]` (cases, ROI config, control kind, negative control) that is empty here; exit codes as `f16_check`.
  New `tools/test_f16_clip_check.py`.
- No shader, pipeline descriptor, graph pass or GPU layout. Consumers: 05, 08–20, 22 (OIT, OVF, LIT, SHD, FOG keys), 25–29 (RAS), 30–35
  (PAR), 36–42 (DEC), 20 and 42 (clip groups), 45 (cost rigs), 46.

Fixtures (frozen; 1280×720; camera position (0, 1, 5), target (0, 1, 0), vertical field of view 60° (`src/app/engine.cpp:432`, exported
in the snapshot, `:1841`); no lights; environment 0; every material unlit (`MATERIAL_FLAG_UNLIT`) and double sided; colours and alphas
dyadic, exact in float32 and half; the snapshot prints floats with `max_digits10`, `src/renderer/offline_reference.cpp:215`):
- Backdrop (every rig): opaque unlit checker at z = −3 (view depth 8 m), 44 × 24 cells of 0.4 m centred on (0, 1), colours (0.75, 0.25,
  0.125) and (0.125, 0.25, 1.0) alternating.
- Planes P0…P7: the unit quad scaled to a half extent of 20 m, centred on C = (0, 1, 0), rotation R = Ry(yaw)·Rx(pitch), blended (C
  projects to the pixel corner (640, 360); every plane's bounding-sphere centre is exactly C, so the back-to-front key of ticket 11 ties):

  | i | colour | alpha | yaw° | pitch° |   | i | colour | alpha | yaw° | pitch° |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 0 | (4, 0.5, 0.25) | 0.25 | +25 | 0 |   | 4 | (2, 2, 0.125) | 0.3125 | +12 | +12 |
  | 1 | (0.25, 3, 0.5) | 0.5 | −25 | 0 |   | 5 | (0.125, 2, 2) | 0.625 | −12 | −12 |
  | 2 | (0.5, 0.25, 2) | 0.75 | 0 | +20 |   | 6 | (3, 0.125, 3) | 0.1875 | +30 | −8 |
  | 3 | (1, 1, 1) | 0.375 | 0 | −20 |   | 7 | (0.625, 0.625, 0.625) | 0.875 | −30 | +8 |

  **Coverage (review m1; computed at pixel centres, double precision, for this ticket):** a plane is rejected by the depth test where it
  passes behind the backdrop (view depth > 8 m). P0 and P1 cover 821 520 px (89.14 %; 100 080 px on the far side are behind the
  backdrop), P6 and P7 752 400 px (81.64 %), P2–P5 the whole screen. Rigs: `oit-planes-1` covers 821 520 px with 1 fragment;
  `oit-planes-2`, `-3`, `-4` cover all 921 600 px with at most 2, 3, 4 fragments; `oit-planes-6` and `-8` give at least 5 fragments on
  every pixel (overflow everywhere). Depth-tie band (two fragment depths within 1e-5 relative): 0 px for 1 and 2 planes, 36 px for 3
  and 4, 188 for 6, 370 for 8; plane–backdrop ties: 0 px up to 6 planes, 8 px for 8. Float32 exact-tie candidates (two fragment depths
  within 2^-22 relative): 0 px for 1–4 planes. The doctest pins these numbers; ticket 05's reference must reproduce them from the
  snapshot alone.
- Quads Q0…Q63: screen-aligned rectangles (the unit quad scaled and translated) whose edges lie on multiples of 16 px (no pixel centre
  nearer than 0.5 px to an edge). Generator, seed 7: `s ← (1664525·s + 1013904223) mod 2³²`, `r(n) = (s >> 16) mod n`; per quad in this
  order `x0 = 16·r(64)`, `w = 16·(4 + r(28))`, `y0 = 16·r(32)`, `h = 16·(4 + r(20))` (clipped to the screen), colour channels `(1 +
  r(63))/16` (r, g, b), alpha `(1 + r(15))/16`; then a Fisher–Yates permutation π of 0…63 from the same stream (`j = r(i + 1)`, i =
  63…1); view distance `d_q = 3.0 + 0.05·π(q)` m. World rectangle of a pixel rectangle at distance d: `m = 2·d·tan(fov/2)/720`, `X = (x −
  640)·m`, `Y = 1 − (y − 360)·m`, `Z = 5 − d`. Computed for this ticket: Q0 = (512, 192)–(608, 416), alpha 0.0625, d 5.35; Q1 = (432,
  144)–(928, 464), alpha 0.5625, d 4.05; at most 15 fragments per pixel, 43.6 % of the pixels above 4, 88.2 % covered; the first 32
  quads give at most 8 fragments per pixel with 10.1 % above 4. The doctest pins these numbers.
- Rigs (10 names): `oit-backdrop`; `oit-planes-1`, `-2`, `-3`, `-4` (P0…Pn−1: rows not exceeded); `oit-planes-6`, `oit-planes-8`
  (overflow everywhere); `oit-quads` (Q0…Q63); `oit-absorbers` (Q0…Q31 with colour 0: at most 8 fragments); `oit-occluded`
  (`oit-planes-4` plus an opaque unlit quad on pixels (320, 160)–(960, 560) at view distance 4.5 m, colour (0.5, 0.5, 0.5)).
- Orders: the blended instances are created in the order of `--debug-oit-order` (ticket 03; decision 12 OIT-2): `forward` = as listed,
  `reversed`, `shuffle:N` = Fisher–Yates with the generator above seeded N (N = 1…5 for OIT-2). Because the rig has one bucket, this is
  the slot order, i.e. the order of 08's transparent list and the tie order of 11's sort. Parameters: `oit-quads/order=sorted` and
  `oit-absorbers/order=sorted` (created back to front), `/order=front` (front to back), default as generated; `/dup=1` creates P0
  twice; `/bg=1` omits every blended primitive.
- Capture (one process per key, 8 frames, frame 7 captured, seed 1): `build/release/phosphor --scene procedural --bench 2
  --material-scenario <rig> --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections
  off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui
  --no-vsync --no-gpu-timing --pipeline-sync --transparency on [--debug-oit-order K] --capture-linear <dir>/engine.pfm
  --capture-linear-frame 7 --capture-linear-signal hdr --export-reference <dir>/snapshot --export-reference-frame 7 --report
  <dir>/report.json`. Review m12: with no lighting flag no lighting module exists (`src/app/engine.cpp:269-272,363-369`), the resolve is
  the unlit `visibility_resolve` (`src/platform/metal/visibility_renderer.cpp:61,227`) and the HDR chain is RGBA16F (`:31-38`), the
  chain that MetalFX temporal accepts (directive N10: the same rig commands run with `--upscaler temporal` in 20).

Runner keys (thresholds copied from decision 12, never edited here; `floor_fraction` 0.05, tie band 1e-5 relative, ROI at least 90 %):

| gate | keys | threshold | negative control (evaluated per key) | pending until |
|---|---|---|---|---|
| OIT-1 | `oit-planes-1`, `-2`, `-3`, `-4`, `oit-occluded` | p99 <= 0.3 %, max <= 0.5 % | `submission-order` on `-2`, `-3`, `-4`, `oit-occluded` (planes listed in slot order interpenetrate: the order is wrong on about half the overlap); on `oit-planes-1`, where one fragment makes submission order equal depth order (review M4), `not-premultiplied` (colour composited without the alpha factor: P0's colour 4 gives e ≫ 0.5 %) | 09b |
| OIT-2 | `oit-planes-4@orders` (7 captures: `forward`, `reversed`, `shuffle:1…5`) | 0 ULP between any two | `oit-planes-4/dup=1` must differ; precondition: 0 float32 exact-tie candidates in the reference (review m2) | 09b |
| OIT-3 | `oit-quads@count` | engine count == reference count | `rows-minus-one` | 10 |
| OIT-4 | `oit-absorbers`, `oit-absorbers/order=sorted`, `oit-absorbers/order=front` (review m10: "any order") | max <= 0.5 % | `absorber-skipped` | 10 |
| OIT-5 | `oit-quads/order=sorted` (10), generated `oit-quads` (11) | p99 <= 0.5 % on overflow pixels | unsorted submission reported next to it: the generated order before 11, `--debug-transparency-corrupt unsorted` after 11 | 10, 11 |
| OVF-1 | `--variant overflow` of the OIT rigs (unlit: 0 ULP), the lit rigs of 14–17 (mean abs <= 2e-3) | decision 12 row | blended instances left in the opaque overflow passes (`--debug-transparency-corrupt overflow-opaque`) | 13b; 14–17 |
| LIT-1…3 | keys of 14, 15, 16 | decision 12 rows | decision 12 rows | 14, 15, 16 |
| SHD-1…3 | keys of 18 | decision 12 rows | `shadow-opaque`, `csm-caster`, `tlas-opaque` (ticket 03 values) | 18 |
| FOG-1, FOG-2 | keys of 17 | decision 12 rows | decision 12 rows | 17 |
| RAS-1…5 | keys of 25b, 26, 27, 27b, 28 | decision 12 rows | decision 12 rows | 26, 27, 27b, 28 |
| PAR-1, 2, 3, 4, 4b, 5 | keys of 30–35 | decision 12 rows | decision 12 rows | 31b, 30, 34, 33b, 33b, 35a |
| DEC-1…6 | keys of 38b1, 38c, 39, 40 | decision 12 rows | decision 12 rows | 38b1 (DEC-1…3), 40 (DEC-4), 39 (DEC-5), 38c (DEC-6; 39 and 40 add theirs) |
| temporal | clip groups of `tools/f16_clip_check.py` | F13.6 values imported from `tools/f13_f14_check.py:28-29` | decision 04 item 5 (pane lag, particle reseed, stale decal) | 20, 35b, 42 |

Key names other than the OIT keys are owned by the tickets that add them (the bench class and the runner are shared files: a ticket adds
its rows, scenes and evaluation kind in the same commit as its gate). A key without a bench scene yet carries `"scene": None, "pending":
"ticket NN"`: listed in `plan.json`, never captured, and making `--expect green` fail. A key may also carry `"gated": False` (the
report-only class: captured, evaluated and published, never asserted, never able to turn the run red or green; selected with
`--report-only`): the textured and feature measurements that decision 12 reports without a gate (requested by 14b). Negative controls are
not of this class: a control that does not exceed its bound exits 3.

F16 path matrix (what the bench and the runners provide for later tickets; nothing is rendered differently here): meshlet — every capture
uses `--geometry-path mesh`; indexed overflow — runner switch `--variant overflow` appends `--debug-meshlets 1 --debug-meshlets-corrupt
count` (directive A11) and accepts exit 1 only with the self-check reason "overflow" (the F15 rule, `tools/f15_transport_overflow_check.sh:20-21`);
refused until 13b; forced Apple9 — `--family apple9` appends `--force-family apple9`, keeps `--pipeline-sync`, checks
`hardware.effective_capabilities` (`docs/F15_HANDOFF.md:307-319`) and compares against the 01b forced-Apple9 baseline where a
preset-dependent pass runs (directive N2; the unlit OIT rigs have none, so native vs apple9 0 ULP is kept for them); `--rt on/off` — per key
(`"rt"` field), OIT keys are `off`; reconstruction — per key (`"upscaler"`), native here, MetalFX temporal possible on the unlit rigs
(N10), MetalFX denoised excluded (owner B3); fog/atmosphere/clouds — off in the OIT rigs (17 adds its own); mirrored instances — N/A here
(19 adds `/mirror=1`); runtime activation — N/A (22); partial render — N/A (12 adds its rig); async-compute and graph-transients —
`--extra` passes `--debug-async-compute` / `--debug-graph-transients` to every capture; split encoding N/A (it acts only on the indexed
Forward pass, decision 11); scenes without the feature — `oit-backdrop` and every `/bg=1` twin: `report.transparency.pass_present` must be
false.

Reference: none in this ticket (05 adds the blending-array reference; until then every OIT key is `pending`).

Gates:
- [ ] Bench: exactly the ten names; plane table, backdrop, the generated quads and the coverage / tie numbers above equal the literals
      (doctest) — negative control: the doctest's generator with seed 8 must not reproduce Q0.
- [ ] Slot order: for `oit-planes-4` under each of the 7 `--debug-oit-order` values the SceneStore slots of the four planes follow the
      creation order (doctest on a CPU SceneStore) — negative control: the same doctest with P2 given a second mesh must fail (two
      buckets break creation order).
- [ ] Runner table: `THRESHOLDS` equals a second literal copy of decision 12 in `tools/test_f16_check.py`; every gate id of decision 12
      (31 ids: OIT-1…5, OVF-1, LIT-1…3, SHD-1…3, FOG-1…2, RAS-1…5, PAR-1…3, PAR-4, PAR-4b, PAR-5, DEC-1…6) and the temporal row has at
      least one key — negative control `threshold-edit`: the test with `oit1.p99` changed to 0.004 fails.
- [ ] Red state: `f16_check.py --evaluate --expect red` exits 0 and `--expect green` exits 1 on the same folder — negative control: a
      unit test in which a `pending` key passes its gate must exit 1 (an unexpected green is an error, `f15_check.py:1923-1924`).
- [ ] A control that passes its gate exits 3; a held lock exits 4; a capture whose log reports fallback draws exits 6 (unit tests with a
      fake `capture`, as `tools/test_f15_check.py:921,1081,1233`; the lock test holds a real `flock`).
- [ ] Clip skeleton (no GPU): `tools/test_f16_clip_check.py` feeds `evaluate` a synthetic 16-frame PFM sequence of a moving square: the
      sequence against itself passes every F13.6 gate; the same sequence lagged by one frame (`stale_clip` pattern, delay 1) must exceed
      the ghost-fraction bound — negative control: that lagged case; `THRESHOLDS` is the object of `f13_f14_check` (identity check, not a copy).
- [ ] GPU: `--run --only` on the 23 OIT captures (backdrop, six plane rigs, three quad orders, three absorber orders, occluded and its
      `/bg=1`, six extra `--debug-oit-order` values, `/dup=1`, one `--transparency off` twin) exits 0 in red mode with 0 fallback draws;
      the same set under API + shader validation shows 0 messages — negative control: `oit-planes-4` captured now equals its
      `--transparency off` capture byte for byte (blended surfaces still drawn opaque: the keys are red for the right reason).

Feasibility: bench and runners are data plus the F15 runner mechanics; the GPU dependency is that `--export-reference` writes a snapshot
without a lighting module (the snapshot takes `directLighting_.get()` as an optional pointer, `src/app/engine.cpp:1846`; first step).
Identity: 0 px, both resolve modules, for every existing scene: no shader or renderer source changes. Proof: `visual_check` 8 benches
against `build/reference-f16-base` (plain, async-compute, graph-transients, split-encoding); `python3 -I tools/f15_check.py --out build/f15-plan-t04`
(plan mode, no GPU) gives a `plan.json` whose commands equal those of the base tree; `MaterialValidation::scenarios().size() == 95`.
Determinism: bit-reproducible (integer generator, fixed order, `--fixed-timestep`); the runners' plans are deterministic.
Cost: none for existing scenes; 23 captures of about 5 s. No struct or payload growth; D2 band not required (no shader change: the
metallib hash equals the parent commit's).
Commands: `ctest --test-dir build/release --output-on-failure` (2 min); `python3 -I tools/test_f16_check.py` and `python3 -I
tools/test_f16_clip_check.py` (seconds, numpy through `uv run --offline --no-project --python 3.13 --with numpy`); `python3 -I
tools/f16_check.py --out build/f16-check/t04` (plan); `python3 -I tools/f16_check.py --run --expect red --out build/f16-check/t04 --only
oit-backdrop --only oit-planes-4 …` (2 min of GPU; the runner takes the lock itself: never wrapped in `gpu_lock.py`); the validation pass
with `--validate` (5 min); `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` four times (plain and each graph debug flag, ≈12 min).
Battery: `tools/battery_pause.py --status` before, `--rest 120 --low 40 --high 60` after.
Timebox and fallback: one day. If the snapshot export refuses the flag set, the OIT keys add `--reflections ssr` (`f15_check.py:1433`)
and the ticket records that unlit surfaces are unaffected (capture equality with and without it on `oit-backdrop`); the HDR format then
becomes RGBA32Float and N10's temporal runs use the plain set.
Out of this ticket: the blending-array reference and OIT evaluation functions (05); the LIT / FOG / RAS / PAR / DEC / SHD rigs and keys
(their tickets, in this class and this runner); clip groups (20, 35b, 42); cost rigs (45).

## Findings recorded while writing

1. OIT-2 asks for 7 submission orders while decision 02 makes the engine sort blended instances back to front (11): the orders stay
   controllable because the planes share one centre (equal keys, ties by slot) and `--debug-oit-order` sets the slot order.
2. OIT-4 is limited to 8 fragments (decision 12: the half-float bound n·2^-11 exceeds 0.5 % beyond about 10 fragments).
3. OIT-5: F16-S2 measured 0.004–0.006 maximum absolute error for sorted streams on values of order 1: thin margin; 10 reports p99 and max.
4. OIT-3 uses the quad rig (with 6 or 8 planes every pixel overflows and `rows-minus-one` would not change the count).

## Round 1 changes

- OIT lane: M4 (OIT-1 control per key: `submission-order` where it can fail, `not-premultiplied` on `oit-planes-1`; OIT-5 unsorted arm =
  03's switch after 11), m1 (coverage and tie numbers computed and pinned; P0/P1 89.14 %, P6/P7 81.64 %), m2 (float32 exact-tie
  precondition of OIT-2), m10 (OIT-4 in three orders), m11 (one shared mesh, one bucket, slot order verified; `--debug-oit-order` of
  decision 12 implemented through the bench), m12 (`--lighting-denoise off`: no lighting module, RGBA16F chain); gate-id count 31.
- Glass and particles lane / decals and closure lane: directive N4 (`tools/f16_clip_check.py` skeleton created here; 20 and 42 add
  groups), M2 of glass (MetalFX temporal runs use the unlit chain), directive A11 (`--variant overflow` arguments), N2 (forced-Apple9
  comparison rule of `--family apple9`), DEC / PAR pending tickets renamed for the splits (31b, 33b, 35a/35b, 38b1).
- Report-only key class (`"gated": False`, `--report-only`) requested by ticket 14b.
- Dependencies (N17): blocked by 01, 03, 06.
