# 44a: Inherited defect D01 — CSM shadow of a transmissive AND alpha-masked caster
Roadmap: F15 residue carried into F16 (audit D01; owner J2, 2026-11-19: fixed in F16 with a fixture that fails first, separate commit)
Blocked by: 01a — GPU lock (`tools/gpu_lock.py`), `tools/f16_exact.sh`, `tools/f16_band.py`; 01b — frozen base binary
`build/f16-base/phosphor` (the control binary), `build/reference-f16-base`, `build/f16-baseline/exact`; 18b — it edits the same CSM caster test (`shadowCasterTransmissive` and the caster
scan of `shadow_passes.cpp`) for blended casters: one owner at a time on those lines, and 18's blended rule must exist before the
masked rule is added next to it (decision 10, comment).
Blocks: 43, 44b, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: 2ad8f60a; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 44A-FIXTURE PASS (21.2): `right@csm` transmittance 0.8973 / 0.4987 / 0.2990 against 0.9 / 0.5 / 0.3, every arm passes and the control binary reads -4.35e-10 and fails; ctest 182/182, row 4 0 px, row 7 5/5 byte-identical (attempt 5, carried); identity note: TransmissionThinwallTestGrid differs by 299 px (max delta 1), attributed to this ticket's `// 44A-BRANCH` code generation and accepted (D13, see 43); verified on M5 for its gates. Planning status before writing: ready (round 3 corrected). Split from the former ticket 44 (44a D01, 44b D02 + D03 comments, 44c D07); about one agent-day.

Objective: a transmissive AND alpha-masked caster gives the same sun shadow with `--shadows csm` as with `--shadows rt`: no shadow
where the texel is cut out, the tint where it is kept (the RT rule since F15 ticket 14). The existing fixture `masked` gains CSM arms;
the CSM arm fails on the unfixed tree and passes after the fix.

## Contracts touched
- Evidence of the defect: `shaders/rt_intersections.metal:152-161` (a kept texel accumulates transmittance, the ray continues) against
  `src/renderer/shadow_math.h:77-80` (`shadowCasterTransmissive` returns false when `alphaCutoff > 0`: a masked transmissive caster is
  an opaque-masked caster for CSM), the stale comment `src/renderer/shadow_math.h:68-70` ("the ray-traced path treats a masked one as an
  opaque-masked caster too"), and the unit test that pins the defect, `tests/test_shadows.cpp:320`.
- Sites to change: `shadowCasterTransmissive` (`src/renderer/shadow_math.h:77-80`: drop the `!(alphaCutoff > 0.0f)` term) and the
  comment `:68-70`; its four callers, unchanged in text but changed in behaviour: `shaders/shadows.metal:152` (`shadowTransmitCaster`,
  the opaque depth casters skip the material), `shaders/shadow_cache.metal:41` (`cacheTransmitCaster`), `shaders/shadow_receiver_own.h:18`
  (own-surface term of a receiver), `src/platform/metal/shadow_passes.cpp:262` (the scan whose answer decides whether the transmittance
  map exists, `:282-289`). `shadow_transmit_fragment` (`shaders/shadows.metal:344-346`, bindings 16 / 17 / 22 already present,
  `ShadowTransmitOut::uv` at `:288`) gains the alpha test of the depth caster `shadow_depth_fragment` (`shaders/shadows.metal:202-212`:
  base alpha x base-colour texture alpha (with the slot's texture transform) x layer coverage, `discard_fragment()` below the cutoff),
  executed only when `m.alphaCutoff > 0` (run-time branch, as in the depth caster).
- Pipelines: the two transmittance pipelines (`shadow_passes.cpp:306-313`, "CSM transmittance indexed casters" `shadow_transmit_vertex`
  / `shadow_transmit_fragment`, "CSM transmittance mesh casters" `shadow_transmit_mesh` / `shadow_transmit_fragment`) keep their
  descriptors (run-time branch); the archive is rebuilt from the unchanged script. A vertex-colour twin (COLOR_0 alpha,
  `shaders/shadows.metal:214`) is NOT added: COLOR_0 alpha on a transmissive masked CSM caster is declared (support-table id added by
  44b: `csm_transmittance_map_ignores_color0_alpha`) unless the fixture shows it is needed (then +2 descriptors, listed with their
  targeted archive update).
- Graph: no new pass. The passes "CSM transmittance N" (`shadow_passes.cpp:620-622`) now also appear for a scene whose only
  transmissive casters are masked (graph version and material revision bump at `shadow_passes.cpp:289`).
- Tool: `tools/f15_transport_check.py`, scenario `masked` (`:15-20` docstring, `MASK_ROIS` `:402`, `masked_scene` `:405`,
  `measure_masked` `:434`, `gate_masked` `:447`, `run_masked` `:465-472`, which today sets `--shadows rt` only, `:472`): new arms
  `csm` (`--shadows csm --shadow-map-size 8192 --rt on`, the map size of the F15 CSM rigs, `tools/f15_costs.py:46`), `csm-cache`
  (+ `--shadow-cache on`), `csm-indexed` (+ `--geometry-path indexed`: `shadow_transmit_vertex`), `csm-mirrored` (the pane node scaled
  (-1, 1, 1) by `masked_scene`), `csm-apple9` (+ `--force-family apple9`), `csm-legacy` (`--rt off --lighting legacy --shadows csm`);
  each arm has its opaque-pane twin O. The RT arm is kept and re-run. Every arm keeps `run_masked`'s `--reflections off`
  (`tools/f15_transport_check.py:472`) and the corpus rig's `--lighting-denoise custom --gi off --ao off`: the `--rt off` arm then uses
  no RT feature and is accepted by `src/core/launch_options.cpp:1364,1371-1372` (directive R19).
- Tests: `tests/test_shadows.cpp:320` inverted (a masked transmissive material IS a transmittance caster); `:317` unchanged (a masked
  material without transmission stays out). `tools/test_f15_transport_check.py` gains the arm list.
- Consumers of the changed data: every scene with a transmissive alpha-masked caster under CSM (static cache included); the receiver
  own-surface term; nothing on the RT path (unchanged).

## F16 path matrix
- meshlet: arm `csm` (`--geometry-path mesh`, mesh caster `shadow_transmit_mesh`). indexed: arm `csm-indexed`. Indexed overflow: N/A —
  shadow casters are not drawn through the visibility overflow fallback.
- forced Apple9: arm `csm-apple9`, `--pipeline-sync` (the corpus capture command), within the bound, `fallbackDraws == 0`, effective
  capabilities apple9. NOT 0 px against native: forced Apple9 changes the CSM caster draw plan (`shadow_passes.cpp:169`,
  `planShadowCasterDraws(..., !options.forceApple9, ...)`) and the ReSTIR preset of the corpus rig (`direct_lighting_passes.cpp:174`);
  the evidence is the verdict (N2).
- `--rt on/off`: arms `csm` (`--rt on`, ReSTIR, the corpus rig) and `csm-legacy` (`--rt off --lighting legacy`).
- reconstruction and reactive mask: N/A — static linear capture with `--upscaler native`; no history signal changes.
- fog / atmosphere / clouds: N/A — the froxel fog with CSM sees glass as opaque (declared, audit R19) and stays so; off in the fixture.
- mirrored instances: arm `csm-mirrored`, same transmittances.
- runtime activation: the map must appear with the first masked transmissive caster: `tools/hitch_check.sh build/release` stays at
  0 hitches, and the captured frame (`--pipeline-sync`) already shows the transmitted shadow.
- partial render: N/A — no tile-memory state. async-compute and graph-transients: arm `csm` with `--debug-async-compute` and with
  `--debug-graph-transients`: PFM byte-identical to the plain arm.
- scenes without the feature (no transmissive alpha-masked caster): identity below.

## Fixture
`tools/f15_transport_check.py masked` (generated glTF, corpus rig): thin-walled glass pane, ior 1, tint (0.9, 0.5, 0.3), transmission 1,
base-colour texture alpha 0 on the left half and 1 on the right half, alphaMode MASK, cutoff 0.5, double sided, in front of the wall;
sun of the corpus rig; arm O = the same pane OPAQUE. ROIs `MASK_ROIS` (`:402`): left (-0.18, -0.39)–(0.18, -0.25), right (0.34, -0.39)–
(0.70, -0.25), lit (0.30, 0.25)–(0.70, 0.45) in pane-plane units; `FRAMES, WARMUP, ACCUMULATE = 64, 48, 16` (`:54`), resolution of the
corpus rig. One caster, no decal, no particle.

## Reference
Closed form of the fixture (`tools/f15_transport_check.py:15-20`): left half T = 1 (cut texels), right half T = tint (0.9, 0.5, 0.3);
T measured as (M - O) / (lit - O) with the opaque-pane arm O (`:434-445`), so ambient cancels. Deterministic. Its validity is shown by
the RT arm (`masked` passed in F15, `docs/F15_HANDOFF.md:96-97`), re-run here as the independent side.

## Gates (frozen before measurement; no decision-12 id: F15 bound reused, see Proposed additions)
- [x] Fixture first: arm `csm` on the tree with only the fixture commit FAILS (right half T ~ 0 against 0.9 / 0.5 / 0.3); after the fix
      relative error per channel and ROI <= 0.05 (`BOUND`, `tools/f15_transport_check.py:53`, the F15 transmission bound) — negative
      controls: `opaque-model` and `ignored-model` (`:455`) must fail on the fixed tree; the frozen base binary given as
      `--control-binary build/f16-base/phosphor` must fail the CSM gate (`:26`).
- [x] Arms `csm-cache`, `csm-indexed`, `csm-mirrored`, `csm-legacy`, `csm-apple9`: each within the same bound (same controls).
- [x] `tests/test_shadows.cpp:320` inverted first and failing before the change of `shadow_math.h` — negative control: `:317` (masked
      without transmission stays out) unchanged and passing.
- [x] CSM and RT agree: |T_csm - T_rt| / T_rt <= 0.05 per channel and ROI (both arms measured in the same run).

## Feasibility
The transmittance map already accumulates the ln-tint of every transmissive fragment and the opaque maps already drop transmissive
casters (`shadow_math.h:68-76`); a discarded fragment adds nothing to either, which is exactly T = 1 for a cut texel. The ROIs are 14 cm
bands inside a 20 cm shadow; with an 8192 map and the receiver-plane bias they are interior to the shadow (ticket 20 of F15 resolved 2 cm
casters at that size, `src/renderer/material_support.cpp:149-150`).

## Identity (images this ticket changes, accepted under owner J2 — directive N5)
- CHANGED, accepted under J2: (1) TransmissionTest under the RT-off corpus rig (`--rt off --shadows csm --lighting legacy --reflections
  probes --lighting-denoise off`): its six transmissive alpha-masked materials now cast tinted CSM shadows. This ticket records the
  image as `build/f16-defects/transmissiontest-rtoff/engine.png` (sha256 in the ticket log), the comparison image of ticket 43's column
  C3 for that model, captured twice and byte-identical before it is recorded. (2) The `masked` fixture's CSM arms (new). Any other
  image that changes in the identity run below is listed here with its cause before the ticket closes; expected: none.
- UNCHANGED (0 px / 0 ULP, both resolve modules): `visual_check` 8 benches against `build/reference-f16-base` (plain,
  `--debug-async-compute`, `--debug-graph-transients`); `tools/f16_exact.sh` 5 PFM `cmp`-identical to `build/f16-baseline/exact`;
  `f15_check` states and values (the `transmissive-shadow-*@csm` / `@rt` keys, `tools/f15_check.py:90-115`, use unmasked casters);
  `tools/f15_glass_receiver_check.py`; the Khronos corpus under its default rig (RT shadows: unchanged path); F13/F14 corpus (no masked
  transmissive caster).

## Determinism
Bit-reproducible (static capture, fixed timestep, seed 1; the fixture accumulates as `tools/f15_transport_check.py:244-246`).

## Cost
The alpha test adds one texture sample per transmittance-map fragment of a masked caster; scenes without one pay nothing (no map, or no
masked material reaches the branch). D2 band with `tools/f16_band.py` defaults (5-replica paired rotation, order reversed every replica,
median of the per-replica GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms, quiet gate; A1/H1): the shadow shaders are rebuilt into the
metallib although D2 uses `--shadows rt`. 0 GPU allocations. No struct or payload growth; descriptors unchanged (twin not needed).

## Commands (each tool takes the GPU lock itself or runs under `python3 tools/gpu_lock.py`; `--pipeline-sync` comes from the corpus
capture command, `tools/f15_corpus.py:159`)
- `python3 -I tools/f15_transport_check.py masked --binary build/release/phosphor --control-binary build/f16-base/phosphor --out
  build/f16-defects/masked` (RT + six CSM arms, each with its O twin, plus the control binary: about 16 captures, 8 min of GPU).
- TransmissionTest RT-off image (twice): `python3 tools/gpu_lock.py build/release/phosphor --bench 4 --scene
  <corpus>/TransmissionTest/glTF/TransmissionTest.gltf --corpus-rig 0,0 --render-path visibility --geometry-path mesh --rt off --shadows
  csm --lighting legacy --gi off --reflections probes --ao off --lighting-denoise off --post --tonemap aces --upscaler native --resolution
  1024x768 --warmup 48 --frames 48 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --capture
  build/f16-defects/transmissiontest-rtoff/engine.png --report build/f16-defects/transmissiontest-rtoff/report.json` (20 s each).
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f15_glass_receiver_check.py --run --out
  build/f16-defects/glass-receiver` (existing battery, about 10 min).
- `ctest --test-dir build/release --output-on-failure` (2 min); `python3 tools/gpu_lock.py tools/visual_check.sh build/release
  build/reference-f16-base` (plain and the two `EXTRA_ARGS`, 9 min); `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release
  build/f16-exact/t44a` (2 min); `python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base` and
  `python3 tools/gpu_lock.py tools/hitch_check.sh build/release` (10 min).
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f15_check.py --run --expect green --binary
  build/release/phosphor --out build/f16-defects/f15-check --only <key> ...` with one `--only` per `transmissive-shadow-*` scenario
  (`--only` takes exact names, `tools/f15_check.py:2545`; the list is `sorted(SCENARIOS)` filtered by that prefix), about 6 min.
- `python3 -I tools/f16_band.py run --out build/f16-band/t44a --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
  (about 8 min, quiet window). Battery: `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.

## Timebox and fallback
One day. If the CSM arm cannot reach the bound because of map filtering at the ROI edges (the error concentrates at the ROI border),
the ticket reports the per-ROI numbers, keeps the code fix if the unit test and the ROI interior agree, and leaves the gate unticked:
it does not move the ROIs or the bound after the measurement (F15 lesson, audit R34).

## Out of this ticket
Blended casters in the transmittance map (18); fog with CSM seeing glass (declared, R19); the support-table sentence and stale id (44b);
D07 (44c); D04 (closed off-topic by the audit: `shaders/subsurface_walk.metal:32-35`, the glass walk variant traces a transmitted exit
shadow ray); D05, D06 (documents: 46 and the spec commits).

## Proposed additions (for the planner)
- The CSM map size of the arms (8192) and the CSM-versus-RT agreement bound (5 %, the fixture's own bound) are taken from F15 precedents
  (`tools/f15_costs.py:46`, `tools/f15_transport_check.py:53`), not from a decision of F16.

## Round 1 changes
- B2 / A9: former ticket 44 split; D07 moved to its own ticket 44c; owner J2 recorded as answered (status line).
- B3 / A1: D2 band with the `tools/f16_band.py` defaults (5 replicas), never three.
- M9 / N5: the TransmissionTest RT-off image is listed as a changed image accepted under J2 and recorded as 43's C3 comparison image.
- N2: forced Apple9 judged by the verdict (CSM caster plan and ReSTIR preset change), not 0 px against native.
- N17: Blocked by 01 (lock, base binary, exactness, band) and 18 (same caster code); 04 is not needed (no `f16_check` key, no bench rig).
- Citations re-verified (`shadows.metal:202-212`, `:344-346`; `shadow_passes.cpp:282-289`; `tools/f15_costs.py:46` instead of `:47`).

## Round 2 changes
- Review round 2 m14: the stale proposal removed (the spec's identity criterion and decision 12 "Regression" list the TransmissionTest
  RT-off CSM shadow, directive N29).
- Directive R4 / R6: Blocked by 01a (lock, exactness, band tools) and 01b (base binary, base references); 18b stays (same CSM caster
  lines, an edit-order dependency, not a gate-only edge, R5). R19: every arm checked against the launcher (above).

## Round 3 changes
- No round-3 review item concerns this ticket (`shadow_math.h:77-80`, `test_shadows.cpp:320` and the four callers verified by the
  review). Directive S13: the Blocks line (43, 44b, 45, 46) equals the reverse of the Blocked-by lines. Checklist re-run: (13) Blocked
  by 01a, 01b, 18b with reasons; nothing else changed.
