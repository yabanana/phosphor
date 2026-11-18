# 44: Inherited defects D01–D03
Roadmap: F15 residues carried into F16 (audit section 1.6)   Blocked by: 18 — it changes the same caster test and intersection function for blended instances (decision 10, comment)   Blocks: 46
Status: OWNER-CONDITIONAL — this ticket exists only if the owner keeps item J2 of `decisions/00-owner-batch.md` ("fixed in F16, each with
a fixture that fails first, in separate commits"; alternative: recorded only). No answer is recorded yet (`00-owner-batch.md`,
"Answers"): not ready. If J2 becomes "recorded only", the ticket is deleted and D01–D03 go to the handoff as declared residues.
Split: **44a** = D01 (a behaviour change with its fixture, about one day); **44b** = D02 and the rest of D03 (declarations and comments
with their tests, an hour). The `static_assert` half of D03 is in ticket 02, because the spec freezes it there unconditionally.

Objective:
- 44a: a transmissive AND alpha-masked caster gives the same sun shadow with `--shadows csm` as with `--shadows rt`: no shadow where the
  texel is cut out, the tint where it is kept (the RT rule since F15 ticket 14). The existing fixture `masked`, run with CSM, fails
  before the fix and passes after it.
- 44b: the support table no longer declares `csm_static_cache_keeps_casters_opaque`; no comment says "124-byte" payload.

Contracts touched:
- D01. Evidence: `shaders/rt_intersections.metal:152-161` (a kept texel accumulates transmittance and the ray continues) against
  `src/renderer/shadow_math.h:77-80` (`!(alphaCutoff > 0.0f)`: a masked transmissive caster is an opaque-masked caster for CSM), the
  stale comment `:68-70` ("the ray-traced path treats a masked one as an opaque-masked caster too") and the unit test that pins the
  defect, `tests/test_shadows.cpp:320`. Sites to change: `shadowCasterTransmissive` (`shadow_math.h:77-80`) and its four callers
  `shaders/shadows.metal:152`, `shaders/shadow_cache.metal:41`, `shaders/shadow_receiver_own.h:18`,
  `src/platform/metal/shadow_passes.cpp:262` (the scan that decides whether the transmittance map exists, `:286-288`);
  `shadow_transmit_fragment` (`shaders/shadows.metal:344`) gains the alpha test of the depth caster (`:203-212`: base alpha × texture
  alpha × layer coverage, discard below the cutoff). Real content with this material class: six materials of the corpus model
  TransmissionTest are transmissive and alpha-masked (ticket 43 audit).
- D01 pipelines: the two transmittance pipelines (`shadow_passes.cpp:306-313`: `shadow_transmit_vertex` / `shadow_transmit_mesh` with
  `shadow_transmit_fragment`) keep their descriptors if the test is a run-time branch, as in the depth caster. A vertex-colour twin
  (COLOR_0 alpha, `shaders/shadows.metal:214`) would add two descriptors: if needed they are listed in the result with their targeted
  archive update; otherwise COLOR_0 alpha on a transmissive masked CSM caster is declared in the support table.
- D01 graph: no new pass; the passes "CSM transmittance N" (`shadow_passes.cpp:620-622`) now also appear for a scene whose only
  transmissive casters are masked (graph version and material revision bump at `:288`).
- D02. `src/renderer/material_support.cpp:156` (the id) and `:149` (the comment "--shadow-cache on keeps them opaque") against
  `src/platform/metal/shadow_passes.cpp:282-285` (the map exists with the static cache since F15 round 2). Tests:
  `tests/test_gltf_materials.cpp:727` (named approximations). After 44a the sentence "opaque and alpha-masked casters stop the ray"
  (`material_support.cpp:147`) is also reworded to "non-transmissive".
- D03 (rest). `shaders/reflections.metal:416` and `shaders/shadows.metal:516` say "124-byte" payload; the pin is 128
  (`shaders/rt_common.h:47`). Comments only.
- Consumers of the changed data: every scene with a transmissive alpha-masked caster under CSM (static cache included); the support
  report JSON (`materials[].features[].approximation`); nothing else.

F16 path matrix (44a; 44b changes no rendering):
- meshlet | indexed: the fixture runs with `--geometry-path mesh` (mesh caster `shadow_transmit_mesh`) and `--geometry-path indexed`
  (`shadow_transmit_vertex`); both must pass.
- indexed overflow: N/A — shadow casters are not drawn through the visibility overflow fallback.
- forced Apple9: the CSM arm with `--force-family apple9 --pipeline-sync`: 0 px against native, 0 fallback draws.
- `--rt on/off`: arm `csm` under the corpus rig (`--rt on`, ReSTIR) and arm `csm-legacy` with `--rt off --lighting legacy`.
- reconstruction and reactive mask: N/A — the fixture is a static linear capture with `--upscaler native`; no history signal changes.
- fog/atmosphere/clouds: N/A — the froxel fog with CSM sees glass as opaque (declared, audit R19) and stays so; off in the fixture.
- mirrored instances: arm `csm-mirrored` (the pane instance with scale (−1, 1, 1)): same transmittances.
- runtime activation: the map must appear when the first masked transmissive caster appears: `tools/hitch_check.sh` stays at 0 hitches
  and the fixture's first captured frame (frame 0, `--pipeline-sync`) already shows the transmitted shadow.
- partial render: N/A — no tile-memory state. Async-compute and graph-transients: the CSM arm with each flag, byte-identical PFM.
- scenes without the feature: every scene without a transmissive alpha-masked caster: identity below.

Reference: the closed form of the existing fixture (`tools/f15_transport_check.py:15-20`): left half T = 1 (cut texels), right half
T = tint (0.9, 0.5, 0.3); T measured as (M − O) / (lit − O) with the opaque-pane arm O (`:434-445`), so ambient cancels. Deterministic;
its validity is already shown by the RT arm (`volume` / `masked` passed in F15, `docs/F15_HANDOFF.md:96-97`). The RT arm is re-run as the
independent side of the comparison.

Gates:
- [ ] 44a, fixture first: `tools/f15_transport_check.py masked` gains the arm `--shadows csm` (today it sets `--shadows rt`, `:472`), with
      `--shadow-map-size 8192` as the F15 CSM rigs (`tools/f15_costs.py:47`) and the same ROIs (`:402`). Bound unchanged: relative error
      per channel <= 0.05 (`BOUND`, `:53`, the F15 transmission bound). On the unfixed tree the arm must FAIL (right half T ≈ 0 against
      0.9 / 0.5 / 0.3) — negative controls: `opaque-model` and `ignored-model` (`:456`) must fail on the fixed tree; the frozen base
      binary given as `--control-binary build/f16-base/phosphor` must fail the gate (`:26`).
- [ ] 44a: the same arm with `--shadow-cache on`, with `--geometry-path indexed`, mirrored, forced Apple9: each within the bound.
- [ ] 44a: `tests/test_shadows.cpp:320` is inverted first (a masked transmissive material IS a transmittance caster) and fails before
      the change of `shadow_math.h` — negative control: a masked material without transmission stays out (`:317` unchanged).
- [ ] 44a: CSM and RT agree on the fixture: |T_csm − T_rt| / T_rt <= 0.05 per channel and ROI (the same bound, both arms measured).
- [ ] 44b, D02: a doctest that the transmission entry of `currentSupportTable()` does not contain the stale id, written first (fails
      today); the F15 fixture that proves the declaration true is re-run: `tools/f15_glass_receiver_check.py` case `cache@csm`
      (`:41-44,424`), bound 5 % as it stands — negative control: its `cachebefore@csm` arm (`:425`).
- [ ] 44b, D03: `rg -n "124-byte" shaders` returns nothing; `metallib` unchanged in behaviour (exactness set below).

Feasibility: the transmittance map already accumulates the ln-tint of every transmissive fragment and the opaque maps already drop
transmissive casters (`shadow_math.h:68-76`); a discarded fragment adds nothing to either, which is exactly "T = 1" for a cut texel.
The ROIs are 14 cm high bands inside a 20 cm shadow; with an 8192 map and the receiver-plane bias they are interior to the shadow (the
F15 chess CSM rig resolved 2 cm casters at that size, `material_support.cpp:149-150`).
Identity: scenes without a transmissive alpha-masked caster: 0 px and 0 ULP, both resolve modules. Proof: `visual_check` 8 benches against
`build/reference-f16-base` (plain, async-compute, graph-transients); `tools/f16_exact.sh` 5 PFM `cmp`-identical; the `f15_check`
transmissive-shadow keys (`transmissive-shadow-*`, CSM and RT variants) and `tools/f15_glass_receiver_check.py` keep their states and
values; the Khronos corpus C0 column of ticket 43 is unchanged under RT shadows (the corpus rig) — TransmissionTest under the RT-off rig
CHANGES (its six masked glass materials now cast tinted shadows): a declared new image, listed in the handoff. 44b: 0 px everywhere.
Determinism: bit-reproducible (static capture, fixed timestep, seed 1; the fixture accumulates as `tools/f15_transport_check.py:244-246`).
Cost: the alpha test adds one texture sample per transmittance-map fragment of a masked caster; scenes without one pay nothing (no map,
or no masked material). D2 band A/B/A with `tools/f16_band.py` (the shadow shaders change, D2 uses `--shadows rt`): median of three GPU
p95 deltas <= 0.10 ms, 0 allocations. No struct or payload growth; pipeline descriptors unchanged unless the twin is needed (then +2).
Commands (each tool takes the GPU lock itself; `--pipeline-sync` comes from the corpus capture command, `tools/f15_corpus.py:159`):
- `python3 -I tools/f15_transport_check.py masked --binary build/release/phosphor --control-binary build/f16-base/phosphor --out
  build/f16-defects/masked` (RT and CSM arms, 2 scenes each, plus cache / indexed / mirrored / Apple9 arms: about 12 captures, 6 min).
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f15_glass_receiver_check.py --run --out
  build/f16-defects/glass-receiver` (existing battery, about 10 min).
- `ctest --test-dir build/release --output-on-failure`; `python3 tools/gpu_lock.py tools/visual_check.sh build/release
  build/reference-f16-base` (three modes, 9 min); `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t44`;
  `python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base` and `tools/hitch_check.sh build/release`.
- `python3 -I tools/f16_band.py run --out build/f16-band/t44 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor` (5 min,
  quiet window). Battery: `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.
Timebox and fallback: 44a one day. If the CSM arm cannot reach the bound because of map filtering at the ROI edges (measured: the error
concentrates at the ROI border), the ticket reports the per-ROI numbers, keeps the code fix if the unit test and the ROI interior agree,
and leaves the gate unticked: it does not move the ROIs or the bound after the measurement (F15 lesson, audit R34). 44b: no fallback.
Out of this ticket: blended casters in the transmittance map (18); fog with CSM seeing glass (declared, R19); D04 (the subsurface walk's
shadow rays: off-topic unless confirmed, audit); D05 and D06 (documents: 46 and the spec commits).

## Findings recorded while writing

1. D01 is pinned by a unit test: `tests/test_shadows.cpp:320` asserts the defective rule with the comment "as in RT", which stopped being
   true with the F15 ticket-14 closure. The audit cites only the shader and the header.
2. D03 is split by the spec itself (the `RtPayloadLite` assert is listed among the frozen layouts) while owner item J2 makes all of D03
   conditional: if the owner answers "recorded only", the assert of ticket 02 still lands.
3. The audit and decision 10 call D01–D03 "D01…"; the spec uses "[D01]", "[D03]", "[D13]" for decisions 01, 03, 13. Two meanings of one label.

## Proposed additions (for the planner)

- The shadow-map size of the CSM arm (8192) and the CSM-versus-RT agreement bound (5 %, reusing the fixture's bound) are fixed here from
  F15 precedents, not from a decision of F16.
- Whether the changed TransmissionTest image under CSM needs an owner acknowledgement as a new baseline (it is not one of the corpus
  baselines: the corpus rig uses RT shadows).
