# 43: Khronos corpus with transparency and the transport matrix
Roadmap: F16.1, F16.2
Blocked by: 01a — GPU lock; 01b — frozen base binary `build/f16-base/phosphor`, baselines `build/f16-baseline/corpus` and
`build/f16-baseline/corpus-apple9`; and every ticket that changes an image of the four owner baselines or of the transport columns, so
that the baselines are frozen once (directive N5; a re-baseline needs the owner): 10 — overflow merge of blended rows (Guides Material
spheres overlap); 11 — back-to-front instance order; 14a, 14b — lit blended surfaces, fragment and variants (three of the four BLEND
materials are lit and textured); 15a, 15b — sun visibility of transparent fragments, ray and CSM (the corpus rig has the RT sun, the
RT-off rig the CSM sun); 16 and 17 — DDGI and fog on transparent fragments (the rig has `--gi off` and no fog, but they edit the shared
transparent fragment code: N5 lists them); 18a, 18b — ray and light-list rules and CSM rules of blended casters (pixels OUTSIDE the
blended mask change); 19 — one stream with culling off, back faces, double-sided, mirrored; 24 — `--transmission` routing and the
per-material transport in the support report (C2, C4); 26, 27, 27b — the raster transport, thin-walled, volume (seven of the nine
transmission models carry `KHR_materials_volume`), foreground test and off-screen fallback (C2, C4); 44a — the TransmissionTest image
of column C3 (D01); 44c — directive N5 says "ticket 43 runs after 44": D07 acts only in overflow frames and the corpus asserts none,
so no corpus image is expected to move, but the list of images accepted under J2 (N5) must be closed before the baselines freeze.
Not blocked by: 04 (the corpus runner is `tools/f16_corpus.py`, not the bench class or `f16_check`); 13a, 13b (the corpus never
overflows: `meshlets.overflow_frames == 0` is asserted per capture); 29 (no corpus model uses `KHR_materials_dispersion`); 12, 20a,
20b, 22 (no image of this matrix depends on them). 44c IS a blocker (above; review round 2 m10).
Blocks: 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: 3dc60941; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): row 17 carried from attempt 5 (head 475d7393, attempt-6 identity): 43-RUN FAIL by the gate rule (C1-BLEND unattributed 566 / 19 / 612 px after the diag column; C3-IDENTITY TransmissionThinwallTestGrid 299 px attributed to 44a's code generation and accepted, D13), 43-APPLE9 FAIL (565 / 19 / 612), 43-VALIDATE PASS; C0-IDENTITY 24, C1-UNCHANGED 20, C1-REPEAT 4, C1-GRAPH-FLAGS 4, C2-C4-TRANSPORT 9 and PATH-CHECKS 24 PASS; G1 baselines NOT frozen; PARTIAL: 43-RUN and 43-APPLE9 FAIL, baseline freeze open. Planning status before writing: ready (round 3 corrected) — about one agent-day (one corpus run with its columns, comparisons and notes), one owner; nothing run yet. The spec, decision 12 "Regression" and owner item G1 now name the four models.

Objective: the 24-model corpus (commit 8f49239, `tools/khronos_corpus.json:3`) is rendered again and gives three results: with
`--transparency off` every model is byte-identical to the main baseline; with the defaults only the four models that contain a blended
material change, only inside the pixels covered by blended surfaces or in attributed regions, and they become the owner-decided new
baselines (G1); the nine transmission models render under every transport (`rt`, `raster` with RT, `probes` without RT, `raster`
without RT) with the F15 transports unchanged. Notes, page and report say what F16 renders.

## Contracts touched
- New `tools/f16_corpus.py`: a wrapper that imports `tools/f15_corpus.py` the way `tools/f15_transport_check.py:235-241` does (it
  rewrites the command of `capture_command`, `tools/f15_corpus.py:151-165`), adding the columns below, the per-model comparison, the
  subset test and the forced-Apple9 pairs. `f15_corpus.py` keeps its behaviour, except `audit_model` (`:121`), which also returns the alpha
  modes per material (CPU, from the glTF JSON); test next to `tools/test_f15_corpus.py:86-90` (static audit test). New
  `tools/test_f16_corpus.py` (column commands, subset test, mask shift; stdlib `unittest`, the subset test on small synthetic
  8-bit images written in the test), registered in ctest by this ticket (directive R27, review round 2 m11) as `f16_corpus_python`
  next to `f15_corpus_python` (`tests/CMakeLists.txt:167-168`); 46 row 2 expects it inside ctest.
- Single owner of audit R03 (review round 2 m19): this ticket rewrites the corpus notes and the corpus test fixture that quote the
  loader warning; the loader message itself belongs to R01 (ticket 06).
- `tools/f15_corpus_notes.json:13` and `:195` (the two notes "rendered opaque until F16"): rewritten; `:151-168`
  (IridescenceDielectricSpheres, IridescenceMetallicSpheres) gain the note they never had (their "Guides Material" is BLEND).
- `tools/test_f15_corpus.py:14` (log sample quoting the warning, with a stale line number 433) and `:33` (`assertIn("BLEND", …)`): the
  sample quotes a loader message that exists at that commit (`rg -F` of the message in `src/scene/gltf_loader.cpp` must hit).
- `src/scene/gltf_loader.cpp:531-532` (the warning): removed or reworded by ticket 06 (audit R03); this ticket checks the end state:
  no current source, tool or note says "until F16".
- `tools/f15_corpus_page.py:103-175` (`build_page`) and `:194-259` (`build_report`): one column per matrix cell; the dated report
  `docs/research/2026-11-14-f15-khronos-corpus-report.md` is history and gets an F16 addendum, not an edit.
- Pipeline descriptors: none added here; every archive miss found is a defect of the ticket that added the pipeline (targeted update
  there). No GPU layout, graph pass or constant. Consumers: 45 (the corpus scenes are not costed), 46 (battery row 11).

Corpus facts (static audit of the approved copy, `jq`, no renderer; the runner's `--static` must reproduce this table or stop):

| model | BLEND materials (primitives) | note |
|---|---|---|
| ClearCoatTest | `Partial_Coating` (1), textured, lit | named "label planes" in the F15 notes |
| DiffuseTransmissionTest | `textbehind` (1), unlit, base alpha 0.25 | |
| IridescenceDielectricSpheres | `Guides Material` (3), textured, lit | not in the F15 notes |
| IridescenceMetallicSpheres | `Guides Material` (3), textured, lit | not in the F15 notes |

No other model has a BLEND material; no material combines BLEND with transmission; none uses `KHR_materials_dispersion`. Nine models
have transmission materials: TransmissionTest (12, six of them also alpha-masked), TransmissionRoughnessTest (5),
TransmissionThinwallTestGrid (10), AttenuationTest (16), IORTestGrid (20), IridescenceSuzanne (3), ABeautifulGame (2), ToyCar (1),
AnisotropyBarnLamp (1).

Matrix. Base rig = `tools/f15_corpus.py:151-165` (`--bench 4 --scene <model> --corpus-rig Y,P --render-path visibility --geometry-path
mesh --rt on --shadows rt --lighting restir --gi off --reflections rt --ao off --lighting-denoise custom --post --tonemap aces
--upscaler native --resolution 1024x768 --warmup 48 --frames 48 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync
--capture … --report …`). RT-off rig = the same with `--rt off --shadows csm --lighting legacy --reflections probes --lighting-denoise off`
(the flags of the F15 key `transmission-rtoff`, `tools/f15_check.py:817-818`, plus the cascaded sun shadow).

| column | models | extra arguments | compared with |
|---|---|---|---|
| C0 off | 24 | `--transparency off` | 01b baseline `build/f16-baseline/corpus`, byte-identical PNG |
| C1 default | 24 | — | the 20 models without BLEND: 01b baseline; the four: new baselines (G1) |
| C2 raster, RT | 9 | `--transmission raster` | C1 (must differ), qualitative page |
| C3 probes, no RT | 9 | RT-off rig | eight models: the same rig on the frozen base binary `build/f16-base/phosphor`, byte-identical; TransmissionTest: the image recorded by ticket 44a (`build/f16-defects/transmissiontest-rtoff/engine.png`: D01 changes its CSM shadows, accepted under owner J2, directive N5), byte-identical |
| C4 raster, no RT | 9 | RT-off rig + `--transmission raster` | C3 (must differ), qualitative page |
| A9 forced Apple9 | 5 (the four BLEND models, TransmissionTest) | `--force-family apple9` on C0, C1 and (TransmissionTest) C2 | see path matrix |

## F16 path matrix
- meshlet: every capture. indexed overflow: N/A — the corpus never overflows (`meshlets.overflow_frames == 0` asserted per capture).
- forced Apple9 (directive N2): the corpus rig has preset-dependent passes (ReSTIR presets `direct_lighting_passes.cpp:174`, custom
  denoiser `denoise_passes.cpp:82`), so native vs Apple9 0 px fails by construction and is not used. Evidence instead: (a) C0 of the five
  models under `--force-family apple9 --pipeline-sync` is byte-identical to the forced-Apple9 capture of the frozen base binary
  (`build/f16-base/phosphor --force-family apple9`, main 06750122): 01b freezes it as `build/f16-baseline/corpus-apple9` (`tools/f16_apple9.sh --corpus`, 24 models; if that record is missing, captured by this ticket in
  the same run with the base binary, same definition as N2's baseline); (b) C1 of the four BLEND models under forced Apple9: the subset
  test against the forced-Apple9 C0 capture with the forced-Apple9 rows mask (verdict), `pass_present`, 0 fallback draws; (c) C2 of
  TransmissionTest under forced Apple9 renders, 0 fallback draws. Every A9 report: `hardware.effective_capabilities == apple9`.
- `--rt on/off`: columns C1 / C2 (on) and C3 / C4 (off).
- reconstruction: native only. The corpus rig is lit, so the MetalFX temporal scaler is refused (`src/core/launch_options.cpp:1360`);
  MetalFX temporal denoised is excluded from F16 (owner B3).
- fog / atmosphere / clouds: N/A — off in the rig (17 owns fog on transparents).
- mirrored instances: reported per model (count of negative-determinant instances); no gate here (19 owns the rule).
- runtime activation: N/A (22). partial render: N/A (12; the corpus is far below the 4 M cap, `transparency.capped_triangles == 0`
  asserted).
- async-compute and graph-transients: C1 of the four BLEND models with each flag: byte-identical to C1.
- scenes without the feature: the 20 models: `report.transparency.pass_present == false`, 0 px against 01b.

## Reference
No numeric reference: the corpus page is qualitative by design (no image-based lighting, another tonemap; `docs/F15_HANDOFF.md:143-144`);
the Render Fidelity goldens are not approved for download (audit R37). The numeric gates of the same features are OIT-1…5, LIT-1…3,
SHD-1…3 and RAS-1…5 on the procedural rigs. Independent check used here: the coverage mask of a second capture with `--oit-debug rows`.

## Gates (identity criterion of the spec and decision 12 "Regression"; no new threshold)
- [x] C0: 24 of 24 byte-identical to the 01b baseline — negative control `c1-differs`: the same comparison applied to C1 of ClearCoatTest
      must report differing pixels.
- [ ] C1, 20 models: 0 px, pass absent. C1, four models: pass present, `covered_pixels_last > 0`, every pixel that differs from C0 lies
      inside the mask of a second capture with `--oit-debug rows` (pixels with at least one row) or in a region attributed by the
      diagnostic captures (Timebox), 0 fallback draws, 0 archive misses, exit 0 with the `EXIT 0` marker — negative control
      `mask-shifted`: the subset test with the mask shifted by 64 px must fail (unit test and one real pair). — open at the final battery (attempt 6): C1-BLEND FAIL by the gate rule (unattributed 566 / 19 / 612 px after the diag column, D13); C1-UNCHANGED 20 models PASS (attempt 5, carried)
- [ ] Baseline freeze of the four models (G1): each C1 image captured twice and byte-identical, frozen only when every ticket of the
      "Blocked by" list has landed (N5); recorded with sha256 in the ticket log and in `build/f16-baseline/corpus-f16/`. — open at the final battery (attempt 6): G1 baselines not frozen (D13); C1-REPEAT 4 models PASS (twice captured, byte-identical)
- [ ] C3: eight models byte-identical to the base binary, TransmissionTest byte-identical to the 44a image (owner item C1: `auto` keeps
      the F15 behaviour without RT) — negative control: C4 of TransmissionTest must differ from C3. — open at the final battery (attempt 6): C3-IDENTITY FAIL: TransmissionThinwallTestGrid differs by 299 px, attributed to 44a's code generation and accepted (D13), not a pass by rule
- [x] C2 and C4: 9 of 9 render, 0 fallback draws, 0 archive misses; the support report of every transmission material names its
      transport (user story 21) — negative control: C2 of TransmissionTest must differ from C1 (otherwise the option is not routed).
- [ ] A9 (a)–(c) above — negative control: (a)'s comparison applied to C1 vs C0 under Apple9 of ClearCoatTest must report differing
      pixels. — open at the final battery (attempt 6): 43-APPLE9 FAIL: A9-C1-BLEND unattributed 565 / 19 / 612 px (D13)
- [x] `--validate` (API + shader validation, archive off, as `tools/f15_corpus.py:17`) on C1 of the four models and C2 / C4 of the nine:
      0 validation failures, only the known notices (`KNOWN_NOTICE`, `tools/f15_corpus.py:176`).
- [x] `rg -n "until F16" src tools` returns nothing; the notes of the four models state what is composited and which approximations apply.

## Feasibility
C0, C3 and A9 (a) are identities of unchanged code paths behind options (C3's TransmissionTest against the image of the tree that
introduced its only intended change); the subset test holds because transparents write neither depth nor motion and the composite is
bit-identical where no transparent covers a pixel (spec, "Transparency composite"). Risk: blended surfaces leave the visibility buffer,
so shadows (coverage shadows of ticket 18), reflections and DI behind them change OUTSIDE their own pixels: the subset test can fail for
a legitimate reason; handled by attribution (Timebox), not by a tolerance.

## Identity
0 px (8-bit PNG, byte-identical) for C0, C3 and A9 (a) and for the 20 models of C1; exact resolve module for models with material
features, fast for the others (F15 rule); new baselines decided by the owner (G1) for the four models; the TransmissionTest RT-off image
is the J2-accepted image of 44a (N5), not a corpus baseline.

## Determinism
Bit-reproducible: fixed timestep, `--lighting-seed` default, one settled frame; each new baseline is captured twice and must be
byte-identical before it is frozen.

## Cost
24 + 24 + 9 + 9 + 9 (base binary, eight used) + 9 + 4 mask + A9 (5 C0 + 5 base-binary C0 + 4 C1 + 1 C2) + 8 graph-flag captures ≈ 120
captures of 10–25 s: about 40 min of GPU; the validation pass about 20 min more. No D2 band (no engine change in this ticket); no struct
or payload growth.

## Commands (the runner takes the GPU lock itself, default `/tmp/phosphor-gpu-verification.lock`; never wrapped in `gpu_lock.py`)
- `python3 -I tools/f16_corpus.py --static --corpus <approved copy> --out build/f16-corpus/t43` (seconds, no GPU; the corpus is not
  downloaded again: owner item I1).
- `python3 -I tools/f16_corpus.py --run --columns c0,c1,c2,c3,c4 --binary build/release/phosphor --base-binary build/f16-base/phosphor
  --baseline build/f16-baseline/corpus --c3-override TransmissionTest=build/f16-defects/transmissiontest-rtoff/engine.png --corpus
  <approved copy> --out build/f16-corpus/t43` (35 min).
- `python3 -I tools/f16_corpus.py --apple9 --binary build/release/phosphor --base-binary build/f16-base/phosphor --corpus <approved
  copy> --out build/f16-corpus/t43` (6 min); `python3 -I tools/f16_corpus.py --validate --columns c1,c2,c4 …` (20 min).
- `python3 -I tools/test_f15_corpus.py` and `python3 -I tools/test_f16_corpus.py` (seconds).
- Battery: `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between the run and the validation pass.

## Timebox and fallback
One day. If pixels outside the mask change on a BLEND model, each connected region is attributed (coverage shadow of a blended caster,
reflection or DI of the surface behind) with one diagnostic capture per cause (`--shadows off`, `--reflections off`); attributed regions
are listed in the notes and the model's gate becomes "differences attributed", reported as such; unattributed pixels keep the ticket
open. No fallback for C0, C3 and A9 (a).

## Out of this ticket
Numeric accuracy of blended lighting and of the raster transport (14–19, 26–28); dispersion (29: no corpus model uses it, no download
approved); the F13/F14 corpus (46); the D01 fix itself and its fixture (44a).

## Findings (recorded while writing; status after round 1)
1. Four corpus models have blended materials, not two: resolved — spec, decision 12 "Regression" and owner G1 restated for four.
2. Three of the four BLEND materials are lit and textured; only `textbehind` is unlit: 14 is a blocker (kept).
3. Seven of the nine transmission models have volume materials: 27 is a blocker (kept).
4. The loader warning is owned by 06 (R03); this ticket checks the end state.

## Proposed additions (for the planner)
- A rule for legitimate changes outside the blended pixels (coverage shadows, reflections of what is behind): the spec's "only inside"
  expectation has no tolerance; this ticket uses attribution, never a pixel tolerance.
- Whether the RT-off rig (`--shadows csm --lighting legacy --reflections probes`) becomes a declared second rig of the corpus runner.

## Round 1 changes
- M9: C3 compares TransmissionTest with the 44a image (J2, N5), the other eight with the base binary; forced Apple9 against the
  base-binary forced-Apple9 capture and by verdict (N2), never native 0 px.
- M10 / N5: Blocked by every image-changing ticket (10, 11, 14–19, 24, 26, 27, 27b, 44a, 44c) plus 01; baselines frozen only after
  them; non-blockers stated with reasons (04, 12, 13, 20, 22, 29). (Corrected in round 2: 44c was wrongly listed here as a
  non-blocker.)
- m22: no reference to ticket 21; MetalFX temporal denoised excluded (owner B3).
- Status line: the "blocked as written in the spec" note removed (four models in spec, decision 12, G1).
- Citations re-verified (`tools/test_f15_corpus.py:86-90`, `src/scene/gltf_loader.cpp:531-532`, `tools/f15_corpus.py:121,151-165,176`).

## Round 2 changes
- Review round 2 m10: 44c is a blocker everywhere (header and round-1 note agree); the split names 14a, 14b, 15a, 15b, 18a, 18b, 13a,
  13b, 20a, 20b are used.
- Review round 2 m11 / directive R27: `tools/test_f16_corpus.py` is registered in ctest (`f16_corpus_python`) by this ticket.
- Review round 2 m19 / audit R03: this ticket is the single owner of the corpus notes and the corpus test fixture.
- Directive R4 / R6: Blocked by 01a (lock) and 01b (base binary, corpus baselines). R19: the base rig is `tools/f15_corpus.py:151-165`
  unchanged; the RT-off rig (`--rt off --shadows csm --lighting legacy --reflections probes --lighting-denoise off`) uses no RT feature
  (`src/core/launch_options.cpp:1364,1371-1372`); `--transmission raster` is refused only with `--transparency off`, outside the
  visibility path or with `--lighting-denoise metalfx` (03's row), none of which the columns set; the `--material-scenario` environment
  rule (`:1391`) does not apply to bench 4.

## Round 3 changes
- No round-3 review item concerns this ticket (precision checklist all met, review round 3). Directive S13: the Blocks line (45, 46)
  equals the reverse of the Blocked-by lines (checked by script over every ticket). Checklist re-run: (11) the base and RT-off rigs are
  unchanged and accepted (`tools/f15_corpus.py:151-165`, `src/core/launch_options.cpp:1364,1371-1372`; R19); (13) Blocked by
  unchanged (01a, 01b and the image-changing tickets of N5, 44a and 44c included).
