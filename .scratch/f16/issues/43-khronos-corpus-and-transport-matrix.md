# 43: Khronos corpus with transparency and the transport matrix
Roadmap: F16.1, F16.2   Blocked by: 14 — three of the four corpus models with blended materials use LIT blended materials; 26 — the raster transport, thin-walled; 27 — seven of the nine transmission models carry `KHR_materials_volume` (not in the index, finding 3)   Blocks: 45, 46
Status: ready after 14, 26, 27 — nothing run yet. BLOCKED AS WRITTEN IN THE SPEC: its identity criterion names two models, the corpus has four (finding 1).

Objective: the 24-model corpus (commit 8f49239, `tools/khronos_corpus.json:3`) is rendered again and gives three results: with
`--transparency off` every model is byte-identical to the main baseline; with the defaults only the models that contain a blended
material change, and only inside the pixels covered by blended surfaces, and they become the owner-decided new baselines; the nine
transmission models render under every transport (`rt`, `raster` with RT, `probes` without RT, `raster` without RT) with the F15
transports unchanged. Notes, page and report say what F16 renders.

Contracts touched:
- New `tools/f16_corpus.py`: a wrapper that imports `tools/f15_corpus.py` the way `tools/f15_transport_check.py:235-241` does (it
  rewrites the command of `capture_command`, `tools/f15_corpus.py:151-165`), adding the columns below, the per-model comparison and the
  subset test. `f15_corpus.py` keeps its behaviour, except `audit_model` (`:121-148`), which also returns the alpha modes per material
  (CPU, from the glTF JSON); test in `tools/test_f15_corpus.py:84-90`.
- `tools/f15_corpus_notes.json:13` and `:195` (the two notes "rendered opaque until F16"): rewritten; `:151-168` (IridescenceDielectricSpheres,
  IridescenceMetallicSpheres) gain the note they never had (their "Guides Material" is BLEND).
- `tools/test_f15_corpus.py:14` (log sample quoting the warning, with a stale line number 433) and `:33` (`assertIn("BLEND", …)`): the
  sample quotes a loader message that exists at that commit (`rg -F` of the message in `src/scene/gltf_loader.cpp` must hit).
- `src/scene/gltf_loader.cpp:531-533` (the warning): removed or reworded by ticket 06 (audit R03); this ticket checks the end state:
  no current source, tool or note says "until F16".
- `tools/f15_corpus_page.py:103-175,194-259` (page and report builders): one column per matrix cell; the dated report
  `docs/research/2026-11-14-f15-khronos-corpus-report.md:77,343` is history and gets an F16 addendum, not an edit.
- Pipeline descriptors: none added here; every archive miss found is a defect of the ticket that added the pipeline (targeted update
  there). No GPU layout, graph pass or constant. Consumers: 45 (cost of the corpus scenes is not measured), 46 (battery row).

Corpus facts (static audit of the approved copy, done for this ticket with `jq`, no renderer):

| model | BLEND materials (primitives) | note |
|---|---|---|
| ClearCoatTest | `Partial_Coating` (1), textured, lit | named "label planes" in the F15 notes |
| DiffuseTransmissionTest | `textbehind` (1), unlit, base alpha 0.25 | |
| IridescenceDielectricSpheres | `Guides Material` (3), textured, lit | not in the F15 notes |
| IridescenceMetallicSpheres | `Guides Material` (3), textured, lit | not in the F15 notes |

No other model has a BLEND material; no material combines BLEND with transmission; none uses `KHR_materials_dispersion`. Nine models
have transmission materials: TransmissionTest (12, six of them also alpha-masked), TransmissionRoughnessTest (5),
TransmissionThinwallTestGrid (10), AttenuationTest (16), IORTestGrid (20), IridescenceSuzanne (3), ABeautifulGame (2), ToyCar (1),
AnisotropyBarnLamp (1). The runner's audit must reproduce this table or stop.

Matrix (base rig = `tools/f15_corpus.py:153-160`: `--bench 4 --scene <model> --corpus-rig Y,P --render-path visibility --geometry-path
mesh --rt on --shadows rt --lighting restir --gi off --reflections rt --ao off --lighting-denoise custom --post --tonemap aces --upscaler
native --resolution 1024x768 --warmup 48 --frames 48 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --capture … --report …`;
RT-off rig = the same with `--rt off --shadows csm --lighting legacy --reflections probes --lighting-denoise off`, the flags of the F15
key `transmission-rtoff`, `tools/f15_check.py:817-818`, plus the cascaded sun shadow):

| column | models | extra arguments | compared with |
|---|---|---|---|
| C0 off | 24 | `--transparency off` | 01b baseline `build/f16-baseline/corpus`, byte-identical PNG |
| C1 default | 24 | — | the 20 models without BLEND: 01b baseline; the four: new baselines |
| C2 raster, RT | 9 | `--transmission raster` | C1 (must differ), qualitative page |
| C3 probes, no RT | 9 | RT-off rig | the same rig on the frozen base binary `build/f16-base/phosphor`, byte-identical |
| C4 raster, no RT | 9 | RT-off rig + `--transmission raster` | C3 (must differ), qualitative page |

F16 path matrix: meshlet — every capture; indexed overflow — N/A, the corpus never overflows (`meshlets.overflow_frames == 0` is
asserted per capture); forced Apple9 — the four BLEND models (C1) and TransmissionTest (C2) with `--force-family apple9`, `--pipeline-sync`
kept: 0 px against native, `hardware.effective_capabilities` = apple9, 0 fallback draws; `--rt on/off` — columns C2 / C4 and C1 / C3;
reconstruction — native only: the corpus rig is lit, so the MetalFX temporal scaler is refused (`src/core/launch_options.cpp:1360`) and
the denoised mode belongs to ticket 21; fog/atmosphere/clouds — N/A, off in the rig (17 owns fog); mirrored instances — reported per
model (count of negative-determinant instances), no gate here (19); runtime activation — N/A (22); partial render — N/A (12);
async-compute and graph-transients — C1 of the four BLEND models with each flag: byte-identical to C1; scenes without the feature — the
20 models: `report.transparency.pass_present == false`, 0 px.

Reference: no numeric reference: the corpus page is qualitative by design (no image-based lighting, another tonemap;
`docs/F15_HANDOFF.md:143-144`), the Render Fidelity goldens are not approved for download (audit R37). The numeric gates of the same
features are OIT-1…5, LIT-1…3 and RAS-1…5 on the procedural rigs. Independent check used here: the coverage mask below.

Gates (identity criterion of the spec and decision 12 "Regression"; no new threshold):
- [ ] C0: 24 of 24 byte-identical to the baseline — negative control `c1-differs`: the same comparison applied to C1 of ClearCoatTest
      must report differing pixels.
- [ ] C1, 20 models: 0 px, pass absent. C1, four models: pass present, `covered_pixels_last > 0`, every pixel that differs from C0 lies
      inside the mask of a second capture with `--oit-debug rows` (pixels with at least one row), 0 fallback draws, 0 archive misses, exit
      0 with the `EXIT 0` marker — negative control `mask-shifted`: the subset test with the mask shifted by 64 px must fail (unit test and
      one real pair).
- [ ] C3: 9 of 9 byte-identical to the base binary (owner item C1: `auto` keeps the F15 behaviour without RT) — negative control: C4 of
      TransmissionTest must differ from C3.
- [ ] C2 and C4: 9 of 9 render, 0 fallback draws, 0 archive misses; the support report of every transmission material names its
      transport (user story 21) — negative control: C2 of TransmissionTest must differ from C1 (otherwise the option is not routed).
- [ ] `--validate` (API + shader validation, archive off, as `tools/f15_corpus.py:17`) on C1 of the four models and C2 / C4 of the nine:
      0 validation failures, only the known notices (`KNOWN_NOTICE`, `tools/f15_corpus.py:176`).
- [ ] `rg -n "until F16" src tools` returns nothing; the notes of the four models state what is composited and which approximations apply.

Feasibility: C0 and C3 are identities of unchanged code paths behind options; the subset test holds because transparents write neither
depth nor motion and the composite is bit-identical where no transparent covers a pixel (spec, "Transparency composite"). Risk: lit
blended surfaces remove the surface from the visibility buffer, so shadows, reflections and DI behind them change OUTSIDE their own
pixels (a blended caster now casts a coverage shadow, decision 10): the subset test can fail for a legitimate reason. See Timebox.
Identity: 0 px (8-bit PNG, byte-identical) for C0 and C3 and for the 20 models of C1, exact resolve module for the models with material
features, fast for the others (F15 rule); new baselines, decided by the owner (G1), for the four models.
Determinism: bit-reproducible: fixed timestep, `--lighting-seed` default, one settled frame; each new baseline is captured twice and
must be byte-identical before it is frozen.
Cost: 24 + 24 + 9 + 9 + 9 + 9 (base binary) + 4 mask + 5 Apple9 pairs + 8 graph-flag captures ≈ 110 captures of 10–25 s: about 35 min of
GPU; the validation pass about 20 min more. No D2 band (no engine change in this ticket); no struct or payload growth.
Commands (the runner takes the GPU lock itself, default `/tmp/phosphor-gpu-verification.lock`; never wrapped in `gpu_lock.py`):
- `python3 -I tools/f16_corpus.py --static --corpus <approved copy> --out build/f16-corpus/t43` (seconds, no GPU; the corpus is not
  downloaded again: owner item I1).
- `python3 -I tools/f16_corpus.py --run --columns c0,c1,c2,c3,c4 --binary build/release/phosphor --base-binary build/f16-base/phosphor
  --baseline build/f16-baseline/corpus --corpus <approved copy> --out build/f16-corpus/t43` (35 min).
- `python3 -I tools/f16_corpus.py --validate --columns c1,c2,c4 …` (20 min); `python3 -I tools/f16_corpus.py --apple9 …` (3 min).
- `python3 -I tools/test_f15_corpus.py` and `python3 -I tools/test_f16_corpus.py` (seconds).
- Battery: `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between the run and the validation pass.
Timebox and fallback: one day. If pixels outside the mask change on a BLEND model, each connected region is attributed (shadow of a
blended caster, reflection or DI of the surface behind) with one diagnostic capture per cause (`--shadows off`, `--reflections off`);
attributed regions are listed in the notes and the model's gate becomes "differences attributed", reported as such; unattributed pixels
keep the ticket open. No fallback for C0 and C3.
Out of this ticket: numeric accuracy of blended lighting and of the raster transport (14–17, 26–28); dispersion (29: no corpus model
uses it and no download is approved); the F13/F14 corpus (46); CSM shadows of the six transmissive alpha-masked materials of
TransmissionTest under the RT-off rig, which show defect D01 until ticket 44 (C3 compares like with like, so it does not hide it).

## Findings recorded while writing

1. The spec ("Identity criterion"), decision 12 ("Regression") and owner item G1 say that two corpus models have blended materials
   (ClearCoatTest, DiffuseTransmissionTest). The corpus has four: IridescenceDielectricSpheres and IridescenceMetallicSpheres each use a
   BLEND "Guides Material" on three primitives. `tools/khronos_corpus.json` carries no per-material data and the F15 notes never
   mention these two (`tools/f15_corpus_notes.json:151-168`); the claim came from the notes (code map 4, "Surprises").
2. Three of the four BLEND materials are lit and textured; only `textbehind` is unlit. The corpus therefore needs ticket 14, as the index says.
3. The index blocks this ticket by 14 and 26 only; seven of the nine transmission models have volume materials (all but TransmissionTest
   and ToyCar: AttenuationTest 11, IORTestGrid 20, TransmissionRoughnessTest 5, TransmissionThinwallTestGrid 5, IridescenceSuzanne 3,
   ABeautifulGame 2, AnisotropyBarnLamp 1), which need ticket 27.
4. The spec's "blended materials rendered opaque" warning is owned twice: audit R03 gives the test fixture and notes to the commit of R01
   (ticket 06), the index gives the corpus to this ticket.

## Proposed additions (for the planner)

- Owner item G1 restated for four models (new baselines: ClearCoatTest, DiffuseTransmissionTest, IridescenceDielectricSpheres,
  IridescenceMetallicSpheres).
- A rule for legitimate changes outside the blended pixels (coverage shadows, reflections of what is behind): the spec's "only inside"
  expectation has no tolerance; this ticket uses attribution.
- Whether the RT-off rig (`--shadows csm --lighting legacy --reflections probes`) becomes a declared second rig of the corpus runner.
