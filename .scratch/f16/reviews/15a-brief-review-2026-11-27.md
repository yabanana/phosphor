# Review of draft briefs 15a / 15a1 (2026-11-27, Opus, independent) — apply AFTER 22 and 14b merge

Reviewer's probe files: scratchpad/review15a-probe1..4, review15a-val. Merge order 12 (merged 0f90b095) -> 22 -> 14b -> 15a.

ORCHESTRATOR DECISIONS (binding for the applier):

F1 (high) delta (b) after 22 is 15a's: make it a numbered resolution with exact text in 22's `prewarmLit`
(`if (sunRay()) { pair.mesh = request(transparencyLitRtMeshDesc(mask, listBits)); pair.indexed = ...RtIndexedDesc(mask, listBits); } else { 14a's two lines }`
— take 22's MERGED text), re-type 15A-DELETED-LINES `transparency_passes_lit.cpp` to the real count (reviewer: 4), add a P6 `prewarmLit`
needle + canary (RT desc -> lit desc), H6 members after 22's `burstPrewarm_` / `burstPrewarmBits_`; 22's pins (q), (k) stay green (verify).
F2 delta (c) after 14b: drop the `applyVertexColorTwins` clause (14b composes `_vc` inside transparencyLit*Desc; forward_variants.cpp not allowed,
src/pipeline in PRODUCERS gate); the RT `_vc` fragment twin copies 14b's `TransparencyVertexOutVC` verbatim with a pin comparing it to 14b's;
(c) mandatory once 14b is merged (it will be).
F3 re-anchor everything at the tip after 22 and 14b (12 already merged: H1 placement after transparencyLitIndexedDesc before 12's burst desc;
H6 methods vs 12's setBurst; 15a1 constants placement — make B1 and the procedure agree; all line numbers).
F4 15a1 seed-noise rule is vacuous (no created module reads --lighting-seed with the ticket's flags; opaque RT sun ray seed = shadowHash(index^frameIndex^...),
shaders/shadows.metal:564): DECISION — measure temporal noise from a second capture at another frame of the same run (frame 126:
`--capture-linear-frame 126 --export-reference-frame 126` or the runner's equivalent; cone samples depend on frameIndex); verify the opaque
and transparent sun rays both depend on frameIndex so the rule can discriminate; record the departure from the ticket text.
F5 H9 `declareSunRayReads`: `if (rt_ == nullptr || !present() || !rt_->active()) return;` (22's forcePresent / always-present makes a pass present
with no blended instance; declareTraceReads throws without a graph TLAS); update READS_BODY pin.
F6 15a1 Common rules: copy 41b's block verbatim, adapting ids, paths, test command; plan output dirs a new `<n>` each time.
F7 IFT creation: DECISION — create the per-slot intersection function tables at the `requestLit` wait (pair final; no AS buffers needed),
so no IFT allocation lands in measured frames; pair-change churn (route toggle with RT, shader reload) recorded in the R8 ledger.
F8 T4 adds: AS -> Fragment queue barrier unproven (F2.3: compute/render/blit -> Fragment; F9: AS -> Dispatch only); D5b had no object stage and
an unspecialised linked function (RT pair specialises rt_alpha_lite with 28/22/25/26/27; compute precedent reflection_rt_lobe); ICB inheritance
also decides the R12 (b) fallback (not independent).
F9 shadows.metal citations: shadowSunRt :552-583, LIGHT_VALID :563, towardLight :565, cone :566, flip :567-568, rtOffsetRay :570, tmax :573,
shadow_sun_rt_lite :592-599 (re-verify at the tip).
F10 15a1: B5 (e) tolerance abs 1e-6; 15A1-ONE-KEY-MODULE control = the gate's own command on a failing input; 15A1-KEYS-PLANNED control fresh dir
per run, no cp (no-delete form `$0-<sha>-$$` style, braced parameters); R3 control must call new code or be relabelled as a tolerance check.
F11 declare: R14 makes "opaqueAlphaTests contribution 0" vacuous (ledger: not measured); --debug-oit-burst + RT draws the unlinked burst pipeline.

Clean per reviewer: R2-R14 / RB8 justified; R6 holds (load order engine.cpp:1341/1343) with F5; metal-cpp signatures; GpuMemory; S1 compiles;
identity classes; pins able to fail; red step; validator; 15a1 numbers (mask 171930/139270/136286/3184/133102, kept 0.95571, 9729 shadowed,
penumbra 0 roi pixels within 1 px); runner count 65 -> 71 (recompute after 22b / 14b1 / 12b).
