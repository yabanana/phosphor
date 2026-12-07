# WP CSM report (closure attempt 7, D11, decisions D8 + CSM-scoped clamp)

Branch `closure/a7-csm` from phase/f16 0bd0f45d, not pushed.  `06024dea` v1 fix, `d9ac4bfa` judge, `56f62662` fragment, `ed133fcc` v2 engine (marker `at-csm`), the D8 commit on top.  M5 Max, correctness only.

**Reproduction / mechanism.** Ghost floor row-mean RMS 0.156 / 0.161 (RT 1.6e-5), CSM/RT ratio min 0.447, 57 % of floor px < 0.9; `lit-shadow-opaque` shadow signal 88 121 of 890 883 px in (0.98, 1] below 1.
The F15 tap compares the receiver depth at its own uv with the nearest texel and a 0.25 texel*slope bias; the floor is receiver and caster, so 100 % of floor px see "blockers" on 46 % of their search taps and the 16 taps flip with the texel grid (stored depth = the receiver plane carried to the texel centre to -3.2..+1.8 um).

**Fix v2 (`shadows.metal`, `shadow_math.h`).** Every tap reads its texel by integer coordinates and compares the receiver depth carried along its geometric-normal plane to that texel centre (cos clamped at 0.05), bias = biasWorld + 0.5 texel * slope (`kShadowPlaneSlopeBias`; v1 had no slope term and read false umbra on concave cloth).
`shadow_filter` clamps its mean to the samples' range in the CSM chain only (`SHADOW_FLAG_CSM`): unscoped, EXCL's clamp changed 8-bit C0/C1 RT-chain captures by 1 code on 23 of 24 models.  `--debug-csm-plane off` = the F15 tap (control).  Descriptors unchanged: no harvest (2830).

**Judge v2 (`f16_csm_check.py run --control plane-ignored`, API + shader validation, 7 + 4 runs, 0 messages): VERDICT PASS.**  Bands row RMS 2.1e-6 / 6.7e-7 (control 0.156 / 0.161), ratio min 1.000 (0.447); LIT-EXACT 850 530 fully lit px, 0 off (control 34 551);
EDGES ghost leak 18 / dark 557 (F15 11 / 1066), contact mass 1.11 (8.2); the pre-csm build FAILs all three gates, the control FAILs bands / lit-exact / contact.  Shadow-signal distance to RT: ghost 0.1883 -> 0.1615 mean abs, lit scene 0.00040 -> 0.00028.

**D8 (a) attribution.** pre-csm (0bd0f45d) vs at-csm (ed133fcc): judge's RT captures + CSM shadow-normal byte-identical (CSM.m3), the three CSM sun captures differ (CSM.m4 control), pre-csm fails the gates (CSM.m1), at-csm passes (CSM.m2): markers appended to `markers.json`.
Corpus C3 (CSM, RT off), frozen F15 binary vs v2: pre-csm == F15 on 7 of 9 (TT's F15 image is the 44a override, Thinwall = the D2 299 px), so the nine differences below are all this change; two corpus runs + direct captures give the same sha256 per model.
**Non-CSM identity (0 px):** `--shadows off` 9 models, `--shadows rt` 9, C0 24 and C1 24 models (RT chain), `visual_check` default, judge RT captures.
**Gate:** `C3_CSM_PINS` in `tools/f16_corpus.py` (sha256 of the nine at-csm outputs; the pin wins over D2 for Thinwall); real tool: `C3-IDENTITY PASS 9 models, 9 CSM captures pinned`; any other difference fails (4 tests in `test_f16_corpus.py`, 116 pass).

**D8 (b) CSM-to-RT distance per model (8-bit mean |CSM - RT| over the image, F15 -> v2; px changed, max code):**
ABeautifulGame 0.4273 -> 0.4468 (12471, 85) WORSE; AnisotropyBarnLamp 0.0976 -> 0.0990 (1300, 60) WORSE; AttenuationTest 0.0288 -> 0.0289 (2259, 6); IORTestGrid 1.0342 -> 1.0343 (772, 5);
IridescenceSuzanne 0.0258 -> 0.0227 (3599, 40) better; ToyCar 0.3181 -> 0.3550 (6339, 148) WORSE; TransmissionRoughnessTest 0.2627 -> 0.2698 (1725, 59) WORSE; TransmissionTest 0.1975 -> 0.1971 (1256, 31) better; ThinwallTestGrid 0.0790 -> 0.0791 (777, 15).
**The requirement "v2 <= F15 on every model" is NOT met.**  Why: (1) Attenuation / IOR / Thinwall: 91-94 % of the changed px move by 1 code, brighter (clamp: a fully lit receiver reads 1.0, F15 0.99951) while the RT reference keeps the 2^-11 step: +0.4 code on those px, no tap effect;
(2) ToyCar, ABeautifulGame, Roughness, Anisotropy (cloth, chess pieces, curved bodies): the plane carry is exact only for planes; on curved receivers v2 reads more shadow than F15 and than RT (ToyCar 5462 of 6339 changed px darker, mean -10.3 vs RT -6.1); most likely F15's uncarried quarter-texel compare over-biases (lights) there, which RT partly agrees with (not isolated further).
k trade (v1 + extra bias, changed-px error sum, F15 44.6): 0.5 -> 50.5, 0.6 -> 49.4, 0.75 -> 46.9: more bias, fewer false umbra patches, more contact leak; no tested value (<= 0.75) is <= F15 on all four, and the three clamp models cannot get there.  Strictly lower on the D11 cases (ghost floor, lit scene, Iridescence).  Decision needed: accept, or I tune k (needs a new pin set and judge numbers).

**Impact base (pre-csm) -> v2, CSM captures.** C3: px / max code in the table above.  CSM-vis benches 1-8 (1280x720, validation clean): 367705 px max 17, 0, 4928 max 1, 413430 max 41, 0, 0, 458 max 1, 13408 max 1.
23 CSM f16_check keys: base exit 0 = v2 exit 0 (fog-pane@csm-fog, @fog-opaque-depth, fog-pane-csm, shd2-coverage@csm exit 6 WITH the archive: `transparency_lit_csm_fs` archive miss, as in EXCL's base; exit 0 on both without it); max |delta| 0.087 (opaque-shadow signal 0.545, fog-pane-black 0.503, blend-ghost 0.334); k13 OVF-1 evaluates GREEN.
f15_check 4 @csm GREEN, chess shadow + pipelines GREEN with controls, glass / ttl / tts / vcolor pass, F10 oracle_csm MAE 0.001958 -> 0.001910, f10f12 identical.  `f15_transport_check csm-thin`: 6 gates pass and the occluder control fails on both (CSM-lit pane / off 0.99995 -> 1.0).  Not run: the full F13/F14 runner (the final battery covers it).  No stored reference changes (only the C3 pins).

**`lit-shadow@csm` can be lifted from the `rows.json` exclusion:** precondition below_one 48381 -> 0, max_deficit 0.00342 -> 0.0, GREEN.  D11 tightening: `csm-d11-tighten.patch` (`PRECONDITION_GATE_FRACTION` 0.5 -> 0.0, test rewritten; applies, tests pass), for the orchestrator to apply with the lift.
EXCL: its clamp hunk 6389c5f3 is superseded (CSM-scoped clamp in `ed133fcc`).  ctest: 32 f16 python tests pass; pre-existing failures not mine: `f16_collect_unit`, 11 `particle_resim_cli*` (not built), `f16_battery_python` stale until the 46c merge (merge: 209 steps, 1433, 0 problems).  Trailer: Sonnet 5.5 (the brief said Opus 5.5).
