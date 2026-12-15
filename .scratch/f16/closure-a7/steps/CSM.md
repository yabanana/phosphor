# CSM: procedure text of the step fragments `CSM.json` (closure round attempt 7, decision D11)

Boxes closed: the D11 residue of the F15 CSM sun path (docs/F16_HANDOFF.md, D11): (a) acne bands on the ghost-room floor under `--shadows csm`
and (b) a fully lit receiver reading below 1 in the opaque `shadow` signal.  Both are one defect of `shaders/shadows.metal` `shadowPcss`: the
F15 rule compared the receiver's depth at its own uv with the nearest texel's stored depth and covered the difference with a quarter-texel
slope bias.  The floor is receiver and caster at once and lies up to 0.7071 texel * slope nearer the sun at the centre of the texel a tap reads;
at a sun 20 degrees above the floor (slope 2.75) that exceeds the bias, so about half of the nearest taps of the blocker search and of the
filter read the floor as its own blocker (measured: 100 % of the floor pixels see blockers, 46 % of their search taps) and the 16-tap filter
banded the mask 0.52..1.0 along the texel grid.  The fix (F16.46 v3, `shadowPlaneTap`, `shadowPlaneTapVisible` in `src/renderer/shadow_math.h`)
raises the receiver's depth along its own geometric-normal plane to the centre of the texel each tap reads (integer `read()`, no sampler
rounding), ONE-SIDED (a change that would lower the receiver is dropped) and with the F15 bias unchanged: the carry is exact on a plane for any bias
and, tap by tap, can only light a tap the F15 rule shadowed, never darken one it lit (per tap: the PCSS penumbra estimate changes because self-blockers no longer count, so a pixel near an occluder's penumbra can read darker than under F15, the more correct value; the two-sided carry of v2, b79f43eb, read false umbra on curved receivers:
the ToyCar cloth, +0.037 code of mean distance to the RT sun, and was rejected).  It acts only in scenes without the F15.1 receiver-plane filter bias
(no transmittance map, no feature casters: the D11 scenes); scenes with that bias, all nine Khronos corpus models, keep F15's tap and `filterBias`
byte for byte.  The scope is per SCENE, not per receiver (one feature caster anywhere selects the bias for every receiver) and flips at runtime
(async transmit compile, streaming): the shadow history is keyed on the rule (`shadowTapRuleKey`, formed after the caster scan of the frame), so a flip restarts it.
Carrying on top of the F15.1 bias too (variant 7) was measured and rejected: all nine corpus captures change (32 .. 5426 px) and four models move away from the RT
sun (ABeautifulGame +11.8, Anisotropy +10.9, ToyCar +4.1, Iridescence +1.8 in 1e-4 codes); the bounded residual of featured scenes is the bias alone leaving
~3 % of the taps of a lit plane shadowed under a high sun at cascade 0.  `shadow_filter` clamps its weighted mean to the range of its
samples in the CSM chain only (the one-ulp 1 - 2^-11 step of the fast-maths division, WP EXCL's patch scoped to CSM: on the RT chain it moved the
8-bit corpus captures of 23 of 24 models by one code, which the byte-identical C0 / C1 gates against the frozen F15 baseline cannot take).  `--debug-csm-plane off` restores the F15 tap (the negative control).

Decisions applied (coordinator, 2026-12-07).  (1) C3-IDENTITY = decision D8, like D6 for R13: the non-CSM captures keep byte identity against the
frozen F15 base (`--shadows off`, `--shadows rt`, the RT chains, C0 / C1: 0 px, which the CSM-scoped clamp makes possible); the nine CSM captures of the C3
column leave the identity class and are judged by (a) attribution between the markers `pre-csm` (94292fb2, the parent of the first CSM commit) and `at-csm`
(the final CSM engine commit d495182c) with every non-CSM capture identical across them (CSM.m1 - m3), (b) quality: the CSM-to-RT distance of v3 against F15 per corpus
model (reported in `reports/CSM.md`; the tap contribution is exactly zero on all nine, the clamp moves each by +1e-4 ... +5e-4), (c) the D11 gates with their failing
control (CSM.j1).  The gate itself accepts a differing C3 capture only when its sha256 equals the pin of `C3_CSM_PINS` in `tools/f16_corpus.py` (CSM.d3);
any other difference stays a failure.  (2) The clamp of `shadow_filter` (WP EXCL's patch 6389c5f3) is CSM-only and owned by this fragment's engine commit.

### CPU: doctests and the judge's own tests (row 2)

Step CSM.d1: the nine CSM doctests (`F16.46 CSM*`, `F16.46 --debug-csm-plane*`) of `phosphor_tests` (receiver-plane gradient equals the finite difference of the projected depth for
every sun and tilt; a lit tilted plane never self-shadows while the F15 constant-depth rule does, in bands; an occluder blocks from the F15 dead band up (wider where the one-sided carry is dropped) and the carry never darkens a
tap the F15 rule lit; a concave receiver is never darker, tap by tap, than under the F15 rule while the two-sided carry reads false blockers; the cosine clamp; the launch
option; the F15.1 bias alone leaving shadowed taps under a high sun (the bounded residual) with the carry on top as model; a lookup on an exact texel border;
the scene-level tap rule flags, the history key and the source order of the key after the caster scan, each with its control).  Step CSM.d2: `tools/test_f16_csm_check.py`, the judge on synthetic captures
(banded floor fails, an RT-like floor passes, a one-ulp step fails, the guard band, edge runs, the contact mass window).
The D8 tests of `tools/test_f16_corpus.py` (the C3-IDENTITY gate accepts a differing CSM capture only with the sha256 pinned in `C3_CSM_PINS`,
any other difference stays a failure, a pin covers no other model, the pins cover the nine models) run in row 2's ctest (`f16_corpus_unit`).

### Judge under API + shader validation (row 22, GPU, no timing)

Step CSM.j1: `tools/f16_csm_check.py run --binary {BIN} --out {STEP} --control plane-ignored`.  Seven captures through `tools/run_checked.py`
with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, `--no-pipeline-archive --pipeline-sync`, `tools/f16_collect.py --only metal` per run (0
unmatched messages), then the gates: BANDS (ghost room, frame 63, HDR, two floor patches: detrended row-mean RMS and the smallest CSM / RT
ratio, RT is the reference), LIT-EXACT (`lit-shadow-opaque`, 8192 maps, frame 127, shadow signal: every channel of every pixel whose 13 x 13
RT neighbourhood is 1.0 or 1 - 2^-11, the unclamped RT chain's ulp, reads exactly 1.0), EDGES (leak / over-dark runs on the ghost floor and the lit scene against the F15 rule's,
and the ghost sphere's contact shadow mass against RT).  The same four CSM captures with `--debug-csm-plane off` are the negative control:
BANDS, LIT-EXACT and the contact mass must FAIL there (`CONTROL plane-ignored-* FAILS`).  Measured numbers: `.scratch/f16/closure-a7/reports/CSM.md`.

### Attribution between two markers (decision D8, row 22, GPU)

Step CSM.m1: the judge on the marker `pre-csm` (94292fb2, the parent of the first CSM commit f09062e4: the F15 CSM tap, unclamped `shadow_filter`): `capture` of
the seven judge captures, then `evaluate`; BANDS and LIT-EXACT FAIL there (exit 1).  Step CSM.m2: the same on the marker `at-csm` (the final v3 commit
d495182c): every gate passes.  Step CSM.m3: the captures of the judge that are not a CSM sun signal (`ghost-rt-hdr`, `ghost-rt-shadow`,
`lit-rt-shadow`, the CSM ghost room's `shadow-normal`) are byte-identical between the two markers (`cmp`).  Step CSM.m4: the negative control of CSM.m3, the
three CSM sun captures (`ghost-csm-hdr`, `ghost-csm-shadow`, `lit-csm-shadow`) differ between the markers.  The markers are in `tools/f16_battery/markers.json`
(appended by this fragment's commit; MARK owns the file; `pre-csm` is the parent of the first CSM commit, so the pair differs by the CSM change and nothing else).  The C3 corpus outputs of the final CSM engine commit (the F15 captures but for the clamp) are pinned in `tools/f16_corpus.py` (`C3_CSM_PINS`).

### The CSM rig of 15b1 on the ticket markers (row 22, GPU; closes the identity requirement of tickets 27, 27b, 28 and 29)

Tickets 27, 27b, 28 and 29 require "15b1's CSM rig at 0 ULP against the plain pre-27 / pre-27b / pre-28 / pre-29 binary" (briefs 27.md:854-856, 27b.md:1248,
28.md:1206, 29.md:1206).  The rig is the five support captures of the gated key `lit-shadow@csm` (`lit-shadow-opaque@csm`, `lit-shadow-opaque-f126@csm`,
`lit-shadow-opaque-shadow@csm`, `lit-shadow-alpha1@csm` and its `@visibility` control); the gated key itself voids on the F15 binaries (its precondition is exactly 1 since the
receiver-plane tap), so MARK's four marker runs (18.a7m.27g3, 27bh3, 28i3, 29g3) keep the five support captures, and their form-P twins leave them out of the `{CHECK}`
comparison (the final binary carries the v3 tap, which changes them by design).  The identity is proven against a build that is independent of v3:
Step CSM.m5: the CSM rig of 15b1 on the marker `pre-csm` (the same five keys, `--no-pipeline-archive` like the four marker runs; the build contains the four tickets).
Step CSM.m6: the same rig on the marker `at-csm`.  Step CSM.m7: the CSM rig of the four ticket markers equals the pre-csm run (20 `cmp` pairs, byte for byte): tickets 27 - 29 left
the CSM rig unchanged.  Step CSM.m8: the negative control of CSM.m7, the same keys differ between `pre-csm` and `at-csm` (the v3 tap changes the CSM sun), so the identity can fail.

### The three accepted row-8 changes (row 22, GPU; attempt 7, 2026-12-15)

Row 8.2 compares every F15 key's `engine.pfm` with the 01b baseline byte for byte.  The receiver-plane tap changes the CSM sun of three keys
(`transmissive-shadow-pane-sun@csm`, `transmissive-shadow-volume-pane@csm`, `transmissive-shadow-water-sun@csm`: about 10% of the pixels, max |d| 3.4e-4), declared in
`.scratch/f16/closure-a7/accepted-changes.json` (brief 46c `accepted_changes`, row 8).  The acceptance is attributed, not assumed:
Step CSM.m9: the three transmissive-shadow @csm keys of f15_check on the marker `pre-csm`.
Step CSM.m10: the three transmissive-shadow @csm keys of f15_check on the marker `at-csm`.
Step CSM.m11: the attribution of the three accepted row-8 changes to the receiver-plane tap: pre-csm equals the 01b baseline, at-csm equals the final binary's row 8.1
images (3 + 3 `cmp` pairs, byte for byte), and pre-csm differs from at-csm on all three keys (the negative control of both identities).
