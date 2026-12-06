# CSM: procedure text of the step fragments `CSM.json` (closure round attempt 7, decision D11)

Boxes closed: the D11 residue of the F15 CSM sun path (docs/F16_HANDOFF.md, D11): (a) acne bands on the ghost-room floor under `--shadows csm`
and (b) a fully lit receiver reading below 1 in the opaque `shadow` signal.  Both are one defect of `shaders/shadows.metal` `shadowPcss`: the
F15 rule compared the receiver's depth at its own uv with the nearest texel's stored depth and covered the difference with a quarter-texel
slope bias.  The floor is receiver and caster at once and lies up to 0.7071 texel * slope nearer the sun at the centre of the texel a tap reads;
at a sun 20 degrees above the floor (slope 2.75) that exceeds the bias, so about half of the nearest taps of the blocker search and of the
filter read the floor as its own blocker (measured: 100 % of the floor pixels see blockers, 46 % of their search taps) and the 16-tap filter
banded the mask 0.52..1.0 along the texel grid.  The fix (F16.46, `shadowPlaneTap`, `shadowPlaneTapVisible` in `src/renderer/shadow_math.h`)
carries the receiver's depth along its own geometric-normal plane to the centre of the texel each tap reads (integer `read()`, no sampler
rounding) and keeps only a rounding bias (`biasWorld / depthRange`).  `shadow_filter` clamps its weighted mean to the range of its samples
(the one-ulp 1 - 2^-11 step of the fast-maths division, WP EXCL's patch).  `--debug-csm-plane off` restores the F15 tap (the negative control).

### CPU: doctests and the judge's own tests (row 2)

Step CSM.d1: the five doctests `F16.46 *` of `phosphor_tests` (receiver-plane gradient equals the finite difference of the projected depth for
every sun and tilt; a lit tilted plane never self-shadows while the F15 constant-depth rule does, in bands; an occluder blocks from the depth
bias plus the normal bias up; the cosine clamp; the launch option).  Step CSM.d2: `tools/test_f16_csm_check.py`, the judge on synthetic captures
(banded floor fails, an RT-like floor passes, a one-ulp step fails, the guard band, edge runs, the contact mass window).

### Judge under API + shader validation (row 22, GPU, no timing)

Step CSM.j1: `tools/f16_csm_check.py run --binary {BIN} --out {STEP} --control plane-ignored`.  Seven captures through `tools/run_checked.py`
with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, `--no-pipeline-archive --pipeline-sync`, `tools/f16_collect.py --only metal` per run (0
unmatched messages), then the gates: BANDS (ghost room, frame 63, HDR, two floor patches: detrended row-mean RMS and the smallest CSM / RT
ratio, RT is the reference), LIT-EXACT (`lit-shadow-opaque`, 8192 maps, frame 127, shadow signal: every channel of every pixel whose 13 x 13
RT neighbourhood is exactly 1.0 reads exactly 1.0), EDGES (leak / over-dark runs on the ghost floor and the lit scene against the F15 rule's,
and the ghost sphere's contact shadow mass against RT).  The same four CSM captures with `--debug-csm-plane off` are the negative control:
BANDS, LIT-EXACT and the contact mass must FAIL there (`CONTROL plane-ignored-* FAILS`).  Measured numbers: `.scratch/f16/closure-a7/reports/CSM.md`.
