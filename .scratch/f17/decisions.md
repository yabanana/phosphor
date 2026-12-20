# F17 — decision register

One `## Dnn — title` per decision. Status is `proposed` (a default exists, evidence still to collect), `resolved` (decided by cited
evidence), or `owner` (owner-level: a recommended option and a default apply until the owner answers; collected by ticket P08).
The consumers of each decision are listed in the generated `index.md`; changing a decision reopens exactly those tickets.
Every entry was written on 2026-12-02 against the tree of `phase/f16` at 92fe164f, before the F16 merge.

Facts the decisions rest on (verified in the code on 2026-12-02):

- F1. Post exists only on the visibility path: any post option turns it on (`src/core/launch_options.cpp`, `out.visibility = true`).
- F2. Today's chain is `Histogram clear` → `Luminance histogram` → `Exposure` → `Temporal reconstruction` → `Display tone map`
  (`src/platform/metal/post_processor.cpp`, `PostProcessor::addToGraph`), inserted by one call in `src/app/engine.cpp`.
  Fog, transparency and particles are composited into the linear HDR before it; only the UI overlay and the capture come after.
- F3. `Display tone map` is a fullscreen triangle into the drawable (`post_fs` in `shaders/post.metal`): exposure multiply,
  optional contrast-adaptive sharpening, tone curve `postMap` (ACES fit, AgX fit, extended Reinhard, EDR roll-off).
- F4. The scene HDR is RGBA16Float, or RGBA32Float whenever a physical lighting option is on; it is not pre-exposed.
- F5. `PostProcessor` refuses the temporal scaler together with Float32 physical lighting (constructor: "standard temporal ABI is
  RGBA16"). Lit scenes are reconstructed by the native resample or by the MetalFX denoised scaler.
- F6. `Motion pixels` is RG16Float, current → previous, in input pixels, +Y down, without jitter (`shaders/temporal_motion.h`).
  Sky pixels are written with motion 0. Transparent surfaces and particles write neither depth nor motion.
- F7. Depth is reverse-Z with an infinite far plane and holds opaque geometry only, also after the transparency composite.
- F8. There is no lens model anywhere: the vertical field of view is one constant; no focal length, aperture, focus distance,
  shutter or sensor size.
- F9. The graph key is initialised positionally; the F16 pass-name table and the report schema number are pinned by unit tests.
- F10. No bloom, depth of field, motion blur, LUT, grain, vignette or chromatic aberration exists in product code. The synthetic
  graph scenarios (`src/rendergraph/scenario.cpp`) already use pass names such as "Bloom down N", "DoF CoC" and "Motion blur".

## D01 — Where the F17 effects run in the frame
Status: proposed. Default: all F17 effects run after reconstruction, on the reconstructed HDR at output resolution, and before
`Display tone map`. One position serves native, temporal and denoised reconstruction alike (F5: the denoised scaler consumes
noisy radiance and sharp guides, so nothing can blur its input). Depth and motion stay at render resolution and are read through
one declared mapping (ticket 03). Alternative kept as a candidate: depth of field before reconstruction at render resolution,
measured by spike S5 only if the budget of D16 fails. Evidence to collect: research note on published orders (P03).
Amended 2026-12-13 (open item F7): under the temporal scaler the circle of confusion is read from a jittered depth. The
de-jittered lookup of ticket 25 is the baseline; what it leaves (a per-frame change of the radius at depth edges) is the declared
limit A2, with gate DOF-7 measuring accuracy only. Spike S5 also measures that flicker; a history of the radius or depth of
field before reconstruction become candidates only if S5 shows a visible defect.
Amended 2026-12-17 (research P03, `research/depth-of-field.md` D26): UE4 runs depth of field before temporal AA "for exactly
1:1 matching scene color and depth" and stabilises its own result ([R125] slide 14). F17 keeps the default after
reconstruction for its own reason: the denoised scaler consumes noisy radiance and sharp guides, so nothing may blur its input,
and one position serves the three reconstructions. The 1:1 matching is what the de-jittered lookup of ticket 25 restores; the
residual radius flicker stays the declared limit A2, measured by spike S5 against the "before reconstruction" variant.

## D02 — Order inside the chain
Status: proposed. Default: depth of field → motion blur → bloom → display kernel. Inside the display kernel: chromatic
aberration (a resample of the input) → vignette → exposure → look LUT → tone curve → existing sharpening unchanged in its
current place → grain → output encode. Rule behind it: what happens in the lens acts on scene-referred radiance before exposure;
what happens in the sensor or film acts after it. With every F17 effect off no pass is added and `post_fs` runs exactly today's
code path.
Amended 2026-12-17 (research, depth-of-field.md D29): [R124] p. 8 prefers depth of field after motion blur ("fewer visible
edges in blurred regions"). The default order stays depth of field → motion blur (motion blur then also smears the bokeh, as in
UE4); the alternative order is a question for the grilling (P04), not a change.

## D03 — Exposure metering is not changed by F17
Status: resolved (F2). The histogram keeps reading the signal it reads today. No F17 effect feeds the meter, so turning an effect
on or off never changes the exposure state, and gates can compare effect on / off at equal exposure.

## D04 — Bloom formulation
Status: proposed. Default: no threshold. Down chain with a normalised 13-tap filter, up chain with a normalised 3×3 tent, a fixed
number of levels down to a minimum size, the composite `mix(scene, bloom, strength)` so the total energy is unchanged for an
interior impulse. No firefly weighting in the baseline, because it is non-linear and breaks the energy identity; it becomes a
measured candidate only if the flicker gate fails. Lens dirt is a separate additive term scaled by a texture, off by default and
excluded from the energy gate. Evidence to collect: explicit weights from the sources (P03 step 1).
Amended 2026-12-13 (open item B10): the up chain adds the levels with equal weights, so the bloom image is the mean of the L
up-sampled levels (weight 1/L each); P03 checks this against the sources before freezing. Lens dirt: the texture is stretched to
the output (UV = pixel / size), an 8-bit file is decoded from sRGB to linear, and the term added to the composite is
`dirt(uv) · bloom · dirtIntensity`.
Amended 2026-12-17 (research, bloom.md): the weights of the 13-tap down filter ({1/8 ×5, 1/16 ×4, 1/32 ×4}) and of the
3×3 tent (/16) are confirmed by [R122]/[R134]; every firefly weighting loses impulse energy (factor 4/(4 + 3L)), which keeps it
out of the baseline. No source combines levels with equal weights 1/L; the energy identity holds with it, so it stays as a
declared design choice. HDRP crops the dirt texture to keep its aspect; F17 now does the same (cover-fit: the texture is
scaled uniformly to cover the output and centred, the excess cropped).

## D05 — Bloom at the image border
Status: proposed. Default: samples outside the image read zero, so bloom never invents energy: the gate is "energy with bloom ≤
energy without, equal for an impulse farther from the border than the largest footprint". Alternative: clamp to edge (brighter
borders, energy gain). The visual trade-off is recorded with captures before freezing.
Amended 2026-12-17 (research): no source pads with zero; HDRP clamps to the edge. Zero padding stays the F17 default because
the bloom gates measure energy, and clamping adds energy at the border; this is a declared departure from [R134].

## D06 — Lens model and circle of confusion
Status: proposed. Default: the vertical field of view stays the master camera parameter. New settings: sensor height `h`
(default 0.024 m), f-number `N`, focus distance `s` (m, from the camera position along the view axis), blade count and rotation.
Focal length `f = h / (2 tan(fovY / 2))`. Aperture diameter `A = f / N`. Signed circle of confusion diameter on the sensor for
a point at view distance `z`: `c(z) = A · f · (z − s) / (z · (s − f))`, negative in front of the focus plane, positive behind
it, with the limit `c(∞) = A · f / (s − f)`. In pixels of a target of height `H`: `c_px = c · H / h`. View distance from the
reverse-Z depth `d` with near plane `n`: `z = n / d` for `d > 0`, infinity for `d = 0`. A declared maximum radius clamps
`|c_px| / 2`.

## D07 — Depth-of-field algorithm
Status: proposed. Default: half-resolution gather with separate near and far layers, scatter-as-gather weights, a bounded number
of samples on rings shaped by the aperture, dilation of the near field by a tile maximum of the near circle of confusion, and a
depth-aware full-resolution composite. It works on scene-referred HDR without clamping highlights. Sample counts and the
half-resolution choice are fixed by spike S3. Evidence to collect: P03 step 2.
Amended 2026-12-13 (open item F6): the prefilter writes a mip chain of the half-resolution colour and the gather reads the
level that matches its sample spacing; without it a defocused point becomes separate taps.

## D08 — Transparent surfaces and particles under depth of field and motion blur
Status: owner, answered 2026-12-18 (delegated to the planner; see "Decided" below; the tickets no longer carry `needs: owner`). Recommended and default: they are blurred with the depth and motion of the opaque surface behind them (F6, F7),
recorded as a declared approximation in the support table, with one fixture that measures the error. Alternative: export a front
depth and a front motion from the transparency resolve, which changes F16 contracts and is tracked as a candidate ticket, not as
baseline.
Decided 2026-12-18 (the owner delegated the owner-level decisions to the planner on 2026-12-18: "prendi tu le decisioni migliori possibili"): default accepted. Reasons: the alternative changes F16 contracts (the transparency resolve) for a case the phase
measures anyway (DOF-6 and MBL-8 measure a pane against a declared approximation); particles stay declared and unmeasured; the
front depth/motion export stays a candidate ticket, listed in the hand-off (ticket 96, item 6).

## D09 — Motion-blur algorithm
Status: proposed. Default: tile maximum and neighbour maximum of the blur vector, then a depth-aware reconstruction filter with
a bounded number of samples along the dominant direction, deterministic per-pixel jitter from the frame index, and a declared
maximum blur radius equal to the tile size. The shutter interval is centred on the frame time. No blur when the history is
invalid, on a camera cut, on the first frame or when the frame time is zero. Evidence to collect: P03 step 3.
Amended 2026-12-13 (open items M10, M14): the blur vector is `shutterFraction · motion` in output pixels, clamped in length to
the maximum radius; samples span the vector centred on the pixel. The tile size equals the maximum radius (conservative: half
of it would cover a centred vector; spike S7 measures that variant before any change). The filter weights and the constants
0.05 and 0.5 px of ticket 32 are a proposal that P03 checks against the sources.
Amended 2026-12-17 (research, motion-blur.md, contradictions 1–4): F17 follows the sources. The maximum radius `R`
(`--motion-blur-max-radius`, output pixels) is the HALF-spread: the whole blur vector is clamped to length `2R`, and every
half-spread below 0.5 px is raised to 0.5 px instead of zeroed ([R123], [R124]). The tile size equals `R` ([R122], [R123]).
The reconstruction weights are those of [R122] slide 64, whose depth weights sum to 1; the relative soft depth 0.05, the
`closer` pair and the `min(…, 1)` clamp of the first draft of ticket 32 are removed, and every remaining constant names its
source. This supersedes the 2026-12-13 amendment on tile size; spike S7 measures only the cost of the tile passes.
Amended 2026-12-18 (motion-blur lane request 1): the depth scale of the soft depth comparison (1 per metre) and the sample
pattern of the reconstruction are declared design choices of F17 (no source fixes them for this engine); tickets 30 and 32
cite this amendment for both.

## D10 — Velocity that motion blur consumes
Status: proposed. Default: `Motion pixels` scaled from input pixels to output pixels and multiplied by the shutter fraction
(default 0.5, a 180° shutter). Sky pixels (depth 0, written with motion 0, F6) get their camera-rotation motion recomputed from
the unjittered current and previous view-projection matrices. The roadmap's "object and camera" are both in the one target; a
debug mode recomputes camera-only motion from depth so the gate can separate the two.
Amended 2026-12-13 (open item M6): there is no camera-only debug mode. Object motion and camera motion are separated by
fixtures (a scene with a static camera, a scene with static objects). The sky motion needs the frame's `GPUTemporalParams`
(conventions, rule R1).
Amended 2026-12-17: the default shutter fraction 0.5 is the 180° shutter of film cameras; no rendering source read sets a
default ([R134] defaults to 0). It stays as a declared design choice.

## D11 — Colour grading domain and the 3D LUT
Status: proposed. Default: the LUT is a scene-referred look applied after exposure and before the tone curve, so SDR and EDR
grade the same radiance and differ only in the tone curve. Working space: linear with sRGB primaries. Input shaping: `u =
(log2(x / 0.18) − e_min) / (e_max − e_min)` clamped to [0, 1], with `e_min` and `e_max` declared constants; negative components
are clamped to 0 before shaping. Size 33 per axis, RGBA16Float, loaded from a `.cube` file. Interpolation (hardware trilinear or
computed in the kernel) is decided by spike S1. Identity LUT must reproduce the input within the bound S1 measures.
Amended 2026-12-13 (open item G3): if spike S1 is inconclusive the lookup is computed in the kernel (eight texel reads and an
explicit trilinear blend), which is exact and the same on every family. The table size is read from the file (17, 33 or 65 per
axis); there is no size option.
Amended 2026-12-17 (research, colour-pipeline.md and tbdr-fusion.md): (1) the `.cube` specification [R126] says tables
are authored for tetrahedral interpolation and readers should use it: the default lookup is tetrahedral, computed in the kernel
(four texel reads), and the CPU reference uses the same; hardware trilinear filtering is only a candidate that spike S1
measures against it. (2) `log2` of 0 is undefined under the default fast math: the shaper clamps each component to
`[0.18 · 2^e_min, +∞)` before `log2`, so `u = 0` exactly at the floor and below it. (3) Table values are unconstrained
([R126] §5.7): the parser accepts values outside the domain; the domain bounds the input only.

## D12 — Grain, chromatic aberration, vignette
Status: proposed. Default: each is exactly the identity (0 px) at strength 0 and is absent from the kernel then. Chromatic
aberration: red and blue sampled at radially scaled coordinates about the image centre, green unscaled, bilinear, three taps.
Vignette: `cos⁴` of the off-axis angle from the field of view, blended by a strength, plus nothing else in the baseline. Grain:
additive after the tone curve, amplitude a function of display luminance, hash of pixel and frame index with a seed, off by
default and off in every numeric gate.
Amended 2026-12-13 (open item G4): named constants, proposed until P03 and P04 confirm them: `POST_CA_MAX_SCALE` = 0.01 (the
radial scale difference of red and blue at strength 1), `POST_GRAIN_MAX_AMPLITUDE` = 0.25 (display-referred, at strength 1),
grain amplitude parabolic in display luminance (zero at black and at white).
Amended 2026-12-17 (research, colour-pipeline.md C29, C33): grain follows [R134]: amplitude `L · (1 − r · sqrt(L))` of the
display luminance `L`, with `r = 0.8` (the source default; peak 0.231 at strength 1); the unsourced parabola and 0.25 are
dropped. The chromatic-aberration scale 0.01 and the linear radial model have no source for a value: they stay as declared look
parameters (strength 1 = 1 % radial difference of red and blue), the cubic and tangential terms of [R137] out of scope.

## D13 — Explicit chain and fused chain
Status: proposed. Default: the maths of every operator lives in headers shared by C++ and MSL. The explicit chain (one pass per
operator, intermediates inspectable) is built first and stays as the reference and debug path under `--post-chain explicit`.
The fused kernel calls the same functions and becomes the default only if an end-to-end measurement shows a benefit, with the
equivalence tolerance fixed before measuring (rule O1, roadmap F17.5). Both paths exist at the tip, so every gate runs there.

## D14 — Options, defaults, activation
Status: owner, answered 2026-12-18 (delegated to the planner; see "Decided" below; the tickets no longer carry `needs: owner`). Recommended and default: every F17 effect is off by default; each has its own option and implies `--post`. With
all of them off no F17 pass exists, the image equals the frozen baseline (0 px) and the cost is 0 ms. The report schema goes
from 13 to 14 with one `post` object. All options, report fields, pass names and GPU layouts of the phase are frozen at once by
the contract tickets before any feature ticket starts.
Decided 2026-12-18 (the owner delegated the owner-level decisions to the planner on 2026-12-18: "prendi tu le decisioni migliori possibili"): default accepted. Reasons: off by default keeps the frozen baseline exact (0 px, 0 ms) and makes the identity gates
possible; one frozen contract before the feature tickets is the F16 lesson (no closed set reopened mid-phase).

## D15 — References
Status: proposed. Default: two tiers. Tier A: synthetic inputs (impulse, step edge, focus chart with analytic depth, bars with
constant motion) injected in place of the scene signals, with analytic or numpy references: they test the filters exactly. Tier
B: accumulation ground truth on real scenes, averaging in linear HDR many frames rendered through sampled lens positions (depth
of field) or sampled times inside the shutter interval (motion blur), validated itself against an analytic case (a defocused
point is a disc of the diameter D06 predicts; a point in constant motion is a segment of the length D10 predicts).

## D16 — Budget and acceptance on the available device
Status: owner, answered 2026-12-18 (delegated to the planner; see "Decided" below; the tickets no longer carry `needs: owner`). Recommended and default: the roadmap exit "whole post within 2 ms on T0 including MetalFX" stays as the T0 target
and is `EXTERNAL_VALIDATION_PENDING`. Development acceptance on the M5 Max: the post chain plus reconstruction within 2.0 ms at
the T2 preset 1440p→4K, the roadmap's own T2 line for "Post + MetalFX", measured at saturated clocks in a quiet window, three
repetitions, native and forced Apple9 reported separately and never presented as T0 measurements.
Decided 2026-12-18 (the owner delegated the owner-level decisions to the planner on 2026-12-18: "prendi tu le decisioni migliori possibili"; revised the same day after the check `reviews/minor-pass-check.md`, M1–M3): default accepted for the gate CST-1, with the per-effect split as a rule computed from a measurement:
1. CST-1 (ticket 93) judges rows (a) and (b) of D17 against 2.0 ms, as above; the number is not lowered.
2. `R` is the part of the CST-1 sum that is not F17: `budget_ms` under the budget-pass rule of ticket 93b (the same members
   and required members: the `Post ` and `MetalFX ` passes, `Histogram clear`, `Luminance histogram`, `Exposure`,
   `Temporal reconstruction`, `Display tone map`, `Denoised roughness channel`), on a run with no F17 effect, where
   `Post pre-exposure` does not exist (D14). Spike S8 of ticket P09 measures it on rows `temporal` and `denoised` of
   ticket 03c; `R` is the larger of the two row medians. Why it matters: the temporal scaler alone measured 1.60 ms at
   1920 × 1080 output on this device (`docs/perf-log.md`, 2026-10-04), and its cost grows with the output size.
3. The F17 budget is `E = max(2.0 − R, 0.8)` ms, split into five slices (a declared design choice, ranked by the work per
   output pixel: depth of field has seven kernels and a ring gather, motion blur four kernels and a 12-sample gather, the
   bloom a six-level chain mostly below full resolution, the display operators three per-pixel operations): bloom `0.22·E`
   (BLM-4, ticket 16b); depth of field `0.32·E` for the row 2160 and `0.3 × 0.32·E` for the row 1080 (DOF-8, ticket 29b;
   0.3 = 1/4 × 1.2, the pixel ratio and 20 % for the fixed per-pass cost); motion blur `0.22·E` (MBL-9, ticket 38b);
   display operators `0.14·E` (GRD-6, ticket 49c); and a reserve `0.10·E` for the F17 costs no effect gate measures, the
   `Post pre-exposure` unit and the grain inside `Display tone map`, judged only inside CST-1
   (`python3 -I -c "print(0.22+0.32+0.22+0.14+0.10)"` → `1.0`).
4. When `R > 1.2` ms the slices still use `E = 0.8` ms and CST-1 is expected red: the reconstruction alone leaves less
   than 0.8 ms. The phase then reports CST-1 as partial with `R` as the measured cause and an OPT candidate on the
   reconstruction (render scale, scaler choice) in `docs/opt-log.md`. When `R ≤ 1.2` ms and CST-1 is red with every effect
   gate green, the reserve was exceeded: the CST-1 table names the `Post pre-exposure` and `Display tone map` times as the
   cause. Either case is reported, never waived (a failed check is not a hardware exemption).
5. After spikes S2, S3 and S7 a slice may move from one effect to another when its spike measures one above its slice and
   the other below, the sum staying `E`; each move is a dated line here.

## D17 — Which reconstruction the budget includes
Status: proposed, accepted 2026-12-18 (see "Decided" below). Default: two measured rows, because of F5: (a) the temporal scaler on a preset without Float32 physical
lighting, (b) the denoised scaler on the lit preset. The native resample is a third row for reference. Each row is reported;
D16 applies to (a) and (b).
Amended 2026-12-13 (harness request R-12): row (b) is the lit preset as the product runs it. The engine's F13 policy may
resolve `--lighting-denoise metalfx` to its custom Float32 path; the row is measured without any diagnostic flag, the report
states which reconstruction ran, and the row is named after it. D16 applies to what actually ran.
Decided 2026-12-18 (the owner delegated the owner-level decisions to the planner on 2026-12-18: "prendi tu le decisioni migliori possibili"): the amended default is accepted: row (a) the temporal scaler on the preset without Float32 physical lighting, row
(b) the lit preset as the product runs it (named after the reconstruction the report states), the native resample recorded for
reference; D16 applies to what actually ran.

## D18 — Value range and formats of the F17 intermediates
Status: proposed. Default: F17 intermediates are RGBA16Float. Because the Float32 scene HDR (F4) may hold values beyond the
half-float range, the first F17 pass multiplies by the exposure (pre-exposure), the effects work on pre-exposed radiance, and the
display kernel then skips its own exposure multiply. All F17 filters are linear, so the scalar commutes. Evidence to collect
before freezing: the value range of existing linear captures (CPU only), and spike S6 for packed formats.
Amended 2026-12-13 (open items E18, G7): the realisation is the pass `Post pre-exposure` plus a 1×1 "unit exposure" texture
holding 1.0 that `Display tone map` multiplies by when the chain ran; `post_fs` keeps its exposure multiply and its sharpening
unchanged, so the values entering the sharpening are the exposed values of today. The pre-exposure write clamps each component
to [0, 65504] and writes 0 for a NaN; both are proposals until the value-range study of this decision is done.

## D19 — Device smoke run when a ticket is merged
Status: owner, answered 2026-12-18 (delegated to the planner; see "Decided" below; the tickets no longer carry `needs: owner`). Recommended and default: when an integration ticket is merged the orchestrator runs one short device smoke
(the feature on for a few frames under API validation, exit code and log checked; seconds, one GPU process, under the GPU lock)
and regenerates the pipeline script in the same run. Everything else stays at the final battery, as the owner decided for F16
on 2026-11-25. Reason: the one engine defect the F16 battery found was a pipeline Metal refused to build, visible in seconds on
the day of the merge. Alternative: no device run before the battery; the method still applies, the risk is the F16 one.
Decided 2026-12-18 (the owner delegated the owner-level decisions to the planner on 2026-12-18: "prendi tu le decisioni migliori possibili"): default accepted. Reasons: the one engine defect the F16 battery found (a pipeline Metal refused) shows in seconds
on the day of the merge; one short smoke per integration ticket under the GPU lock costs seconds and keeps every other
verification at the final battery, as the owner decided for F16 on 2026-11-25.

## D20 — Named scenes and the cost of the accumulation references
Status: proposed (2026-12-13, open items F2, M1, M11). Default: tier-B references use the scenes of one validation bench
selected by `--post-scene` (conventions, rule R5), and every reference is one accumulated capture made by the engine
(`--capture-linear-accumulate`), never a set of sub-frames on disk. A 1920×1080 linear capture is 1920 · 1080 · 12 = 24883200
bytes, so a reference key costs about 25 MB whatever its sub-frame count; the battery's disk need is summed from the tickets
before it starts (ticket 95). Alternative: sub-frames on disk averaged by a tool (gigabytes per key; rejected).

## D21 — The F13/F14 corpus leaves the F17 identity baseline and gates
Status: owner, answered 2026-12-20 (option B). Fact: `tools/f16_corpus_freeze.sh` reads by default the reference clips
`<main checkout>/build/f13-reference-clips-20261110` (`--clips`) and `<main checkout>/build/f15-reference-clips-ms`
(`--clips-ms`), header of the script. Both were deleted in the disk cleanup of 2026-12-18 at the owner's request:
`["rg", "-n", "reference-clips", "<main checkout>/.claude/cleanup-2026-12-18.txt"]` prints one line for each of the two
folders, and neither exists under `<main checkout>/build/` on 2026-12-20. Without them command 3.3 of ticket 01 cannot
run, so there is no F13/F14 baseline to compare a tip with.
Options: A, regenerate the clips (many hours of renders, and the result is a set of new references, not the frozen ones the
F13/F14 closure was judged against) — rejected; B, drop the corpus from F17 and record the gap — chosen.
Decided 2026-12-20 (owner, option B):
1. Ticket 01 does not run command 3.3: `build/f17-baseline/` holds no `f13-corpus` folder and no `f13-corpus.log`; the
   precondition on the clips and the disk term of the transient linear captures go with it (amendment of ticket 01).
2. Gate CHN-4b of ticket 90 is removed, with the leg `f13` of `tools/f17_tip_check.py` (ticket 90b) and the `f13 transient`
   disk term of `tools/f17_battery.py check` (ticket 95b). The id CHN-4b is not reused.
3. The gap is open, not waived: ticket 90 lists CHN-4b as "not run, D21" in its record and ticket 96 carries it into the
   open section of the hand-off.
Cost of the gap. Identity with the chain off stays covered by `tools/visual_check.sh` (the eight benches) and the five
`tools/f16_exact.sh` cases, native and forced Apple9 (CHN-1, CHN-4a), the forced-Apple9 run of the six F15 scenarios and the
glTF models (CHN-4c), `tools/f15_check.py` (CHN-4d) and the `tools/f16_check.py` partitions native and forced Apple9
(CHN-4e, CHN-4f). No longer covered: the F13/F14 lighting corpus with its fixed oracle — the per-region metrics of the
lit captures against the frozen F13/F14 and MS-aware clips, the volume oracle, the cross-check and the repeatability the
checker computes. A change of the lighting path with every F17 option off is then caught only as far as those other
captures exercise it. The risk is bounded by D01 and D14 (every F17 effect runs after reconstruction and is off by
default), not removed.
Reopening: when an F17 ticket changes code that runs before reconstruction (lighting, denoising, the scene HDR), option A
is reopened before that ticket is merged: the clips are regenerated as new references, the corpus is frozen on the F16
merge commit and on the tip with the same clips, and CHN-4b comes back with ticket 90b's leg; that is a dated line here.
