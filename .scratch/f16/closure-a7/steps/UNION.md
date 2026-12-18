# UNION: union-change rigs of the BLEND gate (closure attempt 7, R7's open union-change gap)

Procedure text of the steps in `UNION.json`.  Every step runs `.scratch/f16/closure-a7/union-rigs.sh BINARY OUTDIR RIG` inside the GPU
lock the battery holds (`{LOCK}`); the script runs a warm pass and then the judged engine run of the rig, one process after the other, and
judges the run with `.scratch/f16/closure-a7/union_rig_verdict.py` (stdlib): first `r7_rig_verdict.py`'s hold judge (the delta made, held,
applied once, no skipped draw, measured fallbackDraws 0, no overflow-skip miss, hold or fallback in the three owners), then the union
evidence -- the end-of-run line `UNION-GATE moving-syncs M | waited W | control C` (M >= 1: a held delta moved the pipeline feature
union), the per-sync line `UNION-GATE frame P: target T current U owners ready|waiting|unwaited` with `ready` at the applied frame of the
`ROUTE-HOLD` line, and no fallback use at or after the edit frame (report `pipelines.lastFallbackFrame`).  Last line
`UNION-RIG <rig> GREEN`, `UNION-RIG <rig> FAILS-AS-REQUIRED` (a control failed as it must) or `UNION-RIG <rig> RED`; exit 0 only for
the first two.  Evidence and design: `reports/UNION.md`.

The rig preset is `r7-rigs.sh`'s lit hold preset (procedural bench 2, visibility + mesh, RT shadows, ReSTIR, DDGI, `--transmission auto`,
toggle every 30 updates, 200 frames, warm-up 20, `--debug-gpu-scene 10`) with forced meshlet overflow (`--debug-meshlets 1
--debug-meshlets-corrupt count`, the overflow-skip owners in play).  The control `--debug-transparency-corrupt union-unwaited` (value 23)
turns off the engine half of WP UNION: nothing prewarms the target union's pipelines, the gate does not wait for them and no owner serves its
last final pipeline (PipelineCache::Options::featureLastFinal false).  SceneStore's half (44e091e4) stays active, so the control is not the
state before WP UNION (review round 1, R7); its evidence is the CPU hold fuzz.

Decision D1 (as R7).  The thirteen shader-validated rigs (sheen-new, tt-new and their -d3 / -control / -owner-delay /
-owner-delay-control; trans-new and its -owner-delay / -owner-delay-control) are called as
`MTL_SHADER_VALIDATION=1 zsh .scratch/f16/closure-a7/union-rigs.sh {BIN} {STEP} RIG --no-pipeline-archive` and declare `"async": true`
with a one-line `async_why`: the gate is exercised only by pipelines that become final late, which `--pipeline-sync` would hide; they
judge counts, frames and owner states, never an image, and no 46c entry compares an image of theirs.  The two shrink rigs run under API
validation WITH the pipeline archive (the load's pipelines are archive hits, so no all-lobes reference exists and the shrunk frames show
what a smaller union binds); they run no shader-validated renderer, so they carry neither declaration (check-manifest refuses `async` on
such a step).  Both run without `--pipeline-sync`, like R7's API rigs.  The script refuses a mismatch (exit 3, `UNION-RIG REFUSED`), and
its run() refuses any launch under shader validation without `--no-pipeline-archive`.

(U1) union sheen-new: route-toggle/hold=sheen-new, the pane blended with SHEEN and no carrier, so the held delta grows the pipeline union.
The apply waits for every union-keyed owner of the target union; GREEN with the owners ready at the applied frame and no fallback use at
or after the edit.

(U2) union sheen-new-d3: (U1) with `--debug-pipeline-delay 3` (held frames >= 3, the delay acted).

(U3) union sheen-new-control: (U1) under union-unwaited.  Must bind a fallback at or after the edit (WP R7 measured 7 fallback draws at
delay 0, 13 at delay 3, and overflow-skip misses in the visibility and DI owners) and print `UNION-GATE ... control 1`.

(U4) union tt-new: route-toggle/hold=tt-new, tt's slab edit without its carrier: the slab's library material gains transmission and
per-slot texture transforms, the texture-transform marker new to the union.  As (U1).

(U5) union tt-new-d3: (U4) with `--debug-pipeline-delay 3`.

(U6) union tt-new-control: (U4) under union-unwaited; as (U3).

(U7) union shrink: sheen's layout; the edit first removes the unused carrier's SHEEN (an opaque library edit, never held: the union
shrinks at once), then sheen's held pane edit, whose release grows the union back.  GREEN: the shrunk frames bind a final superset
(the feature pipelines' last final pipeline, the transparent lit pair's cached final pair), never the union-0 base and never a skipped
transparent draw; the held release waits for the grown union's owners.

(U8) union shrink-control: (U7) under union-unwaited; must bind a fallback at or after the edit.

(U9) union sheen-new-owner-delay: (U1) with `--debug-pipeline-delay 12 --debug-pipeline-delay-scope union`: the pipelines keyed by the
feature union (a material-feature, texture-transform or vertex-colour constant) that are not BLEND forms publish 12 frame drains late,
the BLEND forms at once, so the owners' term of the gate alone holds the apply.  GREEN also needs `PIPELINE-DELAY-SCOPE union`, the
owners' term waited W >= 12 syncs (`UNION-GATE ... waited W`), the applied frame >= the edit frame + 12 and the owners ready at it.

(U10) union sheen-new-owner-delay-control: (U9) under union-unwaited; must bind measured fallback draws (report fallbackDraws > 0) at or
after the edit and print `UNION-GATE ... control 1` and `PIPELINE-DELAY-SCOPE union`.

(U11) union tt-new-owner-delay: (U4) with the owner delay of (U9); as (U9).

(U12) union tt-new-owner-delay-control: (U11) under union-unwaited; as (U10).

(U13) union trans-new: (review round 2, D2) route-toggle/hold=trans-new, a layout without any blended or transmissive material (the slab
and the sphere opaque and featureless, the pane without transmission, no route-hold-volume or route-hold-glass); trans's edit makes the
slab's library material blended glass with transmission, so TRANSMISSION and the first blended casters are new to the union and the
owners' term covers the transmission-dependent kernels (shadow_temporal, shadow_sun_rt).  As (U1).

(U14) union trans-new-owner-delay: (U13) with the owner delay of (U9); the union scope also delays the awaited pipelines without a feature
constant (shadow_temporal, shadow_sun_rt, subsurface_walk_glass and the texture-transform raster forms chosen by function).  As (U9), and
the judge's TRANSMISSION 3: the end-of-run line `UNION-GATE transmission-waits N | kernels 0xM` with N >= 1 and M carrying both
kernels, each kernel in the per-sync `| transmission-waiting 0xW` mask on an episode sync before the apply, W 0 at the applied frame, and
the debug delay's `PIPELINE-DELAY held 'shadow_temporal'` / `'shadow_sun_rt'` lines (the waits come from the delay, not a slow compile).
(U11) cannot show these waits: tt-new's union holds TRANSMISSION from the load (the pane, route-hold-volume), so both kernels serve the
current union and are final before its edit (its judge prints the count, 0).

(U15) union trans-new-owner-delay-control: (U14) under union-unwaited; as (U10).

(U16) union never-sheen-new: (review round 3, L1) `--transparency off` on (U1)'s path without the forced overflow (API validation, with
the pipeline archive): no Transparency module, so BLEND never arrives (SceneStore::setBlendNeverArrives: the bit stripped for the run,
ticket 06) and route-toggle/hold=sheen-new's non-BLEND part applies on the edit frame.  GREEN (union_never_verdict.py KIND never, ADDED
0x4): one `ROUTE-HOLD sheen-new add-frame A applied-frame A held-observed 0` line, `ROUTE-HOLD sheen-new union-at-edit 0xE
union-at-apply 0xU` with U = E | SHEEN, no ROUTE-HOLD FAIL, the report's transparency not effective (reason "off"),
blended_instances_last 0 and held_blend_materials_last > 0 (the stripped BLEND), the opaque-blend warning once, no `SceneStore holds`
error, no validation line, EXIT 0.  On ba7c1ccc (and on the round-2 binary 0a92459c) the edit stays held for the whole run (ROUTE-HOLD
FAIL ... still held): RED.

(U17) union never-own: (U16) with route-toggle/hold=own (an own blended record; ADDED 0: its lobes are in the union).

(U18) union never-fwd-sheen-new: (U16) on the legacy forward path (`--render-path forward`, no `--post`, `--lighting-denoise off
--legacy-environment` as tools/f16_forward_path_check.py): the transparency reason is "forward path".

(U19) union flex-csm: (review round 3, LIT) `--shadows csm` without RT, `--debug-flexible-pipelines`, route-toggle/hold=sheen: the
BLEND gate's pipeline terms (both halves) read PipelineCache::gateReady -- final, failed or usable under fallbackOnly -- so the CSM
transmittance pipelines, flexible for the whole run there, no longer hold the coverage-map term closed.  GREEN (KIND lit): one add/apply
line with P >= A, no ROUTE-HOLD FAIL, the transparency effective, TRANSPARENCY-GATE applies 1, no `Transparent draw skipped`, no
validation line, EXIT 0.  On ba7c1ccc / 0a92459c the edit stays held (the gate's coverage-map term never true): RED.
