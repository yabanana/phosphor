# WP MARK: marker steps of closure attempt 7 (stem a7m)

Markers are in `tools/f16_battery/markers.json` (branches `f16-battery/<name>`, local, never pushed). Every marker f16-run keeps
`--no-pipeline-archive` (a marker tree's archive lacks later pipelines, battery attempt 4). The superseded entries are listed at the end
for BAT. Verification of every step on the device (2026-12-06, two GPU-lock sessions): `.scratch/f16/closure-a7/reports/MARK.md`.

Rig-era markers (`-rig`): the steps on `at-27b1-f3-rig`, `ctl-27b-f3-rig`, `pre-28-f3-rig` and `ctl-29-f3-rig` run ras-foreground keys
with the final tools and compare against row 18, whose ras-foreground slab is 2.0 wide since the battery attempt-4 rig fix `69d23b36`
(testbench only). Each `-rig` marker is its base marker plus `git cherry-pick -x 69d23b36` (patch-id equal, files
`src/testbench/transparency_validation.h` and its test). On the base markers the 1.6-wide slab fails ras-foreground's RAS-1 precondition
(silhouette 340 is not below 1 % of the 33286-pixel mask). Every differing pfm of the base-marker runs was a ras-foreground key. The base
branches stay unchanged (CTRL regenerates its patches from `pre-28-f3` / `pre-29-f3`).

## Orchestrator procedure

### D4: the pre-F3 marker class, retargeted to F3 hand-ports

Attempt 6 ran these identity steps on plain markers older than F3 (`ed4654e8`), whose engine cannot create the lit indexed transparency
pipelines: the runs failed (exit 6 / 2, "Transparency lit rt indexed failed") or differed for that reason (16.c2: 34 px). Each marker
below is the plain marker plus F3 hand-ported (`git cherry-pick -x ed4654e8`, conflicts resolved minimally; the engine delta against the
marker is F3's change, reduced only by code absent at that commit: textures 7 / 8 and the files of later tickets).

16 R13: `lit-grid-alpha1` on `pre-16-f3` (16.md:1556-1558, :1346-1351). The key runs on `pre-16-f3` (a7m.16c1) and on `at-16-f3` (a7m.16at,
16's merge edb2499a + F3), the build pair of procedure (2). Step a7m.16c2 judges R13 on these two fixed marker binaries, not on row 18,
because attempt 7's transparency fixes may legitimately change the final capture. It is an attributed, hash-pinned EXCEPTION
(orchestrator decision 4, D2 precedent), not an identity. GI-off lit-grid-alpha1 differs on 34 pixels, one channel each, every
difference exactly 1 fp16 ULP (max abs 2^-9, max rel 9.6e-4). The step pins both capture hashes (ddea69b1, 5c7ba98c), the counts,
max abs, the one-ULP count and the sha256 of the pixel list `MARK-r13-pixels.txt`. Attribution on the device: a LOCAL, never-committed
at-16-f3 variant with `gi` compile-time false and pre-16's `shadeSurface(..., false, float3(0.0f), ...)` arguments in the four lit
modules renders the pre-16-f3 capture byte for byte, with the same 34-pixel set against at-16-f3. The cause is therefore fast-maths
code generation around the runtime select. F3 plays no part (attempt 6's plain pre-16 capture is byte-identical to pre-16-f3's).
Negative controls: at-16-f3 against itself, the swapped arms and an altered pin all fail the step.

17 (3): `lit-grid`, `oit-planes-4`, `oit-quads`, `oit-backdrop` on `pre-17-f3`; `lit-grid-alpha1`, `oit-planes-4` and `oit-quads`
cmp-identical to row 18's (17.md:1606-1608; boxes 17.d2 and the attempt-6 steps 18.17.d1-d4).

19 (3): the 09b OIT keys, 13b's OVF-1 rigs and 14a / 14b's LIT-1 keys on `pre-19-f3` (plain and under `--variant overflow`), form P
against row 18's attempt folder (19.md:1540-1541; attempt-6 steps 18.19.c3, c3-cmp, c4, c4-cmp).

26 (8) memory: `ras-thin-rough@load-raster` on `pre-26-f3` (26.md:1210-1213; its graph.heap_bytes is recorded by hand; step 18.26.i2).

25b:107: gate 25B-RED on `pre-26-f3`, the marker's own runner and keys (no `tools/f16_keys/26.py`, 25b's keys pending): every gated key
fails and every negative control fails its gate, exit 0 (25b.md:612-615, :669-677; step 18.25b.25B-RED).

26c (a): TransmissionTest under `--transmission raster` on `pre-26c-f3`, the control of 26c.c1 (26c.md:961-962); then
`transparency.covered_pixels_last` of 26c.c1 is smaller than the control's (the measurable half of manual 26c.c4; its image half stays
manual) (box 17.26c.c4).

27 (4): class (c1) and (b) keys on `pre-27-f3`, form P (27.md:856-859; 18.27.g3 / g4).

27b (4): classes (c1), (c2a) and (b) on `pre-27b-f3`, form P (27b.md:1245-1249; 18.27b.h3 / h4).

27c (3) / (5): 27b1's rigs on `at-27b1-f3-rig`, form P (27c.md:528-531; 18.27c.g1 / g2).

27c (4) / (5): the rigs present at c8844988 on `pre-27c-f3`, form P (27c.md:532-536; 18.27c.h1 / h2).

28: the 25b / 27a1 / 27b1 model keys and class (b) on `pre-28-f3-rig`, form P (28.md:1205-1206; 18.28.i3 / i4).

29 (4) class (b) on `pre-29-f3`, form P (29.md:1206-1207; 18.29.g3 / g4).

### Red first (the check fails before the change)

27:116 red first: `ras-volume-slab@model` on `ctl-27-f3`, the CONTROL binary of 27.md:829-850 procedure (2) (27a1's merge f757cd4a
with the whole engine of `pre-27-f3`; the replaced delta is exactly 27's seven engine files): 27a1's 27A1-RAS control, RED (exit 1)
with its jq proof (no "missing" reason, routing ok, 2 routed instances, RAS-1 failed; the double-sided twin differs). `ras-absorption`
on the same binary is recorded either way (the ticket: absorption needs no code). CTRL.27-e1 is the final-tree control of the same check.

27b:129 red first: `ras-foreground@model` and `ras-offscreen@fallback` on `ctl-27b-f3-rig` (27b1's merge 686e5d27 with the whole engine of
`pre-27b-f3`; 27c, merged between 27b and 27b1, is replaced too, so the engine is exactly pre-27b's): 27b1's 27B1-RAS control. Both keys
fail with routing ok and no missing / precondition reason (27b.md:1225-1242). The controls that model the pre-27b engine,
`no-foreground-test` and `edge-clamp`, do NOT fail the gate: the engine renders exactly the sample 27b fixes. So the runner exits 3
(BLOCKED_NON_DISCRIMINATING_FIXTURE) by design, and the step pins that. CTRL.27b-f1's final-tree control measures the same RAS-1 mean and p99.

29 (2): the red proof on `ctl-29-f3-rig` (29a1's merge 00a25207 + F3 with 29's seven sampling files restored from `pre-29-f3`, 29.md:1188-1199):
29a1's 29A1-RAS6 control. `ras-dispersion@model` fails RAS-6, and its `single-ior` control does not fail it, because the pre-29 engine
renders the single-ior image. The runner exits 3 by design. CTRL.29-e1 covers the same fixture on the final tree with the same mean and p99,
and its verdict is the one to keep if the two disagree (manual 29.e1; listed here because the marker is MARK's).

33a:113: `--expect red` on `pre-33b` with its own runner (cwd marker: 33a's keys are pending there, `ACTIVATES = []` until 33b):
`particles-image-sparse`, `particles-image-dense`, `particles-budget@count` all fail (no particle drawn before 33b) and the controls fail
too, exit 0 (33a.md:777-778).

44b:41: `cachebefore@csm` with `--before-binary` from `pre-f15-cache` (e84f4577, the first parent of 857ef81c, + the F16-B0
CMakePresets.json, build plumbing only): `tools/f15_glass_receiver_check.py --run --only cache`, cache@csm within 5 % on {BIN} and the
pre-fix arm fails its gate (44b.md:235-238, :366).

### Earlier-capture comparisons

10:81: every OIT key of `tools/f16_keys/04.py` on `pre-10` and on `at-10` (10.md:806-809 procedure (1): planes 1-4, 6, 8, occluded,
quads and its two orders, absorbers and its two orders, the seven `oit-planes-4` orders, `/dup=1`): every pfm of the at-10 run
cmp-identical to the pre-10 run's (0 ULP against 09b's captures).

11:94: the OIT keys whose rig ties everywhere on `pre-11` and on 11's merge (11.md:1270-1272: planes 1-4, 6, 8, occluded, the seven
`oit-planes-4` orders, `/dup=1`, `oit-backdrop`); 11's merge 7a165041 is the existing marker `pre-13b`, reused: every pfm cmp-identical.

35a:146: `particles-image-sparse`, `-dense`, `particles-budget@count` on `pre-35a` (0dcadc5c: 33b and 33b1 merged), form P against
row 18's final captures (35a.md:2077-2080).

29:95: every `ras-*` capture and `ras-dispersion/dispersion=0` on `ctl-29-f3-rig`, form P against row 18's final captures (29.md:1207-1208
class (c), manual 29.g5; CTRL.29-g5 runs the same identity on its final-tree control). Key set: the @model keys, `ras-thin-overlap`, `ras-volume-slab/double-sided=1`, `ras-absorption` (+ `/clear=1`),
`ras-foreground@emitter`, `ras-offscreen@fallback`, `ras-liquid-flat-bed` (+ `/hint=0`), the @rt twins, the six raster @load supports, with
their needs. Not in the set: variant twins (`@overflow`, `@apple9`, `@async`, `@transients`, `@mirrored`), report-only keys (`@fog`,
`@atmosphere`, `@transparency-off`), the RT / probes transport keys, the physics references and the declared residuals.

29:99 cost: `ras-budget-pane/thickness=0.05` with dispersion 0, the CONTROL binary (arm a, A/A twin aa) against {BIN} (arm b) through
`tools/f16_band.py`, p50, scene file `.scratch/f16/closure-a7/steps/MARK-ras-budget-pane-scene-args.txt` (the key's capture command with
the cost conventions of `tools/f16_costs.py`: 256 frames after 384, offscreen, serial GPU timing); and, reported, `/dispersion=1` against
`ras-budget-pane/bg=1` on {BIN}. TIMING: run by the orchestrator on a quiet machine, never by MARK (CTRL owns manual 29.h1 / 29.h2: one
of the two is kept).

### Superseded by these steps (for BAT)

16.c1 / c2, 17.d1-d4, 19.c3 / c3-cmp / c4 / c4-cmp, 26.i2, the gates-map entry 25B-RED of 25b.json (marker pre-26 -> pre-26-f3),
26c.c3 (26c.c4 keeps its image half), 27.g3 / g4, 27b.h3 / h4, 27c.g1 / g2 / h1 / h2, 28.i3 / i4, 29.g3 / g4, 10.b1, 11.b1, 35a.c2,
29.g5 (CTRL), 29.h1 / h2 (CTRL). The plain markers pre-16, pre-19, pre-26, pre-26c, pre-27, pre-27b, pre-27c, pre-28, pre-29 and
at-27b1 are then used by no step (check-manifest flags an unused marker): BAT removes them or keeps a step on them. pre-17 stays (STEPS'
a7s.17-pre17-fog), as do pre-09b and pre-13b. Markers added for STEPS: at-13b (599bcffd) and pre-09b-fix (pre-09b + ee95ed08 + 948abeb1).
