# PAR5: procedure text of the step fragments `PAR5.json` (tickets 35a / 35b, closure round attempt 7)

Boxes closed: 35a:130 (PAR-5 lighting gate), 35a:147 (lit dump), 35a:149 (furnace pre-check), 35a:154 (two runs, fallbackDraws,
validation), 35b:164 (two runs of `particles-fog` / `particles-soft`).  Box 35a:146 (0 ULP against 33b's captures) is MARK's
(earlier-capture marker), not here.  The rows.json exclusions of `particles-lit-sun` / `particles-lit-gi` (row 18, "the owner's
calibration item") are removed on `closure/a7-par5`; the merge (bat2) gives the six gated keys one judging entry, 35a.p5k1: its
`supersedes` items exclude them from 18.1's selector (rows.json row 18, the reason names the step).

Why PAR-5 was void (attempts 4-6) and what changed: gate (b) of decision 12 voids a gate whose region of interest keeps less than 90 % of
the covered pixels.  The ticket's sun sheet (24 discs of 0.4 m, radii 39-53 px, on a 4 x 2 m sheet seen obliquely) loses 11.4 % to the
1-pixel rims alone (kept 0.8861 on every variant) and 12152 more pixels to the two particles within 0.05 m of the shadow edge with RT
(kept 0.7229); the furnace sheet (half extent z = 0) puts all 12 particles at one view depth, one depth slice, so every overlap is a depth
tie (43747 of 86280 px, kept 0.4699).  A fixture defect, not an engine or a key defect: (a) met on every variant (mean 1.4e-8 to 3.2e-8 on
the sun, 4.6e-4 / 1.25e-3 in the furnace), (b) mean 1.6e-4 to 3.3e-4 on the kept pixels.  Re-fixture (decision 12: a fixture is redesigned,
never the threshold; brief 35a1:485-489: "re-fixture of ticket 35a's sheet, never an ROI, band or threshold change"): the sun sheet
rate 12 -> 6 /s (the first 12 births of seed 51, positions unchanged), the furnace half extent (0.9, 0.45, 0) -> (0.9, 0.45, 0.3) (x, y of
every birth unchanged).  The clip `particles-lit-sun/clip=1` keeps 12 /s.

### PAR-5 gate (35a:130)

Step 35a.p5roi, before the device keys: the PAR-5 fixtures' region-of-interest precondition on the CPU.  `tools/f16_particles_reference.py
fixture-roi --cli {B}/particle_resim_cli` re-simulates both lit rigs with the engine's CPU re-simulator, renders the reference's ROI masks
(rims, depth-tie band, shadow-edge exclusion) under the ticket's cameras for every judged variant (sun with a ray, sun without (`@rt-off`),
sun with the atmosphere's sun direction, furnace) and exits 1 when one keeps less than `roi_min_fraction` or the sun sheet with a ray reads
no judged shadowed or no judged lit particle.  Expected: `FIXTURE-ROI PASS` (kept 0.938 / 0.938 / 0.938 / 0.945).  On the attempt-6 binary
it exits 1 with exactly the device's kept fractions (0.7229 / 0.8861 / 0.8861 / 0.4699): the precondition is now caught before the GPU.

Step 35a.p5k1: PAR-5 on the re-fixtured sheets: the six gated keys `particles-lit-sun`, `particles-lit-gi`, `particles-lit-sun@apple9`,
`particles-lit-gi@apple9`, `particles-lit-sun@rt-off`, `particles-lit-sun@atmosphere` in their own `f16_check --run --expect green`
invocation (gate (a) on the lit records, gate (b) on the composite, both must pass; the base keys run their control `lit-forced-unlit`,
which must fail both judges: f16_check exits 3 otherwise).  Expected exit 0.  18.1 does not judge these six keys (rows.json row-18
exclusions written by the merge from this step's `supersedes`): this step is their one judging entry.

PAR-5 under forced Apple9: the `@apple9` keys of 35a.p5k1 are that path (rigs `sun-apple9` / `gi-apple9` append `--force-family apple9`
and refuse a report whose `hardware.effective_capabilities` is not `apple9`); since closure/a7-par5 they also run the control
`lit-forced-unlit`, which must fail there as natively.  There is no `f16_check --family apple9` step: for script keys `run_script` passes
neither `--family` nor `--extra` to the backend, so such a run is the native rig in a folder named `@apple9` (device: effective
`apple10`), a tool finding reported to the orchestrator.

### Lit dump (35a:147) and furnace pre-check (35a:149)

Steps 35a.p5l1 / 35a.p5l2: the lit dump of the gated run, read by `lit-dump` (`tools/f16_particles_reference.py lit-dump <dump> --frame F
--light sun|gi`), CPU: `acceptance` empty (every record finite; shadowed sun records exactly the environment 0 with sunVisibility 0, lit
ones E/(4 pi) within 1e-6 relative; furnace records with sunVisibility 1), `inputs` empty (the dump's lighting words are the fixture's),
gate (a) met; the per-particle terms are printed under `records` (the furnace's "reported per particle").  For the furnace the same output
carries the pre-check: environment (0.5, 0.5, 0.5), sunIrradiance 0, `centres_inside` and `probes_outside_walls` true, `ok` true.

Step 35a.p5w: the furnace walls next to L.  `tools/f16_particles_reference.py furnace-walls` reads the `--particles off` hdr capture of the
gated furnace run and prints the mean / min / max linear luminance of each wall's inner face (x = -1.75 and +1.75, 0.05 m inside the face
edges) and its ratio to L = 0.5 (reported, not a gate; a field visibly away from L is a fixture or GI defect to diagnose first).

### Two runs, fallbackDraws, validation (35a:154)

Steps 35a.p5i1 / 35a.p5i2 (two runs: the repeat of the gated run, byte for byte): the backend's repeat run (`run-2`) of the sun and furnace
rigs against the first run: `engine.pfm`, `dump/lit-F.bin`, `dump/pool-F.bin`, `dump/order-F.bin` byte-identical.  Step 35a.p5f: the
report of each gated lit run has `pipelines.fallbackDraws` 0.

Steps 35a.p5v1 / 35a.p5v2, row 22: API + shader validation, archive off, `--pipeline-sync`, RT on (plan D1 lifts the RT ban): the sun and
furnace commands of the backend under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` with `--no-pipeline-archive`; expected `PASS:` from
`tools/run_checked.py` and `collected: nothing` from `tools/f16_collect.py --only metal`.  `archive_check`, `hitch_check` and the
`pipelines script` test are rows 6 and 2 (35a.e6 / 35a.e7; the re-fixture changes no pipeline).

### Two runs of `particles-fog` and `particles-soft` (35b:164)

Steps 35b.p5m1 / 35b.p5m2: two runs of `particles-fog` and `particles-soft` (two independent `f16_check --run --expect green`
invocations, controls included); steps 35b.p5m3 / 35b.p5m4 compare each key's `engine.pfm`, pool and order dumps between them byte for
byte; step 35b.p5m5: `pipelines.fallbackDraws` 0 in both reports.  The validation half of the box is 35b.f1 / 35b.f2 (row 22, shader
validation, archive off); `archive_check` / `hitch_check` / `pipelines script` are 35b.i1 / 35b.i2.
