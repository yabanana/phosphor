# F16 implementation tickets — index and dependency graph

One file per ticket (`NN-name.md`, model in `TEMPLATE.md`). "Blocked by" lists only real dependencies (directive N17), each with its
reason in the ticket's own Blocked-by line; this index copies those lines (round 1 corrected, 2026-11-19). Split tickets keep a
one-line pointer file where the lane left one (31, 33, 35) and are listed by their parts. Ticket 21 is OUT of F16.

## Foundations and method

| # | title | roadmap | blocked by |
|---|---|---|---|
| 01 | Sponza D2 band tool, quiet gate, F16 and forced-Apple9 baselines (01a tools, 01b baselines) | method | — |
| 02 | Frozen GPU layouts, flags and function-constant budget | F16.1–4 | 01 |
| 03 | Options, report schema 13, capture-signal ids and support-table entries | F16.1–4 | 01, 02 |
| 04 | Transparency validation bench, `f16_check` runner (red) and `f16_clip_check` tool | F16.1 | 01, 03, 06 |
| 05 | Independent blending-array reference | F16.1 | 01, 04 |

## F16.1 — on-tile OIT

| # | title | blocked by |
|---|---|---|
| 06 | Blend mode end to end (description, loader, GPU flag, scene count) | 01, 02, 03 |
| 07 | Explicit imageblocks in the graph, executor and pipeline cache, with the capacity predicate | 01, 02, 03 |
| 08 | Transparent candidate list inside "Meshlet candidates" | 01, 02, 03, 04, 06 |
| 09a | Transparency pass core: pass and composite | 01, 03, 04, 07, 08 |
| 09b | Transparency pass core: unlit draws, stages `transparency_mesh` / `transparency_vs` (OIT-1, OIT-2) | 01, 03, 04, 05, 08, 09a |
| 10 | Blending-array overflow: merge, mark, counter, report (OIT-3, OIT-4, OIT-5) | 01, 03, 04, 05, 09b |
| 11 | Back-to-front instance ordering of transparent candidates (timebox) | 01, 02, 03, 04, 08, 10 |
| 12 | Partial render: the 4 M transparent-triangle cap | 01, 02, 03, 04, 05, 07, 09b, 11 |
| 13b | Indexed overflow: transparent indexed draw (OVF-1) | 02, 08, 09b, 11, 12 |
| 13a | Indexed overflow: opaque overflow passes skip blended instances | 01, 02, 03, 04, 08, 11, 12 |
| 14a | Lit blended surfaces: fragment and argument table (LIT-1) | 01, 02, 03, 04, 09b, 13b |
| 14b | Lit blended surfaces: variants and features | 01, 04, 09b, 13b, 14a |
| 15a | Sun visibility on transparent fragments, ray (LIT-2) | 01, 03, 04, 13b, 14a, 44c (lit OVF-1 gate) |
| 15b | Sun visibility on transparent fragments, CSM | 01, 03, 04, 14a, 44c (lit OVF-1 gate) |
| 16 | DDGI irradiance on transparent fragments (LIT-3) | 01, 03, 04, 14a, 44c (lit OVF-1 gate) |
| 17 | Fog on transparent fragments (FOG-1, FOG-2) | 01, 03, 04, 05, 14a, 44c (lit OVF-1 gate) |
| 18a | Ray and light-list rules of blended instances (SHD-1, SHD-3) | 01, 03, 04, 06, 08, 09a, 09b |
| 18b | CSM rules of blended casters (SHD-2) | 01, 03, 06, 08, 09b, 18a |
| 19 | One transparent draw stream: culling off, back faces, mirrored, double-sided | 01, 03, 04, 05, 09b, 11, 13b, 14a |
| 20a | Reactive-mask rules | 01, 02, 03, 04, 09a, 09b |
| 20b | Blended-pane clips and the F8.7 suite | 01, 03, 04, 09a, 14a, 20a |
| 21 | ~~MetalFX denoised overlay route~~ — OUT of F16 (owner B3, 2026-11-19); the declared exclusion is implemented by 03 and 20a/20b | — |
| 22 | Runtime activation and absence (hitch, graph key, zero cost) | 01, 03, 04, 06, 08, 09a, 09b, 11, 13b |

The tickets 15a, 15b, 16 and 17 name "44 (D07)" in their own lines: the D07 fix is ticket 44c.

## F16.2 — glass and liquids

| # | title | blocked by |
|---|---|---|
| 23 | Opaque colour pyramid pass | 01, 02, 03, 04 |
| 23b | Opaque depth copy pass (single owner; consumers 27b, 28, 34, 35b) | 01, 02, 03, 04 |
| 24 | Transmission routing and the raster-transport draw path | 01, 04, 06, 08, 09a, 09b, 13b, 23 |
| 25 | Raster-transport reference (pyramid twin and declared model) | 04, 23 |
| 25b | Raster-transport rigs and runner keys, reference noise check | 01, 04, 24, 25 |
| 26 | Raster transport, thin-walled (RAS-1, RAS-2) | 01, 04, 09b, 14a, 14b, 24, 25, 25b |
| 27 | Raster transport, volume: exit point with instance scale, absorption (RAS-1, RAS-3) | 01, 04, 09b, 13b, 26 |
| 27b | Raster transport: foreground test and off-screen fallback (RAS-5) | 01, 04, 22, 23b, 27 |
| 28 | Liquids: scene-depth thickness (RAS-4) | 01, 04, 06, 23b, 27, 27b |
| 29 | Dispersion on the raster transport (owner C3: in) | 01, 02, 04, 27, 27b, 28 |

## F16.3 — particles

| # | title | blocked by |
|---|---|---|
| 30 | Emitter component, emitter table and CPU particle re-simulator (PAR-2) | 02 |
| 31a | Particle pool kernels: update, stable compaction, spawn, drops (pointer file 31) | 01, 02, 03, 04, 30 |
| 31b | Particle readback check (PAR-1) | 01, 03, 04, 30, 31a |
| 32 | Particle depth ordering | 01, 04, 30, 31a, 31b |
| 33a | Particle image reference and fixtures (pointer file 33) | 01, 04, 12, 31a, 31b, 32 |
| 33b | Particle raster with mesh shaders into the Transparency pass (PAR-4, PAR-4b) | 01, 03, 04, 07, 09a, 09b, 12, 31a, 32, 33a |
| 34 | Depth collision (PAR-3) | 01, 02, 03, 04, 23b, 31a, 31b |
| 35a | Particle lighting (PAR-5) (pointer file 35) | 01, 02, 04, 16, 31a, 31b, 33a, 33b |
| 35b | Particle fog and soft fade | 01, 04, 17, 23b, 33a, 33b, 35a |

## F16.4 — decals

| # | title | blocked by |
|---|---|---|
| 36 | Decal component, decal table and portable projection maths | 02 |
| 37 | Decal tile mask pass (and the budget rig `cost-decals`) | 01, 02, 03, 04, 36 |
| 38a | Guide capture signals (`--capture-linear-signal guide-*`, `resolve-normal`) | 01, 03, 04 |
| 38b1 | Decal application in the base-module resolve and the guides kernel: constant decals (DEC-1, DEC-2, DEC-3) | 01, 02, 03, 04, 37, 38a |
| 38b2 | Decal application: exact-module copies, material-binning classes, targeted archive update | 01, 04, 38b1 |
| 38c | Decal application in the indexed-overflow fragments and DI receivers (DEC-6 constant), runtime activation | 01, 03, 04, 22, 38a, 38b1, 38b2, 44c |
| 39 | Textured decals with analytic gradients (DEC-5, DEC-6 textured) | 01, 02, 03, 04, 38b1, 38c |
| 40 | Decal normals by surface gradients, and emission (DEC-4, DEC-6 normals) | 01, 03, 04, 38b1, 38c, 39 |
| 41 | Decals attached to instances ("Decal rows" pass) and overlap order | 01, 04, 36, 37, 38b1, 38c |
| 42 | Decal temporal probe (early, timebox, fallback fixed by K2) | 04, 38b1 (N4; 01 transitive) |

## Corpus, inherited defects, cost, closure

| # | title | blocked by |
|---|---|---|
| 43 | Khronos corpus with transparency (four BLEND models) and the transport matrix | 01, 10, 11, 14a, 14b, 15a, 15b, 16, 17, 18a, 18b, 19, 24, 26, 27, 27b, 44a, 44c |
| 44a | Inherited defect D01: CSM vs RT on transmissive alpha-masked casters (owner J2: in) | 01, 18b |
| 44b | Inherited defects D02, D03 (declarations and comments) | 01, 44a |
| 44c | Inherited defect D07: indexed-overflow lit fragments get the declared environment and sun radius | 01 |
| 45 | Costs: every row of decision 13 (incl. opaque depth copy), D2 band, archive, memory | 01, 03, 04, 23b, 37, 43 and every ticket that changes engine code or shaders (06–20b, 22–24, 26–29, 30–35b, 36–42, 44a–44c) |
| 46 | Phase closure: residue audit, final battery, handoff | every ticket above except 21 |

## Graph checks

- Acyclic (checked by a topological sort over the table above). The former cycle 20 ↔ 42 is gone: ticket 04 owns
  `tools/f16_clip_check.py` (N4); 42 and 20b only add their groups.
- Every ticket that captures or measures through the bench, the runner or the base references lists 01 and 04 (N17), except where
  its own line states why not (36: no GPU; 42: 01 transitive through 38b1; 43, 44a, 44c: their own runners, no bench rig).

## Critical path

01 → 02 → 03 → 06 → 04 → 08 → 09a → 09b → 10 → 11 → 12 → 13 → 14a → 14b → 26 → 27 → 27b → 28 → 29 → 45 → 46 (21 tickets,
longest path of the table above). Parallel lanes once 04 lands: {05, 07, 23, 23b, 30, 36, 38a, 44c}; once 09b lands: {10, 18a,
20a, 22, 24}; once 14a lands: {14b, 15a, 15b, 16, 17, 19, 20b}; particles 30 → 31a → 31b → 32 → 33a → 33b → 35a → 35b (34 after
31b and 23b); decals 36 → 37 → 38b1 → {38b2, 42} → 38c → {39 → 40, 41}; defects 18a → 18b → 44a → 44b, and 44c early.
