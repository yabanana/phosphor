# F16 targeted pipeline-archive harvest: prep plan (read-only research, 2026-12-02)

Worktree: `/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16`. HEAD 48ae8dad, with link order O1 committed in 4791cad2
(`cmake/App.cmake`).

Basis: D3 REVISED, option (a) (`.scratch/f16/decisions/2026-12-02-delegated-owner-decisions.md:35-62`). The constant-28 pipelines join
the targeted harvest, like the constant-29 ones.

Nothing in this plan was run. Every count and minute below is an estimate, except the "now" baselines measured on the committed script
(read-only jq / python):
- Script: 2663 pipelines (1664 compute + 251 mesh + 654 render + 94 tile), 812 library and 2016 specialised function descriptors, one
  library.
- No exact duplicate inside any array.
- 233 distinct library function names. None of the 31 F16 prep names is present.
- No specialised function carries constant 28 or 29.
- `material_class_archive.py check` passes: 53 archived MATERIAL_FEATURES values against a budget of 64, 333 duplicate identities.

Procedure template (F15): normalise, then `filter_pipeline_harvest.py --constant N [--function F]... --skip-present`, then
`merge_pipeline_harvests.py`, then `jq -S`. Sources: `tools/filter_pipeline_harvest.py:1-15`, `.scratch/f16/issues/38b2-*.md:165-180`.
**Never use `tools/harvest_pipelines.sh`.** It is a full re-harvest: it overwrites the script and drops every F15 targeted entry.

---------------------------------------------------------------------------------------------------------------------------------------

## 1. The prep checks (`script_functions` entries of the manifest drafts)

The battery's 0.3 prep check is a plain substring test: `name in text` over `shaders/pipelines.mtl4-json`
(`tools/f16_battery.py:3184-3200`). With W10-R5 answered, an unmet owner prep FAILs at row 0.3 unless `--allow-open-prep` is given
(46a4.md:255-259). Section 3 checks exact names, which is stricter.

| # | draft:line | entry | functions (all must be in the script) | owner / class | source procedure (brief:line) |
|---|---|---|---|---|---|
| P1 | 46a3.md:290-291 | 08.f | meshlet_tcand_count, meshlet_tcand_scan, meshlet_tcand_write | owner W10-R5, c28 | 08.md:933-937 (oit-quads, `--constant 28`, +3, test assertion); 08.md:555 (requested whatever `--debug-meshlets` says) |
| P2 | 46a4.md:459-460 | 23.e2 | opaque_pyramid_level0, opaque_pyramid_reduce, capture_linear_hdr_level | owner W10-R5 | 23.md:701-706 and item 15 at 23.md:501-515 (F LV(3); `--constant 28 --function` x3) |
| P3 | 46a4.md:463 | 23b.c5 | opaque_depth_copy | owner W10-R5 | 23b.md:320-322 (R9), 23b.md:384-386 (`--function opaque_depth_copy`) |
| P4 | 46a5.md:377-378 | 31a.c2 | particle_update, particle_compact_scan, particle_compact_write, particle_spawn | owner W10-R5 | 31a.md:488-493 (particles-pool, `--constant 28 --function` x4, test assertion) |
| P5 | 46a5.md:389-391 | 32.d2 | particle_order_clear, particle_order_keys, particle_order_count, particle_order_scan, particle_order_write | owner W10-R5 | 32.md:631-632 (a `--particle-sort on` capture, test assertion) |
| P6 | 46a5.md:410-411 | 33b.f2 | particle_mesh, particle_fs, particle_draw_args | owner W10-R5 | 33b.md:1937-1938 (`--function` x3, +2) |
| P7 | 46a5.md:418-419 | 34.g2 | particle_update_depth | owner W10-R5 | 34.md:642-643 (particles-bounce, test assertion) |
| P8 | 46a5.md:439-440 | 35a.f2 | particle_light | owner W10-R5 | 35a.md:2085-2086 (`--function particle_light`); 35a.md:1845-1848 R27 (particle_light_rt is never archived) |
| P9 | 46a5.md:475 | 37.f1 | decal_rects, decal_tile_mask | c29, no owner | 37.md:579-580 (R16), 37.md:686-689 (mask-64, `--constant 29 --function` x2, +2, test assertion) |
| P10 | 46a5.md:503-505 | 38b2.c1 | phx_decal::visibility_resolve, phx_decal::visibility_lit_resolve, phx_decal::material_lighting_guides, phx_exact_decal::visibility_resolve, phx_exact_decal::visibility_lit_resolve | c29 | 38b2.md:760-775; ticket `.scratch/f16/issues/38b2-decal-application-exact-module-classes-archive.md:165-177` (six runs, `--constant 29`) |
| P11 | 46a5.md:517-518 | 38c.b1 | phx_decal::forward_surface_vs, phx_decal::forward_surface_vs_vc | c29 | 38c.md:771-774 (decal-footprint-unlit U, decal-footprint R, decal-footprint-vc R, decal-features-restir R; `--constant 29`) |
| P12 | 46a5.md:560 | 41.c1 | decal_rows_resolve | c29 | 41.md:816, 41.md:955-957 (decal-attached, `--constant 29 --function decal_rows_resolve`, +1) |

**Owner W10-R5 coverage entries.** These have no `script_functions` step; D3(a) wants their constant-28 pipelines archived.
- 46a3: 09a.e, 09b1.i, 11.f, 13a.f, 13b.f
- 46a4: 14a.f1, 14b.d15, 15b.j, 22b.c1, 24.f1, 26.h
- 46a5: 27.j, 27b.k, 31a.c1, 32.d1, 33b.f1, 34.g1, 35a.f1

The 46a6 range (27b1, 27c, 28, 28a1, 29, 29a1, 29b) is not drafted yet. 28.md:1216 and 29.md:979-981 (R15) add no new kind of
descriptor; they ask for a re-harvest after 29.

**Briefs that explicitly add nothing:**
- 16.md:1358 (R16), 17.md:1399 (R14), 19.md:1339 (R4)
- 26.md:935-938 (R13), 27.md:650-653 (R12), 27b.md:982-984 (R18)
- 35b.md:44 and :1446
- 38b1.md:863 and :868

---------------------------------------------------------------------------------------------------------------------------------------

## 2. Harvest runs (ordered)

### 2.0 Preconditions (CPU, before the first GPU run)

1. **Rebuild the harvest binary.** The phase worktree has no `build/release`. `build/f16-reference/phosphor` is dated 24 Nov, older than
   HEAD, although its metallib and archive are from 2 Dec 10:34 (O1). Rebuild at HEAD:
   `F16_BUILD_ALLOW_ANY_PRESET=1 tools/f16_build.sh f16-reference -j 4`. This is the heavy lock at weight 1 and about 8 min of CPU for
   the archive, which is in the default target: `PHOSPHOR_BUILD_PIPELINE_ARCHIVE=ON` in `build/f16-reference/CMakeCache.txt:480`.
2. **Link `build/release`.** `[[ -e build/release ]] || ln -s f16-reference build/release`. Battery step A5 1.5 makes the same link in
   the battery root. The argv below use `build/release/phosphor` as the briefs do.
3. **Set up the run directories and the lock wrapper.**
   - `H=build/f16-harvest/prep; mkdir -p $H/raw $H/norm $H/kept $H/logs`
   - `cp shaders/pipelines.mtl4-json $H/pipelines.before.mtl4-json`
   - `LOCK="python3 -I tools/heavy_lock.py run --weight 2 --holder harvest:<run> --"` (the battery's `{LOCK}`, f16_battery.py:552).
   - The 38b2 ticket wrote `python3 tools/gpu_lock.py`. Use the weight-2 heavy lock so that `gpu_process_watch` does not record the run
     as an offender. Restart the watch first if it is not running (memory note W11-R2).
4. **Environment.**
   - Leave `MTL_SHADER_VALIDATION` unset. Metal rejects archive lookups under it. The API layer (`MTL_DEBUG_LAYER=1`, main.cpp:17) is
     fine.
   - No `PHOSPHOR_DIAGNOSTIC_*`.
   - Keep the display on (`caffeinate -d` around the block).
   - Run one GPU process at a time, with `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.

### 2.1 Rules shared by every run

- **Flags every run keeps or avoids.**
  - Keep `--pipeline-sync` and `--upscaler native`. MetalFX would add external libraries, and `.libraries|length` must be 1.
  - Keep `--transparency on` on the procedural bench.
  - No capture or report tails unless the pipeline is the capture's own (P2).
  - No `--debug-oit-burst`. It is debug only: 12.md:582, :1350, :1541.
  - No `--debug-*-corrupt`, except the meshlet overflow `--debug-meshlets 1 --debug-meshlets-corrupt count` that 13a/13b ask for.
    Corrupt particle names exist only with `--debug-particles-corrupt` (particle_passes.cpp:232-237).
  - No `--debug-material-module exact-all`, no `--debug-transmission-route`, no `--debug-transparency-indexed`.
  - No `--force-family`.
- **What the harvest records.** `--harvest-pipelines RAW` turns the archive off (engine.cpp:515) and requests every forward variant
  (engine.cpp:482-485), which is why a run takes about 1 min. It writes RAW after `waitAllFinal`, even on exit 1 (engine.cpp:709-712).
  The app prints `EXIT <code>` last. A shell status that differs means a signal: discard that RAW.
- **Normalise every RAW:**
  `jq -S '.libraries |= map(.path = "@PHOSPHOR_METALLIB@")' $H/raw/X.json > $H/norm/X.json && [[ $(jq '.libraries|length' $H/norm/X.json) == 1 ]]`
- **Filter:** `python3 -I tools/filter_pipeline_harvest.py $H/norm/X.json <FILTER> --skip-present shaders/pipelines.mtl4-json --output $H/kept/X.json`
  - `--constant` is required (:107). `--function` matches library descriptors by exact name (:71-73). A pipeline is kept when any stage
    matches.
  - Functions that read no constant are recorded unspecialised (09a R12). They need `--function`.
  - Checked in source:
    - The 09a trio (`shaders/transparency.metal`), every particle kernel, decals.metal, opaque_pyramid, opaque_depth_copy and
      linear_capture_level read no function constant. Neither does `meshlet_tcand_scan`: see `shaders/meshlet_transparent.metal:156-214`.
    - `meshlet_tcand_count/write` and `transparent_order_sort/prefix/write` read 28 (meshlet_transparent.metal:55, 71, 232;
      meshlet_transparent_order.metal:70, 111, 206).
- **Drop linked descriptors.** Apply this to every run with `--rt on` (15a.md:1843-1848 R10, 15a.md:2097-2098, 35a R27; linked
  pipelines are never looked up, pipeline_cache.cpp:567-579). Drop each non-compute pipeline, and each new compute pipeline, that
  contains a key matching `link`. Then re-run the same filter command WITHOUT `--skip-present` on the result, which prunes the orphaned
  function descriptors such as `rt_alpha_lite` (filter :86-99). Script, called `nolink.py` below:
  ```
  python3 -I - $H/kept/X.json $H/kept/X.nolink.json <<'EOF'
  import json, sys
  d = json.load(open(sys.argv[1]))
  def linked(x):
      if isinstance(x, dict): return any('link' in k or linked(v) for k, v in x.items())
      if isinstance(x, list): return any(linked(v) for v in x)
      return False
  print({k: sum(map(linked, v)) for k, v in d['pipeline_descriptors'].items()})
  d['pipeline_descriptors'] = {k: [p for p in v if not linked(p)] for k, v in d['pipeline_descriptors'].items()}
  json.dump(d, open(sys.argv[2], 'w'), indent=2, sort_keys=True)
  EOF
  ```
  Before trusting it, look at H2's RAW and confirm which key the serializer gives a linked render/mesh pipeline (open question Q7).
- **Base argv.** BASE is `tools/f16_check.py:336-366 capture_command`, without the capture tail:
  ```
  BASE="build/release/phosphor --scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt off --shadows off
        --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720
        --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on"
  OVF="--debug-meshlets 1 --debug-meshlets-corrupt count"     # f16_check OVERFLOW_ARGS; such a run exits 1 by design
  ```
  `f16_check.replace_options` semantics apply. When a run below lists `--rt/--shadows/--lighting/--frames`, they REPLACE the BASE
  values; they are not appended twice.

### 2.2 Required runs (satisfy P1-P12): 11 runs

**Block T: transparency.**

**H1. `oit-planes-4`, forced overflow.** Expect exit 1.
- Argv:
  ```
  $LOCK $BASE --material-scenario oit-planes-4 $OVF --harvest-pipelines $H/raw/h1.json
  ```
- Scene definition: tools/f16_keys/04.py:42. Overflow variant per 13a.md:761-771 and 13b.md:1039-1042; `--debug-meshlets 1` per
  09a.md:641-650.
- Filter:
  `--constant 28 --function meshlet_tcand_scan --function transparency_clear_rows --function transparency_fullscreen_vs --function transparency_resolve_fs --function transparency_composite --function transparency_object --function transparency_mesh --function transparency_unlit_fs`
- Satisfies P1. It also covers 09a (trio and composite), 09b1 (unlit mesh), 11 (the three order kernels), 13a (unlit twins) and 13b
  (indexed `transparency_vs`).
- It merges 08's and 11's `oit-quads` runs. The six candidate and order kernels are requested together on any blended visibility scene,
  with no dependence on the checks (mesh_renderer_transparent.cpp:27-58), so oit-planes-4 yields the same bits-1 descriptors.
- Fallback: if any of the six kernels is missing from KEPT, add `H1b = $BASE --material-scenario oit-quads` with the same filter.

**H10. 23's F LV(3) run.** Pyramid and level capture; offscreen.
- Argv (23.md:501-515):
  ```
  $LOCK build/release/phosphor --scene procedural --bench 2 --material-scenario pyr-checker --render-path visibility --geometry-path mesh
     --rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native
     --resolution 1280x720 --frames 4 --warmup 0 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --debug-opaque-pyramid
     --capture-linear $H/logs/level3.pfm --capture-linear-frame 3 --capture-linear-signal opaque-pyramid --capture-linear-level 3
     --report $H/logs/report-level3.json --harvest-pipelines $H/raw/h10.json
  ```
- Filter: `--constant 28 --function opaque_pyramid_level0 --function opaque_pyramid_reduce --function capture_linear_hdr_level`
- Satisfies P2.
- `--debug-opaque-pyramid` is the debug request of the pyramid. The product request is a routed raster instance
  (engine_f16_glass.cpp:53), and it gives the same unspecialised descriptors.
- `capture_linear_hdr_level` exists only for the level capture (linear_capture.cpp:56-64). It is test-capture only, archived because 23
  asks for it.

**Block P: particles.**

**H11. One merged particle run.** It covers P3-P8: collision, lit emitter, sort on by default (launch_options.h:613), particle draw.
- Argv:
  ```
  $LOCK $BASE --material-scenario particles-budget/collide=1/lit=1 --frames 32 --particle-capacity 65536 --particle-sort on
     --lighting-seed 1 --harvest-pipelines $H/raw/h11.json
  ```
- Filter: `--constant 28 --function particle_update --function particle_compact_scan --function particle_compact_write --function particle_spawn --function particle_order_clear --function particle_order_keys --function particle_order_count --function particle_order_scan --function particle_order_write --function particle_draw_args --function particle_mesh --function particle_fs --function particle_update_depth --function particle_light --function opaque_depth_copy`
- Why this rig requests each prep function:
  - Pool kernels at activation: particle_passes.cpp:234-237.
  - Order kernels when Sorted: :239-249.
  - `particle_update_depth` on a colliding scene: :612-614.
  - The opaque depth copy has a collision consumer: engine_f16_glass.cpp:44.
  - `particle_light` is requested on the first lit emitter (:531-541). With `--rt off` there is no `particle_light_rt` (linked, never
    archived: 35a R27).
  - `particle_mesh`/`particle_fs`: transparency_passes_particles.cpp:38.
  - The scenario parser accepts `collide=1` + `lit=1` together; it rejects only the bg combinations (src/testbench/particle_validation.cpp:91-93,
    106-108, 120-122).
- No brief has run this exact combination (Q4).
- Fallback, if KEPT misses any prep name or the run refuses the scenario: run the brief rigs, same filter, each with its own tokens.
  - **H11a** `$BASE --material-scenario particles-bounce --frames 64 --particle-capacity 4096 --particle-sort on`. This is 34's rig,
    tools/f16_particle_collision_check.py:106-128, without `--debug-particles*`. It covers P3, P4, P5, P6 and P7.
  - **H11b** `$BASE --material-scenario particles-lit-sun --rt off --shadows csm --lighting legacy --lighting-denoise custom --frames 32
    --particle-capacity 4096 --particle-sort on --lighting-seed 1`. This is 35a's `sun-rt-off` rig, tools/f16_particle_light_check.py:60-68,
    :126-131, without the dump, capture and report tail. It covers P8.

**Block D: decals.** `B38` and `U`/`R` are verbatim from the 38b2 ticket (`.scratch/f16/issues/38b2-*.md:165-168`):
```
B38="build/release/phosphor --scene procedural --bench 2 --render-path visibility --geometry-path mesh --resolution 1280x720 --frames 32
     --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync"
U="--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off"
R="--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off"
```
Filter for D1-D7: `--constant 29 --function decal_rects --function decal_tile_mask`. Then run `nolink.py` on the R runs. Then apply the
decal assertion of 3.2.

| run | argv (after `$LOCK`; each ends with `--harvest-pipelines $H/raw/<run>.json`) | satisfies |
|---|---|---|
| D1 | `$B38 --material-scenario decal-footprint-unlit $U` | P9 (rects/mask on any decal scene: decal_passes.cpp:88-110; merges 37's mask-64), P10, P11 (`forward_surface_vs`, 38c U) |
| D2 | `$B38 --material-scenario decal-footprint $R` | P10, P11 (38c R) |
| D3 | `$B38 --material-scenario decal-footprint $R --material-binning on` | P10 (38b2 binning) |
| D4 | `$B38 --material-scenario decal-footprint-unlit $U --material-binning on` | P10 |
| D5 | `$B38 --material-scenario decal-features-restir $R` | P10, 38c feature rig |
| D6 | `$B38 --material-scenario decal-features-unlit $U` | P10 |
| D7 | `$B38 --material-scenario decal-footprint-vc $R` | P11 (`forward_surface_vs_vc`; 38c.md:771-774) |
| D8 | `$B38 --material-scenario decal-attached $R`; filter `--constant 29 --function decal_rows_resolve --function decal_rects --function decal_tile_mask` | P12 (`decal_rows_resolve` at the first attached row; ticket 41 command at `.scratch/f16/issues/41-*.md:240-243`) |

D1-D6 must stay six separate runs. The 38b2 ticket calls them "the product runs of the table": unlit vs restir, binning vs generic,
features. Constant 29 takes only the product value 1. The debug bits 1<<8..1<<10 are "never archived or served in product runs"
(variants.def:52-80). The 39/40 control twins (29 = 257/513/1025) are never harvested (39.md:825, 40.md:822).

**Required total: 11 runs** (H1, H10, H11, D1-D8). With the H11 fallback it is 12, and 13 with H1b.

### 2.3 Coverage runs: D3(a) completeness, constant-28 pipelines of the W10-R5 coverage entries (recommended): 12 runs

Filter for all of them unless stated:
`--constant 28 --function meshlet_tcand_scan --function transparency_object --function transparency_mesh --function opaque_pyramid_level0 --function opaque_pyramid_reduce --function opaque_depth_copy`.
Run `nolink.py` after every `--rt on` run.

| run | argv (after `$LOCK $BASE`, replacing BASE values; `--harvest-pipelines $H/raw/<run>.json` last) | covers | note |
|---|---|---|---|
| H2 | `--material-scenario oit-planes-4/light=1 --rt on --shadows rt --lighting clustered $OVF` (13b.py:44) | 13a.f lit twins | Exit 1. The lit pair is the RT pair here: linked, dropped. |
| H3 | `--material-scenario lit-grid-alpha1 --lighting-seed 1 --specular-ms on --atmosphere off --fog off --clouds off` (14a LIT_EXTRA without capture/export, 14a.md:2287-2291) | 14a.f1 plain lit pair of its union | 14a says "at most 6". |
| H4 | `--scene build/f16-assets/14b/<vc-lit-blend-alpha1 folder>/plane.gltf --bench 4 --corpus-rig 0,0` + LIT_EXTRA minus capture (no `--material-scenario`; tools/f16_keys/14b.py:41-66) | 14b.d15 vc lit pair (`_vc` twins, 27=1) | Asset written on the CPU by `python3 -I tools/f16_vc_assets.py` (folder name = `sanitize(key)`). Cross-check with `--constant 27` (14b.md:1242-1243); see risk R2. |
| H5 | `--material-scenario lit-textured-alpha1` + same LIT_EXTRA | 14b.d15 tt lit pair (26=1) | Cross-check with `--constant 26` only. |
| H6 | `--material-scenario lit-shadow-alpha1 --shadows csm --shadow-map-size 8192 --lighting-seed 1 --specular-ms on --atmosphere off --fog off --clouds off` (tools/f16_keys/15b.py:36) | 15b.j CSM pair | 15b.md:1450-1454 R10, 15b.md:1728-1729 |
| H7 | H4's argv + `--shadows csm` | 15b item 5 (CSM `_vc` pair) | 15b.md:1728-1729 |
| H8 | `--material-scenario route-glass --lighting-denoise custom --transmission raster --frames 4` (tools/f16_route_check.py:37-51 BASE_TAIL without `--debug-material-module exact-all` and `--offscreen`) | 24.f1 bits-3/7 kernels and lit raster pair, and the pyramid as product request | 24.md:536, :609, :662-672 (R9): the bits-1 kernels are requested before the retarget too. |
| H9a | `--material-scenario ras-thin-rough --lighting-denoise custom --specular-ms on --lighting-seed 1 --transmission raster` (R11_EXTRA, 26.py:33) | 26.h lit raster pair (28 = 11/15) | 26.md:935-938 R13 |
| H9b | same with `ras-volume-slab` (27.py:29) | 27.j | adds the opaque depth copy consumer (engine_f16_glass.cpp:46) |
| H9c | same with `ras-foreground` (27b) | 27b.k | 27b.md:982-984 R18 |
| H9d | same with `ras-liquid-flat-bed` (28) | 28 (46a6) | 28.md:1216 |
| H9e | same with `ras-dispersion` (29) | 29 (46a6) | 29.md:979-981 R15, "re-harvest after 29" |

Each H9 rig selects only a (feature union, list bits) pair. If an H9 KEPT turns out empty after `--skip-present` plus the merge of the
earlier KEPTs, it simply added nothing. Run H9a-e in this order and stop early only if the briefs confirm that the unions coincide (Q6).

### 2.4 Optional runs: 2

- **O1 (22b.c1).** activation-toggle/declared=1 with 22b's BASE+HALF options (22b.md:463-465, :612-614). Filter `--constant 28`. Its
  real use is the device check after the merge (3.4). Its argv was not derived here (Q5).
- **O2 (family cross-check).** H1's argv + `--force-family apple9`, same filter. The semantic keys of its KEPT must be a subset of H1's
  (see 3.2). No F16 request path reads the GPU family; rg found no family or Apple10 query in the F16 passes. This run only confirms it.
  Never present it as M3 evidence.

### 2.5 Debug-only and test-only pipelines: never in KEPT

| pipeline | ruling | source |
|---|---|---|
| transparency_burst* | debug only | 12.md:582, :1350, :1541 |
| particle_*_reversed, particle_spawn_uncounted | corrupt copies, only with `--debug-particles-corrupt` | 31b; particle_passes.cpp:232-233 |
| particle_light_rt, every RT lit pair | linked, never archived | 35a.md:1845-1848 R27, 15a.md:1843-1848 R10 |
| di_guide_capture | test-only, no harvest | 38a.md:511 |
| imageblock_probe_fill/_vs/_fold | requested only with `--debug-imageblock N` | engine_f16_oit.cpp:65 |
| transparency_bindings_check | test-only | |
| constant 29 values 257/513/1025 | debug twins, never harvested | 39.md:825, 40.md:822, variants.def |

Archived although test- or debug-driven: `capture_linear_hdr_level` (23 explicitly), and the pyramid descriptors reached through
`--debug-opaque-pyramid` (identical to the product request). F3 precedent: `harvest_pipelines.sh` archives the self-check pipelines.

### 2.6 Time

Basis: the 38b2 ticket's estimate "~7 min, 6 harvest runs" (`.scratch/f16/issues/38b2-*.md:165`), about 1.2 min per run. This is not
a measurement.

| set | runs | GPU time |
|---|---|---|
| Required | 11 | about 13-14 min |
| Coverage | 12 | about 14-15 min |
| Optional | 2 | about 2-3 min |
| All | 25 | about 30 min, plus three 120 s battery rests |

Expected additions: about 70-110 pipelines (estimate). The hard limit is 2876, from f16_costs row 10 (tools/f16_costs.py:68), which
leaves 213 of headroom.

---------------------------------------------------------------------------------------------------------------------------------------

## 3. Merge, verification and checks

### 3.1 Merge (CPU)

```
python3 -I tools/merge_pipeline_harvests.py --output $H/merged.json shaders/pipelines.mtl4-json $H/kept/*.final.json
jq -S . $H/merged.json > shaders/pipelines.mtl4-json
```
- `*.final.json` is each run's KEPT after the optional `nolink.py` and re-filter.
- The merge appends after the existing entries. List identity is the complete state (merge_pipeline_harvests.py:21-34). It relabels the
  library to the existing label (:40-55). It raises on `conflicting labeled descriptor` and on `incompatible harvest metadata`
  (generator/version). Both are stops, never hand edits.

### 3.2 Proof that nothing existing changed (CPU)

**Counts:**
```
jq -c '.pipeline_descriptors|map_values(length)' $H/pipelines.before.mtl4-json shaders/pipelines.mtl4-json
python3 -I tools/f16_archive_metrics.py --script shaders/pipelines.mtl4-json       # total <= 2876
```

**Prefix identity of every array.** `jq -S` sorts keys, not arrays, and the merge keeps left first:
```
jq -n --slurpfile o $H/pipelines.before.mtl4-json --slurpfile n shaders/pipelines.mtl4-json '
  [ ("function_descriptors","pipeline_descriptors") as $s | ($o[0][$s]|to_entries[]) as $e
    | ($n[0][$s][$e.key][: ($e.value|length)] == $e.value) ] | all
  and ($o[0].libraries == $n[0].libraries) and ($o[0].generator == $n[0].generator) and ($o[0].version == $n[0].version)'   # true
```

**Name diff.** Only additions, all F16 names:
```
diff <(jq -r '.function_descriptors.library_function_descriptors[].name' $H/pipelines.before.mtl4-json | sort -u) \
     <(jq -r '.function_descriptors.library_function_descriptors[].name' shaders/pipelines.mtl4-json | sort -u)
```

**Semantic identities and content assertions:**
```
python3 -I - $H/pipelines.before.mtl4-json shaders/pipelines.mtl4-json $H/kept <<'EOF'
import json, sys, glob, collections
sys.path.insert(0, 'tools')
import filter_pipeline_harvest as f
old, new = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
kept = [json.load(open(p)) for p in sorted(glob.glob(sys.argv[3] + '/*.final.json'))]
def per_desc(c):   # one semantic key per descriptor (duplicates visible)
    fd = {'function_descriptors': c['function_descriptors']}
    return [next(iter(f.semantic_keys({**fd, 'pipeline_descriptors': {k: [d]}}))) for k, v in c['pipeline_descriptors'].items() for d in v]
ko, kn = per_desc(old), per_desc(new)
assert set(ko) <= set(kn), 'an existing pipeline lost its identity'
added = collections.Counter(kn) - collections.Counter(ko)
assert all(n == 1 for n in added.values()), 'duplicate semantic identity among the appended pipelines'
want = set().union(*(set(per_desc(k)) for k in kept)) - set(ko)
assert set(added) == want, (len(added), len(want))
# content rules on the appended pipelines
fn = new['function_descriptors']
lib = {d['label']: d['name'] for d in fn['library_function_descriptors']}
spec = {d['label']: (lib[d['function_descriptor'][4:]], {c['id']['data']: c['value'] for c in d.get('constant_values', [])})
        for d in fn['specialized_function_descriptors']}
bad = ('transparency_burst', '_reversed', 'particle_spawn_uncounted', 'di_guide_capture', 'imageblock_probe',
       'transparency_bindings_check', 'particle_light_rt')
new_lib = set(lib.values()) - {d['name'] for d in old['function_descriptors']['library_function_descriptors']}
assert not [n for n in new_lib if any(b in n for b in bad)], new_lib
v28 = {json.dumps(c[28]) for _, c in spec.values() if 28 in c}
v29 = {json.dumps(c[29]) for _, c in spec.values() if 29 in c}
print('constant 28 values', sorted(v28), '| constant 29 values', sorted(v29))   # expected 28 in {1,3,7,9,11,15}, 29 == {1}
dec = sorted({(n, tuple(sorted(c.items()))) for n, c in spec.values() if 29 in c})
for d in dec: print('c29', d)   # 38b2/38c rule below
print('pipelines', len(ko), '->', len(kn), '(+%d)' % len(added), 'new library names', sorted(new_lib))
EOF
```
- Constant values are printed in the serializer's JSON form. Compare them by eye with the expected sets: 28 in {1, 3, 7, 9, 11, 15},
  29 = {1}. Anything else is a stop.
- **Decal rule.** It widens 38b2.md:760-775 by 38c. Every function specialised with 29 is one of the seven names of P10 and P11 (plus
  their `forward_surface_fs` fragment partner, if specialised). Each carries 29 = 1, never `22=511`, and never a `24=` constant. Any
  other combination: stop and ask (38b2: owner H3).
- **No linked descriptor among the appended ones:**
  `jq '[.pipeline_descriptors[][] | tostring | select(test("link"))] | length'` on `$H/merged.json`, minus the same count on the
  before-file, must be 0.

**Prep met (exact names, stricter than the battery):**
```
for n in meshlet_tcand_count meshlet_tcand_scan meshlet_tcand_write opaque_pyramid_level0 opaque_pyramid_reduce capture_linear_hdr_level \
  opaque_depth_copy particle_update particle_compact_scan particle_compact_write particle_spawn particle_order_clear particle_order_keys \
  particle_order_count particle_order_scan particle_order_write particle_mesh particle_fs particle_draw_args particle_update_depth \
  particle_light decal_rects decal_tile_mask 'phx_decal::visibility_resolve' 'phx_decal::visibility_lit_resolve' \
  'phx_decal::material_lighting_guides' 'phx_exact_decal::visibility_resolve' 'phx_exact_decal::visibility_lit_resolve' \
  'phx_decal::forward_surface_vs' 'phx_decal::forward_surface_vs_vc' decal_rows_resolve; do
  jq -e --arg n "$n" 'any(.function_descriptors.library_function_descriptors[]; .name == $n)' shaders/pipelines.mtl4-json >/dev/null \
    || echo "MISSING $n"; done
```
This must print nothing. It holds 31 names: P1-P12 contain 31 distinct names. Then the battery's own builtin reads the same file.

**MATERIAL_FEATURES gate.** New lit transparency pipelines carry constant 22 = their union, and
`material_class_archive.py check` counts every function descriptor's 22 values against the plan (tools/material_class_archive.py:64-95):
```
python3 -I tools/material_class_archive.py check --plan build/release/generated/pipeline/material_class_plan.json --archive shaders/pipelines.mtl4-json
```
It must report no problem. Today: 53 archived values against a budget of 64. A union outside the plan's 53 permutations fails it. Then
drop that coverage run's KEPT and report; never widen the plan here.

### 3.3 CPU checks (one heavy build at a time)

1. **metal-tt and W10-R5.**
   `F16_BUILD_ALLOW_ANY_PRESET=1 tools/f16_build.sh f16-reference --target phosphor_archive -j 4`
   This translates every entry of the new script against the O1 metallib, about 8 min of CPU. On `cannot find private metadata`: stop.
   Bisect with one-entry scripts: the probe kit is in the session scratchpad at `w10r5-probe/scripts/mkdesc.py` and `run_cases.sh`, or
   use `.scratch/f16/reviews/probe-13b-tt/build.jq`. If only the 13a twins fail, leave them out (13a.md:761-771). Otherwise ask, per
   38b2. Never reorder modules again without the owner.
2. **Full build, then the tests.**
   - `F16_BUILD_ALLOW_ANY_PRESET=1 tools/f16_build.sh f16-reference -j 4`
   - `build/f16-reference/tests/phosphor_tests -tc="pipelines script*"`
   - `ctest --test-dir build/f16-reference -R "pipeline_harvest_merge|f15_material_class_archive|filter_pipeline_harvest" --output-on-failure`
   - `ctest -R pipeline` alone matches only `pipeline_harvest_merge` (45 R12). The doctest cases live in `phosphor_tests`
     (tests/test_pipeline_script.cpp:131-310).
3. **Append the test assertions the briefs require** to `tests/test_pipeline_script.cpp`. Key forms are at :39-43, :72, :82 and :90:
   - compute: `name` or `name,28=<v>`
   - render: `vs|fs-key|format|blend`
   - mesh: `object|mesh|fs-key|format|limits`
   - tile: function key

   The assertions per brief:
   - 08: `meshlet_tcand_count,28=1`, `meshlet_tcand_scan` (unspecialised), `meshlet_tcand_write,28=1`
   - 13a: the four twins, written from KEPT
   - 31a: the four plain pool kernels
   - 32: the five order kernels
   - 34: `particle_update_depth`
   - 37: `decal_rects`, `decal_tile_mask`
   - optional: 09a, 23, 23b

   Write each exact key from KEPT. Never write a key that is not in the script. Rebuild `phosphor_tests` and re-run.
4. **Metrics.**
   `python3 -I tools/f16_archive_metrics.py --script shaders/pipelines.mtl4-json --archive build/release/shaders/phosphor-archive.metallib`
   This is battery row 25.1 (46a.md:411-419, :482-484). The descriptor total must be at most 2876 and the last fat offset below
   3.8 GB; the archive is 512 MB today.
5. **Commit.** Commit the script and the tests with task IDs before the battery. Row 0.1 needs a clean tree, and the battery root is a
   worktree of HEAD (A5 1.1).

### 3.4 Device checks: battery rows (no separate run needed; the battery runs them after the commit)

| row | what it checks | source |
|---|---|---|
| 5.1 / 5.2 | `variant_check` | 46a.md:411-419 |
| 6.1 | `{LOCK} bash tools/archive_check.sh {B} build/reference-f16-base`, owner W10-R5. Scenarios full/a/b/c/d/e on bench 1; d-stale rebuilds a metallib with the mirrored O1 order and translates the new script, so it re-checks the F16 entries on the device. | |
| 6.2 | `hitch_check` | |
| 6.6 | activation-toggle hitches. This is the 22/22b archive-vs-cold pair "after the update". | 22.md:1044-1049; 22b.md:463-465, :612-614 |
| 6.7 | particle activation | |
| 25.1 | metrics | |

Optional before the battery, about 3 min: the 38b2 rule "each harvest run without `--pipeline-sync` reports archiveMisses == 0 once
warm" on D1 and H1. The same holds for 38c's decal-toggle activation (38c.md:491, :664-670) and 41's readiness run (41 ticket :240-243,
`--no-pipeline-archive` there is the cold control).

---------------------------------------------------------------------------------------------------------------------------------------

## 4. Risks

### R1. Duplicate labels

- **Normal duplicates.** One library function name under several labels is normal: 812 descriptors for 233 names today. KEPT references
  existing names, such as the 13a twins' `forward_surface_fs`, with new-build labels and adds them next to the old ones.
- **Conflicts.** The merge raises when one label carries different content (merge :25-29). Stop and diagnose: two RAWs from different
  binaries, or a non-deterministic serializer. Never edit by hand.
- **Detection.** Duplicate semantic identities among the appended pipelines are caught by 3.2's `Counter` check. The KEPTs of runs from
  one binary agree byte for byte and are deduplicated by the merge.

### R2. A harvest re-adding old pipelines

- **Filters 28/29 and the F16 names.** Constants 28/29 and all 31 prep names are absent from today's script (measured), so the c28/c29
  filters plus F16 names cannot select a pre-F16 pipeline.
- **Filters 27/26.** The 14b filters `--constant 27` / `--constant 26` (14b.md:1242-1243) CAN select F15 vertex-colour or
  texture-transform pipelines whose state F16 changed (for example a new `forward_surface_*` state). `--skip-present` would not drop
  them: that is the "stale-not-removed" case.
  - The plan uses `--constant 28` and treats 27/26 only as a cross-check: list the extra semantic keys, add none of them, report them.
- **Stale F15 entries.** F15 entries whose descriptor F16 changed stay in the script unused. This harvest neither removes nor replaces
  them (no `--replace-compute`). Their misses show in row 6.1 / 6.2 and are a separate decision.

### R3. Native vs forced Apple9

- No F16 request depends on the GPU family (source search). On M5, `--force-family apple9` changes effective capabilities only. The
  archive's slice is `applegpu_g17s` (M5), so a forced-Apple9 run uses the same archive.
- Optional O2 confirms that the KEPT keys are a subset.
- Forced-Apple9 F6 Hi-Z paths (sampler vs compute) are pre-F16 and are not in this harvest's filters.
- A physical M3 needs its own slice: EXTERNAL_VALIDATION_PENDING, not M5 evidence.

### R4. Pipelines requested only under shader validation

- **Shader validation does not change requests.** No code requests different pipelines under `MTL_SHADER_VALIDATION`; only the archive
  is turned off there (pipeline_cache.cpp:327).
- **Harvests run without it.** Validation-instrumented compiles must not be serialised, and archive lookups are refused under it anyway
  (archive_check runs with API validation only).
- **Debug-flag pipelines are the real risk.** Sections 2.1 and 2.5 exclude them, and 3.2 asserts it.

### R5. The W10-R5 link-order threshold

- **Where the defect sits.** It is a property of the LINKED metallib: a function with static-init (function-constant) data whose
  private metadata lies past about 186 functions fails metal-tt translation with "cannot find private metadata".
- **Why this harvest cannot hit it.**
  - The harvest changes only the script; it cannot move any function. Under O1 the last static-init function sits about 34 below the
    threshold (decisions file :60-62). That was measured on the current module set.
  - Every specialised function the harvest adds lives in the four material modules or the nine O1 constant-28 modules, which are linked
    first. Only those modules read function constants among the F16 ones; the others (transparency.metal, particles*, decals.metal,
    opaque_*, linear_capture_level) read none. Their descriptors are unspecialised, like hundreds of late-linked kernels already in the
    2663-entry script, which translates fully under O1.
  - So the added descriptors can only fail if a stage is specialised in a late module, which the source does not show. The
    `particles_light` module includes gi_common.h, and through it restir_common.h, which declares constants. The 35a brief's
    `--function particle_light` filter assumes it reads none: if KEPT shows `particle_light` specialised, run step 1 of 3.3 first.
- **How to check on the CPU.** Step 1 of 3.3 (`phosphor_archive`, metal-tt) is authoritative. For a quicker diagnosis,
  `w10r5-probe/scripts/metallib_functions.py build/f16-reference/shaders/phosphor.metallib OUT.json` lists each function's
  private-metadata offset; compare the KEPT function names against the threshold.
- **Residual risk, unchanged.** A future module linked before `denoise` could break existing entries. It shows as a build-time metal-tt
  failure; it belongs in the handoff.

### R6. Other risks

- **Exit 1 is expected on H1/H2.** A RAW from a run that ended by signal (EXIT line ≠ shell status) is discarded.
- **Library count.** `.libraries|length` > 1 means a framework capture (MetalFX): `normalize_library` refuses it. Do not use upscaler
  temporal.
- **Budget.** The 213-descriptor headroom is ample (estimate 70-110). Owner H3: if exceeded, stop and ask.
- **Material plan.** Coverage runs may introduce a MATERIAL_FEATURES union outside the class plan (gate in 3.2).
- **Machine state.** Run on a quiet machine with the display on and battery pacing, one GPU process. A writer agent building
  concurrently is fine only inside the heavy-lock weights.

---------------------------------------------------------------------------------------------------------------------------------------

## Open questions

- **Q1.** 08.md:934 and 11.md:1291-1293 expect `--constant 28` alone to give +3 / +6. But `meshlet_tcand_scan` reads no constant
  (shaders/meshlet_transparent.metal:156-214), so it is recorded unspecialised. Without `--function meshlet_tcand_scan`, prep 08.f
  (46a3.md:290-291) stays unmet. 11's +6 would really be 5 (2 tcand + 3 order) plus the unspecialised scan. The plan adds the
  `--function`.
- **Q2.** 14b.md:1242-1243 filters with `--constant 27` / `--constant 26`, which can re-add stale F15 entries (R2). The plan uses
  `--constant 28`, with 27/26 as a cross-check only. Confirm.
- **Q3.** The "KEPT lists only the five phx_decal names" rule (38b2.md:760-770) predates 38c. With 38c merged, D1/D2/D5/D7 also yield
  `phx_decal::forward_surface_vs[_vc]` (38c.md:771-774). The plan widens the assertion to seven names. Confirm that no other 29-specialised
  name, such as the decal tskip twin `phx_decal::forward_surface_tskip_vs` from 13a, is expected without overflow.
- **Q4.** `particles-budget/collide=1/lit=1` (H11) is accepted by the parser (src/testbench/particle_validation.cpp:91-93, 106-108,
  120-122) but is run by no brief. The fallback H11a/H11b uses the brief rigs (34 `particles-bounce`; 35a `sun-rt-off`,
  tools/f16_particle_light_check.py:64-65). `particles-bounce-lit` (particle_validation.h:41) has a lit floor but no lit emitter, so it
  does not request `particle_light`.
- **Q5.** The activation-toggle argv for an optional harvest (22b.md:463-465, :612-614, BASE+HALF) was not derived. Row 6.6 needs no
  harvest, only the updated archive.
- **Q6.** 29.md:979-981 R15 says "re-harvest after 29", but which ras rigs? The plan takes one rig per ticket (H9a-e from
  tools/f16_keys/26.py, 27.py, 27b.py, 28.py, 29.py). Confirm against 26-29 and the 46a6 draft, and whether route-glass (H8) already
  covers the 26 union.
- **Q7.** The serializer key of a linked render/mesh descriptor is unknown: no such entry exists in the script. Compute uses
  `static_linking_descriptor` (tests/test_pipeline_script.cpp:46-52), and render/mesh arrays today have no linking key. `nolink.py`
  matches any key containing "link". Verify on H2's RAW before trusting it (15a.md:1843-1848 R10).
- **Q8.** The harvest binary must be rebuilt: no `build/release` exists in the phase worktree, and `build/f16-reference/phosphor` is
  dated 24 Nov, older than O1 (4791cad2, 2 Dec 10:35). A RAW from the stale binary would record pre-HEAD descriptors.
- **Q9.** gpu_lock vs heavy_lock: the 38b2 ticket (:169-174) wraps the harvest in `tools/gpu_lock.py`, the battery in
  `tools/heavy_lock.py run --weight 2` (f16_battery.py:552). The plan uses the latter so the GPU process watch records no offender.
  Confirm that gpu_lock is not also required.
