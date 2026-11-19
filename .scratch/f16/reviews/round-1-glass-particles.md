# F16 plan — adversarial review, round 1, lane glass and particles (2026-11-19)
Base: commit 853a46af (branch phase/f16).

Scope read: tickets 23, 23b, 24, 25, 25b, 26, 27, 27b, 28, 29, 30, 31, 32, 33, 34, 35; spec; decisions 00, 07, 08, 12, 13
(plus 04, 05 for the reactive and fog rules); foundation tickets 02, 03, 09a/09b, 13, 14 as context; the code cited below.
Every claim is checked against the code at the base commit. Nothing was built or run.

## Blockers

**B1 — The opaque depth copy has three owners and four incompatible contracts.**
The index makes 23b the single owner with consumers 27b, 28, 34, 35 (`issues/00-index.md:44,50,62-63`), and the spec has one
pass whose consumers include particle collision (`spec.md:213-220`, pass table `:436`). The tickets were not reconciled:
- 23b: compute pass "Opaque depth copy" in `transparency_passes`, kernel `opaque_depth_copy` in `shaders/transparency.metal`,
  size = the depth allocation (backing) (`23b:9-23`).
- 27b: its own transient "Opaque depth copy", kernel `opaque_depth_copy` in `shaders/opaque_pyramid.metal`, written as an extra
  dispatch INSIDE the pyramid pass of ticket 23, at the logical render size, presence bit in `OpaquePyramid::version()`
  (`27b:11-26`); its "Blocked by" has 27 and 23 but not 23b (`27b:2`). A liquid-only or soft-particle scene then needs the
  pyramid pass just to get depth.
- 35: a third pass "Particle soft depth" with kernel `particle_depth_copy` writing a transient named "Opaque depth copy"
  (`35:35,44-46`); 17 and 23b are missing from its header (`35:2`).
- 34: does not use the copy at all; it reads `visibility_->depth()` directly with `depth2d` (`34:11-17`), so the spec's
  presence rule "soft or colliding emitter" (`spec.md:217-218`, `23b:25-26`) creates a copy nobody reads.
Following the tickets as written gives two kernels with the same name in two files, two or three passes that write a
resource of the same name, and two different sizes, which matter as soon as backing ≠ render size (`engine.cpp:1596,1608-1609`).
27b's memory "finding" (pyramid + copy 29 MiB > 24 MiB, `27b:96-97,146-149`) comes from this confusion: decision 13 already gives
the copy its own budget row (`decisions/13-budgets.md:43`, ≤ 0.05 ms, ≤ 8 MiB).
Fix: 23b is the only owner (one pass, one kernel, one size, preferably the logical render size plus the active region, which is
what 27b and 28 index with `uv_r`). Remove the copy from 27b and 35: they declare a read (`StageFragment`) and add their consumer
bit to 23b's mask. Decide whether 34 reads the copy (spec) or the depth (code precedent of Hi-Z final). If it reads the depth, take
"colliding emitter" out of 23b's consumer mask and the spec table. Fix the headers: 27b, 28, 34, 35 → 23b, and 35 → 17. Drop
27b's budget finding.

**B2 — Ticket 27's `volumeScale` contract contradicts the code. The fragment cannot be linked as specified, and the
overflow variant would use mesh-local thickness.**
- `meshlet_mesh` emits `VertexOut` without `volumeScale` (`shaders/meshlet.metal:451-459`). Ticket 14 reuses that mesh stage
  with `volumeScale` 1 (`14:29-33`).
- Ticket 27 says "The indexed entry (ticket 13) already has it (`forward_surface.inc:17`)" (`27:19`). That is false. Line 17 is
  `SFV_OUT` of `forward_surface_vs`. Ticket 13's transparent indexed vertex stage `transparency_vs` is the body of `forward_vs`
  with the `VertexOut` of `meshlet.metal:451-459` (`13:25-28`; `PLN_OUT`, `shaders/forward_plain.inc:5-15`, has no
  `volumeScale`).
- Ticket 27 makes `transparency_lit_fs` / `_vc` take the new stage-in with `volumeScale` (`27:18-19`) but keeps `meshlet_mesh`
  for pipelines without `TRANSPARENCY_RASTER_TRANSPORT` (`27:42-46`). One fragment function cannot have two stage-in layouts: the
  mesh or vertex stage must write every fragment input, or the pipeline link fails.
- Consequence: the `@overflow` variants of `ras-volume-slab` and `ras-absorption` (`27:59-61`), whose 0.2 m / 0.1 m world
  thickness comes from the instance scale, would draw a 1.0 m mesh-local thickness in overflow frames. RAS-1 and RAS-3 fail
  there by construction.
Fix: give the raster-transport pipelines their own fragment entry, `transparency_raster_fs`, whose stage-in has `volumeScale`.
Give ticket 13's indexed path a twin `transparency_vs` that emits it (same `min |M col|` rule, `forward_surface.inc:54`). List
both in 27's contracts and descriptors, and make 27 depend on 13. The fallback "instance-slot varying that ticket 08's object stage
already has" (`27:132-134`) has the same defect: the meshlet `VertexOut` carries no instance slot.

## Major

**M1 — Gating the `shadeSurface` edit on `TRANSPARENCY` bit 1 also removes the F15 transmission term in the opaque overflow
pipelines.**
Ticket 26 skips `material_shading.h:1279` (the declared environment along the refraction) whenever
`kTransparency & TRANSPARENCY_RASTER_TRANSPORT` (`26:12-16`), and ticket 28 adds absorption 1 under the same gate (`28:31-33`).
Function constants are per pipeline, so they reach every stage. Tickets 13 and 24 put constant 28 on the opaque overflow pipelines
so that their vertex stage can skip transparent instances: "Visibility overflow fallback" (lit `forward_surface_vs` /
`forward_surface_lit_fs` or unlit `forward_vs` / `forward_surface_fs`, `visibility_renderer.cpp:615-633`), the receiver prepass
and the DI receivers (`13:11-21`). Ticket 24 skips raster-transport instances through the same predicate with constant 28 = 2, 3,
6 or 7 (`24:39-44,57-58`). Those fragments call `shadeSurface` (`forward_surface.inc:147,186,217`).
Example: a scene with a liquid or a blended transmissive pane (bit 1 set) and ordinary F15 glass under `auto`. In an overflow
frame the F15 glass loses its transmitted term, so the overflow image differs from the meshlet image, and no gate looks. The 0 ULP
proofs of 26 run only on scenes where constant 28 is undefined.
Fix: drive the edit from a fragment-only condition: a new `shadeSurface` argument passed only by `transparencyShade`, or a bit
that only the Transparency fragment pipelines set. Add a forced-overflow 0 ULP check of the F15 glass of `route-mixed` (`24:75-76`).

**M2 — MetalFX temporal columns cannot run: `--reflections ssr` is a "lighting" option and `--upscaler temporal` is refused
with it.**
`const bool lighting = … || out.reflections != ReflectionMode::Off || …` (`src/core/launch_options.cpp:1332-1333`) and
`if (lighting && out.temporalUpscale) error = …` (`:1360`). The common engine arguments of every `ras-*` rig include
`--reflections ssr` (`25b:30-31`), and so does `pyr-checker` (`23:72-73,138-139`). Yet tickets 23 (`:84-86`), 26 (`:64-66`),
27 (`:64-66`), 27b (`:64-65`), 28 (`:79-80`) and 29 (`:68`) each declare a MetalFX-temporal path test of those rigs ("unlit
path"). The launcher refuses all of them. The column is claimed tested without a real configuration.
Fix: the temporal variants drop `--reflections ssr`. The backdrop already covers every ray through the glass (`25b:27-29`), and
material scenarios without reflections keep the declared environment in the resolve (resolve bit 16, `engine.cpp:1832-1834`), so
the reference's `L_env` holds. State this in 25b. Re-check the "pixels without geometry" background (`engine.cpp:1717`): it is
dark without reflections, and no glass pixel may see it.

**M3 — The reference's mask rule removes every pixel of every volume rig.**
Ticket 25 step 1: a pixel is in the mask only when "no second transparent surface lies on the ray (such pixels are counted and
left out)" (`25:27-29`). Acceptance: the tool refuses snapshots with "more than one transparent surface on more than 10 % of the
mask" (`25:108-109`). Every ray through the front face of a closed slab leaves through its back face, which is a second
transparent surface. So `ras-volume-slab`, `ras-absorption`, `ras-foreground`, `ras-offscreen` and `ras-dispersion` are refused,
or their ROI is void under the 90 % rule (`decisions/12:24-27`). The engine draws only the front face of a volume boundary
(`27:38-41`, decision 07 item 5b).
Fix: step 1 counts the surfaces the engine draws: front faces of volume boundaries, both faces of thin-walled surfaces. Add a
self-test with a closed slab that keeps 100 % of its front-face pixels.

**M4 — The raster reference omits the multiple-scattering complement that the engine applies by default. RAS-1's feasibility
budget equals its own threshold.**
`--specular-ms` defaults to on (`src/core/launch_options.h:556`). `shadeSurface` then rewrites `envDiffuse` as
`1 − E − F_ms·L` (`material_shading.h:1178-1180`) before `transWeight` is computed from it (`:1186-1187`), and adds
`msEnvironment` to the colour (`:1277`). Ticket 25 step 8 writes `T_rgb = t(1 − metallic)(1 − max E) tint A` (`25:52-56`). Step 9
takes the reflection term from `declared_pixel`, which does model the ms complement (`tools/f15_transmission_reference.py:1039-1042`).
The tool is therefore inconsistent with itself and with the engine on rough panes (`ras-thin-rough` P1 / P3 at roughness 0.5). No
rig pins `--specular-ms`. Ticket 26's feasibility cites the reflection term as held "at mean 0.5 % / p99 1 %" by
`transmission-rtoff` (`26:108-109`). Those are that key's thresholds (`tools/f15_check.py:225-226`), not a measured residual, and
they consume all of RAS-1's mean budget (0.5 %).
Fix: either pin `--specular-ms off` in 25b's engine arguments (the declared model without the lobe), or model the complement and
`msEnvironment` in steps 8-9. Then bound the residual numerically in 26's feasibility. The same applies to RAS-4 (`28:92`).

**M5 — Capture-signal ids collide across tickets.**
Today the signals are 0..12 (`src/core/launch_options.cpp:737-748`). Ticket 23 takes 13 = `opaque` and 14 = `opaque-pyramid`
(`23:55-57`) and ticket 27b takes 15 = `opaque-depth` (`27b:38-39`). Ticket 38a takes 13 `guide-albedo`, 14 `guide-normal`,
15 `guide-material`, 16 `guide-emission`, 17 `resolve-normal` (`38a:17-18`). 23 and 38a are in parallel lanes (`00-index.md:91-93`).
The id selects a `TextureRef` in the engine's ternary chain (`engine.cpp:2432-2438`), so a merge of both captures the wrong signal
under the right name.
Fix: one owner (ticket 03) allocates every F16 signal id and name. The tickets cite names only.

**M6 — PAR-3 is sampled in the resting-contact regime, where the collision contract tunnels. The metric is weaker than the
frozen one.**
Fixture `particles-bounce` (`34:92-100`): first impact at step 54, restitution 0.5. Flight times halve after each bounce: 54, 27,
13.5, 6.7, 3.4, 1.7 steps, so contacts fall near steps 108, 135, 148, 155, 159, 160. From about step 162 the rebound height is
below g·dt², and the particle chatters on the floor. Compared steps 180, 210 and 240 (`34:100-101`) lie there, despite "the
compared steps end at 240, before the energy is spent" (`34:136-137`). In that regime the post-bounce height above the plane is
`v'(1 − f) dt`, which reaches 0 whenever `f → 1`. Rule 4 requires `d0 >= 0` (`34:34-36`). The engine's `S` comes from a float32
depth with ≈1e-5 m error (`34:131`), so `d0` goes slightly negative on some steps. The particle then never collides again and
falls through the floor: the error grows to metres against the analytic-plane reference. Separately, decision 12 freezes "max
position error over the run" against the declared discrete scheme (`decisions/12:134`). The ticket compares 7 step counts for 8
particles (`34:100-101`) and still quotes the superseded wording (`34:117-118`).
Fix: either end the evaluated window before resting contact (≤ step 150 for the first 8 particles, all steps of the run inside
it), or make the contract robust: collide when `d0 >= −ε_depth` and clamp to the plane. Copy decision 12's PAR-3 row verbatim and
evaluate every step of the window.

**M7 — The frozen `GPUParticleParams` lacks what depth collision needs.**
Rule 3 of ticket 34 reconstructs `S` "from `z` and the inverse view-projection" (`34:31-33`). `GPUParticleParams` (`02:57`) has
`viewProjection`, `viewRow`, `nearPlane` and `depthWidth/Height`, but no inverse, and `FrameConstants` has none either
(`gpu_types.h:475-515`). Ticket 02's rule is that a ticket needing a field stops and comes back (`02:3-4`). As written, 34 stalls,
or computes a 4×4 inverse per particle with divisions in a header whose doctest forbids `/` (`30:106-107`).
Fix: amend 02 now, before parallel work. Use `reserved` (188) plus a 64-byte `inverseViewProjection`, which grows the struct to
256 B (flag the growth), or carry the needed camera basis in existing words.

**M8 — Particle gates are not copied verbatim from decision 12, and one frozen gate is missing.**
- PAR-4: decision 12 excludes "a 1-pixel band and a depth-tie band (two particles of one depth slice)" (`decisions/12:135`).
  Ticket 33's gate has only the 1-pixel band (`33:114-119`), and its proposal says "PAR-4 names no depth-tie band" (`33:177-178`),
  which is stale.
- PAR-4b, "drawn-particle count equal to the alive count after culling (exact) | one particle group skipped"
  (`decisions/12:136`), is not adopted as a gate. Ticket 33 keeps a `drawn_last == alive_last` acceptance with no negative control
  (`33:121-122`). Also, `drawn_last = emitted primitives / 2` (`33:56-57`) counts the degenerate quads of near-culled and
  out-of-range threads, because one thread sets the primitive count for the whole group (`33:27-29`), so it is not "after culling".
- PAR-5: decision 12 says "a particle sheet under a known sun and a DDGI furnace, against the declared isotropic model"
  (`decisions/12:137`). Ticket 35 writes "on a receiver of known irradiance" (`35:111`), and its model section still asks the owner
  to confirm a model that E5 fixed (`35:10`, `00-owner-batch.md:77-81`).
- PAR-3: see M6.
Fix: copy the four rows verbatim. Add PAR-4b with the control `one particle group skipped`. Count only the quads actually emitted
(per-thread validity count). Give fog and soft fade on particles (`35:116-118`) their own frozen ids, or state in decision 12 that
PAR-4 covers them.

**M9 — Additive particles under MetalFX temporal get reactive 0. Ticket 33's check fails by construction, and the behaviour is
neither declared nor clipped.**
The reactive rule is `max(existing, min(1 − ΠT, 0.9))` (`decisions/04:52-57`, `spec.md:309-310`). An additive row has
transmittance 1 (`decisions/05:35`, `33:20-21`), so pixels covered only by additive particles (the third emitter of
`particles-image-sparse`, `33:96-97`) get reactive 0. So do rim pixels where `a < 2^-12` rounds `1 − a` to 1 in half float. Ticket
33 asserts "the mask is non-zero exactly on covered pixels" (`33:75-77`). With no reactive value and no motion vectors (spec
exclusion), additive sparks and fire ghost under the temporal scaler. The decision 04 clips (`:66-72`) have no additive emitter.
Fix: decide a rule for additive rows (for example reactive from `luminance(a·C)` with a cap, or a fixed value), or declare
"additive particles: no reactive" in the support table. Change 33's check to "non-zero where `1 − ΠT ≥ 2^-11`" and add an
additive emitter to the particle clip of ticket 20.

**M10 — The D2 band statistic in tickets 23 and 26 contradicts the owner's H1.**
H1: "paired rotation of 5 replicas …, median of the per-replica GPU p95 deltas <= 0.10 ms" (`00-owner-batch.md:112-116`). Ticket 23
writes "median of three GPU p95 deltas" (`23:128-130`), and ticket 26 writes "median of three GPU p95 deltas <= 0.10 ms"
(`26:134-135`). Decision 13's own table row says "median of three A/B/A" (`decisions/13-budgets.md:38`) while its method section
says 5 replicas (`:15-20`).
Fix: correct decision 13's row and the two tickets to H1 verbatim. Tickets should cite `tools/f16_band.py`'s default, never a
replica count of their own.

## Minor

- **m1** `--debug-meshlet-capacity` does not exist; only `--debug-meshlets` / `--debug-meshlets-corrupt` do
  (`launch_options.cpp:460-469`). It is used by 23b (`:31,50`) and decision 12 OVF-1. Use
  `--debug-meshlets 1 --debug-meshlets-corrupt count` (`tools/f15_transport_overflow_check.sh:4-5`).
- **m2** 23b reads the Depth32Float scene depth as `texture2d<float, read>` (`23b:17-18`). The engine's compute readers bind
  depth as `depth2d<float, access::read>` (Hi-Z final, `mesh_renderer.cpp:567`, cited in `34:13-14`); specify that.
- **m3** 23b's reference is "the existing capture of the depth signal" (`23b:47-48`), but there is no depth capture signal (ids
  0-12, `launch_options.cpp:737-748`). The fixture "a fixture with a consumer" is unspecified (`23b:42`).
- **m4** Dependency headers drift from the index. 24 needs 23, which it requests (`24:55`), but the index row has only 06, 09
  (`00-index.md:45`). 23b "Blocks: … 35b" names a ticket that does not exist (`23b:2`). 27b, 34 and 35 lack 23b, and 35 lacks
  17 (`00-index.md:50,62-63`).
- **m5** Presence is counted per library material in `setMaterial` (`24:35-37`, `27b:23-25`; `scene_store.cpp:341-353`). The spec
  says presence "counts referenced blended materials (instances), not library entries" (`spec.md:194-195`), so an unreferenced
  library material would create the pyramid or copy.
- **m6** Ticket 28 reads the liquid's opaque depth at the fragment's own pixel (`28:40-44`); decision 07 says "at the refracted
  texel" (`decisions/07:86-89`). The ticket's choice is exact for the plane-parallel case and avoids a circular lookup, but it is a
  deviation and must be declared as one (and the support id text updated).
- **m7** Stale status lines. 29 is "OWNER-CONDITIONAL" (`29:4-5`) although C3 was answered "in". 32 and 28 say "assumed as
  recommended". 33's partial-render column says "if decision 03 is still open" (`33:83-84`), but it is resolved.
- **m8** Ticket 30's doctest asserts that `particle_math.h` contains no `/` (`30:106-107`). That fails on every `//` comment, and
  ticket 34 puts `d0 / (d0 − d1)` into the same header (`34:24-25,43`). Strip comments, and put `particleCollide` in a separate
  header or whitelist it.
- **m9** Report fields claimed "owned by ticket 03" are absent from 03's schema list (`03:53-56`): `transparency.pyramid_*` (23),
  `opaque_depth_bytes` (27b), `raster_transport_materials/instances` (24), `particles.drawn_last` (33), `particles.collided_total`
  (34).
- **m10** Support-table gaps: 03's `particles` entry (`03:74-75`) lacks the isotropic lighting (spec approximation 11, `spec.md:522`),
  `V = 1` without RT (`35:19-20`) and the dropped in-scatter of additive particles (`35:23-25`). `rasterTransport` (`03:68-70`)
  lacks the foreground margin (1e-3), the 0.05 edge band and the back-face rule of volume boundaries (`27:38-41`).
- **m11** Late-activation keys run with `--warmup 0` and create emitters mid-run (`31:78-79`, `33:80-81`, `34:83`, `35:80`), so
  the pool allocation lands in measured frames (`gpuAllocations`, `src/diagnostics/bench_report.h:229`, rule O7). Either warm up
  past the creation frame or exempt the count explicitly.
- **m12** Ticket 32's histogram (`capacity` words) and the atomic min / max bounds need a per-frame reset (`32:33-42`); no clear
  dispatch or pass is listed, and the first frame after an orbit step would accumulate.
- **m13** Ticket 35's GI fixture claims "the grid keeps 0.5 m from them" (`35:130-131`). The automatic grid starts 0.25 m OUTSIDE
  the scene bounds (`gi_passes.cpp:75`), so the outer probes of `particles-lit-gi` lie outside the closed box and are classified
  from its back faces. Use `--gi-anchor` or an explicit inset. Its control magnitude ("26 % on the sun fixture", `35:113`) ignores
  the composited floor (about 14 % on the composite), still above 5 %.
- **m14** Ticket 12 assigns "particle geometry in the budget (33 adds `2 × capacity`)" (`12:32,93`) and lists 33 as blocked by it.
  Ticket 33 has neither the contract nor the dependency, and the 4 M cap of the spec (`spec.md:209-211`) counts drawn particles.
- **m15** Ticket 23's runtime-activation test "toggles" a launch flag (`23:91-93`). A launch option cannot change inside a run; use
  the hitch script of ticket 22 with a scene that gains a raster material.
- **m16** Particle determinism (E2, user story 22) holds only with `--pipeline-sync`. The four compute pipelines compile
  asynchronously (`31:28-29`), a step skipped before they are ready changes the pool, and no ticket states the rule.
- **m17** Ticket 25 reads `depth.pfm` "(opaque view depth, ticket 27b)" (`25:20`), but 27b exports raw reverse-Z depth
  (`27b:19-20,38`).
- **m18** Ticket 25 defines the edge-fade weight as `w = 0` when `clip.w <= 1e-6` (`25:48`) and applies the fade to valid on-screen
  samples within 5 % of the border (`27b:151-152`). That is a model change for every volume pane near an edge; it must be declared
  in decision 07, not only in a ticket proposal.

## Precision checklist per ticket

Items: (1) one result / one agent-day / one owner; (2) file:line and consumers; (3) fixture; (4) reference; (5) gate; (6)
negative control; (7) feasibility; (8) path matrix; (9) effect on existing checks; (10) cost and band; (11) commands;
(12) timebox and fallback; (13) dependencies.

| ticket | failing items with reason | verdict |
|---|---|---|
| 23 | (2) signal ids 13/14 collide with 38a (M5); (5) PYR-1 not frozen in decision 12, so the box control's bound is unfrozen; (8) MetalFX temporal refused with `--reflections ssr` (M2), runtime activation by a launch flag (m15); (10) band "median of three" (M10) | fail |
| 23b | (1) ownership contradicted by 27b / 35 (B1); (2) `texture2d` for a depth texture (m2), "Blocks 35b" (m4); (3) "a fixture with a consumer" unspecified; (4) no depth capture signal exists (m3); (8) nonexistent `--debug-meshlet-capacity` (m1) | fail |
| 24 | (2) presence per library entry, not instance (m5), and the constant-28 bit-1 interplay with overflow fragments not listed among consumers (M1); (13) 23 missing from the index (m4) | fail |
| 25 | (4) / (7) mask rule voids or refuses every volume rig (M3); step 8 omits the ms complement that step 9 and the engine apply (M4); (2) `depth.pfm` described as view depth (m17) | fail |
| 25b | (8) common args include `--reflections ssr`, which makes every downstream MetalFX-temporal column impossible (M2); (4) `--specular-ms` unpinned (M4) | fail |
| 26 | (2) edit gated on a bit the overflow pipelines carry (M1); (4) reference model mismatch (M4); (7) feasibility budgets the reflection term at the gate itself (M4); (8) temporal column refused (M2); (10) band "median of three" (M10) | fail |
| 27 | (2) `volumeScale` stage-in contract false for 13's `transparency_vs` and unlinkable for one fragment (B2), fallback relies on a nonexistent instance-slot varying; (8) overflow variant fails by construction (B2), temporal refused (M2); (13) needs 13 (indexed twin) | fail |
| 27b | (1) / (2) second owner of the depth copy (B1), signal id 15 collides (M5); (8) temporal refused (M2); (10) memory finding misreads decision 13 (B1); (13) 23b missing | fail |
| 28 | (2) undeclared deviation from decision 07 on the depth lookup texel (m6); (8) temporal refused (M2); (13) depth copy via 27b instead of 23b (B1) | fail |
| 29 | (5) no frozen gate for the delivered dispersion (RAS-6 only proposed); (8) temporal refused (M2); status stale (m7) | fail |
| 30 | (minor) the "no `/`" doctest fails on comments and conflicts with 34 (m8); otherwise complete | pass (with m8) |
| 31 | (1) 1.5 days and two results (kernels and readback check), split only in the index; (8) runtime-activation key allocates in measured frames (m11); determinism without `--pipeline-sync` unstated (m16) | fail |
| 32 | (2) no per-frame reset of histogram and bounds listed (m12) | fail (minor) |
| 33 | (1) 1.5 days; (5) / (6) PAR-4 without the depth-tie band, PAR-4b not adopted, no control (M8); (8) temporal reactive check fails by construction (M9); (13) / (2) particle triangle-budget contract assigned by 12 missing (m14) | fail |
| 34 | (2) needs an inverse view-projection absent from the frozen layout (M7), depth source contradicts spec / 23b (B1); (5) PAR-3 text and metric not decision 12's (M6); (7) resting-contact tunnelling at the compared steps (M6) | fail |
| 35 | (1) 2 days, three results; (2) third depth-copy owner (B1); (5) PAR-5 text not verbatim, fog / soft without gate ids (M8); (7) DDGI grid claim false (m13); (13) 17 and 23b missing (m4) | fail |

## Counts

Blockers 2, Major 10, Minor 18. Tickets passing the precision checklist: 1 of 16 (30, with one minor).
