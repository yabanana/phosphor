# Round 1 — planner directives (binding for the ticket corrections)

Every round-1 item (`round-1-*.md`) and every writer finding
(`writer-findings.md`) is resolved by the current spec and decisions or by one
of these directives. Thresholds are never raised.

## Already decided, apply everywhere (tickets written earlier)

A1. D2 band: 5-replica paired rotation, order reversed every replica, median of
    the per-replica GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms, quiet
    gate (owner H1; decision 13).
A2. One transparent draw stream with culling off; back faces of single-sided
    materials discarded in the fragment (mirrored rule of F5); no per-class
    transparent draws (spec "The Transparency pass").
A3. Partial render: 4 M transparent triangles per pass, per-frame counted cap,
    excess not drawn, `transparency.capped_triangles`, fixture at the cap
    (decision 03, owner K3). No load-time budget, no "transparency off"
    fallback.
A4. Blending-array struct: eight named members `half4 c0..c3; float z0..z3;`
    each `[[raster_order_group(0)]]`; nested-struct negative control in 09b
    (decision 01).
A5. Gates adopted verbatim from decision 12, including SHD-1/2/3 (ticket 18),
    OVF-1 (ticket 13; also run by 09b's rigs when 13 lands), PAR-4b, DEC-6 for
    textured decals and normals.
A6. MetalFX temporal denoised excluded (owner B3): ticket 03 refuses
    `--transmission raster` with `--lighting-denoise metalfx` and records the
    support entry; ticket 20 composites with reactive 1 in that mode and tests
    it. No path-matrix column may point at ticket 21.
A7. Presence counts referenced blended materials (instances); the transparent
    list is built inside "Meshlet candidates" (no "Transparent candidates"
    pass); transparent draws use final pipelines only, deferred draws counted.
A8. Opaque depth copy: single owner 23b; 27b, 28, 34, 35 consume it; nobody
    else creates one.
A9. D07 is in scope (owner J2): ticket 44 implements D01, D02, D03, D07, each
    with a fixture that fails first.
A10. Angle fade is out of F16: `GPUDecal::reserved[2]` stays zero.
A11. Forced overflow is `--debug-meshlets 1 --debug-meshlets-corrupt count`
    (the F15 overflow checks); `--debug-meshlet-capacity` does not exist.

## New decisions

N1. Decal gate modes. DEC-1 HDR (0 px) runs in `unlit` (no lighting module,
    HDR from the resolve), `--lighting clustered` and `--lighting restir`,
    each with `--gi off --reflections off --ao off --lighting-denoise off`
    and no local lights; guide-reading gates (DEC-2, DEC-3 guides, DEC-4,
    DEC-5, DEC-6, DEC-1 guides in DDGI / RT-reflection modes) run only in a
    mode that creates the lighting producer (`--lighting clustered` or
    `restir`); the rigs choose an environment the launcher accepts in that
    mode. The `-legacy` arm is dropped.
N2. Forced Apple9 evidence compares the forced-Apple9 run against a forced-
    Apple9 baseline captured by ticket 01b on main 06750122 (with
    `--pipeline-sync`), never against the native run where Apple9 changes
    presets (denoiser, ReSTIR, DDGI grid, fog). Where a scene has no
    preset-dependent pass, native vs Apple9 0 px is kept.
N3. Decals with `--tile-resolve` or `--adaptive-shading`: decals are not
    applied and the report says why (`decals.inactive_reason`); no launch
    refusal (existing tools pass those flags with `--decals` on by default).
N4. Clip tool: ticket 04 creates `tools/f16_clip_check.py` (plan / run /
    evaluate, GPU lock, reusing `tools/temporal_light_metrics.py` and the F13.6
    thresholds); tickets 20 and 42 add clips. 42 is blocked by 04 and 38b
    only. The decal clip control is the stale decal of decision 04.
N5. Images changed by inherited-defect fixes (44) are accepted under owner J2,
    listed per fixture in ticket 44 (e.g. TransmissionTest CSM shadow); ticket
    43 runs after 44 and freezes the four owner baselines only after every
    image-changing ticket (10, 11, 14–19, 27b, 44) has landed.
N6. `shadeSurface`'s raster-transport edit (omit the environment-along-
    refraction term, return `transmittedWeight`) is keyed on a new bit 3 of
    `TRANSPARENCY`, `TRANSPARENCY_FRAGMENT`, set only on Transparency-pass
    pipelines; the opaque overflow pipelines carry bits 0–2 only. Ticket 02
    adds the bit.
N7. `volumeScale`: the Transparency pass uses its own mesh stage
    `transparency_mesh` (twin of `meshlet_mesh` with `volumeScale`) and its own
    indexed vertex stage `transparency_vs` with the same output struct; one
    fragment input layout. Ticket 09b owns both stages; 13 and 27 use them.
N8. Raster reference: the transparent mask counts front faces only (back faces
    of volume boundaries are discarded by the engine); the reference models
    the specular multiple-scattering term with the F15 tables
    (`tools/f15_ms.py`), and RAS-1's feasibility cites a measured residual
    only after ticket 25 measures it.
N9. Lit overflow bindings: the Transparency module encodes its indexed draws
    itself with its own argument table (not `SceneRenderer::encodeOverlay`).
N10. MetalFX temporal tests (reactive mask) run on the unlit visibility path
    (`--post --upscaler temporal`, no F10+ lighting flags); raster glass and
    lit blended surfaces are not tested under MetalFX temporal (refused by the
    launcher with lighting: declared). Additive particles do not raise the
    reactive mask (declared).
N11. LIT-2 fixture: the shadow caster is an opaque object; only the receiver
    pane is blended.
N12. Capture-signal ids: ticket 03 owns the table; 23 / 27b / 38a use the
    names 03 assigns (opaque, opaque-pyramid, opaque-depth, guide-albedo,
    guide-normal, guide-material, guide-emission, resolve-normal).
N13. `GPUParticleParams` gains `float inverseViewProjection[16]` (192 → 256 B;
    ticket 02).
N14. PAR-3: positions compared over the whole run until every particle rests;
    the collision condition must keep resting particles on the plane (a
    particle at rest never falls through); fixture of 8 particles × every step.
N15. Ticket 03 owns every option, report field and support id the gates need,
    listed in one table (incl. `--debug-oit-order`, `--export-fog`,
    `memory.categories`, `--debug-decals-corrupt mask|after-guides|stale|
    quad-derivatives|normal-lerp|emission-guide|order|attach`,
    `decals.dropped_last`, `decals.inactive_reason`, `particles.drawn_last`,
    `transparency.capped_triangles`, `transparency.deferred_draws`,
    `--debug-transparency-corrupt unsorted|always-present|...`,
    `--debug-particles-dump`).
N16. Splits: 31 → 31a/31b, 33 → 33a/33b, 35 → 35a/35b, 38b → 38b1 (resolve +
    guides, constant decals, DEC-1..3) / 38b2 (exact module copies, binning
    classes, archive). The index lists them.
N17. Dependencies: every lane ticket that captures or measures is blocked by 01
    (lock, baselines, band tool) and 04 (runner); 37 by 04; 38b by 05 only if
    it uses the blending reference (it does not: remove); 38c by 22 (hitch
    script); 18 by 04, 08, 09b; 45 by 23b.
N18. Ticket 46's battery reproduces every row of the F15 closure battery
    (`docs/F15_HANDOFF.md` "Closure verification") plus every F16 runner, the
    decal and particle self-checks, ticket 44's fixtures, the quiet-gated D2
    band, forced Apple9 per N2; its residue audit covers every audit item
    (R01–R37, D01–D07) and the spec's eleven declared approximations.
N19. Ticket 41's attached-decal box must overlap a foreign instance slot so
    the `attach` control can fail.

## Added after the lane corrections (input of round 2)

N20. Run-time edit of a material to BLEND (activation window, round-1 M5c):
    the edit takes effect when the Transparency pipelines and the
    `TRANSPARENCY` candidate kernels are final; until then the material keeps
    its previous (opaque) state and the frames are counted as deferred
    (`transparency.deferred_draws`). Scenes that declare a blended material at
    load request the pipelines at load (prewarm) and never draw a blended
    surface opaque. This is edit latency, not a wrong image (decision 11).
N21. MetalFX temporal: the launcher refuses the temporal scaler only with the
    F10+ lighting flags (`src/core/launch_options.cpp:1332-1333,1360`); the
    plain analytic-light visibility path accepts it. F16 still tests the
    reactive mask on unlit rigs only and declares lit blended surfaces and
    raster glass under MetalFX temporal as untested.
N22. Decision 12's OVF-1 command is `--debug-meshlets 1 --debug-meshlets-corrupt
    count` (A11); OVF-1 rigs use alpha 0.5 so the control can fail.
N23. A blended caster is out of the CSM depth maps whether or not the
    transmittance map is active (decision 10); ticket 18b adds
    `shadowCasterCoverage` at the depth and transmit stages.
N24. The Transparency pass sets counter-clockwise front faces explicitly
    (Metal defaults to clockwise) and restores the default when its encoder
    ends (fused-pass rule of CLAUDE.md does not apply: standalone).
N25. Ambient source: the Transparency fragment uses exactly the ambient source
    the resolve uses in the same configuration (declared environment only when
    resolve flag 16 / `physicalGI` is set, which requires a lighting module;
    otherwise the legacy hemisphere), passed in `GPUTransparencyParams`
    (`TRANSPARENCY_PARAM_PHYSICAL_GI`, `sunAngularRadius`). LIT fixtures name
    their configuration; a constant-environment reference needs a lighting
    module (e.g. `--shadows csm` with no light).
N26. The opaque depth copy covers the whole depth allocation (backing size,
    `src/app/engine.cpp:1608-1609`).
N27. Gates PYR-1, RAS-6, PAR-6, PAR-7 and the RAS-1 feature controls are frozen
    in decision 12 (thresholds equal to existing gates).
N28. Decal rigs in the DDGI and RT-reflection modes (guide + `direct` gates)
    keep one point light, so the `direct` signal and the ReSTIR DI history are
    exercised; N1's "no local lights" applies to the HDR modes only. The DEC-1
    negative control is evaluated on the guide captures and in those modes.
N29. Images accepted under owner J2 (inherited-defect fixes) are listed in the
    spec identity criterion and decision 12 "Regression": 44a TransmissionTest
    RT-off CSM shadow, 44c lit indexed-overflow captures with an environment.
