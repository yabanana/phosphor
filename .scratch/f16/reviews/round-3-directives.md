# Round 3 — planner directives (binding; earlier directives stay in force)

S1. DEC-7 configuration (before any measurement, threshold unchanged): the
    HDR arms run only where the HDR chain is float32 — mode R, and the forced
    overflow pair in mode R (valid after 44c); the unlit arm is dropped
    (RGBA16F rounding is about 1e-3 at the rig's values). Decision 12 states it.
S2. Decision 12 has 39 ids. Ticket 04 pins all 39 (runner table, id test);
    46 row 18 and audit item 7 count 39. Owners: PR-1 → 12 (0 ULP vs the CPU
    result of the two planes; reachable: every fixture value is a short
    dyadic), DEC-7 → 40, DEC-8 and DEC-9 → 41.
S3. DEC-6 has runner keys (`dec-overflow`, `dec-overflow-textured`,
    `dec-overflow-normal`) defined in 04; 38c / 39 / 40 / 41 call the runner,
    the shell tool is the runner's backend.
S4. Archive only variants a product run requests: 38b2 / 38c drop the
    all-lobes `DECALS` variants; descriptor counts are the harvest's result,
    stated as "the harvested set", not a number fixed in advance.
S5. Ticket 04 implements `--variant overflow` (it adds `--debug-meshlets 1
    --debug-meshlets-corrupt count` and the expected exit code); nothing
    waits for 13b to enable it. 13a's lit check uses a rig with one point
    light and lit materials, so the DI-receiver skip is visible in `direct`
    and the `overflow-opaque` control can fail.
S6. Real dependencies added: 20a ← 13a, 13b; 18a ← 13a (its overflow line);
    15b ← 18b (and 15b uses the opaque receiver's bias rule).
S7. The "indexed draw every frame" fallback (09b, 15a) is 13b's always-built
    second ICB, made unconditional when the fallback is selected; 09b and 15a
    cite it and depend on 13b only for that fallback branch (no gate edge).
S8. 20b's `lag` control uses a textured (checker) pane moving across the
    image so the interior changes under a one-frame lag; ROI includes the
    interior.
S9. Absence checks (22 and every "scene without the feature" column) run on
    the visibility path (Sponza D2, the F13/F14 corpus subset, the F15
    material scenarios), not on `visual_check`'s forward benches; the
    `always-present` control runs with `--render-path visibility`.
S10. PAR-5 DDGI arm: an open furnace — the declared environment as escape
    radiance (F15 `furnace-base` precedent), walls of albedo 1 without
    emission, the emitter box entirely inside the explicit probe grid; the
    reference is the declared isotropic model with the grid's converged
    irradiance (environment L gives E = π·L at every axis).
S11. Clip ownership: 26 owns the raster-glass half of decision 04's orbit
    clip; 35b owns the particle clip (emitter under a moving light) and
    implements the `reseed` control; 20b owns only the blended-pane clip.
S12. Fog columns of the raster transport: FOG-1 is gated on unlit blended
    panes (17); raster glass under fog is measured and reported (26 / 27 /
    28 `@fog` run with the R11 arguments plus fog), declared in the support
    table, not gated (no reference models a raster row with fog).
S13. Cleanups the reviews list are applied as written in the review files
    (single `PARTICLE_SORT_SLICES`; `particles-cap` owned by 33b; pyramid
    level captures through a capture path that accepts the level size, owned
    by 23; Blocks lines equal to the reverse of Blocked-by; spec identity list
    names DEC-8, DEC-9, PR-1; audit dispositions name their ticket; 02's
    forward declaration of `GPUDecalFrame`; 46 row 2 lists every registered
    Python test).
S14. Tickets above one agent-day (23, 26, 31a, 33b, 38c and any other the
    reviews name) either argue the exception in their Status line with a
    split point named, or are split (NNa / NNb); the index follows.
