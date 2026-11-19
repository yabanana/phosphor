# Round 2 — planner directives (binding for the ticket corrections)

Inputs: `round-2-oit.md`, `round-2-glass-particles.md`,
`round-2-decals-closure.md`. Round-1 directives (A1–A11, N1–N29) stay in force.
Thresholds are never raised.

## Ownership and naming (the main class of round-2 items)

R1. Single owners, no exceptions: ticket 02 owns every layout, constant and
    `src/renderer/transparency_bindings.h` (argument-table slots,
    `GPUTransparencyParams` fields incl. `GPUMaterialExt1::pad[0]` =
    dispersion); ticket 03 owns every option value, report field, support id
    and capture-signal name. Other tickets cite them and never define them;
    a missing name goes into 02 / 03 in this round (the corrector of lane
    01–13 adds every name the other lanes report).
R2. Ticket 04's runner pins every gate id of decision 12 (OIT-1..5, LIT-1..3,
    SHD-1..3, OVF-1, FOG-1..2, RAS-1..6, PYR-1, PAR-1..7 incl. PAR-4b,
    DEC-1..6), and `--expect green` fails while any is pending.
R3. Frozen gates are gates: PYR-1 (23), RAS-6 (29), PAR-6 / PAR-7 (35b) and the
    RAS-1 feature controls (25b, 27, 27b) are gated, not reported.
R4. The index copies each ticket's own "Blocked by" line verbatim; no row
    names a removed ticket; the critical path and parallel lanes are
    recomputed from the edges.

## Dependencies

R5. Gate-only edges are removed: when a gate needs a later ticket's mechanism
    (e.g. OVF-1 needs 13b), the gate lives in the ticket that lands later,
    which re-runs it on the earlier ticket's rigs. Applied to 04 ← 06 (the
    bench rigs that need blend mode move to 06's acceptance), 11 ← 10,
    14a ← 13b, 22 ← 11, and every similar edge the reviews name.
R6. Ticket 01 is split into 01a (tools) and 01b (baselines).

## Design decisions

R7. Run-time BLEND edit (N20) is implemented by ticket 22 with a hook from 06:
    `SceneStore` applies an edit that sets `MATERIAL_FLAG_BLEND` only while
    `transparencyReady` is true (TransparencyPasses reports its clear,
    resolve, composite and fragment pipelines final and the `TRANSPARENCY`
    candidate kernels final); until then the material is uploaded with the
    blend bit cleared, the edit is pending, frames are counted in
    `transparency.deferred_draws`; the pass becomes present only when its
    pipelines are final (no empty encoder). Ticket 22's sequence check
    expects exactly this; scenes that declare a blended material at load
    prewarm and never defer.
R8. No "Transparent order" pass: the order is produced inside "Meshlet
    candidates" (ticket 11). The spec table and ticket 22 follow.
R9. Mesh-shader raster order is verified before it is relied on: 09b gates the
    skewed-cost ordering fixture on the mesh path; 13b gates
    `oit-quads/order=sorted` meshlet == forced overflow at 0 ULP (mesh vs
    indexed draw of the same sorted list). If it fails, the transparent draw
    goes through the indexed path (13b) for every frame (fallback fixed now).
R10. Metal defaults are not set redundantly (the validation layer rejects
    redundant state): culling off is the default; only the winding is set
    (N24) and restored.
R11. Raster-transport rigs follow the launcher rule for material scenarios
    with an environment: `--reflections off --lighting-denoise custom` (the
    F15 env-resolve precedent, `tools/f15_check.py:358-363`,
    `src/core/launch_options.cpp:1391`); the environment then reaches the
    resolve terms; references and controls are recomputed for it.
R12. Particle triangle cap: one contract, ticket 12's static reservation of
    2 × particle capacity from the 4 M budget; tickets 33a / 33b follow it and
    recompute `particles-cap` expectations; S (surface triangles) is 0 in
    emitter-only scenes.
R13. Particle step clock: the simulation counts steps from the first executed
    step, so a run whose particle pipelines become final later reaches the
    same pool at the same step index; late-emitter keys compare by step
    index. A zero-dt step changes nothing (orphan kills happen on dt > 0
    steps only); the pause window does not overlap emitter destruction.
R14. `tools/f15_check.py` gains `--engine-arg ARG` (repeatable), owned by
    ticket 24, so F15 keys can run with `--transmission raster`.
R15. `--material-toggle-every` accepts the F16 toggle rigs (activation-toggle,
    route-toggle, ras-volume-toggle, decal-toggle), owned by ticket 22; the
    activation script's signature is fixed in 22 and cited verbatim.
R16. Blended glass is gated: rig `ras-blended-pane` (transmission 1, alpha
    0.5 as coverage) under RAS-1 with the reference's coverage term (ticket
    25 adds it, 25b the rig).
R17. Decision 07 rulings ratified: the foreground margin is relative (1e-3 of
    the fragment's view depth), the edge band lies inside the screen, the
    liquid looks up the depth copy at its own pixel (declared deviation from
    "at the refracted texel"). A hint-0 liquid rig is added (28).
R18. Timing arms never carry debug checks (`--debug-particles` etc.).
R19. Launcher-accepted modes only: every command line in a ticket must be
    accepted by `src/core/launch_options.cpp` (e.g. `--lighting brute`
    requires `--rt on`); the corrector checks each command against the
    refusal rules.
