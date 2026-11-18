# 00: Owner decision batch (F16)

Type: grilling (owner)
Status: open — asked on 2026-11-18 in one question; answers recorded at the end
Blocked by: 01..13 (facts)

Every item has a recommendation (first) and the alternative(s). Items the
owner does not change are adopted as recommended. Evidence is in the decision
ticket named in brackets.

## A. OIT (F16.1) [01, 02, 03]

A1. Technique: **multi-layer alpha blending in an explicit imageblock** (R57).
    Alternatives: moment-based (two geometry passes, blurred intersections),
    weighted blended (no rows, tuned weights).
A2. Rows: **4 rows of half-float premultiplied colour + scalar transmittance +
    float32 depth (48 bytes)**, measured exact and order independent up to 4
    fragments per pixel. Alternative: 2 rows at 24 bytes (32×32 tiles).
A3. Tile size of the Transparency pass: **32×16** (cheapest measured for 4
    rows); it affects no other pass (standalone encoder).
A4. Beyond 4 fragments per pixel: **merge of the two farthest rows, counted and
    reported, with back-to-front submission by instance** (measured: coherent
    order keeps the error at the sorted level; random order does not).
    Alternative: slot order only (cheaper, larger declared error).
A5. Fallback if a gate of the blending array cannot be met: **weighted blended
    OIT for the pass** (declared), never a silent change of thresholds.

## B. Reconstruction [04]

B1. Transparents **before the upscale** in every mode; no depth or motion
    written.
B2. MetalFX temporal (unlit path): **reactive mask = min(1 − total
    transmittance, 0.9)**, validated by the clip.
B3. MetalFX temporal denoised: **timeboxed ticket (1 day) for the
    `transparencyOverlayTexture` route; fallback fixed now: composite into the
    input with reactive 1, raster transport declared unavailable in this
    mode.** Alternative: exclude the mode from F16 (blended materials opaque
    there, declared).

## C. Glass and liquids (F16.2) [07]

C1. Routing: **`--transmission auto` keeps the F15 behaviour (rt with RT,
    probes without); `raster` is an option; blended transmissive materials and
    liquids always use the raster transport.** Alternative: `auto` = raster
    when RT is off (new baselines for the F15 `--rt off` transmission keys).
C2. Liquids: **in, as a Phosphor description field (volume thickness source =
    scene depth), with the shallow-water fixture.**
C3. Dispersion: **in, raster transport only** (ratified extension, three
    pyramid taps; declared "ignored" on the RT transport). Alternative: out.
C4. F15 carries (rough-glass sub-pixel history, virtual-image reprojection):
    **out of F16** (they belong to the RT transport's denoiser).

## D. Rays, shadows, GI [10]

D1. Blended surfaces: **coverage shadows through transmitted shadow rays and
    the CSM transmittance map; invisible to reflection, GI, AO and fog rays;
    not in the light list.**
D2. Particles: **not in the TLAS, no shadows cast, not light sources.**
D3. Decals: **inside every guide (DI, GI, reflections of the primary surface,
    denoiser); absent at secondary RT hits.**

## E. Particles (F16.3) [08]

E1. Pool: **65 536 particles by default, option up to 1 048 576 (cost
    reported, not gated).**
E2. Determinism: **bit-reproducible** (same seed, camera script and fixed
    timestep give the same pool and image).
E3. Depth ordering: **on** (stable counting sort, back to front).
E4. Soft particles: **in** (fade against the opaque depth).
E5. Lighting: **sun with one shadow ray + DDGI irradiance (or declared
    environment), per particle; no local-light DI.**
E6. Shadows on particles from the sun: in (E5); shadows from particles: **out**.
E7. "Luce dalla radiance cache" of the roadmap is read as **the DDGI
    irradiance field** (the F12 radiance cache is a surface hash, not a field).

## F. Decals (F16.4) [09]

F1. Maximum: **64 per scene** (one 64-bit mask per tile).
F2. Channels: **base colour, normal, roughness, metallic, occlusion,
    emission**, each switchable per decal.
F3. Dynamic objects: **in** (a decal can be attached to an instance).
F4. Secondary RT hits: **out** (declared).

## G. Defaults and identity [11, 12]

G1. `--transparency`: **on** in the visibility path (blended materials are
    composited). Consequence: new baselines for the two corpus models with
    blended materials (ClearCoatTest, DiffuseTransmissionTest); every other
    existing image stays at 0 px; `--transparency off` reproduces F15 exactly.
    Alternative: off by default.
G2. `--particles`, `--decals`: **on** (they act only when the scene has
    emitters or decals).
G3. Legacy indexed forward path: **blended materials stay opaque there**
    (declared), no second transparency implementation.
G4. No aerial perspective on transparent fragments; transparents excluded when
    the camera is inside or above the cloud layer: **accepted as declared
    approximations.**

## H. Cost [13]

H1. Sponza D2 band: **median of three A/B/A GPU p95 deltas <= 0.10 ms against
    main 06750122, absolute <= 16.67 ms**, measured by a versioned tool with
    the quiet gate (a disturbed window is void and re-run).
H2. Per-feature budgets on named fixtures: the table of decision 13.
H3. Archive: **at most +8 % descriptors and the last CI slice below 3.8 GB**;
    above it the phase stops and asks.

## I. Downloads

I1. **None.** Particle sprites, decal textures and every fixture are
    procedural; the approved Khronos corpus (8f49239) already contains the two
    blended models and the transmission models.

## J. Scope

J1. F16.5 (simulated volumetric smoke and fire): **stays a candidate.**
J2. Inherited defects found by the audit (D01 CSM vs RT on transmissive +
    alpha-masked casters, D02 stale support-table declaration, D03 missing
    `static_assert` on the lite payload and stale comments): **fixed in F16,
    each with a fixture that fails first, in separate commits.** Alternative:
    recorded only.
J3. Track Studio: **out** (ADR-0001).

## K. Timeboxed experiments and their fallbacks

K1. MetalFX denoised overlay (B3): 1 day, fallback above.
K2. Decal temporal probe: 1 day; fallback: a per-pixel decal revision that
    resets the lighting histories where a decal changed.
K3. Partial render handling: per decision 03.
K4. Back-to-front instance ordering of blended surfaces (A4): 1 day; fallback:
    slot order with the larger declared overflow error.

## Answers

(recorded here verbatim when the owner answers)
