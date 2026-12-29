```json plan-ticket
{
 "id": "22",
 "title": "Receiver own transmittance: sample each slot through its texture transform",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool and case list capture the parent revision"}
 ],
 "needs": ["gpu-window"],
 "decisions": ["D01"],
 "lane": "lighting",
 "owns": ["shaders/shadow_receiver_own.h","tests/msl_shim/metal_stdlib","tests/test_receiver_own_uv.cpp","tests/CMakeLists.txt"],
 "shares": ["shaders/shadow_receiver_own.h","tests/CMakeLists.txt"],
 "anchors": [
  {"file":"shaders/shadow_receiver_own.h","find":"textures[e1.transmissionTex].tex.sample(kRtAlphaSampler, uv, level(0)).r","why":"raw uv, transmission slot"},
  {"file":"shaders/shadow_receiver_own.h","find":"textures[m.metallicRoughnessTex].tex.sample(kRtAlphaSampler, uv, level(0)).b","why":"raw uv, metallic slot"},
  {"file":"shaders/shadow_receiver_own.h","find":"textures[m.baseColorTex].tex.sample(kRtAlphaSampler, uv, level(0)).rgb","why":"raw uv, tint slot"},
  {"file":"shaders/texture_transform_core.h","find":"static float2 texXfSlotUv(","why":"the rule that casters and rays already use"}
 ],
 "tests": [
  {"id":"rf.22.receiver_uses_the_caster_uv","level":"L1","mutant":"pass the raw uv to the transmission sample: the recorded uv is (0.25, 0.5) instead of (0.55, 0.5)"},
  {"id":"rf.22.identity_without_transform","level":"L1","mutant":"apply the transform record without testing MATERIAL_FLAG_TEXTURE_TRANSFORM: the recorded uv moves for a plain material"}
 ],
 "gates": [
  {"id":"RF22-1","level":"L3","metric":"ratio stack / single of the glass receiver under CSM against the RT pair, with a different transform on each of the three slots","threshold":"the bound already frozen in tools/f15_glass_receiver_check.py section 2 (5% per channel, p95 15%)","control":"the build before this ticket on the same scene: must fail"},
  {"id":"RF22-2","level":"L2","metric":"pixels that differ from the parent revision, case list of ticket 07 plus the F15 glass receiver scenes, none with per-slot transforms","threshold":"0","control":"the scene of RF22-1: pixels must differ"}
 ],
 "state": "draft"
}
```

## Classification
L08-03 · S2 · P1 · bugfix · certainty: proven on the CPU by compiling the real shader header with a Metal stand-in (this raises the finding from "deduced").

## Objective
The receiver subtracts from the transmittance map the same surface value that its caster fragment added.

## Evidence
- `shadowReceiverOwnLn` samples transmission, metallic and base colour with the raw `uv` (`shaders/shadow_receiver_own.h:29,31,33`).
- Casters and rays sample the same three textures through `texXfSlotUv` (`shaders/shadows.metal:412,414,416`, `shaders/rt_intersections.metal:47,49,51`).
- Both callers pass the interpolated vertex uv (`shaders/shadows.metal:99-102`, `shaders/lighting_guides.metal:61-66`). The result is subtracted from every tap (`shaders/shadows.metal:559`).
- Counterexample, run on the CPU with the real headers (`../proofs/L08-receiver-own-uv.cpp`, output `../proofs/L08-receiver-own-uv.out`): slots base colour, metallic and transmission shifted by 0.1, 0.2 and 0.3 in u, uv (0.25, 0.5). The caster rule samples transmission at (0.55, 0.5); the receiver samples all three textures at (0.25, 0.5).
- Scope: `--shadows csm`, transmissive receiver, textures on those slots, transforms that differ between slots. A transform common to all slots is baked into the vertices (`src/scene/gltf_loader.cpp:407`) and is not affected.

## Contracts
- Kept: the value is zero for an opaque receiver and for the light-facing side of a closed solid; no medium term; the evaluation runs once per pixel in the two guide producers.
- Kept: a material without `MATERIAL_FLAG_TEXTURE_TRANSFORM` samples at exactly the raw uv (`texXfSlotUv` returns it unchanged).
- Rely on: `extensions` is already an argument and already dereferenced here; the slot constants are `TT_SLOT_TRANSMISSION`, `TT_SLOT_METAL_ROUGH`, `TT_SLOT_BASE_COLOR`.
- `shaders/lighting_guides.metal` does not include `texture_transform_core.h`: the header must include it itself.

## Solution
Include `texture_transform_core.h` in `shadow_receiver_own.h` and wrap the three uvs in `texXfSlotUv(extensions, m.flags, m.textureTransformIndex, <slot>, uv)`, as in `shadows.metal`.

Rejected here: one shared "factor and tint" function for caster, receiver and ray. It is the better end state, but it rewrites `rt_intersections.metal`, whose compiled text is still an acceptance gate (decision D22). Ticket 81 does it, and it waits for the owner and for tickets 65 and 95b; this bug does not need to wait. If D22 = B is confirmed before this ticket starts, do step 4 of ticket 81 here instead of step 2: the test is the same and the three expressions are not written a third time.

## Removable
Nothing yet: the third copy exists already (`shaders/shadow_receiver_own.h:27-34`). This ticket corrects three arguments in it; ticket 81 removes the copies.

## Callers, dependencies, risks
- D01: this ticket changes images on purpose, so it starts after the F17 identity gates are closed.
- Callers: `shadow_surface_guides` and `shadow_receiver_pack` (guide producers), then `shadow_csm_pcss`.
- The guide kernels gain one branch per sampled texture, only for a transmissive receiver.
- The stand-in header is test support. It must stay small: declare only what the included headers use. Ticket 81 reuses it; ticket 06 has a similar need for `bsdf.h` and may adopt the same file.
- No layout, binding or pipeline name changes.

## Metrics
Initial: three of three slots at the wrong uv in the counterexample. Target: zero. Cost: at most three more transform evaluations per transmissive receiver pixel (counted from the source, no time claimed).

## Steps
### Step 1 — Compile the header on the CPU and record the uvs
- **Do:** add `tests/msl_shim/metal_stdlib` (from `../proofs/L08-metal-shim/metal_stdlib`: empty `device` and `thread`, `float2`, `float3`, `half`, `saturate`, `level`, a sampler and a texture whose `sample` stores the uv it receives). Include the standard headers before defining `thread`. Add `tests/test_receiver_own_uv.cpp`, which includes `texture_transform_core.h` and `shadow_receiver_own.h` through the shim directory, and register it for that file only.
- **Red:** `rf.22.receiver_uses_the_caster_uv` reports (0.25, 0.5) instead of (0.35, 0.5), (0.45, 0.5) and (0.55, 0.5).
- **Green:** `rf.22.identity_without_transform` already passes.
- **Stop if:** the shim needs a change in a product header, or leaks into other test files.

### Step 2 — Apply the slot transforms
- **Do:** edit the three samples and add the include.
- **Red:** the test of step 1.
- **Green:** both tests pass; `metal_syntax_check` passes on macOS.
- **Stop if:** a scene without per-slot transforms changes any pixel (RF22-2).

## Verification
- Regression: the whole test suite; the F15 glass receiver scenes.
- Counterexample: the material above; negative control: raw uv.
- Formal: not needed. The equality "receiver uv = caster uv" is checked by value for the three slots; the assumption is that both read the same material record.
- Device (coordinator): API validation; RF22-1 on a glass receiver scene extended with per-slot transforms; RF22-2 on parent and candidate. The device build is also the only check that the header compiles as Metal.

## Done when
Writer (L0, L1), exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Coordinator (L2, L3): RF22-1 and RF22-2. New base recorded with the tool of ticket 07: sha of the parent and list of the changed captures (only transmissive receivers under CSM with per-slot transforms). Any other changed capture is a failure.

## Rollback
Revert the header. The shim and the test can stay with the expectation inverted, or go together. No data or option depends on them.

## Out of scope
- One shared function for the three copies, and the alpha coverage copies: ticket 81.
- Rotation of layer uvs: ticket 28a.
- Text-scanning tests: ticket 02.

## Cold-read answer key
- Files touched: `shaders/shadow_receiver_own.h`, the shim, the new test, `tests/CMakeLists.txt`.
- First red test: `rf.22.receiver_uses_the_caster_uv`, because the recorded uv is the raw one.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: product headers changed for the shim; any pixel changed without per-slot transforms.
