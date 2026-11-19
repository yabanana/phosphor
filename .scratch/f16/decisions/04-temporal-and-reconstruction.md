# 04: Transparents and the reconstruction modes (upscale, reactive mask, history)

Type: research + early engine probe (ticket)
Status: resolved (owner 2026-11-19: MetalFX temporal denoised excluded from F16)
Blocked by: none

## Question

Where do transparent surfaces, particles and decals sit relative to the
upscale, what do they write for the temporal reconstruction (motion, reactive
mask, overlay), and which temporal gates apply?

## Facts

- With lighting, atmosphere, fog or clouds on, the HDR chain is Float32 and the
  MetalFX temporal scaler is refused at launch and in the post processor
  (`src/core/launch_options.cpp:1360`,
  `src/platform/metal/post_processor.cpp:83-84`). The lit path reconstructs
  with the native spatial filter (`post_native`, `shaders/post.metal:80-100`)
  or with the MetalFX temporal denoised scaler
  (`src/platform/metal/post_processor.cpp:299-302`). Sponza D2 uses
  `--upscaler native` (`research/f15-d2-scripts/f15_d2_rotation.sh`).
- There is no depth at output resolution after the upscale (code map 2,
  section 2), so a post-upscale transparent pass could not be depth tested
  against the opaque scene at output resolution.
- MetalFX temporal scaler: the only per-pixel history control is the reactive
  mask, 0 = normal, 1 = ignore history, values in between blend; Apple's
  described model is transparents rendered into the jittered input colour
  without depth or motion, optionally flagged in the mask (research note
  `research/refraction-temporal-particles-decals.md` B.1, B.4).
- MetalFX temporal denoised scaler: `transparencyOverlayTexture` is "an overlay
  with your transparent pixels, such as the output of your particle systems",
  "only upscaled and not denoised"; premultiplication, resolution and jitter
  are not documented (B.2, B.4). The engine disables it today
  (`src/platform/metal/metalfx_denoise.cpp:193,567`).
- The reactive mask today: 1 invalid history or background, 0.75 alpha-tested
  or transmissive, 0 stable opaque (`shaders/visibility_resolve.metal:210-217`).
- The custom denoisers reject history on slot, generation, material revision,
  normal, depth, plane distance (`shaders/denoise.metal:120-149`). A decal that
  moves changes albedo, normal and roughness of the guides without changing any
  of those keys except the normal.

## Answer

1. **Before the upscale, in every mode.** The Transparency pass composes at
   render resolution into the HDR chain after the fog composite and before
   post. Transparents write neither depth nor motion.
2. **Native spatial reconstruction (product path, D2).** No history exists
   after the composite: transparents, particles and raster refraction are
   deterministic functions of the frame. Nothing to add; the gate is a clip
   that proves it (item 5).
3. **MetalFX temporal scaler (unlit visibility path only).** The resolve of the
   Transparency pass raises the reactive mask to `max(existing, 1 − T_total)`
   where `T_total` is the product of the layer transmittances, clamped to a
   maximum that the owner batch fixes (recommended 0.9; Apple gives no rule and
   warns against masks tuned for other upscalers, so the value is validated by
   the clip, not assumed).
4. **MetalFX temporal denoised scaler: excluded from F16 (owner, B3).** The
   scaler encodes only under `--metalfx-native-diagnostic`; in every product
   configuration the engine falls back to the custom denoiser and the native
   upscale (`src/platform/metal/metalfx_denoise.cpp:324-334`,
   `src/app/engine.cpp:1824-1827`). Declared: with `--lighting-denoise
   metalfx` transparents composite into the input with reactive 1 and the
   raster transport is refused; the overlay route stays a candidate.
5. **Gates (F13.6 thresholds, unchanged:** `tools/f13_f14_check.py:28-29`**).**
   Three clips, each against a per-frame converged control of the same
   configuration (the control-noise-corrected judge of F15 ticket 13):
   a blended pane and a raster glass under a camera orbit; an emitter under a
   moving light; a decal that appears, moves and disappears (history recovery
   <= 4 frames, residual flicker <= 0.02). Negative controls: the pane clip
   with a one-frame lag of the transparent composite (ghost fraction must
   exceed the bound); a particle seed re-randomised every frame (flicker must
   exceed); a stale decal (the previous frame's decal row applied) (ghost
   fraction must exceed).
6. **Early probe.** The decal clip is the only place where a new signal meets
   existing lighting histories; it runs as soon as the decal function exists,
   before the decal tickets that depend on its outcome. Fallback fixed in
   advance (owner K2): a per-pixel hash of the applied decal rows folded into
   the guide's `materialRevision` (today a global epoch,
   `shaders/visibility_resolve.metal:515`), recomputed in the overflow pack
   from the world position (the pack has no free channel), so the denoisers
   reset where a decal changed.

## Comments

- F8.7 asks to extend the motion-quality suite "quando arrivano ...
  trasparenze (F16)" (`docs/ROADMAP.md:458`): the three clips join that suite.
- `docs/RENDERING_F7_F8.md:47` documents reactive 0.75 for alpha-tested
  materials only; the reactive contract is rewritten there by the ticket that
  changes it.
