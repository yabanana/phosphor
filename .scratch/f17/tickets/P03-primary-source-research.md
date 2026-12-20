```json plan-ticket
{
 "id": "P03",
 "title": "Primary-source research: bloom, depth of field, motion blur, colour pipeline, pass fusion on TBDR",
 "epic": "F17.P",
 "kind": "planning",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "planning",
 "owns": [
  ".scratch/f17/research/bloom.md",
  ".scratch/f17/research/depth-of-field.md",
  ".scratch/f17/research/motion-blur.md",
  ".scratch/f17/research/colour-pipeline.md",
  ".scratch/f17/research/tbdr-fusion.md",
  "docs/RESEARCH_REFERENCES.md"
 ],
 "tests": [],
 "gates": [],
 "state": "draft"
}
```

## Objective
Five research notes in `.scratch/f17/research/`, each a list of claims with the primary source, the page or timestamp and the
exact formula or constant quoted, plus new `[Rn]` keys in `docs/RESEARCH_REFERENCES.md`.

## Steps
### Step 1 — Bloom
- **Do:** Collect the energy-conserving formulations (normalised downsample and upsample kernels, mix instead of add, no
  threshold), the firefly treatments and what each does to the energy, border handling, the single-pass downsampler [R20].
  Two more headings in `bloom.md`: "Sub-pixel flicker bound" (the relative peak-to-peak modulation of a small highlight
  that a primary source accepts, or the sentence that none exists: the source of gate BLM-8, tickets 10 and 16), and the
  confirmation or replacement of the equal level weights 1/L and of the dirt mapping of decision D04 (tickets 10, 11, 14).
- **Green:** `bloom.md` gives every kernel as explicit weights that sum to 1 and states for each firefly treatment whether the
  impulse energy is preserved.

### Step 2 — Depth of field
- **Do:** Collect the thin-lens circle of confusion with its sign convention, near/far separation, gather and scatter-as-gather
  weights, the known failure cases (thin foreground occluders, near-field over in-focus background, bright highlights), aperture
  shapes, and how published pipelines order depth of field and temporal upscaling.
- **Green:** `depth-of-field.md` states the formula with units and lists each failure case with the technique that addresses it.

### Step 3 — Motion blur
- **Do:** Collect the reconstruction filters built on tile-maximum and neighbour-maximum velocity, their depth and velocity
  weights, shutter conventions (interval position and length), and their failure cases (rotation, disocclusion, thin objects).
- **Green:** `motion-blur.md` gives the weights of each filter as formulas and the sample counts the sources report.

### Step 4 — Colour pipeline
- **Do:** Collect 3D LUT practice (size, shaper function, interpolation and its error), grading before or after the tone curve,
  SDR and EDR output on Apple displays (headroom query, pixel formats, transfer functions), film grain models, lateral chromatic
  aberration and natural vignetting. Verify [R19] and [R20] against their sources. Confirm or correct, with the published
  text: the `.cube` grammar of tickets 40 and 41 (keyword list, size range, meaning of `DOMAIN_MIN`/`DOMAIN_MAX`; open item
  G12), the constants `POST_CA_MAX_SCALE` 0.01 and `POST_GRAIN_MAX_AMPLITUDE` 0.25 and the parabola of decision D12
  (tickets 43 and 46; open item G4), and the test look of ticket 40 (`LOOK_SATURATION` 0.8, `LOOK_OFFSET` (0.03, 0, −0.03)).
- **Green:** `colour-pipeline.md` names the Apple API for each output property and quotes its documentation.

### Step 5 — Fusion on tile-based GPUs
- **Do:** Collect what Apple documents about fusing full-screen work (tile shaders, imageblocks, fused render passes versus
  compute), with the limits that apply to post chains. A heading "Accuracy of log2 and exp2": the error bounds in ulp
  that the Metal Shading Language specification states, and whether they hold for a fast-math library (the source of the
  three ulp numbers of gate FUS-1, tickets 51, 53 and 54; without it ticket 54 stops at step 1).
- **Green:** `tbdr-fusion.md` separates documented behaviour from hypotheses; every hypothesis names the spike of ticket P09
  that would measure it.

### Step 6 — Register the sources
- **Do:** Add each source used to `docs/RESEARCH_REFERENCES.md` with a new key, marked as verified or to verify.
- **Green:** every key cited in a research note exists in the bibliography.

## Done when
No claim in the five notes lacks a source location, and no hardware number is stated that was not measured by this project.

## Out of scope
Choosing among the techniques (ticket P05). Measuring anything (ticket P09).
