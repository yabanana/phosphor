# 11: Zero cost without F16 features, runtime activation, function constants, archive

Type: research
Status: resolved (owner items in `00-owner-batch.md`)
Blocked by: none

## Question

How do scenes without blended materials, raster glass, emitters or decals stay
at 0 pixels and 0 ms, how does a feature appear at runtime, and is there room
for the pipelines and constants F16 needs?

## Answer

**Presence is a scene fact.** SceneStore already keeps per-scene counters
maintained by `setMaterial` (`emissiveCount_`, `featureCount_`, `ttCount_`:
`src/renderer/scene_store.cpp:335-353`) and exposes them as queries
(`src/renderer/scene_store.h:162-178`). F16 adds `blendCount_` and
`rasterTransmissionCount_` the same way; emitters and decals are counted by
their own per-frame tables. A new `TransparencyPasses` module exposes a
`version()` that changes when any presence bit flips; it joins the graph key
(`src/app/engine.h:293-316`), like the transmittance-map precedent
(`src/platform/metal/shadow_passes.cpp:281-287`: "absent from the graph (no
empty encoders)").

**Passes absent, not empty.** Transparency, the colour pyramid, the particle
kernels and the decal tile mask are declared only while their feature is
present. A pass that exists always records something: the Transparency pass
runs its initial copy and its resolve even when every transparent is culled.

**Code absent, not branched.** Shader code is behind reserved function
constants whose undefined value is 0 = absent (`shaders/variants.def:22-26`,
generator rule): `TRANSPARENCY` on the visibility object stages (the blend
material pass), `DECALS` on the resolve, guides and overflow pipelines. The
descriptors of scenes without the feature stay byte-identical, so the archive
keys of Sponza D2 do not change (F15 precedent: "keep the generated code of
featureless pipelines byte-stable").

**Constant budget.** Free indices: 3–20 and 28–30. A pipeline carries at most
8 constants (`src/pipeline/pipeline_desc.h:38`); the committed archive script
peaks at 6 per pipeline (`0, 1, 2, 22, 25, 26`), 8 is reachable with a
non-zero salt plus 22, 25, 26, 27; a ninth is dropped silently in release
builds (`src/pipeline/pipeline_desc.cpp:12-17`). F16 adds 28 and 29. The first contract
ticket raises the limit to 12 and makes the overflow a hard error; the key
string changes only for pipelines that use the new slots.

**Runtime activation.** The first blended material, emitter or decal that
appears changes the graph key (one graph compile) and requests pipelines.
While they compile: blended surfaces and particles are not drawn (counted in
the report as deferred draws), decals are not applied; nothing falls back to a
wrong image silently. Pools and tables are allocated when the scene declares
the feature or at first activation, as a counted structure change outside the
measured frames (O7). A hitch test toggles each feature, without `--pipeline-sync` (with it the
compiles run on the render thread by definition); every other F16 capture
uses `--pipeline-sync`.

**Archive.** F15 left 2663 descriptors and 495.9 MB per architecture; the CI
archive of 8 Apple9+ slices is 3.98 GB with its last slice at 3.48 GB against
the 4 GiB fat limit (`docs/F15_HANDOFF.md:190`, commit 06750122). F16 adds
pipelines only by targeted updates from its fixtures. Budget proposed to the
owner: at most +8 % descriptors (about +210) and the last-slice offset below
3.8 GB, measured by the first and the last ticket; above it, the phase stops
and asks.

## Comments

- `--debug-split-encoding` acts only on the indexed "Forward" pass
  (`src/app/engine.cpp:2475`): the split column of the F16 path matrix is N/A
  with this reason; async-compute and graph-transients stay.
- The forced-Apple9 comparison of feature scenes needs `--pipeline-sync`
  (`docs/F15_HANDOFF.md:307-319`): every F16 capture uses it and checks
  `fallbackDraws == 0`.
