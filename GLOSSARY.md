# Phosphor

Native Metal 4 renderer for Apple silicon; a standalone product that other
applications (such as Track Studio) build on. This glossary fixes the words
used for its concepts in plans, tickets, tests and code.

## Materials

**Material description**:
The versioned, renderer-independent record of one material: its base
parameters, the material features it enables and their parameters.
_Avoid_: GPU material, material component (those are representations of it)

**Material feature**:
An optional part of the material model that a material enables, each defined
by a public specification (a glTF `KHR_materials_*` extension) or, where none is
ratified, by a documented Phosphor encoding.
_Avoid_: extension (the glTF file encoding of a feature), effect, lobe

**Lobe**:
One scattering component of the material model with its own angular
distribution: base diffuse, base specular, clearcoat, sheen, specular
transmission, diffuse transmission, subsurface.
_Avoid_: layer, feature

**Feature class**:
The exact set of material features a material uses; materials with the same
feature class are shaded by the same generated shader permutation.
_Avoid_: variant (the forward-pass axes of F3), resolve class (the older
normal-map/emissive tile classes)

**Support report**:
The per-material statement of which features the renderer implements,
approximates or does not support, produced when a scene is loaded.
_Avoid_: warning list

**Layer stack**:
A bounded ordered list of materials blended over one surface by masks, used for
terrain and other complex surfaces.
_Avoid_: lobe, coat, multi-material

**Layer**:
One material of a layer stack together with its blend mask.
_Avoid_: lobe, feature

## Rendering structure

**Visibility buffer**:
The per-pixel identifier image (instance / meshlet candidate and triangle) that
the opaque and alpha-tested geometry is rasterised into; materials and lighting
are evaluated afterwards from it.
_Avoid_: G-buffer (the engine has guide textures, not a G-buffer), ID buffer

**Indexed overflow fallback**:
The indexed draw of the whole scene that replaces the meshlet draws in a frame
whose meshlet candidates exceed their capacity; it must produce the same
signals as the meshlet path.
_Avoid_: overflow (alone: see blending-array overflow), fallback path

**Reactive mask**:
The per-pixel value in [0, 1] given to a temporal upscaler: 0 keeps its normal
history behaviour, 1 ignores the history.
_Avoid_: transparency mask, motion mask

## Transparency

**Blended surface**:
A surface whose material has `alphaMode BLEND`: its alpha is coverage, it is
not in the visibility buffer and it is composited by the Transparency pass.
_Avoid_: transparent object (too wide), translucent, glass (glass is a
transmissive surface, blended or not)

**Transmissive surface**:
A surface whose material enables the specular transmission feature; it is
rendered by the ray-traced transport (in the visibility buffer) or by the
raster transport (in the Transparency pass).
_Avoid_: transparent, blended (a transmissive surface need not be blended)

**Raster transport**:
The rendering of specular transmission from one sample of the opaque colour
pyramid at the projected exit point, with a thickness hint; the declared
approximation used when a transmissive surface is drawn in the Transparency
pass.
_Avoid_: screen-space refraction (names a family, not the declared model),
second glass model

**Opaque colour pyramid**:
The mip chain of the lit, fogged opaque image of the current frame that the
raster transport samples.
_Avoid_: scene colour copy, refraction buffer

**Transparency pass**:
The raster pass after the fog composite that draws blended surfaces,
transmissive surfaces on the raster transport and particles into the per-pixel
blending array and resolves it over the opaque image.
_Avoid_: forward pass, OIT pass, translucent pass

**Blending array**:
The per-pixel array of rows, kept sorted front to back in tile memory, that the
Transparency pass fills and resolves (multi-layer alpha blending).
_Avoid_: A-buffer, layer buffer

**Blending row**:
One entry of the blending array: premultiplied colour, transmittance and depth.
_Avoid_: layer (a layer is a material of a layer stack), fragment, node

**Blending-array overflow**:
The state of a pixel that received more fragments than its blending array has
rows; the two farthest rows are merged and the pixel is counted.
_Avoid_: overflow (alone), layer overflow

## Particles and decals

**Emitter**:
The scene component that creates particles: its shape, rate, lifetime and
appearance parameters and its seed.
_Avoid_: particle system (the whole subsystem), effect

**Particle pool**:
The fixed-capacity GPU storage of every live particle of the scene, in a
stable order.
_Avoid_: particle buffer, alive list

**Decal**:
A box-shaped projector that modifies the material parameters (base colour,
normal, roughness, metallic, occlusion, emission) of the opaque surfaces
inside it before lighting.
_Avoid_: sticker, projected texture, mesh decal

**Decal tile mask**:
The per-screen-tile bit mask of the decals whose projected box may cover the
tile.
_Avoid_: decal cluster, decal list

## Consumers

**Track Studio case**:
The six Open Chess Set materials (two pawn tops with specular transmission,
two kings and two queens with subsurface scattering) that Track Studio reported
as rendered incompletely; a requirement and test case for Phosphor.
_Avoid_: Track Studio materials, REA materials
