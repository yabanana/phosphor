```json plan-ticket
{
 "id": "35",
 "title": "Motion blur scenes, portable part: the six scene descriptions as functions of scene time and the bench class built from them",
 "epic": "F17.3",
 "kind": "fixture",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "tests/f17/35.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_35_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D09",
  "D10",
  "D15",
  "D20"
 ],
 "lane": "motion-blur",
 "owns": [
  "src/testbench/post_motion_fixtures.h",
  "tests/f17/test_post_motion_fixtures.cpp",
  "tests/f17/35.cmake"
 ],
 "anchors": [
  {
   "file": "src/testbench/testbench.h",
   "find": "virtual bool scriptedCamera(double t, glm::vec3& position, glm::vec3& target, bool& cut) const {",
   "why": "what a scripted camera cut is: the bench sets cut on the frame its script teleports the camera"
  },
  {
   "file": "src/testbench/testbench.h",
   "find": "virtual void update(float dt, ECS& ecs) = 0;",
   "why": "how a bench animates: it changes TransformComponent values in update and calls updateMatrix"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "scripted = activeBench_->scriptedCamera(sceneTime_ + dt, pos, target, scriptedCut);",
   "why": "the time the engine asks the camera for: the scene time after this frame's step"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "const float simDt = options_.fixedTimestep ? 1.0f / 60.0f : measuredDt;",
   "why": "how scene time advances: one float step of 1/60 s per frame under --fixed-timestep"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "const bool viewCameraCut=scriptedCut || (hizHistory().valid &&",
   "why": "a scripted cut, or a jump the engine detects itself, becomes the camera cut that invalidates the history"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "if (!referenceStart)",
   "why": "--settled-reference N passes a zero step on every presented frame that does not start a group: the existing way to hold the scene clock"
  },
  {
   "file": "src/testbench/torus_demo.cpp",
   "find": "rotationAngle_ += dt * 0.5f; // radians per second",
   "why": "the existing example of a bench that spins an entity from its update"
  },
  {
   "file": "src/scene/procedural.h",
   "find": "// Axis-aligned cube centered at origin, side length = 2 * halfExtent.",
   "why": "generateCube(0.5f) is a cube of side 1: a box of half extent h needs the scale 2*h (review finding 35-r1 M1)"
  }
 ],
 "tests": [
  {
   "id": "F17 35: fixture names round-trip",
   "level": "L1",
   "mutant": "return Fixture::Camera for the name mb-spin: fixtureName(*fixtureFromName(\"mb-spin\")) is mb-camera instead of mb-spin"
  },
  {
   "id": "F17 35: object fixture image speed",
   "level": "L1",
   "mutant": "move the object at 6 m/s instead of 12 m/s: the image speed is 15.588 pixels per frame instead of 31.177"
  },
  {
   "id": "F17 35: camera fixture parallax",
   "level": "L1",
   "mutant": "put the near row at z = -4 with the pickets: the near image speed is 7.794 pixels per frame instead of 20.785"
  },
  {
   "id": "F17 35: spin rate and the stated arc error",
   "level": "L1",
   "mutant": "return only the tangential term from spinEndError: the value for the fixture is 0.0558 pixels instead of 1.0667"
  },
  {
   "id": "F17 35: disocclusion pole is static and nearer than the movers",
   "level": "L1",
   "mutant": "make the pole a mover so that it animates with the movers: moverCount(Disocclusion) is 10 instead of 9 and staticBoxes(Disocclusion).size() is 18 instead of 19"
  },
  {
   "id": "F17 35: cut flag on exactly one frame",
   "level": "L1",
   "mutant": "test only t >= kCutTime: the flag is true on 18 of the 30 frames (12 to 29) instead of on frame 12 alone"
  },
  {
   "id": "F17 35: paused camera moves with the update count",
   "level": "L1",
   "mutant": "key the paused camera on t instead of the update count: the poses for counts 5 and 6 at the same t are equal"
  },
  {
   "id": "F17 35: every scene fixes its camera, light and size",
   "level": "L1",
   "mutant": "return an intensity of 0 from sceneLight(): the case reads 0 instead of 3 and a scene would render black under --lighting legacy"
  },
  {
   "id": "F17 35: box model matrix and the static box lists",
   "level": "L1",
   "mutant": "scale a box by its half extent instead of twice its half extent in boxModel: the corner (0.5, 0.5, 0.5) of picket 0 maps to (-7.875, 2.25, -3.875) instead of (-7.75, 3, -3.75)"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
Six small scenes exercise the motion blur against ground truth: every pose is a typed function of the scene time, so that the
accumulation reference of ticket 09e can render any sub-frame; each scene states its image-space speeds, and one bench class
turns a description into entities. Ticket 35b plugs the six scenes into the scene host of ticket 08c.

## Contracts
Decision D15 (tier B: the engine's own accumulation at sampled times inside the shutter interval is the reference), D09
(no blur on a camera cut, with a zero frame time), D10 as amended (object motion and camera motion are separated by scenes:
`mb-object`, `mb-spin` and `mb-disocclusion` have a static camera and moving objects, `mb-camera`, `mb-cut` and `mb-paused`
a moving camera and static objects) and D20 with conventions rules R5 and R8 (named scenes of one bench; a scene fixes its
geometry, materials, lights, camera pose, motion script and seed; the resolution, the field of view and the lens are
those of the run's options, which every runner key states). Facts read in the source on 2026-12-13 (the anchors): a bench animates by
changing `TransformComponent` in `update(float dt, ECS&)`; under `--fixed-timestep` every frame advances the scene time by
the float `1.0f / 60.0f`; the engine asks `scriptedCamera` for the time after the step; `cut = true` from the script (or a
jump of more than 4 m, or a turn of more than 25°, `python3 -c "import math;print(math.degrees(math.acos(0.9063)))"` →
`25.00105569389883`) invalidates the history; `--settled-reference N` (16 ≤ N ≤ 64) presents N frames per group and passes a
zero step on all but the first; the launcher accepts it only with `--fixed-timestep`, `--upscaler temporal`, one view,
`--warmup 0`, a fixed resolution and `--frames` (its message: `Settled reference requires fixed timestep, temporal
upscaling, one view, zero warmup and fixed resolution`, `src/core/launch_options.cpp`: the condition is
`out.settledReference > 1 && (!out.temporalUpscale || !out.fixedTimestep || out.warmup != 0 || out.dynamicResolution ||
out.resolutionScript || out.temporalViews != 1 || !out.benchmark())`), and it resets the history on the first frame of every
group. So the paused clip can only run with the temporal scaler: open item M9 is a fact of the parser, not a choice.

Camera intrinsics of every fixture: 1280 × 720, vertical field of view 60°, so the focal length is
`F = 360 / tan(30°)` = 623.538290724796 pixels and a point at distance z moving sideways by `u` metres per frame moves
`F · u / z` pixels per frame (`python3 -c "import math;print(360/math.tan(math.radians(30)))"`). World: Y up, the default
view looks along −Z. `kStep` = 1/60 s. What a scene fixes, the same for the six: one directional light `sceneLight()`
(direction `normalize(-0.5, -1, -0.5)`, colour (1, 0.95, 0.9), intensity 3: the light of `src/testbench/torus_demo.cpp`),
the geometry and the motion script of the table below, and no seed: no scene uses a random number. What the RUN fixes
(rule R8; the host of ticket 08c overrides neither): the resolution and the field of view. `kWidth`, `kHeight` and
`kFovYDegrees` are the values the pixel numbers of this ticket are computed for; the keys of ticket 37 and the smoke
gates of tickets 35b and 36 state them as `--resolution 1280x720 --fov-y 60` (60° is also the engine's default camera,
`std::make_unique<Camera>(glm::radians(60.0f), …` in `src/app/engine.cpp`); the cost key of ticket 37 runs the same
scene at 3840 × 2160, where every pixel number of this ticket is multiplied by 3. No lens: depth of field is off in every
motion blur key.

**File `src/testbench/post_motion_fixtures.h`** (header-only, portable, `namespace phosphor::post_motion`):
```
enum class Fixture : u8 { Object, Camera, Spin, Disocclusion, Cut, Paused };
struct Box        { glm::vec3 centre, halfExtent, color; };
struct CameraPose { glm::vec3 position, target; bool cut; };
struct Light      { glm::vec3 direction, color; float intensity; };
inline constexpr u32 kWidth = 1280, kHeight = 720;
inline constexpr float kFovYDegrees = 60.0f;
Light sceneLight();                                         // the one directional light of every scene
inline constexpr double kStep = 1.0 / 60.0;
inline constexpr double kCutTime = 12.5 / 60.0;
const char *fixtureName(Fixture f);                         // mb-object, mb-camera, mb-spin, mb-disocclusion, mb-cut, mb-paused
std::optional<Fixture> fixtureFromName(std::string_view name);
std::vector<Box> staticBoxes(Fixture f);
u32 moverCount(Fixture f);
Box moverBox(Fixture f, u32 index);                         // the mover at t = 0: centre = position(0), halfExtent and colour of the table
glm::mat4 boxModel(const Box &box);                         // translate(centre) * scale(2 * halfExtent): unit cube -> box
glm::mat4 moverTransform(Fixture f, u32 index, double t);   // full model matrix at scene time t (seconds), scale included
CameraPose cameraPose(Fixture f, double t, u64 updates);    // `updates` = update calls completed before the camera is asked; only Paused reads it
double spinEndError(double radiusPx, double anglePerFrame, double shutter);
class PostMotionFixtureBench;                               // a TestBench built from the functions above
```
Every function of the block, `sceneLight` included, is defined `inline` in the header (header-only: the test and the six
`mb-*.h` of ticket 35b include it, so a non-inline definition would be defined twice). `moverBox(f, i).centre` is the
translation of the mover at t = 0, the translation column of `moverTransform(f, i, 0)` (cold read 35-r2: not the
origin): (−3, 1.5, 0) and (−3, 2.85, 0) for `mb-object`, (0, 1.5, 0) for `mb-spin`, (−6 + i, 1.5, −1) for
`mb-disocclusion`. `moverTransform` builds its translation from the path of the table (absolute, `position(t)`), never as
`centre` plus an offset; it reads only the half extent of `moverBox`. No ticket other than 35 reads `moverBox`
(`rg -l 'moverBox' .scratch/f17/tickets` lists only this ticket).
Includes of the header: `testbench/testbench.h`, `core/types.h`, `scene/components.h`, `scene/ecs.h`,
`scene/procedural.h`, `scene/texture_manager.h`, `renderer/gpu_scene.h` (the includes of `src/testbench/torus_demo.h`
and `torus_demo.cpp`, all in `phosphor_core`), `<glm/glm.hpp>`, `<glm/gtc/matrix_transform.hpp>`,
`<glm/gtc/quaternion.hpp>`, `<cmath>`, `<optional>`, `<string_view>`, `<vector>`.
Every box is the mesh `ProceduralMeshes::generateCube(0.5f)`, a cube of side 1 (last anchor: "side length = 2 *
halfExtent"), with the model matrix `boxModel(box)` = `translate(box.centre) · scale(2.0f · box.halfExtent)`: the scale
of a box is TWICE its half extent (review finding 35-r1 M1; with `scale = halfExtent` every object would be half its
size and no description test would see it). `boxModel` is the one place that holds the factor: the bench sets
`TransformComponent::position = box.centre` and `scale = 2.0f · box.halfExtent` for a static box and decomposes nothing
else, and `moverTransform(f, i, t)` = `translate(position(t)) · rotate(angle(t), +Z) · scale(2.0f · moverBox(f, i).halfExtent)`
includes it. Material: `MaterialComponent::baseColorFactor` = the box colour, metallic 0, roughness 0.8, the default
textures (the pattern of `src/testbench/torus_demo.cpp`). Common static content
`pickets`: 17 boxes with half extent (0.25, 1.5, 0.25) and centre (−8 + i, 1.5, −4), i = 0 … 16, colour (0.9, 0.9, 0.9)
for even i and (0.1, 0.1, 0.1) for odd i; and a ground box with half extent (20, 0.05, 20), centre (0, −0.05, 0), colour
(0.4, 0.4, 0.4). The sky shows between and above the pickets. Default camera: position (0, 1.5, 4), target (0, 1.5, 0),
`cut = false`.
`staticBoxes(f)` returns, in this order: the 17 pickets (i = 0 … 16), the ground, then the boxes of the second column of
the table in the order written there. Sizes: 18 for `Object`, `Spin` and `Cut`; 23 for `Camera` and `Paused`; 19 for
`Disocclusion` (`python3 -c "print(17+1, 17+1+5, 17+1+1)"` → `18 23 19`). Tickets 36 and 37 rely on the first 18
entries being "the pickets and the ground, nothing else".

| fixture | static boxes besides pickets and ground | movers (transform at time t) | camera | image speed, pixels per frame → blur vector at shutter 0.5 |
|---|---|---|---|---|
| `mb-object` | none | mover 0, the object: half extent 0.5, colour (1, 0.3, 0.1), translation to (−3 + 12t, 1.5, 0); mover 1, the marker: half extent (0.02, 0.02, 0.002), colour (1, 1, 1), translation to (−3 + 12t, 2.85, 0) | default | 12 m/s at 4 m: 31.1769 → 15.5885 |
| `mb-camera` | near row: 5 boxes, half extent (0.15, 0.75, 0.15), centre (x, 0.75, 1) for x = −2 … 2, colour (0.2, 0.5, 0.9) | none | position (x(t), 1.5, 4) with the triangle path below, target = position + (0, 0, −1) | near row at 3 m: 20.7846 → 10.3923; pickets at 8 m: 7.7942 → 3.8971 |
| `mb-spin` | none | one box, half extent (1, 0.1, 0.05), colour (1, 0.9, 0.2): translation to (0, 1.5, 0) times a rotation about +Z by `4π·t` radians (12° per frame) | default | tip at radius 1 m = 155.8846 pixels: chord per frame 32.5887 → 16.2944 |
| `mb-disocclusion` | pole: half extent (0.1, 1.5, 0.1), centre (0, 1.5, 1), colour (0.1, 0.6, 0.2) | 9 boxes, half extent (0.25, 1, 0.05), colour (0.9, 0.2, 0.2) for even i and (0.9, 0.9, 0.2) for odd i: translation to (−6 + i + 10t, 1.5, −1) | default | movers at 5 m: 20.7846 → 10.3923; the pole (3 m, 41.57 pixels wide) does not move |
| `mb-cut` | none | none | position (0, 1.5, 4); yaw `ψ(t) = 120°·t`, plus 90° when `t ≥ kCutTime`; target = position + (sin ψ, 0, −cos ψ); `cut = (t ≥ kCutTime && t − kStep < kCutTime)` | pan of 2° per frame at the image centre: 21.7744 → 10.8872 |
| `mb-paused` | the near row of `mb-camera` | none | position (−1.5 + 0.02·updates, 1.5, 4), target = position + (0, 0, −1); `t` is not read | near row: 4.1569 per presented frame; the blur vector must be 0 because the frame time is 0 |

Speeds computed by
`python3 -c "import math;f=360/math.tan(math.radians(30));print(f*(12/60)/4, f*0.1/3, f*0.1/8, 2*f/4*math.sin(math.radians(6)), f*(10/60)/5, f*0.2/3, f*math.tan(math.radians(2)), f*0.02/3)"`
→ `31.1769145362398 20.78460969082653 7.79422863405995 32.58874965900113 20.78460969082653 41.56921938165306
21.77443691967898 4.156921938165307`; each blur vector is half of its speed, so every half-spread (a quarter of the speed)
is between the floor 0.5 and the default maximum radius `R` = 32 pixels and no vector reaches the clamp `2R` = 64 (decision
D09 as amended 2026-12-17: `R` is the half-spread).
**These speeds are those of the box centre planes** (review finding 35-r2 m1); the tests above pin them in that form. The
camera sees the front faces, nearer by the half extent in z: the object at 3.5 m, the near row at 2.85 m, the pickets at
7.75 m, the disocclusion movers at 4.95 m and the pole at 2.9 m, whose image speeds are
`python3 -I -c "import math;F=360/math.tan(math.radians(30));print(F*0.2/3.5, F*0.1/2.85, F*0.1/7.75, F*(10/60)/4.95, F*0.2/2.9, 360-F*0.5/3.5, 360-F*1.5/7.75, 360-F*1.35/4)"`
→ `35.63075946998834 21.87853651665951 8.045655364190916 20.99455524325912 43.0026407396411 270.92310132502917
239.31516953713626 149.55582688038135` (object, near row, pickets and movers in pixels per frame; the pole's width in
pixels; the top rows of the object's and the pickets' front faces and the marker's row). A ticket that compares an image
with a closed form (tickets 36, 37 and 38b) uses the front-face distance of the surface it measures; at 3840 × 2160 the
near row's front face moves `3 · 21.8785` = 65.64 pixels per frame, a blur vector of 32.82 pixels, below `2R` = 64.

**The camera path of `mb-camera` is periodic** (review findings 37-r1 M1 and 38-r1 M2: with the unbounded path
`−1.5 + 6t` the near row left the view at frame 67 and the pickets at frame 179, so a run of 420 frames timed an empty
image). With `p = t − floor(t)`: `x(t) = −1.5 + 6·p` for `p < 0.5` and `x(t) = 4.5 − 6·p` otherwise: the camera goes
from −1.5 m to +1.5 m in half a second and back, at 6 m/s in both halves, for ever. For `t < 0.5` it is the path
`−1.5 + 6t` every gate uses (capture frame 3 is at t = 4/60, x = −1.1). The speed is 0.1 m per frame on every frame, the
turn included (the two poses around a turn are symmetric about it), and the jump test of the engine (4 m, 25°) never
fires. `cut` is always false.

**The movers of `mb-object` and `mb-disocclusion` are NOT periodic** (cold read 35-r2): their paths are the unbounded
lines of the table, valid for the runs that capture them. Those runs (tickets 35b, 37, 38) capture these two scenes only
at ordinary frame 3 (t = 4/60) or in its accumulation reference (group 3: ticket 09e puts sub-frame i at
`kStep · (4 + o(i))` with `|o(i)| < 0.25` at shutter 0.5, so t lies in [3.75/60, 4.25/60]; the smoke MBL-S6 of 35b is
group 3 with 4 sub-frames), and the longest of their runs is the `--frames 20` of `BASE` in ticket 35b (last frame 19,
t = 20/60; the reference runs present 256 frames but their scene time stops at group 3); the
420-frame cost key runs `mb-camera` only. Columns at 1280 × 720 (`c = 640 + F·x/z`, front faces: object 3.5 m, marker
4 m, movers 4.95 m, pole 2.9 m):
`python3 -I -c "import math;F=360/math.tan(math.radians(30));c=lambda x,z:640+F*x/z;ts=(3.75/60,4/60,4.25/60,20/60);print([(round(c(-3.5+12*t,3.5),1),round(c(-2.5+12*t,3.5),1),round(c(-3+12*t,4),1)) for t in ts]);print([[i for i in range(9) if c(-6+i+10*t+0.25,4.95)>0 and c(-6+i+10*t-0.25,4.95)<1280] for t in ts]);print([[i for i in range(9) if c(-6+i+10*t-0.25,4.95)<c(0.1,2.9) and c(-6+i+10*t+0.25,4.95)>c(-0.1,2.9)] for t in ts]);print(min(k for k in range(200) if c(-3.5+12*(k+1)/60,3.5)>=1280), min(k for k in range(200) if all(c(-6+i+10*(k+1)/60-0.25,4.95)>=1280 for i in range(9))))"`
→ `[(150.1, 328.2, 289.3), (159.0, 337.1, 297.1), (167.9, 346.0, 304.8), (729.1, 907.2, 795.9)]`,
`[[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 2, 3, 4, 5, 6, 7]]`,
`[[5], [5], [5], [3]]`, `35 67`: at every capture time and on the last frame of every run the object (left and right
edge of its front face) and the marker are inside the 1280 columns, at least eight of the nine disocclusion movers are in
view (mover 0 enters at the end of the shutter of frame 3), and one mover (5 at frame 3) passes behind the pole, which
is what the `blur-depth` control of ticket 37 needs. The object leaves the view at frame 35 and the last disocclusion
mover at frame 67: a ticket that captures these scenes after frame 34 must first make their paths periodic here.

**The marker of `mb-object`** (review finding 37-r1 M3, decision D15: "a point in constant motion is a segment of the
length D10 predicts"). Mover 1 is a small white plate that moves with the object, 1.35 m above the camera height, in front
of the sky: its footprint is a square of 6.24 pixels at row 149.6, 93 rows above the top of the pickets' centre plane
(row 243.1; 89.8 rows above their front face, row 239.3) and 132 rows above the top of the object's centre plane (row 282.1;
121.4 rows above its front face, row 270.9), and at capture frame 3 its centre is at column 297.05
(`python3 -I -c "import math;F=360/math.tan(math.radians(30));print(F*0.04/4, 360-F*1.35/4, 640+F*(-2.2)/4, 360-F*1.5/8, 360-F*0.5/4)"`
→ `6.23538290724796 149.55582688038135 297.0539401013622 243.08657048910075 282.0577136594005`). In the accumulation
reference of `mb-object` it is a horizontal segment of length `0.5 · 31.1769` = 15.588 pixels on the uniform sky, which
the evaluator of ticket 37 measures with `validate_segment` of ticket 09d. It is 0.004 m thick so that only its front face
is seen; the plate faces +Z, towards the camera, and the light reaches that face (`−direction · (0, 0, 1)` =
`python3 -c "import math;print(0.5/math.sqrt(1.5))"` → `0.4082482904638631` > 0).

**The spin error (the stated bound of gate MBL-3).** A point at radius ρ (pixels) turning by Θ radians per frame has the
blur vector `s · chord`, with chord = `2ρ·sin(Θ/2)`, where the true path over the shutter is an arc of length `s·ρ·Θ`: the
filter under-estimates the length by the factor `sin(Θ/2) / (Θ/2)`. The largest distance between a filter sample and the
true position is at the end of the shutter interval:
`radial = ρ·(s·sin²(Θ/2) + 1 − cos(s·Θ/2))`, `tangential = ρ·((s/2)·sin Θ − sin(s·Θ/2))`,
`spinEndError(ρ, Θ, s) = hypot(radial, tangential)`. For the fixture (ρ = 155.884572681199, Θ = 12°, s = 0.5):
`python3 -c "import math;r=360/math.tan(math.radians(30))/4;T=math.radians(12);s=0.5;a=r*(s*math.sin(T/2)**2+1-math.cos(s*T/2));b=r*((s/2)*math.sin(T)-math.sin(s*T/2));print(math.sin(T/2)/(T/2),a,b,math.hypot(a,b))"`
→ `0.9981732973707995 1.0652473695751041 -0.05581190515523349 1.0667084546134127`: the blur is 0.18 % short and no sample
is more than 1.0667 pixels from the true arc.

**`PostMotionFixtureBench`** (inline in the header, derives from `TestBench`; constructor
`explicit PostMotionFixtureBench(Fixture f)`): `setup` calls `textures.createDefaultTextures()`, creates one entity per
static box (`boxModel`) and per mover and one entity with a `LightComponent` (`LightType::Directional`, colour and intensity of
`sceneLight()`) whose `TransformComponent::rotation` is `glm::quatLookAt(sceneLight().direction, glm::vec3(0, 1, 0))`; `update(dt, ecs)` adds `double(dt)` to its time, increments its update count and writes
`moverTransform(f, i, time)` into each mover's `TransformComponent` through mutable access, then `updateMatrix`; a mover's
position, rotation and scale are set from the same translation and angle the function uses, never accumulated per frame;
`scriptedCamera(t, position, target, cut)` returns `cameraPose(f, t, updates)` and `true`, where `updates` is the number
of `update` calls completed before the camera is asked — the engine asks the camera before the bench update of the same
frame (`src/app/engine.cpp`, third anchor), so on presented frame `k` the count is `k`, the frame index, and the paused
camera is at `−1.5 + 0.02·k`; `getDefaultCamera` returns `CameraSetup{position (0, 1.5, 4), target (0, 1.5, 0),
distance 4 (the length of position − target), orbit false}`; `getName` returns `fixtureName(f)`.
Instance flags and lifetime (cold read 35-r2, the pattern of `src/testbench/torus_demo.cpp`): every box entity gets
`setVisible(true)`; `setStatic(true)` for the static boxes of `staticBoxes(f)` and `setStatic(false)` for the movers;
`setCastsShadows(true)` for every box except the ground, which gets `setCastsShadows(false)` (the torus casts, its ground
plane does not). `isStatic()` is read by no file of `src/` outside `src/scene/components.h`, so the static flag changes
no image; the shadow flag matters only when a run enables shadows, and the reference of ticket 09e renders with the same
flags. A mover entity is created with `position = moverBox(f, i).centre`, the identity rotation and
`scale = 2.0f · moverBox(f, i).halfExtent` (its transform at t = 0) and is then written only by `update`. The bench
stores every created entity id in `entities_` and the mover ids in `movers_` (index i = mover i); `teardown(ecs,
gpuScene)` destroys every entity of `entities_` with `ecs.destroyEntity`, clears both lists and resets the time to 0 and
the update count to 0, like `TorusDemo::teardown` (`gpuScene` unused).

Stub values (step 1 creates every declaration with a stub body, so that the red run builds): `fixtureName` returns `""`;
`fixtureFromName` returns `std::nullopt`; `staticBoxes` an empty vector; `moverCount` 0; `moverBox` a zero `Box`;
`boxModel` and `moverTransform` the identity; `cameraPose` `{(0, 0, 0), (0, 0, 0), false}`; `spinEndError` `-1.0`; `sceneLight` a zero
`Light`. The bench class is added in step 3 (a class has no value to fail by; its check is the build of `phosphor_tests`,
whose test file includes the header, and ticket 35b). `{SYNTAX}` does not compile this header: it type-checks only
`src/platform/metal/*.cpp`, `src/app/*.cpp`, `src/imgui/*.cpp` and `src/main.cpp` (`cmake/MetalSyntaxCheck.cmake`, the
glob `PHOSPHOR_METAL_HOST_SOURCES`; `tools/syntax_check_macos.sh`, its `for f in` loop), and ticket 35 touches none of them,
so ticket 35 does not run it.

## Steps
### Step 1 — Stub header and tests (red by value)
- **Do:** Create `src/testbench/post_motion_fixtures.h` with the declarations of Contracts up to `spinEndError` and the stub
  bodies of "Stub values". Write `tests/f17/35.cmake` with `f17_add_doctest(35 test_post_motion_fixtures.cpp)` (ctest
  `f17_35_doctest`) and `tests/f17/test_post_motion_fixtures.cpp` with the nine cases of the JSON block. The name case
  requires `fixtureFromName(n).has_value()` for the six names before it compares. Every case that indexes
  `staticBoxes(f)` first `REQUIRE`s its size (the sizes of the command above), and the object case `REQUIRE`s
  `moverCount(Object) == 2` before it reads mover 1: against the stub's empty vector the case then ends at a failed
  `REQUIRE` instead of indexing out of range. Image speeds (object, camera and disocclusion cases; the spin case checks
  its angle instead) are computed in the test from the poses at t = 0 and t = `kStep` with the pinhole formula
  `F · Δx / z`, the test typing only `F` (from the command above), never a distance: Δx is the change of x of the
  translation column of `moverTransform(f, i, t)` for a mover, or of `cameraPose(f, t, 0).position` for the camera case;
  z = `cameraPose(f, 0, 0).position.z` minus the box's centre z, read from `staticBoxes(f)[k].centre.z` for a static box
  or from the z of the translation column of `moverTransform(f, i, 0)` for a mover. The speeds are compared with the
  literals of the table within 1e-3 pixel. So the camera mutant (near row at z = −4) gives the pickets' distance and
  speed, and a pole at the movers' z gives their distance
  (`python3 -I -c "import math;F=360/math.tan(math.radians(30));print(F*0.1/(4-(-4)), F*0.1/(4-1), 4-1, 4-(-1))"` →
  `7.79422863405995 20.78460969082653 3 5`). The object case also requires
  the marker's half extent (0.02, 0.02, 0.002), and that the translation columns of `moverTransform(Object, 1, t)` and of
  `moverTransform(Object, 0, t)` differ by (0, 1.35, 0) within 1e-6 per component at t = 0 and at t = 4/60 (the marker
  rides on the object; float rounding of 2.85 − 1.5:
  `python3 -I -c "import struct;f=lambda x:struct.unpack('f',struct.pack('f',x))[0];print(abs(f(f(2.85)-f(1.5))-f(1.35)))"`
  → `1.1920928955078125e-07`), and that `moverBox(Object, i).centre` equals the translation column of
  `moverTransform(Object, i, 0)` within 1e-6 per component for i = 0 and 1 (Contracts: the centre is position(0)). The camera case uses entry 18 (the first box of the near row) and entry 0 (picket 0) of
  `staticBoxes(Camera)` and also checks the period: `cameraPose(Camera, 0.75, 0).position.x == 0.0f` and
  `cameraPose(Camera, 1.25, 0).position.x == 0.0f` (`python3 -c "print(4.5-6*0.75, -1.5+6*0.25)"` → `0.0 0.0`), the x of
  t = 0.5 is 1.5, and the image speeds of entries 18 and 0 between t = 0.6 and t = 0.6 + `kStep` are those of t = 0 with
  the opposite sign.
  The spin case checks that the rotation angle grows by
  0.20943951023931956 radians per `kStep` (`python3 -c "import math;print(math.radians(12))"`) and compares `spinEndError`
  with a value the test computes by rotating the point (ρ, 0) by `s·Θ/2` and subtracting the position
  `(ρ, 0) − (s/2)·(R(−Θ)(ρ, 0) − (ρ, 0))`, and with the literal 1.0667084546134127, within 1e-9. The disocclusion case `REQUIRE`s
  `staticBoxes(Disocclusion).size() == 19`, then checks that entry 18 is the pole (centre (0, 1.5, 1), half extent
  (0.1, 1.5, 0.1)), that `moverCount(Disocclusion) == 9`, that each mover's image speed is the table's 20.7846, and that
  the pole's distance (3 m) is less than every mover's (5 m), both read as above. The pole has no transform function:
  it is static because it is a static box, so animating it means making it a mover, the named mutant. The cut case steps a
  double `t` by the float `1.0f / 60.0f` for 30 frames as the engine does; frame k (0-based) asks
  `cameraPose(Cut, t + dt, k)`, the time after the step (third anchor, `sceneTime_ + dt`), before adding `dt` to `t`; it
  expects `cut` on frame 12 alone (asked at `t`, before the step, the flag would fall on frame 13: the command below with
  `t` in place of `tt` in its `if` condition prints `[13]`; computed
  by `python3 -c "import struct;dt=struct.unpack('f',struct.pack('f',1/60))[0];t=0.0;c=[]` / `for k in range(30):` /
  ` tt=t+dt;c+=[k] if tt>=12.5/60 and tt-1/60<12.5/60 else [];t+=dt` / `print(c)"` → `[12]`), and that the view directions
  of frames 11 and 12 have a dot product below 0.9063. The paused case (`paused camera moves with the update count`,
  cold read 35-r2), in this order: (1) `CHECK` that `cameraPose(Paused, 0.1, 5).position` differs from
  `cameraPose(Paused, 0.1, 6).position` (the stub returns two equal zero poses, the named mutant two equal poses: this is
  its first failing check); (2) `CHECK` that `cameraPose(Paused, 0.1, 5).position` equals `cameraPose(Paused, 0.7, 5).position`
  (`t` is not read); (3) `CHECK` that `cameraPose(Paused, 0, 0)` has position x = −1.5 within 1e-6, a target equal to
  position + (0, 0, −1) within 1e-6 per component, and `cut == false`; (4) `REQUIRE(staticBoxes(Paused).size() == 23)`
  (it ends the case against the stub, before any index); (5) the image speed of entry 18 (the first box of the near row)
  between counts 5 and 6 at the same t, `F · Δx / z` with Δx = the x of `cameraPose(Paused, 0.1, 6).position` minus that of
  count 5 and z = `cameraPose(Paused, 0, 0).position.z − staticBoxes(Paused)[18].centre.z`, equals the table's
  4.156921938165307 within 1e-3 pixel (float rounding of the step 0.02:
  `python3 -I -c "import struct,math;f=lambda x:struct.unpack('f',struct.pack('f',x))[0];F=360/math.tan(math.radians(30));d=f(f(-1.5)+f(f(0.02)*6))-f(f(-1.5)+f(f(0.02)*5));print(d, F*d/3, abs(F*d/3-F*0.02/3))"`
  → `0.019999980926513672 4.156917973815619 3.964349687635149e-06`). A paused camera stepping 0.1 per count (the
  `mb-camera` speed) gives 20.7846 and a near row at the pickets' z gives 1.5588 (`python3 -I -c "import math;F=360/math.tan(math.radians(30));print(F*0.1/3, F*0.02/8)"`
  → `20.78460969082653 1.55884572681199`): both fail (5). The last case checks `kWidth == 1280`, `kHeight == 720`,
  `kFovYDegrees == 60.0f`, `sceneLight().intensity == 3.0f`, a light direction of length 1 within 1e-6 with a negative y,
  and, for each of the six fixtures at t = 0, a camera whose position differs from its target. The ninth case
  (`box model matrix and the static box lists`) first `REQUIRE`s `staticBoxes(f).size()` to be 18, 23, 18, 19, 18, 23 for
  `Object`, `Camera`, `Spin`, `Disocclusion`, `Cut`, `Paused`; then `boxModel(staticBoxes(Object)[0]) · (0.5, 0.5, 0.5, 1)` is
  (−7.75, 3, −3.75) and `· (−0.5, −0.5, −0.5, 1)` is (−8.25, 0, −4.25) (centre ± half extent of picket 0;
  `python3 -c "print(-8+0.25, 1.5+1.5, -4+0.25, -8-0.25, 1.5-1.5, -4-0.25)"` → `-7.75 3.0 -3.75 -8.25 0.0 -4.25`);
  `moverTransform(Object, 0, 0) · (0.5, 0.5, 0.5, 1)` is (−2.5, 2, 0.5); `moverTransform(Spin, 0, 0) · (0.5, 0.5, 0.5, 1)`
  is (1, 1.6, 0.05); for every fixture entries 0, 1 and 16 are the pickets at (−8, 1.5, −4), (−7, 1.5, −4), (8, 1.5, −4) with
  the colours (0.9, 0.9, 0.9), (0.1, 0.1, 0.1), (0.9, 0.9, 0.9), entry 17 is the ground (half extent (20, 0.05, 20));
  entry 18 of `Disocclusion` is the pole.
- **Red:** `{TESTS} -tc="F17 35:*"` builds and its `[doctest] test cases:` line reports the three numbers 9 cases,
  0 passed, 9 failed (rule R14: spacing and the skipped field are ignored). Each case fails by value at its first check:
  names `has_value()`; object `moverCount(Object) == 2`; camera size 23; spin the angle step (identity: 0) and
  `spinEndError` (−1); disocclusion size 19; cut no flag on frame 12; paused equal poses for counts 5 and 6 (its size-23 `REQUIRE` then ends the case); scene
  light intensity 0 and position equal to target; box model size 18.
- **Green:** after step 2, `{TESTS} -tc="F17 35:*"` reports 9 cases, 9 passed (R14).
- **Stop if:** `tests/CMakeLists.txt` has no `f17_add_doctest` (ticket 02 is not in the base); the red run reports a case as
  passed (name it: its checks do not constrain the stubs); the red run ends without the `[doctest] test cases:` line (a
  crash: a case indexes `staticBoxes` before its size `REQUIRE`).

### Step 2 — The description functions
- **Do:** Replace the stub bodies exactly as in Contracts (the table and the paragraphs after it are the specification
  of `staticBoxes`, `moverCount`, `moverBox`, `boxModel`, `moverTransform`, `cameraPose`).
- **Green:** `{TESTS} -tc="F17 35:*"` → 9 cases, 9 passed (R14); ctest `f17_35_doctest` passes.
- **Stop if:** a speed differs from its literal by more than 1e-3 pixel with the positions of the table (the table is wrong:
  report the value, do not move a box).

### Step 3 — The bench class
- **Do:** Add `PostMotionFixtureBench` as in Contracts, following the entity creation of `src/testbench/torus_demo.cpp`
  (the seventh anchor's file; mesh upload through `GpuScene::uploadMesh`, one `TransformComponent`,
  `MeshInstanceComponent` and `MaterialComponent` per box, the directional light entity; the flags, the mover creation and
  `teardown` of Contracts, "Instance flags and lifetime"). Leave
  `MeshInstanceComponent::materialIndex` at its default `~0u` (`src/scene/components.h`): an entity with a
  `MaterialComponent` gets its own material slot and the index is not read (`src/renderer/scene_store.cpp`,
  `} else if (const MaterialComponent* mc = mat_->tryGet(e)) {`).
- **Green:** `{TESTS} -tc="F17 35:*"` still reports 9 passed (the test file includes the header, so the class compiles in
  `phosphor_tests`, the only build that compiles this header in ticket 35).
- **Stop if:** `TestBench` has a pure virtual function other than `setup`, `update`, `teardown`, `getName` and
  `getDefaultCamera`, or `scriptedCamera` has another signature than the first anchor (the interface changed since
  2026-12-13).

## Done when
ctest `f17_35_doctest` passes (`{TESTS} -tc="F17 35:*"` → 9 cases, 9 passed, rule R14) (writer, L0 and L1; no
`{SYNTAX}`: it compiles no file of this ticket, see "Stub values"). The scenes are selected by name through ticket 35b and first
rendered on the device there (L2) and by the gates of ticket 38 (L3).

## Out of scope
Plugging the scenes into `--post-scene` (ticket 35b, on the host of ticket 08c). The transparent scene (ticket 36). The
accumulation itself and its capture (ticket 09e). The metrics, keys and thresholds (tickets 37 and 38). Any texture or new
mesh: the scenes use only scaled cubes. A camera-only motion mode (decision D10 as amended: none; the scenes separate the
two kinds of motion).

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `F17 35: fixture names round-trip`; the red run builds and reports 9 cases, 0 passed, 9 failed (R14;
  stubs; every case `REQUIRE`s a size before it indexes `staticBoxes`).
- Command that proves the ticket is written: `{TESTS} -tc="F17 35:*"` reporting 9 passed (ctest `f17_35_doctest`); no
  `{SYNTAX}` (it compiles no file of this ticket).
- Scale of a box: twice its half extent (`boxModel`), because `generateCube(0.5f)` has side 1.
- Why `mb-camera` is periodic: so that a run of any length keeps the scene in view (the cost key of ticket 37).
- Why the movers of `mb-object` and `mb-disocclusion` need not be: every run that captures them stops by frame 19 and
  captures frame 3; the object leaves the view at frame 35 (the quoted computation).
- `moverBox(f, i).centre`: the translation at t = 0, the translation column of `moverTransform(f, i, 0)`.
- Paused case: unequal poses for counts 5 and 6, equal for t 0.1 and 0.7, the pose at count 0, `REQUIRE` size 23, the
  speed 4.1569 of entry 18 between counts 5 and 6.
- What the marker of `mb-object` is for: the analytic check of the accumulation reference (a segment of 15.588 pixels).
- Which scenes separate object from camera motion: static camera in `mb-object`, `mb-spin`, `mb-disocclusion`; static
  objects in `mb-camera`, `mb-cut`, `mb-paused`.
- Why the paused clip needs `--upscaler temporal`: the parser accepts `--settled-reference` only with it (M9).
- Stops: the helper `f17_add_doctest` missing; a case passing against the stubs; a red run without the summary line (a
  crash); a speed off its literal; a new pure virtual or another `scriptedCamera` signature in `TestBench`.
