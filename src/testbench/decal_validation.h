#pragma once

#include "core/types.h"
#include "renderer/gpu_types.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/testbench.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace phosphor {

// F16.4 (ticket 37) decal bench (bench 2 with --material-scenario decal-mask-64 | decal-mask-near | decal-mask-behind |
// decal-mask-appear | cost-decals).  A bench class beside TransparencyValidation (ticket 04), not rows of it: its OIT tables, fixed
// camera and ten-name doctests are frozen (the 31a precedent).  Mirrored by the runner module of brief 37b.
//   decal-mask-64      floor 8 x 8 m (32 x 32 quads) at y = 0, lit, base colour 0.5, roughness 0.8; 64 decals k = 8 j + i on a 0.9 m
//                      grid, projecting down onto the floor; camera (0, 2.5, 4) -> (0, 0, 0); no light, environment 0.
//   decal-mask-near    one decal 4 x 4 x 4 m centred on the camera (rule 2 of ticket 36: every tile carries bit 0).
//   decal-mask-behind  one decal 1 x 1 x 1 m behind the camera (rule 1: no tile carries a bit; the pass still runs).
//   decal-mask-appear  `decal-mask-64`'s first decal, created by the 61st call of `update` (frame 60, frame-keyed; never again).
//   cost-decals        the budget room (floor, back wall, two side walls, a sun) and 64 decals of 1.0264 x 0.57735 m on the back wall
//                      covering 25 % of a 1920 x 1080 frame; `cost-decals/bg=1` is the same room without the decals.
//
// F16.4 (ticket 38b1) adds the seventeen rigs of "the decal stage" (the camera (0, 2.5, 4) -> (0, 0.5, 0), environment 0, a floor 8 x 8 m
// at y = 0 and a wall at z = -2, both a lit grey (0.5, roughness 0.8), and a sun of direction normalize(-0.4, -1.0, -0.3), intensity 3).
// The mode suffix of a name (-unlit, -clustered, -restir, -ddgi, -rtrefl) is the runner's mode only; the scene depends on the family:
//   decal-equals-material-<mode>      a sphere (r 0.5 at (0, 1.2, 0)) in the stage grey under one decal that carries (0.8, 0.2, 0.1),
//                                     roughness 0.35, metallic 0, occlusion 1 at opacity 1; `-ddgi` / `-rtrefl` add a point light.
//   decal-equals-material-<mode>-ref  the same sphere with those parameters as its MATERIAL and the decal parked at (0, -50, 0).
//   decal-footprint                   three decals D1 (floor), D2 (wall), D3 (the floor-wall corner), opacity 1; `-half` opacity 0.5,
//                                     `-mirrored` the floor scaled (-1, 1, 1), `-away` and `-away-unlit` each centre + (0, -50, 0),
//                                     `-unlit` the same scene as `decal-footprint`.
//   decal-appear                      `decal-footprint` whose decals are created by the 61st call of `update`.
// F16.4 (ticket 38b2) adds decal-features-{unlit,unlit-ref,restir,restir-ref}: the equals scene of its side with a clearcoat (factor 1,
// roughness 0.1, no texture) on the sphere material of BOTH sides (the feature union is the clearcoat: the exact-module resolve), no point light.
// F16.4 (ticket 42) adds `decal-clip`: the decal stage with the sphere (r 0.5) at (-2.0, 0.5, -0.5), the -ddgi point light and one decal
// whose script is frame-keyed: created by update 60 at (-1.0, 0, 0.6), moved +1/60 m along x per update, destroyed by update 180.
// F16 ticket 38c adds `decal-footprint-vc` (`decal-footprint` whose floor mesh carries COLOR_0 = (1, 1, 1, 1) on every vertex) and `decal-toggle`
// (`decal-footprint` without decals at setup; its three decals are created by the update that completes every Nth call under
// `--material-toggle-every N` and destroyed by the next such update).
//
// F16 ticket 39 adds the seven textured rigs and `cost-decals/tex=1`.  The decal-textured family (the stage of 38b1 plus a receiver box
// 1.0 x 0.5 x 1.0 m, x in [1.7, 2.7], z in [-0.2, 0.8], stage grey) carries four decals D0 .. D3 (sort orders 0 .. 3, factors 1, opacity 1,
// channels colour | roughness | metallic | occlusion) that bind two 256 x 256 procedural textures: T1 (sRGB base colour + alpha, a ripple
// c = 0.5 + 0.25 s(u) s(v), alpha 1 - smoothstep(0.42, 0.48, |(u, v) - 0.5|)) and T2 (linear ORM: R = 0.5 + 0.5 u, G = 0.2 + 0.6 v, B = u >= 0.5).
// D0 (1.8, 0, 3.2) 3.2 x 3.2 magnified, D1 (0, 0, 0.5) 2 x 2 turned 20 degrees, D2 (-1.5, 0, -1.2) 3 x 3 on the far floor and the wall foot, D3
// (2.2, 0.3, 0.5) 1.6 x 1.6 x 1.4 over the box (the depth edge); T1 / T2 are at bindless indices 4 / 5.  `-mirrored` scales the floor
// (-1, 1, 1), `-away` shifts the four centres by (0, -50, 0), `-unlit` / `-clustered` are the runner's modes of the same scene.
// `decal-textured-1x1-unlit` / `-restir` are 38b1's equals scene with a 1 x 1 white base colour and a 1 x 1 white ORM on the decal.
// `cost-decals/tex=1` is `cost-decals` with T1 and T2 bound on its 64 decals.
//
// F16 ticket 41 adds eight attached and ten order rigs (the stage of 38b1 without sphere, light or receiver box) and `cost-decals/attached=1`.
//   decal-attached*   a post (box 0.2 x 1.0 x 0.2 m centred (0, 0.5, 0)), a moving panel (quad 1 x 1, normal local +Z, double sided, grey)
//                     and one decal (0.8 x 0.8 x 0.5 m, colour (0.1, 0.8, 0.2), opacity 1) attached to the panel with a LOCAL transform;
//                     `-hier` makes the panel a hierarchy child of a moving post, `-mirrored` scales the panel (-1, 1, 1), `-away` and
//                     `-away-unlit` put the decal 50 m behind the panel, `-orphan` destroys the panel at update 60 and `-orphan-reuse`
//                     then creates a quad that takes its EntityID at update 61 (`-unlit` is the runner's mode only).
//   decal-order*      three decals A, B, C that overlap (A and B sort 0 and 1, C sort 1 with opacity 0.5), their components added in the
//                     seven orders of the family (-o0 ... -o6; `decal-order` is the forward one), `-swapped` swaps the sort orders of A and B,
//                     `-away` shifts every centre by (0, -50, 0).
//   cost-decals/attached=1  cost-decals whose 64 decals are attached to the back wall (their transforms made local to it).
//
// F16 ticket 40 adds eight normal rigs and four emission rigs (the stage of 38b1; the mode suffix names the runner's mode only) and
// `cost-decals/normal=1`.
//   decal-normal-plane*   the floor as three patches at y = 0 (x in [-4, -1.3] plain, [-1.3, 1.3] with a constant normal map (140, 128, 250), [1.3, 4]
//                         the same map with a per-slot rotation pi / 2 on the normal slot beside a white base-colour texture) and one decal
//                         (centre (0, 0, 0.5), size (4, 2, 0.6), R_y(30) R_x(-90), normal channel only, TN, normalScale 1): `-half` opacity 0.5,
//                         `-mirrored` scales each patch (-1, 1, 1), `-away` moves the decal by (0, -50, 0), `-rtrefl` is the runner's mode only.
//   TN                    a 4 x 4 linear texture, every texel (164, 151, 247, 255).
//   decal-normal-sphere*  a sphere of radius 1 at (0, 1.2, 0) (256 x 128) and one decal (centre (0, 1.2, 0), size 2.2, identity, TN), `-away`.
//   decal-emission*       decal-footprint's decals with D1 (centre (0.3, 0, 0.4)) emission only (2, 1, 0.5); `-away` moves D1 alone by (0, -50, 0).
//   cost-decals/normal=1  cost-decals with T1, T2 and TN bound on its 64 decals (bindless 4, 5, 6).
//
// SOURCE ONLY / NOT VERIFIED on a device until the runner has captured the rigs.

/// One decal of a rig: the box (centre, size, rotation) and the component.
struct DecalRigDecal {
    glm::vec3      centre{0.0f};
    glm::vec3      size{1.0f};
    glm::quat      rotation{1.0f, 0.0f, 0.0f, 0.0f};
    DecalComponent component;
};

/// F16 ticket 39: the textures a rig binds on its decals.
enum class DecalTextureSet : u8 { None, Procedural, White1x1 }; // Procedural = T1 base colour + alpha and T2 ORM, 256 x 256; White1x1 = a 1 x 1 white base colour and a 1 x 1 white ORM

/// A scenario with its optional `/bg=1` field resolved.
struct DecalScenarioSpec {
    std::string      name;           // the full scenario string
    std::string_view base;           // one of the 66 names
    bool             bg = false;     // cost-decals/bg=1: no decal entities
    glm::vec3        cameraPosition{0.0f};
    glm::vec3        cameraTarget{0.0f};
    float            environment = 0.0f;
    bool             room = false;   // the cost rig's four planes and its sun
    bool             floor = false;  // the mask rigs' 8 x 8 m floor
    i32              appearAtUpdate = -1; // index of the `update` call that creates the decals (-1: they exist after setup)
    bool             stage = false;  // the decal stage of 38b1
    bool             mirroredFloor = false;         // the floor instance is scaled (-1, 1, 1)
    bool             sphere = false;                // the equals rigs' sphere and decal-clip's
    bool             sphereDecalParameters = false; // -ref: the sphere material carries the decal's parameters
    bool             pointLight = false;            // -ddgi, -rtrefl, decal-clip: one point light at (1.5, 2.0, 1.0)
    bool             sphereClearcoat = false;       // F16 ticket 38b2: decal-features-*: the sphere carries a clearcoat (factor 1, roughness 0.1)
    glm::vec3        sphereCentre{0.0f, 1.2f, 0.0f}; // F16 ticket 42: the sphere's centre (decal-clip: (-2.0, 0.5, -0.5))
    bool             clipScript = false;             // F16 ticket 42: decal-clip: the decal moves from update 61 and is destroyed by update ClipDestroyUpdate
    bool             floorVertexColor = false; // F16 ticket 38c: decal-footprint-vc: COLOR_0 = (1, 1, 1, 1) on the floor mesh
    bool             toggle = false;           // F16 ticket 38c: decal-toggle: no decals at setup, toggled by update
    std::string_view toggleTarget;             // F16 ticket 38c: "decal entities" on decal-toggle, else empty
    bool             tex = false;              // F16 ticket 39: cost-decals/tex=1
    DecalTextureSet  decalTextures = DecalTextureSet::None; // F16 ticket 39
    bool             receiverBox = false;      // F16 ticket 39: the decal-textured family's 1.0 x 0.5 x 1.0 box
    bool             attachedPanel = false;    // F16 ticket 41: decal-attached*: the post, the moving panel and the decal attached to the panel
    bool             panelHierarchy = false;   // -hier: the post is the motion root, the panel its HierarchyComponent child
    bool             panelMirrored = false;    // -mirrored: the panel scaled (-1, 1, 1)
    i32              destroyPanelAtUpdate = -1; // -orphan*: the update call (0-based) that destroys the panel
    i32              reuseAtUpdate = -1;       // -orphan-reuse: the update call that creates the quad reusing the panel's EntityID
    bool             attachToWall = false;     // cost-decals/attached=1: the 64 decals attached to the back wall (local transforms)
    std::vector<u32> componentOrder;           // decal-order*: the order in which the DecalComponents are added (indices into decals); empty = with each entity
    bool             normal = false; // F16 ticket 40: cost-decals/normal=1 (T1, T2 and TN on the 64 decals)
    bool             decalNormalMap = false; // F16 ticket 40: TN (4 x 4 linear, every texel (164, 151, 247, 255)) on every decal's normal slot
    bool             floorPatches = false; // F16 ticket 40: decal-normal-plane*: the floor as three patches (plain, normal map, normal map with a per-slot transform)
    float            sphereRadius = 0.5f; // F16 ticket 40: 1 on decal-normal-sphere*
    u32              sphereSlices = 128; // F16 ticket 40: 256 on decal-normal-sphere*
    u32              sphereStacks = 64; // F16 ticket 40: 128 on decal-normal-sphere*
    std::vector<DecalRigDecal> decals;    // in creation order
};

class DecalValidation final : public TestBench {
public:
    /// `toggleEvery` > 0 (--material-toggle-every) only for a rig with a toggle target (std::invalid_argument otherwise).
    explicit DecalValidation(std::string scenario, u32 toggleEvery = 0);
    /// The 66 names, plus `cost-decals/bg=1`, `cost-decals/tex=1`, `cost-decals/attached=1` and `cost-decals/normal=1` (exactly one field, on no other rig).
    [[nodiscard]] static bool validScenario(std::string_view scenario);
    [[nodiscard]] static std::span<const std::string_view> scenarios();
    /// Declared constants of a scenario (throws std::invalid_argument when unknown).
    [[nodiscard]] static DecalScenarioSpec spec(std::string_view scenario);
    /// The environment the scenario declares: 0.5 for every cost-decals form (the bare rig, bg=1, tex=1, attached=1, normal=1), else 0 (0 when unknown).
    [[nodiscard]] static float environmentRadiance(std::string_view scenario);

    /// F16 ticket 38c: "decal entities" for decal-toggle, empty for every other or unknown name.
    [[nodiscard]] static std::string_view toggleTarget(std::string_view scenario);

    void setup(ECS&, GpuScene&, TextureManager&) override;
    bool takeToggleEvent() override;
    /// F16 closure (rule O7): decal-mask-appear, decal-appear and decal-clip create their decals by an update, decal-toggle by a toggle (only
    /// with a toggle period: without `--material-toggle-every` the rig never has a decal).
    [[nodiscard]] bool createsDecalsLate() const override { return spec_.appearAtUpdate >= 0 || (spec_.toggle && toggleEvery_ > 0u); }
    void update(float dt, ECS& ecs) override;
    void teardown(ECS&, GpuScene&) override;
    [[nodiscard]] const char* getName() const override { return name_.c_str(); }
    [[nodiscard]] const char* assetSource() const override { return "procedural-decal-validation-v1"; }
    [[nodiscard]] CameraSetup getDefaultCamera() const override;

    /// The decal entities that exist now (creation order).
    [[nodiscard]] std::span<const EntityID> decals() const { return decals_; }
    [[nodiscard]] const DecalScenarioSpec& scenarioSpec() const { return spec_; }

    /// F16 ticket 41: the instance the decals attach to (the panel, or the back wall of `cost-decals/attached=1`, else INVALID_ENTITY; the
    /// panel id stays after its destruction) and decal-attached's post.
    [[nodiscard]] EntityID attachTarget() const { return attachTarget_; }
    [[nodiscard]] EntityID post() const { return post_; }

    /// The `update` call (0-based) that creates the decals of `decal-mask-appear`.
    static constexpr i32 AppearUpdate = 60;
    static constexpr i32 ClipDestroyUpdate = 180; // F16 ticket 42: the update call (0-based) that destroys decal-clip's decal
    static constexpr i32 OrphanUpdate = 60;       // F16 ticket 41: the update call (0-based) that destroys the panel of decal-attached-orphan*
    static constexpr i32 ReuseUpdate = 61;        // F16 ticket 41: the update call that creates the quad reusing the panel's EntityID
    /// F16 ticket 42: decal-clip's centre x at an update index 60 ... 179.
    [[nodiscard]] static float clipCentreX(i32 update);

private:
    void createDecals(ECS& ecs);
    void clipStep(ECS& ecs); // F16 ticket 42
    void toggleStep(ECS& ecs); // F16 ticket 38c
    void createOrderedDecals(ECS& ecs); // F16 ticket 41

    std::string           scenario_, name_;
    DecalScenarioSpec     spec_;
    std::vector<EntityID> geometry_;
    std::vector<EntityID> decals_;
    EntityID              sun_ = INVALID_ENTITY;
    EntityID              light_ = INVALID_ENTITY; // F16 ticket 38b1: the point light of -ddgi / -rtrefl
    i32                   updates_ = 0;
    bool                  setUp_ = false;
    u32                   toggleEvery_ = 0;       // F16 ticket 38c
    bool                  toggleEvent_ = false;   // F16 ticket 38c
    u32                   baseTexture_ = INVALID_TEXTURE_INDEX; // F16 ticket 39
    u32                   ormTexture_ = INVALID_TEXTURE_INDEX;  // F16 ticket 39
    EntityID              post_ = INVALID_ENTITY, attachTarget_ = INVALID_ENTITY;
    u32                   stageMaterial_ = 0, reuseMesh_ = 0; // F16 ticket 41
    u32                   normalTexture_ = INVALID_TEXTURE_INDEX; // F16 ticket 40: TN
    u32                   materialNormalTexture_ = INVALID_TEXTURE_INDEX; // F16 ticket 40: the patches' normal map
    u32                   whiteTexture_ = INVALID_TEXTURE_INDEX; // F16 ticket 40: the rotated patch's plain base colour
};

} // namespace phosphor
