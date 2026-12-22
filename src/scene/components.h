#pragma once

#include "core/types.h"
#include "renderer/material_description.h"
#include "scene/ecs.h"
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace phosphor {

struct TransformComponent {
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f}; // identity
    glm::vec3 scale{1.0f};
    glm::mat4 worldMatrix{1.0f}; // cached, computed from above

    void updateMatrix() {
        worldMatrix = glm::translate(glm::mat4{1.0f}, position)
                    * glm::mat4_cast(rotation)
                    * glm::scale(glm::mat4{1.0f}, scale);
    }
};

// F5.2: the entity's TransformComponent is LOCAL to `parent` (its
// worldMatrix field holds the local matrix); the GPU computes the world
// matrix world(parent) * local (renderer/transform_math.h).  The child is
// drawn only while `parent` is alive.  The parent must
// have a MeshInstanceComponent (an instance slot); depth < SCENE_MAX_LEVELS.
struct HierarchyComponent {
    EntityRef parent;
};

// F5.6: procedural motion evaluated on the GPU every frame (no CPU work per
// frame): world = translate(orbit(t)) * rotateY(a(t)) * transform.worldMatrix,
// orbit(t) = centre + (radius cos(a + phase), height, radius sin(a + phase)),
// a(t) = the angle of `speedClass` at time t (renderer/transform_math.h).
// Only roots (no HierarchyComponent) may move this way.
struct MotionComponent {
    glm::vec3 centre{0.0f};
    float     radius     = 0.0f;
    float     phase      = 0.0f;  // radians
    float     height     = 0.0f;
    u32       speedClass = 0;     // < SCENE_MOTION_CLASSES
};

struct MeshInstanceComponent {
    u32 meshHandle    = ~0u;
    u32 materialIndex = ~0u;
    u32 flags         = 0; // bit 0: visible, bit 1: casts shadows, bit 2: static

    [[nodiscard]] bool isVisible()      const { return (flags & (1u << 0)) != 0; }
    [[nodiscard]] bool castsShadows()   const { return (flags & (1u << 1)) != 0; }
    [[nodiscard]] bool isStatic()       const { return (flags & (1u << 2)) != 0; }

    void setVisible(bool v)    { v ? (flags |= (1u << 0)) : (flags &= ~(1u << 0)); }
    void setCastsShadows(bool v){ v ? (flags |= (1u << 1)) : (flags &= ~(1u << 1)); }
    void setStatic(bool v)     { v ? (flags |= (1u << 2)) : (flags &= ~(1u << 2)); }
};

struct MaterialComponent {
    glm::vec4 baseColorFactor{1.0f};
    float metallicFactor          = 0.0f;
    float roughnessFactor         = 0.5f;
    float normalScale             = 1.0f;
    float occlusionStrength       = 1.0f;
    u32   baseColorTexIndex       = ~0u; // bindless index
    u32   normalTexIndex          = ~0u;
    u32   metallicRoughnessTexIndex = ~0u;
    u32   occlusionTexIndex       = ~0u;
    u32   emissiveTexIndex        = ~0u;
    glm::vec3 emissiveFactor{0.0f};
    float alphaCutoff = 0.0f;              // opaque by default; MASK materials opt in
    bool  blend       = false;             // glTF alphaMode BLEND: composited by the Transparency pass (F16)
    bool  doubleSided            = false; // glTF doubleSided: no back-face culling, two-sided lighting
    // F15.1: extension data (every F15 feature block) as a
    // reference to a material description; only its feature blocks are read, the
    // fields above stay the base model.  Null = no features.  An edit swaps the
    // pointer through ECS modify access and reaches the GPU through SceneStore
    // extension deltas.
    MaterialDescriptionPtr extension;
};

enum class LightType : u32 {
    Directional = 0,
    Point       = 1,
    Spot        = 2
};

struct LightComponent {
    LightType type       = LightType::Directional;
    glm::vec3 color{1.0f};
    float     intensity  = 1.0f;
    float     range      = 10.0f;
    float     innerConeAngle = 0.0f;      // for spot lights
    float     outerConeAngle = 0.7854f;   // ~45 degrees
    u32       shadowMapIndex = ~0u;
};

// F16.3 (ticket 30): a particle emitter.  The authored parameters of GPUEmitter plus the spawn `rate`; the emitter
// frame (origin, orientation, mirroring) is the entity's TransformComponent::worldMatrix, local +Z being the emission
// axis.  renderer/emitter_table.h turns the components into the emitter table (stable slots and generations).
struct ParticleEmitterComponent {
    u32       shape = 0;                          // EMITTER_SHAPE_* (POINT 0, SPHERE 1, BOX 2, DISC 3)
    glm::vec3 shapeExtent{0.0f};                  // BOX half extents; SPHERE and DISC radius in x
    glm::vec3 velocity{0.0f, 0.0f, 1.0f};         // emitter space: xy drift, z speed along the emission axis, m/s
    float     spreadAngle = 0.0f;                 // cone half angle in [0, pi/2], rad
    float     rate = 0.0f;                        // particles per second
    float     lifetimeMin = 1.0f;                 // s
    float     lifetimeMax = 1.0f;                 // s
    float     gravityScale = 1.0f;
    float     drag = 0.0f;                        // 1/s
    float     sizeStart = 0.05f;                  // radius at birth, m
    float     sizeEnd = 0.05f;
    float     restitution = 0.0f;
    float     collisionThickness = 0.0f;          // m
    glm::vec4 colorStart{1.0f};                   // linear colour, opacity
    glm::vec4 colorEnd{1.0f};
    float     emissiveStrength = 0.0f;
    float     speedJitter = 0.0f;                 // relative, [0, 1]
    float     sizeJitter = 0.0f;                  // relative, [0, 1]
    float     softDistance = 0.0f;                // m, 0 = no soft fade
    u32       seed = 1;
    u32       flags = 0;                          // EMITTER_FLAG_ADDITIVE | COLLIDE_DEPTH | LIT (VALID is set by the table)
};

// F16.4 (ticket 36): a projected decal.  The box is the entity's TransformComponent::worldMatrix applied to the unit cube
// [-0.5, 0.5]^3; the decal projects along its local Z and uv = decal.xy + 0.5.  Texture indices are bindless (~0u = none).
// `channels` holds the DECAL_CHANNEL_* bits of renderer/gpu_types.h (base colour 1, normal 2, roughness 4, metallic 8,
// occlusion 16, emission 32).  `attachedTo` is live since ticket 41: the decal's TransformComponent is then LOCAL to that instance (the
// convention of HierarchyComponent), the decal follows the instance's current world matrix and decorates only its slot; a decal whose
// `attachedIncarnation` differs from ECS::incarnation(attachedTo) (destroyed instance, recycled id, or never attached through
// `attachDecal`) or whose instance has no store slot is counted as rejected.
// No angle-fade field: angle fade is out of F16.
struct DecalComponent {
    u32       baseColorTexIndex = ~0u; // base colour + alpha
    u32       normalTexIndex    = ~0u;
    u32       ormTexIndex       = ~0u; // occlusion R, roughness G, metallic B
    u32       emissiveTexIndex  = ~0u;
    glm::vec4 baseColorFactor{1.0f};
    glm::vec3 emissiveFactor{0.0f};
    float     roughness   = 0.5f;
    float     metallic    = 0.0f;
    float     occlusion   = 1.0f;
    float     normalScale = 1.0f;
    float     opacity     = 1.0f;
    u32       channels    = 1u;        // DECAL_CHANNEL_BASE_COLOR
    i32       sortOrder   = 0;
    EntityID  attachedTo  = INVALID_ENTITY;
    u32       attachedIncarnation = 0; // F16 ticket 41: ECS::incarnation(attachedTo) when attached (CPU only; attachDecal sets both)
};

struct CameraComponent {
    float fovY      = glm::radians(60.0f);
    float nearPlane = 0.1f;
    float farPlane  = 1000.0f;
    bool  isActive  = false;
};

} // namespace phosphor
