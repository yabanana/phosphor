#pragma once

#include "core/types.h"

namespace phosphor {

/// Which burst roots of bench 8 own their material: about 1 % of them, as every other instance, or all, or none.
enum class OwnMaterial : u8 { Random, Always, Never };

/// Bench 8, "1M Instances (dynamic)": what the command line can change, with the defaults it documents.
struct MillionInstancesParams {
    u32   instances         = 1000000;
    u32   meshes            = 8;     // distinct meshes
    float dynamicCpuPercent = 1.0f;  // instances whose transform the CPU changes every update
    u32   churn             = 0;     // leaf roots destroyed and created on every update
    u32   blendEvery        = 0;     // every N-th library material is BLEND (0 = none)
    u32   burst             = 0;     // extra leaf roots created at once and kept, outside the churn pool
    u32   burstAt           = 0;     // the update of the first burst, unacquired engine iterations included
    u32   burstCount        = 1;
    u32   burstEvery        = 0;     // updates between bursts, >= 1 when there is more than one
    u32   burstMesh         = ~0u;   // burst k uses mesh (burstMesh + k) % meshes (~0u = random meshes)
    OwnMaterial burstMaterial = OwnMaterial::Random;
    bool  burstMotion       = false; // burst roots carry a MotionComponent: each burst changes the store's motion list
    bool  staticHierarchy   = false; // the satellites hang off static roots, which no motion recomputes on every update
    bool  staticTouch       = false; // with staticHierarchy: every static parent moves once, on update 0
};

} // namespace phosphor
