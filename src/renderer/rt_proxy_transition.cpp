#include "renderer/rt_proxy_transition.h"
#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace phosphor {

const char* rtProxyTransitionName(RtProxyTransition transition) {
    switch (transition) {
    case RtProxyTransition::None: return "none";
    case RtProxyTransition::Mask: return "mask";
    case RtProxyTransition::Emissive: return "emissive";
    case RtProxyTransition::Reassign: return "reassign";
    case RtProxyTransition::FullUpload: return "full-upload";
    }
    return "none";
}

namespace {
MaterialComponent component(const GPUMaterial& m) {
    MaterialComponent out;
    out.baseColorFactor = {m.baseColor[0],m.baseColor[1],m.baseColor[2],m.baseColor[3]};
    out.metallicFactor = m.metallic; out.roughnessFactor = m.roughness;
    out.normalScale = m.normalScale; out.occlusionStrength = m.occlusionStrength;
    out.baseColorTexIndex = m.baseColorTex; out.normalTexIndex = m.normalTex;
    out.metallicRoughnessTexIndex = m.metallicRoughnessTex; out.occlusionTexIndex = m.occlusionTex;
    out.emissiveTexIndex = m.emissiveTex;
    out.emissiveFactor = {m.emissive[0],m.emissive[1],m.emissive[2]};
    out.alphaCutoff = m.alphaCutoff;
    out.doubleSided = (m.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0;
    return out;
}
// Sixth review item 3: application k (0 = the first, k = the k-th redo) uses value set k % 2.
float cutoffOf(u32 application) { return application % 2 == 0 ? 0.5f : 0.375f; }
float emissiveOf(u32 application) { return application % 2 == 0 ? 2.0f : 3.0f; }
GPUMaterial masked(GPUMaterial m, float cutoff = 0.5f) {
    m.alphaCutoff = cutoff;
    m.baseColor[3] = 0; // Deterministically transparent, independent of texture alpha.
    return m;
}
} // namespace

bool RtProxyTransitionCheck::fail(std::string message) {
    if (status_.error.empty()) status_.error = std::move(message);
    return false;
}

bool RtProxyTransitionCheck::arm(RtProxyTransition mode, ECS& ecs, GpuScene& scene,
                                 const SceneStore& store, const RtProxyGeometry& geometry) {
    *this = {};
    status_.mode = mode;
    if (mode == RtProxyTransition::None || u32(mode) > u32(RtProxyTransition::FullUpload))
        return fail("proxy transition mode is invalid");
    if (!geometry.manifestApplied) return fail("proxy transition requires an active measured manifest");
    if (geometry.meshes.size() != geometry.selections.size()) return fail("proxy transition geometry metadata is inconsistent");
    const auto& meshes = std::as_const(ecs).getArray<MeshInstanceComponent>();
    for (EntityID entity : meshes.entities()) {
        const auto& instance = meshes.get(entity);
        const u32 slot = store.slotOf(entity);
        if (slot >= store.instances().size() || !(store.instances()[slot].flags & INSTANCE_FLAG_VALID) ||
            instance.meshHandle >= geometry.meshes.size() || instance.meshHandle >= scene.meshInfos().size()) continue;
        const auto& selection = geometry.selections[instance.meshHandle];
        if (selection.level == RtProxyLevel::Full || selection.proxyIndexCount >= selection.sourceIndexCount) continue;
        if ((mode == RtProxyTransition::Reassign || mode == RtProxyTransition::FullUpload) &&
            ecs.hasComponent<MaterialComponent>(entity)) continue;
        if (target_ != INVALID_ENTITY && std::pair(instance.meshHandle,entity) >= std::pair(status_.mesh,target_)) continue;
        const u32 material = store.instances()[slot].materialIndex;
        if (material >= store.materials().size()) continue;
        target_ = entity;
        originalMaterialIndex_ = instance.materialIndex;
        status_.mesh = instance.meshHandle;
        status_.sourceIndices = selection.sourceIndexCount;
        status_.initialIndices = selection.proxyIndexCount;
        baseMaterial_ = store.materials()[material];
    }
    if (target_ == INVALID_ENTITY) return fail("no live entity uses a genuinely reduced proxy");
    if (mode == RtProxyTransition::Mask || mode == RtProxyTransition::Emissive) {
        auto copy = component(baseMaterial_);
        if (ecs.hasComponent<MaterialComponent>(target_)) ecs.getComponent<MaterialComponent>(target_) = copy;
        else ecs.addComponent(target_, std::move(copy));
    } else if (mode == RtProxyTransition::Reassign) {
        preparedMaterial_ = scene.addMaterial(masked(baseMaterial_)); // Unused until frame eight.
        redoMaterial_ = scene.addMaterial(masked(baseMaterial_, cutoffOf(1))); // sixth review item 3: odd applications (redos)
    }
    return true;
}

bool RtProxyTransitionCheck::beforeSync(u32 frame, ECS& ecs, GpuScene& scene, const SceneStore& store) {
    if (!status_.error.empty()) return false;
    promotedThisSync_ = false;
    if ((status_.applied && !undo_) || frame < 8) return true;
    if (!ecs.hasComponent<MeshInstanceComponent>(target_)) return fail("transition entity disappeared");
    // F16 closure (OIT5, fifth review item 4): the coming sync is a forced full (the previous iteration had no drawable): the
    // edit's records would vanish in whole buffers, so the edit (or its undo) waits for a sync that takes the delta path.
    if (store.fullUploadRequested()) {
        ++status_.forcedDeferrals;
        return true;
    }
    if (undo_) {
        // The promoted edit never reached the GPU (noteUnacquired): restore the prepared state on this sync, apply the edit again
        // on the next one, so its own sync exercises the upload mode under test.
        if (status_.mode == RtProxyTransition::Mask || status_.mode == RtProxyTransition::Emissive) {
            if (!ecs.hasComponent<MaterialComponent>(target_)) return fail("prepared material disappeared");
            ecs.getComponent<MaterialComponent>(target_) = component(baseMaterial_);
        } else {
            ecs.getComponent<MeshInstanceComponent>(target_).materialIndex = originalMaterialIndex_;
        }
        undo_ = false;
        return true;
    }
    // Sixth review item 3: a redo uses the other value set than the application whose deltas were lost -- the forced full
    // uploaded that one, so returning to it would let a lost undo/redo scatter pass.
    const u32 application = status_.unacquiredRedos;
    expectedCutoff_ = cutoffOf(application);
    expectedEmissive_ = emissiveOf(application);
    if (status_.mode == RtProxyTransition::Mask || status_.mode == RtProxyTransition::Emissive) {
        if (!ecs.hasComponent<MaterialComponent>(target_)) return fail("prepared material disappeared");
        auto& m = ecs.getComponent<MaterialComponent>(target_);
        if (status_.mode == RtProxyTransition::Mask) { m.alphaCutoff = expectedCutoff_; m.baseColorFactor.a = 0; }
        else m.emissiveFactor = {expectedEmissive_,0,0};
    } else {
        if (status_.mode == RtProxyTransition::FullUpload) {
            preparedMaterial_ = scene.addMaterial(masked(baseMaterial_, expectedCutoff_)); // a new index per application
            expectedAssigned_ = preparedMaterial_;
        } else {
            expectedAssigned_ = application % 2 == 0 ? preparedMaterial_ : redoMaterial_;
        }
        ecs.getComponent<MeshInstanceComponent>(target_).materialIndex = expectedAssigned_;
    }
    status_.applied = true;
    checkFrame_ = frame;
    return true;
}

void RtProxyTransitionCheck::noteUnacquired() {
    // F16 closure (OIT5, fifth review item 4): the iteration whose sync promoted the check produced no frame -- its deltas never
    // reached the GPU (the next sync is a forced full).  Undo the edit and apply it again on delta syncs, so the run still proves
    // the upload mode under test reached the GPU.
    if (!status_.error.empty() || !promotedThisSync_ || status_.verified) return;
    promotedThisSync_ = false;
    status_.promoted = false;
    status_.applied = false;
    undo_ = true;
    ++status_.unacquiredRedos;
}

bool RtProxyTransitionCheck::afterSync(const SceneStore& store, const RtProxyGeometry& geometry) {
    if (!status_.error.empty()) return false;
    if (!status_.applied || status_.promoted) return true;
    const auto& stats = store.stats();
    status_.materialFull = stats.fullMaterials;
    status_.instancesFull = stats.fullInstances;
    status_.materialRecords = stats.materialRecords;
    status_.instanceRecords = stats.instanceRecords;
    // F16 closure (OIT5, fifth review item 4): beforeSync applies the edit only when no forced full is pending, so a forced full
    // here is a broken invariant, never a pass (it would prove no upload mode): named, with the check frame.
    if (stats.forcedFull)
        return fail("forced full upload on the check frame " + std::to_string(checkFrame_) + ": the edit took no upload path under test");
    if (status_.mode == RtProxyTransition::FullUpload) {
        if (!stats.fullMaterials || !stats.fullInstances || !store.materialDeltas().empty() || !store.instanceDeltas().empty())
            return fail("full-upload control did not produce full buffers with empty delta arrays");
    } else if (status_.mode == RtProxyTransition::Reassign) {
        if (stats.fullInstances || store.instanceDeltas().empty()) return fail("reassignment did not use instance deltas");
    } else {
        if (stats.fullMaterials || store.materialDeltas().empty()) return fail("material edit did not use material deltas");
    }
    if (!geometry.manifestApplied || status_.mesh >= geometry.meshes.size() || status_.mesh >= geometry.selections.size())
        return fail("transition lost its measured proxy scene");
    status_.finalIndices = geometry.meshes[status_.mesh].indexCount;
    if (geometry.selections[status_.mesh].level != RtProxyLevel::Full || status_.finalIndices != status_.sourceIndices)
        return fail("protected mesh was not promoted to full source indices");
    expectedSlot_ = store.slotOf(target_);
    if (expectedSlot_ >= store.instances().size()) return fail("transition entity has no scene slot");
    const auto& instance = store.instances()[expectedSlot_];
    expectedGeneration_ = instance.generation;
    expectedMaterialIndex_ = instance.materialIndex;
    if (instance.meshIndex != status_.mesh || expectedMaterialIndex_ >= store.materials().size())
        return fail("transition scene assignment is invalid");
    expectedMaterial_ = store.materials()[expectedMaterialIndex_];
    if (status_.mode == RtProxyTransition::Emissive) {
        if (expectedMaterial_.emissive[0] != expectedEmissive_) return fail("emissive factor did not reach SceneStore");
    } else if (expectedMaterial_.alphaCutoff != expectedCutoff_ || expectedMaterial_.baseColor[3] != 0) {
        return fail("MASK change did not reach SceneStore");
    }
    if ((status_.mode == RtProxyTransition::Reassign || status_.mode == RtProxyTransition::FullUpload) &&
        expectedMaterialIndex_ != expectedAssigned_) return fail("material reassignment did not reach SceneStore");
    status_.promoted = true;
    promotedThisSync_ = true;
    return true;
}

bool RtProxyTransitionCheck::afterReadback(std::span<const GPUInstance> instances,
                                         std::span<const GPUMaterial> materials, bool checkerPassed) {
    if (!status_.error.empty()) return false;
    if (!status_.promoted || status_.verified) return true;
    if (!checkerPassed) return fail("RT checker failed after proxy transition");
    if (expectedSlot_ >= instances.size()) return fail("GPU transition slot is missing");
    const auto& instance = instances[expectedSlot_];
    if (!(instance.flags & INSTANCE_FLAG_VALID) || instance.generation != expectedGeneration_ ||
        instance.meshIndex != status_.mesh || instance.materialIndex != expectedMaterialIndex_)
        return fail("GPU transition instance assignment differs from the same-frame CPU snapshot");
    if (expectedMaterialIndex_ >= materials.size() ||
        std::memcmp(&materials[expectedMaterialIndex_], &expectedMaterial_, sizeof(GPUMaterial)) != 0)
        return fail("GPU transition material differs from the same-frame CPU snapshot");
    status_.verified = true;
    return true;
}

bool RtProxyTransitionCheck::finish() {
    return complete() || fail("proxy transition did not complete CPU promotion and GPU readback checks");
}

std::string RtProxyTransitionCheck::line() const {
    return "RT-PROXY-TRANSITION " + std::string(rtProxyTransitionName(status_.mode)) +
        " mesh " + std::to_string(status_.mesh) + " source " + std::to_string(status_.sourceIndices) +
        " before " + std::to_string(status_.initialIndices) + " after " + std::to_string(status_.finalIndices) +
        " material_full " + std::to_string(status_.materialFull) + " instances_full " + std::to_string(status_.instancesFull) +
        " material_records " + std::to_string(status_.materialRecords) + " instance_records " + std::to_string(status_.instanceRecords) +
        " applied " + std::to_string(status_.applied) + " promoted " + std::to_string(status_.promoted) +
        " verified " + std::to_string(status_.verified) + " forced_full " + std::to_string(status_.forcedDeferrals) +
        " unacquired_redo " + std::to_string(status_.unacquiredRedos) + " | " + (complete() ? "PASS" : "FAIL") +
        (status_.error.empty() ? "" : ": " + status_.error);
}
} // namespace phosphor
