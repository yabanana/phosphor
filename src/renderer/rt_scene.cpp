#include "renderer/rt_scene.h"

#include <algorithm>
#include <stdexcept>

namespace phosphor {

// A new table entry: every TLAS names an older table now.
void RtScene::claim(u64 id, u64 bytes) {
    if (!id || !bytes) throw std::invalid_argument("RT publication requires a resource and nonzero size");
    const auto owns = [id](const auto& entry) { return entry.resourceID == id; };
    if (std::any_of(meshes_.begin(), meshes_.end(), owns) || std::any_of(retired_.begin(), retired_.end(), owns))
        throw std::invalid_argument("RT resource ID already owned");
    for (auto& tlas : slots_) tlas.capacity = 0;
}

void RtScene::add(u64 id, u64 bytes) {
    claim(id, bytes);
    meshes_.push_back({.resourceID = id, .bytes = bytes});
}

void RtScene::request(u32 index, bool rebuild) {
    auto& due = meshes_.at(index).due;
    due = std::max(due, rebuild ? RtWorkKind::Build : RtWorkKind::Refit);
}

void RtScene::plan(bool compact, std::vector<RtWork>& out) const {
    const auto lowest = compact ? RtWorkKind::Compact : RtWorkKind::Refit;
    out.clear();
    for (u32 i = 0; i < meshes_.size(); ++i)
        if (meshes_[i].due >= lowest) out.push_back({i, meshes_[i].due});
}

void RtScene::replace(u32 index, u64 id, u64 bytes, u64 frame) {
    auto& m = meshes_.at(index);
    claim(id, bytes);
    retired_.push_back({m.resourceID, frame});
    m = {.resourceID = id, .bytes = bytes, .version = m.version + 1, .compacted = m.due == RtWorkKind::Compact};
}

void RtScene::markRefitted(u32 index) {
    auto& m = meshes_.at(index);
    if (m.due == RtWorkKind::Build) throw std::logic_error("RT refit cannot serve a pending rebuild");
    m.due = RtWorkKind::None;
    ++m.version;
    // The table is unchanged: a TLAS refit is sufficient.
}

void RtScene::queueCompaction(u32 index, u64 bytes, u64 version) {
    auto& m = meshes_.at(index);
    if (m.version != version) return;
    if (!bytes || bytes > m.bytes) throw std::runtime_error("RT compacted size is zero or exceeds its BLAS");
    m.compactBytes = bytes;
    m.due = std::max(m.due, RtWorkKind::Compact);
}

RtTlasAction RtScene::updateTlas(u32 slot, u32 capacity, u64 frame, u32 rebuildEvery) {
    auto& tlas = slots_.at(slot);
    const bool aged = rebuildEvery && frame - tlas.lastBuild >= rebuildEvery;
    if (tlas.capacity == capacity && !aged) return RtTlasAction::Refit;
    tlas = {capacity, frame};
    return RtTlasAction::Build;
}

void RtScene::collectRetired(u64 framesDone, std::vector<u64>& out) {
    out.clear();
    std::erase_if(retired_, [&](const Retired& old) {
        const bool done = old.frame < framesDone;
        if (done) out.push_back(old.resourceID);
        return done;
    });
}

} // namespace phosphor
