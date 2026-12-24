#include "renderer/rt_scene.h"

#include <algorithm>
#include <stdexcept>

namespace phosphor {

// A new table entry: every TLAS that names the previous table needs a rebuild.
void RtScene::claim(u64 id, u64 bytes) {
    if (!id || !bytes) throw std::invalid_argument("RT publication requires a resource and nonzero size");
    const auto owns = [id](const auto& entry) { return entry.resourceID == id; };
    if (std::any_of(meshes_.begin(), meshes_.end(), owns) || std::any_of(retired_.begin(), retired_.end(), owns))
        throw std::invalid_argument("RT resource ID already owned");
    ++tableGeneration_;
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
    retired_.push_back({index, m.resourceID, std::max(frame, m.lastReader)}); // A copy reads the old AS in this frame.
    m = {.resourceID = id, .bytes = bytes, .version = m.version + 1, .lastReader = frame,
         .compacted = m.due == RtWorkKind::Compact};
}

void RtScene::markRefitted(u32 index, u64 frame) {
    auto& m = meshes_.at(index);
    if (m.due == RtWorkKind::Build) throw std::logic_error("RT refit cannot serve a pending rebuild");
    m.due = RtWorkKind::None;
    ++m.version;
    m.lastReader = std::max(frame, m.lastReader);
    // The table generation stays unchanged: a TLAS refit is sufficient.
}

void RtScene::queueCompaction(u32 index, u64 bytes, u64 version) {
    auto& m = meshes_.at(index);
    if (m.version != version) return;
    if (!bytes || bytes > m.bytes) throw std::runtime_error("RT compacted size is zero or exceeds its BLAS");
    m.compactBytes = bytes;
    m.due = std::max(m.due, RtWorkKind::Compact);
}

RtTlasAction RtScene::tlasAction(u32 slot, u32 capacity, u64 frame, u32 rebuildEvery) const {
    const auto& s = slots_.at(slot);
    const bool current = s.capacity == capacity && s.tableGeneration == tableGeneration_;
    const bool due = rebuildEvery && frame - s.lastBuild >= rebuildEvery;
    return current && !due ? RtTlasAction::Refit : RtTlasAction::Build;
}

void RtScene::commitSnapshot(u32 slot, u32 capacity, u64 frame, RtTlasAction action) {
    auto& s = slots_.at(slot);
    if (s.capacity && (!completedFrame_ || *completedFrame_ < s.frame))
        throw std::logic_error("RT snapshot slot still has GPU readers");
    if (action == RtTlasAction::Refit && tlasAction(slot, capacity, frame, 0) == RtTlasAction::Build)
        throw std::logic_error("RT snapshot action incompatible with BLAS table/capacity");
    s.resources.resize(meshes_.size());
    for (size_t i = 0; i < meshes_.size(); ++i) {
        s.resources[i] = meshes_[i].resourceID;
        meshes_[i].lastReader = std::max(frame, meshes_[i].lastReader);
    }
    s.capacity = capacity;
    s.frame = frame;
    s.tableGeneration = tableGeneration_;
    if (action == RtTlasAction::Build) s.lastBuild = frame;
}

void RtScene::completeFrame(u64 frame) {
    if (completedFrame_ && frame < *completedFrame_)
        throw std::invalid_argument("RT completed frame cannot go backwards");
    completedFrame_ = frame;
}

void RtScene::collectRetired(std::vector<u64>& out) {
    out.clear();
    if (!completedFrame_) return;
    std::erase_if(retired_, [&](const Retired& old) {
        if (old.lastReader > *completedFrame_) return false;
        for (const auto& s : slots_)
            if (old.mesh < s.resources.size() && s.resources[old.mesh] == old.resourceID) return false;
        out.push_back(old.resourceID);
        return true;
    });
}

} // namespace phosphor
