#pragma once

#include "core/types.h"

#include <optional>
#include <span>
#include <vector>

namespace phosphor {

// In priority order: a later kind replaces an earlier one that is still due.
enum class RtWorkKind : u8 { None, Compact, Refit, Build };
enum class RtTlasAction : u8 { Build, Refit };

struct RtWork {
    u32 mesh = 0;
    RtWorkKind kind = RtWorkKind::None;
};
struct RtBlasRecord {
    u64 resourceID = 0, bytes = 0;
    u64 compactBytes = 0; // The destination size while a compaction is due.
    u64 version = 0;      // Of the content: an asynchronous size query answers for one version.
    RtWorkKind due = RtWorkKind::None;
    bool compacted = false;
};

// Portable ownership ledger; the backend owns the actual GPU resources.
// All calls are on the rendering thread. Publication happens only after an
// AS build/copy has been scheduled; frame is its submission frame. Calls that
// modify an AS in place must be ordered by the render graph after its readers.
// Resource IDs must be unique among active AND retired resources. The backend
// releases an old resource only after collectRetired returns it, then still
// uses GpuMemory's deferred release. completeFrame means ALL relevant queues
// completed that frame; never just that CPU encoding ended.
class RtScene {
public:
    explicit RtScene(u32 frameSlots) : slots_(frameSlots) {}
    // The next mesh, with its built AS.
    void add(u64 resourceID, u64 bytes);
    // New vertices for a mesh; a refit cannot express a topology change.
    void request(u32 mesh, bool rebuild);
    void plan(bool compact, std::vector<RtWork>& out) const;

    // A built or compacted AS takes the place of the mesh's current one.
    void replace(u32 mesh, u64 resourceID, u64 bytes, u64 frame);
    void markRefitted(u32 mesh);
    // The answer to a size query of that content version; a stale one is ignored.
    void queueCompaction(u32 mesh, u64 compactBytes, u64 version);

    [[nodiscard]] RtTlasAction tlasAction(u32 slot, u32 capacity, u64 frame, u32 rebuildEvery) const;
    // Records a successfully encoded TLAS snapshot of the CURRENT BLAS table.
    // A busy slot cannot be overwritten.
    void commitSnapshot(u32 slot, u32 capacity, u64 frame, RtTlasAction action);
    void completeFrame(u64 frame);
    void collectRetired(std::vector<u64>& resourceIDs);

    [[nodiscard]] std::span<const RtBlasRecord> meshes() const { return meshes_; }
    [[nodiscard]] const RtBlasRecord& mesh(u32 index) const { return meshes_.at(index); }

private:
    // No frame after its retirement reads a resource: that frame publishes the new
    // table, and a TLAS that names an older table is rebuilt before it is traced.
    struct Retired {
        u64 resourceID = 0, frame = 0;
    };
    struct Snapshot {
        u32 capacity = 0; // Zero: never built.
        u64 frame = 0, lastBuild = 0, tableGeneration = 0;
    };
    void claim(u64 resourceID, u64 bytes);
    std::vector<RtBlasRecord> meshes_;
    std::vector<Retired> retired_;
    std::vector<Snapshot> slots_;
    std::optional<u64> completedFrame_;
    u64 tableGeneration_ = 0;
};

} // namespace phosphor
