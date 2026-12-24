#pragma once

#include "core/types.h"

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
// All calls are on the rendering thread, in the order of the frames. A call
// that names a frame describes work of that frame, which must encode it; work
// that modifies an AS in place is ordered by the render graph after its
// readers. Resource IDs must be unique among active AND retired resources. The
// backend releases an old resource only after collectRetired returns it, then
// still uses GpuMemory's deferred release.
class RtScene {
public:
    explicit RtScene(u32 frameSlots) : slots_(frameSlots) {}
    // The next mesh, with its built AS.
    void add(u64 resourceID, u64 bytes);
    // New vertices for a mesh; a refit cannot express a topology change.
    void request(u32 mesh, bool rebuild);
    // The work that is due; a compaction only when `compact`. The caller serves
    // each item with replace or markRefitted before the next request for its
    // mesh: a request in between would be lost.
    void plan(bool compact, std::vector<RtWork>& out) const;

    // A built or compacted AS takes the place of the mesh's current one.
    void replace(u32 mesh, u64 resourceID, u64 bytes, u64 frame);
    void markRefitted(u32 mesh);
    // The answer to a size query of that content version; a stale one is ignored.
    void queueCompaction(u32 mesh, u64 compactBytes, u64 version);

    // What brings the slot's TLAS up to date with the BLAS table of this frame.
    // No earlier frame of the slot may still be in flight.
    [[nodiscard]] RtTlasAction updateTlas(u32 slot, u32 capacity, u64 frame, u32 rebuildEvery);
    // framesDone counts the frames completed on ALL queues, not just encoded.
    void collectRetired(u64 framesDone, std::vector<u64>& resourceIDs);

    [[nodiscard]] std::span<const RtBlasRecord> meshes() const { return meshes_; }
    [[nodiscard]] const RtBlasRecord& mesh(u32 index) const { return meshes_.at(index); }

private:
    // The frame of its retirement is the last that reads a resource: a TLAS that
    // names it is rebuilt before a later frame traces it.
    struct Retired {
        u64 resourceID = 0, frame = 0;
    };
    struct Tlas {
        u32 capacity = 0; // Zero: names no table or an older one.
        u64 lastBuild = 0;
    };
    void claim(u64 resourceID, u64 bytes);
    std::vector<RtBlasRecord> meshes_;
    std::vector<Retired> retired_;
    std::vector<Tlas> slots_;
};

} // namespace phosphor
