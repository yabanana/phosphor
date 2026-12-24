#include <doctest/doctest.h>
#include "renderer/rt_scene.h"

using namespace phosphor;

namespace {
std::vector<RtWork> plan(const RtScene& scene, bool compact = true) {
    std::vector<RtWork> work;
    scene.plan(compact, work);
    return work;
}
std::vector<u64> collect(RtScene& scene) {
    std::vector<u64> ids;
    scene.collectRetired(ids);
    return ids;
}
RtTlasAction trace(RtScene& scene, u32 slot, u32 capacity, u64 frame) {
    const auto action = scene.tlasAction(slot, capacity, frame, 0);
    scene.commitSnapshot(slot, capacity, frame, action);
    return action;
}
} // namespace

TEST_CASE("RT lifecycle plans compaction, refit and rebuild in priority order") {
    RtScene scene(3);
    scene.add(100, 4096);
    scene.add(200, 4096);
    CHECK(plan(scene).empty());
    scene.queueCompaction(0, 2048, scene.mesh(0).version);
    scene.queueCompaction(1, 1024, scene.mesh(1).version);
    CHECK(plan(scene, false).empty());
    auto work = plan(scene);
    REQUIRE(work.size() == 2);
    CHECK(work[0].mesh == 0);
    CHECK(work[0].kind == RtWorkKind::Compact);
    CHECK(work[1].mesh == 1);
    scene.request(0, false);
    work = plan(scene, false);
    REQUIRE(work.size() == 1);
    CHECK(work[0].kind == RtWorkKind::Refit);
    scene.request(0, true);
    scene.request(0, false); // The rebuild is still due: its triangles are not in the AS yet.
    work = plan(scene, false);
    REQUIRE(work.size() == 1);
    CHECK(work[0].kind == RtWorkKind::Build);
    CHECK_THROWS(scene.markRefitted(0, 1));
    scene.replace(0, 101, 4096, 1);
    CHECK(plan(scene, false).empty());
    CHECK_FALSE(scene.mesh(0).compacted);
}

TEST_CASE("RT compacted structures stay compacted across refits until a rebuild") {
    RtScene scene(3);
    scene.add(100, 4096);
    scene.queueCompaction(0, 2048, scene.mesh(0).version);
    CHECK(scene.mesh(0).compactBytes == 2048);
    scene.replace(0, 101, 2048, 0);
    CHECK(scene.mesh(0).compacted);
    CHECK(plan(scene).empty());
    scene.request(0, false);
    scene.markRefitted(0, 1);
    CHECK(scene.mesh(0).compacted);
    scene.request(0, true);
    scene.replace(0, 102, 4096, 2);
    CHECK_FALSE(scene.mesh(0).compacted);
}

TEST_CASE("RT late size queries never compact newer content") {
    RtScene scene(3);
    scene.add(100, 4096);
    const auto queried = scene.mesh(0).version;
    SUBCASE("refitted since") {
        scene.request(0, false);
        scene.markRefitted(0, 1);
        scene.queueCompaction(0, 2048, queried);
        CHECK(plan(scene).empty());
        scene.queueCompaction(0, 2048, scene.mesh(0).version);
        REQUIRE(plan(scene).size() == 1);
        CHECK(plan(scene)[0].kind == RtWorkKind::Compact);
    }
    SUBCASE("rebuilt since") {
        scene.request(0, true);
        scene.replace(0, 101, 8192, 1);
        scene.queueCompaction(0, 2048, queried);
        CHECK(plan(scene).empty());
    }
    SUBCASE("compacted since") {
        scene.queueCompaction(0, 2048, queried);
        scene.replace(0, 101, 2048, 1);
        scene.queueCompaction(0, 1024, queried);
        CHECK(plan(scene).empty());
    }
    SUBCASE("refit requested, not encoded") {
        scene.request(0, false);
        scene.queueCompaction(0, 2048, queried);
        CHECK(plan(scene)[0].kind == RtWorkKind::Refit);
        scene.markRefitted(0, 1);
        CHECK(plan(scene).empty());
    }
}

TEST_CASE("rf.56a.forced_rebuild_covers_topology") {
    RtScene scene(3);
    scene.add(100, 4096);
    scene.queueCompaction(0, 2048, scene.mesh(0).version);
    scene.request(0, true); // The size describes the old triangles.
    const auto work = plan(scene);
    REQUIRE(work.size() == 1);
    CHECK(work[0].kind == RtWorkKind::Build);
    CHECK_THROWS(scene.markRefitted(0, 1));
    scene.replace(0, 101, 4096, 1);
    CHECK(plan(scene).empty());
}

TEST_CASE("RT TLAS rebuild policy tracks capacity, table publication and explicit interval") {
    RtScene scene(1);
    scene.add(100, 4096);
    CHECK(trace(scene, 0, 100, 0) == RtTlasAction::Build);
    scene.completeFrame(0);
    CHECK(scene.tlasAction(0, 100, 3, 0) == RtTlasAction::Refit);
    CHECK(scene.tlasAction(0, 101, 3, 0) == RtTlasAction::Build);
    CHECK(scene.tlasAction(0, 100, 1000, 0) == RtTlasAction::Refit);
    CHECK(scene.tlasAction(0, 100, 11, 12) == RtTlasAction::Refit);
    CHECK(scene.tlasAction(0, 100, 12, 12) == RtTlasAction::Build);
    scene.commitSnapshot(0, 100, 12, RtTlasAction::Build);
    scene.completeFrame(12);
    CHECK(scene.tlasAction(0, 100, 13, 12) == RtTlasAction::Refit);
    scene.request(0, false);
    scene.markRefitted(0, 13); // In place: the TLAS still names the same AS.
    CHECK(scene.tlasAction(0, 100, 13, 0) == RtTlasAction::Refit);
    scene.request(0, true);
    scene.replace(0, 101, 2048, 13);
    CHECK(scene.tlasAction(0, 100, 14, 0) == RtTlasAction::Build);
    CHECK_THROWS(scene.commitSnapshot(0, 100, 14, RtTlasAction::Refit));
}

TEST_CASE("RT retired structure outlives every TLAS snapshot that names it") {
    RtScene scene(3);
    scene.add(100, 4096);
    trace(scene, 0, 10, 0);
    trace(scene, 1, 10, 1);
    // Slot 2 was never used and must not hold an artificial version/frame.
    scene.queueCompaction(0, 2048, scene.mesh(0).version);
    scene.replace(0, 101, 2048, 2); // The copy reads the old AS in frame 2.
    scene.completeFrame(1);
    CHECK(collect(scene).empty());
    scene.completeFrame(2);
    CHECK(collect(scene).empty());
    CHECK(trace(scene, 0, 10, 3) == RtTlasAction::Build);
    CHECK(collect(scene).empty()); // Slot 1 still names the old AS.
    CHECK(trace(scene, 1, 10, 4) == RtTlasAction::Build);
    CHECK(collect(scene) == std::vector<u64>{100});
    CHECK(collect(scene).empty());
}

TEST_CASE("RT copy completion alone releases a structure no snapshot names") {
    RtScene scene(3);
    scene.add(1, 4096);
    scene.queueCompaction(0, 1024, scene.mesh(0).version);
    scene.replace(0, 2, 1024, 0);
    CHECK(collect(scene).empty()); // Frame zero is not implicitly done.
    scene.completeFrame(0);
    CHECK(collect(scene) == std::vector<u64>{1});
}

TEST_CASE("RT registry enforces ownership and safe ring replacement") {
    RtScene scene(1);
    CHECK_THROWS(scene.add(0, 4096));
    CHECK_THROWS(scene.add(1, 0));
    scene.add(1, 4096);
    CHECK_THROWS(scene.add(1, 4096));
    CHECK_THROWS(scene.replace(0, 1, 4096, 1)); // The current AS cannot retire itself.
    CHECK_THROWS(scene.queueCompaction(0, 0, scene.mesh(0).version));
    CHECK_THROWS(scene.queueCompaction(0, 8192, scene.mesh(0).version));
    trace(scene, 0, 1, 0);
    CHECK_THROWS(trace(scene, 0, 1, 1));
    scene.completeFrame(0);
    scene.replace(0, 2, 4096, 1);
    CHECK_THROWS(scene.add(1, 4096)); // A retired ID is still owned.
    trace(scene, 0, 1, 1);
    scene.completeFrame(1);
    CHECK(collect(scene) == std::vector<u64>{1});
    CHECK_NOTHROW(scene.add(1, 4096));
    CHECK_THROWS(scene.completeFrame(0));
}

TEST_CASE("RT output work vectors reuse preallocated capacity") {
    RtScene scene(1);
    scene.add(1, 4096);
    scene.request(0, false);
    std::vector<RtWork> work;
    work.reserve(8);
    const auto* address = work.data();
    scene.plan(true, work);
    CHECK(work.size() == 1);
    scene.markRefitted(0, 0);
    scene.plan(true, work);
    CHECK(work.empty());
    CHECK(work.data() == address);
}
