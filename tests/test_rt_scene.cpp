#include <doctest/doctest.h>
#include "renderer/rt_scene.h"

using namespace phosphor;

namespace {
std::vector<RtWork> plan(const RtScene& scene, bool compact = true) {
    std::vector<RtWork> work;
    scene.plan(compact, work);
    return work;
}
std::vector<u64> collect(RtScene& scene, u64 framesDone) {
    std::vector<u64> ids;
    scene.collectRetired(framesDone, ids);
    return ids;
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
    CHECK_THROWS(scene.markRefitted(0));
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
    scene.markRefitted(0);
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
        scene.markRefitted(0);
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
        scene.markRefitted(0);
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
    CHECK_THROWS(scene.markRefitted(0));
    scene.replace(0, 101, 4096, 1);
    CHECK(plan(scene).empty());
}

TEST_CASE("RT TLAS rebuild policy tracks capacity, table publication and explicit interval") {
    RtScene scene(1);
    scene.add(100, 4096);
    CHECK(scene.updateTlas(0, 100, 0, 0) == RtTlasAction::Build);
    CHECK(scene.updateTlas(0, 100, 3, 0) == RtTlasAction::Refit);
    CHECK(scene.updateTlas(0, 100, 1000, 0) == RtTlasAction::Refit);
    CHECK(scene.updateTlas(0, 100, 11, 12) == RtTlasAction::Refit);
    CHECK(scene.updateTlas(0, 100, 12, 12) == RtTlasAction::Build);
    CHECK(scene.updateTlas(0, 100, 13, 12) == RtTlasAction::Refit);
    CHECK(scene.updateTlas(0, 101, 14, 0) == RtTlasAction::Build);
    CHECK(scene.updateTlas(0, 100, 15, 0) == RtTlasAction::Build);
    scene.request(0, false);
    scene.markRefitted(0); // In place: the TLAS still names the same AS.
    CHECK(scene.updateTlas(0, 100, 16, 0) == RtTlasAction::Refit);
    scene.request(0, true);
    scene.replace(0, 101, 2048, 17);
    CHECK(scene.updateTlas(0, 100, 17, 0) == RtTlasAction::Build);
    scene.add(200, 4096);
    CHECK(scene.updateTlas(0, 100, 18, 0) == RtTlasAction::Build);
}

TEST_CASE("RT retired structure is released once its retirement frame is done") {
    RtScene scene(3);
    scene.add(100, 4096);
    scene.add(200, 4096);
    CHECK(scene.updateTlas(0, 10, 0, 0) == RtTlasAction::Build);
    CHECK(scene.updateTlas(1, 10, 1, 0) == RtTlasAction::Build);
    for (u32 mesh : {0u, 1u}) scene.queueCompaction(mesh, 2048, scene.mesh(mesh).version);
    scene.replace(0, 101, 2048, 2); // The copies read the old structures in frame 2.
    scene.replace(1, 201, 2048, 2);
    CHECK(scene.updateTlas(2, 10, 2, 0) == RtTlasAction::Build);
    CHECK(collect(scene, 2).empty()); // Frames 0 and 1 are done.
    CHECK(collect(scene, 3) == std::vector<u64>{100, 200});
    CHECK(collect(scene, 3).empty());
    // Slots 0 and 1 still hold a TLAS over the old structures: no frame can trace one before rebuilding it.
    CHECK(scene.updateTlas(0, 10, 3, 0) == RtTlasAction::Build);
    CHECK(scene.updateTlas(1, 10, 4, 0) == RtTlasAction::Build);
    CHECK(scene.updateTlas(2, 10, 5, 0) == RtTlasAction::Refit);
}

TEST_CASE("RT retirement in frame zero waits for its completion") {
    RtScene scene(3);
    scene.add(1, 4096);
    scene.queueCompaction(0, 1024, scene.mesh(0).version);
    scene.replace(0, 2, 1024, 0);
    CHECK(collect(scene, 0).empty());
    CHECK(collect(scene, 1) == std::vector<u64>{1});
}

TEST_CASE("RT registry enforces ownership and valid sizes") {
    RtScene scene(1);
    CHECK_THROWS(scene.add(0, 4096));
    CHECK_THROWS(scene.add(1, 0));
    scene.add(1, 4096);
    CHECK_THROWS(scene.add(1, 4096));
    CHECK_THROWS(scene.replace(0, 1, 4096, 1)); // The current AS cannot retire itself.
    CHECK_THROWS(scene.queueCompaction(0, 0, scene.mesh(0).version));
    CHECK_THROWS(scene.queueCompaction(0, 8192, scene.mesh(0).version));
    CHECK_THROWS((void)scene.updateTlas(1, 1, 0, 0));
    scene.replace(0, 2, 4096, 1);
    CHECK_THROWS(scene.add(1, 4096)); // A retired ID is still owned.
    CHECK(collect(scene, 2) == std::vector<u64>{1});
    CHECK_NOTHROW(scene.add(1, 4096));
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
    scene.markRefitted(0);
    scene.plan(true, work);
    CHECK(work.empty());
    CHECK(work.data() == address);
}
