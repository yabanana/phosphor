#include "renderer/forward_frame_inputs.h"

#include <doctest/doctest.h>
#include <array>

using namespace phosphor;

namespace {

struct Table {
    std::array<u64, 17> slots{};
    void setAddress(u64 address, u32 index) { slots.at(index) = address; }
};

struct Scene {
    Table draw, forward;
    void bindFrameInputs(const ForwardFrameInputs& inputs) { inputs.bindScene(draw, forward, 101); }
};

struct Mesh {
    u64 gate = 102;
    Table first, second;
    u64 drawGateAddress() const { return gate; }
    void bindFrameInputs(const ForwardFrameInputs& inputs) { inputs.bindMesh(std::array{&first, &second}); }
};

struct Visibility {
    u64 poses = 103;
    u64 temporal = 104;
    u64 previousPoseAddress() const { return poses; }
    u64 temporalAddress() const { return temporal; }
};

struct Lighting {
    ForwardFrameInputs::Guide guide{105, 106};
    ForwardFrameInputs::Guide receiverGuide() const { return guide; }
};

struct Frame {
    Scene scene;
    Mesh mesh;
    Visibility visibility;
    Lighting lighting;

    void bind(bool withMesh, bool withVisibility, bool withLighting) {
        ForwardFrameInputs::bind(scene, withMesh ? &mesh : nullptr, withVisibility ? &visibility : nullptr,
                                 withLighting ? &lighting : nullptr);
    }
};

} // namespace

TEST_CASE("rf.85.temporal-pair") {
    Frame frame;
    SUBCASE("missing poses") { frame.visibility.poses = 0; }
    SUBCASE("missing temporal parameters") { frame.visibility.temporal = 0; }
    CHECK_THROWS_WITH_AS(frame.bind(true, true, false), "Incomplete visibility history inputs", std::logic_error);
    CHECK(frame.scene.draw.slots[8] == 0);
}

TEST_CASE("rf.85.guide-pair") {
    Frame frame;
    SUBCASE("missing guide address") { frame.lighting.guide.address = 0; }
    SUBCASE("missing DI parameters") { frame.lighting.guide.params = 0; }
    CHECK_THROWS_WITH_AS(frame.bind(true, true, true), "Incomplete direct-lighting receiver inputs", std::logic_error);
    CHECK(frame.mesh.first.slots[16] == 0);
}

TEST_CASE("rf.85.visibility-needs-gate") {
    Frame frame;
    frame.mesh.gate = 0;
    CHECK_THROWS_WITH_AS(frame.bind(true, true, false), "Missing mesh draw gate", std::logic_error);
    CHECK_THROWS_WITH_AS(frame.bind(false, true, false), "Missing mesh draw gate", std::logic_error);
}

TEST_CASE("forward frame: every active producer supplies exactly its own slots") {
    for (u32 mask = 0; mask < 256; ++mask) {
        CAPTURE(mask);
        Frame frame;
        const bool mesh = mask & 1, visibility = mask & 2, direct = mask & 4;
        if (!(mask & 8)) frame.mesh.gate = 0;
        if (!(mask & 16)) frame.visibility.poses = 0;
        if (!(mask & 32)) frame.visibility.temporal = 0;
        if (!(mask & 64)) frame.lighting.guide.address = 0;
        if (!(mask & 128)) frame.lighting.guide.params = 0;

        const bool validMesh = !mesh || (mask & 8);
        const bool validVisibility = !visibility || (mesh && (mask & 48) == 48);
        const bool validLighting = !direct || (visibility && (mask & 192) == 192);
        if (!validMesh || !validVisibility || !validLighting) {
            CHECK_THROWS_AS(frame.bind(mesh, visibility, direct), std::logic_error);
            for (const Table* table : {&frame.scene.draw, &frame.scene.forward, &frame.mesh.first, &frame.mesh.second})
                CHECK(table->slots == Table{}.slots);
            continue;
        }
        REQUIRE_NOTHROW(frame.bind(mesh, visibility, direct));
        CHECK(frame.scene.draw.slots[8] == (mesh ? 102 : 101));
        CHECK(frame.scene.forward.slots[7] == (visibility ? 103 : 0));
        CHECK(frame.scene.forward.slots[8] == (visibility ? 104 : 0));
        CHECK(frame.mesh.first.slots[16] == (visibility ? 104 : 0));
        CHECK(frame.mesh.second.slots[16] == (visibility ? 104 : 0));
        CHECK(frame.scene.forward.slots[11] == (direct ? 105 : 0));
        CHECK(frame.scene.forward.slots[12] == (direct ? 106 : 0));
    }
}

TEST_CASE("forward frame: a transparent dispatch, a new view and a guide change leave no stale addresses") {
    Frame frame;
    frame.bind(true, true, true);
    frame.scene.draw.setAddress(101, 8); // The second, transparent ICB always uses the open word.
    frame.mesh.gate = 202;
    frame.visibility = {203, 204};
    struct Buffer {
        u64 gpuAddress() const { return 205; }
    };
    const Buffer guide;
    const auto allocated = ForwardFrameInputs::Guide::forReceiver(&guide, 206);
    CHECK(allocated.address == 205);
    CHECK(allocated.params == 206);
    frame.lighting.guide = ForwardFrameInputs::Guide::forReceiver(static_cast<const Buffer*>(nullptr), 206);
    frame.bind(true, true, true);
    CHECK(frame.scene.draw.slots[8] == 202);
    CHECK(frame.scene.forward.slots[7] == 203);
    CHECK(frame.scene.forward.slots[8] == 204);
    CHECK(frame.mesh.first.slots[16] == 204);
    CHECK(frame.mesh.second.slots[16] == 204);
    CHECK(frame.scene.forward.slots[11] == 206);
    CHECK(frame.scene.forward.slots[12] == 206);
}
