#include "rendergraph/graph_lint.h"
#include "rendergraph/render_graph.h"
#include "rendergraph/tbdr_passes.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <string>
#include <utility>

using namespace phosphor;
using namespace phosphor::rg;

namespace {

TextureDesc colorDesc(u32 w = 1280, u32 h = 720, Format f = Format::BGRA8Unorm) {
    TextureDesc d;
    d.format = f;
    d.width  = w;
    d.height = h;
    return d;
}

TextureDesc depthDesc(u32 w = 1280, u32 h = 720) { return colorDesc(w, h, Format::Depth32Float); }

ClearValue clearColor(float r) {
    ClearValue c;
    c.color[0] = r;
    return c;
}

CompiledGraph build(const RenderGraph& graph, bool fuse = true) {
    CompiledGraph c = compile(graph, {.fuseRasterPasses = fuse});
    REQUIRE(c.ok);
    return c;
}

const AttachmentPlan* findAttachment(const RenderGroup& g, u32 resource) {
    for (const AttachmentPlan& a : g.attachments) {
        if (a.resource == resource) return &a;
    }
    return nullptr;
}

} // namespace

// The real frame: Forward (drawable Clear + transient depth Clear) then ImGui
// (drawable Preserve).
static void buildEngineFrame(RenderGraph& g, TextureRef& drawable, TextureRef& depthOut) {
    drawable = g.importTexture("drawable", colorDesc(), ImportOutput);
    TextureRef color = drawable;
    g.addPass("Forward", PassType::Raster, [&](PassBuilder& b) {
        color = b.writeColor(color, 0, LoadIntent::Clear, clearColor(0.1f));
        TextureRef d = b.createTexture("depth", depthDesc());
        ClearValue cv;
        cv.depth = 0.0f;
        depthOut = b.writeDepth(d, LoadIntent::Clear, cv);
    }, nullptr);
    g.addPass("ImGui", PassType::Raster, [&](PassBuilder& b) {
        color = b.writeColor(color, 0, LoadIntent::Preserve);
    }, nullptr);
}

TEST_CASE("tbdr: engine frame fuses Forward and ImGui into one render pass") {
    RenderGraph g;
    TextureRef drawable, depth;
    buildEngineFrame(g, drawable, depth);
    const CompiledGraph c = build(g);
    REQUIRE(c.ok);
    REQUIRE(c.renderGroups.size() == 1);
    const RenderGroup& grp = c.renderGroups[0];
    CHECK(grp.firstPosition == 0);
    CHECK(grp.lastPosition == 1);
    CHECK(grp.width == 1280);
    CHECK(grp.height == 720);
    CHECK(grp.sampleCount == 1);
    REQUIRE(grp.attachments.size() == 2);

    const AttachmentPlan* col = findAttachment(grp, drawable.resource);
    REQUIRE(col);
    CHECK_FALSE(col->depth);
    CHECK(col->slot == 0);
    CHECK(col->load == LoadIntent::Clear);
    CHECK(col->store == StoreAction::Store);
    CHECK(col->clear.color[0] == doctest::Approx(0.1f));

    const AttachmentPlan* dep = findAttachment(grp, depth.resource);
    REQUIRE(dep);
    CHECK(dep->depth);
    CHECK(dep->load == LoadIntent::Clear);
    CHECK(dep->store == StoreAction::DontCare);
    CHECK_FALSE(dep->readOnly);

    CHECK(c.memoryless[depth.resource]);
    CHECK_FALSE(c.memoryless[drawable.resource]);

    CHECK(c.groupOfPosition == std::vector<u32>{0, 0});
    REQUIRE(c.encoders.size() == 1);
    CHECK(c.encoders[0].type == PassType::Raster);
    CHECK(c.encoders[0].firstPosition == 0);
    CHECK(c.encoders[0].lastPosition == 1);
    CHECK(c.encoderOfPosition == std::vector<u32>{0, 0});
}

TEST_CASE("tbdr: fuse=false keeps two groups, depth stays memoryless") {
    RenderGraph g;
    TextureRef drawable, depth;
    buildEngineFrame(g, drawable, depth);
    const CompiledGraph c = build(g, false);
    REQUIRE(c.renderGroups.size() == 2);
    const AttachmentPlan* fwd = findAttachment(c.renderGroups[0], drawable.resource);
    REQUIRE(fwd);
    CHECK(fwd->load == LoadIntent::Clear);
    CHECK(fwd->store == StoreAction::Store); // read by the overlay's load
    const AttachmentPlan* ov = findAttachment(c.renderGroups[1], drawable.resource);
    REQUIRE(ov);
    CHECK(ov->load == LoadIntent::Preserve);
    CHECK(ov->store == StoreAction::Store); // ImportOutput
    CHECK(c.renderGroups[1].attachments.size() == 1);
    const AttachmentPlan* dep = findAttachment(c.renderGroups[0], depth.resource);
    REQUIRE(dep);
    CHECK(dep->store == StoreAction::DontCare);
    CHECK(c.memoryless[depth.resource]);
    CHECK(c.encoders.size() == 2);
    CHECK(c.encoderOfPosition == std::vector<u32>{0, 1});
}

TEST_CASE("tbdr: sampling an attachment of the previous pass breaks fusion") {
    RenderGraph g;
    TextureRef out = g.importTexture("out", colorDesc(), ImportOutput);
    TextureRef mid;
    g.addPass("GBuffer", PassType::Raster, [&](PassBuilder& b) {
        mid = b.createTexture("mid", colorDesc());
        mid = b.writeColor(mid, 0, LoadIntent::Clear);
    }, nullptr);
    g.addPass("Lighting", PassType::Raster, [&](PassBuilder& b) {
        b.read(mid, Usage::ShaderRead, StageFragment);
        out = b.writeColor(out, 0, LoadIntent::Discard);
    }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 2);
    const AttachmentPlan* a = findAttachment(c.renderGroups[0], mid.resource);
    REQUIRE(a);
    CHECK(a->store == StoreAction::Store);
    CHECK(a->load == LoadIntent::Clear);
    CHECK_FALSE(c.memoryless[mid.resource]);
    const AttachmentPlan* o = findAttachment(c.renderGroups[1], out.resource);
    REQUIRE(o);
    CHECK(o->load == LoadIntent::Discard);
    CHECK(o->store == StoreAction::Store);
}

TEST_CASE("tbdr: a write of something a group member samples breaks fusion") {
    RenderGraph g;
    TextureRef src = g.importTexture("src", colorDesc(), ImportContentsDefined);
    TextureRef out = g.importTexture("out", colorDesc(), ImportOutput);
    g.addPass("A", PassType::Raster, [&](PassBuilder& b) {
        b.read(src, Usage::ShaderRead, StageFragment);
        out = b.writeColor(out, 0, LoadIntent::Clear);
    }, nullptr);
    g.addPass("B", PassType::Raster, [&](PassBuilder& b) {
        src = b.write(src, Usage::ShaderWrite, StageFragment);
        out = b.writeColor(out, 0, LoadIntent::Preserve);
    }, nullptr);
    const CompiledGraph c = build(g);
    CHECK(c.renderGroups.size() == 2);
}

// The two targets have their own slots: only the size or the sample count separates the passes.
TEST_CASE("tbdr: mismatched sizes give two groups") {
    for (const auto [width, height] : {std::pair{640u, 720u}, std::pair{1280u, 360u}}) {
        CAPTURE(width);
        RenderGraph g;
        TextureRef a = g.importTexture("a", colorDesc(1280, 720), ImportOutput);
        TextureRef b2 = g.importTexture("b", colorDesc(width, height), ImportOutput);
        g.addPass("P1", PassType::Raster, [&](PassBuilder& b) { a = b.writeColor(a, 0, LoadIntent::Clear); }, nullptr);
        g.addPass("P2", PassType::Raster, [&](PassBuilder& b) { b2 = b.writeColor(b2, 1, LoadIntent::Clear); },
                  nullptr);
        const CompiledGraph c = build(g);
        REQUIRE(c.renderGroups.size() == 2);
        CHECK(c.renderGroups[0].width == 1280);
        CHECK(c.renderGroups[0].height == 720);
        CHECK(c.renderGroups[1].width == width);
        CHECK(c.renderGroups[1].height == height);
    }
}

TEST_CASE("tbdr: sample count mismatch gives two groups") {
    RenderGraph g;
    TextureDesc msaa = colorDesc();
    msaa.sampleCount = 4;
    TextureRef a = g.importTexture("a", colorDesc(), ImportOutput);
    TextureRef m = g.importTexture("m", msaa, ImportOutput);
    g.addPass("P1", PassType::Raster, [&](PassBuilder& b) { a = b.writeColor(a, 0, LoadIntent::Clear); }, nullptr);
    g.addPass("P2", PassType::Raster, [&](PassBuilder& b) { m = b.writeColor(m, 1, LoadIntent::Clear); }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 2);
    CHECK(c.renderGroups[1].sampleCount == 4);
}

TEST_CASE("tbdr: slot conflict gives two groups") {
    RenderGraph g;
    TextureRef a = g.importTexture("a", colorDesc(), ImportOutput);
    TextureRef b2 = g.importTexture("b", colorDesc(), ImportOutput);
    g.addPass("P1", PassType::Raster, [&](PassBuilder& b) { a = b.writeColor(a, 0, LoadIntent::Clear); }, nullptr);
    g.addPass("P2", PassType::Raster, [&](PassBuilder& b) { b2 = b.writeColor(b2, 0, LoadIntent::Clear); },
              nullptr);
    CHECK(build(g).renderGroups.size() == 2);
}

TEST_CASE("tbdr: distinct slots fuse into one group with several attachments") {
    RenderGraph g;
    TextureRef a = g.importTexture("a", colorDesc(), ImportOutput);
    TextureRef b2 = g.importTexture("b", colorDesc(), ImportOutput);
    g.addPass("P1", PassType::Raster, [&](PassBuilder& b) { a = b.writeColor(a, 0, LoadIntent::Clear); }, nullptr);
    g.addPass("P2", PassType::Raster, [&](PassBuilder& b) { b2 = b.writeColor(b2, 1, LoadIntent::Clear); },
              nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 1);
    REQUIRE(c.renderGroups[0].attachments.size() == 2);
    CHECK(c.renderGroups[0].attachments[0].slot == 0);
    CHECK(c.renderGroups[0].attachments[1].slot == 1);
}

TEST_CASE("tbdr: a standalone pass never shares a render group (F15.1 ticket 15)") {
    // Distinct slots would fuse (previous test); a standalone member closes the group to the previous AND to the next pass.
    for (int standalonePass : {0, 1, 2}) {
        RenderGraph g;
        TextureRef a = g.importTexture("a", colorDesc(), ImportOutput);
        TextureRef b2 = g.importTexture("b", colorDesc(), ImportOutput);
        TextureRef c2 = g.importTexture("c", colorDesc(), ImportOutput);
        g.addPass("P1", PassType::Raster, [&](PassBuilder& b) { a = b.writeColor(a, 0, LoadIntent::Clear); if (standalonePass == 0) b.setStandalone(); }, nullptr);
        g.addPass("P2", PassType::Raster, [&](PassBuilder& b) { b2 = b.writeColor(b2, 1, LoadIntent::Clear); if (standalonePass == 1) b.setStandalone(); }, nullptr);
        g.addPass("P3", PassType::Raster, [&](PassBuilder& b) { c2 = b.writeColor(c2, 2, LoadIntent::Clear); if (standalonePass == 2) b.setStandalone(); }, nullptr);
        const CompiledGraph c = build(g);
        // 0: {P1} {P2 P3}; 1: {P1} {P2} {P3}; 2: {P1 P2} {P3}
        CHECK(c.renderGroups.size() == (standalonePass == 1 ? 3u : 2u));
    }
}

TEST_CASE("tbdr: same resource in a different slot gives two groups") {
    RenderGraph g;
    TextureRef a = g.importTexture("a", colorDesc(), ImportOutput);
    g.addPass("P1", PassType::Raster, [&](PassBuilder& b) { a = b.writeColor(a, 0, LoadIntent::Clear); }, nullptr);
    g.addPass("P2", PassType::Raster, [&](PassBuilder& b) { a = b.writeColor(a, 1, LoadIntent::Preserve); },
              nullptr);
    CHECK(build(g).renderGroups.size() == 2);
}

TEST_CASE("tbdr: a compute pass between raster passes separates the groups") {
    RenderGraph g;
    TextureRef drawable = g.importTexture("drawable", colorDesc(), ImportOutput);
    TextureRef buf;
    g.addPass("R1", PassType::Raster, [&](PassBuilder& b) {
        drawable = b.writeColor(drawable, 0, LoadIntent::Clear);
    }, nullptr);
    g.addPass("C", PassType::Compute, [&](PassBuilder& b) {
        buf = b.createTexture("scratch", colorDesc(64, 64));
        buf = b.write(buf, Usage::ShaderWrite, StageDispatch);
        b.setSideEffect();
    }, nullptr);
    g.addPass("R2", PassType::Raster, [&](PassBuilder& b) {
        drawable = b.writeColor(drawable, 0, LoadIntent::Preserve);
        b.read(buf, Usage::ShaderRead, StageFragment);
    }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 2);
    REQUIRE(c.order.size() == 3);
    CHECK(c.groupOfPosition[0] == 0);
    CHECK(c.groupOfPosition[1] == ~0u);
    CHECK(c.groupOfPosition[2] == 1);
    REQUIRE(c.encoders.size() == 3);
    CHECK(c.encoders[0].type == PassType::Raster);
    CHECK(c.encoders[1].type == PassType::Compute);
    CHECK(c.encoders[2].type == PassType::Raster);
    CHECK(c.encoderOfPosition == std::vector<u32>{0, 1, 2});
}

TEST_CASE("tbdr: compute and blit runs share one compute encoder") {
    RenderGraph g;
    BufferRef buf;
    g.addPass("C1", PassType::Compute, [&](PassBuilder& b) {
        buf = b.createBuffer("buf", BufferDesc{256});
        buf = b.write(buf, Usage::ShaderWrite, StageDispatch);
    }, nullptr);
    g.addPass("Blit", PassType::Blit, [&](PassBuilder& b) {
        b.read(buf, Usage::CopySrc, StageBlit);
        BufferRef dst = b.createBuffer("dst", BufferDesc{256});
        dst = b.write(dst, Usage::CopyDst, StageBlit);
        b.setSideEffect();
    }, nullptr);
    g.addPass("C2", PassType::Compute, [&](PassBuilder& b) {
        b.read(buf, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, nullptr);
    const CompiledGraph c = build(g);
    CHECK(c.renderGroups.empty());
    REQUIRE(c.encoders.size() == 1);
    CHECK(c.encoders[0].type == PassType::Compute);
    CHECK(c.encoders[0].queue == Queue::Graphics);
    CHECK(c.encoders[0].firstPosition == 0);
    CHECK(c.encoders[0].lastPosition == 2);
    CHECK(c.encoderOfPosition == std::vector<u32>{0, 0, 0});
    CHECK(c.groupOfPosition == std::vector<u32>{~0u, ~0u, ~0u});
}

TEST_CASE("tbdr: an async compute pass splits a compute run") {
    RenderGraph g;
    g.addPass("G1", PassType::Compute, [&](PassBuilder& b) { b.setSideEffect(); }, nullptr);
    g.addPass("A", PassType::Compute, Queue::AsyncCompute, [&](PassBuilder& b) { b.setSideEffect(); }, nullptr);
    g.addPass("G2", PassType::Compute, [&](PassBuilder& b) { b.setSideEffect(); }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.order.size() == 3);
    REQUIRE(c.encoders.size() == 3);
    CHECK(c.encoders[0].queue == Queue::Graphics);
    CHECK(c.encoders[1].queue == Queue::AsyncCompute);
    CHECK(c.encoders[2].queue == Queue::Graphics);
    CHECK(c.encoderOfPosition == std::vector<u32>{0, 1, 2});
}

TEST_CASE("tbdr: Discard loads as DontCare") {
    RenderGraph g;
    TextureRef out = g.importTexture("out", colorDesc(), ImportOutput);
    g.addPass("Full", PassType::Raster, [&](PassBuilder& b) {
        out = b.writeColor(out, 0, LoadIntent::Discard);
    }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 1);
    CHECK(c.renderGroups[0].attachments[0].load == LoadIntent::Discard);
    CHECK(c.renderGroups[0].attachments[0].store == StoreAction::Store);
}

TEST_CASE("tbdr: a pass that clears its attachments and reads them back loads nothing") {
    RenderGraph g;
    g.addPass("P", PassType::Raster, [&](PassBuilder& b) {
        b.readColor(b.writeColor(b.createTexture("color", colorDesc()), 0, LoadIntent::Clear, clearColor(0.5f)), 0);
        b.readDepth(b.writeDepth(b.createTexture("depth", depthDesc()), LoadIntent::Clear));
        b.setSideEffect();
    }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 1);
    REQUIRE(c.renderGroups[0].attachments.size() == 2);
    for (const AttachmentPlan& a : c.renderGroups[0].attachments) {
        CHECK(a.load == LoadIntent::Clear);
        CHECK_FALSE(a.readOnly);
    }
}

TEST_CASE("tbdr: a DepthRead-only group has a read-only depth loaded and stored when needed later") {
    RenderGraph g;
    TextureRef out = g.importTexture("out", colorDesc(), ImportOutput);
    TextureRef depth;
    g.addPass("Depth prepass", PassType::Raster, [&](PassBuilder& b) {
        depth = b.createTexture("depth", depthDesc());
        depth = b.writeDepth(depth, LoadIntent::Clear);
    }, nullptr);
    g.addPass("Sample depth", PassType::Compute, [&](PassBuilder& b) {
        b.read(depth, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, nullptr);
    g.addPass("Shade", PassType::Raster, [&](PassBuilder& b) {
        out = b.writeColor(out, 0, LoadIntent::Clear);
        b.readDepth(depth);
    }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 2);
    const RenderGroup& shade = c.renderGroups[1];
    const AttachmentPlan* d = findAttachment(shade, depth.resource);
    REQUIRE(d);
    CHECK(d->depth);
    CHECK(d->readOnly);
    CHECK(d->load == LoadIntent::Preserve);
    CHECK(d->store == StoreAction::DontCare); // nobody reads it after the group
    CHECK_FALSE(c.memoryless[depth.resource]);
    // The prepass stores it: the compute pass and the shading pass read it.
    const AttachmentPlan* pre = findAttachment(c.renderGroups[0], depth.resource);
    REQUIRE(pre);
    CHECK(pre->store == StoreAction::Store);
    CHECK_FALSE(pre->readOnly);
}

TEST_CASE("tbdr: a read-only depth needed by a later pass is stored") {
    RenderGraph g;
    TextureRef out = g.importTexture("out", colorDesc(), ImportOutput);
    TextureRef depth;
    g.addPass("Depth prepass", PassType::Raster, [&](PassBuilder& b) {
        depth = b.createTexture("depth", depthDesc());
        depth = b.writeDepth(depth, LoadIntent::Clear);
    }, nullptr);
    g.addPass("Shade", PassType::Raster, [&](PassBuilder& b) {
        out = b.writeColor(out, 0, LoadIntent::Clear);
        b.readDepth(depth);
    }, nullptr);
    g.addPass("Post", PassType::Compute, [&](PassBuilder& b) {
        b.read(depth, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 1);
    REQUIRE(c.renderGroups[0].attachments.size() == 2);
    const AttachmentPlan* d = findAttachment(c.renderGroups[0], depth.resource);
    REQUIRE(d);
    CHECK_FALSE(d->readOnly); // written by the prepass member of the same group
    CHECK(d->store == StoreAction::Store);
    CHECK_FALSE(c.memoryless[depth.resource]);
}

TEST_CASE("tbdr: a pure DepthRead group is readOnly") {
    RenderGraph g;
    TextureRef out = g.importTexture("out", colorDesc(), ImportOutput);
    TextureRef depth = g.importTexture("depth", depthDesc(), ImportContentsDefined);
    g.addPass("Shade", PassType::Raster, [&](PassBuilder& b) {
        out = b.writeColor(out, 0, LoadIntent::Clear);
        b.readDepth(depth);
    }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 1);
    const AttachmentPlan* d = findAttachment(c.renderGroups[0], depth.resource);
    REQUIRE(d);
    CHECK(d->readOnly);
    CHECK(d->depth);
    CHECK(d->load == LoadIntent::Preserve);
    CHECK(d->store == StoreAction::DontCare);
    CHECK_FALSE(c.memoryless[depth.resource]); // imported
}

// The errors of one raster pass "P" with the given setup.
static std::string refusal(RenderGraph& g, const RenderGraph::SetupFn& setup) {
    g.addPass("P", PassType::Raster, setup, nullptr);
    std::string all;
    for (const std::string& e : g.errors()) all += e;
    CHECK(compile(g).ok == all.empty());
    return all;
}

TEST_CASE("tbdr: a raster pass that can be no render pass is refused where it is declared") {
    RenderGraph g;
    const TextureRef a = g.importTexture("a", colorDesc(1280, 720), ImportContentsDefined | ImportOutput);
    const TextureRef b = g.importTexture("b", colorDesc(640, 360), ImportOutput);
    const TextureRef c = g.importTexture("c", colorDesc(1280, 720), ImportOutput);
    const TextureRef d = g.importTexture("d", depthDesc(), ImportContentsDefined | ImportOutput);
    const TextureRef e = g.importTexture("e", depthDesc(), ImportOutput);
    SUBCASE("no attachment") {
        CHECK(refusal(g, [&](PassBuilder& p) { p.read(a, Usage::ShaderRead, StageFragment); }) ==
              "pass 'P': raster pass without attachments");
    }
    SUBCASE("two sizes") {
        CHECK(refusal(g, [&](PassBuilder& p) {
                  p.writeColor(a, 0, LoadIntent::Clear);
                  p.writeColor(b, 1, LoadIntent::Clear);
              }) == "pass 'P': attachments differ in size or sample count ('a' vs 'b')");
    }
    SUBCASE("two resources in one slot") {
        CHECK(refusal(g, [&](PassBuilder& p) {
                  p.writeColor(c, 1, LoadIntent::Clear);
                  p.readColor(a, 1);
              }) == "pass 'P': color slot 1 bound to two resources");
    }
    SUBCASE("one resource in two slots") {
        CHECK(refusal(g, [&](PassBuilder& p) {
                  p.readColor(a, 0);
                  p.writeColor(a, 1, LoadIntent::Discard);
              }) == "pass 'P': 'a' bound to two color slots");
    }
    SUBCASE("two depth attachments") {
        CHECK(refusal(g, [&](PassBuilder& p) {
                  p.writeDepth(e, LoadIntent::Clear);
                  p.readDepth(d);
              }) == "pass 'P': more than one depth attachment");
    }
    SUBCASE("an attachment written by a shader") {
        CHECK(refusal(g, [&](PassBuilder& p) {
                  p.readColor(a, 0);
                  p.write(a, Usage::ShaderWrite, StageFragment);
              }) == "pass 'P': 'a' is written and also used outside the attachments");
    }
    SUBCASE("a written attachment sampled in the same pass") {
        CHECK(refusal(g, [&](PassBuilder& p) {
                  p.read(a, Usage::ShaderRead, StageFragment);
                  p.writeColor(a, 0, LoadIntent::Preserve);
              }) == "pass 'P': 'a' is written and also used outside the attachments");
    }
    SUBCASE("depth tested and sampled, a buffer read and written") {
        BufferRef list = g.importBuffer("list", {256}, ImportContentsDefined);
        CHECK(refusal(g, [&](PassBuilder& p) {
                  p.readDepth(d);
                  p.read(d, Usage::ShaderRead, StageFragment);
                  p.read(list, Usage::ShaderRead, StageFragment);
                  p.write(list, Usage::ShaderWrite, StageFragment);
              }).empty());
    }
}

TEST_CASE("tbdr: a texture written by a group and read by a later compute pass is stored, not memoryless") {
    RenderGraph g;
    TextureRef t;
    g.addPass("Render", PassType::Raster, [&](PassBuilder& b) {
        t = b.createTexture("t", colorDesc());
        t = b.writeColor(t, 0, LoadIntent::Clear);
    }, nullptr);
    g.addPass("Compute", PassType::Compute, [&](PassBuilder& b) {
        b.read(t, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 1);
    CHECK(c.renderGroups[0].attachments[0].store == StoreAction::Store);
    CHECK_FALSE(c.memoryless[t.resource]);
}

TEST_CASE("tbdr: contents that a later pass replaces are not stored") {
    RenderGraph g;
    TextureRef t = g.importTexture("t", colorDesc(), ImportNone);
    for (int i = 0; i < 2; ++i) {
        g.addPass("Render", PassType::Raster, [&](PassBuilder& b) {
            t = b.writeColor(t, 0, LoadIntent::Clear);
            b.setSideEffect();
        }, nullptr);
    }
    g.addPass("Use", PassType::Compute, [&](PassBuilder& b) {
        b.read(t, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 2);
    CHECK(c.renderGroups[0].attachments[0].store == StoreAction::DontCare);
    CHECK(c.renderGroups[1].attachments[0].store == StoreAction::Store);
    CHECK_FALSE(c.memoryless[t.resource]); // imported
}

TEST_CASE("tbdr: a later pass that reads back its own write needs the old contents only if it reads them too") {
    for (const bool old : {false, true}) {
        CAPTURE(old);
        RenderGraph g;
        TextureRef t;
        g.addPass("Render", PassType::Raster, [&](PassBuilder& b) {
            t = b.writeColor(b.createTexture("t", colorDesc()), 0, LoadIntent::Clear);
            b.setSideEffect();
        }, nullptr);
        g.addPass("Rewrite", PassType::Compute, [&](PassBuilder& b) {
            if (old) b.read(t, Usage::ShaderRead, StageDispatch);
            t = b.write(t, Usage::ShaderWrite, StageDispatch);
            b.read(t, Usage::ShaderRead, StageDispatch);
            b.setSideEffect();
        }, nullptr);
        const CompiledGraph c = build(g);
        REQUIRE(c.renderGroups.size() == 1);
        CHECK(c.renderGroups[0].attachments[0].store == (old ? StoreAction::Store : StoreAction::DontCare));
        CHECK(std::ranges::none_of(lintGraph(g, c), [](const std::string& f) { return f.starts_with("error: "); }));
    }
}

TEST_CASE("tbdr: a transient used as attachment in two groups is not memoryless") {
    RenderGraph g;
    TextureRef out = g.importTexture("out", colorDesc(), ImportOutput);
    TextureRef t;
    g.addPass("R1", PassType::Raster, [&](PassBuilder& b) {
        t = b.createTexture("t", colorDesc());
        t = b.writeColor(t, 0, LoadIntent::Clear);
    }, nullptr);
    g.addPass("C", PassType::Compute, [&](PassBuilder& b) {
        BufferRef x = b.createBuffer("x", BufferDesc{16});
        x = b.write(x, Usage::ShaderWrite, StageDispatch);
        b.setSideEffect();
    }, nullptr);
    g.addPass("R2", PassType::Raster, [&](PassBuilder& b) {
        t = b.writeColor(t, 0, LoadIntent::Preserve);
        out = b.writeColor(out, 1, LoadIntent::Clear);
    }, nullptr);
    g.addPass("Use", PassType::Compute, [&](PassBuilder& b) {
        b.read(t, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, nullptr);
    const CompiledGraph c = build(g);
    CHECK_FALSE(c.memoryless[t.resource]);
    REQUIRE(c.renderGroups.size() == 2);
    CHECK(c.renderGroups[0].attachments[0].store == StoreAction::Store);
    CHECK(c.renderGroups[1].attachments[0].load == LoadIntent::Preserve);
}

TEST_CASE("tbdr: culled passes are ignored") {
    RenderGraph g;
    TextureRef out = g.importTexture("out", colorDesc(), ImportOutput);
    g.addPass("Dead", PassType::Raster, [&](PassBuilder& b) {
        TextureRef t = b.createTexture("dead", colorDesc(64, 64));
        t = b.writeColor(t, 0, LoadIntent::Clear);
    }, nullptr);
    g.addPass("Live", PassType::Raster, [&](PassBuilder& b) { out = b.writeColor(out, 0, LoadIntent::Clear); },
              nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.order.size() == 1);
    REQUIRE(c.renderGroups.size() == 1);
    CHECK(c.renderGroups[0].width == 1280);
    CHECK(c.groupOfPosition.size() == 1);
    CHECK(c.encoders.size() == 1);
    CHECK_FALSE(c.memoryless[1]); // the culled texture is not used by any live pass
}

TEST_CASE("tbdr: a mid-group Clear of an already attached resource breaks fusion") {
    RenderGraph g;
    TextureRef out = g.importTexture("out", colorDesc(), ImportOutput);
    g.addPass("P1", PassType::Raster, [&](PassBuilder& b) { out = b.writeColor(out, 0, LoadIntent::Clear); b.setSideEffect(); },
              nullptr);
    g.addPass("P2", PassType::Raster, [&](PassBuilder& b) { out = b.writeColor(out, 0, LoadIntent::Clear); },
              nullptr);
    const CompiledGraph c = build(g);
    CHECK(c.renderGroups.size() == 2);
}

TEST_CASE("tbdr: tile shading keeps IDs in the raster imageblock and orders device outputs") {
    RenderGraph g;
    TextureRef id;
    auto out = g.importTexture("hdr", colorDesc(320, 180, Format::RGBA16Float), ImportOutput);
    g.addPass(
        "IDs", PassType::Raster,
        [&](PassBuilder &b) {
            id = b.createTexture("id", colorDesc(320, 180, Format::R32Uint));
            id = b.writeColor(id, 0, LoadIntent::Clear);
        },
        nullptr);
    g.addPass(
        "Tile shading", PassType::Raster,
        [&](PassBuilder &b) {
            b.setTileSize(16, 16);
            b.readColor(id, 0, StageTile);
            out = b.write(out, Usage::ShaderWrite, StageTile);
        },
        nullptr);
    const auto compiled = build(g);
    REQUIRE(compiled.ok);
    REQUIRE(compiled.renderGroups.size() == 1);
    CHECK(compiled.renderGroups[0].tileWidth == 16);
    CHECK(compiled.renderGroups[0].tileHeight == 16);
    CHECK(compiled.memoryless[id.resource]);
    CHECK(compiled.renderGroups[0].attachments[0].store == StoreAction::DontCare);
}

TEST_CASE("tbdr: incompatible tile sizes split render groups") {
    const auto groups = [](std::pair<u32, u32> first, std::pair<u32, u32> second) {
        RenderGraph g;
        auto target = g.importTexture("out", colorDesc(), ImportOutput);
        for (const auto [width, height] : {first, second}) {
            g.addPass("tile", PassType::Raster, [&](PassBuilder& b) {
                b.setTileSize(width, height);
                target = b.writeColor(target, 0, target.version == 0 ? LoadIntent::Clear : LoadIntent::Preserve);
            }, nullptr);
        }
        return build(g).renderGroups.size();
    };
    CHECK(groups({32, 16}, {32, 16}) == 1);
    CHECK(groups({16, 16}, {32, 16}) == 2);
    CHECK(groups({32, 16}, {32, 32}) == 2);
}

// --- F16 ticket 07: explicit imageblocks ---------------------------------------------------------------------------------------

TEST_CASE("tbdr f16 07: groups of the existing graph shapes keep sampleLength at 0") {
    {
        RenderGraph g;
        TextureRef drawable, depthOut;
        buildEngineFrame(g, drawable, depthOut);
        // buildEngineFrame, fused and unfused (the only graph-building helper of this file; colorDesc / depthDesc / clearColor /
        // findAttachment / build build no graph).  The graph helpers of test_render_graph.cpp are file-local (anonymous namespace).
        for (const bool fuse : {true, false}) {
            const CompiledGraph c = build(g, fuse);
            REQUIRE_FALSE(c.renderGroups.empty());
            for (const RenderGroup& group : c.renderGroups) CHECK(group.sampleLength == 0);
        }
    }
    {
        RenderGraph g;
        TextureRef id;
        auto out = g.importTexture("hdr", colorDesc(320, 180, Format::RGBA16Float), ImportOutput);
        g.addPass("IDs", PassType::Raster, [&](PassBuilder &b) {
            id = b.createTexture("id", colorDesc(320, 180, Format::R32Uint));
            id = b.writeColor(id, 0, LoadIntent::Clear);
        }, nullptr);
        g.addPass("Tile shading", PassType::Raster, [&](PassBuilder &b) {
            b.setTileSize(16, 16);
            b.readColor(id, 0, StageTile);
            out = b.write(out, Usage::ShaderWrite, StageTile);
        }, nullptr);
        const CompiledGraph c = build(g);
        REQUIRE(c.renderGroups.size() == 1);
        CHECK(c.renderGroups[0].tileWidth == 16);
        CHECK(c.renderGroups[0].sampleLength == 0);
    }
}

TEST_CASE("tbdr f16 07: an explicit imageblock pass never fuses with a neighbour and only its group carries the declaration") {
    RenderGraph g;
    TextureRef first, second, third;
    g.addPass("Before", PassType::Raster, [&](PassBuilder &b) {
        first = b.createTexture("before", colorDesc(256, 128, Format::RGBA16Float));
        first = b.writeColor(first, 0, LoadIntent::Clear);
        b.setSideEffect();
    }, nullptr);
    g.addPass("Imageblock", PassType::Raster, [&](PassBuilder &b) {
        b.setExplicitImageblock(32, 16, 48);
        second = b.createTexture("ib", colorDesc(256, 128, Format::RGBA16Float));
        second = b.writeColor(second, 0, LoadIntent::Clear);
        b.setSideEffect();
    }, nullptr);
    g.addPass("After", PassType::Raster, [&](PassBuilder &b) {
        third = b.createTexture("after", colorDesc(256, 128, Format::RGBA16Float));
        third = b.writeColor(third, 0, LoadIntent::Clear);
        b.setSideEffect();
    }, nullptr);
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    REQUIRE(c.renderGroups.size() == 3);
    CHECK(c.renderGroups[0].sampleLength == 0);
    CHECK(c.renderGroups[1].sampleLength == 56);
    CHECK(c.renderGroups[1].tileWidth == 32);
    CHECK(c.renderGroups[2].sampleLength == 0);
}

// The overflow receiver pass of the engine: the guides are loaded, the all-ones key is a clear value.
static std::array<AttachmentPlan, 2> buildKeyClear() {
    RenderGraph g;
    TextureRef guide = g.importTexture("guide", colorDesc(), ImportContentsDefined | ImportOutput);
    TextureRef keys;
    g.addPass("Receivers", PassType::Raster, [&](PassBuilder& b) {
        keys = b.createTexture("keys", colorDesc(1280, 720, Format::RGBA32Uint));
        ClearValue allOnes;
        for (auto& channel : allOnes.color) channel = 4294967295.0;
        keys  = b.writeColor(keys, 0, LoadIntent::Clear, allOnes);
        guide = b.writeColor(guide, 1, LoadIntent::Preserve);
        b.setSideEffect();
    }, nullptr);
    const CompiledGraph c = build(g);
    REQUIRE(c.renderGroups.size() == 1);
    const AttachmentPlan* k = findAttachment(c.renderGroups[0], keys.resource);
    const AttachmentPlan* p = findAttachment(c.renderGroups[0], guide.resource);
    REQUIRE(k);
    REQUIRE(p);
    return {*k, *p};
}

TEST_CASE("rf.60a.clear-value-exact") {
    const auto [keys, guide] = buildKeyClear();
    for (const double channel : keys.clear.color) CHECK(channel == 4294967295.0);
}

TEST_CASE("rf.60a.clear-beside-preserve") {
    const auto [keys, guide] = buildKeyClear();
    CHECK(keys.load == LoadIntent::Clear);
    CHECK(guide.load == LoadIntent::Preserve);
}
