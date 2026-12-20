// F17 ticket 06: the portable rules of the post chain (plan, stages, capture points, pre-exposure pass, parameter blocks).
#include <doctest/doctest.h>

#include "renderer/post/post_chain_rules.h"

#include <string>
#include <vector>

using namespace phosphor;

namespace {

PostChainReady allReady() { return PostChainReady{true, true, {true, true, true, true}}; }
constexpr PostChainExtent kExtent{3840, 2160, 2560, 1440};

PostChainRequest bloomRequest() {
    PostChainRequest r;
    r.settings.bloom.enabled = true;
    return r;
}

PostChainPlan plan(const PostChainRequest& r, PostReconstruction rec = PostReconstruction::Native) {
    return planPostChain(r, allReady(), kExtent, rec);
}

bool parseArgs(std::vector<const char*> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    return parseLaunchOptions(static_cast<int>(args.size()), args.data(), 8, out, error);
}

using doctest::Approx;
} // namespace

TEST_CASE("F17 06: every effect off gives the inactive plan") {
    CHECK(plan(PostChainRequest{}) == PostChainPlan{});
    PostChainRequest grain;
    grain.settings.lensEffects.grainStrength = 0.5f;
    CHECK(plan(grain) == PostChainPlan{});
}

TEST_CASE("F17 06: stages appear in the order DoF, motion blur, bloom, display operators") {
    PostChainRequest all;
    all.settings.dof.enabled = true;
    all.settings.motionBlur.enabled = true;
    all.settings.bloom.enabled = true;
    all.settings.lensEffects.vignetteStrength = 0.5f;
    const PostChainPlan p = plan(all);
    CHECK(p.stageCount == 4);
    CHECK(p.stages == std::array<u32, POST_STAGE_COUNT>{0, 1, 2, 3});

    PostChainRequest bd;
    bd.settings.bloom.enabled = true;
    bd.settings.dof.enabled = true;
    const PostChainPlan q = plan(bd);
    CHECK(q.stageCount == 2);
    CHECK(q.stages[0] == 0);
    CHECK(q.stages[1] == 2);

    PostChainRequest ml;
    ml.settings.motionBlur.enabled = true;
    ml.settings.grade.lutPath = "look.cube";
    const PostChainPlan s = plan(ml);
    CHECK(s.stageCount == 2);
    CHECK(s.stages[0] == 1);
    CHECK(s.stages[1] == 3);
}

TEST_CASE("F17 06: a requested stage that is not ready is absent") {
    PostChainReady ready = allReady();
    ready.stage[POST_STAGE_BLOOM] = false;
    const PostChainPlan p = planPostChain(bloomRequest(), ready, kExtent, PostReconstruction::Native);
    CHECK(p.active);
    CHECK(p.preExposurePass);
    CHECK(p.stageCount == 0);

    PostChainReady none = allReady();
    none.preExposure = false;
    none.fixture = false;
    CHECK(planPostChain(bloomRequest(), none, kExtent, PostReconstruction::Native) == PostChainPlan{});
}

TEST_CASE("F17 06: the fixture pass replaces the pre-exposure pass") {
    PostChainRequest r;
    r.fixture = PostFixture::Impulse;
    const PostChainPlan a = plan(r);
    CHECK(a.fixturePass);
    CHECK(!a.preExposurePass);

    PostChainReady noFixture = allReady();
    noFixture.fixture = false;
    const PostChainPlan b = planPostChain(r, noFixture, kExtent, PostReconstruction::Native);
    CHECK(!b.fixturePass);
    CHECK(b.preExposurePass);

    PostChainReady neither = allReady();
    neither.fixture = false;
    neither.preExposure = false;
    CHECK(planPostChain(r, neither, kExtent, PostReconstruction::Native) == PostChainPlan{});
}

TEST_CASE("F17 06: a reference mode activates the chain input without a stage") {
    PostChainRequest r;
    r.reference = PostReference::Lens;
    const PostChainPlan p = plan(r);
    CHECK(p.active);
    CHECK(p.preExposurePass);
    CHECK(p.stageCount == 0);
}

TEST_CASE("F17 06: the plan does not depend on the reconstruction mode") {
    PostChainPlan n = plan(bloomRequest(), PostReconstruction::Native);
    PostChainPlan t = plan(bloomRequest(), PostReconstruction::Temporal);
    PostChainPlan d = plan(bloomRequest(), PostReconstruction::Denoised);
    CHECK(n.preExposurePass);
    CHECK(t.preExposurePass);
    CHECK(d.preExposurePass);
    t.reconstruction = n.reconstruction;
    d.reconstruction = n.reconstruction;
    CHECK(n == t);
    CHECK(n == d);
}

TEST_CASE("F17 06: colour is output-sized RGBA16Float, guides are render-sized") {
    const PostChainPlan p = plan(bloomRequest());
    CHECK(p.colorFormat == rg::Format::RGBA16Float);
    CHECK(p.colorWidth == 3840);
    CHECK(p.colorHeight == 2160);
    CHECK(p.guideWidth == 2560);
    CHECK(p.guideHeight == 1440);
}

TEST_CASE("F17 06: the fused chain replaces the three display passes by one and changes nothing else") {
    PostSettings S;
    S.lensEffects.chromaticStrength = 0.5f;
    S.lensEffects.vignetteStrength = 0.5f;
    S.grade.lutPath = "look.cube";
    CHECK(postDisplayPassCount(S, false) == 3);
    CHECK(postDisplayPassCount(S, true) == 1);
    PostSettings v;
    v.lensEffects.vignetteStrength = 0.5f;
    CHECK(postDisplayPassCount(v, false) == 1);
    CHECK(postDisplayPassCount(v, true) == 1);
    CHECK(postDisplayPassCount(PostSettings{}, false) == 0);
    CHECK(postDisplayPassCount(PostSettings{}, true) == 0);

    PostChainRequest re;
    re.settings = S;
    re.settings.bloom.enabled = true;
    PostChainRequest rf = re;
    rf.settings.fused = true;
    PostChainPlan pe = plan(re);
    PostChainPlan pf = plan(rf);
    CHECK(!pe.fusedDisplay);
    CHECK((pf.fused && pf.fusedDisplay));
    pf.fused = pf.fusedDisplay = false;
    CHECK(pe == pf);

    PostChainRequest bf = bloomRequest();
    bf.settings.fused = true;
    const PostChainPlan pb = plan(bf);
    CHECK(pb.fused);
    CHECK(!pb.fusedDisplay);
}

TEST_CASE("F17 06: a debug view belongs to exactly one stage") {
    CHECK(postDebugViewStage(PostDebugView::Coc) == 0);
    CHECK(postDebugViewStage(PostDebugView::DofNear) == 0);
    CHECK(postDebugViewStage(PostDebugView::DofFar) == 0);
    CHECK(postDebugViewStage(PostDebugView::BlurVector) == 1);
    CHECK(postDebugViewStage(PostDebugView::BlurTiles) == 1);
    CHECK(postDebugViewStage(PostDebugView::BloomLevel) == 2);
    CHECK(postDebugViewStage(PostDebugView::None) == POST_STAGE_COUNT);
}

TEST_CASE("F17 06: capture signals map to their points of the chain") {
    struct Row { u32 signal; PostCaptureKind kind; u32 stage; };
    const Row rows[] = {
        {21, PostCaptureKind::ChainInput, 0},
        {22, PostCaptureKind::AfterStage, POST_STAGE_DOF},
        {23, PostCaptureKind::AfterStage, POST_STAGE_MOTION_BLUR},
        {24, PostCaptureKind::AfterStage, POST_STAGE_BLOOM},
        {25, PostCaptureKind::StageOwned, POST_STAGE_DOF},
        {26, PostCaptureKind::StageOwned, POST_STAGE_MOTION_BLUR},
        {27, PostCaptureKind::StageOwned, POST_STAGE_MOTION_BLUR},
        {28, PostCaptureKind::AfterStage, POST_STAGE_DISPLAY_OPS},
    };
    for (const Row& row : rows) {
        CAPTURE(row.signal);
        CHECK(postCapturePoint(row.signal).kind == row.kind);
        CHECK(postCapturePoint(row.signal).stage == row.stage);
    }
    CHECK(postCapturePoint(20).kind == PostCaptureKind::None);
    CHECK(postCapturePoint(29).kind == PostCaptureKind::None);

    PostChainRequest bd;
    bd.settings.bloom.enabled = true;
    bd.settings.dof.enabled = true;
    const PostChainPlan p = plan(bd);
    CHECK(postCaptureSlot(p, POST_STAGE_DOF) == 1);
    CHECK(postCaptureSlot(p, POST_STAGE_BLOOM) == 2);
    CHECK(postCaptureSlot(p, POST_STAGE_MOTION_BLUR) == POST_NO_SLOT);
    CHECK(postCaptureSlot(p, POST_STAGE_DISPLAY_OPS) == POST_NO_SLOT);

    PostChainRequest reference;
    reference.reference = PostReference::Lens;
    const PostChainPlan empty = plan(reference);
    for (u32 stage = 0; stage < POST_STAGE_COUNT; ++stage) CHECK(postCaptureSlot(empty, stage) == POST_NO_SLOT);
}

TEST_CASE("F17 06: the pre-exposure pass declaration") {
    rg::RenderGraph g;
    const rg::TextureRef source = g.importTexture("Reconstructed HDR", {rg::Format::RGBA32Float, 3840, 2160},
                                                  rg::ImportContentsDefined | rg::ImportPerFrame);
    const rg::TextureRef exposure = g.importTexture("Exposure", {rg::Format::R16Float, 1, 1}, rg::ImportContentsDefined);
    const PostChainPlan p = plan(bloomRequest());
    const size_t before = g.passes().size();
    const PostPreExposureRefs refs = addPostPreExposurePass(g, p, source, exposure, rg::ExecuteFn{});
    CHECK(g.errors().empty());
    REQUIRE(g.passes().size() == before + 1);
    const rg::PassNode& n = g.passes().back();
    CHECK(n.name == "Post pre-exposure");
    CHECK(n.type == rg::PassType::Compute);
    REQUIRE(n.reads.size() == 2);
    CHECK(n.reads[0].resource == source.resource);
    CHECK(n.reads[1].resource == exposure.resource);
    for (const rg::Access& a : n.reads) {
        CHECK(a.usage == rg::Usage::ShaderRead);
        CHECK(a.stages == rg::StageDispatch);
    }
    REQUIRE(n.writes.size() == 2);
    for (const rg::Access& a : n.writes) {
        CHECK(a.usage == rg::Usage::ShaderWrite);
        CHECK(a.stages == rg::StageDispatch);
    }
    REQUIRE(refs.color.valid());
    REQUIRE(refs.unitExposure.valid());
    const rg::ResourceNode& c = g.resources()[refs.color.resource];
    CHECK(c.name == "Post pre-exposed HDR");
    CHECK(c.texture.format == rg::Format::RGBA16Float);
    CHECK(c.texture.width == 3840);
    CHECK(c.texture.height == 2160);
    const rg::ResourceNode& u = g.resources()[refs.unitExposure.resource];
    CHECK(u.name == "Post unit exposure");
    CHECK(u.texture.format == rg::Format::R16Float);
    CHECK(u.texture.width == 1);
    CHECK(u.texture.height == 1);
    bool found = false;
    for (const std::string& s : n.profileShaders) found = found || s.find("post_pre_exposure") != std::string::npos;
    CHECK(found);

    rg::RenderGraph g2;
    const rg::TextureRef s2 = g2.importTexture("Reconstructed HDR", {rg::Format::RGBA32Float, 3840, 2160},
                                               rg::ImportContentsDefined | rg::ImportPerFrame);
    const rg::TextureRef e2 = g2.importTexture("Exposure", {rg::Format::R16Float, 1, 1}, rg::ImportContentsDefined);
    const PostPreExposureRefs none = addPostPreExposurePass(g2, PostChainPlan{}, s2, e2, rg::ExecuteFn{});
    CHECK(g2.passes().empty());
    CHECK(!none.color.valid());
    CHECK(!none.unitExposure.valid());
}

TEST_CASE("F17 06: parameter blocks from settings and frame facts") {
    const PostChainRequest base;
    PostFrameFacts f;
    f.frameIndex = 7;
    f.deltaTime = 0.0166667f;
    f.historyValid = true;
    f.nearPlane = 0.05f;
    f.fovYRadians = 1.0471976f;
    f.jitterX = 0.25f;
    f.jitterY = -0.375f;
    f.exposure = 0.5f;
    f.focusDistance = 3.0f;
    auto A = [](double v) { return Approx(v).epsilon(1e-5); };

    const PostChainBlocks b = fillPostChainBlocks(base, kExtent, f);
    CHECK(b.chain.outputWidth == 3840);
    CHECK(b.chain.outputHeight == 2160);
    CHECK(b.chain.renderWidth == 2560);
    CHECK(b.chain.renderHeight == 1440);
    CHECK(b.chain.renderToOutputX == A(0.6666667));
    CHECK(b.chain.renderToOutputY == A(0.6666667));
    CHECK(b.chain.exposure == A(0.5));
    CHECK(b.chain.deltaTime == A(0.0166667));
    CHECK(b.chain.historyValid == 1);
    CHECK(b.chain.frameIndex == 7);
    CHECK(b.chain.nearPlane == A(0.05));
    CHECK(b.chain.flags == POST_CHAIN_FLAG_PRE_EXPOSED);
    CHECK(b.chain.jitterX == 0.25f);
    CHECK(b.chain.jitterY == -0.375f);
    CHECK(b.lens.focalLength == A(0.02078461));
    CHECK(b.lens.cocScalePx == A(4.660863));
    CHECK(b.lens.maxCocRadiusPx == A(32.0));
    CHECK(b.lens.fNumber == A(2.8));
    CHECK(b.lens.focusDistance == A(3.0));
    CHECK(b.lens.sensorHeight == A(0.024));
    CHECK(b.lens.bladeCount == 0);
    CHECK(b.bloom.strength == A(0.04));
    CHECK(b.bloom.dirtIntensity == A(0.0));
    CHECK(b.bloom.levels == 6);
    CHECK(b.bloom.pad == 0);
    CHECK(b.motionBlur.shutterFraction == A(0.5));
    CHECK(b.motionBlur.maxRadiusPx == A(32.0));
    CHECK(b.motionBlur.samples == 12);
    CHECK(b.motionBlur.tileSize == 32);
    CHECK(b.displayOps.lutEvMin == A(-12.0));
    CHECK(b.displayOps.lutEvMax == A(12.0));
    CHECK(b.displayOps.lutEnabled == 0);
    CHECK(b.displayOps.pad == 0);
    CHECK(b.displayOps.tanHalfFovY == A(0.5773503));
    CHECK(b.displayOps.aspect == A(1.7777778));

    PostFrameFacts f0 = f;
    f0.exposure = 0.0f;
    const PostChainBlocks b0 = fillPostChainBlocks(base, kExtent, f0);
    CHECK(b0.chain.exposure == 0.0f);
    CHECK(b0.chain.flags == POST_CHAIN_FLAG_PRE_EXPOSED);

    PostChainRequest id = base;
    id.identityOffset = true;
    CHECK(fillPostChainBlocks(id, kExtent, f).chain.flags == (POST_CHAIN_FLAG_PRE_EXPOSED | POST_CHAIN_FLAG_IDENTITY_OFFSET));

    PostChainRequest mb = base;
    mb.settings.motionBlur.maxRadiusPx = 20.5f;
    CHECK(fillPostChainBlocks(mb, kExtent, f).motionBlur.tileSize == 21);

    PostFrameFacts fh = f;
    fh.historyValid = false;
    CHECK(fillPostChainBlocks(base, kExtent, fh).chain.historyValid == 0);

    PostChainRequest lut = base;
    lut.settings.grade.lutPath = "look.cube";
    CHECK(fillPostChainBlocks(lut, kExtent, f).displayOps.lutEnabled == 1);

    PostFrameFacts ff = f;
    ff.focusDistance = 6.0f;
    const PostChainBlocks bf = fillPostChainBlocks(base, kExtent, ff);
    CHECK(bf.lens.focusDistance == A(6.0));
    CHECK(bf.lens.cocScalePx == A(2.322331));

    PostChainRequest fx = base;
    fx.fixture = PostFixture::FocusChart;
    const PostChainBlocks bx = fillPostChainBlocks(fx, kExtent, f);
    CHECK(bx.chain.jitterX == 0.0f);
    CHECK(bx.chain.jitterY == 0.0f);
}

TEST_CASE("F17 06: the chain request agrees with the launcher's predicate") {
    struct Row { std::vector<const char*> argv; bool expected; };
    const Row rows[] = {
        {{}, false},
        {{"--grain", "0.5"}, false},
        {{"--dof", "on"}, true},
        {{"--motion-blur", "on"}, true},
        {{"--bloom", "on"}, true},
        {{"--grade-lut", "look.cube"}, true},
        {{"--chromatic-aberration", "0.5"}, true},
        {{"--vignette", "0.5"}, true},
        {{"--post-fixture", "impulse"}, true},
        {{"--debug-post-corrupt", "identity-offset"}, true},
        {{"--post-reference", "lens:4", "--fixed-timestep", "--warmup", "0", "--frames", "8"}, true},
    };
    for (const Row& row : rows) {
        std::string label;
        for (const char* a : row.argv) label += std::string(a) + " ";
        CAPTURE(label);
        LaunchOptions o;
        std::string error;
        REQUIRE(parseArgs(row.argv, o, error));
        CHECK(postChainRequested(postChainRequestFromOptions(o)) == f17ChainRequested(o));
        CHECK(postChainRequested(postChainRequestFromOptions(o)) == row.expected);
    }
}
