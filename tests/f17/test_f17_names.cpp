// F17 ticket 03a: pass names, capture signals, words and the closed corruption list. Tables are typed from the ticket, never
// generated from the code under test.
#include "core/launch_options_f17.h"
#include "renderer/f16_names.h"

#include <doctest/doctest.h>

#include <cmath>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

bool parseArgs(std::vector<const char *> args, LaunchOptions &out, std::string &error) {
    args.insert(args.begin(), "phosphor");
    return parseLaunchOptions(static_cast<int>(args.size()), args.data(), 8, out, error);
}

struct SignalRow {
    u32 id;
    const char *name;
};

const std::vector<SignalRow> &signalTable() {
    static const std::vector<SignalRow> table = {
        {21, "post-input"},       {22, "post-dof"},         {23, "post-motion-blur"}, {24, "post-bloom"},
        {25, "post-coc"},         {26, "post-blur-vector"}, {27, "post-blur-tiles"},  {28, "post-display"},
    };
    return table;
}

bool listed(std::string_view name) {
    for (const std::string_view n : f17::kPassNames)
        if (n == name) return true;
    return false;
}

} // namespace

TEST_CASE("F17 03a: pass names are unique, start with Post and contain every name of the list") {
    std::vector<std::string> typed = {"Post fixture",         "Post pre-exposure",    "Post CoC",
                                      "Post DoF prefilter",   "Post DoF near tiles",  "Post DoF gather",
                                      "Post DoF composite",   "Post blur vector",     "Post blur tile max",
                                      "Post blur neighbour max", "Post motion blur"};
    for (int n = 0; n < 8; ++n) typed.push_back("Post bloom down " + std::to_string(n));
    for (int n = 0; n < 8; ++n) typed.push_back("Post bloom up " + std::to_string(n));
    for (const char *s : {"Post bloom composite", "Post chromatic aberration", "Post vignette", "Post grade", "Post fused display",
                          "Post debug view"})
        typed.push_back(s);
    CHECK(typed.size() == 33);
    CHECK(f17::kPassNames.size() == typed.size());
    for (size_t i = 0; i < f17::kPassNames.size(); ++i) {
        const std::string_view a = f17::kPassNames[i];
        CAPTURE(a);
        CHECK(a.starts_with("Post "));
        CHECK(a != "Exposure");
        CHECK(a != "Temporal reconstruction");
        CHECK(a != "Display tone map");
        for (size_t j = i + 1; j < f17::kPassNames.size(); ++j) CHECK(a != f17::kPassNames[j]);
        for (const std::string_view f16Name : f16::kPassNames) CHECK(a != f16Name);
    }
    for (const std::string &name : typed) {
        CAPTURE(name);
        CHECK(listed(name));
    }
    CHECK(f17::pass::kDebugView == "Post debug view");
    CHECK(f17::pass::kBloomDown[3] == "Post bloom down 3");
    CHECK(f17::pass::kBloomUp[7] == "Post bloom up 7");
}

TEST_CASE("F17 03a: capture signals 21-28 by name and id") {
    for (const SignalRow &row : signalTable()) {
        CAPTURE(row.name);
        CHECK(f17CaptureSignalId(row.name) == std::optional<u32>(row.id));
        REQUIRE(f17CaptureSignalName(row.id) != nullptr);
        CHECK(std::string(f17CaptureSignalName(row.id)) == row.name);
        CHECK(f17::captureSignalIsF17(row.id));
    }
    CHECK(f17CaptureSignalName(20) == nullptr);
    CHECK(f17CaptureSignalName(29) == nullptr);
    CHECK(!f17CaptureSignalId("hdr"));
    CHECK(!f17::captureSignalIsF17(20));
    CHECK(!f17::captureSignalIsF17(29));
    CHECK(f17CaptureSignalId("post-before-bloom") == std::optional<u32>(280));
    CHECK(f17CaptureSignalId("post-before-dof") == std::optional<u32>(278));
    CHECK(f17CaptureSignalId("post-before-motion-blur") == std::optional<u32>(279));
    CHECK(f17CaptureSignalId("post-before-display") == std::optional<u32>(284));
    CHECK(f17DebugViewOfSignal(25) == PostDebugView::Coc);
    CHECK(f17DebugViewOfSignal(26) == PostDebugView::BlurVector);
    CHECK(f17DebugViewOfSignal(27) == PostDebugView::BlurTiles);
    CHECK(f17DebugViewOfSignal(24) == PostDebugView::None);
    LaunchOptions o;
    o.captureLinearSignal = 26;
    CHECK(f17EffectiveDebugView(o) == PostDebugView::BlurVector);
    o.debugPostView = PostDebugView::Coc;
    CHECK(f17EffectiveDebugView(o) == PostDebugView::Coc);
}

TEST_CASE("F17 03a: the signal before an effect skips the stages that are off") {
    PostSettings s;
    CHECK(f17CaptureSignalBefore(24, s) == 0);
    s.bloom.enabled = true;
    CHECK(f17CaptureSignalBefore(24, s) == 21);
    s.dof.enabled = true;
    CHECK(f17CaptureSignalBefore(24, s) == 22);
    s.motionBlur.enabled = true;
    CHECK(f17CaptureSignalBefore(24, s) == 23);

    PostSettings mb;
    mb.motionBlur.enabled = true;
    CHECK(f17CaptureSignalBefore(23, mb) == 21);
    mb.dof.enabled = true;
    CHECK(f17CaptureSignalBefore(23, mb) == 22);

    PostSettings dof;
    dof.dof.enabled = true;
    CHECK(f17CaptureSignalBefore(22, dof) == 21);

    PostSettings lut;
    lut.bloom.enabled = true;
    lut.grade.lutPath = "look.cube";
    CHECK(f17CaptureSignalBefore(28, lut) == 24);

    PostSettings vig;
    vig.lensEffects.vignetteStrength = 0.5f;
    CHECK(f17CaptureSignalBefore(28, vig) == 21);
    CHECK(f17CaptureSignalBefore(25, vig) == 0);
}

TEST_CASE("F17 03a: fixture, reference, debug-view and scene words map to their values") {
    CHECK(static_cast<u32>(PostFixture::Edge) == 2);
    CHECK(static_cast<u32>(PostFixture::ImpulseSweep) == 6);
    for (size_t i = 0; i < f17::kFixtureNames.size(); ++i) {
        CAPTURE(i);
        CHECK(std::string(f17FixtureName(static_cast<PostFixture>(i))) == f17::kFixtureNames[i]);
    }
    CHECK(std::string(f17ReferenceName(PostReference::Shutter)) == "shutter");
    CHECK(std::string(f17DebugViewName(PostDebugView::BlurTiles)) == "blur-tiles");
    CHECK(f17::kPostScenes.size() == 10);
    CHECK(f17::postSceneKnown("mb-paused"));
    CHECK(!f17::postSceneKnown("mb-pause"));
}

TEST_CASE("F17 03a: corruption names are the closed list and an unknown name is refused by name") {
    using N = f17::corrupt::Needs;
    struct Row {
        const char *name;
        N needs;
    };
    const std::vector<Row> typed = {
        {"identity-offset", N::Nothing},  {"fixture-shift", N::Fixture},       {"bloom-weights", N::Bloom},
        {"bloom-border-clamp", N::Bloom}, {"bloom-phase", N::Bloom},           {"coc-sign", N::Dof},
        {"dof-radius-half", N::Dof},      {"dof-near-bleed", N::Dof},          {"dof-far-bleed", N::Dof},
        {"dof-unnormalised", N::Dof},     {"dof-radius-quantise", N::Dof},     {"dof-depth-jitter", N::Dof},
        {"blur-scale", N::MotionBlur},    {"blur-sign", N::MotionBlur},        {"blur-stale", N::MotionBlur},
        {"blur-depth", N::MotionBlur},    {"blur-sky", N::MotionBlur},         {"ca-swap", N::Chromatic},
        {"vignette-cos2", N::Vignette},   {"grain-unseeded", N::Grain},        {"lut-shift", N::Lut},
        {"grade-abs", N::Lut},            {"fused-order", N::Fused},
    };
    CHECK(f17::corrupt::kCorruptions.size() == 23);
    CHECK(typed.size() == 23);
    for (const Row &row : typed) {
        CAPTURE(row.name);
        const f17::corrupt::Corruption *c = f17::corrupt::findCorruption(row.name);
        REQUIRE(c != nullptr);
        CHECK(c->needs == row.needs);
    }
    CHECK(f17::corrupt::findCorruption("bloom-phaze") == nullptr);
    CHECK(std::string(f17::corrupt::kBloomPhase) == "bloom-phase");
    CHECK(std::string(f17::corrupt::kVignetteCos2) == "vignette-cos2");

    LaunchOptions ok;
    std::string error;
    CHECK(parseArgs({"--bloom", "on", "--debug-post-corrupt", "bloom-phase"}, ok, error));
    CHECK(ok.debugPostCorrupt == "bloom-phase");

    LaunchOptions bad;
    error.clear();
    CHECK(!parseArgs({"--bloom", "on", "--debug-post-corrupt", "bloom-phaze"}, bad, error));
    CHECK(error.find("--debug-post-corrupt") != std::string::npos);
    CHECK(error.find("bloom-phaze") != std::string::npos);
}

TEST_CASE("F17 03a: the focus script is linear in frames and holds its end") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parseArgs({"--lens-focus-script", "2:6:5", "--fixed-timestep", "--frames", "8"}, o, error));
    const std::pair<u64, float> expected[] = {{0, 2.0f}, {1, 3.0f}, {2, 4.0f}, {4, 6.0f}, {7, 6.0f}};
    for (const auto &[frame, metres] : expected) {
        CAPTURE(frame);
        CHECK(std::fabs(f17FocusDistanceAtFrame(o, frame) - metres) < 1e-6f);
    }
    LaunchOptions fixed;
    REQUIRE(parseArgs({"--lens-focus-distance", "4.5"}, fixed, error));
    CHECK(std::fabs(f17FocusDistanceAtFrame(fixed, 0) - 4.5f) < 1e-6f);
    CHECK(std::fabs(f17FocusDistanceAtFrame(fixed, 100) - 4.5f) < 1e-6f);
}
