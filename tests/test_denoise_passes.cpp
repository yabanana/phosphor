// The host side of the denoiser on recording Metal objects: which history each pass is given, frame by frame.
#include "../src/platform/metal/denoise_passes.cpp"

#include "support/source_text.h"

#include <doctest/doctest.h>

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <optional>
#include <random>
#include <span>
#include <tuple>

using namespace phosphor;

namespace {

LaunchOptions everySignal() {
    LaunchOptions o;
    o.directLighting = DirectLightingMode::ReSTIR;
    o.gi             = GiMode::ReSTIR;
    o.reflections    = ReflectionMode::RT;
    o.ao             = AoMode::RTAO;
    o.aoAtrousIterations = o.specularAtrousIterations = 3; // every cached stride, and the last one of the diffuse signals together
    return o;
}

// What the temporal pass of one signal was given.
struct Read {
    bool               reset, still, soft;
    std::optional<u32> writer; // 1 + the frame that wrote the whole previous history; none when its parts are not of one frame
};

class Rig final : rg::PassContext {
    MetalContext  context_;
    PipelineCache pipelines_;

  public:
    explicit Rig(const LaunchOptions& o) : passes(context_, pipelines_, o) {
        encoder_.run = [this](const std::string& kernel, const MTL4::ArgumentTable& t, MTL::Size groups, MTL::Size group) {
            dispatch(kernel, t, groups, group);
        };
        frame.width = frame.backingWidth = 8;
        frame.height = frame.backingHeight = 12; // not a whole number of tiles
        frame.unjitteredVP[0] = 1;
    }
    ShadowPasses::Frame        frame;
    DenoisePasses::FrameInputs inputs{.revisions = {1, 1, 1, 1}, .localLights = true, .lobeFeatures = 0, .lobeGuide = false, .signalEpoch = 1};
    DenoisePasses              passes;

    std::map<u32, std::vector<std::string>> filters; // the a-trous kernels of each signal in the last frame

    std::map<u32, Read> draw() {
        filters.clear();
        frame.slot = u32(frame.index % METAL_FRAMES_IN_FLIGHT);
        const glm::mat4 view = glm::lookAt(eye(), glm::vec3(0), glm::vec3(0, 1, 0));
        std::memcpy(frame.constants.view, &view, sizeof view);
        passes.prepareFrame(frame, inputs);
        const std::array<u64, 5> key{passes.version(), inputs.localLights, inputs.lobeGuide, frame.width, 1};
        if (key != built_) build(key);
        passes.bindFrame(executor_);
        executor_.bindBuffer(input_, &dummy_);
        for (const auto& pass : graph_.passes()) {
            pass_ = &pass;
            pass.execute(*this);
        }
        context_.event.value = ++frame.index;
        context_.uploads.clear();
        return std::exchange(reads_, {});
    }
    // The a-trous strides between the temporal pass of a signal and the texture handed back to be composed; 0 when it came back as it was.
    [[nodiscard]] u32 strides(u32 sig) const {
        const std::string number = std::to_string(sig), temporal = "F13 temporal signal " + number, filtered = "F13 filtered signal " + number;
        u32               resource = signals_[sig].resource;
        for (u32 count = 0;; ++count) {
            const auto writer = std::ranges::find_if(graph_.passes(), [&](const rg::PassNode& pass) {
                return std::ranges::find(pass.writes, resource, &rg::Access::resource) != pass.writes.end();
            });
            const std::string& name = graph_.resources()[resource].name;
            if (writer == graph_.passes().end() || name == temporal) return count;
            CHECK((name.starts_with(filtered) || name == "F13 filtered diffuse " + number)); // one pass filters all the diffuse signals
            const auto input = std::ranges::find_if(writer->reads, [&](const rg::Access& access) {
                const std::string& read = graph_.resources()[access.resource].name;
                return read == temporal || read.starts_with(filtered);
            });
            REQUIRE(input != writer->reads.end());
            resource = input->resource;
        }
    }

  private:
    // The camera looks at the origin, from further away every frame.
    [[nodiscard]] glm::vec3 eye() const { return glm::vec3(1, 2, 2) * float(frame.index + 1); }

    void build(const std::array<u64, 5>& key) {
        built_ = key;
        graph_.reset();
        executor_.buffers.clear();
        const auto image = graph_.importTexture("input", {rg::Format::RGBA32Float, frame.width, frame.height}, rg::ImportContentsDefined);
        input_           = graph_.importBuffer("input", {64}, rg::ImportContentsDefined);
        signals_         = passes.addSignals(graph_, {image, image, image, image}, image, input_, input_, inputs.lobeGuide ? input_ : rg::BufferRef{});
        REQUIRE(graph_.errors().empty());
    }
    void dispatch(const std::string& kernel, const MTL4::ArgumentTable& t, MTL::Size groups, MTL::Size group) {
        const auto& p        = *reinterpret_cast<const GPUDenoiseParams*>(t.buffers[0]);
        const bool  temporal = kernel.starts_with("denoise_temporal"), specular = p.signal == DENOISE_SIGNAL_SPECULAR;
        const bool  lobe     = specular && inputs.lobeGuide && inputs.lobeFeatures != 0;
        if (temporal || kernel.starts_with("denoise_atrous")) {
            CHECK(kernel.ends_with("_lobe") == lobe);
            CHECK(t.buffers[1] == dummy_.gpuAddress());
            if (specular) CHECK(t.buffers[3] == dummy_.gpuAddress());
            if (lobe) CHECK(t.buffers[temporal ? 9 : 4] == dummy_.gpuAddress());
            if (group.width == 1) CHECK(groups.width == p.width * p.height);
        }
        for (const auto& [cached, stride] : {std::pair{"denoise_atrous_tile1", 1u}, {"denoise_atrous_tile2", 2u}, {"denoise_atrous_guide4", 4u}, {"denoise_atrous_diffuse4", 4u}}) {
            if (!kernel.starts_with(cached)) continue;
            CHECK(p.atrousStep == stride);
            CHECK(group.width == denoiseTileWidth(stride));
            CHECK(group.height == 8);
            CHECK((groups.width * group.width >= p.width && (groups.width - 1) * group.width < p.width));
            CHECK((groups.height * group.height >= p.height && (groups.height - 1) * group.height < p.height));
        }
        if (kernel.starts_with("denoise_atrous")) filters[p.signal].push_back(kernel);
        if (kernel.starts_with("denoise_check")) {
            CHECK(words(t.buffers[3], 4)[0] == tag(0));
            CHECK(words(t.buffers[1], 4)[0] == tag(1));
            auto* counts = reinterpret_cast<u32*>(t.buffers[2]);
            counts[0]    = p.width * p.height;
            counts[6]    = p.viewID;
            counts[7]    = p.frameIndex;
        }
        if (!temporal) return;
        const auto&     row = p.currentViewDepthRow;
        const glm::vec3 point(3, 5, 7);
        CHECK(-(row[0] * point.x + row[1] * point.y + row[2] * point.z + row[3]) ==
              doctest::Approx(glm::dot(point - eye(), -glm::normalize(eye()))));
        const bool endpoint = lobe && (inputs.lobeFeatures & MATERIAL_FEATURE_TRANSMISSION);
        const bool added = reads_.emplace(p.signal, Read{(p.flags & DENOISE_RESET) != 0, (p.flags & DENOISE_STATIONARY) != 0,
                                                         (p.flags & DENOISE_SOFT_CHANGE) != 0, turnHistory(p, t, endpoint)}).second;
        CHECK(added);
    }
    // Reads every part of the previous history that the temporal kernel reads and writes the same part of the next one, for all the
    // pixels: a part that is misplaced, too short or on the wrong side is seen here or in the next frame.
    std::optional<u32> turnHistory(const GPUDenoiseParams& p, const MTL4::ArgumentTable& t, bool endpoint) {
        struct Part {
            u32    previous, next; // bindings
            size_t bytes;
        };
        const size_t      pixels = size_t(p.width) * p.height;
        std::vector<Part> parts{{5, 6, sizeof(GPUDenoiseHistoryHeader)}, {2, 4, pixels * sizeof(GPUDenoiseHistoryRecord)}};
        if (p.signal == DENOISE_SIGNAL_SPECULAR) parts.push_back({7, 8, pixels * sizeof(GPUDenoiseSpecularHistory)});
        if (endpoint) parts.push_back({10, 11, pixels * sizeof(GPUDenoiseEndpointHistory)});
        const u32 header = words(t.buffers[5], 4)[0];
        bool      whole  = true;
        for (u32 part = 0; part < parts.size(); ++part) {
            const auto [previous, next, bytes] = parts[part];
            REQUIRE(declared(pass_->reads, t.buffers[previous], bytes));
            REQUIRE(declared(pass_->writes, t.buffers[next], bytes));
            whole &= std::ranges::all_of(words(t.buffers[previous], bytes), [&](u32 word) { return word == header + part; });
            std::ranges::fill(words(t.buffers[next], bytes), tag(part));
        }
        return whole ? std::optional(header / 4) : std::nullopt;
    }
    // The word this frame fills a part of a history with.
    [[nodiscard]] u32 tag(u32 part) const { return u32(frame.index + 1) * 4 + part; }
    [[nodiscard]] static std::span<u32> words(MTL::GPUAddress address, size_t bytes) {
        return {reinterpret_cast<u32*>(address), bytes / sizeof(u32)};
    }
    // Whether the graph orders this use of the bytes: one of the accesses is of the buffer that holds them.
    [[nodiscard]] bool declared(const std::vector<rg::Access>& accesses, MTL::GPUAddress address, size_t bytes) const {
        return std::ranges::any_of(accesses, [&](const rg::Access& access) {
            const auto bound = executor_.buffers.find(access.resource);
            if (bound == executor_.buffers.end()) return false;
            const auto begin = bound->second->gpuAddress();
            return begin <= address && address + bytes <= begin + bound->second->bytes.size();
        });
    }
    [[nodiscard]] void* encoder() const override { return const_cast<MTL4::ComputeCommandEncoder*>(&encoder_); }
    [[nodiscard]] void* texture(rg::TextureRef) const override { return const_cast<MTL::Texture*>(&image_); }
    [[nodiscard]] void* buffer(rg::BufferRef ref) const override { return executor_.buffers.at(ref.resource); }
    [[nodiscard]] u32   chunk() const override { return 0; }
    [[nodiscard]] u32   chunkCount() const override { return 1; }
    [[nodiscard]] u64   frameIndex() const override { return frame.index; }

    MTL4::ComputeCommandEncoder encoder_;
    MTL::Texture                image_;
    MTL::Buffer                 dummy_{std::vector<unsigned char>(64)};
    rg::RenderGraph             graph_;
    const rg::PassNode*         pass_ = nullptr; // the one being run
    MetalGraphExecutor          executor_;
    rg::BufferRef               input_{};
    std::array<rg::TextureRef, 4> signals_{}; // as addSignals returned them
    std::array<u64, 5>          built_{};
    std::map<u32, Read>         reads_;
};

} // namespace

TEST_CASE("the denoised signals are the ones the options and the local lights produce") {
    for (const auto direct : {DirectLightingMode::Legacy, DirectLightingMode::BruteForce, DirectLightingMode::Clustered, DirectLightingMode::ReSTIR})
    for (const auto gi : {GiMode::Off, GiMode::DDGI, GiMode::Cache, GiMode::ReSTIR}) for (const bool ddgiDenoise : {false, true})
    for (const auto reflections : {ReflectionMode::Off, ReflectionMode::SSR, ReflectionMode::RT, ReflectionMode::Probes})
    for (const auto ao : {AoMode::Off, AoMode::GTAO, AoMode::RTAO}) for (const bool lit : {false, true}) {
        LaunchOptions options  = everySignal();
        options.directLighting = direct;
        options.gi             = gi;
        options.ddgiDenoise    = ddgiDenoise;
        options.reflections    = reflections;
        options.ao             = ao;
        Rig rig(options);
        rig.inputs.localLights = lit;
        const auto reads       = rig.draw();
        CHECK(reads.contains(DENOISE_SIGNAL_DI) == (lit && direct != DirectLightingMode::Legacy));
        CHECK(reads.contains(DENOISE_SIGNAL_GI) == (gi == GiMode::Cache || gi == GiMode::ReSTIR || (gi == GiMode::DDGI && ddgiDenoise)));
        CHECK(reads.contains(DENOISE_SIGNAL_SPECULAR) == (reflections != ReflectionMode::Off));
        CHECK(reads.contains(DENOISE_SIGNAL_AO) == (ao != AoMode::Off));
        for (u32 sig = 0; sig < 4; ++sig) CHECK(rig.strides(sig) == (reads.contains(sig) ? 3 : 0));
    }
}

// A signal reads history only when nothing it depends on changed since the last frame of its view, and then reads what that frame wrote.
TEST_CASE("each denoised signal reads what the last frame of its view wrote, or nothing") {
    enum Event : u32 { Keep, Cut, Reset, Width, Grow, Content, Lights, Guide, Transmission, Camera, Soft, Events };
    using Extent = std::array<u32, 3>;
    struct Seen {
        u32    storage;
        u64    revision;
        Extent extent;
        u32    writer;
        u64    epoch;
        float  camera;
    };
    std::mt19937 random(7);
    const auto   below = [&](u32 n) { return u32(random() % n); };
    u32          reused = 0;
    for (u32 sequence = 0; sequence < 200; ++sequence) {
        LaunchOptions options = everySignal();
        if (sequence % 2) options.ao = AoMode::Off; // without AO the diffuse signals are filtered one by one
        Rig                                                rig(options);
        std::array<std::array<std::optional<Seen>, 4>, HistoryRegistry::MaxViews> seen{};
        std::array<u32, 4>                                 storage{}, capacity{};
        bool                                               endpoint = false;
        u64                                                resets = 0; // of every view, while a frame draws and cuts one
        for (u32 i = 0; i < 40; ++i) {
            auto& f = rig.frame;
            f.view  = below(3) ? 0 : below(HistoryRegistry::MaxViews);
            f.cut = f.reset = false;
            switch (below(2) ? Keep : Event(below(Events))) {
            case Cut: f.cut = true; break;
            case Reset: f.reset = true; ++resets; break;
            case Width: f.width = 1 + below(f.backingWidth); break;
            case Grow: f.backingWidth += 4; break;
            case Content: ++rig.inputs.revisions[below(4)]; break;
            case Lights: rig.inputs.localLights = !rig.inputs.localLights; ++rig.inputs.revisions[DENOISE_SIGNAL_DI]; break;
            case Guide: rig.inputs.lobeGuide = !rig.inputs.lobeGuide; break;
            case Transmission: rig.inputs.lobeFeatures ^= MATERIAL_FEATURE_TRANSMISSION; break;
            case Camera: ++f.unjitteredVP[0]; break;
            case Soft: ++rig.inputs.signalEpoch; break;
            default: break;
            }
            const auto reads  = rig.draw();
            const u32  pixels = f.backingWidth * f.backingHeight;
            for (u32 sig = 0; sig < 4; ++sig) {
                CAPTURE(sequence);
                CAPTURE(i);
                CAPTURE(sig);
                REQUIRE(reads.contains(sig) == (sig == DENOISE_SIGNAL_DI ? rig.inputs.localLights : sig != DENOISE_SIGNAL_AO || sequence % 2 == 0));
                CHECK(rig.strides(sig) == (reads.contains(sig) ? 3 : 0));
                if (!reads.contains(sig)) continue;
                const bool wantsEndpoint = sig == DENOISE_SIGNAL_SPECULAR && rig.inputs.lobeGuide && rig.inputs.lobeFeatures != 0;
                if (pixels > capacity[sig] || (sig == DENOISE_SIGNAL_SPECULAR && wantsEndpoint != endpoint)) ++storage[sig];
                capacity[sig] = std::max(capacity[sig], pixels);
                if (sig == DENOISE_SIGNAL_SPECULAR) endpoint = wantsEndpoint;
                auto&        last = seen[f.view][sig];
                const Read&  read = reads.at(sig);
                const Extent extent{f.width, f.backingWidth, f.backingHeight};
                const bool   same = last && last->storage == storage[sig] && last->revision == rig.inputs.revisions[sig] + resets && last->extent == extent;
                CHECK(read.reset == (f.cut || !same));
                const bool   kept = last && last->epoch == rig.inputs.signalEpoch;
                CHECK(read.soft == (sig == DENOISE_SIGNAL_SPECULAR && !kept));
                CHECK(read.still == (sig == DENOISE_SIGNAL_SPECULAR && kept && last->camera == f.unjitteredVP[0]));
                if (!read.reset) CHECK(read.writer == last->writer);
                reused += !read.reset;
                last = Seen{storage[sig], rig.inputs.revisions[sig] + resets, extent, u32(f.index), rig.inputs.signalEpoch, f.unjitteredVP[0]};
            }
        }
    }
    CHECK(reused > 1000);
}

TEST_CASE("a larger frame after a smaller one releases no history") {
    Rig rig(everySignal());
    rig.inputs.lobeFeatures = MATERIAL_FEATURE_TRANSMISSION;
    const auto restarts = [&](u32 view, u32 width) {
        rig.frame.view  = view;
        rig.frame.width = rig.frame.backingWidth = width;
        return rig.draw().at(DENOISE_SIGNAL_SPECULAR).reset;
    };
    CHECK(restarts(0, 16));
    rig.inputs.lobeGuide = true; // the specular history gets another layout, in new storage
    CHECK(restarts(1, 8));
    CHECK(restarts(0, 16));
    CHECK_FALSE(restarts(1, 8));
    CHECK_FALSE(restarts(0, 16));
}

// The epoch belongs to what the history holds, so preparing a frame does not consume a change.
TEST_CASE("a specular history sees a change until a frame has written it") {
    Rig rig(everySignal());
    (void)rig.draw();
    CHECK(rig.draw().at(DENOISE_SIGNAL_SPECULAR).still);
    ++rig.inputs.signalEpoch;
    rig.passes.prepareFrame(rig.frame, rig.inputs);
    CHECK(rig.draw().at(DENOISE_SIGNAL_SPECULAR).soft);
    CHECK(rig.draw().at(DENOISE_SIGNAL_SPECULAR).still);
}

TEST_CASE("the checkpoint of a signal tells the epoch and the revision of its history") {
    LaunchOptions options = everySignal();
    options.debugLighting = true;
    Rig rig(options);
    rig.inputs.revisions   = {3, 5, 7, 11};
    const auto told = [&](const std::string& change, u32 epoch, bool reset) {
        CAPTURE(change);
        (void)rig.draw();
        for (u32 sig = 0; sig < 4; ++sig) {
            const std::string text = rig.passes.completedCheckpoint(rig.frame.slot, sig);
            CHECK(text.ends_with(",\"epoch\":" + std::to_string(epoch) + ",\"revision\":" + std::to_string(rig.inputs.revisions[sig]) +
                                 ",\"reset\":" + (reset ? "true" : "false") + ",\"atrous_iterations\":3}"));
        }
    };
    told("first frame", 2, true); // its storage is new, and so is its content
    told("nothing", 2, false);
    rig.frame.width = 4;
    rig.frame.cut   = true;
    told("a cut on a frame that rebuilds the graph", 3, true);
    rig.frame.cut = false;
    for (auto& revision : rig.inputs.revisions) ++revision;
    told("the content", 4, true);
}

TEST_CASE("the frames a history holds start again at one after a reset") {
    Rig rig(everySignal());
    for (const auto& [cut, frames] : {std::pair{false, 1u}, {false, 2u}, {false, 3u}, {true, 1u}, {false, 2u}}) {
        rig.frame.cut = cut;
        (void)rig.draw();
        CHECK(rig.passes.historyFrames(DENOISE_SIGNAL_SPECULAR) == frames + 1); // asked after the frame: the next one
    }
}

TEST_CASE("the reference diagnostics filter the cached strides with the generic kernel") {
    const auto filters = [](const char* guide4, const char* all) {
        ::setenv("PHOSPHOR_DIAGNOSTIC_DENOISE_GUIDE4_REFERENCE", guide4, 1);
        ::setenv("PHOSPHOR_DIAGNOSTIC_DENOISE_REFERENCE", all, 1);
        Rig rig(everySignal());
        ::unsetenv("PHOSPHOR_DIAGNOSTIC_DENOISE_GUIDE4_REFERENCE");
        ::unsetenv("PHOSPHOR_DIAGNOSTIC_DENOISE_REFERENCE");
        (void)rig.draw();
        return rig.filters;
    };
    using Kernels = std::vector<std::string>;
    const Kernels reference(3, "denoise_atrous");
    CHECK(filters("0", "0")[DENOISE_SIGNAL_SPECULAR] == Kernels{"denoise_atrous_tile1", "denoise_atrous_tile2", "denoise_atrous_guide4"});
    CHECK(filters("0", "0")[DENOISE_SIGNAL_GI] == Kernels{"denoise_atrous_tile1", "denoise_atrous_tile2", "denoise_atrous_diffuse4"});
    for (const u32 sig : {DENOISE_SIGNAL_DI, DENOISE_SIGNAL_GI, DENOISE_SIGNAL_SPECULAR, DENOISE_SIGNAL_AO}) {
        CHECK(filters("1", "0")[sig] == Kernels{"denoise_atrous_tile1", "denoise_atrous_tile2", "denoise_atrous"});
        CHECK(filters("0", "1")[sig] == reference);
        CHECK(filters("1", "1")[sig] == reference);
    }
}

// The histories know their content only by the revision the caller gives: whatever changes the image of a signal has to be in it.
TEST_CASE("the revision of each denoised signal covers the scene, the geometry and the light it depends on") {
    const auto reflection = test::source::compactCode("src/platform/metal/reflection_passes.cpp");
    CHECK(test::source::eachOnce(reflection, {
        "denoise.prepareFrame(frame,{.revisions={geometryEpoch+direct.lightRevision(),geometryEpoch+giRevision,specularEpoch,geometryEpoch},",
        ".localLights=!direct.emptyLocalLighting(),",
        ".signalEpoch=signalEpoch}",
        "GeometryContentcontent{{f.scene,store.structureVersion(),materialRevision,p.generation()},rt?rt->geometryRevision():0,instanceRevision,nodeRevision,motionRevision};",
        "specularEpoch+=lastContent.specular!=content.specular;geometryEpoch+=lastContent!=content;lastContent=content;",
    }));
}

TEST_CASE("the report names a probe source only when a kernel reads the probe") {
    const auto reflection = test::source::withoutSpaces(test::source::read("src/platform/metal/reflection_passes.cpp"));
    CHECK(test::source::inOrderOnce(reflection, {
        "if(i.work.probe&&o.reflectionCaptureProbe)returni.rtCapture?\"actual-scene-rt\":\"actual-static-raster-unshadowed\";",
        "if(i.work.probe&&!o.reflectionProbePath.empty())return\"cooked-linear-pfm\";",
        "return\"analytic-environment\";",
    }));
}
