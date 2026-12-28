// The host side of the atmosphere, the clouds and the fog on recording Metal objects: which tables a frame fills, which history each
// pass is given, and when the graph of the frame changes.
#include "../src/platform/metal/atmosphere_passes.cpp"
#include "../src/platform/metal/fog_export.cpp"
#include "../src/platform/metal/volume_diagnostics.cpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <string>

using namespace phosphor;

namespace {

LaunchOptions everyVolume() {
    LaunchOptions o;
    o.atmosphere = o.fog = o.clouds = true;
    std::ranges::fill(o.fogGrid, 4u);
    return o;
}

// The history that a temporal pass was given: valid, and the frame that wrote it (1 +) with its view-projection.
struct Read {
    bool  valid;
    u32   writer;
    float viewProjection, seconds;
};

class Rig final : rg::PassContext {
    MetalContext         context_;
    PipelineCache        pipelines_;
    SceneRenderer        scene_;
    DirectLightingPasses direct_;
    GiPasses             gi_;
    ShadowPasses         shadows_;

  public:
    explicit Rig(const LaunchOptions& o) {
        shadows_.resources.parameters.cascades[3].splitFar = 100;
        gi_.resources.states = &input_;
        gi_.resources.params = input_.gpuAddress() + 32;
        passes.emplace(context_, pipelines_, scene_, o.fog ? &direct_ : nullptr, &rt,
                       o.gi == GiMode::Off ? nullptr : &gi_, shadows_, o);
        encoder_.run = [this](const std::string& kernel, const MTL4::ArgumentTable& t, MTL::Size threads, MTL::Size) { dispatch(kernel, t, threads); };
        frame.index = 1; // the first frame of an application logs its settings
        frame.width = frame.backingWidth = 16;
        frame.height = frame.backingHeight = 8;
        for (const u32 diagonal : {5u, 10u, 15u}) frame.constants.viewProjection[diagonal] = 1;
    }
    ~Rig() override {
        passes.reset();
        CHECK(context_.memory().owned == 0);
    }
    AccelerationStructures          rt;
    ShadowPasses::Frame             frame;
    double                          seconds = 0;
    bool                            cascades = false; // the shadow module records the maps of the sun
    std::optional<AtmospherePasses> passes;

    // Of the last frame.
    std::vector<std::string> tables; // the look-up tables it filled
    std::optional<Read>      cloud, fog;
    bool                     probes = false; // the fog read the probes of the GI
    bool                     foreignCloud = false, foreignFog = false; // the diagnostic overwrote the history that the pass read
    bool                     examined = false;                         // the diagnostic took its samples
    u32                      graphs = 0;                               // built since the start

    void draw() {
        tables.clear();
        cloud.reset();
        fog.reset();
        foreign_ = {};
        examined = false;
        frame.slot = u32(frame.index % METAL_FRAMES_IN_FLIGHT);
        frame.constants.viewProjection[0] = frame.constants.view[0] = float(frame.index + 1);
        shadows_.resources.parameters.flags = cascades ? SHADOW_FLAG_CSM : 0;
        (void)passes->prepareLighting(seconds);
        passes->prepareFrame(frame, 1, 1);
        const std::array<u64, 5> key{passes->version(), frame.width, frame.height, frame.backingWidth, frame.backingHeight};
        if (key != built_) build(key);
        passes->bindFrame(executor_);
        for (const auto ref : {scene_.data, direct_.lightsInGraph, direct_.emittersInGraph, gi_.resources.stateRef})
            executor_.bindBuffer(ref, &input_);
        for (const u32 pass : order_) {
            pass_ = &graph_.passes()[pass];
            pass_->execute(*this);
        }
        context_.event.value = ++frame.index;
        context_.uploads.clear();
        (void)passes->consumeDiagnostics(frame.slot);
    }
    void reloadPipelines() { ++pipelines_.reloads; }

  private:
    void build(const std::array<u64, 5>& key) {
        ++graphs;
        built_ = key;
        graph_.reset();
        executor_ = {};
        images_.clear();
        const auto image = [&](const char* name) {
            return graph_.importTexture(name, {rg::Format::RGBA32Float, frame.width, frame.height}, rg::ImportContentsDefined);
        };
        const auto buffer = [&](const char* name) { return graph_.importBuffer(name, {64}, rg::ImportContentsDefined); };
        scene_.data           = buffer("scene");
        direct_.lightsInGraph = buffer("lights");
        direct_.emittersInGraph = buffer("emitters");
        gi_.resources.stateRef   = buffer("probe states");
        gi_.resources.irradiance = image("probe irradiance");
        gi_.resources.moments    = image("probe moments");
        std::ranges::generate(shadows_.resources.maps, [&] { return cascades ? image("cascade") : rg::TextureRef{}; });
        const rg::TextureRef composed = passes->addToGraph(graph_, image("scene radiance"), image("scene depth"));
        const auto present = [&](rg::PassBuilder& b) {
            b.read(composed, rg::Usage::ShaderRead, rg::StageDispatch);
            b.setSideEffect();
        };
        graph_.addPass("present", rg::PassType::Compute, present, [](rg::PassContext&) {});
        const rg::CompiledGraph compiled = rg::compile(graph_);
        REQUIRE(compiled.ok);
        order_ = compiled.order;
        CHECK(order_.size() == graph_.passes().size()); // what a pass writes is read, or kept for later frames
    }
    void dispatch(const std::string& kernel, const MTL4::ArgumentTable& t, MTL::Size threads) {
        if (kernel == "atmosphere_transmittance" || kernel == "atmosphere_multiscattering" || kernel == "atmosphere_sky_view") {
            tables.push_back(kernel.substr(std::string("atmosphere_").size()));
            CHECK(t.textures[5] != t.textures[0]);
        }
        if (kernel == "atmosphere_sky_view") filled_.at(frame.view) = t.textures[5];
        if (kernel == "atmosphere_apply") CHECK(t.textures[2] == filled_.at(frame.view)); // the sky of this view
        if (kernel == "volume_numeric_collect") examined = true;
        if (kernel.starts_with("volume_foreign_")) {
            const auto& d     = *reinterpret_cast<const GPUVolumeDiagnosticParams*>(t.buffers[17]);
            const bool  cloud = kernel.ends_with("cloud_history");
            foreign_.at(cloud) = {t.buffers[18], std::min(threads.width, cloud ? d.fogIndices[0] : d.fogX * d.fogY * d.fogZ)};
        }
        if (kernel == "clouds_temporal") {
            const auto& p = *reinterpret_cast<const GPUCloudParams*>(t.buffers[0]);
            CHECK((threads.width == p.width && threads.height == p.height));
            cloud        = turnHistory(p, t.buffers[3], t.buffers[2], size_t(p.width) * p.height * sizeof(GPUCloudHistory));
            cloud->seconds = p.previousTimeSeconds;
            foreignCloud = foreign_[1] == std::pair{t.buffers[3], p.width * p.height};
        }
        if (kernel.starts_with("fog_inject")) {
            CHECK(kernel == (rt.ready ? "fog_inject_rt" : "fog_inject"));
            CHECK(pass_->name.ends_with(rt.ready ? "RT visibility" : "CSM visibility"));
            const u32 flags = reinterpret_cast<const GPUFogParams*>(t.buffers[0])->flags;
            CHECK((flags & VOLUME_SHADOW_CSM) == (cascades && !rt.ready ? VOLUME_SHADOW_CSM : 0u));
            if (!rt.ready) CHECK(std::all_of(t.textures.begin() + 8, t.textures.begin() + 12, [&](MTL::GPUAddress map) { return read(map); }));
            probes = (flags & VOLUME_ENABLE_GI) != 0;
            if (probes) CHECK((t.buffers[3] == gi_.resources.params && t.buffers[4] == input_.gpuAddress()));
            CHECK((t.buffers[3] && t.buffers[4]));
        }
        if (kernel == "fog_temporal") {
            const auto& p = *reinterpret_cast<const GPUFogParams*>(t.buffers[0]);
            fog        = turnHistory(p, t.buffers[16], t.buffers[1], size_t(p.gridX) * p.gridY * p.gridZ * sizeof(GPUFogCell));
            foreignFog = foreign_[0] == std::pair{t.buffers[16], p.gridX * p.gridY * p.gridZ};
        }
    }
    // Reads the whole history and writes the next one, with the number of this frame in every word.
    template <class Params>
    Read turnHistory(const Params& p, MTL::GPUAddress from, MTL::GPUAddress to, size_t bytes) {
        CHECK(declared(pass_->reads, from, bytes));
        CHECK(declared(pass_->writes, to, bytes));
        const auto previous = words(from, bytes);
        const Read read{(p.flags & VOLUME_HISTORY_VALID) != 0, previous[0], p.previousViewProjection[0], 0};
        if (read.valid) CHECK(std::ranges::all_of(previous, [&](u32 word) { return word == read.writer; }));
        std::ranges::fill(words(to, bytes), u32(frame.index + 1));
        return read;
    }
    [[nodiscard]] static std::span<u32> words(MTL::GPUAddress address, size_t bytes) { return {reinterpret_cast<u32*>(address), bytes / sizeof(u32)}; }
    // Whether the graph orders this use of the bytes: one of the accesses is of the buffer that holds them.
    [[nodiscard]] bool declared(const std::vector<rg::Access>& accesses, MTL::GPUAddress address, size_t bytes) const {
        return std::ranges::any_of(accesses, [&](const rg::Access& access) {
            const auto bound = executor_.buffers.find(access.resource);
            if (bound == executor_.buffers.end()) return false;
            const auto begin = bound->second->gpuAddress();
            return begin <= address && address + bytes <= begin + bound->second->bytes.size();
        });
    }
    // Whether the graph orders the reads of an image.
    [[nodiscard]] bool read(MTL::GPUAddress image) const {
        return std::ranges::any_of(pass_->reads, [&](const rg::Access& access) {
            const auto known = images_.find(access.resource);
            return known != images_.end() && known->second.gpuResourceID() == image;
        });
    }
    [[nodiscard]] void* encoder() const override { return const_cast<MTL4::ComputeCommandEncoder*>(&encoder_); }
    [[nodiscard]] void* texture(rg::TextureRef ref) const override {
        if (const auto bound = executor_.textures.find(ref.resource); bound != executor_.textures.end()) return bound->second;
        return &images_.try_emplace(ref.resource, MTL::Texture{{MTL::PixelFormatRGBA32Float, frame.width, frame.height}}).first->second;
    }
    [[nodiscard]] void* buffer(rg::BufferRef ref) const override { return executor_.buffers.at(ref.resource); }
    [[nodiscard]] u32   chunk() const override { return 0; }
    [[nodiscard]] u32   chunkCount() const override { return 1; }
    [[nodiscard]] u64   frameIndex() const override { return frame.index; }

    MTL4::ComputeCommandEncoder         encoder_;
    mutable std::map<u32, MTL::Texture> images_; // that no pass of the volumes owns
    MTL::Buffer                         input_{std::vector<unsigned char>(64)};
    rg::RenderGraph                     graph_;
    std::vector<u32>                    order_;
    const rg::PassNode*                 pass_ = nullptr; // the one being run
    MetalGraphExecutor                  executor_;
    std::array<u64, 5>                  built_{};
    std::array<std::pair<MTL::GPUAddress, u32>, 2> foreign_{}; // of the fog and of the clouds: the records that the diagnostic overwrote
    std::array<MTL::GPUAddress, HistoryRegistry::MaxViews> filled_{};
};

const std::vector<std::string> kAll{"transmittance", "multiscattering", "sky_view"}, kSky{"sky_view"}, kNone;

} // namespace

TEST_CASE("the graph of the volumes does not depend on the view that is drawn") {
    Rig rig(everyVolume());
    for (u32 i = 0; i < 4; ++i) {
        rig.frame.view = i % 2;
        rig.draw();
    }
    const u32 warm = rig.graphs;
    for (u32 i = 0; i < 6; ++i) {
        rig.frame.view = i % 2;
        rig.draw();
    }
    CHECK(rig.graphs == warm);
    rig.rt.ready = true; // checked by the fog injection
    rig.draw();
    CHECK(rig.graphs == warm + 1);
    rig.frame.backingWidth += 16; // larger clouds: their buffers are declared with their size
    rig.draw();
    CHECK(rig.graphs == warm + 2);
}

TEST_CASE("a look-up table of the atmosphere is filled when what it depends on changes, and only then") {
    std::mt19937 random(11);
    LaunchOptions options = everyVolume();
    options.fog           = false;
    Rig rig(options);
    std::array<bool, 3> sky{}; // up to date for each view
    bool                physics = false;
    u32                 kept    = 0;
    for (u32 i = 0; i < 300; ++i) {
        CAPTURE(i);
        rig.frame.view = random() % 3;
        switch (random() % 8) {
        case 0: rig.seconds += 1; sky = {}; break;
        case 1: rig.reloadPipelines(); sky = {}; physics = false; break;
        case 2: rig.frame.constants.cameraPosition[1] += 1; sky = {}; break;
        default: break;
        }
        rig.draw();
        CHECK(rig.tables == (!physics ? kAll : !sky[rig.frame.view] ? kSky : kNone));
        kept += rig.tables.empty();
        physics = sky[rig.frame.view] = true;
    }
    CHECK(kept > 50);
}

// A pass reads history only when nothing it depends on changed since the last frame of its view, and then reads what that frame wrote.
TEST_CASE("the clouds and the fog read what the last frame of their view wrote, or nothing") {
    enum Event : u32 { Keep, Move, Teleport, Reset, Narrow, Grow, Scene, Reload, Time, Jump, Events };
    struct Seen {
        std::array<u64, 5> content;
        u32                writer;
        double             seconds;
    };
    std::mt19937 random(7);
    const auto   below = [&](u32 n) { return u32(random() % n); };
    u32          clouds = 0, fogs = 0;
    for (u32 sequence = 0; sequence < 40; ++sequence) {
        Rig                                rig(everyVolume());
        std::array<std::optional<Seen>, 3> cloud, fog;
        u64                                revision = 0, storage = 0, light = 0;
        u32                                capacity = 0;
        for (u32 i = 0; i < 40; ++i) {
            CAPTURE(sequence);
            CAPTURE(i);
            auto& f = rig.frame;
            f.view  = below(2) ? 0 : below(3);
            f.cut = f.explicitCut = f.reset = false;
            switch (below(3) ? Keep : Event(below(Events))) {
            case Move: f.cut = true; break; // faster than the camera-cut heuristic allows
            case Teleport: f.cut = f.explicitCut = true; break;
            case Reset: f.reset = true; break;
            case Narrow: f.width = 1 + below(f.backingWidth); break;
            case Grow: f.backingHeight += 4; break;
            case Scene: ++f.scene; ++revision; break;
            case Reload: rig.reloadPipelines(); ++revision; break;
            case Time: rig.seconds += 0.5; ++light; break;
            case Jump: rig.seconds += 100; ++light; ++revision; break;
            default: break;
            }
            rig.draw();
            const u32 pixels = (f.backingWidth + 1) / 2 * ((f.backingHeight + 1) / 2);
            storage += pixels > capacity;
            capacity = std::max(capacity, pixels);
            const auto check = [&](const Read& read, std::optional<Seen>& last, const std::array<u64, 5>& content, bool cut) {
                CHECK(read.valid == (last && last->content == content && !cut));
                if (read.valid) CHECK((read.writer == last->writer && read.viewProjection == float(last->writer)));
                last = Seen{content, u32(f.index), rig.seconds};
            };
            REQUIRE((rig.cloud && rig.fog));
            if (rig.cloud->valid && cloud[f.view]) CHECK(rig.cloud->seconds == float(cloud[f.view]->seconds));
            check(*rig.cloud, cloud[f.view], {revision, storage, f.width, f.height, 0}, f.explicitCut || f.reset);
            check(*rig.fog, fog[f.view], {revision, light, f.width, f.height, 0}, f.cut || f.reset);
            clouds += rig.cloud->valid;
            fogs += rig.fog->valid;
        }
    }
    CHECK(clouds > 500);
    CHECK(fogs > 300);
}

TEST_CASE("the fog is refused without the direct lighting that has its local lights") {
    MetalContext   context;
    PipelineCache  pipelines;
    SceneRenderer  scene;
    ShadowPasses   shadows;
    CHECK_THROWS_AS(AtmospherePasses(context, pipelines, scene, nullptr, nullptr, nullptr, shadows, everyVolume()),
                    std::invalid_argument);
}

TEST_CASE("the fog reads the probes of the GI when there is one") {
    LaunchOptions options = everyVolume();
    for (const GiMode gi : {GiMode::Off, GiMode::DDGI}) {
        options.gi = gi;
        Rig rig(options);
        rig.draw();
        CHECK(rig.probes == (gi != GiMode::Off));
    }
}

TEST_CASE("the fog is shadowed by the rays, by the cascades that are recorded, or by nothing") {
    for (const bool cascades : {false, true})
        for (const bool rays : {false, true}) {
            Rig rig(everyVolume());
            rig.cascades = cascades;
            rig.rt.ready = rays;
            rig.draw(); // checked by the fog injection
            CHECK(rig.fog);
        }
}

TEST_CASE("the full-rate clouds keep no history, and the fog can be told to use none") {
    LaunchOptions options = everyVolume();
    for (const bool clouds : {false, true}) {
        options.cloudFullRate = !clouds;
        options.fogHistory    = !clouds;
        Rig rig(options);
        rig.draw();
        rig.draw();
        CHECK((rig.cloud && rig.cloud->valid) == clouds);
        REQUIRE(rig.fog);
        CHECK(rig.fog->valid == !clouds);
    }
}

TEST_CASE("a foreign history reaches every record that the examined frame reads") {
    LaunchOptions options      = everyVolume();
    options.debugLighting      = 1; // every frame
    options.debugVolumeCorrupt = VOLUME_CORRUPT_HISTORY;
    for (const bool clouds : {false, true}) {
        Rig rig(options);
        for (const bool foreign : {false, true}) { // the first frame has no history
            rig.draw();
            CHECK(rig.foreignCloud == foreign);
            CHECK(rig.foreignFog == foreign);
        }
        (clouds ? rig.frame.cut : rig.frame.explicitCut) = true; // only the clouds, or only the fog, still read theirs
        rig.draw();
        CHECK(rig.foreignCloud == clouds);
        CHECK(rig.foreignFog == !clouds);
    }
}

TEST_CASE("a fault of the atmosphere is in what the examined frame is given, and not in what the diagnostic expects") {
    struct Fault {
        u32                             corruption;
        const std::vector<std::string>& tables; // that the examined frame fills when the sun has moved
        void (*inject)(GPUAtmosphereParams&);
    };
    const auto directory = std::filesystem::temp_directory_path() / "phosphor_volume_faults";
    for (const auto& [corruption, tables, inject] : {
             Fault{VOLUME_CORRUPT_UNITS, kAll, [](GPUAtmosphereParams& p) { p.corruption = VOLUME_CORRUPT_UNITS; }},
             Fault{VOLUME_CORRUPT_LIGHT, kSky, [](GPUAtmosphereParams& p) { for (float& value : p.sunIrradiance) value *= 8; }},
             Fault{VOLUME_CORRUPT_MOON, kSky, [](GPUAtmosphereParams& p) { p.moonPhase *= 0.5f; }},
             Fault{VOLUME_CORRUPT_OMIT_LUT, kNone, [](GPUAtmosphereParams&) {}}, // the stale tables have another revision than both
         }) {
        CAPTURE(corruption);
        std::filesystem::remove_all(directory);
        LaunchOptions options      = everyVolume();
        options.debugLighting      = 2; // every other frame
        options.debugVolumeCorrupt = corruption;
        options.volumeOracle       = directory.string();
        Rig rig(options);
        for (const u32 index : {1u, 2u, 3u}) {
            if (index == 3) rig.seconds = 1;
            rig.draw();
            CHECK(rig.examined == (index != 2));
            CHECK(rig.tables == (index == 1 ? kAll : index == 2 ? kNone : tables));
        }
        nlohmann::json report;
        std::ifstream(directory / "frame-000003-view-0.json") >> report;
        CHECK(report["corruption_armed"] == true);
        // The sun has moved, which the fog does not outlive and the clouds do.
        CHECK((report["history_eligible"]["fog"] == false && report["history_eligible"]["clouds"] == true));
        CHECK((report["clock"]["frozen_base"] == false && report["clock"]["seconds"] == 1));
        // The diagnostic expects the tables that the frame asks for, the stale ones included.
        CHECK(report["settings"]["expected_physics_revision"] == report["parameter_blocks"]["submitted_atmosphere"][86]);
        const auto words = [&](const char* block) { return report["parameter_blocks"][block].get<std::array<u32, sizeof(GPUAtmosphereParams) / 4>>(); };
        auto given = std::bit_cast<GPUAtmosphereParams>(words("expected_atmosphere"));
        CHECK((given.corruption == 0 && given.sunIrradiance[0] > 0 && given.moonPhase > 0));
        inject(given);
        CHECK(std::bit_cast<decltype(words(""))>(given) == words("submitted_atmosphere"));
    }
    std::filesystem::remove_all(directory);
}
