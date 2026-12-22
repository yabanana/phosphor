#include "app/capture_set.h"

#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "core/log.h"
#include "core/write_file.h"
#include "platform/metal/direct_lighting_passes.h"
#include "platform/metal/frame_capture.h"
#include "platform/metal/gpu_capture.h"
#include "platform/metal/linear_capture.h"
#include "platform/metal/metal_context.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/reference_snapshot.h"
#include "platform/metal/reflection_passes.h"
#include "rendergraph/pass_context.h"
#include "scene/camera.h"
#include "testbench/reflection_validation.h"

#include <glm/gtc/type_ptr.hpp>
#include <json.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>

namespace phosphor {

CaptureSet::CaptureSet(MetalContext& context, PipelineCache& pipelines, const LaunchOptions& options, SceneRenderer& renderer,
                       AccelerationStructures* rt, ReflectionPasses* reflections, DirectLightingPasses* directLighting)
    : context_(context), pipelines_(pipelines), options_(options), directLighting_(directLighting) {
    if (options.gpuCapture) trace_ = std::make_unique<GpuCapture>(context, options.gpuCaptureDir, options.gpuCaptureMax);
    if (!options.exportReference.empty())
        reference_ = std::make_unique<ReferenceSnapshot>(context, renderer, options.exportReference, options.exportReferenceFrame, rt);
    if (!options.captureSequence.empty()) std::filesystem::create_directories(options.captureSequence);
    if (!options.capturePath.empty() || !options.captureSequence.empty()) png_ = std::make_unique<FrameCapture>(context);
    if (options.captureLinear.empty() && options.captureLinearSequence.empty()) return;

    const CaptureSignal signal = captureSignalTraits(options.captureLinearSignal).value();
    if (options.captureLinearSignal >= CAPTURE_SIGNAL_OPAQUE && !f16CaptureSignalHasProducer(options.captureLinearSignal)) {
        // Never a black or mislabelled file: the run exits 1 before the first frame.
        LOG_ERROR("linear capture signal %s has no producer in this frame", signal.name.data());
        refused_ = true;
        return;
    }
    LinearCapture::Config config;
    config.path = options.captureLinear;
    config.sequence = options.captureLinearSequence;
    config.frame = options.captureLinearFrame;
    config.every = options.captureEvery;
    config.accumulate = options.captureLinearAccumulate;
    config.scalar = signal.scalar;
    config.levelSource = signal.pyramidLevel;
    config.level = options.captureLinearLevel;
    // Denoise history checkpoints exist only where the independent checks are encoded (--debug-lighting); product captures
    // carry no history metadata.
    if (options.debugLighting && options.reflectionScene == "ao-temporal-wall" &&
        options.captureLinearSignal == CAPTURE_SIGNAL_AO_FILTERED) {
        config.completedMetadata = [reflections](u32 slot) { return reflections->completedAOCheckpoint(slot); };
    } else if (options.debugLighting && options.temporalScript && options.lightingDenoise != LightingDenoiseMode::Off) {
        config.completedMetadata = [this, reflections](u32 slot) {
            nlohmann::json signals = nlohmann::json::object();
            for (const auto& [enabled, signal] : std::array<std::pair<bool, u32>, 4>{{
                     {options_.directLighting != DirectLightingMode::Legacy, DENOISE_SIGNAL_DI},
                     {denoisesGi(options_), DENOISE_SIGNAL_GI},
                     {options_.reflections != ReflectionMode::Off, DENOISE_SIGNAL_SPECULAR},
                     {options_.ao != AoMode::Off, DENOISE_SIGNAL_AO}}})
                if (enabled) {
                    const auto checkpoint = reflections->completedSignalCheckpoint(slot, signal);
                    if (!checkpoint.empty()) signals[std::to_string(signal)] = nlohmann::json::parse(checkpoint);
                }
            return signals.dump();
        };
    }
    linear_ = std::make_unique<LinearCapture>(context, pipelines, std::move(config));
}

CaptureSet::~CaptureSet() = default;

void CaptureSet::loadScene(const GpuScene& scene, const SceneStore& store, const MetalTextureManager& textures) {
    if (reference_) reference_->loadScene(scene, store, textures);
}

void CaptureSet::reserveLinear(u32 width, u32 height) {
    if (linear_) linear_->reserve(width, height);
}

void CaptureSet::schedule(u32 presented) {
    // The last frame of a run (or the first frame when interactive).
    const bool lastFrame = !options_.benchmark() || presented + 1 == options_.warmup + options_.frames;
    pngDue_ = png_ && lastFrame && !pngTaken_;
}

bool CaptureSet::linearNeedsFinalPipelines() const {
    return linear_ && captureSignalTraits(options_.captureLinearSignal).value().finalPipelines;
}

void CaptureSet::prepareFrame(const FrameObservation& frame, const CaptureScene& scene) {
    const glm::vec3 eye = scene.eye, front = scene.camera.getFront(), up = scene.camera.getUp();
    if (reference_) {
        ShadowPasses::Frame producers;
        producers.slot = frame.slot;
        producers.index = frame.index;
        producers.width = frame.width;
        producers.height = frame.height;
        producers.constants = scene.constants;
        ReferenceCamera camera;
        std::memcpy(camera.position, glm::value_ptr(eye), 12);
        std::memcpy(camera.direction, glm::value_ptr(front), 12);
        std::memcpy(camera.up, glm::value_ptr(up), 12);
        camera.width = frame.width;
        camera.height = frame.height;
        camera.fovYRadians = scene.camera.getFovY();
        camera.nearPlane = scene.camera.getNear();
        camera.farPlane = 0;
        camera.jitterPixels[0] = frame.jitter[0];
        camera.jitterPixels[1] = frame.jitter[1];
        reference_->prepareFrame(producers, camera, scene.lights, scene.environment, scene.store, directLighting_);
    }
    if (!linear_) return;
    std::string metadata;
    if (options_.reflectionScene == "ao-temporal-wall") {
        const auto* fixture = dynamic_cast<const ReflectionValidation*>(&scene.bench);
        if (!fixture || !fixture->aoTemporalControl()) throw std::logic_error("Missing physical AO control witness");
        nlohmann::json document = {
            {"schema", "phos.f13-ao-temporal.v1"}, {"frame", frame.index}, {"view", frame.view},
            {"signal", options_.captureLinearSignal}, {"width", frame.width}, {"height", frame.height},
            {"fixture_ordinal", fixture->aoTemporalOrdinal()}, {"wall_x", fixture->aoTemporalWallX()}, {"radius", options_.aoRadius},
            {"camera", {{"position", {eye.x, eye.y, eye.z}}, {"front", {front.x, front.y, front.z}}, {"up", {up.x, up.y, up.z}},
                        {"fov_y", scene.camera.getFovY()}}},
            {"plane", {{"z", 0}, {"size", 8}, {"normal", {0, 0, 1}}}}, {"shader_generation", pipelines_.generation()}};
        for (const auto& [key, variable] : std::array<std::pair<const char*, const char*>, 4>{{
                 {"source_sha", "PHOSPHOR_SOURCE_SHA"}, {"binary_sha", "PHOSPHOR_BINARY_SHA"},
                 {"metallib_sha", "PHOSPHOR_METALLIB_SHA"}, {"manifest_sha", "PHOSPHOR_MANIFEST_SHA"}}}) {
            const char* value = std::getenv(variable);
            document["provenance"][key] = value ? nlohmann::json(value) : nlohmann::json(nullptr);
        }
        metadata = document.dump();
    } else if (options_.temporalScript) {
        std::array<float, 16> view{}, projection{};
        std::memcpy(view.data(), scene.constants.view, sizeof(scene.constants.view));
        std::memcpy(projection.data(), glm::value_ptr(scene.unjitteredViewProjection), sizeof(float) * 16);
        const nlohmann::json document = {
            {"schema", "phosphor.dynamic-lighting-capture.v1"}, {"frame", frame.index}, {"view", frame.view},
            {"signal", options_.captureLinearSignal}, {"width", frame.width}, {"height", frame.height},
            {"scene_time", scene.time}, {"camera_cut", frame.cameraCut}, {"scene_epoch", scene.sceneEpoch},
            {"signal_epoch", scene.signalEpoch}, {"shader_generation", pipelines_.generation()},
            {"camera", {{"position", {eye.x, eye.y, eye.z}}, {"view", view}, {"unjittered_view_projection", projection}}}};
        metadata = document.dump();
    }
    linear_->prepareFrame(frame.slot, frame.index, frame.width, frame.height, metadata);
}

u64 CaptureSet::referenceVersion() const { return reference_ ? reference_->version() : 0; }

u64 CaptureSet::linearVersion() const { return linear_ ? linear_->version() : 0; }

bool CaptureSet::linearActive() const { return linear_ && linear_->active(); }

void CaptureSet::addReferenceToGraph(rg::RenderGraph& graph) {
    if (reference_) reference_->addToGraph(graph);
}

void CaptureSet::addLinearToGraph(rg::RenderGraph& graph, rg::TextureRef source) {
    linear_->addToGraph(graph, source);
}

void CaptureSet::addPngToGraph(rg::RenderGraph& graph, rg::TextureRef color, u32 width, u32 height) {
    using namespace rg;
    pngSourceRef_ = color;
    // prepare() drops the pixels, so a single capture keeps its buffer until finish() writes it.
    if (!pngTaken_ || !options_.captureSequence.empty()) png_->prepare(width, height);
    pngReadbackRef_ = graph.importBuffer("Capture readback", {png_->readbackSize()}, ImportOutput);
    graph.addPass(
        "Frame capture", PassType::Blit,
        [&](PassBuilder& b) {
            b.read(pngSourceRef_, Usage::CopySrc, StageBlit);
            b.write(pngReadbackRef_, Usage::CopyDst, StageBlit);
            b.setSideEffect();
        },
        [this](PassContext& ctx) {
            // Always copy when capture instrumentation is enabled: an empty encoder may be dropped by Metal and invalidate
            // timestamps.
            png_->encode(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),
                         static_cast<MTL::Texture*>(ctx.texture(pngSourceRef_)), pngDue_ || !options_.captureSequence.empty());
        });
}

void CaptureSet::bind(MetalGraphExecutor& executor) {
    if (png_) executor.bindBuffer(pngReadbackRef_, png_->readback());
    if (reference_) reference_->bindFrame(executor);
    if (linear_) linear_->bindFrame(executor);
}

bool CaptureSet::submitted(const FrameObservation& frame) {
    if (pngDue_) pngTaken_ = true;
    bool written = true;
    const u64 captureFrame = frame.presented / options_.settledReference;
    const bool referenceEnd = (frame.presented + 1) % options_.settledReference == 0;
    if (png_ && !options_.captureSequence.empty() && referenceEnd && captureFrame % options_.captureEvery == 0)
        written = writeSequenceFrame(frame, captureFrame);
    if (trace_) trace_->endFrame();
    return written;
}

bool CaptureSet::writeSequenceFrame(const FrameObservation& frame, u64 captureFrame) {
    context_.waitIdle();
    char name[64];
    std::snprintf(name, sizeof(name), "frame-%06llu.png", static_cast<unsigned long long>(captureFrame));
    std::filesystem::path path = std::filesystem::path(options_.captureSequence) / name;
    const bool image = png_->writePng(path.string());
    path.replace_extension(".json");
    std::ostringstream metadata;
    metadata << "{\"frame\":" << captureFrame << ",\"submitted_frame\":" << frame.presented
             << ",\"reference_samples\":" << options_.settledReference << ",\"view\":" << frame.view
             << ",\"camera_cut\":" << (frame.cameraCut ? "true" : "false")
             << ",\"history_reset\":" << (frame.historyValid ? "false" : "true")
             << ",\"input_width\":" << frame.width << ",\"input_height\":" << frame.height << ",\"jitter\":["
             << frame.jitter[0] << "," << frame.jitter[1] << "]}\n";
    if (writeFile(path.string(), metadata.str())) return image;
    LOG_ERROR("Failed to write %s", path.string().c_str());
    return false;
}

void CaptureSet::slotCompleted(u32 slot) {
    if (reference_) reference_->consume(slot);
    if (linear_) linear_->consume(slot);
}

bool CaptureSet::requestGpuCapture(const char* reason) {
    if (!trace_) return false;
    trace_->request(reason);
    return true;
}

void CaptureSet::beginGpuFrame(u32 presented, u64 index) {
    if (!trace_) return;
    if (options_.gpuCaptureFrame && presented == *options_.gpuCaptureFrame) trace_->request("frame");
    trace_->beginFrame(index);
}

void CaptureSet::gpuFrameTime(u64 frame, float ms) {
    if (!trace_ || !(options_.gpuCaptureOverMs > 0.0f) || !(ms > options_.gpuCaptureOverMs) || !trace_->available()) return;
    // The slow frame is 3 frames old: the capture takes the next frame.
    LOG_INFO("GPU capture: frame %llu took %.3f ms of GPU (> %.3f): capturing the next frame",
             static_cast<unsigned long long>(frame), static_cast<double>(ms), static_cast<double>(options_.gpuCaptureOverMs));
    trace_->request("over");
}

bool CaptureSet::finish() {
    if (png_ && !pngTaken_) {
        LOG_ERROR("No frame captured");
        return false;
    }
    return options_.capturePath.empty() || png_->writePng(options_.capturePath);
}

bool CaptureSet::checkHotReload(u32 reloads) const {
    // The probe forward pass writes opaque magenta; with --no-ui the frame must
    // hold exactly two colours: the clear colour and magenta.  Any pixel of
    // another colour was drawn by a pipeline that was not swapped.
    if (!png_ || !pngTaken_ || !png_->pixels()) {
        std::printf("HOT-RELOAD FAIL: needs --capture\n");
        return false;
    }
    const u8* p = png_->pixels();
    const size_t count = static_cast<size_t>(png_->width()) * png_->height();
    const u32 magenta = 0xFFFF00FFu; // BGRA bytes FF 00 FF FF read as little-endian u32
    u64 probe = 0;
    u32 others[4] = {};
    u32 otherCount = 0;
    u64 otherPixels = 0;
    for (size_t i = 0; i < count; ++i) {
        u32 c = 0;
        std::memcpy(&c, p + i * 4, 4);
        c |= 0xFF000000u;
        if (c == magenta) {
            ++probe;
            continue;
        }
        ++otherPixels;
        bool known = false;
        for (u32 k = 0; k < otherCount; ++k) known |= others[k] == c;
        if (!known && otherCount < 4) others[otherCount++] = c;
        if (!known && otherCount == 4) otherCount = 4; // saturated: > 1 anyway
    }
    const bool pass = reloads == 1 && probe > 0 && otherCount <= 1;
    std::printf("HOT-RELOAD reloads %u | probe pixels %llu | other pixels %llu in %u%s colours | %s\n", reloads,
                static_cast<unsigned long long>(probe), static_cast<unsigned long long>(otherPixels), otherCount,
                otherCount == 4 ? "+" : "", pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return pass;
}

} // namespace phosphor
