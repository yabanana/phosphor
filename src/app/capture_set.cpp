#include "app/capture_set.h"

#include "core/capture_signals.h"
#include "renderer/material_class_export.h"
#include "renderer/render_view.h"
#include "core/log.h"
#include "core/write_file.h"
#include "options/launch_options.h"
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
    : context_(context), pipelines_(pipelines), options_(options), directLighting_(directLighting),
      manifestPending_(!options.exportClassManifest.empty()) {
    if (options.gpuCapture) trace_ = std::make_unique<GpuCapture>(context, options.gpuCaptureDir, options.gpuCaptureMax);
    if (!options.exportReference.empty())
        reference_ = std::make_unique<ReferenceSnapshot>(context, renderer, options.exportReference, options.exportReferenceFrame, rt);
    if (!options.captureSequence.empty()) std::filesystem::create_directories(options.captureSequence);
    if (!options.capturePath.empty() || !options.captureSequence.empty()) png_ = std::make_unique<FrameCapture>(context);
    if (options.captureLinear.empty() && options.captureLinearSequence.empty()) return;

    const CaptureSignal& signal = CAPTURE_SIGNALS[options.captureLinearSignal];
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
        config.completedMetadata = [reflections](u32 slot) { return reflections->completedSignalCheckpoint(slot, DENOISE_SIGNAL_AO); };
    } else if (options.debugLighting && options.temporalScript && options.lightingDenoise != LightingDenoiseMode::Off) {
        config.completedMetadata = [reflections](u32 slot) {
            nlohmann::json signals = nlohmann::json::object();
            for (const u32 signal : {DENOISE_SIGNAL_DI, DENOISE_SIGNAL_GI, DENOISE_SIGNAL_SPECULAR, DENOISE_SIGNAL_AO})
                if (const auto checkpoint = reflections->completedSignalCheckpoint(slot, signal); !checkpoint.empty())
                    signals[std::to_string(signal)] = nlohmann::json::parse(checkpoint);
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

bool CaptureSet::schedule(u32 presented, const TestBench& bench, const SceneStore& store) {
    // The last frame of a run (or the first frame when interactive).
    const bool lastFrame = !options_.benchmark() || presented + 1 == options_.warmup + options_.frames;
    pngDue_ = png_ && lastFrame && !pngTaken_;

    if (!manifestPending_ || !store.instanceCount()) return true;
    manifestPending_ = false; // One attempt per run, even across a bench switch or a failed write.
    const char* name = bench.getName();
    matclass::Manifest manifest;
    manifest.source = std::string("phosphor --export-class-manifest (") + name + ")";
    manifest.scenes.push_back(matclass::entryFromStore(std::string("app:") + name, "app", store));
    const auto& path = options_.exportClassManifest;
    if (!writeFile(path, matclass::serialize(manifest))) {
        LOG_ERROR("Failed to write %s", path.c_str());
        return false;
    }
    LOG_INFO("Class manifest written to %s (%zu material classes)", path.c_str(), manifest.scenes[0].classes.size());
    return true;
}

bool CaptureSet::linearNeedsFinalPipelines() const {
    return linear_ && CAPTURE_SIGNALS[options_.captureLinearSignal].finalPipelines;
}

void CaptureSet::prepareFrame(const RenderView& frame, const CaptureScene& scene) {
    if (!reference_ && !linear_) return;
    const auto eye = glm::make_vec3(frame.constants.cameraPosition);
    const auto front = scene.camera.getFront(), up = scene.camera.getUp();
    if (reference_) {
        ReferenceCamera camera;
        std::memcpy(camera.position, glm::value_ptr(eye), 12);
        std::memcpy(camera.direction, glm::value_ptr(front), 12);
        std::memcpy(camera.up, glm::value_ptr(up), 12);
        camera.width = frame.width;
        camera.height = frame.height;
        camera.fovYRadians = scene.camera.getFovY();
        camera.nearPlane = frame.nearPlane;
        camera.farPlane = 0;
        camera.jitterPixels[0] = frame.jitterPixels[0];
        camera.jitterPixels[1] = frame.jitterPixels[1];
        reference_->prepareFrame(frame, camera, scene.lights, scene.environment, scene.store, directLighting_);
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
        std::memcpy(view.data(), frame.constants.view, sizeof(frame.constants.view));
        std::memcpy(projection.data(), frame.unjitteredVP, sizeof(float) * 16);
        const nlohmann::json document = {
            {"schema", "phosphor.dynamic-lighting-capture.v1"}, {"frame", frame.index}, {"view", frame.view},
            {"signal", options_.captureLinearSignal}, {"width", frame.width}, {"height", frame.height},
            {"scene_time", scene.time}, {"camera_cut", frame.cut}, {"scene_epoch", frame.scene},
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

bool CaptureSet::submitted(const RenderView& frame) {
    if (pngDue_) pngTaken_ = true;
    bool written = true;
    const u64 captureFrame = frame.presented / options_.settledReference;
    const bool referenceEnd = (frame.presented + 1) % options_.settledReference == 0;
    if (png_ && !options_.captureSequence.empty() && referenceEnd && captureFrame % options_.captureEvery == 0)
        written = writeSequenceFrame(frame, captureFrame);
    if (trace_) trace_->endFrame();
    return written;
}

bool CaptureSet::writeSequenceFrame(const RenderView& frame, u64 captureFrame) {
    context_.waitIdle();
    char name[64];
    std::snprintf(name, sizeof(name), "frame-%06llu.png", static_cast<unsigned long long>(captureFrame));
    std::filesystem::path path = std::filesystem::path(options_.captureSequence) / name;
    const bool image = png_->writePng(path.string());
    path.replace_extension(".json");
    std::ostringstream metadata;
    metadata << "{\"frame\":" << captureFrame << ",\"submitted_frame\":" << frame.presented
             << ",\"reference_samples\":" << options_.settledReference << ",\"view\":" << frame.view
             << ",\"camera_cut\":" << (frame.cut ? "true" : "false")
             << ",\"history_reset\":" << (frame.historyValid ? "false" : "true")
             << ",\"input_width\":" << frame.width << ",\"input_height\":" << frame.height << ",\"jitter\":["
             << frame.jitterPixels[0] << "," << frame.jitterPixels[1] << "]}\n";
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
    bool passed = true;
    if (png_ && !pngTaken_) {
        LOG_ERROR("No frame captured");
        passed = false;
    } else if (!options_.capturePath.empty()) {
        passed = png_->writePng(options_.capturePath);
    }
    if (manifestPending_) {
        LOG_ERROR("--export-class-manifest: no scene instance to export");
        passed = false;
    }
    if (!options_.debugHotReloadPath.empty()) passed &= checkHotReload(pipelines_.stats().reloads);
    return passed;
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
    }
    const bool pass = reloads == 1 && probe > 0 && otherCount <= 1;
    std::printf("HOT-RELOAD reloads %u | probe pixels %llu | other pixels %llu in %u%s colours | %s\n", reloads,
                static_cast<unsigned long long>(probe), static_cast<unsigned long long>(otherPixels), otherCount,
                otherCount == 4 ? "+" : "", pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return pass;
}

} // namespace phosphor
