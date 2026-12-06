#include "platform/metal/linear_capture.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/metal_graph_executor.h"
#include "renderer/capture_slot_rules.h"
#include "renderer/offline_reference.h"
#include "renderer/opaque_pyramid_rules.h"
#include "rendergraph/pass_context.h"
#include "core/log.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <json.hpp>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace phosphor {
namespace {
MTL4::ArgumentTable* captureTable(MetalContext& context) {
    auto* descriptor = MTL4::ArgumentTableDescriptor::alloc()->init();
    descriptor->setMaxBufferBindCount(2);
    descriptor->setMaxTextureBindCount(1);
    NS::Error* error = nullptr;
    auto* table = context.device()->newArgumentTable(descriptor, &error);
    descriptor->release();
    if (!table) throw std::runtime_error("Linear capture argument table allocation failed");
    return table;
}
void writeCapture(const std::filesystem::path& path, u32 width, u32 height, std::span<const float> rgb, u64 index) {
    std::error_code errorCode;
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, errorCode);
        if (errorCode) throw std::runtime_error("Cannot create linear capture directory: " + errorCode.message());
    }
    // Do not present a partially written float image as a complete reference.
    const std::filesystem::path staging(path.string() + ".partial");
    std::string error;
    if (!writeLinearPfm(staging, width, height, rgb, error))
        throw std::runtime_error("Linear capture failed for " + path.string() + ": " + error);
    std::filesystem::rename(staging, path, errorCode);
    if (errorCode) throw std::runtime_error("Cannot publish linear capture " + path.string() + ": " + errorCode.message());
    LOG_INFO("Linear HDR capture %ux%u frame %llu: %s", width, height,
             static_cast<unsigned long long>(index), path.string().c_str());
}
}

LinearCapture::LinearCapture(MetalContext& context, PipelineCache& pipelines, Config config)
    : context_(context), pipelines_(pipelines), config_(std::move(config)) {
    if (!config_.every) throw std::invalid_argument("Linear capture sequence interval must be positive");
    if (config_.frame == std::numeric_limits<u64>::max())
        throw std::invalid_argument("Linear capture frame cannot overflow the completion timeline");
    if (config_.path.empty() && config_.sequence.empty()) return;
    pipe::PipelineDesc descriptor;
    descriptor.kind = pipe::PipelineKind::Compute;
    descriptor.label = "Linear pre-exposure HDR float32 readback";
    descriptor.functions = {"capture_linear_hdr", "", ""};
    if (config_.levelSource) {
        descriptor.label = "Linear pyramid level float32 readback";
        descriptor.functions = {"capture_linear_hdr_level", "", ""};
    }
    pipeline_ = pipelines_.request(descriptor);
    try {
        for (auto& slot : slots_) slot.table = captureTable(context_);
    } catch (...) {
        for (auto& slot : slots_) if (slot.table) slot.table->release();
        throw;
    }
}
LinearCapture::~LinearCapture() {
    // Argument tables are per slot and cannot retire while a recorded GPU
    // reader still names them. GPU buffers retain GpuMemory's deferred release.
    context_.waitIdle();
    for (auto& slot : slots_) {
        if (slot.table) slot.table->release();
        context_.memory().release(slot.readback, MemoryCategory::Other);
    }
}
void LinearCapture::growSlot(Slot& slot, u64 pixels) {
    if (pixels > std::numeric_limits<size_t>::max() / (4 * sizeof(float)) || pixels > std::numeric_limits<u32>::max())
        throw std::overflow_error("Linear capture buffer size overflow");
    if (pixels <= slot.capacityPixels) return;
    // Only this drained slot grows. Other slots may still own immutable
    // pending frame tags/readbacks; retain their buffers until consumed.
    auto* buffer = context_.memory().newBuffer(pixels * 4 * sizeof(float), MTL::ResourceStorageModeShared,
                                               MemoryCategory::Other, "Linear HDR RGBA32Float readback");
    if (!buffer) throw std::runtime_error("Linear capture readback allocation failed");
    context_.memory().release(slot.readback, MemoryCategory::Other);
    slot.readback = buffer;
    slot.capacityPixels = pixels;
}
void LinearCapture::reserve(u32 width, u32 height) {
    if (config_.path.empty() && config_.sequence.empty()) return;
    if (!width || !height) return;
    if (config_.levelSource) {
        // A level the chain lacks is refused at the capture frame (ticket 03's run-time refusal), never here.
        if (config_.level >= opaquePyramidLevels(width, height)) return;
        const OpaquePyramidExtent levelExtent = opaquePyramidCaptureExtent(config_.level, width, height);
        width = levelExtent.width;
        height = levelExtent.height;
    }
    // Frame f records in slot f % N (MetalContext::beginFrame): only the slots of the capture's frames get a buffer.
    const bool singleOpen = !config_.path.empty() && !singleWritten_;
    const u32 n = static_cast<u32>(slots_.size());
    for (u32 index = 0; index < n; ++index) {
        const bool used = (singleOpen && captureWindowUsesSlot(index, n, config_.frame, config_.accumulate)) ||
                          (!config_.sequence.empty() && captureSequenceUsesSlot(index, n, config_.every));
        if (used && !slots_[index].pending) growSlot(slots_[index], u64(width) * height);
    }
}
void LinearCapture::prepareFrame(u32 index, u64 frameIndex, u32 width, u32 height,const std::string& metadata) {
    auto& slot = slots_.at(index);
    if (slot.pending) throw std::logic_error("Consume completed linear capture before reusing its frame slot");
    if (frameIndex == std::numeric_limits<u64>::max()) throw std::overflow_error("Linear capture completion overflow");
    // accumulate N: the N frames ending at config_.frame (frames count from 0; the options validate N <= frame + 1).
    const bool inWindow = config_.accumulate > 0 ? (frameIndex <= config_.frame && frameIndex + config_.accumulate > config_.frame)
                                                 : frameIndex == config_.frame;
    const bool single = !config_.path.empty() && !singleWritten_ && inWindow;
    const bool sequence = !config_.sequence.empty() && frameIndex % config_.every == 0;
    const bool enabled = single || sequence;
    if (enabled && (!width || !height)) throw std::invalid_argument("Linear capture source extent is empty");
    if (config_.levelSource && enabled) {
        // F16 ticket 23: the caller passes the level-0 extent; the capture is sized at the level (a missing level throws).
        const OpaquePyramidExtent levelExtent = opaquePyramidCaptureExtent(config_.level, width, height);
        width = levelExtent.width;
        height = levelExtent.height;
    }
    if (active_ != enabled || (enabled && (currentWidth_ != width || currentHeight_ != height))) ++version_;
    active_ = enabled;
    prepared_ = true;
    currentSlot_ = index;
    currentWidth_ = width;
    currentHeight_ = height;
    const auto grow = [&](u64 pixels) { growSlot(slot, pixels); };
    if (!active_) {
        // Battery attempt 4 (F16.46, rule O7): a single capture inside the measured frames allocated its readback there (every late rig
        // and O7 command capturing at frame 127 / 119 reported one GPU allocation).  The slots the capture window will use (frame f
        // records in slot f % N, MetalContext::beginFrame) grow to the source extent on the frames before the window, so the capture
        // frames find their buffers; a later extent change still grows at the capture.
        const u64 windowStart = captureWindowStart(config_.frame, config_.accumulate);
        const bool windowSlot = captureWindowUsesSlot(index, static_cast<u32>(slots_.size()), config_.frame, config_.accumulate);
        if (!config_.path.empty() && !singleWritten_ && frameIndex < windowStart && windowSlot && width && height) {
            u32 aheadWidth = width, aheadHeight = height;
            if (config_.levelSource) {
                // A level the chain lacks is refused at the capture frame (ticket 03's run-time refusal), never ahead of it.
                if (config_.level >= opaquePyramidLevels(width, height)) return;
                const OpaquePyramidExtent levelExtent = opaquePyramidCaptureExtent(config_.level, width, height);
                aheadWidth = levelExtent.width;
                aheadHeight = levelExtent.height;
            }
            grow(u64(aheadWidth) * aheadHeight);
        }
        return;
    }
    grow(u64(width) * height);
    slot.index = frameIndex;
    slot.metadata=metadata;
    slot.width = width;
    slot.height = height;
    slot.single = single;
    slot.sequence = sequence;
    if (config_.levelSource) {
        // F16 ticket 23: four scalar u32 words consumed by constant uint4 at shader slot0 of capture_linear_hdr_level.
        const std::array<u32, 4> extentLevel{width, height, config_.level, 0};
        auto levelUpload = context_.frameUploads().allocate(sizeof(extentLevel));
        std::memcpy(levelUpload.cpu, extentLevel.data(), sizeof(extentLevel));
        extentAddress_ = levelUpload.gpu;
        return;
    }
    // Exactly two scalar u32 words consumed by constant uint2 at shader slot0.
    const std::array<u32, 2> extent{width, height};
    auto upload = context_.frameUploads().allocate(sizeof(extent));
    std::memcpy(upload.cpu, extent.data(), sizeof(extent));
    extentAddress_ = upload.gpu;
}
void LinearCapture::addToGraph(rg::RenderGraph& graph, rg::TextureRef linearHdr) {
    if (!prepared_) throw std::logic_error("Prepare linear capture before declaring its graph pass");
    readbackRef_ = {};
    if (!active_) return;
    if (!linearHdr.valid()) throw std::invalid_argument("Linear capture has no pre-exposure HDR source");
    readbackRef_ = graph.importBuffer("Completed linear HDR readback", {u64(currentWidth_) * currentHeight_ * 4 * sizeof(float)},
                                      rg::ImportPerFrame | rg::ImportOutput);
    graph.addPass("Linear pre-exposure HDR capture", rg::PassType::Compute,
        [&](rg::PassBuilder& builder) {
            builder.read(linearHdr, rg::Usage::ShaderRead, rg::StageDispatch);
            readbackRef_ = builder.write(readbackRef_, rg::Usage::ShaderWrite, rg::StageDispatch);
            builder.setProfileShaders("capture_linear_hdr");
            if (config_.levelSource) builder.setProfileShaders("capture_linear_hdr_level");
        },
        [this, linearHdr](rg::PassContext& context) {
            auto& slot = slots_[currentSlot_];
            if (!active_ || slot.pending) throw std::logic_error("Linear capture encoding slot is not reusable");
            auto* source = static_cast<MTL::Texture*>(context.texture(linearHdr));
            if (config_.levelSource && source &&
                (config_.level >= source->mipmapLevelCount() || std::max<NS::UInteger>(source->width() >> config_.level, 1) < slot.width ||
                 std::max<NS::UInteger>(source->height() >> config_.level, 1) < slot.height))
                throw std::invalid_argument("Linear capture level " + std::to_string(config_.level) + " of the source does not cover the " +
                                            std::to_string(slot.width) + "x" + std::to_string(slot.height) + " capture");
            if (!source || source->width() < slot.width || source->height() < slot.height ||
                (source->pixelFormat() != MTL::PixelFormatRGBA16Float && source->pixelFormat() != MTL::PixelFormatRGBA32Float &&
                 !(config_.scalar && (source->pixelFormat() == MTL::PixelFormatR16Float || source->pixelFormat() == MTL::PixelFormatR32Float || source->pixelFormat() == MTL::PixelFormatR8Unorm))))
                throw std::invalid_argument("Linear capture format does not match the declared RGB/scalar source");
            auto* pipeline = pipelines_.compute(pipeline_);
            if (!pipeline) throw std::runtime_error("Linear capture pipeline is not ready");
            slot.table->setAddress(extentAddress_, 0);
            slot.table->setAddress(slot.readback->gpuAddress(), 1);
            slot.table->setTexture(source->gpuResourceID(), 0);
            auto* encoder = static_cast<MTL4::ComputeCommandEncoder*>(context.encoder());
            encoder->setComputePipelineState(pipeline);
            encoder->setArgumentTable(slot.table);
            encoder->dispatchThreads(MTL::Size::Make(slot.width, slot.height, 1), MTL::Size::Make(8, 8, 1));
            slot.pending = true; // identifies scheduled work, NOT GPU completion
        });
}
void LinearCapture::bindFrame(MetalGraphExecutor& executor) {
    if (active_) {
        if (!readbackRef_.valid()) throw std::logic_error("Linear capture graph output is missing");
        executor.bindBuffer(readbackRef_, slots_[currentSlot_].readback);
    }
}
bool LinearCapture::consume(u32 index) {
    auto& slot = slots_.at(index);
    if (!slot.pending) return false;
    if (context_.frameEvent()->signaledValue() < slot.index + 1)
        throw std::logic_error("Linear capture consumed before its GPU frame completed");
    const size_t pixels = size_t(slot.width) * slot.height;
    const auto* rgba = static_cast<const float*>(slot.readback->contents());
    if (!rgba) throw std::runtime_error("Linear capture shared buffer has no CPU contents");
    slot.rgb.resize(pixels * 3);
    for (size_t pixel = 0; pixel < pixels; ++pixel)
        for (u32 channel = 0; channel < 3; ++channel) slot.rgb[pixel * 3 + channel] = rgba[pixel * 4 + (config_.scalar ? 0 : channel)];
    const auto publishMetadata=[&](const std::filesystem::path& capturePath){
        if(slot.metadata.empty())return;
        auto document=nlohmann::json::parse(slot.metadata);
        if(config_.completedMetadata)document["history"]=nlohmann::json::parse(config_.completedMetadata(index));
        const auto sidecar=capturePath.parent_path()/(capturePath.stem().string()+".json");
        if(std::filesystem::exists(sidecar))throw std::runtime_error("Refuse completed capture metadata overwrite");
        std::ofstream file(sidecar);file<<document.dump(2)<<'\n';if(!file)throw std::runtime_error("Cannot publish completed capture metadata");
    };
    bool singleDone = slot.single;
    if (slot.single && config_.accumulate > 0) {
        // Frames are consumed in submission order (the slot ring); a gap or a size change would corrupt the mean.
        if (accumulated_ > 0 && (slot.index != lastAccumulated_ + 1 || sum_.size() != slot.rgb.size()))
            throw std::logic_error("Linear capture accumulation saw a frame gap or an extent change");
        if (accumulated_ == 0) sum_.assign(slot.rgb.size(), 0.0);
        for (size_t k = 0; k < slot.rgb.size(); ++k) sum_[k] += double(slot.rgb[k]);
        ++accumulated_;
        lastAccumulated_ = slot.index;
        singleDone = slot.index == config_.frame;
        if (singleDone) {
            if (accumulated_ != config_.accumulate) throw std::logic_error("Linear capture accumulation missed frames of its window");
            for (size_t k = 0; k < slot.rgb.size(); ++k) slot.rgb[k] = float(sum_[k] / double(accumulated_));
            sum_.clear();
            LOG_INFO("Linear HDR capture accumulated %llu frames ending at frame %llu", static_cast<unsigned long long>(accumulated_),
                     static_cast<unsigned long long>(slot.index));
        }
    }
    if (slot.single && singleDone){writeCapture(config_.path, slot.width, slot.height, slot.rgb, slot.index);publishMetadata(config_.path);}
    if (slot.sequence) {
        std::ostringstream name;
        name << "frame-" << std::setfill('0') << std::setw(6) << slot.index << ".pfm";
        const auto capturePath=std::filesystem::path(config_.sequence)/name.str();
        writeCapture(capturePath, slot.width, slot.height, slot.rgb, slot.index);
        publishMetadata(capturePath);
    }
    if (slot.single && singleDone) singleWritten_ = true;
    slot.pending = false;
    return true;
}
} // namespace phosphor
