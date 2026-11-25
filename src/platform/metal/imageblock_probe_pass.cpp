#include "platform/metal/imageblock_probe_pass.h"
#include "core/log.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/pipeline_cache.h"
#include "renderer/f16_names.h"
#include "renderer/oit_layout.h"
#include "rendergraph/pass_context.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace phosphor {

namespace {

constexpr u32 kColourBytes = 8; // RGBA16Float, bytes per pixel and per sample (OIT_ACCUMULATION_BYTES)
static_assert(kColourBytes == OIT_ACCUMULATION_BYTES, "the probe colour is the OIT accumulation format");

pipe::PipelineDesc fillDesc(u32 sampleLength) {
    pipe::PipelineDesc d;
    d.kind         = pipe::PipelineKind::Tile;
    d.label        = "Imageblock probe fill";
    d.functions[0] = "imageblock_probe_fill";
    d.output(0, rg::Format::RGBA16Float);
    d.imageblockSampleLength = sampleLength;
    return d;
}

pipe::PipelineDesc foldDesc(u32 sampleLength) {
    pipe::PipelineDesc d;
    d.kind         = pipe::PipelineKind::Render;
    d.label        = "Imageblock probe fold";
    d.functions    = {"imageblock_probe_vs", "imageblock_probe_fold", ""};
    d.output(0, rg::Format::RGBA16Float);
    d.imageblockSampleLength = sampleLength;
    return d;
}

float halfToFloat(u16 bits) {
    const u32 sign     = static_cast<u32>(bits >> 15) & 1u;
    const u32 exponent = static_cast<u32>(bits >> 10) & 31u;
    const u32 mantissa = static_cast<u32>(bits) & 1023u;
    float value = 0.0f;
    if (exponent == 0u) {
        value = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exponent == 31u) {
        value = mantissa != 0u ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        value = std::ldexp(static_cast<float>(mantissa | 1024u), static_cast<int>(exponent) - 25);
    }
    return sign != 0u ? -value : value;
}

} // namespace

ImageblockProbePass::ImageblockProbePass(MetalContext& context, PipelineCache& pipelines, u32 explicitBytes)
    : context_(context), pipelines_(pipelines), explicitBytes_(explicitBytes) {
    fill_ = pipelines_.request(fillDesc(declaredSampleLength()));
    fold_ = pipelines_.request(foldDesc(declaredSampleLength()));

    MTL4::ArgumentTableDescriptor* d = MTL4::ArgumentTableDescriptor::alloc()->init();
    d->setMaxBufferBindCount(1);
    d->setLabel(NS::String::string("Imageblock probe arguments", NS::UTF8StringEncoding));
    NS::Error* error = nullptr;
    args_ = context_.device()->newArgumentTable(d, &error);
    d->release();
    if (!args_) throw std::runtime_error("Failed to create the imageblock probe argument table");
}

ImageblockProbePass::~ImageblockProbePass() {
    context_.waitIdle();
    args_->release();
    context_.memory().release(readback_, MemoryCategory::Other);
}

rg::TextureRef ImageblockProbePass::declare(rg::RenderGraph& graph, u32 explicitBytes, u32 width, u32 height, rg::ExecuteFn execute) {
    rg::TextureRef colour;
    graph.addPass(
        std::string(f16::pass::kImageblockProbe), rg::PassType::Raster,
        [&, explicitBytes, width, height](rg::PassBuilder& b) {
            b.setTileSize(OIT_TILE_WIDTH, OIT_TILE_HEIGHT);
            b.setStandalone();
            b.setExplicitImageblock(explicitBytes);
            colour = b.createTexture("Imageblock probe colour", {rg::Format::RGBA16Float, width, height});
            rg::ClearValue clear;
            clear.color[0] = clear.color[1] = clear.color[2] = clear.color[3] = -1.0f; // an unwritten pixel is never the pattern
            colour = b.writeColor(colour, 0, rg::LoadIntent::Clear, clear);
            b.setSideEffect();
            b.setProfileShaders("imageblock_probe_fill,imageblock_probe_vs,imageblock_probe_fold");
        },
        std::move(execute));
    return colour;
}

bool ImageblockProbePass::ready() const {
    return fill_ != pipe::INVALID_PIPELINE && fold_ != pipe::INVALID_PIPELINE && pipelines_.isFinal(fill_) &&
           pipelines_.isFinal(fold_);
}

void ImageblockProbePass::addToGraph(rg::RenderGraph& graph, u32 width, u32 height) {
    if (!ready()) return; // R20: never a pass without both final pipelines
    if (!readback_ || width != width_ || height != height_) {
        context_.memory().release(readback_, MemoryCategory::Other);
        width_    = width;
        height_   = height;
        readback_ = context_.memory().newBuffer(static_cast<u64>(width) * height * kColourBytes, MTL::ResourceStorageModeShared,
                                                MemoryCategory::Other, "Imageblock probe readback");
    }
    const rg::TextureRef colour = declare(graph, explicitBytes_, width, height, [this](rg::PassContext& ctx) {
        auto* enc = static_cast<MTL4::RenderCommandEncoder*>(ctx.encoder());
        enc->setArgumentTable(args_, MTL::RenderStageTile | MTL::RenderStageVertex | MTL::RenderStageFragment);
        enc->setRenderPipelineState(pipelines_.render(fill_));
        enc->dispatchThreadsPerTile(MTL::Size::Make(OIT_TILE_WIDTH, OIT_TILE_HEIGHT, 1));
        enc->setRenderPipelineState(pipelines_.render(fold_));
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
    });
    // The copy target is outside the graph (the probe owns the shared buffer, as FrameCapture::encode copies into its own pointer):
    // the pass declares only the read of the colour and a side effect, so it is never culled and the graph orders it after the probe.
    graph.addPass(
        "Imageblock probe readback", rg::PassType::Blit,
        [&](rg::PassBuilder& b) {
            b.read(colour, rg::Usage::CopySrc, rg::StageBlit);
            b.setSideEffect();
        },
        [this, colour](rg::PassContext& ctx) {
            auto* enc = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
            const u64 rowBytes = static_cast<u64>(width_) * kColourBytes;
            enc->copyFromTexture(static_cast<MTL::Texture*>(ctx.texture(colour)), 0, 0, MTL::Origin::Make(0, 0, 0),
                                 MTL::Size::Make(width_, height_, 1), readback_, 0, rowBytes, rowBytes * height_);
            ++encodedFrames_;
        });
}

ImageblockProbePass::Result ImageblockProbePass::verify() const {
    Result r;
    r.explicitBytes         = explicitBytes_;
    r.declaredSampleLength  = declaredSampleLength();
    r.encodedFrames         = encodedFrames_;
    if (encodedFrames_ == 0 || !readback_) return r; // the pass was never present: FAIL
    const auto* pixels = static_cast<const u16*>(readback_->contents());
    r.pixels = static_cast<u64>(width_) * height_;
    for (u32 y = 0; y < height_; ++y) {
        for (u32 x = 0; x < width_; ++x) {
            const u32 lx = x % OIT_TILE_WIDTH;
            const u32 ly = y % OIT_TILE_HEIGHT;
            const float expected[4] = {static_cast<float>(4u * lx + 6u), static_cast<float>(4u * ly + 6u),
                                       static_cast<float>(4u * (lx + ly) + 6u), 10.0f};
            const u16* texel = pixels + (static_cast<u64>(y) * width_ + x) * 4u;
            bool ok = true;
            for (u32 c = 0; c < 4u; ++c) ok = ok && halfToFloat(texel[c]) == expected[c];
            if (ok) continue;
            if (r.mismatches++ == 0) {
                r.firstMismatch = "pixel " + std::to_string(x) + "," + std::to_string(y) + " got " +
                                  std::to_string(halfToFloat(texel[0])) + "," + std::to_string(halfToFloat(texel[1])) + "," +
                                  std::to_string(halfToFloat(texel[2])) + "," + std::to_string(halfToFloat(texel[3])) + " expected " +
                                  std::to_string(expected[0]) + "," + std::to_string(expected[1]) + "," +
                                  std::to_string(expected[2]) + "," + std::to_string(expected[3]);
            }
        }
    }
    r.pass = r.mismatches == 0 && r.pixels > 0;
    return r;
}

} // namespace phosphor
