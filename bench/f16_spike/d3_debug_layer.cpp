// F16-D3: Metal API validation layer in abort mode.  The spike performs ONE deliberate API misuse that the validation
// layer reports and that needs no GPU work, only when F16_D3_MISUSE is set; the runner script d3_debug_layer.sh runs it
// under MTL_DEBUG_LAYER=1 with MTL_DEBUG_LAYER_ERROR_MODE=assert / nslog and without misuse (.scratch/f16/b0-spec.md §8).
// A MEASUREMENT TOOL, not engine code.
//
//   F16_D3_MISUSE unset or 0 : the same calls with valid arguments (64 threads per threadgroup) -> passes.
//   F16_D3_MISUSE=1          : dispatchThreads with threadsPerThreadgroup = 4096, above the pipeline's
//                              maxTotalThreadsPerThreadgroup (<= 1024).  The command buffer is only ENCODED and ended, never
//                              committed: nothing reaches the GPU timeline.
//   F16_D3_MISUSE=texture    : alternative misuse for the same question: a texture descriptor with width 0 passed to
//                              Device::newTexture (also no GPU work).
// The spike's own negative control: in a run without misuse the encoded dispatch is valid (the requested group size is
// within the pipeline limit) and the misuse variant is clearly marked in the log; the abort / message verdict is
// the script's (the process is killed by the layer in assert mode, so the spike can report nothing there).

#include "f16_common.h"

#include <cstdlib>
#include <cstring>

namespace soc {
namespace {

void benchDebugLayer(Context& ctx, Report& rep) {
    const char* env       = std::getenv("F16_D3_MISUSE");
    const std::string mode = env ? env : "";
    const bool misuseThreads = mode == "1";
    const bool misuseTexture = mode == "texture";
    const bool misuse        = misuseThreads || misuseTexture;
    const char* layer        = std::getenv("MTL_DEBUG_LAYER");
    const char* errMode      = std::getenv("MTL_DEBUG_LAYER_ERROR_MODE");
    ctx.log("F16-D3 start: MTL_DEBUG_LAYER=%s MTL_DEBUG_LAYER_ERROR_MODE=%s F16_D3_MISUSE=%s (%s)", layer ? layer : "(unset)",
            errMode ? errMode : "(unset)", env ? env : "(unset)", misuse ? "MISUSE requested" : "valid calls only");

    MTL::Library* lib = f16::f16Library(ctx, "d3_debug_layer.metal");
    MTL::ComputePipelineState* pso = ctx.compute(lib, "d3_nop");
    const u32 maxThreads = static_cast<u32>(pso->maxTotalThreadsPerThreadgroup());
    ctx.log("F16-D3 pipeline maxTotalThreadsPerThreadgroup = %u", maxThreads);

    MTL::Buffer* out = ctx.buffer(4096 * 4);
    if (misuseTexture) {
        MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA8Unorm, 16, 16, false);
        td->setWidth(0);
        ctx.log("F16-D3 MISUSE: newTexture with width 0 (next line is the abort in assert mode)");
        MTL::Texture* t = ctx.device()->newTexture(td);
        td->release();
        ctx.log("F16-D3 MISUSE survived: newTexture returned %s", t ? "a texture" : "nullptr");
        if (t) t->release();
    } else {
        const u32 group = misuseThreads ? 4096u : 64u;
        MTL4::CommandAllocator* alloc = ctx.newAllocator();
        MTL4::CommandBuffer* cmd      = ctx.newCommandBuffer();
        cmd->beginCommandBuffer(alloc);
        MTL4::ComputeCommandEncoder* e = cmd->computeCommandEncoder();
        ctx.table()->setAddress(out->gpuAddress(), 0);
        e->setComputePipelineState(pso);
        e->setArgumentTable(ctx.table());
        if (misuseThreads) ctx.log("F16-D3 MISUSE: dispatchThreads with threadsPerThreadgroup %u > %u (next line is the abort in assert mode)", group, maxThreads);
        e->dispatchThreads(MTL::Size::Make(group, 1, 1), MTL::Size::Make(group, 1, 1));
        if (misuseThreads) ctx.log("F16-D3 MISUSE survived: dispatchThreads returned");
        e->endEncoding();
        cmd->endCommandBuffer(); // never committed
    }
    if (misuse) {
        rep.negative(true, "misuse requested: the verdict (abort / logged message / .ips) belongs to d3_debug_layer.sh");
        rep.status(Status::Partial, "deliberate misuse survived: the layer did not abort (expected only in nslog mode); see the log");
    } else {
        rep.negative(maxThreads >= 64, "no misuse: valid group size 64 <= maxTotalThreadsPerThreadgroup " + std::to_string(maxThreads));
    }
    rep.note("misuse modes: F16_D3_MISUSE=1 (threadgroup size above the pipeline limit, encode only), =texture (width-0 texture); "
             "run through d3_debug_layer.sh");
}

} // namespace

SOC_BENCH("F16-D3", "debug_layer", "API validation layer error mode: one deliberate misuse without GPU work", benchDebugLayer);

} // namespace soc
