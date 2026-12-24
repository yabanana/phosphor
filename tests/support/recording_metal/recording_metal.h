#pragma once
// The Metal objects that src/platform/metal/denoise_passes.cpp uses, reduced to what a test can inspect: memory is host memory, so a GPU
// address is a pointer, and an encoder hands every dispatch to the test.  Their directory precedes src/ on the include path of the test.

#include "core/memory/memory_budget.h"
#include "core/types.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_registry.h"
#include "rendergraph/render_graph.h"

#include <array>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace MTL {
using GPUAddress = unsigned long long;
struct Buffer {
    std::vector<unsigned char> bytes;
    [[nodiscard]] GPUAddress gpuAddress() const { return reinterpret_cast<GPUAddress>(bytes.data()); }
    void* contents() { return bytes.data(); }
};
struct Texture {
    [[nodiscard]] GPUAddress gpuResourceID() const { return 0; }
};
struct Size {
    phosphor::u32 width, height, depth;
    static Size Make(phosphor::u32 w, phosphor::u32 h, phosphor::u32 d) { return {w, h, d}; }
};
struct ComputePipelineState {
    std::string kernel;
};
struct SharedEvent {
    phosphor::u64 value = 0;
    [[nodiscard]] phosphor::u64 signaledValue() const { return value; }
};
} // namespace MTL

namespace MTL4 {
struct ArgumentTable {
    std::array<MTL::GPUAddress, 24> buffers{};
    void setAddress(MTL::GPUAddress address, phosphor::u32 index) { buffers.at(index) = address; }
    void setTexture(MTL::GPUAddress, phosphor::u32) {}
    void release() { delete this; }
};
struct ComputeCommandEncoder {
    std::function<void(const std::string& kernel, const ArgumentTable&, MTL::Size groups, MTL::Size group)> run;
    const MTL::ComputePipelineState* state = nullptr;
    const ArgumentTable* table = nullptr;
    void setComputePipelineState(const MTL::ComputePipelineState* s) { state = s; }
    void setArgumentTable(const ArgumentTable* t) { table = t; }
    void dispatchThreadgroups(MTL::Size groups, MTL::Size group) { run(state->kernel, *table, groups, group); }
};
} // namespace MTL4

// test_metal_context.cpp has the real classes in the same program: these need symbols of their own.
#define RECORDING_STAND_IN [[gnu::abi_tag("recording")]]

namespace phosphor {
constexpr u32 METAL_FRAMES_IN_FLIGHT = 3;

struct RECORDING_STAND_IN GpuMemory {
    void release(MTL::Buffer* buffer, MemoryCategory) { delete buffer; }
};
class RECORDING_STAND_IN MetalContext {
  public:
    GpuMemory& memory() { return memory_; }
    MTL::SharedEvent* frameEvent() { return &event; }
    void waitIdle() {}
    MTL::SharedEvent event;
    std::deque<std::vector<unsigned char>> uploads;

  private:
    GpuMemory memory_;
};
class RECORDING_STAND_IN PipelineCache {
  public:
    pipe::PipelineHandle request(const pipe::PipelineDesc& desc) {
        states_.push_back({desc.functions[0]});
        return pipe::PipelineHandle(states_.size() - 1);
    }
    [[nodiscard]] const MTL::ComputePipelineState* compute(pipe::PipelineHandle h) const { return &states_.at(h); }
    [[nodiscard]] bool isFinal(pipe::PipelineHandle) const { return true; }
    [[nodiscard]] bool available(pipe::PipelineHandle) const { return true; }
    [[nodiscard]] bool gateReady(pipe::PipelineHandle) const { return true; }
    [[nodiscard]] bool featureLastFinal() const { return false; }
    void noteFallbackUse(const char*) {}
    void waitReady(pipe::PipelineHandle) {}

  private:
    std::deque<MTL::ComputePipelineState> states_;
};
class MetalGraphExecutor {
  public:
    std::map<u32, MTL::Buffer*> buffers;
    void bindBuffer(rg::BufferRef ref, MTL::Buffer* buffer) { buffers[ref.resource] = buffer; }
};

namespace lighting {
inline pipe::PipelineDesc kernel(const char* name) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Compute;
    d.functions = {name, "", ""};
    return d;
}
inline MTL4::ArgumentTable* table(MetalContext&) { return new MTL4::ArgumentTable; }
inline MTL::Buffer* buffer(MetalContext&, u64 bytes, const char*, bool = false) { return new MTL::Buffer{std::vector<unsigned char>(bytes)}; }
template <class T>
MTL::GPUAddress upload(MetalContext& c, const T& value) {
    auto& bytes = c.uploads.emplace_back(sizeof(T));
    std::memcpy(bytes.data(), &value, sizeof(T));
    return reinterpret_cast<MTL::GPUAddress>(bytes.data());
}
inline void dispatch(MTL4::ComputeCommandEncoder* e, PipelineCache& p, pipe::PipelineHandle h, MTL4::ArgumentTable* t, u32 threads) {
    e->setComputePipelineState(p.compute(h));
    e->setArgumentTable(t);
    e->dispatchThreadgroups({threads, 1, 1}, {1, 1, 1});
}
} // namespace lighting
} // namespace phosphor
