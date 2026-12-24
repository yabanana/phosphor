#pragma once
// The Metal objects that the host files under test use, reduced to what a test can inspect: memory is host memory, so a GPU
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
enum ResourceOptions { ResourceStorageModeShared, ResourceStorageModePrivate };
enum StorageMode { StorageModePrivate };
enum PixelFormat { PixelFormatRGBA32Float, PixelFormatRGBA16Float };
constexpr unsigned TextureUsageShaderRead = 1, TextureUsageShaderWrite = 2;
struct Buffer {
    std::vector<unsigned char> bytes;
    [[nodiscard]] GPUAddress gpuAddress() const { return reinterpret_cast<GPUAddress>(bytes.data()); }
    [[nodiscard]] size_t length() const { return bytes.size(); }
    void* contents() { return bytes.data(); }
};
struct TextureDescriptor {
    PixelFormat   format;
    phosphor::u32 width, height;
    static TextureDescriptor* texture2DDescriptor(PixelFormat f, phosphor::u32 w, phosphor::u32 h, bool) {
        static TextureDescriptor d;
        d = {f, w, h};
        return &d;
    }
    void setStorageMode(StorageMode) {}
    void setUsage(unsigned) {}
};
struct Texture {
    TextureDescriptor descriptor{};
    [[nodiscard]] GPUAddress gpuResourceID() const { return reinterpret_cast<GPUAddress>(this); }
    [[nodiscard]] phosphor::u32 width() const { return descriptor.width; }
    [[nodiscard]] phosphor::u32 height() const { return descriptor.height; }
    [[nodiscard]] PixelFormat pixelFormat() const { return descriptor.format; }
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
    std::array<MTL::GPUAddress, 16> textures{};
    void setAddress(MTL::GPUAddress address, phosphor::u32 index) { buffers.at(index) = address; }
    void setTexture(MTL::GPUAddress texture, phosphor::u32 index) { textures.at(index) = texture; }
    void release() { delete this; }
};
struct ComputeCommandEncoder {
    std::function<void(const std::string& kernel, const ArgumentTable&, MTL::Size groups, MTL::Size group)> run;
    const MTL::ComputePipelineState* state = nullptr;
    const ArgumentTable* table = nullptr;
    void setComputePipelineState(const MTL::ComputePipelineState* s) { state = s; }
    void setArgumentTable(const ArgumentTable* t) { table = t; }
    void dispatchThreadgroups(MTL::Size groups, MTL::Size group) { run(state->kernel, *table, groups, group); }
    void dispatchThreads(MTL::Size threads, MTL::Size group) { run(state->kernel, *table, threads, group); }
    void copyFromBuffer(const MTL::Buffer* from, size_t offset, MTL::Buffer* to, size_t at, size_t bytes) {
        std::memcpy(&to->bytes.at(at), &from->bytes.at(offset), bytes);
    }
};
} // namespace MTL4

// test_metal_context.cpp has the real classes in the same program: these need symbols of their own.
#define RECORDING_STAND_IN [[gnu::abi_tag("recording")]]

namespace phosphor {
constexpr u32 METAL_FRAMES_IN_FLIGHT = 3;

struct RECORDING_STAND_IN GpuMemory {
    MTL::Buffer* newBuffer(u64 bytes, MTL::ResourceOptions, MemoryCategory, const char*) {
        ++owned;
        return new MTL::Buffer{std::vector<unsigned char>(bytes)};
    }
    MTL::Texture* newTexture(const MTL::TextureDescriptor* d, MemoryCategory, const char*) {
        ++owned;
        return new MTL::Texture{*d};
    }
    template <class T>
    void release(T* resource, MemoryCategory) {
        owned -= resource != nullptr;
        delete resource;
    }
    int owned = 0; // of what newBuffer and newTexture made
};
class RECORDING_STAND_IN MetalContext {
  public:
    GpuMemory& memory() { return memory_; }
    MTL::SharedEvent* frameEvent() { return &event; }
    void waitIdle() {}
    [[nodiscard]] const char* gpuName() const { return "none"; }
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
    [[nodiscard]] u32 generation() const { return reloads; }
    u32 reloads = 0;

  private:
    std::deque<MTL::ComputePipelineState> states_;
};
class MetalGraphExecutor {
  public:
    std::map<u32, MTL::Buffer*>  buffers;
    std::map<u32, MTL::Texture*> textures;
    void bindBuffer(rg::BufferRef ref, MTL::Buffer* buffer) { buffers[ref.resource] = buffer; }
    void bindTexture(rg::TextureRef ref, MTL::Texture* texture) { textures[ref.resource] = texture; }
};

namespace lighting {
inline pipe::PipelineDesc kernel(const char* name, bool = false, bool = false) {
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
inline void dispatch(MTL4::ComputeCommandEncoder* e, PipelineCache& p, pipe::PipelineHandle h, MTL4::ArgumentTable* t, u32 x, u32 y = 1) {
    e->setComputePipelineState(p.compute(h));
    e->setArgumentTable(t);
    e->dispatchThreads({x, y, 1}, {1, 1, 1});
}
} // namespace lighting
} // namespace phosphor
