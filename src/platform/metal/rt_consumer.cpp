#include "platform/metal/rt_consumer.h"
#include "platform/metal/acceleration_structures.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/gpu_memory.h"
#include <stdexcept>
namespace phosphor {
RtConsumer::RtConsumer(MetalContext& c, PipelineCache& p, AccelerationStructures& rt)
    : context_(c), pipelines_(p), rt_(rt) {}
RtConsumer::~RtConsumer() {
    context_.waitIdle();
    for (auto& list : tables_)
        for (auto& t : list) context_.memory().release(t.table, MemoryCategory::RayTracing);
}
void RtConsumer::prepare(u32 slot, pipe::PipelineHandle handle) {
    slot_ = slot;
    auto* pipeline = pipelines_.compute(handle);
    if (!pipeline) throw std::runtime_error("RT consumer pipeline is not ready");
    if (generation_ != pipelines_.generation()) {
        // Deferred release: a table an in-flight frame still binds stays alive until that frame completes.
        for (auto& list : tables_) {
            for (auto& t : list) context_.memory().release(t.table, MemoryCategory::RayTracing);
            list.clear();
        }
        current_.fill(nullptr);
        generation_ = pipelines_.generation();
    }
    const auto find = [&](u32 s) -> MTL::IntersectionFunctionTable* {
        for (const auto& t : tables_.at(s))
            if (t.pipeline == pipeline) return t.table;
        return nullptr;
    };
    if (!find(slot)) {
        // F15 ticket 24: a pipeline links exactly one of the two alpha entries (the payload type is part of the signature).
        auto* function = pipeline->functionHandle(NS::String::string("rt_alpha_lite", NS::UTF8StringEncoding));
        if (!function) function = pipeline->functionHandle(NS::String::string("rt_alpha_generic", NS::UTF8StringEncoding));
        if (!function) throw std::runtime_error("RT consumer PSO is missing its linked alpha function");
        for (u32 s = 0; s < tables_.size(); ++s) {
            if (find(s)) continue;
            auto* created = context_.memory().newIntersectionFunctionTable(pipeline, 1, MemoryCategory::RayTracing,
                                                                           "Lighting consumer per-slot alpha IFT");
            if (!created) throw std::runtime_error("RT consumer IFT allocation failed");
            created->setFunction(function, 0);
            tables_[s].push_back({created, pipeline});
        }
    }
    auto* table = find(slot);
    current_[slot] = table;
    const auto r = rt_.traceResources(slot);
    if (!r.tlas || !r.params) throw std::logic_error("RT consumer requires prepared AS resources");
    table->setBuffer(r.materials, 0, 0);
    table->setBuffer(r.textures, 0, 1);
    table->setBuffer(r.vertices, 0, 2);
    table->setBuffer(r.indices, 0, 3);
    table->setBuffer(r.instances, 0, 4);
    table->setBuffer(r.meshes, 0, 5);
    table->setBuffer(r.params, 0, 6);
    table->setBuffer(r.extensions, 0, 7);
}
void RtConsumer::bind(MTL4::ArgumentTable* table, u32 asBinding, u32 iftBinding) const {
    const auto r = rt_.traceResources(slot_);
    if (!r.tlas || !current_[slot_]) throw std::logic_error("Unprepared RT consumer");
    table->setResource(r.tlas->gpuResourceID(), asBinding);
    table->setResource(current_[slot_]->gpuResourceID(), iftBinding);
}
// F16 ticket 15a: the render twin (the sequence of the F16-S5 spike, bench/f16_spike/s5_fragment_lookups.cpp renderIft / fillIft).
RtRenderConsumer::RtRenderConsumer(MetalContext& c, PipelineCache& p, AccelerationStructures& rt)
    : context_(c), pipelines_(p), rt_(rt) {}
RtRenderConsumer::~RtRenderConsumer() {
    context_.waitIdle();
    for (auto& list : tables_)
        for (auto& t : list) context_.memory().release(t.table, MemoryCategory::RayTracing);
}
MTL::IntersectionFunctionTable* RtRenderConsumer::tableOf(u32 slot, MTL::RenderPipelineState* pipeline) const {
    for (const auto& t : tables_.at(slot))
        if (t.pipeline == pipeline) return t.table;
    return nullptr;
}
void RtRenderConsumer::createTables(pipe::PipelineHandle handle) {
    auto* pipeline = pipelines_.render(handle);
    if (!pipeline) throw std::runtime_error("RT render consumer pipeline is not ready");
    if (generation_ != pipelines_.generation()) {
        // Deferred release: a table an in-flight frame still binds stays alive until that frame completes.
        for (auto& list : tables_) {
            for (auto& t : list) context_.memory().release(t.table, MemoryCategory::RayTracing);
            list.clear();
        }
        current_.fill(nullptr);
        generation_ = pipelines_.generation();
    }
    for (u32 s = 0; s < tables_.size(); ++s) {
        if (tableOf(s, pipeline)) continue; // F16 R7 (third review): the tables of a pipeline seen in this generation are kept
        auto* function = pipeline->functionHandle(NS::String::string("rt_alpha_lite", NS::UTF8StringEncoding), MTL::RenderStageFragment);
        if (!function) throw std::runtime_error("RT render consumer PSO is missing its linked rt_alpha_lite");
        auto* created = context_.memory().newIntersectionFunctionTable(pipeline, MTL::RenderStageFragment, 1, MemoryCategory::RayTracing,
                                                                       "Transparency per-slot alpha IFT");
        if (!created) throw std::runtime_error("RT render consumer IFT allocation failed");
        created->setFunction(function, 0);
        tables_[s].push_back({created, pipeline});
    }
}
void RtRenderConsumer::prepare(u32 slot, pipe::PipelineHandle handle) {
    slot_ = slot;
    auto* table = generation_ == pipelines_.generation() ? tableOf(slot, pipelines_.render(handle)) : nullptr;
    if (!table) throw std::logic_error("RT render consumer tables are not created for this pipeline");
    current_[slot] = table;
    const auto r = rt_.traceResources(slot);
    if (!r.tlas || !r.params) throw std::logic_error("RT render consumer requires prepared AS resources");
    table->setBuffer(r.materials, 0, 0);
    table->setBuffer(r.textures, 0, 1);
    table->setBuffer(r.vertices, 0, 2);
    table->setBuffer(r.indices, 0, 3);
    table->setBuffer(r.instances, 0, 4);
    table->setBuffer(r.meshes, 0, 5);
    table->setBuffer(r.params, 0, 6);
    table->setBuffer(r.extensions, 0, 7);
}
void RtRenderConsumer::bind(MTL4::ArgumentTable* table, u32 asBinding, u32 iftBinding) const {
    const auto r = rt_.traceResources(slot_);
    if (!r.tlas || !current_[slot_]) throw std::logic_error("Unprepared RT render consumer");
    table->setResource(r.tlas->gpuResourceID(), asBinding);
    table->setResource(current_[slot_]->gpuResourceID(), iftBinding);
}
} // namespace phosphor
