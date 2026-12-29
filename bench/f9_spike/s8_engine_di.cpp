// F14-K2: the engine's brute-force DI shading kernel (light_cluster_shade_rt)
// run repeatedly on identical inputs, outside the frame.
//
// Under MTL_SHADER_VALIDATION the RT visibility trace of this kernel lost the
// result of whole SIMD groups with no validation fault: a defect of Metal's
// instrumentation, not of the engine
// (docs/implementation/F14.4-VALIDATION-NONDETERMINISM-2026-11-12.md).  Rerun
// this probe after every OS or Xcode update.  Without shader validation every
// repeat must match bit for bit.
#include "f9_common.h"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace f9 {
namespace {
using namespace phosphor;
constexpr u32 kWidth = 640, kHeight = 360, kThreads = kWidth * kHeight, kFrames = 8, kRepeats = 12;

/// The kernel with the engine's any-hit function linked in.
MTL::ComputePipelineState* shadePipeline(::soc::Context& ctx, MTL::Library* lib, const char* kernel) {
    NS::Object* linked[] = {ctx.function(lib, "rt_alpha_generic")};
    auto* linking = MTL4::StaticLinkingDescriptor::alloc()->init();
    ctx.keep(linking);
    linking->setFunctionDescriptors(NS::Array::array(linked, 1));
    auto* desc = MTL4::ComputePipelineDescriptor::alloc()->init();
    ctx.keep(desc);
    desc->setComputeFunctionDescriptor(ctx.function(lib, kernel));
    desc->setStaticLinkingDescriptor(linking);
    NS::Error* error = nullptr;
    auto* pipeline = ctx.compiler()->newComputePipelineState(desc, nullptr, &error);
    if (!pipeline)
        throw ::soc::BenchError(std::string("F14-K2 pipeline ") + kernel + ": " + (error ? error->localizedDescription()->utf8String() : "unknown error"));
    ctx.keep(pipeline);
    return pipeline;
}

void put3(float* dst, glm::vec3 v) { dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; }

/// Dispatches `kernel` kRepeats times per frame index on the same inputs and
/// reports the repeats that differ from the first.
void repeatShading(::soc::Context& ctx, ::soc::Report& rep, const char* kernel, bool writesTexture) {
    NS::Error* error = nullptr;
    MTL::Library* lib = ctx.device()->newLibrary(NS::String::string(F14_K2_METALLIB, NS::UTF8StringEncoding), &error);
    if (!lib) throw ::soc::BenchError(std::string("cannot load ") + F14_K2_METALLIB);
    ctx.keep(lib);

    SceneData scene;
    addMesh(scene, {{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}}, {0, 1, 2, 0, 2, 3});
    GpuGeometry geometry = uploadGeometry(ctx, scene);
    auto blases = allocateBlases(ctx, scene, geometry);
    buildBlases(ctx, blases, scratchFor(ctx, blases));
    Tlas tlas = allocateTlas(ctx, 1);

    // Occluder: the quad turned horizontal at y = 1, covering x in [-1.6, 0.4].
    GPUInstance instance{};
    glm::mat4 model = glm::translate(glm::mat4(1), glm::vec3(-0.6f, 1.0f, 0.0f)) *
                      glm::rotate(glm::mat4(1), glm::radians(90.0f), glm::vec3(1, 0, 0)) * glm::scale(glm::mat4(1), glm::vec3(1.0f, 2.0f, 1.0f));
    std::memcpy(instance.modelMatrix, glm::value_ptr(model), sizeof instance.modelMatrix);
    instance.generation = 1;
    instance.flags = INSTANCE_FLAG_VALID | INSTANCE_FLAG_VISIBLE | INSTANCE_FLAG_CASTS_SHADOWS;
    GPUMaterial material{};
    material.baseColor[3] = 1;
    material.baseColorTex = INVALID_TEXTURE_INDEX;
    material.emissiveTex = INVALID_TEXTURE_INDEX;
    material.emissive[0] = 8.0f; material.emissive[1] = 0.4f; material.emissive[2] = 0.2f;
    GPURtMesh mesh{};
    const u64 resource = blases[0].as->gpuResourceID()._impl;
    mesh.blasLo = u32(resource);
    mesh.blasHi = u32(resource >> 32);
    mesh.indexCount = 6;
    const GPURtParams rp{1, 1, 1, 0};

    // The emissive cube: centre (0, 2, 0), half size 0.25, twelve CCW triangles.
    const glm::vec3 c(0, 2, 0);
    const float h = 0.25f;
    std::array<glm::vec3, 8> v{};
    for (u32 i = 0; i < 8; ++i) v[i] = c + glm::vec3((i & 1) ? h : -h, (i & 2) ? h : -h, (i & 4) ? h : -h);
    const u32 tris[12][3] = {{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4},
                             {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}};
    std::vector<GPUSampledLight> lights(12);
    std::vector<GPUEmissiveSurface> emitters(12);
    for (u32 i = 0; i < 12; ++i) {
        const glm::vec3 a = v[tris[i][0]], b = v[tris[i][1]], d = v[tris[i][2]];
        GPUSampledLight& l = lights[i];
        l = {};
        l.id = i; l.generation = 1; l.type = DI_LIGHT_TRIANGLE; l.flags = DI_LIGHT_TEXTURED_EMISSION;
        put3(l.position, a); put3(l.axisU, b - a); put3(l.axisV, d - a);
        put3(l.emission, glm::vec3(8.0f, 0.4f, 0.2f));
        l.range = 1e6f;
        GPUEmissiveSurface& e = emitters[i];
        e = {};
        put3(e.p0, a); put3(e.p1, b); put3(e.p2, d);
        e.valid = 1;
    }
    std::vector<GPUDISurface> surfaces(kThreads);
    for (u32 y = 0; y < kHeight; ++y)
        for (u32 x = 0; x < kWidth; ++x) {
            GPUDISurface& s = surfaces[y * kWidth + x];
            s = {};
            put3(s.position, glm::vec3(-3.0f + 6.0f * (float(x) + 0.5f) / kWidth, 0.0f, -2.0f + 4.0f * (float(y) + 0.5f) / kHeight));
            s.depth = 4.0f;
            put3(s.geometricNormal, glm::vec3(0, 1, 0));
            put3(s.shadingNormal, glm::vec3(0, 1, 0));
            s.roughness = 0.5f;
            put3(s.albedo, glm::vec3(0.75f, 0.1f, 0.06f));
            put3(s.viewDirection, glm::normalize(glm::vec3(0.0f, 0.6f, 0.8f)));
            s.valid = 1;
        }

    auto bufferOf = [&](const void* data, size_t bytes) {
        auto* b = ctx.buffer(std::max<size_t>(bytes, 16));
        std::memcpy(b->contents(), data, bytes);
        return b;
    };
    auto* instances = bufferOf(&instance, sizeof instance);
    auto* materials = bufferOf(&material, sizeof material);
    auto* meshes = bufferOf(&mesh, sizeof mesh);
    auto* rtParams = bufferOf(&rp, sizeof rp);
    auto* counters = ctx.buffer(sizeof(GPURtCounters));
    auto* textureTable = ctx.buffer(64);
    std::memset(textureTable->contents(), 0, 64);
    auto* lightBuffer = bufferOf(lights.data(), lights.size() * sizeof(GPUSampledLight));
    auto* emitterBuffer = bufferOf(emitters.data(), emitters.size() * sizeof(GPUEmissiveSurface));
    auto* surfaceBuffer = bufferOf(surfaces.data(), surfaces.size() * sizeof(GPUDISurface));
    GPULightClusterParams clusters{};
    auto* clusterBuffer = bufferOf(&clusters, sizeof clusters);
    auto* cells = ctx.buffer(64);
    auto* indices = ctx.buffer(64);
    auto* ranks = ctx.buffer(64);
    auto* signalErrors = ctx.buffer(64);
    std::memset(cells->contents(), 0, 64);
    std::memset(indices->contents(), 0, 64);
    std::memset(ranks->contents(), 0, 64);
    auto* paramsBuffer = ctx.buffer(sizeof(GPUDIParams));

    auto* td = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA32Float, kWidth, kHeight, false);
    td->setStorageMode(MTL::StorageModeShared);
    td->setUsage(MTL::TextureUsageShaderWrite | MTL::TextureUsageShaderRead);
    auto* output = ctx.texture(td);

    auto* ad = MTL4::ArgumentTableDescriptor::alloc()->init();
    ad->setMaxBufferBindCount(16);
    ad->setMaxTextureBindCount(1);
    auto* table = ctx.device()->newArgumentTable(ad, &error);
    ad->release();
    if (!table) throw ::soc::BenchError("F14-K2 argument table unavailable");
    ctx.keep(table);
    auto* clear = ctx.compute(lib, "rt_clear_counters");
    auto* descriptors = ctx.compute(lib, "rt_write_instances");
    auto* shade = shadePipeline(ctx, lib, kernel);
    auto* outBuffer = ctx.buffer(kThreads * 16);
    auto* id = MTL::IntersectionFunctionTableDescriptor::alloc()->init();
    id->setFunctionCount(1);
    auto* ift = shade->newIntersectionFunctionTable(id);
    id->release();
    if (!ift) throw ::soc::BenchError("F14-K2 intersection function table unavailable");
    ctx.adopt(ift);
    auto* handle = shade->functionHandle(NS::String::string("rt_alpha_generic", NS::UTF8StringEncoding));
    if (!handle) throw ::soc::BenchError("F14-K2 alpha function handle unavailable");
    ift->setFunction(handle, 0);
    ift->setBuffer(materials, 0, 0);
    ift->setBuffer(textureTable, 0, 1);
    ift->setBuffer(geometry.vertices, 0, 2);
    ift->setBuffer(geometry.indices, 0, 3);
    ift->setBuffer(instances, 0, 4);
    ift->setBuffer(meshes, 0, 5);
    ift->setBuffer(rtParams, 0, 6);
    ctx.commitResidency();

    auto dispatch1D = [&](MTL4::ComputeCommandEncoder* e, MTL::ComputePipelineState* ps, u32 n, u32 group) {
        e->setComputePipelineState(ps);
        e->setArgumentTable(table);
        e->dispatchThreads(MTL::Size::Make(n, 1, 1), MTL::Size::Make(std::min(group, n), 1, 1));
    };
    timeEncoder(ctx, [&](MTL4::ComputeCommandEncoder* e) {
        table->setAddress(counters->gpuAddress(), 0);
        dispatch1D(e, clear, 8, 64);
        e->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
        table->setAddress(instances->gpuAddress(), 0);
        table->setAddress(materials->gpuAddress(), 1);
        table->setAddress(meshes->gpuAddress(), 2);
        table->setAddress(tlas.instances->gpuAddress(), 3);
        table->setAddress(rtParams->gpuAddress(), 4);
        table->setAddress(counters->gpuAddress(), 5);
        dispatch1D(e, descriptors, 1, 64);
        e->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageAccelerationStructure, MTL4::VisibilityOptionDevice);
        e->buildAccelerationStructure(tlas.as, tlas.desc, range(tlas.scratch));
    });

    std::vector<float> first(kThreads * 4), current(kThreads * 4);
    u32 worstThreads = 0, divergentRepeats = 0, litThreads = 0;
    for (u32 frame = 0; frame < kFrames; ++frame) {
        GPUDIParams p{};
        p.width = kWidth; p.height = kHeight; p.lightCount = 12; p.frameIndex = frame;
        p.flags = DI_ENABLE_VISIBILITY; p.slotCount = 1; p.pad1 = 1;
        p.emitterSpecularLow = 0.2f; p.emitterSpecularHigh = 0.4f;
        std::memcpy(paramsBuffer->contents(), &p, sizeof p);
        for (u32 r = 0; r < kRepeats; ++r) {
            timeEncoder(ctx, [&](MTL4::ComputeCommandEncoder* e) {
                table->setAddress(paramsBuffer->gpuAddress(), 0);
                table->setAddress(surfaceBuffer->gpuAddress(), 1);
                table->setAddress(lightBuffer->gpuAddress(), 2);
                table->setAddress(clusterBuffer->gpuAddress(), 3);
                table->setAddress(cells->gpuAddress(), 4);
                table->setAddress(indices->gpuAddress(), 5);
                table->setAddress(ranks->gpuAddress(), 6);
                table->setAddress(instances->gpuAddress(), 7);
                table->setResource(tlas.as->gpuResourceID(), 8);
                table->setResource(ift->gpuResourceID(), 9);
                table->setAddress(emitterBuffer->gpuAddress(), 12);
                table->setAddress(materials->gpuAddress(), 13);
                table->setAddress(textureTable->gpuAddress(), 14);
                table->setAddress(signalErrors->gpuAddress(), 15);
                table->setAddress(outBuffer->gpuAddress(), 10);
                table->setTexture(output->gpuResourceID(), 0);
                dispatch1D(e, shade, kThreads, 8); // the engine's threadgroup width
            });
            if (writesTexture) output->getBytes(current.data(), kWidth * 16, MTL::Region::Make2D(0, 0, kWidth, kHeight), 0);
            else std::memcpy(current.data(), outBuffer->contents(), kThreads * 16);
            if (r == 0) {
                first = current;
                if (frame == 0)
                    for (u32 t = 0; t < kThreads; ++t) litThreads += current[t * 4] > 0;
                continue;
            }
            u32 differing = 0;
            for (u32 t = 0; t < kThreads; ++t) differing += std::memcmp(&first[t * 4], &current[t * 4], 12) != 0;
            worstThreads = std::max(worstThreads, differing);
            divergentRepeats += differing > 0;
        }
    }
    if (litThreads == 0) throw ::soc::BenchError(std::string("F14-K2 ") + kernel + ": no thread is lit, the comparison proves nothing");
    const std::string name = kernel;
    rep.value(name + ".lit_threads", "threads", litThreads, {}, true);
    rep.value(name + ".divergent_repeats", "dispatches", divergentRepeats, {{"repeats", kFrames * (kRepeats - 1)}}, false);
    rep.value(name + ".worst_divergent_threads", "threads", worstThreads, {}, false);
}

void engineDi(::soc::Context& ctx, ::soc::Report& rep) {
    const char* validation = std::getenv("MTL_SHADER_VALIDATION");
    rep.note(validation && std::string(validation) != "0" ? "MTL_SHADER_VALIDATION on" : "no shader validation");
    repeatShading(ctx, rep, "light_cluster_shade_rt", true);
    repeatShading(ctx, rep, "f14_k2_reduction", false);
}

} // namespace

SOC_BENCH("F14-K2", "engine_di_shade", "Engine brute-force DI shading kernel repeated on identical inputs", engineDi);

} // namespace f9