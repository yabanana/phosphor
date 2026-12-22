#include "f9_common.h"

#include "renderer/scene_extract.h"
#include "scene/ecs.h"
#include "scene/gltf_loader.h"
#include "scene/procedural.h"
#include "scene/texture_manager.h"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <fcntl.h>
#include <unistd.h>

namespace f9 {

namespace {

std::filesystem::path shaderBase() {
    const char* env = std::getenv("SOC_SHADER_DIR");
    return env ? env : SOC_SHADER_DIR;
}

void expand(const std::filesystem::path& file, std::set<std::string>& seen, std::string& out) {
    std::ifstream in(file);
    if (!in) throw soc::BenchError("cannot read " + file.string());
    std::string line;
    while (std::getline(in, line)) {
        const size_t i = line.find_first_not_of(" \t");
        if (i != std::string::npos && line.compare(i, 8, "#include") == 0) {
            const size_t q0 = line.find('"', i);
            if (q0 != std::string::npos) {
                const size_t q1 = line.find('"', q0 + 1);
                const std::string rel = line.substr(q0 + 1, q1 - q0 - 1);
                const std::filesystem::path p = std::filesystem::path(F9_SHADER_DIR) / rel;
                if (seen.insert(p.string()).second) {
                    out += "// ---- begin " + rel + "\n";
                    expand(p, seen, out);
                    out += "// ---- end " + rel + "\n";
                }
                continue;
            }
        }
        if (i != std::string::npos && line.compare(i, 12, "#pragma once") == 0) continue;
        out += line;
        out += '\n';
    }
}

/// The loader needs texture indices (materials name them), never the pixels.
class NullTextureManager final : public phosphor::TextureManager {
public:
    [[nodiscard]] u32 textureCount() const override { return count_; }

protected:
    u32 createTexture(const soc::u8*, u32, u32, bool) override { return count_++; }

private:
    u32 count_ = 0;
};

} // namespace

MTL::Library* f9Library(soc::Context& ctx, const std::string& file) {
    std::set<std::string> seen;
    std::string src;
    expand(std::filesystem::path(F9_SHADER_DIR) / file, seen, src);
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / ("f9_" + std::to_string(getpid()) + "_" + file);
    {
        std::ofstream o(tmp);
        o << src;
    }
    return ctx.library(std::filesystem::relative(tmp, shaderBase()).string());
}

QuietStderr::QuietStderr() {
    std::fflush(stderr);
    saved_ = dup(2);
    const int devNull = open("/dev/null", O_WRONLY);
    if (devNull >= 0) {
        dup2(devNull, 2);
        close(devNull);
    }
}

QuietStderr::~QuietStderr() {
    std::fflush(stderr);
    if (saved_ >= 0) {
        dup2(saved_, 2);
        close(saved_);
    }
}

// ---------------------------------------------------------------------------
// Scene corpus
// ---------------------------------------------------------------------------

glm::mat4 instanceMatrix(const phosphor::GPUInstance& inst) { return glm::make_mat4(inst.modelMatrix); }

u64 SceneData::totalTriangles() const {
    u64 n = 0;
    for (const auto& i : instances) n += meshTriangles(i.meshIndex);
    return n;
}

V3 SceneData::vertex(u32 mesh, u32 i) const {
    const phosphor::GPUVertex& v = scene.vertices()[scene.meshInfos()[mesh].vertexOffset + i];
    return {v.px, v.py, v.pz};
}

TriangleSoup SceneData::soup() const {
    TriangleSoup s;
    const auto& infos = scene.meshInfos();
    const auto& idx = scene.indices();
    for (u32 inst = 0; inst < instances.size(); ++inst) {
        const glm::dmat4 m = glm::dmat4(instanceMatrix(instances[inst]));
        const phosphor::GPUMeshInfo& mi = infos[instances[inst].meshIndex];
        auto w = [&](u32 local) {
            const V3 p = vertex(instances[inst].meshIndex, local);
            const glm::dvec4 q = m * glm::dvec4(p.x, p.y, p.z, 1.0);
            return V3{q.x, q.y, q.z};
        };
        for (u32 t = 0; t < mi.indexCount / 3; ++t)
            s.add(w(idx[mi.indexOffset + 3 * t]), w(idx[mi.indexOffset + 3 * t + 1]), w(idx[mi.indexOffset + 3 * t + 2]),
                  inst, t, 0);
    }
    return s;
}

void SceneData::bounds(V3& lo, V3& hi) const {
    lo = {1e300, 1e300, 1e300};
    hi = {-1e300, -1e300, -1e300};
    const TriangleSoup s = soup();
    for (const V3& p : s.v) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
}

bool loadSponza(SceneData& out, std::string& error) {
    const std::filesystem::path path = std::filesystem::path(SOC_SOURCE_DIR) / "assets/sponza/Sponza.gltf";
    if (!std::filesystem::exists(path)) {
        error = "missing " + path.string() + " (tools/fetch_sponza.py)";
        return false;
    }
    NullTextureManager tex;
    tex.createDefaultTextures();
    phosphor::ECS ecs;
    phosphor::GltfLoader loader(out.scene, tex, ecs);
    bool loaded = false;
    {
        const QuietStderr quiet; // the loader logs every mesh upload
        loaded = loader.loadFromFile(path.string());
    }
    if (!loaded) {
        error = "GltfLoader failed on " + path.string();
        return false;
    }
    phosphor::FrameScene frame;
    phosphor::extractFrameScene(ecs, out.scene, frame);
    out.name = "sponza";
    out.instances = frame.instances;
    out.materials = frame.materials;
    return true;
}

phosphor::MeshHandle addMesh(SceneData& s, const std::vector<glm::vec3>& pos, const std::vector<u32>& idx) {
    const QuietStderr quiet;
    std::vector<glm::vec3> n(pos.size(), glm::vec3(0, 1, 0));
    std::vector<glm::vec4> t(pos.size(), glm::vec4(1, 0, 0, 1));
    std::vector<glm::vec2> u(pos.size(), glm::vec2(0));
    return s.scene.uploadMesh(pos, n, t, u, idx);
}

void proceduralScene(SceneData& s) {
    using namespace phosphor::ProceduralMeshes;
    const QuietStderr quiet;
    s.name = "procedural";
    const std::vector<phosphor::MeshData> meshes = {generateSphere(1.0f, 64, 32), generateTorus(1.0f, 0.35f, 96, 48),
                                                    generateCube(1.0f), generatePlane(4.0f, 4.0f, 32, 32),
                                                    generateIcosahedron(1.0f, 4, false)};
    phosphor::GPUMaterial mat{};
    mat.baseColor[0] = mat.baseColor[1] = mat.baseColor[2] = mat.baseColor[3] = 1.0f;
    mat.baseColorTex = mat.normalTex = mat.metallicRoughnessTex = mat.occlusionTex = mat.emissiveTex =
        phosphor::INVALID_TEXTURE_INDEX;
    s.materials.push_back(mat);
    for (u32 i = 0; i < meshes.size(); ++i) {
        const phosphor::MeshData& m = meshes[i];
        const phosphor::MeshHandle h = s.scene.uploadMesh(m.positions, m.normals, m.tangents, m.uvs, m.indices);
        phosphor::GPUInstance inst{};
        const glm::mat4 w = glm::translate(glm::mat4(1.0f), glm::vec3(3.0f * float(i), 0.0f, 0.0f));
        std::memcpy(inst.modelMatrix, glm::value_ptr(w), sizeof(inst.modelMatrix));
        inst.meshIndex = h;
        inst.materialIndex = 0;
        inst.flags = phosphor::INSTANCE_FLAG_VALID;
        inst.generation = i + 1;
        s.instances.push_back(inst);
    }
}

// ---------------------------------------------------------------------------
// GPU helpers
// ---------------------------------------------------------------------------

GpuGeometry uploadGeometry(soc::Context& ctx, const SceneData& s) {
    GpuGeometry g;
    const u64 vertexBytes = s.scene.vertices().size() * sizeof(phosphor::GPUVertex);
    const u64 indexBytes = s.scene.indices().size() * sizeof(u32);
    g.vertices = ctx.buffer(std::max<u64>(vertexBytes, 16));
    g.indices = ctx.buffer(std::max<u64>(indexBytes, 16));
    std::memcpy(g.vertices->contents(), s.scene.vertices().data(), vertexBytes);
    std::memcpy(g.indices->contents(), s.scene.indices().data(), indexBytes);
    return g;
}

namespace {

MTL4::PrimitiveAccelerationStructureDescriptor* blasDescriptor(soc::Context& ctx, const SceneData& s,
                                                                const GpuGeometry& g, u32 mesh) {
    const phosphor::GPUMeshInfo& mi = s.scene.meshInfos()[mesh];
    auto* geo = MTL4::AccelerationStructureTriangleGeometryDescriptor::alloc()->init();
    geo->setVertexBuffer(range(g.vertices, u64(mi.vertexOffset) * sizeof(phosphor::GPUVertex)));
    geo->setVertexFormat(MTL::AttributeFormatFloat3);
    geo->setVertexStride(sizeof(phosphor::GPUVertex));
    geo->setIndexBuffer(range(g.indices, u64(mi.indexOffset) * sizeof(u32), u64(mi.indexCount) * sizeof(u32)));
    geo->setIndexType(MTL::IndexTypeUInt32);
    geo->setTriangleCount(mi.indexCount / 3);
    geo->setOpaque(true);
    ctx.keep(geo);
    auto* d = MTL4::PrimitiveAccelerationStructureDescriptor::alloc()->init();
    d->setGeometryDescriptors(NS::Array::array(geo));
    d->setUsage(MTL::AccelerationStructureUsageNone);
    ctx.keep(d);
    return d;
}

} // namespace

MTL::AccelerationStructure* newAccelerationStructure(soc::Context& ctx, u64 size) {
    MTL::AccelerationStructure* as = ctx.device()->newAccelerationStructure(size);
    if (!as) throw soc::BenchError("newAccelerationStructure(" + std::to_string(size) + ") failed");
    ctx.adopt(as);
    return as;
}

std::vector<Blas> allocateBlases(soc::Context& ctx, const SceneData& s, const GpuGeometry& g) {
    std::vector<Blas> out(s.scene.getMeshCount());
    for (u32 m = 0; m < out.size(); ++m) {
        out[m].desc = blasDescriptor(ctx, s, g, m);
        out[m].sizes = ctx.device()->accelerationStructureSizes(out[m].desc);
        out[m].as = newAccelerationStructure(ctx, out[m].sizes.accelerationStructureSize);
    }
    ctx.commitResidency();
    return out;
}

MTL::Buffer* scratchFor(soc::Context& ctx, const std::vector<Blas>& blases) {
    u64 n = 4096;
    for (const Blas& b : blases) n = std::max<u64>(n, std::max(b.sizes.buildScratchBufferSize, b.sizes.refitScratchBufferSize));
    return ctx.buffer(n, MTL::ResourceStorageModePrivate);
}

double timeEncoder(soc::Context& ctx, const std::function<void(MTL4::ComputeCommandEncoder*)>& fn) {
    soc::CommandTimer t(ctx);
    MTL4::CommandBuffer* cmd = t.begin();
    MTL4::ComputeCommandEncoder* e = cmd->computeCommandEncoder();
    fn(e);
    e->endEncoding();
    return std::max(1e-4, t.finish() - ctx.emptySpanMs());
}

double buildBlases(soc::Context& ctx, std::vector<Blas>& blases, MTL::Buffer* scratch) {
    return timeEncoder(ctx, [&](MTL4::ComputeCommandEncoder* e) {
        for (size_t i = 0; i < blases.size(); ++i) {
            if (i) e->barrierAfterEncoderStages(MTL::StageAccelerationStructure, MTL::StageAccelerationStructure,
                                                MTL4::VisibilityOptionDevice);
            e->buildAccelerationStructure(blases[i].as, blases[i].desc, range(scratch));
        }
    });
}

InstanceDesc toInstanceDesc(const phosphor::GPUInstance& inst, MTL::ResourceID blas, u32 userID, u32 options) {
    InstanceDesc d{};
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 3; ++r) d.m[3 * c + r] = inst.modelMatrix[4 * c + r];
    d.options = options;
    d.mask = 0xFF;
    d.iftOffset = 0;
    d.userID = userID;
    d.blas = blas;
    return d;
}

Tlas allocateTlas(soc::Context& ctx, u32 count) {
    Tlas t;
    t.instances = ctx.buffer(std::max<size_t>(size_t(count) * sizeof(InstanceDesc), 64));
    auto* d = MTL4::InstanceAccelerationStructureDescriptor::alloc()->init();
    d->setInstanceCount(count);
    d->setInstanceDescriptorBuffer(range(t.instances));
    d->setInstanceDescriptorStride(sizeof(InstanceDesc));
    d->setInstanceDescriptorType(MTL::AccelerationStructureInstanceDescriptorTypeIndirect);
    d->setInstanceTransformationMatrixLayout(MTL::MatrixLayoutColumnMajor);
    d->setUsage(MTL::AccelerationStructureUsageNone);
    ctx.keep(d);
    t.desc = d;
    const MTL::AccelerationStructureSizes sizes = ctx.device()->accelerationStructureSizes(d);
    t.as = newAccelerationStructure(ctx, sizes.accelerationStructureSize);
    t.scratch = ctx.buffer(std::max<u64>(std::max(sizes.buildScratchBufferSize, sizes.refitScratchBufferSize), 4096),
                           MTL::ResourceStorageModePrivate);
    ctx.commitResidency();
    return t;
}

SoupIndex::SoupIndex(const TriangleSoup& soup) {
    for (u32 t = 0; t < soup.count(); ++t) {
        const u32 i = soup.instance[t], g = soup.geometry[t], p = soup.primitive[t];
        if (map.size() <= i) map.resize(i + 1);
        if (map[i].size() <= g) map[i].resize(g + 1);
        if (map[i][g].size() <= p) map[i][g].resize(p + 1, ~0u);
        map[i][g][p] = t;
    }
}

u32 SoupIndex::operator()(u32 instance, u32 geometry, u32 primitive) const {
    if (instance >= map.size() || geometry >= map[instance].size() || primitive >= map[instance][geometry].size())
        return ~0u;
    return map[instance][geometry][primitive];
}

std::vector<Ray> cameraRays(V3 eye, V3 target, f64 vfovDeg, u32 width, u32 height) {
    const V3 fwd = normalize(target - eye);
    const V3 right = normalize(cross(fwd, V3{0, 1, 0}));
    const V3 up = cross(right, fwd);
    const f64 th = std::tan(vfovDeg * 0.5 * 3.14159265358979323846 / 180.0);
    const f64 aspect = f64(width) / f64(height);
    std::vector<Ray> rays;
    rays.reserve(size_t(width) * height);
    for (u32 y = 0; y < height; ++y)
        for (u32 x = 0; x < width; ++x) {
            const f64 u = ((x + 0.5) / width * 2.0 - 1.0) * th * aspect;
            const f64 v = (1.0 - (y + 0.5) / height * 2.0) * th;
            rays.push_back({eye, normalize(fwd + right * u + up * v), 0.0, 1e30});
        }
    return rays;
}

} // namespace f9
