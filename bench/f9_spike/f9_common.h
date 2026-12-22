#pragma once

// F9 spikes (docs/opt-log.md, "F9 — Spike"): shared helpers on top of the
// bench/soc harness.  A MEASUREMENT TOOL, not engine code (same rules as
// bench/soc/harness.h: GPU objects only through soc::Context, output only
// through ctx.log(), every benchmark sets a negative control that can fail).
// Runner: bench/soc/soc_bench.cpp (--list, --only F9-S4, --runs N, --quick,
// --validate, --force-family apple9, --out).
//
// What lives here:
//   * the scene corpus: procedural meshes (scene/procedural.h) and Sponza
//     (assets/sponza, loaded with the engine's GltfLoader into a GpuScene);
//   * GPU helpers: the scene's GPUVertex/index buffers uploaded once, one
//     BLAS per mesh reading them in place (stride 48, mesh-local indices),
//     a TLAS of indirect instance descriptors, timed acceleration-structure
//     encoders;
//   * the ray/hit layout shared with bench/f9_spike/shaders/f9_rt.h.

#include "harness.h"

#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"

#include <Metal/MTL4AccelerationStructure.hpp>

#include <glm/glm.hpp>

#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace f9 {

using soc::u32;
using soc::u64;
using f64 = double;

// ---------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------

/// Library compiled from bench/f9_spike/shaders/<file>; `#include "x"` is
/// inlined from the same directory.
MTL::Library* f9Library(soc::Context& ctx, const std::string& file);

/// Silences stderr while alive: the engine's CPU code (GpuScene::uploadMesh,
/// GltfLoader) logs with LOG_INFO, and --validate counts every non-"[soc]"
/// line as a validation message.  Never hold it around Metal calls.
class QuietStderr {
public:
    QuietStderr();
    ~QuietStderr();
    QuietStderr(const QuietStderr&) = delete;
    QuietStderr& operator=(const QuietStderr&) = delete;

private:
    int saved_ = -1;
};

// ---------------------------------------------------------------------------
// CPU geometry
// ---------------------------------------------------------------------------

struct V3 {
    f64 x = 0, y = 0, z = 0;
};
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, f64 s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline f64 dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline f64 length(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 normalize(V3 a) { const f64 l = length(a); return l > 0 ? a * (1.0 / l) : a; }

struct Ray {
    V3 o, d;           // d need not be normalised; t is in units of |d|
    f64 tmin = 0, tmax = 1e30;
};

/// A world-space triangle soup with ids (the CPU mirror of a TLAS).
struct TriangleSoup {
    std::vector<V3> v;          // 3 per triangle
    std::vector<u32> instance;  // per triangle: TLAS instance id (userID / slot)
    std::vector<u32> primitive; // per triangle: primitive id inside its BLAS geometry
    std::vector<u32> geometry;  // per triangle: geometry index inside its BLAS
    [[nodiscard]] u32 count() const { return static_cast<u32>(instance.size()); }
    void add(V3 a, V3 b, V3 c, u32 inst, u32 prim, u32 geom = 0) {
        v.push_back(a); v.push_back(b); v.push_back(c);
        instance.push_back(inst); primitive.push_back(prim); geometry.push_back(geom);
    }
};

// ---------------------------------------------------------------------------
// Scene corpus
// ---------------------------------------------------------------------------

/// A scene: meshes in a GpuScene (engine layout: GPUVertex, mesh-local
/// indices, GPUMeshInfo), instances (GPUInstance, world matrices), materials
/// (GPUMaterial).
struct SceneData {
    std::string name;
    phosphor::GpuScene scene;
    std::vector<phosphor::GPUInstance> instances;
    std::vector<phosphor::GPUMaterial> materials;
    [[nodiscard]] u32 meshTriangles(u32 mesh) const { return scene.meshInfos()[mesh].indexCount / 3; }
    [[nodiscard]] u64 totalTriangles() const; // over instances
    /// World-space soup of every instance (instance id = position in `instances`).
    [[nodiscard]] TriangleSoup soup() const;
    /// Object-space vertex `i` of mesh `mesh` (mesh-local index).
    [[nodiscard]] V3 vertex(u32 mesh, u32 i) const;
    /// Bounds of all instances in world space.
    void bounds(V3& lo, V3& hi) const;
};

/// Sponza from assets/sponza (false if missing: the benchmark must then
/// report Status::Skipped, never invent data).  Uses the engine loader.
bool loadSponza(SceneData& out, std::string& error);

/// Procedural corpus: one mesh per entry, one identity instance each, laid
/// out side by side (sphere, torus, cube, plane, icosphere).
void proceduralScene(SceneData& out); // `out` must be empty (GpuScene is not copyable)

/// Mesh from raw arrays (constant normals, tangents and uvs).
phosphor::MeshHandle addMesh(SceneData& s, const std::vector<glm::vec3>& pos, const std::vector<u32>& idx);

glm::mat4 instanceMatrix(const phosphor::GPUInstance& inst);

// ---------------------------------------------------------------------------
// GPU scene + acceleration structures
// ---------------------------------------------------------------------------

inline MTL4::BufferRange range(MTL::Buffer* b, u64 offset = 0, u64 length = 0) {
    return MTL4::BufferRange::Make(b->gpuAddress() + offset, length ? length : b->length() - offset);
}

struct GpuGeometry {
    MTL::Buffer* vertices = nullptr; // GPUVertex[] of the whole scene
    MTL::Buffer* indices = nullptr;  // u32[] mesh-local
};

/// Upload the scene geometry.
GpuGeometry uploadGeometry(soc::Context& ctx, const SceneData& s);

struct Blas {
    MTL::AccelerationStructure* as = nullptr;
    MTL4::PrimitiveAccelerationStructureDescriptor* desc = nullptr;
    MTL::AccelerationStructureSizes sizes{};
};

/// A new acceleration structure of `size` bytes (resident, released with
/// the benchmark).
MTL::AccelerationStructure* newAccelerationStructure(soc::Context& ctx, u64 size);

/// Allocate (no build) an opaque BLAS for every mesh.  Each reads `g` in
/// place (vertex range at the mesh's vertexOffset, stride sizeof(GPUVertex)).
std::vector<Blas> allocateBlases(soc::Context& ctx, const SceneData& s, const GpuGeometry& g);

/// Scratch buffer large enough for every build/refit of `blases` (private).
MTL::Buffer* scratchFor(soc::Context& ctx, const std::vector<Blas>& blases);

/// Build every BLAS in one compute encoder (one shared scratch: a barrier
/// AccelerationStructure -> AccelerationStructure between builds).  Returns
/// the span in ms (CommandTimer).
double buildBlases(soc::Context& ctx, std::vector<Blas>& blases, MTL::Buffer* scratch);

#pragma pack(push, 1)
/// == MTL::IndirectAccelerationStructureInstanceDescriptor (72 B packed).
struct InstanceDesc {
    float m[12]; // column-major 4x3
    u32 options, mask, iftOffset, userID;
    MTL::ResourceID blas;
};
#pragma pack(pop)
static_assert(sizeof(InstanceDesc) == sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor));

/// Fill a descriptor from a GPUInstance (column-major 4x4 -> 4x3).
InstanceDesc toInstanceDesc(const phosphor::GPUInstance& inst, MTL::ResourceID blas, u32 userID, u32 options);

struct Tlas {
    MTL::AccelerationStructure* as = nullptr;
    MTL4::InstanceAccelerationStructureDescriptor* desc = nullptr;
    MTL::Buffer* instances = nullptr; // InstanceDesc[capacity], shared
    MTL::Buffer* scratch = nullptr;
};

/// TLAS over `count` indirect instance descriptors (buffer allocated here,
/// filled by the caller).
Tlas allocateTlas(soc::Context& ctx, u32 count);

/// Timed single compute encoder (span ms, empty span subtracted).
double timeEncoder(soc::Context& ctx, const std::function<void(MTL4::ComputeCommandEncoder*)>& fn);

// ---------------------------------------------------------------------------
// Rays and hits (layout shared with shaders/f9_rt.h)
// ---------------------------------------------------------------------------

struct GpuRay {   // 32 B
    float o[3];
    float tmin;
    float d[3];
    float tmax;
};
static_assert(sizeof(GpuRay) == 32);

struct GpuHit {   // 32 B
    float t;      // < 0: miss
    u32 instance; // instance_id (TLAS) or 0
    u32 primitive;
    u32 geometry;
    float u, v;   // triangle barycentrics
    u32 front;    // 1 = front face
    u32 extra;    // kernel-specific (e.g. user id)
};
static_assert(sizeof(GpuHit) == 32);

inline GpuRay toGpu(const Ray& r) {
    return {{float(r.o.x), float(r.o.y), float(r.o.z)}, float(r.tmin), {float(r.d.x), float(r.d.y), float(r.d.z)},
            float(std::min(r.tmax, 3.0e38))};
}

/// Map (instance, geometry, primitive) -> soup index built from a soup.
struct SoupIndex {
    explicit SoupIndex(const TriangleSoup& soup);
    [[nodiscard]] u32 operator()(u32 instance, u32 geometry, u32 primitive) const;
    std::vector<std::vector<std::vector<u32>>> map; // [instance][geometry][primitive]
};

/// Pinhole camera primary rays (row-major pixels, NDC y up like the engine).
std::vector<Ray> cameraRays(V3 eye, V3 target, f64 vfovDeg, u32 width, u32 height);

} // namespace f9
