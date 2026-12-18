// F16-S5: fragment-stage lighting lookups (shadow ray, DDGI irradiance, froxel fog) -- see
// bench/f16_spike/shaders/s5_fragment_lookups.metal for the shader side.
//
// Question: in Metal 4 on this machine, can a forward FRAGMENT function (a) trace one any-hit shadow ray against a TLAS with
// the alpha-test intersection function table bound to the fragment stage, (b) call the engine's giIrradiance unchanged, (c) read
// the froxel fog prefix; does each return the same value as in a compute kernel; and what does each cost?
//
// Method: a full-screen triangle drawn L times (L = 1, 4; depth test off, no blending) with variants base / fog / gi / ray / all
// (function-per-variant, the lookups are the only difference), 1920x1080 RGBA16Float.  Cost of a lookup = variant - base.
// Correctness: the fragment (store variants) writes its raw results to buffers; a compute kernel evaluates the same body at
// the same pixel; the CPU BVH (double) re-traces every sampled shadow ray from the GPU's own float origin.
// Negative controls (each must FAIL): CPU soup with one instance shifted by 1 % of the scene size, a zeroed irradiance
// atlas, a fog grid with one slice's transmittance changed.
#include "f9_common.h"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <unistd.h>

namespace f16s5 {
namespace {

using soc::u32;
using soc::u64;
using soc::u8;
using phosphor::GPUMaterial;
using phosphor::INVALID_TEXTURE_INDEX;

constexpr u32 kW = 1920, kH = 1080;
constexpr u32 kFogX = 64, kFogY = 36, kFogZ = 32;
constexpr u32 kProbeX = 8, kProbeY = 4, kProbeZ = 8;
constexpr u32 kIrrTexels = 8, kDistTexels = 16;
constexpr u32 kProbeGeneration = 7;
constexpr double kBand = 2.0 / 255.0; // ambiguity band around the alpha cutoff (as F9-S5)

struct S5Params {
    phosphor::GPUFogParams fog;
    float sun[3];
    float groundY;
};
static_assert(sizeof(S5Params) == sizeof(phosphor::GPUFogParams) + 16);

struct RtTextureHandle {
    MTL::ResourceID id;
};

// ---------------------------------------------------------------------------
// Shader library: includes expanded textually (F16 dir, src/, shaders/, generated), feature macros prepended.
// ---------------------------------------------------------------------------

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
                std::filesystem::path p = file.parent_path() / rel; // like a real #include "": the including file's directory first
                if (!std::filesystem::exists(p)) p = std::filesystem::path(F16_SHADER_DIR) / rel;
                if (!std::filesystem::exists(p)) p = std::filesystem::path(SOC_SOURCE_DIR) / "src" / rel;
                if (!std::filesystem::exists(p)) p = std::filesystem::path(SOC_SOURCE_DIR) / "shaders" / rel;
                if (!std::filesystem::exists(p)) p = std::filesystem::path(F16_GENERATED_DIR) / rel;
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

MTL::Library* s5Library(soc::Context& ctx, bool gi, bool ray) {
    std::set<std::string> seen;
    std::string src = std::string("#define S5_HAS_GI ") + (gi ? "1" : "0") + "\n#define S5_HAS_RAY " + (ray ? "1" : "0") + "\n";
    expand(std::filesystem::path(F16_SHADER_DIR) / "s5_fragment_lookups.metal", seen, src);
    const std::string name = std::string("f16s5_") + std::to_string(getpid()) + (gi ? "g" : "n") + (ray ? "r" : "n") + ".metal";
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / name;
    {
        std::ofstream o(tmp);
        o << src;
    }
    const char* env = std::getenv("SOC_SHADER_DIR");
    return ctx.library(std::filesystem::relative(tmp, env ? env : SOC_SHADER_DIR).string(), true);
}

// ---------------------------------------------------------------------------
// Scene + camera
// ---------------------------------------------------------------------------

struct Camera {
    glm::vec3 eye{0}, target{0};
    float vfov = 40.0f;
};

struct Footprint {
    float minX = 1e30f, maxX = -1e30f, minZ = 1e30f, maxZ = -1e30f, maxT = 0;
    std::vector<float> viewDepths;
};

struct Matrices {
    glm::mat4 view, inverseVp;
};

Matrices matrices(const Camera& c) {
    const glm::mat4 view = glm::lookAt(c.eye, c.target, glm::vec3(0, 1, 0));
    const glm::mat4 proj = glm::perspectiveRH_ZO(glm::radians(c.vfov), float(kW) / float(kH), 0.1f, 1000.0f);
    return {view, glm::inverse(proj * view)};
}

Footprint footprint(const Camera& c, float groundY) {
    Footprint f;
    const Matrices m = matrices(c);
    for (u32 y = 0; y <= 18; ++y)
        for (u32 x = 0; x <= 32; ++x) {
            const float px = (float(x) / 32.0f) * float(kW - 1) + 0.5f, py = (float(y) / 18.0f) * float(kH - 1) + 0.5f;
            const glm::vec2 ndc = glm::vec2(px, py) * glm::vec2(2.0f, -2.0f) / glm::vec2(float(kW), float(kH)) + glm::vec2(-1, 1);
            const glm::vec4 h = m.inverseVp * glm::vec4(ndc, 1, 1);
            const glm::vec3 ray = glm::normalize(glm::vec3(h) / h.w - c.eye);
            if (!(ray.y < -1e-3f)) continue;
            const float t = (groundY - c.eye.y) / ray.y;
            const glm::vec3 w = c.eye + ray * t;
            f.minX = std::min(f.minX, w.x); f.maxX = std::max(f.maxX, w.x);
            f.minZ = std::min(f.minZ, w.z); f.maxZ = std::max(f.maxZ, w.z);
            f.maxT = std::max(f.maxT, t);
            const float cosv = std::max(1e-5f, -(m.view * glm::vec4(ray, 0)).z);
            f.viewDepths.push_back(t * cosv);
        }
    return f;
}

// The procedural corpus re-laid out as a sun-lit yard: four solids and an alpha-masked checker canopy over a ground plane.
void arrangeProcedural(f9::SceneData& s) {
    const auto place = [&](u32 i, glm::vec3 pos, glm::vec3 scale, float yawDeg) {
        glm::mat4 m = glm::translate(glm::mat4(1.0f), pos);
        m = glm::rotate(m, glm::radians(yawDeg), glm::vec3(0, 1, 0));
        m = glm::scale(m, scale);
        std::memcpy(s.instances[i].modelMatrix, glm::value_ptr(m), sizeof(s.instances[i].modelMatrix));
    };
    place(0, {-4.5f, 1.3f, 0.5f}, glm::vec3(1.0f), 0);
    place(1, {-1.0f, 1.6f, -1.5f}, glm::vec3(1.2f), 0);
    place(2, {2.0f, 0.8f, 1.0f}, glm::vec3(1.6f), 30);
    place(3, {0.0f, 3.6f, 0.0f}, {3.0f, 1.0f, 3.0f}, 0); // 12 x 12 m canopy
    place(4, {4.5f, 1.2f, -1.0f}, glm::vec3(1.2f), 0);
    // Canopy material: base colour alpha 1, cut-off 0.4, 64x64 checker of 8-texel cells (alpha 0 / 255).
    GPUMaterial m{};
    m.baseColor[0] = m.baseColor[1] = m.baseColor[2] = m.baseColor[3] = 1.0f;
    m.baseColorTex = 0;
    m.normalTex = m.metallicRoughnessTex = m.occlusionTex = m.emissiveTex = INVALID_TEXTURE_INDEX;
    m.alphaCutoff = 0.4f;
    m.extensionIndex = phosphor::MATERIAL_EXTENSION_INVALID;
    s.materials.push_back(m);
    s.instances[3].materialIndex = u32(s.materials.size() - 1);
    f9::CpuTexture t;
    t.width = t.height = 64;
    t.sRGB = false;
    t.rgba.resize(64 * 64 * 4);
    for (u32 y = 0; y < 64; ++y)
        for (u32 x = 0; x < 64; ++x) {
            u8* p = &t.rgba[(size_t(y) * 64 + x) * 4];
            p[0] = p[1] = p[2] = 255;
            p[3] = (((x / 8) + (y / 8)) & 1u) ? 255 : 0;
        }
    s.textures.push_back(std::move(t));
}

// ---------------------------------------------------------------------------
// CPU alpha rule (level 0, bilinear, repeat) and checks
// ---------------------------------------------------------------------------

double texelA(const f9::CpuTexture& t, long x, long y) {
    x = ((x % long(t.width)) + long(t.width)) % long(t.width);
    y = ((y % long(t.height)) + long(t.height)) % long(t.height);
    return t.rgba[(size_t(y) * t.width + size_t(x)) * 4 + 3] / 255.0;
}

double bilinearA(const f9::CpuTexture& t, double u, double v) {
    const double x = u * t.width - 0.5, y = v * t.height - 0.5;
    const double fx = std::floor(x), fy = std::floor(y), ax = x - fx, ay = y - fy;
    const long ix = long(fx), iy = long(fy);
    return (texelA(t, ix, iy) * (1 - ax) + texelA(t, ix + 1, iy) * ax) * (1 - ay) +
           (texelA(t, ix, iy + 1) * (1 - ax) + texelA(t, ix + 1, iy + 1) * ax) * ay;
}

struct AlphaRule {
    const f9::SceneData& s;
    const f9::TriangleSoup& soup;
    /// 0 reject, 1 accept, 2 ambiguous.
    [[nodiscard]] int test(u32 tri, double u, double v) const {
        const u32 inst = soup.instance[tri];
        const GPUMaterial& m = s.materials[s.instances[inst].materialIndex];
        if (m.alphaCutoff <= 0.0f) return 1;
        double a = m.baseColor[3];
        const bool textured = m.baseColorTex != INVALID_TEXTURE_INDEX && m.baseColorTex < s.textures.size();
        if (textured) {
            const auto& mi = s.scene.meshInfos()[s.instances[inst].meshIndex];
            const u32 prim = soup.primitive[tri];
            const double w[3] = {1.0 - u - v, u, v};
            double uu = 0, vv = 0;
            for (u32 k = 0; k < 3; ++k) {
                const phosphor::GPUVertex& vx = s.scene.vertices()[mi.vertexOffset + s.scene.indices()[mi.indexOffset + 3 * prim + k]];
                uu += w[k] * double(vx.u);
                vv += w[k] * double(vx.v);
            }
            a *= bilinearA(s.textures[m.baseColorTex], uu, vv);
            if (std::fabs(a - m.alphaCutoff) <= kBand) return 2;
        }
        return a >= double(m.alphaCutoff) ? 1 : 0;
    }
    [[nodiscard]] f9::CpuBvh::Filter strict() const { return [this](u32 t, double, double u, double v) { return test(t, u, v) == 1; }; }
    [[nodiscard]] f9::CpuBvh::Filter loose() const { return [this](u32 t, double, double u, double v) { return test(t, u, v) != 0; }; }
};

// ---------------------------------------------------------------------------
// GPU rig
// ---------------------------------------------------------------------------

struct Diff {
    double maxAbs = 0, maxRel = 0;
    u64 differing = 0, values = 0;
};

Diff diff(const float* a, const float* b, size_t n) {
    Diff d;
    d.values = n;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        const double ad = std::fabs(x - y);
        if (!(ad == 0.0)) ++d.differing;
        d.maxAbs = std::max(d.maxAbs, std::isfinite(ad) ? ad : 1e30);
        d.maxRel = std::max(d.maxRel, std::isfinite(ad) ? ad / std::max({std::fabs(x), std::fabs(y), 1e-4}) : 1e30);
    }
    return d;
}

struct Rig {
    f9::SceneData* sd = nullptr;
    std::string tag;
    f9::GpuGeometry g;
    std::vector<f9::Blas> blases;
    std::vector<int> meshToBlas;
    f9::Tlas tlas;
    MTL::Buffer *materials = nullptr, *texTable = nullptr, *instances = nullptr, *rtMeshes = nullptr, *rtParams = nullptr, *extensions = nullptr;
    MTL::Buffer *params = nullptr, *gridParams = nullptr, *states = nullptr, *cells = nullptr, *integrated = nullptr, *integratedBad = nullptr;
    MTL::Buffer *fragFog = nullptr, *fragGi = nullptr, *fragRay = nullptr, *refFog = nullptr, *refGi = nullptr, *refRay = nullptr;
    MTL::Buffer *inWorld = nullptr, *inNormal = nullptr, *fragPos = nullptr, *refPos = nullptr;
    MTL::Texture *irr = nullptr, *irrZero = nullptr, *mom = nullptr, *color = nullptr;
    MTL4::ArgumentTable* table = nullptr;
    S5Params sp{};
    phosphor::GPUProbeGridParams gp{};
    Footprint foot;
    u32 badSlice = 0;
};

float rnd(u64& s) { return float(soc::xorshift64(s) >> 40) * (1.0f / 16777216.0f); }

MTL::Texture* floatTexture(soc::Context& ctx, MTL::PixelFormat fmt, u32 w, u32 h, u32 channels, const std::vector<float>& data) {
    auto* d = MTL::TextureDescriptor::texture2DDescriptor(fmt, w, h, false);
    d->setUsage(MTL::TextureUsageShaderRead);
    d->setStorageMode(MTL::StorageModeShared);
    MTL::Texture* t = ctx.texture(d);
    t->replaceRegion(MTL::Region::Make2D(0, 0, w, h), 0, data.data(), size_t(w) * channels * 4);
    return t;
}

void buildGpuScene(soc::Context& ctx, Rig& r, const Camera& cam, float groundY, const float sun[3]) {
    f9::SceneData& s = *r.sd;
    r.g = f9::uploadGeometry(ctx, s);
    // Per-mesh BLAS: opaque geometry unless the mesh's (single) material is alpha-masked (F9-S5 strategy A).
    const u32 meshes = s.scene.getMeshCount();
    std::vector<u32> meshMaterial(meshes, ~0u);
    for (const auto& i : s.instances) {
        u32& mm = meshMaterial[i.meshIndex];
        if (mm != ~0u && mm != i.materialIndex) throw soc::BenchError("mesh used with two materials");
        mm = i.materialIndex;
    }
    r.meshToBlas.assign(meshes, -1);
    for (u32 m = 0; m < meshes; ++m) {
        if (meshMaterial[m] == ~0u) continue;
        f9::BlasOptions o;
        o.opaque = !(s.materials[meshMaterial[m]].alphaCutoff > 0.0f);
        f9::Blas bl;
        bl.desc = f9::blasDescriptor(ctx, s, r.g, m, o);
        bl.sizes = ctx.device()->accelerationStructureSizes(bl.desc);
        bl.as = f9::newAccelerationStructure(ctx, bl.sizes.accelerationStructureSize, f9::AsPlacement::Device);
        bl.triangles = s.meshTriangles(m);
        r.meshToBlas[m] = int(r.blases.size());
        r.blases.push_back(bl);
    }
    ctx.commitResidency();
    f9::buildBlases(ctx, r.blases, f9::scratchFor(ctx, r.blases));
    r.tlas = f9::allocateTlas(ctx, u32(s.instances.size()), MTL::AccelerationStructureUsageNone, f9::AsPlacement::Device);
    auto* d = static_cast<f9::InstanceDesc*>(r.tlas.instances->contents());
    for (u32 i = 0; i < s.instances.size(); ++i)
        d[i] = f9::toInstanceDesc(s.instances[i], r.blases[size_t(r.meshToBlas[s.instances[i].meshIndex])].as->gpuResourceID(), i, 0);
    f9::timeEncoder(ctx, [&](MTL4::ComputeCommandEncoder* e) { e->buildAccelerationStructure(r.tlas.as, r.tlas.desc, f9::range(r.tlas.scratch)); });

    // Engine-layout buffers read by rt_alpha_lite (see the ABI comment of shaders/rt_common.h).
    r.materials = ctx.buffer(std::max<size_t>(s.materials.size(), 1) * sizeof(GPUMaterial));
    std::memcpy(r.materials->contents(), s.materials.data(), s.materials.size() * sizeof(GPUMaterial));
    r.instances = ctx.buffer(std::max<size_t>(s.instances.size(), 1) * sizeof(phosphor::GPUInstance));
    std::memcpy(r.instances->contents(), s.instances.data(), s.instances.size() * sizeof(phosphor::GPUInstance));
    r.rtMeshes = ctx.buffer(std::max<size_t>(meshes, 1) * sizeof(phosphor::GPURtMesh));
    auto* rm = static_cast<phosphor::GPURtMesh*>(r.rtMeshes->contents());
    for (u32 m = 0; m < meshes; ++m) {
        const auto& mi = s.scene.meshInfos()[m];
        rm[m] = {};
        rm[m].vertexOffset = mi.vertexOffset;
        rm[m].indexOffset = mi.indexOffset;
        rm[m].indexCount = mi.indexCount;
    }
    r.rtParams = ctx.buffer(sizeof(phosphor::GPURtParams));
    phosphor::GPURtParams rp{};
    rp.slotCount = u32(s.instances.size());
    rp.meshCount = meshes;
    rp.materialCount = u32(s.materials.size());
    std::memcpy(r.rtParams->contents(), &rp, sizeof rp);
    r.extensions = ctx.buffer(256);
    std::memset(r.extensions->contents(), 0, 256);
    r.texTable = ctx.buffer(std::max<size_t>(s.textures.size(), 1) * sizeof(MTL::ResourceID));
    std::memset(r.texTable->contents(), 0, r.texTable->length());
    for (const GPUMaterial& m : s.materials) {
        if (!(m.alphaCutoff > 0.0f) || m.baseColorTex == INVALID_TEXTURE_INDEX || m.baseColorTex >= s.textures.size()) continue;
        auto* slot = static_cast<MTL::ResourceID*>(r.texTable->contents()) + m.baseColorTex;
        if (slot->_impl != 0) continue;
        const f9::CpuTexture& t = s.textures[m.baseColorTex];
        auto* td = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA8Unorm, t.width, t.height, false);
        td->setUsage(MTL::TextureUsageShaderRead);
        td->setStorageMode(MTL::StorageModeShared);
        MTL::Texture* tex = ctx.texture(td);
        tex->replaceRegion(MTL::Region::Make2D(0, 0, t.width, t.height), 0, t.rgba.data(), t.width * 4);
        *slot = tex->gpuResourceID();
    }

    // Camera, fog grid and probe grid.
    const Matrices mat = matrices(cam);
    r.foot = footprint(cam, groundY);
    phosphor::GPUFogParams& fp = r.sp.fog;
    std::memcpy(fp.inverseViewProjection, glm::value_ptr(mat.inverseVp), 64);
    std::memcpy(fp.view, glm::value_ptr(mat.view), 64);
    fp.gridX = kFogX; fp.gridY = kFogY; fp.gridZ = kFogZ;
    fp.outputWidth = kW; fp.outputHeight = kH;
    fp.nearDistance = 0.1f;
    fp.farDistance = std::max(10.0f, 1.5f * r.foot.maxT);
    fp.cameraPosition[0] = cam.eye.x; fp.cameraPosition[1] = cam.eye.y; fp.cameraPosition[2] = cam.eye.z;
    fp.slotCount = u32(s.instances.size());
    std::memcpy(r.sp.sun, sun, 12);
    r.sp.groundY = groundY;
    r.params = ctx.buffer(sizeof(S5Params));
    std::memcpy(r.params->contents(), &r.sp, sizeof r.sp);

    u64 seed = 0x1F16A5C0FFEEull;
    const u32 cellCount = kFogX * kFogY * kFogZ;
    r.cells = ctx.buffer(size_t(cellCount) * sizeof(phosphor::GPUFogCell));
    r.integrated = ctx.buffer(size_t(cellCount) * sizeof(phosphor::GPUFogIntegrated));
    r.integratedBad = ctx.buffer(size_t(cellCount) * sizeof(phosphor::GPUFogIntegrated));
    auto* cells = static_cast<phosphor::GPUFogCell*>(r.cells->contents());
    auto* integ = static_cast<phosphor::GPUFogIntegrated*>(r.integrated->contents());
    for (u32 i = 0; i < cellCount; ++i) {
        phosphor::GPUFogCell c{};
        c.extinction = 0.002f + 0.05f * rnd(seed);
        for (float& v : c.source) v = 0.2f * rnd(seed);
        c.valid = 1; c.age = 1;
        cells[i] = c;
    }
    for (u32 y = 0; y < kFogY; ++y)
        for (u32 x = 0; x < kFogX; ++x) {
            float L[3] = {0, 0, 0}, T = 1;
            for (u32 z = 0; z < kFogZ; ++z) {
                T *= 0.88f + 0.11f * rnd(seed);
                for (float& v : L) v += T * 0.05f * rnd(seed);
                phosphor::GPUFogIntegrated o{};
                o.radiance[0] = L[0]; o.radiance[1] = L[1]; o.radiance[2] = L[2]; o.transmittance = T;
                integ[(z * kFogY + y) * kFogX + x] = o;
            }
        }
    std::memcpy(r.integratedBad->contents(), integ, r.integrated->length());
    // The negative control changes the slice just before the median view depth (fogPrefix reads slice z-1 of a pixel in slice z).
    {
        std::vector<float> dz = r.foot.viewDepths;
        std::sort(dz.begin(), dz.end());
        const float vd = dz.empty() ? fp.nearDistance * 2 : dz[dz.size() / 2];
        const u32 z = std::min(u32(std::log(vd / fp.nearDistance) / std::log(fp.farDistance / fp.nearDistance) * kFogZ), kFogZ - 1);
        r.badSlice = std::max(1u, z) - 1u;
        auto* bad = static_cast<phosphor::GPUFogIntegrated*>(r.integratedBad->contents());
        for (u32 y = 0; y < kFogY; ++y)
            for (u32 x = 0; x < kFogX; ++x) bad[(r.badSlice * kFogY + y) * kFogX + x].transmittance *= 0.5f;
    }

    // DDGI: 8 x 4 x 8 probes, all active, current generation, age > 0; random valid atlases.
    phosphor::GPUProbeGridParams& g = r.gp;
    g = {};
    const float marginX = 1.0f, marginZ = 1.0f;
    g.origin[0] = r.foot.minX - marginX; g.origin[1] = groundY - 0.5f; g.origin[2] = r.foot.minZ - marginZ;
    g.spacing[0] = (r.foot.maxX - r.foot.minX + 2 * marginX) * 1.002f / float(kProbeX - 1);
    g.spacing[1] = 1.0f;
    g.spacing[2] = (r.foot.maxZ - r.foot.minZ + 2 * marginZ) * 1.002f / float(kProbeZ - 1);
    g.maxDistance = 100.0f;
    g.hysteresis = 0.97f;
    g.countX = kProbeX; g.countY = kProbeY; g.countZ = kProbeZ; g.raysPerProbe = 64;
    g.irradianceTexels = kIrrTexels; g.distanceTexels = kDistTexels;
    g.generation = kProbeGeneration;
    g.normalBias = 0.2f;
    g.slotCount = u32(s.instances.size());
    r.gridParams = ctx.buffer(sizeof(g));
    std::memcpy(r.gridParams->contents(), &g, sizeof g);
    const u32 probes = kProbeX * kProbeY * kProbeZ;
    r.states = ctx.buffer(size_t(probes) * sizeof(phosphor::GPUProbeState));
    auto* st = static_cast<phosphor::GPUProbeState*>(r.states->contents());
    for (u32 i = 0; i < probes; ++i) {
        st[i] = {};
        for (float& v : st[i].offset) v = (rnd(seed) - 0.5f) * 0.4f;
        st[i].state = phosphor::GI_PROBE_ACTIVE;
        st[i].generation = kProbeGeneration;
        st[i].age = 3;
    }
    const u32 iw = kProbeX * (kIrrTexels + 2), ih = kProbeY * kProbeZ * (kIrrTexels + 2);
    const u32 mw = kProbeX * (kDistTexels + 2), mh = kProbeY * kProbeZ * (kDistTexels + 2);
    std::vector<float> irr(size_t(iw) * ih * 4), mom(size_t(mw) * mh * 2);
    for (size_t i = 0; i < irr.size(); i += 4) {
        irr[i] = 2.0f * rnd(seed); irr[i + 1] = 2.0f * rnd(seed); irr[i + 2] = 2.0f * rnd(seed); irr[i + 3] = 1.0f;
    }
    for (size_t i = 0; i < mom.size(); i += 2) {
        const float m = 0.5f + 6.0f * rnd(seed);
        mom[i] = m;
        mom[i + 1] = m * m + 2.0f * rnd(seed); // mean of squares >= square of the mean
    }
    r.irr = floatTexture(ctx, MTL::PixelFormatRGBA32Float, iw, ih, 4, irr);
    r.irrZero = floatTexture(ctx, MTL::PixelFormatRGBA32Float, iw, ih, 4, std::vector<float>(irr.size(), 0.0f));
    r.mom = floatTexture(ctx, MTL::PixelFormatRG32Float, mw, mh, 2, mom);

    const size_t outBytes = size_t(kW) * kH * 16;
    for (MTL::Buffer** b : {&r.fragFog, &r.fragGi, &r.fragRay, &r.refFog, &r.refGi, &r.refRay, &r.inWorld, &r.inNormal, &r.fragPos, &r.refPos}) *b = ctx.buffer(outBytes);
    auto* td = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA16Float, kW, kH, false);
    td->setUsage(MTL::TextureUsageRenderTarget);
    td->setStorageMode(MTL::StorageModePrivate);
    r.color = ctx.texture(td);

    auto* ad = MTL4::ArgumentTableDescriptor::alloc()->init();
    ad->setMaxBufferBindCount(14);
    ad->setMaxTextureBindCount(2);
    NS::Error* err = nullptr;
    r.table = ctx.device()->newArgumentTable(ad, &err);
    ad->release();
    if (!r.table) throw soc::BenchError("argument table unavailable");
    ctx.keep(r.table);
    ctx.commitResidency();
}

struct Ift {
    MTL::IntersectionFunctionTable* table = nullptr;
    std::string error;
};

void fillIft(soc::Context& ctx, const Rig& r, MTL::IntersectionFunctionTable* t) {
    t->setBuffer(r.materials, 0, 0);
    t->setBuffer(r.texTable, 0, 1);
    t->setBuffer(r.g.vertices, 0, 2);
    t->setBuffer(r.g.indices, 0, 3);
    t->setBuffer(r.instances, 0, 4);
    t->setBuffer(r.rtMeshes, 0, 5);
    t->setBuffer(r.rtParams, 0, 6);
    t->setBuffer(r.extensions, 0, 7);
    ctx.adopt(t);
}

MTL::IntersectionFunctionTable* renderIft(soc::Context& ctx, const Rig& r, MTL::RenderPipelineState* pso, std::string& err) {
    auto* d = MTL::IntersectionFunctionTableDescriptor::alloc()->init();
    d->setFunctionCount(1);
    MTL::IntersectionFunctionTable* t = pso->newIntersectionFunctionTable(d, MTL::RenderStageFragment);
    d->release();
    if (!t) { err = "RenderPipelineState::newIntersectionFunctionTable(RenderStageFragment) returned null"; return nullptr; }
    MTL::FunctionHandle* h = pso->functionHandle(NS::String::string("rt_alpha_lite", NS::UTF8StringEncoding), MTL::RenderStageFragment);
    if (!h) { err = "RenderPipelineState::functionHandle(rt_alpha_lite, RenderStageFragment) returned null"; return nullptr; }
    t->setFunction(h, 0);
    fillIft(ctx, r, t);
    return t;
}

MTL::IntersectionFunctionTable* computeIft(soc::Context& ctx, const Rig& r, MTL::ComputePipelineState* pso, std::string& err) {
    auto* d = MTL::IntersectionFunctionTableDescriptor::alloc()->init();
    d->setFunctionCount(1);
    MTL::IntersectionFunctionTable* t = pso->newIntersectionFunctionTable(d);
    d->release();
    if (!t) { err = "ComputePipelineState::newIntersectionFunctionTable returned null"; return nullptr; }
    MTL::FunctionHandle* h = pso->functionHandle(NS::String::string("rt_alpha_lite", NS::UTF8StringEncoding));
    if (!h) { err = "ComputePipelineState::functionHandle(rt_alpha_lite) returned null"; return nullptr; }
    t->setFunction(h, 0);
    fillIft(ctx, r, t);
    return t;
}

MTL::RenderPipelineState* renderPipeline(soc::Context& ctx, MTL::Library* lib, const std::string& frag, bool linkRay, std::string& err) {
    auto* d = MTL4::RenderPipelineDescriptor::alloc()->init();
    d->setVertexFunctionDescriptor(ctx.function(lib, "s5_vs"));
    d->setFragmentFunctionDescriptor(ctx.function(lib, frag));
    d->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatRGBA16Float);
    if (linkRay) {
        auto* sl = MTL4::StaticLinkingDescriptor::alloc()->init();
        sl->setFunctionDescriptors(NS::Array::array(ctx.function(lib, "rt_alpha_lite")));
        ctx.keep(sl);
        d->setFragmentStaticLinkingDescriptor(sl);
    }
    MTL::RenderPipelineState* p = nullptr;
    try {
        p = ctx.render(d);
    } catch (const soc::BenchError& e) {
        err = e.what();
    }
    d->release();
    return p;
}

void bindAll(const Rig& r, MTL::IntersectionFunctionTable* ift) {
    MTL4::ArgumentTable* t = r.table;
    t->setAddress(r.params->gpuAddress(), 0);
    t->setAddress(r.gridParams->gpuAddress(), 1);
    t->setAddress(r.states->gpuAddress(), 2);
    t->setAddress(r.cells->gpuAddress(), 3);
    t->setAddress(r.integrated->gpuAddress(), 4);
    t->setResource(r.tlas.as->gpuResourceID(), 5);
    if (ift) t->setResource(ift->gpuResourceID(), 6);
    t->setAddress(r.instances->gpuAddress(), 7);
    t->setTexture(r.irr->gpuResourceID(), 0);
    t->setTexture(r.mom->gpuResourceID(), 1);
}

void encodeDraw(const Rig& r, MTL4::CommandBuffer* cmd, MTL::RenderPipelineState* pso, u32 layers) {
    MTL4::RenderPassDescriptor* pd = MTL4::RenderPassDescriptor::alloc()->init();
    auto* c = pd->colorAttachments()->object(0);
    c->setTexture(r.color);
    c->setLoadAction(MTL::LoadActionClear);
    c->setStoreAction(MTL::StoreActionStore);
    c->setClearColor(MTL::ClearColor::Make(0, 0, 0, 0));
    MTL4::RenderCommandEncoder* re = cmd->renderCommandEncoder(pd);
    pd->release();
    re->setRenderPipelineState(pso);
    re->setArgumentTable(r.table, MTL::RenderStageVertex | MTL::RenderStageFragment);
    re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3), NS::UInteger(layers));
    re->endEncoding();
}

void setOutputs(const Rig& r, MTL::Buffer* fog, MTL::Buffer* gi, MTL::Buffer* ray, MTL::Buffer* pos = nullptr) {
    r.table->setAddress(r.inWorld->gpuAddress(), 11);
    r.table->setAddress(r.inNormal->gpuAddress(), 12);
    r.table->setAddress((pos ? pos : r.fragPos)->gpuAddress(), 13);
    r.table->setAddress(fog->gpuAddress(), 8);
    r.table->setAddress(gi->gpuAddress(), 9);
    r.table->setAddress(ray->gpuAddress(), 10);
}

void fillSentinel(MTL::Buffer* b) {
    auto* p = static_cast<float*>(b->contents());
    for (size_t i = 0; i < b->length() / 4; ++i) p[i] = -777.0f;
}

double timeDraw(soc::Context& ctx, const Rig& r, MTL::RenderPipelineState* pso, u32 layers) {
    soc::CommandTimer t(ctx);
    encodeDraw(r, t.begin(), pso, layers);
    return t.finish() - ctx.emptySpanMs();
}

void runFragment(soc::Context& ctx, const Rig& r, MTL::RenderPipelineState* pso, MTL::Buffer* fog, MTL::Buffer* gi, MTL::Buffer* ray) {
    fillSentinel(fog);
    fillSentinel(gi);
    fillSentinel(ray);
    fillSentinel(r.fragPos);
    setOutputs(r, fog, gi, ray, r.fragPos);
    MTL4::CommandBuffer* cmd = ctx.beginCommands();
    encodeDraw(r, cmd, pso, 1);
    ctx.submit();
}

void runReference(soc::Context& ctx, const Rig& r, MTL::ComputePipelineState* pso, MTL::ComputePipelineState* inputs) {
    fillSentinel(r.refFog);
    fillSentinel(r.refGi);
    fillSentinel(r.refRay);
    fillSentinel(r.refPos);
    setOutputs(r, r.refFog, r.refGi, r.refRay, r.refPos);
    MTL4::CommandBuffer* cmd = ctx.beginCommands();
    MTL4::ComputeCommandEncoder* ce = cmd->computeCommandEncoder();
    ce->setArgumentTable(r.table);
    ce->setComputePipelineState(inputs);
    ce->dispatchThreads(MTL::Size::Make(kW, kH, 1), MTL::Size::Make(8, 8, 1));
    ce->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    ce->setComputePipelineState(pso);
    ce->dispatchThreads(MTL::Size::Make(kW, kH, 1), MTL::Size::Make(8, 8, 1));
    ce->endEncoding();
    ctx.submit();
}

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char b[512];
    va_list a;
    va_start(a, f);
    std::vsnprintf(b, sizeof b, f, a);
    va_end(a);
    return b;
}

// ---------------------------------------------------------------------------
// One scene
// ---------------------------------------------------------------------------

struct Outcome {
    bool possible[3] = {false, false, false}; // fog, gi, ray: fragment results obtained
    bool matches[3] = {true, true, true};
};

void runScene(soc::Context& ctx, soc::Report& rep, Rig& r, MTL::Library* lib, bool hasGi, bool hasRay, const std::string& libErr, Outcome& out) {
    const std::string tag = r.tag;
    const u32 pixels = kW * kH;
    const std::string stage[3] = {"fog", "gi", "ray"};

    // Pipelines.  Each lookup has its own store variant (checked) and timing variant.
    struct Variant { std::string name; u32 mask; };
    const std::vector<Variant> all = {{"base", 0}, {"fog", 1}, {"gi", 2}, {"ray", 4}, {"all", 7}};
    std::map<std::string, MTL::RenderPipelineState*> timing, store;
    std::map<std::string, MTL::IntersectionFunctionTable*> ifts;
    std::map<std::string, std::string> errors;
    const auto usable = [&](u32 mask) { return ((mask & 2) == 0 || hasGi) && ((mask & 4) == 0 || hasRay); };
    for (const Variant& v : all) {
        if (!usable(v.mask)) continue;
        std::string err;
        const bool ray = (v.mask & 4) != 0;
        MTL::RenderPipelineState* p = renderPipeline(ctx, lib, fmt("s5_frag_m%u_s0", v.mask), ray, err);
        if (p && ray) {
            std::string e2;
            ifts["t_" + v.name] = renderIft(ctx, r, p, e2);
            if (!ifts["t_" + v.name]) { err = e2; p = nullptr; }
        }
        if (p) timing[v.name] = p; else errors["timing." + v.name] = err;
        if (v.mask == 0) continue;
        std::string err2;
        MTL::RenderPipelineState* q = renderPipeline(ctx, lib, fmt("s5_frag_m%u_s1", v.mask), ray, err2);
        if (q && ray) {
            std::string e3;
            ifts["s_" + v.name] = renderIft(ctx, r, q, e3);
            if (!ifts["s_" + v.name]) { err2 = e3; q = nullptr; }
        }
        if (q) store[v.name] = q; else errors["store." + v.name] = err2;
    }
    for (const auto& [k, e] : errors) rep.note(tag + " pipeline " + k + ": " + e);

    // Reference kernel (all enabled lookups).
    MTL::ComputePipelineState* ref = nullptr;
    MTL::IntersectionFunctionTable* refIft = nullptr;
    MTL::ComputePipelineState* inputsPso = nullptr;
    try {
        inputsPso = f9::linkedPipeline(ctx, lib, "s5_inputs", {});
        ref = f9::linkedPipeline(ctx, lib, "s5_ref", hasRay ? std::vector<std::string>{"rt_alpha_lite"} : std::vector<std::string>{});
        std::string e;
        if (hasRay) { refIft = computeIft(ctx, r, ref, e); if (!refIft) rep.note(tag + " compute IFT: " + e); }
    } catch (const soc::BenchError& e) {
        rep.note(tag + " compute reference pipeline: " + e.what());
    }
    ctx.commitResidency();

    // ---- Correctness ----
    std::vector<float> refFog, refGi, refRay;
    if (ref && inputsPso && (!hasRay || refIft)) {
        bindAll(r, refIft);
        runReference(ctx, r, ref, inputsPso);
        refFog.assign(static_cast<float*>(r.refFog->contents()), static_cast<float*>(r.refFog->contents()) + size_t(pixels) * 4);
        refGi.assign(static_cast<float*>(r.refGi->contents()), static_cast<float*>(r.refGi->contents()) + size_t(pixels) * 4);
        refRay.assign(static_cast<float*>(r.refRay->contents()), static_cast<float*>(r.refRay->contents()) + size_t(pixels) * 4);
        // Content summaries (a comparison of two zero buffers would prove nothing).
        u64 nonzeroGi = 0, lit = 0, valid = 0;
        double meanT = 0;
        for (u32 i = 0; i < pixels; ++i) {
            const bool v = refFog[size_t(i) * 4 + 3] != 0.0f || refRay[size_t(i) * 4] != 0.0f || refRay[size_t(i) * 4 + 1] != 0.0f || refRay[size_t(i) * 4 + 2] != 0.0f ||
                           refGi[size_t(i) * 4] != 0.0f;
            valid += v;
            nonzeroGi += refGi[size_t(i) * 4] != 0.0f || refGi[size_t(i) * 4 + 1] != 0.0f || refGi[size_t(i) * 4 + 2] != 0.0f;
            lit += refRay[size_t(i) * 4] > 0.5f;
            meanT += refFog[size_t(i) * 4 + 3];
        }
        rep.value(tag + ".ref.nonzero_gi_fraction", "ratio", double(nonzeroGi) / pixels, {}, true);
        rep.value(tag + ".ref.lit_fraction", "ratio", double(lit) / pixels, {}, true);
        rep.value(tag + ".ref.mean_fog_transmittance", "ratio", meanT / pixels, {}, true);
        (void)valid;
    } else {
        rep.note(tag + ": no compute reference available, fragment results not compared");
    }

    const char* what[3] = {"fog", "gi", "ray"};
    MTL::Buffer* fragBuf[3] = {r.fragFog, r.fragGi, r.fragRay};
    const std::vector<float>* refs[3] = {&refFog, &refGi, &refRay};
    MTL::Buffer* scratchOut[3] = {r.fragFog, r.fragGi, r.fragRay};
    (void)scratchOut;
    std::vector<float> fragRayCopy;
    for (int k = 0; k < 3; ++k) {
        auto it = store.find(what[k]);
        if (it == store.end()) continue;
        if (refs[k]->empty()) continue;
        try {
            bindAll(r, ifts.count(std::string("s_") + what[k]) ? ifts[std::string("s_") + what[k]] : nullptr);
            runFragment(ctx, r, it->second, r.fragFog, r.fragGi, r.fragRay);
        } catch (const soc::BenchError& e) {
            rep.note(tag + " fragment " + what[k] + " run: " + e.what());
            continue;
        }
        {
            // The stage's own analytic inputs (fragment) against the compute prepass's: the only place where the stage may matter.
            const Diff dp = diff(static_cast<float*>(r.fragPos->contents()), static_cast<float*>(r.inWorld->contents()), size_t(pixels) * 4);
            if (k == 0) {
                rep.value(tag + ".analytic_inputs.fragment_vs_compute.max_abs", "abs", dp.maxAbs, {}, false);
                rep.value(tag + ".analytic_inputs.fragment_vs_compute.differing_values", "count", double(dp.differing), {{"values", double(dp.values)}}, false);
                ctx.log("F16-S5 %s analytic pixel inputs (world, view depth): fragment vs compute max_abs %.3g differing %llu / %llu", tag.c_str(), dp.maxAbs,
                        static_cast<unsigned long long>(dp.differing), static_cast<unsigned long long>(dp.values));
            }
        }
        const float* frag = static_cast<float*>(fragBuf[k]->contents());
        const Diff d = diff(frag, refs[k]->data(), size_t(pixels) * 4);
        if (k == 2) fragRayCopy.assign(frag, frag + size_t(pixels) * 4);
        out.possible[k] = true;
        out.matches[k] = d.maxRel < 1e-3 && d.maxAbs < 1e-3;
        rep.value(tag + ".fragment_vs_compute." + what[k] + ".max_abs", "abs", d.maxAbs, {}, false);
        rep.value(tag + ".fragment_vs_compute." + what[k] + ".max_rel", "ratio", d.maxRel, {}, false);
        rep.value(tag + ".fragment_vs_compute." + what[k] + ".differing_values", "count", double(d.differing), {{"values", double(d.values)}}, false);
        ctx.log("F16-S5 %s %s: fragment vs compute max_abs %.3g max_rel %.3g differing %llu / %llu", tag.c_str(), what[k], d.maxAbs, d.maxRel,
                static_cast<unsigned long long>(d.differing), static_cast<unsigned long long>(d.values));
        if (!out.matches[k]) rep.note(tag + " " + what[k] + ": fragment and compute DIFFER (max_abs " + std::to_string(d.maxAbs) + ")");
    }

    // ---- Negative controls (b) and (c): a changed input must change the fragment result vs the reference ----
    if (store.count("gi") && !refGi.empty()) {
        r.table->setTexture(r.irrZero->gpuResourceID(), 0);
        try {
            bindAll(r, nullptr);
            r.table->setTexture(r.irrZero->gpuResourceID(), 0);
            runFragment(ctx, r, store["gi"], r.fragFog, r.fragGi, r.fragRay);
            const Diff d = diff(static_cast<float*>(r.fragGi->contents()), refGi.data(), size_t(pixels) * 4);
            rep.negative(d.maxAbs > 1e-2, tag + " (b) zeroed irradiance atlas vs random-atlas reference: max_abs " + std::to_string(d.maxAbs) + (d.maxAbs > 1e-2 ? " (detected)" : " (NOT detected)"));
            rep.value(tag + ".negative.gi_zero_atlas.max_abs", "abs", d.maxAbs, {}, true);
        } catch (const soc::BenchError& e) {
            rep.note(tag + " negative (b) failed to run: " + e.what());
        }
    }
    if (store.count("fog") && !refFog.empty()) {
        try {
            bindAll(r, nullptr);
            r.table->setAddress(r.integratedBad->gpuAddress(), 4);
            runFragment(ctx, r, store["fog"], r.fragFog, r.fragGi, r.fragRay);
            const Diff d = diff(static_cast<float*>(r.fragFog->contents()), refFog.data(), size_t(pixels) * 4);
            rep.negative(d.maxAbs > 1e-3, tag + " (c) fog slice " + std::to_string(r.badSlice) + " transmittance halved vs reference: max_abs " + std::to_string(d.maxAbs) + (d.maxAbs > 1e-3 ? " (detected)" : " (NOT detected)"));
            rep.value(tag + ".negative.fog_slice.max_abs", "abs", d.maxAbs, {}, true);
        } catch (const soc::BenchError& e) {
            rep.note(tag + " negative (c) failed to run: " + e.what());
        }
    }

    // ---- CPU check of the shadow rays (a), from the GPU's own float origins ----
    if (!refRay.empty() && out.possible[2] && !fragRayCopy.empty()) {
        const f9::TriangleSoup soup = r.sd->soup();
        const f9::CpuBvh bvh(soup);
        const AlphaRule rule{*r.sd, soup};
        const u32 stride = ctx.quick() ? 8 : 2;
        // Negative control (a): the same GPU results against a soup with the most blocking instance shifted by 1 % of the scene size.
        f9::V3 lo, hi;
        r.sd->bounds(lo, hi);
        const double sceneSize = f9::length(hi - lo);
        std::vector<u32> samples;
        for (u32 y = 0; y < kH; y += stride)
            for (u32 x = 0; x < kW; x += stride) samples.push_back(y * kW + x);
        const f9::V3 sun{r.sp.sun[0], r.sp.sun[1], r.sp.sun[2]};
        auto rayOf = [&](u32 i) {
            const float* o = &refRay[size_t(i) * 4];
            return f9::Ray{{o[1], o[2], o[3]}, sun, 0.0, 1000.0};
        };
        // Which instance is the sole blocker of most sampled rays?  (cheap: ~4096 samples)
        std::vector<u32> blockCount(r.sd->instances.size(), 0);
        for (u32 j = 0; j < samples.size(); j += std::max<u32>(1, u32(samples.size() / 4096))) {
            const u32 i = samples[j];
            if (refRay[size_t(i) * 4] > 0.5f || (refRay[size_t(i) * 4 + 1] == 0 && refRay[size_t(i) * 4 + 2] == 0 && refRay[size_t(i) * 4 + 3] == 0)) continue;
            const f9::CpuHit h = bvh.nearest(rayOf(i), rule.strict());
            if (!h.hit()) continue;
            // Count only SOLE blockers: the ray is free once that instance is removed (a doubly occluded ray proves nothing).
            const u32 blocker = soup.instance[h.tri];
            const auto strict = rule.strict();
            const bool freeWithout = !bvh.any(rayOf(i), [&](u32 tri, double t, double u, double v) { return soup.instance[tri] != blocker && strict(tri, t, u, v); });
            if (freeWithout) blockCount[blocker]++;
        }
        const u32 shiftedInstance = u32(std::max_element(blockCount.begin(), blockCount.end()) - blockCount.begin());
        f9::TriangleSoup shifted = soup;
        for (u32 t = 0; t < shifted.count(); ++t)
            if (shifted.instance[t] == shiftedInstance)
                for (u32 k = 0; k < 3; ++k) {
                    const double d = 0.01 * sceneSize / std::sqrt(3.0); // diagonal: a shift along a wall's own plane would change nothing
                    shifted.v[3 * t + k] = shifted.v[3 * t + k] + f9::V3{d, d, d};
                }
        const f9::CpuBvh bvhShifted(shifted);
        const AlphaRule ruleShifted{*r.sd, shifted};
        std::vector<u8> disagree(samples.size(), 0), ambiguous(samples.size(), 0), shiftedDisagree(samples.size(), 0), skipped(samples.size(), 0);
        f9::parallelFor(u32(samples.size()), [&](u32 j) {
            const u32 i = samples[j];
            const float* o = &refRay[size_t(i) * 4];
            if (o[1] == 0 && o[2] == 0 && o[3] == 0) { skipped[j] = 1; return; } // sky pixel: no ray
            const f9::Ray ray = rayOf(i);
            const bool gpuBlocked = fragRayCopy[size_t(i) * 4] < 0.5f;
            const bool a = bvh.any(ray, rule.strict()), b = bvh.any(ray, rule.loose());
            if (a != b) { ambiguous[j] = 1; return; }
            disagree[j] = a != gpuBlocked;
            const bool c = bvhShifted.any(ray, ruleShifted.strict()), e = bvhShifted.any(ray, ruleShifted.loose());
            if (c == e) shiftedDisagree[j] = c != gpuBlocked;
        });
        u64 rays = 0, wrong = 0, amb = 0, wrongShifted = 0;
        for (size_t j = 0; j < samples.size(); ++j) {
            if (skipped[j]) continue;
            ++rays;
            wrong += disagree[j];
            amb += ambiguous[j];
            wrongShifted += shiftedDisagree[j];
        }
        rep.value(tag + ".cpu_check.rays", "count", double(rays), {{"stride", double(stride)}}, true);
        rep.value(tag + ".cpu_check.disagreeing", "count", double(wrong), {}, false);
        rep.value(tag + ".cpu_check.ambiguous", "count", double(amb), {}, false);
        rep.value(tag + ".cpu_check.shifted_soup_disagreeing", "count", double(wrongShifted), {{"instance", double(shiftedInstance)}, {"shift_m", 0.01 * sceneSize}}, true);
        rep.negative(wrongShifted > wrong + 10, tag + " (a) soup with instance " + std::to_string(shiftedInstance) + " shifted 1% of the scene size: " + std::to_string(wrongShifted) + " disagreeing rays vs " + std::to_string(wrong) + " for the true soup" + (wrongShifted > wrong + 10 ? " (detected)" : " (NOT detected)"));
        ctx.log("F16-S5 %s CPU check: %llu rays, %llu disagree, %llu ambiguous; shifted soup %llu disagree", tag.c_str(),
                static_cast<unsigned long long>(rays), static_cast<unsigned long long>(wrong), static_cast<unsigned long long>(amb), static_cast<unsigned long long>(wrongShifted));
        if (wrong > 0) rep.note(tag + ": " + std::to_string(wrong) + " shadow rays disagree with the CPU BVH (of " + std::to_string(rays) + ")");
    }

    // ---- Cost ----
    if (timing.find("base") == timing.end()) {
        rep.note(tag + ": no base pipeline, costs not measured");
        return;
    }
    ctx.warmUp();
    std::map<std::string, soc::Stats> stats[2];
    const u32 layerSet[2] = {1, 4};
    for (int li = 0; li < 2; ++li) {
        const u32 L = layerSet[li];
        for (const Variant& v : all) {
            auto it = timing.find(v.name);
            if (it == timing.end()) continue;
            bindAll(r, ifts.count("t_" + v.name) ? ifts["t_" + v.name] : nullptr);
            setOutputs(r, r.fragFog, r.fragGi, r.fragRay);
            try {
                timeDraw(ctx, r, it->second, L); // warm this pipeline
                ctx.keepWarm(20.0);
                stats[li][v.name] = ctx.measure([&] { return timeDraw(ctx, r, it->second, L); });
            } catch (const soc::BenchError& e) {
                rep.note(tag + " timing " + v.name + " L" + std::to_string(L) + ": " + e.what());
                continue;
            }
            rep.metric(tag + ".ms." + v.name + ".L" + std::to_string(L), "ms", stats[li][v.name], {{"layers", double(L)}}, false);
        }
    }
    for (int li = 0; li < 2; ++li) {
        const u32 L = layerSet[li];
        if (!stats[li].count("base")) continue;
        const soc::Stats& b = stats[li]["base"];
        for (const Variant& v : all) {
            if (v.mask == 0 || !stats[li].count(v.name)) continue;
            const soc::Stats& s = stats[li][v.name];
            const double med = (s.median - b.median) / L, mn = (s.min - b.min) / L;
            const std::string p = tag + ".cost." + v.name + ".L" + std::to_string(L);
            rep.value(p + ".ms_per_layer_median", "ms", med, {{"layers", double(L)}}, false);
            rep.value(p + ".ms_per_layer_min", "ms", mn, {{"layers", double(L)}}, false);
            rep.value(p + ".ns_per_fragment_median", "ns", med * 1e6 / pixels, {{"layers", double(L)}}, false);
            rep.value(p + ".ns_per_fragment_min", "ns", mn * 1e6 / pixels, {{"layers", double(L)}}, false);
            ctx.log("F16-S5 %s cost %-4s L%u: %.3f ms/layer (min %.3f), %.2f ns/fragment (min %.2f)", tag.c_str(), v.name.c_str(), L, med, mn,
                    med * 1e6 / pixels, mn * 1e6 / pixels);
        }
        // Layer scaling of the base variant (a check that the layers are really shaded: ~4x expected).
    }
    if (stats[0].count("base") && stats[1].count("base"))
        rep.value(tag + ".base.L4_over_L1", "ratio", stats[1]["base"].median / std::max(stats[0]["base"].median, 1e-9), {}, true);
    if (stats[0].count("all") && stats[1].count("all"))
        rep.value(tag + ".all.L4_over_L1", "ratio", stats[1]["all"].median / std::max(stats[0]["all"].median, 1e-9), {}, true);
    (void)libErr;
}

void benchFragmentLookups(soc::Context& ctx, soc::Report& rep) {
    rep.note(std::string("apple10=") + (ctx.apple10() ? "true" : "false") + "; no Apple10-only feature is used, one path");

    // Library: all lookups; on failure, each lookup alone, to name the one that cannot be compiled in a fragment translation unit.
    MTL::Library* lib = nullptr;
    bool hasGi = true, hasRay = true;
    std::string libErr;
    try {
        lib = s5Library(ctx, true, true);
    } catch (const soc::BenchError& e) {
        libErr = e.what();
        rep.note(std::string("full library compile failed: ") + libErr);
        hasGi = hasRay = false;
        MTL::Library* base = nullptr;
        try { base = s5Library(ctx, false, false); } catch (const soc::BenchError& e2) { rep.note(std::string("fog-only library compile failed: ") + e2.what()); }
        MTL::Library* gi = nullptr;
        try { gi = s5Library(ctx, true, false); hasGi = true; } catch (const soc::BenchError& e2) { rep.note(std::string("GI library compile failed (b impossible): ") + e2.what()); }
        MTL::Library* ray = nullptr;
        try { ray = s5Library(ctx, false, true); hasRay = true; } catch (const soc::BenchError& e2) { rep.note(std::string("RAY library compile failed (a impossible): ") + e2.what()); }
        lib = gi ? gi : ray ? ray : base;
        if (gi && hasRay && !hasGi) lib = ray;
        if (!lib) {
            rep.status(soc::Status::Failed, "no shader library compiles: " + libErr);
            return;
        }
        // One library is used for the rest: the partial runs below only exercise the lookups of that library.
        hasGi = gi && lib == gi;
        hasRay = ray && lib == ray;
        rep.note("partial library: continuing with the lookups available in one library only");
    }

    Outcome totals[2];
    bool anyMismatch = false;
    // --- procedural yard ---
    {
        f9::SceneData scene;
        f9::proceduralScene(scene);
        arrangeProcedural(scene);
        Rig r;
        r.sd = &scene;
        r.tag = "proc";
        const Camera cam{{0.0f, 7.0f, 9.0f}, {0.0f, 0.0f, 3.0f}, 40.0f};
        const glm::vec3 sunv = glm::normalize(glm::vec3(0.35f, 0.8f, 0.3f));
        const float sun[3] = {sunv.x, sunv.y, sunv.z};
        buildGpuScene(ctx, r, cam, 0.0f, sun);
        runScene(ctx, rep, r, lib, hasGi, hasRay, libErr, totals[0]);
    }
    // --- Sponza ---
    if (!ctx.quick()) {
        f9::SceneData sponza;
        std::string err;
        if (f9::loadSponza(sponza, err)) {
            f9::V3 lo, hi;
            sponza.bounds(lo, hi);
            // The floor height: median of vertical-ray hits from above the atrium centre (the bounds' lowest point may lie below the floor).
            float floorY = float(lo.y);
            {
                const f9::TriangleSoup soup = sponza.soup();
                const f9::CpuBvh bvh(soup);
                std::vector<double> ys;
                for (int i = -2; i <= 2; ++i)
                    for (int j = -2; j <= 2; ++j) {
                        const f9::Ray ray{{0.5 * (lo.x + hi.x) + 0.08 * (hi.x - lo.x) * i, hi.y + 1.0, 0.5 * (lo.z + hi.z) + 0.08 * (hi.z - lo.z) * j}, {0, -1, 0}, 0.0, 1e6};
                        const f9::CpuHit h = bvh.nearest(ray);
                        if (h.hit()) ys.push_back(hi.y + 1.0 - h.t);
                    }
                if (!ys.empty()) { std::sort(ys.begin(), ys.end()); floorY = float(ys[ys.size() / 2]); }
                rep.note(fmt("sponza bounds y [%.2f, %.2f], floor (median vertical-ray hit) %.2f", lo.y, hi.y, double(floorY)));
            }
            const float groundY = floorY + 0.02f;
            const bool alongX = (hi.x - lo.x) >= (hi.z - lo.z);
            const glm::vec3 center(float(lo.x + hi.x) * 0.5f, 0.0f, float(lo.z + hi.z) * 0.5f);
            const glm::vec3 dir = alongX ? glm::vec3(1, 0, 0) : glm::vec3(0, 0, 1);
            const float len = float(alongX ? hi.x - lo.x : hi.z - lo.z);
            Camera cam;
            cam.vfov = 45.0f;
            cam.eye = center - dir * (0.2f * len) + glm::vec3(0, groundY + 4.5f, 0);
            const float pitch = glm::radians(-45.0f); // top edge of the view at -22.5 deg: the ground plane fills the frame
            cam.target = cam.eye + dir * std::cos(pitch) + glm::vec3(0, std::sin(pitch), 0);
            const glm::vec3 sunv = glm::normalize(glm::vec3(0.2f, 0.9f, 0.12f)); // high sun: the open atrium top lets part of the floor see it
            const float sun[3] = {sunv.x, sunv.y, sunv.z};
            Rig r;
            r.sd = &sponza;
            r.tag = "sponza";
            try {
                buildGpuScene(ctx, r, cam, groundY, sun);
                runScene(ctx, rep, r, lib, hasGi, hasRay, libErr, totals[1]);
            } catch (const soc::BenchError& e) {
                rep.note(std::string("sponza scene failed: ") + e.what());
            }
        } else {
            rep.note("sponza skipped: " + err);
        }
    }

    for (int s = 0; s < 2; ++s)
        for (int k = 0; k < 3; ++k) anyMismatch |= totals[s].possible[k] && !totals[s].matches[k];
    const char* names[3] = {"fog", "gi", "ray"};
    for (int k = 0; k < 3; ++k) rep.value(std::string("possible.") + names[k], "bool", totals[0].possible[k] ? 1.0 : 0.0, {}, true);
    if (anyMismatch) rep.status(soc::Status::Failed, "a fragment result differs from the compute result beyond float noise");
    else if (!(totals[0].possible[0] && totals[0].possible[1] && totals[0].possible[2])) rep.status(soc::Status::Partial, "at least one lookup could not be executed in a fragment function (see notes)");
}

} // namespace
} // namespace f16s5

SOC_BENCH("F16-S5", "fragment_lookups", "Fragment-stage shadow ray, DDGI irradiance and froxel fog lookups vs compute", f16s5::benchFragmentLookups);
