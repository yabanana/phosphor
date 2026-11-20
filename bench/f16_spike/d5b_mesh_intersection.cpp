// F16-D5b: can a MESH render pipeline whose fragment function declares the explicit MLAB imageblock also link and call an
// intersection function (shadow ray against a TLAS, alpha-test intersection function table), and is the visibility right?
// A MEASUREMENT TOOL, not engine code.  Open risk (b) of b0-spec section 8 D5; decision tickets .scratch/f16/decisions/02, 10;
// plan tickets 09b / 33b.
//
// F16-S5 traced shadow rays from a fragment of a VERTEX pipeline (no imageblock).  Here the same fragment function (shaders/
// d5b_mesh_intersection.metal, d5b_fs: explicit imageblock row insertion + one any-hit shadow ray) is built twice:
//   mesh   : MTL4::MeshRenderPipelineDescriptor (no object stage) with the intersection function linked through
//            fragmentStaticLinkingDescriptor, the IFT created with MTL::RenderPipelineState::newIntersectionFunctionTable(
//            descriptor, MTL::RenderStageFragment) and the function handle from functionHandle(name, RenderStageFragment);
//   vertex : the fallback, S5's shape (MTL4::RenderPipelineDescriptor), same fragment function.
// Scene: a ground quad (opaque BLAS) and an occluder quad at height 1 (non-opaque BLAS, 64x64 alpha mask of 8-texel
// checker cells, nearest lookup) as two instances of one TLAS (the F9 helpers allocate/build the TLAS).  256x256 pixels cover
// the ground square [-4, 4]^2; each fragment shoots a ray from (x, 0.02, z) along (0.3, 1, 0.1).  Reference: double-precision
// ray/plane intersection and the same mask; pixels whose hit lies within 0.02 texel of a cell edge or 1e-3 of the quad border
// are excluded and counted.  Visibility is read from a buffer the fragment writes AND from the resolved image (the inserted
// row is 0.5 * visibility, so red is 0.5 lit / 0 shadowed).
// Negative control: the same pipelines with the accept-everything intersection function (no alpha test) must shadow the
// alpha-0 texels, so the comparison with the reference must fail there.

#include "f16_common.h"
#include "f9_common.h"
#include "s23_common.h"

#include <cmath>
#include <functional>

namespace f16d5b {
namespace {

using namespace soc;
using f16s23::DrawPsoDesc;
using f16s23::h2d;
using f16s23::kSlot;
using f16s23::loadLib;
using f16s23::makeDraw;
using f16s23::makeTile;
using f16s23::PlaneParams;
using f16s23::Pso;

constexpr u32 kW = 256, kH = 256, kN = kW * kH;
constexpr u32 kTileW = 32, kTileH = 16;
constexpr float kExtent = 4.0f, kOriginY = 0.02f, kTmax = 100.0f, kOccluderY = 1.0f, kOccluderHalf = 1.5f;
constexpr float kSun[3] = {0.3f, 1.0f, 0.1f};
constexpr double kEdgeBandTexels = 0.02, kBorderBand = 1e-3;

struct Params { // layout of D5bParams in the shader (32 B)
    float sun[3];
    float extent;
    float originY;
    float tmax;
    u32 width, height;
};
static_assert(sizeof(Params) == 32);

std::string oneLine(const std::string& s0, size_t chars) {
    const size_t ps = s0.find("program_source:");
    const std::string s = ps == std::string::npos ? s0 : "MSL " + s0.substr(ps);
    std::string t = s.substr(0, chars);
    for (char& ch : t)
        if (ch == '\n') ch = ' ';
    return t;
}

// ---- scene -------------------------------------------------------------------------------------------------------------------
struct Quad {
    MTL::Buffer *pos = nullptr, *idx = nullptr;
    MTL::AccelerationStructure* as = nullptr;
    MTL4::PrimitiveAccelerationStructureDescriptor* desc = nullptr;
    MTL::AccelerationStructureSizes sizes{};
};

Quad makeQuad(Context& ctx, float y, float half, bool opaque) {
    Quad q;
    const float v[12] = {-half, y, -half, half, y, -half, half, y, half, -half, y, half};
    const u32 i[6] = {0, 1, 2, 0, 2, 3};
    q.pos = ctx.buffer(sizeof v);
    q.idx = ctx.buffer(sizeof i);
    std::memcpy(q.pos->contents(), v, sizeof v);
    std::memcpy(q.idx->contents(), i, sizeof i);
    auto* geo = MTL4::AccelerationStructureTriangleGeometryDescriptor::alloc()->init();
    geo->setVertexBuffer(f9::range(q.pos));
    geo->setVertexFormat(MTL::AttributeFormatFloat3);
    geo->setVertexStride(12);
    geo->setIndexBuffer(f9::range(q.idx));
    geo->setIndexType(MTL::IndexTypeUInt32);
    geo->setTriangleCount(2);
    geo->setOpaque(opaque);
    geo->setIntersectionFunctionTableOffset(0);
    ctx.keep(geo);
    q.desc = MTL4::PrimitiveAccelerationStructureDescriptor::alloc()->init();
    q.desc->setGeometryDescriptors(NS::Array::array(geo));
    ctx.keep(q.desc);
    q.sizes = ctx.device()->accelerationStructureSizes(q.desc);
    q.as = f9::newAccelerationStructure(ctx, q.sizes.accelerationStructureSize, f9::AsPlacement::Device);
    return q;
}

struct Scene {
    Quad ground, occluder;
    f9::Tlas tlas;
    MTL::Buffer *mask = nullptr, *uvs = nullptr;
    std::array<u8, 64 * 64> maskData{};
};

void buildScene(Context& ctx, Scene& s) {
    s.ground = makeQuad(ctx, 0.0f, 5.0f, true);
    s.occluder = makeQuad(ctx, kOccluderY, kOccluderHalf, false);
    s.tlas = f9::allocateTlas(ctx, 2, MTL::AccelerationStructureUsageNone, f9::AsPlacement::Device);
    auto* d = static_cast<f9::InstanceDesc*>(s.tlas.instances->contents());
    const MTL::ResourceID blas[2] = {s.ground.as->gpuResourceID(), s.occluder.as->gpuResourceID()};
    for (u32 i = 0; i < 2; ++i) {
        f9::InstanceDesc id{};
        id.m[0] = id.m[4] = id.m[8] = 1.0f; // identity, column-major 4x3
        id.options = 0;                     // the geometry's opaque flag decides
        id.mask = 0xFF;
        id.iftOffset = 0;
        id.userID = i;
        id.blas = blas[i];
        d[i] = id;
    }
    ctx.commitResidency();
    MTL::Buffer* scratch = ctx.buffer(std::max<u64>({s.ground.sizes.buildScratchBufferSize, s.occluder.sizes.buildScratchBufferSize, 4096}),
                                      MTL::ResourceStorageModePrivate);
    ctx.commitResidency();
    f9::timeEncoder(ctx, [&](MTL4::ComputeCommandEncoder* e) {
        e->buildAccelerationStructure(s.ground.as, s.ground.desc, f9::range(scratch));
        e->barrierAfterEncoderStages(MTL::StageAccelerationStructure, MTL::StageAccelerationStructure, MTL4::VisibilityOptionDevice);
        e->buildAccelerationStructure(s.occluder.as, s.occluder.desc, f9::range(scratch));
    });
    f9::timeEncoder(ctx, [&](MTL4::ComputeCommandEncoder* e) { e->buildAccelerationStructure(s.tlas.as, s.tlas.desc, f9::range(s.tlas.scratch)); });

    // Alpha mask: 64x64, 8-texel checker cells (alpha 0 / 255), nearest; per-triangle UVs of the occluder quad.
    s.mask = ctx.buffer(64 * 64);
    for (u32 y = 0; y < 64; ++y)
        for (u32 x = 0; x < 64; ++x) s.maskData[size_t(y) * 64 + x] = (((x / 8) + (y / 8)) & 1u) ? 255 : 0;
    std::memcpy(s.mask->contents(), s.maskData.data(), s.maskData.size());
    const float uv[12] = {0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1}; // triangles (0,1,2) and (0,2,3) of the quad
    s.uvs = ctx.buffer(sizeof uv);
    std::memcpy(s.uvs->contents(), uv, sizeof uv);
    ctx.commitResidency();
}

// ---- CPU reference ------------------------------------------------------------------------------------------------------------
enum : u8 { kLit = 0, kShadow = 1, kAmbiguous = 2 };
enum : u8 { kRegionOutside = 0, kRegionHole = 1, kRegionOpaque = 2 }; // where the ray meets the occluder plane

struct Ref {
    std::vector<u8> cls, region;
    u64 shadowed = 0, lit = 0, ambiguous = 0, holes = 0;
    int firstOpaque = -1, firstHole = -1, firstOutside = -1;
};

Ref reference(const Scene& s) {
    Ref r;
    r.cls.assign(kN, kLit);
    r.region.assign(kN, kRegionOutside);
    const double sx = double(kSun[0]), sy = double(kSun[1]), sz = double(kSun[2]);
    for (u32 py = 0; py < kH; ++py)
        for (u32 px = 0; px < kW; ++px) {
            const double x = -double(kExtent) + 2.0 * double(kExtent) * (double(px) + 0.5) / double(kW);
            const double z = -double(kExtent) + 2.0 * double(kExtent) * (double(py) + 0.5) / double(kH);
            const double t = (double(kOccluderY) - double(kOriginY)) / sy;
            const double hx = x + t * sx, hz = z + t * sz;
            const double u = (hx + double(kOccluderHalf)) / (2.0 * double(kOccluderHalf));
            const double v = (hz + double(kOccluderHalf)) / (2.0 * double(kOccluderHalf));
            const size_t i = size_t(py) * kW + px;
            if (!(u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0)) {
                if (std::fabs(hx - double(kOccluderHalf)) < kBorderBand || std::fabs(hx + double(kOccluderHalf)) < kBorderBand ||
                    std::fabs(hz - double(kOccluderHalf)) < kBorderBand || std::fabs(hz + double(kOccluderHalf)) < kBorderBand) {
                    if (std::fabs(hx) <= double(kOccluderHalf) + kBorderBand && std::fabs(hz) <= double(kOccluderHalf) + kBorderBand) {
                        r.cls[i] = kAmbiguous;
                        ++r.ambiguous;
                        continue;
                    }
                }
                ++r.lit;
                if (r.firstOutside < 0) r.firstOutside = int(i);
                continue;
            }
            const double fu = u * 64.0, fv = v * 64.0;
            const double eu = std::fabs(fu / 8.0 - std::round(fu / 8.0)) * 8.0, ev = std::fabs(fv / 8.0 - std::round(fv / 8.0)) * 8.0; // texels to a cell edge
            const double edge = std::min(eu, ev);
            // quad border (u or v near 0 / 1) is also a cell edge: the same band covers it
            if (edge < kEdgeBandTexels) {
                r.cls[i] = kAmbiguous;
                ++r.ambiguous;
                continue;
            }
            const u32 tx = std::min(63u, u32(fu)), ty = std::min(63u, u32(fv));
            const bool opaque = s.maskData[size_t(ty) * 64 + tx] >= 128;
            r.region[i] = opaque ? kRegionOpaque : kRegionHole;
            if (opaque) {
                r.cls[i] = kShadow;
                ++r.shadowed;
                if (r.firstOpaque < 0) r.firstOpaque = int(i);
            } else {
                ++r.lit;
                ++r.holes;
                if (r.firstHole < 0) r.firstHole = int(i);
            }
        }
    return r;
}

// ---- pipelines ------------------------------------------------------------------------------------------------------------------
struct Variant {
    std::string name;     // "mesh/alpha_test"
    bool mesh = false;
    bool control = false; // links d5b_alpha_all
    Pso pso;
    std::string iftErr;
    MTL::IntersectionFunctionTable* ift = nullptr;
};

MTL4::StaticLinkingDescriptor* linkOf(Context& ctx, MTL::Library* lib, const std::string& fn) {
    auto* sl = MTL4::StaticLinkingDescriptor::alloc()->init();
    sl->setFunctionDescriptors(NS::Array::array(ctx.function(lib, fn)));
    ctx.keep(sl);
    return sl;
}

void buildVariant(Context& ctx, MTL::Library* lib, Variant& v) {
    const std::string fn = v.control ? "d5b_alpha_all" : "d5b_alpha_test";
    NS::Error* err = nullptr;
    if (v.mesh) {
        MTL4::MeshRenderPipelineDescriptor* d = MTL4::MeshRenderPipelineDescriptor::alloc()->init();
        d->setMeshFunctionDescriptor(ctx.function(lib, "d5b_mesh"));
        d->setFragmentFunctionDescriptor(ctx.function(lib, "d5b_fs"));
        d->setFragmentStaticLinkingDescriptor(linkOf(ctx, lib, fn));
        d->setMaxTotalThreadsPerMeshThreadgroup(32);
        auto* ca = d->colorAttachments()->object(0);
        ca->setPixelFormat(MTL::PixelFormatRGBA16Float);
        ca->setWriteMask(MTL::ColorWriteMaskNone);
        v.pso.p = ctx.compiler()->newRenderPipelineState(d, nullptr, &err);
        d->release();
    } else {
        MTL4::RenderPipelineDescriptor* d = MTL4::RenderPipelineDescriptor::alloc()->init();
        d->setVertexFunctionDescriptor(ctx.function(lib, "d5b_vs"));
        d->setFragmentFunctionDescriptor(ctx.function(lib, "d5b_fs"));
        d->setFragmentStaticLinkingDescriptor(linkOf(ctx, lib, fn));
        auto* ca = d->colorAttachments()->object(0);
        ca->setPixelFormat(MTL::PixelFormatRGBA16Float);
        ca->setWriteMask(MTL::ColorWriteMaskNone);
        v.pso.p = ctx.compiler()->newRenderPipelineState(d, nullptr, &err);
        d->release();
    }
    if (v.pso.p)
        ctx.keep(v.pso.p);
    else
        v.pso.err = f16s23::errText(err);
}

void buildIft(Context& ctx, const Scene& s, Variant& v) {
    if (!v.pso.p) return;
    auto* d = MTL::IntersectionFunctionTableDescriptor::alloc()->init();
    d->setFunctionCount(1);
    MTL::IntersectionFunctionTable* t = v.pso.p->newIntersectionFunctionTable(d, MTL::RenderStageFragment);
    d->release();
    if (!t) {
        v.iftErr = "RenderPipelineState::newIntersectionFunctionTable(RenderStageFragment) returned null";
        return;
    }
    const char* fn = v.control ? "d5b_alpha_all" : "d5b_alpha_test";
    MTL::FunctionHandle* h = v.pso.p->functionHandle(NS::String::string(fn, NS::UTF8StringEncoding), MTL::RenderStageFragment);
    if (!h) {
        v.iftErr = std::string("RenderPipelineState::functionHandle(") + fn + ", RenderStageFragment) returned null";
        t->release();
        return;
    }
    t->setFunction(h, 0);
    t->setBuffer(s.mask, 0, 0);
    t->setBuffer(s.uvs, 0, 1);
    ctx.adopt(t);
    ctx.commitResidency();
    v.ift = t;
}

// ---- one run ------------------------------------------------------------------------------------------------------------------------
struct Gpu {
    std::vector<u8> vis;    // 0 not written, 1 lit, 2 shadowed
    std::vector<u16> red;   // resolved red channel, raw half
};

Gpu run(Context& ctx, const Scene& s, const Variant& v, const Pso& init, const Pso& res, MTL::Texture* color, MTL::Buffer* params, MTL::Buffer* full,
        MTL::Buffer* visBuf) {
    std::memset(visBuf->contents(), 0, kN);
    MTL4::CommandBuffer* cmd = ctx.beginCommands();
    MTL4::RenderPassDescriptor* pd = MTL4::RenderPassDescriptor::alloc()->init();
    auto* c = pd->colorAttachments()->object(0);
    c->setTexture(color);
    c->setLoadAction(MTL::LoadActionClear);
    c->setStoreAction(MTL::StoreActionStore);
    c->setClearColor(MTL::ClearColor::Make(0, 0, 0, 1));
    pd->setTileWidth(kTileW);
    pd->setTileHeight(kTileH);
    pd->setImageblockSampleLength(std::max({init.sampleLength(), v.pso.sampleLength(), res.sampleLength()}));
    MTL4::RenderCommandEncoder* re = cmd->renderCommandEncoder(pd);
    pd->release();
    MTL4::ArgumentTable* t = ctx.table();
    re->setRenderPipelineState(init.p);
    re->setArgumentTable(t, MTL::RenderStageTile);
    re->dispatchThreadsPerTile(MTL::Size::Make(kTileW, kTileH, 1));
    re->setRenderPipelineState(v.pso.p);
    t->setAddress(params->gpuAddress(), 0);
    t->setResource(s.tlas.as->gpuResourceID(), 1);
    t->setResource(v.ift->gpuResourceID(), 2);
    t->setAddress(visBuf->gpuAddress(), 3);
    if (v.mesh) {
        re->setArgumentTable(t, MTL::RenderStageMesh | MTL::RenderStageFragment);
        re->drawMeshThreadgroups(MTL::Size::Make(1, 1, 1), MTL::Size::Make(1, 1, 1), MTL::Size::Make(32, 1, 1));
    } else {
        re->setArgumentTable(t, MTL::RenderStageVertex | MTL::RenderStageFragment);
        re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
    }
    re->setRenderPipelineState(res.p);
    t->setAddress(full->gpuAddress(), 0);
    re->setArgumentTable(t, MTL::RenderStageVertex | MTL::RenderStageFragment);
    re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
    re->endEncoding();
    ctx.submit();
    Gpu g;
    g.vis.resize(kN);
    std::memcpy(g.vis.data(), visBuf->contents(), kN);
    std::vector<u16> rgba(size_t(kN) * 4);
    color->getBytes(rgba.data(), kW * 8, MTL::Region::Make2D(0, 0, kW, kH), 0);
    g.red.resize(kN);
    for (size_t i = 0; i < kN; ++i) g.red[i] = rgba[i * 4];
    return g;
}

struct Stats {
    u64 written = 0, mismatchVis = 0, mismatchImg = 0, wrongOnHoles = 0, wrongOnOpaque = 0, wrongOutside = 0, compared = 0;
};

Stats compare(const Gpu& g, const Ref& r) {
    Stats s;
    for (size_t i = 0; i < kN; ++i) {
        s.written += g.vis[i] != 0;
        if (r.cls[i] == kAmbiguous) continue;
        ++s.compared;
        const u8 want = r.cls[i] == kShadow ? 2 : 1;
        const double wantRed = r.cls[i] == kShadow ? 0.0 : 0.5;
        const bool badVis = g.vis[i] != want;
        const bool badImg = h2d(g.red[i]) != wantRed;
        s.mismatchVis += badVis;
        s.mismatchImg += badImg;
        if (badVis || badImg) {
            if (r.region[i] == kRegionHole) ++s.wrongOnHoles;
            else if (r.region[i] == kRegionOpaque) ++s.wrongOnOpaque;
            else ++s.wrongOutside;
        }
    }
    return s;
}

const char* classAt(const Ref& r, int i) { return i < 0 ? "none" : (r.cls[size_t(i)] == kShadow ? "shadowed" : "lit"); }

void benchD5b(Context& ctx, Report& rep) {
    if (!ctx.device()->supportsFamily(MTL::GPUFamilyApple9) || !ctx.device()->supportsRaytracing()) {
        rep.status(Status::Unsupported, "mesh shaders / ray tracing need Apple9");
        rep.negative(false, "not run: unsupported device");
        return;
    }
    MTL::Library* lib = nullptr;
    try {
        lib = loadLib(ctx, "d5b_mesh_intersection.metal", {}, false);
    } catch (const BenchError& e) {
        ctx.log("F16-D5b library error: %s", oneLine(e.what(), 600).c_str());
        rep.note("shader library did not compile: " + oneLine(e.what(), 700));
        rep.status(Status::Failed, "library did not compile");
        rep.negative(false, "not run: library did not compile");
        return;
    }
    Scene scene;
    Ref ref;
    try {
        buildScene(ctx, scene);
        ref = reference(scene);
    } catch (const BenchError& e) {
        rep.note(std::string("scene build failed: ") + oneLine(e.what(), 300));
        rep.status(Status::Failed, "scene build failed");
        rep.negative(false, "not run: scene build failed");
        return;
    }
    ctx.log("F16-D5b scene: %llu pixels shadowed, %llu lit (%llu of them under alpha-0 texels), %llu excluded (hit within %.2f texel of a cell edge or the quad border)",
            static_cast<unsigned long long>(ref.shadowed), static_cast<unsigned long long>(ref.lit), static_cast<unsigned long long>(ref.holes),
            static_cast<unsigned long long>(ref.ambiguous), kEdgeBandTexels);
    rep.value("reference.shadowed", "pixels", double(ref.shadowed), {}, false);
    rep.value("reference.lit_under_alpha0", "pixels", double(ref.holes), {}, false);
    rep.value("reference.excluded", "pixels", double(ref.ambiguous), {}, false);

    Pso init = makeTile(ctx, lib, "mlab_init_k4", MTL::PixelFormatRGBA16Float);
    DrawPsoDesc rd;
    rd.vs = "mlab_vs";
    rd.fs = "mlab_res_k4";
    Pso res = makeDraw(ctx, lib, rd);
    if (!init.p || !res.p) {
        const std::string why = !init.p ? "tile kernel: " + init.err : "resolve: " + res.err;
        ctx.log("F16-D5b baseline pipeline missing: %s", oneLine(why, 400).c_str());
        rep.status(Status::Failed, "baseline pipelines missing");
        rep.negative(false, "not run: baseline pipelines missing");
        return;
    }
    MTL::Texture* color = nullptr;
    {
        MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA16Float, kW, kH, false);
        td->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
        td->setStorageMode(MTL::StorageModeShared);
        color = ctx.texture(td);
    }
    MTL::Buffer* params = ctx.buffer(sizeof(Params));
    {
        Params p{};
        std::memcpy(p.sun, kSun, sizeof p.sun);
        p.extent = kExtent;
        p.originY = kOriginY;
        p.tmax = kTmax;
        p.width = kW;
        p.height = kH;
        std::memcpy(params->contents(), &p, sizeof p);
    }
    MTL::Buffer* full = ctx.buffer(kSlot);
    {
        PlaneParams pp{};
        pp.vw = kW;
        pp.vh = kH;
        std::memcpy(full->contents(), &pp, sizeof pp);
    }
    MTL::Buffer* visBuf = ctx.buffer(kN);

    std::vector<Variant> vars(4);
    vars[0] = {"mesh/alpha_test", true, false, {}, "", nullptr};
    vars[1] = {"mesh/accept_all (control)", true, true, {}, "", nullptr};
    vars[2] = {"vertex/alpha_test", false, false, {}, "", nullptr};
    vars[3] = {"vertex/accept_all (control)", false, true, {}, "", nullptr};
    std::vector<Stats> stats(4);
    std::vector<bool> ran(4, false);
    for (size_t i = 0; i < vars.size(); ++i) {
        Variant& v = vars[i];
        buildVariant(ctx, lib, v);
        if (!v.pso.p) {
            ctx.log("F16-D5b %-28s pipeline NOT created: %s", v.name.c_str(), oneLine(v.pso.err, 500).c_str());
            rep.note(v.name + ": pipeline creation failed: " + oneLine(v.pso.err, 600));
            rep.value("pipeline_created." + v.name, "bool", 0.0, {});
            continue;
        }
        ctx.log("F16-D5b %-28s pipeline created, imageblockSampleLength %u B, maxTotalThreadsPerThreadgroup %llu", v.name.c_str(), v.pso.sampleLength(),
                static_cast<unsigned long long>(v.pso.p->maxTotalThreadsPerThreadgroup()));
        rep.value("pipeline_created." + v.name, "bool", 1.0, {});
        buildIft(ctx, scene, v);
        if (!v.ift) {
            ctx.log("F16-D5b %-28s intersection function table NOT created: %s", v.name.c_str(), v.iftErr.c_str());
            rep.note(v.name + ": " + v.iftErr);
            continue;
        }
        try {
            const Gpu g = run(ctx, scene, v, init, res, color, params, full, visBuf);
            stats[i] = compare(g, ref);
            ran[i] = true;
            const Stats& s = stats[i];
            ctx.log("D5bRESULT %-28s written %llu of %llu pixels; compared %llu; mismatches: buffer %llu, image %llu (on alpha-0 texels %llu, on opaque texels %llu, outside the quad %llu)",
                    v.name.c_str(), static_cast<unsigned long long>(s.written), static_cast<unsigned long long>(kN), static_cast<unsigned long long>(s.compared),
                    static_cast<unsigned long long>(s.mismatchVis), static_cast<unsigned long long>(s.mismatchImg),
                    static_cast<unsigned long long>(s.wrongOnHoles), static_cast<unsigned long long>(s.wrongOnOpaque),
                    static_cast<unsigned long long>(s.wrongOutside));
            rep.value("mismatch_buffer." + v.name, "pixels", double(s.mismatchVis), {}, false);
            rep.value("mismatch_image." + v.name, "pixels", double(s.mismatchImg), {}, false);
            rep.value("written." + v.name, "pixels", double(s.written), {}, true);
            if (!v.control) {
                const int pix[3] = {ref.firstOpaque, ref.firstHole, ref.firstOutside};
                const char* names[3] = {"under an opaque texel", "under an alpha-0 texel", "outside the quad"};
                for (int k = 0; k < 3; ++k) {
                    if (pix[k] < 0) continue;
                    ctx.log("D5bPIXEL %-28s pixel (%d,%d) %s: reference %s, GPU buffer %s, GPU image red %.3f", v.name.c_str(), pix[k] % int(kW), pix[k] / int(kW), names[k],
                            classAt(ref, pix[k]), g.vis[size_t(pix[k])] == 2 ? "shadowed" : (g.vis[size_t(pix[k])] == 1 ? "lit" : "not written"),
                            h2d(g.red[size_t(pix[k])]));
                }
            }
        } catch (const BenchError& e) {
            ctx.log("F16-D5b %-28s GPU error: %s", v.name.c_str(), oneLine(e.what(), 400).c_str());
            rep.note(v.name + ": GPU error " + oneLine(e.what(), 400));
        }
    }

    // Negative control: pick the first pipeline kind whose real and control variants both ran (mesh preferred).
    bool controlRan = false, controlPass = false;
    std::string controlWhere;
    for (size_t base : {size_t(0), size_t(2)}) {
        if (!ran[base] || !ran[base + 1]) continue;
        controlRan = true;
        controlWhere = vars[base].mesh ? "mesh" : "vertex";
        const Stats& real = stats[base];
        const Stats& ctl = stats[base + 1];
        controlPass = real.mismatchVis == 0 && real.mismatchImg == 0 && ctl.wrongOnHoles > 100 && ctl.mismatchVis > 100;
        ctx.log("F16-D5b control (%s): the accept-all intersection function mismatches on %llu alpha-0 texel pixels (buffer mismatches %llu) while the real alpha test has %llu -> %s",
                controlWhere.c_str(), static_cast<unsigned long long>(ctl.wrongOnHoles), static_cast<unsigned long long>(ctl.mismatchVis),
                static_cast<unsigned long long>(real.mismatchVis), controlPass ? "control fails as required" : "CONTROL DID NOT DISCRIMINATE");
        break;
    }
    rep.negative(controlRan && controlPass,
                 controlRan ? "the accept-all intersection function shadows the alpha-0 texels (" + controlWhere + " pipeline), so the comparison fails there; the alpha test passes"
                            : "no pipeline kind had both the real and the control variant running (see the pipeline lines)");

    // Verdict.
    const bool meshCreated = vars[0].pso.p != nullptr;
    const bool meshExact = ran[0] && stats[0].mismatchVis == 0 && stats[0].mismatchImg == 0 && stats[0].written == kN;
    const bool vertexExact = ran[2] && stats[2].mismatchVis == 0 && stats[2].mismatchImg == 0 && stats[2].written == kN;
    rep.value("mesh_imageblock_intersection_exact", "bool", meshExact ? 1.0 : 0.0, {});
    rep.value("vertex_imageblock_intersection_exact", "bool", vertexExact ? 1.0 : 0.0, {});
    ctx.log("F16-D5b VERDICT: mesh pipeline with explicit imageblock + linked intersection function: created %s, visibility %s; vertex fallback: created %s, visibility %s",
            meshCreated ? "yes" : "NO", meshExact ? "EXACT" : (ran[0] ? "WRONG" : "not run"), vars[2].pso.p ? "yes" : "NO",
            vertexExact ? "EXACT" : (ran[2] ? "WRONG" : "not run"));
    if (!meshExact) rep.status(Status::Partial, meshCreated ? "mesh visibility differs from the reference or the run failed (see D5b lines)" : "mesh pipeline could not be created (see D5b lines); vertex fallback result logged");
    rep.note("fragment = same function for mesh and vertex pipelines (reads only [[position]]); intersection function linked through fragmentStaticLinkingDescriptor, "
             "table from MTL::RenderPipelineState::newIntersectionFunctionTable(.., RenderStageFragment), TLAS and table bound as table slots 1 and 2");
}

} // namespace
} // namespace f16d5b

SOC_BENCH("F16-D5b", "mesh_intersection", "Mesh pipeline: explicit imageblock + linked alpha-test intersection function (shadow ray visibility)",
          f16d5b::benchD5b);
