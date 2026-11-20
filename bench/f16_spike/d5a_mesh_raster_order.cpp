// F16-D5a: does primitive raster order hold for MESH-shader draws that write the explicit MLAB imageblock?
// A MEASUREMENT TOOL, not engine code.  Open risk (a) of b0-spec section 8 D5; decision ticket .scratch/f16/decisions/02,
// plan ticket 09b / 33b.
//
// F16-S2 measured MLAB (shaders/s23_mlab.h, format F1K4 = half4 + float depth, 4 rows, 48 B, every member in raster order
// group 0) with VERTEX pipelines only: exact up to half-float quantisation for P <= 4 layers per pixel and bit identical
// across submission orders.  The engine draws transparents with a MESH pipeline (decision A2), so this spike repeats the
// correctness experiment with a mesh pipeline (no object stage): one mesh threadgroup emits one screen-space quad, the draw
// grid is 2D (x = tile of the plane, y = plane slot), and the fragment function is S2's insertion with the plane read from a
// flat interpolant.  Same scene as S2 (makePlanes with the same seed, P interpenetrating full-screen planes, 512x512), same
// reference (sorted, double precision, half-float background), tile 32x16.
//
// Two submission modes of the mesh path:
//   multi  : one drawMeshThreadgroups per plane (like S2's one draw per plane); the order is the order of the draws;
//   single : ONE drawMeshThreadgroups with grid (tiles, P); the order is the threadgroup row: planes overlap across
//            threadgroups of one draw (the case the engine's single indirect transparent draw produces).
// Baseline: the S2 VERTEX path (mlab_vs + mlab_ins_k4) in the same order; mesh and vertex images are compared bit for bit.
//
// Controls.  A raster-order-group-less explicit imageblock does NOT COMPILE (MSL: "field must have 'raster_order_group'
// attribute", also F16-S2 case c), so the control cannot be a ROG-less pipeline; the spike still tries to compile it and logs
// the compiler text.  The controls that can fail are (1) S2's: the GPU image compared with the reference composited in
// SUBMISSION order must differ; (2) the order probe: a fragment that OVERWRITES row 0 (not order independent) must give "the
// last submitted plane wins" exactly (that is where a broken primitive order would show) and must NOT match the depth-sorted
// reference.  The negative control passes only if both discriminate.

#include "f16_common.h"
#include "s23_common.h"

#include <array>
#include <map>
#include <numeric>

namespace f16d5a {
namespace {

using namespace soc;
using f16s23::DrawPsoDesc;
using f16s23::f2h;
using f16s23::h2d;
using f16s23::kSlot;
using f16s23::loadLib;
using f16s23::makeDraw;
using f16s23::makeTile;
using f16s23::PlaneParams;
using f16s23::Pso;
using f16s23::Rng;

constexpr u32 kW = 512, kH = 512, kN = kW * kH;
constexpr u32 kTileW = 32, kTileH = 16;
constexpr u32 kTilesX = 4, kTilesY = 4; // a plane = 16 mesh threadgroups (128 x 128 pixels each)
constexpr u32 kMaxPlanes = 64;
constexpr double kExactTol = 0.005; // S2 measured 0.0012-0.0022 for P <= 4 (half floor 9.8e-4)
constexpr double kOverTol = 0.05;   // S2's "pixel is wrong" threshold

struct D5Args {
    u32 first, tilesX, tilesY, pad;
};

enum class Path { Vertex, MeshMulti, MeshSingle };
enum class Frag { Mlab, Overwrite };

const char* pathName(Path p) { return p == Path::Vertex ? "vertex" : (p == Path::MeshMulti ? "mesh-multi" : "mesh-single"); }

struct Rig {
    Context* ctx = nullptr;
    MTL::Texture* color = nullptr;
    MTL::Buffer *planes = nullptr, *slots = nullptr, *args = nullptr, *order = nullptr, *full = nullptr;
    Pso init, res, vIns, mIns, mOver;
    std::vector<u16> bg; // RGBA16F, kN * 4
    u32 sampleLen = 0;
};

struct Result {
    std::vector<u16> rgb; // kN * 3 raw halves
};

[[nodiscard]] double bgAt(const Rig& r, u32 px, u32 py, int c) { return h2d(r.bg[(size_t(py) * kW + px) * 4 + size_t(c)]); }

// ---- scene: the S2 planes and dense quads (same generators, same seeds) ---------------------------------------------
std::vector<PlaneParams> makePlanes(u32 n, u64 seed) {
    Rng rng(seed);
    std::vector<PlaneParams> v;
    for (u32 i = 0; i < n; ++i) {
        double z0, z1, z2;
        do {
            z0 = rng.range(0.05, 0.95);
            z1 = rng.range(0.05, 0.95);
            z2 = rng.range(0.05, 0.95);
        } while (z1 + z2 - z0 < 0.03 || z1 + z2 - z0 > 0.97);
        PlaneParams p{};
        p.a = float((z1 - z0) / kW);
        p.b = float((z2 - z0) / kH);
        p.d = float(z0);
        p.alpha = float(rng.range(0.1, 0.9));
        p.cr = float(rng.range(0, 4));
        p.cg = float(rng.range(0, 4));
        p.cb = float(rng.range(0, 4));
        p.plane = i;
        p.vw = kW;
        p.vh = kH;
        v.push_back(p);
    }
    return v;
}

std::vector<PlaneParams> makeDense(u64 seed) {
    Rng rng(seed);
    std::vector<PlaneParams> v;
    for (u32 i = 0; i < 64; ++i) {
        const u32 w = 64 + rng.below(193), h = 64 + rng.below(193);
        const u32 x0 = rng.below(kW - w + 1), y0 = rng.below(kH - h + 1);
        PlaneParams p{};
        p.d = float(rng.range(0.05, 0.95));
        p.alpha = float(rng.range(0.1, 0.5));
        p.cr = float(rng.range(0, 4));
        p.cg = float(rng.range(0, 4));
        p.cb = float(rng.range(0, 4));
        p.plane = i;
        p.flags = 2;
        p.x0 = float(x0);
        p.y0 = float(y0);
        p.x1 = float(x0 + w);
        p.y1 = float(y0 + h);
        p.vw = kW;
        p.vh = kH;
        v.push_back(p);
    }
    return v;
}

std::vector<int> orderFor(u32 P, u32 k) { // identical to S2: 0 forward, 1 reversed, >= 2 seeded shuffles
    std::vector<int> o(P);
    std::iota(o.begin(), o.end(), 0);
    if (k == 1) std::reverse(o.begin(), o.end());
    if (k >= 2) {
        Rng rng(0xABC0 + P * 16 + k);
        for (u32 i = P; i > 1; --i) std::swap(o[i - 1], o[rng.below(i)]);
    }
    return o;
}

// ---- CPU reference (double, sorted; S2's rule) ---------------------------------------------------------------------------
float planeZ(const PlaneParams& p, u32 px, u32 py) {
    return std::fma(p.b, float(py) + 0.5f, std::fma(p.a, float(px) + 0.5f, p.d));
}

bool covers(const PlaneParams& p, u32 px, u32 py) {
    if (!(p.flags & 2u)) return true;
    return float(px) >= p.x0 && float(px) < p.x1 && float(py) >= p.y0 && float(py) < p.y1;
}

struct RefOut {
    std::vector<double> rgb; // kN * 3
    std::vector<char> excluded;
    u64 excludedCount = 0;
};

enum class RefMode { Sorted, Submission, LastWins };

RefOut reference(const Rig& r, const std::vector<PlaneParams>& planes, const std::vector<int>& idx, RefMode mode) {
    RefOut out;
    out.rgb.resize(size_t(kN) * 3);
    out.excluded.assign(kN, 0);
    std::vector<std::pair<float, int>> frag;
    for (u32 py = 0; py < kH; ++py)
        for (u32 px = 0; px < kW; ++px) {
            frag.clear();
            for (int i : idx) {
                const PlaneParams& p = planes[size_t(i)];
                if (covers(p, px, py)) frag.emplace_back(planeZ(p, px, py), i);
            }
            const size_t pix = size_t(py) * kW + px;
            std::vector<std::pair<float, int>> byDepth = frag; // nearest first
            std::sort(byDepth.begin(), byDepth.end(), [](auto& a, auto& b) { return a.first > b.first; });
            if (mode == RefMode::Sorted)
                for (size_t k = 1; k < byDepth.size(); ++k)
                    if (byDepth[k - 1].first - byDepth[k].first < 1e-6f) {
                        out.excluded[pix] = 1;
                        ++out.excludedCount;
                        break;
                    }
            double c[3];
            for (int k = 0; k < 3; ++k) c[k] = bgAt(r, px, py, k);
            auto blend = [&](int i) {
                const PlaneParams& p = planes[size_t(i)];
                const double a = double(p.alpha), col[3] = {double(p.cr), double(p.cg), double(p.cb)};
                for (int k = 0; k < 3; ++k) c[k] = col[k] * a + (1.0 - a) * c[k];
            };
            if (mode == RefMode::Sorted) {
                for (size_t k = byDepth.size(); k-- > 0;) blend(byDepth[k].second); // farthest first
            } else if (mode == RefMode::Submission) {
                for (const auto& f : frag) blend(f.second); // first submitted = bottom
            } else if (!frag.empty()) {
                blend(frag.back().second); // the last submitted fragment overwrote the row
            }
            for (int k = 0; k < 3; ++k) out.rgb[pix * 3 + size_t(k)] = c[k];
        }
    return out;
}

struct Err {
    double maxAbs = 0, rmse = 0;
    u64 n = 0, over = 0;
};

Err compare(const std::vector<u16>& gpu, const std::vector<double>& ref, const std::vector<char>& excl) {
    Err e;
    double sse = 0;
    for (size_t pix = 0; pix < kN; ++pix) {
        if (excl[pix]) continue;
        double worst = 0;
        for (size_t k = 0; k < 3; ++k) {
            const double d = std::fabs(h2d(gpu[pix * 3 + k]) - ref[pix * 3 + k]);
            e.maxAbs = std::max(e.maxAbs, d);
            worst = std::max(worst, d);
            sse += d * d;
        }
        if (worst > kOverTol) ++e.over;
        ++e.n;
    }
    e.rmse = e.n ? std::sqrt(sse / double(e.n * 3)) : 0;
    return e;
}

bool identical(const std::vector<u16>& a, const std::vector<u16>& b, const std::vector<char>& excl) {
    for (size_t i = 0; i < kN; ++i)
        if (!excl[i])
            for (size_t k = 0; k < 3; ++k)
                if (a[i * 3 + k] != b[i * 3 + k]) return false;
    return true;
}

double maxDiff(const std::vector<u16>& a, const std::vector<u16>& b, const std::vector<char>& excl) {
    double m = 0;
    for (size_t i = 0; i < kN; ++i)
        if (!excl[i])
            for (size_t k = 0; k < 3; ++k) m = std::max(m, std::fabs(h2d(a[i * 3 + k]) - h2d(b[i * 3 + k])));
    return m;
}

std::string oneLine(const std::string& s0, size_t chars) {
    const size_t ps = s0.find("program_source:"); // drop the temp-file path of a library error
    const std::string s = ps == std::string::npos ? s0 : "MSL " + s0.substr(ps);
    std::string t = s.substr(0, chars);
    for (char& ch : t)
        if (ch == '\n') ch = ' ';
    return t;
}

// ---- pipelines -------------------------------------------------------------------------------------------------------------
Pso makeMesh(Context& ctx, MTL::Library* lib, const std::string& fragment) {
    Pso r;
    MTL4::MeshRenderPipelineDescriptor* d = MTL4::MeshRenderPipelineDescriptor::alloc()->init();
    d->setMeshFunctionDescriptor(ctx.function(lib, "d5a_mesh"));
    d->setFragmentFunctionDescriptor(ctx.function(lib, fragment));
    d->setMaxTotalThreadsPerMeshThreadgroup(32);
    auto* ca = d->colorAttachments()->object(0);
    ca->setPixelFormat(MTL::PixelFormatRGBA16Float);
    ca->setWriteMask(MTL::ColorWriteMaskNone);
    NS::Error* err = nullptr;
    r.p = ctx.compiler()->newRenderPipelineState(d, nullptr, &err);
    d->release();
    if (r.p)
        ctx.keep(r.p);
    else
        r.err = f16s23::errText(err);
    return r;
}

// ---- one GPU pass ------------------------------------------------------------------------------------------------------------
Result runPass(Rig& r, const std::vector<PlaneParams>& planes, const std::vector<int>& order, Path path, Frag frag) {
    Context& ctx = *r.ctx;
    if (planes.size() > kMaxPlanes) throw BenchError("too many planes");
    std::memcpy(r.planes->contents(), planes.data(), planes.size() * sizeof(PlaneParams));
    for (size_t i = 0; i < planes.size(); ++i)
        std::memcpy(static_cast<u8*>(r.slots->contents()) + i * kSlot, &planes[i], sizeof(PlaneParams));
    auto* ord = static_cast<u32*>(r.order->contents());
    for (size_t i = 0; i < order.size(); ++i) ord[i] = u32(order[i]);
    auto* args = static_cast<u8*>(r.args->contents());
    for (u32 i = 0; i < kMaxPlanes; ++i) {
        const D5Args a{i, kTilesX, kTilesY, 0};
        std::memcpy(args + i * kSlot, &a, sizeof a);
    }
    r.color->replaceRegion(MTL::Region::Make2D(0, 0, kW, kH), 0, r.bg.data(), kW * 8);

    const Pso& ins = path == Path::Vertex ? r.vIns : (frag == Frag::Overwrite ? r.mOver : r.mIns);
    if (!ins.p || !r.res.p || !r.init.p) throw BenchError(std::string("pipeline missing for ") + pathName(path));
    MTL4::CommandBuffer* cmd = ctx.beginCommands();
    MTL4::RenderPassDescriptor* pd = MTL4::RenderPassDescriptor::alloc()->init();
    auto* c = pd->colorAttachments()->object(0);
    c->setTexture(r.color);
    c->setLoadAction(MTL::LoadActionLoad);
    c->setStoreAction(MTL::StoreActionStore);
    pd->setTileWidth(kTileW);
    pd->setTileHeight(kTileH);
    pd->setImageblockSampleLength(r.sampleLen);
    MTL4::RenderCommandEncoder* re = cmd->renderCommandEncoder(pd);
    pd->release();
    re->setRenderPipelineState(r.init.p);
    re->setArgumentTable(ctx.table(), MTL::RenderStageTile);
    re->dispatchThreadsPerTile(MTL::Size::Make(kTileW, kTileH, 1));
    if (!order.empty()) { // an unused setRenderPipelineState is a validation message
        re->setRenderPipelineState(ins.p);
        const bool rect = (planes[0].flags & 2u) != 0u;
        const u32 gx = rect ? 1u : kTilesX * kTilesY;
        MTL4::ArgumentTable* t = ctx.table();
        if (path == Path::Vertex) {
            for (int i : order) {
                t->setAddress(r.slots->gpuAddress() + u64(i) * kSlot, 0);
                re->setArgumentTable(t, MTL::RenderStageVertex | MTL::RenderStageFragment);
                re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger((planes[size_t(i)].flags & 2u) ? 6u : 3u));
            }
        } else if (path == Path::MeshMulti) {
            for (u32 i = 0; i < order.size(); ++i) {
                t->setAddress(r.planes->gpuAddress(), 0);
                t->setAddress(r.args->gpuAddress() + u64(i) * kSlot, 1);
                t->setAddress(r.order->gpuAddress(), 2);
                re->setArgumentTable(t, MTL::RenderStageMesh | MTL::RenderStageFragment);
                re->drawMeshThreadgroups(MTL::Size::Make(gx, 1, 1), MTL::Size::Make(1, 1, 1), MTL::Size::Make(32, 1, 1));
            }
        } else {
            t->setAddress(r.planes->gpuAddress(), 0);
            t->setAddress(r.args->gpuAddress(), 1); // first = 0
            t->setAddress(r.order->gpuAddress(), 2);
            re->setArgumentTable(t, MTL::RenderStageMesh | MTL::RenderStageFragment);
            re->drawMeshThreadgroups(MTL::Size::Make(gx, u32(order.size()), 1), MTL::Size::Make(1, 1, 1), MTL::Size::Make(32, 1, 1));
        }
    }
    re->setRenderPipelineState(r.res.p);
    ctx.table()->setAddress(r.full->gpuAddress(), 0);
    re->setArgumentTable(ctx.table(), MTL::RenderStageVertex | MTL::RenderStageFragment);
    re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
    re->endEncoding();
    ctx.submit();
    std::vector<u16> rgba(size_t(kN) * 4);
    r.color->getBytes(rgba.data(), kW * 8, MTL::Region::Make2D(0, 0, kW, kH), 0);
    Result out;
    out.rgb.resize(size_t(kN) * 3);
    for (size_t i = 0; i < kN; ++i)
        for (size_t k = 0; k < 3; ++k) out.rgb[i * 3 + k] = rgba[i * 4 + k];
    return out;
}

void benchD5a(Context& ctx, Report& rep) {
    if (!ctx.device()->supportsFamily(MTL::GPUFamilyApple9)) {
        rep.status(Status::Unsupported, "mesh shaders need Apple9");
        rep.negative(false, "not run: mesh shaders unsupported");
        return;
    }
    Rig r;
    r.ctx = &ctx;
    {
        MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA16Float, kW, kH, false);
        td->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
        td->setStorageMode(MTL::StorageModeShared);
        r.color = ctx.texture(td);
    }
    r.planes = ctx.buffer(kMaxPlanes * sizeof(PlaneParams));
    r.slots = ctx.buffer(kMaxPlanes * kSlot);
    r.args = ctx.buffer(kMaxPlanes * kSlot);
    r.order = ctx.buffer(kMaxPlanes * sizeof(u32));
    r.full = ctx.buffer(kSlot);
    {
        PlaneParams full{};
        full.vw = kW;
        full.vh = kH;
        std::memcpy(r.full->contents(), &full, sizeof full);
    }
    r.bg.resize(size_t(kN) * 4);
    for (u32 y = 0; y < kH; ++y)
        for (u32 x = 0; x < kW; ++x) {
            u16* p = &r.bg[(size_t(y) * kW + x) * 4];
            p[0] = f2h(float(x) / kW);
            p[1] = f2h(0.1f + 0.5f * float(y) / kH);
            p[2] = f2h(0.25f + 0.5f * float(x + y) / (kW + kH));
            p[3] = f2h(1.0f);
        }

    // ---- libraries and pipelines ------------------------------------------------------------------------------------------
    MTL::Library* lib = nullptr;
    try {
        lib = loadLib(ctx, "d5a_mesh_raster_order.metal", {}, false);
    } catch (const BenchError& e) {
        ctx.log("F16-D5a library error: %s", oneLine(e.what(), 600).c_str());
        rep.note("shader library did not compile: " + oneLine(e.what(), 700));
        rep.status(Status::Failed, "library did not compile");
        rep.negative(false, "not run: library did not compile");
        return;
    }
    r.init = makeTile(ctx, lib, "mlab_init_k4", MTL::PixelFormatRGBA16Float);
    {
        DrawPsoDesc d;
        d.vs = "mlab_vs";
        d.fs = "mlab_res_k4";
        r.res = makeDraw(ctx, lib, d);
        d.fs = "mlab_ins_k4";
        d.colorWrite = false;
        r.vIns = makeDraw(ctx, lib, d);
    }
    r.mIns = makeMesh(ctx, lib, "d5a_ins");
    r.mOver = makeMesh(ctx, lib, "d5a_over");
    const u32 colourBytes[1] = {8};
    ctx.log("F16-D5a explicit imageblock 48 B + RGBA16Float, tile %ux%u: imageblockFits (F16-S1 predicate) = %s", kTileW, kTileH,
            f16::imageblockFits(kTileW, kTileH, 48, colourBytes, 1, false) ? "yes" : "NO");
    ctx.log("F16-D5a imageblockSampleLength: tile kernel %u B, vertex insertion %u B, resolve %u B, MESH insertion %u B, MESH order probe %u B",
            r.init.sampleLength(), r.vIns.sampleLength(), r.res.sampleLength(), r.mIns.sampleLength(), r.mOver.sampleLength());
    rep.value("sample_length.mesh_insertion", "bytes", double(r.mIns.sampleLength()), {}, false);
    rep.value("sample_length.vertex_insertion", "bytes", double(r.vIns.sampleLength()), {}, false);
    rep.value("mesh_pipeline_created", "bool", r.mIns.p ? 1.0 : 0.0, {});
    if (!r.init.p || !r.res.p || !r.vIns.p) {
        const std::string why = !r.init.p ? "tile kernel: " + r.init.err : (!r.res.p ? "resolve: " + r.res.err : "vertex insertion: " + r.vIns.err);
        ctx.log("F16-D5a baseline pipeline missing: %s", oneLine(why, 400).c_str());
        rep.status(Status::Failed, "baseline pipelines missing: " + oneLine(why, 200));
        rep.negative(false, "not run: baseline pipelines missing");
        return;
    }
    if (!r.mIns.p) {
        // A failure here IS the result (the mesh pipeline cannot take the explicit imageblock): log the NSError text.
        ctx.log("F16-D5a RESULT mesh pipeline with the explicit imageblock was NOT created: %s", oneLine(r.mIns.err, 500).c_str());
        rep.note("mesh render pipeline with the explicit MLAB imageblock fragment was not created: " + oneLine(r.mIns.err, 600));
        rep.status(Status::Partial, "mesh pipeline creation failed (a result, see notes)");
        rep.negative(false, "no mesh pipeline: the control cannot run");
        return;
    }
    r.sampleLen = std::max({r.init.sampleLength(), r.vIns.sampleLength(), r.res.sampleLength(), r.mIns.sampleLength(), r.mOver.sampleLength()});
    ctx.log("F16-D5a RESULT mesh pipeline with the explicit imageblock created (sample length %u B); pass sample length %u B", r.mIns.sampleLength(),
            r.sampleLen);

    // The ROG-less library: documented to be a compile error; log the text (the control cannot be built that way).
    {
        std::string text;
        bool compiled = false;
        try {
            (void)loadLib(ctx, "d5a_mesh_raster_order.metal", {"MLAB_NO_ROG"}, false);
            compiled = true;
        } catch (const BenchError& e) {
            text = e.what();
        }
        rep.value("no_rog_library_compiles", "bool", compiled ? 1.0 : 0.0, {});
        ctx.log("F16-D5a ROG-less imageblock library: %s%s", compiled ? "COMPILED (unexpected, S2 case c says it does not)" : "does not compile: ",
                compiled ? "" : oneLine(text, 300).c_str());
    }

    const std::vector<PlaneParams> planes = makePlanes(16, 0xF16A5EEDull);
    const Path meshPaths[2] = {Path::MeshMulti, Path::MeshSingle};
    bool allExact = true, allBitIdentical = true, allEqualVertex = true;
    double worstExact = 0;

    // ---- smoke (P = 0): the background must come out unchanged -------------------------------------------------------------------
    try {
        const Result g = runPass(r, planes, {}, Path::MeshSingle, Frag::Mlab);
        const RefOut ref = reference(r, planes, {}, RefMode::Sorted);
        const Err e = compare(g.rgb, ref.rgb, ref.excluded);
        ctx.log("F16-D5a smoke (P=0, background only): max abs error %.3g", e.maxAbs);
        if (e.maxAbs > 1e-6) {
            rep.note("P=0 smoke test failed (tile kernel or resolve did nothing), max abs error " + std::to_string(e.maxAbs));
            rep.status(Status::Partial, "smoke test failed");
        }
    } catch (const BenchError& e) {
        rep.note(std::string("smoke test GPU error: ") + oneLine(e.what(), 300));
        rep.status(Status::Failed, "GPU error in the smoke test");
        rep.negative(false, "not run: GPU error");
        return;
    }

    // ---- main matrix: P layers x 6 submission orders x {multi, single}, mesh against the sorted reference and the vertex path ---
    try {
        for (u32 P : {1u, 2u, 3u, 4u, 8u}) {
            std::vector<int> idx(P);
            std::iota(idx.begin(), idx.end(), 0);
            const RefOut ref = reference(r, planes, idx, RefMode::Sorted);
            std::vector<Result> vtx;
            for (u32 k = 0; k < 6; ++k) vtx.push_back(runPass(r, planes, orderFor(P, k), Path::Vertex, Frag::Mlab));
            for (Path path : meshPaths) {
                std::vector<Result> res;
                double maxErr = 0, rmseWorst = 0;
                bool equalVertex = true;
                for (u32 k = 0; k < 6; ++k) {
                    res.push_back(runPass(r, planes, orderFor(P, k), path, Frag::Mlab));
                    const Err e = compare(res.back().rgb, ref.rgb, ref.excluded);
                    maxErr = std::max(maxErr, e.maxAbs);
                    rmseWorst = std::max(rmseWorst, e.rmse);
                    if (!identical(res.back().rgb, vtx[k].rgb, ref.excluded)) equalVertex = false;
                }
                double orderDep = 0;
                bool bitId = true;
                for (size_t i = 0; i < res.size(); ++i)
                    for (size_t j = i + 1; j < res.size(); ++j) {
                        orderDep = std::max(orderDep, maxDiff(res[i].rgb, res[j].rgb, ref.excluded));
                        if (bitId && !identical(res[i].rgb, res[j].rgb, ref.excluded)) bitId = false;
                    }
                const std::string tag = std::string(pathName(path)) + ".P" + std::to_string(P);
                const std::map<std::string, double> prm = {{"P", double(P)}};
                rep.value("err_max." + tag, "linear", maxErr, prm, false);
                rep.value("err_rmse." + tag, "linear", rmseWorst, prm, false);
                rep.value("order_dependence." + tag, "linear", orderDep, prm, false);
                rep.value("bit_identical_orders." + tag, "bool", bitId ? 1.0 : 0.0, prm);
                rep.value("bit_identical_to_vertex." + tag, "bool", equalVertex ? 1.0 : 0.0, prm);
                ctx.log("D5aTABLE %-11s P=%-2u err_max %.4g rmse %.4g order_dep %.4g bit_identical_orders %s mesh==vertex_bits %s%s", pathName(path), P,
                        maxErr, rmseWorst, orderDep, bitId ? "yes" : "no", equalVertex ? "yes" : "no", P <= 4 ? " (P<=K)" : " (P>K, informational)");
                if (P <= 4) {
                    worstExact = std::max(worstExact, maxErr);
                    allExact = allExact && maxErr <= kExactTol;
                    allBitIdentical = allBitIdentical && bitId;
                }
                allEqualVertex = allEqualVertex && equalVertex;
            }
        }
    } catch (const BenchError& e) {
        rep.note(std::string("main matrix GPU error: ") + oneLine(e.what(), 300));
        rep.status(Status::Failed, "GPU error in the main matrix");
        rep.negative(false, "not run: GPU error");
        return;
    }

    // ---- dense quads (S2 case a): 64 overlapping rectangles, up to 22 layers (overflow merges depend on arrival order) ---------------
    try {
        const std::vector<PlaneParams> quads = makeDense(0xDE15EULL);
        std::vector<int> all(64);
        std::iota(all.begin(), all.end(), 0);
        const RefOut ref = reference(r, quads, all, RefMode::Sorted);
        std::vector<int> b2f = all;
        std::sort(b2f.begin(), b2f.end(), [&](int a, int b) { return quads[size_t(a)].d < quads[size_t(b)].d; });
        std::vector<int> f2b = b2f;
        std::reverse(f2b.begin(), f2b.end());
        std::vector<int> rnd = all;
        {
            Rng rng(0xD1CE);
            for (u32 i = 64; i > 1; --i) std::swap(rnd[i - 1], rnd[rng.below(i)]);
        }
        const std::pair<const char*, const std::vector<int>*> orders[] = {{"random", &rnd}, {"back_to_front", &b2f}, {"front_to_back", &f2b}};
        for (auto& [oname, ord] : orders) {
            const Result v = runPass(r, quads, *ord, Path::Vertex, Frag::Mlab);
            const Err ev = compare(v.rgb, ref.rgb, ref.excluded);
            for (Path path : meshPaths) {
                const Result g = runPass(r, quads, *ord, path, Frag::Mlab);
                const Err e = compare(g.rgb, ref.rgb, ref.excluded);
                const bool same = identical(g.rgb, v.rgb, ref.excluded);
                allEqualVertex = allEqualVertex && same;
                const std::string tag = std::string("dense.") + pathName(path) + "." + oname;
                rep.value("err_max." + tag, "linear", e.maxAbs, {}, false);
                rep.value("bit_identical_to_vertex." + tag, "bool", same ? 1.0 : 0.0, {});
                ctx.log("F16-D5a dense %-11s %-13s err_max %.4g (vertex %.4g), mesh==vertex_bits %s (pixels above 0.05: %llu of %llu)", pathName(path), oname,
                        e.maxAbs, ev.maxAbs, same ? "yes" : "NO", static_cast<unsigned long long>(e.over), static_cast<unsigned long long>(e.n));
            }
        }
    } catch (const BenchError& e) {
        rep.note(std::string("dense case GPU error: ") + oneLine(e.what(), 300));
    }

    // ---- order probe (last submitted plane wins) and the controls -----------------------------------------------------------------
    bool probeExact = true, probeDiscriminates = true;
    double probeWorst = 0, probeVsSortedMin = 1e30;
    bool control1 = false, control2 = false;
    try {
        for (u32 P : {2u, 4u}) {
            std::vector<int> idx(P);
            std::iota(idx.begin(), idx.end(), 0);
            const RefOut sorted = reference(r, planes, idx, RefMode::Sorted);
            for (Path path : meshPaths)
                for (u32 k = 0; k < 6; ++k) {
                    const std::vector<int> ord = orderFor(P, k);
                    const RefOut last = reference(r, planes, ord, RefMode::LastWins);
                    const Result g = runPass(r, planes, ord, path, Frag::Overwrite);
                    const Err eLast = compare(g.rgb, last.rgb, last.excluded);
                    const Err eSorted = compare(g.rgb, sorted.rgb, sorted.excluded);
                    probeWorst = std::max(probeWorst, eLast.maxAbs);
                    probeExact = probeExact && eLast.maxAbs <= kExactTol;
                    if (P >= 4) { // with 2 planes a permutation can coincide with the depth order on many pixels
                        probeVsSortedMin = std::min(probeVsSortedMin, double(eSorted.over));
                        probeDiscriminates = probeDiscriminates && eSorted.over > 1000;
                    }
                    if (k == 0 || k == 1)
                        ctx.log("D5aPROBE %-11s P=%u order=%u: vs last-submitted-wins err_max %.4g; vs depth-sorted err_max %.4g (%llu px > 0.05)", pathName(path),
                                P, k, eLast.maxAbs, eSorted.maxAbs, static_cast<unsigned long long>(eSorted.over));
                }
        }
        rep.value("order_probe.err_vs_last_wins_max", "linear", probeWorst, {}, false);
        control2 = probeDiscriminates;

        // S2's control: GPU MLAB image (P = 4, mesh single, order 0) against the reference composited in SUBMISSION order.
        const std::vector<int> idx = {0, 1, 2, 3};
        const RefOut depthRef = reference(r, planes, idx, RefMode::Sorted);
        const RefOut subRef = reference(r, planes, idx, RefMode::Submission);
        const Result g = runPass(r, planes, orderFor(4, 0), Path::MeshSingle, Frag::Mlab);
        const Err eDepth = compare(g.rgb, depthRef.rgb, depthRef.excluded);
        const Err eSub = compare(g.rgb, subRef.rgb, depthRef.excluded);
        control1 = eSub.maxAbs > 20 * std::max(eDepth.maxAbs, 1e-3) && eSub.over > 1000;
        rep.value("negative_control.err_vs_submission_order_max", "linear", eSub.maxAbs, {}, true);
        rep.value("negative_control.err_vs_submission_order_pixels_over_0.05", "count", double(eSub.over), {}, true);
        ctx.log("F16-D5a control 1 (S2): mesh GPU image vs submission-order reference max %.4g (%llu px > 0.05); vs depth-sorted reference max %.4g -> %s", eSub.maxAbs,
                static_cast<unsigned long long>(eSub.over), eDepth.maxAbs, control1 ? "discriminates" : "DID NOT DISCRIMINATE");
        ctx.log("F16-D5a control 2: the order probe differs from the depth-sorted reference by > 0.05 on at least %.0f pixels (every P=4 run) -> %s",
                probeVsSortedMin, control2 ? "discriminates" : "DID NOT DISCRIMINATE");
    } catch (const BenchError& e) {
        rep.note(std::string("order probe GPU error: ") + oneLine(e.what(), 300));
        rep.status(Status::Partial, "GPU error in the order probe");
    }
    rep.negative(control1 && control2,
                 std::string("(1) the mesh MLAB image differs from the submission-order reference while matching the sorted one; (2) the overwrite probe differs from the "
                             "sorted reference but equals last-submitted-wins (max err ") + std::to_string(probeWorst) +
                     "). A ROG-less explicit imageblock does not compile, so no ROG-less pipeline control exists" +
                     (control1 && control2 ? "" : "; AT LEAST ONE CONTROL DID NOT DISCRIMINATE"));

    // ---- verdict ------------------------------------------------------------------------------------------------------------------
    rep.value("mlab_exact_P_le_4", "bool", allExact ? 1.0 : 0.0, {});
    rep.value("mlab_bit_identical_orders_P_le_4", "bool", allBitIdentical ? 1.0 : 0.0, {});
    rep.value("mesh_equals_vertex_everywhere", "bool", allEqualVertex ? 1.0 : 0.0, {});
    rep.value("order_probe_exact", "bool", probeExact ? 1.0 : 0.0, {});
    ctx.log("F16-D5a VERDICT: MLAB from a mesh pipeline P<=4 worst err %.4g (tolerance %.3g) -> %s; bit identical across orders: %s; mesh image == vertex image bit for bit "
            "(all P, dense): %s; order probe == last-submitted-wins: %s",
            worstExact, kExactTol, allExact ? "EXACT" : "NOT EXACT", allBitIdentical ? "yes" : "NO", allEqualVertex ? "yes" : "NO", probeExact ? "yes" : "NO");
    if (!(allExact && allBitIdentical && probeExact)) rep.status(Status::Partial, "primitive raster order or MLAB exactness did not hold for mesh draws (see D5a lines)");
    rep.note("scene, seeds, reference and orders as F16-S2; tile 32x16, F1K4 (48 B); mesh pipeline without object stage, 32-thread threadgroups, 2D grids; baseline = S2 vertex path");
}

} // namespace
} // namespace f16d5a

SOC_BENCH("F16-D5a", "mesh_raster_order", "MLAB from a mesh pipeline: primitive raster order, exactness against the sorted reference",
          f16d5a::benchD5a);
