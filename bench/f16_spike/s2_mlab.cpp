// F16-S2: MLAB (multi-layer alpha blending) on the tile against a sorted double-precision CPU reference.
// A MEASUREMENT TOOL, not engine code.  Decision ticket .scratch/f16/decisions/02.
//
// Technique (shaders/s23_mlab.h): an explicit imageblock holds K layers per pixel sorted front to back (premultiplied
// colour, transmittance, depth).  A tile kernel empties every pixel, each transparent fragment inserts itself by depth
// (when K+1 layers exist the two farthest are merged: c = c_near + t_near*c_far, t = t_near*t_far, z = z_near), a
// resolve fragment composites the layers over the colour attachment read through [[color(0)]].  Reverse-Z: larger z is
// nearer.  The MLAB rule is the task's (the research notes have no MLAB section; the paper was not consulted).
//
// Scene "planes": P full-screen planes, analytic depth z = fma(b, y, fma(a, x, d)) at the pixel centre evaluated in the
// fragment shader (the CPU evaluates the same fma chain in float), colours in [0, 4], alpha in [0.1, 0.9], seeded so that
// the planes interpenetrate.  The reference sorts all P fragments back to front per pixel and composites in double
// over the half-float background; pixels with two depths closer than 1e-6 are excluded and counted.
// Cases: a dense (64 random axis-aligned quads with integer corners, so coverage has no fill-rule ambiguity),
// b skewed cost (2000 dummy iterations on the first two planes), c raster order group omitted (compile error text),
// d discard of an 8-pixel checker on odd planes, e depth test against an opaque depth of 0.5 on the left half.
// Negative control: the reference composited in SUBMISSION order must differ from the GPU image for P = 4.

#include "s23_common.h"

#include <array>
#include <numeric>

namespace f16s23 {
namespace {

using namespace soc;

constexpr u32 kW = 512, kH = 512, kN = kW * kH;
constexpr float kOpaque[3] = {0.15f, 0.4f, 0.6f};
constexpr u32 kSlotResolve = 126, kSlotOpaque = 127;

struct Cfg : FmtCfg {
    Pso init, ins, insE, res;      // no depth attachment
    Pso insD, insED, resD;         // Depth32Float attachment
    bool ok = false;
    std::string why;
    u32 sampleLen = 0;
};

struct Rig {
    Context* ctx = nullptr;
    MTL::Texture* color = nullptr;
    MTL::Texture* depth = nullptr;
    MTL::Buffer* params = nullptr;
    MTL::DepthStencilState *dsWrite = nullptr, *dsNoWrite = nullptr, *dsGE = nullptr;
    Pso opaque, opaqueD;
    std::vector<u16> bg; // RGBA16F, kN * 4
    bool depthReady = false;
};

struct Mode {
    bool early = false, depth = false;
};

struct Result {
    std::vector<u16> rgb; // kN * 3 raw halves
    double ms = 0;
};

[[nodiscard]] double bgAt(const Rig& r, u32 px, u32 py, int c) { return h2d(r.bg[(size_t(py) * kW + px) * 4 + c]); }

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

std::vector<int> orderFor(u32 P, u32 k) {
    std::vector<int> o(P);
    std::iota(o.begin(), o.end(), 0);
    if (k == 1) std::reverse(o.begin(), o.end());
    if (k >= 2) {
        Rng rng(0xABC0 + P * 16 + k);
        for (u32 i = P; i > 1; --i) std::swap(o[i - 1], o[rng.below(i)]);
    }
    return o;
}

// ---- CPU reference -----------------------------------------------------------------------------------------------
struct RefOut {
    std::vector<double> rgb; // kN * 3
    std::vector<char> excluded;
    u64 excludedCount = 0;
};

struct RefOpts {
    bool depthTest = false;
    bool submissionOrder = false; // negative control: composite in the given order instead of depth order
};

float planeZ(const PlaneParams& p, u32 px, u32 py) {
    return std::fma(p.b, float(py) + 0.5f, std::fma(p.a, float(px) + 0.5f, p.d));
}

bool visible(const PlaneParams& p, u32 px, u32 py, float z, const RefOpts& o) {
    if ((p.flags & 2u) && !(float(px) >= p.x0 && float(px) < p.x1 && float(py) >= p.y0 && float(py) < p.y1)) return false;
    if ((p.flags & 1u) && (p.plane & 1u) && (((px >> 3) + (py >> 3)) & 1u)) return false;
    if (o.depthTest && px < kW / 2 && !(z >= 0.5f)) return false; // compare GreaterEqual against the opaque depth
    return true;
}

RefOut reference(const Rig& r, const std::vector<PlaneParams>& planes, const std::vector<int>& idx, const RefOpts& o) {
    RefOut out;
    out.rgb.resize(size_t(kN) * 3);
    out.excluded.assign(kN, 0);
    std::vector<std::pair<float, int>> frag;
    for (u32 py = 0; py < kH; ++py)
        for (u32 px = 0; px < kW; ++px) {
            frag.clear();
            for (int i : idx) {
                const PlaneParams& p = planes[size_t(i)];
                const float z = planeZ(p, px, py);
                if (visible(p, px, py, z, o)) frag.emplace_back(z, i);
            }
            const size_t pix = size_t(py) * kW + px;
            std::vector<std::pair<float, int>> byDepth = frag; // nearest first
            std::sort(byDepth.begin(), byDepth.end(), [](auto& a, auto& b) { return a.first > b.first; });
            for (size_t k = 1; k < byDepth.size(); ++k)
                if (byDepth[k - 1].first - byDepth[k].first < 1e-6f) {
                    out.excluded[pix] = 1;
                    ++out.excludedCount;
                    break;
                }
            double c[3];
            for (int k = 0; k < 3; ++k) {
                c[k] = bgAt(r, px, py, k);
                if (o.depthTest && px < kW / 2) c[k] = h2d(f2h(kOpaque[k]));
            }
            const std::vector<std::pair<float, int>>& seq = o.submissionOrder ? frag : byDepth;
            // submission order: first submitted = bottom; depth order: farthest first.
            auto blend = [&](int i) {
                const PlaneParams& p = planes[size_t(i)];
                const double a = double(p.alpha), col[3] = {double(p.cr), double(p.cg), double(p.cb)};
                for (int k = 0; k < 3; ++k) c[k] = col[k] * a + (1.0 - a) * c[k];
            };
            if (o.submissionOrder)
                for (size_t k = 0; k < seq.size(); ++k) blend(seq[k].second);
            else
                for (size_t k = seq.size(); k-- > 0;) blend(seq[k].second);
            for (int k = 0; k < 3; ++k) out.rgb[pix * 3 + size_t(k)] = c[k];
        }
    return out;
}

struct Err {
    double maxAbs = 0, rmse = 0;
    u64 n = 0, over = 0; // over: pixels with an error above `overTol`
};

Err compare(const std::vector<u16>& gpu, const std::vector<double>& ref, const std::vector<char>& excl, u32 xmin = 0,
            u32 xmax = kW, double overTol = 0.05) {
    Err e;
    double sse = 0;
    for (u32 py = 0; py < kH; ++py)
        for (u32 px = xmin; px < xmax; ++px) {
            const size_t pix = size_t(py) * kW + px;
            if (excl[pix]) continue;
            double worst = 0;
            for (int k = 0; k < 3; ++k) {
                const double d = std::fabs(h2d(gpu[pix * 3 + size_t(k)]) - ref[pix * 3 + size_t(k)]);
                e.maxAbs = std::max(e.maxAbs, d);
                worst = std::max(worst, d);
                sse += d * d;
            }
            if (worst > overTol) ++e.over;
            ++e.n;
        }
    e.rmse = e.n ? std::sqrt(sse / double(e.n * 3)) : 0;
    return e;
}

// ---- GPU pass ------------------------------------------------------------------------------------------------------
Result runPass(Rig& r, const Cfg& cfg, const std::vector<PlaneParams>& planes, const std::vector<int>& order, Mode mode) {
    Context& ctx = *r.ctx;
    for (size_t i = 0; i < planes.size(); ++i)
        std::memcpy(static_cast<u8*>(r.params->contents()) + i * kSlot, &planes[i], sizeof(PlaneParams));
    PlaneParams full{};
    full.vw = kW;
    full.vh = kH;
    std::memcpy(static_cast<u8*>(r.params->contents()) + kSlotResolve * kSlot, &full, sizeof full);
    PlaneParams op{};
    op.cr = kOpaque[0];
    op.cg = kOpaque[1];
    op.cb = kOpaque[2];
    op.d = 0.5f;
    op.flags = 2;
    op.x0 = 0;
    op.y0 = 0;
    op.x1 = kW / 2;
    op.y1 = kH;
    op.vw = kW;
    op.vh = kH;
    std::memcpy(static_cast<u8*>(r.params->contents()) + kSlotOpaque * kSlot, &op, sizeof op);
    r.color->replaceRegion(MTL::Region::Make2D(0, 0, kW, kH), 0, r.bg.data(), kW * 8);

    const Pso& ins = mode.depth ? (mode.early ? cfg.insED : cfg.insD) : (mode.early ? cfg.insE : cfg.ins);
    const Pso& res = mode.depth ? cfg.resD : cfg.res;
    if (!ins.p || !res.p || !cfg.init.p) throw BenchError("pipeline missing for " + cfg.name);

    MTL4::CommandBuffer* cmd = ctx.beginCommands();
    MTL4::RenderPassDescriptor* pd = MTL4::RenderPassDescriptor::alloc()->init();
    auto* c = pd->colorAttachments()->object(0);
    c->setTexture(r.color);
    c->setLoadAction(MTL::LoadActionLoad);
    c->setStoreAction(MTL::StoreActionStore);
    if (mode.depth) {
        auto* d = MTL::RenderPassDepthAttachmentDescriptor::alloc()->init();
        d->setTexture(r.depth);
        d->setLoadAction(MTL::LoadActionClear);
        d->setStoreAction(MTL::StoreActionDontCare);
        d->setClearDepth(0.0); // reverse-Z: the far plane
        pd->setDepthAttachment(d);
        d->release();
    }
    pd->setTileWidth(cfg.tw);
    pd->setTileHeight(cfg.th);
    pd->setImageblockSampleLength(std::max({cfg.init.sampleLength(), ins.sampleLength(), res.sampleLength()}));
    MTL4::RenderCommandEncoder* re = cmd->renderCommandEncoder(pd);
    pd->release();
    const u64 base = r.params->gpuAddress();
    auto draw = [&](u32 slot, u32 verts) {
        ctx.table()->setAddress(base + slot * kSlot, 0);
        re->setArgumentTable(ctx.table(), MTL::RenderStageVertex | MTL::RenderStageFragment);
        re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(verts));
    };
    if (mode.depth) {
        re->setRenderPipelineState((mode.depth ? r.opaqueD : r.opaque).p);
        re->setDepthStencilState(r.dsWrite);
        draw(kSlotOpaque, 6);
    }
    re->setRenderPipelineState(cfg.init.p);
    re->setArgumentTable(ctx.table(), MTL::RenderStageTile);
    re->dispatchThreadsPerTile(MTL::Size::Make(cfg.tw, cfg.th, 1));
    if (!order.empty()) { // an unused setRenderPipelineState is a validation message
        re->setRenderPipelineState(ins.p);
        if (mode.depth) re->setDepthStencilState(r.dsGE);
        for (int i : order) draw(u32(i), (planes[size_t(i)].flags & 2u) ? 6u : 3u);
    }
    re->setRenderPipelineState(res.p);
    if (mode.depth) re->setDepthStencilState(r.dsNoWrite);
    draw(kSlotResolve, 3);
    re->endEncoding();
    Result out;
    out.ms = ctx.submit();
    std::vector<u16> rgba(size_t(kN) * 4);
    r.color->getBytes(rgba.data(), kW * 8, MTL::Region::Make2D(0, 0, kW, kH), 0);
    out.rgb.resize(size_t(kN) * 3);
    for (size_t i = 0; i < kN; ++i)
        for (int k = 0; k < 3; ++k) out.rgb[i * 3 + size_t(k)] = rgba[i * 4 + size_t(k)];
    return out;
}

bool identical(const std::vector<u16>& a, const std::vector<u16>& b, const std::vector<char>& excl) {
    for (size_t i = 0; i < kN; ++i)
        if (!excl[i])
            for (int k = 0; k < 3; ++k)
                if (a[i * 3 + size_t(k)] != b[i * 3 + size_t(k)]) return false;
    return true;
}

double maxDiff(const std::vector<u16>& a, const std::vector<u16>& b, const std::vector<char>& excl) {
    double m = 0;
    for (size_t i = 0; i < kN; ++i)
        if (!excl[i])
            for (int k = 0; k < 3; ++k) m = std::max(m, std::fabs(h2d(a[i * 3 + size_t(k)]) - h2d(b[i * 3 + size_t(k)])));
    return m;
}

std::string firstLines(const std::string& s0, size_t chars) {
    const size_t ps = s0.find("program_source:"); // drop the temp-file path of a library error
    const std::string s = ps == std::string::npos ? s0 : "MSL " + s0.substr(ps);
    std::string t = s.substr(0, chars);
    for (char& ch : t)
        if (ch == '\n') ch = ' ';
    return t;
}

void buildCfg(Context& ctx, MTL::Library* lib, Cfg& c, bool depthVariants) {
    c.init = makeTile(ctx, lib, "mlab_init_" + c.sfx, MTL::PixelFormatRGBA16Float);
    auto draw = [&](const char* kind, bool write) {
        DrawPsoDesc d;
        d.vs = "mlab_vs";
        d.fs = std::string("mlab_") + kind + "_" + c.sfx;
        d.colorWrite = write;
        return makeDraw(ctx, lib, d);
    };
    c.ins = draw("ins", false);
    c.insE = draw("insE", false);
    c.res = draw("res", true);
    if (depthVariants) {
        c.insD = c.ins; // the same pipelines serve the pass with a depth attachment
        c.insED = c.insE;
        c.resD = c.res;
    }
    c.ok = c.init.p && c.ins.p && c.res.p;
    if (!c.init.p) c.why = "tile kernel pipeline: " + c.init.err;
    else if (!c.ins.p) c.why = "insertion fragment pipeline: " + c.ins.err;
    else if (!c.res.p) c.why = "resolve fragment pipeline: " + c.res.err;
    c.sampleLen = std::max({c.init.sampleLength(), c.ins.sampleLength(), c.res.sampleLength()});
}

void benchMlab(Context& ctx, Report& rep) {
    Rig r;
    r.ctx = &ctx;
    {
        MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA16Float, kW, kH, false);
        td->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
        td->setStorageMode(MTL::StorageModeShared);
        r.color = ctx.texture(td);
        td = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatDepth32Float, kW, kH, false);
        td->setUsage(MTL::TextureUsageRenderTarget);
        td->setStorageMode(MTL::StorageModePrivate);
        r.depth = ctx.texture(td);
    }
    r.params = ctx.buffer(128 * kSlot);
    r.bg.resize(size_t(kN) * 4);
    for (u32 y = 0; y < kH; ++y)
        for (u32 x = 0; x < kW; ++x) {
            u16* p = &r.bg[(size_t(y) * kW + x) * 4];
            p[0] = f2h(float(x) / kW);
            p[1] = f2h(0.1f + 0.5f * float(y) / kH);
            p[2] = f2h(0.25f + 0.5f * float(x + y) / (kW + kH));
            p[3] = f2h(1.0f);
        }
    r.dsWrite = makeDepthState(ctx, MTL::CompareFunctionAlways, true);
    r.dsNoWrite = makeDepthState(ctx, MTL::CompareFunctionAlways, false);
    r.dsGE = makeDepthState(ctx, MTL::CompareFunctionGreaterEqual, false);

    // ---- formats -------------------------------------------------------------------------------------------------
    std::vector<Cfg> cfgs;
    auto add = [&](const char* name, const char* def, const char* sfx, int fam, int K, u32 tw, u32 th, int bpl) {
        Cfg c;
        c.name = name;
        c.define = def;
        c.sfx = sfx;
        c.family = fam;
        c.K = K;
        c.tw = tw;
        c.th = th;
        c.bytesPerLayer = bpl;
        cfgs.push_back(c);
    };
    add("F1K4", "MLAB_F1", "k4", 1, 4, 16, 16, 12);
    add("F1K2", "MLAB_F1", "k2", 1, 2, 32, 32, 12);
    add("F2K6", "MLAB_F2", "k6", 2, 6, 16, 16, 9);
    add("F2K2", "MLAB_F2", "k2", 2, 2, 32, 32, 9);
    add("F3K5", "MLAB_F3", "k5", 3, 5, 16, 16, 10);
    add("F3K2", "MLAB_F3", "k2", 3, 2, 32, 32, 10);
    MTL::Library* libs[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int fam = 1; fam <= 3; ++fam) {
        try {
            libs[fam] = loadLib(ctx, "s2_mlab.metal", {"MLAB_F" + std::to_string(fam)}, false);
        } catch (const BenchError& e) {
            rep.note("F" + std::to_string(fam) + " shader library did not compile: " + firstLines(e.what(), 700));
            ctx.log("F16-S2 F%d library error: %s", fam, firstLines(e.what(), 400).c_str());
        }
    }
    {
        // Opaque draws of case e use the F1 library (any library has mlab_vs / mlab_opaque_fs).
        MTL::Library* any = libs[1] ? libs[1] : (libs[2] ? libs[2] : libs[3]);
        if (!any) throw BenchError("no shader library compiled");
        DrawPsoDesc d;
        d.vs = "mlab_vs";
        d.fs = "mlab_opaque_fs";
        r.opaque = makeDraw(ctx, any, d);
        r.opaqueD = r.opaque; // Metal 4 pipelines carry no depth format: the pass decides
    }
    for (Cfg& c : cfgs) {
        if (!libs[c.family]) {
            c.why = "library did not compile";
            continue;
        }
        buildCfg(ctx, libs[c.family], c, true);
        if (c.ok)
            ctx.log("F16-S2 %s: tile %ux%u imageblockSampleLength %u B (tile kernel %u, insertion %u, resolve %u, depth variant %u) %s",
                    c.name.c_str(), c.tw, c.th, c.sampleLen, c.init.sampleLength(), c.ins.sampleLength(), c.res.sampleLength(),
                    c.insD.sampleLength(), c.insD.p ? "" : ("[depth variant: " + firstLines(c.insD.err, 200) + "]").c_str());
        else {
            ctx.log("F16-S2 %s: does not run: %s", c.name.c_str(), firstLines(c.why, 300).c_str());
            rep.note(c.name + " pipelines not created: " + firstLines(c.why, 400));
        }
        rep.value("declared_struct_bytes." + c.name, "bytes", double(c.bytesPerLayer * c.K), {{"K", double(c.K)}}, false);
        rep.value("sample_length." + c.name, "bytes", double(c.sampleLen),
                  {{"K", double(c.K)}, {"tile_w", double(c.tw)}, {"tile_h", double(c.th)}}, false);
    }

    const bool quick = ctx.quick();
    const std::vector<u32> Plist = quick ? std::vector<u32>{1, 4, 16} : std::vector<u32>{1, 2, 3, 4, 6, 8, 16};
    const std::vector<PlaneParams> planes = makePlanes(16, 0xF16A5EEDull);
    bool smokeFail = false;
    std::map<std::string, std::vector<char>> dummy;

    // ---- smoke test per format (P = 0: the background must come out unchanged) -----------------------------------------
    for (Cfg& c : cfgs) {
        if (!c.ok) continue;
        try {
            const Result res = runPass(r, c, planes, {}, {});
            RefOut ref = reference(r, planes, {}, {});
            const Err e = compare(res.rgb, ref.rgb, ref.excluded);
            ctx.log("F16-S2 %s smoke (P=0, background only): max abs error %.3g over %llu pixels", c.name.c_str(), e.maxAbs,
                    static_cast<unsigned long long>(e.n));
            rep.value("smoke_err_max." + c.name, "linear", e.maxAbs, {{"P", 0}}, false);
            if (e.maxAbs > 1e-6) {
                smokeFail = true;
                c.ok = false;
                c.why = "smoke test failed (init kernel or resolve did not leave the background intact)";
                rep.note(c.name + ": P=0 smoke test failed, max abs error " + std::to_string(e.maxAbs) +
                         " (the tile kernel or the resolve fragment silently did nothing)");
            }
        } catch (const BenchError& e) {
            c.ok = false;
            c.why = e.what();
            rep.note(c.name + ": GPU error in the smoke test: " + firstLines(e.what(), 300));
        }
    }

    // ---- main matrix ---------------------------------------------------------------------------------------------------
    double floorMaxAll = 0;
    for (u32 P : Plist) {
        std::vector<int> idx(P);
        std::iota(idx.begin(), idx.end(), 0);
        const RefOut ref = reference(r, planes, idx, {});
        // Quantisation floor: the reference rounded to half (what an exact GPU result would still show).
        double floorMax = 0;
        for (size_t i = 0; i < size_t(kN) * 3; ++i)
            if (!ref.excluded[i / 3]) floorMax = std::max(floorMax, std::fabs(h2d(f2h(float(ref.rgb[i]))) - ref.rgb[i]));
        floorMaxAll = std::max(floorMaxAll, floorMax);
        rep.value("quantisation_floor.P" + std::to_string(P), "linear", floorMax, {{"P", double(P)}}, false);
        rep.value("excluded_pixels.P" + std::to_string(P), "count", double(ref.excludedCount), {{"P", double(P)}}, false);
        ctx.log("F16-S2 P=%u: %llu pixels excluded (depths within 1e-6), half-float quantisation floor %.3g", P,
                static_cast<unsigned long long>(ref.excludedCount), floorMax);
        for (Cfg& c : cfgs) {
            if (!c.ok) continue;
            std::vector<Result> res;
            double maxErr = 0, rmseWorst = 0;
            try {
                for (u32 k = 0; k < 7; ++k) {
                    res.push_back(runPass(r, c, planes, orderFor(P, k), {}));
                    const Err e = compare(res.back().rgb, ref.rgb, ref.excluded);
                    maxErr = std::max(maxErr, e.maxAbs);
                    rmseWorst = std::max(rmseWorst, e.rmse);
                }
            } catch (const BenchError& e) {
                c.ok = false;
                c.why = e.what();
                rep.note(c.name + " P=" + std::to_string(P) + ": GPU error " + firstLines(e.what(), 300));
                continue;
            }
            double orderDep = 0;
            bool bitId = true;
            for (size_t i = 0; i < res.size(); ++i)
                for (size_t j = i + 1; j < res.size(); ++j) {
                    orderDep = std::max(orderDep, maxDiff(res[i].rgb, res[j].rgb, ref.excluded));
                    if (bitId && !identical(res[i].rgb, res[j].rgb, ref.excluded)) bitId = false;
                }
            const std::map<std::string, double> prm = {{"P", double(P)}, {"K", double(c.K)}};
            const std::string tag = c.name + ".P" + std::to_string(P);
            rep.value("err_max." + tag, "linear", maxErr, prm, false);
            rep.value("err_rmse." + tag, "linear", rmseWorst, prm, false);
            rep.value("order_dependence." + tag, "linear", orderDep, prm, false);
            rep.value("bit_identical_orders." + tag, "bool", bitId ? 1.0 : 0.0, prm);
            char line[256];
            std::snprintf(line, sizeof line, "S2TABLE %-5s K=%d P=%-2u err_max %.4g rmse %.4g order_dep %.4g bit_identical %s%s", c.name.c_str(),
                          c.K, P, maxErr, rmseWorst, orderDep, bitId ? "yes" : "no", P <= u32(c.K) ? " (P<=K)" : "");
            ctx.log("%s", line);
        }
    }

    // ---- negative control: reference in submission order must differ from the GPU image (P = 4) ----------------------
    {
        const std::vector<int> idx = {0, 1, 2, 3};
        const RefOut depthRef = reference(r, planes, idx, {});
        RefOpts o;
        o.submissionOrder = true;
        const RefOut subRef = reference(r, planes, idx, o);
        for (Cfg& c : cfgs) {
            if (c.name != "F1K4" || !c.ok) continue;
            const Result g = runPass(r, c, planes, orderFor(4, 0), {});
            const Err eDepth = compare(g.rgb, depthRef.rgb, depthRef.excluded);
            const Err eSub = compare(g.rgb, subRef.rgb, depthRef.excluded);
            const bool pass = eSub.maxAbs > 20 * std::max(eDepth.maxAbs, 1e-3) && eSub.over > 1000;
            rep.value("negative_control.err_vs_submission_order_max", "linear", eSub.maxAbs, {}, true);
            rep.value("negative_control.err_vs_submission_order_pixels_over_0.05", "count", double(eSub.over), {}, true);
            rep.negative(pass, "P=4 F1K4: the GPU image differs from the submission-order reference by max " + std::to_string(eSub.maxAbs) + " (" +
                                   std::to_string(eSub.over) + " pixels above 0.05) while it matches the depth-order reference within " +
                                   std::to_string(eDepth.maxAbs));
            ctx.log("F16-S2 negative control: GPU vs submission-order reference max %.4g (%llu px > 0.05); vs depth-order max %.4g -> %s",
                    eSub.maxAbs, static_cast<unsigned long long>(eSub.over), eDepth.maxAbs, pass ? "fails as required (control OK)" : "DID NOT FAIL");
            // Also: the order of the planes must matter in this scene (submission-order reference vs depth-order reference).
            double refGap = 0;
            for (size_t i = 0; i < size_t(kN) * 3; ++i)
                if (!depthRef.excluded[i / 3]) refGap = std::max(refGap, std::fabs(depthRef.rgb[i] - subRef.rgb[i]));
            rep.value("negative_control.reference_gap", "linear", refGap, {}, true);
        }
    }

    // ---- case a: dense quads ---------------------------------------------------------------------------------------------
    {
        const std::vector<PlaneParams> quads = makeDense(0xDE15EULL);
        std::vector<int> all(64);
        std::iota(all.begin(), all.end(), 0);
        const RefOut ref = reference(r, quads, all, {});
        // layers per pixel
        std::vector<u32> layersHist(8, 0);
        u32 maxLayers = 0;
        for (u32 py = 0; py < kH; ++py)
            for (u32 px = 0; px < kW; ++px) {
                u32 n = 0;
                for (const PlaneParams& q : quads) n += (float(px) >= q.x0 && float(px) < q.x1 && float(py) >= q.y0 && float(py) < q.y1);
                maxLayers = std::max(maxLayers, n);
            }
        rep.value("dense.max_layers_per_pixel", "count", double(maxLayers), {}, false);
        rep.value("dense.excluded_pixels", "count", double(ref.excludedCount), {}, false);
        ctx.log("F16-S2 dense: 64 quads (integer corners, axis aligned), up to %u layers per pixel, %llu pixels excluded", maxLayers,
                static_cast<unsigned long long>(ref.excludedCount));
        // depth order of the quads: farthest first for "back to front"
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
        for (Cfg& c : cfgs) {
            if (!c.ok) continue;
            for (auto& [oname, ord] : orders) {
                try {
                    const Result g = runPass(r, c, quads, *ord, {});
                    const Err e = compare(g.rgb, ref.rgb, ref.excluded);
                    const std::string tag = "dense." + c.name + "." + oname;
                    rep.value("err_max." + tag, "linear", e.maxAbs, {{"K", double(c.K)}}, false);
                    rep.value("err_rmse." + tag, "linear", e.rmse, {{"K", double(c.K)}}, false);
                    ctx.log("F16-S2 dense %-5s %-13s err_max %.4g rmse %.4g (pixels above 0.05: %llu of %llu)", c.name.c_str(), oname, e.maxAbs, e.rmse,
                            static_cast<unsigned long long>(e.over), static_cast<unsigned long long>(e.n));
                    rep.value("pixels_over_0.05." + tag, "count", double(e.over), {{"K", double(c.K)}}, false);
                } catch (const BenchError& e) {
                    rep.note("dense " + c.name + ": GPU error " + firstLines(e.what(), 200));
                }
            }
        }
    }

    // ---- case b: skewed cost -----------------------------------------------------------------------------------------------
    {
        std::vector<PlaneParams> skew(planes.begin(), planes.begin() + 4);
        skew[0].iters = skew[1].iters = 2000;
        std::vector<int> idx = {0, 1, 2, 3};
        const RefOut ref = reference(r, skew, idx, {});
        for (Cfg& c : cfgs) {
            if (!c.ok) continue;
            for (u32 k = 0; k < 2; ++k) {
                const std::vector<int> ord = orderFor(4, k);
                const Result plain = runPass(r, c, std::vector<PlaneParams>(planes.begin(), planes.begin() + 4), ord, {});
                const Result slow = runPass(r, c, skew, ord, {});
                const Err e = compare(slow.rgb, ref.rgb, ref.excluded);
                const bool same = identical(plain.rgb, slow.rgb, ref.excluded);
                const std::string tag = "skew." + c.name + (k ? ".reversed" : ".forward");
                rep.value("err_max." + tag, "linear", e.maxAbs, {{"K", double(c.K)}}, false);
                rep.value("bit_identical_to_unskewed." + tag, "bool", same ? 1.0 : 0.0, {{"K", double(c.K)}});
                rep.value("gpu_ms_unskewed." + tag, "ms", plain.ms, {}, false);
                rep.value("gpu_ms_skewed." + tag, "ms", slow.ms, {}, false);
                ctx.log("F16-S2 skew %-5s %-8s err_max %.4g, bit-identical to the unskewed run: %s, GPU %.3f ms -> %.3f ms", c.name.c_str(),
                        k ? "reversed" : "forward", e.maxAbs, same ? "yes" : "NO", plain.ms, slow.ms);
            }
        }
    }

    // ---- case c: raster order group omitted ------------------------------------------------------------------------------
    {
        std::string text;
        bool compiled = false;
        MTL::Library* nl = nullptr;
        try {
            nl = loadLib(ctx, "s2_mlab.metal", {"MLAB_F1", "MLAB_NO_ROG"}, false);
            compiled = true;
        } catch (const BenchError& e) {
            text = e.what();
        }
        if (!compiled) {
            rep.note("case c (no [[raster_order_group]]): the MSL compiler refuses the shader, exact text: " + firstLines(text, 600));
            ctx.log("F16-S2 case c: compile error: %s", firstLines(text, 500).c_str());
            rep.value("case_c.compiles", "bool", 0.0, {});
        } else {
            rep.value("case_c.compiles", "bool", 1.0, {});
            Cfg c;
            c.FmtCfg::operator=(cfgs[0]);
            buildCfg(ctx, nl, c, false);
            if (!c.ok) {
                rep.note("case c: the shader compiles without [[raster_order_group]] but the pipeline fails: " + firstLines(c.why, 500));
                ctx.log("F16-S2 case c: pipeline error %s", firstLines(c.why, 400).c_str());
            } else {
                std::vector<PlaneParams> skew(planes.begin(), planes.begin() + 4);
                skew[0].iters = skew[1].iters = 2000;
                const RefOut ref = reference(r, skew, {0, 1, 2, 3}, {});
                const Result g = runPass(r, c, skew, orderFor(4, 0), {});
                const Err e = compare(g.rgb, ref.rgb, ref.excluded);
                rep.value("case_c.skew_err_max", "linear", e.maxAbs, {}, false);
                rep.note("case c: without raster order groups the pipeline was created; the skewed case b image has max error " + std::to_string(e.maxAbs));
            }
        }
    }

    // ---- case d: discard ---------------------------------------------------------------------------------------------------
    {
        for (Cfg& c : cfgs) {
            if (!c.ok) continue;
            for (u32 P : {2u, 4u, 8u}) {
                std::vector<PlaneParams> dp(planes.begin(), planes.begin() + P);
                for (PlaneParams& p : dp) p.flags = 1;
                std::vector<int> idx(P);
                std::iota(idx.begin(), idx.end(), 0);
                const RefOut ref = reference(r, dp, idx, {});
                const Result g = runPass(r, c, dp, orderFor(P, 0), {});
                const Err e = compare(g.rgb, ref.rgb, ref.excluded);
                const std::string tag = "discard." + c.name + ".P" + std::to_string(P);
                rep.value("err_max." + tag, "linear", e.maxAbs, {{"P", double(P)}, {"K", double(c.K)}}, false);
                rep.value("pixels_over_0.05." + tag, "count", double(e.over), {{"P", double(P)}}, false);
                ctx.log("F16-S2 discard %-5s P=%u err_max %.4g (pixels above 0.05: %llu)", c.name.c_str(), P, e.maxAbs,
                        static_cast<unsigned long long>(e.over));
            }
            // Direct probe: planes {0, 1}, plane 1 discards a checker.  In the discarded cells the image must equal the
            // plane-0-only image bit for bit (the imageblock stayed unchanged); elsewhere it must differ.
            std::vector<PlaneParams> two(planes.begin(), planes.begin() + 2);
            two[1].flags = 1;
            const Result both = runPass(r, c, two, {0, 1}, {});
            std::vector<PlaneParams> one(planes.begin(), planes.begin() + 1);
            const Result only0 = runPass(r, c, one, {0}, {});
            u64 cellsSame = 0, cellsTotal = 0, keptDiff = 0, keptTotal = 0;
            for (u32 py = 0; py < kH; ++py)
                for (u32 px = 0; px < kW; ++px) {
                    const size_t i = size_t(py) * kW + px;
                    const bool same = std::memcmp(&both.rgb[i * 3], &only0.rgb[i * 3], 6) == 0;
                    if (((px >> 3) + (py >> 3)) & 1u) {
                        ++cellsTotal;
                        cellsSame += same;
                    } else {
                        ++keptTotal;
                        keptDiff += !same;
                    }
                }
            rep.value("discard_unchanged_cells." + c.name, "ratio", cellsTotal ? double(cellsSame) / double(cellsTotal) : 0, {}, true);
            rep.value("discard_kept_cells_changed." + c.name, "ratio", keptTotal ? double(keptDiff) / double(keptTotal) : 0, {}, true);
            ctx.log("F16-S2 discard probe %-5s: discarded cells identical to plane-0-only image: %llu / %llu; kept cells that differ: %llu / %llu", c.name.c_str(),
                    static_cast<unsigned long long>(cellsSame), static_cast<unsigned long long>(cellsTotal), static_cast<unsigned long long>(keptDiff),
                    static_cast<unsigned long long>(keptTotal));
        }
    }

    // ---- case e: depth test ----------------------------------------------------------------------------------------------------
    {
        std::vector<PlaneParams> dp(planes.begin(), planes.begin() + 4);
        const float zs[4] = {0.2f, 0.65f, 0.35f, 0.8f};
        for (u32 i = 0; i < 4; ++i) {
            dp[i].a = dp[i].b = 0;
            dp[i].d = zs[i];
        }
        const std::vector<int> idx = {0, 1, 2, 3};
        RefOpts withTest;
        withTest.depthTest = true;
        const RefOut refT = reference(r, dp, idx, withTest);
        const RefOut refN = reference(r, dp, idx, {});
        // How different is "dropped" from "not dropped" on the left half (the test must be able to see a failure)?
        const Err gap = [&] {
            std::vector<u16> asHalf(size_t(kN) * 3);
            for (size_t i = 0; i < asHalf.size(); ++i) asHalf[i] = f2h(float(refN.rgb[i]));
            return compare(asHalf, refT.rgb, refT.excluded, 0, kW / 2);
        }();
        rep.value("depth_test.reference_gap_left_max", "linear", gap.maxAbs, {}, true);
        for (Cfg& c : cfgs) {
            if (!c.ok || !c.insD.p) {
                if (c.ok) rep.note(c.name + " depth-test variant pipeline not created: " + firstLines(c.insD.err, 300));
                continue;
            }
            for (int early = 0; early < 2; ++early) {
                Pso& chk = early ? c.insED : c.insD;
                if (!chk.p) {
                    rep.note(c.name + " depth-test pipeline (early_fragment_tests) not created: " + firstLines(chk.err, 300));
                    continue;
                }
                try {
                    Mode m;
                    m.depth = true;
                    m.early = early != 0;
                    const Result g = runPass(r, c, dp, {0, 1, 2, 3}, m);
                    const Err left = compare(g.rgb, refT.rgb, refT.excluded, 0, kW / 2);
                    const Err right = compare(g.rgb, refT.rgb, refT.excluded, kW / 2, kW);
                    const std::string tag = std::string("depth_test.") + c.name + (early ? ".early" : ".default");
                    rep.value("err_max_left." + tag, "linear", left.maxAbs, {{"K", double(c.K)}}, false);
                    rep.value("err_max_right." + tag, "linear", right.maxAbs, {{"K", double(c.K)}}, false);
                    rep.value("pixels_over_0.05_left." + tag, "count", double(left.over), {{"K", double(c.K)}}, false);
                    ctx.log("F16-S2 depth test %-5s %-8s: left half (opaque depth 0.5) max err %.4g (%llu px > 0.05), right half max err %.4g; drop-vs-keep gap %.3g",
                            c.name.c_str(), early ? "early" : "default", left.maxAbs, static_cast<unsigned long long>(left.over), right.maxAbs, gap.maxAbs);
                } catch (const BenchError& e) {
                    rep.note("depth test " + c.name + (early ? " early" : " default") + ": GPU error " + firstLines(e.what(), 300));
                }
            }
        }
    }

    if (smokeFail) rep.status(Status::Partial, "a format failed the P=0 smoke test (see notes)");
    for (const Cfg& c : cfgs)
        if (!c.ok) rep.status(Status::Partial, c.name + " does not run: " + firstLines(c.why, 200));
    rep.note("reference: double precision, depth order from float analytic depths (fma chain identical to the shader); background = half-float gradient; "
             "GPU result is RGBA16Float so errors include the half rounding floor (max " + std::to_string(floorMaxAll) + " over the planes cases)");
    rep.note("dense quads have integer pixel corners (axis aligned), so coverage at pixel centres has no fill-rule ambiguity");
}

} // namespace
} // namespace f16s23

SOC_BENCH("F16-S2", "mlab", "MLAB on the tile: correctness against a sorted reference, order independence, raster order groups",
          f16s23::benchMlab);
