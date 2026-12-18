// F16-S3: cost of MLAB on the tile against fixed-function blending.  A MEASUREMENT TOOL, not engine code.
// Decision ticket .scratch/f16/decisions/01.
//
// Target 1920x1080 with the colour attachment LOADED (from a texture holding a random HDR image, restored by an
// untimed copy before every repetition) and STORED, as the real pass will do over the lit HDR image.  P full-screen
// planes (constant depth per plane, z = (i+1)/(P+1), alpha 0.2..0.5) submitted far-to-near ("b2f") or near-to-far
// ("f2b"); P in {0, 1, 2, 4, 8}.
// Variants: `mlab` = tile kernel (all pixels empty) + P insertion draws + resolve draw over [[color(0)]], for the
// formats of F16-S2 at their tile size (and F1 K4 at 32x16 and 16x16); `blend` = P draws with fixed-function
// premultiplied blending (One, OneMinusSrcAlpha) and no imageblock at tile 32x32 and 16x16.  Colour formats
// RGBA16Float and RGBA32Float.
// Per pass: CommandTimer (anchor and tail), warm-up, median of >= 15 repetitions (min, p10, p90 kept).  Derived: slope
// over P (least squares on P = 1, 2, 4, 8), fixed cost (P = 0: init kernel + resolve, or the empty load/store pass),
// ns per fragment (slope / pixels), ratio mlab / blend per plane (blend at the same tile size where it exists, else the
// 32x32 blend).  Every (variant, colour format) is first checked against a CPU composite of P = 2 on 64x64 + 64x1
// pixels (a sentinel: a pipeline that exists but silently does nothing is reported, not timed).
// Negative control: P = 8 must cost measurably more than P = 1 (otherwise the fragments are not shaded).

#include "s23_common.h"

#include <array>
#include <numeric>

namespace f16s23 {
namespace {

using namespace soc;

constexpr u32 kW = 1920, kH = 1080;

struct ColorFmt {
    MTL::PixelFormat fmt;
    const char* name;
    u32 bytes;
    MTL::Texture *base = nullptr, *target = nullptr;
    std::vector<float> baseF; // kW*kH*4 as stored (half-rounded for RGBA16Float)
    MTL::Buffer* readback = nullptr;
};

struct Variant {
    std::string name; // "F1K4_16x16", "blend_32x32"
    bool blend = false;
    FmtCfg f;
    u32 tw = 32, th = 32;
};

struct Built {
    Pso init, ins, res, blend;
    std::string why;
    bool ok = false;
    bool verified = false;
    u32 sampleLen = 0;
};

struct Rig {
    Context* ctx = nullptr;
    MTL::Buffer* params = nullptr;
};

std::vector<PlaneParams> makePlanes(u32 P, bool b2f) {
    Rng rng(0x53C057ull + P);
    std::vector<PlaneParams> v;
    for (u32 i = 0; i < P; ++i) {
        PlaneParams p{};
        p.d = float(i + 1) / float(P + 1);
        p.alpha = float(rng.range(0.2, 0.5));
        p.cr = float(rng.range(0, 4));
        p.cg = float(rng.range(0, 4));
        p.cb = float(rng.range(0, 4));
        p.plane = i;
        p.vw = kW;
        p.vh = kH;
        v.push_back(p);
    }
    // reverse-Z: larger z is nearer.  b2f = far (small z) first.
    if (!b2f) std::reverse(v.begin(), v.end());
    return v;
}

void encodePass(Rig& r, ColorFmt& cf, const Variant& var, const Built& b, const std::vector<PlaneParams>& planes,
                MTL4::CommandBuffer* cmd) {
    Context& ctx = *r.ctx;
    for (size_t i = 0; i < planes.size(); ++i)
        std::memcpy(static_cast<u8*>(r.params->contents()) + i * kSlot, &planes[i], sizeof(PlaneParams));
    PlaneParams full{};
    full.vw = kW;
    full.vh = kH;
    std::memcpy(static_cast<u8*>(r.params->contents()) + 30 * kSlot, &full, sizeof full);

    MTL4::RenderPassDescriptor* pd = MTL4::RenderPassDescriptor::alloc()->init();
    auto* c = pd->colorAttachments()->object(0);
    c->setTexture(cf.target);
    c->setLoadAction(MTL::LoadActionLoad);
    c->setStoreAction(MTL::StoreActionStore);
    pd->setTileWidth(var.tw);
    pd->setTileHeight(var.th);
    if (!var.blend) pd->setImageblockSampleLength(std::max({b.init.sampleLength(), b.ins.sampleLength(), b.res.sampleLength()}));
    MTL4::RenderCommandEncoder* re = cmd->renderCommandEncoder(pd);
    pd->release();
    const u64 base = r.params->gpuAddress();
    auto draw = [&](u32 slot) {
        ctx.table()->setAddress(base + slot * kSlot, 0);
        re->setArgumentTable(ctx.table(), MTL::RenderStageVertex | MTL::RenderStageFragment);
        re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
    };
    if (var.blend) {
        if (!planes.empty()) re->setRenderPipelineState(b.blend.p);
        for (u32 i = 0; i < planes.size(); ++i) draw(i);
    } else {
        re->setRenderPipelineState(b.init.p);
        re->setArgumentTable(ctx.table(), MTL::RenderStageTile);
        re->dispatchThreadsPerTile(MTL::Size::Make(var.tw, var.th, 1));
        if (!planes.empty()) re->setRenderPipelineState(b.ins.p);
        for (u32 i = 0; i < planes.size(); ++i) draw(i);
        re->setRenderPipelineState(b.res.p);
        draw(30);
    }
    re->endEncoding();
}

void restoreBase(Context& ctx, ColorFmt& cf) {
    MTL4::CommandBuffer* cmd = ctx.beginCommands();
    MTL4::ComputeCommandEncoder* ce = cmd->computeCommandEncoder();
    ce->copyFromTexture(cf.base, cf.target);
    ce->endEncoding();
    ctx.submit();
}

double timeRun(Rig& r, ColorFmt& cf, const Variant& var, const Built& b, const std::vector<PlaneParams>& planes) {
    Context& ctx = *r.ctx;
    restoreBase(ctx, cf);
    CommandTimer t(ctx);
    encodePass(r, cf, var, b, planes, t.begin());
    return t.finish() - ctx.emptySpanMs();
}

// CPU composite of `planes` (any order, sorted by z far to near) over the base pixel, compared with the read-back of a
// pass over 64x64 + 64x1 pixels.  Returns the max abs error (HUGE_VAL on a read-back problem).
double verifyPass(Rig& r, ColorFmt& cf, const Variant& var, const Built& b, double* maxDiffFromBase) {
    Context& ctx = *r.ctx;
    const std::vector<PlaneParams> planes = makePlanes(2, true);
    restoreBase(ctx, cf);
    MTL4::CommandBuffer* cmd = ctx.beginCommands();
    encodePass(r, cf, var, b, planes, cmd);
    MTL4::ComputeCommandEncoder* ce = cmd->computeCommandEncoder();
    ce->barrierAfterQueueStages(MTL::StageFragment, MTL::StageBlit, MTL4::VisibilityOptionDevice);
    ce->copyFromTexture(cf.target, 0, 0, MTL::Origin::Make(0, 0, 0), MTL::Size::Make(64, 64, 1), cf.readback, 0, 64 * cf.bytes,
                        64 * 64 * cf.bytes);
    ce->copyFromTexture(cf.target, 0, 0, MTL::Origin::Make(kW - 64, kH - 1, 0), MTL::Size::Make(64, 1, 1), cf.readback,
                        64 * 64 * cf.bytes, 64 * cf.bytes, 64 * cf.bytes);
    ce->endEncoding();
    ctx.submit();
    std::vector<PlaneParams> far2near = planes;
    std::sort(far2near.begin(), far2near.end(), [](const PlaneParams& a, const PlaneParams& c) { return a.d < c.d; });
    double worst = 0, fromBase = 0;
    auto readPx = [&](size_t off, int k) -> double {
        if (cf.bytes == 8) return h2d(static_cast<const u16*>(cf.readback->contents())[off / 2 + size_t(k)]);
        return double(static_cast<const float*>(cf.readback->contents())[off / 4 + size_t(k)]);
    };
    auto check = [&](size_t off, u32 x, u32 y) {
        for (int k = 0; k < 3; ++k) {
            double v = double(cf.baseF[(size_t(y) * kW + x) * 4 + size_t(k)]);
            for (const PlaneParams& p : far2near) {
                const double col[3] = {double(p.cr), double(p.cg), double(p.cb)};
                v = col[k] * double(p.alpha) + (1.0 - double(p.alpha)) * v;
            }
            const double got = readPx(off, k);
            fromBase = std::max(fromBase, std::fabs(got - double(cf.baseF[(size_t(y) * kW + x) * 4 + size_t(k)])));
            const double err = std::fabs(got - v);
            worst = std::max(worst, err - 2e-3 * std::fabs(v)); // allow the half-float rounding of 16-bit targets
        }
    };
    for (u32 y = 0; y < 64; ++y)
        for (u32 x = 0; x < 64; ++x) check((size_t(y) * 64 + x) * cf.bytes, x, y);
    for (u32 x = 0; x < 64; ++x) check(size_t(64 * 64 + x) * cf.bytes, kW - 64 + x, kH - 1);
    if (maxDiffFromBase) *maxDiffFromBase = fromBase;
    return worst;
}

std::string firstLines(const std::string& s0, size_t chars) {
    const size_t ps = s0.find("program_source:");
    const std::string s = ps == std::string::npos ? s0 : "MSL " + s0.substr(ps);
    std::string t = s.substr(0, chars);
    for (char& ch : t)
        if (ch == '\n') ch = ' ';
    return t;
}

void benchCost(Context& ctx, Report& rep) {
    Rig r;
    r.ctx = &ctx;
    r.params = ctx.buffer(32 * kSlot);

    // ---- colour formats and base images ----------------------------------------------------------------------------
    ColorFmt cfs[2] = {{MTL::PixelFormatRGBA16Float, "RGBA16F", 8}, {MTL::PixelFormatRGBA32Float, "RGBA32F", 16}};
    for (ColorFmt& cf : cfs) {
        MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(cf.fmt, kW, kH, false);
        td->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
        td->setStorageMode(MTL::StorageModeShared);
        cf.base = ctx.texture(td);
        td = MTL::TextureDescriptor::texture2DDescriptor(cf.fmt, kW, kH, false);
        td->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
        td->setStorageMode(MTL::StorageModePrivate);
        cf.target = ctx.texture(td);
        cf.readback = ctx.buffer(size_t(64 * 64 + 64) * cf.bytes);
        Rng rng(0xBA5E + cf.bytes);
        cf.baseF.resize(size_t(kW) * kH * 4);
        for (float& f : cf.baseF) f = float(rng.range(0.0, 2.0));
        if (cf.bytes == 8) {
            std::vector<u16> h(cf.baseF.size());
            for (size_t i = 0; i < h.size(); ++i) {
                h[i] = f2h(cf.baseF[i]);
                cf.baseF[i] = float(h2d(h[i]));
            }
            cf.base->replaceRegion(MTL::Region::Make2D(0, 0, kW, kH), 0, h.data(), kW * 8);
        } else {
            cf.base->replaceRegion(MTL::Region::Make2D(0, 0, kW, kH), 0, cf.baseF.data(), kW * 16);
        }
    }

    // ---- variants ---------------------------------------------------------------------------------------------------------
    std::vector<Variant> vars;
    auto addM = [&](const char* name, const char* def, const char* sfx, int fam, int K, u32 tw, u32 th, int bpl) {
        Variant v;
        v.name = std::string(name) + "_" + std::to_string(tw) + "x" + std::to_string(th);
        v.f.name = name;
        v.f.define = def;
        v.f.sfx = sfx;
        v.f.family = fam;
        v.f.K = K;
        v.f.bytesPerLayer = bpl;
        v.tw = tw;
        v.th = th;
        vars.push_back(v);
    };
    addM("F1K4", "MLAB_F1", "k4", 1, 4, 16, 16, 12);
    addM("F1K4", "MLAB_F1", "k4", 1, 4, 32, 16, 12);
    addM("F1K2", "MLAB_F1", "k2", 1, 2, 32, 32, 12);
    addM("F2K6", "MLAB_F2", "k6", 2, 6, 16, 16, 9);
    addM("F2K2", "MLAB_F2", "k2", 2, 2, 32, 32, 9);
    addM("F3K5", "MLAB_F3", "k5", 3, 5, 16, 16, 10);
    addM("F3K2", "MLAB_F3", "k2", 3, 2, 32, 32, 10);
    for (auto [tw, th] : {std::pair<u32, u32>{32, 32}, {16, 16}, {32, 16}}) {
        Variant v;
        v.blend = true;
        v.name = "blend_" + std::to_string(tw) + "x" + std::to_string(th);
        v.tw = tw;
        v.th = th;
        vars.push_back(v);
    }
    MTL::Library* libs[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int fam = 1; fam <= 3; ++fam) {
        try {
            libs[fam] = loadLib(ctx, "s3_cost.metal", {"MLAB_F" + std::to_string(fam)}, true);
        } catch (const BenchError& e) {
            rep.note("F" + std::to_string(fam) + " shader library did not compile: " + firstLines(e.what(), 600));
        }
    }
    MTL::Library* anyLib = libs[1] ? libs[1] : (libs[2] ? libs[2] : libs[3]);
    if (!anyLib) throw BenchError("no shader library compiled");

    const bool validating = std::getenv("MTL_DEBUG_LAYER") != nullptr;
    // built[v][c]
    std::vector<std::array<Built, 2>> built(vars.size());
    for (size_t vi = 0; vi < vars.size(); ++vi)
        for (int ci = 0; ci < 2; ++ci) {
            const Variant& v = vars[vi];
            Built& b = built[vi][size_t(ci)];
            const MTL::PixelFormat fmt = cfs[ci].fmt;
            if (v.blend) {
                DrawPsoDesc d;
                d.vs = "mlab_vs";
                d.fs = "mlab_blend_fs";
                d.color = fmt;
                d.blend = true;
                b.blend = makeDraw(ctx, anyLib, d);
                b.ok = b.blend.p != nullptr;
                b.why = b.blend.err;
                continue;
            }
            if (!libs[v.f.family]) {
                b.why = "library did not compile";
                continue;
            }
            MTL::Library* lib = libs[v.f.family];
            b.init = makeTile(ctx, lib, "mlab_init_" + v.f.sfx, fmt);
            DrawPsoDesc d;
            d.vs = "mlab_vs";
            d.fs = "mlab_lean_" + v.f.sfx;
            d.color = fmt;
            d.colorWrite = false;
            b.ins = makeDraw(ctx, lib, d);
            d.fs = "mlab_res_" + v.f.sfx;
            d.colorWrite = true;
            b.res = makeDraw(ctx, lib, d);
            b.ok = b.init.p && b.ins.p && b.res.p;
            if (!b.init.p) b.why = "tile kernel pipeline: " + b.init.err;
            else if (!b.ins.p) b.why = "insertion pipeline: " + b.ins.err;
            else if (!b.res.p) b.why = "resolve pipeline: " + b.res.err;
            b.sampleLen = std::max({b.init.sampleLength(), b.ins.sampleLength(), b.res.sampleLength()});
            // The validation layer aborts a pass whose per-sample storage exceeds 64 B (B-15): not executed under it.
            if (b.ok && validating) {
                const u64 mem = b.init.p->imageblockMemoryLength(MTL::Size::Make(v.tw, v.th, 1));
                if (b.sampleLen > 64 || mem > ctx.device()->maxThreadgroupMemoryLength()) {
                    b.ok = false;
                    b.why = "not executed under the validation layer (per-sample storage " + std::to_string(b.sampleLen) + " B, tile memory " +
                            std::to_string(mem) + " B: above the 64 B / " + std::to_string(ctx.device()->maxThreadgroupMemoryLength()) +
                            " B limits, the layer aborts)";
                }
            }
            if (b.init.p)
                ctx.log("F16-S3 %s %s: imageblockSampleLength %u B (tile kernel %u, insertion %u, resolve %u)%s", v.name.c_str(), cfs[ci].name, b.sampleLen,
                        b.init.sampleLength(), b.ins.sampleLength(), b.res.sampleLength(), b.ok ? "" : (" -> " + firstLines(b.why, 160)).c_str());
            if (b.init.p)
                rep.value("sample_length." + v.name + "." + cfs[ci].name, "bytes", double(b.sampleLen),
                          {{"K", double(v.f.K)}, {"tile_w", double(v.tw)}, {"tile_h", double(v.th)}}, false);
        }

    // ---- warm-up and sentinel ------------------------------------------------------------------------------------------------
    ctx.warmUp();
    for (size_t vi = 0; vi < vars.size(); ++vi)
        for (int ci = 0; ci < 2; ++ci) {
            Built& b = built[vi][size_t(ci)];
            if (!b.ok) {
                if (!b.why.empty()) rep.note(vars[vi].name + " " + cfs[ci].name + " not measured: " + firstLines(b.why, 300));
                continue;
            }
            try {
                double fromBase = 0;
                const double err = verifyPass(r, cfs[ci], vars[vi], b, &fromBase);
                b.verified = err < 0.05;
                rep.value("sentinel_err." + vars[vi].name + "." + cfs[ci].name, "linear", err, {}, false);
                if (!b.verified) {
                    b.ok = false;
                    b.why = "the pass ran without GPU error but the image does not match the CPU composite (max excess error " + std::to_string(err) +
                            (fromBase < 1e-6 ? "; the colour attachment is UNCHANGED from the loaded image: nothing was drawn or resolved, silent failure; "
                                             : "; the image differs from the loaded image too: garbage; ") +
                            "reported imageblockSampleLength " + std::to_string(b.sampleLen) + " B at tile " + std::to_string(vars[vi].tw) + "x" +
                            std::to_string(vars[vi].th) + ")";
                    rep.note(vars[vi].name + " " + cfs[ci].name + " not measured: " + firstLines(b.why, 300));
                    ctx.log("F16-S3 %s %s: SENTINEL FAILED (err %.3g)", vars[vi].name.c_str(), cfs[ci].name, err);
                }
            } catch (const BenchError& e) {
                b.ok = false;
                b.why = e.what();
                rep.note(vars[vi].name + " " + cfs[ci].name + ": GPU error in the sentinel pass: " + firstLines(e.what(), 300));
            }
        }

    // ---- measurements ---------------------------------------------------------------------------------------------------------
    const std::vector<u32> Ps = ctx.quick() ? std::vector<u32>{0, 1, 4, 8} : std::vector<u32>{0, 1, 2, 4, 8};
    const u32 reps = ctx.quick() ? 7 : std::max<u32>(ctx.reps(), 15);
    struct Curve {
        std::map<u32, double> median; // P -> ms
    };
    std::map<std::string, Curve> curves; // key: variant.fmt.order
    for (size_t ci = 0; ci < 2; ++ci)
        for (size_t vi = 0; vi < vars.size(); ++vi) {
            Built& b = built[vi][ci];
            if (!b.ok) continue;
            for (int o = 0; o < 2; ++o) {
                const bool b2f = o == 0;
                const char* oname = b2f ? "b2f" : "f2b";
                Curve& cur = curves[vars[vi].name + "." + cfs[ci].name + "." + oname];
                for (u32 P : Ps) {
                    if (P == 0 && o == 1) {
                        cur.median[0] = curves[vars[vi].name + "." + cfs[ci].name + ".b2f"].median[0];
                        continue;
                    }
                    const std::vector<PlaneParams> planes = makePlanes(P, b2f);
                    try {
                        ctx.keepWarm(15);
                        timeRun(r, cfs[ci], vars[vi], b, planes); // warm the pipeline
                        const Stats st = ctx.measure([&] { return timeRun(r, cfs[ci], vars[vi], b, planes); }, reps);
                        cur.median[P] = st.median;
                        rep.metric("pass_ms." + vars[vi].name + "." + cfs[ci].name + "." + oname + ".P" + std::to_string(P), "ms", st,
                                   {{"P", double(P)}, {"tile_w", double(vars[vi].tw)}, {"tile_h", double(vars[vi].th)}, {"K", double(vars[vi].f.K)}},
                                   false);
                        ctx.log("F16-S3 %-12s %-7s %s P=%u: median %.4f ms (min %.4f, p10 %.4f, p90 %.4f)", vars[vi].name.c_str(), cfs[ci].name, oname, P,
                                st.median, st.min, st.p10, st.p90);
                    } catch (const BenchError& e) {
                        b.ok = false;
                        rep.note(vars[vi].name + " " + cfs[ci].name + ": GPU error while measuring: " + firstLines(e.what(), 300));
                        break;
                    }
                }
                if (!b.ok) break;
            }
        }

    // ---- derived: slope, fixed cost, ns per fragment, ratio ------------------------------------------------------------------
    auto fit = [&](const Curve& c, double& slope, double& fixed0) {
        std::vector<std::pair<double, double>> pts;
        for (auto& [P, ms] : c.median)
            if (P >= 1) pts.emplace_back(double(P), ms);
        if (pts.size() < 2) return false;
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (auto& [x, y] : pts) {
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        const double n = double(pts.size());
        slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        fixed0 = (sy - slope * sx) / n;
        return true;
    };
    const double px = double(kW) * kH;
    std::map<std::string, double> slopes;
    bool controlPass = true;
    std::string controlText;
    for (auto& [key, cur] : curves) {
        double slope = 0, intercept = 0;
        if (!fit(cur, slope, intercept)) continue;
        slopes[key] = slope;
        const double fixedP0 = cur.median.count(0) ? cur.median.at(0) : 0;
        rep.value("ms_per_plane." + key, "ms", slope, {}, false);
        rep.value("fixed_cost_P0." + key, "ms", fixedP0, {}, false);
        rep.value("fit_intercept." + key, "ms", intercept, {}, false);
        rep.value("ns_per_fragment." + key, "ns", slope * 1e6 / px, {}, false);
        ctx.log("S3TABLE %-26s ms/plane %.4f  fixed(P=0) %.4f  intercept %.4f  ns/fragment %.3f", key.c_str(), slope, fixedP0, intercept, slope * 1e6 / px);
    }
    for (auto& [key, slope] : slopes) {
        // key = variant.fmt.order, variant like "F1K4_16x16" or "blend_32x32"
        const size_t d1 = key.find('.');
        const std::string variant = key.substr(0, d1), rest = key.substr(d1);
        if (variant.rfind("blend_", 0) == 0) continue;
        const std::string tile = variant.substr(variant.find('_') + 1);
        const std::string blendSame = "blend_" + tile + rest, blend32 = "blend_32x32" + rest;
        const std::string use = slopes.count(blendSame) ? blendSame : blend32;
        if (!slopes.count(use) || slopes.at(use) <= 0) continue;
        rep.value("ratio_mlab_over_blend_per_plane." + key, "ratio", slope / slopes.at(use), {}, false);
        ctx.log("S3RATIO %-26s mlab/blend per plane = %.2f (against %s)", key.c_str(), slope / slopes.at(use), use.c_str());
    }
    // Fixed cost (P = 0) ratio: init kernel + resolve against the empty load/store pass.
    for (auto& [key, cur] : curves) {
        if (key.rfind("blend_", 0) == 0 || !cur.median.count(0)) continue;
        const std::string rest = key.substr(key.find('.'));
        const auto it = curves.find("blend_32x32" + rest);
        if (it != curves.end() && it->second.median.count(0))
            rep.value("fixed_cost_over_empty_pass." + key, "ms", cur.median.at(0) - it->second.median.at(0), {}, false);
    }
    // ---- negative control: P = 8 must cost more than P = 1 -------------------------------------------------------------------
    for (auto& [key, cur] : curves) {
        if (!cur.median.count(1) || !cur.median.count(8)) continue;
        const bool ok = cur.median.at(8) > 1.2 * cur.median.at(1);
        if (!ok) {
            controlPass = false;
            controlText += key + " ";
        }
    }
    rep.negative(controlPass && !curves.empty(), controlPass ? "P=8 costs more than 1.2x P=1 for every measured curve (the fragments are shaded; the load/store of the image is a fixed part of P=1)"
                                                              : "P=8 did NOT cost 1.2x P=1 for: " + controlText);
    rep.note("blend P=0 is an empty load/store pass that Metal evidently skips (a few microseconds, far below the time to move 16 MB): compare fixed costs through the fit intercept, not through P=0 of blend");
    rep.note("interval note: P=8 on RGBA32F can exceed the 2 ms single-interval guideline of the harness protocol; "
             "slope = least squares over P = 1, 2, 4, 8; ratio uses blend at the same tile size where it exists, else blend 32x32");
    for (size_t vi = 0; vi < vars.size(); ++vi)
        for (int ci = 0; ci < 2; ++ci)
            if (!built[vi][size_t(ci)].verified)
                rep.status(Status::Partial, vars[vi].name + " " + cfs[ci].name + " was not measured (see notes)");
    if (curves.empty()) rep.status(Status::Failed, "nothing could be measured");
}

} // namespace
} // namespace f16s23

SOC_BENCH("F16-S3", "cost", "MLAB on the tile: cost per plane, layer format and tile size against fixed-function blending",
          f16s23::benchCost);
