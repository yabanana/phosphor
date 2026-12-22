// L13-graph-exhaustive.cpp -- standalone CPU probe of the review (no GPU, not engine code).
// Links the REAL portable render graph of phase/f17 81d38a9ce6b9 and enumerates EVERY graph of a small domain, then checks every
// conflicting pair of accesses over three consecutive frames against an oracle written independently of barrier_plan.cpp.
// Build from the repository root of that revision:
//   clang++ -std=c++20 -O2 -w -Isrc L13-graph-exhaustive.cpp src/rendergraph/{render_graph,aliasing,barrier_plan,tbdr_passes,graph_lint}.cpp -o g && ./g
// Domain D(P,R): P passes in declaration order, each Compute or Raster; R textures, each {transient, persistent import, per-frame import};
// each pass uses each texture in one of: nothing, read at Dispatch (compute) / Vertex / Fragment (raster), write, read+write
// (raster writes are colour attachments: Clear or Preserve).  Every pass has a side effect (nothing is culled).  Invalid graphs are rejected by compile().
// Semantics: a queue barrier (after A, before B) encoded in encoder e orders stages A of every earlier encoder on the queue before stages B of e
// and of every later encoder (SDK text; mode 'own' restricts it to e).  An encoder barrier orders earlier passes of the same encoder.
// Gating Vertex gates the Fragment work of the same pass.  Attachments of one render group are ordered by tile memory.
#include "rendergraph/render_graph.h"
#include "rendergraph/barrier_plan.h"
#include "rendergraph/aliasing.h"
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>
using namespace phosphor; using namespace phosphor::rg;
constexpr int F = 3;
struct Sizer : ResourceSizer { SizeAlign textureSize(u32, const TextureDesc&) const override { return {256, 256}; } SizeAlign bufferSize(u32, const BufferDesc&) const override { return {256, 256}; } };
enum Use { None, RVertex, RFragment, RDispatch, W, RW };
enum Kind { Transient, Persistent, PerFrame, SwapPrev, SwapNext }; // SwapPrev must be texture 0, SwapNext texture 1: the engine exchanges their memory every frame
struct Ev { int f; u32 pos; Stages s; u32 res; bool write, att; };
struct Result { long graphs = 0, ok = 0, pairs = 0, bad = 0; std::map<std::string, long> why; std::map<std::string, std::string> first; };
static bool own = false; static int neg = 0; static BarrierPolicy policy = BarrierPolicy::Conservative; static AliasPolicy alias = AliasPolicy::Greedy;
static std::string describe(const std::vector<int>& type, const std::vector<std::vector<int>>& use, const std::vector<int>& kind) {
    static const char* un[] = {"-", "R@V", "R@F", "R@D", "W", "RW"}; static const char* kn[] = {"transient", "persistent", "perframe", "previous", "next"};
    std::string s; for (size_t r = 0; r < kind.size(); ++r) s += std::string(r ? "," : "") + "T" + std::to_string(r) + "=" + kn[kind[r]];
    for (size_t p = 0; p < type.size(); ++p) { s += std::string(" | ") + (type[p] ? "raster" : "compute"); for (size_t r = 0; r < kind.size(); ++r) s += std::string(" T") + std::to_string(r) + ":" + un[use[p][r]]; }
    return s;
}
static void check(const std::vector<int>& type, const std::vector<std::vector<int>>& use, const std::vector<int>& kind, Result& out) {
    static const Sizer sizer; const int P = type.size(), R = kind.size(); ++out.graphs;
    RenderGraph g; std::vector<TextureRef> t(R); const TextureDesc d{Format::RGBA8Unorm, 8, 8};
    for (int r = 0; r < R; ++r) if (kind[r] != Transient) t[r] = g.importTexture("i", d, ImportContentsDefined | ImportOutput | (kind[r] == PerFrame ? ImportPerFrame : 0u)); std::vector<TextureRef> scratch(P);
    for (int p = 0; p < P; ++p) g.addPass("p", type[p] ? PassType::Raster : PassType::Compute, [&](PassBuilder& b) {
        u32 slot = 0; b.setSideEffect();
        for (int r = 0; r < R; ++r) { const int u = use[p][r]; if (u == None) continue;
            if (!t[r].valid()) t[r] = b.createTexture("t", d);
            if (u == RVertex) b.read(t[r], Usage::ShaderRead, StageVertex); else if (u == RFragment) b.read(t[r], Usage::ShaderRead, StageFragment); else if (u == RDispatch) b.read(t[r], Usage::ShaderRead, StageDispatch);
            else if (type[p]) t[r] = b.writeColor(t[r], slot++, u == RW ? LoadIntent::Preserve : LoadIntent::Clear);
            else { if (u == RW) b.read(t[r], Usage::ShaderRead, StageDispatch); t[r] = b.write(t[r], Usage::ShaderWrite, StageDispatch); } }
        if (type[p] && !slot) b.writeColor(b.createTexture("dummy", d), 0, LoadIntent::Clear); // a raster pass needs an attachment
    }, {});
    const bool swap = R == 2 && kind[0] == SwapPrev && kind[1] == SwapNext; if (swap) for (int p = 0; p < P; ++p) if (use[p][0] >= W) return; // previous is read-only
    CompileOptions o; o.sizer = &sizer; o.barrierPolicy = policy; o.aliasPolicy = alias; CompiledGraph c = compile(g, o); if (!c.ok) return; ++out.ok;
    std::vector<Ev> ev; const u32 n = c.order.size();
    for (int f = 0; f < F; ++f) for (u32 pos = 0; pos < n; ++pos) { const PassNode& pn = g.passes()[c.order[pos]]; auto add = [&](const Access& a, bool w) { const bool att = isAttachment(a.usage); const Stages s = a.stages ? a.stages : Stages(StageFragment); for (Stages b = 1; b; b <<= 1) if (s & b) ev.push_back({f, pos, b, a.resource, w, att}); }; for (auto& a : pn.reads) add(a, false); for (auto& a : pn.writes) add(a, true); }
    // nodes = (frame, pos, stage in {V,F,D}); closure by Warshall on a small bitset
    const int N = F * n * 3; auto si = [](Stages s) { return s == StageVertex ? 0 : s == StageFragment ? 1 : 2; }; auto id = [&](int f, u32 p, int s) { return (f * int(n) + int(p)) * 3 + s; };
    std::vector<unsigned long long> reach(N, 0); static const Stages sv[3] = {StageVertex, StageFragment, StageDispatch};
    for (int f = 0; f < F; ++f) for (auto& pb : c.barriers) for (auto& b : pb.barriers) {
        if (neg == 1 && b.scope == BarrierScope::Queue) continue; if (neg == 2 && b.scope == BarrierScope::Encoder) continue;
        const u32 e = c.encoderOfPosition[pb.position];
        for (int xf = 0; xf < F; ++xf) for (u32 xp = 0; xp < n; ++xp) for (int yf = 0; yf < F; ++yf) for (u32 yp = 0; yp < n; ++yp) {
            const u32 ex = c.encoderOfPosition[xp], ey = c.encoderOfPosition[yp]; bool rel;
            const bool here = yf == f && ey == e && yp >= pb.position;
            if (b.scope == BarrierScope::Encoder) rel = xf == f && ex == e && xp < pb.position && here;
            else rel = (xf < f || (xf == f && ex < e)) && (here || (!own && (yf > f || (yf == f && ey > e))));
            if (!rel) continue; const bool yr = g.passes()[c.order[yp]].type == PassType::Raster, xr = g.passes()[c.order[xp]].type == PassType::Raster;
            for (int xs = 0; xs < 3; ++xs) if ((b.afterStages & sv[xs]) && (xr ? xs < 2 : xs == 2)) for (int ys = 0; ys < 3; ++ys) if (yr ? ys < 2 : ys == 2) if ((b.beforeStages & sv[ys]) || (yr && ys == 1 && (b.beforeStages & StageVertex))) reach[id(xf, xp, xs)] |= 1ull << id(yf, yp, ys);
        }
    }
    for (int k = 0; k < N; ++k) for (int i = 0; i < N; ++i) if (reach[i] >> k & 1) reach[i] |= reach[k];
    std::map<u32, Placement> place; for (auto& p : c.aliasing.placements) place[p.resource] = p; bool bad = false;
    for (auto& x : ev) for (auto& y : ev) {
        if (!(x.f < y.f || (x.f == y.f && x.pos < y.pos)) || !(x.write || y.write)) continue; bool same = x.res == y.res; if (swap && x.res < 2 && y.res < 2) same = ((x.res + x.f) & 1) == ((y.res + y.f) & 1); const bool xi = g.resources()[x.res].imported, yi = g.resources()[y.res].imported;
        if (same) { if (x.f != y.f && xi && (g.resources()[x.res].importFlags & ImportPerFrame)) continue; if (!xi && !place.count(x.res)) continue; }
        else { if (swap && x.res < 2 && y.res < 2) continue; if (xi || yi || !place.count(x.res) || !place.count(y.res)) continue; const auto &a = place[x.res], &b = place[y.res]; if (!(a.offset < b.offset + b.size && b.offset < a.offset + a.size)) continue; }
        ++out.pairs; const u32 gx = c.groupOfPosition[x.pos], gy = c.groupOfPosition[y.pos];
        if (x.f == y.f && gx != ~0u && gx == gy) { if (same && x.att && y.att) continue; }
        if (reach[id(x.f, x.pos, si(x.s))] >> id(y.f, y.pos, si(y.s)) & 1) continue;
        bad = true; const char* kn = same ? (swap && x.res < 2 ? "swapped previous/next pair" : xi ? "persistent import" : "transient, same resource") : "aliased transients"; static const char* sn[] = {"V", "F", "D"};
        const std::string w = std::string(kn) + (x.f == y.f ? ", same frame " : ", across frames ") + (x.write ? "W" : "R") + (y.write ? "W" : "R"); ++out.why[w];
        if (!out.first.count(w)) out.first[w] = describe(type, use, kind) + "  pair p" + std::to_string(c.order[x.pos]) + "@" + sn[si(x.s)] + " frame " + std::to_string(x.f) + " -> p" + std::to_string(c.order[y.pos]) + "@" + sn[si(y.s)] + " frame " + std::to_string(y.f);
    }
    out.bad += bad;
    // Exact characterisation conjecture: violation <=> some written persistent texture has, before its first write in the frame, readers whose
    // stages are not all gated by the stage set of the first reader.
    bool predicted = false; for (int r = 0; r < R; ++r) { if (kind[r] != Persistent) continue; int fw = -1; for (int p = 0; p < P; ++p) if (use[p][r] >= W) { fw = p; break; } if (fw < 0) continue;
        std::vector<int> stages; for (u32 pos = 0; pos < n; ++pos) { const int p = c.order[pos]; if (use[p][r] == None) continue; if (p == fw) break; stages.push_back(use[p][r]); }
        if (stages.size() < 2) continue; const int s0 = stages[0]; for (size_t i = 1; i < stages.size(); ++i) if (stages[i] != s0 && !(s0 == RVertex && stages[i] == RFragment)) predicted = true; }
    if (!swap && predicted != bad) { const char* k = bad ? "UNPREDICTED violation" : "predicted, not violated"; ++out.why[k]; if (!out.first.count(k)) out.first[k] = describe(type, use, kind); }
}
static void run(const char* name, int P, int R, std::vector<int> kinds) {
    Result out; std::vector<int> type(P), kind(R); std::vector<std::vector<int>> use(P, std::vector<int>(R));
    static const std::vector<int> cu = {None, RDispatch, W, RW}, ru = {None, RVertex, RFragment, W, RW};
    auto rec = [&](auto&& self, int p) -> void { if (p == P) { check(type, use, kind, out); return; } for (int ty = 0; ty < 2; ++ty) { type[p] = ty; const auto& us = ty ? ru : cu; auto r2 = [&](auto&& s2, int r) -> void { if (r == R) { self(self, p + 1); return; } for (int u : us) { use[p][r] = u; s2(s2, r + 1); } }; r2(r2, 0); } };
    auto ks = [&](auto&& self, int r) -> void { if (r == R) { rec(rec, 0); return; } for (int k : kinds) { kind[r] = k; self(self, r + 1); } }; ks(ks, 0);
    std::printf("== %s: P=%d R=%d graphs %ld, compiled %ld, ordered conflicting pairs %ld, graphs with violations %ld\n", name, P, R, out.graphs, out.ok, out.pairs, out.bad);
    for (auto& [k, v] : out.why) std::printf("   %-48s %ld  e.g. %s\n", k.c_str(), v, out.first[k].c_str()); std::fflush(stdout);
}
static void runSwap() { // exactly the kinds {previous, next}
    Result out; const int P = 3; std::vector<int> type(P), kind = {SwapPrev, SwapNext}; std::vector<std::vector<int>> use(P, std::vector<int>(2)); static const std::vector<int> cu = {None, RDispatch, W, RW}, ru = {None, RVertex, RFragment, W, RW};
    auto rec = [&](auto&& self, int p) -> void { if (p == P) { check(type, use, kind, out); return; } for (int ty = 0; ty < 2; ++ty) { type[p] = ty; for (int u : ty ? ru : cu) for (int v : ty ? ru : cu) { use[p] = {u, v}; self(self, p + 1); } } }; rec(rec, 0);
    std::printf("== swapped previous/next pair, SDK semantics: graphs %ld, compiled %ld, pairs %ld, graphs with violations %ld\n", out.graphs, out.ok, out.pairs, out.bad); for (auto& [k, v] : out.why) std::printf("   %-48s %ld  e.g. %s\n", k.c_str(), v, out.first[k].c_str()); std::fflush(stdout); }
int main(int argc, char** argv) {
    run("SDK semantics", 3, 1, {Transient, Persistent, PerFrame}); run("SDK semantics", 4, 1, {Transient, Persistent, PerFrame}); run("SDK semantics", 3, 2, {Transient, Persistent, PerFrame});
    run("SDK semantics, transients only", 4, 2, {Transient});
    { Result out; for (int m = 0; m < 1; ++m) runSwap(); }
    policy = BarrierPolicy::Minimal; alias = AliasPolicy::Coloring; run("Minimal/Coloring", 4, 1, {Transient, Persistent, PerFrame}); run("Minimal/Coloring", 3, 2, {Transient, Persistent, PerFrame}); run("Minimal/Coloring, transients only", 4, 2, {Transient});
    policy = BarrierPolicy::Conservative; alias = AliasPolicy::Greedy; own = true; run("barrier limited to its own encoder", 4, 1, {Transient, Persistent, PerFrame}); own = false;
    neg = 1; run("NEGATIVE CONTROL: queue barriers removed", 3, 1, {Transient, Persistent, PerFrame}); neg = 2; run("NEGATIVE CONTROL: encoder barriers removed", 3, 1, {Transient, Persistent, PerFrame});
}
// RESULT (phase/f17 81d38a9ce6b9)
// Graphs with an unordered conflicting pair, engine policy (Conservative/Greedy):
// P=3 R=1: 20 of 1672 compiled; P=4 R=1: 364 of 15008; P=3 R=2: 5280 of 361142; transients only P=4 R=2: 0 of 229126; swapped previous/next pair: 4850 of 12167.
// With L04-frame-barrier.patch applied: 0 in every domain above, also with Minimal/Coloring.
// Barrier limited to its own encoder (not the SDK semantics), P=4 R=1: 588 before the patch, 1785 with it.
// Negative controls P=3 R=1: queue barriers removed 1273 of 1672; encoder barriers removed 320 of 1672 (304 with the patch).
