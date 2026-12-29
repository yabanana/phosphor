#include "rendergraph/aliasing.h"
#include "rendergraph/render_graph.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <random>

using namespace phosphor;
using namespace phosphor::rg;

namespace {

u64 roundUp(u64 v, u64 a) { return (v + a - 1) / a * a; }

// size = bytes rounded up to the alignment; textures and buffers configurable.
struct FakeSizer final : ResourceSizer {
    u64 texAlign = 4096;
    u64 bufAlign = 4096;
    SizeAlign textureSize(u32, const TextureDesc& d) const override {
        return {roundUp(d.estimatedBytes(), texAlign), texAlign};
    }
    SizeAlign bufferSize(u32, const BufferDesc& d) const override { return {roundUp(d.size, bufAlign), bufAlign}; }
};

CompiledGraph placed(const RenderGraph& g, const ResourceSizer& sizer, AliasPolicy policy = AliasPolicy::Greedy) {
    CompiledGraph c = compile(g, {.aliasPolicy = policy}, &sizer);
    REQUIRE(c.ok);
    return c;
}

const Placement* find(const AliasingPlan& plan, u32 resource) {
    for (const Placement& p : plan.placements)
        if (p.resource == resource) return &p;
    return nullptr;
}

BufferRef produce(RenderGraph& g, const char* name, u64 size, Queue q = Queue::Graphics) {
    BufferRef out;
    g.addPass(name, PassType::Compute, q, [&](PassBuilder& b) {
        out = b.write(b.createBuffer(name, {size}), Usage::ShaderWrite, StageDispatch);
    }, nullptr);
    return out;
}

void consume(RenderGraph& g, const char* name, BufferRef r, Queue q = Queue::Graphics) {
    g.addPass(name, PassType::Compute, q, [&](PassBuilder& b) {
        b.read(r, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, nullptr);
}

} // namespace

TEST_CASE("aliasing: disjoint lifetimes share offset 0") {
    RenderGraph g;
    BufferRef a = produce(g, "A", 10000);
    consume(g, "readA", a);
    BufferRef b = produce(g, "B", 8000);
    consume(g, "readB", b);
    FakeSizer sizer;
    const CompiledGraph c = placed(g, sizer);
    const AliasingPlan& plan = c.aliasing;
    REQUIRE_FALSE(c.lifetimes[a.resource].overlaps(c.lifetimes[b.resource]));
    REQUIRE(plan.placements.size() == 2);
    const Placement* pa = find(plan, a.resource);
    const Placement* pb = find(plan, b.resource);
    REQUIRE(pa);
    REQUIRE(pb);
    CHECK(pa->offset == 0);
    CHECK(pb->offset == 0);
    CHECK(pa->aliased);
    CHECK(pb->aliased);
    CHECK(plan.heapSize == 12288);
    CHECK(plan.unaliasedSize == 12288 + 8192);
}

TEST_CASE("aliasing: overlapping lifetimes do not intersect") {
    RenderGraph g;
    BufferRef a = produce(g, "A", 5000);
    BufferRef b = produce(g, "B", 9000);
    g.addPass("use", PassType::Compute, [&](PassBuilder& p) {
        p.read(a, Usage::ShaderRead, StageDispatch);
        p.read(b, Usage::ShaderRead, StageDispatch);
        p.setSideEffect();
    }, nullptr);
    FakeSizer sizer;
    const CompiledGraph c = placed(g, sizer);
    const AliasingPlan& plan = c.aliasing;
    REQUIRE(plan.placements.size() == 2);
    CHECK_FALSE(rangesIntersect(plan.placements[0], plan.placements[1]));
    CHECK_FALSE(plan.placements[0].aliased);
    CHECK_FALSE(plan.placements[1].aliased);
    CHECK(plan.heapSize == plan.unaliasedSize);
}

TEST_CASE("aliasing: imported, memoryless and unused resources are not placed") {
    RenderGraph g;
    BufferRef imp = g.importBuffer("imp", {4096}, ImportContentsDefined | ImportOutput);
    BufferRef a = produce(g, "A", 4096);
    TextureRef m;
    g.addPass("M", PassType::Raster, [&](PassBuilder& p) {
        m = p.writeColor(p.createTexture("M", {Format::RGBA8Unorm, 64, 64}), 0, LoadIntent::Clear);
        p.setSideEffect();
    }, nullptr);
    // Culled chain: nobody consumes it.
    BufferRef dead = produce(g, "dead", 4096);
    g.addPass("use", PassType::Compute, [&](PassBuilder& p) {
        p.read(a, Usage::ShaderRead, StageDispatch);
        p.write(imp, Usage::ShaderWrite, StageDispatch);
    }, nullptr);
    FakeSizer sizer;
    const CompiledGraph c = placed(g, sizer);
    const AliasingPlan& plan = c.aliasing;
    REQUIRE(c.memoryless[m.resource]);
    REQUIRE(plan.placements.size() == 1);
    CHECK(plan.placements[0].resource == a.resource);
    CHECK_FALSE(find(plan, imp.resource));
    CHECK_FALSE(find(plan, m.resource));
    CHECK_FALSE(find(plan, dead.resource));
}

TEST_CASE("aliasing: empty graph gives an empty plan") {
    RenderGraph g;
    FakeSizer sizer;
    const CompiledGraph c = placed(g, sizer);
    const AliasingPlan& plan = c.aliasing;
    CHECK(plan.placements.empty());
    CHECK(plan.heapSize == 0);
    CHECK(plan.unaliasedSize == 0);
}

TEST_CASE("aliasing: mixed alignments are respected") {
    RenderGraph g;
    FakeSizer sizer;
    sizer.bufAlign = 4096;
    sizer.texAlign = 65536;
    BufferRef small = produce(g, "small", 4096 + 1);
    TextureRef tex;
    g.addPass("tex", PassType::Compute, [&](PassBuilder& p) {
        tex = p.write(p.createTexture("tex", {Format::RGBA8Unorm, 100, 100, 1, 1, 1}), Usage::ShaderWrite,
                      StageDispatch);
    }, nullptr);
    BufferRef tail = produce(g, "tail", 100);
    g.addPass("use", PassType::Compute, [&](PassBuilder& p) {
        p.read(small, Usage::ShaderRead, StageDispatch);
        p.read(tex, Usage::ShaderRead, StageDispatch);
        p.read(tail, Usage::ShaderRead, StageDispatch);
        p.setSideEffect();
    }, nullptr);
    const CompiledGraph c = placed(g, sizer);
    const AliasingPlan& plan = c.aliasing;
    REQUIRE(plan.placements.size() == 3);
    CHECK(find(plan, tex.resource)->offset % 65536 == 0);
    CHECK(find(plan, small.resource)->offset % 4096 == 0);
    CHECK(find(plan, tail.resource)->offset % 4096 == 0);
    for (size_t i = 0; i < plan.placements.size(); ++i)
        for (size_t j = i + 1; j < plan.placements.size(); ++j)
            CHECK_FALSE(rangesIntersect(plan.placements[i], plan.placements[j]));
    CHECK(plan.heapSize <= plan.unaliasedSize);
}

TEST_CASE("aliasing: padding is no part of the lower bound, and a tie above it keeps Greedy's layout") {
    struct : ResourceSizer {
        SizeAlign textureSize(u32, const TextureDesc& d) const override { return {d.estimatedBytes(), 256}; }
        SizeAlign bufferSize(u32, const BufferDesc& d) const override { return {d.size, 256}; }
    } sizer;
    RenderGraph g;
    std::array<BufferRef, 5> buffers;
    for (BufferRef& b : buffers) b = produce(g, "produce", 100);
    for (const BufferRef& b : buffers) consume(g, "read", b);
    for (const AliasPolicy policy : {AliasPolicy::Greedy, AliasPolicy::Coloring}) {
        const AliasingPlan plan = placed(g, sizer, policy).aliasing;
        CHECK(plan.maxLiveSize == 5 * 100);
        CHECK(plan.heapSize == 4 * 256 + 100);
        for (size_t i = 0; i < buffers.size(); ++i) CHECK(find(plan, buffers[i].resource)->offset == i * 256);
    }
}

TEST_CASE("aliasing: the resources of a render group are alive in the whole group") {
    RenderGraph g;
    BufferRef   s      = produce(g, "S", 64 * 64 * 4);
    TextureRef  screen = g.importTexture("screen", {Format::RGBA8Unorm, 64, 64}, ImportOutput), t;
    g.addPass("reads S", PassType::Raster, [&](PassBuilder& b) {
        b.read(s, Usage::ShaderRead, StageFragment);
        b.writeColor(screen, 0, LoadIntent::Clear);
    }, nullptr);
    g.addPass("clears T", PassType::Raster, [&](PassBuilder& b) {
        t = b.writeColor(b.createTexture("T", {Format::RGBA8Unorm, 64, 64}), 1, LoadIntent::Clear);
    }, nullptr);
    g.addPass("reads T", PassType::Compute, [&](PassBuilder& b) {
        b.read(t, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, nullptr);
    const FakeSizer     sizer;
    const CompiledGraph fused = placed(g, sizer);
    REQUIRE(fused.renderGroups.size() == 1); // its clear of T comes before the read of S
    CHECK_FALSE(rangesIntersect(*find(fused.aliasing, s.resource), *find(fused.aliasing, t.resource)));
    const CompiledGraph apart = compile(g, {.fuseRasterPasses = false}, &sizer);
    REQUIRE(apart.renderGroups.size() == 2);
    CHECK(rangesIntersect(*find(apart.aliasing, s.resource), *find(apart.aliasing, t.resource)));
}

TEST_CASE("aliasing: AliasPolicy::None lays resources back to back without aliased flags") {
    RenderGraph g;
    BufferRef a = produce(g, "A", 10000);
    consume(g, "readA", a);
    BufferRef b = produce(g, "B", 8000);
    consume(g, "readB", b);
    FakeSizer sizer;
    const AliasingPlan plan = placed(g, sizer, AliasPolicy::None).aliasing;
    REQUIRE(plan.placements.size() == 2);
    CHECK(plan.heapSize == plan.unaliasedSize);
    CHECK(plan.placements[0].offset == 0);
    CHECK(plan.placements[1].offset == 12288);
    for (const Placement& p : plan.placements) CHECK_FALSE(p.aliased);
}

TEST_CASE("aliasing: async compute resources share memory with nothing") {
    RenderGraph g;
    BufferRef a = produce(g, "A", 4096, Queue::AsyncCompute);
    consume(g, "readA", a, Queue::AsyncCompute);
    BufferRef b = produce(g, "B", 4096);
    consume(g, "readB", b);
    BufferRef d = produce(g, "D", 4096);
    consume(g, "readD", d);
    FakeSizer sizer;
    const CompiledGraph c = placed(g, sizer);
    const AliasingPlan& plan = c.aliasing;
    REQUIRE(plan.placements.size() == 3);
    const Placement* pa = find(plan, a.resource);
    REQUIRE(pa);
    CHECK_FALSE(pa->aliased);
    CHECK_FALSE(rangesIntersect(*pa, *find(plan, b.resource)));
    CHECK_FALSE(rangesIntersect(*pa, *find(plan, d.resource)));
    // B and D remain free to share with each other.
    CHECK(find(plan, b.resource)->offset == find(plan, d.resource)->offset);
    CHECK(plan.heapSize == 8192);
}

TEST_CASE("aliasing: deterministic") {
    RenderGraph g;
    for (int i = 0; i < 6; ++i) {
        BufferRef r = produce(g, "R", 4096 * (1 + i % 3));
        consume(g, "C", r);
    }
    FakeSizer sizer;
    const AliasingPlan p1 = placed(g, sizer).aliasing;
    const AliasingPlan p2 = placed(g, sizer).aliasing;
    REQUIRE(p1.placements.size() == p2.placements.size());
    for (size_t i = 0; i < p1.placements.size(); ++i) {
        CHECK(p1.placements[i].resource == p2.placements[i].resource);
        CHECK(p1.placements[i].offset == p2.placements[i].offset);
        CHECK(p1.placements[i].size == p2.placements[i].size);
        CHECK(p1.placements[i].aliased == p2.placements[i].aliased);
    }
    CHECK(p1.heapSize == p2.heapSize);
    // Ordered by resource index.
    for (size_t i = 1; i < p1.placements.size(); ++i)
        CHECK(p1.placements[i - 1].resource < p1.placements[i].resource);
}

TEST_CASE("aliasing: randomized graphs keep the placement invariants") {
    std::mt19937 rng(12345);
    auto rnd = [&](u32 lo, u32 hi) { return std::uniform_int_distribution<u32>(lo, hi)(rng); };
    const u64 aligns[] = {256, 4096, 16384, 65536};

    for (int iter = 0; iter < 200; ++iter) {
        RenderGraph g;
        std::vector<BufferRef>  bufs;
        std::vector<TextureRef> texs;
        const u32 passCount = rnd(2, 14);
        for (u32 p = 0; p < passCount; ++p) {
            const bool async = rnd(0, 9) == 0;
            g.addPass("p", PassType::Compute, async ? Queue::AsyncCompute : Queue::Graphics,
                      [&](PassBuilder& b) {
                          // Reads of already-written resources.
                          for (u32 k = rnd(0, 2); k > 0; --k) {
                              if (!bufs.empty() && rnd(0, 1)) {
                                  b.read(bufs[rnd(0, u32(bufs.size() - 1))], Usage::ShaderRead, StageDispatch);
                              } else if (!texs.empty()) {
                                  b.read(texs[rnd(0, u32(texs.size() - 1))], Usage::ShaderRead, StageDispatch);
                              }
                          }
                          // New resources.
                          for (u32 k = rnd(0, 2); k > 0; --k) {
                              if (rnd(0, 1)) {
                                  u32 sz = rnd(1, 300000);
                                  bufs.push_back(b.write(b.createBuffer("b", {sz}), Usage::ShaderWrite,
                                                         StageDispatch));
                              } else {
                                  TextureDesc d{Format::RGBA8Unorm, rnd(1, 300), rnd(1, 300), 1, 1, 1};
                                  texs.push_back(b.write(b.createTexture("t", d), Usage::ShaderWrite,
                                                         StageDispatch));
                              }
                          }
                          b.setSideEffect();
                      }, nullptr);
        }
        FakeSizer sizer;
        sizer.bufAlign = aligns[rnd(0, 3)];
        sizer.texAlign = aligns[rnd(0, 3)];
        const CompiledGraph c = placed(g, sizer);
        const AliasingPlan& plan = c.aliasing;

        // Lifetimes as widened by the async rule.
        std::vector<Lifetime> life = c.lifetimes;
        for (u32 pi = 0; pi < g.passes().size(); ++pi) {
            if (g.passes()[pi].queue != Queue::AsyncCompute || c.culled(pi)) continue;
            for (const Access& a : g.passes()[pi].reads) life[a.resource] = {0, u32(c.order.size() - 1)};
            for (const Access& a : g.passes()[pi].writes) life[a.resource] = {0, u32(c.order.size() - 1)};
        }

        u64 maxEnd = 0;
        for (const Placement& p : plan.placements) {
            const ResourceNode& n = g.resources()[p.resource];
            const u64 align = n.kind == ResourceKind::Texture ? sizer.texAlign : sizer.bufAlign;
            CHECK(p.offset % align == 0);
            maxEnd = std::max(maxEnd, p.offset + p.size);
        }
        CHECK(plan.heapSize >= maxEnd);
        CHECK(plan.heapSize <= plan.unaliasedSize);
        for (size_t i = 0; i < plan.placements.size(); ++i) {
            bool intersectsOther = false;
            for (size_t j = 0; j < plan.placements.size(); ++j) {
                if (i == j) continue;
                const bool ranges = rangesIntersect(plan.placements[i], plan.placements[j]);
                if (life[plan.placements[i].resource].overlaps(life[plan.placements[j].resource]))
                    CHECK_FALSE(ranges);
                intersectsOther = intersectsOther || ranges;
            }
            CHECK(plan.placements[i].aliased == intersectsOther);
        }
    }
}

// ---------------------------------------------------------------------------
// OPT-1.3 -- AliasPolicy::Coloring / ColoringStageClass
// ---------------------------------------------------------------------------

#include "rendergraph/optimizer/optimizer.h"
#include "rendergraph/scenario.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

struct Interval {
    u32 first = 0, last = 0; // pass positions, inclusive
    u64 size = 4096;
    bool raster = false;     // its first and last passes are raster passes (accesses at StageFragment)
};

// One pass per position; resource i is written in pass first and read
// in pass last (write-only when first == last).  The raster passes clear one
// imported target: they stay apart.
std::vector<BufferRef> buildIntervals(RenderGraph& g, const std::vector<Interval>& iv) {
    TextureRef target = g.importTexture("target", {Format::RGBA8Unorm, 64, 64}, ImportOutput);
    u32 passes = 1;
    for (const Interval& i : iv) passes = std::max(passes, i.last + 1);
    std::vector<BufferRef> refs(iv.size());
    for (u32 p = 0; p < passes; ++p) {
        const bool raster = std::any_of(iv.begin(), iv.end(), [p](const Interval& i) {
            return i.raster && (i.first == p || i.last == p);
        });
        const Stages st = raster ? StageFragment : StageDispatch;
        g.addPass("p", raster ? PassType::Raster : PassType::Compute, [&](PassBuilder& b) {
            for (u32 i = 0; i < iv.size(); ++i) {
                if (iv[i].last == p && iv[i].first != p) b.read(refs[i], Usage::ShaderRead, st);
                if (iv[i].first == p) refs[i] = b.write(b.createBuffer("r", {iv[i].size}), Usage::ShaderWrite, st);
            }
            if (raster) target = b.writeColor(target, 0, LoadIntent::Clear);
            b.setSideEffect();
        }, nullptr);
    }
    return refs;
}

std::vector<Lifetime> widenedLifetimes(const RenderGraph& g, const CompiledGraph& c) {
    std::vector<Lifetime> life = c.lifetimes;
    for (u32 pi = 0; pi < g.passes().size(); ++pi) {
        if (g.passes()[pi].queue != Queue::AsyncCompute || c.culled(pi)) continue;
        for (const Access& a : g.passes()[pi].reads) life[a.resource] = {0, u32(c.order.size() - 1)};
        for (const Access& a : g.passes()[pi].writes) life[a.resource] = {0, u32(c.order.size() - 1)};
    }
    return life;
}

// Independent checker of a plan: no two placements with overlapping lifetimes
// share a byte, alignment honoured, the aliased flag is exact, the heap
// covers every placement and is at least the lower bound.
bool planIsValid(const RenderGraph& g, const CompiledGraph& c, const AliasingPlan& plan, const ResourceSizer& sizer) {
    const std::vector<Lifetime> life = widenedLifetimes(g, c);
    u64 maxEnd = 0;
    for (const Placement& p : plan.placements) {
        const ResourceNode& n = g.resources()[p.resource];
        const SizeAlign sa = n.kind == ResourceKind::Texture ? sizer.textureSize(p.resource, n.texture)
                                                             : sizer.bufferSize(p.resource, n.buffer);
        if (p.size != sa.size) return false;
        if (sa.align > 1 && p.offset % sa.align != 0) return false;
        maxEnd = std::max(maxEnd, p.offset + p.size);
    }
    if (plan.heapSize < maxEnd || plan.heapSize < plan.maxLiveSize) return false;
    for (size_t i = 0; i < plan.placements.size(); ++i) {
        bool any = false;
        for (size_t j = 0; j < plan.placements.size(); ++j) {
            if (i == j) continue;
            const bool ranges = rangesIntersect(plan.placements[i], plan.placements[j]);
            if (ranges && life[plan.placements[i].resource].overlaps(life[plan.placements[j].resource])) return false;
            any = any || ranges;
        }
        if (plan.placements[i].aliased != any) return false;
    }
    return true;
}

u32 stageClassOf(const RenderGraph& g, const CompiledGraph& c, u32 resource) {
    u32 k = 0;
    for (u32 pi = 0; pi < g.passes().size(); ++pi) {
        if (c.culled(pi)) continue;
        auto add = [&](const Access& a) {
            if (a.resource != resource) return;
            if (a.stages & StageRaster) k |= 1u;
            if (a.stages & (StageDispatch | StageBlit | StageAccelerationStructure)) k |= 2u;
        };
        for (const Access& a : g.passes()[pi].reads) add(a);
        for (const Access& a : g.passes()[pi].writes) add(a);
    }
    return k;
}

bool neverMixesClasses(const RenderGraph& g, const CompiledGraph& c, const AliasingPlan& plan) {
    for (size_t i = 0; i < plan.placements.size(); ++i)
        for (size_t j = i + 1; j < plan.placements.size(); ++j)
            if (rangesIntersect(plan.placements[i], plan.placements[j]) &&
                stageClassOf(g, c, plan.placements[i].resource) != stageClassOf(g, c, plan.placements[j].resource))
                return false;
    return true;
}

} // namespace

TEST_CASE("coloring: Greedy above the lower bound, Coloring reaches it") {
    // Found by search: size-descending first fit needs 13 units, the lower bound is 12.
    const std::vector<Interval> iv = {{2, 5, 3 * 4096}, {3, 4, 3 * 4096}, {3, 5, 3 * 4096},
                                      {4, 4, 3 * 4096}, {5, 5, 4 * 4096}};
    RenderGraph g;
    const auto refs = buildIntervals(g, iv);
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    for (u32 i = 0; i < iv.size(); ++i) REQUIRE(c.lifetimes[refs[i].resource].first == iv[i].first);
    FakeSizer sizer;
    const AliasingPlan greedy   = placed(g, sizer, AliasPolicy::Greedy).aliasing;
    const AliasingPlan coloring = placed(g, sizer, AliasPolicy::Coloring).aliasing;
    CHECK(greedy.maxLiveSize == 12 * 4096);
    CHECK(greedy.heapSize > greedy.maxLiveSize);
    CHECK(coloring.heapSize == coloring.maxLiveSize);
    CHECK(planIsValid(g, c, greedy, sizer));
    CHECK(planIsValid(g, c, coloring, sizer));
}

TEST_CASE("coloring: random interval sets never exceed Greedy, plans are valid") {
    std::mt19937 rng(777);
    auto rnd = [&](u32 lo, u32 hi) { return std::uniform_int_distribution<u32>(lo, hi)(rng); };
    const u64 aligns[] = {256, 4096, 16384, 65536};
    u32 strictlySmaller = 0, reachedBound = 0;
    const int cases = 400;
    for (int iter = 0; iter < cases; ++iter) {
        std::vector<Interval> iv(rnd(2, 14));
        const u32 passes = rnd(2, 10);
        for (Interval& i : iv) {
            i.first  = rnd(0, passes - 1);
            i.last   = rnd(i.first, passes - 1);
            i.size   = rnd(1, 400000);
            i.raster = rnd(0, 1) != 0;
        }
        RenderGraph g;
        buildIntervals(g, iv);
        const CompiledGraph c = compile(g);
        REQUIRE(c.ok);
        FakeSizer sizer;
        sizer.bufAlign = aligns[rnd(0, 3)];
        const AliasingPlan greedy   = placed(g, sizer, AliasPolicy::Greedy).aliasing;
        const AliasingPlan coloring = placed(g, sizer, AliasPolicy::Coloring).aliasing;
        const AliasingPlan staged   = placed(g, sizer, AliasPolicy::ColoringStageClass).aliasing;
        CHECK(coloring.heapSize <= greedy.heapSize);
        CHECK(coloring.heapSize >= coloring.maxLiveSize);
        CHECK(staged.heapSize >= staged.maxLiveSize);
        CHECK(staged.heapSize <= staged.unaliasedSize);
        CHECK(coloring.maxLiveSize == greedy.maxLiveSize);
        CHECK(planIsValid(g, c, greedy, sizer));
        CHECK(planIsValid(g, c, coloring, sizer));
        CHECK(planIsValid(g, c, staged, sizer));
        CHECK(neverMixesClasses(g, c, staged));
        const AliasingPlan none = placed(g, sizer, AliasPolicy::None).aliasing;
        CHECK(none.heapSize == none.unaliasedSize);
        CHECK(none.maxLiveSize == greedy.maxLiveSize);
        CHECK(planIsValid(g, c, none, sizer));
        CHECK(std::ranges::none_of(none.placements, &Placement::aliased));
        const AliasingPlan again = placed(g, sizer, AliasPolicy::Coloring).aliasing;
        CHECK(again.heapSize == coloring.heapSize); // deterministic
        if (coloring.heapSize < greedy.heapSize) ++strictlySmaller;
        if (coloring.heapSize == coloring.maxLiveSize) ++reachedBound;
    }
    MESSAGE("coloring smaller than greedy in " << strictlySmaller << "/" << cases << ", at the bound in " << reachedBound);
    CHECK(strictlySmaller > 0);
}

TEST_CASE("coloring: stage class policy never mixes classes") {
    // Raster-only R and compute-only C with disjoint lifetimes, then a second
    // raster resource: R and R2 may share, C may not share with either.
    const std::vector<Interval> iv = {{0, 1, 8192, true}, {2, 3, 8192, false}, {4, 5, 8192, true}};
    RenderGraph g;
    const auto refs = buildIntervals(g, iv);
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    FakeSizer sizer;
    const AliasingPlan coloring = placed(g, sizer, AliasPolicy::Coloring).aliasing;
    const AliasingPlan staged   = placed(g, sizer, AliasPolicy::ColoringStageClass).aliasing;
    CHECK(coloring.heapSize == 8192);
    CHECK(staged.heapSize == 16384);
    CHECK(staged.heapSize >= staged.maxLiveSize);
    CHECK(neverMixesClasses(g, c, staged));
    CHECK(planIsValid(g, c, staged, sizer));
    CHECK(find(staged, refs[0].resource)->offset == find(staged, refs[2].resource)->offset);
    CHECK(find(staged, refs[1].resource)->offset != find(staged, refs[0].resource)->offset);
}

TEST_CASE("coloring: async resources stay alive all frame, alignment honoured") {
    RenderGraph g;
    FakeSizer sizer;
    sizer.bufAlign = 16384;
    BufferRef a = produce(g, "A", 4096, Queue::AsyncCompute);
    consume(g, "readA", a, Queue::AsyncCompute);
    BufferRef b = produce(g, "B", 4096);
    consume(g, "readB", b);
    BufferRef d = produce(g, "D", 20000);
    consume(g, "readD", d);
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    for (const AliasPolicy p : {AliasPolicy::Coloring, AliasPolicy::ColoringStageClass}) {
        const AliasingPlan plan = placed(g, sizer, p).aliasing;
        REQUIRE(plan.placements.size() == 3);
        CHECK(planIsValid(g, c, plan, sizer));
        const Placement* pa = find(plan, a.resource);
        CHECK_FALSE(rangesIntersect(*pa, *find(plan, b.resource)));
        CHECK_FALSE(rangesIntersect(*pa, *find(plan, d.resource)));
        for (const Placement& pl : plan.placements) CHECK(pl.offset % 16384 == 0);
    }
}

TEST_CASE("coloring: checker detects an overlapping placement (negative control)") {
    const std::vector<Interval> iv = {{0, 2, 4096}, {1, 3, 4096}, {3, 4, 4096}};
    RenderGraph g;
    buildIntervals(g, iv);
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    FakeSizer sizer;
    AliasingPlan plan = placed(g, sizer, AliasPolicy::Coloring).aliasing;
    REQUIRE(planIsValid(g, c, plan, sizer));
    // Resources 0 and 1 are alive together: put 1 on top of 0.
    plan.placements[1].offset = plan.placements[0].offset;
    CHECK_FALSE(planIsValid(g, c, plan, sizer));
    // A misaligned offset is caught too.
    plan = placed(g, sizer, AliasPolicy::Coloring).aliasing;
    plan.placements[2].offset += 1;
    CHECK_FALSE(planIsValid(g, c, plan, sizer));
}

TEST_CASE("coloring: scenario graphs, 1-3 views") {
    const bool table = std::getenv("PHOSPHOR_ALIAS_TABLE") != nullptr;
    EstimatedSizer sizer;
    for (u32 index = 0; index < scenarioCount(); ++index) {
        for (u32 views = 1; views <= 3; ++views) {
            RenderGraph g;
            const TextureRef drawable =
                g.importTexture("Drawable", {Format::BGRA8Srgb, 1920, 1080}, ImportOutput | ImportPerFrame);
            ScenarioParams params;
            params.views = views;
            Scenario s;
            std::string error;
            REQUIRE_MESSAGE(buildScenario(index, params, g, drawable, s, {}, &error), error);
            u64 heap[3] = {}, maxLive = 0;
            const AliasPolicy policies[3] = {AliasPolicy::Greedy, AliasPolicy::Coloring, AliasPolicy::ColoringStageClass};
            for (int k = 0; k < 3; ++k) {
                const CompiledGraph c = placed(g, sizer, policies[k]);
                CHECK(planIsValid(g, c, c.aliasing, sizer));
                if (k == 2) CHECK(neverMixesClasses(g, c, c.aliasing));
                heap[k] = c.aliasing.heapSize;
                maxLive = c.aliasing.maxLiveSize;
            }
            CHECK(heap[1] <= heap[0]);
            CHECK(heap[1] >= maxLive);
            CHECK(heap[2] >= maxLive);
            if (table)
                std::printf("scenario %u views %u: greedy %llu coloring %llu coloring-stage %llu maxLive %llu\n", index, views,
                            (unsigned long long)heap[0], (unsigned long long)heap[1], (unsigned long long)heap[2],
                            (unsigned long long)maxLive);
        }
    }
}
