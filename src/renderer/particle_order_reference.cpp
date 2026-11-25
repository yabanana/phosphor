#include "renderer/particle_order_reference.h"

#include "renderer/f16_names.h"
#include "renderer/particle_order_math.h"

#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <system_error>

namespace phosphor {

static_assert(std::endian::native == std::endian::little, "the order dump is little-endian: words are written as they are in memory");

namespace {

constexpr u64 alignUp256(u64 value) { return (value + 255u) / 256u * 256u; }

} // namespace

ParticleOrderMode particleOrderMode(const LaunchOptions& o) {
    if (!o.particleSortGiven) return ParticleOrderMode::None; // F16 ticket 32 staging (R2)
    return o.particleSort ? ParticleOrderMode::Sorted : ParticleOrderMode::Identity;
}

void fillParticleOrderParams(GPUParticleParams& params, const float view[16], float nearPlane) {
    params.viewRow[0] = -view[2];
    params.viewRow[1] = -view[6];
    params.viewRow[2] = -view[10];
    params.viewRow[3] = -view[14];
    params.nearPlane = nearPlane;
    params.sortSlices = PARTICLE_SORT_SLICES;
    params.flags |= PARTICLE_PARAM_SORT;
}

ParticleOrderReference particleOrderReference(std::span<const GPUParticle> pool, const GPUParticleParams& params,
                                              ParticleOrderDirection direction) {
    ParticleOrderReference ref;
    const size_t           n = pool.size();
    std::vector<u32>       keys(n, 0u);
    for (size_t i = 0; i < n; ++i) {
        keys[i] = particleOrderKey(pool[i], params);
        ref.keyMin = std::min(ref.keyMin, keys[i]);
        ref.keyMax = std::max(ref.keyMax, keys[i]);
    }
    ref.shift = particleSliceShift(ref.keyMin, ref.keyMax, params.sortSlices);
    std::vector<u32> slice(n, 0u);
    for (size_t i = 0; i < n; ++i) slice[i] = particleSlice(keys[i], ref.keyMin, ref.shift);
    ref.order.resize(n);
    std::iota(ref.order.begin(), ref.order.end(), 0u);
    if (direction == ParticleOrderDirection::BackToFront)
        std::stable_sort(ref.order.begin(), ref.order.end(), [&slice](u32 a, u32 b) { return slice[a] > slice[b]; });
    else
        std::stable_sort(ref.order.begin(), ref.order.end(), [&slice](u32 a, u32 b) { return slice[a] < slice[b]; });
    std::vector<u32> distinct = slice;
    std::sort(distinct.begin(), distinct.end());
    ref.slices = static_cast<u32>(std::unique(distinct.begin(), distinct.end()) - distinct.begin());
    return ref;
}

ParticleOrderLayout particleOrderLayout(u32 capacity) {
    const u32 groupCount = (capacity + PARTICLE_STEP_GROUP - 1u) >> PARTICLE_STEP_GROUP_SHIFT;
    ParticleOrderLayout l;
    l.order = 0;
    l.keys = l.order + alignUp256(static_cast<u64>(capacity) * sizeof(u32));
    l.rank = l.keys + alignUp256(static_cast<u64>(capacity) * sizeof(u32));
    l.hist = l.rank + alignUp256(static_cast<u64>(capacity) * sizeof(u32));
    l.header = l.hist + alignUp256(static_cast<u64>(groupCount) * PARTICLE_SORT_SLICES * sizeof(u32));
    l.bytes = l.header + static_cast<u64>(PARTICLE_ORDER_HEADER_WORDS) * sizeof(u32);
    return l;
}

ParticleOrderCheck compareParticleOrder(std::span<const u32> gpuOrder, u32 gpuKeyMin, u32 gpuKeyMax, std::span<const GPUParticle> pool,
                                        const GPUParticleParams& params, ParticleOrderMode mode) {
    ParticleOrderCheck c;
    if (mode == ParticleOrderMode::None) return c;
    c.checked = true;
    c.compared = pool.size();
    auto note = [&c](u64 i) {
        if (c.mismatches == 0) c.firstMismatch = i;
        ++c.mismatches;
    };
    if (mode == ParticleOrderMode::Identity) {
        c.identity = true;
        for (u64 i = 0; i < c.compared; ++i)
            if (i >= gpuOrder.size() || gpuOrder[static_cast<size_t>(i)] != static_cast<u32>(i)) note(i);
        return c;
    }
    const ParticleOrderReference ref = particleOrderReference(pool, params);
    const ParticleOrderReference front = particleOrderReference(pool, params, ParticleOrderDirection::FrontToBack);
    for (u64 i = 0; i < c.compared; ++i) {
        const size_t k = static_cast<size_t>(i);
        if (k >= gpuOrder.size() || gpuOrder[k] != ref.order[k]) note(i);
        if (k >= gpuOrder.size() || gpuOrder[k] != front.order[k]) ++c.controlMismatches;
    }
    c.gpuKeyMin = gpuKeyMin;
    c.gpuKeyMax = gpuKeyMax;
    c.cpuKeyMin = ref.keyMin;
    c.cpuKeyMax = ref.keyMax;
    c.boundsOk = gpuKeyMin == ref.keyMin && gpuKeyMax == ref.keyMax;
    c.slices = ref.slices;
    return c;
}

std::string formatParticleSortField(const ParticleOrderCheck& o) {
    if (!o.checked) return {};
    const std::string mismatches = std::to_string(o.mismatches) + " of " + std::to_string(o.compared) + ", first " + std::to_string(o.firstMismatch);
    if (o.identity) return o.pass() ? "sort ok (identity)" : "sort FAIL (" + mismatches + "; identity)";
    const std::string tail = "slices " + std::to_string(o.slices) + ", control " + std::to_string(o.controlMismatches) + ")";
    if (o.pass()) return "sort ok (" + tail;
    std::string out = "sort FAIL (";
    if (o.mismatches > 0) out += mismatches + "; ";
    if (!o.boundsOk)
        out += "bounds gpu " + std::to_string(o.gpuKeyMin) + " " + std::to_string(o.gpuKeyMax) + " cpu " + std::to_string(o.cpuKeyMin) + " " +
               std::to_string(o.cpuKeyMax) + "; ";
    return out + tail;
}

std::string formatParticleCheckLine(const ParticleCheckResult& r, const ParticleOrderCheck& o) {
    const std::string base = formatParticleCheck(r);
    if (!o.checked) return base;
    return base.substr(0, base.rfind(" | ")) + " | " + formatParticleSortField(o) + " | " + ((r.pass() && o.pass()) ? "PASS" : "FAIL");
}

bool writeParticleOrderDump(const std::string& directory, const std::string& stem, std::span<const u32> order, std::string& error) {
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        error = "cannot create " + directory + ": " + ec.message();
        return false;
    }
    const std::filesystem::path path = std::filesystem::path(directory) / (stem + ".bin");
    std::ofstream               out(path, std::ios::binary | std::ios::trunc);
    if (order.size() != 0) out.write(reinterpret_cast<const char*>(order.data()), static_cast<std::streamsize>(order.size() * sizeof(u32)));
    out.flush();
    if (!out) {
        error = "cannot write " + path.string();
        return false;
    }
    return true;
}

rg::BufferRef declareParticleOrderPass(rg::RenderGraph& graph, rg::BufferRef pool, rg::BufferRef state, rg::BufferRef orderLists,
                                       rg::ExecuteFn encode) {
    rg::BufferRef out = orderLists;
    graph.addPass(
        std::string(f16::pass::kParticleOrder), rg::PassType::Compute,
        [&](rg::PassBuilder& b) {
            b.read(pool, rg::Usage::ShaderRead, rg::StageDispatch);
            b.read(state, rg::Usage::ShaderRead, rg::StageDispatch);
            out = b.write(orderLists, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.setSideEffect(); // until 33b reads the list
            b.setProfileShaders("particle_order_clear,particle_order_keys,particle_order_count,particle_order_scan,particle_order_write");
        },
        std::move(encode));
    return out;
}

} // namespace phosphor
