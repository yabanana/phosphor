#include "renderer/meshlet_check.h"

#include "renderer/meshlet_cull_math.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace phosphor {

namespace {

constexpr float kBand = 1.0e-3f; // relative perturbation that defines the rounding band

struct Failures {
    MeshletCheckResult& r;
    void add(const char* name, const std::string& detail) {
        r.pass = false;
        r.failures += std::string(name) + ": " + detail + "; ";
    }
};

u32 classOf(const MeshletCheckInput& in, u32 slot) {
    const GPUInstance& gi = in.instances[slot];
    if ((in.materials[gi.materialIndex].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u) return 2u;
    return (gi.flags & INSTANCE_FLAG_MIRRORED) != 0u ? 1u : 0u;
}

/// Decisions under the nominal bounds and the two perturbed ones (loose:
/// larger radius, higher cone threshold -> fewer rejections; tight: the
/// opposite).  `phaseB` selects meshletDecisionPhaseB.
struct Band {
    u32 nominal, loose, tight;
    [[nodiscard]] bool robust() const { return nominal == loose && nominal == tight; }
    [[nodiscard]] bool accepts(u32 d) const { return d == nominal || d == loose || d == tight; }
};

Band decide(const MeshletCheckInput& in, const GPUMeshletCandidate& c, bool phaseB, const HiZPyramid* pyramid) {
    const GPUMeshletBounds& b0 = in.bounds[c.meshlet];
    GPUMeshletBounds loose = b0, tight = b0;
    loose.radius *= 1.0f + kBand;
    tight.radius *= 1.0f - kBand;
    if (b0.coneCutoff < 1.0f) {
        loose.coneCutoff = std::min(b0.coneCutoff + kBand, 1.0f);
        tight.coneCutoff = b0.coneCutoff - kBand;
    }
    const u32 cls = classOf(in, c.slot);
    auto one = [&](const GPUMeshletBounds& b) {
        const MeshletDecisionInput d{&in.instances[c.slot], &b, cls};
        return phaseB ? meshletDecisionPhaseB(in.params, d, *pyramid) : meshletDecisionPhaseA(in.params, d, pyramid);
    };
    return {one(b0), one(loose), one(tight)};
}

/// Every level of `p` is the min of its children (exact).
bool pyramidConsistent(const HiZPyramid& p, std::string& where) {
    for (u32 l = 1; l < p.levels; ++l) {
        const u32 w = hizLevelSize(p.width0, l), h = hizLevelSize(p.height0, l);
        const u32 pw = hizLevelSize(p.width0, l - 1), ph = hizLevelSize(p.height0, l - 1);
        for (u32 y = 0; y < h; ++y)
            for (u32 x = 0; x < w; ++x) {
                float m = 1.0f;
                for (u32 dy = 0; dy < 2; ++dy)
                    for (u32 dx = 0; dx < 2; ++dx)
                        if (2 * x + dx < pw && 2 * y + dy < ph) m = std::min(m, p.at(l - 1, 2 * x + dx, 2 * y + dy));
                if (std::memcmp(&m, &p.level[l][size_t(y) * w + x], 4) != 0) {
                    where = "level " + std::to_string(l) + " texel (" + std::to_string(x) + "," + std::to_string(y) + ")";
                    return false;
                }
            }
    }
    return true;
}

// F16 ticket 08: the joint gate of a frame that ran the transparent kernels and overflowed (either list over its capacity):
// gate 1, both counts 0, every range and argument of both lists empty.
void checkJointGate(const MeshletCheckInput& in, Failures& fail) {
    fail.add("overflow", "transparent overflow " + std::to_string(in.transparentCounters.overflow) + " candidates " +
                             std::to_string(in.counters.candidates) + "/" + std::to_string(in.transparentCounters.candidates));
    const bool haveLists = in.transparentRange != nullptr && in.transparentArgs != nullptr;
    const bool consistent = haveLists && in.gate == 1u && in.counters.overflow == 1u && in.counters.candidates == 0u &&
                            in.ranges[0].count == 0u && in.ranges[1].count == 0u && in.ranges[2].count == 0u &&
                            in.transparentCounters.candidates == 0u && in.transparentRange->count == 0u &&
                            in.transparentArgs[0] == 0u && in.transparentArgs[TRANSPARENT_ARGS_DIRECT] == 0u;
    if (!consistent) {
        std::string numbers = "gate " + std::to_string(in.gate) + " overflow " + std::to_string(in.counters.overflow) +
                              " candidates " + std::to_string(in.counters.candidates) + "/" +
                              std::to_string(in.transparentCounters.candidates) + " opaque ranges " +
                              std::to_string(in.ranges[0].count) + "/" + std::to_string(in.ranges[1].count) + "/" +
                              std::to_string(in.ranges[2].count);
        if (haveLists) {
            numbers += " transparent range " + std::to_string(in.transparentRange->count) + " args " +
                       std::to_string(in.transparentArgs[0]) + "/" + std::to_string(in.transparentArgs[TRANSPARENT_ARGS_DIRECT]);
        } else {
            numbers += " (no transparent readback)";
        }
        fail.add("joint gate", numbers);
    }
}

// F16 ticket 08: the transparent list of a frame that ran the transparent kernels against the CPU split reference.
void checkTransparentList(const MeshletCheckInput& in, const MeshletListRef& ref, MeshletCheckResult& r, Failures& fail) {
    r.transparentList       = true;
    r.transparentCandidates = ref.total;
    if (ref.total > in.capacity) fail.add("transparent", "reference total exceeds the capacity");
    if (in.transparentRange == nullptr || in.transparentArgs == nullptr) {
        fail.add("transparent", "no range or arguments read back");
        return;
    }
    const GPUMeshletDrawRange& g = *in.transparentRange;
    if (g.first != 0u || g.count != ref.total || g.cullClass != TRANSPARENT_RANGE_CLASS || g.phase != MESHLET_PHASE_A) {
        fail.add("transparent", "range GPU {" + std::to_string(g.first) + "," + std::to_string(g.count) + "," +
                                    std::to_string(g.cullClass) + "," + std::to_string(g.phase) + "} CPU {0," +
                                    std::to_string(ref.total) + "," + std::to_string(TRANSPARENT_RANGE_CLASS) + "," +
                                    std::to_string(MESHLET_PHASE_A) + "}");
    }
    const u32 expected[TRANSPARENT_ARGS_WORDS] = {candidateObjectGroups(ref.total), 1u, 1u, candidateDirectGridX(ref.total),
                                                  candidateDirectGridY(ref.total), 1u};
    bool argsDiffer = false;
    for (u32 i = 0; i < TRANSPARENT_ARGS_WORDS; ++i) argsDiffer = argsDiffer || in.transparentArgs[i] != expected[i];
    if (argsDiffer) {
        std::string gpu, cpu;
        for (u32 i = 0; i < TRANSPARENT_ARGS_WORDS; ++i) {
            gpu += (i ? "," : "") + std::to_string(in.transparentArgs[i]);
            cpu += (i ? "," : "") + std::to_string(expected[i]);
        }
        fail.add("transparent", "args GPU {" + gpu + "} CPU {" + cpu + "}");
    }
    const u32 entries = std::min<u32>(ref.total, static_cast<u32>(std::min<u64>(in.capacity, in.transparentCandidates.size())));
    for (u32 i = 0; i < entries; ++i) {
        if (in.transparentCandidates[i].slot != ref.list[i].slot || in.transparentCandidates[i].meshlet != ref.list[i].meshlet) {
            fail.add("transparent", "entry " + std::to_string(i) + " GPU {" + std::to_string(in.transparentCandidates[i].slot) +
                                        "," + std::to_string(in.transparentCandidates[i].meshlet) + "} CPU {" +
                                        std::to_string(ref.list[i].slot) + "," + std::to_string(ref.list[i].meshlet) + "}");
            break;
        }
    }
    if (in.transparentCounters.candidates != ref.total) {
        fail.add("transparent", "counter candidates " + std::to_string(in.transparentCounters.candidates) + " CPU " +
                                    std::to_string(ref.total));
    }
}

// F16 ticket 11: GPUTransparentCounters::unsortedRegions is 1 exactly when the frame's transparent slots exceed the sort limit.
void checkTransparentOrder(const MeshletCheckInput& in, const TransparentOrderRef& order, Failures& fail) {
    const u32 expected = order.overLimit ? 1u : 0u;
    if (in.transparentCounters.unsortedRegions == expected) return;
    std::string detail = "unsorted regions GPU ";
    detail += std::to_string(in.transparentCounters.unsortedRegions);
    detail += " CPU ";
    detail += std::to_string(expected);
    detail += " (";
    detail += std::to_string(order.slots.size());
    detail += " transparent slots)";
    fail.add("transparent order", detail);
}

// F16 closure (OIT5, review R1): the transparent order ICB held every ordered pair of the frame (overflow or not) -- the reference
// pairs (the kept transparent slots that write meshlets: the slots of the split reference's transparent list) are at most the
// frame's commands (params.transparentOrderCommands, the CPU bound), and the GPU counted no shortfall (its guard did not fire).
void checkTransparentOrderCommands(const MeshletCheckInput& in, const MeshletListRef& transparent, Failures& fail) {
    u32 pairs = 0;
    for (size_t i = 0; i < transparent.list.size(); ++i)
        if (i == 0 || transparent.list[i].slot != transparent.list[i - 1].slot) ++pairs;
    const u32 commands = in.params.transparentOrderCommands;
    if (pairs <= commands && in.transparentCounters.orderShortfall == 0u) return;
    fail.add("order icb", "pairs CPU " + std::to_string(pairs) + " commands " + std::to_string(commands) + " GPU shortfall " +
                              std::to_string(in.transparentCounters.orderShortfall));
}

} // namespace

HiZPyramid pyramidFromReadback(std::span<const float> data, u32 width0, u32 height0, u32 levels) {
    HiZPyramid p;
    p.width0 = width0;
    p.height0 = height0;
    p.levels = levels;
    p.level.resize(levels);
    size_t offset = 0;
    for (u32 l = 0; l < levels; ++l) {
        const size_t n = size_t(hizLevelSize(width0, l)) * hizLevelSize(height0, l);
        if (offset + n > data.size()) {
            p.levels = l;
            p.level.resize(l);
            break;
        }
        p.level[l].assign(data.begin() + offset, data.begin() + offset + n);
        offset += n;
    }
    return p;
}

MeshletCheckResult checkMeshletFrame(const MeshletCheckInput& in) {
    MeshletCheckResult r;
    Failures fail{r};
    const GPUMeshletCullParams& p = in.params;

    // F16 ticket 08: with the list the opaque list is the split one; without it no meshlet of the frame may be transparent.
    const MeshletSplitRef split = buildSplitCandidatesReference(in.instances, in.meshes, in.materials, in.sceneFlags, in.slotCount,
                                                                in.transparencyBits);
    // F16 closure (OIT5, review R1): every frame that ran the list, overflow included (the indexed draw executes the order ICB then).
    if (in.transparentList) checkTransparentOrderCommands(in, split.transparent, fail);

    // ---- overflow ---------------------------------------------------------------------
    const bool transparentOverflow = in.transparentList && in.transparentCounters.overflow != 0; // F16 ticket 08
    if (in.counters.overflow != 0 || in.gate != 0 || transparentOverflow) {
        fail.add("overflow", "overflow " + std::to_string(in.counters.overflow) + " gate " + std::to_string(in.gate) +
                                 " (capacity " + std::to_string(p.candidateCapacity) + ")");
        if (in.transparentList) checkJointGate(in, fail); // F16 ticket 08
        return r; // nothing else is meaningful: the indexed fallback drew the frame
    }

    // ---- candidates ---------------------------------------------------------------------
    const MeshletListRef cand = in.transparentList ? split.opaque
                                                   : buildCandidatesReference(in.instances, in.meshes, in.materials, in.sceneFlags,
                                                                              in.slotCount);
    // F16 ticket 11: the transparent list in the order the kernels write it -- back to front, ties by slot, or slot order
    // above TRANSPARENT_SORT_MAX slots and with MESHLET_CULL_TRANSPARENT_UNSORTED (renderer/transparent_order_math.h).
    const TransparentOrderRef order =
        in.transparentList ? transparentOrderReference(split.transparent, in.instances, in.meshes, p) : TransparentOrderRef{};
    // F16 ticket 12: the counted cap draws only the admitted tail of that order (decision 03, renderer/transparent_cap_math.h).
    const TransparentAdmission admission =
        in.transparentList ? transparentAdmission(transparentOrderTriangles(order, in.instances, in.meshes), in.transparentTriangleBudget)
                           : TransparentAdmission{};
    const MeshletListRef ordered =
        in.transparentList ? orderTransparentList(admittedTransparentOrder(order, admission.first), in.instances, in.meshes) : MeshletListRef{};
    if (!in.transparentList && split.transparent.total != 0)
        fail.add("transparent", std::to_string(split.transparent.total) +
                                    " blended meshlets in the opaque list (the transparent list did not run)");
    r.candidates = cand.total;
    if (cand.total > in.capacity) fail.add("candidates", "reference total exceeds the capacity");
    for (u32 c = 0; c < 3; ++c) {
        const GPUMeshletDrawRange& g = in.ranges[c];
        if (g.first != cand.ranges[c].first || g.count != cand.ranges[c].count || g.cullClass != c ||
            g.phase != MESHLET_PHASE_A) {
            fail.add("candidates", "class " + std::to_string(c) + " range GPU {" + std::to_string(g.first) + "," +
                                       std::to_string(g.count) + "} CPU {" + std::to_string(cand.ranges[c].first) + "," +
                                       std::to_string(cand.ranges[c].count) + "}");
        }
        const u32 groups = (cand.ranges[c].count + MESHLET_OBJECT_GROUP - 1) / MESHLET_OBJECT_GROUP;
        if (in.args[c * 3] != groups || in.args[c * 3 + 1] != 1 || in.args[c * 3 + 2] != 1) {
            fail.add("candidates", "class " + std::to_string(c) + " args " + std::to_string(in.args[c * 3]) + " expected " +
                                       std::to_string(groups));
        }
    }
    const u32 total = std::min<u32>(cand.total, static_cast<u32>(std::min<u64>(in.capacity, in.candidates.size())));
    for (u32 i = 0; i < total; ++i) {
        if (in.candidates[i].slot != cand.list[i].slot || in.candidates[i].meshlet != cand.list[i].meshlet) {
            fail.add("candidates", "entry " + std::to_string(i) + " GPU {" + std::to_string(in.candidates[i].slot) + "," +
                                       std::to_string(in.candidates[i].meshlet) + "} CPU {" +
                                       std::to_string(cand.list[i].slot) + "," + std::to_string(cand.list[i].meshlet) + "}");
            break;
        }
    }
    if (in.transparentList) checkTransparentList(in, ordered, r, fail); // F16 ticket 08; ticket 11: in the written order
    if (in.transparentList) checkTransparentOrder(in, order, fail); // F16 ticket 11: the sort-limit counter
    if (!r.pass) return r; // decisions are indexed by the candidate list

    // ---- phase A decisions -----------------------------------------------------------------
    const HiZPyramid history = pyramidFromReadback(in.history, p.hizSize[0], p.hizSize[1], p.hizLevels);
    const bool useHistory = (p.flags & MESHLET_CULL_HISTORY_VALID) != 0u && history.levels == p.hizLevels;
    u32 nA[7] = {};
    u32 badA = 0;
    std::string firstA;
    for (u32 i = 0; i < cand.total; ++i) {
        const u32 g = in.decisions[i];
        if (g < 7) ++nA[g];
        const Band b = decide(in, cand.list[i], false, useHistory ? &history : nullptr);
        if (!b.robust()) ++r.ambiguousA;
        if (!b.accepts(g)) {
            if (badA++ == 0) {
                firstA = "candidate " + std::to_string(i) + " (slot " + std::to_string(cand.list[i].slot) + " meshlet " +
                         std::to_string(cand.list[i].meshlet) + ") GPU " + std::to_string(g) + " CPU " +
                         std::to_string(b.nominal);
            }
        }
        if (in.twoPhase && (in.bFlags[i] != 0u) != (g == MESHLET_DECISION_HISTORY)) {
            fail.add("bflags", "candidate " + std::to_string(i) + " flag " + std::to_string(in.bFlags[i]) + " decision " +
                                   std::to_string(g));
            break;
        }
    }
    if (badA) fail.add("decisionsA", std::to_string(badA) + " mismatches, first " + firstA);
    const GPUMeshletCounters& k = in.counters;
    if (k.candidates != cand.total) fail.add("counters", "candidates " + std::to_string(k.candidates));
    if (k.drawnA != nA[MESHLET_DECISION_DRAWN_A] || k.frustum != nA[MESHLET_DECISION_FRUSTUM] ||
        k.cone != nA[MESHLET_DECISION_CONE] || k.historyRejected != nA[MESHLET_DECISION_HISTORY] ||
        k.sizeCulled != nA[MESHLET_DECISION_SIZE]) {
        fail.add("counters", "phase A counters differ from the recorded decisions");
    }
    if (k.drawnA + k.frustum + k.cone + k.historyRejected + nA[MESHLET_DECISION_SIZE] != k.candidates) {
        fail.add("counters", "drawnA + frustum + cone + history + size != candidates");
    }
    if (!in.twoPhase) return r;

    // ---- phase B list ---------------------------------------------------------------------------
    const MeshletListRef bref = buildBListReference(cand, in.bFlags);
    for (u32 c = 0; c < 3; ++c) {
        const GPUMeshletDrawRange& g = in.ranges[3 + c];
        if (g.first != bref.ranges[c].first || g.count != bref.ranges[c].count || g.phase != MESHLET_PHASE_B) {
            fail.add("blist", "class " + std::to_string(c) + " range GPU {" + std::to_string(g.first) + "," +
                                  std::to_string(g.count) + "} CPU {" + std::to_string(bref.ranges[c].first) + "," +
                                  std::to_string(bref.ranges[c].count) + "}");
        }
        const u32 groups = (bref.ranges[c].count + MESHLET_OBJECT_GROUP - 1) / MESHLET_OBJECT_GROUP;
        if (in.args[(3 + c) * 3] != groups) fail.add("blist", "class " + std::to_string(c) + " B args");
    }
    for (u32 j = 0; j < bref.total; ++j) {
        if (in.bList[j].slot != bref.list[j].slot || in.bList[j].meshlet != bref.list[j].meshlet) {
            fail.add("blist", "entry " + std::to_string(j));
            break;
        }
    }
    if (k.testedB != bref.total || k.historyRejected != bref.total) {
        fail.add("counters", "testedB " + std::to_string(k.testedB) + " history " + std::to_string(k.historyRejected) +
                                 " B list " + std::to_string(bref.total));
    }

    // ---- pyramids --------------------------------------------------------------------------------
    const HiZPyramid current = pyramidFromReadback(in.current, p.hizSize[0], p.hizSize[1], p.hizLevels);
    const HiZPyramid next    = pyramidFromReadback(in.next, p.hizSize[0], p.hizSize[1], p.hizLevels);
    if (current.levels != p.hizLevels) {
        // Phase-B decisions index the pyramid with levels chosen from hizLevels.
        fail.add("pyramids", "current pyramid truncated (" + std::to_string(current.levels) + " of " +
                                 std::to_string(p.hizLevels) + " levels)");
        return r;
    }
    const HiZPyramid finalRef = buildHiZReference(in.depth.data(), in.width, in.height);
    std::string where;
    if (next.levels != finalRef.levels) {
        fail.add("pyramids", "level count");
    } else {
        for (u32 l = 0; l < next.levels && r.pass; ++l) {
            if (std::memcmp(next.level[l].data(), finalRef.level[l].data(), next.level[l].size() * 4) != 0) {
                for (size_t t = 0; t < next.level[l].size(); ++t) {
                    if (std::memcmp(&next.level[l][t], &finalRef.level[l][t], 4) != 0) {
                        char buf[160];
                        std::snprintf(buf, sizeof buf, "new history level %u texel %zu GPU %.8g CPU(final depth) %.8g", l, t,
                                      static_cast<double>(next.level[l][t]), static_cast<double>(finalRef.level[l][t]));
                        fail.add("pyramids", buf);
                        break;
                    }
                }
            }
        }
    }
    for (u32 l = 0; l < current.levels && l < next.levels; ++l) {
        bool ok = true;
        for (size_t t = 0; t < current.level[l].size() && ok; ++t) ok = current.level[l][t] <= next.level[l][t];
        if (!ok) {
            fail.add("pyramids", "current > final at level " + std::to_string(l) + " (phase A's depth nearer than the final)");
            break;
        }
    }
    if (!pyramidConsistent(current, where)) fail.add("pyramids", "current not a min pyramid at " + where);
    if (useHistory && !pyramidConsistent(history, where)) fail.add("pyramids", "history not a min pyramid at " + where);

    // ---- phase B decisions and lost surfaces -----------------------------------------------------
    u32 nB[7] = {};
    u32 badB = 0, lost = 0;
    std::string firstB, firstLost;
    for (u32 j = 0; j < bref.total; ++j) {
        const u32 g = in.decisions[in.capacity + j];
        if (g < 7) ++nB[g];
        const Band b = decide(in, bref.list[j], true, &current);
        if (!b.robust()) ++r.ambiguousB;
        if (!b.accepts(g) && badB++ == 0) {
            firstB = "B entry " + std::to_string(j) + " GPU " + std::to_string(g) + " CPU " + std::to_string(b.nominal);
        }
        if (g == MESHLET_DECISION_OCCLUDED) {
            ++r.occludedB;
            // Against the FINAL depth, with the most occlusion-friendly bounds
            // of the band: still visible = a lost surface.
            const Band f = decide(in, bref.list[j], true, &finalRef);
            if (f.tight != MESHLET_DECISION_OCCLUDED && lost++ == 0) {
                firstLost = "B entry " + std::to_string(j) + " (slot " + std::to_string(bref.list[j].slot) + " meshlet " +
                            std::to_string(bref.list[j].meshlet) + ")";
            }
        }
    }
    if (badB) fail.add("decisionsB", std::to_string(badB) + " mismatches, first " + firstB);
    if (lost) fail.add("lost", std::to_string(lost) + " occluded meshlets visible in the final depth, first " + firstLost);
    if (k.drawnB != nB[MESHLET_DECISION_DRAWN_B] || k.occludedB != nB[MESHLET_DECISION_OCCLUDED] ||
        k.drawnB + k.occludedB != k.testedB) {
        fail.add("counters", "phase B counters (drawnB " + std::to_string(k.drawnB) + " occludedB " +
                                 std::to_string(k.occludedB) + " testedB " + std::to_string(k.testedB) + ")");
    }
    return r;
}

std::string formatMeshletCheck(const MeshletCheckResult& r) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "candidates %u | ambiguous A %u B %u | occluded B %u | %s", r.candidates,
                  r.ambiguousA, r.ambiguousB, r.occludedB, r.pass ? "PASS" : "FAIL");
    std::string s = buf;
    if (r.transparentList) s.insert(s.find(" | "), " | transparent " + std::to_string(r.transparentCandidates)); // F16 ticket 08
    if (!r.pass) s += " | " + r.failures;
    return s;
}

std::string formatTransparentListDump(const MeshletCheckInput& in, u32 limit) {
    // F16 closure (ticket 11): only a frame whose list was written (no overflow: the joint gate skips every list write).
    if (!in.transparentList || in.transparentRange == nullptr || in.gate != 0u || in.counters.overflow != 0u ||
        in.transparentCounters.overflow != 0u)
        return {};
    const u64 entries = std::min<u64>(in.transparentRange->count, in.transparentCandidates.size());
    std::string tokens;
    u32 runs = 0;
    u32 hash = 2166136261u; // FNV-1a (32 bits) over the material indices in list order (order-dependent: two lists of the same
                            // materials in another order hash differently; independent of the slots creation order gave the instances)
    for (u64 i = 0; i < entries; ++i) {
        const u32 slot = in.transparentCandidates[i].slot;
        if (i != 0 && in.transparentCandidates[i - 1].slot == slot) continue;
        const u32 material = slot < in.instances.size() ? in.instances[slot].materialIndex : ~0u;
        for (u32 b = 0; b < 4; ++b) hash = (hash ^ ((material >> (8u * b)) & 0xFFu)) * 16777619u;
        if (runs < limit) tokens += (runs ? "," : "") + std::to_string(slot) + ":" + std::to_string(material);
        else if (runs == limit) tokens += ",...";
        ++runs;
    }
    char head[96];
    std::snprintf(head, sizeof head, "MESHLET transparent list | instances %u | materials fnv1a %08x | ", runs, hash);
    return head + tokens;
}

} // namespace phosphor
