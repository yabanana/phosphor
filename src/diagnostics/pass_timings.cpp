#include "diagnostics/pass_timings.h"
#include "rendergraph/render_graph.h"
#include "rendergraph/timing_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

namespace phosphor {

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

} // namespace

void computeUnitTimes(const u64* ticks, u32 tickCount, const u32* startQuery, const u32* endQuery, u32 unitCount,
                      double tickNs, float* outMs, bool* outValid) {
    // Unit whose end is query q (endQuery[v] == v for the engine's plans).
    const auto unitEndingAt = [&](u32 q) -> u32 {
        if (q < unitCount && endQuery[q] == q) return q;
        for (u32 v = 0; v < unitCount; ++v)
            if (endQuery[v] == q) return v;
        return ~0u;
    };
    for (u32 u = 0; u < unitCount; ++u) {
        outMs[u]    = 0.0f;
        outValid[u] = false;
        const u32 s = startQuery[u];
        const u32 e = endQuery[u];
        if (s >= tickCount || e >= tickCount) continue;
        // Latest end on the chain, bounded by the unit count (no cycles).
        u64 t0 = 0;
        for (u32 q = s, steps = 0; q < tickCount && steps <= unitCount; ++steps) {
            t0 = std::max(t0, ticks[q]);
            const u32 v = unitEndingAt(q);
            if (v == ~0u || v == u) break;
            q = startQuery[v];
        }
        const u64 t1 = ticks[e];
        if (ticks[s] == 0 || t0 == 0 || t1 == 0 || t1 < t0) continue;
        outMs[u]    = static_cast<float>(static_cast<double>(t1 - t0) * tickNs * 1e-6);
        outValid[u] = true;
    }
}

void PassTimings::configure(const rg::TimingPlan& plan, std::span<const rg::PassNode> passes) {
    units_.clear();
    units_.resize(plan.units.size());
    for (size_t i = 0; i < plan.units.size(); ++i) {
        const rg::TimedUnit& src = plan.units[i];
        Unit& dst                = units_[i];
        dst.name      = src.name;
        dst.queue     = src.queue == rg::Queue::AsyncCompute ? "async" : "graphics";
        dst.fused     = src.fused;
        dst.dramBytes = src.dramBytes;
        for (const u32 pass : src.passes) {
            dst.passes.push_back(passes[pass].name);
            for (const std::string& name : passes[pass].profileShaders)
                if (std::find(dst.shaders.begin(), dst.shaders.end(), name) == dst.shaders.end()) dst.shaders.push_back(name);
        }
    }
    windowCount_ = 0;
    windowHead_  = 0;
    measuredMs_.clear();
    measuredSum_.clear();
    measuredSpan_.clear();
}

void PassTimings::addFrame(const float* ms, const bool* valid, float frameSpanMs, bool measured) {
    float sum      = 0.0f;
    bool  anyValid = false;
    for (u32 u = 0; u < units_.size(); ++u) {
        Unit& unit = units_[u];
        unit.window[windowHead_] = valid[u] ? ms[u] : kNaN;
        if (valid[u]) {
            sum += ms[u];
            anyValid = true;
        }
    }
    spanWindow_[windowHead_] = frameSpanMs;
    windowHead_              = (windowHead_ + 1) % kWindow;
    windowCount_             = std::min(windowCount_ + 1, kWindow);

    if (!measured) return;
    for (u32 u = 0; u < units_.size(); ++u) measuredMs_.push_back(valid[u] ? ms[u] : kNaN);
    measuredSum_.push_back(anyValid ? sum : kNaN);
    measuredSpan_.push_back(frameSpanMs >= 0.0f ? frameSpanMs : kNaN);
}

PassTimings::UnitStats PassTimings::rolling(u32 unit) const {
    UnitStats s;
    if (unit >= units_.size()) return s;
    const Unit& u = units_[unit];
    double total  = 0.0;
    for (u32 i = 0; i < windowCount_; ++i) { // slots [0, count) hold valid data until the ring wraps, then all
        if (std::isnan(u.window[i])) continue;
        total += u.window[i];
        s.maxMs = std::max(s.maxMs, u.window[i]);
        ++s.samples;
    }
    if (s.samples > 0) s.avgMs = static_cast<float>(total / s.samples);
    return s;
}

float PassTimings::rollingSumMs() const {
    // Sum of the per-unit averages (what the panel's rows add up to).  The
    // average of per-frame sums would count a frame whose unit was invalid
    // (overlapped with the previous frame) as 0 ms.
    double total = 0.0;
    for (u32 u = 0; u < units_.size(); ++u) total += rolling(u).avgMs;
    return static_cast<float>(total);
}

float PassTimings::rollingSpanMs() const {
    double total = 0.0;
    u32    n     = 0;
    for (u32 i = 0; i < windowCount_; ++i) {
        if (spanWindow_[i] < 0.0f) continue; // unknown
        total += spanWindow_[i];
        ++n;
    }
    return n ? static_cast<float>(total / n) : 0.0f;
}

void PassTimings::reserveMeasure(u32 frames) {
    measuredMs_.reserve(static_cast<size_t>(frames) * units_.size());
    measuredSum_.reserve(frames);
    measuredSpan_.reserve(frames);
}

std::string PassTimings::framesCsv() const {
    std::string out = "frame,span_ms,sum_ms";
    for (const Unit& unit : units_) {
        out += ",\"";
        for (const char c : unit.name) out += c == '"' ? std::string("\"\"") : std::string(1, c);
        out += '"';
    }
    out += '\n';
    char buffer[32];
    auto field = [&](float v) {
        out += ',';
        if (std::isnan(v)) return;
        std::snprintf(buffer, sizeof buffer, "%.6f", static_cast<double>(v));
        out += buffer;
    };
    const size_t n = units_.size();
    for (size_t f = 0; f < measuredSum_.size(); ++f) {
        out += std::to_string(f);
        field(measuredSpan_[f]);
        field(measuredSum_[f]);
        for (size_t u = 0; u < n; ++u) field(measuredMs_[f * n + u]);
        out += '\n';
    }
    return out;
}

void PassTimings::summarize(std::vector<PassReport>& out, TimingSummary& sum, TimingSummary& span) const {
    auto finite = [](const std::vector<float>& v) {
        std::vector<float> r;
        r.reserve(v.size());
        for (const float x : v) {
            if (!std::isnan(x)) r.push_back(x);
        }
        return r;
    };

    out.clear();
    const size_t n = units_.size();
    for (size_t u = 0; u < n; ++u) {
        PassReport report;
        report.name      = units_[u].name;
        report.queue     = units_[u].queue;
        report.fused     = units_[u].fused;
        report.passes    = units_[u].passes;
        report.shaders   = units_[u].shaders;
        report.dramBytes = units_[u].dramBytes;
        std::vector<float> samples;
        samples.reserve(measuredSum_.size());
        for (size_t f = 0; f < measuredSum_.size(); ++f) {
            const float x = measuredMs_[f * n + u];
            if (!std::isnan(x)) samples.push_back(x);
        }
        report.frames = static_cast<u32>(samples.size());
        report.gpuMs  = phosphor::summarize(std::move(samples));
        out.push_back(std::move(report));
    }
    sum  = phosphor::summarize(finite(measuredSum_));
    span = phosphor::summarize(finite(measuredSpan_));
}

} // namespace phosphor
