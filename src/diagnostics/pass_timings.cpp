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

void computeUnitTimes(const u64* ticks, const u32* startQuery, u32 unitCount, double tickNs, float* outMs, bool* outValid) {
    for (u32 u = 0; u < unitCount; ++u) {
        u64 start = 0;
        for (u32 q = u; q < unitCount;) { // a query below unitCount is a unit's end
            q     = startQuery[q];
            start = std::max(start, ticks[q]);
        }
        outValid[u] = ticks[startQuery[u]] != 0 && ticks[u] >= start;
        outMs[u]    = outValid[u] ? static_cast<float>(static_cast<double>(ticks[u] - start) * tickNs * 1e-6) : 0.0f;
    }
}

void PassTimings::configure(const rg::TimingPlan& plan, std::span<const rg::PassNode> passes) {
    units_.clear();
    units_.resize(plan.units.size());
    for (size_t i = 0; i < plan.units.size(); ++i) {
        const rg::TimedUnit& src = plan.units[i];
        Unit& dst                = units_[i];
        dst.name      = src.name;
        if (src.name == "RT instances" || src.name == "RT TLAS") dst.rt = RtUnit::Update;
        if (src.name.starts_with("RT probe ")) dst.rt = RtUnit::Probe;
        dst.queue     = src.queue == rg::Queue::AsyncCompute ? "async" : "graphics";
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

PassTimings::RtTimes PassTimings::addFrame(const float* ms, const bool* valid, float frameSpanMs, bool measured) {
    RtTimes rt;
    float sum = 0;
    bool anyValid = false;
    for (u32 u = 0; u < units_.size(); ++u) {
        Unit& unit = units_[u];
        const float value = valid[u] ? ms[u] : kNaN;
        unit.window[windowHead_] = value;
        if (!measured) continue;
        measuredMs_.push_back(value);
        if (!valid[u]) continue;
        sum += value;
        anyValid = true;
        if (unit.rt == RtUnit::Update) {
            rt.update += value;
            ++rt.updateParts;
        } else if (unit.rt == RtUnit::Probe) {
            rt.probe += value;
            rt.probeValid = true;
        }
    }
    spanWindow_[windowHead_] = frameSpanMs;
    windowHead_              = (windowHead_ + 1) % kWindow;
    windowCount_             = std::min(windowCount_ + 1, kWindow);

    if (measured) {
        measuredSum_.push_back(anyValid ? sum : kNaN);
        measuredSpan_.push_back(frameSpanMs >= 0.0f ? frameSpanMs : kNaN);
    }
    return rt;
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
