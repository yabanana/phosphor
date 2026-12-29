// L10-04: cost and error of reading the light transmittance from a table inside the celestial quadrature
// (AtmospherePasses::Impl::updateEnvironment: 5 rays x 2 lights x 24 steps x 128 inner steps), against the engine's direct functions.
// Run from the repository root (engine sources unchanged, CPU only, one thread; <glm> = build/_deps/glm-src):
//   clang++ -std=c++20 -O2 -Isrc -I<glm> .scratch/refactoring/proofs/L10-transmittance-table.cpp src/renderer/atmosphere.cpp -o /tmp/L10-table && /tmp/L10-table
// 1440 moments of one day, unit irradiance, errors relative to the peak green radiance of the direct quadrature.
//   A  transmittance table (height x angle), sun and moon.  Control: the same table read with its axes swapped must fail.
//   B  final radiance by sun elevation only (rejected: the five fixed rays make it depend on the azimuth).
//   C  final radiance by day fraction, sun only (rejected: the moon needs a second dimension).
//   D  for scale: error of the direct quadrature itself, 24 outer steps against 192.
// Times are isolated medians on this machine; they say nothing about the frame time.
#include "renderer/atmosphere.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace phosphor;
using V = glm::dvec3;
using Clock = std::chrono::steady_clock;

static const AtmosphereSettings a;
static const V P = a.planetCenter + V(0, a.bottomRadius + 2, 0);
static const std::array<V, 5> rays = {V(0, 1, 0), V(1, .25, 0), V(-1, .25, 0), V(0, .25, 1), V(0, .25, -1)};

struct Table {
    int w, h;
    bool swapped = false;
    std::vector<V> v;
    Table(int width, int height) : w(width), h(height), v(size_t(width) * height) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const auto r = atmosphereTransmittanceRay(a, {double(x) / (w - 1), double(y) / (h - 1)});
                v[size_t(y) * w + x] = atmosphereTransmittance(a, a.planetCenter + V(0, r.x, 0),
                                                               {std::sqrt(std::max(0.0, 1 - r.y * r.y)), r.y, 0}, 128);
            }
    }
    V at(V p, V d) const {
        const auto s = atmosphereSegment(a, p, d);  // the planet shadow stays geometric
        if (s.ground) return V(0);
        if (!s.valid) return V(1);
        const V q = p - a.planetCenter;
        const double r = glm::length(q);
        auto uv = atmosphereTransmittanceUv(a, r, glm::dot(q, d) / r);
        if (swapped) std::swap(uv.x, uv.y);
        const double X = uv.x * (w - 1), Y = uv.y * (h - 1);
        const int i = std::min(int(X), w - 2), j = std::min(int(Y), h - 2);
        const auto g = [&](int k, int l) { return v[size_t(l) * w + k]; };
        return glm::mix(glm::mix(g(i, j), g(i + 1, j), X - i), glm::mix(g(i, j + 1), g(i + 1, j + 1), X - i), Y - j);
    }
};

static V direct(V light, u32 steps = 24) {
    V L(0);
    for (V r : rays) L += atmosphereSingleScattering(a, P, glm::normalize(r), light, V(1), steps).radiance;
    return L / 5.0;
}
static V factor(V s, double ds) {
    V r;
    for (int c = 0; c < 3; ++c) r[c] = s[c] > 1e-12 ? -std::expm1(-s[c] * ds) / s[c] : ds;
    return r;
}
// atmosphereSingleScattering's outer loop with the inner integral read from the table (no ray of the set meets the ground).
static V tabled(const Table& t, V light) {
    V L(0);
    for (V r0 : rays) {
        const V r = glm::normalize(r0);
        const auto s = atmosphereSegment(a, P, r);
        const double span = s.end - s.begin, mu = glm::dot(r, light);
        V T(1);
        for (int i = 0; i < 24; ++i) {
            const double u = i / 24., w = (i + 1) / 24., t0 = s.begin + span * u * u, t1 = s.begin + span * w * w, ds = t1 - t0;
            const V p = P + r * ((t0 + t1) * .5);
            const auto m = atmosphereMedium(a, p);
            L += T * t.at(p, light) * (m.rayleigh * atmosphereRayleighPhase(mu) + m.mie * atmosphereMiePhase(mu, a.mieG)) * factor(m.extinction, ds);
            T *= glm::exp(-m.extinction * ds);
        }
    }
    return L / 5.0;
}
static double maxAbs(V x) { return std::max({std::abs(x.x), std::abs(x.y), std::abs(x.z)}); }

int main() {
    constexpr int M = 1440;
    DayNightSettings s;
    s.dayLengthSeconds = 1200;
    s.startDayFraction = 0;
    DayNightClock clock(s);
    std::vector<V> dirs, ref;  // even: sun, odd: moon
    for (int i = 0; i < M; ++i) {
        const auto st = clock.sample((i + .5) / M * 1200);
        dirs.push_back(st.sunDirection);
        dirs.push_back(st.moonDirection);
    }
    double peak = 0;
    for (V d : dirs) { ref.push_back(direct(d)); peak = std::max(peak, ref.back().y); }

    const auto report = [&](Table& t, const char* name, double buildMs) {
        double abs = 0, rel = 0, sink = 0, elevation = 0;
        for (size_t i = 0; i < dirs.size(); ++i) {
            const V v = tabled(t, dirs[i]);
            if (const double e = maxAbs(v - ref[i]); e > abs) { abs = e; elevation = std::asin(dirs[i].y) * 180 / M_PI; }
            for (int c = 0; c < 3; ++c) if (ref[i][c] > 1e-3 * peak) rel = std::max(rel, std::abs(v[c] - ref[i][c]) / ref[i][c]);
        }
        std::vector<double> us;
        for (int i = 0; i < 200; ++i) {
            const auto t0 = Clock::now();
            sink += tabled(t, dirs[i * 14]).x + tabled(t, dirs[i * 14 + 1]).x;
            us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        }
        std::sort(us.begin(), us.end());
        std::printf("A %s %dx%d: build %.1f ms, max error/peak %.3e (light at %.2f deg), max relative error above 1e-3 peak %.3e, sun+moon median %.1f us (sink %g)\n",
                    name, t.w, t.h, buildMs, abs / peak, elevation, rel, us[100], sink);
        return abs / peak;
    };
    bool ok = true;
    for (auto [w, h] : {std::pair{256, 64}, {512, 128}, {1024, 256}}) {
        const auto t0 = Clock::now();
        Table t(w, h);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        ok &= report(t, "table", ms) < 1e-3;
        if (w == 256) { t.swapped = true; ok &= report(t, "CONTROL swapped axes", ms) > 1e-2; }
    }
    const auto sun = [&](double f) { DayNightClock c(s); return c.sample(f * 1200).sunDirection; };
    {
        constexpr int n = 512;
        std::vector<V> t(n + 1);
        for (int i = 0; i <= n; ++i) { const double e = -M_PI / 2 + M_PI * i / n; t[i] = direct({std::cos(e), std::sin(e), 0}); }
        double e = 0;
        for (int i = 0; i < M; ++i) {
            const double x = (std::asin(dirs[2 * i].y) + M_PI / 2) / M_PI * n;
            const int k = std::min(int(x), n - 1);
            e = std::max(e, maxAbs(glm::mix(t[k], t[k + 1], x - k) - ref[2 * i]));
        }
        std::printf("B radiance by sun elevation, %d entries: max error/peak %.3e\n", n, e / peak);
    }
    {
        constexpr int n = 512;
        std::vector<V> t(n + 1);
        for (int i = 0; i <= n; ++i) t[i] = direct(sun(double(i) / n));
        double e = 0;
        for (int i = 0; i < M; ++i) {
            const double x = (i + .5) / M * n;
            const int k = int(x);
            e = std::max(e, maxAbs(glm::mix(t[k], t[k + 1], x - k) - ref[2 * i]));
        }
        std::printf("C radiance by day fraction, sun only, %d entries: max error/peak %.3e\n", n, e / peak);
    }
    {
        double e = 0;
        for (size_t i = 0; i < dirs.size(); ++i) e = std::max(e, maxAbs(direct(dirs[i], 192) - ref[i]));
        std::printf("D direct quadrature, 24 against 192 outer steps: max difference/peak %.3e\n", e / peak);
    }
    std::puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
