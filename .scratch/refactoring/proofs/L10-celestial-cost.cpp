// CPU cost of one celestial update (AtmospherePasses::Impl::updateEnvironment quadrature + atmosphereDirectionalLights), engine functions unchanged.
// Single thread, this machine, quality of measurement: median of 200 calls; it says nothing about the frame time.
#include "renderer/atmosphere.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <vector>
using namespace phosphor;
int main() {
    AtmosphereSettings a; DayNightSettings s; s.dayLengthSeconds = 1200; s.startDayFraction = .5; DayNightClock clock(s);
    const glm::dvec3 p = a.planetCenter + glm::dvec3(0, a.bottomRadius + 2, 0);
    const std::array<glm::dvec3, 5> rays = {glm::dvec3(0,1,0), glm::dvec3(1,.25,0), glm::dvec3(-1,.25,0), glm::dvec3(0,.25,1), glm::dvec3(0,.25,-1)};
    std::vector<double> q, l; double sink = 0; unsigned changed = 0; glm::dvec3 previous(0);
    for (int i = 0; i < 200; ++i) {
        const auto st = clock.sample(i / 60.0); changed += st.sunDirection != previous; previous = st.sunDirection;
        const auto t0 = std::chrono::steady_clock::now();
        for (auto r : rays) { r = glm::normalize(r);
            sink += atmosphereSingleScattering(a, p, r, st.sunDirection, st.sunIrradiance, 24).radiance.x;
            sink += atmosphereSingleScattering(a, p, r, st.moonDirection, st.moonIrradiance, 24).radiance.x; }
        const auto t1 = std::chrono::steady_clock::now();
        sink += atmosphereDirectionalLights(a, st, p)[0].color[0];
        const auto t2 = std::chrono::steady_clock::now();
        q.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count()); l.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
    }
    std::sort(q.begin(), q.end()); std::sort(l.begin(), l.end());
    std::printf("frames whose sun direction differs from the previous one: %u / 200 (60 fps, day 1200 s)\nhemisphere quadrature median %.1f us, directional lights median %.1f us (sink %g)\n", changed, q[100], l[100], sink);
}
