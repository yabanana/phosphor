#include <doctest/doctest.h>

#include "renderer/guide_expectation.h"

#include <cmath>
#include <initializer_list>

using namespace phosphor;

// F16 closure (F78): the diffuse-guide expectation of renderer/guide_expectation.h (the --debug-visibility CPU twin of shadeSurface's
// envDiffuse for a base-model material) pinned against values typed from the independent F15 references, not from the code under test:
// E_d = clip(0.04 A + B, 0, 1) with (A, B) = tools/f15_reference.py dfg_lookup, the ADR-0007 lobe = tools/f15_ms.py
// declared_complement(0.04, 1, roughness, mu), off = 1 - E_d, on = max(1 - E_d - lobe, 0); float64, inputs rounded to float32 first
// (quality-venv Python, numpy, 2026-12-06; nothing else enters).  The device readback cannot tell --specular-ms on from off
// (the lobe is at or below its 0.002 tolerance for F0 0.04), so this pin is the evidence for that branch.
namespace {

struct Pin {
    float nv, roughness;
    double dielectric, lobe, off, on;
};

constexpr Pin Pins[] = {
    {1.0f, 0.04f, 0.040000000, 7.346747502e-12, 0.960000000, 0.960000000},
    {0.5f, 0.5f, 0.055759237, 9.340210010e-04, 0.944240763, 0.943306742},
    {0.1f, 1.0f, 0.053352428, 7.578922168e-04, 0.946647572, 0.945889680},
    {0.0001f, 0.3f, 0.443234774, 3.948594422e-05, 0.556765226, 0.556725740},
    {0.73f, 0.21f, 0.041623567, 2.245639118e-05, 0.958376433, 0.958353976},
    {0.9f, 0.81f, 0.022214654, 2.042861721e-03, 0.977785346, 0.975742484},
    {0.25f, 0.65f, 0.072225935, 1.193433707e-03, 0.927774065, 0.926580631},
    {0.05f, 0.95f, 0.069332051, 4.864996390e-04, 0.930667949, 0.930181449},
};

constexpr double PinTolerance = 1e-6;

} // namespace

TEST_CASE("guide expectation: the base-model diffuse weight matches the F15 references for --specular-ms off and on") {
    for (const Pin &p : Pins) {
        CAPTURE(p.nv);
        CAPTURE(p.roughness);
        CHECK(std::abs(double(guideEnvDielectric(p.nv, p.roughness)) - p.dielectric) < PinTolerance);
        CHECK(std::abs(double(guideDielectricMsLobe(p.nv, p.roughness)) - p.lobe) < PinTolerance);
        CHECK(std::abs(double(guideEnvDiffuseWeight(p.nv, p.roughness, false)) - p.off) < PinTolerance);
        CHECK(std::abs(double(guideEnvDiffuseWeight(p.nv, p.roughness, true)) - p.on) < PinTolerance);
    }
}

TEST_CASE("guide expectation: --specular-ms on and off differ by far more than the pin tolerance on rough surfaces") {
    // (0.9, 0.81): the reference lobe is 2.04e-3, (0.5, 0.5): 9.3e-4; a CPU side that ignored or inverted the option fails the pins above.
    for (const Pin &p : {Pins[1], Pins[5], Pins[6]}) {
        const double off = guideEnvDiffuseWeight(p.nv, p.roughness, false), on = guideEnvDiffuseWeight(p.nv, p.roughness, true);
        CHECK(off - on > 400.0 * PinTolerance);
        CHECK(std::abs((off - on) - p.lobe) < PinTolerance);
    }
}
