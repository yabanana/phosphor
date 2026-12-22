#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

#include <metal_stdlib>

#include "materials/bsdf.h"

using namespace metal;
using namespace phosphor;

TEST_CASE("RF 06: the shader BSDF compiles and runs on the CPU") {
    CHECK(bsdfSpecularParams(1.5f, 1.0f, float3(1.0f)).f0.x == doctest::Approx(0.04f));
}
