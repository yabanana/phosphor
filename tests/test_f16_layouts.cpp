// F16 ticket 02: frozen GPU layouts, flags, argument tables and the function-constant budget.
// Red step: checks on symbols that exist before the ticket and fail on the base.
#include "pipeline/pipeline_desc.h"
#include "renderer/gpu_types.h"

#include <doctest/doctest.h>

#include <stdexcept>

using namespace phosphor;
using namespace phosphor::pipe;

TEST_CASE("f16 02: the function-constant budget is 12") {
    CHECK(MAX_FUNCTION_CONSTANTS == 12);
}

TEST_CASE("f16 02: twelve constants are accepted, the thirteenth throws") {
    PipelineDesc desc;
    for (u16 i = 0; i < 12; ++i) desc.constant(i, ConstantType::UInt, i);
    CHECK(desc.constantCount == 12);
    CHECK_THROWS_AS(desc.constant(12, ConstantType::UInt, 12), std::logic_error);
    CHECK(desc.constantCount == 12);
}

TEST_CASE("f16 02: the grown structs have their frozen sizes") {
    CHECK(sizeof(FrameConstants) == 200);
    CHECK(sizeof(GPUMeshletCullParams) == 288);
}
