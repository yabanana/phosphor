#pragma once
// F16 ticket 09b: the ONE source of the blending-array row insertion (red-commit stubs; the real bodies come in step 2).
#include "renderer/fp_strict.h"
#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PHOSPHOR_OIT_ROWS_FN static __attribute__((unused))
#else
#define PHOSPHOR_OIT_ROWS_FN [[nodiscard]] inline
#endif

namespace phosphor {

struct OitRow {
    float r;
    float g;
    float b;
    float t;
    float z;
};

struct OitRows {
    OitRow r0;
    OitRow r1;
    OitRow r2;
    OitRow r3;
};

PHOSPHOR_OIT_ROWS_FN OitRow oitEmptyRow() {
    return OitRow{};
}

PHOSPHOR_OIT_ROWS_FN bool oitInFront(float, float) {
    return false;
}

PHOSPHOR_OIT_ROWS_FN OitRow oitMergeRows(OitRow, OitRow) {
    return OitRow{};
}

PHOSPHOR_OIT_ROWS_FN OitRows oitInsert(OitRows rows, OitRow) {
    return rows;
}

} // namespace phosphor

#undef PHOSPHOR_OIT_ROWS_FN
