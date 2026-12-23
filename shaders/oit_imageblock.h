#pragma once
// The blending rows of a transparent-surface fragment: the imageblock it returns, the conversion to the float rows of
// renderer/oit_rows.h, which the insertion works on, and the delay that tests the order of their accesses.
#include "renderer/oit_layout.h"
#include "renderer/oit_rows.h"

struct OitOut {
    phosphor::OitBlendingArray ib [[imageblock_data]];
};

// --debug-oit-skew N: on materials of even index, N dummy iterations before the fragment reads its rows.
static void oitSkewDelay(float positionX, uint materialIndex, uint iterations) {
    constexpr uint MAX_ITERATIONS = 100000u; // the option's range
    float skew = positionX;
    if ((materialIndex & 1u) == 0u) {
        const uint n = min(iterations, MAX_ITERATIONS);
        for (uint i = 0u; i < n; ++i) skew = skew * 1.0001f + 0.25f;
    }
    if (skew < 0.0f) discard_fragment(); // never true (positionX >= 0): keeps the loop alive
}

static phosphor::OitRows oitLoadRows(phosphor::OitBlendingArray ib) {
    using phosphor::OitRow;
    phosphor::OitRows rows;
    rows.r0 = OitRow{float(ib.c0.r), float(ib.c0.g), float(ib.c0.b), float(ib.c0.a), ib.z0};
    rows.r1 = OitRow{float(ib.c1.r), float(ib.c1.g), float(ib.c1.b), float(ib.c1.a), ib.z1};
    rows.r2 = OitRow{float(ib.c2.r), float(ib.c2.g), float(ib.c2.b), float(ib.c2.a), ib.z2};
    rows.r3 = OitRow{float(ib.c3.r), float(ib.c3.g), float(ib.c3.b), float(ib.c3.a), ib.z3};
    return rows;
}

// Every colour channel is clamped before the conversion: half() of a value out of range is an infinity.
static half4 oitStoreColour(phosphor::OitRow row) {
    using phosphor::oitHalfRange;
    return half4(half(oitHalfRange(row.r)), half(oitHalfRange(row.g)), half(oitHalfRange(row.b)), half(row.t));
}

static OitOut oitStoreRows(phosphor::OitRows rows) {
    OitOut out;
    out.ib.c0 = oitStoreColour(rows.r0);
    out.ib.c1 = oitStoreColour(rows.r1);
    out.ib.c2 = oitStoreColour(rows.r2);
    out.ib.c3 = oitStoreColour(rows.r3);
    out.ib.z0 = rows.r0.z;
    out.ib.z1 = rows.r1.z;
    out.ib.z2 = rows.r2.z;
    out.ib.z3 = rows.r3.z;
    return out;
}
