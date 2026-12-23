#pragma once
#include "core/types.h"
#include <array>

namespace phosphor {

// One temporal state per view. The render graph orders the GPU accesses.
class HistoryRegistry {
  public:
    static constexpr u32 MaxViews = 4;
    struct Extent {
        u32 inputWidth = 0, inputHeight = 0, outputWidth = 0, outputHeight = 0;
        bool operator==(const Extent &) const = default;
    };
    struct View {
        Extent extent{};
        u64 scene = 0, generation = 0;
        u32 sample = 0;
        bool valid = false;
        const char *resetReason = "initial";
        std::array<float, 16> previousViewProjection{};
    };
    struct Decision {
        bool reset;
        u64 generation;
        const char *reason;
    };
    Decision begin(u32 view, Extent extent, u64 scene, bool cameraCut = false, bool explicitReset = false);
    // Each registry owns one signal across views: Hi-Z stores a jittered
    // projection, while motion/reconstruction stores an unjittered one.
    void write(u32 view, const float *viewProjection);
    void invalidate(u32 view, const char *reason);
    [[nodiscard]] const View &get(u32 view) const;

  private:
    std::array<View, MaxViews> views_{};
};

void applyRasterJitter(float *output, const float *projection, float x, float y, u32 width, u32 height);
float halton(u32 index, u32 base);
std::array<float, 2> temporalJitter(u32 sample);

} // namespace phosphor
