#pragma once

#include "core/types.h"

namespace phosphor::pipe::forward {

/// TEST ONLY (--debug-material-module): the scenes whose resolve kernels come from the exact-maths module.
enum class MaterialModule : u8 {
    Fast,     // none: exactModuleKernel is the identity; the fast kernels with a feature mask are not in the archive (use --pipeline-sync)
    Exact,    // the product: scenes with material features
    ExactAll, // featureless scenes too, so a layer stack and its single-material pair are compared in one maths mode
};

} // namespace phosphor::pipe::forward
