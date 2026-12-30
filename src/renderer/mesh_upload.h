#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace phosphor {

// A single triangle needs just 3 index bytes and 12 vertex-reference bytes.
// Only the destination has a 16-byte minimum.
struct MeshUpload {
    const void* data;
    std::size_t bytes;

    [[nodiscard]] constexpr std::size_t capacity() const { return std::max<std::size_t>(bytes, 16); }

    // Write capacity() bytes into a separate staging slice. A null source requests all zeros.
    void stage(std::uint8_t* destination) const {
        const std::size_t copied = data ? bytes : 0;
        if (copied) std::memcpy(destination, data, copied);
        if (copied < capacity()) std::memset(destination + copied, 0, capacity() - copied);
    }
};

} // namespace phosphor
