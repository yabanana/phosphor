#pragma once

#include <Metal/Metal.hpp>

#include <stdexcept>
#include <string>

namespace phosphor {

// The caller owns the table. Zero texture slots leave the descriptor default untouched.
[[nodiscard]] inline MTL4::ArgumentTable* newArgumentTable(MTL::Device* device, NS::UInteger buffers,
                                                           NS::UInteger textures, const char* label) {
    auto* descriptor = MTL4::ArgumentTableDescriptor::alloc()->init();
    descriptor->setMaxBufferBindCount(buffers);
    if (textures) descriptor->setMaxTextureBindCount(textures);
    descriptor->setLabel(NS::String::string(label, NS::UTF8StringEncoding));
    NS::Error* error = nullptr;
    auto* table = device->newArgumentTable(descriptor, &error);
    descriptor->release();
    if (!table) throw std::runtime_error(std::string("Failed to create argument table ") + label);
    return table;
}

} // namespace phosphor
