#pragma once
#include <cstddef>
inline int sysctlbyname(const char*, void*, std::size_t*, void*, std::size_t) { return -1; }
