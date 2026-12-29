#include "renderer/emissive_domain.h"
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <cmath>
namespace phosphor::di {
namespace {
bool sameAreaDomain(const glm::mat3& previous,const glm::mat3& current) {
    if(previous==current)return true;
    // The metric of a singular matrix does not tell which side of the flat emitter is its front.
    const glm::dmat3 a(previous),b(current);
    const double orientation=glm::determinant(a)*glm::determinant(b);
    return std::isfinite(orientation) && orientation>0 && glm::transpose(a)*a==glm::transpose(b)*b;
}
}
bool EmissiveDomainTracker::update(std::span<const GPUEmissiveSurface> emitters,std::span<const float> worlds) {
    std::vector<glm::mat3> linear;
    u32 slot=~0u;
    for(const auto& e:emitters) {
        if(!e.valid || e.instanceSlot==slot)continue; // the triangles of an instance are adjacent
        slot=e.instanceSlot;
        linear.emplace_back(glm::make_mat4(&worlds[size_t(slot)*16]));
    }
    const bool changed=!std::ranges::equal(linear_,linear,sameAreaDomain);
    linear_=std::move(linear);
    return changed;
}
}
