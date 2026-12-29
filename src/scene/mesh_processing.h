#pragma once

#include "scene/procedural.h"

namespace phosphor {

/// Fill the attributes a glTF primitive may omit, as the specification asks:
///  - missing normals: flat normals (per triangle, counter-clockwise);
///  - missing tangents: MikkTSpace from positions, normals and UVs, with w
///    negated for glTF's top-left UV origin, so that bitangent =
///    cross(N, T) * w points towards decreasing V (engine convention, see
///    tests/test_procedural.cpp).  Without UVs any unit vector
///    perpendicular to the normal is used (no normal map can apply).
/// The primitive is expanded per triangle, completed and re-welded, so shared
/// vertices stay shared unless a new flat normal or tangent splits them; the
/// result has UVs too, zero if it had none.  No-op on a mesh with normals and
/// tangents.
void completeGeometry(MeshData& geometry);

/// A tangent frame is usable when the tangent projected on the plane of the normal is finite and not (nearly) zero.
[[nodiscard]] bool tangentFrameUsable(const glm::vec3& normal, const glm::vec4& tangent);

/// Replace every unusable tangent (zero length, parallel to the normal, non-finite) by a perpendicular of the normal
/// with handedness +1 (or the supplied +-1).  Returns the number of vertices repaired.  Used for primitives whose
/// material needs a tangent frame (KHR_materials_anisotropy): MikkTSpace itself returns zero tangents on degenerate UVs.
u32 repairTangentFrames(MeshData& geometry);

} // namespace phosphor
