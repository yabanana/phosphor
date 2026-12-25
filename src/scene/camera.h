#pragma once

#include "core/types.h"
#include <glm/glm.hpp>

namespace phosphor {

class Input; // forward declaration

class Camera {
public:
    Camera(float fovY, float aspect, float nearPlane);

    // --- Update modes ---
    void updateFPS(const Input& input, float dt);
    /// What updateOrbit() turns around and from how far; the camera moves there at the next updateOrbit().
    void setOrbit(glm::vec3 target, float distance);
    void updateOrbit(const Input& input);

    // --- Setters ---
    void setAspect(float aspect);
    void setPosition(glm::vec3 pos);
    void setYawPitch(float yaw, float pitch); // degrees

    // --- Getters ---
    [[nodiscard]] glm::mat4 getView()       const;
    [[nodiscard]] glm::mat4 getProjection() const; // reverse-Z and infinite: there is no far plane
    [[nodiscard]] glm::vec3 getPosition()   const { return position_; }
    [[nodiscard]] glm::vec3 getFront()      const { return front_; }
    [[nodiscard]] glm::vec3 getRight()      const;
    [[nodiscard]] glm::vec3 getUp()         const;
    [[nodiscard]] float     getNear()       const { return nearPlane_; }
    [[nodiscard]] float     getFovY()       const { return fovY_; }

private:
    void turn(glm::vec2 mouseDelta);

    glm::vec3 position_{0.0f, 0.0f, 5.0f};
    glm::vec3 front_; // an orbiting camera takes it from its position, not from yaw and pitch: the last bits differ
    float     yaw_   = -90.0f; // degrees, -90 = looking along -Z
    float     pitch_ = 0.0f;   // degrees

    float fovY_;
    float aspect_;
    float nearPlane_;

    glm::vec3 orbitTarget_{0.0f};
    float     orbitDistance_ = 5.0f;
};

} // namespace phosphor
