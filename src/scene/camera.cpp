#include "scene/camera.h"
#include "core/input.h"

#include <glm/gtc/matrix_transform.hpp>
#include <SDL3/SDL_scancode.h>
#include <algorithm>
#include <cmath>

namespace phosphor {

namespace {

constexpr glm::vec3 WORLD_UP{0.0f, 1.0f, 0.0f};
constexpr float MOVE_SPEED         = 5.0f; // metres per second
constexpr float SPRINT_MULTIPLIER  = 3.0f;
constexpr float MOUSE_SENSITIVITY  = 0.1f; // degrees per pixel
constexpr float ORBIT_MIN_DISTANCE = 0.5f;
constexpr float ORBIT_MAX_DISTANCE = 100.0f;

glm::vec3 direction(float yaw, float pitch) {
    const float yawRad   = glm::radians(yaw);
    const float pitchRad = glm::radians(pitch);
    return {std::cos(pitchRad) * std::cos(yawRad), std::sin(pitchRad), std::cos(pitchRad) * std::sin(yawRad)};
}

} // namespace

Camera::Camera(float fovY, float aspect, float nearPlane)
    : fovY_(fovY)
    , aspect_(aspect)
    , nearPlane_(nearPlane)
{
    setYawPitch(yaw_, pitch_);
}

// ---------------------------------------------------------------------------
// FPS-style update: WASD movement, mouse look, shift to sprint
// ---------------------------------------------------------------------------
void Camera::updateFPS(const Input& input, float dt) {
    if (input.isMouseButtonDown(3)) turn(input.getMouseDelta()); // right mouse button

    float speed = MOVE_SPEED * dt;
    if (input.isKeyDown(SDL_SCANCODE_LSHIFT)) {
        speed *= SPRINT_MULTIPLIER;
    }

    const glm::vec3 right = getRight();
    if (input.isKeyDown(SDL_SCANCODE_W)) position_ += front_ * speed;
    if (input.isKeyDown(SDL_SCANCODE_S)) position_ -= front_ * speed;
    if (input.isKeyDown(SDL_SCANCODE_A)) position_ -= right * speed;
    if (input.isKeyDown(SDL_SCANCODE_D)) position_ += right * speed;
    if (input.isKeyDown(SDL_SCANCODE_E)) position_ += WORLD_UP * speed;
    if (input.isKeyDown(SDL_SCANCODE_Q)) position_ -= WORLD_UP * speed;
}

void Camera::setOrbit(glm::vec3 target, float distance) {
    orbitTarget_   = target;
    orbitDistance_ = distance;
}

// ---------------------------------------------------------------------------
// Orbit update: left-drag rotates around target, scroll zooms
// ---------------------------------------------------------------------------
void Camera::updateOrbit(const Input& input) {
    if (input.isMouseButtonDown(1)) turn(input.getMouseDelta()); // left mouse button

    const float scroll = input.getScrollDelta();
    if (scroll != 0.0f) {
        orbitDistance_ -= scroll * orbitDistance_ * 0.1f;
        orbitDistance_  = std::clamp(orbitDistance_, ORBIT_MIN_DISTANCE, ORBIT_MAX_DISTANCE);
    }

    position_ = orbitTarget_ + direction(yaw_, pitch_) * orbitDistance_;
    front_    = glm::normalize(orbitTarget_ - position_);
}

glm::mat4 Camera::getView() const { return glm::lookAt(position_, position_ + front_, getUp()); }

// With GLM_FORCE_DEPTH_ZERO_TO_ONE this maps near to 1 and far to 0.
glm::mat4 Camera::getProjection() const {
    const float f = 1.0f / std::tan(fovY_ * 0.5f);
    glm::mat4 projection(0.0f);
    projection[0][0] =  f / aspect_;
    projection[1][1] =  f;
    projection[2][3] = -1.0f;      // perspective divide
    projection[3][2] =  nearPlane_;
    return projection;
}

glm::vec3 Camera::getRight() const { return glm::normalize(glm::cross(front_, WORLD_UP)); }
glm::vec3 Camera::getUp() const { return glm::normalize(glm::cross(getRight(), front_)); }

void Camera::setAspect(float aspect) { aspect_ = aspect; }
void Camera::setPosition(glm::vec3 pos) { position_ = pos; }

void Camera::setYawPitch(float yaw, float pitch) {
    yaw_   = yaw;
    pitch_ = std::clamp(pitch, -89.0f, 89.0f);
    front_ = glm::normalize(direction(yaw_, pitch_));
}

void Camera::turn(glm::vec2 mouseDelta) {
    setYawPitch(yaw_ + mouseDelta.x * MOUSE_SENSITIVITY, pitch_ - mouseDelta.y * MOUSE_SENSITIVITY);
}

} // namespace phosphor
