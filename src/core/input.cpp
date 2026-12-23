#include "core/input.h"

#include <utility>

namespace phosphor {

bool Input::processEvent(const SDL_Event& event, bool captured) {
    switch (event.type) {
    case SDL_EVENT_KEY_DOWN:
        if (captured || event.key.scancode >= SDL_SCANCODE_COUNT) break;
        return !std::exchange(keys_[event.key.scancode], true);
    case SDL_EVENT_KEY_UP:
        if (event.key.scancode < SDL_SCANCODE_COUNT) keys_[event.key.scancode] = false;
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (!captured) mouseButtons_ |= 1u << event.button.button;
        break;
    case SDL_EVENT_MOUSE_BUTTON_UP:
        mouseButtons_ &= ~(1u << event.button.button);
        break;
    case SDL_EVENT_MOUSE_MOTION:
        if (!captured) mouseDelta_ += glm::vec2(event.motion.xrel, event.motion.yrel);
        break;
    case SDL_EVENT_MOUSE_WHEEL:
        if (!captured) scrollDelta_ += event.wheel.y;
        break;
    default:
        break;
    }
    return false;
}

void Input::resetMotion() {
    mouseDelta_  = {0.0f, 0.0f};
    scrollDelta_ = 0.0f;
}

bool Input::isKeyDown(SDL_Scancode key) const { return key < SDL_SCANCODE_COUNT && keys_[key]; }

bool Input::isMouseButtonDown(u32 button) const { return (mouseButtons_ & (1u << button)) != 0; }

} // namespace phosphor
