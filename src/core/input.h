#pragma once

#include "core/types.h"
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_scancode.h>
#include <glm/glm.hpp>
#include <array>

namespace phosphor {

/// What the user holds down now, and what the mouse did since the last resetMotion().
class Input {
public:
    /// Returns true when a key goes down; a key repeat is not a press. `captured`: the UI owns this event. A press that the UI takes does
    /// nothing until the key goes down again; a release always counts, or a key held when the UI takes the focus would stay down.
    bool processEvent(const SDL_Event& event, bool captured);
    void resetMotion();

    bool      isKeyDown(SDL_Scancode key) const { return keys_[key]; }
    bool      isMouseButtonDown(u32 button) const;
    glm::vec2 getMouseDelta() const { return mouseDelta_; }
    f32       getScrollDelta() const { return scrollDelta_; }

private:
    std::array<bool, SDL_SCANCODE_COUNT> keys_{};
    u32       mouseButtons_ = 0;
    glm::vec2 mouseDelta_{0.0f, 0.0f};
    f32       scrollDelta_ = 0.0f;
};

} // namespace phosphor
