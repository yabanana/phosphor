#include "core/input.h"

#include <doctest/doctest.h>

#include <SDL3/SDL_events.h>

using namespace phosphor;

namespace {

SDL_Event key(SDL_EventType type, SDL_Scancode code = SDL_SCANCODE_W, bool repeat = false) {
    SDL_Event e{};
    e.type         = type;
    e.key.scancode = code;
    e.key.repeat   = repeat;
    return e;
}

SDL_Event button(SDL_EventType type, u8 index = 3) {
    SDL_Event e{};
    e.type          = type;
    e.button.button = index;
    return e;
}

} // namespace

TEST_CASE("input: the UI can take a press but never a release") {
    for (const bool pressCaptured : {false, true})
        for (const bool releaseCaptured : {false, true}) {
            CAPTURE(pressCaptured);
            CAPTURE(releaseCaptured);
            Input input;
            input.processEvent(key(SDL_EVENT_KEY_DOWN, SDL_SCANCODE_S), false);
            input.processEvent(button(SDL_EVENT_MOUSE_BUTTON_DOWN, 1), false);
            CHECK(input.processEvent(key(SDL_EVENT_KEY_DOWN), pressCaptured) == !pressCaptured);
            CHECK_FALSE(input.processEvent(button(SDL_EVENT_MOUSE_BUTTON_DOWN), pressCaptured));
            CHECK(input.isKeyDown(SDL_SCANCODE_W) == !pressCaptured);
            CHECK(input.isMouseButtonDown(3) == !pressCaptured);
            input.processEvent(key(SDL_EVENT_KEY_UP), releaseCaptured);
            input.processEvent(button(SDL_EVENT_MOUSE_BUTTON_UP), releaseCaptured);
            CHECK_FALSE(input.isKeyDown(SDL_SCANCODE_W));
            CHECK_FALSE(input.isMouseButtonDown(3));
            // The other key and button stay down, whatever the UI takes meanwhile.
            CHECK_FALSE(input.processEvent(key(SDL_EVENT_KEY_DOWN, SDL_SCANCODE_S, true), true));
            CHECK(input.isKeyDown(SDL_SCANCODE_S));
            CHECK(input.isMouseButtonDown(1));
        }
}

TEST_CASE("input: a press counts once until the release, also when both arrive together") {
    Input input;
    for (int tap = 0; tap < 2; ++tap) {
        CHECK(input.processEvent(key(SDL_EVENT_KEY_DOWN), false));
        CHECK_FALSE(input.processEvent(key(SDL_EVENT_KEY_DOWN, SDL_SCANCODE_W, true), false));
        CHECK_FALSE(input.processEvent(key(SDL_EVENT_KEY_UP), false));
    }
}

TEST_CASE("input: a key held since the UI took its press does nothing until it goes down again") {
    Input input;
    CHECK_FALSE(input.processEvent(key(SDL_EVENT_KEY_DOWN), true));
    CHECK_FALSE(input.processEvent(key(SDL_EVENT_KEY_DOWN, SDL_SCANCODE_W, true), false));
    CHECK_FALSE(input.isKeyDown(SDL_SCANCODE_W));
    input.processEvent(key(SDL_EVENT_KEY_UP), false);
    CHECK(input.processEvent(key(SDL_EVENT_KEY_DOWN), false));
    CHECK(input.isKeyDown(SDL_SCANCODE_W));
}

TEST_CASE("input: mouse motion adds up until it is read, without the part of the UI") {
    Input input;
    SDL_Event motion{}, wheel{};
    motion.type        = SDL_EVENT_MOUSE_MOTION;
    motion.motion.xrel = 2.0f;
    motion.motion.yrel = -1.0f;
    wheel.type         = SDL_EVENT_MOUSE_WHEEL;
    wheel.wheel.y      = 0.5f;
    for (const bool captured : {false, true, false}) {
        input.processEvent(motion, captured);
        input.processEvent(wheel, captured);
    }
    CHECK(input.getMouseDelta() == glm::vec2(4.0f, -2.0f));
    CHECK(input.getScrollDelta() == 1.0f);
    input.resetMotion();
    CHECK(input.getMouseDelta() == glm::vec2(0.0f));
    CHECK(input.getScrollDelta() == 0.0f);
}
