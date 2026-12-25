#pragma once

#include <M5Faces.h>
#include <M5Unified.h>
#include <stdint.h>

#include "walkie_types.h"

struct KeyEvent {
    AnchorKey key = AnchorKey::None;
    bool pressed = false;
    uint32_t held_ms = 0;
};

class DirectAnchorKeys {
public:
    bool begin(m5::I2C_Class* i2c);
    bool isReady() const { return _ready; }

    // Polls Direct mode raw 10-byte frames and emits at most one debounced edge event per call.
    // All 28 middle letter/symbol keys are intentionally ignored to prevent accidental presses.
    bool poll(KeyEvent& out);

    // Syncs Keyboard3 dual physical indicator LEDs only when the desired mode changes.
    void syncLeds(const WalkieState& st);

private:
    static constexpr uint32_t DEBOUNCE_MS = 35;

    static constexpr uint8_t kCount = 7;
    struct TrackedKey {
        AnchorKey id;
        bool state;
        bool raw_state;
        uint32_t last_change_ms;
        uint32_t press_start_ms;

        constexpr TrackedKey(AnchorKey k)
            : id(k), state(false), raw_state(false), last_change_ms(0), press_start_ms(0) {}
    };

    M5Faces_Keyboard3 _kb;
    bool _ready = false;
    uint8_t _last_led_mode = 0xFF;
    uint32_t _last_poll_ms = 0;
    bool _has_active_frame = false;
    bool _raw_pressed[kCount] = {};

    TrackedKey _keys[kCount] = {
        {AnchorKey::Space},
        {AnchorKey::Ok},
        {AnchorKey::Del},
        {AnchorKey::AA},
        {AnchorKey::Zero},
        {AnchorKey::Sym},
        {AnchorKey::Fn},
    };
};
