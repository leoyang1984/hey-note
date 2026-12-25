#include "keys_direct.h"

bool DirectAnchorKeys::begin(m5::I2C_Class* i2c) {
    _ready = false;
    if (!i2c) return false;
    if (_kb.begin(i2c) != M5FACES_OK) return false;
    if (_kb.setMode(M5FACES_MODE_DIRECT) != M5FACES_OK) return false;
    _kb.setLED(M5FACES_LED_OFF);
    _last_led_mode = M5FACES_LED_OFF;
    _ready = true;
    return true;
}

bool DirectAnchorKeys::poll(KeyEvent& out) {
    out = KeyEvent{};
    if (!_ready) return false;

    const uint32_t now = millis();
    if (now - _last_poll_ms >= 10) {
        _last_poll_ms = now;
        m5faces_direct_data_t frame = {};
        const m5faces_direct_event_t evt = _kb.pollDirect(&frame);
        if (evt == M5FACES_DIRECT_PRESSED || evt == M5FACES_DIRECT_CHANGED) {
            _has_active_frame = true;
            // Only the 7 anchor keys are decoded; all 28 middle keys are ignored.
            _raw_pressed[0] = ((frame.rows[2].key_bits & (1U << 0)) == 0);  // SPACE
            _raw_pressed[1] = frame.modifier.enter;                          // ok
            _raw_pressed[2] = ((frame.rows[1].key_bits & (1U << 0)) == 0);  // del
            _raw_pressed[3] = frame.modifier.aA;                             // aA
            _raw_pressed[4] = ((frame.rows[2].key_bits & (1U << 9)) == 0);  // 0
            _raw_pressed[5] = frame.modifier.sym;                            // sym
            _raw_pressed[6] = frame.modifier.fn;                             // Fn
        } else if (evt == M5FACES_DIRECT_RELEASED) {
            _has_active_frame = false;
            for (uint8_t i = 0; i < kCount; ++i) _raw_pressed[i] = false;
        }
    }

    for (uint8_t i = 0; i < kCount; ++i) {
        TrackedKey& k = _keys[i];
        const bool sample = _raw_pressed[i];
        if (sample != k.raw_state) {
            k.raw_state = sample;
            k.last_change_ms = now;
        }
        if (sample != k.state && (now - k.last_change_ms) >= DEBOUNCE_MS) {
            k.state = sample;
            out.key = k.id;
            out.pressed = sample;
            if (sample) {
                k.press_start_ms = now;
                out.held_ms = 0;
            } else {
                out.held_ms = now - k.press_start_ms;
            }
            return true;
        }
    }
    return false;
}

void DirectAnchorKeys::syncLeds(const WalkieState& st) {
    if (!_ready) return;
    uint8_t target = M5FACES_LED_OFF;
    const bool muted = (st.host == HostState::Muted);
    const bool note_active =
        (st.host == HostState::NoteCapturing) || (st.result_kind == ResultKind::Ok);
    if (st.confirm_active || st.reminder_due_active) {
        target = M5FACES_LED_ALT_FAST;
    } else if (muted && note_active) {
        target = M5FACES_LED_MANUAL_BOTH;
    } else if (muted) {
        target = M5FACES_LED_MANUAL_LEFT;
    } else if (note_active) {
        target = M5FACES_LED_MANUAL_RIGHT;
    }
    if (target != _last_led_mode) {
        if (_kb.setLED(target) == M5FACES_OK) {
            _last_led_mode = target;
        }
    }
}
