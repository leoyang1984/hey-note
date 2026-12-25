#pragma once

#include <M5GFX.h>
#include <M5Unified.h>
#include <stdint.h>

#include "walkie_types.h"

class StyleARenderer {
public:
    bool begin();
    void render(const WalkieState& st, uint32_t now_ms);

private:
    M5Canvas _canvas{&M5.Display};
    bool _ready = false;

    void drawTopBar(const WalkieState& st, uint32_t now_ms);
    void drawConnecting(const WalkieState& st, uint32_t now_ms);
    void drawIdle(const WalkieState& st, uint32_t now_ms);
    void drawListening(const WalkieState& st, uint32_t now_ms, bool dictating);
    void drawNoteCapturing(const WalkieState& st, uint32_t now_ms);
    void drawThinking(const WalkieState& st, uint32_t now_ms);
    void drawSpeaking(const WalkieState& st, uint32_t now_ms);
    void drawMuted(const WalkieState& st);
    void drawConfirm(const WalkieState& st, uint32_t now_ms);
    void drawReminderDue(const WalkieState& st, uint32_t now_ms);
    void drawInfo(const WalkieState& st);
    void drawResultOverlay(const WalkieState& st);
    void drawToastOverlay(const WalkieState& st, uint32_t now_ms);

    void drawDialTicks(int cx, int cy, int r_in, int r_out, int count, uint16_t color, uint16_t major_color);
    void drawWaveBars(int cx, int cy, const uint8_t* heights, int count, int bar_w, int gap, uint16_t color, uint32_t now_ms, bool animate);
    void drawBatteryGlyph(int x, int y, int pct, uint16_t color);
    void drawBellBadge(int x, int y, int count, uint16_t color);
    void drawMicSlash(int cx, int cy, uint16_t color);
    void drawNotebookGlyph(int cx, int cy, uint16_t color);
    void drawShieldGlyph(int cx, int cy, uint16_t stroke, uint16_t fill);
    void drawAlarmGlyph(int cx, int cy, uint16_t color, int shake_px);
    void drawActionPill(int x, int y, int w, int h, const char* label, uint16_t border, uint16_t fill, uint16_t fg);
};
