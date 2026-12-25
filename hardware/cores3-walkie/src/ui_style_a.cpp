#include "ui_style_a.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

namespace {
constexpr uint16_t rgb565(uint8_t r, uint8_t g, uint8_t b) {
    return ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3);
}

// Style A: Industrial Instrument palette (matches approved HTML/SVG prototype)
constexpr uint16_t C_BG          = rgb565(0x07, 0x09, 0x0C);
constexpr uint16_t C_BAR         = rgb565(0x0E, 0x13, 0x1B);
constexpr uint16_t C_LINE        = rgb565(0x1E, 0x27, 0x36);
constexpr uint16_t C_CARD        = rgb565(0x12, 0x1A, 0x26);
constexpr uint16_t C_CARD_BORDER = rgb565(0x24, 0x31, 0x44);
constexpr uint16_t C_TRACK       = rgb565(0x18, 0x22, 0x30);
constexpr uint16_t C_TICK        = rgb565(0x2E, 0x3C, 0x52);
constexpr uint16_t C_TICK_MAJ    = rgb565(0x4B, 0x5E, 0x7A);
constexpr uint16_t C_WHITE       = rgb565(0xF3, 0xF6, 0xFA);
constexpr uint16_t C_MUTED       = rgb565(0x6F, 0x7C, 0x91);

constexpr uint16_t C_GREEN       = rgb565(0x22, 0xE5, 0x84);
constexpr uint16_t C_GREEN_DIM   = rgb565(0x0B, 0x29, 0x1B);
constexpr uint16_t C_ORANGE      = rgb565(0xFF, 0x7A, 0x2F);
constexpr uint16_t C_ORANGE_DIM  = rgb565(0x2E, 0x18, 0x0B);
constexpr uint16_t C_CYAN        = rgb565(0x38, 0xBD, 0xF8);
constexpr uint16_t C_CYAN_DIM    = rgb565(0x0A, 0x22, 0x30);
constexpr uint16_t C_PURPLE      = rgb565(0xA8, 0x55, 0xF7);
constexpr uint16_t C_PURPLE_DIM  = rgb565(0x21, 0x0F, 0x33);
constexpr uint16_t C_PURPLE_SOFT = rgb565(0xE9, 0xD5, 0xFF);
constexpr uint16_t C_AMBER       = rgb565(0xFF, 0xB0, 0x20);
constexpr uint16_t C_AMBER_DIM   = rgb565(0x2F, 0x20, 0x06);
constexpr uint16_t C_AMBER_TRACK = rgb565(0x4F, 0x38, 0x0E);
constexpr uint16_t C_RED         = rgb565(0xFF, 0x44, 0x55);
constexpr uint16_t C_RED_DIM     = rgb565(0x30, 0x0D, 0x13);

constexpr float kDegToRad = 0.0174532925f;
}  // namespace

bool StyleARenderer::begin() {
    _canvas.setColorDepth(16);
    _canvas.setPsram(true);
    _ready = _canvas.createSprite(320, 240) != nullptr;
    if (!_ready) {
        _canvas.setPsram(false);
        _ready = _canvas.createSprite(320, 240) != nullptr;
    }
    return _ready;
}

void StyleARenderer::render(const WalkieState& st, uint32_t now_ms) {
    if (!_ready) return;
    _canvas.fillSprite(C_BG);
    drawTopBar(st, now_ms);

    if (st.page == ViewPage::Info) {
        drawInfo(st);
    } else if (st.link != LinkState::Online) {
        drawConnecting(st, now_ms);
    } else if (st.confirm_active) {
        drawConfirm(st, now_ms);
    } else if (st.reminder_due_active) {
        drawReminderDue(st, now_ms);
    } else if (st.result_kind != ResultKind::None && now_ms < st.result_until_ms) {
        drawResultOverlay(st);
    } else {
        switch (st.host) {
            case HostState::Idle:
                drawIdle(st, now_ms);
                break;
            case HostState::Listening:
                drawListening(st, now_ms, false);
                break;
            case HostState::Dictating:
                drawListening(st, now_ms, true);
                break;
            case HostState::NoteCapturing:
                drawNoteCapturing(st, now_ms);
                break;
            case HostState::Thinking:
                drawThinking(st, now_ms);
                break;
            case HostState::Speaking:
                drawSpeaking(st, now_ms);
                break;
            case HostState::Muted:
                drawMuted(st);
                break;
        }
    }

    drawToastOverlay(st, now_ms);
    _canvas.pushSprite(0, 0);
}

void StyleARenderer::drawDialTicks(int cx, int cy, int r_in, int r_out, int count, uint16_t color, uint16_t major_color) {
    for (int i = 0; i < count; ++i) {
        const bool major = (i % 3 == 0);
        const float ang = (static_cast<float>(i) * 360.0f / static_cast<float>(count) - 90.0f) * kDegToRad;
        const int r1 = major ? (r_in - 3) : r_in;
        const int x1 = cx + static_cast<int>(roundf(cosf(ang) * r1));
        const int y1 = cy + static_cast<int>(roundf(sinf(ang) * r1));
        const int x2 = cx + static_cast<int>(roundf(cosf(ang) * r_out));
        const int y2 = cy + static_cast<int>(roundf(sinf(ang) * r_out));
        if (major) {
            _canvas.drawWideLine(x1, y1, x2, y2, 1.8f, major_color);
        } else {
            _canvas.drawLine(x1, y1, x2, y2, color);
        }
    }
}

void StyleARenderer::drawWaveBars(
    int cx, int cy, const uint8_t* heights, int count, int bar_w, int gap, uint16_t color, uint32_t now_ms, bool animate
) {
    const int total_w = count * bar_w + (count - 1) * gap;
    const int start_x = cx - total_w / 2;
    const float t = static_cast<float>(now_ms) * 0.0085f;
    for (int i = 0; i < count; ++i) {
        float scale = 1.0f;
        if (animate) {
            const float wave = 0.5f + 0.5f * sinf(t + static_cast<float>(i) * 0.95f);
            scale = 0.38f + 0.62f * wave;
        }
        int h = static_cast<int>(roundf(static_cast<float>(heights[i]) * scale));
        if (h < 8) h = 8;
        const int x = start_x + i * (bar_w + gap);
        const int y = cy - h / 2;
        _canvas.fillRoundRect(x, y, bar_w, h, bar_w / 2, color);
    }
}

void StyleARenderer::drawBatteryGlyph(int x, int y, int pct, uint16_t color) {
    const int clamped = constrain(pct, 0, 100);
    const int fill_w = max(2, (clamped * 18) / 100);
    _canvas.drawRoundRect(x, y, 22, 11, 2, color);
    _canvas.fillRoundRect(x + 23, y + 3, 2, 5, 1, color);
    _canvas.fillRect(x + 2, y + 2, fill_w, 7, clamped <= 15 ? C_RED : color);
}

void StyleARenderer::drawBellBadge(int x, int y, int count, uint16_t color) {
    // Minimal bell outline
    _canvas.drawArc(x + 8, y + 7, 5, 4, 180, 360, color);
    _canvas.drawLine(x + 3, y + 7, x + 3, y + 11, color);
    _canvas.drawLine(x + 13, y + 7, x + 13, y + 11, color);
    _canvas.drawLine(x + 1, y + 12, x + 15, y + 12, color);
    _canvas.drawLine(x + 3, y + 11, x + 1, y + 12, color);
    _canvas.drawLine(x + 13, y + 11, x + 15, y + 12, color);
    _canvas.fillCircle(x + 8, y + 14, 1, color);

    if (count > 0) {
        _canvas.fillCircle(x + 16, y + 4, 6, C_AMBER);
        _canvas.setFont(&fonts::Font0);
        _canvas.setTextDatum(MC_DATUM);
        _canvas.setTextColor(C_BG);
        char buf[6];
        snprintf(buf, sizeof(buf), "%d", count > 9 ? 9 : count);
        _canvas.drawString(buf, x + 16, y + 4);
    }
}

void StyleARenderer::drawMicSlash(int cx, int cy, uint16_t color) {
    // Capsule
    _canvas.fillRoundRect(cx - 16, cy - 38, 32, 48, 16, color);
    _canvas.fillRoundRect(cx - 11, cy - 33, 22, 38, 11, C_RED_DIM);
    // Stand cradle arc (bottom semicircle: 0..180 deg in M5GFX)
    _canvas.drawArc(cx, cy - 8, 28, 23, 0, 180, color);
    _canvas.drawWideLine(cx, cy + 20, cx, cy + 34, 4.5f, color);
    _canvas.drawWideLine(cx - 18, cy + 34, cx + 18, cy + 34, 4.5f, color);
    // Diagonal slash with subtle halo for legibility
    _canvas.drawWideLine(cx - 38, cy - 34, cx + 38, cy + 36, 9.0f, C_RED_DIM);
    _canvas.drawWideLine(cx - 38, cy - 34, cx + 38, cy + 36, 6.0f, color);
}

void StyleARenderer::drawNotebookGlyph(int cx, int cy, uint16_t color) {
    _canvas.fillRoundRect(cx - 24, cy - 28, 48, 56, 7, C_ORANGE_DIM);
    _canvas.drawRoundRect(cx - 24, cy - 28, 48, 56, 7, color);
    _canvas.drawRoundRect(cx - 23, cy - 27, 46, 54, 6, color);
    _canvas.drawLine(cx - 15, cy - 26, cx - 15, cy + 26, color);
    // Obsidian-like diamond emblem
    _canvas.drawWideLine(cx + 3, cy - 15, cx + 14, cy, 2.5f, color);
    _canvas.drawWideLine(cx + 14, cy, cx + 3, cy + 15, 2.5f, color);
    _canvas.drawWideLine(cx + 3, cy + 15, cx - 8, cy, 2.5f, color);
    _canvas.drawWideLine(cx - 8, cy, cx + 3, cy - 15, 2.5f, color);
}

void StyleARenderer::drawShieldGlyph(int cx, int cy, uint16_t stroke, uint16_t fill) {
    // Stylized shield polygon scaled cleanly
    const int top_y = cy - 28;
    const int mid_y = cy + 6;
    const int bot_y = cy + 30;
    const int w = 24;
    _canvas.fillTriangle(cx, top_y, cx - w, top_y + 9, cx + w, top_y + 9, fill);
    _canvas.fillRect(cx - w + 2, top_y + 9, (w - 2) * 2, mid_y - (top_y + 9), fill);
    _canvas.fillTriangle(cx - w + 2, mid_y, cx + w - 2, mid_y, cx, bot_y, fill);

    _canvas.drawWideLine(cx, top_y, cx - w, top_y + 9, 3.0f, stroke);
    _canvas.drawWideLine(cx, top_y, cx + w, top_y + 9, 3.0f, stroke);
    _canvas.drawWideLine(cx - w, top_y + 9, cx - w + 2, mid_y, 3.0f, stroke);
    _canvas.drawWideLine(cx + w, top_y + 9, cx + w - 2, mid_y, 3.0f, stroke);
    _canvas.drawWideLine(cx - w + 2, mid_y, cx, bot_y, 3.0f, stroke);
    _canvas.drawWideLine(cx + w - 2, mid_y, cx, bot_y, 3.0f, stroke);

    // Exclamation mark
    _canvas.fillRoundRect(cx - 3, cy - 14, 6, 19, 3, stroke);
    _canvas.fillCircle(cx, cy + 12, 3, stroke);
}

void StyleARenderer::drawAlarmGlyph(int cx, int cy, uint16_t color, int shake_px) {
    const int x = cx + shake_px;
    // Bells / ears
    _canvas.drawWideLine(x - 28, cy - 22, x - 16, cy - 33, 4.0f, color);
    _canvas.drawWideLine(x + 28, cy - 22, x + 16, cy - 33, 4.0f, color);
    // Dial
    _canvas.drawArc(x, cy + 2, 28, 23, 0, 360, color);
    // Hands
    _canvas.drawWideLine(x, cy + 2, x, cy - 13, 3.8f, color);
    _canvas.drawWideLine(x, cy + 2, x + 11, cy + 9, 3.8f, color);
    // Feet
    _canvas.drawWideLine(x - 19, cy + 25, x - 27, cy + 34, 4.0f, color);
    _canvas.drawWideLine(x + 19, cy + 25, x + 27, cy + 34, 4.0f, color);
}

void StyleARenderer::drawActionPill(
    int x, int y, int w, int h, const char* label, uint16_t border, uint16_t fill, uint16_t fg
) {
    _canvas.fillRoundRect(x, y, w, h, 8, fill);
    _canvas.drawRoundRect(x, y, w, h, 8, border);
    _canvas.drawRoundRect(x + 1, y + 1, w - 2, h - 2, 7, border);
    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(fg);
    _canvas.drawString(label, x + w / 2, y + h / 2);
}

void StyleARenderer::drawTopBar(const WalkieState& st, uint32_t now_ms) {
    _canvas.fillRect(0, 0, 320, 28, C_BAR);
    _canvas.drawLine(12, 28, 308, 28, C_LINE);

    const bool note_mode = (st.mode == WalkieMode::Note) || (st.host == HostState::NoteCapturing);
    const bool muted = (st.host == HostState::Muted);
    const bool online = (st.link == LinkState::Online);
    const bool dict = (st.host == HostState::Dictating);

    uint16_t dot_color = C_AMBER;
    if (!online) dot_color = C_AMBER;
    else if (muted) dot_color = C_RED;
    else if (st.confirm_active || st.reminder_due_active) dot_color = C_AMBER;
    else if (note_mode) dot_color = C_ORANGE;
    else dot_color = C_GREEN;

    const bool pulse_off = (online && st.host == HostState::Idle && ((now_ms / 900) % 2 == 1));
    _canvas.fillCircle(18, 14, 4, pulse_off ? rgb565(0x14, 0x6B, 0x41) : dot_color);

    // Mode glyph: notebook vs chat bubble
    if (note_mode) {
        _canvas.drawRoundRect(30, 7, 12, 14, 2, C_ORANGE);
        _canvas.drawLine(33, 11, 39, 11, C_ORANGE);
        _canvas.drawLine(33, 14, 39, 14, C_ORANGE);
        _canvas.drawLine(33, 17, 37, 17, C_ORANGE);
    } else {
        const uint16_t ic = dict ? C_CYAN : dot_color;
        _canvas.drawRoundRect(30, 7, 14, 11, 2, ic);
        _canvas.fillTriangle(32, 17, 36, 17, 32, 21, ic);
    }

    const char* tag = "LUCY";
    uint16_t tag_color = C_MUTED;
    if (!online) {
        tag = (st.link == LinkState::NoWifi) ? "NOWIFI" : "SYNC";
        tag_color = C_AMBER;
    } else if (muted) {
        tag = "MUTE";
        tag_color = C_RED;
    } else if (st.confirm_active) {
        tag = "GATE";
        tag_color = C_AMBER;
    } else if (st.reminder_due_active) {
        tag = "DUE";
        tag_color = C_AMBER;
    } else if (dict) {
        tag = "DICT";
        tag_color = C_CYAN;
    } else if (note_mode) {
        tag = "NOTE";
        tag_color = C_ORANGE;
    }

    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(ML_DATUM);
    _canvas.setTextColor(tag_color);
    _canvas.drawString(tag, 50, 14);

    if (st.reminder_count > 0 || online) {
        drawBellBadge(228, 6, st.reminder_count, muted ? C_MUTED : C_WHITE);
    }
    drawBatteryGlyph(262, 9, st.battery_pct, st.charging ? C_GREEN : C_WHITE);
    char pct_buf[8];
    snprintf(pct_buf, sizeof(pct_buf), "%d", constrain(st.battery_pct, 0, 100));
    _canvas.setFont(&fonts::Font0);
    _canvas.setTextDatum(MR_DATUM);
    _canvas.setTextColor(C_MUTED);
    _canvas.drawString(pct_buf, 310, 14);
}

void StyleARenderer::drawConnecting(const WalkieState& st, uint32_t now_ms) {
    const int cx = 160, cy = 118;
    const uint16_t col = (st.link == LinkState::NoWifi) ? C_RED : C_CYAN;
    const int phase = static_cast<int>((now_ms / 12) % 360);

    _canvas.drawArc(cx, cy, 62, 58, 0, 360, C_TRACK);
    _canvas.drawArc(cx, cy, 42, 39, 0, 360, C_TRACK);
    if (st.link != LinkState::NoWifi) {
        _canvas.drawArc(cx, cy, 62, 57, phase, phase + 110, col);
        _canvas.drawArc(cx, cy, 42, 38, 360 - phase, 440 - phase, C_GREEN);
    }
    _canvas.fillCircle(cx, cy, 9, col);

    const char* label = "CONNECTING";
    if (st.link == LinkState::NoWifi) label = "NO WIFI SAVED";
    else if (st.link == LinkState::WifiConnecting) label = "JOINING WI-FI";
    else if (st.link == LinkState::Discovering) label = "FINDING MAC";
    else if (st.link == LinkState::WsConnecting) label = "LINKING BRIDGE";

    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(col);
    _canvas.drawString(label, cx, 212);
}

void StyleARenderer::drawIdle(const WalkieState& st, uint32_t now_ms) {
    const int cx = 160, cy = 122;
    drawDialTicks(cx, cy, 74, 82, 24, C_TICK, C_TICK_MAJ);
    _canvas.drawArc(cx, cy, 69, 65, 0, 360, C_TRACK);

    // Subtle breathing top green arc (centered at 270 deg = 12 o'clock)
    const int span = 38 + static_cast<int>(14.0f * (0.5f + 0.5f * sinf(static_cast<float>(now_ms) * 0.0025f)));
    _canvas.drawArc(cx, cy, 69, 65, 270 - span, 270 + span, C_GREEN);

    char time_buf[12];
    if (st.has_time) {
        snprintf(time_buf, sizeof(time_buf), "%02d:%02d", st.hour, st.minute);
    } else {
        snprintf(time_buf, sizeof(time_buf), "--:--");
    }
    _canvas.setFont(&fonts::Font6);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(C_WHITE);
    _canvas.drawString(time_buf, cx, cy + 2);

    char bottom_buf[28];
    if (st.next_reminder_min >= 0) {
        snprintf(bottom_buf, sizeof(bottom_buf), "READY · %dm", st.next_reminder_min);
    } else if (st.mode == WalkieMode::Note) {
        snprintf(bottom_buf, sizeof(bottom_buf), "NOTE MODE");
    } else {
        snprintf(bottom_buf, sizeof(bottom_buf), "READY");
    }
    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    const uint16_t bcol = (st.mode == WalkieMode::Note) ? C_ORANGE : C_GREEN;
    _canvas.fillCircle(cx - 56, 214, 4, bcol);
    _canvas.setTextColor(bcol);
    _canvas.drawString(bottom_buf, cx + 4, 214);
}

void StyleARenderer::drawListening(const WalkieState& st, uint32_t now_ms, bool dictating) {
    const uint16_t col = dictating ? C_CYAN : C_GREEN;
    const uint16_t dim = dictating ? C_CYAN_DIM : C_GREEN_DIM;
    _canvas.fillRoundRect(30, 52, 260, 124, 16, dim);
    _canvas.drawRoundRect(30, 52, 260, 124, 16, col);
    _canvas.drawRoundRect(31, 53, 258, 122, 15, col);

    static const uint8_t bars[13] = {24, 52, 74, 42, 86, 62, 34, 78, 56, 30, 68, 40, 22};
    uint8_t scaled[13];
    if (st.ptt_active) {
        const float amp = 0.25f + 0.75f * (static_cast<float>(st.mic_level) / 100.0f);
        for (int i = 0; i < 13; ++i) {
            const int h = static_cast<int>(roundf(static_cast<float>(bars[i]) * amp));
            scaled[i] = static_cast<uint8_t>(constrain(h, 10, 96));
        }
    }
    drawWaveBars(160, 114, st.ptt_active ? scaled : bars, 13, 7, 6, col, now_ms, true);

    const uint32_t sec = (now_ms >= st.state_entered_ms) ? ((now_ms - st.state_entered_ms) / 1000) : 0;
    char buf[28];
    const char* prefix = st.ptt_active
                             ? (dictating ? "PTT · DICT" : "PTT · TALK")
                             : (dictating ? "DICTATING" : "LISTENING");
    snprintf(buf, sizeof(buf), "%s  %02lu:%02lu", prefix,
             static_cast<unsigned long>(sec / 60), static_cast<unsigned long>(sec % 60));
    _canvas.fillCircle(74, 208, 4, col);
    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(col);
    _canvas.drawString(buf, 166, 208);
}

void StyleARenderer::drawNoteCapturing(const WalkieState& st, uint32_t now_ms) {
    _canvas.fillRoundRect(22, 50, 276, 126, 16, C_ORANGE_DIM);
    _canvas.drawRoundRect(22, 50, 276, 126, 16, C_ORANGE);
    _canvas.drawRoundRect(23, 51, 274, 124, 15, C_ORANGE);

    drawNotebookGlyph(84, 113, C_ORANGE);
    static const uint8_t bars[9] = {20, 44, 66, 36, 72, 48, 28, 60, 34};
    uint8_t scaled[9];
    if (st.ptt_active) {
        const float amp = 0.25f + 0.75f * (static_cast<float>(st.mic_level) / 100.0f);
        for (int i = 0; i < 9; ++i) {
            const int h = static_cast<int>(roundf(static_cast<float>(bars[i]) * amp));
            scaled[i] = static_cast<uint8_t>(constrain(h, 10, 86));
        }
    }
    drawWaveBars(206, 113, st.ptt_active ? scaled : bars, 9, 7, 6, C_ORANGE, now_ms, true);

    const uint32_t sec = (now_ms >= st.state_entered_ms) ? ((now_ms - st.state_entered_ms) / 1000) : 0;
    char buf[28];
    snprintf(buf, sizeof(buf), "%s  %02lu:%02lu",
             st.ptt_active ? "PTT · OBSIDIAN" : "OBSIDIAN",
             static_cast<unsigned long>(sec / 60), static_cast<unsigned long>(sec % 60));
    _canvas.fillCircle(66, 208, 4, C_ORANGE);
    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(C_ORANGE);
    _canvas.drawString(buf, 168, 208);
}

void StyleARenderer::drawThinking(const WalkieState& st, uint32_t now_ms) {
    const int cx = 160, cy = 116;
    const bool deep = st.deep_thinking;
    const uint16_t col = deep ? C_PURPLE : C_CYAN;
    const uint16_t dim = deep ? C_PURPLE_DIM : C_CYAN_DIM;

    drawDialTicks(cx, cy, 62, 70, 16, dim, col);
    _canvas.fillCircle(cx, cy, 52, dim);
    _canvas.drawArc(cx, cy, 55, 49, 0, 360, C_TRACK);

    const int a1 = static_cast<int>((now_ms / 7) % 360);
    _canvas.drawArc(cx, cy, 55, 49, a1, a1 + (deep ? 145 : 110), col);
    _canvas.drawArc(cx, cy, 54, 50, a1 + 180, a1 + (deep ? 280 : 225), deep ? C_PURPLE_SOFT : C_CYAN);

    if (deep) {
        const int a2 = 360 - static_cast<int>((now_ms / 9) % 360);
        _canvas.drawArc(cx, cy, 35, 31, a2, a2 + 140, C_PURPLE_SOFT);
    }
    _canvas.fillCircle(cx, cy, deep ? 10 : 12, col);

    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(col);
    _canvas.drawString(deep ? "DEEP THINK" : "THINKING", cx, 211);
}

void StyleARenderer::drawSpeaking(const WalkieState& st, uint32_t now_ms) {
    const int cx = 160, cy = 116;
    _canvas.drawArc(cx, cy, 70, 67, 130, 230, rgb565(0x16, 0x4E, 0x6A));
    _canvas.drawArc(cx, cy, 70, 67, 310, 410, rgb565(0x16, 0x4E, 0x6A));

    static const uint8_t bars[12] = {18, 36, 58, 82, 52, 92, 62, 86, 48, 72, 42, 24};
    drawWaveBars(cx, cy, bars, 12, 8, 6, C_CYAN, now_ms, true);

    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(C_CYAN);
    _canvas.drawString(st.remote_speaking ? "WALKIE · SPACE STOP" : "SPEAKING · SPACE STOP", cx, 211);
}

void StyleARenderer::drawMuted(const WalkieState& st) {
    _canvas.fillRoundRect(20, 46, 280, 148, 16, C_RED_DIM);
    _canvas.drawRoundRect(20, 46, 280, 148, 16, C_RED);
    _canvas.drawRoundRect(21, 47, 278, 146, 15, C_RED);
    drawMicSlash(160, 120, C_RED);

    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(C_RED);
    _canvas.drawString(st.auto_muted_by_flip ? "FACE DOWN · MUTED" : "MIC MUTED", 160, 218);
}

void StyleARenderer::drawConfirm(const WalkieState& st, uint32_t now_ms) {
    (void)now_ms;
    _canvas.fillRoundRect(14, 38, 292, 144, 14, C_AMBER_DIM);
    _canvas.drawRoundRect(14, 38, 292, 144, 14, C_AMBER);
    _canvas.drawRoundRect(15, 39, 290, 142, 13, C_AMBER);

    // Countdown arc around shield
    const int rem = constrain(st.confirm_remaining_sec, 0, 45);
    const int sweep = (rem * 360) / 45;
    _canvas.drawArc(84, 110, 48, 43, 0, 360, C_AMBER_TRACK);
    if (sweep > 0) {
        _canvas.drawArc(84, 110, 48, 43, 270, 270 + sweep, C_AMBER);
    }
    drawShieldGlyph(84, 110, C_AMBER, rgb565(0x2B, 0x1D, 0x04));

    _canvas.setTextDatum(ML_DATUM);
    _canvas.setFont(&fonts::Font2);
    _canvas.setTextColor(C_AMBER);
    _canvas.drawString("CONFIRM GATE", 148, 76);

    _canvas.setFont(&fonts::Font4);
    _canvas.setTextColor(C_WHITE);
    _canvas.drawString(st.confirm_label, 148, 110);

    char sec_buf[12];
    snprintf(sec_buf, sizeof(sec_buf), "%ds", rem);
    _canvas.setFont(&fonts::Font4);
    _canvas.setTextColor(C_AMBER);
    _canvas.drawString(sec_buf, 148, 146);

    drawActionPill(18, 194, 134, 34, "del  NO", C_RED, C_RED_DIM, C_RED);
    drawActionPill(168, 194, 134, 34, "ok  YES", C_GREEN, C_GREEN_DIM, C_GREEN);
}

void StyleARenderer::drawReminderDue(const WalkieState& st, uint32_t now_ms) {
    const bool flash = ((now_ms / 450) % 2 == 0);
    const uint16_t border = flash ? C_AMBER : rgb565(0x8A, 0x5E, 0x0F);
    _canvas.fillRoundRect(14, 38, 292, 144, 14, C_AMBER_DIM);
    _canvas.drawRoundRect(14, 38, 292, 144, 14, border);
    _canvas.drawRoundRect(15, 39, 290, 142, 13, border);
    _canvas.drawRoundRect(16, 40, 288, 140, 12, border);

    const int shake = static_cast<int>(roundf(sinf(static_cast<float>(now_ms) * 0.025f) * 3.0f));
    drawAlarmGlyph(84, 110, C_AMBER, shake);

    _canvas.setTextDatum(ML_DATUM);
    _canvas.setFont(&fonts::Font2);
    _canvas.setTextColor(C_AMBER);
    _canvas.drawString("REMINDER", 140, 78);

    _canvas.setFont(&fonts::Font6);
    _canvas.setTextColor(C_WHITE);
    _canvas.drawString(st.reminder_due_time[0] ? st.reminder_due_time : "--:--", 136, 124);

    drawActionPill(92, 194, 136, 34, "ok  DISMISS", C_AMBER, C_AMBER_DIM, C_AMBER);
}

void StyleARenderer::drawInfo(const WalkieState& st) {
    const int cx = 86, cy = 122;
    const int pct = constrain(st.battery_pct, 0, 100);
    const int sweep = (pct * 360) / 100;
    const uint16_t bcol = pct <= 15 ? C_RED : C_GREEN;

    _canvas.drawArc(cx, cy, 52, 42, 0, 360, C_TRACK);
    if (sweep > 0) {
        _canvas.drawArc(cx, cy, 52, 42, 270, 270 + sweep, bcol);
    }
    char pct_buf[10];
    snprintf(pct_buf, sizeof(pct_buf), "%d%%", pct);
    _canvas.setFont(&fonts::Font4);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(C_WHITE);
    _canvas.drawString(pct_buf, cx, cy - 4);
    _canvas.setFont(&fonts::Font0);
    _canvas.setTextColor(C_MUTED);
    _canvas.drawString(st.charging ? "CHARGING" : "BATTERY", cx, cy + 20);

    // Card 1: Mac link
    const bool online = (st.link == LinkState::Online);
    _canvas.fillRoundRect(160, 52, 142, 44, 9, C_CARD);
    _canvas.drawRoundRect(160, 52, 142, 44, 9, C_CARD_BORDER);
    _canvas.fillCircle(176, 74, 5, online ? C_GREEN : C_AMBER);
    _canvas.setTextDatum(ML_DATUM);
    _canvas.setFont(&fonts::Font0);
    _canvas.setTextColor(C_MUTED);
    _canvas.drawString("LINK · MAC", 190, 65);
    _canvas.setFont(&fonts::Font2);
    _canvas.setTextColor(online ? C_GREEN : C_AMBER);
    _canvas.drawString(online ? "ONLINE" : "SEARCH", 190, 82);

    // Card 2: Next reminder
    _canvas.fillRoundRect(160, 106, 142, 44, 9, C_CARD);
    _canvas.drawRoundRect(160, 106, 142, 44, 9, C_CARD_BORDER);
    _canvas.fillCircle(176, 128, 5, st.next_reminder_min >= 0 ? C_AMBER : C_MUTED);
    _canvas.setFont(&fonts::Font0);
    _canvas.setTextColor(C_MUTED);
    _canvas.drawString("NEXT REMINDER", 190, 119);
    _canvas.setFont(&fonts::Font2);
    if (st.next_reminder_min >= 0) {
        char rem_buf[16];
        snprintf(rem_buf, sizeof(rem_buf), "%dm (%d)", st.next_reminder_min, st.reminder_count);
        _canvas.setTextColor(C_AMBER);
        _canvas.drawString(rem_buf, 190, 136);
    } else {
        _canvas.setTextColor(C_MUTED);
        _canvas.drawString("NONE", 190, 136);
    }

    // Card 3: Wi-Fi RSSI / Keyboard status
    _canvas.fillRoundRect(160, 160, 142, 34, 9, C_CARD);
    _canvas.drawRoundRect(160, 160, 142, 34, 9, C_CARD_BORDER);
    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(C_CYAN);
    char sig_buf[24];
    snprintf(sig_buf, sizeof(sig_buf), "WS · %d dBm", st.rssi_dbm);
    _canvas.drawString(sig_buf, 231, 177);

    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(C_PURPLE);
    _canvas.drawString("Fn · RETURN", 160, 219);
}

void StyleARenderer::drawResultOverlay(const WalkieState& st) {
    const bool is_ok = (st.result_kind == ResultKind::Ok);
    const uint16_t fg = is_ok ? C_GREEN : C_RED;
    const uint16_t bg = is_ok ? C_GREEN_DIM : C_RED_DIM;
    const int cx = 160;
    const int cy = 108;

    _canvas.fillRoundRect(16, 40, 288, 184, 16, bg);
    _canvas.drawRoundRect(16, 40, 288, 184, 16, fg);
    _canvas.drawRoundRect(17, 41, 286, 182, 15, fg);
    _canvas.drawRoundRect(18, 42, 284, 180, 14, fg);

    _canvas.drawArc(cx, cy, 46, 40, 0, 360, fg);
    if (is_ok) {
        // Bold checkmark
        _canvas.drawWideLine(cx - 21, cy + 2, cx - 6, cy + 18, 7.0f, fg);
        _canvas.drawWideLine(cx - 6, cy + 18, cx + 23, cy - 16, 7.0f, fg);
    } else {
        // Bold X cross
        _canvas.drawWideLine(cx - 19, cy - 19, cx + 19, cy + 19, 7.0f, fg);
        _canvas.drawWideLine(cx + 19, cy - 19, cx - 19, cy + 19, 7.0f, fg);
    }

    _canvas.setFont(&fonts::Font4);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(fg);
    _canvas.drawString(st.result_label[0] ? st.result_label : (is_ok ? "OK" : "ERROR"), cx, 188);
}

void StyleARenderer::drawToastOverlay(const WalkieState& st, uint32_t now_ms) {
    if (!st.toast_text[0] || now_ms >= st.toast_until_ms) return;
    _canvas.fillRoundRect(82, 196, 156, 30, 15, C_CARD);
    _canvas.drawRoundRect(82, 196, 156, 30, 15, C_CYAN);
    _canvas.setFont(&fonts::Font2);
    _canvas.setTextDatum(MC_DATUM);
    _canvas.setTextColor(C_WHITE);
    _canvas.drawString(st.toast_text, 160, 211);
}
