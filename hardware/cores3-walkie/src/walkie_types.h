#pragma once

#include <Arduino.h>
#include <stdint.h>

enum class LinkState : uint8_t {
    NoWifi,
    WifiConnecting,
    Discovering,
    WsConnecting,
    Online,
};

enum class HostState : uint8_t {
    Idle,
    Listening,
    Dictating,
    NoteCapturing,
    Thinking,
    Speaking,
    Muted,
};

enum class WalkieMode : uint8_t {
    Chat,
    Note,
};

enum class ViewPage : uint8_t {
    Main,
    Info,
};

enum class AnchorKey : uint8_t {
    None,
    Space,
    Ok,
    Del,
    AA,
    Zero,
    Sym,
    Fn,
};

enum class ResultKind : uint8_t {
    None,
    Ok,
    Error,
};

struct WalkieState {
    LinkState link = LinkState::WifiConnecting;
    HostState host = HostState::Idle;
    WalkieMode mode = WalkieMode::Chat;
    ViewPage page = ViewPage::Main;
    bool deep_thinking = false;
    bool keyboard_ready = false;

    bool confirm_active = false;
    char confirm_label[16] = "MCP · RUN";
    int confirm_remaining_sec = 0;

    int reminder_count = 0;
    int next_reminder_min = -1;  // -1 = none
    bool reminder_due_active = false;
    char reminder_due_time[8] = "";

    int battery_pct = 0;
    bool charging = false;
    int rssi_dbm = 0;
    int hour = 0;
    int minute = 0;
    bool has_time = false;

    uint32_t state_entered_ms = 0;
    bool auto_muted_by_flip = false;

    char toast_text[20] = "";
    uint32_t toast_until_ms = 0;

    ResultKind result_kind = ResultKind::None;
    char result_label[18] = "";
    uint32_t result_until_ms = 0;

    bool ptt_active = false;
    uint8_t mic_level = 0;
    bool remote_speaking = false;
};
