#include <Arduino.h>
#include <ArduinoJson.h>
#include <M5Unified.h>
#include <Preferences.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <WiFiUdp.h>
#include <WebSocketsClient.h>

#include <math.h>
#include <string.h>
#include <time.h>

#include "device_config.h"
#include "keys_direct.h"
#include "ui_style_a.h"
#include "walkie_audio.h"
#include "walkie_types.h"

namespace {
constexpr char DISCOVER_REQ[] = "HEYNOTE_WALKIE_DISCOVER_V1";
constexpr char DISCOVER_REPLY_PREFIX[] = "HEYNOTE_WALKIE_BRIDGE_V1 ";
constexpr uint16_t LOCAL_UDP_PORT = 4216;
constexpr uint32_t DISCOVERY_INTERVAL_MS = 2000;
constexpr uint32_t WIFI_RETRY_MS = 10000;
constexpr uint32_t PING_INTERVAL_MS = 5000;
constexpr uint32_t IMU_INTERVAL_MS = 100;
constexpr uint32_t FLIP_HOLD_MS = 600;
constexpr uint32_t PTT_HOLD_THRESHOLD_MS = 280;
constexpr uint32_t PTT_MAX_MS = 30000;
constexpr uint32_t BATTERY_DIM_MS = 20000;
constexpr uint32_t BATTERY_SLEEP_MS = 25000;
constexpr uint8_t BRIGHT_NORMAL = 190;
constexpr uint8_t BRIGHT_DIM = 40;
constexpr uint8_t BOTTOM3_RGB_PIN = 5;

void turn_off_bottom3_rgb() {
    // Faces Bottom3 mounts SK6812 RGB side light bars on CoreS3 GPIO 5.
    // Send 512 zero bits (covers up to 16 RGB or RGBW LEDs) so both bars latch OFF.
    rmt_obj_t* rmt = rmtInit(BOTTOM3_RGB_PIN, RMT_TX_MODE, RMT_MEM_64);
    if (rmt != nullptr) {
        rmtSetTick(rmt, 100);
        static rmt_data_t zeros[512];
        for (size_t i = 0; i < 512; ++i) {
            zeros[i].level0 = 1;
            zeros[i].duration0 = 4;  // 0.4us (T0H)
            zeros[i].level1 = 0;
            zeros[i].duration1 = 8;  // 0.8us (T0L)
        }
        rmtWriteBlocking(rmt, zeros, 512);
        delayMicroseconds(100);
        rmtDeinit(rmt);
    }
    pinMode(BOTTOM3_RGB_PIN, OUTPUT);
    digitalWrite(BOTTOM3_RGB_PIN, LOW);
}

DirectAnchorKeys keys;
StyleARenderer ui;
WalkieAudio audio;
WalkieState st;
WiFiUDP udp;
WebSocketsClient ws;

String wifi_ssid;
String wifi_password;
String bridge_ip;
uint16_t bridge_port = WALKIE_WS_PORT;
bool ws_started = false;
bool udp_started = false;
bool rtc_synced_this_conn = false;
bool ws_rx_seen = false;
uint32_t rx_audio_bytes = 0;

uint32_t last_discovery_ms = 0;
uint32_t wifi_attempt_ms = 0;
uint32_t last_ping_ms = 0;
uint32_t last_draw_ms = 0;
uint32_t last_imu_ms = 0;
uint32_t last_telemetry_ms = 0;
bool dirty = true;

int64_t synced_local_epoch = 0;
uint32_t synced_millis = 0;

// IMU face-down mute + pickup wake
uint32_t face_down_since_ms = 0;
uint32_t face_up_since_ms = 0;
float last_ax = 0.0f, last_ay = 0.0f, last_az = 1.0f;
bool has_prev_accel = false;

// Unified short-tap (Mac mic) vs hold (CoreS3 walkie PTT) for SPACE / 0 / sym
AnchorKey hold_key = AnchorKey::None;
uint32_t hold_start_ms = 0;
bool ptt_started = false;
int16_t mic_pcm_buf[WalkieAudio::MIC_CHUNK_SAMPLES];

// Battery auto-sleep tracking
uint32_t last_activity_ms = 0;
uint8_t current_brightness = BRIGHT_NORMAL;
bool screen_asleep = false;

void set_brightness(uint8_t level) {
    if (current_brightness != level) {
        M5.Display.setBrightness(level);
        current_brightness = level;
    }
}

void wake_screen() {
    last_activity_ms = millis();
    if (screen_asleep || current_brightness < BRIGHT_NORMAL) {
        screen_asleep = false;
        set_brightness(BRIGHT_NORMAL);
        dirty = true;
    }
}

void show_toast(const char* text, uint32_t duration_ms = 900) {
    strncpy(st.toast_text, text, sizeof(st.toast_text) - 1);
    st.toast_text[sizeof(st.toast_text) - 1] = '\0';
    st.toast_until_ms = millis() + duration_ms;
    dirty = true;
}

void set_host_state(HostState next) {
    if (st.host != next) {
        st.host = next;
        st.state_entered_ms = millis();
        dirty = true;
    }
}

HostState parse_host_state(const char* s) {
    if (!s) return HostState::Idle;
    if (strcmp(s, "LISTENING") == 0) return HostState::Listening;
    if (strcmp(s, "DICTATING") == 0) return HostState::Dictating;
    if (strcmp(s, "NOTE_CAPTURING") == 0) return HostState::NoteCapturing;
    if (strcmp(s, "THINKING") == 0) return HostState::Thinking;
    if (strcmp(s, "SPEAKING") == 0) return HostState::Speaking;
    if (strcmp(s, "MUTED") == 0) return HostState::Muted;
    return HostState::Idle;
}

const char* ptt_intent_for_key(AnchorKey k) {
    if (k == AnchorKey::Zero) return "note";
    if (k == AnchorKey::Sym) return "dictate";
    return "chat";
}

HostState ptt_state_for_key(AnchorKey k) {
    if (k == AnchorKey::Zero) return HostState::NoteCapturing;
    if (k == AnchorKey::Sym) return HostState::Dictating;
    return HostState::Listening;
}

void sync_clock_from_server(int64_t epoch, int32_t tz_offset) {
    if (epoch <= 1700000000LL) return;
    const int64_t local_epoch = epoch + static_cast<int64_t>(tz_offset);
    synced_local_epoch = local_epoch;
    synced_millis = millis();
    st.has_time = true;

    time_t t = static_cast<time_t>(local_epoch);
    struct tm tm_buf = {};
    gmtime_r(&t, &tm_buf);
    st.hour = tm_buf.tm_hour;
    st.minute = tm_buf.tm_min;

    if (!rtc_synced_this_conn && M5.Rtc.isEnabled()) {
        m5::rtc_datetime_t dt;
        dt.date.year = tm_buf.tm_year + 1900;
        dt.date.month = tm_buf.tm_mon + 1;
        dt.date.date = tm_buf.tm_mday;
        dt.date.weekDay = tm_buf.tm_wday;
        dt.time.hours = tm_buf.tm_hour;
        dt.time.minutes = tm_buf.tm_min;
        dt.time.seconds = tm_buf.tm_sec;
        M5.Rtc.setDateTime(&dt);
        rtc_synced_this_conn = true;
    }
    dirty = true;
}

void update_clock_display() {
    if (synced_local_epoch > 0) {
        const int64_t now_local = synced_local_epoch + static_cast<int64_t>((millis() - synced_millis) / 1000);
        time_t t = static_cast<time_t>(now_local);
        struct tm tm_buf = {};
        gmtime_r(&t, &tm_buf);
        if (tm_buf.tm_hour != st.hour || tm_buf.tm_min != st.minute || !st.has_time) {
            st.hour = tm_buf.tm_hour;
            st.minute = tm_buf.tm_min;
            st.has_time = true;
            dirty = true;
        }
        return;
    }
    if (M5.Rtc.isEnabled()) {
        auto dt = M5.Rtc.getDateTime();
        if (dt.date.year >= 2024) {
            if (dt.time.hours != st.hour || dt.time.minutes != st.minute || !st.has_time) {
                st.hour = dt.time.hours;
                st.minute = dt.time.minutes;
                st.has_time = true;
                dirty = true;
            }
        }
    }
}

void load_wifi_credentials() {
    if (strlen(WALKIE_WIFI_SSID) > 0) {
        wifi_ssid = WALKIE_WIFI_SSID;
        wifi_password = WALKIE_WIFI_PASSWORD;
        return;
    }
    Preferences prefs;
    if (prefs.begin("walkie", true)) {
        wifi_ssid = prefs.getString("ssid", "");
        wifi_password = prefs.getString("password", "");
        prefs.end();
    }
    if (wifi_ssid.isEmpty() && prefs.begin("codex-terminal", true)) {
        wifi_ssid = prefs.getString("ssid", "");
        wifi_password = prefs.getString("password", "");
        prefs.end();
    }
}

void send_json(JsonDocument& doc) {
    String json;
    serializeJson(doc, json);
    ws.sendTXT(json);
}

void send_hello() {
    JsonDocument doc;
    doc["type"] = "device.hello";
    doc["device_id"] = WiFi.macAddress();
    doc["firmware"] = "0.2.0";
    doc["token"] = WALKIE_PAIRING_TOKEN;
    send_json(doc);
}

void send_action(const char* action) {
    if (st.link != LinkState::Online) {
        show_toast("OFFLINE", 700);
        return;
    }
    JsonDocument doc;
    doc["type"] = "device.action";
    doc["action"] = action;
    send_json(doc);
}

void send_audio_control(const char* type, const char* intent = nullptr) {
    if (st.link != LinkState::Online) return;
    JsonDocument doc;
    doc["type"] = type;
    if (intent) doc["intent"] = intent;
    send_json(doc);
}

void send_ping() {
    if (st.link != LinkState::Online) return;
    JsonDocument doc;
    doc["type"] = "device.ping";
    doc["battery"] = st.battery_pct;
    doc["rssi"] = st.rssi_dbm;
    doc["charging"] = st.charging;
    send_json(doc);
    last_ping_ms = millis();
}

void finish_ptt(bool cancel) {
    if (!ptt_started) return;
    if (!cancel) {
        uint8_t lvl = 0;
        size_t n = audio.pollMic(mic_pcm_buf, WalkieAudio::MIC_CHUNK_SAMPLES, lvl);
        if (n > 0 && st.link == LinkState::Online) {
            ws.sendBIN(reinterpret_cast<uint8_t*>(mic_pcm_buf), n * sizeof(int16_t));
        }
    }
    audio.stopMic(!cancel);
    ptt_started = false;
    st.ptt_active = false;
    st.mic_level = 0;
    if (cancel) {
        send_audio_control("device.audio.cancel");
        set_host_state(HostState::Idle);
    } else {
        send_audio_control("device.audio.end");
        set_host_state(HostState::Thinking);
    }
    dirty = true;
}

void handle_server_message(uint8_t* payload, size_t length) {
    JsonDocument doc;
    if (deserializeJson(doc, payload, length)) return;

    const char* type = doc["type"] | "";
    if (strcmp(type, "bridge.hello") == 0) {
        st.link = LinkState::Online;
        rtc_synced_this_conn = false;
        sync_clock_from_server(doc["epoch"] | 0LL, doc["tz_offset"] | 0);
        send_ping();
        wake_screen();
        dirty = true;
        Serial.println("[Walkie] Bridge authenticated");
    } else if (strcmp(type, "bridge.pong") == 0) {
        sync_clock_from_server(doc["epoch"] | 0LL, doc["tz_offset"] | 0);
    } else if (strcmp(type, "bridge.result") == 0) {
        const char* kind = doc["kind"] | "ok";
        const char* label = doc["label"] | "OK";
        const uint32_t dur = constrain(static_cast<int>(doc["duration_ms"] | 2400), 500, 5000);
        st.result_kind = (strcmp(kind, "ok") == 0) ? ResultKind::Ok : ResultKind::Error;
        strncpy(st.result_label, label, sizeof(st.result_label) - 1);
        st.result_label[sizeof(st.result_label) - 1] = '\0';
        st.result_until_ms = millis() + dur;
        st.toast_until_ms = 0;
        wake_screen();
        dirty = true;
    } else if (strcmp(type, "audio.out.start") == 0) {
        if (!ptt_started) {
            rx_audio_bytes = 0;
            audio.startPlayback();
            st.remote_speaking = true;
            wake_screen();
            dirty = true;
        }
    } else if (strcmp(type, "audio.out.end") == 0) {
        audio.markPlaybackEnd();
    } else if (strcmp(type, "audio.out.stop") == 0) {
        audio.stopPlayback();
        st.remote_speaking = false;
        dirty = true;
    } else if (strcmp(type, "state.snapshot") == 0) {
        st.link = LinkState::Online;
        const HostState next_host = parse_host_state(doc["state"] | "IDLE");
        if (!ptt_started) {
            set_host_state(next_host);
        }
        const char* mode_str = doc["mode"] | "chat";
        st.mode = (strcmp(mode_str, "note") == 0) ? WalkieMode::Note : WalkieMode::Chat;
        st.deep_thinking = doc["deep_thinking"] | false;

        if (!doc["confirm"].isNull() && doc["confirm"].is<JsonObject>()) {
            st.confirm_active = true;
            const char* lbl = doc["confirm"]["label"] | "ACTION";
            strncpy(st.confirm_label, lbl, sizeof(st.confirm_label) - 1);
            st.confirm_label[sizeof(st.confirm_label) - 1] = '\0';
            st.confirm_remaining_sec = doc["confirm"]["remaining_sec"] | 0;
        } else {
            st.confirm_active = false;
        }

        st.reminder_count = doc["reminder_count"] | 0;
        st.next_reminder_min = doc["next_reminder_min"].isNull() ? -1 : (doc["next_reminder_min"] | -1);

        if (!doc["reminder_due"].isNull() && doc["reminder_due"].is<JsonObject>()) {
            st.reminder_due_active = true;
            const char* rtime = doc["reminder_due"]["time"] | "--:--";
            strncpy(st.reminder_due_time, rtime, sizeof(st.reminder_due_time) - 1);
            st.reminder_due_time[sizeof(st.reminder_due_time) - 1] = '\0';
        } else {
            st.reminder_due_active = false;
        }

        if (next_host != HostState::Muted) {
            st.auto_muted_by_flip = false;
        }
        if (next_host != HostState::Idle || st.confirm_active || st.reminder_due_active) {
            wake_screen();
        }
        sync_clock_from_server(doc["epoch"] | 0LL, doc["tz_offset"] | 0);
        dirty = true;
    }
}

void ws_event(WStype_t type, uint8_t* payload, size_t length) {
    if (type == WStype_CONNECTED) {
        Serial.println("[Walkie] WS connected, sending hello");
        send_hello();
    } else if (type == WStype_TEXT) {
        ws_rx_seen = true;
        handle_server_message(payload, length);
    } else if (type == WStype_BIN) {
        ws_rx_seen = true;
        if (!ptt_started && audio.isPlaying()) {
            rx_audio_bytes += static_cast<uint32_t>(length);
            audio.pushPlaybackPcm(payload, length);
        }
    } else if (type == WStype_DISCONNECTED) {
        if (ptt_started) finish_ptt(true);
        audio.stopPlayback();
        st.remote_speaking = false;
        if (st.link == LinkState::Online || st.link == LinkState::WsConnecting) {
            Serial.println("[Walkie] WS disconnected, resuming discovery");
            ws_started = false;
            st.confirm_active = false;
            st.reminder_due_active = false;
            if (WiFi.status() == WL_CONNECTED) {
                st.link = LinkState::Discovering;
                if (!udp_started) {
                    udp.begin(LOCAL_UDP_PORT);
                    udp_started = true;
                }
                last_discovery_ms = 0;
            } else {
                st.link = LinkState::WifiConnecting;
            }
            wake_screen();
            dirty = true;
        }
    }
}

void begin_wifi() {
    if (wifi_ssid.isEmpty()) {
        st.link = LinkState::NoWifi;
        dirty = true;
        return;
    }
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.begin(wifi_ssid.c_str(), wifi_password.c_str());
    wifi_attempt_ms = millis();
    st.link = LinkState::WifiConnecting;
    dirty = true;
    Serial.printf("[Walkie] Connecting Wi-Fi: %s\n", wifi_ssid.c_str());
}

void start_discovery() {
    if (ws_started) ws.disconnect();
    udp.stop();
    udp.begin(LOCAL_UDP_PORT);
    udp_started = true;
    st.link = LinkState::Discovering;
    last_discovery_ms = 0;
    dirty = true;
    Serial.printf("[Walkie] Wi-Fi OK (%s), discovering bridge on UDP %u\n",
                  WiFi.localIP().toString().c_str(), WALKIE_DISCOVERY_PORT);
}

void connect_bridge(const String& ip, uint16_t port) {
    bridge_ip = ip;
    bridge_port = port;
    if (udp_started) {
        udp.stop();
        udp_started = false;
    }
    st.link = LinkState::WsConnecting;
    dirty = true;
    Serial.printf("[Walkie] Discovered bridge %s:%u\n", bridge_ip.c_str(), bridge_port);
    if (ws_started) ws.disconnect();
    ws.begin(bridge_ip, bridge_port, "/");
    ws.setReconnectInterval(3000);
    ws.onEvent(ws_event);
    ws_started = true;
}

void poll_discovery() {
    const uint32_t now = millis();
    if (now - last_discovery_ms >= DISCOVERY_INTERVAL_MS) {
        IPAddress bcast(255, 255, 255, 255);
        udp.beginPacket(bcast, WALKIE_DISCOVERY_PORT);
        udp.write(reinterpret_cast<const uint8_t*>(DISCOVER_REQ), strlen(DISCOVER_REQ));
        udp.endPacket();

        IPAddress local = WiFi.localIP();
        IPAddress mask = WiFi.subnetMask();
        IPAddress subnet_bcast;
        for (int i = 0; i < 4; ++i) {
            subnet_bcast[i] = local[i] | (~mask[i]);
        }
        if (subnet_bcast != bcast) {
            udp.beginPacket(subnet_bcast, WALKIE_DISCOVERY_PORT);
            udp.write(reinterpret_cast<const uint8_t*>(DISCOVER_REQ), strlen(DISCOVER_REQ));
            udp.endPacket();
        }
        last_discovery_ms = now;
    }

    const int packet_size = udp.parsePacket();
    if (packet_size <= 0) return;
    char buf[96] = {};
    const int n = udp.read(buf, sizeof(buf) - 1);
    if (n <= 0) return;
    buf[n] = '\0';
    String reply(buf);
    reply.trim();
    if (!reply.startsWith(DISCOVER_REPLY_PREFIX)) return;
    const uint16_t port = static_cast<uint16_t>(reply.substring(strlen(DISCOVER_REPLY_PREFIX)).toInt());
    if (port > 0) connect_bridge(udp.remoteIP().toString(), port);
}

bool is_voice_key(AnchorKey k) {
    return k == AnchorKey::Space || k == AnchorKey::Zero || k == AnchorKey::Sym;
}

void handle_key_event(const KeyEvent& ev) {
    wake_screen();

    if (ev.pressed && st.result_kind != ResultKind::None) {
        st.result_kind = ResultKind::None;
        st.result_until_ms = 0;
        dirty = true;
    }

    if (is_voice_key(ev.key)) {
        if (ev.pressed) {
            if (audio.isPlaying()) {
                audio.stopPlayback();
                st.remote_speaking = false;
            }
            hold_key = ev.key;
            hold_start_ms = millis();
            ptt_started = false;
            return;
        }
        if (hold_key != ev.key) return;
        hold_key = AnchorKey::None;
        if (ptt_started) {
            finish_ptt(false);
            return;
        }
        // Short tap (< 280ms) -> Phase 1 Mac-mic action
        if (ev.key == AnchorKey::Space) {
            send_action("wake_toggle");
            show_toast("WAKE / STOP", 500);
        } else if (ev.key == AnchorKey::Zero) {
            send_action("note_toggle");
        } else if (ev.key == AnchorKey::Sym) {
            send_action("dictate_toggle");
        }
        return;
    }

    if (!ev.pressed) return;

    const bool is_capturing =
        (st.host == HostState::Listening || st.host == HostState::Dictating ||
         st.host == HostState::NoteCapturing);

    switch (ev.key) {
        case AnchorKey::Ok:
            send_action("ok");
            show_toast(
                is_capturing ? "SUBMIT" : (st.confirm_active ? "APPROVED" : (st.reminder_due_active ? "DISMISSED" : "OK")),
                650
            );
            break;
        case AnchorKey::Del:
            if (ptt_started) {
                hold_key = AnchorKey::None;
                finish_ptt(true);
                show_toast("CANCELLED", 650);
                break;
            }
            if (audio.isPlaying()) {
                audio.stopPlayback();
                st.remote_speaking = false;
            }
            send_action("del");
            show_toast(st.confirm_active ? "REJECTED" : "CANCEL / UNDO", 650);
            break;
        case AnchorKey::AA:
            if (ptt_started) {
                hold_key = AnchorKey::None;
                finish_ptt(true);
            }
            send_action("mute_toggle");
            show_toast(st.host == HostState::Muted ? "UNMUTE" : "MUTE", 650);
            break;
        case AnchorKey::Fn:
            st.page = (st.page == ViewPage::Main) ? ViewPage::Info : ViewPage::Main;
            dirty = true;
            break;
        default:
            break;
    }
}

void update_ptt() {
    const uint32_t now = millis();
    if (hold_key != AnchorKey::None && !ptt_started && (now - hold_start_ms) >= PTT_HOLD_THRESHOLD_MS) {
        if (st.link == LinkState::Online && st.host != HostState::Muted && !st.confirm_active && !st.reminder_due_active) {
            if (audio.startMic()) {
                ptt_started = true;
                st.ptt_active = true;
                st.mic_level = 0;
                st.page = ViewPage::Main;
                send_audio_control("device.audio.start", ptt_intent_for_key(hold_key));
                set_host_state(ptt_state_for_key(hold_key));
                wake_screen();
                dirty = true;
            } else {
                hold_key = AnchorKey::None;
                show_toast("MIC ERROR", 800);
            }
        } else {
            hold_key = AnchorKey::None;
            if (st.link != LinkState::Online) show_toast("OFFLINE", 700);
        }
    }

    if (!ptt_started) return;

    uint8_t lvl = 0;
    while (true) {
        const size_t n = audio.pollMic(mic_pcm_buf, WalkieAudio::MIC_CHUNK_SAMPLES, lvl);
        if (n == 0) break;
        if (st.link == LinkState::Online) {
            ws.sendBIN(reinterpret_cast<uint8_t*>(mic_pcm_buf), n * sizeof(int16_t));
        }
        st.mic_level = lvl;
        dirty = true;
    }
    if ((now - hold_start_ms) >= PTT_MAX_MS) {
        hold_key = AnchorKey::None;
        finish_ptt(false);
    }
}

void poll_imu_and_wake() {
    if (!M5.Imu.isEnabled()) return;
    const uint32_t now = millis();
    if (now - last_imu_ms < IMU_INTERVAL_MS) return;
    last_imu_ms = now;

    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    if (!M5.Imu.getAccel(&ax, &ay, &az)) return;

    // Pickup wake when screen is dimmed/asleep on battery
    if (has_prev_accel && (screen_asleep || current_brightness < BRIGHT_NORMAL)) {
        const float delta = fabsf(ax - last_ax) + fabsf(ay - last_ay) + fabsf(az - last_az);
        if (delta > 0.38f) {
            wake_screen();
        }
    }
    last_ax = ax;
    last_ay = ay;
    last_az = az;
    has_prev_accel = true;

    if (st.link != LinkState::Online || ptt_started) return;

    if (az < -0.78f) {
        face_up_since_ms = 0;
        if (face_down_since_ms == 0) {
            face_down_since_ms = now;
        } else if (now - face_down_since_ms >= FLIP_HOLD_MS && st.host != HostState::Muted) {
            st.auto_muted_by_flip = true;
            send_action("mute_on");
            show_toast("FACE DOWN MUTE", 800);
        }
    } else if (az > 0.55f) {
        face_down_since_ms = 0;
        if (face_up_since_ms == 0) {
            face_up_since_ms = now;
        } else if (now - face_up_since_ms >= FLIP_HOLD_MS && st.auto_muted_by_flip) {
            st.auto_muted_by_flip = false;
            send_action("mute_off");
            show_toast("UNMUTED", 700);
        }
    } else {
        face_down_since_ms = 0;
        face_up_since_ms = 0;
    }
}

void update_telemetry() {
    const uint32_t now = millis();
    if (now - last_telemetry_ms < 2000 && last_telemetry_ms != 0) return;
    last_telemetry_ms = now;

    const int pct = M5.Power.getBatteryLevel();
    const bool chg = M5.Power.isCharging();
    const int rssi = (WiFi.status() == WL_CONNECTED) ? WiFi.RSSI() : 0;
    if (pct != st.battery_pct || chg != st.charging || rssi != st.rssi_dbm) {
        st.battery_pct = pct;
        st.charging = chg;
        st.rssi_dbm = rssi;
        if (chg) wake_screen();
        dirty = true;
    }
    update_clock_display();
}

void update_power_management() {
    if (st.charging) {
        if (screen_asleep || current_brightness < BRIGHT_NORMAL) wake_screen();
        return;
    }
    const bool can_sleep =
        (st.host == HostState::Idle && !st.confirm_active && !st.reminder_due_active &&
         st.result_kind == ResultKind::None && !ptt_started && !audio.isPlaying() &&
         st.page == ViewPage::Main && st.link == LinkState::Online);
    if (!can_sleep) {
        last_activity_ms = millis();
        if (screen_asleep || current_brightness < BRIGHT_NORMAL) wake_screen();
        return;
    }

    const uint32_t idle_ms = millis() - last_activity_ms;
    if (idle_ms >= BATTERY_SLEEP_MS) {
        if (!screen_asleep) {
            screen_asleep = true;
            set_brightness(0);
        }
    } else if (idle_ms >= BATTERY_DIM_MS) {
        set_brightness(BRIGHT_DIM);
    }
}

void drain_ws_and_audio(int max_iters) {
    if (!ws_started || (st.link != LinkState::Online && st.link != LinkState::WsConnecting)) return;
    for (int i = 0; i < max_iters; ++i) {
        ws_rx_seen = false;
        ws.loop();
        if (audio.pollPlayback()) {
            Serial.printf("[Walkie] Playback done: bytes=%lu underruns=%lu\n",
                          static_cast<unsigned long>(rx_audio_bytes),
                          static_cast<unsigned long>(audio.playbackUnderruns()));
            st.remote_speaking = false;
            send_audio_control("device.audio.done");
            dirty = true;
        }
        if (!ws_rx_seen) break;
    }
}

void update_network() {
    const uint32_t now = millis();
    if (st.link == LinkState::NoWifi) return;

    if (st.link == LinkState::WifiConnecting) {
        if (WiFi.status() == WL_CONNECTED) start_discovery();
        else if (now - wifi_attempt_ms >= WIFI_RETRY_MS) {
            WiFi.disconnect();
            begin_wifi();
        }
        return;
    }

    if (WiFi.status() != WL_CONNECTED) {
        if (ptt_started) finish_ptt(true);
        if (ws_started) {
            ws.disconnect();
            ws_started = false;
        }
        st.link = LinkState::WifiConnecting;
        begin_wifi();
        return;
    }

    if (st.link == LinkState::Discovering) poll_discovery();
    drain_ws_and_audio((audio.isPlaying() || st.remote_speaking) ? 12 : 4);
    if (st.link == LinkState::Online && (now - last_ping_ms >= PING_INTERVAL_MS)) {
        send_ping();
    }
}

bool needs_fast_fps() {
    if (st.page == ViewPage::Info) return false;
    if (st.link != LinkState::Online) return true;
    if (st.reminder_due_active || ptt_started || st.remote_speaking) return true;
    return st.host == HostState::Listening || st.host == HostState::Dictating ||
           st.host == HostState::NoteCapturing || st.host == HostState::Thinking ||
           st.host == HostState::Speaking;
}
}  // namespace

void setup() {
    Serial.begin(115200);
    auto cfg = M5.config();
    cfg.fallback_board = m5::board_t::board_M5StackCoreS3;
    M5.begin(cfg);
    turn_off_bottom3_rgb();
    M5.Display.setRotation(0);
    M5.Display.setBrightness(BRIGHT_NORMAL);
    M5.Display.fillScreen(TFT_BLACK);

    if (!ui.begin()) {
        Serial.println("[Walkie] Failed to allocate M5Canvas sprite!");
    }
    if (!audio.begin()) {
        Serial.println("[Walkie] Failed to allocate audio ring buffer!");
    }

    const int sda = M5.getPin(m5::pin_name_t::in_i2c_sda);
    const int scl = M5.getPin(m5::pin_name_t::in_i2c_scl);
    if (!M5.In_I2C.isEnabled()) {
        M5.In_I2C.begin(I2C_NUM_1, sda, scl);
    }
    st.keyboard_ready = keys.begin(&M5.In_I2C);
    Serial.printf("[Walkie] Keyboard3 Direct mode: %s\n", st.keyboard_ready ? "OK" : "NOT FOUND");

    st.state_entered_ms = millis();
    last_activity_ms = millis();
    update_telemetry();
    load_wifi_credentials();
    begin_wifi();
    delay(100);
    turn_off_bottom3_rgb();
    ui.render(st, millis());
}

void loop() {
    M5.update();

    KeyEvent ev;
    if (keys.poll(ev)) {
        handle_key_event(ev);
    }

    update_ptt();

    if (audio.pollPlayback()) {
        Serial.printf("[Walkie] Playback done: bytes=%lu underruns=%lu\n",
                      static_cast<unsigned long>(rx_audio_bytes),
                      static_cast<unsigned long>(audio.playbackUnderruns()));
        st.remote_speaking = false;
        send_audio_control("device.audio.done");
        dirty = true;
    }

    poll_imu_and_wake();
    update_network();
    update_telemetry();
    keys.syncLeds(st);
    update_power_management();

    const uint32_t now = millis();
    if (st.result_kind != ResultKind::None && now >= st.result_until_ms) {
        st.result_kind = ResultKind::None;
        st.result_until_ms = 0;
        dirty = true;
    }

    if (!screen_asleep) {
        uint32_t frame_ms = 500;
        if (audio.isPlaying() || st.remote_speaking) {
            frame_ms = 250;  // 4 FPS during audio playback so SPI never starves Wi-Fi/I2S
        } else if (needs_fast_fps()) {
            frame_ms = 50;
        }
        if (dirty || (now - last_draw_ms >= frame_ms)) {
            if (audio.isPlaying() || st.remote_speaking) {
                drain_ws_and_audio(8);
            }
            ui.render(st, now);
            last_draw_ms = now;
            dirty = false;
            if (audio.isPlaying() || st.remote_speaking) {
                drain_ws_and_audio(8);
            }
        }
    }

    if (audio.isPlaying() || st.remote_speaking) {
        yield();
    } else {
        delay(ptt_started ? 2 : 5);
    }
}
