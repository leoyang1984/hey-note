#pragma once

// Copy to include/device_config.h (gitignored).
// Leave Wi-Fi strings empty to reuse credentials already saved in CoreS3 NVS
// ("walkie" namespace, falling back to legacy "codex-terminal" namespace).
#define WALKIE_WIFI_SSID ""
#define WALKIE_WIFI_PASSWORD ""

// Must match .walkie_token on the Mac running hey-note.
#define WALKIE_PAIRING_TOKEN "REPLACE_WITH_LOCAL_WALKIE_TOKEN"

// Discovery & WebSocket ports (must match WALKIE_UDP_PORT / WALKIE_WS_PORT)
#define WALKIE_DISCOVERY_PORT 4215
#define WALKIE_WS_PORT 8790
