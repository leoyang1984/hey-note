# OS Adapter Contracts & Porting Reference

Thin platform abstraction separating ~80% reusable core from ~20% OS-specific code.
Always verify behavior on the target OS; Linux / Omarchy entries below are **target mappings** (not yet implemented in this repo).

---

## 1. `AudioBridge` (Full-Duplex Hardware AEC Subprocess)

### 5-Byte Little-Endian Binary Framing (`struct.Struct("<BI")`)

Header layout: `[type: uint8, length: uint32 LE]` followed by `length` raw payload bytes.

| Direction | Type | Name | Payload | Semantics |
| :--- | :--- | :--- | :--- | :--- |
| Bridge → Core | `0x52` `'R'` | Ready | empty (`0`) | Audio engine + AEC initialized |
| Bridge → Core | `0x4D` `'M'` | Mic frame | `1600 × Float32 LE` @ `16 kHz` mono (`6400` B) | `100 ms` AEC-cleaned mic chunk |
| Bridge → Core | `0x44` `'D'` | Done | empty (`0`) | All scheduled TTS buffers drained OR stopped |
| Bridge → Core | `0x4C` `'L'` | Log | UTF-8 bytes | Diagnostic log line (e.g. `aec_enabled=true`, `config_changed_restarting`) |
| Core → Bridge | `0x50` `'P'` | Play PCM | `Int16 LE` @ `24 kHz` mono | Schedule TTS or chime PCM for playback |
| Core → Bridge | `0x45` `'E'` | End of turn | empty (`0`) | Emit `'D'` once scheduled buffers finish |
| Core → Bridge | `0x53` `'S'` | Stop now | empty (`0`) | `25 ms` fade-out, stop playback, flush, emit `'D'` |
| Core → Bridge | `0x51` `'Q'` | Quit | empty (`0`) | Release hardware cleanly and exit |

### Required Lifecycle & Safety Semantics

- **Watchdog**: `is_stalled(max_idle_sec=3.5)` detects missing frames or exited child; `start()` waits for `'R'` (`3.5 s`) AND first `'M'` frame (`3.5 s` to absorb startup reconfig).
- **In-process reconfig recovery** (macOS `VoiceProcessingIO`):
  - On `.AVAudioEngineConfigurationChange`, coalesce bursts on a serial queue with `0.15 s` debounce.
  - Protect `engine` / `player` / tap lifecycle with `engineLock` (never hold lock during `sleep` or stdout writes).
  - Allocate a fresh `AVAudioConverter` and mic accumulator per tap installation.
  - Reset playback counter and emit `'D'` if `endOfTurn` was pending so the Core never hangs.
  - Circuit breaker: exit cleanly if `> 6` restarts occur within `15 s`.
- **Fallback**: If hardware AEC cannot start after 2 attempts, fall back cleanly to standard mic/speaker IO (disabling wake-word-free barge-in).
- **macOS binary resolution**: Prefer `bin/HeyNoteAudioBridge` over the copy inside `HeyNote.app/Contents/MacOS/` when `bin/` has a newer `st_mtime`, preserving `.app` signing and TCC permissions.

---

## 2. `InputInjector` (Clipboard-Preserving Injection, Selection & Undo)

Required methods:

- `is_accessibility_trusted() -> bool`
- `paste_text_and_maybe_send(text, send=False, use_cmd_enter=False) -> (ok, reason)`
  - Snapshot ALL pasteboard/clipboard representations → write text → short settle (`40 ms`) → synthetic paste → settle (`200 ms`) → optional Return / `⌘+Return` → settle (`300 ms`) → restore snapshot.
- `press_send_key(use_cmd_enter=False) -> (ok, reason)`
- `press_undo_key() -> (ok, reason)` (single `⌘Z` / `Ctrl+Z`)
- `read_selected_text(timeout_sec=0.25) -> (text, reason)` (snapshot clipboard → send copy → poll change count → restore snapshot)
- `is_terminal_app(app_name: str) -> bool` (matches `Terminal`, `终端`, `iTerm2`, `Ghostty`, `Warp`, `Alacritty`, `kitty`, `WezTerm`, etc.)
- `LastInjectionTracker` (`undo_window_sec=25.0`):
  - Stores `(app_name, timestamp, sent, raw_text, final_text)`.
  - `check_undo(current_app)` gates: not expired, `sent=False`, neither prev nor current app is a terminal, and `current_app` matches `app_name` (case-insensitive when both non-empty).
  - `consume_undo()` clears the record **only after** `press_undo_key()` returns `ok=True`.
- **Modifier safety**: Before posting any synthetic key combo, poll HID modifier flags (up to `250 ms`) until physical `Option / Cmd / Ctrl / Shift` are released.

---

## 3. `HotkeyManager` & `DesktopShell`

- **`HotkeyManager`**: Register `wake_toggle` (`⌥ Space`) and `dictate` (`⌥ D`); **swallow** matched key events so spaces or `d` never leak into focused inputs. Support lazy retry timer if permission is granted after launch.
- **`DesktopShell`**:
  - 7-state tray icon (`IDLE`, `LISTENING`, `DICTATING`, `NOTE_CAPTURING`, `THINKING`, `SPEAKING`, `MUTED`).
  - Non-activating floating capsule HUD (`canBecomeKeyWindow = false`, `canBecomeMainWindow = false`) showing transient state subtitles and completion toasts.
  - Menu actions: toggles (mute, HUD, AEC barge-in, polish, ready chime, autostart), `快捷打开` (rebuilt dynamically from `CommandTable.apps`), edit `commands.yaml` / `memory.md`, single hot-reload entry.
  - Frontmost app name query (drives 4-scene dictation polish, undo window matching, and terminal detection).

---

## 4. Platform Mapping Table

| Capability | macOS (verified in `hey-note`) | Linux / Omarchy (target mapping) |
| :--- | :--- | :--- |
| Hardware AEC bridge | Swift `AVAudioEngine` + `VoiceProcessingIO` (`bin/HeyNoteAudioBridge`) | PipeWire `filter-chain` / `echo-cancel` (WebRTC AEC) subprocess emitting same `<BI` frames |
| Clipboard snapshot/restore | `AppKit.NSPasteboard` (all item types) | `wl-paste` / `wl-copy` (Wayland; preserve MIME types) |
| Synthetic key injection | `Quartz.CGEvent` (`⌘V`, `⌘C`, `⌘Z`, `Return`, `⌘+Return`) | `wtype` or `ydotool` (`uinput`) with modifier-release wait |
| Active app / terminal check | `NSWorkspace.sharedWorkspace().frontmostApplication().localizedName()` | `hyprctl activewindow -j` (`class` / `title`) |
| Swallowing global hotkeys | `CGEventTap` (Accessibility permission) | Hyprland `bind` forwarding commands over Unix socket IPC |
| Tray shell & autostart | Swift `dlopen(libpython)` `.app` + `NSStatusBar` + `LaunchAgent` | StatusNotifierItem (Waybar tray) + `systemd --user` service |
| Non-activating HUD | `NSPanel` (`canBecomeKey/Main = false`) | `wlr-layer-shell` overlay (GTK4 / Slint / Quickshell) |
| Safe system actions | `open`, `osascript` (volume / `⌃⌘Q` lock), `pmset displaysleepnow` | `xdg-open`, `wpctl` (volume), `hyprlock`, `hyprctl dispatch dpms off` |
| Final offline TTS fallback | macOS `say` | `espeak-ng` or `piper` |
