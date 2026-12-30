# hey-note

**English** | [简体中文](README.zh-CN.md)

Lightweight macOS Apple Silicon menu bar full-duplex voice & QuickPanel assistant with local Chinese `"你好露西"` wake-word detection, ultra-fast `SenseVoice-small` STT, zero-latency local routing (apps, time, volume, dictation, Obsidian quick notes, reminders, instant sleep), `DeepSeek deepseek-flash` autonomous multi-step tool calling (with on-demand deep thinking, 3-layer evolving vocabulary & plain-text personal memory), a zero-TTS native **QuickPanel** (`⌥ K`), and `Doubao Seed-TTS 3.0` Bidirectional WebSocket streaming playback with 11 cached local voice cues.

## Architecture

![hey-note System Architecture (L0–L3 Funnel)](Docs/assets/system-architecture-light.svg)

> Interactive version (module inspector, keyboard navigation, and 6-scenario tracer): open [`Docs/architecture.html`](Docs/architecture.html) locally or host via GitHub Pages. Full architectural contract: [`Docs/ARCHITECTURE.md`](Docs/ARCHITECTURE.md).

- **Dual-modal QuickPanel (`⌥ K`, zero-TTS text mode)**: Lightweight native `NSPanel` with isolated conversation session, drag-resizable borders, native Markdown rendering, zero-clipboard Accessibility selection & active-tab context chips, `⌘M` voice dictation into the input box, `Esc` hide with focus restore, and on-demand TTS reading.
- **Wake word & one-breath command (local, ~3.3M)**: `sherpa-onnx` **WenetSpeech Zipformer KWS** (`3.3M`, tone-marked Chinese pinyin initials + finals, including Mandarin 3rd-tone sandhi `ní hǎo`) listening for `"你好露西"`, backed by Stage-2 local `SenseVoice` fallback and fast wake-probe VAD for one-breath `"你好露西 + command"` capture.
- **VAD & conservative semantic pause hold (local, ~0.6 MB)**: Dedicated `silero_vad.onnx` pipelines for normal conversation (`0.60s`), long dictation/note capture (`1.4s`, up to `45s`), direct barge-in (`0.4s`), and idle wake fallback (`0.45s`), plus conservative online pause holding so brief mid-sentence hesitations are merged instead of cut off.
- **STT & 3-layer evolving vocabulary (local, ~40–90 ms on M1)**: `SenseVoice-small int8` via `sherpa-onnx` for Chinese/English mixed speech recognition (plus optional BYO `TinyASR`), paired with a 3-layer hot-reloaded `vocabulary.json` (`sounds_like` aliases, diff learner, and voice teach/delete rules).
- **Fast local router (`<1 ms`, 0 API cost)**: Deterministic routing for app launch (`Obsidian`, `ChatGPT`, `Antigravity`), current time/date, macOS volume/mute (single `osascript`), one-shot/mode dictation (`然后发出去`), Obsidian quick notes, selection Q&A detection, instant sleep (`退出` / `退下` with false-trigger guards), and memory reset; compound multi-step requests automatically route to the planner.
- **Autonomous brain & personal memory**: Direct `DeepSeek` Chat Completions streaming API (`deepseek-flash`, thinking disabled by default for speed) driving a declarative `ToolRegistry` (16 default built-in atomic tools, up to 20 with optional integrations, up to 5-round ReAct loop, dynamic capability boundaries, `read / write / confirm` risk gate with 45s voice confirmation). Supports **on-demand deep thinking** (`认真想想` / `深度思考`), local gitignored plain-text **personal memory** (`memory.md`), `hex-config`-inspired 4-scene dictation polishing (`chat` / `notes` / `code` / `general`, ASCII CLI commands protected from trailing `。`), and session-level `untrusted_content` write-tool confirmation guard.
- **Hardware AEC & direct barge-in**: Native Swift `AVAudioEngine` (`VoiceProcessingIO`) bridge (`HeyNoteAudioBridge`) owns mic capture and TTS playback for true echo cancellation on external speakers + USB condenser mics, enabling wake-word-free barge-in with `1.2s` pre-roll, interrupted-turn `[被打断]` context preservation, audio-loop self-healing backoff, and a `3.5s` stall watchdog (graceful `sounddevice` fallback).
- **Voice output & offline fallback**: Direct `Doubao Seed-TTS 3.0` **Bidirectional WebSocket** (`wss://.../streaming-input`) pre-warmed on wake & follow-up with 6-char first-chunk flush (`24 kHz` mono `int16` PCM, fast `1.2s` fallback to warm HTTP PCM → optional local `NeuTTS` → macOS `say`), **11 locally cached PCM voice cues** (`<30 ms`, `0` token cost), and opt-in redacted per-turn performance telemetry ([`Docs/PERFORMANCE.md`](Docs/PERFORMANCE.md)).
- **Native macOS shell**: PyObjC `NSStatusBar` menu bar app (`HeyNote.app`, `LSUIElement=true`) with 8 SF Symbol states, non-activating floating capsule HUD, global hotkeys (`⌥ Space` / `⌥ D` / `⌥ K`), LaunchAgent login autostart, modifier-release-safe full-pasteboard snapshot/restore injection (`Cmd+V` + optional `Return` / `⌘+Return`), and selection reading (`AX` zero-clipboard / `Cmd+C`).

### Model Architecture (What Model Handles What)

![hey-note End-to-End Model Pipeline & Fallback Chains](Docs/assets/model-architecture-light.svg)

| Model / Component | Runtime & Footprint | Handles | Trigger / Fallback |
| :--- | :--- | :--- | :--- |
| **Apple VoiceProcessingIO** | Local system DSP · `16k/24k` · `0` token | Hardware full-duplex AEC (cancels speaker output for wake-word-free barge-in with `1.2s` pre-roll) | Always on; falls back to `SoundDeviceAudioIO` |
| **WenetSpeech 3.3M KWS** | Local `sherpa-onnx` · `36 MB` int8 · `0` token | Streaming wake word (`"你好露西"`) & hard interrupt during playback (`19 MB` GigaSpeech EN also kept) | Idle & speaking; Stage-2 `idle_vad + SenseVoice` fallback |
| **Silero VAD × 4** | Local ONNX · `632 KB` · `0` token | Speech activity detection & per-intent silence endpointing (chat / dictation / barge-in / idle fallback) | Switched automatically by state machine |
| **SenseVoice-small int8** | Local `sherpa-onnx` · `229 MB` · `40–90 ms` · `0` token | Offline ZH/EN/JA/KO/YUE mixed STT + Stage-2 wake-phrase verification (optional BYO `TinyASR`) | Runs immediately after VAD captures a segment |
| **DeepSeek (`deepseek-flash`)** | Cloud SSE API · `0.6–1.5s` first chunk | Open Q&A, up to 5-round ReAct tool calling (`16` core, up to `20` built-in + MCP), on-demand deep thinking | Only on fast-router miss or compound multi-step requests |
| **DeepSeek (Polish mode)** | Cloud API · `>= 8` chars | 4-scene filler-removal polishing (`chat` / `notes` / `code` / `general`) with `vocabulary.json` hints | Skips LLM below 8 chars (local vocab rules only) |
| **Doubao Seed-TTS 3.0** | Cloud WS/HTTP · `24 kHz` int16 PCM | Natural bilingual streaming TTS with menu-bar hot voice switching | Bidirectional WS → HTTP PCM → optional local `NeuTTS` → macOS `say` |
| **Fast Router + Vocabulary** | Deterministic rules · `<1 ms` · `0` token | Instant app/URL/folder launch, volume, time, notes, dictation, undo, sleep | Always runs before cloud LLM |
| **Local Cues & Fallback Chains** | Cached PCM · `<30 ms` / `115 ms` · `0` token | 11 pre-cached short voice cues + `115 ms` synthesized ready chime | Plays synchronously via `audio_io` |

**4-Way Silero VAD Parameters** (shared `models/silero_vad.onnx`, `632 KB`):

| Instance | Threshold | Min Silence | Duration Limit | Scenario |
| :--- | :---: | :---: | :--- | :--- |
| `vad` | `0.55` | `0.60 s` | default / `≤20 s` | Normal conversation & 8s follow-up window |
| `dictate_vad` | `0.55` | `1.40 s` | default / `≤45 s` | Voice dictation (`⌥ D`) & Obsidian long notes |
| `barge_vad` | `0.65` | `0.40 s` | `≥0.20 s` (`RMS ≥0.012`) | Direct barge-in after `0.35s` of playback (`1.2s` pre-roll) |
| `idle_vad` | `0.50` | `0.45 s` | `≥0.20 s` / `≤3.5 s` | Stage-2 idle Chinese wake-word fallback |

## Repository Structure

```text
hey-note/
├── .env.example            # Environment variable template (placeholders only)
├── .gitignore              # Excludes .env, memory.md, vocabulary.json, custom_tools.json, models/, assets/voice_cache/, HeyNote.app/
├── AGENTS.md               # Concise project-level rules for AGY / Codex / Pi handoff
├── commands.example.yaml   # Example zero-latency local command table (apps/urls/folders/actions)
├── custom_tools.example.json # Example local CLI tools (shell=False) & stdio MCP servers
├── memory.example.md       # Generic template for local plain-text personal memory
├── vocabulary.example.json # Hex v6-compatible vocabulary template
├── LICENSE                 # PolyForm Noncommercial License 1.0.0 (commercial license required)
├── pyproject.toml          # Project dependencies and CLI entry points
├── uv.lock                 # Locked dependency graph
├── README.md
├── README.zh-CN.md         # Chinese README
├── Docs/
│   ├── ARCHITECTURE.md     # Single Source of Truth & cross-platform OS adapter contracts
│   ├── SETUP.md            # Human & AI-agent setup guide (API keys, TTS/STT switching, permissions)
│   ├── PERFORMANCE.md      # Opt-in redacted per-turn performance telemetry guide
│   ├── architecture.html   # Self-contained interactive architecture & model tracer (offline / GitHub Pages)
│   ├── assets/             # Light/dark SVG architecture diagrams for README
│   ├── ROADMAP.md          # v0.3 baseline & phased development roadmap
│   └── knowledge/          # Retrospective & reusable agent-blueprint skill docs
├── hardware/
│   └── cores3-walkie/      # Optional ESP32-S3 walkie handset firmware (PlatformIO)
├── scripts/
│   ├── audio_bridge.swift  # Native Swift AVAudioEngine VoiceProcessingIO AEC bridge
│   ├── authorize_light.py  # Optional Home Assistant OAuth -> macOS Keychain pairing helper
│   ├── build_app.py        # Builds ad-hoc signed HeyNote.app & HeyNoteAudioBridge
│   ├── download_models.py  # Downloads WenetSpeech KWS, VAD, SenseVoice & builds keywords
│   ├── eval_user_agent.py  # 18-scenario live end-to-end User-Agent evaluation suite
│   ├── generate_voice_cues.py # Pre-generates 11 local Xiaohe 3.0 PCM voice cues
│   ├── self_test.py        # Offline verification (use --strict when models/cues/AEC bridge are installed)
│   ├── test_*.py           # Targeted unit tests (dual-modal, P0/P1, vocab, TinyASR, NeuTTS, walkie)
│   └── replay_*.py         # Offline replay suites (turns, pauses, barge-in, performance)
└── src/hey_note/
    ├── agent.py / llm.py / tools.py / extensions.py / mcp_client.py
    ├── app.py / interaction.py / turn_playback.py / turn_pause.py / semantic_pause.py
    ├── quick_panel.py / markdown_render.py / menubar.py / hud.py / hotkeys.py / autostart.py
    ├── audio_bridge.py / input_injector.py / wake_vad.py / stt.py / tts.py / voice_cues.py / sounds.py
    ├── router.py / commands.py / reminders.py / obsidian_note.py / polish.py / vocab_learner.py
    └── config.py / memory.py / system_tools.py / performance.py / device_gateway.py / home_assistant.py / web_tools.py
```

## Quickstart (macOS Apple Silicon)

> **First-time setup or using an AI Agent?** See [`Docs/SETUP.md`](Docs/SETUP.md) for prerequisites, API key sources & fallbacks, TTS/STT switching (`Doubao` / `NeuTTS` / `macOS say`, `SenseVoice` / `TinyASR`), and macOS permission steps. You can also ask your coding agent: *"Read `Docs/SETUP.md` and help me install and configure `hey-note` on this Mac."*

1. **Install dependencies**:
   ```zsh
   uv sync
   ```
2. **Download local Sherpa-ONNX models** (stored in ignored `models/`):
   ```zsh
   uv run python scripts/download_models.py
   ```
3. **Configure API keys & optional files**:
   ```zsh
   cp .env.example .env && chmod 600 .env
   ```
   Fill in `DOUBAO_SPEECH_API_KEY` (Volcengine Doubao Voice) and `DEEPSEEK_API_KEY` (DeepSeek official API) in `.env`. Never commit `.env`.
   Optional settings:
   - `DICTATION_POLISH_ENABLED` (`true` by default) and `DICTATION_POLISH_MIN_CHARS` (`8` by default)
   - `VOCABULARY_PATH` (optional path to Hex v6 `vocabulary.json`; defaults to local `vocabulary.json` → `vocabulary.example.json`)
   - `MEMORY_PATH` (optional path to personal `memory.md`; defaults to local `memory.md`, max `1200` chars; see `memory.example.md`)
   - `OBSIDIAN_INBOX_PATH` (optional Obsidian Markdown path supporting `{date}` for daily notes; defaults to `~/Documents/HeyNote-Inbox.md`)
   - `OBSIDIAN_QUICK_NOTE_POLISH` (`true` by default) and `OBSIDIAN_NOTE_FORMAT` (`bullet` or `heading`)
   - `VAD_MIN_SILENCE_SEC` (`0.60` by default for normal conversation; dictation/note capture stays `1.4s`)
   - `ENABLE_BILINGUAL_WAKE_FALLBACK` (`true` by default: WenetSpeech KWS + local SenseVoice fallback)
   - `CUSTOM_TOOLS_PATH` (optional path to `custom_tools.json` for local `shell=False` tools and stdio MCP servers such as Agent Web Reader `awr`; see `custom_tools.example.json`)
   - `PANEL_HOTKEY` (optional QuickPanel summon shortcut, default `option+k`; keeps `⌥ Space` and `⌥ D` unchanged)
   - `W2K_OUTPUT_DIR` (optional Web2Knowledge full-webpage archive directory; required for `archive_webpage`)
   - `AWR_CLI_PATH` / `W2K_CLI_PATH` / `WEB_PROXY_URL` (optional overrides; auto-detects sibling `agent-web-reader` repo and macOS `scutil --proxy` when omitted)
4. **Pre-generate local voice cues** (optional, requires `DOUBAO_SPEECH_API_KEY`):
   ```zsh
   uv run python scripts/generate_voice_cues.py
   ```
5. **Run verification suites**:
   ```zsh
   uv run python scripts/self_test.py
   uv run python scripts/self_test.py --strict
   uv run python scripts/eval_user_agent.py
   ```
   By default `self_test.py` skips checks that depend on optional/unbuilt local assets (`models/`, `assets/voice_cache/`, `HeyNoteAudioBridge`); pass `--strict` once local setup is complete. Targeted offline suites live in `scripts/test_*.py` and `scripts/replay_*.py`.
6. **Run from terminal** or **build and launch the menu bar app**:
   ```zsh
   uv run hey-note
   ```
   ```zsh
   uv run python scripts/build_app.py && open HeyNote.app
   ```
   > Only run `scripts/build_app.py` when Swift sources change; re-signing invalidates macOS Accessibility & Global Hotkey permissions. Logs write to `~/Library/Logs/hey-note.log`.

## Voice Commands

| Command | Action |
| :--- | :--- |
| `你好露西` | Local WenetSpeech wake word → cached `「我在，你说。」` (`<30 ms`, `0` token) |
| `打开 Obsidian / ChatGPT / Antigravity` | Launch or focus app locally (`0` API cost) and keep an `8s` follow-up window |
| `现在几点了` / `今天几月几号` | Instant local time/date reply via pre-warmed WS (`0` LLM cost) |
| `5分钟后提醒我喝茶` / `下午五点提醒我开会` / `我还有什么提醒` | Local persistent voice reminder (`reminders.json`, spoken when idle + HUD toast, cancel via voice or menu bar) |
| `把音量调到 40` / `音量调大` / `静音` / `取消静音` | Single-`osascript` volume control (`0` LLM cost) |
| `认真想想……` / `深度思考……` | Single-turn on-demand DeepSeek thinking mode + cached transition cue |
| `ubiquitous 怎么读` | Concise spoken explanation + bilingual pronunciation via DeepSeek & Doubao 3.0 |
| `帮我输入 明天三点开会，然后发出去` | Polish (if `>= 8` chars & enabled), paste preserving clipboard, and press Send |
| `帮我在终端中输入……` | Pastes verbatim polished text with `send=False` (never auto-executes unless send is explicitly requested) |
| `语音输入` / `帮我输一段文字` | Enter dedicated long-dictation mode (`1.4s` pause, up to `45s`) |
| `我选中的这个词怎么读` / `翻译选中的内容` | Copy selection via `Cmd+C` (restoring full clipboard) and answer with DeepSeek |
| `速记 明天记得买咖啡豆` / `记一条笔记 ...` | Write directly to Obsidian Markdown inbox/daily note |
| `记笔记` / `请帮我记录一条笔记` | Enter long quick-note capture mode (`1.4s` pause, up to `45s`) |
| `翻一下最近关于某主题的笔记` | Search recent 1–30 days of Obsidian notes via `search_recent_notes` |
| `把我选中的英文翻译成中文，记进今天笔记，再打开 Obsidian` | Multi-step autonomous ReAct tool chain with cached `「好，我看一下。」` cue |
| `发送` / `帮我发出去` | Press `Return` (or `⌘+Return` if toggled in menu bar) |
| `撤回` / `撤销` / `撤回重说` | Guarded single-shot `⌘Z` undo for the last unsent voice input (25s window, same non-terminal frontmost app); `撤回重说` immediately re-enters dictation mode |
| `退出` / `退出输入` / `退出记录` / `退下` | Return quietly to idle standby (`0` API cost, resets KWS/VAD buffers) |
| `清空记忆` | Reset rolling conversation history |
| `⌥ Space` (global hotkey) | Wake/listen, interrupt current reply, or cancel active listening |
| `⌥ D` (global hotkey) | Start long voice dictation into the focused input immediately |
| `⌥ K` (global hotkey, `PANEL_HOTKEY`) | Summon/hide the lightweight native QuickPanel text window (zero-TTS text mode, AX selection & active-tab context chips, `Esc` hides & restores focus, `⌘M` voice input, `⌘.` cancel, `⌘S` save note, `⌘⇧C` copy, `⌘N` new session, on-demand TTS) |

Menu bar actions include **显示悬浮小胶囊**, **免唤醒直插话（硬件 AEC）**, **语音输入自动润色（DeepSeek）**, **开麦提示音**, **切换音色**, **语音速记到 Obsidian**, **打开速记文件**, **编辑指令表（commands.yaml）**, **编辑个人记忆（memory.md）**, **重载配置（指令表 / 工具 / 记忆）**, and **开机自动启动** (macOS LaunchAgent).

## Extensions, Command Table & MCP

Copy `commands.example.yaml` to `commands.yaml` (gitignored) to customize zero-latency local routing without touching Python:
- **Apps** (`apps`): extra spoken aliases or new macOS app names (automatically synced to the menu bar quick-open submenu and the `open_app` tool whitelist).
- **URLs** (`urls`): validated `http`/`https` shortcuts (e.g. `打开 GitHub`).
- **Folders** (`folders`): local Finder shortcuts with `~` expansion (e.g. `打开下载目录`).
- **Safe system actions** (`actions`): whitelisted actions only (`lock_screen`, `open_settings`, `sleep_display`, `volume_up/down/mute/unmute`; no arbitrary shell).

Copy `custom_tools.example.json` to `custom_tools.json` (gitignored) to add:
- **Local CLI tools** (`tools` array, `shell=False`, `{param}` substitution, `read / write / confirm` risk level).
- **Stdio MCP servers** (`mcp_servers` array, pure stdlib JSON-RPC 2.0 client, `allow_tools` whitelist, `read_only_tools`, and `default_risk_level: "confirm"`).

Tools marked `risk_level: "confirm"` pause and require explicit voice confirmation (`"确认"` / `"取消"`, 45s TTL) before running. Use **重载配置（指令表 / 工具 / 记忆）** in the menu bar to hot-reload `commands.yaml`, tools, and `memory.md` without restarting.

## Optional & Experimental Integrations

All integrations below are **disabled by default** and are not required for the core macOS desktop voice + QuickPanel experience:

- **Local pluggable STT (`TinyASR`) & local TTS (`NeuTTS Mini 1`)**: Opt in via `.env` (`STT_PROVIDER=tinyasr`, `TTS_PROVIDER=neutts`). `TinyASR` binaries and models (`libtinyasr.dylib`, `.tzf`, `silero_vad.onnx`) are **user-supplied and not bundled** in this repository (upstream `TinyASR` is `GPL-3.0-or-later`); `NeuTTS` model weights and optional `.mtv` cloned voices are likewise user-supplied.
- **Home Assistant single-light control**: Optional local `127.0.0.1:8123` OAuth + macOS Keychain integration configured via `HA_LIGHT_ENTITY_ID` and `scripts/authorize_light.py`. Remains disabled when `HA_LIGHT_ENTITY_ID` is empty.
- **Handheld hardware gateway (`hardware/cores3-walkie` & PaperColor offline WAV sync)**: Optional LAN `UDP 4215` discovery / `WS 8790` HMAC-authenticated bridge (`device_gateway.py`) for an ESP32-S3 walkie handset and offline e-ink WAV upload + daily digest sync. Copy `hardware/cores3-walkie/include/device_config.example.h` to `device_config.h` (gitignored) before flashing.
- **Web reading & archiving (`AWR` MCP & `W2K` CLI)**: Optional integration with external `agent-web-reader` tools (`AWR_CLI_PATH`, `W2K_CLI_PATH`, `W2K_OUTPUT_DIR`). Disabled unless configured or present locally; web results are tagged `untrusted_content: true` and trigger a session-level write-tool confirmation guard.

## Documentation & Roadmap

- [Docs/SETUP.md](Docs/SETUP.md) — First-time setup guide for humans & AI agents (API keys, TTS/STT switching, macOS permissions).
- [Docs/architecture.html](Docs/architecture.html) — Self-contained interactive system architecture & model pipeline viewer (open locally or host via GitHub Pages).
- [Docs/ARCHITECTURE.md](Docs/ARCHITECTURE.md) — Architecture SSOT, 4-stage funnel, 7-state machine, OS adapter contracts (macOS / Linux target), and 11 battle-tested invariants.
- [Docs/PERFORMANCE.md](Docs/PERFORMANCE.md) — Opt-in redacted per-turn performance telemetry guide.
- [Docs/knowledge/README.md](Docs/knowledge/README.md) — Retrospective guide (`building-hey-note.md`) and reusable Agent blueprint (`agent-blueprint/SKILL.md`).
- [Docs/ROADMAP.md](Docs/ROADMAP.md) — `v0.3` baseline, ecosystem extensions, and stability backlog.

## License & Commercial Use

Copyright © 2026 leoyang1984. All rights reserved.

This project is released under the [PolyForm Noncommercial License 1.0.0](LICENSE):

- **Personal & noncommercial use**: Free for personal study, experimentation, hobby projects, and noncommercial organizations.
- **Commercial use**: **Prohibited** without a separate written commercial license.

For commercial licensing or enterprise inquiries, please open an issue at [GitHub Issues](https://github.com/leoyang1984/hey-note/issues) or reach out via [GitHub (@leoyang1984)](https://github.com/leoyang1984).
