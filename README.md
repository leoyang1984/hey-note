# hey-note

Lightweight macOS menu bar voice assistant with local `"hey note"` wake word detection, ultra-fast `SenseVoice-small` STT, zero-latency local app launching and voice dictation/send, `DeepSeek deepseek-flash` non-thinking brain, and `Doubao Seed-TTS 3.0` native 24kHz PCM streaming playback.

## Architecture

- **Wake word (local, ~30 MB RAM)**: `sherpa-onnx` GigaSpeech Zipformer KWS (`3.3M`) listening for `"hey note"`.
- **VAD (local, ~0.6 MB)**: `silero_vad.onnx` with separate silence thresholds for commands (`0.85s`) and long dictation (`1.4s`, up to `45s`).
- **STT (local, ~40–55 ms on M1)**: `SenseVoice-small int8` via `sherpa-onnx` for Chinese/English mixed speech recognition.
- **Fast local router**: Instant zero-cost routing for opening apps (`Obsidian`, `ChatGPT`, `Antigravity`), dictation/send, Obsidian quick notes, selection Q&A detection, sleep, and memory reset, plus phonetic fuzzy matching and LLM `[[OPEN:...]]` fallback tags.
- **Brain & dictation polish**: Direct `DeepSeek` Chat Completions streaming API (`deepseek-flash` with `thinking: {"type": "disabled"}`) and truncated-turn memory when interrupted, plus scene-aware dictation polishing (`chat` / `notes` / `code` / `general`, `<8` char fast-path, anti-vocabulary-over-triggering) inspired by `hex-config` and compatible with Hex v6 `vocabulary.json`.
- **Hardware AEC & direct barge-in**: Native Swift `AVAudioEngine` (`VoiceProcessingIO`) bridge (`HeyNoteAudioBridge`) owns both mic capture and TTS playback for true echo cancellation on external speakers + USB condenser mics, enabling wake-word-free barge-in with an `0.8s` pre-roll buffer (graceful `sounddevice` fallback).
- **Voice output**: Direct `Doubao Seed-TTS 3.0` **Bidirectional WebSocket** (`wss://.../streaming-input`) opened in parallel with DeepSeek for incremental word-safe text-to-audio streaming (`24 kHz` mono `int16` PCM), with smooth `25–30 ms` fade-out interruption and automatic HTTP PCM → macOS `say` fallback.
- **Native macOS shell**: PyObjC `NSStatusBar` menu bar app (`HeyNote.app`, `LSUIElement=true`) with SF Symbol state indicators, non-activating floating capsule HUD, global hotkeys (`⌥ Space` / `⌥ D`), LaunchAgent login autostart toggle, full-pasteboard snapshot/restore text injection (`Cmd+V` + optional `Return` / `⌘+Return`), and selection reading (`Cmd+C`).

## Repository Structure

```text
hey-note/
├── .env.example          # Environment variable template (placeholders only)
├── .gitignore            # Excludes .env, vocabulary.json, models/, .venv/, HeyNote.app/
├── vocabulary.example.json # Hex v6-compatible vocabulary template
├── pyproject.toml        # Project dependencies and CLI entry points
├── uv.lock               # Locked dependency graph
├── README.md
├── Docs/
│   └── ROADMAP.md        # Phased development plan and acceptance checklist
├── scripts/
│   ├── audio_bridge.swift# Native Swift AVAudioEngine VoiceProcessingIO AEC bridge
│   ├── build_app.py      # Builds signed HeyNote.app & HeyNoteAudioBridge
│   ├── download_models.py# Downloads Sherpa-ONNX KWS, VAD, SenseVoice models
│   ├── self_test.py      # Offline verification (router, SF Symbols, KWS, VAD, STT)
│   └── test_tts.py       # Standalone Doubao Seed-TTS 3.0 smoke test
└── src/hey_note/
    ├── __init__.py
    ├── app.py            # State machine daemon & public UI controls
    ├── audio_bridge.py   # Hardware AEC subprocess wrapper + sounddevice fallback
    ├── autostart.py      # macOS LaunchAgent login-autostart toggle
    ├── config.py         # .env loader, Settings, and spoken app aliases
    ├── hotkeys.py        # Global hotkeys via Quartz CGEventTap (⌥ Space / ⌥ D)
    ├── hud.py            # Non-activating floating capsule HUD (NSPanel)
    ├── input_injector.py # Accessibility text injection, selection read & send-key helper
    ├── llm.py            # Streaming DeepSeek client, clause splitting & stateless polish
    ├── menubar.py        # Native macOS menu bar controller (PyObjC)
    ├── obsidian_note.py  # Timestamped Markdown quick-note writer (inbox or {date} daily)
    ├── polish.py         # Hex-compatible vocabulary store & 4-scene dictation polisher
    ├── router.py         # Deterministic + fuzzy local intent router
    ├── sounds.py         # Subtle non-blocking macOS system sound cues
    ├── stt.py            # Local SenseVoice-small STT wrapper
    ├── tts.py            # Streaming Doubao PCM TTS + prefetch queue
    └── wake_vad.py       # Sherpa-ONNX KWS & Silero VAD wrappers
```

## Quickstart (macOS Apple Silicon)

1. **Install dependencies**:
   ```zsh
   uv sync
   ```
2. **Download local Sherpa-ONNX models** (`~173 MB` total, stored in ignored `models/`):
   ```zsh
   uv run python scripts/download_models.py
   ```
3. **Configure API keys**:
   ```zsh
   cp .env.example .env && chmod 600 .env
   ```
   Fill in `DOUBAO_SPEECH_API_KEY` (Volcengine Doubao Voice) and `DEEPSEEK_API_KEY` (DeepSeek official API) in `.env`. Never commit `.env`.
   Optional Phase 2 settings:
   - `DICTATION_POLISH_ENABLED` (`true` by default) and `DICTATION_POLISH_MIN_CHARS` (`8` by default)
   - `VOCABULARY_PATH` (optional path to a Hex v6 `vocabulary.json`; defaults to local `vocabulary.json` → `vocabulary.example.json`)
   - `OBSIDIAN_INBOX_PATH` (optional path to an Obsidian Markdown file, supporting `{date}` for daily notes; defaults safely to `~/Documents/HeyNote-Inbox.md`)
   - `OBSIDIAN_QUICK_NOTE_POLISH` (`true` by default) and `OBSIDIAN_NOTE_FORMAT` (`bullet` or `heading`)
   - `ENABLE_BILINGUAL_WAKE_FALLBACK` (`true` by default: 5-variant KWS + local bilingual SenseVoice wake fallback)
   - `CUSTOM_TOOLS_PATH` (optional path to `custom_tools.json` for local `shell=False` tools and stdio MCP servers; see `custom_tools.example.json`)
4. **Run offline self-test** (zero API cost):
   ```zsh
   uv run python scripts/self_test.py
   ```
5. **Run from terminal** or **build and launch the menu bar app**:
   ```zsh
   uv run hey-note
   ```
   ```zsh
   uv run python scripts/build_app.py && open HeyNote.app
   ```
   On first launch, grant **Microphone** permission and enable **Accessibility** permission in System Settings (accessible directly from the menu bar icon) for voice input and send. Logs are written to `~/Library/Logs/hey-note.log`.

## Voice Commands

| Command | Action |
| :--- | :--- |
| `hey note` → `打开 Obsidian / ChatGPT / Antigravity` | Launch or focus app locally (`0` API cost) and keep an `8s` follow-up window |
| `hey note` → `ubiquitous 怎么读` | Concise spoken explanation + bilingual pronunciation via DeepSeek & Doubao 3.0 |
| `hey note` → `帮我输入 明天三点开会 并发送` | Polish (if `>= 8` chars & enabled), paste preserving clipboard, and press Send |
| `hey note` → `语音输入` | Enter dedicated long-dictation mode (`1.4s` pause, up to `45s`) |
| `hey note` → `我选中的这个词怎么读` / `解释一下我选中的` | Copy selection via `Cmd+C` (restoring full clipboard) and answer with DeepSeek |
| `hey note` → `速记 明天记得买咖啡豆` / `记一条笔记 ...` | Append `- HH:MM ...` directly to Obsidian Markdown inbox (`0` API cost) |
| `hey note` → `速记` / `记笔记` | Enter long quick-note capture mode (`1.4s` pause, up to `45s`) |
| `hey note` → `发送` / `点击发送` | Press `Return` (or `⌘+Return` if toggled in menu bar) |
| `hey note` → `清空记忆` | Reset rolling conversation history |
| `hey note` → `没事了` / `退下` | Return quietly to idle standby |
| `⌥ Space` (global hotkey) | Wake/listen, interrupt current reply, or cancel active listening |
| `⌥ D` (global hotkey) | Start long voice dictation into the focused input immediately |

Menu bar toggles also include **显示悬浮小胶囊** (floating capsule HUD), **免唤醒直插话（硬件 AEC）**, **语音输入自动润色（DeepSeek）**, **语音速记到 Obsidian**, **打开速记文件**, **重载工具配置（custom_tools.json）**, and **开机自动启动** (macOS LaunchAgent with external-drive mount wait).

## Extensions & MCP (Step 3)

Copy `custom_tools.example.json` to `custom_tools.json` (gitignored) to add:
- **Local CLI tools** (`tools` array, `shell=False`, `{param}` substitution, `read / write / confirm` risk level).
- **Stdio MCP servers** (`mcp_servers` array, pure stdlib JSON-RPC 2.0 client, `allow_tools` whitelist, `read_only_tools`, and `default_risk_level: "confirm"`).

Tools marked `risk_level: "confirm"` are enforced by the runtime gate: Hey Note pauses and asks for explicit voice confirmation (`"确认"` / `"取消"`) before running. Use **重载工具配置（custom_tools.json）** in the menu bar to hot-reload without restarting.

## Roadmap

See [Docs/ROADMAP.md](Docs/ROADMAP.md) for the phased feature and latency improvement plan.
