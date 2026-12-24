# hey-note

Lightweight macOS menu bar voice assistant with local `"hey note"` wake word detection, ultra-fast `SenseVoice-small` STT, zero-latency local app launching and voice dictation/send, `DeepSeek deepseek-flash` non-thinking brain, and `Doubao Seed-TTS 3.0` native 24kHz PCM streaming playback.

## Architecture

- **Wake word (local, ~30 MB RAM)**: `sherpa-onnx` GigaSpeech Zipformer KWS (`3.3M`) listening for `"hey note"`.
- **VAD (local, ~0.6 MB)**: `silero_vad.onnx` with separate silence thresholds for commands (`0.85s`) and long dictation (`1.4s`, up to `45s`).
- **STT (local, ~40–55 ms on M1)**: `SenseVoice-small int8` via `sherpa-onnx` for Chinese/English mixed speech recognition.
- **Fast local router**: Instant zero-cost routing for opening apps (`Obsidian`, `ChatGPT`, `Antigravity`), dictation/send, sleep, and memory reset, plus phonetic fuzzy matching and LLM `[[OPEN:...]]` fallback tags.
- **Brain**: Direct `DeepSeek` Chat Completions streaming API (`deepseek-flash` with `thinking: {"type": "disabled"}`) and truncated-turn memory when interrupted.
- **Hardware AEC & direct barge-in**: Native Swift `AVAudioEngine` (`VoiceProcessingIO`) bridge (`HeyNoteAudioBridge`) owns both mic capture and TTS playback for true echo cancellation on external speakers + USB condenser mics, enabling wake-word-free barge-in with an `0.8s` pre-roll buffer (graceful `sounddevice` fallback).
- **Voice output**: Direct `Doubao Seed-TTS 3.0` **Bidirectional WebSocket** (`wss://.../streaming-input`) opened in parallel with DeepSeek for incremental word-safe text-to-audio streaming (`24 kHz` mono `int16` PCM), with smooth `25–30 ms` fade-out interruption and automatic HTTP PCM → macOS `say` fallback.
- **Native macOS shell**: PyObjC `NSStatusBar` menu bar app (`HeyNote.app`, `LSUIElement=true`) with SF Symbol state indicators, non-activating floating capsule HUD, global hotkeys (`⌥ Space` / `⌥ D`), LaunchAgent login autostart toggle, and Accessibility clipboard-preserving text injection (`Cmd+V` + optional `Return` / `⌘+Return`, restoring previous clipboard contents).

## Repository Structure

```text
hey-note/
├── .env.example          # Environment variable template (placeholders only)
├── .gitignore            # Excludes .env, models/, .venv/, HeyNote.app/, temp audio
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
    ├── input_injector.py # Accessibility text injection & send-key helper
    ├── llm.py            # Streaming DeepSeek client with clause splitting
    ├── menubar.py        # Native macOS menu bar controller (PyObjC)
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
| `hey note` → `帮我输入 明天三点开会 并发送` | Paste into focused field (preserving clipboard) and press Send |
| `hey note` → `语音输入` | Enter dedicated long-dictation mode (`1.4s` pause, up to `45s`) |
| `hey note` → `发送` / `点击发送` | Press `Return` (or `⌘+Return` if toggled in menu bar) |
| `hey note` → `清空记忆` | Reset rolling conversation history |
| `hey note` → `没事了` / `退下` | Return quietly to idle standby |
| `⌥ Space` (global hotkey) | Wake/listen, interrupt current reply, or cancel active listening |
| `⌥ D` (global hotkey) | Start long voice dictation into the focused input immediately |

Menu bar toggles also include **显示悬浮小胶囊** (floating capsule HUD) and **开机自动启动** (macOS LaunchAgent with external-drive mount wait).

## Roadmap

See [Docs/ROADMAP.md](Docs/ROADMAP.md) for the phased feature and latency improvement plan.
