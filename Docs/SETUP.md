# Hey Note Setup Guide (Humans & AI Agents) / 安装与配置指南

This guide covers first-time setup, API key configuration, TTS/STT model switching, personal workflow files, and macOS permissions. It is designed both for first-time human users and for AI coding agents (Claude Code, Cursor, Codex, Antigravity) helping a user set up `hey-note`.

本文档面向首次安装的用户，也面向协助用户配置环境的 AI Coding Agent，覆盖依赖准备、API Key、TTS/STT 切换、个人配置与 macOS 权限引导。

---

## 1. AI Agent Assisted Setup Protocol / 给 AI Agent 的配置协约

If you want an AI Agent to configure this repository for you, paste this prompt:

> Read `Docs/SETUP.md` and help me install and configure `hey-note` on this Mac. Check my environment first, ask me before editing `.env` to choose my LLM/TTS/STT/Obsidian options, never print or commit API keys, and verify the installation.

Rules for AI Agents executing setup:

1. **Check environment first (read-only)**: inspect `uname -m`, `uv --version`, `swiftc --version`, and `ffmpeg -version`. Report anything missing before installing.
2. **Ask the user before modifying `.env`**: confirm their choices for:
   - LLM key (`DEEPSEEK_API_KEY`, or custom OpenAI-compatible endpoint + model)
   - TTS provider (`doubao` cloud / `neutts` local / zero-key macOS `say` fallback)
   - STT provider (`sensevoice` default / BYO `tinyasr`)
   - Obsidian quick-note path (`OBSIDIAN_INBOX_PATH`) and QuickPanel hotkey (`PANEL_HOTKEY`)
3. **Protect secrets strictly**:
   - Never print, echo, summarize, or commit real API keys or `.env` contents.
   - Ensure `.env` has restrictive permissions (`chmod 600 .env`) and remains gitignored.
   - Let the user paste secrets into `.env` directly (or write them silently without echoing back) if they prefer.
4. **Do not needlessly re-sign `HeyNote.app`**: only run `scripts/build_app.py` for the initial build or when Swift sources (`scripts/audio_bridge.swift` or the launcher) change. Re-signing invalidates macOS Accessibility and Global Hotkey permissions.
5. **Verify before finishing**: run `uv run python scripts/self_test.py` (or `--strict` when local models, voice cues, `HeyNoteAudioBridge`, and `ffmpeg` are all installed) and confirm startup health markers in `~/Library/Logs/hey-note.log`.

---

## 2. System Prerequisites (macOS Apple Silicon)

| Requirement | Purpose | Install / Check |
| :--- | :--- | :--- |
| macOS on Apple Silicon (`arm64`) | Required for local ONNX speed and `AVAudioEngine` hardware AEC | `uname -m` → `arm64` |
| `uv` | Python dependency & virtual environment manager (Python `3.12` pinned via `.python-version`, `>=3.12`) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Xcode Command Line Tools (`swiftc`) | Compiles `HeyNote.app` launcher and `HeyNoteAudioBridge` | `xcode-select --install` |
| `ffmpeg` *(optional)* | Only needed for `scripts/self_test.py --strict` KWS/STT audio checks | `brew install ffmpeg` |

---

## 3. Base Install & Local Models

Run from the repository root:

```zsh
uv sync
uv run python scripts/download_models.py
cp .env.example .env && chmod 600 .env
```

`scripts/download_models.py` downloads local `sherpa-onnx` models (~270 MB total from GitHub Releases) into the gitignored `models/` directory (set `HTTPS_PROXY` if GitHub is slow or blocked):

- `sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01` (wake word: `"你好露西"`)
- `silero_vad.onnx` (voice activity detection & endpointing)
- `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17` (default multilingual STT)
- Generates `models/hey_note_keywords.txt`

---

## 4. API Keys & Graceful Degradation

Edit `.env` (never commit it). Empty values, values starting with `your_`, or exact `changeme` are treated as unset.

| Env Variable | Purpose | Where to Get | Required? | When Omitted / Unset |
| :--- | :--- | :--- | :---: | :--- |
| `DEEPSEEK_API_KEY` | Open Q&A, multi-step ReAct tools, QuickPanel AI chat, dictation polishing | [DeepSeek Platform](https://platform.deepseek.com) | Recommended | Local wake word and fast local router (open apps, time, volume, raw dictation, Obsidian quick notes, reminders) still work offline; AI chat/polishing are disabled. |
| `DEEPSEEK_BASE_URL` | API base URL (default `https://api.deepseek.com`; supports OpenAI-compatible endpoints) | Your LLM provider | Optional | Uses `https://api.deepseek.com`. |
| `DEEPSEEK_MODEL` | Model name (default `deepseek-flash`) | Your LLM provider | Optional | Uses `deepseek-flash`. |
| `DOUBAO_SPEECH_API_KEY` | Doubao Seed-TTS 3.0 Bidirectional WS/HTTP streaming playback & `generate_voice_cues.py` | [Volcengine Doubao Voice console](https://console.volcengine.com/speech/app) | Optional | With `TTS_PROVIDER=doubao`, speech automatically falls back to macOS built-in `say` (or local `NeuTTS` if installed). |

---

## 5. Switching TTS Provider & Voices / 切换 TTS 模型与音色

### Option A — Doubao Seed-TTS 3.0 (Default cloud streaming)

```dotenv
TTS_PROVIDER=doubao
DOUBAO_SPEECH_API_KEY=your_real_key_here
DOUBAO_SPEECH_MODEL_ID=doubao-seed-tts-3.0
DOUBAO_SPEECH_BASE_URL=https://voice.cn-beijing.volces.com
DOUBAO_USE_WEBSOCKET=true
DOUBAO_SPEECH_VOICE=multi_female_xiaohe_taiwan_v3_uranus_bigtts
```

Built-in voice presets (also hot-switchable from the macOS menu bar):

| Label | `DOUBAO_SPEECH_VOICE` Value |
| :--- | :--- |
| 小何 3.0（台湾，默认） | `multi_female_xiaohe_taiwan_v3_uranus_bigtts` |
| 玲玲 3.0 | `multi_female_lingling_v3_uranus_bigtts` |
| 女声 3.0（jiaochuannv） | `multi_female_jiaochuannv_v3_uranus_bigtts` |

After switching voices, optionally pre-cache the 11 `<30 ms` local PCM voice cues for that voice (stored under `assets/voice_cache/<voice>/`, gitignored). **Note:** `scripts/generate_voice_cues.py` requires `DOUBAO_SPEECH_API_KEY` and applies only to Doubao TTS (not needed for `NeuTTS` or macOS `say`):

```zsh
uv run python scripts/generate_voice_cues.py
```

### Option B — NeuTTS Mini 1 (Local on-device streaming)

`neutts` is an **optional extra** declared in `pyproject.toml` / `uv.lock` for reproducible installs:

```zsh
uv sync --extra neutts
```

> Plain `uv sync` removes optional extras, so pass `--extra neutts` (or `--inexact`) on future syncs to keep `neutts` installed.
>
> This installs only the Python package; `neuphonic/neutts-mini-1` model weights download from Hugging Face on first run/warmup (set `HTTPS_PROXY` or `HF_ENDPOINT` if needed). Verify the adapter offline with `uv run python scripts/test_neutts_provider.py`.

Then configure `.env`:

```dotenv
TTS_PROVIDER=neutts
NEUTTS_REPO=neuphonic/neutts-mini-1
NEUTTS_LANGUAGE=zh
NEUTTS_NEURAL_ENGINE=background
NEUTTS_SPEAKER=
```

- `NEUTTS_NEURAL_ENGINE`: `off` (CPU/GPU only), `background` (default, balanced Apple Neural Engine), or `on` (prefer ANE).
- `NEUTTS_SPEAKER`: leave empty for the built-in default speaker, set a built-in speaker name, or set a custom cloned voice name.
- **Custom cloned voices (`.mtv`)**: place `<stem>.mtv` and a same-stem `<stem>.json` sidecar (e.g., `my_voice.mtv` + `my_voice.json`) inside `assets/neutts_voices/` (gitignored). The optional `"name"` field overrides the registered speaker name (otherwise the filename stem is used):

```json
{
  "name": "my_voice",
  "language": "zh",
  "transcript": "Exact transcript of the reference audio used to build the .mtv file."
}
```

### Option C — Zero-Key Trial (macOS `say`)

To test `hey-note` without any TTS API key or extra packages, keep `TTS_PROVIDER=doubao` and leave `DOUBAO_SPEECH_API_KEY` empty (or as its placeholder). Spoken responses automatically fall back to macOS built-in `say`.

---

## 6. Switching STT Provider / 切换 STT 模型

### Default — SenseVoice-small int8 (`sherpa-onnx`)

```dotenv
STT_PROVIDER=sensevoice
```

Installed automatically by `scripts/download_models.py`. Recommended for mixed Chinese/English speech on Apple Silicon (~40–90 ms on M1).

### Optional BYO — TinyASR (Local `ctypes` adapter)

`TinyASR` is **not bundled** in this repository (upstream `TinyASR` is `GPL-3.0-or-later`, incompatible with this repo's PolyForm Noncommercial license). To use your own locally built/downloaded copy:

1. Place these 3 files in `models/tinyasr/` (or set `TINYASR_DIR` to a custom directory):
   - `libtinyasr.dylib`
   - `zh.tzf` (or matching `<lang>.tzf`)
   - `silero_vad.onnx`
2. Set in `.env`:

```dotenv
STT_PROVIDER=tinyasr
TINYASR_DIR=models/tinyasr
TINYASR_LANG=zh
TINYASR_CONTEXT_WORDS=
TINYASR_CONTEXT_SCORE=0
TINYASR_BEAM=0
```

If any required file is missing or fails to load, `hey-note` automatically falls back to `SenseVoice`.

---

## 7. Personal Workflow Configuration

All personal configuration files are gitignored and hot-reloadable from the menu bar (**重载配置（指令表 / 工具 / 记忆）**):

- **Obsidian quick notes** (`.env`):
  - `OBSIDIAN_INBOX_PATH`: defaults to `~/Documents/HeyNote-Inbox.md`. Supports `{date}` for daily notes (for example, `~/Documents/ObsidianVault/Daily/{date}.md`); missing parent directories are created automatically.
  - `OBSIDIAN_NOTE_FORMAT`: `bullet` (default: adds `# YYYY-MM-DD` header on new files and `- HH:MM` items) or `heading` (`## HH:MM:SS` sections without an auto H1 date header).
  - `OBSIDIAN_QUICK_NOTE_POLISH`: `true` (default) or `false`.
- **Voice endpointing** (`.env`):
  - `VAD_MIN_SILENCE_SEC`: default `0.60` seconds for normal conversation (`dictate_vad` stays `1.4s`).
- **QuickPanel hotkey** (`.env`):
  - `PANEL_HOTKEY`: default `option+k` (`⌥ Space` and `⌥ D` remain unchanged).
- **Optional local text files** (copy templates in repo root; leaving `COMMANDS_PATH` / `MEMORY_PATH` / `VOCABULARY_PATH` / `CUSTOM_TOOLS_PATH` empty automatically loads `./commands.yaml`, `./memory.md`, `./vocabulary.json`, and `./custom_tools.json` when present):
  - `cp commands.example.yaml commands.yaml` — custom app aliases, `http/https` URLs, local folders, and safe system actions.
  - `cp memory.example.md memory.md` — plain-text personal memory (max `1200` chars).
  - `cp vocabulary.example.json vocabulary.json` — Hex v6-compatible vocabulary and `sounds_like` hints.
  - `cp custom_tools.example.json custom_tools.json` — local `shell=False` CLI tools and stdio MCP servers.

---

## 8. First Launch, macOS Permissions & Verification

### Run in terminal (quick check)

```zsh
uv run hey-note
```

### Build and launch the native menu bar app

```zsh
uv run python scripts/build_app.py && open HeyNote.app
```

> Run `scripts/build_app.py` only on first setup or when Swift sources change. Re-signing `HeyNote.app` invalidates macOS Accessibility and Global Hotkey permissions.

### Required macOS permissions

Open **System Settings → Privacy & Security** and grant access to `HeyNote.app` (or your terminal if running via `uv run hey-note`):

1. **Microphone** — required for wake word, STT, and hardware AEC.
2. **Accessibility** — required for global hotkeys (`⌥ Space`, `⌥ D`, `⌥ K`), clipboard-preserving voice dictation paste, `Cmd+Z` undo, and zero-clipboard AX selection capture.
3. **Automation** *(optional)* — only needed if you want QuickPanel to attach the active browser tab's URL/title.

### Verification checklist

Baseline check (recommended for all users, including `NeuTTS` and zero-key setups):

```zsh
uv run python scripts/self_test.py
```

Strict full-assets check (only after local models, Doubao cached voice cues, `HeyNoteAudioBridge`, and `ffmpeg` are all ready):

```zsh
uv run python scripts/self_test.py --strict
```

- `self_test.py` skips missing optional/unbuilt assets (`models/`, `assets/voice_cache/`, `HeyNoteAudioBridge`).
- `uv run hey-note` logs directly to the terminal; `HeyNote.app` writes to `~/Library/Logs/hey-note.log`. Check for these startup health markers:
  - `aec_enabled=true`
  - `全局快捷键已启用`
  - `status_item visible=True`
