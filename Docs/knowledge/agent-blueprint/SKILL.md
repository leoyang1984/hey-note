---
name: local-voice-assistant-blueprint
description: Use when designing, extending, debugging, or porting a lightweight local-first full-duplex desktop voice assistant (macOS or Linux/Omarchy) derived from hey-note. Do not use for browser-only chat widgets, cloud-only realtime API wrappers, or heavy multi-GB RAG stacks.
---

# Local-First Desktop Voice Assistant Blueprint

Reusable execution blueprint distilled from `hey-note` (16 GB Apple Silicon, zero heavy frameworks). Single source of truth: [`../../ARCHITECTURE.md`](../../ARCHITECTURE.md).

## 1. Architecture Decision Tree

Follow this 4-stage latency & cost funnel — push every request to the lowest layer that can handle it reliably:

1. **L0 Audio & Hardware AEC**: Native subprocess owning mic capture + TTS playback so barge-in works on open speakers (`0.8 s` pre-roll, `>=0.35 s` grace).
2. **L1 Local Perception (0 token)**: Small local KWS wake word + stage-2 STT wake fallback + **4 dedicated VAD instances** (`normal 0.6s`, `dictate/note 1.4s`, `barge 0.4s`, `idle 0.45s`) + fast local STT (`~40–90 ms`).
3. **L2 Deterministic Fast Path (`<1 ms`, 0 token)**: Local router + hot-reloaded `commands.yaml` (apps/URLs/folders/safe actions) + cached PCM voice cues (`<30 ms`) + synthesized `115 ms` mic-ready chime played **through `audio_io`**.
4. **L3 Cloud-on-Demand**: Streaming LLM with declarative `ToolRegistry` (single source of truth for schemas, capability boundary, and risk levels), thinking disabled by default (keyword-triggered single-turn deep thinking), pre-warmed bidirectional WS TTS with fast HTTP/local fallback.

## 2. Core vs OS Adapter Split

Keep ~80% platform-agnostic Core (`router`, `commands`, `tools`, `agent`, `llm`, `memory`, `polish`, `extensions`, `mcp_client`, `voice_cues`, `sounds`, eval suites) isolated from **4 thin OS Adapters**:

- `AudioBridge` (5-byte `<BI` LE binary framing protocol)
- `InputInjector` (clipboard snapshot/restore, modifier-release wait, guarded undo)
- `HotkeyManager` (swallowing global hotkeys)
- `DesktopShell` (tray, non-activating HUD, login autostart, frontmost app name)

Read [`references/os-adapters.md`](references/os-adapters.md) when implementing or porting any OS adapter (includes verified macOS mappings and target Linux/Omarchy equivalents).

## 3. Ten Non-Negotiable Hard Invariants

1. **Never exit on audio config churn**: Handle `AVAudioEngineConfigurationChange` (or PipeWire graph reconfig) in-process with `0.15 s` debounce, lock isolation, fresh tap/converter state, and a `15 s / 6x` circuit breaker.
2. **Never break app signing for code edits**: Keep logic/audio bridges decoupled from the signed `.app` shell; prefer newer external `bin/` bridge binaries by `mtime` so updating Swift/audio code never re-signs the shell or wipes TCC permissions.
3. **Preserve real bundle identity**: On macOS, use a thin `dlopen(libpython)` launcher for `LSUIElement` tray visibility and clean TCC attribution.
4. **Guard against streaming mode-handoff hallucinations**: On comma-split WS streams, peek a second chunk when the first chunk is a short filler (`"好的，"` / `"没问题，"`), then regex-check and force `tool_choice="required"` if the LLM narrates entering a mode without invoking the tool.
5. **Sync fast-path actions to LLM memory**: Append balanced `(user, assistant)` summaries to the brain for local dictation, send, undo, URL, and folder actions so follow-up turns never lose context.
6. **Guard destructive/reverse actions in code**: Voice undo requires all 4 gates (`25 s` window, `sent=False`, non-terminal app, same frontmost app) + single-shot consume, AND must also be registered as a tool (`undo_last_input`) to enable multi-step rewrites.
7. **Play mic-ready chimes synchronously via `audio_io`**: Never spawn `afplay` (or external audio players) right before opening the mic; play soft `115 ms` PCM (`peak 0.18`, `35 ms` tail silence), settle briefly, then drain mic queue.
8. **Enforce `send=False` deterministically**: Never let the LLM press Send/Enter unless explicit send intent exists in the user's raw utterance; wait for physical modifier keys to release before posting synthetic key combos.
9. **Respect router priority & ASR homophones**: Evaluate `clear_memory → send_now → undo_input → dictate_mode → sleep → quick_note_mode → compound-bypass → time/volume/actions → one-shot → selection → open`; never blindly regex-replace pure-ASCII vocabulary aliases.
10. **Isolate extension risk tiers**: `commands.yaml` allows only whitelisted zero-latency actions (no arbitrary shell; `http/https` URLs only); `custom_tools.json` forces `shell=False`; stdio MCP forces `allow_tools` whitelist and defaults to `risk_level="confirm"` (45 s voice confirmation).

## 4. Build / Change Workflow & Verification Gate

1. For a **new port** (e.g. Linux / Omarchy): start with L1 + L2 (`open_app` 0-token loop) → wire the 4 OS adapters from [`references/os-adapters.md`](references/os-adapters.md) → enable hardware AEC & `115 ms` ready chime → plug in L3 `ToolRegistry` with code-level guards → add offline tests.
2. For **any behavioral change**: reproduce from live logs first, encode the fix as a deterministic guard or router rule, keep fast-path & LLM memory consistent, and update `ARCHITECTURE.md` if an invariant changes.
3. **Before finishing**: run the verification matrix in [`references/invariants-and-tests.md`](references/invariants-and-tests.md) (offline zero-cost self-test, 18-scenario E2E eval when agent/tool/prompt behavior changes, and live startup log health checks).
