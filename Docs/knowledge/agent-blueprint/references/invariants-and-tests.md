# Guardrails & Verification Matrix

Checklist of runtime invariants and acceptance gates to prevent regressions when extending or porting the voice assistant.

---

## 1. Local Router Priority & Safety Rules

Evaluate top-to-bottom on `strip_leading_fillers(strip_wake_prefix(text))`:

1. `clear_memory` (explicit phrases like `清空记忆` / `新对话` / `重新开始`).
2. `send_now` (short exact set, `len(compact) <= 8` so questions containing `"发送"` never press Enter).
3. `undo_input` (`len(compact) <= 18`): match `redictate` before pure undo; cover natural refs (`刚才/上一次/上次/那句`) and ASR homophones (`输入/输出/听写/打的字`); reject questions/negations (`怎么撤销提交`, `不要撤回`) and rewrite requests (`把刚才那句改成……` → let planner handle).
4. `dictate_mode` (including `重新输入 / 重输 / 准备好输入` and optional leading `然后/接着/那`).
5. `sleep` (`len(compact) <= 12`, guarding `退出登录/退出全屏/怎么退出` and `取消静音` / `别取消`).
6. `quick_note_mode` (covering bare triggers and ASR variants like `借条笔记`).
7. **Compound multi-step bypass**: if connector + `>= 2` task verb groups appear (excluding one-shot `"输入...然后发送"`), return `none` so the autonomous planner handles every step.
8. Single-step zero-LLM actions: `get_time` (exclude foreign cities / future meetings), `set_volume`, custom `commands.yaml` `actions` (`len <= 14`, reject questions/negations).
9. One-shot `quick_note` / `type_text` (preserving `send=False` unless explicit trailing send phrase matched).
10. `ask_selection` (explicit selection references).
11. `open_app` / `open_url` / `open_folder` (longest-alias-first, short ASCII `<= 3` uses word boundaries, `>= 4` ASCII fallback fuzzy match `>= 0.65` for apps only).

---

## 2. LLM Planning, Memory & Extension Guardrails

- **Streaming mode-handoff guard**: In `chunk_mode="ws"`, buffer a second chunk when `first_piece` matches a short filler opening (`好的，/没问题，/可以，/行，/嗯，/收到，`). If the combined prefix matches `_NARRATION_ONLY_RE` or `_MODE_HANDOFF_NARRATION_RE` and no tool was called, drain the narration and retry with `tool_choice="required"`.
- **Fast-path → Brain memory sync**: Write balanced `(user, assistant)` summaries into `brain` on local `paste_text_and_maybe_send`, `press_send`, `undo_input` (both success and guard rejection), `open_url`, `open_folder`, and `open_settings`.
- **Safe history trimming**: Never leave an orphaned `tool` or `assistant` message at index `0` of `_history`.
- **No blind ASCII vocabulary replacement**: Pure-ASCII `sounds_like` entries go into LLM polish hints only (prevents over-triggering / `"词表抢词"`).
- **Risk tier isolation**:
  - `commands.yaml`: `yaml.safe_load()` only; `http/https` URLs only; `SAFE_SYSTEM_ACTIONS` whitelist only; malformed YAML degrades cleanly with logged `errors` instead of crashing startup.
  - `custom_tools.json`: `subprocess` with `shell=False` and `{param}` substitution only.
  - stdio MCP: `allow_tools` whitelist enforced; unknown tools invisible; default `risk_level="confirm"` with `45 s` voice confirmation TTL (`"确认"` / `"取消"`).
- **Personal memory cap**: `memory.md` truncated cleanly at `1200` characters.

---

## 3. Mandatory Verification Matrix

### Gate A — Offline Zero-Cost Self-Test (`uv run python scripts/self_test.py`)

| Check | What It Must Prove |
| :--- | :--- |
| Router matrix | Base apps/sleep/time/volume, dictation (`重新输入`/`准备好输入`), phase-2 notes/selection, undo (`输入`/`输出` homophones + `redictate` + non-conflicts), `[[OPEN:...]]` tags |
| Mode-handoff regex | Short filler peek + `"好的，长停顿输入模式已经开启，请说内容。"` blocked; `"好的，今天天气不错。"` allowed |
| Undo 4-gate tracker | Terminal detection (exact & substring), empty/expired/sent/`mark_sent`/app-switch/terminal rejection, single-shot `consume_undo()` |
| `commands.yaml` | Missing file fallback, valid apps/urls/folders/actions, bad URL & unknown action skipped into `errors`, malformed YAML fallback, dynamic `open_app` tool enum |
| Ready chime | `115 ms` total (`90–140 ms` band), peak `<= 0.25 * 32767`, trailing `20 ms` zero silence, synchronous `begin/write/finish` invocation |
| Native shell units | All 7 SF Symbols load, hotkey matching rejects wrong modifiers, HUD `canBecomeKey/Main == False`, LaunchAgent plist valid |
| Polish / Tools / Memory | 14 core tools registered (`undo_last_input` included), safe history trim, `custom_tools.json` (`shell=False`) & mock stdio MCP allow-list, `memory.md` truncation, deep-think keyword trigger |
| Cached voice cues | `10/10` PCM cues loaded (`> 0.3 s` each) |
| Hardware AEC bridge | Ready `'R'`, survives `config_changed` in-process if emitted, receives `(1600,)` mic chunk, play/stop clean |
| KWS / VAD / STT | Positive wake triggers, negative phrase stays silent, Silero VAD captures speech, SenseVoice maps command + ZH wake fallback |

### Gate B — End-to-End Agent Eval (`uv run python scripts/eval_user_agent.py`)

Run after changing `agent.py`, `llm.py`, `tools.py`, `extensions.py`, or system prompts. Confirm all 18 scenarios pass (multi-step tool chains, `send=False` guard, capability-boundary honesty, MCP confirmation gate, no pseudo-tag leaks).

### Gate C — Live Runtime Log Health Check (`~/Library/Logs/hey-note.log`)

- `[Hotkey] 全局快捷键已启用`
- `[MenuBar] status_item visible=True`
- `[Audio] 硬件级回声消除已启用 (HeyNoteAudioBridge)` (allow `config_changed_restarting` → `restarted aec_enabled=true`)
- `本地提示语音: 10/10 条已缓存`
- `自主规划工具: 14 个已注册`
- Both main app and `HeyNoteAudioBridge` processes alive.
