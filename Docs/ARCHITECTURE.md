# hey-note 架构真源与跨端蓝图（Architecture SSOT）

> 本文档是 `hey-note`「**1 份真源 + 3 个投影**」知识库的唯一架构真源，同时承担**跨端移植契约**（macOS 已验证，Linux / Omarchy 为目标适配参考）。
> 面向人的叙事复盘与面向 Agent 的可执行蓝图均从本文派生；如不变量或接口变化，优先更新本文。
> 可视化视图：交互式单页 [architecture.html](./architecture.html)（含模块检视与 6 场景路径追踪） · 静态蓝图 [系统架构图](./assets/system-architecture-light.svg) / [深色](./assets/system-architecture-dark.svg) · [模型架构图](./assets/model-architecture-light.svg) / [深色](./assets/model-architecture-dark.svg)。

---

## 1. 设计原则与资源约束

目标环境是 **16 GB Apple Silicon（及同等轻量化桌面端）** 上的全天候常驻语音外壳，因此约束非常明确：

1. **经济**：高频动作（唤醒、VAD、STT、打开 App/网址/目录、调音量、查时间、速记、听写、撤回）坚持**纯本地 0 token**；云端仅用于短句问答、长句按需润色与自然发声。
2. **简约**：不引入常驻浏览器、向量数据库或重型 Agent 框架；核心配置全部使用可读、可 gitignore 的纯文本（YAML / JSON / Markdown）。
3. **优雅**：默认隐身在菜单栏，按需出现轻量非激活 HUD；用 `<30 ms` 预缓存短语音和 `115 ms` 轻柔合成音代替冗余寒暄与盯屏确认。
4. **开放且安全**：零延迟快指令与有副作用的工具分层隔离；涉及外部命令/MCP 时默认风险闸门与 45s 语音确认。

---

## 2. 四级延迟与成本漏斗（Local-first + Cloud-on-demand）

```mermaid
flowchart TD
    Mic["L0: 麦克风 + 扬声器 / 硬件 AEC"] --> KWS["L1a: WenetSpeech 3.3M KWS (本地唤醒)"]
    Mic --> IdleVAD["L1b: idle_vad + SenseVoice 二段兜底"]
    KWS --> CmdVAD["L1c: 场景专用 Silero VAD (0.6s / 1.4s)"]
    IdleVAD --> CmdVAD
    CmdVAD --> STT["L1d: SenseVoice-small int8 (M1 约 40-90 ms)"]
    STT --> Router{"L2: 确定性本地快路由 (<1 ms, 0 token)"}
    Router -->|"命中"| LocalExec["打开 App / 网址 / 目录 / 音量 / 时间 / 速记 / 听写 / 撤回 / 休眠"]
    LocalExec --> Cues["本地缓存 PCM 提示音 (<30 ms) + 合成开麦音 (115 ms)"]
    Router -->|"未命中 / 复合多步"| Brain["L3a: DeepSeek 流式 ReAct (默认关思考)"]
    Brain --> Tools["ToolRegistry (15 内置原子工具 + custom_tools + stdio MCP)"]
    Brain --> TTS["L3b: Doubao 3.0 双向 WS (预热 + 6 字首块) -> HTTP PCM -> macOS say"]
    Cues --> Mic
    TTS --> Mic
```

| 层级 | 组件 | 典型延迟 | API 成本 | 核心作用 |
| :--- | :--- | :--- | :--- | :--- |
| **L0** | `HeyNoteAudioBridge`（`VoiceProcessingIO`） | 实时流 | 0 | 硬件级回声消除 + `0.8 s` Pre-roll 免唤醒插话 |
| **L1** | `WenetSpeech 3.3M` KWS + 4 路 `Silero VAD` + `SenseVoice-small int8` | `40–90 ms` | 0 | 本地唤醒、四场景判停、中英混说识别 |
| **L2** | `router.py` + `commands.yaml` + `voice_cues.py` + `sounds.py` | `<1 ms` / `<30 ms` | 0 | 确定性高频控制、零延迟反馈音、开麦提示音 |
| **L3** | `DeepSeek` 流式 + `Doubao Seed-TTS 3.0` 双向 WS | 首块约 `0.6–1.5 s`（WS 预热） | 按需计费 | 开放问答、多步工具规划、按需深度思考、长句自然发声 |

> **TTS 降级链**：唤醒与追问窗开启时提前预热 Doubao 双向 WS（`wait_ready timeout=1.2 s`）；首块触发后增量送入 24 kHz 单声道 `int16` PCM；遇断连或握手超时自动回退 HTTP 原生 PCM 流式，再异常回退 macOS `say`。

---

## 3. 七态状态机与四路专用 VAD

### 3.1 状态流转

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING: "唤醒词 / ⌥ Space"
    IDLE --> DICTATING: "⌥ D"
    IDLE --> MUTED: "菜单栏静音"
    MUTED --> IDLE: "取消静音"
    LISTENING --> THINKING: "VAD 捕获语音"
    LISTENING --> IDLE: "超时 / 退出"
    DICTATING --> THINKING: "dictate_vad 捕获 (1.4s 停顿)"
    DICTATING --> IDLE: "超时 / 取消"
    NOTE_CAPTURING --> THINKING: "dictate_vad 捕获 (1.4s 停顿)"
    NOTE_CAPTURING --> IDLE: "超时 / 取消"
    THINKING --> SPEAKING: "提示音 / TTS 开始"
    THINKING --> LISTENING: "唤醒词打断"
    THINKING --> IDLE: "完成且无需追问 / 休眠"
    SPEAKING --> LISTENING: "播报结束 -> 开麦音 -> 8s 追问窗"
    SPEAKING --> DICTATING: "dictate_ready -> 开麦音"
    SPEAKING --> NOTE_CAPTURING: "note_ready -> 开麦音"
    SPEAKING --> LISTENING: "免唤醒插话 (AEC, >=0.35s, 1.2s Pre-roll)"
    SPEAKING --> IDLE: "休眠 / 打断取消"
```

### 3.2 四路专用 `Silero VAD` 参数

不同语音意图对“停顿多久算说完”的预期完全不同，共用一个 VAD 会在聊天时显得慢、在听写时把思考停顿截断。因此拆为 4 路独立实例：

| 实例 | 阈值 (`threshold`) | 静音判停 (`min_silence`) | 最短/最长时长 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `vad` | `0.55` | `0.60 s` | 默认 / 最长 `20 s` | 普通对话与追问（追求跟手） |
| `dictate_vad` | `0.55` | `1.40 s` | 默认 / 最长 `45 s` | 语音听写与 Obsidian 长速记（容忍边想边说） |
| `barge_vad` | `0.65` | `0.40 s` | 最短 `0.20 s` | 硬件 AEC 免唤醒直接插话（配合 `rms >= 0.012`） |
| `idle_vad` | `0.50` | `0.45 s` | 最短 `0.20 s` / 最长 `3.5 s` | 待机二段 `SenseVoice` 中文唤醒兜底 |

> **关键细节**：`STATE_SPEAKING` 满 `0.35 s` 后才开放免唤醒插话（避开刚开嗓的瞬态）；插话命中时把 `deque(maxlen=8)`（`0.8 s` @ `100 ms`）的 Pre-roll 帧回灌进下一态 VAD，不吞开头一两个字。

---

## 4. Core vs OS Adapter 架构边界（跨端移植契约）

整套代码天然拆成 **~80% 平台无关核心** 和 **~20% 薄 OS 适配层**。

### 4.1 平台无关核心（Core）

- **语音感知编排**：`wake_vad.py`（KWS + 4 路 VAD）、`stt.py`（SenseVoice）
- **快路由与配置**：`router.py`（严格优先级）、`commands.py`（`commands.yaml` 校验与降级）
- **大脑与工具**：`llm.py`（流式 + 安全历史截断）、`agent.py`（最多 5 轮 ReAct + 按需深度思考 + 防假装切模式）、`tools.py`（15 个内置原子工具，含本地持久化提醒 `reminders.py` / `manage_reminder`，单一事实源 Schema + 动态能力清单 + `read / write / confirm`）、`extensions.py`（`shell=False` 本地 CLI）、`mcp_client.py`（纯标准库 stdio JSON-RPC 2.0）
- **硬件网关**：`device_gateway.py`（CoreS3 手持对讲机局域网 UDP 4215 自动发现 + WS 8790 HMAC 鉴权长连接，复用同一套识别/快路由/大脑/工具链）
- **上下文与润色**：`memory.py`（`memory.md`，`1200` 字符上限）、`polish.py`（4 场景 Prompt + `<8` 字跳过 + Hex v6 词表）、`obsidian_note.py`（固定收件箱 / `{date}` 模板 / `heading` 格式）
- **反馈与评测**：`voice_cues.py`（10 条预缓存 PCM，支持按音色分目录缓存以配合菜单栏热切换音色）、`sounds.py`（`115 ms` 合成开麦音）、`scripts/self_test.py`、`scripts/eval_user_agent.py`

### 4.2 四个薄 OS 适配接口（Adapters）

#### A. `AudioBridge`（硬件 AEC + 全双工音频通道）
- 通过 **5 字节定长小端帧协议**（`struct.Struct("<BI")`，`[type: uint8, length: uint32]`）与独立原生子进程通信：
  - 子进程 → Python：`R`（ready，len 0）、`M`（`1600 × Float32` @ 16 kHz 单声道 AEC 清洗麦，len 6400）、`D`（播报排空或中断完成，len 0）、`L`（UTF-8 诊断日志）。
  - Python → 子进程：`P`（`Int16 LE` @ 24 kHz 单声道 PCM）、`E`（轮次结束等待 `D`）、`S`（`25 ms` 淡出并立即打断，回 `D`）、`Q`（优雅退出）。
- 必须提供 `is_stalled(max_idle_sec=3.5)` 看门狗及非 AEC 回退实现（`SoundDeviceAudioIO`）。

#### B. `InputInjector`（无痕剪贴板注入、划词与安全撤回）
- 契约方法：`is_accessibility_trusted()`、`paste_text_and_maybe_send(text, send, use_cmd_enter)`、`press_send_key()`、`press_undo_key()`、`read_selected_text()`、`is_terminal_app(app_name)`、`LastInjectionTracker`。
- 关键语义：全类型剪贴板快照/还原、等待物理修饰键释放后再发合成快捷键、`25 s` 单次撤回追踪。

#### C. `HotkeyManager`（全局快捷键吞键）
- 契约：监听 `wake_toggle`（`⌥ Space`）与 `dictate`（`⌥ D`），**必须吞掉按键事件**防止空格或字母 `d` 误落进当前编辑器。

#### D. `DesktopShell`（常驻壳、HUD 与自启）
- 契约：7 态托盘图标 + 菜单栏动态热重载入口（含 `commands.yaml` 动态 `快捷打开` 子菜单）、非抢占焦点悬浮小胶囊（`canBecomeKey/Main = false`）、登录自启开关、前台应用名称感知（用于润色场景路由、切窗防撤回与终端识别）。

### 4.3 macOS（已验证）vs Linux / Omarchy（目标参考，未实现）对照表

| 适配能力 | macOS（当前仓库已验证） | Linux / Omarchy（目标适配映射） |
| :--- | :--- | :--- |
| **硬件 AEC 音频桥** | Swift `AVAudioEngine` + `VoiceProcessingIO`（`bin/HeyNoteAudioBridge`） | PipeWire `filter-chain` / `libpipewire` `echo-cancel`（WebRTC AEC）模块 |
| **无痕剪贴板与注入** | `AppKit.NSPasteboard` 全类型快照 + `Quartz` `CGEvent` `⌘V / ⌘C / ⌘Z / Return` | `wl-paste` / `wl-copy`（Wayland）+ `wtype` 或 `ydotool`（`uinput`） |
| **前台应用与终端识别** | `NSWorkspace.sharedWorkspace().frontmostApplication()` | Hyprland `hyprctl activewindow -j`（`class` / `title`） |
| **全局热键（吞键）** | `CGEventTap`（需辅助功能权限） | Hyprland `bind` 转发 Unix socket / IPC 给守护进程 |
| **托盘常驻与自启** | Swift `dlopen(libpython)` `.app` + `NSStatusBar` + `LaunchAgent` | StatusNotifierItem（Waybar/tray）+ `systemd --user` unit |
| **非激活悬浮 HUD** | `NSPanel`（`canBecomeKeyWindow = false`） | Wayland `wlr-layer-shell` overlay（GTK4/Slint/Quickshell） |
| **系统动作（`commands.yaml`）** | `open` / `osascript` / `pmset displaysleepnow` | `xdg-open` / `wpctl`（音量） / `hyprlock` / `hyprctl dispatch dpms off` |
| **离线 TTS 最终兜底** | macOS `say` | `espeak-ng` 或 `piper`（可选） |

---

## 5. 十一条真机实战护栏不变量（Battle-Tested Invariants）

每一条都对应一次真实踩坑，重构或跨端移植时**不要轻易删掉**：

1. **硬件 AEC `config_changed` 必须进程内去抖重建**：单声道 USB 麦 + 立体声扬声器在 `VoiceProcessingIO` 启动后触发 `.AVAudioEngineConfigurationChange`（如 `in_ch: 1 -> 3`）；若直接退出子进程，聚合设备被拆毁会导致重试死循环。必须在 `0.15 s` 去抖队列内用 `engineLock` 隔离重建，并为新 tap 创建独立 `converter` 与缓冲，15 s 内超 6 次再熔断退出。
2. **音频桥外部 `bin/` 按 `mtime` 优先加载，保住主 App 签名**：在 macOS 上重签名 `HeyNote.app` 会令辅助功能与全局热键 TCC 权限失效。改动 Swift 音频桥时只重编 `bin/HeyNoteAudioBridge`（不碰 `.app`），`find_audio_bridge_binary()` 优先拉起更新的二进制。
3. **原生壳必须保留独立 Bundle 身份**：通过极简 Swift 启动器 `dlopen(libpython)` 托管 Python 事件循环，避免 `NSStatusItem` 隐身或权限归属错乱到终端进程。
4. **WS 流式首块逗号切分下的防“假装切模式”护栏**：`chunk_mode="ws"` 下 LLM 首块可能仅是 `"好的，"`，直接正则校验会漏放 `"好的，长停顿输入模式已经开启，请说内容。"`。必须对短开场词预读下一块，再匹配 `_MODE_HANDOFF_NARRATION_RE`，拦截空口汇报并强制 `tool_choice="required"`。
5. **本地快路由动作必须同步写回大脑记忆**：`_perform_injection`（输入/发送）与 `_perform_undo`（成功/拦截）以及打开网址/目录后都要向 `self.brain` 追加成对的 `user/assistant` 摘要，避免后续追问“刚才发生了什么 / 改成清单”时大脑失忆。
6. **语音撤回四重护栏 + 单次消费 + 工具化**：仅在 `25 s` 时间窗内、未发送、非终端窗口、且前台 App 与注入时一致时才发送单次 `⌘Z`，成功后立即 `consume_undo()` 防连撤；同时注册 `undo_last_input` 工具供 DeepSeek 执行“把刚才那句改成……”连招，并在工具描述中禁止重复撤回。
7. **开麦提示音必须同步走 `audio_io`**：不要用 `afplay` 另起进程播放系统音。使用 `numpy` 合成的 `115 ms`（含 `35 ms` 尾静音）、低峰值（`0.18` ≈ `-15 dBFS`）`E5 → A5` 柔和双音，播完并短等待后再 `drain_mic_queue()` 开麦，确保零子进程延迟且绝不自触发 `Silero VAD`。
8. **确定性防误发送 + 物理修饰键释放等待**：`type_text` 未在用户原话检测到显式发送意图词时，在代码层强制 `send=False`（不只靠 Prompt）；发送任何合成快捷键前先轮询等待物理修饰键（如 `⌥ D`）松开，避免误拼出 `⌥⌘V`。
9. **路由优先级、ASR 谐音与反词表抢词**：快路由严格按 `clear_memory → send_now → undo_input → dictate_mode → sleep → quick_note_mode → 复合多步旁路 → time/volume/actions → one-shot → selection → open` 执行；覆盖高频 ASR 谐音（如 `撤销上次输出`、`借条笔记`）；纯 ASCII 词表别名仅作 LLM 提示，不做盲目正则替换。
10. **扩展风险分级隔离**：`commands.yaml` 仅限白名单零延迟本地动作（禁任意 Shell，URL 仅限 `http/https`）；`custom_tools.json` 强制 `shell=False`；stdio MCP 强制 `allow_tools` 白名单且默认 `risk_level="confirm"`（45 s 语音确认闸门）。
11. **登录自启必须防早期硬件竞态、防清理脚本自杀并配 AppKit 兜底启动**：`autostart.py` 生成的 LaunchAgent 脚本先等待 `Dock`（Aqua 会话）就绪并静等 `8 s` 让 CoreAudio/菜单栏稳定，再轮询日志确认出现 `Hey Note 已启动`（最多 3 次重试）；清理半启动残留进程时使用 `^` 锚定完整路径的 POSIX ERE 正则（避免 `/bin/sh -c` 下 `pgrep`/`pkill -f` 误杀自身，并规避 18 字符 `HeyNoteAudioBridge` 触发 macOS `MAXCOMLEN=15` 截断）；同时 `menubar.py` 提供幂等 `ensureLaunched()` 与 `1.5 s` 兜底 `NSTimer`，防止系统在登录瞬间丢弃 `applicationDidFinishLaunching_`。

---

## 6. 双层验收门禁与日志健康基准

改动完成后按以下三道门禁验收：

1. **离线零成本自测**：`uv run python scripts/self_test.py`
   - 覆盖路由矩阵（基础 / 听写 / 速记 / 撤回 / 动作标签）、四重撤回护栏、`commands.yaml` 校验与动态 `open_app` 白名单、开麦提示音波形与调用链、菜单栏 SF Symbol / HUD / 热键匹配 / LaunchAgent plist、润色场景与安全历史截断、10 条缓存提示音、真实硬件 AEC 桥、KWS 正负样本、`Silero VAD` 与 `SenseVoice STT`。
2. **端到端场景评测**：`uv run python scripts/eval_user_agent.py`
   - 18 个多轮/多步工具规划场景，回归防误发送、防空口叙事、能力边界诚实性与 MCP 风险确认。
3. **线上日志健康项**（`~/Library/Logs/hey-note.log`）：
   - `[Hotkey] 全局快捷键已启用`
   - `[MenuBar] status_item visible=True`
   - `[Audio] 硬件级回声消除已启用 (HeyNoteAudioBridge)`（若出现 `config_changed_restarting` 紧接 `restarted aec_enabled=true` 属正常自愈）
   - `本地提示语音: 10/10 条已缓存`、`自主规划工具: 15 个已注册`

---

## 7. 双模态交互扩展与 AWR / W2K 工具集成（`feature/dual-modal-agent`）

定位：**Voice-first, not voice-only**。在保留全部语音链路与 Home Assistant 灯控零回归的前提下，增加随时唤出的原生轻量文字交互窗口、确定性零 TTS 文字输出通道，以及 AWR / W2K 网页工具协作。

### 7.1 输入/输出解耦与零 TTS 不变量

- 统一请求/回调协议位于 `src/hey_note/interaction.py`：`ContextSnapshot`、`TurnRequest`、`TurnCallbacks`、`resolve_default_output_mode()`。
- **按触发入口（per-turn）决定默认输出模式**（非全局静音开关，确保“你好露西”灯控语音确认不受影响）：
  - `wake` / `hotkey_voice` / `walkie` → 默认 `voice`（保持流式 TTS、AEC、抢话与预缓存提示音）；
  - `hotkey_panel` / `panel_voice` → 默认 `text`（`chunk_mode="raw"` 保留 Markdown 与换行，`max_tokens=1600/2400`，**调用链完全跳过豆包 WS 预热、`tts`、`VoiceCuePlayer` 与 `afplay` 提示音**）；
  - 显式 `output_mode` 覆盖支持全部四种 `(input_mode, output_mode)` 组合。
- **独立会话隔离**：QuickPanel 使用独立的 `panel_brain` / `panel_agent`（30 分钟闲置自动重置或 `⌘N` 新建），不与语音聊天、听写或提醒播报串上下文；`compact_tool_history(keep_recent_tool_msgs=...)` 默认 `0` 保持语音模式兼容，文字模式传 `2` 保留最近工具结果支持连续追问，同时折叠更早轮次的 `text` / `content`（含 MCP 长文）。

### 7.2 上下文感知与原生 QuickPanel

- **零剪贴板优先**：`capture_quick_context_sync()` 在面板抢焦点前 `<5 ms` 记录 `prev_app`（`NSRunningApplication` + PID，防 `os.getpid()` 自锁）并通过 `ctypes` 调用 macOS Accessibility API（`AXFocusedUIElement` → `AXSelectedText`）读取选区，**绝不在唤出时自动发送 `Cmd+C`**。
- **仅活动标签页**：`enrich_context_with_browser_async()` 后台读取 Safari / Chrome / Arc / Edge / Brave / Vivaldi / Chromium 的 `active tab of front window`（绝不枚举其它标签页）；显式区分 `automation_denied`、`unsupported_browser`、`no_active_window`、`timeout`。
- **原生 `NSPanel`（`src/hey_note/quick_panel.py`）**：默认快捷键 **`⌥ K`**（`PANEL_HOTKEY` 可配，保留原 `⌥ Space` / `⌥ D` 不动）；顶部可移除上下文 Chip、手动 `抓选区`、`↻` 重新抓取；处理 Accessory App 下 `Cmd+C/V/X/A/Z` 与中文 IME `hasMarkedText()` 防误触；`Esc` 仅隐藏并恢复原应用焦点（保留会话与后台任务）；`⌘.` 显式停止生成；`⌘M` 切入互斥 `STATE_PANEL_LISTENING` 语音填入输入框（暂停 KWS/`idle_vad`）；按需朗读禁用播完自动追问与咳嗽插话。

### 7.3 AWR（MCP）与 W2K（CLI）协作及安全护栏

- **MCP 客户端加固（`src/hey_note/mcp_client.py`）**：守护线程持续排空 `stderr`（防 64 KB 管道死锁）、可配置超时（默认 30 s）与输出上限（默认 16,000 字符）、崩溃自动单次重启、超时终止子进程防 JSON-RPC ID 错位。
- **AWR 接入（`src/hey_note/web_tools.py` + `extensions.py`）**：通过 `custom_tools.json` 配置 `mcp_awr_{read_url,read_urls,extract_html}`（`risk_level="read"`），`detect_proxy_env()` 自动探测环境变量或 `scutil --proxy` 供 LaunchAgent 应用透传代理，`shape_awr_tool_result()` 保留 `untrusted_content: true` 并显式透传错误与质量门禁失败。
- **提示词注入硬护栏**：会话一旦接触 `untrusted_content: true` 网页内容，`ConversationEngine` 在代码层将 `save_note` / `modify_last_note` / `archive_webpage` 之外的所有 `write` / `confirm` 工具强制降级为人工确认（`reason="untrusted_web_guard"`）。
- **W2K 归档（`archive_webpage` 工具）**：强校验 `W2K_OUTPUT_DIR`（未配置绝不回落写入仓库目录）与 `/Volumes` 挂载状态；`shell=False` 调用 W2K CLI，区分 `created` / `skipped_duplicate` / `skipped_existing` / `error` 并返回真实绝对路径；与同会话随后的 `save_note` 自动写入 `[[filename_stem]]` 双链引用。
