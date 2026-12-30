# hey-note

[English](README.md) | **简体中文**

轻量化 macOS Apple Silicon 菜单栏全双工语音与文字双模态助手：本地中文「你好露西」唤醒、超快 `SenseVoice-small` 离线识别、零延迟本地快路由（打开应用 / 查时间 / 调音量 / 语音输入 / Obsidian 速记 / 提醒 / 撤回 / 休眠）、`DeepSeek deepseek-flash` 自主多步工具规划（支持按需深度思考、3 层自进化词表与纯文本个人记忆）、零 TTS 原生 **QuickPanel**（`⌥ K`），以及 `Doubao Seed-TTS 3.0` 双向 WebSocket 流式播报与 11 条本地缓存提示音。

## 架构总览

![hey-note 系统架构与四级延迟漏斗（L0 → L3）](Docs/assets/system-architecture-light.svg)

> 交互版架构图（支持模块点击检视、键盘导航与 6 场景路径追踪）：直接打开 [`Docs/architecture.html`](Docs/architecture.html) 或通过 GitHub Pages 托管。完整架构契约与跨端接口定义见 [`Docs/ARCHITECTURE.md`](Docs/ARCHITECTURE.md)。

- **双模态 QuickPanel（`⌥ K`，零 TTS 纯文字模式）**：原生轻量 `NSPanel` 独立会话窗口，支持拖边调尺寸、原生 Markdown 渲染、零剪贴板 Accessibility 划词与活动标签页上下文 Chip、`⌘M` 语音填入输入框、`Esc` 隐藏并恢复原焦点及按需朗读。
- **本地唤醒与一口气连说（~3.3M）**：`sherpa-onnx` **WenetSpeech Zipformer KWS**（支持声调与三声变调 `ní hǎo`）监听「你好露西」，辅以二段本地 `SenseVoice` 中文唤醒兜底与快速连说探测 VAD（支持「你好露西 + 指令」直连收音）。
- **四路独立 VAD 与保守语义判停（~0.6 MB）**：共用 `silero_vad.onnx` 按场景拆分——普通对话（`0.60 s`）、长听写/速记（`1.40 s`，最长 `45 s`）、免唤醒直接插话（`0.40 s`）与待机兜底（`0.45 s`），并在线上保守延长未说完的犹豫停顿。
- **本地离线 STT 与 3 层自进化词表（M1 约 40–90 ms）**：`SenseVoice-small int8`（`sherpa-onnx`），支持中/英/日/韩/粤混说（可选自备 `TinyASR`），配合热重载 3 层 `vocabulary.json`（近音别名、Diff 学习器与语音教/删规则）。
- **确定性快路由（`<1 ms`，0 API 费用）**：本地拦截打开应用（`Obsidian` / `ChatGPT` / `Antigravity`）、查时间/日期、音量控制（单次 `osascript`）、一句话/长句听写、Obsidian 速记、划词问答、安全休眠（`退出` / `退下`）与清空记忆；复合多步请求自动放行给云端规划器。
- **自主大脑与个人记忆**：直连 `DeepSeek` 流式 API（`deepseek-flash`，默认关闭深度思考保速度）驱动声明式 `ToolRegistry`（默认 16 个内置原子工具、含可选集成最多 20 个、最多 5 轮 ReAct、`read / write / confirm` 风险分级与 45s 语音确认闸门）。支持**按需深度思考**（`认真想想` / `深度思考`）、纯文本个人记忆（`memory.md`）、四场景听写润色（`chat` / `notes` / `code` / `general`），以及 `untrusted_content` 会话级写工具确认护栏。
- **硬件级 AEC 与免唤醒插话**：原生 Swift `AVAudioEngine`（`VoiceProcessingIO`）桥接进程（`HeyNoteAudioBridge`）统一接管收音与播报，外放 + USB 麦下支持免唤醒直插话（`1.2 s` Pre-roll）、播报打断保留 `[被打断]` 上下文、音频主循环异常退避自愈与 `3.5 s` 停流看门狗（异常时优雅回退 `sounddevice`）。
- **流式语音输出与离线兜底**：`Doubao Seed-TTS 3.0` 双向 WebSocket（唤醒与追问窗提前预热，首块 6 字即播，`24 kHz` 单声道 `int16` PCM，异常回退 HTTP PCM → 可选本地 `NeuTTS` → macOS `say`），外加 **11 条本地缓存提示音**（`<30 ms`，0 token）与默认关闭的脱敏逐轮性能监测（[`Docs/PERFORMANCE.md`](Docs/PERFORMANCE.md)）。
- **原生 macOS 常驻壳**：PyObjC `NSStatusBar` 菜单栏应用（`HeyNote.app`，`LSUIElement=true`），含 8 态图标、非抢占焦点悬浮小胶囊、全局热键（`⌥ Space` / `⌥ D` / `⌥ K`）、登录自启 LaunchAgent（含 `Dock` 就绪等待、`8 s` 稳定延迟、3 次重试与 `1.5 s` 兜底启动）、无痕剪贴板注入与划词读取（`AX` 零剪贴板 / `⌘C`）。

### 模型架构（什么模型处理什么）

![hey-note 端到端模型流水线与降级链](Docs/assets/model-architecture-light.svg)

| 模型 / 组件 | 运行域与体积 | 负责处理什么 | 触发 / 降级策略 |
| :--- | :--- | :--- | :--- |
| **Apple VoiceProcessingIO** | 本地系统 DSP · `16k/24k` · `0` token | 硬件级全双工回声消除（扣除扬声器播报声，支持 `1.2 s` Pre-roll 免唤醒插话） | 全程常驻；不可用时回退 `SoundDeviceAudioIO` |
| **WenetSpeech 3.3M KWS** | 本地 `sherpa-onnx` · `36 MB` int8 · `0` token | 流式唤醒词（「你好露西」）与播报硬打断（另备 `19 MB` GigaSpeech 英文模型） | 待机与播报态常驻；二段 `idle_vad + SenseVoice` 兜底 |
| **Silero VAD × 4** | 本地 ONNX · `632 KB` · `0` token | 语音活动检测与分场景静音判停（对话 / 听写 / 插话 / 待机兜底） | 按状态机当前状态自动切换 |
| **SenseVoice-small int8** | 本地 `sherpa-onnx` · `229 MB` · `40–90 ms` · `0` token | 离线中/英/日/韩/粤混说 STT + 待机二段中文唤醒词复核（可选自备 `TinyASR`） | VAD 捕获语音段后立即执行 |
| **DeepSeek (`deepseek-flash`)** | 云端 SSE API · 首块 `0.6–1.5 s` | 开放问答、最多 5 轮 ReAct 工具规划（默认 16、含可选最多 20 内置工具 + MCP）、按需深度思考 | 仅快路由未命中或复合多步任务触发 |
| **DeepSeek（润色模式）** | 云端 API · `≥8` 字触发 | 4 场景去口癖润色（`chat` / `notes` / `code` / `general`），附 `vocabulary.json` 词表提示 | 少于 8 字跳过 LLM，仅做本地词表纠错 |
| **Doubao Seed-TTS 3.0** | 云端 WS/HTTP · `24 kHz` int16 PCM | 自然中英混读流式语音合成，支持菜单栏热切音色 | 双向 WS → HTTP 原生 PCM → 可选本地 `NeuTTS` → macOS `say` |
| **快路由规则 + 词表** | 确定性规则 · `<1 ms` · `0` token | 秒开 App/网址/目录、调音量、查时间、速记、听写、撤回、休眠 | 始终先于云端 LLM 执行 |
| **本地提示音与降级链** | 预缓存 PCM · `<30 ms` / `115 ms` · `0` token | 11 条本地短语音反馈 + `115 ms` 合成开麦柔音 | 同步走 `audio_io` 播放，避免自触发 VAD |

**四路 Silero VAD 分流参数**（共用 `models/silero_vad.onnx`，`632 KB`）：

| 实例名 | 触发阈值 | 静音判停 | 时长约束 | 适用场景 |
| :--- | :---: | :---: | :--- | :--- |
| `vad` | `0.55` | `0.60 s` | 默认 / `≤20 s` | 普通对话与 8 秒追问窗口 |
| `dictate_vad` | `0.55` | `1.40 s` | 默认 / `≤45 s` | 语音听写（`⌥ D`）与 Obsidian 长速记 |
| `barge_vad` | `0.65` | `0.40 s` | `≥0.20 s`（`RMS ≥0.012`） | 播报满 `0.35 s` 后的免唤醒插话（`1.2 s` Pre-roll） |
| `idle_vad` | `0.50` | `0.45 s` | `≥0.20 s` / `≤3.5 s` | 待机二段中文唤醒兜底 |

## 仓库结构

```text
hey-note/
├── .env.example              # 环境变量模板（仅占位符）
├── .gitignore                # 排除 .env、memory.md、vocabulary.json、custom_tools.json、models/、HeyNote.app/ 等
├── AGENTS.md                 # 多 Agent 协作与项目硬红线说明
├── commands.example.yaml     # 可配置零延迟指令表模板（应用/网址/目录/安全动作）
├── custom_tools.example.json # 本地 CLI 工具（shell=False）与 stdio MCP 扩展模板
├── memory.example.md         # 本地个人记忆模板
├── vocabulary.example.json   # Hex v6 兼容词表模板
├── LICENSE                   # PolyForm Noncommercial License 1.0.0（商用需授权）
├── pyproject.toml            # 依赖与 CLI 入口
├── uv.lock                   # 锁定依赖版本
├── README.md                 # 英文首页说明
├── README.zh-CN.md           # 中文首页说明
├── Docs/
│   ├── ARCHITECTURE.md       # 唯一架构真源与跨端 OS 适配契约
│   ├── SETUP.md              # 人类与 AI Agent 双用安装配置指南（API Key、TTS/STT 切换、权限）
│   ├── PERFORMANCE.md        # 默认关闭的脱敏逐轮性能监测说明
│   ├── architecture.html     # 零外部依赖交互式架构与模型视图（本地 / GitHub Pages）
│   ├── assets/               # 系统与模型架构 SVG 图
│   ├── ROADMAP.md            # v0.3 基线与后续演进路线
│   └── knowledge/            # 实战复盘文章与可复用 Agent 蓝图
├── hardware/
│   └── cores3-walkie/        # 可选 ESP32-S3 手持对讲机固件（PlatformIO）
├── scripts/
│   ├── audio_bridge.swift    # 原生 Swift AVAudioEngine VoiceProcessingIO AEC 桥
│   ├── authorize_light.py    # 可选 Home Assistant OAuth → Keychain 配对脚本
│   ├── build_app.py          # 构建 ad-hoc 签名 HeyNote.app 与 HeyNoteAudioBridge
│   ├── download_models.py    # 下载本地 Sherpa-ONNX 模型并生成唤醒词表
│   ├── eval_user_agent.py    # 18 场景端到端评测套件
│   ├── generate_voice_cues.py # 预生成 11 条本地提示音缓存
│   ├── self_test.py          # 离线自测（本地资源齐备后加 --strict 跑全量）
│   ├── test_*.py             # 专项离线单测（双模态、P0/P1、词表、TinyASR、NeuTTS、网关）
│   └── replay_*.py           # 离线回放（打断/停顿/性能）
└── src/hey_note/
    ├── agent.py / llm.py / tools.py / extensions.py / mcp_client.py
    ├── app.py / interaction.py / turn_playback.py / turn_pause.py / semantic_pause.py
    ├── quick_panel.py / markdown_render.py / menubar.py / hud.py / hotkeys.py / autostart.py
    ├── audio_bridge.py / input_injector.py / wake_vad.py / stt.py / tts.py / voice_cues.py / sounds.py
    ├── router.py / commands.py / reminders.py / obsidian_note.py / polish.py / vocab_learner.py
    └── config.py / memory.py / system_tools.py / performance.py / device_gateway.py / home_assistant.py / web_tools.py
```

## 快速开始（macOS Apple Silicon）

> **首次配置或交给 AI Agent 自动安装？** 请直接看 [`Docs/SETUP.md`](Docs/SETUP.md)，包含前置依赖、API Key 获取与降级说明、TTS/STT 切换（`Doubao` / `NeuTTS` / `macOS say`、`SenseVoice` / `TinyASR`）及 macOS 权限授权步骤。也可以直接对你的 AI Agent 说：*“请读取 `Docs/SETUP.md`，帮我在这台 Mac 上安装并配置 `hey-note`。”*

1. **安装依赖**：
   ```zsh
   uv sync
   ```
2. **下载本地 Sherpa-ONNX 模型**（保存在已忽略的 `models/` 目录）：
   ```zsh
   uv run python scripts/download_models.py
   ```
3. **配置 API Key 与可选参数**：
   ```zsh
   cp .env.example .env && chmod 600 .env
   ```
   在 `.env` 中填入 `DOUBAO_SPEECH_API_KEY` 与 `DEEPSEEK_API_KEY`（严禁提交 `.env`）。常用可选配置包括 `DICTATION_POLISH_ENABLED`、`DICTATION_POLISH_MIN_CHARS`、`VOCABULARY_PATH`、`MEMORY_PATH`、`OBSIDIAN_INBOX_PATH`、`OBSIDIAN_NOTE_FORMAT`、`VAD_MIN_SILENCE_SEC`、`ENABLE_BILINGUAL_WAKE_FALLBACK`、`CUSTOM_TOOLS_PATH` 等。
4. **预生成本地提示音**（可选，需 `DOUBAO_SPEECH_API_KEY`）：
   ```zsh
   uv run python scripts/generate_voice_cues.py
   ```
5. **运行验收测试**：
   ```zsh
   uv run python scripts/self_test.py
   uv run python scripts/self_test.py --strict
   uv run python scripts/eval_user_agent.py
   ```
   默认运行 `self_test.py` 会自动跳过尚未准备好的本地可选资源（`models/`、`assets/voice_cache/`、`HeyNoteAudioBridge`）；全部就绪后加 `--strict` 可跑严格全量验收。其余专项测试见 `scripts/test_*.py` 与 `scripts/replay_*.py`。
6. **命令行运行或构建启动菜单栏应用**：
   ```zsh
   uv run hey-note
   ```
   ```zsh
   uv run python scripts/build_app.py && open HeyNote.app
   ```
   > 仅在修改 Swift 源码时才运行 `scripts/build_app.py`；重签名会导致 macOS 辅助功能与全局快捷键权限失效。运行日志位于 `~/Library/Logs/hey-note.log`。

## 语音指令与菜单栏功能

| 指令 / 快捷键 | 行为 |
| :--- | :--- |
| `你好露西` | 本地唤醒词 → `<30 ms` 缓存提示语「我在，你说。」（`0` token） |
| `打开 Obsidian / ChatGPT / Antigravity` | 本地秒开或聚焦应用（`0` API 费用），保留 `8 s` 追问窗 |
| `现在几点了` / `今天几月几号` | 本地系统时间即时回复（`0` LLM 费用） |
| `5分钟后提醒我喝茶` / `下午五点提醒我开会` / `我还有什么提醒` | 本地持久化定时提醒（`reminders.json`，空闲播报 + HUD + 菜单栏取消） |
| `把音量调到 40` / `音量调大` / `静音` / `取消静音` | 单次 `osascript` 音量控制（`0` LLM 费用） |
| `认真想想……` / `深度思考……` | 单轮按需开启 DeepSeek 深度思考 |
| `ubiquitous 怎么读` | 简短口语释义 + 中英双语发音 |
| `帮我输入 明天三点开会，然后发出去` | 长句按需润色、保留原剪贴板粘贴并回车发送 |
| `帮我在终端中输入……` | 强制 `send=False`，绝不擅自执行命令 |
| `语音输入` / `帮我输一段文字` | 进入长停顿听写模式（`1.4 s` 停顿，最长 `45 s`） |
| `我选中的这个词怎么读` / `翻译选中的内容` | 无痕 `⌘C` 读取选中文本并交 DeepSeek 解答 |
| `速记 ……` / `记一条笔记 ……` / `记笔记` | 写入 Obsidian Markdown 收件箱或每日笔记 |
| `翻一下最近关于某主题的笔记` | 搜索近 1–30 天 Obsidian 笔记 |
| `把我选中的英文翻译成中文，记进今天笔记，再打开 Obsidian` | 多步 ReAct 自主工具链执行 |
| `发送` / `帮我发出去` | 按下 `Return`（或菜单栏切换的 `⌘+Return`） |
| `撤回` / `撤销` / `撤回重说` | 四重护栏保护的单次 `⌘Z` 撤回（25s / 未发送 / 非终端 / 同窗口） |
| `退出` / `退出输入` / `退出记录` / `退下` | 安静回到待机（`0` API 费用） |
| `清空记忆` | 重置滚动对话历史 |
| `⌥ Space`（全局） | 唤醒/切换聆听、打断播报或取消监听 |
| `⌥ D`（全局） | 立即进入当前输入框长句听写模式 |
| `⌥ K`（全局，`PANEL_HOTKEY`） | 唤出/隐藏原生 QuickPanel 纯文字对话窗（零 TTS、上下文 Chip、`Esc` 恢复焦点、`⌘M` 语音输入、`⌘.` 取消、`⌘S` 存笔记、`⌘⇧C` 复制、`⌘N` 新会话、按需朗读） |

菜单栏提供：**显示悬浮小胶囊**、**免唤醒直插话（硬件 AEC）**、**语音输入自动润色（DeepSeek）**、**开麦提示音**、**切换音色**、**待触发提醒列表**、**语音速记到 Obsidian**、**打开速记文件**、**编辑指令表（commands.yaml）**、**编辑个人记忆（memory.md）**、**重载配置（指令表 / 工具 / 记忆）**、**开机自动启动**。

## 扩展、指令表与 MCP

- 将 `commands.example.yaml` 复制为 `commands.yaml`（已忽略）：无需改 Python 即可扩展零延迟应用别名（自动同步菜单栏与 `open_app` 白名单）、`http/https` 网址、本地目录与白名单安全系统动作（禁任意 Shell）。
- 将 `custom_tools.example.json` 复制为 `custom_tools.json`（已忽略）：支持接入本地 CLI 工具（强制 `shell=False`）与纯标准库实现的 stdio JSON-RPC 2.0 MCP 服务器（强制 `allow_tools` 白名单，默认 `risk_level: "confirm"`）。
- 所有 `confirm` 级工具执行前强制进入 45 秒语音确认闸门（`确认` / `取消`），修改配置后点击菜单栏「重载配置」即时生效。

## 可选与实验性集成

以下集成**默认全部关闭**，不影响核心 macOS 桌面语音与 QuickPanel 开箱使用：

- **可插拔本地 STT（`TinyASR`）与本地 TTS（`NeuTTS Mini 1`）**：通过 `.env`（`STT_PROVIDER=tinyasr`、`TTS_PROVIDER=neutts`）按需启用。`TinyASR` 所需动态库与模型（`libtinyasr.dylib`、`.tzf`、`silero_vad.onnx`）需**用户自行准备，仓库不随附**（上游为 `GPL-3.0-or-later` 协议）；`NeuTTS` 模型权重与可选 `.mtv` 克隆音色同样由用户自备。
- **Home Assistant 单灯控制**：可选本机 `127.0.0.1:8123` OAuth + macOS Keychain 集成（`HA_LIGHT_ENTITY_ID` + `scripts/authorize_light.py`），未配置时默认禁用。
- **手持硬件网关（`hardware/cores3-walkie` 与 PaperColor 离线 WAV 同步）**：可选局域网 `UDP 4215` 发现 / `WS 8790` HMAC 鉴权网关（`device_gateway.py`），用于 ESP32-S3 对讲手持机与墨水屏离线录音上传/每日摘要。烧录前请将 `hardware/cores3-walkie/include/device_config.example.h` 复制为 `device_config.h`（已忽略）。
- **网页阅读与归档（`AWR` MCP 与 `W2K` CLI）**：可选对接外部 `agent-web-reader` 工具（`AWR_CLI_PATH`、`W2K_CLI_PATH`、`W2K_OUTPUT_DIR`）。未配置或未安装时禁用；网页结果会自动标记 `untrusted_content: true` 并触发会话级写工具确认护栏。

## 文档与演进路线

- [Docs/SETUP.md](Docs/SETUP.md) — 人类与 AI Agent 双用安装配置指南（API Key、TTS/STT 切换、macOS 权限）。
- [Docs/architecture.html](Docs/architecture.html) — 零外部依赖交互式系统架构与模型流水线视图（本地打开或 GitHub Pages 托管）。
- [Docs/ARCHITECTURE.md](Docs/ARCHITECTURE.md) — 唯一架构真源、四级漏斗、七态状态机、跨端 OS 适配契约与 11 条实战不变量。
- [Docs/PERFORMANCE.md](Docs/PERFORMANCE.md) — 默认关闭的脱敏逐轮性能监测说明。
- [Docs/knowledge/building-hey-note.md](Docs/knowledge/building-hey-note.md) — 实战复盘文章（含 7 个真机踩坑与反转、模型分工思考及硬件演进）。
- [Docs/knowledge/README.md](Docs/knowledge/README.md) — 知识库与可复用 Agent 蓝图导航。
- [Docs/ROADMAP.md](Docs/ROADMAP.md) — `v0.3` 基线与后续演进计划。

## 协议与商业授权

Copyright © 2026 leoyang1984. All rights reserved.

本项目采用 [PolyForm Noncommercial License 1.0.0](LICENSE) 协议：

- **个人与非商业使用**：个人学习、实验、自用项目及非营利组织均可免费使用与修改。
- **商业使用**：未经书面授权，**禁止任何形式的商业用途**。

如需商业授权或企业合作，请通过 [GitHub Issues](https://github.com/leoyang1984/hey-note/issues) 或 [GitHub 主页（@leoyang1984）](https://github.com/leoyang1984) 联系。
