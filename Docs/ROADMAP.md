# Hey Note 后续开发计划（Roadmap）

本文档记录 `hey-note` 在 `v0.1` 跑通后的分阶段演进路线与验收标准。

## 设计原则

1. **经济**：高频动作（唤醒、VAD、STT、打开 App、语音速记、剪贴板输入）坚持纯本地零 API 费用；云端仅用于短句问答、按需润色与自然发声。
2. **简约**：不堆砌重型框架或常驻浏览器/数据库，保持常驻内存轻巧，适配 16 GB Apple Silicon。
3. **优雅**：默认隐身在菜单栏，按需出现轻量反馈；用轻提示音代替冗余寒暄；严格保护剪贴板与用户隐私。
4. **开放可扩展**：指令表、工具白名单、个人记忆均采用透明可读的本地文本配置（YAML / Markdown）。

---

## 当前基线（v0.2 已实现）

- [x] 本地 `"你好露西"` 中文拼音关键词唤醒（`sherpa-onnx` `WenetSpeech 3.3M` KWS，覆盖三声变调 `ní hǎo`）+ `SenseVoice` 二段兜底
- [x] `Silero VAD` 四路静音判停（普通对话 `0.60s` / 长段速记与听写 `1.4s` / 免唤醒插话 `0.4s` / 待机兜底 `0.45s`）
- [x] 本地 `SenseVoice-small int8` 语音识别（M1 实测约 `40–90 ms`）
- [x] 本地零延迟快路由：`Obsidian` / `ChatGPT` / `Antigravity` 启动、查时间、调音量/静音、一句话速记/输入、`退出`/休眠秒回待机（带误触发防护）
- [x] `DeepSeek deepseek-flash` 直连流式对话（默认关思考极速模式，支持 `认真想想/深度思考` 按需开启思考）+ 安全截断记忆
- [x] `Doubao Seed-TTS 3.0` 双向 WebSocket 增量流式播放（追问预热 + 6 字首块流式 + HTTP PCM / macOS `say` 自动回退）+ **10 条本地预缓存小何 3.0 PCM 提示音**（`<30ms`、0 token）+ 轻柔合成开麦提示音（`READY_TONE_ENABLED` + 菜单栏开关，盲操听音开口）
- [x] macOS 硬件级回声消除 AEC（`AVAudioEngine` `VoiceProcessingIO` Swift 桥接）+ `0.8s` Pre-roll 免唤醒词直接插话打断 + `3.5s` 卡死看门狗
- [x] macOS 顶部菜单栏常驻应用（`HeyNote.app`）+ 7 态 SF Symbol 图标 + 非激活悬浮小胶囊 HUD
- [x] 无痕剪贴板语音输入与发送（支持 `输入 ... 然后发出去`、`语音输入` 长听写、`发送`、物理修饰键释放等待、确定性防误发送护栏及 `Return` / `⌘+Return` 切换）
- [x] 四重护栏语音听写撤回（`撤回` / `撤回重说` 发送单次 `⌘Z`：校验 25s 时间窗、未发送状态、前台 App 一致、非终端窗口，成功消费后防连撤）+ `undo_last_input` 工具（支持“改成……”连招）及本地听写/撤回同步进对话记忆
- [x] 全局快捷键（`⌥ Space` 唤醒/打断切换、`⌥ D` 一键语音输入，`CGEventTap` 吞掉按键防误输入）
- [x] 菜单栏一键开关开机自启（macOS `LaunchAgent`，含外部硬盘挂载等待）
- [x] 场景化语音输入去口癖润色（复用 `hex-config` 四场景 Prompt、`<8` 字跳过、反词表抢词 + 兼容 Hex v6 `vocabulary.json` + ASCII 命令不补中文句号）
- [x] 划词即问（无痕备份/还原完整剪贴板，`Cmd+C` 读取选区直接提问 DeepSeek）
- [x] 一句话与长停顿语音速记直写 Obsidian Markdown（支持固定收件箱、`{date}` 每日笔记模板与 `heading` 格式）
- [x] 声明式 `ToolRegistry`（15 个内置原子工具 + 多步自主规划 + 动态能力边界）+ `custom_tools.json` / stdio MCP 扩展槽 + `confirm` 语音确认闸门
- [x] 本地定时语音提醒（`reminders.py` + `reminders.json` 持久化、快路由 + `manage_reminder` 工具、空闲开口播报防打断、菜单栏「待触发提醒」可查看与取消）
- [x] 可配置本地指令表（`commands.yaml` + `commands.example.yaml` 模板）：自定义 App 别名、常用网址、`~` 目录与安全系统动作白名单，支持菜单栏编辑与热重载（同步 `open_app` 工具白名单）
- [x] 极简纯文本个人记忆（`memory.md` + 菜单栏编辑/热重载）与按需深度思考切换（`认真想想...`）

---

## Phase 1：交互手感收口（桌面原生体验）

目标：让“活在电脑上”的感知更清晰、更顺手，不依赖盯着右上角小图标。

### 1.1 极简“灵动小胶囊”悬浮提示 HUD + 全局快捷键（已完成）
- **状态**：已实现 `src/hey_note/hud.py` 与 `src/hey_note/hotkeys.py` 并集成到 `HeyNote.app`（`⌥ Space` / `⌥ D` + 实时字幕与完成 Toast，不抢占焦点）。

### 1.2 开机自动静默驻留 + 可配置指令表（`commands.yaml`）（已完成）
- **状态**：**已完成**——已实现开机自启（`src/hey_note/autostart.py` + 菜单栏开关）与 `commands.yaml` 可配置指令表（`src/hey_note/commands.py` + `commands.example.yaml`），支持应用别名、http/https 网址、`~` 目录与安全系统动作白名单，接入菜单栏编辑与热重载并同步 `open_app` 工具枚举。

---

## Phase 2：高频生产力咬合（Obsidian / ChatGPT / Antigravity）

目标：围绕日常写作、提问和编程工作流，补齐 3 个最高频能力。

### 2.1 语音输入“去口癖 + 自动加标点”可选润色开关（已完成）
- **状态**：已实现 `src/hey_note/polish.py` 并集成到 `_perform_injection()` 与菜单栏开关，复用 `hex-config` 的四场景路由（`chat` / `notes` / `code` / `general`）、`<8` 字短句零延迟跳过、严格人称边界与反词表抢词约束，并兼容 Hex v6 `vocabulary.json`。

### 2.2 “划词即问”上下文感知（已完成）
- **状态**：已在 `src/hey_note/input_injector.py` 实现全类型剪贴板快照/还原 + `read_selected_text()`，在 `router.py` 与 `app.py` 接入选区意图识别与流式播报回答。

### 2.3 一句话“语音速记”直写 Obsidian（已完成）
- **状态**：已实现 `src/hey_note/obsidian_note.py`（默认安全落盘 `~/Documents/HeyNote-Inbox.md`，支持 `.env` 配置 `OBSIDIAN_INBOX_PATH` 及 `{date}` 每日笔记模板），支持一句话直写和菜单栏 `语音速记到 Obsidian` 长段速记模式。

---

## Phase 3：底层双工与延迟极致优化

目标：在 M1 16 GB 机器上把交互延迟与打断体验逼近原生商业实时助手。

### 3.1 macOS 硬件级回声消除 AEC（免唤醒词直接插话）（已完成）
- **状态**：已实现 `scripts/audio_bridge.swift`（`AVAudioEngine` + `VoiceProcessingIO`）与 `src/hey_note/audio_bridge.py`，支持 `0.8s` Pre-roll 免唤醒直接插话与菜单栏实时开关（未就绪时自动回退至 `sounddevice`）。

### 3.2 豆包 TTS 3.0 双向 WebSocket 流式接入（已完成）
- **状态**：已实现 `DoubaoBidiWebSocketSession`（并行建连 + 增量文本实时推送，连接异常时自动回退 HTTP 原生 PCM / macOS `say`）。

---

## Phase 4：开放扩展能力（个人语音外壳）

目标：保持极简核心的同时，提供清晰、可控的长期扩展边界。

### 4.1 开放工具与技能白名单（本地脚本 / MCP 轻量接入）
- **状态**：**已完成**——已实现声明式 `ToolRegistry`（15 个内置原子工具、动态能力清单生成、`read / write / confirm` 风险闸门 + 端到端语音确认/取消交互）、`custom_tools.json` 安全命令扩展（`shell=False`）、纯标准库 stdio `MCP` 客户端（`allow_tools` 白名单 + 默认 `confirm` 保护 + 菜单栏热重载）以及多变体 KWS + 双语 `SenseVoice` 唤醒兜底。

### 4.2 极简纯文本个人记忆（`memory.md`）
- **状态**：**已完成**——已实现 `src/hey_note/memory.py`（默认读取根目录 gitignored `memory.md`，提供 `memory.example.md` 模板，`1200` 字符上限保护，支持 `MEMORY_PATH` 环境变量与菜单栏编辑/一键热重载）。

### 4.3 大脑按需切换（快问 vs 深度想）
- **状态**：**已完成**——日常默认 `deepseek-flash` 关思考极速模式；检测到「认真想想 / 仔细分析 / 深度思考」等触发词时，仅该轮临时开启思考模式并同步播报本地缓存 `working` 过渡音，答完自动恢复极速模式。

---

## 推荐推进顺序（当前剩余待办）

Phase 1–4 主线里程碑已全部完成，后续聚焦按需扩展与稳定性维护：

- [x] `1.1 灵动小胶囊 + 全局快捷键` / `1.2a 开机自启` / `1.2b 可配置指令表（commands.yaml）`
- [x] `2.1 语音输入润色开关` / `2.2 划词即问` / `2.3 Obsidian 语音速记`
- [x] `3.1 硬件级回声消除 AEC` / `3.2 豆包双向 WebSocket`
- [x] `4.1 工具白名单 / MCP` / `4.2 memory.md` / `4.3 按需深度思考`
- [ ] **生态扩展（基于现有 `custom_tools.json` / MCP）**：按需接入提醒事项、日历、邮件草稿、天气、搜索等工具
- [ ] **可选增强**：终端应用强制确认发送（复用 `is_terminal_app()`）、屏幕截图多模态视觉提问
- [ ] **稳定性维护**：豆包双向 WS 偶发握手超时优化（硬件 AEC `config_changed` 进程内自动恢复已修复）
