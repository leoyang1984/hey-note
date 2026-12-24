# Hey Note 后续开发计划（Roadmap）

本文档记录 `hey-note` 在 `v0.1` 跑通后的分阶段演进路线与验收标准。

## 设计原则

1. **经济**：高频动作（唤醒、VAD、STT、打开 App、语音速记、剪贴板输入）坚持纯本地零 API 费用；云端仅用于短句问答、按需润色与自然发声。
2. **简约**：不堆砌重型框架或常驻浏览器/数据库，保持常驻内存轻巧，适配 16 GB Apple Silicon。
3. **优雅**：默认隐身在菜单栏，按需出现轻量反馈；用轻提示音代替冗余寒暄；严格保护剪贴板与用户隐私。
4. **开放可扩展**：指令表、工具白名单、个人记忆均采用透明可读的本地文本配置（YAML / Markdown）。

---

## 当前基线（v0.1 已实现）

- [x] 本地 `"hey note"` 关键词唤醒（`sherpa-onnx` GigaSpeech KWS `3.3M`）
- [x] `Silero VAD` 静音判停（普通指令 `0.85s` / 长段听写 `1.4s`）
- [x] 本地 `SenseVoice-small int8` 语音识别（M1 实测约 `35–55 ms`）
- [x] 本地零延迟快路由：`Obsidian` / `ChatGPT` / `Antigravity` 启动（含谐音模糊匹配 + `[[OPEN:...]]` 双层兜底）
- [x] `DeepSeek deepseek-flash` 直连流式对话（默认关闭思考模式）+ 截断记忆
- [x] `Doubao Seed-TTS 3.0` 双向 WebSocket 增量流式播放（`wss://.../streaming-input`）+ 并行建连 + HTTP PCM / macOS `say` 自动回退
- [x] macOS 硬件级回声消除 AEC（`AVAudioEngine` `VoiceProcessingIO` Swift 桥接）+ `0.8s` Pre-roll 免唤醒词直接插话打断
- [x] macOS 顶部菜单栏常驻应用（`HeyNote.app`）+ 6 种 SF Symbol 状态图标
- [x] 无痕剪贴板语音输入与发送（支持 `输入 ... 并发送`、`语音输入` 长听写、`发送` 及 `Return` / `⌘+Return` 切换）
- [x] 极简非激活悬浮小胶囊 HUD（`NSPanel` 玻璃胶囊，实时显示聆听/听写/思考/播报字幕与完成提示）
- [x] 全局快捷键（`⌥ Space` 唤醒/打断切换、`⌥ D` 一键语音输入，`CGEventTap` 吞掉按键防误输入）
- [x] 菜单栏一键开关开机自启（macOS `LaunchAgent`，含外部硬盘挂载等待）
- [x] 场景化语音输入去口癖润色（复用 `hex-config` 四场景 Prompt、`<8` 字跳过、反词表抢词 + 兼容 Hex v6 `vocabulary.json`）
- [x] 划词即问（无痕备份/还原完整剪贴板，`Cmd+C` 读取选区直接提问 DeepSeek）
- [x] 一句话语音速记直写 Obsidian Markdown（支持固定收件箱或 `{date}` 每日笔记模板）

---

## Phase 1：交互手感收口（桌面原生体验）

目标：让“活在电脑上”的感知更清晰、更顺手，不依赖盯着右上角小图标。

### 1.1 极简“灵动小胶囊”悬浮提示 HUD + 全局快捷键（已完成）
- **状态**：已实现 `src/hey_note/hud.py` 与 `src/hey_note/hotkeys.py` 并集成到 `HeyNote.app`（`⌥ Space` / `⌥ D` + 实时字幕与完成 Toast，不抢占焦点）。

### 1.2 开机自动静默驻留 + 可配置指令表（`commands.yaml`）
- **状态**：开机自启（`src/hey_note/autostart.py` + 菜单栏开关）**已完成**；`commands.yaml` **待实现**。
- **痛点**：需要手动启动 `HeyNote.app`；新增常用应用、网站或系统指令需改 Python 代码。
- **方案**：
  - 提供一键安装/卸载 macOS `LaunchAgent`（`~/Library/LaunchAgents/com.local.heynote.plist`）并在菜单栏增加“开机自启”开关。
  - 新增本地 `commands.yaml`（仓库提供 `commands.example.yaml`），支持用户自定义：
    - 应用别名与启动项
    - 常用网址快速打开
    - 安全系统动作（调高/调低音量、静音、锁屏、打开指定目录）
- **验收标准**：
  - 重启 Mac 后菜单栏自动出现图标，无需手工开终端。
  - 修改 `commands.yaml` 后在菜单栏点“重载配置”立即生效，无需改源码。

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
- **状态**：**已完成**——已实现声明式 `ToolRegistry`（13 个内置原子工具、动态能力清单生成、`read / write / confirm` 风险闸门 + 端到端语音确认/取消交互）、`custom_tools.json` 安全命令扩展（`shell=False`）、纯标准库 stdio `MCP` 客户端（`allow_tools` 白名单 + 默认 `confirm` 保护 + 菜单栏热重载）以及多变体 KWS + 双语 `SenseVoice` 唤醒兜底。

### 4.2 极简纯文本个人记忆（`memory.md`）
- **方案**：
  - 维护一份本地可编辑的 `memory.md`（不引入向量数据库），记录常用术语、项目别名、回复偏好与个人路径，启动时加载并支持语音触发重载。
- **验收标准**：
  - 用户可直接用 Obsidian 或编辑器修改记忆内容，完全透明可控。

### 4.3 大脑按需切换（快问 vs 深度想）
- **方案**：
  - 默认 `deepseek-flash`（关思考、极速极低价）。
  - 当用户说“认真想想……”或“仔细分析一下……”时，仅该轮临时开启思考模式，回答完毕自动恢复极速模式。
- **验收标准**：
  - 日常对话延迟不受影响，复杂问题可获得更严谨的回答。

---

## 推荐推进顺序

1. **第一优先（体验收口）**：`1.1 灵动小胶囊 + 全局快捷键` → `1.2 开机自启 + commands.yaml`
2. **第二优先（日常高频）**：`2.1 语音输入润色开关` → `2.2 划词即问` → `2.3 Obsidian 语音速记`
3. **第三优先（底层极致）**：`3.1 硬件级回声消除 AEC` → `3.2 豆包双向 WebSocket`
4. **第四优先（长期扩展）**：`4.1 工具白名单 / MCP` → `4.2 memory.md` → `4.3 按需深度思考`
