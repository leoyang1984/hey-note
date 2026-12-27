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
- [x] 菜单栏一键开关开机自启（macOS `LaunchAgent`：等待 `Dock` 就绪 + `8s` CoreAudio 稳定延迟 + 3 次日志就绪重试 + 半启动残留清理，配合 `menubar.py` `1.5s` `ensureLaunched` 幂等兜底）
- [x] 菜单栏音色热切换（小何 3.0 / 玲玲 3.0 / 女声 3.0）与分音色 PCM 提示音缓存（切换后仍保持 `<30ms` 零延迟与音色一致）
- [x] CoreS3 手持对讲机局域网网关（`device_gateway.py`：`UDP 4215` 自动发现 + `WS 8790` HMAC 鉴权，复用同一套识别 / 快路由 / DeepSeek / Obsidian 链路）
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

### 3.3 语音交互性能与灯控（A1–A4）

以下四项已在开发分支 `feature/ha-light` 完成。采集和导出方法见[逐轮性能监测说明](PERFORMANCE.md)。

#### A1　逐轮性能监测（已完成，`c184924`）

- 菜单栏可按需开启监测并导出脱敏 JSON，记录识别、路由、模型、工具和音频播放等阶段。监测默认关闭。
- 离线回放覆盖 100 轮，验证了计时、关闭监测时行为一致，以及取消、超时和回退。真人测试记录 25 轮，其中 21 轮进入识别。识别耗时中位数为 67.7 毫秒，本地路由耗时中位数为 0.076 毫秒。
- 初次测试的 12 次灯控中有 3 次因误识别进入模型路径，仅等待工具指令就花了 3.13～6.22 秒。灯控确认后到首次写入缓存回复仅用了 0.22～1.94 毫秒。普通问答只有 1 条样本，程序收句到首次写入音频为 3.74 秒。

#### A2　灯控指令容错与本地路由（已完成，`c184924`）

- 对「7顶灯」「7、顶灯」和「闭吸顶灯」等已观察到的转写形式，仅在完整、明确的灯控指令中匹配。防误触发覆盖否定、疑问、提醒、听写、速记和其他房间，模型提出的灯控操作也经过检查。
- 回放同一批真人测试文本后，灯控本地命中从 9/12 提升到 12/12，加上 1 条状态查询共 13/13。67 条防误触发测试通过，三条原先走模型的指令改由本地处理。3.13～6.22 秒是这些指令原本等待模型的时间，尚无对应的优化后真人首响对照。

#### A3　Home Assistant 灯控分段计时（已完成，`a3c76c9`）

- 分别记录授权、初次查状态、发送请求、首次匹配、状态回跳和稳定确认。保留至少 1.5 秒的稳定确认窗口。
- 真机测试共 20 次且全部成功，其中 15 次实际写入、5 次查询或目标已满足。14 次写入从发指令到确认用时 2.16～3.48 秒。
- 最慢的一次电视模式切换用时 8.02 秒。POST 用了 1.25 秒，返回约 3 毫秒后首次读到目标状态。期间发生回跳，从首次匹配到最后一段稳定窗口开始间隔 5.23 秒，随后用 1.53 秒完成确认。计时反映 Home Assistant API 可见的状态，无法确定灯具实际变化时刻。

#### A4　TTS 连接复用与模型调用前准备（已完成，`f98d57f`）

- 复用提前建立且可用的 WebSocket 会话，在后台清理过期连接。收到音频后再开启播放设备。新增模型发起请求前的准备与等待 TTS 就绪的计时，覆盖连接过期、取消和 HTTP 回退的回归测试。
- 使用真实 DeepSeek 和豆包服务，让两版交替回答同一组问题，各测 12 轮。首响从注入已识别文本到首次写入 PCM，未计入 VAD、语音识别和扬声器实际出声时间。

| 场景 | 每版样本数 | A3 首响中位数 | A4 首响中位数 |
| --- | ---: | ---: | ---: |
| 首次问答 | 6 | 1.81 秒 | 2.64 秒 |
| 连续追问 | 4 | 3.12 秒 | 4.32 秒 |
| 预热连接已过期的追问 | 2 | 4.41 秒 | 3.43 秒 |

一次过期连接对照中，路由结束到模型启动的耗时从 372 毫秒降到 1.4 毫秒，新版同轮还等了约 662 毫秒才拿到可用的 TTS 连接。整批模型首段耗时中位数由 1.23 秒变为 2.94 秒。这批样本验证了本地过期连接清理可脱离模型启动路径，普通问答的首响未显示稳定提速。

#### B　取消与播放轮次隔离（第一步已完成，开发版 fix7）

- 每轮拥有独立的取消事件。打断、静音和接手新轮时，旧轮失去音频输出权限，迟到的帧、结束和停止命令也按播放归属检查。收音线程无需等待旧模型或 TTS 工作线程结束。直接插话保留触发前的预录和随后的待处理麦克风帧。
- 播报开始后遇到流式合成故障，停止此次播放。AEC 或对讲机丢失播放完成应答时，可在预计剩余播放时长加 2 秒左右退出等待。模型工具执行前、灯控 POST 前及听写发送前检查取消。对于已发出请求或键盘事件，取消无法撤回外部动作。
- `scripts/replay_turns.py` 覆盖 1,000 组播放操作交错，以及迟到的模型文字、工具提议和结果、WS/HTTP 音频、粘贴后的取消和丢失 AEC 完成应答。真实豆包 WS 和 HTTP 各验证一次迟到帧被丢弃。实际 AEC 桥用静音 PCM 验证了 12 次打断切换，旧帧未写入桥，新轮能正常排空。
- 后续仍需用独立参考录音测量实际停声和接话首字，并在实体对讲机复测。模拟回放和静音测试只验证软件输出归属及桥接行为。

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

## Phase 5：独立分发与 `.dmg` 安装包（产品化交付）

目标：让没有 Python / `uv` / 终端背景的用户也能拖进 `/Applications` 开箱即用，并为后续正式对外发布或商业授权做好准备。

### 5.1 自包含便携包、数据目录解耦与首次引导（阶段 1 · 可免开发者账号内测）
- **独立运行时封装**：内置便携版 arm64 `python-build-standalone` + `site-packages`（约 89 MB）+ `src/hey_note` + `HeyNoteAudioBridge` 到 `HeyNote.app/Contents/Resources/`，Swift 启动器改为基于 `Bundle.main` 相对路径加载（彻底去除本机路径与开发机 Python 依赖）。
- **用户数据与 App 包分离**：运行在 `/Applications/HeyNote.app`（只读）时，将 `.env`、`memory.md`、`commands.yaml`、`reminders.json`、`vocabulary.json`、`custom_tools.json`、`models/`、`voice_cache/` 统一落盘到 `~/Library/Application Support/HeyNote/`（保留仓库开发模式覆盖开关）。
- **首次启动引导 / 设置窗口**：极简原生窗口（填写 DeepSeek / 豆包 API Key、带进度条一键下载约 266 MB 本地模型、引导授予「麦克风」与「辅助功能」权限）。
- **一键打包脚本（`scripts/build_dmg.py`）**：使用 `hdiutil` 生成拖拽安装 `.dmg`——在线按需下模型版约 **50–70 MB**（推荐），可选离线全内置模型版约 **280–310 MB**。
- **阶段验收**：在一台未安装 Python / `uv` / Homebrew 的 Apple Silicon Mac 上拖拽安装后，完成首次引导、唤醒、快路由、云端对话与硬件 AEC 插话。

### 5.2 Apple Developer ID 签名、公证与自动更新（阶段 2 · 正式公开 / 商业交付）
- **Developer ID 签名 + Hardened Runtime**：使用 Apple Developer ID 证书（`$99/年`）统一签发 `HeyNote.app` 与内嵌 `HeyNoteAudioBridge` / Python 动态库，保证同证书跨版本升级**不丢失 macOS 辅助功能权限**。
- **官方公证（Notarization）**：接入 `xcrun notarytool` 提交公证并 `stapler staple`，消除 Gatekeeper「无法验证开发者 / 已损坏」拦截。
- **可选自动更新**：后续视发布节奏接入 Sparkle 等轻量自动更新机制。

---

## 推荐推进顺序（当前剩余待办）

Phase 1–4 主线里程碑已全部完成，后续聚焦按需扩展、稳定性维护与产品化分发：

- [x] `1.1 灵动小胶囊 + 全局快捷键` / `1.2a 开机自启` / `1.2b 可配置指令表（commands.yaml）`
- [x] `2.1 语音输入润色开关` / `2.2 划词即问` / `2.3 Obsidian 语音速记`
- [x] `3.1 硬件级回声消除 AEC` / `3.2 豆包双向 WebSocket`
- [x] `3.3 A1–A4 语音交互性能与灯控`（开发分支）
- [x] `4.1 工具白名单 / MCP` / `4.2 memory.md` / `4.3 按需深度思考`
- [ ] **生态扩展（基于现有 `custom_tools.json` / MCP）**：按需接入提醒事项、日历、邮件草稿、天气、搜索等工具
- [ ] **可选增强**：终端应用强制确认发送（复用 `is_terminal_app()`）、屏幕截图多模态视觉提问
- [ ] **稳定性维护**：继续观察模型首段延迟、豆包 WebSocket 握手超时和 HTTP 回退
- [ ] **`5.1 自包含便携包与 .dmg 内测版`**：内置 Python 运行时 + `Application Support` 数据目录解耦 + 首次引导设置窗 + `scripts/build_dmg.py`
- [ ] **`5.2 Apple Developer ID 签名与公证`**：正式公开发布 / 商业授权前接入 Developer ID 签名、`notarytool` 公证及可选自动更新
