# AGENTS.md — hey-note

macOS Apple Silicon 轻量化全双工本地语音助手（当前唤醒词：「你好露西」）。架构真源与知识库见 `Docs/ARCHITECTURE.md` / `Docs/knowledge/README.md`，演进计划见 `Docs/ROADMAP.md`。

## 目录结构
- `src/hey_note/`：`app.py`（主状态机/AEC 音频循环/热重载）、`interaction.py`（双模态 I/O 解耦契约）、`quick_panel.py` & `markdown_render.py`（原生 `⌥ K` QuickPanel 与 Markdown 渲染）、`router.py`（零延迟本地快路由）、`agent.py`（多步 ReAct 规划与语音确认闸门）、`llm.py`（DeepSeek 流式 + 按需深度思考）、`tools.py`（默认 16 个、含可选最多 20 个内置原子工具与 `ToolRegistry`）、`reminders.py`（本地语音定时提醒）、`commands.py`（`commands.yaml` 可配置指令表）、`extensions.py` & `mcp_client.py`（`custom_tools.json` 与 stdio MCP）、`memory.py`（`memory.md` 加载）、`vocab_learner.py`（3 层自进化词表学习器）、`stt.py`（SenseVoice / 可选 BYO TinyASR）、`tts.py`（Doubao 双向 WS / 可选 NeuTTS + HTTP 回退）、`voice_cues.py`（11 条本地缓存 PCM 提示音）、`audio_bridge.py`（Swift AEC 桥接）、`input_injector.py`（无痕剪贴板/输入/AX 划词）、`polish.py`（四场景去口癖润色）、`device_gateway.py`（可选 CoreS3 / PaperColor 局域网网关）、`home_assistant.py`（可选单灯控制）、`web_tools.py`（可选 AWR/W2K 网页工具）、`performance.py`（默认关闭的脱敏逐轮监测）、`menubar.py` / `hud.py` / `hotkeys.py` / `autostart.py`（菜单栏、小胶囊、快捷键、自启）。
- `scripts/`：`self_test.py`（离线自测，支持 `--strict`）、`test_*.py`（专项单测）、`replay_*.py`（离线回放）、`eval_user_agent.py`（18 场景端到端评测）、`download_models.py`（模型与 `hey_note_keywords.txt` 生成）、`generate_voice_cues.py`（生成本地提示音）、`authorize_light.py`（可选 HA 配对）、`build_app.py` & `audio_bridge.swift`（原生壳与硬件 AEC 桥接）。

## 硬红线
- **严禁重签名误操作**：仅修改 Python 代码或配置时，**禁止运行 `scripts/build_app.py`**（重签名 `HeyNote.app` 会让 macOS「设备控制和数据访问」辅助功能与全局快捷键权限失效）。仅在改动 Swift 源码（`audio_bridge.swift` 或启动器）时才重建。
- **严禁覆盖/打印/入库本地运行时文件**：`.env`、`memory.md`、`commands.yaml`、`reminders.json`、`vocabulary.json`、`custom_tools.json`、`models/`、`assets/voice_cache/`、`HeyNote.app/`、`bin/`、`.venv/`。
- **Git 规范**：默认分支 `main`；修改前先 `git fetch && git status`；提交前确保通过隐私钩子，禁止 `--no-verify`。
- **隐私约束**：跟踪文件中禁止硬编码个人绝对路径、真实 API Key 或私有笔记路径。

## 常用验证与重启命令
- 离线自测：`uv run python scripts/self_test.py`
- 端到端评测：`uv run python scripts/eval_user_agent.py`
- 重生本地提示音（改动 `VOICE_CUES` 后）：`uv run python scripts/generate_voice_cues.py`
- 重启生效（不重签名）：先温和结束现有 `HeyNote` / `HeyNoteAudioBridge` 进程，再执行 `open -a "./HeyNote.app"`，检查 `~/Library/Logs/hey-note.log` 确认出现 `aec_enabled=true`、`全局快捷键已启用`、`status_item visible=True`。

## 协作习惯
- 新接手或大改动默认先只读核对现状并汇报方案，确认后再改代码；改动后保留现有核心功能不回归。
- 风险操作（`confirm` 级工具/外部 MCP）走 45 秒语音确认闸门；`type_text` 未获明确“发送/发出去/回车”时强制 `send=False`。
