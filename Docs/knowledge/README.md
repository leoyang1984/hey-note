# hey-note 知识库（Knowledge Base）

本目录基于「**1 份架构真源 + 3 个轻量投影**」结构组织，确保**半年后回看像第一次读一样清晰**，同时支持**跨端移植（如 Linux / Omarchy）**与**多 Agent 接力开发**。

## 阅读导航

| 定位 | 文档 | 状态 | 适合什么时候读 |
| :--- | :--- | :--- | :--- |
| **共同底子 / 跨端契约** | [ARCHITECTURE.md](../ARCHITECTURE.md) | ✅ 已完成（阶段 1） | 理解 4 级漏斗、7 态状态机、Core vs OS Adapter 接口与 11 条实战不变量 |
| **交互式架构与模型视图** | [architecture.html](../architecture.html) | ✅ 已完成 | 零外部依赖单页：系统四级漏斗点击检视、6 场景模型路径追踪与分工表 |
| **第 1 层：给人读的实战复盘** | [building-hey-note.md](./building-hey-note.md) | ✅ 已完成（阶段 2） | 半年后回顾“为什么这么做、踩了哪些反转坑”，或直接用作博客/分享文稿 |
| **第 3 层：给 Agent 用的可执行蓝图** | [agent-blueprint/SKILL.md](./agent-blueprint/SKILL.md) | ✅ 已完成（阶段 3） | 起新桌面语音工具、移植 Linux/Omarchy 或让 AGY/Codex/Pi 接力施工时加载 |
| **演进路线与待办** | [ROADMAP.md](../ROADMAP.md) | ✅ 持续维护 | 查看 v0.2 已完成基线、生态扩展与稳定性维护项 |

## 推荐阅读顺序

1. **想快速回忆全貌与设计取舍**：先读 [building-hey-note.md](./building-hey-note.md)，再按需跳看 [ARCHITECTURE.md](../ARCHITECTURE.md)。
2. **准备做功能改动或跨端移植**：直接读 [ARCHITECTURE.md](../ARCHITECTURE.md) 第 3–6 节。
3. **让 AI Agent 复刻或移植**：加载 [agent-blueprint/SKILL.md](./agent-blueprint/SKILL.md)，由其按需读取 [references/os-adapters.md](./agent-blueprint/references/os-adapters.md) 与 [references/invariants-and-tests.md](./agent-blueprint/references/invariants-and-tests.md)。

## 维护约定

- **单一真源**：架构参数、状态机、OS 接口或护栏发生变化时，**先更新 [ARCHITECTURE.md](../ARCHITECTURE.md)**，再按需同步其他投影，避免多份文档漂移。
- **隐私与脱敏**：本知识库随仓库公开跟踪，严禁写入个人绝对路径、真实 API Key、私有笔记内容或未脱敏的本地配置。
- **Skill 复用**：`Docs/knowledge/agent-blueprint/` 本身采用标准 Skill 目录结构（`SKILL.md` + `references/`），需要时可直接软链或复制到任意 Agent 的 skills 目录使用。
