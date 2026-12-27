# Hey Note 逐轮性能监测

菜单栏 → 逐轮性能监测 → 启用监测（本次运行）。默认关闭，下次启动恢复关闭。建议在唤醒前开启，已经开始的录音不会补记。完成一轮后重新打开菜单，选择「导出脱敏报告…」保存 JSON。关闭会清空内存中的报告，已经另存的文件由使用者保管。

## 怎么读

- `groups` 按最后一条语音播放路径和终态统计最近最多 200 轮的总时长，分位数使用最近秩。总时长从开轮开始，包含用户说话、停顿和可能的开麦保护时间。超时单列。silent 指没有经过被监测的语音播放路径，仍可能有系统提示音。
- `turns` 按完成顺序记录每轮。随机 capture_id 在开麦与思考之间保持不变，turn_ids 映射原有的轮次编号。parent_id 可关联唤醒、追问和打断。远端从整段音频就绪计时，待机兜底余句从已有文本可用计时，不包含之前的待机识别。
- `events` 每行依次为相对开轮的毫秒、固定事件、序号。模型、工具、播放各自从 1 编号。最后一项是终态。complete 表示处理流程结束，判断操作结果应看 tool_ok、tool_failed 或 tool_confirm。pending_on_cancel 表示停止时尚未返回的操作，missing 表示其他缺失事件。
- `mic` 只汇总输入块的相对时间、流序号、样本位置、最长排队时间和溢出丢块数。它不含音频数据。stream 对应本次进程内的音频适配器实例；不代表物理设备。
- `ms` 中 capture_to_endpoint 是开麦到程序收句，dispatch 是收句到工作线程进入，stt_lock 和 stt_decode 分开。model_N_content 是首个非空文字增量，model_N_first_return 是生成器第一次返回。play_N_synthesis 从合成请求到首 PCM，endpoint_to_first_write 到首次音频写调用返回，可能含进度语。应根据播放序号区分进度和正式回答。stop_request 记录取消信号发出并安排停止输出的耗时。设备随后停止，指标不包含音频缓冲排空。没有真实声尾和扬声器声学回录，无法据此推算真人端到端延迟，acoustic_onset_ms 保留为空。
- 每轮最多 192 个事件，超出见 overflow。完成队列最多 128 轮，拥塞或归并失败见 dropped，旧记录滚动淘汰见 evicted。导出不含输入文字、模型输出、工具参数、文件路径、密钥或音频。原有控制台日志独立于监测，可能包含原文，勿用它替代脱敏报告。

## 验证

使用项目 Python 环境运行 `scripts/replay_performance.py`。脚本使用虚拟时钟、固定音频块、替身识别器、模拟 SSE/WS/HTTP、模拟灯具与内存播放器，不请求真实服务。检查五类输入各 20 轮、关闭/开启行为一致、额外 300 ms 工具耗时、缺失事件、取消、回退、容量及清空。模拟数值仅用于验证计时正确性。

## Home Assistant 灯控耗时（A3）

启用逐轮监测后，本地灯控和模型调用的灯控工具都会记录分段耗时。`tool_N_ha_*` 中的 `N` 与同一轮 `tool_start` 的序号一致。所有耗时单位均为毫秒。

| `tool_N_ha_` 后缀 | 计时范围 |
| --- | --- |
| `lock`、`auth`、`initial_state` | 等待已有灯控完成、准备授权、初次读取状态。有 `ha_auth_refresh` 时本轮刷新了令牌。 |
| `request` | Home Assistant 服务 POST 从调用到返回或抛出异常。 |
| `first_match_after_request` | POST 调用结束后，到首次读到目标状态。 |
| `match_to_last_window` | 首次匹配到最后一段连续匹配的起点。若状态未回跳，该值为零。 |
| `observed_stability` | 最后一段连续匹配到确认完成。需保持至少 1.5 秒，约每 300 毫秒复查一次。 |
| `polling`、`send_to_confirm` | POST 结束到停止轮询，以及 POST 发起到成功确认的总耗时。 |

`ha_already_satisfied` 表示初查已满足要求，略过发送和轮询。数 `ha_poll` 可得轮询次数，数 `ha_reverted` 可得状态回跳次数。`ha_request_read_timeout` 表示 POST 等待响应超时，随后仍会轮询确认，不重复发送。`ha_confirm_timeout` 表示轮询窗口耗尽。某个阶段未经过或未完成时，不生成对应耗时。报告记录 Home Assistant API 可见的状态，无法判定灯具物理变化时刻，也无法把 POST 耗时进一步归因到米家网络或设备。

## 普通问答首响（A4）

- `route_to_model` 记录选择模型路径到首轮模型启动的间隔。`model_N_prepare` 记录模型启动到发起 HTTP 调用前的准备时间。`model_N_request_to_content` 记录发起调用到收到首个文字增量的时间。`model_N_first_return` 还包含把文字合成可朗读短句的等待。
- `ws_reuse_prepared` 表示使用提前发起的 WebSocket 会话。`ws_connect_on_demand` 表示播报时才发起连接。`play_N_ws_wait` 记录等待 TTS 就绪的时间，`play_N_ws_ready_to_send` 记录就绪到发送首段文字的时间。
- 唤醒和追问期间可提前初始化 WebSocket。每次播报消耗一个会话，下一轮可以使用提前建立的新会话。过期会话在后台关闭，播放设备在收到首段音频时才打开。
- 比较首响时使用 `endpoint_to_first_write`，并查看是否走了 HTTP 回退或播放了进度提示音。该指标与扬声器实际发声时间有差别。

## 打断与首字保留（B）

运行 `scripts/replay_barge_in.py` 可用 30 条固定合成语音回放实际免唤醒打断分支及本地识别。`--compare-preroll` 会用同一批合成语料对比 800 毫秒与当前 1.2 秒预录。报告分别记录首帧是否进入收音、词头是否正确，以及语音起点到检测的时间。播报开头 350 毫秒保护期内的样本应单列。

提供 `--acoustic-mic` 和参考输入设备编号才会打开参考麦克风。声学测量从菜单停止回调开始，以 10 毫秒窗口观察扬声器测试载波。最后一个高于稳定信号 12% 且高于安静底噪 3 倍的窗口作为停声估计，同时保留 20% 阈值的对照。原始参考输入不能使用经 AEC 的助手收音；测试录音只在内存分析。声学结果与语音起点到检测耗时分别报告。
