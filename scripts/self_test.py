#!/usr/bin/env python3
"""Offline zero-cost self-test for hey-note router, KWS, Silero VAD, and SenseVoice STT."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import wave

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hey_note.config import Settings
from hey_note.router import extract_open_action, match_intent, split_trailing_send
from hey_note.stt import SenseVoiceSTT
from hey_note.wake_vad import UtteranceCollector, WakeWordDetector


def synthesize_16k_wav(text: str, voice: str, out_wav: Path) -> np.ndarray:
    aiff = out_wav.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(aiff),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "wav",
            str(out_wav),
        ],
        check=True,
    )
    aiff.unlink(missing_ok=True)
    with wave.open(str(out_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def test_router() -> None:
    cases = [
        ("打开 Obsidian", "open_app", "Obsidian"),
        ("你好露西 帮我打开obsidian", "open_app", "Obsidian"),
        ("你好路西，帮我打开obsidian", "open_app", "Obsidian"),
        ("帮我打开chatgpt", "open_app", "ChatGPT"),
        ("启动 chat gpt", "open_app", "ChatGPT"),
        ("open antigravity", "open_app", "Antigravity"),
        ("切换到反重力", "open_app", "Antigravity"),
        ("打开黑曜石", "open_app", "Obsidian"),
        ("打开opidia。", "open_app", "Obsidian"),
        ("打开opidian。", "open_app", "Obsidian"),
        ("打开 obisdian", "open_app", "Obsidian"),
        ("打开C点儿", "open_app", "Obsidian"),
        ("打开西点儿", "open_app", "Obsidian"),
        ("帮我打开 anti gravity", "open_app", "Antigravity"),
        ("打开窗户", "none", ""),
        ("open ob", "open_app", "Obsidian"),
        ("ubiquitous 怎么读", "none", ""),
        ("没事了", "sleep", ""),
        ("退下吧", "sleep", ""),
        ("O可以了，你退下吧。", "sleep", ""),
        ("没有了，先退下吧。", "sleep", ""),
        ("没有什么可说的。", "sleep", ""),
        ("退出", "sleep", ""),
        ("退出吧", "sleep", ""),
        ("退租", "sleep", ""),
        ("退租吧", "sleep", ""),
        ("最初", "sleep", ""),
        ("最初的版本怎么写", "none", ""),
        ("帮我写一份退租通知", "none", ""),
        ("退出输入", "sleep", ""),
        ("退出记录", "sleep", ""),
        ("不输了", "sleep", ""),
        ("退出登录", "none", ""),
        ("退出全屏", "none", ""),
        ("怎么退出", "none", ""),
        ("清空记忆", "clear_memory", ""),
        ("现在几点了", "get_time", "time"),
        ("今天星期几", "get_time", "time"),
        ("今天几月几号", "get_time", "date"),
        ("美国现在几点", "none", ""),
        ("明天几点开会", "none", ""),
        ("把音量调到30", "set_volume", "set:30"),
        ("音量调到百分之百", "set_volume", "set:100"),
        ("调到百分之百", "set_volume", "set:100"),
        ("把声音调到四十五", "set_volume", "set:45"),
        ("静音", "set_volume", "mute"),
        ("取消静音", "set_volume", "unmute"),
        ("音量调大", "set_volume", "up"),
        ("声音小一点", "set_volume", "down"),
        ("把音量调", "none", ""),
        ("怎么调音量", "none", ""),
        ("把音量调到 40，顺便告诉我现在几点了", "none", ""),
    ]
    for text, exp_kind, exp_target in cases:
        got = match_intent(text)
        assert got.kind == exp_kind and got.target == exp_target, (
            f"Router mismatch for {text!r}: expected ({exp_kind}, {exp_target}), got ({got.kind}, {got.target})"
        )
    valid_apps = ("Obsidian", "ChatGPT", "Antigravity")
    assert extract_open_action("[[OPEN:Obsidian]]", valid_apps) == ("Obsidian", "")
    assert extract_open_action("[[OPEN:chatgpt]] 马上打开", valid_apps) == ("ChatGPT", "马上打开")
    assert extract_open_action("[[OPEN:UnknownApp]] 没找到", valid_apps) == (None, "没找到")

    dictation_cases = [
        ("帮我输入 明天下午三点开会 并发送", "type_text", "明天下午三点开会", True),
        ("请输入今天是个好天气", "type_text", "今天是个好天气", False),
        ("请输入今天是个好天气然后发出去", "type_text", "今天是个好天气", True),
        ("帮我输入收到谢谢，然后发出去", "type_text", "收到谢谢", True),
        ("输入 收到谢谢", "type_text", "收到谢谢", False),
        ("帮我输一下收到谢谢", "type_text", "收到谢谢", False),
        ("帮我在终端中输入提交并推送到get up。", "type_text", "提交并推送到get up。", False),
        ("在当前输入框中输入你好世界", "type_text", "你好世界", False),
        ("输入法切换不了", "none", "", False),
        ("输入框打不开", "none", "", False),
        ("语音输入", "dictate_mode", "", False),
        ("帮我打字", "dictate_mode", "", False),
        ("呃，我现在需要你帮我输一段文字。", "dictate_mode", "", False),
        ("帮我输一段文字", "dictate_mode", "", False),
        ("帮我往输入框里输一段话", "dictate_mode", "", False),
        ("帮我在终端里输入一段话", "dictate_mode", "", False),
        ("再输一段", "dictate_mode", "", False),
        ("帮我输出一段文字", "dictate_mode", "", False),
        ("然后重新输入。", "dictate_mode", "", False),
        ("重新输入", "dictate_mode", "", False),
        ("重输", "dictate_mode", "", False),
        ("现在准备好输入。", "dictate_mode", "", False),
        ("帮我重新输入一段内容", "dictate_mode", "", False),
        ("重新听写", "dictate_mode", "", False),
        ("发送", "send_now", "", True),
        ("点击发送", "send_now", "", True),
        ("帮我发出去", "send_now", "", True),
        ("帮我解释一下怎么发送邮件", "none", "", False),
    ]
    for text, exp_kind, exp_target, exp_send in dictation_cases:
        got = match_intent(text)
        assert (
            got.kind == exp_kind
            and got.target == exp_target
            and got.auto_send == exp_send
        ), (
            f"Dictation mismatch for {text!r}: expected "
            f"({exp_kind}, {exp_target!r}, {exp_send}), got "
            f"({got.kind}, {got.target!r}, {got.auto_send})"
        )
    assert split_trailing_send("明天见，然后发送。") == ("明天见", True)
    assert split_trailing_send("你好世界然后发出去") == ("你好世界", True)
    assert split_trailing_send("你好世界") == ("你好世界", False)

    from hey_note.agent import (
        _MODE_HANDOFF_NARRATION_RE,
        _SHORT_FILLER_OPENING_RE,
        _has_explicit_send_intent,
        _looks_multistep,
    )

    assert _has_explicit_send_intent("提交并推送到 GitHub") is False
    assert _has_explicit_send_intent("收到谢谢，然后发出去") is True
    assert _has_explicit_send_intent("帮我输入明天开会并发送") is True
    assert _looks_multistep("帮我输入收到谢谢，然后发出去") is False
    assert _looks_multistep("把我选中的英文翻译成中文，记进今天的笔记，再顺手帮我打开 Obsidian") is True
    assert _SHORT_FILLER_OPENING_RE.match("好的，") is not None
    assert _MODE_HANDOFF_NARRATION_RE.match("好的，长停顿输入模式已经开启，请说内容。") is not None
    assert _MODE_HANDOFF_NARRATION_RE.match("输入模式已就绪，请说内容。") is not None
    assert _MODE_HANDOFF_NARRATION_RE.match("好的，今天天气不错。") is None

    phase2_cases = [
        ("速记 明天记得给客户回电话", "quick_note", "明天记得给客户回电话"),
        ("记一条笔记 下午整理周报", "quick_note", "下午整理周报"),
        ("帮我记一下 买咖啡豆", "quick_note", "买咖啡豆"),
        ("速记", "quick_note_mode", ""),
        ("记笔记", "quick_note_mode", ""),
        ("请帮我记录一条笔记", "quick_note_mode", ""),
        ("借条笔记", "quick_note_mode", ""),
        ("再帮我记一条", "quick_note_mode", ""),
        ("再记一条", "quick_note_mode", ""),
        ("还要记一条", "quick_note_mode", ""),
        ("继续记笔记", "quick_note_mode", ""),
        ("呃，再帮我记录一下。", "quick_note_mode", ""),
        ("好的，请帮我记录一条笔记。", "quick_note_mode", ""),
        ("我想输入一段内容", "dictate_mode", ""),
        ("呃，我想输入一段内容。", "dictate_mode", ""),
        ("请帮我在当前的这个输入框中输入一段话", "dictate_mode", ""),
        ("再帮我输入一段", "dictate_mode", ""),
        ("继续输入", "dictate_mode", ""),
        ("帮我记一下 明天开会", "quick_note", "明天开会"),
        ("明天上午10点整整理文章大纲，请帮我记录。", "quick_note", "明天上午10点整整理文章大纲"),
        ("这个笔记怎么记录？", "none", ""),
        ("帮我记一下明天开会，再帮我打开 Obsidian", "none", ""),
        ("打开 Obsidian，然后看看今天记了什么笔记", "none", ""),
        ("把我选中的英文翻译成中文，记进今天的笔记，再顺手帮我打开 Obsidian。", "none", ""),
        ("把音量调到 40，顺便告诉我现在几点了", "none", ""),
        ("我选中的这个词怎么读", "ask_selection", "我选中的这个词怎么读"),
        ("解释一下我选中的这段", "ask_selection", "解释一下我选中的这段"),
        ("翻译所选内容", "ask_selection", "翻译所选内容"),
        ("帮我输入 选中的方案", "type_text", "选中的方案"),
    ]
    for text, exp_kind, exp_target in phase2_cases:
        got = match_intent(text)
        assert got.kind == exp_kind and got.target == exp_target, (
            f"Phase2 router mismatch for {text!r}: expected ({exp_kind}, {exp_target!r}), "
            f"got ({got.kind}, {got.target!r})"
        )

    undo_cases = [
        ("撤回", "undo_input", ""),
        ("撤销", "undo_input", ""),
        ("撤回输入", "undo_input", ""),
        ("帮我撤回刚才那句", "undo_input", ""),
        ("把刚才那句撤回", "undo_input", ""),
        ("把刚才那句删掉", "undo_input", ""),
        ("删掉刚才那句", "undo_input", ""),
        ("删掉刚才的", "undo_input", ""),
        ("撤回一下", "undo_input", ""),
        ("撤销刚才的输入", "undo_input", ""),
        ("撤销上次输出。", "undo_input", ""),
        ("撤回上一次的输入", "undo_input", ""),
        ("撤销刚才打的字", "undo_input", ""),
        ("把刚才那段话撤回", "undo_input", ""),
        ("把上次输出删掉", "undo_input", ""),
        ("undo", "undo_input", ""),
        ("undo typing", "undo_input", ""),
        ("撤回重说", "undo_input", "redictate"),
        ("撤销重说", "undo_input", "redictate"),
        ("删掉重说", "undo_input", "redictate"),
        ("把刚才的删掉重说", "undo_input", "redictate"),
        ("撤销刚才的输入重说", "undo_input", "redictate"),
        ("撤回，然后重新输入", "undo_input", "redictate"),
        ("帮我撤回重新说", "undo_input", "redictate"),
        ("undo and redictate", "undo_input", "redictate"),
        ("帮我输入 撤回", "type_text", "撤回"),
        ("微信消息怎么撤回", "none", ""),
        ("怎么撤销提交", "none", ""),
        ("撤销上次提交", "none", ""),
        ("把刚才那句改成以清单形式列出", "none", ""),
        ("不要撤回", "none", ""),
        ("删掉这个文件", "none", ""),
        ("撤回邮件", "none", ""),
        ("算了", "sleep", ""),
        ("取消", "sleep", ""),
        ("重新开始", "clear_memory", ""),
    ]
    for text, exp_kind, exp_target in undo_cases:
        got = match_intent(text)
        assert got.kind == exp_kind and got.target == exp_target, (
            f"Undo router mismatch for {text!r}: expected ({exp_kind}, {exp_target!r}), "
            f"got ({got.kind}, {got.target!r})"
        )

    print(
        f"[PASS] Router: {len(cases)}/{len(cases)} base + "
        f"{len(dictation_cases)}/{len(dictation_cases)} dictation + "
        f"{len(phase2_cases)}/{len(phase2_cases)} phase2 + "
        f"{len(undo_cases)}/{len(undo_cases)} undo + 3/3 action tags matched"
    )


def test_light_control() -> None:
    import json
    from unittest.mock import patch
    import httpx
    from hey_note.home_assistant import HomeLight, LIGHT_EFFECTS
    from hey_note.router import match_wake_phrase

    replay = {
        "7顶灯设置为电视。": "effect:电视",
        "7、顶灯设置为明亮。": "effect:明亮",
        "闭吸顶灯。": "off",
    }
    cases = {
        **replay,
        "你好露西，请把客厅的飞利浦７、顶灯调到百分之三十。": "brightness:30",
        "打开7顶灯": "on", "关掉7、顶灯": "off",
        "把 7 顶灯切换到温馨模式": "effect:温馨", "7顶灯设为夜灯": "effect:夜灯",
        "你好，露西，打开客厅吸顶灯。": "on", "关灯": "off",
        "把吸顶灯亮度调到百分之三十": "brightness:30", "灯调到50%": "brightness:50",
        "把灯调到最亮": "brightness:100", "再亮一点": "up", "灯调暗一点": "down",
        "把灯光调暖一点": "warmer", "灯光冷一点": "cooler", "色温调到3500K": "kelvin:3500",
        "现在灯的亮度是多少？": "get", "吸顶灯的模式是什么？": "get",
        "打开吸顶灯": "on", "关闭吸顶灯": "off",
        "把西顶灯调成温馨模式。": "effect:温馨", "灯光切到电视模式": "effect:电视",
        "打开夜灯": "effect:夜灯", "吸顶灯切换至温馨": "effect:温馨",
        "灯光效果设为明亮": "effect:明亮", "打开夜灯模式": "effect:夜灯",
        "你好露西，请把客厅的飞利浦吸顶灯切换到电视模式。": "effect:电视",
        **{f"吸顶灯设置为{mode}": f"effect:{mode}" for mode in LIGHT_EFFECTS},
    }
    for text, target in cases.items():
        intent = match_intent(text, light_enabled=True)
        assert (intent.kind, intent.target) == ("light", target), (text, intent)
    assert match_intent("开灯").kind == "none"
    assert match_intent("吸顶灯设置为明亮").kind == "none"
    for text in replay:
        assert match_intent(text).kind == "none"
        matched, question = match_wake_phrase("你好露西，" + text.rstrip("。") + "？")
        assert matched and question.endswith("？")
        assert match_intent(question, light_enabled=True).kind != "light"
    # Uncertain transcripts must never cause a local action or a planner write.
    unsafe = [
        "7顶灯", "7顶灯明亮", "7、顶灯50", "打开17顶灯", "打开7号灯", "开七盏灯",
        "闭灯", "闭顶灯", "闭客厅吸顶灯", "打开电视", "切到电视", "灯调成电视模式吗？",
        "别，关灯", "先不关灯", "请关闭厨房灯", "打开阳台灯", "调节屏幕亮度",
        "你能解释一下“关闭吸顶灯”吗", "先打开7顶灯然后打开微信",
    ]
    for text in replay:
        command = text.rstrip("。")
        unsafe.extend(template.format(command) for template in (
            "不要{}", "别{}", "请问怎么{}", "{}吗", "{}？", "如果{}会怎样", "卧室{}",
            "提醒我{}", "十分钟后{}", "帮我输入{}", "听写{}", "速记{}", "记录一下{}",
            "“{}”", "{}然后打开微信", "{}，不对，取消",
        ))
    for text in unsafe:
        assert match_intent(text, light_enabled=True).kind not in ("light", "set_volume"), text
    for text, kind, literal in (
        ("帮我输入7、顶灯设置为明亮。", "type_text", "7、顶灯设置为明亮。"),
        ("速记闭吸顶灯。", "quick_note", "闭吸顶灯。"),
        ("十分钟后提醒我关闭7顶灯", "add_reminder", "关闭7顶灯"),
    ):
        intent = match_intent(text, light_enabled=True)
        assert intent.kind == kind, intent
        assert (json.loads(intent.target)["title"] if kind == "add_reminder" else intent.target) == literal
    for text in ("不要把灯调到百分之三十", "关灯吗？", "请问怎么开灯", "关闭卧室灯",
                 "帮我输入开灯", "速记关灯", "十分钟后提醒我关灯", "屏幕亮度调到百分之五十",
                 "不要把灯调成夜灯模式", "打开电视", "切到电视", "温馨", "怎样打开夜灯模式",
                 "提醒我开夜灯模式", "灯调成阅读模式", "卧室灯调到电视模式", "输入吸顶灯设置为明亮"):
        assert match_intent(text, light_enabled=True).kind not in ("light", "set_volume"), text
    assert match_intent("把音量调到百分之三十", light_enabled=True).kind == "set_volume"

    from hey_note.tools import build_core_registry
    from hey_note.app import HeyNoteDaemon
    from unittest.mock import Mock

    light = HomeLight("light.test")
    registry = build_core_registry(Mock(), Mock(), Mock(), Mock(), light_fn=light.execute)
    assert build_core_registry(Mock(), Mock(), Mock(), Mock()).get("control_light") is None
    daemon = Mock(spec=HeyNoteDaemon)
    daemon._is_turn_active.return_value = True
    daemon._cancel_for_turn.return_value.is_set.return_value = False
    daemon.registry = registry
    daemon.agent = None
    daemon._play_cue.return_value = False
    daemon.light = light
    daemon.command_table = None
    daemon._handle_light.side_effect = lambda *args: HeyNoteDaemon._handle_light(daemon, *args)
    state = {"state": "on", "attributes": {"brightness": 255, "color_temp_kelvin": 4000,
                                           "min_color_temp_kelvin": 2700, "max_color_temp_kelvin": 5700}}
    state["attributes"].update(effect_list=[*LIGHT_EFFECTS, "无"], effect="明亮")
    writes = []

    def respond(request):
        if request.url.path == "/auth/token":
            return httpx.Response(200, json={"access_token": "test", "expires_in": 300})
        if request.method == "GET":
            assert request.url.path == "/api/states/light.test"
            return httpx.Response(200, json=state)
        payload = json.loads(request.content)
        assert payload["entity_id"] == "light.test"
        writes.append(payload)
        state["state"] = "off" if request.url.path.endswith("/turn_off") else "on"
        if "effect" in payload:
            assert request.url.path.endswith("/turn_on")
            state["attributes"]["effect"] = payload["effect"]
        if "brightness_pct" in payload:
            state["attributes"]["brightness"] = round(payload["brightness_pct"] * 255 / 100)
        if "color_temp_kelvin" in payload:
            state["attributes"]["color_temp_kelvin"] = payload["color_temp_kelvin"]
        if len(writes) == 1:
            raise httpx.ReadTimeout("Delayed service reply", request=request)
        return httpx.Response(200, json=[])

    client = httpx.Client
    def mock_client(**kwargs):
        return client(transport=httpx.MockTransport(respond), **kwargs)

    with patch("hey_note.home_assistant.refresh_token", return_value="test"), patch(
            "hey_note.home_assistant.httpx.Client", side_effect=mock_client):
        assert light.execute({"action": "get"})["brightness"] == 100
        HeyNoteDaemon._handle_text_utterance(daemon, "把灯调暗一点", 1)
        daemon._play_cue.assert_called_once_with(1, "light_done")
        daemon._enter_followup_after_guard.assert_called_once_with(1, chime=False)
        daemon._speak_local_reply.assert_not_called()
        assert light.execute({"action": "get"})["brightness"] == 90
        assert light.execute({"action": "warmer"})["kelvin"] == 3700
        assert not light.execute({"action": "brightness", "level": 0})["on"]
        assert not light.execute({"action": "off"})["on"]
        assert not light.execute({"action": "brightness", "level": 101})["ok"]
        assert not light.execute({"action": "on", "entity_id": "light.other"})["ok"]
        assert len(writes) == 3
        for mode in LIGHT_EFFECTS:
            state["state"] = "off"
            before = len(writes)
            daemon._play_cue.reset_mock()
            HeyNoteDaemon._handle_text_utterance(daemon, f"吸顶灯设置为{mode}", 2)
            assert writes[before:] == [{"entity_id": "light.test", "effect": mode}]
            assert state["state"] == "on" and state["attributes"]["effect"] == mode
            daemon._play_cue.assert_called_once_with(2, "light_done")
            daemon._emit_toast.assert_called_with(f"吸顶灯已设为{mode}模式。")
            assert light.execute({"action": "effect", "effect": mode})["ok"]
            assert len(writes) == before + 1
        daemon._play_cue.reset_mock()
        HeyNoteDaemon._handle_text_utterance(daemon, "灯的状态", 3)
        daemon._speak_local_reply.assert_called_once()
        assert "温馨模式" in daemon._speak_local_reply.call_args.args[-1]
        # Replay actual STT outputs through the daemon, registry and HA transport.
        # Start off so the first effect also verifies implicit power-on.
        state["state"] = "off"
        daemon.agent = Mock()
        daemon.agent.has_pending_confirmation.return_value = False
        for turn, (text, target) in enumerate(replay.items(), start=10):
            before = len(writes)
            daemon._play_cue.reset_mock()
            HeyNoteDaemon._handle_text_utterance(daemon, text, turn)
            expected = {"entity_id": "light.test"}
            if target != "off":
                expected["effect"] = target.split(":")[1]
            assert writes[before:] == [expected], (text, writes[before:])
            assert state["state"] == ("off" if target == "off" else "on")
            daemon.agent.handle_turn.assert_not_called()
            daemon._play_cue.assert_called_once_with(turn, "light_done")
        daemon._play_cue.reset_mock()
        daemon.agent = None
        before = len(writes)
        for bad in ({"action": "effect"}, {"action": "effect", "effect": "无"},
                    {"action": "effect", "effect": "夜灯", "level": 30},
                    {"action": "on", "effect": "夜灯"}):
            assert not light.execute(bad)["ok"]
        state["attributes"]["effect_list"] = ["明亮"]
        HeyNoteDaemon._handle_text_utterance(daemon, "吸顶灯设置为夜灯", 4)
        state["state"] = "unavailable"
        HeyNoteDaemon._handle_text_utterance(daemon, "打开吸顶灯", 5)
        assert daemon._speak_local_reply.call_count == 3
        daemon._play_cue.assert_not_called()
        assert len(writes) == before

    # Service accepted but device remained in the old mode. Never acknowledge success.
    state["state"] = "on"
    state["attributes"].update(effect_list=list(LIGHT_EFFECTS), effect="电视")
    with patch.object(light, "_authorize"), patch.object(light, "_state", return_value={
            "on": True, "effect": "电视", "effects": LIGHT_EFFECTS}), patch(
            "hey_note.home_assistant.httpx.Client") as client_mock, patch(
            "hey_note.home_assistant.time") as clock:
        clock.monotonic.side_effect = [0, 9]
        HeyNoteDaemon._handle_text_utterance(daemon, "切换到夜灯模式", 6)
        assert daemon._speak_local_reply.call_count == 4
        daemon._play_cue.assert_not_called()
        client_mock.return_value.__enter__.return_value.post.assert_called_once()

    import threading
    from hey_note.agent import ConversationEngine, _allows_light_tool
    from hey_note.llm import ToolCall
    assert _allows_light_tool("帮我查查客厅灯现在亮着吗？", '{"action":"get"}')
    assert not _allows_light_tool("帮我查查客厅灯现在亮着吗？", '{"action":"on"}')
    brain = Mock()
    def propose(**kwargs):
        kwargs["state"].tool_calls.append(ToolCall(
            "1", "control_light", '{"action":"effect","effect":"温馨"}'))
        return iter(())

    brain.stream_with_tools.side_effect = propose
    cue = Mock(return_value=(True, False))
    engine = ConversationEngine(brain, registry, max_tool_rounds=1)
    with patch.object(registry, "execute") as run:
        run.return_value = {"ok": True, "action": "effect", "on": True, "effect": "温馨"}
        result = engine.handle_turn("把吸顶灯换成温馨的效果", threading.Event(), play_cue_fn=cue)
        assert result.spoken_text == "好了。"
        cue.assert_called_once_with("light_done")
        cue.reset_mock()
        run.reset_mock()
        for text in [*unsafe, "不要把吸顶灯换成温馨模式", "吸顶灯亮着吗？"]:
            engine.handle_turn(text, threading.Event(), play_cue_fn=cue)
            run.assert_not_called()
            cue.assert_not_called()
    print(f"[PASS] Light STT replay: {len(replay)} local actions, {len(unsafe)} unsafe cases blocked locally and by planner")
    print("[PASS] Light routing, isolated requests, state checks and invalid commands OK")


def test_light_timing() -> None:
    from unittest.mock import patch

    import httpx

    from hey_note import performance as perf
    from hey_note.home_assistant import HomeLight

    class Clock:
        ms = 0

        def monotonic(self):
            return self.ms / 1000

        def sleep(self, seconds):
            self.ms += round(seconds * 1000)

    clock = Clock()
    attempts = []
    scenario = "normal"
    polled = 0
    client = httpx.Client
    light = HomeLight("light.telemetry_test")

    def respond(request):
        nonlocal polled
        if request.url.path == "/auth/token":
            clock.ms += 40
            return httpx.Response(200, json={"access_token": "private_test_value", "expires_in": 300})
        if request.method == "POST":
            attempts.append(scenario)
            clock.ms += 180
            if scenario == "rollback":
                raise httpx.ReadTimeout("test timeout", request=request)
            if scenario == "http_error":
                return httpx.Response(503)
            return httpx.Response(200, json=[])
        clock.ms += 75
        on = scenario == "already"
        if len(attempts) > writes_at_start:
            polled += 1
            on = scenario == "normal" or (scenario == "rollback" and polled != 2)
        return httpx.Response(200, json={"state": "on" if on else "off", "attributes": {}})

    class Harness:
        performance = perf.TurnMonitor(lambda: clock.ms * 1_000_000)

        @perf.worker(0)
        def run(self, turn_id, action):
            perf.action(lambda: {"ok": True})  # the HA events must link to tool 2
            return perf.action(light.execute, {"action": action})

    harness = Harness()
    harness.performance.enable(True)
    with patch("hey_note.home_assistant.time", clock), patch(
        "hey_note.home_assistant.refresh_token", return_value="private_test_refresh"
    ), patch("hey_note.home_assistant.httpx.Client",
             side_effect=lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs)):
        for turn, (scenario, action, status) in enumerate((
            ("normal", "on", "ha_confirmed"),
            ("already", "on", "ha_already_satisfied"),
            ("query", "get", "tool_ok"),
            ("rollback", "on", "ha_confirmed"),
            ("never_matches", "on", "ha_confirm_timeout"),
            ("http_error", "on", "tool_failed"),
        ), 1):
            polled = 0
            writes_at_start = len(attempts)
            harness.performance.dispatch(turn, "remote_ready")
            result = harness.run(turn, action)
            assert result["ok"] == (scenario not in ("never_matches", "http_error"))
            row = harness.performance.snapshot()["turns"][-1]
            events = [name for _, name, index in row["events"] if index == 2]
            assert status in events and not row["missing"], (scenario, row)
            timings = row["ms"]
            prefix = "tool_2_ha_"
            assert timings[prefix + "lock"] == 0
            assert timings[prefix + "auth"] == (40 if turn == 1 else 0)
            assert timings[prefix + "initial_state"] == 75
            expected_writes = 0 if scenario in ("already", "query") else 1
            assert len(attempts) - writes_at_start == expected_writes
            assert (prefix + "request" in timings) == bool(expected_writes)
            assert events.count("ha_poll") == polled
            if scenario in ("normal", "rollback"):
                assert timings[prefix + "request"] == 180
                assert timings[prefix + "first_match_after_request"] == 75
                assert timings[prefix + "observed_stability"] >= 1500
            if scenario == "rollback":
                assert events.count("ha_reverted") == 1
                assert events.count("ha_steady_start") == 2
                assert events.count("ha_first_match") == 1
                assert "ha_request_read_timeout" in events
                assert timings[prefix + "match_to_last_window"] == 750
            if scenario == "never_matches":
                assert timings[prefix + "polling"] >= 8000
                assert prefix + "first_match_after_request" not in timings
            if scenario == "http_error":
                assert prefix + "polling" not in timings
            assert "private_test" not in str(row) and "telemetry_test" not in str(row)
        harness.performance.enable(False)
        writes_at_start = len(attempts)
        assert harness.run(99, "get")["ok"]
        assert not harness.performance.snapshot()["turns"]
    print("[PASS] HA timing for auth, no-op, state query, request, rollback, timeouts and disabled capture")


def test_macos_menubar_symbols() -> None:
    import Quartz
    from pathlib import Path
    import hey_note.autostart as autostart
    import hey_note.hotkeys as hotkeys
    from hey_note.hud import FloatingCapsuleHUD
    import hey_note.input_injector as injector
    from hey_note.menubar import HeyNoteMenuBarController, STATE_SYMBOLS, make_symbol_image

    assert isinstance(injector.is_accessibility_trusted(), bool)
    for state, sym in STATE_SYMBOLS.items():
        img = make_symbol_image(sym, fallback="")
        assert img is not None, f"SF Symbol missing for state {state}: {sym}"

    # Hotkey matching unit checks
    opt = Quartz.kCGEventFlagMaskAlternate
    cmd = Quartz.kCGEventFlagMaskCommand
    shift = Quartz.kCGEventFlagMaskShift
    assert hotkeys.match_hotkey(hotkeys.KEYCODE_SPACE, opt) == "wake_toggle"
    assert hotkeys.match_hotkey(hotkeys.KEYCODE_D, opt) == "dictate"
    assert hotkeys.match_hotkey(hotkeys.KEYCODE_SPACE, cmd) is None
    assert hotkeys.match_hotkey(hotkeys.KEYCODE_D, opt | shift) is None
    assert hotkeys.match_hotkey(hotkeys.KEYCODE_D, 0) is None

    # HUD non-activating panel checks
    hud = FloatingCapsuleHUD()
    assert hud.panel.canBecomeKeyWindow() is False
    assert hud.panel.canBecomeMainWindow() is False
    hud.show_state("LISTENING", "正在听你说…")
    hud.show_toast("已打开 Obsidian", duration=0.1)
    hud.hide(force=True)

    # LaunchAgent plist generation check (no side effects in ~/Library/LaunchAgents)
    plist = autostart.build_launch_agent_plist(PROJECT_ROOT / "HeyNote.app")
    assert plist["Label"] == "com.local.heynote"
    assert plist["RunAtLoad"] is True
    assert plist["KeepAlive"] is False
    script = plist["ProgramArguments"][2]
    assert "sleep 2" in script
    assert "open -a" in script
    subprocess.run(["/bin/sh", "-n"], input=script, text=True, check=True)
    assert "pgrep -x Dock" in script
    assert "sleep 8" in script
    assert "Hey Note 已启动" in script
    assert "HeyNoteAudioBridge" in script
    assert "stop_stale" in script
    custom_plist = autostart.build_launch_agent_plist(
        PROJECT_ROOT / "HeyNote.app",
        startup_delay_sec=0,
        ready_timeout_sec=4,
        max_attempts=2,
    )
    custom_script = custom_plist["ProgramArguments"][2]
    subprocess.run(["/bin/sh", "-n"], input=custom_script, text=True, check=True)
    assert 'attempt" -le 2' in custom_script
    assert "sleep 8" not in custom_script
    assert hasattr(HeyNoteMenuBarController, "ensureLaunched")
    print(f"[PASS] MenuBar/HUD/Hotkeys/Autostart: {len(STATE_SYMBOLS)} SF Symbols & unit checks passed")


def test_aec_bridge(strict: bool = False) -> None:
    import threading
    from hey_note.audio_bridge import AECAudioBridge, find_audio_bridge_binary

    from hey_note.config import PROJECT_ROOT as runtime_root
    bridge_bin = find_audio_bridge_binary(runtime_root)
    if bridge_bin is None and not strict:
        print("[SKIP] Hardware AEC Bridge: HeyNoteAudioBridge not built yet (run scripts/build_app.py)")
        return
    assert bridge_bin is not None, "HeyNoteAudioBridge binary missing; run scripts/build_app.py first"
    bridge = AECAudioBridge(bridge_bin)
    try:
        bridge.start()
        assert bridge.is_stalled(3.5) is False, "AEC bridge stalled right after start"
        chunk = bridge.read_mic_chunk(timeout=2.0)
        assert chunk is not None and chunk.shape == (1600,), f"Unexpected AEC mic chunk: {None if chunk is None else chunk.shape}"
        # Send 40ms of silence PCM, signal end of turn, and verify done event fires
        bridge.begin_tts_playback()
        bridge.write_tts_pcm(bytes(960 * 2))
        ev = threading.Event()
        cancelled = bridge.finish_tts_playback(ev)
        assert cancelled is False
        # Also verify immediate stop command works cleanly
        bridge.begin_tts_playback()
        bridge.write_tts_pcm(bytes(4800 * 2))
        bridge.stop_tts_playback()
        print(f"[PASS] Hardware AEC Bridge ({bridge_bin.name}): ready, mic chunk {chunk.shape}, play/stop OK")
    finally:
        bridge.close()


def test_kws(settings: Settings, tmp_dir: Path, strict: bool = False) -> None:
    if not strict and (not settings.kws_dir.is_dir() or not settings.keywords_file.is_file()):
        print("[SKIP] KWS: local models not downloaded yet (run scripts/download_models.py)")
        return
    wav = tmp_dir / "wake_test.wav"
    audio = synthesize_16k_wav("你好露西", "Tingting", wav)
    # Pad with 0.5s leading and 1.2s trailing silence to match streaming chunk flush
    stream = np.concatenate([np.zeros(8000, dtype=np.float32), audio, np.zeros(19200, dtype=np.float32)])

    detector = WakeWordDetector(
        kws_dir=settings.kws_dir,
        keywords_file=settings.keywords_file,
        sample_rate=16000,
    )
    hit = None
    chunk_size = 1600
    for i in range(0, stream.size, chunk_size):
        hit = detector.accept_chunk(stream[i : i + chunk_size])
        if hit:
            break
    wav.unlink(missing_ok=True)
    assert hit == "NI_HAO_LUXI", f"Expected WakeWordDetector trigger NI_HAO_LUXI on '你好露西', got {hit!r}"
    print(f"[PASS] KWS wake word triggered: {hit}")

    # Negative check: non-wake phrase must not trigger
    neg_wav = tmp_dir / "wake_neg_test.wav"
    neg_audio = synthesize_16k_wav("你好，今天天气真不错", "Tingting", neg_wav)
    neg_stream = np.concatenate([np.zeros(8000, dtype=np.float32), neg_audio, np.zeros(19200, dtype=np.float32)])
    detector.reset()
    neg_hit = None
    for i in range(0, neg_stream.size, chunk_size):
        neg_hit = detector.accept_chunk(neg_stream[i : i + chunk_size])
        if neg_hit:
            break
    neg_wav.unlink(missing_ok=True)
    assert not neg_hit, f"WakeWordDetector falsely triggered on '你好，今天天气真不错': {neg_hit!r}"
    print("[PASS] KWS negative phrase check passed")

    # Concurrency stress test: concurrent accept_chunk() and reset() must not crash
    import threading as _threading

    kws_errs: list[BaseException] = []
    silence_chunk = np.zeros(1600, dtype=np.float32)

    def _kws_resetter() -> None:
        try:
            for _ in range(80):
                detector.reset()
        except BaseException as exc:
            kws_errs.append(exc)

    t_kws = _threading.Thread(target=_kws_resetter)
    t_kws.start()
    for _ in range(80):
        detector.accept_chunk(silence_chunk)
    t_kws.join(timeout=5.0)
    assert not kws_errs, f"KWS concurrent reset error: {kws_errs}"
    detector.reset()
    print("[PASS] KWS concurrent accept_chunk + reset check passed")


def test_vad_and_stt(settings: Settings, tmp_dir: Path, strict: bool = False) -> None:
    if not strict and (not settings.vad_path.is_file() or not settings.stt_dir.is_dir()):
        print("[SKIP] VAD/STT: local models not downloaded yet (run scripts/download_models.py)")
        return
    wav = tmp_dir / "cmd_test.wav"
    audio = synthesize_16k_wav("帮我打开 Obsidian", "Tingting", wav)
    pad = np.zeros(8000, dtype=np.float32)
    stream = np.concatenate([pad, audio, pad])

    collector = UtteranceCollector(vad_path=settings.vad_path, sample_rate=16000)
    captured = None
    chunk_size = 1600
    for i in range(0, stream.size, chunk_size):
        status, seg = collector.accept_chunk(stream[i : i + chunk_size], initial_timeout=10.0)
        if status == "utterance" and seg is not None:
            captured = seg
            break
    if captured is None:
        captured = collector.flush()
    wav.unlink(missing_ok=True)
    assert captured is not None and captured.size > 1600, "Silero VAD failed to detect speech"
    print(f"[PASS] Silero VAD captured {captured.size / 16000:.2f}s of speech")

    # Concurrency stress test: concurrent accept_chunk()/is_speech_chunk() and reset() must not crash
    import threading as _threading

    vad_errs: list[BaseException] = []
    vad_chunk = np.zeros(1600, dtype=np.float32)

    def _vad_resetter() -> None:
        try:
            for _ in range(80):
                collector.reset()
        except BaseException as exc:
            vad_errs.append(exc)

    t_vad = _threading.Thread(target=_vad_resetter)
    t_vad.start()
    for i in range(80):
        if i % 2 == 0:
            collector.accept_chunk(vad_chunk, initial_timeout=10.0)
        else:
            collector.is_speech_chunk(vad_chunk)
    t_vad.join(timeout=5.0)
    assert not vad_errs, f"VAD concurrent reset error: {vad_errs}"
    collector.reset()
    print("[PASS] Silero VAD concurrent accept_chunk/is_speech_chunk + reset check passed")

    stt = SenseVoiceSTT(stt_dir=settings.stt_dir, num_threads=4)
    text, ms = stt.transcribe(captured, 16000)
    print(f"[INFO] SenseVoice STT ({ms}ms): {text!r}")
    intent = match_intent(text, settings.app_aliases)
    assert intent.kind == "open_app" and intent.target == "Obsidian", (
        f"Expected STT -> open_app(Obsidian), got text={text!r}, intent={intent}"
    )
    print(f"[PASS] SenseVoice STT -> router open_app(Obsidian) in {ms}ms")

    # SenseVoice wake fallback test with Chinese voice ("你好露西")
    from hey_note.router import match_wake_phrase

    w_wav = tmp_dir / "zh_wake.wav"
    w_audio = synthesize_16k_wav("你好露西", "Tingting", w_wav)
    w_wav.unlink(missing_ok=True)
    w_text, w_ms = stt.transcribe(w_audio, 16000)
    w_ok, _ = match_wake_phrase(w_text)
    print(f"[INFO] SenseVoice ZH wake ({w_ms}ms): {w_text!r} -> matched={w_ok}")
    assert w_ok, f"Expected SenseVoice wake fallback to match Chinese '你好露西', got {w_text!r}"
    print(f"[PASS] Bilingual SenseVoice wake fallback matched in {w_ms}ms")


def test_polish_and_obsidian(tmp_dir: Path) -> None:
    from datetime import datetime
    from hey_note.obsidian_note import append_quick_note
    from hey_note.polish import DictationPolisher, VocabularyStore, detect_scene

    assert detect_scene("WeChat") == "chat"
    assert detect_scene("微信") == "chat"
    assert detect_scene("Obsidian") == "notes"
    assert detect_scene("Antigravity") == "code"
    assert detect_scene("ChatGPT") == "code"
    assert detect_scene("Finder") == "general"

    vocab_file = tmp_dir / "vocab.json"
    vocab_file.write_text(
        '{"version":6,"status":"vocabulary","entries":['
        '{"term":"Obsidian","sounds_like":["C点儿","西点儿"]},'
        '{"term":"skill","sounds_like":["Scale"]}]}',
        encoding="utf-8",
    )
    vocab = VocabularyStore(vocab_file)
    assert vocab.apply_local_replacements("打开西点儿记一下") == "打开Obsidian记一下"
    # Pure ASCII alias ("Scale") must NOT be replaced blindly to prevent over-triggering
    assert vocab.apply_local_replacements("Large Scale test") == "Large Scale test"

    polisher = DictationPolisher(vocab=vocab, brain=None, min_chars=8)
    out_chat, meta_chat = polisher.polish("好的收到。", app_name="WeChat", enabled=True)
    assert out_chat == "好的收到" and meta_chat["used_llm"] is False and meta_chat["scene"] == "chat"
    out_note, meta_note = polisher.polish("C点儿很好用。", app_name="Obsidian", enabled=False)
    assert out_note == "Obsidian很好用。" and meta_note["used_llm"] is False and meta_note["scene"] == "notes"
    assert polisher.count_content_chars("你好，世界！") == 4

    # Single inbox file: date heading created once and deduplicated
    inbox = tmp_dir / "inbox.md"
    t1 = datetime(2026, 12, 24, 9, 5)
    t2 = datetime(2026, 12, 24, 14, 30)
    p1, b1, c1 = append_quick_note("第一条灵感", str(inbox), now=t1)
    p2, b2, c2 = append_quick_note("第二条灵感\n补充细节", str(inbox), now=t2)
    assert p1 == inbox and p2 == inbox and c1 is True and c2 is True
    assert b1 == "- 09:05 第一条灵感"
    assert b2 == "- 14:30 第二条灵感\n  补充细节"
    content = inbox.read_text(encoding="utf-8")
    assert content.count("## 2026-12-24") == 1
    assert "- 09:05 第一条灵感\n- 14:30 第二条灵感\n  补充细节\n" in content

    # Daily note template: {date} substituted cleanly
    daily_tpl = str(tmp_dir / "daily-{date}.md")
    pd, bd, cd = append_quick_note("每日速记", daily_tpl, now=t1)
    assert pd == tmp_dir / "daily-2026-12-24.md" and cd is True
    assert bd == "- 09:05 每日速记"
    daily_text = pd.read_text(encoding="utf-8")
    assert daily_text.startswith("# 2026-12-24\n\n- 09:05 每日速记\n")

    # Heading format for daily notes (matches '## HH:MM:SS\n\n<content>')
    heading_tpl = str(tmp_dir / "heading-{date}.md")
    ph1, eh1, ch1 = append_quick_note("第一条想法", heading_tpl, now=t1, note_format="heading")
    ph2, eh2, ch2 = append_quick_note("第二条想法", heading_tpl, now=t2, note_format="heading")
    assert ph1 == tmp_dir / "heading-2026-12-24.md" and ph2 == ph1 and ch1 is True and ch2 is True
    assert eh1 == "## 09:05:00\n\n第一条想法"
    assert eh2 == "## 14:30:00\n\n第二条想法"
    heading_text = ph1.read_text(encoding="utf-8")
    assert heading_text == "\n## 09:05:00\n\n第一条想法\n\n## 14:30:00\n\n第二条想法\n"

    # Read back notes & strip trailing command phrase
    from hey_note.obsidian_note import (
        read_today_notes,
        search_recent_notes,
        strip_note_command_tail,
    )
    from hey_note.llm import DeepSeekBrain, ToolCall, _clean_for_speech
    from hey_note.system_tools import get_current_time_info, validate_http_url
    from hey_note.tools import ToolExecutor, ToolRegistry, ToolSpec

    r_path, r_text, r_exists = read_today_notes(heading_tpl, now=t1)
    assert r_path == ph1 and r_exists is True and "第一条想法" in r_text and "第二条想法" in r_text
    assert strip_note_command_tail("今天的天气很好，请帮我进入。") == "今天的天气很好"
    assert strip_note_command_tail("明天上午十点开会，帮我记一下") == "明天上午十点开会"

    # Search recent notes
    s_dir = tmp_dir / "search_notes"
    s_tpl = str(s_dir / "{date}.md")
    append_quick_note("Hex 词表优化：避免词表抢词", s_tpl, now=datetime(2026, 12, 23, 10, 0), note_format="heading")
    append_quick_note("双工对话架构笔记", s_tpl, now=datetime(2026, 12, 24, 11, 0), note_format="heading")
    sr = search_recent_notes("Hex", s_tpl, days=3, now=datetime(2026, 12, 24, 18, 0))
    assert sr["ok"] is True and sr["count"] == 1 and "Hex" in sr["matches"][0]["snippet"]
    sr_all = search_recent_notes("", s_tpl, days=3, now=datetime(2026, 12, 24, 18, 0))
    assert sr_all["ok"] is True and sr_all["count"] == 2

    # URL validation & time/volume helpers
    from hey_note.system_tools import (
        control_system_volume,
        format_time_speech,
        format_volume_speech,
    )

    assert validate_http_url("https://github.com") == "https://github.com"
    assert validate_http_url("github.com") == "https://github.com"
    for bad_url in ("file:///etc/passwd", "javascript:alert(1)", "not a url"):
        try:
            validate_http_url(bad_url)
            raise AssertionError(f"Should reject unsafe URL: {bad_url}")
        except ValueError:
            pass
    t_info = get_current_time_info(datetime(2026, 12, 24, 18, 35))
    assert t_info["ok"] is True and t_info["date"] == "2026-12-24" and t_info["time"] == "18:35" and t_info["weekday"] == "星期四"
    assert format_time_speech(t_info) == "现在是晚上6点35分，今天是星期四。"
    assert format_time_speech(t_info, include_date=True) == "今天是12月24日，星期四，现在是晚上6点35分。"
    assert format_time_speech(get_current_time_info(datetime(2026, 12, 25, 19, 0))) == "现在是晚上7点整，今天是星期五。"
    assert format_volume_speech({"action": "set", "volume": 30, "muted": False}) == "音量已经调到百分之30了。"
    assert format_volume_speech({"action": "mute", "volume": 30, "muted": True}) == "已经静音了。"
    assert format_volume_speech({"action": "unmute", "volume": 40, "muted": False}) == "已经取消静音，当前音量是百分之40。"
    assert format_volume_speech({"action": "get", "volume": 50, "muted": False}) == "当前音量是百分之50。"
    vol_now = control_system_volume("get")
    assert vol_now["ok"] is True and isinstance(vol_now["volume"], int)

    # Unmounted volume guard must fail fast before mkdir
    vol_prefix = "/" + "Volumes"
    try:
        append_quick_note("不应写入", f"{vol_prefix}/__heynote_unmounted_test__/in/{{date}}.md", now=t1)
        raise AssertionError("Expected OSError for unmounted volume")
    except OSError:
        pass

    # Pseudo-tag sanitizer defense-in-depth
    assert _clean_for_speech("[[NOTE:想做一个双工对话机器人") == ""
    assert _clean_for_speech("好的 [[OPEN:Obsidian]] 我打开了") == "好的 我打开了"

    # ToolExecutor safe dispatch, ToolRegistry dynamic schemas, & confirm risk gate
    saved_notes: list[str] = []
    typed_items: list[tuple[str, bool]] = []
    opened_urls: list[str] = []
    volume_ops: list[tuple[str, int | None]] = []
    executor = ToolExecutor(
        save_note_fn=lambda c: (saved_notes.append(c), {"ok": True, "saved_content": c})[1],
        read_notes_fn=lambda: {"ok": True, "exists": True, "content": "x"},
        open_app_fn=lambda a: {"ok": True, "app": a},
        read_selection_fn=lambda: {"ok": True, "text": "hello"},
        type_text_fn=lambda t, s: (typed_items.append((t, s)), {"ok": True, "typed": t, "sent": s})[1],
        press_send_fn=lambda: {"ok": True},
        undo_last_input_fn=lambda: {"ok": True, "undone_text": "你好"},
        get_frontmost_app_fn=lambda: {"ok": True, "app": "Obsidian"},
        get_time_fn=lambda: {"ok": True, "date": "2026-12-24", "time": "18:35", "weekday": "星期四"},
        search_notes_fn=lambda q, d: {"ok": True, "query": q, "days": d, "count": 0, "matches": []},
        open_url_fn=lambda u: (opened_urls.append(u), {"ok": True, "url": u})[1],
        set_volume_fn=lambda a, l: (volume_ops.append((a, l)), {"ok": True, "action": a, "volume": l or 50, "muted": False})[1],
    )
    assert len(executor.names()) == 16
    assert len(executor.openai_schemas()) == 16
    assert "undo_last_input" in executor.names()
    assert "manage_reminder" in executor.names()
    assert "modify_last_note" in executor.names()
    caps = executor.describe_capabilities()
    for name in ("save_note", "modify_last_note", "get_frontmost_app", "press_send", "undo_last_input", "get_current_time", "search_recent_notes", "open_url", "set_system_volume"):
        assert name in caps
    assert executor.execute("undo_last_input", "{}")["ok"] is True
    assert executor.execute("get_current_time", "{}")["weekday"] == "星期四"
    assert executor.execute("search_recent_notes", '{"query":"Hex","days":2}')["days"] == 2
    assert executor.execute("open_url", '{"url":"https://github.com"}')["ok"] is True
    assert opened_urls == ["https://github.com"]
    assert executor.execute("set_system_volume", '{"action":"set","level":40}')["volume"] == 40
    assert volume_ops == [("set", 40)]
    assert executor.execute("save_note", "{bad json")["ok"] is False
    assert executor.execute("save_note", '{"content": "测试条目"}')["ok"] is True
    assert saved_notes == ["测试条目"]
    assert executor.execute("open_app", '{"app_name": "BadApp"}')["ok"] is False
    assert executor.execute("open_app", '{"app_name": "Obsidian"}')["ok"] is True
    assert executor.execute("type_text", '{"text": "你好", "send": true}')["ok"] is True
    assert typed_items == [("你好", True)]
    assert executor.execute("press_send", "{}")["ok"] is True
    assert executor.execute("get_frontmost_app", "{}") == {"ok": True, "app": "Obsidian"}
    assert executor.execute("enter_note_mode", "{}") == {"ok": True, "mode": "note"}
    assert executor.execute("enter_dictation_mode", "{}") == {"ok": True, "mode": "dictate"}

    # Confirm-level risk gate test (for future high-risk tools)
    reg = ToolRegistry()
    ran_flag: list[bool] = []
    reg.register(
        ToolSpec(
            name="danger_op",
            description="test",
            parameters={"type": "object", "properties": {}},
            handler=lambda _a: (ran_flag.append(True), {"ok": True})[1],
            capability_summary="高危测试动作",
            risk_level="confirm",
        )
    )
    blocked = reg.execute("danger_op", "{}")
    assert blocked["ok"] is False and blocked.get("needs_confirmation") is True and not ran_flag
    allowed = reg.execute("danger_op", "{}", confirmed=True)
    assert allowed["ok"] is True and ran_flag == [True]

    # Chinese wake phrase matching (including negative guard)
    from hey_note.router import match_wake_phrase

    assert match_wake_phrase("你好露西。") == (True, "")
    assert match_wake_phrase("你好露西，现在几点了") == (True, "现在几点了")
    assert match_wake_phrase("呃，你好路西，帮我打开Obsidian") == (True, "帮我打开Obsidian")
    assert match_wake_phrase("你好") == (False, "")
    assert match_wake_phrase("今天天气真不错") == (False, "")

    # Custom argv tool + mock stdio JSON-RPC 2.0 MCP server loader test
    import json as _json
    from hey_note.extensions import load_extensions_into_registry

    mock_mcp_py = tmp_dir / "mock_mcp.py"
    mock_mcp_py.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    mid = req.get('id')\n"
        "    method = req.get('method')\n"
        "    if method == 'initialize':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':mid,'result':{'protocolVersion':'2024-11-05','capabilities':{}}}), flush=True)\n"
        "    elif method == 'tools/list':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':mid,'result':{'tools':[\n"
        "            {'name':'ping','description':'Ping check','inputSchema':{'type':'object','properties':{}}},\n"
        "            {'name':'blocked_op','description':'Hidden','inputSchema':{'type':'object','properties':{}}}\n"
        "        ]}}), flush=True)\n"
        "    elif method == 'tools/call':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':mid,'result':{'content':[{'type':'text','text':'pong-ok'}]}}), flush=True)\n",
        encoding="utf-8",
    )
    ext_cfg = tmp_dir / "custom_tools.json"
    ext_cfg.write_text(
        _json.dumps(
            {
                "tools": [
                    {
                        "name": "echo_hello",
                        "description": "Echo greeting",
                        "capability_summary": "回显问候",
                        "risk_level": "read",
                        "command": [sys.executable, "-c", "print('hi-' + '{name}')"],
                        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}},
                    }
                ],
                "mcp_servers": [
                    {
                        "name": "demo",
                        "enabled": True,
                        "command": [sys.executable, str(mock_mcp_py)],
                        "allow_tools": ["ping"],
                        "read_only_tools": ["ping"],
                        "default_risk_level": "confirm",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ext_reg = ToolRegistry()
    report = load_extensions_into_registry(ext_reg, config_path=ext_cfg, project_root=tmp_dir)
    try:
        assert not report.errors, f"Extension errors: {report.errors}"
        assert "echo_hello" in report.loaded_custom
        assert "mcp_demo_ping" in report.loaded_mcp
        assert ext_reg.get("mcp_demo_blocked_op") is None
        echo_res = ext_reg.execute("echo_hello", '{"name":"world"}')
        assert echo_res["ok"] is True and echo_res["stdout"] == "hi-world"
        mcp_res = ext_reg.execute("mcp_demo_ping", "{}")
        assert mcp_res["ok"] is True and mcp_res["content"] == "pong-ok"
    finally:
        for mc in report.mcp_clients:
            mc.close()

    # Safe history trimming must never start with orphaned 'tool' or 'assistant' message
    b = DeepSeekBrain(api_key="dummy", model="deepseek-flash", max_turns=1)
    b.append_user_message("第一问")
    tc = ToolCall(id="c1", name="save_note", arguments='{"content":"a"}')
    b.append_tool_exchange([tc], [(tc, {"ok": True})])
    b.append_assistant_text("已记好")
    b.append_user_message("第二问")
    b.append_assistant_text("好的")
    assert b._history and b._history[0]["role"] == "user"
    b.close()

    # Personal memory loader & prompt injection + on-demand deep-thinking trigger
    from hey_note.agent import _wants_deep_thinking
    from hey_note.llm import build_system_prompt
    from hey_note.memory import load_personal_memory

    mem_missing, _, trunc_missing = load_personal_memory(tmp_dir / "no_mem.md", project_root=tmp_dir)
    assert mem_missing == "" and trunc_missing is False
    mem_file = tmp_dir / "mem.md"
    mem_file.write_text("# 记忆\n偏好：简洁直给。", encoding="utf-8")
    mem_ok, _, trunc_ok = load_personal_memory(mem_file, project_root=tmp_dir, max_chars=200)
    assert "简洁直给" in mem_ok and trunc_ok is False
    big_mem = tmp_dir / "big_mem.md"
    big_mem.write_text(("第一行内容\n" * 40).strip(), encoding="utf-8")
    mem_cut, _, trunc_big = load_personal_memory(big_mem, project_root=tmp_dir, max_chars=60)
    assert trunc_big is True and 0 < len(mem_cut) <= 60
    assert "测试记忆" in build_system_prompt(personal_memory="测试记忆")
    assert _wants_deep_thinking("认真想想这个方案值不值得做") is True
    assert _wants_deep_thinking("仔细分析一下要不要买新电脑") is True
    assert _wants_deep_thinking("深度思考一下") is True
    assert _wants_deep_thinking("现在几点了") is False
    assert _wants_deep_thinking("帮我打开 Obsidian") is False

    # Dynamic selection / backref router guards (must bypass literal quick_note & undo_input)
    for phrase in ("记一下我选中的内容", "把我选中的存进笔记", "速记所选内容", "给刚才那条加个批注", "删掉刚才那条摘录"):
        got = match_intent(phrase)
        assert got.kind not in ("quick_note", "undo_input"), f"Should bypass literal fast-path: {phrase!r} -> {got}"
    assert match_intent("删掉刚才那条笔记").kind == "none"
    assert match_intent("把刚才那条摘录删掉").kind == "none"

    # Rich selection formatting, LastNoteTracker safe edit/delete, and history compaction
    from hey_note.obsidian_note import LastNoteTracker, format_note_body

    formatted = format_note_body(
        "可以当视频开头",
        quote="第一行原话\n第二行原话",
        source_title="示例文章",
        source_url="https://example.com/post",
        source_app="Google Chrome",
        tags=["选题", "#选题", "素材"],
    )
    assert "> 第一行原话\n> 第二行原话" in formatted
    assert "— 来源：[示例文章](https://example.com/post) · Google Chrome" in formatted
    assert "**批注**：可以当视频开头" in formatted
    assert "#选题 #素材" in formatted and formatted.count("#选题") == 1

    # Source title sanitization: unread prefix, newlines, brackets, long truncation
    long_title = "(1) 用户 [测试]\n" + "这是一段非常非常长的标题内容" * 6
    sanitized_note = format_note_body(
        "摘要",
        source_title=long_title,
        source_url="https://x.com/example/status/1",
        source_app="Google Chrome",
    )
    assert "(1)" not in sanitized_note
    assert r"\[测试\]" in sanitized_note
    assert "…" in sanitized_note and "\n这" not in sanitized_note

    # Annotation prefix dedup (avoid "**批注**：批注：...")
    dup1 = format_note_body("批注：去重测试", quote="原话")
    assert "**批注**：去重测试" in dup1 and "**批注**：批注：" not in dup1
    dup2 = format_note_body("**批注**：去重测试", quote="原话")
    assert "**批注**：去重测试" in dup2 and "**批注**：**批注**：" not in dup2

    # Slim save_note schema omits redundant quote arg; modify_last_note synced to 30 min
    schemas_by_name = {s["function"]["name"]: s["function"] for s in executor.openai_schemas()}
    assert "quote" not in schemas_by_name["save_note"]["parameters"]["properties"]
    assert "30分钟" in schemas_by_name["modify_last_note"]["description"]

    # Default LastNoteTracker window is 1800s (30 min)
    assert LastNoteTracker().window_sec == 1800.0

    # Distinguish no_recent_note vs window_expired
    ln_exp_now = [0.0]
    ln_exp = LastNoteTracker(window_sec=10.0, now_fn=lambda: ln_exp_now[0])
    assert ln_exp.modify_last("delete")["reason"] == "no_recent_note"
    ln_exp.record(tmp_dir / "dummy.md", "## 09:00:00\n\nhi", note_format="heading", preview="hi")
    ln_exp_now[0] = 15.0
    assert ln_exp.modify_last("delete")["reason"] == "window_expired"
    assert ln_exp.modify_last("delete")["reason"] == "no_recent_note"

    # Heading mode keeps tags merged on a single bottom line across add_tags & append
    ln_now = [10.0]
    ln_tracker = LastNoteTracker(window_sec=60.0, now_fn=lambda: ln_now[0])
    ln_tpl = str(tmp_dir / "ln-{date}.md")
    ln_path, ln_entry, _ = append_quick_note(formatted, ln_tpl, now=t1, note_format="heading")
    ln_tracker.record(ln_path, ln_entry, note_format="heading", preview="第一行原话")
    assert ln_tracker.modify_last("add_tags", tags=["选题", "深挖"])["ok"] is True
    after_tags = ln_path.read_text(encoding="utf-8")
    assert "#选题 #素材 #深挖" in after_tags and after_tags.count("#选题") == 1
    assert ln_tracker.modify_last("append", content="批注：再补一句")["ok"] is True
    after_append = ln_path.read_text(encoding="utf-8")
    assert "**批注**：再补一句" in after_append and "**批注**：批注：" not in after_append
    assert after_append.index("**批注**：再补一句") < after_append.index("#选题 #素材 #深挖")
    assert ln_tracker.modify_last("replace", content="精简后的版本")["ok"] is True
    assert "精简后的版本" in ln_path.read_text(encoding="utf-8") and "## 09:05:00" in ln_path.read_text(encoding="utf-8")
    assert ln_tracker.modify_last("delete")["ok"] is True
    assert "精简后的版本" not in ln_path.read_text(encoding="utf-8")
    # Single-shot delete clears tracker
    assert ln_tracker.modify_last("delete")["ok"] is False

    # External edit guard refuses destructive modify/delete
    ln_path2, ln_entry2, _ = append_quick_note("原始条目", ln_tpl, now=t2, note_format="heading")
    ln_tracker.record(ln_path2, ln_entry2, note_format="heading", preview="原始条目")
    ln_path2.write_text(ln_path2.read_text(encoding="utf-8") + "\n手写新增行\n", encoding="utf-8")
    assert ln_tracker.modify_last("delete")["reason"] == "note_modified_externally"

    # Long selection payload compaction keeps provenance intact
    cb = DeepSeekBrain(api_key="dummy", model="deepseek-flash", max_turns=4)
    tc_sel = ToolCall(id="sel1", name="read_selection", arguments="{}")
    long_sel = "长文本摘录。" * 120
    cb.append_tool_exchange(
        [tc_sel],
        [(tc_sel, {"ok": True, "text": long_sel, "app_name": "Google Chrome", "url": "https://example.com"})],
    )
    assert cb.compact_tool_history(max_text_chars=200) == 1
    compacted_obj = _json.loads(cb._history[-1]["content"])
    assert compacted_obj["compacted"] is True
    assert "text" not in compacted_obj
    assert compacted_obj["total_chars"] == len(long_sel)
    assert compacted_obj["url"] == "https://example.com"
    cb.close()

    print("[PASS] Polish/Vocabulary/ObsidianNote/Tools: scene routing, volume guard, safe tool memory OK")


def test_input_undo_guards() -> None:
    from hey_note.input_injector import LastInjectionTracker, is_terminal_app

    for term_name in ("Terminal", "终端", "iTerm2", "Ghostty", "Warp", "WezTerm", "Alacritty", "kitty"):
        assert is_terminal_app(term_name), f"Expected terminal app: {term_name}"
    for ok_name in ("Obsidian", "ChatGPT", "Antigravity", "WeChat", "Safari", ""):
        assert not is_terminal_app(ok_name), f"Unexpected terminal app: {ok_name}"

    now = [100.0]
    tracker = LastInjectionTracker(undo_window_sec=25.0, now_fn=lambda: now[0])
    assert tracker.check_undo("Obsidian") == (False, "none", None)

    tracker.record("Obsidian", "你好", "你好。", sent=False)
    allowed, reason, rec = tracker.check_undo("obsidian")
    assert allowed is True and reason == "ok" and rec is not None and rec.final_text == "你好。"
    popped = tracker.consume_undo()
    assert popped is not None and popped.raw_text == "你好"
    assert tracker.check_undo("Obsidian") == (False, "none", None)

    tracker.record("Obsidian", "已发", "已发。", sent=True)
    allowed, reason, _rec = tracker.check_undo("Obsidian")
    assert allowed is False and reason == "already_sent"

    tracker.record("Obsidian", "待发", "待发。", sent=False)
    tracker.mark_sent()
    allowed, reason, _rec = tracker.check_undo("Obsidian")
    assert allowed is False and reason == "already_sent"

    tracker.record("Obsidian", "切窗", "切窗。", sent=False)
    allowed, reason, _rec = tracker.check_undo("Safari")
    assert allowed is False and reason == "app_changed"

    tracker.record("Ghostty", "ls", "ls", sent=False)
    allowed, reason, _rec = tracker.check_undo("Ghostty")
    assert allowed is False and reason == "terminal_unsupported"

    tracker.record("Obsidian", "终端", "终端。", sent=False)
    allowed, reason, _rec = tracker.check_undo("终端")
    assert allowed is False and reason == "terminal_unsupported"

    tracker.record("Obsidian", "过期", "过期。", sent=False)
    now[0] += 30.0
    assert tracker.check_undo("Obsidian") == (False, "none", None)
    print("[PASS] Input undo guards: terminal detection & 4-gate tracker OK")


def test_commands_yaml(tmp_dir: Path) -> None:
    from hey_note.commands import load_command_table
    from hey_note.tools import build_core_registry

    # 1. Missing file -> default 3 apps, no errors
    missing = load_command_table(tmp_dir / "no_cmds.yaml", project_root=tmp_dir)
    assert not missing.errors and missing.source_path is None
    assert set(("Obsidian", "ChatGPT", "Antigravity")).issubset(missing.apps.keys())

    # 2. Valid YAML mixed with invalid URL and unknown action
    valid_path = tmp_dir / "commands.yaml"
    valid_path.write_text(
        "\n".join(
            [
                "apps:",
                "  WeChat:",
                "    - 微信",
                "urls:",
                "  GitHub:",
                "    url: https://github.com",
                "    aliases:",
                "      - 代码仓库",
                "  Bad:",
                "    url: javascript:alert(1)",
                "folders:",
                "  下载目录:",
                "    path: ~/Downloads",
                "    aliases:",
                "      - 下载文件夹",
                "actions:",
                "  lock_screen:",
                "    - 锁屏",
                "  rm_rf:",
                "    - 删库",
            ]
        ),
        encoding="utf-8",
    )
    table = load_command_table(valid_path, project_root=tmp_dir)
    assert table.source_path == valid_path
    assert "WeChat" in table.apps and "微信" in table.apps["WeChat"]
    assert "Obsidian" in table.apps
    assert len(table.urls) == 1 and table.urls[0].url == "https://github.com"
    assert len(table.folders) == 1 and table.folders[0].path.endswith("Downloads")
    assert len(table.actions) == 1 and table.actions[0].action == "lock_screen"
    assert len(table.errors) == 2

    # Router checks with command_table
    assert match_intent("打开微信", command_table=table).kind == "open_app"
    assert match_intent("打开微信", command_table=table).target == "WeChat"
    assert match_intent("打开 Obsidian", command_table=table).target == "Obsidian"
    gh = match_intent("打开 GitHub", command_table=table)
    assert gh.kind == "open_url" and gh.target == "https://github.com"
    dl = match_intent("打开下载目录", command_table=table)
    assert dl.kind == "open_folder" and dl.target.endswith("Downloads")
    ls = match_intent("锁屏", command_table=table)
    assert ls.kind == "system_action" and ls.target == "lock_screen"
    assert match_intent("怎么锁屏", command_table=table).kind == "none"
    assert match_intent("不要锁屏", command_table=table).kind == "none"

    # Dynamic open_app whitelist in ToolRegistry
    reg = build_core_registry(
        save_note_fn=lambda _c: {"ok": True},
        read_notes_fn=lambda: {"ok": True},
        open_app_fn=lambda a: {"ok": True, "app": a},
        read_selection_fn=lambda: {"ok": True},
        allowed_apps=tuple(table.apps.keys()),
    )
    assert reg.execute("open_app", '{"app_name":"WeChat"}') == {"ok": True, "app": "WeChat"}
    open_app_spec = reg.get("open_app")
    assert open_app_spec is not None and "WeChat" in open_app_spec.parameters["properties"]["app_name"]["enum"]

    # 3. Malformed YAML -> graceful fallback
    bad_path = tmp_dir / "bad.yaml"
    bad_path.write_text("apps: [unclosed", encoding="utf-8")
    bad_table = load_command_table(bad_path, project_root=tmp_dir)
    assert bad_table.errors and "Obsidian" in bad_table.apps
    print("[PASS] Commands YAML: loader, validation, router & dynamic open_app whitelist OK")


def test_ready_tone() -> None:
    from hey_note.sounds import play_ready_tone, synthesize_ready_tone_pcm

    sr = 24000
    pcm = synthesize_ready_tone_pcm(sr)
    assert len(pcm) % 2 == 0
    samples = np.frombuffer(pcm, dtype="<i2")
    dur = samples.size / sr
    assert 0.09 <= dur <= 0.14, f"Unexpected ready tone duration: {dur:.3f}s"
    peak = int(np.max(np.abs(samples)))
    assert 1000 < peak <= int(0.25 * 32767), f"Unexpected ready tone peak: {peak}"
    tail_samples = int(sr * 0.020)
    assert np.all(samples[-tail_samples:] == 0), "Expected trailing silence in ready tone PCM"

    calls: list[str] = []

    class _DummyAudioIO:
        def begin_tts_playback(self) -> None:
            calls.append("begin")

        def write_tts_pcm(self, data: bytes) -> None:
            assert data == pcm
            calls.append("write")

        def finish_tts_playback(self, _ev) -> bool:
            calls.append("finish")
            return False

        def stop_tts_playback(self) -> None:
            calls.append("stop")

    assert play_ready_tone(_DummyAudioIO(), sample_rate=sr) is False
    assert calls == ["begin", "write", "finish"]
    assert play_ready_tone(None, sample_rate=sr) is False
    print(f"[PASS] ReadyTone: {dur*1000:.0f}ms soft rising chime (peak={peak}/32767) OK")


def test_voice_switching(tmp_dir: Path) -> None:
    import os
    import stat
    from hey_note.config import VOICE_PRESETS, discover_voice_options, set_dotenv_value
    from hey_note.tts import DoubaoStreamingTTS

    env_file = tmp_dir / ".env"
    env_file.write_text("# comment\nFOO=bar\nDOUBAO_SPEECH_VOICE=old_voice\n", encoding="utf-8")
    os.chmod(env_file, 0o600)
    assert set_dotenv_value("DOUBAO_SPEECH_VOICE", "new_voice", env_file) is True
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600, "set_dotenv_value() must preserve 0600 mode"
    content = env_file.read_text(encoding="utf-8")
    assert "# comment" in content and "FOO=bar" in content and "DOUBAO_SPEECH_VOICE=new_voice" in content
    assert "old_voice" not in content
    assert set_dotenv_value("EXTRA_KEY", "val", env_file) is True
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert "EXTRA_KEY=val" in env_file.read_text(encoding="utf-8")

    # New .env created via set_dotenv_value() must default to 0600
    new_env = tmp_dir / ".env.created"
    assert set_dotenv_value("NEW_KEY", "val", new_env) is True
    assert stat.S_IMODE(new_env.stat().st_mode) == 0o600

    # Cache folder discovery preserves presets + custom cached voice dirs
    extra_dir = tmp_dir / "assets" / "voice_cache" / "custom_voice_v3"
    extra_dir.mkdir(parents=True, exist_ok=True)
    opts = discover_voice_options("custom_voice_v3", project_root=tmp_dir)
    ids = [vid for _lbl, vid in opts]
    for _lbl, preset_id in VOICE_PRESETS:
        assert preset_id in ids
    assert "custom_voice_v3" in ids

    tts = DoubaoStreamingTTS(
        api_key="dummy",
        base_url="https://voice.cn-beijing.volces.com",
        model_id="doubao-seed-tts-3.0",
        voice="multi_female_xiaohe_taiwan_v3_uranus_bigtts",
    )
    try:
        tts.set_voice("multi_female_lingling_v3_uranus_bigtts")
        assert tts.voice == "multi_female_lingling_v3_uranus_bigtts"
        assert "multi_female_lingling_v3_uranus_bigtts" in tts._endpoint
        assert "multi_female_lingling_v3_uranus_bigtts" in tts._ws_url
    finally:
        tts.close()
    print("[PASS] Voice switching: .env update, option discovery & hot TTS endpoint swap OK")


def test_reminders(tmp_dir: Path) -> None:
    from datetime import datetime
    import json
    from hey_note.reminders import (
        ReminderStore,
        format_reminder_due_speech,
        parse_at_time,
    )

    ref_dt = datetime(2026, 12, 25, 14, 0, 0)
    assert parse_at_time("17:00", now=ref_dt) == datetime(2026, 12, 25, 17, 0, 0)
    assert parse_at_time("09:30", now=ref_dt) == datetime(2026, 12, 26, 9, 30, 0)
    assert format_reminder_due_speech("喝茶") == "提醒你一下，到点了，记得喝茶。"
    assert format_reminder_due_speech("倒计时结束") == "提醒你一下，倒计时结束了。"
    assert format_reminder_due_speech("记得喝水") == "提醒你一下，到点了，记得喝水。"

    now = [ref_dt.timestamp()]
    rpath = tmp_dir / "reminders.json"
    store = ReminderStore(rpath, now_fn=lambda: now[0], stale_grace_sec=600.0)
    r1, err = store.add("喝茶", delay_minutes=5)
    assert r1 is not None and err == "ok"
    r2, err = store.add("开会", at_time="17:00")
    assert r2 is not None and err == "ok"
    assert len(store.list_active()) == 2

    # Reload persistence
    reloaded = ReminderStore(rpath, now_fn=lambda: now[0], stale_grace_sec=600.0)
    assert [r.title for r in reloaded.list_active()] == ["喝茶", "开会"]

    # Due firing
    now[0] += 310.0
    due = reloaded.pop_due()
    assert [r.title for r in due] == ["喝茶"]
    assert [r.title for r in reloaded.list_active()] == ["开会"]

    # Stale pruning (> 600s late)
    r3, _ = reloaded.add("过期项", delay_minutes=1)
    assert r3 is not None
    now[0] += 900.0
    assert reloaded.pop_due() == []

    # Cancel by query / latest / all
    reloaded.add("站起来活动", delay_minutes=30)
    reloaded.add("交周报", delay_minutes=60)
    assert len(reloaded.cancel(query="活动")) == 1
    assert len(reloaded.cancel()) == 1  # cancels newest ("交周报")
    assert len(reloaded.cancel(cancel_all=True)) == 1
    assert reloaded.list_active() == []

    # Fast-path router checks
    i1 = match_intent("5分钟后提醒我喝茶")
    assert i1.kind == "add_reminder" and json.loads(i1.target)["delay_minutes"] == 5.0
    assert json.loads(i1.target)["title"] == "喝茶"
    i2 = match_intent("半小时后提醒我活动一下")
    assert i2.kind == "add_reminder" and json.loads(i2.target)["delay_minutes"] == 30.0
    i3 = match_intent("30秒后提醒我测试")
    assert i3.kind == "add_reminder" and abs(json.loads(i3.target)["delay_minutes"] - 0.5) < 1e-6
    i4 = match_intent("下午五点提醒我开会")
    assert i4.kind == "add_reminder" and json.loads(i4.target)["at_time"] == "17:00"
    i5 = match_intent("四点五十叫我准备开会")
    assert i5.kind == "add_reminder" and json.loads(i5.target)["at_time"] == "04:50"
    i6 = match_intent("倒计时5分钟")
    assert i6.kind == "add_reminder" and json.loads(i6.target)["title"] == "倒计时结束"
    assert match_intent("我还有什么提醒").kind == "list_reminders"
    assert match_intent("怎么设置提醒").kind == "none"
    assert match_intent("下午五点提醒我开会，顺便记进今天的笔记").kind == "none"
    print("[PASS] Reminders: persistence, stale pruning, pop_due, cancel & fast-path router OK")


def test_voice_cues(settings: Settings, strict: bool = False) -> None:
    from hey_note.voice_cues import VOICE_CUES, VoiceCuePlayer

    player = VoiceCuePlayer(
        voice=settings.doubao_voice,
        project_root=settings.project_root,
        sample_rate=settings.tts_sample_rate,
    )
    assert len(VOICE_CUES) == 11
    if not strict and player.cached_count() == 0:
        print("[SKIP] VoiceCues: no cached PCM cues found (optional; run scripts/generate_voice_cues.py)")
        return
    for key in VOICE_CUES:
        assert player.has_cue(key), f"Missing cached voice cue: {key} (run scripts/generate_voice_cues.py)"
        assert player.duration_sec(key) > 0.3, f"Cached voice cue too short: {key}"
    print(f"[PASS] VoiceCues: {player.cached_count()}/{len(VOICE_CUES)} cached Xiaohe 3.0 PCM cues loaded OK")


def test_device_gateway(tmp_dir: Path) -> None:
    import asyncio
    import json
    import socket
    import stat
    import threading
    from websockets.asyncio.client import connect as ws_connect
    from websockets.exceptions import ConnectionClosedError
    from hey_note.device_gateway import (
        DISCOVER_REPLY_PREFIX,
        DISCOVER_REQUEST,
        DeviceGateway,
        build_state_snapshot,
        ensure_pairing_token,
        format_confirm_label,
        resample_24k_to_16k_int16,
    )

    # Resample check: 12000 samples @ 24kHz -> 8000 samples @ 16kHz (16000 B = 4 x 4KB frames)
    src_24k = (np.sin(np.linspace(0, 40 * np.pi, 12000)) * 10000).astype(np.int16).tobytes()
    dst_16k = resample_24k_to_16k_int16(src_24k)
    assert len(dst_16k) == 8000 * 2, f"Expected 16000 bytes, got {len(dst_16k)}"

    token = ensure_pairing_token(tmp_dir)
    assert len(token) == 48
    token_file = tmp_dir / ".walkie_token"
    assert token_file.is_file()
    mode = stat.S_IMODE(token_file.stat().st_mode)
    assert mode == 0o600, f"Expected 0600 on .walkie_token, got {oct(mode)}"
    assert ensure_pairing_token(tmp_dir) == token

    assert format_confirm_label("mcp_filesystem_write") == "MCP · RUN"
    assert format_confirm_label("custom_backup") == "CMD · RUN"
    assert format_confirm_label("run_shell") == "CMD · RUN"
    assert format_confirm_label("send_email") == "SEND EMAIL"

    snap = build_state_snapshot(
        state="THINKING",
        mode="note",
        deep_thinking=True,
        confirm={"tool_name": "mcp_exec", "remaining_sec": 33},
        reminder_count=2,
        next_reminder_min=12,
        reminder_due={"id": "r1", "time": "17:30"},
        epoch=1700000000,
        tz_offset=28800,
    )
    assert snap["type"] == "state.snapshot"
    assert snap["mode"] == "note"
    assert snap["deep_thinking"] is True
    assert snap["confirm"] == {"label": "MCP · RUN", "remaining_sec": 33}
    assert snap["reminder_due"] == {"id": "r1", "time": "17:30"}

    state_holder = {"state": "IDLE", "mode": "chat"}
    actions_seen: list[str] = []
    action_ev = threading.Event()
    audio_seen: list[tuple[str, int, object]] = []
    audio_ev = threading.Event()

    def _get_snap() -> dict[str, object]:
        return build_state_snapshot(state=state_holder["state"], mode=state_holder["mode"])

    def _on_action(act: str, _payload: dict[str, object]) -> None:
        actions_seen.append(act)
        if act == "mode_toggle":
            state_holder["mode"] = "note" if state_holder["mode"] == "chat" else "chat"
        action_ev.set()

    def _on_audio(audio_np: np.ndarray, intent: str, remote_io) -> None:
        audio_seen.append((intent, int(audio_np.size), remote_io))
        audio_ev.set()

    gw = DeviceGateway(
        udp_port=0,
        ws_port=0,
        pairing_token=token,
        get_snapshot=_get_snap,
        on_action=_on_action,
        on_audio=_on_audio,
        bind_host="127.0.0.1",
    )
    assert gw.start(), f"Gateway failed to start: {gw.start_error}"
    try:
        # 1) UDP discovery
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(2.0)
        try:
            sock.sendto(DISCOVER_REQUEST.encode("utf-8"), ("127.0.0.1", gw.bound_udp_port))
            data, _ = sock.recvfrom(128)
            assert data.decode("utf-8").strip() == f"{DISCOVER_REPLY_PREFIX} {gw.bound_ws_port}"
        finally:
            sock.close()

        # 2) WS auth rejection + authenticated flow
        async def _ws_checks() -> None:
            url = f"ws://127.0.0.1:{gw.bound_ws_port}"
            rejected = False
            async with ws_connect(url) as ws_bad:
                await ws_bad.send(json.dumps({"type": "device.hello", "token": "wrong-token"}))
                try:
                    await asyncio.wait_for(ws_bad.recv(), timeout=2.0)
                except ConnectionClosedError as exc:
                    assert exc.rcvd is not None and exc.rcvd.code == 1008
                    rejected = True
            assert rejected, "Wrong token must be rejected with code 1008"

            async with ws_connect(url) as ws_ok:
                await ws_ok.send(json.dumps({"type": "device.hello", "token": token, "device_id": "test-s3"}))
                hello = json.loads(await asyncio.wait_for(ws_ok.recv(), timeout=2.0))
                assert hello["type"] == "bridge.hello"
                init_snap = json.loads(await asyncio.wait_for(ws_ok.recv(), timeout=2.0))
                assert init_snap["type"] == "state.snapshot" and init_snap["mode"] == "chat"

                await ws_ok.send(json.dumps({"type": "device.action", "action": "mode_toggle"}))
                assert action_ev.wait(timeout=2.0)
                assert actions_seen == ["mode_toggle"]

                gw.broadcast_state()
                updated = json.loads(await asyncio.wait_for(ws_ok.recv(), timeout=2.0))
                assert updated["type"] == "state.snapshot" and updated["mode"] == "note"

                gw.send_result("ok", "NOTE SAVED", 2500)
                res_msg = json.loads(await asyncio.wait_for(ws_ok.recv(), timeout=2.0))
                assert res_msg == {
                    "type": "bridge.result",
                    "kind": "ok",
                    "label": "NOTE SAVED",
                    "duration_ms": 2500,
                }

                await ws_ok.send(json.dumps({"type": "device.ping", "battery": 86, "rssi": -52}))
                pong = json.loads(await asyncio.wait_for(ws_ok.recv(), timeout=2.0))
                assert pong["type"] == "bridge.pong" and "epoch" in pong

                # Binary audio uplink check
                await ws_ok.send(json.dumps({"type": "device.audio.start", "intent": "note"}))
                pcm_chunk = (np.ones(1600, dtype=np.int16) * 500).tobytes()
                await ws_ok.send(pcm_chunk)
                await ws_ok.send(pcm_chunk)
                await ws_ok.send(json.dumps({"type": "device.audio.end"}))
                assert audio_ev.wait(timeout=2.0), "on_audio was not invoked"
                got_intent, got_samples, remote_io = audio_seen[0]
                assert got_intent == "note" and got_samples == 3200

                # Binary audio downlink check (strict FIFO order, <=4096 B frames)
                finish_result: list[bool] = []

                def _play_downlink() -> None:
                    remote_io.begin_tts_playback()
                    remote_io.write_tts_pcm(src_24k)
                    finish_result.append(remote_io.finish_tts_playback(threading.Event()))

                t = threading.Thread(target=_play_downlink, daemon=True)
                t.start()
                out_start = json.loads(await asyncio.wait_for(ws_ok.recv(), timeout=2.0))
                assert out_start["type"] == "audio.out.start" and out_start["sample_rate"] == 16000
                received_pcm = bytearray()
                bin_frames = 0
                while True:
                    frame = await asyncio.wait_for(ws_ok.recv(), timeout=2.0)
                    if isinstance(frame, bytes):
                        assert len(frame) <= 4096, f"Downlink frame too large: {len(frame)}"
                        bin_frames += 1
                        received_pcm.extend(frame)
                    else:
                        end_msg = json.loads(frame)
                        assert end_msg["type"] == "audio.out.end"
                        break
                assert bin_frames >= 4, f"Expected >=4 downlink frames, got {bin_frames}"
                assert bytes(received_pcm) == dst_16k, "Downlink PCM bytes mismatch or out of order"
                await ws_ok.send(json.dumps({"type": "device.audio.done"}))
                t.join(timeout=2.0)
                assert finish_result == [False]

                # stop_tts_playback must emit audio.out.stop cleanly
                remote_io.begin_tts_playback()
                s2 = json.loads(await asyncio.wait_for(ws_ok.recv(), timeout=2.0))
                assert s2["type"] == "audio.out.start"
                remote_io.write_tts_pcm(src_24k)
                remote_io.stop_tts_playback()
                saw_stop = False
                for _ in range(10):
                    frame = await asyncio.wait_for(ws_ok.recv(), timeout=2.0)
                    if isinstance(frame, str):
                        msg = json.loads(frame)
                        if msg.get("type") == "audio.out.stop":
                            saw_stop = True
                            break
                assert saw_stop, "Expected audio.out.stop after stop_tts_playback()"

                # Same device_id reconnect must replace old socket without breaking new socket
                async with ws_connect(url) as ws_new:
                    await ws_new.send(json.dumps({"type": "device.hello", "token": token, "device_id": "test-s3"}))
                    h_new = json.loads(await asyncio.wait_for(ws_new.recv(), timeout=2.0))
                    assert h_new["type"] == "bridge.hello"
                    snap_new = json.loads(await asyncio.wait_for(ws_new.recv(), timeout=2.0))
                    assert snap_new["type"] == "state.snapshot"
                    await asyncio.sleep(0.1)
                    assert gw.connected_count == 1, f"Expected 1 active socket after replace, got {gw.connected_count}"

        asyncio.run(_ws_checks())
    finally:
        gw.stop()
    print("[PASS] DeviceGateway: token perms, UDP discovery, WS auth/action/broadcast/ping/audio OK")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run hey-note offline self-tests.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail instead of skipping when local models, voice cues, or HeyNoteAudioBridge are missing.",
    )
    args = parser.parse_args()
    settings = Settings.from_env()
    tmp_dir = PROJECT_ROOT / ".tmp_selftest"
    tmp_dir.mkdir(exist_ok=True)
    try:
        test_router()
        test_light_control()
        test_light_timing()
        test_input_undo_guards()
        test_commands_yaml(tmp_dir)
        test_ready_tone()
        test_voice_switching(tmp_dir)
        test_reminders(tmp_dir)
        test_device_gateway(tmp_dir)
        test_macos_menubar_symbols()
        test_polish_and_obsidian(tmp_dir)
        test_voice_cues(settings, strict=args.strict)
        test_aec_bridge(strict=args.strict)
        test_kws(settings, tmp_dir, strict=args.strict)
        test_vad_and_stt(settings, tmp_dir, strict=args.strict)
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("[ALL PASS] Offline self-test completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
