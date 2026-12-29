"""Zero-latency deterministic local intent router for hey-note."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import re
import subprocess
import sys
from typing import TYPE_CHECKING

from .config import DEFAULT_APP_ALIASES
from .home_assistant import LIGHT_EFFECTS

if TYPE_CHECKING:
    from .commands import CommandTable

_WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:你好|您好|你号|尼好)[\s,，、]*(?:露西|路西|鲁西|陆西|卢西|璐西|吕西|录西|陆希|露希|露茜|鹿西|luc(?:y|i|ie))|"
    r"(?:嗨|海|嘿)[\s,，、]*(?:露西|路西|鲁西|陆西|卢西|璐西|吕西|luc(?:y|i|ie))"
    r")"
    r"[\s,，。.!！?？:：、]*",
    re.IGNORECASE,
)

_LEADING_FILLER_RE = re.compile(
    r"^(?:呃|嗯|啊|哦|诶|哎|那个|就是说|就是|好的|好|行|对了|对|那|然后)[\s,，。.!！?？:：、]+"
)

_PUNCT_RE = re.compile(r"[\s,，。.!！?？:：;；、\"'“”‘’()（）\[\]【】]+")

_OPEN_ACTION_RE = re.compile(r"\[\[OPEN:([^\[\]]+)\]\]", re.IGNORECASE)

_OPEN_VERBS = (
    "打开",
    "开启",
    "启动",
    "切到",
    "切换到",
    "拉起",
    "帮我开",
    "开一下",
    "open",
    "launch",
    "start",
    "switchto",
)

_OPEN_VERB_TAIL_RE = re.compile(
    r"(?:" + "|".join(re.escape(v) for v in sorted(_OPEN_VERBS, key=len, reverse=True)) + r")(.+)$"
)

_SLEEP_ASR_EXACT_HOMOPHONES = frozenset(
    {
        "退租",
        "退租吧",
        "退租了",
        "最初",
        "最初吧",
        "最粗",
        "退初",
        "退粗",
        "推出",
        "推出吧",
        "退去",
    }
)

_SLEEP_PHRASES = (
    "退出语音输入",
    "退出输入模式",
    "退出记笔记",
    "退出对话",
    "退出输入",
    "退出速记",
    "退出记录",
    "先退出了",
    "退出了",
    "退出吧",
    "退出",
    "不输了",
    "不记了",
    "退下吧",
    "先退下吧",
    "先退下",
    "退下",
    "闭嘴",
    "没事了",
    "没什么事",
    "没什么可说的",
    "没有什么可说的",
    "没别的事",
    "先不打扰",
    "不用管我",
    "不用了",
    "停止",
    "先这样",
    "安静",
    "休眠",
    "再见",
    "拜拜",
    "算了",
    "取消",
    "stop",
    "cancel",
    "sleep",
    "nevermind",
    "dismiss",
)

_CLEAR_MEMORY_PHRASES = (
    "清空记忆",
    "清除记忆",
    "忘记刚才",
    "新对话",
    "重新开始",
    "reset",
    "clearmemory",
    "newchat",
)

_SEND_NOW_EXACT = {
    "发送",
    "点发送",
    "点击发送",
    "直接发送",
    "帮我发送",
    "帮我发",
    "现在发送",
    "帮我发出去",
    "发出去吧",
    "发出去",
    "回车发送",
    "按回车",
    "回车",
    "提交",
    "send",
    "sendit",
    "submit",
}

_TRAILING_SEND_RE = re.compile(
    r"[\s,，。.!！?？:：;；、]*"
    r"(?:然后点击发送|并点击发送|并且发送|然后发送|直接发送|点击发送|帮我发送|回车发送|并回车|然后回车|并发送|发送一下|发送|然后发出去|并发出去|并且发出去|直接发出去|帮我发出去|发出去|and\s+send|then\s+send|send\s+it|send)"
    r"[\s,，。.!！?？:：;；、]*$",
    re.IGNORECASE,
)

_UNDO_REF = r"(?:刚才|刚刚|上一次|上次|上一[句段条次]|前一次|前一[句段]|这一次|这[句段条次]|那[句段条次])"
_UNDO_REF_NOUN = r"(?:语音)?(?:输入|输出|听写|打的字|打字|文字|内容|话|字)"
_UNDO_BARE_NOUN = r"(?:语音)?(?:输入|输出|听写)"
_UNDO_TARGET = (
    r"(?:"
    + _UNDO_REF + r"(?:那[句段条次])?(?:的)?(?:" + _UNDO_REF_NOUN + r")?"
    + r"|" + _UNDO_BARE_NOUN
    + r")"
)

_UNDO_REDICTATE_RE = re.compile(
    r"^(?:请帮我|帮我|请|给我)?(?:把?" + _UNDO_TARGET + r")?"
    r"(?:撤回|撤销|删掉|删除|撤掉)(?:一下|" + _UNDO_TARGET + r")?"
    r"[,，、\s]*(?:然后|并|再)?(?:重说|重新说|重输|重新输入|再说一遍|重来)"
    r"[\s,，。.!！?？:：、]*$"
    r"|^(?:undo\s+(?:and\s+)?(?:re-?dictate|redo|re-?type))[\s.!]*$",
    re.IGNORECASE,
)

_UNDO_INPUT_RE = re.compile(
    r"^(?:请帮我|帮我|请|给我)?(?:把?" + _UNDO_TARGET + r")?"
    r"(?:撤回|撤销)(?:一下|" + _UNDO_TARGET + r")?"
    r"[\s,，。.!！?？:：、]*$"
    r"|^(?:请帮我|帮我|请|给我)?把?" + _UNDO_REF + r"(?:那[句段条次])?(?:的)?(?:" + _UNDO_REF_NOUN + r")?(?:删掉|删除|撤掉)(?:吧|一下)?[\s,，。.!！?？:：、]*$"
    r"|^(?:请帮我|帮我|请|给我)?(?:删掉|删除|撤掉)" + _UNDO_REF + r"(?:那[句段条次])?(?:的)?(?:" + _UNDO_REF_NOUN + r")?[\s,，。.!！?？:：、]*$"
    r"|^(?:undo(?:\s+(?:that|last|input|typing|dictation))?)[\s.!]*$",
    re.IGNORECASE,
)

_DICTATE_MODE_EXACT = {
    "语音输入",
    "开始输入",
    "进入输入模式",
    "帮我输入",
    "帮我打字",
    "开始打字",
    "输入模式",
    "听写模式",
    "语音听写",
    "重新输入",
    "重输",
    "重新打字",
    "重新听写",
    "开始重新输入",
    "准备好输入",
    "准备输入",
    "现在准备好输入",
    "dictate",
}

_DICTATE_LOC = r"(?:(?:在|往|到)(?:当前的?)?(?:这个)?(?:的)?(?:终端|输入框|对话框|聊天框|窗口|这里)(?:里|中)?)"

_DICTATE_MODE_RE = re.compile(
    r"^\s*(?:然后|接着|那)?(?:重新|再|还|还要|继续)?(?:我现在|现在)?(?:需要你|想要你|想让你|请帮我|帮我|请|我想|我要|给我)?"
    r"(?:帮我|给我)?(?:再|继续|重新|开始|准备好|准备)?"
    + _DICTATE_LOC
    + r"?"
    r"(?:(?:重新|开始|准备好|准备)?(?:语音输入|听写|打字|输入模式|听写模式)|"
    r"打一段字|打点字|"
    r"(?:重新|重)?输入(?:一段|一些|点|个|几句)?(?:内容|话|文字|字)?|"
    r"重输(?:一段|一些|点|个|几句)?(?:内容|话|文字|字)?|"
    r"(?:输出|输)(?:一段|一些|点|个|几句)(?:内容|话|文字|字)?|"
    r"(?:输出|输)(?:内容|话|文字|字))"
    r"[\s,，。.!！?？:：、]*$"
)

_DICTATE_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:请帮我|帮我|给我|请)" + _DICTATE_LOC + r"?|"
    + _DICTATE_LOC + r"(?:帮我|请)?"
    r")(?:语音输入|输入一下|输一下|输入|打字|type|dictate)[\s,，:：、]*(.+)$"
    r"|^\s*(?:语音输入|输入一下|输一下|type|dictate)[\s,，:：、]*(.+)$"
    r"|^\s*输入[\s,，:：、]+(.+)$",
    re.IGNORECASE,
)

_QUICK_NOTE_MODE_EXACT = {
    "速记",
    "语音速记",
    "记一条笔记",
    "借条笔记",
    "记笔记",
    "记灵感",
    "记录灵感",
    "quicknote",
}

_QUICK_NOTE_MODE_RE = re.compile(
    r"^\s*(?:再|还|还要|继续)?(?:请帮我|帮我|请|我想|我要|给我)?(?:再|继续)?"
    r"(?:语音速记|速记一下|速记|记一条笔记|记录一条笔记|记一条灵感|记录一条灵感|记一条|记录一条|记笔记|记录笔记|记录一下|记一下|记灵感|记录灵感|借条笔记|写条笔记|记个笔记)"
    r"[\s,，。.!！?？:：、]*$"
)

_QUICK_NOTE_TAIL_RE = re.compile(
    r"[,，。、\s]*(?:请帮我记录|请帮我进入|帮我记录一下|帮我记录|帮我记一下|帮我记下来|记进笔记|存进笔记|写进笔记)[\s,，。.!！]*$"
)

_QUESTION_WORD_RE = re.compile(r"(?:[?？]|怎么|如何|为什么|什么|吗|呢)")

_COMPOUND_CONNECTOR_RE = re.compile(
    r"(?:然后再|再帮我|再顺手|再顺便|顺手|顺便|并且|同时|接着|然后)"
)
_TASK_VERB_GROUPS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:打开|开启|启动|切到|切换到|open|launch)"),
    re.compile(r"(?:记一下|记下来|记进|存进|写进|速记|记一条|笔记)"),
    re.compile(r"(?:输入|打字|dictate|type)"),
    re.compile(r"(?:选中|划选|高亮|翻译|解释|看看|读取|读一下|查一下)"),
    re.compile(r"(?:音量|声音|静音)"),
    re.compile(r"(?:几点|星期|日期|时间)"),
    re.compile(r"(?:搜索|翻一下|找一下)"),
    re.compile(r"(?:提醒|叫我|喊我|倒计时)"),
)


def _is_compound_request(text: str) -> bool:
    """Detect multi-step compound commands so they route to the autonomous planner."""
    if not _COMPOUND_CONNECTOR_RE.search(text):
        return False
    # Exclude simple one-shot dictation ending in "然后发送" / "然后发出去"
    if re.search(
        r"^(?:请帮我|帮我|给我|请)?" + _DICTATE_LOC + r"?(?:语音输入|输入一下|输一下|输入|打字)",
        text,
    ) and re.search(r"(?:然后|并|并且)(?:点击)?(?:发送|发出去|回车)[\s,，。.!！]*$", text):
        return False
    hits = sum(1 for pat in _TASK_VERB_GROUPS if pat.search(text))
    return hits >= 2

_QUICK_NOTE_PREFIX_RE = re.compile(
    r"^\s*(?:帮我|请帮我|给我)?"
    r"(?:记一条笔记|记一条灵感|记一条|语音速记|速记一下|速记|帮我记一下|记一下|记录灵感|记灵感|存到笔记|存进笔记|写进笔记|quick\s*note|note\s+down)"
    r"[\s,，:：、]*(.+)$",
    re.IGNORECASE,
)

_SELECTION_REF_RE = re.compile(
    r"(?:我?选中的|我?划选的|我?高亮的|选的这(?:个|段|句|些|行|块|词|字)|所选(?:文本|内容|文字|词)|selected\s+(?:text|word|words|code|passage)|this\s+selection)",
    re.IGNORECASE,
)

_BACKREF_RE = re.compile(
    r"(?:刚才那(?:条|段|句|个)|刚才记的|刚刚记的|刚记的|刚才摘录的|上面那(?:条|段|句)|上一条笔记|刚才那条笔记|刚才那条摘录)"
)

_NOTE_UNDO_TARGET_RE = re.compile(r"(?:笔记|摘录|记录|标签|批注)")


_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

_TIME_EXCLUDE_KEYWORDS = (
    "美国",
    "纽约",
    "东京",
    "日本",
    "伦敦",
    "英国",
    "巴黎",
    "法国",
    "澳洲",
    "悉尼",
    "洛杉矶",
    "加州",
    "时差",
    "时区",
    "开会",
    "出发",
    "起床",
    "闹钟",
    "提醒",
    "明天",
    "昨天",
    "后天",
)

_LOCAL_TIME_RE = re.compile(
    r"(?:现在|当前|系统时间|目前)?(?:是)?几点(?:钟)?(?:了)?"
    r"|今天(?:是)?(?:星期|周|礼拜)几"
    r"|今天(?:是)?几月几[号日]"
    r"|今天(?:是)?几[号日]"
    r"|当前时间|系统时间|what\s+time\s+is\s+it",
    re.IGNORECASE,
)

_VOL_UNMUTE_RE = re.compile(r"(?:取消|解除|关闭)静音|(?:恢复|打开)声音|unmute", re.IGNORECASE)
_VOL_MUTE_RE = re.compile(r"(?:系统)?静音|(?:把)?(?:声音|音量)关掉|关闭声音|\bmute\b", re.IGNORECASE)
_VOL_SET_RE = re.compile(
    r"(?:(?:把)?(?:系统)?(?:音量|声音)(?:调到|设成|设为|设置为|调成|调至|改为)|(?:调到|设成|设为|设置为|调成|调至|改为)(?=\s*百分之))"
    r"\s*(?:百分之)?([0-9]{1,3}|[零〇一二两三四五六七八九十百]+|一半|最大|满)%?"
)
_VOL_UP_RE = re.compile(
    r"(?:音量|声音)(?:调大|放大|增大|加大|高一点|大一点|大些)"
    r"|(?:调大|增大|加大)(?:一点)?(?:音量|声音)"
    r"|大声一点"
)
_VOL_DOWN_RE = re.compile(
    r"(?:音量|声音)(?:调小|放小|减小|降低|低一点|小一点|小些)"
    r"|(?:调小|减小|降低)(?:一点)?(?:音量|声音)"
    r"|小声一点"
)
_VOL_GET_RE = re.compile(r"(?:现在|当前)?(?:系统)?音量(?:是)?多少|查一下音量")

_REMINDER_LIST_RE = re.compile(
    r"(?:我?还有什么提醒|我?有什么提醒|有哪些提醒|当前有哪些提醒|查一下提醒|看看提醒|查看提醒|提醒列表)"
)
_REMINDER_REL_RE = re.compile(
    r"^\s*(?:帮我|请帮我|麻烦|请)?(?:定一个?|设一个?|定个|设个)?"
    r"(半|[0-9]{1,3}|[零〇一二两三四五六七八九十]+)\s*(秒钟?|分钟?|个小时|小时|钟头)"
    r"(?:之?后|以后)(?:帮我|请帮我|记得)?(?:提醒我|叫我|喊我|通知我|提醒)(.*)$"
)
_REMINDER_COUNTDOWN_RE = re.compile(
    r"^\s*(?:帮我|请帮我|请)?(?:设一个?|定一个?|设个|定个|开个|开启)?倒计时\s*"
    r"(半|[0-9]{1,3}|[零〇一二两三四五六七八九十]+)\s*(秒钟?|分钟?|个小时|小时|钟头)"
    r"[\s,，。.!！?？:：、]*$"
)
_REMINDER_ABS_RE = re.compile(
    r"^\s*(?:帮我|请帮我|请)?(今天|明天)?\s*(凌晨|早上|上午|中午|下午|傍晚|晚上)?\s*"
    r"([0-9]{1,2}|[零〇一二两三四五六七八九十]+)\s*(?:点|:|：)\s*"
    r"(半|一刻|三刻|[0-9]{1,2}|[零〇一二两三四五六七八九十]+)?\s*分?"
    r"(?:的时候|左右)?(?:帮我|请帮我|记得)?(?:提醒我|叫我|喊我|通知我|提醒)(.+)$"
)


def _parse_cn_int(raw: str) -> int | None:
    s = (raw or "").strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if "十" in s:
        parts = s.split("十", 1)
        tens = 1 if not parts[0] else _CN_DIGITS.get(parts[0], -1)
        ones = 0 if not parts[1] else _CN_DIGITS.get(parts[1], -1)
        if tens < 0 or ones < 0:
            return None
        return tens * 10 + ones
    if len(s) == 1 and s in _CN_DIGITS:
        return _CN_DIGITS[s]
    return None


def _parse_delay_minutes(num_raw: str, unit_raw: str) -> float | None:
    if num_raw == "半":
        val = 0.5
    else:
        parsed = _parse_cn_int(num_raw)
        if parsed is None or parsed <= 0:
            return None
        val = float(parsed)
    if unit_raw.startswith("秒"):
        return val / 60.0
    if unit_raw.startswith("分"):
        return val
    return val * 60.0


def _match_local_reminder(stripped: str, compact: str) -> LocalIntent | None:
    if any(w in compact for w in ("怎么", "如何", "为什么", "为啥")):
        return None
    if len(compact) <= 12 and _REMINDER_LIST_RE.search(compact):
        return LocalIntent(kind="list_reminders")

    m_rel = _REMINDER_REL_RE.match(stripped)
    if m_rel:
        delay = _parse_delay_minutes(m_rel.group(1), m_rel.group(2))
        if delay is None:
            return None
        title = m_rel.group(3).strip(" \t\r\n,，。.!！?？:：;；、") or "倒计时结束"
        return LocalIntent(
            kind="add_reminder",
            target=json.dumps({"delay_minutes": delay, "title": title}, ensure_ascii=False),
        )

    m_cd = _REMINDER_COUNTDOWN_RE.match(stripped)
    if m_cd:
        delay = _parse_delay_minutes(m_cd.group(1), m_cd.group(2))
        if delay is None:
            return None
        return LocalIntent(
            kind="add_reminder",
            target=json.dumps({"delay_minutes": delay, "title": "倒计时结束"}, ensure_ascii=False),
        )

    m_abs = _REMINDER_ABS_RE.match(stripped)
    if m_abs:
        day_word, period, hour_raw, min_raw, title_raw = m_abs.groups()
        hour = _parse_cn_int(hour_raw)
        if hour is None:
            return None
        if period in ("下午", "傍晚", "晚上") and 1 <= hour <= 11:
            hour += 12
        elif period == "中午" and 1 <= hour <= 5:
            hour += 12
        elif period == "凌晨" and hour == 12:
            hour = 0
        if not (0 <= hour <= 23):
            return None
        if not min_raw:
            minute = 0
        elif min_raw == "半":
            minute = 30
        elif min_raw == "一刻":
            minute = 15
        elif min_raw == "三刻":
            minute = 45
        else:
            parsed_min = _parse_cn_int(min_raw)
            if parsed_min is None or not (0 <= parsed_min <= 59):
                return None
            minute = parsed_min
        title = title_raw.strip(" \t\r\n,，。.!！?？:：;；、")
        if not title:
            return None
        payload: dict[str, object] = {
            "at_time": f"{hour:02d}:{minute:02d}",
            "title": title,
        }
        if day_word == "明天":
            payload["tomorrow"] = True
        return LocalIntent(
            kind="add_reminder",
            target=json.dumps(payload, ensure_ascii=False),
        )
    return None


def _parse_cn_volume_num(raw: str) -> int | None:
    s = raw.strip()
    if not s:
        return None
    if s.isdigit():
        val = int(s)
        return val if 0 <= val <= 100 else None
    if s in ("百", "一百", "最大", "满"):
        return 100
    if s == "一半":
        return 50
    if s in ("零", "〇"):
        return 0
    if "十" in s:
        parts = s.split("十", 1)
        tens = 1 if not parts[0] else _CN_DIGITS.get(parts[0], -1)
        ones = 0 if not parts[1] else _CN_DIGITS.get(parts[1], -1)
        if tens < 0 or ones < 0:
            return None
        val = tens * 10 + ones
        return val if 0 <= val <= 100 else None
    if len(s) == 1 and s in _CN_DIGITS:
        return _CN_DIGITS[s]
    return None


_LIGHT_QUALIFIER = r"(?:客厅(?:的)?)?(?:飞利浦)?"
_LIGHT_NAME = rf"{_LIGHT_QUALIFIER}(?:[吸西]顶灯|灯光|灯)"
_LIGHT_EFFECT = "|".join(map(re.escape, LIGHT_EFFECTS))
_MODE_VERB = r"(?:调到|调成|调至|调为|设为|设成|设置为|设置成|改为|改成|换成|换到|切到|切换到|切换至|切换成|切换为|开启|打开)"
# SenseVoice can render 吸 as a list number. Require a verb even where the
# ordinary grammar accepts shorthand. Never rewrite the transcript itself.
_NUMBERED_CEILING = rf"{_LIGHT_QUALIFIER}[7７]、?顶灯"
_SWITCH_NAME = rf"(?:{_LIGHT_NAME}|{_NUMBERED_CEILING})"
_NUMBERED_SETTING = re.compile(
    rf"^{_NUMBERED_CEILING}(?=的?(?:(?:灯光)?(?:效果|模式)|亮度|色温)?的?{_MODE_VERB})"
)
_LIGHT_MODE = re.compile(
    rf"{_LIGHT_NAME}(?:的?(?:灯光)?(?:效果|模式))?的?{_MODE_VERB}?({_LIGHT_EFFECT})(?:模式|效果)?"
)
# Without a lamp name require an explicit mode, so “打开电视” stays unrelated.
_MODE_ONLY = re.compile(rf"{_MODE_VERB}?({_LIGHT_EFFECT})模式")
_LIGHT_TARGET = rf"{_LIGHT_NAME}(?:的)?(?:亮度)?"
_LIGHT_NUMBER = r"[0-9]{1,3}|[零〇一二两三四五六七八九十百]+|一半|最大|满|最亮"


def match_light(text: str) -> LocalIntent | None:
    """Accept complete commands only. Preserve decimal points and question marks."""
    body = re.sub(r"[\s,，]", "", text).rstrip("。！!.")
    # A clipped 关闭 is only unambiguous for this exact observed utterance.
    if body == "闭吸顶灯":
        return LocalIntent("light", "off")
    body = re.sub(r"^(?:请帮我|帮我|请|给我)?(?:把|将)?", "", body)
    body = _NUMBERED_SETTING.sub("吸顶灯", body)
    if body in ("打开夜灯", "开启夜灯", "开夜灯"):
        return LocalIntent("light", "effect:夜灯")
    mode = _LIGHT_MODE.fullmatch(body) or _MODE_ONLY.fullmatch(body)
    if mode:
        return LocalIntent("light", f"effect:{mode[1]}")
    if re.fullmatch(rf"(?:现在)?{_LIGHT_NAME}(?:的)?(?:状态|色温|亮度|模式|灯光效果)(?:是)?(?:多少|什么|怎么样)?[?？]?", body):
        return LocalIntent("light", "get")
    if re.fullmatch(rf"(?:现在|当前|查一下|看看)?{_LIGHT_TARGET}(?:现在|当前)?(?:是?多少|状态|开着吗|开了没|开了吗|是开是关|亮着吗|怎么样|色温是多少)[?？]?", body):
        return LocalIntent("light", "get")
    for action, verb in (("on", "打开|开启|开"), ("off", "关闭|关掉|关上|关")):
        if re.fullmatch(rf"(?:(?:{verb})(?:一下)?{_SWITCH_NAME}|{_SWITCH_NAME}(?:{verb}))", body):
            return LocalIntent("light", action)
    match = re.fullmatch(
        rf"(?:{_LIGHT_TARGET}|亮度)(?:调到|调成|调至|设为|设成|设置为|改为|调为)?"
        rf"(?:百分之)?({_LIGHT_NUMBER})[%％]?", body)
    if match:
        raw = match[1]
        level = 100 if raw == "最亮" else _parse_cn_volume_num(raw)
        if level is not None:
            return LocalIntent("light", f"brightness:{level}")
        return LocalIntent("light", "invalid")
    match = re.fullmatch(rf"(?:{_LIGHT_NAME}的?)?色温(?:调到|设为|调成|调至)?([0-9]{{4}})(?:[kK]|开尔文)?", body)
    if match:
        return LocalIntent("light", f"kelvin:{match[1]}")
    for action, word in (("up", "亮"), ("down", "暗"), ("warmer", "暖"), ("cooler", "冷")):
        if re.fullmatch(rf"(?:(?:{_LIGHT_TARGET}|色温|亮度)(?:再)?调?{word}(?:一点点?|一些|些)?|再调?{word}(?:一点点?|一些|些)|调{word}(?:一点)?{_LIGHT_NAME})", body):
            return LocalIntent("light", action)
    return None


def _match_local_time(stripped: str, compact: str) -> LocalIntent | None:
    if len(compact) > 18:
        return None
    if any(k in compact for k in _TIME_EXCLUDE_KEYWORDS):
        return None
    if not _LOCAL_TIME_RE.search(stripped):
        return None
    target = "date" if any(w in compact for w in ("几号", "几日", "几月", "日期")) else "time"
    return LocalIntent(kind="get_time", target=target)


def _match_local_volume(stripped: str, compact: str) -> LocalIntent | None:
    if len(compact) > 18 or any(word in compact for word in ("灯", "亮度", "色温")):
        return None
    if any(w in compact for w in ("怎么", "如何", "为什么", "为啥")):
        return None
    if _VOL_UNMUTE_RE.search(stripped):
        return LocalIntent(kind="set_volume", target="unmute")
    if _VOL_MUTE_RE.search(stripped):
        return LocalIntent(kind="set_volume", target="mute")
    m_set = _VOL_SET_RE.search(stripped)
    if m_set:
        level = _parse_cn_volume_num(m_set.group(1))
        if level is not None:
            return LocalIntent(kind="set_volume", target=f"set:{level}")
        return None
    if _VOL_UP_RE.search(stripped):
        return LocalIntent(kind="set_volume", target="up")
    if _VOL_DOWN_RE.search(stripped):
        return LocalIntent(kind="set_volume", target="down")
    if _VOL_GET_RE.search(stripped):
        return LocalIntent(kind="set_volume", target="get")
    return None


@dataclass(frozen=True)
class LocalIntent:
    kind: str  # "open_app" | "open_url" | "open_folder" | "system_action" | "sleep" | "clear_memory" | "dictate_mode" | "type_text" | "send_now" | "undo_input" | "quick_note" | "quick_note_mode" | "ask_selection" | "get_time" | "light" | "set_volume" | "add_reminder" | "list_reminders" | "none"
    target: str = ""
    reply_text: str = ""
    auto_send: bool = False


def strip_wake_prefix(text: str) -> str:
    """Strip a leading '你好露西' phrase if user spoke wake word + command in one breath."""
    cleaned = text.strip()
    return _WAKE_PREFIX_RE.sub("", cleaned).strip()


def match_wake_phrase(text: str) -> tuple[bool, str]:
    """Check if SenseVoice recognized a bilingual wake phrase. Returns (matched, remainder)."""
    cleaned = strip_leading_fillers(text.strip())
    if not cleaned:
        return False, ""
    m = _WAKE_PREFIX_RE.match(cleaned)
    if m:
        # A trailing question mark vetoes a light write, including when the
        # wake phrase and command arrive together via the idle STT fallback.
        rem = cleaned[m.end() :]
        trim = " \t\r\n,，。.!！:：、"
        if not re.search(r"灯|亮度|色温", rem):
            trim += "?？"
        rem = rem.strip(trim)
        return True, rem
    return False, ""


def strip_leading_fillers(text: str) -> str:
    """Repeatedly strip leading spoken fillers like '呃，' or '好的，' while preserving body."""
    current = text.strip()
    while current:
        next_text = _LEADING_FILLER_RE.sub("", current, count=1).strip()
        if not next_text or next_text == current:
            break
        current = next_text
    return current


def _compact(text: str) -> str:
    return _PUNCT_RE.sub("", text.strip().lower())


def split_trailing_send(text: str) -> tuple[str, bool]:
    """Strip a trailing send command if present. Returns (body, should_send)."""
    cleaned = text.strip()
    if not cleaned:
        return "", False
    compact = _compact(cleaned)
    if compact in _SEND_NOW_EXACT:
        return "", True
    match = _TRAILING_SEND_RE.search(cleaned)
    if not match:
        return cleaned, False
    body = cleaned[: match.start()].rstrip(" \t\r\n,，。.!！?？:：;；、")
    if not body:
        return "", True
    return body, True


def extract_open_action(text: str, valid_apps: Iterable[str]) -> tuple[str | None, str]:
    """Extract a [[OPEN:<AppName>]] action tag from LLM output."""
    valid_map = {app.lower(): app for app in valid_apps}
    match = _OPEN_ACTION_RE.search(text)
    if not match:
        return None, text
    raw_app = match.group(1).strip()
    canonical = valid_map.get(raw_app.lower())
    remaining = _OPEN_ACTION_RE.sub("", text).strip()
    return canonical, remaining


def match_intent(
    text: str,
    app_aliases: dict[str, tuple[str, ...]] | None = None,
    command_table: CommandTable | None = None,
    *, light_enabled: bool = False,
) -> LocalIntent:
    """Classify text into a local fast-path intent (<1ms, 0 API cost)."""
    if app_aliases is not None:
        aliases = app_aliases
    elif command_table is not None:
        aliases = command_table.apps
    else:
        aliases = DEFAULT_APP_ALIASES
    stripped = strip_leading_fillers(strip_wake_prefix(text))
    if not stripped:
        return LocalIntent(kind="none")

    compact = _compact(stripped)
    lower_spaced = re.sub(r"[\s,，。.!！?？:：;；、]+", " ", stripped.strip().lower()).strip()

    # Clear memory check
    for phrase in _CLEAR_MEMORY_PHRASES:
        if phrase in compact:
            return LocalIntent(kind="clear_memory", reply_text="好的，记忆已清空。")

    # Standalone send check (short utterances only so questions containing "发送" never press Enter)
    if len(compact) <= 8 and compact in _SEND_NOW_EXACT:
        return LocalIntent(kind="send_now", auto_send=True)

    # Guarded voice input undo / undo-and-redictate (handled before dictate_mode / sleep)
    # Phrases explicitly targeting notes/clips bypass undo_input so the planner calls modify_last_note.
    if len(compact) <= 18 and not _NOTE_UNDO_TARGET_RE.search(stripped):
        if _UNDO_REDICTATE_RE.match(stripped):
            return LocalIntent(kind="undo_input", target="redictate")
        if _UNDO_INPUT_RE.match(stripped):
            return LocalIntent(kind="undo_input")

    # Standalone dictation mode trigger (including natural bare requests like "我想输入一段内容")
    if compact in _DICTATE_MODE_EXACT or (compact != "输入" and _DICTATE_MODE_RE.match(stripped)):
        return LocalIntent(kind="dictate_mode")

    # Sleep / cancel check (short utterances only, to avoid false positives in questions)
    if compact in _SLEEP_ASR_EXACT_HOMOPHONES:
        return LocalIntent(kind="sleep")
    if len(compact) <= 12:
        for phrase in _SLEEP_PHRASES:
            if phrase in ("取消", "停止") and (f"不{phrase}" in compact or f"别{phrase}" in compact):
                continue
            if phrase == "取消" and "静音" in compact:
                continue
            if phrase == "退出" and any(
                w in compact for w in ("登录", "账号", "全屏", "应用", "软件", "程序", "怎么", "如何", "为什么", "为啥")
            ):
                continue
            if compact == phrase or compact.startswith(phrase) or compact.endswith(phrase):
                return LocalIntent(kind="sleep")

    # Quick-note mode trigger (exact or natural bare request like "请帮我记录一条笔记" / "借条笔记")
    if compact in _QUICK_NOTE_MODE_EXACT or _QUICK_NOTE_MODE_RE.match(stripped):
        return LocalIntent(kind="quick_note_mode")

    # Compound multi-step requests bypass single-step local fast-paths so the planner handles all steps
    if _is_compound_request(stripped):
        return LocalIntent(kind="none")

    # Single-step local time & volume fast-paths (zero LLM latency)
    time_intent = _match_local_time(stripped, compact)
    if time_intent is not None:
        return time_intent

    if light_enabled:
        light = match_light(stripped)
        if light is not None:
            return light
        if "灯" in stripped and _COMPOUND_CONNECTOR_RE.search(stripped):
            return LocalIntent("none")

    vol_intent = _match_local_volume(stripped, compact)
    if vol_intent is not None:
        return vol_intent

    rem_intent = _match_local_reminder(stripped, compact)
    if rem_intent is not None:
        return rem_intent

    # Custom safe system actions from commands.yaml
    if command_table is not None and command_table.actions and len(compact) <= 14:
        if not any(w in compact for w in ("怎么", "如何", "为什么", "为啥", "吗", "呢", "不要", "别")):
            act_candidates: list[tuple[str, str, str]] = []
            for item in command_table.actions:
                for alias in item.aliases:
                    act_candidates.append((alias.lower(), item.action, alias))
            act_candidates.sort(key=lambda t: len(t[0]), reverse=True)
            for alias_low, act_id, display in act_candidates:
                alias_compact = _compact(alias_low)
                if not alias_compact:
                    continue
                if len(alias_compact) <= 3 and alias_compact.isascii():
                    if re.search(rf"(?<![a-z0-9]){re.escape(alias_low)}(?![a-z0-9])", lower_spaced):
                        return LocalIntent(kind="system_action", target=act_id, reply_text=display)
                elif alias_compact in compact:
                    return LocalIntent(kind="system_action", target=act_id, reply_text=display)

    # One-shot quick note into Obsidian ("速记 明天记得买牛奶" / "记一条笔记 ...")
    # Skip literal quick-note capture whenever the utterance references screen selection or prior notes.
    has_dynamic_ref = bool(_SELECTION_REF_RE.search(stripped) or _BACKREF_RE.search(stripped))
    if not has_dynamic_ref:
        note_match = _QUICK_NOTE_PREFIX_RE.match(stripped)
        if note_match:
            raw_body = note_match.group(1).strip()
            if not _compact(raw_body):
                return LocalIntent(kind="quick_note_mode")
            return LocalIntent(kind="quick_note", target=raw_body)

        # Explicit trailing save command ("明天上午10点整整理文章大纲，请帮我记录。")
        if not _QUESTION_WORD_RE.search(stripped):
            tail_note_match = _QUICK_NOTE_TAIL_RE.search(stripped)
            if tail_note_match:
                body = stripped[: tail_note_match.start()].rstrip(" \t\r\n,，。.!！:：;；、")
                if _compact(body):
                    return LocalIntent(kind="quick_note", target=body)

    # One-shot dictation with inline text ("帮我输入 明天开会 并发送")
    dict_match = _DICTATE_PREFIX_RE.match(stripped)
    if dict_match:
        raw_body = next((g for g in dict_match.groups() if g is not None), "").strip()
        # Strip trailing punctuation-only bodies
        if not _compact(raw_body):
            return LocalIntent(kind="dictate_mode")
        body, auto_send = split_trailing_send(raw_body)
        if body:
            return LocalIntent(kind="type_text", target=body, auto_send=auto_send)
        if auto_send:
            return LocalIntent(kind="send_now", auto_send=True)
        return LocalIntent(kind="dictate_mode")

    # Selection-context Q&A ("我选中的这个词怎么读" / "解释一下我选中的")
    if _SELECTION_REF_RE.search(stripped):
        return LocalIntent(kind="ask_selection", target=stripped)

    # Open app / URL / folder check (exact/substring match first, then fuzzy ASCII fallback for apps)
    has_open_verb = any(v in compact for v in _OPEN_VERBS)
    if has_open_verb:
        candidates: list[tuple[str, str, str, str]] = []
        for canonical, names in aliases.items():
            candidates.append((canonical.lower(), "open_app", canonical, canonical))
            for name in names:
                candidates.append((name.lower(), "open_app", canonical, canonical))
        if command_table is not None:
            for item in command_table.urls:
                candidates.append((item.name.lower(), "open_url", item.url, item.name))
                for alias in item.aliases:
                    candidates.append((alias.lower(), "open_url", item.url, item.name))
            for item in command_table.folders:
                candidates.append((item.name.lower(), "open_folder", item.path, item.name))
                for alias in item.aliases:
                    candidates.append((alias.lower(), "open_folder", item.path, item.name))
        candidates.sort(key=lambda item: len(item[0]), reverse=True)

        for alias, kind, target, display in candidates:
            alias_compact = _compact(alias)
            if not alias_compact:
                continue
            if len(alias_compact) <= 3 and alias_compact.isascii():
                if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", lower_spaced):
                    return LocalIntent(kind=kind, target=target, reply_text=display)
            elif alias_compact in compact:
                return LocalIntent(kind=kind, target=target, reply_text=display)

        tail_match = _OPEN_VERB_TAIL_RE.search(compact)
        if tail_match:
            trailing = tail_match.group(1)
            # Only fuzzy-match sufficiently long ASCII app names to avoid false positives on CJK nouns
            if len(trailing) >= 4 and trailing.isascii():
                best_ratio = 0.0
                best_canonical = ""
                for alias, kind, target, _display in candidates:
                    if kind != "open_app":
                        continue
                    alias_compact = _compact(alias)
                    if len(alias_compact) < 4 or not alias_compact.isascii():
                        continue
                    ratio = SequenceMatcher(None, trailing, alias_compact).ratio()
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_canonical = target
                if best_ratio >= 0.65 and best_canonical:
                    return LocalIntent(kind="open_app", target=best_canonical, reply_text=best_canonical)

    return LocalIntent(kind="none")


def execute_open_app(app_name: str) -> bool:
    """Launch or focus a macOS application by canonical name."""
    if sys.platform != "darwin":
        return False
    try:
        res = subprocess.run(
            ["open", "-a", app_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return res.returncode == 0
    except OSError:
        return False
