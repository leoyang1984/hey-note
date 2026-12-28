"""Focused unit tests for DeviceGateway.send_caption and clear_caption_cache."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hey_note.device_gateway import DeviceGateway


class _FakeLoop:
    def __init__(self) -> None:
        self.calls: list[tuple[object, tuple[object, ...]]] = []

    def is_closed(self) -> bool:
        return False

    def call_soon_threadsafe(self, fn: object, *args: object) -> None:
        self.calls.append((fn, args))


def _make_gw() -> tuple[DeviceGateway, _FakeLoop]:
    gw = DeviceGateway(
        udp_port=0,
        ws_port=0,
        pairing_token="0" * 48,
        get_snapshot=lambda: {"type": "state.snapshot", "state": "IDLE"},
        on_action=lambda _a, _p: None,
    )
    loop = _FakeLoop()
    gw._loop = loop  # type: ignore[assignment]
    return gw, loop


def main() -> None:
    gw, loop = _make_gw()

    # 1. Zero side effects when no client is connected
    gw.send_caption("user", "你好露西")
    assert loop.calls == [], "should not broadcast when connected_count == 0"
    assert gw._last_caption is None

    # Simulate one connected client
    gw._clients.add(object())

    # 2. User / assistant / status JSON shapes + invalid role normalization
    gw.send_caption("user", "  现在   几点了 \n ")
    gw.send_caption("assistant", "现在是下午六点")
    gw.send_caption("weird_role", "正在查天气…")
    assert len(loop.calls) == 3

    p0 = json.loads(loop.calls[0][1][0])  # type: ignore[index]
    p1 = json.loads(loop.calls[1][1][0])  # type: ignore[index]
    p2 = json.loads(loop.calls[2][1][0])  # type: ignore[index]
    assert p0 == {"type": "bridge.caption", "role": "user", "text": "现在 几点了"}
    assert p1 == {"type": "bridge.caption", "role": "assistant", "text": "现在是下午六点"}
    assert p2 == {"type": "bridge.caption", "role": "status", "text": "正在查天气…"}

    # 3. Dedup consecutive identical caption
    gw.send_caption("weird_role", "正在查天气…")
    assert len(loop.calls) == 3, "duplicate consecutive caption must be suppressed"

    # 4. clear_caption_cache allows re-emitting the same phrase on a new turn
    gw.clear_caption_cache()
    gw.send_caption("status", "正在查天气…")
    assert len(loop.calls) == 4

    # 5. send_result also clears caption cache
    gw.send_caption("user", "开灯")
    assert len(loop.calls) == 5
    gw.send_result("ok", "LIGHT ON", 1500)
    assert len(loop.calls) == 6
    gw.send_caption("user", "开灯")
    assert len(loop.calls) == 7

    # 6. 600-character cap, multi-line preservation & empty/whitespace skip
    gw.send_caption("assistant", "   ")
    assert len(loop.calls) == 7
    gw.send_caption("assistant", "  第一点   内容 \n  第二点\t内容  ")
    assert len(loop.calls) == 8
    p_ml = json.loads(loop.calls[7][1][0])  # type: ignore[index]
    assert p_ml == {"type": "bridge.caption", "role": "assistant", "text": "第一点 内容\n第二点 内容"}
    long_text = "测" * 800
    gw.send_caption("assistant", long_text)
    assert len(loop.calls) == 9
    p_long = json.loads(loop.calls[8][1][0])  # type: ignore[index]
    assert len(p_long["text"]) == 600

    print("[PASS] test_walkie_caption (7/7 checks)")


if __name__ == "__main__":
    main()
