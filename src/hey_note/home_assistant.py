"""Local Home Assistant API for one explicitly configured light."""
from __future__ import annotations

import re
import subprocess
import threading
import time

import httpx

from .performance import tool_event
from .turn_playback import tool_turn_cancelled

BASE_URL = "http://127.0.0.1:8123"
CLIENT_ID = "http://127.0.0.1:48123/hey-note"
KEYCHAIN_SERVICE = "hey-note.home-assistant"
ACTIONS = ("on", "off", "get", "brightness", "up", "down", "warmer", "cooler", "kelvin", "effect")
LIGHT_EFFECTS = ("明亮", "夜灯", "电视", "温馨")


class LightError(Exception):
    """Short user-facing failure, never include HTTP response bodies or credentials."""


def refresh_token() -> str:
    result = subprocess.run(
        ["/usr/bin/security", "find-generic-password", "-s", KEYCHAIN_SERVICE,
         "-a", "localhost", "-w"], capture_output=True, text=True, timeout=5,
    )
    if result.returncode or not result.stdout.strip():
        raise LightError("请先授权本机 Home Assistant。")
    return result.stdout.strip()


class HomeLight:
    def __init__(self, entity: str):
        if not re.fullmatch(r"light\.[a-z0-9_]+", entity):
            raise ValueError("Invalid light entity")
        self.entity = entity
        self._lock = threading.Lock()
        self._expires = 0.0
        self._access = ""

    def _authorize(self, client: httpx.Client) -> None:
        if time.monotonic() >= self._expires:
            tool_event("ha_auth_refresh")
            response = client.post("/auth/token", data={
                "grant_type": "refresh_token", "refresh_token": refresh_token(),
                "client_id": CLIENT_ID,
            })
            if response.status_code in (400, 401, 403):
                raise LightError("灯光授权已失效，请重新授权。")
            data = response.raise_for_status().json()
            self._access = data["access_token"]
            self._expires = time.monotonic() + max(0, data["expires_in"] - 30)
        client.headers["Authorization"] = f"Bearer {self._access}"

    def _state(self, client: httpx.Client) -> dict:
        response = client.get(f"/api/states/{self.entity}")
        if response.status_code == 404:
            raise LightError("找不到已配置的吸顶灯。")
        data = response.raise_for_status().json()
        if data["state"] not in ("on", "off"):
            raise LightError("吸顶灯当前不可用。")
        attrs = data["attributes"]
        state = {"on": data["state"] == "on"}
        if attrs.get("brightness") is not None:
            state["brightness"] = round(attrs["brightness"] * 100 / 255)
        if attrs.get("color_temp_kelvin"):
            state["kelvin"] = attrs["color_temp_kelvin"]
        state["effects"] = attrs.get("effect_list") or []
        state["effect"] = attrs.get("effect")
        state["min_k"] = attrs.get("min_color_temp_kelvin")
        state["max_k"] = attrs.get("max_color_temp_kelvin")
        return state

    def execute(self, args: dict) -> dict:
        action = args.get("action")
        level = args.get("level")
        effect = args.get("effect")
        if action not in ACTIONS or args.keys() - {"action", "level", "effect"}:
            return {"ok": False, "error": "无效的灯光操作。"}
        if action == "effect":
            if effect not in LIGHT_EFFECTS or "level" in args:
                return {"ok": False, "error": "请选择明亮、夜灯、电视或温馨模式。"}
        elif "effect" in args:
            return {"ok": False, "error": "该操作无需灯光模式。"}
        if action in ("brightness", "kelvin"):
            if type(level) is not int or (action == "brightness" and not 0 <= level <= 100):
                return {"ok": False, "error": "请检查灯光数值。"}
        elif level is not None:
            return {"ok": False, "error": "该操作无需数值。"}
        try:
            tool_event("ha_lock_start")
            with self._lock:
                tool_event("ha_lock_acquired")
                with httpx.Client(base_url=BASE_URL, trust_env=False, timeout=4) as client:
                    tool_event("ha_auth_start")
                    try:
                        self._authorize(client)
                    finally:
                        tool_event("ha_auth_end")
                    tool_event("ha_state_start")
                    try:
                        state = self._state(client)
                    finally:
                        tool_event("ha_state_end")
                    if action != "get":
                        state = self._apply(client, state, action, level, effect)
                    return {"ok": True, "action": action, "on": state["on"],
                            "brightness": state.get("brightness"), "kelvin": state.get("kelvin"),
                            "effect": state["effect"] if state["on"] else None}
        except LightError as exc:
            return {"ok": False, "error": str(exc)}
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 403):
                self._expires = 0
                return {"ok": False, "error": "灯光授权失败。"}
            return {"ok": False, "error": "灯光服务请求失败。"}
        except (httpx.HTTPError, OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            return {"ok": False, "error": "没能确认灯光状态，请检查家庭服务。"}

    def _apply(self, client: httpx.Client, state: dict, action: str,
               level: int | None, effect: str | None) -> dict:
        turn_on = action != "off" and not (action == "brightness" and level == 0)
        payload = {"entity_id": self.entity}
        field = None
        tolerance = 0
        if action == "effect":
            if effect not in state["effects"]:
                raise LightError("吸顶灯当前不支持这个模式。")
            # Xiaomi Home applies power and mode together via light.turn_on.
            payload["effect"] = effect
        if action in ("up", "down"):
            if not state["on"] or "brightness" not in state:
                raise LightError("请先开灯，再调节亮度。")
            level = min(100, max(1, state["brightness"] + (10 if action == "up" else -10)))
        if turn_on and action in ("brightness", "up", "down"):
            field = "brightness"
            payload["brightness_pct"] = level
        if action in ("kelvin", "warmer", "cooler"):
            lo, hi = state["min_k"], state["max_k"]
            if not state["on"] or not lo or not hi or "kelvin" not in state:
                raise LightError("请检查灯是否开启并支持色温。")
            if action != "kelvin":
                level = min(hi, max(lo, state["kelvin"] + (300 if action == "cooler" else -300)))
            if not lo <= level <= hi:
                raise LightError(f"色温范围是{lo}到{hi}开尔文。")
            field = "kelvin"
            tolerance = 25
            payload["color_temp_kelvin"] = level

        def matches(current: dict) -> bool:
            if current["on"] != turn_on:
                return False
            if action == "effect":
                return current["effect"] == effect
            return field is None or (field in current and abs(current[field] - level) <= tolerance)

        if matches(state):
            tool_event("ha_already_satisfied")
            return state
        if tool_turn_cancelled():
            raise LightError("灯光指令已取消。")
        service = "turn_on" if turn_on else "turn_off"
        tool_event("ha_request_start")
        try:
            client.post(f"/api/services/light/{service}", json=payload).raise_for_status()
        except httpx.ReadTimeout:
            # HA may have applied the change before the service response arrived.
            # Poll state below instead of issuing a second write.
            tool_event("ha_request_read_timeout")
        finally:
            tool_event("ha_request_end")
        # A device report for a previous command can replace HA's optimistic state.
        # Wait for a stable value before a follow-up uses it as its starting point.
        deadline = time.monotonic() + 8
        matched_since = None
        ever_matched = False
        while True:
            tool_event("ha_poll")
            current = self._state(client)
            now = time.monotonic()
            if not matches(current):
                if matched_since is not None:
                    tool_event("ha_reverted")
                matched_since = None
            elif matched_since is None:
                if not ever_matched:
                    tool_event("ha_first_match")
                    ever_matched = True
                tool_event("ha_steady_start")
                matched_since = now
            elif now - matched_since >= 1.5:
                tool_event("ha_confirmed")
                return current
            if now >= deadline:
                tool_event("ha_confirm_timeout")
                raise LightError("已发送指令，但还没确认灯光变化。")
            time.sleep(0.3)


def light_status(result: dict) -> str:
    if not result["ok"]:
        return result["error"]
    if not result["on"]:
        return "吸顶灯已关闭。"
    # The integration can report brightness and temperature after the mode.
    if result.get("action") == "effect":
        return f"吸顶灯已设为{result['effect']}模式。"
    parts = ["吸顶灯已开启"]
    if result.get("effect") in LIGHT_EFFECTS:
        parts.append(f"{result['effect']}模式")
    if result.get("brightness") is not None:
        parts.append(f"亮度百分之{result['brightness']}")
    if result.get("kelvin"):
        parts.append(f"色温{result['kelvin']}开尔文")
    return "，".join(parts) + "。"
