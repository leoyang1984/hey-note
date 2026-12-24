#!/usr/bin/env python3
"""Minimal zero-dependency smoke test for Volcengine Doubao Seed-TTS 3.0 HTTP streaming."""

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
OUT_FILE = PROJECT_ROOT / ".tmp_test_tts.mp3"
DEFAULT_BASE_URL = "https://voice.cn-beijing.volces.com"
DEFAULT_MODEL_ID = "doubao-seed-tts-3.0"
DEFAULT_VOICE = "multi_female_xiaohe_taiwan_v3_uranus_bigtts"
DEFAULT_TEXT = "你好，我是 Hey Note。已经准备好帮你打开 Obsidian，ubiquitous 读作 ubiquitous。"


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    return not lowered or lowered.startswith("your_") or lowered == "changeme"


def truncate(text: str, limit: int = 400) -> str:
    text = text.strip().replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "...(truncated)"


def synthesize(api_key: str, base_url: str, model_id: str, voice: str, text: str) -> dict:
    encoded_voice = urllib.parse.quote(voice, safe="")
    endpoint = f"{base_url.rstrip('/')}/api/v3/text-to-speech/{encoded_voice}/streaming"
    payload = {
        "text": text,
        "model_id": model_id,
        "enable_subtitle": False,
    }
    headers = {
        "Content-Type": "application/json",
        "X-Api-Key": api_key,
        "X-Request-Id": str(uuid.uuid4()),
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    first_audio_ms = None
    audio_chunks = bytearray()
    session_id = ""
    final_reason = ""
    errors = []

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = resp.status
            log_id = resp.headers.get("X-Tt-Logid") or resp.headers.get("x-tt-logid") or ""
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if not line or line == "[DONE]":
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    errors.append(f"non-JSON line: {truncate(line, 200)}")
                    continue

                event = obj.get("event")
                if event == "ready":
                    session_id = str(obj.get("session_id") or "")
                elif event == "audio" and isinstance(obj.get("audio"), str):
                    try:
                        decoded = base64.b64decode(obj["audio"])
                    except Exception as exc:
                        errors.append(f"base64 decode failed: {exc}")
                        continue
                    if decoded:
                        if first_audio_ms is None:
                            first_audio_ms = int((time.perf_counter() - t0) * 1000)
                        audio_chunks.extend(decoded)
                elif event == "final":
                    final_reason = str(obj.get("reason") or "")
                elif event == "error" or obj.get("error") or obj.get("code") not in (None, 0):
                    errors.append(truncate(json.dumps(obj, ensure_ascii=False)))

            total_ms = int((time.perf_counter() - t0) * 1000)
            return {
                "ok": len(audio_chunks) > 0,
                "status": status,
                "log_id": log_id,
                "session_id": session_id,
                "final_reason": final_reason,
                "ttfa_ms": first_audio_ms,
                "total_ms": total_ms,
                "audio": bytes(audio_chunks),
                "error": "; ".join(errors) if errors else ("empty audio response" if not audio_chunks else ""),
            }
    except urllib.error.HTTPError as exc:
        total_ms = int((time.perf_counter() - t0) * 1000)
        log_id = exc.headers.get("X-Tt-Logid") or exc.headers.get("x-tt-logid") or "" if exc.headers else ""
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return {
            "ok": False,
            "status": exc.code,
            "log_id": log_id,
            "session_id": "",
            "final_reason": "",
            "ttfa_ms": None,
            "total_ms": total_ms,
            "audio": b"",
            "error": truncate(body or str(exc.reason)),
        }
    except Exception as exc:
        total_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "ok": False,
            "status": None,
            "log_id": "",
            "session_id": "",
            "final_reason": "",
            "ttfa_ms": None,
            "total_ms": total_ms,
            "audio": b"",
            "error": truncate(f"{type(exc).__name__}: {exc}"),
        }


def main() -> int:
    load_dotenv(ENV_FILE)

    api_key = os.environ.get("DOUBAO_SPEECH_API_KEY", "").strip()
    if is_placeholder(api_key):
        print(
            "未检测到有效的 DOUBAO_SPEECH_API_KEY。\n"
            f"请先将豆包语音 API Key 写入 {ENV_FILE}（不要使用 placeholder 占位符）。",
            file=sys.stderr,
        )
        return 1

    base_url = os.environ.get("DOUBAO_SPEECH_BASE_URL", "").strip() or DEFAULT_BASE_URL
    model_id = os.environ.get("DOUBAO_SPEECH_MODEL_ID", "").strip() or DEFAULT_MODEL_ID
    voice = os.environ.get("DOUBAO_SPEECH_VOICE", "").strip() or DEFAULT_VOICE
    text = " ".join(sys.argv[1:]).strip() or DEFAULT_TEXT

    print(f"正在测试模型: {model_id} | 音色: {voice}")
    result = synthesize(api_key, base_url, model_id, voice, text)
    if result["ok"]:
        OUT_FILE.write_bytes(result["audio"])
        print(
            f"成功! model_id={model_id} | voice={voice} | "
            f"TTFA={result['ttfa_ms']}ms | Total={result['total_ms']}ms | "
            f"Bytes={len(result['audio'])}"
        )
        print(f"已保存至: {OUT_FILE}")
        if sys.platform == "darwin":
            subprocess.run(["afplay", str(OUT_FILE)], check=False)
        return 0

    log_part = f" | X-Tt-Logid={result['log_id']}" if result["log_id"] else ""
    print(
        f"请求失败: status={result['status']}{log_part} | error={result['error']}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
