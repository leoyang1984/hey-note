"""Unit & loopback WebSocket tests for PaperColor offline WAV upload and digest endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock
import zlib

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hey_note.app import HeyNoteDaemon  # noqa: E402
from hey_note.config import Settings  # noqa: E402
from hey_note.device_gateway import DeviceGateway  # noqa: E402


def _make_wav_bytes(samples: np.ndarray, sample_rate: int = 16000, truncate_data_size: bool = False) -> bytes:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16).tobytes()
    data_sz = 0 if truncate_data_size else len(pcm)
    riff_sz = 36 + data_sz
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_sz,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_sz,
    )
    return hdr + pcm


class PaperColorGatewayTests(unittest.TestCase):
    def test_load_wav_normal_and_truncated(self) -> None:
        sig = np.sin(np.linspace(0, 100, 16000, dtype=np.float32)) * 0.5
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "ok.wav"
            p1.write_bytes(_make_wav_bytes(sig))
            arr1, sr1 = HeyNoteDaemon._load_pcm16_wav_mono(p1)
            self.assertEqual(sr1, 16000)
            self.assertEqual(arr1.size, 16000)

            p2 = Path(td) / "trunc.wav"
            p2.write_bytes(_make_wav_bytes(sig, truncate_data_size=True))
            arr2, sr2 = HeyNoteDaemon._load_pcm16_wav_mono(p2)
            self.assertEqual(sr2, 16000)
            self.assertEqual(arr2.size, 16000)
            self.assertAlmostEqual(float(np.max(np.abs(arr1 - arr2))), 0.0, places=5)

    def test_ws_offline_upload_crc_and_digest(self) -> None:
        received: list[tuple[dict[str, object], int]] = []

        def on_offline(meta: dict[str, object], wav_path: Path) -> dict[str, object]:
            data = wav_path.read_bytes()
            received.append((dict(meta), len(data)))
            return {"ok": True, "summary": "测试归档成功", "synced_today": 1}

        def get_digest(slot: str) -> dict[str, object]:
            return {
                "slot": slot,
                "lines": ["今日已归档笔记 3 条", "当前无待办提醒", "离线转写 1 段 · 在线待命"],
                "synced_today": 3,
            }

        gw = DeviceGateway(
            udp_port=0,
            ws_port=0,
            pairing_token="a" * 48,
            get_snapshot=lambda: {"type": "state.snapshot", "state": "IDLE"},
            on_action=lambda _a, _p: None,
            on_offline_recording=on_offline,
            get_digest=get_digest,
            bind_host="127.0.0.1",
        )
        self.assertTrue(gw.start(wait_timeout=3.0))
        try:
            async def _run_client() -> None:
                from websockets.asyncio.client import connect

                uri = f"ws://127.0.0.1:{gw.bound_ws_port}"
                async with connect(uri) as ws:
                    await ws.send(json.dumps({"type": "device.hello", "token": "a" * 48, "device_id": "papercolor-test"}))
                    _hello = json.loads(await ws.recv())
                    _snap = json.loads(await ws.recv())

                    # 1. Digest request
                    await ws.send(json.dumps({"type": "digest.request", "slot": "09"}))
                    dig = json.loads(await ws.recv())
                    self.assertEqual(dig["type"], "bridge.digest")
                    self.assertEqual(dig["slot"], "09")
                    self.assertEqual(dig["synced_today"], 3)
                    self.assertEqual(len(dig["lines"]), 3)

                    # 2. Valid offline WAV upload
                    wav = _make_wav_bytes(np.zeros(16000, dtype=np.float32))
                    crc = zlib.crc32(wav) & 0xFFFFFFFF
                    await ws.send(json.dumps({
                        "type": "offline.upload.start",
                        "id": "rec-001",
                        "size": len(wav),
                        "crc32": crc,
                        "recorded_at": "2026-12-29 18:00:00",
                        "marks": [2],
                    }))
                    ready = json.loads(await ws.recv())
                    self.assertEqual(ready["type"], "offline.upload.ready")
                    for i in range(0, len(wav), 4096):
                        await ws.send(wav[i : i + 4096])
                    await ws.send(json.dumps({"type": "offline.upload.end", "id": "rec-001", "size": len(wav), "crc32": crc}))
                    ack = json.loads(await ws.recv())
                    self.assertTrue(ack["ok"])
                    self.assertEqual(ack["id"], "rec-001")
                    self.assertEqual(ack["summary"], "测试归档成功")

                    # 3. Corrupted CRC rejected cleanly
                    await ws.send(json.dumps({
                        "type": "offline.upload.start",
                        "id": "rec-bad",
                        "size": len(wav),
                        "crc32": (crc ^ 0xFF),
                    }))
                    _ready2 = json.loads(await ws.recv())
                    await ws.send(wav)
                    await ws.send(json.dumps({"type": "offline.upload.end", "id": "rec-bad", "size": len(wav), "crc32": (crc ^ 0xFF)}))
                    bad_ack = json.loads(await ws.recv())
                    self.assertFalse(bad_ack["ok"])
                    self.assertIn("crc_mismatch", bad_ack["error"])

            asyncio.run(_run_client())
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0][0]["id"], "rec-001")
            self.assertEqual(received[0][0]["marks"], [2])
        finally:
            gw.stop()

    def test_handle_offline_recording_archives_obsidian(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            note_tpl = str(Path(td) / "{date}.md")
            daemon = HeyNoteDaemon.__new__(HeyNoteDaemon)
            daemon.settings = Settings(obsidian_inbox_path=note_tpl, obsidian_note_format="bullet")
            daemon.stt = Mock()
            daemon.stt.transcribe = Mock(return_value=("测试退租功能", 85))
            daemon.vocab = Mock()
            daemon.vocab.apply_local_replacements = Mock(return_value="测试退出功能")
            daemon.brain = Mock()
            daemon.brain.polish_text = Mock(return_value="验证了退出词表的本地替换逻辑。")
            daemon._offline_synced_today = 0
            daemon._offline_synced_date = ""
            daemon._emit_activity = Mock()

            wav_p = Path(td) / "sample.wav"
            wav_p.write_bytes(_make_wav_bytes(np.ones(16000, dtype=np.float32) * 0.1))

            res = daemon.handle_offline_recording(
                {"id": "rec-arch", "recorded_at": "2026-12-29 19:30:00", "marks": [1, 65]},
                wav_p,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["synced_today"], 1)
            daemon.vocab.apply_local_replacements.assert_called_once()
            saved = Path(res["note_path"]).read_text(encoding="utf-8")
            self.assertIn("PaperColor 离线录音", saved)
            self.assertIn("[重点 @ 00:01]", saved)
            self.assertIn("[重点 @ 01:05]", saved)
            self.assertIn("验证了退出词表的本地替换逻辑。", saved)

            dig = daemon.get_papercolor_digest("09")
            self.assertGreaterEqual(dig["synced_today"], 1)
            self.assertEqual(dig["offline_synced"], 1)

    def test_status_file_tracks_multiple_devices_and_disconnect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            status_path = Path(td) / ".walkie_devices.json"
            gw = DeviceGateway(
                udp_port=0,
                ws_port=0,
                pairing_token="b" * 48,
                get_snapshot=lambda: {"type": "state.snapshot", "state": "IDLE"},
                on_action=lambda _a, _p: None,
                status_file=status_path,
                bind_host="127.0.0.1",
            )
            self.assertTrue(gw.start(wait_timeout=3.0))
            try:
                async def _run_dual() -> None:
                    from websockets.asyncio.client import connect

                    uri = f"ws://127.0.0.1:{gw.bound_ws_port}"
                    async with connect(uri) as ws1, connect(uri) as ws2:
                        await ws1.send(json.dumps({"type": "device.hello", "token": "b" * 48, "device_id": "papercolor-c182d4", "kind": "papercolor"}))
                        await ws1.recv()
                        await ws1.recv()
                        await ws1.send(json.dumps({"type": "device.ping", "battery": 68, "charging": True, "rssi": -54}))
                        await ws1.recv()

                        await ws2.send(json.dumps({"type": "device.hello", "token": "b" * 48, "device_id": "watch-9a4f12", "kind": "watch"}))
                        await ws2.recv()
                        await ws2.recv()
                        await ws2.send(json.dumps({"type": "device.ping", "battery": 84, "charging": False, "rssi": -61}))
                        await ws2.recv()

                        snap = json.loads(status_path.read_text(encoding="utf-8"))
                        self.assertTrue(snap["running"])
                        by_id = {d["device_id"]: d for d in snap["devices"]}
                        self.assertEqual(len(by_id), 2)
                        self.assertEqual(by_id["papercolor-c182d4"]["kind"], "papercolor")
                        self.assertEqual(by_id["papercolor-c182d4"]["battery"], 68)
                        self.assertTrue(by_id["papercolor-c182d4"]["charging"])
                        self.assertEqual(by_id["papercolor-c182d4"]["rssi"], -54)
                        self.assertEqual(by_id["watch-9a4f12"]["kind"], "watch")
                        self.assertEqual(by_id["watch-9a4f12"]["battery"], 84)
                        self.assertEqual(by_id["watch-9a4f12"]["rssi"], -61)

                        await ws2.close()
                        await asyncio.sleep(0.15)
                        snap2 = json.loads(status_path.read_text(encoding="utf-8"))
                        self.assertEqual([d["device_id"] for d in snap2["devices"]], ["papercolor-c182d4"])

                asyncio.run(_run_dual())
            finally:
                gw.stop()

            snap_stop = json.loads(status_path.read_text(encoding="utf-8"))
            self.assertFalse(snap_stop["running"])
            self.assertEqual(snap_stop["devices"], [])


if __name__ == "__main__":
    unittest.main()
