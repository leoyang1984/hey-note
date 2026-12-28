"""Doubao Seed-TTS 3.0 streaming playback: Bidirectional WebSocket + HTTP PCM + say fallback."""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterable, Iterator
import json
import queue
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid

import httpx
import sounddevice as sd
from websockets.sync.client import connect as ws_connect
from websockets.protocol import State

from .audio_bridge import BaseAudioIO
from .performance import bound, playback, play_event


def speak_offline_say(text: str, cancel_event: threading.Event | None = None) -> bool:
    """Speak a short notice via macOS offline ``say`` without network dependency.

    Returns True if interrupted by ``cancel_event``, False otherwise.
    """
    ev = cancel_event if cancel_event is not None else threading.Event()
    if ev.is_set():
        return True
    cleaned = (text or "").strip()
    if not cleaned or sys.platform != "darwin":
        return False
    try:
        proc = subprocess.Popen(
            ["say", "-v", "Tingting", cleaned],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False
    try:
        while proc.poll() is None:
            if ev.wait(0.05):
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return True
        return False
    finally:
        if proc.poll() is None:
            proc.kill()


class DoubaoBidiWebSocketSession:
    """Connects to Doubao Seed-TTS 3.0 Bidirectional WebSocket in parallel with LLM startup."""

    def __init__(
        self,
        api_key: str,
        ws_url: str,
        model_id: str,
        sample_rate: int = 24000,
        open_timeout: float = 2.5,
    ) -> None:
        self._api_key = api_key
        self._ws_url = ws_url
        self._model_id = model_id
        self._sample_rate = sample_rate
        self._open_timeout = open_timeout
        self._ws = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._closed = False
        self.created_at = time.monotonic()
        self._thread = threading.Thread(target=self._connect_and_init, daemon=True)
        self._thread.start()

    def _connect_and_init(self) -> None:
        ws = None
        try:
            headers = {
                "X-Api-Key": self._api_key,
                "X-Request-Id": str(uuid.uuid4()),
            }
            ws = ws_connect(
                self._ws_url,
                additional_headers=headers,
                proxy=None,
                open_timeout=self._open_timeout,
                close_timeout=1.0,
            )
            if self._closed:
                return
            ws.send(
                json.dumps(
                    {
                        "event": "init",
                        "model_id": self._model_id,
                        "output_format": {"format": "pcm", "sample_rate": self._sample_rate},
                        "enable_subtitle": False,
                    }
                )
            )
            raw = ws.recv(timeout=self._open_timeout)
            msg = json.loads(raw)
            if msg.get("event") != "ready":
                raise RuntimeError("Doubao WS did not acknowledge init")
            with self._lock:
                if not self._closed:
                    self._ws, ws = ws, None
        except Exception as exc:
            self._error = exc
        finally:
            self._ready.set()
            if ws is not None:
                self._close_socket(ws)

    def is_usable(self, max_age: float = 12.0) -> bool:
        with self._lock:
            if self._closed or time.monotonic() - self.created_at > max_age:
                return False
            if self._ready.is_set():
                return self._ws is not None and self._ws.state is State.OPEN
            return True

    def wait_ready(self, timeout: float = 3.5, cancel_event: threading.Event | None = None):
        if cancel_event is None:
            self._ready.wait(timeout)
        else:
            deadline = time.monotonic() + timeout
            while not cancel_event.is_set() and not self._ready.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._ready.wait(min(remaining, 0.05))
            if cancel_event.is_set():
                raise InterruptedError("Doubao WS wait cancelled")
        if self._error is not None:
            raise self._error
        with self._lock:
            ws = self._ws
        if ws is None or ws.state is not State.OPEN:
            raise RuntimeError("Doubao WS session closed or timed out")
        return ws

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
            ws, self._ws = self._ws, None
        self._ready.set()
        if ws is not None:
            if wait:
                self._close_socket(ws)
            else:
                threading.Thread(target=self._close_socket, args=(ws,), daemon=True).start()

    @staticmethod
    def _close_socket(ws) -> None:
        try:
            ws.close()
        except Exception:
            pass


class DoubaoStreamingTTS:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_id: str,
        voice: str,
        sample_rate: int = 24000,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model_id = model_id
        self._voice = voice
        self._sample_rate = sample_rate
        encoded_voice = urllib.parse.quote(self._voice, safe="")
        self._endpoint = f"{self._base_url}/api/v3/text-to-speech/{encoded_voice}/streaming"
        ws_base = (
            self._base_url.replace("https://", "wss://").replace("http://", "ws://")
        )
        self._ws_url = f"{ws_base}/api/v3/text-to-speech/{encoded_voice}/streaming-input"
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0),
            trust_env=False,
        )

    @property
    def voice(self) -> str:
        return self._voice

    def set_voice(self, voice: str) -> None:
        cleaned = voice.strip()
        if not cleaned or cleaned == self._voice:
            return
        self._voice = cleaned
        encoded_voice = urllib.parse.quote(self._voice, safe="")
        self._endpoint = f"{self._base_url}/api/v3/text-to-speech/{encoded_voice}/streaming"
        ws_base = (
            self._base_url.replace("https://", "wss://").replace("http://", "ws://")
        )
        self._ws_url = f"{ws_base}/api/v3/text-to-speech/{encoded_voice}/streaming-input"

    def close(self) -> None:
        self._client.close()

    def warmup(self) -> None:
        """Pre-establish keep-alive TCP/TLS connection to Doubao HTTP endpoint."""
        try:
            with self._client.stream("GET", self._base_url, timeout=5.0) as resp:
                resp.read()
        except Exception:
            pass

    def open_bidi_session(self) -> DoubaoBidiWebSocketSession:
        """Start connecting a Bidirectional WebSocket TTS session in the background."""
        return DoubaoBidiWebSocketSession(
            api_key=self._api_key,
            ws_url=self._ws_url,
            model_id=self._model_id,
            sample_rate=self._sample_rate,
        )

    def _fallback_say(self, text: str, cancel_event: threading.Event) -> bool:
        return speak_offline_say(text, cancel_event)

    @playback("ws")
    def speak_chunks_ws(
        self,
        chunks: Iterable[str],
        cancel_event: threading.Event,
        audio_io: BaseAudioIO | None = None,
        bidi_session: DoubaoBidiWebSocketSession | None = None,
        on_text_sent: Callable[[str], None] | None = None,
        on_first_audio: Callable[[], None] | None = None,
    ) -> tuple[str, bool]:
        """Real-time incremental Bidirectional WebSocket TTS streaming.
        Falls back cleanly to HTTP PCM streaming if WS fails before emitting audio.
        """
        buffered_chunks: list[str] = []
        sent_parts: list[str] = []
        got_audio = False
        interrupted = False
        if cancel_event.is_set():
            if bidi_session is not None:
                bidi_session.close(wait=False)
            return "", True

        if bidi_session is not None and not bidi_session.is_usable():
            bidi_session.close(wait=False)
            bidi_session = None

        play_event("ws_reuse_prepared" if bidi_session is not None else "ws_connect_on_demand")
        session = bidi_session or self.open_bidi_session()
        try:
            play_event("ws_wait_start")
            try:
                ws = session.wait_ready(timeout=1.2, cancel_event=cancel_event)
            finally:
                play_event("ws_wait_end")
        except Exception as exc:
            session.close(wait=False)
            if cancel_event.is_set():
                return "", True
            print(f"[TTS] 双向 WebSocket 连接失败 ({exc})，回退至 HTTP 流式。")
            play_event("fallback_http")
            return self.speak_stream(
                chunks,
                cancel_event,
                audio_io=audio_io,
                on_sentence_spoken=on_text_sent,
                on_first_audio=on_first_audio,
            )

        if cancel_event.is_set():
            session.close(wait=False)
            return "", True

        out_stream = None
        sender_done = threading.Event()
        sender_err: list[BaseException] = []

        def sender() -> None:
            try:
                for piece in chunks:
                    if cancel_event.is_set():
                        try:
                            ws.send(json.dumps({"event": "interrupt"}))
                        except Exception:
                            pass
                        return
                    text = piece.strip()
                    if not text:
                        continue
                    buffered_chunks.append(text)
                    play_event("tts_send")
                    ws.send(json.dumps({"event": "text", "content": text}))
                    sent_parts.append(text)
                    if on_text_sent is not None:
                        on_text_sent(text)
                if not cancel_event.is_set():
                    ws.send(json.dumps({"event": "close"}))
            except Exception as exc:
                if not cancel_event.is_set():
                    sender_err.append(exc)
            finally:
                sender_done.set()

        send_thread = threading.Thread(target=bound(sender), daemon=True)
        send_thread.start()

        carry = b""
        slice_bytes = int(self._sample_rate * 0.04) * 2
        progress_deadline = time.monotonic() + 8.0
        try:
            while True:
                if cancel_event.is_set():
                    interrupted = True
                    break
                if time.monotonic() >= progress_deadline:
                    raise TimeoutError("Doubao WS audio stalled")
                try:
                    raw = ws.recv(timeout=0.08)
                except TimeoutError:
                    if sender_done.is_set() and sender_err:
                        raise sender_err[0]
                    continue
                if isinstance(raw, bytes):
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                event = obj.get("event")
                if event == "audio" and isinstance(obj.get("audio"), str):
                    if cancel_event.is_set():
                        interrupted = True
                        break
                    decoded = base64.b64decode(obj["audio"])
                    if not decoded:
                        continue
                    data = carry + decoded
                    if len(data) % 2:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if not data:
                        continue
                    progress_deadline = time.monotonic() + 8.0
                    if not got_audio:
                        play_event("first_pcm")
                        got_audio = True
                        if on_first_audio is not None:
                            on_first_audio()
                        if audio_io is not None:
                            audio_io.begin_tts_playback()
                        else:
                            out_stream = sd.RawOutputStream(
                                samplerate=self._sample_rate,
                                channels=1,
                                dtype="int16",
                                blocksize=int(self._sample_rate * 0.04),
                            )
                            out_stream.start()
                        if cancel_event.is_set():
                            interrupted = True
                            break
                    if audio_io is not None:
                        audio_io.write_tts_pcm(data)
                        play_event("first_write")
                    elif out_stream is not None:
                        for offset in range(0, len(data), slice_bytes):
                            chunk = data[offset : offset + slice_bytes]
                            if cancel_event.is_set():
                                interrupted = True
                                break
                            out_stream.write(chunk)
                            play_event("first_write")
                        if interrupted:
                            break
                elif event == "final":
                    break
                elif event == "error" or obj.get("error"):
                    raise RuntimeError(f"Doubao WS error: {obj}")

            if audio_io is not None and got_audio:
                if interrupted or cancel_event.is_set():
                    audio_io.stop_tts_playback()
                    interrupted = True
                else:
                    interrupted = audio_io.finish_tts_playback(cancel_event)
            elif out_stream is not None:
                try:
                    if interrupted or cancel_event.is_set():
                        out_stream.abort()
                    else:
                        out_stream.stop()
                    out_stream.close()
                except Exception:
                    pass
                out_stream = None
        except Exception as exc:
            if not cancel_event.is_set() and not got_audio:
                print(f"[TTS] 双向 WebSocket 合成异常 ({exc})，回退至 HTTP 流式。")
                if out_stream is not None:
                    try:
                        out_stream.close()
                    except Exception:
                        pass
                session.close(wait=False)
                send_thread.join(timeout=0.5)
                fallback_text = "".join(buffered_chunks).strip()
                if fallback_text:
                    play_event("fallback_http")
                    return self.speak_stream(
                        [fallback_text],
                        cancel_event,
                        audio_io=audio_io,
                        on_sentence_spoken=None,
                        on_first_audio=on_first_audio,
                    )
                return "", False
            if not cancel_event.is_set():
                print(f"[TTS] 双向 WebSocket 接收中断: {exc}")
            interrupted = True
            if audio_io is not None and got_audio:
                audio_io.stop_tts_playback()
        finally:
            if cancel_event.is_set():
                try:
                    ws.send(json.dumps({"event": "interrupt"}))
                except Exception:
                    pass
            session.close(wait=False)
            send_thread.join(timeout=1.0)
            if out_stream is not None:
                try:
                    out_stream.close()
                except Exception:
                    pass

        return "".join(sent_parts), interrupted

    def _put_item(
        self,
        q: queue.Queue[tuple[str, object]],
        item: tuple[str, object],
        cancel_event: threading.Event,
    ) -> bool:
        while not cancel_event.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _drain_queue(self, q: queue.Queue[tuple[str, object]]) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def synthesize_pcm(self, text: str, timeout: float = 15.0) -> bytes:
        """Synthesize a short phrase to raw 24 kHz mono int16 LE PCM bytes (for local cue caching)."""
        cleaned = text.strip()
        if not cleaned:
            return b""
        headers = {
            "Content-Type": "application/json",
            "X-Api-Key": self._api_key,
            "X-Request-Id": str(uuid.uuid4()),
        }
        payload = {
            "text": cleaned,
            "model_id": self._model_id,
            "enable_subtitle": False,
            "output_format": {
                "format": "pcm",
                "sample_rate": self._sample_rate,
            },
        }
        out = bytearray()
        carry = b""
        with self._client.stream(
            "POST",
            self._endpoint,
            headers=headers,
            json=payload,
            timeout=httpx.Timeout(connect=10.0, read=timeout, write=10.0, pool=10.0),
        ) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")[:240]
                raise RuntimeError(f"Doubao TTS HTTP {resp.status_code}: {body}")
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if not line or line == "[DONE]":
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event = obj.get("event")
                if event == "audio" and isinstance(obj.get("audio"), str):
                    decoded = base64.b64decode(obj["audio"])
                    if not decoded:
                        continue
                    data = carry + decoded
                    if len(data) % 2:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if data:
                        out.extend(data)
                elif event == "error" or obj.get("error"):
                    raise RuntimeError(f"Doubao TTS error: {obj}")
        if not out:
            raise RuntimeError("Doubao TTS returned empty PCM audio")
        return bytes(out)

    def _iter_doubao_pcm(
        self,
        text: str,
        cancel_event: threading.Event,
    ) -> Iterator[bytes]:
        headers = {
            "Content-Type": "application/json",
            "X-Api-Key": self._api_key,
            "X-Request-Id": str(uuid.uuid4()),
        }
        payload = {
            "text": text,
            "model_id": self._model_id,
            "enable_subtitle": False,
            "output_format": {
                "format": "pcm",
                "sample_rate": self._sample_rate,
            },
        }
        got_audio = False
        carry = b""
        play_event("tts_send")

        with self._client.stream(
            "POST",
            self._endpoint,
            headers=headers,
            json=payload,
        ) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")[:240]
                raise RuntimeError(f"Doubao TTS HTTP {resp.status_code}: {body}")

            for raw_line in resp.iter_lines():
                if cancel_event.is_set():
                    return
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if not line or line == "[DONE]":
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                event = obj.get("event")
                if event == "audio" and isinstance(obj.get("audio"), str):
                    decoded = base64.b64decode(obj["audio"])
                    if not decoded:
                        continue
                    data = carry + decoded
                    if len(data) % 2:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if data:
                        play_event("first_pcm")
                        got_audio = True
                        yield data
                elif event == "error" or obj.get("error"):
                    raise RuntimeError(f"Doubao TTS stream error: {obj}")

        if not got_audio and not cancel_event.is_set():
            raise RuntimeError("Doubao TTS returned no audio chunks")

    @playback("http")
    def speak_stream(
        self,
        sentences: Iterable[str],
        cancel_event: threading.Event,
        audio_io: BaseAudioIO | None = None,
        on_sentence_spoken: Callable[[str], None] | None = None,
        on_first_audio: Callable[[], None] | None = None,
    ) -> tuple[str, bool]:
        """HTTP PCM streaming + producer-consumer prefetch queue (fallback path)."""
        if cancel_event.is_set():
            return "", True
        pcm_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=64)

        def producer() -> None:
            try:
                for sentence in sentences:
                    text = sentence.strip()
                    if not text:
                        continue
                    if cancel_event.is_set():
                        return
                    if not self._put_item(pcm_queue, ("sentence_start", text), cancel_event):
                        return
                    queued_audio = False
                    try:
                        for data in self._iter_doubao_pcm(text, cancel_event):
                            if not self._put_item(pcm_queue, ("pcm", data), cancel_event):
                                return
                            queued_audio = True
                    except Exception as exc:
                        if cancel_event.is_set():
                            return
                        if queued_audio:
                            self._put_item(pcm_queue, ("partial_failure", None), cancel_event)
                            return
                        if not self._put_item(pcm_queue, ("fallback", (text, str(exc))), cancel_event):
                            return
            finally:
                while not cancel_event.is_set():
                    try:
                        pcm_queue.put(("done", None), timeout=0.05)
                        return
                    except queue.Full:
                        continue

        prod_thread = threading.Thread(target=bound(producer), daemon=True)
        prod_thread.start()

        slice_bytes = int(self._sample_rate * 0.04) * 2
        spoken_parts: list[str] = []
        interrupted = False
        first_audio_fired = False

        if audio_io is not None:
            audio_io.begin_tts_playback()
            out_stream = None
        else:
            out_stream = sd.RawOutputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="int16",
                blocksize=int(self._sample_rate * 0.04),
            )
            out_stream.start()

        try:
            while True:
                if cancel_event.is_set():
                    interrupted = True
                    break
                try:
                    kind, payload = pcm_queue.get(timeout=0.05)
                except queue.Empty:
                    if not prod_thread.is_alive():
                        break
                    continue
                if cancel_event.is_set():
                    interrupted = True
                    break

                if kind == "done":
                    break
                if kind == "partial_failure":
                    interrupted = True
                    break
                if kind == "sentence_start":
                    text = str(payload)
                    spoken_parts.append(text)
                    if on_sentence_spoken is not None:
                        on_sentence_spoken(text)
                    continue
                if kind == "fallback":
                    text, err = payload  # type: ignore[misc]
                    print(f"[TTS] Doubao unavailable ({err}); falling back to macOS say.")
                    play_event("fallback_say")
                    was_cut = self._fallback_say(str(text), cancel_event)
                    if was_cut or cancel_event.is_set():
                        interrupted = True
                        break
                    continue
                if kind == "pcm":
                    data = payload  # type: ignore[assignment]
                    assert isinstance(data, (bytes, bytearray))
                    if audio_io is not None:
                        if not first_audio_fired:
                            first_audio_fired = True
                            if on_first_audio is not None:
                                on_first_audio()
                        audio_io.write_tts_pcm(bytes(data))
                        play_event("first_write")
                    elif out_stream is not None:
                        for offset in range(0, len(data), slice_bytes):
                            chunk = bytes(data[offset : offset + slice_bytes])
                            if not chunk:
                                continue
                            if cancel_event.is_set():
                                interrupted = True
                                break
                            if not first_audio_fired:
                                first_audio_fired = True
                                if on_first_audio is not None:
                                    on_first_audio()
                            out_stream.write(chunk)
                            play_event("first_write")
                        if interrupted:
                            break

            if audio_io is not None:
                if interrupted or cancel_event.is_set():
                    audio_io.stop_tts_playback()
                    interrupted = True
                else:
                    interrupted = audio_io.finish_tts_playback(cancel_event)
        finally:
            self._drain_queue(pcm_queue)
            prod_thread.join(timeout=1.0)
            if out_stream is not None:
                try:
                    if interrupted or cancel_event.is_set():
                        out_stream.abort()
                    else:
                        out_stream.stop()
                    out_stream.close()
                except Exception:
                    pass

        return "".join(spoken_parts), interrupted
