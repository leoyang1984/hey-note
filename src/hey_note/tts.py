"""Streaming Doubao Seed-TTS 3.0 native PCM playback with prefetch queue & 30ms fade-out."""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterable
import json
import queue
import subprocess
import sys
import threading
import urllib.parse
import uuid

import httpx
import numpy as np
import sounddevice as sd


def _apply_fade_out(pcm_bytes: bytes, fade_ms: int = 30, sample_rate: int = 24000) -> bytes:
    if len(pcm_bytes) % 2:
        pcm_bytes = pcm_bytes[:-1]
    if not pcm_bytes:
        return b""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return pcm_bytes
    fade_len = min(samples.size, int(sample_rate * fade_ms / 1000))
    ramp = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    samples[-fade_len:] *= ramp
    return np.clip(samples, -32768, 32767).astype(np.int16).tobytes()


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
        self._endpoint = (
            f"{self._base_url}/api/v3/text-to-speech/"
            f"{urllib.parse.quote(self._voice, safe='')}/streaming"
        )
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0),
            trust_env=False,
        )

    def close(self) -> None:
        self._client.close()

    def warmup(self) -> None:
        """Pre-establish keep-alive TCP/TLS connection to Doubao endpoint."""
        try:
            with self._client.stream("GET", self._base_url, timeout=5.0) as resp:
                resp.read()
        except Exception:
            pass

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

    def _fallback_say(self, text: str, cancel_event: threading.Event) -> bool:
        """Offline fallback using macOS built-in Tingting voice. Returns True if interrupted."""
        if sys.platform != "darwin":
            return False
        proc = subprocess.Popen(
            ["say", "-v", "Tingting", text],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            while proc.poll() is None:
                if cancel_event.wait(0.05):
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

    def _stream_doubao_pcm(
        self,
        text: str,
        pcm_queue: queue.Queue[tuple[str, object]],
        cancel_event: threading.Event,
    ) -> None:
        """Stream native 24kHz mono int16 PCM chunks from Doubao TTS 3.0 into pcm_queue."""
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
                        got_audio = True
                        if not self._put_item(pcm_queue, ("pcm", data), cancel_event):
                            return
                elif event == "error" or obj.get("error"):
                    raise RuntimeError(f"Doubao TTS stream error: {obj}")

        if not got_audio and not cancel_event.is_set():
            raise RuntimeError("Doubao TTS returned no audio chunks")

    def speak_stream(
        self,
        sentences: Iterable[str],
        cancel_event: threading.Event,
        on_sentence_spoken: Callable[[str], None] | None = None,
        on_first_audio: Callable[[], None] | None = None,
    ) -> tuple[str, bool]:
        """Speak sentences via native PCM streaming + prefetch queue (0ms inter-sentence gap).
        Returns (spoken_text, interrupted).
        """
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
                    try:
                        self._stream_doubao_pcm(text, pcm_queue, cancel_event)
                    except Exception as exc:
                        if cancel_event.is_set():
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

        prod_thread = threading.Thread(target=producer, daemon=True)
        prod_thread.start()

        # ~40ms per slice at 24kHz mono int16 (2 bytes/sample = 1920 bytes)
        slice_bytes = int(self._sample_rate * 0.04) * 2
        spoken_parts: list[str] = []
        interrupted = False
        first_audio_fired = False

        try:
            with sd.RawOutputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="int16",
                blocksize=int(self._sample_rate * 0.04),
            ) as out_stream:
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

                    if kind == "done":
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
                        was_cut = self._fallback_say(str(text), cancel_event)
                        if was_cut or cancel_event.is_set():
                            interrupted = True
                            break
                        continue
                    if kind == "pcm":
                        data = payload  # type: ignore[assignment]
                        assert isinstance(data, (bytes, bytearray))
                        for offset in range(0, len(data), slice_bytes):
                            chunk = bytes(data[offset : offset + slice_bytes])
                            if not chunk:
                                continue
                            if cancel_event.is_set():
                                faded = _apply_fade_out(chunk, fade_ms=30, sample_rate=self._sample_rate)
                                if faded:
                                    out_stream.write(faded)
                                interrupted = True
                                break
                            if not first_audio_fired:
                                first_audio_fired = True
                                if on_first_audio is not None:
                                    on_first_audio()
                            out_stream.write(chunk)
                        if interrupted:
                            break
        finally:
            self._drain_queue(pcm_queue)
            prod_thread.join(timeout=1.0)

        return "".join(spoken_parts), interrupted
