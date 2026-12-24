#!/usr/bin/env python3
"""Pre-generate local cached Xiaohe 3.0 PCM voice cues for zero-latency playback."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hey_note.config import Settings
from hey_note.tts import DoubaoStreamingTTS
from hey_note.voice_cues import VOICE_CUES, VoiceCuePlayer


def main() -> int:
    settings = Settings.from_env()
    if not settings.has_doubao_key:
        print("DOUBAO_SPEECH_API_KEY is not configured.", file=sys.stderr)
        return 2

    tts = DoubaoStreamingTTS(
        api_key=settings.doubao_api_key,
        base_url=settings.doubao_base_url,
        model_id=settings.doubao_model_id,
        voice=settings.doubao_voice,
        sample_rate=settings.tts_sample_rate,
    )
    player = VoiceCuePlayer(
        voice=settings.doubao_voice,
        project_root=settings.project_root,
        sample_rate=settings.tts_sample_rate,
    )
    print(f"Generating missing voice cues for {settings.doubao_voice}...")
    print(f"Cache dir: {player.cache_dir}")

    try:
        player.ensure_cached(
            tts,
            on_progress=lambda k, n, d: print(f"  [GEN] {k:<14} {n:>7} bytes  ({d:.2f}s)  {VOICE_CUES[k]}"),
        )
    finally:
        tts.close()

    total_bytes = 0
    for key, text in VOICE_CUES.items():
        pcm_path = player.cache_dir / f"{key}.pcm"
        size = pcm_path.stat().st_size if pcm_path.is_file() else 0
        total_bytes += size
        dur = player.duration_sec(key)
        status = "OK " if player.has_cue(key) else "ERR"
        print(f"  [{status}] {key:<14} {size:>7} bytes  ({dur:.2f}s)  {text}")

    print(f"Done: {player.cached_count()}/{len(VOICE_CUES)} cues ready ({total_bytes / 1024:.1f} KB total)")
    return 0 if player.cached_count() == len(VOICE_CUES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
